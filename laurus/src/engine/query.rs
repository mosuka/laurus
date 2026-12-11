//! Unified query parser for hybrid search.
//!
//! Parses a single DSL string containing both lexical and vector query clauses
//! into a [`SearchRequest`] for the Engine.
//!
//! # Syntax
//!
//! Lexical and vector clauses can be freely mixed in a single query string.
//! Vector fields are identified by schema — any `field:value` clause where
//! `field` is a vector field is routed to the vector parser:
//!
//! - **Lexical**: Standard query syntax (`title:hello`, `"phrase"`, `AND`/`OR`/`NOT` in
//!   capitals, etc.)
//! - **Vector**: `field:"text"` or `field:text` where `field` is a vector field
//!
//! # Examples
//!
//! ```ignore
//! use laurus::engine::query::UnifiedQueryParser;
//!
//! let parser = UnifiedQueryParser::new(lexical_parser, vector_parser, vector_fields);
//!
//! // Hybrid search
//! let request = parser.parse(r#"title:hello content:"cute kitten"^0.8"#).await?;
//! assert!(matches!(request.query, SearchQuery::Hybrid { .. }));
//!
//! // Lexical only
//! let request = parser.parse("title:hello AND body:world").await?;
//! assert!(matches!(request.query, SearchQuery::Lexical(_)));
//!
//! // Vector only
//! let request = parser.parse(r#"content:"cats" image:"dogs"^0.5"#).await?;
//! assert!(matches!(request.query, SearchQuery::Vector(_)));
//! ```

use std::collections::HashSet;
use std::sync::{Arc, LazyLock, OnceLock};

use regex::Regex;

use crate::engine::limits::QueryLimits;
use crate::engine::search::{FusionAlgorithm, HybridMode, SearchQuery, SearchRequest};
use crate::error::{LaurusError, Result};
use crate::lexical::query::parser::{LexicalQueryParser, bare_terms};
use crate::lexical::search::searcher::LexicalSearchQuery;
use crate::vector::query::parser::{VectorQueryParser, removed_marker_error};

/// A character that cannot be part of a DSL field name: both query grammars
/// define a field name as `[A-Za-z_][A-Za-z0-9_.]*`.
///
/// A vector clause starts only at the start of input or right after such a
/// character (Issue #1373); otherwise a vector field name would match inside
/// a longer field name (`content` in `subcontent:x`). Rust's `regex` has no
/// lookbehind, so callers put this in a group before the field name.
const NON_FIELD_NAME_CHAR: &str = r"[^A-Za-z0-9_.]";

/// A quoted string of the DSL, as both query grammars read it: a backslash
/// takes the next character literally, so `\"` does not end the string
/// (Issue #1758). It used to end at the next `"`.
const QUOTED_STRING: &str = r#""(?:[^"\\]|\\[\s\S])*""#;

/// Compile `pattern`, one of the patterns built from the vector field names,
/// which every such pattern goes through.
///
/// The patterns are built from [`regex::escape`]d field names and fixed
/// syntax, so they compile unless the field names are so many and so long
/// that the pattern passes the regex size limit, far beyond what a schema
/// holds; it panics then, as before.
fn compile_pattern(pattern: &str) -> Regex {
    #[cfg(test)]
    test_hooks::COMPILED.with(|compiled| compiled.set(compiled.get() + 1));
    Regex::new(pattern).expect("a pattern of escaped field names compiles")
}

/// What a test can observe of the compilations of the patterns built from
/// the vector field names (Issue #1823).
#[cfg(test)]
pub(crate) mod test_hooks {
    use std::cell::Cell;

    thread_local! {
        pub(super) static COMPILED: Cell<usize> = const { Cell::new(0) };
    }

    /// The number of patterns built from the vector field names that have
    /// been compiled on the current thread. Counting per thread keeps the
    /// tests that run in parallel out of each other's counts.
    pub(crate) fn compiled_on_this_thread() -> usize {
        COMPILED.with(Cell::get)
    }
}

/// The patterns built from the names of a schema's vector fields, compiled
/// once for one set of names (Issue #1823): [`UnifiedQueryParser`] matches
/// them to find the vector clauses of a DSL string and to reject
/// lexical-only syntax on a vector field.
///
/// They depend on nothing else, so a parser compiles them when it is built
/// and parses with them, and the engine keeps one set for its current vector
/// fields and hands it to every parser it builds.
pub(crate) struct VectorClausePatterns {
    /// The vector field names, in name order: the set these patterns are
    /// for.
    fields: Vec<String>,
    /// The names, escaped and joined into an alternation.
    fields_pattern: String,
    /// A vector clause. Group 1 is the clause start — start of input or a
    /// non-field-name character, which stays in the lexical part
    /// (Issue #1373) — group 2 the optional `+` prefix, and group 3 the
    /// clause itself (`field:value[^boost]`).
    ///
    /// An unquoted value also ends at `(` / `)` (Issue #1377): they group
    /// clauses in the DSL and end a lexical term too, so `(content:cats)`
    /// closes its group instead of taking `cats)` as the value. A quoted
    /// value may contain them, and `\"` (Issue #1758).
    clause: Regex,
    /// A proximity or fuzzy modifier on a vector clause:
    /// `vector_field:value~[digits]`.
    proximity_or_fuzzy: Regex,
    /// A range on a vector field: `vector_field:[...]` or
    /// `vector_field:{...}`.
    range: Regex,
    /// The removed vector marker, `vector_field:~value` (Issue #1495). It is
    /// compiled the first time an input holds `:~`: most never do.
    removed_marker: OnceLock<Regex>,
}

impl VectorClausePatterns {
    /// Compile the clause, proximity-and-fuzzy and range patterns for the
    /// vector fields named `fields`, which must not be empty. The removed
    /// marker's pattern is compiled when it is first needed.
    ///
    /// # Arguments
    ///
    /// * `fields` - The vector field names, in any order and possibly
    ///   repeated.
    pub(crate) fn new(mut fields: Vec<String>) -> Self {
        debug_assert!(!fields.is_empty(), "patterns need a vector field");
        fields.sort();
        fields.dedup();
        let fields_pattern = fields
            .iter()
            .map(|f| regex::escape(f))
            .collect::<Vec<_>>()
            .join("|");
        let clause = compile_pattern(&format!(
            r#"(^|{boundary})(\+)?((?:{fields}):(?:{quoted}|[^\s"^~\[\{{()]+)(?:\^[\d]+(?:\.[\d]+)?)?)"#,
            boundary = NON_FIELD_NAME_CHAR,
            quoted = QUOTED_STRING,
            fields = fields_pattern,
        ));
        let proximity_or_fuzzy = compile_pattern(&format!(
            r#"(?:^|{boundary})((?:{fields})(?::(?:{quoted}|[^\s"^~]+)(?:\^[\d]+(?:\.[\d]+)?)?))(~[\d]*)"#,
            boundary = NON_FIELD_NAME_CHAR,
            quoted = QUOTED_STRING,
            fields = fields_pattern,
        ));
        let range = compile_pattern(&format!(
            r#"(?:^|{boundary})({fields}):(\[|\{{)"#,
            boundary = NON_FIELD_NAME_CHAR,
            fields = fields_pattern,
        ));
        Self {
            fields,
            fields_pattern,
            clause,
            proximity_or_fuzzy,
            range,
            removed_marker: OnceLock::new(),
        }
    }

    /// Whether these are the patterns for the vector fields named `fields`,
    /// given in name order without repeats, as a schema lists them. Names
    /// in another order would compare unequal and rebuild the patterns at
    /// every call.
    pub(crate) fn are_for(&self, fields: &[String]) -> bool {
        debug_assert!(
            fields.windows(2).all(|pair| pair[0] < pair[1]),
            "the vector field names must be in name order without repeats"
        );
        self.fields == fields
    }

    /// The removed marker's pattern, compiled the first time it is asked
    /// for.
    fn removed_marker(&self) -> &Regex {
        self.removed_marker.get_or_init(|| {
            compile_pattern(&format!(
                r#"(?:^|{boundary})((?:{fields}):~(?:{quoted}|[^\s"]*))"#,
                boundary = NON_FIELD_NAME_CHAR,
                quoted = QUOTED_STRING,
                fields = self.fields_pattern,
            ))
        })
    }
}

/// Unified query parser that composes lexical and vector parsers.
///
/// Parses a single DSL string into a [`SearchRequest`] by splitting the input
/// into lexical and vector portions and delegating to the appropriate sub-parser.
///
/// Vector clauses are identified by their field name: any `field:value` clause
/// where `field` matches a known vector field (from the schema) is routed to
/// the vector parser. This approach is unambiguous because field names are
/// unique within a schema and each field has a single type.
///
/// After vector clauses are extracted, any leftover dangling boolean operators
/// (`AND`, `OR`) at the edges or in consecutive positions are cleaned up
/// before the lexical portion is parsed.
pub struct UnifiedQueryParser {
    lexical_parser: LexicalQueryParser,
    vector_parser: VectorQueryParser,
    /// The patterns of the schema's vector fields, or `None` when it has
    /// none (Issue #1823).
    vector_patterns: Option<Arc<VectorClausePatterns>>,
    /// All field names declared in the schema (lexical + vector). When
    /// non-empty, any `field:value` clause referencing a field outside this
    /// set is rejected at parse time with a clear error.
    known_fields: HashSet<String>,
    /// Multi-vector fields (Issue #1177). They hold token vectors for
    /// late-interaction rescoring and are not a DSL query target, so a
    /// clause naming one is rejected instead of silently matching nothing.
    multi_vector_fields: HashSet<String>,
    default_fusion: FusionAlgorithm,
    /// The limits a query string is checked against before it is parsed and
    /// before its vector clauses are embedded (Issue #1965); `None` checks
    /// nothing. Set with [`Self::with_query_limits`].
    query_limits: Option<QueryLimits>,
}

impl UnifiedQueryParser {
    /// Create a new `UnifiedQueryParser` with the given sub-parsers.
    ///
    /// The default fusion algorithm for hybrid queries is
    /// [`FusionAlgorithm::RRF { k: 60.0 }`](FusionAlgorithm::RRF).
    ///
    /// The patterns that find the clauses on `vector_fields` are compiled
    /// here, once, so [`Self::parse`] compiles none of them, except the
    /// pattern of the removed `~` marker, which the first input holding
    /// `:~` compiles (Issue #1823). Reuse a parser for the queries on one
    /// schema rather than build one per query.
    ///
    /// # Parameters
    ///
    /// - `lexical_parser` - Parser for lexical (text) query clauses.
    /// - `vector_parser` - Parser for vector query clauses.
    /// - `vector_fields` - Set of field names that are vector fields in the schema.
    pub fn new(
        lexical_parser: LexicalQueryParser,
        vector_parser: VectorQueryParser,
        vector_fields: HashSet<String>,
    ) -> Self {
        let vector_patterns = (!vector_fields.is_empty()).then(|| {
            Arc::new(VectorClausePatterns::new(
                vector_fields.into_iter().collect(),
            ))
        });
        Self::with_vector_patterns(lexical_parser, vector_parser, vector_patterns)
    }

    /// A parser like [`Self::new`]'s, with the patterns of the schema's
    /// vector fields compiled already, or `None` when it has none: the
    /// engine keeps them across the parsers it builds (Issue #1823).
    ///
    /// # Arguments
    ///
    /// * `lexical_parser` - Parser for lexical (text) query clauses.
    /// * `vector_parser` - Parser for vector query clauses.
    /// * `vector_patterns` - The patterns of the schema's vector fields.
    pub(crate) fn with_vector_patterns(
        lexical_parser: LexicalQueryParser,
        vector_parser: VectorQueryParser,
        vector_patterns: Option<Arc<VectorClausePatterns>>,
    ) -> Self {
        Self {
            lexical_parser,
            vector_parser,
            vector_patterns,
            known_fields: HashSet::new(),
            multi_vector_fields: HashSet::new(),
            default_fusion: FusionAlgorithm::RRF {
                k: FusionAlgorithm::DEFAULT_RRF_K,
            },
            query_limits: None,
        }
    }

    /// Check each query string against `limits` (Issue #1965): how deep its
    /// groups nest, before it is parsed, and its lexical and vector clauses
    /// together, before any vector clause is embedded.
    /// [`Engine::search`](crate::engine::Engine::search) checks the query it
    /// builds again, with the request's filter and vectors.
    ///
    /// # Arguments
    ///
    /// * `limits` - The limits, usually the engine's.
    pub fn with_query_limits(mut self, limits: QueryLimits) -> Self {
        self.query_limits = Some(limits);
        self
    }

    /// Provide the multi-vector fields of the schema (Issue #1177).
    ///
    /// A query clause naming one of them is rejected at parse time: their
    /// token vectors are read only by late-interaction rescoring. They must
    /// not be part of the `vector_fields` passed to [`Self::new`].
    ///
    /// # Arguments
    ///
    /// * `multi_vector_fields` - Names of the schema's multi-vector fields.
    pub fn with_multi_vector_fields(mut self, multi_vector_fields: HashSet<String>) -> Self {
        self.multi_vector_fields = multi_vector_fields;
        self
    }

    /// Provide the set of all field names declared in the schema.
    ///
    /// When set (and non-empty), parsing a query that references a field name
    /// outside this set produces an error. This catches typos such as
    /// `titl:hello` early instead of returning silently-empty results.
    ///
    /// Callers should pass the union of lexical and vector field names. If
    /// the set is left empty (the default), no field-existence check is
    /// performed.
    ///
    /// # Arguments
    ///
    /// * `known_fields` - All declared field names.
    pub fn with_known_fields(mut self, known_fields: HashSet<String>) -> Self {
        self.known_fields = known_fields;
        self
    }

    /// Set the default fusion algorithm for hybrid queries.
    ///
    /// The fusion algorithm is only applied when the parsed query contains
    /// **both** lexical and vector clauses. For queries with only one type
    /// of clause, no fusion is performed.
    pub fn with_fusion(mut self, fusion: FusionAlgorithm) -> Self {
        self.default_fusion = fusion;
        self
    }

    /// Parse a unified query string into a [`SearchRequest`].
    ///
    /// The query string may contain both lexical and vector clauses:
    /// - Vector clauses: `field:"text"`, `field:text`, `field:"text"^0.8`
    ///   (where `field` is a vector field)
    /// - Lexical clauses: everything else (`title:hello`, `AND`, `"phrase"`, etc.)
    ///
    /// Vector text is embedded into vectors at parse time via the
    /// `VectorQueryParser`'s embedder, so this method is `async`.
    ///
    /// When the parsed query contains both lexical and vector clauses, the
    /// returned `SearchRequest` will have its `fusion_algorithm` set to the
    /// parser's default (configurable via [`with_fusion`](Self::with_fusion)).
    ///
    /// # Parameters
    ///
    /// - `query_str` - The unified query DSL string to parse.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] if the query string is empty
    /// or consists only of whitespace.
    ///
    /// Returns [`LaurusError::InvalidArgument`] if, after splitting, no valid
    /// lexical or vector clause could be parsed from the input.
    ///
    /// Returns [`LaurusError::InvalidArgument`] if a vector field clause uses
    /// the removed `~` marker (`content:~"cute kitten"`) or lexical-only
    /// syntax (proximity/fuzzy `~`, range queries).
    ///
    /// Returns [`LaurusError::InvalidArgument`] if a `-` or `NOT` applies to
    /// a vector clause, before it (`-content:cats`) or before a group around
    /// it (`NOT (title:a content:cats)`), before any vector clause is
    /// embedded (Issue #1751): a vector search ranks the documents nearest to
    /// the query and has nothing to exclude.
    ///
    /// Returns [`LaurusError::InvalidArgument`] if a vector field clause's
    /// `^` weight is too large for an `f32` (Issue #1552), before any vector
    /// clause is embedded.
    ///
    /// Returns [`LaurusError::InvalidArgument`] if the embedder returns a
    /// vector with a `NaN` or infinite component for a vector field clause
    /// (Issue #1573).
    ///
    /// With [`Self::with_query_limits`], returns
    /// [`LaurusError::InvalidArgument`] naming the limit if the string's
    /// groups nest deeper than `max_nested_depth` allows, before it is
    /// parsed, or if its lexical and vector clauses together are more than
    /// `max_clause_count`, before any vector clause is embedded (Issue
    /// #1965).
    pub async fn parse(&self, query_str: &str) -> Result<SearchRequest> {
        let query_str = query_str.trim();
        if query_str.is_empty() {
            return Err(LaurusError::invalid_argument(
                "Query string must not be empty",
            ));
        }
        // Issue #1965: before the parsers recurse into the string's groups.
        if let Some(limits) = &self.query_limits {
            limits.check_query_string(query_str)?;
        }

        let (lexical_str, vector_str, hybrid_mode) = self.split_query(query_str)?;

        let lexical = if let Some(ref s) = lexical_str {
            Some(self.lexical_parser.parse(s)?)
        } else {
            None
        };

        // Walk the parsed lexical tree and verify every field reference is
        // declared in the schema. This runs after the (cheap) lexical parse
        // but before the (expensive, embedding-driven) vector parse, so a
        // typo'd query is rejected before any embedder cost is incurred.
        //
        // Vector clauses do not need a separate walk: `split_query` only
        // routes a clause to the vector parser when its field is in the
        // known vector-field set, so any unknown field name would have
        // remained in the lexical portion and been caught here.
        if let Some(ref lex) = lexical {
            self.validate_field_refs(lex.as_ref())?;
        }

        let vector = if let Some(ref s) = vector_str {
            let payloads = self.vector_parser.parse_payloads(s)?;
            // Issue #1965: each vector clause is a clause, and is counted
            // before it is embedded.
            if let Some(limits) = &self.query_limits {
                let lexical_clauses = lexical.as_ref().map_or(0, |query| query.shape().clauses);
                limits.check_clause_count(lexical_clauses.saturating_add(payloads.len()))?;
            }
            Some(self.vector_parser.embed_payloads(&payloads).await?)
        } else {
            None
        };

        if lexical.is_none() && vector.is_none() {
            return Err(LaurusError::invalid_argument(
                "Query must contain at least one lexical or vector clause",
            ));
        }

        let fusion = if lexical.is_some() && vector.is_some() {
            Some(self.default_fusion)
        } else {
            None
        };

        let query = match (lexical, vector) {
            (Some(lex_query), Some(vec_req)) => SearchQuery::Hybrid {
                lexical: LexicalSearchQuery::Obj(lex_query),
                vector: vec_req.query,
                mode: hybrid_mode,
            },
            (Some(lex_query), None) => SearchQuery::Lexical(LexicalSearchQuery::Obj(lex_query)),
            (None, Some(vec_req)) => SearchQuery::Vector(vec_req.query),
            (None, None) => unreachable!(),
        };

        Ok(SearchRequest {
            query,
            fusion_algorithm: fusion,
            ..Default::default()
        })
    }

    /// The lexical part of `query_str`, as [`Self::parse`] splits it off,
    /// and the mode of the hybrid query it makes when it has a vector part,
    /// with neither part parsed and nothing embedded: a search's spell
    /// correction tries a collation of a [`HybridMode::Union`] query string
    /// on its words alone (Issue #1991).
    ///
    /// # Errors
    ///
    /// As [`Self::parse`] before it parses: a string past the limits set
    /// with [`Self::with_query_limits`], or one whose vector clauses it
    /// refuses.
    pub(crate) fn lexical_part(
        &self,
        query_str: &str,
    ) -> Result<(Option<String>, Option<HybridMode>)> {
        let query_str = query_str.trim();
        if let Some(limits) = &self.query_limits {
            limits.check_query_string(query_str)?;
        }
        let (lexical, vector, mode) = self.split_query(query_str)?;
        Ok((lexical, vector.map(|_| mode)))
    }

    /// Split a query string into lexical and vector portions.
    ///
    /// Uses the set of known vector field names to identify vector clauses.
    /// A clause is considered a vector clause if it starts with a known
    /// vector field name followed by `:`, e.g. `embedding:"text"` or
    /// `embedding:python^0.8`.
    ///
    /// A `+` prefix before a vector field clause (e.g. `+embedding:"text"`)
    /// triggers [`HybridMode::Intersection`], requiring documents to appear
    /// in both lexical and vector results.
    ///
    /// Only what the lexical grammar reads as a clause is a vector clause
    /// (Issue #1751): `embedding:x` inside a quoted lexical phrase is the
    /// phrase's text and stays in the lexical part. A quoted value reads its
    /// escapes as a lexical phrase does, so `embedding:"say \"hi\""` is one
    /// clause (Issue #1758).
    ///
    /// # Errors
    ///
    /// Returns an error if a vector field clause uses the removed `~` marker
    /// (`content:~"text"`), or lexical-only syntax such as proximity/fuzzy
    /// modifiers (`~`) or range queries (`[`/`{`).
    ///
    /// Returns [`LaurusError::InvalidArgument`] if a `-` or `NOT` applies to
    /// a vector clause, before it or before a group around it (Issue #1751),
    /// or if a vector clause takes a constant score `^=`, which only a
    /// lexical clause takes (Issue #580).
    ///
    /// # Returns
    ///
    /// `(lexical, vector, mode)` where either string may be `None`.
    fn split_query(&self, input: &str) -> Result<(Option<String>, Option<String>, HybridMode)> {
        let Some(patterns) = self.vector_patterns.as_deref() else {
            // No vector fields → everything is lexical
            return Ok((Some(input.to_string()), None, HybridMode::Union));
        };

        // Detect lexical-only syntax on vector fields and reject with
        // clear error messages.
        Self::check_unsupported_vector_syntax(input, patterns)?;

        // Vector field clauses with an optional leading `+` prefix (see
        // `VectorClausePatterns::clause` for the groups).
        let vector_re = &patterns.clause;

        // The pattern does not see quotes, groups or prohibitions, so ask the
        // lexical grammar what each match is (Issue #1751). A vector clause
        // that a `-` or `NOT` applies to is rejected before anything is
        // embedded; a match that is the text of a phrase stays lexical.
        let matches: Vec<regex::Captures<'_>> = vector_re.captures_iter(input).collect();
        let roles = match_roles(input, &matches);
        if let Some(i) = roles.iter().position(|role| *role == MatchRole::Prohibited) {
            return Err(LaurusError::invalid_argument(format!(
                "vector clause '{}' cannot be excluded with '-' or 'NOT': a vector search \
                 ranks the documents nearest to the query and has nothing to exclude; \
                 exclude them with a lexical clause or a filter instead",
                &matches[i][3]
            )));
        }
        // A constant score (`^=`, Issue #580) is lexical: a vector clause
        // scores its similarity, weighted by `^`. The pattern stops before
        // the `^=`, which would otherwise reach the lexical parser as a
        // syntax error that does not name the clause.
        if let Some(caps) = matches.iter().zip(&roles).find_map(|(caps, role)| {
            let end = caps.get(0).map_or(0, |m| m.end());
            (*role == MatchRole::Clause && input[end..].starts_with("^=")).then_some(caps)
        }) {
            return Err(LaurusError::invalid_argument(format!(
                "vector clause '{}' cannot take a constant score '^=', which only a lexical \
                 clause takes; weight it with '^' instead",
                &caps[3]
            )));
        }

        let mut vector_clauses: Vec<String> = Vec::new();
        let mut has_required = false;
        for (caps, role) in matches.iter().zip(&roles) {
            if *role == MatchRole::Clause {
                has_required |= caps.get(2).is_some();
                vector_clauses.push(caps[3].to_string());
            }
        }

        // Remove the clauses (including `+`) but keep the clause start, so a
        // `(` before a clause still belongs to the lexical part. A match that
        // is text stays as written. `replace_all` visits the matches in the
        // order `captures_iter` gave them.
        let mut role = roles.iter();
        let lexical_raw = vector_re.replace_all(input, |caps: &regex::Captures<'_>| {
            if role.next() == Some(&MatchRole::Text) {
                caps[0].to_string()
            } else {
                format!("{} ", &caps[1])
            }
        });
        let lexical_cleaned = clean_lexical_string(&lexical_raw);

        let lexical = if lexical_cleaned.is_empty() {
            None
        } else {
            Some(lexical_cleaned)
        };

        let vector = if vector_clauses.is_empty() {
            None
        } else {
            Some(vector_clauses.join(" "))
        };

        let mode = if has_required {
            HybridMode::Intersection
        } else {
            HybridMode::Union
        };

        Ok((lexical, vector, mode))
    }

    /// Reject field references that name a field outside the schema.
    ///
    /// Walks the parsed lexical query tree using
    /// [`Query::collect_field_refs`](crate::lexical::query::Query::collect_field_refs),
    /// gathers every field name reachable from the root (including those
    /// nested inside boolean / span / advanced composite queries), and
    /// verifies each against [`known_fields`](Self::known_fields). When
    /// `known_fields` is empty (the default, used by unit tests) no
    /// validation is performed, so callers that did not supply a field set
    /// are unaffected.
    ///
    /// Unlike the previous regex-based heuristic, this approach:
    ///
    /// - Sees only resolved field references — no false positives from
    ///   `identifier:` tokens that appear inside quoted phrase literals or
    ///   range expressions like `[A TO Z]`.
    /// - Detects every leaf reference inside arbitrarily-nested boolean and
    ///   span constructs.
    /// - Allows users to declare fields named `AND`, `OR`, `NOT`, `TO` (or
    ///   any other former reserved keyword) without the validator silently
    ///   skipping them.
    ///
    /// # Arguments
    ///
    /// * `query` - The parsed lexical query whose field references should
    ///   be validated.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::invalid_argument`] listing the multi-vector
    /// fields referenced, or else the unknown field names found, in
    /// deterministic (sorted) order.
    fn validate_field_refs(&self, query: &dyn crate::lexical::query::Query) -> Result<()> {
        if self.known_fields.is_empty() && self.multi_vector_fields.is_empty() {
            return Ok(());
        }

        let mut refs: HashSet<String> = HashSet::new();
        query.collect_field_refs(&mut refs);

        let mut multi_vector: Vec<&String> = refs
            .iter()
            .filter(|f| self.multi_vector_fields.contains(*f))
            .collect();
        if !multi_vector.is_empty() {
            multi_vector.sort();
            return Err(LaurusError::invalid_argument(format!(
                "query references multi-vector field(s) {multi_vector:?}; they hold token \
                 vectors for late-interaction rescoring and cannot be queried directly"
            )));
        }
        if self.known_fields.is_empty() {
            return Ok(());
        }

        let mut unknown: Vec<String> = refs
            .into_iter()
            .filter(|f| !self.known_fields.contains(f))
            .collect();

        if unknown.is_empty() {
            Ok(())
        } else {
            unknown.sort();
            Err(LaurusError::invalid_argument(format!(
                "query references unknown field(s) {unknown:?}; \
                 declare them in the schema or check for typos"
            )))
        }
    }

    /// Check for lexical-only syntax used on vector fields and return a
    /// descriptive error if found.
    ///
    /// Detects:
    /// - The removed `~` vector marker: `content:~"text"`, `content:~word`
    /// - Proximity/fuzzy modifiers: `content:"text"~2`, `content:word~`
    /// - Range queries: `content:[A TO Z]`, `content:{100 TO 500}`
    ///
    /// # Arguments
    ///
    /// * `input` - The DSL string.
    /// * `patterns` - The patterns of the schema's vector fields.
    fn check_unsupported_vector_syntax(input: &str, patterns: &VectorClausePatterns) -> Result<()> {
        // Removed vector marker: vector_field:~value (Issue #1495). The vector
        // clause pattern takes no `~` value, so without this check the clause
        // reaches the lexical parser and fails with an error that does not
        // name the marker. Most queries have no `:~`, so they skip the regex.
        if input.contains(":~")
            && let Some(caps) = patterns.removed_marker().captures(input)
        {
            return Err(removed_marker_error(caps.get(1).unwrap().as_str()));
        }

        // Proximity/fuzzy: vector_field:value~[digits]
        if let Some(caps) = patterns.proximity_or_fuzzy.captures(input) {
            let clause = caps.get(1).unwrap().as_str();
            let modifier = caps.get(2).unwrap().as_str();
            return Err(LaurusError::invalid_argument(format!(
                "Proximity/fuzzy modifier '{modifier}' is not supported on vector field \
                 clause '{clause}'. The '~' modifier is only valid for lexical queries \
                 (e.g. \"term~2\" for fuzzy, '\"phrase\"~10' for proximity)."
            )));
        }

        // Range queries: vector_field:[...] or vector_field:{...}
        if let Some(caps) = patterns.range.captures(input) {
            let field = caps.get(1).unwrap().as_str();
            let bracket = caps.get(2).unwrap().as_str();
            let kind = if bracket == "[" {
                "inclusive range ([...TO...])"
            } else {
                "exclusive range ({...TO...})"
            };
            return Err(LaurusError::invalid_argument(format!(
                "Range query on vector field '{field}' is not supported. \
                 The {kind} syntax is only valid for lexical fields."
            )));
        }

        Ok(())
    }
}

/// What a match of the vector clause pattern is, as the lexical grammar
/// reads it (Issue #1751).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatchRole {
    /// A vector clause.
    Clause,
    /// A vector clause that a `-` or `NOT` applies to, before it or before a
    /// group around it.
    Prohibited,
    /// Text of a lexical clause: inside a phrase, a range or a field's value.
    Text,
}

/// The term that stands for the `index`-th match in the copy
/// [`match_roles`] parses: letters, digits and `_`, a term of its own.
fn match_placeholder(index: usize) -> String {
    format!("__laurus_vector_clause_{index}__")
}

/// What each of `matches` (of the vector clause pattern in `input`) is
/// (Issue #1751).
///
/// In a copy of `input` each match, with its `+`, becomes a placeholder
/// term, and the lexical grammar alone reads the copy ([`bare_terms`]): a
/// placeholder that is a term with no field is a vector clause, prohibited
/// if a `-` or `NOT` applies to it or to a group around it, and any other
/// match is the text of a lexical clause. If the grammar cannot read the
/// copy, every match is a vector clause, as before; the lexical parse then
/// reports the error.
fn match_roles(input: &str, matches: &[regex::Captures<'_>]) -> Vec<MatchRole> {
    let mut copy = String::with_capacity(input.len());
    let mut end = 0;
    for (index, caps) in matches.iter().enumerate() {
        // Group 2 is the optional `+`, group 3 the clause.
        let start = caps
            .get(2)
            .or_else(|| caps.get(3))
            .map_or(end, |m| m.start());
        copy.push_str(&input[end..start]);
        copy.push_str(&match_placeholder(index));
        end = caps.get(0).map_or(start, |m| m.end());
    }
    copy.push_str(&input[end..]);

    let Ok(terms) = bare_terms(&copy) else {
        return vec![MatchRole::Clause; matches.len()];
    };
    (0..matches.len())
        .map(|index| {
            let placeholder = match_placeholder(index);
            match terms.iter().find(|term| term.text == placeholder) {
                Some(term) if term.prohibited => MatchRole::Prohibited,
                Some(_) => MatchRole::Clause,
                None => MatchRole::Text,
            }
        })
        .collect()
}

/// Clean up a lexical query string after vector clause removal.
///
/// Handles:
/// 1. Collapse multiple whitespace into single space
/// 2. Remove empty groups (`( )`, optionally `+`/`-` prefixed) left behind
///    when a vector clause is extracted from inside a boolean group, e.g.
///    `+(embedding:"...")` → `+( )` (GitHub issue #983)
/// 3. Remove leading/trailing boolean operators (`AND`, `OR`)
/// 4. Collapse consecutive boolean operators (AND AND → AND)
///
/// Only `AND` and `OR` in capitals are operators (Issue #1747), so an `and`
/// or `Or` is a term and stays. A `NOT` stays too: a `-` or `NOT` before a
/// vector clause is not handled here.
fn clean_lexical_string(s: &str) -> String {
    // The lexical grammar's `boolean_op`, which takes them only in capitals.
    let is_boolean_op = |token: &str| token == "AND" || token == "OR";

    static WHITESPACE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());
    static EMPTY_GROUP_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[+-]?\(\s*\)").unwrap());

    // Collapse multiple whitespace
    let mut s = WHITESPACE_RE.replace_all(s, " ").into_owned();

    // Strip empty groups, looping so nested leftovers like `+( ( ) )`
    // collapse completely. Non-empty parentheses (boolean groups,
    // `geo_bbox(...)` arguments) never match.
    loop {
        let stripped = EMPTY_GROUP_RE.replace_all(&s, " ");
        if stripped == s {
            break;
        }
        s = stripped.into_owned();
    }

    let s = s.trim();

    if s.is_empty() {
        return String::new();
    }

    // Split into tokens and filter out dangling boolean operators
    let tokens: Vec<&str> = s.split_whitespace().collect();
    let mut result: Vec<&str> = Vec::new();

    for token in &tokens {
        if is_boolean_op(token) {
            // Only add boolean operator if there's a preceding non-boolean token
            // and the previous token is not already a boolean operator.
            if !result.is_empty() {
                let last = result.last().unwrap();
                if !is_boolean_op(last) {
                    result.push(token);
                }
                // else: skip consecutive boolean operator
            }
            // else: skip leading boolean operator
        } else {
            result.push(token);
        }
    }

    // Remove trailing boolean operator
    if let Some(last) = result.last()
        && is_boolean_op(last)
    {
        result.pop();
    }

    result.join(" ")
}

#[cfg(test)]
mod tests {
    use std::any::Any;
    use std::sync::Arc;

    use async_trait::async_trait;

    use super::*;
    use crate::analysis::analyzer::standard::StandardAnalyzer;
    use crate::embedding::embedder::{EmbedInput, EmbedInputType, Embedder};
    use crate::engine::search::VectorSearchQuery;
    use crate::error::Result as IrisResult;
    use crate::vector::core::vector::Vector;
    use crate::vector::store::request::QueryVector;

    /// Mock embedder that returns a zero vector of dimension 4.
    #[derive(Debug)]
    struct MockEmbedder;

    #[async_trait]
    impl Embedder for MockEmbedder {
        async fn embed(&self, _input: &EmbedInput<'_>) -> IrisResult<Vector> {
            Ok(Vector::new(vec![0.0; 4]))
        }
        fn supported_input_types(&self) -> Vec<EmbedInputType> {
            vec![EmbedInputType::Text]
        }
        fn name(&self) -> &str {
            "mock"
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    /// Assert that the request contains a lexical-only query.
    fn assert_lexical_only(request: &SearchRequest) {
        assert!(matches!(request.query, SearchQuery::Lexical(_)));
    }

    /// Assert that the request contains a vector-only query and return a
    /// reference to the vector query.
    fn assert_vector_only(request: &SearchRequest) -> &VectorSearchQuery {
        match &request.query {
            SearchQuery::Vector(v) => v,
            _ => panic!("Expected SearchQuery::Vector"),
        }
    }

    /// Assert that the request contains a hybrid query and return references
    /// to the lexical and vector components along with the hybrid mode.
    fn assert_hybrid(
        request: &SearchRequest,
    ) -> (&LexicalSearchQuery, &VectorSearchQuery, &HybridMode) {
        match &request.query {
            SearchQuery::Hybrid {
                lexical,
                vector,
                mode,
            } => (lexical, vector, mode),
            _ => panic!("Expected SearchQuery::Hybrid"),
        }
    }

    /// Extract the query vectors from a vector search query.
    fn get_vectors(vq: &VectorSearchQuery) -> &Vec<QueryVector> {
        match vq {
            VectorSearchQuery::Vectors(v) => v,
            _ => panic!("Expected VectorSearchQuery::Vectors"),
        }
    }

    fn make_parser() -> UnifiedQueryParser {
        let analyzer = Arc::new(StandardAnalyzer::new().unwrap());
        let lexical = LexicalQueryParser::new(analyzer).with_default_field("title");
        let embedder: Arc<dyn Embedder> = Arc::new(MockEmbedder);
        let vector = VectorQueryParser::new(embedder).with_default_field("content");
        let vector_fields: HashSet<String> = ["content".to_string()].into_iter().collect();
        UnifiedQueryParser::new(lexical, vector, vector_fields)
    }

    #[tokio::test]
    async fn test_lexical_only() {
        let parser = make_parser();
        let request = parser.parse("title:hello").await.unwrap();

        assert_lexical_only(&request);
        assert!(request.fusion_algorithm.is_none());
    }

    /// A vector clause extracted from inside a boolean group must not
    /// leave an unparsable empty group (`+( )`) behind in the lexical
    /// portion (GitHub issue #983).
    #[tokio::test]
    async fn test_vector_clause_inside_group_leaves_valid_lexical() {
        let parser = make_parser();
        let request = parser
            .parse(r#"+(content:"cats") +title:hello"#)
            .await
            .unwrap();

        assert!(
            matches!(request.query, SearchQuery::Hybrid { .. }),
            "group-wrapped vector clause plus lexical clause must parse as hybrid"
        );
    }

    /// A query that is nothing but a group-wrapped vector clause reduces
    /// to a pure vector query once the empty group is stripped.
    #[tokio::test]
    async fn test_vector_clause_alone_inside_group_is_pure_vector() {
        let parser = make_parser();
        let request = parser.parse(r#"+(content:"cats")"#).await.unwrap();

        assert_vector_only(&request);
    }

    #[tokio::test]
    async fn test_vector_only_quoted() {
        let parser = make_parser();
        let request = parser.parse(r#"content:"cats""#).await.unwrap();

        let vq = assert_vector_only(&request);
        assert!(request.fusion_algorithm.is_none());

        let vecs = get_vectors(vq);
        assert_eq!(vecs.len(), 1);
        assert_eq!(vecs[0].fields.as_ref().unwrap()[0], "content");
    }

    #[tokio::test]
    async fn test_vector_only_unquoted() {
        let parser = make_parser();
        let request = parser.parse("content:cats").await.unwrap();

        let vq = assert_vector_only(&request);
        let vecs = get_vectors(vq);
        assert_eq!(vecs.len(), 1);
        assert_eq!(vecs[0].fields.as_ref().unwrap()[0], "content");
    }

    #[tokio::test]
    async fn test_hybrid() {
        let parser = make_parser();
        let request = parser.parse(r#"title:hello content:"cats""#).await.unwrap();

        assert_hybrid(&request);
        assert!(request.fusion_algorithm.is_some());

        // Fusion defaults to RRF
        if let Some(FusionAlgorithm::RRF { k }) = request.fusion_algorithm {
            assert!((k - 60.0).abs() < f64::EPSILON);
        } else {
            panic!("Expected RRF fusion");
        }
    }

    #[tokio::test]
    async fn test_hybrid_unquoted_vector() {
        let parser = make_parser();
        let request = parser.parse("title:hello content:cats").await.unwrap();

        assert_hybrid(&request);
    }

    #[tokio::test]
    async fn test_vector_with_boost() {
        let parser = make_parser();
        let request = parser.parse(r#"content:"text"^0.8"#).await.unwrap();

        let vq = assert_vector_only(&request);
        let vecs = get_vectors(vq);
        assert!((vecs[0].weight - 0.8).abs() < f32::EPSILON);
    }

    #[tokio::test]
    async fn test_unquoted_vector_with_boost() {
        let parser = make_parser();
        let request = parser.parse("content:python^0.8").await.unwrap();

        let vq = assert_vector_only(&request);
        let vecs = get_vectors(vq);
        assert!((vecs[0].weight - 0.8).abs() < f32::EPSILON);
    }

    #[tokio::test]
    async fn test_multiple_vector_clauses() {
        let analyzer = Arc::new(StandardAnalyzer::new().unwrap());
        let lexical = LexicalQueryParser::new(analyzer).with_default_field("title");
        let embedder: Arc<dyn Embedder> = Arc::new(MockEmbedder);
        let vector = VectorQueryParser::new(embedder);
        let vector_fields: HashSet<String> =
            ["a".to_string(), "b".to_string()].into_iter().collect();
        let parser = UnifiedQueryParser::new(lexical, vector, vector_fields);

        let request = parser.parse(r#"a:"x" b:"y"^0.5"#).await.unwrap();

        let vq = assert_vector_only(&request);
        let vecs = get_vectors(vq);
        assert_eq!(vecs.len(), 2);
        assert_eq!(vecs[0].fields.as_ref().unwrap()[0], "a");
        assert_eq!(vecs[1].fields.as_ref().unwrap()[0], "b");
        assert!((vecs[1].weight - 0.5).abs() < f32::EPSILON);
    }

    #[tokio::test]
    async fn test_lexical_and_with_vector() {
        let parser = make_parser();
        let request = parser
            .parse(r#"title:hello AND title:world content:"cats""#)
            .await
            .unwrap();

        assert_hybrid(&request);
        assert!(request.fusion_algorithm.is_some());
    }

    #[tokio::test]
    async fn test_vector_between_and() {
        let parser = make_parser();
        // After removing content:"cats", we get "title:hello AND AND title:world"
        // which should be cleaned to "title:hello AND title:world"
        let request = parser
            .parse(r#"title:hello AND content:"cats" AND title:world"#)
            .await
            .unwrap();

        assert_hybrid(&request);
    }

    #[tokio::test]
    async fn test_empty_query_error() {
        let parser = make_parser();
        assert!(parser.parse("").await.is_err());
        assert!(parser.parse("   ").await.is_err());
    }

    #[tokio::test]
    async fn test_custom_fusion() {
        let analyzer = Arc::new(StandardAnalyzer::new().unwrap());
        let lexical = LexicalQueryParser::new(analyzer).with_default_field("title");
        let embedder: Arc<dyn Embedder> = Arc::new(MockEmbedder);
        let vector = VectorQueryParser::new(embedder).with_default_field("content");
        let vector_fields: HashSet<String> = ["content".to_string()].into_iter().collect();
        let parser = UnifiedQueryParser::new(lexical, vector, vector_fields).with_fusion(
            FusionAlgorithm::WeightedSum {
                lexical_weight: 0.7,
                vector_weight: 0.3,
            },
        );

        let request = parser.parse(r#"title:hello content:"cats""#).await.unwrap();

        if let Some(FusionAlgorithm::WeightedSum {
            lexical_weight,
            vector_weight,
        }) = request.fusion_algorithm
        {
            assert!((lexical_weight - 0.7).abs() < f32::EPSILON);
            assert!((vector_weight - 0.3).abs() < f32::EPSILON);
        } else {
            panic!("Expected WeightedSum fusion");
        }
    }

    #[tokio::test]
    async fn test_unicode_vector_text() {
        let parser = make_parser();
        let request = parser.parse(r#"content:"日本語テスト""#).await.unwrap();

        let vq = assert_vector_only(&request);
        let vecs = get_vectors(vq);
        assert_eq!(vecs.len(), 1);
        assert_eq!(vecs[0].fields.as_ref().unwrap()[0], "content");
        assert_eq!(vecs[0].vector.dimension(), 4);
    }

    #[tokio::test]
    async fn test_no_vector_fields_all_lexical() {
        let analyzer = Arc::new(StandardAnalyzer::new().unwrap());
        let lexical = LexicalQueryParser::new(analyzer).with_default_field("title");
        let embedder: Arc<dyn Embedder> = Arc::new(MockEmbedder);
        let vector = VectorQueryParser::new(embedder);
        let parser = UnifiedQueryParser::new(lexical, vector, HashSet::new());

        let request = parser.parse("title:hello").await.unwrap();
        assert_lexical_only(&request);
    }

    // -- Tests for proximity/fuzzy modifier rejection on vector fields --

    #[tokio::test]
    async fn test_vector_field_with_proximity_error() {
        let parser = make_parser();
        let result = parser.parse(r#"content:"hello world"~2"#).await;
        assert!(result.is_err());
        let msg = result.err().unwrap().to_string();
        assert!(msg.contains("Proximity/fuzzy modifier"), "got: {msg}");
        assert!(msg.contains("content:"), "got: {msg}");
    }

    #[tokio::test]
    async fn test_vector_field_with_fuzzy_error() {
        let parser = make_parser();
        let result = parser.parse("content:python~2").await;
        assert!(result.is_err());
        let msg = result.err().unwrap().to_string();
        assert!(msg.contains("Proximity/fuzzy modifier"), "got: {msg}");
    }

    #[tokio::test]
    async fn test_vector_field_with_tilde_only_error() {
        let parser = make_parser();
        let result = parser.parse("content:python~").await;
        assert!(result.is_err());
        let msg = result.err().unwrap().to_string();
        assert!(msg.contains("Proximity/fuzzy modifier"), "got: {msg}");
    }

    #[tokio::test]
    async fn test_vector_field_with_inclusive_range_error() {
        let parser = make_parser();
        let result = parser.parse("content:[A TO Z]").await;
        assert!(result.is_err());
        let msg = result.err().unwrap().to_string();
        assert!(msg.contains("Range query"), "got: {msg}");
        assert!(msg.contains("content"), "got: {msg}");
        assert!(msg.contains("inclusive"), "got: {msg}");
    }

    #[tokio::test]
    async fn test_vector_field_with_exclusive_range_error() {
        let parser = make_parser();
        let result = parser.parse("content:{100 TO 500}").await;
        assert!(result.is_err());
        let msg = result.err().unwrap().to_string();
        assert!(msg.contains("Range query"), "got: {msg}");
        assert!(msg.contains("exclusive"), "got: {msg}");
    }

    #[tokio::test]
    async fn test_lexical_field_range_still_works() {
        // title is a lexical field — range should work fine
        let parser = make_parser();
        let request = parser.parse("title:[A TO Z]").await.unwrap();
        assert_lexical_only(&request);
    }

    #[tokio::test]
    async fn test_lexical_field_fuzzy_still_works() {
        // title is a lexical field — fuzzy should work fine
        let parser = make_parser();
        let request = parser.parse("title:hello~2").await.unwrap();
        assert_lexical_only(&request);
    }

    #[tokio::test]
    async fn test_tilde_inside_quotes_is_valid_vector_text() {
        // ~2 is inside quotes — treated as literal text for embedding
        let parser = make_parser();
        let request = parser.parse(r#"content:"python~2""#).await.unwrap();
        let vq = assert_vector_only(&request);
        let vecs = get_vectors(vq);
        assert_eq!(vecs.len(), 1);
        assert_eq!(vecs[0].fields.as_ref().unwrap()[0], "content");
    }

    // -- Tests for the removed `~` vector marker (Issue #1495) --

    /// `vector_field:~"text"` used to reach the lexical parser and fail with
    /// `expected field_value`; now the error names the removed marker and the
    /// clause.
    #[tokio::test]
    async fn test_vector_field_with_removed_marker_error() {
        let parser = make_parser();
        for query in [
            r#"content:~"cute kitten""#,
            "content:~kitten",
            r#"title:hello +content:~"cute kitten"^0.8"#,
        ] {
            let Err(err) = parser.parse(query).await else {
                panic!("{query}: the removed marker must be rejected");
            };
            assert!(
                matches!(err, LaurusError::InvalidArgument(_)),
                "{query}: got {err:?}"
            );
            let msg = err.to_string();
            assert!(msg.contains("'~' marker"), "{query}: got {msg}");
            assert!(msg.contains("'content:~"), "{query}: got {msg}");
        }
    }

    /// A `~` after whitespace is the lexical fuzzy modifier of the term
    /// before it, and a quoted vector value may start with `~`: neither is
    /// the removed marker.
    #[tokio::test]
    async fn test_tilde_that_is_not_the_removed_marker_still_parses() {
        let parser = make_parser();
        let request = parser.parse("title:rust ~2").await.unwrap();
        assert_lexical_only(&request);

        let request = parser.parse(r#"content:"~kitten""#).await.unwrap();
        let vq = assert_vector_only(&request);
        assert_eq!(get_vectors(vq).len(), 1);
    }

    // -- Tests for HybridMode (AND/OR semantics) --

    #[tokio::test]
    async fn test_hybrid_union_by_default() {
        let parser = make_parser();
        let request = parser.parse(r#"title:hello content:"cats""#).await.unwrap();
        let (_, _, mode) = assert_hybrid(&request);
        assert_eq!(*mode, HybridMode::Union);
    }

    #[tokio::test]
    async fn test_hybrid_intersection_with_plus_vector() {
        let parser = make_parser();
        let request = parser
            .parse(r#"title:hello +content:"cats""#)
            .await
            .unwrap();
        let (_, _, mode) = assert_hybrid(&request);
        assert_eq!(*mode, HybridMode::Intersection);
    }

    #[tokio::test]
    async fn test_hybrid_intersection_plus_on_both() {
        // + on lexical field is preserved for the lexical parser;
        // + on vector field triggers Intersection mode.
        let parser = make_parser();
        let request = parser
            .parse(r#"+title:hello +content:"cats""#)
            .await
            .unwrap();
        let (_, _, mode) = assert_hybrid(&request);
        assert_eq!(*mode, HybridMode::Intersection);
    }

    #[tokio::test]
    async fn test_hybrid_intersection_unquoted_vector() {
        let parser = make_parser();
        let request = parser.parse("title:hello +content:cats").await.unwrap();
        let (_, _, mode) = assert_hybrid(&request);
        assert_eq!(*mode, HybridMode::Intersection);
    }

    #[tokio::test]
    async fn test_vector_only_with_plus_stays_vector() {
        // + on a vector-only query (no lexical part) → still vector-only, not hybrid
        let parser = make_parser();
        let request = parser.parse(r#"+content:"cats""#).await.unwrap();
        // No lexical component, so it's vector-only (mode is irrelevant)
        assert_vector_only(&request);
    }

    // -- Tests for clean_lexical_string helper --

    #[test]
    fn test_clean_leading_boolean() {
        assert_eq!(clean_lexical_string("AND hello"), "hello");
        assert_eq!(clean_lexical_string("OR hello"), "hello");
    }

    #[test]
    fn test_clean_trailing_boolean() {
        assert_eq!(clean_lexical_string("hello AND"), "hello");
        assert_eq!(clean_lexical_string("hello OR"), "hello");
    }

    #[test]
    fn test_clean_consecutive_boolean() {
        assert_eq!(
            clean_lexical_string("hello AND AND world"),
            "hello AND world"
        );
        assert_eq!(clean_lexical_string("hello OR OR world"), "hello OR world");
        assert_eq!(
            clean_lexical_string("hello AND OR world"),
            "hello AND world"
        );
    }

    /// Issue #1747: only `AND` and `OR` in capitals are operators, so an
    /// `and` or `or` in another case is a term and stays, at an edge or
    /// next to an operator.
    #[test]
    fn test_clean_keeps_and_or_in_another_case() {
        assert_eq!(clean_lexical_string("and hello or"), "and hello or");
        assert_eq!(clean_lexical_string("Or hello And"), "Or hello And");
        assert_eq!(
            clean_lexical_string("hello AND and world"),
            "hello AND and world"
        );
    }

    #[test]
    fn test_clean_multiple_spaces() {
        assert_eq!(clean_lexical_string("hello   world"), "hello world");
    }

    #[test]
    fn test_clean_empty() {
        assert_eq!(clean_lexical_string(""), "");
        assert_eq!(clean_lexical_string("   "), "");
        assert_eq!(clean_lexical_string("AND"), "");
        assert_eq!(clean_lexical_string("AND OR"), "");
    }

    /// Empty groups left behind by vector-clause extraction must be
    /// stripped so the remaining lexical string still parses
    /// (GitHub issue #983).
    #[test]
    fn test_clean_empty_group() {
        assert_eq!(
            clean_lexical_string("+( ) +location:geo_bbox(35.6, 139.5, 35.8, 140.0)"),
            "+location:geo_bbox(35.6, 139.5, 35.8, 140.0)"
        );
        assert_eq!(clean_lexical_string("( )"), "");
        assert_eq!(clean_lexical_string("-( ) foo"), "foo");
    }

    /// Nested leftovers like `+( ( ) )` must collapse completely.
    #[test]
    fn test_clean_nested_empty_group() {
        assert_eq!(clean_lexical_string("foo +( ( ) )"), "foo");
        assert_eq!(clean_lexical_string("+( ( ) )"), "");
    }

    /// Removing an empty group can expose a dangling trailing operator,
    /// which must also be dropped.
    #[test]
    fn test_clean_empty_group_exposes_trailing_operator() {
        assert_eq!(clean_lexical_string("foo AND ( )"), "foo");
    }

    // -- Field-reference validation (parse-tree walking) --

    /// Build a parser that knows the given lexical field set, so
    /// `validate_field_refs` is active.
    fn make_parser_with_known_fields(fields: &[&str]) -> UnifiedQueryParser {
        let analyzer = Arc::new(StandardAnalyzer::new().unwrap());
        let lexical = LexicalQueryParser::new(analyzer).with_default_field(fields[0]);
        let embedder: Arc<dyn Embedder> = Arc::new(MockEmbedder);
        let vector = VectorQueryParser::new(embedder);
        let known_fields: HashSet<String> = fields.iter().map(|s| s.to_string()).collect();
        UnifiedQueryParser::new(lexical, vector, HashSet::new()).with_known_fields(known_fields)
    }

    #[tokio::test]
    async fn validate_accepts_declared_field() {
        let parser = make_parser_with_known_fields(&["title", "body"]);
        parser.parse("title:hello").await.unwrap();
        parser.parse("body:world").await.unwrap();
    }

    /// #1177: a clause naming a multi-vector field is rejected with a clear
    /// error instead of being parsed as a lexical term that matches nothing.
    #[tokio::test]
    async fn validate_rejects_multi_vector_field_reference() {
        let parser = make_parser_with_known_fields(&["title", "tokens"])
            .with_multi_vector_fields(["tokens".to_string()].into_iter().collect());
        parser.parse("title:hello").await.unwrap();
        for query in ["tokens:hello", "title:hello AND tokens:\"some text\""] {
            let err = match parser.parse(query).await {
                Ok(_) => panic!("expected error for {query}"),
                Err(e) => e,
            };
            let msg = err.to_string();
            assert!(msg.contains("multi-vector field(s) [\"tokens\"]"), "{msg}");
        }
    }

    #[tokio::test]
    async fn validate_rejects_typo_with_sorted_message() {
        let parser = make_parser_with_known_fields(&["title", "body"]);
        let err = match parser.parse("titl:hello").await {
            Ok(_) => panic!("expected error for typo'd field"),
            Err(e) => e,
        };
        let msg = err.to_string();
        assert!(msg.contains("titl"), "{msg}");
        assert!(msg.contains("unknown field"), "{msg}");
    }

    #[tokio::test]
    async fn validate_collects_all_unknowns_sorted() {
        let parser = make_parser_with_known_fields(&["title"]);
        let err = match parser.parse("foo:hello AND bar:world").await {
            Ok(_) => panic!("expected error"),
            Err(e) => e,
        };
        let msg = err.to_string();
        // Both unknown fields appear, in sorted order (`bar` before `foo`).
        let foo_pos = msg
            .find("foo")
            .unwrap_or_else(|| panic!("foo present: {msg}"));
        let bar_pos = msg
            .find("bar")
            .unwrap_or_else(|| panic!("bar present: {msg}"));
        assert!(bar_pos < foo_pos, "expected sorted order: {msg}");
    }

    #[tokio::test]
    async fn validate_recurses_into_boolean_clauses() {
        let parser = make_parser_with_known_fields(&["title", "body", "tag"]);
        // Nested boolean: should walk every leaf.
        parser
            .parse("(title:foo AND body:bar) OR tag:baz")
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn validate_detects_unknown_inside_nested_boolean() {
        let parser = make_parser_with_known_fields(&["title", "body"]);
        let err = match parser.parse("(title:foo AND body:bar) OR tag:baz").await {
            Ok(_) => panic!("expected error for nested unknown"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("tag"), "{err}");
    }

    #[tokio::test]
    async fn validate_does_not_inspect_quoted_phrases() {
        // The phrase contains `bar:` literally, which the previous regex
        // pre-stripped. With AST walking it never reaches the field check
        // because the parsed query targets only the surrounding `title`.
        let parser = make_parser_with_known_fields(&["title"]);
        parser.parse(r#"title:"foo bar:baz qux""#).await.unwrap();
    }

    #[tokio::test]
    async fn validate_allows_field_named_and() {
        // A field literally named `AND` (or `OR` / `NOT` / `TO`) was
        // skipped by the old regex via its keyword allow-list, which made
        // typos in those names invisible. The AST walk treats them as
        // ordinary identifiers and validates them like any other field.
        let parser = make_parser_with_known_fields(&["AND", "title"]);
        parser.parse("AND:hello").await.unwrap();
    }

    #[tokio::test]
    async fn validate_allows_field_named_to() {
        let parser = make_parser_with_known_fields(&["TO", "title"]);
        parser.parse("TO:hello").await.unwrap();
    }

    #[tokio::test]
    async fn validate_does_not_misinterpret_range_to_keyword() {
        // `[A TO Z]` is a range literal; `TO` inside it is a separator,
        // not a field reference. The walker never sees `TO` as a field
        // name because it walks the parsed RangeQuery, not the source
        // string.
        let parser = make_parser_with_known_fields(&["title"]);
        parser.parse("title:[A TO Z]").await.unwrap();
    }

    /// Numeric ranges parse to `NumericRangeQuery` and `?`/`*` terms to
    /// `WildcardQuery`; both must report their field through
    /// `Query::field()` so a misspelled field is rejected exactly like it
    /// is for a plain term (#1131).
    #[tokio::test]
    async fn validate_rejects_unknown_field_in_numeric_range_and_wildcard_terms() {
        let parser = make_parser_with_known_fields(&["title", "price"]);
        for dsl in ["pric:[1 TO 10]", "titl:fo?"] {
            let err = match parser.parse(dsl).await {
                Ok(_) => panic!("expected an unknown-field error for {dsl}"),
                Err(e) => e,
            };
            assert!(err.to_string().contains("unknown field"), "{dsl}: {err}");
        }
        // The declared spellings still parse.
        parser.parse("price:[1 TO 10]").await.unwrap();
        parser.parse("title:fo?").await.unwrap();
    }

    #[tokio::test]
    async fn validate_skipped_when_known_fields_empty() {
        // The default parser has an empty `known_fields` set, so the
        // unknown field name `anything_goes` does not raise a validation
        // error. (Whether the underlying lexical parser succeeds is
        // independent — using a known-default field keeps the test
        // focused on the validation skip behaviour.)
        let parser = make_parser();
        // `make_parser` uses default field "title", so this query parses
        // successfully and the lexical AST targets only `title`.
        parser.parse("title:anything_goes").await.unwrap();
    }

    /// Issue #1373: a lexical field whose name ends with a vector field's
    /// name (`content` here) is not a vector clause. The vector-clause regex
    /// had no boundary before the field name, so `subcontent:hello` was
    /// split into a vector clause `content:hello` and a lexical `sub`.
    #[tokio::test]
    async fn test_vector_field_name_inside_a_longer_field_name_is_lexical() {
        let parser = make_parser();
        for query in ["subcontent:hello", "my.content:hello", "x_content:hello"] {
            let request = parser
                .parse(query)
                .await
                .unwrap_or_else(|e| panic!("{query}: {e:?}"));
            assert!(
                matches!(request.query, SearchQuery::Lexical(_)),
                "{query} must stay lexical, got {:?}",
                request.query
            );
        }
    }

    /// Issue #1373: lexical-only syntax on such a field is not rejected as
    /// vector syntax.
    #[tokio::test]
    async fn test_lexical_syntax_on_a_longer_field_name_is_not_rejected() {
        let parser = make_parser();
        for query in ["subcontent:hello~2", "subcontent:[a TO z]"] {
            let request = parser
                .parse(query)
                .await
                .unwrap_or_else(|e| panic!("{query} must not be rejected: {e:?}"));
            assert!(
                matches!(request.query, SearchQuery::Lexical(_)),
                "{query} must stay lexical, got {:?}",
                request.query
            );
        }
    }

    /// Issue #1373: a vector clause still splits after every character that
    /// cannot be part of a field name: start, whitespace, `(`, `+`. After a
    /// `-` it is a prohibited vector clause, which is rejected (Issue #1751,
    /// `test_prohibited_vector_clause_is_rejected`).
    #[tokio::test]
    async fn test_vector_clause_boundaries_still_split() {
        let parser = make_parser();
        for query in [
            "content:cats",
            "title:hello content:cats",
            r#"(content:"cats")"#,
            "+content:cats",
        ] {
            let request = parser
                .parse(query)
                .await
                .unwrap_or_else(|e| panic!("{query}: {e:?}"));
            assert!(
                !matches!(request.query, SearchQuery::Lexical(_)),
                "{query} must contain a vector clause, got {:?}",
                request.query
            );
        }
    }

    /// Issue #1377: an unquoted vector value ends at a parenthesis, so a
    /// clause can close a group. The value pattern used to take the `)`
    /// (`cats)`), leaving a lone `(` the lexical parser rejected.
    #[tokio::test]
    async fn test_unquoted_vector_clause_closing_a_group() {
        let parser = make_parser();
        let cases = [
            ("(content:cats)", None, "content:cats"),
            ("(content:cats^0.5)", None, "content:cats^0.5"),
            (
                "title:hello OR (content:cats)",
                Some("title:hello"),
                "content:cats",
            ),
            (
                "+(content:cats) +title:hello",
                Some("+title:hello"),
                "content:cats",
            ),
        ];
        for (query, lexical, vector) in cases {
            let (lexical_part, vector_part, _) = parser.split_query(query).unwrap();
            assert_eq!(lexical_part.as_deref(), lexical, "{query}");
            assert_eq!(vector_part.as_deref(), Some(vector), "{query}");
            parser
                .parse(query)
                .await
                .unwrap_or_else(|e| panic!("{query} must parse: {e:?}"));
        }
    }

    /// Issue #1751: a vector clause that a `-` or `NOT` applies to, before it
    /// or before a group around it, is rejected naming the clause. These
    /// used to split, and the `-` stayed in the lexical part (#1373, #1377).
    #[test]
    fn test_prohibited_vector_clause_is_rejected() {
        let parser = make_parser();
        for (query, clause) in [
            ("title:hello -content:cats", "content:cats"),
            ("-(content:cats) title:hello", "content:cats"),
            ("NOT content:\"cute kitten\"", "content:\"cute kitten\""),
            ("NOT (title:hello content:cats^0.5)", "content:cats^0.5"),
        ] {
            match parser.split_query(query) {
                Err(LaurusError::InvalidArgument(message))
                    if message
                        .contains(&format!("vector clause '{clause}' cannot be excluded")) => {}
                other => panic!("{query} must be rejected naming {clause}, got {other:?}"),
            }
        }
    }

    /// Issue #1751: a vector-like text inside a quoted lexical phrase is the
    /// phrase's text, and stays in the lexical part.
    #[test]
    fn test_vector_like_text_in_a_phrase_stays_lexical() {
        let parser = make_parser();
        for query in [
            r#"title:"hello content:cats""#,
            r#"title:"hello -content:cats" title:world"#,
        ] {
            let (lexical, vector, _) = parser.split_query(query).unwrap();
            assert_eq!(lexical.as_deref(), Some(query), "{query}");
            assert_eq!(vector, None, "{query}");
        }
    }

    /// Issue #1377: the fuzzy check reports the clause without the `)`.
    #[tokio::test]
    async fn test_fuzzy_vector_clause_in_a_group_is_rejected_without_the_paren() {
        let parser = make_parser();
        let Err(err) = parser.parse("(content:cats~2)").await else {
            panic!("fuzzy syntax on a vector field must be rejected");
        };
        let msg = err.to_string();
        assert!(msg.contains("'content:cats'"), "got: {msg}");
    }

    /// Issue #1758: a quoted vector value reads its escapes as a phrase
    /// does, so `\"` does not end it: the clause is split off whole, and the
    /// checks for `~` name the whole clause.
    #[tokio::test]
    async fn test_quoted_vector_value_with_an_escaped_quote() {
        let parser = make_parser();
        let mut wrong = Vec::new();
        let query = r#"content:"say \"hi\"" title:x"#;
        match parser.split_query(query) {
            Ok((lexical, vector, _)) => {
                let expected = (Some("title:x"), Some(r#"content:"say \"hi\"""#));
                if (lexical.as_deref(), vector.as_deref()) != expected {
                    wrong.push(format!("{query}: {lexical:?} and {vector:?}"));
                }
            }
            Err(e) => wrong.push(format!("{query}: {e}")),
        }
        for (query, kind, clause) in [
            (
                r#"content:"a \" b"~2"#,
                "Proximity/fuzzy modifier",
                r#"'content:"a \" b"'"#,
            ),
            (
                r#"content:~"a \" b""#,
                "'~' marker",
                r#"'content:~"a \" b"'"#,
            ),
        ] {
            match parser.parse(query).await {
                Ok(_) => wrong.push(format!("{query}: parsed")),
                Err(e) => {
                    let msg = e.to_string();
                    if !msg.contains(kind) || !msg.contains(clause) {
                        wrong.push(format!("{query}: {msg}"));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    // -- Tests for compiling the vector clause patterns once (Issue #1823) --

    /// Issue #1823: building a parser for vector fields compiles the
    /// clause, proximity-and-fuzzy and range patterns, which the tests below
    /// count.
    #[test]
    fn building_a_parser_compiles_its_vector_clause_patterns() {
        let before = test_hooks::compiled_on_this_thread();
        let _parser = make_parser();
        assert_eq!(
            test_hooks::compiled_on_this_thread() - before,
            3,
            "the patterns a parser for vector fields compiles"
        );
    }

    /// Issue #1823: with no vector field, neither building a parser nor
    /// parsing compiles a pattern.
    #[tokio::test]
    async fn a_parser_without_vector_fields_compiles_no_pattern() {
        let before = test_hooks::compiled_on_this_thread();
        let analyzer = Arc::new(StandardAnalyzer::new().unwrap());
        let lexical = LexicalQueryParser::new(analyzer).with_default_field("title");
        let embedder: Arc<dyn Embedder> = Arc::new(MockEmbedder);
        let vector = VectorQueryParser::new(embedder);
        let parser = UnifiedQueryParser::new(lexical, vector, HashSet::new());
        let request = parser.parse("title:hello content:cats").await.unwrap();
        assert_lexical_only(&request);
        assert_eq!(
            test_hooks::compiled_on_this_thread() - before,
            0,
            "the patterns a parser without vector fields compiled"
        );
    }

    /// Issue #1823: parsing an input without `:~` compiles none of the
    /// patterns built from the vector field names, whether the query is
    /// lexical, vector or hybrid.
    #[tokio::test]
    async fn parsing_compiles_no_vector_clause_pattern() {
        let parser = make_parser();

        let mut compiled = Vec::new();
        for query in [
            "title:hello",
            "content:cats",
            r#"title:hello content:"cute kitten"^0.8"#,
            "+content:cats title:hello",
        ] {
            let before = test_hooks::compiled_on_this_thread();
            parser.parse(query).await.unwrap();
            compiled.push((query, test_hooks::compiled_on_this_thread() - before));
        }
        assert!(
            compiled.iter().all(|(_, count)| *count == 0),
            "the patterns each parse compiled: {compiled:?}"
        );
    }

    /// Issue #1823: the removed marker's pattern is compiled by the first
    /// input that holds `:~`, and not again, and the marker is still
    /// rejected each time.
    #[tokio::test]
    async fn the_removed_marker_pattern_is_compiled_once() {
        let parser = make_parser();

        let mut compiled = Vec::new();
        for query in [r#"content:~"cute kitten""#, "content:~kitten"] {
            let before = test_hooks::compiled_on_this_thread();
            let Err(err) = parser.parse(query).await else {
                panic!("{query}: the removed marker must be rejected");
            };
            compiled.push(test_hooks::compiled_on_this_thread() - before);
            assert!(err.to_string().contains("'~' marker"), "{query}: got {err}");
        }
        assert_eq!(
            compiled,
            vec![1, 0],
            "the patterns the first and the second input with `:~` compiled"
        );
    }
}
