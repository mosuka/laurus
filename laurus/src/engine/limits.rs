//! Limits on the shape of one search or suggest request (Issue #1965).
//!
//! [`QueryLimits`] bounds what a single request can make the engine do
//! before any work starts: how many leaf clauses a query has, how deep its
//! compound queries nest, how many tokens a suggest request's text
//! analyzes to, and how many collations a search's spell correction may
//! search (Issue #1991). [`Engine::search`](crate::engine::Engine::search) and
//! [`Engine::suggest`](crate::engine::Engine::suggest) refuse a request past
//! a limit with [`LaurusError::InvalidArgument`] naming it. The defaults
//! follow Lucene and Elasticsearch, so every front end (the server, the CLI
//! and the bindings) is bounded without being configured;
//! [`EngineBuilder::query_limits`](crate::engine::EngineBuilder::query_limits)
//! changes them.

use std::num::NonZeroUsize;

use crate::error::{LaurusError, Result};
use crate::lexical::query::{Query, QueryShape};

/// Levels of parentheses a geo shape adds to a query string around its
/// own values (`geo_polygon((1, 2), (3, 4))`), which do not nest further.
const GEO_SHAPE_PARENTHESES: usize = 2;

/// Limits on the shape of one search or suggest request (Issue #1965).
///
/// | Limit | Default | As in |
/// | --- | --- | --- |
/// | [`max_clause_count`](Self::max_clause_count) | 1024 | Lucene's `IndexSearcher.maxClauseCount`, Solr's `maxBooleanClauses` |
/// | [`max_nested_depth`](Self::max_nested_depth) | 30 | Elasticsearch's `indices.query.bool.max_nested_depth` |
/// | [`max_suggest_tokens`](Self::max_suggest_tokens) | 1000 | The ceiling of Elasticsearch's phrase suggester `token_limit` |
/// | [`max_collation_tries`](Self::max_collation_tries) | 100 | None: Solr and Elasticsearch set no limit on the collations a spell check searches |
///
/// Every limit is at least 1.
///
/// # Examples
///
/// ```
/// use std::num::NonZeroUsize;
/// use laurus::QueryLimits;
///
/// let limits = QueryLimits {
///     max_clause_count: NonZeroUsize::new(4096).unwrap(),
///     ..QueryLimits::default()
/// };
/// assert_eq!(limits.max_nested_depth, QueryLimits::DEFAULT_MAX_NESTED_DEPTH);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueryLimits {
    /// The leaf clauses a search's query and its filter may have together,
    /// counted as built: after a term is expanded over the default fields or
    /// into its synonyms, and before a fuzzy, wildcard or prefix term is
    /// expanded to the terms of the index, which counts once.
    pub max_clause_count: NonZeroUsize,
    /// How deep the compound queries of a search's query, or of its filter,
    /// may nest. A query string's groups may also nest this deep, and a geo
    /// shape's own parentheses besides, but never deeper than
    /// [`Self::MAX_NESTED_DEPTH_CEILING`]: the parser recurses once per
    /// group.
    pub max_nested_depth: NonZeroUsize,
    /// The tokens a suggest request's text may analyze to, and the words
    /// of a query a search's spell correction may check (Issue #1960).
    pub max_suggest_tokens: NonZeroUsize,
    /// The most collations a search's spell correction may take
    /// ([`SpellCorrection::max_collation_tries`](crate::SpellCorrection::max_collation_tries),
    /// Issue #1991), each of which can be a search of its own.
    pub max_collation_tries: NonZeroUsize,
}

impl QueryLimits {
    /// Default for [`Self::max_clause_count`], Lucene's.
    pub const DEFAULT_MAX_CLAUSE_COUNT: NonZeroUsize = NonZeroUsize::new(1024).unwrap();
    /// Default for [`Self::max_nested_depth`], Elasticsearch's.
    pub const DEFAULT_MAX_NESTED_DEPTH: NonZeroUsize = NonZeroUsize::new(30).unwrap();
    /// Default for [`Self::max_suggest_tokens`], the most tokens
    /// Elasticsearch's phrase suggester takes.
    pub const DEFAULT_MAX_SUGGEST_TOKENS: NonZeroUsize = NonZeroUsize::new(1000).unwrap();
    /// Default for [`Self::max_collation_tries`]: at most a hundred
    /// searches for a request that asks for them all.
    pub const DEFAULT_MAX_COLLATION_TRIES: NonZeroUsize = NonZeroUsize::new(100).unwrap();
    /// The deepest a query string's groups may nest, whatever
    /// [`Self::max_nested_depth`] says: the parser recurses once per group,
    /// and a debug build overflowed a 2 MiB thread stack (a tokio worker's
    /// default) between 800 and 1,600 levels, when this was set (Issue
    /// #1965).
    pub const MAX_NESTED_DEPTH_CEILING: NonZeroUsize = NonZeroUsize::new(256).unwrap();

    /// Check a number of clauses against [`Self::max_clause_count`].
    ///
    /// # Arguments
    ///
    /// * `clauses` - The clauses of a request, all counted together.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] naming the limit if there
    /// are more clauses than it allows.
    pub(crate) fn check_clause_count(&self, clauses: usize) -> Result<()> {
        if clauses > self.max_clause_count.get() {
            return Err(LaurusError::invalid_argument(format!(
                "the query has {clauses} clauses, more than max_clause_count ({})",
                self.max_clause_count
            )));
        }
        Ok(())
    }

    /// Check a search's lexical query, its filter and its vector clauses
    /// against [`Self::max_clause_count`], counting their clauses together,
    /// and the query and the filter each against
    /// [`Self::max_nested_depth`].
    ///
    /// # Arguments
    ///
    /// * `query` - The search's lexical query, if it has one.
    /// * `filter` - The search's filter, if it has one.
    /// * `vector_clauses` - The search's query vectors, or payloads to
    ///   embed, each a clause.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] naming the limit exceeded.
    pub(crate) fn check_queries(
        &self,
        query: Option<&dyn Query>,
        filter: Option<&dyn Query>,
        vector_clauses: usize,
    ) -> Result<()> {
        let shapes: Vec<QueryShape> = query
            .into_iter()
            .chain(filter)
            .map(|query| query.shape())
            .collect();
        let clauses = shapes.iter().fold(vector_clauses, |sum, shape| {
            sum.saturating_add(shape.clauses)
        });
        self.check_clause_count(clauses)?;
        let depth = shapes.iter().map(|shape| shape.depth).max().unwrap_or(0);
        if depth > self.max_nested_depth.get() {
            return Err(LaurusError::invalid_argument(format!(
                "the query nests {depth} levels deep, more than max_nested_depth ({})",
                self.max_nested_depth
            )));
        }
        Ok(())
    }

    /// Check a query string's groups before it is parsed: the parser
    /// recurses once per group, so a string nested deep enough would
    /// overflow the stack before any query is built and checked by
    /// [`Self::check_queries`].
    ///
    /// The string is read as the query grammar reads it, so that a `(` or a
    /// `)` counts only where it opens or closes a group: not escaped with
    /// `\`, and not inside a quoted phrase or a range (`[a TO b]`,
    /// `{a TO b}`), whose bounds may hold either. At a range the grammar
    /// would not take, the string does not parse; every `(` from there on is
    /// counted and no `)`, so that the count never falls below the parser's
    /// recursion. A geo shape's own parentheses add at most 2 levels, which
    /// do not nest further. [`Self::MAX_NESTED_DEPTH_CEILING`] bounds the
    /// levels whatever [`Self::max_nested_depth`] says.
    ///
    /// # Arguments
    ///
    /// * `dsl` - The query string.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] naming
    /// [`Self::max_nested_depth`] if the groups nest deeper than it allows.
    pub(crate) fn check_query_string(&self, dsl: &str) -> Result<()> {
        let allowed = self
            .max_nested_depth
            .min(Self::MAX_NESTED_DEPTH_CEILING)
            .get()
            .saturating_add(GEO_SHAPE_PARENTHESES);
        let refuse = || {
            Err(LaurusError::invalid_argument(format!(
                "the query string nests its groups more than {allowed} levels deep, more than \
                 max_nested_depth ({}, at most {}) allows",
                self.max_nested_depth,
                Self::MAX_NESTED_DEPTH_CEILING
            )))
        };
        // The grammar's special characters are ASCII, and no byte of a
        // multi-byte UTF-8 character is, so the string is read by bytes.
        let bytes = dsl.as_bytes();
        let mut depth = 0usize;
        let mut at = 0usize;
        while at < bytes.len() {
            match bytes[at] {
                b'\\' => at += 2,
                b'"' => at = past_quoted(bytes, at + 1),
                b'[' | b'{' => match past_range(bytes, at) {
                    Some(next) => at = next,
                    None => {
                        // The grammar takes no range here: count every `(`
                        // that is left, and none of the `)`.
                        let opens = bytes[at..].iter().filter(|&&byte| byte == b'(').count();
                        if depth.saturating_add(opens) > allowed {
                            return refuse();
                        }
                        return Ok(());
                    }
                },
                b'(' => {
                    depth += 1;
                    if depth > allowed {
                        return refuse();
                    }
                    at += 1;
                }
                b')' => {
                    depth = depth.saturating_sub(1);
                    at += 1;
                }
                _ => at += 1,
            }
        }
        Ok(())
    }

    /// Check the number of tokens a suggest request's text analyzed to
    /// against [`Self::max_suggest_tokens`].
    ///
    /// # Arguments
    ///
    /// * `tokens` - The number of tokens.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] naming the limit if there
    /// are more tokens than it allows.
    pub(crate) fn check_suggest_tokens(&self, tokens: usize) -> Result<()> {
        if tokens > self.max_suggest_tokens.get() {
            return Err(LaurusError::invalid_argument(format!(
                "the text has {tokens} tokens, more than max_suggest_tokens ({})",
                self.max_suggest_tokens
            )));
        }
        Ok(())
    }

    /// Check the collations a search's spell correction asks to take
    /// against [`Self::max_collation_tries`].
    ///
    /// # Arguments
    ///
    /// * `tries` - The request's
    ///   [`SpellCorrection::max_collation_tries`](crate::SpellCorrection::max_collation_tries).
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] naming the limit if the
    /// request asks for more tries than it allows.
    pub(crate) fn check_collation_tries(&self, tries: usize) -> Result<()> {
        if tries > self.max_collation_tries.get() {
            return Err(LaurusError::invalid_argument(format!(
                "spell_correction: max_collation_tries is {tries}, more than the engine's \
                 max_collation_tries ({})",
                self.max_collation_tries
            )));
        }
        Ok(())
    }
}

/// The grammar's `WHITESPACE`.
fn is_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r')
}

/// Where a quoted phrase or range bound ends, read from `at`, just past its
/// opening `"`: past its closing `"`, a `\` taking the next byte as it is.
/// The end of the string if it is not closed.
fn past_quoted(bytes: &[u8], mut at: usize) -> usize {
    while at < bytes.len() {
        match bytes[at] {
            b'\\' => at += 2,
            b'"' => return at + 1,
            _ => at += 1,
        }
    }
    bytes.len()
}

/// Where a range bound that starts at `at` ends, as the grammar reads it:
/// `*`, a quoted bound, or at least one byte up to a space, `TO`, `]` or
/// `}`. `None` where the grammar takes no bound.
fn past_range_value(bytes: &[u8], at: usize) -> Option<usize> {
    match bytes.get(at)? {
        b'*' => Some(at + 1),
        b'"' => {
            // A bound that is not closed is no bound.
            let end = past_quoted(bytes, at + 1);
            (end <= bytes.len() && end > at + 1 && bytes[end - 1] == b'"').then_some(end)
        }
        _ => {
            let mut end = at;
            while end < bytes.len()
                && !is_space(bytes[end])
                && !bytes[end..].starts_with(b"TO")
                && bytes[end] != b']'
                && bytes[end] != b'}'
            {
                end += 1;
            }
            (end > at).then_some(end)
        }
    }
}

/// Where a range that opens at `at` with `[` or `{` ends, as the grammar
/// reads it: a bound, `TO` in any case, a bound, and the `]` or `}` that
/// closes it, with spaces between. `None` where the grammar takes no range.
fn past_range(bytes: &[u8], at: usize) -> Option<usize> {
    let close = if bytes[at] == b'[' { b']' } else { b'}' };
    let skip_spaces = |mut at: usize| {
        while at < bytes.len() && is_space(bytes[at]) {
            at += 1;
        }
        at
    };
    let at = skip_spaces(past_range_value(bytes, skip_spaces(at + 1))?);
    if !bytes.get(at..at + 2)?.eq_ignore_ascii_case(b"TO") {
        return None;
    }
    let at = skip_spaces(past_range_value(bytes, skip_spaces(at + 2))?);
    (bytes.get(at) == Some(&close)).then_some(at + 1)
}

impl Default for QueryLimits {
    fn default() -> Self {
        Self {
            max_clause_count: Self::DEFAULT_MAX_CLAUSE_COUNT,
            max_nested_depth: Self::DEFAULT_MAX_NESTED_DEPTH,
            max_suggest_tokens: Self::DEFAULT_MAX_SUGGEST_TOKENS,
            max_collation_tries: Self::DEFAULT_MAX_COLLATION_TRIES,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::lexical::query::boolean::BooleanQuery;
    use crate::lexical::query::constant_score::ConstantScoreQuery;
    use crate::lexical::query::term::TermQuery;

    fn limits(clauses: usize, depth: usize, tokens: usize) -> QueryLimits {
        QueryLimits {
            max_clause_count: NonZeroUsize::new(clauses).unwrap(),
            max_nested_depth: NonZeroUsize::new(depth).unwrap(),
            max_suggest_tokens: NonZeroUsize::new(tokens).unwrap(),
            ..QueryLimits::default()
        }
    }

    fn term() -> Box<dyn Query> {
        Box::new(TermQuery::new("title", "a"))
    }

    /// A Boolean query of `n` term clauses.
    fn flat(n: usize) -> Box<dyn Query> {
        let mut query = BooleanQuery::new();
        for _ in 0..n {
            query.add_should(term());
        }
        Box::new(query)
    }

    /// `levels` Boolean queries, each the only clause of the one around it,
    /// over one term: its depth is `levels`.
    fn nested(levels: usize) -> Box<dyn Query> {
        let mut query = term();
        for _ in 0..levels {
            let mut outer = BooleanQuery::new();
            outer.add_must(query);
            query = Box::new(outer);
        }
        query
    }

    #[test]
    fn the_defaults_are_lucenes_and_elasticsearchs() {
        let limits = QueryLimits::default();
        assert_eq!(limits.max_clause_count.get(), 1024);
        assert_eq!(limits.max_nested_depth.get(), 30);
        assert_eq!(limits.max_suggest_tokens.get(), 1000);
        assert_eq!(limits.max_collation_tries.get(), 100);
    }

    /// A query's clauses, its filter's and its vector clauses count
    /// together, up to the limit.
    #[test]
    fn clauses_of_the_query_its_filter_and_its_vectors_count_together() {
        let limits = limits(10, 30, 10);
        limits
            .check_queries(Some(&*flat(6)), Some(&*flat(4)), 0)
            .unwrap();
        let error = limits
            .check_queries(Some(&*flat(6)), Some(&*flat(5)), 0)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("11 clauses") && error.contains("max_clause_count (10)"),
            "{error}"
        );
        assert!(limits.check_queries(Some(&*flat(11)), None, 0).is_err());
        assert!(limits.check_queries(None, Some(&*flat(11)), 0).is_err());
        limits.check_queries(None, None, 0).unwrap();
        limits
            .check_queries(Some(&*flat(3)), Some(&*flat(3)), 4)
            .unwrap();
        assert!(
            limits
                .check_queries(Some(&*flat(3)), Some(&*flat(3)), 5)
                .is_err()
        );
        limits.check_queries(None, None, 10).unwrap();
        assert!(limits.check_queries(None, None, 11).is_err());
    }

    /// The deepest of the query and the filter counts, up to the limit, and
    /// a `ConstantScoreQuery` is a level as a Boolean query is.
    #[test]
    fn the_deepest_of_the_query_and_its_filter_counts() {
        let limits = limits(1024, 3, 10);
        assert_eq!(nested(3).shape().depth, 3);
        limits
            .check_queries(Some(&*nested(3)), Some(&*nested(2)), 0)
            .unwrap();
        let error = limits
            .check_queries(Some(&*nested(1)), Some(&*nested(4)), 0)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("4 levels") && error.contains("max_nested_depth (3)"),
            "{error}"
        );
        let wrapped: Box<dyn Query> = Box::new(ConstantScoreQuery::new(nested(3)));
        assert_eq!(wrapped.shape().depth, 4);
        assert!(limits.check_queries(Some(&*wrapped), None, 0).is_err());
    }

    /// The parentheses that open groups count, with room for a geo shape's;
    /// escaped ones, closed groups, and parentheses in a phrase or a range
    /// do not.
    #[test]
    fn a_query_strings_groups_count_as_the_grammar_reads_them() {
        let limits = limits(1024, 3, 10);
        // 3 levels and a geo shape's 2.
        limits.check_query_string("(((((a)))))").unwrap();
        let error = limits
            .check_query_string("((((((a))))))")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("max_nested_depth (3, at most 256)"),
            "{error}"
        );
        limits.check_query_string(r"\(\(\(\(\(\(\( a").unwrap();
        limits
            .check_query_string("(a) (b) (c) (d) (e) (f) (g) (h)")
            .unwrap();
        assert!(limits.check_query_string("))))))((((((").is_err());
        // In a phrase or a range bound, a parenthesis is a character.
        limits.check_query_string("\"((((((\" a").unwrap();
        limits.check_query_string("f:[(((((( TO b] a").unwrap();
        limits.check_query_string("f:{\"((((((\" TO *} a").unwrap();
        limits
            .check_query_string("f:[a TO b] (a) (b) (c) (d) (e) (f) (g) (h)")
            .unwrap();
    }

    /// A `)` in a phrase or a range closes no group, so it does not take a
    /// level off: a string of groups each holding one would otherwise pass
    /// however deep it nests (Issue #1965's review).
    #[test]
    fn a_parenthesis_in_a_phrase_or_a_range_closes_no_group() {
        let limits = limits(1024, 3, 10);
        let cases = [
            "(\")\" ".repeat(6),
            "(f:[a TO b)] ".repeat(6),
            "(f:[\"a)\" TO b] ".repeat(6),
            "(f:{a) TO b)} ".repeat(6),
            // A `"` inside an unquoted range bound is a character, so the
            // phrase after the range still holds its `)`.
            format!("f:[a\"b TO \"c]d\"] \"))))\" {}", "(".repeat(6)),
            // A range the grammar does not take: every `(` after it counts.
            format!("f:[a b] ))))) {}", "(".repeat(6)),
        ];
        let passed: Vec<&String> = cases
            .iter()
            .filter(|dsl| limits.check_query_string(dsl).is_ok())
            .collect();
        assert!(passed.is_empty(), "passed: {passed:?}");
    }

    /// A string nested far past the limit is refused without recursing.
    #[test]
    fn a_deeply_nested_query_string_is_refused_before_parsing() {
        let dsl = format!("{}a{}", "(".repeat(100_000), ")".repeat(100_000));
        assert!(QueryLimits::default().check_query_string(&dsl).is_err());
    }

    /// However high `max_nested_depth` is set, a query string's groups nest
    /// no deeper than the ceiling and a geo shape's 2 levels.
    #[test]
    fn a_query_strings_groups_nest_no_deeper_than_the_ceiling() {
        let limits = limits(1024, 100_000, 10);
        let groups = |levels: usize| format!("{}a{}", "(".repeat(levels), ")".repeat(levels));
        let ceiling = QueryLimits::MAX_NESTED_DEPTH_CEILING.get();
        limits.check_query_string(&groups(ceiling + 2)).unwrap();
        assert!(limits.check_query_string(&groups(ceiling + 3)).is_err());
    }

    /// Each compound query counts every child, filters included, one level
    /// down; a `MultiFieldQuery` counts a clause per field.
    #[test]
    fn compound_queries_count_their_children() {
        use crate::lexical::query::advanced_query::{AdvancedQuery, MultiFieldQuery};

        assert_eq!(term().shape(), QueryShape::LEAF);
        assert_eq!(
            flat(3).shape(),
            QueryShape {
                clauses: 3,
                depth: 1
            }
        );
        let wrapped = ConstantScoreQuery::new(flat(3));
        assert_eq!(
            wrapped.shape(),
            QueryShape {
                clauses: 3,
                depth: 2
            }
        );
        // The query a search runs: the core and every filter in one
        // Boolean query.
        let advanced = AdvancedQuery::new(flat(2))
            .with_filter(term())
            .with_negative_filter(term())
            .with_post_filter(flat(2));
        let shape = advanced.shape();
        // 2 in the core, 1 and 1 in the filters, 2 in the post filter.
        assert_eq!(shape.clauses, 6, "{shape:?}");
        assert_eq!(shape.depth, 2, "{shape:?}");
        let fields = MultiFieldQuery::new("a b".to_string())
            .add_field("title".to_string(), 1.0)
            .add_field("body".to_string(), 1.0)
            .add_field("tags".to_string(), 1.0);
        assert_eq!(
            fields.shape(),
            QueryShape {
                clauses: 3,
                depth: 1
            }
        );
    }

    /// A span query counts the terms of its tree, a level for each span
    /// query over others (Issue #1965's review): it used to count as one
    /// clause, however many terms it held.
    #[test]
    fn span_queries_count_their_terms() {
        use crate::lexical::query::span::{
            SpanContainingQuery, SpanNearQuery, SpanQuery, SpanQueryWrapper, SpanTermQuery,
            SpanWithinQuery,
        };

        let terms = |n: usize| -> Vec<Box<dyn SpanQuery>> {
            (0..n)
                .map(|i| {
                    Box::new(SpanTermQuery::new("body", format!("t{i}"))) as Box<dyn SpanQuery>
                })
                .collect()
        };
        let near = |clauses| SpanNearQuery::new("body", clauses, 1, true);
        let inner: Box<dyn SpanQuery> = Box::new(near(terms(3)));
        let mut outer_clauses = terms(2);
        outer_clauses.push(inner);
        let wrapped = SpanQueryWrapper::new(Box::new(near(outer_clauses)));
        assert_eq!(
            wrapped.shape(),
            QueryShape {
                clauses: 5,
                depth: 2
            }
        );
        let containing = SpanQueryWrapper::new(Box::new(SpanContainingQuery::new(
            "body",
            Box::new(near(terms(2))),
            Box::new(SpanTermQuery::new("body", "x")),
        )));
        assert_eq!(
            containing.shape(),
            QueryShape {
                clauses: 3,
                depth: 2
            }
        );
        let within = SpanQueryWrapper::new(Box::new(SpanWithinQuery::new(
            "body",
            Box::new(SpanTermQuery::new("body", "x")),
            Box::new(near(terms(4))),
            2,
        )));
        assert_eq!(
            within.shape(),
            QueryShape {
                clauses: 5,
                depth: 2
            }
        );
        let term = SpanQueryWrapper::new(Box::new(SpanTermQuery::new("body", "x")));
        assert_eq!(term.shape(), QueryShape::LEAF);
    }

    #[test]
    fn suggest_tokens_count_up_to_the_limit() {
        let limits = limits(1024, 30, 5);
        limits.check_suggest_tokens(5).unwrap();
        let error = limits.check_suggest_tokens(6).unwrap_err().to_string();
        assert!(
            error.contains("6 tokens") && error.contains("max_suggest_tokens (5)"),
            "{error}"
        );
    }

    /// Issue #1991: a spell correction may ask for as many collation tries
    /// as the limit, and no more.
    #[test]
    fn collation_tries_count_up_to_the_limit() {
        let limits = QueryLimits {
            max_collation_tries: NonZeroUsize::new(5).unwrap(),
            ..QueryLimits::default()
        };
        limits.check_collation_tries(5).unwrap();
        let error = limits.check_collation_tries(6).unwrap_err().to_string();
        assert!(
            error.contains("max_collation_tries is 6")
                && error.contains("the engine's max_collation_tries (5)"),
            "{error}"
        );
    }
}
