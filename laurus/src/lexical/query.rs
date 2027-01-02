//! Query system for searching documents in inverted indexes.

pub mod advanced_query;
pub mod boolean;
pub(crate) mod clause_sum;
pub mod collector;
pub mod constant_score;
pub(crate) mod distance;
pub mod fuzzy;
pub mod geo;
pub mod geo3d;
mod geo_doc_values;
pub mod graph_phrase;
pub mod matcher;
pub mod multi_term;
pub mod nearest;
pub mod parser;
pub mod phrase;
mod planar_polygon;
mod polyline_tree;
pub mod prefix;
pub mod range;
pub mod regexp;
pub mod scorer;
pub mod span;
pub mod synonym;
pub mod term;
pub mod wildcard;

// Re-exports for cleaner API
pub use advanced_query::AdvancedQuery;
pub use boolean::{BooleanQuery, BooleanQueryBuilder};
pub use constant_score::ConstantScoreQuery;
pub use fuzzy::FuzzyQuery;
pub use geo::{
    GeoBoundingBox, GeoBoundingBoxQuery, GeoDistanceQuery, GeoNearestQuery, GeoPoint, GeoPolygon,
    GeoPolygonQuery, GeoPolyline, GeoPolylineQuery,
};
pub use geo3d::{
    Geo3dBoundingBoxQuery, Geo3dDistanceQuery, Geo3dMatch, Geo3dMatcher, Geo3dNearestQuery,
    Geo3dPolygon, Geo3dPolygonQuery, Geo3dPolyline, Geo3dPolylineQuery, Geo3dScorer,
};
pub use graph_phrase::{GraphPhraseQuery, PhraseArc};
pub use multi_term::MultiTermQuery;
pub use nearest::NearestScope;
pub use parser::LexicalQueryParser;
pub use phrase::PhraseQuery;
pub use prefix::PrefixQuery;
pub use range::{DateTimeRangeQuery, NumericRangeQuery};
pub use regexp::RegexpQuery;
pub use span::{SpanNearQuery, SpanQuery, SpanTermQuery};
pub use synonym::SynonymQuery;
pub use term::TermQuery;
pub use wildcard::WildcardQuery;

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::sync::Arc;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::lexical::index::inverted::core::automaton::LevenshteinAutomaton;

use crate::error::{LaurusError, Result};
#[allow(unused_imports)]
use crate::lexical::core::document::Document;
use crate::lexical::reader::LexicalIndexReader;

use self::matcher::Matcher;
use self::scorer::Scorer;

/// A search hit containing a document and its score.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Hit {
    /// The document ID.
    pub doc_id: u64,
    /// The relevance score.
    pub score: f32,
    /// The document fields (if retrieved).
    pub fields: HashMap<String, String>,
}

/// A single search hit containing a matched document and its relevance score.
///
/// Returned as part of [`LexicalSearchResults`] to represent each document
/// that matched the search query. The `score` reflects the relevance ranking
/// computed by the scorer (e.g., BM25), and the `document` field optionally
/// holds the stored fields if they were requested.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    /// The internal document ID.
    pub doc_id: u64,
    /// The relevance score.
    pub score: f32,
    /// The distance, in meters, that a sort by distance ranked the document
    /// by (Issue #2143). `None` for any other search, and for a document
    /// without a point.
    pub distance: Option<f64>,
    /// The document (if retrieved).
    pub document: Option<Document>,
}

/// Aggregated results from a lexical search query.
///
/// Contains the ranked list of matching documents along with summary statistics.
///
/// # Fields
///
/// - `hits` - Ranked list of [`SearchHit`] entries, ordered by descending score.
/// - `total_hits` - The number of documents at or above `min_score` that
///   matched the query, exact up to the threshold the request's
///   `track_total_hits` chose and a lower bound from it on, or `None` when
///   no total was asked for (Issue #1472).
/// - `max_score` - The highest relevance score among all results, useful for normalization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LexicalSearchResults {
    /// The search hits.
    pub hits: Vec<SearchHit>,
    /// The total number of matches, or `None` when none was asked for.
    pub total_hits: Option<crate::lexical::search::searcher::TotalHits>,
    /// Maximum score in the results.
    pub max_score: f32,
}

/// Query result wrapper for different result types.
#[derive(Debug, Clone)]
pub struct QueryResult {
    /// Document ID.
    pub doc_id: u64,
    /// Score.
    pub score: f32,
}

/// What a query would highlight, expressed over analyzed tokens so the
/// highlighter needs no index access. Produced by
/// [`Query::collect_highlight_terms`].
#[derive(Debug, Clone)]
pub enum HighlightTerm {
    /// One analyzed term, matched against each token.
    Exact(String),
    /// Ordered terms matched on token positions with the same in-order,
    /// per-gap `slop` rule as the phrase matcher.
    Phrase {
        /// The phrase's positions, in order, each with the alternative
        /// terms any of which matches there.
        positions: Vec<Vec<String>>,
        /// Maximum position gap allowed between consecutive terms.
        slop: u32,
    },
    /// A phrase over a graph of positions: it matches where any path
    /// through `arcs` matches as a [`HighlightTerm::Phrase`] would.
    GraphPhrase {
        /// The arcs, sorted by `(from, to)`, from node 0 to the last node.
        arcs: Vec<PhraseArc>,
        /// Maximum position gap allowed between consecutive terms.
        slop: u32,
    },
    /// Tokens starting with this prefix.
    Prefix(String),
    /// Tokens matching this compiled regex (wildcard and regexp queries).
    Regex(Arc<Regex>),
    /// Tokens within the automaton's edit distance (fuzzy queries).
    Fuzzy(LevenshteinAutomaton),
}

/// A query's matcher and its scorer, made together, as
/// [`Query::doc_values_matcher_scorer`] gives them (Issue #1951).
pub(crate) type MatcherScorer = (Box<dyn Matcher>, Box<dyn Scorer>);

/// A clause's matcher and, when the query makes them together, its scorer,
/// as [`Query::clause_matcher`] gives them (Issue #2121).
pub(crate) type ClauseMatcher = (Box<dyn Matcher>, Option<Box<dyn Scorer>>);

/// [`Query::clause_matcher`] of a query whose
/// [`matcher_scorer`](Query::matcher_scorer) makes both from one computation,
/// such as a geo query's walk of its tree (#996).
pub(crate) fn made_together(
    query: &dyn Query,
    reader: &dyn LexicalIndexReader,
) -> Result<ClauseMatcher> {
    let (matcher, scorer) = query.matcher_scorer(reader)?;
    Ok((matcher, Some(scorer)))
}

/// The size of a query that [`QueryLimits`](crate::engine::limits::QueryLimits)
/// bounds (Issue #1965): its leaf clauses and how deep its compound queries
/// nest, as [`Query::shape`] reports them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueryShape {
    /// The leaf queries: every query that is not a compound of others. A
    /// fuzzy, wildcard or prefix query counts once, before it expands to
    /// the terms of the index.
    pub clauses: usize,
    /// How deep compound queries nest: 0 for a leaf, 1 for a compound of
    /// leaves, and one more for each compound around it.
    pub depth: usize,
}

impl QueryShape {
    /// The shape of a leaf query: one clause, no nesting.
    pub const LEAF: Self = Self {
        clauses: 1,
        depth: 0,
    };

    /// The shape of a compound query over `children`: their clauses added
    /// up, and one level deeper than the deepest of them.
    ///
    /// # Arguments
    ///
    /// * `children` - The shapes of the compound's sub-queries.
    pub fn compound(children: impl IntoIterator<Item = QueryShape>) -> Self {
        children.into_iter().fold(
            Self {
                clauses: 0,
                depth: 1,
            },
            |shape, child| Self {
                clauses: shape.clauses.saturating_add(child.clauses),
                depth: shape.depth.max(child.depth.saturating_add(1)),
            },
        )
    }
}

/// Trait for search queries.
pub trait Query: Send + Sync + Debug {
    /// Create a matcher for this query.
    fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>>;

    /// Create a scorer for this query.
    fn scorer(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>>;

    /// A matcher for a consumer that moves it in two phases (see
    /// [`Matcher::is_two_phase`]), which need not be on a match when it is
    /// made: a phrase's is not moved to its first match, which the consumer
    /// may never ask about (Issue #579).
    ///
    /// The default is `None`: the consumer then uses
    /// [`matcher`](Query::matcher), or [`matcher_scorer`](Query::matcher_scorer)
    /// for queries that build both from one computation (#996).
    fn two_phase_matcher(
        &self,
        _reader: &dyn LexicalIndexReader,
    ) -> Result<Option<Box<dyn Matcher>>> {
        Ok(None)
    }

    /// Create the matcher and scorer for this query in one pass.
    ///
    /// The default implementation builds them independently via
    /// [`matcher`](Query::matcher) and [`scorer`](Query::scorer),
    /// preserving the historical behavior. Queries whose matcher and
    /// scorer derive from the same expensive candidate computation
    /// (e.g. geo queries computing per-document distances) override
    /// this to run that computation once and build both from the
    /// shared result (#996). A query that overrides it overrides
    /// [`clause_matcher`](Query::clause_matcher) too, which serves the query
    /// inside another one.
    ///
    /// The two belong together: the scorer may read what only this matcher
    /// gives ([`Matcher::score_input`]).
    ///
    /// # Arguments
    ///
    /// * `reader` - The index reader to search.
    ///
    /// # Returns
    ///
    /// The `(matcher, scorer)` pair for this query.
    fn matcher_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
    ) -> Result<(Box<dyn Matcher>, Box<dyn Scorer>)> {
        Ok((self.matcher(reader)?, self.scorer(reader)?))
    }

    /// The matcher of this query as a clause of another one that scores it
    /// (Issue #2121), with its scorer when one computation makes both, as a
    /// geo query's [`matcher_scorer`](Query::matcher_scorer) does.
    ///
    /// `None` for the scorer, the default, lets the caller make it with
    /// [`clause_scorer`](Query::clause_scorer) once it knows that a document
    /// matches, or not at all: over many small segments most clauses'
    /// scorers would score nothing. A matcher that needs its scorer to give
    /// the [`score_input`](Matcher::score_input), as a Boolean query's does,
    /// gives an error until then.
    ///
    /// # Arguments
    ///
    /// * `reader` - The index reader to search.
    /// * `two_phase` - Whether the caller moves the matcher in two phases:
    ///   it is then the [`two_phase_matcher`](Query::two_phase_matcher),
    ///   which need not be on a match, when the query has one. Otherwise
    ///   it is on its first match, as [`matcher`](Query::matcher) gives it.
    ///
    /// # Errors
    ///
    /// Returns an error if the matcher or the scorer cannot be made.
    fn clause_matcher(
        &self,
        reader: &dyn LexicalIndexReader,
        two_phase: bool,
    ) -> Result<ClauseMatcher> {
        if two_phase && let Some(matcher) = self.two_phase_matcher(reader)? {
            return Ok((matcher, None));
        }
        Ok((self.matcher(reader)?, None))
    }

    /// The scorer of `_matcher`, which this query's
    /// [`clause_matcher`](Query::clause_matcher) gave without one (Issue
    /// #2121).
    ///
    /// The default is [`scorer`](Query::scorer), which scores any matcher of
    /// the query. A Boolean query's matcher sums its clauses' scores: the
    /// query gives it the clauses' scorers here, and returns one that has
    /// their bounds. A query that gives another one's `clause_matcher` as its
    /// own gives its `clause_scorer` too.
    ///
    /// # Arguments
    ///
    /// * `reader` - The index reader the matcher was made with.
    /// * `_matcher` - The matcher, which is not exhausted.
    ///
    /// # Errors
    ///
    /// Returns an error if a scorer cannot be made.
    fn clause_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
        _matcher: &mut dyn Matcher,
    ) -> Result<Box<dyn Scorer>> {
        self.scorer(reader)
    }

    /// This query for a search that only ranks its top hits, counting no
    /// total or counting one up to a bound (Issue #2045), or `None` when it
    /// would be the same.
    ///
    /// A search makes the copy once, after rewriting its query, when its
    /// collector can stop before the last match: a top-k search whose total,
    /// if it counts one, is not exact. Lucene asks the same of a query when
    /// it creates its weight for top scores. The copy matches and scores the
    /// same documents the same way; only the work of finding them differs. A
    /// multi-term query that scores by a constant keeps the posting lists of
    /// its most frequent terms unread, which such a search reads only as far
    /// as its floor lets it, where a search of every match gathers them
    /// whole.
    ///
    /// The default is `None`. A query that holds other queries gives the
    /// copy with theirs, and `None` when none of them has one. A copy gives
    /// `None`.
    fn for_top_scores(&self) -> Option<Box<dyn Query>> {
        None
    }

    /// About how many points this query's index would match on `reader`,
    /// for a query that can instead check the documents a conjunction's
    /// lead gives it one at a time, from DocValues (Issue #1951), as
    /// Lucene's `IndexOrDocValuesQuery` does.
    ///
    /// A conjunction that finds one passes it, with the cost of the
    /// cheapest of its other required clauses, the lead, to
    /// [`doc_values_matcher_scorer`](Query::doc_values_matcher_scorer).
    ///
    /// The default is `None`: the query has one way to match. A geo query
    /// answers `None` too when its field has no DocValues or no BKD tree on
    /// `reader`, or the tree has other dimensions than its points: two for
    /// a `Geo` query, three for a `Geo3d` one.
    ///
    /// # Errors
    ///
    /// Returns an error if the field's DocValues or tree cannot be read.
    fn index_cost_estimate(&self, reader: &dyn LexicalIndexReader) -> Result<Option<u64>> {
        let _ = reader;
        Ok(None)
    }

    /// A matcher and a scorer that check, from DocValues, only the
    /// documents they are asked about (Issue #1951), for a conjunction whose
    /// lead, the cheapest of its other required clauses, gives about
    /// `lead_cost` documents (`u64::MAX` for none), where this query's index
    /// would match about `index_estimate` points (its
    /// [`index_cost_estimate`](Query::index_cost_estimate)).
    ///
    /// The matcher is two-phase and not moved to a match (see
    /// [`Matcher::is_two_phase`]): its approximation is every id its
    /// segments can hold, and its `matches` checks one. Its cost is the
    /// number of those ids, so a conjunction moves it after the clauses
    /// that are not two-phase and, in practice, after the others too. Its
    /// scorer scores what the query's own scorer does, from the frequency
    /// the matcher gives.
    ///
    /// The default is `None`, as is a query for which the check does not
    /// pay against the index, or whose `reader` cannot give DocValues that
    /// hold the same points as its index: the conjunction then uses the
    /// query's usual matcher.
    ///
    /// # Errors
    ///
    /// Returns an error if the field's DocValues cannot be read.
    fn doc_values_matcher_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
        lead_cost: u64,
        index_estimate: u64,
    ) -> Result<Option<MatcherScorer>> {
        let _ = (reader, lead_cost, index_estimate);
        Ok(None)
    }

    /// Get the boost factor for this query, which multiplies its score. A
    /// search requires it to be finite and at least `0` (see
    /// [`validate_boosts`](Self::validate_boosts)).
    fn boost(&self) -> f32;

    /// Set the boost factor for this query.
    ///
    /// The value is stored as given; a search rejects a boost that is not
    /// finite or is negative (`-0.0` included) with `InvalidArgument` (see
    /// [`validate_boosts`](Self::validate_boosts)).
    fn set_boost(&mut self, boost: f32);

    /// Get a human-readable description of this query.
    fn description(&self) -> String;

    /// Clone this query.
    fn clone_box(&self) -> Box<dyn Query>;

    /// Returns `true` if this query would match no documents in the given reader.
    ///
    /// Each implementor defines its own emptiness semantics. For example:
    /// - [`TermQuery`] checks whether
    ///   the term exists in the index via the reader.
    /// - [`BooleanQuery`] returns `true`
    ///   when it has no clauses or all of its clauses are empty.
    ///
    /// # Parameters
    ///
    /// - `reader` - The index reader used to check whether the query's terms exist.
    ///
    /// # Returns
    ///
    /// `Ok(true)` if this query would not match any documents, `Ok(false)` otherwise.
    /// Returns an error if the reader cannot be queried.
    fn is_empty(&self, reader: &dyn LexicalIndexReader) -> Result<bool>;

    /// Get the estimated cost of executing this query.
    fn cost(&self, reader: &dyn LexicalIndexReader) -> Result<u64>;

    /// Rewrite this query against the reader (Issue #613).
    ///
    /// Called once by the searcher at the top of query execution, and by
    /// its `count` (Issue #1856), against the top-level reader — before
    /// the per-segment fanout and block-max MaxScore gates. A multi-term query (prefix / wildcard / fuzzy /
    /// regexp) whose rewrite method scores its terms overrides this to
    /// lower itself into a `BooleanQuery` of `TermQuery` clauses, whose
    /// document frequencies are the index's, so the subsequent `matcher` +
    /// `scorer` construction (and every per-segment execution) reuses the
    /// lowered form instead of enumerating the terms again. A
    /// constant-scored one, the default of all but the fuzzy query, has
    /// nothing to rewrite (Issue #1740).
    /// [`crate::lexical::query::boolean::BooleanQuery`] recurses into its
    /// scoring clauses. A [`ConstantScoreQuery`] does not rewrite the query
    /// it wraps, whose score it does not use, so
    /// a multi-term query there matches every term (Issue #580).
    ///
    /// # Arguments
    ///
    /// * `reader` - The index reader the query will execute against.
    ///
    /// # Returns
    ///
    /// `Ok(Some(query))` with the rewritten query, or `Ok(None)` when
    /// this query has nothing to rewrite (the default — zero cost for
    /// term and range queries; a phrase query freezes its statistics
    /// here, Issue #579) or the reader does not support
    /// term enumeration (the caller keeps the original query, whose
    /// `matcher` / `scorer` fallback behavior is unchanged).
    fn rewrite(&self, reader: &dyn LexicalIndexReader) -> Result<Option<Box<dyn Query>>> {
        let _ = reader;
        Ok(None)
    }

    /// Whether this query's matches on a reader are the union of its
    /// matches on each of the reader's segments, each matched through a
    /// per-segment view (Issue #1856). Asked of the query that
    /// [`Self::rewrite`] returned against the top-level reader, so a
    /// multi-term query's scored terms are already the index's.
    ///
    /// `true`, the default, when the matcher decides each document from that
    /// document alone: its terms, positions, values, shapes or distances.
    /// `false` when it picks documents by comparing them with the index's
    /// other documents, as the `k` nearest of a [`GeoNearestQuery`] or a
    /// [`Geo3dNearestQuery`] are: each segment would pick its own `k`, and
    /// the documents picked for one ([`Self::pick_nearest`]) are the
    /// index's. A query that holds other
    /// queries is `true` only when every one of them is, `MustNot` clauses
    /// and filters included, so such a query overrides this to forward it.
    ///
    /// The searcher's `count`, and its top-K and field-sorted searches over
    /// two or more segments, run a query segment by segment only when this
    /// is `true` for it (Issue #1869). They run any other on the whole
    /// reader.
    fn matches_by_segment(&self) -> bool {
        true
    }

    /// Whether this query is a nearest query, which matches the `k` documents
    /// nearest to a center ([`GeoNearestQuery`], [`Geo3dNearestQuery`]), or
    /// holds one (Issue #2142).
    ///
    /// The default is `false`. A query that holds other queries is `true`
    /// when any of them is, whatever its occur.
    fn has_nearest(&self) -> bool {
        false
    }

    /// This query with the documents that each nearest query in it picks in
    /// its place, or `None` when it has none
    /// ([`has_nearest`](Self::has_nearest)) (Issue #2142).
    ///
    /// A nearest query picks its documents by comparing them, among those of
    /// `scope`: those that match the clauses beside it. A search asks for
    /// them once, after [`rewrite`](Self::rewrite), over the whole index, so
    /// that each part of the search that follows, which may run a clause
    /// alone or a segment at a time, finds the same documents.
    ///
    /// The default is `None`. A query that holds other queries gives the
    /// copy with theirs, and adds the clauses that a match of it must match
    /// too to the scope of the nearest queries it holds
    /// ([`NearestScope::narrowed_by`]). One that does not override this runs,
    /// but its nearest queries pick among all the documents.
    ///
    /// # Arguments
    ///
    /// * `reader` - The reader to pick the documents of.
    /// * `scope` - Which of them may be picked.
    ///
    /// # Errors
    ///
    /// Returns an error if the documents cannot be looked for.
    fn pick_nearest(
        &self,
        reader: &dyn LexicalIndexReader,
        scope: &NearestScope,
    ) -> Result<Option<Box<dyn Query>>> {
        let _ = (reader, scope);
        Ok(None)
    }

    /// Get this query as Any for downcasting.
    fn as_any(&self) -> &dyn Any;

    /// Get the field name this query searches in, if applicable.
    /// Returns None for queries that don't target a specific field (e.g., BooleanQuery).
    fn field(&self) -> Option<&str> {
        None
    }

    /// Collect every field name referenced by this query and its sub-queries.
    ///
    /// The default implementation inserts `self.field()` into `out` if it
    /// returns `Some`. Composite queries that hold child queries (e.g.
    /// [`BooleanQuery`], span queries)
    /// override this method to recurse into each child so every leaf field
    /// reference contributes.
    ///
    /// This is the authoritative way for callers (such as
    /// [`UnifiedQueryParser`](crate::engine::query::UnifiedQueryParser)) to
    /// validate that every field a query references is declared in the
    /// schema, replacing earlier regex-based heuristics.
    ///
    /// # Arguments
    ///
    /// * `out` - The set to populate with field names. Existing entries are
    ///   preserved; new names are inserted.
    fn collect_field_refs(&self, out: &mut HashSet<String>) {
        if let Some(f) = self.field() {
            out.insert(f.to_string());
        }
    }

    /// Collect every field this query and its sub-queries read term
    /// positions from.
    ///
    /// Only a phrase of two or more terms and a span query compare
    /// positions; everything else, including a one-term phrase, matches
    /// from the posting list alone. A field indexed with
    /// `term_vectors: false` stores no positions, so those queries can
    /// never match it, and [`Engine::search`](crate::engine::Engine::search)
    /// rejects them instead of returning an empty result (#1247).
    ///
    /// The default reports nothing. Composite queries override this to
    /// recurse into every child, including `MustNot` clauses and filters.
    ///
    /// # Arguments
    ///
    /// * `out` - The set to populate with field names. Existing entries are
    ///   preserved; new names are inserted.
    fn collect_positional_field_refs(&self, out: &mut HashSet<String>) {
        let _ = out;
    }

    /// Collect what this query would highlight, expressed over analyzed
    /// tokens (#594).
    ///
    /// `field == Some(f)` keeps only leaves targeting `f`; `None` keeps
    /// every leaf. Composites recurse into positive clauses only: a
    /// `MustNot` clause or a negative filter describes what a hit does
    /// *not* contain. Queries without text terms (range, numeric, geo)
    /// keep this no-op default.
    ///
    /// # Arguments
    ///
    /// * `field` - Restrict to leaves targeting this field, or `None` for all.
    /// * `out` - Terms are appended in query-tree order.
    fn collect_highlight_terms(&self, field: Option<&str>, out: &mut Vec<HighlightTerm>) {
        let _ = (field, out);
    }

    /// Collect the `(field, term)` pairs this query and its sub-queries
    /// look up with [`LexicalIndexReader::term_info`] while they match and
    /// score one segment of a search run segment by segment (Issue #2025).
    ///
    /// Such a search looks these terms' statistics up in the whole index
    /// once, before the segments run, instead of each segment looking them
    /// up for itself, as Lucene builds a term's statistics once per search
    /// in `TermQuery`'s `createWeight`. A term left out is looked up by
    /// each segment as before: the results are the same, only slower.
    ///
    /// The default collects nothing. Leaf queries that look terms up add
    /// them, and composite queries recurse into every child, including
    /// `MustNot` clauses and filters, whose `is_empty` and `cost` a
    /// segment may still ask. A query that froze its statistics when it was
    /// rewritten against the whole index adds nothing.
    ///
    /// # Arguments
    ///
    /// * `out` - The pairs are appended in query-tree order; a pair may
    ///   appear more than once.
    fn collect_scored_terms(&self, out: &mut Vec<(String, String)>) {
        let _ = out;
    }

    /// Apply field-level boosts to this query and its sub-queries.
    fn apply_field_boosts(&mut self, boosts: &HashMap<String, f32>) {
        if let Some(f) = self.field()
            && let Some(&b) = boosts.get(f)
        {
            self.set_boost(self.boost() * b);
        }
    }

    /// Reject a boost that is not finite or is negative (`-0.0` included,
    /// as in Lucene's `BoostQuery`) in this query or any of its sub-queries
    /// (Issue #1550).
    ///
    /// A boost multiplies the score: a negative one makes it negative, which
    /// the collectors' `0.0` threshold drops, and a non-finite one gives
    /// `NaN` or infinite scores. A boost of `0` is accepted. The checks run
    /// where a query is received, before anything returns early, so the
    /// outcome does not depend on the data:
    /// [`Engine::search`](crate::engine::Engine::search) and the lexical
    /// searcher's `search` and `count`.
    ///
    /// The default checks [`boost`](Self::boost). Composite queries override
    /// this to check every child too, including `MustNot` clauses and
    /// filters, whose boosts have no effect. A query with another scoring
    /// parameter that has a range checks it here too:
    /// [`MultiFieldQuery`](crate::lexical::query::advanced_query::MultiFieldQuery)'s
    /// `tie_breaker` must be in `[0, 1]` (Issue #1570). So does a query
    /// parameter that would otherwise match nothing without an error:
    /// [`NumericRangeQuery`]
    /// rejects a `NaN` bound (Issue #1601), and a multi-term query a limit of
    /// no terms (Issue #1740). A [`FuzzyQuery`] rejects more than 2 edits
    /// (Issue #1965), where its automaton has no DFA.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] naming the first query (or
    /// per-field boost, `tie_breaker`, range bound or limit) found out of
    /// range.
    fn validate_boosts(&self) -> Result<()> {
        check_query_boost(self.boost(), || self.description())
    }

    /// This query's leaf clauses and the nesting of its compound queries
    /// (Issue #1965), which [`Engine::search`](crate::engine::Engine::search)
    /// checks against its [`QueryLimits`](crate::engine::limits::QueryLimits)
    /// before anything is searched.
    ///
    /// The default is a leaf: [`QueryShape::LEAF`]. A query that holds other
    /// queries overrides this with [`QueryShape::compound`] over every one
    /// of them, filters and `MustNot` clauses included, as Lucene counts the
    /// leaf queries of a query as a whole.
    fn shape(&self) -> QueryShape {
        QueryShape::LEAF
    }

    /// Return a stable, canonical cache key identifying the **set of documents**
    /// this query matches within a reader snapshot, or `None` if the query must
    /// not be cached.
    ///
    /// This key backs the snapshot-scoped filter/doc-id result cache
    /// (see [`QueryFilterCache`](crate::lexical::index::inverted::query_cache::QueryFilterCache)).
    /// It is **score-independent**: two queries that match the same document set
    /// must produce the same key, and the query's boost — which only scales
    /// scores, never changes membership — is deliberately excluded.
    ///
    /// # Correctness contract
    ///
    /// Returning `Some(key)` is a promise that the key is *canonical*: any two
    /// query instances that would match different document sets MUST yield
    /// different keys. Implementors that cannot guarantee this (e.g. a key built
    /// from a non-deterministic `HashMap` iteration order, or one that omits a
    /// membership-affecting parameter) MUST return `None` so the query bypasses
    /// the cache and is evaluated fresh. The default is `None` (not cacheable),
    /// which is always safe.
    ///
    /// Keys are namespaced with a per-type tag (e.g. `"term|…"`) so that two
    /// different query types can never collide in the shared cache map.
    ///
    /// # Returns
    ///
    /// `Some(canonical_key)` if this query may be cached, `None` otherwise.
    fn cache_key(&self) -> Option<String> {
        None
    }
}

/// Whether `boost` is a usable boost: finite and at least `0`, with `-0.0`
/// rejected as in Lucene's `BoostQuery` (Issues #1540, #1550). A `-0.0`
/// boost gives `-0.0` scores, which rank below every `+0.0`.
pub(crate) fn is_valid_boost(boost: f32) -> bool {
    boost.is_finite() && boost.is_sign_positive()
}

/// Check a query's own boost (see [`Query::validate_boosts`]).
///
/// `description` describes the query and runs only when the boost is out
/// of range.
///
/// # Errors
///
/// Returns [`LaurusError::InvalidArgument`] when the boost is not finite or
/// is negative.
pub(crate) fn check_query_boost(boost: f32, description: impl FnOnce() -> String) -> Result<()> {
    if is_valid_boost(boost) {
        return Ok(());
    }
    Err(LaurusError::invalid_argument(format!(
        "query boost must be finite and at least 0, got {boost}: {}",
        description()
    )))
}

/// Check the values of a per-field boost map, such as a request's
/// `field_boosts` or [`AdvancedQuery`]'s field boosts, reporting the first
/// bad field in key order as `{owner} for field "{field}" must be finite and
/// at least 0, got {boost}`.
///
/// # Errors
///
/// Returns [`LaurusError::InvalidArgument`] when a boost is not finite or is
/// negative.
pub(crate) fn check_field_boosts(owner: &str, boosts: &HashMap<String, f32>) -> Result<()> {
    match boosts
        .iter()
        .filter(|&(_, &boost)| !is_valid_boost(boost))
        .min_by(|a, b| a.0.cmp(b.0))
    {
        Some((field, boost)) => Err(LaurusError::invalid_argument(format!(
            "{owner} for field {field:?} must be finite and at least 0, got {boost}"
        ))),
        None => Ok(()),
    }
}

#[cfg(test)]
mod highlight_term_tests {
    use super::*;
    use crate::lexical::index::inverted::core::automaton::Automaton;
    use crate::lexical::query::advanced_query::MultiFieldQuery;
    use crate::lexical::query::range::RangeQuery;
    use crate::lexical::query::span::{
        SpanNearQuery, SpanQueryWrapper, SpanTermQuery, SpanWithinQuery,
    };

    fn collect(query: &dyn Query, field: Option<&str>) -> Vec<HighlightTerm> {
        let mut out = Vec::new();
        query.collect_highlight_terms(field, &mut out);
        out
    }

    fn exact(terms: &[HighlightTerm]) -> Vec<&str> {
        terms
            .iter()
            .map(|term| match term {
                HighlightTerm::Exact(text) => text.as_str(),
                other => panic!("expected Exact, got {other:?}"),
            })
            .collect()
    }

    #[test]
    fn term_query_is_gated_by_field_and_skips_empty_terms() {
        let query = TermQuery::new("body", "rust");
        assert_eq!(exact(&collect(&query, Some("body"))), ["rust"]);
        assert_eq!(exact(&collect(&query, None)), ["rust"]);
        assert!(collect(&query, Some("title")).is_empty());
        assert!(collect(&TermQuery::new("body", ""), None).is_empty());
    }

    #[test]
    fn synonym_query_is_gated_by_field_and_covers_every_alternative() {
        let query = SynonymQuery::new("body", vec!["big", "large"]);
        assert_eq!(exact(&collect(&query, Some("body"))), ["big", "large"]);
        assert_eq!(exact(&collect(&query, None)), ["big", "large"]);
        assert!(collect(&query, Some("title")).is_empty());
    }

    #[test]
    fn phrase_query_keeps_terms_and_slop() {
        let query = PhraseQuery::new("body", vec!["hello".into(), "world".into()]).with_slop(2);
        match collect(&query, Some("body")).as_slice() {
            [HighlightTerm::Phrase { positions, slop }] => {
                assert_eq!(positions, &[vec!["hello"], vec!["world"]]);
                assert_eq!(*slop, 2);
            }
            other => panic!("expected one Phrase, got {other:?}"),
        }
        assert!(collect(&query, Some("title")).is_empty());
        assert!(collect(&PhraseQuery::new("body", Vec::new()), None).is_empty());
    }

    #[test]
    fn multi_term_queries_yield_their_matcher_shapes() {
        assert!(matches!(
            collect(&PrefixQuery::new("body", "ru"), Some("body")).as_slice(),
            [HighlightTerm::Prefix(prefix)] if prefix == "ru"
        ));
        assert!(collect(&PrefixQuery::new("body", ""), None).is_empty());

        let wildcard = WildcardQuery::new("body", "r?st").unwrap();
        assert!(matches!(
            collect(&wildcard, Some("body")).as_slice(),
            [HighlightTerm::Regex(regex)] if regex.is_match("rust") && !regex.is_match("roast")
        ));

        let regexp = RegexpQuery::new("body", "^ru.*").unwrap();
        assert!(matches!(
            collect(&regexp, Some("body")).as_slice(),
            [HighlightTerm::Regex(regex)] if regex.is_match("rusty") && !regex.is_match("trust")
        ));

        let fuzzy = FuzzyQuery::new("body", "rust").max_edits(1);
        assert!(matches!(
            collect(&fuzzy, Some("body")).as_slice(),
            [HighlightTerm::Fuzzy(automaton)] if automaton.matches("rusty") && !automaton.matches("roast")
        ));
        assert!(collect(&fuzzy, Some("title")).is_empty());
    }

    #[test]
    fn boolean_query_skips_must_not_but_keeps_filters() {
        let mut query = BooleanQuery::new();
        query.add_must(Box::new(TermQuery::new("body", "rust")));
        query.add_must_not(Box::new(TermQuery::new("body", "java")));
        query.add_filter(Box::new(TermQuery::new("body", "search")));
        let mut nested = BooleanQuery::new();
        nested.add_should(Box::new(TermQuery::new("body", "engine")));
        nested.add_should(Box::new(TermQuery::new("title", "engine")));
        query.add_should(Box::new(nested));

        assert_eq!(
            exact(&collect(&query, Some("body"))),
            ["rust", "search", "engine"]
        );
        assert_eq!(
            exact(&collect(&query, None)),
            ["rust", "search", "engine", "engine"]
        );
    }

    #[test]
    fn advanced_query_skips_negative_filters() {
        let query = AdvancedQuery::new(Box::new(TermQuery::new("body", "rust")))
            .with_filter(Box::new(TermQuery::new("body", "fast")))
            .with_negative_filter(Box::new(TermQuery::new("body", "slow")))
            .with_post_filter(Box::new(TermQuery::new("body", "safe")));
        assert_eq!(
            exact(&collect(&query, Some("body"))),
            ["rust", "fast", "safe"]
        );
    }

    #[test]
    fn multi_field_query_yields_its_text_for_configured_fields_only() {
        let query = MultiFieldQuery::new("rust".to_string())
            .add_field("title".to_string(), 2.0)
            .add_field("body".to_string(), 1.0);
        assert_eq!(exact(&collect(&query, Some("body"))), ["rust"]);
        assert_eq!(exact(&collect(&query, None)), ["rust"]);
        assert!(collect(&query, Some("tags")).is_empty());
    }

    #[test]
    fn span_wrapper_collects_every_span_term_in_its_field() {
        let clauses: Vec<Box<dyn SpanQuery>> = vec![
            Box::new(SpanTermQuery::new("body", "rust")),
            Box::new(SpanTermQuery::new("body", "safety")),
        ];
        let near = SpanNearQuery::new("body", clauses, 3, true);
        let within = SpanWithinQuery::new(
            "body",
            Box::new(near),
            Box::new(SpanTermQuery::new("body", "memory")),
            5,
        );
        let query = SpanQueryWrapper::new(Box::new(within));
        assert_eq!(
            exact(&collect(&query, Some("body"))),
            ["rust", "safety", "memory"]
        );
        assert!(collect(&query, Some("title")).is_empty());
    }

    #[test]
    fn range_query_yields_nothing() {
        let query = RangeQuery::new("body", Some("a".to_string()), Some("z".to_string()));
        assert!(collect(&query, None).is_empty());
    }
}

#[cfg(test)]
mod leaf_field_tests {
    use super::*;
    use crate::data::GeoEcefPoint;
    use crate::lexical::core::field::NumericType;
    use crate::lexical::query::range::{DateTimeRangeQuery, RangeQuery};

    /// Every single-field leaf query type that is neither a term,
    /// `PhraseQuery`, prefix nor fuzzy query, built on `field` (#1131).
    fn leaf_queries(field: &str) -> Vec<(&'static str, Box<dyn Query>)> {
        let point = || GeoPoint {
            lat: 35.0,
            lon: 139.0,
        };
        let ecef = |v: f64| GeoEcefPoint { x: v, y: v, z: v };
        let bbox = GeoBoundingBox::new(
            GeoPoint {
                lat: 34.0,
                lon: 138.0,
            },
            GeoPoint {
                lat: 36.0,
                lon: 140.0,
            },
        )
        .unwrap();

        vec![
            (
                "WildcardQuery",
                Box::new(WildcardQuery::new(field, "fo?").unwrap()),
            ),
            (
                "RegexpQuery",
                Box::new(RegexpQuery::new(field, "^fo.*").unwrap()),
            ),
            (
                "RangeQuery",
                Box::new(RangeQuery::new(
                    field,
                    Some("a".to_string()),
                    Some("z".to_string()),
                )),
            ),
            (
                "NumericRangeQuery",
                Box::new(NumericRangeQuery::new(
                    field,
                    NumericType::Float,
                    Some(1.0),
                    Some(10.0),
                    true,
                    true,
                )),
            ),
            (
                "DateTimeRangeQuery",
                Box::new(DateTimeRangeQuery::new(field, None, None, true, true)),
            ),
            (
                "GeoDistanceQuery",
                Box::new(GeoDistanceQuery::new(field, point(), 1_000.0)),
            ),
            (
                "GeoBoundingBoxQuery",
                Box::new(GeoBoundingBoxQuery::new(field, bbox)),
            ),
            (
                "GeoPolygonQuery",
                Box::new(
                    GeoPolygonQuery::within_polygon(
                        field,
                        &[(34.0, 138.0), (34.0, 140.0), (36.0, 140.0)],
                        &[],
                    )
                    .unwrap(),
                ),
            ),
            (
                "Geo3dDistanceQuery",
                Box::new(Geo3dDistanceQuery::new(field, ecef(1.0), 1_000.0)),
            ),
            (
                "Geo3dBoundingBoxQuery",
                Box::new(Geo3dBoundingBoxQuery::new(field, ecef(0.0), ecef(1.0)).unwrap()),
            ),
            (
                "Geo3dNearestQuery",
                Box::new(Geo3dNearestQuery::new(field, ecef(1.0), 10)),
            ),
            (
                "GeoNearestQuery",
                Box::new(GeoNearestQuery::new(field, point(), 10)),
            ),
            (
                "GeoPolylineQuery",
                Box::new(
                    GeoPolylineQuery::within_distance(
                        field,
                        &[(34.0, 138.0), (36.0, 140.0)],
                        1_000.0,
                    )
                    .unwrap(),
                ),
            ),
            (
                "Geo3dPolylineQuery",
                Box::new(Geo3dPolylineQuery::new(
                    field,
                    Geo3dPolyline::new(vec![ecef(0.0), ecef(1.0)]).unwrap(),
                    1_000.0,
                )),
            ),
            (
                "Geo3dPolygonQuery",
                Box::new(Geo3dPolygonQuery::new(
                    field,
                    Geo3dPolygon::new(
                        vec![
                            GeoEcefPoint::new(1.0, 0.0, 0.0),
                            GeoEcefPoint::new(1.0, 0.1, 0.0),
                            GeoEcefPoint::new(1.0, 0.0, 0.1),
                        ],
                        vec![],
                    )
                    .unwrap(),
                )),
            ),
            (
                "GraphPhraseQuery",
                Box::new(GraphPhraseQuery::from_arcs(
                    field,
                    vec![
                        PhraseArc::new(0, 1, vec!["new".to_string()]),
                        PhraseArc::new(0, 2, vec!["nyc".to_string()]),
                        PhraseArc::new(1, 2, vec!["york".to_string()]),
                        PhraseArc::new(2, 3, vec!["city".to_string()]),
                    ],
                )),
            ),
            (
                "SynonymQuery",
                Box::new(SynonymQuery::new(field, vec!["big", "large"])),
            ),
        ]
    }

    /// `Query::field()` feeds `collect_field_refs`, which schema validation
    /// walks: a leaf that stays at the `None` default is invisible to it.
    #[test]
    fn every_single_field_leaf_query_reports_its_field() {
        for (name, query) in leaf_queries("price") {
            assert_eq!(query.field(), Some("price"), "{name}::field()");

            let mut refs = HashSet::new();
            query.collect_field_refs(&mut refs);
            assert_eq!(
                refs,
                HashSet::from(["price".to_string()]),
                "{name}::collect_field_refs"
            );
        }
    }

    /// Issue #1856: every leaf query matches by segment but `GeoNearestQuery`
    /// and `Geo3dNearestQuery`, and a query that holds one, in any clause,
    /// filter or wrapper, does not, unrewritten `AdvancedQuery` included. The
    /// same ones are those a search has pick their documents first (Issue
    /// #2142).
    #[test]
    fn only_a_nearest_query_or_one_holding_it_does_not_match_by_segment() {
        use crate::lexical::query::fuzzy::FuzzyQuery;
        use crate::lexical::query::phrase::PhraseQuery;
        use crate::lexical::query::prefix::PrefixQuery;

        let mut wrong = Vec::new();
        let mut leaves = leaf_queries("f");
        leaves.push(("TermQuery", Box::new(TermQuery::new("f", "a"))));
        leaves.push((
            "PhraseQuery",
            Box::new(PhraseQuery::new(
                "f",
                vec!["a".to_string(), "b".to_string()],
            )),
        ));
        leaves.push(("PrefixQuery", Box::new(PrefixQuery::new("f", "a"))));
        leaves.push(("FuzzyQuery", Box::new(FuzzyQuery::new("f", "a"))));
        for (name, query) in &leaves {
            let nearest = name.ends_with("NearestQuery");
            if query.matches_by_segment() == nearest || query.has_nearest() != nearest {
                wrong.push(format!("{name}: expected a nearest query: {nearest}"));
            }
        }

        let nearest = || -> Box<dyn Query> {
            Box::new(Geo3dNearestQuery::new(
                "f",
                GeoEcefPoint::new(1.0, 1.0, 1.0),
                3,
            ))
        };
        let term = || -> Box<dyn Query> { Box::new(TermQuery::new("f", "a")) };
        let holding: Vec<(&str, Box<dyn Query>)> = vec![
            (
                "Boolean Should",
                Box::new(
                    BooleanQueryBuilder::new()
                        .should(term())
                        .should(nearest())
                        .build(),
                ),
            ),
            (
                "Boolean Must",
                Box::new(
                    BooleanQueryBuilder::new()
                        .should(term())
                        .must(nearest())
                        .build(),
                ),
            ),
            (
                "Boolean Filter",
                Box::new(
                    BooleanQueryBuilder::new()
                        .should(term())
                        .filter(nearest())
                        .build(),
                ),
            ),
            (
                "Boolean MustNot",
                Box::new(
                    BooleanQueryBuilder::new()
                        .should(term())
                        .must_not(nearest())
                        .build(),
                ),
            ),
            (
                "ConstantScoreQuery",
                Box::new(ConstantScoreQuery::new(nearest())),
            ),
            (
                "AdvancedQuery core",
                Box::new(AdvancedQuery::new(nearest())),
            ),
            (
                "AdvancedQuery filter",
                Box::new(AdvancedQuery::new(term()).with_filter(nearest())),
            ),
            (
                "AdvancedQuery negative filter",
                Box::new(AdvancedQuery::new(term()).with_negative_filter(nearest())),
            ),
            (
                "AdvancedQuery post filter",
                Box::new(AdvancedQuery::new(term()).with_post_filter(nearest())),
            ),
        ];
        for (name, query) in &holding {
            if query.matches_by_segment() || !query.has_nearest() {
                wrong.push(format!("{name} does not tell that it holds one"));
            }
        }
        let plain: Vec<(&str, Box<dyn Query>)> = vec![
            (
                "Boolean of terms",
                Box::new(
                    BooleanQueryBuilder::new()
                        .should(term())
                        .must_not(term())
                        .build(),
                ),
            ),
            (
                "ConstantScoreQuery of a term",
                Box::new(ConstantScoreQuery::new(term())),
            ),
            (
                "AdvancedQuery of terms",
                Box::new(
                    AdvancedQuery::new(term())
                        .with_filter(term())
                        .with_negative_filter(term())
                        .with_post_filter(term()),
                ),
            ),
        ];
        for (name, query) in &plain {
            if !query.matches_by_segment() {
                wrong.push(format!("{name}: expected true"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1635: a query that reads more than one field reports all of
    /// them, so the engine's schema check sees every field. That is every
    /// field of a `MultiFieldQuery`, and the children of a composite span,
    /// which may name other fields than the composite; a span reports them
    /// as positional too.
    #[test]
    fn queries_over_several_fields_report_every_field() {
        use crate::lexical::query::advanced_query::MultiFieldQuery;
        use crate::lexical::query::span::{
            SpanContainingQuery, SpanNearQuery, SpanQuery, SpanQueryWrapper, SpanTermQuery,
            SpanWithinQuery,
        };

        let fields = |query: &dyn Query, positional: bool| {
            let mut refs = HashSet::new();
            if positional {
                query.collect_positional_field_refs(&mut refs);
            } else {
                query.collect_field_refs(&mut refs);
            }
            let mut names: Vec<String> = refs.into_iter().collect();
            names.sort();
            names
        };
        let multi = MultiFieldQuery::new("rust".to_string())
            .add_field("title".to_string(), 1.0)
            .add_field("body".to_string(), 1.0);
        assert_eq!(fields(&multi, false), ["body", "title"]);

        let term = |field: &str| -> Box<dyn SpanQuery> { Box::new(SpanTermQuery::new(field, "x")) };
        let spans: Vec<(&str, Box<dyn SpanQuery>)> = vec![
            (
                "near",
                Box::new(SpanNearQuery::new("a", vec![term("a"), term("b")], 1, true)),
            ),
            (
                "containing",
                Box::new(SpanContainingQuery::new("a", term("a"), term("b"))),
            ),
            (
                "within",
                Box::new(SpanWithinQuery::new("a", term("a"), term("b"), 1)),
            ),
        ];
        let mut wrong = Vec::new();
        for (name, span) in spans {
            let query = SpanQueryWrapper::new(span);
            for positional in [false, true] {
                let got = fields(&query, positional);
                if got != ["a", "b"] {
                    wrong.push(format!("{name} (positional: {positional}): {got:?}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// `apply_field_boosts` scales a leaf's boost only when its field is
    /// in the map — so it must know its field.
    #[test]
    fn field_boosts_reach_every_single_field_leaf_query() {
        let matching: HashMap<String, f32> = HashMap::from([("price".to_string(), 3.0)]);
        for (name, mut query) in leaf_queries("price") {
            let before = query.boost();
            query.apply_field_boosts(&matching);
            assert_eq!(query.boost(), before * 3.0, "{name}: boost must be scaled");
        }

        let other: HashMap<String, f32> = HashMap::from([("title".to_string(), 3.0)]);
        for (name, mut query) in leaf_queries("price") {
            let before = query.boost();
            query.apply_field_boosts(&other);
            assert_eq!(
                query.boost(),
                before,
                "{name}: a boost for another field must not apply"
            );
        }
    }
}

#[cfg(test)]
mod positional_field_ref_tests {
    use super::*;
    use crate::lexical::query::range::RangeQuery;
    use crate::lexical::query::span::{SpanQueryWrapper, SpanTermQuery};

    fn refs(query: &dyn Query) -> Vec<String> {
        let mut out = HashSet::new();
        query.collect_positional_field_refs(&mut out);
        let mut refs: Vec<String> = out.into_iter().collect();
        refs.sort();
        refs
    }

    fn phrase(field: &str, terms: &[&str]) -> Box<dyn Query> {
        let terms = terms.iter().map(|t| t.to_string()).collect();
        Box::new(PhraseQuery::new(field, terms))
    }

    /// A one-term phrase matches straight from the posting list, and an
    /// empty one matches nothing, so neither reads positions (#1247).
    #[test]
    fn phrase_query_needs_positions_only_with_two_or_more_terms() {
        assert_eq!(refs(phrase("body", &["rust", "search"]).as_ref()), ["body"]);
        assert!(refs(phrase("body", &["rust"]).as_ref()).is_empty());
        assert!(refs(phrase("body", &[]).as_ref()).is_empty());
    }

    #[test]
    fn span_query_always_needs_positions() {
        let query = SpanQueryWrapper::new(Box::new(SpanTermQuery::new("body", "rust")));
        assert_eq!(refs(&query), ["body"]);
    }

    #[test]
    fn position_free_leaves_report_nothing() {
        assert!(refs(&TermQuery::new("body", "rust")).is_empty());
        assert!(refs(&PrefixQuery::new("body", "ru")).is_empty());
        let range = RangeQuery::new("body", Some("a".to_string()), Some("z".to_string()));
        assert!(refs(&range).is_empty());
    }

    /// A phrase under `MustNot` or `Filter` still runs against the index,
    /// and without positions it would silently exclude or keep nothing.
    #[test]
    fn boolean_query_recurses_into_every_clause() {
        let mut nested = BooleanQuery::new();
        nested.add_should(phrase("summary", &["a", "b"]));

        let mut query = BooleanQuery::new();
        query.add_must(phrase("title", &["a", "b"]));
        query.add_must_not(phrase("body", &["a", "b"]));
        query.add_filter(phrase("tags", &["a", "b"]));
        query.add_should(Box::new(nested));
        query.add_should(phrase("path", &["one"]));

        assert_eq!(refs(&query), ["body", "summary", "tags", "title"]);
    }

    #[test]
    fn advanced_query_recurses_into_core_and_every_filter() {
        let query = AdvancedQuery::new(phrase("title", &["a", "b"]))
            .with_filter(phrase("body", &["a", "b"]))
            .with_negative_filter(phrase("tags", &["a", "b"]))
            .with_post_filter(phrase("summary", &["a", "b"]));
        assert_eq!(refs(&query), ["body", "summary", "tags", "title"]);
    }
}

#[cfg(test)]
mod scored_term_tests {
    use super::*;
    use crate::lexical::query::advanced_query::MultiFieldQuery;
    use crate::lexical::query::range::RangeQuery;
    use crate::lexical::query::span::{
        SpanNearQuery, SpanQueryWrapper, SpanTermQuery, SpanWithinQuery,
    };

    fn terms(query: &dyn Query) -> Vec<(String, String)> {
        let mut out = Vec::new();
        query.collect_scored_terms(&mut out);
        out
    }

    fn pairs(expected: &[(&str, &str)]) -> Vec<(String, String)> {
        expected
            .iter()
            .map(|(field, term)| (field.to_string(), term.to_string()))
            .collect()
    }

    #[test]
    fn a_term_query_lists_its_term() {
        assert_eq!(
            terms(&TermQuery::new("body", "rust")),
            pairs(&[("body", "rust")])
        );
    }

    /// A segment asks every clause's `is_empty` and `cost`, the `MustNot`
    /// and `Filter` clauses included.
    #[test]
    fn a_boolean_query_lists_every_clause_in_order() {
        let mut nested = BooleanQuery::new();
        nested.add_should(Box::new(TermQuery::new("body", "engine")));
        nested.add_should(Box::new(TermQuery::new("title", "engine")));
        let mut query = BooleanQuery::new();
        query.add_must(Box::new(TermQuery::new("body", "rust")));
        query.add_must_not(Box::new(TermQuery::new("body", "java")));
        query.add_filter(Box::new(TermQuery::new("body", "search")));
        query.add_should(Box::new(nested));
        query.add_should(Box::new(TermQuery::new("body", "rust")));
        assert_eq!(
            terms(&query),
            pairs(&[
                ("body", "rust"),
                ("body", "java"),
                ("body", "search"),
                ("body", "engine"),
                ("title", "engine"),
                ("body", "rust"),
            ])
        );
    }

    #[test]
    fn a_constant_score_query_lists_the_query_it_wraps() {
        let query = ConstantScoreQuery::new(Box::new(TermQuery::new("body", "rust")));
        assert_eq!(terms(&query), pairs(&[("body", "rust")]));
    }

    #[test]
    fn an_advanced_query_lists_its_core_and_every_filter() {
        let query = AdvancedQuery::new(Box::new(TermQuery::new("body", "rust")))
            .with_filter(Box::new(TermQuery::new("body", "fast")))
            .with_negative_filter(Box::new(TermQuery::new("body", "slow")))
            .with_post_filter(Box::new(TermQuery::new("body", "safe")));
        assert_eq!(
            terms(&query),
            pairs(&[
                ("body", "rust"),
                ("body", "fast"),
                ("body", "slow"),
                ("body", "safe"),
            ])
        );
    }

    #[test]
    fn a_multi_field_query_lists_its_text_in_every_field() {
        let query = MultiFieldQuery::new("rust".to_string())
            .add_field("title".to_string(), 2.0)
            .add_field("body".to_string(), 1.0);
        assert_eq!(terms(&query), pairs(&[("body", "rust"), ("title", "rust")]));
    }

    #[test]
    fn a_span_query_lists_every_term_of_its_plan_once() {
        let clauses: Vec<Box<dyn SpanQuery>> = vec![
            Box::new(SpanTermQuery::new("body", "rust")),
            Box::new(SpanTermQuery::new("body", "safety")),
            Box::new(SpanTermQuery::new("body", "rust")),
        ];
        let near = SpanNearQuery::new("body", clauses, 3, true);
        let within = SpanWithinQuery::new(
            "body",
            Box::new(near),
            Box::new(SpanTermQuery::new("body", "memory")),
            5,
        );
        let query = SpanQueryWrapper::new(Box::new(within));
        assert_eq!(
            terms(&query),
            pairs(&[("body", "rust"), ("body", "safety"), ("body", "memory")])
        );
    }

    /// Queries that freeze their statistics when rewritten, or look no
    /// term up, list nothing.
    #[test]
    fn queries_that_look_no_term_up_on_a_segment_list_nothing() {
        let phrase = PhraseQuery::new("body", vec!["rust".to_string(), "safety".to_string()]);
        assert!(terms(&phrase).is_empty());
        assert!(terms(&PrefixQuery::new("body", "ru")).is_empty());
        let range = RangeQuery::new("body", Some("a".to_string()), Some("z".to_string()));
        assert!(terms(&range).is_empty());
    }
}
