//! Searcher trait for lexical search execution.

use std::collections::HashMap;
use std::sync::Arc;

use roaring::RoaringTreemap;
use serde::{Deserialize, Serialize};

use crate::data::{GeoEcefPoint, GeoPoint};
use crate::error::{LaurusError, Result};
use crate::lexical::core::field::FieldValue;
use crate::lexical::query::{LexicalSearchResults, Query};
use crate::lexical::reader::LexicalIndexReader;

pub use crate::lexical::index::structures::highlight_offsets::{StoredToken, StoredTokens};

/// Sort order for search results.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SortOrder {
    /// Ascending order (lowest to highest).
    #[default]
    Asc,
    /// Descending order (highest to lowest).
    Desc,
}

impl SortOrder {
    /// The order's name in a request of a front end: `asc` or `desc`.
    pub fn as_str(self) -> &'static str {
        match self {
            SortOrder::Asc => "asc",
            SortOrder::Desc => "desc",
        }
    }
}

impl std::str::FromStr for SortOrder {
    type Err = LaurusError;

    /// Reads an order's name ([`SortOrder::as_str`]), ignoring ASCII case.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] for any other text.
    fn from_str(name: &str) -> Result<Self> {
        [SortOrder::Asc, SortOrder::Desc]
            .into_iter()
            .find(|order| name.eq_ignore_ascii_case(order.as_str()))
            .ok_or_else(|| {
                LaurusError::invalid_argument(format!(
                    "unknown sort order \"{name}\", expected \"asc\" or \"desc\""
                ))
            })
    }
}

/// The point that distances are measured from (Issue #2143), of the kind of
/// the field whose points are measured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DistanceCenter {
    /// For a `Geo` field: a latitude and a longitude. The distance is the
    /// great-circle distance on a sphere ([`GeoPoint::distance_to`]).
    Geo(GeoPoint),
    /// For a `Geo3d` field: ECEF coordinates. The distance is the
    /// straight-line distance.
    Geo3d(GeoEcefPoint),
}

impl From<GeoPoint> for DistanceCenter {
    fn from(center: GeoPoint) -> Self {
        DistanceCenter::Geo(center)
    }
}

impl From<GeoEcefPoint> for DistanceCenter {
    fn from(center: GeoEcefPoint) -> Self {
        DistanceCenter::Geo3d(center)
    }
}

/// What to sort search results by.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum SortField {
    /// Sort by relevance score (default).
    #[default]
    Score,
    /// Sort by a document field value.
    ///
    /// A document without a value comes last, in both orders (Issue #2154).
    /// Of equal values, the smaller document id comes first.
    Field {
        /// Field name to sort by: `_id`, or a stored field. Through
        /// `Engine::search`, a field that is unknown or not stored fails the
        /// search with `InvalidArgument` (Issue #2143). So does a vector
        /// field, and a `Geo` or a `Geo3d` one: points have no order of their
        /// own, so they are sorted by [`Distance`](Self::Distance).
        name: String,
        /// Sort order.
        order: SortOrder,
    },
    /// Sort by the distance of a field's points from a center (Issue #2143).
    ///
    /// A document with several points counts with its closest one, in both
    /// orders. A document without a point comes last, in both orders. At the
    /// same distance, the smaller document id comes first.
    ///
    /// The distance of every match is measured. For the nearest few
    /// documents only, a nearest query
    /// ([`GeoNearestQuery`](crate::lexical::query::GeoNearestQuery),
    /// [`Geo3dNearestQuery`](crate::lexical::query::Geo3dNearestQuery))
    /// reads far fewer of them.
    Distance {
        /// The `Geo` or `Geo3d` field whose points are measured.
        field: String,
        /// The point the distances are from.
        center: DistanceCenter,
        /// Sort order: nearest first for [`SortOrder::Asc`].
        order: SortOrder,
    },
}

/// How many matches a search counts for its total (Issue #1472), as
/// Elasticsearch's `track_total_hits` and Lucene's `totalHitsThreshold`
/// choose it.
///
/// Counting has a cost: until the count reaches the threshold, the search
/// cannot skip the documents that block-max pruning would skip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TrackTotalHits {
    /// No total: the search counts nothing more than it ranks, and reports
    /// no total.
    #[default]
    Disabled,
    /// Count the matches exactly up to `n`. From `n` matches on, the total
    /// is [`TotalHits::at_least`]`(n)`. `n` must be at least 1.
    UpTo(u64),
    /// Count every match. This visits every match, as without pruning.
    Exact,
}

impl TrackTotalHits {
    /// The number of matches a collector counts before it prunes: `None`
    /// for [`Self::Disabled`], `u64::MAX` for [`Self::Exact`].
    ///
    /// # Returns
    ///
    /// The threshold, or `None` when no total is asked for.
    pub fn threshold(self) -> Option<u64> {
        match self {
            TrackTotalHits::Disabled => None,
            TrackTotalHits::UpTo(n) => Some(n),
            TrackTotalHits::Exact => Some(u64::MAX),
        }
    }
}

/// Whether a [`TotalHits`] value is the number of matches or a lower bound
/// of it (Issue #1472), as Lucene's `TotalHits.Relation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TotalHitsRelation {
    /// The value is the number of matches.
    Exact,
    /// The number of matches is at least the value.
    AtLeast,
}

/// The total number of matches of a search (Issue #1472): a value, and
/// whether it is exact or a lower bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TotalHits {
    /// The number of matches, or a lower bound of it.
    pub value: u64,
    /// Whether `value` is exact or a lower bound.
    pub relation: TotalHitsRelation,
}

impl TotalHits {
    /// An exact total.
    ///
    /// # Arguments
    ///
    /// * `value` - The number of matches.
    pub fn exact(value: u64) -> Self {
        TotalHits {
            value,
            relation: TotalHitsRelation::Exact,
        }
    }

    /// A lower bound of the total.
    ///
    /// # Arguments
    ///
    /// * `value` - A number the matches are at least.
    pub fn at_least(value: u64) -> Self {
        TotalHits {
            value,
            relation: TotalHitsRelation::AtLeast,
        }
    }

    /// The total of a search that counted `counted` matches with a
    /// collector that does not prune before it has counted `threshold`.
    /// Below the threshold nothing was skipped, so the count is exact;
    /// from it on, the total is a lower bound, capped at the threshold so
    /// that it does not depend on how far the search went past it.
    ///
    /// # Arguments
    ///
    /// * `counted` - The matches the search counted.
    /// * `threshold` - The threshold it counted up to.
    pub(crate) fn from_count(counted: u64, threshold: u64) -> Self {
        if counted < threshold {
            TotalHits::exact(counted)
        } else {
            TotalHits::at_least(threshold)
        }
    }
}

/// Configuration for search operations.
#[derive(Debug, Clone)]
pub struct LexicalSearchParams {
    /// Maximum number of results to return.
    pub limit: usize,
    /// Minimum score threshold.
    pub min_score: f32,
    /// Whether to load document content.
    pub load_documents: bool,
    /// Timeout for search operations in milliseconds.
    pub timeout_ms: Option<u64>,
    /// Enable parallel search for better performance on multi-core systems.
    pub parallel: bool,
    /// Sort results by score, by a field or by a distance.
    pub sort_by: SortField,
    /// How many matches to count for the total (Issue #1472). The default,
    /// [`TrackTotalHits::Disabled`], reports no total.
    pub track_total_hits: TrackTotalHits,
}

impl Default for LexicalSearchParams {
    fn default() -> Self {
        LexicalSearchParams {
            limit: 10,
            min_score: 0.0,
            load_documents: true,
            timeout_ms: None,
            parallel: false,
            sort_by: SortField::default(),
            track_total_hits: TrackTotalHits::default(),
        }
    }
}

/// Query representation that can be either a DSL string or a Query object.
///
/// Through `Engine::search`, either may read only the schema's lexical
/// fields and `_id`; any other field fails the search with
/// `InvalidArgument` (Issue #1635). A `LexicalStore` searched directly has
/// no schema and checks no field.
#[derive(Debug)]
pub enum LexicalSearchQuery {
    /// Query specified as a DSL string (will be parsed at search time). A
    /// bare term expands to the schema's default fields under
    /// `Engine::search`, and to the store's under `LexicalStore::search`.
    Dsl(String),
    /// Query specified as a Query object.
    Obj(Box<dyn Query>),
}

/// Search request containing query and configuration.
#[derive(Debug)]
pub struct LexicalSearchRequest {
    /// The query to execute.
    pub query: LexicalSearchQuery,
    /// Search configuration.
    pub params: LexicalSearchParams,
    /// Field-level boosts for lexical scoring.
    /// Applied at the Engine level before search execution.
    pub field_boosts: HashMap<String, f32>,
}

impl Clone for LexicalSearchQuery {
    fn clone(&self) -> Self {
        match self {
            LexicalSearchQuery::Dsl(s) => LexicalSearchQuery::Dsl(s.clone()),
            LexicalSearchQuery::Obj(q) => LexicalSearchQuery::Obj(q.clone_box()),
        }
    }
}

impl Clone for LexicalSearchRequest {
    fn clone(&self) -> Self {
        LexicalSearchRequest {
            query: self.query.clone(),
            params: self.params.clone(),
            field_boosts: self.field_boosts.clone(),
        }
    }
}

impl From<String> for LexicalSearchQuery {
    fn from(s: String) -> Self {
        LexicalSearchQuery::Dsl(s)
    }
}

impl From<&str> for LexicalSearchQuery {
    fn from(s: &str) -> Self {
        LexicalSearchQuery::Dsl(s.to_string())
    }
}

impl From<Box<dyn Query>> for LexicalSearchQuery {
    fn from(q: Box<dyn Query>) -> Self {
        LexicalSearchQuery::Obj(q)
    }
}

impl LexicalSearchQuery {
    /// Parse DSL string into Query object using the given analyzer.
    pub fn into_query(
        self,
        analyzer: &Arc<dyn crate::analysis::analyzer::analyzer::Analyzer>,
    ) -> crate::error::Result<Box<dyn Query>> {
        match self {
            LexicalSearchQuery::Dsl(dsl_string) => {
                let parser =
                    crate::lexical::query::parser::LexicalQueryParser::new(analyzer.clone());
                parser.parse(&dsl_string)
            }
            LexicalSearchQuery::Obj(query) => Ok(query),
        }
    }

    /// Extract the Query object.
    ///
    /// Returns an error if this is a DSL string variant.
    pub fn unwrap_query(self) -> crate::error::Result<Box<dyn Query>> {
        match self {
            LexicalSearchQuery::Obj(query) => Ok(query),
            LexicalSearchQuery::Dsl(_) => Err(crate::error::LaurusError::invalid_argument(
                "Expected Query object, found DSL string",
            )),
        }
    }
}

impl LexicalSearchRequest {
    /// Create a new search request from a query object.
    pub fn new(query: Box<dyn Query>) -> Self {
        LexicalSearchRequest {
            query: LexicalSearchQuery::Obj(query),
            params: LexicalSearchParams::default(),
            field_boosts: HashMap::new(),
        }
    }

    /// Create a new search request from a DSL query string.
    pub fn from_dsl(dsl: impl Into<String>) -> Self {
        LexicalSearchRequest {
            query: LexicalSearchQuery::Dsl(dsl.into()),
            params: LexicalSearchParams::default(),
            field_boosts: HashMap::new(),
        }
    }

    /// Set the maximum number of results to return.
    pub fn limit(mut self, limit: usize) -> Self {
        self.params.limit = limit;
        self
    }

    /// Set the minimum score threshold.
    pub fn min_score(mut self, min_score: f32) -> Self {
        self.params.min_score = min_score;
        self
    }

    /// Set whether to load document content.
    pub fn load_documents(mut self, load_documents: bool) -> Self {
        self.params.load_documents = load_documents;
        self
    }

    /// Set the search timeout.
    pub fn timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.params.timeout_ms = Some(timeout_ms);
        self
    }

    /// Enable parallel search.
    pub fn parallel(mut self, parallel: bool) -> Self {
        self.params.parallel = parallel;
        self
    }

    /// Set how many matches to count for the total (Issue #1472).
    ///
    /// # Arguments
    ///
    /// * `track_total_hits` - [`TrackTotalHits::Disabled`] (the default),
    ///   [`TrackTotalHits::UpTo`] or [`TrackTotalHits::Exact`].
    pub fn track_total_hits(mut self, track_total_hits: TrackTotalHits) -> Self {
        self.params.track_total_hits = track_total_hits;
        self
    }

    /// Sort results by a field in ascending order.
    pub fn sort_by_field_asc(mut self, field: &str) -> Self {
        self.params.sort_by = SortField::Field {
            name: field.to_string(),
            order: SortOrder::Asc,
        };
        self
    }

    /// Sort results by a field in descending order.
    pub fn sort_by_field_desc(mut self, field: &str) -> Self {
        self.params.sort_by = SortField::Field {
            name: field.to_string(),
            order: SortOrder::Desc,
        };
        self
    }

    /// Sort results by the distance of `field`'s points from `center`
    /// (Issue #2143). See [`SortField::Distance`].
    ///
    /// # Arguments
    ///
    /// * `field` - A `Geo` or a `Geo3d` field.
    /// * `center` - The point the distances are from, of the field's kind.
    /// * `order` - [`SortOrder::Asc`] for the nearest first.
    pub fn sort_by_distance(
        mut self,
        field: &str,
        center: impl Into<DistanceCenter>,
        order: SortOrder,
    ) -> Self {
        self.params.sort_by = SortField::Distance {
            field: field.to_string(),
            center: center.into(),
            order,
        };
        self
    }

    /// Sort results by relevance score (default).
    pub fn sort_by_score(mut self) -> Self {
        self.params.sort_by = SortField::Score;
        self
    }

    /// Add a field-level boost for lexical scoring.
    pub fn with_field_boost(mut self, field: impl Into<String>, boost: f32) -> Self {
        self.field_boosts.insert(field.into(), boost);
        self
    }
}

/// One document's answer from [`LexicalSearcher::doc_values_batch`]
/// (Issue #1297).
#[derive(Debug, Clone, PartialEq)]
pub enum DocValueLookup {
    /// The document's DocValues value.
    Value(FieldValue),
    /// The document's segment has a DocValues column for the field and no
    /// value in it for the document: the document has no value.
    Absent,
    /// No DocValues column answers for the document: its segment predates
    /// the column, the snapshot does not hold the document, or the searcher
    /// keeps no DocValues. Read the stored document instead.
    Unknown,
}

/// One document's answer from [`LexicalSearcher::highlight_tokens_batch`]
/// (Issue #596).
#[derive(Debug, Clone, PartialEq)]
pub enum HighlightTokensLookup {
    /// The field's tokens as the analyzer produced them when the document
    /// was indexed, one [`StoredTokens`] per element of the field's value
    /// (one for a single value): the element's distinct terms, and its
    /// tokens naming them (Issue #1880). Their offsets are bytes of that
    /// element's stored text. [`StoredTokens::to_tokens`] builds the
    /// [`Token`](crate::analysis::token::Token)s.
    Tokens(Vec<StoredTokens>),
    /// No tokens answer for the document: its segment stores none for the
    /// field, the snapshot does not hold the document, or the searcher keeps
    /// none. Analyze the stored text instead.
    Unknown,
}

/// Trait for lexical search implementations.
///
/// This trait defines the interface for executing searches against lexical indexes.
pub trait LexicalSearcher: Send + Sync + std::fmt::Debug {
    /// Execute a search with the given request.
    fn search(&self, request: LexicalSearchRequest) -> Result<LexicalSearchResults>;

    /// Count the number of matching documents for a request.
    ///
    /// Returns the number of documents that match the given search request,
    /// applying the min_score threshold if specified in the request parameters.
    /// Only a positive threshold needs the matches scored; without one, an
    /// implementation may count them without scoring them, as the inverted
    /// index's searcher does (Issue #1856).
    fn count(&self, request: LexicalSearchRequest) -> Result<u64>;

    /// The live documents whose `field` holds exactly `term`, looked up
    /// without running a search (Issue #1420).
    ///
    /// Must return the same documents as an unbounded search for a
    /// `TermQuery` on the term, or `None` when the implementation cannot
    /// answer that way; the caller then runs that search. The default
    /// implementation always returns `None`.
    ///
    /// # Arguments
    ///
    /// * `field` - Field the term belongs to.
    /// * `term` - The exact term, as indexed.
    ///
    /// # Returns
    ///
    /// The matching document ids, in no particular order, or `None`.
    fn live_doc_ids_for_term(&self, field: &str, term: &str) -> Result<Option<Vec<u64>>> {
        let _ = (field, term);
        Ok(None)
    }

    /// The DocValues value of `field` for each of `doc_ids`, in the same
    /// order, read from this searcher's snapshot (Issue #1297).
    ///
    /// The default implementation answers
    /// [`Unknown`](DocValueLookup::Unknown) for every id.
    ///
    /// # Arguments
    ///
    /// * `field` - The DocValues field.
    /// * `doc_ids` - The internal document ids to look up.
    ///
    /// # Returns
    ///
    /// One [`DocValueLookup`] per id.
    fn doc_values_batch(&self, field: &str, doc_ids: &[u64]) -> Result<Vec<DocValueLookup>> {
        let _ = field;
        Ok(vec![DocValueLookup::Unknown; doc_ids.len()])
    }

    /// Look up the stored tokens of `field` for each of `doc_ids`, from this
    /// searcher's snapshot (Issue #596): what highlighting reads instead of
    /// analyzing each hit's stored text again.
    ///
    /// The default keeps no tokens and answers
    /// [`Unknown`](HighlightTokensLookup::Unknown) for every id.
    ///
    /// # Arguments
    ///
    /// * `field` - A field that stores its tokens (`highlight_offsets`).
    /// * `doc_ids` - The internal document ids to look up.
    ///
    /// # Returns
    ///
    /// One [`HighlightTokensLookup`] per id.
    ///
    /// # Errors
    ///
    /// Returns an error if a segment's stored tokens cannot be read.
    fn highlight_tokens_batch(
        &self,
        field: &str,
        doc_ids: &[u64],
    ) -> Result<Vec<HighlightTokensLookup>> {
        let _ = field;
        Ok(vec![HighlightTokensLookup::Unknown; doc_ids.len()])
    }

    /// Return the set of document ids matching `query`, ignoring score
    /// thresholds (Issue [#578](https://github.com/mosuka/laurus/issues/578)).
    ///
    /// This powers filter evaluation: a filter selects documents without
    /// affecting relevance, so the result is a score-independent doc-id set.
    /// Implementations backed by a snapshot-scoped cache (notably
    /// [`InvertedIndexSearcher`](crate::lexical::index::inverted::searcher::InvertedIndexSearcher))
    /// memoise the set so repeated filters are served without re-walking
    /// posting lists.
    ///
    /// The default implementation drains an unbounded [`search`](Self::search)
    /// and collects the matching doc ids — correct for any searcher but
    /// uncached. The returned set excludes deleted documents.
    ///
    /// # Arguments
    ///
    /// * `query` - The query whose matching document set is requested.
    ///
    /// # Returns
    ///
    /// An `Arc<RoaringTreemap>` of matching document ids.
    fn matching_doc_ids(&self, query: Box<dyn Query>) -> Result<Arc<RoaringTreemap>> {
        let request = LexicalSearchRequest::new(query)
            .limit(usize::MAX)
            .load_documents(false);
        let results = self.search(request)?;
        let mut bitmap = RoaringTreemap::new();
        for hit in results.hits {
            bitmap.insert(hit.doc_id);
        }
        Ok(Arc::new(bitmap))
    }

    /// The index reader this searcher searches, so that a caller can read
    /// the terms of the same snapshot its searches see (Issue #598).
    ///
    /// The default implementation returns `None`, for a searcher that is
    /// not backed by a [`LexicalIndexReader`].
    ///
    /// # Returns
    ///
    /// The reader, or `None`.
    fn index_reader(&self) -> Option<Arc<dyn LexicalIndexReader>> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An order is read by its name, in any case, and by nothing else (Issue
    /// #2143).
    #[test]
    fn a_sort_order_is_read_by_its_name() {
        for order in [SortOrder::Asc, SortOrder::Desc] {
            assert_eq!(order.as_str().parse::<SortOrder>().unwrap(), order);
            let shouted = order.as_str().to_uppercase();
            assert_eq!(shouted.parse::<SortOrder>().unwrap(), order);
        }
        for name in ["", "down", "descending", " asc"] {
            let error = name.parse::<SortOrder>().unwrap_err();
            assert!(
                matches!(&error, LaurusError::InvalidArgument(m) if m.contains(name)),
                "{name}: {error}"
            );
        }
    }
}
