use std::collections::HashMap;

use super::spell_correction::{SpellCorrection, SpellCorrectionResult};
use crate::error::{LaurusError, Result};
use crate::lexical::query::Query;
use crate::lexical::search::features::highlight::HighlightConfig;
use crate::lexical::search::searcher::{DistanceCenter, LexicalSearchQuery, SortField};
pub use crate::lexical::search::searcher::{TotalHits, TrackTotalHits};
// Re-export VectorSearchQuery so engine.rs and query.rs can refer to it
// via `self::search::VectorSearchQuery` without reaching into vector internals.
use crate::vector::VectorScoreMode;
pub use crate::vector::search::searcher::VectorSearchQuery;
use crate::vector::store::request::FieldSelector;

// ── Query types (what to search for) ─────────────────────────────────────────

/// Unified search query specification.
///
/// Determines **what** to search for. Search parameters (limits, score
/// thresholds, fusion, etc.) are separate fields on [`SearchRequest`].
///
/// Five variants cover all search modes:
///
/// - [`Dsl`](Self::Dsl) — unified query DSL string, parsed at search time.
/// - [`DslWithVectors`](Self::DslWithVectors) — a unified query DSL string
///   plus vectors added to its vector part.
/// - [`Lexical`](Self::Lexical) — lexical (BM25) search only.
/// - [`Vector`](Self::Vector) — vector (nearest-neighbor) search only.
/// - [`Hybrid`](Self::Hybrid) — both lexical and vector search with fusion.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum SearchQuery {
    /// Unified query DSL string — parsed at search time by
    /// [`UnifiedQueryParser`](super::query::UnifiedQueryParser).
    ///
    /// Supports lexical, vector, and hybrid queries in a single string:
    ///
    /// - **Lexical**: `title:hello`, `"exact phrase"`, `AND`/`OR`/`NOT` in
    ///   capitals, `term~2`, `[a TO z]`, etc.
    /// - **Vector**: `field:"text"`, `field:text^0.8` (with boost).
    /// - **Hybrid**: mix both — `title:hello content:"cute kitten"^0.8`.
    Dsl(String),

    /// A unified query DSL string, parsed as [`Dsl`](Self::Dsl), plus a vector
    /// query added to its vector part (Issue #1366).
    ///
    /// The vectors join the DSL's vector clauses, combined by the request's
    /// [`VectorSearchOptions::score_mode`]. A DSL with no vector clauses
    /// becomes a hybrid search ([`HybridMode::Union`]); a DSL that is
    /// already hybrid keeps its mode. `Payloads` are embedded first. If
    /// there are no vectors (or none left after embedding), this is the
    /// same as [`Dsl`](Self::Dsl).
    DslWithVectors {
        /// The unified query DSL string.
        dsl: String,
        /// Vectors added to the DSL's vector part.
        vectors: VectorSearchQuery,
    },

    /// Pre-built lexical (BM25) search query.
    ///
    /// Every field it reads must be a lexical field of the schema, or
    /// `_id`: `Engine::search` rejects a field the schema does not have, or
    /// a vector field, with `InvalidArgument` (Issue #1635), as the unified
    /// DSL rejects an unknown field. So does the lexical part of a
    /// [`Hybrid`](Self::Hybrid) search.
    Lexical(LexicalSearchQuery),

    /// Pre-built vector (nearest-neighbor) search query.
    Vector(VectorSearchQuery),

    /// Hybrid search combining lexical and vector components.
    ///
    /// Results are merged using the [`fusion_algorithm`](SearchRequest::fusion_algorithm)
    /// specified on the [`SearchRequest`]. The [`mode`](HybridMode) controls
    /// whether results are unioned (OR) or intersected (AND).
    Hybrid {
        /// Lexical search component.
        lexical: LexicalSearchQuery,
        /// Vector search component.
        vector: VectorSearchQuery,
        /// Controls how lexical and vector results are combined.
        /// Defaults to [`HybridMode::Union`].
        mode: HybridMode,
    },
}

/// Controls how lexical and vector results are combined in hybrid search.
///
/// - [`Union`](Self::Union) — documents from **either** lexical or vector
///   results are included (OR semantics). This is the default.
/// - [`Intersection`](Self::Intersection) — only documents appearing in
///   **both** result sets are included (AND semantics). Triggered by
///   the `+` prefix on vector field clauses in the query DSL, e.g.
///   `title:hello +embedding:"cute kitten"`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum HybridMode {
    /// Documents from either source are included (default).
    #[default]
    Union,
    /// Only documents appearing in BOTH result sets are included.
    Intersection,
}

// ── Option types (how to search) ─────────────────────────────────────────────

/// What to highlight in each hit, and how (#1134).
///
/// Highlighting is a lexical-side concern: it uses the request's lexical
/// query (in hybrid mode too) and is ignored by vector-only requests. The
/// text comes from the hit's stored document, so only `stored: true` text
/// fields can be highlighted; other names are skipped. Each field is
/// tokenized with its own index-time analyzer.
#[derive(Debug, Clone, Default)]
pub struct HighlightOptions {
    /// Stored text fields to highlight. Empty means no highlighting.
    pub fields: Vec<String>,
    /// Tag, fragment sizing and `require_field_match` settings.
    pub config: HighlightConfig,
}

impl HighlightOptions {
    /// Highlight `fields` with [`HighlightConfig::default`].
    pub fn new(fields: Vec<String>) -> Self {
        Self {
            fields,
            config: HighlightConfig::default(),
        }
    }

    /// Replace the highlight configuration.
    pub fn with_config(mut self, config: HighlightConfig) -> Self {
        self.config = config;
        self
    }
}

/// Parameters controlling lexical search behavior.
///
/// These are separated from the query itself so that the same options can
/// be applied regardless of how the query was specified (DSL string or
/// pre-built query object).
#[derive(Debug, Clone)]
pub struct LexicalSearchOptions {
    /// Per-field boost factors for relevance scoring.
    ///
    /// Example: `{"title": 2.0, "body": 1.0}` gives title matches twice
    /// the weight of body matches.
    ///
    /// A boost multiplies the score, so each must be finite and at least
    /// `0` (`-0.0` is rejected, as in Lucene); [`Engine::search`](super::Engine::search)
    /// rejects any other value with `InvalidArgument` (Issue #1540). A
    /// boost of `0` keeps a match with a lexical score of `0`, except on a
    /// `CombinedFields` [`MultiFieldQuery`](crate::lexical::query::advanced_query::MultiFieldQuery),
    /// whose BM25F weights must be greater than `0`.
    pub field_boosts: HashMap<String, f32>,

    /// Minimum score threshold. Results below this score are discarded.
    /// Defaults to `0.0` (no threshold). Must be finite;
    /// [`Engine::search`](super::Engine::search) rejects `NaN` and the
    /// infinities with `InvalidArgument` (Issue #1540). A search rejects a
    /// negative boost, a query's own included (Issue #1550), so lexical
    /// scores are never negative and a negative threshold is the same as
    /// `0.0`.
    pub min_score: f32,

    /// Timeout for the search operation in milliseconds.
    /// `None` means no timeout.
    pub timeout_ms: Option<u64>,

    /// Enable parallel search across index segments for better performance
    /// on multi-core systems. Defaults to `false`.
    pub parallel: bool,

    /// Sort results by relevance score, by a field's value or by the
    /// distance of a field's points from a center (Issue #2143). Defaults to
    /// [`SortField::Score`].
    ///
    /// [`Engine::search`](super::Engine::search) rejects a sort with
    /// `InvalidArgument` in a search with a vector part, vector only or
    /// hybrid, whose results are ordered by score; and a sort by a field
    /// that is unknown or whose values cannot be sorted by (see
    /// [`SortField::Field`] and [`SortField::Distance`]).
    pub sort_by: SortField,

    /// Search-result highlighting. `None` (the default) leaves
    /// [`SearchResult::highlights`] empty.
    pub highlight: Option<HighlightOptions>,
}

impl Default for LexicalSearchOptions {
    fn default() -> Self {
        Self {
            field_boosts: HashMap::new(),
            min_score: 0.0,
            timeout_ms: None,
            parallel: false,
            sort_by: SortField::Score,
            highlight: None,
        }
    }
}

impl LexicalSearchOptions {
    /// Reject a [`min_score`](Self::min_score) that is not finite (Issue
    /// #1540): `NaN` would keep every hit and an infinity would drop them
    /// all.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] when `min_score` is `NaN` or
    /// infinite.
    pub(crate) fn validate_min_score(&self) -> Result<()> {
        if !self.min_score.is_finite() {
            return Err(LaurusError::invalid_argument(format!(
                "lexical min_score must be finite, got {}",
                self.min_score
            )));
        }
        Ok(())
    }
}

/// Parameters controlling vector search behavior.
///
/// These are separated from the query itself so that the same options can
/// be applied regardless of how the query was specified (payloads or
/// pre-embedded vectors).
#[derive(Debug, Clone)]
pub struct VectorSearchOptions {
    /// How to combine scores from multiple query vectors.
    /// Defaults to [`VectorScoreMode::WeightedSum`].
    pub score_mode: VectorScoreMode,

    /// Minimum score threshold. Results below this score are discarded.
    /// Defaults to `0.0` (no threshold). Compared against the raw
    /// per-field similarity BEFORE `QueryVector.weight` and the field's
    /// `base_weight` (Issue #1084) are applied — a similarity floor, not a
    /// final-score floor.
    ///
    /// Must be finite; [`Engine::search`](crate::Engine::search) rejects
    /// `NaN` and infinities with `InvalidArgument`, even when the request
    /// has no vector part (Issue #1552). Similarity is never negative, so a
    /// negative value is the same as `0`; see
    /// [`DistanceMetric::distance_to_similarity`](crate::vector::core::distance::DistanceMetric::distance_to_similarity)
    /// for the range of each metric.
    pub min_score: f32,

    /// Optional Stage 2 rerank factor (Issue #481).
    ///
    /// When `Some(factor)`, the underlying vector index searcher widens
    /// the int8 candidate fetch to `top_k * factor` and rescores the
    /// candidates against the original full-precision vectors via the
    /// f32 sidecar. Honored on HNSW, Flat and IVF fields whose schema
    /// enabled `rerank_storage`, including a field-less query when the
    /// segment holds only one field; other fields silently ignore the
    /// value. `None` keeps Stage 1 behavior (int8-only).
    pub rerank_factor: Option<usize>,

    /// Per-query override for the HNSW `ef_search` candidate-list size
    /// (Issue [#644](https://github.com/mosuka/laurus/issues/644)).
    ///
    /// When `None` (the default), the searcher uses the schema-level
    /// [`HnswOption::default_ef_search`](crate::vector::core::field::HnswOption::default_ef_search)
    /// or, when that is unset too, `ef_construction.max(50) * 2` (`400`
    /// with the default `ef_construction`). Ignored by non-HNSW index types.
    /// The effective `ef_search` is always lifted to at least `top_k`
    /// (and `top_k * rerank_factor` when both are set) so the candidate
    /// heap is never undersized for the requested `top_k`.
    pub ef_search: Option<usize>,

    /// Vector fields to search when a query vector names none (Issue #1342).
    ///
    /// A query vector's own fields take precedence: `QueryVector.fields`, the
    /// field a DSL vector clause names, or a payload's field. So this only
    /// routes [`VectorSearchQuery::Vectors`] entries whose `fields` is
    /// `None`. `None` (the default) searches every vector field whose
    /// dimension matches. An unknown [`FieldSelector::Exact`] name fails the
    /// search with `InvalidArgument`, and so does a picked field whose
    /// dimension differs from the query vector's, whatever the data (Issue
    /// #1575).
    pub fields: Option<Vec<FieldSelector>>,

    /// Overfetch factor (Issue #1342): each per-field index query fetches
    /// `ceil(limit * overfetch)` candidates before the score-mode merge and
    /// the final truncation to `limit`.
    ///
    /// A factor `<= 1.0` (or non-finite) disables overfetch. It multiplies
    /// only the per-field index `top_k`; a hybrid search's widening of the
    /// vector fetch count is applied separately. Defaults to `2.0`.
    pub overfetch: f32,
}

impl Default for VectorSearchOptions {
    fn default() -> Self {
        Self {
            score_mode: VectorScoreMode::WeightedSum,
            min_score: 0.0,
            rerank_factor: None,
            ef_search: None,
            fields: None,
            overfetch: crate::vector::search::searcher::DEFAULT_OVERFETCH,
        }
    }
}

impl VectorSearchOptions {
    /// Reject a [`min_score`](Self::min_score) that is not finite (Issue
    /// #1552), as [`LexicalSearchOptions::validate_min_score`] does for the
    /// lexical one: `+inf` would drop every hit, `-inf` keep them all, and
    /// `NaN` drop or keep them all depending on the search path.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] when `min_score` is `NaN` or
    /// infinite.
    pub(crate) fn validate_min_score(&self) -> Result<()> {
        crate::vector::store::request::check_vector_min_score(self.min_score)
    }
}

// ── Rescore ──────────────────────────────────────────────────────────────────

/// A second stage that rescores the top first-stage candidates of a search
/// (Issue #1345).
///
/// The first stage (lexical, vector or hybrid) ranks documents as usual;
/// the top [`window_size`](Self::window_size) of them are then reordered by
/// the [`rescorer`](Self::rescorer). Candidates beyond the window keep their
/// first-stage order after the rescored ones. Set it with
/// [`SearchRequestBuilder::rescore`].
///
/// # Example
///
/// ```
/// use laurus::{RescoreOptions, SearchRequestBuilder};
/// use laurus::vector::Vector;
///
/// let query_tokens = vec![Vector::new(vec![0.1; 128]), Vector::new(vec![0.2; 128])];
/// let request = SearchRequestBuilder::new()
///     .query_dsl("body:rust")
///     .rescore(RescoreOptions::late_interaction("body_colbert", query_tokens).window_size(200))
///     .limit(10)
///     .build();
/// assert!(request.rescore.is_some());
/// ```
#[derive(Debug, Clone)]
pub struct RescoreOptions {
    /// How many top first-stage candidates to rescore, `1..=10_000`.
    /// Defaults to [`Self::DEFAULT_WINDOW_SIZE`].
    pub window_size: usize,
    /// How the window is rescored.
    pub rescorer: Rescorer,
}

impl RescoreOptions {
    /// Default [`window_size`](Self::window_size).
    pub const DEFAULT_WINDOW_SIZE: usize = 100;

    /// Largest accepted [`window_size`](Self::window_size).
    pub const MAX_WINDOW_SIZE: usize = 10_000;

    /// Rescore with late interaction over the multi-vector field `field`,
    /// using pre-computed query token vectors.
    ///
    /// # Arguments
    ///
    /// * `field` - A [`MultiVector`](crate::vector::core::field::FieldOption::MultiVector)
    ///   field.
    /// * `query_vectors` - The query's token vectors, each of the field's
    ///   dimension.
    pub fn late_interaction(
        field: impl Into<String>,
        query_vectors: Vec<crate::vector::core::vector::Vector>,
    ) -> Self {
        Self {
            window_size: Self::DEFAULT_WINDOW_SIZE,
            rescorer: Rescorer::LateInteraction {
                field: field.into(),
                query: LateInteractionQuery::Vectors(query_vectors),
            },
        }
    }

    /// Rescore with late interaction over the multi-vector field `field`,
    /// embedding `text` into query token vectors with the field's
    /// token-level embedder (Issue #1349).
    ///
    /// # Arguments
    ///
    /// * `field` - A [`MultiVector`](crate::vector::core::field::FieldOption::MultiVector)
    ///   field served by a token-level embedder (for example a
    ///   `candle_colbert` one).
    /// * `text` - The query text.
    pub fn late_interaction_text(field: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            window_size: Self::DEFAULT_WINDOW_SIZE,
            rescorer: Rescorer::LateInteraction {
                field: field.into(),
                query: LateInteractionQuery::Text(text.into()),
            },
        }
    }

    /// Set how many top first-stage candidates to rescore.
    pub fn window_size(mut self, window_size: usize) -> Self {
        self.window_size = window_size;
        self
    }
}

/// How a [`RescoreOptions`] window is rescored.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Rescorer {
    /// ColBERT-style late interaction: each candidate is scored as
    /// `Σ_i max_j sim(q_i, d_j)` over the query's token vectors `q_i` and
    /// the candidate's token vectors `d_j` in a multi-vector field. `sim` is
    /// the dot product (cosine for a `Cosine` field, whose vectors are
    /// L2-normalized).
    LateInteraction {
        /// The multi-vector field holding the candidates' token vectors.
        field: String,
        /// The query side.
        query: LateInteractionQuery,
    },
}

/// The query side of [`Rescorer::LateInteraction`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum LateInteractionQuery {
    /// Pre-computed query token vectors (`1..=1_024` of them).
    Vectors(Vec<crate::vector::core::vector::Vector>),
    /// Query text, embedded into token vectors by the field's token-level
    /// embedder with the query role. The result is cached when
    /// [`EngineBuilder::embedding_cache_capacity`](crate::engine::EngineBuilder::embedding_cache_capacity)
    /// is set.
    Text(String),
}

// ── GroupBy ──────────────────────────────────────────────────────────────────

/// Group the ranked hits by a field's value, like Elasticsearch's
/// `collapse` or Qdrant's `group_by` (Issue #1297).
///
/// Grouping runs on the final ranking, after fusion and rescore and before
/// pagination, so it applies to lexical, vector and hybrid searches alike.
/// Each returned [`SearchResult`] is the best hit of one group, its
/// [`group_key`](SearchResult::group_key) is the shared value, and its
/// [`inner_hits`](SearchResult::inner_hits) hold the group's next best hits,
/// up to [`group_size`](Self::group_size) hits per group in total.
/// [`SearchRequest::limit`] and [`SearchRequest::offset`] then count groups,
/// not hits.
///
/// The typical key is `_id`: chunks added with
/// [`Engine::add_document`](super::Engine::add_document) share their
/// document's `_id`, so grouping by it returns each document once. Any other
/// single-valued `Text`, `Integer`, `Float`, `Boolean` or `DateTime` field
/// that is `stored` and keeps `doc_values` works too. A hit whose document
/// has no value for the field forms a group of its own.
///
/// The engine widens the first-stage candidate pool, doubling it up to
/// [`MAX_CANDIDATES`](Self::MAX_CANDIDATES), until the pool holds
/// `offset + limit` groups or the first stage runs out of hits. A group's
/// further hits come from that pool, so `inner_hits` can hold fewer than
/// `group_size - 1` hits even when the group has more matching documents.
///
/// # Example
///
/// ```
/// use laurus::{GroupBy, SearchRequestBuilder};
///
/// let request = SearchRequestBuilder::new()
///     .query_dsl("body:rust")
///     .group_by(GroupBy::new("_id").group_size(3))
///     .limit(10)
///     .build();
/// assert_eq!(request.group_by.as_ref().map(|g| g.group_size), Some(3));
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupBy {
    /// The field whose value groups the hits: `_id`, or a single-valued
    /// `Text`, `Integer`, `Float`, `Boolean` or `DateTime` field that is
    /// `stored` and keeps `doc_values`.
    pub field: String,
    /// How many hits to keep per group, `1..=100`: the group's best hit
    /// plus up to `group_size - 1` [`inner_hits`](SearchResult::inner_hits).
    /// Defaults to `1`.
    pub group_size: usize,
}

impl GroupBy {
    /// Largest accepted [`group_size`](Self::group_size).
    pub const MAX_GROUP_SIZE: usize = 100;

    /// Largest first-stage candidate pool a grouped search ranks, and the
    /// largest `offset + limit` it accepts. The same bound as
    /// [`RescoreOptions::MAX_WINDOW_SIZE`].
    pub const MAX_CANDIDATES: usize = 10_000;

    /// Group by `field`, keeping one hit per group.
    ///
    /// # Arguments
    ///
    /// * `field` - The grouping field (see [`field`](Self::field)).
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            group_size: 1,
        }
    }

    /// Set how many hits to keep per group (see
    /// [`group_size`](Self::group_size)).
    pub fn group_size(mut self, group_size: usize) -> Self {
        self.group_size = group_size;
        self
    }
}

// ── DistanceFrom ─────────────────────────────────────────────────────────────

/// What the distance of each hit is measured from (Issue #2143), set on
/// [`SearchRequest::distance`].
#[derive(Debug, Clone, PartialEq)]
pub struct DistanceFrom {
    /// The field whose points are measured: a stored `Geo` or `Geo3d` field.
    pub field: String,
    /// The point the distances are from, of the field's kind: a latitude and
    /// a longitude in range, or finite ECEF coordinates.
    pub center: DistanceCenter,
}

impl DistanceFrom {
    /// The distance of `field`'s points from `center`.
    ///
    /// # Arguments
    ///
    /// * `field` - A stored `Geo` or `Geo3d` field.
    /// * `center` - The point the distances are from, of the field's kind.
    pub fn new(field: impl Into<String>, center: impl Into<DistanceCenter>) -> Self {
        DistanceFrom {
            field: field.into(),
            center: center.into(),
        }
    }

    /// The distance of `document`, or `None` when it has no point of the
    /// field.
    pub(crate) fn of(&self, document: &crate::data::Document) -> Option<f64> {
        let value = document.get_field(&self.field)?;
        self.center.distance_to(value)
    }
}

// ── SearchRequest ────────────────────────────────────────────────────────────

/// Unified search request combining query specification with pagination,
/// options, and fusion settings.
///
/// The query specifies **what** to search for ([`SearchQuery`]), while
/// [`lexical_options`](Self::lexical_options) and
/// [`vector_options`](Self::vector_options) control **how** to search.
///
/// Use [`SearchRequestBuilder`] for a fluent construction API.
pub struct SearchRequest {
    /// The search query specification.
    pub query: SearchQuery,

    /// Maximum number of results to return. Defaults to `10`.
    pub limit: usize,

    /// Number of results to skip before returning (for pagination).
    /// Defaults to `0`.
    pub offset: usize,

    /// Fusion algorithm for combining lexical and vector scores.
    ///
    /// Only used when both lexical and vector search components are
    /// present (i.e., [`SearchQuery::Hybrid`], a [`SearchQuery::Dsl`]
    /// that contains both clause types, or a [`SearchQuery::DslWithVectors`]
    /// whose DSL has lexical clauses). Defaults to
    /// [`FusionAlgorithm::RRF { k: 60.0 }`](FusionAlgorithm::RRF) when
    /// `None`.
    pub fusion_algorithm: Option<FusionAlgorithm>,

    /// Optional filter query (lexical) to restrict the search space.
    ///
    /// When set, the filter is evaluated first and **both** lexical and
    /// vector searches are restricted to documents matching this filter.
    ///
    /// Like a [`SearchQuery::Lexical`] query, it may read only the schema's
    /// lexical fields and `_id`; any other field fails the search with
    /// `InvalidArgument` (Issue #1635).
    pub filter_query: Option<Box<dyn Query>>,

    /// Parameters controlling lexical search behavior.
    pub lexical_options: LexicalSearchOptions,

    /// Parameters controlling vector search behavior.
    pub vector_options: VectorSearchOptions,

    /// Optional second stage that reorders the top first-stage candidates
    /// (see [`RescoreOptions`]). Cannot be combined with a lexical
    /// [`sort_by`](LexicalSearchOptions::sort_by).
    pub rescore: Option<RescoreOptions>,

    /// Optional grouping of the ranked hits by a field's value (see
    /// [`GroupBy`]). When set, [`limit`](Self::limit) and
    /// [`offset`](Self::offset) count groups.
    pub group_by: Option<GroupBy>,

    /// The distance to return with each hit, in
    /// [`SearchResult::distance`] (Issue #2143), for any kind of search.
    /// `None`, the default, returns that of the
    /// [`sort_by`](LexicalSearchOptions::sort_by) when it sorts by distance,
    /// and no distance otherwise.
    pub distance: Option<DistanceFrom>,

    /// How many matches to count for [`SearchResponse::total_hits`]
    /// (Issue #1472). Defaults to [`TrackTotalHits::Disabled`], which
    /// counts nothing and reports no total. [`TrackTotalHits::UpTo`]`(0)`
    /// fails the search with `InvalidArgument`.
    pub track_total_hits: TrackTotalHits,

    /// Corrects the spelling of the query when the search finds few
    /// documents (see [`SpellCorrection`], Issue #1960). The query must be a
    /// query string. `None`, the default, corrects nothing, and the
    /// response has no [`SearchResponse::spell_correction`].
    ///
    /// To decide, the search counts its matches exactly up to the larger of
    /// the correction's thresholds and [`Self::track_total_hits`]; the
    /// response's total is then cut back to what `track_total_hits` asks:
    /// none for [`TrackTotalHits::Disabled`], and
    /// [`TotalHits::at_least`]`(k)` from `k` on for
    /// [`TrackTotalHits::UpTo`]`(k)`.
    pub spell_correction: Option<SpellCorrection>,

    /// Whether a search that reaches its time limit returns the hits it
    /// collected, marked [`partial`](SearchResponse::partial), rather than
    /// failing with `DeadlineExceeded` (Issue #1980). Defaults to `false`.
    /// A cancellation fails the search either way. See
    /// [`SearchResponse::partial`] for what each stage returns.
    pub allow_partial_results: bool,
}

/// Algorithm used to combine lexical and vector scores in hybrid search.
///
/// The default fusion algorithm (when none is specified in a
/// [`SearchRequest`]) is [`RRF`](Self::RRF) with `k = 60.0`.
///
/// [`Engine::search`](super::Engine::search) rejects parameters outside the
/// ranges below with `InvalidArgument`, even when the request has no
/// hybrid part to fuse (Issue #1540).
#[derive(Debug, Clone, Copy)]
pub enum FusionAlgorithm {
    /// Reciprocal Rank Fusion (RRF).
    ///
    /// Combines results based on rank position rather than raw scores,
    /// making it effective when score magnitudes are not comparable
    /// (e.g. BM25 vs cosine similarity). The score for each document is
    /// `sum(1 / (k + rank))` across the result lists, with `rank` starting
    /// at 1.
    RRF {
        /// Smoothing constant `k`, finite and at least `0`. Higher values
        /// reduce the influence of top-ranked documents. Typical default is
        /// `60.0`.
        k: f64,
    },

    /// Weighted Sum with automatic min-max score normalization.
    ///
    /// Before weighting, the engine independently normalizes lexical and
    /// vector scores to the `[0.0, 1.0]` range using min-max normalization
    /// over their respective result sets; a set whose scores are all equal
    /// normalizes to `1.0`. The weighted scores are added as they are, not
    /// divided by the sum of the weights.
    WeightedSum {
        /// Weight for the normalized lexical score, in `0.0..=1.0`.
        lexical_weight: f32,
        /// Weight for the normalized vector score, in `0.0..=1.0`. At least
        /// one of the two weights must be greater than `0`.
        vector_weight: f32,
    },
}

impl FusionAlgorithm {
    /// The RRF `k` of the default fusion, used when a request names none,
    /// and by the server for an RRF whose `k` a gRPC, HTTP or MCP request
    /// leaves unset (Issue #1551).
    pub const DEFAULT_RRF_K: f64 = 60.0;

    /// Reject parameters the fusion cannot use (Issue #1540). An RRF `k` of
    /// at least `0` keeps every term `1 / (k + rank)` in `(0, 1]`, while a
    /// negative one makes a term infinite (`k = -rank`) or negative
    /// (`k < -rank`). A `WeightedSum` with both weights `0` scores every hit
    /// `0`.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] for an RRF `k` that is not a
    /// finite number of at least `0`, a `WeightedSum` weight outside
    /// `0.0..=1.0`, or two `WeightedSum` weights of `0`.
    pub(crate) fn validate(&self) -> Result<()> {
        let invalid = |reason: String| LaurusError::invalid_argument(format!("fusion: {reason}"));
        match *self {
            FusionAlgorithm::RRF { k } => {
                if !(k.is_finite() && k >= 0.0) {
                    return Err(invalid(format!(
                        "rrf: k must be finite and at least 0, got {k}"
                    )));
                }
            }
            FusionAlgorithm::WeightedSum {
                lexical_weight,
                vector_weight,
            } => {
                for (name, weight) in [
                    ("lexical_weight", lexical_weight),
                    ("vector_weight", vector_weight),
                ] {
                    if !(0.0..=1.0).contains(&weight) {
                        return Err(invalid(format!(
                            "weighted_sum: {name} must be between 0 and 1, got {weight}"
                        )));
                    }
                }
                if lexical_weight == 0.0 && vector_weight == 0.0 {
                    return Err(invalid(
                        "weighted_sum: lexical_weight or vector_weight must be greater than 0"
                            .to_string(),
                    ));
                }
            }
        }
        Ok(())
    }
}

impl Clone for SearchRequest {
    /// A copy, its filter query copied with
    /// [`clone_box`](crate::lexical::query::Query::clone_box), as a spell
    /// correction searches its collations with the request's other settings
    /// (Issue #1960).
    fn clone(&self) -> Self {
        Self {
            query: self.query.clone(),
            limit: self.limit,
            offset: self.offset,
            fusion_algorithm: self.fusion_algorithm,
            filter_query: self.filter_query.as_ref().map(|query| query.clone_box()),
            lexical_options: self.lexical_options.clone(),
            vector_options: self.vector_options.clone(),
            rescore: self.rescore.clone(),
            group_by: self.group_by.clone(),
            distance: self.distance.clone(),
            track_total_hits: self.track_total_hits,
            spell_correction: self.spell_correction.clone(),
            allow_partial_results: self.allow_partial_results,
        }
    }
}

impl Default for SearchRequest {
    fn default() -> Self {
        Self {
            query: SearchQuery::Dsl(String::new()),
            limit: 10,
            offset: 0,
            fusion_algorithm: None,
            filter_query: None,
            lexical_options: LexicalSearchOptions::default(),
            vector_options: VectorSearchOptions::default(),
            rescore: None,
            group_by: None,
            distance: None,
            track_total_hits: TrackTotalHits::Disabled,
            spell_correction: None,
            allow_partial_results: false,
        }
    }
}

// ── SearchRequestBuilder ─────────────────────────────────────────────────────

/// Fluent builder for constructing a [`SearchRequest`].
///
/// Supports three construction patterns:
///
/// 1. **DSL string** (via [`query_dsl`](Self::query_dsl)): Pass a unified
///    query DSL string. The engine parses it at search time.
/// 2. **Single mode** (via [`lexical_query`](Self::lexical_query) or
///    [`vector_query`](Self::vector_query)): Set one search mode.
/// 3. **Hybrid** (via both [`lexical_query`](Self::lexical_query) and
///    [`vector_query`](Self::vector_query)): Set both for hybrid search.
///
/// If [`query_dsl`](Self::query_dsl) is called, the builder produces a
/// [`SearchQuery::Dsl`] variant, or [`SearchQuery::DslWithVectors`] when
/// [`vector_query`](Self::vector_query) is also set. Otherwise, it
/// determines the variant from which query methods were called.
pub struct SearchRequestBuilder {
    dsl: Option<String>,
    lexical_query: Option<LexicalSearchQuery>,
    vector_query: Option<VectorSearchQuery>,
    limit: usize,
    offset: usize,
    fusion_algorithm: Option<FusionAlgorithm>,
    filter_query: Option<Box<dyn Query>>,
    lexical_options: LexicalSearchOptions,
    vector_options: VectorSearchOptions,
    rescore: Option<RescoreOptions>,
    group_by: Option<GroupBy>,
    distance: Option<DistanceFrom>,
    track_total_hits: TrackTotalHits,
    spell_correction: Option<SpellCorrection>,
    allow_partial_results: bool,
}

impl Default for SearchRequestBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SearchRequestBuilder {
    /// Create a new builder with default settings.
    pub fn new() -> Self {
        Self {
            dsl: None,
            lexical_query: None,
            vector_query: None,
            limit: 10,
            offset: 0,
            fusion_algorithm: None,
            filter_query: None,
            lexical_options: LexicalSearchOptions::default(),
            vector_options: VectorSearchOptions::default(),
            rescore: None,
            group_by: None,
            distance: None,
            track_total_hits: TrackTotalHits::Disabled,
            spell_correction: None,
            allow_partial_results: false,
        }
    }

    // ── Query setters ────────────────────────────────────────────────────

    /// Set a unified query DSL string.
    ///
    /// When set, the built request uses [`SearchQuery::Dsl`]. A query set
    /// with [`vector_query`](Self::vector_query) is added to the DSL's
    /// vector part ([`SearchQuery::DslWithVectors`], Issue #1366); a query
    /// set with [`lexical_query`](Self::lexical_query) is ignored.
    pub fn query_dsl(mut self, dsl: impl Into<String>) -> Self {
        self.dsl = Some(dsl.into());
        self
    }

    /// Set the lexical search query.
    ///
    /// If [`vector_query`](Self::vector_query) is also set, the result is
    /// [`SearchQuery::Hybrid`]. Otherwise [`SearchQuery::Lexical`].
    pub fn lexical_query(mut self, query: LexicalSearchQuery) -> Self {
        self.lexical_query = Some(query);
        self
    }

    /// Set the vector search query.
    ///
    /// If [`lexical_query`](Self::lexical_query) is also set, the result is
    /// [`SearchQuery::Hybrid`]. Otherwise [`SearchQuery::Vector`].
    pub fn vector_query(mut self, query: VectorSearchQuery) -> Self {
        self.vector_query = Some(query);
        self
    }

    // ── Pagination & fusion ──────────────────────────────────────────────

    /// Set the maximum number of results to return.
    pub fn limit(mut self, limit: usize) -> Self {
        self.limit = limit;
        self
    }

    /// Set the number of results to skip (for pagination).
    pub fn offset(mut self, offset: usize) -> Self {
        self.offset = offset;
        self
    }

    /// Set the fusion algorithm for hybrid search.
    ///
    /// The parameters are kept as given: [`Engine::search`](super::Engine::search)
    /// rejects an out-of-range RRF `k` or `WeightedSum` weight with
    /// `InvalidArgument` (see [`FusionAlgorithm`]). Weights used to be
    /// clamped to `0.0..=1.0` here (Issue #1540).
    pub fn fusion_algorithm(mut self, fusion: FusionAlgorithm) -> Self {
        self.fusion_algorithm = Some(fusion);
        self
    }

    /// Set a filter query to restrict the search space.
    ///
    /// The filter applies to **both** lexical and vector searches.
    pub fn filter_query(mut self, query: Box<dyn Query>) -> Self {
        self.filter_query = Some(query);
        self
    }

    // ── Lexical options ──────────────────────────────────────────────────

    /// Add a field-level boost for lexical search. The boost must be finite
    /// and at least `0` (see [`LexicalSearchOptions::field_boosts`]).
    pub fn add_field_boost(mut self, field: impl Into<String>, boost: f32) -> Self {
        self.lexical_options
            .field_boosts
            .insert(field.into(), boost);
        self
    }

    /// Set the minimum score threshold for lexical search. The threshold
    /// must be finite (see [`LexicalSearchOptions::min_score`]).
    pub fn lexical_min_score(mut self, min_score: f32) -> Self {
        self.lexical_options.min_score = min_score;
        self
    }

    /// Set the timeout for lexical search in milliseconds.
    pub fn lexical_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.lexical_options.timeout_ms = Some(timeout_ms);
        self
    }

    /// Enable or disable parallel lexical search.
    pub fn lexical_parallel(mut self, parallel: bool) -> Self {
        self.lexical_options.parallel = parallel;
        self
    }

    /// Set the sort order for lexical search results (see
    /// [`LexicalSearchOptions::sort_by`]).
    pub fn sort_by(mut self, sort_by: SortField) -> Self {
        self.lexical_options.sort_by = sort_by;
        self
    }

    /// Return with each hit the distance of `field`'s points from `center`
    /// (see [`SearchRequest::distance`]).
    ///
    /// # Arguments
    ///
    /// * `field` - A stored `Geo` or `Geo3d` field.
    /// * `center` - The point the distances are from: a
    ///   [`GeoPoint`](crate::data::GeoPoint) for a `Geo` field, a
    ///   [`GeoEcefPoint`](crate::data::GeoEcefPoint) for a `Geo3d` one.
    pub fn distance(mut self, field: impl Into<String>, center: impl Into<DistanceCenter>) -> Self {
        self.distance = Some(DistanceFrom::new(field, center));
        self
    }

    // ── Highlighting ─────────────────────────────────────────────────────

    /// Request highlights for `fields` (stored text fields) in each hit.
    ///
    /// Uses [`HighlightConfig::default`] unless
    /// [`highlight_config`](Self::highlight_config) is also called; the two
    /// compose in either order. Replaces the field list of an earlier call.
    pub fn highlight(mut self, fields: Vec<String>) -> Self {
        self.lexical_options
            .highlight
            .get_or_insert_with(HighlightOptions::default)
            .fields = fields;
        self
    }

    /// Set the tag, fragment sizing and `require_field_match` used for
    /// highlighting. Has no effect until [`highlight`](Self::highlight)
    /// names at least one field.
    pub fn highlight_config(mut self, config: HighlightConfig) -> Self {
        self.lexical_options
            .highlight
            .get_or_insert_with(HighlightOptions::default)
            .config = config;
        self
    }

    // ── Vector options ───────────────────────────────────────────────────

    /// Set the score combination mode for vector search.
    pub fn vector_score_mode(mut self, score_mode: VectorScoreMode) -> Self {
        self.vector_options.score_mode = score_mode;
        self
    }

    /// Set the minimum score threshold for vector search. It must be finite
    /// (see [`VectorSearchOptions::min_score`]).
    pub fn vector_min_score(mut self, min_score: f32) -> Self {
        self.vector_options.min_score = min_score;
        self
    }

    /// Set the Stage 2 rerank factor (Issue #481) for vector search.
    ///
    /// Honored by HNSW, Flat and IVF fields whose schema enabled
    /// `rerank_storage`; other fields silently ignore the value. See
    /// [`VectorSearchOptions::rerank_factor`] for details.
    pub fn vector_rerank_factor(mut self, factor: usize) -> Self {
        self.vector_options.rerank_factor = Some(factor);
        self
    }

    /// Override the HNSW `ef_search` candidate-list size for this
    /// search (Issue [#644](https://github.com/mosuka/laurus/issues/644)).
    ///
    /// When unset, the searcher uses the schema-level
    /// [`HnswOption::default_ef_search`](crate::vector::core::field::HnswOption::default_ef_search)
    /// or, when that is unset too, `ef_construction.max(50) * 2` (`400`
    /// with the default `ef_construction`). Per-query overrides always
    /// take precedence. Ignored by non-HNSW index types.
    pub fn vector_ef_search(mut self, ef: usize) -> Self {
        self.vector_options.ef_search = Some(ef);
        self
    }

    /// Restrict query vectors that name no field to `fields`
    /// (see [`VectorSearchOptions::fields`]).
    pub fn vector_fields(mut self, fields: Vec<FieldSelector>) -> Self {
        self.vector_options.fields = Some(fields);
        self
    }

    /// Set the overfetch factor (see [`VectorSearchOptions::overfetch`]).
    pub fn vector_overfetch(mut self, overfetch: f32) -> Self {
        self.vector_options.overfetch = overfetch;
        self
    }

    // ── Rescore ──────────────────────────────────────────────────────────

    /// Rescore the top first-stage candidates (see [`RescoreOptions`]).
    pub fn rescore(mut self, rescore: RescoreOptions) -> Self {
        self.rescore = Some(rescore);
        self
    }

    // ── Grouping ─────────────────────────────────────────────────────────

    /// Group the ranked hits by a field's value (see [`GroupBy`]).
    pub fn group_by(mut self, group_by: GroupBy) -> Self {
        self.group_by = Some(group_by);
        self
    }

    // ── Total hits ───────────────────────────────────────────────────────

    /// Set how many matches to count for [`SearchResponse::total_hits`]
    /// (see [`SearchRequest::track_total_hits`], Issue #1472).
    pub fn track_total_hits(mut self, track_total_hits: TrackTotalHits) -> Self {
        self.track_total_hits = track_total_hits;
        self
    }

    // ── Spell correction ─────────────────────────────────────────────────

    /// Correct the spelling of the query when the search finds few
    /// documents (see [`SearchRequest::spell_correction`], Issue #1960).
    pub fn spell_correction(mut self, spell_correction: SpellCorrection) -> Self {
        self.spell_correction = Some(spell_correction);
        self
    }

    // ── Partial results ──────────────────────────────────────────────────

    /// Set whether a search that reaches its time limit returns the hits
    /// it collected, marked partial (see
    /// [`SearchRequest::allow_partial_results`], Issue #1980).
    pub fn allow_partial_results(mut self, allow_partial_results: bool) -> Self {
        self.allow_partial_results = allow_partial_results;
        self
    }

    // ── Build ────────────────────────────────────────────────────────────

    /// Consume the builder and return the constructed [`SearchRequest`].
    pub fn build(self) -> SearchRequest {
        let query = if let Some(dsl) = self.dsl {
            match self.vector_query {
                Some(vectors) => SearchQuery::DslWithVectors { dsl, vectors },
                None => SearchQuery::Dsl(dsl),
            }
        } else {
            match (self.lexical_query, self.vector_query) {
                (Some(lexical), Some(vector)) => SearchQuery::Hybrid {
                    lexical,
                    vector,
                    mode: HybridMode::default(),
                },
                (Some(lexical), None) => SearchQuery::Lexical(lexical),
                (None, Some(vector)) => SearchQuery::Vector(vector),
                (None, None) => SearchQuery::Dsl(String::new()),
            }
        };

        SearchRequest {
            query,
            limit: self.limit,
            offset: self.offset,
            fusion_algorithm: self.fusion_algorithm,
            filter_query: self.filter_query,
            lexical_options: self.lexical_options,
            vector_options: self.vector_options,
            rescore: self.rescore,
            group_by: self.group_by,
            distance: self.distance,
            track_total_hits: self.track_total_hits,
            spell_correction: self.spell_correction,
            allow_partial_results: self.allow_partial_results,
        }
    }
}

// ── SearchResponse ───────────────────────────────────────────────────────────

/// The response of an [`Engine`](super::Engine) search (Issue #1472).
#[derive(Debug, Clone, Default)]
pub struct SearchResponse {
    /// The page of results, best first. With
    /// [`group_by`](SearchRequest::group_by), each is the best hit of a
    /// group, with the group's other hits as its inner hits.
    pub results: Vec<SearchResult>,
    /// The total number of matches, when the request asked for one with
    /// [`track_total_hits`](SearchRequest::track_total_hits); `None`
    /// otherwise. What it counts depends on the search:
    ///
    /// - Lexical: the documents that match the query and the filter at or
    ///   above the lexical `min_score`, exact below the threshold and
    ///   [`TotalHits::at_least`] the threshold from it on.
    /// - Vector: an approximate search has no set of matches, so the total
    ///   is at least the number of hits it ranked.
    /// - Hybrid, [`HybridMode::Union`]: at least the larger of the lexical
    ///   total's value and the number of fused candidates.
    /// - Hybrid, [`HybridMode::Intersection`]: at least the number of
    ///   fused candidates; the lexical count is only an upper bound there.
    /// - With [`group_by`](SearchRequest::group_by): the documents of the
    ///   search the groups are formed from, not the groups.
    /// - A filter that matches nothing: exactly 0.
    /// - A [`partial`](Self::partial) response whose hits were cut: at
    ///   least what was counted, and at least 0 when no hit was
    ///   collected.
    pub total_hits: Option<TotalHits>,
    /// What the spell correction found, when the request asked for one
    /// ([`SearchRequest::spell_correction`], Issue #1960); `None` otherwise.
    pub spell_correction: Option<SpellCorrectionResult>,
    /// Whether the search reached its time limit and returned only part of
    /// its answer, as a request that
    /// [allows partial results](SearchRequest::allow_partial_results) asks
    /// (Issue #1980). Each stage returns a correct answer over the
    /// part it searched, or nothing:
    ///
    /// - The lexical scan and the vector search: the hits collected from
    ///   what they reached.
    /// - A filter, a term expansion or rewrite, a parallel Boolean query,
    ///   and several query vectors, or one over several fields, whose
    ///   scores are summed: no hits from that side, as part of their work
    ///   would give wrong hits or scores.
    /// - A hybrid search: what each side returned, fused.
    /// - A grouped search: the groups of the last round that finished, or
    ///   those of the first round's hits.
    /// - A rescore: the first stage's order and scores, not rescored.
    /// - The page's documents are read past the limit; highlighting stops
    ///   at the limit, the hits after it having none.
    /// - A [spell correction](SearchRequest::spell_correction): the search's
    ///   hits, uncorrected when the search or its suggestions were cut,
    ///   with the collations found before the cut: the one whose try was
    ///   cut among them only if it found a document (Issue #1991).
    pub partial: bool,
    /// Why the response is [`partial`](Self::partial): the limit reached and
    /// the stage cut, such as `"the request ran past the lexical timeout_ms
    /// of 50 ms while scanning postings"`. `None` for a complete response.
    pub partial_reason: Option<String>,
}

// ── SearchResult ─────────────────────────────────────────────────────────────

/// A single result from an [`Engine`](super::Engine) search.
#[derive(Debug, Clone)]
pub struct SearchResult {
    /// External document ID (the `_id` field value).
    pub id: String,
    /// Relevance score. The meaning depends on the search mode:
    /// - Lexical only: BM25 score.
    /// - Vector only: similarity score (e.g. cosine similarity), as
    ///   [`DistanceMetric::distance_to_similarity`](crate::vector::core::distance::DistanceMetric::distance_to_similarity)
    ///   scores the distance of the field's metric.
    /// - Hybrid: fused score produced by the [`FusionAlgorithm`].
    /// - Rescored by [`Rescorer::LateInteraction`]: the late-interaction
    ///   score. A candidate the rescorer did not score (beyond the window,
    ///   or with no token vectors) keeps its first-stage score.
    pub score: f32,
    /// The distance, in meters, of the closest of the document's points from
    /// the center that the request measures from: that of
    /// [`distance`](SearchRequest::distance), or else of a
    /// [`sort_by`](LexicalSearchOptions::sort_by) by distance (Issue #2143).
    /// `None` when the request has neither, and for a document without a
    /// point.
    pub distance: Option<f64>,
    /// The stored fields of the document, or `None` if the document store
    /// has no document for the hit. A document deleted or merged away
    /// between scoring and retrieval is still read (Issue #1798), so `None`
    /// means a bug, and the search logs a warning naming the hit's doc id
    /// (Issue #1821).
    pub document: Option<crate::data::Document>,
    /// Highlighted fragments per requested field, best fragment first, with
    /// the configured tags applied (e.g. `<mark>Rust</mark>`). Empty when
    /// highlighting was not requested, when the field is not a stored text
    /// field, or when nothing in it matched (unless
    /// `return_entire_field_if_no_highlight` is set).
    pub highlights: HashMap<String, Vec<String>>,
    /// The value this result's group shares, when the request set
    /// [`group_by`](SearchRequest::group_by). `None` for an ungrouped search,
    /// and for a hit whose document has no value for the grouping field
    /// (such a hit forms a group of its own).
    pub group_key: Option<crate::data::DataValue>,
    /// The group's next best hits after this one, in rank order, when the
    /// request set [`group_by`](SearchRequest::group_by): at most
    /// [`GroupBy::group_size`] `- 1` of them. Empty for an ungrouped search.
    /// Each inner hit carries the same `group_key` and has no inner hits of
    /// its own.
    pub inner_hits: Vec<SearchResult>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_lexical_options_have_no_highlight() {
        assert!(LexicalSearchOptions::default().highlight.is_none());
        assert!(
            SearchRequestBuilder::new()
                .build()
                .lexical_options
                .highlight
                .is_none()
        );
    }

    #[test]
    fn builder_highlight_sets_fields_with_default_config() {
        let request = SearchRequestBuilder::new()
            .highlight(vec!["body".to_string()])
            .build();
        let options = request.lexical_options.highlight.expect("highlight set");
        assert_eq!(options.fields, ["body"]);
        assert_eq!(options.config.tag, "mark");
        assert!(options.config.require_field_match);
    }

    #[test]
    fn builder_highlight_config_alone_keeps_fields_empty() {
        let request = SearchRequestBuilder::new()
            .highlight_config(HighlightConfig::default().tag("em".to_string()))
            .build();
        let options = request.lexical_options.highlight.expect("highlight set");
        assert!(options.fields.is_empty());
        assert_eq!(options.config.tag, "em");
    }

    #[test]
    fn builder_highlight_and_config_compose_in_either_order() {
        let config = || {
            HighlightConfig::default()
                .tag("em".to_string())
                .css_class("hl".to_string())
        };
        let fields_first = SearchRequestBuilder::new()
            .highlight(vec!["body".to_string()])
            .highlight_config(config())
            .build();
        let config_first = SearchRequestBuilder::new()
            .highlight_config(config())
            .highlight(vec!["body".to_string()])
            .build();

        for request in [fields_first, config_first] {
            let options = request.lexical_options.highlight.expect("highlight set");
            assert_eq!(options.fields, ["body"]);
            assert_eq!(options.config.tag, "em");
            assert_eq!(options.config.css_class.as_deref(), Some("hl"));
        }
    }

    /// Issue #1540: the builder keeps the weights as given, so that
    /// `Engine::search` can reject an out-of-range one instead of the
    /// builder clamping it into range first.
    #[test]
    fn builder_fusion_algorithm_keeps_weights_as_given() {
        let request = SearchRequestBuilder::new()
            .fusion_algorithm(FusionAlgorithm::WeightedSum {
                lexical_weight: 2.0,
                vector_weight: -1.0,
            })
            .build();
        match request.fusion_algorithm {
            Some(FusionAlgorithm::WeightedSum {
                lexical_weight,
                vector_weight,
            }) => assert_eq!((lexical_weight, vector_weight), (2.0, -1.0)),
            other => panic!("unexpected fusion {other:?}"),
        }
    }

    /// Issue #1366: a vector query set together with a DSL string is kept
    /// (`DslWithVectors`) instead of being dropped.
    #[test]
    fn build_keeps_a_vector_query_set_with_a_dsl() {
        let dsl_only = SearchRequestBuilder::new().query_dsl("title:rust").build();
        assert!(matches!(dsl_only.query, SearchQuery::Dsl(ref d) if d == "title:rust"));

        let with_vectors = SearchRequestBuilder::new()
            .query_dsl("title:rust")
            .vector_query(VectorSearchQuery::Vectors(Vec::new()))
            .build();
        assert!(matches!(
            with_vectors.query,
            SearchQuery::DslWithVectors { ref dsl, vectors: VectorSearchQuery::Vectors(_) }
                if dsl == "title:rust"
        ));
    }
}
