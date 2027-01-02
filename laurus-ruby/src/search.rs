//! Ruby wrappers for search request/result and fusion algorithm types.

use std::collections::HashMap;

use crate::convert::{data_value_to_rb, document_to_hash, rb_token_vectors};
use crate::query::{
    extract_lexical_query, is_vector_query, rb_to_lexical_search_query, rb_to_vector_search_query,
};
use crate::sort::{rb_to_distance, rb_to_sort_by};
use crate::spell_correction::{RbSpellCorrectionResult, rb_to_spell_correction};
use laurus::vector::Vector;
use laurus::{
    DataValue, DistanceFrom, Document, FusionAlgorithm, GroupBy, HighlightConfig, HighlightOptions,
    LexicalSearchQuery, RescoreOptions, SearchRequestBuilder, SearchResult, SortField,
    SpellCorrection, SpellCorrectionResult, TotalHits, TotalHitsRelation, TrackTotalHits,
    VectorSearchQuery,
};
use magnus::prelude::*;
use magnus::scan_args::{get_kwargs, scan_args};
use magnus::{Error, RArray, RHash, RModule, RString, Ruby, TryConvert, Value};

// ---------------------------------------------------------------------------
// Highlighting (Issue #1134)
// ---------------------------------------------------------------------------

/// Convert a Ruby `highlight:` value into [`HighlightOptions`].
///
/// Accepts either an `Array` of field names (`["title", "body"]`), or a
/// `Hash` with a `:fields`/`"fields"` key plus any of the optional
/// [`HighlightConfig`] knobs: `:max_fragments`, `:fragment_size`, `:tag`,
/// `:css_class`, `:require_field_match`, `:max_analyzed_chars`,
/// `:return_entire_field_if_no_highlight` (String or Symbol keys, both
/// accepted). The `Array` check comes first — a `Hash`'s default iteration
/// also yields entries in a way that could otherwise be mistaken for a
/// list, so type-sniff before assuming either shape.
pub fn rb_to_highlight_options(ruby: &Ruby, value: Value) -> Result<HighlightOptions, Error> {
    if value.is_kind_of(ruby.class_array()) {
        let arr = RArray::from_value(value)
            .ok_or_else(|| Error::new(ruby.exception_type_error(), "expected an Array"))?;
        let fields: Vec<String> = arr.to_vec()?;
        return Ok(HighlightOptions::new(fields));
    }

    if value.is_kind_of(ruby.class_hash()) {
        let hash = RHash::from_value(value)
            .ok_or_else(|| Error::new(ruby.exception_type_error(), "expected a Hash"))?;

        let fields_val = hash_get_str_or_sym(ruby, hash, "fields")?.ok_or_else(|| {
            Error::new(
                ruby.exception_arg_error(),
                "highlight Hash must have a 'fields' key",
            )
        })?;
        let fields: Vec<String> = RArray::try_convert(fields_val)?.to_vec()?;

        let mut config = HighlightConfig::new();
        if let Some(v) = hash_get_str_or_sym(ruby, hash, "max_fragments")? {
            config = config.max_fragments(usize::try_convert(v)?);
        }
        if let Some(v) = hash_get_str_or_sym(ruby, hash, "fragment_size")? {
            config = config.fragment_size(usize::try_convert(v)?);
        }
        if let Some(v) = hash_get_str_or_sym(ruby, hash, "tag")? {
            config = config.tag(String::try_convert(v)?);
        }
        if let Some(v) = hash_get_str_or_sym(ruby, hash, "css_class")? {
            config = config.css_class(String::try_convert(v)?);
        }
        if let Some(v) = hash_get_str_or_sym(ruby, hash, "require_field_match")? {
            config = config.require_field_match(bool::try_convert(v)?);
        }
        if let Some(v) = hash_get_str_or_sym(ruby, hash, "max_analyzed_chars")? {
            config.max_analyzed_chars = usize::try_convert(v)?;
        }
        if let Some(v) = hash_get_str_or_sym(ruby, hash, "return_entire_field_if_no_highlight")? {
            config.return_entire_field_if_no_highlight = bool::try_convert(v)?;
        }

        return Ok(HighlightOptions::new(fields).with_config(config));
    }

    Err(Error::new(
        ruby.exception_arg_error(),
        "highlight must be an Array of field names or a Hash, \
         e.g. ['body'] or {fields: ['body'], tag: 'em'}",
    ))
}

/// Look up `key` in `hash`, trying the Symbol form first (the natural shape
/// of a Ruby kwargs-style Hash literal) and falling back to the String form.
fn hash_get_str_or_sym(ruby: &Ruby, hash: RHash, key: &str) -> Result<Option<Value>, Error> {
    if let Some(v) = hash.get(ruby.to_symbol(key)) {
        return Ok(Some(v));
    }
    Ok(hash.get(ruby.str_new(key)))
}

// ---------------------------------------------------------------------------
// Fusion algorithm types
// ---------------------------------------------------------------------------

/// Reciprocal Rank Fusion — rank-based result merging for hybrid search
/// (`Laurus::RRF`).
#[magnus::wrap(class = "Laurus::RRF")]
#[derive(Clone)]
pub struct RbRRF {
    pub k: f64,
}

impl RbRRF {
    /// Create a new RRF fusion algorithm.
    ///
    /// # Arguments
    ///
    /// * `args` - Keyword arguments:
    ///   - `k:` (f64, default 60.0): RRF constant. Must be finite and at
    ///     least 0; the search raises `ArgumentError` otherwise.
    fn new(args: &[Value]) -> Result<Self, Error> {
        let args = scan_args::<(), (), (), (), RHash, ()>(args)?;
        let kwargs = get_kwargs::<_, (), (Option<f64>,), ()>(args.keywords, &[], &["k"])?;
        let (k,) = kwargs.optional;
        Ok(Self {
            k: k.unwrap_or(60.0),
        })
    }

    fn inspect(&self) -> String {
        format!("RRF(k={})", self.k)
    }
}

/// Weighted sum fusion — normalises lexical and vector scores then combines them
/// (`Laurus::WeightedSum`).
#[magnus::wrap(class = "Laurus::WeightedSum")]
#[derive(Clone)]
pub struct RbWeightedSum {
    pub lexical_weight: f32,
    pub vector_weight: f32,
}

impl RbWeightedSum {
    /// Create a new weighted sum fusion algorithm.
    ///
    /// # Arguments
    ///
    /// * `args` - Keyword arguments:
    ///   - `lexical_weight:` (f32, default 0.5): Weight for lexical scores.
    ///   - `vector_weight:` (f32, default 0.5): Weight for vector scores.
    ///
    /// Each weight must be in `[0.0, 1.0]`, and at least one greater than 0;
    /// the search raises `ArgumentError` otherwise (weights are not clamped).
    fn new(args: &[Value]) -> Result<Self, Error> {
        let args = scan_args::<(), (), (), (), RHash, ()>(args)?;
        let kwargs = get_kwargs::<_, (), (Option<f32>, Option<f32>), ()>(
            args.keywords,
            &[],
            &["lexical_weight", "vector_weight"],
        )?;
        let (lexical_weight, vector_weight) = kwargs.optional;
        Ok(Self {
            lexical_weight: lexical_weight.unwrap_or(0.5),
            vector_weight: vector_weight.unwrap_or(0.5),
        })
    }

    fn inspect(&self) -> String {
        format!(
            "WeightedSum(lexical_weight={}, vector_weight={})",
            self.lexical_weight, self.vector_weight
        )
    }
}

// ---------------------------------------------------------------------------
// Rescore (Issue #1351)
// ---------------------------------------------------------------------------

/// Late-interaction (ColBERT MaxSim) rescore of the top search results
/// (`Laurus::LateInteractionRescore`).
///
/// The top `window_size` first-stage results are reordered by their MaxSim
/// against a multi-vector field, and a rescored result's score is that
/// MaxSim.
///
/// ```ruby
/// rescore = Laurus::LateInteractionRescore.new("body_colbert", "how do lifetimes work")
/// index.search("body:lifetimes", rescore: rescore)
///
/// rescore = Laurus::LateInteractionRescore.new("tokens", [[1.0, 0.0], [0.0, 1.0]], window_size: 50)
/// ```
#[magnus::wrap(class = "Laurus::LateInteractionRescore")]
#[derive(Clone)]
pub struct RbLateInteractionRescore {
    field: String,
    options: RescoreOptions,
}

impl RbLateInteractionRescore {
    /// Create a late-interaction rescore.
    ///
    /// # Arguments
    ///
    /// * `args` - Positional and keyword arguments:
    ///   - `field` (String): A multi-vector field.
    ///   - `query` (String | Array of Arrays): Query text, embedded by the
    ///     field's token-level embedder (a `"candle_colbert"` one), or the
    ///     query's token vectors.
    ///   - `window_size:` (Integer, default 100, at most 10,000): How many
    ///     top results to rescore. `nil` keeps the default.
    ///
    /// # Errors
    ///
    /// Raises `TypeError` if `query` is neither a String nor an Array of
    /// numeric Arrays. The other values are checked when searching.
    fn new(args: &[Value]) -> Result<Self, Error> {
        let ruby = Ruby::get().expect("called from Ruby thread");
        let args = scan_args::<(String, Value), (), (), (), RHash, ()>(args)?;
        let (field, query) = args.required;
        let kwargs = get_kwargs::<_, (), (Option<Option<usize>>,), ()>(
            args.keywords,
            &[],
            &["window_size"],
        )?;
        let window_size = kwargs.optional.0.flatten();

        let options = if let Some(text) = RString::from_value(query) {
            RescoreOptions::late_interaction_text(field.clone(), text.to_string()?)
        } else {
            let rows: Vec<Value> = RArray::from_value(query)
                .map(|arr| arr.into_iter().collect())
                .filter(|rows: &Vec<Value>| rows.iter().all(|v| v.is_kind_of(ruby.class_array())))
                .ok_or_else(|| {
                    Error::new(
                        ruby.exception_type_error(),
                        "query must be a String or an Array of numeric Arrays",
                    )
                })?;
            RescoreOptions::late_interaction(
                field.clone(),
                rb_token_vectors(&ruby, &rows)?
                    .into_iter()
                    .map(Vector::new)
                    .collect(),
            )
        };
        let options = match window_size {
            Some(window_size) => options.window_size(window_size),
            None => options,
        };
        Ok(Self { field, options })
    }

    /// Return how many top results are rescored.
    fn window_size(&self) -> usize {
        self.options.window_size
    }

    fn inspect(&self) -> String {
        format!(
            "LateInteractionRescore(field={:?}, window_size={})",
            self.field, self.options.window_size
        )
    }
}

/// Convert a Ruby `rescore:` value into [`RescoreOptions`].
///
/// # Errors
///
/// Raises `TypeError` if `value` is not a `Laurus::LateInteractionRescore`.
pub fn rb_to_rescore_options(value: Value) -> Result<RescoreOptions, Error> {
    <&RbLateInteractionRescore>::try_convert(value)
        .map(|rescore| rescore.options.clone())
        .map_err(|_| {
            let ruby = Ruby::get().expect("called from Ruby thread");
            Error::new(
                ruby.exception_type_error(),
                "rescore must be a Laurus::LateInteractionRescore",
            )
        })
}

/// Convert a Ruby `fusion:` value into a [`FusionAlgorithm`].
///
/// Anything else used to be dropped, so the search ran with the default
/// RRF (`k = 60`) instead of failing (Issue #1555).
///
/// # Errors
///
/// Raises `TypeError` if `value` is neither a `Laurus::RRF` nor a
/// `Laurus::WeightedSum`.
fn rb_to_fusion(value: Value) -> Result<FusionAlgorithm, Error> {
    if let Ok(rrf) = <&RbRRF>::try_convert(value) {
        Ok(FusionAlgorithm::RRF { k: rrf.k })
    } else if let Ok(ws) = <&RbWeightedSum>::try_convert(value) {
        Ok(FusionAlgorithm::WeightedSum {
            lexical_weight: ws.lexical_weight,
            vector_weight: ws.vector_weight,
        })
    } else {
        let ruby = Ruby::get().expect("called from Ruby thread");
        Err(Error::new(
            ruby.exception_type_error(),
            "fusion must be a Laurus::RRF or a Laurus::WeightedSum",
        ))
    }
}

// ---------------------------------------------------------------------------
// GroupBy (Issue #1297)
// ---------------------------------------------------------------------------

/// Group the search results by a field's value (`Laurus::GroupBy`, Issue
/// #1297).
///
/// Each result is then a group's best hit: its `group_key` is the value the
/// group shares and its `inner_hits` hold the group's next best hits, up to
/// `group_size` hits per group. `limit:` and `offset:` count groups.
/// `field` is `"_id"` — chunks added with `add_document` share their
/// document's `_id` — or a single-valued, stored Text, Integer, Float,
/// Boolean or DateTime field.
///
/// ## Example
///
/// ```ruby
/// results = index.search("body:rust", group_by: Laurus::GroupBy.new("_id", group_size: 3)).results
/// ```
#[magnus::wrap(class = "Laurus::GroupBy")]
#[derive(Clone)]
pub struct RbGroupBy {
    group_by: GroupBy,
}

impl RbGroupBy {
    /// Create a grouping.
    ///
    /// # Arguments
    ///
    /// * `args` - Positional and keyword arguments:
    ///   - `field` (String): The grouping field.
    ///   - `group_size:` (Integer, default 1, at most 100): How many hits
    ///     each group keeps, the returned result included. `nil` keeps the
    ///     default. The values are checked when searching.
    fn new(args: &[Value]) -> Result<Self, Error> {
        let args = scan_args::<(String,), (), (), (), RHash, ()>(args)?;
        let (field,) = args.required;
        let kwargs =
            get_kwargs::<_, (), (Option<Option<usize>>,), ()>(args.keywords, &[], &["group_size"])?;
        let group_by = GroupBy::new(field);
        Ok(Self {
            group_by: match kwargs.optional.0.flatten() {
                Some(group_size) => group_by.group_size(group_size),
                None => group_by,
            },
        })
    }

    /// Return the grouping field.
    fn field(&self) -> String {
        self.group_by.field.clone()
    }

    /// Return how many hits each group keeps.
    fn group_size(&self) -> usize {
        self.group_by.group_size
    }

    fn inspect(&self) -> String {
        format!(
            "GroupBy(field={:?}, group_size={})",
            self.group_by.field, self.group_by.group_size
        )
    }
}

/// Convert a Ruby `group_by:` value into [`GroupBy`].
///
/// # Errors
///
/// Raises `TypeError` if `value` is not a `Laurus::GroupBy`.
pub fn rb_to_group_by(value: Value) -> Result<GroupBy, Error> {
    <&RbGroupBy>::try_convert(value)
        .map(|group_by| group_by.group_by.clone())
        .map_err(|_| {
            let ruby = Ruby::get().expect("called from Ruby thread");
            Error::new(
                ruby.exception_type_error(),
                "group_by must be a Laurus::GroupBy",
            )
        })
}

// ---------------------------------------------------------------------------
// SearchResult
// ---------------------------------------------------------------------------

/// A single search result (`Laurus::SearchResult`), an element of a
/// `SearchResponse`'s `results` (Issue #1472).
///
/// Attributes:
///   - `id` (String): External document identifier.
///   - `score` (Float): Relevance score (BM25, similarity, or fused).
///   - `document` (Hash | nil): Retrieved document fields.
///   - `highlights` (Hash): Highlighted fragments per field requested via
///     `highlight:`, best fragment first. Empty when highlighting was not
///     requested, the field was not a stored text field, or nothing matched.
///   - `group_key`: With `group_by:`, the value this result's group shares;
///     `nil` for an ungrouped search and for a hit without a value (Issue
///     #1297).
///   - `inner_hits` (Array of SearchResult): With `group_by:`, the group's
///     next best hits, in ranking order. Empty for an ungrouped search.
///   - `distance` (Float | nil): With a `sort_by:` that has a `center:`, or
///     with `distance:`, the distance in meters of the document's closest
///     point; `nil` otherwise and for a document without a point (Issue
///     #2143).
#[magnus::wrap(class = "Laurus::SearchResult")]
pub struct RbSearchResult {
    pub id: String,
    pub score: f32,
    /// Stores the Rust Document to avoid Send issues with Ruby RHash values.
    pub document: Option<Document>,
    pub highlights: HashMap<String, Vec<String>>,
    /// Stored as a Rust value, like `document`.
    pub group_key: Option<DataValue>,
    /// The engine's inner hits, converted when `inner_hits` is called.
    pub inner_hits: Vec<SearchResult>,
    pub distance: Option<f64>,
}

impl RbSearchResult {
    /// Return the external document identifier.
    fn id(&self) -> String {
        self.id.clone()
    }

    /// Return the relevance score.
    fn score(&self) -> f32 {
        self.score
    }

    /// Return the document fields as a Hash, or nil if the document was deleted.
    fn document(&self) -> Result<Value, Error> {
        let ruby = Ruby::get().expect("called from Ruby thread");
        match &self.document {
            Some(doc) => Ok(document_to_hash(&ruby, doc)?.as_value()),
            None => Ok(ruby.qnil().as_value()),
        }
    }

    /// Return the highlighted fragments as a Hash of field name -> Array of
    /// fragment strings.
    fn highlights(&self) -> Result<RHash, Error> {
        let ruby = Ruby::get().expect("called from Ruby thread");
        let hash = ruby.hash_new();
        for (field, fragments) in &self.highlights {
            hash.aset(ruby.str_new(field), fragments.clone())?;
        }
        Ok(hash)
    }

    /// Return the value this result's group shares, or nil (Issue #1297).
    fn group_key(&self) -> Result<Value, Error> {
        let ruby = Ruby::get().expect("called from Ruby thread");
        match &self.group_key {
            Some(key) => data_value_to_rb(&ruby, key),
            None => Ok(ruby.qnil().as_value()),
        }
    }

    /// Return the group's next best hits as an Array of `SearchResult`
    /// (Issue #1297).
    fn inner_hits(&self) -> Result<RArray, Error> {
        let ruby = Ruby::get().expect("called from Ruby thread");
        let arr = ruby.ary_new_capa(self.inner_hits.len());
        for hit in &self.inner_hits {
            arr.push(ruby.into_value(to_rb_search_result(hit.clone())))?;
        }
        Ok(arr)
    }

    /// Return the distance in meters the search asked for, or nil (Issue
    /// #2143).
    fn distance(&self) -> Option<f64> {
        self.distance
    }

    fn inspect(&self) -> String {
        format!("SearchResult(id='{}', score={:.4})", self.id, self.score)
    }
}

/// Convert a [`SearchResult`] from the engine into a [`RbSearchResult`].
///
/// # Arguments
///
/// * `r` - Engine search result.
///
/// # Returns
///
/// A Ruby-wrapped search result.
pub fn to_rb_search_result(r: SearchResult) -> RbSearchResult {
    RbSearchResult {
        id: r.id,
        score: r.score,
        document: r.document,
        highlights: r.highlights,
        group_key: r.group_key,
        inner_hits: r.inner_hits,
        distance: r.distance,
    }
}

// ---------------------------------------------------------------------------
// SearchResponse and TotalHits (Issue #1472)
// ---------------------------------------------------------------------------

/// The total hit count of a search (`Laurus::TotalHits`), returned when
/// `track_total_hits:` asks for one (Issue #1472).
///
/// Attributes:
///   - `value` (Integer): The number of matching documents counted.
///   - `relation` (String): `"eq"` when `value` is the number of matching
///     documents, `"gte"` when counting stopped at the threshold and `value`
///     is a lower bound. What a total counts for vector, hybrid and grouped
///     searches is the engine's (`laurus/engine.md`, "Total hits").
#[magnus::wrap(class = "Laurus::TotalHits")]
pub struct RbTotalHits {
    value: u64,
    relation: &'static str,
}

impl RbTotalHits {
    /// Return the number of matching documents counted.
    fn value(&self) -> u64 {
        self.value
    }

    /// Return `"eq"` or `"gte"`.
    fn relation(&self) -> String {
        self.relation.to_string()
    }

    fn inspect(&self) -> String {
        format!(
            "TotalHits(value={}, relation='{}')",
            self.value, self.relation
        )
    }
}

impl From<TotalHits> for RbTotalHits {
    /// Write the relation as the HTTP gateway, MCP and the CLI write it:
    /// `"eq"` for an exact total, `"gte"` for a lower bound.
    fn from(total: TotalHits) -> Self {
        Self {
            value: total.value,
            relation: match total.relation {
                TotalHitsRelation::Exact => "eq",
                TotalHitsRelation::AtLeast => "gte",
            },
        }
    }
}

/// The response of `Index#search`, and of each query of
/// `Index#search_batch` (`Laurus::SearchResponse`, Issue #1472).
///
/// Attributes:
///   - `results` (Array of SearchResult): The page of results.
///   - `total_hits` (TotalHits | nil): The total hit count, when
///     `track_total_hits:` asked for one; `nil` otherwise.
///   - `spell_correction` (SpellCorrectionResult | nil): What the spell
///     correction found, when `spell_correction:` asked for one (Issue
///     #1960); `nil` otherwise.
#[magnus::wrap(class = "Laurus::SearchResponse")]
pub struct RbSearchResponse {
    /// The engine's results, converted when `results` is called, as
    /// `SearchResult#inner_hits` converts its hits.
    results: Vec<SearchResult>,
    total_hits: Option<TotalHits>,
    /// The spell correction's result, converted when `spell_correction` is
    /// called.
    spell_correction: Option<SpellCorrectionResult>,
}

impl RbSearchResponse {
    /// Return the page of results as an Array of `SearchResult`.
    fn results(&self) -> Result<RArray, Error> {
        let ruby = Ruby::get().expect("called from Ruby thread");
        let arr = ruby.ary_new_capa(self.results.len());
        for r in &self.results {
            arr.push(ruby.into_value(to_rb_search_result(r.clone())))?;
        }
        Ok(arr)
    }

    /// Return the total hit count as a `TotalHits`, or nil.
    fn total_hits(&self) -> Value {
        let ruby = Ruby::get().expect("called from Ruby thread");
        match self.total_hits {
            Some(total) => ruby.into_value(RbTotalHits::from(total)),
            None => ruby.qnil().as_value(),
        }
    }

    /// Return what the spell correction found as a
    /// `SpellCorrectionResult`, or nil.
    fn spell_correction(&self) -> Value {
        let ruby = Ruby::get().expect("called from Ruby thread");
        match &self.spell_correction {
            Some(result) => ruby.into_value(RbSpellCorrectionResult::from(result.clone())),
            None => ruby.qnil().as_value(),
        }
    }

    fn inspect(&self) -> String {
        let total_hits = self.total_hits.map_or_else(
            || "nil".to_string(),
            |total| RbTotalHits::from(total).inspect(),
        );
        format!(
            "SearchResponse(results={}, total_hits={total_hits})",
            self.results.len()
        )
    }
}

/// Convert the engine's [`laurus::SearchResponse`] into a
/// [`RbSearchResponse`].
pub fn to_rb_search_response(response: laurus::SearchResponse) -> RbSearchResponse {
    RbSearchResponse {
        results: response.results,
        total_hits: response.total_hits,
        spell_correction: response.spell_correction,
    }
}

/// Read a `track_total_hits:` argument as the HTTP gateway reads
/// `"track_total_hits"` (Issue #1472): an Integer from 0 up counts exactly
/// up to it, `true` counts every match, and `false` or `nil` (`None` when
/// left out) counts nothing.
///
/// `true` and `false` are told apart from other values, whose truthiness
/// is not a count. A 0 is passed on: the engine rejects it, which raises
/// `ArgumentError`.
///
/// # Errors
///
/// Raises `TypeError` for a value of another class, and `ArgumentError` for
/// a negative Integer or one above `u64::MAX`.
pub fn rb_to_track_total_hits(value: Option<Value>) -> Result<TrackTotalHits, Error> {
    let ruby = Ruby::get().expect("called from Ruby thread");
    let Some(value) = value.filter(|v| !v.is_nil()) else {
        return Ok(TrackTotalHits::Disabled);
    };
    if magnus::value::Qtrue::from_value(value).is_some() {
        return Ok(TrackTotalHits::Exact);
    }
    if magnus::value::Qfalse::from_value(value).is_some() {
        return Ok(TrackTotalHits::Disabled);
    }
    let message = || {
        let got = value.inspect();
        format!(
            "track_total_hits must be true, false or an Integer from 0 to {}, got {got}",
            u64::MAX
        )
    };
    match magnus::Integer::from_value(value) {
        Some(integer) => integer
            .to_u64()
            .map(TrackTotalHits::UpTo)
            .map_err(|_| Error::new(ruby.exception_arg_error(), message())),
        None => Err(Error::new(ruby.exception_type_error(), message())),
    }
}

// ---------------------------------------------------------------------------
// SearchRequest - stores Rust types only (no Ruby Values)
// ---------------------------------------------------------------------------

/// Encapsulated query representation that is Send-safe (no Ruby Values).
enum QueryRepr {
    /// A DSL string.
    Dsl(String),
    /// A lexical query.
    Lexical(LexicalSearchQuery),
    /// A vector query.
    Vector(VectorSearchQuery),
}

/// Full-featured search request for advanced control over query, fusion, and
/// filtering (`Laurus::SearchRequest`).
#[magnus::wrap(class = "Laurus::SearchRequest")]
pub struct RbSearchRequest {
    /// A DSL string, or any single lexical/vector query object.
    query: Option<QueryRepr>,
    /// Lexical component for explicit hybrid search.
    lexical_query: Option<LexicalSearchQuery>,
    /// Vector component for explicit hybrid search.
    vector_query: Option<VectorSearchQuery>,
    /// Optional lexical filter query applied after scoring.
    filter_query: Option<Box<dyn laurus::lexical::Query>>,
    /// Fusion algorithm for hybrid results.
    fusion: Option<FusionAlgorithm>,
    /// Maximum number of results.
    limit: usize,
    /// Pagination offset.
    offset: usize,
    /// Highlight request (Issue #1134).
    highlight: Option<HighlightOptions>,
    /// Late-interaction rescore of the top results (Issue #1351).
    rescore: Option<RescoreOptions>,
    /// Grouping of the results by a field's value (Issue #1297).
    group_by: Option<GroupBy>,
    /// How many matches to count for the response's `total_hits` (Issue
    /// #1472).
    track_total_hits: TrackTotalHits,
    /// The spell correction of the query string (Issue #1960).
    spell_correction: Option<SpellCorrection>,
    /// What to order the results by, instead of by score (Issue #2143).
    sort_by: Option<SortField>,
    /// The distance to return with each result (Issue #2143).
    distance: Option<DistanceFrom>,
}

impl RbSearchRequest {
    /// Create a new search request.
    ///
    /// All arguments are keyword-only:
    ///
    /// # Arguments
    ///
    /// * `args` - Keyword arguments:
    ///   - `query:` - DSL string or query object. A DSL string may be combined
    ///     with `vector_query:`, which is added to the DSL's vector part; any
    ///     other combination with `lexical_query:` / `vector_query:` raises
    ///     `ArgumentError` when the request is built (Issue #1372).
    ///   - `lexical_query:` - Lexical query for hybrid search.
    ///   - `vector_query:` - Vector query for hybrid search.
    ///   - `filter_query:` - Post-scoring filter query.
    ///   - `fusion:` - `RRF` or `WeightedSum` fusion algorithm; anything
    ///     else but `nil` raises `TypeError` (Issue #1555).
    ///   - `limit:` (usize, default 10): Maximum results.
    ///   - `offset:` (usize, default 0): Pagination offset.
    ///   - `highlight:` - Field list (Array) or config Hash for
    ///     search-result highlighting (Issue #1134).
    ///   - `rescore:` - `LateInteractionRescore` reordering the top results
    ///     (Issue #1351).
    ///   - `group_by:` - `GroupBy` grouping the results by a field's value
    ///     (Issue #1297).
    ///   - `track_total_hits:` - How many matches to count for the
    ///     response's `total_hits` (Issue #1472): an Integer from 0 up, `true`
    ///     or `false`/`nil`, read as `Index#search`'s.
    ///   - `spell_correction:` - A Hash correcting the spelling of the query
    ///     string (Issue #1960), read as `Index#search`'s.
    ///   - `sort_by:` - `SortBy` ordering the results by the value of a field
    ///     or the distance of its points, instead of by score (Issue #2143).
    ///   - `distance:` - `DistanceFrom` returning a distance with each result
    ///     (Issue #2143).
    fn new(args: &[Value]) -> Result<Self, Error> {
        let ruby = Ruby::get().expect("called from Ruby thread");
        let args = scan_args::<(), (), (), (), RHash, ()>(args)?;
        // `ScanArgsOpt` stops at 9 elements, which the list below fills, so
        // `group_by:` (Issue #1297), `track_total_hits:` (Issue #1472),
        // `spell_correction:` (Issue #1960), `sort_by:` and `distance:`
        // (Issue #2143) are taken out of the keyword hash first.
        let group_by = args
            .keywords
            .delete::<_, Option<Value>>(ruby.to_symbol("group_by"))?
            .filter(|value| !value.is_nil())
            .map(rb_to_group_by)
            .transpose()?;
        let track_total_hits = rb_to_track_total_hits(
            args.keywords
                .delete::<_, Option<Value>>(ruby.to_symbol("track_total_hits"))?,
        )?;
        let spell_correction = args
            .keywords
            .delete::<_, Option<Value>>(ruby.to_symbol("spell_correction"))?
            .filter(|value| !value.is_nil())
            .map(rb_to_spell_correction)
            .transpose()?;
        let sort_by = args
            .keywords
            .delete::<_, Option<Value>>(ruby.to_symbol("sort_by"))?
            .filter(|value| !value.is_nil())
            .map(rb_to_sort_by)
            .transpose()?;
        let distance = args
            .keywords
            .delete::<_, Option<Value>>(ruby.to_symbol("distance"))?
            .filter(|value| !value.is_nil())
            .map(rb_to_distance)
            .transpose()?;
        // `Option<Option<Value>>` for the keywords whose default is `nil`:
        // an explicit `nil` is the same as leaving them out (Issue #1616).
        let kwargs = get_kwargs::<
            _,
            (),
            (
                Option<Option<Value>>,
                Option<Option<Value>>,
                Option<Option<Value>>,
                Option<Option<Value>>,
                Option<Value>,
                Option<usize>,
                Option<usize>,
                Option<Option<Value>>,
                Option<Option<Value>>,
            ),
            (),
        >(
            args.keywords,
            &[],
            &[
                "query",
                "lexical_query",
                "vector_query",
                "filter_query",
                "fusion",
                "limit",
                "offset",
                "highlight",
                "rescore",
            ],
        )?;
        let (
            query_val,
            lexical_query_val,
            vector_query_val,
            filter_query_val,
            fusion_val,
            limit,
            offset,
            highlight_val,
            rescore_val,
        ) = kwargs.optional;
        let (query_val, lexical_query_val, vector_query_val, filter_query_val) = (
            query_val.flatten(),
            lexical_query_val.flatten(),
            vector_query_val.flatten(),
            filter_query_val.flatten(),
        );
        let (highlight_val, rescore_val) = (highlight_val.flatten(), rescore_val.flatten());

        let highlight = highlight_val
            .map(|v| rb_to_highlight_options(&ruby, v))
            .transpose()?;
        let rescore = rescore_val.map(rb_to_rescore_options).transpose()?;

        // Convert fusion. An explicit `fusion: nil` arrives as a nil value,
        // and keeps the default, as an omitted one does.
        let fusion = fusion_val
            .filter(|value| !value.is_nil())
            .map(rb_to_fusion)
            .transpose()?;

        // Convert filter query
        let filter_query = filter_query_val.map(extract_lexical_query).transpose()?;

        // Convert lexical query
        let lexical_query = lexical_query_val
            .map(rb_to_lexical_search_query)
            .transpose()?;

        // Convert vector query
        let vector_query = vector_query_val
            .map(rb_to_vector_search_query)
            .transpose()?;

        // Convert single query
        let query = if let Some(q) = query_val {
            if let Ok(s) = String::try_convert(q) {
                Some(QueryRepr::Dsl(s))
            } else if is_vector_query(q) {
                Some(QueryRepr::Vector(rb_to_vector_search_query(q)?))
            } else {
                Some(QueryRepr::Lexical(rb_to_lexical_search_query(q)?))
            }
        } else {
            None
        };

        Ok(Self {
            query,
            lexical_query,
            vector_query,
            filter_query,
            fusion,
            limit: limit.unwrap_or(10),
            offset: offset.unwrap_or(0),
            highlight,
            rescore,
            group_by,
            track_total_hits,
            spell_correction,
            sort_by,
            distance,
        })
    }

    fn inspect(&self) -> String {
        format!(
            "SearchRequest(limit={}, offset={})",
            self.limit, self.offset
        )
    }
}

impl RbSearchRequest {
    /// Build the Laurus [`laurus::SearchRequest`] from this Ruby wrapper.
    pub fn build(&self) -> Result<laurus::SearchRequest, Error> {
        let mut builder = SearchRequestBuilder::new()
            .limit(self.limit)
            .offset(self.offset)
            .track_total_hits(self.track_total_hits);

        // Fusion algorithm
        if let Some(ref fusion) = self.fusion {
            builder = builder.fusion_algorithm(*fusion);
        }

        // Filter query. `build` takes `&self`, so pass a copy of the query.
        if let Some(filter) = &self.filter_query {
            builder = builder.filter_query(filter.clone_box());
        }

        // Highlighting (Issue #1134). Applied before every branch below
        // returns, so it takes effect regardless of which query shape is set.
        if let Some(options) = &self.highlight {
            builder = builder
                .highlight(options.fields.clone())
                .highlight_config(options.config.clone());
        }
        if let Some(rescore) = &self.rescore {
            builder = builder.rescore(rescore.clone());
        }
        if let Some(group_by) = &self.group_by {
            builder = builder.group_by(group_by.clone());
        }
        // Likewise; the engine refuses it for a query that is not a string
        // (Issue #1960).
        if let Some(spell_correction) = &self.spell_correction {
            builder = builder.spell_correction(spell_correction.clone());
        }
        // Likewise; the engine refuses a sort beside a vector query (Issue
        // #2143).
        builder = sorted_and_measured(builder, self.sort_by.as_ref(), self.distance.as_ref());

        // `query` with `lexical_query` / `vector_query` (Issue #1372). A DSL
        // string is searched together with `vector_query` (the engine adds
        // the vectors to the DSL's vector part). Any other combination would
        // drop `query`, so it is rejected.
        if let Some(q) = &self.query
            && (self.lexical_query.is_some() || self.vector_query.is_some())
        {
            let (kind, slot) = match (q, &self.lexical_query, &self.vector_query) {
                (QueryRepr::Dsl(dsl), None, Some(vq)) => {
                    builder = builder.query_dsl(dsl.clone()).vector_query(vq.clone());
                    return Ok(builder.build());
                }
                (QueryRepr::Dsl(_), _, _) => {
                    let ruby = Ruby::get().expect("called from Ruby thread");
                    return Err(Error::new(
                        ruby.exception_arg_error(),
                        "a DSL `query` cannot be combined with `lexical_query`; write the \
                         lexical clauses in the DSL, or pass `lexical_query` without `query`",
                    ));
                }
                (QueryRepr::Lexical(_), _, _) => ("lexical", "lexical_query"),
                (QueryRepr::Vector(_), _, _) => ("vector", "vector_query"),
            };
            let ruby = Ruby::get().expect("called from Ruby thread");
            return Err(Error::new(
                ruby.exception_arg_error(),
                format!(
                    "a {kind} query object in `query` cannot be combined with \
                     `lexical_query` or `vector_query`; pass it as `{slot}` instead"
                ),
            ));
        }

        // Explicit hybrid: lexical_query + vector_query both set
        if let (Some(lq), Some(vq)) = (&self.lexical_query, &self.vector_query) {
            builder = builder.lexical_query(lq.clone()).vector_query(vq.clone());
            if self.fusion.is_none() {
                builder = builder.fusion_algorithm(FusionAlgorithm::RRF { k: 60.0 });
            }
            return Ok(builder.build());
        }

        // Only lexical_query set
        if let Some(ref lq) = self.lexical_query {
            builder = builder.lexical_query(lq.clone());
            return Ok(builder.build());
        }

        // Only vector_query set
        if let Some(ref vq) = self.vector_query {
            builder = builder.vector_query(vq.clone());
            return Ok(builder.build());
        }

        // Single `query` field: DSL string, lexical, or vector
        if let Some(ref q) = self.query {
            match q {
                QueryRepr::Dsl(s) => {
                    builder = builder.query_dsl(s.clone());
                }
                QueryRepr::Vector(vq) => {
                    builder = builder.vector_query(vq.clone());
                }
                QueryRepr::Lexical(lq) => {
                    builder = builder.lexical_query(lq.clone());
                }
            }
        }

        Ok(builder.build())
    }
}

// ---------------------------------------------------------------------------
// Helper: build a SearchRequest from `Index#search` arguments
// ---------------------------------------------------------------------------

/// Set what `builder` sorts by and the distance it returns, if any (Issue
/// #2143).
fn sorted_and_measured(
    mut builder: SearchRequestBuilder,
    sort_by: Option<&SortField>,
    distance: Option<&DistanceFrom>,
) -> SearchRequestBuilder {
    if let Some(sort_by) = sort_by {
        builder = builder.sort_by(sort_by.clone());
    }
    if let Some(distance) = distance {
        builder = builder.distance(distance.field.clone(), distance.center);
    }
    builder
}

/// Build a [`laurus::SearchRequest`] from the arguments passed to
/// `Index#search(query, limit:, offset:, highlight:, rescore:)`.
///
/// `query` may be:
/// - A `String` (DSL)
/// - A `SearchRequest` (full request)
/// - Any lexical query class
/// - `VectorQuery` or `VectorTextQuery`
///
/// When `query` is a `SearchRequest`, `limit`/`offset`/`highlight`/`rescore`/
/// `group_by`/`track_total_hits`/`spell_correction`/`sort_by`/`distance` are
/// used as-is from the request without overriding — same precedent as
/// `limit`/`offset` already had here before highlighting existed.
///
/// # Arguments
///
/// * `query` - Ruby value for the query.
/// * `limit` - Maximum results.
/// * `offset` - Pagination offset.
/// * `highlight` - Already-parsed highlight options, if `highlight:` was given.
/// * `rescore` - Already-parsed rescore, if `rescore:` was given.
/// * `group_by` - Already-parsed grouping, if `group_by:` was given.
/// * `track_total_hits` - Already-parsed `track_total_hits:` (Issue #1472).
/// * `spell_correction` - Already-parsed `spell_correction:`, if it was
///   given (Issue #1960).
/// * `sort_by` - Already-parsed `sort_by:`, if it was given (Issue #2143).
/// * `distance` - Already-parsed `distance:`, if it was given (Issue #2143).
///
/// # Returns
///
/// A `laurus::SearchRequest`.
#[allow(clippy::too_many_arguments)]
pub fn build_request_from_rb(
    query: Value,
    limit: usize,
    offset: usize,
    highlight: Option<&HighlightOptions>,
    rescore: Option<&RescoreOptions>,
    group_by: Option<&GroupBy>,
    track_total_hits: TrackTotalHits,
    spell_correction: Option<&SpellCorrection>,
    sort_by: Option<&SortField>,
    distance: Option<&DistanceFrom>,
) -> Result<laurus::SearchRequest, Error> {
    // Full SearchRequest object
    if let Ok(req) = <&RbSearchRequest>::try_convert(query) {
        return req.build();
    }

    let mut builder = SearchRequestBuilder::new()
        .limit(limit)
        .offset(offset)
        .track_total_hits(track_total_hits);

    if let Some(options) = highlight {
        builder = builder
            .highlight(options.fields.clone())
            .highlight_config(options.config.clone());
    }
    if let Some(rescore) = rescore {
        builder = builder.rescore(rescore.clone());
    }
    if let Some(group_by) = group_by {
        builder = builder.group_by(group_by.clone());
    }
    if let Some(spell_correction) = spell_correction {
        builder = builder.spell_correction(spell_correction.clone());
    }
    builder = sorted_and_measured(builder, sort_by, distance);

    // DSL string
    if let Ok(s) = String::try_convert(query) {
        builder = builder.query_dsl(s);
        return Ok(builder.build());
    }

    // Vector queries
    if is_vector_query(query) {
        builder = builder.vector_query(rb_to_vector_search_query(query)?);
        return Ok(builder.build());
    }

    // Lexical queries
    builder = builder.lexical_query(LexicalSearchQuery::Obj(extract_lexical_query(query)?));
    Ok(builder.build())
}

// ---------------------------------------------------------------------------
// Class registration
// ---------------------------------------------------------------------------

/// Register search-related classes under the `Laurus` module.
///
/// # Arguments
///
/// * `ruby` - Ruby interpreter handle.
/// * `module` - The `Laurus` module.
pub fn define(ruby: &Ruby, module: &RModule) -> Result<(), Error> {
    // RRF
    let rrf = module.define_class("RRF", ruby.class_object())?;
    rrf.define_singleton_method("new", magnus::function!(RbRRF::new, -1))?;
    rrf.define_method("inspect", magnus::method!(RbRRF::inspect, 0))?;
    rrf.define_method("to_s", magnus::method!(RbRRF::inspect, 0))?;

    // WeightedSum
    let ws = module.define_class("WeightedSum", ruby.class_object())?;
    ws.define_singleton_method("new", magnus::function!(RbWeightedSum::new, -1))?;
    ws.define_method("inspect", magnus::method!(RbWeightedSum::inspect, 0))?;
    ws.define_method("to_s", magnus::method!(RbWeightedSum::inspect, 0))?;

    // LateInteractionRescore
    let lir = module.define_class("LateInteractionRescore", ruby.class_object())?;
    lir.define_singleton_method("new", magnus::function!(RbLateInteractionRescore::new, -1))?;
    lir.define_method(
        "window_size",
        magnus::method!(RbLateInteractionRescore::window_size, 0),
    )?;
    lir.define_method(
        "inspect",
        magnus::method!(RbLateInteractionRescore::inspect, 0),
    )?;
    lir.define_method(
        "to_s",
        magnus::method!(RbLateInteractionRescore::inspect, 0),
    )?;

    // GroupBy (Issue #1297)
    let gb = module.define_class("GroupBy", ruby.class_object())?;
    gb.define_singleton_method("new", magnus::function!(RbGroupBy::new, -1))?;
    gb.define_method("field", magnus::method!(RbGroupBy::field, 0))?;
    gb.define_method("group_size", magnus::method!(RbGroupBy::group_size, 0))?;
    gb.define_method("inspect", magnus::method!(RbGroupBy::inspect, 0))?;
    gb.define_method("to_s", magnus::method!(RbGroupBy::inspect, 0))?;

    // SearchResult
    let sr = module.define_class("SearchResult", ruby.class_object())?;
    sr.define_method("id", magnus::method!(RbSearchResult::id, 0))?;
    sr.define_method("score", magnus::method!(RbSearchResult::score, 0))?;
    sr.define_method("document", magnus::method!(RbSearchResult::document, 0))?;
    sr.define_method("highlights", magnus::method!(RbSearchResult::highlights, 0))?;
    sr.define_method("group_key", magnus::method!(RbSearchResult::group_key, 0))?;
    sr.define_method("inner_hits", magnus::method!(RbSearchResult::inner_hits, 0))?;
    sr.define_method("distance", magnus::method!(RbSearchResult::distance, 0))?;
    sr.define_method("inspect", magnus::method!(RbSearchResult::inspect, 0))?;
    sr.define_method("to_s", magnus::method!(RbSearchResult::inspect, 0))?;

    // SearchResponse and TotalHits (Issue #1472)
    let resp = module.define_class("SearchResponse", ruby.class_object())?;
    resp.define_method("results", magnus::method!(RbSearchResponse::results, 0))?;
    resp.define_method(
        "total_hits",
        magnus::method!(RbSearchResponse::total_hits, 0),
    )?;
    resp.define_method(
        "spell_correction",
        magnus::method!(RbSearchResponse::spell_correction, 0),
    )?;
    resp.define_method("inspect", magnus::method!(RbSearchResponse::inspect, 0))?;
    resp.define_method("to_s", magnus::method!(RbSearchResponse::inspect, 0))?;
    let total = module.define_class("TotalHits", ruby.class_object())?;
    total.define_method("value", magnus::method!(RbTotalHits::value, 0))?;
    total.define_method("relation", magnus::method!(RbTotalHits::relation, 0))?;
    total.define_method("inspect", magnus::method!(RbTotalHits::inspect, 0))?;
    total.define_method("to_s", magnus::method!(RbTotalHits::inspect, 0))?;

    // SearchRequest
    let sreq = module.define_class("SearchRequest", ruby.class_object())?;
    sreq.define_singleton_method("new", magnus::function!(RbSearchRequest::new, -1))?;
    sreq.define_method("inspect", magnus::method!(RbSearchRequest::inspect, 0))?;
    sreq.define_method("to_s", magnus::method!(RbSearchRequest::inspect, 0))?;

    Ok(())
}
