//! Node.js wrappers for search request/result and fusion algorithm types.

use std::collections::HashMap;

use crate::convert::{data_value_to_json, optional_unsigned_param, track_total_hits_param};
use crate::json::Json;
use crate::option_keys::{Checked, OptionKeys};
use crate::query::{
    JsBooleanQuery, JsDateTimeRangeQuery, JsFuzzyQuery, JsGeo3dBoundingBoxQuery,
    JsGeo3dDistanceQuery, JsGeo3dNearestQuery, JsGeo3dPolygonQuery, JsGeo3dPolylineQuery,
    JsGeoBoundingBoxQuery, JsGeoDistanceQuery, JsGeoNearestQuery, JsGeoPolygonQuery,
    JsGeoPolylineQuery, JsNumericRangeQuery, JsPhraseQuery, JsQuery, JsSpanQuery, JsTermQuery,
    JsVectorQuery, JsVectorQueryInner, JsVectorTextQuery, JsWildcardQuery, extract_lexical_query,
    query_to_lexical_search_query, vector_query_to_search_query,
};
use crate::sort::{
    JsDistanceFromOptions, JsSortByOptions, js_distance_from_options_to_core,
    js_sort_by_options_to_core,
};
use crate::spell_correction::{
    JsSpellCorrectionResult, spell_correction_from_js, to_js_spell_correction_result,
};
use laurus::vector::Vector;
use laurus::{
    DistanceFrom, FusionAlgorithm, GroupBy, HighlightConfig, HighlightOptions, LexicalSearchQuery,
    RescoreOptions, SearchRequestBuilder, SearchResult, SortField, SpellCorrection, TotalHits,
    TotalHitsRelation, TrackTotalHits,
};
use napi::bindgen_prelude::*;
use napi_derive::napi;

// ---------------------------------------------------------------------------
// Highlighting (Issue #1134)
// ---------------------------------------------------------------------------

/// Options object accepted by `search`/`searchTerm`/`searchBatch`'s
/// `highlight` parameter and by [`JsSearchRequestOptions::highlight`].
///
/// Only `fields` is required; everything else falls back to
/// [`HighlightConfig::default`]. Unlike the polymorphic query/fusion
/// fields on [`JsSearchRequestOptions`], every field here is plain data
/// (no class-instance union), so it needs none of that struct's
/// setter-method workaround.
#[napi(object)]
pub struct JsHighlightOptions {
    /// Stored text fields to highlight.
    pub fields: Vec<String>,
    /// Target fragment length in characters (default 150), an integer
    /// from 0 to 4294967295.
    #[napi(ts_type = "number | null")]
    pub fragment_size: Option<f64>,
    /// Maximum number of fragments per field (default 5), an integer from
    /// 0 to 4294967295.
    #[napi(ts_type = "number | null")]
    pub max_fragments: Option<f64>,
    /// HTML tag to wrap matches (default `"mark"`).
    #[napi(ts_type = "string | null")]
    pub tag: Option<String>,
    /// CSS class added to the tag.
    #[napi(ts_type = "string | null")]
    pub css_class: Option<String>,
    /// Only use query terms that target the highlighted field (default `true`).
    #[napi(ts_type = "boolean | null")]
    pub require_field_match: Option<bool>,
}

impl OptionKeys for JsHighlightOptions {
    const NAME: Option<&'static str> = Some("highlight");
    const KEYS: &'static [&'static str] = &[
        "fields",
        "fragmentSize",
        "maxFragments",
        "tag",
        "cssClass",
        "requireFieldMatch",
    ];
}

/// Convert [`JsHighlightOptions`] into the core [`HighlightOptions`]. Takes
/// `&JsHighlightOptions` rather than by value since `JsSearchRequest::build`
/// only has `&self`.
///
/// # Arguments
///
/// * `options` - The highlight options.
/// * `context` - The method the options were passed to, such as
///   `Index.search`, which starts an error message.
///
/// # Errors
///
/// Returns an `InvalidArg` error if `fragmentSize` or `maxFragments` is not
/// an integer from 0 to 4294967295 (Issue #1612).
pub fn js_highlight_options_to_core(
    options: &JsHighlightOptions,
    context: &str,
) -> Result<HighlightOptions> {
    let fragment_size =
        optional_unsigned_param(context, "highlight.fragmentSize", options.fragment_size)?;
    let max_fragments =
        optional_unsigned_param(context, "highlight.maxFragments", options.max_fragments)?;
    let mut config = HighlightConfig::new();
    if let Some(fragment_size) = fragment_size {
        config = config.fragment_size(fragment_size as usize);
    }
    if let Some(max_fragments) = max_fragments {
        config = config.max_fragments(max_fragments as usize);
    }
    if let Some(tag) = &options.tag {
        config = config.tag(tag.clone());
    }
    if let Some(css_class) = &options.css_class {
        config = config.css_class(css_class.clone());
    }
    if let Some(require_field_match) = options.require_field_match {
        config = config.require_field_match(require_field_match);
    }
    Ok(HighlightOptions::new(options.fields.clone()).with_config(config))
}

// ---------------------------------------------------------------------------
// Rescore (Issue #1351)
// ---------------------------------------------------------------------------

/// Late-interaction (ColBERT MaxSim) rescore of the top search results,
/// accepted by `search`'s `rescore` parameter and by
/// [`JsSearchRequestOptions::rescore`].
///
/// The top `windowSize` first-stage results are reordered by their MaxSim
/// against a multi-vector field, and a rescored result's score is that
/// MaxSim. Set exactly one of `vectors` and `text`.
#[napi(object)]
pub struct JsRescoreOptions {
    /// A multi-vector field.
    pub field: String,
    /// The query's token vectors.
    #[napi(ts_type = "Array<Array<number>> | null")]
    pub vectors: Option<Vec<Vec<f64>>>,
    /// Query text, embedded by the field's token-level embedder (a
    /// "candle_colbert" one).
    #[napi(ts_type = "string | null")]
    pub text: Option<String>,
    /// How many top results to rescore (default 100, at most 10,000).
    #[napi(ts_type = "number | null")]
    pub window_size: Option<f64>,
}

impl OptionKeys for JsRescoreOptions {
    const NAME: Option<&'static str> = Some("rescore");
    const KEYS: &'static [&'static str] = &["field", "vectors", "text", "windowSize"];
}

/// Convert [`JsRescoreOptions`] into the core [`RescoreOptions`]. Only the
/// shape and the integer are checked here; the engine checks the values
/// when searching.
///
/// # Arguments
///
/// * `options` - The rescore options.
/// * `context` - The method the options were passed to, such as
///   `Index.search`, which starts an error message.
///
/// # Errors
///
/// Returns `InvalidArg` if `windowSize` is not an integer from 0 to
/// 4294967295 (Issue #1612), or unless exactly one of `vectors` and `text`
/// is set.
pub fn js_rescore_options_to_core(
    options: &JsRescoreOptions,
    context: &str,
) -> Result<RescoreOptions> {
    let window_size = optional_unsigned_param(context, "rescore.windowSize", options.window_size)?;
    let field = options.field.clone();
    let rescore = match (&options.vectors, &options.text) {
        (Some(vectors), None) => RescoreOptions::late_interaction(
            field,
            vectors
                .iter()
                .map(|v| Vector::new(v.iter().map(|&x| x as f32).collect()))
                .collect(),
        ),
        (None, Some(text)) => RescoreOptions::late_interaction_text(field, text.clone()),
        _ => {
            return Err(Error::new(
                Status::InvalidArg,
                "rescore needs exactly one of vectors or text",
            ));
        }
    };
    Ok(match window_size {
        Some(window_size) => rescore.window_size(window_size as usize),
        None => rescore,
    })
}

/// Group the search results by a field's value (Issue #1297), e.g.
/// `{ field: "_id", groupSize: 3 }`.
///
/// Each result is then a group's best hit: its `groupKey` is the value the
/// group shares and its `innerHits` hold the group's next best hits, up to
/// `groupSize` hits per group. `limit` and `offset` count groups.
#[napi(object)]
pub struct JsGroupByOptions {
    /// `_id` (chunks added with `addDocument` share their document's
    /// `_id`), or a single-valued, stored Text, Integer, Float, Boolean or
    /// DateTime field.
    pub field: String,
    /// How many hits each group keeps, the returned result included
    /// (default 1, at most 100).
    #[napi(ts_type = "number | null")]
    pub group_size: Option<f64>,
}

impl OptionKeys for JsGroupByOptions {
    const NAME: Option<&'static str> = Some("groupBy");
    const KEYS: &'static [&'static str] = &["field", "groupSize"];
}

/// Convert [`JsGroupByOptions`] into the core [`GroupBy`]. Only the
/// integer is checked here; the engine checks the values when searching.
///
/// # Arguments
///
/// * `options` - The grouping options.
/// * `context` - The method the options were passed to, such as
///   `Index.search`, which starts an error message.
///
/// # Errors
///
/// Returns an `InvalidArg` error if `groupSize` is not an integer from 0 to
/// 4294967295 (Issue #1612).
pub fn js_group_by_options_to_core(options: &JsGroupByOptions, context: &str) -> Result<GroupBy> {
    let group_size = optional_unsigned_param(context, "groupBy.groupSize", options.group_size)?;
    let group_by = GroupBy::new(options.field.clone());
    Ok(match group_size {
        Some(group_size) => group_by.group_size(group_size as usize),
        None => group_by,
    })
}

/// Convert the `limit` and `offset` passed to `context` (a search method
/// or `SearchRequest`), which default to 10 and 0.
///
/// # Errors
///
/// Returns an `InvalidArg` error if `limit` or `offset` is not an integer
/// from 0 to 4294967295 (Issue #1612).
pub fn limit_and_offset(
    context: &str,
    limit: Option<f64>,
    offset: Option<f64>,
) -> Result<(usize, usize)> {
    let limit = optional_unsigned_param(context, "limit", limit)?.unwrap_or(10);
    let offset = optional_unsigned_param(context, "offset", offset)?.unwrap_or(0);
    Ok((limit as usize, offset as usize))
}

// ---------------------------------------------------------------------------
// Fusion algorithm types
// ---------------------------------------------------------------------------

/// Reciprocal Rank Fusion — rank-based result merging for hybrid search.
///
/// ## Example
///
/// ```javascript
/// const { RRF } = require("laurus-nodejs");
/// const fusion = new RRF(60.0);
/// ```
#[napi(js_name = "RRF")]
pub struct JsRRF {
    pub(crate) k: f64,
}

#[napi]
impl JsRRF {
    /// Create a new RRF fusion algorithm.
    ///
    /// # Arguments
    ///
    /// * `k` - The RRF parameter (default 60.0). Higher values reduce the impact of rank differences.
    ///   Must be finite and at least 0; the search throws an `InvalidArg` error otherwise.
    #[napi(constructor)]
    pub fn new(k: Option<f64>) -> Self {
        Self {
            k: k.unwrap_or(60.0),
        }
    }
}

/// Weighted sum fusion — normalises lexical and vector scores then combines them.
///
/// ## Example
///
/// ```javascript
/// const { WeightedSum } = require("laurus-nodejs");
/// const fusion = new WeightedSum(0.3, 0.7);
/// ```
#[napi(js_name = "WeightedSum")]
pub struct JsWeightedSum {
    pub(crate) lexical_weight: f64,
    pub(crate) vector_weight: f64,
}

#[napi]
impl JsWeightedSum {
    /// Create a new weighted sum fusion algorithm.
    ///
    /// # Arguments
    ///
    /// * `lexical_weight` - Weight for lexical search scores (default 0.5).
    /// * `vector_weight` - Weight for vector search scores (default 0.5).
    ///
    /// Each weight must be in `[0, 1]`, and at least one greater than 0; the
    /// search throws an `InvalidArg` error otherwise (weights are not clamped).
    #[napi(constructor)]
    pub fn new(lexical_weight: Option<f64>, vector_weight: Option<f64>) -> Self {
        Self {
            lexical_weight: lexical_weight.unwrap_or(0.5),
            vector_weight: vector_weight.unwrap_or(0.5),
        }
    }
}

// ---------------------------------------------------------------------------
// SearchResult
// ---------------------------------------------------------------------------

/// A single search result, an element of a `SearchResponse`'s `results`
/// (Issue #1472).
///
/// Properties:
///   - `id` (string): External document identifier.
///   - `score` (number): Relevance score (BM25, similarity, or fused).
///   - `document` (object | null): Retrieved document fields, or `null` if deleted.
///   - `highlights` (object): Highlighted fragments per field requested via
///     `highlight`, best fragment first. Empty when highlighting was not
///     requested, the field was not a stored text field, or nothing matched.
///   - `groupKey` (any | undefined): With `groupBy`, the value this result's
///     group shares; absent for an ungrouped search and for a hit without a
///     value (Issue #1297).
///   - `innerHits` (SearchResult[]): With `groupBy`, the group's next best
///     hits, in ranking order. Empty for an ungrouped search.
///   - `distance` (number | undefined): With a `sortBy` that has a `center`,
///     or with `distance`, the distance in meters of the document's closest
///     point; absent otherwise and for a document without a point (Issue
///     #2143).
#[napi(object)]
pub struct JsSearchResult {
    /// External document identifier.
    pub id: String,
    /// Relevance score.
    pub score: f64,
    /// Retrieved document fields as a key-value object, or `null`.
    pub document: Option<serde_json::Value>,
    /// Highlighted fragments per field.
    pub highlights: HashMap<String, Vec<String>>,
    /// The value this result's group shares (Issue #1297).
    pub group_key: Option<serde_json::Value>,
    /// The group's next best hits, each with the same `groupKey` and no
    /// inner hits of its own (Issue #1297).
    pub inner_hits: Vec<JsSearchResult>,
    /// The distance in meters the search asked for (Issue #2143).
    pub distance: Option<f64>,
}

/// Convert a [`SearchResult`] from the engine into a serializable [`JsSearchResult`].
///
/// # Arguments
///
/// * `r` - The engine search result.
///
/// # Returns
///
/// A `JsSearchResult` with document fields converted to JSON.
pub fn to_js_search_result(r: SearchResult) -> JsSearchResult {
    let document = r.document.map(|doc| {
        let mut map = serde_json::Map::new();
        for (field, value) in doc.fields {
            map.insert(field, data_value_to_json(&value));
        }
        serde_json::Value::Object(map)
    });
    JsSearchResult {
        id: r.id,
        score: r.score as f64,
        document,
        highlights: r.highlights,
        group_key: r.group_key.as_ref().map(data_value_to_json),
        inner_hits: r.inner_hits.into_iter().map(to_js_search_result).collect(),
        distance: r.distance,
    }
}

// ---------------------------------------------------------------------------
// SearchResponse and TotalHits (Issue #1472)
// ---------------------------------------------------------------------------

/// The total hit count of a search, returned when `trackTotalHits` asks
/// for one (Issue #1472).
///
/// What a total counts for vector, hybrid and grouped searches is the
/// engine's (`laurus/engine.md`, "Total hits").
#[napi(object)]
pub struct JsTotalHits {
    /// The number of matching documents counted.
    pub value: f64,
    /// `"eq"` when `value` is the number of matching documents, `"gte"`
    /// when counting stopped at the threshold and `value` is a lower bound.
    #[napi(ts_type = "'eq' | 'gte'")]
    pub relation: String,
}

/// The value every search method resolves to, and each element of
/// `searchBatch`'s array (Issue #1472).
#[napi(object)]
pub struct JsSearchResponse {
    /// The page of results.
    pub results: Vec<JsSearchResult>,
    /// The total hit count, when `trackTotalHits` asked for one; absent
    /// otherwise.
    pub total_hits: Option<JsTotalHits>,
    /// What the spell correction found, when `spellCorrection` asked for
    /// one (Issue #1960); absent otherwise.
    pub spell_correction: Option<JsSpellCorrectionResult>,
}

/// Convert the engine's [`TotalHits`] into a [`JsTotalHits`]: a response's
/// total, or the total of its spell correction's collation (Issue #1960).
///
/// The relation is written as the HTTP gateway, MCP and the CLI write it:
/// `"eq"` for an exact total, `"gte"` for a lower bound. The value, a
/// `u64`, is a JavaScript number, exact up to 2^53.
pub fn to_js_total_hits(total: TotalHits) -> JsTotalHits {
    JsTotalHits {
        value: total.value as f64,
        relation: match total.relation {
            TotalHitsRelation::Exact => "eq",
            TotalHitsRelation::AtLeast => "gte",
        }
        .to_string(),
    }
}

/// Convert the engine's [`laurus::SearchResponse`] into a
/// [`JsSearchResponse`].
pub fn to_js_search_response(response: laurus::SearchResponse) -> JsSearchResponse {
    JsSearchResponse {
        results: response
            .results
            .into_iter()
            .map(to_js_search_result)
            .collect(),
        total_hits: response.total_hits.map(to_js_total_hits),
        spell_correction: response.spell_correction.map(to_js_spell_correction_result),
    }
}

// ---------------------------------------------------------------------------
// SearchRequest
// ---------------------------------------------------------------------------

/// Full-featured search request for advanced control over query, fusion, and
/// filtering.
///
/// The constructor takes the primitive fields; query objects and fusion
/// are attached with the per-type setters (see [`JsSearchRequestOptions`]).
///
/// ## Example — hybrid search with filter
///
/// ```javascript
/// import { SearchRequest, VectorTextQuery, TermQuery, RRF } from "laurus-nodejs";
///
/// const request = new SearchRequest({ queryDsl: "title:rust", limit: 3 });
/// request.setVectorTextQuery(new VectorTextQuery("text_vec", "type system"));
/// request.setFilterTerm(new TermQuery("category", "type-system"));
/// request.setRrfFusion(new RRF(60.0));
/// const { results } = await index.searchWithRequest(request);
/// ```
#[napi(js_name = "SearchRequest")]
pub struct JsSearchRequest {
    /// A DSL string query.
    pub(crate) query_dsl: Option<String>,
    /// Lexical query component.
    pub(crate) lexical_query: Option<JsQuery>,
    /// Vector query component.
    pub(crate) vector_query: Option<JsVectorQuery>,
    /// Filter query applied after scoring.
    pub(crate) filter_query: Option<JsQuery>,
    /// Fusion algorithm.
    pub(crate) fusion: Option<FusionChoice>,
    pub(crate) limit: usize,
    pub(crate) offset: usize,
    /// Highlight request (Issue #1134).
    pub(crate) highlight: Option<JsHighlightOptions>,
    /// Late-interaction rescore of the top results (Issue #1351).
    pub(crate) rescore: Option<JsRescoreOptions>,
    /// Grouping of the results by a field's value (Issue #1297).
    pub(crate) group_by: Option<JsGroupByOptions>,
    /// How many matches to count for the response's `totalHits` (Issue
    /// #1472).
    pub(crate) track_total_hits: TrackTotalHits,
    /// The spell correction of the DSL string (Issue #1960).
    pub(crate) spell_correction: Option<SpellCorrection>,
    /// What to order the results by, instead of by score (Issue #2143).
    pub(crate) sort_by: Option<SortField>,
    /// The distance to return with each result (Issue #2143).
    pub(crate) distance: Option<DistanceFrom>,
}

pub enum FusionChoice {
    RRF(f64),
    WeightedSum(f32, f32),
}

/// Options object accepted by [`JsSearchRequest::new`].
///
/// Only the primitive fields (`queryDsl`, `limit`, `offset`) live here.
/// Polymorphic fields (lexical / filter / vector / fusion) are populated
/// after construction via the per-type `setLexicalX` / `setFilterX` /
/// `setVector*` / `setRrfFusion` / `setWeightedSumFusion` methods —
/// napi-rs cannot accept a class-instance union as an `#[napi(object)]`
/// field because the auto-generated `ValidateNapiValue` for `&T` looks
/// up the JS class constructor by the *Rust* struct name instead of the
/// JS name set via `js_name = "..."`, so any polymorphic field on a
/// napi options struct rejects every instance at runtime.
///
/// It is only read from JS (`object_to_js = false`), so that its fields
/// need no conversion back to JS.
#[napi(object, object_to_js = false)]
pub struct JsSearchRequestOptions {
    /// Optional query DSL string (e.g. `"title:hello"`). See
    /// [`JsSearchRequest::set_query_dsl`] for combining it with other queries.
    #[napi(ts_type = "string | null")]
    pub query_dsl: Option<String>,
    /// Maximum number of results (default 10), an integer from 0 to
    /// 4294967295.
    #[napi(ts_type = "number | null")]
    pub limit: Option<f64>,
    /// Pagination offset (default 0), an integer from 0 to 4294967295.
    #[napi(ts_type = "number | null")]
    pub offset: Option<f64>,
    /// Request highlighted fragments per field (Issue #1134). Plain data,
    /// so — unlike the polymorphic fields below — it lives here directly
    /// rather than behind a setter. A key it does not take is refused
    /// (Issue #1969).
    #[napi(ts_type = "JsHighlightOptions | null")]
    pub highlight: Option<Checked<JsHighlightOptions>>,
    /// Late-interaction rescore of the top results (Issue #1351). Plain
    /// data, like `highlight`.
    #[napi(ts_type = "JsRescoreOptions | null")]
    pub rescore: Option<Checked<JsRescoreOptions>>,
    /// Grouping of the results by a field's value (Issue #1297). Plain
    /// data, like `highlight`.
    #[napi(ts_type = "JsGroupByOptions | null")]
    pub group_by: Option<Checked<JsGroupByOptions>>,
    /// How many matches to count for the response's `totalHits` (Issue
    /// #1472): an integer from 0 to 4294967295 counts exactly up to it,
    /// `true` counts every match, and `false` or `null` (the default)
    /// counts nothing.
    #[napi(ts_type = "number | boolean | null")]
    pub track_total_hits: Option<Json>,
    /// Correct the spelling of the DSL string (Issue #1960), read as
    /// `Index.search`'s `spellCorrection`.
    #[napi(ts_type = "SpellCorrectionOptions | null")]
    pub spell_correction: Option<Json>,
    /// What to order the results by, instead of by score (Issue #2143).
    /// Plain data, like `highlight`.
    #[napi(ts_type = "JsSortByOptions | null")]
    pub sort_by: Option<Checked<JsSortByOptions>>,
    /// The distance to return with each result (Issue #2143). Plain data,
    /// like `highlight`.
    #[napi(ts_type = "JsDistanceFromOptions | null")]
    pub distance: Option<Checked<JsDistanceFromOptions>>,
}

impl OptionKeys for JsSearchRequestOptions {
    const NAME: Option<&'static str> = None;
    const KEYS: &'static [&'static str] = &[
        "queryDsl",
        "limit",
        "offset",
        "highlight",
        "rescore",
        "groupBy",
        "trackTotalHits",
        "spellCorrection",
        "sortBy",
        "distance",
    ];
}

#[napi]
impl JsSearchRequest {
    /// Create a new search request.
    ///
    /// Accepts an options object containing the primitive fields. Use
    /// the `setLexicalX` / `setFilterX` / `setVector*` /
    /// `setRrfFusion` / `setWeightedSumFusion` setters to attach
    /// query objects after construction.
    ///
    /// ## Example
    ///
    /// ```javascript
    /// const req = new SearchRequest({ queryDsl: "title:rust", limit: 5 });
    ///
    /// // Or build one piece at a time:
    /// const req2 = new SearchRequest({ limit: 5 });
    /// req2.setLexicalTerm(new TermQuery("title", "rust"));
    /// req2.setVectorQuery(new VectorQuery("embedding", [0.1, 0.2]));
    /// req2.setRrfFusion(new RRF(60.0));
    /// ```
    ///
    /// # Errors
    ///
    /// Throws an `ObjectExpected` error if the options, `highlight`,
    /// `rescore`, `groupBy`, `sortBy` or `distance` is not an object (Issue
    /// #1971). Throws an `InvalidArg` error if one of them has a key it does
    /// not take (Issue #1969), if `limit` or `offset` is not an integer from
    /// 0 to 4294967295 (Issue #1612), or if `trackTotalHits` is not `true`,
    /// `false`, `null` or such an integer (Issue #1472). The values of
    /// `highlight`, `rescore` and `groupBy` are checked when the request is
    /// searched. A key set to `null` is the same as one left out. Throws the
    /// error `Index.search` gives for a `spellCorrection` (Issue #1960), a
    /// `sortBy` or a `distance` (Issue #2143) it cannot read.
    #[napi(constructor)]
    pub fn new(
        #[napi(ts_arg_type = "JsSearchRequestOptions | undefined | null")] options: Option<
            Checked<JsSearchRequestOptions>,
        >,
    ) -> Result<Self> {
        const CONTEXT: &str = "SearchRequest";
        let options = match options {
            Some(options) => options.into_checked(CONTEXT)?,
            None => JsSearchRequestOptions {
                query_dsl: None,
                limit: None,
                offset: None,
                highlight: None,
                rescore: None,
                group_by: None,
                track_total_hits: None,
                spell_correction: None,
                sort_by: None,
                distance: None,
            },
        };
        let highlight = options
            .highlight
            .map(|h| h.into_checked(CONTEXT))
            .transpose()?;
        let rescore = options
            .rescore
            .map(|r| r.into_checked(CONTEXT))
            .transpose()?;
        let group_by = options
            .group_by
            .map(|g| g.into_checked(CONTEXT))
            .transpose()?;
        let (limit, offset) = limit_and_offset(CONTEXT, options.limit, options.offset)?;
        let track_total_hits = track_total_hits_param(
            CONTEXT,
            options.track_total_hits.map(Json::into_inner).as_ref(),
        )?;
        let spell_correction =
            spell_correction_from_js(CONTEXT, options.spell_correction.map(Json::into_inner))?;
        let sort_by = options
            .sort_by
            .map(|s| js_sort_by_options_to_core(s.get(CONTEXT)?, CONTEXT))
            .transpose()?;
        let distance = options
            .distance
            .map(|d| js_distance_from_options_to_core(d.get(CONTEXT)?, CONTEXT))
            .transpose()?;
        Ok(Self {
            query_dsl: options.query_dsl,
            lexical_query: None,
            vector_query: None,
            filter_query: None,
            fusion: None,
            limit,
            offset,
            highlight,
            rescore,
            group_by,
            track_total_hits,
            spell_correction,
            sort_by,
            distance,
        })
    }

    /// Set a DSL string query.
    ///
    /// It may be combined with a vector query (`setVectorQuery` /
    /// `setVectorTextQuery`), which is added to the DSL's vector part.
    /// Combining it with a `setLexicalX` query makes `searchWithRequest`
    /// throw (Issue #1372).
    #[napi]
    pub fn set_query_dsl(&mut self, dsl: String) {
        self.query_dsl = Some(dsl);
    }

    // ── Lexical query setters (one per query type) ──────────────────────
    //
    // Each takes a `&JsXxxQuery` class instance — the same pattern used
    // by `JsBooleanQuery` for the same napi-derive limitation around
    // class-ref unions described above on `JsSearchRequestOptions`.

    /// Set a [`JsTermQuery`] as the lexical clause.
    #[napi]
    pub fn set_lexical_term(&mut self, query: &JsTermQuery) {
        self.lexical_query = Some(JsQuery::TermQuery(query.clone()));
    }

    /// Set a [`JsPhraseQuery`] as the lexical clause.
    #[napi]
    pub fn set_lexical_phrase(&mut self, query: &JsPhraseQuery) {
        self.lexical_query = Some(JsQuery::PhraseQuery(query.clone()));
    }

    /// Set a [`JsFuzzyQuery`] as the lexical clause.
    #[napi]
    pub fn set_lexical_fuzzy(&mut self, query: &JsFuzzyQuery) {
        self.lexical_query = Some(JsQuery::FuzzyQuery(query.clone()));
    }

    /// Set a [`JsWildcardQuery`] as the lexical clause.
    #[napi]
    pub fn set_lexical_wildcard(&mut self, query: &JsWildcardQuery) {
        self.lexical_query = Some(JsQuery::WildcardQuery(query.clone()));
    }

    /// Set a [`JsNumericRangeQuery`] as the lexical clause.
    #[napi]
    pub fn set_lexical_numeric_range(&mut self, query: &JsNumericRangeQuery) {
        self.lexical_query = Some(JsQuery::NumericRangeQuery(query.clone()));
    }

    /// Set a [`JsDateTimeRangeQuery`] as the lexical clause.
    #[napi]
    pub fn set_lexical_date_time_range(&mut self, query: &JsDateTimeRangeQuery) {
        self.lexical_query = Some(JsQuery::DateTimeRangeQuery(query.clone()));
    }

    /// Set a [`JsGeoDistanceQuery`] as the lexical clause.
    #[napi]
    pub fn set_lexical_geo_distance(&mut self, query: &JsGeoDistanceQuery) {
        self.lexical_query = Some(JsQuery::GeoDistanceQuery(query.clone()));
    }

    /// Set a [`JsGeoBoundingBoxQuery`] as the lexical clause.
    #[napi]
    pub fn set_lexical_geo_bounding_box(&mut self, query: &JsGeoBoundingBoxQuery) {
        self.lexical_query = Some(JsQuery::GeoBoundingBoxQuery(query.clone()));
    }

    /// Set a [`JsGeoNearestQuery`] as the lexical clause.
    #[napi]
    pub fn set_lexical_geo_nearest(&mut self, query: &JsGeoNearestQuery) {
        self.lexical_query = Some(JsQuery::GeoNearestQuery(query.clone()));
    }

    /// Set a [`JsGeo3dDistanceQuery`] as the lexical clause.
    #[napi(js_name = "setLexicalGeo3dDistance")]
    pub fn set_lexical_geo3d_distance(&mut self, query: &JsGeo3dDistanceQuery) {
        self.lexical_query = Some(JsQuery::Geo3dDistanceQuery(query.clone()));
    }

    /// Set a [`JsGeo3dBoundingBoxQuery`] as the lexical clause.
    #[napi(js_name = "setLexicalGeo3dBoundingBox")]
    pub fn set_lexical_geo3d_bounding_box(&mut self, query: &JsGeo3dBoundingBoxQuery) {
        self.lexical_query = Some(JsQuery::Geo3dBoundingBoxQuery(query.clone()));
    }

    /// Set a [`JsGeo3dNearestQuery`] as the lexical clause.
    #[napi(js_name = "setLexicalGeo3dNearest")]
    pub fn set_lexical_geo3d_nearest(&mut self, query: &JsGeo3dNearestQuery) {
        self.lexical_query = Some(JsQuery::Geo3dNearestQuery(query.clone()));
    }

    /// Set a [`JsGeoPolygonQuery`] as the lexical clause.
    #[napi]
    pub fn set_lexical_geo_polygon(&mut self, query: &JsGeoPolygonQuery) {
        self.lexical_query = Some(JsQuery::GeoPolygonQuery(query.clone()));
    }

    /// Set a [`JsGeoPolylineQuery`] as the lexical clause.
    #[napi]
    pub fn set_lexical_geo_polyline(&mut self, query: &JsGeoPolylineQuery) {
        self.lexical_query = Some(JsQuery::GeoPolylineQuery(query.clone()));
    }

    /// Set a [`JsGeo3dPolylineQuery`] as the lexical clause.
    #[napi(js_name = "setLexicalGeo3dPolyline")]
    pub fn set_lexical_geo3d_polyline(&mut self, query: &JsGeo3dPolylineQuery) {
        self.lexical_query = Some(JsQuery::Geo3dPolylineQuery(query.clone()));
    }

    /// Set a [`JsGeo3dPolygonQuery`] as the lexical clause.
    #[napi(js_name = "setLexicalGeo3dPolygon")]
    pub fn set_lexical_geo3d_polygon(&mut self, query: &JsGeo3dPolygonQuery) {
        self.lexical_query = Some(JsQuery::Geo3dPolygonQuery(query.clone()));
    }

    /// Set a [`JsBooleanQuery`] as the lexical clause.
    #[napi]
    pub fn set_lexical_boolean(&mut self, query: &JsBooleanQuery) {
        self.lexical_query = Some(JsQuery::BooleanQuery(query.clone()));
    }

    /// Set a [`JsSpanQuery`] as the lexical clause.
    #[napi]
    pub fn set_lexical_span(&mut self, query: &JsSpanQuery) {
        self.lexical_query = Some(JsQuery::SpanQuery(query.clone()));
    }

    // ── Filter query setters (one per query type) ───────────────────────

    /// Set a [`JsTermQuery`] as the filter clause (applied after scoring).
    #[napi]
    pub fn set_filter_term(&mut self, query: &JsTermQuery) {
        self.filter_query = Some(JsQuery::TermQuery(query.clone()));
    }

    /// Set a [`JsPhraseQuery`] as the filter clause.
    #[napi]
    pub fn set_filter_phrase(&mut self, query: &JsPhraseQuery) {
        self.filter_query = Some(JsQuery::PhraseQuery(query.clone()));
    }

    /// Set a [`JsFuzzyQuery`] as the filter clause.
    #[napi]
    pub fn set_filter_fuzzy(&mut self, query: &JsFuzzyQuery) {
        self.filter_query = Some(JsQuery::FuzzyQuery(query.clone()));
    }

    /// Set a [`JsWildcardQuery`] as the filter clause.
    #[napi]
    pub fn set_filter_wildcard(&mut self, query: &JsWildcardQuery) {
        self.filter_query = Some(JsQuery::WildcardQuery(query.clone()));
    }

    /// Set a [`JsNumericRangeQuery`] as the filter clause.
    #[napi]
    pub fn set_filter_numeric_range(&mut self, query: &JsNumericRangeQuery) {
        self.filter_query = Some(JsQuery::NumericRangeQuery(query.clone()));
    }

    /// Set a [`JsDateTimeRangeQuery`] as the filter clause.
    #[napi]
    pub fn set_filter_date_time_range(&mut self, query: &JsDateTimeRangeQuery) {
        self.filter_query = Some(JsQuery::DateTimeRangeQuery(query.clone()));
    }

    /// Set a [`JsGeoDistanceQuery`] as the filter clause.
    #[napi]
    pub fn set_filter_geo_distance(&mut self, query: &JsGeoDistanceQuery) {
        self.filter_query = Some(JsQuery::GeoDistanceQuery(query.clone()));
    }

    /// Set a [`JsGeoBoundingBoxQuery`] as the filter clause.
    #[napi]
    pub fn set_filter_geo_bounding_box(&mut self, query: &JsGeoBoundingBoxQuery) {
        self.filter_query = Some(JsQuery::GeoBoundingBoxQuery(query.clone()));
    }

    /// Set a [`JsGeoNearestQuery`] as the filter clause.
    #[napi]
    pub fn set_filter_geo_nearest(&mut self, query: &JsGeoNearestQuery) {
        self.filter_query = Some(JsQuery::GeoNearestQuery(query.clone()));
    }

    /// Set a [`JsGeo3dDistanceQuery`] as the filter clause.
    #[napi(js_name = "setFilterGeo3dDistance")]
    pub fn set_filter_geo3d_distance(&mut self, query: &JsGeo3dDistanceQuery) {
        self.filter_query = Some(JsQuery::Geo3dDistanceQuery(query.clone()));
    }

    /// Set a [`JsGeo3dBoundingBoxQuery`] as the filter clause.
    #[napi(js_name = "setFilterGeo3dBoundingBox")]
    pub fn set_filter_geo3d_bounding_box(&mut self, query: &JsGeo3dBoundingBoxQuery) {
        self.filter_query = Some(JsQuery::Geo3dBoundingBoxQuery(query.clone()));
    }

    /// Set a [`JsGeo3dNearestQuery`] as the filter clause.
    #[napi(js_name = "setFilterGeo3dNearest")]
    pub fn set_filter_geo3d_nearest(&mut self, query: &JsGeo3dNearestQuery) {
        self.filter_query = Some(JsQuery::Geo3dNearestQuery(query.clone()));
    }

    /// Set a [`JsGeoPolygonQuery`] as the filter clause.
    #[napi]
    pub fn set_filter_geo_polygon(&mut self, query: &JsGeoPolygonQuery) {
        self.filter_query = Some(JsQuery::GeoPolygonQuery(query.clone()));
    }

    /// Set a [`JsGeoPolylineQuery`] as the filter clause.
    #[napi]
    pub fn set_filter_geo_polyline(&mut self, query: &JsGeoPolylineQuery) {
        self.filter_query = Some(JsQuery::GeoPolylineQuery(query.clone()));
    }

    /// Set a [`JsGeo3dPolylineQuery`] as the filter clause.
    #[napi(js_name = "setFilterGeo3dPolyline")]
    pub fn set_filter_geo3d_polyline(&mut self, query: &JsGeo3dPolylineQuery) {
        self.filter_query = Some(JsQuery::Geo3dPolylineQuery(query.clone()));
    }

    /// Set a [`JsGeo3dPolygonQuery`] as the filter clause.
    #[napi(js_name = "setFilterGeo3dPolygon")]
    pub fn set_filter_geo3d_polygon(&mut self, query: &JsGeo3dPolygonQuery) {
        self.filter_query = Some(JsQuery::Geo3dPolygonQuery(query.clone()));
    }

    /// Set a [`JsBooleanQuery`] as the filter clause.
    #[napi]
    pub fn set_filter_boolean(&mut self, query: &JsBooleanQuery) {
        self.filter_query = Some(JsQuery::BooleanQuery(query.clone()));
    }

    /// Set a [`JsSpanQuery`] as the filter clause.
    #[napi]
    pub fn set_filter_span(&mut self, query: &JsSpanQuery) {
        self.filter_query = Some(JsQuery::SpanQuery(query.clone()));
    }

    // ── Vector query setters ────────────────────────────────────────────

    /// Set a [`JsVectorQueryInner`] (pre-computed embedding) as the
    /// vector clause.
    #[napi]
    pub fn set_vector_query(&mut self, query: &JsVectorQueryInner) {
        self.vector_query = Some(JsVectorQuery::VectorQuery(query.clone()));
    }

    /// Set a [`JsVectorTextQuery`] (text-to-be-embedded) as the vector
    /// clause.
    #[napi]
    pub fn set_vector_text_query(&mut self, query: &JsVectorTextQuery) {
        self.vector_query = Some(JsVectorQuery::VectorTextQuery(query.clone()));
    }

    // ── Fusion algorithm setters ────────────────────────────────────────

    /// Set RRF fusion using a [`JsRRF`] instance.
    #[napi]
    pub fn set_rrf_fusion(&mut self, rrf: &JsRRF) {
        self.fusion = Some(FusionChoice::RRF(rrf.k));
    }

    /// Set weighted-sum fusion using a [`JsWeightedSum`] instance.
    #[napi]
    pub fn set_weighted_sum_fusion(&mut self, ws: &JsWeightedSum) {
        self.fusion = Some(FusionChoice::WeightedSum(
            ws.lexical_weight as f32,
            ws.vector_weight as f32,
        ));
    }
}

impl JsSearchRequest {
    /// Build the Laurus [`laurus::SearchRequest`] from this wrapper.
    pub fn build(&self) -> Result<laurus::SearchRequest> {
        let mut builder = SearchRequestBuilder::new()
            .limit(self.limit)
            .offset(self.offset)
            .track_total_hits(self.track_total_hits);

        // Fusion algorithm
        if let Some(fusion) = &self.fusion {
            match fusion {
                FusionChoice::RRF(k) => {
                    builder = builder.fusion_algorithm(FusionAlgorithm::RRF { k: *k });
                }
                FusionChoice::WeightedSum(lw, vw) => {
                    builder = builder.fusion_algorithm(FusionAlgorithm::WeightedSum {
                        lexical_weight: *lw,
                        vector_weight: *vw,
                    });
                }
            }
        }

        // Filter query
        if let Some(fq) = &self.filter_query {
            builder = builder.filter_query(extract_lexical_query(fq)?);
        }

        // Highlighting (Issue #1134). Applied before every branch below
        // returns, so it takes effect regardless of which query shape is set.
        if let Some(h) = &self.highlight {
            let options = js_highlight_options_to_core(h, "SearchRequest")?;
            builder = builder
                .highlight(options.fields)
                .highlight_config(options.config);
        }
        if let Some(rescore) = &self.rescore {
            builder = builder.rescore(js_rescore_options_to_core(rescore, "SearchRequest")?);
        }
        if let Some(group_by) = &self.group_by {
            builder = builder.group_by(js_group_by_options_to_core(group_by, "SearchRequest")?);
        }
        // Likewise; the engine refuses it for a query that is not a string
        // (Issue #1960).
        if let Some(spell_correction) = &self.spell_correction {
            builder = builder.spell_correction(spell_correction.clone());
        }
        // Likewise; the engine refuses a sort beside a vector query (Issue
        // #2143).
        if let Some(sort_by) = &self.sort_by {
            builder = builder.sort_by(sort_by.clone());
        }
        if let Some(distance) = &self.distance {
            builder = builder.distance(distance.field.clone(), distance.center);
        }

        // DSL with a lexical / vector query (Issue #1372). A DSL is searched
        // together with the vector query (the engine adds the vectors to the
        // DSL's vector part). A lexical query would be dropped, so it is
        // rejected.
        if let Some(dsl) = &self.query_dsl {
            if self.lexical_query.is_some() {
                return Err(Error::new(
                    Status::InvalidArg,
                    "a DSL query (`queryDsl`) cannot be combined with a `setLexicalX` query; \
                     write the lexical clauses in the DSL, or use `setLexicalX` without \
                     `queryDsl`",
                ));
            }
            if let Some(vq) = &self.vector_query {
                builder = builder
                    .query_dsl(dsl.clone())
                    .vector_query(vector_query_to_search_query(vq));
                return Ok(builder.build());
            }
        }

        // Explicit hybrid: lexical_query + vector_query both set
        if let (Some(lq), Some(vq)) = (&self.lexical_query, &self.vector_query) {
            builder = builder
                .lexical_query(query_to_lexical_search_query(lq)?)
                .vector_query(vector_query_to_search_query(vq));
            // Apply default RRF if no fusion specified
            if self.fusion.is_none() {
                builder = builder.fusion_algorithm(FusionAlgorithm::RRF { k: 60.0 });
            }
            return Ok(builder.build());
        }

        // Only lexical_query set
        if let Some(lq) = &self.lexical_query {
            builder = builder.lexical_query(query_to_lexical_search_query(lq)?);
            return Ok(builder.build());
        }

        // Only vector_query set
        if let Some(vq) = &self.vector_query {
            builder = builder.vector_query(vector_query_to_search_query(vq));
            return Ok(builder.build());
        }

        // DSL string
        if let Some(dsl) = &self.query_dsl {
            builder = builder.query_dsl(dsl.clone());
            return Ok(builder.build());
        }

        Ok(builder.build())
    }
}

// ---------------------------------------------------------------------------
// Helper: build a SearchRequest from index.search() arguments
// ---------------------------------------------------------------------------

/// Build a [`laurus::SearchRequest`] from a DSL string with limit/offset.
///
/// # Arguments
///
/// * `dsl` - The query DSL string.
/// * `limit` - Maximum results.
/// * `offset` - Pagination offset.
///
/// # Returns
///
/// A `SearchRequest` configured with the DSL query.
pub fn build_dsl_request(dsl: String, limit: usize, offset: usize) -> laurus::SearchRequest {
    SearchRequestBuilder::new()
        .limit(limit)
        .offset(offset)
        .query_dsl(dsl)
        .build()
}

/// Build a [`laurus::SearchRequest`] from a lexical query.
///
/// # Arguments
///
/// * `query` - The lexical query.
/// * `limit` - Maximum results.
/// * `offset` - Pagination offset.
///
/// # Returns
///
/// A `SearchRequest` configured with the lexical query.
pub fn build_lexical_request(
    query: &JsQuery,
    limit: usize,
    offset: usize,
) -> Result<laurus::SearchRequest> {
    Ok(SearchRequestBuilder::new()
        .limit(limit)
        .offset(offset)
        .lexical_query(LexicalSearchQuery::Obj(extract_lexical_query(query)?))
        .build())
}

/// Build a [`laurus::SearchRequest`] from a vector query.
///
/// # Arguments
///
/// * `query` - The vector query.
/// * `limit` - Maximum results.
/// * `offset` - Pagination offset.
///
/// # Returns
///
/// A `SearchRequest` configured with the vector query.
pub fn build_vector_request(
    query: &JsVectorQuery,
    limit: usize,
    offset: usize,
) -> laurus::SearchRequest {
    SearchRequestBuilder::new()
        .limit(limit)
        .offset(offset)
        .vector_query(vector_query_to_search_query(query))
        .build()
}
