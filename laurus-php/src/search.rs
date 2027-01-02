//! PHP wrappers for search request/result and fusion algorithm types.
//!
//! Multi-word parameters are camelCase (`$lexicalQuery`, `$windowSize`), as
//! everywhere in this binding; see "Parameter names" in the crate docs.
#![allow(non_snake_case)]

use std::collections::HashMap;

use ext_php_rs::convert::FromZval;
use ext_php_rs::prelude::*;
use ext_php_rs::types::{ZendClassObject, ZendHashTable, Zval};
use ext_php_rs::zend::ce;
use laurus::vector::Vector;
use laurus::{
    DataValue, DistanceFrom, Document, FusionAlgorithm, GroupBy, HighlightConfig, HighlightOptions,
    LexicalSearchQuery, RescoreOptions, SearchRequestBuilder, SearchResult, SortField,
    SpellCorrection, SpellCorrectionResult, TotalHits, TotalHitsRelation, TrackTotalHits,
    VectorSearchQuery,
};

use crate::convert::{
    data_value_to_zval, document_to_hashtable, is_token_vector_list, php_token_vectors,
    unsigned_param,
};
use crate::query::{
    extract_lexical_query, is_vector_query, zval_to_lexical_search_query,
    zval_to_vector_search_query,
};
use crate::sort::{parse_distance_option, parse_sort_by_option};
use crate::spell_correction::{PhpSpellCorrectionResult, parse_spell_correction};

// ---------------------------------------------------------------------------
// Highlighting (Issue #1134)
// ---------------------------------------------------------------------------

/// Convert a PHP `?array $highlight` argument into [`HighlightOptions`].
///
/// Accepts either a plain list of field names (`["title", "body"]`), or an
/// associative array with a `"fields"` key plus any of the optional
/// [`HighlightConfig`] knobs: `"max_fragments"`, `"fragment_size"`,
/// `"tag"`, `"css_class"`, `"require_field_match"`, `"max_analyzed_chars"`,
/// `"return_entire_field_if_no_highlight"`. PHP has no separate list/map
/// array type, so the `"fields"` key is checked first — its presence is
/// what selects the associative form.
pub fn parse_highlight_option(
    highlight: Option<&ZendHashTable>,
) -> PhpResult<Option<HighlightOptions>> {
    highlight.map(php_array_to_highlight_options).transpose()
}

fn php_array_to_highlight_options(arr: &ZendHashTable) -> PhpResult<HighlightOptions> {
    if arr.get("fields").is_some() {
        let fields = ht_get_vec_string(arr, "fields")?.ok_or_else(|| {
            PhpException::from("highlight['fields'] must be an array of strings".to_string())
        })?;

        let mut config = HighlightConfig::new();
        if let Some(v) = ht_get_usize(arr, "max_fragments")? {
            config = config.max_fragments(v);
        }
        if let Some(v) = ht_get_usize(arr, "fragment_size")? {
            config = config.fragment_size(v);
        }
        if let Some(v) = ht_get_string_opt(arr, "tag")? {
            config = config.tag(v);
        }
        if let Some(v) = ht_get_string_opt(arr, "css_class")? {
            config = config.css_class(v);
        }
        if let Some(v) = ht_get_bool(arr, "require_field_match")? {
            config = config.require_field_match(v);
        }
        if let Some(v) = ht_get_usize(arr, "max_analyzed_chars")? {
            config.max_analyzed_chars = v;
        }
        if let Some(v) = ht_get_bool(arr, "return_entire_field_if_no_highlight")? {
            config.return_entire_field_if_no_highlight = v;
        }

        return Ok(HighlightOptions::new(fields).with_config(config));
    }

    // No "fields" key: treat the whole array as a plain list of field
    // name strings, e.g. ["title", "body"].
    let fields: Vec<String> = arr
        .values()
        .map(|zv| {
            String::from_zval(zv).ok_or_else(|| {
                PhpException::from(
                    "highlight must be a list of field names or an associative array, \
                     e.g. ['body'] or ['fields' => ['body'], 'tag' => 'em']"
                        .to_string(),
                )
            })
        })
        .collect::<PhpResult<Vec<_>>>()?;
    Ok(HighlightOptions::new(fields))
}

fn ht_get_vec_string(ht: &ZendHashTable, key: &str) -> PhpResult<Option<Vec<String>>> {
    let Some(zv) = ht.get(key) else {
        return Ok(None);
    };
    Vec::from_zval(zv)
        .map(Some)
        .ok_or_else(|| format!("'{key}' must be an array of strings").into())
}

fn ht_get_string_opt(ht: &ZendHashTable, key: &str) -> PhpResult<Option<String>> {
    let Some(zv) = ht.get(key) else {
        return Ok(None);
    };
    String::from_zval(zv)
        .map(Some)
        .ok_or_else(|| format!("'{key}' must be a string").into())
}

/// Read the highlight option `key` as a non-negative integer.
///
/// Throws `\ValueError` for a negative value (Issue #1609), and an
/// `Exception` for a value that is not an integer.
fn ht_get_usize(ht: &ZendHashTable, key: &str) -> PhpResult<Option<usize>> {
    let Some(zv) = ht.get(key) else {
        return Ok(None);
    };
    let n = i64::from_zval(zv)
        .ok_or_else(|| PhpException::from(format!("'{key}' must be an integer")))?;
    unsigned_param("highlight", key, n).map(Some)
}

fn ht_get_bool(ht: &ZendHashTable, key: &str) -> PhpResult<Option<bool>> {
    let Some(zv) = ht.get(key) else {
        return Ok(None);
    };
    bool::from_zval(zv)
        .map(Some)
        .ok_or_else(|| format!("'{key}' must be a bool").into())
}

// ---------------------------------------------------------------------------
// Fusion algorithm types
// ---------------------------------------------------------------------------

/// Reciprocal Rank Fusion — rank-based result merging for hybrid search
/// (`Laurus\RRF`).
#[php_class]
#[php(name = "Laurus\\RRF")]
#[derive(Clone)]
pub struct PhpRRF {
    pub k: f64,
}

#[php_impl]
impl PhpRRF {
    /// Create a new RRF fusion algorithm.
    ///
    /// # Arguments
    ///
    /// * `k` - RRF constant (default: 60.0). Must be finite and at least 0;
    ///   the search throws `ValueError` otherwise.
    #[php(defaults(k = 60.0))]
    pub fn __construct(k: f64) -> Self {
        Self { k }
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!("RRF(k={})", self.k)
    }
}

/// Weighted sum fusion — normalises lexical and vector scores then combines them
/// (`Laurus\WeightedSum`).
#[php_class]
#[php(name = "Laurus\\WeightedSum")]
#[derive(Clone)]
pub struct PhpWeightedSum {
    pub lexical_weight: f32,
    pub vector_weight: f32,
}

#[php_impl]
impl PhpWeightedSum {
    /// Create a new weighted sum fusion algorithm.
    ///
    /// # Arguments
    ///
    /// * `lexicalWeight` - Weight for lexical scores (default: 0.5).
    /// * `vectorWeight` - Weight for vector scores (default: 0.5).
    ///
    /// Each weight must be in `[0.0, 1.0]`, and at least one greater than 0;
    /// the search throws `ValueError` otherwise (weights are not clamped).
    #[php(defaults(lexicalWeight = 0.5, vectorWeight = 0.5))]
    pub fn __construct(lexicalWeight: f64, vectorWeight: f64) -> Self {
        Self {
            lexical_weight: lexicalWeight as f32,
            vector_weight: vectorWeight as f32,
        }
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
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
/// (`Laurus\LateInteractionRescore`).
///
/// The top `windowSize` first-stage results are reordered by their MaxSim
/// against a multi-vector field, and a rescored result's score is that
/// MaxSim.
///
/// ```php
/// $rescore = new Laurus\LateInteractionRescore("body_colbert", "how do lifetimes work");
/// $index->search("body:lifetimes", 10, 0, null, $rescore);
///
/// $rescore = new Laurus\LateInteractionRescore("tokens", [[1.0, 0.0], [0.0, 1.0]], 50);
/// ```
#[php_class]
#[php(name = "Laurus\\LateInteractionRescore")]
#[derive(Clone)]
pub struct PhpLateInteractionRescore {
    field: String,
    options: RescoreOptions,
}

#[php_impl]
impl PhpLateInteractionRescore {
    /// Create a late-interaction rescore.
    ///
    /// # Arguments
    ///
    /// * `field` - A multi-vector field.
    /// * `query` - Query text, embedded by the field's token-level embedder
    ///   (a `"candle_colbert"` one), or the query's token vectors as a list
    ///   of numeric lists.
    /// * `windowSize` - How many top results to rescore (default 100, at
    ///   most 10,000).
    ///
    /// # Errors
    ///
    /// Throws `\TypeError` if `query` is neither a string nor a list of
    /// numeric lists. The other values are checked when searching.
    pub fn __construct(field: String, query: &Zval, windowSize: Option<i64>) -> PhpResult<Self> {
        let options = if let Some(text) = query.str() {
            RescoreOptions::late_interaction_text(field.clone(), text)
        } else {
            let rows = query
                .array()
                .filter(|ht| is_token_vector_list(ht))
                .ok_or_else(|| {
                    PhpException::new(
                        "query must be a string or a list of numeric lists".to_string(),
                        0,
                        ce::type_error(),
                    )
                })?;
            RescoreOptions::late_interaction(
                field.clone(),
                php_token_vectors(rows)?
                    .into_iter()
                    .map(Vector::new)
                    .collect(),
            )
        };
        let options = match windowSize {
            // A negative window is rejected by the engine like 0.
            Some(size) => options.window_size(usize::try_from(size).unwrap_or(0)),
            None => options,
        };
        Ok(Self { field, options })
    }

    /// Return how many top results are rescored.
    pub fn get_window_size(&self) -> i64 {
        self.options.window_size as i64
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "LateInteractionRescore(field={:?}, window_size={})",
            self.field, self.options.window_size
        )
    }
}

/// Convert a PHP `$rescore` argument into [`RescoreOptions`].
///
/// # Errors
///
/// Throws `\TypeError` if `rescore` is not a `Laurus\LateInteractionRescore`.
pub fn parse_rescore_option(rescore: Option<&Zval>) -> PhpResult<Option<RescoreOptions>> {
    let Some(rescore) = rescore.filter(|zv| !zv.is_null()) else {
        return Ok(None);
    };
    <&ZendClassObject<PhpLateInteractionRescore>>::from_zval(rescore)
        .map(|obj| Some(obj.options.clone()))
        .ok_or_else(|| {
            PhpException::new(
                "rescore must be a Laurus\\LateInteractionRescore".to_string(),
                0,
                ce::type_error(),
            )
        })
}

/// Convert a PHP `$fusion` argument into a [`FusionAlgorithm`]; `null`
/// gives `None`, the default.
///
/// Anything else used to be dropped, so the search ran with the default
/// RRF (`k = 60`) instead of failing (Issue #1555).
///
/// # Errors
///
/// Throws `\TypeError` if `fusion` is neither `null`, a `Laurus\RRF` nor a
/// `Laurus\WeightedSum`.
fn parse_fusion_option(fusion: &Zval) -> PhpResult<Option<FusionAlgorithm>> {
    if fusion.is_null() {
        Ok(None)
    } else if let Some(rrf) = <&ZendClassObject<PhpRRF>>::from_zval(fusion) {
        Ok(Some(FusionAlgorithm::RRF { k: rrf.k }))
    } else if let Some(ws) = <&ZendClassObject<PhpWeightedSum>>::from_zval(fusion) {
        Ok(Some(FusionAlgorithm::WeightedSum {
            lexical_weight: ws.lexical_weight,
            vector_weight: ws.vector_weight,
        }))
    } else {
        Err(PhpException::new(
            "fusion must be a Laurus\\RRF or a Laurus\\WeightedSum".to_string(),
            0,
            ce::type_error(),
        ))
    }
}

// ---------------------------------------------------------------------------
// GroupBy (Issue #1297)
// ---------------------------------------------------------------------------

/// Group the search results by a field's value (`Laurus\GroupBy`, Issue
/// #1297).
///
/// Each result is then a group's best hit: `getGroupKey()` returns the value
/// the group shares and `getInnerHits()` the group's next best hits, up to
/// `groupSize` hits per group. `$limit` and `$offset` count groups. `field`
/// is `"_id"` — chunks added with `addDocument` share their document's
/// `_id` — or a single-valued, stored Text, Integer, Float, Boolean or
/// DateTime field.
///
/// ## Example
///
/// ```php
/// $results = $index->search("body:rust", groupBy: new Laurus\GroupBy("_id", groupSize: 3))->getResults();
/// ```
#[php_class]
#[php(name = "Laurus\\GroupBy")]
#[derive(Clone)]
pub struct PhpGroupBy {
    group_by: GroupBy,
}

#[php_impl]
impl PhpGroupBy {
    /// Create a grouping.
    ///
    /// # Arguments
    ///
    /// * `field` - The grouping field.
    /// * `groupSize` - How many hits each group keeps, the returned result
    ///   included (default 1, at most 100). The values are checked when
    ///   searching.
    pub fn __construct(field: String, groupSize: Option<i64>) -> Self {
        let group_by = GroupBy::new(field);
        Self {
            group_by: match groupSize {
                // A negative size is rejected by the engine like 0.
                Some(size) => group_by.group_size(usize::try_from(size).unwrap_or(0)),
                None => group_by,
            },
        }
    }

    /// Return the grouping field.
    pub fn get_field(&self) -> String {
        self.group_by.field.clone()
    }

    /// Return how many hits each group keeps.
    pub fn get_group_size(&self) -> i64 {
        self.group_by.group_size as i64
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "GroupBy(field={:?}, group_size={})",
            self.group_by.field, self.group_by.group_size
        )
    }
}

/// Convert a PHP `$groupBy` argument into [`GroupBy`].
///
/// # Errors
///
/// Throws `\TypeError` if `group_by` is not a `Laurus\GroupBy`.
pub fn parse_group_by_option(group_by: Option<&Zval>) -> PhpResult<Option<GroupBy>> {
    let Some(group_by) = group_by.filter(|zv| !zv.is_null()) else {
        return Ok(None);
    };
    <&ZendClassObject<PhpGroupBy>>::from_zval(group_by)
        .map(|obj| Some(obj.group_by.clone()))
        .ok_or_else(|| {
            PhpException::new(
                "groupBy must be a Laurus\\GroupBy".to_string(),
                0,
                ce::type_error(),
            )
        })
}

// ---------------------------------------------------------------------------
// SearchResult
// ---------------------------------------------------------------------------

/// A single search result (`Laurus\SearchResult`), an element of a
/// `SearchResponse`'s `getResults()` (Issue #1472).
///
/// Properties:
///   - `id` (string): External document identifier.
///   - `score` (float): Relevance score (BM25, similarity, or fused).
///   - `document` (array|null): Retrieved document fields.
///   - `highlights` (array): Highlighted fragments per field requested via
///     `$highlight`, best fragment first. Empty when highlighting was not
///     requested, the field was not a stored text field, or nothing matched.
///   - `groupKey`: With `$groupBy`, the value this result's group shares;
///     null for an ungrouped search and for a hit without a value (Issue
///     #1297).
///   - `innerHits` (array of SearchResult): With `$groupBy`, the group's
///     next best hits, in ranking order. Empty for an ungrouped search.
///   - `distance` (float|null): With a `$sortBy` that has a `center`, or with
///     `$distance`, the distance in meters of the document's closest point;
///     null otherwise and for a document without a point (Issue #2143).
#[php_class]
#[php(name = "Laurus\\SearchResult")]
pub struct PhpSearchResult {
    id: String,
    score: f32,
    /// Stores the Rust Document to avoid serialization issues.
    document: Option<Document>,
    highlights: HashMap<String, Vec<String>>,
    /// Stored as a Rust value, like `document`.
    group_key: Option<DataValue>,
    /// The engine's inner hits, converted when `getInnerHits` is called.
    inner_hits: Vec<SearchResult>,
    distance: Option<f64>,
}

#[php_impl]
impl PhpSearchResult {
    /// Return the external document identifier.
    pub fn get_id(&self) -> String {
        self.id.clone()
    }

    /// Return the relevance score.
    pub fn get_score(&self) -> f64 {
        self.score as f64
    }

    /// Return the document fields as an associative array, or null.
    pub fn get_document(&self) -> PhpResult<Zval> {
        match &self.document {
            Some(doc) => {
                let ht = document_to_hashtable(doc)?;
                let mut zv = Zval::new();
                zv.set_hashtable(ht);
                Ok(zv)
            }
            None => {
                let mut zv = Zval::new();
                zv.set_null();
                Ok(zv)
            }
        }
    }

    /// Return the highlighted fragments as an associative array of field
    /// name -> array of fragment strings.
    pub fn get_highlights(&self) -> PhpResult<HashMap<String, Vec<String>>> {
        Ok(self.highlights.clone())
    }

    /// Return the value this result's group shares, or null (Issue #1297).
    pub fn get_group_key(&self) -> PhpResult<Zval> {
        match &self.group_key {
            Some(key) => data_value_to_zval(key),
            None => {
                let mut zv = Zval::new();
                zv.set_null();
                Ok(zv)
            }
        }
    }

    /// Return the group's next best hits as an array of `SearchResult`
    /// (Issue #1297).
    pub fn get_inner_hits(&self) -> Vec<PhpSearchResult> {
        self.inner_hits
            .iter()
            .cloned()
            .map(to_php_search_result)
            .collect()
    }

    /// Return the distance in meters the search asked for, or null (Issue
    /// #2143).
    pub fn get_distance(&self) -> Option<f64> {
        self.distance
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!("SearchResult(id='{}', score={:.4})", self.id, self.score)
    }
}

/// Convert a [`SearchResult`] from the engine into a [`PhpSearchResult`].
///
/// # Arguments
///
/// * `r` - Engine search result.
///
/// # Returns
///
/// A PHP-wrapped search result.
pub fn to_php_search_result(r: SearchResult) -> PhpSearchResult {
    PhpSearchResult {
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

/// The total hit count of a search (`Laurus\TotalHits`), returned when
/// `$trackTotalHits` asks for one (Issue #1472).
///
/// Methods:
///   - `getValue()` (int): The number of matching documents counted.
///   - `getRelation()` (string): `"eq"` when the value is the number of
///     matching documents, `"gte"` when counting stopped at the threshold
///     and the value is a lower bound. What a total counts for vector,
///     hybrid and grouped searches is the engine's (`laurus/engine.md`,
///     "Total hits").
#[php_class]
#[php(name = "Laurus\\TotalHits")]
pub struct PhpTotalHits {
    value: u64,
    relation: &'static str,
}

#[php_impl]
impl PhpTotalHits {
    /// Return the number of matching documents counted. A PHP int is an
    /// `i64`, so the value stops at `PHP_INT_MAX`, which no index reaches.
    pub fn get_value(&self) -> i64 {
        i64::try_from(self.value).unwrap_or(i64::MAX)
    }

    /// Return `"eq"` or `"gte"`.
    pub fn get_relation(&self) -> String {
        self.relation.to_string()
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "TotalHits(value={}, relation='{}')",
            self.value, self.relation
        )
    }
}

impl From<TotalHits> for PhpTotalHits {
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

/// The response of `Index::search`, and of each query of
/// `Index::searchBatch` (`Laurus\SearchResponse`, Issue #1472).
///
/// Methods:
///   - `getResults()` (array of SearchResult): The page of results.
///   - `getTotalHits()` (TotalHits | null): The total hit count, when
///     `$trackTotalHits` asked for one; null otherwise.
///   - `getSpellCorrection()` (SpellCorrectionResult | null): What the
///     spell correction found, when `$spellCorrection` asked for one (Issue
///     #1960); null otherwise.
#[php_class]
#[php(name = "Laurus\\SearchResponse")]
pub struct PhpSearchResponse {
    /// The engine's results, converted when `getResults` is called, as
    /// `SearchResult::getInnerHits` converts its hits.
    results: Vec<SearchResult>,
    total_hits: Option<TotalHits>,
    /// The spell correction's result, converted when `getSpellCorrection`
    /// is called.
    spell_correction: Option<SpellCorrectionResult>,
}

#[php_impl]
impl PhpSearchResponse {
    /// Return the page of results as an array of `SearchResult`.
    pub fn get_results(&self) -> Vec<PhpSearchResult> {
        self.results
            .iter()
            .cloned()
            .map(to_php_search_result)
            .collect()
    }

    /// Return the total hit count as a `TotalHits`, or null.
    pub fn get_total_hits(&self) -> Option<PhpTotalHits> {
        self.total_hits.map(PhpTotalHits::from)
    }

    /// Return what the spell correction found as a
    /// `SpellCorrectionResult`, or null.
    pub fn get_spell_correction(&self) -> Option<PhpSpellCorrectionResult> {
        self.spell_correction
            .clone()
            .map(PhpSpellCorrectionResult::from)
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        let total_hits = self.total_hits.map_or_else(
            || "null".to_string(),
            |total| PhpTotalHits::from(total).__to_string(),
        );
        format!(
            "SearchResponse(results={}, total_hits={total_hits})",
            self.results.len()
        )
    }
}

/// Convert the engine's [`laurus::SearchResponse`] into a
/// [`PhpSearchResponse`].
pub fn to_php_search_response(response: laurus::SearchResponse) -> PhpSearchResponse {
    PhpSearchResponse {
        results: response.results,
        total_hits: response.total_hits,
        spell_correction: response.spell_correction,
    }
}

/// Read a `$trackTotalHits` argument as the HTTP gateway reads
/// `"track_total_hits"` (Issue #1472): an int from 0 up counts exactly up
/// to it, `true` counts every match, and `false` or `null` (the default)
/// counts nothing.
///
/// The value is read as it is, without PHP's type juggling: `"1000"` and
/// `1.5` are not ints. A 0 is passed on: the engine rejects it, which
/// throws `\ValueError`.
///
/// # Arguments
///
/// * `context` - The method, such as `Index::search`, which starts the
///   error message.
/// * `value` - The value passed.
///
/// # Errors
///
/// Throws `\ValueError` for a negative int, as `$limit` does (Issue #1609),
/// and `\TypeError` for a value of another type.
pub fn parse_track_total_hits_option(
    context: &str,
    value: Option<&Zval>,
) -> PhpResult<TrackTotalHits> {
    let Some(zv) = value.filter(|zv| !zv.is_null()) else {
        return Ok(TrackTotalHits::Disabled);
    };
    if let Some(flag) = zv.bool() {
        return Ok(if flag {
            TrackTotalHits::Exact
        } else {
            TrackTotalHits::Disabled
        });
    }
    match zv.long() {
        Some(n) => unsigned_param(context, "trackTotalHits", n).map(TrackTotalHits::UpTo),
        None => Err(PhpException::new(
            format!(
                "{context}: trackTotalHits must be true, false, null or an int from 0 up, \
                 got a value of type {:?}",
                zv.get_type()
            ),
            0,
            ce::type_error(),
        )),
    }
}

// ---------------------------------------------------------------------------
// SearchRequest
// ---------------------------------------------------------------------------

/// Encapsulated query representation that is Send-safe (no PHP Zvals).
enum QueryRepr {
    /// A DSL string.
    Dsl(String),
    /// A lexical query.
    Lexical(LexicalSearchQuery),
    /// A vector query.
    Vector(VectorSearchQuery),
}

/// Full-featured search request for advanced control over query, fusion, and
/// filtering (`Laurus\SearchRequest`).
#[php_class]
#[php(name = "Laurus\\SearchRequest")]
pub struct PhpSearchRequest {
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
    /// How many matches to count for the response's `getTotalHits()`
    /// (Issue #1472).
    track_total_hits: TrackTotalHits,
    /// The spell correction of the query string (Issue #1960).
    spell_correction: Option<SpellCorrection>,
    /// What to order the results by, instead of by score (Issue #2143).
    sort_by: Option<SortField>,
    /// The distance to return with each result (Issue #2143).
    distance: Option<DistanceFrom>,
}

#[php_impl]
impl PhpSearchRequest {
    /// Create a new search request.
    ///
    /// All arguments are optional, so a request can name only the ones it
    /// sets (`new SearchRequest(query: "title:rust")`). The first five used
    /// to be required, although `null` was accepted for each (Issue #1613).
    ///
    /// # Arguments
    ///
    /// * `query` - DSL string or query object (default: `null`). A DSL
    ///   string may be combined with `vectorQuery`, which is added to the
    ///   DSL's vector part; any other combination with `lexicalQuery` /
    ///   `vectorQuery` throws `ValueError` when the request is built (Issue
    ///   #1372).
    /// * `lexicalQuery` - Lexical query for hybrid search (default: `null`).
    /// * `vectorQuery` - Vector query for hybrid search (default: `null`).
    /// * `filterQuery` - Post-scoring filter query (default: `null`).
    /// * `fusion` - `RRF` or `WeightedSum` fusion algorithm (default:
    ///   `null`).
    /// * `limit` - Maximum results (default: 10).
    /// * `offset` - Pagination offset (default: 0).
    /// * `highlight` - Field list or config array for search-result
    ///   highlighting (Issue #1134).
    /// * `rescore` - `LateInteractionRescore` reordering the top results
    ///   (Issue #1351).
    /// * `groupBy` - `GroupBy` grouping the results by a field's value
    ///   (Issue #1297).
    /// * `trackTotalHits` - How many matches to count for the response's
    ///   `getTotalHits()` (Issue #1472): an int from 0 up, `true`, or
    ///   `false`/`null` (the default), read as `Index::search`'s.
    /// * `spellCorrection` - An array correcting the spelling of the query
    ///   string (Issue #1960), read as `Index::search`'s.
    /// * `sortBy` - `SortBy` ordering the results by the value of a field or
    ///   the distance of its points, instead of by score (Issue #2143).
    /// * `distance` - `DistanceFrom` returning a distance with each result
    ///   (Issue #2143).
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if `limit`, `offset` or `trackTotalHits` is
    /// negative (Issue #1609), and `\TypeError` if `fusion` is neither
    /// `null`, an `RRF` nor a `WeightedSum` (Issue #1555), or if
    /// `trackTotalHits` is not `null`, a bool or an int (Issue #1472).
    /// Throws what `Index::search` throws for a `spellCorrection` it cannot
    /// read, and `\TypeError` if `sortBy` is not a `SortBy` or `distance` not
    /// a `DistanceFrom` (Issue #2143).
    #[php(defaults(limit = 10, offset = 0))]
    #[allow(clippy::too_many_arguments)]
    pub fn __construct(
        query: Option<&Zval>,
        lexicalQuery: Option<&Zval>,
        vectorQuery: Option<&Zval>,
        filterQuery: Option<&Zval>,
        fusion: Option<&Zval>,
        limit: i64,
        offset: i64,
        highlight: Option<&ZendHashTable>,
        rescore: Option<&Zval>,
        groupBy: Option<&Zval>,
        trackTotalHits: Option<&Zval>,
        spellCorrection: Option<&Zval>,
        sortBy: Option<&Zval>,
        distance: Option<&Zval>,
    ) -> PhpResult<Self> {
        // A query or fusion left out is the same as `null` (Issue #1613).
        fn present(zv: Option<&Zval>) -> Option<&Zval> {
            zv.filter(|zv| !zv.is_null())
        }

        // Convert fusion
        let fusion_alg = match present(fusion) {
            Some(fusion) => parse_fusion_option(fusion)?,
            None => None,
        };

        // Convert filter query
        let filter = match present(filterQuery) {
            Some(filterQuery) => Some(extract_lexical_query(filterQuery)?),
            None => None,
        };

        // Convert lexical query
        let lex_q = match present(lexicalQuery) {
            Some(lexicalQuery) => Some(zval_to_lexical_search_query(lexicalQuery)?),
            None => None,
        };

        // Convert vector query
        let vec_q = match present(vectorQuery) {
            Some(vectorQuery) => Some(zval_to_vector_search_query(vectorQuery)?),
            None => None,
        };

        // Convert single query
        let q = if let Some(query) = present(query) {
            if let Some(s) = String::from_zval(query) {
                Some(QueryRepr::Dsl(s))
            } else if is_vector_query(query) {
                Some(QueryRepr::Vector(zval_to_vector_search_query(query)?))
            } else {
                Some(QueryRepr::Lexical(zval_to_lexical_search_query(query)?))
            }
        } else {
            None
        };

        let highlight = parse_highlight_option(highlight)?;
        let rescore = parse_rescore_option(rescore)?;
        let group_by = parse_group_by_option(groupBy)?;
        let track_total_hits = parse_track_total_hits_option("SearchRequest", trackTotalHits)?;
        let spell_correction = parse_spell_correction("SearchRequest", spellCorrection)?;
        let sort_by = parse_sort_by_option(sortBy)?;
        let distance = parse_distance_option(distance)?;

        Ok(Self {
            query: q,
            lexical_query: lex_q,
            vector_query: vec_q,
            filter_query: filter,
            fusion: fusion_alg,
            limit: unsigned_param("SearchRequest", "limit", limit)?,
            offset: unsigned_param("SearchRequest", "offset", offset)?,
            highlight,
            rescore,
            group_by,
            track_total_hits,
            spell_correction,
            sort_by,
            distance,
        })
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "SearchRequest(limit={}, offset={})",
            self.limit, self.offset
        )
    }
}

impl PhpSearchRequest {
    /// Build the Laurus [`laurus::SearchRequest`] from this PHP wrapper.
    pub fn build(&self) -> PhpResult<laurus::SearchRequest> {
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
                    return Err(PhpException::new(
                        "a DSL `query` cannot be combined with `lexicalQuery`; write the \
                         lexical clauses in the DSL, or pass `lexicalQuery` without `query`"
                            .to_string(),
                        0,
                        ce::value_error(),
                    ));
                }
                (QueryRepr::Lexical(_), _, _) => ("lexical", "lexicalQuery"),
                (QueryRepr::Vector(_), _, _) => ("vector", "vectorQuery"),
            };
            return Err(PhpException::new(
                format!(
                    "a {kind} query object in `query` cannot be combined with \
                     `lexicalQuery` or `vectorQuery`; pass it as `{slot}` instead"
                ),
                0,
                ce::value_error(),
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
// Helper: build a SearchRequest from `Index->search()` arguments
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
/// `Index->search($query, $limit, $offset, $highlight, $rescore)`.
///
/// `query` may be:
/// - A `string` (DSL)
/// - A `SearchRequest` (full request)
/// - Any lexical query class
/// - `VectorQuery` or `VectorTextQuery`
///
/// When `query` is a `SearchRequest`, `limit`/`offset`/`highlight`/`rescore`/
/// `groupBy`/`trackTotalHits`/`spellCorrection`/`sortBy`/`distance` are used
/// as-is from the request without overriding — same precedent as
/// `limit`/`offset` already had here before highlighting existed.
///
/// # Arguments
///
/// * `query` - PHP Zval for the query.
/// * `limit` - Maximum results.
/// * `offset` - Pagination offset.
/// * `highlight` - Already-parsed highlight options, if `$highlight` was given.
/// * `rescore` - Already-parsed rescore, if `$rescore` was given.
/// * `group_by` - Already-parsed grouping, if `$groupBy` was given.
/// * `track_total_hits` - Already-parsed `$trackTotalHits` (Issue #1472).
/// * `spell_correction` - Already-parsed `$spellCorrection`, if it was
///   given (Issue #1960).
/// * `sort_by` - Already-parsed `$sortBy`, if it was given (Issue #2143).
/// * `distance` - Already-parsed `$distance`, if it was given (Issue #2143).
///
/// # Returns
///
/// A `laurus::SearchRequest`.
#[allow(clippy::too_many_arguments)]
pub fn build_request_from_php(
    query: &Zval,
    limit: usize,
    offset: usize,
    highlight: Option<&HighlightOptions>,
    rescore: Option<&RescoreOptions>,
    group_by: Option<&GroupBy>,
    track_total_hits: TrackTotalHits,
    spell_correction: Option<&SpellCorrection>,
    sort_by: Option<&SortField>,
    distance: Option<&DistanceFrom>,
) -> PhpResult<laurus::SearchRequest> {
    // Full SearchRequest object
    if let Some(req_obj) = <&ZendClassObject<PhpSearchRequest>>::from_zval(query) {
        let req: &PhpSearchRequest = req_obj;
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
    if let Some(s) = String::from_zval(query) {
        builder = builder.query_dsl(s);
        return Ok(builder.build());
    }

    // Vector queries
    if is_vector_query(query) {
        builder = builder.vector_query(zval_to_vector_search_query(query)?);
        return Ok(builder.build());
    }

    // Lexical queries
    builder = builder.lexical_query(LexicalSearchQuery::Obj(extract_lexical_query(query)?));
    Ok(builder.build())
}
