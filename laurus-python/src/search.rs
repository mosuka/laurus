//! Python wrappers for search request/result and fusion algorithm types.

use std::collections::HashMap;

use crate::convert::{data_value_to_py, document_to_dict, py_token_vectors};
use crate::query::{
    extract_lexical_query, is_vector_query, py_to_lexical_search_query, py_to_vector_search_query,
};
use crate::sort::{PyDistanceFrom, PySortBy};
use crate::spell_correction::{
    PySpellCorrectionResult, spell_correction_from_py, to_py_spell_correction_result,
};
use laurus::vector::Vector;
use laurus::{
    FusionAlgorithm, GroupBy, HighlightConfig, HighlightOptions, LexicalSearchQuery,
    RescoreOptions, SearchRequestBuilder, SearchResult, SpellCorrection, TotalHits,
    TotalHitsRelation, TrackTotalHits,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyList, PyString};

// ---------------------------------------------------------------------------
// Highlighting (Issue #1134)
// ---------------------------------------------------------------------------

/// Convert a Python `highlight` argument into [`HighlightOptions`].
///
/// Accepts either a list of field names (`["title", "body"]`), or a dict
/// with a required `"fields"` key plus any of the optional
/// [`HighlightConfig`] knobs: `max_fragments`, `fragment_size`, `tag`,
/// `css_class`, `require_field_match`, `max_analyzed_chars`,
/// `return_entire_field_if_no_highlight`. The dict form is checked first
/// (a Python `dict`'s default iteration yields keys, which would otherwise
/// silently mis-extract as a one-element field list).
fn py_to_highlight_options(obj: &Bound<PyAny>) -> PyResult<HighlightOptions> {
    if let Ok(dict) = obj.cast::<PyDict>() {
        let fields: Vec<String> = dict
            .get_item("fields")?
            .ok_or_else(|| PyValueError::new_err("highlight dict requires a 'fields' key"))?
            .extract()?;

        let mut config = HighlightConfig::new();
        if let Some(v) = dict.get_item("max_fragments")? {
            config = config.max_fragments(v.extract()?);
        }
        if let Some(v) = dict.get_item("fragment_size")? {
            config = config.fragment_size(v.extract()?);
        }
        if let Some(v) = dict.get_item("tag")? {
            config = config.tag(v.extract()?);
        }
        if let Some(v) = dict.get_item("css_class")? {
            config = config.css_class(v.extract()?);
        }
        if let Some(v) = dict.get_item("require_field_match")? {
            config = config.require_field_match(v.extract()?);
        }
        if let Some(v) = dict.get_item("max_analyzed_chars")? {
            config.max_analyzed_chars = v.extract()?;
        }
        if let Some(v) = dict.get_item("return_entire_field_if_no_highlight")? {
            config.return_entire_field_if_no_highlight = v.extract()?;
        }

        return Ok(HighlightOptions::new(fields).with_config(config));
    }

    if let Ok(fields) = obj.extract::<Vec<String>>() {
        return Ok(HighlightOptions::new(fields));
    }

    Err(PyValueError::new_err(
        "highlight must be a list of field names or a dict, \
         e.g. ['body'] or {'fields': ['body'], 'tag': 'em'}",
    ))
}

// ---------------------------------------------------------------------------
// Fusion algorithm types
// ---------------------------------------------------------------------------

/// Reciprocal Rank Fusion — rank-based result merging for hybrid search.
///
/// Each result list adds `1 / (k + rank)`, `rank` starting at 1. `k` must be
/// finite and at least 0; the search raises `ValueError` otherwise.
///
/// ## Example
///
/// ```python
/// fusion = laurus.RRF(k=60.0)
/// ```
#[pyclass(name = "RRF", from_py_object)]
#[derive(Clone)]
pub struct PyRRF {
    pub k: f64,
}

#[pymethods]
impl PyRRF {
    #[new]
    #[pyo3(signature = (k=60.0))]
    pub fn new(k: f64) -> Self {
        Self { k }
    }
    fn __repr__(&self) -> String {
        format!("RRF(k={})", self.k)
    }
}

/// Weighted sum fusion — normalises lexical and vector scores then combines them.
///
/// Each weight must be in `[0.0, 1.0]`, and at least one greater than 0;
/// the search raises `ValueError` otherwise (weights are not clamped).
///
/// ## Example
///
/// ```python
/// fusion = laurus.WeightedSum(lexical_weight=0.3, vector_weight=0.7)
/// ```
#[pyclass(name = "WeightedSum", from_py_object)]
#[derive(Clone)]
pub struct PyWeightedSum {
    pub lexical_weight: f32,
    pub vector_weight: f32,
}

#[pymethods]
impl PyWeightedSum {
    #[new]
    #[pyo3(signature = (lexical_weight=0.5, vector_weight=0.5))]
    pub fn new(lexical_weight: f32, vector_weight: f32) -> Self {
        Self {
            lexical_weight,
            vector_weight,
        }
    }
    fn __repr__(&self) -> String {
        format!(
            "WeightedSum(lexical_weight={}, vector_weight={})",
            self.lexical_weight, self.vector_weight
        )
    }
}

/// Late-interaction (ColBERT MaxSim) rescore of the top search results
/// (Issue #1351).
///
/// The top ``window_size`` first-stage results are reordered by their
/// MaxSim against a multi-vector field, and a rescored result's score is
/// that MaxSim. ``query`` is either text, embedded by the field's
/// token-level embedder (a ``"candle_colbert"`` one), or the query's token
/// vectors as a list of float lists.
///
/// ## Example
///
/// ```python
/// rescore = laurus.LateInteractionRescore("body_colbert", "how do lifetimes work")
/// results = index.search("body:lifetimes", rescore=rescore).results
///
/// rescore = laurus.LateInteractionRescore("tokens", [[1.0, 0.0], [0.0, 1.0]], window_size=50)
/// ```
#[pyclass(name = "LateInteractionRescore", from_py_object)]
#[derive(Clone)]
pub struct PyLateInteractionRescore {
    field: String,
    options: RescoreOptions,
}

#[pymethods]
impl PyLateInteractionRescore {
    /// Args:
    ///     field: A multi-vector field.
    ///     query: Query text, or the query's token vectors.
    ///     window_size: How many top results to rescore (default 100, at
    ///         most 10,000).
    ///
    /// Raises:
    ///     TypeError: if ``query`` is neither a ``str`` nor a list of
    ///         float lists. The other values are checked when searching.
    #[new]
    #[pyo3(signature = (field, query, *, window_size=None))]
    pub fn new(field: String, query: &Bound<PyAny>, window_size: Option<usize>) -> PyResult<Self> {
        let options = if let Ok(text) = query.cast::<PyString>() {
            RescoreOptions::late_interaction_text(field.clone(), text.to_str()?)
        } else {
            let vectors = query
                .cast::<PyList>()
                .ok()
                .filter(|list| list.iter().all(|item| item.is_instance_of::<PyList>()))
                .ok_or_else(|| {
                    PyTypeError::new_err("query must be a str or a list of float lists")
                })?;
            RescoreOptions::late_interaction(
                field.clone(),
                py_token_vectors(vectors)?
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

    /// How many top results are rescored.
    #[getter]
    fn window_size(&self) -> usize {
        self.options.window_size
    }

    fn __repr__(&self) -> String {
        format!(
            "LateInteractionRescore(field={:?}, window_size={})",
            self.field, self.options.window_size
        )
    }
}

// ---------------------------------------------------------------------------
// GroupBy (Issue #1297)
// ---------------------------------------------------------------------------

/// Group the search results by a field's value (Issue #1297).
///
/// Each result is then a group's best hit: its ``group_key`` is the value
/// the group shares and its ``inner_hits`` hold the group's next best hits,
/// up to ``group_size`` hits per group. ``limit`` and ``offset`` count
/// groups. ``field`` is ``"_id"`` — chunks added with ``add_document``
/// share their document's ``_id`` — or a single-valued, stored ``Text``,
/// ``Integer``, ``Float``, ``Boolean`` or ``DateTime`` field.
///
/// ## Example
///
/// ```python
/// results = index.search("body:rust", group_by=laurus.GroupBy("_id", group_size=3)).results
/// for result in results:
///     print(result.id, [hit.score for hit in result.inner_hits])
/// ```
#[pyclass(name = "GroupBy", from_py_object)]
#[derive(Clone)]
pub struct PyGroupBy {
    group_by: GroupBy,
}

#[pymethods]
impl PyGroupBy {
    /// Args:
    ///     field: The grouping field.
    ///     group_size: How many hits each group keeps, the returned result
    ///         included (default 1, at most 100). The values are checked
    ///         when searching.
    #[new]
    #[pyo3(signature = (field, *, group_size=1))]
    pub fn new(field: String, group_size: usize) -> Self {
        Self {
            group_by: GroupBy::new(field).group_size(group_size),
        }
    }

    /// The grouping field.
    #[getter]
    fn field(&self) -> &str {
        &self.group_by.field
    }

    /// How many hits each group keeps.
    #[getter]
    fn group_size(&self) -> usize {
        self.group_by.group_size
    }

    fn __repr__(&self) -> String {
        format!(
            "GroupBy(field={:?}, group_size={})",
            self.group_by.field, self.group_by.group_size
        )
    }
}

// ---------------------------------------------------------------------------
// SearchResult
// ---------------------------------------------------------------------------

/// A single search result, an element of a [`SearchResponse`]'s `results`
/// (Issue #1472).
///
/// Attributes:
///     id (str): External document identifier.
///     score (float): Relevance score (BM25, similarity, or fused).
///     document (dict | None): Retrieved document fields, or `None` if deleted.
///     highlights (dict[str, list[str]]): Highlighted fragments per field
///         requested via `highlight=`, best fragment first. Empty when
///         highlighting was not requested, the field was not a stored text
///         field, or nothing in it matched.
///     group_key: With `group_by=`, the value this result's group shares;
///         `None` for an ungrouped search and for a hit without a value
///         (Issue #1297).
///     inner_hits (list[SearchResult]): With `group_by=`, the group's next
///         best hits, in ranking order. Each carries the same `group_key`
///         and has no inner hits of its own. Empty for an ungrouped search.
///     distance (float | None): With a `sort_by=` that has a `center`, or
///         with `distance=`, the distance in meters of the document's closest
///         point; `None` otherwise and for a document without a point (Issue
///         #2143).
#[pyclass(name = "SearchResult")]
pub struct PySearchResult {
    #[pyo3(get)]
    pub id: String,
    #[pyo3(get)]
    pub score: f32,
    #[pyo3(get)]
    pub highlights: HashMap<String, Vec<String>>,
    #[pyo3(get)]
    pub distance: Option<f64>,
    document: Option<Py<PyAny>>,
    group_key: Option<Py<PyAny>>,
    inner_hits: Vec<Py<PySearchResult>>,
}

#[pymethods]
impl PySearchResult {
    #[getter]
    pub fn document(&self, py: Python) -> Py<PyAny> {
        match &self.document {
            Some(d) => d.clone_ref(py),
            None => py.None(),
        }
    }

    #[getter]
    pub fn group_key(&self, py: Python) -> Py<PyAny> {
        match &self.group_key {
            Some(key) => key.clone_ref(py),
            None => py.None(),
        }
    }

    #[getter]
    pub fn inner_hits(&self, py: Python) -> Vec<Py<PySearchResult>> {
        self.inner_hits
            .iter()
            .map(|hit| hit.clone_ref(py))
            .collect()
    }

    fn __repr__(&self) -> String {
        format!("SearchResult(id='{}', score={:.4})", self.id, self.score)
    }
}

/// Convert a [`SearchResult`] from the engine into a [`PySearchResult`],
/// its group's inner hits included (Issue #1297).
pub fn to_py_search_result(py: Python, r: SearchResult) -> PyResult<PySearchResult> {
    let document = r
        .document
        .as_ref()
        .map(|doc| document_to_dict(py, doc))
        .transpose()?;
    let group_key = r
        .group_key
        .as_ref()
        .map(|key| data_value_to_py(py, key))
        .transpose()?;
    let inner_hits = r
        .inner_hits
        .into_iter()
        .map(|hit| Py::new(py, to_py_search_result(py, hit)?))
        .collect::<PyResult<_>>()?;
    Ok(PySearchResult {
        id: r.id,
        score: r.score,
        highlights: r.highlights,
        distance: r.distance,
        document,
        group_key,
        inner_hits,
    })
}

// ---------------------------------------------------------------------------
// SearchResponse and TotalHits (Issue #1472)
// ---------------------------------------------------------------------------

/// The total hit count of a search, returned when `track_total_hits=` asks
/// for one (Issue #1472).
///
/// Attributes:
///     value (int): The number of matching documents counted.
///     relation (str): `"eq"` when `value` is the number of matching
///         documents, `"gte"` when counting stopped at the threshold and
///         `value` is a lower bound. What a total counts for vector, hybrid
///         and grouped searches is the engine's (`laurus/engine.md`, "Total
///         hits").
#[pyclass(name = "TotalHits", frozen)]
pub struct PyTotalHits {
    #[pyo3(get)]
    pub value: u64,
    #[pyo3(get)]
    pub relation: String,
}

#[pymethods]
impl PyTotalHits {
    fn __repr__(&self) -> String {
        format!(
            "TotalHits(value={}, relation='{}')",
            self.value, self.relation
        )
    }
}

/// Write a [`TotalHitsRelation`] as the HTTP gateway, MCP and the CLI do:
/// `"eq"` for an exact total, `"gte"` for a lower bound.
fn relation_name(relation: TotalHitsRelation) -> &'static str {
    match relation {
        TotalHitsRelation::Exact => "eq",
        TotalHitsRelation::AtLeast => "gte",
    }
}

/// Convert the engine's [`TotalHits`] into a [`PyTotalHits`]: a response's
/// total, or the total of its spell correction's collation (Issue #1960).
pub fn to_py_total_hits(py: Python, total: TotalHits) -> PyResult<Py<PyTotalHits>> {
    Py::new(
        py,
        PyTotalHits {
            value: total.value,
            relation: relation_name(total.relation).to_string(),
        },
    )
}

/// The response of `Index.search`, and of each query of
/// `Index.search_batch` (Issue #1472).
///
/// Attributes:
///     results (list[SearchResult]): The page of results.
///     total_hits (TotalHits | None): The total hit count, when
///         `track_total_hits=` asked for one; `None` otherwise.
///     spell_correction (SpellCorrectionResult | None): What the spell
///         correction found, when `spell_correction=` asked for one (Issue
///         #1960); `None` otherwise.
#[pyclass(name = "SearchResponse", frozen)]
pub struct PySearchResponse {
    results: Vec<Py<PySearchResult>>,
    total_hits: Option<Py<PyTotalHits>>,
    spell_correction: Option<Py<PySpellCorrectionResult>>,
}

#[pymethods]
impl PySearchResponse {
    #[getter]
    pub fn results(&self, py: Python) -> Vec<Py<PySearchResult>> {
        self.results.iter().map(|r| r.clone_ref(py)).collect()
    }

    #[getter]
    pub fn total_hits(&self, py: Python) -> Option<Py<PyTotalHits>> {
        self.total_hits.as_ref().map(|t| t.clone_ref(py))
    }

    #[getter]
    pub fn spell_correction(&self, py: Python) -> Option<Py<PySpellCorrectionResult>> {
        self.spell_correction.as_ref().map(|c| c.clone_ref(py))
    }

    fn __repr__(&self) -> String {
        let total_hits = self.total_hits.as_ref().map_or_else(
            || "None".to_string(),
            |t| {
                let t = t.get();
                format!("TotalHits(value={}, relation='{}')", t.value, t.relation)
            },
        );
        format!(
            "SearchResponse(results={}, total_hits={total_hits})",
            self.results.len()
        )
    }
}

/// Convert the engine's [`laurus::SearchResponse`] into a
/// [`PySearchResponse`].
pub fn to_py_search_response(
    py: Python,
    response: laurus::SearchResponse,
) -> PyResult<PySearchResponse> {
    let results = response
        .results
        .into_iter()
        .map(|r| Py::new(py, to_py_search_result(py, r)?))
        .collect::<PyResult<_>>()?;
    let total_hits = response
        .total_hits
        .map(|t| to_py_total_hits(py, t))
        .transpose()?;
    let spell_correction = response
        .spell_correction
        .map(|c| to_py_spell_correction_result(py, c))
        .transpose()?;
    Ok(PySearchResponse {
        results,
        total_hits,
        spell_correction,
    })
}

/// Read a `track_total_hits=` argument as the HTTP gateway reads
/// `"track_total_hits"` (Issue #1472): an `int` from 0 up counts exactly up
/// to it, `True` counts every match, and `False` or `None` counts nothing.
///
/// `bool` is read before `int`, since `True` is an `int` in Python and would
/// otherwise count up to 1. A 0 is passed on: the engine rejects it, which
/// raises `ValueError`.
///
/// # Errors
///
/// Raises `TypeError` for a value of another type, and `ValueError` for a
/// negative `int` or one above `u64::MAX`.
pub fn track_total_hits_from_py(value: Option<&Bound<'_, PyAny>>) -> PyResult<TrackTotalHits> {
    let Some(value) = value.filter(|v| !v.is_none()) else {
        return Ok(TrackTotalHits::Disabled);
    };
    if value.is_instance_of::<PyBool>() {
        return Ok(if value.extract::<bool>()? {
            TrackTotalHits::Exact
        } else {
            TrackTotalHits::Disabled
        });
    }
    let message = || {
        let got = value
            .repr()
            .map_or_else(|_| "an unprintable value".to_string(), |r| r.to_string());
        format!(
            "track_total_hits must be True, False or an integer from 0 to {}, got {got}",
            u64::MAX
        )
    };
    if value.is_instance_of::<PyInt>() {
        return value
            .extract::<u64>()
            .map(TrackTotalHits::UpTo)
            .map_err(|_| PyValueError::new_err(message()));
    }
    Err(PyTypeError::new_err(message()))
}

// ---------------------------------------------------------------------------
// SearchRequest
// ---------------------------------------------------------------------------

/// Full-featured search request for advanced control over query, fusion, and
/// filtering.
///
/// For simple queries, prefer passing a query object or DSL string directly
/// to `Index.search()`.
///
/// ## Example — hybrid search with filter
///
/// ```python
/// request = laurus.SearchRequest(
///     vector_query=laurus.VectorTextQuery("text_vec", "type system"),
///     filter_query=laurus.TermQuery("category", "type-system"),
///     fusion=laurus.RRF(k=60.0),
///     limit=3,
/// )
/// results = index.search(request).results
/// ```
#[pyclass(name = "SearchRequest")]
pub struct PySearchRequest {
    /// A DSL string, or any single lexical/vector query object.
    /// A DSL string may be combined with `vector_query`, which is added to
    /// the DSL's vector part; any other combination with `lexical_query` /
    /// `vector_query` raises `ValueError` (Issue #1372).
    pub query: Option<Py<PyAny>>,
    /// Lexical component for explicit hybrid search.
    pub lexical_query: Option<Py<PyAny>>,
    /// Vector component for explicit hybrid search.
    pub vector_query: Option<Py<PyAny>>,
    /// Optional lexical filter query applied after scoring.
    pub filter_query: Option<Py<PyAny>>,
    /// Fusion algorithm for hybrid results, converted from the `RRF` or
    /// `WeightedSum` passed to the constructor.
    pub fusion: Option<FusionAlgorithm>,
    pub limit: usize,
    pub offset: usize,
    /// Highlight request: a list of field names, or a dict adding
    /// `HighlightConfig` knobs (Issue #1134). See `Index.search`'s
    /// `highlight` parameter for the accepted shapes.
    pub highlight: Option<Py<PyAny>>,
    /// Late-interaction rescore of the top results (Issue #1351).
    pub rescore: Option<PyLateInteractionRescore>,
    /// Grouping of the results by a field's value (Issue #1297).
    pub group_by: Option<PyGroupBy>,
    /// How many matches to count for the response's `total_hits`, read
    /// from the `track_total_hits=` passed to the constructor (Issue
    /// #1472).
    pub track_total_hits: TrackTotalHits,
    /// The spell correction of the query string, read from the
    /// `spell_correction=` dict passed to the constructor (Issue #1960).
    pub spell_correction: Option<SpellCorrection>,
    /// What to order the results by, instead of by score (Issue #2143).
    pub sort_by: Option<PySortBy>,
    /// The distance to return with each result (Issue #2143).
    pub distance: Option<PyDistanceFrom>,
}

#[pymethods]
impl PySearchRequest {
    #[new]
    #[pyo3(signature = (
        *,
        query=None,
        lexical_query=None,
        vector_query=None,
        filter_query=None,
        fusion=None,
        limit=10,
        offset=0,
        highlight=None,
        rescore=None,
        group_by=None,
        track_total_hits=None,
        spell_correction=None,
        sort_by=None,
        distance=None
    ))]
    ///
    /// # Errors
    ///
    /// Raises `TypeError` if `fusion` is neither an `RRF` nor a
    /// `WeightedSum` (Issue #1555). `None` keeps the default.
    ///
    /// Raises `TypeError` or `ValueError` if `track_total_hits` is not
    /// `True`, `False`, `None` or an integer from 0 to `u64::MAX` (Issue
    /// #1472).
    ///
    /// Raises the exception `Index.search` raises for a `spell_correction`
    /// it cannot read (Issue #1960).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        query: Option<Py<PyAny>>,
        lexical_query: Option<Py<PyAny>>,
        vector_query: Option<Py<PyAny>>,
        filter_query: Option<Py<PyAny>>,
        fusion: Option<&Bound<'_, PyAny>>,
        limit: usize,
        offset: usize,
        highlight: Option<Py<PyAny>>,
        rescore: Option<PyLateInteractionRescore>,
        group_by: Option<PyGroupBy>,
        track_total_hits: Option<&Bound<'_, PyAny>>,
        spell_correction: Option<&Bound<'_, PyAny>>,
        sort_by: Option<PySortBy>,
        distance: Option<PyDistanceFrom>,
    ) -> PyResult<Self> {
        Ok(Self {
            query,
            lexical_query,
            vector_query,
            filter_query,
            fusion: fusion.map(py_to_fusion).transpose()?,
            limit,
            offset,
            highlight,
            rescore,
            group_by,
            track_total_hits: track_total_hits_from_py(track_total_hits)?,
            spell_correction: spell_correction.map(spell_correction_from_py).transpose()?,
            sort_by,
            distance,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "SearchRequest(limit={}, offset={})",
            self.limit, self.offset
        )
    }
}

/// Convert the `fusion` passed to `SearchRequest` into a
/// [`FusionAlgorithm`].
///
/// Anything else used to be dropped, so the search ran with the default
/// RRF (`k = 60`) instead of failing (Issue #1555).
///
/// # Errors
///
/// Raises `TypeError` unless `obj` is an `RRF` or a `WeightedSum`.
fn py_to_fusion(obj: &Bound<'_, PyAny>) -> PyResult<FusionAlgorithm> {
    if let Ok(rrf) = obj.extract::<PyRef<PyRRF>>() {
        Ok(FusionAlgorithm::RRF { k: rrf.k })
    } else if let Ok(ws) = obj.extract::<PyRef<PyWeightedSum>>() {
        Ok(FusionAlgorithm::WeightedSum {
            lexical_weight: ws.lexical_weight,
            vector_weight: ws.vector_weight,
        })
    } else {
        Err(PyTypeError::new_err(
            "fusion must be a laurus.RRF or a laurus.WeightedSum",
        ))
    }
}

impl PySearchRequest {
    /// Build the Laurus [`laurus::SearchRequest`] from this Python wrapper.
    pub fn build(&self, py: Python) -> PyResult<laurus::SearchRequest> {
        let mut builder = SearchRequestBuilder::new()
            .limit(self.limit)
            .offset(self.offset);

        // ── Fusion algorithm ──────────────────────────────────────────────
        if let Some(fusion) = self.fusion {
            builder = builder.fusion_algorithm(fusion);
        }

        // ── Filter query ──────────────────────────────────────────────────
        if let Some(fq) = &self.filter_query {
            let fq_obj: &Bound<'_, PyAny> = fq.bind(py);
            builder = builder.filter_query(extract_lexical_query(py, fq_obj)?);
        }

        // ── Highlighting (Issue #1134) ──────────────────────────────────────
        // Applied before every branch below returns, so it takes effect
        // regardless of which query shape (`query`, `lexical_query` +
        // `vector_query`, or either alone) is set.
        if let Some(h) = &self.highlight {
            let h_obj: &Bound<'_, PyAny> = h.bind(py);
            let options = py_to_highlight_options(h_obj)?;
            builder = builder
                .highlight(options.fields)
                .highlight_config(options.config);
        }

        // ── Rescore (Issue #1351) ───────────────────────────────────────────
        // Also before the branches below, for the same reason.
        if let Some(rescore) = &self.rescore {
            builder = builder.rescore(rescore.options.clone());
        }

        // ── Grouping (Issue #1297) ──────────────────────────────────────────
        // Likewise.
        if let Some(group_by) = &self.group_by {
            builder = builder.group_by(group_by.group_by.clone());
        }

        // ── Total hit count (Issue #1472) ───────────────────────────────────
        // Likewise.
        builder = builder.track_total_hits(self.track_total_hits);

        // ── Spell correction (Issue #1960) ──────────────────────────────────
        // Likewise; the engine refuses it for a query that is not a string.
        if let Some(spell_correction) = &self.spell_correction {
            builder = builder.spell_correction(spell_correction.clone());
        }

        // ── Sorting and distances (Issue #2143) ─────────────────────────────
        // Likewise; the engine refuses a sort beside a vector query.
        builder = sorted_and_measured(builder, self.sort_by.as_ref(), self.distance.as_ref());

        // ── `query` with `lexical_query` / `vector_query` (Issue #1372) ───
        // A DSL string is searched together with `vector_query` (the
        // engine adds the vectors to the DSL's vector part). Any other
        // combination would drop `query`, so it is rejected.
        if let Some(q) = &self.query
            && (self.lexical_query.is_some() || self.vector_query.is_some())
        {
            let qobj: &Bound<'_, PyAny> = q.bind(py);
            let (kind, slot) = match (
                qobj.extract::<String>(),
                &self.lexical_query,
                &self.vector_query,
            ) {
                (Ok(dsl), None, Some(vq)) => {
                    let vq_obj: &Bound<'_, PyAny> = vq.bind(py);
                    builder = builder
                        .query_dsl(dsl)
                        .vector_query(py_to_vector_search_query(vq_obj)?);
                    return Ok(builder.build());
                }
                (Ok(_), _, _) => {
                    return Err(PyValueError::new_err(
                        "a DSL `query` cannot be combined with `lexical_query`; write the \
                         lexical clauses in the DSL, or pass `lexical_query` without `query`",
                    ));
                }
                (Err(_), _, _) if is_vector_query(qobj) => ("vector", "vector_query"),
                (Err(_), _, _) => ("lexical", "lexical_query"),
            };
            return Err(PyValueError::new_err(format!(
                "a {kind} query object in `query` cannot be combined with \
                 `lexical_query` or `vector_query`; pass it as `{slot}` instead"
            )));
        }

        // ── Explicit hybrid: lexical_query + vector_query both set ────────
        if let (Some(lq), Some(vq)) = (&self.lexical_query, &self.vector_query) {
            let lq_obj: &Bound<'_, PyAny> = lq.bind(py);
            let vq_obj: &Bound<'_, PyAny> = vq.bind(py);
            builder = builder
                .lexical_query(py_to_lexical_search_query(py, lq_obj)?)
                .vector_query(py_to_vector_search_query(vq_obj)?);
            // Apply default RRF if no fusion specified
            if self.fusion.is_none() {
                builder = builder.fusion_algorithm(FusionAlgorithm::RRF { k: 60.0 });
            }
            return Ok(builder.build());
        }

        // ── Only lexical_query set ────────────────────────────────────────
        if let Some(lq) = &self.lexical_query {
            let lq_obj: &Bound<'_, PyAny> = lq.bind(py);
            builder = builder.lexical_query(py_to_lexical_search_query(py, lq_obj)?);
            return Ok(builder.build());
        }

        // ── Only vector_query set ─────────────────────────────────────────
        if let Some(vq) = &self.vector_query {
            let vq_obj: &Bound<'_, PyAny> = vq.bind(py);
            builder = builder.vector_query(py_to_vector_search_query(vq_obj)?);
            return Ok(builder.build());
        }

        // ── Single `query` field: DSL string, lexical, or vector ──────────
        if let Some(q) = &self.query {
            let qobj: &Bound<'_, PyAny> = q.bind(py);
            if let Ok(s) = qobj.extract::<String>() {
                builder = builder.query_dsl(s);
            } else if is_vector_query(qobj) {
                builder = builder.vector_query(py_to_vector_search_query(qobj)?);
            } else {
                builder = builder.lexical_query(py_to_lexical_search_query(py, qobj)?);
            }
        }

        Ok(builder.build())
    }
}

// ---------------------------------------------------------------------------
// Helper: build a SearchRequest from `index.search()` arguments
// ---------------------------------------------------------------------------

/// Set what `builder` sorts by and the distance it returns, if any (Issue
/// #2143).
fn sorted_and_measured(
    mut builder: SearchRequestBuilder,
    sort_by: Option<&PySortBy>,
    distance: Option<&PyDistanceFrom>,
) -> SearchRequestBuilder {
    if let Some(sort_by) = sort_by {
        builder = builder.sort_by(sort_by.to_core());
    }
    if let Some(PyDistanceFrom { distance }) = distance {
        builder = builder.distance(distance.field.clone(), distance.center);
    }
    builder
}

/// Build a [`laurus::SearchRequest`] from the arguments passed to
/// `Index.search(query, limit, offset, highlight)`.
///
/// `query` may be:
/// - A `str` (DSL)
/// - A `PySearchRequest` (full request)
/// - Any lexical query class (`TermQuery`, `BooleanQuery`, …)
/// - `VectorQuery` or `VectorTextQuery`
/// - A `PyRRF` / `PyWeightedSum` are not valid here
///
/// When `query` is a `PySearchRequest`, `limit`/`offset`/`highlight`/
/// `rescore`/`group_by`/`track_total_hits`/`spell_correction`/`sort_by`/
/// `distance` are used as-is from the request without overriding — same
/// precedent as `limit`/`offset` already had here before highlighting
/// existed.
#[allow(clippy::too_many_arguments)]
pub fn build_request_from_py(
    py: Python,
    query: &Bound<PyAny>,
    limit: usize,
    offset: usize,
    highlight: Option<&Bound<PyAny>>,
    rescore: Option<&PyLateInteractionRescore>,
    group_by: Option<&PyGroupBy>,
    track_total_hits: TrackTotalHits,
    spell_correction: Option<&SpellCorrection>,
    sort_by: Option<&PySortBy>,
    distance: Option<&PyDistanceFrom>,
) -> PyResult<laurus::SearchRequest> {
    // Full SearchRequest object — use limit/offset as-is without overriding.
    if let Ok(req) = query.extract::<PyRef<PySearchRequest>>() {
        return req.build(py);
    }

    let mut builder = SearchRequestBuilder::new()
        .limit(limit)
        .offset(offset)
        .track_total_hits(track_total_hits);

    if let Some(h) = highlight {
        let options = py_to_highlight_options(h)?;
        builder = builder
            .highlight(options.fields)
            .highlight_config(options.config);
    }
    if let Some(rescore) = rescore {
        builder = builder.rescore(rescore.options.clone());
    }
    if let Some(group_by) = group_by {
        builder = builder.group_by(group_by.group_by.clone());
    }
    if let Some(spell_correction) = spell_correction {
        builder = builder.spell_correction(spell_correction.clone());
    }
    builder = sorted_and_measured(builder, sort_by, distance);

    // DSL string
    if let Ok(s) = query.extract::<String>() {
        builder = builder.query_dsl(s);
        return Ok(builder.build());
    }

    // Vector queries
    if is_vector_query(query) {
        builder = builder.vector_query(py_to_vector_search_query(query)?);
        return Ok(builder.build());
    }

    // Lexical queries
    builder = builder.lexical_query(LexicalSearchQuery::Obj(extract_lexical_query(py, query)?));
    Ok(builder.build())
}
