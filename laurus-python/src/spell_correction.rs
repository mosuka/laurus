//! The spell correction of a search (Issue #1960): the engine's
//! [`SpellCorrection`] from a search's `spell_correction` dict, and what it
//! found as a `SpellCorrectionResult`.

use laurus::{Collation, SpellCorrection, SpellCorrectionResult, TermSuggestions};
use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::with_context;
use crate::phrase_suggest::language_model_from_py;
use crate::search::{PyTotalHits, to_py_total_hits};
use crate::suggest::{
    CheckerOptions, comparator, set_checker_settings, string_distance, suggest_mode, token_to_dict,
};

/// The keys of a `spell_correction` dict: the HTTP gateway's, the names of
/// laurus's `SpellCorrection` fields.
const KEYS: [&str; 21] = [
    "field",
    "suggest_below",
    "replace_below",
    "num_sug",
    "suggest_mode",
    "max_edits",
    "min_prefix",
    "max_inspections",
    "accuracy",
    "threshold_frequency",
    "min_query_length",
    "max_query_length",
    "max_query_frequency",
    "comparator",
    "max_collations",
    "max_collation_tries",
    "string_distance",
    "break_words",
    "combine_words",
    "language_model",
    "readings",
];

/// The value of `key` in `dict`, `None` when the key is left out or set to
/// `None`.
///
/// # Errors
///
/// Raises the exception extracting the value raises, `TypeError` for a
/// value of another type or `OverflowError` for an int out of range, its
/// message starting with `spell_correction['<key>']`.
fn get<'py, T: FromPyObjectOwned<'py>>(
    dict: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Option<T>> {
    match dict.get_item(key)? {
        Some(value) if !value.is_none() => value
            .extract::<T>()
            .map(Some)
            .map_err(|e| with_context(dict.py(), e.into(), &format!("spell_correction['{key}']"))),
        _ => Ok(None),
    }
}

/// The name at `key` in `dict`, read by `parse`, `None` when the key is
/// left out or set to `None`.
///
/// # Errors
///
/// Raises what [`get`] raises, and the `ValueError` of `parse` for a name
/// laurus does not read, its message starting with
/// `spell_correction['<key>']`.
fn get_named<T>(
    dict: &Bound<'_, PyDict>,
    key: &str,
    parse: fn(&str) -> PyResult<T>,
) -> PyResult<Option<T>> {
    get::<String>(dict, key)?
        .as_deref()
        .map(parse)
        .transpose()
        .map_err(|e| with_context(dict.py(), e, &format!("spell_correction['{key}']")))
}

/// Read a search's `spell_correction` as the HTTP gateway reads its
/// `"spell_correction"`: a dict with any of [`KEYS`], each left out or set
/// to `None` keeping the [`SpellCorrection`] default. An empty dict
/// corrects with the defaults. The values are checked by the engine.
///
/// The counts are ints from 0 to 4294967295, as `Index.suggest` reads
/// them, and `suggest_below` and `replace_below` ints from 0 to
/// `u64::MAX`. `break_words` and `combine_words` are bools (Issue #1998).
/// `language_model` is a dict read by [`language_model_from_py`] (Issue
/// #2004).
///
/// # Errors
///
/// Raises `TypeError` if `value` is not a dict or has a key that is not a
/// `str`, `ValueError` for a key it does not take, and, with the key named,
/// `TypeError` for a value of the wrong type, `OverflowError` for an int
/// out of range and `ValueError` for a `suggest_mode`, `comparator` or
/// `string_distance` that is not one of the names laurus reads.
pub fn spell_correction_from_py(value: &Bound<'_, PyAny>) -> PyResult<SpellCorrection> {
    let dict = value.cast::<PyDict>().map_err(|_| {
        PyTypeError::new_err(format!(
            "spell_correction must be a dict, got {}",
            type_name(value)
        ))
    })?;
    for key in dict.keys() {
        let Ok(name) = key.extract::<String>() else {
            return Err(PyTypeError::new_err(format!(
                "spell_correction: a key must be a str, got {}",
                type_name(&key)
            )));
        };
        if !KEYS.contains(&name.as_str()) {
            return Err(PyValueError::new_err(format!(
                "spell_correction: unknown key '{name}', expected one of {}",
                KEYS.join(", ")
            )));
        }
    }
    let settings = CheckerOptions {
        num_sug: get::<u32>(dict, "num_sug")?.map(|n| n as usize),
        suggest_mode: get_named(dict, "suggest_mode", suggest_mode)?,
        max_edits: get::<u32>(dict, "max_edits")?,
        min_prefix: get::<u32>(dict, "min_prefix")?.map(|n| n as usize),
        max_inspections: get::<u32>(dict, "max_inspections")?.map(|n| n as usize),
        accuracy: get(dict, "accuracy")?,
        threshold_frequency: get(dict, "threshold_frequency")?,
        min_query_length: get::<u32>(dict, "min_query_length")?.map(|n| n as usize),
        max_query_length: get::<u32>(dict, "max_query_length")?.map(|n| n as usize),
        max_query_frequency: get(dict, "max_query_frequency")?,
        comparator: get_named(dict, "comparator", comparator)?,
        string_distance: get_named(dict, "string_distance", string_distance)?,
    };
    let mut correction = SpellCorrection::new();
    correction.field = get(dict, "field")?;
    if let Some(suggest_below) = get(dict, "suggest_below")? {
        correction.suggest_below = suggest_below;
    }
    if let Some(replace_below) = get(dict, "replace_below")? {
        correction.replace_below = replace_below;
    }
    set_checker_settings!(settings, &mut correction);
    // Issue #1991.
    if let Some(max_collations) = get::<u32>(dict, "max_collations")? {
        correction.max_collations = max_collations as usize;
    }
    if let Some(max_collation_tries) = get::<u32>(dict, "max_collation_tries")? {
        correction.max_collation_tries = max_collation_tries as usize;
    }
    // Issue #1998.
    if let Some(break_words) = get::<bool>(dict, "break_words")? {
        correction.break_words = break_words;
    }
    if let Some(combine_words) = get::<bool>(dict, "combine_words")? {
        correction.combine_words = combine_words;
    }
    // Issue #2004.
    if let Some(model) = dict.get_item("language_model")?.filter(|v| !v.is_none()) {
        correction.language_model = Some(language_model_from_py(
            &model,
            "spell_correction['language_model']",
        )?);
    }
    // Issue #2019.
    if let Some(readings) = get::<bool>(dict, "readings")? {
        correction.readings = readings;
    }
    Ok(correction)
}

/// The name of `value`'s type, for an error.
pub(crate) fn type_name(value: &Bound<'_, PyAny>) -> String {
    value.get_type().name().map_or_else(
        |_| "an unprintable type".to_string(),
        |name| name.to_string(),
    )
}

/// What a search's spell correction found (Issue #1960), in the response's
/// `spell_correction` when the search asked for a correction.
///
/// Attributes:
///     suggestions (list[dict]): For each word of the query string that
///         was checked, in the order of the query, a dict of the shape of
///         a token of `Index.suggest`: `"field"`, `"token"`, its byte
///         offsets in the query string (`"start_offset"`, `"end_offset"`,
///         in UTF-8) and its `"suggestions"`, best first, each with
///         `"word"`, `"score"` and `"freq"`. Empty when the search found
///         enough documents not to ask.
///     collations (list[dict]): The collations that found documents, best
///         first, at most `max_collations` (Issue #1991); empty when the
///         search found enough documents not to ask, or none found any.
///         Each is a dict of `"query"`, the query string with some of its
///         words replaced; `"total_hits"`, its total as a `TotalHits`,
///         counted as `track_total_hits` asks, `None` when it asks for
///         none; and `"corrections"`, the words it replaced, each a dict of
///         `"token"`, its byte offsets in the query string
///         (`"start_offset"`, `"end_offset"`) and the `"word"` put in its
///         place.
///     replaced (bool): Whether the response's results and total are those
///         of the first collation (`replace_below`).
#[pyclass(name = "SpellCorrectionResult", frozen)]
pub struct PySpellCorrectionResult {
    suggestions: Vec<TermSuggestions>,
    collations: Vec<Collation>,
    #[pyo3(get)]
    replaced: bool,
}

#[pymethods]
impl PySpellCorrectionResult {
    #[getter]
    pub fn suggestions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for token in &self.suggestions {
            list.append(token_to_dict(py, token)?)?;
        }
        Ok(list)
    }

    #[getter]
    pub fn collations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for collation in &self.collations {
            list.append(collation_to_dict(py, collation)?)?;
        }
        Ok(list)
    }

    fn __repr__(&self) -> String {
        format!(
            "SpellCorrectionResult(suggestions={}, collations={}, replaced={})",
            self.suggestions.len(),
            self.collations.len(),
            if self.replaced { "True" } else { "False" }
        )
    }
}

/// A collation as a dict: `"query"`, `"total_hits"` (a `TotalHits` or
/// `None`) and `"corrections"` (Issue #1991).
fn collation_to_dict<'py>(py: Python<'py>, collation: &Collation) -> PyResult<Bound<'py, PyDict>> {
    let corrections = PyList::empty(py);
    for correction in &collation.corrections {
        let entry = PyDict::new(py);
        entry.set_item("token", &correction.token)?;
        entry.set_item("start_offset", correction.start_offset)?;
        entry.set_item("end_offset", correction.end_offset)?;
        entry.set_item("word", &correction.word)?;
        corrections.append(entry)?;
    }
    let dict = PyDict::new(py);
    dict.set_item("query", &collation.query)?;
    let total_hits: Option<Py<PyTotalHits>> = collation
        .total_hits
        .map(|t| to_py_total_hits(py, t))
        .transpose()?;
    dict.set_item("total_hits", total_hits)?;
    dict.set_item("corrections", corrections)?;
    Ok(dict)
}

/// Convert the engine's [`SpellCorrectionResult`] into a
/// [`PySpellCorrectionResult`].
pub fn to_py_spell_correction_result(
    py: Python,
    result: SpellCorrectionResult,
) -> PyResult<Py<PySpellCorrectionResult>> {
    Py::new(
        py,
        PySpellCorrectionResult {
            suggestions: result.suggestions,
            collations: result.collations,
            replaced: result.replaced,
        },
    )
}
