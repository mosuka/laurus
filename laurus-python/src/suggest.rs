//! Spelling suggestions for `Index.suggest` (Issue #1945): the engine's
//! request from the method's keyword arguments, and its response as a dict
//! of the shape the HTTP gateway's `POST /v1/suggest` returns.
//!
//! A search's `spell_correction` (Issue #1960) takes the same settings and
//! writes its words as this response writes its tokens, through
//! [`CheckerOptions`], `set_checker_settings!` and [`token_to_dict`];
//! `Index.suggest_phrase` (Issue #2004) takes them through
//! [`checker_options`].

use laurus::{
    StringDistance, SuggestMode, SuggestRequest, SuggestResponse, SuggestWordComparator,
    TermSuggestions,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::laurus_err;

/// The settings `Index.suggest` takes, each `None` when left out, which
/// keeps [`SuggestRequest`]'s default.
pub struct SuggestOptions {
    pub num_sug: Option<u32>,
    pub suggest_mode: Option<String>,
    pub max_edits: Option<u32>,
    pub min_prefix: Option<u32>,
    pub max_inspections: Option<u32>,
    pub accuracy: Option<f32>,
    pub threshold_frequency: Option<f32>,
    pub min_query_length: Option<u32>,
    pub max_query_length: Option<u32>,
    pub max_query_frequency: Option<f32>,
    pub comparator: Option<String>,
    pub string_distance: Option<String>,
}

/// The spell checker's settings of a request, read and named: those of
/// `Index.suggest` and of a search's `spell_correction`, which take them
/// under the same names (Issue #1960). Each is `None` when left out, which
/// keeps the default of the request it is set on.
#[derive(Default)]
pub struct CheckerOptions {
    pub num_sug: Option<usize>,
    pub suggest_mode: Option<SuggestMode>,
    pub max_edits: Option<u32>,
    pub min_prefix: Option<usize>,
    pub max_inspections: Option<usize>,
    pub accuracy: Option<f32>,
    pub threshold_frequency: Option<f32>,
    pub min_query_length: Option<usize>,
    pub max_query_length: Option<usize>,
    pub max_query_frequency: Option<f32>,
    pub comparator: Option<SuggestWordComparator>,
    pub string_distance: Option<StringDistance>,
}

/// Set each setting a [`CheckerOptions`] holds on a [`SuggestRequest`], a
/// [`laurus::PhraseSuggestRequest`] (Issue #2004) or a
/// [`laurus::SpellCorrection`], which have the spell checker's settings
/// under the same names and types, so that one list serves them all.
macro_rules! set_checker_settings {
    ($options:expr, $target:expr) => {{
        let options: $crate::suggest::CheckerOptions = $options;
        let target = $target;
        if let Some(num_sug) = options.num_sug {
            target.num_sug = num_sug;
        }
        if let Some(suggest_mode) = options.suggest_mode {
            target.suggest_mode = suggest_mode;
        }
        if let Some(max_edits) = options.max_edits {
            target.max_edits = max_edits;
        }
        if let Some(min_prefix) = options.min_prefix {
            target.min_prefix = min_prefix;
        }
        if let Some(max_inspections) = options.max_inspections {
            target.max_inspections = max_inspections;
        }
        if let Some(accuracy) = options.accuracy {
            target.accuracy = accuracy;
        }
        if let Some(threshold_frequency) = options.threshold_frequency {
            target.threshold_frequency = threshold_frequency;
        }
        if let Some(min_query_length) = options.min_query_length {
            target.min_query_length = min_query_length;
        }
        if let Some(max_query_length) = options.max_query_length {
            target.max_query_length = Some(max_query_length);
        }
        if let Some(max_query_frequency) = options.max_query_frequency {
            target.max_query_frequency = max_query_frequency;
        }
        if let Some(comparator) = options.comparator {
            target.comparator = comparator;
        }
        if let Some(string_distance) = options.string_distance {
            target.string_distance = string_distance;
        }
    }};
}
pub(crate) use set_checker_settings;

/// A mode name, as laurus reads it (in any ASCII case).
///
/// # Errors
///
/// Raises `ValueError` for a name laurus does not read.
pub fn suggest_mode(name: &str) -> PyResult<SuggestMode> {
    name.parse::<SuggestMode>().map_err(laurus_err)
}

/// A comparator name, as laurus reads it (in any ASCII case).
///
/// # Errors
///
/// Raises `ValueError` for a name laurus does not read.
pub fn comparator(name: &str) -> PyResult<SuggestWordComparator> {
    name.parse::<SuggestWordComparator>().map_err(laurus_err)
}

/// A string distance name, as laurus reads it (in any ASCII case; Issue
/// #1994).
///
/// # Errors
///
/// Raises `ValueError` for a name laurus does not read.
pub fn string_distance(name: &str) -> PyResult<StringDistance> {
    name.parse::<StringDistance>().map_err(laurus_err)
}

/// The engine's request for `field`, `text` and `options`. The values are
/// checked by the engine.
///
/// # Errors
///
/// Raises `ValueError` for a `suggest_mode`, `comparator` or
/// `string_distance` that is not one of the names laurus reads (in any
/// ASCII case).
pub fn suggest_request(
    field: String,
    text: String,
    options: SuggestOptions,
) -> PyResult<SuggestRequest> {
    let settings = checker_options(options)?;
    let mut request = SuggestRequest::new(field, text);
    set_checker_settings!(settings, &mut request);
    Ok(request)
}

/// The spell checker's settings of `options`, the keyword arguments of
/// `Index.suggest` and of `Index.suggest_phrase` (Issue #2004), which take
/// them under the same names.
///
/// # Errors
///
/// Raises `ValueError` for a `suggest_mode`, `comparator` or
/// `string_distance` that is not one of the names laurus reads (in any
/// ASCII case).
pub fn checker_options(options: SuggestOptions) -> PyResult<CheckerOptions> {
    Ok(CheckerOptions {
        num_sug: options.num_sug.map(|n| n as usize),
        suggest_mode: options
            .suggest_mode
            .as_deref()
            .map(suggest_mode)
            .transpose()?,
        max_edits: options.max_edits,
        min_prefix: options.min_prefix.map(|n| n as usize),
        max_inspections: options.max_inspections.map(|n| n as usize),
        accuracy: options.accuracy,
        threshold_frequency: options.threshold_frequency,
        min_query_length: options.min_query_length.map(|n| n as usize),
        max_query_length: options.max_query_length.map(|n| n as usize),
        max_query_frequency: options.max_query_frequency,
        comparator: options.comparator.as_deref().map(comparator).transpose()?,
        string_distance: options
            .string_distance
            .as_deref()
            .map(string_distance)
            .transpose()?,
    })
}

/// A token and its suggestions as `{"field", "token", "start_offset",
/// "end_offset", "suggestions": [{"word", "score", "freq"}]}`, the shape of
/// a token of the HTTP gateway's suggest response. A token without
/// suggestions has an empty list.
pub fn token_to_dict<'py>(
    py: Python<'py>,
    token: &TermSuggestions,
) -> PyResult<Bound<'py, PyDict>> {
    let suggestions = PyList::empty(py);
    for word in &token.words {
        let suggestion = PyDict::new(py);
        suggestion.set_item("word", &word.string)?;
        suggestion.set_item("score", word.score)?;
        suggestion.set_item("freq", word.freq)?;
        suggestions.append(suggestion)?;
    }
    let entry = PyDict::new(py);
    entry.set_item("field", &token.field)?;
    entry.set_item("token", &token.token)?;
    entry.set_item("start_offset", token.start_offset)?;
    entry.set_item("end_offset", token.end_offset)?;
    entry.set_item("suggestions", suggestions)?;
    Ok(entry)
}

/// The engine's response as `{"tokens": [...]}`, each token as
/// [`token_to_dict`] writes it: the shape of the HTTP gateway's response.
pub fn suggest_response_to_dict(py: Python, response: &SuggestResponse) -> PyResult<Py<PyAny>> {
    let tokens = PyList::empty(py);
    for token in &response.tokens {
        tokens.append(token_to_dict(py, token)?)?;
    }
    let dict = PyDict::new(py);
    dict.set_item("tokens", tokens)?;
    Ok(dict.into_any().unbind())
}
