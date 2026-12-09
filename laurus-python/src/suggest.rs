//! Spelling suggestions for `Index.suggest` (Issue #1945): the engine's
//! request from the method's keyword arguments, and its response as a dict
//! of the shape the HTTP gateway's `POST /v1/suggest` returns.

use laurus::{SuggestMode, SuggestRequest, SuggestResponse, SuggestWordComparator};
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
}

/// The engine's request for `field`, `text` and `options`. The values are
/// checked by the engine.
///
/// # Errors
///
/// Raises `ValueError` for a `suggest_mode` or `comparator` that is not one
/// of the names laurus reads (in any ASCII case).
pub fn suggest_request(
    field: String,
    text: String,
    options: SuggestOptions,
) -> PyResult<SuggestRequest> {
    let mut request = SuggestRequest::new(field, text);
    if let Some(num_sug) = options.num_sug {
        request.num_sug = num_sug as usize;
    }
    if let Some(name) = options.suggest_mode {
        request.suggest_mode = name.parse::<SuggestMode>().map_err(laurus_err)?;
    }
    if let Some(max_edits) = options.max_edits {
        request.max_edits = max_edits;
    }
    if let Some(min_prefix) = options.min_prefix {
        request.min_prefix = min_prefix as usize;
    }
    if let Some(max_inspections) = options.max_inspections {
        request.max_inspections = max_inspections as usize;
    }
    if let Some(accuracy) = options.accuracy {
        request.accuracy = accuracy;
    }
    if let Some(threshold_frequency) = options.threshold_frequency {
        request.threshold_frequency = threshold_frequency;
    }
    if let Some(min_query_length) = options.min_query_length {
        request.min_query_length = min_query_length as usize;
    }
    if let Some(max_query_length) = options.max_query_length {
        request.max_query_length = Some(max_query_length as usize);
    }
    if let Some(max_query_frequency) = options.max_query_frequency {
        request.max_query_frequency = max_query_frequency;
    }
    if let Some(name) = options.comparator {
        request.comparator = name.parse::<SuggestWordComparator>().map_err(laurus_err)?;
    }
    Ok(request)
}

/// The engine's response as `{"tokens": [{"token", "start_offset",
/// "end_offset", "suggestions": [{"word", "score", "freq"}]}]}`, the shape
/// of the HTTP gateway's response. A token without suggestions has an
/// empty list.
pub fn suggest_response_to_dict(py: Python, response: &SuggestResponse) -> PyResult<Py<PyAny>> {
    let tokens = PyList::empty(py);
    for token in &response.tokens {
        let suggestions = PyList::empty(py);
        for word in &token.words {
            let suggestion = PyDict::new(py);
            suggestion.set_item("word", &word.string)?;
            suggestion.set_item("score", word.score)?;
            suggestion.set_item("freq", word.freq)?;
            suggestions.append(suggestion)?;
        }
        let entry = PyDict::new(py);
        entry.set_item("token", &token.token)?;
        entry.set_item("start_offset", token.start_offset)?;
        entry.set_item("end_offset", token.end_offset)?;
        entry.set_item("suggestions", suggestions)?;
        tokens.append(entry)?;
    }
    let dict = PyDict::new(py);
    dict.set_item("tokens", tokens)?;
    Ok(dict.into_any().unbind())
}
