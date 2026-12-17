//! Phrase suggestions for `Index.suggest_phrase` (Issue #2004): the
//! engine's request from the method's keyword arguments, and its response
//! as a dict of the shape the HTTP gateway's `POST /v1/suggest_phrase`
//! returns.
//!
//! The smoothing a request takes, and the `language_model` of a search's
//! `spell_correction`, are read here too, as the gateway reads them: a
//! smoothing is a dict with exactly one of the keys `stupid_backoff`,
//! `laplace` and `linear_interpolation`.

use laurus::spelling::Smoothing;
use laurus::{CollationLanguageModel, PhraseSuggestRequest, PhraseSuggestResponse};
use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::with_context;
use crate::spell_correction::type_name;
use crate::suggest::{SuggestOptions, checker_options, set_checker_settings};

/// The keys of a smoothing dict, exactly one of which is set: the HTTP
/// gateway's.
const SMOOTHING_KEYS: [&str; 3] = ["stupid_backoff", "laplace", "linear_interpolation"];

/// The lambdas of linear interpolation, all three required, as
/// Elasticsearch requires them.
const LAMBDAS: [&str; 3] = ["trigram_lambda", "bigram_lambda", "unigram_lambda"];

/// The keys of a `language_model` dict: the HTTP gateway's, the names of
/// laurus's `CollationLanguageModel` fields.
const LANGUAGE_MODEL_KEYS: [&str; 7] = [
    "field",
    "smoothing",
    "real_word_error_likelihood",
    "max_errors",
    "gram_size",
    "separator",
    "confidence",
];

/// The settings `Index.suggest_phrase` takes besides the spell checker's
/// ([`SuggestOptions`]), each `None` when left out, which keeps
/// [`PhraseSuggestRequest`]'s default.
pub struct PhraseOptions<'a, 'py> {
    pub size: Option<u32>,
    pub gram_size: Option<u32>,
    pub real_word_error_likelihood: Option<f32>,
    pub confidence: Option<f32>,
    pub max_errors: Option<f32>,
    pub separator: Option<String>,
    pub token_limit: Option<u32>,
    pub smoothing: Option<&'a Bound<'py, PyAny>>,
    pub pre_tag: Option<String>,
    pub post_tag: Option<String>,
    pub readings: Option<bool>,
}

/// The engine's request for `field`, `text`, `options` and the spell
/// checker's settings `checker`. The values are checked by the engine.
///
/// # Errors
///
/// Raises `ValueError` for a `pre_tag` without a `post_tag` or the reverse,
/// and for a `suggest_mode`, `comparator` or `string_distance` that is not
/// one of the names laurus reads; and what [`smoothing_from_py`] raises for
/// the smoothing.
pub fn phrase_suggest_request(
    field: String,
    text: String,
    options: PhraseOptions<'_, '_>,
    checker: SuggestOptions,
) -> PyResult<PhraseSuggestRequest> {
    let settings = checker_options(checker)?;
    let mut request = PhraseSuggestRequest::new(field, text);
    if let Some(size) = options.size {
        request.size = size as usize;
    }
    if let Some(gram_size) = options.gram_size {
        request.gram_size = Some(gram_size as usize);
    }
    if let Some(likelihood) = options.real_word_error_likelihood {
        request.real_word_error_likelihood = likelihood;
    }
    if let Some(confidence) = options.confidence {
        request.confidence = confidence;
    }
    if let Some(max_errors) = options.max_errors {
        request.max_errors = max_errors;
    }
    if let Some(separator) = options.separator {
        request.separator = separator;
    }
    if let Some(token_limit) = options.token_limit {
        request.token_limit = token_limit as usize;
    }
    if let Some(smoothing) = options.smoothing.filter(|value| !value.is_none()) {
        request.smoothing = smoothing_from_py(smoothing, "smoothing")?;
    }
    request.highlight = match (options.pre_tag, options.post_tag) {
        (Some(pre_tag), Some(post_tag)) => Some((pre_tag, post_tag)),
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "pre_tag and post_tag must be set together",
            ));
        }
    };
    // Issue #2019.
    if let Some(readings) = options.readings {
        request.readings = readings;
    }
    set_checker_settings!(settings, &mut request);
    Ok(request)
}

/// `value` as a dict, `path` naming it in the error.
///
/// # Errors
///
/// Raises `TypeError` if `value` is not a dict or has a key that is not a
/// `str`, and `ValueError` for a key that is not one of `keys`.
fn dict_of<'a, 'py>(
    value: &'a Bound<'py, PyAny>,
    path: &str,
    keys: &[&str],
) -> PyResult<&'a Bound<'py, PyDict>> {
    let dict = value.cast::<PyDict>().map_err(|_| {
        PyTypeError::new_err(format!("{path} must be a dict, got {}", type_name(value)))
    })?;
    for key in dict.keys() {
        let Ok(name) = key.extract::<String>() else {
            return Err(PyTypeError::new_err(format!(
                "{path}: a key must be a str, got {}",
                type_name(&key)
            )));
        };
        if !keys.contains(&name.as_str()) {
            return Err(PyValueError::new_err(format!(
                "{path}: unknown key '{name}', expected one of {}",
                keys.join(", ")
            )));
        }
    }
    Ok(dict)
}

/// The value of `key` in `dict`, `None` when the key is left out or set to
/// `None`.
///
/// # Errors
///
/// Raises the exception extracting the value raises, `TypeError` for a
/// value of another type or `OverflowError` for an int out of range, its
/// message starting with `<path>['<key>']`.
fn item<'py, T: FromPyObjectOwned<'py>>(
    dict: &Bound<'py, PyDict>,
    path: &str,
    key: &str,
) -> PyResult<Option<T>> {
    match dict.get_item(key)? {
        Some(value) if !value.is_none() => value
            .extract::<T>()
            .map(Some)
            .map_err(|e| with_context(dict.py(), e.into(), &format!("{path}['{key}']"))),
        _ => Ok(None),
    }
}

/// Read a smoothing as the HTTP gateway reads one: a dict with exactly one
/// of the keys
///
/// ```python
/// {"stupid_backoff": {"discount": 0.4}}
/// {"laplace": {"alpha": 0.5}}
/// {"linear_interpolation": {"trigram_lambda": 0.6, "bigram_lambda": 0.3, "unigram_lambda": 0.1}}
/// ```
///
/// A key set to `None` is the same as one left out. A `discount` or
/// `alpha` left out or `None` keeps its default (0.4, 0.5); the three
/// lambdas are required. The values are checked by the engine.
///
/// # Arguments
///
/// * `value` - The smoothing passed.
/// * `path` - How the errors name it: `smoothing`, or
///   `spell_correction['language_model']['smoothing']`.
///
/// # Errors
///
/// Raises, naming the key, `TypeError` if `value` or the model's value is
/// not a dict or a number is not a number, and `ValueError` for a key that
/// is not one of the model's, for neither or more than one model set, and
/// for a lambda left out.
pub fn smoothing_from_py(value: &Bound<'_, PyAny>, path: &str) -> PyResult<Smoothing> {
    let dict = dict_of(value, path, &SMOOTHING_KEYS)?;
    let mut set = Vec::new();
    for name in SMOOTHING_KEYS {
        if let Some(model) = dict.get_item(name)?.filter(|model| !model.is_none()) {
            set.push((name, model));
        }
    }
    let [(name, model)] = set.as_slice() else {
        return Err(PyValueError::new_err(format!(
            "{path} must have exactly one of 'stupid_backoff', 'laplace' and \
             'linear_interpolation'"
        )));
    };
    let model_path = format!("{path}['{name}']");
    Ok(match *name {
        "stupid_backoff" => {
            let model = dict_of(model, &model_path, &["discount"])?;
            Smoothing::StupidBackoff {
                discount: item(model, &model_path, "discount")?
                    .unwrap_or(Smoothing::DEFAULT_DISCOUNT),
            }
        }
        "laplace" => {
            let model = dict_of(model, &model_path, &["alpha"])?;
            Smoothing::Laplace {
                alpha: item(model, &model_path, "alpha")?.unwrap_or(Smoothing::DEFAULT_ALPHA),
            }
        }
        _ => {
            let model = dict_of(model, &model_path, &LAMBDAS)?;
            let lambda = |key: &str| -> PyResult<f64> {
                item(model, &model_path, key)?.ok_or_else(|| {
                    PyValueError::new_err(format!("{model_path}['{key}'] is required"))
                })
            };
            Smoothing::LinearInterpolation {
                trigram_lambda: lambda("trigram_lambda")?,
                bigram_lambda: lambda("bigram_lambda")?,
                unigram_lambda: lambda("unigram_lambda")?,
            }
        }
    })
}

/// Read a search's `spell_correction['language_model']` (Issue #2004) as
/// the HTTP gateway reads its `"language_model"`: a dict with `field` and
/// any of the keys `smoothing` (read by [`smoothing_from_py`]),
/// `real_word_error_likelihood`, `max_errors`, `gram_size` and
/// `separator`, each left out or `None` keeping the
/// [`CollationLanguageModel`] default. The values are checked by the
/// engine.
///
/// # Arguments
///
/// * `value` - The `language_model` passed.
/// * `path` - How the errors name it:
///   `spell_correction['language_model']`.
///
/// # Errors
///
/// Raises, naming the key, `TypeError` if `value` is not a dict or a value
/// is of the wrong type, `OverflowError` for a `gram_size` out of range,
/// and `ValueError` for a key it does not take or a `field` left out; and
/// what [`smoothing_from_py`] raises.
pub fn language_model_from_py(
    value: &Bound<'_, PyAny>,
    path: &str,
) -> PyResult<CollationLanguageModel> {
    let dict = dict_of(value, path, &LANGUAGE_MODEL_KEYS)?;
    let field: String = item(dict, path, "field")?
        .ok_or_else(|| PyValueError::new_err(format!("{path}['field'] is required")))?;
    let mut model = CollationLanguageModel::new(field);
    if let Some(smoothing) = dict.get_item("smoothing")?.filter(|v| !v.is_none()) {
        model.smoothing = smoothing_from_py(&smoothing, &format!("{path}['smoothing']"))?;
    }
    if let Some(likelihood) = item(dict, path, "real_word_error_likelihood")? {
        model.real_word_error_likelihood = likelihood;
    }
    model.max_errors = item(dict, path, "max_errors")?;
    model.gram_size = item::<u32>(dict, path, "gram_size")?.map(|n| n as usize);
    if let Some(separator) = item(dict, path, "separator")? {
        model.separator = separator;
    }
    // Issue #2019.
    model.confidence = item(dict, path, "confidence")?;
    Ok(model)
}

/// The engine's response as `{"suggestions": [{"text", "score",
/// "highlighted"}]}`, best first: the shape of the HTTP gateway's
/// response, with `"highlighted"` `None` when the request asked for no
/// highlight.
pub fn phrase_suggest_response_to_dict(
    py: Python,
    response: &PhraseSuggestResponse,
) -> PyResult<Py<PyAny>> {
    let suggestions = PyList::empty(py);
    for suggestion in &response.suggestions {
        let entry = PyDict::new(py);
        entry.set_item("text", &suggestion.text)?;
        entry.set_item("score", suggestion.score)?;
        entry.set_item("highlighted", suggestion.highlighted.as_deref())?;
        suggestions.append(entry)?;
    }
    let dict = PyDict::new(py);
    dict.set_item("suggestions", suggestions)?;
    Ok(dict.into_any().unbind())
}
