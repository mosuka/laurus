//! Spelling suggestions for `Index.suggest` (Issue #1945): the engine's
//! request from the method's options object, and its response as an object
//! of the shape the HTTP gateway's `POST /v1/suggest` returns, with
//! camelCase keys.

use laurus::{SuggestMode, SuggestRequest, SuggestResponse, SuggestWordComparator};
use wasm_bindgen::{JsCast, JsValue};

use crate::convert::optional_unsigned_param;
use crate::errors::laurus_err;

/// The context that starts each error of `Index.suggest`.
const CONTEXT: &str = "Index.suggest";

/// The keys of the options `Index.suggest` takes: [`SuggestOptions`]'
/// fields in camelCase.
const KEYS: [&str; 11] = [
    "numSug",
    "suggestMode",
    "maxEdits",
    "minPrefix",
    "maxInspections",
    "accuracy",
    "thresholdFrequency",
    "minQueryLength",
    "maxQueryLength",
    "maxQueryFrequency",
    "comparator",
];

/// The settings `Index.suggest` takes, the settings of laurus's
/// `SuggestRequest` in camelCase. One left out, `undefined` or `null`
/// keeps its default.
///
/// It is read straight from the JS object, so that `NaN` and the
/// infinities reach the checks as they are; read through
/// [`serde_json::Value`], which cannot hold them, they became `null` and
/// so the default. serde-wasm-bindgen reads a struct by asking for its
/// declared keys only, so a key it does not declare is refused by
/// [`reject_unknown_keys`] instead of `deny_unknown_fields`.
#[derive(Default, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct SuggestOptions {
    num_sug: Option<f64>,
    suggest_mode: Option<String>,
    max_edits: Option<f64>,
    min_prefix: Option<f64>,
    max_inspections: Option<f64>,
    accuracy: Option<f64>,
    threshold_frequency: Option<f64>,
    min_query_length: Option<f64>,
    max_query_length: Option<f64>,
    max_query_frequency: Option<f64>,
    comparator: Option<String>,
}

/// An error of `Index.suggest`.
fn invalid(reason: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&format!("{CONTEXT}: {reason}"))
}

/// Refuse a key of `object` that is not one of [`KEYS`], naming it as
/// serde's `deny_unknown_fields` does, as the Node.js binding refuses it. A
/// key set to `undefined` or `null` is the same as one left out.
///
/// # Errors
///
/// Returns ``Index.suggest: unknown field `size`, expected one of
/// `numSug`, ...`` for the first unknown key.
fn reject_unknown_keys(object: &js_sys::Object) -> Result<(), JsValue> {
    for entry in js_sys::Object::entries(object).iter() {
        let entry = js_sys::Array::from(&entry);
        let value = entry.get(1);
        if value.is_undefined() || value.is_null() {
            continue;
        }
        let key = entry.get(0).as_string().unwrap_or_default();
        if !KEYS.contains(&key.as_str()) {
            let expected: Vec<String> = KEYS.iter().map(|k| format!("`{k}`")).collect();
            return Err(invalid(format!(
                "unknown field `{key}`, expected one of {}",
                expected.join(", ")
            )));
        }
    }
    Ok(())
}

/// Read a count, which must be an integer from 0 to 4294967295, as every
/// integer parameter of this binding (Issue #1612).
fn count(name: &str, value: Option<f64>) -> Result<Option<usize>, JsValue> {
    Ok(optional_unsigned_param(CONTEXT, name, value)?.map(|n| n as usize))
}

/// The engine's request for `field`, `text` and `options`. The values are
/// checked by the engine. wasm-bindgen passes `undefined` and `null`
/// options as `None`, which keeps every default.
///
/// # Errors
///
/// Returns an error if `options` is not an object of the keys
/// `Index.suggest` takes with values of their types, if a count is not an
/// integer from 0 to 4294967295, or if a mode or comparator is not one of
/// the names laurus reads.
pub fn suggest_request(
    field: String,
    text: String,
    options: Option<js_sys::Object>,
) -> Result<SuggestRequest, JsValue> {
    let options: SuggestOptions = match options {
        None => SuggestOptions::default(),
        Some(object) => {
            reject_unknown_keys(&object)?;
            // serde-wasm-bindgen's error is a JS `Error`, whose `message` is
            // serde's (`invalid type: string "3", expected f64`).
            serde_wasm_bindgen::from_value(object.into()).map_err(|error| {
                let error: js_sys::Error = JsValue::from(error).unchecked_into();
                invalid(String::from(error.message()))
            })?
        }
    };
    let mut request = SuggestRequest::new(field, text);
    if let Some(num_sug) = count("numSug", options.num_sug)? {
        request.num_sug = num_sug;
    }
    if let Some(name) = options.suggest_mode {
        request.suggest_mode = name.parse::<SuggestMode>().map_err(laurus_err)?;
    }
    if let Some(max_edits) = count("maxEdits", options.max_edits)? {
        request.max_edits = max_edits as u32;
    }
    if let Some(min_prefix) = count("minPrefix", options.min_prefix)? {
        request.min_prefix = min_prefix;
    }
    if let Some(max_inspections) = count("maxInspections", options.max_inspections)? {
        request.max_inspections = max_inspections;
    }
    if let Some(accuracy) = options.accuracy {
        request.accuracy = accuracy as f32;
    }
    if let Some(threshold_frequency) = options.threshold_frequency {
        request.threshold_frequency = threshold_frequency as f32;
    }
    if let Some(min_query_length) = count("minQueryLength", options.min_query_length)? {
        request.min_query_length = min_query_length;
    }
    if let Some(max_query_length) = count("maxQueryLength", options.max_query_length)? {
        request.max_query_length = Some(max_query_length);
    }
    if let Some(max_query_frequency) = options.max_query_frequency {
        request.max_query_frequency = max_query_frequency as f32;
    }
    if let Some(name) = options.comparator {
        request.comparator = name.parse::<SuggestWordComparator>().map_err(laurus_err)?;
    }
    Ok(request)
}

/// The engine's response as `{tokens: [{token, startOffset, endOffset,
/// suggestions: [{word, score, freq}]}]}`. A token without suggestions has
/// an empty list. It goes through `JSON.parse`, so that the objects are
/// plain objects rather than `Map`s.
///
/// # Errors
///
/// Returns an error if the response cannot be written as JSON.
pub fn suggest_response_to_js(response: SuggestResponse) -> Result<JsValue, JsValue> {
    let tokens: Vec<serde_json::Value> = response
        .tokens
        .into_iter()
        .map(|token| {
            let suggestions: Vec<serde_json::Value> = token
                .words
                .into_iter()
                .map(|word| {
                    serde_json::json!({
                        "word": word.string,
                        "score": word.score,
                        "freq": word.freq,
                    })
                })
                .collect();
            serde_json::json!({
                "token": token.token,
                "startOffset": token.start_offset,
                "endOffset": token.end_offset,
                "suggestions": suggestions,
            })
        })
        .collect();
    let json = serde_json::to_string(&serde_json::json!({ "tokens": tokens }))
        .map_err(|e| JsValue::from_str(&format!("Serialization error: {e}")))?;
    js_sys::JSON::parse(&json)
}
