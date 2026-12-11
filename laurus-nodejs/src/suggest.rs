//! Spelling suggestions for `Index.suggest` (Issue #1945): the engine's
//! request from the method's options object, and its response as objects
//! of the shape the HTTP gateway's `POST /v1/suggest` returns, with
//! camelCase keys.

use laurus::{SuggestMode, SuggestRequest, SuggestResponse, SuggestWordComparator};
use napi::Status;
use napi_derive::napi;
use serde_json::Value;

use crate::convert::optional_unsigned_param;
use crate::errors::laurus_err;

/// The context that starts each error of `Index.suggest`.
const CONTEXT: &str = "Index.suggest";

/// The settings `Index.suggest` takes, the settings of laurus's
/// `SuggestRequest` in camelCase. One left out, `undefined` or `null`
/// keeps its default.
///
/// The object is read as JSON with serde, not by napi-rs, so that a key it
/// does not declare is an error: napi-rs reads an object by asking for its
/// declared keys only, and would drop a misspelled one.
#[napi(object)]
#[derive(Default, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SuggestOptions {
    /// The most suggestions per token, 1 or more (default 5).
    pub num_sug: Option<f64>,
    /// When a token gets suggestions: `when_not_in_index` (the default;
    /// only a token no document holds), `more_popular` (only words more
    /// documents hold than hold the token) or `always`, in any ASCII case.
    #[napi(ts_type = "'when_not_in_index' | 'more_popular' | 'always'")]
    pub suggest_mode: Option<String>,
    /// The most edits between a suggestion and the token, 1 or 2 (default
    /// 2).
    pub max_edits: Option<f64>,
    /// How many leading code points a suggestion shares with the token
    /// (default 1).
    pub min_prefix: Option<f64>,
    /// How many candidates are kept for each suggestion asked for, 1 or
    /// more (default 5).
    pub max_inspections: Option<f64>,
    /// The least score of a suggestion, `1 - edits / length` (default 0.5).
    pub accuracy: Option<f64>,
    /// How many documents a suggestion must be in: from 1 up, a whole
    /// number it must be in more than; below 1, a fraction of the
    /// documents (default 0).
    pub threshold_frequency: Option<f64>,
    /// The shortest token, in code points, that gets suggestions (default
    /// 4).
    pub min_query_length: Option<f64>,
    /// The longest token, in code points, that gets suggestions, at least
    /// `minQueryLength` (no limit by default).
    pub max_query_length: Option<f64>,
    /// The most documents that can hold a token that gets suggestions:
    /// from 1 up, a whole number; below 1, a fraction of the documents
    /// (default 0.01).
    pub max_query_frequency: Option<f64>,
    /// The order of the suggestions: `noisy_channel` (the default; by
    /// `ln(freq + 1) + edits × ln 0.003`, Issue #1944), `score` (by score,
    /// then document frequency, Lucene's default) or `frequency` (by
    /// document frequency, then score), in any ASCII case.
    #[napi(ts_type = "'noisy_channel' | 'score' | 'frequency'")]
    pub comparator: Option<String>,
}

/// A suggested correction.
#[napi(object)]
pub struct JsSuggestion {
    /// The suggested word, a term of the field.
    pub word: String,
    /// `1 - edits / length`, the length being the shorter of the token and
    /// the word in code points.
    pub score: f64,
    /// How many documents hold the word, deleted ones included until a
    /// merge removes them.
    pub freq: f64,
}

/// A token of the text and its suggestions.
#[napi(object)]
pub struct JsTokenSuggestions {
    /// The token, as analyzed.
    pub token: String,
    /// The token's start byte offset in the text, in UTF-8.
    pub start_offset: f64,
    /// The token's end byte offset in the text, in UTF-8.
    pub end_offset: f64,
    /// The suggestions, best first; empty if the token has none.
    pub suggestions: Vec<JsSuggestion>,
}

/// The suggestions for a text.
#[napi(object)]
pub struct JsSuggestResponse {
    /// One entry per token, in the order the analyzer gives them.
    pub tokens: Vec<JsTokenSuggestions>,
}

/// An `InvalidArg` error of `Index.suggest`.
fn invalid(reason: impl std::fmt::Display) -> napi::Error {
    napi::Error::new(Status::InvalidArg, format!("{CONTEXT}: {reason}"))
}

/// Read a count, which must be an integer from 0 to 4294967295, as every
/// integer parameter of this binding (Issue #1612).
fn count(name: &str, value: Option<f64>) -> napi::Result<Option<usize>> {
    Ok(optional_unsigned_param(CONTEXT, name, value)?.map(|n| n as usize))
}

/// The engine's request for `field`, `text` and `options`. The values are
/// checked by the engine. napi-rs passes `undefined` and `null` options as
/// `None`, which keeps every default.
///
/// # Errors
///
/// Returns an `InvalidArg` error if `options` is not an object of
/// [`SuggestOptions`]' keys with values of their types, if a count is not
/// an integer from 0 to 4294967295, or if a mode or comparator is not one
/// of the names laurus reads.
pub fn suggest_request(
    field: String,
    text: String,
    options: Option<Value>,
) -> napi::Result<SuggestRequest> {
    let options: SuggestOptions = match options {
        None => SuggestOptions::default(),
        Some(mut value) => {
            // A key set to `null` is the same as one left out, also a key
            // the method does not take, as for the HTTP gateway (Issue
            // #1706) and the WASM binding; `deny_unknown_fields` would
            // refuse it. napi-rs already leaves out a key set to
            // `undefined`.
            if let Value::Object(entries) = &mut value {
                entries.retain(|_, entry| !entry.is_null());
            }
            serde_json::from_value(value).map_err(invalid)?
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
/// an empty list.
pub fn to_js_suggest_response(response: SuggestResponse) -> JsSuggestResponse {
    JsSuggestResponse {
        tokens: response
            .tokens
            .into_iter()
            .map(|token| JsTokenSuggestions {
                token: token.token,
                start_offset: token.start_offset as f64,
                end_offset: token.end_offset as f64,
                suggestions: token
                    .words
                    .into_iter()
                    .map(|word| JsSuggestion {
                        word: word.string,
                        score: f64::from(word.score),
                        freq: word.freq as f64,
                    })
                    .collect(),
            })
            .collect(),
    }
}
