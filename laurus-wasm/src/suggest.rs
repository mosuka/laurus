//! Spelling suggestions for `Index.suggest` (Issue #1945): the engine's
//! request from the method's options object, and its response as an object
//! of the shape the HTTP gateway's `POST /v1/suggest` returns, with
//! camelCase keys.
//!
//! A search's `spellCorrection` (Issue #1960) takes the same settings and
//! writes its words as this response writes its tokens, through
//! `read_checker_options!`, `set_checker_settings!` and [`token_to_json`].

use laurus::{
    StringDistance, SuggestMode, SuggestRequest, SuggestResponse, SuggestWordComparator,
    TermSuggestions,
};
use wasm_bindgen::{JsCast, JsValue};

use crate::convert::{own_keys_only, reject_unknown_keys};

/// The context that starts each error of `Index.suggest`.
const CONTEXT: &str = "Index.suggest";

/// The keys of the options `Index.suggest` takes: [`SuggestOptions`]'
/// fields in camelCase, the spell checker's settings, which a search's
/// `spellCorrection` takes too (Issue #1960).
pub const KEYS: [&str; 12] = [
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
    "stringDistance",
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
    string_distance: Option<String>,
}

/// The spell checker's settings of a request, read and named: those of
/// `Index.suggest` and of a search's `spellCorrection`, which take them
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

/// Read the spell checker's settings of `$options`, a [`SuggestOptions`], a
/// `PhraseSuggestOptions` (Issue #2004) or a search's
/// `SpellCorrectionOptions`, which declare them under the same names,
/// into a `Result<CheckerOptions, JsValue>`. A count must be an integer
/// from 0 to 4294967295, as every integer parameter of this
/// binding (Issue #1612), its error naming the setting as `$prefix` and
/// its camelCase name; a mode, comparator or string distance one of the
/// names laurus reads.
macro_rules! read_checker_options {
    ($context:expr, $prefix:expr, $options:expr) => {{
        let context: &str = $context;
        let prefix: &str = $prefix;
        let options = &$options;
        let count = |name: &str, value: Option<f64>| -> Result<Option<usize>, JsValue> {
            Ok($crate::convert::optional_unsigned_param(
                context,
                &format!("{prefix}{name}"),
                value,
            )?
            .map(|n| n as usize))
        };
        (|| -> Result<$crate::suggest::CheckerOptions, JsValue> {
            Ok($crate::suggest::CheckerOptions {
                num_sug: count("numSug", options.num_sug)?,
                suggest_mode: options
                    .suggest_mode
                    .as_deref()
                    .map(|name| {
                        name.parse::<laurus::SuggestMode>()
                            .map_err($crate::errors::laurus_err)
                    })
                    .transpose()?,
                max_edits: count("maxEdits", options.max_edits)?.map(|n| n as u32),
                min_prefix: count("minPrefix", options.min_prefix)?,
                max_inspections: count("maxInspections", options.max_inspections)?,
                accuracy: options.accuracy.map(|n| n as f32),
                threshold_frequency: options.threshold_frequency.map(|n| n as f32),
                min_query_length: count("minQueryLength", options.min_query_length)?,
                max_query_length: count("maxQueryLength", options.max_query_length)?,
                max_query_frequency: options.max_query_frequency.map(|n| n as f32),
                comparator: options
                    .comparator
                    .as_deref()
                    .map(|name| {
                        name.parse::<laurus::SuggestWordComparator>()
                            .map_err($crate::errors::laurus_err)
                    })
                    .transpose()?,
                string_distance: options
                    .string_distance
                    .as_deref()
                    .map(|name| {
                        name.parse::<laurus::StringDistance>()
                            .map_err($crate::errors::laurus_err)
                    })
                    .transpose()?,
            })
        })()
    }};
}
pub(crate) use read_checker_options;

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

/// An error, its message starting with `context`.
pub fn invalid(context: &str, reason: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&format!("{context}: {reason}"))
}

/// The message of a serde-wasm-bindgen error, a JS `Error` whose `message`
/// is serde's (`invalid type: string "3", expected f64`).
pub fn serde_message(error: serde_wasm_bindgen::Error) -> String {
    let error: js_sys::Error = JsValue::from(error).unchecked_into();
    String::from(error.message())
}

/// The engine's request for `field`, `text` and `options`. The values are
/// checked by the engine. wasm-bindgen passes `undefined` and `null`
/// options as `None`, which keeps every default.
///
/// # Errors
///
/// Returns an error if `options` is not an object of the keys
/// `Index.suggest` takes with values of their types, if a count is not an
/// integer from 0 to 4294967295, or if a mode, comparator or string
/// distance is not one of the names laurus reads.
pub fn suggest_request(
    field: String,
    text: String,
    options: Option<js_sys::Object>,
) -> Result<SuggestRequest, JsValue> {
    let options: SuggestOptions = match options {
        None => SuggestOptions::default(),
        Some(object) => {
            // Issue #2016: only the object's own keys are read.
            let object = own_keys_only(&object)?;
            reject_unknown_keys(object.unchecked_ref(), &KEYS, CONTEXT, None)?;
            serde_wasm_bindgen::from_value(object)
                .map_err(|error| invalid(CONTEXT, serde_message(error)))?
        }
    };
    let settings = read_checker_options!(CONTEXT, "", options)?;
    let mut request = SuggestRequest::new(field, text);
    set_checker_settings!(settings, &mut request);
    Ok(request)
}

/// A token and its suggestions as `{field, token, startOffset, endOffset,
/// suggestions: [{word, score, freq}]}`. A token without suggestions has
/// an empty list.
pub fn token_to_json(token: TermSuggestions) -> serde_json::Value {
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
        "field": token.field,
        "token": token.token,
        "startOffset": token.start_offset,
        "endOffset": token.end_offset,
        "suggestions": suggestions,
    })
}

/// The engine's response as `{tokens: [...]}`, each token as
/// [`token_to_json`] writes it. It goes through `JSON.parse`, so that the
/// objects are plain objects rather than `Map`s.
///
/// # Errors
///
/// Returns an error if the response cannot be written as JSON.
pub fn suggest_response_to_js(response: SuggestResponse) -> Result<JsValue, JsValue> {
    let tokens: Vec<serde_json::Value> = response.tokens.into_iter().map(token_to_json).collect();
    let json = serde_json::to_string(&serde_json::json!({ "tokens": tokens }))
        .map_err(|e| JsValue::from_str(&format!("Serialization error: {e}")))?;
    js_sys::JSON::parse(&json)
}

#[cfg(test)]
mod tests {
    use wasm_bindgen_test::wasm_bindgen_test;

    use super::*;
    use crate::convert::serde_keys_testing::keys_of;

    /// The keys `Index.suggest` takes are [`SuggestOptions`]' keys (Issue
    /// #1969).
    #[wasm_bindgen_test]
    fn keys_are_the_struct_keys() {
        assert_eq!(keys_of::<SuggestOptions>(), KEYS);
    }
}
