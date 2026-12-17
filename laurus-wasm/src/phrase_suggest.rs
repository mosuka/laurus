//! Phrase suggestions for `Index.suggestPhrase` (Issue #2004): the engine's
//! request from the method's options object, and its response as an object
//! of the shape the HTTP gateway's `POST /v1/suggest_phrase` returns, with
//! camelCase keys.
//!
//! The smoothing a request takes, and the `languageModel` of a search's
//! `spellCorrection`, are read here too, as the gateway reads them with the
//! keys in camelCase: a smoothing is an object with exactly one of the keys
//! `stupidBackoff`, `laplace` and `linearInterpolation`.

use laurus::spelling::Smoothing;
use laurus::{CollationLanguageModel, PhraseSuggestRequest, PhraseSuggestResponse};
use wasm_bindgen::{JsCast, JsValue};

use crate::convert::{optional_unsigned_param, own_keys_only, reject_unknown_keys};
use crate::suggest::{
    KEYS as SETTINGS, invalid, read_checker_options, serde_message, set_checker_settings,
};

/// The context that starts each error of `Index.suggestPhrase`.
const CONTEXT: &str = "Index.suggestPhrase";

/// The keys of the options `Index.suggestPhrase` takes besides the spell
/// checker's settings: [`PhraseSuggestOptions`]' own fields in camelCase.
const OWN_KEYS: [&str; 11] = [
    "size",
    "gramSize",
    "realWordErrorLikelihood",
    "confidence",
    "maxErrors",
    "separator",
    "tokenLimit",
    "smoothing",
    "preTag",
    "postTag",
    "readings",
];

/// The keys of a smoothing object, exactly one of which is set: the HTTP
/// gateway's, in camelCase.
const SMOOTHING_KEYS: [&str; 3] = ["stupidBackoff", "laplace", "linearInterpolation"];

/// The lambdas of linear interpolation, all three required, as
/// Elasticsearch requires them.
const LAMBDAS: [&str; 3] = ["trigramLambda", "bigramLambda", "unigramLambda"];

/// The keys of a `languageModel` object: [`LanguageModelOptions`]' fields
/// in camelCase.
const LANGUAGE_MODEL_KEYS: [&str; 7] = [
    "field",
    "smoothing",
    "realWordErrorLikelihood",
    "maxErrors",
    "gramSize",
    "separator",
    "confidence",
];

/// The settings `Index.suggestPhrase` takes, the settings of laurus's
/// `PhraseSuggestRequest` in camelCase. One left out, `undefined` or
/// `null` keeps its default.
///
/// It is read straight from the JS object, as `Index.suggest`'s options
/// are, so that `NaN` reaches the checks; a key it does not declare is
/// refused by [`reject_unknown_keys`]. The smoothing is kept as the JS
/// value, for [`smoothing_from_js`].
#[derive(Default, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct PhraseSuggestOptions {
    size: Option<f64>,
    gram_size: Option<f64>,
    real_word_error_likelihood: Option<f64>,
    confidence: Option<f64>,
    max_errors: Option<f64>,
    separator: Option<String>,
    token_limit: Option<f64>,
    #[serde(default, with = "serde_wasm_bindgen::preserve")]
    smoothing: JsValue,
    pre_tag: Option<String>,
    post_tag: Option<String>,
    readings: Option<bool>,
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

/// The language model of a search's spell correction (Issue #2004), the
/// fields of laurus's `CollationLanguageModel` in camelCase, read as
/// [`PhraseSuggestOptions`] is.
#[derive(Default, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct LanguageModelOptions {
    field: Option<String>,
    #[serde(default, with = "serde_wasm_bindgen::preserve")]
    smoothing: JsValue,
    real_word_error_likelihood: Option<f64>,
    max_errors: Option<f64>,
    gram_size: Option<f64>,
    separator: Option<String>,
    confidence: Option<f64>,
}

/// Whether `value` is left out: `undefined` or `null`.
fn is_left_out(value: &JsValue) -> bool {
    value.is_undefined() || value.is_null()
}

/// `value` as an object whose keys are among `keys`, `path` naming it in
/// the errors.
///
/// # Errors
///
/// Returns an error if `value` is not an object, and what
/// [`reject_unknown_keys`] returns for a key that is not one of `keys`.
fn object_of(
    context: &str,
    value: &JsValue,
    path: &str,
    keys: &[&str],
) -> Result<js_sys::Object, JsValue> {
    if !value.is_object() {
        return Err(invalid(
            context,
            format!(
                "{path} must be an object, got {}",
                value.js_typeof().as_string().unwrap_or_default()
            ),
        ));
    }
    let object: js_sys::Object = value.clone().into();
    reject_unknown_keys(&object, keys, context, Some(path))?;
    Ok(object)
}

/// The value of `key` in `object`, `None` when it is `undefined` or `null`
/// or not `object`'s own property: a key its prototype has is not set, as
/// the unknown keys are read from `Object.entries`.
fn property(object: &js_sys::Object, key: &str) -> Result<Option<JsValue>, JsValue> {
    let key = JsValue::from_str(key);
    if !js_sys::Object::has_own(object, &key) {
        return Ok(None);
    }
    let value = js_sys::Reflect::get(object, &key)?;
    Ok((!is_left_out(&value)).then_some(value))
}

/// Read a smoothing as the HTTP gateway reads one, with the keys in
/// camelCase: an object with exactly one of
///
/// ```javascript
/// { stupidBackoff: { discount: 0.4 } }
/// { laplace: { alpha: 0.5 } }
/// { linearInterpolation: { trigramLambda: 0.6, bigramLambda: 0.3, unigramLambda: 0.1 } }
/// ```
///
/// A key set to `undefined` or `null` is the same as one left out. A
/// `discount` or `alpha` left out keeps its default (0.4, 0.5); the three
/// lambdas are required. The values are checked by the engine, `NaN`
/// included.
///
/// # Arguments
///
/// * `context` - The method, such as `Index.suggestPhrase`, which starts
///   each error.
/// * `value` - The smoothing passed, not `undefined` or `null`.
/// * `path` - How the errors name it: `smoothing`, or
///   `spellCorrection.languageModel.smoothing`.
///
/// # Errors
///
/// Returns an error naming the key if `value` or the model's value is not
/// an object, for a key that is not one of the model's, for neither or
/// more than one model set, for a number that is not a number, and for a
/// lambda left out.
pub fn smoothing_from_js(context: &str, value: &JsValue, path: &str) -> Result<Smoothing, JsValue> {
    let object = object_of(context, value, path, &SMOOTHING_KEYS)?;
    let mut set = Vec::new();
    for name in SMOOTHING_KEYS {
        if let Some(model) = property(&object, name)? {
            set.push((name, model));
        }
    }
    let [(name, model)] = set.as_slice() else {
        return Err(invalid(
            context,
            format!(
                "{path} must have exactly one of `stupidBackoff`, `laplace` and \
                 `linearInterpolation`"
            ),
        ));
    };
    let model_path = format!("{path}.{name}");
    let number = |model: &js_sys::Object, key: &str| -> Result<Option<f64>, JsValue> {
        property(model, key)?
            .map(|value| {
                value.as_f64().ok_or_else(|| {
                    invalid(
                        context,
                        format!(
                            "{model_path}.{key} must be a number, got {}",
                            value.js_typeof().as_string().unwrap_or_default()
                        ),
                    )
                })
            })
            .transpose()
    };
    Ok(match *name {
        "stupidBackoff" => {
            let model = object_of(context, model, &model_path, &["discount"])?;
            Smoothing::StupidBackoff {
                discount: number(&model, "discount")?.unwrap_or(Smoothing::DEFAULT_DISCOUNT),
            }
        }
        "laplace" => {
            let model = object_of(context, model, &model_path, &["alpha"])?;
            Smoothing::Laplace {
                alpha: number(&model, "alpha")?.unwrap_or(Smoothing::DEFAULT_ALPHA),
            }
        }
        _ => {
            let model = object_of(context, model, &model_path, &LAMBDAS)?;
            let lambda = |key: &str| -> Result<f64, JsValue> {
                number(&model, key)?
                    .ok_or_else(|| invalid(context, format!("{model_path}.{key} is required")))
            };
            Smoothing::LinearInterpolation {
                trigram_lambda: lambda("trigramLambda")?,
                bigram_lambda: lambda("bigramLambda")?,
                unigram_lambda: lambda("unigramLambda")?,
            }
        }
    })
}

/// Read a search's `spellCorrection.languageModel` (Issue #2004) as the
/// HTTP gateway reads its `"language_model"`, with the keys in camelCase:
/// `{ field, smoothing?, realWordErrorLikelihood?, maxErrors?, gramSize?,
/// separator? }`, `field` required, the smoothing read by
/// [`smoothing_from_js`]. A key set to `undefined` or `null` is the same as
/// one left out. The values are checked by the engine.
///
/// # Arguments
///
/// * `context` - The method, such as `Index.search`, which starts each
///   error.
/// * `value` - The `languageModel` passed; `undefined` or `null` is none.
///
/// # Errors
///
/// Returns an error if `value` is not an object, for a key it does not
/// take, a value of the wrong type, a `field` left out, or a `gramSize`
/// that is not an integer from 0 to 4294967295 (named as
/// `spellCorrection.languageModel.gramSize`); and what
/// [`smoothing_from_js`] returns.
pub fn language_model_from_js(
    context: &str,
    value: &JsValue,
) -> Result<Option<CollationLanguageModel>, JsValue> {
    const PATH: &str = "spellCorrection.languageModel";
    if is_left_out(value) {
        return Ok(None);
    }
    // Issue #2016: only the object's own keys are read.
    let value = own_keys_only(value)?;
    let object = object_of(context, &value, PATH, &LANGUAGE_MODEL_KEYS)?;
    let options: LanguageModelOptions = serde_wasm_bindgen::from_value(object.into())
        .map_err(|error| invalid(context, format!("{PATH}: {}", serde_message(error))))?;
    let field = options
        .field
        .ok_or_else(|| invalid(context, format!("{PATH}.field is required")))?;
    let mut model = CollationLanguageModel::new(field);
    if !is_left_out(&options.smoothing) {
        model.smoothing =
            smoothing_from_js(context, &options.smoothing, &format!("{PATH}.smoothing"))?;
    }
    if let Some(likelihood) = options.real_word_error_likelihood {
        model.real_word_error_likelihood = likelihood as f32;
    }
    model.max_errors = options.max_errors.map(|n| n as f32);
    model.gram_size =
        optional_unsigned_param(context, &format!("{PATH}.gramSize"), options.gram_size)?
            .map(|n| n as usize);
    if let Some(separator) = options.separator {
        model.separator = separator;
    }
    // Issue #2019.
    model.confidence = options.confidence.map(|n| n as f32);
    Ok(Some(model))
}

/// The engine's request for `field`, `text` and `options`. The values are
/// checked by the engine. wasm-bindgen passes `undefined` and `null`
/// options as `None`, which keeps every default.
///
/// # Errors
///
/// Returns an error if `options` is not an object of the keys
/// `Index.suggestPhrase` takes with values of their types, if a count is
/// not an integer from 0 to 4294967295, if a mode, comparator or string
/// distance is not one of the names laurus reads, or for a `preTag`
/// without a `postTag` or the reverse; and what [`smoothing_from_js`]
/// returns.
pub fn phrase_suggest_request(
    field: String,
    text: String,
    options: Option<js_sys::Object>,
) -> Result<PhraseSuggestRequest, JsValue> {
    let options: PhraseSuggestOptions = match options {
        None => PhraseSuggestOptions::default(),
        Some(object) => {
            let keys: Vec<&str> = OWN_KEYS.iter().chain(SETTINGS.iter()).copied().collect();
            // Issue #2016: only the object's own keys are read.
            let object = own_keys_only(&object)?;
            reject_unknown_keys(object.unchecked_ref(), &keys, CONTEXT, None)?;
            serde_wasm_bindgen::from_value(object)
                .map_err(|error| invalid(CONTEXT, serde_message(error)))?
        }
    };
    let settings = read_checker_options!(CONTEXT, "", options)?;
    let count = |name: &str, value: Option<f64>| -> Result<Option<usize>, JsValue> {
        Ok(optional_unsigned_param(CONTEXT, name, value)?.map(|n| n as usize))
    };
    let mut request = PhraseSuggestRequest::new(field, text);
    if let Some(size) = count("size", options.size)? {
        request.size = size;
    }
    if let Some(gram_size) = count("gramSize", options.gram_size)? {
        request.gram_size = Some(gram_size);
    }
    if let Some(likelihood) = options.real_word_error_likelihood {
        request.real_word_error_likelihood = likelihood as f32;
    }
    if let Some(confidence) = options.confidence {
        request.confidence = confidence as f32;
    }
    if let Some(max_errors) = options.max_errors {
        request.max_errors = max_errors as f32;
    }
    if let Some(separator) = options.separator {
        request.separator = separator;
    }
    if let Some(token_limit) = count("tokenLimit", options.token_limit)? {
        request.token_limit = token_limit;
    }
    if !is_left_out(&options.smoothing) {
        request.smoothing = smoothing_from_js(CONTEXT, &options.smoothing, "smoothing")?;
    }
    request.highlight = match (options.pre_tag, options.post_tag) {
        (Some(pre_tag), Some(post_tag)) => Some((pre_tag, post_tag)),
        (None, None) => None,
        _ => {
            return Err(invalid(CONTEXT, "preTag and postTag must be set together"));
        }
    };
    // Issue #2019.
    if let Some(readings) = options.readings {
        request.readings = readings;
    }
    set_checker_settings!(settings, &mut request);
    Ok(request)
}

/// The engine's response as `{ suggestions: [{ text, score, highlighted }] }`,
/// best first, `highlighted` only when the request asked for a highlight.
/// It goes through `JSON.parse`, so that the objects are plain objects
/// rather than `Map`s.
///
/// # Errors
///
/// Returns an error if the response cannot be written as JSON.
pub fn phrase_suggest_response_to_js(response: PhraseSuggestResponse) -> Result<JsValue, JsValue> {
    let suggestions: Vec<serde_json::Value> = response
        .suggestions
        .into_iter()
        .map(|suggestion| {
            let mut json = serde_json::json!({
                "text": suggestion.text,
                "score": suggestion.score,
            });
            if let Some(highlighted) = suggestion.highlighted {
                json["highlighted"] = serde_json::json!(highlighted);
            }
            json
        })
        .collect();
    let json = serde_json::to_string(&serde_json::json!({ "suggestions": suggestions }))
        .map_err(|e| JsValue::from_str(&format!("Serialization error: {e}")))?;
    js_sys::JSON::parse(&json)
}

#[cfg(test)]
mod tests {
    use wasm_bindgen_test::wasm_bindgen_test;

    use super::*;
    use crate::convert::serde_keys_testing::keys_of;

    /// The keys `Index.suggestPhrase` takes are [`PhraseSuggestOptions`]'
    /// keys, and those of a `languageModel` are [`LanguageModelOptions`]'.
    #[wasm_bindgen_test]
    fn keys_are_the_struct_keys() {
        let keys: Vec<&str> = OWN_KEYS.iter().chain(SETTINGS.iter()).copied().collect();
        assert_eq!(keys_of::<PhraseSuggestOptions>(), keys);
        assert_eq!(keys_of::<LanguageModelOptions>(), LANGUAGE_MODEL_KEYS);
    }
}
