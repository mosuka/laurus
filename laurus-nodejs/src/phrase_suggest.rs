//! Phrase suggestions for `Index.suggestPhrase` (Issue #2004): the engine's
//! request from the method's options object, and its response as objects of
//! the shape the HTTP gateway's `POST /v1/suggest_phrase` returns, with
//! camelCase keys.
//!
//! The smoothing a request takes, and the `languageModel` of a search's
//! `spellCorrection`, are read here too, as the gateway reads them with the
//! keys in camelCase: a smoothing is an object with exactly one of the keys
//! `stupidBackoff`, `laplace` and `linearInterpolation`.

use laurus::spelling::Smoothing;
use laurus::{CollationLanguageModel, PhraseSuggestRequest, PhraseSuggestResponse};
use napi::Status;
use napi_derive::napi;
use serde_json::{Map, Value};

use crate::convert::optional_unsigned_param;
use crate::suggest::{invalid, read_checker_options, set_checker_settings};

/// The context that starts each error of `Index.suggestPhrase`.
const CONTEXT: &str = "Index.suggestPhrase";

/// The keys of a smoothing object, exactly one of which is set: the HTTP
/// gateway's, in camelCase.
const SMOOTHING_KEYS: [&str; 3] = ["stupidBackoff", "laplace", "linearInterpolation"];

/// The lambdas of linear interpolation, all three required, as
/// Elasticsearch requires them.
const LAMBDAS: [&str; 3] = ["trigramLambda", "bigramLambda", "unigramLambda"];

/// The settings `Index.suggestPhrase` takes, the settings of laurus's
/// `PhraseSuggestRequest` in camelCase. One left out, `undefined` or `null`
/// keeps its default.
///
/// The object is read as JSON with serde, as `SuggestOptions` is, so that
/// a key it does not declare is an error, and only its own enumerable keys
/// are read, at every depth (Issue #2014).
#[napi(object)]
#[derive(Default, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PhraseSuggestOptions {
    /// The most suggestions returned, 1 to 100 (default 5).
    pub size: Option<f64>,
    /// The largest n-gram scored, 1 or more (default: the field's shingle
    /// filter's `max_shingle_size`, else 1).
    pub gram_size: Option<f64>,
    /// The channel score of a word kept as written, above 0 (default
    /// 0.95).
    pub real_word_error_likelihood: Option<f64>,
    /// A suggestion must score above the text as written times this, 0 or
    /// more (default 1.0); 0 returns the best suggestions whatever they
    /// score.
    pub confidence: Option<f64>,
    /// The most words a suggestion changes, above 0: from 1, a number;
    /// below 1, a share of the words, at least 1 (default 0.5).
    pub max_errors: Option<f64>,
    /// What joins an n-gram's words in the field's terms, the shingle
    /// filter's `token_separator`, not empty (default a space).
    pub separator: Option<String>,
    /// A text of this many words or more gets no suggestion, 1 to 1000
    /// (default 10).
    pub token_limit: Option<f64>,
    /// How an n-gram the field holds rarely or never gets a probability:
    /// exactly one of `{ stupidBackoff: { discount } }` (the default, 0.4),
    /// `{ laplace: { alpha } }` (0.5 by default) and
    /// `{ linearInterpolation: { trigramLambda, bigramLambda, unigramLambda } }`
    /// (all three required, summing to 1).
    #[napi(
        ts_type = "{ stupidBackoff: { discount?: number | null } } | { laplace: { alpha?: number | null } } | { linearInterpolation: { trigramLambda: number; bigramLambda: number; unigramLambda: number } }"
    )]
    pub smoothing: Option<Value>,
    /// The tag before each run of changed words in a suggestion's
    /// `highlighted`, with `postTag`.
    pub pre_tag: Option<String>,
    /// The tag after each run, with `preTag`.
    pub post_tag: Option<String>,
    /// The most candidates per word, 1 or more (default 5).
    pub num_sug: Option<f64>,
    /// When a word gets candidates, as for `suggest` (default
    /// `when_not_in_index`). A word the field holds gets none in
    /// `when_not_in_index`, so a real-word error needs `always`.
    #[napi(ts_type = "'when_not_in_index' | 'more_popular' | 'always'")]
    pub suggest_mode: Option<String>,
    /// As for `suggest`.
    pub max_edits: Option<f64>,
    /// As for `suggest`.
    pub min_prefix: Option<f64>,
    /// As for `suggest`.
    pub max_inspections: Option<f64>,
    /// As for `suggest`.
    pub accuracy: Option<f64>,
    /// As for `suggest`.
    pub threshold_frequency: Option<f64>,
    /// As for `suggest`.
    pub min_query_length: Option<f64>,
    /// As for `suggest`.
    pub max_query_length: Option<f64>,
    /// As for `suggest`.
    pub max_query_frequency: Option<f64>,
    /// The order of a word's candidates before the most promising are
    /// kept: `score` (the default), `noisy_channel` or `frequency`.
    #[napi(ts_type = "'noisy_channel' | 'score' | 'frequency'")]
    pub comparator: Option<String>,
    /// As for `suggest`.
    #[napi(
        ts_type = "'internal' | 'damerau_levenshtein' | 'levenshtein' | 'jaro_winkler' | 'ngram'"
    )]
    pub string_distance: Option<String>,
    /// Also offer each word the terms of the field that read as it does,
    /// for a Japanese word typed with the wrong kanji for its reading;
    /// the field must record readings (default false; Issue #2019).
    pub readings: Option<bool>,
}

/// The language model of a search's spell correction (Issue #2004), the
/// fields of laurus's `CollationLanguageModel` in camelCase: it orders the
/// collations by an n-gram language model over a field of shingles. One
/// left out, `undefined` or `null` keeps its default, but `field`.
///
/// It is read as JSON with serde, as `SpellCorrectionOptions` is.
#[napi(object)]
#[derive(Default, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LanguageModelOptions {
    /// The field whose n-grams are counted: an indexed Text field analyzed
    /// with shingles of the same words as the query's fields. Required.
    pub field: Option<String>,
    /// As for `suggestPhrase` (default stupid backoff, 0.4).
    #[napi(
        ts_type = "{ stupidBackoff: { discount?: number | null } } | { laplace: { alpha?: number | null } } | { linearInterpolation: { trigramLambda: number; bigramLambda: number; unigramLambda: number } }"
    )]
    pub smoothing: Option<Value>,
    /// The channel score of a word kept as written, above 0 (default
    /// 0.95).
    pub real_word_error_likelihood: Option<f64>,
    /// The most words a collation changes, above 0: from 1, a number;
    /// below 1, a share of the query's words, at least 1 (no limit by
    /// default).
    pub max_errors: Option<f64>,
    /// The largest n-gram scored, 1 or more (default: the field's shingle
    /// filter's `max_shingle_size`, else 1).
    pub gram_size: Option<f64>,
    /// What joins an n-gram's words in the field's terms, the shingle
    /// filter's `token_separator`, not empty (default a space).
    pub separator: Option<String>,
    /// A collation is tried only when it scores above the query as
    /// written times this, 0 or more (no bound by default, 1 with the
    /// spell correction's `readings`; Issue #2019).
    pub confidence: Option<f64>,
}

/// A phrase suggestion.
#[napi(object)]
pub struct JsPhraseSuggestion {
    /// The corrected text: the analyzed words, joined by spaces.
    pub text: String,
    /// The suggestion's score.
    pub score: f64,
    /// The text with each run of changed words between `preTag` and
    /// `postTag`; absent without them.
    pub highlighted: Option<String>,
}

/// The phrase suggestions for a text.
#[napi(object)]
pub struct JsPhraseSuggestResponse {
    /// The suggestions, best first.
    pub suggestions: Vec<JsPhraseSuggestion>,
}

/// What a JSON value is, as an error names it (`a string`).
fn kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// The entries of `value`, an object, without those set to `null`, `path`
/// naming it in the errors.
///
/// # Errors
///
/// Returns an `ObjectExpected` error if `value` is not an object, and an
/// `InvalidArg` error for a key that is not one of `keys`, in the words
/// serde's `deny_unknown_fields` uses.
fn entries_of(
    context: &str,
    value: &Value,
    path: &str,
    keys: &[&str],
) -> napi::Result<Map<String, Value>> {
    let Value::Object(entries) = value else {
        return Err(napi::Error::new(
            Status::ObjectExpected,
            format!("{context}: {path} must be an object, got {}", kind(value)),
        ));
    };
    let entries: Map<String, Value> = entries
        .iter()
        .filter(|(_, entry)| !entry.is_null())
        .map(|(key, entry)| (key.clone(), entry.clone()))
        .collect();
    if let Some(key) = entries.keys().find(|key| !keys.contains(&key.as_str())) {
        let expected: Vec<String> = keys.iter().map(|key| format!("`{key}`")).collect();
        let expected = match expected.as_slice() {
            [one] => format!("expected {one}"),
            [first, second] => format!("expected {first} or {second}"),
            all => format!("expected one of {}", all.join(", ")),
        };
        return Err(invalid(
            context,
            format!("unknown field `{key}` in {path}, {expected}"),
        ));
    }
    Ok(entries)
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
/// A key set to `null` is the same as one left out. A `discount` or `alpha`
/// left out or `null` keeps its default (0.4, 0.5); the three lambdas are
/// required. The values are checked by the engine.
///
/// # Arguments
///
/// * `context` - The method, such as `Index.suggestPhrase`, which starts
///   each error.
/// * `value` - The smoothing passed.
/// * `path` - How the errors name it: `smoothing`, or
///   `spellCorrection.languageModel.smoothing`.
///
/// # Errors
///
/// Returns, naming the key, an `ObjectExpected` error if `value` or the
/// model's value is not an object, and an `InvalidArg` error for a key that
/// is not one of the model's, for neither or more than one model set, for a
/// number that is not a number, and for a lambda left out.
pub fn smoothing_from_json(context: &str, value: &Value, path: &str) -> napi::Result<Smoothing> {
    let entries = entries_of(context, value, path, &SMOOTHING_KEYS)?;
    let [(name, model)] = entries.iter().collect::<Vec<_>>()[..] else {
        return Err(invalid(
            context,
            format!(
                "{path} must have exactly one of `stupidBackoff`, `laplace` and \
                 `linearInterpolation`"
            ),
        ));
    };
    let model_path = format!("{path}.{name}");
    let number = |model: &Map<String, Value>, key: &str| -> napi::Result<Option<f64>> {
        model
            .get(key)
            .map(|value| {
                value.as_f64().ok_or_else(|| {
                    invalid(
                        context,
                        format!("{model_path}.{key} must be a number, got {}", kind(value)),
                    )
                })
            })
            .transpose()
    };
    Ok(match name.as_str() {
        "stupidBackoff" => {
            let model = entries_of(context, model, &model_path, &["discount"])?;
            Smoothing::StupidBackoff {
                discount: number(&model, "discount")?.unwrap_or(Smoothing::DEFAULT_DISCOUNT),
            }
        }
        "laplace" => {
            let model = entries_of(context, model, &model_path, &["alpha"])?;
            Smoothing::Laplace {
                alpha: number(&model, "alpha")?.unwrap_or(Smoothing::DEFAULT_ALPHA),
            }
        }
        _ => {
            let model = entries_of(context, model, &model_path, &LAMBDAS)?;
            let lambda = |key: &str| -> napi::Result<f64> {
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
/// a [`LanguageModelOptions`], `field` required, the smoothing read by
/// [`smoothing_from_json`]. A key set to `null` is the same as one left
/// out, also a key the object does not take. The values are checked by the
/// engine.
///
/// # Arguments
///
/// * `context` - The method, or `SearchRequest`, which starts each error.
/// * `value` - The `languageModel` passed, not `null`.
///
/// # Errors
///
/// Returns an `ObjectExpected` error if `value` is not an object, and an
/// `InvalidArg` error for a key it does not take, a value of the wrong
/// type, a `field` left out, or a `gramSize` that is not an integer from 0
/// to 4294967295 (named as `spellCorrection.languageModel.gramSize`); and
/// what [`smoothing_from_json`] returns.
pub fn language_model_from_json(
    context: &str,
    value: &Value,
) -> napi::Result<CollationLanguageModel> {
    const PATH: &str = "spellCorrection.languageModel";
    let Value::Object(entries) = value else {
        return Err(napi::Error::new(
            Status::ObjectExpected,
            format!("{context}: {PATH} must be an object, got {}", kind(value)),
        ));
    };
    let entries: Map<String, Value> = entries
        .iter()
        .filter(|(_, entry)| !entry.is_null())
        .map(|(key, entry)| (key.clone(), entry.clone()))
        .collect();
    let options: LanguageModelOptions = serde_json::from_value(Value::Object(entries))
        .map_err(|e| invalid(context, format!("{PATH}: {e}")))?;
    let field = options
        .field
        .ok_or_else(|| invalid(context, format!("{PATH}.field is required")))?;
    let mut model = CollationLanguageModel::new(field);
    if let Some(smoothing) = &options.smoothing {
        model.smoothing = smoothing_from_json(context, smoothing, &format!("{PATH}.smoothing"))?;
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
    Ok(model)
}

/// The engine's request for `field`, `text` and `options`. The values are
/// checked by the engine. napi-rs passes `undefined` and `null` options as
/// `None`, which keeps every default.
///
/// # Errors
///
/// Returns an `InvalidArg` error if `options` is not an object of
/// [`PhraseSuggestOptions`]' keys with values of their types, if a count is
/// not an integer from 0 to 4294967295, if a mode, comparator or string
/// distance is not one of the names laurus reads, or for a `preTag`
/// without a `postTag` or the reverse; and what [`smoothing_from_json`]
/// returns.
pub fn phrase_suggest_request(
    field: String,
    text: String,
    options: Option<Value>,
) -> napi::Result<PhraseSuggestRequest> {
    let options: PhraseSuggestOptions = match options {
        None => PhraseSuggestOptions::default(),
        Some(mut value) => {
            // A key set to `null` is the same as one left out, also a key
            // the method does not take, as for `suggest`.
            if let Value::Object(entries) = &mut value {
                entries.retain(|_, entry| !entry.is_null());
            }
            serde_json::from_value(value).map_err(|e| invalid(CONTEXT, e))?
        }
    };
    let settings = read_checker_options!(CONTEXT, "", options)?;
    let count = |name: &str, value: Option<f64>| -> napi::Result<Option<usize>> {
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
    if let Some(smoothing) = &options.smoothing {
        request.smoothing = smoothing_from_json(CONTEXT, smoothing, "smoothing")?;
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
/// best first, `highlighted` absent when the request asked for no
/// highlight.
pub fn to_js_phrase_suggest_response(response: PhraseSuggestResponse) -> JsPhraseSuggestResponse {
    JsPhraseSuggestResponse {
        suggestions: response
            .suggestions
            .into_iter()
            .map(|suggestion| JsPhraseSuggestion {
                text: suggestion.text,
                score: f64::from(suggestion.score),
                highlighted: suggestion.highlighted,
            })
            .collect(),
    }
}
