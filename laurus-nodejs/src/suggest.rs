//! Spelling suggestions for `Index.suggest` (Issue #1945): the engine's
//! request from the method's options object, and its response as objects
//! of the shape the HTTP gateway's `POST /v1/suggest` returns, with
//! camelCase keys.
//!
//! A search's `spellCorrection` (Issue #1960) takes the same settings and
//! writes its words as this response writes its tokens, through
//! `read_checker_options!`, `set_checker_settings!` and
//! [`to_js_token_suggestions`].

use laurus::{
    StringDistance, SuggestMode, SuggestRequest, SuggestResponse, SuggestWordComparator,
    TermSuggestions,
};
use napi::Status;
use napi_derive::napi;
use serde_json::Value;

/// The context that starts each error of `Index.suggest`.
const CONTEXT: &str = "Index.suggest";

/// The settings `Index.suggest` takes, the settings of laurus's
/// `SuggestRequest` in camelCase. One left out, `undefined` or `null`
/// keeps its default.
///
/// The object is read as JSON with serde, not by napi-rs, so that a key it
/// does not declare is an error: napi-rs reads an object by asking for its
/// declared keys only, and would drop a misspelled one. Only its own
/// enumerable keys are read, the keys `JSON.stringify` writes (Issue
/// #2014): a key it only inherits is neither read nor refused.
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
    /// The least score of a suggestion, by `stringDistance`
    /// (`1 - edits / length` by default; default 0.5).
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
    /// The string distance that scores the candidates (Issue #1994):
    /// `internal` (the default; `1 - edits / the shorter length`),
    /// `damerau_levenshtein` (the same values), `levenshtein`
    /// (`1 - edits / the longer length`, a swap two edits), `jaro_winkler`
    /// or `ngram`, as Elasticsearch's term suggester's `string_distance`,
    /// in any ASCII case.
    #[napi(
        ts_type = "'internal' | 'damerau_levenshtein' | 'levenshtein' | 'jaro_winkler' | 'ngram'"
    )]
    pub string_distance: Option<String>,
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
/// into a `napi::Result<CheckerOptions>`. A count must be an integer from
/// 0 to 4294967295, as every integer parameter of this
/// binding (Issue #1612), its error naming the setting as `$prefix` and
/// its camelCase name; a mode, comparator or string distance one of the
/// names laurus reads.
macro_rules! read_checker_options {
    ($context:expr, $prefix:expr, $options:expr) => {{
        let context: &str = $context;
        let prefix: &str = $prefix;
        let options = &$options;
        let count = |name: &str, value: Option<f64>| -> napi::Result<Option<usize>> {
            Ok($crate::convert::optional_unsigned_param(
                context,
                &format!("{prefix}{name}"),
                value,
            )?
            .map(|n| n as usize))
        };
        (|| -> napi::Result<$crate::suggest::CheckerOptions> {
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

/// A suggested correction.
#[napi(object)]
pub struct JsSuggestion {
    /// The suggested word, a term of the field.
    pub word: String,
    /// The word's score by the string distance: by default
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
    /// The field whose terms the token was checked against (Issue #1960).
    pub field: String,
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

/// An `InvalidArg` error, its message starting with `context`.
pub fn invalid(context: &str, reason: impl std::fmt::Display) -> napi::Error {
    napi::Error::new(Status::InvalidArg, format!("{context}: {reason}"))
}

/// The engine's request for `field`, `text` and `options`. The values are
/// checked by the engine. napi-rs passes `undefined` and `null` options as
/// `None`, which keeps every default.
///
/// # Errors
///
/// Returns an `InvalidArg` error if `options` is not an object of
/// [`SuggestOptions`]' keys with values of their types, if a count is not
/// an integer from 0 to 4294967295, or if a mode, comparator or string
/// distance is not one of the names laurus reads.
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
            // refuse it. `Json` already leaves out a key set to
            // `undefined`.
            if let Value::Object(entries) = &mut value {
                entries.retain(|_, entry| !entry.is_null());
            }
            serde_json::from_value(value).map_err(|e| invalid(CONTEXT, e))?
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
pub fn to_js_token_suggestions(token: TermSuggestions) -> JsTokenSuggestions {
    JsTokenSuggestions {
        field: token.field,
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
    }
}

/// The engine's response as `{tokens: [...]}`, each token as
/// [`to_js_token_suggestions`] writes it.
pub fn to_js_suggest_response(response: SuggestResponse) -> JsSuggestResponse {
    JsSuggestResponse {
        tokens: response
            .tokens
            .into_iter()
            .map(to_js_token_suggestions)
            .collect(),
    }
}
