//! Phrase suggestions for `Index::suggestPhrase` (Issue #2004): the
//! engine's request from the method's named arguments, and its response as
//! an associative array of the shape the HTTP gateway's
//! `POST /v1/suggest_phrase` returns.
//!
//! The smoothing a request takes, and the `language_model` of a search's
//! `$spellCorrection`, are read here too, as the gateway reads them, with
//! its snake_case keys: a smoothing is an array with exactly one of the
//! keys `stupid_backoff`, `laplace` and `linear_interpolation`.
#![allow(non_snake_case)]

use ext_php_rs::prelude::*;
use ext_php_rs::types::{ZendHashTable, Zval};
use ext_php_rs::zend::ce;
use laurus::spelling::Smoothing;
use laurus::{CollationLanguageModel, PhraseSuggestRequest, PhraseSuggestResponse};

use crate::spell_correction::{Values, error, reject_unknown_keys};
use crate::suggest::{SuggestOptions, checker_options, count, insert, set_checker_settings};

/// The context that starts each error of `Index::suggestPhrase`.
const CONTEXT: &str = "Index::suggestPhrase";

/// The keys of a smoothing array, exactly one of which is set: the HTTP
/// gateway's.
const SMOOTHING_KEYS: [&str; 3] = ["stupid_backoff", "laplace", "linear_interpolation"];

/// The lambdas of linear interpolation, all three required, as
/// Elasticsearch requires them.
const LAMBDAS: [&str; 3] = ["trigram_lambda", "bigram_lambda", "unigram_lambda"];

/// The keys of a `language_model` array: the HTTP gateway's, the names of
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

/// The settings `Index::suggestPhrase` takes besides the spell checker's
/// ([`SuggestOptions`]), each `null` when left out, which keeps
/// [`PhraseSuggestRequest`]'s default.
pub struct PhraseOptions<'a> {
    pub size: Option<i64>,
    pub gramSize: Option<i64>,
    pub realWordErrorLikelihood: Option<f64>,
    pub confidence: Option<f64>,
    pub maxErrors: Option<f64>,
    pub separator: Option<String>,
    pub tokenLimit: Option<i64>,
    pub smoothing: Option<&'a Zval>,
    pub preTag: Option<String>,
    pub postTag: Option<String>,
    pub readings: Option<bool>,
}

/// The engine's request for `field`, `text`, `options` and the spell
/// checker's settings `checker`. The values are checked by the engine.
///
/// # Errors
///
/// Throws `\ValueError` for a negative count or one past `u32`, for a
/// `$preTag` without a `$postTag` or the reverse, and for a `suggestMode`,
/// `comparator` or `stringDistance` that is not one of the names laurus
/// reads; and what [`smoothing_from_zval`] throws for `$smoothing`.
pub fn phrase_suggest_request(
    field: String,
    text: String,
    options: PhraseOptions<'_>,
    checker: SuggestOptions,
) -> PhpResult<PhraseSuggestRequest> {
    let settings = checker_options(CONTEXT, checker)?;
    let mut request = PhraseSuggestRequest::new(field, text);
    if let Some(size) = count(CONTEXT, "size", options.size)? {
        request.size = size;
    }
    if let Some(gram_size) = count(CONTEXT, "gramSize", options.gramSize)? {
        request.gram_size = Some(gram_size);
    }
    if let Some(likelihood) = options.realWordErrorLikelihood {
        request.real_word_error_likelihood = likelihood as f32;
    }
    if let Some(confidence) = options.confidence {
        request.confidence = confidence as f32;
    }
    if let Some(max_errors) = options.maxErrors {
        request.max_errors = max_errors as f32;
    }
    if let Some(separator) = options.separator {
        request.separator = separator;
    }
    if let Some(token_limit) = count(CONTEXT, "tokenLimit", options.tokenLimit)? {
        request.token_limit = token_limit;
    }
    if let Some(smoothing) = options.smoothing.filter(|zv| !zv.is_null()) {
        request.smoothing = smoothing_from_zval(CONTEXT, smoothing, "smoothing")?;
    }
    request.highlight = match (options.preTag, options.postTag) {
        (Some(pre_tag), Some(post_tag)) => Some((pre_tag, post_tag)),
        (None, None) => None,
        _ => {
            return Err(error(
                CONTEXT,
                "preTag and postTag must be set together".to_string(),
                ce::value_error(),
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

/// `zv` as an array whose keys are among `keys`, `path` naming it in the
/// errors.
///
/// # Errors
///
/// Throws `\TypeError` if `zv` is not an array, and `\ValueError` for a key
/// that is not one of `keys`.
fn array_of<'a>(
    context: &str,
    zv: &'a Zval,
    path: &str,
    keys: &[&str],
) -> PhpResult<&'a ZendHashTable> {
    let table = zv.array().ok_or_else(|| {
        error(
            context,
            format!(
                "{path} must be an array, got a value of type {:?}",
                zv.get_type()
            ),
            ce::type_error(),
        )
    })?;
    reject_unknown_keys(context, table, path, keys)?;
    Ok(table)
}

/// Read a smoothing as the HTTP gateway reads one: an array with exactly
/// one of the keys
///
/// ```php
/// ['stupid_backoff' => ['discount' => 0.4]]
/// ['laplace' => ['alpha' => 0.5]]
/// ['linear_interpolation' => ['trigram_lambda' => 0.6, 'bigram_lambda' => 0.3, 'unigram_lambda' => 0.1]]
/// ```
///
/// A key set to `null` is the same as one left out. A `discount` or
/// `alpha` left out or `null` keeps its default (0.4, 0.5); the three
/// lambdas are required. The values are checked by the engine.
///
/// # Arguments
///
/// * `context` - The method, such as `Index::suggestPhrase`, which starts
///   each error.
/// * `zv` - The smoothing passed.
/// * `path` - How the errors name it: `smoothing`, or
///   `spellCorrection['language_model']['smoothing']`.
///
/// # Errors
///
/// Throws, naming the key, `\TypeError` if `zv` or the model's value is not
/// an array or a number is not a float or an int, and `\ValueError` for a
/// key that is not one of the model's, for neither or more than one model
/// set, and for a lambda left out.
pub fn smoothing_from_zval(context: &str, zv: &Zval, path: &str) -> PhpResult<Smoothing> {
    let table = array_of(context, zv, path, &SMOOTHING_KEYS)?;
    let values = Values {
        context,
        path,
        table,
    };
    let set: Vec<(&str, &Zval)> = SMOOTHING_KEYS
        .iter()
        .filter_map(|name| values.get(name).map(|model| (*name, model)))
        .collect();
    let [(name, model)] = set.as_slice() else {
        return Err(error(
            context,
            format!(
                "{path} must have exactly one of 'stupid_backoff', 'laplace' and \
                 'linear_interpolation'"
            ),
            ce::value_error(),
        ));
    };
    let model_path = values.label(name);
    let model_values = |keys: &[&str]| -> PhpResult<Values<'_>> {
        Ok(Values {
            context,
            path: &model_path,
            table: array_of(context, model, &model_path, keys)?,
        })
    };
    Ok(match *name {
        "stupid_backoff" => Smoothing::StupidBackoff {
            discount: model_values(&["discount"])?
                .float("discount")?
                .unwrap_or(Smoothing::DEFAULT_DISCOUNT),
        },
        "laplace" => Smoothing::Laplace {
            alpha: model_values(&["alpha"])?
                .float("alpha")?
                .unwrap_or(Smoothing::DEFAULT_ALPHA),
        },
        _ => {
            let lambdas = model_values(&LAMBDAS)?;
            let lambda = |key: &str| -> PhpResult<f64> {
                lambdas.float(key)?.ok_or_else(|| {
                    error(
                        context,
                        format!("{} is required", lambdas.label(key)),
                        ce::value_error(),
                    )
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

/// Read a search's `$spellCorrection['language_model']` (Issue #2004) as
/// the HTTP gateway reads its `"language_model"`: an array with `field` and
/// any of the keys `smoothing` (read by [`smoothing_from_zval`]),
/// `real_word_error_likelihood`, `max_errors`, `gram_size` and `separator`,
/// each left out or `null` keeping the [`CollationLanguageModel`] default.
/// The values are checked by the engine.
///
/// # Arguments
///
/// * `context` - The method, such as `Index::search`, which starts each
///   error.
/// * `zv` - The `language_model` passed.
/// * `path` - How the errors name it: `spellCorrection['language_model']`.
///
/// # Errors
///
/// Throws, naming the key, `\TypeError` if `zv` is not an array or a value
/// is of the wrong type, and `\ValueError` for a key it does not take, a
/// `field` left out or a `gram_size` out of range; and what
/// [`smoothing_from_zval`] throws.
pub fn language_model_from_zval(
    context: &str,
    zv: &Zval,
    path: &str,
) -> PhpResult<CollationLanguageModel> {
    let table = array_of(context, zv, path, &LANGUAGE_MODEL_KEYS)?;
    let values = Values {
        context,
        path,
        table,
    };
    let field = values.string("field")?.ok_or_else(|| {
        error(
            context,
            format!("{} is required", values.label("field")),
            ce::value_error(),
        )
    })?;
    let mut model = CollationLanguageModel::new(field);
    if let Some(smoothing) = values.get("smoothing") {
        model.smoothing = smoothing_from_zval(context, smoothing, &values.label("smoothing"))?;
    }
    if let Some(likelihood) = values.number("real_word_error_likelihood")? {
        model.real_word_error_likelihood = likelihood;
    }
    model.max_errors = values.number("max_errors")?;
    model.gram_size = values.count("gram_size")?;
    if let Some(separator) = values.string("separator")? {
        model.separator = separator;
    }
    // Issue #2019.
    model.confidence = values.number("confidence")?;
    Ok(model)
}

/// The engine's response as `['suggestions' => [['text', 'score',
/// 'highlighted']]]`, best first: the shape of the HTTP gateway's
/// response, with `'highlighted'` null when the request asked for no
/// highlight.
pub fn phrase_suggest_response_to_zval(response: &PhraseSuggestResponse) -> PhpResult<Zval> {
    let mut suggestions = ZendHashTable::new();
    for suggestion in &response.suggestions {
        let mut entry = ZendHashTable::new();
        let mut text = Zval::new();
        text.set_string(&suggestion.text, false)?;
        insert(&mut entry, "text", text)?;
        let mut score = Zval::new();
        score.set_double(f64::from(suggestion.score));
        insert(&mut entry, "score", score)?;
        let mut highlighted = Zval::new();
        match &suggestion.highlighted {
            Some(value) => highlighted.set_string(value, false)?,
            None => highlighted.set_null(),
        }
        insert(&mut entry, "highlighted", highlighted)?;
        let mut entry_zv = Zval::new();
        entry_zv.set_hashtable(entry);
        suggestions
            .push(entry_zv)
            .map_err(|_| PhpException::from("failed to push a suggestion".to_string()))?;
    }
    let mut result = ZendHashTable::new();
    let mut suggestions_zv = Zval::new();
    suggestions_zv.set_hashtable(suggestions);
    insert(&mut result, "suggestions", suggestions_zv)?;
    let mut zval = Zval::new();
    zval.set_hashtable(result);
    Ok(zval)
}
