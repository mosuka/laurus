//! Spelling suggestions for `Index::suggest` (Issue #1945): the engine's
//! request from the method's named arguments, and its response as an
//! associative array of the shape the HTTP gateway's `POST /v1/suggest`
//! returns, with camelCase keys as `Index::stats` has.
//!
//! A search's `$spellCorrection` (Issue #1960) takes the same settings and
//! writes its words as this response writes its tokens, through
//! [`CheckerOptions`], `set_checker_settings!` and [`token_to_zval`];
//! `Index::suggestPhrase` (Issue #2004) takes them through
//! [`checker_options`].
#![allow(non_snake_case)]

use ext_php_rs::prelude::*;
use ext_php_rs::types::{ZendHashTable, Zval};
use laurus::{
    StringDistance, SuggestMode, SuggestRequest, SuggestResponse, SuggestWordComparator,
    TermSuggestions,
};

use crate::convert::unsigned_param;
use crate::errors::laurus_err;

/// The context that starts the error of a count out of range.
const CONTEXT: &str = "Index::suggest";

/// The settings `Index::suggest` takes, each `null` when left out, which
/// keeps [`SuggestRequest`]'s default.
pub struct SuggestOptions {
    pub numSug: Option<i64>,
    pub suggestMode: Option<String>,
    pub maxEdits: Option<i64>,
    pub minPrefix: Option<i64>,
    pub maxInspections: Option<i64>,
    pub accuracy: Option<f64>,
    pub thresholdFrequency: Option<f64>,
    pub minQueryLength: Option<i64>,
    pub maxQueryLength: Option<i64>,
    pub maxQueryFrequency: Option<f64>,
    pub comparator: Option<String>,
    pub stringDistance: Option<String>,
}

/// The spell checker's settings of a request, read and named: those of
/// `Index::suggest` and of a search's `$spellCorrection`, which take them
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

/// Read the optional count `name`, which must fit `u32`, as the server
/// reads the counts, `context` starting the error.
pub(crate) fn count(context: &str, name: &str, value: Option<i64>) -> PhpResult<Option<usize>> {
    value
        .map(|value| unsigned_param::<u32>(context, name, value).map(|n| n as usize))
        .transpose()
}

/// The engine's request for `field`, `text` and `options`. The values are
/// checked by the engine.
///
/// # Errors
///
/// Throws `\ValueError` for a negative count or one past `u32`, and for a
/// `suggestMode`, `comparator` or `stringDistance` that is not one of the
/// names laurus reads (in any ASCII case).
pub fn suggest_request(
    field: String,
    text: String,
    options: SuggestOptions,
) -> PhpResult<SuggestRequest> {
    let settings = checker_options(CONTEXT, options)?;
    let mut request = SuggestRequest::new(field, text);
    set_checker_settings!(settings, &mut request);
    Ok(request)
}

/// The spell checker's settings of `options`, the named arguments of
/// `Index::suggest` and of `Index::suggestPhrase` (Issue #2004), which take
/// them under the same names.
///
/// # Arguments
///
/// * `context` - The method, such as `Index::suggest`, which starts the
///   error of a count out of range.
/// * `options` - The settings passed.
///
/// # Errors
///
/// Throws `\ValueError` for a negative count or one past `u32`, and for a
/// `suggestMode`, `comparator` or `stringDistance` that is not one of the
/// names laurus reads (in any ASCII case).
pub fn checker_options(context: &str, options: SuggestOptions) -> PhpResult<CheckerOptions> {
    let count = |name: &str, value: Option<i64>| count(context, name, value);
    Ok(CheckerOptions {
        num_sug: count("numSug", options.numSug)?,
        suggest_mode: options
            .suggestMode
            .map(|name| name.parse::<SuggestMode>().map_err(laurus_err))
            .transpose()?,
        max_edits: count("maxEdits", options.maxEdits)?.map(|n| n as u32),
        min_prefix: count("minPrefix", options.minPrefix)?,
        max_inspections: count("maxInspections", options.maxInspections)?,
        accuracy: options.accuracy.map(|n| n as f32),
        threshold_frequency: options.thresholdFrequency.map(|n| n as f32),
        min_query_length: count("minQueryLength", options.minQueryLength)?,
        max_query_length: count("maxQueryLength", options.maxQueryLength)?,
        max_query_frequency: options.maxQueryFrequency.map(|n| n as f32),
        comparator: options
            .comparator
            .map(|name| name.parse::<SuggestWordComparator>().map_err(laurus_err))
            .transpose()?,
        string_distance: options
            .stringDistance
            .map(|name| name.parse::<StringDistance>().map_err(laurus_err))
            .transpose()?,
    })
}

/// Insert `value` under `key`, naming the key if the table refuses it.
pub(crate) fn insert(table: &mut ZendHashTable, key: &str, value: Zval) -> PhpResult<()> {
    table
        .insert(key, value)
        .map_err(|_| PhpException::from(format!("failed to insert {key}")))
}

/// A Zval holding `value`.
pub(crate) fn long(value: i64) -> Zval {
    let mut zval = Zval::new();
    zval.set_long(value);
    zval
}

/// A token and its suggestions as `['field', 'token', 'startOffset',
/// 'endOffset', 'suggestions' => [['word', 'score', 'freq']]]`, the shape
/// of a token of the HTTP gateway's suggest response with camelCase keys.
/// A token without suggestions has an empty array.
pub fn token_to_zval(token: &TermSuggestions) -> PhpResult<Zval> {
    let mut suggestions = ZendHashTable::new();
    for word in &token.words {
        let mut suggestion = ZendHashTable::new();
        let mut word_zv = Zval::new();
        word_zv.set_string(&word.string, false)?;
        insert(&mut suggestion, "word", word_zv)?;
        let mut score = Zval::new();
        score.set_double(f64::from(word.score));
        insert(&mut suggestion, "score", score)?;
        insert(&mut suggestion, "freq", long(word.freq as i64))?;
        let mut suggestion_zv = Zval::new();
        suggestion_zv.set_hashtable(suggestion);
        suggestions
            .push(suggestion_zv)
            .map_err(|_| PhpException::from("failed to push a suggestion".to_string()))?;
    }
    let mut entry = ZendHashTable::new();
    let mut field_zv = Zval::new();
    field_zv.set_string(&token.field, false)?;
    insert(&mut entry, "field", field_zv)?;
    let mut token_zv = Zval::new();
    token_zv.set_string(&token.token, false)?;
    insert(&mut entry, "token", token_zv)?;
    insert(&mut entry, "startOffset", long(token.start_offset as i64))?;
    insert(&mut entry, "endOffset", long(token.end_offset as i64))?;
    let mut suggestions_zv = Zval::new();
    suggestions_zv.set_hashtable(suggestions);
    insert(&mut entry, "suggestions", suggestions_zv)?;
    let mut entry_zv = Zval::new();
    entry_zv.set_hashtable(entry);
    Ok(entry_zv)
}

/// The tokens as a list, each as [`token_to_zval`] writes it.
pub fn tokens_to_zval(tokens: &[TermSuggestions]) -> PhpResult<Zval> {
    let mut list = ZendHashTable::new();
    for token in tokens {
        list.push(token_to_zval(token)?)
            .map_err(|_| PhpException::from("failed to push a token".to_string()))?;
    }
    let mut zval = Zval::new();
    zval.set_hashtable(list);
    Ok(zval)
}

/// The engine's response as `['tokens' => [...]]`, each token as
/// [`token_to_zval`] writes it.
pub fn suggest_response_to_zval(response: &SuggestResponse) -> PhpResult<Zval> {
    let mut result = ZendHashTable::new();
    insert(&mut result, "tokens", tokens_to_zval(&response.tokens)?)?;
    let mut zval = Zval::new();
    zval.set_hashtable(result);
    Ok(zval)
}
