//! Spelling suggestions for `Index::suggest` (Issue #1945): the engine's
//! request from the method's named arguments, and its response as an
//! associative array of the shape the HTTP gateway's `POST /v1/suggest`
//! returns, with camelCase keys as `Index::stats` has.
#![allow(non_snake_case)]

use ext_php_rs::prelude::*;
use ext_php_rs::types::{ZendHashTable, Zval};
use laurus::{SuggestMode, SuggestRequest, SuggestResponse, SuggestWordComparator};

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
}

/// Read the optional count `name`, which must fit `u32`, as the server
/// reads the counts.
fn count(name: &str, value: Option<i64>) -> PhpResult<Option<u32>> {
    value
        .map(|value| unsigned_param::<u32>(CONTEXT, name, value))
        .transpose()
}

/// The engine's request for `field`, `text` and `options`. The values are
/// checked by the engine.
///
/// # Errors
///
/// Throws `\ValueError` for a negative count or one past `u32`, and for a
/// `suggestMode` or `comparator` that is not one of the names laurus reads
/// (in any ASCII case).
pub fn suggest_request(
    field: String,
    text: String,
    options: SuggestOptions,
) -> PhpResult<SuggestRequest> {
    let mut request = SuggestRequest::new(field, text);
    if let Some(num_sug) = count("numSug", options.numSug)? {
        request.num_sug = num_sug as usize;
    }
    if let Some(name) = options.suggestMode {
        request.suggest_mode = name.parse::<SuggestMode>().map_err(laurus_err)?;
    }
    if let Some(max_edits) = count("maxEdits", options.maxEdits)? {
        request.max_edits = max_edits;
    }
    if let Some(min_prefix) = count("minPrefix", options.minPrefix)? {
        request.min_prefix = min_prefix as usize;
    }
    if let Some(max_inspections) = count("maxInspections", options.maxInspections)? {
        request.max_inspections = max_inspections as usize;
    }
    if let Some(accuracy) = options.accuracy {
        request.accuracy = accuracy as f32;
    }
    if let Some(threshold_frequency) = options.thresholdFrequency {
        request.threshold_frequency = threshold_frequency as f32;
    }
    if let Some(min_query_length) = count("minQueryLength", options.minQueryLength)? {
        request.min_query_length = min_query_length as usize;
    }
    if let Some(max_query_length) = count("maxQueryLength", options.maxQueryLength)? {
        request.max_query_length = Some(max_query_length as usize);
    }
    if let Some(max_query_frequency) = options.maxQueryFrequency {
        request.max_query_frequency = max_query_frequency as f32;
    }
    if let Some(name) = options.comparator {
        request.comparator = name.parse::<SuggestWordComparator>().map_err(laurus_err)?;
    }
    Ok(request)
}

/// Insert `value` under `key`, naming the key if the table refuses it.
fn insert(table: &mut ZendHashTable, key: &str, value: Zval) -> PhpResult<()> {
    table
        .insert(key, value)
        .map_err(|_| PhpException::from(format!("failed to insert {key}")))
}

/// A Zval holding `value`.
fn long(value: i64) -> Zval {
    let mut zval = Zval::new();
    zval.set_long(value);
    zval
}

/// The engine's response as `['tokens' => [['token', 'startOffset',
/// 'endOffset', 'suggestions' => [['word', 'score', 'freq']]]]]`. A token
/// without suggestions has an empty array.
pub fn suggest_response_to_zval(response: &SuggestResponse) -> PhpResult<Zval> {
    let mut tokens = ZendHashTable::new();
    for token in &response.tokens {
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
        tokens
            .push(entry_zv)
            .map_err(|_| PhpException::from("failed to push a token".to_string()))?;
    }
    let mut result = ZendHashTable::new();
    let mut tokens_zv = Zval::new();
    tokens_zv.set_hashtable(tokens);
    insert(&mut result, "tokens", tokens_zv)?;
    let mut zval = Zval::new();
    zval.set_hashtable(result);
    Ok(zval)
}
