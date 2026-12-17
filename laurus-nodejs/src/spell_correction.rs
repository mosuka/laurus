//! The spell correction of a search (Issue #1960): the engine's
//! [`SpellCorrection`] from a search's `spellCorrection` object, and what
//! it found as a [`JsSpellCorrectionResult`].

use laurus::{Collation, SpellCorrection, SpellCorrectionResult};
use napi::Status;
use napi_derive::napi;
use serde_json::Value;

use crate::convert::optional_unsigned_param;
use crate::phrase_suggest::language_model_from_json;
use crate::search::{JsTotalHits, to_js_total_hits};
use crate::suggest::{
    JsTokenSuggestions, invalid, read_checker_options, set_checker_settings,
    to_js_token_suggestions,
};

/// The options of a search's spell correction, the fields of laurus's
/// `SpellCorrection` in camelCase: `field`, `suggestBelow`, `replaceBelow`,
/// `maxCollations`, `maxCollationTries`, `breakWords`, `combineWords`
/// (Issue #1998), `languageModel` (Issue #2004) and the settings of
/// `Index.suggest` (`SuggestOptions`). One left out,
/// `undefined` or `null` keeps its default; `{}` corrects with the
/// defaults.
///
/// The object is read as JSON with serde, as `SuggestOptions` is, so that
/// a key it does not declare is an error, and only its own enumerable keys
/// are read, at every depth (Issue #2014).
#[napi(object)]
#[derive(Default, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SpellCorrectionOptions {
    /// Where a word of the query with no field is checked, an indexed Text
    /// field (default: the schema's first default field).
    pub field: Option<String>,
    /// The words get suggestions when the search's total is below this, an
    /// integer from 0 to 4294967295 (default 10; 0 never asks).
    pub suggest_below: Option<f64>,
    /// When the search's total is below this and a collation finds
    /// documents, the response's results and total are those of the first
    /// collation found (default 0: never).
    pub replace_below: Option<f64>,
    /// The most collations returned, each one that found documents, 1 or
    /// more (default 1; Issue #1991).
    pub max_collations: Option<f64>,
    /// How many combinations of the words' suggestions are taken, best
    /// first, to find the collations, 1 or more (default 1, at most the
    /// engine's limit, 100 by default; Issue #1991).
    pub max_collation_tries: Option<f64>,
    /// Whether a word is also split into two terms of its field,
    /// "icecream" into "ice cream" (a phrase in a collation), as Solr's
    /// `WordBreakSolrSpellChecker` does (default false; Issue #1998).
    pub break_words: Option<bool>,
    /// Whether two adjacent words are also joined into one term of their
    /// field, "ice cream" into "icecream" (default false; Issue #1998).
    pub combine_words: Option<bool>,
    /// Order the collations by an n-gram language model over a field of
    /// shingles (Issue #2004): a `LanguageModelOptions`, with `field` and
    /// any of `smoothing`, `realWordErrorLikelihood`, `maxErrors`,
    /// `gramSize`, `separator` and `confidence`.
    #[napi(ts_type = "LanguageModelOptions")]
    pub language_model: Option<Value>,
    /// With a `languageModel`, also suggest each word the terms of its
    /// field that read as it does, for a Japanese word typed with the
    /// wrong kanji for its reading; the field must record readings
    /// (default false; Issue #2019).
    pub readings: Option<bool>,
    /// The most suggestions per word, 1 or more (default 1, not
    /// `suggest`'s 5).
    pub num_sug: Option<f64>,
    /// When a word gets suggestions, as for `suggest` (default
    /// `when_not_in_index`). In `always`, a word the index holds is its own
    /// first suggestion.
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
    /// As for `suggest`.
    #[napi(ts_type = "'noisy_channel' | 'score' | 'frequency'")]
    pub comparator: Option<String>,
    /// As for `suggest` (Issue #1994).
    #[napi(
        ts_type = "'internal' | 'damerau_levenshtein' | 'levenshtein' | 'jaro_winkler' | 'ngram'"
    )]
    pub string_distance: Option<String>,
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

/// Read a search's `spellCorrection` as the HTTP gateway reads its
/// `"spell_correction"`, with the keys in camelCase. `None` (napi-rs passes
/// `undefined` and `null` so) asks for no correction; a key set to `null`
/// is the same as one left out, also a key the object does not take, as
/// for `suggest`. The values are checked by the engine.
///
/// # Arguments
///
/// * `context` - The method, or `SearchRequest`, which starts each error.
/// * `value` - The `spellCorrection` passed.
///
/// # Errors
///
/// Returns an `ObjectExpected` error if `value` is not an object, and an
/// `InvalidArg` error for a key it does not take, a value of the wrong
/// type, a count or threshold that is not an integer from 0 to 4294967295
/// (named as `spellCorrection.numSug`), or a mode, comparator or string
/// distance name laurus does not read; and what
/// [`language_model_from_json`] returns for `languageModel`.
pub fn spell_correction_from_js(
    context: &str,
    value: Option<Value>,
) -> napi::Result<Option<SpellCorrection>> {
    let Some(mut value) = value.filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let Value::Object(entries) = &mut value else {
        return Err(napi::Error::new(
            Status::ObjectExpected,
            format!(
                "{context}: spellCorrection must be an object, got {}",
                kind(&value)
            ),
        ));
    };
    entries.retain(|_, entry| !entry.is_null());
    let options: SpellCorrectionOptions = serde_json::from_value(value)
        .map_err(|e| invalid(context, format!("spellCorrection: {e}")))?;
    let settings = read_checker_options!(context, "spellCorrection.", options)?;
    let mut correction = SpellCorrection::new();
    correction.field = options.field;
    if let Some(suggest_below) = optional_unsigned_param(
        context,
        "spellCorrection.suggestBelow",
        options.suggest_below,
    )? {
        correction.suggest_below = u64::from(suggest_below);
    }
    if let Some(replace_below) = optional_unsigned_param(
        context,
        "spellCorrection.replaceBelow",
        options.replace_below,
    )? {
        correction.replace_below = u64::from(replace_below);
    }
    if let Some(max_collations) = optional_unsigned_param(
        context,
        "spellCorrection.maxCollations",
        options.max_collations,
    )? {
        correction.max_collations = max_collations as usize;
    }
    if let Some(max_collation_tries) = optional_unsigned_param(
        context,
        "spellCorrection.maxCollationTries",
        options.max_collation_tries,
    )? {
        correction.max_collation_tries = max_collation_tries as usize;
    }
    if let Some(break_words) = options.break_words {
        correction.break_words = break_words;
    }
    if let Some(combine_words) = options.combine_words {
        correction.combine_words = combine_words;
    }
    // Issue #2004.
    if let Some(model) = &options.language_model {
        correction.language_model = Some(language_model_from_json(context, model)?);
    }
    // Issue #2019.
    if let Some(readings) = options.readings {
        correction.readings = readings;
    }
    set_checker_settings!(settings, &mut correction);
    Ok(Some(correction))
}

/// A word a collation replaced (Issue #1991).
#[napi(object)]
pub struct JsCorrection {
    /// The word, as analyzed.
    pub token: String,
    /// Its byte offset in the query string where it starts, in UTF-8.
    pub start_offset: f64,
    /// Its byte offset in the query string where it ends.
    pub end_offset: f64,
    /// The suggestion put in its place.
    pub word: String,
}

/// A collation that found documents (Issue #1991).
#[napi(object)]
pub struct JsCollation {
    /// The query string with some of its words replaced by their
    /// suggestions.
    pub query: String,
    /// Its total, counted as `trackTotalHits` asks; absent when it asks for
    /// none.
    pub total_hits: Option<JsTotalHits>,
    /// The words it replaced, in the order of the query string.
    pub corrections: Vec<JsCorrection>,
}

/// Convert the engine's [`Collation`] into a [`JsCollation`].
fn to_js_collation(collation: Collation) -> JsCollation {
    JsCollation {
        query: collation.query,
        total_hits: collation.total_hits.map(to_js_total_hits),
        corrections: collation
            .corrections
            .into_iter()
            .map(|correction| JsCorrection {
                token: correction.token,
                start_offset: correction.start_offset as f64,
                end_offset: correction.end_offset as f64,
                word: correction.word,
            })
            .collect(),
    }
}

/// What a search's spell correction found (Issue #1960), in the response's
/// `spellCorrection` when the search asked for a correction.
#[napi(object)]
pub struct JsSpellCorrectionResult {
    /// For each word of the query string that was checked, in the order of
    /// the query, the shape of a token of `suggest`: its field, the token,
    /// its byte offsets in the query string and its suggestions, best
    /// first. Empty when the search found enough documents not to ask.
    pub suggestions: Vec<JsTokenSuggestions>,
    /// The collations that found documents, best first, at most
    /// `maxCollations`; empty when the search found enough documents not to
    /// ask, or none found any (Issue #1991).
    pub collations: Vec<JsCollation>,
    /// Whether the response's results and total are those of the first
    /// collation (`replaceBelow`).
    pub replaced: bool,
}

/// Convert the engine's [`SpellCorrectionResult`] into a
/// [`JsSpellCorrectionResult`].
pub fn to_js_spell_correction_result(result: SpellCorrectionResult) -> JsSpellCorrectionResult {
    JsSpellCorrectionResult {
        suggestions: result
            .suggestions
            .into_iter()
            .map(to_js_token_suggestions)
            .collect(),
        collations: result.collations.into_iter().map(to_js_collation).collect(),
        replaced: result.replaced,
    }
}
