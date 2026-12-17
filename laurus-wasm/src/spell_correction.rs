//! The spell correction of a search (Issue #1960): the engine's
//! [`SpellCorrection`] from a search's `spellCorrection` object, and what
//! it found as the response's `spellCorrection`.

use laurus::{Collation, SpellCorrection, SpellCorrectionResult, TotalHits, TotalHitsRelation};
use wasm_bindgen::{JsCast, JsValue};

use crate::convert::{optional_unsigned_param, own_keys_only, reject_unknown_keys};
use crate::phrase_suggest::language_model_from_js;
use crate::suggest::{
    KEYS as SETTINGS, invalid, read_checker_options, serde_message, set_checker_settings,
    token_to_json,
};

/// The keys of a `spellCorrection` object besides the spell checker's
/// settings: the fields of laurus's `SpellCorrection` in camelCase.
const OWN_KEYS: [&str; 9] = [
    "field",
    "suggestBelow",
    "replaceBelow",
    "maxCollations",
    "maxCollationTries",
    "breakWords",
    "combineWords",
    "languageModel",
    "readings",
];

/// The options of a search's spell correction, the fields of laurus's
/// `SpellCorrection` in camelCase: `field`, `suggestBelow`, `replaceBelow`,
/// `maxCollations`, `maxCollationTries` (Issue #1991), `breakWords`,
/// `combineWords` (Issue #1998), `languageModel` (Issue #2004), `readings`
/// (Issue #2019) and the settings of `Index.suggest`. One left out, `undefined` or `null` keeps
/// its default.
///
/// It is read straight from the JS object, as `Index.suggest`'s options
/// are, so that `NaN` reaches the checks; a key it does not declare is
/// refused by [`reject_unknown_keys`]. The language model is kept as the JS
/// value, for [`language_model_from_js`].
#[derive(Default, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct SpellCorrectionOptions {
    field: Option<String>,
    suggest_below: Option<f64>,
    replace_below: Option<f64>,
    max_collations: Option<f64>,
    max_collation_tries: Option<f64>,
    break_words: Option<bool>,
    combine_words: Option<bool>,
    #[serde(default, with = "serde_wasm_bindgen::preserve")]
    language_model: JsValue,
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

/// Read a search's `spellCorrection` as the HTTP gateway reads its
/// `"spell_correction"`, with the keys in camelCase. `None` (wasm-bindgen
/// passes `undefined` and `null` so) asks for no correction; a key set to
/// `undefined` or `null` keeps its default, and `{}` corrects with the
/// defaults. The values are checked by the engine.
///
/// # Arguments
///
/// * `options` - The `spellCorrection` passed. wasm-bindgen does not check
///   the type of a `js_sys::Object` argument, so it may be any JS value.
/// * `context` - The method, such as `Index.search`, which starts each
///   error.
///
/// # Errors
///
/// Returns an error if `options` is not an object, for a key it does not
/// take, a value of the wrong type, a count or threshold that is not an
/// integer from 0 to 4294967295 (named as `spellCorrection.numSug`), or a
/// mode, comparator or string distance name laurus does not read; and what
/// [`language_model_from_js`] returns for `languageModel`.
pub fn parse_spell_correction(
    options: Option<js_sys::Object>,
    context: &str,
) -> Result<Option<SpellCorrection>, JsValue> {
    let Some(options) = options else {
        return Ok(None);
    };
    if !options.is_object() {
        return Err(invalid(
            context,
            format!(
                "spellCorrection must be an object, got {}",
                options.js_typeof().as_string().unwrap_or_default()
            ),
        ));
    }
    let keys: Vec<&str> = OWN_KEYS.iter().chain(SETTINGS.iter()).copied().collect();
    // Issue #2016: only the object's own keys are read
    // (`language_model_from_js` copies `languageModel`'s).
    let options: js_sys::Object = own_keys_only(&options)?.unchecked_into();
    reject_unknown_keys(&options, &keys, context, Some("spellCorrection"))?;
    let parsed: SpellCorrectionOptions =
        serde_wasm_bindgen::from_value(options.into()).map_err(|error| {
            invalid(
                context,
                format!("spellCorrection: {}", serde_message(error)),
            )
        })?;
    let settings = read_checker_options!(context, "spellCorrection.", parsed)?;
    let mut correction = SpellCorrection::new();
    correction.field = parsed.field;
    if let Some(suggest_below) = optional_unsigned_param(
        context,
        "spellCorrection.suggestBelow",
        parsed.suggest_below,
    )? {
        correction.suggest_below = u64::from(suggest_below);
    }
    if let Some(replace_below) = optional_unsigned_param(
        context,
        "spellCorrection.replaceBelow",
        parsed.replace_below,
    )? {
        correction.replace_below = u64::from(replace_below);
    }
    if let Some(max_collations) = optional_unsigned_param(
        context,
        "spellCorrection.maxCollations",
        parsed.max_collations,
    )? {
        correction.max_collations = max_collations as usize;
    }
    if let Some(max_collation_tries) = optional_unsigned_param(
        context,
        "spellCorrection.maxCollationTries",
        parsed.max_collation_tries,
    )? {
        correction.max_collation_tries = max_collation_tries as usize;
    }
    // Issue #1998.
    if let Some(break_words) = parsed.break_words {
        correction.break_words = break_words;
    }
    if let Some(combine_words) = parsed.combine_words {
        correction.combine_words = combine_words;
    }
    // Issue #2004.
    correction.language_model = language_model_from_js(context, &parsed.language_model)?;
    // Issue #2019.
    if let Some(readings) = parsed.readings {
        correction.readings = readings;
    }
    set_checker_settings!(settings, &mut correction);
    Ok(Some(correction))
}

/// A total as `{ value, relation }`, the relation written as the HTTP
/// gateway, MCP and the CLI write it: `"eq"` for an exact total, `"gte"`
/// for a lower bound.
pub fn total_hits_to_json(total: TotalHits) -> serde_json::Value {
    let relation = match total.relation {
        TotalHitsRelation::Exact => "eq",
        TotalHitsRelation::AtLeast => "gte",
    };
    serde_json::json!({ "value": total.value, "relation": relation })
}

/// What a search's spell correction found, as `{ suggestions, collations,
/// replaced }`: each word of `suggestions` as a token of `Index.suggest`,
/// and each collation that found documents, best first, as `{ query,
/// totalHits, corrections: [{ token, startOffset, endOffset, word }] }`,
/// `totalHits` only when there is one (Issue #1991).
pub fn spell_correction_result_to_json(result: SpellCorrectionResult) -> serde_json::Value {
    let suggestions: Vec<serde_json::Value> =
        result.suggestions.into_iter().map(token_to_json).collect();
    let collations: Vec<serde_json::Value> = result
        .collations
        .into_iter()
        .map(collation_to_json)
        .collect();
    serde_json::json!({
        "suggestions": suggestions,
        "collations": collations,
        "replaced": result.replaced,
    })
}

/// A collation as `{ query, totalHits, corrections }` (Issue #1991).
fn collation_to_json(collation: Collation) -> serde_json::Value {
    let corrections: Vec<serde_json::Value> = collation
        .corrections
        .into_iter()
        .map(|correction| {
            serde_json::json!({
                "token": correction.token,
                "startOffset": correction.start_offset,
                "endOffset": correction.end_offset,
                "word": correction.word,
            })
        })
        .collect();
    let mut json = serde_json::json!({ "query": collation.query, "corrections": corrections });
    if let Some(total) = collation.total_hits {
        json["totalHits"] = total_hits_to_json(total);
    }
    json
}

#[cfg(test)]
mod tests {
    use wasm_bindgen_test::wasm_bindgen_test;

    use super::*;
    use crate::convert::serde_keys_testing::keys_of;

    /// The keys a `spellCorrection` takes are [`SpellCorrectionOptions`]'
    /// keys.
    #[wasm_bindgen_test]
    fn keys_are_the_struct_keys() {
        let keys: Vec<&str> = OWN_KEYS.iter().chain(SETTINGS.iter()).copied().collect();
        assert_eq!(keys_of::<SpellCorrectionOptions>(), keys);
    }
}
