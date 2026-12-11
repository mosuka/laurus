//! The spell correction of a search (Issue #1960): the engine's
//! [`SpellCorrection`] from a search's `spellCorrection` object, and what
//! it found as the response's `spellCorrection`.

use laurus::{SpellCorrection, SpellCorrectionResult, TotalHits, TotalHitsRelation};
use wasm_bindgen::JsValue;

use crate::convert::{optional_unsigned_param, reject_unknown_keys};
use crate::suggest::{
    KEYS as SETTINGS, invalid, read_checker_options, serde_message, set_checker_settings,
    token_to_json,
};

/// The keys of a `spellCorrection` object besides the spell checker's
/// settings: the fields of laurus's `SpellCorrection` in camelCase.
const OWN_KEYS: [&str; 3] = ["field", "suggestBelow", "replaceBelow"];

/// The options of a search's spell correction, the fields of laurus's
/// `SpellCorrection` in camelCase: `field`, `suggestBelow`, `replaceBelow`
/// and the settings of `Index.suggest`. One left out, `undefined` or
/// `null` keeps its default.
///
/// It is read straight from the JS object, as `Index.suggest`'s options
/// are, so that `NaN` reaches the checks; a key it does not declare is
/// refused by [`reject_unknown_keys`].
#[derive(Default, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct SpellCorrectionOptions {
    field: Option<String>,
    suggest_below: Option<f64>,
    replace_below: Option<f64>,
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
/// mode or comparator name laurus does not read.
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

/// What a search's spell correction found, as `{ suggestions, collation,
/// collationTotalHits, replaced }`: each word of `suggestions` as a token
/// of `Index.suggest`, and `collation` and `collationTotalHits` only when
/// there are.
pub fn spell_correction_result_to_json(result: SpellCorrectionResult) -> serde_json::Value {
    let suggestions: Vec<serde_json::Value> =
        result.suggestions.into_iter().map(token_to_json).collect();
    let mut json = serde_json::json!({ "suggestions": suggestions, "replaced": result.replaced });
    // Issue #1991: the best collation, the only one a binding asks for
    // until it takes the settings that ask for more.
    if let Some(best) = result.collations.into_iter().next() {
        json["collation"] = serde_json::json!(best.query);
        if let Some(total) = best.total_hits {
            json["collationTotalHits"] = total_hits_to_json(total);
        }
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
