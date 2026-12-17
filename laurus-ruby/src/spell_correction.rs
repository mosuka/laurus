//! The spell correction of a search (Issue #1960): the engine's
//! [`SpellCorrection`] from a search's `spell_correction:` Hash, and what
//! it found as a `Laurus::SpellCorrectionResult`.

use laurus::{Collation, SpellCorrection, SpellCorrectionResult, TermSuggestions};
use magnus::prelude::*;
use magnus::r_hash::ForEach;
use magnus::{Error, Integer, RArray, RHash, RModule, RString, Ruby, Symbol, TryConvert, Value};

use crate::phrase_suggest::language_model_from_rb;
use crate::search::RbTotalHits;
use crate::suggest::{SETTINGS, checker_options, set_checker_settings, token_to_hash};

/// The name a `spell_correction:` Hash's errors start with.
const CONTEXT: &str = "spell_correction";

/// The keys of a `spell_correction:` Hash besides the spell checker's
/// [`SETTINGS`]: the HTTP gateway's, the names of laurus's
/// `SpellCorrection` fields.
const OWN_KEYS: [&str; 9] = [
    "field",
    "suggest_below",
    "replace_below",
    "max_collations",
    "max_collation_tries",
    "break_words",
    "combine_words",
    "language_model",
    "readings",
];

/// The value of `key` in `hash`, under the Symbol or else the String key,
/// as `highlight:` is read; `None` when the key is left out or `nil`.
fn get(ruby: &Ruby, hash: RHash, key: &str) -> Option<Value> {
    hash.get(ruby.to_symbol(key))
        .or_else(|| hash.get(ruby.str_new(key)))
        .filter(|value| !value.is_nil())
}

/// Raise `ArgumentError` naming each key of `hash` that is not one of the
/// keys a `spell_correction:` Hash takes, as a Symbol or a String.
fn reject_unknown_keys(ruby: &Ruby, hash: RHash) -> Result<(), Error> {
    let mut unknown = Vec::new();
    hash.foreach(|key: Value, _value: Value| {
        let name = if let Some(symbol) = Symbol::from_value(key) {
            Some(symbol.name()?.to_string())
        } else {
            RString::from_value(key)
                .map(|string| string.to_string())
                .transpose()?
        };
        let known = name.is_some_and(|name| {
            OWN_KEYS.contains(&name.as_str()) || SETTINGS.contains(&name.as_str())
        });
        if !known {
            unknown.push(key.inspect());
        }
        Ok(ForEach::Continue)
    })?;
    if unknown.is_empty() {
        return Ok(());
    }
    let noun = if unknown.len() == 1 { "key" } else { "keys" };
    Err(Error::new(
        ruby.exception_arg_error(),
        format!("{CONTEXT}: unknown {noun}: {}", unknown.join(", ")),
    ))
}

/// Read a threshold, an Integer from 0 to `u64::MAX`.
///
/// # Errors
///
/// Raises `ArgumentError` for an Integer out of range and `TypeError` for a
/// value of another class.
fn threshold(ruby: &Ruby, value: Value, key: &str) -> Result<u64, Error> {
    let message = || {
        format!(
            "{CONTEXT}[:{key}] must be an Integer from 0 to {}, got {}",
            u64::MAX,
            value.inspect()
        )
    };
    match Integer::from_value(value) {
        Some(integer) => integer
            .to_u64()
            .map_err(|_| Error::new(ruby.exception_arg_error(), message())),
        None => Err(Error::new(ruby.exception_type_error(), message())),
    }
}

/// Read a count of collations (Issue #1991), an Integer from 0 to
/// `u32::MAX`, as the checker's counts are read.
///
/// # Errors
///
/// Raises `ArgumentError` for an Integer out of range and `TypeError` for a
/// value of another class.
fn collation_count(ruby: &Ruby, value: Value, key: &str) -> Result<usize, Error> {
    let message = || {
        format!(
            "{CONTEXT}[:{key}] must be an Integer from 0 to {}, got {}",
            u32::MAX,
            value.inspect()
        )
    };
    match Integer::from_value(value) {
        Some(integer) => integer
            .to_u32()
            .map(|n| n as usize)
            .map_err(|_| Error::new(ruby.exception_arg_error(), message())),
        None => Err(Error::new(ruby.exception_type_error(), message())),
    }
}

/// Read a switch (Issue #1998), `true` or `false`.
///
/// # Errors
///
/// Raises `TypeError` for a value of another class.
fn switch(ruby: &Ruby, value: Value, key: &str) -> Result<bool, Error> {
    if value.is_kind_of(ruby.class_true_class()) {
        Ok(true)
    } else if value.is_kind_of(ruby.class_false_class()) {
        Ok(false)
    } else {
        Err(Error::new(
            ruby.exception_type_error(),
            format!(
                "{CONTEXT}[:{key}] must be true or false, got {}",
                value.inspect()
            ),
        ))
    }
}

/// Read a search's `spell_correction:` as the HTTP gateway reads its
/// `"spell_correction"`: a Hash with any of the keys `field`,
/// `suggest_below`, `replace_below`, `max_collations`,
/// `max_collation_tries`, `break_words`, `combine_words` (Issue #1998),
/// `language_model` (Issue #2004, read by [`language_model_from_rb`]) and
/// the settings of `Index#suggest`, as
/// Symbols or Strings, each left out or `nil` keeping the
/// [`SpellCorrection`] default. An empty Hash corrects with the defaults.
/// The values are checked by the engine.
///
/// # Errors
///
/// Raises `TypeError` if `value` is not a Hash, `ArgumentError` for a key
/// it does not take, and, naming the key as `spell_correction[:num_sug]`,
/// `TypeError` for a value of the wrong type and `ArgumentError` for an
/// Integer out of range or a `suggest_mode`, `comparator` or
/// `string_distance` that is not one of the names laurus reads.
pub fn rb_to_spell_correction(value: Value) -> Result<SpellCorrection, Error> {
    let ruby = Ruby::get().expect("called from Ruby thread");
    let hash = RHash::from_value(value).ok_or_else(|| {
        Error::new(
            ruby.exception_type_error(),
            format!("{CONTEXT} must be a Hash, got {}", value.inspect()),
        )
    })?;
    reject_unknown_keys(&ruby, hash)?;
    let settings = checker_options(|name| get(&ruby, hash, name), Some(CONTEXT))?;
    let mut correction = SpellCorrection::new();
    if let Some(field) = get(&ruby, hash, "field") {
        correction.field = Some(String::try_convert(field).map_err(|_| {
            Error::new(
                ruby.exception_type_error(),
                format!(
                    "{CONTEXT}[:field] must be a String, got {}",
                    field.inspect()
                ),
            )
        })?);
    }
    if let Some(suggest_below) = get(&ruby, hash, "suggest_below") {
        correction.suggest_below = threshold(&ruby, suggest_below, "suggest_below")?;
    }
    if let Some(replace_below) = get(&ruby, hash, "replace_below") {
        correction.replace_below = threshold(&ruby, replace_below, "replace_below")?;
    }
    for key in ["max_collations", "max_collation_tries"] {
        if let Some(value) = get(&ruby, hash, key) {
            let count = collation_count(&ruby, value, key)?;
            if key == "max_collations" {
                correction.max_collations = count;
            } else {
                correction.max_collation_tries = count;
            }
        }
    }
    if let Some(value) = get(&ruby, hash, "break_words") {
        correction.break_words = switch(&ruby, value, "break_words")?;
    }
    if let Some(value) = get(&ruby, hash, "combine_words") {
        correction.combine_words = switch(&ruby, value, "combine_words")?;
    }
    // Issue #2004.
    if let Some(value) = get(&ruby, hash, "language_model") {
        correction.language_model = Some(language_model_from_rb(
            value,
            &format!("{CONTEXT}[:language_model]"),
        )?);
    }
    // Issue #2019.
    if let Some(value) = get(&ruby, hash, "readings") {
        correction.readings = switch(&ruby, value, "readings")?;
    }
    set_checker_settings!(settings, &mut correction);
    Ok(correction)
}

/// What a search's spell correction found (`Laurus::SpellCorrectionResult`,
/// Issue #1960), in the response's `spell_correction` when the search asked
/// for a correction.
///
/// Attributes:
///   - `suggestions` (Array of Hash): For each word of the query string
///     that was checked, in the order of the query, a Hash of the shape of
///     a token of `Index#suggest`: `"field"`, `"token"`, its byte offsets in
///     the query string (`"start_offset"`, `"end_offset"`, in UTF-8) and its
///     `"suggestions"`, best first, each with `"word"`, `"score"` and
///     `"freq"`. Empty when the search found enough documents not to ask.
///   - `collations` (Array of Hash): The collations that found documents,
///     best first, at most `max_collations` (Issue #1991); empty when the
///     search found enough documents not to ask, or none found any. Each
///     is a Hash of `"query"`, the query string with some of its words
///     replaced; `"total_hits"`, its total as a `TotalHits`, counted as
///     `track_total_hits:` asks, `nil` when it asks for none; and
///     `"corrections"`, the words it replaced, each a Hash of `"token"`,
///     its byte offsets in the query string (`"start_offset"`,
///     `"end_offset"`) and the `"word"` put in its place.
///   - `replaced` (true | false): Whether the response's results and total
///     are those of the first collation (`replace_below`).
#[magnus::wrap(class = "Laurus::SpellCorrectionResult")]
pub struct RbSpellCorrectionResult {
    suggestions: Vec<TermSuggestions>,
    collations: Vec<Collation>,
    replaced: bool,
}

/// A collation as a Hash with String keys: `"query"`, `"total_hits"` (a
/// `TotalHits` or nil) and `"corrections"` (Issue #1991).
fn collation_to_hash(ruby: &Ruby, collation: &Collation) -> Result<RHash, Error> {
    let corrections = ruby.ary_new_capa(collation.corrections.len());
    for correction in &collation.corrections {
        let entry = ruby.hash_new();
        entry.aset(ruby.str_new("token"), correction.token.as_str())?;
        entry.aset(ruby.str_new("start_offset"), correction.start_offset)?;
        entry.aset(ruby.str_new("end_offset"), correction.end_offset)?;
        entry.aset(ruby.str_new("word"), correction.word.as_str())?;
        corrections.push(entry)?;
    }
    let hash = ruby.hash_new();
    hash.aset(ruby.str_new("query"), collation.query.as_str())?;
    let total_hits = match collation.total_hits {
        Some(total) => ruby.into_value(RbTotalHits::from(total)),
        None => ruby.qnil().as_value(),
    };
    hash.aset(ruby.str_new("total_hits"), total_hits)?;
    hash.aset(ruby.str_new("corrections"), corrections)?;
    Ok(hash)
}

impl RbSpellCorrectionResult {
    /// Return the suggestions for each word as an Array of Hash.
    fn suggestions(&self) -> Result<RArray, Error> {
        let ruby = Ruby::get().expect("called from Ruby thread");
        let arr = ruby.ary_new_capa(self.suggestions.len());
        for token in &self.suggestions {
            arr.push(token_to_hash(token)?)?;
        }
        Ok(arr)
    }

    /// Return the collations as an Array of Hash, best first.
    fn collations(&self) -> Result<RArray, Error> {
        let ruby = Ruby::get().expect("called from Ruby thread");
        let arr = ruby.ary_new_capa(self.collations.len());
        for collation in &self.collations {
            arr.push(collation_to_hash(&ruby, collation)?)?;
        }
        Ok(arr)
    }

    /// Return whether the response's results are the first collation's.
    fn replaced(&self) -> bool {
        self.replaced
    }

    fn inspect(&self) -> String {
        format!(
            "SpellCorrectionResult(suggestions={}, collations={}, replaced={})",
            self.suggestions.len(),
            self.collations.len(),
            self.replaced
        )
    }
}

impl From<SpellCorrectionResult> for RbSpellCorrectionResult {
    fn from(result: SpellCorrectionResult) -> Self {
        Self {
            suggestions: result.suggestions,
            collations: result.collations,
            replaced: result.replaced,
        }
    }
}

/// Define `Laurus::SpellCorrectionResult`.
pub fn define(ruby: &Ruby, module: &RModule) -> Result<(), Error> {
    let class = module.define_class("SpellCorrectionResult", ruby.class_object())?;
    class.define_method(
        "suggestions",
        magnus::method!(RbSpellCorrectionResult::suggestions, 0),
    )?;
    class.define_method(
        "collations",
        magnus::method!(RbSpellCorrectionResult::collations, 0),
    )?;
    class.define_method(
        "replaced",
        magnus::method!(RbSpellCorrectionResult::replaced, 0),
    )?;
    class.define_method(
        "inspect",
        magnus::method!(RbSpellCorrectionResult::inspect, 0),
    )?;
    class.define_method("to_s", magnus::method!(RbSpellCorrectionResult::inspect, 0))?;
    Ok(())
}
