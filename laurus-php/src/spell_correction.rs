//! The spell correction of a search (Issue #1960): the engine's
//! [`SpellCorrection`] from a search's `$spellCorrection` array, and what it
//! found as a `Laurus\SpellCorrectionResult`.

use ext_php_rs::convert::IntoZval;
use ext_php_rs::prelude::*;
use ext_php_rs::types::array::ArrayKey;
use ext_php_rs::types::{ZendHashTable, Zval};
use ext_php_rs::zend::ce;
use laurus::{
    Collation, SpellCorrection, SpellCorrectionResult, StringDistance, SuggestMode,
    SuggestWordComparator, TermSuggestions,
};

use crate::convert::unsigned_param;
use crate::phrase_suggest::language_model_from_zval;
use crate::search::PhpTotalHits;
use crate::suggest::{CheckerOptions, insert, long, set_checker_settings, tokens_to_zval};

/// The keys of a `$spellCorrection` array: the HTTP gateway's, the names of
/// laurus's `SpellCorrection` fields.
const KEYS: [&str; 21] = [
    "field",
    "suggest_below",
    "replace_below",
    "num_sug",
    "suggest_mode",
    "max_edits",
    "min_prefix",
    "max_inspections",
    "accuracy",
    "threshold_frequency",
    "min_query_length",
    "max_query_length",
    "max_query_frequency",
    "comparator",
    "max_collations",
    "max_collation_tries",
    "string_distance",
    "break_words",
    "combine_words",
    "language_model",
    "readings",
];

/// An exception of `class`, its message starting with `context`.
pub(crate) fn error(
    context: &str,
    message: String,
    class: &'static ext_php_rs::zend::ClassEntry,
) -> PhpException {
    PhpException::new(format!("{context}: {message}"), 0, class)
}

/// The values of an associative array such as `$spellCorrection`, read as
/// they are, without PHP's type juggling, as `$trackTotalHits` is read:
/// `"3"` is not an int.
pub(crate) struct Values<'a> {
    /// The method, such as `Index::search`, which starts each error.
    pub(crate) context: &'a str,
    /// How the errors name the array: `spellCorrection`, or
    /// `spellCorrection['language_model']` for one inside it (Issue #2004).
    pub(crate) path: &'a str,
    pub(crate) table: &'a ext_php_rs::types::ZendHashTable,
}

impl Values<'_> {
    /// How a key is named in an error: `spellCorrection['num_sug']`.
    pub(crate) fn label(&self, key: &str) -> String {
        format!("{}['{key}']", self.path)
    }

    /// The value of `key`, `None` when it is left out or `null`.
    pub(crate) fn get(&self, key: &str) -> Option<&Zval> {
        self.table.get(key).filter(|zv| !zv.is_null())
    }

    /// The `\TypeError` of a value of the wrong type.
    fn wrong_type(&self, key: &str, expected: &str, zv: &Zval) -> PhpException {
        error(
            self.context,
            format!(
                "{} must be {expected}, got a value of type {:?}",
                self.label(key),
                zv.get_type()
            ),
            ce::type_error(),
        )
    }

    /// An int that fits `T`.
    fn int<T: TryFrom<i64>>(&self, key: &str) -> PhpResult<Option<T>> {
        self.get(key)
            .map(|zv| match zv.long() {
                Some(n) => unsigned_param::<T>(self.context, &self.label(key), n),
                None => Err(self.wrong_type(key, "an int", zv)),
            })
            .transpose()
    }

    /// A count, an int from 0 to `u32::MAX`, as `Index::suggest` reads its
    /// counts.
    pub(crate) fn count(&self, key: &str) -> PhpResult<Option<usize>> {
        Ok(self.int::<u32>(key)?.map(|n| n as usize))
    }

    /// A float or an int.
    pub(crate) fn number(&self, key: &str) -> PhpResult<Option<f32>> {
        Ok(self.float(key)?.map(|n| n as f32))
    }

    /// A float or an int, as a double (Issue #2004: a smoothing's
    /// settings).
    pub(crate) fn float(&self, key: &str) -> PhpResult<Option<f64>> {
        self.get(key)
            .map(|zv| match (zv.double(), zv.long()) {
                (Some(n), _) => Ok(n),
                (None, Some(n)) => Ok(n as f64),
                (None, None) => Err(self.wrong_type(key, "a float or an int", zv)),
            })
            .transpose()
    }

    /// A bool (Issue #1998).
    fn switch(&self, key: &str) -> PhpResult<Option<bool>> {
        self.get(key)
            .map(|zv| zv.bool().ok_or_else(|| self.wrong_type(key, "a bool", zv)))
            .transpose()
    }

    /// A string.
    pub(crate) fn string(&self, key: &str) -> PhpResult<Option<String>> {
        self.get(key)
            .map(|zv| {
                zv.string()
                    .ok_or_else(|| self.wrong_type(key, "a string", zv))
            })
            .transpose()
    }

    /// A name, read by `parse` as laurus reads it (in any ASCII case).
    fn named<T>(&self, key: &str, parse: fn(&str) -> laurus::Result<T>) -> PhpResult<Option<T>> {
        self.string(key)?
            .map(|name| {
                parse(&name).map_err(|e| {
                    error(
                        self.context,
                        format!("{}: {e}", self.label(key)),
                        ce::value_error(),
                    )
                })
            })
            .transpose()
    }
}

/// Throw `\ValueError` for the first key of `table`, the array `path` names
/// (`spellCorrection`), that is not one of `keys`, `context` (such as
/// `Index::search`) starting the error. An int key is named as its number.
pub(crate) fn reject_unknown_keys(
    context: &str,
    table: &ZendHashTable,
    path: &str,
    keys: &[&str],
) -> PhpResult<()> {
    for (key, _) in table.iter() {
        let name = match key {
            ArrayKey::String(name) => name,
            ArrayKey::Str(name) => name.to_string(),
            ArrayKey::ZendString(name) => name.as_str().unwrap_or("").to_string(),
            ArrayKey::Long(index) => index.to_string(),
        };
        if !keys.contains(&name.as_str()) {
            return Err(error(
                context,
                format!(
                    "unknown key '{name}' in {path}, expected one of {}",
                    keys.join(", ")
                ),
                ce::value_error(),
            ));
        }
    }
    Ok(())
}

/// Read a search's `$spellCorrection` as the HTTP gateway reads its
/// `"spell_correction"`: an associative array with any of the keys
/// `field`, `suggest_below`, `replace_below`, `max_collations`,
/// `max_collation_tries`, `break_words`, `combine_words` (Issue #1998),
/// `language_model` (Issue #2004, read by [`language_model_from_zval`])
/// and the settings of
/// `Index::suggest` in snake_case (`num_sug`, `suggest_mode`, ...), each
/// left out or `null` keeping the [`SpellCorrection`] default; `null` for
/// the whole is no correction. An empty array corrects with the defaults.
/// The values are checked by the engine.
///
/// The counts are ints from 0 to 4294967295, as `Index::suggest` reads
/// them, and `suggest_below` and `replace_below` ints from 0 up.
///
/// # Arguments
///
/// * `context` - The method the array was passed to, such as
///   `Index::search`, which starts each error.
/// * `value` - The `$spellCorrection` passed.
///
/// # Errors
///
/// Throws `\TypeError` if `value` is not an array, `\ValueError` for a key
/// it does not take, and, naming the key as `spellCorrection['num_sug']`,
/// `\TypeError` for a value of the wrong type and `\ValueError` for an int
/// out of range or a `suggest_mode`, `comparator` or `string_distance` that
/// is not one of the names laurus reads.
pub fn parse_spell_correction(
    context: &str,
    value: Option<&Zval>,
) -> PhpResult<Option<SpellCorrection>> {
    let Some(zv) = value.filter(|zv| !zv.is_null()) else {
        return Ok(None);
    };
    let Some(table) = zv.array() else {
        return Err(error(
            context,
            format!(
                "spellCorrection must be an array, got a value of type {:?}",
                zv.get_type()
            ),
            ce::type_error(),
        ));
    };
    reject_unknown_keys(context, table, "spellCorrection", &KEYS)?;
    let values = Values {
        context,
        path: "spellCorrection",
        table,
    };
    let settings = CheckerOptions {
        num_sug: values.count("num_sug")?,
        suggest_mode: values.named("suggest_mode", |name| name.parse::<SuggestMode>())?,
        max_edits: values.count("max_edits")?.map(|n| n as u32),
        min_prefix: values.count("min_prefix")?,
        max_inspections: values.count("max_inspections")?,
        accuracy: values.number("accuracy")?,
        threshold_frequency: values.number("threshold_frequency")?,
        min_query_length: values.count("min_query_length")?,
        max_query_length: values.count("max_query_length")?,
        max_query_frequency: values.number("max_query_frequency")?,
        comparator: values.named("comparator", |name| name.parse::<SuggestWordComparator>())?,
        string_distance: values.named("string_distance", |name| name.parse::<StringDistance>())?,
    };
    let mut correction = SpellCorrection::new();
    correction.field = values.string("field")?;
    if let Some(suggest_below) = values.int::<u64>("suggest_below")? {
        correction.suggest_below = suggest_below;
    }
    if let Some(replace_below) = values.int::<u64>("replace_below")? {
        correction.replace_below = replace_below;
    }
    // Issue #1991.
    if let Some(max_collations) = values.count("max_collations")? {
        correction.max_collations = max_collations;
    }
    if let Some(max_collation_tries) = values.count("max_collation_tries")? {
        correction.max_collation_tries = max_collation_tries;
    }
    // Issue #1998.
    if let Some(break_words) = values.switch("break_words")? {
        correction.break_words = break_words;
    }
    if let Some(combine_words) = values.switch("combine_words")? {
        correction.combine_words = combine_words;
    }
    // Issue #2004.
    if let Some(model) = values.get("language_model") {
        correction.language_model = Some(language_model_from_zval(
            context,
            model,
            &values.label("language_model"),
        )?);
    }
    // Issue #2019.
    if let Some(readings) = values.switch("readings")? {
        correction.readings = readings;
    }
    set_checker_settings!(settings, &mut correction);
    Ok(Some(correction))
}

/// What a search's spell correction found (`Laurus\SpellCorrectionResult`,
/// Issue #1960), from the response's `getSpellCorrection()` when the search
/// asked for a correction.
///
/// Methods:
///   - `getSuggestions()` (array): For each word of the query string that
///     was checked, in the order of the query, an array of the shape of a
///     token of `Index::suggest`: `'field'`, `'token'`, its byte offsets in
///     the query string (`'startOffset'`, `'endOffset'`, in UTF-8) and its
///     `'suggestions'`, best first, each with `'word'`, `'score'` and
///     `'freq'`. Empty when the search found enough documents not to ask.
///   - `getCollations()` (array): The collations that found documents,
///     best first, at most `max_collations` (Issue #1991); empty when the
///     search found enough documents not to ask, or none found any. Each
///     is an array of `'query'`, the query string with some of its words
///     replaced; `'totalHits'`, its total as a `TotalHits`, counted as
///     `$trackTotalHits` asks, null when it asks for none; and
///     `'corrections'`, the words it replaced, each an array of `'token'`,
///     its byte offsets in the query string (`'startOffset'`,
///     `'endOffset'`) and the `'word'` put in its place.
///   - `isReplaced()` (bool): Whether the response's results and total are
///     those of the first collation (`replace_below`).
#[php_class]
#[php(name = "Laurus\\SpellCorrectionResult")]
pub struct PhpSpellCorrectionResult {
    suggestions: Vec<TermSuggestions>,
    collations: Vec<Collation>,
    replaced: bool,
}

/// A collation as `['query', 'totalHits', 'corrections' => [['token',
/// 'startOffset', 'endOffset', 'word']]]`, with the camelCase keys of
/// [`tokens_to_zval`] (Issue #1991).
fn collation_to_zval(collation: &Collation) -> PhpResult<Zval> {
    let mut corrections = ZendHashTable::new();
    for correction in &collation.corrections {
        let mut entry = ZendHashTable::new();
        let mut token = Zval::new();
        token.set_string(&correction.token, false)?;
        insert(&mut entry, "token", token)?;
        insert(
            &mut entry,
            "startOffset",
            long(correction.start_offset as i64),
        )?;
        insert(&mut entry, "endOffset", long(correction.end_offset as i64))?;
        let mut word = Zval::new();
        word.set_string(&correction.word, false)?;
        insert(&mut entry, "word", word)?;
        let mut entry_zv = Zval::new();
        entry_zv.set_hashtable(entry);
        corrections
            .push(entry_zv)
            .map_err(|_| PhpException::from("failed to push a correction".to_string()))?;
    }
    let mut table = ZendHashTable::new();
    let mut query = Zval::new();
    query.set_string(&collation.query, false)?;
    insert(&mut table, "query", query)?;
    let total_hits = match collation.total_hits {
        Some(total) => PhpTotalHits::from(total).into_zval(false)?,
        None => {
            let mut null = Zval::new();
            null.set_null();
            null
        }
    };
    insert(&mut table, "totalHits", total_hits)?;
    let mut corrections_zv = Zval::new();
    corrections_zv.set_hashtable(corrections);
    insert(&mut table, "corrections", corrections_zv)?;
    let mut zval = Zval::new();
    zval.set_hashtable(table);
    Ok(zval)
}

#[php_impl]
impl PhpSpellCorrectionResult {
    /// Return the suggestions for each word as an array.
    pub fn get_suggestions(&self) -> PhpResult<Zval> {
        tokens_to_zval(&self.suggestions)
    }

    /// Return the collations as an array, best first.
    pub fn get_collations(&self) -> PhpResult<Zval> {
        let mut list = ZendHashTable::new();
        for collation in &self.collations {
            list.push(collation_to_zval(collation)?)
                .map_err(|_| PhpException::from("failed to push a collation".to_string()))?;
        }
        let mut zval = Zval::new();
        zval.set_hashtable(list);
        Ok(zval)
    }

    /// Return whether the response's results are the first collation's.
    pub fn is_replaced(&self) -> bool {
        self.replaced
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "SpellCorrectionResult(suggestions={}, collations={}, replaced={})",
            self.suggestions.len(),
            self.collations.len(),
            self.replaced
        )
    }
}

impl From<SpellCorrectionResult> for PhpSpellCorrectionResult {
    fn from(result: SpellCorrectionResult) -> Self {
        Self {
            suggestions: result.suggestions,
            collations: result.collations,
            replaced: result.replaced,
        }
    }
}
