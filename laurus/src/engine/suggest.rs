//! Spelling suggestions for a text from the terms of a field, as
//! Elasticsearch's term suggester gives them (Issue #1945).
//!
//! [`Engine::suggest`](super::Engine::suggest) analyzes a request's text with
//! the field's analyzer and suggests corrections for each token with
//! [`DirectSpellChecker`], all from one snapshot of the index. This module
//! holds the request, the response, and the checks that do not touch the
//! stores.

use crate::analysis::token::Token;
use crate::engine::schema::{FieldOption, RESERVED_ID_FIELD, Schema};
use crate::error::{LaurusError, Result};
use crate::lexical::search::features::spell_correct::TermSuggestions;
use crate::spelling::{
    DirectSpellChecker, StringDistance, SuggestMode, SuggestWord, SuggestWordComparator,
};

/// A request for spelling suggestions: the text to correct, the field whose
/// terms are suggested, and [`DirectSpellChecker`]'s settings.
///
/// The settings have [`DirectSpellChecker`]'s names and defaults; the number
/// of suggestions per token defaults to 5 and the mode to
/// [`SuggestMode::WhenNotInIndex`], as in Elasticsearch's term suggester.
/// [`Engine::suggest`](super::Engine::suggest) checks them.
///
/// # Example
///
/// ```
/// use laurus::{SuggestMode, SuggestRequest};
///
/// let request = SuggestRequest::new("title", "serch engne")
///     .num_sug(3)
///     .suggest_mode(SuggestMode::Always);
/// assert_eq!(request.num_sug, 3);
/// assert_eq!(request.max_edits, 2);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct SuggestRequest {
    /// The Text field whose terms are suggested; the text is analyzed with
    /// its analyzer.
    pub field: String,
    /// The text to correct. Each token the field's analyzer gives gets its
    /// own suggestions.
    pub text: String,
    /// The most suggestions per token, 1 or more. Defaults to 5.
    pub num_sug: usize,
    /// When a token gets suggestions. Defaults to
    /// [`SuggestMode::WhenNotInIndex`].
    pub suggest_mode: SuggestMode,
    /// See [`DirectSpellChecker::max_edits`].
    pub max_edits: u32,
    /// See [`DirectSpellChecker::min_prefix`].
    pub min_prefix: usize,
    /// See [`DirectSpellChecker::max_inspections`]. 1 or more: 0 would
    /// give no suggestions, where Lucene fails with an exception.
    pub max_inspections: usize,
    /// See [`DirectSpellChecker::accuracy`]. Must be finite.
    pub accuracy: f32,
    /// See [`DirectSpellChecker::threshold_frequency`]. Must be finite.
    pub threshold_frequency: f32,
    /// See [`DirectSpellChecker::min_query_length`].
    pub min_query_length: usize,
    /// See [`DirectSpellChecker::max_query_length`]; `None`, the default,
    /// sets no limit.
    pub max_query_length: Option<usize>,
    /// See [`DirectSpellChecker::max_query_frequency`]. Must be finite.
    pub max_query_frequency: f32,
    /// See [`DirectSpellChecker::comparator`].
    pub comparator: SuggestWordComparator,
    /// See [`DirectSpellChecker::string_distance`] (Issue #1994).
    pub string_distance: StringDistance,
}

impl SuggestRequest {
    /// The default [`num_sug`](Self::num_sug), Elasticsearch's default
    /// `size`.
    pub const DEFAULT_NUM_SUG: usize = 5;

    /// Suggest corrections for `text` from the terms of `field`, with the
    /// default settings.
    ///
    /// # Arguments
    ///
    /// * `field` - The Text field whose terms are suggested.
    /// * `text` - The text to correct.
    pub fn new(field: impl Into<String>, text: impl Into<String>) -> Self {
        let defaults = DirectSpellChecker::default();
        Self {
            field: field.into(),
            text: text.into(),
            num_sug: Self::DEFAULT_NUM_SUG,
            suggest_mode: SuggestMode::default(),
            max_edits: defaults.max_edits(),
            min_prefix: defaults.min_prefix(),
            max_inspections: defaults.max_inspections(),
            accuracy: defaults.accuracy(),
            threshold_frequency: defaults.threshold_frequency(),
            min_query_length: defaults.min_query_length(),
            max_query_length: None,
            max_query_frequency: defaults.max_query_frequency(),
            comparator: defaults.comparator(),
            string_distance: defaults.string_distance(),
        }
    }

    /// Set [`num_sug`](Self::num_sug).
    pub fn num_sug(mut self, num_sug: usize) -> Self {
        self.num_sug = num_sug;
        self
    }

    /// Set [`suggest_mode`](Self::suggest_mode).
    pub fn suggest_mode(mut self, suggest_mode: SuggestMode) -> Self {
        self.suggest_mode = suggest_mode;
        self
    }

    /// Set [`max_edits`](Self::max_edits).
    pub fn max_edits(mut self, max_edits: u32) -> Self {
        self.max_edits = max_edits;
        self
    }

    /// Set [`min_prefix`](Self::min_prefix).
    pub fn min_prefix(mut self, min_prefix: usize) -> Self {
        self.min_prefix = min_prefix;
        self
    }

    /// Set [`max_inspections`](Self::max_inspections).
    pub fn max_inspections(mut self, max_inspections: usize) -> Self {
        self.max_inspections = max_inspections;
        self
    }

    /// Set [`accuracy`](Self::accuracy).
    pub fn accuracy(mut self, accuracy: f32) -> Self {
        self.accuracy = accuracy;
        self
    }

    /// Set [`threshold_frequency`](Self::threshold_frequency).
    pub fn threshold_frequency(mut self, threshold_frequency: f32) -> Self {
        self.threshold_frequency = threshold_frequency;
        self
    }

    /// Set [`min_query_length`](Self::min_query_length).
    pub fn min_query_length(mut self, min_query_length: usize) -> Self {
        self.min_query_length = min_query_length;
        self
    }

    /// Limit [`max_query_length`](Self::max_query_length) to
    /// `max_query_length` code points.
    pub fn max_query_length(mut self, max_query_length: usize) -> Self {
        self.max_query_length = Some(max_query_length);
        self
    }

    /// Set [`max_query_frequency`](Self::max_query_frequency).
    pub fn max_query_frequency(mut self, max_query_frequency: f32) -> Self {
        self.max_query_frequency = max_query_frequency;
        self
    }

    /// Set [`comparator`](Self::comparator).
    pub fn comparator(mut self, comparator: SuggestWordComparator) -> Self {
        self.comparator = comparator;
        self
    }

    /// Set [`string_distance`](Self::string_distance).
    pub fn string_distance(mut self, string_distance: StringDistance) -> Self {
        self.string_distance = string_distance;
        self
    }

    /// The checker these settings describe, the one place they are checked.
    ///
    /// [`DirectSpellChecker`]'s setters check what they check. The minimum
    /// query length is set before the maximum, so that a maximum below the
    /// default minimum is accepted with a smaller minimum. The text is
    /// analyzed before it is checked, so the tokens are not lowercased
    /// again, as in Elasticsearch.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] if `num_sug` or
    /// `max_inspections` is 0, if `accuracy`, `threshold_frequency` or
    /// `max_query_frequency` is not finite, or if a setter refuses its value.
    pub(super) fn checker(&self) -> Result<DirectSpellChecker> {
        if self.num_sug == 0 {
            return Err(invalid("num_sug must be 1 or more, got 0".to_string()));
        }
        self.settings().checker(invalid)
    }

    /// The request's settings of the checker.
    fn settings(&self) -> CheckerSettings {
        CheckerSettings {
            max_edits: self.max_edits,
            min_prefix: self.min_prefix,
            max_inspections: self.max_inspections,
            accuracy: self.accuracy,
            threshold_frequency: self.threshold_frequency,
            min_query_length: self.min_query_length,
            max_query_length: self.max_query_length,
            max_query_frequency: self.max_query_frequency,
            comparator: self.comparator,
            string_distance: self.string_distance,
        }
    }
}

/// The settings of [`DirectSpellChecker`] a request carries, as
/// [`SuggestRequest`] and a search's
/// [`SpellCorrection`](super::spell_correction::SpellCorrection) do
/// (Issue #1960), checked in one place.
#[derive(Debug, Clone, Copy)]
pub(super) struct CheckerSettings {
    pub(super) max_edits: u32,
    pub(super) min_prefix: usize,
    pub(super) max_inspections: usize,
    pub(super) accuracy: f32,
    pub(super) threshold_frequency: f32,
    pub(super) min_query_length: usize,
    pub(super) max_query_length: Option<usize>,
    pub(super) max_query_frequency: f32,
    pub(super) comparator: SuggestWordComparator,
    pub(super) string_distance: StringDistance,
}

impl CheckerSettings {
    /// The checker, with its lowercasing turned off: the tokens it gets are
    /// analyzed already.
    ///
    /// # Arguments
    ///
    /// * `invalid` - Makes the error of a refused setting, naming the
    ///   request it belongs to.
    ///
    /// # Errors
    ///
    /// Returns what `invalid` makes if `max_inspections` is 0, if
    /// `accuracy`, `threshold_frequency` or `max_query_frequency` is not
    /// finite, or if a setter of [`DirectSpellChecker`] refuses its value.
    pub(super) fn checker(self, invalid: fn(String) -> LaurusError) -> Result<DirectSpellChecker> {
        if self.max_inspections == 0 {
            return Err(invalid(
                "max_inspections must be 1 or more, got 0".to_string(),
            ));
        }
        for (name, value) in [
            ("accuracy", self.accuracy),
            ("threshold_frequency", self.threshold_frequency),
            ("max_query_frequency", self.max_query_frequency),
        ] {
            if !value.is_finite() {
                return Err(invalid(format!("{name} must be finite, got {value}")));
            }
        }
        self.build().map_err(|error| match error {
            LaurusError::InvalidArgument(reason) => invalid(reason),
            other => other,
        })
    }

    /// The checker, through [`DirectSpellChecker`]'s setters.
    fn build(self) -> Result<DirectSpellChecker> {
        let mut checker = DirectSpellChecker::default()
            .with_max_edits(self.max_edits)?
            .with_min_prefix(self.min_prefix)
            .with_max_inspections(self.max_inspections)
            .with_accuracy(self.accuracy)
            .with_threshold_frequency(self.threshold_frequency)?
            .with_min_query_length(self.min_query_length)?;
        if let Some(max_query_length) = self.max_query_length {
            checker = checker.with_max_query_length(max_query_length)?;
        }
        Ok(checker
            .with_max_query_frequency(self.max_query_frequency)?
            .with_comparator(self.comparator)
            .with_string_distance(self.string_distance)
            .with_lower_case_terms(false))
    }
}

/// The suggestions for a [`SuggestRequest`]'s text.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SuggestResponse {
    /// One entry per token of the text, in the order the field's analyzer
    /// gives them; a token without suggestions has none.
    pub tokens: Vec<TermSuggestions>,
}

impl SuggestResponse {
    /// The response for `tokens` of `field`, each with its `words`; a token
    /// past the end of `words` (there is no index reader) has none.
    pub(super) fn new(field: &str, tokens: Vec<Token>, words: Vec<Vec<SuggestWord>>) -> Self {
        let mut words = words.into_iter();
        Self {
            tokens: tokens
                .into_iter()
                .map(|token| TermSuggestions {
                    field: field.to_string(),
                    token: token.text,
                    start_offset: token.start_offset,
                    end_offset: token.end_offset,
                    words: words.next().unwrap_or_default(),
                })
                .collect(),
        }
    }
}

/// Check that `field` is an indexed Text field: suggestions come from the
/// analyzed words a Text field indexes.
///
/// # Errors
///
/// Returns [`LaurusError::InvalidArgument`] for a field the schema does not
/// have; for `_id`, whose terms are the document ids; for a field that is
/// not a Text field, whose terms are not analyzed words (numbers, dates,
/// points, bytes) or which has none (a vector field); and for a Text field
/// with `indexed: false`, which has no terms.
pub(super) fn validate_field(schema: &Schema, field: &str) -> Result<()> {
    field_problem(schema, field).map_or(Ok(()), |reason| Err(invalid(reason)))
}

/// Why `field` has no words to suggest, as [`validate_field`] refuses it, or
/// `None` for an indexed Text field.
pub(super) fn field_problem(schema: &Schema, field: &str) -> Option<String> {
    if field == RESERVED_ID_FIELD {
        return Some(format!(
            "field '{field}' holds the document ids; suggestions come from the words of a Text \
             field"
        ));
    }
    match schema.fields.get(field) {
        Some(FieldOption::Text(option)) if option.indexed => None,
        Some(FieldOption::Text(_)) => Some(format!(
            "field '{field}' is not indexed, so it has no terms to suggest"
        )),
        Some(_) => Some(format!(
            "field '{field}' is not a Text field; suggestions come from the words of a Text field"
        )),
        None => Some(format!("unknown field '{field}'")),
    }
}

/// Why `field` cannot give the terms that read as a word (Issue #2019),
/// or `None` for an indexed Text field that records readings: the reading
/// candidates come from its counts, which a field without
/// [`TextOption::readings`](crate::lexical::core::field::TextOption::readings)
/// does not keep. Called after [`field_problem`], so a field it refuses
/// is not asked about here.
pub(super) fn readings_problem(schema: &Schema, field: &str) -> Option<String> {
    match schema.fields.get(field) {
        Some(FieldOption::Text(option)) if option.readings => None,
        _ => Some(format!(
            "field '{field}' records no readings; set `readings` on it, with an analyzer that \
             gives readings, to suggest the terms that read as a word does"
        )),
    }
}

fn invalid(reason: String) -> LaurusError {
    LaurusError::invalid_argument(format!("suggest: {reason}"))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::data::Document;
    use crate::engine::Engine;
    use crate::storage::Storage;
    use crate::storage::memory::MemoryStorage;

    /// A request takes the checker's defaults, 5 suggestions per token and
    /// the mode Elasticsearch's term suggester defaults to, and the checker
    /// does not lowercase the analyzed tokens again.
    #[test]
    fn a_request_takes_the_checkers_defaults() {
        let request = SuggestRequest::new("body", "text");
        assert_eq!(request.num_sug, 5);
        assert_eq!(request.suggest_mode, SuggestMode::WhenNotInIndex);
        // The checker's default order, not Lucene's (Issue #1944).
        assert_eq!(request.comparator, SuggestWordComparator::NoisyChannel);
        // Lucene's internal edit distance (Issue #1994).
        assert_eq!(request.string_distance, StringDistance::Internal);
        assert_eq!(
            request.checker().unwrap(),
            DirectSpellChecker::default().with_lower_case_terms(false)
        );
    }

    /// Every setting reaches the checker.
    #[test]
    fn the_checker_has_every_setting() {
        let checker = SuggestRequest::new("body", "text")
            .max_edits(1)
            .min_prefix(2)
            .max_inspections(7)
            .accuracy(0.25)
            .threshold_frequency(3.0)
            .min_query_length(2)
            .max_query_length(9)
            .max_query_frequency(0.5)
            .comparator(SuggestWordComparator::Frequency)
            .string_distance(StringDistance::JaroWinkler)
            .checker()
            .unwrap();
        assert_eq!(checker.max_edits(), 1);
        assert_eq!(checker.min_prefix(), 2);
        assert_eq!(checker.max_inspections(), 7);
        assert_eq!(checker.accuracy(), 0.25);
        assert_eq!(checker.threshold_frequency(), 3.0);
        assert_eq!(checker.min_query_length(), 2);
        assert_eq!(checker.max_query_length(), 9);
        assert_eq!(checker.max_query_frequency(), 0.5);
        assert_eq!(checker.comparator(), SuggestWordComparator::Frequency);
        assert_eq!(checker.string_distance(), StringDistance::JaroWinkler);
        assert!(!checker.lower_case_terms());
    }

    /// What the checker's setters refuse is refused, and so are no
    /// suggestions per token, no inspections, and settings that are not
    /// finite: the setters take NaN, which would let every candidate past
    /// the accuracy check or refuse every word the index holds. Every error
    /// names the request.
    #[test]
    fn the_checker_refuses_invalid_settings() {
        let request = || SuggestRequest::new("body", "text");
        let cases = [
            ("max_edits 0", request().max_edits(0)),
            ("max_edits 3", request().max_edits(3)),
            ("threshold 1.5", request().threshold_frequency(1.5)),
            (
                "max_query_frequency 2.5",
                request().max_query_frequency(2.5),
            ),
            (
                "max below min",
                request().min_query_length(5).max_query_length(3),
            ),
            ("num_sug 0", request().num_sug(0)),
            ("max_inspections 0", request().max_inspections(0)),
            ("accuracy NaN", request().accuracy(f32::NAN)),
            ("accuracy inf", request().accuracy(f32::INFINITY)),
            ("accuracy -inf", request().accuracy(f32::NEG_INFINITY)),
            ("threshold NaN", request().threshold_frequency(f32::NAN)),
            (
                "max_query_frequency NaN",
                request().max_query_frequency(f32::NAN),
            ),
        ];
        let accepted: Vec<String> = cases
            .iter()
            .filter_map(|(name, request)| match request.checker() {
                Err(LaurusError::InvalidArgument(reason)) if reason.starts_with("suggest: ") => {
                    None
                }
                other => Some(format!("{name}: {other:?}")),
            })
            .collect();
        assert!(accepted.is_empty(), "not refused as expected: {accepted:?}");
    }

    /// The minimum query length is set first, so a maximum below the
    /// default minimum (4) is accepted with a smaller minimum.
    #[test]
    fn a_maximum_below_the_default_minimum_is_accepted() {
        let checker = SuggestRequest::new("body", "text")
            .min_query_length(2)
            .max_query_length(3)
            .checker()
            .unwrap();
        assert_eq!(checker.min_query_length(), 2);
        assert_eq!(checker.max_query_length(), 3);
    }

    /// Only an indexed Text field of the schema is accepted.
    #[test]
    fn only_an_indexed_text_field_is_accepted() {
        let schema: Schema = serde_json::from_str(
            r#"{
                "fields": {
                    "body": { "Text": {} },
                    "raw": { "Text": { "indexed": false } },
                    "count": { "Integer": {} },
                    "vec": { "Flat": { "dimension": 2 } }
                }
            }"#,
        )
        .unwrap();
        assert!(validate_field(&schema, "body").is_ok());
        for (field, reason) in [
            ("missing", "unknown field 'missing'"),
            ("_id", "holds the document ids"),
            ("count", "is not a Text field"),
            ("vec", "is not a Text field"),
            ("raw", "is not indexed"),
        ] {
            let error = validate_field(&schema, field).unwrap_err();
            assert!(
                matches!(error, LaurusError::InvalidArgument(_)),
                "{field}: {error}"
            );
            assert!(error.to_string().contains(reason), "{field}: {error}");
        }
    }

    /// Every token is checked on one snapshot: a document committed after
    /// the snapshot is taken, which would give the second token a
    /// suggestion, gives it none until the next request.
    #[tokio::test]
    async fn every_token_is_checked_on_one_snapshot() {
        let schema: Schema =
            serde_json::from_str(r#"{ "fields": { "body": { "Text": {} } } }"#).unwrap();
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let engine = Engine::new(storage, schema).await.unwrap();
        let apple = Document::builder().add_text("body", "apple").build();
        engine.put_document("a", apple).await.unwrap();
        engine.commit().await.unwrap();

        let lexical = Arc::clone(&engine.lexical);
        crate::lexical::store::test_hooks::set_in_search(move || {
            let banana = Document::builder().add_text("body", "banana").build();
            lexical.upsert_document(1_000, banana).unwrap();
            lexical.commit().unwrap();
        });
        let words = |response: &SuggestResponse| -> Vec<Vec<String>> {
            response
                .tokens
                .iter()
                .map(|token| token.words.iter().map(|w| w.string.clone()).collect())
                .collect()
        };
        let request = SuggestRequest::new("body", "appel bananna");
        let during = engine.suggest(request.clone()).unwrap();
        assert_eq!(words(&during), [vec!["apple"], Vec::<&str>::new()]);
        // The commit happened, and the next request sees it.
        let after = engine.suggest(request).unwrap();
        assert_eq!(words(&after), [vec!["apple"], vec!["banana"]]);
    }
}
