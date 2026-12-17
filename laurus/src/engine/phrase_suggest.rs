//! The phrase suggestions of a text (Issue #2004), as Elasticsearch's
//! phrase suggester gives them: corrections of the whole text, scored by
//! how likely each word is written for its correction and how likely the
//! corrected words follow each other, from a field analyzed with shingles.
//!
//! [`crate::Engine::suggest_phrase`] analyzes the text with the field's
//! analyzer, takes each word's candidates from the field's terms (the term
//! suggester's checker, [`crate::spelling::DirectSpellChecker`]), and
//! searches their combinations with [`crate::spelling::NoisyChannel`] over
//! a [`crate::spelling::LanguageModel`] of the field.

use crate::analysis::token::{Token, TokenType};
use crate::engine::schema::analyzer::{AnalyzerSpec, TokenFilterConfig};
use crate::engine::schema::{FieldOption, Schema};
use crate::engine::suggest::{CheckerSettings, field_problem, readings_problem};
use crate::error::{LaurusError, Result};
use crate::lexical::reader::LexicalIndexReader;
use crate::spelling::{
    DirectSpellChecker, NoisyChannel, PhraseCorrector, Smoothing, StringDistance, SuggestMode,
    SuggestWordComparator,
};

/// A request for the phrase suggestions of a text, as Elasticsearch's
/// phrase suggester takes it, with its defaults.
///
/// The field should be analyzed with a shingle filter that emits unigrams
/// ([`crate::analysis::token_filter::shingle::ShingleFilter`]): its terms
/// are both the candidates and the n-grams the language model counts.
///
/// # Examples
///
/// ```
/// use laurus::PhraseSuggestRequest;
///
/// let request = PhraseSuggestRequest::new("title_shingles", "noble prize")
///     .size(3)
///     .max_errors(2.0);
/// assert_eq!(request.size, 3);
/// assert_eq!(request.real_word_error_likelihood, 0.95);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct PhraseSuggestRequest {
    /// The Text field whose terms give the candidates and the n-gram
    /// frequencies; the text is analyzed with its analyzer.
    pub field: String,
    /// The text to correct.
    pub text: String,
    /// The most suggestions returned, 1 to 100 (default 5).
    pub size: usize,
    /// The largest n-gram the language model scores, 1 or more; `None`,
    /// the default, takes the field's shingle filter's `max_shingle_size`
    /// from the schema's analyzer, or 1 without one.
    pub gram_size: Option<usize>,
    /// The channel score of a word kept as written, above 0 (default
    /// 0.95).
    pub real_word_error_likelihood: f32,
    /// A suggestion must score above the text as written times this, 0 or
    /// more (default 1.0; 0 returns the best suggestions whatever they
    /// score, the text as written among them).
    pub confidence: f32,
    /// The most words a suggestion changes, above 0: a number when 1 or
    /// more, else a share of the words, rounded; at least 1 (default 0.5).
    pub max_errors: f32,
    /// What joins an n-gram's words in the field's terms, the shingle
    /// filter's `token_separator` (default a space).
    pub separator: String,
    /// A text of this many words or more gets no suggestions, 1 to 1000
    /// (default 10).
    pub token_limit: usize,
    /// How unseen n-grams are scored (default stupid backoff, 0.4).
    pub smoothing: Smoothing,
    /// The tags around each run of changed words in a suggestion's
    /// `highlighted`; `None`, the default, gives none.
    pub highlight: Option<(String, String)>,
    /// The most candidates per word, 1 or more (default 5; Elasticsearch's
    /// direct generator's `size`).
    pub num_sug: usize,
    /// When a word gets candidates (default
    /// [`SuggestMode::WhenNotInIndex`], Elasticsearch's `missing`).
    pub suggest_mode: SuggestMode,
    /// See [`DirectSpellChecker::max_edits`].
    pub max_edits: u32,
    /// See [`DirectSpellChecker::min_prefix`].
    pub min_prefix: usize,
    /// See [`DirectSpellChecker::max_inspections`].
    pub max_inspections: usize,
    /// See [`DirectSpellChecker::accuracy`].
    pub accuracy: f32,
    /// See [`DirectSpellChecker::threshold_frequency`] (Elasticsearch's
    /// `min_doc_freq`).
    pub threshold_frequency: f32,
    /// See [`DirectSpellChecker::min_query_length`] (Elasticsearch's
    /// `min_word_length`).
    pub min_query_length: usize,
    /// See [`DirectSpellChecker::max_query_length`].
    pub max_query_length: Option<usize>,
    /// See [`DirectSpellChecker::max_query_frequency`] (Elasticsearch's
    /// `max_term_freq`).
    pub max_query_frequency: f32,
    /// The order of a word's candidates before the most promising are kept
    /// (default [`SuggestWordComparator::Score`], Elasticsearch's `sort`).
    pub comparator: SuggestWordComparator,
    /// See [`DirectSpellChecker::string_distance`].
    pub string_distance: StringDistance,
    /// Also offer, for each word, the terms of the field that read as it
    /// does (Issue #2019), for a word typed with the wrong kanji for its
    /// reading, which edit distance does not find. They are offered for a
    /// word the field holds too, whatever `suggest_mode` says, each with
    /// the channel score of a word kept as written
    /// (`real_word_error_likelihood`), so the language model and
    /// `confidence` decide between them. The field must record readings
    /// ([`TextOption::readings`](crate::lexical::core::field::TextOption::readings));
    /// `false`, the default, offers none.
    pub readings: bool,
}

impl PhraseSuggestRequest {
    /// The default [`size`](Self::size) and [`num_sug`](Self::num_sug).
    pub const DEFAULT_SIZE: usize = 5;

    /// The default [`token_limit`](Self::token_limit).
    pub const DEFAULT_TOKEN_LIMIT: usize = 10;

    /// The largest [`size`](Self::size), as the largest
    /// [`max_collations`](crate::SpellCorrection::max_collations) of a
    /// search's spell correction: the search keeps that many corrections.
    pub const MAX_SIZE: usize = 100;

    /// The largest [`token_limit`](Self::token_limit).
    pub const MAX_TOKEN_LIMIT: usize = 1_000;

    /// Suggest corrections of `text` from the terms of `field`, with the
    /// default settings.
    pub fn new(field: impl Into<String>, text: impl Into<String>) -> Self {
        let defaults = DirectSpellChecker::default();
        Self {
            field: field.into(),
            text: text.into(),
            size: Self::DEFAULT_SIZE,
            gram_size: None,
            real_word_error_likelihood: 0.95,
            confidence: 1.0,
            max_errors: 0.5,
            separator: " ".to_string(),
            token_limit: Self::DEFAULT_TOKEN_LIMIT,
            smoothing: Smoothing::default(),
            highlight: None,
            num_sug: Self::DEFAULT_SIZE,
            suggest_mode: SuggestMode::default(),
            max_edits: defaults.max_edits(),
            min_prefix: defaults.min_prefix(),
            max_inspections: defaults.max_inspections(),
            accuracy: defaults.accuracy(),
            threshold_frequency: defaults.threshold_frequency(),
            min_query_length: defaults.min_query_length(),
            max_query_length: None,
            max_query_frequency: defaults.max_query_frequency(),
            comparator: SuggestWordComparator::Score,
            string_distance: defaults.string_distance(),
            readings: false,
        }
    }

    /// Set [`size`](Self::size).
    pub fn size(mut self, size: usize) -> Self {
        self.size = size;
        self
    }

    /// Set [`gram_size`](Self::gram_size).
    pub fn gram_size(mut self, gram_size: usize) -> Self {
        self.gram_size = Some(gram_size);
        self
    }

    /// Set [`real_word_error_likelihood`](Self::real_word_error_likelihood).
    pub fn real_word_error_likelihood(mut self, likelihood: f32) -> Self {
        self.real_word_error_likelihood = likelihood;
        self
    }

    /// Set [`confidence`](Self::confidence).
    pub fn confidence(mut self, confidence: f32) -> Self {
        self.confidence = confidence;
        self
    }

    /// Set [`max_errors`](Self::max_errors).
    pub fn max_errors(mut self, max_errors: f32) -> Self {
        self.max_errors = max_errors;
        self
    }

    /// Set [`separator`](Self::separator).
    pub fn separator(mut self, separator: impl Into<String>) -> Self {
        self.separator = separator.into();
        self
    }

    /// Set [`token_limit`](Self::token_limit).
    pub fn token_limit(mut self, token_limit: usize) -> Self {
        self.token_limit = token_limit;
        self
    }

    /// Set [`smoothing`](Self::smoothing).
    pub fn smoothing(mut self, smoothing: Smoothing) -> Self {
        self.smoothing = smoothing;
        self
    }

    /// Set [`highlight`](Self::highlight).
    pub fn highlight(mut self, pre_tag: impl Into<String>, post_tag: impl Into<String>) -> Self {
        self.highlight = Some((pre_tag.into(), post_tag.into()));
        self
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

    /// Set [`max_query_length`](Self::max_query_length).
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

    /// Sets [`Self::readings`].
    pub fn readings(mut self, readings: bool) -> Self {
        self.readings = readings;
        self
    }

    /// The candidates' checker, after the request's settings are checked.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] for a `size` outside 1 to
    /// 100, a `num_sug` or `gram_size` of 0, a `token_limit` outside 1 to
    /// 1000, a
    /// `real_word_error_likelihood` or `max_errors` that is not finite and
    /// above 0, a `confidence` that is not finite and at least 0, an empty
    /// `separator`, a refused smoothing, or a refused setting of the
    /// checker.
    pub(super) fn checker(&self) -> Result<DirectSpellChecker> {
        if !(1..=Self::MAX_SIZE).contains(&self.size) {
            return Err(invalid(format!(
                "size must be 1 to {}, got {}",
                Self::MAX_SIZE,
                self.size
            )));
        }
        if self.num_sug == 0 {
            return Err(invalid("num_sug must be 1 or more, got 0".to_string()));
        }
        if self.gram_size == Some(0) {
            return Err(invalid("gram_size must be 1 or more, got 0".to_string()));
        }
        if !(1..=Self::MAX_TOKEN_LIMIT).contains(&self.token_limit) {
            return Err(invalid(format!(
                "token_limit must be 1 to {}, got {}",
                Self::MAX_TOKEN_LIMIT,
                self.token_limit
            )));
        }
        for (name, value) in [
            (
                "real_word_error_likelihood",
                self.real_word_error_likelihood,
            ),
            ("max_errors", self.max_errors),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(invalid(format!(
                    "{name} must be finite and above 0, got {value}"
                )));
            }
        }
        if !self.confidence.is_finite() || self.confidence < 0.0 {
            return Err(invalid(format!(
                "confidence must be finite and at least 0, got {}",
                self.confidence
            )));
        }
        if self.separator.is_empty() {
            return Err(invalid("separator must not be empty".to_string()));
        }
        self.smoothing.validate().map_err(|error| match error {
            LaurusError::InvalidArgument(reason) => invalid(reason),
            other => other,
        })?;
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
        .checker(invalid)
    }
}

/// The phrase suggestions for a [`PhraseSuggestRequest`]'s text, best
/// first.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PhraseSuggestResponse {
    /// The suggestions, best first; of one score, the earlier text first.
    pub suggestions: Vec<PhraseSuggestion>,
}

/// One phrase suggestion.
#[derive(Debug, Clone, PartialEq)]
pub struct PhraseSuggestion {
    /// The corrected text: the analyzed words, joined by spaces.
    pub text: String,
    /// The text with each run of changed words between the request's
    /// highlight tags; `None` when the request asked for no highlight.
    pub highlighted: Option<String>,
    /// The suggestion's score, `exp(Σ log10(channel × P))` over its
    /// words, as Elasticsearch scores it.
    pub score: f32,
}

/// The gram size the schema's analyzer of `field` gives: its shingle
/// filter's `max_shingle_size`, or `None` when it has none or is not one
/// the schema defines.
pub(super) fn shingle_gram_size(schema: &Schema, field: &str) -> Option<usize> {
    let Some(FieldOption::Text(option)) = schema.fields.get(field) else {
        return None;
    };
    let Some(AnalyzerSpec::Named(name)) = option.analyzer.as_ref() else {
        return None;
    };
    schema
        .analyzers
        .get(name)?
        .token_filters
        .iter()
        .rev()
        .find_map(|filter| match filter {
            TokenFilterConfig::Shingle {
                max_shingle_size, ..
            } => Some(*max_shingle_size),
            _ => None,
        })
}

/// The phrase suggestions of `words`, the analyzed words of `request`'s
/// text, from `reader`, by a [`PhraseCorrector`].
///
/// # Arguments
///
/// * `reader` - The index reader.
/// * `request` - The request.
/// * `gram_size` - The language model's gram size.
/// * `checker` - The candidates' checker.
/// * `words` - The text's words, one per position.
/// * `readings` - Each word's reading, with `request.readings`; empty
///   otherwise.
/// * `check` - Called at each word and during the search, to stop it.
///
/// # Errors
///
/// What [`PhraseCorrector::corrections`] returns.
pub(super) fn suggest(
    reader: &dyn LexicalIndexReader,
    request: &PhraseSuggestRequest,
    gram_size: usize,
    checker: &DirectSpellChecker,
    words: &[String],
    readings: &[Option<String>],
    check: impl FnMut() -> Result<()>,
) -> Result<PhraseSuggestResponse> {
    let corrector = PhraseCorrector {
        checker,
        num_sug: request.num_sug,
        suggest_mode: request.suggest_mode,
        separator: &request.separator,
        gram_size,
        smoothing: request.smoothing,
        channel: NoisyChannel {
            real_word_error_likelihood: f64::from(request.real_word_error_likelihood),
            max_errors: f64::from(request.max_errors),
            confidence: f64::from(request.confidence),
            // Elasticsearch's `shard_size`.
            size: request.size.max(PhraseSuggestRequest::DEFAULT_SIZE),
        },
    };
    let corrections = corrector.corrections(reader, &request.field, words, readings, check)?;
    Ok(PhraseSuggestResponse {
        suggestions: corrections
            .into_iter()
            .take(request.size)
            .map(|correction| PhraseSuggestion {
                text: correction.words.join(" "),
                highlighted: request.highlight.as_ref().map(|(pre, post)| {
                    highlighted(&correction.words, &correction.changed, pre, post)
                }),
                score: correction.score as f32,
            })
            .collect(),
    })
}

/// `words` joined by spaces, each run of changed words between `pre` and
/// `post`, as Elasticsearch highlights a phrase suggestion.
fn highlighted(words: &[String], changed: &[bool], pre: &str, post: &str) -> String {
    let mut text = String::new();
    for (at, (word, &is_changed)) in words.iter().zip(changed).enumerate() {
        if at > 0 {
            text.push(' ');
        }
        if is_changed && (at == 0 || !changed[at - 1]) {
            text.push_str(pre);
        }
        text.push_str(word);
        if is_changed && changed.get(at + 1) != Some(&true) {
            text.push_str(post);
        }
    }
    text
}

/// Whether `token`, from the field's analyzer, is a word of the text: one
/// per position, so neither a token stacked on another (a synonym, or a
/// shingle beside its unigram) nor a shingle, which a filter that emits no
/// unigrams puts at a position of its own.
pub(super) fn is_word(token: &Token) -> bool {
    token.position_increment > 0
        && token.metadata.as_ref().and_then(|m| m.token_type) != Some(TokenType::Shingle)
}

/// Refuse a field the phrase suggester cannot draw words from, as
/// [`crate::Engine::suggest`] refuses it, with this API's name in the
/// error.
pub(super) fn validate_field(schema: &Schema, field: &str) -> Result<()> {
    field_problem(schema, field).map_or(Ok(()), |reason| Err(invalid(reason)))
}

/// Refuse `readings` on a field that records none (Issue #2019).
pub(super) fn validate_readings(schema: &Schema, field: &str) -> Result<()> {
    readings_problem(schema, field).map_or(Ok(()), |reason| Err(invalid(reason)))
}

fn invalid(reason: String) -> LaurusError {
    LaurusError::invalid_argument(format!("suggest_phrase: {reason}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A run of changed words is wrapped once.
    #[test]
    fn runs_of_changed_words_are_highlighted_once() {
        let words: Vec<String> = ["a", "b", "c", "d"].iter().map(|w| w.to_string()).collect();
        assert_eq!(
            highlighted(&words, &[true, true, false, true], "<em>", "</em>"),
            "<em>a b</em> c <em>d</em>"
        );
        assert_eq!(highlighted(&words, &[false; 4], "<em>", "</em>"), "a b c d");
    }

    /// The defaults are those of Elasticsearch's code.
    #[test]
    fn the_defaults_are_elasticsearchs() {
        let request = PhraseSuggestRequest::new("f", "t");
        assert_eq!(request.size, 5);
        assert_eq!(request.gram_size, None);
        assert_eq!(request.real_word_error_likelihood, 0.95);
        assert_eq!(request.confidence, 1.0);
        assert_eq!(request.max_errors, 0.5);
        assert_eq!(request.separator, " ");
        assert_eq!(request.token_limit, 10);
        assert_eq!(
            request.smoothing,
            Smoothing::StupidBackoff { discount: 0.4 }
        );
        assert_eq!(request.highlight, None);
        assert_eq!(request.num_sug, 5);
        assert_eq!(request.suggest_mode, SuggestMode::WhenNotInIndex);
        assert_eq!(request.comparator, SuggestWordComparator::Score);
    }

    /// One word per position: a stacked token and a shingle are not words.
    #[test]
    fn stacked_tokens_and_shingles_are_not_words() {
        assert!(is_word(&Token::new("ice", 0)));
        assert!(!is_word(
            &Token::new("frozen", 0).with_position_increment(0)
        ));
        assert!(!is_word(
            &Token::new("ice cream", 0).with_token_type(TokenType::Shingle)
        ));
    }

    /// The settings are checked.
    #[test]
    fn the_settings_are_checked() {
        let request = || PhraseSuggestRequest::new("f", "t");
        assert!(request().checker().is_ok());
        for (bad, part) in [
            (request().size(0), "size must be 1 to 100"),
            (request().size(101), "size must be 1 to 100"),
            (request().num_sug(0), "num_sug must be 1 or more"),
            (request().gram_size(0), "gram_size must be 1 or more"),
            (request().token_limit(0), "token_limit must be 1 to 1000"),
            (request().token_limit(1001), "token_limit must be 1 to 1000"),
            (
                request().max_errors(0.0),
                "max_errors must be finite and above 0",
            ),
            (
                request().real_word_error_likelihood(f32::NAN),
                "real_word_error_likelihood must be finite",
            ),
            (
                request().confidence(-0.1),
                "confidence must be finite and at least 0",
            ),
            (request().separator(""), "separator must not be empty"),
            (
                request().smoothing(Smoothing::Laplace { alpha: 0.0 }),
                "alpha must be finite and above 0",
            ),
            (
                request().max_inspections(0),
                "max_inspections must be 1 or more",
            ),
        ] {
            let error = bad.checker().unwrap_err().to_string();
            assert!(error.contains(part), "{part}: {error}");
            assert!(error.contains("suggest_phrase"), "{error}");
        }
    }
}
