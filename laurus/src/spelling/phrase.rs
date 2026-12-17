//! Spelling correction of a phrase by a noisy channel model over word
//! n-grams (Issue #2004), as Elasticsearch's phrase suggester does.
//!
//! Each position of the analyzed text has a set of candidates: the word
//! itself and the words a spell checker suggests for it. A choice of one
//! candidate per position is scored by
//!
//! - a **channel score** per position: how likely the word was written for
//!   the candidate, the candidate's string similarity, or
//!   `real_word_error_likelihood` for the word itself; and
//! - a **language model**: how likely the candidate follows the chosen
//!   words before it, from the total frequencies of word n-grams in a field
//!   analyzed with shingles ([`crate::analysis::token_filter::shingle`]).
//!
//! A choice scores `exp(Σ log10(channel × P))`, as Elasticsearch scores it.
//! [`NoisyChannel::corrections`] searches every choice that changes at most
//! a given number of words, and keeps those that score above the text as it
//! is.
//! [`PhraseCorrector`] takes the candidates from an index and runs the
//! search, as `Engine::suggest_phrase` does. [`ChoiceSearch`] ranks
//! combinations of choices whose channel scores the caller gives and which
//! may put several words in one position, as a search's spell correction
//! orders its collations with a language model.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::error::{LaurusError, Result};
use crate::lexical::index::inverted::reader::InvertedIndexReader;
use crate::lexical::reader::LexicalIndexReader;
use crate::spelling::{DirectSpellChecker, SuggestMode};

/// The most positions a phrase is scored for while searching its
/// corrections, as Elasticsearch bounds the work of one request; past it the
/// phrase suggester's search fails, asking for fewer words, and a search's
/// spell correction tries the best collations it scored (Issue #2004).
pub const MAX_STEPS: u64 = 10_000_000;

/// The small number Elasticsearch's stupid backoff adds to a denominator.
const EPSILON: f64 = 0.000_000_000_01;

/// How the language model gives a probability to an n-gram the field holds
/// rarely or never.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Smoothing {
    /// Stupid backoff: a bigram the field holds scores its frequency over
    /// that of its first word, and a trigram over that of its last two
    /// words, as Elasticsearch takes them; an n-gram it lacks scores
    /// `discount` times the next lower order. The default, with a discount
    /// of 0.4.
    StupidBackoff {
        /// The factor of a lower order's probability, above 0.
        discount: f64,
    },
    /// Additive smoothing: `alpha` is added to every frequency (0.5 by
    /// default); a trigram's frequency is taken over that of its last two
    /// words, as for stupid backoff.
    Laplace {
        /// What is added to each frequency, above 0.
        alpha: f64,
    },
    /// Linear interpolation of the trigram, bigram and unigram
    /// probabilities, by weights that sum to 1.
    LinearInterpolation {
        /// The trigram's weight.
        trigram_lambda: f64,
        /// The bigram's weight.
        bigram_lambda: f64,
        /// The unigram's weight.
        unigram_lambda: f64,
    },
}

impl Smoothing {
    /// Elasticsearch's default discount of stupid backoff.
    pub const DEFAULT_DISCOUNT: f64 = 0.4;

    /// Elasticsearch's default alpha of Laplace smoothing.
    pub const DEFAULT_ALPHA: f64 = 0.5;

    /// Check the settings.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] for a discount or alpha that
    /// is not finite and above 0, or for weights that are not finite and at
    /// least 0, or that do not sum to 1 within 0.001, as Elasticsearch
    /// checks them.
    pub fn validate(&self) -> Result<()> {
        let positive = |name: &str, value: f64| {
            if value.is_finite() && value > 0.0 {
                Ok(())
            } else {
                Err(LaurusError::invalid_argument(format!(
                    "smoothing: {name} must be finite and above 0, got {value}"
                )))
            }
        };
        match *self {
            Smoothing::StupidBackoff { discount } => positive("discount", discount),
            Smoothing::Laplace { alpha } => positive("alpha", alpha),
            Smoothing::LinearInterpolation {
                trigram_lambda,
                bigram_lambda,
                unigram_lambda,
            } => {
                for (name, value) in [
                    ("trigram_lambda", trigram_lambda),
                    ("bigram_lambda", bigram_lambda),
                    ("unigram_lambda", unigram_lambda),
                ] {
                    if !value.is_finite() || value < 0.0 {
                        return Err(LaurusError::invalid_argument(format!(
                            "smoothing: {name} must be finite and at least 0, got {value}"
                        )));
                    }
                }
                let sum = trigram_lambda + bigram_lambda + unigram_lambda;
                if (sum - 1.0).abs() > 0.001 {
                    return Err(LaurusError::invalid_argument(format!(
                        "smoothing: the lambdas must sum to 1, got {sum}"
                    )));
                }
                Ok(())
            }
        }
    }
}

impl Default for Smoothing {
    fn default() -> Self {
        Smoothing::StupidBackoff {
            discount: Self::DEFAULT_DISCOUNT,
        }
    }
}

/// The term frequencies a [`LanguageModel`] reads.
pub trait TermFrequencies {
    /// The total frequency of `term` in the field: how often it occurs in
    /// all; 0 when the field does not hold it. An n-gram is one term, its
    /// words joined by the model's separator.
    ///
    /// # Errors
    ///
    /// Returns the error of reading the frequency.
    fn total_frequency(&self, term: &str) -> Result<u64>;
}

/// A language model over the word n-grams of one field, as Elasticsearch's
/// phrase suggester scores them.
///
/// Its statistics are `vocabulary`, the field's total term occurrences, and
/// `distinct`, its number of distinct terms (Elasticsearch takes the number
/// of documents for it when the index has several segments). At position
/// `i` it scores a unigram when `i` is 0 or the gram size is 1, a bigram
/// when `i` is 1 or the gram size is 2, and a trigram otherwise.
pub struct LanguageModel<'f, F: TermFrequencies + ?Sized> {
    frequencies: &'f F,
    separator: String,
    gram_size: usize,
    vocabulary: f64,
    distinct: f64,
    smoothing: Smoothing,
    /// Frequencies already read, by term.
    cache: RefCell<HashMap<String, u64>>,
}

impl<'f, F: TermFrequencies + ?Sized> LanguageModel<'f, F> {
    /// A model over `frequencies`.
    ///
    /// # Arguments
    ///
    /// * `frequencies` - The field's term frequencies.
    /// * `separator` - What joins an n-gram's words in the field's terms.
    /// * `gram_size` - The largest n-gram the model scores; 1 scores
    ///   unigrams only, and more than 3 scores trigrams.
    /// * `vocabulary` - The field's total term occurrences.
    /// * `distinct` - The field's number of distinct terms.
    /// * `smoothing` - How unseen n-grams are scored.
    pub fn new(
        frequencies: &'f F,
        separator: impl Into<String>,
        gram_size: usize,
        vocabulary: u64,
        distinct: u64,
        smoothing: Smoothing,
    ) -> Self {
        Self {
            frequencies,
            separator: separator.into(),
            gram_size: gram_size.max(1),
            vocabulary: vocabulary as f64,
            distinct: distinct as f64,
            smoothing,
            cache: RefCell::new(HashMap::new()),
        }
    }

    /// The total frequency of the n-gram of `words`.
    fn frequency(&self, words: &[&str]) -> Result<f64> {
        let term = words.join(&self.separator);
        if let Some(&freq) = self.cache.borrow().get(&term) {
            return Ok(freq as f64);
        }
        let freq = self.frequencies.total_frequency(&term)?;
        self.cache.borrow_mut().insert(term, freq);
        Ok(freq as f64)
    }

    /// The probability of the unigram `word`.
    fn unigram(&self, word: &str) -> Result<f64> {
        let freq = self.frequency(&[word])?;
        Ok(match self.smoothing {
            Smoothing::Laplace { alpha } => {
                (alpha + freq) / (self.vocabulary + alpha * self.distinct)
            }
            _ => (1.0 + freq) / (self.vocabulary + self.distinct),
        })
    }

    /// The probability of `word` after `previous`.
    fn bigram(&self, previous: &str, word: &str) -> Result<f64> {
        let pair = self.frequency(&[previous, word])?;
        let before = self.frequency(&[previous])?;
        Ok(match self.smoothing {
            Smoothing::StupidBackoff { discount } => {
                if pair >= 1.0 {
                    pair / (before + EPSILON)
                } else {
                    discount * self.unigram(word)?
                }
            }
            Smoothing::Laplace { alpha } => (alpha + pair) / (before + alpha * self.distinct),
            Smoothing::LinearInterpolation {
                trigram_lambda,
                bigram_lambda,
                unigram_lambda,
            } => {
                // Elasticsearch returns the unigram's share alone for an
                // unseen bigram; the bigram's share is then 0, so the
                // formula gives the same.
                let sum = trigram_lambda + bigram_lambda + unigram_lambda;
                bigram_lambda / sum * pair / (0.5 + before)
                    + unigram_lambda / sum * self.unigram(word)?
            }
        })
    }

    /// The probability of `word` after `first` and `second`.
    fn trigram(&self, first: &str, second: &str, word: &str) -> Result<f64> {
        Ok(match self.smoothing {
            Smoothing::StupidBackoff { discount } => {
                let pair = self.frequency(&[second, word])?;
                if pair < 1.0 {
                    discount * self.unigram(word)?
                } else {
                    let triple = self.frequency(&[first, second, word])?;
                    if triple < 1.0 {
                        discount * pair / (self.frequency(&[second])? + EPSILON)
                    } else {
                        triple / (pair + EPSILON)
                    }
                }
            }
            Smoothing::Laplace { alpha } => {
                let triple = self.frequency(&[first, second, word])?;
                let pair = self.frequency(&[second, word])?;
                (alpha + triple) / (pair + alpha * self.distinct)
            }
            Smoothing::LinearInterpolation {
                trigram_lambda,
                bigram_lambda,
                unigram_lambda,
            } => {
                // In the text's order; Elasticsearch looks the trigram up in
                // the reverse order, which a field of shingles in the text's
                // order rarely holds. Elasticsearch returns the bigram's
                // probability alone for an unseen trigram; the trigram's
                // share is then 0, so the formula gives the same.
                let sum = trigram_lambda + bigram_lambda + unigram_lambda;
                let triple = self.frequency(&[first, second, word])?;
                let pair = self.frequency(&[second, word])?;
                trigram_lambda / sum * triple / (1.0 + pair) + self.bigram(second, word)?
            }
        })
    }

    /// The probability of `words[at]` after the words before it.
    ///
    /// # Errors
    ///
    /// Returns the error of reading a frequency.
    pub fn probability(&self, words: &[&str], at: usize) -> Result<f64> {
        if at == 0 || self.gram_size == 1 {
            self.unigram(words[at])
        } else if at == 1 || self.gram_size == 2 {
            self.bigram(words[at - 1], words[at])
        } else {
            self.trigram(words[at - 2], words[at - 1], words[at])
        }
    }
}

/// A candidate for one position: a word and its string similarity to the
/// word written there, 1.0 for that word itself.
#[derive(Debug, Clone, PartialEq)]
pub struct PhraseCandidate {
    /// The word.
    pub term: String,
    /// Its similarity to the word written, in 0 to 1.
    pub similarity: f32,
}

/// The candidates of one position: the word written, and its suggestions.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateSet {
    /// The word written there.
    pub original: String,
    /// The suggestions for it, the word itself not among them.
    pub candidates: Vec<PhraseCandidate>,
}

/// A correction of a phrase: one word per position, whether each was
/// changed, and the choice's score.
#[derive(Debug, Clone, PartialEq)]
pub struct PhraseCorrection {
    /// The chosen word of each position.
    pub words: Vec<String>,
    /// Whether each position's word differs from the word written.
    pub changed: Vec<bool>,
    /// `exp(Σ log10(channel × P))` of the choice.
    pub score: f64,
}

/// A correction in the heap of the best ones: the weakest on top.
struct Ranked(PhraseCorrection);

impl Ranked {
    /// The stronger of two corrections: the higher score, then, of one
    /// score, the words earlier position by position.
    fn strength(&self, other: &Self) -> Ordering {
        self.0
            .score
            .total_cmp(&other.0.score)
            .then_with(|| other.0.words.cmp(&self.0.words))
    }
}

impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.strength(other) == Ordering::Equal
    }
}

impl Eq for Ranked {}

impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        // The weakest is the greatest, at the top of the max-heap.
        other.strength(self)
    }
}

/// The search over the corrections of a phrase, with Elasticsearch's
/// settings of its phrase suggester.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoisyChannel {
    /// The channel score of a word kept as written (0.95 by default).
    pub real_word_error_likelihood: f64,
    /// The most words changed: a number when 1 or more, else a share of
    /// the words, rounded; at least 1 (0.5 by default).
    pub max_errors: f64,
    /// A correction is kept only when it scores above the text as written
    /// times this (1.0 by default, so that the text as written is not); 0
    /// keeps every correction.
    pub confidence: f64,
    /// The most corrections kept.
    pub size: usize,
}

impl NoisyChannel {
    /// The most words changed in a phrase of `positions` words.
    pub fn most_changes(&self, positions: usize) -> usize {
        let most = if self.max_errors >= 1.0 {
            self.max_errors.floor() as usize
        } else {
            (self.max_errors * positions as f64).round() as usize
        };
        most.max(1)
    }

    /// The best corrections of the phrase of `sets`, best first, and the
    /// score a correction had to beat: those that change at most
    /// [`Self::most_changes`] words and score above `confidence` times the
    /// phrase as written, at most `size` of them; of one score, the words
    /// earlier position by position first.
    ///
    /// # Arguments
    ///
    /// * `model` - The language model.
    /// * `sets` - The candidates of each position.
    /// * `check` - Called every few thousand scored positions, to stop
    ///   the search.
    ///
    /// # Errors
    ///
    /// Returns the error of reading a frequency or of `check`, and
    /// [`LaurusError::InvalidArgument`] when the search scores more than
    /// [`MAX_STEPS`] positions.
    pub fn corrections<F: TermFrequencies + ?Sized>(
        &self,
        model: &LanguageModel<'_, F>,
        sets: &[CandidateSet],
        mut check: impl FnMut() -> Result<()>,
    ) -> Result<(Vec<PhraseCorrection>, f64)> {
        if sets.is_empty() || self.size == 0 {
            return Ok((Vec::new(), 0.0));
        }
        let originals: Vec<&str> = sets.iter().map(|set| set.original.as_str()).collect();
        let mut written = 0.0;
        for at in 0..originals.len() {
            written +=
                (self.real_word_error_likelihood * model.probability(&originals, at)?).log10();
        }
        // Scores are compared as their log sums, so that a long phrase,
        // whose score underflows to 0, is still ranked and kept.
        let cutoff = if self.confidence > 0.0 {
            written + self.confidence.ln()
        } else {
            f64::NEG_INFINITY
        };
        let mut search = Search {
            channel: self,
            model,
            sets,
            words: Vec::with_capacity(sets.len()),
            changed: Vec::with_capacity(sets.len()),
            heap: BinaryHeap::new(),
            cutoff,
            steps: 0,
            check: &mut check,
        };
        search.visit(0, 0.0, self.most_changes(sets.len()))?;
        let mut best: Vec<PhraseCorrection> =
            search.heap.into_iter().map(|ranked| ranked.0).collect();
        best.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.words.cmp(&b.words))
        });
        for correction in &mut best {
            correction.score = correction.score.exp();
        }
        Ok((best, cutoff.exp()))
    }
}

/// The depth-first walk of [`NoisyChannel::corrections`].
struct Search<'s, 'm, 'f, F: TermFrequencies + ?Sized, C: FnMut() -> Result<()>> {
    channel: &'s NoisyChannel,
    model: &'s LanguageModel<'m, F>,
    sets: &'s [CandidateSet],
    words: Vec<&'s str>,
    changed: Vec<bool>,
    /// The best corrections so far, each scored by its log sum.
    heap: BinaryHeap<Ranked>,
    /// The log sum a correction must beat.
    cutoff: f64,
    steps: u64,
    check: &'f mut C,
}

impl<'s, 'm, 'f, F: TermFrequencies + ?Sized, C: FnMut() -> Result<()>> Search<'s, 'm, 'f, F, C> {
    /// Choose position `at` onwards, with `sum` the log sum so far and
    /// `budget` changes left.
    fn visit(&mut self, at: usize, sum: f64, budget: usize) -> Result<()> {
        if at == self.sets.len() {
            if sum > self.cutoff {
                self.offer(PhraseCorrection {
                    words: self.words.iter().map(|word| word.to_string()).collect(),
                    changed: self.changed.clone(),
                    score: sum,
                });
            }
            return Ok(());
        }
        let set = &self.sets[at];
        self.choose(at, sum, budget, &set.original, 1.0, false)?;
        if budget > 0 {
            for candidate in &set.candidates {
                self.choose(
                    at,
                    sum,
                    budget - 1,
                    &candidate.term,
                    candidate.similarity,
                    true,
                )?;
            }
        }
        Ok(())
    }

    /// Choose `word` at `at`, of `similarity`, and go on.
    fn choose(
        &mut self,
        at: usize,
        sum: f64,
        budget: usize,
        word: &'s str,
        similarity: f32,
        changed: bool,
    ) -> Result<()> {
        self.steps += 1;
        if self.steps > MAX_STEPS {
            return Err(LaurusError::invalid_argument(format!(
                "the phrase is too complex to correct: more than {MAX_STEPS} steps; \
                 lower max_errors or token_limit"
            )));
        }
        if self.steps.is_multiple_of(4096) {
            (self.check)()?;
        }
        let channel = if similarity >= 1.0 {
            self.channel.real_word_error_likelihood
        } else {
            f64::from(similarity)
        };
        self.words.push(word);
        self.changed.push(changed);
        let result = self
            .model
            .probability(&self.words, at)
            .and_then(|probability| {
                self.visit(at + 1, sum + (channel * probability).log10(), budget)
            });
        self.words.pop();
        self.changed.pop();
        result
    }

    /// Keep `correction` if it is among the best `size`.
    fn offer(&mut self, correction: PhraseCorrection) {
        let ranked = Ranked(correction);
        if self.heap.len() < self.channel.size {
            self.heap.push(ranked);
        } else if let Some(weakest) = self.heap.peek()
            && ranked.strength(weakest) == Ordering::Greater
        {
            self.heap.pop();
            self.heap.push(ranked);
        }
    }
}

/// A field's total term frequencies, read from an index reader.
pub(crate) struct ReaderFrequencies<'r> {
    /// The index reader.
    pub(crate) reader: &'r dyn LexicalIndexReader,
    /// The field of the n-grams.
    pub(crate) field: &'r str,
}

/// The statistics of a language model over `field` in `reader`: the
/// field's total term occurrences, and its distinct terms when the index
/// has one segment, the number of documents otherwise, as Elasticsearch
/// over Lucene takes them (distinct terms do not add up over segments);
/// `None` when either is 0, a field with no terms.
///
/// # Errors
///
/// Returns the error of reading the field's statistics.
pub(crate) fn model_statistics(
    reader: &dyn LexicalIndexReader,
    field: &str,
) -> Result<Option<(u64, u64)>> {
    let Some(stats) = reader.field_stats(field)? else {
        return Ok(None);
    };
    let single = reader
        .as_any()
        .downcast_ref::<InvertedIndexReader>()
        .is_some_and(|inverted| inverted.segment_count() == 1);
    let vocabulary = stats.total_terms;
    let distinct = if single {
        stats.unique_terms
    } else {
        reader.max_doc()
    };
    Ok((vocabulary > 0 && distinct > 0).then_some((vocabulary, distinct)))
}

impl TermFrequencies for ReaderFrequencies<'_> {
    fn total_frequency(&self, term: &str) -> Result<u64> {
        Ok(self
            .reader
            .term_info(self.field, term)?
            .map_or(0, |info| info.total_freq))
    }
}

/// The corrections of a phrase from an index, as Elasticsearch's phrase
/// suggester finds them: each word's candidates from a field's terms, by a
/// [`DirectSpellChecker`], and the best combinations by a [`NoisyChannel`]
/// over a [`LanguageModel`] of the same field.
#[derive(Debug, Clone, Copy)]
pub struct PhraseCorrector<'c> {
    /// The candidates' checker.
    pub checker: &'c DirectSpellChecker,
    /// The most candidates the checker gives per word.
    pub num_sug: usize,
    /// When a word gets candidates.
    pub suggest_mode: SuggestMode,
    /// What joins an n-gram's words in the field's terms.
    pub separator: &'c str,
    /// The largest n-gram the language model scores.
    pub gram_size: usize,
    /// How unseen n-grams are scored.
    pub smoothing: Smoothing,
    /// The search; its `size` also bounds the candidates each word keeps,
    /// as Elasticsearch's `shard_size` does.
    pub channel: NoisyChannel,
}

impl PhraseCorrector<'_> {
    /// The best corrections of `words`, one per position, from `field`,
    /// best first.
    ///
    /// The language model reads the field's total term occurrences, and
    /// its distinct terms when the index has one segment, the number of
    /// documents otherwise, as Elasticsearch over Lucene does: distinct
    /// terms do not add up over segments. A word's candidates are kept in
    /// the order of Elasticsearch's prior, the similarity times the
    /// candidate's share of the field, at most `channel.size` of them.
    ///
    /// # Arguments
    ///
    /// * `reader` - The index reader.
    /// * `field` - The field of the candidates and the n-grams.
    /// * `words` - The phrase's words.
    /// * `readings` - Each word's reading, to also offer the terms of the
    ///   field that read as it does (Issue #2019), or empty to offer none.
    ///   A word with a reading gets them whatever
    ///   [`Self::suggest_mode`] says, each with the channel score of a word
    ///   kept as written, `real_word_error_likelihood`, and all of them:
    ///   they are not cut to `channel.size` as the checker's are.
    /// * `check` - Called at each word and during the search, to stop it.
    ///
    /// # Errors
    ///
    /// Returns the error of reading the index or of `check`, and what
    /// [`NoisyChannel::corrections`] returns.
    pub fn corrections(
        &self,
        reader: &dyn LexicalIndexReader,
        field: &str,
        words: &[String],
        readings: &[Option<String>],
        mut check: impl FnMut() -> Result<()>,
    ) -> Result<Vec<PhraseCorrection>> {
        let Some((vocabulary, distinct)) = model_statistics(reader, field)? else {
            return Ok(Vec::new());
        };
        if words.is_empty() {
            return Ok(Vec::new());
        }
        let frequencies = ReaderFrequencies { reader, field };
        let model = LanguageModel::new(
            &frequencies,
            self.separator,
            self.gram_size,
            vocabulary,
            distinct,
            self.smoothing,
        );
        let mut sets = Vec::with_capacity(words.len());
        for (at, word) in words.iter().enumerate() {
            check()?;
            let suggested = self.checker.suggest_similar(
                reader,
                field,
                word,
                self.num_sug,
                self.suggest_mode,
            )?;
            let mut candidates = Vec::with_capacity(suggested.len());
            for suggestion in suggested {
                // A term holding the separator is a shingle, several
                // words, and no candidate for one position.
                if suggestion.string.contains(self.separator) {
                    continue;
                }
                let freq = frequencies.total_frequency(&suggestion.string)? as f64;
                let prior = f64::from(suggestion.score) * (freq + 1.0) / (vocabulary as f64 + 1.0);
                candidates.push((
                    prior,
                    PhraseCandidate {
                        term: suggestion.string,
                        similarity: suggestion.score,
                    },
                ));
            }
            candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
            candidates.truncate(self.channel.size);
            let mut candidates: Vec<PhraseCandidate> =
                candidates.into_iter().map(|(_, c)| c).collect();
            if let Some(Some(reading)) = readings.get(at) {
                let score = self.channel.real_word_error_likelihood as f32;
                for read in reader.terms_read_as(field, reading)? {
                    if read.term == *word || read.term.contains(self.separator) {
                        continue;
                    }
                    // A term edit distance gave too keeps the higher score.
                    match candidates.iter_mut().find(|c| c.term == read.term) {
                        Some(candidate) => candidate.similarity = candidate.similarity.max(score),
                        None => candidates.push(PhraseCandidate {
                            term: read.term,
                            similarity: score,
                        }),
                    }
                }
            }
            sets.push(CandidateSet {
                original: word.clone(),
                candidates,
            });
        }
        let (corrections, _) = self.channel.corrections(&model, &sets, &mut check)?;
        Ok(corrections)
    }
}

/// One choice at a position of a [`ChoiceSearch`]: the words it puts
/// there, its channel score, and whether it changes the text.
#[derive(Debug, Clone, PartialEq)]
pub struct Choice {
    /// The words, one or more: a word split in two puts two, and two words
    /// joined into one take one position.
    pub words: Vec<String>,
    /// How likely the text was written for this choice: the string
    /// similarity of a suggestion, or `real_word_error_likelihood` for the
    /// text as written. It counts once for the position, whatever the
    /// number of words.
    pub channel: f64,
    /// Whether the choice changes the text, which uses up one of the
    /// search's changes.
    pub change: bool,
}

/// A combination of choices, one per position, that a [`ChoiceSearch`]
/// ranked.
#[derive(Debug, Clone, PartialEq)]
pub struct ChoiceCombination {
    /// The index of the choice taken at each position.
    pub choices: Vec<usize>,
    /// The sum of those indexes; of one score, the smaller rank comes
    /// first.
    pub rank: usize,
    /// `Σ log10(channel × P)` of the combination: the log of its score,
    /// kept as a log so that a long phrase, whose score underflows, is
    /// still ranked.
    pub log_score: f64,
}

/// What a [`ChoiceSearch`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct ChoiceRanking {
    /// The best combinations, best first.
    pub best: Vec<ChoiceCombination>,
    /// The positions scored, each choice tried counting one.
    pub steps: u64,
    /// Whether every combination was scored; `false` when the search
    /// stopped at its bound of steps, keeping the best of those it scored.
    pub complete: bool,
}

/// The search over combinations of choices, one per position, by the noisy
/// channel score of [`NoisyChannel`]: each position adds the log of its
/// channel score and of the language model's probability of each of its
/// words after the words before them. A choice may put several words; the
/// caller gives every choice's channel score. It knows no query grammar; a
/// search's spell correction orders its collations with it (Issue #2004).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChoiceSearch {
    /// The most choices that change the text in a combination.
    pub most_changes: usize,
    /// The most combinations kept.
    pub size: usize,
    /// Whether a combination must change the text: when `true`, the one
    /// that keeps every position as written is not ranked.
    pub require_change: bool,
}

impl ChoiceSearch {
    /// The best combinations of `positions`' choices, best first: by score,
    /// then rank, then the choices, earlier indexes first, so that the order
    /// does not depend on the walk.
    ///
    /// Once `size` combinations are kept, a branch whose log sum, with the
    /// best channel score of each position left, is below the weakest of
    /// them is not walked further. That loses nothing while no probability
    /// is above 1, which holds for a field of shingles that emits unigrams:
    /// an n-gram occurs at most as often as its first words, or its last
    /// two.
    ///
    /// # Arguments
    ///
    /// * `model` - The language model.
    /// * `positions` - Each position's choices, each with at least one
    ///   word.
    /// * `max_steps` - The most positions scored; past it the search stops
    ///   and keeps the best of what it scored.
    /// * `check` - Called every few thousand steps, to stop the search.
    ///
    /// # Errors
    ///
    /// Returns the error of reading a frequency or of `check`.
    pub fn best<F: TermFrequencies + ?Sized>(
        &self,
        model: &LanguageModel<'_, F>,
        positions: &[Vec<Choice>],
        max_steps: u64,
        mut check: impl FnMut() -> Result<()>,
    ) -> Result<ChoiceRanking> {
        // The most each position from `at` on can add: the log of its best
        // channel score, as no probability is above 1.
        let mut rest = vec![0.0; positions.len() + 1];
        for at in (0..positions.len()).rev() {
            let best = positions[at]
                .iter()
                .map(|choice| choice.channel.log10())
                .fold(f64::NEG_INFINITY, f64::max);
            rest[at] = rest[at + 1] + best;
        }
        let mut walk = Walk {
            search: self,
            model,
            positions,
            rest,
            words: Vec::new(),
            choices: Vec::with_capacity(positions.len()),
            heap: BinaryHeap::new(),
            steps: 0,
            max_steps,
            stopped: false,
            check: &mut check,
        };
        if self.size > 0 {
            walk.visit(0, 0.0, 0, self.most_changes, false)?;
        }
        let (steps, complete) = (walk.steps, !walk.stopped);
        let mut best: Vec<ChoiceCombination> = walk.heap.into_iter().map(|c| c.0).collect();
        best.sort_by(|a, b| RankedChoice::order(b, a));
        Ok(ChoiceRanking {
            best,
            steps,
            complete,
        })
    }
}

/// A combination in the heap of the best ones: the weakest on top.
struct RankedChoice(ChoiceCombination);

impl RankedChoice {
    /// How `a` compares with `b` in strength: the higher score, then the
    /// smaller rank, then the choices with the earlier indexes.
    fn order(a: &ChoiceCombination, b: &ChoiceCombination) -> Ordering {
        a.log_score
            .total_cmp(&b.log_score)
            .then_with(|| b.rank.cmp(&a.rank))
            .then_with(|| b.choices.cmp(&a.choices))
    }
}

impl PartialEq for RankedChoice {
    fn eq(&self, other: &Self) -> bool {
        Self::order(&self.0, &other.0) == Ordering::Equal
    }
}

impl Eq for RankedChoice {}

impl PartialOrd for RankedChoice {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RankedChoice {
    fn cmp(&self, other: &Self) -> Ordering {
        // The weakest is the greatest, at the top of the max-heap.
        Self::order(&other.0, &self.0)
    }
}

/// The depth-first walk of [`ChoiceSearch::best`].
struct Walk<'s, 'm, 'c, F: TermFrequencies + ?Sized, C: FnMut() -> Result<()>> {
    search: &'s ChoiceSearch,
    model: &'s LanguageModel<'m, F>,
    positions: &'s [Vec<Choice>],
    /// The most the positions from each index on can add to a log sum.
    rest: Vec<f64>,
    /// The words chosen so far, every word of every position.
    words: Vec<&'s str>,
    /// The choice taken at each position so far.
    choices: Vec<usize>,
    heap: BinaryHeap<RankedChoice>,
    steps: u64,
    max_steps: u64,
    /// Whether the walk stopped at `max_steps`.
    stopped: bool,
    check: &'c mut C,
}

impl<'s, F: TermFrequencies + ?Sized, C: FnMut() -> Result<()>> Walk<'s, '_, '_, F, C> {
    /// Choose position `at` onwards, with `sum` the log sum so far, `rank`
    /// the sum of the indexes so far, `budget` changes left, and `changed`
    /// whether a choice so far changed the text.
    fn visit(
        &mut self,
        at: usize,
        sum: f64,
        rank: usize,
        budget: usize,
        changed: bool,
    ) -> Result<()> {
        if at == self.positions.len() {
            if changed || !self.search.require_change {
                self.offer(ChoiceCombination {
                    choices: self.choices.clone(),
                    rank,
                    log_score: sum,
                });
            }
            return Ok(());
        }
        // A branch that cannot beat the weakest of a full heap is cut; one
        // that could tie it goes on, as the rank breaks the tie.
        if self.heap.len() == self.search.size
            && let Some(weakest) = self.heap.peek()
            && sum + self.rest[at] < weakest.0.log_score
        {
            return Ok(());
        }
        for (index, choice) in self.positions[at].iter().enumerate() {
            if choice.change && budget == 0 {
                continue;
            }
            if self.steps >= self.max_steps {
                self.stopped = true;
                return Ok(());
            }
            self.steps += 1;
            if self.steps.is_multiple_of(4096) {
                (self.check)()?;
            }
            let from = self.words.len();
            self.words.extend(choice.words.iter().map(String::as_str));
            self.choices.push(index);
            let result = self.score(from, choice.channel).and_then(|add| {
                self.visit(
                    at + 1,
                    sum + add,
                    rank + index,
                    budget - usize::from(choice.change),
                    changed || choice.change,
                )
            });
            self.words.truncate(from);
            self.choices.pop();
            result?;
            if self.stopped {
                return Ok(());
            }
        }
        Ok(())
    }

    /// The log of `channel` and of the probability of each word from
    /// `from` on, after the words before it.
    fn score(&self, from: usize, channel: f64) -> Result<f64> {
        let mut add = channel.log10();
        for at in from..self.words.len() {
            add += self.model.probability(&self.words, at)?.log10();
        }
        Ok(add)
    }

    /// Keep `combination` if it is among the best `size`.
    fn offer(&mut self, combination: ChoiceCombination) {
        let ranked = RankedChoice(combination);
        if self.heap.len() < self.search.size {
            self.heap.push(ranked);
        } else if let Some(weakest) = self.heap.peek()
            && RankedChoice::order(&ranked.0, &weakest.0) == Ordering::Greater
        {
            self.heap.pop();
            self.heap.push(ranked);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frequencies from a table.
    struct Table(HashMap<String, u64>);

    impl Table {
        fn of(entries: &[(&str, u64)]) -> Self {
            Table(entries.iter().map(|(t, f)| (t.to_string(), *f)).collect())
        }
    }

    impl TermFrequencies for Table {
        fn total_frequency(&self, term: &str) -> Result<u64> {
            Ok(self.0.get(term).copied().unwrap_or(0))
        }
    }

    /// The terms of Elasticsearch's docs example: "noble warriors" and
    /// "nobel prize" in a field of shingles of 2 to 3 words with unigrams.
    fn docs_example() -> Table {
        Table::of(&[
            ("noble", 1),
            ("warriors", 1),
            ("noble warriors", 1),
            ("nobel", 1),
            ("prize", 1),
            ("nobel prize", 1),
        ])
    }

    fn set(original: &str, candidates: &[(&str, f32)]) -> CandidateSet {
        CandidateSet {
            original: original.to_string(),
            candidates: candidates
                .iter()
                .map(|(term, similarity)| PhraseCandidate {
                    term: term.to_string(),
                    similarity: *similarity,
                })
                .collect(),
        }
    }

    fn channel(size: usize) -> NoisyChannel {
        NoisyChannel {
            real_word_error_likelihood: 0.95,
            max_errors: 0.5,
            confidence: 1.0,
            size,
        }
    }

    /// Elasticsearch's docs example: "noble prize" gets "nobel prize",
    /// scoring 0.48614594, over two segments, so with the 2 documents for
    /// the distinct terms.
    #[test]
    fn the_docs_example_scores_as_elasticsearch() {
        let table = docs_example();
        let model = LanguageModel::new(&table, " ", 3, 6, 2, Smoothing::default());
        let sets = [set("noble", &[("nobel", 0.8)]), set("prize", &[])];
        let (best, cutoff) = channel(5).corrections(&model, &sets, || Ok(())).unwrap();
        assert_eq!(best.len(), 1);
        assert_eq!(best[0].words, ["nobel", "prize"]);
        assert_eq!(best[0].changed, [true, false]);
        assert_eq!(best[0].score as f32, 0.486_145_94_f32);
        // The text as written: 0.95 × 0.25, then 0.95 × 0.4 × 0.25.
        let written = ((0.95_f64 * 0.25).log10() + (0.95_f64 * 0.4 * 0.25).log10()).exp();
        assert!((cutoff - written).abs() < 1e-12, "{cutoff} {written}");
    }

    /// The three smoothings, computed by hand.
    #[test]
    fn each_smoothing_scores_as_its_formula() {
        let table = Table::of(&[
            ("a", 4),
            ("b", 2),
            ("c", 1),
            ("a b", 2),
            ("b c", 1),
            ("a b c", 1),
        ]);
        let (v, n) = (10, 6);
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} != {b}");
        let words = ["a", "b", "c"];

        let sb = LanguageModel::new(&table, " ", 3, v, n, Smoothing::default());
        close(sb.probability(&words, 0).unwrap(), 5.0 / 16.0);
        close(sb.probability(&words, 1).unwrap(), 2.0 / (4.0 + EPSILON));
        close(sb.probability(&words, 2).unwrap(), 1.0 / (1.0 + EPSILON));
        // An unseen bigram backs off to 0.4 times the unigram; a trigram
        // over a seen bigram but unseen itself, to 0.4 times the bigram.
        close(sb.probability(&["c", "a"], 1).unwrap(), 0.4 * 5.0 / 16.0);
        close(
            sb.probability(&["c", "b", "c"], 2).unwrap(),
            0.4 * 1.0 / (2.0 + EPSILON),
        );
        // A trigram whose last bigram is unseen backs off to 0.4 times the
        // unigram.
        close(
            sb.probability(&["a", "c", "b"], 2).unwrap(),
            0.4 * 3.0 / 16.0,
        );

        let laplace = LanguageModel::new(&table, " ", 3, v, n, Smoothing::Laplace { alpha: 0.5 });
        close(laplace.probability(&words, 0).unwrap(), 4.5 / 13.0);
        close(laplace.probability(&words, 1).unwrap(), 2.5 / 7.0);
        close(laplace.probability(&words, 2).unwrap(), 1.5 / 4.0);

        let linear = LanguageModel::new(
            &table,
            " ",
            3,
            v,
            n,
            Smoothing::LinearInterpolation {
                trigram_lambda: 0.5,
                bigram_lambda: 0.3,
                unigram_lambda: 0.2,
            },
        );
        let unigram_c = 0.2 * 2.0 / 16.0;
        let bigram_c = 0.3 * 1.0 / 2.5 + unigram_c;
        close(
            linear.probability(&words, 2).unwrap(),
            0.5 * 1.0 / 2.0 + bigram_c,
        );
        // An unseen trigram is its bigram, an unseen bigram its unigram.
        close(linear.probability(&["c", "b", "c"], 2).unwrap(), bigram_c);
        close(
            linear.probability(&["c", "a"], 1).unwrap(),
            0.2 * 5.0 / 16.0,
        );
        // The lambdas are divided by their sum, which may be off 1 by 0.001.
        let off = LanguageModel::new(
            &table,
            " ",
            3,
            v,
            n,
            Smoothing::LinearInterpolation {
                trigram_lambda: 0.5,
                bigram_lambda: 0.3,
                unigram_lambda: 0.2005,
            },
        );
        let sum = 1.0005;
        let unigram_c = 0.2005 / sum * 2.0 / 16.0;
        let bigram_c = 0.3 / sum * 1.0 / 2.5 + unigram_c;
        close(
            off.probability(&words, 2).unwrap(),
            0.5 / sum * 1.0 / 2.0 + bigram_c,
        );
    }

    /// The gram size bounds the order: 1 scores unigrams only, 2 bigrams.
    #[test]
    fn the_gram_size_bounds_the_order() {
        let table = Table::of(&[
            ("a", 4),
            ("b", 2),
            ("a b", 2),
            ("b c", 1),
            ("a b c", 1),
            ("c", 1),
        ]);
        let unigrams = LanguageModel::new(&table, " ", 1, 10, 6, Smoothing::default());
        assert_eq!(unigrams.probability(&["a", "b"], 1).unwrap(), 3.0 / 16.0);
        // A gram size of 0 is taken as 1.
        let none = LanguageModel::new(&table, " ", 0, 10, 6, Smoothing::default());
        assert_eq!(none.probability(&["a", "b", "c"], 2).unwrap(), 2.0 / 16.0);
        let bigrams = LanguageModel::new(&table, " ", 2, 10, 6, Smoothing::default());
        assert_eq!(
            bigrams.probability(&["a", "b", "c"], 2).unwrap(),
            1.0 / (2.0 + EPSILON)
        );
        // The separator joins the n-gram's words.
        let joined = Table::of(&[("a", 4), ("a_b", 2)]);
        let model = LanguageModel::new(&joined, "_", 2, 10, 6, Smoothing::default());
        assert_eq!(
            model.probability(&["a", "b"], 1).unwrap(),
            2.0 / (4.0 + EPSILON)
        );
    }

    /// `max_errors` is a number of words from 1, a share below, at least 1.
    #[test]
    fn max_errors_is_a_number_or_a_share() {
        let with = |max_errors: f64| NoisyChannel {
            max_errors,
            ..channel(5)
        };
        assert_eq!(with(0.5).most_changes(4), 2);
        assert_eq!(with(0.5).most_changes(1), 1);
        assert_eq!(with(0.1).most_changes(4), 1);
        assert_eq!(with(0.4).most_changes(5), 2);
        assert_eq!(with(0.5).most_changes(3), 2);
        assert_eq!(with(2.7).most_changes(10), 2);
        assert_eq!(with(1.0).most_changes(10), 1);
    }

    /// At most `most_changes` words change; corrections come best first,
    /// at most `size`; the text as written is kept only below confidence 1.
    #[test]
    fn the_search_bounds_the_changes_and_the_count() {
        let table = Table::of(&[
            ("ice", 5),
            ("cream", 5),
            ("ice cream", 5),
            ("nice", 1),
            ("dream", 1),
        ]);
        let model = LanguageModel::new(&table, " ", 2, 20, 5, Smoothing::default());
        let sets = [
            set("ise", &[("ice", 0.67), ("nice", 0.5)]),
            set("craem", &[("cream", 0.6), ("dream", 0.4)]),
        ];
        let one = NoisyChannel {
            max_errors: 1.0,
            ..channel(10)
        };
        let (best, _) = one.corrections(&model, &sets, || Ok(())).unwrap();
        assert!(!best.is_empty());
        assert!(
            best.iter()
                .all(|c| c.changed.iter().filter(|&&x| x).count() <= 1)
        );
        let two = NoisyChannel {
            max_errors: 2.0,
            ..channel(10)
        };
        let (best, _) = two.corrections(&model, &sets, || Ok(())).unwrap();
        assert_eq!(best[0].words, ["ice", "cream"]);
        assert!(best.windows(2).all(|w| w[0].score >= w[1].score));
        let (top, _) = NoisyChannel { size: 2, ..two }
            .corrections(&model, &sets, || Ok(()))
            .unwrap();
        assert_eq!(top, best[..2]);
        assert!(best.iter().all(|c| c.changed.contains(&true)));
        let (all, cutoff) = NoisyChannel {
            confidence: 0.0,
            ..two
        }
        .corrections(&model, &sets, || Ok(()))
        .unwrap();
        assert_eq!(cutoff, 0.0);
        assert!(all.iter().any(|c| !c.changed.contains(&true)));
    }

    /// A long phrase is ranked by its log sum though its score, e to that
    /// sum, underflows to 0; confidence 0 keeps it.
    #[test]
    fn long_phrases_are_ranked_though_their_score_underflows() {
        let table = Table::of(&[]);
        // Each position adds about -6.3 to the log sum; 200 of them, -1260.
        let model = LanguageModel::new(&table, " ", 1, 1_000_000, 1_000_000, Smoothing::default());
        let mut sets = vec![set("x", &[("b", 0.9), ("a", 0.5)])];
        sets.extend((1..200).map(|_| set("x", &[])));
        let (best, _) = NoisyChannel {
            confidence: 0.0,
            max_errors: 1.0,
            ..channel(5)
        }
        .corrections(&model, &sets, || Ok(()))
        .unwrap();
        let firsts: Vec<&str> = best.iter().map(|c| c.words[0].as_str()).collect();
        assert_eq!(firsts, ["x", "b", "a"]);
        assert!(best.iter().all(|c| c.score == 0.0));
    }

    /// Of corrections that score the same, the earlier words come first,
    /// both among the kept and in what is kept when `size` cuts them.
    #[test]
    fn ties_go_to_the_earlier_words() {
        let table = Table::of(&[("a", 1), ("b", 1), ("c", 1)]);
        let model = LanguageModel::new(&table, " ", 1, 10, 5, Smoothing::default());
        let sets = [set("x", &[("c", 0.5), ("b", 0.5), ("a", 0.5)])];
        let words = |size| {
            channel(size)
                .corrections(&model, &sets, || Ok(()))
                .unwrap()
                .0
                .into_iter()
                .map(|c| c.words.concat())
                .collect::<Vec<_>>()
        };
        assert_eq!(words(3), ["a", "b", "c"]);
        assert_eq!(words(1), ["a"]);
    }

    /// The search stops at `check`'s error and past `MAX_STEPS`.
    #[test]
    fn the_search_can_be_stopped() {
        let table = Table::of(&[("a", 1)]);
        let model = LanguageModel::new(&table, " ", 2, 10, 5, Smoothing::default());
        let candidates: Vec<(String, f32)> = (0..30).map(|i| (format!("w{i}"), 0.5)).collect();
        let refs: Vec<(&str, f32)> = candidates.iter().map(|(t, s)| (t.as_str(), *s)).collect();
        let sets: Vec<CandidateSet> = (0..6).map(|_| set("a", &refs)).collect();
        let all = NoisyChannel {
            max_errors: 6.0,
            ..channel(5)
        };
        let error = all
            .corrections(&model, &sets, || Err(LaurusError::invalid_argument("stop")))
            .unwrap_err();
        assert!(error.to_string().contains("stop"), "{error}");
        let error = all.corrections(&model, &sets, || Ok(())).unwrap_err();
        assert!(error.to_string().contains("too complex"), "{error}");
    }

    /// The settings of the smoothings are checked.
    #[test]
    fn smoothing_settings_are_checked() {
        assert!(Smoothing::default().validate().is_ok());
        assert!(
            Smoothing::StupidBackoff { discount: 0.0 }
                .validate()
                .is_err()
        );
        assert!(Smoothing::Laplace { alpha: f64::NAN }.validate().is_err());
        let linear = |t, b, u| Smoothing::LinearInterpolation {
            trigram_lambda: t,
            bigram_lambda: b,
            unigram_lambda: u,
        };
        assert!(linear(0.5, 0.3, 0.2).validate().is_ok());
        assert!(linear(0.5, 0.3, 0.3).validate().is_err());
        assert!(linear(-0.1, 0.9, 0.2).validate().is_err());
    }

    /// A choice of the words of `text`, split at spaces.
    fn choice(text: &str, channel: f64, change: bool) -> Choice {
        Choice {
            words: text.split(' ').map(str::to_string).collect(),
            channel,
            change,
        }
    }

    fn choice_search(most_changes: usize, size: usize, require_change: bool) -> ChoiceSearch {
        ChoiceSearch {
            most_changes,
            size,
            require_change,
        }
    }

    /// The choices of each combination `ranking` kept, best first.
    fn choices_of(ranking: &ChoiceRanking) -> Vec<Vec<usize>> {
        ranking.best.iter().map(|c| c.choices.clone()).collect()
    }

    /// Issue #2004: a choice of two words, a word split in two, scores each
    /// word after the words before it and its channel once, as the phrase of
    /// the words chosen would score; it then counts for the next position's
    /// n-grams.
    #[test]
    fn a_choice_of_two_words_scores_each_word_and_its_channel_once() {
        let table = Table::of(&[
            ("ice", 2),
            ("cream", 2),
            ("cone", 1),
            ("icecream", 1),
            ("ice cream", 2),
            ("cream cone", 1),
            ("ice cream cone", 1),
        ]);
        let model = LanguageModel::new(&table, " ", 3, 10, 7, Smoothing::default());
        let positions = vec![
            vec![
                choice("icecream", 0.9, false),
                choice("ice cream", 0.8, true),
            ],
            vec![choice("cone", 0.9, false)],
        ];
        let ranking = choice_search(1, 5, false)
            .best(&model, &positions, MAX_STEPS, || Ok(()))
            .unwrap();
        assert_eq!(choices_of(&ranking), [[1, 0], [0, 0]]);
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} != {b}");
        let split = ["ice", "cream", "cone"];
        let p = |words: &[&str], at| model.probability(words, at).unwrap().log10();
        close(
            ranking.best[0].log_score,
            0.8_f64.log10() + p(&split, 0) + p(&split, 1) + 0.9_f64.log10() + p(&split, 2),
        );
        let whole = ["icecream", "cone"];
        close(
            ranking.best[1].log_score,
            0.9_f64.log10() + p(&whole, 0) + 0.9_f64.log10() + p(&whole, 1),
        );
        assert_eq!(ranking.best[0].rank, 1);
        // Two choices at the first position, each with the one of the second.
        assert_eq!(ranking.steps, 4);
        assert!(ranking.complete);
    }

    /// Issue #2004: with `require_change`, the combination that keeps every
    /// position as written is not ranked; without, it is.
    #[test]
    fn the_text_as_written_is_ranked_only_when_no_change_is_required() {
        let table = Table::of(&[]);
        let model = LanguageModel::new(&table, " ", 1, 10, 10, Smoothing::default());
        let positions = vec![
            vec![choice("a", 0.95, false), choice("b", 0.5, true)],
            vec![choice("c", 0.95, false)],
        ];
        let required = choice_search(1, 5, true)
            .best(&model, &positions, MAX_STEPS, || Ok(()))
            .unwrap();
        assert_eq!(choices_of(&required), [[1, 0]]);
        let any = choice_search(1, 5, false)
            .best(&model, &positions, MAX_STEPS, || Ok(()))
            .unwrap();
        assert_eq!(choices_of(&any), [[0, 0], [1, 0]]);
    }

    /// Issue #2004: a combination changes at most `most_changes` positions,
    /// and at most `size` combinations are kept.
    #[test]
    fn the_changes_and_the_count_are_bounded() {
        let table = Table::of(&[]);
        let model = LanguageModel::new(&table, " ", 1, 10, 10, Smoothing::default());
        let both = vec![choice("a", 0.95, false), choice("x", 0.9, true)];
        let positions = vec![both.clone(), both];
        let best = |most, size| {
            choices_of(
                &choice_search(most, size, true)
                    .best(&model, &positions, MAX_STEPS, || Ok(()))
                    .unwrap(),
            )
        };
        assert_eq!(best(1, 5), [[0, 1], [1, 0]]);
        assert_eq!(best(2, 5), [vec![0, 1], vec![1, 0], vec![1, 1]]);
        assert_eq!(best(2, 1), [[0, 1]]);
        // Keeping none, it does not walk at all.
        let none = choice_search(2, 0, true)
            .best(&model, &positions, MAX_STEPS, || Ok(()))
            .unwrap();
        assert!(none.best.is_empty());
        assert_eq!(none.steps, 0);
    }

    /// Issue #2004: of one score, the smaller rank comes first, then the
    /// choices with the earlier indexes.
    #[test]
    fn ties_go_to_the_smaller_rank_then_the_earlier_choices() {
        let table = Table::of(&[]);
        let model = LanguageModel::new(&table, " ", 1, 10, 10, Smoothing::default());
        let positions = vec![
            vec![
                choice("a", 0.5, false),
                choice("x", 0.5, true),
                choice("y", 0.5, true),
            ],
            vec![choice("b", 0.5, false), choice("z", 0.5, true)],
        ];
        let ranking = choice_search(2, 10, false)
            .best(&model, &positions, MAX_STEPS, || Ok(()))
            .unwrap();
        assert_eq!(
            choices_of(&ranking),
            [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [2, 1]]
        );
        assert_eq!(
            ranking.best.iter().map(|c| c.rank).collect::<Vec<_>>(),
            [0, 1, 1, 2, 2, 3]
        );
    }

    /// Issue #2004: the search stops at `max_steps`, keeping the best of the
    /// combinations it scored, and says it did not score them all.
    #[test]
    fn the_search_stops_at_its_bound_with_the_best_it_scored() {
        let table = Table::of(&[]);
        let model = LanguageModel::new(&table, " ", 1, 10, 10, Smoothing::default());
        let three = vec![
            choice("a", 0.95, false),
            choice("x", 0.5, true),
            choice("y", 0.4, true),
        ];
        let positions = vec![three.clone(), three];
        let search = choice_search(2, 10, false);
        let cut = search.best(&model, &positions, 4, || Ok(())).unwrap();
        // "a" then each of the second position's three, before "x".
        assert_eq!(choices_of(&cut), [[0, 0], [0, 1], [0, 2]]);
        assert_eq!(cut.steps, 4);
        assert!(!cut.complete);
        // 3 choices at the first position, each with 3 at the second.
        let whole = search.best(&model, &positions, 12, || Ok(())).unwrap();
        assert_eq!(whole.best.len(), 9);
        assert_eq!(whole.steps, 12);
        assert!(whole.complete);
    }

    /// Issue #2004: the search calls `check` every 4096 steps and stops at
    /// its error.
    #[test]
    fn the_choice_search_can_be_stopped() {
        let table = Table::of(&[]);
        let model = LanguageModel::new(&table, " ", 1, 10, 10, Smoothing::default());
        let three = vec![
            choice("a", 0.95, false),
            choice("x", 0.5, true),
            choice("y", 0.4, true),
        ];
        // 3 + 9 + ... + 3^8 = 9,840 steps; the heap holds all 3^8
        // combinations, so no branch is cut.
        let positions = vec![three; 8];
        let search = choice_search(8, 10_000, false);
        let error = search
            .best(&model, &positions, MAX_STEPS, || {
                Err(LaurusError::invalid_argument("stop"))
            })
            .unwrap_err();
        assert!(error.to_string().contains("stop"), "{error}");
        let mut calls = 0;
        let whole = search
            .best(&model, &positions, MAX_STEPS, || {
                calls += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(whole.steps, 9_840);
        assert_eq!(calls, 2);
    }

    /// Issue #2004: once the heap is full, a branch that cannot beat its
    /// weakest is cut, which keeps the same best combinations with fewer
    /// steps; a channel score above 1 counts in the bound.
    #[test]
    fn branches_that_cannot_win_are_cut() {
        let table = Table::of(&[("x", 9), ("y", 1)]);
        let model = LanguageModel::new(&table, " ", 1, 20, 4, Smoothing::default());
        let three = vec![
            choice("a", 0.95, false),
            choice("x", 0.5, true),
            choice("y", 0.4, true),
        ];
        // The best kept choice is "x": channel 0.5 times (1 + 9) / 24 beats
        // "a" at 0.95 / 24.
        let positions = vec![three.clone(); 6];
        for size in [1, 3] {
            let whole = choice_search(6, 10_000, false)
                .best(&model, &positions, MAX_STEPS, || Ok(()))
                .unwrap();
            let cut = choice_search(6, size, false)
                .best(&model, &positions, MAX_STEPS, || Ok(()))
                .unwrap();
            assert_eq!(cut.best, whole.best[..size], "{size}");
            assert_eq!(whole.steps, 1_092);
            assert!(cut.steps < whole.steps / 2, "{size}: {}", cut.steps);
            assert!(cut.complete);
        }
        // A channel score far above 1 at the last position lifts every
        // branch that reaches it by more than the positions before it can
        // lower it: the bound of each earlier position counts it, so no
        // branch is cut before it gets there.
        let table = Table::of(&[("x", 5), ("y", 1)]);
        let model = LanguageModel::new(&table, " ", 1, 20, 4, Smoothing::default());
        let mut lifted = vec![three.clone(); 3];
        lifted.push(vec![choice("a", 0.95, false), choice("y", 1e6, true)]);
        let whole = choice_search(4, 10_000, false)
            .best(&model, &lifted, MAX_STEPS, || Ok(()))
            .unwrap();
        for size in 1..=4 {
            let cut = choice_search(4, size, false)
                .best(&model, &lifted, MAX_STEPS, || Ok(()))
                .unwrap();
            assert_eq!(cut.best, whole.best[..size], "lifted, {size}");
        }
    }
}
