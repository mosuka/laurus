//! Spelling suggestions drawn from an index's own terms: a port of Apache
//! Lucene's `DirectSpellChecker` (Issue #598).
//!
//! The checker keeps no dictionary of its own. It reads the candidates and
//! their document frequencies from the terms dictionary of the field being
//! corrected, through [`LexicalIndexReader::matching_terms`] with a
//! [`LevenshteinAutomaton`], so there is nothing to rebuild: a document's
//! words are suggested once a reader sees it, and a deleted document's words
//! still count until a merge removes them, as in Lucene.
//!
//! Its settings, their defaults and checks, the score of a candidate and the
//! orders of the suggestions it shares with Lucene are those of Lucene
//! 10.6.0's `org.apache.lucene.search.spell.DirectSpellChecker`, and the
//! three [`SuggestMode`]s are those of `SuggestMode`, with these
//! differences:
//!
//! - The default order is a noisy-channel score,
//!   [`SuggestWordComparator::NoisyChannel`], measured to rank corrections
//!   better than Lucene's default, [`SuggestWordComparator::Score`], which
//!   is an option (Issue #1944).
//! - Lucene's `StringDistance` measures are those that Elasticsearch's
//!   `string_distance` selects ([`StringDistance`], Issue #1994). With one
//!   other than the internal one, the kept candidates are compared with a
//!   new one by that distance's score, where Lucene compares the new one's
//!   internal score; see [`DirectSpellChecker::suggest_similar`]. Of
//!   Lucene's comparators, only its two built-in ones are ported.
//! - A `num_sug` or `max_inspections` of 0 gives no suggestions, where Lucene
//!   fails with an exception.
//! - Lucene's `FuzzyTermsEnum` lowers the edit distance it enumerates once
//!   the candidates kept all score higher than a term at that distance could;
//!   see [`DirectSpellChecker::suggest_similar`].
//! - Lucene enumerates the terms within 1 edit first. For a word no document
//!   holds, the checker enumerates the terms once, within
//!   [`DirectSpellChecker::max_edits`] edits, when both enumerations fix the
//!   same prefix; the candidates are the same (see
//!   [`DirectSpellChecker::suggest_similar`]).
//!
//! Elasticsearch's term suggester and Solr's `DirectSolrSpellChecker` are
//! built on Lucene's, with the same defaults for the settings they expose.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashSet};

use serde::{Deserialize, Serialize};

use crate::error::{LaurusError, Result};
use crate::lexical::index::inverted::core::automaton::LevenshteinAutomaton;
use crate::lexical::reader::LexicalIndexReader;

use super::string_distance::StringDistance;

/// The most edits a suggestion can be from the word it corrects, as in
/// Lucene (`LevenshteinAutomata.MAXIMUM_SUPPORTED_DISTANCE`).
pub const MAXIMUM_SUPPORTED_DISTANCE: u32 = 2;

/// A word of this many bytes or more keeps the two passes, even if the index
/// lacks it (Issue #1943). A shorter word has fewer than 2^24 code points,
/// below which a term within 1 edit scores higher in `f32` than any term
/// further away.
const ONE_WALK_MAX_BYTES: usize = 1 << 24;

/// When [`DirectSpellChecker::suggest_similar`] suggests anything, as
/// Lucene's `SuggestMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SuggestMode {
    /// Suggest only for a word that no document of the field holds
    /// (Lucene's `SUGGEST_WHEN_NOT_IN_INDEX`). The default.
    #[default]
    WhenNotInIndex,
    /// Suggest only words that more documents hold than hold the word
    /// itself (`SUGGEST_MORE_POPULAR`), so that a misspelling that some
    /// documents also hold still gets a correction.
    MorePopular,
    /// Suggest whether or not documents hold the word (`SUGGEST_ALWAYS`).
    Always,
}

/// The order of [`DirectSpellChecker::suggest_similar`]'s suggestions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SuggestWordComparator {
    /// By a noisy-channel score, highest first: `ln(freq + 1) + edits ×
    /// ln 0.003`, the document frequency as how likely the word is, and a
    /// probability of 0.003 per edit as how likely its misspelling is. Ties
    /// are ordered as [`Self::Score`] orders them. The default (Issue
    /// #1944).
    ///
    /// A word one edit closer comes first unless the other's document
    /// frequency plus one is more than 1 ÷ 0.003 (about 333) times its own:
    /// against a closer word one document holds, the other needs 666. On two
    /// sets of
    /// misspellings against a million MS MARCO passages, it put a correction
    /// first 1.2 to 3.1 points more often than `Score`
    /// (`laurus/examples/spelling_ranking_eval.rs`); 0.003 is the
    /// probability that measurement chose.
    #[default]
    NoisyChannel,
    /// By score, then document frequency, both highest first, then the
    /// word (Lucene's `SuggestWordScoreComparator`, Lucene's default).
    Score,
    /// By document frequency, then score, both highest first, then the
    /// word (`SuggestWordFrequencyComparator`).
    Frequency,
}

impl SuggestMode {
    /// Every mode, in the order of the variants.
    pub const ALL: [SuggestMode; 3] = [
        SuggestMode::WhenNotInIndex,
        SuggestMode::MorePopular,
        SuggestMode::Always,
    ];

    /// The mode's name in a request of a front end (Issue #1945): the
    /// variant's name in snake case.
    pub fn as_str(self) -> &'static str {
        match self {
            SuggestMode::WhenNotInIndex => "when_not_in_index",
            SuggestMode::MorePopular => "more_popular",
            SuggestMode::Always => "always",
        }
    }
}

impl std::str::FromStr for SuggestMode {
    type Err = LaurusError;

    /// Reads a mode's name ([`SuggestMode::as_str`]), ignoring ASCII case
    /// and surrounding whitespace.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error naming the accepted names for any
    /// other text.
    fn from_str(name: &str) -> Result<Self> {
        parse_name("suggest mode", name, &Self::ALL, |mode| mode.as_str())
    }
}

impl SuggestWordComparator {
    /// Every comparator, in the order of the variants.
    pub const ALL: [SuggestWordComparator; 3] = [
        SuggestWordComparator::NoisyChannel,
        SuggestWordComparator::Score,
        SuggestWordComparator::Frequency,
    ];

    /// The comparator's name in a request of a front end (Issue #1945): the
    /// variant's name in snake case.
    pub fn as_str(self) -> &'static str {
        match self {
            SuggestWordComparator::NoisyChannel => "noisy_channel",
            SuggestWordComparator::Score => "score",
            SuggestWordComparator::Frequency => "frequency",
        }
    }
}

impl std::str::FromStr for SuggestWordComparator {
    type Err = LaurusError;

    /// Reads a comparator's name ([`SuggestWordComparator::as_str`]),
    /// ignoring ASCII case and surrounding whitespace.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error naming the accepted names for any
    /// other text.
    fn from_str(name: &str) -> Result<Self> {
        parse_name("comparator", name, &Self::ALL, |comparator| {
            comparator.as_str()
        })
    }
}

/// The value of `values` whose name is `name`, ignoring ASCII case and
/// surrounding whitespace (as `DynamicFieldPolicy` reads its names), or an
/// invalid-argument error that names `kind` and lists the names.
pub(super) fn parse_name<T: Copy>(
    kind: &str,
    name: &str,
    values: &[T],
    as_str: impl Fn(T) -> &'static str,
) -> Result<T> {
    let trimmed = name.trim();
    values
        .iter()
        .copied()
        .find(|value| as_str(*value).eq_ignore_ascii_case(trimmed))
        .ok_or_else(|| {
            let names: Vec<&str> = values.iter().map(|value| as_str(*value)).collect();
            LaurusError::invalid_argument(format!(
                "unknown {kind} {name:?}, expected one of: {}",
                names.join(", ")
            ))
        })
}

/// A suggested correction, as Lucene's `SuggestWord`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuggestWord {
    /// The suggested word, a term of the field.
    pub string: String,
    /// The suggestion's score by the checker's string distance
    /// ([`DirectSpellChecker::string_distance`]): by default,
    /// `1 − edits ÷ length`, where the length is the shorter of the two
    /// words in code points.
    pub score: f32,
    /// The number of documents of the field that hold the word, deleted
    /// documents that a merge has not yet removed included, as in Lucene.
    pub freq: u64,
}

/// Suggests corrections for a word from the terms of a field of the index
/// (Lucene's `DirectSpellChecker`).
///
/// The defaults are Lucene's, but for the order, which is the noisy channel
/// of Issue #1944 ([`SuggestWordComparator::NoisyChannel`]); build another
/// configuration with the `with_*` methods.
///
/// # Example
///
/// ```
/// use laurus::spelling::DirectSpellChecker;
///
/// let checker = DirectSpellChecker::default().with_accuracy(0.6);
/// assert_eq!(checker.max_edits(), 2);
/// assert_eq!(checker.accuracy(), 0.6);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct DirectSpellChecker {
    max_edits: u32,
    min_prefix: usize,
    max_inspections: usize,
    accuracy: f32,
    threshold_frequency: f32,
    min_query_length: usize,
    max_query_length: usize,
    max_query_frequency: f32,
    lower_case_terms: bool,
    comparator: SuggestWordComparator,
    distance: StringDistance,
}

impl Default for DirectSpellChecker {
    /// Lucene's defaults, but for the order: at most 2 edits, the first code
    /// point fixed, 5 candidates inspected per suggestion, accuracy 0.5, no
    /// frequency threshold, words of 4 code points or more, words held by at
    /// most 1% of the documents, lowercased, scored by the internal edit
    /// distance, ordered by the noisy-channel score (Lucene orders by
    /// score).
    fn default() -> Self {
        DirectSpellChecker {
            max_edits: MAXIMUM_SUPPORTED_DISTANCE,
            min_prefix: 1,
            max_inspections: 5,
            accuracy: 0.5,
            threshold_frequency: 0.0,
            min_query_length: 4,
            max_query_length: usize::MAX,
            max_query_frequency: 0.01,
            lower_case_terms: true,
            comparator: SuggestWordComparator::NoisyChannel,
            distance: StringDistance::Internal,
        }
    }
}

impl DirectSpellChecker {
    /// The most edits a suggestion can be from the word. The default is 2.
    pub fn max_edits(&self) -> u32 {
        self.max_edits
    }

    /// Sets the most edits a suggestion can be from the word: 1 or 2.
    ///
    /// Most misspellings are 1 edit away, so 1 is faster and more precise,
    /// at the cost of missing the others.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for any other value, as Lucene
    /// refuses it.
    pub fn with_max_edits(mut self, max_edits: u32) -> Result<Self> {
        if !(1..=MAXIMUM_SUPPORTED_DISTANCE).contains(&max_edits) {
            return Err(LaurusError::invalid_argument(format!(
                "max_edits must be 1..={MAXIMUM_SUPPORTED_DISTANCE}, got {max_edits}"
            )));
        }
        self.max_edits = max_edits;
        Ok(self)
    }

    /// How many leading code points a suggestion must share with the word.
    /// The default is 1.
    pub fn min_prefix(&self) -> usize {
        self.min_prefix
    }

    /// Sets how many leading code points a suggestion must share with the
    /// word. Misspellings rarely change the first letter, so 1 is both
    /// faster and more accurate than 0.
    pub fn with_min_prefix(mut self, min_prefix: usize) -> Self {
        self.min_prefix = min_prefix;
        self
    }

    /// How many candidates are kept for each suggestion asked for. The
    /// default is 5.
    pub fn max_inspections(&self) -> usize {
        self.max_inspections
    }

    /// Sets how many candidates are kept for each suggestion asked for.
    ///
    /// The candidates closest to the word are kept, `num_sug ×
    /// max_inspections` of them, and the suggestions are the best of those
    /// by the [`SuggestWordComparator`]; a larger number lets the document
    /// frequency reorder more of them.
    pub fn with_max_inspections(mut self, max_inspections: usize) -> Self {
        self.max_inspections = max_inspections;
        self
    }

    /// The least score a suggestion must have. The default is 0.5.
    pub fn accuracy(&self) -> f32 {
        self.accuracy
    }

    /// Sets the least score a suggestion must have.
    pub fn with_accuracy(mut self, accuracy: f32) -> Self {
        self.accuracy = accuracy;
        self
    }

    /// How many documents a suggestion must hold: from 1 up, a whole number
    /// of documents it must hold more than; below 1, a fraction of the
    /// documents, rounded down, that it must hold at least. The default is
    /// 0.
    pub fn threshold_frequency(&self) -> f32 {
        self.threshold_frequency
    }

    /// Sets how many documents a suggestion must hold.
    ///
    /// A value of 1 or more is a whole number of documents, which a
    /// suggestion must hold more than (so 1 asks for 2 or more); a value
    /// between 0 and 1 is a fraction of the documents, rounded down, which a
    /// suggestion must hold at least. Raising it keeps rare misspellings in
    /// the index from being suggested.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for a value of 1 or more that is
    /// not a whole number, as Lucene refuses it.
    pub fn with_threshold_frequency(mut self, threshold_frequency: f32) -> Result<Self> {
        check_absolute("threshold_frequency", threshold_frequency)?;
        self.threshold_frequency = threshold_frequency;
        Ok(self)
    }

    /// The shortest word, in code points, that gets suggestions. The
    /// default is 4.
    pub fn min_query_length(&self) -> usize {
        self.min_query_length
    }

    /// Sets the shortest word, in code points, that gets suggestions.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for a length above
    /// [`Self::max_query_length`], as Lucene refuses it.
    pub fn with_min_query_length(mut self, min_query_length: usize) -> Result<Self> {
        if min_query_length > self.max_query_length {
            return Err(LaurusError::invalid_argument(format!(
                "min_query_length must not be greater than max_query_length ({}), got {min_query_length}",
                self.max_query_length
            )));
        }
        self.min_query_length = min_query_length;
        Ok(self)
    }

    /// The longest word, in code points, that gets suggestions. The default
    /// is unbounded.
    pub fn max_query_length(&self) -> usize {
        self.max_query_length
    }

    /// Sets the longest word, in code points, that gets suggestions.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for a length below
    /// [`Self::min_query_length`], as Lucene refuses it.
    pub fn with_max_query_length(mut self, max_query_length: usize) -> Result<Self> {
        if max_query_length < self.min_query_length {
            return Err(LaurusError::invalid_argument(format!(
                "max_query_length must not be smaller than min_query_length ({}), got {max_query_length}",
                self.min_query_length
            )));
        }
        self.max_query_length = max_query_length;
        Ok(self)
    }

    /// The most documents that can hold a word that gets suggestions: from
    /// 1 up, a whole number of documents; below 1, a fraction of them,
    /// rounded up. The default is 0.01.
    pub fn max_query_frequency(&self) -> f32 {
        self.max_query_frequency
    }

    /// Sets the most documents that can hold a word that gets suggestions:
    /// from 1 up, a whole number of documents; below 1, a fraction of them,
    /// rounded up.
    ///
    /// A word that many documents hold is unlikely to be misspelled, so it
    /// gets no suggestions in any [`SuggestMode`].
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for a value of 1 or more that is
    /// not a whole number, as Lucene refuses it.
    pub fn with_max_query_frequency(mut self, max_query_frequency: f32) -> Result<Self> {
        check_absolute("max_query_frequency", max_query_frequency)?;
        self.max_query_frequency = max_query_frequency;
        Ok(self)
    }

    /// Whether the word is lowercased before it is looked up. The default
    /// is `true`.
    pub fn lower_case_terms(&self) -> bool {
        self.lower_case_terms
    }

    /// Sets whether the word is lowercased before it is looked up. Turn it
    /// off for a word that is already analyzed with the field's analyzer,
    /// as Elasticsearch's term suggester does.
    pub fn with_lower_case_terms(mut self, lower_case_terms: bool) -> Self {
        self.lower_case_terms = lower_case_terms;
        self
    }

    /// The order of the suggestions. The default is
    /// [`SuggestWordComparator::NoisyChannel`].
    pub fn comparator(&self) -> SuggestWordComparator {
        self.comparator
    }

    /// Sets the order of the suggestions.
    pub fn with_comparator(mut self, comparator: SuggestWordComparator) -> Self {
        self.comparator = comparator;
        self
    }

    /// The distance that scores the candidates (Issue #1994). The default
    /// is [`StringDistance::Internal`].
    pub fn string_distance(&self) -> StringDistance {
        self.distance
    }

    /// Sets the distance that scores the candidates (Lucene's
    /// `setDistance`, Elasticsearch's `string_distance`). The candidates are
    /// the same, the terms within [`Self::max_edits`]; the distance gives
    /// each its score, which [`Self::accuracy`] is compared with, the queue
    /// of [`Self::max_inspections`] keeps the best of, and
    /// [`SuggestWordComparator::Score`] orders by. See
    /// [`Self::suggest_similar`].
    pub fn with_string_distance(mut self, distance: StringDistance) -> Self {
        self.distance = distance;
        self
    }

    /// Suggests corrections for `text` from the terms of `field` that
    /// `reader` holds (Lucene's `suggestSimilar`).
    ///
    /// 1. A word shorter than [`Self::min_query_length`] or longer than
    ///    [`Self::max_query_length`] code points gets none, nor does one that
    ///    more documents hold than [`Self::max_query_frequency`] allows, nor,
    ///    in [`SuggestMode::WhenNotInIndex`], one that any document holds.
    /// 2. The candidates are the field's terms within 1 edit of the word
    ///    that share its first [`Self::min_prefix`] code points, and, if
    ///    fewer than `num_sug ×` [`Self::max_inspections`] of them are kept,
    ///    those within [`Self::max_edits`] edits that share its first
    ///    `max(min_prefix, max_edits − 1)` code points. An edit inserts,
    ///    deletes or substitutes one code point, or swaps two adjacent ones.
    /// 3. A candidate's score is [`Self::string_distance`]'s: by default,
    ///    `1 − edits ÷ length`, where the length is the shorter of the two in
    ///    code points. A candidate is dropped if it is the word itself, if
    ///    its score is below [`Self::accuracy`], if its document frequency
    ///    falls short of [`Self::threshold_frequency`], or, in
    ///    [`SuggestMode::MorePopular`], if it is not above the word's own. Of
    ///    the rest, the `num_sug × max_inspections` with the highest scores
    ///    are kept, the ones first in term order among those with equal
    ///    scores.
    /// 4. The kept candidates are ordered by [`Self::comparator`] and cut to
    ///    `num_sug`. Words with equal score and frequency are in the order
    ///    of their UTF-16 code units, as Java compares strings.
    ///
    /// Document frequencies are summed across segments and count deleted
    /// documents until a merge removes them, as Lucene's `docFreq` does; the
    /// number of documents a fraction is taken of is the reader's
    /// [`LexicalIndexReader::max_doc`], which counts them too, as Lucene's
    /// `maxDoc` does. A segment without a terms dictionary (Issue #1196)
    /// gives no candidates and counts nothing.
    ///
    /// Lucene's `FuzzyTermsEnum` also stops enumerating terms at an edit
    /// distance once the kept candidates are all closer than any such term
    /// could be. That only saves work: such a term is dropped by the check
    /// on the kept candidates' lowest score anyway. This port leaves it out.
    /// That the results are the same is reasoned from Lucene's source, not
    /// checked by running Lucene. For an empty word, the same step leaves
    /// Lucene enumerating only the empty term, so an empty word gets no
    /// suggestions here either.
    ///
    /// With a distance other than the internal one, Lucene skips a candidate
    /// whose internal score is at most the lowest kept score of that
    /// distance, two scales that every distance but Damerau-Levenshtein can
    /// cross (Levenshtein for an insertion or a deletion, as it divides by
    /// the longer length), so that a better candidate later in term order
    /// can be lost.
    /// This port compares the distance's score with the kept ones, so the
    /// kept candidates are the best by that distance whatever the order of
    /// the terms (Issue #1994).
    ///
    /// For a word no document holds, the second pass of step 2 usually runs,
    /// so the terms are enumerated once, within [`Self::max_edits`] edits,
    /// when both passes fix the same prefix (`min_prefix ≥ max_edits − 1`,
    /// as by default), the distance is the internal one or
    /// [`StringDistance::DamerauLevenshtein`], whose scores are the same,
    /// and the word is shorter than 2^24 bytes. The
    /// candidates are those of the two passes: a term within 1 edit scores
    /// higher than any term further away, or, for a word of 2 code points,
    /// as high and first in term order (it is then the word's first code
    /// point alone), so the candidates kept within 1 edit are always the
    /// first of those kept within [`Self::max_edits`]. (For a word of 2^24
    /// code points or more, the `f32` scores can tie.)
    ///
    /// # Arguments
    ///
    /// * `reader` - The index to draw the suggestions from.
    /// * `field` - The field whose terms are suggested.
    /// * `text` - The word to correct, as indexed (already analyzed), unless
    ///   [`Self::lower_case_terms`] lowercases it.
    /// * `num_sug` - The most suggestions to return.
    /// * `mode` - When to suggest.
    ///
    /// # Returns
    ///
    /// The suggestions, best first. A field the reader does not hold, a
    /// reader that cannot enumerate terms, an empty word and a `num_sug` or
    /// [`Self::max_inspections`] of 0 give none.
    ///
    /// # Errors
    ///
    /// Returns an error if a terms dictionary cannot be read.
    pub fn suggest_similar(
        &self,
        reader: &dyn LexicalIndexReader,
        field: &str,
        text: &str,
        num_sug: usize,
        mode: SuggestMode,
    ) -> Result<Vec<SuggestWord>> {
        if num_sug == 0 {
            return Ok(Vec::new());
        }
        let text_length = text.chars().count();
        if text_length < self.min_query_length || text_length > self.max_query_length {
            return Ok(Vec::new());
        }

        let lowercased;
        let text = if self.lower_case_terms {
            lowercased = text.to_lowercase();
            lowercased.as_str()
        } else {
            text
        };
        if text.is_empty() {
            // Lucene's `FuzzyTermsEnum` drops to 0 edits for a word of no
            // code points (its highest score at any distance is then −∞, no
            // higher than the initial bottom), so only the empty term is
            // enumerated, and it is the word itself.
            return Ok(Vec::new());
        }

        let doc_freq = saturating_i64(reader.term_doc_freq(field, text)?);
        if mode == SuggestMode::WhenNotInIndex && doc_freq > 0 {
            return Ok(Vec::new());
        }

        let max_doc = reader.max_doc() as f32;
        // As Lucene: an absolute limit from 1 up, else a fraction of the
        // documents rounded up, the product taken in `f32`. Lucene writes it
        // as `if absolute … else if fraction …`, both returning nothing, which
        // is this `||`: the fraction is compared whenever the absolute limit
        // does not refuse the word. Lucene's `int` casts become `i64` ones
        // here, the same within Lucene's range, since an index here can hold
        // more than `i32::MAX` documents.
        if (self.max_query_frequency >= 1.0 && doc_freq as f32 > self.max_query_frequency)
            || doc_freq > (f64::from(self.max_query_frequency * max_doc)).ceil() as i64
        {
            return Ok(Vec::new());
        }

        let mut floor = if mode == SuggestMode::MorePopular {
            doc_freq
        } else {
            0
        };
        if self.threshold_frequency >= 1.0 {
            floor = floor.max(self.threshold_frequency as i64);
        } else if self.threshold_frequency > 0.0 {
            floor = floor.max((self.threshold_frequency * max_doc) as i64 - 1);
        }

        let inspections = num_sug.saturating_mul(self.max_inspections);
        let walk_once = self.walks_once(doc_freq, text);
        let candidates = self.candidates(reader, field, text, inspections, floor, walk_once)?;

        // Each suggestion with its edits, which the noisy-channel order reads
        // and `SuggestWord` does not carry.
        let mut ranked: Vec<(SuggestWord, usize)> = candidates
            .into_iter()
            .map(|candidate| {
                let word = SuggestWord {
                    string: candidate.term,
                    score: candidate.boost,
                    freq: candidate.doc_freq,
                };
                (word, candidate.edits)
            })
            .collect();
        match self.comparator {
            SuggestWordComparator::NoisyChannel => {
                ranked.sort_by(|a, b| compare_by_noisy_channel((&b.0, b.1), (&a.0, a.1)))
            }
            SuggestWordComparator::Score => ranked.sort_by(|a, b| compare_by_score(&b.0, &a.0)),
            SuggestWordComparator::Frequency => {
                ranked.sort_by(|a, b| compare_by_frequency(&b.0, &a.0))
            }
        }
        ranked.truncate(num_sug);
        Ok(ranked.into_iter().map(|(word, _)| word).collect())
    }

    /// Whether the terms for `text`, which `doc_freq` documents hold, are
    /// walked once, at [`Self::max_edits`], rather than first at 1 edit
    /// (Issue #1943): for a word the index lacks, whose first pass seldom
    /// keeps enough, when that gives the two passes' candidates (see
    /// `candidates`).
    ///
    /// It relies on the internal edit distance's scores, which put every
    /// candidate within 1 edit above every one further away, so another
    /// distance runs the two passes (Issue #1994).
    fn walks_once(&self, doc_freq: i64, text: &str) -> bool {
        doc_freq == 0
            && self.distance.is_internal_edit_distance()
            && self.passes_fix_the_same_prefix()
            && text.len() < ONE_WALK_MAX_BYTES
    }

    /// Whether the pass at 1 edit and the pass at [`Self::max_edits`] fix
    /// the same prefix, `max(min_prefix, edits − 1)` code points.
    fn passes_fix_the_same_prefix(&self) -> bool {
        self.min_prefix >= (self.max_edits as usize).saturating_sub(1)
    }

    /// The candidates of Lucene's two passes: those within 1 edit, then, if
    /// fewer than `inspections` of them are kept, those within
    /// [`Self::max_edits`] that the first pass did not keep.
    ///
    /// With `walk_once`, only the pass at [`Self::max_edits`] runs. That
    /// gives the same candidates, with the same scores and frequencies, when
    /// both passes fix the same prefix (`passes_fix_the_same_prefix`) and the
    /// word has fewer than 2^24 code points (`walks_once` checks both). A
    /// term within 1 edit of a word of `L` code points scores at least
    /// `1 − 1 ÷ (L − 1)`, and a term 2 edits away at most `1 − 2 ÷ L`, which
    /// is lower for `2 < L < 2^24` in `f32` (checked for every such `L`; the
    /// two first meet at 22,369,623). For `L = 1` the first scores 0 and the
    /// second −1. For `L = 2` both can score 0, but a term within 1 edit
    /// scores 0 only if it is the word's first code point alone; it shares
    /// the fixed prefix, so it is the first term walked and the queue keeps
    /// it over later terms of equal score. So every candidate within 1 edit
    /// ranks above every other one, and the first pass's kept candidates are
    /// the first of the second pass's: if the first pass keeps
    /// `inspections`, the second keeps the same ones, and if it keeps fewer,
    /// the second keeps them all.
    fn candidates(
        &self,
        reader: &dyn LexicalIndexReader,
        field: &str,
        text: &str,
        inspections: usize,
        floor: i64,
        walk_once: bool,
    ) -> Result<Vec<Candidate>> {
        if walk_once {
            return self.inspect(reader, field, text, inspections, floor, self.max_edits);
        }
        // Try 1 edit first, "in case we get lucky", as Lucene puts it.
        let mut candidates = self.inspect(reader, field, text, inspections, floor, 1)?;
        if self.max_edits > 1 && candidates.len() < inspections {
            let mut seen: HashSet<String> = candidates.iter().map(|c| c.term.clone()).collect();
            for candidate in
                self.inspect(reader, field, text, inspections, floor, self.max_edits)?
            {
                if seen.insert(candidate.term.clone()) {
                    candidates.push(candidate);
                }
            }
        }
        Ok(candidates)
    }

    /// The candidates within `edits` edits of `text` that pass the checks,
    /// the `inspections` closest of them (the private `suggestSimilar` of
    /// Lucene, which `FuzzyTermsEnum` feeds).
    fn inspect(
        &self,
        reader: &dyn LexicalIndexReader,
        field: &str,
        text: &str,
        inspections: usize,
        floor: i64,
        edits: u32,
    ) -> Result<Vec<Candidate>> {
        let prefix = self.min_prefix.max(edits as usize - 1);
        let automaton = LevenshteinAutomaton::new(text, edits, prefix, true);
        #[cfg(test)]
        test_hooks::record_walk();
        let Some(terms) = reader.matching_terms(field, &automaton)? else {
            return Ok(Vec::new());
        };
        let text_length = text.chars().count();

        // A min-heap: its top is the candidate to drop first.
        let mut queue: BinaryHeap<Reverse<Candidate>> = BinaryHeap::new();
        // Whether a candidate of `score` would not enter the full queue.
        let outranked = |queue: &BinaryHeap<Reverse<Candidate>>, score: f32| {
            queue.len() >= inspections
                && queue
                    .peek()
                    .is_some_and(|Reverse(lowest)| score <= lowest.boost)
        };
        // Issue #1994: another distance scores a candidate after the checks
        // below, and the queue compares that score, on its own scale, where
        // Lucene compares the internal boost with the queue's rescored ones.
        // Damerau-Levenshtein's values are the internal ones, taken here
        // from the automaton.
        let rescored = !self.distance.is_internal_edit_distance();
        for (term, doc_freq) in terms {
            // The terms come in ascending order, as `FuzzyTermsEnum`
            // visits them, and each is within `edits` of `text`.
            let Some(distance) = automaton.distance(&term) else {
                continue;
            };
            let boost = boost(distance, term.chars().count(), text_length);
            if !rescored && outranked(&queue, boost) {
                continue;
            }
            if term == text {
                continue;
            }
            if saturating_i64(doc_freq) <= floor {
                continue;
            }
            let score = if rescored {
                let score = self.distance.score(text, &term);
                if outranked(&queue, score) {
                    continue;
                }
                score
            } else {
                boost
            };
            if score < self.accuracy {
                continue;
            }
            queue.push(Reverse(Candidate {
                term,
                boost: score,
                doc_freq,
                edits: distance,
            }));
            if queue.len() > inspections {
                queue.pop();
            }
        }
        Ok(queue
            .into_iter()
            .map(|Reverse(candidate)| candidate)
            .collect())
    }
}

/// A candidate kept while inspecting terms (Lucene's `ScoreTerm`).
#[derive(Debug, Clone)]
struct Candidate {
    term: String,
    boost: f32,
    doc_freq: u64,
    /// The edits from the word, for the noisy-channel order (Issue #1944).
    edits: usize,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    /// Lucene's `ScoreTerm.compareTo`: by boost, and among equal boosts the
    /// greater term first, so that the queue drops the lowest boost, and of
    /// equal ones the term that comes last.
    fn cmp(&self, other: &Self) -> Ordering {
        if self.term == other.term {
            Ordering::Equal
        } else if self.boost == other.boost {
            other.term.as_bytes().cmp(self.term.as_bytes())
        } else {
            self.boost.total_cmp(&other.boost)
        }
    }
}

/// The boost of a candidate `edits` from the word (`FuzzyTermsEnum`): 1 for
/// the word itself, else `1 − edits ÷ min(candidate length, word length)`
/// in code points, computed in `f32`.
fn boost(edits: usize, candidate_length: usize, text_length: usize) -> f32 {
    if edits == 0 {
        1.0
    } else {
        1.0 - edits as f32 / candidate_length.min(text_length) as f32
    }
}

/// The probability of one edit in [`SuggestWordComparator::NoisyChannel`]'s
/// score, chosen by the evaluation of Issue #1944: of the values tried, the
/// one whose gain over `Score` stayed above its interval's zero on both sets
/// of misspellings and in both modes.
const NOISY_CHANNEL_EDIT_PROBABILITY: f64 = 0.003;

/// [`SuggestWordComparator::NoisyChannel`]'s score of a suggestion `edits`
/// edits from the word: `ln(freq + 1) + edits × ln p`. Of the evaluation's
/// `ln((freq + 1) / (docs + 1))`, the `docs` is the same for every candidate,
/// so it is left out.
fn noisy_channel_score(word: &SuggestWord, edits: usize) -> f64 {
    (word.freq as f64 + 1.0).ln() + edits as f64 * NOISY_CHANNEL_EDIT_PROBABILITY.ln()
}

/// [`SuggestWordComparator::NoisyChannel`], ascending: the noisy-channel
/// score, then as [`compare_by_score`].
fn compare_by_noisy_channel(
    first: (&SuggestWord, usize),
    second: (&SuggestWord, usize),
) -> Ordering {
    noisy_channel_score(first.0, first.1)
        .total_cmp(&noisy_channel_score(second.0, second.1))
        .then_with(|| compare_by_score(first.0, second.0))
}

/// Lucene's `SuggestWordScoreComparator`, ascending: score, then frequency,
/// then the word reversed.
fn compare_by_score(first: &SuggestWord, second: &SuggestWord) -> Ordering {
    compare_f32(first.score, second.score)
        .then(first.freq.cmp(&second.freq))
        .then_with(|| compare_utf16(&second.string, &first.string))
}

/// Lucene's `SuggestWordFrequencyComparator`, ascending: frequency, then
/// score, then the word reversed.
fn compare_by_frequency(first: &SuggestWord, second: &SuggestWord) -> Ordering {
    first
        .freq
        .cmp(&second.freq)
        .then(compare_f32(first.score, second.score))
        .then_with(|| compare_utf16(&second.string, &first.string))
}

/// Java's `>` and `<` on two floats: unordered values compare equal.
fn compare_f32(a: f32, b: f32) -> Ordering {
    a.partial_cmp(&b).unwrap_or(Ordering::Equal)
}

/// Java's `String.compareTo`: by UTF-16 code units, which differs from the
/// order of code points (and of UTF-8 bytes) between a supplementary
/// character and one from U+E000 to U+FFFF.
fn compare_utf16(a: &str, b: &str) -> Ordering {
    a.encode_utf16().cmp(b.encode_utf16())
}

/// A count as a signed number, for Lucene's comparisons with thresholds
/// that may be negative.
fn saturating_i64(count: u64) -> i64 {
    i64::try_from(count).unwrap_or(i64::MAX)
}

/// Lucene's check of `thresholdFrequency` and `maxQueryFrequency`: a value
/// of 1 or more is a number of documents, so it must be whole (`value !=
/// (int) value` is refused, the `int` cast saturating as Rust's does).
fn check_absolute(name: &str, value: f32) -> Result<()> {
    if value >= 1.0 && (value as i32) as f32 != value {
        return Err(LaurusError::invalid_argument(format!(
            "{name} of 1 or more is a number of documents and must be whole, got {value}"
        )));
    }
    Ok(())
}

/// A count of the checker's enumerations, for tests (Issue #1943).
#[cfg(test)]
mod test_hooks {
    use std::cell::Cell;

    thread_local! {
        static WALKS: Cell<usize> = const { Cell::new(0) };
    }

    /// One enumeration of a field's terms by a pass.
    pub(super) fn record_walk() {
        WALKS.with(|count| count.set(count.get() + 1));
    }

    /// The enumerations on this thread since the last call, which resets
    /// the count.
    pub(super) fn take_walks() -> usize {
        WALKS.with(|count| count.replace(0))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::Document;
    use crate::analysis::analyzer::analyzer::Analyzer;
    use crate::analysis::analyzer::keyword::KeywordAnalyzer;
    use crate::lexical::index::config::InvertedIndexConfig;
    use crate::lexical::store::LexicalStore;
    use crate::lexical::store::config::LexicalIndexConfig;
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
    use crate::util::levenshtein::damerau_levenshtein_distance;

    /// A store whose `field` holds each of `segments`' texts in a document
    /// of its own, one committed segment per slice, analyzed by `analyzer`
    /// (the standard analyzer when `None`).
    fn store(
        field: &str,
        segments: &[&[&str]],
        analyzer: Option<Arc<dyn Analyzer>>,
    ) -> LexicalStore {
        let mut config = InvertedIndexConfig::default();
        if let Some(analyzer) = analyzer {
            config.analyzer = analyzer;
        }
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::Inverted(config)).unwrap();
        add(&store, field, 1, segments);
        store
    }

    /// Adds `segments` to `store` as `store` does, numbering the documents
    /// from `first_id`.
    fn add(store: &LexicalStore, field: &str, first_id: u64, segments: &[&[&str]]) {
        let mut id = first_id;
        for segment in segments {
            for text in *segment {
                let doc = Document::builder().add_text(field, *text).build();
                store.upsert_document(id, doc).unwrap();
                id += 1;
            }
            store.commit().unwrap();
        }
    }

    fn suggest(
        store: &LexicalStore,
        checker: &DirectSpellChecker,
        field: &str,
        text: &str,
        num_sug: usize,
        mode: SuggestMode,
    ) -> Vec<SuggestWord> {
        store
            .suggest_similar(checker, field, text, num_sug, mode)
            .unwrap()
    }

    fn words(suggestions: &[SuggestWord]) -> Vec<&str> {
        suggestions.iter().map(|s| s.string.as_str()).collect()
    }

    /// The checker with Lucene's defaults, its order included: the tests
    /// ported from Lucene check Lucene's behavior, whose default order is
    /// `Score`, not the noisy-channel default of Issue #1944.
    fn lucene() -> DirectSpellChecker {
        DirectSpellChecker::default().with_comparator(SuggestWordComparator::Score)
    }

    /// The English words for 0 to 99, as Lucene's `English.intToEnglish`
    /// spells them, a space between the words.
    fn english(n: u64) -> String {
        const ONES: [&str; 20] = [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
        ];
        const TENS: [&str; 10] = [
            "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
        ];
        match n {
            0..=19 => ONES[n as usize].to_string(),
            _ if n.is_multiple_of(10) => TENS[(n / 10) as usize].to_string(),
            _ => format!("{} {}", TENS[(n / 10) as usize], ONES[(n % 10) as usize]),
        }
    }

    /// The documents of Lucene's tests: the numbers 0 to 19 in words.
    fn numbers() -> Vec<String> {
        (0..20).map(english).collect()
    }

    fn numbers_store() -> LexicalStore {
        let texts = numbers();
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        store("numbers", &[&texts], None)
    }

    /// Lucene's `testInternalLevenshteinDistance`: the score is the
    /// distance Lucene's `LuceneLevenshteinDistance` gives, 1 − edits ÷
    /// the shorter length in code points, with transpositions, whichever
    /// way round the two words are.
    #[test]
    fn internal_levenshtein_distance() {
        let store = store(
            "repentance",
            &[&[
                "metanoia",
                "metanoian",
                "metanoiai",
                "metanoias",
                "metanoi𐑍",
            ]],
            Some(Arc::new(KeywordAnalyzer::new())),
        );
        let misspelled = "metanoix";
        let similar = suggest(
            &store,
            &lucene(),
            "repentance",
            misspelled,
            4,
            SuggestMode::WhenNotInIndex,
        );
        // Lucene asserts the count; the words follow from its order: score,
        // then frequency (all 1), then UTF-16 order, where "a" comes before
        // the surrogate pair of U+1044D.
        assert_eq!(
            words(&similar),
            ["metanoia", "metanoi𐑍", "metanoiai", "metanoian"]
        );
        for word in &similar {
            let length = word.string.chars().count().min(misspelled.chars().count());
            for edits in [
                damerau_levenshtein_distance(&word.string, misspelled),
                damerau_levenshtein_distance(misspelled, &word.string),
            ] {
                assert_eq!(word.score, 1.0 - edits as f32 / length as f32, "{word:?}");
            }
        }
    }

    /// Lucene's `testSimpleExamples`, with the suggestions' scores checked
    /// as well, and the words added later read without rebuilding anything.
    #[test]
    fn simple_examples() {
        let store = numbers_store();
        let checker = lucene().with_min_query_length(0).unwrap();
        let first = |text: &str, num_sug: usize| {
            suggest(
                &store,
                &checker,
                "numbers",
                text,
                num_sug,
                SuggestMode::WhenNotInIndex,
            )
        };

        let similar = first("fvie", 2);
        assert_eq!(similar[0].string, "five");
        assert_eq!(similar[0].score, 0.75);
        // A word the index holds is not corrected in this mode, let alone
        // to itself.
        assert!(first("five", 2).is_empty());
        let similar = first("fiv", 2);
        assert_eq!(similar[0].string, "five");
        // The shorter of the two lengths divides the edits: 1 − 1 ÷ 3.
        assert_eq!(similar[0].score, 1.0 - 1.0 / 3.0);
        let similar = first("fives", 2);
        assert_eq!(similar[0].string, "five");
        assert_eq!(similar[0].score, 0.75);
        assert_eq!(first("fie", 2)[0].string, "five");

        // Add some more documents: no spell-check index to rebuild.
        let more: Vec<String> = (1000..1100)
            .map(|n| match n % 1000 {
                0 => "one thousand".to_string(),
                rest => format!("one thousand {}", english(rest)),
            })
            .collect();
        let more: Vec<&str> = more.iter().map(String::as_str).collect();
        add(&store, "numbers", 100, &[&more]);
        assert_eq!(first("tousand", 10)[0].string, "thousand");
    }

    /// The documents of Lucene's `testOptions`, which adds the same document
    /// again after each field: "foobar" is in 4 documents, "foobaz" in 2,
    /// "fobar" in 1.
    fn options_store() -> LexicalStore {
        store(
            "text",
            &[&[
                "foobar",
                "foobar foobar",
                "foobar foobar foobaz",
                "foobar foobar foobaz fobar",
            ]],
            None,
        )
    }

    /// Lucene's `testOptions`, with the words checked as well as the counts.
    #[test]
    fn options() {
        let store = options_store();
        let more = |checker: DirectSpellChecker, text: &str| {
            suggest(&store, &checker, "text", text, 1, SuggestMode::MorePopular)
        };
        let default = DirectSpellChecker::default;

        // "fobar" is in 1 of 4 documents, above a maximum of 0.
        assert!(more(default().with_max_query_frequency(0.0).unwrap(), "fobar").is_empty());
        // Shorter than the minimum length.
        assert!(more(default().with_min_query_length(5).unwrap(), "foba").is_empty());
        // Longer than the maximum length.
        assert!(more(default().with_max_query_length(5).unwrap(), "foobrr").is_empty());
        // "foobaz" is 2 edits away.
        assert!(more(default().with_max_edits(1).unwrap(), "foobazzz").is_empty());
        // Its score, 1 − 2 ÷ 6, is below the accuracy.
        assert!(more(default().with_accuracy(0.9), "foobazzz").is_empty());
        // With nothing fixed, the first letter can change.
        let similar = more(default().with_min_prefix(0), "roobaz");
        assert_eq!(words(&similar), ["foobaz"]);
        assert!(more(default().with_min_prefix(1), "roobaz").is_empty());

        let similar = suggest(
            &store,
            &default().with_max_edits(2).unwrap(),
            "text",
            "fobar",
            2,
            SuggestMode::Always,
        );
        // The word itself is never suggested, even in this mode.
        assert_eq!(words(&similar), ["foobar", "foobaz"]);
    }

    /// The second pass fixes `max(min_prefix, max_edits − 1)` code points,
    /// not `min_prefix`: "foobar", 2 edits from "roobaz" but with another
    /// first letter, is not a candidate even with no prefix fixed.
    #[test]
    fn the_second_pass_fixes_the_larger_of_min_prefix_and_its_edits_less_one() {
        let store = options_store();
        let similar = suggest(
            &store,
            &lucene().with_min_prefix(0),
            "text",
            "roobaz",
            2,
            SuggestMode::Always,
        );
        assert_eq!(words(&similar), ["foobaz"]);
    }

    /// Lucene's `testBogusField`.
    #[test]
    fn bogus_field() {
        let store = numbers_store();
        let similar = suggest(
            &store,
            &lucene(),
            "bogusFieldBogusField",
            "fvie",
            2,
            SuggestMode::WhenNotInIndex,
        );
        assert!(similar.is_empty());
    }

    /// Lucene's `testTransposition`: a swap of two adjacent letters is 1
    /// edit, so "five" scores 1 − 1 ÷ 4 (counted as 2 edits, it would score
    /// 0.5 and still be suggested).
    #[test]
    fn transposition() {
        let store = numbers_store();
        let similar = suggest(
            &store,
            &lucene(),
            "numbers",
            "fvie",
            1,
            SuggestMode::WhenNotInIndex,
        );
        assert_eq!(words(&similar), ["five"]);
        assert_eq!(similar[0].score, 0.75);
    }

    /// Lucene's `testTransposition2`: two swaps are 2 edits.
    #[test]
    fn transposition2() {
        let store = numbers_store();
        let similar = suggest(
            &store,
            &lucene(),
            "numbers",
            "seevntene",
            2,
            SuggestMode::WhenNotInIndex,
        );
        assert_eq!(words(&similar), ["seventeen"]);
    }

    /// A word's document frequency is summed across the segments, and
    /// counts a deleted document until a merge removes it, as Lucene's
    /// `docFreq` does.
    #[test]
    fn frequencies_are_summed_across_segments_and_count_deleted_documents() {
        let store = store("body", &[&["apple"], &["apple pie"], &["apple tart"]], None);
        let checker = lucene();
        let similar = suggest(
            &store,
            &checker,
            "body",
            "appel",
            1,
            SuggestMode::WhenNotInIndex,
        );
        assert_eq!(words(&similar), ["apple"]);
        assert_eq!(similar[0].freq, 3);

        store.delete_document_by_internal_id(1).unwrap();
        store.commit().unwrap();
        assert_eq!(store.stats().unwrap().deleted_count, 1);
        let similar = suggest(
            &store,
            &checker,
            "body",
            "appel",
            1,
            SuggestMode::WhenNotInIndex,
        );
        assert_eq!(similar[0].freq, 3);
    }

    /// The second pass, at 2 edits, runs only when the first one, at 1,
    /// kept fewer than `num_sug × max_inspections` candidates. Ordered by
    /// frequency, the frequent word 2 edits away wins when it runs.
    #[test]
    fn the_second_pass_runs_only_when_the_first_keeps_too_few() {
        let near = ["abce", "abcf", "abcg", "abch", "abci"];
        let far = "abxy abxy abxy";
        let checker = lucene().with_comparator(SuggestWordComparator::Frequency);

        let four = store("body", &[&near[..4], &[far, far, far]], None);
        let similar = suggest(
            &four,
            &checker,
            "body",
            "abcd",
            1,
            SuggestMode::WhenNotInIndex,
        );
        assert_eq!(words(&similar), ["abxy"]);
        assert_eq!(similar[0].freq, 3);

        let five = store("body", &[&near, &[far, far, far]], None);
        let similar = suggest(
            &five,
            &checker,
            "body",
            "abcd",
            1,
            SuggestMode::WhenNotInIndex,
        );
        assert_eq!(words(&similar), ["abce"]);
    }

    /// The three modes, for a word the index holds in 1 document, next to
    /// a word 1 edit away that 2 documents hold and one that 1 holds.
    #[test]
    fn suggest_modes() {
        let store = store("body", &[&["fobar", "foobar", "foobar", "fubar"]], None);
        let checker = lucene().with_max_query_frequency(1.0).unwrap();
        let modes = |mode| words(&suggest(&store, &checker, "body", "fobar", 5, mode)).join(" ");
        assert_eq!(modes(SuggestMode::WhenNotInIndex), "");
        assert_eq!(modes(SuggestMode::MorePopular), "foobar");
        assert_eq!(modes(SuggestMode::Always), "foobar fubar");
    }

    /// The order breaks ties in score by frequency, and in both by the
    /// words' UTF-16 code units: a supplementary character comes before
    /// U+E000 there, though after it in code-point and byte order.
    #[test]
    fn ties_are_broken_by_frequency_then_utf16_order() {
        let keyword: Option<Arc<dyn Analyzer>> = Some(Arc::new(KeywordAnalyzer::new()));
        let store = store(
            "body",
            &[&["abc\u{E000}", "abc\u{10000}", "abce", "abce"]],
            keyword,
        );
        let checker = lucene().with_max_query_frequency(1.0).unwrap();
        let similar = suggest(
            &store,
            &checker,
            "body",
            "abcd",
            3,
            SuggestMode::WhenNotInIndex,
        );
        assert_eq!(words(&similar), ["abce", "abc\u{10000}", "abc\u{E000}"]);
        assert!(similar.iter().all(|s| s.score == 0.75));
    }

    /// Once the candidates kept are `num_sug × max_inspections`, of terms
    /// with equal scores the first in term order stays, even when a later
    /// one is more frequent. (Lucene passes over such a later term before
    /// adding it; that only saves work, since the queue would drop it
    /// again, so removing that check leaves this test passing.)
    #[test]
    fn a_full_queue_keeps_the_first_of_equal_terms() {
        let store = store("body", &[&["abce", "abcf", "abcf"]], None);
        let checker = lucene()
            .with_max_inspections(1)
            .with_max_query_frequency(1.0)
            .unwrap();
        let similar = suggest(
            &store,
            &checker,
            "body",
            "abcd",
            1,
            SuggestMode::WhenNotInIndex,
        );
        assert_eq!(words(&similar), ["abce"]);
    }

    /// When a closer term comes after two equal ones, the queue drops, of
    /// the two, the one later in term order.
    #[test]
    fn a_full_queue_drops_the_later_of_equal_terms() {
        let store = store("body", &[&["abcaafgh", "abcbbfgh", "abcdefgz"]], None);
        let checker = lucene()
            .with_max_inspections(1)
            .with_max_query_frequency(1.0)
            .unwrap();
        let similar = suggest(
            &store,
            &checker,
            "body",
            "abcdefgh",
            2,
            SuggestMode::WhenNotInIndex,
        );
        assert_eq!(words(&similar), ["abcdefgz", "abcaafgh"]);
    }

    /// The threshold frequency: from 1 up, a number of documents a
    /// suggestion must be in more than; below 1, a fraction of the
    /// documents, rounded down, that it must be in at least.
    #[test]
    fn threshold_frequency_is_absolute_from_one_and_relative_below() {
        // 4 documents: "abce" in 1, "abcf" in 2, "abcg" in 3.
        let store = store(
            "body",
            &[&["abce abcf abcg", "abcf abcg", "abcg", "zzzz"]],
            None,
        );
        let suggest_with = |threshold: f32| {
            let checker = lucene()
                .with_threshold_frequency(threshold)
                .unwrap()
                .with_max_query_frequency(1.0)
                .unwrap();
            words(&suggest(
                &store,
                &checker,
                "body",
                "abcd",
                5,
                SuggestMode::WhenNotInIndex,
            ))
            .join(" ")
        };
        assert_eq!(suggest_with(0.0), "abcg abcf abce");
        // More than 1 document.
        assert_eq!(suggest_with(1.0), "abcg abcf");
        assert_eq!(suggest_with(2.0), "abcg");
        // (int)(0.5 × 4) − 1 = 1: more than 1 document.
        assert_eq!(suggest_with(0.5), "abcg abcf");
        // (int)(0.75 × 4) − 1 = 2.
        assert_eq!(suggest_with(0.75), "abcg");
        // (int)(0.3 × 4) − 1 = 0: the fraction is rounded down.
        assert_eq!(suggest_with(0.3), "abcg abcf abce");
    }

    /// The maximum query frequency: a number of documents from 1 up, else
    /// a fraction of the documents rounded up.
    #[test]
    fn max_query_frequency_is_absolute_from_one_and_relative_below() {
        // 4 documents; "abcd" is in 2 of them.
        let store = store("body", &[&["abcd abce", "abcd", "zzzz", "yyyy"]], None);
        let suggest_with = |max: f32| {
            let checker = lucene().with_max_query_frequency(max).unwrap();
            words(&suggest(
                &store,
                &checker,
                "body",
                "abcd",
                1,
                SuggestMode::Always,
            ))
            .join(" ")
        };
        assert_eq!(suggest_with(2.0), "abce");
        assert_eq!(suggest_with(1.0), "");
        // ceil(0.5 × 4) = 2.
        assert_eq!(suggest_with(0.5), "abce");
        // ceil(0.3 × 4) = 2.
        assert_eq!(suggest_with(0.3), "abce");
        // ceil(0.25 × 4) = 1.
        assert_eq!(suggest_with(0.25), "");
    }

    /// The fraction of `max_query_frequency` is multiplied in `f32`, as
    /// Lucene does: 0.07 × 100 is 7 in `f32` (7.000000029… in `f64`, which
    /// rounds up to 8), so a word in 8 of 100 documents gets nothing.
    #[test]
    fn max_query_frequency_is_multiplied_in_f32() {
        let mut texts = vec!["abcd"; 8];
        texts.push("abce");
        texts.extend(std::iter::repeat_n("zzzz", 91));
        let store = store("body", &[&texts], None);
        let suggest_with = |max: f32| {
            let checker = lucene().with_max_query_frequency(max).unwrap();
            words(&suggest(
                &store,
                &checker,
                "body",
                "abcd",
                1,
                SuggestMode::Always,
            ))
            .join(" ")
        };
        assert_eq!(suggest_with(0.07), "");
        assert_eq!(suggest_with(0.08), "abce");
    }

    /// The word's length is taken before it is lowercased, and its score
    /// after: "İxyz" is 4 code points, and "i̇xyz", lowercased, 5.
    #[test]
    fn the_length_limits_apply_before_lowercasing() {
        let keyword: Option<Arc<dyn Analyzer>> = Some(Arc::new(KeywordAnalyzer::new()));
        let store = store("body", &[&["i\u{307}xya"]], keyword);
        let checker = lucene().with_max_query_length(4).unwrap();
        let similar = suggest(
            &store,
            &checker,
            "body",
            "\u{130}xyz",
            1,
            SuggestMode::WhenNotInIndex,
        );
        assert_eq!(words(&similar), ["i\u{307}xya"]);
        assert_eq!(similar[0].score, 0.8);
    }

    /// The word is lowercased unless asked not to be.
    #[test]
    fn the_word_is_lowercased_unless_asked_not_to_be() {
        let store = numbers_store();
        let checker = lucene();
        let similar = suggest(
            &store,
            &checker,
            "numbers",
            "FVIE",
            1,
            SuggestMode::WhenNotInIndex,
        );
        assert_eq!(words(&similar), ["five"]);
        let similar = suggest(
            &store,
            &checker.with_lower_case_terms(false),
            "numbers",
            "FVIE",
            1,
            SuggestMode::WhenNotInIndex,
        );
        assert!(similar.is_empty());
    }

    #[test]
    fn max_edits_must_be_one_or_two() {
        for max_edits in [0, 3] {
            let error = lucene().with_max_edits(max_edits).unwrap_err();
            assert!(error.to_string().contains("max_edits"), "{error}");
        }
        assert_eq!(lucene().with_max_edits(1).unwrap().max_edits(), 1);
    }

    /// Lucene's setters refuse a fractional number of documents and a
    /// minimum length above the maximum.
    #[test]
    fn settings_are_checked_as_lucene_does() {
        let default = DirectSpellChecker::default;
        for (error, name) in [
            (
                default().with_threshold_frequency(1.5).unwrap_err(),
                "threshold_frequency",
            ),
            (
                default().with_max_query_frequency(2.5).unwrap_err(),
                "max_query_frequency",
            ),
            (
                default()
                    .with_max_query_length(5)
                    .unwrap()
                    .with_min_query_length(6)
                    .unwrap_err(),
                "min_query_length",
            ),
            (
                default().with_max_query_length(3).unwrap_err(),
                "max_query_length",
            ),
        ] {
            assert!(error.to_string().contains(name), "{error}");
        }
        // Whole numbers of documents and fractions are taken.
        assert_eq!(
            default()
                .with_threshold_frequency(2.0)
                .unwrap()
                .threshold_frequency(),
            2.0
        );
        assert_eq!(
            default()
                .with_max_query_frequency(0.5)
                .unwrap()
                .max_query_frequency(),
            0.5
        );
    }

    /// No suggestions are asked for, or none are kept per suggestion; Lucene
    /// fails with an exception in both cases.
    #[test]
    fn no_suggestions_are_asked_for() {
        let store = numbers_store();
        let similar = suggest(
            &store,
            &lucene(),
            "numbers",
            "fvie",
            0,
            SuggestMode::WhenNotInIndex,
        );
        assert!(similar.is_empty());
        let similar = suggest(
            &store,
            &lucene().with_max_inspections(0),
            "numbers",
            "fvie",
            1,
            SuggestMode::WhenNotInIndex,
        );
        assert!(similar.is_empty());
    }

    /// An empty word gets nothing, even with no minimum length and every
    /// score accepted: Lucene enumerates only the empty term for it.
    #[test]
    fn an_empty_word_gets_nothing() {
        let store = store("body", &[&["x", "xy"]], None);
        let checker = lucene()
            .with_min_query_length(0)
            .unwrap()
            .with_min_prefix(0)
            .with_accuracy(f32::NEG_INFINITY);
        let similar = suggest(&store, &checker, "body", "", 5, SuggestMode::WhenNotInIndex);
        assert!(similar.is_empty());
    }

    /// A prefix longer than the word fixes the whole word, as Lucene clamps
    /// it, and an index without the field's terms gives nothing.
    #[test]
    fn a_prefix_longer_than_the_word_fixes_the_whole_word() {
        let store = numbers_store();
        let checker = lucene()
            .with_min_query_length(0)
            .unwrap()
            .with_min_prefix(10);
        let similar = suggest(
            &store,
            &checker,
            "numbers",
            "fiv",
            2,
            SuggestMode::WhenNotInIndex,
        );
        assert_eq!(words(&similar), ["five"]);
        let similar = suggest(
            &store,
            &checker,
            "numbers",
            "fvie",
            2,
            SuggestMode::WhenNotInIndex,
        );
        assert!(similar.is_empty());

        let empty = store_with_no_documents();
        let similar = suggest(
            &empty,
            &lucene(),
            "numbers",
            "fvie",
            2,
            SuggestMode::WhenNotInIndex,
        );
        assert!(similar.is_empty());
    }

    fn store_with_no_documents() -> LexicalStore {
        store("numbers", &[], None)
    }

    /// The suggestions come from the snapshot searches see: a committed
    /// word is suggested, an uncommitted one is not.
    #[test]
    fn the_store_suggests_from_the_snapshot_searches_see() {
        let store = numbers_store();
        let checker = lucene();
        let pending = Document::builder().add_text("numbers", "hundred").build();
        store.upsert_document(100, pending).unwrap();
        let similar = suggest(
            &store,
            &checker,
            "numbers",
            "hunderd",
            1,
            SuggestMode::WhenNotInIndex,
        );
        assert!(similar.is_empty());
        store.commit().unwrap();
        let similar = suggest(
            &store,
            &checker,
            "numbers",
            "hunderd",
            1,
            SuggestMode::WhenNotInIndex,
        );
        assert_eq!(words(&similar), ["hundred"]);
    }

    /// The enumerations of the field's terms `suggest` makes, and its
    /// suggestions.
    fn walks(
        store: &LexicalStore,
        checker: &DirectSpellChecker,
        field: &str,
        text: &str,
        num_sug: usize,
        mode: SuggestMode,
    ) -> (usize, Vec<SuggestWord>) {
        test_hooks::take_walks();
        let similar = suggest(store, checker, field, text, num_sug, mode);
        (test_hooks::take_walks(), similar)
    }

    /// Issue #1943: a word the index lacks is enumerated once, within
    /// `max_edits`, when both passes fix the same prefix. A word it holds
    /// keeps Lucene's two passes, the second only when the first keeps too
    /// few, and so does any word under `min_prefix` 0 with `max_edits` 2.
    #[test]
    fn a_word_the_index_lacks_is_enumerated_once() {
        // Absent, and the first pass keeps 1 of 5: one walk, not two.
        let numbers = numbers_store();
        let (walked, similar) = walks(
            &numbers,
            &lucene(),
            "numbers",
            "fvie",
            1,
            SuggestMode::WhenNotInIndex,
        );
        assert_eq!(words(&similar), ["five"]);
        assert_eq!(walked, 1);

        // Absent, and the frequent term 2 edits away wins: the one walk is
        // within `max_edits`.
        let near = ["abce", "abcf", "abcg", "abch"];
        let far = "abxy abxy abxy";
        let four = store("body", &[&near[..], &[far, far, far]], None);
        let checker = lucene().with_comparator(SuggestWordComparator::Frequency);
        let (walked, similar) = walks(
            &four,
            &checker,
            "body",
            "abcd",
            1,
            SuggestMode::WhenNotInIndex,
        );
        assert_eq!(words(&similar), ["abxy"]);
        assert_eq!(walked, 1);

        // Held, and the first pass keeps 2 of 25: both passes.
        let modes = store("body", &[&["fobar", "foobar", "foobar", "fubar"]], None);
        let checker = lucene().with_max_query_frequency(1.0).unwrap();
        let (walked, similar) = walks(&modes, &checker, "body", "fobar", 5, SuggestMode::Always);
        assert_eq!(words(&similar), ["foobar", "fubar"]);
        assert_eq!(walked, 2);

        // Held, and the first pass keeps 1 of 1: the first pass alone.
        let held = store("body", &[&["abcd", "abce"]], None);
        let checker = lucene().with_max_inspections(1);
        let (walked, similar) = walks(&held, &checker, "body", "abcd", 1, SuggestMode::Always);
        assert_eq!(words(&similar), ["abce"]);
        assert_eq!(walked, 1);

        // Absent, but the first pass fixes no prefix and the second fixes
        // 1 code point: both passes.
        let options = options_store();
        let checker = lucene().with_min_prefix(0);
        let (walked, similar) = walks(&options, &checker, "text", "roobaz", 2, SuggestMode::Always);
        assert_eq!(words(&similar), ["foobaz"]);
        assert_eq!(walked, 2);
    }

    /// Issue #1943: a word of 2^24 bytes or more keeps the two passes even
    /// if the index lacks it, since for a word of 2^24 code points or more
    /// the `f32` scores of terms 1 and 2 edits away can tie. A word the
    /// index holds, and passes that fix different prefixes, keep them too;
    /// with 1 edit at most, there is one pass either way.
    #[test]
    fn only_a_short_word_the_index_lacks_is_walked_once() {
        let checker = lucene();
        assert!(checker.walks_once(0, &"a".repeat(ONE_WALK_MAX_BYTES - 1)));
        assert!(!checker.walks_once(0, &"a".repeat(ONE_WALK_MAX_BYTES)));
        assert!(!checker.walks_once(1, "abcd"));
        assert!(!checker.clone().with_min_prefix(0).walks_once(0, "abcd"));
        let one_edit = checker.with_max_edits(1).unwrap().with_min_prefix(0);
        assert!(one_edit.walks_once(0, "abcd"));
    }

    /// Issue #1943: for a word of 2 code points, its first code point alone,
    /// 1 edit away, ties at score 0 with a term 2 edits away. The queue
    /// keeps the first in term order, so the one walk keeps what the first
    /// pass keeps.
    #[test]
    fn the_first_code_point_alone_wins_the_tie_at_score_zero() {
        let keyword: Option<Arc<dyn Analyzer>> = Some(Arc::new(KeywordAnalyzer::new()));
        let store = store("body", &[&["a", "abxy", "ac"]], keyword);
        let checker = lucene().with_accuracy(0.0);
        let terms = |candidates: &[Candidate]| -> Vec<String> {
            triples(candidates).into_iter().map(|t| t.0).collect()
        };
        let ran = store
            .with_index_reader(|reader| {
                test_hooks::take_walks();
                let two = checker.candidates(reader, "body", "ab", 2, 0, false)?;
                // The first pass kept 2 of 2: it ran alone.
                assert_eq!(test_hooks::take_walks(), 1);
                let one = checker.candidates(reader, "body", "ab", 2, 0, true)?;
                assert_eq!(terms(&two), ["a", "ac"]);
                assert_eq!(triples(&one), triples(&two));
                Ok(())
            })
            .unwrap();
        assert!(ran.is_some());
    }

    /// A candidate as a comparable tuple: `Candidate`'s equality compares
    /// the term alone.
    fn triples(candidates: &[Candidate]) -> Vec<(String, u32, u64)> {
        let mut triples: Vec<_> = candidates
            .iter()
            .map(|c| (c.term.clone(), c.boost.to_bits(), c.doc_freq))
            .collect();
        triples.sort();
        triples
    }

    /// Issue #1943: when both passes fix the same prefix, the pass at
    /// `max_edits` alone keeps the candidates of the two passes, with the
    /// same scores and frequencies, for words the index holds and lacks, on
    /// random indexes of 1 to 4 segments and random settings. The cases
    /// counted are those where the one walk must decide as the two passes
    /// do: it drops the candidates 2 edits away when the first pass alone
    /// ran, it keeps one when the second pass added it, and, for a word of 2
    /// code points with an accuracy of 0 or less, it keeps the word's first
    /// code point alone over a term of equal score 2 edits away.
    #[test]
    fn the_pass_at_max_edits_alone_keeps_the_candidates_of_both_passes() {
        use rand::rngs::StdRng;
        use rand::{RngExt, SeedableRng};

        const LETTERS: [char; 5] = ['a', 'b', 'c', 'é', '𐑍'];
        const ACCURACIES: [f32; 4] = [f32::NEG_INFINITY, 0.0, 0.3, 0.5];
        let mut rng = StdRng::seed_from_u64(1943);
        let word = |rng: &mut StdRng| -> String {
            (0..rng.random_range(1..=5))
                .map(|_| LETTERS[rng.random_range(0..LETTERS.len())])
                .collect()
        };
        let keyword: Option<Arc<dyn Analyzer>> = Some(Arc::new(KeywordAnalyzer::new()));
        let (mut cases, mut first_cut, mut second_added, mut ties) = (0, 0, 0, 0);
        for index in 0..40 {
            // Each document holds one term; a term repeated across documents
            // gets a higher frequency.
            let segments: Vec<Vec<String>> = (0..rng.random_range(1..=4))
                .map(|_| {
                    (0..rng.random_range(1..=30))
                        .map(|_| word(&mut rng))
                        .collect()
                })
                .collect();
            let slices: Vec<Vec<&str>> = segments
                .iter()
                .map(|segment| segment.iter().map(String::as_str).collect())
                .collect();
            let refs: Vec<&[&str]> = slices.iter().map(Vec::as_slice).collect();
            let store = store("body", &refs, keyword.clone());
            let held: Vec<&String> = segments.iter().flatten().collect();
            for _ in 0..40 {
                let text = match rng.random_range(0..3) {
                    0 => held[rng.random_range(0..held.len())].clone(),
                    1 => word(&mut rng),
                    _ => {
                        // A held word with one code point replaced.
                        let mut chars: Vec<char> =
                            held[rng.random_range(0..held.len())].chars().collect();
                        let at = rng.random_range(0..chars.len());
                        chars[at] = LETTERS[rng.random_range(0..LETTERS.len())];
                        chars.into_iter().collect()
                    }
                };
                let checker = lucene()
                    .with_min_prefix(rng.random_range(1..=3))
                    .with_accuracy(ACCURACIES[rng.random_range(0..ACCURACIES.len())]);
                assert!(checker.passes_fix_the_same_prefix());
                let inspections = rng.random_range(0..=6);
                let floor = rng.random_range(-1..=3);
                store
                    .with_index_reader(|reader| {
                        // Every candidate within 1 edit, and within 2.
                        let near = checker.inspect(reader, "body", &text, usize::MAX, floor, 1)?;
                        let all = checker.inspect(reader, "body", &text, usize::MAX, floor, 2)?;
                        test_hooks::take_walks();
                        let two =
                            checker.candidates(reader, "body", &text, inspections, floor, false)?;
                        let walked = test_hooks::take_walks();
                        let one =
                            checker.candidates(reader, "body", &text, inspections, floor, true)?;
                        assert_eq!(test_hooks::take_walks(), 1);
                        assert_eq!(
                            triples(&one),
                            triples(&two),
                            "index {index}, {text:?}, min_prefix {}, accuracy {}, \
                             inspections {inspections}, floor {floor}",
                            checker.min_prefix(),
                            checker.accuracy()
                        );
                        cases += 1;
                        let is_near = |term: &str| near.iter().any(|c| c.term == term);
                        let is_kept = |term: &str| two.iter().any(|c| c.term == term);
                        match walked {
                            1 if inspections > 0 && all.len() > near.len() => first_cut += 1,
                            1 => {}
                            2 if two.iter().any(|c| !is_near(&c.term)) => second_added += 1,
                            2 => {}
                            n => panic!("{n} walks"),
                        }
                        let first_alone: String = text.chars().take(1).collect();
                        if text.chars().count() == 2
                            && is_kept(&first_alone)
                            && all.iter().any(|c| c.boost == 0.0 && !is_kept(&c.term))
                        {
                            ties += 1;
                        }
                        Ok(())
                    })
                    .unwrap();
            }
        }
        assert_eq!(cases, 40 * 40);
        // About half of what the seed gives (31, 153 and 4).
        assert!(first_cut >= 15, "{first_cut}");
        assert!(second_added >= 75, "{second_added}");
        assert!(ties >= 2, "{ties}");
    }

    /// Issue #1945: each mode and comparator is read back from its name, in
    /// any ASCII case and with surrounding whitespace, and an unknown name is
    /// refused with the names listed.
    #[test]
    fn modes_and_comparators_are_read_from_their_names() {
        use std::str::FromStr;

        for mode in SuggestMode::ALL {
            assert_eq!(SuggestMode::from_str(mode.as_str()).unwrap(), mode);
            let upper = mode.as_str().to_ascii_uppercase();
            assert_eq!(SuggestMode::from_str(&upper).unwrap(), mode);
            let padded = format!(" {} ", mode.as_str());
            assert_eq!(SuggestMode::from_str(&padded).unwrap(), mode);
        }
        assert_eq!(
            ["when_not_in_index", "more_popular", "always"],
            SuggestMode::ALL.map(SuggestMode::as_str)
        );
        for comparator in SuggestWordComparator::ALL {
            let parsed = SuggestWordComparator::from_str(comparator.as_str()).unwrap();
            assert_eq!(parsed, comparator);
        }
        assert_eq!(
            ["noisy_channel", "score", "frequency"],
            SuggestWordComparator::ALL.map(SuggestWordComparator::as_str)
        );

        let error = SuggestMode::from_str("missing").unwrap_err();
        assert!(matches!(error, LaurusError::InvalidArgument(_)), "{error}");
        assert!(
            error
                .to_string()
                .contains("when_not_in_index, more_popular, always"),
            "{error}"
        );
        let error = SuggestWordComparator::from_str("sort").unwrap_err();
        assert!(
            error
                .to_string()
                .contains("noisy_channel, score, frequency"),
            "{error}"
        );
    }

    // ---- The noisy-channel order (Issue #1944) ----

    /// The default order is the noisy channel, where Lucene's is `Score`.
    #[test]
    fn the_default_order_is_the_noisy_channel() {
        assert_eq!(
            DirectSpellChecker::default().comparator(),
            SuggestWordComparator::NoisyChannel
        );
        assert_eq!(
            SuggestWordComparator::default(),
            SuggestWordComparator::NoisyChannel
        );
    }

    /// A store whose `body` holds `abcd` once and `abyz` `frequent` times.
    /// For `abcx`, `abcd` is 1 edit away (score 0.75) and `abyz` 2 (0.5).
    fn one_or_two_edits(frequent: usize) -> LexicalStore {
        let mut texts = vec!["abcd"];
        texts.extend(std::iter::repeat_n("abyz", frequent));
        store("body", &[&texts], None)
    }

    /// The word 2 edits away comes first only when it is held by more than
    /// 1 ÷ 0.003 times as many documents, plus one each, as the word 1 edit
    /// away: `ln(666 + 1) + 2 ln 0.003 > ln(1 + 1) + ln 0.003`, and not at
    /// 665. `Score` puts the closer word first either way.
    #[test]
    fn the_noisy_channel_weighs_an_edit_against_frequency() {
        let noisy = DirectSpellChecker::default();
        let mut misordered = Vec::new();
        for (frequent, expected) in [(665, ["abcd", "abyz"]), (666, ["abyz", "abcd"])] {
            let store = one_or_two_edits(frequent);
            let got = suggest(
                &store,
                &noisy,
                "body",
                "abcx",
                5,
                SuggestMode::WhenNotInIndex,
            );
            if words(&got) != expected {
                misordered.push(format!("{frequent}: {:?}", words(&got)));
            }
            let lucene_order = suggest(
                &store,
                &lucene(),
                "body",
                "abcx",
                5,
                SuggestMode::WhenNotInIndex,
            );
            if words(&lucene_order) != ["abcd", "abyz"] {
                misordered.push(format!("{frequent} by Score: {:?}", words(&lucene_order)));
            }
        }
        assert!(misordered.is_empty(), "{misordered:?}");
    }

    /// The candidates are ordered before they are cut to `num_sug`. For
    /// "abcde", "abcd" (1 deletion, score 0.75) is held by 10 documents,
    /// "abcdf" (1 substitution, 0.8) and "abcxy" (2 substitutions, 0.6) by
    /// one each. The noisy channel puts "abcd" first (ln 11 + ln 0.003 against
    /// ln 2 + ln 0.003 and ln 2 + 2 ln 0.003). Cut first, the one suggestion
    /// would be another: "abcdf", first by `Score`, or the lowest-scored
    /// candidate, "abcxy", which the queue holds at its top.
    #[test]
    fn the_noisy_channel_orders_before_the_cut() {
        let mut texts = vec!["abcdf", "abcxy"];
        texts.extend(std::iter::repeat_n("abcd", 10));
        let store = store("body", &[&texts], None);
        let mut got = Vec::new();
        for num_sug in [1, 5] {
            let suggestions = suggest(
                &store,
                &DirectSpellChecker::default(),
                "body",
                "abcde",
                num_sug,
                SuggestMode::WhenNotInIndex,
            );
            got.push(words(&suggestions).join(" "));
        }
        assert_eq!(got, ["abcd", "abcd abcdf abcxy"]);
    }

    /// Words with the same frequency and edits are ordered as `Score` orders
    /// them: by score, which a shorter word lowers for the same edits, then
    /// in UTF-16 order.
    #[test]
    fn noisy_channel_ties_are_ordered_as_score_orders_them() {
        // For "abcde": "abcdf" substitutes one code point (score 1 - 1/5),
        // "abcd" deletes one (1 - 1/4), "abcdg" substitutes one (1 - 1/5).
        let store = store("body", &[&["abcd", "abcdf", "abcdg"]], None);
        let got = suggest(
            &store,
            &DirectSpellChecker::default(),
            "body",
            "abcde",
            5,
            SuggestMode::WhenNotInIndex,
        );
        assert_eq!(words(&got), ["abcdf", "abcdg", "abcd"]);
    }

    /// Issue #1994: the default distance is the internal one, and
    /// `DamerauLevenshtein`, whose values are the same, gives the same
    /// suggestions with the same scores, on random indexes, words and
    /// settings: the same candidates, kept and ordered alike, whether the
    /// terms are walked once or twice.
    #[test]
    fn damerau_levenshtein_suggests_as_the_internal_distance_does() {
        use rand::rngs::StdRng;
        use rand::{RngExt, SeedableRng};

        assert_eq!(
            DirectSpellChecker::default().string_distance(),
            StringDistance::Internal
        );
        const LETTERS: [char; 5] = ['a', 'b', 'c', 'é', '𐑍'];
        let mut rng = StdRng::seed_from_u64(1994);
        let word = |rng: &mut StdRng| -> String {
            (0..rng.random_range(1..=6))
                .map(|_| LETTERS[rng.random_range(0..LETTERS.len())])
                .collect()
        };
        let keyword: Option<Arc<dyn Analyzer>> = Some(Arc::new(KeywordAnalyzer::new()));
        let mut compared = 0;
        for _ in 0..30 {
            let texts: Vec<String> = (0..rng.random_range(1..=40))
                .map(|_| word(&mut rng))
                .collect();
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            let store = store("body", &[&refs], keyword.clone());
            for _ in 0..30 {
                let text = word(&mut rng);
                let checker = lucene()
                    .with_min_query_length(1)
                    .unwrap()
                    .with_min_prefix(rng.random_range(0..=2))
                    .with_max_inspections(rng.random_range(1..=6))
                    .with_accuracy(0.0);
                let mode = SuggestMode::ALL[rng.random_range(0..SuggestMode::ALL.len())];
                let num_sug = rng.random_range(1..=5);
                let internal = suggest(&store, &checker, "body", &text, num_sug, mode);
                let damerau = suggest(
                    &store,
                    &checker
                        .clone()
                        .with_string_distance(StringDistance::DamerauLevenshtein),
                    "body",
                    &text,
                    num_sug,
                    mode,
                );
                assert_eq!(damerau, internal, "{text:?} over {texts:?}");
                // The distance's own values are the internal scores.
                for suggestion in &internal {
                    assert_eq!(
                        StringDistance::DamerauLevenshtein.score(&text, &suggestion.string),
                        suggestion.score,
                        "{text:?} {suggestion:?}"
                    );
                }
                compared += usize::from(!internal.is_empty());
            }
        }
        // Enough of the cases suggested something to compare.
        assert!(compared > 100, "{compared}");
    }

    /// Issue #1994: each distance gives the candidates their scores, which
    /// `Score` orders by and `accuracy` is compared with. For "martha", a
    /// swap ("marhta") is one edit to the internal distance and two to
    /// Levenshtein.
    #[test]
    fn a_distance_scores_the_candidates() {
        let store = store("body", &[&["marhta", "marta", "mantha", "martin"]], None);
        for distance in StringDistance::ALL {
            let checker = lucene().with_string_distance(distance).with_accuracy(0.0);
            let got = suggest(&store, &checker, "body", "martha", 5, SuggestMode::Always);
            assert_eq!(got.len(), 4, "{distance}: {got:?}");
            for suggestion in &got {
                assert_eq!(
                    suggestion.score,
                    distance.score("martha", &suggestion.string),
                    "{distance}: {got:?}"
                );
            }
            assert!(
                got.windows(2).all(|pair| pair[0].score >= pair[1].score),
                "{distance}: {got:?}"
            );
        }

        // 1 − 1/6 internally, 1 − 2/6 by Levenshtein: an accuracy of 0.7
        // keeps the swap only for the internal distance.
        let swap = |distance: StringDistance| -> bool {
            let checker = lucene().with_string_distance(distance).with_accuracy(0.7);
            suggest(&store, &checker, "body", "martha", 5, SuggestMode::Always)
                .iter()
                .any(|suggestion| suggestion.string == "marhta")
        };
        assert!(swap(StringDistance::Internal));
        assert!(!swap(StringDistance::Levenshtein));
    }

    /// Issue #1994: the kept candidates are compared with a new one by the
    /// distance's score. For "abcdefgh", "abcdefgg" (one substitution) comes
    /// first in term order and "abcdefhg" (one swap) second; by Jaro-Winkler
    /// the swap scores higher (0.983 against 0.975), though its internal
    /// score, 0.875, is lower than the first's Jaro-Winkler score, by which
    /// Lucene would skip it with one candidate kept. Levenshtein, which
    /// divides by the longer length, does the same for "abcd": "abcc"
    /// first (0.75), then "abcde" (0.8, internally 0.75).
    #[test]
    fn the_kept_candidates_are_compared_by_the_distance() {
        let store = store("body", &[&["abcdefgg", "abcdefhg"]], None);
        let checker = lucene()
            .with_string_distance(StringDistance::JaroWinkler)
            .with_max_inspections(1);
        let got = suggest(
            &store,
            &checker,
            "body",
            "abcdefgh",
            1,
            SuggestMode::WhenNotInIndex,
        );
        assert_eq!(words(&got), ["abcdefhg"]);

        let near = self::store("body", &[&["abcc", "abcde"]], None);
        let checker = lucene()
            .with_string_distance(StringDistance::Levenshtein)
            .with_max_inspections(1);
        let got = suggest(
            &near,
            &checker,
            "body",
            "abcd",
            1,
            SuggestMode::WhenNotInIndex,
        );
        assert_eq!(words(&got), ["abcde"]);
    }

    /// Issue #1994: a distance whose scores do not follow the edits runs
    /// Lucene's two passes for a word the index lacks, where the internal
    /// distance and Damerau-Levenshtein walk the terms once.
    #[test]
    fn another_distance_walks_the_terms_twice() {
        let numbers = numbers_store();
        for (distance, expected) in [
            (StringDistance::Internal, 1),
            (StringDistance::DamerauLevenshtein, 1),
            (StringDistance::Levenshtein, 2),
            (StringDistance::JaroWinkler, 2),
            (StringDistance::NGram, 2),
        ] {
            let checker = lucene().with_string_distance(distance);
            let (walked, similar) = walks(
                &numbers,
                &checker,
                "numbers",
                "fvie",
                1,
                SuggestMode::WhenNotInIndex,
            );
            assert_eq!(walked, expected, "{distance}: {similar:?}");
        }
    }
}
