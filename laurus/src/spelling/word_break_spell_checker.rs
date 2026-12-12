//! Suggestions that split a word into two terms of a field, or join two
//! adjacent words into one (Issue #1998), as Apache Lucene's
//! `WordBreakSpellChecker` makes them with its default settings.
//!
//! Like [`DirectSpellChecker`](super::DirectSpellChecker), the checker keeps
//! no dictionary of its own: it looks every candidate up by its document
//! frequency in the field being corrected. It knows nothing of a query's
//! grammar; which words may be joined is the caller's to say.
//!
//! The settings are Lucene's defaults, fixed: a word is broken into two
//! parts and two words are joined (Lucene's `maxChanges` 1), each part at
//! least one code point long, a joined word at most 20 code points long,
//! each part and joined word held by at least one document, and at most
//! 1,000 split points examined for a word. The three [`SuggestMode`]s are
//! read as Lucene reads them. The behavior was written for laurus from
//! Lucene 10.6.0's description; no Lucene code is reproduced. It differs in
//! that suggestions of one rank are put in a fixed order (Lucene's queue
//! leaves them unordered), and that frequencies are compared as `u64`.

use crate::error::Result;
use crate::lexical::reader::LexicalIndexReader;

use super::SuggestMode;

/// The shortest part of a broken word, in code points (Lucene's
/// `minBreakWordLength`).
const MIN_BREAK_WORD_LENGTH: usize = 1;

/// The longest joined word, in code points (Lucene's
/// `maxCombineWordLength`).
const MAX_COMBINE_WORD_LENGTH: usize = 20;

/// The fewest documents that must hold each part and each joined word
/// (Lucene's `minSuggestionFrequency`).
const MIN_SUGGESTION_FREQUENCY: u64 = 1;

/// The most split points examined for one word (Lucene's
/// `maxEvaluations`).
const MAX_EVALUATIONS: usize = 1000;

/// A word split into two terms of the field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordBreak {
    /// The two parts, in the order of the word.
    pub parts: [String; 2],
    /// The number of documents that hold each part.
    pub freqs: [u64; 2],
}

impl WordBreak {
    /// The parts with a space between them, as a correction writes them.
    pub fn words(&self) -> String {
        self.parts.join(" ")
    }

    /// The larger of the parts' document frequencies, by which breaks are
    /// ordered (Lucene's `NUM_CHANGES_THEN_MAX_FREQUENCY`).
    pub fn freq(&self) -> u64 {
        self.freqs[0].max(self.freqs[1])
    }
}

/// Two adjacent words joined into one term of the field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordCombination {
    /// The index of the first of the two words joined; the second is the
    /// next one.
    pub start: usize,
    /// The joined word.
    pub word: String,
    /// The number of documents that hold the joined word.
    pub freq: u64,
}

/// Suggests splitting a word and joining adjacent words, from the terms of
/// a field (Lucene's `WordBreakSpellChecker`, with its defaults).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WordBreakSpellChecker;

impl WordBreakSpellChecker {
    /// The ways to split `word` into two terms of `field`, best first: by
    /// the larger of the parts' document frequencies, then by the shorter
    /// left part.
    ///
    /// Each part is at least one code point long and held by a document, or
    /// in [`SuggestMode::MorePopular`] by at least as many documents as the
    /// word (at least one). In [`SuggestMode::WhenNotInIndex`], a word the
    /// field holds is not split. The first 1,000 split points are examined,
    /// at code point boundaries.
    ///
    /// # Arguments
    ///
    /// * `reader` - The reader whose terms are suggested.
    /// * `field` - The field whose terms are suggested.
    /// * `word` - The word, as analyzed.
    /// * `max` - The most suggestions returned.
    /// * `mode` - When the word gets suggestions.
    ///
    /// # Errors
    ///
    /// Returns an error if reading a document frequency fails.
    pub fn suggest_word_breaks(
        &self,
        reader: &dyn LexicalIndexReader,
        field: &str,
        word: &str,
        max: usize,
        mode: SuggestMode,
    ) -> Result<Vec<WordBreak>> {
        if max == 0 {
            return Ok(Vec::new());
        }
        let own = reader.term_doc_freq(field, word)?;
        if own > 0 && mode == SuggestMode::WhenNotInIndex {
            return Ok(Vec::new());
        }
        let least = match mode {
            SuggestMode::MorePopular => own.max(1),
            _ => MIN_SUGGESTION_FREQUENCY,
        };
        let boundaries: Vec<usize> = word
            .char_indices()
            .map(|(at, _)| at)
            .skip(MIN_BREAK_WORD_LENGTH)
            .collect();
        let length = boundaries.len() + MIN_BREAK_WORD_LENGTH;
        if length < 2 * MIN_BREAK_WORD_LENGTH {
            return Ok(Vec::new());
        }
        let last = length - MIN_BREAK_WORD_LENGTH;
        let mut breaks = Vec::new();
        for &at in boundaries
            .iter()
            .take(last + 1 - MIN_BREAK_WORD_LENGTH)
            .take(MAX_EVALUATIONS)
        {
            let (left, right) = word.split_at(at);
            let left_freq = reader.term_doc_freq(field, left)?;
            if left_freq < least {
                continue;
            }
            let right_freq = reader.term_doc_freq(field, right)?;
            if right_freq >= least {
                breaks.push(WordBreak {
                    parts: [left.to_string(), right.to_string()],
                    freqs: [left_freq, right_freq],
                });
            }
        }
        // `boundaries` are in order, and the sort is stable, so of one
        // frequency the shorter left part stays first.
        breaks.sort_by_key(|b| std::cmp::Reverse(b.freq()));
        breaks.truncate(max);
        Ok(breaks)
    }

    /// The pairs of adjacent words of `words` that join into a term of
    /// `field`, best first: by the joined word's document frequency, then
    /// by position. At most `max` for all of `words`.
    ///
    /// Only the pairs `joinable` marks are tried: `joinable[i]` for the
    /// words at `i` and `i + 1`. The joined word, the two words with nothing
    /// between them, is at most 20 code points long and held by a
    /// document. In [`SuggestMode::WhenNotInIndex`], at least one of the two
    /// words is not held; in [`SuggestMode::MorePopular`], the joined word
    /// is held by at least as many documents as the more frequent of the
    /// two.
    ///
    /// # Arguments
    ///
    /// * `reader` - The reader whose terms are suggested.
    /// * `field` - The field whose terms are suggested, the field of every
    ///   word.
    /// * `words` - The words, as analyzed, in order.
    /// * `joinable` - Whether each word may be joined with the next; as
    ///   long as `words`, or shorter, a missing entry meaning `false`.
    /// * `max` - The most suggestions returned.
    /// * `mode` - When a pair gets suggestions.
    ///
    /// # Errors
    ///
    /// Returns an error if reading a document frequency fails.
    pub fn suggest_word_combinations(
        &self,
        reader: &dyn LexicalIndexReader,
        field: &str,
        words: &[&str],
        joinable: &[bool],
        max: usize,
        mode: SuggestMode,
    ) -> Result<Vec<WordCombination>> {
        let mut combinations = Vec::new();
        if max == 0 {
            return Ok(combinations);
        }
        for (start, pair) in words.windows(2).enumerate() {
            if !joinable.get(start).copied().unwrap_or(false) {
                continue;
            }
            let word = format!("{}{}", pair[0], pair[1]);
            if word.chars().count() > MAX_COMBINE_WORD_LENGTH {
                continue;
            }
            let freq = reader.term_doc_freq(field, &word)?;
            if freq < MIN_SUGGESTION_FREQUENCY {
                continue;
            }
            let wanted = match mode {
                SuggestMode::Always => true,
                SuggestMode::WhenNotInIndex => {
                    reader.term_doc_freq(field, pair[0])? == 0
                        || reader.term_doc_freq(field, pair[1])? == 0
                }
                SuggestMode::MorePopular => {
                    let most = reader
                        .term_doc_freq(field, pair[0])?
                        .max(reader.term_doc_freq(field, pair[1])?);
                    freq >= most
                }
            };
            if wanted {
                combinations.push(WordCombination { start, word, freq });
            }
        }
        // In order of position, and the sort is stable.
        combinations.sort_by_key(|c| std::cmp::Reverse(c.freq));
        combinations.truncate(max);
        Ok(combinations)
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

    /// A store whose `body` holds each of `texts` in a document of its own,
    /// each text one term (the keyword analyzer).
    fn store(texts: &[&str]) -> LexicalStore {
        let config = InvertedIndexConfig {
            analyzer: Arc::new(KeywordAnalyzer::new()) as Arc<dyn Analyzer>,
            ..InvertedIndexConfig::default()
        };
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::Inverted(config)).unwrap();
        for (id, text) in (1..).zip(texts) {
            let doc = Document::builder().add_text("body", *text).build();
            store.upsert_document(id, doc).unwrap();
        }
        store.commit().unwrap();
        store
    }

    fn breaks(store: &LexicalStore, word: &str, max: usize, mode: SuggestMode) -> Vec<String> {
        store
            .with_index_reader(|reader| {
                WordBreakSpellChecker.suggest_word_breaks(reader, "body", word, max, mode)
            })
            .unwrap()
            .unwrap()
            .iter()
            .map(WordBreak::words)
            .collect()
    }

    fn combinations(
        store: &LexicalStore,
        words: &[&str],
        joinable: &[bool],
        max: usize,
        mode: SuggestMode,
    ) -> Vec<(usize, String, u64)> {
        store
            .with_index_reader(|reader| {
                WordBreakSpellChecker
                    .suggest_word_combinations(reader, "body", words, joinable, max, mode)
            })
            .unwrap()
            .unwrap()
            .into_iter()
            .map(|c| (c.start, c.word, c.freq))
            .collect()
    }

    /// A word is split where both parts are terms of the field, ordered by
    /// the larger of the parts' frequencies, then by the shorter left part.
    #[test]
    fn a_word_is_split_into_two_terms() {
        // "abc" and "d" are in 2 documents each, "ab" and "cd" in 1, and
        // "a" and "bcd" in 3 and 1.
        let index = store(&["ab", "cd", "abc", "abc", "d", "d", "a", "a", "a", "bcd"]);
        let got = breaks(&index, "abcd", 10, SuggestMode::WhenNotInIndex);
        assert_eq!(got, ["a bcd", "abc d", "ab cd"]);
        assert_eq!(
            breaks(&index, "abcd", 2, SuggestMode::WhenNotInIndex),
            got[..2]
        );
        assert!(breaks(&index, "abcd", 0, SuggestMode::Always).is_empty());
        // Of one frequency, the shorter left part first.
        let tie = store(&["x", "yz", "xy", "z"]);
        assert_eq!(
            breaks(&tie, "xyz", 10, SuggestMode::WhenNotInIndex),
            ["x yz", "xy z"]
        );
        // Both parts must be terms.
        assert!(breaks(&tie, "xyq", 10, SuggestMode::WhenNotInIndex).is_empty());
    }

    /// A word of one code point is not split, and a split never cuts a
    /// character: "😀a" splits after its first code point, four bytes in.
    #[test]
    fn a_split_falls_between_code_points() {
        let index = store(&["😀", "a", "é", "b"]);
        assert_eq!(breaks(&index, "😀a", 10, SuggestMode::Always), ["😀 a"]);
        assert_eq!(breaks(&index, "éb", 10, SuggestMode::Always), ["é b"]);
        assert!(breaks(&index, "a", 10, SuggestMode::Always).is_empty());
        assert!(breaks(&index, "", 10, SuggestMode::Always).is_empty());
    }

    /// The modes: a word the field holds is split only outside
    /// `WhenNotInIndex`, and in `MorePopular` each part must be held by at
    /// least as many documents as the word.
    #[test]
    fn the_mode_decides_which_words_are_split() {
        // "icecream" in 2 documents, "ice" in 3, "cream" in 1.
        let index = store(&["icecream", "icecream", "ice", "ice", "ice", "cream"]);
        assert!(breaks(&index, "icecream", 10, SuggestMode::WhenNotInIndex).is_empty());
        assert_eq!(
            breaks(&index, "icecream", 10, SuggestMode::Always),
            ["ice cream"]
        );
        assert!(breaks(&index, "icecream", 10, SuggestMode::MorePopular).is_empty());
        let popular = store(&["icecream", "ice", "ice", "cream", "cream"]);
        assert_eq!(
            breaks(&popular, "icecream", 10, SuggestMode::MorePopular),
            ["ice cream"]
        );
        // A word no document holds needs parts in one document each.
        assert_eq!(
            breaks(&index, "creamice", 10, SuggestMode::MorePopular),
            ["cream ice"]
        );
    }

    /// At most 1,000 split points are examined: a split at the 1,000th is
    /// found, one at the 1,001st is not.
    #[test]
    fn at_most_a_thousand_split_points_are_examined() {
        let at_1000 = "x".repeat(1000);
        let at_1001 = "x".repeat(1001);
        let index = store(&[&at_1000, &at_1001, "y"]);
        assert_eq!(
            breaks(&index, &format!("{at_1000}y"), 10, SuggestMode::Always),
            [format!("{at_1000} y")]
        );
        assert!(breaks(&index, &format!("{at_1001}y"), 10, SuggestMode::Always).is_empty());
    }

    /// Two adjacent words the caller marks joinable are joined when the
    /// field holds the joined word, ordered by its frequency, then by
    /// position, at most `max` for all the words.
    #[test]
    fn adjacent_words_are_joined() {
        // "ab" in 1 document, "bc" in 2, "cd" in 3.
        let index = store(&["ab", "bc", "bc", "cd", "cd", "cd"]);
        let words = ["a", "b", "c", "d"];
        let all = [true, true, true];
        assert_eq!(
            combinations(&index, &words, &all, 10, SuggestMode::WhenNotInIndex),
            [
                (2, "cd".to_string(), 3),
                (1, "bc".to_string(), 2),
                (0, "ab".to_string(), 1)
            ]
        );
        assert_eq!(
            combinations(&index, &words, &all, 1, SuggestMode::WhenNotInIndex),
            [(2, "cd".to_string(), 3)]
        );
        assert!(combinations(&index, &words, &all, 0, SuggestMode::Always).is_empty());
        // Only the marked pairs; a missing mark is false.
        assert_eq!(
            combinations(&index, &words, &[true, false], 10, SuggestMode::Always),
            [(0, "ab".to_string(), 1)]
        );
        // Of one frequency, the earlier pair first.
        let tie = store(&["ab", "cd"]);
        assert_eq!(
            combinations(&tie, &words, &all, 10, SuggestMode::Always),
            [(0, "ab".to_string(), 1), (2, "cd".to_string(), 1)]
        );
        assert!(combinations(&index, &["a"], &[true], 10, SuggestMode::Always).is_empty());
    }

    /// A joined word longer than 20 code points is not tried.
    #[test]
    fn a_joined_word_is_at_most_twenty_code_points() {
        let ten = "é".repeat(10);
        let eleven = "é".repeat(11);
        let index = store(&[&ten.repeat(2), &format!("{ten}{eleven}")]);
        assert_eq!(
            combinations(&index, &[&ten, &ten], &[true], 10, SuggestMode::Always),
            [(0, ten.repeat(2), 1)]
        );
        assert!(
            combinations(&index, &[&ten, &eleven], &[true], 10, SuggestMode::Always).is_empty()
        );
    }

    /// The modes: in `WhenNotInIndex` one of the two words must be missing
    /// from the field; in `MorePopular` the joined word must be held by at
    /// least as many documents as the more frequent word.
    #[test]
    fn the_mode_decides_which_words_are_joined() {
        // "ice" in 1 document, "cream" in 2, "icecream" in 2.
        let index = store(&["ice", "cream", "cream", "icecream", "icecream"]);
        let pair = ["ice", "cream"];
        assert!(combinations(&index, &pair, &[true], 10, SuggestMode::WhenNotInIndex).is_empty());
        let joined = [(0, "icecream".to_string(), 2)];
        assert_eq!(
            combinations(&index, &pair, &[true], 10, SuggestMode::Always),
            joined
        );
        assert_eq!(
            combinations(&index, &pair, &[true], 10, SuggestMode::MorePopular),
            joined
        );
        let rare = store(&["ice", "cream", "cream", "cream", "icecream"]);
        assert!(combinations(&rare, &pair, &[true], 10, SuggestMode::MorePopular).is_empty());
        assert_eq!(
            combinations(
                &rare,
                &["ice", "crem"],
                &[true],
                10,
                SuggestMode::WhenNotInIndex
            )
            .len(),
            0,
            "the joined word must be held"
        );
        let missing = store(&["ice", "icecream"]);
        assert_eq!(
            combinations(&missing, &pair, &[true], 10, SuggestMode::WhenNotInIndex),
            [(0, "icecream".to_string(), 1)]
        );
    }
}
