//! The string distances a [`DirectSpellChecker`] can score its candidates
//! by (Issue #1994): Lucene's `StringDistance` measures, which
//! Elasticsearch's term suggester selects with `string_distance`.
//!
//! Each is written for Laurus from the definitions of Lucene 10.6.0's
//! `org.apache.lucene.search.spell` package, recorded on Issue #1994; no
//! Lucene code is reproduced. The values are computed in `f32`, as Lucene
//! computes them, and are 1 for equal words that are not empty and lower
//! the further apart the words are. Levenshtein, Jaro-Winkler and the n-gram distance count UTF-16
//! code units, as Lucene's Java strings do, so a character outside the Basic
//! Multilingual Plane counts as two; Damerau-Levenshtein counts code points,
//! as Lucene's does.
//!
//! [`DirectSpellChecker`]: super::DirectSpellChecker

use std::fmt;

use crate::error::{LaurusError, Result};
use crate::util::levenshtein::damerau_levenshtein_distance_threshold;

use super::direct_spell_checker::parse_name;

/// Jaro-Winkler's threshold: the Jaro similarity from which the common
/// prefix raises the value, Lucene's default, which Elasticsearch fixes.
const JARO_WINKLER_THRESHOLD: f32 = 0.7;

/// The n of the n-gram distance, Lucene's default, which Elasticsearch
/// fixes.
const NGRAM_SIZE: usize = 2;

/// The distance that scores a spelling candidate against the word it
/// corrects: [`DirectSpellChecker::with_string_distance`].
///
/// [`DirectSpellChecker::with_string_distance`]: super::DirectSpellChecker::with_string_distance
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum StringDistance {
    /// The edit distance the checker enumerates its candidates by:
    /// `1 − edits ÷ min(length)` in code points, an adjacent transposition
    /// one edit (Lucene's `DirectSpellChecker.INTERNAL_LEVENSHTEIN`). The
    /// default.
    #[default]
    Internal,
    /// Lucene's `LuceneLevenshteinDistance`: `1 − osa ÷ min(length)` in
    /// code points, where `osa` is the optimal string alignment distance
    /// (an adjacent transposition is one edit, and no substring is edited
    /// twice), the values of [`Self::Internal`]. The checker scores its
    /// candidates by the internal distance for it, which differs only
    /// against an empty term: the internal score is then −∞, and this one
    /// the word's length.
    DamerauLevenshtein,
    /// Lucene's `LevenshteinDistance`: `1 − lev ÷ max(length)` in UTF-16
    /// code units, where `lev` counts insertions, deletions and
    /// substitutions.
    Levenshtein,
    /// Lucene's `JaroWinklerDistance`, over UTF-16 code units, with a
    /// threshold of 0.7.
    ///
    /// The shorter word's units are matched, left to right, each with the
    /// leftmost unmatched equal unit of the longer word within
    /// `max(⌊longer ÷ 2⌋ − 1, 0)` positions; of two words of the same length,
    /// the candidate is the longer. With `m` matches, of which `h` differ
    /// when both words' matched units are read in order, the Jaro similarity
    /// is `(m ÷ len₁ + m ÷ len₂ + (m − ⌊h ÷ 2⌋) ÷ m) ÷ 3` (the half
    /// transpositions halved in whole numbers, unlike the textbook Jaro), or
    /// 0 without a match. From a similarity of 0.7, the common prefix,
    /// counted up to the shorter word's length with no cap, adds
    /// `min(0.1, 1 ÷ longer) × prefix × (1 − Jaro)`.
    JaroWinkler,
    /// Lucene's `NGramDistance` with n = 2, over UTF-16 code units: Kondrak's
    /// positional n-gram distance.
    ///
    /// Two empty words score 1, and a word against an empty one 0. When
    /// either word is shorter than n, the score is the share of positions,
    /// over the longer length, where the two have the same unit. Otherwise
    /// both words are read as n-grams ending at each of their positions, the
    /// first ones padded in front with NUL units, and an edit-distance table
    /// is filled in which inserting or deleting an n-gram costs 1 and putting
    /// one for another costs the share of its positions that differ, a
    /// position where both hold padding left out of the share. The score is
    /// `1 − cost ÷ max(length)`.
    NGram,
}

impl StringDistance {
    /// Every distance, in the order of the variants.
    pub const ALL: [StringDistance; 5] = [
        StringDistance::Internal,
        StringDistance::DamerauLevenshtein,
        StringDistance::Levenshtein,
        StringDistance::JaroWinkler,
        StringDistance::NGram,
    ];

    /// The distance's name: Elasticsearch's `string_distance` value.
    pub fn as_str(self) -> &'static str {
        match self {
            StringDistance::Internal => "internal",
            StringDistance::DamerauLevenshtein => "damerau_levenshtein",
            StringDistance::Levenshtein => "levenshtein",
            StringDistance::JaroWinkler => "jaro_winkler",
            StringDistance::NGram => "ngram",
        }
    }

    /// Whether the distance's values are the internal edit distance's, which
    /// the checker takes from its automaton, and by which a candidate within
    /// fewer edits never scores lower.
    pub(super) fn is_internal_edit_distance(self) -> bool {
        matches!(
            self,
            StringDistance::Internal | StringDistance::DamerauLevenshtein
        )
    }

    /// The score of `candidate` as a correction of `word`, 1 when they are
    /// equal.
    ///
    /// [`Self::Internal`] and [`Self::DamerauLevenshtein`] give the same
    /// value. Lucene's edge cases are kept: two empty words score 1 by
    /// Levenshtein and the n-gram distance and 0 by the other two, a word
    /// against an empty one scores 0, except by Damerau-Levenshtein, whose
    /// value is then the other word's length, and Damerau-Levenshtein is
    /// negative when the edits outnumber the shorter word's code points.
    pub fn score(self, word: &str, candidate: &str) -> f32 {
        match self {
            StringDistance::Internal | StringDistance::DamerauLevenshtein => {
                damerau_levenshtein(word, candidate)
            }
            StringDistance::Levenshtein => levenshtein(&utf16(word), &utf16(candidate)),
            StringDistance::JaroWinkler => jaro_winkler(&utf16(word), &utf16(candidate)),
            StringDistance::NGram => ngram(&utf16(word), &utf16(candidate), NGRAM_SIZE),
        }
    }
}

impl fmt::Display for StringDistance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for StringDistance {
    type Err = LaurusError;

    /// Reads a distance's name ([`StringDistance::as_str`]), ignoring ASCII
    /// case and surrounding whitespace.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error naming the accepted names for any
    /// other text.
    fn from_str(name: &str) -> Result<Self> {
        parse_name("string distance", name, &Self::ALL, |distance| {
            distance.as_str()
        })
    }
}

/// The UTF-16 code units of `text`, which Lucene's distances count.
fn utf16(text: &str) -> Vec<u16> {
    text.encode_utf16().collect()
}

/// `1 − osa ÷ min(length)`, in code points.
fn damerau_levenshtein(word: &str, candidate: &str) -> f32 {
    let word_length = word.chars().count();
    let candidate_length = candidate.chars().count();
    if word_length == 0 && candidate_length == 0 {
        return 0.0;
    }
    if word_length == 0 || candidate_length == 0 {
        return word_length.max(candidate_length) as f32;
    }
    // Three rows of the table, not the whole of it: a long term would
    // otherwise allocate its square.
    let edits = damerau_levenshtein_distance_threshold(word, candidate, usize::MAX)
        .unwrap_or(word_length.max(candidate_length));
    1.0 - edits as f32 / word_length.min(candidate_length) as f32
}

/// `1 − lev ÷ max(length)`: 1 for two empty words, 0 against one.
fn levenshtein(word: &[u16], candidate: &[u16]) -> f32 {
    if word.is_empty() && candidate.is_empty() {
        return 1.0;
    }
    if word.is_empty() || candidate.is_empty() {
        return 0.0;
    }
    // One row of the edit-distance table over the candidate, kept as the
    // word's units are read.
    let mut row: Vec<usize> = (0..=candidate.len()).collect();
    for (i, &unit) in word.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, &other) in candidate.iter().enumerate() {
            let substitution = diagonal + usize::from(unit != other);
            diagonal = row[j + 1];
            row[j + 1] = substitution.min(row[j] + 1).min(diagonal + 1);
        }
    }
    1.0 - row[candidate.len()] as f32 / word.len().max(candidate.len()) as f32
}

/// Jaro-Winkler as Lucene computes it: [`StringDistance::JaroWinkler`].
fn jaro_winkler(word: &[u16], candidate: &[u16]) -> f32 {
    let (shorter, longer) = if word.len() > candidate.len() {
        (candidate, word)
    } else {
        (word, candidate)
    };
    let window = (longer.len() / 2).saturating_sub(1);
    let mut taken = vec![false; longer.len()];
    let mut shorter_matches = Vec::with_capacity(shorter.len());
    for (i, &unit) in shorter.iter().enumerate() {
        let from = i.saturating_sub(window);
        let to = (i + window + 1).min(longer.len());
        if let Some(j) = (from..to).find(|&j| !taken[j] && longer[j] == unit) {
            taken[j] = true;
            shorter_matches.push(unit);
        }
    }
    let matches = shorter_matches.len();
    if matches == 0 {
        return 0.0;
    }
    let longer_matches = longer
        .iter()
        .zip(&taken)
        .filter(|(_, taken)| **taken)
        .map(|(unit, _)| *unit);
    let half_transpositions = shorter_matches
        .iter()
        .zip(longer_matches)
        .filter(|(a, b)| **a != *b)
        .count();
    let transpositions = half_transpositions / 2;
    let prefix = shorter
        .iter()
        .zip(longer)
        .take_while(|(a, b)| a == b)
        .count();

    let m = matches as f32;
    let jaro = (m / word.len() as f32
        + m / candidate.len() as f32
        + (matches - transpositions) as f32 / m)
        / 3.0;
    if jaro < JARO_WINKLER_THRESHOLD {
        jaro
    } else {
        jaro + 0.1f32.min(1.0 / longer.len() as f32) * prefix as f32 * (1.0 - jaro)
    }
}

/// Kondrak's positional n-gram distance with `n`, as Lucene computes it:
/// [`StringDistance::NGram`].
fn ngram(word: &[u16], candidate: &[u16], n: usize) -> f32 {
    let (word_length, candidate_length) = (word.len(), candidate.len());
    if word_length == 0 || candidate_length == 0 {
        return if word_length == candidate_length {
            1.0
        } else {
            0.0
        };
    }
    let longest = word_length.max(candidate_length) as f32;
    if word_length < n || candidate_length < n {
        let same = word.iter().zip(candidate).filter(|(a, b)| a == b).count();
        return same as f32 / longest;
    }

    let padded = |text: &[u16]| -> Vec<u16> {
        std::iter::repeat_n(0, n - 1)
            .chain(text.iter().copied())
            .collect()
    };
    let word_grams = padded(word);
    let candidate_grams = padded(candidate);
    // The table's rows over the word, one per candidate n-gram.
    let mut previous: Vec<f32> = (0..=word_length).map(|i| i as f32).collect();
    let mut current = vec![0.0f32; word_length + 1];
    for j in 1..=candidate_length {
        let candidate_gram = &candidate_grams[j - 1..j - 1 + n];
        current[0] = j as f32;
        for i in 1..=word_length {
            let word_gram = &word_grams[i - 1..i - 1 + n];
            let mut differing = 0usize;
            let mut counted = n;
            for (a, b) in word_gram.iter().zip(candidate_gram) {
                if a != b {
                    differing += 1;
                } else if *a == 0 {
                    counted -= 1;
                }
            }
            let substitution = differing as f32 / counted as f32;
            current[i] = (current[i - 1] + 1.0)
                .min(previous[i] + 1.0)
                .min(previous[i - 1] + substitution);
        }
        std::mem::swap(&mut previous, &mut current);
    }
    1.0 - previous[word_length] / longest
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether `actual` is `expected` within the `f32` rounding of the
    /// computations worked out by hand.
    fn close(actual: f32, expected: f32) -> bool {
        (actual - expected).abs() < 1e-5
    }

    fn assert_score(distance: StringDistance, word: &str, candidate: &str, expected: f32) {
        let actual = distance.score(word, candidate);
        assert!(
            close(actual, expected),
            "{distance} {word:?} {candidate:?}: {actual}, expected {expected}"
        );
    }

    /// The names are Elasticsearch's, read in any ASCII case, and another
    /// name is refused, naming the accepted ones.
    #[test]
    fn a_distance_is_read_by_its_elasticsearch_name() {
        for distance in StringDistance::ALL {
            assert_eq!(
                distance.as_str().parse::<StringDistance>().unwrap(),
                distance
            );
            assert_eq!(distance.to_string(), distance.as_str());
        }
        assert_eq!(
            " Jaro_Winkler ".parse::<StringDistance>().unwrap(),
            StringDistance::JaroWinkler
        );
        assert_eq!(StringDistance::default(), StringDistance::Internal);
        let err = "jaro".parse::<StringDistance>().unwrap_err().to_string();
        assert!(
            err.contains("internal, damerau_levenshtein, levenshtein, jaro_winkler, ngram"),
            "{err}"
        );
    }

    /// Levenshtein: `1 − lev ÷ max(length)`, without transpositions, in
    /// UTF-16 code units.
    #[test]
    fn levenshtein_divides_the_edits_by_the_longer_length() {
        let levenshtein = StringDistance::Levenshtein;
        // Two substitutions: a swap is not one edit here.
        assert_score(levenshtein, "martha", "marhta", 1.0 - 2.0 / 6.0);
        // Two substitutions and an insertion, over 7.
        assert_score(levenshtein, "kitten", "sitting", 1.0 - 3.0 / 7.0);
        assert_score(levenshtein, "abc", "abc", 1.0);
        assert_score(levenshtein, "", "", 1.0);
        assert_score(levenshtein, "", "ab", 0.0);
        assert_score(levenshtein, "ab", "", 0.0);
        // U+1F600 and U+1F601 share their high surrogate: one unit of two.
        assert_score(levenshtein, "\u{1F600}", "\u{1F601}", 0.5);
    }

    /// Damerau-Levenshtein: `1 − osa ÷ min(length)`, a swap one edit, in
    /// code points; the internal distance gives the same values.
    #[test]
    fn damerau_levenshtein_divides_the_edits_by_the_shorter_length() {
        for distance in [StringDistance::DamerauLevenshtein, StringDistance::Internal] {
            assert_score(distance, "martha", "marhta", 1.0 - 1.0 / 6.0);
            assert_score(distance, "kitten", "sitting", 1.0 - 3.0 / 6.0);
            // Optimal string alignment edits no substring twice: 3, not 2.
            assert_score(distance, "ab", "bca", 1.0 - 3.0 / 2.0);
            assert_score(distance, "abc", "abc", 1.0);
            assert_score(distance, "", "", 0.0);
            assert_score(distance, "", "abc", 3.0);
            // One substituted code point of one.
            assert_score(distance, "\u{1F600}", "\u{1F601}", 0.0);
        }
    }

    /// Jaro-Winkler, worked out by hand on Lucene's definition.
    #[test]
    fn jaro_winkler_follows_lucenes_definition() {
        let jaro_winkler = StringDistance::JaroWinkler;
        // Six matches, the swapped "th" two half transpositions: Jaro
        // (1 + 1 + 5/6) ÷ 3; the prefix "mar" adds 0.1 × 3 × (1 − Jaro).
        let jaro = (1.0 + 1.0 + 5.0 / 6.0) / 3.0;
        assert_score(jaro_winkler, "martha", "marhta", jaro + 0.3 * (1.0 - jaro));
        // Four matches ("x" has none), no transposition, prefix "di", and
        // the scale min(0.1, 1/8).
        let jaro = (4.0 / 5.0 + 4.0 / 8.0 + 1.0) / 3.0;
        assert_score(jaro_winkler, "dixon", "dicksonx", jaro + 0.2 * (1.0 - jaro));
        // Three half transpositions make one transposition, not 1.5, and no
        // common prefix: (1 + 1 + 7/8) ÷ 3.
        assert_score(
            jaro_winkler,
            "abcvwxyz",
            "cabvwxyz",
            (1.0 + 1.0 + 7.0 / 8.0) / 3.0,
        );
        // The prefix of 7 is not capped at 4.
        let jaro = (7.0 / 8.0 + 7.0 / 8.0 + 1.0) / 3.0;
        assert_score(
            jaro_winkler,
            "abcdefgh",
            "abcdefgg",
            jaro + 0.7 * (1.0 - jaro),
        );
        // Over 10 units, the scale is 1 ÷ length: 1/12 × 11.
        let jaro = (11.0 / 12.0 + 11.0 / 12.0 + 1.0) / 3.0;
        assert_score(
            jaro_winkler,
            "abcdefghijkl",
            "abcdefghijkm",
            jaro + 11.0 / 12.0 * (1.0 - jaro),
        );
        // Below the threshold of 0.7, the prefix adds nothing.
        assert_score(jaro_winkler, "abxyz", "abpqr", 0.6);
        assert_score(jaro_winkler, "abc", "xyz", 0.0);
        assert_score(jaro_winkler, "", "", 0.0);
        assert_score(jaro_winkler, "abc", "abc", 1.0);
        // One matching unit of two (the high surrogate): Jaro 2/3, below
        // the threshold.
        assert_score(jaro_winkler, "\u{1F600}", "\u{1F601}", 2.0 / 3.0);
    }

    /// The n-gram distance with n = 2, worked out by hand on Kondrak's
    /// table.
    #[test]
    fn ngram_follows_kondraks_positional_distance() {
        let ngram = StringDistance::NGram;
        assert_score(ngram, "abc", "abc", 1.0);
        // The third and fourth bigrams, "be" for "bc" and "ed" for "cd",
        // differ in one position of two each: the table ends at 1.
        assert_score(ngram, "abcd", "abed", 0.75);
        // A padded bigram that matches only in its padding costs its one
        // counted position in full, so the table ends at 2.
        assert_score(ngram, "ab", "ba", 0.0);
        // Words shorter than n compare position by position.
        assert_score(ngram, "a", "aa", 0.5);
        assert_score(ngram, "a", "b", 0.0);
        // "ba" and "a" share no position; the table would give 0.25.
        assert_score(ngram, "ba", "a", 0.0);
        assert_score(ngram, "", "", 1.0);
        assert_score(ngram, "", "ab", 0.0);
        // Two units each, sharing the high surrogate: the last bigrams
        // differ in one position of two, so the table ends at 0.5.
        assert_score(ngram, "\u{1F600}", "\u{1F601}", 0.75);
    }
}
