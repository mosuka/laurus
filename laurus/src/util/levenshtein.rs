//! Generic Levenshtein distance algorithms.
//!
//! This module provides efficient implementations of string edit distance algorithms
//! that can be used for various purposes including fuzzy matching, spell correction,
//! similarity scoring, and more.

use std::cell::RefCell;
use std::cmp::min;

/// Calculate the Levenshtein distance between two strings.
/// This is the minimum number of single-character edits (insertions, deletions, or substitutions)
/// required to change one word into another.
#[allow(clippy::needless_range_loop)]
pub fn levenshtein_distance(s1: &str, s2: &str) -> usize {
    let len1 = s1.chars().count();
    let len2 = s2.chars().count();

    if len1 == 0 {
        return len2;
    }
    if len2 == 0 {
        return len1;
    }

    let s1_chars: Vec<char> = s1.chars().collect();
    let s2_chars: Vec<char> = s2.chars().collect();

    // Create a matrix to store distances
    let mut matrix = vec![vec![0; len2 + 1]; len1 + 1];

    // Initialize first row and column
    for i in 0..=len1 {
        matrix[i][0] = i;
    }
    for j in 0..=len2 {
        matrix[0][j] = j;
    }

    // Fill the matrix
    for i in 1..=len1 {
        for j in 1..=len2 {
            let cost = if s1_chars[i - 1] == s2_chars[j - 1] {
                0
            } else {
                1
            };

            matrix[i][j] = min(
                min(
                    matrix[i - 1][j] + 1, // deletion
                    matrix[i][j - 1] + 1, // insertion
                ),
                matrix[i - 1][j - 1] + cost, // substitution
            );
        }
    }

    matrix[len1][len2]
}

/// Calculate Levenshtein distance with a maximum threshold for early termination.
/// Returns None if the distance exceeds the threshold, which can be more efficient
/// for filtering candidates.
///
/// It allocates nothing once this thread has computed a distance between
/// strings as long (Issue #1946): the characters and rows are kept per thread.
pub fn levenshtein_distance_threshold(s1: &str, s2: &str, threshold: usize) -> Option<usize> {
    with_both(s1, s2, |a, b, rows| within(a, b, threshold, false, rows))
}

/// Calculate Damerau-Levenshtein distance, which also considers transpositions.
/// This is more accurate for real-world typos where adjacent characters are swapped.
#[allow(clippy::needless_range_loop)]
pub fn damerau_levenshtein_distance(s1: &str, s2: &str) -> usize {
    let len1 = s1.chars().count();
    let len2 = s2.chars().count();

    if len1 == 0 {
        return len2;
    }
    if len2 == 0 {
        return len1;
    }

    let s1_chars: Vec<char> = s1.chars().collect();
    let s2_chars: Vec<char> = s2.chars().collect();

    let mut matrix = vec![vec![0; len2 + 1]; len1 + 1];

    // Initialize first row and column
    for i in 0..=len1 {
        matrix[i][0] = i;
    }
    for j in 0..=len2 {
        matrix[0][j] = j;
    }

    // Fill the matrix
    for i in 1..=len1 {
        for j in 1..=len2 {
            let cost = if s1_chars[i - 1] == s2_chars[j - 1] {
                0
            } else {
                1
            };

            matrix[i][j] = min(
                min(
                    matrix[i - 1][j] + 1, // deletion
                    matrix[i][j - 1] + 1, // insertion
                ),
                matrix[i - 1][j - 1] + cost, // substitution
            );

            // Check for transposition
            if i > 1
                && j > 1
                && s1_chars[i - 1] == s2_chars[j - 2]
                && s1_chars[i - 2] == s2_chars[j - 1]
            {
                matrix[i][j] = min(
                    matrix[i][j],
                    matrix[i - 2][j - 2] + cost, // transposition
                );
            }
        }
    }

    matrix[len1][len2]
}

/// Calculate Damerau-Levenshtein distance with a maximum threshold for early
/// termination. Mirrors [`levenshtein_distance_threshold`] but additionally
/// handles transpositions (adjacent character swaps count as a single edit),
/// as optimal string alignment: swapped characters are not edited again.
///
/// Returns `None` if the distance exceeds the threshold.
///
/// It uses a 3-row sliding buffer, terminates early when a row's minimum
/// exceeds the threshold, and allocates nothing once this thread has
/// computed a distance between strings as long (Issue #1946).
pub fn damerau_levenshtein_distance_threshold(
    s1: &str,
    s2: &str,
    threshold: usize,
) -> Option<usize> {
    with_both(s1, s2, |a, b, rows| within(a, b, threshold, true, rows))
}

/// The scratch of the threshold distances, kept per thread so that a
/// distance allocates nothing once it has grown to its strings' lengths
/// (Issue #1946): before, each call collected both strings into new vectors
/// and allocated its rows, which took most of a fuzzy enumeration's time.
#[derive(Default)]
struct Scratch {
    a: Vec<char>,
    b: Vec<char>,
    rows: [Vec<usize>; 3],
}

impl Scratch {
    /// The most elements a buffer keeps between calls. One long string
    /// would otherwise keep its memory on the thread for good; a longer one
    /// allocates per call, as every call did before.
    const KEPT_CAPACITY: usize = 1024;

    /// Releases what the buffers hold beyond [`Self::KEPT_CAPACITY`].
    fn trim(&mut self) {
        fn trim<T>(buffer: &mut Vec<T>) {
            if buffer.capacity() > Scratch::KEPT_CAPACITY {
                buffer.clear();
                buffer.shrink_to(Scratch::KEPT_CAPACITY);
            }
        }
        trim(&mut self.a);
        trim(&mut self.b);
        for row in &mut self.rows {
            trim(row);
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// Calls `f` with the characters of `s1` and `s2` and the rows, from this
/// thread's scratch.
fn with_both<R>(
    s1: &str,
    s2: &str,
    f: impl FnOnce(&[char], &[char], &mut [Vec<usize>; 3]) -> R,
) -> R {
    SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        let Scratch { a, b, rows } = &mut *scratch;
        a.clear();
        a.extend(s1.chars());
        b.clear();
        b.extend(s2.chars());
        let result = f(a, b, rows);
        scratch.trim();
        result
    })
}

/// The distance between `pattern`, already split into characters, and
/// `candidate`, if it is at most `threshold`: Levenshtein, or with
/// `transpositions` optimal string alignment. It allocates nothing once
/// this thread's scratch has grown (Issue #1946).
///
/// # Arguments
///
/// * `pattern` - The pattern's characters.
/// * `candidate` - The candidate.
/// * `threshold` - The largest distance to report.
/// * `transpositions` - Whether a swap of two adjacent characters is one
///   edit.
///
/// # Returns
///
/// The distance, or `None` if it is above `threshold`.
pub(crate) fn distance_within(
    pattern: &[char],
    candidate: &str,
    threshold: usize,
    transpositions: bool,
) -> Option<usize> {
    SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        let Scratch { b, rows, .. } = &mut *scratch;
        b.clear();
        b.extend(candidate.chars());
        let result = within(pattern, b, threshold, transpositions, rows);
        scratch.trim();
        result
    })
}

/// The threshold dynamic program over `a` and `b` in three rows: two for
/// Levenshtein, a third for the transpositions of optimal string alignment.
#[allow(clippy::needless_range_loop)]
fn within(
    a: &[char],
    b: &[char],
    threshold: usize,
    transpositions: bool,
    rows: &mut [Vec<usize>; 3],
) -> Option<usize> {
    let (len1, len2) = (a.len(), b.len());

    // Early termination if length difference exceeds threshold
    if len1.abs_diff(len2) > threshold {
        return None;
    }
    if len1 == 0 {
        return (len2 <= threshold).then_some(len2);
    }
    if len2 == 0 {
        return (len1 <= threshold).then_some(len1);
    }

    let [prev2_row, prev_row, curr_row] = rows;
    for row in [&mut *prev2_row, &mut *prev_row, &mut *curr_row] {
        row.clear();
        row.resize(len2 + 1, 0);
    }
    // Initialize first row (i = 0)
    for j in 0..=len2 {
        prev_row[j] = j;
    }

    for i in 1..=len1 {
        curr_row[0] = i;
        let mut min_in_row = i;

        for j in 1..=len2 {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut value = min(
                min(
                    prev_row[j] + 1,     // deletion
                    curr_row[j - 1] + 1, // insertion
                ),
                prev_row[j - 1] + cost, // substitution
            );
            // Transposition (needs i >= 2 and j >= 2)
            if transpositions && i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                value = min(value, prev2_row[j - 2] + cost);
            }
            curr_row[j] = value;
            min_in_row = min(min_in_row, value);
        }

        // Early termination if minimum in row exceeds threshold
        if min_in_row > threshold {
            return None;
        }

        // Rotate rows: prev2 <- prev <- curr; the old prev2 becomes the next
        // curr.
        std::mem::swap(prev2_row, prev_row);
        std::mem::swap(prev_row, curr_row);
    }

    // After the final swap, `prev_row` holds the last computed row.
    let distance = prev_row[len2];
    (distance <= threshold).then_some(distance)
}

/// A matcher that pre-stores a query string for calculating Levenshtein distance
/// against multiple candidates.
///
/// The `distance_threshold` method delegates to [`levenshtein_distance_threshold`],
/// so it does not cache intermediate computation across calls.
pub struct LevenshteinMatcher {
    query: String,
    #[allow(dead_code)]
    query_chars: Vec<char>,
    #[allow(dead_code)]
    query_len: usize,
}

impl LevenshteinMatcher {
    /// Create a new matcher for the given query string.
    pub fn new(query: String) -> Self {
        let query_chars: Vec<char> = query.chars().collect();
        let query_len = query_chars.len();

        LevenshteinMatcher {
            query,
            query_chars,
            query_len,
        }
    }

    /// Calculate the Levenshtein distance between the stored query and
    /// `candidate`, returning `None` when the distance exceeds `threshold`
    /// (early termination).
    ///
    /// This method delegates directly to [`levenshtein_distance_threshold`],
    /// passing the pre-stored query string so callers do not need to supply
    /// it on every invocation. No intermediate computation is cached or
    /// reused across calls.
    ///
    /// # Arguments
    ///
    /// * `candidate` - The string to compare against the query.
    /// * `threshold` - Maximum acceptable distance. If the actual distance
    ///   exceeds this value, `None` is returned for early termination.
    ///
    /// # Returns
    ///
    /// `Some(distance)` if the distance is at most `threshold`, or `None`
    /// otherwise.
    pub fn distance_threshold(&self, candidate: &str, threshold: usize) -> Option<usize> {
        levenshtein_distance_threshold(&self.query, candidate, threshold)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A long string does not keep its memory on the thread: after each
    /// call, every buffer of the scratch is back within its kept capacity.
    #[test]
    fn a_long_string_does_not_keep_its_memory() {
        let (long, other) = ("a".repeat(5_000), "b".repeat(5_000));
        let kept = || {
            SCRATCH.with(|scratch| {
                let scratch = scratch.borrow();
                [scratch.a.capacity(), scratch.b.capacity()]
                    .into_iter()
                    .chain(scratch.rows.iter().map(Vec::capacity))
                    .all(|capacity| capacity <= Scratch::KEPT_CAPACITY)
            })
        };
        assert_eq!(levenshtein_distance_threshold(&long, &other, 2), None);
        assert!(kept());
        assert_eq!(
            damerau_levenshtein_distance_threshold(&long, &other, 2),
            None
        );
        assert!(kept());
        let pattern: Vec<char> = long.chars().collect();
        assert_eq!(distance_within(&pattern, &other, 2, true), None);
        assert!(kept());
        // Short strings still reuse the kept buffers.
        assert_eq!(
            levenshtein_distance_threshold("kitten", "sitting", 3),
            Some(3)
        );
        assert!(kept());
    }

    /// The threshold distances reuse one scratch per thread (Issue #1946):
    /// alternating long and short pairs, every threshold gives the full
    /// distance when it is within it, so no call sees another's rows.
    #[test]
    fn the_threshold_distances_reuse_their_scratch_without_carrying_values() {
        let pairs = [
            ("internationalization", "internationalisation"),
            ("ab", "ba"),
            ("kitten", "sitting"),
            ("", "abc"),
            ("search", "serach"),
            ("a", ""),
            ("abcdefghijklmnopqrstuvwxyz", "bacdefghijklmnopqrstuvwxzy"),
            ("x", "y"),
        ];
        for round in 0..3 {
            for (a, b) in pairs {
                for threshold in 0..=4 {
                    let lev = levenshtein_distance(a, b);
                    assert_eq!(
                        levenshtein_distance_threshold(a, b, threshold),
                        (lev <= threshold).then_some(lev),
                        "round {round} {a:?} {b:?} {threshold}"
                    );
                    let osa = damerau_levenshtein_distance(a, b);
                    assert_eq!(
                        damerau_levenshtein_distance_threshold(a, b, threshold),
                        (osa <= threshold).then_some(osa),
                        "round {round} {a:?} {b:?} {threshold}"
                    );
                    let pattern: Vec<char> = a.chars().collect();
                    assert_eq!(
                        distance_within(&pattern, b, threshold, true),
                        (osa <= threshold).then_some(osa)
                    );
                }
            }
        }
    }

    #[test]
    fn test_levenshtein_distance() {
        assert_eq!(levenshtein_distance("", ""), 0);
        assert_eq!(levenshtein_distance("", "a"), 1);
        assert_eq!(levenshtein_distance("a", ""), 1);
        assert_eq!(levenshtein_distance("a", "a"), 0);
        assert_eq!(levenshtein_distance("ab", "ac"), 1);
        assert_eq!(levenshtein_distance("abc", "def"), 3);
        assert_eq!(levenshtein_distance("kitten", "sitting"), 3);
        assert_eq!(levenshtein_distance("search", "serach"), 2); // transposition
    }

    #[test]
    fn test_levenshtein_distance_threshold() {
        assert_eq!(
            levenshtein_distance_threshold("kitten", "sitting", 3),
            Some(3)
        );
        assert_eq!(levenshtein_distance_threshold("kitten", "sitting", 2), None);
        assert_eq!(
            levenshtein_distance_threshold("search", "search", 0),
            Some(0)
        );
        assert_eq!(levenshtein_distance_threshold("a", "abc", 1), None);
        assert_eq!(levenshtein_distance_threshold("a", "ab", 1), Some(1));
    }

    #[test]
    fn test_damerau_levenshtein_distance() {
        assert_eq!(damerau_levenshtein_distance("", ""), 0);
        assert_eq!(damerau_levenshtein_distance("ab", "ba"), 1); // transposition
        assert_eq!(damerau_levenshtein_distance("search", "serach"), 1); // transposition
        assert_eq!(damerau_levenshtein_distance("kitten", "sitting"), 3);
    }

    #[test]
    fn test_damerau_levenshtein_distance_threshold() {
        // Within threshold
        assert_eq!(
            damerau_levenshtein_distance_threshold("ab", "ba", 1),
            Some(1)
        );
        assert_eq!(
            damerau_levenshtein_distance_threshold("search", "serach", 1),
            Some(1)
        );
        assert_eq!(
            damerau_levenshtein_distance_threshold("kitten", "sitting", 3),
            Some(3)
        );

        // Exceeds threshold
        assert_eq!(
            damerau_levenshtein_distance_threshold("kitten", "sitting", 2),
            None
        );
        assert_eq!(
            damerau_levenshtein_distance_threshold("abc", "def", 2),
            None
        );

        // Edge cases
        assert_eq!(damerau_levenshtein_distance_threshold("", "", 0), Some(0));
        assert_eq!(damerau_levenshtein_distance_threshold("", "a", 1), Some(1));
        assert_eq!(damerau_levenshtein_distance_threshold("a", "", 1), Some(1));
        assert_eq!(damerau_levenshtein_distance_threshold("a", "", 0), None);

        // Length-difference early termination
        assert_eq!(damerau_levenshtein_distance_threshold("a", "abcd", 2), None);

        // Equivalence with the non-threshold variant when within threshold
        for (a, b) in &[
            ("ab", "ba"),
            ("search", "serach"),
            ("kitten", "sitting"),
            ("hello", "hallo"),
            ("programming", "programing"),
        ] {
            let full = damerau_levenshtein_distance(a, b);
            assert_eq!(
                damerau_levenshtein_distance_threshold(a, b, full),
                Some(full),
                "mismatch for ({a:?}, {b:?})"
            );
        }
    }

    #[test]
    fn test_levenshtein_matcher() {
        let matcher = LevenshteinMatcher::new("search".to_string());
        assert_eq!(matcher.distance_threshold("search", 2), Some(0));
        assert_eq!(matcher.distance_threshold("serach", 2), Some(2));
    }

    #[test]
    fn test_common_typos() {
        let common_typos = vec![
            ("the", "teh"),       // transposition
            ("search", "serach"), // transposition
            ("hello", "helo"),    // deletion
            ("world", "wrold"),   // transposition
            ("quick", "quikc"),   // transposition
        ];

        for (correct, typo) in common_typos {
            let distance = levenshtein_distance(correct, typo);
            assert!(
                distance <= 2,
                "Distance too high for {correct} -> {typo}: {distance}"
            );

            let damerau_distance = damerau_levenshtein_distance(correct, typo);
            assert!(
                damerau_distance <= distance,
                "Damerau distance should be <= Levenshtein"
            );
        }
    }
}
