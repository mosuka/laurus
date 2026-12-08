//! Finite automaton support for query matching.
//!
//! This module provides the automata that decide which terms a prefix,
//! wildcard, regexp or fuzzy query matches.

use std::fmt;
use std::sync::{Arc, OnceLock};

use regex::Regex;
use regex_syntax::hir::Look;
use regex_syntax::hir::literal::{ExtractKind, Extractor};

use crate::error::Result;
use crate::lexical::index::inverted::core::levenshtein_dfa::{DEAD, LevenshteinDfa, MAX_DFA_EDITS};
use crate::util::levenshtein::distance_within;

/// The most characters after the fixed prefix that a
/// [`LevenshteinAutomaton`] builds a deterministic automaton for. The
/// automaton grows with them: at 2 edits, 3 to 21 states per character (16
/// for distinct characters, 21 for "ab" repeated), so at this limit at most
/// about 2,700 states, 100 KiB and 1.5 ms to build (Issue #1946).
const MAX_DFA_SUFFIX_CHARS: usize = 128;

/// A trait for finite automata used in term filtering.
pub trait Automaton: Send + Sync {
    /// Check if a candidate string matches the automaton.
    fn matches(&self, candidate: &str) -> bool;

    /// A prefix of every string the automaton matches, if it has one.
    ///
    /// The enumeration of a term dictionary, which is sorted, starts at the
    /// first term with this prefix and ends after the last one. A prefix that
    /// a matching term does not have would drop that term.
    fn initial_seek_term(&self) -> Option<String>;

    /// A walker that checks the terms of a term dictionary's walk one after
    /// another, and tells which terms the walk can pass over unread (Issue
    /// #1946), or `None`, the default, for the walk to call
    /// [`Self::matches`] on each term.
    fn walker(&self) -> Option<Box<dyn TermWalker + '_>> {
        None
    }
}

/// Checks the terms of a walk over a term dictionary, in ascending order,
/// for an [`Automaton`] (Issue #1946).
///
/// The walk calls the walker instead of [`Automaton::matches`], so its
/// `Match` and `NoMatch` must agree with `matches`, and it may tell
/// `Dead(n)` only if `matches` rejects every string that starts with the
/// term's first `n` bytes.
///
/// A walker may keep what it learned of the terms it checked: a term that
/// shares its first bytes with the term checked before it can be checked
/// from there.
pub trait TermWalker {
    /// What the automaton says of `candidate`.
    ///
    /// # Arguments
    ///
    /// * `candidate` - The term.
    /// * `shared` - A number of leading bytes `candidate` is known to share
    ///   with the candidate of the previous call: 0 is always right, and the
    ///   first call's is not read.
    fn check(&mut self, candidate: &str, shared: usize) -> TermCheck;
}

/// What a [`TermWalker`] says of a term (Issue #1946).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TermCheck {
    /// The automaton matches it.
    Match,
    /// The automaton does not match it.
    NoMatch,
    /// The automaton matches no string that starts with the term's first
    /// this many bytes, at most its length: the walk passes over the terms
    /// with that prefix unread.
    Dead(usize),
}

/// An automaton that matches the strings with a prefix.
#[derive(Debug, Clone)]
pub struct PrefixAutomaton {
    /// The prefix.
    prefix: String,
}

impl PrefixAutomaton {
    /// Create an automaton that matches the strings that start with `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        PrefixAutomaton {
            prefix: prefix.into(),
        }
    }
}

impl Automaton for PrefixAutomaton {
    fn matches(&self, candidate: &str) -> bool {
        candidate.starts_with(&self.prefix)
    }

    fn initial_seek_term(&self) -> Option<String> {
        (!self.prefix.is_empty()).then(|| self.prefix.clone())
    }
}

/// Matches the strings within an edit distance of a pattern that start with
/// its first `prefix_length` characters, and gives their distance.
///
/// The distance is the Levenshtein distance, or with transpositions the
/// optimal string alignment distance, over characters. Once the fixed
/// prefix is equal, the distance of the whole strings is that of the rest.
/// Up to 2 edits and a rest of at most 128 characters, the rest is run
/// through a deterministic Levenshtein automaton of the pattern's rest,
/// built on first use by this automaton or any of its clones and shared by
/// all of them, as Apache Lucene's `FuzzyTermsEnum` runs its
/// `LevenshteinAutomata` (Issue #1946). Otherwise it goes through a dynamic
/// program that allocates nothing per candidate: Lucene refuses more than 2
/// edits, and the automaton of a longer rest takes more time and memory to
/// build than the program needs, since the program rejects most candidates
/// of a long pattern by their length alone.
#[derive(Clone)]
pub struct LevenshteinAutomaton {
    /// The pattern string to match against
    pattern: String,
    /// Precomputed prefix of `pattern` of length `prefix_length`, if any. Stored
    /// to avoid recomputing `pattern.chars().take(prefix_length).collect()` on
    /// every `matches` call — that allocation showed up as a per-term hot
    /// spot (see #530).
    pattern_prefix: Option<String>,
    /// The characters of `pattern` after the fixed prefix.
    suffix: Vec<char>,
    /// Maximum edit distance
    max_edits: u32,
    /// Minimum prefix length that must match exactly
    prefix_length: usize,
    /// Whether to use Damerau-Levenshtein (transpositions count as 1 edit)
    transpositions: bool,
    /// The automaton of `suffix`, up to 2 edits, built on first use. Clones
    /// share the cell, so that one built by any of them serves all: a
    /// query's highlighter clones the automaton for every value it
    /// highlights.
    dfa: Arc<OnceLock<LevenshteinDfa>>,
}

impl fmt::Debug for LevenshteinAutomaton {
    /// The settings, without the characters and the deterministic
    /// automaton they are derived into, which can take thousands of lines.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LevenshteinAutomaton")
            .field("pattern", &self.pattern)
            .field("max_edits", &self.max_edits)
            .field("prefix_length", &self.prefix_length)
            .field("transpositions", &self.transpositions)
            .finish_non_exhaustive()
    }
}

impl LevenshteinAutomaton {
    /// Create a new Levenshtein automaton.
    pub fn new(
        pattern: impl Into<String>,
        max_edits: u32,
        prefix_length: usize,
        transpositions: bool,
    ) -> Self {
        let pattern: String = pattern.into();
        let pattern_prefix = if prefix_length > 0 {
            Some(pattern.chars().take(prefix_length).collect())
        } else {
            None
        };
        let suffix = pattern.chars().skip(prefix_length).collect();
        LevenshteinAutomaton {
            pattern,
            pattern_prefix,
            suffix,
            max_edits,
            prefix_length,
            transpositions,
            dfa: Arc::new(OnceLock::new()),
        }
    }

    /// Get the pattern string.
    pub fn pattern(&self) -> &str {
        &self.pattern
    }

    /// Get the maximum edit distance.
    pub fn max_edits(&self) -> u32 {
        self.max_edits
    }

    /// Get the prefix length.
    pub fn prefix_length(&self) -> usize {
        self.prefix_length
    }

    /// Check if transpositions are enabled.
    pub fn uses_transpositions(&self) -> bool {
        self.transpositions
    }

    /// The edit distance between the pattern and `candidate`.
    ///
    /// # Returns
    ///
    /// `None` if the automaton does not match `candidate`: the distance is
    /// above the maximum, or the required prefix differs.
    pub fn distance(&self, candidate: &str) -> Option<usize> {
        // Check prefix requirement against the precomputed prefix; the
        // distance is then that of the rest.
        let rest = match &self.pattern_prefix {
            Some(prefix) => candidate.strip_prefix(prefix.as_str())?,
            None => candidate,
        };
        if self.uses_dfa() {
            self.dfa().distance(rest.chars())
        } else {
            distance_within(
                &self.suffix,
                rest,
                self.max_edits as usize,
                self.transpositions,
            )
        }
    }

    /// Whether candidates are checked by the deterministic automaton: up to
    /// [`MAX_DFA_EDITS`] edits and [`MAX_DFA_SUFFIX_CHARS`] characters after
    /// the fixed prefix.
    fn uses_dfa(&self) -> bool {
        self.max_edits <= MAX_DFA_EDITS && self.suffix.len() <= MAX_DFA_SUFFIX_CHARS
    }

    /// The automaton of the pattern's rest, built on first use.
    fn dfa(&self) -> &LevenshteinDfa {
        self.dfa
            .get_or_init(|| LevenshteinDfa::new(&self.suffix, self.max_edits, self.transpositions))
    }

    /// Whether `other` shares this automaton's deterministic automaton.
    #[cfg(test)]
    pub(crate) fn shares_dfa_with(&self, other: &LevenshteinAutomaton) -> bool {
        Arc::ptr_eq(&self.dfa, &other.dfa)
    }

    /// Whether the deterministic automaton has been built.
    #[cfg(test)]
    pub(crate) fn has_built_dfa(&self) -> bool {
        self.dfa.get().is_some()
    }
}

impl Automaton for LevenshteinAutomaton {
    fn matches(&self, candidate: &str) -> bool {
        self.distance(candidate).is_some()
    }

    fn initial_seek_term(&self) -> Option<String> {
        self.pattern_prefix.clone()
    }

    /// On the deterministic automaton, a `LevenshteinWalker`; through the
    /// dynamic program, which has no dead state to tell, none.
    fn walker(&self) -> Option<Box<dyn TermWalker + '_>> {
        if !self.uses_dfa() {
            return None;
        }
        Some(Box::new(LevenshteinWalker::new(
            self.dfa(),
            self.pattern_prefix.as_deref().unwrap_or(""),
            self.suffix.len(),
            self.max_edits,
        )))
    }
}

/// The [`TermWalker`] of a [`LevenshteinAutomaton`] on its deterministic
/// automaton (Issue #1946).
///
/// It keeps the automaton's states along the rest (past the fixed prefix)
/// of the term it checked last, at its character boundaries, so that a term
/// that shares a prefix with it runs the automaton from there. A term the
/// automaton dies on is `Dead` up to the end of the character it died on.
struct LevenshteinWalker<'a> {
    /// The automaton of the pattern's rest.
    dfa: &'a LevenshteinDfa,
    /// The fixed prefix, which a match starts with.
    prefix: &'a str,
    /// At each character boundary `r` up to `valid` of the rest of the term
    /// checked last, the state after its first `r` bytes. `states[0]` is the
    /// initial state.
    states: Box<[u32]>,
    /// How many leading bytes of the rest of the term checked last have
    /// their states in `states`; `None` before the first term and after one
    /// without the prefix.
    valid: Option<usize>,
}

impl<'a> LevenshteinWalker<'a> {
    /// A walker over `dfa`, built for a rest of `chars` characters and
    /// `max_edits` edits, after `prefix`.
    fn new(dfa: &'a LevenshteinDfa, prefix: &'a str, chars: usize, max_edits: u32) -> Self {
        // Each character read takes every position of the nondeterministic
        // automaton one step further along the rest or one edit up, so the
        // automaton is dead after `chars + max_edits + 1` characters, which
        // take at most 4 bytes each.
        let mut states = vec![0; 4 * (chars + max_edits as usize + 1) + 1].into_boxed_slice();
        states[0] = dfa.initial();
        LevenshteinWalker {
            dfa,
            prefix,
            states,
            valid: None,
        }
    }

    /// The rest of `candidate` past the fixed prefix, forgetting the states
    /// when it has no fixed prefix.
    #[cold]
    fn enter<'c>(&mut self, candidate: &'c str) -> Option<&'c str> {
        let rest = candidate.strip_prefix(self.prefix);
        if rest.is_none() {
            self.valid = None;
        }
        rest
    }
}

impl TermWalker for LevenshteinWalker<'_> {
    fn check(&mut self, candidate: &str, shared: usize) -> TermCheck {
        let prefix_len = self.prefix.len();
        // The rest, and how far into it the states of the term checked last
        // hold for this one too.
        let (rest, resume) = match (self.valid, candidate.get(prefix_len..)) {
            (Some(valid), Some(rest)) if shared >= prefix_len => {
                let mut resume = (shared - prefix_len).min(valid).min(rest.len());
                // A boundary of this rest is one of the last rest's too, as
                // they share the bytes before it.
                while !rest.is_char_boundary(resume) {
                    resume -= 1;
                }
                (rest, resume)
            }
            _ => match self.enter(candidate) {
                Some(rest) => (rest, 0),
                None => return TermCheck::NoMatch,
            },
        };
        let mut state = self.states[resume];
        for (at, c) in rest[resume..].char_indices() {
            #[cfg(test)]
            test_hooks::record_step();
            state = self.dfa.step(state, c);
            let end = resume + at + c.len_utf8();
            if state == DEAD {
                self.valid = Some(resume + at);
                return TermCheck::Dead(prefix_len + end);
            }
            self.states[end] = state;
        }
        self.valid = Some(rest.len());
        if self.dfa.distance_of(state).is_some() {
            TermCheck::Match
        } else {
            TermCheck::NoMatch
        }
    }
}

/// An automaton backed by a regular expression.
#[derive(Debug, Clone)]
pub struct RegexAutomaton {
    regex: Regex,
    #[allow(dead_code)]
    pattern: String,
    initial_seek_term: Option<String>,
}

impl RegexAutomaton {
    /// Create a new regex automaton.
    pub fn new(pattern: &str) -> Result<Self> {
        let regex = Regex::new(pattern).map_err(|e| {
            crate::error::LaurusError::analysis(format!("Invalid regexp pattern: {e}"))
        })?;

        let initial_seek_term = Self::required_prefix(pattern);

        Ok(RegexAutomaton {
            regex,
            pattern: pattern.to_string(),
            initial_seek_term,
        })
    }

    /// Create from existing compiled regex.
    pub fn from_regex(regex: Regex, pattern: String) -> Self {
        let initial_seek_term = Self::required_prefix(&pattern);
        RegexAutomaton {
            regex,
            pattern,
            initial_seek_term,
        }
    }

    /// The literal prefix of every string `pattern` matches, if it has one.
    ///
    /// It is read off the parsed pattern, since a character after `^` is not
    /// part of every match when it is optional, when the pattern has an
    /// alternative, or when it is an escape (Issue #1740).
    fn required_prefix(pattern: &str) -> Option<String> {
        let hir = regex_syntax::parse(pattern).ok()?;
        // Unless it is anchored, a match may start anywhere in the string.
        if !hir.properties().look_set_prefix().contains(Look::Start) {
            return None;
        }
        let literals = Extractor::new().kind(ExtractKind::Prefix).extract(&hir);
        let prefix = literals.longest_common_prefix()?;
        // The common bytes of two characters may end inside them.
        let prefix = match std::str::from_utf8(prefix) {
            Ok(prefix) => prefix,
            Err(e) => std::str::from_utf8(&prefix[..e.valid_up_to()]).ok()?,
        };
        (!prefix.is_empty()).then(|| prefix.to_string())
    }
}

impl Automaton for RegexAutomaton {
    fn matches(&self, candidate: &str) -> bool {
        self.regex.is_match(candidate)
    }

    fn initial_seek_term(&self) -> Option<String> {
        self.initial_seek_term.clone()
    }
}

/// Counts what the tests cannot see from outside (Issue #1946).
#[cfg(test)]
pub(crate) mod test_hooks {
    use std::cell::Cell;

    thread_local! {
        static STEPS: Cell<usize> = const { Cell::new(0) };
    }

    /// One character a `LevenshteinWalker` ran its automaton over.
    pub(super) fn record_step() {
        STEPS.with(|count| count.set(count.get() + 1));
    }

    /// The characters walkers ran their automata over on this thread since
    /// the last call, which resets the count.
    pub(crate) fn take_steps() -> usize {
        STEPS.with(|count| count.replace(0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexical::index::inverted::core::levenshtein_dfa::Run;

    /// The distance of the whole strings by a plain dynamic program:
    /// Levenshtein, or with `transpositions` optimal string alignment.
    fn reference(a: &str, b: &str, transpositions: bool) -> usize {
        let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
        let mut d = vec![vec![0usize; b.len() + 1]; a.len() + 1];
        for (i, row) in d.iter_mut().enumerate() {
            row[0] = i;
        }
        for (j, cell) in d[0].iter_mut().enumerate() {
            *cell = j;
        }
        for i in 1..=a.len() {
            for j in 1..=b.len() {
                let cost = usize::from(a[i - 1] != b[j - 1]);
                let mut best = (d[i - 1][j] + 1)
                    .min(d[i][j - 1] + 1)
                    .min(d[i - 1][j - 1] + cost);
                if transpositions && i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1]
                {
                    best = best.min(d[i - 2][j - 2] + 1);
                }
                d[i][j] = best;
            }
        }
        d[a.len()][b.len()]
    }

    /// Every string over `alphabet` of length 0 to `max_len`.
    fn strings(alphabet: &[char], max_len: usize) -> Vec<String> {
        let mut all = vec![String::new()];
        let mut last = vec![String::new()];
        for _ in 0..max_len {
            let longer: Vec<String> = last
                .iter()
                .flat_map(|s| alphabet.iter().map(move |c| format!("{s}{c}")))
                .collect();
            all.extend(longer.iter().cloned());
            last = longer;
        }
        all
    }

    /// The distance of every pair of short strings, for fixed prefixes of 0
    /// to 3 characters and 0 to 4 edits: the reference distance of the whole
    /// strings when the prefix is equal and the distance is within the
    /// edits, else none. Up to 2 edits it comes from the deterministic
    /// automaton, above from the dynamic program (Issue #1946).
    #[test]
    fn the_distance_is_that_of_the_whole_strings_through_both_paths() {
        let patterns = strings(&['a', 'b', 'c'], 4);
        let candidates = strings(&['a', 'b', 'c', 'd'], 5);
        let mut checked = 0usize;
        for transpositions in [false, true] {
            for max_edits in 0..=4 {
                for prefix_length in 0..=3 {
                    for pattern in &patterns {
                        let automaton = LevenshteinAutomaton::new(
                            pattern,
                            max_edits,
                            prefix_length,
                            transpositions,
                        );
                        let prefix: String = pattern.chars().take(prefix_length).collect();
                        for candidate in &candidates {
                            let distance = reference(pattern, candidate, transpositions);
                            let expected = (candidate.starts_with(&prefix)
                                && distance <= max_edits as usize)
                                .then_some(distance);
                            assert_eq!(
                                automaton.distance(candidate),
                                expected,
                                "pattern {pattern:?} candidate {candidate:?} max_edits {max_edits} prefix {prefix_length} transpositions {transpositions}"
                            );
                            assert_eq!(automaton.matches(candidate), expected.is_some());
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(checked, 2 * 5 * 4 * 121 * 1365);
    }

    /// A pattern whose rest after the fixed prefix is longer than the limit
    /// is checked by the dynamic program, with no automaton built; at the
    /// limit, the automaton is built.
    #[test]
    fn a_long_pattern_is_checked_without_building_an_automaton() {
        let long: String = "ab".repeat(MAX_DFA_SUFFIX_CHARS / 2) + "c";
        assert_eq!(long.chars().count(), MAX_DFA_SUFFIX_CHARS + 1);
        let mut typo: Vec<char> = long.chars().collect();
        typo.swap(0, 1);
        typo.pop();
        let typo: String = typo.into_iter().collect();
        let expected = reference(&long, &typo, true);
        assert!(expected <= 2, "{expected}");

        let automaton = LevenshteinAutomaton::new(&long, 2, 0, true);
        assert_eq!(automaton.distance(&typo), Some(expected));
        assert!(automaton.dfa.get().is_none());

        // The fixed prefix does not count.
        let automaton = LevenshteinAutomaton::new(&long, 2, 1, true);
        assert_eq!(automaton.distance(&long), Some(0));
        assert!(automaton.dfa.get().is_some());

        let at_limit: String = long.chars().take(MAX_DFA_SUFFIX_CHARS).collect();
        let automaton = LevenshteinAutomaton::new(&at_limit, 2, 0, true);
        assert_eq!(automaton.distance(&at_limit), Some(0));
        assert!(automaton.dfa.get().is_some());
    }

    /// How the walks of [`a_walker_checks_each_term_as_a_fresh_run_does`]
    /// tell a walker what a term shares with the term before it.
    #[derive(Debug, Clone, Copy)]
    enum Shared {
        /// The length of the common prefix.
        Exact,
        /// Nothing.
        Zero,
        /// One byte less, often inside a character.
        OneLess,
        /// Half of it.
        Half,
    }

    /// The length of the common prefix of `a` and `b`, in bytes.
    fn common(a: &str, b: &str) -> usize {
        a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count()
    }

    /// Issue #1946: a walker over the terms in byte order says of each what
    /// a fresh run of the deterministic automaton over it says, however
    /// much of the term before it it is told the term shares (the exact
    /// common prefix, none, one byte less, half, and nonsense on the first
    /// term), whether it is given every term or skips past each `Dead`
    /// prefix as a dictionary walk does, over terms with and without the
    /// fixed prefix and of characters of 1 to 3 bytes; and every term that
    /// starts with a `Dead` prefix is rejected.
    #[test]
    fn a_walker_checks_each_term_as_a_fresh_run_does() {
        let mut terms = strings(&['a', 'b', 'é', 'ê', '日'], 4);
        terms.sort();
        let mut checked = 0usize;
        for pattern in ["", "a", "ab", "éa", "a日b", "abéb"] {
            for max_edits in 0..=2 {
                for prefix_length in 0..=2 {
                    for transpositions in [false, true] {
                        let automaton = LevenshteinAutomaton::new(
                            pattern,
                            max_edits,
                            prefix_length,
                            transpositions,
                        );
                        let prefix: String = pattern.chars().take(prefix_length).collect();
                        let fresh = |term: &str| match term.strip_prefix(prefix.as_str()) {
                            None => TermCheck::NoMatch,
                            Some(rest) => match automaton.dfa().run(rest) {
                                Run::Within(_) => TermCheck::Match,
                                Run::TooFar => TermCheck::NoMatch,
                                Run::Dead(len) => TermCheck::Dead(prefix.len() + len),
                            },
                        };
                        // Matches by the plain dynamic program, independent of the
                        // automaton.
                        let matches = |term: &str| {
                            term.starts_with(prefix.as_str())
                                && reference(pattern, term, transpositions) <= max_edits as usize
                        };
                        let expected: Vec<TermCheck> = terms.iter().map(|t| fresh(t)).collect();
                        for (term, check) in terms.iter().zip(&expected) {
                            assert_eq!(
                                *check == TermCheck::Match,
                                matches(term),
                                "{pattern:?} {max_edits} {prefix_length} {transpositions}: {term:?}"
                            );
                            if let TermCheck::Dead(len) = *check {
                                let dead = &term.as_bytes()[..len];
                                for other in terms.iter().filter(|t| t.as_bytes().starts_with(dead))
                                {
                                    assert!(
                                        !matches(other),
                                        "{pattern:?} {max_edits} {prefix_length} {transpositions}: {term:?} is dead after {len} bytes, {other:?} matches"
                                    );
                                }
                            }
                        }
                        for shared in [Shared::Exact, Shared::Zero, Shared::OneLess, Shared::Half] {
                            for skip in [false, true] {
                                let context = format!(
                                    "{pattern:?} {max_edits} {prefix_length} {transpositions}, {shared:?}, skip {skip}"
                                );
                                let mut walker = automaton.walker().expect("a walker");
                                let mut previous: Option<&str> = None;
                                let mut at = 0;
                                while at < terms.len() {
                                    let term = terms[at].as_str();
                                    let told = match previous {
                                        None => 12_345,
                                        Some(previous) => {
                                            let exact = common(previous, term);
                                            match shared {
                                                Shared::Exact => exact,
                                                Shared::Zero => 0,
                                                Shared::OneLess => exact.saturating_sub(1),
                                                Shared::Half => exact / 2,
                                            }
                                        }
                                    };
                                    let check = walker.check(term, told);
                                    assert_eq!(check, expected[at], "{context}: {term:?}");
                                    checked += 1;
                                    previous = Some(term);
                                    at = match check {
                                        TermCheck::Dead(len) if skip => {
                                            let dead = &term.as_bytes()[..len];
                                            terms.partition_point(|t| {
                                                t.as_str() <= term || t.as_bytes().starts_with(dead)
                                            })
                                        }
                                        _ => at + 1,
                                    };
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 100_000, "{checked}");
    }

    /// Issue #1946: a walker keeps a state at the end of each character of
    /// up to 4 bytes, for terms that stay within the distance for as many
    /// characters as the automaton allows: the pattern's and its edits'.
    #[test]
    fn a_walker_keeps_the_states_of_four_byte_characters() {
        let mut terms = strings(&['\u{1d51e}', '\u{1d51f}', 'a'], 5);
        terms.sort();
        let pattern = "\u{1d51e}\u{1d51f}";
        for max_edits in 0..=2 {
            for transpositions in [false, true] {
                let automaton = LevenshteinAutomaton::new(pattern, max_edits, 0, transpositions);
                let mut walker = automaton.walker().expect("a walker");
                let mut previous = "";
                let mut longest = 0;
                for term in &terms {
                    let distance = reference(pattern, term, transpositions);
                    let check = walker.check(term, common(previous, term));
                    assert_eq!(
                        check == TermCheck::Match,
                        distance <= max_edits as usize,
                        "{max_edits} {transpositions}: {term:?}"
                    );
                    if check == TermCheck::Match {
                        longest = longest.max(term.chars().count());
                    }
                    previous = term;
                }
                // A match of the pattern's 2 characters and every edit an
                // insertion: the walker kept that many 4-byte states.
                assert_eq!(
                    longest,
                    2 + max_edits as usize,
                    "{max_edits} {transpositions}"
                );
            }
        }
    }

    /// Issue #1946: the dynamic program, above 2 edits or past 128
    /// characters after the fixed prefix, has no dead state to tell, so
    /// there is no walker, and asking for one builds no automaton.
    #[test]
    fn the_dynamic_program_has_no_walker() {
        let long = "a".repeat(MAX_DFA_SUFFIX_CHARS + 1);
        for automaton in [
            LevenshteinAutomaton::new("abcd", 3, 0, true),
            LevenshteinAutomaton::new(long.as_str(), 1, 0, true),
        ] {
            assert!(automaton.walker().is_none());
            assert!(!automaton.has_built_dfa());
        }
        let automaton = LevenshteinAutomaton::new(long.as_str(), 1, 1, true);
        assert!(automaton.walker().is_some());
    }

    /// Clones share the deterministic automaton, whichever of them builds
    /// it and whether it was built before or after the clone.
    #[test]
    fn clones_share_the_automaton_whichever_builds_it() {
        let automaton = LevenshteinAutomaton::new("hello", 2, 0, true);
        let before = automaton.clone();
        assert!(!automaton.has_built_dfa());
        assert_eq!(before.distance("helo"), Some(1));
        assert!(automaton.has_built_dfa());
        let after = automaton.clone();
        assert!(automaton.shares_dfa_with(&before));
        assert!(automaton.shares_dfa_with(&after));
        assert_eq!(after.distance("hallo"), Some(1));

        // A new automaton of the same settings has its own.
        let other = LevenshteinAutomaton::new("hello", 2, 0, true);
        assert!(!automaton.shares_dfa_with(&other));
        assert!(!other.has_built_dfa());
    }

    /// A fixed prefix of multibyte characters is compared by characters,
    /// through both paths.
    #[test]
    fn a_multibyte_prefix_is_compared_by_characters() {
        for max_edits in [1, 3] {
            let automaton = LevenshteinAutomaton::new("übermäßig", max_edits, 2, true);
            assert_eq!(automaton.distance("übermäßig"), Some(0));
            assert_eq!(automaton.distance("übermäsig"), Some(1));
            assert_eq!(automaton.distance("übremäßig"), Some(1));
            assert_eq!(automaton.distance("ub"), None);
            // Within the distance, but the prefix differs.
            assert_eq!(automaton.distance("ubermäßig"), None);
            // The prefix is equal, the rest too far.
            assert_eq!(automaton.distance("übär"), None);
        }
    }

    #[test]
    fn test_levenshtein_automaton() {
        let automaton = LevenshteinAutomaton::new("hello", 1, 0, true);

        assert!(automaton.matches("hello")); // exact match
        assert!(automaton.matches("helo")); // 1 deletion
        assert!(automaton.matches("hallo")); // 1 substitution
        assert!(automaton.matches("helllo")); // 1 insertion
        assert!(automaton.matches("ehllo")); // 1 transposition

        assert!(!automaton.matches("world")); // too different
        assert!(!automaton.matches("hi")); // too different (2 edits)
    }

    /// The distance is that of the edits, within the maximum, and of the
    /// strings with the required prefix only (Issue #1740).
    #[test]
    fn a_levenshtein_automaton_tells_the_distance() {
        for (prefix_length, transpositions, candidate, expected) in [
            (0, true, "hello", Some(0)),
            (0, true, "hallo", Some(1)),
            (0, true, "ehllo", Some(1)),
            (0, false, "ehllo", Some(2)),
            (0, true, "hxllx", Some(2)),
            (0, true, "xxllx", None),
            (2, true, "hello", Some(0)),
            (2, true, "hello!", Some(1)),
            (2, true, "hallo", None),
            (2, true, "", None),
        ] {
            let automaton = LevenshteinAutomaton::new("hello", 2, prefix_length, transpositions);
            assert_eq!(
                automaton.distance(candidate),
                expected,
                "{candidate}, prefix {prefix_length}, transpositions {transpositions}"
            );
            assert_eq!(automaton.matches(candidate), expected.is_some());
        }
    }

    /// The prefix is one that every match starts with (Issue #1740).
    #[test]
    fn a_regexps_prefix_is_that_of_every_match() {
        for (pattern, expected) in [
            ("^abc.*", Some("abc")),
            (r"^abc\.def", Some("abc.def")),
            (r"\Aabc", Some("abc")),
            ("^a(b|c)", Some("a")),
            ("^(?:ab|ac).*", Some("a")),
            ("^(?:ab|cd)", None),
            ("^abc?$", Some("ab")),
            ("^ab*c", Some("a")),
            ("^ab{0,1}c", Some("a")),
            ("^ab+c", Some("ab")),
            ("^a{3}b", Some("aaab")),
            ("^x|z$", None),
            ("^ab|^ac", Some("a")),
            ("^ab|^cd", None),
            (r"^\d+$", None),
            (r"^a\d", Some("a")),
            (r"^a\x62c", Some("abc")),
            ("^[a-c]", None),
            ("^[a]b", Some("ab")),
            (".*abc", None),
            ("abc", None),
            ("^", None),
            ("^$", None),
            ("", None),
            ("(^a)?b", None),
            ("(?i)^ab", None),
            ("(?m)^ab", None),
            ("^über", Some("über")),
            // The two share their first byte only.
            ("^(?:ü|é)a", None),
            ("^x(?:ü|é)a", Some("x")),
        ] {
            let automaton = RegexAutomaton::new(pattern).unwrap();
            assert_eq!(
                automaton.initial_seek_term().as_deref(),
                expected,
                "{pattern}"
            );
        }
    }

    #[test]
    fn a_prefix_automaton_matches_the_strings_with_its_prefix() {
        let automaton = PrefixAutomaton::new("he");
        assert!(automaton.matches("he"));
        assert!(automaton.matches("hello"));
        assert!(!automaton.matches("h"));
        assert!(!automaton.matches("the"));
        assert_eq!(automaton.initial_seek_term().as_deref(), Some("he"));
        let automaton = PrefixAutomaton::new("");
        assert!(automaton.matches(""));
        assert!(automaton.matches("hello"));
        assert_eq!(automaton.initial_seek_term(), None);
    }

    #[test]
    fn test_prefix_constraint() {
        let automaton = LevenshteinAutomaton::new("hello", 2, 2, true);

        assert!(automaton.matches("hello")); // exact match
        assert!(automaton.matches("heLLo")); // 2 edits, prefix "he" matches

        assert!(!automaton.matches("xello")); // prefix doesn't match
        assert!(!automaton.matches("world")); // prefix doesn't match
    }
}
