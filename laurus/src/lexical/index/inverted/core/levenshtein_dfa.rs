//! A deterministic Levenshtein automaton for one word (Issue #1946).
//!
//! [`LevenshteinDfa`] decides, character by character, whether a candidate
//! is within `max_edits` (at most [`MAX_DFA_EDITS`]) of a word, and at what
//! exact distance, with no allocation and no dynamic program per candidate.
//! It follows the design of Apache Lucene's `LevenshteinAutomata`: an
//! automaton over code points, built once per query word, whose states say
//! how far the candidate read so far can still be from the word. Lucene
//! reads its transitions from precomputed parametric tables; this one is
//! built per word by determinizing the nondeterministic automaton (subset
//! construction), which needs no tables.
//!
//! The distance is the Levenshtein distance, or, with transpositions, the
//! optimal string alignment distance (a swap of two adjacent characters is
//! one edit, and swapped characters are not edited again), over Unicode
//! scalar values: the distances of
//! [`levenshtein_distance_threshold`](crate::util::levenshtein::levenshtein_distance_threshold)
//! and
//! [`damerau_levenshtein_distance_threshold`](crate::util::levenshtein::damerau_levenshtein_distance_threshold).

use std::collections::HashMap;

/// The most edits a [`LevenshteinDfa`] is built for. Lucene's limit too
/// (`LevenshteinAutomata.MAXIMUM_SUPPORTED_DISTANCE`): beyond it, the
/// automaton grows quickly and a dynamic program is used instead.
pub(crate) const MAX_DFA_EDITS: u32 = 2;

/// The state with no position left: no continuation of the candidate is
/// within the distance.
pub(crate) const DEAD: u32 = 0;

/// The distance of a state that does not accept at the end of a candidate.
const NO_DISTANCE: u8 = u8::MAX;

/// A position of the nondeterministic automaton.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Position {
    /// `i` characters of the word matched against the candidate so far,
    /// with `e` edits.
    At { i: u32, e: u8 },
    /// Halfway through a transposition at `i`: the candidate's last
    /// character was `word[i + 1]`, and `word[i]` must come next. `e`
    /// already counts the swap.
    Swap { i: u32, e: u8 },
}

/// A deterministic automaton accepting the strings within an edit distance
/// of a word, and giving their exact distance (see the [module
/// documentation](self)).
///
/// A state's positions lie within `max_edits` of the number of characters
/// read, so only the word's characters around them (at most
/// `2 * max_edits + 2`) move it differently from any other character, as in
/// Lucene's characteristic vectors. Each state keeps an arc for each of
/// those and one for every other character, so the automaton grows with the
/// word's length alone, not with how many distinct characters it has.
#[derive(Debug)]
pub(crate) struct LevenshteinDfa {
    /// The states, the dead one first.
    states: Vec<State>,
    /// The states' arcs on the word's characters, each state's together.
    arcs: Vec<(char, u32)>,
    /// The state before any character.
    initial: u32,
}

/// A state of a [`LevenshteinDfa`].
#[derive(Debug, Clone, Copy)]
struct State {
    /// The first of the state's arcs in [`LevenshteinDfa::arcs`].
    start: u32,
    /// The number of the state's arcs.
    len: u32,
    /// The next state on a character with no arc.
    other: u32,
    /// The distance of a candidate that ends here, or [`NO_DISTANCE`].
    distance: u8,
}

impl LevenshteinDfa {
    /// Builds the automaton for `word` and `max_edits`.
    ///
    /// # Arguments
    ///
    /// * `word` - The word's characters.
    /// * `max_edits` - The most edits, at most [`MAX_DFA_EDITS`].
    /// * `transpositions` - Whether a swap of two adjacent characters is one
    ///   edit (optimal string alignment) rather than two.
    ///
    /// # Panics
    ///
    /// Panics if `max_edits` is above [`MAX_DFA_EDITS`] or `word` has more
    /// than `u32::MAX` characters; callers check both.
    pub(crate) fn new(word: &[char], max_edits: u32, transpositions: bool) -> Self {
        assert!(
            max_edits <= MAX_DFA_EDITS,
            "max_edits {max_edits} above the DFA's limit"
        );
        let len = u32::try_from(word.len()).expect("a word of at most u32::MAX characters");
        let builder = Builder {
            word,
            len,
            max_edits: max_edits as u8,
            transpositions,
        };

        // State 0 is the dead state, the empty set.
        let mut sets: Vec<Vec<Position>> = vec![Vec::new()];
        let mut ids: HashMap<Vec<Position>, u32> = HashMap::from([(Vec::new(), DEAD)]);
        let start = builder.closure(vec![Position::At { i: 0, e: 0 }]);
        let initial = Self::intern(&mut sets, &mut ids, start);

        let mut states: Vec<State> = Vec::new();
        let mut arcs: Vec<(char, u32)> = Vec::new();
        let mut chars = Vec::new();
        let mut next = Vec::new();
        let mut state = 0;
        while state < sets.len() {
            builder.step(&sets[state], None, &mut next);
            let other = Self::intern(
                &mut sets,
                &mut ids,
                builder.closure(std::mem::take(&mut next)),
            );
            builder.moving_chars(&sets[state], &mut chars);
            let start = u32::try_from(arcs.len()).expect("fewer than u32::MAX arcs");
            for &c in &chars {
                builder.step(&sets[state], Some(c), &mut next);
                let target = Self::intern(
                    &mut sets,
                    &mut ids,
                    builder.closure(std::mem::take(&mut next)),
                );
                arcs.push((c, target));
            }
            let distance = sets[state]
                .iter()
                .filter_map(|position| match *position {
                    Position::At { i, e } if i == len => Some(e),
                    _ => None,
                })
                .min()
                .unwrap_or(NO_DISTANCE);
            states.push(State {
                start,
                len: u32::try_from(arcs.len()).expect("fewer than u32::MAX arcs") - start,
                other,
                distance,
            });
            state += 1;
        }

        LevenshteinDfa {
            states,
            arcs,
            initial,
        }
    }

    /// The number of the state for `set`, numbering it if it is new.
    fn intern(
        sets: &mut Vec<Vec<Position>>,
        ids: &mut HashMap<Vec<Position>, u32>,
        set: Vec<Position>,
    ) -> u32 {
        if let Some(&id) = ids.get(&set) {
            return id;
        }
        let id = u32::try_from(sets.len()).expect("fewer than u32::MAX states");
        ids.insert(set.clone(), id);
        sets.push(set);
        id
    }

    /// The number of states, the dead one included.
    #[cfg(test)]
    pub(crate) fn num_states(&self) -> usize {
        self.states.len()
    }

    /// The most arcs of any state.
    #[cfg(test)]
    pub(crate) fn max_arcs_per_state(&self) -> usize {
        self.states
            .iter()
            .map(|state| state.len as usize)
            .max()
            .unwrap_or(0)
    }

    /// The distance from the word to the string of `chars`, if it is within
    /// the automaton's `max_edits`.
    ///
    /// # Arguments
    ///
    /// * `chars` - The candidate's characters.
    ///
    /// # Returns
    ///
    /// The exact distance, or `None` if it is above `max_edits`.
    pub(crate) fn distance(&self, chars: impl Iterator<Item = char>) -> Option<usize> {
        let mut state = self.initial();
        for c in chars {
            state = self.step(state, c);
            if state == DEAD {
                return None;
            }
        }
        self.distance_of(state)
    }

    /// The state before any character.
    #[inline]
    pub(crate) fn initial(&self) -> u32 {
        self.initial
    }

    /// The state `state` moves to on `c`: [`DEAD`] when no continuation is
    /// within the distance any more (Issue #1946).
    #[inline]
    pub(crate) fn step(&self, state: u32, c: char) -> u32 {
        let state = &self.states[state as usize];
        let start = state.start as usize;
        self.arcs[start..start + state.len as usize]
            .iter()
            .find(|&&(ch, _)| ch == c)
            .map_or(state.other, |&(_, next)| next)
    }

    /// The distance of a candidate that ends in `state`, if it is within
    /// the distance.
    #[inline]
    pub(crate) fn distance_of(&self, state: u32) -> Option<usize> {
        match self.states[state as usize].distance {
            NO_DISTANCE => None,
            distance => Some(distance as usize),
        }
    }

    /// Runs `candidate` through the automaton from its start: the reference
    /// the walker of a [`LevenshteinAutomaton`] is checked against.
    ///
    /// [`LevenshteinAutomaton`]: super::automaton::LevenshteinAutomaton
    #[cfg(test)]
    pub(crate) fn run(&self, candidate: &str) -> Run {
        let mut state = self.initial();
        for (at, c) in candidate.char_indices() {
            state = self.step(state, c);
            if state == DEAD {
                return Run::Dead(at + c.len_utf8());
            }
        }
        match self.distance_of(state) {
            Some(distance) => Run::Within(distance),
            None => Run::TooFar,
        }
    }
}

/// Where a candidate leaves a [`LevenshteinDfa`] run from its start.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Run {
    /// Within the distance, at this distance.
    Within(usize),
    /// Read to its end, too far.
    TooFar,
    /// Dead after this many bytes: every string that starts with them is too
    /// far.
    Dead(usize),
}

/// The word and settings the subset construction works on.
struct Builder<'a> {
    word: &'a [char],
    len: u32,
    max_edits: u8,
    transpositions: bool,
}

impl Builder<'_> {
    /// The word's character at `i`, if it has one.
    fn at(&self, i: u32) -> Option<char> {
        self.word.get(i as usize).copied()
    }

    /// Puts in `out` the characters on which `set` moves differently from
    /// a character the word does not have, sorted, without duplicates: the
    /// word's characters that [`step`](Self::step) compares with a
    /// position's.
    ///
    /// A swap's characters are listed although other positions of a closed
    /// set already have them (the deletion's `At { i + 1, e + 1 }` has the
    /// first, the insertion's `At { i, e }` the second), so that the list is
    /// plainly that of `step`'s comparisons.
    fn moving_chars(&self, set: &[Position], out: &mut Vec<char>) {
        out.clear();
        for &position in set {
            match position {
                Position::At { i, e } => {
                    out.extend(self.at(i));
                    if self.transpositions && e < self.max_edits {
                        out.extend(self.at(i + 1));
                    }
                }
                Position::Swap { i, .. } => out.extend(self.at(i)),
            }
        }
        out.sort_unstable();
        out.dedup();
    }

    /// Puts in `out` the positions `set` moves to on `c` (`None`: a
    /// character the word does not have).
    fn step(&self, set: &[Position], c: Option<char>, out: &mut Vec<Position>) {
        out.clear();
        let is = |i: u32| c.is_some() && self.at(i) == c;
        for &position in set {
            match position {
                Position::At { i, e } => {
                    if is(i) {
                        out.push(Position::At { i: i + 1, e });
                    }
                    if e < self.max_edits {
                        // A substitution of the word's character.
                        if i < self.len {
                            out.push(Position::At { i: i + 1, e: e + 1 });
                        }
                        // An insertion of the candidate's character.
                        out.push(Position::At { i, e: e + 1 });
                        // The first half of a swap: the candidate has the
                        // word's next character first. A swap of two equal
                        // characters changes nothing, and two matches cost
                        // less.
                        if self.transpositions
                            && i + 1 < self.len
                            && is(i + 1)
                            && self.at(i) != self.at(i + 1)
                        {
                            out.push(Position::Swap { i, e: e + 1 });
                        }
                    }
                }
                Position::Swap { i, e } => {
                    if is(i) {
                        out.push(Position::At { i: i + 2, e });
                    }
                }
            }
        }
    }

    /// `set` with every position a deletion reaches (a character of the
    /// word the candidate lacks), sorted, without duplicates.
    fn closure(&self, mut set: Vec<Position>) -> Vec<Position> {
        let mut index = 0;
        while index < set.len() {
            if let Position::At { i, e } = set[index]
                && i < self.len
                && e < self.max_edits
            {
                set.push(Position::At { i: i + 1, e: e + 1 });
            }
            index += 1;
        }
        set.sort_unstable();
        set.dedup();
        set
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The distance by a plain dynamic program over the whole matrix, the
    /// reference the automaton is checked against: Levenshtein, or with
    /// `transpositions` optimal string alignment, with a swap of two equal
    /// characters no cheaper than two matches.
    fn reference(a: &[char], b: &[char], transpositions: bool) -> usize {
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
    fn strings(alphabet: &[char], max_len: usize) -> Vec<Vec<char>> {
        let mut all = vec![Vec::new()];
        let mut last = vec![Vec::new()];
        for _ in 0..max_len {
            let mut longer = Vec::new();
            for s in &last {
                for &c in alphabet {
                    let mut t = s.clone();
                    t.push(c);
                    longer.push(t);
                }
            }
            all.extend(longer.iter().cloned());
            last = longer;
        }
        all
    }

    /// The automaton gives the reference distance, or none above
    /// `max_edits`, for every word of up to 5 characters over a 3-letter
    /// alphabet against every candidate of up to 6, with and without
    /// transpositions. The candidates include a letter the words lack.
    #[test]
    fn the_automaton_gives_the_distance_of_every_short_string() {
        let words = strings(&['a', 'b', 'c'], 5);
        let candidates = strings(&['a', 'b', 'c', 'd'], 6);
        let mut checked = 0usize;
        for transpositions in [false, true] {
            for max_edits in 0..=MAX_DFA_EDITS {
                for word in &words {
                    let dfa = LevenshteinDfa::new(word, max_edits, transpositions);
                    for candidate in &candidates {
                        let expected = reference(word, candidate, transpositions);
                        let expected = (expected <= max_edits as usize).then_some(expected);
                        assert_eq!(
                            dfa.distance(candidate.iter().copied()),
                            expected,
                            "word {word:?} candidate {candidate:?} max_edits {max_edits} transpositions {transpositions}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 2 * 3 * 364 * 5461);
    }

    /// The same for words and candidates of characters of 2, 3 and 4 bytes,
    /// drawn from a fixed seed.
    #[test]
    fn the_automaton_gives_the_distance_of_multibyte_strings() {
        let alphabet = ['é', 'ß', 'あ', 'ア', '漢', '😀', '𝄞', 'z'];
        let mut state: u64 = 0x5DEE_CE66_D1CE_4E5B;
        let mut next = |bound: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as usize) % bound
        };
        for _ in 0..3_000 {
            let word: Vec<char> = (0..next(9))
                .map(|_| alphabet[next(alphabet.len())])
                .collect();
            let mut candidate = word.clone();
            for _ in 0..next(4) {
                match next(4) {
                    0 if !candidate.is_empty() => {
                        let at = next(candidate.len());
                        candidate.remove(at);
                    }
                    1 => {
                        let at = next(candidate.len() + 1);
                        candidate.insert(at, alphabet[next(alphabet.len())]);
                    }
                    2 if candidate.len() > 1 => {
                        let at = next(candidate.len() - 1);
                        candidate.swap(at, at + 1);
                    }
                    _ if !candidate.is_empty() => {
                        let at = next(candidate.len());
                        candidate[at] = alphabet[next(alphabet.len())];
                    }
                    _ => {}
                }
            }
            for transpositions in [false, true] {
                for max_edits in 0..=MAX_DFA_EDITS {
                    let dfa = LevenshteinDfa::new(&word, max_edits, transpositions);
                    let expected = reference(&word, &candidate, transpositions);
                    let expected = (expected <= max_edits as usize).then_some(expected);
                    assert_eq!(
                        dfa.distance(candidate.iter().copied()),
                        expected,
                        "word {word:?} candidate {candidate:?}"
                    );
                }
            }
        }
    }

    /// The automaton grows with the word's length alone, even for a word of
    /// distinct characters (a query's word can be any string): every state
    /// has at most `2 * max_edits + 2` arcs, and twice the word has about
    /// twice the states.
    #[test]
    fn the_automaton_grows_with_the_words_length_alone() {
        let word = |n: u32| -> Vec<char> {
            (0..n)
                .map(|k| char::from_u32(0x4E00 + k).unwrap())
                .collect()
        };
        for transpositions in [false, true] {
            let (short, long) = (word(200), word(400));
            let short_dfa = LevenshteinDfa::new(&short, MAX_DFA_EDITS, transpositions);
            let long_dfa = LevenshteinDfa::new(&long, MAX_DFA_EDITS, transpositions);
            let most_arcs = 2 * MAX_DFA_EDITS as usize + 2;
            for dfa in [&short_dfa, &long_dfa] {
                assert!(
                    dfa.max_arcs_per_state() <= most_arcs,
                    "{} arcs on a state",
                    dfa.max_arcs_per_state()
                );
            }
            assert!(
                long_dfa.num_states() * 10 <= short_dfa.num_states() * 21,
                "{} states for 400 characters, {} for 200",
                long_dfa.num_states(),
                short_dfa.num_states()
            );
            // A swap and a deletion: two edits with transpositions, three
            // without.
            let mut typo = long.clone();
            typo.swap(10, 11);
            typo.remove(200);
            assert_eq!(
                long_dfa.distance(typo.iter().copied()),
                transpositions.then_some(2)
            );
        }

        // Repeated characters make more sets of positions (they are not
        // reduced by subsumption), but still a bounded number per character:
        // at most about 21 at 2 edits, for "ab" repeated.
        for word in ["ab".repeat(64), "abc".repeat(43), "aabb".repeat(32)] {
            let word: Vec<char> = word.chars().collect();
            for transpositions in [false, true] {
                let dfa = LevenshteinDfa::new(&word, MAX_DFA_EDITS, transpositions);
                assert!(
                    dfa.num_states() <= 24 * word.len(),
                    "{} states for {} characters",
                    dfa.num_states(),
                    word.len()
                );
            }
        }

        let word: Vec<char> = "internationalization".chars().collect();
        let dfa = LevenshteinDfa::new(&word, 2, true);
        assert_eq!(dfa.distance("internationalisation".chars()), Some(1));
        assert_eq!(dfa.distance("intrenationalization".chars()), Some(1));
        assert_eq!(dfa.distance("international".chars()), None);
    }
}
