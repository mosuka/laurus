//! The pieces of a search's spell correction (Issue #1960, first a wrapper
//! on [`LexicalStore`](crate::lexical::store::LexicalStore), Issue #598): the
//! suggestions for the tokens of a query, all from one reader, and the
//! collations to try, the query with its tokens replaced by their
//! suggestions, best first, in the shape of Solr's spell-check component
//! (Issue #1991).
//!
//! [`Engine::search`](crate::Engine::search) runs the correction when a
//! request asks for it (see
//! [`SpellCorrection`](crate::engine::spell_correction::SpellCorrection)).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::lexical::LexicalIndexReader;
use crate::lexical::query::parser::{SpellingToken, reads_as_plain_term};
use crate::spelling::phrase::{
    Choice, ChoiceCombination, ChoiceSearch, LanguageModel, MAX_STEPS, TermFrequencies,
};
use crate::spelling::word_break_spell_checker::WordBreakSpellChecker;
use crate::spelling::{DirectSpellChecker, StringDistance, SuggestMode, SuggestWord};

/// The suggestions for one token of a text: a query, as Solr reports them
/// per token, or the text of an [`Engine::suggest`] request, as
/// Elasticsearch's term suggester reports them.
///
/// [`Engine::suggest`]: crate::Engine::suggest
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TermSuggestions {
    /// The field whose terms the token was checked against.
    pub field: String,
    /// The token, as analyzed.
    pub token: String,
    /// The byte offset in the text where the token starts, in UTF-8, as
    /// the analyzer gives it
    /// ([`Token::start_offset`](crate::analysis::token::Token::start_offset)).
    /// Past a char filter that changes the text's length, it need not fall
    /// on a character boundary.
    pub start_offset: usize,
    /// The byte offset in the text where the token ends, likewise.
    pub end_offset: usize,
    /// The suggested words, best first; none if the token needs no
    /// correction or has none. In a search's spell correction in
    /// [`SuggestMode::Always`], a token the index holds is its own first
    /// word, as in Solr; [`Engine::suggest`](crate::Engine::suggest) never
    /// suggests the token itself.
    pub words: Vec<SuggestWord>,
}

/// A word a collation put in place of a token of the query string (Issue
/// #1991), as Solr's `misspellingsAndCorrections` reports it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Correction {
    /// The token, as analyzed.
    pub token: String,
    /// The byte offset in the query string where the token starts, in
    /// UTF-8, as in [`TermSuggestions::start_offset`].
    pub start_offset: usize,
    /// The byte offset in the query string where the token ends.
    pub end_offset: usize,
    /// The suggestion put in its place.
    pub word: String,
}

/// Whether a search's spell correction also splits words and joins
/// adjacent words (Issue #1998), as Solr's `WordBreakSolrSpellChecker` with
/// `breakWords` and `combineWords`. Both are off by default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct WordBreaks {
    /// Suggest splitting a word into two terms of its field.
    pub(crate) break_words: bool,
    /// Suggest joining two adjacent words into one term of their field.
    pub(crate) combine_words: bool,
}

/// The suggestions for each of `tokens`, from `reader`, and then the
/// combinations of adjacent tokens, when `word_breaks` asks for them.
///
/// In [`SuggestMode::Always`], a token that the index holds is its own
/// first suggestion, as Solr's `DirectSolrSpellChecker` makes it with
/// `spellcheck.alternativeTermCount`, so that the collation keeps a
/// correctly spelled word. Its score is 1, a word's score against itself
/// (Solr leaves it unset).
///
/// With [`WordBreaks::break_words`], a token's splits are put among its
/// suggestions one by one after each of the checker's, as Solr's
/// `ConjunctionSolrSpellChecker` interleaves two dictionaries, up to
/// `num_sug` (and the token itself in `Always`): each is the two parts with
/// a space between them, with the larger of their document frequencies and
/// the checker's string distance from the token as its score. With
/// [`WordBreaks::combine_words`], each pair of adjacent tokens that joins
/// into a term of their field is a [`TermSuggestions`] of its own after the
/// tokens', up to `num_sug` for the whole query (Solr's `spellcheck.count`):
/// its token is the two tokens with a space between them, its offsets span
/// them, and its one suggestion is the joined word. Only the tokens the
/// parser marks joinable are joined ([`SpellingToken::joins_previous`]).
///
/// # Arguments
///
/// * `reader` - The reader the tokens are checked against, one for all of
///   them so that they see one snapshot.
/// * `checker` - The checker, which does not lowercase the analyzed tokens.
/// * `num_sug` - The most suggestions per token.
/// * `mode` - When a token gets suggestions.
/// * `word_breaks` - Whether words are also split and joined.
/// * `readings` - With the channel score of a word kept as written, also
///   suggest for each token with a reading the terms that read as it does
///   (Issue #2019); `None` suggests none.
/// * `tokens` - The query's tokens, with their fields.
/// * `check` - Called before each token, to stop at an interrupt.
///
/// # Errors
///
/// Returns an error if reading the terms fails, or what `check` returns.
#[allow(clippy::too_many_arguments)]
pub(crate) fn suggest_tokens(
    reader: &dyn LexicalIndexReader,
    checker: &DirectSpellChecker,
    num_sug: usize,
    mode: SuggestMode,
    word_breaks: WordBreaks,
    readings: Option<f32>,
    tokens: &[SpellingToken],
    check: impl Fn() -> Result<()>,
) -> Result<Vec<TermSuggestions>> {
    let distance = checker.string_distance();
    let mut suggestions = tokens
        .iter()
        .map(|token| {
            check()?;
            let mut words =
                checker.suggest_similar(reader, &token.field, &token.text, num_sug, mode)?;
            let mut most = num_sug;
            if mode == SuggestMode::Always {
                let freq = reader.term_doc_freq(&token.field, &token.text)?;
                if freq > 0 && !words.iter().any(|word| word.string == token.text) {
                    let own = SuggestWord {
                        string: token.text.clone(),
                        score: 1.0,
                        freq,
                    };
                    words.insert(0, own);
                    most += 1;
                }
            }
            if word_breaks.break_words {
                let breaks = WordBreakSpellChecker
                    .suggest_word_breaks(reader, &token.field, &token.text, num_sug, mode)?
                    .into_iter()
                    .map(|split| {
                        let string = split.words();
                        SuggestWord {
                            score: distance.score(&token.text, &string),
                            freq: split.freq(),
                            string,
                        }
                    })
                    .collect();
                words = interleave(words, breaks, most);
            }
            // The terms that read as the token does (Issue #2019), whatever
            // `mode` says and past `num_sug`, each with the channel score of
            // a word kept as written; a term already suggested keeps the
            // higher score.
            if let (Some(score), Some(reading)) = (readings, token.reading.as_deref()) {
                for read in reader.terms_read_as(&token.field, reading)? {
                    if read.term == token.text {
                        continue;
                    }
                    match words.iter_mut().find(|word| word.string == read.term) {
                        Some(word) => word.score = word.score.max(score),
                        None => words.push(SuggestWord {
                            string: read.term,
                            score,
                            freq: read.doc_freq,
                        }),
                    }
                }
            }
            Ok(TermSuggestions {
                field: token.field.clone(),
                token: token.text.clone(),
                start_offset: token.start,
                end_offset: token.end,
                words,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    if word_breaks.combine_words {
        check()?;
        suggestions.extend(combinations(reader, num_sug, mode, distance, tokens)?);
    }
    Ok(suggestions)
}

/// `first` and `second` taken one by one in turn, `first` first, up to
/// `most`; a word already taken is left out.
fn interleave(first: Vec<SuggestWord>, second: Vec<SuggestWord>, most: usize) -> Vec<SuggestWord> {
    let mut words: Vec<SuggestWord> = Vec::with_capacity(most);
    let (mut first, mut second) = (first.into_iter().fuse(), second.into_iter().fuse());
    while words.len() < most {
        let (a, b) = (first.next(), second.next());
        if a.is_none() && b.is_none() {
            break;
        }
        for word in [a, b].into_iter().flatten() {
            if words.len() < most && !words.iter().any(|w| w.string == word.string) {
                words.push(word);
            }
        }
    }
    words
}

/// The combinations of adjacent `tokens` that join into a term of their
/// field, best first, up to `num_sug`, each as a [`TermSuggestions`]
/// ([`suggest_tokens`]).
fn combinations(
    reader: &dyn LexicalIndexReader,
    num_sug: usize,
    mode: SuggestMode,
    distance: StringDistance,
    tokens: &[SpellingToken],
) -> Result<Vec<TermSuggestions>> {
    let words: Vec<&str> = tokens.iter().map(|token| token.text.as_str()).collect();
    let mut fields: Vec<&str> = Vec::new();
    for token in tokens {
        if !fields.contains(&token.field.as_str()) {
            fields.push(&token.field);
        }
    }
    let mut found = Vec::new();
    for field in fields {
        let joinable: Vec<bool> = tokens
            .windows(2)
            .map(|pair| pair[1].joins_previous && pair[0].field == field)
            .collect();
        found.extend(
            WordBreakSpellChecker
                .suggest_word_combinations(reader, field, &words, &joinable, num_sug, mode)?,
        );
    }
    found.sort_by(|a, b| b.freq.cmp(&a.freq).then(a.start.cmp(&b.start)));
    found.truncate(num_sug);
    Ok(found
        .into_iter()
        .map(|combination| {
            let (first, second) = (&tokens[combination.start], &tokens[combination.start + 1]);
            let token = format!("{} {}", first.text, second.text);
            TermSuggestions {
                field: first.field.clone(),
                start_offset: first.start,
                end_offset: second.end,
                words: vec![SuggestWord {
                    score: distance.score(&token, &combination.word),
                    string: combination.word,
                    freq: combination.freq,
                }],
                token,
            }
        })
        .collect())
}

/// A collation to try: the query string with some of its tokens replaced,
/// and the replacements, in the order of the query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Candidate {
    /// The query string as corrected.
    pub(crate) query: String,
    /// The tokens replaced, and their words.
    pub(crate) corrections: Vec<Correction>,
}

/// A token a collation may change, and what it may put there, in the order
/// of the token's suggestions: `None` for the token itself, which keeps it.
struct Slot<'a> {
    token: &'a SpellingToken,
    choices: Vec<Option<&'a str>>,
    /// Each choice's string similarity to the token, 1 for the token itself
    /// (Issue #2004: a language model's channel score).
    scores: Vec<f32>,
}

/// The tokens of `tokens` a collation may change, each with its choices,
/// leaving out those `taken` marks (joined by a combination).
///
/// A token stacked on the one before it (position increment 0, such as a
/// synonym) is left as written, as Solr's collator skips it, and so is any
/// token over text an earlier token covers. A suggestion equal to the token
/// keeps it. Any other is put in only where the grammar reads it as the
/// same kind of text ([`fits`]). A token with no choice is left as written.
fn slots<'a>(
    tokens: &'a [SpellingToken],
    suggestions: &'a [TermSuggestions],
    taken: &[bool],
    breaks: bool,
) -> Vec<Slot<'a>> {
    let mut slots = Vec::new();
    let mut covered = 0;
    for ((token, suggestion), &taken) in tokens.iter().zip(suggestions).zip(taken) {
        if token.position_increment == 0 || token.start < covered {
            continue;
        }
        covered = token.end;
        if taken {
            continue;
        }
        let (choices, scores): (Vec<Option<&str>>, Vec<f32>) = suggestion
            .words
            .iter()
            .filter_map(|word| {
                if word.string == token.text {
                    Some((None, 1.0))
                } else if fits(&word.string, token, breaks) {
                    Some((Some(word.string.as_str()), word.score))
                } else {
                    None
                }
            })
            .unzip();
        if !choices.is_empty() {
            slots.push(Slot {
                token,
                choices,
                scores,
            });
        }
    }
    slots
}

/// An entry of the queue of combinations: its rank and choices, its key, and
/// the slot its parent changed to make it (`None` for the first one).
type Entry = Reverse<(usize, Vec<usize>, Option<usize>)>;

/// A set's next combination in [`collations`]: its rank, the set's index,
/// its order among the set's combinations, and its choices; the least first.
type Head = Reverse<(usize, usize, usize, Vec<usize>)>;

/// The first child of the combination `choices`, made from it by taking the
/// next choice of one slot: the last slot that can, at or after the last
/// one `choices` changed (`from`), since a later slot gives the smaller key
/// among children of one rank.
fn first_child(slots: &[Slot], choices: &[usize], rank: usize, from: usize) -> Option<Entry> {
    let slot = (from..slots.len())
        .rev()
        .find(|&i| choices[i] + 1 < slots[i].choices.len())?;
    let mut child = choices.to_vec();
    child[slot] += 1;
    Some(Reverse((rank + 1, child, Some(slot))))
}

/// The next sibling of the combination `choices`, made from its parent by
/// taking the next choice of `slot`: the same parent's child that takes the
/// next choice of the nearest earlier slot that can, down to the parent's
/// own last changed slot.
fn next_sibling(slots: &[Slot], choices: &[usize], rank: usize, slot: usize) -> Option<Entry> {
    let mut parent = choices.to_vec();
    parent[slot] -= 1;
    // The parent's last changed slot: `slot` itself if it still takes a
    // choice past the first, else the last earlier slot that does.
    let from = if parent[slot] > 0 {
        slot
    } else {
        (0..slot).rev().find(|&i| parent[i] > 0).unwrap_or(0)
    };
    let next = (from..slot)
        .rev()
        .find(|&i| parent[i] + 1 < slots[i].choices.len())?;
    parent[next] += 1;
    Some(Reverse((rank, parent, Some(next))))
}

/// The combinations of `slots`' choices, best first, each with its rank,
/// one at a time.
///
/// A combination's rank is the sum of the positions of its choices, 0 for
/// each slot's first, as Solr's `PossibilityIterator` ranks them; of one
/// rank, the earlier slots keep their earlier choices. Each combination
/// taken from the queue puts back its first child and its next sibling only,
/// each of a key no smaller, so that every combination is reached once, in
/// order, and the queue takes at most `2 × n + 1` entries for `n` taken.
struct Ranked<'s, 'a> {
    slots: &'s [Slot<'a>],
    queue: BinaryHeap<Entry>,
    /// The entries the queue took.
    pushed: usize,
}

impl<'s, 'a> Ranked<'s, 'a> {
    fn new(slots: &'s [Slot<'a>]) -> Self {
        let mut queue = BinaryHeap::new();
        queue.push(Reverse((0, vec![0; slots.len()], None)));
        Self {
            slots,
            queue,
            pushed: 1,
        }
    }
}

impl Iterator for Ranked<'_, '_> {
    type Item = (usize, Vec<usize>);

    fn next(&mut self) -> Option<Self::Item> {
        let Reverse((rank, choices, changed)) = self.queue.pop()?;
        let from = changed.unwrap_or(0);
        if let Some(child) = first_child(self.slots, &choices, rank, from) {
            self.queue.push(child);
            self.pushed += 1;
        }
        if let Some(slot) = changed
            && let Some(sibling) = next_sibling(self.slots, &choices, rank, slot)
        {
            self.queue.push(sibling);
            self.pushed += 1;
        }
        Some((rank, choices))
    }
}

/// Two adjacent tokens a collation may join, and the word it puts in their
/// place (Issue #1998).
struct Join<'a> {
    /// The index of the first of the two tokens.
    first: usize,
    /// The byte offsets in the query string the join replaces: from the
    /// first token's start to the second's end.
    start: usize,
    end: usize,
    /// The two tokens with a space between them, as the correction names
    /// them.
    token: &'a str,
    /// The joined word.
    word: &'a str,
    /// Its string similarity to the two tokens (Issue #2004: a language
    /// model's channel score).
    score: f32,
}

impl Join<'_> {
    /// Whether the join replaces any of `start..end`.
    fn covers(&self, start: usize, end: usize) -> bool {
        start < self.end && self.start < end
    }
}

/// The joins of `suggestions`: those past the tokens', each over two
/// adjacent tokens that may be joined, whose joined word the grammar reads
/// in their place; in the order of the query.
fn joins<'a>(tokens: &'a [SpellingToken], suggestions: &'a [TermSuggestions]) -> Vec<Join<'a>> {
    let mut joins: Vec<Join> = suggestions
        .iter()
        .skip(tokens.len())
        .filter_map(|suggestion| {
            let first = tokens.windows(2).position(|pair| {
                pair[1].joins_previous
                    && pair[0].start == suggestion.start_offset
                    && pair[1].end == suggestion.end_offset
            })?;
            let joined = suggestion.words.first()?;
            let word = joined.string.as_str();
            fits(word, &tokens[first], false).then_some(Join {
                first,
                start: tokens[first].start,
                end: tokens[first + 1].end,
                token: &suggestion.token,
                word,
                score: joined.score,
            })
        })
        .collect();
    joins.sort_by_key(|join| join.first);
    joins.dedup_by_key(|join| join.first);
    joins
}

/// The sets of `joins` whose texts do not overlap, as indexes, the empty set
/// first, then in the order of their joins' positions, a set before its
/// extensions; at most `limit` of them.
fn join_sets(joins: &[Join], limit: usize) -> Vec<Vec<usize>> {
    fn extend(
        joins: &[Join],
        set: &mut Vec<usize>,
        from: usize,
        limit: usize,
        sets: &mut Vec<Vec<usize>>,
    ) {
        if sets.len() >= limit {
            return;
        }
        sets.push(set.clone());
        for next in from..joins.len() {
            let join = &joins[next];
            if set
                .iter()
                .any(|&taken| joins[taken].covers(join.start, join.end))
            {
                continue;
            }
            set.push(next);
            extend(joins, set, next + 1, limit, sets);
            set.pop();
        }
    }
    let mut sets = Vec::new();
    extend(joins, &mut Vec::new(), 0, limit, &mut sets);
    sets
}

/// `query_str` with each slot's chosen word put in, and `joins` too, and
/// the words put in, in the order of the query. A word with a space in a
/// plain term, a break, is put in as a phrase; a join replaces both of its
/// tokens. `None` if two of them would replace overlapping text, which
/// [`collations`] does not choose.
fn spell(
    query_str: &str,
    slots: &[Slot],
    choices: &[usize],
    joins: &[&Join],
) -> Option<(String, Vec<Correction>)> {
    let mut edits: Vec<(usize, usize, String, Correction)> = Vec::new();
    for (slot, &choice) in slots.iter().zip(choices) {
        let Some(word) = slot.choices[choice] else {
            continue;
        };
        let token = slot.token;
        let text = if !token.in_phrase && word.contains(' ') {
            format!("\"{word}\"")
        } else {
            word.to_string()
        };
        let correction = Correction {
            token: token.text.clone(),
            start_offset: token.start,
            end_offset: token.end,
            word: word.to_string(),
        };
        edits.push((token.start, token.end, text, correction));
    }
    for join in joins {
        let correction = Correction {
            token: join.token.to_string(),
            start_offset: join.start,
            end_offset: join.end,
            word: join.word.to_string(),
        };
        edits.push((join.start, join.end, join.word.to_string(), correction));
    }
    edits.sort_by_key(|edit| edit.0);
    let mut query = String::with_capacity(query_str.len());
    let mut corrections = Vec::with_capacity(edits.len());
    let mut at = 0;
    for (start, end, text, correction) in edits {
        if start < at {
            return None;
        }
        query.push_str(&query_str[at..start]);
        query.push_str(&text);
        at = end;
        corrections.push(correction);
    }
    query.push_str(&query_str[at..]);
    Some((query, corrections))
}

/// The collations of `query_str` to try, best first (Issue #1991): its
/// tokens replaced by their suggestions, as [`slots`] allows, in the order
/// of the first `tries` combinations of them, Solr's ranking taken best
/// first. Each combination uses up a try; one that spells the query as it
/// is, or a string an earlier one spelled, is left out. With `tries` 1 it
/// is the query with each token replaced by its best suggestion, or none.
///
/// The suggestions past the tokens' are joins of two tokens (Issue #1998).
/// For each set of joins that do not overlap ([`join_sets`]), the tokens
/// whose text no join of the set covers are ranked as above, a join counting
/// 0; the combinations of all the sets are taken by rank, then by set, so
/// that of one rank the collation with no join comes first, as in Solr.
/// When no token can change, the empty set gives no combination, so that it
/// uses up no try. A word with a space, a break, is put in a plain term only
/// with `breaks`, as a phrase.
pub(crate) fn collations(
    query_str: &str,
    tokens: &[SpellingToken],
    suggestions: &[TermSuggestions],
    tries: usize,
    breaks: bool,
) -> Vec<Candidate> {
    let own = &suggestions[..tokens.len().min(suggestions.len())];
    let joins = joins(tokens, suggestions);
    // The empty set may give no combination (below), so one set more.
    let sets = join_sets(&joins, tries.saturating_add(1));
    let sets_slots: Vec<Vec<Slot>> = sets
        .iter()
        .map(|set| {
            let taken: Vec<bool> = tokens
                .iter()
                .map(|token| {
                    set.iter()
                        .any(|&join| joins[join].covers(token.start, token.end))
                })
                .collect();
            slots(tokens, own, &taken, breaks)
        })
        .collect();
    // With no join and no token that can change, a combination would spell
    // the query as it is: none is taken, so that the joins get the tries, as
    // Solr skips a selection that changes nothing.
    let mut streams: Vec<Option<Ranked>> = sets
        .iter()
        .zip(&sets_slots)
        .map(|(set, slots)| {
            let unchanged = set.is_empty()
                && slots
                    .iter()
                    .all(|slot| slot.choices.iter().all(Option::is_none));
            (!unchanged).then(|| Ranked::new(slots))
        })
        .collect();
    // Each set's next combination, by rank, then set, then its order.
    let mut heads: BinaryHeap<Head> = BinaryHeap::new();
    for (at, stream) in streams.iter_mut().enumerate() {
        if let Some((rank, choices)) = stream.as_mut().and_then(Iterator::next) {
            heads.push(Reverse((rank, at, 0, choices)));
        }
    }
    let mut candidates = Vec::new();
    let mut seen: HashSet<String> = HashSet::from([query_str.to_string()]);
    for _ in 0..tries {
        let Some(Reverse((_, at, order, choices))) = heads.pop() else {
            break;
        };
        if let Some((rank, next)) = streams[at].as_mut().and_then(Iterator::next) {
            heads.push(Reverse((rank, at, order + 1, next)));
        }
        let set: Vec<&Join> = sets[at].iter().map(|&join| &joins[join]).collect();
        let Some((query, corrections)) = spell(query_str, &sets_slots[at], &choices, &set) else {
            continue;
        };
        // A combination that spells the query, or one already taken, is not
        // tried again; it still uses up its try.
        if seen.insert(query.clone()) {
            candidates.push(Candidate { query, corrections });
        }
    }
    candidates
}

/// How [`ranked_collations`] scores the collations (Issue #2004).
pub(crate) struct CollationScoring<'s, 'm, F: TermFrequencies + ?Sized> {
    /// The language model.
    pub(crate) model: &'s LanguageModel<'m, F>,
    /// The channel score of a token kept as written.
    pub(crate) real_word_error_likelihood: f64,
    /// The most changes in a collation: a number when 1 or more, else a
    /// share of the query's words, rounded, and at least 1; `None` for every
    /// word.
    pub(crate) max_errors: Option<f64>,
    /// How much better than the query as written a collation must score to
    /// be tried (Issue #2019): its log sum above the query's plus
    /// `ln(confidence)`, as [`NoisyChannel`](crate::spelling::NoisyChannel)
    /// compares a correction with the text as written. `None` tries the
    /// best collations whatever they score.
    pub(crate) confidence: Option<f64>,
}

impl<F: TermFrequencies + ?Sized> CollationScoring<'_, '_, F> {
    /// The most changes in a query of `words` words.
    fn most_changes(&self, words: usize) -> usize {
        match self.max_errors {
            None => words,
            Some(max_errors) if max_errors >= 1.0 => max_errors.floor() as usize,
            Some(share) => ((share * words as f64).round() as usize).max(1),
        }
    }
}

/// The collations of `query_str` to try, best first, ordered by a language
/// model (Issue #2004) instead of Solr's rank ([`collations`]), and whether
/// every combination was scored.
///
/// For each set of joins ([`join_sets`]), the query's tokens are one phrase
/// of positions ([`positions`]); a token's choices are those [`slots`]
/// allows and the token as written, always. [`ChoiceSearch`] ranks the
/// combinations that change at most [`CollationScoring::max_errors`]
/// words and change at least one: the query as written is not ranked,
/// and uses up no try. The combinations of all the sets are taken by score;
/// of one score, by Solr's rank, then set, then choices. Each of the first
/// `tries` uses up a try; one that spells a string an earlier one spelled
/// is left out. With [`CollationScoring::confidence`], a combination is kept
/// only when it scores above the query as written by that much
/// (Issue #2019). The search scores at most [`MAX_STEPS`] positions over all
/// the sets; past it, it keeps the best it scored.
///
/// # Errors
///
/// Returns the error of reading a frequency or of `check`, which is called
/// every few thousand steps.
pub(crate) fn ranked_collations<F: TermFrequencies + ?Sized>(
    query_str: &str,
    tokens: &[SpellingToken],
    suggestions: &[TermSuggestions],
    tries: usize,
    breaks: bool,
    scoring: &CollationScoring<'_, '_, F>,
    mut check: impl FnMut() -> Result<()>,
) -> Result<(Vec<Candidate>, bool)> {
    let own = &suggestions[..tokens.len().min(suggestions.len())];
    let joins = joins(tokens, suggestions);
    let sets = join_sets(&joins, tries.saturating_add(1));
    // The query's words, as `slots` skips tokens, which a share of
    // `max_errors` is of, whatever the joins.
    let mut covered = 0;
    let words = tokens
        .iter()
        .filter(|token| {
            let kept = token.position_increment > 0 && token.start >= covered;
            if kept {
                covered = token.end;
            }
            kept
        })
        .count();
    let most_changes = scoring.most_changes(words);
    // Each set's slots, and the slot of each of its positions.
    let mut sets_slots: Vec<(Vec<Slot>, Vec<Option<usize>>)> = Vec::with_capacity(sets.len());
    let mut found: Vec<(ChoiceCombination, usize)> = Vec::new();
    let mut steps = 0;
    let mut complete = true;
    // The log sum of the query as written, with a `confidence`.
    let mut written: Option<f64> = None;
    for (at, set) in sets.iter().enumerate() {
        let set: Vec<&Join> = set.iter().map(|&join| &joins[join]).collect();
        let taken: Vec<bool> = tokens
            .iter()
            .map(|token| set.iter().any(|join| join.covers(token.start, token.end)))
            .collect();
        let mut slots = slots(tokens, own, &taken, breaks);
        for slot in &mut slots {
            if !slot.choices.contains(&None) {
                slot.choices.push(None);
                slot.scores.push(1.0);
            }
        }
        let (positions, slot_of) =
            positions(tokens, &slots, &set, scoring.real_word_error_likelihood);
        if scoring.confidence.is_some() {
            // The query as written: the one combination that changes
            // nothing, which a set that joins words cannot spell.
            let kept = ChoiceSearch {
                most_changes: 0,
                size: 1,
                require_change: false,
            }
            .best(scoring.model, &positions, u64::MAX, &mut check)?;
            if let Some(kept) = kept.best.first() {
                written = Some(written.map_or(kept.log_score, |w: f64| w.max(kept.log_score)));
            }
        }
        let ranking = ChoiceSearch {
            most_changes,
            size: tries,
            require_change: true,
        }
        .best(scoring.model, &positions, MAX_STEPS - steps, &mut check)?;
        steps += ranking.steps;
        complete &= ranking.complete;
        found.extend(
            ranking
                .best
                .into_iter()
                .map(|combination| (combination, at)),
        );
        sets_slots.push((slots, slot_of));
        if !complete {
            break;
        }
    }
    // With a `confidence`, a collation is tried only when it scores above
    // the query as written times it (Issue #2019); the sums are base-10 logs
    // and the cutoff adds `ln(confidence)`, as `NoisyChannel` has it.
    if let (Some(confidence), Some(written)) = (scoring.confidence, written)
        && confidence > 0.0
    {
        let cutoff = written + confidence.ln();
        found.retain(|(combination, _)| combination.log_score > cutoff);
    }
    found.sort_by(|(a, a_set), (b, b_set)| {
        b.log_score
            .total_cmp(&a.log_score)
            .then(a.rank.cmp(&b.rank))
            .then(a_set.cmp(b_set))
            .then_with(|| a.choices.cmp(&b.choices))
    });
    let mut candidates = Vec::new();
    let mut seen: HashSet<String> = HashSet::from([query_str.to_string()]);
    for (combination, at) in found.into_iter().take(tries) {
        let (slots, slot_of) = &sets_slots[at];
        let mut choices = vec![0; slots.len()];
        for (position, &choice) in combination.choices.iter().enumerate() {
            if let Some(slot) = slot_of[position] {
                choices[slot] = choice;
            }
        }
        let set: Vec<&Join> = sets[at].iter().map(|&join| &joins[join]).collect();
        let Some((query, corrections)) = spell(query_str, slots, &choices, &set) else {
            continue;
        };
        if seen.insert(query.clone()) {
            candidates.push(Candidate { query, corrections });
        }
    }
    Ok((candidates, complete))
}

/// The positions of the phrase a language model scores (Issue #2004), and
/// the slot of each: the tokens [`slots`] does not skip, in the order of
/// the query, whatever their fields. A token with a slot offers its
/// choices, the token as written with `kept` as its channel score and each
/// suggestion with its string similarity, a break as its two words; a join
/// of `joins` is one word in place of the tokens it covers, a change with
/// its similarity; any other token is its own one choice.
fn positions(
    tokens: &[SpellingToken],
    slots: &[Slot],
    joins: &[&Join],
    kept: f64,
) -> (Vec<Vec<Choice>>, Vec<Option<usize>>) {
    let as_written = |token: &SpellingToken| Choice {
        words: vec![token.text.clone()],
        channel: kept,
        change: false,
    };
    let mut positions = Vec::new();
    let mut slot_of = Vec::new();
    // The joins put, by their first tokens.
    let mut put: Vec<usize> = Vec::new();
    let mut covered = 0;
    for token in tokens {
        if token.position_increment == 0 || token.start < covered {
            continue;
        }
        covered = token.end;
        if let Some(join) = joins
            .iter()
            .find(|join| join.covers(token.start, token.end))
        {
            // At the first token it covers, which need not be its own first
            // token when an earlier token overlaps that one.
            if !put.contains(&join.first) {
                put.push(join.first);
                positions.push(vec![Choice {
                    words: vec![join.word.to_string()],
                    channel: f64::from(join.score),
                    change: true,
                }]);
                slot_of.push(None);
            }
            continue;
        }
        match slots
            .iter()
            .position(|slot| std::ptr::eq(slot.token, token))
        {
            Some(at) => {
                let slot = &slots[at];
                positions.push(
                    slot.choices
                        .iter()
                        .zip(&slot.scores)
                        .map(|(choice, &score)| match choice {
                            None => as_written(token),
                            Some(word) => Choice {
                                words: word
                                    .split(' ')
                                    .filter(|part| !part.is_empty())
                                    .map(str::to_string)
                                    .collect(),
                                channel: f64::from(score),
                                change: true,
                            },
                        })
                        .collect(),
                );
                slot_of.push(Some(at));
            }
            None => {
                positions.push(vec![as_written(token)]);
                slot_of.push(None);
            }
        }
    }
    (positions, slot_of)
}

/// Whether `word` reads as the same kind of text where `token` stood
/// ([`slots`]): in a phrase, one without a quote or a backslash; with
/// `breaks`, a word with a space (a break) in a plain term that the token is
/// the whole of, which is put in as a phrase; otherwise, a plain term with
/// no escape that does not start with `-` (which would prohibit the clause)
/// and is not an operator.
fn fits(word: &str, token: &SpellingToken, breaks: bool) -> bool {
    if token.in_phrase {
        return !word.contains(['"', '\\']);
    }
    if breaks && word.contains(' ') {
        return token.is_whole_term()
            && !word.contains(['"', '\\'])
            && word.split(' ').all(|part| !part.is_empty());
    }
    reads_as_plain_term(word) && !word.starts_with('-') && !matches!(word, "AND" | "OR" | "NOT")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The collations of a query without breaks, as before Issue #1998.
    fn collations(
        query: &str,
        tokens: &[SpellingToken],
        suggestions: &[TermSuggestions],
        tries: usize,
    ) -> Vec<Candidate> {
        super::collations(query, tokens, suggestions, tries, false)
    }

    fn token(start: usize, end: usize, in_phrase: bool) -> SpellingToken {
        SpellingToken {
            field: "body".to_string(),
            text: String::new(),
            reading: None,
            start,
            end,
            in_phrase,
            position_increment: 1,
            // A term or phrase of its own, of its own clause.
            span: start,
            span_start: start,
            span_end: end,
            clause_start: start,
            joins_previous: false,
        }
    }

    /// A token of `query` with its text.
    fn named(query: &str, start: usize, end: usize) -> SpellingToken {
        SpellingToken {
            text: query[start..end].to_string(),
            ..token(start, end, false)
        }
    }

    /// A token stacked on the one before it, as a synonym is.
    fn stacked(start: usize, end: usize) -> SpellingToken {
        SpellingToken {
            position_increment: 0,
            ..token(start, end, false)
        }
    }

    fn words(words: &[&str]) -> TermSuggestions {
        TermSuggestions {
            field: "body".to_string(),
            token: String::new(),
            start_offset: 0,
            end_offset: 0,
            words: words
                .iter()
                .map(|w| SuggestWord {
                    string: w.to_string(),
                    score: 0.75,
                    freq: 1,
                })
                .collect(),
        }
    }

    fn suggestion(word: Option<&str>) -> TermSuggestions {
        words(word.as_slice())
    }

    /// The first collation, as the correction made its only one before
    /// Issue #1991.
    fn collate(
        query: &str,
        tokens: &[SpellingToken],
        suggestions: &[TermSuggestions],
    ) -> Option<String> {
        collations(query, tokens, suggestions, 1)
            .into_iter()
            .next()
            .map(|candidate| candidate.query)
    }

    fn queries(candidates: Vec<Candidate>) -> Vec<String> {
        candidates.into_iter().map(|c| c.query).collect()
    }

    /// A suggestion that the grammar would read as something else is left
    /// out of the collation, and of two tokens over the same text only the
    /// first is replaced.
    #[test]
    fn the_collation_keeps_the_query_readable() {
        let query = "abcd efgh";
        let first = [token(0, 4, false), token(5, 9, false)];
        // A Devanagari vowel sign is alphabetic but not a letter of the
        // grammar (`LETTER`), so the grammar cannot read "कि" as a term.
        for bad in ["a:b", "-ab", "AND", "a b", "", "कि"] {
            assert_eq!(
                collate(query, &first, &[suggestion(Some(bad)), suggestion(None)]),
                None,
                "{bad:?}"
            );
        }
        assert_eq!(
            collate(
                query,
                &first,
                &[suggestion(Some("ab-c'd")), suggestion(None)]
            )
            .as_deref(),
            Some("ab-c'd efgh")
        );
        // In a phrase, anything but a quote or a backslash.
        let phrase = [token(1, 5, true)];
        assert_eq!(
            collate("\"abcd\"", &phrase, &[suggestion(Some("a:b c"))]).as_deref(),
            Some("\"a:b c\"")
        );
        assert_eq!(
            collate("\"abcd\"", &phrase, &[suggestion(Some("a\"b"))]),
            None
        );
        // A synonym stacked on a token is never put in, whether or not the
        // token itself has a suggestion, as Solr's collator skips it.
        let synonyms = [token(0, 4, false), stacked(0, 4)];
        assert_eq!(
            collate(
                "abcd",
                &synonyms,
                &[suggestion(Some("abce")), suggestion(Some("abcf"))]
            )
            .as_deref(),
            Some("abce")
        );
        assert_eq!(
            collate(
                "abcd",
                &synonyms,
                &[suggestion(None), suggestion(Some("abcf"))]
            ),
            None
        );
        // A stacked token is skipped even where its offsets do not overlap
        // the token before it.
        assert_eq!(
            collate(
                "abcd efgh",
                &[token(0, 4, false), stacked(5, 9)],
                &[suggestion(None), suggestion(Some("xy"))]
            ),
            None
        );
        // Nor is a token over text an earlier token covers.
        let overlapping = [token(0, 4, false), token(2, 4, false)];
        assert_eq!(
            collate(
                "abcd",
                &overlapping,
                &[suggestion(None), suggestion(Some("xy"))]
            ),
            None
        );
        // A token whose best suggestion is itself is kept, and a collation
        // that leaves the query as it is is none.
        let mut own = token(0, 4, false);
        own.text = "abcd".to_string();
        assert_eq!(collate("abcd", &[own], &[suggestion(Some("abcd"))]), None);
    }

    /// A suggestion that does not fit gives way to the next one that does,
    /// which Issue #1991 tries in its place (before, the token was kept); a
    /// token whose suggestions all fail is kept; and the token itself keeps
    /// it even where it would not fit.
    #[test]
    fn a_suggestion_that_does_not_fit_gives_way_to_the_next() {
        let query = "abcd efgh";
        let both = [named(query, 0, 4), named(query, 5, 9)];
        assert_eq!(
            collate(query, &both, &[words(&["a:b", "abce"]), words(&[])]).as_deref(),
            Some("abce efgh")
        );
        assert_eq!(
            queries(collations(
                query,
                &both,
                &[words(&["a:b", "-ab"]), words(&["efgi"])],
                5
            )),
            ["abcd efgi"]
        );
        // "AND" as a token is its own suggestion in `Always`, which keeps
        // it; the next suggestion is the first that changes it.
        let operator = "AND efgh";
        let tokens = [named(operator, 0, 3), named(operator, 4, 8)];
        assert_eq!(
            queries(collations(
                operator,
                &tokens,
                &[words(&["AND", "ant"]), words(&["efgi"])],
                5
            )),
            ["AND efgi", "ant efgi"]
        );
    }

    /// The combinations of two tokens with two suggestions each, in the
    /// order the docs give: by rank, and of one rank, the earlier token
    /// keeping its better suggestion.
    #[test]
    fn the_collations_come_best_first() {
        let query = "aa bb";
        let tokens = [named(query, 0, 2), named(query, 3, 5)];
        let suggestions = [words(&["x0", "x1"]), words(&["y0", "y1"])];
        assert_eq!(
            queries(collations(query, &tokens, &suggestions, 4)),
            ["x0 y0", "x0 y1", "x1 y0", "x1 y1"]
        );
        assert_eq!(
            queries(collations(query, &tokens, &suggestions, 2)),
            ["x0 y0", "x0 y1"]
        );
    }

    /// Every shape of up to 4 tokens with up to 3 suggestions each, the
    /// token itself first for some, gives the combinations in the order of
    /// a brute force over all of them, each once, for every number of
    /// tries.
    #[test]
    fn the_order_is_the_brute_forces() {
        // Each shape: for each token, how many suggestions, and whether the
        // first is the token itself.
        let mut shapes: Vec<Vec<(usize, bool)>> = vec![Vec::new()];
        for _ in 0..4 {
            let mut longer = Vec::new();
            for shape in &shapes {
                for count in 1..=3 {
                    for own in [false, true] {
                        let mut s = shape.clone();
                        s.push((count, own));
                        longer.push(s);
                    }
                }
            }
            shapes.extend(longer);
        }
        let mut checked = 0;
        for shape in shapes {
            let query = (0..shape.len())
                .map(|i| format!("t{i}"))
                .collect::<Vec<_>>()
                .join(" ");
            let tokens: Vec<SpellingToken> = (0..shape.len())
                .map(|i| named(&query, i * 3, i * 3 + 2))
                .collect();
            let lists: Vec<Vec<String>> = shape
                .iter()
                .enumerate()
                .map(|(i, &(count, own))| {
                    (0..count)
                        .map(|j| {
                            if own && j == 0 {
                                format!("t{i}")
                            } else {
                                format!("w{i}{j}")
                            }
                        })
                        .collect()
                })
                .collect();
            let suggestions: Vec<TermSuggestions> = lists
                .iter()
                .map(|list| words(&list.iter().map(String::as_str).collect::<Vec<_>>()))
                .collect();
            // Every combination, sorted by rank and then by its choices.
            let mut all: Vec<Vec<usize>> = vec![Vec::new()];
            for list in &lists {
                all = all
                    .into_iter()
                    .flat_map(|c| {
                        (0..list.len()).map(move |j| {
                            let mut c = c.clone();
                            c.push(j);
                            c
                        })
                    })
                    .collect();
            }
            all.sort_by_key(|c| (c.iter().sum::<usize>(), c.clone()));
            for tries in 1..=all.len() + 1 {
                let expected: Vec<String> = all
                    .iter()
                    .take(tries)
                    .map(|c| {
                        c.iter()
                            .enumerate()
                            .map(|(i, &j)| lists[i][j].clone())
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                    .filter(|q| *q != query)
                    .collect();
                assert_eq!(
                    queries(collations(&query, &tokens, &suggestions, tries)),
                    expected,
                    "{shape:?}, {tries} tries"
                );
                checked += 1;
            }
        }
        assert!(checked > 10_000, "{checked}");
    }

    /// In `Always`, the combination that keeps every token as it is uses up
    /// a try without being tried, so that one try corrects nothing, as the
    /// correction did before Issue #1991; and the combinations after it are
    /// still reached.
    #[test]
    fn keeping_every_token_uses_up_a_try() {
        let query = "aa bb";
        let tokens = [named(query, 0, 2), named(query, 3, 5)];
        let suggestions = [words(&["aa", "ab"]), words(&["bb", "bc"])];
        assert!(collations(query, &tokens, &suggestions, 1).is_empty());
        assert_eq!(
            queries(collations(query, &tokens, &suggestions, 3)),
            ["aa bc", "ab bb"]
        );
    }

    /// Adjacent tokens with no separator can spell the query, or one string
    /// two ways: each string is tried once.
    #[test]
    fn a_string_spelled_twice_is_tried_once() {
        let query = "abcdef";
        let tokens = [named(query, 0, 3), named(query, 3, 6)];
        // "abcd" + "ef" spells the query.
        assert!(collations(query, &tokens, &[words(&["abcd"]), words(&["ef"])], 5).is_empty());
        // "abcd" + "xf" and "ab" + "cdxf" spell "abcdxf".
        assert_eq!(
            queries(collations(
                query,
                &tokens,
                &[words(&["abcd", "ab"]), words(&["xf", "cdxf"])],
                4
            )),
            ["abcdxf", "abcdcdxf", "abxf"]
        );
    }

    /// A collation lists the tokens it replaced, with their offsets in the
    /// query string, in the order of the query, and not those it kept.
    #[test]
    fn a_collation_lists_its_corrections() {
        let query = "Helo big wrld";
        let tokens = [named(query, 0, 4), named(query, 5, 8), named(query, 9, 13)];
        let candidates = collations(
            query,
            &tokens,
            &[words(&["hello"]), words(&["big"]), words(&["world"])],
            1,
        );
        assert_eq!(
            candidates,
            [Candidate {
                query: "hello big world".to_string(),
                corrections: vec![
                    Correction {
                        token: "Helo".to_string(),
                        start_offset: 0,
                        end_offset: 4,
                        word: "hello".to_string(),
                    },
                    Correction {
                        token: "wrld".to_string(),
                        start_offset: 9,
                        end_offset: 13,
                        word: "world".to_string(),
                    },
                ],
            }]
        );
    }

    /// A token that may be joined with the one before it.
    fn joining(query: &str, start: usize, end: usize) -> SpellingToken {
        SpellingToken {
            joins_previous: true,
            ..named(query, start, end)
        }
    }

    /// The join of the tokens over `start..end`, `token` their texts.
    fn join(token: &str, start: usize, end: usize, word: &str) -> TermSuggestions {
        TermSuggestions {
            token: token.to_string(),
            start_offset: start,
            end_offset: end,
            ..words(&[word])
        }
    }

    fn breaking(
        query: &str,
        tokens: &[SpellingToken],
        suggestions: &[TermSuggestions],
    ) -> Vec<String> {
        queries(super::collations(query, tokens, suggestions, 5, true))
    }

    /// Issue #1998: a break, a word with a space, is put in a plain term as
    /// a phrase, keeping the clause's field, `+` and boost, and in a phrase
    /// as it is; not in a term of several tokens, and not without breaks.
    #[test]
    fn a_break_is_written_as_a_phrase() {
        let cases: [(&str, usize, usize, &str); 4] = [
            ("title:icecream", 6, 14, "title:\"ice cream\""),
            ("+icecream", 1, 9, "+\"ice cream\""),
            ("icecream^2", 0, 8, "\"ice cream\"^2"),
            ("foo icecream", 4, 12, "foo \"ice cream\""),
        ];
        for (query, start, end, expected) in cases {
            let tokens = [named(query, start, end)];
            assert_eq!(
                breaking(query, &tokens, &[words(&["ice cream"])]),
                [expected],
                "{query}"
            );
            // Without breaks, as before Issue #1998.
            assert!(collations(query, &tokens, &[words(&["ice cream"])], 5).is_empty());
        }
        let phrase = "\"chocolate icecream\"";
        let tokens = [
            SpellingToken {
                text: "chocolate".to_string(),
                ..token(1, 10, true)
            },
            SpellingToken {
                text: "icecream".to_string(),
                ..token(11, 19, true)
            },
        ];
        assert_eq!(
            breaking(phrase, &tokens, &[words(&[]), words(&["ice cream"])]),
            ["\"chocolate ice cream\""]
        );
        // "x-icecream" is one term of two tokens: a phrase in its place would
        // not read as the term.
        let query = "x-icecream";
        let part = SpellingToken {
            span: 0,
            span_start: 0,
            span_end: 10,
            ..named(query, 2, 10)
        };
        assert!(breaking(query, &[part], &[words(&["ice cream"])]).is_empty());
        // A part with a quote is left out.
        assert!(
            breaking(
                "icecream",
                &[named("icecream", 0, 8)],
                &[words(&["ic\"e cream"])]
            )
            .is_empty()
        );
    }

    /// Issue #1998: a break's correction names the token and the parts.
    #[test]
    fn a_break_and_a_join_list_their_corrections() {
        let query = "icecream ice cream";
        let tokens = [
            named(query, 0, 8),
            named(query, 9, 12),
            joining(query, 13, 18),
        ];
        let suggestions = [
            words(&["ice cream"]),
            words(&[]),
            words(&[]),
            join("ice cream", 9, 18, "icecream"),
        ];
        let got = super::collations(query, &tokens, &suggestions, 5, true);
        assert_eq!(
            queries(got.clone()),
            ["\"ice cream\" ice cream", "\"ice cream\" icecream"]
        );
        let correction = |token: &str, start, end, word: &str| Correction {
            token: token.to_string(),
            start_offset: start,
            end_offset: end,
            word: word.to_string(),
        };
        assert_eq!(
            got[1].corrections,
            [
                correction("icecream", 0, 8, "ice cream"),
                correction("ice cream", 9, 18, "icecream")
            ]
        );
    }

    /// Issue #1998: a join replaces both of its tokens, the field of the
    /// first kept; only tokens the parser marks joinable are joined.
    #[test]
    fn a_join_replaces_both_tokens() {
        let query = "title:ice title:cream";
        let tokens = [named(query, 6, 9), joining(query, 16, 21)];
        let suggestions = [words(&[]), words(&[]), join("ice cream", 6, 21, "icecream")];
        assert_eq!(
            queries(collations(query, &tokens, &suggestions, 5)),
            ["title:icecream"]
        );
        let apart = [named(query, 6, 9), named(query, 16, 21)];
        assert!(collations(query, &apart, &suggestions, 5).is_empty());
        // A joined word the grammar would not read as a term is left out.
        let bad = [
            words(&[]),
            words(&[]),
            join("ice cream", 6, 21, "ice:cream"),
        ];
        assert!(collations(query, &tokens, &bad, 5).is_empty());
    }

    /// Issue #1998: Solr's ranking with word breaks. For "aaa bbb", "aaa"
    /// has a correction then a break, "bbb" a correction, and the two join:
    /// the plain corrections (rank 0), the join (rank 0, after them), then
    /// the break (rank 1); the join never with a correction of its tokens.
    #[test]
    fn a_join_comes_after_the_corrections_of_its_rank() {
        let query = "aaa bbb";
        let tokens = [named(query, 0, 3), joining(query, 4, 7)];
        let suggestions = [
            words(&["aab", "aa a"]),
            words(&["bbc"]),
            join("aaa bbb", 0, 7, "aaabbb"),
        ];
        assert_eq!(
            queries(super::collations(query, &tokens, &suggestions, 5, true)),
            ["aab bbc", "aaabbb", "\"aa a\" bbc"]
        );
    }

    /// Issue #1998: the sets of joins that do not overlap, the empty set
    /// first, then by their joins' positions, a set before its extensions;
    /// `max_collation_tries` bounds them. Each set's first combination is of
    /// rank 0, so the sets come in their order.
    #[test]
    fn the_sets_of_joins_come_in_order() {
        let query = "a b c d";
        let tokens = [
            named(query, 0, 1),
            joining(query, 2, 3),
            joining(query, 4, 5),
            joining(query, 6, 7),
        ];
        let none = words(&[]);
        let suggestions = [
            none.clone(),
            none.clone(),
            none.clone(),
            none.clone(),
            join("a b", 0, 3, "ab"),
            join("b c", 2, 5, "bc"),
            join("c d", 4, 7, "cd"),
        ];
        // With no word to change, the empty set uses up no try.
        assert_eq!(
            queries(collations(query, &tokens, &suggestions, 5)),
            ["ab c d", "ab cd", "a bc d", "a b cd"]
        );
        assert_eq!(
            queries(collations(query, &tokens, &suggestions, 2)),
            ["ab c d", "ab cd"]
        );
        assert_eq!(
            queries(collations(query, &tokens, &suggestions, 1)),
            ["ab c d"]
        );
    }

    /// Issue #1998: tokens whose texts overlap (an n-gram analyzer's) are
    /// never replaced together: a join takes out every token it covers, and
    /// two joins over overlapping text are not combined.
    #[test]
    fn overlapping_text_is_replaced_once() {
        let query = "abc";
        let tokens = [
            named(query, 0, 1),
            joining(query, 0, 2),
            named(query, 1, 2),
            joining(query, 1, 3),
        ];
        let suggestions = [
            words(&[]),
            words(&[]),
            words(&["x"]),
            words(&[]),
            join("a ab", 0, 2, "aab"),
            join("b bc", 1, 3, "bbc"),
        ];
        assert_eq!(
            queries(collations(query, &tokens, &suggestions, 10)),
            ["axc", "aabc", "abbc"]
        );
    }

    /// Issue #1998: when every token's only choice is itself (`Always`, the
    /// words held), the query as it is uses up no try, and a join is tried.
    #[test]
    fn a_join_is_tried_when_every_word_is_kept() {
        let query = "ice cream";
        let tokens = [named(query, 0, 3), joining(query, 4, 9)];
        let suggestions = [
            words(&["ice"]),
            words(&["cream"]),
            join("ice cream", 0, 9, "icecream"),
        ];
        assert_eq!(
            queries(collations(query, &tokens, &suggestions, 1)),
            ["icecream"]
        );
    }

    /// Issue #1998: a token's breaks are put after each of the checker's
    /// suggestions in turn, up to the most; a word taken already is left out.
    #[test]
    fn breaks_interleave_with_the_suggestions() {
        let word = |s: &str| SuggestWord {
            string: s.to_string(),
            score: 0.5,
            freq: 1,
        };
        let strings = |words: Vec<SuggestWord>| -> Vec<String> {
            words.into_iter().map(|w| w.string).collect()
        };
        let checker = vec![word("a"), word("b"), word("c")];
        let breaks = vec![word("x y"), word("z w")];
        assert_eq!(
            strings(interleave(checker.clone(), breaks.clone(), 4)),
            ["a", "x y", "b", "z w"]
        );
        assert_eq!(
            strings(interleave(checker.clone(), breaks.clone(), 10)),
            ["a", "x y", "b", "z w", "c"]
        );
        assert_eq!(strings(interleave(Vec::new(), breaks, 1)), ["x y"]);
        assert_eq!(
            strings(interleave(checker, vec![word("a"), word("q r")], 3)),
            ["a", "b", "q r"]
        );
    }

    /// The queue takes at most two entries per try and one, however many
    /// tokens there are.
    #[test]
    fn the_queue_stays_small() {
        let query = vec!["ab"; 1000].join(" ");
        let tokens: Vec<SpellingToken> =
            (0..1000).map(|i| named(&query, i * 3, i * 3 + 2)).collect();
        let suggestions: Vec<TermSuggestions> = (0..1000).map(|_| words(&["cd", "ef"])).collect();
        let slots = slots(&tokens, &suggestions, &[false; 1000], false);
        let mut ranked = Ranked::new(&slots);
        assert_eq!(ranked.by_ref().take(100).count(), 100);
        assert!(ranked.pushed <= 2 * 100 + 1, "{}", ranked.pushed);
    }

    /// Frequencies from a table (Issue #2004).
    struct Table(std::collections::HashMap<String, u64>);

    impl TermFrequencies for Table {
        fn total_frequency(&self, term: &str) -> Result<u64> {
            Ok(self.0.get(term).copied().unwrap_or(0))
        }
    }

    fn table(entries: &[(&str, u64)]) -> Table {
        Table(entries.iter().map(|(t, f)| (t.to_string(), *f)).collect())
    }

    /// The collations ordered by a trigram model over `table` (stupid
    /// backoff, 100 term occurrences, 20 distinct terms), each kept token
    /// of channel score `kept`.
    #[allow(clippy::too_many_arguments)]
    fn ranked(
        query: &str,
        tokens: &[SpellingToken],
        suggestions: &[TermSuggestions],
        tries: usize,
        breaks: bool,
        table: &Table,
        max_errors: Option<f64>,
        kept: f64,
    ) -> Vec<String> {
        let model = LanguageModel::new(
            table,
            " ",
            3,
            100,
            20,
            crate::spelling::phrase::Smoothing::default(),
        );
        let scoring = CollationScoring {
            model: &model,
            real_word_error_likelihood: kept,
            max_errors,
            confidence: None,
        };
        let (candidates, complete) =
            ranked_collations(query, tokens, suggestions, tries, breaks, &scoring, || {
                Ok(())
            })
            .unwrap();
        assert!(complete);
        queries(candidates)
    }

    /// Issue #2004: the language model picks between two suggestions by the
    /// next word, where Solr's order takes the checker's first; a token
    /// stacked on another is not a word of the phrase.
    #[test]
    fn the_language_model_picks_the_collation_by_its_context() {
        let query = "bxll game";
        let tokens = [named(query, 0, 4), named(query, 5, 9)];
        // The checker puts "bell", more frequent, first.
        let suggestions = [words(&["bell", "ball"]), words(&[])];
        let counts = table(&[
            ("bell", 3),
            ("ball", 1),
            ("game", 1),
            ("tower", 3),
            ("ball game", 1),
            ("bell tower", 3),
        ]);
        assert_eq!(
            queries(collations(query, &tokens, &suggestions, 5)),
            ["bell game", "ball game"]
        );
        assert_eq!(
            ranked(query, &tokens, &suggestions, 5, false, &counts, None, 0.95),
            ["ball game", "bell game"]
        );
        // A synonym stacked on "bxll" would come between "ball" and "game"
        // and hide their bigram.
        let synonym = SpellingToken {
            text: "zzz".to_string(),
            ..stacked(0, 4)
        };
        let with_synonym = [tokens[0].clone(), synonym, tokens[1].clone()];
        let suggestions = [words(&["bell", "ball"]), words(&[]), words(&[])];
        assert_eq!(
            ranked(
                query,
                &with_synonym,
                &suggestions,
                5,
                false,
                &counts,
                None,
                0.95
            ),
            ["ball game", "bell game"]
        );
        // So would one whose offsets are past those of the token it is
        // stacked on: it is skipped by its position, whatever its offsets.
        let past = SpellingToken {
            text: "zzz".to_string(),
            ..stacked(5, 9)
        };
        let with_past = [tokens[0].clone(), past, tokens[1].clone()];
        assert_eq!(
            ranked(
                query,
                &with_past,
                &suggestions,
                5,
                false,
                &counts,
                None,
                0.95
            ),
            ["ball game", "bell game"]
        );
    }

    /// Issue #2004: the query as written is not ranked and uses up no try,
    /// though it scores best; in Solr's order, a token that is its own first
    /// suggestion keeps it in the first combination, which uses up the try.
    #[test]
    fn the_query_as_written_uses_no_try() {
        let query = "bell game";
        let tokens = [named(query, 0, 4), named(query, 5, 9)];
        let suggestions = [words(&["bell", "ball"]), words(&[])];
        let counts = table(&[("bell", 5), ("ball", 1), ("game", 5), ("bell game", 5)]);
        assert!(collations(query, &tokens, &suggestions, 1).is_empty());
        assert_eq!(
            ranked(query, &tokens, &suggestions, 1, false, &counts, None, 0.95),
            ["ball game"]
        );
        // A suggestion spelled twice is tried once, and uses up its try.
        let twice = [words(&["ball", "ball"]), words(&[])];
        assert_eq!(
            ranked(query, &tokens, &twice, 5, false, &counts, None, 0.95),
            ["ball game"]
        );
    }

    /// Issue #2004: `max_errors` bounds the words a collation changes: a
    /// number, a share of the words, or every word.
    #[test]
    fn max_errors_bounds_the_words_changed() {
        let query = "aaaa bbbb";
        let tokens = [named(query, 0, 4), named(query, 5, 9)];
        let suggestions = [words(&["aaab"]), words(&["bbbc"])];
        let counts = table(&[]);
        let all = ["aaab bbbb", "aaaa bbbc", "aaab bbbc"];
        assert_eq!(
            ranked(query, &tokens, &suggestions, 5, false, &counts, None, 0.95),
            all
        );
        for max_errors in [1.0, 1.9, 0.5, 0.2] {
            assert_eq!(
                ranked(
                    query,
                    &tokens,
                    &suggestions,
                    5,
                    false,
                    &counts,
                    Some(max_errors),
                    0.95
                ),
                all[..2],
                "{max_errors}"
            );
        }
        assert_eq!(
            ranked(
                query,
                &tokens,
                &suggestions,
                5,
                false,
                &counts,
                Some(2.0),
                0.95
            ),
            all
        );
    }

    /// Issue #2004: a break is two words of the phrase, so its bigram counts,
    /// and its second word is the context of the next; a join is one word in
    /// place of its two tokens, and one change.
    #[test]
    fn a_break_is_two_words_and_a_join_one_change() {
        let query = "icecream cone";
        let tokens = [named(query, 0, 8), named(query, 9, 13)];
        let suggestions = [words(&["icecreams", "ice cream"]), words(&[])];
        // "ice cream cone" scores 0.75 × 6/120 × 1 × 0.95 × 0.4 × 3/5, as
        // two words; "icecreams cone" 0.75 × 4/120 × 0.95 × 1/3, a little
        // less. As one word, "ice cream" would score 0.75 × 6/120 × 0.95 ×
        // 0.4 × 4/120, far less.
        let counts = table(&[
            ("ice", 5),
            ("cream", 5),
            ("cone", 3),
            ("icecreams", 3),
            ("ice cream", 5),
            ("cream cone", 3),
            ("icecreams cone", 1),
        ]);
        assert_eq!(
            breaking(query, &tokens, &suggestions),
            ["icecreams cone", "\"ice cream\" cone"]
        );
        assert_eq!(
            ranked(query, &tokens, &suggestions, 5, true, &counts, None, 0.95),
            ["\"ice cream\" cone", "icecreams cone"]
        );

        let query = "ice cream bxll";
        let tokens = [
            named(query, 0, 3),
            joining(query, 4, 9),
            named(query, 10, 14),
        ];
        let suggestions = [
            words(&[]),
            words(&[]),
            words(&["ball"]),
            join("ice cream", 0, 9, "icecream"),
        ];
        let counts = table(&[("icecream", 10), ("ball", 1)]);
        // The join and "ball" together are two changes.
        assert_eq!(
            ranked(query, &tokens, &suggestions, 5, false, &counts, None, 0.95),
            ["icecream ball", "icecream bxll", "ice cream ball"]
        );
        let one = ranked(
            query,
            &tokens,
            &suggestions,
            5,
            false,
            &counts,
            Some(1.0),
            0.95,
        );
        assert_eq!(one, ["icecream bxll", "ice cream ball"]);
        // A share is of the query's three words, whatever the joins: 0.6 of
        // them allows the join and "ball" together.
        let share = ranked(
            query,
            &tokens,
            &suggestions,
            5,
            false,
            &counts,
            Some(0.6),
            0.95,
        );
        assert_eq!(share[0], "icecream ball");
    }

    /// Issue #2004: the positions of a phrase: a token with a slot offers
    /// its suggestions, each with its score as channel and a break as its
    /// two words, and the token as written with `kept`; a join is one word,
    /// a change of its score, in place of its two tokens; a token with no
    /// slot is its own one choice.
    #[test]
    fn the_positions_put_breaks_joins_and_kept_tokens() {
        let query = "aaa bbb ccc ddd";
        let tokens = [
            named(query, 0, 3),
            joining(query, 4, 7),
            named(query, 8, 11),
            named(query, 12, 15),
        ];
        let mut suggestions = [
            words(&[]),
            words(&[]),
            words(&["cc c", "ccd"]),
            words(&[]),
            join("aaa bbb", 0, 7, "aaabbb"),
        ];
        suggestions[2].words[1].score = 0.5;
        suggestions[4].words[0].score = 0.6;
        let joins = joins(&tokens, &suggestions);
        let set: Vec<&Join> = joins.iter().collect();
        let taken = [true, true, false, false];
        let mut slots = slots(&tokens, &suggestions[..4], &taken, true);
        slots[0].choices.push(None);
        slots[0].scores.push(1.0);
        let (positions, slot_of) = positions(&tokens, &slots, &set, 0.9);
        let choice = |words: &[&str], channel: f64, change: bool| Choice {
            words: words.iter().map(|w| w.to_string()).collect(),
            channel,
            change,
        };
        assert_eq!(
            positions,
            [
                vec![choice(&["aaabbb"], f64::from(0.6_f32), true)],
                vec![
                    choice(&["cc", "c"], 0.75_f32.into(), true),
                    choice(&["ccd"], 0.5_f32.into(), true),
                    choice(&["ccc"], 0.9, false),
                ],
                vec![choice(&["ddd"], 0.9, false)],
            ]
        );
        assert_eq!(slot_of, [None, Some(0), None]);
    }

    /// Issue #2004: a join whose first token an earlier token overlaps is
    /// still one position: it covers the earlier token too, as the
    /// collation it spells does.
    #[test]
    fn a_join_after_an_overlapped_token_is_one_position() {
        let query = "abcd cdef";
        // "cd" overlaps "abcd", as two words of one CJK bigram do.
        let tokens = [named(query, 0, 4), named(query, 2, 4), joining(query, 5, 9)];
        let suggestions = [
            words(&[]),
            words(&[]),
            words(&[]),
            join("cd cdef", 2, 9, "cdcdef"),
        ];
        let joins = joins(&tokens, &suggestions);
        let set: Vec<&Join> = joins.iter().collect();
        let (positions, _) = positions(&tokens, &[], &set, 0.9);
        assert_eq!(positions.len(), 1, "{positions:?}");
        assert_eq!(positions[0][0].words, ["cdcdef"]);
        assert!(positions[0][0].change);
    }

    /// Issue #2004: of one score, the collations come by Solr's rank, the
    /// token as written its last choice, then by their choices.
    #[test]
    fn ties_keep_solrs_rank() {
        let query = "aa bb";
        let tokens = [named(query, 0, 2), named(query, 3, 5)];
        let suggestions = [words(&["x0", "x1"]), words(&["y0", "y1"])];
        // Every word is unseen, and every channel score 0.75.
        assert_eq!(
            ranked(
                query,
                &tokens,
                &suggestions,
                10,
                false,
                &table(&[]),
                None,
                0.75
            ),
            [
                "x0 y0", "x0 y1", "x1 y0", "x0 bb", "x1 y1", "aa y0", "x1 bb", "aa y1"
            ]
        );
    }
}
