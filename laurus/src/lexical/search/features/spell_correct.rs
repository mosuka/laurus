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
use crate::spelling::{DirectSpellChecker, SuggestMode, SuggestWord};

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

/// The suggestions for each of `tokens`, from `reader`.
///
/// In [`SuggestMode::Always`], a token that the index holds is its own
/// first suggestion, as Solr's `DirectSolrSpellChecker` makes it with
/// `spellcheck.alternativeTermCount`, so that the collation keeps a
/// correctly spelled word. Its score is 1, a word's score against itself
/// (Solr leaves it unset).
///
/// # Arguments
///
/// * `reader` - The reader the tokens are checked against, one for all of
///   them so that they see one snapshot.
/// * `checker` - The checker, which does not lowercase the analyzed tokens.
/// * `num_sug` - The most suggestions per token.
/// * `mode` - When a token gets suggestions.
/// * `tokens` - The query's tokens, with their fields.
/// * `check` - Called before each token, to stop at an interrupt.
///
/// # Errors
///
/// Returns an error if reading the terms fails, or what `check` returns.
pub(crate) fn suggest_tokens(
    reader: &dyn LexicalIndexReader,
    checker: &DirectSpellChecker,
    num_sug: usize,
    mode: SuggestMode,
    tokens: &[SpellingToken],
    check: impl Fn() -> Result<()>,
) -> Result<Vec<TermSuggestions>> {
    tokens
        .iter()
        .map(|token| {
            check()?;
            let mut words =
                checker.suggest_similar(reader, &token.field, &token.text, num_sug, mode)?;
            if mode == SuggestMode::Always {
                let freq = reader.term_doc_freq(&token.field, &token.text)?;
                if freq > 0 && !words.iter().any(|word| word.string == token.text) {
                    let own = SuggestWord {
                        string: token.text.clone(),
                        score: 1.0,
                        freq,
                    };
                    words.insert(0, own);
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
        .collect()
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
}

/// The tokens of `tokens` a collation may change, each with its choices.
///
/// A token stacked on the one before it (position increment 0, such as a
/// synonym) is left as written, as Solr's collator skips it, and so is any
/// token over text an earlier token covers. A suggestion equal to the token
/// keeps it. Any other is put in only where the grammar reads it as the
/// same kind of text: in a phrase, one without a quote or a backslash; in a
/// plain term, a plain term with no escape that does not start with `-`
/// (which would prohibit the clause) and is not an operator. A token with
/// no choice is left as written.
fn slots<'a>(tokens: &'a [SpellingToken], suggestions: &'a [TermSuggestions]) -> Vec<Slot<'a>> {
    let mut slots = Vec::new();
    let mut covered = 0;
    for (token, suggestion) in tokens.iter().zip(suggestions) {
        if token.position_increment == 0 || token.start < covered {
            continue;
        }
        covered = token.end;
        let choices: Vec<Option<&str>> = suggestion
            .words
            .iter()
            .filter_map(|word| {
                if word.string == token.text {
                    Some(None)
                } else if fits(&word.string, token.in_phrase) {
                    Some(Some(word.string.as_str()))
                } else {
                    None
                }
            })
            .collect();
        if !choices.is_empty() {
            slots.push(Slot { token, choices });
        }
    }
    slots
}

/// An entry of the queue of combinations: its rank and choices, its key, and
/// the slot its parent changed to make it (`None` for the first one).
type Entry = Reverse<(usize, Vec<usize>, Option<usize>)>;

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

/// The combinations of `slots`' choices, best first, and the number of
/// entries the queue took.
///
/// A combination's rank is the sum of the positions of its choices, 0 for
/// each slot's first, as Solr's `PossibilityIterator` ranks them; of one
/// rank, the earlier slots keep their earlier choices. Each combination
/// taken from the queue puts back its first child and its next sibling only,
/// each of a key no smaller, so that every combination is reached once, in
/// order, and the queue takes at most `2 × tries + 1` entries.
fn plan(query_str: &str, slots: &[Slot], tries: usize) -> (Vec<Candidate>, usize) {
    let mut candidates = Vec::new();
    let mut seen: HashSet<String> = HashSet::from([query_str.to_string()]);
    let mut queue: BinaryHeap<Entry> = BinaryHeap::new();
    queue.push(Reverse((0, vec![0; slots.len()], None)));
    let mut pushed = 1;
    for _ in 0..tries {
        let Some(Reverse((rank, choices, changed))) = queue.pop() else {
            break;
        };
        let (query, corrections) = spell(query_str, slots, &choices);
        // A combination that spells the query, or one already taken, is not
        // tried again; it still uses up its try.
        if seen.insert(query.clone()) {
            candidates.push(Candidate { query, corrections });
        }
        let from = changed.unwrap_or(0);
        if let Some(child) = first_child(slots, &choices, rank, from) {
            queue.push(child);
            pushed += 1;
        }
        if let Some(slot) = changed
            && let Some(sibling) = next_sibling(slots, &choices, rank, slot)
        {
            queue.push(sibling);
            pushed += 1;
        }
    }
    (candidates, pushed)
}

/// `query_str` with each slot's chosen word put in, and the words put in.
fn spell(query_str: &str, slots: &[Slot], choices: &[usize]) -> (String, Vec<Correction>) {
    let mut query = String::with_capacity(query_str.len());
    let mut corrections = Vec::new();
    let mut at = 0;
    for (slot, &choice) in slots.iter().zip(choices) {
        let Some(word) = slot.choices[choice] else {
            continue;
        };
        query.push_str(&query_str[at..slot.token.start]);
        query.push_str(word);
        at = slot.token.end;
        corrections.push(Correction {
            token: slot.token.text.clone(),
            start_offset: slot.token.start,
            end_offset: slot.token.end,
            word: word.to_string(),
        });
    }
    query.push_str(&query_str[at..]);
    (query, corrections)
}

/// The collations of `query_str` to try, best first (Issue #1991): its
/// tokens replaced by their suggestions, as [`slots`] allows, in the order
/// of the first `tries` combinations of them, Solr's ranking taken best
/// first. Each combination uses up a try; one that spells the query as it
/// is, or a string an earlier one spelled, is left out. With `tries` 1 it
/// is the query with each token replaced by its best suggestion, or none.
pub(crate) fn collations(
    query_str: &str,
    tokens: &[SpellingToken],
    suggestions: &[TermSuggestions],
    tries: usize,
) -> Vec<Candidate> {
    plan(query_str, &slots(tokens, suggestions), tries).0
}

/// Whether `word` reads as the same kind of text where a token stood
/// ([`slots`]).
fn fits(word: &str, in_phrase: bool) -> bool {
    if in_phrase {
        return !word.contains(['"', '\\']);
    }
    reads_as_plain_term(word) && !word.starts_with('-') && !matches!(word, "AND" | "OR" | "NOT")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn token(start: usize, end: usize, in_phrase: bool) -> SpellingToken {
        SpellingToken {
            field: "body".to_string(),
            text: String::new(),
            start,
            end,
            in_phrase,
            position_increment: 1,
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

    /// The queue takes at most two entries per try and one, however many
    /// tokens there are.
    #[test]
    fn the_queue_stays_small() {
        let query = vec!["ab"; 1000].join(" ");
        let tokens: Vec<SpellingToken> =
            (0..1000).map(|i| named(&query, i * 3, i * 3 + 2)).collect();
        let suggestions: Vec<TermSuggestions> = (0..1000).map(|_| words(&["cd", "ef"])).collect();
        let slots = slots(&tokens, &suggestions);
        let (candidates, pushed) = plan(&query, &slots, 100);
        assert_eq!(candidates.len(), 100);
        assert!(pushed <= 2 * 100 + 1, "{pushed}");
    }
}
