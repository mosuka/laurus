//! The pieces of a search's spell correction (Issue #1960, first a wrapper
//! on [`LexicalStore`](crate::lexical::store::LexicalStore), Issue #598): the
//! suggestions for the tokens of a query, all from one reader, and the
//! collation, the query with each token replaced by its best suggestion, in
//! the shape of Solr's spell-check component.
//!
//! [`Engine::search`](crate::Engine::search) runs the correction when a
//! request asks for it (see
//! [`SpellCorrection`](crate::engine::spell_correction::SpellCorrection)).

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

/// `query_str` with each token replaced by its best suggestion (Solr's
/// collation), or `None` if that leaves the query as it is.
///
/// A token stacked on the one before it (position increment 0, such as a
/// synonym) is skipped, as Solr's collator skips it, and so is any token
/// over text an earlier token covers. A token whose best suggestion is the
/// token itself is kept. A suggestion is put in only where the grammar
/// reads it as the same kind of text: in a phrase, one without a quote or a
/// backslash; in a plain term, a plain term with no escape that does not
/// start with `-` (which would prohibit the clause) and is not an operator.
pub(crate) fn collate(
    query_str: &str,
    tokens: &[SpellingToken],
    suggestions: &[TermSuggestions],
) -> Option<String> {
    let mut collation = String::with_capacity(query_str.len());
    let mut at = 0;
    let mut covered = 0;
    for (token, suggestion) in tokens.iter().zip(suggestions) {
        if token.position_increment == 0 || token.start < covered {
            continue;
        }
        covered = token.end;
        let Some(best) = suggestion.words.first() else {
            continue;
        };
        if best.string == token.text || !fits(&best.string, token.in_phrase) {
            continue;
        }
        collation.push_str(&query_str[at..token.start]);
        collation.push_str(&best.string);
        at = token.end;
    }
    collation.push_str(&query_str[at..]);
    (collation != query_str).then_some(collation)
}

/// Whether `word` reads as the same kind of text where a token stood
/// ([`collate`]).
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

    /// A token stacked on the one before it, as a synonym is.
    fn stacked(start: usize, end: usize) -> SpellingToken {
        SpellingToken {
            position_increment: 0,
            ..token(start, end, false)
        }
    }

    fn suggestion(word: Option<&str>) -> TermSuggestions {
        TermSuggestions {
            field: "body".to_string(),
            token: String::new(),
            start_offset: 0,
            end_offset: 0,
            words: word
                .map(|w| SuggestWord {
                    string: w.to_string(),
                    score: 0.75,
                    freq: 1,
                })
                .into_iter()
                .collect(),
        }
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
}
