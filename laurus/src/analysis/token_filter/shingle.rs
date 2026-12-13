//! Shingle filter implementation (Issue #2004).
//!
//! This module provides a filter that joins adjacent tokens into word
//! n-grams ("shingles"), as Lucene's `ShingleFilter` and Elasticsearch's
//! `shingle` token filter do: "please divide this" gives "please",
//! "please divide", "divide", "divide this" and "this". A field analyzed
//! this way holds how often words follow each other, which a language
//! model reads.
//!
//! # Examples
//!
//! ```
//! use laurus::analysis::token::Token;
//! use laurus::analysis::token_filter::Filter;
//! use laurus::analysis::token_filter::shingle::ShingleFilter;
//!
//! let filter = ShingleFilter::new(2, 2).unwrap();
//! let tokens = vec![Token::new("ice", 0), Token::new("cream", 1)];
//! let texts: Vec<String> = filter
//!     .filter(Box::new(tokens.into_iter()))
//!     .unwrap()
//!     .map(|token| token.text)
//!     .collect();
//! assert_eq!(texts, ["ice", "ice cream", "cream"]);
//! ```

use crate::analysis::token::{Token, TokenMetadata, TokenStream, TokenType};
use crate::analysis::token_filter::Filter;
use crate::error::{LaurusError, Result};

/// The largest difference between the most and the fewest words of a
/// shingle, Elasticsearch's default `index.max_shingle_diff`.
pub const MAX_SHINGLE_DIFF: usize = 3;

/// A filter that joins adjacent tokens into shingles of
/// `min_shingle_size` to `max_shingle_size` words, as Lucene's
/// `ShingleFilter` does.
///
/// At each position it emits the token itself (when `output_unigrams`),
/// then the shingles that start there, shortest first: the first token of a
/// position has a position increment of 1, the others 0. A shingle's text is
/// its words joined by `token_separator`; its offsets run from its first
/// word's start to its last word's end; its position length is its number of
/// words, or, without unigrams, `max(1, words - min_shingle_size + 1)`, and
/// a unigram's is 1, as Lucene sets them; its token type is
/// [`TokenType::Shingle`]. The positions are counted from the tokens'
/// position increments.
///
/// A position no token holds (a position increment above 1), and a token
/// a [`StopFilter`](super::stop::StopFilter) marked as stopped without
/// removing it, is filled with `filler_token` (`_` by default), at most
/// `max_shingle_size - 1` fillers per gap; a stopped token is not emitted,
/// and neither is a gram of fillers only. A filler's offsets are the next
/// token's start, or, after the last token, the end of the last stopped
/// token, as Lucene gives a filler the next token's start or the end of the
/// text. So "the cream of the crop" with its stop words marked gives
/// "cream _" and "_ crop", where removing them would join "cream crop",
/// which the text never says: laurus's stop filter leaves no gap where it
/// removes a word, unlike Lucene's.
///
/// Unlike Lucene's, a token stacked on the one before it (a position
/// increment of 0, a synonym) is not joined into shingles: Lucene reads it
/// as the next word ("ice frozen" for a synonym "frozen" of "ice"). It is
/// emitted after its token when unigrams are, and dropped with its token
/// when that is a stopped one.
///
/// # Examples
///
/// ```
/// use laurus::analysis::token::Token;
/// use laurus::analysis::token_filter::Filter;
/// use laurus::analysis::token_filter::shingle::ShingleFilter;
///
/// let filter = ShingleFilter::new(2, 3).unwrap().output_unigrams(false);
/// let tokens = vec![
///     Token::new("the", 0),
///     Token::new("ice", 1),
///     Token::new("cream", 2),
/// ];
/// let texts: Vec<String> = filter
///     .filter(Box::new(tokens.into_iter()))
///     .unwrap()
///     .map(|token| token.text)
///     .collect();
/// assert_eq!(texts, ["the ice", "the ice cream", "ice cream"]);
/// ```
#[derive(Clone, Debug)]
pub struct ShingleFilter {
    min_shingle_size: usize,
    max_shingle_size: usize,
    output_unigrams: bool,
    output_unigrams_if_no_shingles: bool,
    token_separator: String,
    filler_token: String,
}

impl ShingleFilter {
    /// The default `token_separator`, a space.
    pub const DEFAULT_TOKEN_SEPARATOR: &'static str = " ";

    /// The default `filler_token`.
    pub const DEFAULT_FILLER_TOKEN: &'static str = "_";

    /// A filter of shingles of `min_shingle_size` to `max_shingle_size`
    /// words, with unigrams, joined by a space, gaps filled with `_`.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] when `min_shingle_size` is
    /// below 2, `max_shingle_size` below `min_shingle_size`, or the two
    /// more than [`MAX_SHINGLE_DIFF`] apart.
    pub fn new(min_shingle_size: usize, max_shingle_size: usize) -> Result<Self> {
        if let Some(problem) = Self::size_problem(min_shingle_size, max_shingle_size) {
            return Err(LaurusError::invalid_argument(problem));
        }
        Ok(ShingleFilter {
            min_shingle_size,
            max_shingle_size,
            output_unigrams: true,
            output_unigrams_if_no_shingles: false,
            token_separator: Self::DEFAULT_TOKEN_SEPARATOR.to_string(),
            filler_token: Self::DEFAULT_FILLER_TOKEN.to_string(),
        })
    }

    /// What is wrong with shingles of `min_shingle_size` to
    /// `max_shingle_size` words, as [`Self::new`] refuses them, or `None`.
    pub fn size_problem(min_shingle_size: usize, max_shingle_size: usize) -> Option<String> {
        if min_shingle_size < 2 {
            Some(format!(
                "shingle: min_shingle_size must be 2 or more, got {min_shingle_size}"
            ))
        } else if max_shingle_size < min_shingle_size {
            Some(format!(
                "shingle: max_shingle_size ({max_shingle_size}) must not be below \
                 min_shingle_size ({min_shingle_size})"
            ))
        } else if max_shingle_size - min_shingle_size > MAX_SHINGLE_DIFF {
            Some(format!(
                "shingle: max_shingle_size ({max_shingle_size}) and min_shingle_size \
                 ({min_shingle_size}) must be at most {MAX_SHINGLE_DIFF} apart"
            ))
        } else {
            None
        }
    }

    /// Whether each token is emitted too (default true).
    pub fn output_unigrams(mut self, output_unigrams: bool) -> Self {
        self.output_unigrams = output_unigrams;
        self
    }

    /// Whether, without unigrams, the tokens are emitted when no shingle
    /// forms (default false).
    pub fn output_unigrams_if_no_shingles(mut self, output: bool) -> Self {
        self.output_unigrams_if_no_shingles = output;
        self
    }

    /// The text between a shingle's words (default a space).
    pub fn token_separator(mut self, token_separator: impl Into<String>) -> Self {
        self.token_separator = token_separator.into();
        self
    }

    /// The text that stands for a missing word (default `_`).
    pub fn filler_token(mut self, filler_token: impl Into<String>) -> Self {
        self.filler_token = filler_token.into();
        self
    }

    /// The fewest words of a shingle.
    pub fn min_shingle_size(&self) -> usize {
        self.min_shingle_size
    }

    /// The most words of a shingle.
    pub fn max_shingle_size(&self) -> usize {
        self.max_shingle_size
    }

    /// A shingle of the `size` slots from `start`, or `None` when they are
    /// all fillers.
    fn shingle(&self, slots: &[Slot], start: usize, size: usize) -> Option<Token> {
        let gram = &slots[start..start + size];
        let first_word = gram.iter().find_map(|slot| slot.word.as_ref())?;
        let text: Vec<&str> = gram
            .iter()
            .map(|slot| match &slot.word {
                Some(word) => word.text.as_str(),
                None => self.filler_token.as_str(),
            })
            .collect();
        let mut token = Token::with_offsets(
            text.join(&self.token_separator),
            0,
            gram[0].start_offset,
            gram[size - 1].end_offset,
        );
        token.boost = first_word.boost;
        token.position_length = if self.output_unigrams {
            size
        } else {
            (size + 1).saturating_sub(self.min_shingle_size).max(1)
        };
        token.metadata = Some(TokenMetadata {
            original_text: None,
            token_type: Some(TokenType::Shingle),
            language: None,
            attributes: Default::default(),
        });
        Some(token)
    }
}

/// A position of the shingles' sequence: a token, or a filler for a
/// missing word, with its offsets and the tokens stacked on it.
struct Slot {
    word: Option<Token>,
    start_offset: usize,
    end_offset: usize,
    stacked: Vec<Token>,
}

impl Slot {
    fn word(token: Token) -> Self {
        Slot {
            start_offset: token.start_offset,
            end_offset: token.end_offset,
            word: Some(token),
            stacked: Vec::new(),
        }
    }

    fn filler(offset: usize) -> Self {
        Slot {
            word: None,
            start_offset: offset,
            end_offset: offset,
            stacked: Vec::new(),
        }
    }
}

impl Filter for ShingleFilter {
    fn filter(&self, tokens: TokenStream) -> Result<TokenStream> {
        let most_fillers = self.max_shingle_size - 1;
        let mut slots: Vec<Slot> = Vec::new();
        // Missing words before the next token: position gaps and stopped
        // tokens.
        let mut gap = 0usize;
        // The position of the sequence's first slot, counted from the
        // increments, and whether the last token read was stopped.
        let mut first_position: Option<usize> = None;
        let mut position = 0usize;
        let mut last_stopped = false;
        // Where the stopped tokens after the last word end.
        let mut stopped_end: Option<usize> = None;
        for token in tokens {
            if token.position_increment == 0 {
                if last_stopped || slots.is_empty() && first_position.is_none() {
                    // Stacked on a stopped token, it goes with it.
                    continue;
                }
                if let Some(slot) = slots.last_mut()
                    && slot.word.is_some()
                {
                    slot.stacked.push(token);
                    continue;
                }
            }
            position = match first_position {
                None => token.position_increment.saturating_sub(1),
                Some(_) => position.saturating_add(token.position_increment),
            };
            gap = gap.saturating_add(token.position_increment.saturating_sub(1));
            if token.is_stopped() {
                gap = gap.saturating_add(1);
                last_stopped = true;
                stopped_end = Some(token.end_offset);
                first_position.get_or_insert(position);
                continue;
            }
            last_stopped = false;
            stopped_end = None;
            // Fillers sit just before the token, at most `most_fillers`: no
            // shingle with a word in it reaches a filler further away, so
            // more would change nothing, and a large gap would cost as much.
            // Before the first token, a filler stands only for a position
            // that is there.
            let room = if slots.is_empty() {
                first_position.map_or(0, |first| position - first)
            } else {
                usize::MAX
            };
            for _ in 0..gap.min(most_fillers).min(room) {
                slots.push(Slot::filler(token.start_offset));
            }
            gap = 0;
            first_position.get_or_insert(position);
            slots.push(Slot::word(token));
        }
        // Missing words after the last token end the last shingles.
        if let Some(last) = slots.iter().rev().find_map(|slot| slot.word.as_ref()) {
            let end = stopped_end.unwrap_or(last.end_offset);
            for _ in 0..gap.min(most_fillers) {
                slots.push(Slot::filler(end));
            }
        }

        let mut output: Vec<Token> = Vec::new();
        let mut shingles = 0usize;
        // The position of the next start, and whether one was emitted.
        let mut out_position = first_position.unwrap_or(0);
        let mut started = false;
        for start in 0..slots.len() {
            let mut first_here = true;
            let mut push = |mut token: Token, output: &mut Vec<Token>| {
                token.position_increment = if first_here {
                    if started {
                        out_position += 1;
                    }
                    1
                } else {
                    0
                };
                first_here = false;
                started = true;
                token.position = out_position;
                output.push(token);
            };
            if self.output_unigrams
                && let Some(word) = &slots[start].word
            {
                let mut word = word.clone();
                word.position_length = 1;
                push(word, &mut output);
                for stacked in &slots[start].stacked {
                    push(stacked.clone(), &mut output);
                }
            }
            for size in self.min_shingle_size..=self.max_shingle_size {
                if size > slots.len() - start {
                    break;
                }
                if let Some(shingle) = self.shingle(&slots, start, size) {
                    shingles += 1;
                    push(shingle, &mut output);
                }
            }
        }
        if !self.output_unigrams && self.output_unigrams_if_no_shingles && shingles == 0 {
            for (at, slot) in slots.into_iter().filter_map(|slot| slot.word).enumerate() {
                let mut word = slot;
                word.position_increment = 1;
                word.position_length = 1;
                word.position = first_position.unwrap_or(0) + at;
                output.push(word);
            }
        }
        Ok(Box::new(output.into_iter()))
    }

    fn name(&self) -> &'static str {
        "shingle"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::token_filter::stop::StopFilter;

    type Row = (String, usize, usize, usize, usize);

    /// The words of `text`, split at spaces, with their byte offsets.
    fn words(text: &str) -> Vec<Token> {
        let mut tokens = Vec::new();
        let mut start = 0;
        for (position, word) in text.split(' ').enumerate() {
            tokens.push(Token::with_offsets(
                word,
                position,
                start,
                start + word.len(),
            ));
            start += word.len() + 1;
        }
        tokens
    }

    fn sentence() -> Vec<Token> {
        words("red ripe apples fall from trees")
    }

    /// `(text, position increment, position length, start, end)` of each
    /// token `filter` gives for `tokens`.
    fn run(filter: &ShingleFilter, tokens: Vec<Token>) -> Vec<Row> {
        filter
            .filter(Box::new(tokens.into_iter()))
            .unwrap()
            .map(|t| {
                (
                    t.text,
                    t.position_increment,
                    t.position_length,
                    t.start_offset,
                    t.end_offset,
                )
            })
            .collect()
    }

    fn texts(filter: &ShingleFilter, tokens: Vec<Token>) -> Vec<String> {
        run(filter, tokens).into_iter().map(|row| row.0).collect()
    }

    fn row(text: &str, inc: usize, len: usize, start: usize, end: usize) -> Row {
        (text.to_string(), inc, len, start, end)
    }

    /// The defaults: shingles of 2 words, with unigrams.
    #[test]
    fn bigrams_follow_each_word() {
        let filter = ShingleFilter::new(2, 2).unwrap();
        assert_eq!(
            run(&filter, sentence()),
            [
                row("red", 1, 1, 0, 3),
                row("red ripe", 0, 2, 0, 8),
                row("ripe", 1, 1, 4, 8),
                row("ripe apples", 0, 2, 4, 15),
                row("apples", 1, 1, 9, 15),
                row("apples fall", 0, 2, 9, 20),
                row("fall", 1, 1, 16, 20),
                row("fall from", 0, 2, 16, 25),
                row("from", 1, 1, 21, 25),
                row("from trees", 0, 2, 21, 31),
                row("trees", 1, 1, 26, 31),
            ]
        );
    }

    /// Shingles of 2 and 3 words, shortest first.
    #[test]
    fn shingles_come_shortest_first() {
        let filter = ShingleFilter::new(2, 3).unwrap();
        let rows = run(&filter, sentence());
        let texts: Vec<&str> = rows.iter().map(|r| r.0.as_str()).collect();
        assert_eq!(
            &texts[..6],
            [
                "red",
                "red ripe",
                "red ripe apples",
                "ripe",
                "ripe apples",
                "ripe apples fall"
            ]
        );
        assert_eq!(&texts[texts.len() - 3..], ["from", "from trees", "trees"]);
        let lengths: Vec<usize> = rows.iter().map(|r| r.2).take(3).collect();
        assert_eq!(lengths, [1, 2, 3]);
    }

    /// Without unigrams, each position starts with its shortest shingle,
    /// and a shingle spans `words - min + 1` positions.
    #[test]
    fn without_unigrams_only_shingles_are_emitted() {
        let filter = ShingleFilter::new(2, 3).unwrap().output_unigrams(false);
        let rows = run(&filter, sentence());
        assert_eq!(
            &rows[..4],
            [
                row("red ripe", 1, 1, 0, 8),
                row("red ripe apples", 0, 2, 0, 15),
                row("ripe apples", 1, 1, 4, 15),
                row("ripe apples fall", 0, 2, 4, 20),
            ]
        );
        assert_eq!(rows.last().unwrap(), &row("from trees", 1, 1, 21, 31));
        assert_eq!(rows.len(), 9);
    }

    /// Without unigrams, a text too short for a shingle gives nothing,
    /// unless `output_unigrams_if_no_shingles`.
    #[test]
    fn a_text_too_short_for_a_shingle() {
        let one = || vec![Token::with_offsets("ice", 0, 0, 3)];
        let filter = ShingleFilter::new(2, 2).unwrap().output_unigrams(false);
        assert!(run(&filter, one()).is_empty());
        let filter = filter.output_unigrams_if_no_shingles(true);
        assert_eq!(run(&filter, one()), [row("ice", 1, 1, 0, 3)]);
        assert_eq!(texts(&filter, words("ice cream")), ["ice cream"]);
    }

    /// A position gap is filled with the filler, at most `max - 1` per gap;
    /// a filler takes the next word's start as its offsets, as in Lucene; a
    /// gram of fillers only is not emitted; each position emitted starts
    /// with an increment of 1.
    #[test]
    fn a_position_gap_is_filled() {
        let tokens = vec![
            Token::with_offsets("cream", 1, 4, 9),
            Token::with_offsets("crop", 4, 17, 21).with_position_increment(3),
        ];
        let filter = ShingleFilter::new(2, 2).unwrap();
        assert_eq!(
            run(&filter, tokens.clone()),
            [
                row("cream", 1, 1, 4, 9),
                row("cream _", 0, 2, 4, 17),
                row("_ crop", 1, 2, 17, 21),
                row("crop", 1, 1, 17, 21),
            ]
        );
        let filter = ShingleFilter::new(2, 3).unwrap();
        assert_eq!(
            texts(&filter, tokens),
            [
                "cream",
                "cream _",
                "cream _ _",
                "_ _ crop",
                "_ crop",
                "crop"
            ]
        );
    }

    /// Stop words a stop filter marks instead of removing become fillers,
    /// and are not emitted themselves; at the start and at the end too. A
    /// trailing filler ends where the last stop word does, as Lucene's ends
    /// at the end of the text.
    #[test]
    fn marked_stop_words_are_filled() {
        let stop = StopFilter::from_words(vec!["the", "of", "and"]).remove_stopped(false);
        let marked = |text: &str| -> Vec<Token> {
            stop.filter(Box::new(words(text).into_iter()))
                .unwrap()
                .collect()
        };
        let filter = ShingleFilter::new(2, 2).unwrap();
        assert_eq!(
            texts(&filter, marked("the cream of the crop and the")),
            ["_ cream", "cream", "cream _", "_ crop", "crop", "crop _"]
        );
        assert_eq!(
            run(&filter, marked("wizard of")),
            [row("wizard", 1, 1, 0, 6), row("wizard _", 0, 2, 0, 9)]
        );
    }

    /// The positions come from the increments, whatever `position` holds:
    /// a stream whose tokens all say position 0, or one whose stacked token
    /// says a later position than the next, gives positions that only grow.
    #[test]
    fn positions_come_from_the_increments() {
        let tokens = vec![Token::new("a", 0), Token::new("b", 0), Token::new("c", 0)];
        let filter = ShingleFilter::new(2, 2).unwrap();
        let positions: Vec<(String, usize)> = filter
            .filter(Box::new(tokens.into_iter()))
            .unwrap()
            .map(|t| (t.text, t.position))
            .collect();
        assert_eq!(
            positions,
            [
                ("a".to_string(), 0),
                ("a b".to_string(), 0),
                ("b".to_string(), 1),
                ("b c".to_string(), 1),
                ("c".to_string(), 2),
            ]
        );
        let stale = vec![
            Token::new("usa", 0),
            Token::new("united", 3).with_position_increment(0),
            Token::new("today", 1),
        ];
        assert_eq!(
            texts(&filter, stale),
            ["usa", "united", "usa today", "today"]
        );
    }

    /// A shingle's token type is `Shingle`; a unigram keeps its own, and
    /// spans 1 position.
    #[test]
    fn a_shingle_has_its_own_type() {
        let filter = ShingleFilter::new(2, 2).unwrap();
        let tokens = vec![
            Token::new("ice", 0).with_position_length(3),
            Token::new("cream", 1),
        ];
        let got: Vec<(Option<TokenType>, usize)> = filter
            .filter(Box::new(tokens.into_iter()))
            .unwrap()
            .map(|t| (t.metadata.and_then(|m| m.token_type), t.position_length))
            .collect();
        assert_eq!(got, [(None, 1), (Some(TokenType::Shingle), 2), (None, 1)]);
    }

    /// A stacked token (a synonym) is emitted after its token when unigrams
    /// are, and is not joined; with a stopped token, it is dropped.
    #[test]
    fn a_stacked_token_is_passed_through() {
        let stacked = || {
            vec![
                Token::new("ice", 0),
                Token::new("frozen", 0).with_position_increment(0),
                Token::new("cream", 1),
            ]
        };
        let filter = ShingleFilter::new(2, 2).unwrap();
        let rows: Vec<(String, usize)> = run(&filter, stacked())
            .into_iter()
            .map(|r| (r.0, r.1))
            .collect();
        assert_eq!(
            rows,
            [
                ("ice".to_string(), 1),
                ("frozen".to_string(), 0),
                ("ice cream".to_string(), 0),
                ("cream".to_string(), 1),
            ]
        );
        let without = ShingleFilter::new(2, 2).unwrap().output_unigrams(false);
        assert_eq!(texts(&without, stacked()), ["ice cream"]);
        let on_stopped = vec![
            Token::new("the", 0).stop(),
            Token::new("le", 0).with_position_increment(0),
            Token::new("cream", 1),
        ];
        assert_eq!(texts(&filter, on_stopped), ["_ cream", "cream"]);
    }

    /// The separator and the filler can be set.
    #[test]
    fn the_separator_and_the_filler_are_settings() {
        let tokens = vec![
            Token::new("cream", 0),
            Token::new("crop", 2).with_position_increment(2),
        ];
        let filter = ShingleFilter::new(2, 2)
            .unwrap()
            .output_unigrams(false)
            .token_separator("+")
            .filler_token("*");
        assert_eq!(texts(&filter, tokens), ["cream+*", "*+crop"]);
    }

    /// The sizes are checked as Elasticsearch checks them, and the largest
    /// sizes do not overflow.
    #[test]
    fn the_sizes_are_checked() {
        for (min, max, part) in [
            (1, 2, "min_shingle_size must be 2 or more"),
            (3, 2, "must not be below"),
            (2, 6, "at most 3 apart"),
        ] {
            let error = ShingleFilter::new(min, max).unwrap_err().to_string();
            assert!(error.contains(part), "{min} {max}: {error}");
        }
        assert!(ShingleFilter::new(2, 5).is_ok());
        assert_eq!(ShingleFilter::new(2, 2).unwrap().name(), "shingle");
        let huge = ShingleFilter::new(usize::MAX, usize::MAX).unwrap();
        assert_eq!(texts(&huge, sentence()).len(), 6);
    }
}
