//! Phrase query implementation for exact phrase matching.

use std::fmt::Debug;

use crate::error::Result;
use crate::lexical::query::matcher::{EmptyMatcher, Matcher};
use crate::lexical::query::scorer::{BM25Scorer, Scorer};
use crate::lexical::query::{HighlightTerm, Query};
use crate::lexical::reader::{LexicalIndexReader, PostingIterator};

/// A matcher over a phrase's matches, all found when it is built.
///
/// `PhraseQuery` matches a phrase of two or more terms with a
/// [`TwoPhasePhraseMatcher`] instead, which confirms a document only when
/// the search reaches it (Issue #579).
#[derive(Debug)]
pub struct PhraseMatcher {
    /// Matching document IDs with phrase frequencies.
    matches: Vec<PhraseMatch>,
    /// Current position in the matches.
    current_index: usize,
    /// Current document ID.
    current_doc_id: u64,
}

/// A phrase match in a specific document.
#[derive(Debug, Clone)]
pub struct PhraseMatch {
    /// Document ID.
    pub doc_id: u64,
    /// Number of phrase occurrences in this document.
    pub phrase_freq: u32,
    /// Positions where the phrase occurs.
    pub positions: Vec<u64>,
}

impl PhraseMatcher {
    /// Create a new phrase matcher.
    ///
    /// `positions` lists the phrase's positions in order, each with the
    /// terms any of which may appear there (see [`PhraseQuery::positions`]).
    pub fn new(
        reader: &dyn LexicalIndexReader,
        field: &str,
        positions: &[Vec<String>],
        slop: u32,
    ) -> Result<Self> {
        let matches = Self::find_phrase_matches(reader, field, positions, slop)?;
        Ok(Self::from_matches(matches))
    }

    /// Create a matcher over matches already found, sorted by document ID.
    pub(crate) fn from_matches(matches: Vec<PhraseMatch>) -> Self {
        let current_doc_id = if matches.is_empty() {
            u64::MAX // Invalid state when no matches
        } else {
            matches[0].doc_id
        };

        PhraseMatcher {
            matches,
            current_index: 0,
            current_doc_id,
        }
    }

    /// Find all documents containing the phrase, in document order.
    ///
    /// A term missing from the index only drops that alternative; the
    /// phrase can match nothing only when every alternative at some
    /// position is missing.
    ///
    /// The phrase positions' posting iterators are intersected first
    /// (Issue #579): they leapfrog to the documents that hold a term of
    /// every position, the position with the fewest documents leading, and
    /// only there are positions read, into one buffer per position reused
    /// across documents. A document indexed without positions, whose
    /// postings carry none, does not match.
    pub fn find_phrase_matches(
        reader: &dyn LexicalIndexReader,
        field: &str,
        positions: &[Vec<String>],
        slop: u32,
    ) -> Result<Vec<PhraseMatch>> {
        #[cfg(test)]
        test_hooks::record_matches_found();
        match positions {
            [] => return Ok(Vec::new()),
            [alternatives] if alternatives.len() == 1 => {
                return Self::find_single_term_matches(reader, field, &alternatives[0]);
            }
            _ => {}
        }

        let mut slots = Vec::with_capacity(positions.len());
        for alternatives in positions {
            match PhraseSlot::new(reader, field, alternatives)? {
                Some(slot) => slots.push(slot),
                None => return Ok(Vec::new()),
            }
        }
        // The order the slots are aligned in: the fewest documents first,
        // so the others skip furthest.
        let mut order: Vec<usize> = (0..slots.len()).collect();
        order.sort_by_key(|&slot| slots[slot].cost);

        let mut buffers: Vec<Vec<u64>> = vec![Vec::new(); slots.len()];
        let mut phrase_matches = Vec::new();
        let mut target = slots[order[0]].doc();
        while target != u64::MAX {
            // Move every slot to `target` or past it; a slot past it moves
            // the target, and the alignment starts over from there.
            let mut aligned = true;
            for &slot in &order {
                let doc = slots[slot].advance_to(target)?;
                if doc != target {
                    target = doc;
                    aligned = false;
                    break;
                }
            }
            if !aligned {
                continue;
            }

            // A slot without positions here (a document indexed without
            // them) rules the document out; the rest are not read.
            let mut complete = true;
            for (slot, buffer) in slots.iter().zip(&mut buffers) {
                slot.positions_into(target, buffer)?;
                if buffer.is_empty() {
                    complete = false;
                    break;
                }
            }
            if complete {
                let phrase_positions = Self::find_phrase_positions(&buffers, slop);
                if !phrase_positions.is_empty() {
                    phrase_matches.push(PhraseMatch {
                        doc_id: target,
                        phrase_freq: phrase_positions.len() as u32,
                        positions: phrase_positions,
                    });
                }
            }
            target = match target.checked_add(1) {
                Some(next) => slots[order[0]].advance_to(next)?,
                None => u64::MAX,
            };
        }
        Ok(phrase_matches)
    }

    /// Match a one-term phrase straight from the term's posting list.
    ///
    /// A single term has no adjacency to check, so every document holding
    /// it matches, `term_freq` times. Requiring positions instead would
    /// find nothing in a field indexed with `term_vectors: false` (#1247),
    /// whose `positions` stay empty. Where positions are stored, their
    /// count is the term frequency, so the phrase frequency, and therefore
    /// the score, is the same either way.
    fn find_single_term_matches(
        reader: &dyn LexicalIndexReader,
        field: &str,
        term: &str,
    ) -> Result<Vec<PhraseMatch>> {
        let Some(mut iter) = reader.postings(field, term)? else {
            return Ok(Vec::new());
        };

        let mut matches = Vec::new();
        while iter.next()? {
            let doc_id = iter.doc_id();
            if doc_id == u64::MAX {
                break;
            }
            matches.push(PhraseMatch {
                doc_id,
                phrase_freq: u32::try_from(iter.term_freq()).unwrap_or(u32::MAX),
                positions: iter.positions()?,
            });
        }
        Ok(matches)
    }

    /// Find valid phrase positions within a document.
    ///
    /// `slots` holds, per phrase position, the sorted positions of its
    /// alternatives in this document. Returns the starting positions of
    /// valid phrases.
    fn find_phrase_positions(slots: &[Vec<u64>], slop: u32) -> Vec<u64> {
        let Some((first, rest)) = slots.split_first() else {
            return Vec::new();
        };
        first
            .iter()
            .copied()
            .filter(|&start_pos| Self::phrase_end(rest, start_pos, slop).is_some())
            .collect()
    }

    /// The number of the phrase's matches in a document, and the frequency
    /// to score it with: the sum of the matches' weights, each `1 / (1 +
    /// slack)` as Lucene weighs a sloppy match (Issue #579). The slack is how
    /// far the match's last position is past where an exact match would end,
    /// so an exact match weighs 1. `slots` is as for
    /// [`Self::find_phrase_positions`].
    pub(crate) fn phrase_frequency(slots: &[Vec<u64>], slop: u32) -> (u32, f32) {
        let Some((first, rest)) = slots.split_first() else {
            return (0, 0.0);
        };
        let mut count = 0_u32;
        let mut weight = 0.0_f32;
        for &start in first {
            if let Some(end) = Self::phrase_end(rest, start, slop) {
                let slack = end - start - rest.len() as u64;
                count += 1;
                weight += 1.0 / (1.0 + slack as f32);
            }
        }
        (count, weight)
    }

    /// The last position of the phrase starting at `start_pos`, if the
    /// phrase positions after the first (`rest`) follow it: each must occur
    /// at the first position within `slop` after the previous one's.
    fn phrase_end(rest: &[Vec<u64>], start_pos: u64, slop: u32) -> Option<u64> {
        let mut previous = start_pos;
        for positions in rest {
            previous = next_in_window(positions, previous, slop)?;
        }
        Some(previous)
    }
}

/// One phrase position's alternatives, read together (Issue #579): the
/// slot is on the smallest document any of its alternatives is on.
#[derive(Debug)]
struct PhraseSlot {
    /// The posting iterator of each alternative, while it has postings
    /// left; each is on a posting.
    alternatives: Vec<Box<dyn PostingIterator>>,
    /// The alternatives' postings, which order the slots' alignment.
    cost: u64,
}

impl PhraseSlot {
    /// The slot of `alternatives`, each on its first posting, or `None`
    /// when none of them has a posting in the index: the phrase then
    /// matches nothing.
    fn new(
        reader: &dyn LexicalIndexReader,
        field: &str,
        alternatives: &[String],
    ) -> Result<Option<Self>> {
        let mut iterators = Vec::with_capacity(alternatives.len());
        for term in alternatives {
            let Some(mut iterator) = reader.postings(field, term)? else {
                continue;
            };
            if iterator.next()? && iterator.doc_id() != u64::MAX {
                iterators.push(iterator);
            }
        }
        if iterators.is_empty() {
            return Ok(None);
        }
        let cost = iterators.iter().map(|iterator| iterator.cost()).sum();
        Ok(Some(PhraseSlot {
            alternatives: iterators,
            cost,
        }))
    }

    /// The document the slot is on, or `u64::MAX` once every alternative
    /// is exhausted.
    fn doc(&self) -> u64 {
        self.alternatives
            .iter()
            .map(|iterator| iterator.doc_id())
            .min()
            .unwrap_or(u64::MAX)
    }

    /// Move every alternative before `target` to `target` or past it,
    /// dropping the ones that run out, and return [`Self::doc`].
    fn advance_to(&mut self, target: u64) -> Result<u64> {
        let mut index = 0;
        while index < self.alternatives.len() {
            let iterator = &mut self.alternatives[index];
            if iterator.doc_id() < target
                && !(iterator.skip_to(target)? && iterator.doc_id() != u64::MAX)
            {
                self.alternatives.swap_remove(index);
                continue;
            }
            index += 1;
        }
        Ok(self.doc())
    }

    /// Put the slot's positions in `doc`, which it must be on, into `out`
    /// in place of what `out` held: the positions of every alternative on
    /// `doc`, sorted, each once, as stacked alternatives (synonyms) share
    /// positions.
    fn positions_into(&self, doc: u64, out: &mut Vec<u64>) -> Result<()> {
        out.clear();
        let mut on_doc = 0;
        for iterator in &self.alternatives {
            if iterator.doc_id() == doc {
                iterator.positions_into(out)?;
                on_doc += 1;
            }
        }
        if on_doc > 1 || !out.is_sorted() {
            out.sort_unstable();
        }
        out.dedup();
        Ok(())
    }
}

/// A phrase matcher in two phases (Issue #579), as Lucene and Tantivy match
/// a phrase.
///
/// The approximation is the conjunction of the phrase's positions: a
/// document that holds a term of every position, found by aligning their
/// posting iterators, the position with the fewest documents leading. A
/// candidate's positions are read and checked only as [`Matcher::next`] or
/// [`Matcher::skip_to`] moves the matcher: it checks its candidates in
/// document order from where it is moved, up to its next match, and reads
/// none of the candidates a move skips. No match is found before the search
/// asks for one.
///
/// It is two-phase (see [`Matcher::is_two_phase`], Issue #579's option C):
/// a conjunction, an exclusion or a scorer moves it by its approximation and
/// checks its positions only where every clause's approximation agrees. An
/// approximate move moves each slot once, and when they do not line up it
/// stops on the first document past the target that a slot is on, a lower
/// bound of the next candidate, as Tantivy's `seek_danger` does;
/// [`Matcher::approximation_on_doc`] moves the slots behind it there.
/// [`TwoPhasePhraseMatcher::approximate`] makes one that is not moved to
/// its first match, for such a consumer.
///
/// Unlike [`PhraseMatcher`], it reads the positions of a one-term phrase
/// too, so it matches nothing in a field indexed without them;
/// `PhraseQuery` matches a one-term phrase with a [`PhraseMatcher`].
///
/// The phrase's score needs no match up front: `PhraseQuery` scores with
/// the sum of its positions' IDFs and each document's own length, and this
/// matcher reports the document's weighted phrase frequency, each match
/// weighing `1 / (1 + slack)` (see [`PhraseQuery`]'s scoring), through
/// [`Matcher::weighted_term_freq`].
#[derive(Debug)]
pub struct TwoPhasePhraseMatcher {
    /// One slot per phrase position.
    slots: Vec<PhraseSlot>,
    /// The order the slots are aligned in: the fewest documents first, so
    /// the others skip furthest.
    order: Vec<usize>,
    /// One positions buffer per slot, reused across documents.
    buffers: Vec<Vec<u64>>,
    /// Maximum distance between the phrase's terms (0 for an exact phrase).
    slop: u32,
    /// The current match, or `u64::MAX` once there is none left. After an
    /// approximate move, a candidate or a lower bound of the next one, not
    /// confirmed (Issue #579).
    doc: u64,
    /// Whether `doc` is a confirmed match.
    confirmed: bool,
    /// Whether every slot is on `doc`, which makes it a candidate.
    aligned: bool,
    /// The current match's number of phrase matches; 0 while `doc` is not
    /// confirmed.
    count: u32,
    /// The current match's weighted phrase frequency; 0 while `doc` is not
    /// confirmed.
    weight: f32,
    /// The documents of the position with the fewest: an upper bound on
    /// the phrase's matches.
    cost: u64,
    /// The expected cost of checking a candidate's positions (see
    /// [`Matcher::match_cost`]).
    match_cost: f32,
}

impl TwoPhasePhraseMatcher {
    /// Create a matcher on the phrase's first match.
    ///
    /// `positions` lists the phrase's positions in order, each with the
    /// terms any of which may appear there (see [`PhraseQuery::positions`]).
    /// A position none of whose terms is in the index leaves the matcher
    /// with no match.
    ///
    /// # Errors
    ///
    /// Returns an error if a term's postings, or a candidate's positions,
    /// cannot be read.
    pub fn new(
        reader: &dyn LexicalIndexReader,
        field: &str,
        positions: &[Vec<String>],
        slop: u32,
    ) -> Result<Self> {
        let mut matcher = Self::unpositioned(reader, field, positions, slop)?;
        if matcher.doc != u64::MAX {
            matcher.seek_from(matcher.doc)?;
        }
        Ok(matcher)
    }

    /// Create a matcher for a consumer that moves it in two phases (see
    /// [`Matcher::is_two_phase`]): on its first candidate, or a lower bound
    /// of it, not moved to its first match, whose positions it reads only
    /// when asked (Issue #579).
    ///
    /// # Errors
    ///
    /// Returns an error if a term's postings cannot be read.
    pub fn approximate(
        reader: &dyn LexicalIndexReader,
        field: &str,
        positions: &[Vec<String>],
        slop: u32,
    ) -> Result<Self> {
        let mut matcher = Self::unpositioned(reader, field, positions, slop)?;
        if matcher.doc != u64::MAX {
            matcher.approximate_from(matcher.doc)?;
        }
        Ok(matcher)
    }

    /// The matcher with `match_cost` as the expected cost of checking a
    /// candidate's positions (see [`Matcher::match_cost`]). The default is
    /// 256 for each of the phrase's terms, the fixed part of Lucene's cost
    /// of a term's positions.
    pub fn with_match_cost(mut self, match_cost: f32) -> Self {
        self.match_cost = match_cost;
        self
    }

    /// The matcher with its slots on their first postings, on the first
    /// document of the slot with the fewest, or with no document when a
    /// position has no term in the index.
    fn unpositioned(
        reader: &dyn LexicalIndexReader,
        field: &str,
        positions: &[Vec<String>],
        slop: u32,
    ) -> Result<Self> {
        let mut slots = Vec::with_capacity(positions.len());
        let mut matchable = !positions.is_empty();
        for alternatives in positions {
            match PhraseSlot::new(reader, field, alternatives)? {
                Some(slot) => slots.push(slot),
                None => {
                    matchable = false;
                    break;
                }
            }
        }
        let mut order: Vec<usize> = (0..slots.len()).collect();
        order.sort_by_key(|&slot| slots[slot].cost);
        let cost = order.first().map_or(0, |&slot| slots[slot].cost);
        let doc = match order.first() {
            Some(&first) if matchable => slots[first].doc(),
            _ => u64::MAX,
        };
        let buffers = vec![Vec::new(); slots.len()];
        let terms: usize = positions.iter().map(Vec::len).sum();
        Ok(TwoPhasePhraseMatcher {
            slots,
            order,
            buffers,
            slop,
            doc,
            confirmed: false,
            aligned: false,
            count: 0,
            weight: 0.0,
            cost,
            match_cost: DEFAULT_TERM_POSITIONS_COST * terms as f32,
        })
    }

    /// Move to the first match at or after `target`, or past the last one,
    /// writing the matcher's fields only where it ends. An error leaves it
    /// on its document, in the state it was in there: a confirmed match
    /// stays one, and one not confirmed is confirmed again from its slots.
    fn seek_from(&mut self, mut target: u64) -> Result<bool> {
        if !self.confirmed {
            // The slots are about to move off the document.
            self.aligned = false;
        }
        loop {
            if target == u64::MAX {
                self.doc = u64::MAX;
                self.unconfirm();
                return Ok(false);
            }
            // Move every slot to `target` or past it; a slot past it moves
            // the target, and the alignment starts over from there.
            let mut aligned = true;
            for &slot in &self.order {
                let doc = self.slots[slot].advance_to(target)?;
                if doc != target {
                    target = doc;
                    aligned = false;
                    break;
                }
            }
            if !aligned {
                continue;
            }
            if let Some((count, weight)) = self.phrase_frequency_at(target)? {
                self.doc = target;
                self.confirmed = true;
                self.aligned = true;
                self.count = count;
                self.weight = weight;
                return Ok(true);
            }
            target = target.saturating_add(1);
        }
    }

    /// Move the approximation to `target` or past it: each slot once, the
    /// slot with the fewest postings first. On the first slot past
    /// `target`, stop there, on a lower bound of the next candidate, with
    /// the slots after it not moved (Issue #579). The document is not
    /// confirmed.
    fn approximate_from(&mut self, target: u64) -> Result<u64> {
        self.unconfirm();
        if target == u64::MAX {
            self.doc = u64::MAX;
            return Ok(u64::MAX);
        }
        for &slot in &self.order {
            let doc = self.slots[slot].advance_to(target)?;
            if doc != target {
                self.doc = doc;
                return Ok(doc);
            }
        }
        self.doc = target;
        self.aligned = true;
        Ok(target)
    }

    /// Whether every slot is on `doc`, moving the slots behind it there; a
    /// slot that goes past it leaves `doc` as it is, a lower bound still.
    fn align_on_doc(&mut self) -> Result<bool> {
        if self.aligned {
            return Ok(true);
        }
        let target = self.doc;
        for &slot in &self.order {
            if self.slots[slot].advance_to(target)? != target {
                return Ok(false);
            }
        }
        self.aligned = true;
        Ok(true)
    }

    /// The phrase frequency and weight of `doc`, on which every slot is,
    /// read from its positions, or `None` when they hold no match. A slot
    /// without positions there (a document indexed without them) rules it
    /// out; the rest are not read.
    #[inline(always)]
    fn phrase_frequency_at(&mut self, doc: u64) -> Result<Option<(u32, f32)>> {
        #[cfg(test)]
        test_hooks::record_candidate_checked();
        for (slot, buffer) in self.slots.iter().zip(&mut self.buffers) {
            slot.positions_into(doc, buffer)?;
            if buffer.is_empty() {
                return Ok(None);
            }
        }
        let (count, weight) = PhraseMatcher::phrase_frequency(&self.buffers, self.slop);
        Ok((count > 0).then_some((count, weight)))
    }

    /// Forget the current document's confirmation, its alignment and its
    /// frequencies.
    fn unconfirm(&mut self) {
        self.confirmed = false;
        self.aligned = false;
        self.count = 0;
        self.weight = 0.0;
    }
}

/// The fixed part of the cost of a term's positions in a candidate, as
/// Lucene's `PhraseQuery.TERM_POSNS_SEEK_OPS_PER_DOC`.
pub(crate) const DEFAULT_TERM_POSITIONS_COST: f32 = 256.0;

/// The cost of each of a term's positions in a candidate, as Lucene's
/// `PhraseQuery.TERM_OPS_PER_POS`.
const TERM_POSITION_COST: f32 = 7.0;

impl Matcher for TwoPhasePhraseMatcher {
    fn doc_id(&self) -> u64 {
        self.doc
    }

    fn next(&mut self) -> Result<bool> {
        if self.doc == u64::MAX {
            return Ok(false);
        }
        self.seek_from(self.doc + 1)
    }

    /// Move to the first match at or after `target`. On a document not
    /// confirmed, at or past `target`, the search starts from that
    /// document.
    fn skip_to(&mut self, target: u64) -> Result<bool> {
        if self.doc == u64::MAX {
            return Ok(false);
        }
        if self.doc >= target && self.confirmed {
            return Ok(true);
        }
        self.seek_from(target.max(self.doc))
    }

    fn is_two_phase(&self) -> bool {
        true
    }

    fn approximate_next(&mut self) -> Result<u64> {
        if self.doc == u64::MAX {
            return Ok(u64::MAX);
        }
        self.approximate_from(self.doc + 1)
    }

    fn approximate_advance(&mut self, target: u64) -> Result<u64> {
        if self.doc >= target {
            return Ok(self.doc);
        }
        self.approximate_from(target)
    }

    fn approximation_on_doc(&mut self) -> Result<bool> {
        if self.doc == u64::MAX {
            return Ok(false);
        }
        if self.confirmed {
            return Ok(true);
        }
        self.align_on_doc()
    }

    fn matches(&mut self) -> Result<bool> {
        if self.doc == u64::MAX {
            return Ok(false);
        }
        if self.confirmed {
            return Ok(true);
        }
        if !self.align_on_doc()? {
            return Ok(false);
        }
        match self.phrase_frequency_at(self.doc)? {
            Some((count, weight)) => {
                self.confirmed = true;
                self.count = count;
                self.weight = weight;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    fn match_cost(&self) -> f32 {
        self.match_cost
    }

    fn cost(&self) -> u64 {
        self.cost
    }

    fn is_exhausted(&self) -> bool {
        self.doc == u64::MAX
    }

    /// The current match's number of phrase matches.
    fn term_freq(&self) -> u64 {
        u64::from(self.count)
    }

    /// The current match's phrase frequency to score with, each sloppy
    /// match weighing `1 / (1 + slack)`.
    fn weighted_term_freq(&self) -> f32 {
        self.weight
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Counts what a test asks about phrase matching (Issue #579).
#[cfg(test)]
pub(crate) mod test_hooks {
    use std::cell::Cell;

    thread_local! {
        static MATCHES_FOUND: Cell<usize> = const { Cell::new(0) };
        static CANDIDATES_CHECKED: Cell<usize> = const { Cell::new(0) };
    }

    /// Count one call of `PhraseMatcher::find_phrase_matches`.
    pub(super) fn record_matches_found() {
        MATCHES_FOUND.with(|count| count.set(count.get() + 1));
    }

    /// Calls of `PhraseMatcher::find_phrase_matches` on this thread so far.
    pub(crate) fn matches_found() -> usize {
        MATCHES_FOUND.with(Cell::get)
    }

    /// Count one candidate whose positions a `TwoPhasePhraseMatcher` checks.
    pub(crate) fn record_candidate_checked() {
        CANDIDATES_CHECKED.with(|count| count.set(count.get() + 1));
    }

    /// Candidates whose positions `TwoPhasePhraseMatcher`s checked on this
    /// thread so far.
    pub(crate) fn candidates_checked() -> usize {
        CANDIDATES_CHECKED.with(Cell::get)
    }
}

/// The next phrase position's occurrence after one at `previous`: the
/// first of the sorted `occurrences` in `previous + 1 ..= previous + 1 +
/// slop`. A phrase always continues from the earliest one.
pub(crate) fn next_in_window(occurrences: &[u64], previous: u64, slop: u32) -> Option<u64> {
    let expected = previous + 1;
    let index = occurrences.partition_point(|&position| position < expected);
    occurrences
        .get(index)
        .copied()
        .filter(|&position| position <= expected + u64::from(slop))
}

impl Matcher for PhraseMatcher {
    /// The current match's phrase frequency, which the phrase's
    /// `BM25Scorer` scores (Issue #579).
    fn term_freq(&self) -> u64 {
        self.matches
            .get(self.current_index)
            .map_or(0, |phrase_match| u64::from(phrase_match.phrase_freq))
    }

    /// The current match's phrase frequency.
    fn weighted_term_freq(&self) -> f32 {
        self.term_freq() as f32
    }

    fn doc_id(&self) -> u64 {
        if self.current_index >= self.matches.len() {
            u64::MAX
        } else {
            self.current_doc_id
        }
    }

    fn next(&mut self) -> Result<bool> {
        if self.current_index >= self.matches.len() {
            return Ok(false);
        }

        self.current_index += 1;

        if self.current_index >= self.matches.len() {
            self.current_doc_id = u64::MAX;
            Ok(false)
        } else {
            self.current_doc_id = self.matches[self.current_index].doc_id;
            Ok(true)
        }
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        if self.matches.is_empty() {
            return Ok(false);
        }

        // Find the first match >= target
        while self.current_index < self.matches.len()
            && self.matches[self.current_index].doc_id < target
        {
            self.current_index += 1;
        }

        if self.current_index >= self.matches.len() {
            self.current_doc_id = u64::MAX;
            Ok(false)
        } else {
            self.current_doc_id = self.matches[self.current_index].doc_id;
            Ok(true)
        }
    }

    fn is_exhausted(&self) -> bool {
        self.current_index >= self.matches.len()
    }

    fn cost(&self) -> u64 {
        self.matches.len() as u64
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A query that matches documents containing an exact phrase.
///
/// A phrase query finds documents where the specified terms appear
/// in the exact order with no other terms between them.
///
/// Each phrase position may also hold several alternative terms, any of
/// which matches there (Lucene's `MultiPhraseQuery`). The query parser
/// builds such a phrase when the analyzer stacks synonyms on a word.
///
/// # Scoring
///
/// A phrase scores with BM25, as Lucene and Tantivy score one (Issue #579):
/// its IDF is the sum of its positions' IDFs, its term frequency the
/// document's phrase frequency, and its length the document's own. A
/// position's alternative terms count as one term of their largest document
/// frequency, as [`SynonymQuery`](super::synonym::SynonymQuery) blends its
/// terms. A match within the slop weighs `1 / (1 + slack)`, where the slack
/// is how far its last position is past where an exact match would end, as
/// Lucene weighs a sloppy match; an exact match weighs 1. The IDF does not
/// depend on the documents the phrase matches, so no match is found up
/// front: the matcher checks its candidates as the search moves it
/// ([`TwoPhasePhraseMatcher`]).
#[derive(Debug, Clone)]
pub struct PhraseQuery {
    /// The field to search in.
    field: String,
    /// The phrase's positions, in order, each with its alternative terms.
    positions: Vec<Vec<String>>,
    /// The boost factor for this query.
    boost: f32,
    /// Optional slop - maximum allowed distance between terms (0 = exact phrase).
    slop: u32,
    /// The phrase's statistics, frozen by [`Query::rewrite`] against the
    /// whole index, so that a search split by segment scores every segment
    /// alike; `None` finds them from the reader the scorer is built on.
    stats: Option<PhraseStats>,
}

/// A phrase's statistics for its BM25 score (Issue #579), shared with
/// `GraphPhraseQuery`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PhraseStats {
    /// The sum of the positions' IDFs.
    pub(crate) idf: f32,
    /// An upper bound on the documents the phrase matches: the smallest of
    /// the positions' document frequencies. It is 0 exactly when the phrase
    /// can match nothing, a position having no term in the index.
    pub(crate) doc_freq: u64,
    /// The expected cost of checking a candidate's positions (Issue #579),
    /// as Lucene's: for each term in the index, 256 plus 7 for each of its
    /// occurrences in a document that holds it, on average.
    pub(crate) match_cost: f32,
}

impl PhraseStats {
    /// The phrase's BM25 scorer, of the term frequency its matcher reports,
    /// with `boost`, at each document's own length in `field` (Issue #579).
    ///
    /// # Errors
    ///
    /// Returns an error when the field's statistics or lengths cannot be
    /// read, such as from a corrupt or pre-`.norms` segment.
    pub(crate) fn scorer(
        &self,
        reader: &dyn LexicalIndexReader,
        field: &str,
        boost: f32,
    ) -> Result<BM25Scorer> {
        // A field with no statistics already gets a default average; an error
        // must reach the caller instead.
        let avg_field_length = reader.field_statistics(field)?.avg_field_length;
        // The document frequency only tells the scorer whether the phrase can
        // match at all: a scorer of none scores 0. The IDF is the phrase's.
        Ok(BM25Scorer::new(
            self.doc_freq,
            0,
            0,
            avg_field_length,
            reader.doc_count(),
            boost,
        )
        .with_idf(self.idf)
        .with_field_lengths(reader.field_lengths(field)?))
    }
}

impl PhraseQuery {
    /// Create a new phrase query with one term per position.
    pub fn new<S: Into<String>>(field: S, terms: Vec<String>) -> Self {
        Self::from_positions(field, terms.into_iter().map(|term| vec![term]).collect())
    }

    /// Create a phrase query whose positions each hold the given
    /// alternative terms.
    pub(crate) fn from_positions<S: Into<String>>(field: S, positions: Vec<Vec<String>>) -> Self {
        PhraseQuery {
            field: field.into(),
            positions,
            boost: 1.0,
            slop: 0,
            stats: None,
        }
    }

    /// Create a phrase query from a phrase string.
    pub fn from_phrase<S: Into<String>>(field: S, phrase: &str) -> Self {
        let terms: Vec<String> = phrase.split_whitespace().map(|s| s.to_string()).collect();
        Self::new(field, terms)
    }

    /// Set the boost factor for this query.
    pub fn with_boost(mut self, boost: f32) -> Self {
        self.boost = boost;
        self
    }

    /// Set the slop (maximum distance between terms).
    ///
    /// A slop of 0 means exact phrase match.
    /// A slop of 1 allows one word between phrase terms.
    pub fn with_slop(mut self, slop: u32) -> Self {
        self.slop = slop;
        self
    }

    /// Get the field name.
    pub fn field(&self) -> &str {
        &self.field
    }

    /// Get the phrase's positions, in order, each with its alternative
    /// terms. A phrase built by [`Self::new`] has one term per position.
    pub fn positions(&self) -> &[Vec<String>] {
        &self.positions
    }

    /// Get the slop value.
    pub fn slop(&self) -> u32 {
        self.slop
    }
}

impl PhraseQuery {
    /// The phrase's statistics: frozen ones, or else those of `reader`
    /// (Issue #579). A position's IDF is that of its alternatives' largest
    /// document frequency, as `SynonymQuery` blends its terms.
    fn statistics(&self, reader: &dyn LexicalIndexReader) -> Result<PhraseStats> {
        if let Some(stats) = self.stats {
            return Ok(stats);
        }
        let total_docs = reader.doc_count();
        let mut idf = 0.0_f32;
        let mut smallest = u64::MAX;
        let mut match_cost = 0.0_f32;
        for alternatives in &self.positions {
            let mut doc_freq = 0_u64;
            for term in alternatives {
                if let Some(info) = reader.term_info(&self.field, term)? {
                    doc_freq = doc_freq.max(info.doc_freq);
                    match_cost += term_positions_cost(info.total_freq, info.doc_freq);
                }
            }
            idf += BM25Scorer::compute_idf(doc_freq, total_docs);
            smallest = smallest.min(doc_freq);
        }
        Ok(PhraseStats {
            idf,
            doc_freq: if self.positions.is_empty() {
                0
            } else {
                smallest
            },
            match_cost,
        })
    }

    /// The expected cost of checking a candidate's positions: the frozen
    /// one, or else the default of [`TwoPhasePhraseMatcher::with_match_cost`].
    fn match_cost(&self) -> Option<f32> {
        self.stats.map(|stats| stats.match_cost)
    }
}

/// The cost of a term's positions in a document that holds it, as Lucene's
/// `PhraseQuery.termPositionsCost`: 256, plus 7 for each of its occurrences
/// there, on average.
pub(crate) fn term_positions_cost(total_freq: u64, doc_freq: u64) -> f32 {
    let occurrences = if doc_freq == 0 {
        0.0
    } else {
        total_freq as f32 / doc_freq as f32
    };
    DEFAULT_TERM_POSITIONS_COST + occurrences * TERM_POSITION_COST
}

impl Query for PhraseQuery {
    /// A [`TwoPhasePhraseMatcher`], which confirms a document only when the
    /// search reaches it; a one-term phrase is matched straight from the
    /// term's postings ([`PhraseMatcher`]).
    fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
        match self.positions.as_slice() {
            [] => Ok(Box::new(EmptyMatcher::new())),
            [alternatives] if alternatives.len() == 1 => Ok(Box::new(PhraseMatcher::new(
                reader,
                &self.field,
                &self.positions,
                self.slop,
            )?)),
            _ => {
                let mut matcher =
                    TwoPhasePhraseMatcher::new(reader, &self.field, &self.positions, self.slop)?;
                if let Some(match_cost) = self.match_cost() {
                    matcher = matcher.with_match_cost(match_cost);
                }
                Ok(Box::new(matcher))
            }
        }
    }

    /// A [`TwoPhasePhraseMatcher`] not moved to its first match (Issue
    /// #579), for a consumer that moves it in two phases; `None` for a
    /// phrase of no position or of one term, whose matcher is not
    /// two-phase.
    fn two_phase_matcher(
        &self,
        reader: &dyn LexicalIndexReader,
    ) -> Result<Option<Box<dyn Matcher>>> {
        match self.positions.as_slice() {
            [] => return Ok(None),
            [alternatives] if alternatives.len() == 1 => return Ok(None),
            _ => {}
        }
        let mut matcher =
            TwoPhasePhraseMatcher::approximate(reader, &self.field, &self.positions, self.slop)?;
        if let Some(match_cost) = self.match_cost() {
            matcher = matcher.with_match_cost(match_cost);
        }
        Ok(Some(Box::new(matcher)))
    }

    /// The phrase's BM25 scorer (see [Scoring](PhraseQuery#scoring)), which
    /// needs none of the phrase's matches.
    fn scorer(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
        if self.positions.is_empty() || reader.doc_count() == 0 {
            return Ok(Box::new(BM25Scorer::new(0, 0, 0, 1.0, 1, self.boost)));
        }
        Ok(Box::new(self.statistics(reader)?.scorer(
            reader,
            &self.field,
            self.boost,
        )?))
    }

    /// Freeze the phrase's statistics against `reader`, the whole index's
    /// reader, before a search splits by segment (Issue #579), as
    /// `SynonymQuery` freezes its blended ones: a segment's view would see
    /// only its own document frequencies. A frozen query, or one rewritten
    /// against a reader that is not an inverted index's, stays as it is, so
    /// that a second `rewrite` changes nothing.
    fn rewrite(&self, reader: &dyn LexicalIndexReader) -> Result<Option<Box<dyn Query>>> {
        if self.stats.is_some() || self.positions.is_empty() {
            return Ok(None);
        }
        if reader
            .as_any()
            .downcast_ref::<crate::lexical::index::inverted::reader::InvertedIndexReader>()
            .is_none()
        {
            return Ok(None);
        }
        let mut rewritten = self.clone();
        rewritten.stats = Some(self.statistics(reader)?);
        Ok(Some(Box::new(rewritten)))
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    fn description(&self) -> String {
        format!(
            "PhraseQuery(field:{}, positions:{:?}, slop:{})",
            self.field, self.positions, self.slop
        )
    }

    fn clone_box(&self) -> Box<dyn Query> {
        Box::new(self.clone())
    }

    fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
        Ok(self.positions.is_empty())
    }

    fn cost(&self, _reader: &dyn LexicalIndexReader) -> Result<u64> {
        let terms: usize = self.positions.iter().map(Vec::len).sum();
        Ok(terms as u64 * 100) // Rough estimate
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn field(&self) -> Option<&str> {
        Some(&self.field)
    }

    fn collect_positional_field_refs(&self, out: &mut std::collections::HashSet<String>) {
        if self.positions.len() >= 2 {
            out.insert(self.field.clone());
        }
    }

    fn collect_highlight_terms(&self, field: Option<&str>, out: &mut Vec<HighlightTerm>) {
        if !self.positions.is_empty() && field.is_none_or(|f| f == self.field) {
            out.push(HighlightTerm::Phrase {
                positions: self.positions.clone(),
                slop: self.slop,
            });
        }
    }

    fn cache_key(&self) -> Option<String> {
        // Field + ordered positions + slop determine the matched set; boost
        // is score-only and excluded. `{:?}` on the nested vectors is
        // unambiguous.
        Some(format!(
            "phrase|{:?}|{:?}|{}",
            self.field, self.positions, self.slop
        ))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use super::*;
    use crate::analysis::analyzer::analyzer::Analyzer;
    use crate::analysis::analyzer::pipeline::PipelineAnalyzer;
    use crate::analysis::synonym::dictionary::SynonymDictionary;
    use crate::analysis::token_filter::synonym_graph::SynonymGraphFilter;
    use crate::analysis::tokenizer::whitespace::WhitespaceTokenizer;
    use crate::data::Document;
    use crate::lexical::index::LexicalIndex;
    use crate::lexical::index::config::InvertedIndexConfig;
    use crate::lexical::index::inverted::InvertedIndex;
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

    fn whitespace_analyzer() -> PipelineAnalyzer {
        PipelineAnalyzer::new(Arc::new(WhitespaceTokenizer::new()))
    }

    /// Index each text as one document of field `body`; doc ids follow the
    /// order of `texts`.
    fn index(analyzer: Arc<dyn Analyzer>, texts: &[&str]) -> Arc<dyn LexicalIndexReader> {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            analyzer,
            ..Default::default()
        };
        let index = InvertedIndex::create(storage, config).unwrap();
        let mut writer = index.writer().unwrap();
        for text in texts {
            writer
                .add_document(Document::builder().add_text("body", *text).build())
                .unwrap();
        }
        writer.commit().unwrap();
        index.reader().unwrap()
    }

    fn slots(positions: &[&[&str]]) -> Vec<Vec<String>> {
        positions
            .iter()
            .map(|alternatives| alternatives.iter().map(|t| t.to_string()).collect())
            .collect()
    }

    fn matches(
        reader: &dyn LexicalIndexReader,
        positions: &[&[&str]],
        slop: u32,
    ) -> Vec<(u64, u32)> {
        PhraseMatcher::find_phrase_matches(reader, "body", &slots(positions), slop)
            .unwrap()
            .into_iter()
            .map(|m| (m.doc_id, m.phrase_freq))
            .collect()
    }

    const DOGS: &[&str] = &[
        "a big dog",
        "a large dog",
        "a huge cat",
        "a big cat",
        "a very large dog",
    ];

    /// The matching before Issue #579, kept as the reference the new one
    /// must agree with: every posting of every alternative, gathered per
    /// document in a map, then sorted, deduplicated and checked.
    fn reference_matches(
        reader: &dyn LexicalIndexReader,
        field: &str,
        positions: &[Vec<String>],
        slop: u32,
    ) -> Vec<(u64, u32, Vec<u64>, f32)> {
        if let [alternatives] = positions
            && alternatives.len() == 1
        {
            let Some(mut iter) = reader.postings(field, &alternatives[0]).unwrap() else {
                return Vec::new();
            };
            let mut matches = Vec::new();
            while iter.next().unwrap() {
                let freq = u32::try_from(iter.term_freq()).unwrap_or(u32::MAX);
                matches.push((iter.doc_id(), freq, iter.positions().unwrap(), freq as f32));
            }
            return matches;
        }
        let mut doc_candidates: HashMap<u64, Vec<Vec<u64>>> = HashMap::new();
        for (slot, alternatives) in positions.iter().enumerate() {
            let mut any_indexed = false;
            for term in alternatives {
                let Some(mut iter) = reader.postings(field, term).unwrap() else {
                    continue;
                };
                any_indexed = true;
                while iter.next().unwrap() {
                    doc_candidates
                        .entry(iter.doc_id())
                        .or_insert_with(|| vec![Vec::new(); positions.len()])[slot]
                        .extend(iter.positions().unwrap());
                }
            }
            if !any_indexed {
                return Vec::new();
            }
        }
        let mut matches = Vec::new();
        for (doc_id, mut slots) in doc_candidates {
            if slots.iter().any(Vec::is_empty) {
                continue;
            }
            for slot in &mut slots {
                slot.sort_unstable();
                slot.dedup();
            }
            let found = PhraseMatcher::find_phrase_positions(&slots, slop);
            if !found.is_empty() {
                // Issue #579 B: each match weighs 1 / (1 + slack), its
                // last position walked from its start one window at a time.
                let weight = found
                    .iter()
                    .map(|&start| {
                        let mut end = start;
                        for positions in &slots[1..] {
                            end = next_in_window(positions, end, slop).expect("a found match");
                        }
                        1.0 / (1.0 + (end - start - (slots.len() as u64 - 1)) as f32)
                    })
                    .sum();
                matches.push((doc_id, found.len() as u32, found, weight));
            }
        }
        matches.sort_by_key(|m| m.0);
        matches
    }

    /// The documents that hold a term of every position (Issue #579): a
    /// two-phase phrase matcher's candidates.
    fn reference_candidates(
        reader: &dyn LexicalIndexReader,
        field: &str,
        positions: &[Vec<String>],
    ) -> Vec<u64> {
        let mut docs: Option<std::collections::BTreeSet<u64>> = None;
        for alternatives in positions {
            let mut slot = std::collections::BTreeSet::new();
            for term in alternatives {
                if let Some(mut iter) = reader.postings(field, term).unwrap() {
                    while iter.next().unwrap() {
                        slot.insert(iter.doc_id());
                    }
                }
            }
            docs = Some(match docs {
                None => slot,
                Some(docs) => docs.intersection(&slot).copied().collect(),
            });
        }
        docs.unwrap_or_default().into_iter().collect()
    }

    /// Issue #579: drive the matcher that `PhraseQuery::two_phase_matcher`
    /// gives for `phrase` on `reader` through 40 random moves, against the
    /// reference on `oracle`: an approximate move lands at or past its
    /// target and never past the next candidate; `approximation_on_doc`
    /// tells the candidates and `matches` the matches, moving no document,
    /// with a match's frequencies; `next` and `skip_to` land on the next
    /// match, with its frequencies, from whatever state. Returns the first
    /// move that disagrees, if any.
    fn two_phase_moves_disagree(
        reader: &dyn LexicalIndexReader,
        oracle: &dyn LexicalIndexReader,
        phrase: &[Vec<String>],
        slop: u32,
        rng: &mut Lcg,
    ) -> Option<String> {
        let query = PhraseQuery::from_positions("body", phrase.to_vec()).with_slop(slop);
        let mut matcher = query.two_phase_matcher(reader).unwrap()?;
        let candidates = reference_candidates(oracle, "body", phrase);
        let matches = reference_matches(oracle, "body", phrase, slop);
        let first_candidate = |from: u64| {
            candidates
                .get(candidates.partition_point(|&d| d < from))
                .copied()
                .unwrap_or(u64::MAX)
        };
        let first_match = |from: u64| matches.get(matches.partition_point(|m| m.0 < from));
        let same_frequencies = |matcher: &dyn Matcher, want: &(u64, u32, Vec<u64>, f32)| {
            matcher.term_freq() == u64::from(want.1)
                && (matcher.weighted_term_freq() - want.3).abs() <= 1e-5
        };
        let lands_on =
            |matcher: &dyn Matcher, moved: bool, want: Option<&(u64, u32, Vec<u64>, f32)>| {
                match want {
                    None => !moved && matcher.doc_id() == u64::MAX,
                    Some(want) => {
                        moved && matcher.doc_id() == want.0 && same_frequencies(matcher, want)
                    }
                }
            };
        for step in 0..40 {
            let doc = matcher.doc_id();
            if doc == u64::MAX {
                return None;
            }
            let fault = match rng.next() % 6 {
                0 => {
                    let got = matcher.approximate_next().unwrap();
                    (got != matcher.doc_id() || got <= doc || got > first_candidate(doc + 1))
                        .then(|| format!("approximate_next from {doc} to {got}"))
                }
                1 => {
                    let target = doc.saturating_sub(2) + rng.next() % 8;
                    let got = matcher.approximate_advance(target).unwrap();
                    let right = if doc >= target {
                        got == doc
                    } else {
                        got >= target && got <= first_candidate(target)
                    };
                    (!right || got != matcher.doc_id())
                        .then(|| format!("approximate_advance({target}) from {doc} to {got}"))
                }
                2 => {
                    let on = matcher.approximation_on_doc().unwrap();
                    (on != candidates.binary_search(&doc).is_ok() || matcher.doc_id() != doc)
                        .then(|| format!("approximation_on_doc on {doc}: {on}"))
                }
                3 => {
                    let found = matcher.matches().unwrap();
                    let want = first_match(doc).filter(|m| m.0 == doc);
                    let right = found == want.is_some()
                        && matcher.doc_id() == doc
                        && want.is_none_or(|want| same_frequencies(matcher.as_ref(), want));
                    (!right).then(|| format!("matches on {doc}: {found}"))
                }
                4 => {
                    let moved = matcher.next().unwrap();
                    (!lands_on(matcher.as_ref(), moved, first_match(doc + 1)))
                        .then(|| format!("next from {doc} to {}", matcher.doc_id()))
                }
                _ => {
                    let target = doc.saturating_sub(2) + rng.next() % 8;
                    let moved = matcher.skip_to(target).unwrap();
                    (!lands_on(matcher.as_ref(), moved, first_match(target.max(doc))))
                        .then(|| format!("skip_to({target}) from {doc} to {}", matcher.doc_id()))
                }
            };
            if let Some(fault) = fault {
                return Some(format!("step {step}: {fault}"));
            }
        }
        None
    }

    /// A small seeded generator for the random documents.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
    }

    /// Issue #579: the phrase matches are the reference's, document by
    /// document, with the same phrase frequencies and positions, on random
    /// documents of five common words and a rare one, in ten segments (the
    /// merged posting iterator's heap) with deleted documents: for phrases
    /// of one to four positions, slop 0 to 3, a repeated term, alternatives
    /// at a position (one of them absent from the index, or all of them,
    /// or one rare and one common, so that one runs out before the other),
    /// and synonyms stacked at index time, which give an alternative's
    /// positions twice. The new matching reads through a reader that fails
    /// on a call its posting iterators' trait does not allow. The two-phase
    /// view of a matcher made for a two-phase consumer follows the
    /// reference too (Issue #579 C).
    #[test]
    fn phrase_matches_equal_the_reference_on_random_documents() {
        let vocabulary = ["a", "b", "c", "d", "e"];
        let word = |rng: &mut Lcg| -> &'static str {
            if rng.next().is_multiple_of(40) {
                "z"
            } else {
                ["a", "b", "c", "d", "e"][(rng.next() % 5) as usize]
            }
        };
        let mut dict = SynonymDictionary::new(None).unwrap();
        dict.add_synonym_group(vec!["b".to_string(), "bee".to_string()]);
        let analyzer =
            whitespace_analyzer().add_filter(Arc::new(SynonymGraphFilter::new(dict, true)));
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            analyzer: Arc::new(analyzer),
            ..Default::default()
        };
        let index = InvertedIndex::create(storage, config).unwrap();
        let mut rng = Lcg(579);
        for _segment in 0..10 {
            let mut writer = index.writer().unwrap();
            let mut ids = Vec::new();
            for _ in 0..30 {
                let len = rng.next() % 25;
                let text: Vec<&str> = (0..len).map(|_| word(&mut rng)).collect();
                ids.push(
                    writer
                        .add_document(Document::builder().add_text("body", text.join(" ")).build())
                        .unwrap(),
                );
            }
            writer.commit().unwrap();
            let mut writer = index.writer().unwrap();
            for id in ids.iter().step_by(7) {
                writer.delete_document(*id).unwrap();
            }
            writer.commit().unwrap();
        }
        let reader = index.reader().unwrap();
        let checked = CountingReader::new(Arc::clone(&reader));

        let mut phrases: Vec<Vec<Vec<String>>> = vec![
            slots(&[&["a"], &["a"]]),
            slots(&[&["b", "c"], &["d"]]),
            slots(&[&["a"], &["b", "zebra"], &["c"]]),
            slots(&[&["a"], &["zebra", "yak"]]),
            slots(&[&["bee"], &["a"]]),
            slots(&[&["b", "bee"], &["e"]]),
            slots(&[&["b", "c"]]),
            slots(&[&["c"]]),
            slots(&[&["z"], &["a"]]),
            slots(&[&["z", "a"], &["b"]]),
        ];
        for _ in 0..80 {
            let n = 2 + (rng.next() % 3) as usize;
            phrases.push(
                (0..n)
                    .map(|_| {
                        let mut alternatives = vec![word(&mut rng).to_string()];
                        if rng.next().is_multiple_of(4) {
                            alternatives.push(vocabulary[(rng.next() % 5) as usize].to_string());
                        }
                        alternatives
                    })
                    .collect(),
            );
        }
        let mut wrong = Vec::new();
        let mut with_matches = 0;
        for phrase in &phrases {
            for slop in 0..=3 {
                let found: Vec<(u64, u32, Vec<u64>)> =
                    PhraseMatcher::find_phrase_matches(&checked, "body", phrase, slop)
                        .unwrap()
                        .into_iter()
                        .map(|m| (m.doc_id, m.phrase_freq, m.positions))
                        .collect();
                let expected = reference_matches(reader.as_ref(), "body", phrase, slop);
                let expected_matches: Vec<(u64, u32, Vec<u64>)> =
                    expected.iter().map(|m| (m.0, m.1, m.2.clone())).collect();
                if found != expected_matches {
                    wrong.push(format!("{phrase:?} slop {slop}"));
                }
                // Issue #579 B: the two-phase matcher lands on the same
                // documents, with the same counts and weights, moved by a
                // random mix of `next` and `skip_to`.
                let mut matcher =
                    TwoPhasePhraseMatcher::new(&checked, "body", phrase, slop).unwrap();
                let mut at = 0;
                loop {
                    let want = expected.get(at);
                    let got = (!matcher.is_exhausted()).then(|| matcher.doc_id());
                    if got != want.map(|m| m.0) {
                        wrong.push(format!("two-phase {phrase:?} slop {slop}: {got:?}"));
                        break;
                    }
                    let Some(want) = want else {
                        break;
                    };
                    if matcher.term_freq() != u64::from(want.1)
                        || (matcher.weighted_term_freq() - want.3).abs() > 1e-5
                    {
                        wrong.push(format!(
                            "two-phase frequency {phrase:?} slop {slop} doc {}",
                            want.0
                        ));
                        break;
                    }
                    if rng.next().is_multiple_of(2) {
                        matcher.next().unwrap();
                        at += 1;
                    } else {
                        let target = want.0 + 1 + rng.next() % 8;
                        matcher.skip_to(target).unwrap();
                        at = expected.partition_point(|m| m.0 < target);
                    }
                }
                if let Some(fault) =
                    two_phase_moves_disagree(&checked, reader.as_ref(), phrase, slop, &mut rng)
                {
                    wrong.push(format!("two-phase view {phrase:?} slop {slop}: {fault}"));
                }
                if !expected.is_empty() {
                    with_matches += 1;
                }
            }
        }
        assert!(wrong.is_empty(), "{} differ: {wrong:?}", wrong.len());
        // The comparison is not between empty results: most phrases match,
        // the stacked synonym among them.
        assert!(with_matches >= 200, "{with_matches} of 360 with matches");
        for phrase in [slots(&[&["bee"], &["a"]]), slots(&[&["z"], &["a"]])] {
            assert!(
                !reference_matches(reader.as_ref(), "body", &phrase, 0).is_empty(),
                "{phrase:?} matches"
            );
        }
    }

    /// A posting iterator that counts its moves and the reads of its
    /// positions, and fails when it is moved after it returned `false`,
    /// `skip_to` targets a document at or before the one it is on, or it is
    /// read while it is not on a posting, which its trait asks no caller to
    /// do.
    #[derive(Debug)]
    struct CountingPositions {
        inner: Box<dyn crate::lexical::reader::PostingIterator>,
        counts: Arc<TermCounts>,
        done: bool,
        on: Option<u64>,
    }

    /// One term's counts, over every iterator a [`CountingReader`] handed
    /// out for it.
    #[derive(Debug, Default)]
    struct TermCounts {
        reads: std::sync::atomic::AtomicUsize,
        moves: std::sync::atomic::AtomicUsize,
    }

    impl CountingPositions {
        fn step(
            &mut self,
            target: Option<u64>,
            step: impl FnOnce(&mut dyn crate::lexical::reader::PostingIterator) -> Result<bool>,
        ) -> Result<bool> {
            assert!(
                !self.done,
                "a posting iterator was moved after it returned false"
            );
            if let (Some(target), Some(on)) = (target, self.on) {
                assert!(
                    target > on,
                    "skip_to({target}) on an iterator already on {on}"
                );
            }
            self.counts
                .moves
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let more = step(self.inner.as_mut())?;
            self.done = !more;
            self.on = more.then(|| self.inner.doc_id());
            Ok(more)
        }
    }

    impl crate::lexical::reader::PostingIterator for CountingPositions {
        fn doc_id(&self) -> u64 {
            assert!(
                self.on.is_some(),
                "doc_id() of an iterator not on a posting"
            );
            self.inner.doc_id()
        }
        fn term_freq(&self) -> u64 {
            self.inner.term_freq()
        }
        fn positions(&self) -> Result<Vec<u64>> {
            assert!(
                self.on.is_some(),
                "positions() of an iterator not on a posting"
            );
            self.counts
                .reads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.positions()
        }
        fn positions_into(&self, out: &mut Vec<u64>) -> Result<()> {
            assert!(
                self.on.is_some(),
                "positions_into() of an iterator not on a posting"
            );
            self.counts
                .reads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.positions_into(out)
        }
        fn next(&mut self) -> Result<bool> {
            self.step(None, |inner| inner.next())
        }
        fn skip_to(&mut self, target: u64) -> Result<bool> {
            self.step(Some(target), |inner| inner.skip_to(target))
        }
        fn cost(&self) -> u64 {
            self.inner.cost()
        }
    }

    /// A reader that hands out its postings as [`CountingPositions`],
    /// counting the moves and position reads by term.
    #[derive(Debug)]
    pub(crate) struct CountingReader {
        inner: Arc<dyn LexicalIndexReader>,
        counts: std::sync::Mutex<HashMap<String, Arc<TermCounts>>>,
    }

    impl CountingReader {
        pub(crate) fn new(inner: Arc<dyn LexicalIndexReader>) -> Self {
            CountingReader {
                inner,
                counts: std::sync::Mutex::new(HashMap::new()),
            }
        }

        fn count(
            &self,
            term: &str,
            field: fn(&TermCounts) -> &std::sync::atomic::AtomicUsize,
        ) -> usize {
            self.counts.lock().unwrap().get(term).map_or(0, |counts| {
                field(counts).load(std::sync::atomic::Ordering::Relaxed)
            })
        }

        pub(crate) fn reads(&self, term: &str) -> usize {
            self.count(term, |counts| &counts.reads)
        }

        pub(crate) fn moves(&self, term: &str) -> usize {
            self.count(term, |counts| &counts.moves)
        }
    }

    impl LexicalIndexReader for CountingReader {
        fn doc_count(&self) -> u64 {
            self.inner.doc_count()
        }
        fn max_doc(&self) -> u64 {
            self.inner.max_doc()
        }
        fn is_deleted(&self, doc_id: u64) -> bool {
            self.inner.is_deleted(doc_id)
        }
        fn document(
            &self,
            doc_id: u64,
        ) -> Result<Option<crate::lexical::core::document::Document>> {
            self.inner.document(doc_id)
        }
        fn term_info(
            &self,
            field: &str,
            term: &str,
        ) -> Result<Option<crate::lexical::reader::ReaderTermInfo>> {
            self.inner.term_info(field, term)
        }
        fn postings(
            &self,
            field: &str,
            term: &str,
        ) -> Result<Option<Box<dyn crate::lexical::reader::PostingIterator>>> {
            let counts = Arc::clone(
                self.counts
                    .lock()
                    .unwrap()
                    .entry(term.to_string())
                    .or_default(),
            );
            Ok(self.inner.postings(field, term)?.map(|inner| {
                Box::new(CountingPositions {
                    inner,
                    counts,
                    done: false,
                    on: None,
                }) as Box<dyn crate::lexical::reader::PostingIterator>
            }))
        }
        fn field_stats(&self, field: &str) -> Result<Option<crate::lexical::reader::FieldStats>> {
            self.inner.field_stats(field)
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
        fn is_closed(&self) -> bool {
            false
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// Issue #579: the phrase intersects its terms' documents before it
    /// reads positions, so a common term's positions are read only in the
    /// documents that also hold the rare one, whichever comes first in the
    /// phrase, and the matches are the same either way.
    #[test]
    fn positions_are_read_only_where_every_term_occurs() {
        let mut texts: Vec<String> = (0..40).map(|i| format!("common word{i}")).collect();
        texts[5] = "rare common".to_string();
        texts[17] = "common rare common".to_string();
        texts[30] = "rare".to_string();
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        let reader = CountingReader::new(index(Arc::new(whitespace_analyzer()), &texts));
        for (phrase, expected) in [
            (vec!["rare", "common"], vec![(5, 1), (17, 1)]),
            (vec!["common", "rare"], vec![(17, 1)]),
        ] {
            let before_common = reader.reads("common");
            let before_rare = reader.reads("rare");
            let positions: Vec<Vec<String>> =
                phrase.iter().map(|term| vec![term.to_string()]).collect();
            let found: Vec<(u64, u32)> =
                PhraseMatcher::find_phrase_matches(&reader, "body", &positions, 0)
                    .unwrap()
                    .into_iter()
                    .map(|m| (m.doc_id, m.phrase_freq))
                    .collect();
            assert_eq!(found, expected, "{phrase:?}");
            assert_eq!(
                reader.reads("common") - before_common,
                2,
                "{phrase:?}: common's positions in the two documents that hold rare too"
            );
            assert_eq!(
                reader.reads("rare") - before_rare,
                2,
                "{phrase:?}: rare's positions in the same two"
            );
        }
    }

    /// Issue #579: the phrase position with the fewest postings leads the
    /// intersection, wherever it is in the phrase: the common term's
    /// iterator moves once per document of the rare term, not once per
    /// document of its own.
    #[test]
    fn the_position_with_the_fewest_postings_leads() {
        let mut texts: Vec<String> = (0..40).map(|i| format!("common word{i}")).collect();
        texts[5] = "rare common".to_string();
        texts[17] = "common rare common".to_string();
        texts[30] = "rare".to_string();
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        let reader = CountingReader::new(index(Arc::new(whitespace_analyzer()), &texts));
        for phrase in [vec!["rare", "common"], vec!["common", "rare"]] {
            let before = reader.moves("common");
            let positions: Vec<Vec<String>> =
                phrase.iter().map(|term| vec![term.to_string()]).collect();
            PhraseMatcher::find_phrase_matches(&reader, "body", &positions, 0).unwrap();
            let moves = reader.moves("common") - before;
            assert!(
                moves <= 4,
                "{phrase:?}: common moved {moves} times for rare's 3 documents"
            );
        }
    }

    /// #1252: a position may hold alternatives (stacked synonyms), any of
    /// which matches there.
    #[test]
    fn any_alternative_matches_at_its_position() {
        let reader = index(Arc::new(whitespace_analyzer()), DOGS);
        assert_eq!(
            matches(reader.as_ref(), &[&["a"], &["big", "large"], &["dog"]], 0),
            vec![(0, 1), (1, 1)]
        );
        assert_eq!(
            matches(reader.as_ref(), &[&["a"], &["big", "large"], &["dog"]], 1),
            vec![(0, 1), (1, 1), (4, 1)]
        );
    }

    /// An alternative missing from the index does not rule the phrase out;
    /// only a position whose alternatives are all missing does.
    #[test]
    fn a_position_matches_nothing_only_when_every_alternative_is_missing() {
        let reader = index(Arc::new(whitespace_analyzer()), DOGS);
        assert_eq!(
            matches(
                reader.as_ref(),
                &[&["a"], &["big", "enormous"], &["dog"]],
                0
            ),
            vec![(0, 1)]
        );
        assert!(
            matches(
                reader.as_ref(),
                &[&["a"], &["enormous", "tiny"], &["dog"]],
                0
            )
            .is_empty()
        );
    }

    /// With synonyms stacked at index time, "big" and "large" share one
    /// position; the phrase occurs once there, not once per alternative.
    #[test]
    fn stacked_alternatives_count_one_occurrence() {
        let mut dict = SynonymDictionary::new(None).unwrap();
        dict.add_synonym_group(vec!["big".to_string(), "large".to_string()]);
        let analyzer =
            whitespace_analyzer().add_filter(Arc::new(SynonymGraphFilter::new(dict, true)));
        let reader = index(Arc::new(analyzer), &["a big dog", "a large dog"]);

        let found = PhraseMatcher::find_phrase_matches(
            reader.as_ref(),
            "body",
            &slots(&[&["a"], &["big", "large"], &["dog"]]),
            0,
        )
        .unwrap();
        let found: Vec<(u64, u32, Vec<u64>)> = found
            .into_iter()
            .map(|m| (m.doc_id, m.phrase_freq, m.positions))
            .collect();
        assert_eq!(found, vec![(0, 1, vec![0]), (1, 1, vec![0])]);
    }

    /// A position count, not a term count, decides whether positions are
    /// needed and how the phrase is described.
    #[test]
    fn alternatives_are_one_position() {
        let query = PhraseQuery::from_positions("body", slots(&[&["big", "large"], &["dog"]]));
        let mut fields = std::collections::HashSet::new();
        query.collect_positional_field_refs(&mut fields);
        assert!(fields.contains("body"));

        let single = PhraseQuery::from_positions("body", slots(&[&["big", "large"]]));
        let mut fields = std::collections::HashSet::new();
        single.collect_positional_field_refs(&mut fields);
        assert!(fields.is_empty(), "one position needs no positions");

        assert_ne!(query.cache_key(), single.cache_key());
        let mut highlight = Vec::new();
        query.collect_highlight_terms(None, &mut highlight);
        match highlight.as_slice() {
            [HighlightTerm::Phrase { positions, slop: 0 }] => {
                assert_eq!(positions, &slots(&[&["big", "large"], &["dog"]]))
            }
            other => panic!("expected one Phrase, got {other:?}"),
        }
    }

    #[test]
    fn test_phrase_query_creation() {
        let query = PhraseQuery::new("content", vec!["hello".to_string(), "world".to_string()]);

        assert_eq!(query.field(), "content");
        assert_eq!(query.positions(), slots(&[&["hello"], &["world"]]));
        assert_eq!(query.slop(), 0);
        assert_eq!(query.boost(), 1.0);
    }

    #[test]
    fn test_phrase_query_from_phrase() {
        let query = PhraseQuery::from_phrase("content", "hello world test");

        assert_eq!(query.field(), "content");
        assert_eq!(
            query.positions(),
            slots(&[&["hello"], &["world"], &["test"]])
        );
    }

    #[test]
    fn test_phrase_query_with_boost() {
        let query = PhraseQuery::new("content", vec!["hello".to_string()]).with_boost(2.5);

        assert_eq!(query.boost(), 2.5);
    }

    #[test]
    fn test_phrase_query_with_slop() {
        let query = PhraseQuery::new("content", vec!["hello".to_string(), "world".to_string()])
            .with_slop(2);

        assert_eq!(query.slop(), 2);
    }

    /// BM25 as `BM25Scorer` scores a frequency `tf` at length `len` with
    /// `idf` (Issue #579): `idf × tf × (k1 + 1) / (tf + k1 × (1 − b + b ×
    /// len / avg))`, with `k1` 1.2 and `b` 0.75.
    fn bm25(idf: f32, tf: f32, len: f32, avg: f32) -> f32 {
        let norm = 1.0 - 0.75 + 0.75 * (len / avg);
        idf * (tf * 2.2) / (tf + 1.2 * norm)
    }

    /// `left` and `right` agree to within a relative 1e-5.
    fn close(left: f32, right: f32) -> bool {
        (left - right).abs() <= 1e-5 * left.abs().max(right.abs())
    }

    /// Each match of `query` in document order, with the frequency its
    /// matcher reports and its score of that frequency at the document's own
    /// length, as a search scores it.
    fn phrase_scores(query: &dyn Query, reader: &dyn LexicalIndexReader) -> Vec<(u64, f32, f32)> {
        let (mut matcher, scorer) = query.matcher_scorer(reader).unwrap();
        let mut scores = Vec::new();
        while !matcher.is_exhausted() && matcher.doc_id() != u64::MAX {
            let doc_id = matcher.doc_id();
            let freq = matcher.weighted_term_freq();
            scores.push((doc_id, freq, scorer.score(doc_id, freq, None).unwrap()));
            if !matcher.next().unwrap() {
                break;
            }
        }
        scores
    }

    /// The BM25 IDF of `term` in `reader`'s `body`, as a term scores it.
    fn term_idf(reader: &dyn LexicalIndexReader, term: &str) -> f32 {
        let doc_freq = reader
            .term_info("body", term)
            .unwrap()
            .map_or(0, |info| info.doc_freq);
        BM25Scorer::compute_idf(doc_freq, reader.doc_count())
    }

    /// The length of `body` in `doc_id` that a scorer reads, and the field's
    /// average length.
    fn length_and_average(reader: &dyn LexicalIndexReader, doc_id: u64) -> (f32, f32) {
        let len = reader
            .field_lengths("body")
            .unwrap()
            .expect("lengths")
            .get(doc_id)
            .expect("a length") as f32;
        let avg = reader.field_statistics("body").unwrap().avg_field_length as f32;
        (len, avg)
    }

    /// Texts where `big dog` occurs once in a short and in a long document
    /// and twice in a third, among documents that make both terms rarer.
    const BIG_DOGS: &[&str] = &[
        "big dog",
        "the big dog runs far away from here",
        "big cat",
        "small dog",
        "big dog and big dog",
        "one filler",
        "two filler",
        "three filler",
        "four filler",
        "five filler",
        "six filler",
        "seven filler",
    ];

    /// Issue #579: a phrase scores with BM25, as Lucene and Tantivy score
    /// one: the sum of its terms' IDFs, its phrase frequency, and each
    /// document's own length. A shorter document scores above a longer one
    /// of the same frequency, and the query's boost multiplies the score.
    #[test]
    fn a_phrase_scores_with_bm25_of_its_terms_idfs() {
        let reader = index(Arc::new(whitespace_analyzer()), BIG_DOGS);
        let idf = term_idf(reader.as_ref(), "big") + term_idf(reader.as_ref(), "dog");
        let phrase = PhraseQuery::new("body", vec!["big".into(), "dog".into()]);
        let scores = phrase_scores(&phrase, reader.as_ref());
        assert_eq!(
            scores
                .iter()
                .map(|&(doc, freq, _)| (doc, freq))
                .collect::<Vec<_>>(),
            vec![(0, 1.0), (1, 1.0), (4, 2.0)]
        );
        for &(doc_id, freq, score) in &scores {
            let (len, avg) = length_and_average(reader.as_ref(), doc_id);
            let want = bm25(idf, freq, len, avg);
            assert!(close(score, want), "doc {doc_id}: {score} against {want}");
        }
        assert!(scores[0].2 > scores[1].2, "shorter first: {scores:?}");

        let boosted = phrase_scores(&phrase.clone().with_boost(2.0), reader.as_ref());
        for (plain, twice) in scores.iter().zip(&boosted) {
            assert!(close(twice.2, 2.0 * plain.2), "{plain:?} {twice:?}");
        }
    }

    /// Issue #579: a match within the slop weighs `1 / (1 + slack)`, as
    /// Lucene weighs a sloppy match: 1 exact, 1/2 one position late, 1/3
    /// two late. A document's frequency is the sum of its matches' weights,
    /// and its count of matches is the term frequency.
    #[test]
    fn a_sloppy_match_weighs_by_its_slack() {
        let reader = index(
            Arc::new(whitespace_analyzer()),
            &["a b", "a x b", "a b a x b", "a x y b", "c d", "e f"],
        );
        let phrase = PhraseQuery::new("body", vec!["a".into(), "b".into()]).with_slop(2);
        let (mut matcher, _) = phrase.matcher_scorer(reader.as_ref()).unwrap();
        let mut found = Vec::new();
        while !matcher.is_exhausted() {
            found.push((
                matcher.doc_id(),
                matcher.term_freq(),
                matcher.weighted_term_freq(),
            ));
            matcher.next().unwrap();
        }
        let want = [(0, 1, 1.0), (1, 1, 0.5), (2, 2, 1.5), (3, 1, 1.0 / 3.0)];
        assert_eq!(found.len(), want.len(), "{found:?}");
        for (got, want) in found.iter().zip(want) {
            assert!(
                got.0 == want.0 && got.1 == want.1 && close(got.2, want.2),
                "{got:?} against {want:?}"
            );
        }
    }

    /// Issue #579: a position with alternative terms takes one IDF, of their
    /// largest document frequency, as `SynonymQuery` blends its terms, not
    /// the sum of every alternative's.
    #[test]
    fn a_position_with_alternatives_takes_its_largest_document_frequency() {
        let reader = index(Arc::new(whitespace_analyzer()), DOGS);
        // `big` is in two documents and `huge` in one: the position counts
        // as a term of two.
        let doc_count = reader.doc_count();
        let idf = BM25Scorer::compute_idf(2, doc_count) + term_idf(reader.as_ref(), "cat");
        let phrase = PhraseQuery::from_positions("body", slots(&[&["big", "huge"], &["cat"]]));
        let scores = phrase_scores(&phrase, reader.as_ref());
        assert_eq!(
            scores.iter().map(|&(doc, _, _)| doc).collect::<Vec<_>>(),
            vec![2, 3]
        );
        for &(doc_id, freq, score) in &scores {
            let (len, avg) = length_and_average(reader.as_ref(), doc_id);
            let want = bm25(idf, freq, len, avg);
            assert!(close(score, want), "doc {doc_id}: {score} against {want}");
        }
    }

    /// Issue #579: a one-term phrase scores as its term does.
    #[test]
    fn a_one_term_phrase_scores_as_its_term() {
        use crate::lexical::query::TermQuery;

        let reader = index(Arc::new(whitespace_analyzer()), BIG_DOGS);
        let phrase = phrase_scores(
            &PhraseQuery::new("body", vec!["dog".into()]),
            reader.as_ref(),
        );
        let term = phrase_scores(&TermQuery::new("body", "dog"), reader.as_ref());
        assert_eq!(phrase.len(), term.len());
        assert!(phrase.iter().any(|&(_, freq, _)| freq == 2.0), "{phrase:?}");
        for (from_phrase, from_term) in phrase.iter().zip(&term) {
            assert!(
                from_phrase.0 == from_term.0 && close(from_phrase.2, from_term.2),
                "{from_phrase:?} against {from_term:?}"
            );
        }
    }

    /// Issue #579: `rewrite` against an inverted index's reader freezes the
    /// phrase's statistics: the frozen query rewrites to nothing more, and
    /// scores with them on any reader.
    #[test]
    fn rewrite_freezes_the_phrase_statistics() {
        let reader = index(Arc::new(whitespace_analyzer()), BIG_DOGS);
        let idf = term_idf(reader.as_ref(), "big") + term_idf(reader.as_ref(), "dog");
        let phrase = PhraseQuery::new("body", vec!["big".into(), "dog".into()]);
        let frozen = phrase
            .rewrite(reader.as_ref())
            .unwrap()
            .expect("an inverted index's reader freezes the statistics");
        assert!(frozen.rewrite(reader.as_ref()).unwrap().is_none(), "frozen");

        // On another index, where both terms are rarer, the frozen query
        // keeps the first index's IDF.
        let other = index(
            Arc::new(whitespace_analyzer()),
            &["big dog", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j"],
        );
        let (len, avg) = length_and_average(other.as_ref(), 0);
        let score = frozen
            .scorer(other.as_ref())
            .unwrap()
            .score(0, 1.0, None)
            .unwrap();
        assert!(
            close(score, bm25(idf, 1.0, len, avg)),
            "{score} against {}",
            bm25(idf, 1.0, len, avg)
        );
        let own = phrase
            .scorer(other.as_ref())
            .unwrap()
            .score(0, 1.0, None)
            .unwrap();
        assert!(
            !close(own, score),
            "the other index's own IDF differs: {own} {score}"
        );
    }

    /// Issue #579: documents of the same content score the same in different
    /// segments, though the phrase matches three documents in one segment
    /// and one in the other. A search split by segment once counted a
    /// segment's own matches for the phrase's IDF. Every document is two
    /// words long, so the segments' average lengths, which a segment's view
    /// reports as a term's score reads them, are the same.
    #[test]
    fn a_phrase_scores_alike_in_every_segment() {
        use crate::lexical::index::inverted::searcher::InvertedIndexSearcher;
        use crate::lexical::query::collector::{Collector, TopDocsCollector};

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            analyzer: Arc::new(whitespace_analyzer()),
            ..Default::default()
        };
        let index = InvertedIndex::create(storage, config).unwrap();
        let segments: [&[&str]; 2] = [
            &["big dog", "big dog", "big dog", "cat fish"],
            &["big dog", "cat fish", "cat fish", "cat fish"],
        ];
        for texts in segments {
            let mut writer = index.writer().unwrap();
            for text in texts {
                writer
                    .add_document(Document::builder().add_text("body", *text).build())
                    .unwrap();
            }
            writer.commit().unwrap();
        }
        let searcher = InvertedIndexSearcher::from_arc(index.reader().unwrap());
        let phrase = PhraseQuery::new("body", vec!["big".into(), "dog".into()]);
        let hits = searcher
            .search_with_collector(Box::new(phrase), TopDocsCollector::new(10))
            .unwrap()
            .results();
        let score_of = |doc_id: u64| {
            hits.iter()
                .find(|hit| hit.doc_id == doc_id)
                .unwrap_or_else(|| panic!("doc {doc_id} in {hits:?}"))
                .score
        };
        assert_eq!(hits.len(), 4, "{hits:?}");
        assert_eq!(score_of(0), score_of(4), "{hits:?}");
    }

    /// Issue #579: a phrase finds no match up front, alone or inside a
    /// Boolean: its matcher checks a candidate's positions only when it
    /// moves onto it, and its scorer needs no match.
    #[test]
    fn a_phrase_finds_no_match_up_front() {
        use crate::lexical::query::{BooleanQuery, TermQuery};

        let reader = index(Arc::new(whitespace_analyzer()), DOGS);
        let phrase = || PhraseQuery::new("body", vec!["big".into(), "dog".into()]);

        let before = test_hooks::matches_found();
        let (mut matcher, _scorer) = phrase().matcher_scorer(reader.as_ref()).unwrap();
        assert_eq!(matcher.doc_id(), 0);
        assert!(!matcher.next().unwrap());

        let mut boolean = BooleanQuery::new();
        boolean.add_must(Box::new(TermQuery::new("body", "a")));
        boolean.add_must(Box::new(phrase()));
        boolean.matcher_scorer(reader.as_ref()).unwrap();
        assert_eq!(test_hooks::matches_found() - before, 0, "no match up front");
    }

    /// Issue #579: inside a conjunction, the phrase reads none of the
    /// candidates the conjunction skips: 3 of its 30 candidates hold the
    /// rare term, and as the phrase matches each candidate, it checks the
    /// ones the rare term leads it to. (A candidate that fails its check
    /// still moves the phrase on to its next one: see
    /// [`TwoPhasePhraseMatcher`].)
    #[test]
    fn a_conjunction_skips_candidates_unread() {
        use crate::lexical::query::{BooleanQuery, TermQuery};

        let texts: Vec<String> = (0..30)
            .map(|i| {
                if i % 10 == 3 {
                    format!("big dog rare {i}")
                } else {
                    format!("big dog {i}")
                }
            })
            .collect();
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        let reader = index(Arc::new(whitespace_analyzer()), &texts);

        let mut boolean = BooleanQuery::new();
        boolean.add_must(Box::new(TermQuery::new("body", "rare")));
        boolean.add_must(Box::new(PhraseQuery::new(
            "body",
            vec!["big".into(), "dog".into()],
        )));
        let before = test_hooks::candidates_checked();
        let found_before = test_hooks::matches_found();
        let (mut matcher, _scorer) = boolean.matcher_scorer(reader.as_ref()).unwrap();
        let mut docs = Vec::new();
        while !matcher.is_exhausted() && matcher.doc_id() != u64::MAX {
            docs.push(matcher.doc_id());
            if !matcher.next().unwrap() {
                break;
            }
        }
        let checked = test_hooks::candidates_checked() - before;
        assert_eq!(docs, vec![3, 13, 23]);
        assert_eq!(test_hooks::matches_found() - found_before, 0);
        // The conjunction's phrase checks its first candidate and the three
        // the rare term reaches; the `BooleanScorer`'s own phrase matcher
        // checks its first.
        assert!(
            (1..=6).contains(&checked),
            "{checked} candidates checked, of 30"
        );
    }

    /// An inverted index of `segments`, one commit each, of field `body`
    /// with a whitespace analyzer, searched with a top-K collector.
    fn segmented_hits(
        segments: &[&[&str]],
        query: Box<dyn Query>,
    ) -> Vec<crate::lexical::query::SearchHit> {
        use crate::lexical::index::inverted::searcher::InvertedIndexSearcher;
        use crate::lexical::query::collector::{Collector, TopDocsCollector};

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            analyzer: Arc::new(whitespace_analyzer()),
            ..Default::default()
        };
        let index = InvertedIndex::create(storage, config).unwrap();
        for texts in segments {
            let mut writer = index.writer().unwrap();
            for text in *texts {
                writer
                    .add_document(Document::builder().add_text("body", *text).build())
                    .unwrap();
            }
            writer.commit().unwrap();
        }
        InvertedIndexSearcher::from_arc(index.reader().unwrap())
            .search_with_collector(query, TopDocsCollector::new(10))
            .unwrap()
            .results()
    }

    /// Issue #579: the statistics frozen against the whole index keep a
    /// position alike in every segment. The position's alternatives are
    /// `big` and `huge`, and `huge`, of the larger document frequency, is in
    /// the first segment only: a segment's own view would take `big`'s
    /// there, and score the two identical `big dog` documents differently.
    /// Every document is two words long, so the segments' average lengths
    /// are the same.
    #[test]
    fn rewrite_keeps_a_position_alike_in_every_segment() {
        let hits = segmented_hits(
            &[
                &["big dog", "huge cat", "huge fish", "huge bird"],
                &["big dog", "cat fish", "cat bird", "fish bird"],
            ],
            Box::new(PhraseQuery::from_positions(
                "body",
                slots(&[&["big", "huge"], &["dog"]]),
            )),
        );
        assert_eq!(
            hits.iter().map(|hit| hit.doc_id).collect::<Vec<_>>().len(),
            2,
            "{hits:?}"
        );
        assert_eq!(hits[0].score, hits[1].score, "{hits:?}");
    }

    /// Issue #579 C: run `query`'s matcher over `reader` to its end and,
    /// with `score`, its scorer on each document it lands on; the
    /// documents and the candidates whose positions were read, from the
    /// matcher's and the scorer's construction on.
    fn run_counted(
        query: &dyn Query,
        reader: &dyn LexicalIndexReader,
        score: bool,
    ) -> (Vec<u64>, usize) {
        let before = test_hooks::candidates_checked();
        let mut matcher = query.matcher(reader).unwrap();
        let scorer = score.then(|| query.scorer(reader).unwrap());
        let mut docs = Vec::new();
        while !matcher.is_exhausted() && matcher.doc_id() != u64::MAX {
            let doc = matcher.doc_id();
            docs.push(doc);
            if let Some(scorer) = &scorer {
                scorer
                    .score(doc, matcher.weighted_term_freq(), None)
                    .unwrap();
            }
            if !matcher.next().unwrap() {
                break;
            }
        }
        (docs, test_hooks::candidates_checked() - before)
    }

    fn term(word: &str) -> Box<dyn Query> {
        Box::new(crate::lexical::query::TermQuery::new("body", word))
    }

    fn phrase(words: &[&str]) -> Box<dyn Query> {
        Box::new(PhraseQuery::new(
            "body",
            words.iter().map(|w| w.to_string()).collect(),
        ))
    }

    fn boolean(
        clauses: Vec<(crate::lexical::query::boolean::Occur, Box<dyn Query>)>,
    ) -> Box<dyn Query> {
        let mut query = crate::lexical::query::BooleanQuery::new();
        for (occur, clause) in clauses {
            query.add_clause(crate::lexical::query::boolean::BooleanClause::new(
                clause, occur,
            ));
        }
        Box::new(query)
    }

    /// Issue #579 C: inside a conjunction, an exclusion, a disjunction in a
    /// conjunction, a nested conjunction or exclusion, and a scorer (a
    /// `BooleanScorer`'s optional clause and a `DisjunctionMaxScorer`), the
    /// phrase "x y" reads the positions of exactly the documents where
    /// every clause's approximation agrees, which a brute-force reading of
    /// the documents gives for each shape, and the matches are the
    /// brute force's. Before option C, every one of these read more.
    #[test]
    fn a_phrase_checks_only_where_every_clause_agrees() {
        use crate::lexical::query::boolean::Occur::{Must, MustNot, Should};

        let mut rng = Lcg(5792);
        let words = [
            "x", "x", "x", "y", "y", "y", "t", "u", "u", "a", "b", "c", "d", "e", "f", "g",
        ];
        let texts: Vec<String> = (0..300)
            .map(|_| {
                let len = 3 + rng.next() % 7;
                (0..len)
                    .map(|_| words[(rng.next() % words.len() as u64) as usize])
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let reader = index(Arc::new(whitespace_analyzer()), &refs);
        let tokens: Vec<Vec<&str>> = texts.iter().map(|t| t.split(' ').collect()).collect();
        let has = |doc: usize, word: &str| tokens[doc].contains(&word);
        let xy = |doc: usize| tokens[doc].windows(2).any(|w| w == ["x", "y"]);
        let docs_where = |keep: &dyn Fn(usize) -> bool| -> Vec<u64> {
            (0..tokens.len())
                .filter(|&d| keep(d))
                .map(|d| d as u64)
                .collect()
        };
        let count = |keep: &dyn Fn(usize) -> bool| docs_where(keep).len();
        let candidate = |d: usize| has(d, "x") && has(d, "y");

        // (shape, query, score, expected documents, expected checks)
        type Case = (&'static str, Box<dyn Query>, bool, Vec<u64>, usize);
        let cases: Vec<Case> = vec![
            (
                "\"x y\" AND t",
                boolean(vec![(Must, phrase(&["x", "y"])), (Must, term("t"))]),
                false,
                docs_where(&|d| has(d, "t") && xy(d)),
                count(&|d| has(d, "t") && candidate(d)),
            ),
            (
                "t AND (u OR \"x y\")",
                boolean(vec![
                    (Must, term("t")),
                    (
                        Must,
                        boolean(vec![(Should, term("u")), (Should, phrase(&["x", "y"]))]),
                    ),
                ]),
                false,
                docs_where(&|d| has(d, "t") && (has(d, "u") || xy(d))),
                count(&|d| has(d, "t") && !has(d, "u") && candidate(d)),
            ),
            (
                "t AND NOT \"x y\"",
                boolean(vec![(Must, term("t")), (MustNot, phrase(&["x", "y"]))]),
                false,
                docs_where(&|d| has(d, "t") && !xy(d)),
                count(&|d| has(d, "t") && candidate(d)),
            ),
            (
                "+t \"x y\" (scored)",
                boolean(vec![(Must, term("t")), (Should, phrase(&["x", "y"]))]),
                true,
                docs_where(&|d| has(d, "t")),
                count(&|d| has(d, "t") && candidate(d)),
            ),
            (
                "t AND (u AND \"x y\")",
                boolean(vec![
                    (Must, term("t")),
                    (
                        Must,
                        boolean(vec![(Must, term("u")), (Must, phrase(&["x", "y"]))]),
                    ),
                ]),
                false,
                docs_where(&|d| has(d, "t") && has(d, "u") && xy(d)),
                count(&|d| has(d, "t") && has(d, "u") && candidate(d)),
            ),
            (
                "t AND (u AND NOT \"x y\")",
                boolean(vec![
                    (Must, term("t")),
                    (
                        Must,
                        boolean(vec![(Must, term("u")), (MustNot, phrase(&["x", "y"]))]),
                    ),
                ]),
                false,
                docs_where(&|d| has(d, "t") && has(d, "u") && !xy(d)),
                count(&|d| has(d, "t") && has(d, "u") && candidate(d)),
            ),
        ];
        let mut wrong = Vec::new();
        for (shape, query, score, want_docs, want_checks) in &cases {
            let (docs, checks) = run_counted(query.as_ref(), reader.as_ref(), *score);
            if &docs != want_docs || checks != *want_checks {
                wrong.push(format!(
                    "{shape}: {} documents (want {}), {checks} checked (want {want_checks})",
                    docs.len(),
                    want_docs.len()
                ));
            }
        }

        // A dis-max scorer of a term and the phrase, on the term's documents.
        let before = test_hooks::candidates_checked();
        let dis_max = crate::lexical::query::scorer::DisjunctionMaxScorer::new(
            reader.as_ref(),
            vec![term("t"), phrase(&["x", "y"])],
            0.1,
            1.0,
        )
        .unwrap();
        for doc in docs_where(&|d| has(d, "t")) {
            dis_max.score(doc, 1.0, None).unwrap();
        }
        let checks = test_hooks::candidates_checked() - before;
        let want = count(&|d| has(d, "t") && candidate(d));
        if checks != want {
            wrong.push(format!("dis-max: {checks} checked (want {want})"));
        }
        assert!(wrong.is_empty(), "{wrong:?}");
        // The shapes are not empty, and their checks are fewer than the
        // phrase's candidates.
        assert!(count(&|d| has(d, "t") && xy(d)) >= 5);
        assert!(count(&|d| has(d, "t") && !has(d, "u") && candidate(d)) >= 5);
        assert!(count(&|d| has(d, "t") && has(d, "u") && candidate(d)) >= 3);
        assert!(count(&candidate) > 2 * count(&|d| has(d, "t") && candidate(d)));
    }

    /// Issue #579 C: a phrase written first in a conjunction, plain or
    /// nested, reads no positions when the matcher and the scorer are made,
    /// nor afterwards, when the conjunction's other term is never in a
    /// document with the phrase's terms, though the phrase has 30
    /// candidates and 5 matches. Before option C, both the conjunction's
    /// phrase and the scorer's read their candidates up to their first
    /// match when they were made.
    #[test]
    fn a_phrase_in_a_conjunction_reads_no_positions_when_made() {
        use crate::lexical::query::boolean::Occur::Must;

        let mut texts = Vec::new();
        texts.extend((0..30).map(|i| format!("y x u {i}")));
        texts.extend((0..5).map(|i| format!("x y u {i}")));
        texts.extend((0..5).map(|i| format!("lone a {i}")));
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let reader = index(Arc::new(whitespace_analyzer()), &refs);
        for (shape, query) in [
            (
                "\"x y\" AND lone",
                boolean(vec![(Must, phrase(&["x", "y"])), (Must, term("lone"))]),
            ),
            (
                "lone AND (u AND \"x y\")",
                boolean(vec![
                    (Must, term("lone")),
                    (
                        Must,
                        boolean(vec![(Must, phrase(&["x", "y"])), (Must, term("u"))]),
                    ),
                ]),
            ),
        ] {
            let (docs, checks) = run_counted(query.as_ref(), reader.as_ref(), true);
            assert_eq!(docs, Vec::<u64>::new(), "{shape}");
            assert_eq!(checks, 0, "{shape}: candidates checked");
        }
    }

    /// Issue #579 C: of two phrases in a conjunction, the one whose
    /// positions cost less to check is checked first, by the match costs
    /// `rewrite` freezes: "x y" (two terms once a document) before "v w"
    /// ("v" twice), though "v w" comes first. "x y" fails on 20 documents
    /// where "v w" matches, so checking it first reads 20 fewer.
    #[test]
    fn the_cheaper_phrase_is_checked_first() {
        use crate::lexical::query::boolean::Occur::Must;

        let mut texts = Vec::new();
        texts.extend((0..20).map(|i| format!("y x v v w {i}")));
        texts.extend((0..20).map(|i| format!("x y v v w {i}")));
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let reader = index(Arc::new(whitespace_analyzer()), &refs);
        let query = boolean(vec![
            (Must, phrase(&["v", "w"])),
            (Must, phrase(&["x", "y"])),
        ]);
        let query = query.rewrite(reader.as_ref()).unwrap().unwrap_or(query);
        let (docs, checks) = run_counted(query.as_ref(), reader.as_ref(), false);
        assert_eq!(docs, (20..40).collect::<Vec<u64>>());
        // "x y" on all 40, "v w" on the 20 where "x y" matches.
        assert_eq!(checks, 60);
    }

    /// Issue #579 C: a conjunction asks every two-phase clause whether its
    /// terms are on the document before it checks any positions. Each
    /// document with `t` and the rare "w" of "v w" is followed by one with
    /// `t`, "x y" and "v" only: "v w", asked for the first, stops on the
    /// second, a lower bound that the other clauses meet with its terms not
    /// lined up. No positions are read there, though "x y" checks first,
    /// costing less ("v" is mostly twice in a document).
    #[test]
    fn a_conjunction_lines_up_every_phrase_before_any_check() {
        use crate::lexical::query::boolean::Occur::Must;

        let mut texts = Vec::new();
        for i in 0..10 {
            texts.push(format!("t w {i}"));
            texts.push(format!("t x y v {i}"));
        }
        // "v" common and mostly twice in a document; "x y" on more
        // documents than "w", so that "v w" comes before it.
        texts.extend((0..30).map(|i| format!("v v a {i}")));
        texts.extend((0..10).map(|i| format!("x y b {i}")));
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let reader = index(Arc::new(whitespace_analyzer()), &refs);
        let query = boolean(vec![
            (Must, term("t")),
            (Must, phrase(&["x", "y"])),
            (Must, phrase(&["v", "w"])),
        ]);
        let query = query.rewrite(reader.as_ref()).unwrap().unwrap_or(query);
        let (docs, checks) = run_counted(query.as_ref(), reader.as_ref(), false);
        assert_eq!(docs, Vec::<u64>::new());
        assert_eq!(checks, 0, "candidates checked");
    }

    /// Issue #579 C: a query whose phrases are matched without their
    /// two-phase view, as before option C: its matcher hides it, and it has
    /// no two-phase matcher.
    #[derive(Debug)]
    struct HideTwoPhase(Box<dyn Query>);

    impl Query for HideTwoPhase {
        fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
            Ok(Box::new(HiddenMatcher(self.0.matcher(reader)?)))
        }

        fn scorer(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
            self.0.scorer(reader)
        }

        fn boost(&self) -> f32 {
            self.0.boost()
        }

        fn set_boost(&mut self, boost: f32) {
            self.0.set_boost(boost);
        }

        fn description(&self) -> String {
            self.0.description()
        }

        fn clone_box(&self) -> Box<dyn Query> {
            Box::new(HideTwoPhase(self.0.clone_box()))
        }

        fn is_empty(&self, reader: &dyn LexicalIndexReader) -> Result<bool> {
            self.0.is_empty(reader)
        }

        fn cost(&self, reader: &dyn LexicalIndexReader) -> Result<u64> {
            self.0.cost(reader)
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// A matcher that forwards the confirmed moves only, so that it is not
    /// two-phase.
    #[derive(Debug)]
    struct HiddenMatcher(Box<dyn Matcher>);

    impl Matcher for HiddenMatcher {
        fn doc_id(&self) -> u64 {
            self.0.doc_id()
        }

        fn next(&mut self) -> Result<bool> {
            self.0.next()
        }

        fn skip_to(&mut self, target: u64) -> Result<bool> {
            self.0.skip_to(target)
        }

        fn cost(&self) -> u64 {
            self.0.cost()
        }

        fn is_exhausted(&self) -> bool {
            self.0.is_exhausted()
        }

        fn term_freq(&self) -> u64 {
            self.0.term_freq()
        }

        fn weighted_term_freq(&self) -> f32 {
            self.0.weighted_term_freq()
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// A random query for the oracle test.
    #[derive(Clone, Debug)]
    enum Recipe {
        Term(&'static str),
        Phrase(Vec<Vec<&'static str>>, u32),
        Constant(Box<Recipe>),
        Bool(Vec<(crate::lexical::query::boolean::Occur, Recipe)>, usize),
    }

    impl Recipe {
        fn random(rng: &mut Lcg, depth: u32) -> Recipe {
            use crate::lexical::query::boolean::Occur::{Filter, Must, MustNot, Should};
            let words = ["a", "b", "c", "d", "e"];
            let word = |rng: &mut Lcg| words[(rng.next() % 5) as usize];
            let roll = rng.next() % 10;
            if depth == 0 || roll < 3 {
                return if rng.next().is_multiple_of(3) {
                    Recipe::Term(word(rng))
                } else {
                    let n = 2 + (rng.next() % 2) as usize;
                    let positions = (0..n)
                        .map(|_| {
                            let mut alternatives = vec![word(rng)];
                            if rng.next().is_multiple_of(5) {
                                alternatives.push(word(rng));
                            }
                            alternatives
                        })
                        .collect();
                    Recipe::Phrase(positions, (rng.next() % 3) as u32)
                };
            }
            if roll == 3 {
                return Recipe::Constant(Box::new(Recipe::random(rng, depth - 1)));
            }
            let n = 2 + (rng.next() % 3) as usize;
            let mut clauses: Vec<(crate::lexical::query::boolean::Occur, Recipe)> = (0..n)
                .map(|_| {
                    let occur = match rng.next() % 6 {
                        0 | 1 => Must,
                        2 | 3 => Should,
                        4 => MustNot,
                        _ => Filter,
                    };
                    (occur, Recipe::random(rng, depth - 1))
                })
                .collect();
            if clauses.iter().all(|(occur, _)| *occur == MustNot) {
                clauses[0].0 = Should;
            }
            // Up to one more than the `Should` clauses, which matches
            // nothing (Issue #2035).
            let shoulds = clauses.iter().filter(|(occur, _)| *occur == Should).count();
            let minimum = match rng.next() % 6 {
                0 | 1 => 1,
                2 => (rng.next() % (shoulds as u64 + 2)) as usize,
                _ => 0,
            };
            Recipe::Bool(clauses, minimum)
        }

        /// The query, its phrases hidden as not two-phase with `hide`.
        fn build(&self, hide: bool) -> Box<dyn Query> {
            match self {
                Recipe::Term(word) => term(word),
                Recipe::Phrase(positions, slop) => {
                    let query = PhraseQuery::from_positions(
                        "body",
                        positions
                            .iter()
                            .map(|alternatives| {
                                alternatives.iter().map(|w| w.to_string()).collect()
                            })
                            .collect(),
                    )
                    .with_slop(*slop);
                    if hide {
                        Box::new(HideTwoPhase(Box::new(query)))
                    } else {
                        Box::new(query)
                    }
                }
                Recipe::Constant(inner) => Box::new(
                    crate::lexical::query::constant_score::ConstantScoreQuery::new(
                        inner.build(hide),
                    ),
                ),
                Recipe::Bool(clauses, minimum) => {
                    let mut query = crate::lexical::query::BooleanQuery::new()
                        .with_minimum_should_match(*minimum);
                    for (occur, clause) in clauses {
                        query.add_clause(crate::lexical::query::boolean::BooleanClause::new(
                            clause.build(hide),
                            *occur,
                        ));
                    }
                    Box::new(query)
                }
            }
        }

        /// Whether the document of `tokens` matches, read by brute force.
        fn matches(&self, tokens: &[&str]) -> bool {
            use crate::lexical::query::boolean::Occur::{Filter, Must, MustNot, Should};
            match self {
                Recipe::Term(word) => tokens.contains(word),
                Recipe::Phrase(positions, slop) => {
                    let slots: Vec<Vec<u64>> = positions
                        .iter()
                        .map(|alternatives| {
                            (0..tokens.len() as u64)
                                .filter(|&p| alternatives.contains(&tokens[p as usize]))
                                .collect()
                        })
                        .collect();
                    slots.iter().all(|slot| !slot.is_empty())
                        && !PhraseMatcher::find_phrase_positions(&slots, *slop).is_empty()
                }
                Recipe::Constant(inner) => inner.matches(tokens),
                Recipe::Bool(clauses, minimum) => {
                    let of = |want: crate::lexical::query::boolean::Occur| {
                        clauses.iter().filter(move |(occur, _)| *occur == want)
                    };
                    let required: Vec<&Recipe> =
                        of(Must).chain(of(Filter)).map(|(_, r)| r).collect();
                    let should: Vec<&Recipe> = of(Should).map(|(_, r)| r).collect();
                    if of(MustNot).any(|(_, r)| r.matches(tokens)) {
                        return false;
                    }
                    if !required.iter().all(|r| r.matches(tokens)) {
                        return false;
                    }
                    // At least `minimum` of the `Should` clauses (Issue
                    // #2035); with 0, one of them without a required clause.
                    let matched = should.iter().filter(|r| r.matches(tokens)).count();
                    if *minimum > 0 {
                        matched >= *minimum
                    } else if required.is_empty() {
                        should.is_empty() || matched > 0
                    } else {
                        true
                    }
                }
            }
        }
    }

    /// The documents `query`'s matcher lands on, with the score of each by
    /// its scorer.
    fn matched_scores(query: &dyn Query, reader: &dyn LexicalIndexReader) -> Vec<(u64, u32)> {
        let mut matcher = query.matcher(reader).unwrap();
        let scorer = query.scorer(reader).unwrap();
        let mut hits = Vec::new();
        while !matcher.is_exhausted() && matcher.doc_id() != u64::MAX {
            let doc = matcher.doc_id();
            let score = scorer
                .score(doc, matcher.weighted_term_freq(), None)
                .unwrap();
            hits.push((doc, score.to_bits()));
            if !matcher.next().unwrap() {
                break;
            }
        }
        hits
    }

    /// Issue #579 C: random boolean queries of terms, phrases (with slop
    /// and alternatives at a position) and constant-score wrappers, nested,
    /// with `Must`, `Should`, `MustNot` and `Filter` clauses and
    /// `minimum_should_match`, match the documents a brute-force reading
    /// gives, on random documents with deleted ones; and they match and
    /// score them as the same queries whose phrases are not two-phase, down
    /// to the scores' bits.
    #[test]
    fn two_phase_queries_match_the_oracle_and_score_as_before() {
        let mut rng = Lcg(5793);
        let words = ["a", "b", "c", "d", "e"];
        let texts: Vec<String> = (0..250)
            .map(|_| {
                let len = 1 + rng.next() % 9;
                (0..len)
                    .map(|_| words[(rng.next() % 5) as usize])
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            analyzer: Arc::new(whitespace_analyzer()),
            ..Default::default()
        };
        let index = InvertedIndex::create(storage, config).unwrap();
        let mut writer = index.writer().unwrap();
        let ids: Vec<u64> = texts
            .iter()
            .map(|text| {
                writer
                    .add_document(Document::builder().add_text("body", text.as_str()).build())
                    .unwrap()
            })
            .collect();
        writer.commit().unwrap();
        let mut writer = index.writer().unwrap();
        let deleted: Vec<u64> = ids.iter().copied().step_by(9).collect();
        for id in &deleted {
            writer.delete_document(*id).unwrap();
        }
        writer.commit().unwrap();
        let reader = index.reader().unwrap();
        let tokens: Vec<Vec<&str>> = texts.iter().map(|t| t.split(' ').collect()).collect();

        let mut wrong = Vec::new();
        let mut matched = 0;
        for case in 0..400 {
            let recipe = Recipe::random(&mut rng, 2);
            let want: Vec<u64> = ids
                .iter()
                .zip(&tokens)
                .filter(|(id, doc)| !deleted.contains(id) && recipe.matches(doc))
                .map(|(id, _)| *id)
                .collect();
            let two_phase = matched_scores(recipe.build(false).as_ref(), reader.as_ref());
            let before = matched_scores(recipe.build(true).as_ref(), reader.as_ref());
            let docs: Vec<u64> = two_phase.iter().map(|hit| hit.0).collect();
            if docs != want {
                wrong.push(format!("case {case} {recipe:?}: {docs:?} != {want:?}"));
            } else if two_phase != before {
                wrong.push(format!("case {case} {recipe:?}: scores differ"));
            }
            matched += usize::from(!want.is_empty());
        }
        assert!(
            wrong.is_empty(),
            "{} wrong: {:?}",
            wrong.len(),
            &wrong[..wrong.len().min(3)]
        );
        assert!(matched >= 150, "{matched} of 400 queries match a document");
    }

    /// Issue #579 C: the random queries of
    /// `two_phase_queries_match_the_oracle_and_score_as_before`, searched
    /// through the searcher over six segments, one commit each, with
    /// deleted documents, find the documents a brute-force reading gives,
    /// on the sequential and the parallel paths.
    #[test]
    fn two_phase_queries_match_the_oracle_over_segments() {
        use crate::lexical::index::inverted::searcher::InvertedIndexSearcher;
        use crate::lexical::query::collector::{Collector, TopDocsCollector};

        let mut rng = Lcg(5794);
        let words = ["a", "b", "c", "d", "e"];
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            analyzer: Arc::new(whitespace_analyzer()),
            ..Default::default()
        };
        let index = InvertedIndex::create(storage, config).unwrap();
        let mut docs: Vec<(u64, String)> = Vec::new();
        for _segment in 0..6 {
            let mut writer = index.writer().unwrap();
            for _ in 0..40 {
                let len = 1 + rng.next() % 9;
                let text = (0..len)
                    .map(|_| words[(rng.next() % 5) as usize])
                    .collect::<Vec<_>>()
                    .join(" ");
                let id = writer
                    .add_document(Document::builder().add_text("body", text.as_str()).build())
                    .unwrap();
                docs.push((id, text));
            }
            writer.commit().unwrap();
        }
        let deleted: Vec<u64> = docs.iter().map(|(id, _)| *id).step_by(7).collect();
        let mut writer = index.writer().unwrap();
        for id in &deleted {
            writer.delete_document(*id).unwrap();
        }
        writer.commit().unwrap();
        let searcher = InvertedIndexSearcher::from_arc(index.reader().unwrap());

        let mut wrong = Vec::new();
        let mut matched = 0;
        for case in 0..800 {
            let recipe = Recipe::random(&mut rng, 2);
            let want: Vec<u64> = docs
                .iter()
                .filter(|(id, text)| {
                    !deleted.contains(id) && recipe.matches(&text.split(' ').collect::<Vec<_>>())
                })
                .map(|(id, _)| *id)
                .collect();
            let mut found: Vec<u64> = searcher
                .search_with_collector(recipe.build(false), TopDocsCollector::new(1_000))
                .unwrap()
                .results()
                .iter()
                .map(|hit| hit.doc_id)
                .collect();
            found.sort_unstable();
            if found != want {
                wrong.push(format!("case {case} {recipe:?}: {found:?} != {want:?}"));
            }
            // And on the parallel path, which sets a top-level Boolean's
            // clauses' documents together (Issue #2035).
            let mut parallel: Vec<u64> = searcher
                .search_with_collector_parallel(
                    recipe.build(false),
                    TopDocsCollector::new(1_000),
                    true,
                )
                .unwrap()
                .results()
                .iter()
                .map(|hit| hit.doc_id)
                .collect();
            parallel.sort_unstable();
            if parallel != want {
                wrong.push(format!(
                    "case {case} {recipe:?}, parallel: {parallel:?} != {want:?}"
                ));
            }
            matched += usize::from(!want.is_empty());
        }
        assert!(
            wrong.is_empty(),
            "{} wrong: {:?}",
            wrong.len(),
            &wrong[..wrong.len().min(3)]
        );
        assert!(matched >= 320, "{matched} of 800 queries match a document");
    }
}
