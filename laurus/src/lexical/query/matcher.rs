//! Matcher implementations for query execution.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::collections::binary_heap::PeekMut;
use std::fmt::Debug;

use crate::error::Result;
use crate::lexical::reader::PostingIterator;

/// Trait for document matchers.
pub trait Matcher: Send + Debug {
    /// Get the current document ID.
    fn doc_id(&self) -> u64;

    /// Move to the next matching document.
    fn next(&mut self) -> Result<bool>;

    /// Skip to the first document >= target.
    fn skip_to(&mut self, target: u64) -> Result<bool>;

    /// Get the cost of iterating through this matcher.
    fn cost(&self) -> u64;

    /// Check if this matcher is exhausted.
    fn is_exhausted(&self) -> bool;

    /// Get the term frequency for the current document.
    fn term_freq(&self) -> u64 {
        1 // Default implementation for matchers that don't track term frequency
    }

    /// Get the frequency to score the current document with: the term
    /// frequency, with each occurrence weighted by its term's weight.
    ///
    /// Every place that passes a matcher's frequency to
    /// [`Scorer::score`](super::scorer::Scorer::score) reads this one. It is
    /// [`term_freq`](Self::term_freq) for every matcher but a weighted
    /// synonym's, whose alternatives weigh their occurrences by their token
    /// boosts (Issue #1704).
    #[inline]
    fn weighted_term_freq(&self) -> f32 {
        self.term_freq() as f32
    }

    /// Copy the documents from the current one on into `docs`, each with the
    /// frequency to score it with ([`weighted_term_freq`](Self::weighted_term_freq))
    /// into `tfs`, and move past them, until the shorter of the two is full
    /// or the matcher has no document left (Issue #588).
    ///
    /// Returns how many it copied, and whether a document is left where it
    /// stopped. It is `false` where a caller reading one document at a time
    /// stops: at an exhausted matcher, at a doc id of `u64::MAX`, or after a
    /// [`next`](Self::next) that returned `false`.
    ///
    /// The default reads one document at a time through those methods. As a
    /// provided method it is compiled for each matcher type, so a caller
    /// holding a `Box<dyn Matcher>` makes one dynamic call for a whole batch
    /// instead of several for each document. [`PostingMatcher`] copies from
    /// its posting iterator's [`PostingIterator::fill_block`].
    fn fill_block(&mut self, docs: &mut [u64], tfs: &mut [f32]) -> Result<(usize, bool)> {
        let capacity = docs.len().min(tfs.len());
        let mut n = 0;
        loop {
            if self.is_exhausted() {
                return Ok((n, false));
            }
            let doc = self.doc_id();
            if doc == u64::MAX {
                return Ok((n, false));
            }
            if n == capacity {
                return Ok((n, true));
            }
            docs[n] = doc;
            tfs[n] = self.weighted_term_freq();
            n += 1;
            if !self.next()? {
                return Ok((n, false));
            }
        }
    }

    /// Erased self-reference for runtime downcasting (#466).
    /// Used by [`super::scorer::LeafScorer::from_box`] / `LeafMatcher`
    /// dispatch helpers to specialise production hot-path matcher
    /// types (`PostingMatcher`, `AllMatcher`, `EmptyMatcher`) so
    /// `BooleanScorer` / `BlockMaxOrExecutor` inner loops can match-
    /// dispatch into the concrete matcher without the per-doc vtable
    /// lookup.
    fn as_any(&self) -> &dyn std::any::Any;
}

/// A matcher that matches no documents.
#[derive(Debug)]
pub struct EmptyMatcher {
    exhausted: bool,
}

impl EmptyMatcher {
    /// Create a new empty matcher.
    pub fn new() -> Self {
        EmptyMatcher { exhausted: true }
    }
}

impl Default for EmptyMatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl Matcher for EmptyMatcher {
    fn doc_id(&self) -> u64 {
        u64::MAX
    }

    fn next(&mut self) -> Result<bool> {
        Ok(false)
    }

    fn skip_to(&mut self, _target: u64) -> Result<bool> {
        Ok(false)
    }

    fn cost(&self) -> u64 {
        0
    }

    fn is_exhausted(&self) -> bool {
        self.exhausted
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A matcher that matches every doc id in the dense range `[0, max_doc)`.
///
/// Note: this yields *ids*, not documents — the range includes ids that
/// were never assigned, ids owned by other segments (when `max_doc` is a
/// fanout-global value), and soft-deleted docs. #997 therefore replaced
/// its production use (the MustNot-only universe) with a
/// [`PreComputedMatcher`] over the reader's present, live doc ids; this
/// type remains for API compatibility and for callers that genuinely
/// want the dense range.
#[derive(Debug)]
pub struct AllMatcher {
    current_doc: u64,
    max_doc: u64,
}

impl AllMatcher {
    /// Create a new all matcher.
    pub fn new(max_doc: u64) -> Self {
        AllMatcher {
            current_doc: 0,
            max_doc,
        }
    }
}

impl Matcher for AllMatcher {
    fn doc_id(&self) -> u64 {
        if self.current_doc >= self.max_doc {
            u64::MAX
        } else {
            self.current_doc
        }
    }

    fn next(&mut self) -> Result<bool> {
        if self.current_doc >= self.max_doc {
            Ok(false)
        } else {
            self.current_doc += 1;
            Ok(self.current_doc < self.max_doc)
        }
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        if target >= self.max_doc {
            self.current_doc = self.max_doc;
            Ok(false)
        } else {
            self.current_doc = target;
            Ok(true)
        }
    }

    fn cost(&self) -> u64 {
        self.max_doc
    }

    fn is_exhausted(&self) -> bool {
        self.current_doc >= self.max_doc
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A matcher based on a posting iterator.
#[derive(Debug)]
pub struct PostingMatcher {
    posting_iter: Box<dyn PostingIterator>,
    exhausted: bool,
    cost: u64,
}

impl PostingMatcher {
    /// Create a new posting matcher, positioned on the iterator's first
    /// document.
    ///
    /// # Errors
    ///
    /// Returns the error of the iterator's first `next`, rather than a
    /// matcher with no document (Issue #1918).
    pub fn new(mut posting_iter: Box<dyn PostingIterator>) -> Result<Self> {
        let cost = posting_iter.cost();

        // Position the iterator at the first document
        let exhausted = !posting_iter.next()?;

        Ok(PostingMatcher {
            posting_iter,
            exhausted,
            cost,
        })
    }

    /// Create an exhausted posting matcher.
    pub fn exhausted() -> Self {
        // Create a dummy iterator that's already exhausted
        let postings = vec![];
        let posting_iter = Box::new(
            crate::lexical::index::inverted::reader::InvertedIndexPostingIterator::new(postings),
        );
        PostingMatcher {
            posting_iter,
            exhausted: true,
            cost: 0,
        }
    }
}

impl Matcher for PostingMatcher {
    fn doc_id(&self) -> u64 {
        if self.exhausted {
            u64::MAX
        } else {
            self.posting_iter.doc_id()
        }
    }

    fn next(&mut self) -> Result<bool> {
        if self.exhausted {
            Ok(false)
        } else {
            let has_next = self.posting_iter.next()?;
            if !has_next {
                self.exhausted = true;
            }
            Ok(has_next)
        }
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        if self.exhausted {
            Ok(false)
        } else {
            let result = self.posting_iter.skip_to(target)?;
            if !result {
                self.exhausted = true;
            }
            Ok(result)
        }
    }

    fn cost(&self) -> u64 {
        self.cost
    }

    fn is_exhausted(&self) -> bool {
        self.exhausted
    }

    fn term_freq(&self) -> u64 {
        if self.exhausted {
            0
        } else {
            self.posting_iter.term_freq()
        }
    }

    /// Copies from the posting iterator's
    /// [`fill_block`](PostingIterator::fill_block) (Issue #588): the term
    /// frequency is the frequency to score with, as
    /// [`weighted_term_freq`](Matcher::weighted_term_freq) reads it.
    fn fill_block(&mut self, docs: &mut [u64], tfs: &mut [f32]) -> Result<(usize, bool)> {
        if self.exhausted {
            return Ok((0, false));
        }
        let (n, more) = self.posting_iter.fill_block(docs, tfs)?;
        if !more {
            self.exhausted = true;
        }
        Ok((n, more))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A sub-matcher in the disjunction heap, with the document it is on
/// (Issue #592), as Lucene's `DisiWrapper` carries its iterator's.
#[derive(Debug)]
struct MatcherEntry {
    /// The document `matcher` is on, read again each time it moves.
    doc: u64,
    matcher: Box<dyn Matcher>,
}

impl MatcherEntry {
    /// An entry for `matcher`, with the document it is on now.
    fn new(matcher: Box<dyn Matcher>) -> Self {
        let doc = matcher.doc_id();
        MatcherEntry { doc, matcher }
    }
}

impl PartialEq for MatcherEntry {
    fn eq(&self, other: &Self) -> bool {
        self.doc == other.doc
    }
}

impl Eq for MatcherEntry {}

impl PartialOrd for MatcherEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MatcherEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap: lower doc IDs come first
        other.doc.cmp(&self.doc)
    }
}

/// A matcher that implements disjunction (OR) of multiple matchers.
///
/// Each heap entry carries its sub-matcher's current document, so the heap
/// compares numbers instead of asking the sub-matchers (Issue #592). Only the
/// heap's top moves: the sub-matchers on the current document, on `next`, and
/// those before the target, on `skip_to`. Each one is moved and its document
/// read again in place, then sifted down once, as Lucene's
/// `DisjunctionDISIApproximation` does with `updateTop`.
#[derive(Debug)]
pub struct DisjunctionMatcher {
    /// Min-heap of active matchers, ordered by current doc_id.
    heap: BinaryHeap<MatcherEntry>,
    /// Current document ID.
    current_doc: u64,
    /// Whether this matcher is exhausted.
    exhausted: bool,
    /// Total cost estimate.
    cost: u64,
}

impl DisjunctionMatcher {
    /// Create a new disjunction matcher from multiple matchers.
    pub fn new(mut matchers: Vec<Box<dyn Matcher>>) -> Self {
        let mut heap = BinaryHeap::new();
        let mut cost = 0;

        // Initialize heap with all non-empty matchers
        for matcher in matchers.drain(..) {
            if !matcher.is_exhausted() {
                cost += matcher.cost();
                heap.push(MatcherEntry::new(matcher));
            }
        }

        let current_doc = heap.peek().map_or(u64::MAX, |entry| entry.doc);
        let exhausted = heap.is_empty();

        DisjunctionMatcher {
            heap,
            current_doc,
            exhausted,
            cost,
        }
    }

    /// Create an empty disjunction matcher.
    pub fn empty() -> Self {
        DisjunctionMatcher {
            heap: BinaryHeap::new(),
            current_doc: u64::MAX,
            exhausted: true,
            cost: 0,
        }
    }

    /// Move the heap's top with `step` while `must_move` holds for its
    /// document: each moved sub-matcher's document is read again in place and
    /// the entry sifted down once (Lucene's `updateTop`), and one that ran
    /// out leaves the heap. Then take the current document from the new top.
    fn move_top(
        &mut self,
        must_move: impl Fn(u64) -> bool,
        mut step: impl FnMut(&mut dyn Matcher) -> Result<bool>,
    ) -> Result<()> {
        while let Some(mut top) = self.heap.peek_mut() {
            if !must_move(top.doc) {
                break;
            }
            if step(top.matcher.as_mut())? && !top.matcher.is_exhausted() {
                top.doc = top.matcher.doc_id();
                // A sub-matcher moves forward, past the condition: one that
                // did not would be moved again forever.
                debug_assert!(!must_move(top.doc), "a sub-matcher did not move");
                // Dropping `top` at the end of the iteration sifts it down.
            } else {
                PeekMut::pop(top);
            }
        }

        if let Some(entry) = self.heap.peek() {
            self.current_doc = entry.doc;
            self.exhausted = false;
        } else {
            self.current_doc = u64::MAX;
            self.exhausted = true;
        }
        Ok(())
    }
}

impl Matcher for DisjunctionMatcher {
    fn doc_id(&self) -> u64 {
        self.current_doc
    }

    fn next(&mut self) -> Result<bool> {
        if self.exhausted {
            return Ok(false);
        }

        // Move every sub-matcher on the current document.
        let current_doc = self.current_doc;
        self.move_top(|doc| doc == current_doc, |matcher| matcher.next())?;
        Ok(!self.exhausted)
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        if self.exhausted || target <= self.current_doc {
            return Ok(!self.exhausted);
        }

        // Move the sub-matchers before the target. Those on or past it stay,
        // as a `skip_to` moves forward to the first document at or after the
        // target and so would not move them. `AllMatcher`, whose `skip_to`
        // moves back, matches every document, so it is always on the current
        // document, before the target, and moves here too.
        self.move_top(|doc| doc < target, |matcher| matcher.skip_to(target))?;
        Ok(!self.exhausted)
    }

    fn cost(&self) -> u64 {
        self.cost
    }

    fn term_freq(&self) -> u64 {
        let mut total_freq = 0;
        for entry in self.heap.iter() {
            if entry.doc == self.current_doc {
                total_freq += entry.matcher.term_freq();
            }
        }
        total_freq
    }

    fn is_exhausted(&self) -> bool {
        self.exhausted
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A matcher that implements conjunction (AND) of multiple matchers.
///
/// It is the only one that moves its matchers, so it reads a matcher's
/// `doc_id()` right after it moves the matcher, keeps it, and aligns the
/// matchers by comparing the kept documents (Issue #1886). An alignment pass
/// so reads one document for each matcher it moves. It used to read every
/// matcher's document twice a pass, to find the largest and the ones behind
/// it, each read two virtual calls for a posting matcher.
#[derive(Debug)]
pub struct ConjunctionMatcher {
    /// The matchers that must all match.
    matchers: Vec<Box<dyn Matcher>>,
    /// Each matcher's document, as its `doc_id()` returned when the
    /// conjunction was built or last moved it onto a document (Issue #1886).
    ///
    /// While the conjunction is not exhausted, it equals the matcher's
    /// `doc_id()`, except after a move that returned an error: the matcher
    /// may then have gone further than its kept document. That document is
    /// one the matcher held, and it was behind the largest kept document of
    /// the failed pass. The matchers move only forwards, so the largest kept
    /// document does not decrease: a later pass that reaches the matcher
    /// before an alignment finds it behind, moves it with `skip_to` and reads
    /// it again. `next()` and `skip_to()` move and read the first matcher
    /// before any pass.
    docs: Vec<u64>,
    /// Current document ID.
    current_doc: u64,
    /// Whether this matcher is exhausted.
    exhausted: bool,
    /// Total cost estimate.
    cost: u64,
}

impl ConjunctionMatcher {
    /// Create a new conjunction matcher from multiple matchers, positioned on
    /// the first document they all hold.
    ///
    /// # Errors
    ///
    /// Returns the error of a child's move to that first document, rather
    /// than a matcher with no document (Issue #1918).
    pub fn new(matchers: Vec<Box<dyn Matcher>>) -> Result<Self> {
        if matchers.is_empty() {
            return Ok(ConjunctionMatcher {
                matchers: vec![],
                docs: vec![],
                current_doc: u64::MAX,
                exhausted: true,
                cost: 0,
            });
        }

        let cost = matchers.iter().map(|m| m.cost()).sum();
        let docs = matchers.iter().map(|m| m.doc_id()).collect();
        let mut matcher = ConjunctionMatcher {
            matchers,
            docs,
            current_doc: 0,
            exhausted: false,
            cost,
        };

        // Advance to the first matching document
        if !matcher.advance_to_alignment()? {
            matcher.exhausted = true;
            matcher.current_doc = u64::MAX;
        }

        Ok(matcher)
    }

    /// Advance all matchers to be aligned on the same document, comparing
    /// their kept documents (`docs`) and reading a matcher's again only after
    /// moving it (Issue #1886).
    fn advance_to_alignment(&mut self) -> Result<bool> {
        if self.matchers.is_empty() || self.exhausted {
            return Ok(false);
        }

        loop {
            // Find the maximum doc ID among all matchers
            let mut max_doc = 0;
            for &doc_id in &self.docs {
                if doc_id == u64::MAX {
                    self.exhausted = true;
                    return Ok(false);
                }
                if doc_id > max_doc {
                    max_doc = doc_id;
                }
            }

            // Try to advance all matchers to max_doc
            let mut all_aligned = true;
            for (matcher, doc_id) in self.matchers.iter_mut().zip(self.docs.iter_mut()) {
                if *doc_id < max_doc {
                    if !matcher.skip_to(max_doc)? {
                        self.exhausted = true;
                        return Ok(false);
                    }
                    *doc_id = matcher.doc_id();
                    if *doc_id != max_doc {
                        all_aligned = false;
                    }
                }
            }

            if all_aligned {
                self.current_doc = max_doc;
                return Ok(true);
            }
        }
    }
}

impl Matcher for ConjunctionMatcher {
    fn doc_id(&self) -> u64 {
        if self.exhausted {
            u64::MAX
        } else {
            self.current_doc
        }
    }

    fn next(&mut self) -> Result<bool> {
        if self.exhausted || self.matchers.is_empty() {
            return Ok(false);
        }

        // Advance the first matcher
        if !self.matchers[0].next()? {
            self.exhausted = true;
            self.current_doc = u64::MAX;
            return Ok(false);
        }
        self.docs[0] = self.matchers[0].doc_id();

        // Realign all matchers
        self.advance_to_alignment()
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        if self.exhausted || target <= self.current_doc {
            return Ok(!self.exhausted && self.current_doc >= target);
        }

        // Skip the first matcher to target
        if !self.matchers[0].skip_to(target)? {
            self.exhausted = true;
            self.current_doc = u64::MAX;
            return Ok(false);
        }
        self.docs[0] = self.matchers[0].doc_id();

        // Realign all matchers
        self.advance_to_alignment()
    }

    fn cost(&self) -> u64 {
        self.cost
    }

    fn is_exhausted(&self) -> bool {
        self.exhausted
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A matcher that excludes documents matched by negative matchers.
#[derive(Debug)]
pub struct ConjunctionNotMatcher {
    /// The positive matcher (documents must match this).
    positive: Box<dyn Matcher>,
    /// The negative matchers (documents must NOT match any of these).
    negatives: Vec<Box<dyn Matcher>>,
    /// Current document ID.
    current_doc: u64,
    /// Whether this matcher is exhausted.
    exhausted: bool,
    /// Total cost estimate.
    cost: u64,
}

impl ConjunctionNotMatcher {
    /// Create a new conjunction-not matcher, positioned on the positive
    /// matcher's first document that no negative matcher holds.
    ///
    /// # Errors
    ///
    /// Returns the error of a child's move to that first document, rather
    /// than a matcher with no document (Issue #1918).
    pub fn new(positive: Box<dyn Matcher>, negatives: Vec<Box<dyn Matcher>>) -> Result<Self> {
        let cost = positive.cost();
        let mut matcher = ConjunctionNotMatcher {
            positive,
            negatives,
            current_doc: 0,
            exhausted: false,
            cost,
        };

        // Advance to the first valid document
        if !matcher.advance_to_next_valid()? {
            matcher.exhausted = true;
            matcher.current_doc = u64::MAX;
        }

        Ok(matcher)
    }

    /// Check if the current document in positive matcher is excluded by any negative matcher.
    fn is_excluded(&mut self, doc_id: u64) -> Result<bool> {
        for negative in &mut self.negatives {
            // Skip negative matcher to the document
            if negative.doc_id() < doc_id {
                negative.skip_to(doc_id)?;
            }
            // If negative matcher is at the same document, it's excluded
            if negative.doc_id() == doc_id {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Advance to the next valid document (not excluded by negatives).
    fn advance_to_next_valid(&mut self) -> Result<bool> {
        loop {
            if self.positive.is_exhausted() {
                self.exhausted = true;
                self.current_doc = u64::MAX;
                return Ok(false);
            }

            let doc_id = self.positive.doc_id();
            if doc_id == u64::MAX {
                self.exhausted = true;
                self.current_doc = u64::MAX;
                return Ok(false);
            }

            if !self.is_excluded(doc_id)? {
                self.current_doc = doc_id;
                return Ok(true);
            }

            // Current document is excluded, move to next
            if !self.positive.next()? {
                self.exhausted = true;
                self.current_doc = u64::MAX;
                return Ok(false);
            }
        }
    }
}

impl Matcher for ConjunctionNotMatcher {
    fn doc_id(&self) -> u64 {
        if self.exhausted {
            u64::MAX
        } else {
            self.current_doc
        }
    }

    fn next(&mut self) -> Result<bool> {
        if self.exhausted {
            return Ok(false);
        }

        // Advance positive matcher
        if !self.positive.next()? {
            self.exhausted = true;
            self.current_doc = u64::MAX;
            return Ok(false);
        }

        // Find next valid document
        self.advance_to_next_valid()
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        if self.exhausted || target <= self.current_doc {
            return Ok(!self.exhausted && self.current_doc >= target);
        }

        // Skip positive matcher to target
        if !self.positive.skip_to(target)? {
            self.exhausted = true;
            self.current_doc = u64::MAX;
            return Ok(false);
        }

        // Find next valid document
        self.advance_to_next_valid()
    }

    fn cost(&self) -> u64 {
        self.cost
    }

    fn term_freq(&self) -> u64 {
        self.positive.term_freq()
    }

    fn weighted_term_freq(&self) -> f32 {
        self.positive.weighted_term_freq()
    }

    fn is_exhausted(&self) -> bool {
        self.exhausted
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A matcher that matches every doc id in the dense range `[0, max_doc)`
/// except those matched by the negative matcher.
///
/// Note: like [`AllMatcher`], the dense universe includes never-assigned,
/// cross-segment, and soft-deleted ids. #997 replaced its production use
/// (MustNot-only boolean queries) with a [`ConjunctionNotMatcher`] over a
/// present-live-docs [`PreComputedMatcher`] universe; this type remains
/// for API compatibility.
#[derive(Debug)]
pub struct NotMatcher {
    /// The matcher for documents to exclude.
    negative: Box<dyn Matcher>,
    /// Maximum document ID.
    max_doc: u64,
    /// Current document ID.
    current_doc: u64,
    /// Whether this matcher is exhausted.
    exhausted: bool,
}

impl NotMatcher {
    /// Create a new NOT matcher, positioned on the first document below
    /// `max_doc` that `negative` does not hold.
    ///
    /// # Errors
    ///
    /// Returns the error of the negative matcher's move to that first
    /// document, rather than a matcher with no document (Issue #1918).
    pub fn new(negative: Box<dyn Matcher>, max_doc: u64) -> Result<Self> {
        let mut matcher = NotMatcher {
            negative,
            max_doc,
            current_doc: 0,
            exhausted: false,
        };

        // Advance to the first valid document
        if !matcher.advance_to_next_valid()? {
            matcher.exhausted = true;
        }

        Ok(matcher)
    }

    /// Advance to the next document not matched by the negative matcher.
    fn advance_to_next_valid(&mut self) -> Result<bool> {
        while self.current_doc < self.max_doc {
            let neg_doc = self.negative.doc_id();

            if neg_doc > self.current_doc || neg_doc == u64::MAX {
                // Negative matcher is ahead or exhausted, current doc is valid
                return Ok(true);
            } else if neg_doc == self.current_doc {
                // Current doc is excluded, move to next
                self.current_doc += 1;
                // Also advance negative matcher if needed
                if self.negative.doc_id() < self.current_doc && !self.negative.is_exhausted() {
                    self.negative.skip_to(self.current_doc)?;
                }
            } else {
                // Negative matcher is behind, skip it forward
                self.negative.skip_to(self.current_doc)?;
            }
        }

        self.current_doc = u64::MAX;
        self.exhausted = true;
        Ok(false)
    }
}

impl Matcher for NotMatcher {
    fn doc_id(&self) -> u64 {
        if self.exhausted || self.current_doc >= self.max_doc {
            u64::MAX
        } else {
            self.current_doc
        }
    }

    fn next(&mut self) -> Result<bool> {
        if self.exhausted || self.current_doc >= self.max_doc {
            return Ok(false);
        }

        self.current_doc += 1;
        self.advance_to_next_valid()
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        if self.exhausted || target <= self.current_doc {
            return Ok(!self.exhausted && self.current_doc < self.max_doc);
        }

        if target >= self.max_doc {
            self.current_doc = self.max_doc;
            self.exhausted = true;
            return Ok(false);
        }

        self.current_doc = target;
        self.advance_to_next_valid()
    }

    fn cost(&self) -> u64 {
        self.max_doc
    }

    fn is_exhausted(&self) -> bool {
        self.exhausted || self.current_doc >= self.max_doc
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_matcher() {
        let mut matcher = EmptyMatcher::new();

        assert_eq!(matcher.doc_id(), u64::MAX);
        assert!(matcher.is_exhausted());
        assert_eq!(matcher.cost(), 0);
        assert!(!matcher.next().unwrap());
        assert!(!matcher.skip_to(5).unwrap());
    }

    #[test]
    fn test_all_matcher() {
        let mut matcher = AllMatcher::new(5);

        assert_eq!(matcher.doc_id(), 0);
        assert!(!matcher.is_exhausted());
        assert_eq!(matcher.cost(), 5);

        // Test iteration
        assert!(matcher.next().unwrap());
        assert_eq!(matcher.doc_id(), 1);

        assert!(matcher.next().unwrap());
        assert_eq!(matcher.doc_id(), 2);

        // Test skip_to
        assert!(matcher.skip_to(4).unwrap());
        assert_eq!(matcher.doc_id(), 4);

        assert!(!matcher.skip_to(10).unwrap());
        assert_eq!(matcher.doc_id(), u64::MAX);
        assert!(matcher.is_exhausted());
    }

    #[test]
    fn test_posting_matcher() {
        let postings = vec![
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 0,
                frequency: 1,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 1,
                frequency: 1,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 2,
                frequency: 1,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 3,
                frequency: 1,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 4,
                frequency: 1,
                positions: Some(vec![]),
                weight: 1.0,
            },
        ];
        let posting_iter = Box::new(
            crate::lexical::index::inverted::reader::InvertedIndexPostingIterator::new(postings),
        );
        let mut matcher = PostingMatcher::new(posting_iter).unwrap();

        assert_eq!(matcher.doc_id(), 0);
        assert!(!matcher.is_exhausted());
        assert_eq!(matcher.cost(), 5);

        // Test iteration
        for i in 1..5 {
            assert!(matcher.next().unwrap());
            assert_eq!(matcher.doc_id(), i);
        }

        assert!(!matcher.next().unwrap());
        assert!(matcher.is_exhausted());
    }

    #[test]
    fn test_exhausted_posting_matcher() {
        let matcher = PostingMatcher::exhausted();

        assert_eq!(matcher.doc_id(), u64::MAX);
        assert!(matcher.is_exhausted());
        assert_eq!(matcher.cost(), 0);
    }

    #[test]
    fn test_conjunction_matcher() {
        // Create two posting matchers with overlapping documents
        let postings1 = vec![
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 0,
                frequency: 1_u32,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 2,
                frequency: 1_u32,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 4,
                frequency: 1_u32,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 6,
                frequency: 1_u32,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 8,
                frequency: 1_u32,
                positions: Some(vec![]),
                weight: 1.0,
            },
        ];
        let matcher1 = Box::new(
            PostingMatcher::new(Box::new(
                crate::lexical::index::inverted::reader::InvertedIndexPostingIterator::new(
                    postings1,
                ),
            ))
            .unwrap(),
        );

        let postings2 = vec![
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 1,
                frequency: 1_u32,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 2,
                frequency: 1_u32,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 3,
                frequency: 1_u32,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 4,
                frequency: 1_u32,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 5,
                frequency: 1_u32,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 6,
                frequency: 1_u32,
                positions: Some(vec![]),
                weight: 1.0,
            },
        ];
        let matcher2 = Box::new(
            PostingMatcher::new(Box::new(
                crate::lexical::index::inverted::reader::InvertedIndexPostingIterator::new(
                    postings2,
                ),
            ))
            .unwrap(),
        );

        let mut conjunction = ConjunctionMatcher::new(vec![matcher1, matcher2]).unwrap();

        // Should match documents 2, 4, 6 (intersection)
        assert_eq!(conjunction.doc_id(), 2);
        assert!(!conjunction.is_exhausted());

        assert!(conjunction.next().unwrap());
        assert_eq!(conjunction.doc_id(), 4);

        assert!(conjunction.next().unwrap());
        assert_eq!(conjunction.doc_id(), 6);

        assert!(!conjunction.next().unwrap());
        assert!(conjunction.is_exhausted());
    }

    // ---- `ConjunctionMatcher` keeps its clauses' documents, Issue #1886 ----

    /// A posting matcher over `doc_ids` (Issue #1886).
    fn conjunction_test_clause(doc_ids: &[u64]) -> Box<dyn Matcher> {
        let postings = doc_ids
            .iter()
            .map(|&d| crate::lexical::index::inverted::core::posting::Posting::new(d))
            .collect();
        Box::new(
            PostingMatcher::new(Box::new(
                crate::lexical::index::inverted::reader::InvertedIndexPostingIterator::new(
                    postings,
                ),
            ))
            .unwrap(),
        )
    }

    /// The doc ids of `n` clauses over `1..=2000`, drawn from `seed`
    /// (Issue #1886). The clauses share a base of about 3% of the ids, so
    /// that they meet however many there are, and each adds ids at a
    /// density taken in turn from 95%, 50%, 10% and 2%.
    fn conjunction_test_sets(n: usize, seed: u64) -> Vec<Vec<u64>> {
        use rand::rngs::StdRng;
        use rand::{RngExt, SeedableRng};

        let mut rng = StdRng::seed_from_u64(seed);
        let base: Vec<bool> = (0..=2000)
            .map(|_| rng.random_range(0..100u32) < 3)
            .collect();
        let densities = [95u32, 50, 10, 2];
        (0..n)
            .map(|c| {
                let density = densities[(c + seed as usize) % densities.len()];
                (1..=2000u64)
                    .filter(|&d| base[d as usize] || rng.random_range(0..100u32) < density)
                    .collect()
            })
            .collect()
    }

    /// The sorted doc ids every set holds (Issue #1886).
    fn conjunction_test_intersection(sets: &[Vec<u64>]) -> Vec<u64> {
        sets[0]
            .iter()
            .copied()
            .filter(|d| sets[1..].iter().all(|s| s.binary_search(d).is_ok()))
            .collect()
    }

    /// The clauses' doc ids of the conjunction tests (Issue #1886): sets that
    /// do not overlap, an empty clause, a clause of one document, identical
    /// clauses, and 2, 3, 5 and 8 drawn clauses.
    fn conjunction_test_cases() -> Vec<(String, Vec<Vec<u64>>)> {
        let mut cases = vec![
            ("disjoint".to_string(), vec![vec![1, 3, 5], vec![2, 4, 6]]),
            ("an empty clause".to_string(), vec![vec![1, 2, 3], vec![]]),
            (
                "a clause of one document".to_string(),
                vec![(1..=50).collect(), vec![37], (30..=40).collect()],
            ),
            (
                "identical clauses".to_string(),
                vec![(1..=20).collect(), (1..=20).collect(), (1..=20).collect()],
            ),
        ];
        for n in [2usize, 3, 5, 8] {
            for seed in 0..4u64 {
                cases.push((
                    format!("n={n} seed={seed}"),
                    conjunction_test_sets(n, 1886 + seed * 17 + n as u64),
                ));
            }
        }
        cases
    }

    /// A conjunction over `sets`, each clause a posting matcher (Issue #1886).
    fn conjunction_over(sets: &[Vec<u64>]) -> ConjunctionMatcher {
        ConjunctionMatcher::new(sets.iter().map(|s| conjunction_test_clause(s)).collect()).unwrap()
    }

    /// A conjunction is positioned on the first document every clause holds,
    /// and `next()` steps through the clauses' intersection in order
    /// (Issue #1886).
    #[test]
    fn conjunction_steps_through_the_intersection_of_its_clauses() {
        let mut nonempty = 0;
        for (label, sets) in conjunction_test_cases() {
            let want = conjunction_test_intersection(&sets);
            nonempty += usize::from(!want.is_empty());
            let mut conjunction = conjunction_over(&sets);
            let mut got = Vec::new();
            if !conjunction.is_exhausted() {
                got.push(conjunction.doc_id());
                while conjunction.next().unwrap() {
                    got.push(conjunction.doc_id());
                }
            }
            assert_eq!(got, want, "{label}");
            assert!(conjunction.is_exhausted(), "{label}");
            assert_eq!(conjunction.doc_id(), u64::MAX, "{label}");
            assert!(
                !conjunction.next().unwrap(),
                "{label}: next() after the end"
            );
            assert!(
                !conjunction.skip_to(0).unwrap(),
                "{label}: skip_to after the end"
            );
        }
        assert!(nonempty >= 18, "the cases meet: {nonempty}");
    }

    /// A seeded mix of `next()` and `skip_to` on a conjunction follows a
    /// reference cursor over the clauses' intersection at every step
    /// (Issue #1886). A target behind the current document leaves it where
    /// it is; one past the end exhausts the conjunction.
    #[test]
    fn conjunction_skip_to_and_next_sequences_follow_the_intersection() {
        use rand::rngs::StdRng;
        use rand::{RngExt, SeedableRng};

        for (label, sets) in conjunction_test_cases() {
            let want = conjunction_test_intersection(&sets);
            let mut rng = StdRng::seed_from_u64(1886);
            let mut conjunction = conjunction_over(&sets);
            // The index in `want` of the conjunction's document, `want.len()`
            // once it is exhausted.
            let mut at = 0usize;
            for step in 0..400 {
                let label = format!("{label} step {step}");
                if rng.random_range(0..3u32) == 0 {
                    let more = conjunction.next().unwrap();
                    at = (at + 1).min(want.len());
                    assert_eq!(more, at < want.len(), "{label}: next()");
                } else {
                    let base = want.get(at).copied().unwrap_or(2000);
                    let delta = rng.random_range(0..300u64);
                    let target = if rng.random_range(0..5u32) == 0 {
                        base.saturating_sub(delta)
                    } else {
                        base + delta
                    };
                    let found = conjunction.skip_to(target).unwrap();
                    if at < want.len() && target > want[at] {
                        at += want[at..].partition_point(|&d| d < target);
                    }
                    assert_eq!(found, at < want.len(), "{label}: skip_to({target})");
                }
                assert_eq!(
                    conjunction.doc_id(),
                    want.get(at).copied().unwrap_or(u64::MAX),
                    "{label}: doc id"
                );
                if at >= want.len() {
                    conjunction = conjunction_over(&sets);
                    at = 0;
                }
            }
        }
    }

    /// The calls a [`CountingClause`] got (Issue #1886): its `doc_id()`
    /// calls, its moves (`next()` and `skip_to()` calls), and the moves that
    /// landed on a document (returned `Ok(true)`).
    #[derive(Debug, Default)]
    struct ClauseCalls {
        doc_id: std::sync::atomic::AtomicUsize,
        moves: std::sync::atomic::AtomicUsize,
        landed: std::sync::atomic::AtomicUsize,
    }

    impl ClauseCalls {
        /// Count a move and whether it landed, and return its result.
        fn moved(&self, result: Result<bool>) -> Result<bool> {
            use std::sync::atomic::Ordering::Relaxed;
            self.moves.fetch_add(1, Relaxed);
            if matches!(result, Ok(true)) {
                self.landed.fetch_add(1, Relaxed);
            }
            result
        }
    }

    /// A clause of a conjunction that counts its calls into `calls`
    /// (Issue #1886).
    #[derive(Debug)]
    struct CountingClause {
        inner: Box<dyn Matcher>,
        calls: std::sync::Arc<ClauseCalls>,
    }

    impl Matcher for CountingClause {
        fn doc_id(&self) -> u64 {
            self.calls
                .doc_id
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.doc_id()
        }

        fn next(&mut self) -> Result<bool> {
            self.calls.moved(self.inner.next())
        }

        fn skip_to(&mut self, target: u64) -> Result<bool> {
            self.calls.moved(self.inner.skip_to(target))
        }

        fn cost(&self) -> u64 {
            self.inner.cost()
        }

        fn is_exhausted(&self) -> bool {
            self.inner.is_exhausted()
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// A conjunction reads a clause's document once each time it moves the
    /// clause onto a document, and at no other time (Issue #1886): after
    /// `new`, each `next()` and `skip_to()` of the conjunction makes as many
    /// `doc_id()` calls on its clauses as moves that landed. A move that runs
    /// a clause out ends the conjunction without a read.
    #[test]
    fn conjunction_reads_a_clause_document_once_per_move() {
        use rand::rngs::StdRng;
        use rand::{RngExt, SeedableRng};
        use std::sync::atomic::Ordering::Relaxed;

        let mut moves_seen = 0;
        for (label, sets) in conjunction_test_cases() {
            let calls: Vec<std::sync::Arc<ClauseCalls>> =
                sets.iter().map(|_| std::sync::Arc::default()).collect();
            let clauses = sets
                .iter()
                .zip(&calls)
                .map(|(set, calls)| {
                    Box::new(CountingClause {
                        inner: conjunction_test_clause(set),
                        calls: std::sync::Arc::clone(calls),
                    }) as Box<dyn Matcher>
                })
                .collect();
            let mut conjunction = ConjunctionMatcher::new(clauses).unwrap();
            let mut rng = StdRng::seed_from_u64(1886);
            for step in 0..200 {
                for c in &calls {
                    c.doc_id.store(0, Relaxed);
                    c.moves.store(0, Relaxed);
                    c.landed.store(0, Relaxed);
                }
                if rng.random_range(0..2u32) == 0 {
                    conjunction.next().unwrap();
                } else {
                    let target = conjunction
                        .doc_id()
                        .saturating_add(rng.random_range(1..100u64));
                    conjunction.skip_to(target).unwrap();
                }
                let reads: usize = calls.iter().map(|c| c.doc_id.load(Relaxed)).sum();
                let landed: usize = calls.iter().map(|c| c.landed.load(Relaxed)).sum();
                moves_seen += calls.iter().map(|c| c.moves.load(Relaxed)).sum::<usize>();
                assert_eq!(
                    reads, landed,
                    "{label} step {step}: the clauses' doc_id() calls against their moves \
                     that landed"
                );
                if conjunction.is_exhausted() {
                    break;
                }
            }
        }
        assert!(
            moves_seen > 1000,
            "the cases move their clauses: {moves_seen}"
        );
    }

    /// A clause whose move number `fail_at` (from 1, its `next()` and
    /// `skip_to()` calls counted together) moves one document and then
    /// fails, while its other moves work (Issue #1886).
    #[derive(Debug)]
    struct FailOnceClause {
        inner: Box<dyn Matcher>,
        fail_at: usize,
        moves: usize,
    }

    impl FailOnceClause {
        /// Count a move; fail it after one document if it is the `fail_at`-th.
        fn fails_now(&mut self) -> Result<()> {
            self.moves += 1;
            if self.moves == self.fail_at {
                self.inner.next()?;
                return Err(crate::error::LaurusError::index("a clause fails once"));
            }
            Ok(())
        }
    }

    impl Matcher for FailOnceClause {
        fn doc_id(&self) -> u64 {
            self.inner.doc_id()
        }

        fn next(&mut self) -> Result<bool> {
            self.fails_now()?;
            self.inner.next()
        }

        fn skip_to(&mut self, target: u64) -> Result<bool> {
            self.fails_now()?;
            self.inner.skip_to(target)
        }

        fn cost(&self) -> u64 {
            self.inner.cost()
        }

        fn is_exhausted(&self) -> bool {
            self.inner.is_exhausted()
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// After a clause fails, a conjunction returns the error and goes on: it
    /// still returns only documents every clause holds, in order
    /// (Issue #1886). The failing clause has moved one document before it
    /// failed, so the conjunction's kept document of it is stale. It fails
    /// as the first clause (in `next()` and `skip_to()`) or as another (in a
    /// pass), at its first move or a later one, and the conjunction then
    /// goes on with `next()` and with `skip_to` one past its document, whose
    /// target the stale document may reach. A failure inside `new`, at
    /// whichever of the moves `new` makes, is the constructor's error
    /// (Issue #1918): the case ends there, and is counted apart from the
    /// errors of the moves after `new`.
    #[test]
    fn conjunction_goes_on_with_the_intersection_after_a_clause_fails() {
        let mut errors_seen = 0;
        let mut constructor_errors = 0;
        for (label, sets) in conjunction_test_cases() {
            if sets.len() < 2 {
                continue;
            }
            let want = conjunction_test_intersection(&sets);
            for (failing, fail_at) in [0usize, 1]
                .into_iter()
                .flat_map(|c| [1usize, 2, 3, 5].into_iter().map(move |n| (c, n)))
            {
                let label = format!("{label} clause {failing} fails at move {fail_at}");
                let clauses = sets
                    .iter()
                    .enumerate()
                    .map(|(c, set)| {
                        if c == failing {
                            Box::new(FailOnceClause {
                                inner: conjunction_test_clause(set),
                                fail_at,
                                moves: 0,
                            }) as Box<dyn Matcher>
                        } else {
                            conjunction_test_clause(set)
                        }
                    })
                    .collect();
                let mut conjunction = match ConjunctionMatcher::new(clauses) {
                    Ok(conjunction) => conjunction,
                    Err(_) => {
                        constructor_errors += 1;
                        continue;
                    }
                };
                let mut got = Vec::new();
                if !conjunction.is_exhausted() {
                    got.push(conjunction.doc_id());
                }
                for step in 0..10_000 {
                    let moved = if step % 2 == 0 {
                        conjunction.next()
                    } else {
                        let target = conjunction.doc_id().saturating_add(1);
                        conjunction.skip_to(target)
                    };
                    match moved {
                        Ok(true) => got.push(conjunction.doc_id()),
                        Ok(false) => break,
                        Err(_) => errors_seen += 1,
                    }
                }
                assert!(conjunction.is_exhausted(), "{label}: runs out");
                assert!(
                    got.windows(2).all(|w| w[0] < w[1]),
                    "{label}: in order, {got:?}"
                );
                assert!(
                    got.iter().all(|d| want.binary_search(d).is_ok()),
                    "{label}: only the intersection, {got:?}"
                );
            }
        }
        assert!(
            errors_seen > 20,
            "the clauses fail after new: {errors_seen}"
        );
        assert!(
            constructor_errors > 0,
            "the clauses fail inside new: {constructor_errors}"
        );
    }

    #[test]
    fn test_conjunction_not_matcher() {
        // Positive matcher: documents 0, 1, 2, 3, 4, 5
        let postings_pos = vec![
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 0,
                frequency: 1,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 1,
                frequency: 1,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 2,
                frequency: 1,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 3,
                frequency: 1,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 4,
                frequency: 1,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 5,
                frequency: 1,
                positions: Some(vec![]),
                weight: 1.0,
            },
        ];
        let positive = Box::new(
            PostingMatcher::new(Box::new(
                crate::lexical::index::inverted::reader::InvertedIndexPostingIterator::new(
                    postings_pos,
                ),
            ))
            .unwrap(),
        );

        // Negative matcher: documents 1, 3, 5
        let postings_neg = vec![
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 1,
                frequency: 1,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 3,
                frequency: 1,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 5,
                frequency: 1,
                positions: Some(vec![]),
                weight: 1.0,
            },
        ];
        let negative = Box::new(
            PostingMatcher::new(Box::new(
                crate::lexical::index::inverted::reader::InvertedIndexPostingIterator::new(
                    postings_neg,
                ),
            ))
            .unwrap(),
        );

        let mut conj_not = ConjunctionNotMatcher::new(positive, vec![negative]).unwrap();

        // Should match documents 0, 2, 4 (positive minus negative)
        assert_eq!(conj_not.doc_id(), 0);
        assert!(!conj_not.is_exhausted());

        assert!(conj_not.next().unwrap());
        assert_eq!(conj_not.doc_id(), 2);

        assert!(conj_not.next().unwrap());
        assert_eq!(conj_not.doc_id(), 4);

        assert!(!conj_not.next().unwrap());
        assert!(conj_not.is_exhausted());
    }

    #[test]
    fn test_not_matcher() {
        // Negative matcher: documents 1, 3, 5
        let postings_neg = vec![
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 1,
                frequency: 1,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 3,
                frequency: 1,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 5,
                frequency: 1,
                positions: Some(vec![]),
                weight: 1.0,
            },
        ];
        let negative = Box::new(
            PostingMatcher::new(Box::new(
                crate::lexical::index::inverted::reader::InvertedIndexPostingIterator::new(
                    postings_neg,
                ),
            ))
            .unwrap(),
        );

        let mut not_matcher = NotMatcher::new(negative, 7).unwrap();

        // Should match documents 0, 2, 4, 6 (all except 1, 3, 5)
        assert_eq!(not_matcher.doc_id(), 0);
        assert!(!not_matcher.is_exhausted());

        assert!(not_matcher.next().unwrap());
        assert_eq!(not_matcher.doc_id(), 2);

        assert!(not_matcher.next().unwrap());
        assert_eq!(not_matcher.doc_id(), 4);

        assert!(not_matcher.next().unwrap());
        assert_eq!(not_matcher.doc_id(), 6);

        assert!(!not_matcher.next().unwrap());
        assert!(not_matcher.is_exhausted());
    }

    #[test]
    fn test_conjunction_matcher_empty() {
        let conjunction = ConjunctionMatcher::new(vec![]).unwrap();
        assert_eq!(conjunction.doc_id(), u64::MAX);
        assert!(conjunction.is_exhausted());
    }

    #[test]
    fn test_conjunction_matcher_no_overlap() {
        // Create two posting matchers with no overlapping documents
        let postings1 = vec![
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 0,
                frequency: 1_u32,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 2,
                frequency: 1_u32,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 4,
                frequency: 1_u32,
                positions: Some(vec![]),
                weight: 1.0,
            },
        ];
        let matcher1 = Box::new(
            PostingMatcher::new(Box::new(
                crate::lexical::index::inverted::reader::InvertedIndexPostingIterator::new(
                    postings1,
                ),
            ))
            .unwrap(),
        );

        let postings2 = vec![
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 1,
                frequency: 1_u32,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 3,
                frequency: 1_u32,
                positions: Some(vec![]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 5,
                frequency: 1_u32,
                positions: Some(vec![]),
                weight: 1.0,
            },
        ];
        let matcher2 = Box::new(
            PostingMatcher::new(Box::new(
                crate::lexical::index::inverted::reader::InvertedIndexPostingIterator::new(
                    postings2,
                ),
            ))
            .unwrap(),
        );

        let conjunction = ConjunctionMatcher::new(vec![matcher1, matcher2]).unwrap();

        // Should have no matches
        assert_eq!(conjunction.doc_id(), u64::MAX);
        assert!(conjunction.is_exhausted());
    }

    /// A heap entry of [`DisjunctionAsItWas`]: only the sub-matcher, so
    /// every comparison asks both sides for their documents.
    #[derive(Debug)]
    struct EntryAsItWas {
        matcher: Box<dyn Matcher>,
    }

    impl PartialEq for EntryAsItWas {
        fn eq(&self, other: &Self) -> bool {
            self.matcher.doc_id() == other.matcher.doc_id()
        }
    }

    impl Eq for EntryAsItWas {}

    impl PartialOrd for EntryAsItWas {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    impl Ord for EntryAsItWas {
        fn cmp(&self, other: &Self) -> Ordering {
            other.matcher.doc_id().cmp(&self.matcher.doc_id())
        }
    }

    /// The [`DisjunctionMatcher`] as it was before Issue #592: it asks the
    /// sub-matchers for their documents at every comparison, pops and pushes
    /// each one it moves, and moves every one on a `skip_to`. The matcher
    /// must return what this one returns.
    #[derive(Debug)]
    struct DisjunctionAsItWas {
        heap: BinaryHeap<EntryAsItWas>,
        current_doc: u64,
        exhausted: bool,
    }

    impl DisjunctionAsItWas {
        fn new(matchers: Vec<Box<dyn Matcher>>) -> Self {
            let mut heap = BinaryHeap::new();
            for matcher in matchers {
                if !matcher.is_exhausted() {
                    heap.push(EntryAsItWas { matcher });
                }
            }
            let current_doc = heap
                .peek()
                .map(|entry| entry.matcher.doc_id())
                .unwrap_or(u64::MAX);
            let exhausted = heap.is_empty();
            DisjunctionAsItWas {
                heap,
                current_doc,
                exhausted,
            }
        }

        fn settle(&mut self) {
            if let Some(entry) = self.heap.peek() {
                self.current_doc = entry.matcher.doc_id();
            } else {
                self.current_doc = u64::MAX;
                self.exhausted = true;
            }
        }
    }

    impl Matcher for DisjunctionAsItWas {
        fn doc_id(&self) -> u64 {
            self.current_doc
        }

        fn next(&mut self) -> Result<bool> {
            if self.exhausted {
                return Ok(false);
            }
            let current_doc = self.current_doc;
            let mut reinsert = Vec::new();
            while let Some(entry) = self.heap.peek() {
                if entry.matcher.doc_id() == current_doc {
                    let mut entry = self.heap.pop().unwrap();
                    if entry.matcher.next()? && !entry.matcher.is_exhausted() {
                        reinsert.push(entry);
                    }
                } else {
                    break;
                }
            }
            while let Some(entry) = reinsert.pop() {
                self.heap.push(entry);
            }
            self.settle();
            Ok(!self.exhausted)
        }

        fn skip_to(&mut self, target: u64) -> Result<bool> {
            if self.exhausted || target <= self.current_doc {
                return Ok(!self.exhausted);
            }
            let mut reinsert = Vec::new();
            while let Some(mut entry) = self.heap.pop() {
                if entry.matcher.skip_to(target)? && !entry.matcher.is_exhausted() {
                    reinsert.push(entry);
                }
            }
            while let Some(entry) = reinsert.pop() {
                self.heap.push(entry);
            }
            self.settle();
            Ok(!self.exhausted)
        }

        fn cost(&self) -> u64 {
            0
        }

        fn term_freq(&self) -> u64 {
            let mut total_freq = 0;
            for entry in self.heap.iter() {
                if entry.matcher.doc_id() == self.current_doc {
                    total_freq += entry.matcher.term_freq();
                }
            }
            total_freq
        }

        fn is_exhausted(&self) -> bool {
            self.exhausted
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// A sub-matcher of a case: postings `(doc, frequency)`, or a nested
    /// disjunction of postings.
    enum CaseClause {
        Leaf(Vec<(u64, u32)>),
        Nested(Vec<Vec<(u64, u32)>>),
    }

    fn postings_matcher(postings: &[(u64, u32)]) -> Box<dyn Matcher> {
        Box::new(posting_matcher(postings))
    }

    fn posting_matcher(postings: &[(u64, u32)]) -> PostingMatcher {
        use crate::lexical::index::inverted::core::posting::Posting;
        use crate::lexical::index::inverted::reader::InvertedIndexPostingIterator;
        PostingMatcher::new(Box::new(InvertedIndexPostingIterator::new(
            postings
                .iter()
                .map(|&(doc_id, freq)| Posting::with_frequency(doc_id, freq))
                .collect(),
        )))
        .unwrap()
    }

    /// splitmix64, for cases that are the same on every run.
    struct Seeded(u64);

    impl Seeded {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }

        /// The postings of one sub-matcher over documents `0..200`: some of
        /// the documents every sub-matcher of the case may share, and some
        /// of its own, each with a frequency of 1 to 4. One in eight is
        /// empty.
        fn postings(&mut self, shared: &[u64]) -> Vec<(u64, u32)> {
            if self.below(8) == 0 {
                return Vec::new();
            }
            let density = 1 + self.below(6);
            let docs: Vec<u64> = (0..200)
                .filter(|d| {
                    (shared.binary_search(d).is_ok() && self.below(3) != 0)
                        || self.below(20) < density
                })
                .collect();
            docs.into_iter()
                .map(|d| (d, 1 + self.below(4) as u32))
                .collect()
        }

        /// 1 to 8 sub-matchers, one in ten of them a nested disjunction of
        /// 2 or 3.
        fn case(&mut self) -> Vec<CaseClause> {
            let shared: Vec<u64> = (0..200).filter(|_| self.below(5) == 0).collect();
            (0..1 + self.below(8))
                .map(|_| {
                    if self.below(10) == 0 {
                        CaseClause::Nested(
                            (0..2 + self.below(2))
                                .map(|_| self.postings(&shared))
                                .collect(),
                        )
                    } else {
                        CaseClause::Leaf(self.postings(&shared))
                    }
                })
                .collect()
        }
    }

    /// Issue #592: after every `next` and `skip_to`, the matcher returns what
    /// the matcher as it was returns, and is on the same document with the
    /// same term frequency. The cases mix empty sub-matchers, documents
    /// several sub-matchers share, nested disjunctions, and targets at or
    /// before the current document, a little or far ahead, and past the end.
    #[test]
    fn a_disjunction_returns_what_the_disjunction_as_it_was_returns() {
        let mut seeded = Seeded(592);
        let (mut shared_steps, mut behind, mut nested, mut empty) = (0, 0, 0, 0);
        for n in 0..300 {
            let case = seeded.case();
            for clause in &case {
                match clause {
                    CaseClause::Leaf(p) => empty += usize::from(p.is_empty()),
                    CaseClause::Nested(_) => nested += 1,
                }
            }
            let build = |old: bool| -> Box<dyn Matcher> {
                let subs = case
                    .iter()
                    .map(|clause| match clause {
                        CaseClause::Leaf(p) => postings_matcher(p),
                        CaseClause::Nested(lists) => {
                            let inner = lists.iter().map(|p| postings_matcher(p)).collect();
                            if old {
                                Box::new(DisjunctionAsItWas::new(inner)) as Box<dyn Matcher>
                            } else {
                                Box::new(DisjunctionMatcher::new(inner))
                            }
                        }
                    })
                    .collect();
                if old {
                    Box::new(DisjunctionAsItWas::new(subs))
                } else {
                    Box::new(DisjunctionMatcher::new(subs))
                }
            };
            let (mut expected, mut actual) = (build(true), build(false));
            let state = |m: &dyn Matcher| (m.doc_id(), m.term_freq(), m.is_exhausted());
            assert_eq!(
                state(actual.as_ref()),
                state(expected.as_ref()),
                "case {n}, start"
            );
            for step in 0..80 {
                let doc = expected.doc_id();
                let (op, got, want) = if seeded.below(3) != 0 {
                    (
                        "next".to_string(),
                        actual.next().unwrap(),
                        expected.next().unwrap(),
                    )
                } else {
                    let target = match seeded.below(5) {
                        0 => doc.saturating_sub(seeded.below(4)),
                        1 => doc.saturating_add(1 + seeded.below(4)),
                        2 => doc.saturating_add(10 + seeded.below(60)),
                        3 => 1_000,
                        _ => doc.saturating_add(seeded.below(3)),
                    };
                    behind += usize::from(target <= doc && doc != u64::MAX);
                    (
                        format!("skip_to({target})"),
                        actual.skip_to(target).unwrap(),
                        expected.skip_to(target).unwrap(),
                    )
                };
                let at = format!("case {n}, step {step}, {op}");
                assert_eq!(got, want, "return value of {at}");
                assert_eq!(
                    state(actual.as_ref()),
                    state(expected.as_ref()),
                    "state after {at}"
                );
                shared_steps += usize::from(expected.term_freq() > 4);
            }
        }
        // The cases do what they are for: steps on documents several
        // sub-matchers share (a frequency above 4, the most one has), targets
        // at or before the current document, nested disjunctions, and empty
        // sub-matchers.
        assert!(
            shared_steps > 1_000,
            "{shared_steps} steps on a shared document"
        );
        assert!(
            behind > 300,
            "{behind} targets at or before the current document"
        );
        assert!(nested > 100, "{nested} nested disjunctions");
        assert!(empty > 100, "{empty} empty sub-matchers");
    }

    /// The documents, the bits of the frequencies to score them with, and
    /// whether a document is left, read one document at a time as the
    /// default search loop read them before Issue #588.
    fn read_one_at_a_time(
        matcher: &mut dyn Matcher,
        capacity: usize,
    ) -> (Vec<u64>, Vec<u32>, bool) {
        let (mut docs, mut tfs) = (Vec::new(), Vec::new());
        loop {
            if matcher.is_exhausted() || matcher.doc_id() == u64::MAX {
                return (docs, tfs, false);
            }
            if docs.len() == capacity {
                return (docs, tfs, true);
            }
            docs.push(matcher.doc_id());
            tfs.push(matcher.weighted_term_freq().to_bits());
            if !matcher.next().unwrap() {
                return (docs, tfs, false);
            }
        }
    }

    /// Issue #588: `fill_block` copies what reading one document at a time
    /// reads, says whether a document is left where that reading stops, and
    /// leaves the matcher where that reading leaves it. The matchers are a
    /// posting matcher, which copies from its posting iterator, and matchers
    /// that take the trait's default: a disjunction, a conjunction, and a
    /// weighted synonym's, whose frequencies are not whole numbers. Buffers of
    /// 0 to 9 are mixed with `next` and `skip_to`.
    #[test]
    fn fill_block_reads_what_reading_one_document_at_a_time_reads() {
        use crate::lexical::query::synonym::WeightedSynonymMatcher;

        let mut seeded = Seeded(588);
        let kinds = ["posting", "disjunction", "conjunction", "weighted synonym"];
        let (mut full, mut ends, mut weighted, mut empty) = (0, 0, 0, 0);
        for n in 0..400 {
            let kind = kinds[n % kinds.len()];
            let shared: Vec<u64> = (0..200).filter(|_| seeded.below(4) == 0).collect();
            let lists: Vec<Vec<(u64, u32)>> = (0..1 + seeded.below(3))
                .map(|_| seeded.postings(&shared))
                .collect();
            let weights: Vec<f32> = lists
                .iter()
                .map(|_| [0.25, 0.5, 1.0][seeded.below(3) as usize])
                .collect();
            let build = || -> Box<dyn Matcher> {
                let each = || lists.iter().map(|p| postings_matcher(p)).collect();
                match kind {
                    "posting" => postings_matcher(&lists[0]),
                    "disjunction" => Box::new(DisjunctionMatcher::new(each())),
                    "conjunction" => Box::new(ConjunctionMatcher::new(each()).unwrap()),
                    _ => Box::new(WeightedSynonymMatcher::new(
                        lists
                            .iter()
                            .zip(&weights)
                            .map(|(p, &weight)| (posting_matcher(p), weight))
                            .collect(),
                    )),
                }
            };
            let (mut actual, mut expected) = (build(), build());
            empty += usize::from(expected.is_exhausted());
            let state = |m: &dyn Matcher| {
                (
                    m.doc_id(),
                    m.weighted_term_freq().to_bits(),
                    m.is_exhausted(),
                )
            };
            for step in 0..60 {
                let doc = expected.doc_id();
                let at = format!("case {n} ({kind}), step {step}");
                match seeded.below(4) {
                    0 | 1 => {
                        let capacity = seeded.below(10) as usize;
                        let (mut docs, mut tfs) = (vec![0u64; capacity], vec![0f32; capacity]);
                        let (got, more) = actual.fill_block(&mut docs, &mut tfs).unwrap();
                        let (want_docs, want_tfs, want_more) =
                            read_one_at_a_time(expected.as_mut(), capacity);
                        assert_eq!(
                            docs[..got],
                            want_docs[..],
                            "documents of fill_block({capacity}) at {at}"
                        );
                        let got_tfs: Vec<u32> = tfs[..got].iter().map(|tf| tf.to_bits()).collect();
                        assert_eq!(
                            got_tfs, want_tfs,
                            "frequencies of fill_block({capacity}) at {at}"
                        );
                        assert_eq!(more, want_more, "whether a document is left at {at}");
                        full += usize::from(capacity > 0 && got == capacity && more);
                        ends += usize::from(got > 0 && !more);
                        weighted += tfs[..got].iter().filter(|tf| tf.fract() != 0.0).count();
                    }
                    2 => assert_eq!(
                        actual.next().unwrap(),
                        expected.next().unwrap(),
                        "next at {at}"
                    ),
                    _ => {
                        let target = doc.saturating_add(seeded.below(30));
                        assert_eq!(
                            actual.skip_to(target).unwrap(),
                            expected.skip_to(target).unwrap(),
                            "skip_to({target}) at {at}"
                        );
                    }
                }
                assert_eq!(
                    state(actual.as_ref()),
                    state(expected.as_ref()),
                    "state after {at}"
                );
            }
        }
        // The cases do what they are for: full buffers with documents left,
        // reads that reach the end, frequencies a weight made fractional, and
        // matchers with no document at all.
        assert!(full > 1_000, "{full} full buffers");
        assert!(ends > 100, "{ends} reads that reach the end");
        assert!(weighted > 100, "{weighted} fractional frequencies");
        assert!(empty > 10, "{empty} empty matchers");
    }

    /// Postings whose every move fails (Issue #1918).
    #[derive(Debug)]
    struct FailingPostings;

    impl PostingIterator for FailingPostings {
        fn doc_id(&self) -> u64 {
            u64::MAX
        }

        fn term_freq(&self) -> u64 {
            0
        }

        fn positions(&self) -> Result<Vec<u64>> {
            Ok(vec![])
        }

        fn next(&mut self) -> Result<bool> {
            Err(crate::error::LaurusError::index("the postings fail"))
        }

        fn skip_to(&mut self, _target: u64) -> Result<bool> {
            Err(crate::error::LaurusError::index("the postings fail"))
        }

        fn cost(&self) -> u64 {
            1
        }
    }

    /// Each constructor returns the error of a child's first move, rather
    /// than a matcher with no document (Issue #1918). The children sit
    /// where the constructor has to move them; with children that move, the
    /// same constructors stand on the documents expected.
    #[test]
    fn constructors_return_a_childs_first_move_error() {
        use crate::lexical::index::inverted::core::posting::Posting;
        use crate::lexical::index::inverted::reader::InvertedIndexPostingIterator;

        let moves = |docs: &[u64], fail_at: u64| -> Box<dyn Matcher> {
            Box::new(FailingMoves::new(docs.to_vec(), fail_at))
        };
        let expect_error = |name: &str, built: Result<u64>, want: &str| match built {
            Ok(doc) => panic!("{name}: built on doc {doc}, not an error"),
            Err(error) => assert!(error.to_string().contains(want), "{name}: {error}"),
        };

        // The posting matcher moves its iterator to the first document.
        let postings = vec![Posting {
            doc_id: 3,
            frequency: 1,
            positions: Some(vec![]),
            weight: 1.0,
        }];
        let posting =
            PostingMatcher::new(Box::new(InvertedIndexPostingIterator::new(postings))).unwrap();
        assert_eq!(posting.doc_id(), 3);
        expect_error(
            "PostingMatcher::new",
            PostingMatcher::new(Box::new(FailingPostings)).map(|m| m.doc_id()),
            "the postings fail",
        );

        // The conjunction moves the child on doc 0 to doc 5.
        let conjunction =
            ConjunctionMatcher::new(vec![moves(&[0, 5, 7], u64::MAX), moves(&[5, 7], u64::MAX)])
                .unwrap();
        assert_eq!(conjunction.doc_id(), 5);
        expect_error(
            "ConjunctionMatcher::new",
            ConjunctionMatcher::new(vec![moves(&[0, 5, 7], 5), moves(&[5, 7], u64::MAX)])
                .map(|m| m.doc_id()),
            "a move to doc 5 fails",
        );

        // The negative child on doc 0 moves to the positive child's doc 1.
        let not =
            ConjunctionNotMatcher::new(moves(&[1, 2, 3], u64::MAX), vec![moves(&[0, 1], u64::MAX)])
                .unwrap();
        assert_eq!(not.doc_id(), 2);
        expect_error(
            "ConjunctionNotMatcher::new",
            ConjunctionNotMatcher::new(moves(&[1, 2, 3], u64::MAX), vec![moves(&[0, 1], 1)])
                .map(|m| m.doc_id()),
            "a move to doc 1 fails",
        );

        // The negative child holds doc 0, so the matcher moves it to doc 1.
        let dense_not = NotMatcher::new(moves(&[0, 1], u64::MAX), 10).unwrap();
        assert_eq!(dense_not.doc_id(), 2);
        expect_error(
            "NotMatcher::new",
            NotMatcher::new(moves(&[0, 1], 1), 10).map(|m| m.doc_id()),
            "a move to doc 1 fails",
        );
    }
}

/// A matcher that works with pre-computed document IDs.
/// This is used for BKD Tree results where document IDs are already filtered.
#[derive(Debug)]
pub struct PreComputedMatcher {
    /// Pre-sorted document IDs that match the query.
    doc_ids: Vec<u64>,
    /// Current position in the doc_ids vector.
    current_index: usize,
    /// Whether this matcher is exhausted.
    exhausted: bool,
}

impl PreComputedMatcher {
    /// Create a new pre-computed matcher with sorted document IDs.
    pub fn new(mut doc_ids: Vec<u64>) -> Self {
        doc_ids.sort_unstable();
        doc_ids.dedup();

        let exhausted = doc_ids.is_empty();

        PreComputedMatcher {
            doc_ids,
            current_index: 0,
            exhausted,
        }
    }

    /// Create an empty pre-computed matcher.
    pub fn empty() -> Self {
        PreComputedMatcher {
            doc_ids: Vec::new(),
            current_index: 0,
            exhausted: true,
        }
    }
}

impl Matcher for PreComputedMatcher {
    fn doc_id(&self) -> u64 {
        if self.exhausted || self.current_index >= self.doc_ids.len() {
            u64::MAX
        } else {
            self.doc_ids[self.current_index]
        }
    }

    fn next(&mut self) -> Result<bool> {
        if self.exhausted {
            return Ok(false);
        }

        self.current_index += 1;
        if self.current_index >= self.doc_ids.len() {
            self.exhausted = true;
            Ok(false)
        } else {
            Ok(true)
        }
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        if self.exhausted {
            return Ok(false);
        }

        // Binary search for the first doc_id >= target
        let mut left = self.current_index;
        let mut right = self.doc_ids.len();

        while left < right {
            let mid = left + (right - left) / 2;
            if self.doc_ids[mid] >= target {
                right = mid;
            } else {
                left = mid + 1;
            }
        }

        self.current_index = left;
        if self.current_index >= self.doc_ids.len() {
            self.exhausted = true;
            Ok(false)
        } else {
            Ok(true)
        }
    }

    fn cost(&self) -> u64 {
        self.doc_ids.len() as u64
    }

    fn is_exhausted(&self) -> bool {
        self.exhausted
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A matcher over fixed documents whose moves fail once they would land on a
/// document at or after `fail_at`, for the tests that a child's move error
/// reaches the search (Issue #1918). It is positioned on its first document
/// when built, as every matcher is, without a move.
#[cfg(test)]
#[derive(Debug)]
pub(crate) struct FailingMoves {
    /// The documents, ascending.
    docs: Vec<u64>,
    /// The index of the current document in `docs`.
    position: usize,
    /// A move that would land on this document or a later one fails.
    fail_at: u64,
}

#[cfg(test)]
impl FailingMoves {
    /// A matcher over `docs` (ascending), on its first one.
    pub(crate) fn new(docs: Vec<u64>, fail_at: u64) -> Self {
        FailingMoves {
            docs,
            position: 0,
            fail_at,
        }
    }

    /// Land on `docs[position]`, unless that document is at or after
    /// `fail_at`.
    fn land(&mut self, position: usize) -> Result<bool> {
        if self
            .docs
            .get(position)
            .is_some_and(|&doc| doc >= self.fail_at)
        {
            return Err(crate::error::LaurusError::index(format!(
                "a move to doc {} fails",
                self.docs[position]
            )));
        }
        self.position = position;
        Ok(position < self.docs.len())
    }
}

#[cfg(test)]
impl Matcher for FailingMoves {
    fn doc_id(&self) -> u64 {
        self.docs.get(self.position).copied().unwrap_or(u64::MAX)
    }

    fn next(&mut self) -> Result<bool> {
        self.land((self.position + 1).min(self.docs.len()))
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        let from = self.position.min(self.docs.len());
        let position = from + self.docs[from..].partition_point(|&doc| doc < target);
        self.land(position)
    }

    fn cost(&self) -> u64 {
        self.docs.len() as u64
    }

    fn is_exhausted(&self) -> bool {
        self.position >= self.docs.len()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Concrete-type dispatch enum for the production matcher hot path
/// (#466). Used by `BooleanScorer` and `BlockMaxOrExecutor` so that
/// the per-doc `skip_to` / `next` / `term_freq` calls in the inner
/// loop dispatch by `match` (BM25-friendly inlining) instead of
/// through a vtable.
#[derive(Debug)]
pub enum LeafMatcher {
    /// `PostingMatcher` — production hot-path leaf matcher. Boxed
    /// so the enum stays narrow and `Vec<(LeafScorer, LeafMatcher)>`
    /// remains cache-friendly inside the BMW pivot loop.
    Posting(Box<PostingMatcher>),
    /// `EmptyMatcher` — empty-result clause.
    Empty(Box<EmptyMatcher>),
    /// `AllMatcher` — match-all (filter) clause.
    All(Box<AllMatcher>),
    /// Trait-object fallback for compound matchers (`DisjunctionMatcher`,
    /// `ConjunctionMatcher`, etc.) and any custom `Matcher` impl.
    Other(Box<dyn Matcher>),
}

impl LeafMatcher {
    /// Specialise a `Box<dyn Matcher>` into a concrete enum variant
    /// when the matcher is one of the production hot-path types.
    /// Falls back to [`LeafMatcher::Other`] otherwise.
    pub fn from_box(b: Box<dyn Matcher>) -> Self {
        use std::any::TypeId;
        let tid = b.as_any().type_id();
        if tid == TypeId::of::<PostingMatcher>() {
            // SAFETY: TypeId equality guarantees the trait object's
            // concrete type. Convert via raw pointer cast.
            let raw: *mut dyn Matcher = Box::into_raw(b);
            let m: Box<PostingMatcher> = unsafe { Box::from_raw(raw as *mut PostingMatcher) };
            LeafMatcher::Posting(m)
        } else if tid == TypeId::of::<EmptyMatcher>() {
            let raw: *mut dyn Matcher = Box::into_raw(b);
            let m: Box<EmptyMatcher> = unsafe { Box::from_raw(raw as *mut EmptyMatcher) };
            LeafMatcher::Empty(m)
        } else if tid == TypeId::of::<AllMatcher>() {
            let raw: *mut dyn Matcher = Box::into_raw(b);
            let m: Box<AllMatcher> = unsafe { Box::from_raw(raw as *mut AllMatcher) };
            LeafMatcher::All(m)
        } else {
            LeafMatcher::Other(b)
        }
    }

    #[inline(always)]
    pub fn doc_id(&self) -> u64 {
        match self {
            LeafMatcher::Posting(m) => m.doc_id(),
            LeafMatcher::Empty(m) => m.doc_id(),
            LeafMatcher::All(m) => m.doc_id(),
            LeafMatcher::Other(m) => m.doc_id(),
        }
    }

    #[inline(always)]
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Result<bool> {
        match self {
            LeafMatcher::Posting(m) => m.next(),
            LeafMatcher::Empty(m) => m.next(),
            LeafMatcher::All(m) => m.next(),
            LeafMatcher::Other(m) => m.next(),
        }
    }

    #[inline(always)]
    pub fn skip_to(&mut self, target: u64) -> Result<bool> {
        match self {
            LeafMatcher::Posting(m) => m.skip_to(target),
            LeafMatcher::Empty(m) => m.skip_to(target),
            LeafMatcher::All(m) => m.skip_to(target),
            LeafMatcher::Other(m) => m.skip_to(target),
        }
    }

    #[inline(always)]
    pub fn is_exhausted(&self) -> bool {
        match self {
            LeafMatcher::Posting(m) => m.is_exhausted(),
            LeafMatcher::Empty(m) => m.is_exhausted(),
            LeafMatcher::All(m) => m.is_exhausted(),
            LeafMatcher::Other(m) => m.is_exhausted(),
        }
    }

    #[inline(always)]
    pub fn term_freq(&self) -> u64 {
        match self {
            LeafMatcher::Posting(m) => m.term_freq(),
            LeafMatcher::Empty(m) => m.term_freq(),
            LeafMatcher::All(m) => m.term_freq(),
            LeafMatcher::Other(m) => m.term_freq(),
        }
    }

    /// The frequency to score the current document with
    /// ([`Matcher::weighted_term_freq`]).
    #[inline(always)]
    pub fn weighted_term_freq(&self) -> f32 {
        match self {
            LeafMatcher::Posting(m) => m.weighted_term_freq(),
            LeafMatcher::Empty(m) => m.weighted_term_freq(),
            LeafMatcher::All(m) => m.weighted_term_freq(),
            LeafMatcher::Other(m) => m.weighted_term_freq(),
        }
    }
}
