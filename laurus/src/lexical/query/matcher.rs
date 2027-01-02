//! Matcher implementations for query execution.

use std::borrow::Borrow;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::collections::binary_heap::PeekMut;
use std::fmt::Debug;

use crate::error::Result;
use crate::lexical::index::structures::doc_bit_set::DocBitSet;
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

    /// What the current document's score is made from: the value every
    /// consumer passes to [`Scorer::score`](super::scorer::Scorer::score) as
    /// the term frequency.
    ///
    /// For most matchers it is [`term_freq`](Self::term_freq). A weighted
    /// synonym's alternatives weigh their occurrences by their token boosts
    /// (Issue #1704), a sloppy phrase its matches by their slack, and a geo
    /// query that checks DocValues gives the document's score. A matcher made
    /// with its scorer by
    /// [`Query::matcher_scorer`](super::Query::matcher_scorer) may give what
    /// only that scorer reads: a Boolean query's gives the sum of its
    /// clauses' scores (Issue #2121), so that each clause's postings are read
    /// once, by the matcher that finds the document.
    ///
    /// It takes `&mut self` as a clause that does not decide which documents
    /// match, such as a `Should` clause beside a `Must` one, is moved to the
    /// document here.
    ///
    /// # Errors
    ///
    /// Returns an error if a clause cannot be moved to the document or
    /// scored there.
    #[inline]
    fn score_input(&mut self) -> Result<f32> {
        Ok(self.term_freq() as f32)
    }

    /// Whether this matcher has a two-phase view (Issue #579), as Lucene's
    /// `TwoPhaseIterator`: an approximation, moved by
    /// [`approximate_next`](Self::approximate_next) and
    /// [`approximate_advance`](Self::approximate_advance), which is cheaper to
    /// move than the matches themselves, and [`matches`](Self::matches), which
    /// tells whether a candidate is a match. A phrase's approximation is the
    /// documents where all its terms are, and `matches` reads their positions.
    ///
    /// A consumer that only needs to know whether a document matches, such as
    /// a conjunction, an exclusion or a scorer, moves its children by their
    /// approximations and confirms a document only where they all agree; a
    /// conjunction confirms its two-phase children cheapest
    /// [`match_cost`](Self::match_cost) first. A matcher without a
    /// two-phase view keeps the defaults, under which its approximation is
    /// its matches.
    ///
    /// The contract of the two-phase methods:
    ///
    /// - An approximate move lands on a candidate, or on a lower bound of the
    ///   next candidate, never past it, and returns that document (`u64::MAX`
    ///   once there is none left). A phrase whose terms do not line up stops
    ///   on such a lower bound, as Tantivy's `seek_danger` does, rather than
    ///   moving its terms until they do;
    ///   [`approximation_on_doc`](Self::approximation_on_doc) then tells
    ///   whether the document is a candidate.
    /// - `approximation_on_doc` and `matches` never move
    ///   [`doc_id`](Self::doc_id), so that a consumer that keeps a child's
    ///   document, as a disjunction's heap does, stays right. `matches` is
    ///   right without `approximation_on_doc` before it.
    /// - [`term_freq`](Self::term_freq) and
    ///   [`score_input`](Self::score_input) hold on a confirmed
    ///   match only: after [`next`](Self::next) or [`skip_to`](Self::skip_to)
    ///   returned `true`, or after `matches` did.
    /// - `next` and `skip_to` land on a confirmed match from any state, as
    ///   Lucene's `TwoPhaseIterator.asDocIdSetIterator` does: `next` moves
    ///   past the current document, and `skip_to` confirms the current one
    ///   first when it is not confirmed and at or past its target.
    /// - A matcher that returned an error is not used again: the error ends
    ///   the search, and what the matcher's methods would return after it
    ///   is not specified.
    /// - A wrapper forwards all of these methods or none of them: forwarding
    ///   the approximate moves without `matches` would report every
    ///   candidate as a match.
    fn is_two_phase(&self) -> bool {
        false
    }

    /// Move the approximation to its next document, and return it, or
    /// `u64::MAX` once there is none left (see
    /// [`is_two_phase`](Self::is_two_phase)). The default is
    /// [`next`](Self::next).
    fn approximate_next(&mut self) -> Result<u64> {
        if self.next()? {
            Ok(self.doc_id())
        } else {
            Ok(u64::MAX)
        }
    }

    /// Move the approximation to a document at or past `target`, and return
    /// it, or `u64::MAX` once there is none left (see
    /// [`is_two_phase`](Self::is_two_phase)). A matcher already at or past
    /// `target` does not move. The default is [`skip_to`](Self::skip_to).
    fn approximate_advance(&mut self, target: u64) -> Result<u64> {
        if self.skip_to(target)? {
            Ok(self.doc_id())
        } else {
            Ok(u64::MAX)
        }
    }

    /// Whether the approximation's current document is a candidate, a cheap
    /// check that does not move [`doc_id`](Self::doc_id) (see
    /// [`is_two_phase`](Self::is_two_phase)). The default is `true`.
    fn approximation_on_doc(&mut self) -> Result<bool> {
        Ok(true)
    }

    /// Whether the approximation's current document is a match, the costly
    /// check, which does not move [`doc_id`](Self::doc_id) (see
    /// [`is_two_phase`](Self::is_two_phase)). The default is `true`.
    fn matches(&mut self) -> Result<bool> {
        Ok(true)
    }

    /// The expected cost of [`matches`](Self::matches), in the units of
    /// Lucene's `TwoPhaseIterator.matchCost`. The default is `0.0`.
    fn match_cost(&self) -> f32 {
        0.0
    }

    /// Copy the documents from the current one on into `docs`, each with what
    /// its score is made from ([`score_input`](Self::score_input)) into
    /// `tfs`, and move past them, until the shorter of the two is full or the
    /// matcher has no document left (Issue #588).
    ///
    /// Returns how many it copied, and whether a document is left where it
    /// stopped. It is `false` where a caller reading one document at a time
    /// stops: at an exhausted matcher, at a doc id of `u64::MAX`, or after a
    /// [`next`](Self::next) that returned `false`.
    ///
    /// It is [`fill_until`](Self::fill_until) without a limit.
    fn fill_block(&mut self, docs: &mut [u64], tfs: &mut [f32]) -> Result<(usize, bool)> {
        self.fill_until(u64::MAX, docs, tfs)
    }

    /// [`fill_block`](Self::fill_block) that stops before the first document
    /// at or past `upto`, which stays the current one (Issue #2024): a
    /// block-max MaxScore search reads a clause up to the end of a window
    /// this way. Returns what `fill_block` returns.
    ///
    /// The default reads one document at a time through
    /// [`doc_id`](Self::doc_id), [`score_input`](Self::score_input) and
    /// [`next`](Self::next). As a provided method it is compiled for each
    /// matcher type, so a caller holding a `Box<dyn Matcher>` makes one
    /// dynamic call for a whole batch instead of several for each document.
    /// [`PostingMatcher`] copies from its posting iterator's
    /// [`PostingIterator::fill_until`].
    fn fill_until(
        &mut self,
        upto: u64,
        docs: &mut [u64],
        tfs: &mut [f32],
    ) -> Result<(usize, bool)> {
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
            if n == capacity || doc >= upto {
                return Ok((n, true));
            }
            docs[n] = doc;
            tfs[n] = self.score_input()?;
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
    /// `BooleanScorer` / `ConjunctionScores` / `MaxScoreExecutor` inner
    /// loops can match-dispatch into the concrete matcher without the
    /// per-doc vtable lookup.
    fn as_any(&self) -> &dyn std::any::Any;

    /// The matcher in this one that sums its clauses' scores, for the
    /// Boolean query that made it to give it their scorers
    /// ([`Query::clause_scorer`](super::Query::clause_scorer), Issue #2121):
    /// itself, or the one it excludes documents from. `None`, the default,
    /// for a matcher that sums none.
    fn clause_sum(&mut self) -> Option<&mut dyn std::any::Any> {
        None
    }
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
    /// [`fill_until`](PostingIterator::fill_until) (Issues #588, #2024): the
    /// term frequency is the frequency to score with, as
    /// [`score_input`](Matcher::score_input) reads it.
    fn fill_until(
        &mut self,
        upto: u64,
        docs: &mut [u64],
        tfs: &mut [f32],
    ) -> Result<(usize, bool)> {
        if self.exhausted {
            return Ok((0, false));
        }
        let (n, more) = self.posting_iter.fill_until(upto, docs, tfs)?;
        if !more {
            self.exhausted = true;
        }
        Ok((n, more))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A sub-matcher in a heap, with the document it is on (Issue #592), as
/// Lucene's `DisiWrapper` carries its iterator's: the matcher itself, or, for
/// a [`DisjunctionMatcher`], its index among the disjunction's matchers
/// (Issue #2121).
#[derive(Debug)]
struct MatcherEntry<M = Box<dyn Matcher>> {
    /// The document `matcher` is on, read again each time it moves.
    doc: u64,
    matcher: M,
}

impl MatcherEntry {
    /// An entry for `matcher`, with the document it is on now.
    fn new(matcher: Box<dyn Matcher>) -> Self {
        let doc = matcher.doc_id();
        MatcherEntry { doc, matcher }
    }
}

impl<M> PartialEq for MatcherEntry<M> {
    fn eq(&self, other: &Self) -> bool {
        self.doc == other.doc
    }
}

impl<M> Eq for MatcherEntry<M> {}

impl<M> PartialOrd for MatcherEntry<M> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<M> Ord for MatcherEntry<M> {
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
/// `DisjunctionDISIApproximation` does with `updateTop`. The sub-matchers
/// themselves stay where they were given, so that a matcher that sums their
/// scores knows which clause each is (Issue #2121).
///
/// With a two-phase sub-matcher it is two-phase itself (Issue #579), as
/// Lucene's `DisjunctionScorer`: its approximation is the union of its
/// sub-matchers' approximations, and a document matches when a sub-matcher
/// on it does. Its `next` and `skip_to` still move the sub-matchers by their
/// confirmed moves: a phrase's approximation stops on lower bounds, so a
/// union of approximations would visit documents that no sub-matcher
/// matches. Made by [`new`](Self::new), on its sub-matchers' matches, and
/// moved by confirmed moves only, as a top-level disjunction is, it runs as
/// before; made by [`approximate`](Self::approximate), from sub-matchers
/// not moved to a match, or once moved by its approximation, it asks the
/// sub-matchers on a document whether they match before it lands there.
#[derive(Debug)]
pub struct DisjunctionMatcher {
    /// Min-heap of the sub-matchers not exhausted, ordered by current doc_id.
    heap: BinaryHeap<MatcherEntry<usize>>,
    /// The sub-matchers, in the order given.
    matchers: Vec<Box<dyn Matcher>>,
    /// Current document ID.
    current_doc: u64,
    /// Whether this matcher is exhausted.
    exhausted: bool,
    /// Total cost estimate.
    cost: u64,
    /// Whether a sub-matcher is two-phase, which makes this one two-phase.
    two_phase: bool,
    /// Whether every sub-matcher is on a confirmed match: so until an
    /// approximate move, unless made from sub-matchers not on a match.
    settled: bool,
    /// Whether `current_doc` is a confirmed match. Always so while
    /// `settled`.
    confirmed: bool,
}

impl DisjunctionMatcher {
    /// Create a disjunction of matchers not moved to a match, as
    /// [`Query::two_phase_matcher`](crate::lexical::query::Query::two_phase_matcher)
    /// gives (Issue #579), for a consumer that moves it in two phases: on
    /// the first document of a sub-matcher's approximation, not confirmed.
    pub fn approximate(matchers: Vec<Box<dyn Matcher>>) -> Self {
        let mut disjunction = Self::new(matchers);
        disjunction.settled = !disjunction.two_phase;
        disjunction.confirmed = disjunction.settled;
        disjunction
    }

    /// Create a new disjunction matcher from multiple matchers, each on its
    /// first match.
    pub fn new(matchers: Vec<Box<dyn Matcher>>) -> Self {
        let mut heap = BinaryHeap::with_capacity(matchers.len());
        let mut cost = 0;
        let mut two_phase = false;

        // Initialize heap with all non-empty matchers
        for (index, matcher) in matchers.iter().enumerate() {
            if !matcher.is_exhausted() {
                cost += matcher.cost();
                two_phase |= matcher.is_two_phase();
                heap.push(MatcherEntry {
                    doc: matcher.doc_id(),
                    matcher: index,
                });
            }
        }

        let current_doc = heap.peek().map_or(u64::MAX, |entry| entry.doc);
        let exhausted = heap.is_empty();

        DisjunctionMatcher {
            heap,
            matchers,
            current_doc,
            exhausted,
            cost,
            two_phase,
            settled: true,
            confirmed: true,
        }
    }

    /// The sub-matchers not exhausted, each where the disjunction's moves
    /// left it (Issue #2045): on the current document or past it, or, after
    /// a skip that did not need to move it, before it.
    pub(crate) fn into_matchers(self) -> Vec<Box<dyn Matcher>> {
        let mut matchers: Vec<_> = self.matchers.into_iter().map(Some).collect();
        self.heap
            .into_iter()
            .filter_map(|entry| matchers[entry.matcher].take())
            .collect()
    }

    /// The sub-matchers, in the order given, the exhausted ones too (Issue
    /// #2121).
    pub(crate) fn matchers_mut(&mut self) -> &mut [Box<dyn Matcher>] {
        &mut self.matchers
    }

    /// Call `visit` with the index and the matcher of each sub-matcher that
    /// matches the current document, a confirmed match (Issue #2121): of
    /// those on it, the two-phase ones are asked unless every move so far
    /// confirmed them.
    ///
    /// # Errors
    ///
    /// Returns the error of a sub-matcher's `matches`, or of `visit`.
    pub(crate) fn for_each_match(
        &mut self,
        mut visit: impl FnMut(usize, &mut dyn Matcher) -> Result<()>,
    ) -> Result<()> {
        for entry in &self.heap {
            if entry.doc == self.current_doc {
                let matcher = self.matchers[entry.matcher].as_mut();
                if self.settled || matcher.matches()? {
                    visit(entry.matcher, matcher)?;
                }
            }
        }
        Ok(())
    }

    /// Create an empty disjunction matcher.
    pub fn empty() -> Self {
        DisjunctionMatcher {
            heap: BinaryHeap::new(),
            matchers: Vec::new(),
            current_doc: u64::MAX,
            exhausted: true,
            cost: 0,
            two_phase: false,
            settled: true,
            confirmed: true,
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
            let matcher = self.matchers[top.matcher].as_mut();
            if step(matcher)? && !matcher.is_exhausted() {
                top.doc = matcher.doc_id();
                // A sub-matcher moves forward, past the condition: one that
                // did not would be moved again forever.
                debug_assert!(!must_move(top.doc), "a sub-matcher did not move");
                // Dropping `top` at the end of the iteration sifts it down.
            } else {
                PeekMut::pop(top);
            }
        }
        self.settle();
        Ok(())
    }

    /// [`move_top`](Self::move_top) with the sub-matchers' approximate moves,
    /// whose documents they return (Issue #579).
    fn move_top_approximate(
        &mut self,
        must_move: impl Fn(u64) -> bool,
        mut step: impl FnMut(&mut dyn Matcher) -> Result<u64>,
    ) -> Result<()> {
        // Not settled from the first step on: an error in a later step
        // leaves the sub-matchers moved before it on their approximations.
        self.settled = false;
        self.confirmed = false;
        while let Some(mut top) = self.heap.peek_mut() {
            if !must_move(top.doc) {
                break;
            }
            let doc = step(self.matchers[top.matcher].as_mut())?;
            if doc == u64::MAX {
                PeekMut::pop(top);
            } else {
                top.doc = doc;
                debug_assert!(!must_move(top.doc), "a sub-matcher did not move");
            }
        }
        self.settle();
        Ok(())
    }

    /// Take the current document from the heap's top.
    fn settle(&mut self) {
        if let Some(entry) = self.heap.peek() {
            self.current_doc = entry.doc;
            self.exhausted = false;
        } else {
            self.current_doc = u64::MAX;
            self.exhausted = true;
        }
    }

    /// Whether a sub-matcher on the current document passes `check`
    /// (`approximation_on_doc` or `matches`): one that is not two-phase
    /// passes either at once, the heap's top looked at first; otherwise the
    /// two-phase ones are asked, the top first, as Lucene's disjunction
    /// counts its verified matches before it checks any. Asking moves no
    /// document, so the heap's order holds.
    fn any_on_current(
        &mut self,
        mut check: impl FnMut(&mut dyn Matcher) -> Result<bool>,
    ) -> Result<bool> {
        let current = self.current_doc;
        match self.heap.peek() {
            None => return Ok(false),
            Some(top) if !self.matchers[top.matcher].is_two_phase() => return Ok(true),
            Some(_) => {}
        }
        if self
            .heap
            .iter()
            .any(|entry| entry.doc == current && !self.matchers[entry.matcher].is_two_phase())
        {
            return Ok(true);
        }
        // The heap iterates from its top on.
        for entry in &self.heap {
            if entry.doc == current && check(self.matchers[entry.matcher].as_mut())? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// After the sub-matchers' confirmed moves in a disjunction that is not
    /// settled, the first document that matches, from the current one: a
    /// document where no sub-matcher matches, only two-phase ones that are
    /// not confirmed being there, is left by their confirmed moves. Out of
    /// line, so that a settled disjunction's moves stay as they were.
    #[inline(never)]
    fn confirm_unsettled(&mut self) -> Result<bool> {
        self.confirmed = false;
        loop {
            if self.exhausted {
                return Ok(false);
            }
            if self.matches()? {
                return Ok(true);
            }
            let current_doc = self.current_doc;
            self.move_top(|doc| doc == current_doc, |matcher| matcher.next())?;
        }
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
        if self.settled {
            return Ok(!self.exhausted);
        }
        self.confirm_unsettled()
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        if self.exhausted {
            return Ok(false);
        }
        if target <= self.current_doc {
            if self.settled || self.confirmed {
                return Ok(true);
            }
            return self.confirm_unsettled();
        }

        // Move the sub-matchers before the target. Those on or past it stay,
        // as a `skip_to` moves forward to the first document at or after the
        // target and so would not move them. `AllMatcher`, whose `skip_to`
        // moves back, matches every document, so it is always on the current
        // document, before the target, and moves here too.
        self.move_top(|doc| doc < target, |matcher| matcher.skip_to(target))?;
        if self.settled {
            return Ok(!self.exhausted);
        }
        self.confirm_unsettled()
    }

    fn is_two_phase(&self) -> bool {
        self.two_phase
    }

    fn approximate_next(&mut self) -> Result<u64> {
        if self.exhausted {
            return Ok(u64::MAX);
        }
        if !self.two_phase {
            self.next()?;
            return Ok(self.current_doc);
        }
        let current_doc = self.current_doc;
        self.move_top_approximate(
            |doc| doc == current_doc,
            |matcher| matcher.approximate_next(),
        )?;
        Ok(self.current_doc)
    }

    fn approximate_advance(&mut self, target: u64) -> Result<u64> {
        if self.exhausted {
            return Ok(u64::MAX);
        }
        if target <= self.current_doc {
            return Ok(self.current_doc);
        }
        if !self.two_phase {
            self.skip_to(target)?;
            return Ok(self.current_doc);
        }
        self.move_top_approximate(
            |doc| doc < target,
            |matcher| matcher.approximate_advance(target),
        )?;
        Ok(self.current_doc)
    }

    fn approximation_on_doc(&mut self) -> Result<bool> {
        if self.exhausted {
            return Ok(false);
        }
        if self.confirmed {
            return Ok(true);
        }
        self.any_on_current(|matcher| matcher.approximation_on_doc())
    }

    fn matches(&mut self) -> Result<bool> {
        if self.exhausted {
            return Ok(false);
        }
        if self.confirmed {
            return Ok(true);
        }
        let found = self.any_on_current(|matcher| matcher.matches())?;
        self.confirmed = found;
        Ok(found)
    }

    fn match_cost(&self) -> f32 {
        self.heap
            .iter()
            .map(|entry| self.matchers[entry.matcher].match_cost())
            .sum()
    }

    fn cost(&self) -> u64 {
        self.cost
    }

    /// The sum of the term frequencies of the sub-matchers on the current
    /// document, as each reports its own: a phrase not confirmed there
    /// reports none, and a compound sub-matcher its own `term_freq`. A
    /// two-phase disjunction confirmed by its first matching sub-matcher has
    /// not asked the others.
    fn term_freq(&self) -> u64 {
        let mut total_freq = 0;
        for entry in self.heap.iter() {
            if entry.doc == self.current_doc {
                total_freq += self.matchers[entry.matcher].term_freq();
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

/// A matcher of the documents that match at least `minimum` of its
/// sub-matchers (Issue #2035): a Boolean query's `Should` clauses under a
/// `minimum_should_match` of 2 or more, fewer than the clauses, as Lucene's
/// `WANDScorer` counts them.
///
/// Its approximation is the documents where `minimum` sub-matchers'
/// approximations are. To find the next one, it takes the `minimum`
/// sub-matchers on the smallest documents: if they are all on one, that is
/// the candidate; otherwise no document before the largest of theirs has
/// `minimum` sub-matchers on it, as the others are on or past that one, so
/// the sub-matchers before it move there, and it looks again. A candidate
/// matches when `minimum` of the sub-matchers on it match, the ones that are
/// not two-phase counted first and the two-phase ones asked cheapest
/// [`Matcher::match_cost`] first.
///
/// Made by [`approximate`](Self::approximate), it is on its first candidate,
/// not confirmed; made by [`new`](Self::new), on its first match. Its `next`
/// and `skip_to` land on confirmed matches.
#[derive(Debug)]
pub struct MinShouldMatchMatcher {
    /// The sub-matchers past the current document, ordered by document.
    heap: BinaryHeap<MatcherEntry>,
    /// The sub-matchers on the current document: at least `minimum` of
    /// them while the matcher is not exhausted.
    lead: Vec<MatcherEntry>,
    /// How many sub-matchers a document must match: 2 or more.
    minimum: usize,
    /// Current document ID.
    current_doc: u64,
    /// Whether this matcher is exhausted.
    exhausted: bool,
    /// Whether `current_doc` is a confirmed match.
    confirmed: bool,
    /// Cost estimate: the sum of the costs of the sub-matchers but the
    /// `minimum - 1` most costly ones, as Lucene estimates a
    /// `minimumNumberShouldMatch`: a match is a document of one of them.
    cost: u64,
    /// Whether a sub-matcher is two-phase, which makes this one two-phase.
    two_phase: bool,
}

impl MinShouldMatchMatcher {
    /// Create a matcher of `minimum` (2 or more) of `matchers`, which are
    /// not moved to a match, as
    /// [`Query::two_phase_matcher`](crate::lexical::query::Query::two_phase_matcher)
    /// gives them, for a consumer that moves it in two phases: on its first
    /// candidate, not confirmed. With fewer `matchers` that are not
    /// exhausted than `minimum`, it is exhausted.
    pub fn approximate(matchers: Vec<Box<dyn Matcher>>, minimum: usize) -> Result<Self> {
        let minimum = minimum.max(2);
        let mut heap = BinaryHeap::with_capacity(matchers.len());
        let mut costs = Vec::with_capacity(matchers.len());
        let mut two_phase = false;
        for matcher in matchers {
            if matcher.is_exhausted() || matcher.doc_id() == u64::MAX {
                continue;
            }
            costs.push(matcher.cost());
            two_phase |= matcher.is_two_phase();
            heap.push(MatcherEntry::new(matcher));
        }
        costs.sort_unstable();
        let cost = costs
            .iter()
            .take((costs.len() + 1).saturating_sub(minimum))
            .fold(0u64, |sum, &cost| sum.saturating_add(cost));
        let lead = Vec::with_capacity(heap.len());
        let mut matcher = MinShouldMatchMatcher {
            heap,
            lead,
            minimum,
            current_doc: u64::MAX,
            exhausted: false,
            confirmed: false,
            cost,
            two_phase,
        };
        matcher.find_candidate()?;
        Ok(matcher)
    }

    /// Create a matcher of `minimum` (2 or more) of `matchers`, which are
    /// not moved to a match, on its first match.
    pub fn new(matchers: Vec<Box<dyn Matcher>>, minimum: usize) -> Result<Self> {
        let mut matcher = Self::approximate(matchers, minimum)?;
        matcher.confirm_from_current()?;
        Ok(matcher)
    }

    /// From an empty `lead`, move to the first candidate at or past the
    /// sub-matchers' documents, and take the sub-matchers on it into
    /// `lead`; or exhaust the matcher when fewer than `minimum` are left.
    fn find_candidate(&mut self) -> Result<()> {
        debug_assert!(self.lead.is_empty());
        self.confirmed = false;
        let minimum = self.minimum;
        loop {
            if self.heap.len() < minimum {
                self.heap.clear();
                self.current_doc = u64::MAX;
                self.exhausted = true;
                return Ok(());
            }
            for _ in 0..minimum {
                if let Some(entry) = self.heap.pop() {
                    self.lead.push(entry);
                }
            }
            let first = self.lead[0].doc;
            let last = self.lead[minimum - 1].doc;
            if first == last {
                while let Some(top) = self.heap.peek_mut()
                    && top.doc == first
                {
                    self.lead.push(PeekMut::pop(top));
                }
                self.current_doc = first;
                return Ok(());
            }
            // No document before `last` has `minimum` sub-matchers on it:
            // the sub-matchers left in the heap are on or past `last`.
            for mut entry in self.lead.drain(..) {
                if entry.doc < last {
                    let doc = entry.matcher.approximate_advance(last)?;
                    if doc == u64::MAX {
                        continue;
                    }
                    debug_assert!(doc >= last, "a sub-matcher did not move");
                    entry.doc = doc;
                }
                self.heap.push(entry);
            }
        }
    }

    /// Move the sub-matchers on the current document with `step`, which
    /// returns the document a sub-matcher moved to, back into the heap,
    /// leaving those that ran out.
    fn release_lead(
        &mut self,
        mut step: impl FnMut(&mut dyn Matcher) -> Result<u64>,
    ) -> Result<()> {
        for mut entry in self.lead.drain(..) {
            let doc = step(entry.matcher.as_mut())?;
            if doc != u64::MAX {
                entry.doc = doc;
                self.heap.push(entry);
            }
        }
        Ok(())
    }

    /// Whether `minimum` of the sub-matchers on the current document pass
    /// `check` (`approximation_on_doc` or `matches`): those that are not
    /// two-phase pass at once, and the two-phase ones are asked cheapest
    /// first, until enough passed or too few are left to. Asking moves no
    /// document.
    fn count_on_current(
        &mut self,
        mut check: impl FnMut(&mut dyn Matcher) -> Result<bool>,
    ) -> Result<bool> {
        let minimum = self.minimum;
        let mut passed = self
            .lead
            .iter()
            .filter(|entry| !entry.matcher.is_two_phase())
            .count();
        if passed >= minimum {
            return Ok(true);
        }
        let mut left = self.lead.len() - passed;
        if passed + left < minimum {
            return Ok(false);
        }
        self.lead.sort_unstable_by(|a, b| {
            let key = |entry: &MatcherEntry| {
                if entry.matcher.is_two_phase() {
                    entry.matcher.match_cost()
                } else {
                    f32::NEG_INFINITY
                }
            };
            key(a).total_cmp(&key(b))
        });
        for entry in self
            .lead
            .iter_mut()
            .filter(|entry| entry.matcher.is_two_phase())
        {
            left -= 1;
            if check(entry.matcher.as_mut())? {
                passed += 1;
                if passed >= minimum {
                    return Ok(true);
                }
            } else if passed + left < minimum {
                return Ok(false);
            }
        }
        Ok(false)
    }

    /// The first match from the current document on.
    fn confirm_from_current(&mut self) -> Result<bool> {
        loop {
            if self.exhausted {
                return Ok(false);
            }
            if self.matches()? {
                return Ok(true);
            }
            self.approximate_next()?;
        }
    }
}

impl Matcher for MinShouldMatchMatcher {
    fn doc_id(&self) -> u64 {
        self.current_doc
    }

    fn next(&mut self) -> Result<bool> {
        if self.exhausted {
            return Ok(false);
        }
        self.approximate_next()?;
        self.confirm_from_current()
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        if self.exhausted {
            return Ok(false);
        }
        if target > self.current_doc {
            self.approximate_advance(target)?;
        }
        self.confirm_from_current()
    }

    fn is_two_phase(&self) -> bool {
        self.two_phase
    }

    fn approximate_next(&mut self) -> Result<u64> {
        if self.exhausted {
            return Ok(u64::MAX);
        }
        self.release_lead(|matcher| matcher.approximate_next())?;
        self.find_candidate()?;
        Ok(self.current_doc)
    }

    fn approximate_advance(&mut self, target: u64) -> Result<u64> {
        if self.exhausted {
            return Ok(u64::MAX);
        }
        if target <= self.current_doc {
            return Ok(self.current_doc);
        }
        self.release_lead(|matcher| matcher.approximate_advance(target))?;
        while let Some(mut top) = self.heap.peek_mut()
            && top.doc < target
        {
            let doc = top.matcher.approximate_advance(target)?;
            if doc == u64::MAX {
                PeekMut::pop(top);
            } else {
                debug_assert!(doc >= target, "a sub-matcher did not move");
                top.doc = doc;
                // Dropping `top` sifts it down.
            }
        }
        self.find_candidate()?;
        Ok(self.current_doc)
    }

    fn approximation_on_doc(&mut self) -> Result<bool> {
        if self.exhausted {
            return Ok(false);
        }
        if self.confirmed {
            return Ok(true);
        }
        self.count_on_current(|matcher| matcher.approximation_on_doc())
    }

    fn matches(&mut self) -> Result<bool> {
        if self.exhausted {
            return Ok(false);
        }
        if self.confirmed {
            return Ok(true);
        }
        let found = self.count_on_current(|matcher| matcher.matches())?;
        self.confirmed = found;
        Ok(found)
    }

    fn match_cost(&self) -> f32 {
        self.lead
            .iter()
            .chain(self.heap.iter())
            .map(|entry| entry.matcher.match_cost())
            .sum()
    }

    fn cost(&self) -> u64 {
        self.cost
    }

    /// The sum of the term frequencies of the sub-matchers on the current
    /// document, as each reports its own: a phrase not confirmed there
    /// reports none.
    fn term_freq(&self) -> u64 {
        self.lead
            .iter()
            .map(|entry| entry.matcher.term_freq())
            .sum()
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
/// It leads with its cheapest matcher that is not two-phase, or with its
/// cheapest one when every one is (Issue #579): a phrase's approximation
/// stops on lower bounds, which would make a poor lead, as Tantivy keeps a
/// phrase from leading. Only the lead moves on its own; the others are asked
/// for the lead's document by their approximations
/// ([`Matcher::approximate_advance`]), and one past it moves the lead there.
/// Where every approximation is on the same document, it asks its two-phase
/// matchers [`Matcher::approximation_on_doc`], then [`Matcher::matches`],
/// cheapest [`Matcher::match_cost`] first, as Lucene's `ConjunctionDISI`
/// does: a phrase reads positions only where every clause's terms are.
///
/// It keeps the document each move returned (Issue #1886) and compares the
/// kept documents, so it reads no matcher's `doc_id()` after a move.
///
/// With a two-phase matcher it is two-phase itself, for a conjunction nested
/// in another: its approximation is its matchers' aligned approximations,
/// and `matches` confirms them.
#[derive(Debug)]
pub struct ConjunctionMatcher {
    /// The matchers that must all match, the lead first.
    matchers: Vec<Box<dyn Matcher>>,
    /// Each matcher's document, as the conjunction was built or the last
    /// move of the matcher returned it (Issue #1886).
    ///
    /// While the conjunction is not exhausted, it equals the matcher's
    /// `doc_id()`, except after a move that returned an error: the matcher
    /// may then have gone further than its kept document. That document is
    /// one the matcher held, or a lower bound of its next candidate, and it
    /// was behind the lead's document of the failed pass. A later pass finds
    /// it behind the lead again, moves it with
    /// [`approximate_advance`](Matcher::approximate_advance), which does not
    /// move a matcher already past its target, and keeps the document that
    /// returns. `next()` and `skip_to()` move the lead before any pass.
    docs: Vec<u64>,
    /// Whether every matcher is on `current_doc`: not from a move of the
    /// lead until the alignment that follows ends. After an error the
    /// matchers may be on later documents than `current_doc`, so
    /// `approximation_on_doc` and `matches` answer `false` and `skip_to`
    /// aligns them again from the lead's document.
    aligned: bool,
    /// Current document ID.
    current_doc: u64,
    /// Whether this matcher is exhausted.
    exhausted: bool,
    /// Total cost estimate.
    cost: u64,
    /// The indexes of the two-phase matchers, cheapest `match_cost` first.
    two_phase: Vec<usize>,
    /// Which of the matchers given each of `matchers` is (Issue #2121).
    given: Vec<usize>,
    /// Whether `current_doc` is a confirmed match: every two-phase matcher
    /// matches it. Always so with no two-phase matcher.
    confirmed: bool,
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
        let mut matcher = Self::unaligned(matchers);
        if !matcher.exhausted {
            let lead = matcher.docs[0];
            if !matcher.advance_confirmed(lead)? {
                matcher.exhaust();
            }
        }
        Ok(matcher)
    }

    /// Create a conjunction for a consumer that moves it in two phases (see
    /// [`Matcher::is_two_phase`]): on the first document every matcher's
    /// approximation is on, not confirmed (Issue #579). One whose matchers
    /// are none two-phase is on its first match, as [`new`](Self::new)
    /// would be.
    ///
    /// # Errors
    ///
    /// Returns the error of a child's move to that first document.
    pub fn approximate(matchers: Vec<Box<dyn Matcher>>) -> Result<Self> {
        let mut matcher = Self::unaligned(matchers);
        if !matcher.exhausted {
            let lead = matcher.docs[0];
            if !matcher.align(lead)? {
                matcher.exhaust();
            }
        }
        Ok(matcher)
    }

    /// The conjunction of `matchers`, sorted, before any alignment.
    fn unaligned(matchers: Vec<Box<dyn Matcher>>) -> Self {
        if matchers.is_empty() {
            return ConjunctionMatcher {
                matchers: vec![],
                docs: vec![],
                current_doc: u64::MAX,
                exhausted: true,
                cost: 0,
                two_phase: vec![],
                given: vec![],
                confirmed: true,
                aligned: true,
            };
        }

        let cost = matchers.iter().map(|m| m.cost()).sum();
        // A stable sort: matchers alike keep the clauses' order.
        let mut sorted: Vec<(usize, Box<dyn Matcher>)> = matchers.into_iter().enumerate().collect();
        sorted.sort_by_key(|(_, m)| (m.is_two_phase(), m.cost()));
        let (given, matchers): (Vec<usize>, Vec<Box<dyn Matcher>>) = sorted.into_iter().unzip();
        let mut two_phase: Vec<usize> = (0..matchers.len())
            .filter(|&i| matchers[i].is_two_phase())
            .collect();
        two_phase.sort_by(|&a, &b| {
            matchers[a]
                .match_cost()
                .total_cmp(&matchers[b].match_cost())
        });
        let docs = matchers.iter().map(|m| m.doc_id()).collect();
        ConjunctionMatcher {
            matchers,
            docs,
            current_doc: 0,
            exhausted: false,
            cost,
            two_phase,
            given,
            confirmed: false,
            aligned: false,
        }
    }

    /// Where each of the matchers given is among the conjunction's, for
    /// [`matcher_at`](Self::matcher_at) (Issue #2121).
    pub(crate) fn places(&self) -> Vec<usize> {
        let mut places = vec![0; self.given.len()];
        for (place, &given) in self.given.iter().enumerate() {
            places[given] = place;
        }
        places
    }

    /// The cost of its cheapest clause, which bounds the documents it gives
    /// (Issue #2121): its own [`cost`](Matcher::cost) is the clauses' sum.
    pub(crate) fn lead_cost(&self) -> u64 {
        let costs = self.matchers.iter().map(|matcher| matcher.cost());
        costs.min().unwrap_or(0)
    }

    /// The matcher at `place`: on the conjunction's current document, and
    /// confirmed there, once the conjunction is (Issue #2121).
    #[inline]
    pub(crate) fn matcher_at(&mut self, place: usize) -> &mut dyn Matcher {
        self.matchers[place].as_mut()
    }

    /// Move the lead to its next approximate document, and return it; the
    /// conjunction is not aligned until the next alignment ends.
    fn lead_next(&mut self) -> Result<u64> {
        self.aligned = false;
        self.confirmed = false;
        self.matchers[0].approximate_next()
    }

    /// Move the lead to an approximate document at or past `target`, and
    /// return it; the conjunction is not aligned until the next alignment
    /// ends.
    fn lead_advance(&mut self, target: u64) -> Result<u64> {
        self.aligned = false;
        self.confirmed = false;
        self.matchers[0].approximate_advance(target)
    }

    /// Mark the conjunction exhausted.
    fn exhaust(&mut self) {
        self.exhausted = true;
        self.current_doc = u64::MAX;
    }

    /// From `doc`, the document the lead's last move returned, the first
    /// document every matcher's approximation is on: a matcher behind it
    /// moves to it by its approximation, and one past it moves the lead
    /// there. The document is confirmed only with no two-phase matcher.
    ///
    /// Returns `false` once a matcher has no document left.
    fn align(&mut self, mut doc: u64) -> Result<bool> {
        self.aligned = false;
        self.confirmed = false;
        let (lead, others) = self
            .matchers
            .split_first_mut()
            .expect("an empty conjunction is exhausted");
        let (lead_doc, other_docs) = self
            .docs
            .split_first_mut()
            .expect("an empty conjunction is exhausted");
        'pass: loop {
            *lead_doc = doc;
            if doc == u64::MAX {
                self.exhausted = true;
                self.current_doc = u64::MAX;
                return Ok(false);
            }
            for (other, other_doc) in others.iter_mut().zip(other_docs.iter_mut()) {
                if *other_doc < doc {
                    *other_doc = other.approximate_advance(doc)?;
                }
                if *other_doc > doc {
                    if *other_doc == u64::MAX {
                        self.exhausted = true;
                        self.current_doc = u64::MAX;
                        return Ok(false);
                    }
                    doc = lead.approximate_advance(*other_doc)?;
                    continue 'pass;
                }
            }
            self.current_doc = doc;
            self.confirmed = self.two_phase.is_empty();
            self.aligned = true;
            return Ok(true);
        }
    }

    /// Whether the current document is a match: every two-phase matcher's
    /// approximation is on it, then every one matches it, cheapest first.
    fn confirm(&mut self) -> Result<bool> {
        if self.confirmed {
            return Ok(true);
        }
        if !self.aligned {
            return Ok(false);
        }
        for &i in &self.two_phase {
            if !self.matchers[i].approximation_on_doc()? {
                return Ok(false);
            }
        }
        for &i in &self.two_phase {
            if !self.matchers[i].matches()? {
                return Ok(false);
            }
        }
        self.confirmed = true;
        Ok(true)
    }

    /// From `doc`, the document the lead's last move returned, the first
    /// document every matcher matches.
    fn advance_confirmed(&mut self, mut doc: u64) -> Result<bool> {
        loop {
            if !self.align(doc)? {
                return Ok(false);
            }
            if self.confirm()? {
                return Ok(true);
            }
            doc = self.lead_next()?;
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
        if self.exhausted {
            return Ok(false);
        }
        let doc = self.lead_next()?;
        self.advance_confirmed(doc)
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        if self.exhausted {
            return Ok(false);
        }
        if target <= self.current_doc && self.aligned {
            // The current document, aligned, is at or past the target: it
            // is the one if it matches.
            if self.confirm()? {
                return Ok(true);
            }
            let doc = self.lead_next()?;
            return self.advance_confirmed(doc);
        }
        // Past the current document, or after an error left the matchers
        // apart: from the lead's document, which does not move when it is
        // already at or past the target.
        let doc = self.lead_advance(target)?;
        self.advance_confirmed(doc)
    }

    fn is_two_phase(&self) -> bool {
        !self.two_phase.is_empty()
    }

    fn approximate_next(&mut self) -> Result<u64> {
        if self.exhausted {
            return Ok(u64::MAX);
        }
        let doc = self.lead_next()?;
        self.align(doc)?;
        Ok(self.doc_id())
    }

    fn approximate_advance(&mut self, target: u64) -> Result<u64> {
        if self.exhausted {
            return Ok(u64::MAX);
        }
        if target <= self.current_doc && self.aligned {
            return Ok(self.current_doc);
        }
        let doc = self.lead_advance(target)?;
        self.align(doc)?;
        Ok(self.doc_id())
    }

    fn approximation_on_doc(&mut self) -> Result<bool> {
        if self.exhausted {
            return Ok(false);
        }
        if self.confirmed {
            return Ok(true);
        }
        if !self.aligned {
            return Ok(false);
        }
        for &i in &self.two_phase {
            if !self.matchers[i].approximation_on_doc()? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn matches(&mut self) -> Result<bool> {
        if self.exhausted {
            return Ok(false);
        }
        self.confirm()
    }

    fn match_cost(&self) -> f32 {
        self.two_phase
            .iter()
            .map(|&i| self.matchers[i].match_cost())
            .sum()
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

/// How many documents `matcher` gives at most, as far as its clauses tell: a
/// conjunction's [`cost`](Matcher::cost) is its clauses' sum, but it gives no
/// more documents than any of them does, and an exclusion no more than its
/// positive matcher (Issue #2142).
pub(crate) fn most_docs(matcher: &dyn Matcher) -> u64 {
    let any = matcher.as_any();
    if let Some(conjunction) = any.downcast_ref::<ConjunctionMatcher>() {
        let clauses = conjunction.matchers.iter();
        clauses
            .map(|clause| most_docs(clause.as_ref()))
            .min()
            .unwrap_or(0)
    } else if let Some(exclusion) = any.downcast_ref::<ConjunctionNotMatcher>() {
        most_docs(exclusion.positive.as_ref())
    } else {
        matcher.cost()
    }
}

/// Whether one of `matchers` matches `doc_id`: each one behind it moves to
/// it by its approximation, and one on it is asked whether it matches
/// (Issue #579). The documents asked about with the same `matchers` ascend.
///
/// # Errors
///
/// Returns the error of a matcher's move or of its confirmation.
#[inline]
pub(crate) fn any_matches(matchers: &mut [Box<dyn Matcher>], doc_id: u64) -> Result<bool> {
    for matcher in matchers {
        let mut at = matcher.doc_id();
        if at < doc_id {
            at = matcher.approximate_advance(doc_id)?;
        }
        if at == doc_id && matcher.matches()? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// A matcher that excludes documents matched by negative matchers.
///
/// It moves a negative matcher by its approximation and confirms it on the
/// positive matcher's document only (Issue #579). With a two-phase positive
/// or negative matcher it is two-phase itself, as Lucene's `ReqExclScorer`:
/// its approximation is the positive matcher's, and `matches` confirms the
/// positive matcher and checks the negative ones. Its `next` and `skip_to`
/// move the positive matcher by its confirmed moves, as a disjunction's do.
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
    /// Whether the positive matcher or a negative one is two-phase.
    two_phase: bool,
    /// Whether a negative matcher is two-phase: the exclusion is then
    /// checked after the positive matcher's confirmation, not before.
    negatives_two_phase: bool,
    /// Whether `current_doc` is a confirmed match.
    confirmed: bool,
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
        let mut matcher = Self::unconfirmed(positive, negatives);
        if !matcher.exhausted && !matcher.advance_from_current()? {
            matcher.exhausted = true;
            matcher.current_doc = u64::MAX;
        }
        Ok(matcher)
    }

    /// Create an exclusion for a consumer that moves it in two phases (see
    /// [`Matcher::is_two_phase`]): on the positive matcher's document, not
    /// confirmed (Issue #579). One whose matchers are none two-phase is on
    /// its first match, as [`new`](Self::new) would be.
    ///
    /// # Errors
    ///
    /// Returns the error of a child's move to that first document.
    pub fn approximate(
        positive: Box<dyn Matcher>,
        negatives: Vec<Box<dyn Matcher>>,
    ) -> Result<Self> {
        if !(positive.is_two_phase() || negatives.iter().any(|n| n.is_two_phase())) {
            return Self::new(positive, negatives);
        }
        Ok(Self::unconfirmed(positive, negatives))
    }

    /// The exclusion on the positive matcher's document, not confirmed.
    fn unconfirmed(positive: Box<dyn Matcher>, negatives: Vec<Box<dyn Matcher>>) -> Self {
        let cost = positive.cost();
        let negatives_two_phase = negatives.iter().any(|n| n.is_two_phase());
        let two_phase = positive.is_two_phase() || negatives_two_phase;
        let current_doc = positive.doc_id();
        ConjunctionNotMatcher {
            exhausted: current_doc == u64::MAX || positive.is_exhausted(),
            positive,
            negatives,
            current_doc,
            cost,
            two_phase,
            negatives_two_phase,
            confirmed: false,
        }
    }

    /// Check if the current document in positive matcher is excluded by any
    /// negative matcher.
    fn is_excluded(&mut self, doc_id: u64) -> Result<bool> {
        any_matches(&mut self.negatives, doc_id)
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
                self.confirmed = true;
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

    /// From the positive matcher's current document, which a two-phase one
    /// may not have confirmed, the first valid document.
    fn advance_from_current(&mut self) -> Result<bool> {
        if self.positive.is_two_phase() {
            let doc = self.positive.doc_id();
            if doc == u64::MAX || !self.positive.skip_to(doc)? {
                self.exhausted = true;
                self.current_doc = u64::MAX;
                return Ok(false);
            }
        }
        self.advance_to_next_valid()
    }

    /// Take `doc`, the positive matcher's approximate document, as the
    /// current one, not confirmed.
    fn approximately_on(&mut self, doc: u64) -> u64 {
        self.current_doc = doc;
        self.confirmed = false;
        if doc == u64::MAX {
            self.exhausted = true;
        }
        doc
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
        if self.exhausted {
            return Ok(false);
        }
        if target <= self.current_doc {
            if self.confirmed {
                return Ok(true);
            }
            return self.advance_from_current();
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

    fn is_two_phase(&self) -> bool {
        self.two_phase
    }

    fn approximate_next(&mut self) -> Result<u64> {
        if self.exhausted {
            return Ok(u64::MAX);
        }
        if !self.two_phase {
            self.next()?;
            return Ok(self.doc_id());
        }
        let doc = self.positive.approximate_next()?;
        Ok(self.approximately_on(doc))
    }

    fn approximate_advance(&mut self, target: u64) -> Result<u64> {
        if self.exhausted {
            return Ok(u64::MAX);
        }
        if target <= self.current_doc {
            return Ok(self.current_doc);
        }
        if !self.two_phase {
            self.skip_to(target)?;
            return Ok(self.doc_id());
        }
        let doc = self.positive.approximate_advance(target)?;
        Ok(self.approximately_on(doc))
    }

    fn approximation_on_doc(&mut self) -> Result<bool> {
        if self.exhausted {
            return Ok(false);
        }
        if self.confirmed {
            return Ok(true);
        }
        self.positive.approximation_on_doc()
    }

    fn matches(&mut self) -> Result<bool> {
        if self.exhausted {
            return Ok(false);
        }
        if self.confirmed {
            return Ok(true);
        }
        let doc = self.current_doc;
        // The cheaper check first: the exclusion when no negative matcher
        // is two-phase, the positive matcher's otherwise.
        let found = if self.negatives_two_phase {
            self.positive.matches()? && !self.is_excluded(doc)?
        } else {
            let excluded = self.is_excluded(doc)?;
            !excluded && self.positive.matches()?
        };
        self.confirmed = found;
        Ok(found)
    }

    fn match_cost(&self) -> f32 {
        self.positive.match_cost()
            + self
                .negatives
                .iter()
                .map(|negative| negative.match_cost())
                .sum::<f32>()
    }

    fn cost(&self) -> u64 {
        self.cost
    }

    fn term_freq(&self) -> u64 {
        self.positive.term_freq()
    }

    /// The positive matcher's: the excluded ones are not scored.
    fn score_input(&mut self) -> Result<f32> {
        self.positive.score_input()
    }

    fn clause_sum(&mut self) -> Option<&mut dyn std::any::Any> {
        self.positive.clause_sum()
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

/// A matcher over the documents of a [`DocBitSet`] (Issue #2041): the
/// documents a multi-term query matches on a segment where they are dense.
///
/// Moving to the next document scans the words from the current bit on, so
/// it needs neither a sorted list of the documents nor a search in one.
///
/// `D` holds the set: the matcher owns it by default, and shares it in an
/// `Arc` only where its owner takes it back (Issue #2045), since each move
/// through the `Arc` reads one more pointer.
#[derive(Debug)]
pub struct BitSetMatcher<D = DocBitSet> {
    /// The documents.
    docs: D,
    /// The current doc id, `u64::MAX` once exhausted.
    doc: u64,
    /// The number of documents.
    cost: u64,
}

impl BitSetMatcher {
    /// A matcher on the first document of `docs`.
    pub fn new(docs: DocBitSet) -> Self {
        let cost = docs.len();
        Self::with_cost(docs, cost)
    }
}

impl<D: Borrow<DocBitSet>> BitSetMatcher<D> {
    /// A matcher on the first document of `docs`, which hold `cost`
    /// documents. An `Arc<DocBitSet>` shares the set with its owner (Issue
    /// #2045): a matcher that walks the set beside posting lists adds the
    /// lists' documents to it once the walk is dropped, without copying it.
    pub(crate) fn with_cost(docs: D, cost: u64) -> Self {
        let doc = docs.borrow().first_at_or_after(0).unwrap_or(u64::MAX);
        BitSetMatcher { docs, doc, cost }
    }
}

impl<D: Borrow<DocBitSet> + Send + Debug + 'static> Matcher for BitSetMatcher<D> {
    fn doc_id(&self) -> u64 {
        self.doc
    }

    fn next(&mut self) -> Result<bool> {
        if self.doc == u64::MAX {
            return Ok(false);
        }
        self.doc = self
            .docs
            .borrow()
            .first_at_or_after(self.doc + 1)
            .unwrap_or(u64::MAX);
        Ok(self.doc != u64::MAX)
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        if self.doc == u64::MAX {
            return Ok(false);
        }
        if target > self.doc {
            self.doc = self
                .docs
                .borrow()
                .first_at_or_after(target)
                .unwrap_or(u64::MAX);
        }
        Ok(self.doc != u64::MAX)
    }

    fn cost(&self) -> u64 {
        self.cost
    }

    fn is_exhausted(&self) -> bool {
        self.doc == u64::MAX
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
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
/// (#466). Used by `BooleanScorer`, by a conjunction's optional clauses
/// (Issue #2121) and by the block-max MaxScore executor
/// (Issue #2024) so that the per-doc `skip_to` / `next` / `term_freq`
/// calls in the inner loop dispatch by `match` (BM25-friendly inlining)
/// instead of through a vtable.
#[derive(Debug)]
pub enum LeafMatcher {
    /// `PostingMatcher` — production hot-path leaf matcher. Boxed
    /// so the enum stays narrow and `Vec<(LeafScorer, LeafMatcher)>`
    /// remains cache-friendly in the scorers' clause vectors.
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

    /// [`Matcher::approximate_advance`].
    #[inline(always)]
    pub fn approximate_advance(&mut self, target: u64) -> Result<u64> {
        match self {
            LeafMatcher::Posting(m) => m.approximate_advance(target),
            LeafMatcher::Empty(m) => m.approximate_advance(target),
            LeafMatcher::All(m) => m.approximate_advance(target),
            LeafMatcher::Other(m) => m.approximate_advance(target),
        }
    }

    /// [`Matcher::matches`].
    #[inline(always)]
    pub fn matches(&mut self) -> Result<bool> {
        match self {
            LeafMatcher::Posting(m) => m.matches(),
            LeafMatcher::Empty(m) => m.matches(),
            LeafMatcher::All(m) => m.matches(),
            LeafMatcher::Other(m) => m.matches(),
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

    /// What the current document's score is made from
    /// ([`Matcher::score_input`]).
    #[inline(always)]
    pub fn score_input(&mut self) -> Result<f32> {
        match self {
            LeafMatcher::Posting(m) => m.score_input(),
            LeafMatcher::Empty(m) => m.score_input(),
            LeafMatcher::All(m) => m.score_input(),
            LeafMatcher::Other(m) => m.score_input(),
        }
    }

    /// [`Matcher::fill_until`].
    #[inline(always)]
    pub fn fill_until(
        &mut self,
        upto: u64,
        docs: &mut [u64],
        tfs: &mut [f32],
    ) -> Result<(usize, bool)> {
        match self {
            LeafMatcher::Posting(m) => m.fill_until(upto, docs, tfs),
            LeafMatcher::Empty(m) => m.fill_until(upto, docs, tfs),
            LeafMatcher::All(m) => m.fill_until(upto, docs, tfs),
            LeafMatcher::Other(m) => m.fill_until(upto, docs, tfs),
        }
    }

    /// [`Matcher::cost`].
    pub fn cost(&self) -> u64 {
        match self {
            LeafMatcher::Posting(m) => m.cost(),
            LeafMatcher::Empty(m) => m.cost(),
            LeafMatcher::All(m) => m.cost(),
            LeafMatcher::Other(m) => m.cost(),
        }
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
    #[derive(Debug)]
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
        upto: u64,
        capacity: usize,
    ) -> (Vec<u64>, Vec<u32>, bool) {
        let (mut docs, mut tfs) = (Vec::new(), Vec::new());
        loop {
            if matcher.is_exhausted() || matcher.doc_id() == u64::MAX {
                return (docs, tfs, false);
            }
            if docs.len() == capacity || matcher.doc_id() >= upto {
                return (docs, tfs, true);
            }
            docs.push(matcher.doc_id());
            tfs.push(matcher.score_input().unwrap().to_bits());
            if !matcher.next().unwrap() {
                return (docs, tfs, false);
            }
        }
    }

    /// Issues #588, #2024: `fill_block` and `fill_until` copy what reading one
    /// document at a time reads, up to the limit, say whether a document is
    /// left where that reading stops, and leave the matcher where that
    /// reading leaves it. The matchers are a posting matcher, which copies
    /// from its posting iterator, and matchers that take the trait's default:
    /// a disjunction, a conjunction, and a weighted synonym's, whose
    /// frequencies are not whole numbers. Buffers of 0 to 9 are mixed with
    /// `next` and `skip_to`.
    #[test]
    fn fill_until_reads_what_reading_one_document_at_a_time_reads() {
        use crate::lexical::query::synonym::WeightedSynonymMatcher;

        let mut seeded = Seeded(588);
        let kinds = ["posting", "disjunction", "conjunction", "weighted synonym"];
        let (mut full, mut ends, mut weighted, mut empty, mut limited) = (0, 0, 0, 0, 0);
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
            let state = |m: &mut dyn Matcher| {
                (
                    m.doc_id(),
                    m.score_input().unwrap().to_bits(),
                    m.is_exhausted(),
                )
            };
            for step in 0..60 {
                let doc = expected.doc_id();
                let at = format!("case {n} ({kind}), step {step}");
                match seeded.below(4) {
                    0 | 1 => {
                        let capacity = seeded.below(10) as usize;
                        let upto = match seeded.below(3) {
                            0 => u64::MAX,
                            _ => doc.saturating_add(seeded.below(30)),
                        };
                        let (mut docs, mut tfs) = (vec![0u64; capacity], vec![0f32; capacity]);
                        let (got, more) = if upto == u64::MAX {
                            actual.fill_block(&mut docs, &mut tfs).unwrap()
                        } else {
                            actual.fill_until(upto, &mut docs, &mut tfs).unwrap()
                        };
                        let (want_docs, want_tfs, want_more) =
                            read_one_at_a_time(expected.as_mut(), upto, capacity);
                        assert_eq!(
                            docs[..got],
                            want_docs[..],
                            "documents of fill_until({upto}, {capacity}) at {at}"
                        );
                        let got_tfs: Vec<u32> = tfs[..got].iter().map(|tf| tf.to_bits()).collect();
                        assert_eq!(
                            got_tfs, want_tfs,
                            "frequencies of fill_until({upto}, {capacity}) at {at}"
                        );
                        assert_eq!(more, want_more, "whether a document is left at {at}");
                        limited += usize::from(got < capacity && more);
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
                    state(actual.as_mut()),
                    state(expected.as_mut()),
                    "state after {at}"
                );
            }
        }
        // The cases do what they are for: full buffers with documents left,
        // reads that stop at their limit, reads that reach the end,
        // frequencies a weight made fractional, and matchers with no document
        // at all.
        assert!(full > 1_000, "{full} full buffers");
        assert!(limited > 500, "{limited} reads stopped at their limit");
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

    /// Issue #579: a two-phase matcher over given candidates and matches,
    /// for the compound matchers' tests. Its approximate moves stop, at
    /// random, on a lower bound of the next candidate rather than on the
    /// candidate, as a phrase's do when its terms do not line up. It is made
    /// as `Query::two_phase_matcher` makes one: on its first candidate, or a
    /// lower bound of it, not confirmed. It fails once, on the method and
    /// document of `fail`, if any, or with `fail_from` on the first call of
    /// the method at or past the document.
    #[derive(Debug)]
    struct FakeTwoPhase {
        candidates: Vec<u64>,
        matches: Vec<u64>,
        doc: u64,
        confirmed: bool,
        rng: Seeded,
        fail: Option<(&'static str, u64)>,
        fail_from: bool,
    }

    impl FakeTwoPhase {
        fn new(candidates: Vec<u64>, matches: Vec<u64>, seed: u64) -> Self {
            let mut fake = FakeTwoPhase {
                candidates,
                matches,
                doc: 0,
                confirmed: false,
                rng: Seeded(seed),
                fail: None,
                fail_from: false,
            };
            fake.doc = fake.land(0);
            fake
        }

        fn failing(mut self, method: &'static str, doc: u64) -> Self {
            self.fail = Some((method, doc));
            self
        }

        fn failing_from(mut self, method: &'static str, doc: u64) -> Self {
            self.fail = Some((method, doc));
            self.fail_from = true;
            self
        }

        /// Fail if this is the call to fail, once: `at` is the target of
        /// an approximate advance, and the current document otherwise.
        fn check_fail(&mut self, method: &'static str, at: u64) -> Result<()> {
            let fails = match self.fail {
                Some((m, doc)) => m == method && (at == doc || (self.fail_from && at > doc)),
                None => false,
            };
            if fails {
                self.fail = None;
                return Err(crate::error::LaurusError::query(format!(
                    "{method} fails on {at}"
                )));
            }
            Ok(())
        }

        fn first_at_or_after(docs: &[u64], target: u64) -> u64 {
            docs.get(docs.partition_point(|&d| d < target))
                .copied()
                .unwrap_or(u64::MAX)
        }

        /// The next candidate at or after `target`, or at random a document
        /// between `target` and it.
        fn land(&mut self, target: u64) -> u64 {
            let candidate = Self::first_at_or_after(&self.candidates, target);
            if candidate == u64::MAX || candidate == target || self.rng.below(2) == 0 {
                return candidate;
            }
            target + self.rng.below(candidate - target)
        }
    }

    impl Matcher for FakeTwoPhase {
        fn doc_id(&self) -> u64 {
            self.doc
        }

        fn next(&mut self) -> Result<bool> {
            if self.doc == u64::MAX {
                return Ok(false);
            }
            self.doc = Self::first_at_or_after(&self.matches, self.doc + 1);
            self.confirmed = true;
            Ok(self.doc != u64::MAX)
        }

        fn skip_to(&mut self, target: u64) -> Result<bool> {
            if self.doc == u64::MAX {
                return Ok(false);
            }
            if self.doc >= target && self.confirmed {
                return Ok(true);
            }
            self.doc = Self::first_at_or_after(&self.matches, target.max(self.doc));
            self.confirmed = true;
            Ok(self.doc != u64::MAX)
        }

        fn cost(&self) -> u64 {
            self.candidates.len() as u64
        }

        fn is_exhausted(&self) -> bool {
            self.doc == u64::MAX
        }

        fn term_freq(&self) -> u64 {
            u64::from(self.confirmed)
        }

        fn is_two_phase(&self) -> bool {
            true
        }

        fn approximate_next(&mut self) -> Result<u64> {
            if self.doc == u64::MAX {
                return Ok(u64::MAX);
            }
            self.check_fail("approximate_next", self.doc)?;
            self.doc = self.land(self.doc + 1);
            self.confirmed = false;
            Ok(self.doc)
        }

        fn approximate_advance(&mut self, target: u64) -> Result<u64> {
            if self.doc >= target {
                return Ok(self.doc);
            }
            self.check_fail("approximate_advance", target)?;
            self.doc = self.land(target);
            self.confirmed = false;
            Ok(self.doc)
        }

        fn approximation_on_doc(&mut self) -> Result<bool> {
            self.check_fail("approximation_on_doc", self.doc)?;
            Ok(self.doc != u64::MAX && self.candidates.binary_search(&self.doc).is_ok())
        }

        fn matches(&mut self) -> Result<bool> {
            self.check_fail("matches", self.doc)?;
            let found = self.doc != u64::MAX && self.matches.binary_search(&self.doc).is_ok();
            self.confirmed |= found;
            Ok(found)
        }

        fn match_cost(&self) -> f32 {
            10.0
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// Issue #579: a random tree of conjunctions, disjunctions and
    /// exclusions over fake two-phase matchers and posting matchers, built
    /// for confirmed moves or, with `approximate`, for a two-phase
    /// consumer, with the documents it matches and whether it is on its
    /// first match. Half of the disjunctions are made from sub-matchers on
    /// their matches (`DisjunctionMatcher::new`), the others from
    /// sub-matchers made for a two-phase consumer; a compound's other
    /// sub-matchers are made, at random, on their first match or not. A
    /// third of the fake two-phase matchers fail once, on the first call of
    /// a random method at or past a random document, which the tree's
    /// construction may reach: the error is then returned. With `kinds` of
    /// 4, a compound may also be a [`MinShouldMatchMatcher`] of 2 or more
    /// of its sub-matchers (Issue #2035).
    fn random_compound(
        rng: &mut Seeded,
        depth: u32,
        approximate: bool,
        kinds: u64,
    ) -> Result<(Box<dyn Matcher>, Vec<u64>, bool)> {
        const UNIVERSE: u64 = 200;
        const METHODS: [&str; 4] = [
            "approximate_next",
            "approximate_advance",
            "approximation_on_doc",
            "matches",
        ];
        let leaf = |rng: &mut Seeded| -> (Box<dyn Matcher>, Vec<u64>, bool) {
            let density = 2 + rng.below(6);
            let docs: Vec<u64> = (0..UNIVERSE).filter(|_| rng.below(density) == 0).collect();
            if rng.below(2) == 0 {
                (conjunction_test_clause(&docs), docs, true)
            } else {
                let matches: Vec<u64> =
                    docs.iter().copied().filter(|_| rng.below(3) != 0).collect();
                let seed = rng.next();
                let mut fake = FakeTwoPhase::new(docs, matches.clone(), seed);
                if rng.below(3) == 0 {
                    let method = METHODS[rng.below(METHODS.len() as u64) as usize];
                    fake = fake.failing_from(method, rng.below(UNIVERSE));
                }
                if !approximate {
                    let first = fake.doc_id();
                    fake.skip_to(first).unwrap();
                }
                (Box::new(fake), matches, !approximate)
            }
        };
        if depth == 0 || rng.below(3) == 0 {
            return Ok(leaf(rng));
        }
        let kind = rng.below(kinds);
        // A disjunction for confirmed moves made from sub-matchers on their
        // matches, half of the time.
        let settled_disjunction = kind == 1 && !approximate && rng.below(2) == 0;
        let n = if kind == 3 {
            2 + rng.below(3) as usize
        } else {
            2 + rng.below(2) as usize
        };
        let mut children = Vec::with_capacity(n);
        for _ in 0..n {
            let child_approximate = !settled_disjunction && rng.below(3) != 0;
            children.push(random_compound(rng, depth - 1, child_approximate, kinds)?);
        }
        if settled_disjunction {
            // A disjunction built for confirmed moves may still be made
            // from sub-matchers not on a match: move it to its first match
            // by a confirmed move, as `DisjunctionMatcher::new` requires.
            for (matcher, _, positioned) in children.iter_mut() {
                if !*positioned {
                    let doc = matcher.doc_id();
                    matcher.skip_to(doc)?;
                    *positioned = true;
                }
            }
        }
        let has = |docs: &Vec<u64>, doc: u64| docs.binary_search(&doc).is_ok();
        match kind {
            0 => {
                let docs: Vec<u64> = (0..UNIVERSE)
                    .filter(|&d| children.iter().all(|(_, c, _)| has(c, d)))
                    .collect();
                let matchers = children.into_iter().map(|(m, _, _)| m).collect();
                let matcher = if approximate {
                    ConjunctionMatcher::approximate(matchers)?
                } else {
                    ConjunctionMatcher::new(matchers)?
                };
                let positioned = !approximate || !matcher.is_two_phase();
                Ok((Box::new(matcher), docs, positioned))
            }
            1 => {
                let docs: Vec<u64> = (0..UNIVERSE)
                    .filter(|&d| children.iter().any(|(_, c, _)| has(c, d)))
                    .collect();
                let matchers = children.into_iter().map(|(m, _, _)| m).collect();
                let matcher = if settled_disjunction {
                    DisjunctionMatcher::new(matchers)
                } else {
                    DisjunctionMatcher::approximate(matchers)
                };
                let positioned = settled_disjunction || !matcher.is_two_phase();
                Ok((Box::new(matcher), docs, positioned))
            }
            3 => {
                let minimum = 2 + rng.below(n as u64 - 1) as usize;
                let docs: Vec<u64> = (0..UNIVERSE)
                    .filter(|&d| children.iter().filter(|(_, c, _)| has(c, d)).count() >= minimum)
                    .collect();
                let matchers = children.into_iter().map(|(m, _, _)| m).collect();
                let matcher = if approximate {
                    MinShouldMatchMatcher::approximate(matchers, minimum)?
                } else {
                    MinShouldMatchMatcher::new(matchers, minimum)?
                };
                let positioned = !approximate || !matcher.is_two_phase();
                Ok((Box::new(matcher), docs, positioned))
            }
            _ => {
                let mut children = children.into_iter();
                let (positive, positive_docs, _) = children.next().unwrap();
                let negatives: Vec<(Box<dyn Matcher>, Vec<u64>, bool)> = children.collect();
                let docs: Vec<u64> = positive_docs
                    .iter()
                    .copied()
                    .filter(|&d| !negatives.iter().any(|(_, n, _)| has(n, d)))
                    .collect();
                let negatives = negatives.into_iter().map(|(m, _, _)| m).collect();
                let matcher = if approximate {
                    ConjunctionNotMatcher::approximate(positive, negatives)?
                } else {
                    ConjunctionNotMatcher::new(positive, negatives)?
                };
                let positioned = !approximate || !matcher.is_two_phase();
                Ok((Box::new(matcher), docs, positioned))
            }
        }
    }

    /// Issue #579: one random move or check of `matcher`, on `doc`, among
    /// the two-phase contract's, and what it got wrong against `docs`, the
    /// documents it matches. Keeps `confirmed`.
    fn random_step(
        matcher: &mut dyn Matcher,
        rng: &mut Seeded,
        docs: &[u64],
        doc: u64,
        confirmed: &mut bool,
    ) -> Result<Option<String>> {
        let first_match = |from: u64| FakeTwoPhase::first_at_or_after(docs, from);
        let is_match = |doc: u64| docs.binary_search(&doc).is_ok();
        Ok(match rng.below(6) {
            0 => {
                let got = matcher.approximate_next()?;
                *confirmed = false;
                (got != matcher.doc_id() || got <= doc || got > first_match(doc + 1))
                    .then(|| format!("approximate_next from {doc} to {got}"))
            }
            1 => {
                let target = doc.saturating_sub(3) + rng.below(10);
                let got = matcher.approximate_advance(target)?;
                if got != doc {
                    *confirmed = false;
                }
                let right = if doc >= target {
                    got == doc
                } else {
                    got >= target && got <= first_match(target)
                };
                (!right || got != matcher.doc_id())
                    .then(|| format!("approximate_advance({target}) from {doc} to {got}"))
            }
            2 => {
                let on = matcher.approximation_on_doc()?;
                ((!on && is_match(doc)) || matcher.doc_id() != doc)
                    .then(|| format!("approximation_on_doc on {doc}: {on}"))
            }
            3 => {
                let found = matcher.matches()?;
                *confirmed |= found;
                (found != is_match(doc) || matcher.doc_id() != doc)
                    .then(|| format!("matches on {doc}: {found}"))
            }
            4 => {
                let moved = matcher.next()?;
                *confirmed = moved;
                let want = first_match(doc + 1);
                (moved != (want != u64::MAX) || matcher.doc_id() != want)
                    .then(|| format!("next from {doc} to {}", matcher.doc_id()))
            }
            _ => {
                let target = doc.saturating_sub(3) + rng.below(10);
                let moved = matcher.skip_to(target)?;
                *confirmed = moved;
                let want = first_match(target.max(doc));
                (moved != (want != u64::MAX) || matcher.doc_id() != want)
                    .then(|| format!("skip_to({target}) from {doc} to {}", matcher.doc_id()))
            }
        })
    }

    /// Issue #579: conjunctions, disjunctions and exclusions of two-phase
    /// matchers, whose approximations stop on lower bounds, and of posting
    /// matchers, nested, built for confirmed moves and for two-phase
    /// consumers, follow the two-phase contract under a random mix of
    /// moves: an approximate move lands at or past its target and never
    /// past the next match; `approximation_on_doc` and `matches` move no
    /// document, and `matches` is true exactly on a match; `next` and
    /// `skip_to` land on the next match, whatever the state they start
    /// from, including a disjunction of matchers made not on a match. Some
    /// fake matchers fail once: the error reaches the caller, from the
    /// construction or from a move or check, and ends the case, as it ends
    /// a search.
    #[test]
    fn compound_matchers_follow_the_two_phase_contract() {
        // Set from a run: about half of the count it saw.
        check_the_two_phase_contract(579, 3, 32);
    }

    /// Issue #2035: the compound matchers of
    /// `compound_matchers_follow_the_two_phase_contract`, and matchers of 2
    /// or more of their sub-matchers, which count them, nested in them and
    /// over them, follow the two-phase contract the same way.
    #[test]
    fn min_should_match_matchers_follow_the_two_phase_contract() {
        // Set from a run: about half of the count it saw.
        check_the_two_phase_contract(2035, 4, 42);
    }

    /// 300 random compounds of `kinds` from `seed`, each under 60 random
    /// moves and checks, against the documents they match; at least
    /// `min_errors` of them meet an error.
    fn check_the_two_phase_contract(seed: u64, kinds: u64, min_errors: u32) {
        let mut rng = Seeded(seed);
        let mut wrong = Vec::new();
        let mut moves = 0;
        let mut errors = 0;
        for case in 0..300 {
            let approximate = case % 2 == 1;
            let Ok((mut matcher, docs, positioned)) =
                random_compound(&mut rng, 2, approximate, kinds)
            else {
                errors += 1;
                continue;
            };
            let first_match = |from: u64| FakeTwoPhase::first_at_or_after(&docs, from);
            let mut confirmed = positioned;
            if confirmed && matcher.doc_id() != first_match(0) {
                wrong.push(format!(
                    "case {case}: made on {}, not {}",
                    matcher.doc_id(),
                    first_match(0)
                ));
                continue;
            }
            for step in 0..60 {
                let doc = matcher.doc_id();
                if doc == u64::MAX {
                    break;
                }
                moves += 1;
                let fault =
                    match random_step(matcher.as_mut(), &mut rng, &docs, doc, &mut confirmed) {
                        Ok(fault) => fault,
                        Err(_) => {
                            errors += 1;
                            break;
                        }
                    };
                if let Some(fault) = fault {
                    wrong.push(format!(
                        "case {case} step {step} (confirmed {confirmed}): {fault}"
                    ));
                    break;
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "{} wrong: {:?}",
            wrong.len(),
            &wrong[..wrong.len().min(5)]
        );
        assert!(moves >= 5_000, "{moves} moves");
        assert!(errors >= min_errors, "{errors} errors");
    }

    /// Issue #579: an error from a two-phase matcher's approximate move or
    /// check reaches the caller of the compound around it: a conjunction,
    /// a disjunction made not on a match, which asks its sub-matchers
    /// `matches`, and a disjunction made from sub-matchers on their
    /// matches, moved approximately.
    #[test]
    fn a_two_phase_error_reaches_the_caller() {
        let candidates: Vec<u64> = (0..40).collect();
        let matches: Vec<u64> = (0..40).filter(|d| d % 4 == 1).collect();
        for method in ["approximate_advance", "approximation_on_doc", "matches"] {
            // A conjunction with a posting matcher, which leads.
            let fake = FakeTwoPhase::new(candidates.clone(), matches.clone(), 1).failing(method, 8);
            let mut conjunction = ConjunctionMatcher::new(vec![
                conjunction_test_clause(&(0..40).collect::<Vec<_>>()),
                Box::new(fake),
            ])
            .unwrap();
            assert_eq!(conjunction.doc_id(), 1, "{method}");
            let failed = [5, 6, 7, 8]
                .into_iter()
                .any(|target| conjunction.skip_to(target).is_err());
            assert!(failed, "{method}: no error reached the caller");
        }

        // The failing sub-matcher is asked `matches` on its first
        // candidate, 0.
        let failing =
            FakeTwoPhase::new(candidates.clone(), matches.clone(), 2).failing("matches", 0);
        let other = FakeTwoPhase::new(vec![3, 30], vec![30], 3);
        let mut disjunction =
            DisjunctionMatcher::approximate(vec![Box::new(failing), Box::new(other)]);
        assert!(
            disjunction.skip_to(0).is_err(),
            "a disjunction made not on a match"
        );

        let mut a = FakeTwoPhase::new(vec![1, 2, 5], vec![1, 5], 4);
        a.skip_to(a.doc_id()).unwrap();
        let mut b = FakeTwoPhase::new(vec![1, 7], vec![1, 7], 5).failing("approximate_next", 1);
        b.skip_to(b.doc_id()).unwrap();
        let mut disjunction = DisjunctionMatcher::new(vec![Box::new(a), Box::new(b)]);
        assert!(
            disjunction.approximate_next().is_err(),
            "a disjunction made from sub-matchers on their matches"
        );
    }

    /// Issue #2035: a matcher of 2 or 3 of three posting matchers steps
    /// through the documents in that many of them, `next` and `skip_to`
    /// alike, and costs the sum of the costs of all but the most costly
    /// `minimum - 1` of them; one of fewer sub-matchers than it needs is
    /// exhausted; and an error from a two-phase sub-matcher's `matches`
    /// reaches the caller.
    #[test]
    fn a_min_should_match_matcher_counts_its_sub_matchers() {
        let sets: [&[u64]; 3] = [&[1, 2, 3, 5, 8], &[2, 3, 8, 9], &[3, 5, 9, 10, 11, 12]];
        let clauses = || {
            sets.iter()
                .map(|docs| conjunction_test_clause(docs))
                .collect()
        };
        let drain = |matcher: &mut MinShouldMatchMatcher| {
            let mut docs = vec![matcher.doc_id()];
            while matcher.next().unwrap() {
                docs.push(matcher.doc_id());
            }
            docs
        };

        let mut two = MinShouldMatchMatcher::new(clauses(), 2).unwrap();
        assert_eq!(two.cost(), 4 + 5);
        assert_eq!(drain(&mut two), vec![2, 3, 5, 8, 9]);
        let mut three = MinShouldMatchMatcher::new(clauses(), 3).unwrap();
        assert_eq!(three.cost(), 4);
        assert_eq!(drain(&mut three), vec![3]);

        let mut skipping = MinShouldMatchMatcher::new(clauses(), 2).unwrap();
        assert!(skipping.skip_to(4).unwrap());
        assert_eq!(skipping.doc_id(), 5);
        assert!(skipping.skip_to(9).unwrap());
        assert_eq!(skipping.doc_id(), 9);
        assert!(!skipping.skip_to(10).unwrap());
        assert!(skipping.is_exhausted());

        let fewer = MinShouldMatchMatcher::new(vec![conjunction_test_clause(&[1, 2])], 2).unwrap();
        assert!(fewer.is_exhausted());
        assert_eq!(fewer.doc_id(), u64::MAX);

        // The failing sub-matcher is asked `matches` on 3, the first
        // document where two sub-matchers are.
        let candidates: Vec<u64> = (0..20).collect();
        let failing = FakeTwoPhase::new(candidates.clone(), candidates, 1).failing("matches", 3);
        let mut counting = MinShouldMatchMatcher::approximate(
            vec![
                Box::new(failing),
                conjunction_test_clause(&[3, 7]),
                conjunction_test_clause(&[7]),
            ],
            2,
        )
        .unwrap();
        assert_eq!(counting.doc_id(), 3);
        assert!(counting.matches().is_err(), "an error from `matches`");
    }

    /// Issue #579: a conjunction leads with a matcher that is not
    /// two-phase, though a two-phase one costs less, as a two-phase
    /// matcher's approximation stops on lower bounds; with only two-phase
    /// matchers, it leads with the cheapest.
    #[test]
    fn a_conjunction_leads_with_a_matcher_that_is_not_two_phase() {
        let cheap: Vec<u64> = (0..10).collect();
        let costly: Vec<u64> = (0..100).collect();
        let conjunction = ConjunctionMatcher::new(vec![
            Box::new(FakeTwoPhase::new(cheap.clone(), cheap.clone(), 1)),
            conjunction_test_clause(&costly),
        ])
        .unwrap();
        assert!(!conjunction.matchers[0].is_two_phase());
        assert_eq!(conjunction.doc_id(), 0);

        let conjunction = ConjunctionMatcher::new(vec![
            Box::new(FakeTwoPhase::new(costly.clone(), costly.clone(), 2)),
            Box::new(FakeTwoPhase::new(cheap.clone(), cheap, 3)),
        ])
        .unwrap();
        assert_eq!(conjunction.matchers[0].cost(), 10);
    }
    /// Issue #2041: a matcher over a bit set moves as one over the same
    /// documents in a sorted list does, through `next` and `skip_to` alike:
    /// across word boundaries, from a base above 0, to a target at or before
    /// its document, past its last document, and on an empty set.
    #[test]
    fn a_bit_set_matcher_moves_as_a_list_of_its_documents() {
        use rand::rngs::StdRng;
        use rand::{RngExt, SeedableRng};

        use crate::lexical::index::structures::doc_bit_set::DocBitSet;

        let mut rng = StdRng::seed_from_u64(2041);
        let mut sets: Vec<(u64, u64, Vec<u64>)> = vec![
            (0, 0, vec![]),
            (5_000, 640, vec![]),
            (0, 1, vec![0]),
            (64, 192, vec![64, 126, 127, 128, 129, 191, 255]),
            (1_000, 130, vec![1_063, 1_064, 1_129]),
        ];
        for density in [1u32, 5, 50, 95] {
            let base = rng.random_range(0..10_000u64);
            let span = rng.random_range(1..3_000u64);
            let ids = (base..base + span)
                .filter(|_| rng.random_range(0..100u32) < density)
                .collect();
            sets.push((base, span, ids));
        }
        for (base, span, ids) in sets {
            let label = format!("base {base}, span {span}, {} ids", ids.len());
            let mut bits = BitSetMatcher::new(DocBitSet::from_ids(base, span, ids.iter().copied()));
            let mut list = PreComputedMatcher::new(ids.clone());
            assert_eq!(bits.cost(), ids.len() as u64, "{label}");
            assert_eq!(bits.doc_id(), list.doc_id(), "{label}");
            for step in 0..400 {
                let (moved, expected) = if rng.random_range(0..3u32) == 0 {
                    (bits.next().unwrap(), list.next().unwrap())
                } else {
                    let doc = list.doc_id().min(base + span);
                    let target = match rng.random_range(0..10u32) {
                        0 => doc.saturating_sub(rng.random_range(0..100u64)),
                        1 => base + span + rng.random_range(0..100u64),
                        _ => doc + rng.random_range(0..200u64),
                    };
                    (bits.skip_to(target).unwrap(), list.skip_to(target).unwrap())
                };
                assert_eq!(moved, expected, "{label}, step {step}");
                assert_eq!(bits.doc_id(), list.doc_id(), "{label}, step {step}");
                assert_eq!(
                    bits.is_exhausted(),
                    list.is_exhausted(),
                    "{label}, step {step}"
                );
            }
        }
    }
}
