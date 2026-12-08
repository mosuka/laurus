//! A geo query's check of the documents a conjunction's lead gives it, from
//! its field's DocValues instead of its BKD tree (Issue #1951).
//!
//! A geo query walks its field's BKD tree and finds all its matches when its
//! matcher is made, whatever leads the conjunction it is in. When a more
//! selective clause leads, the conjunction asks the geo clause only about
//! that clause's documents, and checking each one's points from DocValues
//! costs less than the walk. As Lucene's `IndexOrDocValuesQuery` does, the
//! query compares the lead's cost with its index's estimate and picks one of
//! the two ([`doc_values_pay`]); either way, it finds the same documents and
//! gives them the same scores.

use std::fmt::Debug;

use crate::error::Result;
use crate::lexical::core::field::FieldValue;
use crate::lexical::query::matcher::Matcher;
use crate::lexical::query::scorer::Scorer;
use crate::lexical::reader::PointDocValues;

/// The [`Matcher::match_cost`] of a check from DocValues: a hash lookup per
/// segment and the geometry of the document's points. Below a phrase's,
/// which reads positions, so a conjunction checks the geo clause first.
const DOC_VALUES_MATCH_COST: f32 = 64.0;

/// Whether checking the documents of a lead of `lead_cost` from DocValues
/// costs less than the index's walk of about `index_estimate` points: the
/// lead has fewer than `candidates_per_point` (a numerator and a
/// denominator, [`PointCheck::CANDIDATES_PER_INDEX_POINT`]) documents per
/// point. A clause that no other leads, of a lead of `u64::MAX`, keeps the
/// index.
pub(crate) fn doc_values_pay(
    lead_cost: u64,
    index_estimate: u64,
    candidates_per_point: (u64, u64),
) -> bool {
    let (numerator, denominator) = candidates_per_point;
    lead_cost.saturating_mul(denominator) < index_estimate.saturating_mul(numerator)
}

/// A geo query's test of a document's points, with the arithmetic of its
/// walk of the tree, so that both find the same matches with the same
/// scores.
pub(crate) trait PointCheck: Send + Sync + Debug + 'static {
    /// How many of a lead's documents this check takes in the time its
    /// query's walk of the tree takes per point of its estimate, as a
    /// numerator and a denominator (Issue #1951): the check pays when the
    /// lead has fewer documents than this many per point.
    ///
    /// The check costs about the same per document whatever the shape, a
    /// lookup in the column that misses the cache once the lead's documents
    /// outgrow it (150 to 280 ns for a lead of 333,000 documents of
    /// 1,000,000), while the walk's cost per estimated point is the
    /// shape's own. Each check's value comes from counting a term AND its
    /// query on 1,000,000 documents in one and in ten segments, growing the
    /// shape until the check stopped paying, and from the lead of the
    /// larger term, whose lookups miss the cache as a search's do. Lucene's
    /// `IndexOrDocValuesQuery` takes doc values only when the lead is under
    /// an eighth of the index's cost, from its own relative costs: 1/8 in
    /// these units.
    const CANDIDATES_PER_INDEX_POINT: (u64, u64);

    /// The rank of the best of `value`'s points that match, its distance
    /// for a query that scores by distance, or `None` when none matches.
    /// The best is the smallest by `total_cmp`, as the walk keeps the
    /// closest match of a document.
    fn best_rank(&self, value: &FieldValue) -> Option<f64>;

    /// The score of a document whose best matching point ranks `rank`.
    fn score(&self, rank: f64) -> f32;
}

/// The two-phase matcher and the scorer of a geo query that checks the
/// documents it is asked about with `check`, from `values` (Issue #1951).
///
/// `max_score` bounds the scores `check` gives, before `boost`.
pub(crate) fn doc_values_matcher_scorer<C: PointCheck>(
    values: PointDocValues,
    check: C,
    boost: f32,
    max_score: f32,
) -> (Box<dyn Matcher>, Box<dyn Scorer>) {
    #[cfg(test)]
    test_hooks::record_matcher_made();
    (
        Box::new(DocValuesPointMatcher::new(values, check)),
        Box::new(DocValuesPointScorer { boost, max_score }),
    )
}

/// A two-phase matcher that checks its documents from DocValues (Issue
/// #1951).
///
/// Its approximation is every id from the smallest to the largest its
/// segments can hold, and its cost is the number of those ids. A
/// conjunction leads with a clause that is not two-phase, and among
/// two-phase clauses with the cheapest, so this matcher leads only beside
/// two-phase clauses that cost at least as many, where walking its ids one
/// at a time costs no more than theirs. [`matches`](Matcher::matches) tests the
/// document's live values with the query's [`PointCheck`] and keeps the
/// score it gives for [`weighted_term_freq`](Matcher::weighted_term_freq).
///
/// [`next`](Matcher::next) and [`skip_to`](Matcher::skip_to) check id after
/// id. Conjunctions and the Boolean scorer move it by its approximation and
/// never call them.
#[derive(Debug)]
struct DocValuesPointMatcher<C> {
    values: PointDocValues,
    check: C,
    /// The approximation's document, `u64::MAX` once past `last`.
    doc: u64,
    /// The largest id the segments can hold, below `u64::MAX`.
    last: u64,
    cost: u64,
    /// The current document's score when it matches, once `matches` has
    /// checked it.
    checked: Option<Option<f32>>,
}

impl<C: PointCheck> DocValuesPointMatcher<C> {
    /// A matcher on the first id `values` can hold, not checked.
    fn new(values: PointDocValues, check: C) -> Self {
        let (doc, last, cost) = match values.id_span() {
            Some((first, last)) => {
                let last = last.min(u64::MAX - 1);
                if first > last {
                    (u64::MAX, 0, 0)
                } else {
                    (first, last, (last - first).saturating_add(1))
                }
            }
            None => (u64::MAX, 0, 0),
        };
        DocValuesPointMatcher {
            values,
            check,
            doc,
            last,
            cost,
            checked: None,
        }
    }

    /// Move the approximation to `doc`, or past the end, and return where it
    /// is.
    fn move_to(&mut self, doc: u64) -> u64 {
        self.checked = None;
        self.doc = if doc > self.last { u64::MAX } else { doc };
        self.doc
    }
}

impl<C: PointCheck> Matcher for DocValuesPointMatcher<C> {
    fn doc_id(&self) -> u64 {
        self.doc
    }

    fn next(&mut self) -> Result<bool> {
        loop {
            if self.approximate_next()? == u64::MAX {
                return Ok(false);
            }
            if self.matches()? {
                return Ok(true);
            }
        }
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        if self.approximate_advance(target)? == u64::MAX {
            return Ok(false);
        }
        if self.matches()? {
            return Ok(true);
        }
        self.next()
    }

    fn cost(&self) -> u64 {
        self.cost
    }

    fn is_exhausted(&self) -> bool {
        self.doc == u64::MAX
    }

    fn weighted_term_freq(&self) -> f32 {
        match self.checked {
            Some(Some(score)) => score,
            _ => 0.0,
        }
    }

    fn is_two_phase(&self) -> bool {
        true
    }

    fn approximate_next(&mut self) -> Result<u64> {
        if self.doc == u64::MAX {
            return Ok(u64::MAX);
        }
        Ok(self.move_to(self.doc + 1))
    }

    fn approximate_advance(&mut self, target: u64) -> Result<u64> {
        if self.doc >= target {
            return Ok(self.doc);
        }
        Ok(self.move_to(target))
    }

    fn approximation_on_doc(&mut self) -> Result<bool> {
        Ok(self.doc != u64::MAX)
    }

    fn matches(&mut self) -> Result<bool> {
        if self.doc == u64::MAX {
            return Ok(false);
        }
        if self.checked.is_none() {
            #[cfg(test)]
            test_hooks::record_document_checked();
            let check = &self.check;
            let mut best: Option<f64> = None;
            self.values.for_each_live_value(self.doc, |value| {
                if let Some(rank) = check.best_rank(value) {
                    best = Some(match best {
                        Some(best) if best.total_cmp(&rank).is_le() => best,
                        _ => rank,
                    });
                }
            });
            self.checked = Some(best.map(|rank| check.score(rank)));
        }
        Ok(matches!(self.checked, Some(Some(_))))
    }

    fn match_cost(&self) -> f32 {
        DOC_VALUES_MATCH_COST
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// The scorer of a [`DocValuesPointMatcher`]: the score its `matches` gave,
/// passed as the frequency, times the boost, the arithmetic of the geo
/// query's own scorer.
#[derive(Debug)]
struct DocValuesPointScorer {
    boost: f32,
    /// The largest score the check gives, before the boost.
    max_score: f32,
}

impl Scorer for DocValuesPointScorer {
    fn score(&self, _doc_id: u64, term_freq: f32, _field_length: Option<f32>) -> Result<f32> {
        Ok(term_freq * self.boost)
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    fn max_score(&self) -> f32 {
        self.max_score * self.boost
    }

    fn name(&self) -> &'static str {
        "DocValuesPoint"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Counts the matchers made and the documents checked from DocValues on
/// this thread, for the tests of which path a geo query takes (Issue #1951).
#[cfg(test)]
pub(crate) mod test_hooks {
    use std::cell::Cell;

    thread_local! {
        static MATCHERS_MADE: Cell<usize> = const { Cell::new(0) };
        static DOCUMENTS_CHECKED: Cell<usize> = const { Cell::new(0) };
    }

    /// Count one matcher made by `doc_values_matcher_scorer`.
    pub(super) fn record_matcher_made() {
        MATCHERS_MADE.with(|count| count.set(count.get() + 1));
    }

    /// Matchers made from DocValues on this thread so far.
    pub(crate) fn matchers_made() -> usize {
        MATCHERS_MADE.with(Cell::get)
    }

    /// Count one document checked from DocValues.
    pub(super) fn record_document_checked() {
        DOCUMENTS_CHECKED.with(|count| count.set(count.get() + 1));
    }

    /// Documents checked from DocValues on this thread so far.
    pub(crate) fn documents_checked() -> usize {
        DOCUMENTS_CHECKED.with(Cell::get)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Issue #1951: the check pays when the lead has fewer documents than
    /// the index's points times the documents per point; a lead as large
    /// keeps the index, and a product past `u64::MAX` saturates.
    #[test]
    fn doc_values_pay_compares_the_lead_with_the_estimate() {
        for (lead, estimate, per_point, pay) in [
            (0, 1, (1, 1), true),
            (9, 10, (1, 1), true),
            (10, 10, (1, 1), false),
            (11, 10, (1, 1), false),
            (0, 0, (1, 1), false),
            (u64::MAX - 1, u64::MAX, (1, 1), true),
            (u64::MAX, u64::MAX, (1, 1), false),
            (24, 100, (1, 4), true),
            (25, 100, (1, 4), false),
            (199, 100, (2, 1), true),
            (200, 100, (2, 1), false),
            (u64::MAX / 2, u64::MAX / 2 + 1, (1, 4), false),
            (u64::MAX - 2, u64::MAX / 2, (2, 1), true),
            (u64::MAX - 1, u64::MAX / 2, (2, 1), false),
        ] {
            assert_eq!(
                doc_values_pay(lead, estimate, per_point),
                pay,
                "lead {lead}, estimate {estimate}, {per_point:?} per point"
            );
        }
    }
}
