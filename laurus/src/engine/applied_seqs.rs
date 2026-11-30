//! The WAL sequence numbers whose mutation has finished applying (Issue
//! #1499).
//!
//! A mutation appends its WAL record, which assigns the next sequence number,
//! and then applies it to the lexical and the vector store. Mutations of
//! different ids finish in any order, so the highest finished sequence number
//! can be above a record that is still being applied. A commit may truncate
//! the WAL, and record a store checkpoint, only up to the
//! [watermark](AppliedSeqs::watermark): the highest sequence number at or
//! below which every mutation finished.
//!
//! With the watermark goes the largest doc id of the puts at or below it
//! (Issue #1798): a put's document is in the document store before lexical
//! holds it, so the document store's merges drop only documents at or below
//! that id, which every store held when the watermark was read.

use std::collections::BTreeMap;

use parking_lot::Mutex;

/// Tracks which WAL records finished applying to both stores.
///
/// Relies on the sequence numbers above the watermark being dense: every
/// number the engine assigns after [`Self::raise_to`] comes from a WAL append
/// whose mutation either calls [`Self::finish`] once both stores hold it, or
/// stops writes until the index is reopened. A number that never finishes
/// holds the watermark below it, so no commit truncates its record or
/// checkpoints past it.
#[derive(Debug, Default)]
pub(super) struct AppliedSeqs {
    state: Mutex<State>,
}

#[derive(Debug, Default)]
struct State {
    /// Every sequence number at or below this one finished.
    watermark: u64,
    /// The largest doc id of the puts at or below `watermark`; see
    /// [`AppliedSeqs::snapshot`].
    doc_bound: u64,
    /// Finished sequence numbers above `watermark + 1`, each with the doc id
    /// of its put (`None` for a delete), waiting for the gap below them to
    /// close. Empty unless mutations finish out of order.
    finished_above: BTreeMap<u64, Option<u64>>,
    /// Grows with every finish and every raise; see [`AppliedSeqs::progress`].
    progress: u64,
}

impl State {
    /// Take the finished numbers that now continue the watermark.
    fn absorb_contiguous(&mut self) {
        while let Some((&next, &doc_id)) = self.finished_above.first_key_value() {
            if next > self.watermark + 1 {
                break;
            }
            self.finished_above.pop_first();
            self.watermark = self.watermark.max(next);
            self.absorb_doc(doc_id);
        }
    }

    /// Raise the doc bound to `doc_id`, a put's at or below the watermark.
    fn absorb_doc(&mut self, doc_id: Option<u64>) {
        if let Some(doc_id) = doc_id {
            self.doc_bound = self.doc_bound.max(doc_id);
        }
    }
}

impl AppliedSeqs {
    /// Record that the mutation of WAL record `seq` finished applying to
    /// both stores.
    ///
    /// # Arguments
    ///
    /// * `seq` - The sequence number the record's append assigned. Each one
    ///   finishes at most once.
    /// * `doc_id` - The doc id the record's put assigned; `None` for a
    ///   delete.
    pub(super) fn finish(&self, seq: u64, doc_id: Option<u64>) {
        let mut state = self.state.lock();
        debug_assert!(
            seq > state.watermark && !state.finished_above.contains_key(&seq),
            "WAL record {seq} finished twice"
        );
        if seq == state.watermark + 1 {
            state.watermark = seq;
            state.absorb_doc(doc_id);
            state.absorb_contiguous();
        } else if seq > state.watermark {
            state.finished_above.insert(seq, doc_id);
        } else {
            return;
        }
        state.progress += 1;
    }

    /// The highest sequence number at or below which every mutation
    /// finished: what a commit may truncate the WAL through and record as
    /// the stores' checkpoint.
    pub(super) fn watermark(&self) -> u64 {
        self.state.lock().watermark
    }

    /// The [watermark](Self::watermark), and the largest doc id of the puts
    /// at or below it, read together (Issue #1798).
    ///
    /// Doc ids grow with the sequence numbers of puts (one lock assigns
    /// both), so every put of a doc id at or below the bound is at or below
    /// the watermark: it finished applying to every store before this call.
    pub(super) fn snapshot(&self) -> (u64, u64) {
        let state = self.state.lock();
        (state.watermark, state.doc_bound)
    }

    /// A number that grows each time a mutation finishes or
    /// [`Self::raise_to`] raises the watermark, so that a commit can tell
    /// whether anything was applied since the previous one by comparing
    /// them. Neither the watermark nor the highest finished sequence number
    /// does: a mutation that finishes inside a gap below a later one moves
    /// neither.
    pub(super) fn progress(&self) -> u64 {
        self.state.lock().progress
    }

    /// Treat every sequence number at or below `seq`, and every put of a
    /// doc id at or below `doc_bound`, as finished.
    ///
    /// For [`Engine::recover`](super::Engine::recover), once the WAL is
    /// replayed and no mutation can be in flight: everything at or below the
    /// log's last sequence number, and every doc id the log has assigned, is
    /// then in both stores.
    pub(super) fn raise_to(&self, seq: u64, doc_bound: u64) {
        let mut state = self.state.lock();
        state.doc_bound = state.doc_bound.max(doc_bound);
        if seq > state.watermark {
            state.watermark = seq;
            state.absorb_contiguous();
            state.progress += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_order_finishes_advance_the_watermark() {
        let applied = AppliedSeqs::default();
        assert_eq!(applied.watermark(), 0);
        applied.finish(1, None);
        applied.finish(2, None);
        assert_eq!(applied.watermark(), 2);
        assert_eq!(applied.progress(), 2);
    }

    #[test]
    fn a_later_finish_waits_for_the_gap_below_it() {
        let applied = AppliedSeqs::default();
        applied.finish(1, None);
        applied.finish(3, None);
        applied.finish(4, None);
        assert_eq!(applied.watermark(), 1, "2 has not finished");

        applied.finish(2, None);
        assert_eq!(applied.watermark(), 4, "2 closes the gap below 3 and 4");
    }

    #[test]
    fn progress_grows_with_every_finish_even_inside_a_gap() {
        let applied = AppliedSeqs::default();
        applied.finish(3, None);
        let after_three = applied.progress();
        applied.finish(2, None);
        assert_eq!(applied.watermark(), 0, "1 has not finished");
        assert!(applied.progress() > after_three);
    }

    #[test]
    fn an_unfinished_number_holds_the_watermark() {
        let applied = AppliedSeqs::default();
        for seq in 2..=100 {
            applied.finish(seq, None);
        }
        assert_eq!(applied.watermark(), 0);
    }

    #[test]
    fn raise_to_covers_everything_below_and_absorbs_what_follows() {
        let applied = AppliedSeqs::default();
        applied.raise_to(10, 0);
        assert_eq!(applied.watermark(), 10);
        assert_eq!(applied.progress(), 1);
        applied.finish(12, None);
        applied.raise_to(11, 0);
        assert_eq!(applied.watermark(), 12);

        let progress = applied.progress();
        applied.raise_to(5, 0);
        assert_eq!(applied.watermark(), 12, "raise_to never lowers it");
        assert_eq!(applied.progress(), progress, "nor counts as progress");
    }

    #[test]
    fn the_doc_bound_follows_the_watermark_not_the_finishes() {
        let applied = AppliedSeqs::default();
        applied.finish(1, Some(10));
        applied.finish(3, Some(12));
        assert_eq!(
            applied.snapshot(),
            (1, 10),
            "the put of 12 is above the watermark, behind the unfinished 2"
        );

        applied.finish(2, None);
        assert_eq!(
            applied.snapshot(),
            (3, 12),
            "the delete of 2 closes the gap"
        );

        applied.finish(4, None);
        assert_eq!(applied.snapshot(), (4, 12), "a delete assigns no doc id");
    }

    #[test]
    fn raise_to_raises_the_doc_bound_and_absorbs_the_puts_below() {
        let applied = AppliedSeqs::default();
        applied.finish(3, Some(30));
        applied.raise_to(2, 20);
        assert_eq!(
            applied.snapshot(),
            (3, 30),
            "3 continues the raised watermark"
        );

        applied.raise_to(1, 5);
        assert_eq!(applied.snapshot(), (3, 30), "raise_to never lowers either");
    }
}
