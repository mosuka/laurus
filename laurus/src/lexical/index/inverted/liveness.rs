//! Which doc ids a committed inverted index holds live, for the document
//! store's merges to drop the others (Issue #1798).
//!
//! A snapshot copies, per segment, its range, what it holds and its deleted
//! documents, all of which a segment reader fixes for its life, except a
//! doc-id set that cannot be read when the snapshot is taken: the snapshot
//! then takes the segment's ids as unknown, which keeps more documents
//! (Issue #1909). It holds no segment reader, so it keeps no replaced
//! segment's files (Issue #1680).

use std::sync::Arc;

use crate::lexical::index::inverted::deleted_docs::DeletedDocs;
use crate::lexical::index::inverted::segment::Membership;
use crate::store::document::DocLiveness;

/// What one segment holds live: [`LexicalLiveness`]'s part of it.
#[derive(Debug, Clone)]
pub(crate) struct SegmentLiveness {
    /// The segment's smallest doc id.
    pub(crate) min_doc_id: u64,
    /// The segment's largest doc id.
    pub(crate) max_doc_id: u64,
    /// Which ids of the range the segment holds.
    pub(crate) membership: Membership,
    /// The segment's deleted documents; `None` when it has none.
    pub(crate) deleted: Option<Arc<DeletedDocs>>,
}

impl SegmentLiveness {
    /// Whether the segment may hold `doc_id` live: it covers the id, does
    /// not know it lacks it, and has not marked it deleted. A segment of
    /// unknown membership is taken to hold every id of its range.
    fn may_hold_live(&self, doc_id: u64) -> bool {
        doc_id >= self.min_doc_id
            && doc_id <= self.max_doc_id
            && self.membership.holds(doc_id) != Some(false)
            && !self
                .deleted
                .as_ref()
                .is_some_and(|deleted| deleted.contains(doc_id))
    }

    /// How many ids of `[start, end]` [`Self::may_hold_live`] accepts,
    /// counted without listing them.
    fn live_count(&self, start: u64, end: u64) -> u64 {
        let low = start.max(self.min_doc_id);
        let high = end.min(self.max_doc_id);
        if low > high {
            return 0;
        }
        let deleted = self.deleted.as_deref().map(DeletedDocs::ids);
        match &self.membership {
            Membership::Empty => 0,
            Membership::Set(ids) => {
                let held = ids.range_cardinality(low..=high);
                // Only the deletions of ids the segment holds count: a
                // segment can carry a bit for an id it does not hold.
                let marked = deleted.map_or(0, |deleted| {
                    let mut marked = deleted.iter();
                    marked.advance_to(low);
                    marked
                        .take_while(|&doc_id| doc_id <= high)
                        .filter(|&doc_id| ids.contains(doc_id))
                        .count() as u64
                });
                held - marked
            }
            Membership::Range | Membership::Unknown => {
                let width = (high - low).saturating_add(1);
                width.saturating_sub(
                    deleted.map_or(0, |deleted| deleted.range_cardinality(low..=high)),
                )
            }
        }
    }
}

/// Which doc ids a committed inverted index holds live (Issue #1798).
///
/// A doc id may be live while some segment that covers it may hold it and
/// has not marked it deleted. Every other id is dead: deleted in each
/// segment that holds it, or held by none, which is what a merge leaves of
/// an id it dropped as deleted. The aggregate
/// [`LexicalIndexReader::is_deleted`](crate::lexical::reader::LexicalIndexReader::is_deleted)
/// cannot tell the second case: it answers `false` for an id no segment
/// covers.
#[derive(Debug)]
pub(crate) struct LexicalLiveness {
    /// The segments, by ascending smallest doc id.
    segments: Vec<SegmentLiveness>,
}

impl LexicalLiveness {
    /// The liveness of an index whose segments are `segments`.
    pub(crate) fn new(mut segments: Vec<SegmentLiveness>) -> Self {
        segments.sort_by_key(|segment| segment.min_doc_id);
        Self { segments }
    }

    /// Whether a document whose id is below `id` may be live (Issue #1890),
    /// by [`DocLiveness::live_upper_bound`] over `[0, id)`: it counts no
    /// fewer than there are, so `false` means none is.
    pub(crate) fn may_hold_live_below(&self, id: u64) -> bool {
        id > 0 && self.live_upper_bound(0, id - 1) > 0
    }
}

impl DocLiveness for LexicalLiveness {
    fn may_be_live(&self, doc_id: u64) -> bool {
        // Ranges overlap, so every segment starting at or below the id is
        // asked.
        let starting = self
            .segments
            .partition_point(|segment| segment.min_doc_id <= doc_id);
        self.segments[..starting]
            .iter()
            .any(|segment| segment.may_hold_live(doc_id))
    }

    fn live_upper_bound(&self, start: u64, end: u64) -> u64 {
        // An id several segments hold live counts once per segment, so the
        // sum is a bound and not a count.
        self.segments
            .iter()
            .map(|segment| segment.live_count(start, end))
            .fold(0, u64::saturating_add)
    }
}

#[cfg(test)]
mod tests {
    use roaring::RoaringTreemap;

    use super::*;

    fn segment(
        min_doc_id: u64,
        max_doc_id: u64,
        membership: Membership,
        deleted: &[u64],
    ) -> SegmentLiveness {
        let held = match &membership {
            Membership::Set(ids) => ids.len(),
            Membership::Empty => 0,
            _ => max_doc_id - min_doc_id + 1,
        };
        SegmentLiveness {
            min_doc_id,
            max_doc_id,
            membership,
            deleted: (!deleted.is_empty()).then(|| {
                Arc::new(DeletedDocs::new(
                    deleted.iter().copied().collect(),
                    min_doc_id,
                    max_doc_id,
                    held,
                ))
            }),
        }
    }

    fn set(ids: &[u64]) -> Membership {
        Membership::Set(Arc::new(ids.iter().copied().collect::<RoaringTreemap>()))
    }

    /// The ids of `[start, end]` that `liveness` says may be live.
    fn live(liveness: &LexicalLiveness, start: u64, end: u64) -> Vec<u64> {
        (start..=end)
            .filter(|&id| liveness.may_be_live(id))
            .collect()
    }

    #[test]
    fn an_id_live_in_one_segment_is_live_though_another_deleted_it() {
        // Document 5 was committed twice (a replay), and one copy deleted.
        let liveness = LexicalLiveness::new(vec![
            segment(1, 5, Membership::Range, &[5]),
            segment(5, 6, Membership::Range, &[]),
        ]);
        assert_eq!(live(&liveness, 1, 7), vec![1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn an_id_no_segment_holds_is_dead() {
        // A merge of segments 1..=4 and 7..=8 dropped 5 and 6 as deleted,
        // and its range spans them.
        let liveness = LexicalLiveness::new(vec![segment(1, 8, set(&[1, 2, 3, 4, 7, 8]), &[])]);
        assert_eq!(live(&liveness, 0, 9), vec![1, 2, 3, 4, 7, 8]);
        assert_eq!(liveness.live_upper_bound(0, 9), 6);
        assert_eq!(liveness.live_upper_bound(5, 6), 0);
    }

    #[test]
    fn a_deleted_id_is_dead() {
        let liveness = LexicalLiveness::new(vec![segment(1, 4, Membership::Range, &[2, 3])]);
        assert_eq!(live(&liveness, 1, 4), vec![1, 4]);
        assert_eq!(liveness.live_upper_bound(1, 4), 2);
        assert_eq!(liveness.live_upper_bound(2, 3), 0);
    }

    #[test]
    fn a_segment_of_unknown_membership_holds_its_whole_range() {
        let liveness = LexicalLiveness::new(vec![segment(1, 4, Membership::Unknown, &[3])]);
        assert_eq!(live(&liveness, 0, 5), vec![1, 2, 4]);
        assert_eq!(liveness.live_upper_bound(0, 5), 3);
    }

    #[test]
    fn a_bit_for_an_id_a_segment_does_not_hold_counts_for_nothing() {
        // The bit on 2 is stray: the segment holds 1, 3 and 4 only.
        let liveness = LexicalLiveness::new(vec![segment(1, 4, set(&[1, 3, 4]), &[2, 4])]);
        assert_eq!(live(&liveness, 1, 4), vec![1, 3]);
        assert_eq!(liveness.live_upper_bound(1, 4), 2);
    }

    #[test]
    fn an_empty_segment_holds_nothing() {
        let liveness = LexicalLiveness::new(vec![segment(1, 4, Membership::Empty, &[])]);
        assert!(live(&liveness, 0, 5).is_empty());
        assert_eq!(liveness.live_upper_bound(0, 5), 0);
    }

    #[test]
    fn the_bound_counts_an_id_once_per_segment_holding_it_live() {
        let liveness = LexicalLiveness::new(vec![
            segment(1, 4, Membership::Range, &[]),
            segment(3, 6, Membership::Range, &[]),
        ]);
        assert_eq!(live(&liveness, 1, 6).len(), 6);
        assert_eq!(liveness.live_upper_bound(1, 6), 8);
        assert_eq!(liveness.live_upper_bound(5, 6), 2);
    }

    /// Issue #1890: `may_hold_live_below(id)` is whether some id below `id`
    /// may be live, by [`DocLiveness::may_be_live`] id by id: over ranges
    /// with deletions, a set with a gap and a deleted member, a segment all
    /// deleted and one of unknown membership.
    #[test]
    fn may_hold_live_below_is_whether_an_id_below_may_be_live() {
        let all: Vec<u64> = (30..=39).collect();
        let layouts = [
            vec![
                segment(0, 9, Membership::Range, &[0, 1, 2]),
                segment(10, 19, set(&[12, 15]), &[12]),
                segment(30, 39, Membership::Range, &all),
                segment(40, 49, Membership::Unknown, &[]),
            ],
            vec![
                segment(0, 9, Membership::Range, &(0..=9).collect::<Vec<_>>()),
                segment(10, 19, set(&[12, 15]), &[12]),
            ],
            vec![segment(30, 39, Membership::Range, &all)],
            vec![],
        ];
        let mut wrong = Vec::new();
        for (n, segments) in layouts.into_iter().enumerate() {
            let liveness = LexicalLiveness::new(segments);
            for id in 0..=55 {
                let expected = (0..id).any(|below| liveness.may_be_live(below));
                if liveness.may_hold_live_below(id) != expected {
                    wrong.push(format!("layout {n}, id {id}: expected {expected}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }
}
