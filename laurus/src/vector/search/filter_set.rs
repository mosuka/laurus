//! Allow-set for filter-aware vector search (Issue
//! [#739](https://github.com/mosuka/laurus/issues/739)).
//!
//! The searchers of the vector indexes need two things of the set of
//! documents that a filter matches: whether it holds a document, for the
//! filter-aware graph walk (#645) and the inline Flat / IVF filters (#740),
//! and how many documents of a segment it holds, to choose how to search the
//! segment (#2123). [`FilterSet`] gives both, over a [`RoaringTreemap`].
//!
//! The bitmap is behind an [`Arc`], so that a filtered search through the
//! engine shares the one that the lexical filter cache has built (#578 /
//! #764 / #2128) instead of copying it. Doc ids are the global `u64` space
//! shared by the lexical and vector sides, so it needs no translation.

use std::ops::RangeInclusive;
use std::sync::Arc;

use roaring::RoaringTreemap;

/// The set of document ids a filter matches. See the module docs.
#[derive(Debug, Clone)]
pub struct FilterSet {
    doc_ids: Arc<RoaringTreemap>,
}

impl FilterSet {
    /// Returns `true` if `id` is in the allow-set.
    pub fn contains(&self, id: u64) -> bool {
        self.doc_ids.contains(id)
    }

    /// Number of documents in the allow-set.
    pub fn len(&self) -> u64 {
        self.doc_ids.len()
    }

    /// Returns `true` if the allow-set is empty.
    pub fn is_empty(&self) -> bool {
        self.doc_ids.is_empty()
    }

    /// Number of documents in the allow-set whose ids are in `range`
    /// (Issue #2123).
    ///
    /// With the range of a segment
    /// ([`VectorIndexReader::doc_id_range`](crate::vector::reader::VectorIndexReader::doc_id_range)),
    /// this is the most documents that a search of the segment can return.
    /// It does not go through the documents one by one.
    pub fn count_in(&self, range: RangeInclusive<u64>) -> u64 {
        self.doc_ids.range_cardinality(range)
    }

    /// The documents in the allow-set whose ids are in `range`, in
    /// ascending order (Issue #2123).
    pub fn iter_in(&self, range: RangeInclusive<u64>) -> impl Iterator<Item = u64> + '_ {
        let (first, last) = range.into_inner();
        let mut doc_ids = self.doc_ids.iter();
        doc_ids.advance_to(first);
        doc_ids.take_while(move |&doc_id| doc_id <= last)
    }

    /// Wrap an already-built [`RoaringTreemap`] (e.g. from the lexical filter
    /// cache) without copying the set.
    pub fn from_bitmap(bitmap: Arc<RoaringTreemap>) -> Self {
        Self { doc_ids: bitmap }
    }

    /// Build a [`FilterSet`] from a raw id list. Used for the external
    /// `allowed_ids: Vec<u64>` path; the engine prefers
    /// [`from_bitmap`](Self::from_bitmap) to share the cached set.
    ///
    /// # Arguments
    ///
    /// * `ids` - The allowed document ids (order/duplicates are irrelevant).
    pub fn from_doc_ids(ids: &[u64]) -> Self {
        Self::from_bitmap(Arc::new(ids.iter().copied().collect()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn membership() {
        let shared = Arc::new([1u64, 5, 9].into_iter().collect());
        for set in [
            FilterSet::from_doc_ids(&[9, 1, 5, 5]),
            FilterSet::from_bitmap(shared),
        ] {
            assert!(set.contains(5));
            assert!(!set.contains(6));
            assert_eq!(set.len(), 3);
            assert!(!set.is_empty());
        }
        assert!(FilterSet::from_doc_ids(&[]).is_empty());
    }

    /// Issue #2123: counting and iterating within a range give what looking
    /// at each document gives, also where the range starts or ends between
    /// two documents, and across the 32-bit halves that the treemap splits
    /// the ids into.
    #[test]
    fn a_range_holds_the_documents_between_its_ends() {
        const HIGH: u64 = 1 << 32;
        let mut ids: Vec<u64> = (0..2_000).map(|i| i * 3).collect();
        ids.extend((HIGH - 5)..(HIGH + 5));
        ids.extend([3 * HIGH, 3 * HIGH + 70_000, u64::MAX]);
        let set = FilterSet::from_doc_ids(&ids);

        let ends = [
            0,
            1,
            3,
            2_999,
            5_997,
            5_998,
            HIGH - 6,
            HIGH - 1,
            HIGH,
            HIGH + 4,
            2 * HIGH,
            3 * HIGH,
            3 * HIGH + 70_001,
            u64::MAX,
        ];
        for first in ends {
            for last in ends {
                let range = first..=last;
                let expected: Vec<u64> = ids
                    .iter()
                    .copied()
                    .filter(|doc_id| range.contains(doc_id))
                    .collect();
                let found: Vec<u64> = set.iter_in(range.clone()).collect();
                assert_eq!(found, expected, "{range:?}");
                let count = set.count_in(range.clone());
                assert_eq!(count, expected.len() as u64, "{range:?}");
            }
        }
    }
}
