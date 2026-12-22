//! The documents a multi-term query matches on one segment (Issue #2041).
//!
//! The builder of the documents takes the doc ids of each matching term in turn.
//! While they are few it keeps them in a roaring set. Once the ids it was
//! given reach 1/128 of the segment's span of doc ids, it moves them into a
//! [`DocBitSet`], one bit for each doc id of the span, and sets the bits of
//! the later lists directly. Lucene's `DocIdSetBuilder` turns from sorted
//! buffers into a `FixedBitSet` at the same share of its documents.
//!
//! A bit set costs a bit for each doc id of the span, the gathered documents
//! or not, and makes adding a document and walking to the next one cheap: no
//! sort, no merge of sets, and no copy into a list for the matcher, which
//! walks the bits itself.

use roaring::{RoaringBitmap, RoaringTreemap};

use crate::lexical::reader::MatchingDocs;

/// A set of doc ids held as one bit for each doc id from a base on: bit `i`
/// of word `w` stands for doc id `base + 64 * w + i` (Issue #2041).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocBitSet {
    /// The doc id of the first bit.
    base: u64,
    /// The bits.
    words: Vec<u64>,
}

impl DocBitSet {
    /// An empty set with a bit for each of `span` doc ids from `base` on.
    fn with_span(base: u64, span: u64) -> Self {
        DocBitSet {
            base,
            words: vec![0; span.div_ceil(64) as usize],
        }
    }

    /// The position of `doc_id`'s bit: its word and its bit in the word,
    /// or `None` for a doc id outside the set's span.
    #[inline]
    fn position(&self, doc_id: u64) -> Option<(usize, u32)> {
        let bit = doc_id.checked_sub(self.base)?;
        let word = usize::try_from(bit >> 6).ok()?;
        (word < self.words.len()).then_some((word, (bit & 63) as u32))
    }

    /// A set of `ids` with a bit for each of `span` doc ids from `base` on.
    #[cfg(test)]
    pub(crate) fn from_ids(base: u64, span: u64, ids: impl IntoIterator<Item = u64>) -> Self {
        let mut set = DocBitSet::with_span(base, span);
        for id in ids {
            set.insert(id);
        }
        set
    }

    /// Add `doc_id`, which must be within the set's span.
    #[inline]
    pub(crate) fn insert(&mut self, doc_id: u64) {
        match self.position(doc_id) {
            Some((word, bit)) => self.words[word] |= 1 << bit,
            None => debug_assert!(false, "doc id {doc_id} is outside the set's span"),
        }
    }

    /// Take `doc_id` out, if it is within the set's span.
    #[inline]
    fn remove(&mut self, doc_id: u64) {
        if let Some((word, bit)) = self.position(doc_id) {
            self.words[word] &= !(1 << bit);
        }
    }

    /// Whether the set holds `doc_id`.
    pub fn contains(&self, doc_id: u64) -> bool {
        self.position(doc_id)
            .is_some_and(|(word, bit)| self.words[word] & (1 << bit) != 0)
    }

    /// The number of doc ids in the set.
    pub fn len(&self) -> u64 {
        self.words.iter().map(|w| u64::from(w.count_ones())).sum()
    }

    /// Whether the set holds no doc id.
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    /// The first doc id of the set at or after `doc_id`, or `None`.
    ///
    /// It scans the words from `doc_id`'s word on, so a long run of empty
    /// words costs one test each.
    #[inline]
    pub fn first_at_or_after(&self, doc_id: u64) -> Option<u64> {
        let (mut word, bit) = match self.position(doc_id) {
            Some(position) => position,
            // Before the span: its first doc id. After it: none.
            None if doc_id < self.base => (0, 0),
            None => return None,
        };
        let mut bits = *self.words.get(word)? & (!0u64 << bit);
        loop {
            if bits != 0 {
                return Some(self.base + ((word as u64) << 6) + u64::from(bits.trailing_zeros()));
            }
            word += 1;
            bits = *self.words.get(word)?;
        }
    }

    /// The doc ids of the set, ascending.
    pub fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        self.words.iter().enumerate().flat_map(move |(w, &word)| {
            let start = self.base + ((w as u64) << 6);
            std::iter::successors((word != 0).then_some(word), |&rest| {
                let rest = rest & (rest - 1);
                (rest != 0).then_some(rest)
            })
            .map(move |bits| start + u64::from(bits.trailing_zeros()))
        })
    }
}

/// Short lists' doc ids gathered before they are sorted into the roaring set.
const BATCH: usize = 1 << 16;

/// A list of this many doc ids or more goes into the roaring set on its own.
const LONG: usize = 1 << 10;

/// The builder turns to a bit set once the doc ids it was given reach the
/// segment's span of doc ids divided by this, as Lucene's `DocIdSetBuilder`
/// does at `maxDoc >>> 7`.
const DENSE_SHARE: u64 = 128;

/// Gathers the doc ids of the terms a multi-term query matches on one
/// segment, as a roaring set while they are few next to the segment's span
/// of doc ids, and as a [`DocBitSet`] once they reach 1/128 of it (Issue
/// #2041).
#[derive(Debug)]
pub(crate) struct MatchingDocsBuilder {
    /// The segment's smallest doc id.
    min_doc_id: u64,
    /// The number of doc ids from the segment's smallest to its largest.
    span: u64,
    /// The number of doc ids given at which the builder turns dense.
    dense_at: u64,
    /// The number of doc ids given while sparse, duplicates included.
    given: u64,
    /// The sparse set, but for `batch`.
    sparse: RoaringBitmap,
    /// Short lists' doc ids not yet in `sparse`.
    batch: Vec<u32>,
    /// The dense set, once the builder turned to it.
    dense: Option<DocBitSet>,
}

impl MatchingDocsBuilder {
    /// A builder for a segment of the doc ids `min_doc_id..=max_doc_id`.
    pub(crate) fn new(min_doc_id: u64, max_doc_id: u64) -> Self {
        let span = max_doc_id.saturating_sub(min_doc_id).saturating_add(1);
        MatchingDocsBuilder {
            min_doc_id,
            span,
            dense_at: (span / DENSE_SHARE).max(1),
            given: 0,
            sparse: RoaringBitmap::new(),
            batch: Vec::new(),
            dense: None,
        }
    }

    /// Add one term's doc ids, strictly ascending and within the segment's
    /// span (the posting list's checks refuse others before they get here).
    pub(crate) fn add_ascending(&mut self, ids: &[u32]) {
        if let Some(dense) = self.dense.as_mut() {
            for &id in ids {
                dense.insert(u64::from(id));
            }
            return;
        }
        if ids.len() >= LONG {
            self.sparse |= ascending_bitmap(ids);
        } else {
            self.batch.extend_from_slice(ids);
            if self.batch.len() >= BATCH {
                self.flush();
            }
        }
        self.given += ids.len() as u64;
        if self.given >= self.dense_at {
            self.turn_dense();
        }
    }

    /// Sort the batch into the sparse set.
    fn flush(&mut self) {
        self.batch.sort_unstable();
        self.batch.dedup();
        self.sparse |= ascending_bitmap(&self.batch);
        self.batch.clear();
    }

    /// Move the sparse set and the batch into a bit set over the span.
    fn turn_dense(&mut self) {
        let mut dense = DocBitSet::with_span(self.min_doc_id, self.span);
        for &id in &self.batch {
            dense.insert(u64::from(id));
        }
        for id in &self.sparse {
            dense.insert(u64::from(id));
        }
        self.batch = Vec::new();
        self.sparse = RoaringBitmap::new();
        self.dense = Some(dense);
    }

    /// The doc ids added, without `deleted`.
    pub(crate) fn build(mut self, deleted: Option<&RoaringTreemap>) -> MatchingDocs {
        if let Some(mut dense) = self.dense.take() {
            for id in deleted.into_iter().flatten() {
                dense.remove(id);
            }
            return MatchingDocs::Dense(dense);
        }
        self.flush();
        let docs = RoaringTreemap::from_bitmaps([(0, std::mem::take(&mut self.sparse))]);
        MatchingDocs::Sparse(match deleted {
            Some(deleted) => docs - deleted,
            None => docs,
        })
    }
}

/// The roaring set of `ids`, which must ascend strictly.
fn ascending_bitmap(ids: &[u32]) -> RoaringBitmap {
    RoaringBitmap::from_sorted_iter(ids.iter().copied()).unwrap_or_else(|_| {
        debug_assert!(false, "the ids must ascend strictly");
        ids.iter().copied().collect()
    })
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    use super::*;

    /// The documents of `lists` without `deleted`, as a plain set.
    fn plain(lists: &[Vec<u32>], deleted: &RoaringTreemap) -> RoaringTreemap {
        let mut docs: RoaringTreemap = lists.iter().flatten().map(|&id| u64::from(id)).collect();
        docs -= deleted;
        docs
    }

    /// Build from `lists` over `min..=max` and return the documents with
    /// whether they came back dense.
    fn build(
        min: u64,
        max: u64,
        lists: &[Vec<u32>],
        deleted: &RoaringTreemap,
    ) -> (RoaringTreemap, bool) {
        let mut builder = MatchingDocsBuilder::new(min, max);
        for list in lists {
            builder.add_ascending(list);
        }
        let docs = builder.build(Some(deleted));
        let dense = matches!(docs, MatchingDocs::Dense(_));
        (docs.into_treemap(), dense)
    }

    /// `count` ascending ids of `min..=max`, each kept with probability
    /// `count / span`.
    fn random_list(rng: &mut StdRng, min: u32, max: u32, count: u32) -> Vec<u32> {
        let span = max - min + 1;
        (min..=max)
            .filter(|_| rng.random_range(0..span) < count)
            .collect()
    }

    /// Issue #2041: the builder gives the documents of the lists without
    /// the deletions, sparse below 1/128 of the segment's span and dense
    /// from it on, whatever lists brought it there: short lists still in the
    /// batch, short lists already sorted into the set, long lists, and lists
    /// after it turned dense.
    #[test]
    fn the_builder_gives_the_lists_without_the_deletions() {
        let mut rng = StdRng::seed_from_u64(2041);
        // A segment of the ids 1000..=129_999: a span of 129,000 ids, so
        // the builder turns dense at 1,007 ids.
        let (min, max) = (1_000u32, 129_999u32);
        let dense_at = u64::from(max - min + 1) / 128;
        assert_eq!(dense_at, 1_007);
        let mut deleted: RoaringTreemap = (0..200)
            .map(|_| u64::from(rng.random_range(min..=max)))
            .collect();
        // The ends of the span, deleted and not.
        deleted.insert(u64::from(max));
        let ends = vec![min, max];

        let short = |rng: &mut StdRng| random_list(rng, min, max, 300);
        let cases: Vec<(&str, Vec<Vec<u32>>, bool)> = vec![
            ("no list", vec![], false),
            ("the ends only", vec![ends.clone()], false),
            (
                "one id short of dense",
                vec![(min..min + 1_006).collect()],
                false,
            ),
            (
                "dense by exactly the ids",
                vec![(min..min + 1_007).collect()],
                true,
            ),
            (
                "short lists in the batch, then a long one",
                vec![
                    ends.clone(),
                    short(&mut rng),
                    short(&mut rng),
                    (min..max).step_by(100).collect(),
                ],
                true,
            ),
            (
                "short lists past dense, then more after it",
                (0..12)
                    .map(|_| short(&mut rng))
                    .chain([ends.clone()])
                    .collect(),
                true,
            ),
            (
                "a long list alone",
                vec![random_list(&mut rng, min, max, 2_000), short(&mut rng)],
                true,
            ),
            (
                "duplicates count toward dense",
                vec![(min..min + 600).collect(), (min..min + 600).collect()],
                true,
            ),
        ];
        for (label, lists, dense) in cases {
            let expected = plain(&lists, &deleted);
            let (docs, was_dense) = build(u64::from(min), u64::from(max), &lists, &deleted);
            assert_eq!(was_dense, dense, "{label}");
            assert_eq!(docs, expected, "{label}");
        }
    }

    /// Issue #2041: the batch of short lists, flushed every 65,536 ids,
    /// keeps every id when it fills before the builder turns dense.
    #[test]
    fn a_full_batch_is_kept() {
        // A span of 2^24 ids turns dense at 131,072 ids: the batch fills
        // once before it.
        let (min, max) = (0u32, (1u32 << 24) - 1);
        let lists: Vec<Vec<u32>> = (0..100u32)
            .map(|t| (0..1_000u32).map(|i| i * 100 + t).collect())
            .collect();
        let none = RoaringTreemap::new();
        let (docs, dense) = build(u64::from(min), u64::from(max), &lists, &none);
        assert!(!dense);
        assert_eq!(docs, plain(&lists, &none));
    }

    /// Issue #2041: a bit set's walk, membership and count agree with a
    /// plain set, across word boundaries and with a base above 0.
    #[test]
    fn a_bit_set_walks_its_documents() {
        let base = 1_000u64;
        let ids = [
            1_000u64, 1_062, 1_063, 1_064, 1_065, 1_127, 1_128, 1_191, 1_255,
        ];
        let mut set = DocBitSet::with_span(base, 256);
        for &id in &ids {
            set.insert(id);
        }
        assert_eq!(set.iter().collect::<Vec<_>>(), ids);
        assert_eq!(set.len(), ids.len() as u64);
        assert!(!set.is_empty());
        for doc in 0..1_300 {
            assert_eq!(set.contains(doc), ids.contains(&doc), "{doc}");
            let next = ids.iter().copied().find(|&id| id >= doc);
            assert_eq!(set.first_at_or_after(doc), next, "{doc}");
        }
        assert_eq!(set.first_at_or_after(u64::MAX), None);

        set.remove(1_063);
        set.remove(5_000);
        assert!(!set.contains(1_063));
        assert_eq!(set.len(), ids.len() as u64 - 1);

        let empty = DocBitSet::with_span(base, 0);
        assert!(empty.is_empty());
        assert_eq!(empty.first_at_or_after(0), None);
        assert_eq!(empty.iter().count(), 0);
    }
}
