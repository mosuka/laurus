//! A filter's cached documents, read in place (Issue #2128).
//!
//! The filter cache keeps the documents a filter matches in the whole index as
//! one shared set (#764). [`FilterDocs`] is that set, or a segment's share of
//! it (Issue #1743), and its matcher reads the set where it is: a search holds
//! only its position in the set, so that what a cached filter costs follows
//! the documents the search looks at, not those the filter matches. Solr reads
//! a segment's part of a cached set in the same way.

use std::any::Any;
use std::fmt;
use std::sync::Arc;

use roaring::RoaringTreemap;

use crate::error::Result;
use crate::lexical::index::inverted::deleted_docs::DeletedDocs;
use crate::lexical::index::inverted::segment::{Membership, SegmentInfo};
use crate::lexical::query::matcher::{EmptyMatcher, Matcher};

/// The largest id a document can have: a matcher gives `u64::MAX` once it has
/// no document left.
const LAST_DOC_ID: u64 = u64::MAX - 1;

/// The documents of a filter's cached set, of the whole index or of a segment.
#[derive(Debug)]
pub(crate) struct FilterDocs {
    /// The cached set, which is of the whole index.
    docs: Arc<RoaringTreemap>,
    /// The first id to read.
    first: u64,
    /// The last id to read.
    last: u64,
    /// The ids the segment holds, when it does not hold every id between
    /// `first` and `last`.
    held: Option<Arc<RoaringTreemap>>,
    /// The segment's deletions. The set is of live documents, but an id that
    /// this segment holds deleted is in it when another segment holds it live.
    deleted: Option<Arc<DeletedDocs>>,
    /// How many documents there are, by which a conjunction chooses the clause
    /// that leads it, and a geo clause beside it whether to check them (Issue
    /// #1951).
    cost: u64,
    /// How many documents the index or the segment has, of which `cost` are
    /// the filter's.
    of: u64,
}

impl FilterDocs {
    /// Every document of `docs`, in an index of `of` documents.
    pub(crate) fn new(docs: Arc<RoaringTreemap>, of: u64) -> Self {
        FilterDocs {
            cost: docs.len(),
            of,
            docs,
            first: 0,
            last: LAST_DOC_ID,
            held: None,
            deleted: None,
        }
    }

    /// The documents of `docs` that the segment of `info` holds live: those
    /// `membership` holds and `deleted` does not.
    ///
    /// # Arguments
    ///
    /// * `docs` - The cached set of the whole index.
    /// * `info` - The segment's range of ids and number of documents.
    /// * `membership` - Which ids of the range the segment holds.
    /// * `deleted` - The segment's deletions, if it has any.
    /// * `count` - How many documents that gives.
    ///
    /// # Returns
    ///
    /// The segment's documents, or `None` when the ids it holds are unknown.
    pub(crate) fn of_segment(
        docs: Arc<RoaringTreemap>,
        info: &SegmentInfo,
        membership: &Membership,
        deleted: Option<Arc<DeletedDocs>>,
        count: u64,
    ) -> Option<Self> {
        let held = match membership {
            Membership::Empty | Membership::Range => None,
            Membership::Set(ids) => Some(Arc::clone(ids)),
            Membership::Unknown => return None,
        };
        Some(FilterDocs {
            docs,
            first: info.min_doc_id,
            last: info.max_doc_id.min(LAST_DOC_ID),
            held,
            deleted,
            cost: count,
            of: info.doc_count,
        })
    }

    /// How many documents there are.
    pub(crate) fn cost(&self) -> u64 {
        self.cost
    }

    /// How many documents the index or the segment has.
    pub(crate) fn of(&self) -> u64 {
        self.of
    }

    /// A matcher of the documents, on the first of them.
    pub(crate) fn matcher(self) -> Box<dyn Matcher> {
        // As in most segments for a filter of the newest documents: they are
        // not looked for among the ids.
        if self.cost == 0 {
            return Box::new(EmptyMatcher::new());
        }
        Box::new(self.into_matcher())
    }

    /// [`Self::matcher`] as the type it is, for a caller that has seen that
    /// there are documents.
    pub(crate) fn into_matcher(self) -> FilterDocsMatcher {
        let mut matcher = FilterDocsMatcher {
            docs: SharedIds::new(self.docs, self.first),
            last: self.last,
            held: self.held.map(SharedRuns::new),
            deleted: self.deleted,
            cost: self.cost,
        };
        matcher.settle();
        matcher
    }
}

/// The matcher of a [`FilterDocs`]: membership only.
#[derive(Debug)]
pub(crate) struct FilterDocsMatcher {
    /// The cached set, on the current document.
    docs: SharedIds,
    /// The last id to read, below `u64::MAX`.
    last: u64,
    /// The ids the segment holds, when it does not hold every id of its range.
    held: Option<SharedRuns>,
    /// The segment's deletions.
    deleted: Option<Arc<DeletedDocs>>,
    /// See [`FilterDocs::cost`].
    cost: u64,
}

impl FilterDocsMatcher {
    /// Move from the set's current id on to the first that is a document of
    /// the segment, and tell whether there is one. In a segment without gaps
    /// or deletions, every id up to `last` is.
    #[inline]
    fn settle(&mut self) -> bool {
        if self.docs.id <= self.last && self.held.is_none() && self.deleted.is_none() {
            return true;
        }
        self.settle_past_missing()
    }

    /// [`Self::settle`] where the current id may be past `last`, in a gap or
    /// deleted. Kept out of line: inlined, it slows the callers down that read
    /// a set without either.
    ///
    /// Where the segment does not hold the id, the set moves on to the next
    /// that it holds: each of the two sets moves past what the other lacks, so
    /// that neither a large filter over a small segment that is spread over
    /// the index nor a small filter over a large one is read id by id.
    #[inline(never)]
    fn settle_past_missing(&mut self) -> bool {
        loop {
            let id = self.docs.id;
            if id > self.last {
                self.docs.id = u64::MAX;
                return false;
            }
            if let Some(held) = &mut self.held {
                let next_held = held.seek(id);
                if next_held > id {
                    // Most often the next id is past a short gap.
                    self.docs.advance();
                    self.docs.seek(next_held);
                    continue;
                }
            }
            if self
                .deleted
                .as_ref()
                .is_some_and(|deleted| deleted.contains(id))
            {
                self.docs.advance();
                continue;
            }
            return true;
        }
    }
}

impl Matcher for FilterDocsMatcher {
    fn doc_id(&self) -> u64 {
        self.docs.id
    }

    fn next(&mut self) -> Result<bool> {
        self.docs.advance();
        Ok(self.settle())
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        self.docs.seek(target);
        Ok(self.settle())
    }

    fn cost(&self) -> u64 {
        self.cost
    }

    fn is_exhausted(&self) -> bool {
        self.docs.id == u64::MAX
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A position in a shared set of ids, which it keeps alive.
struct SharedIds {
    /// The current id, or `u64::MAX` when there is none left.
    id: u64,
    /// The ids after the current one. It borrows from the set in `_set`, not
    /// for `'static` as its type says, so it must not leave this type, nor
    /// outlive `_set`: it is before it, as fields are dropped in their order.
    rest: roaring::treemap::Iter<'static>,
    /// How many ids were read, for the tests that a set is not read id by id.
    #[cfg(test)]
    read: usize,
    /// The set that `rest` reads.
    _set: Arc<RoaringTreemap>,
}

impl SharedIds {
    /// The first id of `set` at or after `start`.
    fn new(set: Arc<RoaringTreemap>, start: u64) -> Self {
        // SAFETY: the set is in the allocation of the `Arc` that the new value
        // keeps for as long as `rest`, and which does not move with it.
        // Nothing writes to the set meanwhile: an `Arc` gives a mutable
        // reference to what it holds only when it is the only one, and this
        // type gives out neither its `Arc` nor `rest`.
        let ids: &'static RoaringTreemap = unsafe { &*Arc::as_ptr(&set) };
        let mut rest = ids.iter();
        if start > 0 {
            rest.advance_to(start);
        }
        let mut shared = SharedIds {
            id: 0,
            rest,
            #[cfg(test)]
            read: 0,
            _set: set,
        };
        shared.advance();
        shared
    }

    /// Move to the next id.
    #[inline]
    fn advance(&mut self) {
        #[cfg(test)]
        {
            self.read += 1;
        }
        self.id = self.rest.next().unwrap_or(u64::MAX);
    }

    /// Move to the first id at or after `target`, unless the current one is,
    /// and return it, or `u64::MAX` when there is none.
    #[inline]
    fn seek(&mut self, target: u64) -> u64 {
        if self.id < target {
            self.rest.advance_to(target);
            self.advance();
        }
        self.id
    }
}

impl fmt::Debug for SharedIds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedIds")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

/// A position in a shared set of ids that follows its runs of consecutive ids,
/// for the ids a segment holds: a segment that holds other than every id of its
/// range mostly holds runs of them, and within a run no id is looked up.
struct SharedRuns {
    /// The first id of the current run at or after the id last sought, or
    /// `u64::MAX` when there is none left.
    first: u64,
    /// The last id of the current run.
    last: u64,
    /// The upper 32 bits of the ids that `rest` gives, which it leaves out.
    high: u64,
    /// The ids after the current run in its bitmap. As `bitmaps`, it borrows
    /// from the set in `_set`, as [`SharedIds::rest`] does.
    rest: Option<roaring::bitmap::Iter<'static>>,
    /// The bitmaps after the one of `rest`.
    bitmaps: roaring::treemap::BitmapIter<'static>,
    /// How many runs were read, for the tests that a set is not read id by id.
    #[cfg(test)]
    read: usize,
    /// The set that `rest` and `bitmaps` read.
    _set: Arc<RoaringTreemap>,
}

impl SharedRuns {
    /// The first run of `set`.
    fn new(set: Arc<RoaringTreemap>) -> Self {
        // SAFETY: as in `SharedIds::new`: the new value keeps the `Arc` for as
        // long as `rest` and `bitmaps`, and gives out none of the three.
        let ids: &'static RoaringTreemap = unsafe { &*Arc::as_ptr(&set) };
        let mut shared = SharedRuns {
            first: 0,
            last: 0,
            high: 0,
            rest: None,
            bitmaps: ids.bitmaps(),
            #[cfg(test)]
            read: 0,
            _set: set,
        };
        shared.seek_past_run(0);
        shared
    }

    /// The first id at or after `target`, or `u64::MAX` when there is none.
    /// `target` is not less than in the call before.
    #[inline]
    fn seek(&mut self, target: u64) -> u64 {
        if target > self.last {
            self.seek_past_run(target);
        }
        self.first.max(target)
    }

    /// Move to the first run that is after the current one and has an id at or
    /// after `target`, from that id on.
    fn seek_past_run(&mut self, target: u64) {
        #[cfg(test)]
        {
            self.read += 1;
        }
        loop {
            if let Some(rest) = &mut self.rest
                && target <= self.high | u64::from(u32::MAX)
            {
                if target > self.high {
                    rest.advance_to((target - self.high) as u32);
                }
                if let Some(run) = rest.next_range() {
                    self.first = self.high | u64::from(*run.start());
                    self.last = self.high | u64::from(*run.end());
                    return;
                }
            }
            let Some((high, ids)) = self.bitmaps.next() else {
                (self.first, self.last) = (u64::MAX, u64::MAX);
                return;
            };
            self.high = u64::from(high) << 32;
            self.rest = Some(ids.iter());
        }
    }
}

impl fmt::Debug for SharedRuns {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedRuns")
            .field("first", &self.first)
            .field("last", &self.last)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::lexical::query::matcher::PreComputedMatcher;

    /// Where the ids of a treemap's second bitmap start.
    const FAR: u64 = 1 << 32;

    /// A segment of `doc_count` documents in `[first, last]`.
    fn segment(first: u64, last: u64, doc_count: u64) -> SegmentInfo {
        SegmentInfo {
            segment_id: "segment_000000".into(),
            doc_count,
            min_doc_id: first,
            max_doc_id: last,
            generation: 1,
            has_deletions: false,
            deleted_count: None,
            shard_id: 0,
        }
    }

    /// The ids of `range` of which about `percent` in 100 are kept.
    fn some_of(rng: &mut StdRng, range: std::ops::Range<u64>, percent: u32) -> RoaringTreemap {
        range
            .filter(|_| rng.random_range(0..100) < percent)
            .collect()
    }

    /// Sets of each form that a container has, with ids at the ends of
    /// containers and past 32 bits.
    fn shapes(rng: &mut StdRng) -> Vec<(&'static str, RoaringTreemap)> {
        let mut runs: RoaringTreemap = (60_000..140_000).filter(|id| id % 200 < 100).collect();
        assert!(runs.optimize(), "the runs are compressed");
        vec![
            ("nothing", RoaringTreemap::new()),
            ("sparse", some_of(rng, 0..140_000, 1)),
            ("dense", some_of(rng, 0..140_000, 60)),
            ("consecutive", (60_000..140_000).collect()),
            ("runs", runs),
            (
                "the ends of containers",
                [0, 65_535, 65_536, 131_071, 131_072, FAR - 1, FAR]
                    .into_iter()
                    .collect(),
            ),
            (
                "past 32 bits",
                [7, FAR - 2, FAR + 3, FAR + 70_000, 5 * FAR + 1, LAST_DOC_ID]
                    .into_iter()
                    .collect(),
            ),
        ]
    }

    /// The matcher moves as one over a list of the same documents does, for
    /// the whole set and for segments that hold every id of their range, a
    /// part of them, few of them or runs of them, with and without deletions.
    #[test]
    fn the_matcher_moves_as_a_list_of_the_documents_does() {
        let mut rng = StdRng::seed_from_u64(2128);
        let ranges = [
            (0, 139_999),
            (65_535, 65_536),
            (65_536, 131_071),
            (70_000, 70_000),
            (100_000, 100_300),
            (FAR - 3, FAR + 3),
            (FAR + 1, u64::MAX),
        ];
        let mut found = 0;
        for (shape, docs) in shapes(&mut rng) {
            let docs = Arc::new(docs);
            let mut cases = vec![(
                "the whole set".to_string(),
                FilterDocs::new(Arc::clone(&docs), docs.len()),
                docs.iter().collect::<Vec<u64>>(),
            )];
            for (first, last) in ranges {
                // Of a wide range, the ids that the sets above are among.
                let ids: Vec<u64> = if last - first < 200_000 {
                    (first..=last).collect()
                } else {
                    docs.iter().filter(|&id| id >= first).collect()
                };
                let every = |rng: &mut StdRng, percent: u32| -> RoaringTreemap {
                    let some = ids.iter().filter(|_| rng.random_range(0..100) < percent);
                    // A segment records its first and its last document.
                    some.copied().chain([first, last]).collect()
                };
                let held = [
                    ("every id", None),
                    ("half", Some(every(&mut rng, 50))),
                    ("few", Some(every(&mut rng, 1))),
                    (
                        "runs",
                        Some(
                            ids.iter()
                                .copied()
                                .filter(|id| id / 1_000 % 3 == 0)
                                .chain([first, last])
                                .collect(),
                        ),
                    ),
                ];
                for (what, held) in held {
                    for deleted in [0, 10, 100] {
                        let live = |id: &u64| {
                            (first..=last).contains(id)
                                && held.as_ref().is_none_or(|held| held.contains(*id))
                        };
                        let gone = every(&mut rng, deleted);
                        let gone = (deleted > 0).then_some(gone);
                        let expected: Vec<u64> = docs
                            .iter()
                            .filter(live)
                            .filter(|&id| !gone.as_ref().is_some_and(|gone| gone.contains(id)))
                            .collect();
                        let count = held.as_ref().map_or(last - first + 1, |held| held.len());
                        let membership = match &held {
                            None => Membership::Range,
                            Some(held) => Membership::Set(Arc::new(held.clone())),
                        };
                        // By the ids above: a range past them has no bits.
                        let some = ids.len() as u64;
                        let gone = gone.map(|gone| DeletedDocs::new(gone, first, last, some));
                        cases.push((
                            format!("[{first}, {last}], {what}, {deleted}% deleted"),
                            FilterDocs::of_segment(
                                Arc::clone(&docs),
                                &segment(first, last, count),
                                &membership,
                                gone.map(Arc::new),
                                expected.len() as u64,
                            )
                            .unwrap(),
                            expected,
                        ));
                    }
                }
            }
            for (case, docs, expected) in cases {
                let case = format!("{shape}: {case}");
                found += expected.len();
                let near = expected.clone();
                let mut list = PreComputedMatcher::new(expected);
                let mut matcher = docs.matcher();
                assert_eq!(matcher.cost(), list.cost(), "{case}");
                for step in 0..200 {
                    let what = format!("{case}: step {step}");
                    assert_eq!(matcher.doc_id(), list.doc_id(), "{what}");
                    assert_eq!(matcher.is_exhausted(), list.is_exhausted(), "{what}");
                    let at = list.doc_id();
                    let target = match rng.random_range(0..10) {
                        0..5 => None,
                        5 => Some(at),
                        6 => Some(at.saturating_sub(rng.random_range(0..100))),
                        7 => Some(at.saturating_add(rng.random_range(0..3_000))),
                        8 => Some((at | 0xffff).saturating_add(rng.random_range(0..2))),
                        _ if near.is_empty() || rng.random_range(0..10) > 0 => {
                            Some(at.saturating_add(1))
                        }
                        _ => Some(near[rng.random_range(0..near.len())]),
                    };
                    let (moved, wanted) = match target {
                        None => (matcher.next().unwrap(), list.next().unwrap()),
                        Some(to) => (matcher.skip_to(to).unwrap(), list.skip_to(to).unwrap()),
                    };
                    assert_eq!(moved, wanted, "{what}: to {target:?}");
                }
                matcher.skip_to(u64::MAX).unwrap();
                assert!(matcher.is_exhausted(), "{case}: past the last document");
                assert!(!matcher.next().unwrap(), "{case}: after the end");
            }
        }
        assert!(found > 1_000_000, "{found} documents in all the cases");
    }

    /// A segment whose ids are unknown has no documents to give, and an empty
    /// one has none, whatever its range says.
    #[test]
    fn a_segment_without_known_ids_or_documents() {
        let docs: Arc<RoaringTreemap> = Arc::new((0..100).collect());
        let of = |membership: Membership| {
            FilterDocs::of_segment(Arc::clone(&docs), &segment(0, 0, 0), &membership, None, 0)
        };
        assert!(of(Membership::Unknown).is_none());
        let empty = of(Membership::Empty).unwrap().matcher();
        assert!(empty.is_exhausted());
        assert_eq!((empty.doc_id(), empty.cost()), (u64::MAX, 0));
        // Nor are the sets read where they have nothing in common.
        assert!(empty.as_any().is::<EmptyMatcher>());
    }

    /// The matcher keeps the set it reads: here nothing else does.
    #[test]
    fn the_matcher_keeps_its_sets() {
        let docs: RoaringTreemap = (0..50).chain(FAR..FAR + 50).collect();
        let held: RoaringTreemap = (0..FAR + 100).step_by(FAR as usize / 4).collect();
        let info = segment(0, held.max().unwrap(), held.len());
        let membership = Membership::Set(Arc::new(held));
        let docs = FilterDocs::of_segment(Arc::new(docs), &info, &membership, None, 2).unwrap();
        drop(membership);
        let mut matchers = vec![docs.matcher()];
        matchers.push(FilterDocs::new(Arc::new((3..6).collect()), 6).matcher());
        let read = |matcher: &mut Box<dyn Matcher>| {
            let mut ids = vec![matcher.doc_id()];
            while matcher.next().unwrap() {
                ids.push(matcher.doc_id());
            }
            ids
        };
        let ids: Vec<Vec<u64>> = matchers.iter_mut().map(read).collect();
        assert_eq!(ids, [vec![0, FAR], vec![3, 4, 5]]);
    }

    /// Where a segment holds few of a large set's ids, or a small set has few
    /// of the segment's, each moves past what the other lacks, not over it id
    /// by id. Nor are the ids of a segment read one by one where it holds runs
    /// of them, also in the documents that both have.
    #[test]
    fn neither_set_is_read_id_by_id_past_the_other() {
        let all: RoaringTreemap = (0..200_000).collect();
        let few: RoaringTreemap = (0..200_000).step_by(20_000).collect();
        // Every id of the first half, and the last one.
        let first_half: RoaringTreemap = (0..100_000).chain([199_999]).collect();
        let second_half: RoaringTreemap = (100_000..200_000).collect();
        // Runs of 1,000 ids, in one of four segments that have such.
        let quarter: RoaringTreemap = (0..200_000).filter(|id| id / 1_000 % 4 == 0).collect();
        for (what, docs, held, most) in [
            ("a small segment", &all, &few, (35, 11)),
            ("a small set", &few, &all, (25, 2)),
            ("different halves", &second_half, &first_half, (10, 3)),
            ("runs", &all, &quarter, (51_000, 51)),
        ] {
            let info = segment(0, held.max().unwrap(), held.len());
            let membership = Membership::Set(Arc::new(held.clone()));
            let count = docs.intersection_len(held);
            let mut matcher =
                FilterDocs::of_segment(Arc::new(docs.clone()), &info, &membership, None, count)
                    .unwrap()
                    .matcher();
            let mut ids = Vec::new();
            while !matcher.is_exhausted() {
                ids.push(matcher.doc_id());
                matcher.next().unwrap();
            }
            assert_eq!(ids, (docs & held).iter().collect::<Vec<_>>(), "{what}");
            let matcher: &FilterDocsMatcher = matcher.as_any().downcast_ref().unwrap();
            let read = (matcher.docs.read, matcher.held.as_ref().unwrap().read);
            assert!(
                read.0 <= most.0 && read.1 <= most.1,
                "{what}: {read:?} read, {most:?} at most"
            );
        }
    }
}
