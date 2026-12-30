//! The segment readers an index keeps between the readers it builds (Issue
//! #1423).
//!
//! The index builds a new reader after every commit. A segment the commit
//! did not touch would otherwise be opened again, and everything it loads
//! on first use — above all its term dictionary — read again, so the first
//! search or `_id` lookup after a commit grew with the whole index.
//! [`SegmentReaderCache`] keeps the segment readers of the last reader built
//! and hands each to the next one:
//!
//! - A segment whose metadata and deletions are unchanged keeps its reader,
//!   posting cache included.
//! - A segment that only gained deletions gets a new reader over the same
//!   [`SegmentCore`](super::reader::SegmentCore), so it reads only its
//!   `.delmap`.
//! - A segment the cache does not hold is opened.
//!
//! The posting caches of the segments share one budget (Issue #2105), so each
//! build sets the part of every one of its readers anew, those kept included.
//!
//! A reader built earlier keeps the segment readers it was built with, so it
//! still sees exactly its own snapshot.
//!
//! A segment reader opens its files only when it first needs a part, so a
//! reader built before a merge may read the files of a segment the merge
//! replaced. Its term dictionary also keeps `.dict` mapped for as long as it
//! lives, when `FileStorage` maps the file (Issue #550). The files of a
//! replaced segment therefore stay until no reader and no term dictionary
//! can read them any more (Issue #1680): each segment the cache opens gets a
//! [`SegmentLease`], shared by every core of that segment and by every term
//! dictionary such a core reads in place, and
//! [`SegmentReaderCache::retire`] marks the lease retired.
//!
//! Dropping the last reader of a retired segment deletes nothing (Issue
//! #1848): its lease only records the segment as released, and the index's
//! writer side, which holds the writer lock, deletes the files of the
//! released segments with [`SegmentReaderCache::delete_released`]. The last
//! reader can be a search's searcher, and a search should not pay for the
//! deletion. A segment still released when the process stops is removed by
//! the next open's orphan sweep, which deletes every segment the manifest
//! does not list.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock, Weak};

use ahash::{AHashMap, AHashSet};
use parking_lot::Mutex;

use crate::error::Result;
use crate::lexical::index::inverted::reader::SegmentReader;
use crate::lexical::index::inverted::segment::{SegmentInfo, SegmentKey};
use crate::storage::Storage;

/// A segment reader as the readers of an index share it.
pub(crate) type SharedSegmentReader = Arc<RwLock<SegmentReader>>;

/// The ids of the retired segments no reader holds any more, whose files the
/// writer's side deletes (Issue #1848). Its lock is the cache's second one,
/// always taken after the state lock when both are held, and held only to
/// push an id or take them all: it guards plain ids, so no lease is dropped
/// under it.
type Released = Mutex<Vec<String>>;

/// Delete every file of the segments `segment_ids`: the files whose name,
/// up to its first `.`, is one of them, which covers a compound container,
/// every loose part and a segment's `.delmap`.
///
/// The storage is listed once, however many segments there are (Issue
/// #1848): a listing per segment read the whole directory again for each
/// one. A file that cannot be deleted does not stop the others.
///
/// # Errors
///
/// Returns the error of the listing, or the first error from deleting a
/// file.
pub(crate) fn delete_files_of_segments(
    storage: &dyn Storage,
    segment_ids: &[String],
) -> Result<()> {
    if segment_ids.is_empty() {
        return Ok(());
    }
    let segments: AHashSet<&str> = segment_ids.iter().map(String::as_str).collect();
    let mut first_error = None;
    for file in storage.list_files()? {
        let stem = file.split('.').next().unwrap_or_default();
        if segments.contains(stem)
            && let Err(e) = storage.delete_file(&file)
        {
            first_error.get_or_insert(e);
        }
    }
    first_error.map_or(Ok(()), Err)
}

/// The claim the readers of one segment hold on its files (Issue #1680).
///
/// Every [`SegmentCore`](super::reader::SegmentCore) the cache opens for a
/// segment holds the segment's lease, and so does every term dictionary such
/// a core reads in place from its `.dict` (Issue #550). Once a merge or a
/// field rewrite has replaced the segment, [`SegmentReaderCache::retire`]
/// marks the lease retired, and dropping the last core or dictionary holding
/// it records the segment as released, for the writer's side to delete its
/// files (Issue #1848).
#[derive(Debug)]
pub(crate) struct SegmentLease {
    segment_id: String,
    /// The cache's released segments. Weak, so that a lease outliving its
    /// cache records nothing; the next open's orphan sweep removes the
    /// files then.
    released: Weak<Released>,
    retired: AtomicBool,
}

impl SegmentLease {
    fn new(segment_id: &str, released: &Arc<Released>) -> Self {
        Self {
            segment_id: segment_id.to_string(),
            released: Arc::downgrade(released),
            retired: AtomicBool::new(false),
        }
    }
}

impl Drop for SegmentLease {
    /// Record the segment as released if it was retired, and nothing else:
    /// no storage I/O (Issue #1848). It takes only the released segments'
    /// lock, never the cache's state lock, since it can run inside
    /// [`SegmentReaderCache::build`] or [`SegmentReaderCache::retire`] with
    /// that lock held.
    fn drop(&mut self) {
        if !*self.retired.get_mut() {
            return;
        }
        if let Some(released) = self.released.upgrade() {
            released.lock().push(std::mem::take(&mut self.segment_id));
        }
    }
}

/// What the cache's lock guards.
#[derive(Debug, Default)]
struct CacheState {
    /// The segment readers of the last reader built, by segment.
    readers: AHashMap<SegmentKey, SharedSegmentReader>,

    /// The lease of every segment a core may still hold, by segment id. A
    /// retire removes the replaced segments' entries; an entry whose lease
    /// is gone otherwise (after `clear()`, or a field rewrite whose manifest
    /// sync failed) is pruned by the next retire, not by every build, which
    /// would cost a pass over the map per build.
    leases: AHashMap<String, Weak<SegmentLease>>,
}

/// The segment readers of the last reader an index built, by segment.
///
/// Owned by the [`InvertedIndex`](super::InvertedIndex) and used only by its
/// `reader()`. It holds the segments of the last snapshot only: each build
/// replaces them, and the index drops the segments a merge removed as soon as
/// it publishes the merge. It also keeps the leases of the segments its
/// readers opened (see [`SegmentLease`]), and the retired segments no reader
/// holds any more, until the index's writer side deletes their files with
/// [`Self::delete_released`].
#[derive(Debug, Default)]
pub(crate) struct SegmentReaderCache {
    state: Mutex<CacheState>,
    released: Arc<Released>,
}

impl SegmentReaderCache {
    /// The segments of a snapshot and a reader for each, keeping exactly
    /// these readers for the next build.
    ///
    /// `snapshot` is called with the cache locked, so builds take their
    /// snapshots in the order they replace the cache: a build of an older
    /// snapshot can never overwrite the readers of a newer one. A merge
    /// retires the segments it replaced under the same lock, so a build that
    /// listed them has opened their leases by then.
    ///
    /// # Arguments
    ///
    /// * `snapshot` - Lists the segments of the snapshot to read.
    /// * `open` - The reader of a segment, given the one the cache holds for
    ///   it, if any, and a function returning the segment's lease, for a
    ///   reader over a new core.
    /// * `ready` - Called with the segments and their readers once all are
    ///   there, with the cache still locked, to set what depends on all of
    ///   them. The readers kept from an earlier build are in use by its
    ///   searches.
    ///
    /// # Returns
    ///
    /// The segments, in the order `snapshot` listed them, and their readers.
    ///
    /// # Errors
    ///
    /// Returns what `snapshot` or `open` returns. The cache then keeps the
    /// readers it held.
    pub(crate) fn build(
        &self,
        snapshot: impl FnOnce() -> Result<Vec<SegmentInfo>>,
        mut open: impl FnMut(
            &SegmentInfo,
            Option<&SharedSegmentReader>,
            &mut dyn FnMut() -> Arc<SegmentLease>,
        ) -> Result<SharedSegmentReader>,
        ready: impl FnOnce(&[SegmentInfo], &[SharedSegmentReader]),
    ) -> Result<(Vec<SegmentInfo>, Vec<SharedSegmentReader>)> {
        let mut state = self.state.lock();
        let segments = snapshot()?;
        #[cfg(test)]
        test_hooks::run_after_snapshot();
        let CacheState { readers, leases } = &mut *state;
        let mut kept = AHashMap::with_capacity(segments.len());
        let mut opened = Vec::with_capacity(segments.len());
        for info in &segments {
            let key = SegmentKey::of(info);
            let mut lease = || lease_of(leases, &info.segment_id, &self.released);
            let reader = open(info, readers.get(&key), &mut lease)?;
            kept.insert(key, Arc::clone(&reader));
            opened.push(reader);
        }
        *readers = kept;
        ready(&segments, &opened);
        Ok((segments, opened))
    }

    /// Drop the readers of segments not in `segments`, such as the ones a
    /// merge has just replaced, so their parts are freed once no reader uses
    /// them.
    pub(crate) fn retain(&self, segments: &[SegmentInfo]) {
        let live: AHashSet<SegmentKey> = segments.iter().map(SegmentKey::of).collect();
        self.state
            .lock()
            .readers
            .retain(|key, _| live.contains(key));
    }

    /// Drop the readers of segments not in `live`, as [`Self::retain`]
    /// does, and retire the segments `replaced`, which a merge or a field
    /// rewrite has replaced in the published manifest (Issue #1680).
    ///
    /// A replaced segment that some reader can still read keeps its files
    /// until the last such reader is dropped, which records it as released
    /// (Issue #1848). A replaced segment no reader can read is recorded as
    /// released before this returns. Either way, [`Self::delete_released`]
    /// deletes the files.
    pub(crate) fn retire(&self, live: &[SegmentInfo], replaced: &[String]) {
        let live: AHashSet<SegmentKey> = live.iter().map(SegmentKey::of).collect();
        let mut held = Vec::new();
        let mut unread = Vec::new();
        {
            let mut state = match self.state.try_lock() {
                Some(state) => state,
                None => {
                    #[cfg(test)]
                    test_hooks::run_when_retire_waits();
                    self.state.lock()
                }
            };
            state.readers.retain(|key, _| live.contains(key));
            for segment_id in replaced {
                match state
                    .leases
                    .remove(segment_id)
                    .and_then(|lease| lease.upgrade())
                {
                    Some(lease) => {
                        lease.retired.store(true, Ordering::Release);
                        held.push(lease);
                    }
                    None => unread.push(segment_id.clone()),
                }
            }
            state.leases.retain(|_, lease| lease.strong_count() > 0);
        }
        self.released.lock().extend(unread);
        // A lease only this call still held records its segment here.
        drop(held);
    }

    /// Delete the files of the segments released since the last call: the
    /// retired segments no reader holds any more (Issue #1848).
    ///
    /// For the index's writer side, under the writer lock, so that a search
    /// that drops the last reader of a replaced segment pays nothing for its
    /// deletion. With nothing released it does no I/O. Otherwise it lists
    /// the storage once for them all. A failure is logged, and whatever is
    /// left goes at the next open's orphan sweep, as for a segment still
    /// released when the process stops.
    ///
    /// # Arguments
    ///
    /// * `storage` - The index's storage, holding the segments' files.
    pub(crate) fn delete_released(&self, storage: &dyn Storage) {
        let released = std::mem::take(&mut *self.released.lock());
        // With nothing released, this lists nothing.
        if let Err(e) = delete_files_of_segments(storage, &released) {
            log::warn!(
                "cannot delete every file of the segments {}, replaced by a merge or a field \
                 rewrite and read by no reader any more: {e}; what is left goes at the next \
                 open's orphan sweep",
                released.join(", ")
            );
        }
    }

    /// The segments released and not deleted yet, for tests.
    #[cfg(test)]
    pub(crate) fn released(&self) -> Vec<String> {
        self.released.lock().clone()
    }

    /// Drop every reader. The leases stay, so a merge that publishes later
    /// still finds the segments readers built before may read.
    pub(crate) fn clear(&self) {
        self.state.lock().readers.clear();
    }

    /// The number of segments the cache holds a reader for.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.state.lock().readers.len()
    }
}

/// The live lease of `segment_id` in `leases`, or a new one registered there,
/// recording into `released` once retired and dropped.
fn lease_of(
    leases: &mut AHashMap<String, Weak<SegmentLease>>,
    segment_id: &str,
    released: &Arc<Released>,
) -> Arc<SegmentLease> {
    if let Some(lease) = leases.get(segment_id).and_then(Weak::upgrade) {
        return lease;
    }
    let lease = Arc::new(SegmentLease::new(segment_id, released));
    leases.insert(segment_id.to_string(), Arc::downgrade(&lease));
    lease
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What depends on all the segments is set before another build can
    /// begin, so a build of an older snapshot cannot set it last (Issue
    /// #2105).
    #[test]
    fn readers_are_made_ready_with_the_cache_locked() {
        let cache = SegmentReaderCache::default();
        let mut called = false;
        let ready = |_: &[SegmentInfo], _: &[SharedSegmentReader]| {
            called = true;
            assert!(cache.state.try_lock().is_none(), "the cache is locked");
        };
        cache
            .build(|| Ok(Vec::new()), |_, _, _| unreachable!(), ready)
            .unwrap();
        assert!(called);
    }
}

/// Points where a test can act in the middle of a reader build or a retire
/// on the same thread (Issue #1680). Each hook runs once, in the next build
/// or retire that reaches its point.
#[cfg(test)]
pub(crate) mod test_hooks {
    use std::cell::RefCell;

    type Hook = Box<dyn FnOnce()>;

    thread_local! {
        static AFTER_SNAPSHOT: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static WHEN_RETIRE_WAITS: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static AFTER_MERGE: RefCell<Option<Hook>> = const { RefCell::new(None) };
    }

    fn run(slot: &'static std::thread::LocalKey<RefCell<Option<Hook>>>) {
        let hook = slot.with(|slot| slot.borrow_mut().take());
        if let Some(hook) = hook {
            hook();
        }
    }

    /// Run `hook` in the next build on this thread, right after it has
    /// listed the segments and before it opens them, with the cache locked.
    pub(crate) fn set_after_snapshot(hook: impl FnOnce() + 'static) {
        AFTER_SNAPSHOT.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    pub(super) fn run_after_snapshot() {
        run(&AFTER_SNAPSHOT);
    }

    /// Run `hook` when a retire on this thread has to wait for the cache's
    /// lock, before it waits.
    pub(crate) fn set_when_retire_waits(hook: impl FnOnce() + 'static) {
        WHEN_RETIRE_WAITS.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    pub(super) fn run_when_retire_waits() {
        run(&WHEN_RETIRE_WAITS);
    }

    /// Run `hook` when the next merge on this thread has published and
    /// retired the segments it replaced, and deleted the files of those no
    /// reader holds.
    pub(crate) fn set_after_merge(hook: impl FnOnce() + 'static) {
        AFTER_MERGE.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    pub(crate) fn run_after_merge() {
        run(&AFTER_MERGE);
    }
}
