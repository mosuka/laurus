//! Reader-independent lifecycle state shared by a segmented vector index.
//!
//! [`SegmentedCore`] owns the parts of a segment-per-commit index that do
//! not depend on how a segment is read: the segment manifest, the
//! index-level logical-deletion bitmap (`{name}.delmap`), the
//! pending/published WAL checkpoint, and the publish step of a merge. Flat,
//! HNSW, IVF and MultiVector all build on it.
//!
//! This type never touches segment readers. MultiVector hands
//! [`SegmentedCore::bitmap`] to each snapshot, which consults it at lookup
//! time. Flat, HNSW and IVF attach the bitmap to each cached segment reader
//! instead, through
//! [`SegmentedReaderCache::sealed_readers_newest_first`], which uses
//! [`SegmentedCore::bitmap_epoch`] to drop readers loaded before the bitmap
//! was created.
//!
//! [`SegmentedReaderCache::sealed_readers_newest_first`]: crate::vector::index::segment::reader_cache::SegmentedReaderCache::sealed_readers_newest_first

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::{Mutex, RwLock};

use crate::error::{LaurusError, Result};
use crate::maintenance::deletion::DeletionBitmap;
use crate::storage::Storage;
use crate::storage::structured::{StructReader, StructWriter};
use crate::vector::index::segment::manager::{ManagedSegmentInfo, MergeCandidate, SegmentManager};
use crate::vector::writer::VectorIndexWriterConfig;

/// Deletion and WAL-checkpoint state of one segmented index.
#[derive(Debug)]
pub(crate) struct SegmentedCore {
    /// Index name; the prefix of the deletion bitmap file.
    name: String,

    /// Storage backend shared with the segment manager.
    storage: Arc<dyn Storage>,

    /// Segment registry (atomic manifest).
    manager: Arc<SegmentManager>,

    /// Index-level logical-deletion bitmap. `None` means "not loaded yet, or
    /// no deletions"; it is loaded lazily from `{name}.delmap`.
    deletion: RwLock<Option<Arc<DeletionBitmap>>>,

    /// Number of times a new, empty bitmap was created or the bitmap was
    /// replaced. Bumped under the `deletion` write lock, so a caller that
    /// reads the epoch and then the bitmap sees a bitmap at least as new as
    /// the epoch.
    bitmap_epoch: AtomicU64,

    /// The [`Self::bitmap_epoch`] and the bitmap's `version` when the bitmap
    /// was last written to `{name}.delmap`, so a write of a bitmap that has
    /// not changed since is skipped (Issue #1810). `None` until the first
    /// write. Both are read before the write begins, so a change made while
    /// it runs makes the next write happen.
    written: Mutex<Option<(u64, u64)>>,

    /// Highest WAL sequence number applied to this index but not yet
    /// published to the manifest. [`Self::publish_commit`] publishes it once
    /// every covered mutation is durable.
    pending_wal_seq: AtomicU64,
}

impl SegmentedCore {
    /// Create the state for the index `name` over an opened segment manager.
    pub(crate) fn new(name: &str, storage: Arc<dyn Storage>, manager: Arc<SegmentManager>) -> Self {
        Self {
            name: name.to_string(),
            storage,
            manager,
            deletion: RwLock::new(None),
            bitmap_epoch: AtomicU64::new(0),
            written: Mutex::new(None),
            pending_wal_seq: AtomicU64::new(0),
        }
    }

    /// The storage backend.
    pub(crate) fn storage(&self) -> &Arc<dyn Storage> {
        &self.storage
    }

    /// The segment manager.
    pub(crate) fn manager(&self) -> &Arc<SegmentManager> {
        &self.manager
    }

    /// When the buffer of a writer of this index counts as full (Issue #630):
    /// at the default limits, or at fewer vectors where a full tier of such
    /// buffers would not fit in one merged segment. The merge policy would
    /// skip that tier, and a commit would leave each buffer as a segment that
    /// every search reads. Counted in the unit the manifest counts in.
    pub(crate) fn buffer_limits(&self) -> VectorIndexWriterConfig {
        let mut limits = VectorIndexWriterConfig::default();
        let share = usize::try_from(self.manager.tier_share()).unwrap_or(usize::MAX);
        limits.max_buffered_vectors = limits.max_buffered_vectors.min(share);
        #[cfg(test)]
        let limits = test_hooks::limits(limits);
        limits
    }

    fn delmap_file_name(&self) -> String {
        format!("{}.delmap", self.name)
    }

    /// Fill an empty `slot` (the content of `deletion`, write-locked by the
    /// caller) from `{name}.delmap`, or with a new, empty bitmap when
    /// `create_if_missing` is set and there is no file.
    fn load_into(
        &self,
        slot: &mut Option<Arc<DeletionBitmap>>,
        create_if_missing: bool,
    ) -> Result<()> {
        if slot.is_some() {
            return Ok(());
        }

        let file = self.delmap_file_name();
        // A bitmap that cannot be checked is an error, rather than none:
        // deleted vectors would be found again, and the next delete's
        // bitmap would replace the file (Issue #1907).
        if self.storage.try_file_exists(&file)? {
            let input = self.storage.open_input(&file)?;
            let mut reader = StructReader::new(input)?;
            *slot = Some(Arc::new(DeletionBitmap::read_from_storage(&mut reader)?));
        } else if create_if_missing {
            *slot = Some(Arc::new(DeletionBitmap::new(
                self.name.clone(),
                0,
                u64::MAX - 1,
            )));
            self.bitmap_epoch.fetch_add(1, Ordering::Release);
        }
        Ok(())
    }

    /// Load the deletion bitmap, creating an empty one when
    /// `create_if_missing` is set and none exists yet.
    fn load_or_get_bitmap(&self, create_if_missing: bool) -> Result<Option<Arc<DeletionBitmap>>> {
        if let Some(bitmap) = self.deletion.read().as_ref() {
            return Ok(Some(bitmap.clone()));
        }

        let mut guard = self.deletion.write();
        self.load_into(&mut guard, create_if_missing)?;
        Ok(guard.clone())
    }

    /// Apply `change` to the deletion bitmap while holding the `deletion`
    /// lock, loading the bitmap first, or creating it when
    /// `create_if_missing` is set (Issue #1518).
    ///
    /// [`Self::forget_deletions`] replaces the bitmap under the write lock.
    /// A change made through a clone of the old `Arc` after the lock was
    /// released would land on the replaced bitmap and be lost.
    ///
    /// # Returns
    ///
    /// `None`, without calling `change`, when there is no bitmap and
    /// `create_if_missing` is not set.
    fn change_bitmap<T>(
        &self,
        create_if_missing: bool,
        change: impl FnOnce(&DeletionBitmap) -> Result<T>,
    ) -> Result<Option<T>> {
        {
            let guard = self.deletion.read();
            if let Some(bitmap) = guard.as_ref() {
                return change(bitmap).map(Some);
            }
        }

        let mut guard = self.deletion.write();
        self.load_into(&mut guard, create_if_missing)?;
        guard.as_deref().map(change).transpose()
    }

    /// The current deletion bitmap, if any document was ever deleted.
    pub(crate) fn bitmap(&self) -> Result<Option<Arc<DeletionBitmap>>> {
        self.load_or_get_bitmap(false)
    }

    /// How many times a new, empty deletion bitmap has been created or the
    /// bitmap has been replaced.
    ///
    /// A reader that attached [`Self::bitmap`] while it was `None` misses
    /// every later deletion, and one that attached a bitmap
    /// [`Self::forget_deletions`] has since replaced misses every deletion
    /// made after that; comparing epochs tells its cache to drop it. Loading
    /// `{name}.delmap` does not bump the epoch: a reader build reads the
    /// bitmap first, so no reader is cached without a bitmap that is already
    /// on storage.
    pub(crate) fn bitmap_epoch(&self) -> u64 {
        self.bitmap_epoch.load(Ordering::Acquire)
    }

    /// Whether `doc_id` is logically deleted.
    #[cfg(test)]
    pub(crate) fn is_deleted(&self, doc_id: u64) -> Result<bool> {
        Ok(self
            .bitmap()?
            .is_some_and(|bitmap| bitmap.is_deleted(doc_id)))
    }

    /// Logically delete `doc_id` in every sealed segment.
    ///
    /// Every put through the engine calls this with a fresh internal id (the
    /// upsert's delete-before-add in `VectorStore::write_vectors`), so it is
    /// on the put hot path and must not do per-segment work (#1411).
    ///
    /// # Returns
    ///
    /// `true` when the document was not already marked deleted.
    pub(crate) fn mark_deleted(&self, doc_id: u64) -> Result<bool> {
        self.change_bitmap(true, |bitmap| bitmap.delete_document(doc_id))?
            .ok_or_else(|| LaurusError::internal("deletion bitmap unexpectedly missing"))
    }

    /// Clear the deletion marks of re-added documents.
    ///
    /// An upsert first marks the document deleted (hiding its sealed
    /// copies), then re-adds it; the new copy must not be hidden by its own
    /// delete once its segment seals. Stale copies in older segments are
    /// masked by newest-segment-wins lookups and collapsed by merges.
    pub(crate) fn unmark_deleted(&self, doc_ids: impl IntoIterator<Item = u64>) -> Result<()> {
        self.change_bitmap(false, |bitmap| {
            for doc_id in doc_ids {
                bitmap.undelete_document(doc_id)?;
            }
            Ok(())
        })?;
        Ok(())
    }

    /// Number of logically deleted documents.
    pub(crate) fn deleted_count(&self) -> Result<u64> {
        Ok(self
            .bitmap()?
            .map_or(0, |bitmap| bitmap.deleted_count.load(Ordering::Relaxed)))
    }

    /// A frozen copy of the deletion bitmap, for a merge to filter with
    /// (Issue #1518); `None` when there is no bitmap.
    ///
    /// A soft delete takes no writer lock, so it can mark a document while a
    /// merge runs. With the copy, the documents the merge drops are exactly
    /// the ones the copy marks, which [`Self::forget_deletions`] can then
    /// forget after a full merge. A document deleted while the merge runs is
    /// kept, and stays marked.
    pub(crate) fn deletion_snapshot(&self) -> Result<Option<Arc<DeletionBitmap>>> {
        Ok(self.bitmap()?.map(|bitmap| Arc::new(bitmap.snapshot())))
    }

    /// Forget the deletions a full merge physically removed (Issue #1518).
    ///
    /// `reclaimed` is the [`Self::deletion_snapshot`] the merge filtered
    /// with. Once the merged segment has replaced every segment, no copy of a
    /// document it marks is left. Under the `deletion` write lock, the bitmap
    /// is replaced by one with only the marks made since, or by `None` when
    /// there are none, and `{name}.delmap` is rewritten or removed to match
    /// before the lock is released, so neither a reopen nor a lazy load
    /// brings the reclaimed marks back. The WAL checkpoint is not published.
    ///
    /// The bitmap is replaced rather than edited: readers and searchers built
    /// before the merge hold it, and their source segments still hold the
    /// reclaimed documents. The replacement moves [`Self::bitmap_epoch`], so
    /// the reader cache drops readers that hold the old bitmap.
    ///
    /// The caller must not seal a segment or re-add a document while the
    /// merge runs, or a copy of a reclaimed document could outlive it.
    /// `VectorStore` holds its writer lock across both.
    ///
    /// # Errors
    ///
    /// Returns an error if writing or removing `{name}.delmap` fails; the
    /// bitmap is then left as it was.
    pub(crate) fn forget_deletions(&self, reclaimed: Option<&DeletionBitmap>) -> Result<()> {
        let Some(reclaimed) = reclaimed else {
            return Ok(());
        };
        let mut guard = self.deletion.write();
        let remaining = match guard.as_ref() {
            Some(bitmap) => bitmap.difference(reclaimed),
            None => return Ok(()),
        };
        self.write_delmap(&remaining)?;
        *guard = (remaining.deleted_count.load(Ordering::Relaxed) > 0).then(|| Arc::new(remaining));
        self.bitmap_epoch.fetch_add(1, Ordering::Release);
        *self.written.lock() = guard
            .as_ref()
            .map(|bitmap| (self.bitmap_epoch(), bitmap.version.load(Ordering::Acquire)));
        Ok(())
    }

    /// Write `bitmap` to `{name}.delmap`, or remove the file when `bitmap`
    /// marks nothing.
    fn write_delmap(&self, bitmap: &DeletionBitmap) -> Result<()> {
        let file = self.delmap_file_name();
        if bitmap.deleted_count.load(Ordering::Relaxed) > 0 {
            let tmp = format!("{file}.tmp");
            let output = self.storage.create_output(&tmp)?;
            let mut writer = StructWriter::new(output);
            bitmap.write_to_storage(&mut writer)?;
            writer.close()?;
            self.storage.rename_file(&tmp, &file)?;
        } else if self.storage.try_file_exists(&file)? {
            // An upsert can clear every mark; a stale delmap would then
            // hide the committed re-add on reopen.
            self.storage.delete_file(&file)?;
        }
        Ok(())
    }

    /// Write the deletion bitmap to `{name}.delmap` without publishing the
    /// pending WAL checkpoint (Issue #1527).
    ///
    /// Writes nothing when the bitmap was never loaded: `{name}.delmap`, if
    /// any, already holds every mark. Writes nothing either when the bitmap
    /// has not changed since it was last written (Issue #1810), so the
    /// persist that follows a commit which wrote it does not write it again.
    /// Removes the file when the bitmap marks nothing.
    ///
    /// # Errors
    ///
    /// Returns an error if writing or removing `{name}.delmap` fails.
    pub(crate) fn write_deletions(&self) -> Result<()> {
        let guard = self.deletion.read();
        let Some(bitmap) = guard.as_ref() else {
            return Ok(());
        };
        // Read before the write: a change made while it runs, which the
        // written file may lack, then makes the next call write again.
        let state = (self.bitmap_epoch(), bitmap.version.load(Ordering::Acquire));
        let mut written = self.written.lock();
        if *written != Some(state) {
            self.write_delmap(bitmap)?;
            *written = Some(state);
        }
        Ok(())
    }

    /// Publish a commit of this index (Issue #1810): write the deletion
    /// bitmap, then save the manifest once, registering `sealed`, the
    /// segments the commit sealed, oldest first, and publishing `checkpoint`
    /// as the WAL checkpoint when it is above the published one. Nothing is
    /// saved when there is neither.
    ///
    /// The caller reads `checkpoint` from [`Self::pending_wal_seq`] before
    /// it writes the last sealed segment, so every record up to it is in one
    /// of those segments, in the bitmap written here, or in a segment
    /// already registered. The save's first sync makes the segments and the
    /// bitmap durable before the manifest names the segments and publishes
    /// the checkpoint. The published checkpoint changes only once the save
    /// succeeds in full.
    ///
    /// # Errors
    ///
    /// Returns an error if writing the bitmap or saving the manifest fails;
    /// the in-memory segment list and the published checkpoint are then
    /// unchanged.
    pub(crate) fn publish_commit(
        &self,
        sealed: Vec<ManagedSegmentInfo>,
        checkpoint: u64,
    ) -> Result<()> {
        self.write_deletions()?;
        let publish = checkpoint > self.manager.last_wal_seq();
        if sealed.is_empty() && !publish {
            return Ok(());
        }
        self.manager
            .publish_commit(sealed, publish.then_some(checkpoint))
    }

    /// Persist the deletion bitmap, then publish the pending WAL checkpoint.
    ///
    /// The last vector step of the store's commit sequence. An index whose
    /// commit sealed a segment has already published both with it, through
    /// [`Self::publish_commit`]: this then saves nothing, and writes the
    /// bitmap only if a delete changed it since. For an index that sealed
    /// nothing, every record up to the pending sequence number, read before
    /// the bitmap is written, is on storage once the bitmap is, so the
    /// checkpoint is published.
    pub(crate) fn persist_deletions(&self) -> Result<()> {
        self.publish_commit(Vec::new(), self.pending_wal_seq())
    }

    /// The highest WAL sequence number applied to this index, published or
    /// not.
    pub(crate) fn pending_wal_seq(&self) -> u64 {
        self.pending_wal_seq.load(Ordering::Acquire)
    }

    /// The published WAL checkpoint. Recovery skips records at or below it,
    /// so it only ever reflects state that is already on storage.
    pub(crate) fn last_wal_seq(&self) -> u64 {
        self.manager.last_wal_seq()
    }

    /// Record `seq` as applied but not yet durable.
    pub(crate) fn set_pending_wal_seq(&self, seq: u64) {
        self.pending_wal_seq.fetch_max(seq, Ordering::Release);
    }

    /// Discard the pending checkpoint after its mutations were rolled back
    /// or dropped, so their WAL records stay replayable.
    pub(crate) fn rollback_pending_wal_seq(&self) {
        self.pending_wal_seq
            .store(self.manager.last_wal_seq(), Ordering::Release);
    }

    /// Deleted documents divided by the documents counted in the manifest
    /// (`0.0` when the manifest is empty).
    ///
    /// The manifest counts stale same-id copies once per segment until a
    /// merge collapses them, so the ratio slightly under-estimates.
    pub(crate) fn deletion_ratio(&self) -> Result<f64> {
        let total = self.manager.total_vectors();
        if total == 0 {
            return Ok(0.0);
        }
        Ok(self.deleted_count()? as f64 / total as f64)
    }

    /// Whether the deletion ratio has reached `threshold`.
    ///
    /// `false` when nothing is deleted or the manifest is empty, whatever
    /// the threshold (a non-positive threshold does not compact an empty
    /// index).
    pub(crate) fn needs_compaction(&self, threshold: f64) -> Result<bool> {
        let deleted = self.deleted_count()?;
        if deleted == 0 {
            return Ok(false);
        }
        let total = self.manager.total_vectors();
        if total == 0 {
            return Ok(false);
        }
        Ok(deleted as f64 / total as f64 >= threshold)
    }

    /// Merge `segments` into new segments and publish them in the manifest,
    /// in one save.
    ///
    /// `merge` receives `deletions` (the [`Self::deletion_snapshot`] the
    /// merge filters with), the source segments and a function that
    /// allocates a segment id, writes the merged segments, and returns their
    /// infos. The source segments are then replaced by them, and their files
    /// deleted or kept as `source_files` says (see
    /// [`SegmentManager::apply_merge`] and
    /// [`SegmentManager::publish_merge`]).
    ///
    /// # Returns
    ///
    /// The ids of the replaced source segments, so the caller can drop any
    /// state it cached for them, and the error of the manifest sync that
    /// failed after the merge was published, if it failed (Issue #1542).
    ///
    /// # Errors
    ///
    /// Returns an error if the merge failed before it was published. What
    /// `merge` wrote is then deleted, so that a full disk gets the space back
    /// before a commit tries the merge again.
    pub(crate) fn merge_segments(
        &self,
        segments: Vec<ManagedSegmentInfo>,
        deletions: Option<Arc<DeletionBitmap>>,
        source_files: SourceFiles,
        merge: impl FnOnce(
            Option<Arc<DeletionBitmap>>,
            Vec<ManagedSegmentInfo>,
            &mut dyn FnMut() -> String,
        ) -> Result<Vec<ManagedSegmentInfo>>,
    ) -> Result<(Vec<String>, Option<LaurusError>)> {
        let mut new_ids = Vec::new();
        let merged = merge(deletions, segments.clone(), &mut || {
            let id = self.manager.generate_segment_id();
            new_ids.push(id.clone());
            id
        })
        .inspect_err(|_| {
            for id in &new_ids {
                self.manager.delete_unregistered_files(id);
            }
        })?;

        let source_ids = segments.iter().map(|s| s.segment_id.clone()).collect();
        let candidate = MergeCandidate {
            total_vectors: segments.iter().map(|s| s.vector_count).sum(),
            total_size: segments.iter().map(|s| s.size_bytes).sum(),
            segments,
        };
        let sync_error = match source_files {
            SourceFiles::Delete => self.manager.apply_merge(candidate, merged)?,
            SourceFiles::Keep => self.manager.publish_merge(candidate, merged)?,
        };
        Ok((source_ids, sync_error))
    }
}

/// What a merge does with the files of the segments it replaced (Issue
/// #1543).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SourceFiles {
    /// Delete them once the merge is published and its manifest synced
    /// ([`SegmentManager::apply_merge`]).
    Delete,
    /// Keep them, for the caller to delete once nothing that listed them
    /// can still load them ([`SegmentManager::publish_merge`]).
    Keep,
}

/// The segments a writer wrote out since the last commit, because its buffer
/// was full, and which no manifest names yet (Issue #630).
///
/// No reader sees them, and a crash leaves their files as orphans that the
/// next open deletes while the WAL brings their documents back. The next
/// commit registers all of them in one manifest save, in the order they were
/// written, so a later copy of a document wins over an earlier one.
#[derive(Debug, Default)]
pub(crate) struct WrittenSegments {
    /// In the order they were written.
    segments: Vec<ManagedSegmentInfo>,
    /// Above every document id in `segments`.
    next_vector_id: u64,
    /// Whether a commit failed to register its segments. The save may have
    /// published the manifest all the same, and only failed to sync it, so
    /// the files it named must stay.
    registration_failed: bool,
}

impl WrittenSegments {
    /// Whether there is nothing to register.
    pub(crate) fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    /// The segments, in the order they were written.
    pub(crate) fn segments(&self) -> &[ManagedSegmentInfo] {
        &self.segments
    }

    /// The sum of the segments' counts, in the unit the manifest counts in.
    pub(crate) fn vector_count(&self) -> u64 {
        self.segments.iter().map(|s| s.vector_count).sum()
    }

    /// An id above every document in the segments; `0` when there are none.
    pub(crate) fn next_vector_id(&self) -> u64 {
        self.next_vector_id
    }

    /// Add `segment`, whose files are written, and whose documents' ids are
    /// all below `next_vector_id`.
    pub(crate) fn push(&mut self, segment: ManagedSegmentInfo, next_vector_id: u64) {
        self.segments.push(segment);
        self.next_vector_id = self.next_vector_id.max(next_vector_id);
    }

    /// Register the segments and then `last`, the segment the commit itself
    /// wrote, in one manifest save. With `checkpoint`, the save also
    /// publishes it, after the deletion bitmap is written (see
    /// [`SegmentedCore::publish_commit`]).
    ///
    /// # Errors
    ///
    /// Returns an error if the registration fails. The segments are then
    /// kept, for the next commit to register.
    pub(crate) fn register(
        &mut self,
        core: &SegmentedCore,
        last: Option<ManagedSegmentInfo>,
        checkpoint: Option<u64>,
    ) -> Result<()> {
        let mut sealed = self.segments.clone();
        sealed.extend(last);
        let registered = match checkpoint {
            Some(checkpoint) => core.publish_commit(sealed, checkpoint),
            None => core.manager().publish_commit(sealed, None),
        };
        self.registration_failed = registered.is_err();
        registered?;
        self.segments.clear();
        Ok(())
    }

    /// Delete what a failed write left of the segment `segment_id`, so that a
    /// full disk gets the space back.
    pub(crate) fn delete_failed_write(&self, manager: &SegmentManager, segment_id: &str) {
        if !self.registration_failed {
            manager.delete_unregistered_files(segment_id);
        }
    }

    /// Forget the segments and delete their files: the rollback of a writer.
    pub(crate) fn discard(&mut self, manager: &SegmentManager) {
        for segment in self.segments.drain(..) {
            if !self.registration_failed {
                manager.delete_unregistered_files(&segment.segment_id);
            }
        }
        self.next_vector_id = 0;
    }
}

/// A smaller buffer for the writers a test makes (Issue #630).
#[cfg(test)]
pub(crate) mod test_hooks {
    use std::cell::Cell;

    use crate::vector::writer::VectorIndexWriterConfig;

    thread_local! {
        /// `max_buffered_vectors` and `max_buffer_memory`.
        static LIMITS: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    }

    /// Restores the default limits when dropped.
    pub(crate) struct SmallBuffer(());

    impl Drop for SmallBuffer {
        fn drop(&mut self) {
            LIMITS.set(None);
        }
    }

    /// Make the writers created on this thread, until the returned guard is
    /// dropped, count their buffer as full at `vectors` vectors or at
    /// `bytes` bytes.
    pub(crate) fn small_buffer(vectors: usize, bytes: usize) -> SmallBuffer {
        LIMITS.set(Some((vectors, bytes)));
        SmallBuffer(())
    }

    pub(super) fn limits(mut limits: VectorIndexWriterConfig) -> VectorIndexWriterConfig {
        if let Some((vectors, bytes)) = LIMITS.get() {
            limits.max_buffered_vectors = vectors;
            limits.max_buffer_memory = bytes;
        }
        limits
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
    use crate::vector::index::segment::manager::{
        ManagedSegmentInfo, SegmentFileLayout, SegmentManagerConfig,
    };

    const TEST_LAYOUT: SegmentFileLayout = SegmentFileLayout {
        primary: ".test",
        sidecars: &[],
        tmp: ".test.tmp",
    };

    fn open(storage: &Arc<dyn Storage>) -> SegmentedCore {
        let manager = Arc::new(
            SegmentManager::new(
                SegmentManagerConfig::default(),
                storage.clone(),
                TEST_LAYOUT,
            )
            .unwrap(),
        );
        SegmentedCore::new("index", storage.clone(), manager)
    }

    fn memory_storage() -> Arc<dyn Storage> {
        Arc::new(MemoryStorage::new(MemoryStorageConfig::default()))
    }

    #[test]
    fn test_deletions_survive_persist_and_reopen() {
        let storage = memory_storage();
        let core = open(&storage);
        assert!(core.mark_deleted(7).unwrap());
        assert!(!core.mark_deleted(7).unwrap());
        core.persist_deletions().unwrap();

        let reopened = open(&storage);
        assert!(reopened.is_deleted(7).unwrap());
        assert!(!reopened.is_deleted(8).unwrap());
        assert_eq!(reopened.deleted_count().unwrap(), 1);
    }

    #[test]
    fn test_unmarking_every_deletion_removes_the_delmap() {
        let storage = memory_storage();
        let core = open(&storage);
        core.mark_deleted(1).unwrap();
        core.persist_deletions().unwrap();
        assert!(storage.file_exists("index.delmap"));

        core.unmark_deleted([1]).unwrap();
        core.persist_deletions().unwrap();
        assert!(!storage.file_exists("index.delmap"));
        assert!(!open(&storage).is_deleted(1).unwrap());
    }

    #[test]
    fn test_pending_wal_seq_is_published_only_by_persist() {
        let storage = memory_storage();
        let core = open(&storage);
        core.set_pending_wal_seq(5);
        core.set_pending_wal_seq(3);
        assert_eq!(core.last_wal_seq(), 0);

        core.persist_deletions().unwrap();
        assert_eq!(core.last_wal_seq(), 5);
        assert_eq!(open(&storage).last_wal_seq(), 5);
    }

    #[test]
    fn test_rollback_restores_the_published_wal_seq() {
        let storage = memory_storage();
        let core = open(&storage);
        core.set_pending_wal_seq(4);
        core.persist_deletions().unwrap();

        core.set_pending_wal_seq(9);
        core.rollback_pending_wal_seq();
        core.persist_deletions().unwrap();
        assert_eq!(core.last_wal_seq(), 4);
    }

    /// Issue #1527: `write_deletions` puts the marks on storage for an index
    /// reopened over the same files, and publishes no checkpoint.
    #[test]
    fn test_write_deletions_persists_marks_without_the_checkpoint() {
        let storage = memory_storage();
        let core = open(&storage);
        core.set_pending_wal_seq(4);
        core.persist_deletions().unwrap();
        core.set_pending_wal_seq(9);
        core.mark_deleted(7).unwrap();

        core.write_deletions().unwrap();
        let reopened = open(&storage);
        assert!(reopened.is_deleted(7).unwrap(), "the mark is on storage");
        assert_eq!(core.last_wal_seq(), 4, "the checkpoint is not published");
        assert_eq!(reopened.last_wal_seq(), 4);
    }

    /// Issue #1527: a core that never loaded its bitmap leaves the delmap
    /// alone, and a bitmap emptied by unmarks removes it.
    #[test]
    fn test_write_deletions_writes_only_a_loaded_bitmap() {
        let storage = memory_storage();
        let core = open(&storage);
        core.mark_deleted(1).unwrap();
        core.persist_deletions().unwrap();

        open(&storage).write_deletions().unwrap();
        assert!(storage.file_exists("index.delmap"), "nothing was loaded");

        core.unmark_deleted([1]).unwrap();
        core.write_deletions().unwrap();
        assert!(!storage.file_exists("index.delmap"));
    }

    /// Issue #1518: forgetting a snapshot replaces the bitmap with one that
    /// keeps the marks made since, rewrites the delmap to match, and leaves
    /// the old bitmap, which readers built before the merge hold, alone.
    #[test]
    fn test_forget_deletions_keeps_marks_made_after_the_snapshot() {
        let storage = memory_storage();
        let core = open(&storage);
        core.mark_deleted(2).unwrap();
        core.persist_deletions().unwrap();
        let held = core.bitmap().unwrap().unwrap();
        let snapshot = core.deletion_snapshot().unwrap();
        core.mark_deleted(3).unwrap();
        let epoch = core.bitmap_epoch();

        core.forget_deletions(snapshot.as_deref()).unwrap();
        assert!(!core.is_deleted(2).unwrap(), "the snapshot's mark is gone");
        assert!(core.is_deleted(3).unwrap(), "a later mark is kept");
        assert_eq!(core.deleted_count().unwrap(), 1);
        assert!(core.bitmap_epoch() > epoch, "the bitmap was replaced");
        assert!(
            held.is_deleted(2) && held.is_deleted(3),
            "the bitmap readers already hold is not edited"
        );
        let reopened = open(&storage);
        assert!(!reopened.is_deleted(2).unwrap());
        assert!(reopened.is_deleted(3).unwrap());

        // A mark made after the replacement reaches the new bitmap.
        core.mark_deleted(4).unwrap();
        assert!(core.is_deleted(4).unwrap());
        assert!(!held.is_deleted(4));
    }

    /// Issue #1518: forgetting every mark drops the bitmap and the delmap,
    /// so the next delete creates a new bitmap, as before the fix.
    #[test]
    fn test_forgetting_every_mark_drops_the_bitmap_and_the_delmap() {
        let storage = memory_storage();
        let core = open(&storage);
        core.mark_deleted(2).unwrap();
        core.persist_deletions().unwrap();
        let snapshot = core.deletion_snapshot().unwrap();

        core.forget_deletions(snapshot.as_deref()).unwrap();
        assert!(!storage.file_exists("index.delmap"));
        assert!(core.bitmap().unwrap().is_none());
        assert_eq!(core.deleted_count().unwrap(), 0);

        core.forget_deletions(None).unwrap();
        assert!(core.bitmap().unwrap().is_none(), "nothing to forget");
    }

    #[test]
    fn test_deletion_ratio_counts_against_manifest_total() {
        let storage = memory_storage();
        let core = open(&storage);
        assert_eq!(core.deletion_ratio().unwrap(), 0.0);

        storage
            .create_output("segment_000000.test")
            .unwrap()
            .close()
            .unwrap();
        core.manager()
            .add_segment(ManagedSegmentInfo::new("segment_000000".into(), 4, 0, 0))
            .unwrap();
        core.mark_deleted(1).unwrap();
        assert_eq!(core.deletion_ratio().unwrap(), 0.25);
    }

    /// Register an empty segment file of `vector_count` vectors.
    fn add_segment(core: &SegmentedCore, vector_count: u64) -> ManagedSegmentInfo {
        let segment_id = core.manager().generate_segment_id();
        core.storage()
            .create_output(&format!("{segment_id}.test"))
            .unwrap()
            .close()
            .unwrap();
        let info = ManagedSegmentInfo::new(segment_id.clone(), vector_count, 0, 0);
        core.manager().add_segment(info).unwrap();
        core.manager()
            .list_segments()
            .into_iter()
            .find(|s| s.segment_id == segment_id)
            .unwrap()
    }

    #[test]
    fn test_bitmap_epoch_moves_only_when_a_bitmap_is_created() {
        let storage = memory_storage();
        let core = open(&storage);
        assert_eq!(core.bitmap_epoch(), 0);

        core.mark_deleted(1).unwrap();
        assert_eq!(
            core.bitmap_epoch(),
            1,
            "the first delete creates the bitmap"
        );
        core.mark_deleted(2).unwrap();
        core.unmark_deleted([1]).unwrap();
        assert_eq!(core.bitmap_epoch(), 1, "an existing bitmap is reused");

        core.persist_deletions().unwrap();
        let reopened = open(&storage);
        assert!(reopened.is_deleted(2).unwrap());
        reopened.mark_deleted(3).unwrap();
        assert_eq!(
            reopened.bitmap_epoch(),
            0,
            "loading the delmap is not a creation"
        );

        let snapshot = core.deletion_snapshot().unwrap();
        core.forget_deletions(snapshot.as_deref()).unwrap();
        assert_eq!(core.bitmap_epoch(), 2, "forgetting replaces the bitmap");
        core.mark_deleted(4).unwrap();
        assert_eq!(
            core.bitmap_epoch(),
            3,
            "a delete after forgetting every mark creates a new bitmap"
        );
    }

    #[test]
    fn test_needs_compaction_boundaries() {
        let storage = memory_storage();
        let core = open(&storage);
        assert!(
            !core.needs_compaction(0.0).unwrap(),
            "nothing deleted, empty manifest"
        );

        core.mark_deleted(1).unwrap();
        assert!(
            !core.needs_compaction(0.0).unwrap(),
            "an empty manifest never compacts, even at a zero threshold"
        );

        add_segment(&core, 4);
        assert!(core.needs_compaction(0.25).unwrap(), "1 / 4 reaches 0.25");
        assert!(!core.needs_compaction(0.26).unwrap());

        core.unmark_deleted([1]).unwrap();
        assert!(
            !core.needs_compaction(0.0).unwrap(),
            "nothing deleted after the unmark"
        );
    }

    /// Write the one file of segment `id` and return its info.
    fn write_merged(storage: &Arc<dyn Storage>, id: String, count: u64) -> ManagedSegmentInfo {
        let mut output = storage.create_output(&format!("{id}.test")).unwrap();
        output.close().unwrap();
        ManagedSegmentInfo::new(id, count, 0, 2)
    }

    /// Several merged segments (Issue #630) replace the sources in one save
    /// of the manifest, or a crash between two would lose documents or bring
    /// back the ones a source holds beside a merged segment.
    #[test]
    fn test_merge_segments_publishes_and_returns_the_sources() {
        let storage = memory_storage();
        let core = open(&storage);
        let first = add_segment(&core, 3);
        let second = add_segment(&core, 5);
        core.mark_deleted(9).unwrap();

        let mut seen = None;
        let (replaced, sync_error) = core
            .merge_segments(
                vec![first.clone(), second.clone()],
                core.deletion_snapshot().unwrap(),
                SourceFiles::Delete,
                |bitmap, segments, new_id| {
                    seen = Some((bitmap.is_some_and(|b| b.is_deleted(9)), segments.len()));
                    Ok(vec![
                        write_merged(&storage, new_id(), 5),
                        write_merged(&storage, new_id(), 2),
                    ])
                },
            )
            .unwrap();

        assert_eq!(seen, Some((true, 2)), "the merge sees the bitmap");
        assert!(sync_error.is_none(), "{sync_error:?}");
        assert_eq!(replaced, vec![first.segment_id, second.segment_id]);
        for segments in [
            core.manager().list_segments(),
            open(&storage).manager().list_segments(),
        ] {
            let counts: Vec<u64> = segments.iter().map(|s| s.vector_count).collect();
            assert_eq!(counts, [5, 2]);
            assert_ne!(segments[0].segment_id, segments[1].segment_id);
            for segment in &segments {
                assert!(!replaced.contains(&segment.segment_id));
                assert_eq!(segment.kind.as_deref(), Some("test"));
                assert!(storage.file_exists(&format!("{}.test", segment.segment_id)));
            }
        }
        assert!(!storage.file_exists(&format!("{}.test", replaced[0])));
    }

    /// A merge that fails after it wrote a segment (Issue #630) leaves the
    /// sources listed, and none of its own files.
    #[test]
    fn test_failed_merge_leaves_the_manifest_alone() {
        let storage = memory_storage();
        let core = open(&storage);
        let first = add_segment(&core, 3);

        let mut written = None;
        let result = core.merge_segments(
            vec![first.clone()],
            None,
            SourceFiles::Delete,
            |_, _, new_id| {
                written = Some(write_merged(&storage, new_id(), 2).segment_id);
                Err(LaurusError::internal("merge failed"))
            },
        );
        assert!(result.is_err());
        let written = written.unwrap();
        assert_ne!(written, first.segment_id);
        assert!(!storage.file_exists(&format!("{written}.test")));
        let segments = core.manager().list_segments();
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].segment_id, first.segment_id);
    }

    /// Through the engine, every put deletes the fresh internal id before
    /// adding it (`VectorStore::write_vectors`'s upsert dance), so
    /// `mark_deleted` always sees a newly-deleted id once a segment is
    /// sealed. It must not save the manifest (#1411).
    ///
    /// The manifest is removed first so that ANY save recreates it; a
    /// byte-for-byte comparison would miss a save that rewrites identical
    /// content.
    #[test]
    fn test_fresh_id_delete_after_seal_does_not_save_manifest() {
        let storage = memory_storage();
        let core = open(&storage);
        add_segment(&core, 4);
        storage.delete_file("segments.json").unwrap();

        for doc_id in 100..200 {
            assert!(core.mark_deleted(doc_id).unwrap());
        }

        assert!(
            !storage.file_exists("segments.json"),
            "a fresh-id delete must not save the segment manifest once a segment is sealed"
        );
    }

    /// Issue #1810: `persist_deletions` publishes the checkpoint it read
    /// before it began to write the bitmap. A soft delete takes no writer
    /// lock, so a delete and a raised checkpoint can arrive while the bitmap
    /// is being written; the written bitmap may lack such a delete, so the
    /// raised checkpoint waits for the next persist.
    #[test]
    fn persist_deletions_publishes_the_checkpoint_recorded_before_the_bitmap_is_written() {
        use crate::storage::manifest::test_support::CreateHook;

        let hooked = Arc::new(CreateHook::new(memory_storage()));
        let storage: Arc<dyn Storage> = hooked.clone();
        let core = Arc::new(open(&storage));
        core.mark_deleted(1).unwrap();
        core.set_pending_wal_seq(7);
        let racing = Arc::downgrade(&core);
        hooked.set_hook(move |name| {
            if name == "index.delmap.tmp"
                && let Some(core) = racing.upgrade()
            {
                core.mark_deleted(2)?;
                core.set_pending_wal_seq(9);
            }
            Ok(())
        });

        core.persist_deletions().unwrap();
        hooked.clear_hook();
        assert_eq!(
            (core.last_wal_seq(), open(&storage).last_wal_seq()),
            (7, 7),
            "the checkpoint raised while the bitmap was being written must not be published"
        );
    }

    /// Issue #1810: the bitmap is written again only when it changed since it
    /// was last written, so the persist that follows a commit which already
    /// wrote it writes nothing. Marking a marked document is no change;
    /// unmarking one is.
    #[test]
    fn persist_deletions_rewrites_the_bitmap_only_when_it_changed() {
        use crate::storage::manifest::test_support::CreateHook;

        let hooked = Arc::new(CreateHook::new(memory_storage()));
        let storage: Arc<dyn Storage> = hooked.clone();
        let core = open(&storage);
        let writes = || {
            hooked
                .take_created()
                .iter()
                .filter(|name| *name == "index.delmap.tmp")
                .count()
        };
        core.mark_deleted(1).unwrap();
        core.mark_deleted(2).unwrap();
        writes();

        core.persist_deletions().unwrap();
        let first = writes();
        core.persist_deletions().unwrap();
        let unchanged = writes();
        core.mark_deleted(1).unwrap();
        core.persist_deletions().unwrap();
        let marked_again = writes();
        core.unmark_deleted([2]).unwrap();
        core.persist_deletions().unwrap();
        let unmarked = writes();

        assert_eq!(
            (first, unchanged, marked_again, unmarked),
            (1, 0, 0, 1),
            "bitmap writes: the first persist, one with no change, one after marking a marked \
             document, and one after an unmark"
        );
        let reopened = open(&storage);
        assert!(reopened.is_deleted(1).unwrap());
        assert!(!reopened.is_deleted(2).unwrap());
    }

    /// Issue #1810: the published checkpoint changes only once the manifest
    /// that carries it is saved in full, as the segment list does (Issue
    /// #1583). After a save whose rename, or whose sync after the rename,
    /// failed, `last_wal_seq` reports the previous checkpoint, and the next
    /// persist saves the manifest again.
    #[test]
    fn a_persist_whose_save_fails_keeps_the_published_checkpoint() {
        use crate::storage::manifest::test_support::FailSyncAfterRename;
        use std::sync::atomic::Ordering;

        let mut wrong = Vec::new();
        for fail_rename in [true, false] {
            let case = if fail_rename {
                "the rename failed"
            } else {
                "the sync after the rename failed"
            };
            let inner = memory_storage();
            let failing = Arc::new(FailSyncAfterRename::new(inner.clone(), "segments.json"));
            let storage: Arc<dyn Storage> = failing.clone();
            let core = open(&storage);
            core.set_pending_wal_seq(4);
            core.persist_deletions().unwrap();
            core.set_pending_wal_seq(7);

            failing.fail_rename.store(fail_rename, Ordering::SeqCst);
            failing.armed.store(true, Ordering::SeqCst);
            let failed = core.persist_deletions();
            failing.armed.store(false, Ordering::SeqCst);
            if failed.is_ok() || failing.failures.load(Ordering::SeqCst) == 0 {
                wrong.push(format!(
                    "{case}: the persist must fail on the save: {failed:?}"
                ));
                continue;
            }
            if core.last_wal_seq() != 4 {
                wrong.push(format!(
                    "{case}: last_wal_seq is {} after the failed save, not 4",
                    core.last_wal_seq()
                ));
            }

            if let Err(e) = core.persist_deletions() {
                wrong.push(format!("{case}: the next persist failed: {e}"));
                continue;
            }
            let published = (core.last_wal_seq(), open(&inner).last_wal_seq());
            if published != (7, 7) {
                wrong.push(format!(
                    "{case}: after the next persist, (in memory, on storage) is {published:?}"
                ));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }
}
