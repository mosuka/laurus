//! Generic segment-per-commit vector index and writer, shared by Flat, HNSW
//! and IVF (Issue #1409).
//!
//! [`SegmentedIndex<B>`] and its writer implement [`VectorIndex`] /
//! [`VectorIndexWriter`] once; a [`SegmentedBackend`] implementation supplies
//! only what differs between backends — concrete reader/writer/config types,
//! the on-disk [`SegmentFileLayout`], per-segment searcher construction, the
//! merge engine, and two narrow behavioral exceptions (the legacy-migration
//! header format and whether the inner writer's own pending-changes flag
//! matters before a segment is sealed).
//!
//! The segments of one index can be of several of the three kinds (Issue
//! #1579, see the `segment::kind` module): an index writes and merges into
//! its own, searches a segment of its own through the backend's searcher,
//! and scans one of another.
//!
//! `SegmentedCore` (deletion bitmap, WAL checkpoint, merge publish) and
//! [`SegmentedReaderCache`] are unchanged by this generic layer — they are
//! also used by the MultiVector index (out of scope for #1409), so their
//! public signatures stay as they are.

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::embedding::embedder::Embedder;
use crate::error::{LaurusError, Result};
use crate::maintenance::deletion::DeletionBitmap;
use crate::storage::Storage;
use crate::vector::DistanceMetric;
use crate::vector::index::config::VectorIndexTypeConfig;
use crate::vector::index::flat::searcher::FlatVectorSearcher;
use crate::vector::index::segment::fanout::{SegmentFanoutSearcher, SegmentedReaderFacade};
use crate::vector::index::segment::field_record::{FieldRecord, check_field_record};
use crate::vector::index::segment::kind::{SegmentKind, kind_of_layout};
use crate::vector::index::segment::manager::{
    ManagedSegmentInfo, SegmentFileLayout, SegmentManager, SegmentManagerConfig,
};
use crate::vector::index::segment::merge_policy::TieredMergePolicy;
use crate::vector::index::segment::reader_cache::{ReadersWithBitmap, SegmentedReaderCache};
use crate::vector::index::segment::segmented_core::{SegmentedCore, SourceFiles, WrittenSegments};
use crate::vector::index::{MergeCleanup, VectorIndex, VectorIndexStats};
use crate::vector::reader::VectorIndexReader;
use crate::vector::search::searcher::VectorIndexSearcher;
use crate::vector::store::embedding_writer::EmbeddingVectorIndexWriter;
use crate::vector::writer::{VectorIndexWriter, VectorIndexWriterConfig};

/// The parts of a segment-per-commit vector index that differ between Flat,
/// HNSW and IVF.
///
/// Every method is an associated function (no `self`): a backend is a
/// zero-sized witness type (e.g. `FlatSegmentedBackend`) used only to select
/// an `impl`, never instantiated.
pub trait SegmentedBackend: fmt::Debug + Send + Sync + 'static {
    /// Backend-specific index configuration (`FlatIndexConfig` and so on).
    type Config: Clone + fmt::Debug + Send + Sync + 'static;

    /// Backend-specific segment reader.
    type Reader: VectorIndexReader + 'static;

    /// Backend-specific active-segment writer.
    type Writer: VectorIndexWriter + 'static;

    /// On-disk file suffixes for this backend's segments.
    const LAYOUT: SegmentFileLayout;

    /// Vector dimension, from `config`.
    fn dimension(config: &Self::Config) -> usize;

    /// Distance metric, from `config`.
    fn distance_metric(config: &Self::Config) -> DistanceMetric;

    /// Embedder, from `config`.
    fn embedder(config: &Self::Config) -> Arc<dyn Embedder>;

    /// The most vectors a merge writes into one segment, from `config`.
    fn max_vectors_per_segment(config: &Self::Config) -> u64;

    /// Whether automatic deletion-reclamation compaction is enabled.
    fn auto_compaction(config: &Self::Config) -> bool;

    /// The deletion ratio at which compaction triggers.
    fn compaction_threshold(config: &Self::Config) -> f64;

    /// This backend's config inside `config`, or `None` when `config` is
    /// for another kind of index (Issue #1494).
    fn config_from(config: VectorIndexTypeConfig) -> Option<Self::Config>;

    /// Give `new`, which replaces the config of an index that stays open,
    /// what `current` loaded when the index was opened (Issue #1735).
    ///
    /// The default does nothing, for a config that loads nothing.
    fn keep_loaded_state(_new: &mut Self::Config, _current: &Self::Config) {}

    /// Load the reader of one sealed segment of this backend's kind, with
    /// the deletion bitmap attached when `bitmap` is `Some`.
    fn load_segment_reader(
        config: &Self::Config,
        storage: &Arc<dyn Storage>,
        segment_id: &str,
        bitmap: Option<Arc<DeletionBitmap>>,
    ) -> Result<Self::Reader>;

    /// Build a fresh, empty active-segment writer at `segment_id`.
    fn new_segment_writer(
        config: &Self::Config,
        storage: &Arc<dyn Storage>,
        segment_id: &str,
    ) -> Result<Self::Writer>;

    /// Build the per-segment searcher used by the multi-segment fan-out, for
    /// a segment of this backend's kind.
    fn segment_searcher(
        config: &Self::Config,
        reader: Arc<dyn VectorIndexReader>,
    ) -> Result<Box<dyn VectorIndexSearcher>>;

    /// Merge `segments`, each read as the kind it was written as, into new
    /// segments of this backend's kind of at most `max_vectors` vectors,
    /// each named by `new_segment_id`, filtered through `bitmap` when
    /// `Some`, and return their infos: at least one.
    fn merge_segments(
        config: &Self::Config,
        storage: &Arc<dyn Storage>,
        bitmap: Option<Arc<DeletionBitmap>>,
        segments: Vec<ManagedSegmentInfo>,
        max_vectors: u64,
        new_segment_id: &mut dyn FnMut() -> String,
    ) -> Result<Vec<ManagedSegmentInfo>>;

    /// Read the vector count and the dimension from the header of the
    /// primary file `file`, which a sealed segment and a legacy monolithic
    /// index share.
    ///
    /// The default matches Flat's and IVF's on-disk header: a `u32` count
    /// followed by a `u32` dimension.
    fn read_segment_header(storage: &Arc<dyn Storage>, file: &str) -> Result<(u64, usize)> {
        use std::io::Read;

        let mut input = storage.open_input(file)?;
        let mut count_buf = [0u8; 4];
        input.read_exact(&mut count_buf)?;
        let mut dim_buf = [0u8; 4];
        input.read_exact(&mut dim_buf)?;
        Ok((
            u32::from_le_bytes(count_buf) as u64,
            u32::from_le_bytes(dim_buf) as usize,
        ))
    }

    /// Read the committed vector count from a legacy monolithic index's
    /// header ([`Self::read_segment_header`]), validating its dimension
    /// against `config`.
    fn read_legacy_vector_count(
        config: &Self::Config,
        storage: &Arc<dyn Storage>,
        legacy_file: &str,
    ) -> Result<u64> {
        let (vector_count, dimension) = Self::read_segment_header(storage, legacy_file)?;

        let expected = Self::dimension(config);
        if dimension != expected {
            return Err(LaurusError::index(format!(
                "Dimension mismatch during migration: stored {dimension}, config {expected}"
            )));
        }
        Ok(vector_count)
    }

    /// Whether an unsealed writer's own `has_pending_changes` should be
    /// consulted in addition to its buffer being non-empty.
    ///
    /// The default is `false`: a backend's inner writer that never overrides
    /// `VectorIndexWriter::has_pending_changes` (the trait default is
    /// unconditionally `true`) must not be asked, or every unsealed writer
    /// would report pending changes regardless of its buffer.
    fn writer_tracks_pending_changes(_writer: &Self::Writer) -> bool {
        false
    }
}

/// State shared between the index handle, its writers, and its searchers.
struct SegmentedShared<B: SegmentedBackend> {
    /// Segment manifest, index-level deletion bitmap (`{name}.delmap`) and
    /// WAL checkpoint. Segment files are named by the manager
    /// (`segment_NNNNNN{B::LAYOUT.primary}`).
    core: SegmentedCore,

    /// Per-segment reader cache; invalidated on merge, and rebuilt once the
    /// deletion bitmap is created.
    reader_cache: SegmentedReaderCache<dyn VectorIndexReader>,

    /// The backend, which writes the segments and reads those of its kind.
    backend: PhantomData<B>,
}

impl<B: SegmentedBackend> fmt::Debug for SegmentedShared<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SegmentedShared")
            .field("core", &self.core)
            .field("reader_cache", &self.reader_cache)
            .finish()
    }
}

impl<B: SegmentedBackend> SegmentedShared<B> {
    /// Sealed segment readers, newest generation first, with the deletion
    /// bitmap attached, and that bitmap, which the caller pairs them with
    /// (see [`SegmentedReaderCache::sealed_readers_newest_first`]).
    fn sealed_readers_newest_first(
        &self,
        config: &B::Config,
    ) -> Result<ReadersWithBitmap<dyn VectorIndexReader>> {
        self.reader_cache
            .sealed_readers_newest_first(&self.core, |segment, bitmap| {
                self.load_segment_reader(config, segment, bitmap)
            })
    }

    /// Load the reader of `segment` by the kind it was written as, with the
    /// deletion bitmap attached when `bitmap` is `Some`.
    fn load_segment_reader(
        &self,
        config: &B::Config,
        segment: &ManagedSegmentInfo,
        bitmap: Option<Arc<DeletionBitmap>>,
    ) -> Result<Arc<dyn VectorIndexReader>> {
        let storage = self.core.storage();
        let segment_id = &segment.segment_id;
        let kind = self.core.manager().kind_of(segment);
        if kind == kind_of_layout(&B::LAYOUT) {
            let reader = B::load_segment_reader(config, storage, segment_id, bitmap)?;
            return Ok(Arc::new(reader));
        }
        let loaded = SegmentKind::of_segment(segment_id, kind)?.load(
            storage,
            segment_id,
            B::distance_metric(config),
            bitmap,
        )?;
        Ok(Arc::from(loaded.reader))
    }

    /// Merge `segments` into new segments of at most `max_vectors` vectors,
    /// dropping the documents `deletions` (a
    /// [`SegmentedCore::deletion_snapshot`]) marks, and drop the cached
    /// readers of the sources. The sources' files are deleted or kept as
    /// `source_files` says.
    ///
    /// # Returns
    ///
    /// The ids of the replaced segments, and the error of the manifest sync
    /// that failed after the merge was published, if it failed (Issue
    /// #1542). The readers are dropped either way.
    ///
    /// # Errors
    ///
    /// Returns an error if the merge failed before it was published.
    fn merge(
        &self,
        config: &B::Config,
        segments: Vec<ManagedSegmentInfo>,
        max_vectors: u64,
        deletions: Option<Arc<DeletionBitmap>>,
        source_files: SourceFiles,
    ) -> Result<(Vec<String>, Option<LaurusError>)> {
        let (source_ids, sync_error) = self.core.merge_segments(
            segments,
            deletions,
            source_files,
            |deletions, segments, new_segment_id| {
                B::merge_segments(
                    config,
                    self.core.storage(),
                    deletions,
                    segments,
                    max_vectors,
                    new_segment_id,
                )
            },
        )?;
        for id in &source_ids {
            self.reader_cache.invalidate(id);
        }
        Ok((source_ids, sync_error))
    }
}

/// Segment-per-commit vector index, generic over its backend (see the module
/// docs).
pub struct SegmentedIndex<B: SegmentedBackend> {
    shared: Arc<SegmentedShared<B>>,
    /// Behind a lock so that a metadata-only `update_field` can swap the
    /// search-time parameters (HNSW `default_ef_search`, IVF `n_probe`) of
    /// the open index (Issue #1494). Readers take a copy through
    /// [`Self::config`]; its heavy fields (embedder, PQ codebook) are `Arc`s.
    config: parking_lot::RwLock<B::Config>,
    closed: AtomicBool,
}

impl<B: SegmentedBackend> fmt::Debug for SegmentedIndex<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SegmentedIndex")
            .field("shared", &self.shared)
            .field("config", &*self.config.read())
            .field("closed", &self.closed)
            .finish()
    }
}

impl<B: SegmentedBackend> SegmentedIndex<B> {
    /// Open an existing segmented index or create a new one.
    ///
    /// A legacy monolithic index is migrated **zero-copy**: the existing
    /// `{name}{LAYOUT.primary}` is registered verbatim as the first segment
    /// — its segment id is the index name, which every reader treats as a
    /// plain path prefix — with a single atomic manifest write and no data
    /// movement. A crash before the manifest save leaves the legacy layout
    /// intact, so the migration simply re-runs on the next open. The
    /// pre-existing `{name}.delmap` keeps its meaning: it is the index-level
    /// deletion bitmap in both layouts (and `delete_segment_files` never
    /// touches `.delmap` files for exactly this reason).
    ///
    /// The manifest records the kind, dimension and distance the segments
    /// are written with, and an index that has segments only opens under
    /// the same dimension and distance, and a kind that reads them (Issue
    /// #1547; see `check_field_record`). Flat, HNSW and IVF read each
    /// other's (Issue #1579).
    ///
    /// # Errors
    ///
    /// Returns an error when the manifest fails to load (corruption fails
    /// loudly), when there is no manifest but there are segment files, which
    /// a lost manifest leaves (Issue #1816; see [`SegmentManager::new`]),
    /// [`LaurusError::InvalidArgument`] when the segments were
    /// written with another dimension or distance than `config`'s, or with
    /// a kind it cannot read, and an error when reading the legacy file's
    /// header during migration fails, or when the legacy file's persisted
    /// dimension does not match `config`'s.
    pub fn open_or_create(
        storage: Arc<dyn Storage>,
        name: &str,
        config: B::Config,
    ) -> Result<Self> {
        // The generated-segment namespace is reserved: an index named like a
        // generated id would collide with sealed segments (same file names,
        // orphan-sweep patterns, and merge GC) — reject it loudly.
        if let Some(ordinal) = name.strip_prefix("segment_")
            && !ordinal.is_empty()
            && ordinal.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(LaurusError::invalid_config(format!(
                "index name '{name}' collides with the reserved segment-id \
                 namespace (segment_<digits>)"
            )));
        }

        let legacy_file = format!("{name}{}", B::LAYOUT.primary);
        let migrate =
            storage.try_file_exists(&legacy_file)? && !storage.try_file_exists("segments.json")?;

        // The manager's orphan sweep only touches `segment_NNNNNN.*` names,
        // so an unmigrated legacy file is never swept.
        let manager = Arc::new(SegmentManager::new(
            SegmentManagerConfig {
                max_vectors_per_segment: B::max_vectors_per_segment(&config),
                ..SegmentManagerConfig::default()
            },
            storage.clone(),
            B::LAYOUT,
        )?);

        // Before a migration registers the legacy file: until then there is
        // no segment, so the check only records `config`, which the
        // migration's manifest save then writes.
        check_field_record(
            &manager,
            storage.as_ref(),
            FieldRecord::new(
                &B::LAYOUT,
                B::dimension(&config),
                B::distance_metric(&config),
            ),
            |kind, file| {
                let header = match SegmentKind::from_name(kind) {
                    Some(other) if kind != kind_of_layout(&B::LAYOUT) => {
                        other.read_header(&storage, file)
                    }
                    _ => B::read_segment_header(&storage, file),
                };
                header.map(|(_, dimension)| dimension)
            },
        )?;

        if migrate {
            let vector_count = B::read_legacy_vector_count(&config, &storage, &legacy_file)?;
            // `add_segment` stamps generation 1, measures the on-storage
            // size, and saves the manifest atomically — the moment it
            // returns, the index is segmented; before that, it is still a
            // valid legacy index.
            let info = ManagedSegmentInfo::new(name.to_string(), vector_count, 0, 0);
            manager.add_segment(info)?;

            // Drop the monolithic index's now-stale `metadata.json` so the
            // factory's open/create routing can never again mistake this
            // directory for a monolithic index.
            let _ = storage.delete_file("metadata.json");
        }

        Ok(Self {
            shared: Arc::new(SegmentedShared {
                core: SegmentedCore::new(name, storage, manager),
                reader_cache: SegmentedReaderCache::new(),
                backend: PhantomData,
            }),
            config: parking_lot::RwLock::new(config),
            closed: AtomicBool::new(false),
        })
    }

    /// A copy of the current config. A metadata-only `update_field` may
    /// swap it at any time (Issue #1494), so a caller takes one copy per
    /// operation rather than holding the lock.
    fn config(&self) -> B::Config {
        self.config.read().clone()
    }

    fn check_closed(&self) -> Result<()> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(LaurusError::InvalidOperation("Index is closed".to_string()));
        }
        Ok(())
    }

    /// Merge one policy-selected window of segments.
    ///
    /// Uses the generation-contiguous, size-similar `TieredMergePolicy`
    /// through the deletion-filtering, duplicate-collapsing merge engine;
    /// source readers are invalidated afterwards. Returns whether a merge
    /// actually ran.
    ///
    /// A merge whose manifest sync failed after it was published is
    /// returned as an error, which the commit logs (Issue #1542).
    fn merge_once(&self) -> Result<bool> {
        let Some(candidate) = self
            .shared
            .core
            .manager()
            .check_merge(&TieredMergePolicy::new())
        else {
            return Ok(false);
        };
        let deletions = self.shared.core.deletion_snapshot()?;
        let (_, sync_error) = self.shared.merge(
            &self.config(),
            candidate.segments,
            // Into one segment: the policy selected no more than fit in it,
            // or needs the number of segments to go down.
            u64::MAX,
            deletions,
            SourceFiles::Delete,
        )?;
        if let Some(e) = sync_error {
            return Err(e);
        }
        Ok(true)
    }
}

impl<B: SegmentedBackend> VectorIndex for SegmentedIndex<B> {
    fn reader(&self) -> Result<Arc<dyn VectorIndexReader>> {
        self.check_closed()?;
        let config = self.config();
        let (readers, bitmap) = self.shared.sealed_readers_newest_first(&config)?;
        #[cfg(test)]
        crate::vector::index::segment::manager::test_hooks::run_after_build();
        Ok(Arc::new(SegmentedReaderFacade::new(
            readers,
            bitmap,
            B::dimension(&config),
            B::distance_metric(&config),
        )))
    }

    /// Each sealed segment's ids of the field, which its reader keeps by
    /// field, until one the bitmap does not mark (Issue #1902): unlike the
    /// facade [`Self::reader`] builds, nothing lists every id first.
    fn holds_live_vector(&self, field: &str) -> Result<bool> {
        self.check_closed()?;
        let config = self.config();
        let (readers, bitmap) = self.shared.sealed_readers_newest_first(&config)?;
        Ok(readers.iter().any(|reader| {
            reader
                .doc_ids_for_field(field)
                .iter()
                .any(|doc_id| !bitmap.as_ref().is_some_and(|b| b.is_deleted(*doc_id)))
        }))
    }

    fn writer(&self) -> Result<Box<dyn VectorIndexWriter>> {
        self.check_closed()?;

        // A fresh, EMPTY active-segment writer per call: constructing it does
        // not touch the existing segments — the whole point of the layout.
        let config = self.config();
        let segment_id = self.shared.core.manager().generate_segment_id();
        let inner = B::new_segment_writer(&config, self.shared.core.storage(), &segment_id)?;
        let writer = SegmentedWriter::<B> {
            shared: self.shared.clone(),
            config,
            limits: self.shared.core.buffer_limits(),
            segment_id,
            inner,
            written: WrittenSegments::default(),
            changed_since_seal: None,
        };
        let embedder = self.embedder();
        Ok(Box::new(EmbeddingVectorIndexWriter::new(
            Box::new(writer),
            embedder,
        )))
    }

    fn storage(&self) -> &Arc<dyn Storage> {
        self.shared.core.storage()
    }

    fn close(&self) -> Result<()> {
        self.closed.store(true, Ordering::SeqCst);
        Ok(())
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }

    fn stats(&self) -> Result<VectorIndexStats> {
        self.check_closed()?;
        // `total` sums per-segment row counts: stale same-id upsert copies
        // awaiting a merge are counted once per segment, so this (and the
        // auto-compaction ratio derived from it) slightly over-counts until
        // the next merge. Exact distinct-key counting would cost O(total
        // ids) per call; the approximation is intentional (mirrors the
        // pre-#1409 per-backend code).
        let manager = self.shared.core.manager();
        let total = manager.total_vectors();
        let deleted = self.shared.core.deleted_count()?;
        let stats = manager.stats();
        Ok(VectorIndexStats {
            vector_count: total.saturating_sub(deleted),
            dimension: B::dimension(&self.config()),
            total_size: stats.total_size,
            deleted_count: deleted,
            last_modified: 0,
        })
    }

    fn retain_writer_after_commit(&self) -> bool {
        // Retention exists only to avoid a monolithic writer's O(index)
        // reload after commit. A segmented writer starts EMPTY — there is
        // nothing to reload — so the store can drop it and construct a
        // fresh one per commit cycle.
        false
    }

    fn optimize(&self) -> Result<()> {
        self.optimize_until_published()?.map_or(Ok(()), Err)
    }

    fn optimize_until_published(&self) -> Result<Option<LaurusError>> {
        self.publish_full_merge().map(MergeCleanup::run)
    }

    fn publish_full_merge(&self) -> Result<MergeCleanup> {
        self.check_closed()?;

        let segments = self.shared.core.manager().list_segments();
        if segments.is_empty() {
            return Ok(MergeCleanup::done(None));
        }
        // Force-merge everything into as few segments as the limit on their
        // size allows, or an index of any size would be read into memory at
        // once (Issue #630). Filter with a frozen copy of the deletions: a
        // soft delete takes no writer lock and can land while the merge runs
        // (Issue #1518).
        let deletions = self.shared.core.deletion_snapshot()?;
        let (source_ids, sync_error) = self.shared.merge(
            &self.config(),
            segments,
            self.shared.core.manager().max_vectors_per_segment(),
            deletions.clone(),
            SourceFiles::Keep,
        )?;
        if let Some(e) = sync_error {
            // Published, but a crash may bring back the manifest that lists
            // the sources, so their files stay and their deleted documents
            // stay marked (Issue #1542).
            return Ok(MergeCleanup::done(Some(e)));
        }

        let shared = Arc::clone(&self.shared);
        Ok(MergeCleanup::new(move || {
            let manager = shared.core.manager();
            if let Some(e) = source_ids
                .iter()
                .find_map(|id| manager.delete_segment_files(id).err())
            {
                return Some(e);
            }
            // The merge dropped their readers when it published, but a
            // build that listed the sources before could load one after
            // that. The deletion has waited for every such build (Issue
            // #1678), so none is cached again after this.
            for id in &source_ids {
                shared.reader_cache.invalidate(id);
            }
            // Every document the copy marks was physically dropped by the
            // merge; a delete marked since stays marked. The merge has
            // published, so a failure here is reported apart (Issue #1538):
            // the bitmap then keeps the copy's marks, which name only
            // documents the merge dropped.
            shared.core.forget_deletions(deletions.as_deref()).err()
        }))
    }

    // `refresh` keeps its trait default (no-op), like the monolithic index:
    // sealed segment files are immutable, segment-set changes are picked up
    // from the shared manager on every `searcher()`/`reader()` call, and
    // merges invalidate their source readers explicitly. Clearing the reader
    // cache here would force an O(all segments) reload on every commit —
    // defeating the O(delta) design this index exists for.

    fn searcher(&self) -> Result<Box<dyn VectorIndexSearcher>> {
        self.check_closed()?;
        let (readers, bitmap) = self.shared.sealed_readers_newest_first(&self.config())?;
        #[cfg(test)]
        crate::vector::index::segment::manager::test_hooks::run_after_build();
        // `SegmentFanoutSearcher::new`'s per-segment builder must be `'static`,
        // so the config is cloned into it rather than borrowed; its heavy
        // fields (embedder, PQ codebook) are `Arc`s, so this is cheap.
        let config = self.config();
        Ok(Box::new(SegmentFanoutSearcher::new(
            readers,
            bitmap,
            move |reader| {
                if reader.as_any().is::<B::Reader>() {
                    B::segment_searcher(&config, reader)
                } else {
                    // A segment of another kind (Issue #1579), whose graph or
                    // lists the backend's searcher cannot use: scan its
                    // decoded vectors. The fan-out scores the hits of every
                    // segment on that basis, unless the segment was reranked
                    // from its sidecar, which a scan of another kind is not.
                    Ok(Box::new(FlatVectorSearcher::new(reader)?) as Box<dyn VectorIndexSearcher>)
                }
            },
        )))
    }

    fn segments_of_other_kinds(&self) -> usize {
        self.shared.core.manager().segments_of_other_kinds()
    }

    fn embedder(&self) -> Arc<dyn Embedder> {
        B::embedder(&self.config())
    }

    /// Swap the config in place (Issue #1494). Searchers built afterwards
    /// use it; a searcher built before keeps the config it was built with,
    /// so the caller drops any it caches. The segments and the active
    /// writer are untouched: the caller passes only a metadata-only change,
    /// whose parameters are read at search time. What the index loaded when
    /// it was opened stays too, a shared PQ codebook in particular, which
    /// later commits and merges encode with (Issue #1735).
    fn update_config(&self, new_config: VectorIndexTypeConfig) -> Result<()> {
        self.check_closed()?;
        let Some(mut new_config) = B::config_from(new_config) else {
            return Err(LaurusError::invalid_argument(
                "a config update cannot change the kind of index",
            ));
        };
        let mut config = self.config.write();
        if B::dimension(&new_config) != B::dimension(&config)
            || B::distance_metric(&new_config) != B::distance_metric(&config)
        {
            return Err(LaurusError::invalid_argument(format!(
                "a config update cannot change the dimension or distance (from {} and {:?} \
                 to {} and {:?})",
                B::dimension(&config),
                B::distance_metric(&config),
                B::dimension(&new_config),
                B::distance_metric(&new_config),
            )));
        }
        B::keep_loaded_state(&mut new_config, &config);
        *config = new_config;
        Ok(())
    }

    fn last_wal_seq(&self) -> u64 {
        // The PUBLISHED checkpoint: the value loaded from (or last saved
        // to) the manifest — never the pending one, which may not be
        // durable yet. Recovery skips WAL records at or below this seq, so
        // it must only ever reflect state that is already on storage.
        self.shared.core.last_wal_seq()
    }

    fn set_last_wal_seq(&self, seq: u64) -> Result<()> {
        // Recorded as PENDING only. The store's commit publishes it into
        // the manifest, in the save that registers the segment its writer
        // sealed (`commit_publishing_checkpoint`), or in `persist_deletions`
        // when it sealed nothing (Issue #1810). Either save follows the
        // writes of the sealed segment files AND the deletion bitmap for
        // every record up to `seq`, and comes before the engine truncates
        // the WAL (a checkpoint must never outrun the durability of the
        // state it covers).
        self.shared.core.set_pending_wal_seq(seq);
        Ok(())
    }

    fn supports_soft_delete(&self) -> bool {
        true
    }

    fn soft_delete_document(&self, doc_id: u64) -> Result<()> {
        self.check_closed()?;
        self.shared.core.mark_deleted(doc_id)?;
        Ok(())
    }

    fn persist_deletions(&self) -> Result<()> {
        // The last vector step of the store's commit ladder. A commit whose
        // writer sealed a segment has published the bitmap and the pending
        // WAL checkpoint with it (Issue #1810); otherwise, once the bitmap
        // is written, the checkpoint is published here. `Engine::commit`
        // truncates the WAL only after all stores finish, so a crash on
        // either side of the publish is safe.
        self.shared.core.persist_deletions()
    }

    fn write_deletions(&self) -> Result<()> {
        self.shared.core.write_deletions()
    }

    fn maybe_auto_compact(&self) -> Result<bool> {
        // Tiered auto-merge: the policy itself is the trigger — it returns
        // a candidate when a generation-contiguous, size-similar window
        // fills up (steady-state: every `merge_factor` commits the newest
        // tier collapses upward, giving each vector O(log N) rewrites over
        // its lifetime) or when the hard segment-count bound is exceeded.
        // Runs regardless of `auto_compaction`, which gates deletion
        // *reclamation*, not the structural segment bound.
        //
        // Until there is no candidate left: a commit that registers many
        // segments (Issue #630) can fill several tiers at once. Each merge
        // leaves fewer segments, so this ends.
        let mut merged = false;
        while self.merge_once()? {
            merged = true;
        }
        if merged {
            return Ok(true);
        }

        let config = self.config();
        if B::auto_compaction(&config)
            && self
                .shared
                .core
                .needs_compaction(B::compaction_threshold(&config))?
        {
            self.optimize()?;
            return Ok(true);
        }
        Ok(false)
    }
}

/// Active-segment writer for [`SegmentedIndex<B>`].
///
/// Buffers new vectors in an ordinary backend writer whose path is a fresh
/// `segment_NNNNNN`; [`VectorIndexWriter::commit`] seals it as a new
/// immutable segment file and registers it in the manifest exactly once.
///
/// [`VectorIndexWriter::flush_if_full`] writes a full buffer out before the
/// commit and goes on in a fresh `segment_NNNNNN` (Issue #630). The segment
/// it wrote is in no manifest, so no reader sees it, and a crash leaves an
/// orphan that the next open deletes while the WAL brings its documents
/// back. The commit registers every such segment and the last buffer's in
/// one manifest save, in the order they were written, so a later copy of a
/// document still wins over an earlier one.
///
/// [`VectorIndexWriter::commit_publishing_checkpoint`], the store's commit,
/// also writes the deletion bitmap first and publishes the pending WAL
/// checkpoint in the same manifest save (Issue #1810). A
/// sealed writer is DONE, even after a rollback: committing again with new
/// changes is rejected — re-writing a registered segment would carry its
/// original generation while newer segments may have sealed in between,
/// inverting the newest-wins ordering. The store never does this: it drops
/// the writer after a commit (`retain_writer_after_commit` is false), and a
/// multi-field writer whose commit failed for another field replaces this
/// writer once it has sealed (Issue #1807). Direct API users get a loud
/// error instead of silent metadata corruption.
struct SegmentedWriter<B: SegmentedBackend> {
    shared: Arc<SegmentedShared<B>>,
    /// The index's config when this writer was made, for the writers of the
    /// segments after the first. A later [`VectorIndex::update_config`]
    /// changes only what a search reads.
    config: B::Config,
    /// When the buffer counts as full.
    limits: VectorIndexWriterConfig,
    /// The segment `inner` writes.
    segment_id: String,
    inner: B::Writer,
    /// The segments written out since the last commit, for the next one to
    /// register.
    written: WrittenSegments,
    /// `None` until this writer's segment is sealed and registered, then
    /// whether the buffer has changed since the seal or the last rollback.
    /// The inner buffer is retained after commit, so this keeps the
    /// post-commit `close()` a no-op while any later change makes `commit`
    /// fail — including a same-size replacement, which a buffer-length
    /// comparison would miss.
    changed_since_seal: Option<bool>,
}

impl<B: SegmentedBackend> SegmentedWriter<B> {
    /// Record a buffer change; after sealing, it makes `commit` fail.
    fn mark_changed(&mut self) {
        if let Some(changed) = &mut self.changed_since_seal {
            *changed = true;
        }
    }

    /// Write the buffered vectors as the segment `segment_id`, and return
    /// its info, for the caller to register.
    ///
    /// The index's first segment file is written only once a manifest is on
    /// storage (Issue #1816), so a crash before its registration leaves a
    /// manifest, under which the next open sweeps the file, rather than a
    /// segment file without one, which the open refuses as a lost manifest.
    ///
    /// # Errors
    ///
    /// Returns an error if writing fails. The vectors stay buffered, and what
    /// was written of the segment is deleted, so that a full disk gets the
    /// space back.
    fn write_segment(&mut self) -> Result<ManagedSegmentInfo> {
        let manager = self.shared.core.manager();
        manager.publish_if_absent()?;
        if let Err(e) = self.inner.finalize().and_then(|()| self.inner.write()) {
            self.written.delete_failed_write(manager, &self.segment_id);
            return Err(e);
        }
        let vector_count = self.inner.vectors().len() as u64;
        // generation 0 → the manager stamps max+1; size_bytes 0 → measured
        // from storage when the segment is registered.
        Ok(ManagedSegmentInfo::new(
            self.segment_id.clone(),
            vector_count,
            0,
            0,
        ))
    }

    /// Seal the buffered vectors as this writer's segment and register it
    /// in the manifest, after the ones written since the last commit: the
    /// body of `commit` and of `commit_publishing_checkpoint`.
    ///
    /// With `publish`, the same save also publishes the pending WAL
    /// checkpoint, after the index's deletion bitmap is written (Issue
    /// #1810). The checkpoint is read first, before the segment and the
    /// bitmap are written, so every record up to it is in one of them, in a
    /// segment written earlier, or in one already registered.
    ///
    /// The writer counts as sealed only once the registration succeeds: a
    /// failed one leaves the manifest's list unchanged (Issue #1583), so a
    /// retry writes the last segment again and registers each once.
    fn seal(&mut self, publish: bool) -> Result<()> {
        if self.written.is_empty() && self.inner.vectors().is_empty() {
            return Ok(());
        }
        if let Some(changed) = self.changed_since_seal {
            if !changed {
                // Post-commit close(): the segment is already sealed and the
                // buffer is unchanged — nothing to do.
                return Ok(());
            }
            // See the struct docs: re-sealing a registered segment would
            // invert the newest-wins generation ordering.
            return Err(LaurusError::InvalidOperation(format!(
                "segment '{}' is already sealed; obtain a fresh writer for further changes",
                self.segment_id
            )));
        }
        let checkpoint = publish.then(|| self.shared.core.pending_wal_seq());
        let last = if self.inner.vectors().is_empty() {
            None
        } else {
            Some(self.write_segment()?)
        };
        self.written.register(&self.shared.core, last, checkpoint)?;
        self.changed_since_seal = Some(false);
        self.shared.reader_cache.invalidate(&self.segment_id);
        Ok(())
    }
}

impl<B: SegmentedBackend> fmt::Debug for SegmentedWriter<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SegmentedWriter")
            .field("shared", &self.shared)
            .field("segment_id", &self.segment_id)
            .field("inner", &self.inner)
            .field("written", &self.written)
            .field("changed_since_seal", &self.changed_since_seal)
            .finish()
    }
}

impl<B: SegmentedBackend> VectorIndexWriter for SegmentedWriter<B> {
    fn next_vector_id(&self) -> u64 {
        self.inner
            .next_vector_id()
            .max(self.written.next_vector_id())
    }

    fn build(
        &mut self,
        vectors: Vec<(u64, String, crate::vector::core::vector::Vector)>,
    ) -> Result<()> {
        self.add_vectors(vectors)
    }

    fn add_vectors(
        &mut self,
        vectors: Vec<(u64, String, crate::vector::core::vector::Vector)>,
    ) -> Result<()> {
        // Same-id upsert completion: the delete-first step marked the ids
        // so sealed copies stop matching; clear the marks so the NEW
        // copies are not shadowed by their own delete once this segment
        // seals. Revived stale copies are masked by newest-wins containment
        // at search and collapsed at merge.
        self.shared
            .core
            .unmark_deleted(vectors.iter().map(|(doc_id, _, _)| *doc_id))?;
        if !vectors.is_empty() {
            self.mark_changed();
        }
        self.inner.add_vectors(vectors)
    }

    fn finalize(&mut self) -> Result<()> {
        self.inner.finalize()
    }

    fn progress(&self) -> f32 {
        self.inner.progress()
    }

    fn estimated_memory_usage(&self) -> usize {
        self.inner.estimated_memory_usage()
    }

    fn vectors(&self) -> &[(u64, String, crate::vector::core::vector::Vector)] {
        self.inner.vectors()
    }

    fn write(&self) -> Result<()> {
        if self.inner.vectors().is_empty() {
            // Nothing buffered — sealing would create an empty segment file
            // per commit. The deletions are written by the commit that
            // follows, or by `persist_deletions` on the index.
            return Ok(());
        }
        // Writes the segment's primary file; manifest registration happens
        // in `commit()` and `commit_publishing_checkpoint()` (`&mut self`),
        // the latter being the store's entry point. A manifest is on storage
        // first, as for a seal (Issue #1816).
        self.shared.core.manager().publish_if_absent()?;
        self.inner.write()
    }

    fn has_storage(&self) -> bool {
        self.inner.has_storage()
    }

    /// Write a full buffer out as a segment for the next commit to register,
    /// and go on in a fresh one (see the type's docs). A sealed writer takes
    /// no more changes, so it does nothing.
    fn flush_if_full(&mut self) -> Result<()> {
        let (vectors, bytes) = (
            self.inner.vectors().len(),
            self.inner.estimated_memory_usage(),
        );
        if self.changed_since_seal.is_some() || !self.limits.buffer_is_full(vectors, bytes) {
            return Ok(());
        }
        // Made first, so that nothing can fail once the segment is written.
        let segment_id = self.shared.core.manager().generate_segment_id();
        let inner = B::new_segment_writer(&self.config, self.shared.core.storage(), &segment_id)?;
        let info = self.write_segment()?;
        self.written.push(info, self.inner.next_vector_id());
        self.segment_id = segment_id;
        self.inner = inner;
        Ok(())
    }

    fn delete_document(&mut self, doc_id: u64) -> Result<()> {
        // Upsert delete-first: remove any buffered copy AND mark the
        // shared bitmap so copies in sealed segments stop matching. A pure
        // delete stays marked; a following `add_vectors` with the same id
        // clears the mark.
        self.shared.core.mark_deleted(doc_id)?;
        // The inner writers report success whether or not the id was
        // buffered; only a shrunken buffer means a buffered copy was removed.
        let buffered = self.inner.vectors().len();
        let _ = self.inner.delete_document(doc_id);
        if self.inner.vectors().len() != buffered {
            self.mark_changed();
        }
        Ok(())
    }

    fn has_pending_changes(&self) -> bool {
        match self.changed_since_seal {
            Some(changed) => changed,
            None => {
                !self.written.is_empty()
                    || !self.inner.vectors().is_empty()
                    || B::writer_tracks_pending_changes(&self.inner)
            }
        }
    }

    /// The vectors of `field` buffered or written out since the last commit,
    /// without the documents the shared bitmap marks deleted (Issue #1902):
    /// a soft delete marks the bitmap and leaves the copy, and a put clears
    /// the mark of the document it buffers. The written segments are read
    /// from their files, and not kept in the reader cache, whose readers
    /// have the bitmap attached.
    fn holds_live_buffered_vector(&self, field: &str) -> Result<bool> {
        let bitmap = self.shared.core.bitmap()?;
        let live = |doc_id: u64| !bitmap.as_ref().is_some_and(|b| b.is_deleted(doc_id));
        let mut buffered = self.inner.vectors().iter();
        if buffered.any(|(doc_id, name, _)| name == field && live(*doc_id)) {
            return Ok(true);
        }
        for segment in self.written.segments() {
            let reader = self
                .shared
                .load_segment_reader(&self.config, segment, None)?;
            if reader
                .doc_ids_for_field(field)
                .iter()
                .any(|doc_id| live(*doc_id))
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn commit(&mut self) -> Result<()> {
        self.seal(false)
    }

    fn commit_publishing_checkpoint(&mut self) -> Result<()> {
        self.seal(true)
    }

    /// Discard the changes buffered since the last commit. A sealed writer
    /// stays sealed: its segment is registered, so a later change must still
    /// make `commit` fail, while `has_pending_changes` is `false` right after
    /// the rollback, which emptied the buffer.
    fn rollback(&mut self) -> Result<()> {
        // Rolled-back mutations are discarded, so the pending WAL
        // checkpoint must not keep covering their sequence numbers: roll
        // it back to the published value; their WAL records then stay
        // replayable.
        self.shared.core.rollback_pending_wal_seq();
        self.written.discard(self.shared.core.manager());
        self.inner.rollback()?;
        if let Some(changed) = &mut self.changed_since_seal {
            *changed = false;
        }
        Ok(())
    }

    fn pending_docs(&self) -> u64 {
        self.written.vector_count() + self.inner.pending_docs()
    }

    fn close(&mut self) -> Result<()> {
        if self.has_pending_changes() {
            self.commit()?;
        }
        self.inner.close()
    }

    fn is_closed(&self) -> bool {
        self.inner.is_closed()
    }

    fn build_reader(&self) -> Result<Arc<dyn VectorIndexReader>> {
        self.inner.build_reader()
    }
}

impl<B: SegmentedBackend> Drop for SegmentedWriter<B> {
    fn drop(&mut self) {
        // Backstop: dropping a writer whose buffered mutations were never
        // sealed discards the only in-process copy, while the pending WAL
        // checkpoint may already cover their sequence numbers — publishing
        // it later would hide the loss from recovery. Roll the pending
        // value back to the published checkpoint so those records stay
        // replayable. The store never drops a dirty writer (its
        // commit/optimize/add_field paths retain it on failure), so this
        // fires only on direct API use. The segments written since the last
        // commit are left as a crash leaves them, for the next open to
        // delete.
        if self.has_pending_changes() {
            self.shared.core.rollback_pending_wal_seq();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
    use crate::vector::index::config::{FlatIndexConfig, HnswIndexConfig};
    use crate::vector::index::hnsw::segmented::SegmentedHnswIndex;
    use crate::vector::index::segment::segmented_core::test_hooks::small_buffer;

    fn hnsw(dimension: usize, default_ef_search: Option<usize>) -> HnswIndexConfig {
        HnswIndexConfig {
            dimension,
            default_ef_search,
            ..Default::default()
        }
    }

    /// Issue #1494: `update_config` swaps the open index's
    /// `default_ef_search`, which `searcher()` copies into every segment
    /// searcher it builds (a search result cannot show the width: it is
    /// raised to at least `top_k`). A config for another kind of index, or
    /// with another dimension or distance, is refused and leaves the config
    /// as it was.
    #[test]
    fn update_config_swaps_the_search_width_and_refuses_another_layout() {
        use crate::vector::core::distance::DistanceMetric;

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = SegmentedHnswIndex::open_or_create(storage, "vec", hnsw(4, Some(16))).unwrap();

        index
            .update_config(VectorIndexTypeConfig::HNSW(hnsw(4, Some(300))))
            .unwrap();
        assert_eq!(index.config().default_ef_search, Some(300));

        let other_kind = VectorIndexTypeConfig::Flat(FlatIndexConfig {
            dimension: 4,
            ..Default::default()
        });
        let other_dimension = VectorIndexTypeConfig::HNSW(hnsw(8, Some(16)));
        let other_distance = VectorIndexTypeConfig::HNSW(HnswIndexConfig {
            distance_metric: DistanceMetric::Euclidean,
            ..hnsw(4, Some(16))
        });
        let accepted: Vec<&str> = [
            ("another kind", other_kind),
            ("another dimension", other_dimension),
            ("another distance", other_distance),
        ]
        .into_iter()
        .filter_map(|(case, config)| match index.update_config(config) {
            Err(LaurusError::InvalidArgument(_)) => None,
            _ => Some(case),
        })
        .collect();
        assert!(accepted.is_empty(), "not refused: {accepted:?}");
        assert_eq!(index.config().default_ef_search, Some(300));
    }

    /// Issue #1735: an `update_config` keeps the shared PQ codebook the index
    /// was opened with, under the same path. Under another, or none, it keeps
    /// what the new config has.
    #[test]
    fn update_config_keeps_the_codebook_of_the_same_path() {
        use crate::vector::core::quantization::PqParams;
        use crate::vector::index::pq_codebook::SharedPqCodebook;

        let codebook = |value: f32| {
            let params = PqParams::from_dim_and_m(4, 2).unwrap();
            Arc::new(SharedPqCodebook {
                params,
                codebook: vec![value; params.codebook_len()],
            })
        };
        let config = |path: Option<&str>, loaded: Option<Arc<SharedPqCodebook>>| HnswIndexConfig {
            pq_codebook_path: path.map(str::to_string),
            pq_codebook: loaded,
            ..hnsw(4, Some(16))
        };
        let opened = codebook(1.0);
        // (path, codebook of the new config, whether the opened one stays).
        let cases = [
            (Some("a.pqcb"), None, true),
            (Some("a.pqcb"), Some(codebook(2.0)), true),
            (Some("b.pqcb"), None, false),
            (Some("b.pqcb"), Some(codebook(2.0)), false),
            (None, None, false),
        ];
        for (path, loaded, stays) in cases {
            let storage: Arc<dyn Storage> =
                Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let index = SegmentedHnswIndex::open_or_create(
                storage,
                "vec",
                config(Some("a.pqcb"), Some(opened.clone())),
            )
            .unwrap();
            let new = config(path, loaded.clone());
            index
                .update_config(VectorIndexTypeConfig::HNSW(new))
                .unwrap();
            let expected = if stays {
                Some(&opened)
            } else {
                loaded.as_ref()
            };
            let current = index.config();
            assert_eq!(current.pq_codebook_path.as_deref(), path);
            assert_eq!(
                current.pq_codebook.as_ref().map(Arc::as_ptr),
                expected.map(Arc::as_ptr),
                "path {path:?}"
            );
        }
    }

    /// What a merging thread reports to the build that waits for it.
    #[derive(Debug)]
    enum MergeEvent {
        /// The merge's deletion of the replaced files waits for builds.
        Waiting,
        /// The merge returned.
        Finished(std::result::Result<(), String>),
    }

    /// The merge a test runs while a build is in progress.
    #[derive(Debug, Clone, Copy)]
    enum Merge {
        /// `optimize`: a full merge, whose cleanup deletes the sources'
        /// files and then forgets the marks of the documents it dropped.
        Full,
        /// `maybe_auto_compact` over ten segments: a tiered merge, which
        /// deletes the sources' files in `apply_merge`.
        Tiered,
    }

    fn kinds() -> Vec<(&'static str, VectorIndexTypeConfig)> {
        use crate::vector::index::config::IvfIndexConfig;

        vec![
            (
                "flat",
                VectorIndexTypeConfig::Flat(FlatIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
            ("hnsw", VectorIndexTypeConfig::HNSW(hnsw(2, None))),
            (
                "ivf",
                VectorIndexTypeConfig::IVF(IvfIndexConfig {
                    dimension: 2,
                    n_clusters: 1,
                    n_probe: 1,
                    ..Default::default()
                }),
            ),
        ]
    }

    /// [`kinds`], with segments of at most `limit` vectors out of a merge,
    /// and the compaction of a commit at a third of the documents deleted.
    fn kinds_limited_to(limit: u64) -> Vec<(&'static str, VectorIndexTypeConfig)> {
        let mut kinds = kinds();
        for (_, config) in &mut kinds {
            macro_rules! limit {
                ($config:expr) => {{
                    $config.max_vectors_per_segment = limit;
                    $config.auto_compaction = true;
                    $config.compaction_threshold = 0.33;
                }};
            }
            match config {
                VectorIndexTypeConfig::Flat(config) => limit!(config),
                VectorIndexTypeConfig::HNSW(config) => limit!(config),
                VectorIndexTypeConfig::IVF(config) => limit!(config),
                other => panic!("not a segmented kind: {other:?}"),
            }
        }
        kinds
    }

    /// Open, or create, the index of the kind `config` is for over `storage`.
    fn open_index(
        storage: Arc<dyn Storage>,
        config: VectorIndexTypeConfig,
    ) -> Box<dyn IndexUnderTest> {
        use crate::vector::index::flat::segmented::SegmentedFlatIndex;
        use crate::vector::index::ivf::segmented::SegmentedIvfIndex;

        macro_rules! open {
            ($index:ty, $config:expr) => {
                Box::new(Arc::new(
                    <$index>::open_or_create(storage, "vec", $config).unwrap(),
                ))
            };
        }
        match config {
            VectorIndexTypeConfig::Flat(config) => open!(SegmentedFlatIndex, config),
            VectorIndexTypeConfig::HNSW(config) => open!(SegmentedHnswIndex, config),
            VectorIndexTypeConfig::IVF(config) => open!(SegmentedIvfIndex, config),
            other => panic!("not a segmented kind: {other:?}"),
        }
    }

    /// Run `check` on a new index of the kind `config` is for, over memory
    /// storage.
    fn with_index(
        config: VectorIndexTypeConfig,
        check: impl FnOnce(Arc<dyn Storage>, &dyn IndexUnderTest),
    ) {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        check(storage.clone(), &*open_index(storage, config));
    }

    /// The index a test drives, whatever its backend.
    trait IndexUnderTest {
        fn index(&self) -> Arc<dyn VectorIndex>;
        fn segment_ids(&self) -> Vec<String>;
        /// How many vectors each segment holds, the most first.
        fn segment_sizes(&self) -> Vec<u64>;
        fn caches_reader(&self, segment_id: &str) -> bool;
        fn deleted_count(&self) -> u64;
        /// The deletions, once there was one.
        fn deletions(&self) -> Arc<DeletionBitmap>;
        /// How many vectors, and how many bytes, fill the buffer of a writer.
        fn buffer_limits(&self) -> (usize, usize);
    }

    impl<B: SegmentedBackend> IndexUnderTest for Arc<SegmentedIndex<B>> {
        fn index(&self) -> Arc<dyn VectorIndex> {
            Arc::clone(self) as Arc<dyn VectorIndex>
        }

        fn segment_ids(&self) -> Vec<String> {
            self.shared
                .core
                .manager()
                .list_segments()
                .into_iter()
                .map(|s| s.segment_id)
                .collect()
        }

        fn segment_sizes(&self) -> Vec<u64> {
            let segments = self.shared.core.manager().list_segments();
            let mut sizes: Vec<u64> = segments.iter().map(|s| s.vector_count).collect();
            sizes.sort_unstable_by(|a, b| b.cmp(a));
            sizes
        }

        fn caches_reader(&self, segment_id: &str) -> bool {
            self.shared.reader_cache.contains(segment_id)
        }

        fn deleted_count(&self) -> u64 {
            self.shared.core.deleted_count().unwrap()
        }

        fn deletions(&self) -> Arc<DeletionBitmap> {
            self.shared.core.bitmap().unwrap().unwrap()
        }

        fn buffer_limits(&self) -> (usize, usize) {
            let limits = self.shared.core.buffer_limits();
            (limits.max_buffered_vectors, limits.max_buffer_memory)
        }
    }

    /// Commit documents `ids`, each in a segment of its own, with vector
    /// `[id, 1]` in field `vec`.
    fn commit_one_per_segment(index: &dyn VectorIndex, ids: impl IntoIterator<Item = u64>) {
        use crate::vector::core::vector::Vector;

        for id in ids {
            let mut writer = index.writer().unwrap();
            writer
                .add_vectors(vec![(
                    id,
                    "vec".to_string(),
                    Vector::new(vec![id as f32, 1.0]),
                )])
                .unwrap();
            writer.commit().unwrap();
        }
    }

    /// The ids of the segments that have files on `storage`.
    fn segment_files(storage: &Arc<dyn Storage>) -> std::collections::BTreeSet<String> {
        storage
            .list_files()
            .unwrap()
            .into_iter()
            .filter(|file| file.starts_with("segment_"))
            .map(|file| file.split('.').next().unwrap_or_default().to_string())
            .collect()
    }

    /// Add document `id` with the unit vector at `degrees` in field `vec`, as
    /// a put does: write a full buffer out, delete the document, then add it.
    fn put(writer: &mut dyn VectorIndexWriter, id: u64, degrees: u64) {
        use crate::vector::core::vector::Vector;

        let (sin, cos) = (degrees as f32).to_radians().sin_cos();
        writer.flush_if_full().unwrap();
        writer.delete_document(id).unwrap();
        writer
            .add_vectors(vec![(id, "vec".to_string(), Vector::new(vec![cos, sin]))])
            .unwrap();
    }

    /// The documents a reader of `index` finds, in id order, each with the
    /// degrees [`put`] gave it.
    fn documents(index: &dyn VectorIndex) -> Vec<(u64, u64)> {
        let reader = index.reader().unwrap();
        let mut ids = reader.doc_ids_for_field("vec").to_vec();
        ids.sort_unstable();
        ids.into_iter()
            .map(|id| {
                let vector = reader.get_vector(id, "vec").unwrap().unwrap();
                let degrees = vector.data[1].atan2(vector.data[0]).to_degrees();
                (id, degrees.round() as u64)
            })
            .collect()
    }

    /// Issue #630: a full buffer is written out as a segment, whichever of
    /// its limits it reached, which no reader sees until a commit registers
    /// it with the others.
    #[test]
    fn a_full_buffer_is_written_out_and_seen_after_the_commit() {
        for (limit, vectors, bytes) in [("vectors", 2, usize::MAX), ("bytes", usize::MAX, 1)] {
            let _limits = small_buffer(vectors, bytes);
            // How many of five documents the last buffer holds.
            let left = if limit == "vectors" { 1 } else { 0 };
            for (kind, config) in kinds() {
                let case = format!("{kind}, {limit}");
                with_index(config, |storage, under_test| {
                    let index = under_test.index();
                    let mut writer = index.writer().unwrap();
                    for id in 1..=5 {
                        put(&mut *writer, id, id);
                    }
                    // The next put has no vector, so it leaves the buffer it
                    // finds full empty.
                    writer.flush_if_full().unwrap();

                    let written = segment_files(&storage);
                    assert_eq!(writer.vectors().len(), left, "{case}");
                    assert_eq!(writer.pending_docs(), 5, "{case}");
                    assert_eq!(writer.next_vector_id(), 6, "{case}");
                    assert!(writer.has_pending_changes(), "{case}");
                    assert_eq!(written.len(), if left == 1 { 2 } else { 5 }, "{case}");
                    assert!(under_test.segment_ids().is_empty(), "{case}");
                    assert!(documents(&*index).is_empty(), "{case}");

                    writer.commit().unwrap();
                    let expected: Vec<_> = (1..=5).map(|id| (id, id)).collect();
                    assert_eq!(documents(&*index), expected, "{case}");
                    assert_eq!(
                        under_test.segment_ids().len(),
                        written.len() + left,
                        "{case}"
                    );
                    assert!(!writer.has_pending_changes(), "{case}");
                    assert_eq!(writer.pending_docs(), 0, "{case}");
                });
            }
        }
    }

    /// Issue #630: a document written out before the commit is deleted and
    /// replaced like a buffered one, and `holds_live_buffered_vector` counts
    /// it until then.
    #[test]
    fn a_document_written_out_before_the_commit_is_deleted_and_replaced() {
        let _limits = small_buffer(1, usize::MAX);
        for (kind, config) in kinds() {
            with_index(config, |_, under_test| {
                let index = under_test.index();
                let mut writer = index.writer().unwrap();
                for id in 1..=3 {
                    put(&mut *writer, id, id);
                }
                put(&mut *writer, 2, 90);
                writer.flush_if_full().unwrap();
                assert!(writer.vectors().is_empty(), "{kind}");
                assert!(writer.holds_live_buffered_vector("vec").unwrap(), "{kind}");
                assert!(
                    !writer.holds_live_buffered_vector("other").unwrap(),
                    "{kind}"
                );
                // Once by the writer, as a put of the same id does, and once
                // by the index, as a delete does.
                writer.delete_document(1).unwrap();
                index.soft_delete_document(3).unwrap();
                assert!(writer.holds_live_buffered_vector("vec").unwrap(), "{kind}");

                writer.commit().unwrap();
                assert_eq!(documents(&*index), [(2, 90)], "{kind}");

                let mut writer = index.writer().unwrap();
                put(&mut *writer, 4, 4);
                writer.flush_if_full().unwrap();
                index.soft_delete_document(4).unwrap();
                assert!(!writer.holds_live_buffered_vector("vec").unwrap(), "{kind}");
            });
        }
    }

    /// Issue #630: a rollback discards the segments written out since the
    /// last commit, and their files.
    #[test]
    fn a_rollback_discards_the_segments_written_out() {
        let _limits = small_buffer(1, usize::MAX);
        for (kind, config) in kinds() {
            with_index(config, |storage, under_test| {
                let index = under_test.index();
                let mut writer = index.writer().unwrap();
                put(&mut *writer, 1, 1);
                writer.commit().unwrap();
                let committed = segment_files(&storage);

                let mut writer = index.writer().unwrap();
                for id in 2..=4 {
                    put(&mut *writer, id, id);
                }
                assert_eq!(segment_files(&storage).len(), committed.len() + 2, "{kind}");
                writer.rollback().unwrap();
                assert_eq!(segment_files(&storage), committed, "{kind}");
                assert!(writer.vectors().is_empty(), "{kind}");
                assert_eq!(writer.next_vector_id(), 0, "{kind}");

                put(&mut *writer, 5, 5);
                writer.commit().unwrap();
                assert_eq!(documents(&*index), [(1, 1), (5, 5)], "{kind}");
            });
        }
    }

    /// Issue #630: the merges after a commit go on until no tier is full,
    /// since one commit can register the segments of several.
    #[test]
    fn a_commit_of_many_segments_is_merged_until_no_tier_is_full() {
        const DOCUMENTS: u64 = 35;

        let _limits = small_buffer(1, usize::MAX);
        for (kind, config) in kinds() {
            with_index(config, |storage, under_test| {
                let index = under_test.index();
                let mut writer = index.writer().unwrap();
                for id in 1..=DOCUMENTS {
                    put(&mut *writer, id, id);
                }
                writer.commit().unwrap();
                assert_eq!(under_test.segment_ids().len(), DOCUMENTS as usize, "{kind}");

                assert!(index.maybe_auto_compact().unwrap(), "{kind}");
                // Three merges of ten segments, and the five left.
                assert_eq!(under_test.segment_ids().len(), 8, "{kind}");
                assert_eq!(segment_files(&storage).len(), 8, "{kind}");
                assert!(!index.maybe_auto_compact().unwrap(), "{kind}");
                let expected: Vec<_> = (1..=DOCUMENTS).map(|id| (id, id)).collect();
                assert_eq!(documents(&*index), expected, "{kind}");
            });
        }
    }

    /// Issue #630: the buffer of a writer is full at 100,000 vectors, of
    /// which a tier of ten fits in one merged segment, or at 256 MiB.
    #[test]
    fn the_limits_of_a_buffer_are_the_documented_ones() {
        for (kind, config) in kinds() {
            with_index(config, |_, under_test| {
                assert_eq!(under_test.buffer_limits(), (100_000, 256 << 20), "{kind}");
            });
        }
    }

    /// Commit documents `ids`, each in a segment of its own and at as many
    /// degrees as its id.
    fn commit_degrees(index: &dyn VectorIndex, ids: impl IntoIterator<Item = u64>) {
        for id in ids {
            let mut writer = index.writer().unwrap();
            put(&mut *writer, id, id);
            writer.commit().unwrap();
        }
    }

    /// Issue #630: a full merge, whether asked for or run by a commit that
    /// finds enough documents deleted, writes no segment over the limit. It
    /// brings no deleted or replaced document back, and a later change of a
    /// document in any of its segments wins over it.
    #[test]
    fn a_full_merge_writes_no_segment_over_the_limit() {
        for by_commit in [false, true] {
            for (kind, config) in kinds_limited_to(3) {
                let case = format!("{kind}, by a commit: {by_commit}");
                with_index(config.clone(), |storage, under_test| {
                    let index = under_test.index();
                    commit_degrees(&*index, 1..=9);
                    let mut writer = index.writer().unwrap();
                    put(&mut *writer, 4, 80);
                    writer.commit().unwrap();
                    drop(writer);
                    index.soft_delete_document(2).unwrap();
                    if by_commit {
                        assert!(!index.maybe_auto_compact().unwrap(), "{case}");
                        for id in [7, 9, 1] {
                            index.soft_delete_document(id).unwrap();
                        }
                        assert!(index.maybe_auto_compact().unwrap(), "{case}");
                    } else {
                        index.optimize().unwrap();
                    }

                    let mut expected = vec![(3, 3), (4, 80), (5, 5), (6, 6), (8, 8)];
                    let mut sizes = vec![3, 2];
                    if !by_commit {
                        expected.extend([(1, 1), (7, 7), (9, 9)]);
                        expected.sort_unstable();
                        sizes = vec![3, 3, 2];
                    }
                    assert_eq!(under_test.segment_sizes(), sizes, "{case}");
                    let ids = under_test.segment_ids();
                    assert_eq!(segment_files(&storage), ids.into_iter().collect(), "{case}");
                    assert_eq!(under_test.deleted_count(), 0, "{case}");
                    assert_eq!(documents(&*index), expected, "{case}");

                    let mut writer = index.writer().unwrap();
                    for change in &mut expected {
                        change.1 += 90;
                        put(&mut *writer, change.0, change.1);
                    }
                    writer.commit().unwrap();
                    index.persist_deletions().unwrap();
                    assert_eq!(documents(&*index), expected, "{case}, replaced");
                    let reopened = open_index(storage, config);
                    assert_eq!(documents(&*reopened.index()), expected, "{case}, reopened");
                });
            }
        }
    }

    /// Issue #630: a merge the number of segments calls for writes one
    /// segment, over the limit or not, or the number would not go down.
    #[test]
    fn a_merge_past_the_most_segments_is_not_split() {
        for (kind, config) in kinds_limited_to(3) {
            with_index(config, |_, under_test| {
                let index = under_test.index();
                commit_degrees(&*index, 1..=101);
                assert!(index.maybe_auto_compact().unwrap(), "{kind}");
                let sizes = under_test.segment_sizes();
                assert_eq!((sizes.len(), sizes[0], sizes[1]), (92, 10, 1), "{kind}");
            });
        }
    }

    /// Issue #630: when a full merge cannot write one of its segments, or
    /// cannot publish them, the index stays as it was, and the segments it
    /// wrote are deleted. Otherwise a full disk would not get the space back,
    /// and the index a failed rebuild leaves in use, which gives the same ids
    /// to its next segments, would load them.
    #[test]
    fn a_full_merge_that_fails_leaves_the_index_as_it_was() {
        use crate::storage::manifest::test_support::FailSyncAfterRename;

        for (kind, config) in kinds_limited_to(2) {
            // The merge writes segments 5, 6 and 7, after the five sources.
            let second: &'static str = Box::leak(format!("segment_000006.{kind}").into_boxed_str());
            for target in [second, "segments.json"] {
                let case = format!("{kind}, {target}");
                let faults = Arc::new(FailSyncAfterRename::new(
                    Arc::new(MemoryStorage::new(MemoryStorageConfig::default())),
                    target,
                ));
                let storage: Arc<dyn Storage> = faults.clone();
                let under_test = open_index(storage.clone(), config.clone());
                let index = under_test.index();
                commit_degrees(&*index, 0..5);
                index.soft_delete_document(1).unwrap();
                let sources = under_test.segment_ids();
                let expected = [(0, 0), (2, 2), (3, 3), (4, 4)];

                faults.fail_rename.store(true, Ordering::SeqCst);
                faults.armed.store(true, Ordering::SeqCst);
                index.optimize().unwrap_err();
                assert_eq!(faults.failures.load(Ordering::SeqCst), 1, "{case}");
                faults.armed.store(false, Ordering::SeqCst);

                assert_eq!(under_test.segment_ids(), sources, "{case}");
                assert_eq!(under_test.deleted_count(), 1, "{case}");
                assert_eq!(documents(&*index), expected, "{case}");
                let files = segment_files(&storage);
                assert_eq!(files, sources.into_iter().collect(), "{case}");

                index.optimize().unwrap();
                assert_eq!(under_test.segment_sizes(), [2, 2], "{case}");
                assert_eq!(under_test.deleted_count(), 0, "{case}");
                assert_eq!(documents(&*index), expected, "{case}");
            }
        }
    }

    /// Issue #630: rebuilding a field under another kind, which merges its
    /// segments through an index of that kind, splits its output too, and
    /// replaces every segment of the old kind.
    #[test]
    fn a_rebuild_under_another_kind_is_split_at_the_limit() {
        for (old, old_config) in kinds() {
            for (new, config) in kinds_limited_to(2) {
                let case = format!("{old} to {new}");
                with_index(old_config.clone(), |storage, under_test| {
                    let index = under_test.index();
                    commit_degrees(&*index, 1..=6);
                    index.soft_delete_document(5).unwrap();
                    index.persist_deletions().unwrap();

                    let rebuilt = open_index(storage.clone(), config);
                    let cleanup = rebuilt.index().publish_full_merge().unwrap();
                    assert!(cleanup.run().is_none(), "{case}");
                    assert_eq!(rebuilt.segment_sizes(), [2, 2, 1], "{case}");
                    assert_eq!(rebuilt.index().segments_of_other_kinds(), 0, "{case}");
                    assert_eq!(
                        documents(&*rebuilt.index()),
                        [(1, 1), (2, 2), (3, 3), (4, 4), (6, 6)],
                        "{case}"
                    );
                    assert_eq!(segment_files(&storage).len(), 3, "{case}");
                });
            }
        }
    }

    /// Issue #630: a field whose rebuild failed goes on with its old index,
    /// whose next segment has the id of the first one the rebuild wrote. It
    /// holds only what the old index writes into it.
    #[test]
    fn a_failed_rebuild_leaves_no_segment_the_old_index_would_load() {
        use crate::storage::manifest::test_support::FailSyncAfterRename;

        for (kind, config) in kinds_limited_to(2) {
            let faults = Arc::new(FailSyncAfterRename::new(
                Arc::new(MemoryStorage::new(MemoryStorageConfig::default())),
                "segments.json",
            ));
            let storage: Arc<dyn Storage> = faults.clone();
            let old = open_index(storage.clone(), config.clone());
            let index = old.index();
            commit_degrees(&*index, 1..=3);

            let rebuilt = open_index(storage, config).index();
            faults.fail_rename.store(true, Ordering::SeqCst);
            faults.armed.store(true, Ordering::SeqCst);
            assert!(rebuilt.publish_full_merge().is_err(), "{kind}");
            faults.armed.store(false, Ordering::SeqCst);

            commit_degrees(&*index, [4]);
            assert_eq!(old.segment_sizes(), [1, 1, 1, 1], "{kind}");
            let expected = [(1, 1), (2, 2), (3, 3), (4, 4)];
            assert_eq!(documents(&*index), expected, "{kind}");
        }
    }

    /// Issue #630: segments of at most no vector are refused.
    #[test]
    fn an_index_refuses_a_limit_of_no_vector_a_segment() {
        let storage = || Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        for (limit, opens) in [(0, false), (1, true)] {
            let config = HnswIndexConfig {
                max_vectors_per_segment: limit,
                ..hnsw(2, None)
            };
            let opened = SegmentedHnswIndex::open_or_create(storage(), "vec", config);
            assert_eq!(opened.is_ok(), opens, "limit {limit}");
        }
    }

    fn query() -> crate::vector::search::searcher::VectorIndexQuery {
        use crate::vector::core::vector::Vector;

        crate::vector::search::searcher::VectorIndexQuery::new(Vector::new(vec![1.0, 1.0]))
            .field_name("vec".to_string())
            .top_k(20)
    }

    /// Issue #1678: a searcher build that listed the segments a merge
    /// replaces loads their readers while the merge waits to delete their
    /// files, and its search succeeds.
    ///
    /// Right after the build lists the segments, a hook runs the merge on
    /// another thread and waits for its first event. The merge publishes,
    /// then its deletion finds the build holding the gate, reports
    /// `Waiting` and waits; the build then loads every listed segment.
    /// Without the gate the merge would finish, deleting the files, before
    /// the build loads them. Afterwards only the merged segment's files are
    /// left, and no replaced segment's reader stays cached.
    #[test]
    fn a_build_that_listed_the_segments_a_merge_replaces_loads_them() {
        use std::cell::RefCell;
        use std::rc::Rc;
        use std::sync::mpsc;
        use std::time::Duration;

        use crate::vector::index::segment::manager::test_hooks;

        let mut failures = Vec::new();
        let cases = kinds()
            .into_iter()
            .map(|(kind, config)| (kind, config, Merge::Full))
            .chain(
                kinds()
                    .into_iter()
                    .take(1)
                    .map(|(kind, config)| (kind, config, Merge::Tiered)),
            );
        for (kind, config, merge) in cases {
            let case = format!("{kind}, {merge:?} merge");
            with_index(config, |storage, under_test| {
                let index = under_test.index();
                let count = match merge {
                    Merge::Full => 3,
                    Merge::Tiered => 10,
                };
                commit_one_per_segment(index.as_ref(), 1..=count);
                index.soft_delete_document(2).unwrap();
                let sources = under_test.segment_ids();

                let first = Rc::new(RefCell::new(None));
                let merger = Rc::new(RefCell::new(None));
                {
                    let index = Arc::clone(&index);
                    let first = Rc::clone(&first);
                    let merger = Rc::clone(&merger);
                    test_hooks::set_after_listing(move || {
                        let (events, received) = mpsc::channel();
                        let handle = std::thread::spawn(move || {
                            let waiting = events.clone();
                            test_hooks::set_when_deletion_waits(move || {
                                let _ = waiting.send(MergeEvent::Waiting);
                            });
                            let result = match merge {
                                Merge::Full => index.optimize(),
                                Merge::Tiered => index.maybe_auto_compact().and_then(|merged| {
                                    if merged {
                                        Ok(())
                                    } else {
                                        Err(LaurusError::internal("no tiered merge ran"))
                                    }
                                }),
                            };
                            let _ = events
                                .send(MergeEvent::Finished(result.map_err(|e| e.to_string())));
                        });
                        *first.borrow_mut() = received.recv_timeout(Duration::from_secs(60)).ok();
                        *merger.borrow_mut() = Some((handle, received));
                    });
                }

                match index
                    .searcher()
                    .and_then(|searcher| searcher.search(&query()))
                {
                    Ok(results) => {
                        let ids: Vec<u64> = results.results.iter().map(|r| r.doc_id).collect();
                        if ids.is_empty() || ids.iter().any(|id| *id == 2 || *id > count) {
                            failures.push(format!(
                                "{case}: the search returned {ids:?}, expected live documents \
                                 among 1 to {count} but 2"
                            ));
                        }
                    }
                    Err(e) => failures.push(format!("{case}: the search failed: {e}")),
                }

                let Some((handle, received)) = merger.borrow_mut().take() else {
                    failures.push(format!("{case}: the hook after the listing did not run"));
                    return;
                };
                handle.join().unwrap();
                let events: Vec<MergeEvent> = first
                    .borrow_mut()
                    .take()
                    .into_iter()
                    .chain(received.try_iter())
                    .collect();
                if !matches!(
                    events.as_slice(),
                    [MergeEvent::Waiting, MergeEvent::Finished(Ok(()))]
                ) {
                    failures.push(format!(
                        "{case}: the merge reported {events:?}, expected it to wait for the \
                         build and then succeed"
                    ));
                }
                let left = segment_files(&storage);
                if left.len() != 1 || sources.iter().any(|id| left.contains(id)) {
                    failures.push(format!(
                        "{case}: segment files {left:?} are left, expected only the merged \
                         one, none of {sources:?}"
                    ));
                }
                let cached: Vec<&String> = sources
                    .iter()
                    .filter(|id| under_test.caches_reader(id))
                    .collect();
                if !cached.is_empty() {
                    failures.push(format!(
                        "{case}: the readers of replaced segments {cached:?} stay cached"
                    ));
                }
            });
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// Issue #1678: a build pairs its readers with the deletion bitmap they
    /// were loaded with. A full merge that ends between the build's loads
    /// and its use of the bitmap forgets the marks of the documents it
    /// dropped, which the readers of the replaced segments still hold; the
    /// reader and the searcher built must still leave those documents out.
    #[test]
    fn a_build_pairs_its_readers_with_the_marks_they_were_loaded_with() {
        use std::cell::RefCell;
        use std::rc::Rc;

        use crate::vector::index::segment::manager::test_hooks;

        let failures = Rc::new(RefCell::new(Vec::new()));
        for (kind, config) in kinds() {
            for build in ["reader", "searcher"] {
                let case = format!("{kind}, {build}");
                with_index(config.clone(), |_, under_test| {
                    let index = under_test.index();
                    commit_one_per_segment(index.as_ref(), 1..=3);
                    index.soft_delete_document(2).unwrap();
                    {
                        let index = Arc::clone(&index);
                        let failures = Rc::clone(&failures);
                        let case = case.clone();
                        test_hooks::set_after_build(move || {
                            if let Err(e) = index.optimize() {
                                failures
                                    .borrow_mut()
                                    .push(format!("{case}: the merge failed: {e}"));
                            }
                        });
                    }
                    let live = match build {
                        "reader" => index.reader().and_then(|reader| {
                            Ok(reader.vector_ids()?.into_iter().map(|(id, _)| id).collect())
                        }),
                        _ => index.searcher().and_then(|searcher| {
                            let count = searcher.count(query())?;
                            Ok(vec![count])
                        }),
                    };
                    let mut failures = failures.borrow_mut();
                    if under_test.deleted_count() != 0 {
                        failures.push(format!("{case}: the merge kept the marks"));
                    }
                    match (build, live) {
                        ("reader", Ok(mut ids)) => {
                            ids.sort_unstable();
                            if ids != [1, 3] {
                                failures.push(format!(
                                    "{case}: the reader lists {ids:?}, expected [1, 3]"
                                ));
                            }
                        }
                        (_, Ok(count)) => {
                            if count != [2] {
                                failures.push(format!(
                                    "{case}: the searcher counts {count:?}, expected 2"
                                ));
                            }
                        }
                        (_, Err(e)) => failures.push(format!("{case}: the build failed: {e}")),
                    }
                });
            }
        }
        let failures = failures.borrow();
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// Commit documents `1..=count` in two segments of the same size, each at
    /// as many degrees as its id.
    fn commit_in_two_segments(index: &dyn VectorIndex, count: u64) {
        for ids in [1..=count / 2, count / 2 + 1..=count] {
            let mut writer = index.writer().unwrap();
            ids.for_each(|id| put(&mut *writer, id, id));
            writer.commit().unwrap();
        }
    }

    /// The ids of the documents that a search finds, in order.
    fn found(
        searcher: &dyn crate::vector::search::searcher::VectorIndexSearcher,
        request: &crate::vector::search::searcher::VectorIndexQuery,
    ) -> Vec<u64> {
        let results = searcher.search(request).unwrap().results;
        let mut ids: Vec<u64> = results.into_iter().map(|hit| hit.doc_id).collect();
        ids.sort_unstable();
        ids
    }

    /// Issue #2137: searches and a count end while another thread changes the
    /// deletions, and leave the deleted documents out.
    #[test]
    fn a_search_does_not_wait_for_a_change_of_the_deletions() {
        use std::sync::mpsc;
        use std::time::Duration;

        use crate::vector::search::filter_set::FilterSet;

        let mut failures = Vec::new();
        for (kind, config) in kinds() {
            with_index(config, |_, under_test| {
                let index = under_test.index();
                commit_in_two_segments(&*index, 20);
                index.soft_delete_document(3).unwrap();
                let searcher = index.searcher().unwrap();
                let allowed = Arc::new(FilterSet::from_doc_ids(&[2, 3, 4, 15]));
                let live: Vec<u64> = (1..=20).filter(|&id| id != 3).collect();
                let searches = [
                    ("a search", query(), live),
                    ("a filtered search", query().filter(allowed), vec![2, 4, 15]),
                ];

                let (report, reports) = mpsc::channel();
                let deletions = under_test.deletions();
                let changing = deletions.deleted_docs.write().unwrap();
                std::thread::scope(|scope| {
                    scope.spawn(|| {
                        for (_, request, _) in &searches {
                            let ids = found(&*searcher, request);
                            report.send((ids.len() as u64, ids)).unwrap();
                        }
                        let count = searcher.count(query()).unwrap();
                        report.send((count, Vec::new())).unwrap();
                    });
                    let searches = searches
                        .iter()
                        .map(|(name, _, ids)| (*name, (ids.len() as u64, ids.clone())));
                    for (name, expected) in searches.chain([("a count", (19, Vec::new()))]) {
                        let timeout = Duration::from_secs(10);
                        let report = reports.recv_timeout(timeout);
                        if report.as_ref() != Ok(&expected) {
                            failures.push(format!("{kind}, {name}: {report:?}"));
                            break;
                        }
                    }
                    drop(changing);
                });
            });
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// Issue #2137: no search finds a document whose deletion ended before
    /// the search began, while further documents are deleted.
    #[test]
    fn a_deletion_is_seen_by_the_next_search() {
        use std::sync::atomic::AtomicU64;

        const DOCUMENTS: u64 = 200;
        const DELETED: u64 = 100;

        for (kind, config) in kinds() {
            with_index(config, |_, under_test| {
                let index = under_test.index();
                commit_in_two_segments(&*index, DOCUMENTS);
                let searcher = index.searcher().unwrap();
                let request = query().top_k(DOCUMENTS as usize);
                let deleted = AtomicU64::new(0);
                std::thread::scope(|scope| {
                    for _ in 0..3 {
                        scope.spawn(|| {
                            loop {
                                let before = deleted.load(Ordering::Acquire);
                                let ids = found(&*searcher, &request);
                                let gone = ids.iter().find(|&&id| id <= before);
                                assert_eq!(gone, None, "{kind}, {before} deleted");
                                if before == DELETED {
                                    break;
                                }
                            }
                        });
                    }
                    for id in 1..=DELETED {
                        index.soft_delete_document(id).unwrap();
                        deleted.store(id, Ordering::Release);
                    }
                });
                let live: Vec<u64> = (DELETED + 1..=DOCUMENTS).collect();
                assert_eq!(found(&*searcher, &request), live, "{kind}");
            });
        }
    }
}
