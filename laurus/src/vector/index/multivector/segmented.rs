//! The multi-vector index: segment-per-commit storage of per-document token
//! vectors (Issue #1177).
//!
//! Each commit seals the buffered documents into one LMV1 segment and
//! registers it in the shared segment manifest. A buffer that fills up
//! before the commit is written as a segment of its own, which the commit
//! registers too (Issue #630). Segment counts in the manifest are
//! **document** counts, so the merge policy and the compaction ratio
//! (deleted documents / documents) work in documents.
//!
//! Deletions are logical: a document-level bitmap in `SegmentedCore`,
//! consulted at lookup time. A newer segment's copy of a document shadows
//! older ones. Merges drop deleted documents and stale copies, and copy the
//! surviving payloads without re-encoding them when they are already
//! encoded the way the merged segment is.
//!
//! A field with a `pool_factor` above 1 pools every document's token
//! vectors as they are buffered (see [`TokenPooling`]) and marks them in
//! the segment's document table with that factor. A merge pools the
//! documents still marked as ingested, which is how turning pooling on for
//! an existing field (a Reindex) pools its stored vectors, and leaves
//! pooled documents alone.
//!
//! A field configured for [`MultiVectorStorage::Binary`] learns its
//! `BinaryParams` once, from the first flush or merge that holds at least
//! `BinaryParams::MIN_TRAINING_ROWS` token vectors, and encodes every
//! later segment with them. The writer keeps what it learned from a full
//! buffer until the commit registers that segment, and encodes the ones it
//! writes meanwhile the same way. Segments written before the parameters are
//! known are stored as `INTERIM_KIND` and converted by a later merge.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;

use crate::embedding::embedder::Embedder;
use crate::error::{LaurusError, Result};
use crate::maintenance::deletion::DeletionBitmap;
use crate::storage::Storage;
use crate::vector::core::distance::DistanceMetric;
use crate::vector::core::field::multi_vector_params_error;
use crate::vector::core::multi_vector::{BinaryParams, MultiVectorStorage, OwnedCodec};
use crate::vector::core::token_pooling::{
    POOLING_BUDGET_BYTES, PooledTokens, TokenPooling, pool_windows, pooled_count, pooling_bytes,
};
use crate::vector::core::vector::Vector;
use crate::vector::index::config::{MultiVectorIndexConfig, VectorIndexTypeConfig};
use crate::vector::index::multivector::LAYOUT;
use crate::vector::index::multivector::format::{self, DocEntry, SegmentReader, write_segment};
use crate::vector::index::multivector::reader::{
    MultiVectorReaderFacade, MultiVectorSearcher, MultiVectorSnapshot,
};
use crate::vector::index::segment::field_record::{FieldRecord, check_field_record};
use crate::vector::index::segment::manager::{
    ManagedSegmentInfo, MergeCandidate, SegmentManager, SegmentManagerConfig,
};
use crate::vector::index::segment::merge_policy::TieredMergePolicy;
use crate::vector::index::segment::reader_cache::{ReadersWithBitmap, SegmentedReaderCache};
use crate::vector::index::segment::segmented_core::{SegmentedCore, SourceFiles, WrittenSegments};
use crate::vector::index::{MergeCleanup, VectorIndex, VectorIndexStats};
use crate::vector::reader::VectorIndexReader;
use crate::vector::search::searcher::VectorIndexSearcher;
use crate::vector::writer::{FieldVectors, VectorIndexWriter, VectorIndexWriterConfig};

/// Element kind of the segments a `Binary` field writes before it has
/// learned its parameters.
const INTERIM_KIND: MultiVectorStorage = MultiVectorStorage::F16;

/// What a field knows about its [`BinaryParams`].
#[derive(Debug, Default)]
enum BinaryState {
    /// Not looked up in the sealed segments yet.
    #[default]
    NotLoaded,
    /// No sealed segment holds parameters.
    Absent,
    /// The parameters every new `Binary` segment is encoded with: those of
    /// the sealed `Binary` segments.
    Known(Arc<BinaryParams>),
}

/// State shared by the index handle and its writers.
#[derive(Debug)]
struct Shared {
    core: SegmentedCore,
    readers: SegmentedReaderCache<SegmentReader>,
    config: MultiVectorIndexConfig,
    /// The field's `Binary` parameters; unused for other kinds. A commit and
    /// a merge hold it from choosing a segment's encoding until the segment
    /// is registered, so the two cannot learn different parameter sets. Lock
    /// order: taken before the reader-cache, manifest and deletion locks,
    /// never inside a reader loader.
    binary: Mutex<BinaryState>,
}

impl Shared {
    fn file_name(segment_id: &str) -> String {
        format!("{segment_id}{}", LAYOUT.primary)
    }

    /// Sealed segment readers, newest generation first, and the deletion
    /// bitmap to read them with.
    ///
    /// The segments are listed with
    /// [`SegmentManager::pinned_segments`](crate::vector::index::segment::manager::SegmentManager::pinned_segments)
    /// and held until the readers are loaded and the bitmap is read (Issue
    /// #1678): a merge that replaces a listed segment meanwhile deletes its
    /// files, and then forgets the marks of the documents it dropped, only
    /// after that.
    fn readers_newest_first(&self) -> Result<ReadersWithBitmap<SegmentReader>> {
        let mut segments = self.core.manager().pinned_segments();
        #[cfg(test)]
        crate::vector::index::segment::manager::test_hooks::run_after_listing();
        segments.sort_by_key(|s| std::cmp::Reverse(s.generation));
        Ok((self.load_readers(&segments)?, self.core.bitmap()?))
    }

    fn load_readers(&self, segments: &[ManagedSegmentInfo]) -> Result<Vec<Arc<SegmentReader>>> {
        segments
            .iter()
            .map(|info| {
                self.readers
                    .get_or_load(&info.segment_id, || self.open_segment(&info.segment_id))
            })
            .collect()
    }

    /// Open the segment `segment_id`, past the reader cache.
    fn open_segment(&self, segment_id: &str) -> Result<SegmentReader> {
        let file_name = Self::file_name(segment_id);
        let reader = SegmentReader::open(self.core.storage().as_ref(), &file_name)?;
        // Reading a segment under another dimension would split its payload
        // into wrong-sized vectors.
        if reader.dimension() != self.config.dimension {
            return Err(LaurusError::index(format!(
                "multi-vector segment '{file_name}' has dimension {}, but the index is \
                 configured for {}",
                reader.dimension(),
                self.config.dimension
            )));
        }
        Ok(reader)
    }

    /// How a new segment of `rows` token vectors is encoded, and whether
    /// that took learning new [`BinaryParams`] (from `sample`, called only
    /// then). Learned parameters must be passed to [`Self::publish`] once
    /// the segment is registered.
    ///
    /// For a kind other than `Binary` this is simply that kind. A `Binary`
    /// field uses its known parameters, learns them when `rows` reaches
    /// [`BinaryParams::MIN_TRAINING_ROWS`], and otherwise writes
    /// [`INTERIM_KIND`].
    fn resolve_target(
        &self,
        state: &mut BinaryState,
        rows: usize,
        sample: impl FnOnce() -> Result<Vec<f32>>,
    ) -> Result<(OwnedCodec, bool)> {
        if let Some(codec) = OwnedCodec::plain(self.config.storage) {
            return Ok((codec, false));
        }
        if matches!(state, BinaryState::NotLoaded) {
            *state = self.load_binary_params()?;
        }
        if let BinaryState::Known(params) = state {
            return Ok((OwnedCodec::Binary(params.clone()), false));
        }
        if rows >= BinaryParams::MIN_TRAINING_ROWS {
            let params = BinaryParams::train(self.config.dimension, &sample()?)?;
            return Ok((OwnedCodec::Binary(Arc::new(params)), true));
        }
        let interim =
            OwnedCodec::plain(INTERIM_KIND).expect("the interim kind needs no parameters");
        Ok((interim, false))
    }

    /// The parameters of the newest sealed `Binary` segment, if any.
    fn load_binary_params(&self) -> Result<BinaryState> {
        let mut segments = self.core.manager().list_segments();
        segments.sort_by_key(|s| std::cmp::Reverse(s.generation));
        for segment in segments {
            let reader = self.load_readers(std::slice::from_ref(&segment))?;
            if let Some(params) = reader[0].binary_params() {
                return Ok(BinaryState::Known(params.clone()));
            }
        }
        Ok(BinaryState::Absent)
    }

    /// Record parameters [`Self::resolve_target`] learned, once the segment
    /// encoded with them is registered.
    fn publish(state: &mut BinaryState, codec: &OwnedCodec, trained: bool) {
        if trained && let OwnedCodec::Binary(params) = codec {
            *state = BinaryState::Known(params.clone());
        }
    }

    /// The pool factor recorded for documents pooled under this field's
    /// configuration: the factor, or `0` when the field does not pool.
    fn pool_marker(&self) -> u32 {
        if self.config.pool_factor > 1 {
            self.config.pool_factor
        } else {
            0
        }
    }

    /// How this field pools its documents: `None` when it does not pool
    /// (a factor of 1).
    fn token_pooling(&self) -> Option<TokenPooling> {
        (self.config.pool_factor > 1).then(|| {
            TokenPooling::new(
                self.config.dimension,
                self.config.pool_factor,
                self.config.distance_metric == DistanceMetric::Cosine,
            )
        })
    }

    /// Pool one document's stored token vectors (row-major) by the field's
    /// factor, re-normalizing the means in a `Cosine` field; `None` when
    /// pooling leaves them unchanged or the field does not pool.
    fn pool_rows(&self, rows: &[f32]) -> Option<Vec<f32>> {
        self.token_pooling()?.pool_rows(rows)
    }

    fn snapshot(&self) -> Result<MultiVectorSnapshot> {
        let (readers, bitmap) = self.readers_newest_first()?;
        #[cfg(test)]
        crate::vector::index::segment::manager::test_hooks::run_after_build();
        Ok(MultiVectorSnapshot::new(
            self.config.dimension,
            self.config.distance_metric,
            readers,
            bitmap,
        ))
    }

    /// Merge `segments` into one new segment and publish it.
    ///
    /// Pass 1 reads only the document tables, newest generation first,
    /// dropping the documents `deletions` (a
    /// [`SegmentedCore::deletion_snapshot`]) marks and stale copies. Pass 2
    /// copies each surviving document's payload, so memory stays
    /// proportional to the document count. The sources' files are deleted
    /// or kept as `source_files` says.
    ///
    /// # Returns
    ///
    /// The ids of the replaced segments, and the error of the manifest sync
    /// that failed after the merge was published, if it failed (Issue
    /// #1542). The merged segment replaces the sources either way.
    ///
    /// # Errors
    ///
    /// Returns an error if the merge failed before it was published.
    fn merge(
        &self,
        segments: Vec<ManagedSegmentInfo>,
        deletions: Option<&DeletionBitmap>,
        source_files: SourceFiles,
    ) -> Result<(Vec<String>, Option<LaurusError>)> {
        self.merge_within(segments, deletions, POOLING_BUDGET_BYTES, source_files)
    }

    /// [`Self::merge`], pooling the documents it pools in windows of at most
    /// `pooling_budget` bytes (see [`pool_windows`]), each window's documents
    /// at the same time (Issue #1429). Rows are still read and written in
    /// doc-id order, and pooling is deterministic, so the merged segment is
    /// the same whatever the windows and the threads.
    fn merge_within(
        &self,
        segments: Vec<ManagedSegmentInfo>,
        deletions: Option<&DeletionBitmap>,
        pooling_budget: usize,
        source_files: SourceFiles,
    ) -> Result<(Vec<String>, Option<LaurusError>)> {
        let mut binary = self.binary.lock();
        let mut sources = segments.clone();
        sources.sort_by_key(|s| std::cmp::Reverse(s.generation));
        let readers = self.load_readers(&sources)?;
        for reader in &readers {
            reader.verify_payload()?;
        }

        // Documents still stored as ingested are pooled now when the field
        // pools (right after pooling was turned on, for instance); their
        // pooled counts are known up front, so the document table can be
        // written before the rows.
        let factor = self.config.pool_factor;
        let mut seen = HashSet::new();
        let mut survivors: Vec<Survivor> = Vec::new();
        for (source, reader) in readers.iter().enumerate() {
            for entry in reader.entries() {
                if deletions.is_some_and(|deletions| deletions.is_deleted(entry.doc_id))
                    || !seen.insert(entry.doc_id)
                {
                    continue;
                }
                let pool = factor > 1 && entry.pool_factor == 0;
                let stored = entry.vector_count as usize;
                let entry = if pool {
                    DocEntry {
                        vector_count: pooled_count(stored, factor) as u32,
                        pool_factor: factor,
                        ..entry
                    }
                } else {
                    entry
                };
                survivors.push(Survivor {
                    shrinks: (entry.vector_count as usize) < stored,
                    entry,
                    source,
                    pool,
                    stored,
                });
            }
        }
        survivors.sort_unstable_by_key(|s| s.entry.doc_id);
        let entries: Vec<DocEntry> = survivors.iter().map(|s| s.entry).collect();
        // The rows a survivor is written with: its stored rows, decoded and
        // pooled when it is pooled now.
        let source_rows = |s: &Survivor| {
            readers[s.source].rows(s.entry.doc_id)?.ok_or_else(|| {
                LaurusError::internal("merge source lost a document listed in its table")
            })
        };

        let rows = entries.iter().map(|e| e.vector_count as usize).sum();
        let (target, trained) = self.resolve_target(&mut binary, rows, || {
            training_sample(&survivors, rows, self.config.dimension, |s, out| {
                let values = source_rows(s)?.to_f32();
                match s.pool.then(|| self.pool_rows(&values)).flatten() {
                    Some(pooled) => out.extend_from_slice(&pooled),
                    None => out.extend_from_slice(&values),
                }
                Ok(())
            })
        })?;

        // The survivors pooling shrinks, in write order, grouped into windows
        // whose documents are pooled at the same time; `pooled` holds the
        // current window's rows until they are written.
        let shrinking: Vec<usize> = (0..survivors.len())
            .filter(|&i| survivors[i].shrinks)
            .collect();
        let costs: Vec<usize> = shrinking
            .iter()
            .map(|&i| pooling_bytes(survivors[i].stored, self.config.dimension))
            .collect();
        let mut windows = pool_windows(&costs, pooling_budget).into_iter();
        let mut pooled: VecDeque<(u64, Vec<f32>)> = VecDeque::new();

        let merged_id = self.core.manager().generate_segment_id();
        write_segment(
            self.core.storage().as_ref(),
            &Self::file_name(&merged_id),
            target.as_codec(),
            self.config.dimension,
            &entries,
            |i, sink| {
                let survivor = &survivors[i];
                if survivor.shrinks {
                    if pooled.is_empty() {
                        let window = windows.next().ok_or_else(|| {
                            LaurusError::internal("a merge ran out of documents to pool")
                        })?;
                        pooled = self
                            .pool_window(&readers, &survivors, &shrinking[window])?
                            .into();
                    }
                    let (doc_id, rows) =
                        pooled.pop_front().expect("a pooling window is never empty");
                    if doc_id != survivor.entry.doc_id {
                        return Err(LaurusError::internal(format!(
                            "a merge pooled doc {doc_id} where doc {} belongs",
                            survivor.entry.doc_id
                        )));
                    }
                    return sink.write(&rows);
                }
                // Rows encoded exactly as the target encodes are copied
                // verbatim (no re-quantization, no compounding loss across
                // merges); others (the field's `storage` just changed) are
                // transcoded through f32, which is also how `update_field`
                // migrates every existing segment to the new kind.
                sink.append(&source_rows(survivor)?)
            },
        )?;

        // The merged segment holds data no newer than its newest source, so
        // it inherits the highest source generation (not max + 1): a newer
        // segment outside the merge must keep shadowing it.
        let generation = segments.iter().map(|s| s.generation).max().unwrap_or(0);
        let merged = ManagedSegmentInfo::new(merged_id, entries.len() as u64, 0, generation);
        let candidate = MergeCandidate {
            total_vectors: segments.iter().map(|s| s.vector_count).sum(),
            total_size: segments.iter().map(|s| s.size_bytes).sum(),
            segments,
        };
        let source_ids: Vec<String> = candidate
            .segments
            .iter()
            .map(|s| s.segment_id.clone())
            .collect();
        let manager = self.core.manager();
        let sync_error = match source_files {
            SourceFiles::Delete => manager.apply_merge(candidate, vec![merged])?,
            SourceFiles::Keep => manager.publish_merge(candidate, vec![merged])?,
        };
        Self::publish(&mut binary, &target, trained);
        for id in &source_ids {
            self.readers.invalidate(id);
        }
        Ok((source_ids, sync_error))
    }

    /// Pool the stored rows of the survivors at `window` (indices into
    /// `survivors`, all of which pooling shrinks), at the same time under the
    /// `native` feature and one after another otherwise.
    ///
    /// # Returns
    ///
    /// Each survivor's doc id and pooled rows, in `window`'s order.
    fn pool_window(
        &self,
        readers: &[Arc<SegmentReader>],
        survivors: &[Survivor],
        window: &[usize],
    ) -> Result<Vec<(u64, Vec<f32>)>> {
        let pooling = self
            .token_pooling()
            .ok_or_else(|| LaurusError::internal("a merge pooled in a field that does not pool"))?;
        let pool_one = |&i: &usize| -> Result<(u64, Vec<f32>)> {
            let survivor = &survivors[i];
            let doc_id = survivor.entry.doc_id;
            let rows = readers[survivor.source].rows(doc_id)?.ok_or_else(|| {
                LaurusError::internal("merge source lost a document listed in its table")
            })?;
            let pooled = pooling
                .pool_rows(&rows.to_f32())
                .ok_or_else(|| LaurusError::internal("a document pooling shrinks did not pool"))?;
            Ok((doc_id, pooled))
        };
        #[cfg(feature = "native")]
        {
            use rayon::prelude::*;
            window.par_iter().map(pool_one).collect()
        }
        #[cfg(not(feature = "native"))]
        {
            window.iter().map(pool_one).collect()
        }
    }
}

/// A document a merge keeps: its entry as the merged segment records it,
/// the reader it comes from, whether the merge pools its rows (and so
/// marks it pooled), how many rows it has stored, and whether pooling
/// shrinks them.
struct Survivor {
    entry: DocEntry,
    source: usize,
    pool: bool,
    stored: usize,
    shrinks: bool,
}

/// Row-major token vectors to learn [`BinaryParams`] from: every
/// `stride`-th document of `docs` (in order, so the sample is
/// deterministic), with the stride chosen so that about
/// [`BinaryParams::MAX_TRAINING_ROWS`] of the `total_rows` are taken, and
/// never more than that. `read` appends one document's rows.
fn training_sample<T>(
    docs: &[T],
    total_rows: usize,
    dimension: usize,
    mut read: impl FnMut(&T, &mut Vec<f32>) -> Result<()>,
) -> Result<Vec<f32>> {
    let stride = total_rows.div_ceil(BinaryParams::MAX_TRAINING_ROWS).max(1);
    let cap = BinaryParams::MAX_TRAINING_ROWS * dimension;
    let mut sample = Vec::new();
    for doc in docs.iter().step_by(stride) {
        read(doc, &mut sample)?;
        if sample.len() >= cap {
            sample.truncate(cap);
            break;
        }
    }
    Ok(sample)
}

/// Segment-per-commit store of per-document token vectors (see the module
/// docs). It is not a vector-search target: its searcher rejects queries,
/// and late-interaction rescoring reads documents through
/// [`MultiVectorIndex::snapshot`].
#[derive(Debug)]
pub struct MultiVectorIndex {
    shared: Arc<Shared>,
    closed: AtomicBool,
}

impl MultiVectorIndex {
    /// Open an existing multi-vector index or create a new one.
    ///
    /// # Arguments
    ///
    /// * `storage` - Storage backend (already scoped to the field).
    /// * `name` - Index name, the prefix of the deletion bitmap file.
    /// * `config` - Index configuration.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::invalid_config`] when `name` collides with the
    /// generated segment-id namespace or the dimension / distance cannot
    /// describe a multi-vector field, an error when the segment manifest
    /// fails to load or there is none but there are segment files, which a
    /// lost manifest leaves (Issue #1816), and
    /// [`LaurusError::InvalidArgument`] when the segments
    /// were written with another dimension or distance, or as another index
    /// kind (Issue #1547).
    pub fn open_or_create(
        storage: Arc<dyn Storage>,
        name: &str,
        config: MultiVectorIndexConfig,
    ) -> Result<Self> {
        if let Some(ordinal) = name.strip_prefix("segment_")
            && !ordinal.is_empty()
            && ordinal.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(LaurusError::invalid_config(format!(
                "index name '{name}' collides with the reserved segment-id namespace \
                 (segment_<digits>)"
            )));
        }
        if let Some(reason) = multi_vector_params_error(
            config.dimension,
            config.distance_metric,
            config.storage,
            config.pool_factor,
        ) {
            return Err(LaurusError::invalid_config(reason));
        }

        let manager = Arc::new(SegmentManager::new(
            SegmentManagerConfig {
                max_vectors_per_segment: config.max_documents_per_segment,
                merge_factor: config.merge_factor,
                max_segments: config.max_segments,
                ..SegmentManagerConfig::default()
            },
            storage.clone(),
            LAYOUT,
        )?);
        check_field_record(
            &manager,
            storage.as_ref(),
            FieldRecord::new(&LAYOUT, config.dimension, config.distance_metric),
            |_, file| format::read_dimension(storage.as_ref(), file),
        )?;
        Ok(Self {
            shared: Arc::new(Shared {
                core: SegmentedCore::new(name, storage, manager),
                readers: SegmentedReaderCache::new(),
                config,
                binary: Mutex::new(BinaryState::NotLoaded),
            }),
            closed: AtomicBool::new(false),
        })
    }

    /// A point-in-time view of the committed documents.
    ///
    /// # Errors
    ///
    /// Returns an error when the index is closed or a segment fails to load.
    pub fn snapshot(&self) -> Result<MultiVectorSnapshot> {
        self.check_closed()?;
        self.shared.snapshot()
    }

    fn check_closed(&self) -> Result<()> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(LaurusError::InvalidOperation("Index is closed".to_string()));
        }
        Ok(())
    }

    /// Merge one policy-selected window of segments; returns whether a
    /// merge ran.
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
            candidate.segments,
            deletions.as_deref(),
            SourceFiles::Delete,
        )?;
        if let Some(e) = sync_error {
            return Err(e);
        }
        Ok(true)
    }
}

impl VectorIndex for MultiVectorIndex {
    fn reader(&self) -> Result<Arc<dyn VectorIndexReader>> {
        Ok(Arc::new(MultiVectorReaderFacade::new(self.snapshot()?)))
    }

    /// The snapshot's segments, until a document the bitmap does not mark
    /// (Issue #1902): unlike the facade [`Self::reader`] builds, the ids are
    /// not collected and sorted first.
    fn holds_live_vector(&self, _field: &str) -> Result<bool> {
        Ok(self.snapshot()?.holds_live_document())
    }

    fn writer(&self) -> Result<Box<dyn VectorIndexWriter>> {
        self.check_closed()?;
        Ok(Box::new(MultiVectorWriter {
            segment_id: self.shared.core.manager().generate_segment_id(),
            shared: self.shared.clone(),
            limits: self.shared.core.buffer_limits(),
            buffer: BTreeMap::new(),
            buffered_vectors: 0,
            written: WrittenSegments::default(),
            learned: None,
            changed_since_seal: None,
            closed: false,
        }))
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
        // Documents counted per segment: a stale same-id copy awaiting a
        // merge is counted once per segment until the merge collapses it.
        let manager = self.shared.core.manager();
        let deleted = self.shared.core.deleted_count()?;
        Ok(VectorIndexStats {
            vector_count: manager.total_vectors().saturating_sub(deleted),
            dimension: self.shared.config.dimension,
            total_size: manager.stats().total_size,
            deleted_count: deleted,
            last_modified: 0,
        })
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
        // Filter with a frozen copy of the deletions: a soft delete takes no
        // writer lock and can land while the merge runs (Issue #1518).
        let deletions = self.shared.core.deletion_snapshot()?;
        let (source_ids, sync_error) =
            self.shared
                .merge(segments, deletions.as_deref(), SourceFiles::Keep)?;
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
            // snapshot that listed the sources before could load one after
            // that. The deletion has waited for every such snapshot (Issue
            // #1678), so none is cached again after this.
            for id in &source_ids {
                shared.readers.invalidate(id);
            }
            // Every document the copy marks was dropped by the merge; a
            // delete marked since stays marked. The merge has published, so
            // a failure here is reported apart (Issue #1538): the bitmap then
            // keeps the copy's marks, which name only documents the merge
            // dropped.
            shared.core.forget_deletions(deletions.as_deref()).err()
        }))
    }

    fn searcher(&self) -> Result<Box<dyn VectorIndexSearcher>> {
        self.check_closed()?;
        Ok(Box::new(MultiVectorSearcher))
    }

    fn embedder(&self) -> Arc<dyn Embedder> {
        Arc::clone(&self.shared.config.embedder)
    }

    /// A multi-vector field has no metadata-only parameter of its own
    /// (`storage` and `pool_factor` need a rebuild), so the only
    /// metadata-only change is one that repeats the option: nothing to swap
    /// (Issue #1494).
    fn update_config(&self, new_config: VectorIndexTypeConfig) -> Result<()> {
        let VectorIndexTypeConfig::MultiVector(new_config) = new_config else {
            return Err(LaurusError::invalid_argument(
                "a config update cannot change the kind of index",
            ));
        };
        let config = &self.shared.config;
        if new_config.dimension != config.dimension
            || new_config.distance_metric != config.distance_metric
        {
            return Err(LaurusError::invalid_argument(
                "a config update cannot change the dimension or distance",
            ));
        }
        Ok(())
    }

    fn last_wal_seq(&self) -> u64 {
        self.shared.core.last_wal_seq()
    }

    fn set_last_wal_seq(&self, seq: u64) -> Result<()> {
        // Published once everything up to `seq` is durable: by the store's
        // commit, in the save that registers the segment its writer sealed,
        // or by `persist_deletions` when it sealed nothing (Issue #1810).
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
        self.shared.core.persist_deletions()
    }

    fn write_deletions(&self) -> Result<()> {
        self.shared.core.write_deletions()
    }

    fn maybe_auto_compact(&self) -> Result<bool> {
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
        let config = &self.shared.config;
        if config.auto_compaction
            && self.shared.core.deleted_count()? > 0
            && self.shared.core.deletion_ratio()? >= config.compaction_threshold
        {
            self.optimize()?;
            return Ok(true);
        }
        Ok(false)
    }

    fn multi_vector_snapshot(&self, _field: &str) -> Result<Option<MultiVectorSnapshot>> {
        self.snapshot().map(Some)
    }

    fn token_pooling(&self, _field: &str) -> Option<TokenPooling> {
        self.shared.token_pooling()
    }
}

/// Active-segment writer of a [`MultiVectorIndex`].
///
/// Buffers each document's token vectors under its doc id, so an upsert
/// costs time proportional to the document's own tokens rather than to the
/// whole buffer, and seals them as one new segment on commit.
/// [`VectorIndexWriter::flush_if_full`] writes a full buffer out before
/// that as a segment for the commit to register too (see
/// [`WrittenSegments`]). The store's commit,
/// `commit_publishing_checkpoint`, also writes the deletion bitmap and
/// publishes the pending WAL checkpoint in the manifest save that registers
/// the segment (Issue #1810). A sealed
/// writer is done, even after a rollback: committing further changes is
/// rejected, since re-writing a registered segment would keep its
/// generation while newer segments may have been sealed meanwhile. The
/// store drops the writer after a commit, and a multi-field writer whose
/// commit failed for another field replaces it once it has sealed
/// (Issue #1807).
#[derive(Debug)]
struct MultiVectorWriter {
    shared: Arc<Shared>,
    /// When the buffer counts as full, in documents and bytes.
    limits: VectorIndexWriterConfig,
    /// The segment the buffer will be written as.
    segment_id: String,
    /// Each buffered document's token vectors in arrival order, keyed (and
    /// so written) by doc id.
    buffer: BTreeMap<u64, Vec<Vector>>,
    /// The number of token vectors in `buffer`: every put asks for its size.
    buffered_vectors: usize,
    /// The segments written out since the last commit, for the next one to
    /// register.
    written: WrittenSegments,
    /// The [`BinaryParams`] learned for a segment that is not registered
    /// yet, which the next segments are encoded with too. The field's own
    /// once it is registered.
    learned: Option<Arc<BinaryParams>>,
    /// `None` until the segment is sealed, then whether the buffer has
    /// changed since the seal or the last rollback.
    changed_since_seal: Option<bool>,
    closed: bool,
}

impl MultiVectorWriter {
    /// Record a buffer change; after sealing, it makes `commit` fail.
    fn mark_changed(&mut self) {
        if let Some(changed) = &mut self.changed_since_seal {
            *changed = true;
        }
    }

    /// Reject the first `(doc_id, vector)` whose dimension is not the
    /// index's.
    fn check_dimensions<'a>(
        &self,
        vectors: impl IntoIterator<Item = (u64, &'a Vector)>,
    ) -> Result<()> {
        let dimension = self.shared.config.dimension;
        if let Some((doc_id, vector)) = vectors
            .into_iter()
            .find(|(_, vector)| vector.dimension() != dimension)
        {
            return Err(LaurusError::invalid_argument(format!(
                "token vector of doc {doc_id} has dimension {}, expected {dimension}",
                vector.dimension()
            )));
        }
        Ok(())
    }

    /// Buffer `docs`, each a document's non-empty token vectors in arrival
    /// order (already checked by [`Self::check_dimensions`]) and possibly
    /// the same vectors pooled in advance (Issue #1429): keep the pooled
    /// vectors when they were pooled the way this field pools, and
    /// otherwise normalize the vectors when the metric needs it and pool
    /// them when the field pools; then clear the documents' deletion marks,
    /// and only then replace their buffered entries, so a failure leaves the
    /// buffer untouched.
    ///
    /// Every write passes here exactly once (ingest, WAL replay, embedder
    /// output), so a document is pooled once, deterministically. Vectors
    /// pooled under another configuration (the field changed between
    /// pooling and buffering) are never kept, so the marker
    /// [`Self::write_with`] stamps always describes the stored rows.
    fn buffer_documents(
        &mut self,
        docs: Vec<(u64, Vec<Vector>, Option<PooledTokens>)>,
    ) -> Result<()> {
        let pooling = self.shared.token_pooling();
        let normalize = self.shared.config.distance_metric == DistanceMetric::Cosine;
        let docs: Vec<(u64, Vec<Vector>)> = docs
            .into_iter()
            .map(|(doc_id, mut vectors, pooled)| {
                match pooled {
                    // Kept bit for bit: normalizing pooled rows again can
                    // change them.
                    Some(pooled)
                        if Some(pooled.pooling()) == pooling
                            && pooled.source_len() == vectors.len() =>
                    {
                        vectors = pooled.into_vectors();
                    }
                    _ => match pooling.and_then(|pooling| pooling.apply(&vectors)) {
                        Some(pooled) => vectors = pooled.into_vectors(),
                        None if normalize => vectors.iter_mut().for_each(Vector::normalize),
                        None => {}
                    },
                }
                (doc_id, vectors)
            })
            .collect();
        self.shared
            .core
            .unmark_deleted(docs.iter().map(|(doc_id, _)| *doc_id))?;
        if !docs.is_empty() {
            self.mark_changed();
        }
        for (doc_id, vectors) in docs {
            self.buffered_vectors += vectors.len();
            if let Some(replaced) = self.buffer.insert(doc_id, vectors) {
                self.buffered_vectors -= replaced.len();
            }
        }
        Ok(())
    }

    /// Empty the buffer.
    fn clear_buffer(&mut self) {
        self.buffer.clear();
        self.buffered_vectors = 0;
    }

    /// The encoding of this writer's segment (see [`Shared::resolve_target`]),
    /// learning `Binary` parameters from a sample of the buffer when neither
    /// this writer nor the field has any.
    fn resolve_target(&self, state: &mut BinaryState) -> Result<(OwnedCodec, bool)> {
        if let Some(params) = &self.learned {
            return Ok((OwnedCodec::Binary(params.clone()), false));
        }
        let rows = self.buffered_vectors;
        self.shared.resolve_target(state, rows, || {
            let docs: Vec<&Vec<Vector>> = self.buffer.values().collect();
            training_sample(&docs, rows, self.shared.config.dimension, |doc, out| {
                for vector in doc.iter() {
                    out.extend_from_slice(&vector.data);
                }
                Ok(())
            })
        })
    }

    /// Write the buffered documents as this writer's segment file, encoded
    /// with `codec`.
    ///
    /// The index's first segment file is written only once a manifest is on
    /// storage (Issue #1816), so a crash before its registration leaves a
    /// manifest, under which the next open sweeps the file, rather than a
    /// segment file without one, which the open refuses as a lost manifest.
    fn write_with(&self, codec: &OwnedCodec) -> Result<()> {
        self.shared.core.manager().publish_if_absent()?;
        let docs: Vec<&Vec<Vector>> = self.buffer.values().collect();
        let entries: Vec<DocEntry> = self
            .buffer
            .iter()
            .map(|(doc_id, vectors)| DocEntry {
                doc_id: *doc_id,
                vector_count: vectors.len() as u32,
                pool_factor: self.shared.pool_marker(),
            })
            .collect();
        write_segment(
            self.shared.core.storage().as_ref(),
            &Shared::file_name(&self.segment_id),
            codec.as_codec(),
            self.shared.config.dimension,
            &entries,
            |i, sink| {
                for vector in docs[i] {
                    sink.write(vector.data.as_slice())?;
                }
                Ok(())
            },
        )
    }

    /// Write the buffered documents as the segment `segment_id`, and return
    /// its info, for the caller to register. `state` is the content of
    /// [`Shared::binary`], locked by the caller; what the write learned goes
    /// to `learned`.
    ///
    /// # Errors
    ///
    /// Returns an error if writing fails. The documents stay buffered, and
    /// what was written of the segment is deleted, so that a full disk gets
    /// the space back.
    fn write_segment(&mut self, state: &mut BinaryState) -> Result<ManagedSegmentInfo> {
        let (codec, trained) = self.resolve_target(state)?;
        if let Err(e) = self.write_with(&codec) {
            self.written
                .delete_failed_write(self.shared.core.manager(), &self.segment_id);
            return Err(e);
        }
        if trained && let OwnedCodec::Binary(params) = codec {
            self.learned = Some(params);
        }
        // Generation 0: the manager stamps max + 1 and measures the size.
        Ok(ManagedSegmentInfo::new(
            self.segment_id.clone(),
            self.buffer.len() as u64,
            0,
            0,
        ))
    }

    /// Seal the buffered documents as this writer's segment and register it
    /// in the manifest, after the ones written since the last commit: the
    /// body of `commit` and of `commit_publishing_checkpoint`.
    ///
    /// With `publish`, the same save also publishes the pending WAL
    /// checkpoint, after the deletion bitmap is written (Issue #1810). The
    /// checkpoint is read first, before the segment and the bitmap are
    /// written, so every record up to it is in one of them, in a segment
    /// written earlier, or in one already registered. Newly learned
    /// parameters become the field's only once the segments encoded with
    /// them are registered.
    ///
    /// The writer counts as sealed only once the registration succeeds: a
    /// failed one leaves the manifest's list unchanged (Issue #1583), so a
    /// retry writes the last segment again and registers each once.
    fn seal(&mut self, publish: bool) -> Result<()> {
        if self.written.is_empty() && self.buffer.is_empty() {
            return Ok(());
        }
        if let Some(changed) = self.changed_since_seal {
            if !changed {
                return Ok(());
            }
            return Err(LaurusError::InvalidOperation(format!(
                "segment '{}' is already sealed; obtain a fresh writer for further changes",
                self.segment_id
            )));
        }
        let checkpoint = publish.then(|| self.shared.core.pending_wal_seq());
        {
            let shared = Arc::clone(&self.shared);
            let mut binary = shared.binary.lock();
            let last = if self.buffer.is_empty() {
                None
            } else {
                Some(self.write_segment(&mut binary)?)
            };
            self.written.register(&shared.core, last, checkpoint)?;
            if let Some(params) = self.learned.take() {
                *binary = BinaryState::Known(params);
            }
        }
        self.changed_since_seal = Some(false);
        self.shared.readers.invalidate(&self.segment_id);
        Ok(())
    }
}

impl VectorIndexWriter for MultiVectorWriter {
    fn next_vector_id(&self) -> u64 {
        self.buffer
            .last_key_value()
            .map_or(0, |(doc_id, _)| doc_id + 1)
            .max(self.written.next_vector_id())
    }

    fn build(&mut self, vectors: Vec<(u64, String, Vector)>) -> Result<()> {
        self.add_vectors(vectors)
    }

    /// Buffer token vectors. The vectors a call carries for a document
    /// replace any it already buffered, and clear the document's deletion
    /// mark (the second half of an upsert).
    fn add_vectors(&mut self, vectors: Vec<(u64, String, Vector)>) -> Result<()> {
        self.check_dimensions(vectors.iter().map(|(doc_id, _, vector)| (*doc_id, vector)))?;
        let mut incoming: BTreeMap<u64, Vec<Vector>> = BTreeMap::new();
        for (doc_id, _, vector) in vectors {
            incoming.entry(doc_id).or_default().push(vector);
        }
        self.buffer_documents(
            incoming
                .into_iter()
                .map(|(doc_id, vectors)| (doc_id, vectors, None))
                .collect(),
        )
    }

    /// Buffer one document's token vectors as [`Self::add_vectors`] does,
    /// without a field name per token (Issue #1406), through
    /// [`Self::add_prepared_document_vectors`] with nothing pooled in
    /// advance.
    fn add_document_vectors(
        &mut self,
        doc_id: u64,
        fields: Vec<(String, Vec<Vector>)>,
    ) -> Result<()> {
        self.add_prepared_document_vectors(
            doc_id,
            fields
                .into_iter()
                .map(|(field, vectors)| FieldVectors::new(field, vectors))
                .collect(),
        )
    }

    /// Buffer one document's token vectors, keeping vectors pooled in
    /// advance when they were pooled the way this field pools (Issue
    /// #1429). This writer serves a single field, so the names are ignored
    /// and every entry's vectors are taken in order, then pooled together
    /// as one document: the first entry's pooled vectors were pooled from
    /// fewer vectors than that, so [`Self::buffer_documents`] does not keep
    /// them.
    fn add_prepared_document_vectors(
        &mut self,
        doc_id: u64,
        fields: Vec<FieldVectors>,
    ) -> Result<()> {
        let mut fields = fields.into_iter();
        let Some(FieldVectors {
            mut vectors,
            pooled,
            ..
        }) = fields.next()
        else {
            return Ok(());
        };
        for more in fields {
            vectors.extend(more.vectors);
        }
        if vectors.is_empty() {
            // Nothing to buffer. Clearing the deletion mark would make the
            // sealed copy that the caller's `delete_document` hid visible
            // again, which `add_vectors` never does for a document it was
            // given no vectors for.
            return Ok(());
        }
        self.check_dimensions(vectors.iter().map(|vector| (doc_id, vector)))?;
        self.buffer_documents(vec![(doc_id, vectors, pooled)])
    }

    fn finalize(&mut self) -> Result<()> {
        Ok(())
    }

    fn progress(&self) -> f32 {
        if self.changed_since_seal.is_some() {
            1.0
        } else {
            0.0
        }
    }

    fn estimated_memory_usage(&self) -> usize {
        // Every vector has the index's dimension (`check_dimensions`).
        self.buffered_vectors * (self.shared.config.dimension * std::mem::size_of::<f32>() + 64)
    }

    fn vectors(&self) -> &[(u64, String, Vector)] {
        // Contract mismatch, as in `MultiFieldWriter::vectors`: the buffer
        // is keyed by document, so there is no slice of per-token triples
        // to lend. Committed documents are read through `build_reader`.
        &[]
    }

    /// Write the buffered documents as this writer's segment file (without
    /// registering it; see [`VectorIndexWriter::commit`]). `Binary`
    /// parameters learned here are not kept: only a registered segment
    /// makes them the field's.
    fn write(&self) -> Result<()> {
        let mut binary = self.shared.binary.lock();
        let (codec, _) = self.resolve_target(&mut binary)?;
        self.write_with(&codec)
    }

    fn has_storage(&self) -> bool {
        true
    }

    /// Write a full buffer out as a segment for the next commit to register,
    /// and go on in a fresh one (see the type's docs). A sealed writer takes
    /// no more changes, so it does nothing.
    fn flush_if_full(&mut self) -> Result<()> {
        let (documents, bytes) = (self.buffer.len(), self.estimated_memory_usage());
        if self.changed_since_seal.is_some() || !self.limits.buffer_is_full(documents, bytes) {
            return Ok(());
        }
        let shared = Arc::clone(&self.shared);
        let info = self.write_segment(&mut shared.binary.lock())?;
        self.written.push(info, self.next_vector_id());
        self.segment_id = shared.core.manager().generate_segment_id();
        self.clear_buffer();
        Ok(())
    }

    /// Upsert delete-first: drop the buffered copy and hide the sealed ones.
    fn delete_document(&mut self, doc_id: u64) -> Result<()> {
        self.shared.core.mark_deleted(doc_id)?;
        if let Some(removed) = self.buffer.remove(&doc_id) {
            self.buffered_vectors -= removed.len();
            self.mark_changed();
        }
        Ok(())
    }

    fn has_pending_changes(&self) -> bool {
        match self.changed_since_seal {
            Some(changed) => changed,
            None => !self.written.is_empty() || !self.buffer.is_empty(),
        }
    }

    /// The documents buffered or written out since the last commit, without
    /// those the shared bitmap marks deleted (Issue #1902): a soft delete
    /// marks the bitmap and leaves the copy. This writer serves a single
    /// field, so the name is ignored, as in
    /// [`Self::add_prepared_document_vectors`]. The written segments are
    /// read from their files, past the cache of the sealed segments' readers.
    fn holds_live_buffered_vector(&self, _field: &str) -> Result<bool> {
        let bitmap = self.shared.core.bitmap()?;
        let live = |doc_id: &u64| !bitmap.as_ref().is_some_and(|b| b.is_deleted(*doc_id));
        if self.buffer.keys().any(live) {
            return Ok(true);
        }
        for segment in self.written.segments() {
            let reader = self.shared.open_segment(&segment.segment_id)?;
            if reader.doc_ids().iter().any(live) {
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
    /// make `commit` fail rather than rewrite the segment's file and register
    /// its id again.
    fn rollback(&mut self) -> Result<()> {
        // The discarded mutations' WAL records must stay replayable.
        self.shared.core.rollback_pending_wal_seq();
        self.written.discard(self.shared.core.manager());
        self.learned = None;
        self.clear_buffer();
        if let Some(changed) = &mut self.changed_since_seal {
            *changed = false;
        }
        Ok(())
    }

    fn pending_docs(&self) -> u64 {
        if self.changed_since_seal.is_some() {
            return 0;
        }
        self.written.vector_count() + self.buffer.len() as u64
    }

    fn close(&mut self) -> Result<()> {
        if self.has_pending_changes() {
            self.commit()?;
        }
        self.closed = true;
        Ok(())
    }

    fn is_closed(&self) -> bool {
        self.closed
    }

    fn build_reader(&self) -> Result<Arc<dyn VectorIndexReader>> {
        Ok(Arc::new(MultiVectorReaderFacade::new(
            self.shared.snapshot()?,
        )))
    }
}

impl Drop for MultiVectorWriter {
    fn drop(&mut self) {
        // Dropping unsealed mutations loses them while the pending WAL
        // checkpoint may already cover them; roll it back so recovery
        // replays them. The segments written since the last commit are left
        // as a crash leaves them, for the next open to delete.
        if self.has_pending_changes() {
            self.shared.core.rollback_pending_wal_seq();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use super::*;
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
    use crate::vector::index::segment::segmented_core::test_hooks::small_buffer;

    const FIELD: &str = "tokens";

    fn storage() -> Arc<dyn Storage> {
        Arc::new(MemoryStorage::new(MemoryStorageConfig::default()))
    }

    fn config(distance: DistanceMetric) -> MultiVectorIndexConfig {
        MultiVectorIndexConfig {
            dimension: 2,
            distance_metric: distance,
            ..MultiVectorIndexConfig::default()
        }
    }

    fn open(storage: &Arc<dyn Storage>) -> MultiVectorIndex {
        MultiVectorIndex::open_or_create(
            storage.clone(),
            "index",
            config(DistanceMetric::DotProduct),
        )
        .unwrap()
    }

    fn tokens(doc_id: u64, vectors: &[[f32; 2]]) -> Vec<(u64, String, Vector)> {
        vectors
            .iter()
            .map(|v| (doc_id, FIELD.to_string(), Vector::new(v.to_vec())))
            .collect()
    }

    /// Commit `docs` as one segment through a fresh writer, then run the
    /// rest of the store's commit sequence.
    fn commit(index: &MultiVectorIndex, docs: &[(u64, &[[f32; 2]])]) {
        let mut writer = index.writer().unwrap();
        for (doc_id, vectors) in docs {
            writer.delete_document(*doc_id).unwrap();
            writer.add_vectors(tokens(*doc_id, vectors)).unwrap();
        }
        writer.commit().unwrap();
        index.persist_deletions().unwrap();
    }

    fn vectors_of(index: &MultiVectorIndex, doc_id: u64) -> Option<Vec<f32>> {
        index
            .snapshot()
            .unwrap()
            .vectors(doc_id)
            .unwrap()
            .map(|v| v.into_owned())
    }

    #[test]
    fn test_commit_and_reopen() {
        let storage = storage();
        let index = open(&storage);
        commit(
            &index,
            &[(3, &[[1.0, 2.0], [3.0, 4.0]]), (1, &[[5.0, 6.0]])],
        );
        assert_eq!(vectors_of(&index, 3), Some(vec![1.0, 2.0, 3.0, 4.0]));

        let reopened = open(&storage);
        assert_eq!(vectors_of(&reopened, 3), Some(vec![1.0, 2.0, 3.0, 4.0]));
        assert_eq!(vectors_of(&reopened, 1), Some(vec![5.0, 6.0]));
        assert_eq!(vectors_of(&reopened, 2), None);
        assert_eq!(reopened.stats().unwrap().vector_count, 2);
        let reader = reopened.reader().unwrap();
        assert_eq!(reader.vector_count(), 2);
        assert_eq!(reader.doc_ids_for_field(FIELD).as_ref(), &[1, 3]);
        assert!(reader.contains_vector(3, FIELD));
        assert!(reader.validate().unwrap().is_valid);
    }

    #[test]
    fn test_cosine_normalizes_and_keeps_zero_vectors() {
        let storage = storage();
        let index =
            MultiVectorIndex::open_or_create(storage, "index", config(DistanceMetric::Cosine))
                .unwrap();
        commit(&index, &[(1, &[[3.0, 4.0], [0.0, 0.0]])]);
        assert_eq!(vectors_of(&index, 1), Some(vec![0.6, 0.8, 0.0, 0.0]));
    }

    #[test]
    fn test_newest_segment_wins_and_upsert_replaces() {
        let storage = storage();
        let index = open(&storage);
        commit(&index, &[(1, &[[1.0, 1.0]]), (2, &[[2.0, 2.0]])]);
        commit(&index, &[(1, &[[9.0, 9.0], [8.0, 8.0]])]);
        assert_eq!(vectors_of(&index, 1), Some(vec![9.0, 9.0, 8.0, 8.0]));
        assert_eq!(vectors_of(&index, 2), Some(vec![2.0, 2.0]));

        // Re-adding within one writer replaces the buffered copy.
        let mut writer = index.writer().unwrap();
        writer.add_vectors(tokens(5, &[[1.0, 0.0]])).unwrap();
        writer.add_vectors(tokens(5, &[[0.0, 1.0]])).unwrap();
        writer.commit().unwrap();
        assert_eq!(vectors_of(&index, 5), Some(vec![0.0, 1.0]));
    }

    #[test]
    fn test_delete_persists_and_readd_clears_it() {
        let storage = storage();
        let index = open(&storage);
        commit(&index, &[(1, &[[1.0, 1.0]]), (2, &[[2.0, 2.0]])]);
        index.soft_delete_document(1).unwrap();
        index.persist_deletions().unwrap();
        assert_eq!(vectors_of(&index, 1), None);

        let reopened = open(&storage);
        assert_eq!(vectors_of(&reopened, 1), None);
        assert_eq!(reopened.stats().unwrap().deleted_count, 1);
        assert_eq!(reopened.reader().unwrap().vector_count(), 1);

        commit(&reopened, &[(1, &[[7.0, 7.0]])]);
        assert_eq!(vectors_of(&reopened, 1), Some(vec![7.0, 7.0]));
    }

    #[test]
    fn test_optimize_drops_deleted_and_stale_copies() {
        let storage = storage();
        let index = open(&storage);
        commit(&index, &[(1, &[[1.0, 1.0]]), (2, &[[2.0, 2.0]])]);
        commit(&index, &[(2, &[[3.0, 3.0]]), (3, &[[4.0, 4.0]])]);
        index.soft_delete_document(1).unwrap();
        index.persist_deletions().unwrap();

        index.optimize().unwrap();
        let segments = index.shared.core.manager().list_segments();
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].vector_count, 2);
        assert_eq!(vectors_of(&index, 1), None);
        assert_eq!(vectors_of(&index, 2), Some(vec![3.0, 3.0]));
        assert_eq!(vectors_of(&index, 3), Some(vec![4.0, 4.0]));
        assert_eq!(index.stats().unwrap().deleted_count, 0);
        assert!(!storage.file_exists("index.delmap"));

        // Only the merged segment's file remains.
        let mv_files: Vec<String> = storage
            .list_files()
            .unwrap()
            .into_iter()
            .filter(|f| f.ends_with(".mv"))
            .collect();
        assert_eq!(mv_files, vec![format!("{}.mv", segments[0].segment_id)]);
        assert_eq!(vectors_of(&open(&storage), 2), Some(vec![3.0, 3.0]));
    }

    #[test]
    fn test_tiered_merge_keeps_newest_copy() {
        let storage = storage();
        let index = MultiVectorIndex::open_or_create(
            storage.clone(),
            "index",
            MultiVectorIndexConfig {
                merge_factor: 2,
                ..config(DistanceMetric::DotProduct)
            },
        )
        .unwrap();
        commit(&index, &[(1, &[[1.0, 1.0]])]);
        commit(&index, &[(1, &[[2.0, 2.0]])]);
        assert!(index.maybe_auto_compact().unwrap());
        assert_eq!(index.shared.core.manager().list_segments().len(), 1);
        assert_eq!(vectors_of(&index, 1), Some(vec![2.0, 2.0]));
    }

    #[test]
    fn test_auto_compaction_counts_documents() {
        let storage = storage();
        let index = MultiVectorIndex::open_or_create(
            storage.clone(),
            "index",
            MultiVectorIndexConfig {
                auto_compaction: true,
                compaction_threshold: 0.5,
                ..config(DistanceMetric::DotProduct)
            },
        )
        .unwrap();
        // Doc 1 has many vectors, doc 2 one: by documents half are deleted.
        commit(&index, &[(1, &[[1.0, 1.0]; 8]), (2, &[[2.0, 2.0]])]);
        index.soft_delete_document(2).unwrap();
        assert!(index.maybe_auto_compact().unwrap());
        assert_eq!(index.stats().unwrap().vector_count, 1);
        assert_eq!(vectors_of(&index, 1).map(|v| v.len()), Some(16));
    }

    #[test]
    fn test_wal_seq_is_published_by_persist_and_survives_reopen() {
        let storage = storage();
        let index = open(&storage);
        index.set_last_wal_seq(7).unwrap();
        assert_eq!(index.last_wal_seq(), 0);
        commit(&index, &[(1, &[[1.0, 1.0]])]);
        assert_eq!(index.last_wal_seq(), 7);
        assert_eq!(open(&storage).last_wal_seq(), 7);
    }

    #[test]
    fn test_dropping_a_dirty_writer_rolls_back_the_pending_wal_seq() {
        let storage = storage();
        let index = open(&storage);
        index.set_last_wal_seq(3).unwrap();
        {
            let mut writer = index.writer().unwrap();
            writer.add_vectors(tokens(1, &[[1.0, 1.0]])).unwrap();
        }
        index.persist_deletions().unwrap();
        assert_eq!(index.last_wal_seq(), 0);
    }

    #[test]
    fn test_sealed_writer_rejects_more_changes() {
        let storage = storage();
        let index = open(&storage);
        let mut writer = index.writer().unwrap();
        writer.add_vectors(tokens(1, &[[1.0, 1.0]])).unwrap();
        writer.commit().unwrap();
        writer.commit().unwrap();
        writer.add_vectors(tokens(2, &[[1.0, 1.0]])).unwrap();
        assert!(writer.commit().is_err());
        writer.rollback().unwrap();
    }

    /// `(doc_id, vector_count)` of every document in the newest segment.
    fn newest_segment_entries(index: &MultiVectorIndex) -> Vec<(u64, u32)> {
        index.shared.readers_newest_first().unwrap().0[0]
            .entries()
            .map(|entry| (entry.doc_id, entry.vector_count))
            .collect()
    }

    #[test]
    fn test_delete_drops_the_buffered_copy() {
        let index = open(&storage());
        let mut writer = index.writer().unwrap();
        for doc_id in 1..=3 {
            writer.add_vectors(tokens(doc_id, &[[1.0, 1.0]])).unwrap();
        }
        writer.delete_document(2).unwrap();
        assert_eq!(writer.pending_docs(), 2);
        writer.commit().unwrap();
        index.persist_deletions().unwrap();
        assert_eq!(newest_segment_entries(&index), vec![(1, 1), (3, 1)]);
        assert_eq!(vectors_of(&index, 2), None);
    }

    #[test]
    fn test_reput_of_a_buffered_document_keeps_only_the_latest_copy() {
        let index = open(&storage());
        let mut writer = index.writer().unwrap();
        for (doc_id, v) in [(1, [1.0, 0.0]), (2, [2.0, 0.0]), (3, [3.0, 0.0])] {
            writer.delete_document(doc_id).unwrap();
            writer.add_vectors(tokens(doc_id, &[v, v])).unwrap();
        }
        // The store's upsert sequence, on a document between two others.
        writer.delete_document(2).unwrap();
        writer
            .add_vectors(tokens(2, &[[7.0, 7.0], [8.0, 8.0], [9.0, 9.0]]))
            .unwrap();
        assert_eq!(writer.pending_docs(), 3);
        assert_eq!(writer.next_vector_id(), 4);
        writer.commit().unwrap();
        index.persist_deletions().unwrap();

        assert_eq!(newest_segment_entries(&index), vec![(1, 2), (2, 3), (3, 2)]);
        assert_eq!(vectors_of(&index, 1), Some(vec![1.0, 0.0, 1.0, 0.0]));
        assert_eq!(
            vectors_of(&index, 2),
            Some(vec![7.0, 7.0, 8.0, 8.0, 9.0, 9.0])
        );
        assert_eq!(vectors_of(&index, 3), Some(vec![3.0, 0.0, 3.0, 0.0]));
    }

    #[test]
    fn test_interleaved_documents_keep_their_token_order() {
        let index = open(&storage());
        let mut writer = index.writer().unwrap();
        let mut vectors = Vec::new();
        for (doc_id, v) in [
            (2, [1.0, 0.0]),
            (1, [2.0, 0.0]),
            (2, [3.0, 0.0]),
            (1, [4.0, 0.0]),
        ] {
            vectors.extend(tokens(doc_id, &[v]));
        }
        writer.add_vectors(vectors).unwrap();
        writer.commit().unwrap();
        assert_eq!(newest_segment_entries(&index), vec![(1, 2), (2, 2)]);
        assert_eq!(vectors_of(&index, 1), Some(vec![2.0, 0.0, 4.0, 0.0]));
        assert_eq!(vectors_of(&index, 2), Some(vec![1.0, 0.0, 3.0, 0.0]));
    }

    #[test]
    fn test_sealed_writer_rejects_a_same_size_replacement() {
        let index = open(&storage());
        let mut writer = index.writer().unwrap();
        writer.add_vectors(tokens(1, &[[1.0, 1.0]])).unwrap();
        writer.commit().unwrap();
        assert!(!writer.has_pending_changes());

        // Same token count as the sealed copy: the buffer size is unchanged.
        writer.delete_document(1).unwrap();
        writer.add_vectors(tokens(1, &[[2.0, 2.0]])).unwrap();
        assert!(writer.has_pending_changes());
        assert!(writer.commit().is_err());
        writer.rollback().unwrap();
    }

    /// `(segment_id, vector_count, generation)` of every registered segment,
    /// and the bytes of the first one's file.
    fn sealed_state(index: &MultiVectorIndex) -> (Vec<(String, u64, u64)>, Vec<u8>) {
        let segments: Vec<(String, u64, u64)> = index
            .shared
            .core
            .manager()
            .list_segments()
            .into_iter()
            .map(|segment| (segment.segment_id, segment.vector_count, segment.generation))
            .collect();
        let mut bytes = Vec::new();
        index
            .shared
            .core
            .storage()
            .open_input(&Shared::file_name(&segments[0].0))
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        (segments, bytes)
    }

    #[test]
    fn test_rollback_after_commit_keeps_the_writer_sealed() {
        let storage = storage();
        let index = open(&storage);
        let mut writer = index.writer().unwrap();
        writer.add_vectors(tokens(1, &[[1.0, 1.0]])).unwrap();
        writer.commit().unwrap();
        index.persist_deletions().unwrap();
        let sealed = sealed_state(&index);

        // Re-sealing would rewrite the registered segment's file and
        // register its id a second time.
        writer.rollback().unwrap();
        writer.add_vectors(tokens(2, &[[2.0, 2.0]])).unwrap();
        let err = writer.commit().unwrap_err();
        assert!(err.to_string().contains("already sealed"), "{err}");

        // Rolling back discards the change, so nothing is pending.
        writer.rollback().unwrap();
        assert!(!writer.has_pending_changes());
        writer.commit().unwrap();
        index.persist_deletions().unwrap();
        assert_eq!(sealed_state(&index), sealed);

        let reopened = open(&storage);
        assert_eq!(sealed_state(&reopened), sealed);
        assert_eq!(vectors_of(&reopened, 1), Some(vec![1.0, 1.0]));
        assert_eq!(vectors_of(&reopened, 2), None);
        assert_eq!(reopened.stats().unwrap().vector_count, 1);
    }

    #[test]
    fn test_rollback_before_commit_discards_the_buffer() {
        let storage = storage();
        let index = open(&storage);
        let mut writer = index.writer().unwrap();
        writer.add_vectors(tokens(1, &[[1.0, 1.0]])).unwrap();
        writer.rollback().unwrap();
        assert!(!writer.has_pending_changes());
        assert_eq!(writer.pending_docs(), 0);

        writer.add_vectors(tokens(2, &[[2.0, 2.0]])).unwrap();
        writer.commit().unwrap();
        index.persist_deletions().unwrap();
        assert_eq!(newest_segment_entries(&index), vec![(2, 1)]);

        let reopened = open(&storage);
        assert_eq!(vectors_of(&reopened, 1), None);
        assert_eq!(vectors_of(&reopened, 2), Some(vec![2.0, 2.0]));
    }

    /// One field's token vectors in the shape `VectorStore::write_vectors`
    /// passes to `add_document_vectors`.
    fn field(vectors: &[[f32; 2]]) -> (String, Vec<Vector>) {
        (
            FIELD.to_string(),
            vectors.iter().map(|v| Vector::new(v.to_vec())).collect(),
        )
    }

    #[test]
    fn test_document_vectors_buffer_like_add_vectors() {
        let index =
            MultiVectorIndex::open_or_create(storage(), "index", config(DistanceMetric::Cosine))
                .unwrap();
        let mut writer = index.writer().unwrap();
        let rows = [[3.0, 4.0], [0.0, 0.0], [0.0, 2.0]];
        writer.add_vectors(tokens(1, &rows)).unwrap();
        writer
            .add_document_vectors(2, vec![field(&rows[..2]), field(&rows[2..])])
            .unwrap();
        writer.commit().unwrap();

        let expected = Some(vec![0.6, 0.8, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(vectors_of(&index, 1), expected);
        assert_eq!(vectors_of(&index, 2), expected);
    }

    #[test]
    fn test_document_vectors_replace_a_sealed_document() {
        let index = open(&storage());
        commit(&index, &[(1, &[[1.0, 1.0]]), (2, &[[2.0, 2.0]])]);

        let mut writer = index.writer().unwrap();
        writer.delete_document(1).unwrap();
        writer
            .add_document_vectors(1, vec![field(&[[7.0, 7.0], [8.0, 8.0]])])
            .unwrap();
        writer.commit().unwrap();
        index.persist_deletions().unwrap();

        assert_eq!(vectors_of(&index, 1), Some(vec![7.0, 7.0, 8.0, 8.0]));
        assert_eq!(vectors_of(&index, 2), Some(vec![2.0, 2.0]));
    }

    #[test]
    fn test_document_vectors_without_vectors_keep_the_deletion_mark() {
        let index = open(&storage());
        commit(&index, &[(1, &[[1.0, 1.0]])]);

        let mut writer = index.writer().unwrap();
        writer.delete_document(1).unwrap();
        writer.add_document_vectors(1, vec![field(&[])]).unwrap();
        writer.add_document_vectors(1, Vec::new()).unwrap();
        assert!(!writer.has_pending_changes());
        writer.commit().unwrap();
        index.persist_deletions().unwrap();

        assert_eq!(vectors_of(&index, 1), None);
    }

    #[test]
    fn test_document_vectors_reject_a_wrong_dimension() {
        let index = open(&storage());
        let mut writer = index.writer().unwrap();
        writer
            .add_document_vectors(1, vec![field(&[[1.0, 1.0]])])
            .unwrap();
        let err = writer
            .add_document_vectors(
                2,
                vec![(
                    FIELD.to_string(),
                    vec![Vector::new(vec![1.0, 1.0]), Vector::new(vec![1.0])],
                )],
            )
            .unwrap_err();
        assert!(err.to_string().contains("dimension 1, expected 2"), "{err}");
        assert_eq!(writer.pending_docs(), 1);
    }

    #[test]
    fn test_sealed_writer_rejects_document_vectors() {
        let index = open(&storage());
        let mut writer = index.writer().unwrap();
        writer
            .add_document_vectors(1, vec![field(&[[1.0, 1.0]])])
            .unwrap();
        writer.commit().unwrap();
        writer
            .add_document_vectors(2, vec![field(&[[2.0, 2.0]])])
            .unwrap();
        assert!(writer.commit().is_err());
        writer.rollback().unwrap();
    }

    #[test]
    fn test_rejects_wrong_dimension_and_bad_config() {
        let storage = storage();
        let index = open(&storage);
        let mut writer = index.writer().unwrap();
        let err = writer
            .add_vectors(vec![(1, FIELD.to_string(), Vector::new(vec![1.0]))])
            .unwrap_err();
        assert!(err.to_string().contains("dimension 1, expected 2"), "{err}");

        for bad in [
            MultiVectorIndexConfig {
                dimension: 0,
                ..config(DistanceMetric::DotProduct)
            },
            config(DistanceMetric::Euclidean),
        ] {
            assert!(MultiVectorIndex::open_or_create(storage.clone(), "x", bad).is_err());
        }
        assert!(
            MultiVectorIndex::open_or_create(
                storage.clone(),
                "segment_000001",
                config(DistanceMetric::DotProduct)
            )
            .is_err()
        );
    }

    /// Segments written with another dimension fail the open (Issue #1547),
    /// before any of them is read.
    #[test]
    fn test_segment_of_another_dimension_is_rejected() {
        let storage = storage();
        commit(&open(&storage), &[(1, &[[1.0, 1.0]])]);
        let err = MultiVectorIndex::open_or_create(
            storage,
            "index",
            MultiVectorIndexConfig {
                dimension: 4,
                ..config(DistanceMetric::DotProduct)
            },
        )
        .expect_err("opening under another dimension fails");
        assert!(
            matches!(
                &err,
                LaurusError::InvalidArgument(reason) if reason
                    == "its files were written with kind MultiVector, dimension 2 and distance \
                        DotProduct, so it cannot be opened with dimension 4"
            ),
            "{err:?}"
        );
    }

    #[test]
    fn test_searcher_rejects_queries() {
        let index = open(&storage());
        let searcher = index.searcher().unwrap();
        let err = searcher
            .search(&crate::vector::search::searcher::VectorIndexQuery::new(
                Vector::new(vec![1.0, 0.0]),
            ))
            .unwrap_err();
        assert!(
            err.to_string().contains("not a vector-search target"),
            "{err}"
        );
    }

    /// The `Binary` lifecycle: when a field learns its parameters, how it
    /// keeps them, and how merges treat rows encoded under them (#1346).
    mod binary {
        use super::*;
        use crate::storage::{FileMetadata, StorageInput, StorageOutput};
        use crate::vector::core::multi_vector::{RowCodec, test_binary_params};
        use crate::vector::index::multivector::format::DocEntry;

        const DIM: usize = 4;
        const MIN: usize = BinaryParams::MIN_TRAINING_ROWS;

        fn config(storage: MultiVectorStorage) -> MultiVectorIndexConfig {
            MultiVectorIndexConfig {
                dimension: DIM,
                distance_metric: DistanceMetric::Cosine,
                storage,
                ..MultiVectorIndexConfig::default()
            }
        }

        fn open(storage: &Arc<dyn Storage>, kind: MultiVectorStorage) -> MultiVectorIndex {
            MultiVectorIndex::open_or_create(storage.clone(), "index", config(kind)).unwrap()
        }

        /// Token `i` of `doc_id`: deterministic and anisotropic (every
        /// token leans the same way), like a late-interaction model's.
        fn token(doc_id: u64, i: usize) -> Vec<f32> {
            let h = |k: u64| {
                let x = ((doc_id * 1_000 + i as u64) * 4 + k).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            };
            vec![
                0.8 + 0.4 * h(0),
                0.6 + 0.4 * h(1),
                -0.5 + 0.4 * h(2),
                0.4 * h(3),
            ]
        }

        /// `count` documents from `first`, each with `tokens` token vectors.
        fn docs(first: u64, count: u64, tokens: usize) -> Vec<(u64, usize)> {
            (first..first + count).map(|d| (d, tokens)).collect()
        }

        fn add(writer: &mut dyn VectorIndexWriter, docs: &[(u64, usize)]) {
            for &(doc_id, count) in docs {
                let vectors = (0..count)
                    .map(|i| (doc_id, FIELD.to_string(), Vector::new(token(doc_id, i))))
                    .collect();
                writer.add_vectors(vectors).unwrap();
            }
        }

        /// Commit `docs` as one segment.
        fn commit_docs(index: &MultiVectorIndex, docs: &[(u64, usize)]) {
            let mut writer = index.writer().unwrap();
            add(writer.as_mut(), docs);
            writer.commit().unwrap();
        }

        /// The L2-normalized token vectors of `docs`, row-major in doc-id
        /// order: what a flush of them learns from.
        fn normalized_rows(docs: &[(u64, usize)]) -> Vec<f32> {
            let mut sorted = docs.to_vec();
            sorted.sort();
            let mut rows = Vec::new();
            for (doc_id, count) in sorted {
                for i in 0..count {
                    let mut v = Vector::new(token(doc_id, i));
                    v.normalize();
                    rows.extend_from_slice(&v.data);
                }
            }
            rows
        }

        /// `(kind, parameters)` of every sealed segment, newest first; the
        /// kind is `None` for an empty segment.
        fn segments(
            index: &MultiVectorIndex,
        ) -> Vec<(Option<MultiVectorStorage>, Option<BinaryParams>)> {
            index
                .shared
                .readers_newest_first()
                .unwrap()
                .0
                .iter()
                .map(|reader| {
                    let kind = reader
                        .entries()
                        .next()
                        .map(|e| reader.rows(e.doc_id).unwrap().unwrap().kind());
                    (kind, reader.binary_params().map(|p| (**p).clone()))
                })
                .collect()
        }

        fn known(index: &MultiVectorIndex) -> Option<BinaryParams> {
            match &*index.shared.binary.lock() {
                BinaryState::Known(params) => Some((**params).clone()),
                BinaryState::NotLoaded | BinaryState::Absent => None,
            }
        }

        fn raw_rows(index: &MultiVectorIndex, doc_id: u64) -> Vec<u8> {
            let snapshot = index.snapshot().unwrap();
            let rows = snapshot.rows(doc_id).unwrap().unwrap();
            rows.as_bytes().to_vec()
        }

        fn decode_with(params: &BinaryParams, values: &[f32]) -> Vec<f32> {
            let codec = RowCodec::Binary(params);
            let mut out = Vec::new();
            for row in values.as_chunks::<DIM>().0 {
                let mut bytes = Vec::new();
                codec.encode_row(row, &mut bytes);
                codec.decode_row(&bytes, DIM, &mut out);
            }
            out
        }

        #[test]
        fn test_a_flush_below_the_threshold_is_interim_and_learns_nothing() {
            let storage = storage();
            let index = open(&storage, MultiVectorStorage::Binary);
            let mut batch = docs(0, 63, 32);
            batch.push((63, 31));
            assert_eq!(batch.iter().map(|d| d.1).sum::<usize>(), MIN - 1);
            commit_docs(&index, &batch);
            assert_eq!(segments(&index), [(Some(INTERIM_KIND), None)]);
            assert!(matches!(*index.shared.binary.lock(), BinaryState::Absent));
        }

        #[test]
        fn test_a_flush_at_the_threshold_learns_from_its_buffer() {
            let storage = storage();
            let index = open(&storage, MultiVectorStorage::Binary);
            let batch = docs(0, 64, 32);
            commit_docs(&index, &batch);
            let expected = BinaryParams::train(DIM, &normalized_rows(&batch)).unwrap();
            assert_eq!(
                segments(&index),
                [(Some(MultiVectorStorage::Binary), Some(expected.clone()))]
            );
            assert_eq!(known(&index), Some(expected));
        }

        /// [`docs`], put one at a time with a buffer that is full at 64
        /// documents.
        fn put_docs(writer: &mut dyn VectorIndexWriter, docs: &[(u64, usize)]) {
            for doc in docs {
                writer.flush_if_full().unwrap();
                add(writer, std::slice::from_ref(doc));
            }
        }

        /// Issue #630: the parameters learned from a full buffer encode the
        /// segments the writer writes after it, and become the field's once
        /// the commit registers them. The buffers before it are too small to
        /// learn from.
        #[test]
        fn full_buffers_share_the_parameters_the_first_large_one_learned() {
            let _limits = small_buffer(64, usize::MAX);
            let storage = storage();
            let index = open(&storage, MultiVectorStorage::Binary);
            let mut writer = index.writer().unwrap();
            let learned_from = docs(100, 64, 32);
            put_docs(&mut *writer, &docs(0, 64, 1));
            put_docs(&mut *writer, &learned_from);
            // Large enough to learn other parameters from.
            put_docs(&mut *writer, &docs(200, 64, 40));
            put_docs(&mut *writer, &docs(300, 1, 1));
            assert_eq!(known(&index), None);

            writer.commit().unwrap();
            let expected = BinaryParams::train(DIM, &normalized_rows(&learned_from)).unwrap();
            let binary = (Some(MultiVectorStorage::Binary), Some(expected.clone()));
            assert_eq!(
                segments(&index),
                [
                    binary.clone(),
                    binary.clone(),
                    binary,
                    (Some(INTERIM_KIND), None)
                ]
            );
            assert_eq!(known(&index), Some(expected));
        }

        /// Issue #630: a rollback forgets the parameters learned from the
        /// segments it discards.
        #[test]
        fn a_rollback_forgets_the_parameters_of_the_segments_written_out() {
            let _limits = small_buffer(64, usize::MAX);
            let storage = storage();
            let index = open(&storage, MultiVectorStorage::Binary);
            let mut writer = index.writer().unwrap();
            put_docs(&mut *writer, &docs(0, 65, 32));
            assert_eq!(segment_files(&storage).len(), 1);
            writer.rollback().unwrap();

            put_docs(&mut *writer, &docs(100, 1, 1));
            writer.commit().unwrap();
            assert_eq!(segments(&index), [(Some(INTERIM_KIND), None)]);
            assert_eq!(known(&index), None);
        }

        #[test]
        fn test_write_without_commit_does_not_keep_learned_parameters() {
            let storage = storage();
            let index = open(&storage, MultiVectorStorage::Binary);
            let mut writer = index.writer().unwrap();
            add(writer.as_mut(), &docs(0, 64, 32));
            writer.write().unwrap();
            assert_eq!(known(&index), None);
        }

        #[test]
        fn test_later_flushes_and_a_reopened_index_reuse_the_parameters() {
            let storage = storage();
            let index = open(&storage, MultiVectorStorage::Binary);
            commit_docs(&index, &docs(0, 64, 32));
            let params = known(&index).unwrap();
            commit_docs(&index, &docs(100, 1, 1));
            drop(index);

            let reopened = open(&storage, MultiVectorStorage::Binary);
            assert!(matches!(
                *reopened.shared.binary.lock(),
                BinaryState::NotLoaded
            ));
            commit_docs(&reopened, &docs(101, 1, 1));
            let binary = (Some(MultiVectorStorage::Binary), Some(params));
            assert_eq!(
                segments(&reopened),
                [binary.clone(), binary.clone(), binary]
            );
        }

        #[test]
        fn test_interim_segments_below_the_threshold_merge_into_an_interim_segment() {
            let storage = storage();
            let index = open(&storage, MultiVectorStorage::Binary);
            for first in [0, 10, 20] {
                commit_docs(&index, &docs(first, 10, 32));
            }
            let before: Vec<Vec<u8>> = (0..30).map(|d| raw_rows(&index, d)).collect();
            index.optimize().unwrap();
            assert_eq!(segments(&index), [(Some(INTERIM_KIND), None)]);
            for (doc_id, bytes) in before.iter().enumerate() {
                assert_eq!(&raw_rows(&index, doc_id as u64), bytes);
            }
            assert!(matches!(*index.shared.binary.lock(), BinaryState::Absent));
        }

        #[test]
        fn test_a_merge_reaching_the_threshold_learns_and_converts_interim_segments() {
            let storage = storage();
            let index = open(&storage, MultiVectorStorage::Binary);
            for first in [0, 25, 50] {
                commit_docs(&index, &docs(first, 25, 32));
            }
            assert!(
                segments(&index)
                    .iter()
                    .all(|s| *s == (Some(INTERIM_KIND), None))
            );
            // The merge learns from the rows as stored: the interim decode.
            let stored: Vec<f32> = (0..75)
                .flat_map(|d| vectors_of(&index, d).unwrap())
                .collect();
            let expected = BinaryParams::train(DIM, &stored).unwrap();

            index.optimize().unwrap();
            assert_eq!(
                segments(&index),
                [(Some(MultiVectorStorage::Binary), Some(expected.clone()))]
            );
            assert_eq!(
                vectors_of(&index, 7).unwrap(),
                decode_with(&expected, &stored[7 * 32 * DIM..8 * 32 * DIM])
            );
            commit_docs(&index, &docs(100, 1, 1));
            assert_eq!(
                segments(&index)[0],
                (Some(MultiVectorStorage::Binary), Some(expected))
            );
        }

        /// Register a one-document segment holding `rows` encoded with
        /// `codec`, as if another flush had written it.
        fn register(index: &MultiVectorIndex, doc_id: u64, codec: RowCodec<'_>, rows: &[f32]) {
            let shared = &index.shared;
            let id = shared.core.manager().generate_segment_id();
            let entry = DocEntry {
                doc_id,
                vector_count: (rows.len() / DIM) as u32,
                pool_factor: 0,
            };
            write_segment(
                shared.core.storage().as_ref(),
                &Shared::file_name(&id),
                codec,
                DIM,
                &[entry],
                |_, sink| sink.write(rows),
            )
            .unwrap();
            shared
                .core
                .manager()
                .add_segment(ManagedSegmentInfo::new(id, 1, 0, 0))
                .unwrap();
        }

        #[test]
        fn test_merging_segments_with_equal_parameters_copies_their_bits() {
            let storage = storage();
            let index = open(&storage, MultiVectorStorage::Binary);
            commit_docs(&index, &docs(0, 64, 32));
            // Equal parameters in another allocation, as a reopened field
            // would read them back.
            let params = known(&index).unwrap();
            let codec = RowCodec::Binary(&params);
            let decode_bits = |bits: u8| {
                let mut out = Vec::new();
                codec.decode_row(&[bits], DIM, &mut out);
                out
            };
            let encode_bits = |values: &[f32]| {
                let mut out = Vec::new();
                codec.encode_row(values, &mut out);
                out[0]
            };

            // A bit pattern whose decode re-encodes to other bits: only a
            // verbatim copy keeps it. `c` is the midpoint of a pattern's
            // decode and its complement's.
            let pattern = (0u8..16)
                .find(|&p| encode_bits(&decode_bits(p)) != p)
                .expect("these parameters have a pattern that re-encodes differently");
            let center: Vec<f32> = decode_bits(pattern)
                .iter()
                .zip(decode_bits(!pattern & 0x0f))
                .map(|(a, b)| (a + b) / 2.0)
                .collect();
            let row: Vec<f32> = center
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    if pattern >> i & 1 == 1 {
                        c + 0.01
                    } else {
                        c - 0.01
                    }
                })
                .collect();
            assert_eq!(encode_bits(&row), pattern);
            register(&index, 2_000, codec, &[row.clone(), row].concat());

            let ids: Vec<u64> = (0..64).chain([2_000]).collect();
            let before: Vec<Vec<u8>> = ids.iter().map(|&d| raw_rows(&index, d)).collect();
            assert_eq!(before[64], [pattern, pattern]);

            index.optimize().unwrap();
            assert_eq!(segments(&index).len(), 1);
            for (doc_id, bytes) in ids.iter().zip(&before) {
                assert_eq!(&raw_rows(&index, *doc_id), bytes, "doc {doc_id}");
            }
        }

        #[test]
        fn test_merging_segments_with_different_parameters_transcodes() {
            let storage = storage();
            let index = open(&storage, MultiVectorStorage::Binary);
            commit_docs(&index, &docs(0, 64, 32));
            let p1 = known(&index).unwrap();
            let p2 = test_binary_params(DIM);
            assert_ne!(p1, p2);

            // A segment encoded under other parameters.
            let rows: Vec<f32> = (0..3).flat_map(|i| token(500, i)).collect();
            register(&index, 500, RowCodec::Binary(&p2), &rows);
            let under_p2 = vectors_of(&index, 500).unwrap();

            index.optimize().unwrap();
            assert_eq!(
                vectors_of(&index, 500).unwrap(),
                decode_with(&p1, &under_p2)
            );
        }

        #[test]
        fn test_binary_segments_decode_and_migrate_under_another_kind() {
            let storage = storage();
            let index = open(&storage, MultiVectorStorage::Binary);
            commit_docs(&index, &docs(0, 64, 32));
            let values = vectors_of(&index, 3).unwrap();
            drop(index);

            let f32_index = open(&storage, MultiVectorStorage::F32);
            assert_eq!(vectors_of(&f32_index, 3).unwrap(), values);
            f32_index.optimize().unwrap();
            assert_eq!(
                segments(&f32_index),
                [(Some(MultiVectorStorage::F32), None)]
            );
            assert_eq!(vectors_of(&f32_index, 3).unwrap(), values);
        }

        #[test]
        fn test_migrating_to_binary_learns_from_the_stored_f32_rows() {
            for (count, learns) in [(64, true), (63, false)] {
                let storage = storage();
                let batch = docs(0, count, 32);
                commit_docs(&open(&storage, MultiVectorStorage::F32), &batch);

                let index = open(&storage, MultiVectorStorage::Binary);
                index.optimize().unwrap();
                let expected = if learns {
                    let params = BinaryParams::train(DIM, &normalized_rows(&batch)).unwrap();
                    (Some(MultiVectorStorage::Binary), Some(params))
                } else {
                    (Some(INTERIM_KIND), None)
                };
                assert_eq!(segments(&index), [expected], "{count} documents");
            }
        }

        #[test]
        fn test_deleting_every_document_keeps_the_parameters() {
            let storage = storage();
            let index = open(&storage, MultiVectorStorage::Binary);
            let batch = docs(0, 64, 32);
            commit_docs(&index, &batch);
            let params = known(&index).unwrap();
            let mut writer = index.writer().unwrap();
            for (doc_id, _) in &batch {
                writer.delete_document(*doc_id).unwrap();
            }
            writer.commit().unwrap();
            index.persist_deletions().unwrap();

            index.optimize().unwrap();
            assert_eq!(segments(&index), [(None, Some(params.clone()))]);
            assert_eq!(known(&index), Some(params));
        }

        /// Fails every `rename_file` onto a name that ends with `onto`, the
        /// last step of writing a segment or the manifest; none when `None`.
        #[derive(Debug)]
        struct FailingRename {
            inner: Arc<dyn Storage>,
            onto: Mutex<Option<&'static str>>,
        }

        impl FailingRename {
            fn new(onto: Option<&'static str>) -> Arc<Self> {
                Arc::new(Self {
                    inner: storage(),
                    onto: Mutex::new(onto),
                })
            }
        }

        impl Storage for FailingRename {
            fn open_input(&self, name: &str) -> Result<Box<dyn StorageInput>> {
                self.inner.open_input(name)
            }
            fn create_output(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
                self.inner.create_output(name)
            }
            fn create_output_append(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
                self.inner.create_output_append(name)
            }
            fn file_exists(&self, name: &str) -> bool {
                self.inner.file_exists(name)
            }
            fn delete_file(&self, name: &str) -> Result<()> {
                self.inner.delete_file(name)
            }
            fn rename_file(&self, old_name: &str, new_name: &str) -> Result<()> {
                if self
                    .onto
                    .lock()
                    .is_some_and(|name| new_name.ends_with(name))
                {
                    return Err(LaurusError::storage(format!(
                        "injected failure renaming {old_name}"
                    )));
                }
                self.inner.rename_file(old_name, new_name)
            }
            fn list_files(&self) -> Result<Vec<String>> {
                self.inner.list_files()
            }
            fn file_size(&self, name: &str) -> Result<u64> {
                self.inner.file_size(name)
            }
            fn sync(&self) -> Result<()> {
                self.inner.sync()
            }
            fn metadata(&self, name: &str) -> Result<FileMetadata> {
                self.inner.metadata(name)
            }
            fn create_temp_output(&self, prefix: &str) -> Result<(String, Box<dyn StorageOutput>)> {
                self.inner.create_temp_output(prefix)
            }
            fn close(&mut self) -> Result<()> {
                Ok(())
            }
        }

        /// A segment that cannot be written leaves no parameters, and no file
        /// (Issue #630).
        #[test]
        fn test_parameters_learned_by_a_failed_flush_are_not_kept() {
            let failing = FailingRename::new(Some(LAYOUT.primary));
            let storage: Arc<dyn Storage> = failing.clone();
            let index = open(&storage, MultiVectorStorage::Binary);
            let mut writer = index.writer().unwrap();
            add(writer.as_mut(), &docs(0, 64, 32));
            assert!(writer.commit().is_err());
            assert_eq!(known(&index), None);
            assert!(segments(&index).is_empty());
            assert!(segment_files(&storage).is_empty());
        }

        /// Issue #630: when the manifest cannot be saved, the parameters
        /// learned from the segments written out are not the field's yet, but
        /// stay the writer's for the commit that registers the segments.
        #[test]
        fn parameters_become_the_fields_once_their_segments_are_registered() {
            let _limits = small_buffer(64, usize::MAX);
            let failing = FailingRename::new(None);
            let storage: Arc<dyn Storage> = failing.clone();
            let index = open(&storage, MultiVectorStorage::Binary);
            let mut writer = index.writer().unwrap();
            put_docs(&mut *writer, &docs(0, 65, 32));
            *failing.onto.lock() = Some("segments.json");
            assert!(writer.commit().is_err());
            assert_eq!(known(&index), None);
            assert!(segments(&index).is_empty());

            *failing.onto.lock() = None;
            writer.commit().unwrap();
            let learned_from = normalized_rows(&docs(0, 64, 32));
            let expected = BinaryParams::train(DIM, &learned_from).unwrap();
            let binary = (Some(MultiVectorStorage::Binary), Some(expected.clone()));
            assert_eq!(segments(&index), [binary.clone(), binary]);
            assert_eq!(known(&index), Some(expected));
        }
    }

    /// Token pooling (#1346): documents are pooled once, at ingest or by
    /// the merge that turns pooling on, and never again.
    mod pooling {
        use super::*;
        use crate::vector::core::multi_vector::BinaryParams;
        use crate::vector::core::token_pooling::{self, PooledTokens, TokenPooling, pooled_count};

        const DIM: usize = 4;

        fn config(storage: MultiVectorStorage, pool_factor: u32) -> MultiVectorIndexConfig {
            MultiVectorIndexConfig {
                dimension: DIM,
                distance_metric: DistanceMetric::Cosine,
                storage,
                pool_factor,
                ..MultiVectorIndexConfig::default()
            }
        }

        fn open(
            storage: &Arc<dyn Storage>,
            kind: MultiVectorStorage,
            pool_factor: u32,
        ) -> MultiVectorIndex {
            MultiVectorIndex::open_or_create(storage.clone(), "index", config(kind, pool_factor))
                .unwrap()
        }

        /// Token `i` of `doc_id`: deterministic and anisotropic.
        fn token(doc_id: u64, i: usize) -> Vec<f32> {
            let h = |k: u64| {
                let x = ((doc_id * 1_000 + i as u64) * 4 + k).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            };
            vec![
                0.8 + 0.4 * h(0),
                0.6 + 0.4 * h(1),
                -0.5 + 0.4 * h(2),
                0.4 * h(3),
            ]
        }

        /// Commit `docs` (`(doc id, token count)`) as one segment.
        fn commit_docs(index: &MultiVectorIndex, docs: &[(u64, usize)]) {
            let mut writer = index.writer().unwrap();
            for &(doc_id, count) in docs {
                let vectors = (0..count)
                    .map(|i| (doc_id, FIELD.to_string(), Vector::new(token(doc_id, i))))
                    .collect();
                writer.add_vectors(vectors).unwrap();
            }
            writer.commit().unwrap();
        }

        /// The normalized token vectors of a document, row-major.
        fn normalized(doc_id: u64, count: usize) -> Vec<f32> {
            (0..count)
                .flat_map(|i| {
                    let mut v = Vector::new(token(doc_id, i));
                    v.normalize();
                    v.data.as_ref().clone()
                })
                .collect()
        }

        /// What a factor-`f` Cosine field stores for a document.
        fn pooled(doc_id: u64, count: usize, factor: u32) -> Vec<f32> {
            let rows = normalized(doc_id, count);
            token_pooling::pool(&rows, DIM, factor, true).unwrap_or(rows)
        }

        /// Every document entry of every sealed segment, newest first.
        fn entries(index: &MultiVectorIndex) -> Vec<DocEntry> {
            index
                .shared
                .readers_newest_first()
                .unwrap()
                .0
                .iter()
                .flat_map(|reader| reader.entries().collect::<Vec<_>>())
                .collect()
        }

        fn raw_rows(index: &MultiVectorIndex, doc_id: u64) -> Vec<u8> {
            let snapshot = index.snapshot().unwrap();
            let rows = snapshot.rows(doc_id).unwrap().unwrap();
            rows.as_bytes().to_vec()
        }

        /// A document's token vectors as embedded, before normalization.
        fn raw(doc_id: u64, count: usize) -> Vec<Vector> {
            (0..count).map(|i| Vector::new(token(doc_id, i))).collect()
        }

        fn flat(vectors: &[Vector]) -> Vec<f32> {
            vectors
                .iter()
                .flat_map(|v| v.data.iter().copied())
                .collect()
        }

        fn cosine(factor: u32) -> TokenPooling {
            TokenPooling::new(DIM, factor, true)
        }

        /// A document's raw token vectors with the same vectors pooled in
        /// advance under `pooling`.
        fn prepared(doc_id: u64, count: usize, pooling: TokenPooling) -> FieldVectors {
            let vectors = raw(doc_id, count);
            FieldVectors {
                pooled: pooling.apply(&vectors),
                ..FieldVectors::new(FIELD, vectors)
            }
        }

        /// Commit one document, given through `add_prepared_document_vectors`,
        /// as one segment.
        fn commit_prepared(index: &MultiVectorIndex, doc_id: u64, fields: Vec<FieldVectors>) {
            let mut writer = index.writer().unwrap();
            writer
                .add_prepared_document_vectors(doc_id, fields)
                .unwrap();
            writer.commit().unwrap();
        }

        fn binary_params(index: &MultiVectorIndex) -> Option<BinaryParams> {
            index
                .shared
                .readers_newest_first()
                .unwrap()
                .0
                .iter()
                .find_map(|reader| reader.binary_params().map(|p| (**p).clone()))
        }

        #[test]
        fn test_ingest_pools_and_marks_documents() {
            let storage = storage();
            let index = open(&storage, MultiVectorStorage::F32, 2);
            commit_docs(&index, &[(1, 7), (2, 2)]);
            assert_eq!(
                entries(&index),
                [
                    DocEntry {
                        doc_id: 1,
                        vector_count: 4,
                        pool_factor: 2,
                    },
                    // Two rows cannot be reduced, but they were pooled by
                    // factor 2 all the same.
                    DocEntry {
                        doc_id: 2,
                        vector_count: 2,
                        pool_factor: 2,
                    },
                ]
            );
            assert_eq!(vectors_of(&index, 1).unwrap(), pooled(1, 7, 2));
            assert_eq!(vectors_of(&index, 2).unwrap(), normalized(2, 2));
        }

        #[test]
        fn test_unpooled_fields_mark_nothing() {
            let storage = storage();
            let index = open(&storage, MultiVectorStorage::F32, 1);
            commit_docs(&index, &[(1, 7)]);
            assert_eq!(entries(&index)[0].pool_factor, 0);
            assert_eq!(vectors_of(&index, 1).unwrap(), normalized(1, 7));
        }

        #[test]
        fn test_merges_never_pool_pooled_documents_again() {
            let storage = storage();
            let index = open(&storage, MultiVectorStorage::F32, 2);
            commit_docs(&index, &[(1, 9), (2, 5)]);
            commit_docs(&index, &[(3, 12)]);
            let before: Vec<Vec<u8>> = (1..=3).map(|d| raw_rows(&index, d)).collect();
            index.optimize().unwrap();
            let after = entries(&index);
            assert_eq!(after.len(), 3);
            assert!(after.iter().all(|e| e.pool_factor == 2), "{after:?}");
            for (doc_id, bytes) in (1..=3).zip(&before) {
                assert_eq!(&raw_rows(&index, doc_id), bytes, "doc {doc_id}");
            }
        }

        #[test]
        fn test_turning_pooling_on_pools_the_stored_vectors_like_ingest() {
            let docs = [(1, 9), (2, 5), (3, 2), (4, 30)];
            let storage = storage();
            {
                let index = open(&storage, MultiVectorStorage::F32, 1);
                commit_docs(&index, &docs[..2]);
                commit_docs(&index, &docs[2..]);
            }
            // What `update_field` does for 1 -> 4: reopen, then optimize.
            let index = open(&storage, MultiVectorStorage::F32, 4);
            index.optimize().unwrap();

            let fresh_storage = self::storage();
            let fresh = open(&fresh_storage, MultiVectorStorage::F32, 4);
            commit_docs(&fresh, &docs);
            for &(doc_id, count) in &docs {
                assert_eq!(
                    raw_rows(&index, doc_id),
                    raw_rows(&fresh, doc_id),
                    "doc {doc_id}"
                );
                assert_eq!(
                    vectors_of(&index, doc_id).unwrap().len(),
                    pooled_count(count, 4) * DIM
                );
            }
            assert!(entries(&index).iter().all(|e| e.pool_factor == 4));
        }

        #[test]
        fn test_a_merge_without_pooling_keeps_each_documents_marker() {
            let storage = storage();
            {
                let index = open(&storage, MultiVectorStorage::F32, 2);
                commit_docs(&index, &[(1, 9)]);
            }
            let index = open(&storage, MultiVectorStorage::F32, 1);
            commit_docs(&index, &[(2, 9)]);
            index.optimize().unwrap();
            let after = entries(&index);
            assert_eq!(
                after.iter().map(|e| e.pool_factor).collect::<Vec<_>>(),
                [2, 0]
            );
            assert_eq!(vectors_of(&index, 1).unwrap(), pooled(1, 9, 2));
            assert_eq!(vectors_of(&index, 2).unwrap(), normalized(2, 9));
        }

        /// 64 documents of 32 tokens: 2048 token vectors as ingested, 1024
        /// after factor-2 pooling.
        fn corpus(first: u64, docs: u64) -> Vec<(u64, usize)> {
            (first..first + docs).map(|d| (d, 32)).collect()
        }

        #[test]
        fn test_binary_counts_and_learns_from_pooled_vectors_at_flush() {
            let storage = storage();
            let index = open(&storage, MultiVectorStorage::Binary, 2);
            commit_docs(&index, &corpus(0, 64));
            assert_eq!(binary_params(&index), None, "1024 pooled rows stay interim");

            let storage = self::storage();
            let index = open(&storage, MultiVectorStorage::Binary, 2);
            let docs = corpus(0, 128);
            commit_docs(&index, &docs);
            let sample: Vec<f32> = docs.iter().flat_map(|&(d, n)| pooled(d, n, 2)).collect();
            assert_eq!(sample.len() / DIM, BinaryParams::MIN_TRAINING_ROWS);
            assert_eq!(
                binary_params(&index),
                Some(BinaryParams::train(DIM, &sample).unwrap())
            );
        }

        #[test]
        fn test_binary_counts_and_learns_from_pooled_vectors_at_merge() {
            let docs = corpus(0, 128);
            let storage = storage();
            {
                let index = open(&storage, MultiVectorStorage::F32, 1);
                commit_docs(&index, &docs);
            }
            let index = open(&storage, MultiVectorStorage::Binary, 2);
            index.optimize().unwrap();
            let sample: Vec<f32> = docs.iter().flat_map(|&(d, n)| pooled(d, n, 2)).collect();
            assert_eq!(
                binary_params(&index),
                Some(BinaryParams::train(DIM, &sample).unwrap())
            );
            assert!(entries(&index).iter().all(|e| e.pool_factor == 2));
        }

        /// A field that, before pooling was turned on, stored documents of
        /// several lengths (two too short to pool), a stale copy and a
        /// deleted document, plus one document a factor-2 field pooled.
        fn mixed_storage() -> Arc<dyn Storage> {
            let storage = storage();
            {
                let index = open(&storage, MultiVectorStorage::F32, 1);
                commit_docs(&index, &[(1, 9), (2, 2), (3, 30), (4, 5)]);
                commit_docs(&index, &[(5, 17), (6, 1), (3, 12)]);
                index.soft_delete_document(4).unwrap();
                index.persist_deletions().unwrap();
            }
            {
                let index = open(&storage, MultiVectorStorage::F32, 2);
                commit_docs(&index, &[(7, 11)]);
            }
            storage
        }

        /// Merge every segment of [`mixed_storage`] into a factor-2 field,
        /// pooling in windows of `budget` bytes on `threads` threads.
        ///
        /// # Returns
        ///
        /// The merged index and its one segment's bytes.
        #[cfg(feature = "native")]
        fn merged_bytes(budget: usize, threads: usize) -> (MultiVectorIndex, Vec<u8>) {
            let storage = mixed_storage();
            let index = open(&storage, MultiVectorStorage::F32, 2);
            let segments = index.shared.core.manager().list_segments();
            let deletions = index.shared.core.deletion_snapshot().unwrap();
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    index.shared.merge_within(
                        segments,
                        deletions.as_deref(),
                        budget,
                        SourceFiles::Delete,
                    )
                })
                .unwrap();
            let merged = index.shared.core.manager().list_segments();
            assert_eq!(merged.len(), 1);
            let mut bytes = Vec::new();
            storage
                .open_input(&Shared::file_name(&merged[0].segment_id))
                .unwrap()
                .read_to_end(&mut bytes)
                .unwrap();
            (index, bytes)
        }

        /// Issue #1429: a merge pools window by window, each window's
        /// documents at the same time, and writes the same segment whatever
        /// the windows and the threads: what ingest by factor 2 stores.
        #[cfg(feature = "native")]
        #[test]
        fn test_merges_write_the_same_segment_whatever_the_windows_and_threads() {
            let (index, reference) = merged_bytes(usize::MAX, 1);
            // Documents 1, 3 and 5 shrink; this budget groups 1 and 3.
            let medium = pooling_bytes(9, DIM) + pooling_bytes(17, DIM);
            for budget in [0, medium, usize::MAX] {
                for threads in [1, 4] {
                    assert_eq!(
                        merged_bytes(budget, threads).1,
                        reference,
                        "budget {budget}, {threads} threads"
                    );
                }
            }

            let fresh = open(&storage(), MultiVectorStorage::F32, 2);
            commit_docs(&fresh, &[(1, 9), (2, 2), (3, 12), (5, 17), (6, 1), (7, 11)]);
            for doc_id in [1, 2, 3, 5, 6, 7] {
                assert_eq!(
                    raw_rows(&index, doc_id),
                    raw_rows(&fresh, doc_id),
                    "doc {doc_id}"
                );
            }
            assert_eq!(vectors_of(&index, 4), None);
            assert!(entries(&index).iter().all(|e| e.pool_factor == 2));
        }

        #[test]
        fn test_token_pooling_reports_the_fields_pooling() {
            assert_eq!(
                open(&storage(), MultiVectorStorage::F32, 1).token_pooling(FIELD),
                None
            );
            assert_eq!(
                open(&storage(), MultiVectorStorage::F32, 3).token_pooling(FIELD),
                Some(cosine(3))
            );
        }

        /// Vectors pooled the way the field pools are stored as they are:
        /// neither pooled nor normalized again.
        #[test]
        fn test_vectors_pooled_the_way_the_field_pools_are_kept_bit_for_bit() {
            let index = open(&storage(), MultiVectorStorage::F32, 2);
            // Half the real pooled rows: no longer unit vectors, so
            // normalizing them again changes them, and not what the writer
            // pools from the raw vectors.
            let kept: Vec<Vector> = pooled(1, 7, 2)
                .as_chunks::<DIM>()
                .0
                .iter()
                .map(|row| Vector::new(row.iter().map(|x| x * 0.5).collect()))
                .collect();
            let renormalized: Vec<Vector> = kept.iter().map(Vector::normalized).collect();
            assert_ne!(flat(&renormalized), flat(&kept));
            assert_ne!(flat(&kept), pooled(1, 7, 2));

            let tagged = PooledTokens::tagged(cosine(2), 7, kept.clone());
            commit_prepared(
                &index,
                1,
                vec![FieldVectors {
                    pooled: Some(tagged),
                    ..FieldVectors::new(FIELD, raw(1, 7))
                }],
            );
            assert_eq!(vectors_of(&index, 1).unwrap(), flat(&kept));
            assert_eq!(entries(&index)[0].pool_factor, 2);
        }

        /// What `TokenPooling::apply` pools outside the writer is what the
        /// writer stores when it pools the raw vectors itself.
        #[test]
        fn test_prepared_vectors_store_what_the_writer_pools() {
            let docs = [(1, 9), (2, 2), (3, 30)];
            let index = open(&storage(), MultiVectorStorage::F32, 2);
            for &(doc_id, count) in &docs {
                commit_prepared(&index, doc_id, vec![prepared(doc_id, count, cosine(2))]);
            }
            let fresh = open(&storage(), MultiVectorStorage::F32, 2);
            commit_docs(&fresh, &docs);
            for &(doc_id, _) in &docs {
                assert_eq!(
                    raw_rows(&index, doc_id),
                    raw_rows(&fresh, doc_id),
                    "doc {doc_id}"
                );
            }
        }

        /// Vectors pooled under another factor are pooled again from the
        /// raw vectors, so the marker always describes the rows.
        #[test]
        fn test_vectors_pooled_by_another_factor_are_pooled_again() {
            let index = open(&storage(), MultiVectorStorage::F32, 4);
            commit_prepared(&index, 1, vec![prepared(1, 9, cosine(2))]);
            assert_eq!(vectors_of(&index, 1).unwrap(), pooled(1, 9, 4));
            assert_eq!(entries(&index)[0].pool_factor, 4);

            let index = open(&storage(), MultiVectorStorage::F32, 1);
            commit_prepared(&index, 1, vec![prepared(1, 9, cosine(4))]);
            assert_eq!(vectors_of(&index, 1).unwrap(), normalized(1, 9));
            assert_eq!(entries(&index)[0].pool_factor, 0);
        }

        /// Vectors pooled for a `Cosine` field (normalized) are pooled again
        /// by a field of the same factor that does not normalize.
        #[test]
        fn test_vectors_pooled_for_another_metric_are_pooled_again() {
            let config = MultiVectorIndexConfig {
                distance_metric: DistanceMetric::DotProduct,
                ..config(MultiVectorStorage::F32, 2)
            };
            let index = MultiVectorIndex::open_or_create(storage(), "index", config).unwrap();
            commit_prepared(&index, 1, vec![prepared(1, 9, cosine(2))]);
            let expected = token_pooling::pool(&flat(&raw(1, 9)), DIM, 2, false).unwrap();
            assert_ne!(expected, pooled(1, 9, 2));
            assert_eq!(vectors_of(&index, 1).unwrap(), expected);
        }

        /// Pooled vectors that were pooled from a different number of
        /// vectors than they come with are not kept.
        #[test]
        fn test_vectors_pooled_from_other_vectors_are_pooled_again() {
            let index = open(&storage(), MultiVectorStorage::F32, 2);
            commit_prepared(
                &index,
                1,
                vec![FieldVectors {
                    pooled: cosine(2).apply(&raw(1, 9)),
                    ..FieldVectors::new(FIELD, raw(1, 7))
                }],
            );
            assert_eq!(vectors_of(&index, 1).unwrap(), pooled(1, 7, 2));
        }

        /// Several entries for one document are pooled together, whatever
        /// the first entry was pooled to on its own.
        #[test]
        fn test_several_entries_pool_their_concatenation() {
            let index = open(&storage(), MultiVectorStorage::F32, 2);
            let all = raw(1, 9);
            let first = FieldVectors {
                pooled: cosine(2).apply(&all[..5]),
                ..FieldVectors::new(FIELD, all[..5].to_vec())
            };
            assert!(first.pooled.is_some());
            commit_prepared(
                &index,
                1,
                vec![first, FieldVectors::new(FIELD, all[5..].to_vec())],
            );
            assert_eq!(vectors_of(&index, 1).unwrap(), pooled(1, 9, 2));
        }

        /// A vector of another dimension is rejected even when the document
        /// comes with pooled vectors the writer would keep.
        #[test]
        fn test_vectors_of_another_dimension_are_rejected_even_when_pooled() {
            let index = open(&storage(), MultiVectorStorage::F32, 2);
            let mut vectors = raw(1, 7);
            let pooled = cosine(2).apply(&vectors);
            assert!(pooled.is_some());
            vectors[3] = Vector::new(vec![1.0; DIM + 1]);
            let mut writer = index.writer().unwrap();
            let err = writer
                .add_prepared_document_vectors(
                    1,
                    vec![FieldVectors {
                        pooled,
                        ..FieldVectors::new(FIELD, vectors)
                    }],
                )
                .unwrap_err();
            assert!(err.to_string().contains("dimension"), "{err}");
            assert!(!writer.has_pending_changes());
        }
    }

    /// Issue #1494: a config update that repeats the index's own config,
    /// the only metadata-only change of a multi-vector field, is accepted;
    /// one of another kind of index, dimension or distance is refused.
    #[test]
    fn update_config_accepts_its_own_config_and_refuses_another_layout() {
        use crate::vector::index::config::FlatIndexConfig;

        let index = open(&storage());
        index
            .update_config(VectorIndexTypeConfig::MultiVector(config(
                DistanceMetric::DotProduct,
            )))
            .unwrap();

        let other_kind = VectorIndexTypeConfig::Flat(FlatIndexConfig {
            dimension: 2,
            distance_metric: DistanceMetric::DotProduct,
            ..Default::default()
        });
        let other_dimension = VectorIndexTypeConfig::MultiVector(MultiVectorIndexConfig {
            dimension: 3,
            ..config(DistanceMetric::DotProduct)
        });
        let other_distance = VectorIndexTypeConfig::MultiVector(config(DistanceMetric::Cosine));
        let accepted: Vec<&str> = [
            ("another kind", other_kind),
            ("another dimension", other_dimension),
            ("another distance", other_distance),
        ]
        .into_iter()
        .filter_map(|(case, refused)| match index.update_config(refused) {
            Err(LaurusError::InvalidArgument(_)) => None,
            _ => Some(case),
        })
        .collect();
        assert!(accepted.is_empty(), "not refused: {accepted:?}");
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

    /// Add document `id` as a put does: write a full buffer out, delete the
    /// document, then add its token vectors.
    fn put(writer: &mut dyn VectorIndexWriter, id: u64, vectors: &[[f32; 2]]) {
        writer.flush_if_full().unwrap();
        writer.delete_document(id).unwrap();
        writer.add_vectors(tokens(id, vectors)).unwrap();
    }

    /// The documents a snapshot of `index` finds, in id order, each with its
    /// token vectors.
    fn documents(index: &MultiVectorIndex) -> Vec<(u64, Vec<f32>)> {
        let reader = index.reader().unwrap();
        let ids = reader.doc_ids_for_field(FIELD).to_vec();
        ids.into_iter()
            .map(|id| (id, vectors_of(index, id).unwrap()))
            .collect()
    }

    fn registered(index: &MultiVectorIndex) -> Vec<ManagedSegmentInfo> {
        index.shared.core.manager().list_segments()
    }

    /// Issue #630: a full buffer is written out as a segment, whether it
    /// reached the limit of documents or the one of bytes, which no snapshot
    /// sees until a commit registers it with the others.
    #[test]
    fn a_full_buffer_is_written_out_and_seen_after_the_commit() {
        // Two documents of two token vectors either way: 72 bytes a vector.
        for (limit, documents_limit, bytes) in [
            ("documents", 2, usize::MAX),
            ("bytes", usize::MAX, 4 * (2 * 4 + 64)),
        ] {
            let _limits = small_buffer(documents_limit, bytes);
            let storage = storage();
            let index = open(&storage);
            let mut writer = index.writer().unwrap();
            for id in 1..=5 {
                let x = id as f32;
                put(&mut *writer, id, &[[x, 0.0], [0.0, x]]);
            }

            assert_eq!(segment_files(&storage).len(), 2, "{limit}");
            assert_eq!(writer.pending_docs(), 5, "{limit}");
            assert_eq!(writer.next_vector_id(), 6, "{limit}");
            assert_eq!(writer.estimated_memory_usage(), 2 * 72, "{limit}");
            assert!(registered(&index).is_empty(), "{limit}");
            assert!(documents(&index).is_empty(), "{limit}");

            writer.commit().unwrap();
            let expected: Vec<_> = (1..=5)
                .map(|id| (id, vec![id as f32, 0.0, 0.0, id as f32]))
                .collect();
            assert_eq!(documents(&index), expected, "{limit}");
            assert_eq!(registered(&index).len(), 3, "{limit}");
            assert_eq!(index.stats().unwrap().vector_count, 5, "{limit}");
            assert!(!writer.has_pending_changes(), "{limit}");
            assert_eq!(writer.pending_docs(), 0, "{limit}");
            assert_eq!(documents(&open(&storage)), expected, "{limit}");
        }
    }

    /// Issue #630: a commit registers the segments written out before it
    /// even when it finds the buffer empty, and the writer has changes to
    /// commit until then.
    #[test]
    fn a_commit_with_an_empty_buffer_registers_the_segments_written_out() {
        let _limits = small_buffer(1, usize::MAX);
        let storage = storage();
        let index = open(&storage);
        let mut writer = index.writer().unwrap();
        put(&mut *writer, 7, &[[1.0, 2.0]]);
        writer.flush_if_full().unwrap();
        assert_eq!(writer.estimated_memory_usage(), 0);
        assert!(writer.has_pending_changes());
        assert_eq!(writer.next_vector_id(), 8);

        writer.commit().unwrap();
        assert_eq!(documents(&index), [(7, vec![1.0, 2.0])]);
        assert_eq!(registered(&index).len(), 1);
        writer.commit().unwrap();
        assert_eq!(registered(&index).len(), 1);

        // A sealed writer does not write its buffer, full as it is, again:
        // the file of its segment does not come back.
        let mut writer = index.writer().unwrap();
        put(&mut *writer, 8, &[[3.0, 4.0]]);
        writer.commit().unwrap();
        let sealed = &registered(&index)[1].segment_id;
        storage.delete_file(&Shared::file_name(sealed)).unwrap();
        writer.flush_if_full().unwrap();
        assert!(!segment_files(&storage).contains(sealed));
    }

    /// Issue #630: the size of the buffer, which each put asks for, follows
    /// every change of it.
    #[test]
    fn the_size_of_the_buffer_follows_its_changes() {
        const VECTOR: usize = 2 * 4 + 64;
        let storage = storage();
        let index = open(&storage);
        let mut writer = index.writer().unwrap();
        let mut sizes = vec![writer.estimated_memory_usage()];
        writer.add_vectors(tokens(1, &[[1.0, 0.0]; 5])).unwrap();
        writer.add_vectors(tokens(2, &[[1.0, 0.0]; 3])).unwrap();
        sizes.push(writer.estimated_memory_usage());
        // Replaced without a delete, deleted, and deleted once more.
        writer.add_vectors(tokens(1, &[[1.0, 0.0]; 2])).unwrap();
        sizes.push(writer.estimated_memory_usage());
        writer.delete_document(2).unwrap();
        writer.delete_document(2).unwrap();
        sizes.push(writer.estimated_memory_usage());
        writer.rollback().unwrap();
        sizes.push(writer.estimated_memory_usage());
        assert_eq!(sizes, [0, 8 * VECTOR, 5 * VECTOR, 2 * VECTOR, 0]);
    }

    /// Issue #630: a document written out before the commit is deleted and
    /// replaced like a buffered one, and `holds_live_buffered_vector` counts
    /// it until then.
    #[test]
    fn a_document_written_out_before_the_commit_is_deleted_and_replaced() {
        let _limits = small_buffer(1, usize::MAX);
        let storage = storage();
        let index = open(&storage);
        let mut writer = index.writer().unwrap();
        for id in 1..=3 {
            put(&mut *writer, id, &[[id as f32, 0.0]]);
        }
        put(&mut *writer, 2, &[[9.0, 0.0], [8.0, 0.0]]);
        writer.flush_if_full().unwrap();
        // Once by the writer, as a put of the same id does, and once by the
        // index, as a delete does.
        writer.delete_document(1).unwrap();
        index.soft_delete_document(3).unwrap();
        assert!(writer.holds_live_buffered_vector(FIELD).unwrap());

        writer.commit().unwrap();
        assert_eq!(documents(&index), [(2, vec![9.0, 0.0, 8.0, 0.0])]);

        let mut writer = index.writer().unwrap();
        put(&mut *writer, 4, &[[4.0, 0.0]]);
        writer.flush_if_full().unwrap();
        index.soft_delete_document(4).unwrap();
        assert!(!writer.holds_live_buffered_vector(FIELD).unwrap());
    }

    /// Issue #630: a rollback discards the segments written out since the
    /// last commit, and their files.
    #[test]
    fn a_rollback_discards_the_segments_written_out() {
        let _limits = small_buffer(1, usize::MAX);
        let storage = storage();
        let index = open(&storage);
        commit(&index, &[(1, &[[1.0, 0.0]])]);
        let committed = segment_files(&storage);

        let mut writer = index.writer().unwrap();
        for id in 2..=4 {
            put(&mut *writer, id, &[[id as f32, 0.0]]);
        }
        assert_eq!(segment_files(&storage).len(), committed.len() + 2);
        writer.rollback().unwrap();
        assert_eq!(segment_files(&storage), committed);
        assert!(!writer.has_pending_changes());
        assert_eq!((writer.pending_docs(), writer.next_vector_id()), (0, 0));

        put(&mut *writer, 5, &[[5.0, 0.0]]);
        writer.commit().unwrap();
        assert_eq!(
            documents(&index),
            [(1, vec![1.0, 0.0]), (5, vec![5.0, 0.0])]
        );
    }

    /// Issue #630: the merges after a commit go on until no tier is full,
    /// since one commit can register the segments of several.
    #[test]
    fn a_commit_of_many_segments_is_merged_until_no_tier_is_full() {
        const DOCUMENTS: u64 = 35;

        let _limits = small_buffer(1, usize::MAX);
        let storage = storage();
        let index = open(&storage);
        let mut writer = index.writer().unwrap();
        for id in 1..=DOCUMENTS {
            put(&mut *writer, id, &[[id as f32, 0.0]]);
        }
        writer.commit().unwrap();
        assert_eq!(registered(&index).len(), DOCUMENTS as usize);

        assert!(index.maybe_auto_compact().unwrap());
        // Three merges of ten segments, and the five left.
        assert_eq!(registered(&index).len(), 8);
        assert_eq!(segment_files(&storage).len(), 8);
        assert!(!index.maybe_auto_compact().unwrap());
        let expected: Vec<_> = (1..=DOCUMENTS)
            .map(|id| (id, vec![id as f32, 0.0]))
            .collect();
        assert_eq!(documents(&index), expected);
    }

    /// Issue #630: a buffer is full at so many documents, however small, that
    /// a tier of full buffers fits in one merged segment: the merge policy
    /// would skip a larger one, and leave its segments.
    #[test]
    fn a_tier_of_full_buffers_can_be_merged() {
        let open_with = |max_documents_per_segment, merge_factor| {
            let config = MultiVectorIndexConfig {
                max_documents_per_segment,
                merge_factor,
                ..config(DistanceMetric::DotProduct)
            };
            MultiVectorIndex::open_or_create(storage(), "index", config).unwrap()
        };
        let limits = |index: MultiVectorIndex| {
            let limits = index.shared.core.buffer_limits();
            (limits.max_buffered_vectors, limits.max_buffer_memory)
        };
        assert_eq!(limits(open(&storage())), (1_638, 256 << 20));
        assert_eq!(limits(open_with(10_000_000, 10)), (100_000, 256 << 20));

        let index = open_with(7, 3);
        let mut writer = index.writer().unwrap();
        for id in 1..=7 {
            put(&mut *writer, id, &[[id as f32, 0.0]]);
        }
        writer.commit().unwrap();
        let counts = || {
            let segments = registered(&index);
            segments.iter().map(|s| s.vector_count).collect::<Vec<_>>()
        };
        assert_eq!(counts(), [2, 2, 2, 1]);
        assert!(index.maybe_auto_compact().unwrap());
        let mut merged = counts();
        merged.sort_unstable();
        assert_eq!(merged, [2, 5]);
        assert_eq!(documents(&index).len(), 7);
    }

    /// Three documents, one segment each, with document 2 deleted.
    fn three_segments_with_a_delete(storage: &Arc<dyn Storage>) -> MultiVectorIndex {
        let index = open(storage);
        for doc_id in 1..=3u64 {
            let x = doc_id as f32;
            commit(&index, &[(doc_id, &[[x, 1.0], [1.0, x]])]);
        }
        index.soft_delete_document(2).unwrap();
        index
    }

    /// Issue #1678: a snapshot that listed the segments a merge replaces
    /// loads their readers while the merge waits to delete their files.
    ///
    /// Right after the snapshot lists the segments, a hook runs `optimize`
    /// on another thread and waits for its first event: the merge publishes,
    /// then its deletion finds the snapshot holding the gate, reports
    /// `Waiting` and waits. Without the gate the merge would finish,
    /// deleting the files, before the snapshot loads them. Afterwards only
    /// the merged segment's files are left, and no replaced segment's
    /// reader stays cached.
    #[test]
    fn a_snapshot_that_listed_the_segments_a_merge_replaces_loads_them() {
        use std::cell::RefCell;
        use std::rc::Rc;
        use std::sync::mpsc;
        use std::time::Duration;

        use crate::vector::index::segment::manager::test_hooks;

        let storage = storage();
        let index = Arc::new(three_segments_with_a_delete(&storage));
        let sources: Vec<String> = index
            .shared
            .core
            .manager()
            .list_segments()
            .into_iter()
            .map(|s| s.segment_id)
            .collect();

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
                        let _ = waiting.send("waiting".to_string());
                    });
                    let result = match index.optimize() {
                        Ok(()) => "finished".to_string(),
                        Err(e) => format!("failed: {e}"),
                    };
                    let _ = events.send(result);
                });
                *first.borrow_mut() = received.recv_timeout(Duration::from_secs(60)).ok();
                *merger.borrow_mut() = Some((handle, received));
            });
        }

        let mut failures = Vec::new();
        match index.snapshot() {
            Ok(snapshot) => {
                let live: Vec<u64> = (1..=3)
                    .filter(|doc_id| snapshot.vectors(*doc_id).unwrap().is_some())
                    .collect();
                if live != [1, 3] {
                    failures.push(format!("the snapshot holds {live:?}, expected [1, 3]"));
                }
            }
            Err(e) => failures.push(format!("the snapshot failed: {e}")),
        }
        let (handle, received) = merger
            .borrow_mut()
            .take()
            .expect("the hook after the listing runs");
        handle.join().unwrap();
        let events: Vec<String> = first
            .borrow_mut()
            .take()
            .into_iter()
            .chain(received.try_iter())
            .collect();
        if events != ["waiting", "finished"] {
            failures.push(format!(
                "the merge reported {events:?}, expected it to wait for the snapshot and then \
                 succeed"
            ));
        }
        let left = segment_files(&storage);
        if left.len() != 1 || sources.iter().any(|id| left.contains(id)) {
            failures.push(format!(
                "segment files {left:?} are left, expected only the merged one, none of \
                 {sources:?}"
            ));
        }
        let cached: Vec<&String> = sources
            .iter()
            .filter(|id| index.shared.readers.contains(id))
            .collect();
        if !cached.is_empty() {
            failures.push(format!(
                "the readers of replaced segments {cached:?} stay cached"
            ));
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// Issue #1678: a snapshot pairs its readers with the deletion bitmap it
    /// read while it held the segments. A full merge that ends after the
    /// loads forgets the marks of the documents it dropped, which the
    /// readers of the replaced segments still hold; the snapshot must still
    /// leave those documents out.
    #[test]
    fn a_snapshot_pairs_its_readers_with_the_marks_they_were_read_with() {
        use crate::vector::index::segment::manager::test_hooks;

        let storage = storage();
        let index = Arc::new(three_segments_with_a_delete(&storage));
        {
            let index = Arc::clone(&index);
            test_hooks::set_after_build(move || index.optimize().unwrap());
        }
        let snapshot = index.snapshot().unwrap();
        assert_eq!(
            index.shared.core.deleted_count().unwrap(),
            0,
            "the merge in the hook forgets the marks it reclaimed"
        );
        let live: Vec<u64> = (1..=3)
            .filter(|doc_id| snapshot.vectors(*doc_id).unwrap().is_some())
            .collect();
        assert_eq!(live, [1, 3], "a reclaimed document is back in the snapshot");
    }
}
