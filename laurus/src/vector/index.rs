//! Vector indexing module for building and maintaining vector indexes.
//!
//! This module handles all vector index construction, maintenance, and optimization:
//! - Building HNSW, Flat, and IVF indexes
//! - Text embedding generation
//! - Vector quantization and compression
//! - Index optimization and maintenance

pub mod config;
pub mod f16_storage;
#[cfg(test)]
mod f16_tests;
pub mod factory;
pub mod field;
pub mod flat;
pub mod format;
pub mod hnsw;
pub mod io;
pub mod ivf;
pub mod multi_field;
pub mod multivector;
pub mod pq_codebook;
pub mod pq_fastscan_avx2;
#[cfg(feature = "pq-fastscan")]
pub mod pq_fastscan_io;
pub mod pq_fastscan_neon;
pub mod pq_fastscan_storage;
pub mod pq_io;
pub mod pq_storage;
pub mod quantized_io;
pub mod quantized_segment;
pub mod quantized_storage;
#[cfg(test)]
mod read_error_tests;
pub mod rerank_sidecar;
pub mod rerank_storage;
pub(crate) mod row;
pub(crate) mod row_pool;
pub mod segment;
pub mod segmented_field;
#[cfg(test)]
mod sidecar_mapped_tests;
#[cfg(test)]
mod sq8_mapped_tests;
pub mod storage;
pub mod wal;

use std::sync::Arc;

use parking_lot::RwLock;

use crate::embedding::embedder::Embedder;
use crate::error::{LaurusError, Result};
use crate::storage::Storage;
use crate::vector::core::token_pooling::TokenPooling;
use crate::vector::core::vector::Vector;
use crate::vector::index::config::{
    FlatIndexConfig, HnswIndexConfig, IvfIndexConfig, VectorIndexTypeConfig,
};
use crate::vector::reader::VectorIndexReader;
use crate::vector::search::searcher::VectorIndexSearcher;
use crate::vector::writer::VectorIndexWriter;

/// Trait for vector index implementations.
///
/// This trait defines the low-level interface for individual vector indexes
/// (Flat, HNSW, IVF, etc.). Each index type implements this trait to provide
/// reader/writer access and basic lifecycle management.
///
/// This is analogous to [`crate::lexical::index::LexicalIndex`] in the lexical module.
/// For high-level, document-centric operations, see
/// [`crate::vector::store::VectorStore`] which manages multiple
/// vector fields and handles document-level operations.
pub trait VectorIndex: Send + Sync + std::fmt::Debug {
    /// Get a reader for this index.
    ///
    /// Returns a reader that can be used to query the index.
    fn reader(&self) -> Result<Arc<dyn VectorIndexReader>>;

    /// Get a writer for this index.
    ///
    /// Returns a writer that can be used to add or update vectors.
    fn writer(&self) -> Result<Box<dyn VectorIndexWriter>>;

    /// Get the storage backend for this index.
    ///
    /// Returns a reference to the underlying storage.
    fn storage(&self) -> &Arc<dyn Storage>;

    /// Close the index and release resources.
    ///
    /// This should flush any pending writes and release all resources.
    /// Uses interior mutability for thread-safe access.
    fn close(&self) -> Result<()>;

    /// Check if the index is closed.
    ///
    /// Returns true if the index has been closed.
    fn is_closed(&self) -> bool;

    /// Get index statistics.
    ///
    /// Returns statistics about the index such as vector count, dimension, etc.
    fn stats(&self) -> Result<VectorIndexStats>;

    /// Optimize the index.
    ///
    /// Performs index optimization to improve query performance.
    /// Uses interior mutability for thread-safe access.
    fn optimize(&self) -> Result<()>;

    /// [`Self::optimize`], telling a failure before its merge published
    /// apart from one after it (Issue #1538).
    ///
    /// [`Self::rebuild_field`] merges a new index opened over a field's
    /// files, through [`Self::publish_full_merge`]. Once the merge has
    /// published, only that index can read the field, so the caller must
    /// keep it even if a later step fails.
    ///
    /// The default reports every [`Self::optimize`] error as one before the
    /// publish. The segmented indexes and the MultiVector index override
    /// it: after their merge publishes its manifest, the sync of that
    /// manifest can fail, and their optimize then keeps the source
    /// segments' files and the deletion marks in case a crash brings back
    /// the previous manifest (Issue #1542); otherwise it forgets the
    /// reclaimed deletions, which can fail too.
    ///
    /// # Returns
    ///
    /// `None` when every step succeeded, or the error of a step after the
    /// merge published. The index is usable either way.
    ///
    /// # Errors
    ///
    /// Returns an error if the optimization failed before it published
    /// anything.
    fn optimize_until_published(&self) -> Result<Option<LaurusError>> {
        self.optimize().map(|()| None)
    }

    /// Merge every segment into as few as the limit on their size allows
    /// (Issue #630) and publish them, as [`Self::optimize_until_published`]
    /// does, but leave what follows the publish to the returned
    /// [`MergeCleanup`] (Issue #1543).
    ///
    /// [`Self::rebuild_field`] merges a second index opened over a field's
    /// files and then swaps it in. Until the swap, the field's current
    /// index still lists the replaced segments and reads the field's
    /// deletion marks from storage, so the rebuild runs the cleanup only
    /// once the field uses the new index.
    ///
    /// The default runs [`Self::optimize_until_published`] and leaves
    /// nothing to clean up. The segmented indexes and the MultiVector index
    /// override it: their cleanup deletes the replaced segments' files and
    /// then forgets the deletion marks of the documents the merge dropped.
    /// When the published manifest failed to sync, it does neither and
    /// returns that error (Issue #1542).
    ///
    /// # Errors
    ///
    /// Returns an error if the merge failed before it published anything.
    fn publish_full_merge(&self) -> Result<MergeCleanup> {
        self.optimize_until_published().map(MergeCleanup::done)
    }

    /// Refresh the index metadata from storage.
    ///
    /// Should be called after external writes (e.g., by a Writer) to ensure
    /// the index state is up-to-date.
    fn refresh(&self) -> Result<()> {
        Ok(())
    }

    /// Whether a store may keep its cached writer across `commit()` calls
    /// (Issue #572 / #864) instead of dropping it, so the first upsert after
    /// a commit does not reload the whole index from storage.
    ///
    /// Retention is sound only when **both** hold for this index type:
    ///
    /// 1. The writer's post-commit in-memory state is equivalent to the file
    ///    it just wrote (idempotent `finalize()`, non-consuming `write()`,
    ///    incremental graph/buffer reuse), so subsequent commits from the
    ///    retained writer produce the same bytes a freshly loaded writer
    ///    would.
    /// 2. Every disk mutation that bypasses the writer — compaction via
    ///    [`Self::maybe_auto_compact`], [`Self::optimize`] — invalidates the
    ///    store's writer cache, otherwise a stale retained writer would
    ///    rewrite physically reclaimed (deleted) vectors back into the index
    ///    with no deletion bitmap marking them.
    ///
    /// Defaults to `false` (the store drops the writer on commit, today's
    /// behavior); `HnswIndex` opts in after auditing both conditions.
    fn retain_writer_after_commit(&self) -> bool {
        false
    }

    /// Create a searcher tailored for this index implementation.
    ///
    /// Returns a boxed [`VectorIndexSearcher`] capable of executing search/count operations.
    fn searcher(&self) -> Result<Box<dyn VectorIndexSearcher>>;

    /// Get the embedder associated with this index.
    ///
    /// Returns the embedder used to convert documents to vectors.
    fn embedder(&self) -> Arc<dyn Embedder>;

    /// How many sealed segments were written as another index kind than
    /// this index's (Issue #1579).
    ///
    /// A search scans them exactly, until a merge rewrites them as the
    /// index's kind. They come from a change of the kind in a schema that
    /// was not applied through `update_field`, or from a crash between its
    /// rebuild and saving the schema. An index that holds segments of its
    /// own kind only returns 0, as the default does.
    fn segments_of_other_kinds(&self) -> usize {
        0
    }

    /// Get the last processed WAL sequence number.
    fn last_wal_seq(&self) -> u64 {
        0
    }

    /// The highest WAL checkpoint any part of this index has persisted.
    ///
    /// [`Self::last_wal_seq`] is the replay checkpoint, so an index made of
    /// independently checkpointed parts reports the lowest of them. This
    /// reports the highest, which is what a WAL must assign its sequence
    /// numbers above after a reopen (Issue #1502): a record at or below
    /// some part's checkpoint would be skipped for that part once the
    /// lower parts no longer hold the replay checkpoint down. An index with
    /// a single checkpoint returns [`Self::last_wal_seq`].
    fn highest_wal_seq(&self) -> u64 {
        self.last_wal_seq()
    }

    /// Set the last processed WAL sequence number.
    fn set_last_wal_seq(&self, _seq: u64) -> Result<()> {
        Ok(())
    }

    /// Whether this index supports logical (soft) deletion.
    ///
    /// When `true`, callers should route deletions through
    /// [`Self::soft_delete_document`] (mark a deletion bitmap, filtered at
    /// search time, physically reclaimed by [`Self::optimize`]) instead of the
    /// writer-side deletion path that rebuilds the whole index. Defaults to
    /// `false`, so existing index types keep their current behaviour.
    fn supports_soft_delete(&self) -> bool {
        false
    }

    /// Logically delete a document by its internal ID (Issue #624).
    ///
    /// Marks `doc_id` in the index's deletion bitmap so that subsequent
    /// searches exclude it, without rebuilding the underlying graph. The
    /// vector is physically removed only by a later [`Self::optimize`]
    /// (compaction). Implementations must persist durably no later than the
    /// next [`Self::persist_deletions`] call.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - The internal document ID to mark as deleted.
    ///
    /// # Errors
    ///
    /// The default implementation returns an error because soft deletion is
    /// unsupported; callers should gate on [`Self::supports_soft_delete`].
    fn soft_delete_document(&self, _doc_id: u64) -> Result<()> {
        Err(crate::error::LaurusError::InvalidOperation(
            "soft deletion is not supported by this index".to_string(),
        ))
    }

    /// Persist any pending logical deletions to storage (Issue #624).
    ///
    /// Called by the store on commit so the deletion bitmap survives restarts.
    /// The segmented indexes then also publish the pending WAL checkpoint
    /// recorded by [`Self::set_last_wal_seq`], read before the bitmap is
    /// written, so this is the last vector step of the commit ladder. When
    /// the store's writer sealed a segment, its
    /// [`commit_publishing_checkpoint`](crate::vector::writer::VectorIndexWriter::commit_publishing_checkpoint)
    /// has published both already, in the save that registered the segment
    /// (Issue #1810); this then writes the bitmap only if it changed since,
    /// and saves nothing. Defaults to a no-op for indexes that do not buffer
    /// soft deletions.
    ///
    /// # Errors
    ///
    /// Returns an error if writing the deletion bitmap to storage fails.
    fn persist_deletions(&self) -> Result<()> {
        Ok(())
    }

    /// Write the logical deletions to storage without publishing a WAL
    /// checkpoint (Issue #1527).
    ///
    /// For a caller that opens another index over the same files, which reads
    /// the deletions from storage only: [`Self::rebuild_field`] calls it on a
    /// field's index before it reopens the field. Unlike
    /// [`Self::persist_deletions`], the checkpoint stays where the last commit
    /// published it, so recovery still replays every record since. Indexes
    /// that buffer soft deletions must override it; the default is a no-op.
    ///
    /// # Errors
    ///
    /// Returns an error if writing the deletion bitmap to storage fails.
    fn write_deletions(&self) -> Result<()> {
        Ok(())
    }

    /// Compact the index automatically if the deletion ratio warrants it (Issue
    /// #782).
    ///
    /// Called by the store after a commit. Implementations that buffer logical
    /// deletions (Issue #624) should physically reclaim them via
    /// [`Self::optimize`] when the deleted fraction crosses their configured
    /// threshold, so tombstones do not accumulate unboundedly. Returns whether
    /// a compaction actually ran. Defaults to a no-op (`Ok(false)`).
    ///
    /// # Errors
    ///
    /// Returns an error if the triggered compaction fails. The store logs it
    /// as a warning without failing the commit, whose changes are durable by
    /// then, and calls this again on its next commit (Issue #1500).
    fn maybe_auto_compact(&self) -> Result<bool> {
        Ok(false)
    }

    /// Whether this index supports adding/removing vector fields after
    /// construction (Issue [#948](https://github.com/mosuka/laurus/issues/948)).
    ///
    /// Defaults to `false`; only
    /// [`MultiFieldVectorIndex`](crate::vector::index::multi_field::MultiFieldVectorIndex)
    /// (one independent sub-index per field) can grow a genuinely new field
    /// without disturbing the others. A monolithic single-field index
    /// (Flat/HNSW/IVF `open_or_create`) has no field boundary to add to.
    fn supports_dynamic_fields(&self) -> bool {
        false
    }

    /// Add a new vector field to this index (Issue #948: dynamic schema
    /// evolution).
    ///
    /// The field starts empty, also under the name of a field that
    /// [`Self::remove_field`] removed without a purge (Issue #1535): the
    /// implementation discards the files that field left. They stopped
    /// receiving deletes when it was removed, and may have been written
    /// under another configuration.
    ///
    /// # Errors
    ///
    /// The default implementation always errors; callers must gate on
    /// [`Self::supports_dynamic_fields`] first. Implementations also error if
    /// a field named `name` is registered, if `name` cannot have storage of
    /// its own, or if discarding the old files or creating the field fails.
    fn add_field(&self, _name: &str, _config: VectorIndexTypeConfig) -> Result<()> {
        Err(LaurusError::InvalidOperation(
            "this index type does not support adding fields dynamically".to_string(),
        ))
    }

    /// Remove a vector field from this index's routing (Issue #948: dynamic
    /// schema evolution).
    ///
    /// With `purge: false`, this only unregisters the field, as
    /// [`crate::vector::store::VectorStore::delete_field`] does. Its files
    /// stay until [`Self::add_field`] adds a field with the same name, which
    /// discards them and starts empty (Issue #1535): the data is not
    /// recovered.
    ///
    /// With `purge: true` (Issue #1080: `Engine::update_field` rebuilding a
    /// field under a new type), the field's on-disk data is also
    /// physically deleted right away. A purge that fails part way leaves a
    /// field that opens empty under the configuration it had (Issue #1816):
    /// `Engine::update_field` saves its new schema only once the purge and
    /// the re-add have succeeded, so the schema still names the field, which
    /// it recorded in its `pending_reindex` before the purge when a live
    /// document held a vector of it (Issues #1875 and #1902).
    ///
    /// Defaults to `Ok(())` (a no-op): index types without field boundaries
    /// have nothing to unregister or purge.
    fn remove_field(&self, _name: &str, _purge: bool) -> Result<()> {
        Ok(())
    }

    /// Rebuild an existing vector field's on-disk data under a new
    /// configuration, in place (Issue #1080: `Engine::update_field`'s
    /// `Reindex`-classified vector changes -- e.g. HNSW `m`/
    /// `ef_construction`, any index kind's `quantizer`/`rerank_storage`,
    /// IVF `n_clusters`).
    ///
    /// The field keeps its identity and physical storage location; only
    /// the segments are rewritten under `new_config`. Implementations must
    /// leave the field's existing data completely untouched if the rebuild
    /// fails before it publishes the rewritten segments (e.g. by writing
    /// new segments before atomically publishing them, the way
    /// [`Self::optimize`] already does). Once they are published, the field
    /// uses them and the call returns `Ok`; a failing cleanup step after
    /// that is logged, not returned, because a caller such as
    /// `Engine::update_field` updates the schema only on `Ok` (Issue
    /// #1538).
    ///
    /// A search may run while the rebuild does. Until the field uses the
    /// rewritten segments, the rebuild leaves every file the field's current
    /// index reads as it was, so a search in the meantime reads the field as
    /// it was before the rebuild (Issue #1543).
    ///
    /// The documents deleted since the last [`Self::persist_deletions`] stay
    /// deleted (Issue #1527): the rebuild drops them, as it drops the ones
    /// deleted before. The caller must not soft delete a document while the
    /// rebuild runs, or the delete can land on the field's index being
    /// replaced and be lost. `Engine::update_field` blocks deletes for the
    /// whole call.
    ///
    /// Only valid for parameters that do not change the meaning of
    /// already-written vectors (dimension, distance metric and embedder must
    /// be unchanged), under an index kind that reads them: HNSW, Flat and IVF
    /// read each other's, so a field can be rebuilt as another of the three
    /// (Issue #1579), and MultiVector reads only its own. Callers gate this
    /// via `laurus::engine::schema::classify_change`. Rebuilding under a
    /// different `dimension`/`distance`/`embedder`, or to or from
    /// MultiVector, is a
    /// [`crate::engine::schema::FieldChangeKind::Destructive`] change
    /// instead, handled by the caller as remove-then-add.
    ///
    /// # Errors
    ///
    /// The default implementation always errors; callers must gate on
    /// [`Self::supports_dynamic_fields`] first. Implementations also error
    /// if no field named `name` is registered, or if the rebuild fails
    /// before it publishes the rewritten segments, which leaves the field
    /// as it was.
    fn rebuild_field(&self, _name: &str, _new_config: VectorIndexTypeConfig) -> Result<()> {
        Err(LaurusError::InvalidOperation(
            "this index type does not support rebuilding fields dynamically".to_string(),
        ))
    }

    /// Swap the config of the field `name` for `new_config`, in place,
    /// without touching its data (Issue #1494).
    ///
    /// Only valid for a [`crate::engine::schema::FieldChangeKind::MetadataOnly`]
    /// change, whose parameters (HNSW `default_ef_search`, IVF `n_probe`)
    /// are read when a searcher is built: searchers built afterwards use the
    /// new config, so a caller that caches one drops it.
    ///
    /// # Errors
    ///
    /// The default implementation always errors; callers must gate on
    /// [`Self::supports_dynamic_fields`] first. Implementations also error
    /// if no field named `name` is registered, or as
    /// [`Self::update_config`] does.
    fn update_field_config(&self, _name: &str, _new_config: VectorIndexTypeConfig) -> Result<()> {
        Err(LaurusError::InvalidOperation(
            "this index type does not support updating a field's config".to_string(),
        ))
    }

    /// Swap this index's config for `new_config`, in place, without touching
    /// its data (Issue #1494); see [`Self::update_field_config`].
    ///
    /// # Errors
    ///
    /// Implementations error if `new_config` is for another kind of index,
    /// or has another dimension or distance. The default implementation
    /// always errors: it is kept by the monolithic Flat, HNSW and IVF
    /// indexes, which the engine never opens (it opens every vector field in
    /// the segmented layout), so they keep their config until reopened.
    fn update_config(&self, _new_config: VectorIndexTypeConfig) -> Result<()> {
        Err(LaurusError::InvalidOperation(
            "this index type does not support updating its config in place; reopen it".to_string(),
        ))
    }

    /// The configured vector dimension of every field, keyed by field name
    /// (Issue #948: multi-field stats/routing need per-field dimensions
    /// without paying for a full `reader()`/`stats()` round trip).
    ///
    /// Defaults to empty: index types without field boundaries report their
    /// single dimension through [`Self::stats`] instead.
    fn field_dimensions(&self) -> std::collections::BTreeMap<String, usize> {
        std::collections::BTreeMap::new()
    }

    /// A point-in-time view of the token vectors of the multi-vector field
    /// `field` (Issue #1177), read by late-interaction rescoring.
    ///
    /// Defaults to `Ok(None)`: only a multi-vector index (and a multi-field
    /// index routing to one) holds token vectors.
    ///
    /// # Errors
    ///
    /// Returns an error when the field's segments fail to load.
    fn multi_vector_snapshot(
        &self,
        _field: &str,
    ) -> Result<Option<multivector::MultiVectorSnapshot>> {
        Ok(None)
    }

    /// Names of the fields that hold token vectors for late-interaction
    /// rescoring rather than searchable vectors (Issue #1177).
    ///
    /// They are excluded from field-less vector search and from prefix
    /// field selectors. Defaults to empty.
    fn late_interaction_fields(&self) -> std::collections::BTreeSet<String> {
        std::collections::BTreeSet::new()
    }

    /// How the multi-vector field `field` pools its documents' token
    /// vectors (Issue #1429), so that a caller can pool a document before
    /// taking the writer and hand it over as
    /// [`FieldVectors::pooled`](crate::vector::writer::FieldVectors::pooled).
    ///
    /// Defaults to `None`: only a multi-vector index with a pool factor
    /// above 1 (and a multi-field index routing to one) pools.
    fn token_pooling(&self, _field: &str) -> Option<TokenPooling> {
        None
    }

    /// Whether a live document of the index's segments holds a vector of
    /// the field `field` (Issue #1902): what a change that recreates the
    /// field empty would discard.
    ///
    /// The vectors a writer buffers since the last commit are not read;
    /// [`VectorIndexWriter::holds_live_buffered_vector`] answers for them.
    ///
    /// Defaults to whether [`Self::reader`] lists a document id for the
    /// field, which leaves out the documents the index marks deleted. A
    /// multi-field index asks the field's own index.
    ///
    /// # Errors
    ///
    /// Returns an error when the segments fail to load.
    fn holds_live_vector(&self, field: &str) -> Result<bool> {
        Ok(!self.reader()?.doc_ids_for_field(field).is_empty())
    }
}

/// Statistics about a vector index.
#[derive(Debug, Clone)]
pub struct VectorIndexStats {
    /// Number of vectors in the index.
    pub vector_count: u64,

    /// Dimension of vectors.
    pub dimension: usize,

    /// Total size of the index in bytes.
    pub total_size: u64,

    /// Number of deleted vectors.
    pub deleted_count: u64,

    /// Last modified time (seconds since epoch).
    pub last_modified: u64,
}

/// The rest of a full merge that [`VectorIndex::publish_full_merge`]
/// stopped once it had published (Issue #1543): deleting the files of the
/// segments it replaced and forgetting the deletion marks of the documents
/// it dropped.
///
/// Until [`Self::run`] is called, the merge has changed no file that a
/// reader of the index's previous segments reads. Dropping it without
/// running it leaves the replaced segments' files for the next open's
/// orphan sweep, and the marks until the next full merge forgets them; they
/// hide nothing more meanwhile.
pub struct MergeCleanup(Box<dyn FnOnce() -> Option<LaurusError>>);

impl MergeCleanup {
    /// A cleanup with nothing left to do, which returns `error`: the error
    /// of a step after the merge published, if one failed.
    pub fn done(error: Option<LaurusError>) -> Self {
        Self(Box::new(move || error))
    }

    /// A cleanup that runs `cleanup`.
    pub(crate) fn new(cleanup: impl FnOnce() -> Option<LaurusError> + 'static) -> Self {
        Self(Box::new(cleanup))
    }

    /// Delete the replaced segments' files and forget the dropped
    /// documents' deletion marks.
    ///
    /// # Returns
    ///
    /// `None` when every step after the publish succeeded, or the error of
    /// the one that failed, as [`VectorIndex::optimize_until_published`]
    /// returns it. The index uses the merged segment either way.
    pub fn run(self) -> Option<LaurusError> {
        (self.0)()
    }
}

impl std::fmt::Debug for MergeCleanup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MergeCleanup").finish_non_exhaustive()
    }
}

// Add imports for readers
use crate::vector::index::flat::reader::FlatVectorIndexReader;
use crate::vector::index::hnsw::reader::HnswIndexReader;
use crate::vector::index::ivf::reader::IvfIndexReader;

/// Internal implementation for managing vector index lifecycle.
///
/// This structure wraps a vector index writer and manages its state.
/// For most use cases, prefer using `VectorStore` which provides a higher-level interface.
///
/// # Note
///
/// This is an internal implementation detail. The public API for vector indexes
/// is defined by the `VectorIndex` trait and `VectorIndexFactory`.
pub struct ManagedVectorIndex {
    config: VectorIndexTypeConfig,
    builder: Arc<RwLock<Box<dyn VectorIndexWriter>>>,
    is_finalized: Arc<RwLock<bool>>,
    storage: Option<Arc<dyn Storage>>,
    index_path: Arc<RwLock<Option<String>>>,
}

impl ManagedVectorIndex {
    /// Create a new vector index with the given configuration and storage.
    ///
    /// # Arguments
    ///
    /// * `config` - Vector index type configuration (Flat, HNSW, or IVF)
    /// * `storage` - Storage backend (MemoryStorage, FileStorage, etc.)
    /// * `path` - Base path/name for the index files
    pub fn new(
        mut config: VectorIndexTypeConfig,
        storage: Arc<dyn Storage>,
        path: impl Into<String>,
    ) -> Result<Self> {
        let path = path.into();
        // Resolve a configured shared PQ codebook (Issue #631) before
        // constructing the writer, as the entry points of
        // `VectorIndexFactory` do; this constructor is the other
        // (bench/direct-use) path into an HNSW writer.
        config.resolve_pq_codebook(storage.as_ref())?;
        // Create builder based on config type
        let builder: Box<dyn VectorIndexWriter> = match &config {
            VectorIndexTypeConfig::Flat(flat_config) => {
                let writer_config = Self::default_writer_config();
                Box::new(flat::writer::FlatIndexWriter::with_storage(
                    flat_config.clone(),
                    writer_config,
                    path.clone(),
                    storage.clone(),
                )?)
            }
            VectorIndexTypeConfig::HNSW(hnsw_config) => {
                let writer_config = Self::default_writer_config();
                Box::new(hnsw::writer::HnswIndexWriter::with_storage(
                    hnsw_config.clone(),
                    writer_config,
                    path.clone(),
                    storage.clone(),
                )?)
            }
            VectorIndexTypeConfig::IVF(ivf_config) => {
                let writer_config = Self::default_writer_config();
                Box::new(ivf::writer::IvfIndexWriter::with_storage(
                    ivf_config.clone(),
                    writer_config,
                    path.clone(),
                    storage.clone(),
                )?)
            }
            VectorIndexTypeConfig::MultiVector(_) => {
                return Err(Self::multi_vector_unsupported());
            }
        };

        Ok(Self {
            config,
            builder: Arc::new(RwLock::new(builder)),
            is_finalized: Arc::new(RwLock::new(false)),
            storage: Some(storage),
            index_path: Arc::new(RwLock::new(Some(path))),
        })
    }

    /// Helper to create a default writer config.
    fn default_writer_config() -> crate::vector::writer::VectorIndexWriterConfig {
        crate::vector::writer::VectorIndexWriterConfig::default()
    }

    /// A multi-vector index exists only in the segmented layout opened
    /// through [`factory::VectorIndexFactory`].
    fn multi_vector_unsupported() -> LaurusError {
        LaurusError::invalid_config(
            "ManagedVectorIndex does not support MultiVector; open it through VectorIndexFactory",
        )
    }

    /// Add vectors to the index.
    pub fn add_vectors(&mut self, vectors: Vec<(u64, String, Vector)>) -> Result<()> {
        let finalized = *self.is_finalized.read();
        if finalized {
            return Err(LaurusError::InvalidOperation(
                "Cannot add vectors to finalized index".to_string(),
            ));
        }

        let mut builder = self.builder.write();
        builder.add_vectors(vectors)?;
        Ok(())
    }

    /// Finalize the index construction.
    pub fn finalize(&mut self) -> Result<()> {
        let mut builder = self.builder.write();
        builder.finalize()?;
        *self.is_finalized.write() = true;
        Ok(())
    }

    /// Delete a document by its ID.
    pub fn delete_document(&self, doc_id: u64) -> Result<()> {
        let mut builder = self.builder.write();
        builder.delete_document(doc_id)
    }

    /// Get the configuration.
    pub fn config(&self) -> &VectorIndexTypeConfig {
        &self.config
    }

    /// Get build progress (0.0 to 1.0).
    pub fn progress(&self) -> f32 {
        let builder = self.builder.read();
        builder.progress()
    }

    /// Get estimated memory usage.
    pub fn estimated_memory_usage(&self) -> usize {
        let builder = self.builder.read();
        builder.estimated_memory_usage()
    }

    /// Check if the index is finalized.
    pub fn is_finalized(&self) -> bool {
        *self.is_finalized.read()
    }

    /// Get vectors from this index.
    /// Returns a copy of all vectors stored in the index.
    pub fn vectors(&self) -> Result<Vec<(u64, String, Vector)>> {
        let finalized = *self.is_finalized.read();
        if !finalized {
            return Err(LaurusError::InvalidOperation(
                "Index must be finalized before accessing vectors".to_string(),
            ));
        }

        let builder = self.builder.read();
        Ok(builder.vectors().to_vec())
    }

    /// Write the index to storage.
    /// The index must be finalized before calling this method.
    pub fn write(&self) -> Result<()> {
        let finalized = *self.is_finalized.read();
        if !finalized {
            return Err(LaurusError::InvalidOperation(
                "Index must be finalized before writing".to_string(),
            ));
        }

        let builder = self.builder.read();
        if !builder.has_storage() {
            return Err(LaurusError::InvalidOperation(
                "Index was not created with storage support".to_string(),
            ));
        }

        builder.write()?;
        Ok(())
    }

    /// Check if this index has storage configured.
    pub fn has_storage(&self) -> bool {
        self.storage.is_some()
    }

    /// Create a reader for this index.
    ///
    /// Reads the segment that [`Self::write`] wrote. While none has been
    /// written (after [`Self::finalize`] and before [`Self::write`]), and for
    /// a MultiVector index, it answers from the writer's vectors.
    ///
    /// # Errors
    ///
    /// Returns an error if the index is not finalized, if the storage cannot
    /// tell whether the written segment is there, or if the written segment
    /// fails to load: a segment that cannot be read is not answered from the
    /// writer's vectors instead (Issue #1921).
    pub fn reader(&self) -> Result<Arc<dyn crate::vector::reader::VectorIndexReader>> {
        let finalized = *self.is_finalized.read();
        if !finalized {
            return Err(LaurusError::InvalidOperation(
                "Index must be finalized before creating a reader".to_string(),
            ));
        }

        if let Some(storage) = &self.storage
            && let Some(path) = &*self.index_path.read()
        {
            let written = match &self.config {
                VectorIndexTypeConfig::Flat(c) => {
                    Self::load_written(storage, path, flat::segment::LAYOUT.primary, || {
                        FlatVectorIndexReader::load(storage.clone(), path, c.distance_metric)
                    })?
                }
                VectorIndexTypeConfig::HNSW(c) => {
                    Self::load_written(storage, path, hnsw::segment::LAYOUT.primary, || {
                        HnswIndexReader::load(storage.clone(), path, c.distance_metric)
                    })?
                }
                VectorIndexTypeConfig::IVF(c) => {
                    Self::load_written(storage, path, ivf::segment::LAYOUT.primary, || {
                        IvfIndexReader::load(storage.clone(), path, c.distance_metric)
                    })?
                }
                VectorIndexTypeConfig::MultiVector(_) => None,
            };
            if let Some(reader) = written {
                return Ok(reader);
            }
        }

        // Create reader from in-memory vectors held by the writer.
        let vectors = self.vectors()?;
        let reader = crate::vector::reader::SimpleVectorReader::new(
            vectors,
            self.config.dimension(),
            self.config.distance_metric(),
        )?;
        Ok(Arc::new(reader))
    }

    /// The reader `load` loads from the segment written at
    /// `{path}{primary}`, or `None` when no such file is there.
    ///
    /// # Errors
    ///
    /// Returns an error if the storage cannot tell whether the file is
    /// there, or the error of `load`.
    fn load_written<R: crate::vector::reader::VectorIndexReader + 'static>(
        storage: &Arc<dyn Storage>,
        path: &str,
        primary: &str,
        load: impl FnOnce() -> Result<R>,
    ) -> Result<Option<Arc<dyn crate::vector::reader::VectorIndexReader>>> {
        if !storage.try_file_exists(&format!("{path}{primary}"))? {
            return Ok(None);
        }
        Ok(Some(Arc::new(load()?)))
    }
}
