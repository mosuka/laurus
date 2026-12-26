//! High-level lexical search engine that combines indexing and searching.
//!
//! This module provides the core `LexicalStore` implementation.

pub mod config;

use std::sync::Arc;

use crate::analysis::analyzer::analyzer::Analyzer;
use crate::data::DataValue;
use crate::error::Result;
use crate::lexical::core::document::Document;
use crate::lexical::index::LexicalIndex;
use crate::lexical::index::factory::LexicalIndexFactory;
use crate::lexical::index::inverted::InvertedIndexStats;
use crate::lexical::index::inverted::inverted_document::InvertedDocument;
use crate::lexical::index::inverted::liveness::LexicalLiveness;
use crate::lexical::index::inverted::reader::InvertedIndexReader;
use crate::lexical::query::LexicalSearchResults;
use crate::lexical::query::Query;
#[cfg(test)]
use crate::lexical::reader::LexicalIndexReader;
use crate::lexical::search::searcher::{LexicalSearchRequest, LexicalSearcher};
use crate::lexical::store::config::LexicalIndexConfig;
use crate::lexical::writer::{FieldAnalyzer, LexicalIndexWriter};
use crate::storage::Storage;
use parking_lot::Mutex;
use parking_lot::RwLock;

/// A high-level lexical search engine that provides both indexing and searching capabilities.
///
/// The `LexicalStore` wraps a `LexicalIndex` trait object and provides a simplified,
/// unified interface for all lexical search operations. It manages the complexity of
/// coordinating between readers and writers while maintaining efficiency through caching.
///
/// # Features
///
/// - **Writer caching**: The writer is created on-demand and cached until commit
/// - **Searcher invalidation**: Searchers are automatically invalidated after commits/optimizations
/// - **Index abstraction**: Works with any `LexicalIndex` implementation (Inverted, etc.)
/// - **Simplified workflow**: Handles the lifecycle of readers and writers automatically
///
/// # Caching Strategy
///
/// - **Writer**: Created on first write operation, cached until `commit()` is called
/// - **Searcher**: Cached on first search after invalidation; invalidated after `commit()` or `optimize()`.
///   A search takes the cached searcher (an `Arc`) under a short lock and runs without
///   it, so searches proceed in parallel and a commit does not wait for the searches
///   still running on the searcher it replaces.
/// - This design ensures that you always read committed data while minimizing object creation
///
/// # Usage Example
///
/// ```rust,no_run
/// use laurus::lexical::core::document::Document;
/// use laurus::lexical::store::LexicalStore;
/// use laurus::lexical::store::config::LexicalIndexConfig;
/// use laurus::lexical::search::searcher::LexicalSearchRequest;
/// use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
/// use std::sync::Arc;
///
/// // Create storage and engine
/// let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
/// let config = LexicalIndexConfig::default();
/// let engine = LexicalStore::new(storage, config).unwrap();
///
/// // Add documents
/// let doc = Document::builder()
///     .add_text("title", "Rust Programming")
///     .build();
/// engine.upsert_document(1, doc).unwrap();
/// engine.commit().unwrap();
///
/// // Search using DSL string
/// let results = engine.search(LexicalSearchRequest::from_dsl("title:rust")).unwrap();
/// ```
pub struct LexicalStore {
    /// The underlying lexical index.
    index: Box<dyn LexicalIndex>,
    /// Cached writer instance, created on-demand for write operations and cleared on commit.
    writer_cache: Mutex<Option<Box<dyn LexicalIndexWriter>>>,
    /// Cached searcher instance, invalidated after `commit()` or `optimize()` to ensure fresh data.
    /// Shared with the searches running on it (see [`Self::searcher`]).
    searcher_cache: RwLock<Option<Arc<dyn LexicalSearcher>>>,
}

/// A document [`LexicalStore::prepare_upsert`] analyzed, to be buffered by
/// [`LexicalStore::apply_prepared_upsert`] (Issue #1492).
pub(crate) struct PreparedLexicalDocument(InvertedDocument);

impl std::fmt::Debug for LexicalStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LexicalStore")
            .field("index", &self.index)
            .finish()
    }
}

impl LexicalStore {
    /// Create a new lexical search engine with the given storage and configuration.
    ///
    /// This constructor creates a `LexicalIndex` internally using the provided storage
    /// and configuration, then wraps it with lazy-initialized caches for the reader,
    /// writer, and searcher.
    ///
    /// # Arguments
    ///
    /// * `storage` - The storage backend for persisting index data
    /// * `config` - Configuration for the lexical index (schema, analyzer, etc.)
    ///
    /// # Returns
    ///
    /// Returns a new `LexicalStore` instance.
    ///
    /// # Example with Memory Storage
    ///
    /// ```rust,no_run
    /// use laurus::lexical::store::LexicalStore;
    /// use laurus::lexical::store::config::LexicalIndexConfig;
    /// use laurus::storage::{Storage, StorageConfig, StorageFactory};
    /// use laurus::storage::memory::MemoryStorageConfig;
    /// use std::sync::Arc;
    ///
    /// let storage_config = StorageConfig::Memory(MemoryStorageConfig::default());
    /// let storage = StorageFactory::create(storage_config).unwrap();
    /// let engine = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
    /// ```
    ///
    /// # Example with File Storage
    ///
    /// ```rust,no_run
    /// use laurus::lexical::store::LexicalStore;
    /// use laurus::lexical::store::config::LexicalIndexConfig;
    /// use laurus::storage::{Storage, StorageConfig, StorageFactory};
    /// use laurus::storage::file::FileStorageConfig;
    /// use std::sync::Arc;
    ///
    /// let storage_config = StorageConfig::File(FileStorageConfig::new("/tmp/index"));
    /// let storage = StorageFactory::create(storage_config).unwrap();
    /// let engine = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
    /// ```
    pub fn new(storage: Arc<dyn Storage>, config: LexicalIndexConfig) -> Result<Self> {
        let index = LexicalIndexFactory::open_or_create(storage, config)?;
        Ok(Self {
            index,
            writer_cache: Mutex::new(None),
            searcher_cache: RwLock::new(None),
        })
    }

    /// Upsert a document with a specific internal ID.
    ///
    /// The caller is responsible for doc_id generation (via [`DocumentLog`](crate::store::log::DocumentLog)).
    /// Changes are not persisted until you call `commit()`.
    ///
    /// A field the store's schema declares takes its value converted to the
    /// field's type, by the rules [`Engine`](crate::Engine) converts with,
    /// so that the text of a number in an Integer field is indexed and
    /// stored as the number (Issue #1874). A store with a schema skips a
    /// field the schema does not declare. A store without a schema indexes
    /// every field by its value's own type, as any store does a reserved
    /// field (one whose name starts with `_`). Give such a field values of
    /// one type: a range reads the text of a number only in a segment that
    /// has no number for the field, so a field holding both finds its texts
    /// in some segments and not in others.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`](crate::LaurusError::InvalidArgument)
    /// naming the field when a value cannot be converted to its field's
    /// type, as the text "abc" in an Integer field; the document is not
    /// indexed. Returns an error if the writer cannot be created, or if
    /// analyzing or buffering the document fails.
    pub fn upsert_document(&self, internal_id: u64, doc: Document) -> Result<()> {
        let mut guard = self.writer_cache.lock();
        self.cached_writer(&mut guard)?
            .upsert_document(internal_id, doc)
    }

    /// The first half of [`Self::upsert_document`], for a document whose
    /// internal ID is not assigned yet (Issue #1492).
    ///
    /// Analyzes `fields`, the document's `(field name, value)` pairs, then
    /// flushes the writer's buffer if it is already full, so that neither the
    /// analyzer nor the flush can fail once the engine has written the
    /// document's WAL record. Analysis runs first: a document the analyzer
    /// rejects causes no flush. It runs without the writer's lock (Issue
    /// #2053). Buffers nothing; pass the result to
    /// [`Self::apply_prepared_upsert`].
    ///
    /// # Errors
    ///
    /// Returns an error if creating the writer, analyzing the document, or
    /// flushing the buffer fails. A failed flush keeps the documents
    /// buffered.
    pub(crate) fn prepare_upsert<'a>(
        &self,
        fields: &mut dyn Iterator<Item = (&'a str, &'a DataValue)>,
    ) -> Result<PreparedLexicalDocument> {
        let analyzed = self.field_analyzer()?.analyze_fields(fields)?;
        self.prepare_analyzed(analyzed)
    }

    /// [`Self::prepare_upsert`] for a document analyzed already, by the
    /// [`Self::field_analyzer`] of the fields the store has now (Issue #2053).
    ///
    /// # Errors
    ///
    /// Returns an error if creating the writer or flushing the buffer fails.
    /// A failed flush keeps the documents buffered.
    pub(crate) fn prepare_analyzed(
        &self,
        analyzed: InvertedDocument,
    ) -> Result<PreparedLexicalDocument> {
        let mut guard = self.writer_cache.lock();
        self.cached_writer(&mut guard)?.flush_if_full()?;
        Ok(PreparedLexicalDocument(analyzed))
    }

    /// What analyzes a document the way the writer would, without its lock
    /// (Issue #2053). It holds for as long as the store's fields do.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer cannot be created.
    pub(crate) fn field_analyzer(&self) -> Result<Arc<dyn FieldAnalyzer>> {
        let mut guard = self.writer_cache.lock();
        Ok(self.cached_writer(&mut guard)?.field_analyzer())
    }

    /// The second half of [`Self::upsert_document`]: buffer a document
    /// [`Self::prepare_upsert`] analyzed under `internal_id`, replacing any
    /// version of that ID, without flushing (Issue #1492).
    ///
    /// A commit between the two halves may have dropped the writer; it is
    /// created again here, which fails only when the index is closed.
    ///
    /// # Errors
    ///
    /// Returns an error if creating the writer or buffering the document
    /// fails.
    pub(crate) fn apply_prepared_upsert(
        &self,
        internal_id: u64,
        doc: PreparedLexicalDocument,
    ) -> Result<()> {
        let mut guard = self.writer_cache.lock();
        self.cached_writer(&mut guard)?
            .buffer_analyzed_document(internal_id, doc.0)
    }

    /// Discard the cached writer without committing it (Issue #1492).
    ///
    /// Everything buffered since the last commit is dropped, and the
    /// writer's drop-time commit does not run. The engine calls this when it
    /// is dropped after it stopped accepting writes, or when it could not
    /// make its WAL durable before the drop (Issue #1537), so that only the
    /// replay of its WAL decides what the index holds.
    pub(crate) fn abandon_writer(&self) {
        if let Some(mut writer) = self.writer_cache.lock().take() {
            writer.abandon();
        }
    }

    /// Delete a document by internal ID.
    ///
    /// Note: You must call `commit()` to persist the changes.
    pub(crate) fn delete_document_by_internal_id(&self, internal_id: u64) -> Result<()> {
        // Delete from doc store
        // UnifiedDocumentStore doesn't have delete? It might have a bitmap or tombstone.
        // Actually deletion is usually handled by a separate DeletionPolicy / Bitmap.
        // But if DocumentStore is source of truth, maybe it has delete?
        // Let's leave DocumentStore alone for deletion for now (soft delete/vacuum handled elsewhere).
        // Or check if it has delete.
        // Assuming no delete in doc store for now (compaction handles it).

        let mut guard = self.writer_cache.lock();
        self.cached_writer(&mut guard)?.delete_document(internal_id)
    }

    /// The writer cached in `slot` (the content of [`Self::writer_cache`]),
    /// created first if there is none.
    ///
    /// # Errors
    ///
    /// Returns an error if creating the writer fails.
    fn cached_writer<'a>(
        &self,
        slot: &'a mut Option<Box<dyn LexicalIndexWriter>>,
    ) -> Result<&'a mut dyn LexicalIndexWriter> {
        if slot.is_none() {
            *slot = Some(self.index.writer()?);
        }
        Ok(slot.as_deref_mut().expect("the writer was created above"))
    }

    /// Find all internal document IDs for a given term (field:value).
    ///
    /// This searches both the uncommitted in-memory buffer (via Writer) and
    /// the committed index (via Searcher). The committed part is looked up in
    /// the segments' term dictionaries directly (Issue #1420) — every put
    /// resolves its `_id` here, and a search per put cost about 1,450
    /// instructions per segment even for an id no segment holds — and falls
    /// back to a search only when some segment has no dictionary.
    pub(crate) fn find_doc_ids_by_term(&self, field: &str, term: &str) -> Result<Vec<u64>> {
        let mut ids = Vec::new();
        let guard = self.writer_cache.lock();

        // 1. Check writer (NRT - Uncommitted)
        if let Some(writer) = guard.as_ref()
            && let Some(writer_ids) = writer.find_doc_ids_by_term(field, term)?
        {
            ids.extend(writer_ids);
        }

        // 2. Check reader (Committed)
        //
        // Safe to use the searcher while holding the writer lock: the lock
        // order is writer_cache -> searcher_cache everywhere, and
        // with_searcher() takes only searcher_cache. Every path that retires
        // the writer (commit, optimize, the field operations, close) also
        // drops the cached searcher before releasing the writer lock (Issue
        // #1207), so this lookup never pairs a pre-commit snapshot with a
        // missing writer. Going through the cache also builds the searcher
        // when there is none, as a search would.
        let committed = self.with_searcher(|searcher| {
            use crate::lexical::query::Query;
            use crate::lexical::query::term::TermQuery;

            if let Some(doc_ids) = searcher.live_doc_ids_for_term(field, term)? {
                return Ok(doc_ids);
            }
            let query = Box::new(TermQuery::new(field, term)) as Box<dyn Query>;
            let request = LexicalSearchRequest::new(query)
                .limit(usize::MAX) // Retrieve all matches
                .load_documents(false);
            Ok(searcher
                .search(request)?
                .hits
                .into_iter()
                .map(|hit| hit.doc_id)
                .collect())
        })?;
        for doc_id in committed {
            // Skip copies the writer has superseded since the commit.
            let is_deleted = guard
                .as_ref()
                .is_some_and(|writer| writer.is_updated_deleted(doc_id));
            if !is_deleted && !ids.contains(&doc_id) {
                ids.push(doc_id);
            }
        }

        Ok(ids)
    }

    /// Commit any pending changes to the index.
    ///
    /// This method flushes all pending write operations to storage and makes them
    /// visible to subsequent searches. The cached writer is consumed and the reader
    /// cache is invalidated to ensure fresh data on the next search.
    ///
    /// # Returns
    ///
    /// Returns `Ok(())` on success, or an error if the commit fails.
    ///
    /// # Important
    ///
    /// - All write operations (add, update, delete) are not persisted until commit
    /// - After commit, the reader cache is invalidated automatically
    /// - The writer cache is cleared and will be recreated on the next write operation
    /// - An auto-merge runs after the commit (Issue #755): once the segment
    ///   count exceeds `max_segments`, runs of up to `merge_factor` segments
    ///   of similar size (at most 8 times apart, Issue #1397) are merged, so
    ///   the count stays bounded without a manual `optimize()` and a large
    ///   segment is not rewritten to absorb each small one. The count can
    ///   stay above `max_segments` while small segments wait for partners of
    ///   similar size. It is a no-op below the threshold; raise
    ///   `max_segments` to disable it. `max_merged_segment_bytes` (Issue
    ///   #1394) caps the combined on-disk size of the segments one merge
    ///   takes; a segment at or over the cap is never merged again. A failed
    ///   auto-merge does not fail the commit (Issue #1500): it runs after the
    ///   commit's changes and WAL checkpoint are durable, so it is logged as
    ///   a warning and retried by the next commit.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// use laurus::lexical::core::document::Document;
    /// # use laurus::lexical::store::LexicalStore;
    /// # use laurus::lexical::store::config::LexicalIndexConfig;
    /// # use laurus::storage::{StorageConfig, StorageFactory};
    /// use laurus::storage::memory::MemoryStorageConfig;
    /// # use std::sync::Arc;
    /// # let storage_config = StorageConfig::Memory(MemoryStorageConfig::default());
    /// # let storage = StorageFactory::create(storage_config).unwrap();
    /// # let engine = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
    ///
    /// // Add multiple documents
    /// for i in 0..10 {
    ///     let doc = Document::builder()
    ///         .add_text("id", &i.to_string())
    ///         .add_text("title", &format!("Document {}", i))
    ///         .build();
    ///     engine.upsert_document(i + 1, doc).unwrap();
    /// }
    ///
    /// // Commit all changes at once
    /// engine.commit().unwrap();
    /// ```
    pub fn commit(&self) -> Result<()> {
        self.commit_with_checkpoint(None, || Ok(()))
    }

    /// [`Self::commit`], persisting `wal_seq` as the WAL checkpoint (Issue
    /// #1499).
    ///
    /// The engine's commit ladder passes its watermark: every WAL record at
    /// or below it was applied to the cached writer (or committed) before
    /// this call. The checkpoint is recorded under the same lock acquisition
    /// as the commit, so no other writer can be committed in between. Without
    /// a cached writer nothing is buffered, and the checkpoint stays where
    /// the last commit put it: a checkpoint behind the WAL only means more
    /// replay, while persisting it here would rewrite `metadata.json` on
    /// every idle commit.
    ///
    /// # Arguments
    ///
    /// * `wal_seq` - The WAL sequence number at or below which every record
    ///   is in this store.
    /// * `flush_wal` - Makes every WAL record appended so far durable. Called
    ///   under the writer lock, so that what this commit persists is durable
    ///   in the WAL first, also of the writes that were applied since the
    ///   caller flushed the WAL (Issue #2063).
    ///
    /// # Errors
    ///
    /// The same as [`Self::commit`]'s.
    pub(crate) fn commit_through(
        &self,
        wal_seq: u64,
        flush_wal: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        self.commit_with_checkpoint(Some(wal_seq), flush_wal)
    }

    /// Which doc ids the committed index holds live, for the document
    /// store's merges to drop the others (Issue #1798); `None` for an index
    /// that is not an inverted index, whose documents are then all kept.
    ///
    /// Taken under the writer lock, which a commit holds from publishing its
    /// segments until it has dropped the cached searcher: a snapshot taken
    /// outside it could see a commit's deletions while the cached searcher
    /// still returns the documents they delete. So every searcher built
    /// after the snapshot sees at least its deletions.
    ///
    /// # Errors
    ///
    /// Returns an error if the index is closed or a segment cannot be read.
    pub(crate) fn liveness(&self) -> Result<Option<LexicalLiveness>> {
        let _writer = self.writer_cache.lock();
        let reader = self.index.reader()?;
        Ok(reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .map(InvertedIndexReader::liveness))
    }

    /// Record `wal_seq` as the WAL checkpoint the cached writer's next commit
    /// persists, if a writer is cached; persists nothing (Issue #1499).
    ///
    /// For a commit the engine does not run through its ladder (a schema
    /// change, the writer's own commit when it is dropped) while no mutation
    /// is in flight, so that it keeps the checkpoint up to date.
    ///
    /// # Arguments
    ///
    /// * `wal_seq` - The WAL sequence number at or below which every record
    ///   is in this store.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer rejects the checkpoint.
    pub(crate) fn set_pending_wal_seq(&self, wal_seq: u64) -> Result<()> {
        match self.writer_cache.lock().as_mut() {
            Some(writer) => writer.set_last_wal_seq(wal_seq),
            None => Ok(()),
        }
    }

    /// Whether a searcher is cached, for the engine's tests that a commit
    /// with nothing to commit keeps it (Issue #1509).
    #[cfg(test)]
    pub(crate) fn has_cached_searcher(&self) -> bool {
        self.searcher_cache.read().is_some()
    }

    /// The body of [`Self::commit`] and [`Self::commit_through`].
    fn commit_with_checkpoint(
        &self,
        wal_seq: Option<u64>,
        flush_wal: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        // Hold the writer-cache lock across the whole ladder (Issue #864): a
        // writer constructed concurrently while `maybe_merge` replaces
        // segments would seed its segment-range cache from a racing,
        // mid-merge `.meta` scan and never be invalidated. With the lock
        // held, new writers can only be constructed strictly before or
        // strictly after the merge, where the scan sees a consistent set.
        let mut writer_guard = self.writer_cache.lock();
        // Commit through a borrow and drop the writer only on SUCCESS (Issue
        // #875): taking it out first would destroy its buffered state — the
        // deferred deletion bitmaps and `has_deletions` meta flips — on a
        // failed commit (the writer's silent Drop-close retry usually fails
        // the same way), after which a later successful commit would truncate
        // the WAL past the delete records and make the loss permanent without
        // any crash. Keeping the writer cached preserves everything for the
        // retry the WAL contract assumes.
        if let Some(writer) = writer_guard.as_mut() {
            flush_wal()?;
            if let Some(wal_seq) = wal_seq {
                writer.set_last_wal_seq(wal_seq)?;
            }
            writer.commit()?;
        }
        *writer_guard = None;
        let finished = self.finish_commit();
        // Drop the cached searcher BEFORE releasing the writer lock, on the
        // error path too (Issue #1207). The writer is gone, so an `_id`
        // lookup that took the lock in between would search this pre-commit
        // snapshot with no pending-deletion filter: it would return the
        // superseded copy and miss the version just committed, and a
        // concurrent put of that `_id` would then leave a duplicate. The
        // segments a merge replaced and only that searcher read are deleted
        // here (Issue #1848).
        self.drop_cached_searcher_and_delete_unused(&writer_guard);
        drop(writer_guard);
        finished
    }

    /// The steps of [`Self::commit`] that follow the writer's commit.
    fn finish_commit(&self) -> Result<()> {
        // Sync the storage, so what the commit wrote, including the names of
        // the files it created, renamed or removed, survives a crash.
        self.index.storage().sync()?;
        // Auto-merge after the new segment is visible (Issue #755): keeps the
        // segment count bounded without a manual `optimize()`. A no-op below the
        // configured threshold, so most commits pay only a segment-count check.
        // The commit's changes and checkpoint are durable by now, so a failed
        // merge does not fail the commit (Issue #1500): failing it would stop
        // the engine before it commits the vector store and the documents and
        // truncates the WAL, on every later commit too while the cause stays.
        // The next commit retries the merge.
        if let Err(e) = self.index.maybe_merge() {
            log::warn!(
                "lexical commit succeeded, but the automatic merge after it failed \
                 and is retried by the next commit with something to commit: {e}"
            );
        }
        // Sync again afterwards so any merge output is durable/visible.
        self.index.storage().sync()?;
        // For `InvertedIndex` this is a no-op (#1023): the writer updated
        // the index's shared metadata directly, so there is nothing fresher
        // on disk. Kept for other `LexicalIndex` implementations whose
        // refresh does real work.
        self.index.refresh()
    }

    /// Optimize the index by force-merging all segments into one (Issue #754).
    ///
    /// This method delegates to [`LexicalIndex::optimize()`], which for the default
    /// [`InvertedIndex`](crate::lexical::index::inverted::InvertedIndex) implementation
    /// force-merges every current segment into a single new segment (the classic
    /// `optimize` / force-merge semantics): it rewrites the live documents into one
    /// segment, reclaiming logically deleted documents and removing the source
    /// segment files. This bounds the per-query cost that otherwise grows with the
    /// number of commits. It is a no-op when fewer than two segments exist.
    /// After optimization, the searcher cache is invalidated so subsequent searches
    /// reflect the merged state.
    ///
    /// # Returns
    ///
    /// Returns `Ok(())` on success, or an error if optimization fails.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// use laurus::lexical::core::document::Document;
    /// # use laurus::lexical::store::LexicalStore;
    /// # use laurus::lexical::store::config::LexicalIndexConfig;
    /// # use laurus::storage::{StorageConfig, StorageFactory};
    /// use laurus::storage::memory::MemoryStorageConfig;
    /// # use std::sync::Arc;
    /// # let storage_config = StorageConfig::Memory(MemoryStorageConfig::default());
    /// # let storage = StorageFactory::create(storage_config).unwrap();
    /// # let mut engine = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
    ///
    /// // Add and commit many documents
    /// for i in 0..1000 {
    ///     let doc = Document::builder()
    ///         .add_text("id", &i.to_string())
    ///         .build();
    ///     engine.upsert_document(i + 1, doc).unwrap();
    /// }
    /// engine.commit().unwrap();
    ///
    /// // Optimize the index for better performance
    /// engine.optimize().unwrap();
    /// ```
    pub fn optimize(&self) -> Result<()> {
        self.optimize_within_budget(usize::MAX)
    }

    /// Like [`Self::optimize`], but caps a single output segment's buffered
    /// memory during the merge at `max_merge_buffer_memory` bytes (Issue
    /// #1164). `usize::MAX` reproduces [`Self::optimize`] exactly (always
    /// one output segment); a smaller budget may split the result into
    /// several output segments instead, trading `optimize()`'s usual
    /// single-segment result for a bound on peak merge memory. See
    /// [`MergeConfig::max_merge_buffer_memory`](crate::lexical::index::inverted::segment::merge_engine::MergeConfig::max_merge_buffer_memory)
    /// for exactly what this does and does not bound -- it is a best-effort
    /// reduction in peak memory, not a hard ceiling.
    pub fn optimize_within_budget(&self, max_merge_buffer_memory: usize) -> Result<()> {
        // Hold the writer-cache lock across the force-merge (Issue #864):
        // without it a concurrent upsert can run against the live writer's
        // stale segment cache while the merge deletes those segments, marking
        // deletions in ghost segments (lost dedup / duplicate versions).
        let mut writer_guard = self.writer_cache.lock();
        // Commit the live writer BEFORE the merge (#1017).
        //
        // The merge consumes the published segments, so a segment flushed but
        // not yet committed would sit outside it — while
        // `invalidate_segment_cache` below still drops the writer's NRT
        // readers for it. That is exactly the #1016 failure mode: `get` and
        // `delete` silently stop finding those documents and an upsert leaves
        // a duplicate. Committing first means no unpublished segment exists
        // and the question does not arise.
        //
        // It also subsumes the older `flush_deletions` call this replaces
        // (Issue #875): the merge engine reads deletions from the on-disk
        // `.delmap` files, so unflushed ones would be resurrected into the
        // merged segment and then discarded with the writer's deletion
        // manager. `commit` flushes them as part of its ladder.
        //
        // Failing here aborts the optimize with the writer state intact,
        // which is the same contract as before. Lucene's `forceMerge`
        // likewise operates on a flushed writer.
        if let Some(writer) = writer_guard.as_mut() {
            writer.commit()?;
        }
        let merge_result = self.index.optimize_within_budget(max_merge_buffer_memory);
        // The force-merge replaces committed segments (and their deletion
        // bitmaps) behind any live writer — rebuild its cached segment view
        // even when the merge errored partway, since segments may already
        // have been replaced by then. If the rebuild itself fails, drop the
        // writer entirely: an unrebuildable cache must not survive to serve
        // stale (or, worse, empty) ranges.
        if let Some(writer) = writer_guard.as_mut()
            && let Err(e) = writer.invalidate_segment_cache()
        {
            *writer_guard = None;
            self.drop_cached_searcher_and_delete_unused(&writer_guard);
            drop(writer_guard);
            merge_result?;
            return Err(e);
        }
        // Before the writer lock is released, as in `commit` (Issue #1207),
        // with the segments only that searcher read (Issue #1848).
        self.drop_cached_searcher_and_delete_unused(&writer_guard);
        drop(writer_guard);
        merge_result
    }

    /// Refresh the reader to see latest changes.
    ///
    /// Invalidates the cached searcher so that the next search operation will
    /// create a new searcher reflecting the most recent committed data.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.
    pub fn refresh(&self) -> Result<()> {
        self.drop_cached_searcher();
        Ok(())
    }

    /// Borrow the underlying [`LexicalIndexReader`] (#476 Phase 1).
    ///
    /// Exposed for crate-internal tests that need to drive the
    /// inverted searcher directly with a custom collector — e.g. to
    /// bypass the per-segment fanout and exercise the legacy
    /// matcher-driven path against the same multi-segment store.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn reader_for_tests(&self) -> Result<Arc<dyn LexicalIndexReader>> {
        self.index.reader()
    }

    /// Get index statistics.
    ///
    /// Returns aggregated statistics including document count and deleted
    /// document count, summed from the segment manifest (Issue #1212), and
    /// the count of the manifest's segments and the size of their files
    /// (Issue #1824). The `doc_count` field also includes any documents
    /// pending in the writer cache that have not yet been committed; the
    /// segment count and size cover the committed segments only.
    ///
    /// The document counts are read under the writer's lock; the segment
    /// count and size, which list the storage, are read after the lock is
    /// released, so a commit landing in between makes them describe the
    /// segments after it.
    ///
    /// # Returns
    ///
    /// An [`InvertedIndexStats`] snapshot on success, or an error if the
    /// underlying index cannot provide statistics.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`](crate::error::LaurusError) if the index stats
    /// cannot be retrieved (e.g., the index is closed, or its storage cannot
    /// be listed).
    pub fn stats(&self) -> Result<InvertedIndexStats> {
        let (doc_count, deleted_count) = self.document_counts()?;
        let mut stats = self.index.stats()?;
        stats.doc_count = doc_count;
        stats.deleted_count = deleted_count;
        Ok(stats)
    }

    /// The document count, the pending documents included, and the deleted
    /// document count of [`Self::stats`], without listing the storage
    /// (Issue #1824): what [`Engine::stats`](crate::engine::Engine::stats)
    /// reads.
    ///
    /// # Errors
    ///
    /// Returns an error if the counts cannot be read, e.g. the index is
    /// closed.
    pub(crate) fn document_counts(&self) -> Result<(u64, u64)> {
        // Take the writer lock first (Issue #1212): read after it, the
        // committed counts and the writer's pending documents describe the
        // same moment. Read before it, a commit could land in between — its
        // documents then counted in neither half. Same order as `commit`.
        let guard = self.writer_cache.lock();
        let (mut doc_count, deleted_count) = self.index.document_counts()?;
        if let Some(writer) = guard.as_ref() {
            doc_count += writer.pending_docs();
        }
        Ok((doc_count, deleted_count))
    }

    /// Get the storage backend.
    pub fn storage(&self) -> &Arc<dyn Storage> {
        self.index.storage()
    }

    /// Search with the given request.
    ///
    /// This method executes a search query against the index using a cached searcher
    /// for improved performance.
    ///
    /// # Arguments
    ///
    /// * `request` - The search request containing the query and search parameters
    ///
    /// # Returns
    ///
    /// Returns `SearchResults` containing matching documents, scores, and metadata.
    ///
    /// # Example with TermQuery
    ///
    /// ```rust,no_run
    /// use laurus::lexical::core::document::Document;
    /// use laurus::lexical::search::searcher::{LexicalSearchRequest, TrackTotalHits};
    /// use laurus::lexical::query::term::TermQuery;
    /// # use laurus::lexical::store::LexicalStore;
    /// # use laurus::lexical::store::config::LexicalIndexConfig;
    /// # use laurus::storage::{StorageConfig, StorageFactory};
    /// use laurus::storage::memory::MemoryStorageConfig;
    /// # use std::sync::Arc;
    /// # let storage_config = StorageConfig::Memory(MemoryStorageConfig::default());
    /// # let storage = StorageFactory::create(storage_config).unwrap();
    /// # let engine = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
    /// # let doc = Document::builder().add_text("title", "hello world").build();
    /// # engine.upsert_document(1, doc).unwrap();
    /// # engine.commit().unwrap();
    ///
    /// // Using DSL string
    /// let request = LexicalSearchRequest::from_dsl("title:hello")
    ///     .limit(10)
    ///     .min_score(0.5)
    ///     .track_total_hits(TrackTotalHits::Exact);
    /// let results = engine.search(request).unwrap();
    ///
    /// println!("Found {} documents", results.total_hits.unwrap().value);
    /// for hit in results.hits {
    ///     println!("Doc ID: {}, Score: {}", hit.doc_id, hit.score);
    /// }
    /// ```
    ///
    /// # Example with QueryParser
    ///
    /// ```rust,no_run
    /// use laurus::lexical::query::parser::LexicalQueryParser;
    /// use laurus::lexical::search::searcher::LexicalSearchRequest;
    /// # use laurus::lexical::core::document::Document;
    /// # use laurus::lexical::store::LexicalStore;
    /// # use laurus::lexical::store::config::LexicalIndexConfig;
    /// # use laurus::storage::{StorageConfig, StorageFactory};
    /// use laurus::storage::memory::MemoryStorageConfig;
    /// use laurus::analysis::analyzer::standard::StandardAnalyzer;
    /// # use std::sync::Arc;
    /// # let storage_config = StorageConfig::Memory(MemoryStorageConfig::default());
    /// # let storage = StorageFactory::create(storage_config).unwrap();
    /// # let engine = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
    ///
    /// let analyzer = Arc::new(StandardAnalyzer::default());
    /// let parser = LexicalQueryParser::new(analyzer).with_default_field("title");
    /// let query = parser.parse("rust AND programming").unwrap();
    /// let results = engine.search(LexicalSearchRequest::new(query)).unwrap();
    /// ```
    pub fn search(&self, request: LexicalSearchRequest) -> Result<LexicalSearchResults> {
        self.with_searcher(|searcher| searcher.search(request))
    }

    /// Spelling suggestions for `text` from the terms of `field`, read from
    /// the snapshot [`Self::search`] sees (Issue #598).
    ///
    /// There is no separate dictionary to rebuild: a document's words are
    /// suggested once it is committed, as searches find it then, and a
    /// deleted document's words still count until a merge removes them, as
    /// in Lucene. See [`DirectSpellChecker::suggest_similar`] for how the
    /// suggestions are chosen.
    ///
    /// # Example
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use laurus::Document;
    /// use laurus::lexical::store::LexicalStore;
    /// use laurus::lexical::store::config::LexicalIndexConfig;
    /// use laurus::spelling::{DirectSpellChecker, SuggestMode};
    /// use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
    ///
    /// let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    /// let store = LexicalStore::new(storage, LexicalIndexConfig::default())?;
    /// for (id, title) in [(1, "search engine"), (2, "search index")] {
    ///     store.upsert_document(id, Document::builder().add_text("title", title).build())?;
    /// }
    /// store.commit()?;
    ///
    /// let checker = DirectSpellChecker::default();
    /// let suggestions =
    ///     store.suggest_similar(&checker, "title", "serch", 5, SuggestMode::WhenNotInIndex)?;
    /// assert_eq!(suggestions[0].string, "search");
    /// assert_eq!(suggestions[0].freq, 2);
    /// # Ok::<(), laurus::LaurusError>(())
    /// ```
    ///
    /// # Arguments
    ///
    /// * `checker` - The settings to suggest with.
    /// * `field` - The field whose terms are suggested.
    /// * `text` - The word to suggest corrections for, as indexed (already
    ///   analyzed), unless the checker lowercases it.
    /// * `num_sug` - The most suggestions to return.
    /// * `mode` - When to suggest; see [`SuggestMode`].
    ///
    /// # Returns
    ///
    /// The suggestions, best first, or none if the searcher cannot
    /// enumerate terms.
    ///
    /// # Errors
    ///
    /// Returns an error if the searcher cannot be built or a dictionary
    /// cannot be read.
    ///
    /// [`DirectSpellChecker::suggest_similar`]: crate::spelling::DirectSpellChecker::suggest_similar
    /// [`SuggestMode`]: crate::spelling::SuggestMode
    pub fn suggest_similar(
        &self,
        checker: &crate::spelling::DirectSpellChecker,
        field: &str,
        text: &str,
        num_sug: usize,
        mode: crate::spelling::SuggestMode,
    ) -> Result<Vec<crate::spelling::SuggestWord>> {
        Ok(self
            .with_index_reader(|reader| {
                checker.suggest_similar(reader, field, text, num_sug, mode)
            })?
            .unwrap_or_default())
    }

    /// Calls `f` with the index reader of the snapshot [`Self::search`]
    /// sees, so that several reads see one snapshot (Issue #598).
    ///
    /// # Returns
    ///
    /// What `f` returns, or `None` if the searcher is not backed by an
    /// index reader.
    ///
    /// # Errors
    ///
    /// Returns an error if the searcher cannot be built, or `f`'s error.
    pub(crate) fn with_index_reader<R>(
        &self,
        f: impl FnOnce(&dyn crate::lexical::reader::LexicalIndexReader) -> Result<R>,
    ) -> Result<Option<R>> {
        self.with_searcher(|searcher| match searcher.index_reader() {
            Some(reader) => f(reader.as_ref()).map(Some),
            None => Ok(None),
        })
    }

    /// The DocValues value of `field` for each of `doc_ids`, in the same
    /// order, read through the cached searcher so it sees the same snapshot
    /// as [`Self::search`] (Issue #1297).
    ///
    /// # Arguments
    ///
    /// * `field` - The DocValues field.
    /// * `doc_ids` - The internal document ids to look up.
    ///
    /// # Returns
    ///
    /// One [`DocValueLookup`](crate::lexical::search::searcher::DocValueLookup)
    /// per id.
    ///
    /// # Errors
    ///
    /// Returns an error if building the searcher fails or a segment's
    /// DocValues cannot be read.
    pub(crate) fn doc_values_batch(
        &self,
        field: &str,
        doc_ids: &[u64],
    ) -> Result<Vec<crate::lexical::search::searcher::DocValueLookup>> {
        self.with_searcher(|searcher| searcher.doc_values_batch(field, doc_ids))
    }

    /// Look up `field`'s stored tokens for each of `doc_ids` from the cached
    /// searcher's snapshot, the one the search that ranked them used
    /// (Issue #596).
    ///
    /// A commit between that search and this call rebuilds the searcher on
    /// a newer snapshot. An id it no longer holds live answers
    /// [`Unknown`](crate::lexical::search::searcher::HighlightTokensLookup::Unknown),
    /// and highlighting analyzes the stored text instead: an internal id
    /// names one version of one document, so tokens found for it are
    /// always the tokens of the text pinned for it.
    ///
    /// # Arguments
    ///
    /// * `field` - A field that stores its tokens (`highlight_offsets`).
    /// * `doc_ids` - The internal document ids to look up.
    ///
    /// # Returns
    ///
    /// One [`HighlightTokensLookup`](crate::lexical::search::searcher::HighlightTokensLookup)
    /// per id.
    ///
    /// # Errors
    ///
    /// Returns an error if building the searcher fails or a segment's
    /// stored tokens cannot be read.
    pub(crate) fn highlight_tokens_batch(
        &self,
        field: &str,
        doc_ids: &[u64],
    ) -> Result<Vec<crate::lexical::search::searcher::HighlightTokensLookup>> {
        self.with_searcher(|searcher| searcher.highlight_tokens_batch(field, doc_ids))
    }

    /// Run `f` against the cached searcher, building it first if the cache
    /// is empty. `f` runs without the cache's lock (see [`Self::searcher`]).
    ///
    /// # Arguments
    ///
    /// * `f` - The work to run on the searcher.
    ///
    /// # Errors
    ///
    /// Returns an error if building the searcher fails, or what `f` returns.
    fn with_searcher<R>(&self, f: impl FnOnce(&dyn LexicalSearcher) -> Result<R>) -> Result<R> {
        let searcher = self.searcher()?;
        #[cfg(test)]
        test_hooks::run_in_search();
        f(searcher.as_ref())
    }

    /// The cached searcher, built and cached first if the cache is empty.
    ///
    /// The cache's lock is held only to clone the searcher's `Arc`, or to
    /// build and install one, and the caller searches without it (Issue
    /// #1842). A search that held the read lock while it ran could
    /// deadlock: a rayon worker waiting inside a search, as for the parallel
    /// clauses of a Boolean query, can steal another search on the same
    /// thread, whose read lock then waits behind a queued writer
    /// (`parking_lot`'s lock is task-fair), which waits for the first search.
    /// Lucene's `SearcherManager` and Tantivy's `Searcher` hand out a snapshot
    /// the same way.
    ///
    /// A searcher dropped from the cache while searches run on it stays
    /// valid: a reader's deletions are fixed for its life (Issue #1301),
    /// and a retired segment's files stay until the last reader releases
    /// its lease (Issue #1680). Releasing it deletes nothing, so a search
    /// that drops the last reader pays nothing for the deletion; a later
    /// call under the writer lock deletes the files (Issue #1848).
    ///
    /// The searcher is built under the write lock, so that one built before
    /// a commit dropped the cache cannot be installed after it. Building it
    /// must not use rayon: a worker could steal a search onto this thread,
    /// whose read lock would then wait for the write lock this thread
    /// holds.
    ///
    /// # Errors
    ///
    /// Returns an error if building the searcher fails.
    fn searcher(&self) -> Result<Arc<dyn LexicalSearcher>> {
        if let Some(searcher) = self.searcher_cache.read().as_ref() {
            return Ok(Arc::clone(searcher));
        }
        let mut cache = self.searcher_cache.write();
        if let Some(searcher) = cache.as_ref() {
            return Ok(Arc::clone(searcher));
        }
        let searcher: Arc<dyn LexicalSearcher> = Arc::from(self.index.searcher()?);
        *cache = Some(Arc::clone(&searcher));
        Ok(searcher)
    }

    /// Drop the cached searcher, so that the next search builds one over
    /// the index's current state.
    ///
    /// The searches running on it keep it. The last holder drops it, which
    /// records the retired segments it was the last reader of as released
    /// (Issues #1680, #1848), after the cache's lock is released; their
    /// files are deleted by the writer side, as in
    /// [`Self::drop_cached_searcher_and_delete_unused`].
    fn drop_cached_searcher(&self) {
        let searcher = self.searcher_cache.write().take();
        drop(searcher);
    }

    /// Drop the cached searcher, as [`Self::drop_cached_searcher`] does, and
    /// delete the files of the replaced segments no reader holds any more
    /// (Issue #1848).
    ///
    /// For the calls that hold the writer lock, whose guard is `_writer`:
    /// the cached searcher is often the last reader of the segments a merge
    /// or a field rewrite has just replaced, and dropping it only records
    /// them as released.
    fn drop_cached_searcher_and_delete_unused(
        &self,
        _writer: &parking_lot::MutexGuard<'_, Option<Box<dyn LexicalIndexWriter>>>,
    ) {
        self.drop_cached_searcher();
        self.index.delete_unused_files();
    }

    /// Count documents matching the request.
    ///
    /// Uses a cached searcher for improved performance.
    /// If `min_score` is specified in the request parameters, only documents
    /// with a score equal to or greater than the threshold are counted.
    /// Without a positive `min_score`, the matches are counted without being
    /// scored, segment by segment in parallel where the query allows it
    /// (Issue #1856).
    ///
    /// # Arguments
    ///
    /// * `request` - Search request containing the query and search parameters.
    ///   Use `LexicalSearchRequest::new(query)` to create a request.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use laurus::lexical::store::LexicalStore;
    /// # use laurus::lexical::store::config::LexicalIndexConfig;
    /// # use laurus::lexical::search::searcher::LexicalSearchRequest;
    /// # use laurus::storage::memory::MemoryStorage;
    /// # use laurus::storage::memory::MemoryStorageConfig;
    /// # use std::sync::Arc;
    /// # let config = LexicalIndexConfig::default();
    /// # let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    /// # let engine = LexicalStore::new(storage, config).unwrap();
    /// // Count all matching documents
    /// let count = engine.count(LexicalSearchRequest::from_dsl("title:hello")).unwrap();
    /// println!("Found {} documents", count);
    ///
    /// // Count with min_score threshold
    /// let count = engine.count(
    ///     LexicalSearchRequest::from_dsl("title:hello").min_score(0.5)
    /// ).unwrap();
    /// println!("Found {} documents with score >= 0.5", count);
    /// ```
    pub fn count(&self, request: LexicalSearchRequest) -> Result<u64> {
        self.searcher()?.count(request)
    }

    /// Return the set of document ids matching `query`, ignoring score
    /// thresholds, via the snapshot-scoped query / filter cache (Issue
    /// [#578](https://github.com/mosuka/laurus/issues/578)).
    ///
    /// Filters select documents without affecting relevance, so the result is a
    /// score-independent doc-id set. This goes through the cached searcher (and
    /// thus the reader's filter cache), so a repeated filter is served without
    /// re-walking posting lists. The cache is invalidated automatically by
    /// `commit()` / `optimize()` / `refresh()`, which drop the cached searcher.
    ///
    /// # Arguments
    ///
    /// * `query` - The query whose matching document set is requested.
    ///
    /// # Returns
    ///
    /// An `Arc<roaring::RoaringTreemap>` of matching document ids.
    pub fn matching_doc_ids(&self, query: Box<dyn Query>) -> Result<Arc<roaring::RoaringTreemap>> {
        self.searcher()?.matching_doc_ids(query)
    }

    /// Close the search engine and release resources.
    ///
    /// Drops the cached writer and searcher, then marks the underlying index
    /// as closed. After this call, subsequent operations on the store will
    /// fail with a "closed" error. A search already running keeps its
    /// searcher until it returns; the close does not wait for it.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success, or an error if the underlying index fails to close.
    pub fn close(&self) -> Result<()> {
        let mut writer_guard = self.writer_cache.lock();
        *writer_guard = None;
        self.drop_cached_searcher();
        drop(writer_guard);
        self.index.close()
    }

    /// Check if the engine is closed.
    ///
    /// Delegates to the underlying [`LexicalIndex::is_closed()`] method.
    /// Returns `true` if [`close()`](Self::close) has been called, `false` otherwise.
    pub fn is_closed(&self) -> bool {
        self.index.is_closed()
    }

    /// Get the analyzer used by this engine.
    ///
    /// Returns the analyzer from the underlying index reader.
    /// This is useful for query parsing and term normalization.
    ///
    /// # Returns
    ///
    /// Returns `Result<Arc<dyn Analyzer>>` containing the analyzer.
    ///
    /// # Errors
    ///
    /// Returns an error if the reader cannot be created or the index type
    /// doesn't support analyzers.
    pub fn analyzer(&self) -> Result<Arc<dyn Analyzer>> {
        use crate::lexical::index::inverted::reader::InvertedIndexReader;

        let reader = self.index.reader()?;

        // Downcast to InvertedIndexReader to access analyzer
        if let Some(inverted_reader) = reader.as_any().downcast_ref::<InvertedIndexReader>() {
            Ok(Arc::clone(inverted_reader.analyzer()))
        } else {
            // For other index types, return StandardAnalyzer as default
            use crate::analysis::analyzer::standard::StandardAnalyzer;
            Ok(Arc::new(StandardAnalyzer::new()?))
        }
    }

    /// Create a query parser configured for this index.
    ///
    /// The parser uses the index's analyzer and default fields configuration.
    ///
    /// # Returns
    ///
    /// Returns `Result<QueryParser>` containing the configured parser.
    pub fn query_parser(&self) -> Result<crate::lexical::query::parser::LexicalQueryParser> {
        let analyzer = self.analyzer()?;
        let mut parser = crate::lexical::query::parser::LexicalQueryParser::new(analyzer);

        if let Ok(fields) = self.index.default_fields()
            && !fields.is_empty()
        {
            parser = parser.with_default_fields(fields);
        }

        Ok(parser)
    }

    /// Get the last processed WAL sequence number.
    pub fn last_wal_seq(&self) -> u64 {
        self.index.last_wal_seq()
    }

    /// Set the last processed WAL sequence number.
    ///
    /// If a writer is cached, it sets the sequence on the writer.
    /// Otherwise, it sets it on the underlying index, which persists it at
    /// once. The engine records its checkpoint through
    /// `Self::commit_through` instead (Issue #1499).
    pub fn set_last_wal_seq(&self, seq: u64) -> Result<()> {
        if let Some(writer) = self.writer_cache.lock().as_mut() {
            writer.set_last_wal_seq(seq)?;
        } else {
            self.index.set_last_wal_seq(seq)?;
        }
        Ok(())
    }

    /// Dynamically add a new lexical field to the index at runtime.
    ///
    /// This registers the field in the underlying index so that subsequent
    /// writers will include the new field in their configuration. It also
    /// registers the field-specific analyzer if the index's analyzer is a
    /// [`PerFieldAnalyzer`](crate::analysis::analyzer::per_field::PerFieldAnalyzer).
    ///
    /// The cached writer was created without the field, so it is committed
    /// and dropped first, as in [`Self::update_field_option`] (Issue #875),
    /// and the field and its analyzer are registered only after that
    /// commit succeeded (Issue #2071). The writer lock is held throughout,
    /// so no writer is created between the commit and the registration,
    /// and the next writer and searcher use the new field.
    ///
    /// # Arguments
    ///
    /// * `name` - The field name
    /// * `option` - The field configuration
    /// * `analyzer` - Optional field-specific analyzer to register
    ///
    /// # Errors
    ///
    /// Returns an error if committing the cached writer fails, which keeps
    /// the writer cached with its buffered state, as [`Self::commit`] does,
    /// and registers neither the field nor its analyzer, so the same call
    /// can succeed once the cause is gone. Returns an error if the field
    /// already exists or the underlying index does not support dynamic
    /// field addition, after the cached writer was committed.
    pub fn add_field(
        &self,
        name: &str,
        option: crate::lexical::core::field::FieldOption,
        analyzer: Option<Arc<dyn Analyzer>>,
    ) -> Result<()> {
        // Commit the cached writer through a borrow and drop it only on
        // SUCCESS (Issue #875): a bare `= None` relies on the writer's silent
        // Drop-close commit, whose failure would destroy the buffered state —
        // including deferred deletion bitmaps — while this method still
        // returns `Ok`; a later successful commit would then truncate the WAL
        // past the acknowledged delete records, resurrecting old document
        // versions permanently. Reachable during normal ingest: the Dynamic
        // field policy calls `add_field` automatically for unseen fields.
        //
        // The commit comes before the field is registered (Issue #2071): a
        // field registered before a failed commit would stay in the index
        // while the engine's schema does not have it, and every later
        // `add_field` of it, and so every put with it, would fail until the
        // index is reopened.
        let mut writer_guard = self.writer_cache.lock();
        if let Some(writer) = writer_guard.as_mut() {
            writer.commit()?;
        }
        *writer_guard = None;

        let added = self.index.add_field(name, option);

        // If a field-specific analyzer is provided, register it in the
        // PerFieldAnalyzer (if the index's analyzer supports it).
        if added.is_ok()
            && let Some(field_analyzer) = analyzer
            && let Ok(index_analyzer) = self.analyzer()
            && let Some(pfa) = index_analyzer
                .as_any()
                .downcast_ref::<crate::analysis::analyzer::per_field::PerFieldAnalyzer>(
            )
        {
            pfa.add_analyzer(name, field_analyzer);
        }

        // Before the writer lock is released, as in `commit` (Issue #1207),
        // and on the error path too, as in `delete_field`: the commit above
        // emptied the writer, so a searcher built before it would hide the
        // documents that commit published from the `_id` lookup.
        self.drop_cached_searcher_and_delete_unused(&writer_guard);
        drop(writer_guard);
        added
    }

    /// Rebuild an existing lexical field's on-disk data under a new
    /// option/analyzer (Issue #1081: `Engine::update_field`'s `Reindex`
    /// classification for lexical fields — e.g. a text field's
    /// `analyzer`, or `indexed: false -> true`).
    ///
    /// Each document's stored value of the field is converted to `option`
    /// before it is written back and analyzed again (Issue #1683), with the
    /// rules a put follows (see `laurus::engine::type_coercion`), so a
    /// change of the field's type or `multi_valued` rebuilds the documents
    /// written before it as documents written after it: a `Text("42")`
    /// becomes an `Int64(42)` with a point for a field changed to
    /// `Integer`. When `option` is single-valued, a one-element array is
    /// unwrapped to its element and an empty array leaves no value. A value
    /// `option` cannot take fails the rebuild, whatever the schema's
    /// dynamic field policy.
    ///
    /// # Arguments
    ///
    /// * `name` - The field name. Must already exist.
    /// * `option` - The field's new configuration.
    /// * `analyzer` - The field-specific analyzer to register for `name`.
    ///   `None` removes any existing per-field registration (e.g. the
    ///   field is being switched to `indexed: false`, or has no
    ///   analyzer). The rebuild re-derives the field's terms and points
    ///   with it only when `option` is indexed, as the writer indexes a
    ///   field only then (Issue #1868).
    ///
    /// This is the way to change `indexed` on an Integer, Float, DateTime
    /// or Geo field, which [`Self::update_field_option`] refuses: the
    /// rebuild gives every segment the field's BKD tree, or none.
    ///
    /// # Ordering (this is the fix for Issue #1081's race)
    ///
    /// The segment rebuild ([`LexicalIndex::rebuild_field`]) runs FIRST;
    /// the per-field analyzer swap
    /// ([`PerFieldAnalyzer::add_analyzer`](crate::analysis::analyzer::per_field::PerFieldAnalyzer::add_analyzer)/
    /// `remove_analyzer`) only happens after it succeeds. [`Self::add_field`]
    /// does the opposite (analyzer first) because a brand-new field has no
    /// existing postings to race against; a rebuild does, so swapping the
    /// analyzer first would let a query issued mid-rebuild parse against
    /// the NEW analyzer while on-disk postings are still built with the
    /// OLD one.
    ///
    /// # Errors
    ///
    /// Returns an error if flushing a cached writer's pending changes
    /// fails, or if the underlying rebuild fails, among others with
    /// [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument)
    /// naming a live document whose stored value `option` cannot take, and
    /// the value (Issue #1683). A failed flush rebuilds
    /// nothing and keeps the writer cached with its buffered state, as
    /// [`Self::commit`] does. Once the flush succeeds, the writer and the
    /// cached searcher are dropped whether the rebuild succeeds or not, so
    /// the next search and `_id` lookup see the documents the flush
    /// committed (Issue #1424). A failed rebuild published nothing, so the
    /// field's postings, option and per-field analyzer stay as they were.
    ///
    /// Once the rebuilt postings are published, this returns `Ok` with the
    /// field's option and analyzer switched to the new ones, even if
    /// deleting the replaced segments' files fails afterwards: that failure
    /// is logged at `warn`, and the files are reclaimed when the index is
    /// next opened (Issue #1436). The same holds when the sync after the
    /// manifest's rename fails: the rebuilt postings are published, so the
    /// failure is logged at `warn`, and the replaced segments' files are
    /// kept until the next open (Issue #1542).
    ///
    /// # Returns
    ///
    /// The number of live documents whose data of the field was discarded
    /// for want of a stored value, the documents the writer buffered
    /// included (Issue #1872). A document without a stored value, such as
    /// one written while the field was not stored, keeps the field's terms,
    /// points and norms when `option` indexes the field as the old option
    /// did, and is counted otherwise. See [`LexicalIndex::rebuild_field`].
    pub fn rebuild_field(
        &self,
        name: &str,
        option: crate::lexical::core::field::FieldOption,
        analyzer: Option<Arc<dyn Analyzer>>,
    ) -> Result<u64> {
        // Flush pending writes BEFORE the rebuild (mirrors `optimize()`):
        // the rebuild reads segments straight from storage, so anything
        // still buffered in the cached writer must be durable first, or
        // the rebuild would silently miss it. A failure here is
        // propagated, not swallowed — see the doc comment above.
        let mut writer_guard = self.writer_cache.lock();
        if let Some(writer) = writer_guard.as_mut() {
            writer.commit()?;
        }
        // The committed writer has nothing left to lose, and a rebuild that
        // publishes replaces every segment its view describes, so drop it
        // whatever the rebuild's outcome (Issue #1424). The next writer is
        // built from the manifest as the rebuild left it.
        *writer_guard = None;

        let rebuilt = self.index.rebuild_field(name, option, analyzer.clone());

        // Only NOW does the analyzer swap become visible to the query
        // parser — after the rebuild has fully replaced the field's
        // postings under the new analyzer (see the ordering note above).
        if rebuilt.is_ok()
            && let Ok(index_analyzer) = self.analyzer()
            && let Some(pfa) = index_analyzer
                .as_any()
                .downcast_ref::<crate::analysis::analyzer::per_field::PerFieldAnalyzer>(
            )
        {
            match analyzer {
                Some(field_analyzer) => pfa.add_analyzer(name, field_analyzer),
                None => pfa.remove_analyzer(name),
            }
        }

        // Before the writer lock is released, as in `commit` (Issue #1207),
        // and on the error path too (Issue #1424): the commit above emptied
        // the writer, so a searcher built before it would hide the documents
        // that commit published from the `_id` lookup.
        self.drop_cached_searcher_and_delete_unused(&writer_guard);
        drop(writer_guard);
        rebuilt
    }

    /// Whether [`Self::rebuild_field`] to `option` would discard a live
    /// document's data of the field for want of a stored value, read
    /// without rebuilding (Issue #1872): what a dry run of the change
    /// reports.
    ///
    /// Reads the documents [`Self::rebuild_field`] would rebuild: the
    /// published segments, skipping the documents the cached writer deleted
    /// or replaced since its last commit, and then the documents the writer
    /// holds since that commit, which the rebuild commits first (Issue
    /// #1889). A field that is not stored gives those none either, so they
    /// are checked as the published ones are. The writer lock is held
    /// throughout, in the order [`Self::rebuild_field`] takes it, so no
    /// commit runs meanwhile.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the segments fails.
    pub(crate) fn rebuild_would_discard(
        &self,
        name: &str,
        option: &crate::lexical::core::field::FieldOption,
    ) -> Result<bool> {
        let writer_guard = self.writer_cache.lock();
        let pending_deleted = |doc_id| {
            writer_guard
                .as_ref()
                .is_some_and(|writer| writer.is_updated_deleted(doc_id))
        };
        if self
            .index
            .rebuild_would_discard(name, option, &pending_deleted)?
        {
            return Ok(true);
        }
        match writer_guard.as_ref() {
            Some(writer) => writer.rebuild_would_discard_uncommitted(name, option),
            None => Ok(false),
        }
    }

    /// Whether [`Self::rebuild_field`] to `option` can discard a document's
    /// data of the field for want of a stored value, decided from the
    /// options alone, without reading a document (Issue #1875; see
    /// [`LexicalIndex::rebuild_may_discard`]). `Engine::update_field`
    /// records the field as one that may lose its data before such a
    /// rebuild.
    ///
    /// # Errors
    ///
    /// Returns an error if the index is closed or cannot rebuild fields.
    pub(crate) fn rebuild_may_discard(
        &self,
        name: &str,
        option: &crate::lexical::core::field::FieldOption,
    ) -> Result<bool> {
        self.index.rebuild_may_discard(name, option)
    }

    /// Whether a live document holds data of the field `name`, a length of
    /// it (its terms or points) or a stored value of it (Issue #1902): what
    /// [`Self::delete_field`] would discard, read without changing
    /// anything, for `Engine::update_field` to classify a change of the
    /// field to a vector option.
    ///
    /// Reads the published segments, skipping the documents the cached
    /// writer deleted or replaced since its last commit, and then the
    /// documents the writer holds since that commit, which
    /// [`Self::delete_field`] commits first. The writer lock is held
    /// throughout, as in [`Self::rebuild_would_discard`], so no commit runs
    /// meanwhile.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the segments fails.
    pub(crate) fn field_holds_live_data(&self, name: &str) -> Result<bool> {
        let writer_guard = self.writer_cache.lock();
        let pending_deleted = |doc_id| {
            writer_guard
                .as_ref()
                .is_some_and(|writer| writer.is_updated_deleted(doc_id))
        };
        if self.index.field_holds_live_data(name, &pending_deleted)? {
            return Ok(true);
        }
        match writer_guard.as_ref() {
            Some(writer) => writer.field_holds_live_data_uncommitted(name),
            None => Ok(false),
        }
    }

    /// Apply a `MetadataOnly` change of the field `name` to the open store,
    /// without touching its data (Issue #1494): `stored`, or `indexed`,
    /// `doc_values` or `term_vectors` going from `true` to `false`.
    ///
    /// A change of `indexed` on an Integer, Float, DateTime or Geo field is
    /// not one: their queries scan the stored documents of a segment without
    /// the field's BKD tree, so applied to the segments written afterwards
    /// only, it would leave some segments with the tree and others without,
    /// and the searches that read the whole index would miss the documents
    /// of the second group (Issue #1868). [`Self::rebuild_field`] makes it.
    ///
    /// The cached writer was created with the old option, so it is
    /// committed and dropped first, as in [`Self::add_field`] (Issue #875):
    /// the documents it buffers are written under the option they were
    /// added with, and none is lost. The next writer is created with the
    /// new option. The writer lock is held throughout, so no write lands
    /// between the commit and the swap.
    ///
    /// # Errors
    ///
    /// Returns an error if committing the cached writer fails, which keeps
    /// the writer cached with its buffered state and the option unchanged,
    /// as [`Self::commit`] does, or if the index has no field named `name`.
    /// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument)
    /// for a change of `indexed` on an Integer, Float, DateTime or Geo
    /// field, before or after the change; the option is then unchanged.
    pub fn update_field_option(
        &self,
        name: &str,
        option: crate::lexical::core::field::FieldOption,
    ) -> Result<()> {
        let mut writer_guard = self.writer_cache.lock();
        if let Some(writer) = writer_guard.as_mut() {
            writer.commit()?;
        }
        *writer_guard = None;
        let updated = self.index.update_field_option(name, option);
        // Before the writer lock is released, as in `commit` (Issue #1207):
        // the commit above emptied the writer, so a searcher built before it
        // would hide the documents that commit published from the `_id`
        // lookup.
        self.drop_cached_searcher_and_delete_unused(&writer_guard);
        drop(writer_guard);
        updated
    }

    /// Remove a field from the lexical store, with its data (Issue #1546).
    ///
    /// The cached writer is committed and dropped first, as in
    /// [`Self::rebuild_field`]: the index discards the field's data from the
    /// segments on storage, so the documents the writer buffers must be
    /// there too. Then the index discards the field's data from every
    /// segment and removes the field (see
    /// [`InvertedIndex`](crate::lexical::index::inverted::InvertedIndex)'s
    /// `delete_field`), and any field-specific analyzer is unregistered from
    /// the `PerFieldAnalyzer`. The field is then no longer indexed, and a
    /// field added again under the same name starts empty, whether it came
    /// from the config the store was opened with or was added later.
    ///
    /// The writer lock is held throughout, so no write lands between the
    /// commit and the discard.
    ///
    /// # Arguments
    ///
    /// * `name` - The field name to remove
    ///
    /// # Errors
    ///
    /// Returns an error if committing the cached writer fails, which keeps
    /// the writer cached with its buffered state and the field as it was,
    /// as [`Self::commit`] does (Issue #875), or if the index fails to
    /// discard the field's data, which publishes nothing and keeps the
    /// field and its data.
    ///
    /// Once the segments without the field are published, this returns
    /// `Ok` and unregisters the field's analyzer, also when the sync after
    /// the manifest's rename fails: that failure is logged at `warn`, and
    /// the replaced segments' files are kept until the next open (Issue
    /// #1542).
    pub fn delete_field(&self, name: &str) -> Result<()> {
        let mut writer_guard = self.writer_cache.lock();
        // Same commit-then-drop-on-success guard as `add_field` (Issue
        // #875): never rely on the silent Drop-close commit to persist
        // buffered deletion state.
        if let Some(writer) = writer_guard.as_mut() {
            writer.commit()?;
        }
        *writer_guard = None;

        let deleted = self.index.delete_field(name);

        if deleted.is_ok()
            && let Ok(index_analyzer) = self.analyzer()
            && let Some(pfa) = index_analyzer
                .as_any()
                .downcast_ref::<crate::analysis::analyzer::per_field::PerFieldAnalyzer>(
            )
        {
            pfa.remove_analyzer(name);
        }

        // Before the writer lock is released, as in `commit` (Issue #1207),
        // and on the error path too, as in `rebuild_field` (Issue #1424):
        // the commit above emptied the writer, so a searcher built before
        // it would hide the documents that commit published from the `_id`
        // lookup.
        self.drop_cached_searcher_and_delete_unused(&writer_guard);
        drop(writer_guard);
        deleted
    }

    /// The option each field's data in the index was written with, as the
    /// index read it when the store opened it (Issue #1873; see
    /// [`LexicalIndex::recorded_field_options`]). `None` when there is
    /// nothing to compare the configured options with.
    pub(crate) fn recorded_field_options(
        &self,
    ) -> Option<std::collections::BTreeMap<String, crate::lexical::core::field::FieldOption>> {
        self.index.recorded_field_options()
    }

    /// Register the field `name` under `option`, empty, after discarding
    /// whatever data the segments hold under the name (Issue #1876): what
    /// `Engine::update_field` does to a field changed from a vector option to
    /// a lexical one.
    ///
    /// The cached writer is committed and dropped first, as in
    /// [`Self::delete_field`]. The index then discards the name's data from
    /// every segment, also when it has not registered the name, and
    /// registers it (see [`LexicalIndex::recreate_field`]). On success the
    /// field's analyzer is registered with the `PerFieldAnalyzer` when one
    /// is given, and any other is unregistered, as in
    /// [`Self::rebuild_field`]. The writer lock is held throughout.
    ///
    /// # Errors
    ///
    /// Returns an error if committing the cached writer fails, which keeps
    /// the writer cached, as [`Self::commit`] does, or if the index fails to
    /// discard the data, which publishes nothing and registers nothing.
    pub(crate) fn recreate_field(
        &self,
        name: &str,
        option: crate::lexical::core::field::FieldOption,
        analyzer: Option<Arc<dyn Analyzer>>,
    ) -> Result<()> {
        let mut writer_guard = self.writer_cache.lock();
        if let Some(writer) = writer_guard.as_mut() {
            writer.commit()?;
        }
        *writer_guard = None;

        let recreated = self.index.recreate_field(name, option);

        if recreated.is_ok()
            && let Ok(index_analyzer) = self.analyzer()
            && let Some(pfa) = index_analyzer
                .as_any()
                .downcast_ref::<crate::analysis::analyzer::per_field::PerFieldAnalyzer>(
            )
        {
            match analyzer {
                Some(field_analyzer) => pfa.add_analyzer(name, field_analyzer),
                None => pfa.remove_analyzer(name),
            }
        }

        // As in `rebuild_field` (Issues #1207 and #1424).
        self.drop_cached_searcher_and_delete_unused(&writer_guard);
        drop(writer_guard);
        recreated
    }
}

/// A point where a test can act in the middle of a search on the same
/// thread (Issue #1680).
#[cfg(test)]
pub(crate) mod test_hooks {
    use std::cell::RefCell;

    type Hook = Box<dyn FnOnce()>;

    thread_local! {
        static IN_SEARCH: RefCell<Option<Hook>> = const { RefCell::new(None) };
    }

    /// Run `hook` in the next search on this thread, once it has taken the
    /// cached searcher and released the cache's lock, before it searches.
    pub(crate) fn set_in_search(hook: impl FnOnce() + 'static) {
        IN_SEARCH.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    pub(super) fn run_in_search() {
        let hook = IN_SEARCH.with(|slot| slot.borrow_mut().take());
        if let Some(hook) = hook {
            hook();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexical::query::Query;
    use crate::lexical::query::term::TermQuery;
    use crate::lexical::search::searcher::TrackTotalHits;
    use crate::lexical::store::config::LexicalIndexConfig;
    use crate::storage::file::{FileStorage, FileStorageConfig};
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
    use std::sync::Arc;
    use tempfile::TempDir;

    fn create_test_document(title: &str, body: &str) -> Document {
        Document::builder()
            .add_text("title", title)
            .add_text("body", body)
            .build()
    }

    /// A store whose writer flushes after every second document.
    fn store_flushing_every_two_docs() -> LexicalStore {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = LexicalIndexConfig::builder().max_buffered_docs(2).build();
        LexicalStore::new(storage, config).unwrap()
    }

    fn id_doc(id: &str) -> Document {
        Document::builder().add_text("_id", id).build()
    }

    /// Issue #1798: the liveness snapshot waits for the writer lock, which a
    /// commit holds until it has dropped the cached searcher, so it never
    /// shows deletions a searcher built after it could miss.
    #[test]
    fn liveness_waits_for_the_writer_lock() {
        use crate::store::document::DocLiveness;

        let store = Arc::new(store_flushing_every_two_docs());
        store.upsert_document(1, id_doc("a")).unwrap();
        store.commit().unwrap();

        let writer = store.writer_cache.lock();
        let (sender, receiver) = std::sync::mpsc::channel();
        let reading = Arc::clone(&store);
        let thread = std::thread::spawn(move || {
            let live = reading.liveness().unwrap().unwrap().may_be_live(1);
            sender.send(live).unwrap();
        });
        assert!(
            receiver
                .recv_timeout(std::time::Duration::from_millis(200))
                .is_err(),
            "the snapshot was taken while the writer lock was held"
        );
        drop(writer);
        assert!(
            receiver
                .recv_timeout(std::time::Duration::from_secs(10))
                .unwrap()
        );
        thread.join().unwrap();
    }

    /// Issue #1798: a liveness snapshot holds no segment reader, so it keeps
    /// no file of a segment a merge replaced, while it still answers.
    #[test]
    fn a_liveness_snapshot_keeps_no_replaced_segment_file() {
        use crate::store::document::DocLiveness;

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage.clone(), LexicalIndexConfig::default()).unwrap();
        for i in 0..3 {
            store
                .upsert_document(i + 1, id_doc(&format!("id{i}")))
                .unwrap();
            store.commit().unwrap();
        }
        let segment_files = || -> Vec<String> {
            storage
                .list_files()
                .unwrap()
                .into_iter()
                .filter(|name| name.starts_with("segment_"))
                .collect()
        };
        let before = segment_files();
        assert!(!before.is_empty());

        let snapshot = store.liveness().unwrap().unwrap();
        store.optimize().unwrap();
        let after = segment_files();
        let kept: Vec<&String> = before.iter().filter(|name| after.contains(name)).collect();
        assert!(kept.is_empty(), "replaced segment files kept: {kept:?}");
        assert!((1..=3).all(|doc_id| snapshot.may_be_live(doc_id)));
    }

    /// Issue #1799: the lexical store's listings, in the merges its commits
    /// run and when it opens, read its own directory and not a sibling one,
    /// such as the document store's next to it in an engine's index.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn listings_read_no_sibling_of_the_store_s_directory() {
        use crate::storage::file::ListTrace;
        use crate::storage::prefixed::PrefixedStorage;

        let dir = TempDir::new().unwrap();
        let root = dir.path();
        std::fs::create_dir(root.join("documents")).unwrap();
        for i in 0..100 {
            std::fs::write(
                root.join("documents").join(format!("doc_segment_{i}.docs")),
                b"x",
            )
            .unwrap();
        }
        let base: Arc<dyn Storage> =
            Arc::new(FileStorage::new(root, FileStorageConfig::new(root)).unwrap());
        let storage: Arc<dyn Storage> = Arc::new(PrefixedStorage::new("lexical", base));
        let config = || {
            LexicalIndexConfig::builder()
                .max_segments(4)
                .merge_factor(3)
                .build()
        };
        let store = LexicalStore::new(storage.clone(), config()).unwrap();

        // One segment a commit: the commits after the fourth merge.
        let trace = ListTrace::start();
        for i in 0..12 {
            store
                .upsert_document(i + 1, id_doc(&format!("id{i}")))
                .unwrap();
            store.commit().unwrap();
        }
        let commit_dirs = trace.dirs();
        drop(trace);
        let segments = store.stats().unwrap().segment_count;
        drop(store);

        let trace = ListTrace::start();
        let store = LexicalStore::new(storage, config()).unwrap();
        let open_dirs = trace.dirs();
        drop(trace);
        drop(store);

        assert!(segments <= 4, "no merge ran: {segments} segments");
        for (stage, dirs) in [("the commits", &commit_dirs), ("the open", &open_dirs)] {
            assert!(
                dirs.contains(&root.join("lexical")),
                "{stage}: lexical was not read: {dirs:?}"
            );
            assert!(
                !dirs.contains(&root.join("documents")),
                "{stage}: documents was read: {dirs:?}"
            );
        }
    }

    /// Issue #1207 — re-upserting a doc id whose flushed copy was superseded
    /// must still resolve the new version once that version is flushed too.
    ///
    /// The flushed-segment lookup skipped every id in the writer's flat
    /// `pending_deletions` set, so it hid the new copy along with the old
    /// one. It now asks each flushed segment's own deletion bitmap.
    #[test]
    fn reupserted_version_resolves_after_its_own_flush() {
        let store = store_flushing_every_two_docs();
        store.upsert_document(1, id_doc("ida")).unwrap();
        store.upsert_document(2, id_doc("idb")).unwrap(); // flushes 1, 2
        store.upsert_document(1, id_doc("ida2")).unwrap(); // supersedes 1
        store.upsert_document(3, id_doc("idc")).unwrap(); // flushes 1 (new), 3

        assert_eq!(store.find_doc_ids_by_term("_id", "ida2").unwrap(), vec![1]);
        assert!(
            store.find_doc_ids_by_term("_id", "ida").unwrap().is_empty(),
            "the superseded copy must stay hidden"
        );
    }

    /// Issue #1207 — a re-upserted version published by `optimize()` must
    /// resolve right away. `optimize` commits but keeps its writer, whose
    /// `pending_deletions` still named the id and so filtered the new,
    /// committed copy out of the lookup until the next commit.
    #[test]
    fn reupserted_version_resolves_after_optimize() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        store.upsert_document(1, id_doc("ida")).unwrap();
        store.commit().unwrap();

        store.upsert_document(1, id_doc("ida2")).unwrap();
        store.optimize().unwrap();

        assert_eq!(store.find_doc_ids_by_term("_id", "ida2").unwrap(), vec![1]);
        assert!(store.find_doc_ids_by_term("_id", "ida").unwrap().is_empty());
    }

    /// Issue #1420 — the committed lookup reads the segments' dictionaries
    /// directly; it must still find every committed copy across segments
    /// and leave out one the writer superseded before the next commit.
    #[test]
    fn committed_copies_across_segments_resolve_without_superseded_ones() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        // Three chunks of one id, one segment each, and an unrelated id.
        for (doc_id, id) in [(1, "ida"), (2, "ida"), (3, "idb"), (4, "ida")] {
            store.upsert_document(doc_id, id_doc(id)).unwrap();
            store.commit().unwrap();
        }
        let mut found = store.find_doc_ids_by_term("_id", "ida").unwrap();
        found.sort_unstable();
        assert_eq!(found, vec![1, 2, 4]);
        assert!(store.find_doc_ids_by_term("_id", "idc").unwrap().is_empty());

        // Superseded before commit: hidden at once, and gone after it.
        store.delete_document_by_internal_id(2).unwrap();
        let mut found = store.find_doc_ids_by_term("_id", "ida").unwrap();
        found.sort_unstable();
        assert_eq!(found, vec![1, 4]);
        store.commit().unwrap();
        let mut found = store.find_doc_ids_by_term("_id", "ida").unwrap();
        found.sort_unstable();
        assert_eq!(found, vec![1, 4]);
    }

    /// Issue #1420 — the committed `_id` filter must never hide a copy. A
    /// random mix of puts (fresh and existing ids, resolved first as
    /// `Engine::put_document` does), extra chunks, deletions, commits with
    /// frequent auto-merges, `optimize` and reopening checks every lookup
    /// against a model. The id space is large enough for the filter to be
    /// rebuilt several times.
    #[test]
    fn id_lookups_stay_exact_through_merges_rebuilds_and_reopening() {
        use std::collections::BTreeMap;

        use rand::rngs::StdRng;
        use rand::{RngExt, SeedableRng};

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = || {
            LexicalIndexConfig::builder()
                .max_segments(4)
                .merge_factor(3)
                .build()
        };
        let mut store = LexicalStore::new(storage.clone(), config()).unwrap();
        let mut live: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        let mut next_doc_id = 1u64;
        let mut rng = StdRng::seed_from_u64(1420);
        let resolve = |store: &LexicalStore, id: &str| {
            let mut found = store.find_doc_ids_by_term("_id", id).unwrap();
            found.sort_unstable();
            found
        };

        for step in 0..3_000 {
            let id = format!("id{}", rng.random_range(0..3_000));
            let expected = live.get(&id).cloned().unwrap_or_default();
            match rng.random_range(0..100) {
                // Put: replace every copy of the id.
                0..70 => {
                    let found = resolve(&store, &id);
                    assert_eq!(found, expected, "step {step}: before putting {id}");
                    for doc_id in found {
                        store.delete_document_by_internal_id(doc_id).unwrap();
                    }
                    store.upsert_document(next_doc_id, id_doc(&id)).unwrap();
                    live.insert(id, vec![next_doc_id]);
                    next_doc_id += 1;
                }
                // Another chunk of the id, kept beside the existing ones.
                70..75 => {
                    store.upsert_document(next_doc_id, id_doc(&id)).unwrap();
                    live.entry(id).or_default().push(next_doc_id);
                    next_doc_id += 1;
                }
                // Delete every copy of the id.
                75..83 => {
                    let found = resolve(&store, &id);
                    assert_eq!(found, expected, "step {step}: before deleting {id}");
                    for doc_id in found {
                        store.delete_document_by_internal_id(doc_id).unwrap();
                    }
                    live.remove(&id);
                }
                83..96 => store.commit().unwrap(),
                96..98 => store.optimize().unwrap(),
                _ => {
                    store.commit().unwrap();
                    store = LexicalStore::new(storage.clone(), config()).unwrap();
                }
            }
        }

        store.commit().unwrap();
        for i in 0..3_000 {
            let id = format!("id{i}");
            let expected = live.get(&id).cloned().unwrap_or_default();
            assert_eq!(resolve(&store, &id), expected, "{id} after the last commit");
        }
    }

    /// The `_id` lookup builds the cached searcher when there is none, as the
    /// search it replaced did. Tests of the warm-cache state rely on it
    /// (`doc_written_before_auto_flush_still_resolves_by_id`,
    /// `uncommitted_search_visibility_test.rs`).
    #[test]
    fn id_lookup_builds_the_cached_searcher() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        store.upsert_document(1, id_doc("ida")).unwrap();
        store.commit().unwrap();
        assert!(store.searcher_cache.read().is_none());

        assert_eq!(store.find_doc_ids_by_term("_id", "ida").unwrap(), vec![1]);
        assert!(store.searcher_cache.read().is_some());
    }

    /// A memory storage that fails the next `create_output` or `delete_file`
    /// of a file whose name starts with the armed prefix.
    #[derive(Debug)]
    struct FailOnceStorage {
        inner: MemoryStorage,
        fail_create: Mutex<Option<&'static str>>,
        fail_delete: Mutex<Option<&'static str>>,
    }

    impl FailOnceStorage {
        fn new() -> Self {
            Self {
                inner: MemoryStorage::new(MemoryStorageConfig::default()),
                fail_create: Mutex::new(None),
                fail_delete: Mutex::new(None),
            }
        }

        /// Disarm `slot` and return `true` if `name` matches its prefix.
        fn fires(slot: &Mutex<Option<&'static str>>, name: &str) -> bool {
            let mut armed = slot.lock();
            if armed.is_some_and(|prefix| name.starts_with(prefix)) {
                *armed = None;
                return true;
            }
            false
        }
    }

    impl Storage for FailOnceStorage {
        fn open_input(&self, name: &str) -> Result<Box<dyn crate::storage::StorageInput>> {
            self.inner.open_input(name)
        }
        fn create_output(&self, name: &str) -> Result<Box<dyn crate::storage::StorageOutput>> {
            if Self::fires(&self.fail_create, name) {
                return Err(crate::error::LaurusError::storage(format!(
                    "injected failure creating {name}"
                )));
            }
            self.inner.create_output(name)
        }
        fn create_output_append(
            &self,
            name: &str,
        ) -> Result<Box<dyn crate::storage::StorageOutput>> {
            self.inner.create_output_append(name)
        }
        fn file_exists(&self, name: &str) -> bool {
            self.inner.file_exists(name)
        }
        fn delete_file(&self, name: &str) -> Result<()> {
            if Self::fires(&self.fail_delete, name) {
                return Err(crate::error::LaurusError::storage(format!(
                    "injected failure deleting {name}"
                )));
            }
            self.inner.delete_file(name)
        }
        fn list_files(&self) -> Result<Vec<String>> {
            self.inner.list_files()
        }
        fn file_size(&self, name: &str) -> Result<u64> {
            self.inner.file_size(name)
        }
        fn metadata(&self, name: &str) -> Result<crate::storage::FileMetadata> {
            self.inner.metadata(name)
        }
        fn rename_file(&self, old_name: &str, new_name: &str) -> Result<()> {
            self.inner.rename_file(old_name, new_name)
        }
        fn create_temp_output(
            &self,
            prefix: &str,
        ) -> Result<(String, Box<dyn crate::storage::StorageOutput>)> {
            self.inner.create_temp_output(prefix)
        }
        fn sync(&self) -> Result<()> {
            self.inner.sync()
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
        fn lock_manager(&self) -> Option<Arc<dyn crate::storage::LockManager>> {
            self.inner.lock_manager()
        }
    }

    /// A store over `storage` with one rebuildable text field, `title`.
    fn store_with_title_field(storage: Arc<FailOnceStorage>) -> LexicalStore {
        let config = LexicalIndexConfig::builder()
            .add_field("title", title_option())
            .build();
        LexicalStore::new(storage, config).unwrap()
    }

    fn title_option() -> crate::lexical::core::field::FieldOption {
        crate::lexical::core::field::FieldOption::Text(
            crate::lexical::core::field::TextOption::default(),
        )
    }

    fn titled_doc(id: &str) -> Document {
        Document::builder()
            .add_text("_id", id)
            .add_text("title", "rust programming")
            .build()
    }

    /// Issue #1424 — a rebuild that fails after the writer's commit must not
    /// leave the searcher cached before that commit. The commit has emptied
    /// the writer, so that searcher would be the only place the `_id` lookup
    /// looks for the documents just committed, and it does not have them.
    #[test]
    fn rebuild_failure_after_writer_commit_keeps_committed_ids_resolvable() {
        let storage = Arc::new(FailOnceStorage::new());
        let store = store_with_title_field(storage.clone());
        store.upsert_document(1, titled_doc("ida")).unwrap();
        store.commit().unwrap();
        // Caches a searcher over the first commit.
        assert_eq!(store.find_doc_ids_by_term("_id", "ida").unwrap(), vec![1]);
        store.upsert_document(2, titled_doc("idb")).unwrap();

        // Fails writing the first rebuilt segment, before anything is
        // published (`InvertedIndex::rebuild_field` names them `merged_*`).
        *storage.fail_create.lock() = Some("merged_");
        assert!(store.rebuild_field("title", title_option(), None).is_err());

        assert_eq!(store.find_doc_ids_by_term("_id", "idb").unwrap(), vec![2]);
        assert_eq!(store.find_doc_ids_by_term("_id", "ida").unwrap(), vec![1]);
    }

    /// Issue #1424 — a rebuild whose cleanup fails after publishing the
    /// rebuilt segments (here, deleting a source segment's files) must not
    /// leave a writer behind whose segment view still names the replaced
    /// segments: replacing a document through it would mark the old copy
    /// deleted in a segment that is gone, and two copies would stay live.
    #[test]
    fn rebuild_cleanup_failure_still_replaces_documents_exactly() {
        let storage = Arc::new(FailOnceStorage::new());
        let store = store_with_title_field(storage.clone());
        store.upsert_document(1, titled_doc("ida")).unwrap();
        store.commit().unwrap();
        assert_eq!(store.find_doc_ids_by_term("_id", "ida").unwrap(), vec![1]);
        store.upsert_document(2, titled_doc("idb")).unwrap();

        *storage.fail_delete.lock() = Some("segment_");
        // The cleanup failure is logged, not returned (Issue #1436).
        store.rebuild_field("title", title_option(), None).unwrap();
        assert!(
            storage.fail_delete.lock().is_none(),
            "the cleanup must hit the injected failure"
        );
        let files = storage.list_files().unwrap();
        assert!(
            files.iter().any(|file| file.starts_with("merged_")),
            "the rebuild must publish before the cleanup fails: {files:?}"
        );

        // Replace both documents, as `Engine::put_document` does.
        for (old_doc_id, new_doc_id, id) in [(1, 3, "ida"), (2, 4, "idb")] {
            assert_eq!(
                store.find_doc_ids_by_term("_id", id).unwrap(),
                vec![old_doc_id]
            );
            store.delete_document_by_internal_id(old_doc_id).unwrap();
            store.upsert_document(new_doc_id, titled_doc(id)).unwrap();
        }
        store.commit().unwrap();

        assert_eq!(store.find_doc_ids_by_term("_id", "ida").unwrap(), vec![3]);
        assert_eq!(store.find_doc_ids_by_term("_id", "idb").unwrap(), vec![4]);
    }

    /// Issue #1436 — once a rebuild has published its segments, a failure
    /// deleting the replaced segments' files must not keep the field's old
    /// option and analyzer: a document added afterwards is indexed under the
    /// new option, and a query parsed with the new analyzer matches the
    /// rebuilt postings.
    #[test]
    fn rebuild_cleanup_failure_still_switches_option_and_analyzer() {
        use crate::analysis::analyzer::per_field::PerFieldAnalyzer;
        use crate::analysis::analyzer::simple::SimpleAnalyzer;
        use crate::analysis::analyzer::standard::StandardAnalyzer;
        use crate::analysis::tokenizer::whitespace::WhitespaceTokenizer;
        use crate::lexical::core::field::{FieldOption, TextOption};

        let storage = Arc::new(FailOnceStorage::new());
        let config = LexicalIndexConfig::builder()
            .analyzer(Arc::new(PerFieldAnalyzer::new(Arc::new(
                StandardAnalyzer::new().unwrap(),
            ))))
            .add_field(
                "title",
                FieldOption::Text(TextOption::default().term_vectors(false)),
            )
            .build();
        let store = LexicalStore::new(storage.clone(), config).unwrap();
        let doc = |title: &str| Document::builder().add_text("title", title).build();
        store.upsert_document(1, doc("Rust Programming")).unwrap();
        store.commit().unwrap();

        // The new analyzer keeps case and the new option stores positions;
        // the old ones lowercase and do not.
        let analyzer: Arc<dyn Analyzer> =
            Arc::new(SimpleAnalyzer::new(Arc::new(WhitespaceTokenizer::new())));
        *storage.fail_delete.lock() = Some("segment_");
        let rebuilt = store.rebuild_field(
            "title",
            FieldOption::Text(TextOption::default().term_vectors(true)),
            Some(analyzer),
        );
        assert!(
            storage.fail_delete.lock().is_none(),
            "the cleanup must hit the injected failure"
        );

        store.upsert_document(2, doc("Quick Brown Fox")).unwrap();
        store.commit().unwrap();

        let parser = store.query_parser().unwrap();
        let hits = |query: &str| -> Vec<u64> {
            let query = parser.parse(query).unwrap();
            let results = store.search(LexicalSearchRequest::new(query)).unwrap();
            results.hits.iter().map(|hit| hit.doc_id).collect()
        };
        assert_eq!(
            hits("title:Rust"),
            vec![1],
            "the query must be parsed with the new analyzer, which keeps case"
        );
        assert_eq!(
            hits("title:\"Quick Brown\""),
            vec![2],
            "a document added after the rebuild must be indexed with positions"
        );
        assert!(
            rebuilt.is_ok(),
            "a cleanup failure after publishing is not an error: {rebuilt:?}"
        );
    }

    /// Issue #1542 — a rebuild whose `segments.json` sync fails after the
    /// rename has published the rebuilt postings, so it switches the
    /// field's option and analyzer like any rebuild that published, and
    /// keeps the replaced segments' files. A reopen reads the published
    /// manifest under the new option and analyzer; after a crash that
    /// brings back the previous manifest, a reopen under the old ones reads
    /// the replaced segments.
    #[test]
    fn rebuild_with_a_failed_manifest_sync_switches_option_and_analyzer() {
        use crate::analysis::analyzer::per_field::PerFieldAnalyzer;
        use crate::analysis::analyzer::simple::SimpleAnalyzer;
        use crate::analysis::analyzer::standard::StandardAnalyzer;
        use crate::analysis::tokenizer::whitespace::WhitespaceTokenizer;
        use crate::lexical::core::field::{FieldOption, TextOption};
        use crate::storage::manifest::test_support::{FailSyncAfterRename, read_file, write_file};
        use std::sync::atomic::Ordering;

        // The old analyzer lowercases; the new one keeps case.
        let config = |rebuilt: bool| {
            let analyzer = Arc::new(PerFieldAnalyzer::new(Arc::new(
                StandardAnalyzer::new().unwrap(),
            )));
            if rebuilt {
                analyzer.add_analyzer(
                    "title",
                    Arc::new(SimpleAnalyzer::new(Arc::new(WhitespaceTokenizer::new()))),
                );
            }
            LexicalIndexConfig::builder()
                .analyzer(analyzer)
                .add_field(
                    "title",
                    FieldOption::Text(TextOption::default().term_vectors(rebuilt)),
                )
                .build()
        };
        let hits = |store: &LexicalStore, query: &str| -> Vec<u64> {
            let query = store.query_parser().unwrap().parse(query).unwrap();
            let results = store.search(LexicalSearchRequest::new(query)).unwrap();
            results.hits.iter().map(|hit| hit.doc_id).collect()
        };
        for crash in [false, true] {
            let inner: Arc<dyn Storage> =
                Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let failing = Arc::new(FailSyncAfterRename::new(inner.clone(), "segments.json"));
            let store = LexicalStore::new(failing.clone(), config(false)).unwrap();
            let doc = Document::builder()
                .add_text("title", "Rust Programming")
                .build();
            store.upsert_document(1, doc).unwrap();
            store.commit().unwrap();
            let replaced: Vec<String> = inner
                .list_files()
                .unwrap()
                .into_iter()
                .filter(|file| file.starts_with("segment_"))
                .collect();
            assert!(!replaced.is_empty(), "crash: {crash}");
            let previous_manifest = read_file(inner.as_ref(), "segments.json");

            failing.armed.store(true, Ordering::SeqCst);
            let rebuilt = store.rebuild_field(
                "title",
                FieldOption::Text(TextOption::default().term_vectors(true)),
                Some(Arc::new(SimpleAnalyzer::new(Arc::new(
                    WhitespaceTokenizer::new(),
                )))),
            );
            failing.armed.store(false, Ordering::SeqCst);
            assert_eq!(failing.failures.load(Ordering::SeqCst), 1, "crash: {crash}");
            assert!(
                rebuilt.is_ok(),
                "crash: {crash}: a failed sync after publishing is not an error: {rebuilt:?}"
            );
            assert_eq!(
                hits(&store, "title:Rust"),
                vec![1],
                "crash: {crash}: the query must be parsed with the new analyzer"
            );
            for file in &replaced {
                assert!(
                    inner.file_exists(file),
                    "crash: {crash}: {file} must stay until the next open"
                );
            }
            drop(store);

            if crash {
                write_file(inner.as_ref(), "segments.json", &previous_manifest);
            }
            let reopened = LexicalStore::new(inner.clone(), config(!crash)).unwrap();
            let query = if crash { "title:rust" } else { "title:Rust" };
            assert_eq!(hits(&reopened, query), vec![1], "crash: {crash}");
        }
    }

    /// Issue #1680: a search that runs while `optimize` merges the segments
    /// of the searcher it uses finds every document, instead of nothing or
    /// an error from the replaced segments' deleted files. The search's
    /// searcher is their last reader: dropping it deletes nothing, and the
    /// next commit deletes them (Issue #1848).
    ///
    /// The commits leave no cached searcher, so the search builds one,
    /// loading nothing yet. A hook, once the search holds it, runs the
    /// optimize on another thread and waits until the merge has published
    /// and retired the replaced segments, and the optimize has finished:
    /// it does not wait for the search (Issue #1842).
    #[test]
    fn a_search_during_an_optimize_reads_the_segments_its_searcher_was_built_over() {
        use std::cell::RefCell;
        use std::rc::Rc;
        use std::sync::mpsc;
        use std::time::Duration;

        use crate::lexical::index::config::InvertedIndexConfig;
        use crate::lexical::index::inverted::segment_reader_cache::test_hooks as cache_hooks;

        let segment_ids = |storage: &dyn Storage| -> std::collections::BTreeSet<String> {
            storage
                .list_files()
                .unwrap()
                .into_iter()
                .filter(|file| file.starts_with("segment_") || file.starts_with("merged_"))
                .map(|file| file.split('.').next().unwrap_or_default().to_string())
                .collect()
        };
        let dir = TempDir::new().unwrap();
        let cases: [(&str, Arc<dyn Storage>, bool); 2] = [
            (
                "compound, file",
                Arc::new(FileStorage::new(dir.path(), FileStorageConfig::new(dir.path())).unwrap()),
                true,
            ),
            (
                "loose, memory",
                Arc::new(MemoryStorage::new(MemoryStorageConfig::default())),
                false,
            ),
        ];
        let mut failures = Vec::new();
        for (case, storage, use_compound) in cases {
            let config = LexicalIndexConfig::Inverted(InvertedIndexConfig {
                use_compound,
                ..Default::default()
            });
            let store = Arc::new(LexicalStore::new(storage.clone(), config).unwrap());
            for (id, word) in [(1, "alpha"), (2, "beta"), (3, "gamma")] {
                store
                    .upsert_document(id, create_test_document("t", &format!("{word} shared")))
                    .unwrap();
                store.commit().unwrap();
            }
            let sources = segment_ids(storage.as_ref());

            // What the optimize reported while the search held its searcher.
            let during_search = Rc::new(RefCell::new(Vec::new()));
            let merger = Rc::new(RefCell::new(None));
            {
                let store = Arc::clone(&store);
                let during_search = Rc::clone(&during_search);
                let merger = Rc::clone(&merger);
                test_hooks::set_in_search(move || {
                    let (events, received) = mpsc::channel();
                    let handle = std::thread::spawn(move || {
                        let merged = events.clone();
                        cache_hooks::set_after_merge(move || {
                            let _ = merged.send("merged".to_string());
                        });
                        let _ = events.send(match store.optimize() {
                            Ok(()) => "finished".to_string(),
                            Err(e) => format!("failed: {e}"),
                        });
                    });
                    // Until the optimize has finished or failed. An
                    // optimize that waited for the search would report
                    // only the merge, at the timeout.
                    while let Ok(event) = received.recv_timeout(Duration::from_secs(60)) {
                        let last = event != "merged";
                        during_search.borrow_mut().push(event);
                        if last {
                            break;
                        }
                    }
                    *merger.borrow_mut() = Some(handle);
                });
            }

            let query = || Box::new(TermQuery::new("body", "shared")) as Box<dyn Query>;
            let during = store.search(LexicalSearchRequest::new(query()).limit(10));
            let Some(handle) = merger.borrow_mut().take() else {
                failures.push(format!("{case}: the hook in the search did not run"));
                continue;
            };
            handle.join().unwrap();
            let events = std::mem::take(&mut *during_search.borrow_mut());

            let ids = |results: Result<LexicalSearchResults>| {
                results.map(|results| {
                    let mut ids: Vec<u64> = results.hits.iter().map(|hit| hit.doc_id).collect();
                    ids.sort_unstable();
                    ids
                })
            };
            match ids(during) {
                Ok(found) if found == [1, 2, 3] => {}
                other => failures.push(format!(
                    "{case}: the search during the optimize found {other:?}, expected [1, 2, 3]"
                )),
            }
            if events != ["merged", "finished"] {
                failures.push(format!(
                    "{case}: while the search held its searcher, the optimize reported \
                     {events:?}, expected it to merge and then finish"
                ));
            }
            let left = segment_ids(storage.as_ref());
            if !sources.is_subset(&left) || left.len() != sources.len() + 1 {
                failures.push(format!(
                    "{case}: segments {left:?} are left once the search has returned, \
                     expected the sources {sources:?} and the merged one"
                ));
            }
            store.commit().unwrap();
            let left = segment_ids(storage.as_ref());
            if left.len() != 1 || !left.is_disjoint(&sources) {
                failures.push(format!(
                    "{case}: segments {left:?} are left after the next commit, sources \
                     {sources:?}"
                ));
            }
            match ids(store.search(LexicalSearchRequest::new(query()).limit(10))) {
                Ok(found) if found == [1, 2, 3] => {}
                other => failures.push(format!(
                    "{case}: a search after the optimize found {other:?}, expected [1, 2, 3]"
                )),
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// The ids of the segments with files on `storage`.
    fn segment_stems(storage: &dyn Storage) -> std::collections::BTreeSet<String> {
        storage
            .list_files()
            .unwrap()
            .into_iter()
            .filter(|file| file.starts_with("segment_") || file.starts_with("merged_"))
            .map(|file| file.split('.').next().unwrap_or_default().to_string())
            .collect()
    }

    /// A store over `storage` whose index holds `body` as a text field and
    /// merges once it has more than 2 segments, all of them at once, with
    /// one segment for each of `words`.
    fn store_with_body_field(storage: Arc<dyn Storage>, words: &[&str]) -> LexicalStore {
        use crate::lexical::core::field::{FieldOption, TextOption};
        use crate::lexical::index::config::InvertedIndexConfig;

        let mut config = InvertedIndexConfig {
            max_segments: 2,
            merge_factor: 10,
            ..Default::default()
        };
        config
            .fields
            .insert("body".to_string(), FieldOption::Text(TextOption::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::Inverted(config)).unwrap();
        for (id, word) in (1..).zip(words) {
            store
                .upsert_document(id, create_test_document("t", &format!("{word} shared")))
                .unwrap();
            store.commit().unwrap();
        }
        store
    }

    /// Issue #1848: a segment only the store's cached searcher still read is
    /// gone when the call that replaced it returns. Dropping that searcher,
    /// its last reader, deletes nothing; the store then deletes the released
    /// segments under its writer lock. Each case caches a searcher with a
    /// search before the call.
    #[test]
    fn a_writer_side_call_deletes_the_segments_only_the_cached_searcher_read() {
        use crate::lexical::core::field::{FieldOption, TextOption};

        type Call = fn(&LexicalStore);
        let calls: [(&str, Call); 4] = [
            ("optimize", |store| store.optimize().unwrap()),
            ("a commit that merges", |store| {
                store
                    .upsert_document(9, create_test_document("t", "delta shared"))
                    .unwrap();
                store.commit().unwrap();
            }),
            ("rebuild_field", |store| {
                store
                    .rebuild_field("body", FieldOption::Text(TextOption::default()), None)
                    .unwrap();
            }),
            ("delete_field", |store| store.delete_field("body").unwrap()),
        ];
        let mut failures = Vec::new();
        for (call, run) in calls {
            let storage: Arc<dyn Storage> =
                Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let store = store_with_body_field(storage.clone(), &["alpha", "beta"]);
            let sources = segment_stems(storage.as_ref());
            let query = Box::new(TermQuery::new("body", "shared")) as Box<dyn Query>;
            store
                .search(LexicalSearchRequest::new(query).limit(10))
                .unwrap();
            assert!(
                store.has_cached_searcher(),
                "{call}: the search cached a searcher"
            );

            run(&store);
            let left = segment_stems(storage.as_ref());
            if !left.is_disjoint(&sources) {
                failures.push(format!(
                    "{call}: sources of {sources:?} are left after the call: {left:?}"
                ));
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// Issue #1848: a store dropped while segments a merge replaced are
    /// released and not deleted yet leaves their files, and a store opened
    /// again over the same storage removes them.
    #[test]
    fn released_segments_left_by_a_dropped_store_are_swept_when_it_is_opened_again() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = store_with_body_field(storage.clone(), &["alpha", "beta"]);
        let sources = segment_stems(storage.as_ref());
        let reader = store.reader_for_tests().unwrap();
        store.optimize().unwrap();
        drop(reader);
        let left = segment_stems(storage.as_ref());
        assert!(
            sources.is_subset(&left),
            "{left:?} lost a source of {sources:?} before the reopen"
        );
        drop(store);

        let _reopened = store_with_body_field(storage.clone(), &[]);
        let left = segment_stems(storage.as_ref());
        assert_eq!(left.len(), 1, "{left:?}");
        assert!(
            left.is_disjoint(&sources),
            "{left:?} still holds a source of {sources:?}"
        );
    }

    /// Issues #1492 and #2053: a document that cannot be analyzed does not
    /// flush the writer's full buffer, and the next one that can does.
    #[test]
    fn a_rejected_document_flushes_nothing() {
        use crate::lexical::core::field::{FieldOption, IntegerOption};

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = LexicalIndexConfig::builder()
            .add_field("n", FieldOption::Integer(IntegerOption::default()))
            .max_buffered_docs(2)
            .build();
        let store = LexicalStore::new(storage.clone(), config).unwrap();
        let prepare = |value: DataValue| store.prepare_upsert(&mut [("n", &value)].into_iter());
        for id in 0..2 {
            let prepared = prepare(DataValue::Int64(id as i64)).unwrap();
            store.apply_prepared_upsert(id, prepared).unwrap();
        }
        let files = || storage.list_files().unwrap().len();
        let before = files();
        assert!(prepare(DataValue::Text("seven".into())).is_err());
        assert_eq!(files(), before, "the buffer was flushed");
        prepare(DataValue::Int64(7)).unwrap();
        // The buffer is full, and written on a thread of its own.
        let started = std::time::Instant::now();
        while files() == before {
            assert!(started.elapsed().as_secs() < 30, "no flush");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Issue #1842: a search started on a thread that is already inside a
    /// search of the store returns while a commit waits for the searcher
    /// cache. A rayon worker starts one when, waiting inside a search, as for
    /// the parallel clauses of a Boolean query, it steals another search. A search that held
    /// the cache's read lock while it ran made the nested search's read
    /// lock wait behind the commit's write lock, which waited for the
    /// outer search: a deadlock.
    ///
    /// The searches and the commit run on detached threads, so that a
    /// deadlock fails the test at the timeout instead of hanging it.
    #[test]
    fn a_search_inside_a_search_returns_while_a_commit_waits_for_the_searcher_cache() {
        use std::cell::RefCell;
        use std::rc::Rc;
        use std::sync::mpsc;
        use std::time::{Duration, Instant};

        fn shared_ids(store: &LexicalStore) -> Result<Vec<u64>> {
            let query = Box::new(TermQuery::new("body", "shared")) as Box<dyn Query>;
            let results = store.search(LexicalSearchRequest::new(query).limit(10))?;
            let mut ids: Vec<u64> = results.hits.iter().map(|hit| hit.doc_id).collect();
            ids.sort_unstable();
            Ok(ids)
        }

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = Arc::new(LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap());
        store
            .upsert_document(1, create_test_document("t", "alpha shared"))
            .unwrap();
        store.commit().unwrap();
        store
            .upsert_document(2, create_test_document("t", "beta shared"))
            .unwrap();

        let (searched, searches) = mpsc::channel();
        let (committed, commits) = mpsc::channel();
        {
            let store = Arc::clone(&store);
            std::thread::spawn(move || {
                let nested = Rc::new(RefCell::new(None));
                {
                    let store = Arc::clone(&store);
                    let nested = Rc::clone(&nested);
                    test_hooks::set_in_search(move || {
                        let commit = {
                            let store = Arc::clone(&store);
                            std::thread::spawn(move || {
                                let _ = committed.send(store.commit());
                            })
                        };
                        // Until the commit has finished, or holds or waits
                        // for the cache's write lock: `parking_lot` sets
                        // its writer bit before it waits for the readers,
                        // and refuses a read lock while it is set.
                        let deadline = Instant::now() + Duration::from_secs(10);
                        while !commit.is_finished()
                            && store.searcher_cache.try_read().is_some()
                            && Instant::now() < deadline
                        {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        *nested.borrow_mut() = Some(shared_ids(&store));
                    });
                }
                let outer = shared_ids(&store);
                let nested = nested.borrow_mut().take();
                let _ = searched.send((outer, nested));
            });
        }

        let Ok((outer, nested)) = searches.recv_timeout(Duration::from_secs(30)) else {
            panic!(
                "a search inside a search did not return while a commit waited for the \
                 searcher cache"
            );
        };
        assert_eq!(
            outer.unwrap(),
            [1],
            "the outer search, built before the commit"
        );
        let nested = nested.expect("the hook in the search ran");
        assert_eq!(
            nested.unwrap(),
            [1, 2],
            "the nested search, after the commit"
        );
        commits
            .recv_timeout(Duration::from_secs(30))
            .expect("the commit returned")
            .unwrap();
    }

    /// #1016 — a document written before the writer's automatic
    /// flush must still resolve by `_id` before commit.
    ///
    /// The flush empties the in-memory buffer, which used to be the only
    /// thing the NRT lookup searched, so the document silently stopped
    /// being findable — which is what made `get` return nothing and
    /// `delete` do nothing for it.
    #[test]
    fn doc_written_before_auto_flush_still_resolves_by_id() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();

        // Past `max_buffered_docs` (10_000) so the writer auto-flushes.
        //
        // Resolve before every write, exactly as the ingest path does —
        // `Engine::index_internal` runs `find_doc_ids_by_term` on every put
        // to find the previous versions. That warms the searcher cache well
        // before the flush, which is the state the
        // bug actually occurs in; a test that only resolves at the end gets
        // a cold cache and a freshly built searcher, and would pass without
        // the fix.
        let total = 10_050u64;
        for i in 0..total {
            let id = format!("id{i:06}");
            let _ = store.find_doc_ids_by_term("_id", &id).unwrap();
            let doc = Document::builder()
                .add_text("_id", &id)
                .add_text("body", "alpha")
                .build();
            store.upsert_document(i + 1, doc).unwrap();
        }

        // No commit at any point.
        let buffered = store.find_doc_ids_by_term("_id", "id010040").unwrap();
        assert_eq!(buffered.len(), 1, "a buffered doc must resolve");

        let flushed = store.find_doc_ids_by_term("_id", "id000000").unwrap();
        assert_eq!(
            flushed,
            vec![1u64],
            "a doc written before the automatic flush must still resolve"
        );
    }

    /// #1016 — after an automatic flush, `_id` resolution must still
    /// surface the flushed copy so a later upsert can supersede it.
    ///
    /// This is the mechanism behind the duplicate-document symptom.
    /// `Engine::index_internal` implements upsert as "resolve the `_id` to
    /// its existing internal ids, delete those, then write the new
    /// version" (engine.rs:1065). When resolution silently returned
    /// nothing, step one found no old version, nothing was deleted, and
    /// the batch ended with two live copies of the same `_id`.
    ///
    /// `docs/src/laurus/deletions.md` states that "upsert deduplication
    /// within an uncommitted batch is handled separately and is always
    /// correct"; this pins that sentence.
    #[test]
    fn upsert_across_auto_flush_supersedes_the_flushed_version() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();

        // Resolve before every write, warming the searcher cache the way
        // the real ingest path does (see the sibling test).
        for i in 0..10_050u64 {
            let id = format!("id{i:06}");
            let _ = store.find_doc_ids_by_term("_id", &id).unwrap();
            let doc = Document::builder()
                .add_text("_id", &id)
                .add_text("body", "alpha")
                .build();
            store.upsert_document(i + 1, doc).unwrap();
        }

        // Step 1 of the engine's upsert: resolve the existing copies. This
        // is what used to come back empty.
        let existing = store.find_doc_ids_by_term("_id", "id000000").unwrap();
        assert_eq!(
            existing,
            vec![1u64],
            "the flushed copy must be visible to the upsert that supersedes it"
        );

        // Steps 2 and 3: delete what was found, then write the new version
        // under a fresh internal id.
        for doc_id in &existing {
            store.delete_document_by_internal_id(*doc_id).unwrap();
        }
        let replacement = Document::builder()
            .add_text("_id", "id000000")
            .add_text("body", "beta")
            .build();
        store.upsert_document(90_001, replacement).unwrap();

        let after = store.find_doc_ids_by_term("_id", "id000000").unwrap();
        assert_eq!(
            after,
            vec![90_001u64],
            "only the new version may remain — no duplicate"
        );
    }

    #[test]
    fn test_search_engine_creation() {
        let temp_dir = TempDir::new().unwrap();
        let config = LexicalIndexConfig::default();
        let storage = Arc::new(
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap(),
        );
        let engine = LexicalStore::new(storage, config).unwrap();

        assert!(!engine.is_closed());
    }

    #[test]
    fn test_search_engine_in_memory() {
        let config = LexicalIndexConfig::default();
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let engine = LexicalStore::new(storage, config).unwrap();

        // Add some documents
        let docs = vec![
            create_test_document("Test Document 1", "Content of test document 1"),
            create_test_document("Test Document 2", "Content of test document 2"),
        ];
        for (i, doc) in docs.into_iter().enumerate() {
            engine.upsert_document((i + 1) as u64, doc).unwrap();
        }
        engine.commit().unwrap();

        // Search for documents
        let query = Box::new(TermQuery::new("title", "Test")) as Box<dyn Query>;
        let request = LexicalSearchRequest::new(query);
        let _results = engine.search(request).unwrap();

        assert!(!engine.is_closed());
    }

    #[test]
    fn test_search_engine_open() {
        let temp_dir = TempDir::new().unwrap();
        let config = LexicalIndexConfig::default();

        // Create engine
        let storage = Arc::new(
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap(),
        );
        let engine = LexicalStore::new(storage, config.clone()).unwrap();
        engine.close().unwrap();

        // Open engine
        let storage = Arc::new(
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap(),
        );
        let engine = LexicalStore::new(storage, config).unwrap();

        assert!(!engine.is_closed());
    }

    #[test]
    fn test_upsert_document() {
        let temp_dir = TempDir::new().unwrap();
        let config = LexicalIndexConfig::default();

        let storage = Arc::new(
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap(),
        );
        let engine = LexicalStore::new(storage, config).unwrap();

        let doc = create_test_document("Hello World", "This is a test document");
        engine.upsert_document(1, doc).unwrap();
        engine.commit().unwrap();

        let _stats = engine.stats().unwrap();
    }

    #[test]
    fn test_upsert_multiple_documents() {
        let temp_dir = TempDir::new().unwrap();
        let config = LexicalIndexConfig::default();

        let storage = Arc::new(
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap(),
        );
        let engine = LexicalStore::new(storage, config).unwrap();

        let docs = vec![
            create_test_document("First Document", "Content of first document"),
            create_test_document("Second Document", "Content of second document"),
            create_test_document("Third Document", "Content of third document"),
        ];

        for (i, doc) in docs.into_iter().enumerate() {
            engine.upsert_document((i + 1) as u64, doc).unwrap();
        }
        engine.commit().unwrap();

        let _stats = engine.stats().unwrap();
    }

    #[test]
    fn test_search_empty_index() {
        let temp_dir = TempDir::new().unwrap();
        let config = LexicalIndexConfig::default();

        let storage = Arc::new(
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap(),
        );
        let engine = LexicalStore::new(storage, config).unwrap();

        let query = Box::new(TermQuery::new("title", "hello")) as Box<dyn Query>;
        let request = LexicalSearchRequest::new(query).track_total_hits(TrackTotalHits::Exact);
        let results = engine.search(request).unwrap();

        assert_eq!(results.hits.len(), 0);
        assert_eq!(results.total_hits.unwrap().value, 0);
        assert_eq!(results.max_score, 0.0);
    }

    #[test]
    fn test_search_with_documents() {
        let temp_dir = TempDir::new().unwrap();
        let config = LexicalIndexConfig::default();

        let storage = Arc::new(
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap(),
        );
        let engine = LexicalStore::new(storage, config).unwrap();

        // Add some documents
        let docs = vec![
            create_test_document("Hello World", "This is a test document"),
            create_test_document("Goodbye World", "This is another test document"),
        ];
        for (i, doc) in docs.into_iter().enumerate() {
            engine.upsert_document((i + 1) as u64, doc).unwrap();
        }
        engine.commit().unwrap();

        // Search for documents
        let query = Box::new(TermQuery::new("title", "Hello")) as Box<dyn Query>;
        let request = LexicalSearchRequest::new(query);
        let _results = engine.search(request).unwrap();
    }

    #[test]
    fn test_count_query() {
        let temp_dir = TempDir::new().unwrap();
        let config = LexicalIndexConfig::default();

        let storage = Arc::new(
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap(),
        );
        let engine = LexicalStore::new(storage, config).unwrap();

        let query = Box::new(TermQuery::new("title", "hello")) as Box<dyn Query>;
        let count = engine.count(LexicalSearchRequest::new(query)).unwrap();

        // Should return 0 for empty index
        assert_eq!(count, 0);
    }

    /// Helper: a `LexicalStore` over file storage with `titles` indexed (one
    /// document per title, internal id = index + 1), committed.
    fn store_with_titles(temp_dir: &TempDir, titles: &[&str]) -> LexicalStore {
        let storage = Arc::new(
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap(),
        );
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        for (i, title) in titles.iter().enumerate() {
            store
                .upsert_document(
                    (i + 1) as u64,
                    create_test_document(title, "shared body text"),
                )
                .unwrap();
        }
        store.commit().unwrap();
        store
    }

    fn term_count(store: &LexicalStore, field: &str, term: &str) -> u64 {
        let q = Box::new(TermQuery::new(field, term)) as Box<dyn Query>;
        store.count(LexicalSearchRequest::new(q)).unwrap()
    }

    /// Issue #610: `TermQuery::count` over an index with no deletions returns
    /// the term's document frequency (the O(1) fast path), matching the true
    /// number of matching documents.
    #[test]
    fn test_count_term_query_o1_no_deletions() {
        let temp_dir = TempDir::new().unwrap();
        // "world" appears in 3 titles, "hello" in 1.
        let store = store_with_titles(&temp_dir, &["Hello World", "Goodbye World", "Big World"]);
        assert_eq!(term_count(&store, "title", "world"), 3);
        assert_eq!(term_count(&store, "title", "hello"), 1);
    }

    /// Issue #610: with deletions present the fast path must NOT fire — the
    /// raw `doc_freq` still counts the deleted posting, so the count must come
    /// from the deletion-aware slow path. Deleting one of three "world"
    /// documents yields a count of 2, not 3.
    #[test]
    fn test_count_term_query_excludes_deleted() {
        let temp_dir = TempDir::new().unwrap();
        let store = store_with_titles(&temp_dir, &["Hello World", "Goodbye World", "Big World"]);
        assert_eq!(term_count(&store, "title", "world"), 3);

        store.delete_document_by_internal_id(2).unwrap();
        store.commit().unwrap();

        assert_eq!(
            term_count(&store, "title", "world"),
            2,
            "deleted document must not be counted"
        );
    }

    /// Issue #610: a non-`TermQuery` (here a Boolean AND) bypasses the fast
    /// path and is counted correctly by the slow path.
    #[test]
    fn test_count_boolean_query_falls_back() {
        use crate::lexical::query::boolean::BooleanQueryBuilder;

        let temp_dir = TempDir::new().unwrap();
        let store = store_with_titles(&temp_dir, &["Hello World", "Goodbye World", "Big World"]);

        // title:world AND title:hello → only "Hello World".
        let q = Box::new(
            BooleanQueryBuilder::new()
                .must(Box::new(TermQuery::new("title", "world")))
                .must(Box::new(TermQuery::new("title", "hello")))
                .build(),
        ) as Box<dyn Query>;
        let count = store.count(LexicalSearchRequest::new(q)).unwrap();
        assert_eq!(count, 1);
    }

    /// Issue #610: a positive `min_score` forces the scoring slow path (the
    /// fast path cannot honour a score threshold). An unreachable threshold
    /// yields zero; a zero threshold counts every match.
    #[test]
    fn test_count_with_min_score_falls_back() {
        let temp_dir = TempDir::new().unwrap();
        let store = store_with_titles(&temp_dir, &["Hello World", "Goodbye World", "Big World"]);

        let all = term_count(&store, "title", "world");
        assert_eq!(all, 3);

        let q = Box::new(TermQuery::new("title", "world")) as Box<dyn Query>;
        let thresholded = store
            .count(LexicalSearchRequest::new(q).min_score(f32::MAX))
            .unwrap();
        assert_eq!(thresholded, 0, "no document scores above f32::MAX");
    }

    /// Issue #610: a term absent from the index counts as zero (handled by the
    /// `is_empty` guard before the fast path).
    #[test]
    fn test_count_nonexistent_term() {
        let temp_dir = TempDir::new().unwrap();
        let store = store_with_titles(&temp_dir, &["Hello World"]);
        assert_eq!(term_count(&store, "title", "nonexistent"), 0);
    }

    /// Issue #1211: a segment with gaps in its id range reports its true live
    /// count once it has a deletion, and the count fast path does not return
    /// the deleted document. `optimize` merges {1,2,3} (2 deleted) and {4}
    /// into {1,3,4} over range 1..4; deleting 3 then made the range width
    /// minus the deletions (3) equal `max_doc`, so the fast path answered
    /// from `doc_freq`, which still counts doc 3.
    #[test]
    fn a_gapped_segment_counts_its_live_documents() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        for id in 1..=3u64 {
            store
                .upsert_document(id, create_test_document("world", "body"))
                .unwrap();
        }
        store.commit().unwrap();
        store
            .upsert_document(4, create_test_document("world", "body"))
            .unwrap();
        store.commit().unwrap();
        store.delete_document_by_internal_id(2).unwrap();
        store.commit().unwrap();
        store.optimize().unwrap();
        store.delete_document_by_internal_id(3).unwrap();
        store.commit().unwrap();

        assert_eq!(store.reader_for_tests().unwrap().doc_count(), 2);
        assert_eq!(term_count(&store, "title", "world"), 2);
    }

    /// Issue #1211: when a segment's membership is unknown (no `.ids` and no
    /// `.norms`, as before #555), its live count is an upper bound that never
    /// under-counts — and the count fast path does not take that bound for
    /// "no deletions". Segment {1, 3} with 3 deleted: the bound is 2 (it
    /// cannot tell whether the bit is on a held id), which equals `max_doc`.
    #[test]
    fn unknown_membership_bounds_the_live_count_and_skips_the_fast_path() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config =
            LexicalIndexConfig::Inverted(crate::lexical::index::config::InvertedIndexConfig {
                use_compound: false,
                ..Default::default()
            });
        let store = LexicalStore::new(storage.clone(), config).unwrap();
        for id in [1u64, 3] {
            store
                .upsert_document(id, create_test_document("world", "body"))
                .unwrap();
        }
        store.commit().unwrap();
        store.delete_document_by_internal_id(3).unwrap();
        store.commit().unwrap();
        for file in storage.list_files().unwrap() {
            if file.ends_with(".ids") || file.ends_with(".norms") {
                storage.delete_file(&file).unwrap();
            }
        }
        store.refresh().unwrap();

        let live = store.reader_for_tests().unwrap().doc_count();
        assert!(live >= 1, "the bound must not under-count: {live}");
        assert_eq!(term_count(&store, "title", "world"), 1);
    }

    fn must_not_alpha() -> Box<dyn Query> {
        Box::new(
            crate::lexical::query::BooleanQueryBuilder::new()
                .must_not(Box::new(TermQuery::new("title", "alpha")))
                .build(),
        )
    }

    /// Issue #1211: re-adding an id leaves the old copy's deletion bit in its
    /// segment, and that bit must not hide the live copy in the new segment.
    /// The MustNot-only universe and the numeric-range BKD filter both OR'd
    /// every segment's bits, so both counts came back 0.
    #[test]
    fn a_re_added_id_is_not_hidden_by_its_old_copy() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        let doc = |title: &str| {
            Document::builder()
                .add_text("title", title)
                .add_integer("n", 5)
                .build()
        };
        store.upsert_document(1, doc("bravo")).unwrap();
        store.commit().unwrap();
        store.upsert_document(1, doc("bravo2")).unwrap();
        store.commit().unwrap();

        assert_eq!(
            store
                .count(LexicalSearchRequest::new(must_not_alpha()))
                .unwrap(),
            1
        );
        let range = Box::new(crate::lexical::query::NumericRangeQuery::i64_range(
            "n",
            Some(0),
            Some(10),
        )) as Box<dyn Query>;
        assert_eq!(store.count(LexicalSearchRequest::new(range)).unwrap(), 1);
        assert!(!store.reader_for_tests().unwrap().is_deleted(1));
    }

    /// Issue #1211: under the per-segment fanout, an empty segment (a merge
    /// whose every source document was deleted) lists no ids, and the
    /// MustNot-only universe fell back to `0..global_max_doc`, returning ids
    /// no segment holds.
    #[test]
    fn a_must_not_only_search_returns_no_phantom_ids() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        for batch in [[1u64, 2], [3, 4]] {
            for id in batch {
                store
                    .upsert_document(id, create_test_document("bravo", "body"))
                    .unwrap();
            }
            store.commit().unwrap();
        }
        for id in 1..=4 {
            store.delete_document_by_internal_id(id).unwrap();
        }
        store.commit().unwrap();
        store.optimize().unwrap();
        for id in [5u64, 6] {
            store
                .upsert_document(id, create_test_document("bravo", "body"))
                .unwrap();
        }
        store.commit().unwrap();

        let mut ids: Vec<u64> = store
            .search(LexicalSearchRequest::new(must_not_alpha()).limit(100))
            .unwrap()
            .hits
            .iter()
            .map(|hit| hit.doc_id)
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![5, 6]);
    }

    /// Issue #1211: a doc-id set that disagrees with its segment is not
    /// trusted — the universe then comes from the stored documents rather
    /// than from a set that lists an id the segment never held.
    #[test]
    fn an_untrusted_doc_id_set_adds_no_phantom_ids() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config =
            LexicalIndexConfig::Inverted(crate::lexical::index::config::InvertedIndexConfig {
                use_compound: false,
                ..Default::default()
            });
        let store = LexicalStore::new(storage.clone(), config).unwrap();
        for id in [1u64, 10] {
            store
                .upsert_document(id, create_test_document("bravo", "body"))
                .unwrap();
        }
        store.commit().unwrap();
        store.delete_document_by_internal_id(10).unwrap();
        store.commit().unwrap();
        let ids_part = storage
            .list_files()
            .unwrap()
            .into_iter()
            .find(|f| f.ends_with(".ids"))
            .unwrap();
        crate::lexical::index::structures::doc_id_set::write_doc_id_set(
            storage.create_output(&ids_part).unwrap(),
            &[1, 5],
        )
        .unwrap();
        store.refresh().unwrap();

        assert_eq!(
            store
                .count(LexicalSearchRequest::new(must_not_alpha()))
                .unwrap(),
            1
        );
    }

    #[test]
    fn test_engine_refresh() {
        let temp_dir = TempDir::new().unwrap();
        let config = LexicalIndexConfig::default();

        let storage = Arc::new(
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap(),
        );
        let engine = LexicalStore::new(storage, config).unwrap();

        // Add a document
        let doc = create_test_document("Test Document", "Test content");
        engine.upsert_document(1, doc).unwrap();
        engine.commit().unwrap();

        // Refresh should not fail
        engine.refresh().unwrap();

        // Search should still work
        let query = Box::new(TermQuery::new("title", "Test")) as Box<dyn Query>;
        let request = LexicalSearchRequest::new(query);
        let _results = engine.search(request).unwrap();
    }

    #[test]
    fn test_engine_stats() {
        let temp_dir = TempDir::new().unwrap();
        let config = LexicalIndexConfig::default();

        let storage = Arc::new(
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap(),
        );
        let engine = LexicalStore::new(storage, config).unwrap();

        let stats = engine.stats().unwrap();
        assert!(stats.last_modified > 0);
    }

    #[test]
    fn test_engine_close() {
        let temp_dir = TempDir::new().unwrap();
        let config = LexicalIndexConfig::default();

        let storage = Arc::new(
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap(),
        );
        let engine = LexicalStore::new(storage, config).unwrap();

        assert!(!engine.is_closed());

        engine.close().unwrap();

        assert!(engine.is_closed());
    }

    #[test]
    fn test_search_request_configuration() {
        let temp_dir = TempDir::new().unwrap();
        let config = LexicalIndexConfig::default();

        let storage = Arc::new(
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap(),
        );
        let engine = LexicalStore::new(storage, config).unwrap();

        let query = Box::new(TermQuery::new("title", "hello")) as Box<dyn Query>;
        let request = LexicalSearchRequest::new(query)
            .limit(5)
            .min_score(0.5)
            .load_documents(false)
            .track_total_hits(TrackTotalHits::Exact);

        let results = engine.search(request).unwrap();

        assert_eq!(results.hits.len(), 0);
        assert_eq!(results.total_hits.unwrap().value, 0);
    }

    #[test]
    fn test_search_with_query_parser() {
        let temp_dir = TempDir::new().unwrap();
        let config = LexicalIndexConfig::default();

        let storage = Arc::new(
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap(),
        );
        let engine = LexicalStore::new(storage, config).unwrap();

        // Add some documents with lowercase titles for testing
        let docs = vec![
            create_test_document("hello world", "This is a test document"),
            create_test_document("goodbye world", "This is another test document"),
        ];
        for (i, doc) in docs.into_iter().enumerate() {
            engine.upsert_document((i + 1) as u64, doc).unwrap();
        }
        engine.commit().unwrap();

        // Search with QueryParser (Lucene style)
        use crate::lexical::query::parser::LexicalQueryParser;
        let parser = LexicalQueryParser::with_standard_analyzer()
            .unwrap()
            .with_default_field("title");

        // QueryParser analyzes "Hello" to "hello" before creating TermQuery
        let query = parser.parse("Hello").unwrap();
        let results = engine
            .search(LexicalSearchRequest::new(query).track_total_hits(TrackTotalHits::Exact))
            .unwrap();

        // Should find the document
        assert_eq!(results.hits.len(), 1);
        assert_eq!(results.total_hits.unwrap().value, 1);
    }

    #[test]
    fn test_search_field_with_string() {
        let temp_dir = TempDir::new().unwrap();
        let config = LexicalIndexConfig::default();

        let storage = Arc::new(
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap(),
        );
        let engine = LexicalStore::new(storage, config).unwrap();

        // Search specific field
        use crate::analysis::analyzer::standard::StandardAnalyzer;
        use crate::lexical::query::parser::LexicalQueryParser;
        let analyzer = Arc::new(StandardAnalyzer::new().unwrap());
        let parser = LexicalQueryParser::new(analyzer);
        let query = parser.parse_field("title", "hello world").unwrap();
        let results = engine.search(LexicalSearchRequest::new(query)).unwrap();

        // Should not find anything (empty index)
        assert_eq!(results.hits.len(), 0);
    }

    #[test]
    fn test_find_doc_ids_by_term() {
        let temp_dir = TempDir::new().unwrap();
        let config = LexicalIndexConfig::default();
        let storage = Arc::new(
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap(),
        );
        let engine = LexicalStore::new(storage, config).unwrap();

        // Index document with external ID
        let doc = Document::builder()
            .add_text("title", "Test Doc")
            .add_text("_id", "ext_1")
            .build();
        engine.upsert_document(1, doc).unwrap();
        engine.commit().unwrap();

        // Verify find_doc_ids_by_term
        let found_ids = engine.find_doc_ids_by_term("_id", "ext_1").unwrap();
        assert_eq!(found_ids, vec![1]);

        // Non-existent
        let not_found = engine.find_doc_ids_by_term("_id", "ext_999").unwrap();
        assert!(not_found.is_empty());
    }

    /// Issue #1297: a segment whose doc-id range spans a document it does
    /// not hold does not answer for it, so the segment that holds it does.
    #[test]
    fn doc_values_batch_skips_a_segment_that_only_spans_the_id() {
        use crate::lexical::search::searcher::DocValueLookup;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        let doc = |parent: &str| Document::builder().add_text("parent", parent).build();
        // The first segment holds 1 and 3, so its range [1, 3] spans 2.
        store.upsert_document(1, doc("x")).unwrap();
        store.upsert_document(3, doc("z")).unwrap();
        store.commit().unwrap();
        store.upsert_document(2, doc("y")).unwrap();
        store.commit().unwrap();

        assert_eq!(
            store.doc_values_batch("parent", &[2, 1, 3]).unwrap(),
            vec![
                DocValueLookup::Value(crate::data::DataValue::Text("y".into())),
                DocValueLookup::Value(crate::data::DataValue::Text("x".into())),
                DocValueLookup::Value(crate::data::DataValue::Text("z".into())),
            ]
        );
    }

    /// Issue #1494 — `update_field_option` commits and drops the cached
    /// writer, so it must drop the cached searcher too: one built while a
    /// document was still in the writer would hide that document from the
    /// `_id` lookup once the writer is gone.
    #[test]
    fn update_field_option_keeps_a_buffered_document_resolvable() {
        use crate::lexical::core::field::{FieldOption, TextOption};

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = LexicalIndexConfig::builder()
            .add_field("title", FieldOption::Text(TextOption::default()))
            .build();
        let store = LexicalStore::new(storage, config).unwrap();
        store.upsert_document(1, id_doc("ida")).unwrap();
        // Resolved from the writer; the lookup also caches a searcher, which
        // sees no segment yet.
        assert_eq!(store.find_doc_ids_by_term("_id", "ida").unwrap(), vec![1]);

        store
            .update_field_option(
                "title",
                FieldOption::Text(TextOption::default().stored(false)),
            )
            .unwrap();

        assert_eq!(store.find_doc_ids_by_term("_id", "ida").unwrap(), vec![1]);
    }

    /// Issue #1546 — `delete_field` discards the field's data from every
    /// segment (its doc values, its BKD points and its stored value), so a
    /// field added again under the same name starts empty. The other
    /// fields keep theirs.
    #[test]
    fn delete_field_discards_the_field_from_every_segment() {
        use crate::lexical::core::field::{FieldOption, IntegerOption};
        use crate::lexical::query::range::NumericRangeQuery;
        use crate::lexical::search::searcher::DocValueLookup;

        let integer = || FieldOption::Integer(IntegerOption::default());
        let storage = Arc::new(FailOnceStorage::new());
        let config = LexicalIndexConfig::builder()
            .add_field("title", title_option())
            .add_field("n", integer())
            .build();
        let store = LexicalStore::new(storage, config).unwrap();
        let doc = |id: &str, n: i64| {
            Document::builder()
                .add_text("_id", id)
                .add_text("title", "rust programming")
                .add_field("n", DataValue::Int64(n))
                .build()
        };
        // One segment per commit.
        store.upsert_document(1, doc("ida", 10)).unwrap();
        store.commit().unwrap();
        store.upsert_document(2, doc("idb", 20)).unwrap();
        store.commit().unwrap();
        let n_range = || -> Box<dyn Query> {
            Box::new(NumericRangeQuery::i64_range("n", Some(0), Some(100)))
        };
        assert_eq!(
            store
                .search(LexicalSearchRequest::new(n_range()))
                .unwrap()
                .hits
                .len(),
            2
        );
        assert!(
            store
                .doc_values_batch("n", &[1, 2])
                .unwrap()
                .iter()
                .all(|v| matches!(v, DocValueLookup::Value(_)))
        );

        store.delete_field("n").unwrap();
        store.add_field("n", integer(), None).unwrap();

        let mut kept = Vec::new();
        let doc_values = store.doc_values_batch("n", &[1, 2]).unwrap();
        if doc_values
            .iter()
            .any(|v| matches!(v, DocValueLookup::Value(_)))
        {
            kept.push(format!("doc values: {doc_values:?}"));
        }
        let in_range = store
            .search(LexicalSearchRequest::new(n_range()))
            .unwrap()
            .hits
            .len();
        if in_range != 0 {
            kept.push(format!("BKD points: {in_range} documents in range"));
        }
        let request =
            LexicalSearchRequest::new(Box::new(TermQuery::new("title", "rust")) as Box<dyn Query>)
                .load_documents(true);
        let hits = store.search(request).unwrap().hits;
        if hits.len() != 2 {
            kept.push(format!("the title finds {} documents, not 2", hits.len()));
        }
        if hits
            .iter()
            .any(|hit| hit.document.as_ref().is_some_and(|doc| doc.has_field("n")))
        {
            kept.push("the stored value".to_string());
        }
        assert!(kept.is_empty(), "left after delete_field: {kept:#?}");
    }

    /// Issue #1683 — `delete_field` discards a field's values without
    /// converting them: a rebuild converts each stored value to the field's
    /// new option and fails on one it cannot take, but a discard has no new
    /// option. Here the store holds an array in a single-valued text field,
    /// which a conversion to the field's option would reject. A store
    /// converts what it is given since Issue #1874, so the array is written
    /// while the field is multi-valued, and the store is opened again with
    /// it single-valued.
    #[test]
    fn delete_field_discards_values_the_field_option_would_not_take() {
        use crate::lexical::core::field::{FieldOption, TextOption};

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = |multi_valued| {
            LexicalIndexConfig::builder()
                .add_field("title", title_option())
                .add_field(
                    "n",
                    FieldOption::Text(TextOption {
                        multi_valued,
                        ..TextOption::default()
                    }),
                )
                .build()
        };
        let store = LexicalStore::new(storage.clone(), config(true)).unwrap();
        let document = Document::builder()
            .add_text("_id", "ida")
            .add_text("title", "rust programming")
            .add_field("n", DataValue::TextArray(vec!["x".into(), "y".into()]))
            .build();
        store.upsert_document(1, document).unwrap();
        store.commit().unwrap();
        drop(store);
        let store = LexicalStore::new(storage, config(false)).unwrap();

        store.delete_field("n").unwrap();

        let request =
            LexicalSearchRequest::new(Box::new(TermQuery::new("title", "rust")) as Box<dyn Query>)
                .load_documents(true);
        let hits = store.search(request).unwrap().hits;
        assert_eq!(hits.len(), 1);
        assert!(
            hits[0]
                .document
                .as_ref()
                .is_some_and(|doc| !doc.has_field("n")),
            "{:?}",
            hits[0].document
        );
    }

    /// Issue #1873 — `segments.json` records the option each field was
    /// written with. A rewrite publishes its field's new record with the
    /// rewritten segments; a change that rewrites nothing (a field added, a
    /// metadata-only change) is recorded by the next save.
    #[test]
    fn the_manifest_records_each_field_with_the_segments_it_publishes() {
        use crate::lexical::core::field::{FieldOption, IntegerOption, TextOption};
        use crate::lexical::index::inverted::segment_manifest;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let integer = |option: IntegerOption| FieldOption::Integer(option);
        let text = |option: TextOption| FieldOption::Text(option);
        let recorded = || -> std::collections::BTreeMap<String, FieldOption> {
            segment_manifest::load(storage.as_ref())
                .unwrap()
                .unwrap()
                .fields
                .unwrap()
        };
        let expect = |fields: &[(&str, FieldOption)]| -> std::collections::BTreeMap<_, _> {
            fields
                .iter()
                .map(|(name, option)| (name.to_string(), option.clone()))
                .collect()
        };
        let config = LexicalIndexConfig::builder()
            .add_field("n", integer(IntegerOption::default()))
            .add_field("title", text(TextOption::default()))
            .build();
        let store = LexicalStore::new(storage.clone(), config).unwrap();
        let mut fields = vec![
            ("n", integer(IntegerOption::default())),
            ("title", text(TextOption::default())),
        ];
        assert_eq!(recorded(), expect(&fields), "the created index");
        let doc = |id: &str| {
            Document::builder()
                .add_text("_id", id)
                .add_text("title", "rust")
                .add_field("n", DataValue::Int64(1))
                .build()
        };

        store
            .add_field("w", text(TextOption::default()), None)
            .unwrap();
        let not_stored = text(TextOption::default().stored(false));
        store
            .update_field_option("title", not_stored.clone())
            .unwrap();
        assert_eq!(recorded(), expect(&fields), "nothing was saved yet");
        store.upsert_document(1, doc("ida")).unwrap();
        store.commit().unwrap();
        fields.push(("w", text(TextOption::default())));
        fields[1].1 = not_stored;
        assert_eq!(recorded(), expect(&fields), "the commit saves both");

        let not_indexed = integer(IntegerOption::default().indexed(false));
        store.rebuild_field("n", not_indexed.clone(), None).unwrap();
        fields[0].1 = not_indexed;
        assert_eq!(recorded(), expect(&fields), "the rebuild publishes it");

        store
            .recreate_field("x", integer(IntegerOption::default()), None)
            .unwrap();
        fields.push(("x", integer(IntegerOption::default())));
        assert_eq!(recorded(), expect(&fields), "the recreate publishes it");

        store.delete_field("w").unwrap();
        fields.retain(|(name, _)| *name != "w");
        assert_eq!(recorded(), expect(&fields), "the delete publishes it");
    }

    /// Issue #1876 — `recreate_field` discards the data the segments hold
    /// under a name the store has not registered, such as data an earlier
    /// version left there, and registers the name: the field starts empty
    /// and takes new documents. The other fields keep theirs.
    #[test]
    fn recreate_field_discards_data_left_under_a_name_not_registered() {
        use crate::lexical::core::field::{FieldOption, IntegerOption};
        use crate::lexical::query::range::NumericRangeQuery;
        use crate::lexical::search::searcher::DocValueLookup;

        let integer = || FieldOption::Integer(IntegerOption::default());
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let doc = |id: &str, n: i64| {
            Document::builder()
                .add_text("_id", id)
                .add_text("title", "rust programming")
                .add_field("n", DataValue::Int64(n))
                .build()
        };
        {
            let config = LexicalIndexConfig::builder()
                .add_field("title", title_option())
                .add_field("n", integer())
                .build();
            let store = LexicalStore::new(storage.clone(), config).unwrap();
            store.upsert_document(1, doc("ida", 10)).unwrap();
            store.commit().unwrap();
            store.upsert_document(2, doc("idb", 20)).unwrap();
            store.commit().unwrap();
        }
        // Opened without `n`, as after the field was changed to a vector
        // field by an earlier version.
        let config = LexicalIndexConfig::builder()
            .add_field("title", title_option())
            .build();
        let store = LexicalStore::new(storage, config).unwrap();
        let n_range = || -> Box<dyn Query> {
            Box::new(NumericRangeQuery::i64_range("n", Some(0), Some(100)))
        };

        store.recreate_field("n", integer(), None).unwrap();

        let mut kept = Vec::new();
        let doc_values = store.doc_values_batch("n", &[1, 2]).unwrap();
        if doc_values
            .iter()
            .any(|v| matches!(v, DocValueLookup::Value(_)))
        {
            kept.push(format!("doc values: {doc_values:?}"));
        }
        let in_range = store
            .search(LexicalSearchRequest::new(n_range()))
            .unwrap()
            .hits
            .len();
        if in_range != 0 {
            kept.push(format!("BKD points: {in_range} documents in range"));
        }
        let request =
            LexicalSearchRequest::new(Box::new(TermQuery::new("title", "rust")) as Box<dyn Query>)
                .load_documents(true);
        let hits = store.search(request).unwrap().hits;
        if hits.len() != 2 {
            kept.push(format!("the title finds {} documents, not 2", hits.len()));
        }
        if hits
            .iter()
            .any(|hit| hit.document.as_ref().is_some_and(|doc| doc.has_field("n")))
        {
            kept.push("the stored value".to_string());
        }
        assert!(kept.is_empty(), "left after recreate_field: {kept:#?}");

        store.upsert_document(3, doc("idc", 30)).unwrap();
        store.commit().unwrap();
        let found: Vec<u64> = store
            .search(LexicalSearchRequest::new(n_range()))
            .unwrap()
            .hits
            .iter()
            .map(|hit| hit.doc_id)
            .collect();
        assert_eq!(found, vec![3]);
    }

    /// Issue #1876 — `recreate_field` registers the analyzer it is given for
    /// the field, and unregisters the field's analyzer when given none, so
    /// the documents written afterwards use the index's default analyzer. A
    /// document written before each call is discarded. The terms are looked
    /// up as written, so that the query's own analysis cannot hide which
    /// analyzer indexed them.
    #[test]
    fn recreate_field_registers_or_removes_the_field_analyzer() {
        use crate::analysis::analyzer::per_field::PerFieldAnalyzer;
        use crate::analysis::analyzer::simple::SimpleAnalyzer;
        use crate::analysis::analyzer::standard::StandardAnalyzer;
        use crate::analysis::tokenizer::whitespace::WhitespaceTokenizer;
        use crate::lexical::core::field::{FieldOption, TextOption};

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = LexicalIndexConfig::builder()
            .analyzer(Arc::new(PerFieldAnalyzer::new(Arc::new(
                StandardAnalyzer::new().unwrap(),
            ))))
            .add_field("title", FieldOption::Text(TextOption::default()))
            .build();
        let store = LexicalStore::new(storage, config).unwrap();
        let doc = |title: &str| Document::builder().add_text("title", title).build();
        let term_hits = |term: &str| -> Vec<u64> {
            let query = Box::new(TermQuery::new("title", term)) as Box<dyn Query>;
            let results = store.search(LexicalSearchRequest::new(query)).unwrap();
            results.hits.iter().map(|hit| hit.doc_id).collect()
        };
        store.upsert_document(1, doc("Rust Programming")).unwrap();
        store.commit().unwrap();
        assert_eq!(term_hits("rust"), vec![1]);

        // The given analyzer keeps case; the default one lowercases.
        let keeps_case: Arc<dyn Analyzer> =
            Arc::new(SimpleAnalyzer::new(Arc::new(WhitespaceTokenizer::new())));
        store
            .recreate_field(
                "title",
                FieldOption::Text(TextOption::default()),
                Some(keeps_case),
            )
            .unwrap();
        store.upsert_document(2, doc("Quick Fox")).unwrap();
        store.commit().unwrap();
        assert_eq!(term_hits("Quick"), vec![2]);
        assert_eq!(term_hits("rust"), Vec::<u64>::new());

        store
            .recreate_field("title", FieldOption::Text(TextOption::default()), None)
            .unwrap();
        store.upsert_document(3, doc("Lazy Dog")).unwrap();
        store.commit().unwrap();
        assert_eq!(term_hits("lazy"), vec![3]);
        assert_eq!(term_hits("Quick"), Vec::<u64>::new());
    }

    /// Issue #1546 — a `delete_field` whose segment rewrite fails publishes
    /// nothing: the error is returned, and the field, its data and its
    /// per-field analyzer stay.
    #[test]
    fn delete_field_failure_keeps_the_field_and_its_data() {
        use crate::analysis::analyzer::per_field::PerFieldAnalyzer;
        use crate::analysis::analyzer::standard::StandardAnalyzer;

        let storage = Arc::new(FailOnceStorage::new());
        let config = LexicalIndexConfig::builder()
            .analyzer(Arc::new(PerFieldAnalyzer::new(Arc::new(
                StandardAnalyzer::new().unwrap(),
            ))))
            .add_field("title", title_option())
            .build();
        let store = LexicalStore::new(storage.clone(), config).unwrap();
        store.upsert_document(1, titled_doc("ida")).unwrap();
        store.commit().unwrap();
        let title_analyzer: Arc<dyn Analyzer> = Arc::new(StandardAnalyzer::new().unwrap());
        let registered = || {
            let analyzer = store.analyzer().unwrap();
            let per_field = analyzer
                .as_any()
                .downcast_ref::<PerFieldAnalyzer>()
                .unwrap()
                .get_analyzer("title");
            Arc::ptr_eq(&per_field, &title_analyzer)
        };
        store
            .analyzer()
            .unwrap()
            .as_any()
            .downcast_ref::<PerFieldAnalyzer>()
            .unwrap()
            .add_analyzer("title", title_analyzer.clone());
        assert!(registered());

        // The rewritten segments are named `merged_*`, as a rebuild's are.
        *storage.fail_create.lock() = Some("merged_");
        assert!(store.delete_field("title").is_err());
        assert!(
            storage.fail_create.lock().is_none(),
            "the rewrite must hit the injected failure"
        );

        let request =
            LexicalSearchRequest::new(Box::new(TermQuery::new("title", "rust")) as Box<dyn Query>);
        assert_eq!(store.search(request).unwrap().hits.len(), 1);
        let error = store.add_field("title", title_option(), None).unwrap_err();
        assert!(
            error.to_string().contains("already exists"),
            "the field must still be there: {error}"
        );
        assert!(registered(), "the field must keep its analyzer");
    }

    /// Issue #2071 — an `add_field` whose commit of the cached writer fails
    /// registers neither the field nor its analyzer, so the same call
    /// succeeds once the cause is gone. The field used to stay registered,
    /// and every later `add_field` of it failed with "already exists". The
    /// writer stays cached with its buffered document (Issue #875).
    #[test]
    fn add_field_failure_registers_neither_the_field_nor_its_analyzer() {
        use crate::analysis::analyzer::per_field::PerFieldAnalyzer;
        use crate::analysis::analyzer::standard::StandardAnalyzer;

        let storage = Arc::new(FailOnceStorage::new());
        let config = LexicalIndexConfig::builder()
            .analyzer(Arc::new(PerFieldAnalyzer::new(Arc::new(
                StandardAnalyzer::new().unwrap(),
            ))))
            .add_field("title", title_option())
            .build();
        let store = LexicalStore::new(storage.clone(), config).unwrap();
        store.upsert_document(1, titled_doc("ida")).unwrap();
        let body_analyzer: Arc<dyn Analyzer> = Arc::new(StandardAnalyzer::new().unwrap());
        let registered = || {
            let analyzer = store.analyzer().unwrap();
            let per_field = analyzer
                .as_any()
                .downcast_ref::<PerFieldAnalyzer>()
                .unwrap()
                .get_analyzer("body");
            Arc::ptr_eq(&per_field, &body_analyzer)
        };

        *storage.fail_create.lock() = Some("segment_");
        assert!(
            store
                .add_field("body", title_option(), Some(body_analyzer.clone()))
                .is_err()
        );
        assert!(
            storage.fail_create.lock().is_none(),
            "the commit must hit the injected failure"
        );
        assert!(
            !registered(),
            "a failed add_field must not register the analyzer"
        );

        store
            .add_field("body", title_option(), Some(body_analyzer.clone()))
            .expect("the field must not be registered after the failure");
        assert!(registered());

        store.commit().unwrap();
        let hits = |field: &str, term: &str| {
            let request =
                LexicalSearchRequest::new(Box::new(TermQuery::new(field, term)) as Box<dyn Query>);
            store.search(request).unwrap().hits.len()
        };
        assert_eq!(
            hits("title", "rust"),
            1,
            "the buffered document must not be lost"
        );
        let doc = Document::builder()
            .add_text("_id", "idb")
            .add_text("body", "hello")
            .build();
        store.upsert_document(2, doc).unwrap();
        store.commit().unwrap();
        assert_eq!(
            hits("body", "hello"),
            1,
            "the next writer must index the field"
        );
    }

    /// Issue #1542 — a `delete_field` whose `segments.json` sync fails after
    /// the rename has published the segments without the field, so it
    /// removes the field and its per-field analyzer like any deletion that
    /// published, and keeps the replaced segments' files until the next
    /// open. A reopen reads the segments without the field.
    #[test]
    fn delete_field_with_a_failed_manifest_sync_removes_the_field() {
        use crate::analysis::analyzer::per_field::PerFieldAnalyzer;
        use crate::analysis::analyzer::standard::StandardAnalyzer;
        use crate::lexical::core::field::{FieldOption, IntegerOption};
        use crate::lexical::query::range::NumericRangeQuery;
        use crate::storage::manifest::test_support::FailSyncAfterRename;
        use std::sync::atomic::Ordering;

        let config = || {
            LexicalIndexConfig::builder()
                .analyzer(Arc::new(PerFieldAnalyzer::new(Arc::new(
                    StandardAnalyzer::new().unwrap(),
                ))))
                .add_field("title", title_option())
                .add_field("n", FieldOption::Integer(IntegerOption::default()))
                .build()
        };
        let title_hits = |store: &LexicalStore| {
            let query = Box::new(TermQuery::new("title", "rust")) as Box<dyn Query>;
            store
                .search(LexicalSearchRequest::new(query))
                .unwrap()
                .hits
                .len()
        };
        let n_hits = |store: &LexicalStore| {
            let query: Box<dyn Query> =
                Box::new(NumericRangeQuery::i64_range("n", Some(0), Some(100)));
            store
                .search(LexicalSearchRequest::new(query))
                .unwrap()
                .hits
                .len()
        };

        let inner: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let failing = Arc::new(FailSyncAfterRename::new(inner.clone(), "segments.json"));
        let store = LexicalStore::new(failing.clone(), config()).unwrap();
        let doc = Document::builder()
            .add_text("_id", "ida")
            .add_text("title", "rust programming")
            .add_field("n", DataValue::Int64(10))
            .build();
        store.upsert_document(1, doc).unwrap();
        store.commit().unwrap();
        assert_eq!((title_hits(&store), n_hits(&store)), (1, 1));
        let title_analyzer: Arc<dyn Analyzer> = Arc::new(StandardAnalyzer::new().unwrap());
        let per_field = |store: &LexicalStore| {
            let analyzer = store.analyzer().unwrap();
            let per_field = analyzer
                .as_any()
                .downcast_ref::<PerFieldAnalyzer>()
                .unwrap()
                .get_analyzer("title");
            Arc::ptr_eq(&per_field, &title_analyzer)
        };
        store
            .analyzer()
            .unwrap()
            .as_any()
            .downcast_ref::<PerFieldAnalyzer>()
            .unwrap()
            .add_analyzer("title", title_analyzer.clone());
        assert!(per_field(&store));
        let replaced: Vec<String> = inner
            .list_files()
            .unwrap()
            .into_iter()
            .filter(|file| file.starts_with("segment_"))
            .collect();
        assert!(!replaced.is_empty());

        failing.armed.store(true, Ordering::SeqCst);
        let deleted = store.delete_field("title");
        failing.armed.store(false, Ordering::SeqCst);
        assert_eq!(failing.failures.load(Ordering::SeqCst), 1);
        assert!(
            deleted.is_ok(),
            "a failed sync after publishing is not an error: {deleted:?}"
        );
        assert!(
            !per_field(&store),
            "the field's analyzer must be unregistered"
        );
        for file in &replaced {
            assert!(
                inner.file_exists(file),
                "{file} must stay until the next open"
            );
        }
        // The field is gone, so it can be added again, and it starts empty.
        store.add_field("title", title_option(), None).unwrap();
        assert_eq!(title_hits(&store), 0, "the field's data must be discarded");
        assert_eq!(n_hits(&store), 1, "the other field keeps its data");
        drop(store);

        let reopened = LexicalStore::new(inner.clone(), config()).unwrap();
        assert_eq!(
            (title_hits(&reopened), n_hits(&reopened)),
            (0, 1),
            "a reopen reads the segments without the field"
        );
        for file in &replaced {
            assert!(
                !inner.file_exists(file),
                "the reopen's orphan sweep removes {file}"
            );
        }
    }

    /// A store whose analyzer is a `PerFieldAnalyzer` over a
    /// `StandardAnalyzer`, as the engine builds it, with `title` declared
    /// and one document committed. Every analyzer it uses is built here, so
    /// the operations the tests below count build none (Issue #1819).
    fn store_with_a_committed_title() -> LexicalStore {
        use crate::analysis::analyzer::per_field::PerFieldAnalyzer;
        use crate::analysis::analyzer::standard::StandardAnalyzer;
        use crate::lexical::core::field::{FieldOption, TextOption};

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = LexicalIndexConfig::builder()
            .analyzer(Arc::new(PerFieldAnalyzer::new(Arc::new(
                StandardAnalyzer::new().unwrap(),
            ))))
            .add_field("title", FieldOption::Text(TextOption::default()))
            .build();
        let store = LexicalStore::new(storage, config).unwrap();
        store
            .upsert_document(1, Document::builder().add_text("title", "Rust").build())
            .unwrap();
        store.commit().unwrap();
        store
    }

    /// What `operation` returns, and the regexes a `RegexTokenizer` compiled
    /// on this thread while it ran (Issue #1819).
    fn regexes_compiled_by<T>(operation: impl FnOnce() -> T) -> (T, usize) {
        use crate::analysis::tokenizer::regex::test_hooks::compiled_on_this_thread;

        let before = compiled_on_this_thread();
        let result = operation();
        (result, compiled_on_this_thread() - before)
    }

    /// Issue #1819: the count the tests below rely on sees a regex compiled.
    #[test]
    fn the_regex_count_sees_a_standard_analyzer_built() {
        use crate::analysis::analyzer::standard::StandardAnalyzer;

        let (analyzer, compiled) = regexes_compiled_by(StandardAnalyzer::new);
        analyzer.unwrap();
        assert_eq!(compiled, 1, "a StandardAnalyzer compiles its pattern once");
    }

    /// Issue #1819: building the index's reader, which the first search
    /// after each commit does, builds no analyzer of its own.
    #[test]
    fn building_the_index_reader_compiles_no_regex() {
        let store = store_with_a_committed_title();

        let (reader, compiled) = regexes_compiled_by(|| store.index.reader());
        reader.unwrap();
        assert_eq!(compiled, 0, "building the reader compiled a regex");
    }

    /// Issue #1819: the first put after a commit builds a writer, which
    /// builds no analyzer of its own.
    #[test]
    fn the_first_put_after_a_commit_compiles_no_regex() {
        let store = store_with_a_committed_title();
        assert!(
            store.writer_cache.lock().is_none(),
            "the commit leaves no writer"
        );

        let doc = Document::builder().add_text("title", "Go").build();
        let (put, compiled) = regexes_compiled_by(|| store.upsert_document(2, doc));
        put.unwrap();
        assert!(
            store.writer_cache.lock().is_some(),
            "the put built a writer"
        );
        assert_eq!(compiled, 0, "building the writer compiled a regex");
    }

    /// Issue #1819: the analyzer and the query parser, which every DSL
    /// search of the engine asks for, are the index's own.
    #[test]
    fn the_analyzer_and_the_query_parser_compile_no_regex() {
        let store = store_with_a_committed_title();

        let (analyzer, by_analyzer) = regexes_compiled_by(|| store.analyzer());
        analyzer.unwrap();
        let (parser, by_parser) = regexes_compiled_by(|| store.query_parser());
        parser.unwrap();
        assert_eq!(
            (by_analyzer, by_parser),
            (0, 0),
            "the regexes `analyzer()` and `query_parser()` compiled"
        );
    }

    /// Issue #1819: a DSL search, the first after a commit, builds its
    /// reader and parses the query with no analyzer of its own.
    #[test]
    fn a_dsl_search_compiles_no_regex() {
        let store = store_with_a_committed_title();
        assert!(
            !store.has_cached_searcher(),
            "the search builds its searcher and reader"
        );

        let (results, compiled) =
            regexes_compiled_by(|| store.search(LexicalSearchRequest::from_dsl("title:rust")));
        let hits: Vec<u64> = results.unwrap().hits.iter().map(|hit| hit.doc_id).collect();
        assert_eq!(hits, vec![1], "the search finds the document");
        assert_eq!(compiled, 0, "the search compiled a regex");
    }

    /// Issue #1819: a merge's writer replays documents already analyzed and
    /// builds no analyzer of its own.
    #[test]
    fn a_merge_compiles_no_regex() {
        use crate::lexical::index::inverted::reader::InvertedIndexReader;

        let segments = |store: &LexicalStore| {
            let reader = store.index.reader().unwrap();
            let reader = reader.as_any().downcast_ref::<InvertedIndexReader>();
            reader.unwrap().segment_count()
        };
        let store = store_with_a_committed_title();
        store
            .upsert_document(2, Document::builder().add_text("title", "Go").build())
            .unwrap();
        store.commit().unwrap();
        assert_eq!(segments(&store), 2, "two segments");

        let (optimized, compiled) = regexes_compiled_by(|| store.optimize());
        optimized.unwrap();
        assert_eq!(segments(&store), 1, "the two segments were merged");
        assert_eq!(compiled, 0, "the merge compiled a regex");
    }

    /// Issue #1819: a field rebuild analyzes with the analyzer it is given,
    /// which keeps case, and builds no other.
    #[test]
    fn a_field_rebuild_compiles_no_regex() {
        use crate::analysis::analyzer::simple::SimpleAnalyzer;
        use crate::analysis::tokenizer::whitespace::WhitespaceTokenizer;
        use crate::lexical::core::field::{FieldOption, TextOption};

        let store = store_with_a_committed_title();
        let analyzer: Arc<dyn Analyzer> =
            Arc::new(SimpleAnalyzer::new(Arc::new(WhitespaceTokenizer::new())));

        let (rebuilt, compiled) = regexes_compiled_by(|| {
            store.rebuild_field(
                "title",
                FieldOption::Text(TextOption::default()),
                Some(analyzer),
            )
        });
        rebuilt.unwrap();
        assert_eq!(compiled, 0, "the rebuild compiled a regex");
        let hits = |query: &str| -> Vec<u64> {
            let query = store.query_parser().unwrap().parse(query).unwrap();
            let results = store.search(LexicalSearchRequest::new(query)).unwrap();
            results.hits.iter().map(|hit| hit.doc_id).collect()
        };
        assert_eq!(
            (hits("title:Rust"), hits("title:rust")),
            (vec![1], vec![]),
            "the rebuild rewrote `title` with the analyzer that keeps case"
        );
    }

    /// A store with two documents, each committed into its own segment
    /// (Issue #1824): over a `MemoryStorage`, or over a `PrefixedStorage`
    /// on one as an engine's lexical store is, with compound or loose
    /// segment files.
    fn store_with_two_segments(compound: bool, prefixed: bool) -> LexicalStore {
        use crate::lexical::index::config::InvertedIndexConfig;
        use crate::storage::prefixed::PrefixedStorage;

        let memory: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let storage: Arc<dyn Storage> = if prefixed {
            Arc::new(PrefixedStorage::new("lexical", memory))
        } else {
            memory
        };
        let config = LexicalIndexConfig::Inverted(InvertedIndexConfig {
            use_compound: compound,
            ..Default::default()
        });
        let store = LexicalStore::new(storage, config).unwrap();
        for (id, title) in [(1, "Rust"), (2, "Go")] {
            store
                .upsert_document(id, Document::builder().add_text("title", title).build())
                .unwrap();
            store.commit().unwrap();
        }
        store
    }

    /// The segments an index publishes, and the bytes of their files
    /// (Issue #1824).
    struct PublishedSegments {
        count: usize,
        /// The bytes of the files other than the deletion bitmaps.
        data_bytes: u64,
        /// The bytes of the deletion bitmaps (`.delmap`).
        delmap_bytes: u64,
    }

    /// The segments a reader of `store`'s index sees, and the bytes of their
    /// files — the ones named `<segment id>.<suffix>` — counted from the
    /// storage's listing, apart from the stats.
    fn published_segments(store: &LexicalStore) -> PublishedSegments {
        let reader = store.index.reader().unwrap();
        let reader = reader.as_any().downcast_ref::<InvertedIndexReader>();
        let ids: Vec<String> = reader
            .unwrap()
            .segment_readers()
            .iter()
            .map(|segment| segment.read().unwrap().segment_info().segment_id.clone())
            .collect();
        let storage = store.index.storage();
        let mut published = PublishedSegments {
            count: ids.len(),
            data_bytes: 0,
            delmap_bytes: 0,
        };
        for file in storage.list_files().unwrap() {
            if ids.iter().any(|id| file.starts_with(&format!("{id}."))) {
                let size = storage.metadata(&file).unwrap().size;
                if file.ends_with(".delmap") {
                    published.delmap_bytes += size;
                } else {
                    published.data_bytes += size;
                }
            }
        }
        published
    }

    /// Issue #1824: the stats count the segments the index publishes and
    /// the bytes of their files, and no other file of the storage (the
    /// manifest, the metadata), with compound or loose segment files, and
    /// under a `PrefixedStorage`.
    #[test]
    fn stats_count_the_published_segments_and_their_bytes() {
        let mut wrong = Vec::new();
        for (layout, compound, prefixed) in [
            ("compound", true, false),
            ("loose", false, false),
            ("compound, prefixed", true, true),
        ] {
            let store = store_with_two_segments(compound, prefixed);
            let published = published_segments(&store);
            assert_eq!(published.count, 2, "{layout}: two commits, two segments");
            assert!(
                published.data_bytes > 0,
                "{layout}: the segments have files"
            );

            let stats = store.stats().unwrap();
            let counted = (stats.segment_count as usize, stats.total_size);
            let expected = (
                published.count,
                published.data_bytes + published.delmap_bytes,
            );
            if counted != expected {
                wrong.push(format!("{layout}: {counted:?}, expected {expected:?}"));
            }
        }
        assert!(
            wrong.is_empty(),
            "(segments, bytes) the stats count: {wrong:#?}"
        );
    }

    /// Issue #1824: a segment a writer has flushed but no commit has
    /// published yet is not counted: the stats count the manifest's
    /// segments only.
    #[test]
    fn stats_leave_out_a_flushed_segment_not_yet_published() {
        let store = store_flushing_every_two_docs();
        for (id, external) in [(1, "a"), (2, "b"), (3, "c")] {
            store.upsert_document(id, id_doc(external)).unwrap();
        }
        let started = std::time::Instant::now();
        loop {
            let files = store.index.storage().list_files().unwrap();
            if files.iter().any(|file| file.starts_with("segment_")) {
                break;
            }
            assert!(started.elapsed().as_secs() < 30, "no flush: {files:?}");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(
            published_segments(&store).count,
            0,
            "no commit published it"
        );

        let stats = store.stats().unwrap();
        assert_eq!(
            (stats.segment_count, stats.total_size),
            (0, 0),
            "(segments, bytes) the stats count"
        );
    }

    /// Issue #1824: a committed deletion writes a deletion bitmap, which
    /// the stats count as a file of its segment.
    #[test]
    fn stats_count_a_committed_deletion_bitmap() {
        let store = store_with_two_segments(true, false);
        store.delete_document_by_internal_id(1).unwrap();
        store.commit().unwrap();
        let published = published_segments(&store);
        assert_eq!(published.count, 2, "the deletion merges nothing");
        assert!(published.delmap_bytes > 0, "the deletion wrote a .delmap");

        let stats = store.stats().unwrap();
        assert_eq!(
            stats.total_size,
            published.data_bytes + published.delmap_bytes,
            "the bytes the stats count, of which {} are the .delmap",
            published.delmap_bytes
        );
    }

    /// Issue #1824: after `optimize`, the stats count the merged segment
    /// alone.
    #[test]
    fn stats_after_optimize_count_the_merged_segment() {
        let store = store_with_two_segments(true, false);
        store.optimize().unwrap();
        let published = published_segments(&store);
        assert_eq!(published.count, 1, "the two segments were merged");

        let stats = store.stats().unwrap();
        assert_eq!(
            (stats.segment_count as usize, stats.total_size),
            (
                published.count,
                published.data_bytes + published.delmap_bytes
            ),
            "(segments, bytes) the stats count"
        );
    }

    /// Issue #1889: what a dry run reads of a field that is not stored
    /// agrees with what the rebuild discards, with the documents written
    /// since the last commit in a flushed, unpublished segment and in the
    /// buffer, and with them deleted.
    #[test]
    fn rebuild_would_discard_agrees_with_the_rebuild_on_uncommitted_documents() {
        use crate::analysis::analyzer::simple::SimpleAnalyzer;
        use crate::analysis::tokenizer::whitespace::WhitespaceTokenizer;
        use crate::lexical::core::field::{FieldOption, TextOption};

        let unstored = || FieldOption::Text(TextOption::default().stored(false));
        // Another analyzer, so the rebuild cannot keep the documents' data.
        let reanalyzed =
            || FieldOption::Text(TextOption::default().stored(false).analyzer("simple"));
        let analyzer = || -> Arc<dyn Analyzer> {
            Arc::new(SimpleAnalyzer::new(Arc::new(WhitespaceTokenizer::new())))
        };
        let doc = || {
            Document::builder()
                .add_text("v", "alpha beta")
                .add_text("body", "common")
                .build()
        };
        let mut wrong = Vec::new();
        for deleted in [false, true] {
            let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let config = LexicalIndexConfig::builder()
                .add_field("v", unstored())
                .max_buffered_docs(2)
                .build();
            let store = LexicalStore::new(storage, config).unwrap();
            for id in 1..=3 {
                store.upsert_document(id, doc()).unwrap();
            }
            if deleted {
                for id in 1..=3 {
                    store.delete_document_by_internal_id(id).unwrap();
                }
            }
            let would = store.rebuild_would_discard("v", &reanalyzed()).unwrap();
            let discarded = store
                .rebuild_field("v", reanalyzed(), Some(analyzer()))
                .unwrap();
            let expected = if deleted { (false, 0) } else { (true, 3) };
            if (would, discarded) != expected {
                wrong.push(format!("deleted={deleted}: ({would}, {discarded})"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1902: `field_holds_live_data` finds a document by a length or
    /// a stored value of the field, published, in a segment the writer
    /// flushed and has not published (`max_buffered_docs: 2`), or buffered,
    /// and leaves it out once it is deleted, before or after a commit.
    #[test]
    fn field_holds_live_data_finds_a_length_or_a_stored_value_of_a_live_document() {
        use crate::lexical::core::field::{FieldOption, TextOption};

        let value = || {
            Document::builder()
                .add_text("v", "alpha")
                .add_text("body", "common")
                .build()
        };
        let body = || Document::builder().add_text("body", "common").build();
        let mut wrong = Vec::new();
        for (case, option) in [
            ("indexed only", TextOption::default().stored(false)),
            (
                "stored only",
                TextOption::default().indexed(false).stored(true),
            ),
        ] {
            for stage in ["published", "flushed", "buffered"] {
                for deleted in ["live", "deleted", "deleted and committed"] {
                    let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
                    let config = LexicalIndexConfig::builder()
                        .add_field("v", FieldOption::Text(option.clone()))
                        .max_buffered_docs(2)
                        .build();
                    let store = LexicalStore::new(storage, config).unwrap();
                    store.upsert_document(1, body()).unwrap();
                    store.upsert_document(2, body()).unwrap();
                    store.commit().unwrap();
                    store.upsert_document(3, value()).unwrap();
                    match stage {
                        "published" => {
                            store.commit().unwrap();
                        }
                        // The second document fills the buffer, which the
                        // writer flushes to a segment it publishes at the
                        // next commit.
                        "flushed" => store.upsert_document(4, body()).unwrap(),
                        _ => {}
                    }
                    if deleted != "live" {
                        store.delete_document_by_internal_id(3).unwrap();
                    }
                    if deleted == "deleted and committed" {
                        store.commit().unwrap();
                    }
                    let holds = store.field_holds_live_data("v").unwrap();
                    if holds != (deleted == "live") {
                        wrong.push(format!("{case}, {stage}, {deleted}: {holds}"));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }
}
