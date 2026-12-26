//! Lexical index writer trait and common types.
//!
//! This module defines the `LexicalIndexWriter` trait which all lexical index writer
//! implementations must follow. The primary implementation is `InvertedIndexWriter`.

use std::sync::Arc;

use crate::data::DataValue;
use crate::error::Result;
use crate::lexical::core::analyzed::AnalyzedDocument;
use crate::lexical::core::document::Document;
use crate::lexical::index::inverted::inverted_document::InvertedDocument;

/// Analyzes documents as a [`LexicalIndexWriter`] would, by the writer's
/// configuration alone: it can run on any thread, without the writer, and for
/// several documents at once (Issue #2053).
pub trait FieldAnalyzer: Send + Sync {
    /// Analyze a document given as its `(field name, value)` pairs, buffering
    /// nothing.
    ///
    /// The document comes with its terms grouped, which leaves less to do for
    /// [`LexicalIndexWriter::buffer_analyzed_document`] (Issue #2067).
    ///
    /// # Errors
    ///
    /// Returns an error if a value cannot be converted to its field's type, or
    /// if analyzing it fails.
    fn analyze_fields<'a>(
        &self,
        fields: &mut dyn Iterator<Item = (&'a str, &'a DataValue)>,
    ) -> Result<InvertedDocument>;
}

/// Trait for lexical index writers.
///
/// This trait defines the common interface that all lexical index writer implementations
/// must follow. The implementation is
/// [`InvertedIndexWriter`](crate::lexical::index::inverted::writer::InvertedIndexWriter).
/// One outside this crate can only wrap that, as the contents of an
/// [`InvertedDocument`] are private to the crate.
///
/// # Write Semantics
///
/// All write operations (`add_document`, `upsert_document`, `delete_document`, etc.)
/// are **batched** in an in-memory buffer. Changes are only persisted to storage when
/// [`commit()`](Self::commit) is called. Use [`rollback()`](Self::rollback) to discard
/// all pending changes without persisting.
///
/// # Thread Safety
///
/// Implementations must be `Send + Sync`. However, all mutating methods require
/// `&mut self`, so external synchronization (e.g., via `Mutex`) is needed if
/// shared across threads.
///
/// # Example
///
/// ```rust,no_run
/// use laurus::lexical::index::inverted::writer::{InvertedIndexWriter, InvertedIndexWriterConfig};
/// use laurus::lexical::writer::LexicalIndexWriter;
/// use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
/// use laurus::storage::StorageConfig;
/// use std::sync::Arc;
///
/// let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
/// let config = InvertedIndexWriterConfig::default();
/// let mut writer = InvertedIndexWriter::new(storage, config).unwrap();
///
/// // Use LexicalIndexWriter trait methods
/// // writer.add_document(doc).unwrap();
/// // writer.commit().unwrap();
/// ```
pub trait LexicalIndexWriter: Send + Sync + std::fmt::Debug {
    /// Add a document to the index with automatic ID assignment.
    ///
    /// The document is analyzed (tokenized) and buffered in memory. It is not
    /// persisted until [`commit()`](Self::commit) is called.
    ///
    /// # Returns
    ///
    /// The automatically assigned document ID on success.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer is closed or document analysis fails.
    fn add_document(&mut self, doc: Document) -> Result<u64>;

    /// Upsert a document to the index with a specific document ID.
    ///
    /// If a document with the given `doc_id` already exists, it is replaced.
    /// The document is analyzed and buffered in memory until [`commit()`](Self::commit).
    ///
    /// # Errors
    ///
    /// Returns an error if the writer is closed or document analysis fails.
    fn upsert_document(&mut self, doc_id: u64, doc: Document) -> Result<()>;

    /// Add an already analyzed document to the index with automatic ID assignment.
    ///
    /// This allows adding pre-analyzed documents that were processed
    /// using [`DocumentParser`](crate::lexical::core::parser::DocumentParser) or
    /// from external tokenization systems. The document is buffered until
    /// [`commit()`](Self::commit).
    ///
    /// # Returns
    ///
    /// The automatically assigned document ID on success.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer is closed.
    fn add_analyzed_document(&mut self, doc: AnalyzedDocument) -> Result<u64>;

    /// Upsert an already analyzed document to the index with a specific document ID.
    ///
    /// If a document with the given `doc_id` already exists, it is replaced.
    /// The document is buffered until [`commit()`](Self::commit).
    ///
    /// # Errors
    ///
    /// Returns an error if the writer is closed.
    fn upsert_analyzed_document(&mut self, doc_id: u64, doc: AnalyzedDocument) -> Result<()>;

    /// What analyzes documents the way
    /// [`upsert_document()`](Self::upsert_document) would, without this
    /// writer (Issues #1492 and #2053).
    ///
    /// Together with [`flush_if_full()`](Self::flush_if_full) and
    /// [`buffer_analyzed_document()`](Self::buffer_analyzed_document) this
    /// splits an upsert so that everything that can reject the document runs
    /// before the caller makes the write durable elsewhere (the engine's
    /// WAL), and only buffering runs after.
    fn field_analyzer(&self) -> Arc<dyn FieldAnalyzer>;

    /// Flush the in-memory buffer to an unpublished segment if it has reached
    /// the writer's size or memory threshold, as an upsert does after
    /// buffering a document (Issue #1492). The segment may be written in the
    /// background, and is then waited for by a later flush or the commit
    /// (Issue #2057). A failed flush keeps the documents buffered.
    ///
    /// # Errors
    ///
    /// Returns an error if writing this segment or an earlier one fails.
    fn flush_if_full(&mut self) -> Result<()>;

    /// Buffer an already analyzed document under `doc_id`, replacing any
    /// version of `doc_id`, without ever flushing (Issue #1492).
    ///
    /// [`upsert_document()`](Self::upsert_document) is
    /// [`analyze_fields()`](FieldAnalyzer::analyze_fields), this method, and
    /// [`flush_if_full()`](Self::flush_if_full), in that order. `doc` must come
    /// from this writer's [`field_analyzer()`](Self::field_analyzer), or one
    /// of the same configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer is closed, if marking a flushed copy of
    /// `doc_id` deleted fails, or if the buffer cannot hold more, far above
    /// any threshold of [`flush_if_full()`](Self::flush_if_full).
    fn buffer_analyzed_document(&mut self, doc_id: u64, doc: InvertedDocument) -> Result<()>;

    /// Close the writer without committing (Issue #1492).
    ///
    /// Every change since the last commit is discarded, and dropping the
    /// writer afterwards commits nothing. Nothing is written to the storage
    /// once this returns, so a write in the background is waited for. There is no default: a writer that
    /// commits on drop must not silently keep doing so.
    fn abandon(&mut self);

    /// Delete a document by ID.
    ///
    /// Removes the document from the in-memory buffer if it is still pending.
    /// For already-committed documents, the deletion is recorded and applied
    /// on the next [`commit()`](Self::commit).
    ///
    /// # Errors
    ///
    /// Returns an error if the writer is closed.
    fn delete_document(&mut self, doc_id: u64) -> Result<()>;

    /// Commit all pending changes to the index.
    ///
    /// Flushes any buffered documents into a new segment and writes updated
    /// index metadata to storage. After a successful commit, the changes become
    /// visible to new readers/searchers.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer is closed or if flushing/persisting fails.
    fn commit(&mut self) -> Result<()>;

    /// Rollback all pending changes.
    ///
    /// Discards every document added since the last commit — the in-memory
    /// buffer and any segment an automatic flush already wrote but no commit
    /// published — so the next commit publishes none of them. Deletions of
    /// already-committed documents are kept and persisted by the next commit;
    /// committed data is otherwise not affected, and the writer stays usable.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer is closed.
    fn rollback(&mut self) -> Result<()>;

    /// Get the number of documents added since the last commit.
    ///
    /// Includes documents an automatic flush has already written to a
    /// segment that no commit has published yet, not only the in-memory
    /// buffer.
    fn pending_docs(&self) -> u64;

    /// Close the writer and release resources.
    ///
    /// After closing, all subsequent write operations will return an error.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer is already closed.
    fn close(&mut self) -> Result<()>;

    /// Check if the writer is closed.
    ///
    /// Returns `true` if [`close()`](Self::close) has been called.
    fn is_closed(&self) -> bool;

    /// Get the next available document ID.
    ///
    /// Returns the ID that will be assigned to the next document added
    /// via [`add_document()`](Self::add_document) or
    /// [`add_analyzed_document()`](Self::add_analyzed_document).
    fn next_doc_id(&self) -> u64;

    /// Find the internal document ID for a given term (field:value).
    ///
    /// Performs a near-real-time (NRT) lookup against both the in-memory buffer
    /// and committed segments. Returns the first matching document ID, or `None`
    /// if no document contains the given term in the specified field.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer is closed.
    fn find_doc_id_by_term(&self, field: &str, term: &str) -> Result<Option<u64>>;

    /// Find all internal document IDs for a given term (field:value).
    ///
    /// Similar to [`find_doc_id_by_term()`](Self::find_doc_id_by_term) but returns
    /// all matching document IDs. This is useful for multi-chunk document lookups.
    /// Returns `None` if no documents match.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer is closed.
    fn find_doc_ids_by_term(&self, field: &str, term: &str) -> Result<Option<Vec<u64>>>;

    /// Set the last processed WAL sequence number.
    ///
    /// The default implementation is a no-op. Override this to track WAL progress.
    fn set_last_wal_seq(&mut self, _seq: u64) -> Result<()> {
        Ok(())
    }

    /// Whether this writer superseded the persisted copy of `doc_id` since
    /// the last commit — a deletion a searcher built before it cannot see
    /// yet. `false` again once a commit has published the deletions.
    ///
    /// The default implementation always returns `false`. Override this if the
    /// writer tracks pending deletions.
    fn is_updated_deleted(&self, _doc_id: u64) -> bool {
        false
    }

    /// Whether a field rebuild to `option` would discard, for want of a
    /// stored value, the data of `name` of a document this writer holds
    /// since its last commit (Issue #1889): one it buffers, or one in a
    /// segment it flushed and has not published.
    ///
    /// [`LexicalIndex::rebuild_would_discard`](crate::lexical::index::LexicalIndex::rebuild_would_discard)
    /// answers for the published segments; a rebuild commits the writer
    /// first, so a dry run asks both. The test is the rebuild's: a live
    /// document with the field's data (a length) and no stored value of it,
    /// when `option` indexes the field and not as the writer's option of it
    /// does.
    ///
    /// # Errors
    ///
    /// The default implementation always errors, as
    /// [`LexicalIndex::rebuild_would_discard`](crate::lexical::index::LexicalIndex::rebuild_would_discard)'s
    /// does, so that a dry run on a writer that cannot tell does not report
    /// a lossless rebuild. Implementations also error if reading a flushed
    /// segment fails.
    fn rebuild_would_discard_uncommitted(
        &self,
        _name: &str,
        _option: &crate::lexical::core::field::FieldOption,
    ) -> Result<bool> {
        Err(crate::error::LaurusError::InvalidOperation(
            "This writer cannot tell whether a field rebuild would discard its documents' data"
                .to_string(),
        ))
    }

    /// Whether a live document this writer holds since its last commit, one
    /// it buffers or one in a segment it flushed and has not published,
    /// holds data of the field `name`: a length of it (its terms or points)
    /// or a stored value of it (Issue #1902).
    ///
    /// [`LexicalIndex::field_holds_live_data`](crate::lexical::index::LexicalIndex::field_holds_live_data)
    /// answers for the published segments; discarding the field commits the
    /// writer first, so a dry run asks both.
    ///
    /// # Errors
    ///
    /// The default implementation always errors, so that a writer that
    /// cannot tell does not report a field without data. Implementations
    /// also error if reading a flushed segment fails.
    fn field_holds_live_data_uncommitted(&self, _name: &str) -> Result<bool> {
        Err(crate::error::LaurusError::InvalidOperation(
            "This writer cannot tell whether a field holds data".to_string(),
        ))
    }

    /// Invalidate any cached view of the committed segments (Issue #864).
    ///
    /// Called by the store after an operation that rewrites segments behind a
    /// live writer (today only
    /// [`LexicalStore::optimize`](crate::lexical::store::LexicalStore::optimize)'s
    /// force-merge), so a writer that caches segment metadata rebuilds it
    /// from storage. The default implementation is a no-op for writers that
    /// hold no such cache.
    ///
    /// # Errors
    ///
    /// Returns an error if rebuilding the cached view from storage fails.
    fn invalidate_segment_cache(&mut self) -> Result<()> {
        Ok(())
    }

    /// Persist any buffered (deferred) deletion state to storage (Issue #875).
    ///
    /// Writers that defer deletion persistence for group-commit must also
    /// expose the flush for callers that read deletion state from storage
    /// without committing. The
    /// [`InvertedIndexWriter`](crate::lexical::index::inverted::writer::InvertedIndexWriter)
    /// buffers deletion-bitmap writes and `has_deletions` flips, and its
    /// [`commit()`](Self::commit) persists them in the same manifest save
    /// that publishes its new segments (Issue #1809); this method persists
    /// them without publishing any segment. The default implementation is a
    /// no-op for writers that persist deletions eagerly.
    ///
    /// # Errors
    ///
    /// Returns an error if persisting the buffered deletion state fails.
    fn flush_deletions(&mut self) -> Result<()> {
        Ok(())
    }
}
