//! Lexical indexing module for building and maintaining lexical indexes.
//!
//! This module provides the [`LexicalIndex`] trait, an index factory, configuration,
//! the core inverted index implementation, and supporting data structures
//! (term dictionaries, posting lists, segments).
//!
//! # Module Structure
//!
//! - [`config`] - Index configuration (storage mode, analyzer, merge policy, etc.)
//! - [`factory`] - Index factory for creating and opening indexes
//! - [`inverted`] - Inverted index implementation (including segments and maintenance)
//! - [`structures`] - Low-level data structures (term dictionaries, posting lists, skip lists)

use std::sync::Arc;

use crate::analysis::analyzer::analyzer::Analyzer;
use crate::error::Result;
use crate::lexical::index::inverted::InvertedIndexStats;
use crate::lexical::reader::LexicalIndexReader;
use crate::lexical::search::searcher::LexicalSearcher;
use crate::lexical::writer::LexicalIndexWriter;
use crate::storage::Storage;

/// Trait for lexical index implementations.
///
/// This trait defines the high-level interface for lexical indexes.
/// Different index types (Inverted, ColumnStore, LSMTree, etc.) implement this trait
/// to provide their specific functionality while maintaining a common interface.
pub trait LexicalIndex: Send + Sync + std::fmt::Debug {
    /// Get a reader for this index.
    ///
    /// Returns a reader that can be used to query the index.
    fn reader(&self) -> Result<Arc<dyn LexicalIndexReader>>;

    /// Get a writer for this index.
    ///
    /// Returns a writer that can be used to add documents to the index.
    fn writer(&self) -> Result<Box<dyn LexicalIndexWriter>>;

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
    /// Returns statistics about the index: its document, deletion and
    /// segment counts, and the size of its segments' files.
    ///
    /// # Errors
    ///
    /// Returns an error if the index is closed, or if the storage cannot be
    /// listed to size the segments' files.
    fn stats(&self) -> Result<InvertedIndexStats>;

    /// The `doc_count` and `deleted_count` of [`Self::stats`], without
    /// what [`Self::stats`] reads from the storage to size the segments
    /// (Issue #1824). The default takes them from [`Self::stats`].
    ///
    /// # Errors
    ///
    /// Returns an error if the counts cannot be read, e.g. the index is
    /// closed.
    fn document_counts(&self) -> Result<(u64, u64)> {
        let stats = self.stats()?;
        Ok((stats.doc_count, stats.deleted_count))
    }

    /// Optimize the index (merge segments, etc.).
    ///
    /// Performs index optimization such as merging segments to improve query performance.
    /// Uses interior mutability for thread-safe access.
    /// Optimize the index (merge segments, etc.).
    ///
    /// Performs index optimization such as merging segments to improve query performance.
    /// Uses interior mutability for thread-safe access.
    fn optimize(&self) -> Result<()>;

    /// Like [`Self::optimize`], but caps a single output segment's buffered
    /// memory during the merge at `max_merge_buffer_memory` bytes (Issue
    /// #1164), trading `optimize()`'s usual single-output-segment result
    /// for a bound on peak merge memory. The default implementation simply
    /// calls [`Self::optimize`] (ignoring the budget), matching every
    /// `LexicalIndex` implementation's behavior before this method existed;
    /// [`InvertedIndex`](crate::lexical::index::inverted::InvertedIndex) is
    /// the only implementation that currently honors the budget. See
    /// [`MergeConfig::max_merge_buffer_memory`](crate::lexical::index::inverted::segment::merge_engine::MergeConfig::max_merge_buffer_memory)
    /// for exactly what this does and does not bound.
    fn optimize_within_budget(&self, _max_merge_buffer_memory: usize) -> Result<()> {
        self.optimize()
    }

    /// Auto-merge hook invoked after each commit (Issue #755).
    ///
    /// Implementations may opportunistically merge segments to keep their
    /// number bounded (e.g. when it exceeds a configured threshold), without a
    /// manual [`optimize()`](Self::optimize). The default is a no-op; the
    /// inverted index merges segments of similar size when the count
    /// exceeds `max_segments` (Issue #1397), a run of `merge_factor`
    /// segments before a shorter one, until it has removed
    /// `merge_factor - 1` segments or no run is left (Issue #1836), skipping
    /// any whose
    /// combined estimated size would exceed `max_merged_segment_bytes`
    /// (Issue #1394). Must be cheap when no merge is needed.
    ///
    /// # Errors
    ///
    /// Returns an error if a merge fails. The store logs it as a warning
    /// without failing the commit, whose changes are durable by then, and
    /// calls this again on its next commit (Issue #1500).
    fn maybe_merge(&self) -> Result<()> {
        Ok(())
    }

    /// Delete the files the index no longer uses: those of the segments a
    /// merge or a field rewrite replaced, once no reader holds them (Issue
    /// #1848).
    ///
    /// Dropping the last reader of a replaced segment deletes nothing, so
    /// that a search does not pay for the deletion; the writer's side does,
    /// here. [`InvertedIndex`](crate::lexical::index::inverted::InvertedIndex)
    /// also does it in [`maybe_merge`](Self::maybe_merge),
    /// [`optimize`](Self::optimize), a field rewrite and
    /// [`close`](Self::close). The store calls this under its writer lock
    /// after dropping its cached searcher, which is often the last reader.
    /// Named after Lucene's `IndexWriter.deleteUnusedFiles`.
    ///
    /// Best effort: a failure is logged, and the files left are removed when
    /// the index is next opened. The default does nothing.
    fn delete_unused_files(&self) {}

    /// Synchronize the index's in-memory state after external writes.
    ///
    /// What this means is implementation-defined. For
    /// [`InvertedIndex`](crate::lexical::index::inverted::InvertedIndex) it
    /// is a no-op (#1023): its in-memory metadata is the authority — every
    /// writer it hands out applies commit deltas directly to the shared
    /// lock, so there is nothing fresher on disk to pick up.
    fn refresh(&self) -> Result<()> {
        Ok(())
    }

    /// Create a searcher tailored for this index implementation.
    ///
    /// Returns a boxed [`LexicalSearcher`] capable of executing search/count operations.
    fn searcher(&self) -> Result<Box<dyn LexicalSearcher>>;

    /// Get the default fields configured for this index.
    fn default_fields(&self) -> Result<Vec<String>> {
        Ok(Vec::new())
    }

    /// Get the last processed WAL sequence number.
    fn last_wal_seq(&self) -> u64 {
        0
    }

    /// Set the last processed WAL sequence number.
    fn set_last_wal_seq(&self, _seq: u64) -> Result<()> {
        Ok(())
    }

    /// Dynamically add a new field to the index at runtime.
    ///
    /// After this call, subsequent writers created via [`writer()`](Self::writer)
    /// will include the new field in their configuration, enabling indexing of
    /// documents that contain this field.
    ///
    /// # Arguments
    ///
    /// * `name` - The field name
    /// * `option` - The field configuration (e.g., indexed, stored, term_vectors)
    ///
    /// # Errors
    ///
    /// Returns an error if the index implementation does not support dynamic field
    /// addition.
    fn add_field(
        &self,
        _name: &str,
        _option: crate::lexical::core::field::FieldOption,
    ) -> Result<()> {
        Err(crate::error::LaurusError::InvalidOperation(
            "This index implementation does not support dynamic field addition".to_string(),
        ))
    }

    /// Dynamically remove a field from the index at runtime, with its data
    /// (Issue #1546).
    ///
    /// A field from the initial index configuration is removed like one
    /// added with [`add_field`](Self::add_field): the next writer no longer
    /// indexes it, and [`add_field`](Self::add_field) can add it again,
    /// starting empty. The caller commits any writer it holds first, since
    /// the field's data is discarded from the segments on storage.
    ///
    /// # Arguments
    ///
    /// * `name` - The field name to remove
    ///
    /// # Errors
    ///
    /// Returns an error if the index implementation does not support dynamic field
    /// deletion, or if discarding the field's data fails, which leaves the
    /// field and its data in place. Once the data without the field is
    /// published, implementations remove the field and return `Ok`, as
    /// [`rebuild_field`](Self::rebuild_field) does, also when cleaning up
    /// the replaced data fails afterwards or the storage sync after the
    /// publication does (Issue #1542).
    fn delete_field(&self, _name: &str) -> Result<()> {
        Err(crate::error::LaurusError::InvalidOperation(
            "This index implementation does not support dynamic field deletion".to_string(),
        ))
    }

    /// Rebuild an existing field's on-disk data under a new
    /// option/analyzer, in place (Issue #1081: `Engine::update_field`'s
    /// `Reindex`-classified lexical changes — e.g. a text field's
    /// `analyzer`, or `indexed: false -> true` for any lexical field type).
    ///
    /// Every segment is rebuilt so `name`'s postings/BKD points match the
    /// new setting; every other field is carried over unchanged.
    /// Implementations must leave the field's existing data completely
    /// untouched if the rebuild fails partway through (e.g. by writing new
    /// segments before atomically publishing them, mirroring how a normal
    /// segment merge already works).
    ///
    /// The field is re-derived from each document's stored value. A
    /// document without one, such as a document written while the field was
    /// not stored, has nothing to re-derive it from (Issue #1872):
    ///
    /// - when `option` indexes the field as its old option did (the same
    ///   type and analysis, so that only `doc_values`, `highlight_offsets`
    ///   or `stored` differ, or `indexed` is turned on), the document keeps
    ///   the field's existing terms, points and norms, as a document put
    ///   under `option` without storing the field would have them;
    /// - otherwise its data of the field is discarded, and counted in the
    ///   number returned.
    ///
    /// `Engine::update_field` classifies the change from the count: a
    /// rebuild that discards data is `Destructive`, and one that discards
    /// none is a `Reindex`, whether the field is stored or not (Issues #1872
    /// and #1889), except that turning `indexed` on for a field that is not
    /// stored stays `Destructive`. The engine records a `Destructive` field
    /// in the schema's `pending_reindex`.
    ///
    /// Each document's stored value of the field is converted to `option`
    /// before the field is rebuilt from it (Issue #1683), as a put to a
    /// field with `option` converts its value, except that a one-element
    /// array is unwrapped for a single-valued `option` and an empty array
    /// leaves no value: the documents written before a change of the
    /// field's type or `multi_valued` are rebuilt as documents written
    /// after it.
    ///
    /// # Arguments
    ///
    /// * `name` - The field name. Must already be configured.
    /// * `option` - The field's new option.
    /// * `analyzer` - The resolved analyzer to re-tokenize `name`'s stored
    ///   values with. `None` when the field is being switched to
    ///   `indexed: false`, or has no analyzer (non-text field types). The
    ///   inverted index uses it only when `option` is indexed, as its writer
    ///   indexes a field only then (Issue #1868).
    ///
    /// # Returns
    ///
    /// The number of live documents whose data of the field was discarded
    /// for want of a stored value. A rebuild to an option that does not
    /// index the field drops every document's terms and points by design,
    /// and counts none.
    ///
    /// # Errors
    ///
    /// The default implementation always errors, the same as
    /// [`Self::add_field`]/[`Self::delete_field`] (mirrors
    /// [`crate::vector::index::VectorIndex::rebuild_field`]'s contract on
    /// the vector side). Implementations also error if the rebuild itself
    /// fails, among others when a live document's stored value cannot be
    /// converted to `option`. The inverted index does not check that a
    /// field named `name` is registered; `Engine::update_field` checks its
    /// schema first.
    ///
    /// An error must mean that nothing changed. Once the rebuilt data is
    /// published, implementations return `Ok` even if cleaning up the data
    /// it replaced fails, because callers such as
    /// [`LexicalStore::rebuild_field`](crate::lexical::store::LexicalStore::rebuild_field)
    /// switch the field's analyzer only on `Ok`.
    fn rebuild_field(
        &self,
        _name: &str,
        _option: crate::lexical::core::field::FieldOption,
        _analyzer: Option<Arc<dyn Analyzer>>,
    ) -> Result<u64> {
        Err(crate::error::LaurusError::InvalidOperation(
            "This index implementation does not support rebuilding fields dynamically".to_string(),
        ))
    }

    /// Whether [`Self::rebuild_field`] to `option` would discard the data of
    /// a live document for want of a stored value, read without rebuilding
    /// (Issue #1872): what a dry run of the change reports.
    ///
    /// `pending_deleted` says which documents are deleted or replaced since
    /// the last commit, which the published segments do not show yet. The
    /// documents written since then are not read here: a writer answers for
    /// them
    /// ([`LexicalIndexWriter::rebuild_would_discard_uncommitted`]),
    /// as a field that is not stored gives them no stored value either
    /// (Issue #1889).
    ///
    /// # Errors
    ///
    /// The default implementation always errors, as [`Self::rebuild_field`]
    /// does, so that a dry run on an index that cannot rebuild does not
    /// report a lossless rebuild. Implementations also error if reading the
    /// index fails.
    fn rebuild_would_discard(
        &self,
        _name: &str,
        _option: &crate::lexical::core::field::FieldOption,
        _pending_deleted: &dyn Fn(u64) -> bool,
    ) -> Result<bool> {
        Err(crate::error::LaurusError::InvalidOperation(
            "This index implementation does not support rebuilding fields dynamically".to_string(),
        ))
    }

    /// Whether [`Self::rebuild_field`] to `option` can discard the data of a
    /// document without a stored value of the field, decided from the
    /// field's option in the index and `option` alone, without reading a
    /// document (Issue #1875): the test [`Self::rebuild_would_discard`]
    /// makes before it reads any. It holds when `option` indexes the field,
    /// and not as the field's option in the index does: with another
    /// analyzer, another type, `term_vectors` turned on, another
    /// `position_increment_gap` while both store positions, or
    /// `multi_valued` turned off.
    ///
    /// # Errors
    ///
    /// The default implementation always errors, as [`Self::rebuild_field`]
    /// does. Implementations also error if the index is closed.
    fn rebuild_may_discard(
        &self,
        _name: &str,
        _option: &crate::lexical::core::field::FieldOption,
    ) -> Result<bool> {
        Err(crate::error::LaurusError::InvalidOperation(
            "This index implementation does not support rebuilding fields dynamically".to_string(),
        ))
    }

    /// Whether a live document of the published segments holds data of the
    /// field `name`, a length of it (its terms or points) or a stored value
    /// of it (Issue #1902): what [`Self::delete_field`] would discard, read
    /// without changing anything, for a change of the field to a vector
    /// option.
    ///
    /// `pending_deleted` says which documents are deleted or replaced since
    /// the last commit, as in [`Self::rebuild_would_discard`]. The documents
    /// written since then are not read here: a writer answers for them
    /// ([`LexicalIndexWriter::field_holds_live_data_uncommitted`]).
    ///
    /// # Errors
    ///
    /// The default implementation always errors, so that an index that
    /// cannot tell does not report a field without data. Implementations
    /// also error if reading the index fails.
    fn field_holds_live_data(
        &self,
        _name: &str,
        _pending_deleted: &dyn Fn(u64) -> bool,
    ) -> Result<bool> {
        Err(crate::error::LaurusError::InvalidOperation(
            "This index implementation cannot tell whether a field holds data".to_string(),
        ))
    }

    /// The option each field's data in the index was written with, as the
    /// index read it when it was opened (Issue #1873), for the caller to
    /// compare with the options it opened the index with before anything is
    /// written under them.
    ///
    /// `None` when there is nothing to compare: the default, an index created
    /// by this open, an index that holds no segment, or one whose record an
    /// earlier build wrote without the options. A field whose recorded option
    /// cannot be read is left out.
    fn recorded_field_options(
        &self,
    ) -> Option<std::collections::BTreeMap<String, crate::lexical::core::field::FieldOption>> {
        None
    }

    /// Discard `name`'s data from the index, then register `name` under
    /// `option`, starting empty (Issue #1876): what `Engine::update_field`
    /// does to a field changed from a vector option to a lexical one.
    ///
    /// Unlike [`Self::rebuild_field`], nothing is re-derived from the stored
    /// values: the data is discarded as [`Self::delete_field`] discards it,
    /// also when `name` is not registered, so that data an earlier version
    /// left under the name does not come back. The caller commits any writer
    /// it holds first, since the data is discarded from the segments on
    /// storage.
    ///
    /// # Errors
    ///
    /// The default implementation always errors, as [`Self::rebuild_field`]
    /// does. Implementations also error if discarding the data fails, which
    /// must leave the index as it was. Once the data without the field is
    /// published, implementations register `name` and return `Ok`, as
    /// [`Self::delete_field`] does.
    fn recreate_field(
        &self,
        _name: &str,
        _option: crate::lexical::core::field::FieldOption,
    ) -> Result<()> {
        Err(crate::error::LaurusError::InvalidOperation(
            "This index implementation does not support recreating fields dynamically".to_string(),
        ))
    }

    /// Replace an existing field's option, without touching its data, for a
    /// `laurus::engine::schema::FieldChangeKind::MetadataOnly` change (Issue
    /// #1494): `stored`, or `indexed`, `doc_values` or `term_vectors` going
    /// from `true` to `false`, except `indexed` on Integer, Float, DateTime
    /// and Geo fields, which [`Self::rebuild_field`] changes (Issue #1868).
    ///
    /// Writers created afterwards write the field under the new option;
    /// documents already written keep what was written for them. A writer
    /// created before keeps the option it was created with, so the caller
    /// commits and drops any it caches first.
    ///
    /// # Errors
    ///
    /// The default implementation always errors, the same as
    /// [`Self::rebuild_field`]. Implementations also error if no field named
    /// `name` is registered. The inverted index also refuses a change of
    /// `indexed` on an Integer, Float, DateTime or Geo field, before or after
    /// the change, with `InvalidArgument`: their queries scan the stored
    /// documents of a segment without the field's BKD tree, so the change
    /// must rewrite every segment, or some would keep the tree and the
    /// others not.
    fn update_field_option(
        &self,
        _name: &str,
        _option: crate::lexical::core::field::FieldOption,
    ) -> Result<()> {
        Err(crate::error::LaurusError::InvalidOperation(
            "This index implementation does not support updating a field's option".to_string(),
        ))
    }
}

pub mod config;
pub mod factory;

pub mod inverted;
pub mod structures;
