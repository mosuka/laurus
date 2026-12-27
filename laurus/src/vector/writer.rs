//! Vector index writer trait and common types.
//!
//! This module defines the `VectorIndexWriter` trait which all vector index writer
//! implementations must follow. The primary implementations are:
//! - `HnswIndexWriter` in the `hnsw` module for approximate nearest neighbor search
//! - `FlatIndexWriter` in the `flat` module for exact search
//! - `IvfIndexWriter` in the `ivf` module for memory-efficient search

use async_trait::async_trait;

use crate::error::Result;
use crate::vector::core::token_pooling::PooledTokens;
use crate::vector::core::vector::Vector;
use serde::{Deserialize, Serialize};

/// One field's vectors for one document, as
/// [`VectorIndexWriter::add_prepared_document_vectors`] takes them: the
/// vectors as they were embedded, and, for a multi-vector field that pools,
/// the same vectors already pooled outside the writer (Issue #1429).
#[derive(Debug, Clone)]
pub struct FieldVectors {
    /// The field's name.
    pub field: String,
    /// The vectors as they were embedded.
    pub vectors: Vec<Vector>,
    /// [`Self::vectors`] pooled by
    /// [`TokenPooling::apply`](crate::vector::core::token_pooling::TokenPooling::apply)
    /// under the field's [`VectorIndex::token_pooling`](crate::vector::index::VectorIndex::token_pooling).
    /// A writer stores them as they are only when they were pooled the way
    /// it pools, and processes [`Self::vectors`] otherwise; writers that do
    /// not pool ignore them.
    pub pooled: Option<PooledTokens>,
}

impl FieldVectors {
    /// A field's vectors with nothing pooled in advance.
    ///
    /// # Arguments
    ///
    /// * `field` - The field's name.
    /// * `vectors` - The vectors as they were embedded.
    pub fn new(field: impl Into<String>, vectors: Vec<Vector>) -> Self {
        Self {
            field: field.into(),
            vectors,
            pooled: None,
        }
    }
}

/// Configuration for vector index writers common to all index types.
///
/// This configuration contains settings that are common across all vector index writer
/// implementations (Flat, HNSW, IVF), similar to `InvertedIndexWriterConfig` in the lexical module.
///
/// Type-specific settings (dimension, distance metric, HNSW parameters, etc.) are defined
/// in the respective index configs: `FlatIndexConfig`, `HnswIndexConfig`, `IvfIndexConfig`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorIndexWriterConfig {
    /// How many vectors a segmented index's writer buffers before
    /// [`VectorIndexWriter::flush_if_full`] writes them out as a segment. An
    /// index whose merges stop at fewer vectors than ten such buffers hold
    /// lowers it: a multi-vector index, which counts documents, to 1,638. A
    /// writer of a single file does not read it.
    pub max_buffered_vectors: usize,

    /// How many bytes, as [`VectorIndexWriter::estimated_memory_usage`]
    /// estimates them, a segmented index's writer buffers before
    /// [`VectorIndexWriter::flush_if_full`] writes them out as a segment. A
    /// writer of a single file does not read it.
    pub max_buffer_memory: usize,

    /// Segment name prefix.
    pub segment_prefix: String,

    /// Build index in parallel (when supported by the index type).
    pub parallel_build: bool,

    /// Memory limit for index construction (in bytes).
    /// If None, no explicit limit is enforced.
    pub memory_limit: Option<usize>,
}

impl VectorIndexWriterConfig {
    /// Whether a buffer of `vectors` vectors that takes `bytes` bytes
    /// reached a limit.
    pub(crate) fn buffer_is_full(&self, vectors: usize, bytes: usize) -> bool {
        vectors >= self.max_buffered_vectors || bytes >= self.max_buffer_memory
    }
}

impl Default for VectorIndexWriterConfig {
    fn default() -> Self {
        Self {
            // Ten full segments merge into one of the segment manager's
            // `max_vectors_per_segment`.
            max_buffered_vectors: 100_000,
            max_buffer_memory: 256 * 1024 * 1024, // 256 MiB
            segment_prefix: "segment".to_string(),
            parallel_build: true,
            memory_limit: None,
        }
    }
}

/// Trait for vector index writers.
///
/// This trait defines the common interface that all vector index writer implementations
/// must follow. Writers are responsible for:
/// - Building vector indexes from collections of vectors
/// - Adding vectors incrementally during construction
/// - Finalizing index construction
/// - Writing indexes to persistent storage
///
/// # Example
///
/// ```rust,no_run
/// use laurus::vector::index::hnsw::writer::HnswIndexWriter;
/// use laurus::vector::index::config::HnswIndexConfig;
/// use laurus::vector::writer::{VectorIndexWriter, VectorIndexWriterConfig};
/// use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
/// use laurus::storage::StorageConfig;
/// use std::sync::Arc;
///
/// let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
/// let index_config = HnswIndexConfig::default();
/// let writer_config = VectorIndexWriterConfig::default();
/// let mut writer = HnswIndexWriter::with_storage(index_config, writer_config, "test_index", storage).unwrap();
///
/// // Use VectorIndexWriter trait methods
/// // writer.add_vectors(vectors).unwrap();
/// // writer.finalize().unwrap();
/// // writer.write("my_index").unwrap();
/// ```
#[async_trait]
pub trait VectorIndexWriter: Send + Sync + std::fmt::Debug {
    /// Get the next available vector ID (for automatic ID assignment).
    fn next_vector_id(&self) -> u64;

    /// Build an index from a collection of vectors with field names.
    /// Each vector is a tuple of (vec_id, field_name, Vector).
    fn build(&mut self, vectors: Vec<(u64, String, Vector)>) -> Result<()>;

    /// Add vectors incrementally during construction.
    /// Each vector is a tuple of (vec_id, field_name, Vector).
    /// This allows field-specific vector search similar to lexical field search.
    fn add_vectors(&mut self, vectors: Vec<(u64, String, Vector)>) -> Result<()>;

    /// Add one document's vectors, grouped by field.
    ///
    /// Equivalent to [`Self::add_vectors`] with one `(doc_id, field_name,
    /// vector)` triple per vector, but carries each field name once, so a
    /// field holding many vectors per document (a MultiVector field's
    /// token vectors) does not allocate the name once per vector. The
    /// default implementation expands `fields` into those triples;
    /// writers that do not keep the name per vector override it.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - The document the vectors belong to.
    /// * `fields` - `(field_name, vectors)` pairs, one per field.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::add_vectors`] for the expanded
    /// triples.
    fn add_document_vectors(
        &mut self,
        doc_id: u64,
        fields: Vec<(String, Vec<Vector>)>,
    ) -> Result<()> {
        let vectors = fields
            .into_iter()
            .flat_map(|(field_name, vectors)| {
                vectors
                    .into_iter()
                    .map(move |vector| (doc_id, field_name.clone(), vector))
            })
            .collect();
        self.add_vectors(vectors)
    }

    /// Add one document's vectors as [`Self::add_document_vectors`] does,
    /// taking along token vectors the caller has already pooled (Issue
    /// #1429), so that pooling does not run while the writer is held.
    ///
    /// A writer that pools stores a field's [`FieldVectors::pooled`] as they
    /// are when they were pooled the way it pools, and pools
    /// [`FieldVectors::vectors`] itself otherwise. The default
    /// implementation ignores `pooled` and calls
    /// [`Self::add_document_vectors`].
    ///
    /// # Arguments
    ///
    /// * `doc_id` - The document the vectors belong to.
    /// * `fields` - One entry per field.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::add_document_vectors`].
    fn add_prepared_document_vectors(
        &mut self,
        doc_id: u64,
        fields: Vec<FieldVectors>,
    ) -> Result<()> {
        self.add_document_vectors(
            doc_id,
            fields
                .into_iter()
                .map(|field| (field.field, field.vectors))
                .collect(),
        )
    }

    /// Finalize the index construction.
    fn finalize(&mut self) -> Result<()>;

    /// Get build progress (0.0 to 1.0).
    fn progress(&self) -> f32;

    /// Get estimated memory usage.
    fn estimated_memory_usage(&self) -> usize;

    /// Get access to the stored vectors with field names.
    /// Returns a reference to the vectors with their field names stored in the writer.
    fn vectors(&self) -> &[(u64, String, Vector)];

    /// Write the index to storage.
    /// This method must be called after finalize() to persist the index.
    fn write(&self) -> Result<()>;

    /// Check if this writer has storage configured.
    fn has_storage(&self) -> bool;

    /// Write the buffered vectors out to storage when they fill the buffer
    /// (see [`VectorIndexWriterConfig`]), so that the writer's memory does
    /// not grow with what it takes between two commits (Issue #630).
    ///
    /// What is written stays a part of the writer's uncommitted changes: no
    /// reader sees it until a commit, and [`Self::rollback`] discards it. A
    /// store calls this before it accepts a document, not while it adds one,
    /// so that a failure rejects a document that has left no trace.
    ///
    /// The default does nothing, for a writer whose index is one file, which
    /// only a commit can write.
    ///
    /// # Errors
    ///
    /// Returns an error if writing fails. The writer then still buffers the
    /// vectors, for the next call or commit to write.
    fn flush_if_full(&mut self) -> Result<()> {
        Ok(())
    }

    /// Delete a document by its ID.
    ///
    /// This removes the document from the index buffer if it hasn't been finalized.
    fn delete_document(&mut self, doc_id: u64) -> Result<()>;

    /// Whether the writer holds changes that have not been written to storage
    /// yet (Issue #864).
    ///
    /// Unlike [`Self::pending_docs`] — which reports the number of *buffered
    /// documents* and is therefore `0` both for a clean just-committed writer
    /// and for a dirty writer whose buffer was emptied by deletions — this
    /// answers "would dropping the writer lose an uncommitted mutation?".
    /// Stores use it to skip the full index rewrite on a no-change commit of
    /// a retained writer, and to flush a dirty writer before dropping it in
    /// `optimize()`.
    ///
    /// The default implementation conservatively returns `true` (always
    /// commit). Writers that track a finalized flag should override it.
    fn has_pending_changes(&self) -> bool {
        true
    }

    /// Whether a live document this writer holds since its last commit
    /// holds a vector of the field `field` (Issue #1902): with
    /// [`VectorIndex::holds_live_vector`](crate::vector::index::VectorIndex::holds_live_vector),
    /// what a change that recreates the field empty would discard, read
    /// for a dry run, which does not commit.
    ///
    /// A document deleted since the commit is not live, also when a soft
    /// delete left its buffered copy in place.
    ///
    /// The default fails: a writer that cannot tell must not have its
    /// buffered vectors taken as none.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidOperation`](crate::error::LaurusError::InvalidOperation)
    /// by default, and an error when the field is unknown or its deletions
    /// cannot be read.
    fn holds_live_buffered_vector(&self, field: &str) -> Result<bool> {
        let _ = field;
        Err(crate::error::LaurusError::InvalidOperation(
            "this vector writer cannot tell whether it holds a vector of a field".to_string(),
        ))
    }

    /// Delete documents matching a metadata field value.
    ///
    /// This removes matching documents from the index buffer regarding the filtering criteria.
    /// Returns the number of documents removed.
    fn delete_documents(&mut self, field: &str, value: &str) -> Result<usize> {
        let _ = field;
        let _ = value;
        Err(crate::error::LaurusError::InvalidOperation(
            "delete_documents not implemented for this writer".to_string(),
        ))
    }

    /// Commit pending changes to the index.
    ///
    /// This method finalizes the index and writes it to storage.
    /// After commit, all changes are persisted and visible to readers.
    fn commit(&mut self) -> Result<()> {
        self.finalize()?;
        self.write()
    }

    /// Commit pending changes as the commit point of a store's commit
    /// (Issue #1810).
    ///
    /// Like [`Self::commit`], and a writer over a segmented index also
    /// writes the index's logical deletions and publishes its pending WAL
    /// checkpoint in the manifest save that registers the sealed segment, so
    /// the commit saves the manifest once. The index's
    /// [`persist_deletions`](crate::vector::index::VectorIndex::persist_deletions)
    /// then has nothing left to publish for it.
    ///
    /// The checkpoint covers every record applied to the index, so only the
    /// holder of the index's only writer may call this, after it recorded
    /// the checkpoint, as the vector store's commit does under its writer
    /// lock: a record buffered in another writer would be covered without
    /// being on storage.
    ///
    /// The default implementation calls [`Self::commit`].
    ///
    /// # Errors
    ///
    /// The same as [`Self::commit`]'s, and an error writing the deletions or
    /// saving the manifest. The writer can then be committed again.
    fn commit_publishing_checkpoint(&mut self) -> Result<()> {
        self.commit()
    }

    /// Add a value to the index, embedding it automatically if supported.
    ///
    /// The default implementation only accepts
    /// [`DataValue::Vector`](crate::data::DataValue::Vector) and converts it
    /// directly into an index vector. For non-vector inputs (e.g., text or
    /// bytes), the writer must be wrapped in an `EmbeddingVectorIndexWriter`,
    /// which overrides this method to embed the payload before indexing.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - The internal document ID to associate the vector with.
    /// * `field_name` - The name of the field being indexed.
    /// * `value` - The data value to index. In the default implementation only
    ///   the `Vector` variant is accepted; all other variants return an error.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument) if
    /// the value is not a `Vector` variant and auto-embedding is not supported.
    async fn add_value(
        &mut self,
        doc_id: u64,
        field_name: String,
        value: crate::data::DataValue,
    ) -> Result<()> {
        if let crate::data::DataValue::Vector(v) = value {
            self.add_vectors(vec![(doc_id, field_name, Vector::new(v))])
        } else {
            Err(crate::error::LaurusError::invalid_argument(
                "Auto-embedding not supported by this index writer. Wrap it in EmbeddingVectorIndexWriter.",
            ))
        }
    }

    /// Rollback pending changes.
    ///
    /// This method discards all pending changes that haven't been committed.
    fn rollback(&mut self) -> Result<()>;

    /// Get the number of pending documents not yet committed.
    fn pending_docs(&self) -> u64;

    /// Close the writer and release resources.
    fn close(&mut self) -> Result<()>;

    /// Check if the writer is closed.
    fn is_closed(&self) -> bool;

    /// Optimize the index.
    ///
    /// This method is optional and performs index-specific optimizations.
    /// Default implementation does nothing.
    fn optimize(&mut self) -> Result<()> {
        Ok(())
    }

    /// Build a reader from the written index.
    ///
    /// This method allows creating a reader directly from the writer,
    /// enabling the "write-then-read" workflow used in hybrid search.
    fn build_reader(&self) -> Result<std::sync::Arc<dyn crate::vector::reader::VectorIndexReader>>;
}
