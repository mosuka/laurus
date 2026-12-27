//! VectorStore: Simplified vector storage following LexicalStore pattern.
//!
//! This module provides a vector storage component with a simple 3-member structure:
//! - `index`: The underlying vector index
//! - `writer_cache`: Cached writer for write operations (`tokio::sync::Mutex`)
//! - `searcher_cache`: Cached searcher for search operations (`parking_lot::RwLock`)
//!
//! # Concurrency Strategy
//!
//! - **Searcher cache** holds the searcher in an `Arc`. A search takes it under a short
//!   lock (building it under the write lock on a cache miss) and runs without the lock,
//!   so searches proceed in parallel and a commit does not wait for the searches still
//!   running on the searcher it replaces.
//! - **Writer cache** is protected by a `tokio::sync::Mutex`. Embedding (potentially slow
//!   network I/O) and pooling are performed *outside* the lock. The engine takes the lock
//!   right before a put's WAL append and holds it until the put finished applying
//!   (Issue #1517), so the critical section is the WAL append, the lexical and
//!   document-store writes and the `delete + add_vectors` step, all synchronous; a delete
//!   takes it only when the index cannot delete softly.
//!
//! # Module Structure
//!
//! - [`config`] - Configuration types (VectorIndexConfig, VectorFieldConfig)
//! - [`embedding_writer`] - Embedding writer wrapper
//! - [`request`] - Search request types
//! - [`response`] - Search response types

pub mod config;
pub mod embedding_writer;
pub mod memory;
pub mod request;
pub mod response;

use std::cmp::Ordering;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::Arc;

use tokio::sync::{Mutex, MutexGuard};

use crate::data::{DataValue, Document};
use crate::embedding::embedder::{EmbedInput, EmbedRole, Embedder};
use crate::embedding::per_field::{PerFieldEmbedder, embed_field_tokens};
use crate::error::{LaurusError, Result};
use crate::storage::Storage;
use crate::vector::core::token_pooling::{PooledTokens, PoolingBudget, TokenPooling, pooled_count};
use crate::vector::core::vector::Vector;
use crate::vector::index::VectorIndex;
use crate::vector::index::config::VectorIndexTypeConfig;
use crate::vector::index::factory::VectorIndexFactory;
use crate::vector::search::filter_set::FilterSet;
use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};
use crate::vector::writer::{FieldVectors, VectorIndexWriter};

use self::config::VectorIndexConfig;
use self::request::{
    FieldSelector, QueryVector, VectorScoreMode, VectorSearchRequest, check_vector_min_score,
};
use self::response::{VectorHit, VectorSearchResults, VectorStats};

/// What [`VectorStore::rebuild_field`] does with the field's entry in the
/// store's [`PerFieldEmbedder`] (Issue #1354).
///
/// Every variant is a no-op when the store's embedder is not a
/// `PerFieldEmbedder`.
#[derive(Debug)]
pub enum FieldEmbedderChange {
    /// Leave the field's registration, if any, as it is. Used when neither
    /// the old nor the new option names a schema embedder, so an embedder
    /// registered directly through `EngineBuilder::embedder` is kept.
    Keep,
    /// Register this embedder for the field, replacing any registration.
    Register(Arc<dyn Embedder>),
    /// Remove the field's registration, so the field falls back to the
    /// `PerFieldEmbedder`'s default embedder. Used when the old option
    /// names a schema embedder and the new one does not; this also removes
    /// an embedder registered directly for the field.
    Unregister,
}

/// A simplified vector storage component following the LexicalStore pattern.
///
/// This structure mirrors `LexicalStore` with only 3 members:
/// - `index`: The underlying vector index
/// - `writer_cache`: Cached writer for write operations
/// - `searcher_cache`: Cached searcher for search operations
pub struct VectorStore {
    /// The underlying vector index.
    index: Box<dyn VectorIndex>,
    /// Cached writer (created on-demand).
    writer_cache: Mutex<Option<Box<dyn VectorIndexWriter>>>,
    /// Cached searcher (invalidated after commit/optimize), shared with the
    /// searches running on it (see [`Self::acquire_searcher`]).
    searcher_cache: parking_lot::RwLock<Option<Arc<dyn VectorIndexSearcher>>>,
    /// The collection-wide configuration this store was constructed with
    /// (Issue #948), retained so [`Self::add_field`] can build a properly
    /// parametrized [`VectorIndexTypeConfig`] (embedder, deletion policy)
    /// for a field added after construction. `None` for stores built via
    /// [`Self::with_index_type_config`] (the single-index constructor),
    /// which never had a collection-wide config to retain.
    config: Option<VectorIndexConfig>,
    /// Per-field relative scoring priority (Issue #1084), keyed by field
    /// name. Seeded from `config.fields` at construction and kept in sync
    /// by [`Self::add_field`]/[`Self::delete_field`]/[`Self::rebuild_field`].
    /// A field with no entry (including every field of a store built via
    /// [`Self::with_index_type_config`]) falls back to `1.0` in
    /// [`Self::base_weight_of`].
    base_weights: parking_lot::RwLock<HashMap<String, f32>>,
    /// Bounds the documents pooled at the same time before the writer
    /// lock is taken (Issue #1429; see [`Self::embed_fields`]).
    pooling_budget: PoolingBudget,
}

impl std::fmt::Debug for VectorStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VectorStore")
            .field("index", &self.index)
            .finish()
    }
}

/// Where a document stands in the ranking of a search.
///
/// The score is what a caller sees, filters by and combines, but many
/// distances can share one (see
/// [`DistanceMetric::distance_to_similarity`](crate::vector::core::distance::DistanceMetric::distance_to_similarity)),
/// so the distance decides between equal scores (Issue #2081).
#[derive(Debug, Clone, Copy)]
struct Rank {
    /// The score, higher is better.
    score: f32,
    /// The distance to the nearest query vector, lower is better. Only
    /// distances of the same metric compare: between fields with different
    /// ones, the order of a tie is stable but says nothing.
    distance: f32,
}

impl Rank {
    /// The order of a ranking: the higher score, then the lower distance.
    fn best_first(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.distance.total_cmp(&other.distance))
    }
}

/// Record `rank` as the rank of `doc_id` in `best`, unless it already has
/// one that is as good.
fn keep_best(best: &mut HashMap<u64, Rank>, doc_id: u64, rank: Rank) {
    match best.entry(doc_id) {
        Entry::Occupied(mut entry) => {
            if rank.best_first(entry.get()).is_lt() {
                entry.insert(rank);
            }
        }
        Entry::Vacant(entry) => {
            entry.insert(rank);
        }
    }
}

impl VectorStore {
    /// Create a new vector store with the given storage and high-level configuration.
    ///
    /// This constructor is compatible with Engine and accepts VectorIndexConfig.
    /// Every vector field gets its own independent sub-index (Issue
    /// [#948](https://github.com/mosuka/laurus/issues/948)) via
    /// [`VectorIndexConfig::field_index_configs`] and
    /// [`VectorIndexFactory::open_or_create_multi_field`] -- this replaces
    /// the old behavior of collapsing every field down to whichever one
    /// happened to come first out of `config.fields` (a `HashMap`, so
    /// non-deterministic), which silently discarded every other field's
    /// dimension, distance metric, and HNSW parameters, and could corrupt
    /// data when one document had vectors in more than one field.
    ///
    /// # Arguments
    ///
    /// * `storage` - The storage backend for persisting index data
    /// * `config` - High-level configuration (compatible with Engine)
    ///
    /// # Returns
    ///
    /// Returns a new `VectorStore` instance.
    pub fn new(storage: Arc<dyn Storage>, config: VectorIndexConfig) -> Result<Self> {
        let field_configs = config.field_index_configs();
        let index = VectorIndexFactory::open_or_create_multi_field(
            storage,
            &field_configs,
            config.embedder.clone(),
        )?;
        let base_weights = config
            .fields
            .iter()
            .filter_map(|(name, field_config)| {
                field_config
                    .vector
                    .as_ref()
                    .map(|opt| (name.clone(), Self::sanitize_base_weight(opt.base_weight())))
            })
            .collect();
        Ok(Self {
            index: Box::new(index),
            writer_cache: Mutex::new(None),
            searcher_cache: parking_lot::RwLock::new(None),
            config: Some(config),
            base_weights: parking_lot::RwLock::new(base_weights),
            pooling_budget: PoolingBudget::for_this_machine(),
        })
    }

    /// Create a new vector store with explicit index type configuration.
    ///
    /// This is a lower-level constructor for when you have a specific
    /// VectorIndexTypeConfig.
    ///
    /// # Arguments
    ///
    /// * `storage` - The storage backend for persisting index data
    /// * `config` - Configuration for the vector index (Flat, HNSW, or IVF)
    ///
    /// # Returns
    ///
    /// Returns a new `VectorStore` instance.
    pub fn with_index_type_config(
        storage: Arc<dyn Storage>,
        config: VectorIndexTypeConfig,
    ) -> Result<Self> {
        let index = VectorIndexFactory::open_or_create(storage, "vector_index", config)?;
        Ok(Self {
            index,
            writer_cache: Mutex::new(None),
            searcher_cache: parking_lot::RwLock::new(None),
            config: None,
            base_weights: parking_lot::RwLock::new(HashMap::new()),
            pooling_budget: PoolingBudget::for_this_machine(),
        })
    }

    /// Upsert a document by its internal ID.
    ///
    /// This method first deletes any existing vectors for the given `doc_id`,
    /// then iterates over all fields in the document and passes each field value
    /// to the writer's [`add_value()`](crate::vector::writer::VectorIndexWriter::add_value)
    /// method, which handles embedding automatically when the writer is wrapped
    /// in an `EmbeddingVectorIndexWriter`.
    ///
    /// It is primarily used during WAL recovery where the internal ID
    /// is already known.
    ///
    /// A thin wrapper over [`Self::embed_document`] followed by
    /// [`Self::write_vectors`] (Issue #1326): callers that must not mutate
    /// anything else until embedding is known to succeed — `Engine::index_internal`
    /// before its WAL append, and `Engine::recover` before replaying a
    /// record's other side effects — call the two phases directly instead.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - The internal document ID.
    /// * `doc` - The document whose fields will be indexed as vectors.
    ///
    /// # Errors
    ///
    /// Returns an error if obtaining/creating the writer fails, if deleting the
    /// existing document fails, or if adding any field value fails.
    pub async fn upsert_document_by_internal_id(&self, doc_id: u64, doc: Document) -> Result<()> {
        let vectors = self.embed_document(&doc).await?;
        self.write_vectors(doc_id, vectors).await
    }

    /// Embed every vector-field value in `doc`, with no lock held.
    ///
    /// This is Phase 1 of the former single-method `upsert_document_by_internal_id`
    /// (Issue #1326), split out so a caller can run it *before* taking any
    /// action that would be hard to undo — a WAL append, a prior version's
    /// deletion — so that a document this store cannot apply leaves no
    /// trace anywhere. Also validates the resulting vectors against this
    /// index's configured field shapes, which used to be checked only deep
    /// inside the writer, after such side effects had already happened.
    ///
    /// # Arguments
    ///
    /// * `doc` - The document whose vector-field values will be embedded.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] if a field's embedder does
    /// not support the given input type, if a value names a field this
    /// index has no configuration for, or if a vector's dimension or values
    /// are invalid for its field. Returns the embedder's own error if the
    /// embedding call itself fails (e.g. a remote embedder is unreachable).
    ///
    /// # Returns
    ///
    /// One `(field_name, vectors)` pair per vector field of `doc`: the
    /// field's single vector, or a MultiVector field's token vectors in
    /// order. Each field name is carried once rather than once per token
    /// vector (Issue #1406).
    pub async fn embed_document(&self, doc: &Document) -> Result<Vec<(String, Vec<Vector>)>> {
        let fields: Vec<(&str, &DataValue)> = doc
            .fields
            .iter()
            .map(|(name, val)| (name.as_str(), val))
            .collect();
        self.embed_raw(&fields).await
    }

    /// [`Self::embed_document`] for already-borrowed `(field_name, value)`
    /// pairs instead of a whole `Document`, followed by pooling every
    /// multi-vector field that pools (Issue #1429; see [`Self::prepare`]),
    /// so that [`Self::write_prepared`] only has to buffer the result.
    ///
    /// Lets a caller that already knows which of a larger document's fields
    /// are vector fields (the engine, via its schema) embed them without
    /// first cloning those fields' values into a throwaway vector-only
    /// `Document` (Issue #1416) — for a `MultiVector` field, that clone
    /// copies every token's `Vec<f32>`.
    ///
    /// # Errors
    ///
    /// The same as [`Self::embed_document`]'s.
    pub(crate) async fn embed_fields(
        &self,
        fields: &[(&str, &DataValue)],
    ) -> Result<Vec<FieldVectors>> {
        let embedded = self.embed_raw(fields).await?;
        Ok(self.prepare(embedded).await)
    }

    /// Embed and validate `(field_name, value)` pairs: the body of
    /// [`Self::embed_document`].
    async fn embed_raw(&self, fields: &[(&str, &DataValue)]) -> Result<Vec<(String, Vec<Vector>)>> {
        // Phase 1: Embed all fields OUTSIDE the lock.
        // This allows multiple concurrent upserts to perform embedding in parallel
        // rather than being serialized by the writer Mutex.
        let embedder = self.index.embedder();
        let late_interaction_fields = self.index.late_interaction_fields();
        let mut embedded_fields: Vec<(String, Vec<Vector>)> = Vec::with_capacity(fields.len());

        for (field_name, value) in fields {
            let field_name = *field_name;
            let value = *value;
            // A multi-vector field takes exactly a token-vector array, and
            // only a multi-vector field takes one (Issue #1177). Checked
            // here as well as in the engine's coercion: this store is public,
            // and a WAL record written before a field changed kind can carry
            // the old shape.
            let multi_vector = late_interaction_fields.contains(field_name);
            let vectors = match value {
                DataValue::VectorArray(vectors) if multi_vector => {
                    Self::check_token_vector_count(field_name, vectors.len())?;
                    vectors.iter().map(|v| Vector::new(v.clone())).collect()
                }
                DataValue::VectorArray(_) => {
                    return Err(LaurusError::invalid_argument(format!(
                        "field '{field_name}' is not a MultiVector field; only MultiVector \
                         fields accept an array of token vectors"
                    )));
                }
                DataValue::Text(text) if multi_vector => {
                    Self::embed_tokens(&embedder, field_name, EmbedInput::Text(text)).await?
                }
                DataValue::Bytes(bytes, mime) if multi_vector => {
                    Self::embed_tokens(
                        &embedder,
                        field_name,
                        EmbedInput::Bytes(bytes, mime.as_deref()),
                    )
                    .await?
                }
                _ if multi_vector => {
                    return Err(LaurusError::invalid_argument(format!(
                        "MultiVector field '{field_name}' accepts only an array of token vectors \
                         or a value for its token-level embedder"
                    )));
                }
                DataValue::Vector(v) => vec![Vector::new(v.clone())],
                DataValue::Text(_) | DataValue::Bytes(_, _) => {
                    vec![Self::embed_value(&*embedder, field_name, value).await?]
                }
                _ => continue,
            };
            embedded_fields.push((field_name.to_string(), vectors));
        }

        // Validate every resulting vector against this index's configured
        // field shapes before returning (Issue #1326): a dimension mismatch,
        // an unknown field, or NaN/infinity used to be caught only inside
        // the writer's `validate_vectors`, by which point the WAL append and
        // any prior-version deletion had already happened. `field_dimensions()`
        // is empty for stores built via `with_index_type_config` (no field
        // boundaries to check against, e.g. standalone tests/benches) — the
        // writer's own validation remains the backstop for those, as today.
        let dims = self.index.field_dimensions();
        if !dims.is_empty() {
            for (field_name, vectors) in &embedded_fields {
                let Some(&expected_dim) = dims.get(field_name) else {
                    return Err(LaurusError::invalid_argument(format!(
                        "unknown vector field '{field_name}': no index configured for it"
                    )));
                };
                for vector in vectors {
                    if vector.dimension() != expected_dim {
                        return Err(LaurusError::invalid_argument(format!(
                            "vector for field '{field_name}' has dimension {}, expected {expected_dim}",
                            vector.dimension()
                        )));
                    }
                    if !vector.is_valid() {
                        return Err(LaurusError::invalid_argument(format!(
                            "vector for field '{field_name}' contains invalid values (NaN or infinity)"
                        )));
                    }
                }
            }
        }

        Ok(embedded_fields)
    }

    /// Write already-embedded vectors for `doc_id` (Phase 2 of the former
    /// single-method `upsert_document_by_internal_id`, Issue #1326).
    ///
    /// Pools the token vectors of every multi-vector field that pools (see
    /// `Self::prepare`), then acquires the writer lock, deletes any
    /// existing vectors for `doc_id`, and adds the given ones. Callers are
    /// expected to have produced `fields` via [`Self::embed_document`],
    /// which has already validated them; this phase performs no further
    /// validation of its own.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - The internal document ID.
    /// * `fields` - `(field_name, vectors)` pairs as returned by
    ///   [`Self::embed_document`], already embedded and validated.
    ///
    /// # Errors
    ///
    /// Returns an error if obtaining/creating the writer fails, or if
    /// deleting the existing document or adding the new vectors fails.
    pub async fn write_vectors(
        &self,
        doc_id: u64,
        fields: Vec<(String, Vec<Vector>)>,
    ) -> Result<()> {
        let prepared = self.prepare(fields).await;
        self.write_prepared(doc_id, prepared).await
    }

    /// [`Self::write_vectors`] for fields [`Self::embed_fields`] has already
    /// embedded and pooled: only this step holds the writer lock.
    ///
    /// # Errors
    ///
    /// The same as [`Self::write_vectors`]'s.
    pub(crate) async fn write_prepared(
        &self,
        doc_id: u64,
        fields: Vec<FieldVectors>,
    ) -> Result<()> {
        // Phase 2: Acquire lock and write pre-computed vectors (sync-only).
        let mut writer = self.lock_writer().await?;
        writer.flush_if_full()?;
        writer.write_prepared(doc_id, fields)
    }

    /// Request the writer lock, for crate-internal tests that hold it as a
    /// running commit does, or queue for it: the lock is fair, so it is
    /// handed to waiters in the order they requested it.
    #[cfg(test)]
    pub(crate) fn lock_writer_for_tests(
        &self,
    ) -> impl std::future::Future<
        Output = tokio::sync::MutexGuard<'_, Option<Box<dyn VectorIndexWriter>>>,
    > + '_ {
        self.writer_cache.lock()
    }

    /// Whether the writer lock is free, for crate-internal tests: takes it
    /// and releases it at once if so.
    #[cfg(test)]
    pub(crate) fn writer_lock_is_free_for_tests(&self) -> bool {
        self.writer_cache.try_lock().is_ok()
    }

    /// Hold the searcher cache's read lock, as a search does while it takes
    /// the cached searcher, for crate-internal tests.
    #[cfg(test)]
    pub(crate) fn read_searcher_cache_for_tests(
        &self,
    ) -> parking_lot::RwLockReadGuard<'_, Option<Arc<dyn VectorIndexSearcher>>> {
        self.searcher_cache.read()
    }

    /// Lock the writer for a put, creating it if there is none (Issues
    /// #1479, #1517).
    ///
    /// `Engine::index_internal` takes it before the put's WAL append (one
    /// record, Issue #1522) and holds it until the put finished applying,
    /// so nothing after that append
    /// waits: a put cancelled while it waits here has written nothing.
    /// Creating the writer is where a field the index cannot build with
    /// fails (an HNSW `m` below 2, or a product quantizer `subvector_count`
    /// that does not fit the dimension, Issue #1491, which a schema
    /// persisted before the field checks can hold); failing after the WAL
    /// append left a record that every later open replayed into the same
    /// error.
    ///
    /// # Errors
    ///
    /// Returns an error if creating the writer fails.
    pub(crate) async fn lock_writer(&self) -> Result<VectorWriteLock<'_>> {
        let mut writer = self.writer_cache.lock().await;
        self.cached_writer(&mut writer)?;
        Ok(VectorWriteLock {
            store: self,
            soft_delete: self.index.supports_soft_delete(),
            writer: Some(writer),
            searcher_stale: false,
        })
    }

    /// Lock what deleting documents needs (Issue #1517): nothing when the
    /// index supports soft deletion (Issue #624), which takes no writer
    /// lock and so does not wait for a commit, and otherwise the writer,
    /// created if there is none.
    ///
    /// `Engine::delete_documents` takes it before the first delete's WAL
    /// append, as [`Self::lock_writer`] is taken for a put.
    ///
    /// # Errors
    ///
    /// Returns an error if creating the writer fails.
    pub(crate) async fn lock_writer_for_delete(&self) -> Result<VectorWriteLock<'_>> {
        if self.index.supports_soft_delete() {
            return Ok(VectorWriteLock {
                store: self,
                soft_delete: true,
                writer: None,
                searcher_stale: false,
            });
        }
        let mut writer = self.writer_cache.lock().await;
        self.cached_writer(&mut writer)?;
        Ok(VectorWriteLock {
            store: self,
            soft_delete: false,
            writer: Some(writer),
            searcher_stale: false,
        })
    }

    /// The writer cached in `slot` (the content of [`Self::writer_cache`]),
    /// created first if there is none.
    ///
    /// # Errors
    ///
    /// Returns an error if creating the writer fails.
    fn cached_writer<'a>(
        &self,
        slot: &'a mut Option<Box<dyn VectorIndexWriter>>,
    ) -> Result<&'a mut dyn VectorIndexWriter> {
        if slot.is_none() {
            *slot = Some(self.index.writer()?);
        }
        Ok(slot.as_deref_mut().expect("the writer was created above"))
    }

    /// Pool, before the writer lock is taken, the token vectors of every
    /// multi-vector field whose index pools (Issue #1429), so that
    /// concurrent puts no longer pool one after another under the lock.
    ///
    /// The writer keeps the pooled vectors only when the field still pools
    /// the same way when it buffers them, and pools the embedded vectors
    /// itself otherwise, so a field changed in between is handled exactly
    /// as before. Pooling never fails a document: whatever goes wrong here
    /// leaves the field without pooled vectors.
    async fn prepare(&self, fields: Vec<(String, Vec<Vector>)>) -> Vec<FieldVectors> {
        let mut prepared = Vec::with_capacity(fields.len());
        for (field, vectors) in fields {
            let pooled = match self.index.token_pooling(&field) {
                Some(pooling) => self.pool_before_writer(pooling, &vectors).await,
                None => None,
            };
            prepared.push(FieldVectors {
                field,
                vectors,
                pooled,
            });
        }
        prepared
    }

    /// Pool one field's token vectors within [`Self::pooling_budget`]. Under
    /// a tokio runtime (the `native` feature), the pooling runs on the
    /// blocking pool, so documents pooled at the same time do not hold up
    /// the runtime's workers; elsewhere it runs inline.
    async fn pool_before_writer(
        &self,
        pooling: TokenPooling,
        vectors: &[Vector],
    ) -> Option<PooledTokens> {
        if pooled_count(vectors.len(), pooling.factor()) == vectors.len() {
            return None;
        }
        let permit = self
            .pooling_budget
            .acquire(vectors.len(), pooling.dimension())
            .await;
        #[cfg(feature = "native")]
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            // Clones the rows' `Arc`s, not their values. The permit moves
            // along, so a put cancelled while it waits still holds the
            // budget until the pooling ends.
            let vectors = vectors.to_vec();
            return runtime
                .spawn_blocking(move || {
                    let _permit = permit;
                    pooling.apply(&vectors)
                })
                .await
                .ok()
                .flatten();
        }
        let _permit = permit;
        pooling.apply(vectors)
    }

    /// Embed a multi-vector field's value into token vectors with the
    /// field's token-level embedder, as a document (Issue #1349).
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] when the field has no
    /// token-level embedder or the embedder produces no or too many
    /// vectors, and the embedder's error when embedding fails.
    async fn embed_tokens(
        embedder: &Arc<dyn Embedder>,
        field_name: &str,
        input: EmbedInput<'_>,
    ) -> Result<Vec<Vector>> {
        let tokens = embed_field_tokens(
            embedder,
            field_name,
            std::slice::from_ref(&input),
            EmbedRole::Document,
        )
        .await?
        .swap_remove(0);
        Self::check_token_vector_count(field_name, tokens.len())?;
        Ok(tokens)
    }

    /// Reject a token-vector array that is empty or longer than a document
    /// may hold; each vector's dimension and values are checked with every
    /// other vector in [`Self::embed_document`].
    fn check_token_vector_count(field_name: &str, count: usize) -> Result<()> {
        use crate::vector::core::field::MultiVectorOption;

        if count == 0 {
            return Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': a multi-vector value needs at least one vector"
            )));
        }
        if count > MultiVectorOption::MAX_VECTORS_PER_DOCUMENT {
            return Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': a multi-vector value holds at most {} vectors, got {count}",
                MultiVectorOption::MAX_VECTORS_PER_DOCUMENT
            )));
        }
        Ok(())
    }

    /// Validate input and embed a single field value into a vector.
    ///
    /// This is a helper extracted from `EmbeddingVectorIndexWriter::add_value()`
    /// to allow embedding to happen outside the writer lock.
    ///
    /// # Arguments
    ///
    /// * `embedder` - The embedder to use for converting content to vectors.
    /// * `field_name` - The name of the field being embedded.
    /// * `value` - The data value to embed (must be `Text` or `Bytes`).
    ///
    /// # Errors
    ///
    /// Returns an error if the embedder does not support the input type or if
    /// the embedding operation fails.
    async fn embed_value(
        embedder: &dyn Embedder,
        field_name: &str,
        value: &DataValue,
    ) -> Result<Vector> {
        // Validate input type compatibility
        match value {
            DataValue::Text(_) if !embedder.supports_text() => {
                return Err(LaurusError::invalid_argument(format!(
                    "Embedder '{}' does not support text input",
                    embedder.name()
                )));
            }
            DataValue::Bytes(_, mime)
                if !embedder.supports_image()
                    && mime.as_ref().is_some_and(|m| m.starts_with("image/")) =>
            {
                return Err(LaurusError::invalid_argument(format!(
                    "Embedder '{}' does not support image input",
                    embedder.name()
                )));
            }
            _ => {}
        }

        // Prepare owned data for the embed call
        let (text_owned, bytes_owned, mime_owned) = match value {
            DataValue::Text(t) => (Some(t.clone()), None, None),
            DataValue::Bytes(b, m) => (None, Some(b.clone()), m.clone()),
            _ => {
                return Err(LaurusError::invalid_argument(
                    "Unsupported data type for embedding",
                ));
            }
        };

        let input = if let Some(ref text) = text_owned {
            EmbedInput::Text(text)
        } else if let Some(ref bytes) = bytes_owned {
            EmbedInput::Bytes(bytes, mime_owned.as_deref())
        } else {
            return Err(LaurusError::internal("Unreachable state in embed_value"));
        };

        // Use field-specific embedder if PerFieldEmbedder, otherwise default.
        if let Some(per_field) = embedder.as_any().downcast_ref::<PerFieldEmbedder>() {
            per_field.embed_field(field_name, &input).await
        } else {
            embedder.embed(&input).await
        }
    }

    /// Delete a document by its internal ID.
    ///
    /// Marks it deleted when the index supports soft deletion, and drops
    /// the cached searcher, and otherwise obtains (or creates) the cached
    /// writer and removes all vectors associated with the given `doc_id`
    /// from the index buffer.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - The internal document ID to delete.
    ///
    /// # Errors
    ///
    /// Returns an error if obtaining/creating the writer fails or if the
    /// underlying delete operation fails.
    pub async fn delete_document_by_internal_id(&self, doc_id: u64) -> Result<()> {
        self.lock_writer_for_delete()
            .await?
            .delete_document_by_internal_id(doc_id)
    }

    /// Commit any pending changes to the index.
    ///
    /// If a cached writer exists, this method calls
    /// [`commit_publishing_checkpoint()`](crate::vector::writer::VectorIndexWriter::commit_publishing_checkpoint)
    /// on it, which finalizes the index and writes it to storage; a
    /// segmented index also writes its deletions and publishes its WAL
    /// checkpoint in the manifest save that registers the sealed segment
    /// (Issue #1810). It then persists the deletions of what sealed nothing,
    /// syncs the underlying storage to ensure all file metadata is flushed to
    /// disk, refreshes the index metadata, and invalidates the searcher cache
    /// so that subsequent searches see the committed data.
    ///
    /// When the index opts in via
    /// [`VectorIndex::retain_writer_after_commit`] (Issue #572 / #864), the
    /// committed writer stays in the cache — its in-memory state is
    /// equivalent to the file it just wrote — so the first upsert after the
    /// commit does not reload the whole index from storage. The cache is
    /// still dropped when auto-compaction ran or failed: compaction rewrites
    /// the index through a fresh writer and clears the deletion bitmap, so a
    /// retained writer would resurrect the physically reclaimed vectors on
    /// its next commit. The writer-cache lock is held across the whole
    /// ladder so a concurrent upsert cannot interleave with the commit.
    ///
    /// A failed automatic merge or compaction does not fail the commit
    /// (Issue #1500): it runs after the commit's changes and WAL checkpoint
    /// are durable, so it is logged as a warning and retried by the next
    /// commit.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer commit, deletion persistence, storage
    /// sync, or index refresh fails. The cached searcher is dropped on every
    /// return, so the next search sees whatever a failed commit had already
    /// published (Issue #1435).
    pub async fn commit(&self) -> Result<()> {
        self.commit_with_checkpoint(None, || Ok(())).await
    }

    /// [`Self::commit`], publishing `wal_seq` as the WAL checkpoint (Issue
    /// #1499).
    ///
    /// The engine's commit ladder passes its watermark: every WAL record at
    /// or below it was applied to this store before this call. It is
    /// recorded as the pending checkpoint inside the writer lock, before the
    /// flush, so it is published by this commit's own manifest saves, the
    /// one that registers a field's sealed segment or the deletion
    /// persistence of a field that sealed nothing (Issue #1810), and never
    /// by a concurrent commit that already wrote its deletion bitmap: a soft
    /// delete takes no writer lock, and a checkpoint raised between another
    /// commit's bitmap write and its publish could cover a delete that
    /// bitmap does not hold.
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
    /// The same as [`Self::commit`]'s, and an error recording the checkpoint.
    pub(crate) async fn commit_through(
        &self,
        wal_seq: u64,
        flush_wal: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        self.commit_with_checkpoint(Some(wal_seq), flush_wal).await
    }

    /// The body of [`Self::commit`] and [`Self::commit_through`].
    async fn commit_with_checkpoint(
        &self,
        wal_seq: Option<u64>,
        flush_wal: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let mut writer_guard = self.writer_cache.lock().await;
        flush_wal()?;
        if let Some(wal_seq) = wal_seq {
            self.index.set_last_wal_seq(wal_seq)?;
        }
        // The commit calls finalize() then write() to persist to storage. A
        // retained writer with no pending changes is skipped — its state was
        // already captured by the previous finalize+write, so re-committing
        // would only rewrite an identical index file. This writer is the
        // index's only one, and the checkpoint is recorded above, so its
        // commit may publish the checkpoint in the save that registers each
        // field's sealed segment: one save per field (Issue #1810).
        let flush_result = match writer_guard.as_mut() {
            Some(writer) if writer.has_pending_changes() => writer.commit_publishing_checkpoint(),
            _ => Ok(()),
        };
        // A FAILED flush must keep the writer cached (#882 review, the #875
        // lesson): its buffered mutations are the only in-process copy, and
        // the segmented index's pending WAL checkpoint may already cover
        // their sequence numbers — dropping the writer while a later
        // successful commit publishes that checkpoint would let recovery
        // skip records whose effects were silently discarded. The seal is
        // atomic (tmp+rename before manifest registration), and a failed
        // registration, or a failed write of the deletion bitmap before it,
        // leaves the segment manager's list and the published checkpoint
        // unchanged (Issues #1583, #1810), so a retry from the retained
        // writer is sound: it writes the segment again and registers it
        // once. With several vector fields, the fields whose commit
        // succeeded have sealed their segments and published their
        // checkpoints, and the multi-field writer has given them fresh
        // writers (Issue #1807), so only the fields that failed retry.
        if let Err(e) = flush_result {
            drop(writer_guard);
            self.drop_cached_searcher();
            return Err(e);
        }
        // Persist any pending logical deletions (Issue #624) so the deletion
        // bitmap survives restarts, and publish the WAL checkpoint, for each
        // field whose writer sealed nothing above; a field that sealed a
        // segment published both with it, so this writes the bitmap only if
        // a delete changed it since, and saves nothing (Issue #1810). The WAL
        // also records deletions, so this is a durability optimization
        // rather than the source of truth.
        let finished = match self.index.persist_deletions() {
            Ok(()) => {
                // Merge segments, and compact when the deletion ratio crosses
                // the configured threshold (Issue #782), so logically deleted
                // vectors are physically reclaimed rather than accumulating
                // indefinitely. This commit's changes and checkpoint are
                // durable by now, so a failed merge does not fail the commit
                // (Issue #1500): failing it would stop the engine before it
                // commits the documents and truncates the WAL, on every later
                // commit too while the cause stays. The next commit retries
                // a merge that published nothing; one whose manifest sync
                // failed after the publish has already taken effect (Issue
                // #1542).
                let compacted = match self.index.maybe_auto_compact() {
                    Ok(compacted) => compacted,
                    Err(e) => {
                        log::warn!(
                            "vector commit succeeded, but the automatic merge after it failed; \
                             a merge that published nothing is retried by the next commit \
                             with something to commit: {e}"
                        );
                        // A compaction that failed partway may already have
                        // rewritten the index and cleared the deletion
                        // bitmap behind the writer, as a finished one does.
                        true
                    }
                };
                if compacted || !self.index.retain_writer_after_commit() {
                    *writer_guard = None;
                }
                Ok(())
            }
            Err(e) => {
                // A failed persistence leaves the writer/disk agreement
                // unknown. Drop the cache so the next writer reloads ground
                // truth from storage (the pre-retention behavior on every
                // path), instead of retrying — or resurrecting from — a
                // stale writer.
                *writer_guard = None;
                Err(e)
            }
        };
        drop(writer_guard);
        let finished = finished
            // Sync the storage, so what the commit wrote, including the names
            // of the files it created, renamed or removed, survives a crash.
            .and_then(|()| self.index.storage().sync())
            .and_then(|()| self.index.refresh());
        // On the error paths too (Issue #1435): the flush above, or a merge
        // that failed partway, may already have changed the segment set,
        // and a searcher fixes its segment set when it is built, so keeping
        // it would hide those changes from every search until the next
        // successful commit.
        self.drop_cached_searcher();
        finished
    }

    /// Optimize the index for improved query performance.
    ///
    /// Delegates to the underlying [`VectorIndex::optimize()`] implementation
    /// and then invalidates the searcher cache so the next search creates a
    /// fresh searcher reflecting the optimized state.
    ///
    /// The cached writer is committed first when it holds buffered documents
    /// (so optimization compacts the full state and nothing is lost), and the
    /// cache is dropped in every case: `optimize()` rewrites the index
    /// through a fresh writer and clears the deletion bitmap, so a writer
    /// retained across it would resurrect the physically reclaimed vectors
    /// on its next commit (Issue #864).
    ///
    /// # Errors
    ///
    /// Returns an error if flushing the cached writer or the underlying index
    /// optimization fails. The cached searcher is dropped on every return,
    /// as in [`Self::commit`] (Issue #1435).
    pub async fn optimize(&self) -> Result<()> {
        let mut writer_guard = self.writer_cache.lock().await;
        // Flush uncommitted mutations first. `has_pending_changes` (not
        // `pending_docs`) is the gate: a writer whose buffer was emptied by
        // deletions has zero pending docs but still holds an uncommitted
        // delete-everything mutation that dropping would silently discard.
        let flush_result = match writer_guard.as_mut() {
            Some(writer) if writer.has_pending_changes() => writer.commit(),
            _ => Ok(()),
        };
        // A failed flush keeps the writer cached (#882 review / #875): its
        // buffered mutations are the only in-process copy and their WAL
        // records may already be inside the pending checkpoint's range. It
        // drops the cached searcher, as `commit` does (Issue #1435): the
        // multi-field writer commits the other fields after one fails, so a
        // failed flush may still have sealed segments.
        if let Err(e) = flush_result {
            drop(writer_guard);
            self.drop_cached_searcher();
            return Err(e);
        }
        // Drop the cache on success — optimize() rewrites the index through
        // a fresh writer and clears the deletion bitmap, so a retained
        // writer would resurrect reclaimed vectors (#864).
        *writer_guard = None;
        let optimized = self.index.optimize();
        drop(writer_guard);
        // Whatever the outcome (Issue #1435): the flush may have sealed new
        // segments, and an optimization that failed partway may already have
        // replaced some.
        self.drop_cached_searcher();
        optimized
    }

    /// Invalidate the searcher cache.
    ///
    /// Clears the cached searcher so that the next search operation creates a
    /// new one. This is useful after external writes that bypass this store's
    /// commit path.
    pub fn refresh(&self) -> Result<()> {
        self.drop_cached_searcher();
        Ok(())
    }

    /// The cached searcher, built and cached first if the cache is empty.
    ///
    /// The cache's lock is held only to clone the searcher's `Arc`, or to
    /// build and install one, and the caller searches without it (Issue
    /// #1842). A search that held the read lock while it ran could
    /// deadlock: a rayon worker waiting inside its segment fanout can steal
    /// another search on the same thread, whose read lock then waits behind
    /// a queued writer (`parking_lot`'s lock is task-fair), which waits for
    /// the first search. Lucene's `SearcherManager` and Tantivy's `Searcher`
    /// hand out a snapshot the same way.
    ///
    /// A searcher dropped from the cache while searches run on it stays
    /// valid: its segment readers were loaded when it was built, before a
    /// merge could delete their files (Issue #1678). Its deletions are not
    /// fixed: a soft delete marks the deletion bitmap it shares with the
    /// index, as it did while the cache held the searcher.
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
    fn acquire_searcher(&self) -> Result<Arc<dyn VectorIndexSearcher>> {
        if let Some(searcher) = self.searcher_cache.read().as_ref() {
            return Ok(Arc::clone(searcher));
        }
        let mut cache = self.searcher_cache.write();
        if let Some(searcher) = cache.as_ref() {
            return Ok(Arc::clone(searcher));
        }
        let searcher: Arc<dyn VectorIndexSearcher> = Arc::from(self.index.searcher()?);
        *cache = Some(Arc::clone(&searcher));
        Ok(searcher)
    }

    /// Drop the cached searcher, so that the next search builds one over
    /// the index's current state. The searches running on it keep it, and
    /// the last of them drops it.
    fn drop_cached_searcher(&self) {
        let searcher = self.searcher_cache.write().take();
        drop(searcher);
    }

    /// Warm the cached searcher so the first query does not pay its setup cost
    /// (Issue #677).
    ///
    /// Eagerly builds and caches the index searcher — which loads the reader
    /// (file → memory for `InMemory`, the offset table for `Mmap`) — and then
    /// invokes the searcher's
    /// [`warmup`](crate::vector::search::searcher::VectorIndexSearcher::warmup),
    /// which pre-faults the vector data read in place from every segment's
    /// mapped files into the OS page cache where applicable (the `Scalar8Bit`
    /// and `Float16` rows and the f32 rerank sidecar of HNSW, Flat and IVF
    /// fields in `Mmap` mode). This moves the searcher-construction and
    /// page-fault latency off the first query.
    ///
    /// Safe to call multiple times and from any index type (a no-op
    /// `warmup` for searchers that do not override it). Typically called once
    /// at startup via [`Engine::warmup`](crate::engine::Engine::warmup).
    ///
    /// # Errors
    ///
    /// Returns an error if building the searcher (reader load) fails.
    pub fn warmup(&self) -> Result<()> {
        // Under the write lock, as `acquire_searcher` builds. The cached
        // searcher can be warmed in place only while no search holds it
        // (`VectorIndexSearcher::warmup` takes `&mut self`); otherwise a new
        // one is built, warmed and cached. It reads the same files, so the
        // pages it faults in serve the old one too.
        let mut cache = self.searcher_cache.write();
        if let Some(searcher) = cache.as_mut().and_then(Arc::get_mut) {
            return searcher.warmup();
        }
        let mut searcher = self.index.searcher()?;
        searcher.warmup()?;
        *cache = Some(Arc::from(searcher));
        Ok(())
    }

    /// Execute a low-level vector similarity search.
    pub fn search_index(
        &self,
        request: &VectorIndexQuery,
    ) -> Result<crate::vector::search::searcher::VectorIndexQueryResults> {
        self.acquire_searcher()?.search(request)
    }

    /// Execute a high-level vector search (compatible with Engine).
    ///
    /// This method extracts query vectors from the
    /// [`VectorSearchQuery`](crate::vector::search::searcher::VectorSearchQuery)
    /// inside the request, performs a similarity search against the index, and
    /// aggregates the per-vector scores according to the requested
    /// [`score_mode`](crate::vector::search::searcher::VectorSearchParams::score_mode).
    /// Results are filtered by
    /// [`allowed_ids`](crate::vector::search::searcher::VectorSearchParams::allowed_ids)
    /// and
    /// [`min_score`](crate::vector::search::searcher::VectorSearchParams::min_score),
    /// sorted by descending score, and truncated to
    /// [`limit`](crate::vector::search::searcher::VectorSearchParams::limit).
    ///
    /// Field routing (Issue #676): each query vector is routed to a set of
    /// target fields. A query's own
    /// [`fields`](crate::vector::store::request::QueryVector::fields) take
    /// precedence; otherwise the request-level
    /// [`fields`](crate::vector::search::searcher::VectorSearchParams::fields)
    /// selectors apply ([`Exact`](crate::vector::store::request::FieldSelector::Exact)
    /// by name, [`Prefix`](crate::vector::store::request::FieldSelector::Prefix)
    /// resolved against the reader's field names). When neither is set, all
    /// indexed fields are searched (the default).
    ///
    /// The per-field candidate pool is widened by
    /// [`overfetch`](crate::vector::search::searcher::VectorSearchParams::overfetch)
    /// via
    /// `overfetch_top_k`
    /// (Issue #675) so the score-mode merge has headroom before the final
    /// truncation to `limit`.
    ///
    /// **Note:** The following request field is currently **ignored** by this
    /// implementation:
    /// - `VectorSearchQuery::Payloads` -- callers must embed payloads into
    ///   vectors before calling this method.
    ///
    /// # Arguments
    ///
    /// * `request` - The search request containing query vectors, filters, and
    ///   scoring options.
    ///
    /// # Returns
    ///
    /// A [`VectorSearchResults`] containing hits sorted by descending score.
    ///
    /// # Errors
    ///
    /// Returns an error if obtaining the searcher or executing the underlying
    /// index search fails, or if the query contains unresolved payloads.
    ///
    /// Returns [`LaurusError::InvalidArgument`]
    /// if a query vector's weight is not finite or is negative (`-0.0`
    /// included), or if the
    /// [`min_score`](crate::vector::search::searcher::VectorSearchParams::min_score)
    /// is not finite (Issue #1552), or if a query vector has a `NaN` or
    /// infinite component (Issue #1573), or if a query vector's dimension
    /// differs from a field it names or the request's
    /// [`fields`](crate::vector::search::searcher::VectorSearchParams::fields)
    /// pick for it (Issue #1575), whatever the index holds.
    pub fn search(&self, request: VectorSearchRequest) -> Result<VectorSearchResults> {
        self.search_impl(request, None)
    }

    /// Test-only variant of [`Self::search`] that lets the caller pin the
    /// multi-vector parallelisation threshold.
    ///
    /// When `parallel_threshold == 0` the multi-vector path always runs in
    /// parallel (when the `native` feature is on); when it is `usize::MAX`
    /// the path always runs serially. Production code goes through
    /// [`Self::search`], which uses the searcher's
    /// [`VectorIndexSearcher::parallel_threshold`] (default `4`).
    ///
    /// Issue [#710](https://github.com/mosuka/laurus/issues/710) Phase 1 of
    /// [#648](https://github.com/mosuka/laurus/issues/648); refactored in
    /// Phase 2 ([#712](https://github.com/mosuka/laurus/issues/712)) to
    /// dispatch through the trait method.
    #[doc(hidden)]
    pub fn search_with_threshold(
        &self,
        request: VectorSearchRequest,
        parallel_threshold: usize,
    ) -> Result<VectorSearchResults> {
        self.search_impl(request, Some(parallel_threshold))
    }

    /// Clamp a raw `base_weight` to a usable value (Issue #1084).
    ///
    /// `base_weight` is a multiplicative factor on similarity scores, so a
    /// non-positive or non-finite value would zero out, negate, or NaN-out
    /// every hit from the field. This also rescues indexes whose
    /// `schema.toml` already has `base_weight: 0.0` from a pre-#1084
    /// gRPC/REST-created schema (proto3's non-optional `float` used to
    /// default to `0.0`, silently distinct from core's `1.0` default).
    fn sanitize_base_weight(raw: f32) -> f32 {
        if raw.is_finite() && raw > 0.0 {
            raw
        } else {
            log::warn!(
                "base_weight must be a positive, finite value; got {raw}, falling back to 1.0"
            );
            1.0
        }
    }

    /// Look up a field's sanitized `base_weight`, defaulting to `1.0` when
    /// the field has no entry (schema-less fields, non-vector fields, and
    /// every field of a store built via [`Self::with_index_type_config`]).
    fn base_weight_of(&self, field: &str) -> f32 {
        self.base_weights.read().get(field).copied().unwrap_or(1.0)
    }

    /// Check that every query vector has the dimension of each field it is
    /// searched in (Issue #1575).
    ///
    /// The fields are resolved as the search resolves them
    /// ([`Self::resolve_target_fields`]): a query vector's own `fields`, else
    /// `selectors`. A field-less query vector is not checked, since the
    /// search matches it only to the fields of its own dimension. A name
    /// that is not a searchable vector field of this store (an unknown name,
    /// or a multi-vector field) is skipped and keeps the error the search
    /// gives it. A store built via [`Self::with_index_type_config`] has no
    /// per-field dimensions and is not checked, as for documents.
    ///
    /// # Arguments
    ///
    /// * `vectors` - The query vectors.
    /// * `selectors` - The request's field selectors
    ///   ([`VectorSearchParams::fields`](crate::vector::search::searcher::VectorSearchParams::fields)).
    /// * `describe` - Names the query vector at a position of `vectors` in
    ///   the error, e.g. `query vector 1`.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] naming the first query vector
    /// whose dimension differs from a field it is searched in, the field and
    /// both dimensions.
    pub(crate) fn check_query_dimensions(
        &self,
        vectors: &[QueryVector],
        selectors: Option<&[FieldSelector]>,
        describe: impl Fn(usize) -> String,
    ) -> Result<()> {
        if selectors.is_none() && vectors.iter().all(|qv| qv.fields.is_none()) {
            return Ok(());
        }
        let mut dims = self.index.field_dimensions();
        if dims.is_empty() {
            return Ok(());
        }
        for name in self.index.late_interaction_fields() {
            dims.remove(&name);
        }
        // A prefix expands over the searchable fields, as in `search_impl`,
        // which is the only use of their names.
        let has_prefix = selectors
            .is_some_and(|sels| sels.iter().any(|s| matches!(s, FieldSelector::Prefix(_))));
        let names: Vec<String> = if has_prefix {
            dims.keys().cloned().collect()
        } else {
            Vec::new()
        };
        for (i, qv) in vectors.iter().enumerate() {
            for field in Self::resolve_target_fields(qv, selectors, &names) {
                if let Some(&expected) = dims.get(&field)
                    && qv.vector.dimension() != expected
                {
                    return Err(LaurusError::invalid_argument(format!(
                        "{} has dimension {}, but field '{field}' has {expected}",
                        describe(i),
                        qv.vector.dimension()
                    )));
                }
            }
        }
        Ok(())
    }

    /// Resolve the set of vector fields a single query should be routed to
    /// (Issue #676).
    ///
    /// Precedence:
    /// 1. `QueryVector.fields` (per-query) when set — the engine populates
    ///    this from the field a DSL clause names (e.g. `image_vec:"..."`).
    /// 2. Otherwise `VectorSearchParams.fields` (request-level), resolving
    ///    [`FieldSelector::Exact`] directly and [`FieldSelector::Prefix`]
    ///    against `reader_field_names`.
    /// 3. Otherwise an empty `Vec`, meaning "search all fields" (the
    ///    historical behaviour — one query with `field_name = None`).
    ///
    /// `reader_field_names` is only consulted for `Prefix` selectors; the
    /// caller passes an empty slice when no `Prefix` is present.
    fn resolve_target_fields(
        qv: &QueryVector,
        params_fields: Option<&[FieldSelector]>,
        reader_field_names: &[String],
    ) -> Vec<String> {
        if let Some(fields) = &qv.fields {
            return fields.clone();
        }
        if let Some(selectors) = params_fields {
            let mut out = Vec::new();
            for selector in selectors {
                match selector {
                    FieldSelector::Exact(name) => out.push(name.clone()),
                    FieldSelector::Prefix(prefix) => out.extend(
                        reader_field_names
                            .iter()
                            .filter(|n| n.starts_with(prefix))
                            .cloned(),
                    ),
                }
            }
            return out;
        }
        Vec::new()
    }

    /// Select the top `limit` documents, best [`Rank`] first, breaking its
    /// ties by ascending doc id so that identical requests return the same
    /// order on every run (Issue #1456) -- as the late-interaction rescore
    /// does.
    ///
    /// A score that a weight or a sum took past the largest `f32` becomes
    /// that value, and ties there: an infinite score would turn into `NaN`
    /// when a hybrid search normalizes the list.
    fn select_top_k(mut ranked: Vec<(u64, Rank)>, limit: usize) -> Vec<VectorHit> {
        for (_, rank) in &mut ranked {
            rank.score = rank.score.clamp(0.0, f32::MAX);
        }
        let cmp =
            |a: &(u64, Rank), b: &(u64, Rank)| a.1.best_first(&b.1).then_with(|| a.0.cmp(&b.0));
        // A partial selection, when there is more than the limit asks for.
        if limit < ranked.len() {
            if limit > 0 {
                ranked.select_nth_unstable_by(limit - 1, cmp);
            }
            ranked.truncate(limit);
        }
        ranked.sort_unstable_by(cmp);
        ranked
            .into_iter()
            .map(|(doc_id, rank)| VectorHit {
                doc_id,
                score: rank.score,
                field_hits: vec![],
            })
            .collect()
    }

    /// Common implementation for [`Self::search`] and
    /// [`Self::search_with_threshold`].
    ///
    /// `threshold_override == None` uses the searcher's own
    /// [`VectorIndexSearcher::parallel_threshold`]; `Some(t)` pins the
    /// threshold for tests.
    fn search_impl(
        &self,
        request: VectorSearchRequest,
        threshold_override: Option<usize>,
    ) -> Result<VectorSearchResults> {
        use crate::vector::search::searcher::VectorSearchQuery;

        // Issues #1552 and #1573: checked before anything returns early, so
        // a direct caller gets the same answer whatever the index holds.
        check_vector_min_score(request.params.min_score)?;
        request.query.validate()?;

        let query_vectors = match &request.query {
            VectorSearchQuery::Vectors(vecs) => vecs,
            VectorSearchQuery::Payloads(_) => {
                return Err(crate::error::LaurusError::internal(
                    "VectorStore::search requires pre-embedded vectors; \
                     Payloads must be embedded before calling this method",
                ));
            }
        };
        // Issue #1575: also before anything returns early. The engine checks
        // every query vector itself, before its own early returns where it
        // can; this covers a direct caller.
        self.check_query_dimensions(query_vectors, request.params.fields.as_deref(), |i| {
            format!("query vector {i}")
        })?;

        if query_vectors.is_empty() {
            return Ok(VectorSearchResults::default());
        }

        let searcher = self.acquire_searcher()?;
        #[cfg(test)]
        test_hooks::run_in_search();

        // Resolve reader field names only when a Prefix selector is present
        // (Issue #676); Exact selectors and per-query fields need no lookup.
        let reader_field_names: Vec<String> = match &request.params.fields {
            Some(sels) if sels.iter().any(|s| matches!(s, FieldSelector::Prefix(_))) => {
                // Issue #948: `field_dimensions()` is an in-memory lookup,
                // so prefer it over building a full reader just to read
                // field names. Empty for index types that do not override
                // it (single-index `with_index_type_config` construction),
                // where the reader-based lookup below is still correct.
                let dims = self.index.field_dimensions();
                if !dims.is_empty() {
                    // Multi-vector fields are not search targets (Issue
                    // #1177), so a prefix never expands to one.
                    let late_interaction = self.index.late_interaction_fields();
                    dims.into_keys()
                        .filter(|name| !late_interaction.contains(name))
                        .collect()
                } else {
                    self.index.reader()?.field_names().unwrap_or_default()
                }
            }
            _ => Vec::new(),
        };

        // Build the filter-aware allow-set once (Issues #645 / #739), shared
        // (by Arc clone) across the 1 → N field expansion below and reused by
        // the inline Flat / IVF filters and the post-filter. The Engine path
        // hands us a pre-built `Arc<RoaringTreemap>` (`allowed_filter`) from the
        // lexical filter cache, which we wrap as a `FilterSet::Bitmap` without
        // copying; external callers pass `allowed_ids: Vec<u64>`, from which we
        // pick a representation by shape.
        let filter_set: Option<std::sync::Arc<FilterSet>> =
            if let Some(bitmap) = request.params.allowed_filter.as_ref() {
                Some(std::sync::Arc::new(FilterSet::from_bitmap(bitmap.clone())))
            } else {
                request
                    .params
                    .allowed_ids
                    .as_ref()
                    .map(|ids| std::sync::Arc::new(FilterSet::from_doc_ids(ids)))
            };

        // Expand each query vector to its target fields (Issue #676). A query
        // with no resolved fields searches all fields (`field_name = None`);
        // one targeting N fields becomes N index queries. `query_weights`
        // runs parallel to `index_queries` so per-query weights survive the
        // 1 → N expansion.
        let mut index_queries: Vec<VectorIndexQuery> = Vec::new();
        let mut query_weights: Vec<f32> = Vec::new();
        for qv in query_vectors {
            let targets = Self::resolve_target_fields(
                qv,
                request.params.fields.as_deref(),
                &reader_field_names,
            );
            let make = |field: Option<&str>| {
                let mut q = VectorIndexQuery::new(qv.vector.clone())
                    .top_k(request.params.overfetch_top_k());
                if let Some(field) = field {
                    q = q.field_name(field.to_string());
                }
                if let Some(factor) = request.params.rerank_factor {
                    q = q.rerank_factor(factor);
                }
                if let Some(ef) = request.params.ef_search {
                    q = q.ef_search(ef);
                }
                if let Some(ref f) = filter_set {
                    q = q.filter(f.clone());
                }
                q
            };
            if targets.is_empty() {
                // Field-less fanout search (Issue #676): no single field is
                // known here, so `base_weight` cannot be applied (Issue
                // #1084 leaves this out of scope — see the store-level doc
                // comment on `base_weights`).
                index_queries.push(make(None));
                query_weights.push(qv.weight);
            } else {
                for field in &targets {
                    index_queries.push(make(Some(field)));
                    // Kept finite: an overflow to infinity, times a
                    // similarity of 0, would be `NaN`.
                    let weight = qv.weight * self.base_weight_of(field);
                    query_weights.push(weight.min(f32::MAX));
                }
            }
        }

        // Fast path: a single index query (one query vector routed to one or
        // no specific field) — skip HashMap aggregation.
        if index_queries.len() == 1 {
            let weight = query_weights[0];
            let results = searcher.search(&index_queries[0])?;
            let field_less = index_queries[0].field_name.is_none();

            let mut ranked: Vec<(u64, Rank)> = results
                .results
                .into_iter()
                .filter(|r| {
                    if let Some(ref allowed) = filter_set
                        && !allowed.contains(r.doc_id)
                    {
                        return false;
                    }
                    r.similarity >= request.params.min_score
                })
                .map(|r| {
                    let rank = Rank {
                        score: r.similarity * weight,
                        distance: r.distance,
                    };
                    (r.doc_id, rank)
                })
                .collect();

            // Issue #1343: a field-less query run on a single-index store
            // (`with_index_type_config`) is not routed through
            // `MultiFieldFanoutSearcher` (which already de-duplicates), so
            // the underlying searcher's unfiltered `field_name: None` scan
            // can still emit one hit per `(doc_id, field)` pair. Collapse to
            // one hit per document (best rank wins) before ranking, so
            // `limit` counts documents.
            if field_less {
                let mut best = HashMap::with_capacity(ranked.len());
                for (doc_id, rank) in ranked {
                    keep_best(&mut best, doc_id, rank);
                }
                ranked = best.into_iter().collect();
            }

            return Ok(VectorSearchResults {
                hits: Self::select_top_k(ranked, request.params.limit),
            });
        }

        // Multi-query / multi-field path (Phase 2 of #648, issue #712):
        // dispatch the batch via `search_batch_with_threshold` (parallelised
        // inside the trait method) and merge serially.
        //
        // Issue #1980: summed scores over queries cut short would rank a
        // document by fewer terms, so a search that allows partial results
        // runs the batch strict when its scores are summed: a cut fails it,
        // and the engine takes no vector hits. A maximum keeps its meaning
        // over what was found.
        let strict = (!matches!(request.params.score_mode, VectorScoreMode::MaxSim)
            && crate::engine::interrupt::Interrupt::current_accepts_partial_results())
        .then(|| crate::engine::interrupt::Interrupt::current().strict());
        let per_query_results = {
            let _entered = strict.as_ref().map(|strict| strict.enter());
            match threshold_override {
                Some(t) => searcher.search_batch_with_threshold(&index_queries, t)?,
                None => searcher.search_batch(&index_queries)?,
            }
        };

        // Serial merge by score_mode (applies allowed_ids / min_score filter
        // and the per-query weight that the trait method intentionally does
        // not know about). `query_weights[i]` is the weight for the query that
        // produced `per_query_results[i]`.
        let mut all_hits: HashMap<u64, Rank> = HashMap::new();
        // Issue #1343: a single query vector must contribute at most one
        // term per document (that is what `score_mode`'s doc comment on
        // `VectorScoreMode` promises), but a field-less query — or one
        // routed to a single-index store — can still return the same
        // document through more than one field. Collapse each query's own
        // results to its best hit per document first, then fold
        // across queries by `score_mode`. Reused per query to avoid an
        // allocation per iteration.
        let mut per_query_best: HashMap<u64, Rank> = HashMap::new();
        // A query vector of weight 0 adds nothing to a score, so it does not
        // order the ties either, unless there is no other.
        let all_weightless = query_weights.iter().all(|&weight| weight == 0.0);
        for (weight, results) in query_weights.iter().zip(per_query_results) {
            per_query_best.clear();
            for result in results.results {
                if let Some(ref allowed) = filter_set
                    && !allowed.contains(result.doc_id)
                {
                    continue;
                }
                if result.similarity < request.params.min_score {
                    continue;
                }
                let rank = Rank {
                    score: result.similarity,
                    distance: result.distance,
                };
                keep_best(&mut per_query_best, result.doc_id, rank);
            }
            for (&doc_id, best) in per_query_best.iter() {
                let weighted_score = best.score * weight;
                let entry = all_hits.entry(doc_id).or_insert(Rank {
                    score: 0.0,
                    distance: f32::INFINITY,
                });
                // Issue #2081: where the combined scores tie, the document
                // nearest to any of the query vectors goes first. A sum of
                // distances would favour the documents that are missing from
                // the candidates of a query vector, which add nothing.
                if *weight > 0.0 || all_weightless {
                    entry.distance = entry.distance.min(best.distance);
                }
                match request.params.score_mode {
                    VectorScoreMode::WeightedSum | VectorScoreMode::LateInteraction => {
                        // WeightedSum: sum of similarity * weight across all query vectors.
                        // LateInteraction: for each query vector, find the max similarity
                        // across document vectors, then sum. Each query vector contributes
                        // a single best match per document (collapsed above), so this is
                        // equivalent to WeightedSum.
                        entry.score += weighted_score;
                    }
                    VectorScoreMode::MaxSim => {
                        // MaxSim: take the maximum weighted similarity across query vectors.
                        if weighted_score > entry.score {
                            entry.score = weighted_score;
                        }
                    }
                }
            }
        }

        // The doc id in the order makes it the same on every run, although
        // the queries ran in parallel (issue #710 Phase 1 of #648).
        Ok(VectorSearchResults {
            hits: Self::select_top_k(all_hits.into_iter().collect(), request.params.limit),
        })
    }

    /// Count the number of vectors matching the given search request.
    ///
    /// Delegates to the searcher's
    /// [`count()`](crate::vector::search::searcher::VectorIndexSearcher::count)
    /// method, which returns the total number of vectors that match the query
    /// criteria.
    ///
    /// # Arguments
    ///
    /// * `request` - A low-level vector index search request specifying the
    ///   query vector and parameters.
    ///
    /// # Returns
    ///
    /// The number of matching vectors.
    ///
    /// # Errors
    ///
    /// Returns an error if obtaining the searcher or executing the count fails.
    pub fn count(&self, request: VectorIndexQuery) -> Result<u64> {
        self.acquire_searcher()?.count(request)
    }

    /// Get index statistics including per-field vector counts.
    ///
    /// Returns a [`VectorStats`] containing the total document count and
    /// per-field statistics (vector count and dimension) for each vector
    /// field in the index. The dimension is derived from the actual vectors
    /// stored for each field, falling back to the index-level dimension when
    /// no vectors are present.
    ///
    /// # Errors
    ///
    /// Returns an error if obtaining the reader fails.
    pub fn stats(&self) -> Result<VectorStats> {
        let reader = self.index.reader()?;
        let doc_count = reader.vector_count();
        let index_dimension = reader.dimension();
        // Issue #948: each field's OWN configured dimension, so a field
        // with zero vectors in a heterogeneous multi-field index (e.g. a
        // 384-dim `title_vec` alongside an empty 128-dim `other_vec`)
        // reports its own dimension instead of falling back to
        // `index_dimension` -- which for `MultiFieldVectorIndex` is just
        // the first field's dimension in iteration order, not this one's.
        // Empty for index types that do not override
        // `field_dimensions` (single-index `with_index_type_config`
        // construction), where `index_dimension` remains the only and
        // correct fallback, same as before this fix.
        let configured_dimensions = self.index.field_dimensions();

        let mut fields = std::collections::HashMap::new();
        if let Ok(field_names) = reader.field_names() {
            for name in field_names {
                // Issue #1089: `doc_ids_for_field` is an O(1)-ish lookup
                // into a pre-built per-field index for every concrete reader
                // that matters here (multi-field/HNSW/IVF/flat), unlike
                // `get_vectors_by_field`, which materializes and clones
                // every vector in the field just to count them.
                let doc_ids = reader.doc_ids_for_field(&name);
                let vector_count = doc_ids.len();
                // Derive dimension from one actual vector when present
                // (exact ground truth, and only a single lookup rather than
                // the whole field); otherwise this field's own configured
                // dimension; otherwise the index-level dimension.
                let dimension = doc_ids
                    .first()
                    .and_then(|&doc_id| reader.get_vector(doc_id, &name).ok().flatten())
                    .map(|v| v.data.len())
                    .or_else(|| configured_dimensions.get(&name).copied())
                    .unwrap_or(index_dimension);
                fields.insert(
                    name,
                    crate::vector::index::field::VectorFieldStats {
                        vector_count,
                        dimension,
                    },
                );
            }
        }

        Ok(VectorStats {
            document_count: doc_count,
            fields,
        })
    }

    /// Sample up to `limit` `(doc_id, vector)` pairs already committed for
    /// `field`.
    ///
    /// Ordered by ascending doc_id for determinism —
    /// [`get_vectors_by_field`](crate::vector::reader::VectorIndexReader::get_vectors_by_field)
    /// returns vectors in sealed-segment (newest-generation-first) order,
    /// not doc_id order, so this sorts before truncating (Issue #920:
    /// mirrors the `laurus train pq-codebook` JSONL path's "first N,
    /// deterministic" sampling semantics, just drawn from committed
    /// segments instead of a training file).
    ///
    /// # Arguments
    ///
    /// * `field` - Vector field to sample. An unknown or vector-less
    ///   field yields an empty `Vec`, not an error (matches
    ///   `get_vectors_by_field`'s own convention).
    /// * `limit` - Maximum number of pairs to return. `None` returns
    ///   every committed vector for the field.
    ///
    /// # Errors
    ///
    /// Returns an error if obtaining the reader or reading the field's
    /// vectors fails.
    pub fn sample_field_vectors(
        &self,
        field: &str,
        limit: Option<usize>,
    ) -> Result<Vec<(u64, Vector)>> {
        let reader = self.index.reader()?;
        let mut vectors = reader.get_vectors_by_field(field)?;
        vectors.sort_unstable_by_key(|(doc_id, _)| *doc_id);
        if let Some(limit) = limit {
            vectors.truncate(limit);
        }
        Ok(vectors)
    }

    /// A point-in-time view of the committed token vectors of the
    /// multi-vector field `field` (Issue #1177).
    ///
    /// # Arguments
    ///
    /// * `field` - A multi-vector field.
    ///
    /// # Returns
    ///
    /// The snapshot; documents committed or deleted afterwards are not
    /// reflected in its segments (deletions may be).
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] when `field` is unknown or
    /// is not a multi-vector field, and an error when a segment fails to
    /// load.
    pub fn multi_vector_snapshot(
        &self,
        field: &str,
    ) -> Result<crate::vector::index::multivector::MultiVectorSnapshot> {
        self.index.multi_vector_snapshot(field)?.ok_or_else(|| {
            LaurusError::invalid_argument(format!("field '{field}' is not a MultiVector field"))
        })
    }

    /// Get the storage backend.
    pub fn storage(&self) -> &Arc<dyn Storage> {
        self.index.storage()
    }

    /// Close the store.
    ///
    /// A search already running keeps its searcher until it returns; the
    /// close does not wait for it.
    pub async fn close(&self) -> Result<()> {
        *self.writer_cache.lock().await = None;
        self.drop_cached_searcher();
        self.index.close()
    }

    /// Check if the store is closed.
    pub fn is_closed(&self) -> bool {
        self.index.is_closed()
    }

    /// Get the embedder.
    pub fn embedder(&self) -> Arc<dyn Embedder> {
        self.index.embedder()
    }

    /// Get the last processed WAL sequence number.
    pub fn last_wal_seq(&self) -> u64 {
        self.index.last_wal_seq()
    }

    /// The highest WAL checkpoint any vector field has persisted.
    ///
    /// [`Self::last_wal_seq`] is the minimum across fields, the replay
    /// checkpoint; this is the maximum, the bound the WAL assigns its
    /// sequence numbers above after a reopen (see
    /// [`VectorIndex::highest_wal_seq`]). `0` without vector fields.
    pub fn highest_wal_seq(&self) -> u64 {
        self.index.highest_wal_seq()
    }

    /// Set the last processed WAL sequence number.
    ///
    /// A segmented field records it as pending; the next commit publishes
    /// it. The engine records its checkpoint through `Self::commit_through`
    /// instead, under the writer lock (Issue #1499).
    ///
    /// Note: This method doesn't return Result for Engine compatibility.
    /// Errors are silently ignored.
    pub fn set_last_wal_seq(&self, seq: u64) {
        let _ = self.index.set_last_wal_seq(seq);
    }

    /// The index config of a field with `option`, as
    /// [`VectorIndexConfig::field_index_configs`] builds it when the store is
    /// opened. Its shared PQ codebook, if it names one, is not loaded yet.
    fn field_index_config(
        &self,
        option: &crate::vector::core::field::FieldOption,
    ) -> crate::vector::index::config::VectorIndexTypeConfig {
        let deletion_config = self
            .config
            .as_ref()
            .map(|c| c.deletion_config.clone())
            .unwrap_or_default();
        self::config::build_field_index_config(option, self.index.embedder(), &deletion_config)
    }

    /// [`Self::field_index_config`] for an index of the field that is to be
    /// opened: its shared PQ codebook, if it names one, is loaded from the
    /// root of the vector storage, as it is when the store is opened (Issue
    /// #1735). The field's index sees only its own directory, and does not
    /// look for the file there (Issue #1738).
    ///
    /// Call it before anything changes: a codebook that cannot be read must
    /// not be found out once a field's data is gone.
    ///
    /// # Errors
    ///
    /// Returns an error when the codebook's file exists and cannot be read.
    /// One that does not exist yet fails where a segment is written.
    fn opened_field_config(
        &self,
        option: &crate::vector::core::field::FieldOption,
    ) -> Result<crate::vector::index::config::VectorIndexTypeConfig> {
        let mut config = self.field_index_config(option);
        config.resolve_pq_codebook(self.index.storage().as_ref())?;
        Ok(config)
    }

    /// Add a dynamically-added vector field, creating its sub-index when
    /// needed and registering a field-specific embedder.
    ///
    /// Issue [#948](https://github.com/mosuka/laurus/issues/948): when the
    /// underlying index is a
    /// [`MultiFieldVectorIndex`](crate::vector::index::multi_field::MultiFieldVectorIndex)
    /// (`supports_dynamic_fields() == true`), a brand-new field needs its
    /// own sub-index created here BEFORE any vectors for it can be
    /// written -- its writer rejects unknown field names outright rather
    /// than silently collapsing them into another field's data (the bug
    /// this whole index type exists to prevent). Index types without field
    /// boundaries (the single-index
    /// [`Self::with_index_type_config`] construction) already accept any
    /// field name as a record-level tag with no schema change needed, so
    /// `supports_dynamic_fields()` is `false` there and this step is
    /// skipped.
    ///
    /// If the underlying index's embedder is a
    /// [`PerFieldEmbedder`],
    /// this method registers the given embedder for the specified field.
    ///
    /// The field starts empty, also under the name of a field that
    /// [`Self::delete_field`] removed: [`VectorIndex::add_field`] discards
    /// the files that field left (Issue #1535). The cached writer is
    /// committed and dropped first, and the cached searcher is dropped.
    ///
    /// # Arguments
    ///
    /// * `name` - The vector field name
    /// * `vector_opt` - The field's schema-level vector option (dimension,
    ///   distance metric, index kind), used to build its sub-index config
    ///   when one must be created.
    /// * `embedder` - Optional field-specific embedder to register
    ///
    /// # Errors
    ///
    /// Returns an error if the shared PQ codebook the field names cannot be
    /// read, before anything changes (Issue #1735), if committing the cached
    /// writer's pending changes fails, leaving the index unchanged and the
    /// writer cached for the next [`Self::commit`] to retry, or if creating
    /// the field's sub-index fails (e.g. the field already exists, or a
    /// storage I/O error).
    pub async fn add_field(
        &self,
        name: &str,
        vector_opt: &crate::vector::core::field::FieldOption,
        embedder: Option<Arc<dyn crate::embedding::embedder::Embedder>>,
    ) -> Result<()> {
        let field_config = self
            .index
            .supports_dynamic_fields()
            .then(|| self.opened_field_config(vector_opt))
            .transpose()?;

        // Commit the cached writer before the index changes, and fail if
        // that fails, as `rebuild_field` does. The writer holds a sub-writer
        // for every field it was made for: one kept from a failed commit in
        // `delete_field` holds the removed field's, whose commit after the
        // re-add would write that field's old manifest back into the
        // directory the re-add emptied (Issue #1535). A failed writer stays
        // cached (#882 review / #875): its buffered mutations are the only
        // in-process copy. The lock is held until the field is registered,
        // so no writer is made without it, and nothing awaits after the
        // index changes (Issue #1530).
        let mut writer_guard = self.writer_cache.lock().await;
        let flush_result = match writer_guard.as_mut() {
            Some(writer) if writer.has_pending_changes() => writer.commit(),
            _ => Ok(()),
        };
        // A failed flush may still have sealed other fields' segments, as in
        // `optimize` (Issue #1435).
        if let Err(e) = flush_result {
            drop(writer_guard);
            self.drop_cached_searcher();
            return Err(e);
        }
        *writer_guard = None;

        let added = match field_config {
            Some(field_config) => self.index.add_field(name, field_config),
            None => Ok(()),
        };

        if added.is_ok() {
            self.base_weights.write().insert(
                name.to_string(),
                Self::sanitize_base_weight(vector_opt.base_weight()),
            );

            if let Some(field_embedder) = embedder {
                let index_embedder = self.index.embedder();
                if let Some(pfe) = index_embedder
                    .as_any()
                    .downcast_ref::<crate::embedding::per_field::PerFieldEmbedder>()
                {
                    pfe.add_embedder(name, field_embedder);
                }
            }
        }

        drop(writer_guard);
        self.drop_cached_searcher();
        added
    }

    /// Remove a field from the vector store.
    ///
    /// Unregisters the field from routing (Issue #948:
    /// [`VectorIndex::remove_field`], a no-op for index types without
    /// field boundaries) and any field-specific embedder from the
    /// `PerFieldEmbedder`, then invalidates writer/searcher caches.
    /// The field's files stay on storage, but its data is not recovered:
    /// [`Self::add_field`] with the same name discards the files and starts
    /// the field empty (Issue #1535). From removal on, deletes no longer
    /// reach the field, so its data would bring deleted documents back.
    ///
    /// The writer lock is taken before anything changes, as in
    /// [`Self::add_field`], so nothing awaits after the index changes: a
    /// call dropped while it waits for a commit that holds the writer has
    /// removed nothing (Issue #1530). A failed commit of the cached writer
    /// is not an error: the writer stays cached, still holding the removed
    /// field's buffered vectors, and [`Self::add_field`] commits it before
    /// it adds the field again.
    ///
    /// # Arguments
    ///
    /// * `name` - The vector field name to remove
    ///
    /// # Errors
    ///
    /// Returns an error if unregistering the field from the underlying
    /// index fails.
    pub async fn delete_field(&self, name: &str) -> Result<()> {
        // Taken before the index changes, as in `add_field`: waiting for it
        // after the removal let a cancelled call leave the field in the
        // engine's schema but not in the index, where a later put of the
        // field failed after its WAL append and stopped writes (Issue #1530).
        let mut writer_guard = self.writer_cache.lock().await;

        // `purge: false` -- this method's existing "unregister only"
        // contract (documented above) is unchanged; physical deletion is
        // opt-in via `Self::rebuild_field` (Issue #1080).
        self.index.remove_field(name, false)?;

        self.base_weights.write().remove(name);

        self.unregister_field_embedder(name);

        // Invalidate caches so the next writer/searcher uses updated config.
        // Same commit-then-drop-on-success guard as `add_field` (#882
        // review): never rely on a bare drop while buffered mutations are
        // the only in-process copy.
        let committed = match writer_guard.as_mut() {
            Some(writer) if writer.has_pending_changes() => writer.commit().is_ok(),
            _ => true,
        };
        if committed {
            *writer_guard = None;
        }
        drop(writer_guard);
        self.drop_cached_searcher();
        Ok(())
    }

    /// Remove a field from the vector store and delete its files (Issue
    /// #1876): what `Engine::update_field` does to a field changed from a
    /// vector option to a lexical one.
    ///
    /// The field is unregistered as in [`Self::delete_field`], with its base
    /// weight and field-specific embedder, and its files are deleted at once
    /// ([`VectorIndex::remove_field`] with `purge: true`), as a
    /// `Destructive` change of a vector field deletes them. Unlike
    /// [`Self::delete_field`], a failed commit of the cached writer is
    /// returned before anything changes: a writer kept with the field's
    /// buffered vectors would write them back into the emptied directory
    /// on its next commit.
    ///
    /// A failure to delete the files after the field is unregistered is
    /// logged at `warn` and not returned: the field is gone, and the next
    /// [`Self::add_field`] of the name deletes what is left (Issue #1535).
    ///
    /// # Errors
    ///
    /// Returns an error if committing the cached writer's pending changes
    /// fails, which leaves the field registered and the writer cached, or
    /// if unregistering the field from the underlying index fails.
    pub(crate) async fn discard_field(&self, name: &str) -> Result<()> {
        let mut writer_guard = self.writer_cache.lock().await;
        let flush_result = match writer_guard.as_mut() {
            Some(writer) if writer.has_pending_changes() => writer.commit(),
            _ => Ok(()),
        };
        // A failed flush may still have sealed other fields' segments, as in
        // `optimize` (Issue #1435).
        if let Err(e) = flush_result {
            drop(writer_guard);
            self.drop_cached_searcher();
            return Err(e);
        }
        *writer_guard = None;

        let removed = self.index.remove_field(name, false);
        if removed.is_ok() {
            self.base_weights.write().remove(name);
            self.unregister_field_embedder(name);
            if let Err(e) = self.index.remove_field(name, true) {
                log::warn!(
                    "vector field '{name}' was removed, but deleting its files failed; the \
                     next add of the field deletes them: {e}"
                );
            }
        }

        drop(writer_guard);
        self.drop_cached_searcher();
        removed
    }

    /// Remove `name`'s field-specific embedder from the store's
    /// `PerFieldEmbedder`, if the store has one.
    fn unregister_field_embedder(&self, name: &str) {
        let index_embedder = self.index.embedder();
        if let Some(pfe) = index_embedder.as_any().downcast_ref::<PerFieldEmbedder>() {
            pfe.remove_embedder(name);
        }
    }

    /// Check, changing nothing, what [`Self::rebuild_field`] checks of
    /// `new_option` before anything changes: that it is valid for the field
    /// `name`, and that the shared PQ codebook it names, if its file exists,
    /// can be read (Issue #1735).
    ///
    /// `Engine::update_field` calls it before it records the field as one
    /// that may lose its data and saves the schema (Issue #1875), so that
    /// such an error fails the change with the schema as it was.
    ///
    /// # Errors
    ///
    /// Returns the error [`Self::rebuild_field`] would return for them.
    pub(crate) fn check_rebuild_option(
        &self,
        name: &str,
        new_option: &crate::vector::core::field::FieldOption,
    ) -> Result<()> {
        new_option.validate(name)?;
        self.opened_field_config(new_option).map(drop)
    }

    /// Rebuild a field's on-disk data under a new type/option configuration
    /// (Issue #1080: `Engine::update_field`'s `Reindex`/`Destructive`
    /// classified vector changes).
    ///
    /// # Arguments
    ///
    /// * `name` - The vector field to rebuild. Must already exist.
    /// * `new_option` - The field's new schema-level vector option.
    /// * `embedder` - What to do with the field's registration in the
    ///   store's `PerFieldEmbedder` (see [`FieldEmbedderChange`]). Applied
    ///   only after the rebuild succeeds, so a failed rebuild leaves the
    ///   registration as it was.
    /// * `purge` - `false` for a change that `classify_change` classifies as
    ///   [`FieldChangeKind::Reindex`]: rebuilds in place from the field's
    ///   existing segments via [`VectorIndex::rebuild_field`]. `true` for
    ///   one it classifies as [`FieldChangeKind::Destructive`], also when
    ///   `Engine::update_field` reports it as a `Reindex` for a field
    ///   holding no vector (Issue #1902): physically
    ///   discards the field's existing data ([`VectorIndex::remove_field`]
    ///   with `purge: true`) and recreates it empty under the new config
    ///   ([`VectorIndex::add_field`]) -- `dimension`/`distance`/`embedder`
    ///   changes cannot be rebuilt from already-encoded data, nor can a
    ///   MultiVector field be rebuilt from another index kind's segments or
    ///   another kind from its own (Issue #1536).
    ///
    /// [`FieldChangeKind::Reindex`]: crate::engine::schema::FieldChangeKind::Reindex
    /// [`FieldChangeKind::Destructive`]: crate::engine::schema::FieldChangeKind::Destructive
    ///
    /// A rebuild keeps the deletes and re-adds made since the last commit
    /// (Issue #1527). A soft delete takes no writer lock, so the caller must
    /// not delete documents while this runs: a delete that lands on the
    /// field's index being replaced is lost. `Engine::update_field` blocks
    /// deletes for the whole call.
    ///
    /// # Errors
    ///
    /// Returns an error if the shared PQ codebook the new option names cannot
    /// be read, before anything changes (Issue #1735), if flushing a cached
    /// writer's pending changes fails, if the underlying rebuild
    /// (`purge: false`) fails before it publishes the rewritten segments,
    /// which leaves the field as it was (see [`VectorIndex::rebuild_field`]),
    /// or if the purge + recreate (`purge: true`) fails. Unlike
    /// [`Self::add_field`]/
    /// [`Self::delete_field`], a flush failure is **propagated**, not
    /// cached for a later retry — the writer's buffered state is not a
    /// safe starting point for a rebuild, the same reasoning
    /// [`Self::optimize`] already applies. The cached searcher is dropped on
    /// every return, as in [`Self::commit`] (Issue #1435); the field's base
    /// weight and embedder registration change only when the rebuild
    /// succeeds.
    pub async fn rebuild_field(
        &self,
        name: &str,
        new_option: &crate::vector::core::field::FieldOption,
        embedder: FieldEmbedderChange,
        purge: bool,
    ) -> Result<()> {
        // `purge` discards the field's data before re-creating it, so an
        // option the new index would reject, or a codebook that cannot be
        // read, must fail before that.
        new_option.validate(name)?;
        let new_config = self.opened_field_config(new_option)?;

        let mut writer_guard = self.writer_cache.lock().await;
        let flush_result = match writer_guard.as_mut() {
            Some(writer) if writer.has_pending_changes() => writer.commit(),
            _ => Ok(()),
        };
        // A failed flush may still have sealed other fields' segments, as in
        // `optimize` (Issue #1435).
        if let Err(e) = flush_result {
            drop(writer_guard);
            self.drop_cached_searcher();
            return Err(e);
        }
        *writer_guard = None;

        let rebuilt = if purge {
            self.index
                .remove_field(name, true)
                .and_then(|()| self.index.add_field(name, new_config))
        } else {
            self.index.rebuild_field(name, new_config)
        };

        if rebuilt.is_ok() {
            self.base_weights.write().insert(
                name.to_string(),
                Self::sanitize_base_weight(new_option.base_weight()),
            );

            match embedder {
                FieldEmbedderChange::Keep => {}
                FieldEmbedderChange::Register(field_embedder) => {
                    let index_embedder = self.index.embedder();
                    if let Some(pfe) = index_embedder.as_any().downcast_ref::<PerFieldEmbedder>() {
                        pfe.add_embedder(name, field_embedder);
                    }
                }
                FieldEmbedderChange::Unregister => self.unregister_field_embedder(name),
            }
        }

        drop(writer_guard);
        // Whatever the outcome (Issue #1435): the flush may have sealed new
        // segments, and a purge whose re-creation failed has already
        // unregistered the field, which a searcher built before it would
        // still search.
        self.drop_cached_searcher();
        rebuilt
    }

    /// Whether a live document holds a vector of the field `name` (Issue
    /// #1902): what [`Self::rebuild_field`] with `purge: true`, or
    /// [`Self::discard_field`], would discard, read without changing
    /// anything, for `Engine::update_field` to classify such a change.
    ///
    /// Reads the field's segments, without the documents its deletion
    /// bitmap marks, then the vectors the cached writer buffers since its
    /// last commit, without those deleted since. The writer lock is held
    /// throughout: a commit holds it from sealing the buffer to publishing
    /// the segment, so no document moves between the two reads.
    ///
    /// # Errors
    ///
    /// Returns an error if the field is unknown, or if its segments or
    /// deletions cannot be read.
    pub(crate) async fn field_holds_live_vector(&self, name: &str) -> Result<bool> {
        let writer_guard = self.writer_cache.lock().await;
        if self.index.holds_live_vector(name)? {
            return Ok(true);
        }
        match writer_guard.as_ref() {
            Some(writer) => writer.holds_live_buffered_vector(name),
            None => Ok(false),
        }
    }

    /// Apply a [`FieldChangeKind::MetadataOnly`] change of the field `name`
    /// to the open store, without touching its data (Issue #1494).
    ///
    /// Swaps the config of the field's index, whose search-time parameters
    /// (HNSW `default_ef_search`, IVF `n_probe`) the next searcher reads
    /// (see [`VectorIndex::update_field_config`]), and the field's base
    /// weight, which every search reads; then drops the cached searcher,
    /// built under the old config. The searcher cache is dropped after the
    /// swap, so a searcher a concurrent search builds from the old config
    /// cannot outlive the call in the cache. The cached writer stays: it
    /// does not read these parameters.
    ///
    /// [`FieldChangeKind::MetadataOnly`]: crate::engine::schema::FieldChangeKind::MetadataOnly
    ///
    /// # Errors
    ///
    /// Returns an error if `new_option` is not valid for the field, or if
    /// the index refuses the config: no field named `name`, or another kind
    /// of index, dimension or distance. The field then keeps its config and
    /// base weight.
    pub fn update_field_config(
        &self,
        name: &str,
        new_option: &crate::vector::core::field::FieldOption,
    ) -> Result<()> {
        new_option.validate(name)?;
        // The index is not opened again, so it keeps the codebook it has.
        self.index
            .update_field_config(name, self.field_index_config(new_option))?;
        self.base_weights.write().insert(
            name.to_string(),
            Self::sanitize_base_weight(new_option.base_weight()),
        );
        self.drop_cached_searcher();
        Ok(())
    }
}

/// What a put or delete holds of a [`VectorStore`] from before its first
/// WAL append until it finished (Issue #1517): the writer, locked and
/// created, unless the mutation only deletes and the index deletes softly,
/// which needs no writer.
///
/// Taken with [`VectorStore::lock_writer`] or
/// [`VectorStore::lock_writer_for_delete`], the last steps of a mutation
/// that can wait. Its methods are synchronous, so the engine runs a
/// mutation from its WAL append to its finish without an await, and
/// dropping the mutation's future cannot interrupt it there.
///
/// Dropping it releases the writer, then drops the cached searcher if a
/// soft deletion marked it stale. Dropping the searcher waits for whoever
/// holds the searcher cache's lock, a search taking the searcher or
/// building it, but not for the searches running on it (Issue #1842).
/// Releasing the writer first keeps other puts and commits from waiting
/// behind that, too.
pub(crate) struct VectorWriteLock<'a> {
    store: &'a VectorStore,
    /// Whether deletes mark the index's deletion bitmap (Issue #624).
    /// Decided when the lock is taken and not asked again, so a lock taken
    /// for soft deletion never needs the writer it does not hold.
    soft_delete: bool,
    /// The writer lock, with the writer created. `None` only for a lock
    /// taken for soft deletion.
    writer: Option<MutexGuard<'a, Option<Box<dyn VectorIndexWriter>>>>,
    /// Whether a soft deletion ran, so the cached searcher must be dropped
    /// when this is.
    searcher_stale: bool,
}

impl VectorWriteLock<'_> {
    /// Whether this holds the writer, so that no commit runs meanwhile.
    pub(crate) fn holds_writer(&self) -> bool {
        self.writer.is_some()
    }

    /// Write the vectors buffered since the last commit out if they fill a
    /// field's buffer (Issue #630), to make room for a document.
    ///
    /// This builds the index of a segment, an HNSW graph for example, and
    /// takes as long as a commit of that many vectors does. The other puts
    /// wait for the writer lock meanwhile; searches and soft deletes do not
    /// take it.
    ///
    /// # Errors
    ///
    /// Returns an error if writing a segment fails, which leaves the vectors
    /// buffered, or on a lock taken for soft deletion, which holds no
    /// writer.
    pub(crate) fn flush_if_full(&mut self) -> Result<()> {
        self.writer()?.flush_if_full()
    }

    /// Delete any existing vectors for `doc_id` and add `fields`, which
    /// [`VectorStore::embed_fields`] has already embedded, validated and
    /// pooled (Issue #1326).
    ///
    /// # Errors
    ///
    /// Returns an error if deleting the existing document or adding the new
    /// vectors fails, or on a lock taken for soft deletion, which holds no
    /// writer.
    pub(crate) fn write_prepared(&mut self, doc_id: u64, fields: Vec<FieldVectors>) -> Result<()> {
        let writer = self.writer()?;
        writer.delete_document(doc_id)?;
        // One call for the whole document, so a field the writer does not
        // know (e.g. removed concurrently by `delete_field`) rejects every
        // field rather than leaving the others buffered.
        writer.add_prepared_document_vectors(doc_id, fields)
    }

    /// Delete a document by its internal ID.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying delete operation fails. After the
    /// soft-delete path, the cached searcher is dropped whatever the
    /// outcome, when this lock is, as in [`VectorStore::commit`] (Issue
    /// #1435): `MultiFieldVectorIndex::soft_delete_document` keeps marking
    /// the other fields after one fails, so a failure can still leave the
    /// document marked deleted (Issue #1445).
    pub(crate) fn delete_document_by_internal_id(&mut self, doc_id: u64) -> Result<()> {
        // Prefer logical (soft) deletion when the index supports it (Issue
        // #624): mark the deletion bitmap and invalidate the searcher cache so
        // the next search filters the document out via the deletion-aware
        // traversal (Issue #665). This avoids the full graph rebuild that the
        // writer-side delete triggers, and applies equally to updates (the
        // engine deletes the old internal id, which is monotonic and never
        // reused, before adding the new version).
        //
        // The cache is dropped whatever the outcome (Issue #1445): a failure
        // in one field does not undo markings already applied to others, and
        // a field with no bitmap yet fixes it as `None` when its searcher is
        // built, so a cached searcher would not see a deletion applied after
        // it was built until the cache is dropped. `Drop` drops it once the
        // writer is released (Issue #1517).
        if self.soft_delete {
            self.searcher_stale = true;
            return self.store.index.soft_delete_document(doc_id);
        }
        self.writer()?.delete_document(doc_id)
    }

    /// The locked writer.
    ///
    /// # Errors
    ///
    /// Returns an error on a lock taken for soft deletion, which holds no
    /// writer.
    fn writer(&mut self) -> Result<&mut dyn VectorIndexWriter> {
        let slot = self.writer.as_mut().ok_or_else(|| {
            LaurusError::internal("the vector writer is not locked: the lock was taken for deletes")
        })?;
        // The writer was created when the lock was taken, and nothing else
        // can drop it while the lock is held.
        self.store.cached_writer(slot)
    }
}

impl Drop for VectorWriteLock<'_> {
    fn drop(&mut self) {
        // Release the writer before waiting for the searcher cache's lock
        // (see the type's doc comment).
        drop(self.writer.take());
        if self.searcher_stale {
            self.store.drop_cached_searcher();
        }
    }
}

/// A point where a test can act in the middle of a search on the same
/// thread (Issue #1842), as in the lexical store.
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
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

    /// The hits of `ranked` as `(doc id, score)`.
    fn top_k(ranked: &[(u64, Rank)], limit: usize) -> Vec<(u64, f32)> {
        VectorStore::select_top_k(ranked.to_vec(), limit)
            .into_iter()
            .map(|hit| (hit.doc_id, hit.score))
            .collect()
    }

    /// Ties (identical score) go to the nearer document (Issue #2081), and
    /// ties of the distance as well to the lower doc id, on every call
    /// (Issue #1456). Exercises both the partial-sort branch
    /// (`limit < ranked.len()`) and the full-sort branch.
    #[test]
    fn select_top_k_orders_by_score_then_distance_then_doc_id() {
        let rank = |score, distance| Rank { score, distance };
        let ranked = [
            (3, rank(0.0, 900.0)),
            (9, rank(0.0, 800.0)),
            (1, rank(0.0, 900.0)),
            (8, rank(0.5, 1.0)),
            (2, rank(0.0, 1000.0)),
            (7, rank(0.0, 700.0)),
            // The score goes first: over several query vectors, the nearest
            // document need not have the best one.
            (5, rank(0.75, 300.0)),
        ];
        let expected = [
            (5, 0.75),
            (8, 0.5),
            (7, 0.0),
            (9, 0.0),
            (1, 0.0),
            (3, 0.0),
            (2, 0.0),
        ];
        for limit in 0..=ranked.len() + 1 {
            let expected = &expected[..limit.min(expected.len())];
            assert_eq!(top_k(&ranked, limit), expected, "limit {limit}");
        }
    }

    /// The best rank of a document wins, by distance where the scores tie.
    #[test]
    fn keep_best_keeps_the_nearest_of_equal_scores() {
        let mut best = HashMap::new();
        for (score, distance) in [(0.0, 5.0), (0.0, 4.0), (0.0, 6.0)] {
            keep_best(&mut best, 1, Rank { score, distance });
        }
        assert_eq!((best[&1].score, best[&1].distance), (0.0, 4.0));
        let farther = Rank {
            score: 0.5,
            distance: 9.0,
        };
        keep_best(&mut best, 1, farther);
        assert_eq!((best[&1].score, best[&1].distance), (0.5, 9.0));
    }

    #[test]
    fn test_vectorstore_creation() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        let config = VectorIndexTypeConfig::default();
        let store = VectorStore::with_index_type_config(storage, config).unwrap();

        assert!(!store.is_closed());
    }

    #[tokio::test]
    async fn test_vectorstore_close() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        let config = VectorIndexTypeConfig::default();
        let store = VectorStore::with_index_type_config(storage, config).unwrap();

        assert!(!store.is_closed());
        store.close().await.unwrap();
        assert!(store.is_closed());
    }

    /// Issue #1552: `VectorStore::search` rejects a query vector weight that
    /// is not finite or is negative, and a `min_score` that is not finite,
    /// whatever the index holds (here nothing). A weight of `0` and a
    /// negative `min_score` are accepted.
    #[test]
    fn search_rejects_an_out_of_range_weight_or_min_score() {
        use crate::vector::search::searcher::{VectorSearchParams, VectorSearchQuery};

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store =
            VectorStore::with_index_type_config(storage, VectorIndexTypeConfig::default()).unwrap();
        // The default index is a 128-dimensional Flat one.
        let request = |weight: f32, min_score: f32, vectors: usize| VectorSearchRequest {
            query: VectorSearchQuery::Vectors(
                (0..vectors)
                    .map(|_| QueryVector {
                        vector: Vector::new(vec![1.0; 128]),
                        weight,
                        fields: None,
                    })
                    .collect(),
            ),
            params: VectorSearchParams {
                min_score,
                ..Default::default()
            },
        };
        let rejected = |request: VectorSearchRequest, message: &str| match store.search(request) {
            Err(LaurusError::InvalidArgument(m)) => m.contains(message),
            _ => false,
        };

        let accepted: Vec<f32> = [-1.0, -0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
            .into_iter()
            .filter(|&weight| {
                !rejected(
                    request(weight, 0.0, 1),
                    "query vector weight must be finite and at least 0",
                )
            })
            .collect();
        assert!(accepted.is_empty(), "weights accepted: {accepted:?}");
        // With no query vector the search returns early; `min_score` is
        // checked before that.
        let accepted: Vec<f32> = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
            .into_iter()
            .filter(|&min_score| {
                !rejected(
                    request(1.0, min_score, 0),
                    "vector min_score must be finite",
                )
            })
            .collect();
        assert!(accepted.is_empty(), "min_scores accepted: {accepted:?}");

        assert!(store.search(request(0.0, 0.0, 1)).unwrap().hits.is_empty());
        assert!(store.search(request(1.0, -1.0, 1)).unwrap().hits.is_empty());
    }

    /// Issue #1573: `VectorStore::search` rejects a query vector with a
    /// `NaN` or infinite component, whatever the index holds (here
    /// nothing), naming the query vector.
    #[test]
    fn search_rejects_a_non_finite_query_vector_component() {
        use crate::vector::search::searcher::{VectorSearchParams, VectorSearchQuery};

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store =
            VectorStore::with_index_type_config(storage, VectorIndexTypeConfig::default()).unwrap();
        // The default index is a 128-dimensional Flat one.
        let request = |value: f32| {
            let mut data = vec![1.0; 128];
            data[127] = value;
            VectorSearchRequest {
                query: VectorSearchQuery::Vectors(vec![QueryVector {
                    vector: Vector::new(data),
                    weight: 1.0,
                    fields: None,
                }]),
                params: VectorSearchParams::default(),
            }
        };

        let accepted: Vec<f32> = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
            .into_iter()
            .filter(|&value| {
                let expected = format!(
                    "query vector components must be finite, got {value} at component 127: \
                     query vector 0"
                );
                !matches!(
                    store.search(request(value)),
                    Err(LaurusError::InvalidArgument(m)) if m.contains(&expected)
                )
            })
            .collect();
        assert!(accepted.is_empty(), "components accepted: {accepted:?}");

        assert!(store.search(request(f32::MAX)).unwrap().hits.is_empty());
    }

    /// Issue #1575: `VectorStore::search` rejects a query vector whose
    /// dimension differs from a field it names or the request's selectors
    /// pick for it, whatever the index holds (here nothing). A field-less
    /// query vector is not checked, and an unknown or multi-vector name
    /// keeps its own error.
    #[test]
    fn search_rejects_a_query_vector_of_another_dimension() {
        use crate::vector::core::field::{FieldOption, FlatOption, MultiVectorOption};
        use crate::vector::search::searcher::{VectorSearchParams, VectorSearchQuery};

        let flat = |dimension| FlatOption {
            dimension,
            ..Default::default()
        };
        let config = VectorIndexConfig::builder()
            .add_field("two", flat(2))
            .unwrap()
            .add_field("three", flat(3))
            .unwrap()
            .add_field(
                "tokens",
                FieldOption::MultiVector(MultiVectorOption::new(3)),
            )
            .unwrap()
            .build()
            .unwrap();
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = VectorStore::new(storage, config).unwrap();
        // The first query vector always fits, so a failure names query
        // vector 1.
        let search = |dimension: usize, field: Option<&str>, selector: Option<FieldSelector>| {
            let query_vector = |dimension: usize, field: Option<&str>| QueryVector {
                vector: Vector::new(vec![1.0; dimension]),
                weight: 1.0,
                fields: field.map(|field| vec![field.to_string()]),
            };
            store.search(VectorSearchRequest {
                query: VectorSearchQuery::Vectors(vec![
                    query_vector(2, Some("two")),
                    query_vector(dimension, field),
                ]),
                params: VectorSearchParams {
                    fields: selector.map(|selector| vec![selector]),
                    ..Default::default()
                },
            })
        };
        let exact = |name: &str| Some(FieldSelector::Exact(name.to_string()));
        let prefix = || Some(FieldSelector::Prefix("t".to_string()));
        let error = |result: &Result<VectorSearchResults>| match result {
            Ok(_) => "Ok".to_string(),
            Err(e) => e.to_string(),
        };

        // `Prefix("t")` picks `three` and `two` (in that order), never the
        // multi-vector `tokens`.
        let rejected = [
            (
                search(3, Some("two"), None),
                "query vector 1 has dimension 3, but field 'two' has 2",
            ),
            (
                search(2, None, exact("three")),
                "query vector 1 has dimension 2, but field 'three' has 3",
            ),
            (
                search(2, None, prefix()),
                "query vector 1 has dimension 2, but field 'three' has 3",
            ),
            (
                search(3, None, prefix()),
                "query vector 1 has dimension 3, but field 'two' has 2",
            ),
        ];
        let accepted: Vec<String> = rejected
            .iter()
            .filter(|(result, expected)| {
                !matches!(result, Err(LaurusError::InvalidArgument(m)) if m == expected)
            })
            .map(|(result, expected)| format!("{expected}: got {}", error(result)))
            .collect();
        assert!(
            accepted.is_empty(),
            "not rejected as expected: {accepted:?}"
        );

        assert!(search(3, Some("three"), None).unwrap().hits.is_empty());
        assert!(search(5, None, None).unwrap().hits.is_empty());
        // Not checked here: each keeps the error the search gives it.
        let own_errors = [
            (
                search(5, Some("unknown"), None),
                "unknown vector field 'unknown'",
            ),
            (
                search(5, Some("tokens"), None),
                "a MultiVector field is not a vector-search target",
            ),
        ];
        let other: Vec<String> = own_errors
            .iter()
            .filter(|(result, expected)| {
                !matches!(result, Err(LaurusError::InvalidArgument(m)) if m.contains(expected))
            })
            .map(|(result, expected)| format!("{expected}: got {}", error(result)))
            .collect();
        assert!(other.is_empty(), "not their own errors: {other:?}");
    }

    /// Issue #1575: a Float16 segment checks the query's dimension once per
    /// search and then scores its rows without checking the length of each,
    /// so a query of another dimension that reaches its searcher is
    /// rejected instead of being read past the rows. A store built via
    /// `with_index_type_config` has no field dimensions to check the query
    /// against first, so the query reaches the searcher here.
    #[tokio::test]
    async fn a_float16_segment_rejects_a_query_of_another_dimension() {
        use crate::vector::core::quantization::QuantizationMethod;
        use crate::vector::index::config::{FlatIndexConfig, HnswIndexConfig, IvfIndexConfig};
        use crate::vector::search::searcher::{VectorSearchParams, VectorSearchQuery};

        let float16 = QuantizationMethod::Float16;
        let configs = [
            (
                "flat",
                VectorIndexTypeConfig::Flat(FlatIndexConfig {
                    dimension: 4,
                    quantization_method: float16,
                    ..Default::default()
                }),
            ),
            (
                "hnsw",
                VectorIndexTypeConfig::HNSW(HnswIndexConfig {
                    dimension: 4,
                    quantization_method: float16,
                    ..Default::default()
                }),
            ),
            (
                "ivf",
                VectorIndexTypeConfig::IVF(IvfIndexConfig {
                    dimension: 4,
                    quantization_method: float16,
                    n_clusters: 1,
                    n_probe: 1,
                    ..Default::default()
                }),
            ),
        ];
        let search = |store: &VectorStore, dimension: usize| {
            store.search(VectorSearchRequest {
                query: VectorSearchQuery::Vectors(vec![QueryVector {
                    vector: Vector::new(vec![1.0; dimension]),
                    weight: 1.0,
                    fields: None,
                }]),
                params: VectorSearchParams::default(),
            })
        };

        let mut wrong = Vec::new();
        for (name, config) in configs {
            let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let store = VectorStore::with_index_type_config(storage, config).unwrap();
            for doc_id in 1..=4u64 {
                let doc = Document::builder()
                    .add_field("f", DataValue::Vector(vec![doc_id as f32, 1.0, 0.5, 0.25]))
                    .build();
                store
                    .upsert_document_by_internal_id(doc_id, doc)
                    .await
                    .unwrap();
            }
            store.commit().await.unwrap();

            // 8 elements longer than the rows (the SIMD kernels read past a
            // row for a query at least that much longer), and shorter.
            for dimension in [12, 2] {
                let expected = format!(
                    "query vector has dimension {dimension}, but the field's vectors have 4"
                );
                match search(&store, dimension) {
                    Err(LaurusError::InvalidArgument(m)) if m == expected => {}
                    Err(e) => wrong.push(format!("{name} {dimension}: {e}")),
                    Ok(results) => {
                        wrong.push(format!("{name} {dimension}: {} hits", results.hits.len()))
                    }
                }
            }
            match search(&store, 4) {
                Ok(results) if !results.hits.is_empty() => {}
                Ok(_) => wrong.push(format!("{name}: no hits for a query of dimension 4")),
                Err(e) => wrong.push(format!("{name}: dimension 4: {e}")),
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Build a `VectorStore` (Flat, Euclidean — no normalization, so the
    /// dequantized round-trip is easy to bound) and commit `n` vectors
    /// under `field`, one dimension of value `doc_id as f32` (so exact
    /// identity is trivially checkable modulo int8 quantization error).
    async fn store_with_committed_vectors(field: &str, doc_ids: &[u64]) -> VectorStore {
        use crate::vector::index::config::FlatIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = VectorIndexTypeConfig::Flat(FlatIndexConfig {
            dimension: 4,
            distance_metric: crate::vector::core::distance::DistanceMetric::Euclidean,
            ..Default::default()
        });
        let store = VectorStore::with_index_type_config(storage, config).unwrap();

        for &doc_id in doc_ids {
            let doc = Document::builder()
                .add_field(field, DataValue::Vector(vec![doc_id as f32; 4]))
                .build();
            store
                .upsert_document_by_internal_id(doc_id, doc)
                .await
                .unwrap();
        }
        store.commit().await.unwrap();
        store
    }

    /// Issue #1499: `commit_through` records its checkpoint inside the
    /// writer lock. A commit that holds the lock publishes the pending
    /// checkpoint after it wrote its deletion bitmap, and a soft delete takes
    /// no writer lock, so a checkpoint raised by a waiting commit could cover
    /// a delete that bitmap does not hold.
    #[tokio::test]
    async fn commit_through_records_its_checkpoint_inside_the_writer_lock() {
        let store = store_with_committed_vectors("embedding", &[1, 2]).await;
        store.commit_through(1, || Ok(())).await.unwrap();
        assert_eq!(store.last_wal_seq(), 1);

        // Hold the writer lock as a running commit does.
        let writer_guard = store.writer_cache.lock().await;
        let waiting = store.commit_through(5, || Ok(()));
        tokio::pin!(waiting);
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(50), &mut waiting)
                .await
                .is_err(),
            "commit_through must wait for the writer lock"
        );
        // The running commit's last step publishes the pending checkpoint.
        store.index.persist_deletions().unwrap();
        assert_eq!(
            store.last_wal_seq(),
            1,
            "the running commit published the waiting commit's checkpoint"
        );

        drop(writer_guard);
        waiting.await.unwrap();
        assert_eq!(store.last_wal_seq(), 5);
    }

    /// Issue #920: `sample_field_vectors` must return committed vectors
    /// sorted by ascending doc_id, regardless of commit/insertion order —
    /// `get_vectors_by_field`'s underlying sealed-segment order is
    /// newest-generation-first, not doc_id order.
    #[tokio::test]
    async fn sample_field_vectors_orders_by_ascending_doc_id() {
        let store = store_with_committed_vectors("embedding", &[30, 10, 20]).await;

        let sampled = store.sample_field_vectors("embedding", None).unwrap();
        let ids: Vec<u64> = sampled.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids, vec![10, 20, 30]);
    }

    /// `limit` truncates to the first N by doc_id; `None` returns all.
    #[tokio::test]
    async fn sample_field_vectors_respects_limit() {
        let store = store_with_committed_vectors("embedding", &[5, 1, 3, 2, 4]).await;

        let limited = store.sample_field_vectors("embedding", Some(2)).unwrap();
        let ids: Vec<u64> = limited.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids, vec![1, 2]);

        let all = store.sample_field_vectors("embedding", None).unwrap();
        assert_eq!(all.len(), 5);
    }

    /// An unknown field yields an empty `Vec`, not an error — matches
    /// `get_vectors_by_field`'s own convention.
    #[tokio::test]
    async fn sample_field_vectors_returns_empty_for_unknown_field() {
        let store = store_with_committed_vectors("embedding", &[1, 2]).await;

        let sampled = store.sample_field_vectors("no_such_field", None).unwrap();
        assert!(sampled.is_empty());
    }

    // Issue #948: `extract_index_type_config` (which collapsed every field
    // down to whichever one came first out of a `HashMap`) was removed and
    // replaced by `VectorIndexConfig::field_index_configs`, which converts
    // EVERY field. Its regression coverage -- including the Issue #790
    // (rerank/quantizer propagation) and #794 (metric-conditional
    // normalization) cases these two tests used to cover -- now lives in
    // `vector::store::config::tests`.

    /// The [`VectorIndex`] call that a [`FailingIndex`] fails (Issue #1435,
    /// `SoftDelete` added for Issue #1445).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum IndexCall {
        PersistDeletions,
        MaybeAutoCompact,
        Refresh,
        Optimize,
        RemoveField,
        AddField,
        RebuildField,
        SoftDelete,
    }

    /// A [`VectorIndex`] that delegates every call to `inner`, except that
    /// the armed call fails once without reaching `inner`, and that
    /// [`VectorIndex::storage`] returns `storage` (Issue #1435).
    #[derive(Debug)]
    struct FailingIndex {
        inner: Box<dyn VectorIndex>,
        armed: Arc<parking_lot::Mutex<Option<IndexCall>>>,
        storage: Arc<dyn Storage>,
    }

    impl FailingIndex {
        fn check(&self, call: IndexCall) -> Result<()> {
            let mut armed = self.armed.lock();
            if *armed == Some(call) {
                *armed = None;
                return Err(LaurusError::internal(format!("injected {call:?} failure")));
            }
            Ok(())
        }
    }

    impl VectorIndex for FailingIndex {
        fn reader(&self) -> Result<Arc<dyn crate::vector::reader::VectorIndexReader>> {
            self.inner.reader()
        }
        fn writer(&self) -> Result<Box<dyn VectorIndexWriter>> {
            self.inner.writer()
        }
        fn storage(&self) -> &Arc<dyn Storage> {
            &self.storage
        }
        fn close(&self) -> Result<()> {
            self.inner.close()
        }
        fn is_closed(&self) -> bool {
            self.inner.is_closed()
        }
        fn stats(&self) -> Result<crate::vector::index::VectorIndexStats> {
            self.inner.stats()
        }
        fn optimize(&self) -> Result<()> {
            self.check(IndexCall::Optimize)?;
            self.inner.optimize()
        }
        fn refresh(&self) -> Result<()> {
            self.check(IndexCall::Refresh)?;
            self.inner.refresh()
        }
        fn retain_writer_after_commit(&self) -> bool {
            self.inner.retain_writer_after_commit()
        }
        fn searcher(&self) -> Result<Box<dyn VectorIndexSearcher>> {
            self.inner.searcher()
        }
        fn embedder(&self) -> Arc<dyn Embedder> {
            self.inner.embedder()
        }
        fn last_wal_seq(&self) -> u64 {
            self.inner.last_wal_seq()
        }
        fn highest_wal_seq(&self) -> u64 {
            self.inner.highest_wal_seq()
        }
        fn set_last_wal_seq(&self, seq: u64) -> Result<()> {
            self.inner.set_last_wal_seq(seq)
        }
        fn supports_soft_delete(&self) -> bool {
            self.inner.supports_soft_delete()
        }
        fn soft_delete_document(&self, doc_id: u64) -> Result<()> {
            // The real call first (Issue #1445): a genuine partial failure
            // inside `MultiFieldVectorIndex::soft_delete_document`'s
            // `try_all` still marks whichever fields succeed before
            // reporting the first error, so the injected failure below must
            // not undo that real effect.
            self.inner.soft_delete_document(doc_id)?;
            self.check(IndexCall::SoftDelete)
        }
        fn persist_deletions(&self) -> Result<()> {
            self.check(IndexCall::PersistDeletions)?;
            self.inner.persist_deletions()
        }
        fn write_deletions(&self) -> Result<()> {
            self.inner.write_deletions()
        }
        fn maybe_auto_compact(&self) -> Result<bool> {
            self.check(IndexCall::MaybeAutoCompact)?;
            self.inner.maybe_auto_compact()
        }
        fn supports_dynamic_fields(&self) -> bool {
            self.inner.supports_dynamic_fields()
        }
        fn add_field(&self, name: &str, config: VectorIndexTypeConfig) -> Result<()> {
            self.check(IndexCall::AddField)?;
            self.inner.add_field(name, config)
        }
        fn remove_field(&self, name: &str, purge: bool) -> Result<()> {
            self.check(IndexCall::RemoveField)?;
            self.inner.remove_field(name, purge)
        }
        fn rebuild_field(&self, name: &str, new_config: VectorIndexTypeConfig) -> Result<()> {
            self.check(IndexCall::RebuildField)?;
            self.inner.rebuild_field(name, new_config)
        }
        fn field_dimensions(&self) -> std::collections::BTreeMap<String, usize> {
            self.inner.field_dimensions()
        }
        fn multi_vector_snapshot(
            &self,
            field: &str,
        ) -> Result<Option<crate::vector::index::multivector::MultiVectorSnapshot>> {
            self.inner.multi_vector_snapshot(field)
        }
        fn late_interaction_fields(&self) -> std::collections::BTreeSet<String> {
            self.inner.late_interaction_fields()
        }

        fn token_pooling(&self, field: &str) -> Option<TokenPooling> {
            self.inner.token_pooling(field)
        }
    }

    /// A [`Storage`] over `inner` that fails the next `sync`, or the next
    /// `create_output` of a file whose name starts with the armed prefix
    /// (Issue #1435).
    #[derive(Debug)]
    struct FailingStorage {
        inner: Arc<dyn Storage>,
        fail_sync: std::sync::atomic::AtomicBool,
        fail_create_prefix: parking_lot::Mutex<Option<&'static str>>,
    }

    impl FailingStorage {
        fn new(inner: Arc<dyn Storage>) -> Self {
            Self {
                inner,
                fail_sync: std::sync::atomic::AtomicBool::new(false),
                fail_create_prefix: parking_lot::Mutex::new(None),
            }
        }
    }

    impl Storage for FailingStorage {
        fn open_input(&self, name: &str) -> Result<Box<dyn crate::storage::StorageInput>> {
            self.inner.open_input(name)
        }
        fn create_output(&self, name: &str) -> Result<Box<dyn crate::storage::StorageOutput>> {
            let mut prefix = self.fail_create_prefix.lock();
            if prefix.is_some_and(|prefix| name.starts_with(prefix)) {
                *prefix = None;
                return Err(LaurusError::storage(format!(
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
            if self
                .fail_sync
                .swap(false, std::sync::atomic::Ordering::SeqCst)
            {
                return Err(LaurusError::storage("injected sync failure"));
            }
            self.inner.sync()
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
        fn lock_manager(&self) -> Option<Arc<dyn crate::storage::LockManager>> {
            self.inner.lock_manager()
        }
    }

    /// A store from [`store_with_stale_searcher`] and the switches that make
    /// it fail.
    struct StaleSearcherFixture {
        store: VectorStore,
        /// Fails a call from the store to its index.
        armed: Arc<parking_lot::Mutex<Option<IndexCall>>>,
        /// The storage the index writes its files to.
        index_storage: Arc<FailingStorage>,
        /// The storage the store itself syncs ([`VectorIndex::storage`]).
        /// The index syncs `index_storage` instead, for example after saving
        /// a manifest, so failing this one fails only the store's sync.
        store_storage: Arc<FailingStorage>,
    }

    impl StaleSearcherFixture {
        /// Asserts that the armed failure was hit, so the operation failed
        /// where the test meant it to.
        fn assert_failure_hit(&self) {
            assert!(self.armed.lock().is_none(), "the index failure was not hit");
            assert!(
                self.index_storage.fail_create_prefix.lock().is_none(),
                "the create failure was not hit"
            );
            assert!(
                !self
                    .store_storage
                    .fail_sync
                    .load(std::sync::atomic::Ordering::SeqCst),
                "the sync failure was not hit"
            );
        }
    }

    fn flat_option() -> crate::vector::core::field::FlatOption {
        crate::vector::core::field::FlatOption {
            dimension: 4,
            ..Default::default()
        }
    }

    /// Buffers `doc_id` with a vector in both fields `a` and `b`.
    async fn put_doc(store: &VectorStore, doc_id: u64) {
        let vector = DataValue::Vector(vec![doc_id as f32; 4]);
        let doc = Document::builder()
            .add_field("a", vector.clone())
            .add_field("b", vector)
            .build();
        store
            .upsert_document_by_internal_id(doc_id, doc)
            .await
            .unwrap();
    }

    /// The ids a search of `field` returns, in ascending order.
    fn search_ids(store: &VectorStore, field: &str) -> Result<Vec<u64>> {
        use crate::vector::search::searcher::{VectorSearchParams, VectorSearchQuery};

        let request = VectorSearchRequest {
            query: VectorSearchQuery::Vectors(vec![QueryVector {
                vector: Vector::new(vec![1.0; 4]),
                weight: 1.0,
                fields: Some(vec![field.to_string()]),
            }]),
            params: VectorSearchParams {
                limit: 10,
                ..Default::default()
            },
        };
        let mut ids: Vec<u64> = store
            .search(request)?
            .hits
            .iter()
            .map(|hit| hit.doc_id)
            .collect();
        ids.sort_unstable();
        Ok(ids)
    }

    /// Issue #1435 fixture: a store over two Flat fields `a` and `b` that
    /// has committed doc 1, cached a searcher over that commit, and buffered
    /// doc 2 in its writer. The searcher fixed its segment set when it was
    /// built, so it cannot see doc 2 once doc 2 is committed.
    async fn store_with_stale_searcher() -> StaleSearcherFixture {
        let memory: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index_storage = Arc::new(FailingStorage::new(memory));
        let config = VectorIndexConfig::builder()
            .add_field("a", flat_option())
            .unwrap()
            .add_field("b", flat_option())
            .unwrap()
            .build()
            .unwrap();
        let VectorStore {
            index,
            writer_cache,
            searcher_cache,
            config,
            base_weights,
            pooling_budget,
        } = VectorStore::new(index_storage.clone(), config).unwrap();
        let armed = Arc::new(parking_lot::Mutex::new(None));
        let store_storage = Arc::new(FailingStorage::new(index_storage.clone()));
        let store = VectorStore {
            index: Box::new(FailingIndex {
                inner: index,
                armed: armed.clone(),
                storage: store_storage.clone(),
            }),
            writer_cache,
            searcher_cache,
            config,
            base_weights,
            pooling_budget,
        };

        put_doc(&store, 1).await;
        store.commit().await.unwrap();
        assert_eq!(search_ids(&store, "b").unwrap(), vec![1]);
        put_doc(&store, 2).await;

        StaleSearcherFixture {
            store,
            armed,
            index_storage,
            store_storage,
        }
    }

    /// Issue #1435 — a commit whose deletion persistence fails after the
    /// writer's commit must not keep the searcher built before that commit.
    #[tokio::test]
    async fn commit_failing_to_persist_deletions_drops_stale_searcher() {
        let fixture = store_with_stale_searcher().await;
        *fixture.armed.lock() = Some(IndexCall::PersistDeletions);
        assert!(fixture.store.commit().await.is_err());
        fixture.assert_failure_hit();

        assert_eq!(search_ids(&fixture.store, "b").unwrap(), vec![1, 2]);
    }

    /// Issues #1435 and #1500 — a failed auto-compaction does not fail the
    /// commit, whose changes are durable by then, and the commit still drops
    /// the searcher built before it.
    #[tokio::test]
    async fn commit_whose_auto_compact_fails_succeeds_and_drops_stale_searcher() {
        let fixture = store_with_stale_searcher().await;
        *fixture.armed.lock() = Some(IndexCall::MaybeAutoCompact);
        fixture.store.commit().await.unwrap();
        fixture.assert_failure_hit();

        assert_eq!(search_ids(&fixture.store, "b").unwrap(), vec![1, 2]);
    }

    /// Issue #1500 — the storage sync still runs after a failed
    /// auto-compaction, and its own failure still fails the commit: the sync
    /// makes the deletion bitmap's rename durable before the engine
    /// truncates the WAL.
    #[tokio::test]
    async fn commit_whose_auto_compact_fails_still_fails_on_a_failed_sync() {
        let fixture = store_with_stale_searcher().await;
        *fixture.armed.lock() = Some(IndexCall::MaybeAutoCompact);
        fixture
            .store_storage
            .fail_sync
            .store(true, std::sync::atomic::Ordering::SeqCst);
        assert!(fixture.store.commit().await.is_err());
        fixture.assert_failure_hit();
    }

    /// Makes the commit in `delete_field("a")` fail sealing doc 2 into `a`,
    /// so the store keeps the writer, which still holds `a`'s sub-writer.
    async fn delete_field_a_keeping_the_writer(fixture: &StaleSearcherFixture) {
        *fixture.index_storage.fail_create_prefix.lock() = Some("a/");
        fixture.store.delete_field("a").await.unwrap();
        fixture.assert_failure_hit();
    }

    /// Issue #1535 — `add_field` commits a writer kept from a failed commit
    /// before it re-adds the field. Committed after the re-add, the removed
    /// field's sub-writer would write its old manifest into the directory
    /// the re-add emptied, naming segment files that are gone.
    #[tokio::test]
    async fn re_add_commits_a_kept_writer_before_it_empties_the_field() {
        let fixture = store_with_stale_searcher().await;
        delete_field_a_keeping_the_writer(&fixture).await;

        let option = crate::vector::core::field::FieldOption::Flat(flat_option());
        fixture.store.add_field("a", &option, None).await.unwrap();
        assert_eq!(search_ids(&fixture.store, "a").unwrap(), Vec::<u64>::new());
        assert_eq!(search_ids(&fixture.store, "b").unwrap(), vec![1, 2]);

        let config = VectorIndexConfig::builder()
            .add_field("a", flat_option())
            .unwrap()
            .add_field("b", flat_option())
            .unwrap()
            .build()
            .unwrap();
        let reopened = VectorStore::new(fixture.index_storage.clone(), config).unwrap();
        assert_eq!(search_ids(&reopened, "a").unwrap(), Vec::<u64>::new());
        assert_eq!(search_ids(&reopened, "b").unwrap(), vec![1, 2]);
    }

    /// Issue #1535 — while the kept writer's commit fails, `add_field`
    /// returns the error before it changes the index: the field is not
    /// registered and the removed field's files stay.
    #[tokio::test]
    async fn re_add_fails_while_the_kept_writer_cannot_commit() {
        let fixture = store_with_stale_searcher().await;
        delete_field_a_keeping_the_writer(&fixture).await;

        let option = crate::vector::core::field::FieldOption::Flat(flat_option());
        *fixture.index_storage.fail_create_prefix.lock() = Some("a/");
        assert!(fixture.store.add_field("a", &option, None).await.is_err());
        fixture.assert_failure_hit();
        assert!(!fixture.store.index.field_dimensions().contains_key("a"));
        assert!(fixture.index_storage.file_exists("a/segments.json"));

        fixture.store.add_field("a", &option, None).await.unwrap();
        assert_eq!(search_ids(&fixture.store, "a").unwrap(), Vec::<u64>::new());
    }

    /// The names of the files `storage` holds under `prefix`.
    fn files_under(storage: &FailingStorage, prefix: &str) -> Vec<String> {
        let mut files: Vec<String> = storage
            .list_files()
            .unwrap()
            .into_iter()
            .filter(|name| name.starts_with(prefix))
            .collect();
        files.sort();
        files
    }

    /// Issue #1876 — `discard_field` commits what the writer buffers, then
    /// removes the field with its base weight and deletes its files at once,
    /// where `delete_field` leaves them until the field is added again. The
    /// other field keeps its documents, the buffered one among them.
    #[tokio::test]
    async fn discard_field_removes_the_field_and_deletes_its_files() {
        let fixture = store_with_stale_searcher().await;
        assert!(!files_under(&fixture.index_storage, "a/").is_empty());

        fixture.store.discard_field("a").await.unwrap();

        match search_ids(&fixture.store, "a") {
            Err(LaurusError::InvalidArgument(message))
                if message.contains("unknown vector field 'a'") => {}
            other => panic!("a search of the discarded field returned {other:?}"),
        }
        assert_eq!(
            files_under(&fixture.index_storage, "a/"),
            Vec::<String>::new()
        );
        assert!(!fixture.store.base_weights.read().contains_key("a"));
        assert_eq!(search_ids(&fixture.store, "b").unwrap(), vec![1, 2]);
    }

    /// Issue #1876 — when the writer cannot commit what it buffers,
    /// `discard_field` fails before anything changes: the field and its
    /// files stay, and a later call removes them. A writer kept with the
    /// field's buffered vectors would write them back into the emptied
    /// directory on its next commit.
    #[tokio::test]
    async fn discard_field_fails_before_anything_changes_while_the_writer_cannot_commit() {
        let fixture = store_with_stale_searcher().await;
        *fixture.index_storage.fail_create_prefix.lock() = Some("a/");
        assert!(fixture.store.discard_field("a").await.is_err());
        fixture.assert_failure_hit();
        assert_eq!(search_ids(&fixture.store, "a").unwrap(), vec![1]);
        assert!(fixture.store.base_weights.read().contains_key("a"));

        fixture.store.discard_field("a").await.unwrap();
        assert_eq!(
            files_under(&fixture.index_storage, "a/"),
            Vec::<String>::new()
        );
        assert_eq!(search_ids(&fixture.store, "b").unwrap(), vec![1, 2]);
    }

    /// Issue #1500 — a failed auto-compaction drops a retained writer, as a
    /// finished one does: a compaction that failed partway may already have
    /// rewritten the index behind it, and the writer would then write the
    /// reclaimed vectors back on its next commit.
    #[tokio::test]
    async fn commit_whose_auto_compact_fails_drops_the_retained_writer() {
        use crate::vector::index::config::HnswIndexConfig;

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = VectorIndexTypeConfig::HNSW(HnswIndexConfig {
            dimension: 4,
            segmented: false,
            ..Default::default()
        });
        let inner =
            VectorIndexFactory::open_or_create(storage.clone(), "vector_index", config).unwrap();
        assert!(
            inner.retain_writer_after_commit(),
            "precondition: the monolithic HNSW index retains its writer"
        );
        let armed = Arc::new(parking_lot::Mutex::new(None));
        let store = VectorStore {
            index: Box::new(FailingIndex {
                inner,
                armed: armed.clone(),
                storage,
            }),
            writer_cache: Mutex::new(None),
            searcher_cache: parking_lot::RwLock::new(None),
            config: None,
            base_weights: parking_lot::RwLock::new(HashMap::new()),
            pooling_budget: PoolingBudget::for_this_machine(),
        };
        let upsert = |doc_id: u64| {
            let doc = Document::builder()
                .add_field("vec", DataValue::Vector(vec![doc_id as f32; 4]))
                .build();
            store.upsert_document_by_internal_id(doc_id, doc)
        };

        upsert(1).await.unwrap();
        store.commit().await.unwrap();
        assert!(
            store.writer_cache.lock().await.is_some(),
            "precondition: a commit keeps the writer"
        );

        upsert(2).await.unwrap();
        *armed.lock() = Some(IndexCall::MaybeAutoCompact);
        store.commit().await.unwrap();
        assert!(armed.lock().is_none(), "the index failure was not hit");
        assert!(
            store.writer_cache.lock().await.is_none(),
            "a failed auto-compaction must drop the retained writer"
        );
    }

    /// Issue #1435 — as above, for a failed storage sync.
    #[tokio::test]
    async fn commit_failing_to_sync_drops_stale_searcher() {
        let fixture = store_with_stale_searcher().await;
        fixture
            .store_storage
            .fail_sync
            .store(true, std::sync::atomic::Ordering::SeqCst);
        assert!(fixture.store.commit().await.is_err());
        fixture.assert_failure_hit();

        assert_eq!(search_ids(&fixture.store, "b").unwrap(), vec![1, 2]);
    }

    /// Issue #1435 — as above, for a failed index refresh.
    #[tokio::test]
    async fn commit_failing_to_refresh_drops_stale_searcher() {
        let fixture = store_with_stale_searcher().await;
        *fixture.armed.lock() = Some(IndexCall::Refresh);
        assert!(fixture.store.commit().await.is_err());
        fixture.assert_failure_hit();

        assert_eq!(search_ids(&fixture.store, "b").unwrap(), vec![1, 2]);
    }

    /// Issue #1435 — an optimization that fails after the writer's commit
    /// must not keep the searcher built before that commit.
    #[tokio::test]
    async fn optimize_failure_after_flush_drops_stale_searcher() {
        let fixture = store_with_stale_searcher().await;
        *fixture.armed.lock() = Some(IndexCall::Optimize);
        assert!(fixture.store.optimize().await.is_err());
        fixture.assert_failure_hit();

        assert_eq!(search_ids(&fixture.store, "b").unwrap(), vec![1, 2]);
    }

    /// Issue #1435 — a failed flush in `optimize` must drop the cached
    /// searcher, as `commit` does: the multi-field writer commits field `a`
    /// even though field `b` fails, so doc 2 is published in `a`.
    #[tokio::test]
    async fn optimize_flush_failure_drops_stale_searcher() {
        let fixture = store_with_stale_searcher().await;
        *fixture.index_storage.fail_create_prefix.lock() = Some("b/segment_");
        assert!(fixture.store.optimize().await.is_err());
        fixture.assert_failure_hit();

        assert_eq!(search_ids(&fixture.store, "a").unwrap(), vec![1, 2]);
    }

    /// Issue #1435 — a rebuild (`purge: false`) that fails after the writer's
    /// commit must not keep the searcher built before that commit.
    #[tokio::test]
    async fn rebuild_failure_after_flush_drops_stale_searcher() {
        let fixture = store_with_stale_searcher().await;
        *fixture.armed.lock() = Some(IndexCall::RebuildField);
        let rebuilt = fixture
            .store
            .rebuild_field("a", &flat_option().into(), FieldEmbedderChange::Keep, false)
            .await;
        assert!(rebuilt.is_err());
        fixture.assert_failure_hit();

        assert_eq!(search_ids(&fixture.store, "b").unwrap(), vec![1, 2]);
    }

    /// Issue #1435 — as above, for a purge that fails to remove the field.
    #[tokio::test]
    async fn purge_failing_to_remove_drops_stale_searcher() {
        let fixture = store_with_stale_searcher().await;
        *fixture.armed.lock() = Some(IndexCall::RemoveField);
        let rebuilt = fixture
            .store
            .rebuild_field("a", &flat_option().into(), FieldEmbedderChange::Keep, true)
            .await;
        assert!(rebuilt.is_err());
        fixture.assert_failure_hit();

        assert_eq!(search_ids(&fixture.store, "b").unwrap(), vec![1, 2]);
    }

    /// Issue #1435 — a purge that removed the field but failed to re-create
    /// it must not keep the searcher built before: besides missing doc 2,
    /// that searcher would still search the purged field.
    #[tokio::test]
    async fn purge_failing_to_recreate_drops_stale_searcher() {
        let fixture = store_with_stale_searcher().await;
        *fixture.armed.lock() = Some(IndexCall::AddField);
        let rebuilt = fixture
            .store
            .rebuild_field("a", &flat_option().into(), FieldEmbedderChange::Keep, true)
            .await;
        assert!(rebuilt.is_err());
        fixture.assert_failure_hit();

        assert_eq!(search_ids(&fixture.store, "b").unwrap(), vec![1, 2]);
        let err = search_ids(&fixture.store, "a").unwrap_err();
        assert!(
            err.to_string().contains("unknown vector field 'a'"),
            "unexpected error: {err}"
        );
    }

    /// Issue #1435 — a failed flush in `rebuild_field` must drop the cached
    /// searcher, as in `optimize_flush_failure_drops_stale_searcher`.
    #[tokio::test]
    async fn rebuild_flush_failure_drops_stale_searcher() {
        let fixture = store_with_stale_searcher().await;
        *fixture.index_storage.fail_create_prefix.lock() = Some("b/segment_");
        let rebuilt = fixture
            .store
            .rebuild_field("a", &flat_option().into(), FieldEmbedderChange::Keep, false)
            .await;
        assert!(rebuilt.is_err());
        fixture.assert_failure_hit();

        assert_eq!(search_ids(&fixture.store, "a").unwrap(), vec![1, 2]);
    }

    /// Issue #1527 — a document re-added under the id it was deleted with,
    /// without a commit, survives a rebuild. The re-add clears the mark in
    /// memory while the field's `.delmap` still holds it, so a rebuild that
    /// read the marks from storage only dropped both versions. Ten documents
    /// keep one delete below the auto-compaction threshold, which would
    /// otherwise reclaim the mark at the commit.
    #[tokio::test]
    async fn rebuild_keeps_a_document_re_added_since_the_last_commit() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = VectorIndexConfig::builder()
            .add_field("a", flat_option())
            .unwrap()
            .add_field("b", flat_option())
            .unwrap()
            .build()
            .unwrap();
        let store = VectorStore::new(storage.clone(), config).unwrap();
        for doc_id in 1..=10 {
            put_doc(&store, doc_id).await;
        }
        store.commit().await.unwrap();
        store.delete_document_by_internal_id(1).await.unwrap();
        store.commit().await.unwrap();
        assert!(
            storage.file_exists("a/index.delmap"),
            "the committed delete is on storage"
        );

        put_doc(&store, 1).await;
        store
            .rebuild_field("a", &flat_option().into(), FieldEmbedderChange::Keep, false)
            .await
            .unwrap();
        let all: Vec<u64> = (1..=10).collect();
        assert_eq!(search_ids(&store, "a").unwrap(), all);
        store.commit().await.unwrap();
        assert_eq!(search_ids(&store, "a").unwrap(), all);
    }

    /// Issue #1543: a search while a field is rebuilt, after the rebuild's
    /// merge has published and before the field uses the rebuilt index,
    /// returns the field as it was instead of failing on a replaced
    /// segment's file. The commit drops the cached searcher, so that search
    /// builds one over the field's old index, whose readers no search has
    /// loaded yet.
    #[tokio::test]
    async fn a_search_during_a_rebuild_reads_the_field_as_it_was() {
        use std::cell::RefCell;
        use std::rc::Rc;

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = VectorIndexConfig::builder()
            .add_field("a", flat_option())
            .unwrap()
            .add_field("b", flat_option())
            .unwrap()
            .build()
            .unwrap();
        let store = Arc::new(VectorStore::new(storage, config).unwrap());
        for doc_id in 1..=10 {
            put_doc(&store, doc_id).await;
        }
        store.commit().await.unwrap();
        store.delete_document_by_internal_id(1).await.unwrap();
        store.commit().await.unwrap();

        let during = Rc::new(RefCell::new(None));
        {
            let store = Arc::clone(&store);
            let during = Rc::clone(&during);
            crate::vector::index::multi_field::test_hooks::set_before_swap(move || {
                *during.borrow_mut() = Some(search_ids(&store, "a"));
            });
        }
        store
            .rebuild_field("a", &flat_option().into(), FieldEmbedderChange::Keep, false)
            .await
            .unwrap();

        let live: Vec<u64> = (2..=10).collect();
        match during.take() {
            Some(Ok(ids)) => assert_eq!(ids, live, "the search during the rebuild"),
            Some(Err(e)) => panic!("the search during the rebuild failed: {e}"),
            None => panic!("the hook before the swap did not run"),
        }
        assert_eq!(search_ids(&store, "a").unwrap(), live);
    }

    /// Issue #1678: a search that builds its searcher while
    /// `VectorStore::optimize` merges the field returns the live documents
    /// instead of failing on a replaced segment's file. The commit drops the
    /// cached searcher, so the search lists the field's segments; a hook
    /// right after the listing starts the optimize on another thread and
    /// waits until the merge has published and waits to delete the files.
    #[tokio::test]
    async fn a_search_during_an_optimize_reads_the_segments_it_listed() {
        use std::cell::RefCell;
        use std::rc::Rc;
        use std::sync::mpsc;
        use std::time::Duration;

        use crate::vector::index::segment::manager::test_hooks;

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = VectorIndexConfig::builder()
            .add_field("a", flat_option())
            .unwrap()
            .add_field("b", flat_option())
            .unwrap()
            .build()
            .unwrap();
        let store = Arc::new(VectorStore::new(storage, config).unwrap());
        for docs in [1..=5, 6..=10] {
            for doc_id in docs {
                put_doc(&store, doc_id).await;
            }
            store.commit().await.unwrap();
        }
        store.delete_document_by_internal_id(1).await.unwrap();
        store.commit().await.unwrap();

        let first = Rc::new(RefCell::new(None));
        let merger = Rc::new(RefCell::new(None));
        {
            let store = Arc::clone(&store);
            let first = Rc::clone(&first);
            let merger = Rc::clone(&merger);
            test_hooks::set_after_listing(move || {
                let (events, received) = mpsc::channel();
                let handle = std::thread::spawn(move || {
                    let waiting = events.clone();
                    test_hooks::set_when_deletion_waits(move || {
                        let _ = waiting.send("waiting".to_string());
                    });
                    let optimized = tokio::runtime::Builder::new_current_thread()
                        .build()
                        .unwrap()
                        .block_on(store.optimize());
                    let _ = events.send(match optimized {
                        Ok(()) => "finished".to_string(),
                        Err(e) => format!("failed: {e}"),
                    });
                });
                *first.borrow_mut() = received.recv_timeout(Duration::from_secs(60)).ok();
                *merger.borrow_mut() = Some((handle, received));
            });
        }

        let during = search_ids(&store, "a");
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

        let live: Vec<u64> = (2..=10).collect();
        match during {
            Ok(ids) => assert_eq!(ids, live, "the search during the optimize"),
            Err(e) => panic!("the search during the optimize failed: {e}"),
        }
        assert_eq!(
            events,
            ["waiting", "finished"],
            "the optimize waits for the search's build, then succeeds"
        );
        assert_eq!(search_ids(&store, "a").unwrap(), live);
    }

    /// Issue #1842: a search started on a thread that is already inside a
    /// search of the store returns while a commit waits for the searcher
    /// cache. A rayon worker starts one when, waiting inside a search's
    /// segment fanout, it steals another search. A search that held the
    /// cache's read lock while it ran made the nested search's read lock
    /// wait behind the commit's write lock, which waited for the outer
    /// search: a deadlock.
    ///
    /// The searches and the commit run on detached threads, so that a
    /// deadlock fails the test at the timeout instead of hanging it.
    #[test]
    fn a_search_inside_a_search_returns_while_a_commit_waits_for_the_searcher_cache() {
        use std::cell::RefCell;
        use std::rc::Rc;
        use std::sync::mpsc;
        use std::time::{Duration, Instant};

        let runtime = || {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap()
        };
        let config = VectorIndexConfig::builder()
            .add_field("a", flat_option())
            .unwrap()
            .add_field("b", flat_option())
            .unwrap()
            .build()
            .unwrap();
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = Arc::new(VectorStore::new(storage, config).unwrap());
        runtime().block_on(async {
            put_doc(&store, 1).await;
            store.commit().await.unwrap();
            put_doc(&store, 2).await;
        });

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
                                let _ = committed.send(runtime().block_on(store.commit()));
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
                        *nested.borrow_mut() = Some(search_ids(&store, "a"));
                    });
                }
                let outer = search_ids(&store, "a");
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

    /// Issue #1457 — a purge to a Flat or IVF option with a product
    /// quantizer is rejected before the field's data is discarded.
    #[tokio::test]
    async fn rebuild_rejects_product_quantization_on_flat_and_ivf_before_purging() {
        use crate::vector::core::field::{FieldOption, IvfOption};
        use crate::vector::core::quantization::QuantizationMethod;

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = VectorIndexConfig::builder()
            .add_field("a", flat_option())
            .unwrap()
            .add_field("b", flat_option())
            .unwrap()
            .build()
            .unwrap();
        let store = VectorStore::new(storage, config).unwrap();
        put_doc(&store, 1).await;
        store.commit().await.unwrap();

        let pq = QuantizationMethod::ProductQuantization { subvector_count: 2 };
        let options = [
            ("Flat", FieldOption::Flat(flat_option().quantizer(pq))),
            (
                "IVF",
                FieldOption::Ivf(IvfOption {
                    dimension: 4,
                    quantizer: pq,
                    ..Default::default()
                }),
            ),
        ];
        for (kind, option) in options {
            let err = store
                .rebuild_field("a", &option, FieldEmbedderChange::Keep, true)
                .await
                .unwrap_err();
            let expected = format!("field 'a': {kind} does not support quantizer");
            assert!(
                matches!(&err, LaurusError::InvalidArgument(m) if m.contains(&expected)),
                "unexpected error: {err:?}"
            );
            assert_eq!(search_ids(&store, "a").unwrap(), vec![1], "{kind}");
        }
    }

    /// Issue #1479 — a purge to an option whose parameters the new index
    /// cannot work with (HNSW included, which has no quantizer rule) is
    /// rejected before the field's data is discarded.
    #[tokio::test]
    async fn rebuild_rejects_unusable_parameters_before_purging() {
        use crate::vector::core::field::{FieldOption, HnswOption};

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = VectorIndexConfig::builder()
            .add_field("a", flat_option())
            .unwrap()
            .add_field("b", flat_option())
            .unwrap()
            .build()
            .unwrap();
        let store = VectorStore::new(storage, config).unwrap();
        put_doc(&store, 1).await;
        store.commit().await.unwrap();

        let options = [
            (
                FieldOption::Hnsw(HnswOption::new(4).m(1)),
                "field 'a': HNSW m must be at least 2, got 1",
            ),
            (
                FieldOption::Flat(flat_option().dimension(0)),
                "field 'a': Flat dimension must be greater than 0",
            ),
        ];
        for (option, expected) in options {
            let err = store
                .rebuild_field("a", &option, FieldEmbedderChange::Keep, true)
                .await
                .unwrap_err();
            assert!(
                matches!(&err, LaurusError::InvalidArgument(m) if m == expected),
                "unexpected error: {err:?}"
            );
            assert_eq!(search_ids(&store, "a").unwrap(), vec![1], "{expected}");
        }
    }

    /// Issue #1445 fixture: a store over two Flat fields `a` and `b` with doc
    /// 1 committed and a searcher already cached over that commit, like
    /// [`store_with_stale_searcher`] -- but doc 1 is inserted through the
    /// index's own writer directly, bypassing
    /// [`VectorStore::upsert_document_by_internal_id`]'s delete-before-add
    /// dance ([`write_vectors`](VectorStore::write_vectors) always calls
    /// `writer.delete_document` first, which eagerly creates a field's
    /// deletion bitmap even on its very first write, via
    /// `SegmentedCore::mark_deleted`'s `create_if_missing: true`). Both
    /// fields therefore have no deletion bitmap at all when the searcher
    /// below is built and cached -- `SegmentedIndex::searcher` captures
    /// `None` -- which is the condition the Issue's bug depends on: once a
    /// field's bitmap is created later, a `Some(Arc<DeletionBitmap>)`
    /// captured by an earlier searcher is a live, shared reference that
    /// sees later mutations on its own, but a searcher that captured `None`
    /// has no such reference to see the bitmap created after it.
    async fn store_with_searcher_cached_before_any_bitmap() -> StaleSearcherFixture {
        let memory: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index_storage = Arc::new(FailingStorage::new(memory));
        let config = VectorIndexConfig::builder()
            .add_field("a", flat_option())
            .unwrap()
            .add_field("b", flat_option())
            .unwrap()
            .build()
            .unwrap();
        let VectorStore {
            index,
            writer_cache,
            searcher_cache,
            config,
            base_weights,
            pooling_budget,
        } = VectorStore::new(index_storage.clone(), config).unwrap();
        let armed = Arc::new(parking_lot::Mutex::new(None));
        let store_storage = Arc::new(FailingStorage::new(index_storage.clone()));
        let store = VectorStore {
            index: Box::new(FailingIndex {
                inner: index,
                armed: armed.clone(),
                storage: store_storage.clone(),
            }),
            writer_cache,
            searcher_cache,
            config,
            base_weights,
            pooling_budget,
        };

        let vector = Vector::new(vec![1.0; 4]);
        let mut writer = store.index.writer().unwrap();
        writer
            .add_vectors(vec![
                (1, "a".to_string(), vector.clone()),
                (1, "b".to_string(), vector),
            ])
            .unwrap();
        writer.commit().unwrap();

        assert_eq!(search_ids(&store, "b").unwrap(), vec![1]);

        StaleSearcherFixture {
            store,
            armed,
            index_storage,
            store_storage,
        }
    }

    /// Issue #1445 — `MultiFieldVectorIndex::soft_delete_document`'s
    /// `try_all` keeps marking every field it can before returning the first
    /// error, so a soft delete that fails still leaves doc 1 marked deleted.
    /// Field `b` has no deletion bitmap before this call (see
    /// [`store_with_searcher_cached_before_any_bitmap`]), so the searcher
    /// cached before it captured `None` and will not see the mark unless
    /// `delete_document_by_internal_id` drops the cache on this error path
    /// too, same as `commit`/`optimize`/`rebuild_field` already do (Issue
    /// #1435).
    #[tokio::test]
    async fn soft_delete_failure_drops_stale_searcher() {
        let fixture = store_with_searcher_cached_before_any_bitmap().await;
        *fixture.armed.lock() = Some(IndexCall::SoftDelete);
        assert!(
            fixture
                .store
                .delete_document_by_internal_id(1)
                .await
                .is_err()
        );
        fixture.assert_failure_hit();

        assert_eq!(search_ids(&fixture.store, "b").unwrap(), Vec::<u64>::new());
    }

    /// A store with a multi-vector field `tokens` (4 dimensions, Cosine,
    /// pool factor 2) and a Flat field `flat`.
    fn pooling_store() -> VectorStore {
        use crate::vector::core::field::{FieldOption, MultiVectorOption};

        let config = VectorIndexConfig::builder()
            .add_field(
                "tokens",
                FieldOption::MultiVector(MultiVectorOption::new(4).pool_factor(2)),
            )
            .unwrap()
            .add_field("flat", flat_option())
            .unwrap()
            .build()
            .unwrap();
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        VectorStore::new(storage, config).unwrap()
    }

    fn token_array(count: usize) -> DataValue {
        DataValue::VectorArray(
            (0..count)
                .map(|i| vec![1.0 + i as f32, 0.5, -0.25 * i as f32, 0.125])
                .collect(),
        )
    }

    /// Issue #1429: embedding pools a pooling multi-vector field's
    /// document before the writer is taken, exactly as
    /// `TokenPooling::apply` does, and leaves alone other fields and
    /// documents that pooling would not shorten.
    #[tokio::test]
    async fn embed_fields_pools_documents_that_pooling_shortens() {
        let store = pooling_store();
        let (long, short) = (token_array(9), token_array(2));
        let flat = DataValue::Vector(vec![1.0, 0.0, 0.0, 0.0]);
        let fields = store
            .embed_fields(&[("tokens", &long), ("flat", &flat)])
            .await
            .unwrap();
        assert_eq!(fields[0].field, "tokens");
        let pooled = fields[0].pooled.as_ref().expect("9 vectors pool to 5");
        let expected = TokenPooling::new(4, 2, true)
            .apply(&fields[0].vectors)
            .unwrap();
        assert_eq!(pooled.pooling(), expected.pooling());
        assert_eq!(pooled.vectors(), expected.vectors());
        assert_eq!(fields[1].field, "flat");
        assert!(fields[1].pooled.is_none());

        let fields = store.embed_fields(&[("tokens", &short)]).await.unwrap();
        assert!(fields[0].pooled.is_none());
    }

    /// Without a tokio runtime the pooling runs inline instead of on the
    /// runtime's blocking pool.
    #[test]
    fn embed_fields_pools_without_a_tokio_runtime() {
        let store = pooling_store();
        let long = token_array(9);
        let fields = futures::executor::block_on(store.embed_fields(&[("tokens", &long)])).unwrap();
        assert!(fields[0].pooled.is_some());
    }

    /// Issue #1494 — `update_field_config` checks the option before it
    /// touches the field (the engine checks first, but the store is
    /// public): an IVF `n_probe` of `0`, which the field's index alone
    /// would accept, is refused, and so are a field the store does not have
    /// and a dimension the field's index refuses. No refusal changes a base
    /// weight; a valid option does.
    #[test]
    fn update_field_config_refuses_an_invalid_option_and_an_unknown_field() {
        use crate::vector::core::field::{FieldOption, IvfOption};

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = VectorIndexConfig::builder()
            .add_field("a", IvfOption::new(4))
            .unwrap()
            .build()
            .unwrap();
        let store = VectorStore::new(storage, config).unwrap();
        let weighted =
            |n_probe| FieldOption::Ivf(IvfOption::new(4).n_probe(n_probe).base_weight(3.0));

        let invalid = store.update_field_config("a", &weighted(0)).unwrap_err();
        assert!(
            matches!(invalid, LaurusError::InvalidArgument(_)),
            "{invalid}"
        );
        let unknown = store
            .update_field_config("nosuch", &weighted(1))
            .unwrap_err();
        assert!(
            matches!(unknown, LaurusError::InvalidArgument(_)),
            "{unknown}"
        );
        // A valid option the field's index refuses; the error names the
        // field.
        let other_dimension = FieldOption::Ivf(IvfOption::new(8).base_weight(3.0));
        let refused = store
            .update_field_config("a", &other_dimension)
            .unwrap_err();
        assert!(
            matches!(&refused, LaurusError::InvalidArgument(m) if m.contains("vector field 'a'")),
            "{refused}"
        );
        assert_eq!(store.base_weight_of("a"), 1.0);
        assert!(!store.base_weights.read().contains_key("nosuch"));

        store.update_field_config("a", &weighted(1)).unwrap();
        assert_eq!(store.base_weight_of("a"), 3.0);
    }

    /// The number of segments the one segment manifest on `storage` lists.
    fn manifest_segment_entries(storage: &dyn Storage) -> usize {
        let manifests: Vec<String> = storage
            .list_files()
            .unwrap()
            .into_iter()
            .filter(|file| file.ends_with("segments.json"))
            .collect();
        let [manifest] = manifests.as_slice() else {
            panic!("one manifest expected: {manifests:?}");
        };
        let bytes = crate::storage::manifest::test_support::read_file(storage, manifest);
        String::from_utf8_lossy(&bytes)
            .matches("\"segment_id\"")
            .count()
    }

    /// A field of each kind of segmented vector index, named after it, with
    /// 4-dimensional vectors. `tokens` is a MultiVector field.
    fn field_kinds() -> [(&'static str, crate::vector::core::field::FieldOption); 4] {
        use crate::vector::core::field::{
            FieldOption, FlatOption, HnswOption, IvfOption, MultiVectorOption,
        };

        [
            (
                "flat",
                FieldOption::Flat(FlatOption {
                    dimension: 4,
                    ..Default::default()
                }),
            ),
            (
                "hnsw",
                FieldOption::Hnsw(HnswOption {
                    dimension: 4,
                    ..Default::default()
                }),
            ),
            (
                "ivf",
                FieldOption::Ivf(IvfOption {
                    dimension: 4,
                    n_clusters: 1,
                    n_probe: 1,
                    ..Default::default()
                }),
            ),
            (
                "tokens",
                FieldOption::MultiVector(MultiVectorOption::new(4)),
            ),
        ]
    }

    /// A document with `doc_id`'s vector in each of `fields`, as two token
    /// vectors in the MultiVector field `tokens`.
    fn field_doc(fields: &[&str], doc_id: u64) -> Document {
        let vector = vec![doc_id as f32; 4];
        let mut builder = Document::builder();
        for field in fields {
            let value = if *field == "tokens" {
                DataValue::VectorArray(vec![vector.clone(), vector.clone()])
            } else {
                DataValue::Vector(vector.clone())
            };
            builder = builder.add_field(*field, value);
        }
        builder.build()
    }

    /// Issue #1583: a commit whose registration of its new segment in the
    /// manifest fails keeps its writer, and the next commit retries from
    /// it. The retry registers the segment once, whether the failed save
    /// published nothing (the rename failed) or published the manifest and
    /// failed the sync after it, so each document is found once, before and
    /// after a reopen.
    #[tokio::test]
    async fn a_commit_retried_after_a_failed_segment_registration_finds_each_document_once() {
        use crate::storage::manifest::test_support::FailSyncAfterRename;
        use std::sync::atomic::Ordering;

        let mut wrong = Vec::new();
        for (field, option) in field_kinds() {
            for published in [false, true] {
                let case = format!(
                    "{field}, {}",
                    if published {
                        "published, sync failed"
                    } else {
                        "not published"
                    }
                );
                let inner: Arc<dyn Storage> =
                    Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
                let failing = Arc::new(FailSyncAfterRename::new(inner.clone(), "segments.json"));
                let config = VectorIndexConfig::builder()
                    .add_field(field, option.clone())
                    .unwrap()
                    .build()
                    .unwrap();
                let store = VectorStore::new(failing.clone(), config.clone()).unwrap();
                // The field's first manifest, so that the failure below hits
                // the save that registers the segment: a field saves its
                // manifest before its first segment file (Issue #1816).
                store.commit_through(1, || Ok(())).await.unwrap();
                for doc_id in 1..=3u64 {
                    store
                        .upsert_document_by_internal_id(doc_id, field_doc(&[field], doc_id))
                        .await
                        .unwrap();
                }

                failing.fail_rename.store(!published, Ordering::SeqCst);
                failing.armed.store(true, Ordering::SeqCst);
                let first = store.commit().await;
                failing.armed.store(false, Ordering::SeqCst);
                if first.is_ok() || failing.failures.load(Ordering::SeqCst) == 0 {
                    wrong.push(format!(
                        "{case}: the first commit must fail on the manifest save: {first:?}"
                    ));
                    continue;
                }
                if let Err(e) = store.commit().await {
                    wrong.push(format!("{case}: the retried commit failed: {e}"));
                    continue;
                }
                // The retry saved the manager's in-memory list, so the
                // manifest lists what the manager holds.
                let entries = manifest_segment_entries(inner.as_ref());
                if entries != 1 {
                    wrong.push(format!("{case}: the manifest lists {entries} segments"));
                }
                // A MultiVector field is read by late-interaction rescoring,
                // not searched.
                if field != "tokens" {
                    match search_ids(&store, field) {
                        Ok(ids) if ids == [1, 2, 3] => {}
                        other => wrong.push(format!("{case}: search after the retry: {other:?}")),
                    }
                }
                drop(store);

                let reopened = VectorStore::new(inner.clone(), config).unwrap();
                if field != "tokens" {
                    match search_ids(&reopened, field) {
                        Ok(ids) if ids == [1, 2, 3] => {}
                        other => wrong.push(format!("{case}: search after a reopen: {other:?}")),
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1810: a commit through a checkpoint saves each vector field's
    /// manifest once, whether it adds, replaces or only deletes: the save
    /// that registers the sealed segment also publishes the checkpoint. A
    /// field writes its deletion bitmap before that save, whose first sync
    /// makes the bitmap durable. The checkpoint is published, also after a
    /// reopen.
    ///
    /// The first round puts seven documents so that the two deletes stay
    /// below the automatic compaction's ratio, whose merge would save the
    /// manifests again.
    #[tokio::test]
    async fn a_commit_through_saves_each_fields_manifest_once() {
        use crate::storage::manifest::test_support::CreateHook;

        let fields = field_kinds().map(|(field, _)| field);
        let mut builder = VectorIndexConfig::builder();
        for (field, option) in field_kinds() {
            builder = builder.add_field(field, option).unwrap();
        }
        let config = builder.build().unwrap();
        let inner: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let hooked = Arc::new(CreateHook::new(inner.clone()));
        let store = VectorStore::new(hooked.clone(), config.clone()).unwrap();
        // Each field's first manifest, which a field saves before its first
        // segment file (Issue #1816), so that each round counts its commit's
        // own saves. The order of a field's first commit is checked by
        // `a_fields_first_commit_saves_its_manifest_before_its_first_segment_file`.
        store.commit_through(5, || Ok(())).await.unwrap();

        let mut wrong = Vec::new();
        for (round, seq) in [("adding", 10), ("replacing", 20), ("deleting", 30)] {
            match round {
                "adding" => {
                    for doc_id in 1..=7 {
                        store
                            .upsert_document_by_internal_id(doc_id, field_doc(&fields, doc_id))
                            .await
                            .unwrap();
                    }
                }
                "replacing" => {
                    store.delete_document_by_internal_id(1).await.unwrap();
                    store
                        .upsert_document_by_internal_id(8, field_doc(&fields, 8))
                        .await
                        .unwrap();
                }
                _ => store.delete_document_by_internal_id(2).await.unwrap(),
            }
            hooked.take_created();
            store.commit_through(seq, || Ok(())).await.unwrap();
            let created = hooked.take_created();

            for field in fields {
                let mine: Vec<&String> = created
                    .iter()
                    .filter(|name| name.starts_with(&format!("{field}/")))
                    .collect();
                let position = |file: &str| {
                    let name = format!("{field}/{file}");
                    mine.iter()
                        .enumerate()
                        .filter(|(_, created)| ***created == name)
                        .map(|(i, _)| i)
                        .collect::<Vec<_>>()
                };
                let saves = position("segments.json.tmp");
                if saves.len() != 1 {
                    wrong.push(format!(
                        "{round} commit, {field}: {} saves of segments.json: {mine:?}",
                        saves.len()
                    ));
                }
                if round != "adding" {
                    let bitmap = position("index.delmap.tmp");
                    let written_first = bitmap
                        .first()
                        .is_some_and(|bitmap| saves.iter().all(|save| bitmap < save));
                    if !written_first {
                        wrong.push(format!(
                            "{round} commit, {field}: the bitmap must be written before every \
                             save of segments.json: {mine:?}"
                        ));
                    }
                }
            }
            if store.last_wal_seq() != seq {
                wrong.push(format!(
                    "{round} commit: last_wal_seq is {}, not {seq}",
                    store.last_wal_seq()
                ));
            }
        }
        drop(store);

        let reopened = VectorStore::new(inner, config).unwrap();
        if reopened.last_wal_seq() != 30 {
            wrong.push(format!(
                "after a reopen: last_wal_seq is {}",
                reopened.last_wal_seq()
            ));
        }
        // A MultiVector field is read by late-interaction rescoring, not
        // searched.
        let live: Vec<u64> = (3..=8).collect();
        for field in ["flat", "hnsw", "ivf"] {
            match search_ids(&reopened, field) {
                Ok(ids) if ids == live => {}
                other => wrong.push(format!("{field}: search after a reopen: {other:?}")),
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1810: a commit through a checkpoint that fails to write a
    /// field's deletion bitmap publishes no checkpoint, and the retry finds
    /// each document once, with the field's manifest listing each segment
    /// once and carrying the checkpoint, also after a reopen.
    #[tokio::test]
    async fn a_commit_whose_bitmap_write_fails_keeps_its_writer_and_registers_once() {
        use crate::storage::manifest::test_support::CreateHook;
        use std::sync::atomic::{AtomicBool, Ordering};

        let mut wrong = Vec::new();
        for (field, option) in field_kinds() {
            let inner: Arc<dyn Storage> =
                Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let hooked = Arc::new(CreateHook::new(inner.clone()));
            let config = VectorIndexConfig::builder()
                .add_field(field, option)
                .unwrap()
                .build()
                .unwrap();
            let store = VectorStore::new(hooked.clone(), config.clone()).unwrap();
            for doc_id in 1..=5 {
                store
                    .upsert_document_by_internal_id(doc_id, field_doc(&[field], doc_id))
                    .await
                    .unwrap();
            }
            store.commit_through(10, || Ok(())).await.unwrap();
            store.delete_document_by_internal_id(1).await.unwrap();
            store
                .upsert_document_by_internal_id(6, field_doc(&[field], 6))
                .await
                .unwrap();

            let armed = Arc::new(AtomicBool::new(true));
            let injected = armed.clone();
            hooked.set_hook(move |name| {
                if name.ends_with("index.delmap.tmp") && injected.swap(false, Ordering::SeqCst) {
                    return Err(LaurusError::storage(format!("injected failure on {name}")));
                }
                Ok(())
            });
            let first = store.commit_through(20, || Ok(())).await;
            hooked.clear_hook();
            if first.is_ok() || armed.load(Ordering::SeqCst) {
                wrong.push(format!(
                    "{field}: the first commit must fail on the bitmap: {first:?}"
                ));
                continue;
            }
            if store.last_wal_seq() != 10 {
                wrong.push(format!(
                    "{field}: the failed commit published checkpoint {}",
                    store.last_wal_seq()
                ));
            }
            if let Err(e) = store.commit_through(20, || Ok(())).await {
                wrong.push(format!("{field}: the retried commit failed: {e}"));
                continue;
            }

            let entries = manifest_segment_entries(inner.as_ref());
            if entries != 2 {
                wrong.push(format!("{field}: the manifest lists {entries} segments"));
            }
            let mut check = |when: &str, store: &VectorStore| {
                if store.last_wal_seq() != 20 {
                    wrong.push(format!(
                        "{field}, {when}: last_wal_seq is {}",
                        store.last_wal_seq()
                    ));
                }
                // A MultiVector field is read by late-interaction
                // rescoring, not searched.
                if field != "tokens" {
                    match search_ids(store, field) {
                        Ok(ids) if ids == [2, 3, 4, 5, 6] => {}
                        other => wrong.push(format!("{field}, {when}: search: {other:?}")),
                    }
                }
            };
            check("after the retry", &store);
            drop(store);
            check(
                "after a reopen",
                &VectorStore::new(inner.clone(), config).unwrap(),
            );
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1816: a field whose manifest is lost does not open, and its
    /// segment files stay. An open that started the field empty would sweep
    /// them, and the commits that published them truncated the WAL that
    /// covered them. The error names the field and its manifest. Once the
    /// manifest is restored, the field opens with its documents.
    #[tokio::test]
    async fn a_field_whose_manifest_is_lost_does_not_open_and_keeps_its_segment_files() {
        use crate::storage::manifest::test_support::read_file;

        let mut wrong = Vec::new();
        for (field, option) in field_kinds() {
            let storage: Arc<dyn Storage> =
                Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let config = VectorIndexConfig::builder()
                .add_field(field, option)
                .unwrap()
                .build()
                .unwrap();
            let store = VectorStore::new(storage.clone(), config.clone()).unwrap();
            for doc_id in 1..=3u64 {
                store
                    .upsert_document_by_internal_id(doc_id, field_doc(&[field], doc_id))
                    .await
                    .unwrap();
            }
            store.commit_through(10, || Ok(())).await.unwrap();
            drop(store);

            let manifest = format!("{field}/segments.json");
            let bytes = read_file(storage.as_ref(), &manifest);
            let segment_files: Vec<String> = storage
                .list_files()
                .unwrap()
                .into_iter()
                .filter(|name| name.starts_with(&format!("{field}/segment_")))
                .collect();
            if segment_files.is_empty() {
                wrong.push(format!("{field}: the commit wrote no segment file"));
                continue;
            }
            storage.delete_file(&manifest).unwrap();

            match VectorStore::new(storage.clone(), config.clone()) {
                Ok(_) => wrong.push(format!("{field}: the store opened without the manifest")),
                Err(e) => {
                    let message = e.to_string();
                    if !message.contains(&format!("vector field '{field}'"))
                        || !message.contains("segments.json")
                    {
                        wrong.push(format!(
                            "{field}: the error must name the field and its manifest: {message}"
                        ));
                    }
                }
            }
            let deleted: Vec<&String> = segment_files
                .iter()
                .filter(|name| !storage.file_exists(name))
                .collect();
            if !deleted.is_empty() {
                wrong.push(format!("{field}: the failed open deleted {deleted:?}"));
            }

            let mut output = storage.create_output(&manifest).unwrap();
            std::io::Write::write_all(&mut output, &bytes).unwrap();
            output.close().unwrap();
            match VectorStore::new(storage.clone(), config) {
                Ok(restored) => {
                    if restored.last_wal_seq() != 10 {
                        wrong.push(format!(
                            "{field}: with the manifest restored, last_wal_seq is {}",
                            restored.last_wal_seq()
                        ));
                    }
                    // A MultiVector field is read by late-interaction
                    // rescoring, not searched.
                    if field != "tokens" {
                        match search_ids(&restored, field) {
                            Ok(ids) if ids == [1, 2, 3] => {}
                            other => wrong.push(format!(
                                "{field}: search with the manifest restored: {other:?}"
                            )),
                        }
                    }
                }
                Err(e) => wrong.push(format!(
                    "{field}: the store does not open with the manifest restored: {e}"
                )),
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1816: a field's first commit saves the field's manifest before
    /// it writes the field's first segment file. A crash between the two
    /// then leaves a manifest, under which the next open sweeps the file,
    /// rather than a segment file without a manifest, which the open refuses
    /// as a lost manifest. Every file created since the store was built is
    /// checked, the puts' included.
    #[tokio::test]
    async fn a_fields_first_commit_saves_its_manifest_before_its_first_segment_file() {
        use crate::storage::manifest::test_support::CreateHook;

        let fields = field_kinds().map(|(field, _)| field);
        let mut builder = VectorIndexConfig::builder();
        for (field, option) in field_kinds() {
            builder = builder.add_field(field, option).unwrap();
        }
        let config = builder.build().unwrap();
        let inner: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let hooked = Arc::new(CreateHook::new(inner));
        let store = VectorStore::new(hooked.clone(), config).unwrap();
        for doc_id in 1..=3 {
            store
                .upsert_document_by_internal_id(doc_id, field_doc(&fields, doc_id))
                .await
                .unwrap();
        }
        store.commit_through(10, || Ok(())).await.unwrap();
        let created = hooked.take_created();

        let mut wrong = Vec::new();
        for field in fields {
            let first = |prefix: &str| {
                let prefix = format!("{field}/{prefix}");
                created.iter().position(|name| name.starts_with(&prefix))
            };
            match (first("segments.json"), first("segment_")) {
                (Some(manifest), Some(segment)) if manifest < segment => {}
                (manifest, segment) => wrong.push(format!(
                    "{field}: the first save of segments.json is at {manifest:?} and the first \
                     segment file at {segment:?} of {created:?}"
                )),
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1902: `field_holds_live_vector` finds a vector of the field,
    /// committed or buffered since the last commit, for every index kind,
    /// and leaves it out once its document is deleted, before or after a
    /// commit: a soft delete marks the bitmap and leaves the buffered copy.
    /// A vector of another field does not count.
    #[tokio::test]
    async fn field_holds_live_vector_finds_a_live_vector_of_the_field_only() {
        let fields = field_kinds().map(|(field, _)| field);
        let mut wrong = Vec::new();
        for field in fields {
            let others: Vec<&str> = fields.iter().copied().filter(|f| *f != field).collect();
            for stage in ["committed", "buffered"] {
                for deleted in ["live", "deleted", "deleted and committed"] {
                    let mut builder = VectorIndexConfig::builder();
                    for (name, option) in field_kinds() {
                        builder = builder.add_field(name, option).unwrap();
                    }
                    let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
                    let store = VectorStore::new(storage, builder.build().unwrap()).unwrap();
                    store
                        .upsert_document_by_internal_id(1, field_doc(&others, 1))
                        .await
                        .unwrap();
                    store.commit().await.unwrap();
                    if store.field_holds_live_vector(field).await.unwrap() {
                        wrong.push(format!("{field}: the other fields' vectors count"));
                    }
                    store
                        .upsert_document_by_internal_id(2, field_doc(&[field], 2))
                        .await
                        .unwrap();
                    if stage == "committed" {
                        store.commit().await.unwrap();
                    }
                    if deleted != "live" {
                        store.delete_document_by_internal_id(2).await.unwrap();
                    }
                    if deleted == "deleted and committed" {
                        store.commit().await.unwrap();
                    }
                    let holds = store.field_holds_live_vector(field).await.unwrap();
                    if holds != (deleted == "live") {
                        wrong.push(format!("{field}, {stage}, {deleted}: {holds}"));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }
}
