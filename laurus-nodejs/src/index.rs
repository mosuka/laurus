//! Node.js-facing [`Index`] class — the primary entry point for the laurus binding.

use std::path::Path;
use std::sync::Arc;

use crate::cache_limits::JsQueryCacheLimits;
use crate::commit::JsCommitPolicy;
use crate::convert::{data_value_to_json, json_to_document, track_total_hits_param};
use crate::errors::{closed_err, index_dir_err, laurus_err};
use crate::json::Json;
use crate::option_keys::Checked;
use crate::phrase_suggest::{
    JsPhraseSuggestResponse, phrase_suggest_request, to_js_phrase_suggest_response,
};
use crate::query::{JsQuery, JsTermQuery, JsVectorQuery, JsVectorQueryInner, JsVectorTextQuery};
use crate::schema::JsSchema;
use crate::search::{
    JsGroupByOptions, JsHighlightOptions, JsRescoreOptions, JsSearchRequest, JsSearchResponse,
    build_dsl_request, build_lexical_request, build_vector_request, js_group_by_options_to_core,
    js_highlight_options_to_core, js_rescore_options_to_core, limit_and_offset,
    to_js_search_response,
};
use crate::sort::{
    JsDistanceFromOptions, JsSortByOptions, js_distance_from_options_to_core,
    js_sort_by_options_to_core,
};
use crate::spell_correction::spell_correction_from_js;
use crate::suggest::{JsSuggestResponse, suggest_request, to_js_suggest_response};
use crate::wal::JsWalSyncPolicy;
use laurus::index_dir::IndexDirClaim;
use laurus::{Engine, Schema, Storage, StorageConfig, StorageFactory};
use napi::bindgen_prelude::*;
use napi_derive::napi;
use serde_json::Value;

// ---------------------------------------------------------------------------
// Index
// ---------------------------------------------------------------------------

/// Laurus search index — the main entry point for the Node.js binding.
///
/// ## Creating an index
///
/// ```javascript
/// const { Index, Schema } = require("laurus-nodejs");
///
/// // In-memory (ephemeral, great for prototyping)
/// const index = await Index.create();
///
/// // File-based (persistent)
/// const schema = new Schema();
/// schema.addTextField("title");
/// schema.addTextField("body");
/// schema.addHnswField("embedding", 384);
/// const index = await Index.create("./myindex", schema);
/// ```
///
/// ## Adding documents
///
/// ```javascript
/// await index.putDocument("doc1", { title: "Hello", body: "World" });
/// await index.commit();
/// ```
///
/// ## Searching
///
/// ```javascript
/// // DSL string
/// const { results } = await index.search("title:hello");
///
/// // Term query
/// const { results } = await index.searchTerm("body", "rust");
///
/// // Via SearchRequest for full control
/// const req = new SearchRequest();
/// req.setVectorTextQuery(new VectorTextQuery("embedding", "concurrent"));
/// req.setRrfFusion(new RRF(60.0));
/// const { results } = await index.searchWithRequest(req);
/// ```
#[napi(js_name = "Index")]
pub struct JsIndex {
    engine: Option<Arc<Engine>>,
}

#[napi]
impl JsIndex {
    /// Borrow the underlying engine, or a clear "Index is closed" error
    /// once [`Self::close`] has been called.
    fn engine(&self) -> Result<&Arc<Engine>> {
        self.engine.as_ref().ok_or_else(closed_err)
    }

    /// Create a new index, or reopen an existing one.
    ///
    /// When `path` is given, the directory follows the same
    /// `<path>/schema.toml` + `<path>/store/` layout `laurus-cli create
    /// index`/`--index-dir` uses, so an index built here can be opened by
    /// the CLI (and vice versa) without any path juggling.
    ///
    /// * If `<path>/schema.toml` does not yet exist, this **creates** a new
    ///   index: the given `schema` (or an empty one, if omitted) is
    ///   persisted to `<path>/schema.toml`.
    /// * If `<path>/schema.toml` already exists, this **reopens** the
    ///   index: `schema` must be omitted — the persisted schema is loaded
    ///   instead. Passing an explicit `schema` here throws, since it would
    ///   be ambiguous which one should win.
    ///
    /// # Arguments
    ///
    /// * `path` - Directory path for persistent storage.
    ///     Pass `null` or omit for an ephemeral in-memory index.
    /// * `schema` - Schema definition. Only meaningful when *creating* a
    ///     new index; must be omitted when reopening an existing one. If
    ///     omitted for both an in-memory index and a brand-new file-backed
    ///     one, an empty schema is used.
    /// * `wal_sync_policy` - Optional WAL durability policy (see
    ///     `WalSyncPolicy`). When omitted, the default per-record policy is
    ///     used, where every append is fsync'd before it returns.
    /// * `commit_policy` - Optional auto-commit policy (see `CommitPolicy`).
    ///     When omitted, the engine is manual — the caller drives every
    ///     `commit()`.
    /// * `query_cache_limits` - Optional limits of the memory the query
    ///     caches take (see `QueryCacheLimits`). When omitted, the defaults
    ///     apply.
    ///
    /// # Returns
    ///
    /// A new `Index` instance.
    ///
    /// # Errors
    ///
    /// Throws if `path` points at an existing index and `schema` was also
    /// given, if `path` contains an index in the pre-existing
    /// (pre-Issue-1059) flat layout, if `path` has a `store/` but no
    /// `schema.toml` (Issue #1560; the store is kept, so restoring
    /// `schema.toml` opens it again), or if a new index's `schema` defines a
    /// custom analyzer under a name reserved for a built-in analyzer
    /// (nothing is written then). A failure while building the engine
    /// itself -- e.g. resolving an analyzer against a malformed regex, or
    /// constructing an embedder -- likewise leaves nothing behind: any
    /// `schema.toml`/`store/` this call created are removed before the
    /// error is thrown (Issue #1308), so a retry isn't blocked by a failed
    /// attempt's leftovers. Also throws, without waiting, if another call
    /// (in this process or another) is creating or opening an index at
    /// `path` at the same moment (Issue #1665).
    #[napi(factory)]
    pub async fn create(
        path: Option<String>,
        schema: Option<&JsSchema>,
        wal_sync_policy: Option<&JsWalSyncPolicy>,
        commit_policy: Option<&JsCommitPolicy>,
        query_cache_limits: Option<&JsQueryCacheLimits>,
    ) -> Result<Self> {
        let schema = schema.map(|s| s.inner.clone());
        // A file-backed index's claim is held until the engine is built
        // (Issue #1665).
        let (schema, storage, claim) = resolve_storage_and_schema(path.as_deref(), schema)?;

        let mut builder = Engine::builder(storage, schema);
        if let Some(policy) = wal_sync_policy {
            builder = builder.wal_sync_policy(policy.inner);
        }
        if let Some(policy) = commit_policy {
            builder = builder.commit_policy(policy.inner);
        }
        if let Some(limits) = query_cache_limits {
            builder = builder.query_cache_limits(limits.inner);
        }
        match builder.build().await {
            Ok(engine) => {
                drop(claim);
                Ok(Self {
                    engine: Some(Arc::new(engine)),
                })
            }
            Err(err) => {
                if let Some(claim) = claim {
                    claim.rollback();
                }
                Err(laurus_err(err))
            }
        }
    }

    /// Release this index's handle on the underlying engine, deterministically
    /// dropping its storage lock (Issue #1086/#1097) instead of waiting on the
    /// JS garbage collector's non-deterministic timing.
    ///
    /// Idempotent: calling `close()` more than once is a no-op. Every other
    /// method throws after `close()` has been called.
    #[napi]
    pub fn close(&mut self) {
        self.engine = None;
    }

    // ── Document CRUD ─────────────────────────────────────────────────────

    /// Index a document, replacing any existing document with the same id.
    ///
    /// Call `commit()` to make the change visible to searches.
    ///
    /// # Arguments
    ///
    /// * `id` - External document identifier (string).
    /// * `doc` - An object mapping field names to values. Only its own
    ///   enumerable keys are read, at every depth, as `JSON.stringify`
    ///   writes them: a key it only inherits is not a field (Issue #2014).
    ///
    /// # Errors
    ///
    /// Rejects with `InvalidArg` if `doc` is not an object or one of its
    /// values cannot be converted (Issue #1630; it was `GenericFailure`).
    #[napi]
    pub async fn put_document(
        &self,
        id: String,
        #[napi(ts_arg_type = "any")] doc: Json,
    ) -> Result<()> {
        let document = json_to_document(&doc.into_inner())?;
        self.engine()?
            .put_document(&id, document)
            .await
            .map_err(laurus_err)
    }

    /// Append a document version without removing existing versions.
    ///
    /// Laurus supports multiple versions of the same id (chunk-per-document
    /// RAG pattern). Use `putDocument` to replace.
    ///
    /// # Arguments
    ///
    /// * `id` - External document identifier.
    /// * `doc` - An object mapping field names to values, read as for
    ///   `putDocument`.
    ///
    /// # Errors
    ///
    /// Rejects with `InvalidArg` as `putDocument` does (Issue #1630).
    #[napi]
    pub async fn add_document(
        &self,
        id: String,
        #[napi(ts_arg_type = "any")] doc: Json,
    ) -> Result<()> {
        let document = json_to_document(&doc.into_inner())?;
        self.engine()?
            .add_document(&id, document)
            .await
            .map_err(laurus_err)
    }

    /// Index many documents in one call, replacing existing documents by id.
    ///
    /// Batched form of `putDocument`: the `[id, doc]` pairs are applied
    /// sequentially, in order, with one WAL fsync for the whole batch.
    /// Duplicate ids within one batch deduplicate exactly like the same puts
    /// issued one by one (the last occurrence wins). Fails fast at the first
    /// document that cannot be indexed, with the error code `putDocument`
    /// gives that document (`InvalidArg` for a caller's mistake, Issue
    /// #1627) and a message naming the failing position and id; documents
    /// applied before the failure are **not** rolled back (retrying the
    /// batch is idempotent).
    ///
    /// Every pair is converted before any is applied: an element that is
    /// not an `[id, doc]` pair of a string and an object, or a document
    /// that cannot be converted, rejects with `InvalidArg` and a message
    /// starting with `documents[i]: ` (Issue #1630).
    ///
    /// # Arguments
    ///
    /// * `docs` - An array of `[id, doc]` pairs, each `doc` read as for
    ///   `putDocument`.
    #[napi]
    pub async fn put_documents(
        &self,
        #[napi(ts_arg_type = "Array<[string, any]>")] docs: Vec<Json>,
    ) -> Result<()> {
        let batch = pairs_to_documents(docs)?;
        if batch.is_empty() {
            return Ok(());
        }
        self.engine()?
            .put_documents(batch)
            .await
            .map_err(laurus_err)
    }

    /// Append many document versions in one call, without removing existing
    /// versions.
    ///
    /// Batched form of `addDocument`. Ordering, single-fsync durability, and
    /// fail-fast error semantics match `putDocuments`, conversion errors
    /// included, but repeated ids accumulate as separate versions instead of
    /// deduplicating.
    ///
    /// # Arguments
    ///
    /// * `docs` - An array of `[id, doc]` pairs, each `doc` read as for
    ///   `putDocument`.
    #[napi]
    pub async fn add_documents(
        &self,
        #[napi(ts_arg_type = "Array<[string, any]>")] docs: Vec<Json>,
    ) -> Result<()> {
        let batch = pairs_to_documents(docs)?;
        if batch.is_empty() {
            return Ok(());
        }
        self.engine()?
            .add_documents(batch)
            .await
            .map_err(laurus_err)
    }

    /// Retrieve all document versions stored under `id`.
    ///
    /// # Arguments
    ///
    /// * `id` - External document identifier.
    ///
    /// # Returns
    ///
    /// A list of document objects (one per indexed version).
    #[napi]
    pub async fn get_documents(&self, id: String) -> Result<Vec<Value>> {
        let docs = self
            .engine()?
            .get_documents(&id)
            .await
            .map_err(laurus_err)?;
        Ok(docs
            .iter()
            .map(|doc| {
                let mut map = serde_json::Map::new();
                for (field, value) in &doc.fields {
                    map.insert(field.clone(), data_value_to_json(value));
                }
                Value::Object(map)
            })
            .collect())
    }

    /// Delete all document versions stored under `id`.
    ///
    /// Call `commit()` to make the deletion visible to searches.
    ///
    /// # Arguments
    ///
    /// * `id` - External document identifier.
    #[napi]
    pub async fn delete_documents(&self, id: String) -> Result<()> {
        self.engine()?
            .delete_documents(&id)
            .await
            .map_err(laurus_err)
    }

    /// Flush buffered writes and make all pending changes searchable.
    #[napi]
    pub async fn commit(&self) -> Result<()> {
        self.engine()?.commit().await.map_err(laurus_err)
    }

    /// Force the write-ahead log durable on demand.
    ///
    /// Under the default `WalSyncPolicy.perRecord()` policy every append is
    /// already fsync'd, so this is a no-op fast path. Under
    /// `WalSyncPolicy.group(...)` the fsync of each append is deferred and
    /// batched for throughput, which means a crash can lose the last unsynced
    /// batch; calling `flushWal()` forces the current batch durable without the
    /// heavier work of a full `commit()` (which also materializes the index).
    /// Use it to bound the durability window of a group-commit index — for
    /// example after a logical unit of ingest — when you do not yet want the
    /// changes to become searchable.
    ///
    /// # Returns
    ///
    /// Resolves once the WAL has been fsync'd, or rejects if the flush fails.
    #[napi]
    pub async fn flush_wal(&self) -> Result<()> {
        self.engine()?.flush_wal().map_err(laurus_err)
    }

    // ── Search ────────────────────────────────────────────────────────────

    /// Search using a DSL string query.
    ///
    /// # Arguments
    ///
    /// * `query` - The query DSL string (e.g. `"title:hello"`, `"text_vec:\"memory safety\""`).
    /// * `limit` - Maximum number of results (default 10).
    /// * `offset` - Pagination offset (default 0).
    /// * `highlight` - Request highlighted fragments per field (Issue
    ///   #1134). Highlighting follows this query, and only `stored: true`
    ///   text fields can be highlighted.
    /// * `rescore` - Reorder the top results by MaxSim against a
    ///   multi-vector field (Issue #1351).
    /// * `group_by` - Group the results by a field's value, e.g.
    ///   `{ field: "_id", groupSize: 3 }` (Issue #1297); `limit` and
    ///   `offset` then count groups.
    /// * `track_total_hits` - How many matches to count for the response's
    ///   `totalHits` (Issue #1472): an integer from 0 to 4294967295 counts
    ///   exactly up to it, `true` counts every match, and `false`, `null` or
    ///   `undefined` (the default) counts nothing. Counting has a cost, and
    ///   what a total means for vector, hybrid and grouped searches is the
    ///   engine's (`laurus/engine.md`, "Total hits").
    /// * `spell_correction` - Correct the spelling of the query when the
    ///   search finds few documents (Issue #1960): `SpellCorrectionOptions`,
    ///   such as `{ replaceBelow: 1 }`; `{}` corrects with the defaults
    ///   (`laurus/spelling_correction.md`).
    /// * `sort_by` - Order the results by the value of a field, e.g.
    ///   `{ field: "year", order: "desc" }`, or by the distance of its points
    ///   from a center, e.g.
    ///   `{ field: "location", center: { lat: 35.68, lon: 139.77 } }`,
    ///   instead of by score (Issue #2143). It cannot be combined with a
    ///   vector query.
    /// * `distance` - Return with each result the distance in meters of a
    ///   field's points from a center, whatever the results are ordered by,
    ///   e.g. `{ field: "location", center: { lat: 35.68, lon: 139.77 } }`
    ///   (Issue #2143).
    ///
    /// # Returns
    ///
    /// A `SearchResponse`: `results`, an array of SearchResult objects;
    /// `totalHits`, `{ value, relation }` with `relation` `"eq"` or `"gte"`,
    /// when `trackTotalHits` asked for one; and `spellCorrection`,
    /// `{ suggestions, collation, collationTotalHits, replaced }`, when
    /// `spellCorrection` asked for one.
    ///
    /// # Errors
    ///
    /// Rejects with an `ObjectExpected` error if `highlight`, `rescore`,
    /// `groupBy`, `spellCorrection`, `sortBy`, `distance` or the `center` of
    /// one of those two is not an object (Issue #1971).
    /// Rejects with an `InvalidArg` error if one of them has a key it does
    /// not take (Issue #1969), if `limit`, `offset` or an integer of those
    /// options is not an integer from 0 to 4294967295 (Issue #1612), if
    /// `trackTotalHits` is not `true`, `false`, `null` or such an integer,
    /// or, from the engine, if it is 0 (Issue #1472), and for a value of
    /// `spellCorrection` it cannot read or the engine refuses (Issue
    /// #1960). Likewise for a `sortBy` or a `distance` with an `order` or a
    /// `center` it cannot read, or that the engine cannot use: a `sortBy`
    /// beside a vector query, or a field that is unknown, not stored or of
    /// another kind (Issue #2143). A key of those options set to `null` is
    /// the same as one left out.
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub async fn search(
        &self,
        query: String,
        limit: Option<f64>,
        offset: Option<f64>,
        #[napi(ts_arg_type = "JsHighlightOptions | undefined | null")] highlight: Option<
            Checked<JsHighlightOptions>,
        >,
        #[napi(ts_arg_type = "JsRescoreOptions | undefined | null")] rescore: Option<
            Checked<JsRescoreOptions>,
        >,
        #[napi(ts_arg_type = "JsGroupByOptions | undefined | null")] group_by: Option<
            Checked<JsGroupByOptions>,
        >,
        #[napi(ts_arg_type = "number | boolean | null")] track_total_hits: Option<Json>,
        #[napi(ts_arg_type = "SpellCorrectionOptions | undefined | null")] spell_correction: Option<
            Json,
        >,
        #[napi(ts_arg_type = "JsSortByOptions | undefined | null")] sort_by: Option<
            Checked<JsSortByOptions>,
        >,
        #[napi(ts_arg_type = "JsDistanceFromOptions | undefined | null")] distance: Option<
            Checked<JsDistanceFromOptions>,
        >,
    ) -> Result<JsSearchResponse> {
        const CONTEXT: &str = "Index.search";
        let (limit, offset) = limit_and_offset(CONTEXT, limit, offset)?;
        let track_total_hits =
            track_total_hits_param(CONTEXT, track_total_hits.map(Json::into_inner).as_ref())?;
        let spell_correction =
            spell_correction_from_js(CONTEXT, spell_correction.map(Json::into_inner))?;
        let mut request = build_dsl_request(query, limit, offset);
        request.track_total_hits = track_total_hits;
        request.spell_correction = spell_correction;
        request.lexical_options.highlight = highlight
            .as_ref()
            .map(|h| js_highlight_options_to_core(h.get(CONTEXT)?, CONTEXT))
            .transpose()?;
        request.rescore = rescore
            .as_ref()
            .map(|r| js_rescore_options_to_core(r.get(CONTEXT)?, CONTEXT))
            .transpose()?;
        request.group_by = group_by
            .as_ref()
            .map(|g| js_group_by_options_to_core(g.get(CONTEXT)?, CONTEXT))
            .transpose()?;
        if let Some(sort_by) = sort_by {
            request.lexical_options.sort_by =
                js_sort_by_options_to_core(sort_by.get(CONTEXT)?, CONTEXT)?;
        }
        request.distance = distance
            .as_ref()
            .map(|d| js_distance_from_options_to_core(d.get(CONTEXT)?, CONTEXT))
            .transpose()?;
        let response = self.engine()?.search(request).await.map_err(laurus_err)?;
        Ok(to_js_search_response(response))
    }

    /// Search using a term query.
    ///
    /// # Arguments
    ///
    /// * `field` - The field to search in.
    /// * `term` - The exact term to match.
    /// * `limit` - Maximum number of results (default 10).
    /// * `offset` - Pagination offset (default 0).
    /// * `highlight` - Same as `search`'s `highlight` parameter (Issue #1134).
    ///
    /// # Returns
    ///
    /// A `SearchResponse`: `results`, an array of SearchResult objects, and
    /// no `totalHits` (Issue #1472); `search` and `searchWithRequest` can
    /// ask for one.
    ///
    /// # Errors
    ///
    /// Rejects with an `ObjectExpected` error if `highlight` is not an
    /// object (Issue #1971), and with an `InvalidArg` error if it has a key
    /// it does not take (Issue #1969), or if `limit`, `offset` or an integer
    /// of `highlight` is not an integer from 0 to 4294967295 (Issue #1612).
    #[napi]
    pub async fn search_term(
        &self,
        field: String,
        term: String,
        limit: Option<f64>,
        offset: Option<f64>,
        #[napi(ts_arg_type = "JsHighlightOptions | undefined | null")] highlight: Option<
            Checked<JsHighlightOptions>,
        >,
    ) -> Result<JsSearchResponse> {
        const CONTEXT: &str = "Index.searchTerm";
        let (limit, offset) = limit_and_offset(CONTEXT, limit, offset)?;
        let highlight = highlight
            .as_ref()
            .map(|h| js_highlight_options_to_core(h.get(CONTEXT)?, CONTEXT))
            .transpose()?;
        let query = JsQuery::TermQuery(JsTermQuery { field, term });
        let mut request = build_lexical_request(&query, limit, offset)?;
        request.lexical_options.highlight = highlight;
        let response = self.engine()?.search(request).await.map_err(laurus_err)?;
        Ok(to_js_search_response(response))
    }

    /// Search using a pre-computed embedding vector.
    ///
    /// # Arguments
    ///
    /// * `field` - The vector field name.
    /// * `vector` - The embedding vector as an array of numbers.
    /// * `limit` - Maximum number of results (default 10).
    /// * `offset` - Pagination offset (default 0).
    ///
    /// # Returns
    ///
    /// A `SearchResponse`: `results`, an array of SearchResult objects, and
    /// no `totalHits` (Issue #1472); `search` and `searchWithRequest` can
    /// ask for one.
    ///
    /// # Errors
    ///
    /// Rejects with an `InvalidArg` error if `limit` or `offset` is not an
    /// integer from 0 to 4294967295 (Issue #1612).
    #[napi]
    pub async fn search_vector(
        &self,
        field: String,
        vector: Vec<f64>,
        limit: Option<f64>,
        offset: Option<f64>,
    ) -> Result<JsSearchResponse> {
        let (limit, offset) = limit_and_offset("Index.searchVector", limit, offset)?;
        let query = JsVectorQuery::VectorQuery(JsVectorQueryInner {
            field,
            vector: vector.into_iter().map(|v| v as f32).collect(),
        });
        let request = build_vector_request(&query, limit, offset);
        let response = self.engine()?.search(request).await.map_err(laurus_err)?;
        Ok(to_js_search_response(response))
    }

    /// Search using a text-based vector query (embedded by the registered embedder).
    ///
    /// # Arguments
    ///
    /// * `field` - The vector field name.
    /// * `text` - The text to embed and search with.
    /// * `limit` - Maximum number of results (default 10).
    /// * `offset` - Pagination offset (default 0).
    ///
    /// # Returns
    ///
    /// A `SearchResponse`: `results`, an array of SearchResult objects, and
    /// no `totalHits` (Issue #1472); `search` and `searchWithRequest` can
    /// ask for one.
    ///
    /// # Errors
    ///
    /// Rejects with an `InvalidArg` error if `limit` or `offset` is not an
    /// integer from 0 to 4294967295 (Issue #1612).
    #[napi]
    pub async fn search_vector_text(
        &self,
        field: String,
        text: String,
        limit: Option<f64>,
        offset: Option<f64>,
    ) -> Result<JsSearchResponse> {
        let (limit, offset) = limit_and_offset("Index.searchVectorText", limit, offset)?;
        let query = JsVectorQuery::VectorTextQuery(JsVectorTextQuery { field, text });
        let request = build_vector_request(&query, limit, offset);
        let response = self.engine()?.search(request).await.map_err(laurus_err)?;
        Ok(to_js_search_response(response))
    }

    /// Search using a full SearchRequest for advanced control.
    ///
    /// # Arguments
    ///
    /// * `request` - A `SearchRequest` object.
    ///
    /// # Returns
    ///
    /// A `SearchResponse`: `results`, an array of SearchResult objects, and
    /// `totalHits` when the request's `trackTotalHits` asked for one (Issue
    /// #1472).
    #[napi]
    pub async fn search_with_request(&self, request: &JsSearchRequest) -> Result<JsSearchResponse> {
        let req = request.build()?;
        let response = self.engine()?.search(req).await.map_err(laurus_err)?;
        Ok(to_js_search_response(response))
    }

    /// Execute multiple independent searches in one call.
    ///
    /// Each query is dispatched in parallel on the underlying tokio
    /// runtime via `laurus::Engine::search_batch`. The same `limit`
    /// and `offset` are applied to every query in the batch.
    ///
    /// # Arguments
    ///
    /// * `queries` - An array of query DSL strings.
    /// * `limit` - Maximum number of results per query (default 10).
    /// * `offset` - Pagination offset applied to each query (default 0).
    /// * `highlight` - Request highlighted fragments per field, applied
    ///   identically to every query in the batch (Issue #1134).
    /// * `group_by` - Group each query's results by a field's value,
    ///   applied identically to every query in the batch (Issue #1297).
    /// * `track_total_hits` - How many matches to count for each query's
    ///   `totalHits`, applied identically to every query in the batch and
    ///   read as `search`'s (Issue #1472).
    /// * `spell_correction` - Correct the spelling of each query, read as
    ///   `search`'s (Issue #1960).
    /// * `sort_by` - Order each query's results, read as `search`'s and
    ///   applied identically to every query in the batch (Issue #2143).
    /// * `distance` - Return a distance with each result, read as `search`'s
    ///   and applied identically to every query in the batch (Issue #2143).
    ///
    /// # Returns
    ///
    /// An array of `SearchResponse` objects: `responses[i]` is the response
    /// for `queries[i]`, with its own `totalHits` and `spellCorrection`.
    /// Empty input returns `[]` without invoking the engine.
    ///
    /// Issue [#718](https://github.com/mosuka/laurus/issues/718)
    /// Phase 3c of [#648](https://github.com/mosuka/laurus/issues/648).
    ///
    /// # Errors
    ///
    /// Rejects with an `ObjectExpected` error if `highlight`, `groupBy`,
    /// `sortBy` or `distance` is not an object (Issue #1971), and with an
    /// `InvalidArg` error if one of them has a key it does not take (Issue
    /// #1969), if `limit`, `offset` or an integer of those options is not an
    /// integer from 0 to 4294967295 (Issue #1612), or if `trackTotalHits`,
    /// `spellCorrection`, `sortBy` or `distance` is not one of the values
    /// `search` takes (Issues #1472, #1960, #2143), even for an empty
    /// `queries`.
    ///
    /// Rejects with a `StringExpected` error whose message starts with
    /// `queries[i]:` if an element is not a string, and with the error
    /// `search` gives for a query, its message starting with `queries[i]:`,
    /// if the engine rejects one (Issue #1627).
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub async fn search_batch(
        &self,
        // Each element is checked in `dsl_queries`, which names the one
        // that is not a string; the TypeScript type stays `string[]`.
        #[napi(ts_arg_type = "Array<string>")] queries: Vec<Json>,
        limit: Option<f64>,
        offset: Option<f64>,
        #[napi(ts_arg_type = "JsHighlightOptions | undefined | null")] highlight: Option<
            Checked<JsHighlightOptions>,
        >,
        #[napi(ts_arg_type = "JsGroupByOptions | undefined | null")] group_by: Option<
            Checked<JsGroupByOptions>,
        >,
        #[napi(ts_arg_type = "number | boolean | null")] track_total_hits: Option<Json>,
        #[napi(ts_arg_type = "SpellCorrectionOptions | undefined | null")] spell_correction: Option<
            Json,
        >,
        #[napi(ts_arg_type = "JsSortByOptions | undefined | null")] sort_by: Option<
            Checked<JsSortByOptions>,
        >,
        #[napi(ts_arg_type = "JsDistanceFromOptions | undefined | null")] distance: Option<
            Checked<JsDistanceFromOptions>,
        >,
    ) -> Result<Vec<JsSearchResponse>> {
        const CONTEXT: &str = "Index.searchBatch";
        let (limit, offset) = limit_and_offset(CONTEXT, limit, offset)?;
        let track_total_hits =
            track_total_hits_param(CONTEXT, track_total_hits.map(Json::into_inner).as_ref())?;
        let spell_correction =
            spell_correction_from_js(CONTEXT, spell_correction.map(Json::into_inner))?;
        let highlight = highlight
            .as_ref()
            .map(|h| js_highlight_options_to_core(h.get(CONTEXT)?, CONTEXT))
            .transpose()?;
        let group_by = group_by
            .as_ref()
            .map(|g| js_group_by_options_to_core(g.get(CONTEXT)?, CONTEXT))
            .transpose()?;
        let sort_by = sort_by
            .as_ref()
            .map(|s| js_sort_by_options_to_core(s.get(CONTEXT)?, CONTEXT))
            .transpose()?
            .unwrap_or_default();
        let distance = distance
            .as_ref()
            .map(|d| js_distance_from_options_to_core(d.get(CONTEXT)?, CONTEXT))
            .transpose()?;
        let queries = dsl_queries(queries)?;
        if queries.is_empty() {
            return Ok(Vec::new());
        }

        let requests: Vec<_> = queries
            .into_iter()
            .map(|q| {
                let mut request = build_dsl_request(q, limit, offset);
                request.lexical_options.highlight = highlight.clone();
                request.group_by = group_by.clone();
                request.track_total_hits = track_total_hits;
                request.spell_correction = spell_correction.clone();
                request.lexical_options.sort_by = sort_by.clone();
                request.distance = distance.clone();
                request
            })
            .collect();

        let batch_results = self
            .engine()?
            .search_batch(requests)
            .await
            .map_err(laurus_err)?;

        Ok(batch_results
            .into_iter()
            .map(to_js_search_response)
            .collect())
    }

    // ── Stats ─────────────────────────────────────────────────────────────

    /// Return index statistics.
    ///
    /// # Returns
    ///
    /// An object with:
    ///   - `documentCount` (number): total indexed documents.
    ///   - `vectorFields` (object): per-field vector statistics with `count` and `dimension`.
    #[napi]
    pub fn stats(&self) -> Result<Value> {
        let stats = self.engine()?.stats().map_err(laurus_err)?;
        let mut vector_fields = serde_json::Map::new();
        for (field, field_stats) in &stats.vector_fields {
            vector_fields.insert(
                field.clone(),
                serde_json::json!({
                    "count": field_stats.vector_count,
                    "dimension": field_stats.dimension,
                }),
            );
        }
        Ok(serde_json::json!({
            "documentCount": stats.document_count,
            "vectorFields": vector_fields,
        }))
    }

    /// Suggest spelling corrections for each word of a text from the terms
    /// of an indexed Text field, as Elasticsearch's term suggester does
    /// (Issue #1945).
    ///
    /// ```javascript
    /// await index.suggest("body", "serch engne", { numSug: 3, suggestMode: "more_popular" });
    /// ```
    ///
    /// The text is analyzed with the field's analyzer, and each token is
    /// checked against the field's committed terms, all on one snapshot of
    /// the index.
    ///
    /// # Parameters
    ///
    /// - `field` - The indexed Text field whose analyzer analyzes `text`
    ///   and whose terms are suggested. Not `_id`.
    /// - `text` - The text to correct.
    /// - `options` - The settings (`SuggestOptions`); one left out keeps
    ///   its default.
    ///
    /// # Returns
    ///
    /// `{tokens}`: one entry per token, in the order the analyzer gives
    /// them, with `field` (Issue #1960), `token`, its byte offsets in the
    /// text (`startOffset`,
    /// `endOffset`, in UTF-8) and its `suggestions`, best first, each with
    /// `word`, `score` and `freq`. A token without suggestions has an
    /// empty list.
    ///
    /// # Errors
    ///
    /// Rejects with an `InvalidArg` error for an option the method does not
    /// take, a value of the wrong type, a count that is not an integer from
    /// 0 to 4294967295, a mode, comparator or string distance name laurus
    /// does not read, a field that is not an indexed Text field, or a
    /// setting out of range.
    #[napi]
    pub async fn suggest(
        &self,
        field: String,
        text: String,
        #[napi(ts_arg_type = "SuggestOptions | null")] options: Option<Json>,
    ) -> Result<JsSuggestResponse> {
        let request = suggest_request(field, text, options.map(Json::into_inner))?;
        let response = self.engine()?.suggest(request).map_err(laurus_err)?;
        Ok(to_js_suggest_response(response))
    }

    /// Suggest corrections of a whole text, as Elasticsearch's phrase
    /// suggester does (Issue #2004).
    ///
    /// ```javascript
    /// await index.suggestPhrase("title_shingles", "noble prize", {
    ///   suggestMode: "always",
    ///   preTag: "<em>",
    ///   postTag: "</em>",
    /// });
    /// ```
    ///
    /// Each word's candidates come from the terms of an indexed Text field,
    /// and each combination of them is scored by how likely each word was
    /// written for its candidate and how likely the candidates follow each
    /// other in the field. The field must be analyzed with a `shingle`
    /// filter that emits unigrams, so that its terms hold the words and
    /// their runs of words with their frequencies.
    ///
    /// # Parameters
    ///
    /// - `field` - The indexed Text field whose terms give the candidates
    ///   and the n-gram frequencies; `text` is analyzed with its analyzer.
    ///   Not `_id`.
    /// - `text` - The text to correct.
    /// - `options` - The settings (`PhraseSuggestOptions`); one left out
    ///   keeps its default.
    ///
    /// # Returns
    ///
    /// `{suggestions}`, best first, each with `text` (the analyzed words,
    /// joined by spaces), `score` and, when `preTag` and `postTag` ask for
    /// it, `highlighted`. Only those that score above the text as written
    /// times `confidence` are returned.
    ///
    /// # Errors
    ///
    /// Rejects with an `InvalidArg` error for an option the method does not
    /// take, a value of the wrong type, a count that is not an integer from
    /// 0 to 4294967295, a mode, comparator or string distance name laurus
    /// does not read, a `preTag` without a `postTag` or the reverse, a
    /// malformed `smoothing` (naming the key), a field that is not an
    /// indexed Text field, or a setting out of range.
    #[napi]
    pub async fn suggest_phrase(
        &self,
        field: String,
        text: String,
        #[napi(ts_arg_type = "PhraseSuggestOptions | null")] options: Option<Json>,
    ) -> Result<JsPhraseSuggestResponse> {
        let request = phrase_suggest_request(field, text, options.map(Json::into_inner))?;
        let response = self.engine()?.suggest_phrase(request).map_err(laurus_err)?;
        Ok(to_js_phrase_suggest_response(response))
    }
}

// ---------------------------------------------------------------------------
// Batch helpers
// ---------------------------------------------------------------------------

/// Take the DSL strings of `searchBatch`'s `queries`, naming the position of
/// an element that is not a string (Issue #1627).
///
/// The error's code is `StringExpected`, the code napi gives a value that is
/// not a string where one is expected (and `search` gives for one).
fn dsl_queries(queries: Vec<Json>) -> Result<Vec<String>> {
    queries
        .into_iter()
        .enumerate()
        .map(|(index, query)| {
            let kind = match query.into_inner() {
                Value::String(dsl) => return Ok(dsl),
                Value::Null => "null",
                Value::Bool(_) => "a boolean",
                Value::Number(_) => "a number",
                Value::Array(_) => "an array",
                Value::Object(_) => "an object",
            };
            Err(napi::Error::new(
                Status::StringExpected,
                format!("queries[{index}]: expected a DSL string, got {kind}"),
            ))
        })
        .collect()
}

/// Convert `putDocuments`' and `addDocuments`' `docs` into the engine's
/// `(String, Document)` batch, naming the position of the pair that fails
/// as `documents[i]` (Issue #1630).
///
/// An element that is not an array of two, or whose id is not a string,
/// fails with `InvalidArg`, the code napi gave a malformed pair when it
/// converted them (napi named no position and took an array of three or
/// more). A document that cannot be converted keeps the code `putDocument`
/// gives it (`InvalidArg` for a caller's mistake).
fn pairs_to_documents(docs: Vec<Json>) -> Result<Vec<(String, laurus::Document)>> {
    docs.into_iter()
        .enumerate()
        .map(|(index, pair)| {
            let invalid = |what: &str| {
                napi::Error::new(Status::InvalidArg, format!("documents[{index}]: {what}"))
            };
            let Value::Array(pair) = pair.into_inner() else {
                return Err(invalid("expected an [id, doc] pair"));
            };
            let [id, doc]: [Value; 2] = pair.try_into().map_err(|pair: Vec<Value>| {
                invalid(&format!(
                    "expected a 2-element [id, doc] pair, got {} elements",
                    pair.len()
                ))
            })?;
            let Value::String(id) = id else {
                return Err(invalid("id must be a string"));
            };
            let document = json_to_document(&doc).map_err(|e| {
                napi::Error::new(e.status, format!("documents[{index}]: {}", e.reason))
            })?;
            Ok((id, document))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Module-level functions
// ---------------------------------------------------------------------------

/// Read the persisted commit generation for `path` directly from disk,
/// without building an `Engine` -- no storage lock, no WAL recovery, no
/// embedder loading (Issue #1101).
///
/// Unlike `Index.stats()`, this is not tied to any `Index` instance: it
/// works even when no `Index` for `path` has ever been constructed in this
/// process, which is the point -- it lets a caller cheaply decide whether
/// opening the index is worth doing at all.
///
/// Returned as `number` (not `bigint`), matching every other numeric value
/// this binding exposes (e.g. `stats()`'s `documentCount`); a commit
/// generation will never realistically approach 2^53.
///
/// # Arguments
///
/// * `path` - Directory path of a file-backed index (the same value passed
///   to `Index.create(path, ...)`).
///
/// # Returns
///
/// `0` if the index exists but nothing has been committed yet.
///
/// # Errors
///
/// Throws if `path` has no persisted schema at all (not a laurus index
/// directory).
#[napi]
pub fn peek_commit_generation(path: String) -> Result<f64> {
    laurus::index_dir::peek_commit_generation(Path::new(&path))
        .map(|generation| generation as f64)
        .map_err(index_dir_err)
}

// ---------------------------------------------------------------------------
// Storage factory helper
// ---------------------------------------------------------------------------

/// Resolve the `(Schema, Storage)` pair for [`JsIndex::create`], plus the
/// directory's [`IndexDirClaim`] for a file-backed index, which the caller
/// holds until the engine is built and uses to undo a failed build (Issue
/// #1308, #1665).
///
/// `path=None` keeps the pre-existing in-memory behavior (schema defaults
/// to empty, no persistence, no conflict checking) -- nothing is ever
/// written to disk, so there's nothing to claim or roll back, hence `None`.
/// `path=Some(p)` defers to [`laurus::index_dir::open_or_create`], which
/// applies the `<p>/schema.toml` + `<p>/store/` convention shared with
/// `laurus-cli`.
fn resolve_storage_and_schema(
    path: Option<&str>,
    schema: Option<Schema>,
) -> Result<(Schema, Arc<dyn Storage>, Option<IndexDirClaim>)> {
    match path {
        None => {
            let schema = schema.unwrap_or_default();
            schema.validate_for_create().map_err(laurus_err)?;
            let storage = StorageFactory::create(StorageConfig::Memory(Default::default()))
                .map_err(laurus_err)?;
            Ok((schema, storage, None))
        }
        Some(p) => {
            let (schema, storage, claim) =
                laurus::index_dir::open_or_create(Path::new(p), schema).map_err(index_dir_err)?;
            Ok((schema, storage, Some(claim)))
        }
    }
}
