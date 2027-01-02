//! WASM-facing [`Index`] class — the primary entry point for the laurus-wasm binding.

use std::sync::Arc;

use crate::arguments::{
    CommitPolicyArgument, QueryCacheLimitsArgument, SchemaArgument, WalSyncPolicyArgument,
    copy_argument,
};
use crate::cache_limits::WasmQueryCacheLimits;
use crate::commit::WasmCommitPolicy;
use crate::convert::unsigned_param;
use crate::convert::{data_value_to_json, json_to_document, track_total_hits_param};
use crate::errors::laurus_err;
use crate::phrase_suggest::{phrase_suggest_request, phrase_suggest_response_to_js};
use crate::query::{
    JsDateTimeRangeQuery, JsGeo3dBoundingBoxQuery, JsGeo3dDistanceQuery, JsGeo3dNearestQuery,
    JsQuery, JsTermQuery, JsVectorQuery, JsVectorQueryInner, JsVectorTextQuery, geo_polygon_query,
    geo_polyline_query, geo3d_polygon_query, geo3d_polyline_query,
};
use crate::schema::WasmSchema;
use crate::search::{
    build_dsl_request, build_lexical_request, build_vector_request, limit_and_offset,
    parse_fusion_options, parse_group_by_options, parse_highlight_options, parse_rescore_options,
};
use crate::sort::{parse_distance_options, parse_sort_by_options};
use crate::spell_correction::{
    parse_spell_correction, spell_correction_result_to_json, total_hits_to_json,
};
use crate::storage::OpfsPersistence;
use crate::suggest::{suggest_request, suggest_response_to_js};
use crate::wal::WasmWalSyncPolicy;
use laurus::embedding::embedder::Embedder;
use laurus::embedding::per_field::PerFieldEmbedder;
use laurus::embedding::precomputed::PrecomputedEmbedder;
use laurus::lexical::{GeoNearestQuery, GeoPoint};
use laurus::storage::Storage;
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use laurus::{Engine, EngineBuilder};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Convert one search result, and its group's inner hits (Issue #1297),
/// into the JSON shape of a result in `search_response_to_js`.
fn search_result_to_json(r: laurus::SearchResult) -> serde_json::Value {
    let document = r.document.map(|doc| {
        let mut map = serde_json::Map::new();
        for (field, value) in doc.fields {
            map.insert(field, data_value_to_json(&value));
        }
        serde_json::Value::Object(map)
    });
    let inner_hits: Vec<serde_json::Value> = r
        .inner_hits
        .into_iter()
        .map(search_result_to_json)
        .collect();
    serde_json::json!({
        "id": r.id,
        "score": r.score,
        "document": document,
        "highlights": r.highlights,
        "groupKey": r.group_key.as_ref().map(data_value_to_json),
        "innerHits": inner_hits,
        "distance": r.distance,
    })
}

/// Serialize a search response to JS via JSON.parse(JSON string): an
/// object `{ results, totalHits, spellCorrection }` (Issues #1472, #1960),
/// where `totalHits` is `{ value, relation }` and is left out unless the
/// request asked for a total, as the HTTP gateway leaves out
/// `"total_hits"`, and `spellCorrection` likewise unless it asked for a
/// correction. The relation is written as the HTTP gateway, MCP and the
/// CLI write it: `"eq"` for an exact total, `"gte"` for a lower bound.
///
/// This avoids issues with `serde_wasm_bindgen` not correctly handling
/// nested `serde_json::Value` types. Instead, we serialize the entire
/// response to a JSON string and then parse it in JS.
fn search_response_to_js(response: laurus::SearchResponse) -> Result<JsValue, JsValue> {
    let results: Vec<serde_json::Value> = response
        .results
        .into_iter()
        .map(search_result_to_json)
        .collect();
    let mut json = serde_json::json!({ "results": results });
    if let Some(total) = response.total_hits {
        json["totalHits"] = total_hits_to_json(total);
    }
    if let Some(correction) = response.spell_correction {
        json["spellCorrection"] = spell_correction_result_to_json(correction);
    }

    let json_str = serde_json::to_string(&json)
        .map_err(|e| JsValue::from_str(&format!("Serialization error: {e}")))?;
    js_sys::JSON::parse(&json_str)
}

/// Serialize documents to JS via JSON.parse(JSON string).
fn documents_to_js(docs: Vec<laurus::Document>) -> Result<JsValue, JsValue> {
    let json_docs: Vec<serde_json::Value> = docs
        .iter()
        .map(|doc| {
            let mut map = serde_json::Map::new();
            for (field, value) in &doc.fields {
                map.insert(field.clone(), data_value_to_json(value));
            }
            serde_json::Value::Object(map)
        })
        .collect();

    let json_str = serde_json::to_string(&json_docs)
        .map_err(|e| JsValue::from_str(&format!("Serialization error: {e}")))?;
    js_sys::JSON::parse(&json_str)
}

/// Convert a JS array of `[id, doc]` pairs into the engine's
/// `(String, Document)` batch, naming the offending position on any entry
/// that is not a `[string, object]` pair.
fn pairs_to_documents(docs: JsValue) -> Result<Vec<(String, laurus::Document)>, JsValue> {
    let pairs: Vec<(String, serde_json::Value)> =
        serde_wasm_bindgen::from_value(docs).map_err(|e| {
            JsValue::from_str(&format!(
                "Invalid documents: expected an array of [id, doc] pairs: {e}"
            ))
        })?;
    pairs
        .into_iter()
        .enumerate()
        .map(|(index, (id, doc))| {
            let document = json_to_document(&doc).map_err(|e| {
                JsValue::from_str(&format!("documents[{index}]: {}", js_error_string(&e)))
            })?;
            Ok((id, document))
        })
        .collect()
}

/// Best-effort string form of a `JsValue` error for message composition.
fn js_error_string(e: &JsValue) -> String {
    e.as_string().unwrap_or_else(|| format!("{e:?}"))
}

/// Return the registered embedder names that no schema field references,
/// sorted for deterministic output.
///
/// A registered-but-unreferenced embedder is almost always a call-site
/// mistake — most notoriously the embedder name passed at a stale
/// positional slot of `addHnswField` (GitHub issue #978), which JS
/// silently coerces into the wrong parameter. Registering an embedder
/// ahead of a later dynamic field addition is legitimate, so callers
/// should warn, not fail.
///
/// # Arguments
///
/// * `schema` - The schema whose vector fields reference embedders by name.
/// * `registered` - Names of all registered embedders.
///
/// # Returns
///
/// The subset of `registered` that no field's `embedder_name()` mentions.
fn unused_embedder_names<'a>(
    schema: &laurus::Schema,
    registered: impl Iterator<Item = &'a String>,
) -> Vec<String> {
    let referenced: std::collections::HashSet<&str> = schema
        .fields
        .values()
        .filter_map(|option| option.embedder_name())
        .collect();
    let mut unused: Vec<String> = registered
        .filter(|name| !referenced.contains(name.as_str()))
        .cloned()
        .collect();
    unused.sort();
    unused
}

/// Build a [`PerFieldEmbedder`] from JS callback embedders and the schema.
///
/// Reads the schema to find which vector fields reference which embedder name,
/// then maps field names to the corresponding JS callback embedder. Registered
/// embedders that no field references are reported with a console warning
/// (see [`unused_embedder_names`]).
fn build_per_field_embedder(
    schema: &laurus::Schema,
    embedder_map: std::collections::HashMap<String, Arc<dyn Embedder>>,
) -> Arc<dyn Embedder> {
    let default: Arc<dyn Embedder> = Arc::new(PrecomputedEmbedder::new());
    let per_field = PerFieldEmbedder::new(default);

    for name in unused_embedder_names(schema, embedder_map.keys()) {
        web_sys::console::warn_1(
            &format!(
                "laurus-wasm: embedder '{name}' is registered but no schema field references \
                 it, so it will never run. Check the `embedder` argument position in \
                 addHnswField / addFlatField / addIvfField / addMultiVectorField \
                 (https://github.com/mosuka/laurus/issues/978)."
            )
            .into(),
        );
    }

    // Map field_name -> embedder based on the schema's field → embedder_name mapping
    for (field_name, field_option) in &schema.fields {
        if let Some(embedder_name) = field_option.embedder_name()
            && let Some(emb) = embedder_map.get(embedder_name)
        {
            per_field.add_embedder(field_name, emb.clone());
        }
    }

    Arc::new(per_field)
}

// ---------------------------------------------------------------------------
// Index
// ---------------------------------------------------------------------------

/// Laurus search index — the main entry point for the WASM binding.
///
/// Supports two storage modes:
/// - **In-memory** (`Index.create(schema)`) — ephemeral, data lost on page reload
/// - **OPFS-persistent** (`Index.open(name, schema)`) — data survives page reloads
///
/// ```javascript
/// import { Index, Schema } from "laurus-wasm";
///
/// const schema = new Schema();
/// schema.addTextField("title");
/// schema.addTextField("body");
///
/// // In-memory (ephemeral)
/// const index = await Index.create(schema);
///
/// // OPFS-persistent (survives page reloads)
/// const index = await Index.open("my-index", schema);
///
/// await index.putDocument("doc1", { title: "Hello", body: "World" });
/// await index.commit(); // also persists to OPFS if opened with open()
///
/// const { results } = await index.search("title:hello");
/// ```
#[wasm_bindgen(js_name = "Index")]
pub struct WasmIndex {
    engine: Arc<Engine>,
    storage: Arc<MemoryStorage>,
    opfs: Option<OpfsPersistence>,
}

/// The optional arguments of `Index.create` and `Index.open`.
type IndexArguments = (
    Option<WasmSchema>,
    Option<WasmWalSyncPolicy>,
    Option<WasmCommitPolicy>,
    Option<WasmQueryCacheLimits>,
);

/// Copy the optional arguments of `Index.create` and `Index.open`, so that
/// the caller can pass the same objects again (Issue #2115).
///
/// # Errors
///
/// Those of [`copy_argument`]. `context` is the method.
fn copy_arguments(
    context: &str,
    schema: Option<SchemaArgument>,
    wal_sync_policy: Option<WalSyncPolicyArgument>,
    commit_policy: Option<CommitPolicyArgument>,
    query_cache_limits: Option<QueryCacheLimitsArgument>,
) -> Result<IndexArguments, JsValue> {
    Ok((
        copy_argument(context, "schema", "Schema", schema)?,
        copy_argument(context, "walSyncPolicy", "WalSyncPolicy", wal_sync_policy)?,
        copy_argument(context, "commitPolicy", "CommitPolicy", commit_policy)?,
        copy_argument(
            context,
            "queryCacheLimits",
            "QueryCacheLimits",
            query_cache_limits,
        )?,
    ))
}

impl WasmIndex {
    /// `Index.create`, with the arguments already copied.
    ///
    /// # Errors
    ///
    /// Those of [`Self::create_from_js`], except for wrong arguments.
    pub async fn create(
        schema: Option<WasmSchema>,
        wal_sync_policy: Option<WasmWalSyncPolicy>,
        commit_policy: Option<WasmCommitPolicy>,
        query_cache_limits: Option<WasmQueryCacheLimits>,
    ) -> Result<WasmIndex, JsValue> {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let (js_embedders, runtime_analyzers, schema) = match schema {
            Some(s) => (s.js_embedders, s.runtime_analyzers, s.inner),
            None => (
                Default::default(),
                Default::default(),
                laurus::Schema::default(),
            ),
        };
        schema.validate_for_create().map_err(laurus_err)?;

        // Build embedder BEFORE moving schema into EngineBuilder
        let embedder = if js_embedders.is_empty() {
            None
        } else {
            Some(build_per_field_embedder(&schema, js_embedders))
        };

        let mut builder = EngineBuilder::new(storage.clone() as Arc<dyn Storage>, schema);
        if let Some(emb) = embedder {
            builder = builder.embedder(emb);
        }
        for (name, analyzer) in runtime_analyzers {
            builder = builder.register_runtime_analyzer(name, analyzer);
        }
        if let Some(policy) = wal_sync_policy {
            builder = builder.wal_sync_policy(policy.inner);
        }
        if let Some(policy) = commit_policy {
            builder = builder.commit_policy(policy.inner);
        }
        if let Some(limits) = query_cache_limits {
            builder = builder.query_cache_limits(limits.inner);
        }

        let engine = builder.build().await.map_err(laurus_err)?;

        Ok(Self {
            engine: Arc::new(engine),
            storage,
            opfs: None,
        })
    }

    /// `Index.open`, with the arguments already copied.
    ///
    /// # Errors
    ///
    /// Those of [`Self::open_from_js`], except for wrong arguments.
    pub async fn open(
        name: String,
        schema: Option<WasmSchema>,
        wal_sync_policy: Option<WasmWalSyncPolicy>,
        commit_policy: Option<WasmCommitPolicy>,
        query_cache_limits: Option<WasmQueryCacheLimits>,
    ) -> Result<WasmIndex, JsValue> {
        let opfs = OpfsPersistence::open(&name).await?;
        let (js_embedders, runtime_analyzers, schema_candidate) = match schema {
            Some(s) => (s.js_embedders, s.runtime_analyzers, Some(s.inner)),
            None => (Default::default(), Default::default(), None),
        };
        let schema = opfs.resolve_schema(schema_candidate).await?;
        let storage = opfs.load().await?;

        let embedder = if js_embedders.is_empty() {
            None
        } else {
            Some(build_per_field_embedder(&schema, js_embedders))
        };

        let mut builder = EngineBuilder::new(storage.clone() as Arc<dyn Storage>, schema);
        if let Some(emb) = embedder {
            builder = builder.embedder(emb);
        }
        for (name, analyzer) in runtime_analyzers {
            builder = builder.register_runtime_analyzer(name, analyzer);
        }
        if let Some(policy) = wal_sync_policy {
            builder = builder.wal_sync_policy(policy.inner);
        }
        if let Some(policy) = commit_policy {
            builder = builder.commit_policy(policy.inner);
        }
        if let Some(limits) = query_cache_limits {
            builder = builder.query_cache_limits(limits.inner);
        }

        let engine = builder.build().await.map_err(laurus_err)?;

        Ok(Self {
            engine: Arc::new(engine),
            storage,
            opfs: Some(opfs),
        })
    }
}

#[wasm_bindgen(js_class = "Index")]
impl WasmIndex {
    /// Create a new in-memory index (ephemeral, not persisted).
    ///
    /// The arguments are copied when this is called. The same objects can be
    /// passed again, and changing them later does not change this index.
    ///
    /// # Arguments
    ///
    /// * `schema` - Schema definition. An empty schema is used when omitted.
    /// * `wal_sync_policy` - Optional WAL durability policy. Defaults to
    ///   per-record fsync when omitted. Pass `WalSyncPolicy.group()` to opt into
    ///   group-commit batching.
    /// * `commit_policy` - Optional auto-commit policy. Defaults to manual
    ///   (caller-driven commits) when omitted. Pass `CommitPolicy.everyDocs(n)`
    ///   to auto-commit every `n` documents.
    /// * `query_cache_limits` - Optional limits of the memory the query caches
    ///   take. The defaults apply when omitted.
    ///
    /// # Returns
    ///
    /// A new `Index` instance backed by in-memory storage.
    ///
    /// # Errors
    ///
    /// Rejects if `schema` defines a custom analyzer (via
    /// `addAnalyzerDefinition` or `fromToml`) under a name reserved for a
    /// built-in analyzer, or if an argument is not of its class or has been
    /// freed.
    #[wasm_bindgen(js_name = "create", unchecked_return_type = "Promise<Index>")]
    pub fn create_from_js(
        schema: Option<SchemaArgument>,
        wal_sync_policy: Option<WalSyncPolicyArgument>,
        commit_policy: Option<CommitPolicyArgument>,
        query_cache_limits: Option<QueryCacheLimitsArgument>,
    ) -> js_sys::Promise {
        let arguments = copy_arguments(
            "Index.create",
            schema,
            wal_sync_policy,
            commit_policy,
            query_cache_limits,
        );
        future_to_promise(async move {
            let (schema, wal_sync_policy, commit_policy, query_cache_limits) = arguments?;
            let index = Self::create(schema, wal_sync_policy, commit_policy, query_cache_limits);
            Ok(index.await?.into())
        })
    }

    /// Open or create a persistent index backed by OPFS.
    ///
    /// If an index with the given name already exists in OPFS, its data
    /// (and its persisted schema, if any) is loaded. Otherwise, a new
    /// empty index is created.
    ///
    /// The field-schema part of `schema` is only used when *creating* a
    /// new index (or backfilling one persisted before this method existed
    /// -- see below); once a schema is persisted for this index, it always
    /// wins and the `schema` argument's field definitions are ignored on
    /// subsequent opens. `schema`'s embedder callbacks and runtime
    /// analyzers, however, are **not** persisted (they can't be) and must
    /// still be supplied on every call that needs them, including reopens.
    ///
    /// Data is automatically persisted to OPFS on each `commit()` call.
    ///
    /// The arguments are copied when this is called. The same objects can be
    /// passed again, and changing them later does not change this index.
    ///
    /// # Arguments
    ///
    /// * `name` - Index name (used as the OPFS subdirectory name).
    /// * `schema` - Schema definition, plus any embedder callbacks /
    ///   runtime analyzers this session needs. Required the first time an
    ///   index is created (or when opening one persisted before schema
    ///   tracking was added); optional afterwards.
    /// * `wal_sync_policy` - Optional WAL durability policy. Defaults to
    ///   per-record fsync when omitted. Pass `WalSyncPolicy.group()` to opt into
    ///   group-commit batching.
    /// * `commit_policy` - Optional auto-commit policy. Defaults to manual
    ///   (caller-driven commits) when omitted. Pass `CommitPolicy.everyDocs(n)`
    ///   to auto-commit every `n` documents.
    /// * `query_cache_limits` - Optional limits of the memory the query caches
    ///   take. The defaults apply when omitted.
    ///
    /// # Returns
    ///
    /// A new `Index` instance backed by OPFS-persistent storage.
    ///
    /// # Errors
    ///
    /// Rejects if this OPFS index has data from before schema tracking was
    /// added and `schema` was not supplied to complete the one-time
    /// migration, or if an argument is not of its class or has been freed.
    #[wasm_bindgen(js_name = "open", unchecked_return_type = "Promise<Index>")]
    pub fn open_from_js(
        name: String,
        schema: Option<SchemaArgument>,
        wal_sync_policy: Option<WalSyncPolicyArgument>,
        commit_policy: Option<CommitPolicyArgument>,
        query_cache_limits: Option<QueryCacheLimitsArgument>,
    ) -> js_sys::Promise {
        let arguments = copy_arguments(
            "Index.open",
            schema,
            wal_sync_policy,
            commit_policy,
            query_cache_limits,
        );
        future_to_promise(async move {
            let (schema, wal_sync_policy, commit_policy, query_cache_limits) = arguments?;
            let index = Self::open(
                name,
                schema,
                wal_sync_policy,
                commit_policy,
                query_cache_limits,
            );
            Ok(index.await?.into())
        })
    }

    // ── Document CRUD ─────────────────────────────────────────────────────

    /// Index a document, replacing any existing document with the same id.
    ///
    /// Call `commit()` to make the change visible to searches.
    ///
    /// # Arguments
    ///
    /// * `id` - External document identifier (string).
    /// * `doc` - A JS object mapping field names to values.
    #[wasm_bindgen(js_name = "putDocument")]
    pub async fn put_document(&self, id: String, doc: JsValue) -> Result<(), JsValue> {
        let value: serde_json::Value = serde_wasm_bindgen::from_value(doc)
            .map_err(|e| JsValue::from_str(&format!("Invalid document: {e}")))?;
        let document = json_to_document(&value)?;
        self.engine
            .put_document(&id, document)
            .await
            .map_err(laurus_err)
    }

    /// Append a document version without removing existing versions.
    ///
    /// # Arguments
    ///
    /// * `id` - External document identifier.
    /// * `doc` - A JS object mapping field names to values.
    #[wasm_bindgen(js_name = "addDocument")]
    pub async fn add_document(&self, id: String, doc: JsValue) -> Result<(), JsValue> {
        let value: serde_json::Value = serde_wasm_bindgen::from_value(doc)
            .map_err(|e| JsValue::from_str(&format!("Invalid document: {e}")))?;
        let document = json_to_document(&value)?;
        self.engine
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
    /// document that cannot be indexed; documents applied before the failure
    /// are **not** rolled back (retrying the batch is idempotent).
    ///
    /// # Arguments
    ///
    /// * `docs` - A JS array of `[id, doc]` pairs.
    #[wasm_bindgen(js_name = "putDocuments")]
    pub async fn put_documents(&self, docs: JsValue) -> Result<(), JsValue> {
        let batch = pairs_to_documents(docs)?;
        if batch.is_empty() {
            return Ok(());
        }
        self.engine.put_documents(batch).await.map_err(laurus_err)
    }

    /// Append many document versions in one call, without removing existing
    /// versions.
    ///
    /// Batched form of `addDocument`. Ordering, single-fsync durability, and
    /// fail-fast error semantics match `putDocuments`, but repeated ids
    /// accumulate as separate versions instead of deduplicating.
    ///
    /// # Arguments
    ///
    /// * `docs` - A JS array of `[id, doc]` pairs.
    #[wasm_bindgen(js_name = "addDocuments")]
    pub async fn add_documents(&self, docs: JsValue) -> Result<(), JsValue> {
        let batch = pairs_to_documents(docs)?;
        if batch.is_empty() {
            return Ok(());
        }
        self.engine.add_documents(batch).await.map_err(laurus_err)
    }

    /// Retrieve all document versions stored under `id`.
    ///
    /// # Arguments
    ///
    /// * `id` - External document identifier.
    ///
    /// # Returns
    ///
    /// A JS array of document objects.
    #[wasm_bindgen(js_name = "getDocuments")]
    pub async fn get_documents(&self, id: String) -> Result<JsValue, JsValue> {
        let docs = self.engine.get_documents(&id).await.map_err(laurus_err)?;
        documents_to_js(docs)
    }

    /// Delete all document versions stored under `id`.
    ///
    /// Call `commit()` to make the deletion visible to searches.
    ///
    /// # Arguments
    ///
    /// * `id` - External document identifier.
    #[wasm_bindgen(js_name = "deleteDocuments")]
    pub async fn delete_documents(&self, id: String) -> Result<(), JsValue> {
        self.engine.delete_documents(&id).await.map_err(laurus_err)
    }

    /// Flush buffered writes and make all pending changes searchable.
    ///
    /// If this index was opened with `Index.open()`, the data is also
    /// persisted to OPFS.
    #[wasm_bindgen]
    pub async fn commit(&self) -> Result<(), JsValue> {
        self.engine.commit().await.map_err(laurus_err)?;

        // Persist to OPFS if applicable
        if let Some(opfs) = &self.opfs {
            opfs.save(self.storage.as_ref()).await?;
        }

        Ok(())
    }

    /// Force every appended-but-unsynced WAL record durable, without a full
    /// `commit()` (Issue #542 / #820).
    ///
    /// Under the default per-record policy this is a near-no-op: each
    /// `putDocument` / `addDocument` / `deleteDocuments` already fsyncs, so there
    /// is nothing pending. Under `WalSyncPolicy.group()` appends defer their
    /// fsync, so this is the way to bound the crash-loss window at an
    /// application-chosen point without paying the cost of materializing the
    /// lexical/vector indexes that `commit()` entails.
    ///
    /// Unlike `commit()`, this does **not** rebuild the searchable indexes and
    /// does **not** persist to OPFS — OPFS durability still requires `commit()`.
    ///
    /// **wasm note:** the `maxIntervalMs` background flush timer configured via
    /// `WalSyncPolicy.group()` is a no-op under WebAssembly (it is native-only in
    /// the core), so `flushWal()` and `commit()` are the only ways to flush a
    /// deferred group-commit batch on this target.
    #[wasm_bindgen(js_name = "flushWal")]
    pub async fn flush_wal(&self) -> Result<(), JsValue> {
        self.engine.flush_wal().map_err(laurus_err)
    }

    // ── Search ────────────────────────────────────────────────────────────

    /// Search using a DSL string query.
    ///
    /// # Arguments
    ///
    /// * `query` - The query DSL string (e.g. `"title:hello"`).
    /// * `limit` - Maximum number of results (default 10).
    /// * `offset` - Pagination offset (default 0).
    /// * `highlight` - Optional highlight request (Issue #1134):
    ///   `{ fields: ["body"], maxFragments?, fragmentSize?, tag?, cssClass?,
    ///   requireFieldMatch? }`. Only `fields` is required. Highlighting
    ///   follows this query, and only `stored: true` text fields can be
    ///   highlighted.
    /// * `rescore` - Optional late-interaction rescore of the top results
    ///   (Issue #1351): `{ field, vectors?, text?, windowSize? }` with
    ///   exactly one of `vectors` (`number[][]`) and `text`. The top
    ///   `windowSize` results (default 100) are reordered by MaxSim against
    ///   the multi-vector `field`.
    /// * `group_by` - Optional grouping of the results by a field's value
    ///   (Issue #1297): `{ field, groupSize? }`. `field` is `_id` (chunks
    ///   added with `addDocument` share their document's `_id`) or a
    ///   single-valued, stored Text, Integer, Float, Boolean or DateTime
    ///   field; `groupSize` (default 1, at most 100) is how many hits each
    ///   group keeps. Each result is then a group's best hit; `limit` and
    ///   `offset` count groups.
    /// * `fusion` - Optional algorithm that merges the lexical and vector
    ///   results of a hybrid query (Issue #1554): `{ rrf: { k? } }` (`k`
    ///   default 60, finite and at least 0) or
    ///   `{ weightedSum: { lexicalWeight?, vectorWeight? } }` (each weight
    ///   default 0.5, between 0 and 1, at least one greater than 0). Without
    ///   it, a hybrid query fuses with RRF and `k` 60.
    /// * `track_total_hits` - How many matches to count for the response's
    ///   `totalHits` (Issue #1472): an integer from 0 to 4294967295 counts
    ///   exactly up to it, `true` counts every match, and `false`, `null` or
    ///   `undefined` (the default) counts nothing. Counting has a cost, and
    ///   what a total means for vector, hybrid and grouped searches is the
    ///   engine's (`laurus/engine.md`, "Total hits").
    /// * `spell_correction` - Correct the spelling of the query when the
    ///   search finds few documents (Issue #1960): `{ field?, suggestBelow?,
    ///   replaceBelow? }` and the options of `suggest` (`numSug`,
    ///   `suggestMode`, ...), each left out, `undefined` or `null` keeping
    ///   its default; `{}` corrects with the defaults
    ///   (`laurus/spelling_correction.md`). `languageModel` (Issue #2004)
    ///   orders the collations by an n-gram language model over a field of
    ///   shingles: `{ field, smoothing?, realWordErrorLikelihood?,
    ///   maxErrors?, gramSize?, separator?, confidence? }`, `smoothing` as
    ///   for `suggestPhrase`, and `confidence` (Issue #2019) keeping a
    ///   collation only when it scores above the query as written times
    ///   it (no bound by default, 1 with `readings`). `readings` (Issue
    ///   #2019), with a `languageModel`, also suggests each word the terms
    ///   of its field that read as it does, for a Japanese word typed with
    ///   the wrong kanji for its reading, on a field that records
    ///   readings.
    /// * `sort_by` - Optional order of the results by the value of a field,
    ///   e.g. `{ field: "year", order: "desc" }`, or by the distance of its
    ///   points from a center, e.g.
    ///   `{ field: "location", center: { lat: 35.68, lon: 139.77 } }`,
    ///   instead of by score (Issue #2143). `order` is `"asc"` (the default;
    ///   the nearest first with a `center`) or `"desc"`; `center` is
    ///   `{ lat, lon }` for a Geo field and `{ x, y, z }` for a Geo3d one.
    ///   Without a `center`, `field` is `_id` or a stored field, and a
    ///   document without a value comes last in both orders; with one, a
    ///   document with several points counts with the closest, and a document
    ///   without a point comes last in both orders. It cannot be combined
    ///   with a vector query.
    /// * `distance` - Optional distance to return with each result, whatever
    ///   the results are ordered by (Issue #2143): `{ field, center }`, of a
    ///   stored Geo or Geo3d field and with a `center` as in `sort_by`.
    ///
    /// # Returns
    ///
    /// A response `{ results, totalHits, spellCorrection }`. `results` is an
    /// array of SearchResult objects
    /// `{ id, score, document, highlights, groupKey, innerHits, distance }`.
    /// `distance` is the distance in meters of the document's closest point
    /// with a `sort_by` that has a `center` or with `distance`, and `null`
    /// otherwise and for a document without a point (Issue #2143). With
    /// `group_by`, `groupKey` is the value the result's group shares (`null`
    /// for a hit without a value) and `innerHits` holds the group's next
    /// best hits in ranking order; otherwise `groupKey` is `null` and
    /// `innerHits` is empty. `totalHits` is `{ value, relation }`, with
    /// `relation` `"eq"` or `"gte"`, when `trackTotalHits` asked for a
    /// total, and absent otherwise. `spellCorrection` is
    /// `{ suggestions, collations, replaced }` when `spellCorrection` asked
    /// for one, and absent otherwise; each collation is `{ query,
    /// totalHits, corrections }`, `totalHits` absent when no total was
    /// asked for (Issue #1991).
    ///
    /// # Errors
    ///
    /// Rejects if `highlight`, `rescore`, `groupBy`, `fusion`, the `rrf`
    /// or `weightedSum` of `fusion`, `spellCorrection`, `sortBy`,
    /// `distance` or the `center` of one of those two has a key it does not
    /// take (Issues #1969, #1960, #2143), if `limit`, `offset` or an integer of
    /// those options is not an integer from 0 to 4294967295 (Issue #1612),
    /// if `fusion` does not set exactly one of `rrf` and `weightedSum`, or
    /// if its values are out of range, whether or not the query is hybrid
    /// (Issue #1540), if `trackTotalHits` is not `true`, `false`, `null`
    /// or an integer from 0 to 4294967295, or, from the engine, is 0 (Issue
    /// #1472), and for a `spellCorrection`, a `sortBy` or a `distance` that
    /// is not an object or has a value it cannot read or the engine refuses,
    /// such as a `sortBy` beside a vector query or a field that is unknown,
    /// not stored or of another kind.
    #[wasm_bindgen]
    #[allow(clippy::too_many_arguments)]
    pub async fn search(
        &self,
        query: String,
        limit: Option<f64>,
        offset: Option<f64>,
        highlight: Option<js_sys::Object>,
        rescore: Option<js_sys::Object>,
        group_by: Option<js_sys::Object>,
        fusion: Option<js_sys::Object>,
        #[wasm_bindgen(unchecked_optional_param_type = "number | boolean | null")]
        track_total_hits: Option<JsValue>,
        #[wasm_bindgen(unchecked_optional_param_type = "object | null")] spell_correction: Option<
            js_sys::Object,
        >,
        #[wasm_bindgen(unchecked_optional_param_type = "object | null")] sort_by: Option<
            js_sys::Object,
        >,
        #[wasm_bindgen(unchecked_optional_param_type = "object | null")] distance: Option<
            js_sys::Object,
        >,
    ) -> Result<JsValue, JsValue> {
        const CONTEXT: &str = "Index.search";
        let (limit, offset) = limit_and_offset(CONTEXT, limit, offset)?;
        let track_total_hits = track_total_hits_param(CONTEXT, track_total_hits.as_ref())?;
        let mut request = build_dsl_request(query, limit, offset);
        request.track_total_hits = track_total_hits;
        request.spell_correction = parse_spell_correction(spell_correction, CONTEXT)?;
        request.lexical_options.highlight = parse_highlight_options(highlight, CONTEXT)?;
        request.rescore = parse_rescore_options(rescore, CONTEXT)?;
        request.group_by = parse_group_by_options(group_by, CONTEXT)?;
        request.fusion_algorithm = parse_fusion_options(fusion, CONTEXT)?;
        request.lexical_options.sort_by =
            parse_sort_by_options(sort_by, CONTEXT)?.unwrap_or_default();
        request.distance = parse_distance_options(distance, CONTEXT)?;
        let response = self.engine.search(request).await.map_err(laurus_err)?;
        search_response_to_js(response)
    }

    /// Search using a term query.
    ///
    /// # Arguments
    ///
    /// * `field` - The field to search in.
    /// * `term` - The exact term to match.
    /// * `limit` - Maximum number of results (default 10).
    /// * `offset` - Pagination offset (default 0).
    /// * `highlight` - Optional highlight request; same shape as `search`'s
    ///   `highlight` argument (Issue #1134).
    ///
    /// # Returns
    ///
    /// A response `{ results }` as `search` returns, without `totalHits`:
    /// only `search` can ask for a total (Issue #1472).
    ///
    /// # Errors
    ///
    /// Rejects if `highlight` has a key it does not take (Issue #1969), or
    /// if `limit`, `offset` or an integer of `highlight` is not an integer
    /// from 0 to 4294967295 (Issue #1612).
    #[wasm_bindgen(js_name = "searchTerm")]
    pub async fn search_term(
        &self,
        field: String,
        term: String,
        limit: Option<f64>,
        offset: Option<f64>,
        highlight: Option<js_sys::Object>,
    ) -> Result<JsValue, JsValue> {
        const CONTEXT: &str = "Index.searchTerm";
        let (limit, offset) = limit_and_offset(CONTEXT, limit, offset)?;
        let highlight = parse_highlight_options(highlight, CONTEXT)?;
        let query = JsQuery::TermQuery(JsTermQuery { field, term });
        let mut request = build_lexical_request(&query, limit, offset)?;
        request.lexical_options.highlight = highlight;
        let response = self.engine.search(request).await.map_err(laurus_err)?;
        search_response_to_js(response)
    }

    /// Search a DateTime field for values within an inclusive range
    /// (Issue #1179).
    ///
    /// # Arguments
    ///
    /// * `field` - The DateTime field name.
    /// * `min` - Lower bound (inclusive) or `null`/`undefined` for unbounded.
    /// * `max` - Upper bound (inclusive) or `null`/`undefined` for unbounded.
    ///   Bounds are datetime literals in any form the query DSL accepts:
    ///   RFC 3339 (`"2024-01-01T09:00:00+09:00"`, normalized to UTC), a naive
    ///   `"YYYY-MM-DDTHH:MM:SS[.fff]"` (UTC), or a date `"YYYY-MM-DD"`
    ///   (midnight UTC). A `Date` can be passed as `date.toISOString()`.
    /// * `limit` - Maximum number of results (default 10).
    /// * `offset` - Pagination offset (default 0).
    /// * `highlight` - Optional highlight request; same shape as `search`'s
    ///   `highlight` argument.
    ///
    /// Rejects with an error when a bound is not a recognized literal, when
    /// `highlight` has a key it does not take (Issue #1969), or when
    /// `limit`, `offset` or an integer of `highlight` is not an integer
    /// from 0 to 4294967295 (Issue #1612).
    ///
    /// # Returns
    ///
    /// A response `{ results }` as `search` returns, without `totalHits`:
    /// only `search` can ask for a total (Issue #1472).
    #[wasm_bindgen(js_name = "searchDateTimeRange")]
    pub async fn search_date_time_range(
        &self,
        field: String,
        min: Option<String>,
        max: Option<String>,
        limit: Option<f64>,
        offset: Option<f64>,
        highlight: Option<js_sys::Object>,
    ) -> Result<JsValue, JsValue> {
        const CONTEXT: &str = "Index.searchDateTimeRange";
        let (limit, offset) = limit_and_offset(CONTEXT, limit, offset)?;
        let highlight = parse_highlight_options(highlight, CONTEXT)?;
        let query = JsQuery::DateTimeRangeQuery(JsDateTimeRangeQuery { field, min, max });
        let mut request = build_lexical_request(&query, limit, offset)?;
        request.lexical_options.highlight = highlight;
        let response = self.engine.search(request).await.map_err(laurus_err)?;
        search_response_to_js(response)
    }

    /// Search using a 3D ECEF distance (sphere) query.
    ///
    /// # Arguments
    ///
    /// * `field` - The Geo3d field name.
    /// * `x`, `y`, `z` - Sphere centre in ECEF meters.
    /// * `distance_m` - Maximum distance from the centre in meters
    ///   (i.e. the search sphere's radius).
    /// * `limit` - Maximum number of results (default 10).
    /// * `offset` - Pagination offset (default 0).
    ///
    /// # Returns
    ///
    /// A response `{ results }` as `search` returns, without `totalHits`:
    /// only `search` can ask for a total (Issue #1472).
    ///
    /// # Errors
    ///
    /// Rejects if `limit` or `offset` is not an integer from 0 to
    /// 4294967295 (Issue #1612).
    #[wasm_bindgen(js_name = "searchGeo3dDistance")]
    #[allow(clippy::too_many_arguments)]
    pub async fn search_geo3d_distance(
        &self,
        field: String,
        x: f64,
        y: f64,
        z: f64,
        distance_m: f64,
        limit: Option<f64>,
        offset: Option<f64>,
    ) -> Result<JsValue, JsValue> {
        let (limit, offset) = limit_and_offset("Index.searchGeo3dDistance", limit, offset)?;
        let query = JsQuery::Geo3dDistanceQuery(JsGeo3dDistanceQuery {
            field,
            x,
            y,
            z,
            distance_m,
        });
        let request = build_lexical_request(&query, limit, offset)?;
        let response = self.engine.search(request).await.map_err(laurus_err)?;
        search_response_to_js(response)
    }

    /// Search using a 3D ECEF axis-aligned bounding-box query.
    ///
    /// # Arguments
    ///
    /// * `field` - The Geo3d field name.
    /// * `min_x`, `min_y`, `min_z` - Lower corner of the box.
    /// * `max_x`, `max_y`, `max_z` - Upper corner of the box.
    /// * `limit` - Maximum number of results (default 10).
    /// * `offset` - Pagination offset (default 0).
    ///
    /// # Returns
    ///
    /// A response `{ results }` as `search` returns, without `totalHits`:
    /// only `search` can ask for a total (Issue #1472).
    ///
    /// # Errors
    ///
    /// Rejects if `limit` or `offset` is not an integer from 0 to
    /// 4294967295 (Issue #1612).
    #[wasm_bindgen(js_name = "searchGeo3dBoundingBox")]
    #[allow(clippy::too_many_arguments)]
    pub async fn search_geo3d_bounding_box(
        &self,
        field: String,
        min_x: f64,
        min_y: f64,
        min_z: f64,
        max_x: f64,
        max_y: f64,
        max_z: f64,
        limit: Option<f64>,
        offset: Option<f64>,
    ) -> Result<JsValue, JsValue> {
        let (limit, offset) = limit_and_offset("Index.searchGeo3dBoundingBox", limit, offset)?;
        let query = JsQuery::Geo3dBoundingBoxQuery(JsGeo3dBoundingBoxQuery {
            field,
            min_x,
            min_y,
            min_z,
            max_x,
            max_y,
            max_z,
        });
        let request = build_lexical_request(&query, limit, offset)?;
        let response = self.engine.search(request).await.map_err(laurus_err)?;
        search_response_to_js(response)
    }

    /// Search using a 3D ECEF k-nearest-neighbours query.
    ///
    /// # Arguments
    ///
    /// * `field` - The Geo3d field name.
    /// * `x`, `y`, `z` - Centre coordinates in ECEF meters.
    /// * `k` - Number of nearest neighbours to return.
    /// * `limit` - Maximum number of results (default 10).
    /// * `offset` - Pagination offset (default 0).
    /// * `max_radius_m` - The largest distance of a match in meters
    ///   (default 1e10).
    ///
    /// # Returns
    ///
    /// A response `{ results }` as `search` returns, without `totalHits`:
    /// only `search` can ask for a total (Issue #1472).
    ///
    /// # Errors
    ///
    /// Rejects if `k`, `limit` or `offset` is not an integer from 0 to
    /// 4294967295 (Issue #1612).
    #[wasm_bindgen(js_name = "searchGeo3dNearest")]
    #[allow(clippy::too_many_arguments)]
    pub async fn search_geo3d_nearest(
        &self,
        field: String,
        x: f64,
        y: f64,
        z: f64,
        k: f64,
        limit: Option<f64>,
        offset: Option<f64>,
        max_radius_m: Option<f64>,
    ) -> Result<JsValue, JsValue> {
        const CONTEXT: &str = "Index.searchGeo3dNearest";
        let k = unsigned_param(CONTEXT, "k", k)?;
        let (limit, offset) = limit_and_offset(CONTEXT, limit, offset)?;
        let query = JsQuery::Geo3dNearestQuery(JsGeo3dNearestQuery {
            field,
            x,
            y,
            z,
            k,
            max_radius_m,
        });
        let request = build_lexical_request(&query, limit, offset)?;
        let response = self.engine.search(request).await.map_err(laurus_err)?;
        search_response_to_js(response)
    }

    /// Search for the documents with a point of a Geo field nearest to a
    /// point, as `geo_nearest` in the DSL does (Issue #2142).
    ///
    /// The distance is along the surface, and a hit `d` meters away scores
    /// `1 / (1 + d / 1000)`. For the nearest of the documents that match
    /// other clauses, put `geo_nearest` beside them in the query of `search`.
    ///
    /// # Arguments
    ///
    /// * `field` - The Geo field name.
    /// * `lat`, `lon` - Center latitude and longitude.
    /// * `k` - Number of nearest neighbours to return.
    /// * `limit` - Maximum number of results (default 10).
    /// * `offset` - Pagination offset (default 0).
    /// * `max_radius_m` - The largest distance of a match in meters
    ///   (default: any distance).
    ///
    /// # Returns
    ///
    /// A response `{ results }` as `search` returns, without `totalHits`:
    /// only `search` can ask for a total (Issue #1472).
    ///
    /// # Errors
    ///
    /// Rejects if `k`, `limit` or `offset` is not an integer from 0 to
    /// 4294967295, or the latitude or longitude is out of range.
    #[wasm_bindgen(js_name = "searchGeoNearest")]
    #[allow(clippy::too_many_arguments)]
    pub async fn search_geo_nearest(
        &self,
        field: String,
        lat: f64,
        lon: f64,
        k: f64,
        limit: Option<f64>,
        offset: Option<f64>,
        max_radius_m: Option<f64>,
    ) -> Result<JsValue, JsValue> {
        const CONTEXT: &str = "Index.searchGeoNearest";
        let k = unsigned_param(CONTEXT, "k", k)?;
        let (limit, offset) = limit_and_offset(CONTEXT, limit, offset)?;
        let center = GeoPoint::try_new(lat, lon).map_err(laurus_err)?;
        let mut query = GeoNearestQuery::new(field, center, k as usize);
        if let Some(radius) = max_radius_m {
            query = query.with_max_radius(radius);
        }
        let request = build_lexical_request(&JsQuery::GeoNearestQuery(query), limit, offset)?;
        let response = self.engine.search(request).await.map_err(laurus_err)?;
        search_response_to_js(response)
    }

    /// Search using a polygon query over a Geo field, as `geo_polygon` in
    /// the DSL does (Issue #1596).
    ///
    /// An edge takes the shorter way between its vertices, so a polygon may
    /// cross the antimeridian; a ring is closed if its last vertex is not
    /// its first. Every hit scores 1.0.
    ///
    /// # Arguments
    ///
    /// * `field` - The Geo field name.
    /// * `exterior` - The exterior ring: an array of `{ lat, lon }`
    ///   objects, as a point in a document is written.
    /// * `holes` - An array of rings like `exterior`; `null` or `undefined`
    ///   for none.
    /// * `limit` - Maximum number of results (default 10).
    /// * `offset` - Pagination offset (default 0).
    ///
    /// # Returns
    ///
    /// A response `{ results }` as `search` returns, without `totalHits`:
    /// only `search` can ask for a total (Issue #1472).
    ///
    /// # Errors
    ///
    /// Rejects if `limit` or `offset` is not an integer from 0 to
    /// 4294967295, a vertex is not a `{ lat, lon }` object, a ring has
    /// fewer than 3 distinct vertices, a latitude or longitude is out of
    /// range, an edge spans exactly 180 degrees of longitude, or a ring goes
    /// around a pole.
    #[wasm_bindgen(js_name = "searchGeoPolygon")]
    pub async fn search_geo_polygon(
        &self,
        field: String,
        exterior: JsValue,
        holes: Option<JsValue>,
        limit: Option<f64>,
        offset: Option<f64>,
    ) -> Result<JsValue, JsValue> {
        const CONTEXT: &str = "Index.searchGeoPolygon";
        let (limit, offset) = limit_and_offset(CONTEXT, limit, offset)?;
        let query = JsQuery::GeoPolygonQuery(geo_polygon_query(CONTEXT, field, exterior, holes)?);
        let request = build_lexical_request(&query, limit, offset)?;
        let response = self.engine.search(request).await.map_err(laurus_err)?;
        search_response_to_js(response)
    }

    /// Search using a distance-to-polyline query over a Geo field, as
    /// `geo_polyline` in the DSL does (Issue #1596).
    ///
    /// Each edge is the shorter great-circle arc between its vertices, and
    /// the distance is along the surface to the closest point of the
    /// polyline. A hit scores `1 - d / distanceM` by its closest point.
    ///
    /// # Arguments
    ///
    /// * `field` - The Geo field name.
    /// * `vertices` - The polyline: an array of `{ lat, lon }` objects. One
    ///   vertex is a point.
    /// * `distance_m` - Maximum distance from the polyline in meters.
    /// * `limit` - Maximum number of results (default 10).
    /// * `offset` - Pagination offset (default 0).
    ///
    /// # Returns
    ///
    /// A response `{ results }` as `search` returns, without `totalHits`:
    /// only `search` can ask for a total (Issue #1472).
    ///
    /// # Errors
    ///
    /// Rejects if `limit` or `offset` is not an integer from 0 to
    /// 4294967295, a vertex is not a `{ lat, lon }` object, there is no
    /// vertex, a latitude or longitude is out of range, or an edge joins two
    /// antipodal points.
    #[wasm_bindgen(js_name = "searchGeoPolyline")]
    pub async fn search_geo_polyline(
        &self,
        field: String,
        vertices: JsValue,
        distance_m: f64,
        limit: Option<f64>,
        offset: Option<f64>,
    ) -> Result<JsValue, JsValue> {
        const CONTEXT: &str = "Index.searchGeoPolyline";
        let (limit, offset) = limit_and_offset(CONTEXT, limit, offset)?;
        let query =
            JsQuery::GeoPolylineQuery(geo_polyline_query(CONTEXT, field, vertices, distance_m)?);
        let request = build_lexical_request(&query, limit, offset)?;
        let response = self.engine.search(request).await.map_err(laurus_err)?;
        search_response_to_js(response)
    }

    /// Search using a 3D ECEF distance-to-polyline query, as
    /// `geo3d_polyline` in the DSL does (Issue #1596).
    ///
    /// Each edge is the straight segment between its vertices. A hit scores
    /// `1 - d / distanceM` by its closest point.
    ///
    /// # Arguments
    ///
    /// * `field` - The Geo3d field name.
    /// * `vertices` - The polyline: an array of `{ x, y, z }` objects in
    ///   ECEF meters. One vertex is a point.
    /// * `distance_m` - Maximum distance from the polyline in meters.
    /// * `limit` - Maximum number of results (default 10).
    /// * `offset` - Pagination offset (default 0).
    ///
    /// # Returns
    ///
    /// A response `{ results }` as `search` returns, without `totalHits`:
    /// only `search` can ask for a total (Issue #1472).
    ///
    /// # Errors
    ///
    /// Rejects if `limit` or `offset` is not an integer from 0 to
    /// 4294967295, a vertex is not an `{ x, y, z }` object, there is no
    /// vertex, or a coordinate is not finite.
    #[wasm_bindgen(js_name = "searchGeo3dPolyline")]
    pub async fn search_geo3d_polyline(
        &self,
        field: String,
        vertices: JsValue,
        distance_m: f64,
        limit: Option<f64>,
        offset: Option<f64>,
    ) -> Result<JsValue, JsValue> {
        const CONTEXT: &str = "Index.searchGeo3dPolyline";
        let (limit, offset) = limit_and_offset(CONTEXT, limit, offset)?;
        let query = JsQuery::Geo3dPolylineQuery(geo3d_polyline_query(
            CONTEXT, field, vertices, distance_m,
        )?);
        let request = build_lexical_request(&query, limit, offset)?;
        let response = self.engine.search(request).await.map_err(laurus_err)?;
        search_response_to_js(response)
    }

    /// Search using a 3D ECEF polygon query, as `geo3d_polygon` in the DSL
    /// does (Issue #1844): the documents whose point's direction from the
    /// Earth's center is inside the polygon, whatever its height.
    ///
    /// Each edge is the plane through the center and its two vertices, so a
    /// polygon may cross the antimeridian or hold a pole; a ring is closed
    /// if its last vertex is not its first. The polygon has to lie within a
    /// hemisphere. Every hit scores 1.0.
    ///
    /// # Arguments
    ///
    /// * `field` - The Geo3d field name.
    /// * `exterior` - The exterior ring: an array of `{ x, y, z }` objects
    ///   in ECEF meters, as a point in a document is written.
    /// * `holes` - An array of rings like `exterior`; `null` or `undefined`
    ///   for none.
    /// * `limit` - Maximum number of results (default 10).
    /// * `offset` - Pagination offset (default 0).
    ///
    /// # Returns
    ///
    /// A response `{ results }` as `search` returns, without `totalHits`:
    /// only `search` can ask for a total (Issue #1472).
    ///
    /// # Errors
    ///
    /// Rejects if `limit` or `offset` is not an integer from 0 to
    /// 4294967295, a vertex is not an `{ x, y, z }` object, a coordinate is
    /// not finite, a vertex is the center, a ring has fewer than 3 distinct
    /// directions, or the polygon is not within a hemisphere.
    #[wasm_bindgen(js_name = "searchGeo3dPolygon")]
    pub async fn search_geo3d_polygon(
        &self,
        field: String,
        exterior: JsValue,
        holes: Option<JsValue>,
        limit: Option<f64>,
        offset: Option<f64>,
    ) -> Result<JsValue, JsValue> {
        const CONTEXT: &str = "Index.searchGeo3dPolygon";
        let (limit, offset) = limit_and_offset(CONTEXT, limit, offset)?;
        let query =
            JsQuery::Geo3dPolygonQuery(geo3d_polygon_query(CONTEXT, field, exterior, holes)?);
        let request = build_lexical_request(&query, limit, offset)?;
        let response = self.engine.search(request).await.map_err(laurus_err)?;
        search_response_to_js(response)
    }

    /// Search using a pre-computed embedding vector.
    ///
    /// # Arguments
    ///
    /// * `field` - The vector field name.
    /// * `vector` - The embedding vector as a Float64Array or number[].
    /// * `limit` - Maximum number of results (default 10).
    /// * `offset` - Pagination offset (default 0).
    /// * `rescore` - Optional late-interaction rescore; same shape as
    ///   `search`'s `rescore` argument (Issue #1351).
    /// * `group_by` - Optional grouping of the results; same shape as
    ///   `search`'s `group_by` argument (Issue #1297).
    /// * `distance` - Optional distance to return with each result; same
    ///   shape as `search`'s `distance` argument (Issue #2143).
    ///
    /// # Returns
    ///
    /// A response `{ results }` as `search` returns, without `totalHits`:
    /// only `search` can ask for a total (Issue #1472).
    ///
    /// # Errors
    ///
    /// Rejects if `rescore`, `groupBy` or `distance` has a key it does not
    /// take (Issue #1969), if `limit`, `offset` or an integer of those
    /// options is not an integer from 0 to 4294967295 (Issue #1612), or for
    /// a `distance` `search` rejects (Issue #2143).
    #[wasm_bindgen(js_name = "searchVector")]
    #[allow(clippy::too_many_arguments)]
    pub async fn search_vector(
        &self,
        field: String,
        vector: Vec<f64>,
        limit: Option<f64>,
        offset: Option<f64>,
        rescore: Option<js_sys::Object>,
        group_by: Option<js_sys::Object>,
        #[wasm_bindgen(unchecked_optional_param_type = "object | null")] distance: Option<
            js_sys::Object,
        >,
    ) -> Result<JsValue, JsValue> {
        const CONTEXT: &str = "Index.searchVector";
        let (limit, offset) = limit_and_offset(CONTEXT, limit, offset)?;
        let rescore = parse_rescore_options(rescore, CONTEXT)?;
        let group_by = parse_group_by_options(group_by, CONTEXT)?;
        let distance = parse_distance_options(distance, CONTEXT)?;
        let query = JsVectorQuery::VectorQuery(JsVectorQueryInner {
            field,
            vector: vector.into_iter().map(|v| v as f32).collect(),
        });
        let mut request = build_vector_request(&query, limit, offset);
        request.rescore = rescore;
        request.group_by = group_by;
        request.distance = distance;
        let response = self.engine.search(request).await.map_err(laurus_err)?;
        search_response_to_js(response)
    }

    /// Search using a text-based vector query (embedded by the registered embedder).
    ///
    /// # Arguments
    ///
    /// * `field` - The vector field name.
    /// * `text` - The text to embed and search with.
    /// * `limit` - Maximum number of results (default 10).
    /// * `offset` - Pagination offset (default 0).
    /// * `rescore` - Optional late-interaction rescore; same shape as
    ///   `search`'s `rescore` argument (Issue #1351).
    /// * `group_by` - Optional grouping of the results; same shape as
    ///   `search`'s `group_by` argument (Issue #1297).
    /// * `distance` - Optional distance to return with each result; same
    ///   shape as `search`'s `distance` argument (Issue #2143).
    ///
    /// # Returns
    ///
    /// A response `{ results }` as `search` returns, without `totalHits`:
    /// only `search` can ask for a total (Issue #1472).
    ///
    /// # Errors
    ///
    /// Rejects if `rescore`, `groupBy` or `distance` has a key it does not
    /// take (Issue #1969), if `limit`, `offset` or an integer of those
    /// options is not an integer from 0 to 4294967295 (Issue #1612), or for
    /// a `distance` `search` rejects (Issue #2143).
    #[wasm_bindgen(js_name = "searchVectorText")]
    #[allow(clippy::too_many_arguments)]
    pub async fn search_vector_text(
        &self,
        field: String,
        text: String,
        limit: Option<f64>,
        offset: Option<f64>,
        rescore: Option<js_sys::Object>,
        group_by: Option<js_sys::Object>,
        #[wasm_bindgen(unchecked_optional_param_type = "object | null")] distance: Option<
            js_sys::Object,
        >,
    ) -> Result<JsValue, JsValue> {
        const CONTEXT: &str = "Index.searchVectorText";
        let (limit, offset) = limit_and_offset(CONTEXT, limit, offset)?;
        let rescore = parse_rescore_options(rescore, CONTEXT)?;
        let group_by = parse_group_by_options(group_by, CONTEXT)?;
        let distance = parse_distance_options(distance, CONTEXT)?;
        let query = JsVectorQuery::VectorTextQuery(JsVectorTextQuery { field, text });
        let mut request = build_vector_request(&query, limit, offset);
        request.rescore = rescore;
        request.group_by = group_by;
        request.distance = distance;
        let response = self.engine.search(request).await.map_err(laurus_err)?;
        search_response_to_js(response)
    }

    // ── Stats ─────────────────────────────────────────────────────────────

    /// Return index statistics.
    ///
    /// # Returns
    ///
    /// An object with `documentCount` and `vectorFields`.
    #[wasm_bindgen]
    pub fn stats(&self) -> Result<JsValue, JsValue> {
        let stats = self.engine.stats().map_err(laurus_err)?;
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
        let json = serde_json::json!({
            "documentCount": stats.document_count,
            "vectorFields": vector_fields,
        });
        let json_str = serde_json::to_string(&json)
            .map_err(|e| JsValue::from_str(&format!("Serialization error: {e}")))?;
        js_sys::JSON::parse(&json_str)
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
    /// # Arguments
    ///
    /// * `field` - The indexed Text field whose analyzer analyzes `text`
    ///   and whose terms are suggested. Not `_id`.
    /// * `text` - The text to correct.
    /// * `options` - The settings of laurus's `SuggestRequest` in
    ///   camelCase: `numSug`, `suggestMode` (`when_not_in_index`,
    ///   `more_popular` or `always`), `maxEdits`, `minPrefix`,
    ///   `maxInspections`, `accuracy`, `thresholdFrequency`,
    ///   `minQueryLength`, `maxQueryLength`, `maxQueryFrequency` and
    ///   `comparator` (`noisy_channel`, the default, `score` or
    ///   `frequency`) and `stringDistance` (Issue #1994: `internal`, the
    ///   default, `damerau_levenshtein`, `levenshtein`, `jaro_winkler` or
    ///   `ngram`, the measure that scores the candidates). One left out,
    ///   `undefined` or `null` keeps its default.
    ///
    /// # Returns
    ///
    /// `{tokens}`: one entry per token, in the order the analyzer gives
    /// them, with `token`, its byte offsets in the text (`startOffset`,
    /// `endOffset`, in UTF-8) and its `suggestions`, best first, each with
    /// `word`, `score` and `freq`. A token without suggestions has an
    /// empty list.
    ///
    /// # Errors
    ///
    /// Rejects for an option the method does not take, a value of the
    /// wrong type, a count that is not an integer from 0 to 4294967295, a
    /// mode, comparator or string distance name laurus does not read, a
    /// field that is not an indexed Text field, or a setting out of range.
    #[wasm_bindgen]
    pub async fn suggest(
        &self,
        field: String,
        text: String,
        options: Option<js_sys::Object>,
    ) -> Result<JsValue, JsValue> {
        let request = suggest_request(field, text, options)?;
        let response = self.engine.suggest(request).map_err(laurus_err)?;
        suggest_response_to_js(response)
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
    /// # Arguments
    ///
    /// * `field` - The indexed Text field whose terms give the candidates
    ///   and the n-gram frequencies; `text` is analyzed with its analyzer.
    ///   Not `_id`.
    /// * `text` - The text to correct.
    /// * `options` - The settings of laurus's `PhraseSuggestRequest` in
    ///   camelCase: `size` (1 to 100, default 5), `gramSize` (default: the
    ///   field's shingle filter's `max_shingle_size`, else 1),
    ///   `realWordErrorLikelihood` (default 0.95), `confidence` (default
    ///   1.0; 0 returns the best suggestions whatever they score),
    ///   `maxErrors` (default 0.5), `separator` (default a space),
    ///   `tokenLimit` (1 to 1000, default 10), `smoothing` (exactly one of
    ///   `{ stupidBackoff: { discount } }`, the default with 0.4,
    ///   `{ laplace: { alpha } }`, 0.5 by default, and
    ///   `{ linearInterpolation: { trigramLambda, bigramLambda,
    ///   unigramLambda } }`, all three required), `preTag` and `postTag`
    ///   (both or neither), `readings` (default false; true also offers
    ///   each word the terms of the field that read as it does, for a
    ///   Japanese word typed with the wrong kanji for its reading, on a
    ///   field that records readings; Issue #2019), and the options of
    ///   `suggest` (`numSug`, `suggestMode`, ...; `comparator` defaults to
    ///   `score`). One left out, `undefined` or `null` keeps its default.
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
    /// Rejects for an option the method does not take, a value of the
    /// wrong type, a count that is not an integer from 0 to 4294967295, a
    /// mode, comparator or string distance name laurus does not read, a
    /// `preTag` without a `postTag` or the reverse, a malformed `smoothing`
    /// (naming the key), a field that is not an indexed Text field, or a
    /// setting out of range.
    #[wasm_bindgen(js_name = "suggestPhrase")]
    pub async fn suggest_phrase(
        &self,
        field: String,
        text: String,
        options: Option<js_sys::Object>,
    ) -> Result<JsValue, JsValue> {
        let request = phrase_suggest_request(field, text, options)?;
        let response = self.engine.suggest_phrase(request).map_err(laurus_err)?;
        phrase_suggest_response_to_js(response)
    }
}

#[cfg(test)]
mod tests {
    use wasm_bindgen_test::wasm_bindgen_test;

    use laurus::lexical::TextOption;
    use laurus::{FieldOption, HnswOption, Schema};

    use super::unused_embedder_names;

    /// Build a schema with one text field and one HNSW field referencing
    /// `embedder_name` (or none).
    fn schema_with_embedder(embedder_name: Option<&str>) -> Schema {
        Schema::builder()
            .add_field("title", FieldOption::Text(TextOption::default()))
            .add_field(
                "embedding",
                FieldOption::Hnsw(HnswOption {
                    dimension: 3,
                    embedder: embedder_name.map(str::to_string),
                    ..Default::default()
                }),
            )
            .build()
    }

    /// A registered embedder that no field references must be reported
    /// (the #978 stale-positional-argument failure class).
    #[wasm_bindgen_test]
    fn unreferenced_embedder_is_reported() {
        let schema = schema_with_embedder(None);
        let registered = ["minilm".to_string()];
        assert_eq!(
            unused_embedder_names(&schema, registered.iter()),
            ["minilm".to_string()],
        );
    }

    /// An embedder referenced by a field must not be flagged.
    #[wasm_bindgen_test]
    fn referenced_embedder_is_not_reported() {
        let schema = schema_with_embedder(Some("minilm"));
        let registered = ["minilm".to_string()];
        assert!(unused_embedder_names(&schema, registered.iter()).is_empty());
    }

    /// Mixed case: only the unreferenced name is reported, sorted.
    #[wasm_bindgen_test]
    fn only_unreferenced_names_are_reported_sorted() {
        let schema = schema_with_embedder(Some("minilm"));
        let registered = [
            "zeta".to_string(),
            "minilm".to_string(),
            "alpha".to_string(),
        ];
        assert_eq!(
            unused_embedder_names(&schema, registered.iter()),
            ["alpha".to_string(), "zeta".to_string()],
        );
    }

    // ── Highlighting (Issue #1134) ──────────────────────────────────────────

    use wasm_bindgen::{JsCast, JsValue};

    use super::WasmIndex;
    use crate::schema::WasmSchema;

    /// The `results` of a search response `{ results, totalHits }` (Issue
    /// #1472), as JSON.
    fn results_json(js_response: JsValue) -> serde_json::Value {
        let response: serde_json::Value = serde_wasm_bindgen::from_value(js_response).unwrap();
        response["results"].clone()
    }

    /// Build an in-memory index with one stored `body` text field and one
    /// document, ready to commit and search.
    async fn text_index() -> WasmIndex {
        let mut schema = WasmSchema::new();
        schema
            .add_text_field(
                "body".to_string(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .expect("addTextField must succeed");
        let index = WasmIndex::create(Some(schema), None, None, None)
            .await
            .expect("index creation must succeed");
        let doc = serde_wasm_bindgen::to_value(&serde_json::json!({
            "body": "Rust is a systems programming language"
        }))
        .unwrap();
        index
            .put_document("doc1".to_string(), doc)
            .await
            .expect("put_document must succeed");
        index.commit().await.expect("commit must succeed");
        index
    }

    /// Build a genuine JS object (property access, not a `Map`) from a
    /// `serde_json::Value` — matching what a real caller passes from JS.
    /// `serde_wasm_bindgen::to_value` on a JSON object serializes to a JS
    /// `Map` by default, which `serde_wasm_bindgen::from_value` cannot
    /// deserialize into a plain struct the way `parse_highlight_options`
    /// expects; going through `JSON.parse` (as `search_response_to_js` does
    /// for its own output) sidesteps that entirely.
    fn highlight_object(value: serde_json::Value) -> js_sys::Object {
        let json = serde_json::to_string(&value).unwrap();
        js_sys::JSON::parse(&json)
            .unwrap()
            .dyn_into::<js_sys::Object>()
            .expect("highlight options must parse to a JS object")
    }

    /// Issue #2156: a number of 16 or 17 digits came back as its neighbor.
    #[wasm_bindgen_test]
    async fn decimals_come_back_exactly() {
        let prices = [12.968354728526421, 19.070108114860318, -13.953523991325989];
        let index = WasmIndex::create(None, None, None, None)
            .await
            .expect("index creation must succeed");
        for (i, price) in prices.iter().enumerate() {
            let document = js_sys::Object::new();
            js_sys::Reflect::set(&document, &"price".into(), &JsValue::from_f64(*price)).unwrap();
            index
                .put_document(i.to_string(), document.into())
                .await
                .expect("putDocument must succeed");
        }
        index.commit().await.expect("commit must succeed");

        let mut returned = Vec::new();
        for i in 0..prices.len() {
            let documents = index.get_documents(i.to_string()).await.unwrap();
            let document = js_sys::Array::from(&documents).get(0);
            let price = js_sys::Reflect::get(&document, &"price".into()).unwrap();
            returned.push(price.as_f64().unwrap());
        }
        assert_eq!(returned, prices);
    }

    #[wasm_bindgen_test]
    async fn search_with_highlight_returns_fragments_for_the_requested_field() {
        let index = text_index().await;
        let highlight = highlight_object(serde_json::json!({ "fields": ["body"] }));

        let js_results = index
            .search(
                "body:rust".to_string(),
                None,
                None,
                Some(highlight),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .await
            .expect("search must succeed");
        let results: serde_json::Value = results_json(js_results);

        let fragments = results[0]["highlights"]["body"]
            .as_array()
            .expect("body must be highlighted");
        assert!(
            fragments[0].as_str().unwrap().contains("<mark>Rust</mark>"),
            "{results:?}"
        );
    }

    #[wasm_bindgen_test]
    async fn search_without_highlight_leaves_highlights_empty() {
        let index = text_index().await;

        let js_results = index
            .search(
                "body:rust".to_string(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .await
            .expect("search must succeed");
        let results: serde_json::Value = results_json(js_results);

        assert_eq!(results[0]["highlights"], serde_json::json!({}));
    }

    #[wasm_bindgen_test]
    async fn search_term_with_highlight_config_applies_the_tag() {
        let index = text_index().await;
        let highlight = highlight_object(serde_json::json!({
            "fields": ["body"],
            "tag": "em",
        }));

        let js_results = index
            .search_term(
                "body".to_string(),
                "rust".to_string(),
                None,
                None,
                Some(highlight),
            )
            .await
            .expect("searchTerm must succeed");
        let results: serde_json::Value = results_json(js_results);

        let fragment = results[0]["highlights"]["body"][0].as_str().unwrap();
        assert!(fragment.contains("<em>Rust</em>"), "{fragment}");
    }

    // ── Analyzer definitions & TOML schema I/O (Issue #1062) ────────────────

    #[wasm_bindgen_test]
    async fn add_analyzer_definition_enables_ngram_substring_match() {
        let mut schema = WasmSchema::new();
        let definition = highlight_object(serde_json::json!({
            "tokenizer": { "type": "ngram", "min_gram": 3, "max_gram": 3 }
        }));
        schema
            .add_analyzer_definition("ngram3".to_string(), definition)
            .expect("addAnalyzerDefinition must succeed");
        schema
            .add_text_field(
                "title".to_string(),
                None,
                None,
                None,
                None,
                Some("ngram3".to_string()),
                None,
                None,
                None,
                None,
            )
            .expect("addTextField must succeed");
        // Default "standard" analyzer: whole-word tokens only.
        schema
            .add_text_field(
                "plain".to_string(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .expect("addTextField must succeed");

        let index = WasmIndex::create(Some(schema), None, None, None)
            .await
            .expect("index creation must succeed");
        let doc = serde_wasm_bindgen::to_value(&serde_json::json!({
            "title": "hello",
            "plain": "hello"
        }))
        .unwrap();
        index
            .put_document("doc1".to_string(), doc)
            .await
            .expect("put_document must succeed");
        index.commit().await.expect("commit must succeed");

        // "ell" is a substring of "hello", only reachable via 3-grams (hel/ell/llo).
        let title_hits = index
            .search(
                "title:ell".to_string(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .await
            .expect("search must succeed");
        let title_hits: serde_json::Value = results_json(title_hits);
        assert_eq!(title_hits.as_array().unwrap().len(), 1);

        let plain_hits = index
            .search(
                "plain:ell".to_string(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .await
            .expect("search must succeed");
        let plain_hits: serde_json::Value = results_json(plain_hits);
        assert_eq!(plain_hits.as_array().unwrap().len(), 0);
    }

    /// This is the most direct proof that lifting the core's wasm32 gate on
    /// `Schema::from_toml`/`to_toml` (Issue #1062) actually took effect: if
    /// the gate were still present, `WasmSchema::from_toml`/`to_toml`
    /// wouldn't compile at all for this target.
    #[wasm_bindgen_test]
    async fn to_toml_then_from_toml_round_trip_preserves_fields_and_analyzers() {
        let mut schema = WasmSchema::new();
        let definition = highlight_object(serde_json::json!({
            "tokenizer": { "type": "ngram", "min_gram": 3, "max_gram": 3 }
        }));
        schema
            .add_analyzer_definition("ngram3".to_string(), definition)
            .expect("addAnalyzerDefinition must succeed");
        schema
            .add_text_field(
                "title".to_string(),
                None,
                None,
                None,
                None,
                Some("ngram3".to_string()),
                None,
                None,
                None,
                None,
            )
            .expect("addTextField must succeed");

        let toml_str = schema.to_toml().expect("toToml must succeed");
        let restored = WasmSchema::from_toml(toml_str).expect("fromToml must succeed");

        assert_eq!(restored.field_names(), schema.field_names());
        assert_eq!(restored.analyzer_names(), schema.analyzer_names());

        let index = WasmIndex::create(Some(restored), None, None, None)
            .await
            .expect("index creation must succeed");
        let doc = serde_wasm_bindgen::to_value(&serde_json::json!({ "title": "hello" })).unwrap();
        index
            .put_document("doc1".to_string(), doc)
            .await
            .expect("put_document must succeed");
        index.commit().await.expect("commit must succeed");

        let hits = index
            .search(
                "title:ell".to_string(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .await
            .expect("search must succeed");
        let hits: serde_json::Value = results_json(hits);
        assert_eq!(hits.as_array().unwrap().len(), 1);
    }

    #[wasm_bindgen_test]
    fn add_analyzer_definition_requires_a_tokenizer_key() {
        let mut schema = WasmSchema::new();
        let definition = highlight_object(serde_json::json!({}));
        let err = schema
            .add_analyzer_definition("bad".to_string(), definition)
            .expect_err("missing tokenizer must be rejected");
        let message = err.as_string().unwrap();
        assert!(message.contains("tokenizer"), "{message}");
    }

    #[wasm_bindgen_test]
    fn add_analyzer_definition_rejects_unknown_tokenizer_type() {
        let mut schema = WasmSchema::new();
        let definition = highlight_object(serde_json::json!({
            "tokenizer": { "type": "kuromoji" }
        }));
        let err = schema
            .add_analyzer_definition("bad".to_string(), definition)
            .expect_err("unknown tokenizer type must be rejected");
        let message = err.as_string().unwrap();
        assert!(message.contains("tokenizer"), "{message}");
    }

    // ── Names reserved for built-in analyzers (Issue #1310) ─────────────────

    #[wasm_bindgen_test]
    fn add_analyzer_definition_rejects_reserved_names() {
        for name in laurus::analysis::analyzer::registry::RESERVED_ANALYZER_NAMES {
            let mut schema = WasmSchema::new();
            let definition = highlight_object(serde_json::json!({
                "tokenizer": { "type": "whitespace" }
            }));
            let err = schema
                .add_analyzer_definition(name.to_string(), definition)
                .expect_err("a reserved name must be rejected");
            let message = err.as_string().unwrap();
            assert!(
                message.contains(&format!(
                    "Analyzer name '{name}' is reserved for a built-in analyzer"
                )),
                "{message}"
            );
            assert!(schema.analyzer_names().is_empty());
        }
    }

    #[wasm_bindgen_test]
    fn add_analyzer_definition_accepts_japanese_name() {
        let mut schema = WasmSchema::new();
        let definition = highlight_object(serde_json::json!({
            "tokenizer": { "type": "whitespace" }
        }));
        schema
            .add_analyzer_definition("japanese".to_string(), definition)
            .expect("'japanese' is not reserved");
        assert_eq!(schema.analyzer_names(), ["japanese".to_string()]);
    }

    #[wasm_bindgen_test]
    async fn create_rejects_reserved_analyzer_name() {
        let schema = WasmSchema::from_toml(
            r#"
            [analyzers.standard]
            tokenizer = { type = "whitespace" }

            [fields.body.Text]
            analyzer = "standard"
            "#
            .to_string(),
        )
        .expect("fromToml accepts the entry; Index.create rejects it");
        let Err(err) = WasmIndex::create(Some(schema), None, None, None).await else {
            panic!("a reserved analyzer name must be rejected");
        };
        let message = err.as_string().unwrap();
        assert!(
            message.contains("reserved for a built-in analyzer"),
            "{message}"
        );
    }

    #[wasm_bindgen_test]
    async fn create_rejects_reserved_field_name() {
        let schema = WasmSchema::from_toml(
            r#"
            [fields._secret.Text]
            "#
            .to_string(),
        )
        .expect("fromToml accepts the field; Index.create rejects it");
        let Err(err) = WasmIndex::create(Some(schema), None, None, None).await else {
            panic!("a reserved field name must be rejected");
        };
        let message = err.as_string().unwrap();
        assert!(
            message.contains("Field name '_secret' is reserved"),
            "{message}"
        );
    }

    /// Every `add*Field` method rejects a reserved name at call time and
    /// leaves the schema untouched (Issue #1331).
    #[wasm_bindgen_test]
    fn add_field_methods_reject_reserved_field_name() {
        type AddField = fn(&mut WasmSchema, String) -> Result<(), JsValue>;
        let methods: [(&str, AddField); 12] = [
            ("addTextField", |s, n| {
                s.add_text_field(n, None, None, None, None, None, None, None, None, None)
            }),
            ("addIntegerField", |s, n| {
                s.add_integer_field(n, None, None, None, None)
            }),
            ("addFloatField", |s, n| {
                s.add_float_field(n, None, None, None, None)
            }),
            ("addBooleanField", |s, n| {
                s.add_boolean_field(n, None, None, None, None)
            }),
            ("addDatetimeField", |s, n| {
                s.add_datetime_field(n, None, None, None, None)
            }),
            ("addGeoField", |s, n| {
                s.add_geo_field(n, None, None, None, None)
            }),
            ("addGeo3dField", |s, n| {
                s.add_geo3d_field(n, None, None, None, None)
            }),
            ("addBytesField", |s, n| s.add_bytes_field(n, None, None)),
            ("addHnswField", |s, n| {
                s.add_hnsw_field(
                    n, 3.0, None, None, None, None, None, None, None, None, None, None,
                )
            }),
            ("addFlatField", |s, n| {
                s.add_flat_field(n, 3.0, None, None, None, None)
            }),
            ("addIvfField", |s, n| {
                s.add_ivf_field(n, 3.0, None, None, None, None, None, None)
            }),
            ("addMultiVectorField", |s, n| {
                s.add_multi_vector_field(n, 3.0, None, None, None, None)
            }),
        ];
        for (method, add_field) in methods {
            let mut schema = WasmSchema::new();
            let Err(err) = add_field(&mut schema, "_secret".to_string()) else {
                panic!("{method} must reject a reserved field name");
            };
            let message = err.as_string().unwrap();
            assert!(
                message.contains("Field name '_secret' is reserved"),
                "{method}: {message}"
            );
            assert!(schema.field_names().is_empty(), "{method}");
        }
    }

    // ── Late-interaction rescore (Issue #1351) ─────────────────────────────
    //
    // Uses the same corpus as the Rust test
    // (`laurus/tests/late_interaction_rescore_test.rs`): against the query
    // token vectors [[1, 0], [0, 1]] the MaxSim scores are c 1.1, b 1.0,
    // d 0.9, a 0.1, e 0.05 — an order that matches neither the BM25 nor
    // the `vec` ranking — so the binding must rank exactly like the Rust
    // API.

    const EXPECTED: [&str; 5] = ["c", "b", "d", "a", "e"];

    /// `(id, title, vec, tokens)` of each corpus document.
    fn corpus() -> serde_json::Value {
        serde_json::json!([
            ["a", "rust", [1.0, 0.0], [[0.1, 0.0]]],
            ["b", "rust rust", [0.9, 0.1], [[0.5, 0.5], [0.0, 0.2]]],
            ["c", "rust language", [0.5, 0.5], [[0.9, 0.2]]],
            ["d", "rust rust rust", [0.2, 0.8], [[0.3, 0.3], [0.6, 0.0]]],
            ["e", "learning rust today", [0.0, 1.0], [[0.02, 0.03]]]
        ])
    }

    /// A token callback that returns the corpus token vectors of the
    /// document whose id is the text, and the test query for any query.
    /// `wrap` is the returned expression around `out`, so a test can return
    /// the vectors synchronously or as a Promise.
    fn token_callback(wrap: &str) -> js_sys::Function {
        let tokens: serde_json::Map<String, serde_json::Value> = corpus()
            .as_array()
            .unwrap()
            .iter()
            .map(|doc| (doc[0].as_str().unwrap().to_string(), doc[3].clone()))
            .collect();
        js_sys::Function::new_with_args(
            "text, role",
            &format!(
                "const tokens = {}; \
                 const out = role === 'query' ? [[1, 0], [0, 1]] : tokens[text]; \
                 return {wrap};",
                serde_json::Value::Object(tokens)
            ),
        )
    }

    /// A `token_callback` embedder config, with `embed` set when given.
    fn token_callback_config(embed: Option<&js_sys::Function>, dimension: Option<u32>) -> JsValue {
        let config = highlight_object(serde_json::json!({ "type": "token_callback" }));
        if let Some(embed) = embed {
            js_sys::Reflect::set(&config, &JsValue::from_str("embed"), embed).unwrap();
        }
        if let Some(dimension) = dimension {
            js_sys::Reflect::set(&config, &JsValue::from_str("dimension"), &dimension.into())
                .unwrap();
        }
        config.into()
    }

    /// A schema with the corpus fields; `tokens` is embedded by `callback`
    /// when given.
    fn rescore_schema(callback: Option<&js_sys::Function>) -> WasmSchema {
        let mut schema = WasmSchema::new();
        schema
            .add_text_field(
                "title".to_string(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap();
        schema
            .add_flat_field("vec".to_string(), 2.0, None, None, None, None)
            .unwrap();
        if let Some(func) = callback {
            schema
                .add_embedder(
                    "colbert".to_string(),
                    token_callback_config(Some(func), Some(2)),
                )
                .unwrap();
        }
        schema
            .add_multi_vector_field(
                "tokens".to_string(),
                2.0,
                Some("dot_product".to_string()),
                callback.map(|_| "colbert".to_string()),
                None,
                None,
            )
            .unwrap();
        schema
    }

    /// Build the corpus index. With a token callback, the `tokens` values
    /// are the document ids, embedded by the callback; otherwise they are
    /// the token vectors themselves.
    async fn rescore_index(callback: Option<js_sys::Function>) -> WasmIndex {
        let embedded = callback.is_some();
        let index = WasmIndex::create(Some(rescore_schema(callback.as_ref())), None, None, None)
            .await
            .expect("index creation must succeed");
        for doc in corpus().as_array().unwrap() {
            let tokens = if embedded {
                doc[0].clone()
            } else {
                doc[3].clone()
            };
            let value = serde_wasm_bindgen::to_value(&serde_json::json!({
                "title": doc[1], "vec": doc[2], "tokens": tokens
            }))
            .unwrap();
            index
                .put_document(doc[0].as_str().unwrap().to_string(), value)
                .await
                .expect("put_document must succeed");
        }
        index.commit().await.expect("commit must succeed");
        index
    }

    fn ids(js_results: JsValue) -> Vec<String> {
        let results: serde_json::Value = results_json(js_results);
        results
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["id"].as_str().unwrap().to_string())
            .collect()
    }

    fn vectors_rescore() -> js_sys::Object {
        highlight_object(serde_json::json!({
            "field": "tokens",
            "vectors": [[1.0, 0.0], [0.0, 1.0]]
        }))
    }

    #[wasm_bindgen_test]
    async fn search_is_reordered_by_late_interaction() {
        let index = rescore_index(None).await;
        let baseline = index
            .search(
                "title:rust".to_string(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .await
            .unwrap();
        assert_ne!(ids(baseline), EXPECTED);

        let results = index
            .search(
                "title:rust".to_string(),
                None,
                None,
                None,
                Some(vectors_rescore()),
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .await
            .unwrap();
        let results: serde_json::Value = results_json(results);
        let scores: Vec<(String, f64)> = results
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                (
                    r["id"].as_str().unwrap().to_string(),
                    r["score"].as_f64().unwrap(),
                )
            })
            .collect();
        let expected = [("c", 1.1), ("b", 1.0), ("d", 0.9), ("a", 0.1), ("e", 0.05)];
        assert_eq!(scores.len(), expected.len());
        for ((id, score), (expected_id, expected_score)) in scores.iter().zip(expected) {
            assert_eq!(id, expected_id);
            assert!((score - expected_score).abs() < 1e-5, "{scores:?}");
        }
    }

    #[wasm_bindgen_test]
    async fn vector_search_is_reordered_by_late_interaction() {
        let index = rescore_index(None).await;
        let results = index
            .search_vector(
                "vec".to_string(),
                vec![1.0, 0.0],
                None,
                None,
                Some(vectors_rescore()),
                None,
                None,
            )
            .await
            .unwrap();
        assert_eq!(ids(results), EXPECTED);
    }

    #[wasm_bindgen_test]
    async fn token_callback_embeds_documents_and_the_query_text() {
        for wrap in ["out", "Promise.resolve(out)"] {
            let index = rescore_index(Some(token_callback(wrap))).await;
            let rescore = highlight_object(serde_json::json!({
                "field": "tokens",
                "text": "how fast is rust"
            }));
            let results = index
                .search(
                    "title:rust".to_string(),
                    None,
                    None,
                    None,
                    Some(rescore),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .await
                .unwrap();
            assert_eq!(ids(results), EXPECTED, "{wrap}");
        }
    }

    #[wasm_bindgen_test]
    async fn token_callback_dimension_must_match_the_field() {
        let mut schema = WasmSchema::new();
        schema
            .add_embedder(
                "colbert".to_string(),
                token_callback_config(Some(&token_callback("out")), Some(3)),
            )
            .unwrap();
        schema
            .add_multi_vector_field(
                "tokens".to_string(),
                2.0,
                None,
                Some("colbert".to_string()),
                None,
                None,
            )
            .unwrap();
        let Err(err) = WasmIndex::create(Some(schema), None, None, None).await else {
            panic!("a dimension mismatch must be rejected");
        };
        let message = err.as_string().unwrap();
        assert!(
            message.contains("produces 3-dimensional token vectors"),
            "{message}"
        );
    }

    #[wasm_bindgen_test]
    async fn token_callback_must_return_numbers() {
        let callback = js_sys::Function::new_with_args("text, role", "return [[1, 'x']];");
        let index = WasmIndex::create(Some(rescore_schema(Some(&callback))), None, None, None)
            .await
            .unwrap();
        let doc = serde_wasm_bindgen::to_value(&serde_json::json!({ "tokens": "a" })).unwrap();
        let Err(err) = index.put_document("a".to_string(), doc).await else {
            panic!("a non-numeric token vector must be rejected");
        };
        let message = err.as_string().unwrap();
        assert!(
            message.contains("returned a non-number in token vector 0"),
            "{message}"
        );
    }

    #[wasm_bindgen_test]
    fn token_callback_config_is_checked() {
        let embed = token_callback("out");
        let cases = [
            (None, Some(2), "'embed' function"),
            (Some(&embed), None, "positive integer 'dimension'"),
            (Some(&embed), Some(0), "positive integer 'dimension'"),
        ];
        for (embed, dimension, message) in cases {
            let config = token_callback_config(embed, dimension);
            let Err(err) = WasmSchema::new().add_embedder("colbert".to_string(), config) else {
                panic!("an invalid token_callback config must be rejected: {message}");
            };
            let error = err.as_string().unwrap();
            assert!(error.contains(message), "{error}");
        }
    }

    #[wasm_bindgen_test]
    async fn invalid_rescore_is_rejected() {
        let index = rescore_index(None).await;
        let cases = [
            (
                serde_json::json!({ "field": "tokens" }),
                "exactly one of vectors or text",
            ),
            (
                serde_json::json!({ "field": "tokens", "vectors": [[1.0, 0.0]], "text": "x" }),
                "exactly one of vectors or text",
            ),
            (
                serde_json::json!({ "field": "tokens", "vectors": [[1.0, "x"]] }),
                "Invalid rescore options",
            ),
            (
                serde_json::json!({ "field": "tokens", "text": "rust" }),
                "has no token-level embedder",
            ),
            (
                serde_json::json!({ "field": "tokens", "vectors": [[1.0, 0.0]], "windowSize": 0 }),
                "window_size must be between",
            ),
        ];
        for (rescore, message) in cases {
            let Err(err) = index
                .search(
                    "title:rust".to_string(),
                    None,
                    None,
                    None,
                    Some(highlight_object(rescore)),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .await
            else {
                panic!("an invalid rescore must be rejected: {message}");
            };
            let error = err.as_string().unwrap();
            assert!(error.contains(message), "{error}");
        }
    }

    #[wasm_bindgen_test]
    fn add_multi_vector_field_rejects_invalid_options() {
        let cases = [
            (0.0, None, None, None, "dimension must be greater than 0"),
            (
                2.0,
                Some("euclidean"),
                None,
                None,
                "distance must be Cosine or DotProduct",
            ),
            (
                2.0,
                None,
                Some("bogus"),
                None,
                "Unknown multi-vector storage",
            ),
            (
                2.0,
                Some("dot_product"),
                Some("binary"),
                None,
                "requires distance Cosine",
            ),
            (2.0, None, None, Some(0.0), "pool_factor must be at least 1"),
        ];
        for (dimension, distance, storage, pool_factor, message) in cases {
            let mut schema = WasmSchema::new();
            let Err(err) = schema.add_multi_vector_field(
                "tokens".to_string(),
                dimension,
                distance.map(str::to_string),
                None,
                storage.map(str::to_string),
                pool_factor,
            ) else {
                panic!("invalid multi-vector options must be rejected: {message}");
            };
            let error = err.as_string().unwrap();
            assert!(error.contains(message), "{error}");
            assert!(schema.field_names().is_empty());
        }
    }

    #[wasm_bindgen_test]
    fn add_multi_vector_field_accepts_a_pool_factor() {
        let mut schema = WasmSchema::new();
        schema
            .add_multi_vector_field("tokens".to_string(), 2.0, None, None, None, Some(2.0))
            .unwrap_or_else(|err| panic!("pool_factor=2 must be accepted: {err:?}"));
        assert_eq!(schema.field_names(), vec!["tokens".to_string()]);
    }

    #[wasm_bindgen_test]
    fn add_multi_vector_field_accepts_valid_storage() {
        for storage in ["f32", "f16", "int8", "binary"] {
            let mut schema = WasmSchema::new();
            schema
                .add_multi_vector_field(
                    "tokens".to_string(),
                    2.0,
                    None,
                    None,
                    Some(storage.to_string()),
                    None,
                )
                .unwrap_or_else(|err| panic!("storage={storage} must be accepted: {err:?}"));
            assert_eq!(schema.field_names(), vec!["tokens".to_string()]);
        }
    }

    // ── Result grouping (Issue #1297) ──────────────────────────────────────
    //
    // Uses the corpus of `laurus-server/tests/grpc_group_by_test.rs`: three
    // documents added as chunks sharing their `_id`, with Flat vectors so the
    // vector ranking against [1, 0] — and with it the groups — is exact.

    /// `(id, title, vec)` of each chunk.
    const GROUP_CHUNKS: [(&str, &str, [f64; 2]); 6] = [
        ("a", "rust rust rust guide", [1.0, 0.0]),
        ("a", "rust rust intro", [0.9, 0.1]),
        ("a", "rust appendix notes", [0.3, 0.7]),
        ("b", "rust rust book chapter", [0.8, 0.2]),
        ("b", "rust history of programming", [0.2, 0.8]),
        ("c", "rust", [0.6, 0.4]),
    ];

    /// Each group as `(id, titles of its hits, best first)` with groupSize 2.
    const GROUP_EXPECTED: [(&str, &[&str]); 3] = [
        ("a", &["rust rust rust guide", "rust rust intro"]),
        (
            "b",
            &["rust rust book chapter", "rust history of programming"],
        ),
        ("c", &["rust"]),
    ];

    async fn group_index() -> WasmIndex {
        let index = WasmIndex::create(Some(rescore_schema(None)), None, None, None)
            .await
            .expect("index creation must succeed");
        for (id, title, vec) in GROUP_CHUNKS {
            let value = serde_wasm_bindgen::to_value(&serde_json::json!({
                "title": title, "vec": vec
            }))
            .unwrap();
            index
                .add_document(id.to_string(), value)
                .await
                .expect("add_document must succeed");
        }
        index.commit().await.expect("commit must succeed");
        index
    }

    async fn search_vector_grouped(
        index: &WasmIndex,
        group_by: Option<serde_json::Value>,
    ) -> JsValue {
        index
            .search_vector(
                "vec".to_string(),
                vec![1.0, 0.0],
                None,
                None,
                None,
                group_by.map(highlight_object),
                None,
            )
            .await
            .unwrap()
    }

    /// The groups as `(id, titles of its hits)`, after checking that every
    /// hit carries its group's key and only the leader has inner hits.
    fn groups(js_results: JsValue) -> Vec<(String, Vec<String>)> {
        let results: serde_json::Value = results_json(js_results);
        results
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                assert_eq!(r["groupKey"], r["id"]);
                let inner_hits = r["innerHits"].as_array().unwrap();
                for hit in inner_hits {
                    assert_eq!(hit["groupKey"], r["groupKey"]);
                    assert_eq!(hit["innerHits"], serde_json::json!([]));
                }
                let titles = std::iter::once(r)
                    .chain(inner_hits)
                    .map(|h| h["document"]["title"].as_str().unwrap().to_string())
                    .collect();
                (r["id"].as_str().unwrap().to_string(), titles)
            })
            .collect()
    }

    fn expected_groups() -> Vec<(String, Vec<String>)> {
        GROUP_EXPECTED
            .iter()
            .map(|(id, titles)| {
                (
                    id.to_string(),
                    titles.iter().map(|t| t.to_string()).collect(),
                )
            })
            .collect()
    }

    #[wasm_bindgen_test]
    async fn vector_search_groups_chunks_by_id() {
        let index = group_index().await;
        let results = search_vector_grouped(
            &index,
            Some(serde_json::json!({ "field": "_id", "groupSize": 2 })),
        )
        .await;
        assert_eq!(groups(results), expected_groups());

        let one_each =
            search_vector_grouped(&index, Some(serde_json::json!({ "field": "_id" }))).await;
        let one_each = groups(one_each);
        assert_eq!(
            one_each
                .iter()
                .map(|(id, _)| id.as_str())
                .collect::<Vec<_>>(),
            ["a", "b", "c"]
        );
        assert!(one_each.iter().all(|(_, titles)| titles.len() == 1));
    }

    #[wasm_bindgen_test]
    async fn dsl_search_groups_chunks_by_id() {
        let index = group_index().await;
        let results = index
            .search(
                "title:rust".to_string(),
                None,
                None,
                None,
                None,
                Some(highlight_object(
                    serde_json::json!({ "field": "_id", "groupSize": 2 }),
                )),
                None,
                None,
                None,
                None,
                None,
            )
            .await
            .unwrap();
        // BM25 decides the order here; check the groups' shape and sizes.
        let mut sizes: Vec<(String, usize)> = groups(results)
            .into_iter()
            .map(|(id, titles)| (id, titles.len()))
            .collect();
        sizes.sort();
        assert_eq!(
            sizes,
            [
                ("a".to_string(), 2),
                ("b".to_string(), 2),
                ("c".to_string(), 1)
            ]
        );
    }

    #[wasm_bindgen_test]
    async fn ungrouped_results_have_no_group() {
        let index = group_index().await;
        let results: serde_json::Value = results_json(search_vector_grouped(&index, None).await);
        let results = results.as_array().unwrap();
        assert_eq!(results.len(), GROUP_CHUNKS.len());
        for r in results {
            assert_eq!(r["groupKey"], serde_json::Value::Null);
            assert_eq!(r["innerHits"], serde_json::json!([]));
        }
    }

    #[wasm_bindgen_test]
    async fn invalid_group_by_is_rejected() {
        let index = group_index().await;
        let cases = [
            (
                serde_json::json!({ "groupSize": 2 }),
                "Invalid groupBy options",
            ),
            (serde_json::json!({ "field": "missing" }), "group_by"),
            (serde_json::json!({ "field": "vec" }), "group_by"),
            (
                serde_json::json!({ "field": "_id", "groupSize": 0 }),
                "group_by",
            ),
        ];
        for (group_by, message) in cases {
            let Err(err) = index
                .search_vector(
                    "vec".to_string(),
                    vec![1.0, 0.0],
                    None,
                    None,
                    None,
                    Some(highlight_object(group_by)),
                    None,
                )
                .await
            else {
                panic!("an invalid groupBy must be rejected: {message}");
            };
            let error = err.as_string().unwrap();
            assert!(error.contains(message), "{error}");
        }
    }

    // ── Fusion (Issue #1554) ───────────────────────────────────────────────
    //
    // `HYBRID` has a lexical and a vector clause: every corpus title has
    // `rust`, and the callback embeds the query text as [1, 0]. The expected
    // fused scores are computed from the rankings of a lexical-only and a
    // vector-only search of the same index, so the tests do not depend on
    // the BM25 scores.

    const HYBRID: &str = "title:rust vec:\"q\"";

    /// The corpus with its `vec` values, in a `vec` field whose callback
    /// embedder embeds any query text as [1, 0].
    async fn fusion_index() -> WasmIndex {
        let mut schema = WasmSchema::new();
        schema
            .add_text_field(
                "title".to_string(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap();
        let config = highlight_object(serde_json::json!({ "type": "callback" }));
        let embed = js_sys::Function::new_with_args("text", "return Promise.resolve([1, 0]);");
        js_sys::Reflect::set(&config, &JsValue::from_str("embed"), &embed).unwrap();
        schema
            .add_embedder("query".to_string(), config.into())
            .unwrap();
        schema
            .add_flat_field(
                "vec".to_string(),
                2.0,
                None,
                Some("query".to_string()),
                None,
                None,
            )
            .unwrap();
        let index = WasmIndex::create(Some(schema), None, None, None)
            .await
            .expect("index creation must succeed");
        for doc in corpus().as_array().unwrap() {
            let value = serde_wasm_bindgen::to_value(
                &serde_json::json!({ "title": doc[1], "vec": doc[2] }),
            )
            .unwrap();
            index
                .put_document(doc[0].as_str().unwrap().to_string(), value)
                .await
                .expect("put_document must succeed");
        }
        index.commit().await.expect("commit must succeed");
        index
    }

    /// `(id, score)` of each result, in ranking order.
    fn id_scores(js_results: JsValue) -> Vec<(String, f64)> {
        let results: serde_json::Value = results_json(js_results);
        results
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                (
                    r["id"].as_str().unwrap().to_string(),
                    r["score"].as_f64().unwrap(),
                )
            })
            .collect()
    }

    /// Search `HYBRID` with `fusion`, or return the error message.
    async fn search_hybrid(
        index: &WasmIndex,
        fusion: Option<serde_json::Value>,
    ) -> Result<Vec<(String, f64)>, String> {
        index
            .search(
                HYBRID.to_string(),
                None,
                None,
                None,
                None,
                None,
                fusion.map(highlight_object),
                None,
                None,
                None,
                None,
            )
            .await
            .map(id_scores)
            .map_err(|err| err.as_string().unwrap_or_default())
    }

    /// The RRF scores of the two rankings with `k`, by id.
    fn rrf_scores(
        lexical: &[(String, f64)],
        vector: &[(String, f64)],
        k: f64,
    ) -> Vec<(String, f64)> {
        let mut scores = std::collections::BTreeMap::<String, f64>::new();
        for ranking in [lexical, vector] {
            for (rank, (id, _)) in ranking.iter().enumerate() {
                *scores.entry(id.clone()).or_default() += 1.0 / (k + rank as f64 + 1.0);
            }
        }
        scores.into_iter().collect()
    }

    /// Whether `a` and `b` hold the same ids, each with a score within 1e-5,
    /// in any order.
    fn same_scores(a: &[(String, f64)], b: &[(String, f64)]) -> bool {
        let by_id = |results: &[(String, f64)]| {
            let mut results = results.to_vec();
            results.sort_by(|x, y| x.0.cmp(&y.0));
            results
        };
        let (a, b) = (by_id(a), by_id(b));
        a.len() == b.len()
            && a.iter()
                .zip(&b)
                .all(|((id_a, a), (id_b, b))| id_a == id_b && (a - b).abs() < 1e-5)
    }

    #[wasm_bindgen_test]
    async fn search_fuses_hybrid_results_with_the_given_fusion() {
        let index = fusion_index().await;
        let lexical = id_scores(
            index
                .search(
                    "title:rust".to_string(),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .await
                .unwrap(),
        );
        let vector = id_scores(
            index
                .search_vector(
                    "vec".to_string(),
                    vec![1.0, 0.0],
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .await
                .unwrap(),
        );
        assert_eq!(lexical.len(), 5, "{lexical:?}");
        assert_eq!(vector.len(), 5, "{vector:?}");

        // The vector scores, min-max normalized: what WeightedSum with the
        // weights (0, 1) gives, in the vector-only order.
        let (min, max) = (vector[4].1, vector[0].1);
        let normalized: Vec<(String, f64)> = vector
            .iter()
            .map(|(id, score)| (id.clone(), (score - min) / (max - min)))
            .collect();
        let half = search_hybrid(
            &index,
            Some(
                serde_json::json!({ "weightedSum": { "lexicalWeight": 0.5, "vectorWeight": 0.5 } }),
            ),
        )
        .await;

        let cases = [
            ("no fusion", None, rrf_scores(&lexical, &vector, 60.0)),
            (
                "rrf {}",
                Some(serde_json::json!({ "rrf": {} })),
                rrf_scores(&lexical, &vector, 60.0),
            ),
            (
                "rrf k 60",
                Some(serde_json::json!({ "rrf": { "k": 60 } })),
                rrf_scores(&lexical, &vector, 60.0),
            ),
            (
                "rrf k 0",
                Some(serde_json::json!({ "rrf": { "k": 0 } })),
                rrf_scores(&lexical, &vector, 0.0),
            ),
            (
                "weightedSum (0, 1)",
                Some(
                    serde_json::json!({ "weightedSum": { "lexicalWeight": 0, "vectorWeight": 1 } }),
                ),
                normalized.clone(),
            ),
            (
                "weightedSum {}",
                Some(serde_json::json!({ "weightedSum": {} })),
                half.clone().unwrap_or_default(),
            ),
        ];
        let mut mismatches = Vec::new();
        for (name, fusion, expected) in cases {
            match search_hybrid(&index, fusion).await {
                Ok(results) if same_scores(&results, &expected) => {}
                result => mismatches.push(format!("{name}: {result:?}, expected {expected:?}")),
            }
        }
        // The weights (0, 1) rank as the vector-only search, and the default
        // weights differ from them.
        let vector_only = search_hybrid(
            &index,
            Some(serde_json::json!({ "weightedSum": { "lexicalWeight": 0, "vectorWeight": 1 } })),
        )
        .await;
        let order = |results: &[(String, f64)]| -> Vec<String> {
            results.iter().map(|(id, _)| id.clone()).collect()
        };
        if vector_only.as_deref().map(order) != Ok(order(&normalized)) {
            mismatches.push(format!(
                "weightedSum (0, 1) order: {vector_only:?}, expected {normalized:?}"
            ));
        }
        match &half {
            Ok(half) if !same_scores(half, &normalized) => {}
            half => mismatches.push(format!(
                "weightedSum (0.5, 0.5) must differ from (0, 1): {half:?}"
            )),
        }
        assert!(mismatches.is_empty(), "{mismatches:#?}");
    }

    #[wasm_bindgen_test]
    async fn invalid_fusion_is_rejected() {
        let index = fusion_index().await;
        let exactly_one = "Invalid fusion options: set exactly one of rrf or weightedSum";
        let bad_k = "fusion: rrf: k must be finite and at least 0";
        let nan_k = highlight_object(serde_json::json!({}));
        js_sys::Reflect::set(
            &nan_k,
            &JsValue::from_str("rrf"),
            &object_with(serde_json::json!({}), "k", f64::NAN),
        )
        .unwrap();
        let json = |value: serde_json::Value| highlight_object(value);
        let cases = [
            ("{}", HYBRID, json(serde_json::json!({})), exactly_one),
            (
                "both",
                HYBRID,
                json(serde_json::json!({ "rrf": {}, "weightedSum": {} })),
                exactly_one,
            ),
            (
                "both null",
                HYBRID,
                json(serde_json::json!({ "rrf": null, "weightedSum": null })),
                exactly_one,
            ),
            (
                "k a string",
                HYBRID,
                json(serde_json::json!({ "rrf": { "k": "60" } })),
                "Invalid fusion options: Error: invalid type: string",
            ),
            (
                "k -1",
                HYBRID,
                json(serde_json::json!({ "rrf": { "k": -1 } })),
                bad_k,
            ),
            ("k NaN", HYBRID, nan_k, bad_k),
            (
                "lexicalWeight 1.5",
                HYBRID,
                json(serde_json::json!({ "weightedSum": { "lexicalWeight": 1.5 } })),
                "fusion: weighted_sum: lexical_weight must be between 0 and 1, got 1.5",
            ),
            (
                "weights 0",
                HYBRID,
                json(
                    serde_json::json!({ "weightedSum": { "lexicalWeight": 0, "vectorWeight": 0 } }),
                ),
                "fusion: weighted_sum: lexical_weight or vector_weight must be greater than 0",
            ),
            (
                "k -1, lexical only",
                "title:rust",
                json(serde_json::json!({ "rrf": { "k": -1 } })),
                bad_k,
            ),
        ];
        let mut mismatches = Vec::new();
        for (name, query, fusion, message) in cases {
            match index
                .search(
                    query.to_string(),
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some(fusion),
                    None,
                    None,
                    None,
                    None,
                )
                .await
            {
                Err(err) if err.as_string().is_some_and(|e| e.contains(message)) => {}
                Err(err) => mismatches.push(format!("{name}: {err:?}, expected {message}")),
                Ok(_) => mismatches.push(format!("{name}: accepted, expected {message}")),
            }
        }
        assert!(mismatches.is_empty(), "{mismatches:#?}");
    }

    // ── Integer parameters (Issue #1612) ───────────────────────────────────
    //
    // A `u32` parameter kept only the low 32 bits of the number (the glue's
    // `(value) >>> 0` for an optional one, WebAssembly's `ToInt32` for a
    // required one): `-1` became 4294967295, `1.5` became 1, 4294967296
    // became 0, and `NaN` and the infinities became 0. Each test passes
    // every value of `BAD` to each parameter, collects the calls that did
    // not fail with the expected message, and asserts once.

    use crate::cache_limits::WasmQueryCacheLimits;
    use crate::commit::WasmCommitPolicy;
    use crate::convert::unsigned_param_testing::{BAD, check};
    use crate::wal::WasmWalSyncPolicy;

    /// A JS object built from `value` with `key` set to `number`, which
    /// may be `NaN` or an infinity (a `serde_json::Value` cannot hold one).
    fn object_with(value: serde_json::Value, key: &str, number: f64) -> js_sys::Object {
        let object = highlight_object(value);
        js_sys::Reflect::set(&object, &JsValue::from_str(key), &JsValue::from_f64(number)).unwrap();
        object
    }

    #[wasm_bindgen_test]
    fn schema_integer_parameters_reject_a_value_that_is_not_an_integer() {
        type Call = fn(&mut WasmSchema, f64) -> Result<(), JsValue>;
        let cases: [(&str, &str, Call); 12] = [
            ("Schema.addTextField", "positionIncrementGap", |s, v| {
                s.add_text_field(
                    "v".into(),
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some(true),
                    Some(v),
                    None,
                    None,
                )
            }),
            ("Schema.addHnswField", "dimension", |s, v| {
                s.add_hnsw_field(
                    "v".into(),
                    v,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            }),
            ("Schema.addHnswField", "m", |s, v| {
                s.add_hnsw_field(
                    "v".into(),
                    8.0,
                    None,
                    Some(v),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            }),
            ("Schema.addHnswField", "efConstruction", |s, v| {
                s.add_hnsw_field(
                    "v".into(),
                    8.0,
                    None,
                    None,
                    Some(v),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            }),
            ("Schema.addHnswField", "defaultEfSearch", |s, v| {
                s.add_hnsw_field(
                    "v".into(),
                    8.0,
                    None,
                    None,
                    None,
                    Some(v),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            }),
            ("Schema.addHnswField", "subvectorCount", |s, v| {
                s.add_hnsw_field(
                    "v".into(),
                    8.0,
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some("product_quantization".into()),
                    Some(v),
                    None,
                    None,
                    None,
                )
            }),
            ("Schema.addFlatField", "dimension", |s, v| {
                s.add_flat_field("v".into(), v, None, None, None, None)
            }),
            ("Schema.addIvfField", "dimension", |s, v| {
                s.add_ivf_field("v".into(), v, None, None, None, None, None, None)
            }),
            ("Schema.addIvfField", "nClusters", |s, v| {
                s.add_ivf_field("v".into(), 8.0, None, Some(v), None, None, None, None)
            }),
            ("Schema.addIvfField", "nProbe", |s, v| {
                s.add_ivf_field("v".into(), 8.0, None, None, Some(v), None, None, None)
            }),
            ("Schema.addMultiVectorField", "dimension", |s, v| {
                s.add_multi_vector_field("v".into(), v, None, None, None, None)
            }),
            ("Schema.addMultiVectorField", "poolFactor", |s, v| {
                s.add_multi_vector_field("v".into(), 8.0, None, None, None, Some(v))
            }),
        ];
        let mut mismatches = Vec::new();
        for (context, name, call) in cases {
            for case in BAD {
                let result = call(&mut WasmSchema::new(), case.0);
                check(&mut mismatches, context, name, case, result);
            }
        }
        assert!(mismatches.is_empty(), "{mismatches:#?}");
    }

    #[wasm_bindgen_test]
    async fn search_integer_parameters_reject_a_value_that_is_not_an_integer() {
        let index = group_index().await;
        let n = String::from;
        let vec = || vec![1.0, 0.0];
        let mut m = Vec::new();
        for case in BAD {
            let v = case.0;
            let result = index
                .search(
                    n("title:rust"),
                    Some(v),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .await;
            check(&mut m, "Index.search", "limit", case, result);
            let result = index
                .search(
                    n("title:rust"),
                    Some(10.0),
                    Some(v),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .await;
            check(&mut m, "Index.search", "offset", case, result);
            let result = index
                .search_term(n("title"), n("rust"), Some(v), None, None)
                .await;
            check(&mut m, "Index.searchTerm", "limit", case, result);
            let result = index
                .search_term(n("title"), n("rust"), Some(10.0), Some(v), None)
                .await;
            check(&mut m, "Index.searchTerm", "offset", case, result);
            let result = index
                .search_date_time_range(n("title"), None, None, Some(v), None, None)
                .await;
            check(&mut m, "Index.searchDateTimeRange", "limit", case, result);
            let result = index
                .search_date_time_range(n("title"), None, None, Some(10.0), Some(v), None)
                .await;
            check(&mut m, "Index.searchDateTimeRange", "offset", case, result);
            let result = index
                .search_geo3d_distance(n("p"), 0.0, 0.0, 0.0, 1.0, Some(v), None)
                .await;
            check(&mut m, "Index.searchGeo3dDistance", "limit", case, result);
            let result = index
                .search_geo3d_distance(n("p"), 0.0, 0.0, 0.0, 1.0, Some(10.0), Some(v))
                .await;
            check(&mut m, "Index.searchGeo3dDistance", "offset", case, result);
            let result = index
                .search_geo3d_bounding_box(n("p"), 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, Some(v), None)
                .await;
            check(
                &mut m,
                "Index.searchGeo3dBoundingBox",
                "limit",
                case,
                result,
            );
            let result = index
                .search_geo3d_bounding_box(
                    n("p"),
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    1.0,
                    Some(10.0),
                    Some(v),
                )
                .await;
            check(
                &mut m,
                "Index.searchGeo3dBoundingBox",
                "offset",
                case,
                result,
            );
            let result = index
                .search_geo3d_nearest(n("p"), 0.0, 0.0, 0.0, v, None, None, None)
                .await;
            check(&mut m, "Index.searchGeo3dNearest", "k", case, result);
            let result = index
                .search_geo3d_nearest(n("p"), 0.0, 0.0, 0.0, 1.0, Some(v), None, None)
                .await;
            check(&mut m, "Index.searchGeo3dNearest", "limit", case, result);
            let result = index
                .search_geo3d_nearest(n("p"), 0.0, 0.0, 0.0, 1.0, Some(10.0), Some(v), None)
                .await;
            check(&mut m, "Index.searchGeo3dNearest", "offset", case, result);
            let result = index
                .search_geo_nearest(n("g"), 0.0, 0.0, v, None, None, None)
                .await;
            check(&mut m, "Index.searchGeoNearest", "k", case, result);
            let result = index
                .search_geo_nearest(n("g"), 0.0, 0.0, 1.0, Some(v), None, None)
                .await;
            check(&mut m, "Index.searchGeoNearest", "limit", case, result);
            let result = index
                .search_geo_nearest(n("g"), 0.0, 0.0, 1.0, Some(10.0), Some(v), None)
                .await;
            check(&mut m, "Index.searchGeoNearest", "offset", case, result);
            let triangle = || {
                plain(serde_json::json!([
                    { "lat": 0.0, "lon": 0.0 },
                    { "lat": 0.0, "lon": 1.0 },
                    { "lat": 1.0, "lon": 1.0 }
                ]))
            };
            let segment = || {
                plain(serde_json::json!([
                    { "x": 0.0, "y": 0.0, "z": 0.0 },
                    { "x": 1.0, "y": 0.0, "z": 0.0 }
                ]))
            };
            let result = index
                .search_geo_polygon(n("g"), triangle(), None, Some(v), None)
                .await;
            check(&mut m, "Index.searchGeoPolygon", "limit", case, result);
            let result = index
                .search_geo_polygon(n("g"), triangle(), None, Some(10.0), Some(v))
                .await;
            check(&mut m, "Index.searchGeoPolygon", "offset", case, result);
            let result = index
                .search_geo_polyline(n("g"), triangle(), 1.0, Some(v), None)
                .await;
            check(&mut m, "Index.searchGeoPolyline", "limit", case, result);
            let result = index
                .search_geo_polyline(n("g"), triangle(), 1.0, Some(10.0), Some(v))
                .await;
            check(&mut m, "Index.searchGeoPolyline", "offset", case, result);
            let result = index
                .search_geo3d_polyline(n("p"), segment(), 1.0, Some(v), None)
                .await;
            check(&mut m, "Index.searchGeo3dPolyline", "limit", case, result);
            let result = index
                .search_geo3d_polyline(n("p"), segment(), 1.0, Some(10.0), Some(v))
                .await;
            check(&mut m, "Index.searchGeo3dPolyline", "offset", case, result);
            let triangle_3d = || {
                plain(serde_json::json!([
                    { "x": 6371000.0, "y": 0.0, "z": 0.0 },
                    { "x": 6371000.0, "y": 100000.0, "z": 0.0 },
                    { "x": 6371000.0, "y": 0.0, "z": 100000.0 }
                ]))
            };
            let result = index
                .search_geo3d_polygon(n("p"), triangle_3d(), None, Some(v), None)
                .await;
            check(&mut m, "Index.searchGeo3dPolygon", "limit", case, result);
            let result = index
                .search_geo3d_polygon(n("p"), triangle_3d(), None, Some(10.0), Some(v))
                .await;
            check(&mut m, "Index.searchGeo3dPolygon", "offset", case, result);
            let result = index
                .search_vector(n("vec"), vec(), Some(v), None, None, None, None)
                .await;
            check(&mut m, "Index.searchVector", "limit", case, result);
            let result = index
                .search_vector(n("vec"), vec(), Some(10.0), Some(v), None, None, None)
                .await;
            check(&mut m, "Index.searchVector", "offset", case, result);
            let result = index
                .search_vector_text(n("vec"), n("rust"), Some(v), None, None, None, None)
                .await;
            check(&mut m, "Index.searchVectorText", "limit", case, result);
            let result = index
                .search_vector_text(n("vec"), n("rust"), Some(10.0), Some(v), None, None, None)
                .await;
            check(&mut m, "Index.searchVectorText", "offset", case, result);
        }
        assert!(m.is_empty(), "{m:#?}");
    }

    #[wasm_bindgen_test]
    async fn option_integers_reject_a_value_that_is_not_an_integer() {
        let index = group_index().await;
        let n = String::from;
        let highlight = || serde_json::json!({ "fields": ["title"] });
        let rescore = || serde_json::json!({ "field": "tokens", "vectors": [[1.0, 0.0]] });
        let group_by = || serde_json::json!({ "field": "_id" });
        let mut m = Vec::new();
        for case in BAD {
            let v = case.0;
            let options = object_with(highlight(), "fragmentSize", v);
            let result = index
                .search(
                    n("title:rust"),
                    None,
                    None,
                    Some(options),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .await;
            check(
                &mut m,
                "Index.search",
                "highlight.fragmentSize",
                case,
                result,
            );
            let options = object_with(highlight(), "maxFragments", v);
            let result = index
                .search(
                    n("title:rust"),
                    None,
                    None,
                    Some(options),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .await;
            check(
                &mut m,
                "Index.search",
                "highlight.maxFragments",
                case,
                result,
            );
            let options = object_with(rescore(), "windowSize", v);
            let result = index
                .search(
                    n("title:rust"),
                    None,
                    None,
                    None,
                    Some(options),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .await;
            check(&mut m, "Index.search", "rescore.windowSize", case, result);
            let options = object_with(group_by(), "groupSize", v);
            let result = index
                .search(
                    n("title:rust"),
                    None,
                    None,
                    None,
                    None,
                    Some(options),
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .await;
            check(&mut m, "Index.search", "groupBy.groupSize", case, result);
        }

        // The message names the method the options were passed to.
        let case = BAD[0];
        let options = object_with(highlight(), "maxFragments", case.0);
        let result = index
            .search_term(n("title"), n("rust"), None, None, Some(options))
            .await;
        check(
            &mut m,
            "Index.searchTerm",
            "highlight.maxFragments",
            case,
            result,
        );
        let options = object_with(highlight(), "fragmentSize", case.0);
        let result = index
            .search_date_time_range(n("title"), None, None, None, None, Some(options))
            .await;
        check(
            &mut m,
            "Index.searchDateTimeRange",
            "highlight.fragmentSize",
            case,
            result,
        );
        let options = object_with(group_by(), "groupSize", case.0);
        let result = index
            .search_vector(
                n("vec"),
                vec![1.0, 0.0],
                None,
                None,
                None,
                Some(options),
                None,
            )
            .await;
        check(
            &mut m,
            "Index.searchVector",
            "groupBy.groupSize",
            case,
            result,
        );
        let options = object_with(rescore(), "windowSize", case.0);
        let result = index
            .search_vector_text(n("vec"), n("rust"), None, None, Some(options), None, None)
            .await;
        check(
            &mut m,
            "Index.searchVectorText",
            "rescore.windowSize",
            case,
            result,
        );
        assert!(m.is_empty(), "{m:#?}");
    }

    #[wasm_bindgen_test]
    fn policy_integer_parameters_reject_a_value_that_is_not_an_integer() {
        let mut m = Vec::new();
        for case in BAD {
            let v = case.0;
            let result = WasmCommitPolicy::every_docs(v);
            check(&mut m, "CommitPolicy.everyDocs", "n", case, result);
            let result = WasmCommitPolicy::interval_ms(v);
            check(&mut m, "CommitPolicy.intervalMs", "ms", case, result);
            let result = WasmWalSyncPolicy::group(Some(v), None, None);
            check(&mut m, "WalSyncPolicy.group", "maxRecords", case, result);
            let result = WasmWalSyncPolicy::group(None, Some(v), None);
            check(&mut m, "WalSyncPolicy.group", "maxBytes", case, result);
            let result = WasmQueryCacheLimits::new(Some(v), None);
            check(&mut m, "QueryCacheLimits", "maxCacheMemory", case, result);
            let result = WasmQueryCacheLimits::new(None, Some(v));
            check(
                &mut m,
                "QueryCacheLimits",
                "maxFilterCacheMemory",
                case,
                result,
            );
        }
        assert!(m.is_empty(), "{m:#?}");
    }

    /// Issue #2105: an omitted limit keeps its default, and the engine gets
    /// the limits passed to `Index.create`. (`Index.open` needs OPFS, which
    /// Node.js does not have.)
    #[wasm_bindgen_test]
    async fn an_index_takes_the_query_cache_limits() {
        const MIB: usize = 1024 * 1024;
        let new = |cache: Option<f64>, filter: Option<f64>| {
            WasmQueryCacheLimits::new(cache, filter).unwrap()
        };
        for (limits, cache, filter) in [
            (None, 512 * MIB, 128 * MIB),
            (Some(new(None, None)), 512 * MIB, 128 * MIB),
            (Some(new(Some(65536.0), None)), 65536, 128 * MIB),
            (Some(new(None, Some(0.0))), 512 * MIB, 0),
            (Some(new(Some(0.0), Some(7.0))), 0, 7),
        ] {
            if let Some(limits) = limits {
                assert_eq!(limits.max_cache_memory(), cache as f64);
                assert_eq!(limits.max_filter_cache_memory(), filter as f64);
            }
            let index = WasmIndex::create(None, None, None, limits).await.unwrap();
            let engine = index.engine.query_cache_limits();
            assert_eq!(engine.max_cache_memory, cache);
            assert_eq!(engine.max_filter_cache_memory, filter);
        }
    }

    /// An integer from 0 to 4294967295 behaves as before: `-0` is 0, the
    /// largest value is kept, and `limit` takes every hit or none.
    #[wasm_bindgen_test]
    async fn integer_parameters_accept_an_integer_from_0_to_u32_max() {
        let dimension = |value: f64| {
            let mut schema = WasmSchema::new();
            schema
                .add_flat_field("v".to_string(), value, None, None, None, None)
                .unwrap();
            schema.to_toml().unwrap()
        };
        assert!(dimension(4_294_967_295.0).contains("dimension = 4294967295\n"));
        assert!(dimension(-0.0).contains("dimension = 0\n"));

        let index = group_index().await;
        let search = |limit: Option<f64>| {
            index.search(
                "title:rust".to_string(),
                limit,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        };
        let default = ids(search(None).await.unwrap());
        assert!(!default.is_empty());
        assert_eq!(ids(search(Some(4_294_967_295.0)).await.unwrap()), default);
        assert!(ids(search(Some(0.0)).await.unwrap()).is_empty());
        assert!(WasmCommitPolicy::every_docs(0.0).is_ok());
        assert!(WasmWalSyncPolicy::group(Some(4_294_967_295.0), Some(0.0), None).is_ok());
    }

    // ── Total hits (Issue #1472) ────────────────────────────────────────────

    /// An index where five documents match `body:rust` and one matches
    /// `body:python`.
    async fn total_hits_index() -> WasmIndex {
        let mut schema = WasmSchema::new();
        schema
            .add_text_field(
                "body".to_string(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .expect("addTextField must succeed");
        let index = WasmIndex::create(Some(schema), None, None, None)
            .await
            .expect("index creation must succeed");
        let bodies = (0..5)
            .map(|i| (format!("rust{i}"), format!("rust {i}")))
            .chain([("python".to_string(), "python".to_string())]);
        for (id, body) in bodies {
            let doc = serde_wasm_bindgen::to_value(&serde_json::json!({ "body": body })).unwrap();
            index
                .put_document(id, doc)
                .await
                .expect("put_document must succeed");
        }
        index.commit().await.expect("commit must succeed");
        index
    }

    /// The whole response `{ results, totalHits }` of a search, as JSON.
    fn response_json(js_response: JsValue) -> serde_json::Value {
        serde_wasm_bindgen::from_value(js_response).unwrap()
    }

    /// `body:rust`, a page of two, with `trackTotalHits`.
    async fn search_counting(
        index: &WasmIndex,
        track: Option<JsValue>,
    ) -> Result<JsValue, JsValue> {
        index
            .search(
                "body:rust".to_string(),
                Some(2.0),
                None,
                None,
                None,
                None,
                None,
                track,
                None,
                None,
                None,
            )
            .await
    }

    #[wasm_bindgen_test]
    async fn search_counts_the_matches_as_asked() {
        let index = total_hits_index().await;
        for (track, expected) in [
            (
                JsValue::from_f64(1000.0),
                serde_json::json!({ "value": 5, "relation": "eq" }),
            ),
            (
                JsValue::from_f64(3.0),
                serde_json::json!({ "value": 3, "relation": "gte" }),
            ),
            (
                JsValue::TRUE,
                serde_json::json!({ "value": 5, "relation": "eq" }),
            ),
        ] {
            let response = response_json(search_counting(&index, Some(track)).await.unwrap());
            assert_eq!(response["results"].as_array().unwrap().len(), 2);
            assert_eq!(response["totalHits"], expected);
        }
    }

    #[wasm_bindgen_test]
    async fn search_counts_nothing_unless_asked() {
        let index = total_hits_index().await;
        for track in [
            None,
            Some(JsValue::FALSE),
            Some(JsValue::NULL),
            Some(JsValue::UNDEFINED),
        ] {
            let response = response_json(search_counting(&index, track).await.unwrap());
            assert_eq!(response["results"].as_array().unwrap().len(), 2);
            assert!(response.get("totalHits").is_none(), "{response}");
        }
    }

    #[wasm_bindgen_test]
    async fn search_rejects_zero_through_the_engine() {
        let index = total_hits_index().await;
        let error = search_counting(&index, Some(JsValue::from_f64(0.0)))
            .await
            .unwrap_err();
        let message = error.as_string().unwrap();
        assert!(
            message.contains("track_total_hits must count at least 1 match"),
            "{message}"
        );
    }

    #[wasm_bindgen_test]
    async fn search_rejects_another_track_total_hits() {
        let index = total_hits_index().await;
        let prefix = "Index.search: trackTotalHits must be true, false or an integer from 0 to \
                      4294967295, got ";
        for (value, shown) in [
            (JsValue::from_str("1000"), "\"1000\""),
            (JsValue::from_f64(1.5), "1.5"),
            (JsValue::from_f64(-1.0), "-1"),
            (JsValue::from_f64(4_294_967_296.0), "4294967296"),
            (JsValue::from_f64(f64::NAN), "NaN"),
            (
                highlight_object(serde_json::json!({ "upTo": 3 })).into(),
                "{\"upTo\":3}",
            ),
        ] {
            let error = search_counting(&index, Some(value)).await.unwrap_err();
            assert_eq!(error.as_string().unwrap(), format!("{prefix}{shown}"));
        }
    }

    #[wasm_bindgen_test]
    async fn the_searches_for_one_kind_of_query_return_a_response_without_a_total() {
        let index = total_hits_index().await;
        let term = response_json(
            index
                .search_term(
                    "body".to_string(),
                    "rust".to_string(),
                    Some(2.0),
                    None,
                    None,
                )
                .await
                .unwrap(),
        );
        assert_eq!(term["results"].as_array().unwrap().len(), 2);
        assert!(term.get("totalHits").is_none(), "{term}");

        let vector = response_json(search_vector_grouped(&group_index().await, None).await);
        assert!(!vector["results"].as_array().unwrap().is_empty());
        assert!(vector.get("totalHits").is_none(), "{vector}");
    }

    // ── Polygons and polylines (Issue #1596) ────────────────────────────────

    /// A JS value of plain objects and arrays, as a caller passes vertices:
    /// through `JSON.parse`, since `serde_wasm_bindgen::to_value` turns a
    /// JSON object into a `Map`.
    fn plain(value: serde_json::Value) -> JsValue {
        js_sys::JSON::parse(&serde_json::to_string(&value).unwrap()).unwrap()
    }

    /// The `Geo` points of the shape tests. They are placed so that reading
    /// a vertex with its latitude and longitude swapped gives another valid
    /// shape with other hits: "mirror" is "inside" with its coordinates
    /// swapped.
    const GEO_SHAPE_POINTS: [(&str, f64, f64); 9] = [
        // Around the polygon: latitudes 10 to 20, longitudes 30 to 40, with
        // a hole over latitudes 14 to 16, longitudes 34 to 36.
        ("inside", 12.0, 32.0),
        ("inside_east", 18.0, 38.0),
        ("in_hole", 15.0, 35.0),
        ("outside", 25.0, 35.0),
        ("mirror", 32.0, 12.0),
        // Around the polyline along the equator from longitude 0 to 10.
        ("on_line", 0.0, 3.0),
        ("near_line", 1.0, 5.0),
        ("past_end", 0.0, 11.5),
        ("far", 5.0, 5.0),
    ];

    /// The `Geo3d` points, around the polyline (0, 0, 0) -> (1000, 0, 0) ->
    /// (1000, 1000, 0).
    const GEO_SHAPE_POSITIONS: [(&str, f64, f64, f64); 4] = [
        ("p_on", 500.0, 0.0, 0.0),
        ("p_near", 1000.0, 500.0, 50.0),
        ("p_end", 1000.0, 1060.0, 0.0),
        ("p_far", 500.0, 500.0, 0.0),
    ];

    /// The `Geo3d` points around the 3D polygons (Issue #1844), on a
    /// sphere: latitude, longitude and height in meters. The first polygon
    /// is `exterior_json` with `holes`, the second spans the antimeridian,
    /// from longitude 170 to -170 and latitude -10 to 10.
    const GEO_SHAPE_SURFACE: [(&str, f64, f64, f64); 8] = [
        ("s_inside", 12.0, 32.0, 0.0),
        ("s_inside_east", 18.0, 38.0, 0.0),
        ("s_raised", 12.0, 38.0, 100_000.0),
        ("s_in_hole", 15.0, 35.0, 0.0),
        ("s_outside", 25.0, 35.0, 0.0),
        ("s_date_west", 0.0, 175.0, 0.0),
        ("s_date_east", 5.0, -175.0, 0.0),
        ("s_date_far", 0.0, 160.0, 0.0),
    ];

    const POLYGON_3D_HITS: [&str; 3] = ["s_inside", "s_inside_east", "s_raised"];

    /// The point at a latitude, longitude and height on a sphere.
    fn ecef(lat: f64, lon: f64, height: f64) -> serde_json::Value {
        let r = 6_371_000.0 + height;
        let (lat, lon) = (lat.to_radians(), lon.to_radians());
        serde_json::json!({
            "x": r * lat.cos() * lon.cos(),
            "y": r * lat.cos() * lon.sin(),
            "z": r * lat.sin()
        })
    }

    /// A ring of `(lat, lon)` vertices on a sphere.
    fn ring(vertices: &[(f64, f64)]) -> serde_json::Value {
        vertices
            .iter()
            .map(|&(lat, lon)| ecef(lat, lon, 0.0))
            .collect()
    }

    const EXTERIOR_LAT_LON: [(f64, f64); 4] =
        [(10.0, 30.0), (10.0, 40.0), (20.0, 40.0), (20.0, 30.0)];
    const HOLE_LAT_LON: [(f64, f64); 4] = [(14.0, 34.0), (14.0, 36.0), (16.0, 36.0), (16.0, 34.0)];
    const DATE_LINE_LAT_LON: [(f64, f64); 4] = [
        (-10.0, 170.0),
        (-10.0, -170.0),
        (10.0, -170.0),
        (10.0, 170.0),
    ];

    /// The rings of a `geo3d_polygon` in the DSL.
    fn dsl_rings(rings: &[serde_json::Value]) -> String {
        rings
            .iter()
            .map(|ring| {
                let coordinates: Vec<String> = ring
                    .as_array()
                    .unwrap()
                    .iter()
                    .flat_map(|v| ["x", "y", "z"].map(|k| format!("{:.6}", v[k].as_f64().unwrap())))
                    .collect();
                format!("({})", coordinates.join(", "))
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    fn exterior_json() -> serde_json::Value {
        serde_json::json!([
            { "lat": 10.0, "lon": 30.0 },
            { "lat": 10.0, "lon": 40.0 },
            { "lat": 20.0, "lon": 40.0 },
            { "lat": 20.0, "lon": 30.0 }
        ])
    }

    fn exterior() -> JsValue {
        plain(exterior_json())
    }

    fn holes() -> JsValue {
        plain(serde_json::json!([[
            { "lat": 14.0, "lon": 34.0 },
            { "lat": 14.0, "lon": 36.0 },
            { "lat": 16.0, "lon": 36.0 },
            { "lat": 16.0, "lon": 34.0 }
        ]]))
    }

    fn line() -> JsValue {
        plain(serde_json::json!([
            { "lat": 0.0, "lon": 0.0 },
            { "lat": 0.0, "lon": 10.0 }
        ]))
    }

    fn line_3d() -> JsValue {
        plain(serde_json::json!([
            { "x": 0.0, "y": 0.0, "z": 0.0 },
            { "x": 1000.0, "y": 0.0, "z": 0.0 },
            { "x": 1000.0, "y": 1000.0, "z": 0.0 }
        ]))
    }

    async fn geo_shapes_index() -> WasmIndex {
        let mut schema = WasmSchema::new();
        schema
            .add_text_field(
                "kind".to_string(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap();
        schema
            .add_geo_field("location".to_string(), None, None, None, None)
            .unwrap();
        schema
            .add_geo3d_field("position".to_string(), None, None, None, None)
            .unwrap();
        let index = WasmIndex::create(Some(schema), None, None, None)
            .await
            .unwrap();
        for (id, lat, lon) in GEO_SHAPE_POINTS {
            let kind = if id == "inside_east" { "bar" } else { "cafe" };
            let doc = plain(serde_json::json!({
                "kind": kind, "location": { "lat": lat, "lon": lon }
            }));
            index.put_document(id.to_string(), doc).await.unwrap();
        }
        for (id, x, y, z) in GEO_SHAPE_POSITIONS {
            let doc = plain(serde_json::json!({
                "kind": "cafe", "position": { "x": x, "y": y, "z": z }
            }));
            index.put_document(id.to_string(), doc).await.unwrap();
        }
        for (id, lat, lon, height) in GEO_SHAPE_SURFACE {
            let doc = plain(serde_json::json!({
                "kind": "cafe", "position": ecef(lat, lon, height)
            }));
            index.put_document(id.to_string(), doc).await.unwrap();
        }
        index.commit().await.unwrap();
        index
    }

    /// The ids and scores of a search response, in its order.
    fn scored(js_response: JsValue) -> Vec<(String, f64)> {
        results_json(js_response)
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                (
                    r["id"].as_str().unwrap().to_string(),
                    r["score"].as_f64().unwrap(),
                )
            })
            .collect()
    }

    fn sorted_ids(js_response: JsValue) -> Vec<String> {
        let mut ids = ids(js_response);
        ids.sort();
        ids
    }

    /// Places around (10, 30), the nearest first; "mirror" is at the center
    /// with its latitude and longitude swapped. The two nearest are bars, so
    /// that the nearest cafes are found only among the cafes.
    const GEO_NEAREST_PLACES: [(&str, &str, f64, f64); 7] = [
        ("bar_near", "bar", 10.001, 30.0),            // 111 m
        ("bar_next", "bar", 10.0, 30.002),            // 219 m
        ("cafe_closed", "cafe closed", 10.003, 30.0), // 334 m
        ("cafe_near", "cafe", 10.0, 30.004),          // 438 m
        ("cafe_next", "cafe", 10.005, 30.0),          // 556 m
        ("cafe_far", "cafe", 10.1, 30.0),             // 11,119 m
        ("mirror", "cafe", 30.0, 10.0),
    ];

    async fn geo_nearest_index() -> WasmIndex {
        let mut schema = WasmSchema::new();
        schema
            .add_text_field(
                "kind".to_string(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap();
        schema
            .add_geo_field("location".to_string(), None, None, None, None)
            .unwrap();
        let index = WasmIndex::create(Some(schema), None, None, None)
            .await
            .unwrap();
        for (id, kind, lat, lon) in GEO_NEAREST_PLACES {
            let doc = plain(serde_json::json!({
                "kind": kind, "location": { "lat": lat, "lon": lon }
            }));
            index.put_document(id.to_string(), doc).await.unwrap();
        }
        index.commit().await.unwrap();
        index
    }

    /// Issue #2142: the nearest come first, by `1 / (1 + km)`.
    #[wasm_bindgen_test]
    async fn the_nearest_of_a_geo_field_come_first() {
        let index = geo_nearest_index().await;
        let response = index
            .search_geo_nearest("location".into(), 10.0, 30.0, 3.0, None, None, None)
            .await
            .unwrap();
        assert!(response_json(response.clone()).get("totalHits").is_none());
        let hits = scored(response);
        let ids: Vec<&str> = hits.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(ids, ["bar_near", "bar_next", "cafe_closed"]);
        for (rank, degrees) in [(0, 0.001_f64), (2, 0.003)] {
            let expected = 1.0 / (1.0 + 6371.0 * degrees.to_radians());
            assert!((hits[rank].1 - expected).abs() < 1e-6, "{hits:?}");
        }
    }

    /// Issue #2142: `limit` and `offset` page through the `k` nearest, and
    /// `max_radius_m` leaves out what is farther.
    #[wasm_bindgen_test]
    async fn a_geo_nearest_search_takes_a_page_and_a_largest_distance() {
        let index = geo_nearest_index().await;
        let search = async |k: f64, limit, offset, max_radius_m| {
            let response = index
                .search_geo_nearest(
                    "location".into(),
                    10.0,
                    30.0,
                    k,
                    limit,
                    offset,
                    max_radius_m,
                )
                .await;
            ids(response.unwrap())
        };
        let all: Vec<&str> = GEO_NEAREST_PLACES.iter().map(|(id, ..)| *id).collect();
        assert_eq!(search(20.0, None, None, None).await, all);
        assert_eq!(search(4.0, Some(2.0), Some(1.0), None).await, all[1..3]);
        assert_eq!(search(4.0, None, Some(3.0), None).await, all[3..4]);
        assert_eq!(search(20.0, None, None, Some(300.0)).await, all[..2]);
    }

    /// Issue #2142: the DSL gives the same hits, and picks the nearest of
    /// the documents that match the clauses beside it.
    #[wasm_bindgen_test]
    async fn geo_nearest_in_the_dsl() {
        let index = geo_nearest_index().await;
        let dsl = async |q: &str| {
            let response = index
                .search(
                    q.to_string(),
                    Some(20.0),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .await;
            ids(response.unwrap())
        };
        let response = index
            .search_geo_nearest("location".into(), 10.0, 30.0, 4.0, None, None, None)
            .await;
        assert_eq!(
            dsl("location:geo_nearest(10, 30, 4)").await,
            ids(response.unwrap())
        );
        assert_eq!(
            dsl("+kind:cafe -kind:closed +location:geo_nearest(10, 30, 2)").await,
            ["cafe_near", "cafe_next"]
        );
    }

    #[wasm_bindgen_test]
    async fn an_invalid_center_of_a_geo_nearest_search_is_rejected() {
        let index = geo_nearest_index().await;
        for (lat, lon, message) in [
            (95.0, 0.0, "latitude: 95"),
            (0.0, -181.0, "longitude: -181"),
            (f64::NAN, 0.0, "latitude: NaN"),
        ] {
            let error = index
                .search_geo_nearest("location".into(), lat, lon, 10.0, None, None, None)
                .await
                .unwrap_err();
            let error = error.as_string().unwrap();
            assert!(error.contains(message), "{error}");
        }
    }

    #[wasm_bindgen_test]
    async fn a_polygon_with_a_hole() {
        let index = geo_shapes_index().await;
        let response = index
            .search_geo_polygon(
                "location".into(),
                exterior(),
                Some(holes()),
                Some(20.0),
                None,
            )
            .await
            .unwrap();
        assert!(response_json(response.clone()).get("totalHits").is_none());
        assert_eq!(sorted_ids(response), ["inside", "inside_east"]);
    }

    #[wasm_bindgen_test]
    async fn a_polygon_without_holes_takes_the_hole() {
        let index = geo_shapes_index().await;
        for holes in [None, Some(JsValue::NULL), Some(JsValue::UNDEFINED)] {
            let response = index
                .search_geo_polygon("location".into(), exterior(), holes, Some(20.0), None)
                .await
                .unwrap();
            assert_eq!(sorted_ids(response), ["in_hole", "inside", "inside_east"]);
        }
    }

    #[wasm_bindgen_test]
    async fn a_polyline_ranks_the_closest_first() {
        // 0 m, about 111 km and about 167 km of 200 km.
        let index = geo_shapes_index().await;
        let hits = scored(
            index
                .search_geo_polyline("location".into(), line(), 200_000.0, Some(20.0), None)
                .await
                .unwrap(),
        );
        let ids: Vec<&str> = hits.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(ids, ["on_line", "near_line", "past_end"]);
        assert!((hits[0].1 - 1.0).abs() < 1e-6, "{hits:?}");
    }

    #[wasm_bindgen_test]
    async fn a_geo3d_polyline_ranks_the_closest_first() {
        // 0 m, 50 m and 60 m of 100 m.
        let index = geo_shapes_index().await;
        let hits = scored(
            index
                .search_geo3d_polyline("position".into(), line_3d(), 100.0, Some(20.0), None)
                .await
                .unwrap(),
        );
        let ids: Vec<&str> = hits.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(ids, ["p_on", "p_near", "p_end"]);
        for ((_, score), expected) in hits.iter().zip([1.0, 0.5, 0.4]) {
            assert!((score - expected).abs() < 1e-6, "{hits:?}");
        }
    }

    #[wasm_bindgen_test]
    async fn a_geo3d_polygon_with_a_hole() {
        // Whatever the height: s_raised is 100 km above the surface.
        let index = geo_shapes_index().await;
        let response = index
            .search_geo3d_polygon(
                "position".into(),
                plain(ring(&EXTERIOR_LAT_LON)),
                Some(plain(serde_json::json!([ring(&HOLE_LAT_LON)]))),
                Some(20.0),
                None,
            )
            .await
            .unwrap();
        assert!(response_json(response.clone()).get("totalHits").is_none());
        let mut hits = scored(response);
        hits.sort_by(|a, b| a.0.cmp(&b.0));
        let ids: Vec<&str> = hits.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(ids, POLYGON_3D_HITS);
        assert!(hits.iter().all(|(_, s)| (s - 1.0).abs() < 1e-6), "{hits:?}");
    }

    #[wasm_bindgen_test]
    async fn a_geo3d_polygon_without_holes_takes_the_hole() {
        let index = geo_shapes_index().await;
        for holes in [
            None,
            Some(JsValue::NULL),
            Some(JsValue::UNDEFINED),
            Some(plain(serde_json::json!([]))),
        ] {
            let response = index
                .search_geo3d_polygon(
                    "position".into(),
                    plain(ring(&EXTERIOR_LAT_LON)),
                    holes,
                    Some(20.0),
                    None,
                )
                .await
                .unwrap();
            assert_eq!(
                sorted_ids(response),
                ["s_in_hole", "s_inside", "s_inside_east", "s_raised"]
            );
        }
    }

    #[wasm_bindgen_test]
    async fn a_geo3d_polygon_across_the_antimeridian() {
        let index = geo_shapes_index().await;
        let response = index
            .search_geo3d_polygon(
                "position".into(),
                plain(ring(&DATE_LINE_LAT_LON)),
                None,
                Some(20.0),
                None,
            )
            .await
            .unwrap();
        assert_eq!(sorted_ids(response), ["s_date_east", "s_date_west"]);
    }

    #[wasm_bindgen_test]
    async fn the_dsl_gives_the_same_hits() {
        let index = geo_shapes_index().await;
        let dsl = |q: &str| {
            index.search(
                q.to_string(),
                Some(20.0),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        };
        let polygon = index
            .search_geo_polygon(
                "location".into(),
                exterior(),
                Some(holes()),
                Some(20.0),
                None,
            )
            .await
            .unwrap();
        let polygon_dsl = dsl("location:geo_polygon((10, 30, 10, 40, 20, 40, 20, 30), \
             (14, 34, 14, 36, 16, 36, 16, 34))")
        .await
        .unwrap();
        assert_eq!(sorted_ids(polygon), sorted_ids(polygon_dsl));
        let polyline = index
            .search_geo_polyline("location".into(), line(), 200_000.0, Some(20.0), None)
            .await
            .unwrap();
        let polyline_dsl = dsl("location:geo_polyline((0, 0, 0, 10), 200000)")
            .await
            .unwrap();
        assert_eq!(ids(polyline), ids(polyline_dsl));
        let polyline_3d = index
            .search_geo3d_polyline("position".into(), line_3d(), 100.0, Some(20.0), None)
            .await
            .unwrap();
        let polyline_3d_dsl =
            dsl("position:geo3d_polyline((0, 0, 0, 1000, 0, 0, 1000, 1000, 0), 100)")
                .await
                .unwrap();
        assert_eq!(ids(polyline_3d), ids(polyline_3d_dsl));
        for rings in [
            vec![ring(&EXTERIOR_LAT_LON), ring(&HOLE_LAT_LON)],
            vec![ring(&DATE_LINE_LAT_LON)],
        ] {
            let holes = serde_json::Value::Array(rings[1..].to_vec());
            let polygon_3d = index
                .search_geo3d_polygon(
                    "position".into(),
                    plain(rings[0].clone()),
                    Some(plain(holes)),
                    Some(20.0),
                    None,
                )
                .await
                .unwrap();
            let polygon_3d_dsl = dsl(&format!("position:geo3d_polygon({})", dsl_rings(&rings)))
                .await
                .unwrap();
            let polygon_3d = sorted_ids(polygon_3d);
            assert!(!polygon_3d.is_empty());
            assert_eq!(polygon_3d, sorted_ids(polygon_3d_dsl));
        }
    }

    #[wasm_bindgen_test]
    async fn an_invalid_shape_is_rejected() {
        #[derive(serde::Serialize)]
        struct Xyz {
            x: f64,
            y: f64,
            z: f64,
        }
        let index = geo_shapes_index().await;
        let polygon = |exterior: serde_json::Value, holes: Option<serde_json::Value>| {
            index.search_geo_polygon(
                "location".into(),
                plain(exterior),
                holes.map(plain),
                None,
                None,
            )
        };
        let polyline = |vertices: serde_json::Value| {
            index.search_geo_polyline("location".into(), plain(vertices), 1000.0, None, None)
        };
        let polyline_3d = |vertices: JsValue| {
            index.search_geo3d_polyline("position".into(), vertices, 100.0, None, None)
        };
        let polygon_3d = |exterior: serde_json::Value, holes: Option<serde_json::Value>| {
            index.search_geo3d_polygon(
                "position".into(),
                plain(exterior),
                holes.map(plain),
                None,
                None,
            )
        };
        let nan_polygon_3d = || {
            let mut exterior: Vec<Xyz> = Vec::new();
            for &(lat, lon) in &EXTERIOR_LAT_LON {
                let v = ecef(lat, lon, 0.0);
                exterior.push(Xyz {
                    x: v["x"].as_f64().unwrap(),
                    y: v["y"].as_f64().unwrap(),
                    z: v["z"].as_f64().unwrap(),
                });
            }
            exterior.push(Xyz {
                x: f64::NAN,
                y: 0.0,
                z: 0.0,
            });
            index.search_geo3d_polygon(
                "position".into(),
                serde_wasm_bindgen::to_value(&exterior).unwrap(),
                None,
                None,
                None,
            )
        };
        let with_vertex = |first: bool, vertex: serde_json::Value| {
            let mut exterior = ring(&EXTERIOR_LAT_LON).as_array().unwrap().clone();
            if first {
                exterior.insert(0, vertex);
            } else {
                exterior.push(vertex);
            }
            serde_json::Value::Array(exterior)
        };
        use serde_json::json;
        let cases = [
            (
                "an exterior of 2 points",
                polygon(
                    json!([{ "lat": 0.0, "lon": 0.0 }, { "lat": 0.0, "lon": 1.0 }]),
                    None,
                )
                .await,
            ),
            (
                "a hole of 2 points",
                polygon(
                    exterior_json(),
                    Some(json!([[{ "lat": 15.0, "lon": 35.0 }, { "lat": 15.0, "lon": 36.0 }]])),
                )
                .await,
            ),
            (
                "a latitude out of range",
                polygon(
                    json!([
                        { "lat": 95.0, "lon": 0.0 },
                        { "lat": 0.0, "lon": 1.0 },
                        { "lat": 1.0, "lon": 1.0 }
                    ]),
                    None,
                )
                .await,
            ),
            (
                "an edge across exactly 180 degrees",
                polygon(
                    json!([
                        { "lat": 0.0, "lon": -90.0 },
                        { "lat": 0.0, "lon": 90.0 },
                        { "lat": 10.0, "lon": 90.0 }
                    ]),
                    None,
                )
                .await,
            ),
            (
                "a polyline edge between antipodes",
                polyline(json!([{ "lat": 0.0, "lon": 0.0 }, { "lat": 0.0, "lon": 180.0 }])).await,
            ),
            ("a polyline without vertices", polyline(json!([])).await),
            (
                "a NaN coordinate in 3D",
                polyline_3d(
                    serde_wasm_bindgen::to_value(&[
                        Xyz {
                            x: 0.0,
                            y: 0.0,
                            z: 0.0,
                        },
                        Xyz {
                            x: f64::NAN,
                            y: 0.0,
                            z: 0.0,
                        },
                    ])
                    .unwrap(),
                )
                .await,
            ),
            (
                "a 3D polyline without vertices",
                polyline_3d(plain(json!([]))).await,
            ),
            (
                "a vertex without its longitude",
                polyline(json!([{ "lat": 1.0 }])).await,
            ),
            (
                "a vertex without its z",
                polyline_3d(plain(json!([{ "x": 1.0, "y": 2.0 }]))).await,
            ),
            (
                "a 3D exterior of 2 directions",
                polygon_3d(
                    json!([
                        ecef(0.0, 0.0, 0.0),
                        ecef(0.0, 10.0, 0.0),
                        ecef(0.0, 0.0, 1000.0)
                    ]),
                    None,
                )
                .await,
            ),
            (
                "a 3D hole of 2 directions",
                polygon_3d(
                    ring(&EXTERIOR_LAT_LON),
                    Some(json!([ring(&[(15.0, 35.0), (15.0, 36.0)])])),
                )
                .await,
            ),
            (
                "a 3D polygon not within a hemisphere",
                polygon_3d(ring(&[(0.0, 0.0), (0.0, 120.0), (0.0, -120.0)]), None).await,
            ),
            (
                "a 3D polygon vertex at the center",
                polygon_3d(
                    with_vertex(true, json!({ "x": 0.0, "y": 0.0, "z": 0.0 })),
                    None,
                )
                .await,
            ),
            ("a NaN coordinate of a 3D polygon", nan_polygon_3d().await),
            (
                "a 3D polygon vertex without its z",
                polygon_3d(with_vertex(false, json!({ "x": 1.0, "y": 2.0 })), None).await,
            ),
            (
                "a 3D hole vertex that is a string",
                polygon_3d(ring(&EXTERIOR_LAT_LON), Some(json!([["1, 2, 3"]]))).await,
            ),
            (
                "a vertex that is a string",
                polyline(json!(["10, 30"])).await,
            ),
            (
                "a latitude that is not a number",
                polyline(json!([{ "lat": "north", "lon": 1.0 }])).await,
            ),
        ];
        let accepted: Vec<&str> = cases
            .iter()
            .filter(|(_, result)| result.is_ok())
            .map(|(label, _)| *label)
            .collect();
        assert!(accepted.is_empty(), "accepted: {accepted:?}");
    }

    // ── Spelling suggestions (Issue #1945) ─────────────────────────────────

    use serde_json::json;

    /// An in-memory index whose `body` is, per document, "search engine",
    /// "search index", "engine room" and "engin": "search" is in 2 of them,
    /// "engine" in 2 and the misspelling "engin" in 1. It has an Integer
    /// field `count` too. `body` is its default field, where a search's
    /// spell correction checks a word with no field (Issue #1960).
    async fn suggest_index() -> WasmIndex {
        let mut schema = WasmSchema::new();
        schema
            .add_text_field(
                "body".to_string(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .expect("addTextField must succeed");
        schema
            .add_integer_field("count".to_string(), None, None, None, None)
            .expect("addIntegerField must succeed");
        schema.set_default_fields(vec!["body".to_string()]);
        let index = WasmIndex::create(Some(schema), None, None, None)
            .await
            .expect("index creation must succeed");
        for (i, body) in ["search engine", "search index", "engine room", "engin"]
            .iter()
            .enumerate()
        {
            let doc = js_object(json!({ "body": body }));
            index
                .put_document(format!("doc{i}"), doc.into())
                .await
                .expect("put_document must succeed");
        }
        index.commit().await.expect("commit must succeed");
        index
    }

    /// A plain JS object of `value`, as a caller passes one.
    fn js_object(value: serde_json::Value) -> js_sys::Object {
        js_sys::JSON::parse(&value.to_string())
            .unwrap()
            .dyn_into::<js_sys::Object>()
            .expect("a JSON object parses to a JS object")
    }

    /// `index.suggest(field, text, options)` as JSON, or its error.
    async fn suggest_json(
        index: &WasmIndex,
        field: &str,
        text: &str,
        options: Option<serde_json::Value>,
    ) -> Result<serde_json::Value, String> {
        index
            .suggest(field.to_string(), text.to_string(), options.map(js_object))
            .await
            .map(|response| serde_wasm_bindgen::from_value(response).unwrap())
            .map_err(|error| error.as_string().unwrap_or_default())
    }

    /// The suggested words of each token, in order.
    fn suggested_words(response: &serde_json::Value) -> Vec<Vec<String>> {
        response["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|token| {
                token["suggestions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|s| s["word"].as_str().unwrap().to_string())
                    .collect()
            })
            .collect()
    }

    /// Each token gets its offsets and its suggestions; a token without
    /// suggestions is listed with an empty list.
    #[wasm_bindgen_test]
    async fn suggest_gives_each_token_its_suggestions() {
        let index = suggest_index().await;
        let response = suggest_json(&index, "body", "serch engne", None)
            .await
            .unwrap();
        let tokens = response["tokens"].as_array().unwrap();
        assert_eq!(
            (
                &tokens[0]["token"],
                &tokens[0]["startOffset"],
                &tokens[0]["endOffset"]
            ),
            (&json!("serch"), &json!(0), &json!(5))
        );
        assert_eq!(tokens[1]["startOffset"], json!(6));
        assert_eq!(
            suggested_words(&response),
            [vec!["search"], vec!["engine", "engin"]]
        );
        assert_eq!(tokens[0]["suggestions"][0]["freq"], json!(2));

        // Each token names its field, as a search's spell correction does
        // (Issue #1960).
        let held = suggest_json(&index, "body", "search", None).await.unwrap();
        assert_eq!(
            held,
            json!({"tokens": [
                {
                    "field": "body",
                    "token": "search",
                    "startOffset": 0,
                    "endOffset": 6,
                    "suggestions": [],
                },
            ]})
        );
    }

    /// The options reach the engine, by their camelCase names.
    #[wasm_bindgen_test]
    async fn suggest_passes_each_option_to_the_engine() {
        let index = suggest_index().await;
        let words = |options: serde_json::Value, text: &'static str| {
            let index = &index;
            async move {
                suggested_words(
                    &suggest_json(index, "body", text, Some(options))
                        .await
                        .unwrap(),
                )
            }
        };
        let none: Vec<Vec<String>> = vec![vec![]];
        assert_eq!(words(json!({}), "engin").await, none);
        assert_eq!(
            words(json!({"suggestMode": "ALWAYS"}), "engin").await,
            [vec!["engine"]]
        );
        assert_eq!(
            words(
                json!({"suggestMode": "more_popular", "maxQueryFrequency": 3}),
                "engine"
            )
            .await,
            none
        );
        assert_eq!(words(json!({"maxEdits": 1}), "serh").await, none);
        // No term starts as "angine" does; with no shared prefix, "engine"
        // is 1 edit away ("engin", 2 edits away, still has to share the
        // first code point).
        assert_eq!(words(json!({}), "angine").await, none);
        assert_eq!(
            words(json!({"minPrefix": 0}), "angine").await,
            [vec!["engine"]]
        );
        assert_eq!(words(json!({"numSug": 1}), "engim").await, [vec!["engin"]]);
        assert_eq!(
            words(json!({"comparator": "frequency"}), "engim").await,
            [vec!["engine", "engin"]]
        );
        // Issue #1994: "engine" scores 0.6 by the internal distance, under
        // an accuracy of 0.7, and 0.89 by Jaro-Winkler.
        assert_eq!(
            words(json!({"accuracy": 0.7}), "engim").await,
            [vec!["engin"]]
        );
        assert_eq!(
            words(
                json!({"accuracy": 0.7, "stringDistance": "JARO_WINKLER"}),
                "engim"
            )
            .await,
            [vec!["engin", "engine"]]
        );
        assert_eq!(words(json!({"minQueryLength": 6}), "engim").await, none);
        assert_eq!(
            words(json!({"minQueryLength": 2, "maxQueryLength": 4}), "engim").await,
            none
        );
        assert_eq!(
            words(json!({"accuracy": 0.7}), "engim").await,
            [vec!["engin"]]
        );
        assert_eq!(
            words(json!({"thresholdFrequency": 1}), "engim").await,
            [vec!["engine"]]
        );
        assert_eq!(
            words(
                json!({"minPrefix": 1, "maxInspections": 5, "numSug": null}),
                "engim"
            )
            .await,
            [vec!["engin", "engine"]]
        );
    }

    /// An option the method does not take, a value of the wrong type, a
    /// count out of range, an unknown name and a value the engine refuses
    /// are errors naming the problem.
    #[wasm_bindgen_test]
    async fn suggest_refuses_invalid_options() {
        let index = suggest_index().await;
        let cases = [
            (json!({"size": 3}), "Index.suggest: unknown field `size`"),
            (
                json!({"numSug": "3"}),
                "Index.suggest: invalid type: string \"3\"",
            ),
            (
                json!({"numSug": -1}),
                "Index.suggest: numSug must be an integer from 0 to 4294967295, got -1",
            ),
            (json!({"numSug": 0}), "num_sug must be 1 or more"),
            (
                json!({"suggestMode": "missing"}),
                "unknown suggest mode \"missing\"",
            ),
            (json!({"comparator": "sort"}), "unknown comparator \"sort\""),
            (
                json!({"stringDistance": "hamming"}),
                "unknown string distance \"hamming\"",
            ),
        ];
        for (options, message) in cases {
            let error = suggest_json(&index, "body", "serch", Some(options.clone()))
                .await
                .unwrap_err();
            assert!(error.contains(message), "{options}: {error}");
        }
        for (field, message) in [
            ("nope", "unknown field 'nope'"),
            ("_id", "holds the document ids"),
            ("count", "is not a Text field"),
        ] {
            let error = suggest_json(&index, field, "serch", None)
                .await
                .unwrap_err();
            assert!(error.contains(message), "{field}: {error}");
        }
    }

    /// An options object with `key` set to `value`, which JSON cannot
    /// always hold (`NaN`, the infinities, `undefined`).
    fn options_with(key: &str, value: JsValue) -> js_sys::Object {
        let object = js_sys::Object::new();
        js_sys::Reflect::set(&object, &JsValue::from_str(key), &value).unwrap();
        object
    }

    /// `NaN` and the infinities reach the checks, instead of being read as
    /// left out; `undefined` is left out, for a key the method takes or
    /// not.
    #[wasm_bindgen_test]
    async fn suggest_checks_numbers_json_cannot_hold() {
        let index = suggest_index().await;
        let suggest = |options: js_sys::Object| {
            index.suggest("body".to_string(), "engim".to_string(), Some(options))
        };
        let refused = [
            ("accuracy", f64::NAN, "accuracy must be finite"),
            (
                "maxQueryFrequency",
                f64::INFINITY,
                "max_query_frequency must be finite",
            ),
            (
                "numSug",
                f64::INFINITY,
                "Index.suggest: numSug must be an integer from 0 to 4294967295, got Infinity",
            ),
            (
                "minPrefix",
                f64::NAN,
                "Index.suggest: minPrefix must be an integer from 0 to 4294967295, got NaN",
            ),
        ];
        for (key, value, message) in refused {
            let error = suggest(options_with(key, JsValue::from_f64(value)))
                .await
                .unwrap_err()
                .as_string()
                .unwrap_or_default();
            assert!(error.contains(message), "{key} {value}: {error}");
        }
        for key in ["accuracy", "size"] {
            let response = suggest(options_with(key, JsValue::UNDEFINED))
                .await
                .unwrap_or_else(|e| panic!("{key}: undefined was refused: {e:?}"));
            let response: serde_json::Value = serde_wasm_bindgen::from_value(response).unwrap();
            assert_eq!(
                suggested_words(&response),
                [vec!["engin", "engine"]],
                "{key}"
            );
        }
    }

    // ── A search's spell correction (Issue #1960) ──────────────────────────

    /// `index.search(query)` with `spellCorrection` and, when `total`, a
    /// total, as JSON, or its error.
    async fn corrected_search(
        index: &WasmIndex,
        query: &str,
        spell_correction: Option<js_sys::Object>,
        total: bool,
    ) -> Result<serde_json::Value, String> {
        index
            .search(
                query.to_string(),
                None,
                None,
                None,
                None,
                None,
                None,
                total.then_some(JsValue::TRUE),
                spell_correction,
                None,
                None,
            )
            .await
            .map(|response| serde_wasm_bindgen::from_value(response).unwrap())
            .map_err(|error| error.as_string().unwrap_or_default())
    }

    /// The suggested words of each word of the query, in order.
    fn corrected_words(response: &serde_json::Value) -> Vec<Vec<String>> {
        response["spellCorrection"]["suggestions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|token| {
                token["suggestions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|s| s["word"].as_str().unwrap().to_string())
                    .collect()
            })
            .collect()
    }

    /// The sorted ids of the response's results.
    fn result_ids(response: &serde_json::Value) -> Vec<String> {
        let mut ids: Vec<String> = response["results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["id"].as_str().unwrap().to_string())
            .collect();
        ids.sort();
        ids
    }

    /// The response reports each word's suggestions, with its field and
    /// offsets, the collation and its total, and whether the results were
    /// replaced.
    #[wasm_bindgen_test]
    async fn spell_correction_reports_what_it_found() {
        let index = suggest_index().await;
        let response = corrected_search(&index, "serch engne", Some(js_object(json!({}))), true)
            .await
            .unwrap();
        let correction = &response["spellCorrection"];
        let tokens = correction["suggestions"].as_array().unwrap();
        let located: Vec<_> = tokens
            .iter()
            .map(|t| {
                (
                    t["field"].clone(),
                    t["token"].clone(),
                    t["startOffset"].clone(),
                    t["endOffset"].clone(),
                )
            })
            .collect();
        assert_eq!(
            located,
            [
                (json!("body"), json!("serch"), json!(0), json!(5)),
                (json!("body"), json!("engne"), json!(6), json!(11)),
            ]
        );
        // One suggestion per word by default, not `suggest`'s 5.
        assert_eq!(corrected_words(&response), [vec!["search"], vec!["engine"]]);
        assert_eq!(tokens[0]["suggestions"][0]["freq"], json!(2));
        // The collation, with the words it replaced and their byte offsets
        // in the query string (Issue #1991). It is counted as
        // `trackTotalHits` asks, and the results stay the query's: it found
        // none.
        assert_eq!(
            correction["collations"],
            json!([{
                "query": "search engine",
                "totalHits": {"value": 3, "relation": "eq"},
                "corrections": [
                    {"token": "serch", "startOffset": 0, "endOffset": 5, "word": "search"},
                    {"token": "engne", "startOffset": 6, "endOffset": 11, "word": "engine"},
                ],
            }])
        );
        assert_eq!(correction["replaced"], json!(false));
        assert_eq!(response["results"], json!([]));
        assert_eq!(response["totalHits"]["value"], json!(0));
    }

    /// Without `spellCorrection` the response has none, and without a
    /// total asked for the collation has none either.
    #[wasm_bindgen_test]
    async fn spell_correction_is_absent_unless_asked_for() {
        let index = suggest_index().await;
        let response = corrected_search(&index, "serch engne", None, false)
            .await
            .unwrap();
        assert!(response.get("spellCorrection").is_none(), "{response}");
        let response = corrected_search(&index, "serch engne", Some(js_object(json!({}))), false)
            .await
            .unwrap();
        let collation = &response["spellCorrection"]["collations"][0];
        assert_eq!(collation["query"], json!("search engine"));
        assert!(collation.get("totalHits").is_none(), "{response}");
        // "search" is in the index, so there is no collation.
        let response = corrected_search(&index, "search", Some(js_object(json!({}))), false)
            .await
            .unwrap();
        assert_eq!(response["spellCorrection"]["collations"], json!([]));
    }

    /// Issue #1991: "engim" suggests "engin" (1 edit) and "engine" (2), and
    /// with two tries both collations are returned, best first.
    #[wasm_bindgen_test]
    async fn spell_correction_returns_several_collations_best_first() {
        let index = suggest_index().await;
        let queries = |response: serde_json::Value| -> Vec<serde_json::Value> {
            response["spellCorrection"]["collations"]
                .as_array()
                .unwrap()
                .iter()
                .map(|collation| collation["query"].clone())
                .collect()
        };
        let options = json!({"numSug": 2, "maxCollationTries": 2, "maxCollations": 2});
        let response = corrected_search(&index, "engim", Some(js_object(options)), false)
            .await
            .unwrap();
        assert_eq!(queries(response), [json!("engin"), json!("engine")]);
        let response = corrected_search(
            &index,
            "engim",
            Some(js_object(json!({"numSug": 2}))),
            false,
        )
        .await
        .unwrap();
        assert_eq!(queries(response), [json!("engin")]);
    }

    /// `replaceBelow` replaces the results with the collation's.
    #[wasm_bindgen_test]
    async fn spell_correction_replaces_the_results_below_replace_below() {
        let index = suggest_index().await;
        let response = corrected_search(
            &index,
            "serch",
            Some(js_object(json!({"replaceBelow": 1}))),
            false,
        )
        .await
        .unwrap();
        assert_eq!(response["spellCorrection"]["replaced"], json!(true));
        assert_eq!(
            response["spellCorrection"]["collations"][0]["query"],
            json!("search")
        );
        assert_eq!(result_ids(&response), ["doc0", "doc1"]);
    }

    /// The options reach the engine, by their camelCase names.
    #[wasm_bindgen_test]
    async fn spell_correction_passes_each_option_to_the_engine() {
        let index = suggest_index().await;
        let words = |options: serde_json::Value, query: &'static str| {
            let index = &index;
            async move {
                corrected_words(
                    &corrected_search(index, query, Some(js_object(options)), false)
                        .await
                        .unwrap(),
                )
            }
        };
        let none: Vec<Vec<String>> = vec![vec![]];
        // `suggestBelow` 0 never asks; the default, 10, asks below 10
        // documents.
        assert!(words(json!({"suggestBelow": 0}), "serch").await.is_empty());
        assert_eq!(
            words(json!({"suggestBelow": 10}), "serch").await,
            [vec!["search"]]
        );
        // "engin" is in the index, so by default it gets no suggestions. In
        // "always", a word the index holds is its own first suggestion,
        // before the `numSug` the checker gives, as in Solr.
        assert_eq!(words(json!({}), "engin").await, none);
        assert_eq!(
            words(json!({"suggestMode": "ALWAYS"}), "engin").await,
            [vec!["engin", "engine"]]
        );
        assert_eq!(
            words(json!({"suggestMode": "more_popular"}), "engin").await,
            [vec!["engine"]]
        );
        // "engine", in 2 documents, is checked only below
        // `maxQueryFrequency` documents (by default 1 of these 4).
        assert_eq!(
            words(json!({"suggestMode": "always", "numSug": 2}), "engine").await,
            [vec!["engine"]]
        );
        assert_eq!(
            words(
                json!({"suggestMode": "always", "numSug": 2, "maxQueryFrequency": 3}),
                "engine"
            )
            .await,
            [vec!["engine", "engin"]]
        );
        // "search" is 2 edits from "serh".
        assert_eq!(words(json!({}), "serh").await, [vec!["search"]]);
        assert_eq!(words(json!({"maxEdits": 1}), "serh").await, none);
        // No term starts as "angine" does.
        assert_eq!(words(json!({}), "angine").await, none);
        assert_eq!(
            words(json!({"minPrefix": 0}), "angine").await,
            [vec!["engine"]]
        );
        // "engin" is 1 edit from "engim" and in 1 document; "engine" is 2
        // edits away and in 2 documents.
        assert_eq!(words(json!({}), "engim").await, [vec!["engin"]]);
        assert_eq!(
            words(json!({"numSug": 2}), "engim").await,
            [vec!["engin", "engine"]]
        );
        assert_eq!(
            words(json!({"numSug": 2, "comparator": "frequency"}), "engim").await,
            [vec!["engine", "engin"]]
        );
        assert_eq!(
            words(json!({"numSug": 2, "accuracy": 0.7}), "engim").await,
            [vec!["engin"]]
        );
        // Issue #1994: Jaro-Winkler scores "engine" 0.89, over the accuracy.
        assert_eq!(
            words(
                json!({"numSug": 2, "accuracy": 0.7, "stringDistance": "jaro_winkler"}),
                "engim"
            )
            .await,
            [vec!["engin", "engine"]]
        );
        assert_eq!(
            words(json!({"numSug": 2, "thresholdFrequency": 1}), "engim").await,
            [vec!["engine"]]
        );
        assert_eq!(words(json!({"minQueryLength": 6}), "engim").await, none);
        assert_eq!(
            words(json!({"maxQueryLength": 4, "minQueryLength": 2}), "engim").await,
            none
        );
        assert_eq!(
            words(json!({"maxInspections": 5}), "engim").await,
            [vec!["engin"]]
        );
        // `null` is the same as leaving a key out.
        assert_eq!(
            words(
                json!({"numSug": null, "field": null, "replaceBelow": null, "size": null}),
                "engim"
            )
            .await,
            [vec!["engin"]]
        );
    }

    /// A key the object does not take, a value of the wrong type, a count
    /// out of range, an unknown name and a value the engine refuses are
    /// errors naming the problem.
    #[wasm_bindgen_test]
    async fn spell_correction_refuses_invalid_options() {
        let index = suggest_index().await;
        let cases = [
            (
                json!({"size": 3}),
                "Index.search: unknown field `size` in spellCorrection, expected one of `field`, \
                 `suggestBelow`, `replaceBelow`, `maxCollations`, `maxCollationTries`, \
                 `breakWords`, `combineWords`, `languageModel`, `readings`, `numSug`, \
                 `suggestMode`, `maxEdits`, `minPrefix`, `maxInspections`, `accuracy`, \
                 `thresholdFrequency`, \
                 `minQueryLength`, `maxQueryLength`, `maxQueryFrequency`, `comparator`, \
                 `stringDistance`",
            ),
            (
                json!({"numSug": "3"}),
                "Index.search: spellCorrection: invalid type: string \"3\"",
            ),
            (
                json!({"numSug": -1}),
                "Index.search: spellCorrection.numSug must be an integer from 0 to 4294967295, \
                 got -1",
            ),
            (
                json!({"replaceBelow": 4294967296_u64}),
                "Index.search: spellCorrection.replaceBelow must be an integer from 0 to \
                 4294967295",
            ),
            (json!({"numSug": 0}), "num_sug must be 1 or more"),
            (
                json!({"maxInspections": 0}),
                "max_inspections must be 1 or more",
            ),
            (json!({"maxEdits": 3}), "max_edits"),
            (
                json!({"suggestMode": "missing"}),
                "unknown suggest mode \"missing\"",
            ),
            (json!({"comparator": "sort"}), "unknown comparator \"sort\""),
            (
                json!({"stringDistance": "hamming"}),
                "unknown string distance \"hamming\"",
            ),
            (json!({"field": "nope"}), "unknown field 'nope'"),
            // Issue #1991.
            (
                json!({"maxCollations": 0}),
                "max_collations must be 1 or more",
            ),
            (
                json!({"maxCollationTries": 0}),
                "max_collation_tries must be 1 or more",
            ),
            (
                json!({"maxCollationTries": 101}),
                "more than the engine's max_collation_tries (100)",
            ),
            // Issue #1998.
            (
                json!({"breakWords": 1}),
                "Index.search: spellCorrection: invalid type: floating point `1.0`, expected a \
                 boolean",
            ),
            (
                json!({"combineWords": "true"}),
                "Index.search: spellCorrection: invalid type: string \"true\", expected a boolean",
            ),
            (
                json!({"maxCollations": 1.5}),
                "Index.search: spellCorrection.maxCollations must be an integer from 0 to \
                 4294967295",
            ),
            (json!({"field": "count"}), "is not a Text field"),
        ];
        for (options, message) in cases {
            let error = corrected_search(&index, "serch", Some(js_object(options.clone())), false)
                .await
                .unwrap_err();
            assert!(error.contains(message), "{options}: {error}");
        }
        // NaN, which JSON cannot hold, reaches the engine's check.
        let error = corrected_search(
            &index,
            "serch",
            Some(options_with("accuracy", JsValue::from_f64(f64::NAN))),
            false,
        )
        .await
        .unwrap_err();
        assert!(error.contains("accuracy must be finite"), "{error}");
        // wasm-bindgen passes any value as a `js_sys::Object`.
        let error = corrected_search(
            &index,
            "serch",
            Some(JsValue::from_str("replaceBelow").unchecked_into()),
            false,
        )
        .await
        .unwrap_err();
        assert_eq!(
            error,
            "Index.search: spellCorrection must be an object, got string"
        );
    }

    /// An in-memory index of `bodies` in `body`, its default field.
    async fn index_of_bodies(bodies: &[&str]) -> WasmIndex {
        let mut schema = WasmSchema::new();
        schema
            .add_text_field(
                "body".to_string(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .expect("addTextField must succeed");
        schema.set_default_fields(vec!["body".to_string()]);
        let index = WasmIndex::create(Some(schema), None, None, None)
            .await
            .expect("index creation must succeed");
        for (i, body) in bodies.iter().enumerate() {
            let doc = js_object(json!({ "body": body }));
            index
                .put_document(format!("doc{i}"), doc.into())
                .await
                .expect("put_document must succeed");
        }
        index.commit().await.expect("commit must succeed");
        index
    }

    /// Issue #1998: a word written as one is split, and two written apart
    /// are joined, only with the switch.
    #[wasm_bindgen_test]
    async fn spell_correction_splits_and_joins_words_when_asked() {
        async fn collations(
            index: &WasmIndex,
            query: &str,
            options: serde_json::Value,
        ) -> Vec<String> {
            let response = corrected_search(index, query, Some(js_object(options)), false)
                .await
                .unwrap();
            response["spellCorrection"]["collations"]
                .as_array()
                .unwrap()
                .iter()
                .map(|collation| collation["query"].as_str().unwrap().to_string())
                .collect()
        }
        let split = index_of_bodies(&["ice cream", "vanilla"]).await;
        assert!(collations(&split, "icecream", json!({})).await.is_empty());
        assert_eq!(
            collations(&split, "icecream", json!({"breakWords": true})).await,
            ["\"ice cream\""]
        );
        assert!(
            collations(&split, "icecream", json!({"breakWords": null}))
                .await
                .is_empty()
        );
        let join = index_of_bodies(&["icecream parlor"]).await;
        assert!(collations(&join, "ice cream", json!({})).await.is_empty());
        assert_eq!(
            collations(&join, "ice cream", json!({"combineWords": true})).await,
            ["icecream"]
        );
        assert!(
            collations(&join, "ice cream", json!({"combineWords": false}))
                .await
                .is_empty()
        );
    }

    // ── Unknown keys of the search options (Issue #1969) ───────────────────
    //
    // serde-wasm-bindgen reads a struct by asking for its declared keys, so
    // a misspelled key such as `tagg` for `tag` was dropped without an
    // error. That each list of keys is its struct's keys is tested in
    // `search.rs`.

    /// The error for the key `key` of the options object `what` passed to
    /// `context`, which takes the keys `expected` lists, in serde's words.
    fn unknown_key(context: &str, key: &str, what: &str, expected: &str) -> String {
        format!("{context}: unknown field `{key}` in {what}, {expected}")
    }

    /// `Index.search` with only `fusion`.
    async fn search_with_fusion(index: &WasmIndex, fusion: JsValue) -> Result<JsValue, JsValue> {
        index
            .search(
                "body:rust".to_string(),
                None,
                None,
                None,
                None,
                None,
                Some(fusion.unchecked_into()),
                None,
                None,
                None,
                None,
            )
            .await
    }

    #[wasm_bindgen_test]
    async fn search_options_refuse_an_unknown_key() {
        const HIGHLIGHT: &str = "expected one of `fields`, `fragmentSize`, `maxFragments`, \
                                 `tag`, `cssClass`, `requireFieldMatch`";
        const RESCORE: &str = "expected one of `field`, `vectors`, `text`, `windowSize`";
        const GROUP_BY: &str = "expected `field` or `groupSize`";
        const SORT_BY: &str = "expected one of `field`, `order`, `center`";
        const DISTANCE: &str = "expected `field` or `center`";
        const CENTER: &str = "expected one of `lat`, `lon`, `x`, `y`, `z`";
        let index = text_index().await;
        let object = |value: serde_json::Value| Some(highlight_object(value));
        let highlight = || object(json!({ "fields": ["body"], "tagg": "b" }));
        let rescore = || object(json!({ "field": "x", "text": "t", "windowsize": 3 }));
        let group_by = || object(json!({ "field": "_id", "groupsize": 2 }));
        let search =
            |fusion: serde_json::Value| search_with_fusion(&index, highlight_object(fusion).into());
        // Issue #2143.
        let sorted = |sort_by: Option<js_sys::Object>, distance: Option<js_sys::Object>| {
            index.search(
                "body:rust".into(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                sort_by,
                distance,
            )
        };
        let distance = || object(json!({ "field": "p", "center": {}, "unit": "km" }));
        let misspelled = || object(json!({ "field": "p", "center": { "lat": 1, "lng": 2 } }));
        // An `rrf` without a prototype, which `instanceof Object` misses.
        let bare_rrf: js_sys::Object = js_sys::Object::create(&JsValue::NULL.unchecked_into());
        for (key, value) in [("k", 60.0), ("window", 10.0)] {
            js_sys::Reflect::set(
                &bare_rrf,
                &JsValue::from_str(key),
                &JsValue::from_f64(value),
            )
            .unwrap();
        }
        let bare_fusion = highlight_object(json!({}));
        js_sys::Reflect::set(&bare_fusion, &JsValue::from_str("rrf"), &bare_rrf).unwrap();
        let cases = [
            (
                "search highlight",
                index
                    .search(
                        "body:rust".into(),
                        None,
                        None,
                        highlight(),
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                    )
                    .await,
                unknown_key("Index.search", "tagg", "highlight", HIGHLIGHT),
            ),
            (
                "search rescore",
                index
                    .search(
                        "body:rust".into(),
                        None,
                        None,
                        None,
                        rescore(),
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                    )
                    .await,
                unknown_key("Index.search", "windowsize", "rescore", RESCORE),
            ),
            (
                "search groupBy",
                index
                    .search(
                        "body:rust".into(),
                        None,
                        None,
                        None,
                        None,
                        group_by(),
                        None,
                        None,
                        None,
                        None,
                        None,
                    )
                    .await,
                unknown_key("Index.search", "groupsize", "groupBy", GROUP_BY),
            ),
            (
                "search fusion",
                search(json!({ "rrf": { "k": 60 }, "linear": {} })).await,
                unknown_key(
                    "Index.search",
                    "linear",
                    "fusion",
                    "expected `rrf` or `weightedSum`",
                ),
            ),
            (
                "search fusion.rrf",
                search(json!({ "rrf": { "k": 60, "window": 10 } })).await,
                unknown_key("Index.search", "window", "fusion.rrf", "expected `k`"),
            ),
            (
                "search fusion.rrf without a prototype",
                search_with_fusion(&index, bare_fusion.into()).await,
                unknown_key("Index.search", "window", "fusion.rrf", "expected `k`"),
            ),
            (
                "search fusion.weightedSum",
                search(json!({ "weightedSum": { "lexicalWeight": 0.3, "vectorweight": 0.7 } }))
                    .await,
                unknown_key(
                    "Index.search",
                    "vectorweight",
                    "fusion.weightedSum",
                    "expected `lexicalWeight` or `vectorWeight`",
                ),
            ),
            (
                "search sortBy",
                sorted(object(json!({ "field": "p", "ordr": "desc" })), None).await,
                unknown_key("Index.search", "ordr", "sortBy", SORT_BY),
            ),
            (
                "search sortBy.center",
                sorted(misspelled(), None).await,
                unknown_key("Index.search", "lng", "sortBy.center", CENTER),
            ),
            (
                "search distance",
                sorted(None, distance()).await,
                unknown_key("Index.search", "unit", "distance", DISTANCE),
            ),
            (
                "search distance.center",
                sorted(None, misspelled()).await,
                unknown_key("Index.search", "lng", "distance.center", CENTER),
            ),
            (
                "searchVector distance",
                index
                    .search_vector("v".into(), vec![1.0], None, None, None, None, distance())
                    .await,
                unknown_key("Index.searchVector", "unit", "distance", DISTANCE),
            ),
            (
                "searchVectorText distance",
                index
                    .search_vector_text("v".into(), "t".into(), None, None, None, None, distance())
                    .await,
                unknown_key("Index.searchVectorText", "unit", "distance", DISTANCE),
            ),
            (
                "searchTerm highlight",
                index
                    .search_term("body".into(), "rust".into(), None, None, highlight())
                    .await,
                unknown_key("Index.searchTerm", "tagg", "highlight", HIGHLIGHT),
            ),
            (
                "searchDateTimeRange highlight",
                index
                    .search_date_time_range("body".into(), None, None, None, None, highlight())
                    .await,
                unknown_key("Index.searchDateTimeRange", "tagg", "highlight", HIGHLIGHT),
            ),
            (
                "searchVector rescore",
                index
                    .search_vector("v".into(), vec![1.0], None, None, rescore(), None, None)
                    .await,
                unknown_key("Index.searchVector", "windowsize", "rescore", RESCORE),
            ),
            (
                "searchVector groupBy",
                index
                    .search_vector("v".into(), vec![1.0], None, None, None, group_by(), None)
                    .await,
                unknown_key("Index.searchVector", "groupsize", "groupBy", GROUP_BY),
            ),
            (
                "searchVectorText rescore",
                index
                    .search_vector_text("v".into(), "t".into(), None, None, rescore(), None, None)
                    .await,
                unknown_key("Index.searchVectorText", "windowsize", "rescore", RESCORE),
            ),
            (
                "searchVectorText groupBy",
                index
                    .search_vector_text("v".into(), "t".into(), None, None, None, group_by(), None)
                    .await,
                unknown_key("Index.searchVectorText", "groupsize", "groupBy", GROUP_BY),
            ),
        ];
        let mut mismatches = Vec::new();
        for (name, result, expected) in cases {
            match result {
                Err(e) if e.as_string().as_deref() == Some(expected.as_str()) => {}
                Err(e) => mismatches.push(format!("{name}: {e:?}, expected {expected}")),
                Ok(_) => mismatches.push(format!("{name}: accepted, expected {expected}")),
            }
        }
        assert!(mismatches.is_empty(), "{mismatches:#?}");
    }

    #[wasm_bindgen_test]
    async fn search_options_leave_out_a_key_set_to_undefined_or_null() {
        let index = text_index().await;
        let highlight = highlight_object(json!({ "fields": ["body"], "tagg": null, "tag": null }));
        js_sys::Reflect::set(&highlight, &JsValue::from_str("other"), &JsValue::UNDEFINED).unwrap();
        let fusion =
            highlight_object(json!({ "rrf": { "k": 60, "window": null }, "linear": null }));
        let group_by = highlight_object(json!({ "field": "_id", "size": null }));
        let sort_by =
            js_object(json!({ "field": "_id", "ordr": null, "order": null, "center": null }));
        let response = index
            .search(
                "body:rust".to_string(),
                None,
                None,
                Some(highlight),
                None,
                Some(group_by),
                Some(fusion),
                None,
                None,
                Some(sort_by),
                None,
            )
            .await
            .unwrap_or_else(|e| panic!("refused: {e:?}"));
        let results = results_json(response);
        let fragment = results[0]["highlights"]["body"][0].as_str().unwrap();
        assert!(fragment.contains("<mark>Rust</mark>"), "{results:?}");
    }

    /// wasm-bindgen does not check the type of an options argument, so a
    /// value that is not an object reaches the checks; its keys are not
    /// read, and serde-wasm-bindgen refuses it with its type, as before.
    #[wasm_bindgen_test]
    async fn search_options_leave_a_value_that_is_not_an_object_to_its_type() {
        let index = text_index().await;
        let string = JsValue::from_str("body").unchecked_into::<js_sys::Object>();
        let highlight = index
            .search(
                "body:rust".to_string(),
                None,
                None,
                Some(string),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .await
            .unwrap_err()
            .as_string()
            .unwrap_or_default();
        assert!(
            highlight.starts_with("Invalid highlight options: Error: invalid type: string"),
            "{highlight}"
        );
        for (name, fusion) in [
            ("a number", JsValue::from_f64(5.0)),
            ("a string", JsValue::from_str("rrf")),
        ] {
            let error = search_with_fusion(&index, fusion)
                .await
                .unwrap_err()
                .as_string()
                .unwrap_or_default();
            assert!(
                error.starts_with("Invalid fusion options: Error: invalid type"),
                "{name}: {error}"
            );
        }
        // Issue #2143.
        for value in [JsValue::from_f64(5.0), JsValue::from_str("year")] {
            let options = || Some(value.clone().unchecked_into());
            let sort_by = crate::sort::parse_sort_by_options(options(), "test").unwrap_err();
            let distance = crate::sort::parse_distance_options(options(), "test").unwrap_err();
            for (name, error) in [("sortBy", sort_by), ("distance", distance)] {
                let error = error.as_string().unwrap_or_default();
                let expected = format!("Invalid {name} options: Error: invalid type");
                assert!(error.starts_with(&expected), "{value:?}: {error}");
            }
        }
    }

    // ── Phrase suggestions and a language model (Issue #2004) ─────────────

    /// An in-memory index of `bodies`, each in `body`, its default field,
    /// and in `body_lm`, analyzed with lowercased words and their shingles
    /// of up to 3 words; with an Integer field `count`.
    async fn shingle_index(bodies: &[&str]) -> WasmIndex {
        let mut schema = WasmSchema::new();
        schema
            .add_analyzer_definition(
                "shingles".to_string(),
                js_object(json!({
                    "tokenizer": {"type": "regex"},
                    "tokenFilters": [
                        {"type": "lowercase"},
                        {"type": "shingle", "max_shingle_size": 3},
                    ],
                })),
            )
            .expect("addAnalyzerDefinition must succeed");
        for (name, analyzer) in [("body", None), ("body_lm", Some("shingles".to_string()))] {
            schema
                .add_text_field(
                    name.to_string(),
                    None,
                    None,
                    None,
                    None,
                    analyzer,
                    None,
                    None,
                    None,
                    None,
                )
                .expect("addTextField must succeed");
        }
        schema
            .add_integer_field("count".to_string(), None, None, None, None)
            .expect("addIntegerField must succeed");
        schema.set_default_fields(vec!["body".to_string()]);
        let index = WasmIndex::create(Some(schema), None, None, None)
            .await
            .expect("index creation must succeed");
        for (i, body) in bodies.iter().enumerate() {
            let doc = js_object(json!({ "body": body, "body_lm": body }));
            index
                .put_document(format!("doc{i}"), doc.into())
                .await
                .expect("put_document must succeed");
        }
        index.commit().await.expect("commit must succeed");
        index
    }

    /// `index.suggestPhrase(field, text, options)` as JSON, or its error.
    async fn phrase_json(
        index: &WasmIndex,
        field: &str,
        text: &str,
        options: Option<js_sys::Object>,
    ) -> Result<serde_json::Value, String> {
        index
            .suggest_phrase(field.to_string(), text.to_string(), options)
            .await
            .map(|response| serde_wasm_bindgen::from_value(response).unwrap())
            .map_err(|error| error.as_string().unwrap_or_default())
    }

    /// The texts of a phrase suggest response's suggestions, best first.
    fn phrase_texts(response: &serde_json::Value) -> Vec<String> {
        response["suggestions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s["text"].as_str().unwrap().to_string())
            .collect()
    }

    /// The score of the suggestion of `text`.
    fn phrase_score(response: &serde_json::Value, text: &str) -> f64 {
        response["suggestions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["text"] == json!(text))
            .and_then(|s| s["score"].as_f64())
            .unwrap_or_else(|| panic!("no suggestion {text}: {response}"))
    }

    /// Elasticsearch's example: the field of shingles holds the bigram
    /// "nobel prize", so "nobel" wins over "noble", which the field holds
    /// too; the tags mark the changed word.
    #[wasm_bindgen_test]
    async fn suggest_phrase_corrects_a_phrase_by_the_next_word() {
        let index = shingle_index(&["noble warriors", "nobel prize"]).await;
        let options = json!({"suggestMode": "always", "preTag": "<em>", "postTag": "</em>"});
        let response = phrase_json(&index, "body_lm", "noble prize", Some(js_object(options)))
            .await
            .unwrap();
        let suggestions = response["suggestions"].as_array().unwrap();
        assert_eq!(suggestions.len(), 1, "{response}");
        assert_eq!(suggestions[0]["text"], json!("nobel prize"));
        assert_eq!(suggestions[0]["highlighted"], json!("<em>nobel</em> prize"));
        assert!(suggestions[0]["score"].as_f64().unwrap() > 0.0);
        // Without the tags there is no highlight.
        let plain = phrase_json(
            &index,
            "body_lm",
            "noble prize",
            Some(js_object(json!({"suggestMode": "always"}))),
        )
        .await
        .unwrap();
        assert_eq!(
            plain,
            json!({"suggestions": [{"text": "nobel prize", "score": suggestions[0]["score"]}]})
        );
        // In the default mode both words are in the field, so neither gets
        // candidates; "nobl" is not, and gets "nobel" and "noble".
        assert_eq!(
            phrase_json(&index, "body_lm", "noble prize", None)
                .await
                .unwrap(),
            json!({"suggestions": []})
        );
        assert_eq!(
            phrase_texts(
                &phrase_json(&index, "body_lm", "nobl prize", None)
                    .await
                    .unwrap()
            ),
            ["nobel prize", "noble prize"]
        );
    }

    /// The options reach the engine, by their camelCase names.
    #[wasm_bindgen_test]
    async fn suggest_phrase_passes_each_option_to_the_engine() {
        let index = shingle_index(&["noble warriors", "nobel prize"]).await;
        // "noble" is in the index, so it gets candidates only in "always",
        // and with a confidence of 0 the text as written is returned too.
        let suggest = |options: serde_json::Value| {
            let index = &index;
            async move {
                let mut every = json!({"suggestMode": "always", "confidence": 0});
                for (key, value) in options.as_object().unwrap() {
                    every[key] = value.clone();
                }
                phrase_json(index, "body_lm", "noble prize", Some(js_object(every))).await
            }
        };
        let every = suggest(json!({})).await.unwrap();
        assert_eq!(phrase_texts(&every), ["nobel prize", "noble prize"]);
        // `confidence`, 1.0 by default, keeps only the suggestions that
        // score above the text as written.
        let texts = |response: Result<serde_json::Value, String>| phrase_texts(&response.unwrap());
        assert_eq!(
            texts(suggest(json!({"confidence": null})).await),
            ["nobel prize"]
        );
        assert_eq!(texts(suggest(json!({"size": 1})).await), ["nobel prize"]);
        // Without the bigram, "noble" is the more likely word: by unigrams
        // only, or with a separator the field's shingles do not have.
        for options in [json!({"gramSize": 1}), json!({"separator": "_"})] {
            assert_eq!(
                texts(suggest(options.clone()).await),
                ["noble prize", "nobel prize"],
                "{options}"
            );
        }
        // A text of `tokenLimit` words or more gets no suggestion.
        assert!(texts(suggest(json!({"tokenLimit": 2})).await).is_empty());
        // A word kept as written scores lower with a lower likelihood.
        let unlikely = suggest(json!({"realWordErrorLikelihood": 0.5}))
            .await
            .unwrap();
        assert!(
            phrase_score(&unlikely, "noble prize") < phrase_score(&every, "noble prize"),
            "{unlikely}"
        );
        // Each smoothing scores the n-grams the field lacks its own way;
        // stupid backoff with its default discount is the default.
        for smoothing in [
            json!({"stupidBackoff": {"discount": 0.3}}),
            json!({"laplace": {"alpha": 0.7}}),
            json!({"linearInterpolation": {
                "trigramLambda": 0.5, "bigramLambda": 0.3, "unigramLambda": 0.2,
            }}),
        ] {
            let smoothed = suggest(json!({ "smoothing": smoothing })).await.unwrap();
            assert_ne!(smoothed, every, "{smoothing}");
        }
        assert_eq!(
            suggest(json!({"smoothing": {"stupidBackoff": {}}}))
                .await
                .unwrap(),
            every
        );
        assert_eq!(
            suggest(json!({"smoothing": {"laplace": {"alpha": null}}}))
                .await
                .unwrap(),
            suggest(json!({"smoothing": {"laplace": {"alpha": 0.5}}}))
                .await
                .unwrap()
        );
        // A model set to null is left out, and so is the whole smoothing.
        assert_eq!(
            suggest(json!({"smoothing": {"laplace": {"alpha": 0.7}, "stupidBackoff": null}}))
                .await
                .unwrap(),
            suggest(json!({"smoothing": {"laplace": {"alpha": 0.7}}}))
                .await
                .unwrap()
        );
        assert_eq!(suggest(json!({"smoothing": null})).await.unwrap(), every);
        // A model the smoothing's prototype has is not set: only its own
        // `laplace` counts.
        let smoothing = js_sys::Object::create(&js_object(json!({"stupidBackoff": {}})));
        js_sys::Reflect::set(
            &smoothing,
            &JsValue::from_str("laplace"),
            &js_object(json!({"alpha": 0.7})),
        )
        .unwrap();
        let options = js_object(json!({"suggestMode": "always", "confidence": 0}));
        js_sys::Reflect::set(&options, &JsValue::from_str("smoothing"), &smoothing).unwrap();
        assert_eq!(
            phrase_json(&index, "body_lm", "noble prize", Some(options))
                .await
                .unwrap(),
            suggest(json!({"smoothing": {"laplace": {"alpha": 0.7}}}))
                .await
                .unwrap()
        );
        // Levenshtein divides the edits by the longer length.
        let levenshtein = suggest(json!({"stringDistance": "levenshtein"}))
            .await
            .unwrap();
        assert!(
            phrase_score(&levenshtein, "nobel prize") < phrase_score(&every, "nobel prize"),
            "{levenshtein}"
        );
        // The candidates' checker: each of these leaves "noble" no
        // candidate.
        for options in [
            json!({"minPrefix": 4}),
            json!({"minQueryLength": 6}),
            json!({"maxQueryLength": 4, "minQueryLength": 2}),
            json!({"accuracy": 0.9}),
            json!({"thresholdFrequency": 2}),
        ] {
            assert_eq!(
                texts(suggest(options.clone()).await),
                ["noble prize"],
                "{options}"
            );
        }
        // The other settings change nothing here; the engine checks each.
        let refused = [
            (json!({"size": 0}), "size must be 1 to 100, got 0"),
            (json!({"gramSize": 0}), "gram_size must be 1 or more, got 0"),
            (
                json!({"realWordErrorLikelihood": 0}),
                "real_word_error_likelihood must be finite and above 0",
            ),
            (
                json!({"confidence": -1}),
                "confidence must be finite and at least 0",
            ),
            (
                json!({"maxErrors": 0}),
                "max_errors must be finite and above 0",
            ),
            (json!({"separator": ""}), "separator must not be empty"),
            (
                json!({"tokenLimit": 0}),
                "token_limit must be 1 to 1000, got 0",
            ),
            (json!({"numSug": 0}), "num_sug must be 1 or more"),
            (json!({"maxEdits": 3}), "max_edits"),
            (
                json!({"maxInspections": 0}),
                "max_inspections must be 1 or more",
            ),
            (
                json!({"suggestMode": "missing"}),
                "unknown suggest mode \"missing\"",
            ),
            (json!({"comparator": "sort"}), "unknown comparator \"sort\""),
            (
                json!({"stringDistance": "hamming"}),
                "unknown string distance \"hamming\"",
            ),
        ];
        for (options, message) in refused {
            let error = suggest(options.clone()).await.unwrap_err();
            assert!(error.contains(message), "{options}: {error}");
        }
        // `NaN` reaches the checks, as for `suggest`.
        let error = index
            .suggest_phrase(
                "body_lm".to_string(),
                "noble prize".to_string(),
                Some(options_with(
                    "maxQueryFrequency",
                    JsValue::from_f64(f64::NAN),
                )),
            )
            .await
            .unwrap_err()
            .as_string()
            .unwrap_or_default();
        assert!(
            error.contains("max_query_frequency must be finite"),
            "{error}"
        );
    }

    /// A malformed smoothing, an option the method does not take, one tag
    /// without the other, a count out of range and a field that is not an
    /// indexed Text field are errors naming the problem.
    #[wasm_bindgen_test]
    async fn suggest_phrase_refuses_invalid_options() {
        let index = shingle_index(&["noble warriors", "nobel prize"]).await;
        let cases = [
            (
                json!({"smoothing": "laplace"}),
                "Index.suggestPhrase: smoothing must be an object, got string",
            ),
            (
                json!({"smoothing": {}}),
                "Index.suggestPhrase: smoothing must have exactly one of `stupidBackoff`, \
                 `laplace` and `linearInterpolation`",
            ),
            (
                json!({"smoothing": {"laplace": {}, "stupidBackoff": {}}}),
                "Index.suggestPhrase: smoothing must have exactly one of",
            ),
            (
                json!({"smoothing": {"laplaces": {}}}),
                "Index.suggestPhrase: unknown field `laplaces` in smoothing, expected one of \
                 `stupidBackoff`, `laplace`, `linearInterpolation`",
            ),
            (
                json!({"smoothing": {"laplace": 0.5}}),
                "Index.suggestPhrase: smoothing.laplace must be an object, got number",
            ),
            (
                json!({"smoothing": {"laplace": {"beta": 1}}}),
                "Index.suggestPhrase: unknown field `beta` in smoothing.laplace, expected `alpha`",
            ),
            (
                json!({"smoothing": {"laplace": {"alpha": "0.5"}}}),
                "Index.suggestPhrase: smoothing.laplace.alpha must be a number, got string",
            ),
            (
                json!({"smoothing": {"stupidBackoff": {"alpha": 0.5}}}),
                "Index.suggestPhrase: unknown field `alpha` in smoothing.stupidBackoff",
            ),
            (
                json!({"smoothing": {"linearInterpolation": {
                    "trigramLambda": 0.5, "bigramLambda": 0.5,
                }}}),
                "Index.suggestPhrase: smoothing.linearInterpolation.unigramLambda is required",
            ),
            // The engine checks the values.
            (
                json!({"smoothing": {"laplace": {"alpha": -1}}}),
                "alpha must be finite and above 0",
            ),
            (
                json!({"smoothing": {"stupidBackoff": {"discount": 0}}}),
                "discount must be finite and above 0",
            ),
            (
                json!({"smoothing": {"linearInterpolation": {
                    "trigramLambda": 0.5, "bigramLambda": 0.5, "unigramLambda": 0.5,
                }}}),
                "the lambdas must sum to 1",
            ),
            (
                json!({"preTag": "<em>"}),
                "Index.suggestPhrase: preTag and postTag must be set together",
            ),
            (
                json!({"postTag": "</em>"}),
                "Index.suggestPhrase: preTag and postTag must be set together",
            ),
            (
                json!({"sise": 3}),
                "Index.suggestPhrase: unknown field `sise`",
            ),
            (
                json!({"size": -1}),
                "Index.suggestPhrase: size must be an integer from 0 to 4294967295, got -1",
            ),
            (
                json!({"tokenLimit": 2.5}),
                "Index.suggestPhrase: tokenLimit must be an integer from 0 to 4294967295, got 2.5",
            ),
            (
                json!({"confidence": "0"}),
                "Index.suggestPhrase: invalid type: string \"0\"",
            ),
            // Issue #2019: body_lm records no readings.
            (json!({"readings": true}), "records no readings"),
        ];
        for (options, message) in cases {
            let error = phrase_json(
                &index,
                "body_lm",
                "noble prize",
                Some(js_object(options.clone())),
            )
            .await
            .unwrap_err();
            assert!(error.contains(message), "{options}: {error}");
        }
        for (field, message) in [
            ("nope", "unknown field 'nope'"),
            ("_id", "holds the document ids"),
            ("count", "is not a Text field"),
        ] {
            let error = phrase_json(&index, field, "noble prize", None)
                .await
                .unwrap_err();
            assert!(error.contains(message), "{field}: {error}");
        }
    }

    /// The queries of the collations of "bxll game", with two suggestions
    /// for "bxll" and two collations, each tried, and `language_model`.
    async fn modeled_collations(
        index: &WasmIndex,
        language_model: serde_json::Value,
    ) -> Result<Vec<String>, String> {
        let options = json!({
            "numSug": 2,
            "maxCollations": 2,
            "maxCollationTries": 2,
            "languageModel": language_model,
        });
        let response =
            corrected_search(index, "bxll game", Some(js_object(options)), false).await?;
        Ok(response["spellCorrection"]["collations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|collation| collation["query"].as_str().unwrap().to_string())
            .collect())
    }

    /// "bell" is the more frequent word, so Solr's order tries "bell game"
    /// first; the field of shingles holds "ball game", so the language
    /// model tries it first.
    #[wasm_bindgen_test]
    async fn spell_correction_orders_its_collations_by_a_language_model() {
        let index = shingle_index(&["ball game", "bell tower", "bell tower", "bell tower"]).await;
        let solr = ["bell game", "ball game"];
        let modeled = ["ball game", "bell game"];
        assert_eq!(modeled_collations(&index, json!(null)).await.unwrap(), solr);
        assert_eq!(
            modeled_collations(&index, json!({"field": "body_lm"}))
                .await
                .unwrap(),
            modeled
        );
        // Each setting reaches the model: by unigrams only, or with a
        // separator the field's shingles do not have, "bell" wins again.
        for (settings, expected) in [
            (json!({"gramSize": 1}), solr),
            (json!({"separator": "_"}), solr),
            (
                json!({"maxErrors": 1, "realWordErrorLikelihood": 0.5}),
                modeled,
            ),
            (
                json!({"smoothing": {"laplace": {"alpha": 0.5}}, "gramSize": null}),
                modeled,
            ),
            (
                json!({"smoothing": {"stupidBackoff": {"discount": 0.5}}}),
                modeled,
            ),
            (
                json!({"smoothing": {"linearInterpolation": {
                    "trigramLambda": 0.5, "bigramLambda": 0.3, "unigramLambda": 0.2,
                }}}),
                modeled,
            ),
        ] {
            let mut model = settings.clone();
            model["field"] = json!("body_lm");
            assert_eq!(
                modeled_collations(&index, model).await.unwrap(),
                expected,
                "{settings}"
            );
        }
    }

    /// Issue #2019: no collation scores above the query as written times a
    /// huge confidence, so none is tried; `readings` needs a language
    /// model and a field that records readings, which these do not.
    #[wasm_bindgen_test]
    async fn spell_correction_passes_confidence_and_readings_to_the_engine() {
        let index = shingle_index(&["ball game", "bell tower", "bell tower", "bell tower"]).await;
        assert_eq!(
            modeled_collations(&index, json!({"field": "body_lm", "confidence": 0}))
                .await
                .unwrap(),
            ["ball game", "bell game"]
        );
        assert!(
            modeled_collations(&index, json!({"field": "body_lm", "confidence": 1e9}))
                .await
                .unwrap()
                .is_empty()
        );
        for (options, message) in [
            (json!({"readings": true}), "readings needs a language_model"),
            (
                json!({"readings": true, "languageModel": {"field": "body_lm"}}),
                "records no readings",
            ),
        ] {
            let error =
                corrected_search(&index, "bxll game", Some(js_object(options.clone())), false)
                    .await
                    .unwrap_err();
            assert!(error.contains(message), "{options}: {error}");
        }
    }

    /// A malformed language model is an error naming the key.
    #[wasm_bindgen_test]
    async fn spell_correction_refuses_a_malformed_language_model() {
        let index = shingle_index(&["ball game", "bell tower"]).await;
        let cases = [
            (
                json!("body_lm"),
                "Index.search: spellCorrection.languageModel must be an object, got string",
            ),
            (
                json!({}),
                "Index.search: spellCorrection.languageModel.field is required",
            ),
            (
                json!({"field": "body_lm", "size": 1}),
                "Index.search: unknown field `size` in spellCorrection.languageModel, expected \
                 one of `field`, ",
            ),
            (
                json!({"field": 3}),
                "Index.search: spellCorrection.languageModel: invalid type",
            ),
            (
                json!({"field": "body_lm", "gramSize": -1}),
                "Index.search: spellCorrection.languageModel.gramSize must be an integer from 0 \
                 to 4294967295, got -1",
            ),
            (
                json!({"field": "body_lm", "smoothing": {}}),
                "Index.search: spellCorrection.languageModel.smoothing must have exactly one of",
            ),
            (
                json!({"field": "body_lm", "smoothing": {"laplace": {"beta": 1}}}),
                "Index.search: unknown field `beta` in \
                 spellCorrection.languageModel.smoothing.laplace, expected `alpha`",
            ),
            // The engine checks the values.
            (
                json!({"field": "nope"}),
                "language_model.field: unknown field 'nope'",
            ),
            (
                json!({"field": "body_lm", "separator": ""}),
                "language_model.separator",
            ),
            (
                json!({"field": "body_lm", "gramSize": 0}),
                "language_model.gram_size",
            ),
            (
                json!({"field": "body_lm", "maxErrors": 0}),
                "language_model.max_errors",
            ),
            (
                json!({"field": "body_lm", "confidence": -1}),
                "language_model.confidence must be finite and 0 or more",
            ),
            (
                json!({"field": "body_lm", "realWordErrorLikelihood": 0}),
                "language_model.real_word_error_likelihood",
            ),
            (
                json!({"field": "body_lm", "smoothing": {"laplace": {"alpha": 0}}}),
                "language_model.smoothing: alpha must be finite and above 0",
            ),
            (
                json!({"field": "body_lm", "smoothing": {"stupidBackoff": {"discount": 0}}}),
                "language_model.smoothing: discount must be finite and above 0",
            ),
            (
                json!({"field": "body_lm", "smoothing": {"linearInterpolation": {
                    "trigramLambda": 0.5, "bigramLambda": 0.5, "unigramLambda": 0.5,
                }}}),
                "language_model.smoothing: the lambdas must sum to 1",
            ),
        ];
        for (model, message) in cases {
            let error = modeled_collations(&index, model.clone()).await.unwrap_err();
            assert!(error.contains(message), "{model}: {error}");
        }
    }

    // ── Own keys only (Issue #2016) ────────────────────────────────────────

    /// `Object.assign(Object.create(inherited), own)`: a plain JS object of
    /// `own`'s keys whose prototype holds `inherited`'s.
    fn inheriting(inherited: serde_json::Value, own: serde_json::Value) -> js_sys::Object {
        js_sys::Object::assign(
            &js_sys::Object::create(&js_object(inherited)),
            &js_object(own),
        )
    }

    /// `own` with the keys of `declared`, its own when `own_declared`, else
    /// only inherited.
    fn with_declared(
        own: serde_json::Value,
        declared: serde_json::Value,
        own_declared: bool,
    ) -> js_sys::Object {
        if own_declared {
            js_sys::Object::assign(&js_object(own), &js_object(declared))
        } else {
            inheriting(declared, own)
        }
    }

    /// `outer` with `inner` set as its own key `key`.
    fn nesting(outer: serde_json::Value, key: &str, inner: js_sys::Object) -> js_sys::Object {
        let outer = js_object(outer);
        js_sys::Reflect::set(&outer, &JsValue::from_str(key), &inner).unwrap();
        outer
    }

    /// Pass `options` to `kind` (`highlight`, `suggest`, ...) of `index`, or
    /// to its parser for the options a lexical index cannot search with
    /// (`rescore`, `groupBy`, `fusion`, `sortBy`, `distance`): `Ok` if
    /// taken, else the error.
    async fn pass_options(
        index: &WasmIndex,
        kind: &str,
        options: js_sys::Object,
    ) -> Result<(), String> {
        let error = |error: JsValue| error.as_string().unwrap_or_default();
        let search = |highlight: Option<js_sys::Object>, spell: Option<js_sys::Object>| {
            index.search(
                "body:serch".to_string(),
                None,
                None,
                highlight,
                None,
                None,
                None,
                None,
                spell,
                None,
                None,
            )
        };
        match kind {
            "highlight" => search(Some(options), None).await.map(drop).map_err(error),
            "spellCorrection" => search(None, Some(options)).await.map(drop).map_err(error),
            "suggest" => index
                .suggest("body".to_string(), "serch".to_string(), Some(options))
                .await
                .map(drop)
                .map_err(error),
            "suggestPhrase" => index
                .suggest_phrase(
                    "body_lm".to_string(),
                    "serch engine".to_string(),
                    Some(options),
                )
                .await
                .map(drop)
                .map_err(error),
            "rescore" => crate::search::parse_rescore_options(Some(options), "test")
                .map(drop)
                .map_err(error),
            "groupBy" => crate::search::parse_group_by_options(Some(options), "test")
                .map(drop)
                .map_err(error),
            "fusion" => crate::search::parse_fusion_options(Some(options), "test")
                .map(drop)
                .map_err(error),
            "sortBy" => crate::sort::parse_sort_by_options(Some(options), "test")
                .map(drop)
                .map_err(error),
            "distance" => crate::sort::parse_distance_options(Some(options), "test")
                .map(drop)
                .map_err(error),
            _ => unreachable!("{kind}"),
        }
    }

    /// An options object, and each nested one, reads its own keys only, as
    /// the Node.js binding does (Issue #2016): a declared key it only
    /// inherits, set to a value refused if read, is not read, while the
    /// same key of its own is refused.
    #[wasm_bindgen_test]
    async fn options_do_not_read_a_declared_key_they_only_inherit() {
        let index = shingle_index(&["search engine", "search index", "nobel prize"]).await;
        type Make = Box<dyn Fn(bool) -> js_sys::Object>;
        let flat = |own: serde_json::Value, declared: serde_json::Value| -> Make {
            Box::new(move |own_declared| with_declared(own.clone(), declared.clone(), own_declared))
        };
        // Issue #2143: a `z` beside `lat` and `lon` is refused.
        let point = |own| with_declared(json!({"lat": 1, "lon": 2}), json!({"z": 3}), own);
        let cases: Vec<(&str, &str, Make)> = vec![
            (
                "highlight",
                "highlight",
                flat(json!({"fields": ["body"]}), json!({"fragmentSize": "x"})),
            ),
            (
                "rescore",
                "rescore",
                flat(
                    json!({"field": "x", "text": "t"}),
                    json!({"windowSize": "x"}),
                ),
            ),
            (
                "groupBy",
                "groupBy",
                flat(json!({"field": "_id"}), json!({"groupSize": "x"})),
            ),
            // Both set is refused: exactly one of them is.
            (
                "fusion",
                "fusion",
                flat(json!({"rrf": {}}), json!({"weightedSum": {}})),
            ),
            (
                "fusion.rrf",
                "fusion",
                Box::new(|own_declared| {
                    nesting(
                        json!({}),
                        "rrf",
                        with_declared(json!({}), json!({"k": "x"}), own_declared),
                    )
                }),
            ),
            (
                "sortBy",
                "sortBy",
                flat(json!({"field": "year"}), json!({"order": "down"})),
            ),
            (
                "sortBy.center",
                "sortBy",
                Box::new(move |own| nesting(json!({"field": "p"}), "center", point(own))),
            ),
            (
                "distance.center",
                "distance",
                Box::new(move |own| nesting(json!({"field": "p"}), "center", point(own))),
            ),
            (
                "suggest",
                "suggest",
                flat(json!({}), json!({"numSug": "x"})),
            ),
            (
                "suggestPhrase",
                "suggestPhrase",
                flat(json!({"size": 1}), json!({"gramSize": "x"})),
            ),
            (
                "suggestPhrase's smoothing",
                "suggestPhrase",
                flat(json!({}), json!({"smoothing": "x"})),
            ),
            (
                "spellCorrection",
                "spellCorrection",
                flat(json!({"field": "body"}), json!({"numSug": "x"})),
            ),
            (
                "spellCorrection.languageModel",
                "spellCorrection",
                Box::new(|own_declared| {
                    nesting(
                        json!({"field": "body"}),
                        "languageModel",
                        with_declared(
                            json!({"field": "body_lm"}),
                            json!({"gramSize": "x"}),
                            own_declared,
                        ),
                    )
                }),
            ),
        ];
        let mut wrong = Vec::new();
        for (label, kind, make) in &cases {
            if pass_options(&index, kind, make(true)).await.is_ok() {
                wrong.push(format!(
                    "{label}: the declared key of its own was not refused"
                ));
            }
            if let Err(error) = pass_options(&index, kind, make(false)).await {
                wrong.push(format!(
                    "{label}: the inherited declared key was read: {error}"
                ));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// `addEmbedder` reads its config's own keys only (Issue #2016): a
    /// `type` or an `embed` the config only inherits is not read, and a
    /// config without a prototype is an object.
    #[wasm_bindgen_test]
    fn add_embedder_reads_its_own_keys_only() {
        let mut schema = WasmSchema::new();
        let mut add = |config: js_sys::Object| {
            schema
                .add_embedder("e".to_string(), config.into())
                .err()
                .map(|e| e.as_string().unwrap_or_default())
        };
        let precomputed = inheriting(json!({"type": "precomputed"}), json!({}));
        let callback_proto = js_object(json!({}));
        js_sys::Reflect::set(
            &callback_proto,
            &JsValue::from_str("embed"),
            &js_sys::Function::new_no_args("return [];"),
        )
        .unwrap();
        let callback = js_sys::Object::assign(
            &js_sys::Object::create(&callback_proto),
            &js_object(json!({"type": "callback"})),
        );
        let bare: js_sys::Object = js_sys::Object::create(&JsValue::NULL.unchecked_into());
        js_sys::Reflect::set(&bare, &"type".into(), &"precomputed".into()).unwrap();
        assert!(add(precomputed).is_some(), "an inherited type was read");
        assert!(add(callback).is_some(), "an inherited embed was read");
        assert_eq!(add(bare), None, "a config without a prototype was refused");
    }

    /// An options object's getter is read once (Issue #2016): the keys are
    /// checked on the copy of its own keys that the options are read from.
    #[wasm_bindgen_test]
    async fn an_options_getter_is_read_once() {
        let index = text_index().await;
        let global = js_sys::global();
        let counter = JsValue::from_str("__laurusTagReads");
        js_sys::Reflect::set(&global, &counter, &JsValue::from_f64(0.0)).unwrap();
        let getter =
            js_sys::Function::new_no_args("globalThis.__laurusTagReads += 1; return 'em';");
        let descriptor = js_object(json!({"enumerable": true}));
        js_sys::Reflect::set(&descriptor, &JsValue::from_str("get"), &getter).unwrap();
        let highlight = js_object(json!({"fields": ["body"]}));
        js_sys::Object::define_property(&highlight, &JsValue::from_str("tag"), &descriptor);
        let results = results_json(
            index
                .search(
                    "body:rust".to_string(),
                    None,
                    None,
                    Some(highlight),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .await
                .expect("search must succeed"),
        );
        let reads = js_sys::Reflect::get(&global, &counter).unwrap().as_f64();
        js_sys::Reflect::delete_property(&global, &counter).unwrap();
        assert_eq!(reads, Some(1.0));
        let fragment = results[0]["highlights"]["body"][0]
            .as_str()
            .unwrap_or_default();
        assert!(fragment.contains("<em>Rust</em>"), "{fragment}");
    }

    /// `index.search("body:rust")` with only `highlight`, its error as a
    /// string.
    async fn search_with_highlight(
        index: &WasmIndex,
        highlight: js_sys::Object,
    ) -> Result<JsValue, String> {
        index
            .search(
                "body:rust".to_string(),
                None,
                None,
                Some(highlight),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .await
            .map_err(|error| error.as_string().unwrap_or_default())
    }

    /// The values of an options object are read as before (Issue #2016): a
    /// `Set` where a list is taken is read as one, as serde-wasm-bindgen
    /// reads any iterable.
    #[wasm_bindgen_test]
    async fn an_options_iterable_is_read_as_before() {
        let index = text_index().await;
        let fields = js_sys::Set::new(&js_sys::Array::of1(&JsValue::from_str("body")));
        let highlight = nesting(json!({}), "fields", fields.unchecked_into());
        let results = results_json(search_with_highlight(&index, highlight).await.unwrap());
        let fragment = results[0]["highlights"]["body"][0]
            .as_str()
            .unwrap_or_default();
        assert!(fragment.contains("<mark>Rust</mark>"), "{fragment}");
    }

    /// An unknown key is refused by its name before its value is read
    /// (Issue #2016): a cyclic value does not change the error.
    #[wasm_bindgen_test]
    async fn an_unknown_key_is_refused_before_its_value_is_read() {
        let index = text_index().await;
        let cyclic = js_object(json!({}));
        js_sys::Reflect::set(&cyclic, &JsValue::from_str("self"), &cyclic).unwrap();
        let highlight = nesting(json!({"fields": ["body"]}), "ctx", cyclic);
        let error = search_with_highlight(&index, highlight).await.unwrap_err();
        assert!(
            error.contains("unknown field `ctx` in highlight"),
            "{error}"
        );
    }

    /// An array passed as an options object is still refused, its elements
    /// as unknown keys, now that the copy of its own keys is read (Issue
    /// #2016), as the HTTP gateway refuses a list where it takes an object.
    #[wasm_bindgen_test]
    async fn an_array_as_options_is_refused() {
        let index = suggest_index().await;
        let error = index
            .suggest(
                "body".to_string(),
                "engim".to_string(),
                Some(js_sys::Array::of1(&JsValue::from_f64(1.0)).unchecked_into()),
            )
            .await
            .map(drop)
            .unwrap_err()
            .as_string()
            .unwrap_or_default();
        assert!(error.contains("unknown field `0`"), "{error}");
    }

    /// A getter of an `addEmbedder` config that throws is an error, after
    /// which the schema still takes a config (Issue #2016).
    #[wasm_bindgen_test]
    fn add_embedder_returns_a_throwing_getter_as_an_error() {
        let mut schema = WasmSchema::new();
        let descriptor = js_object(json!({"enumerable": true}));
        js_sys::Reflect::set(
            &descriptor,
            &JsValue::from_str("get"),
            &js_sys::Function::new_no_args("throw new Error('no type');"),
        )
        .unwrap();
        let config = js_object(json!({}));
        js_sys::Object::define_property(&config, &JsValue::from_str("type"), &descriptor);
        assert!(schema.add_embedder("e".to_string(), config.into()).is_err());
        let precomputed = js_object(json!({"type": "precomputed"}));
        assert!(
            schema
                .add_embedder("e".to_string(), precomputed.into())
                .is_ok()
        );
    }

    // ── Sorting and distances (Issue #2143) ────────────────────────────────

    /// A place of the sorting tests: its id, kind and year, how many degrees
    /// north of the center each of its points is, its position in meters from
    /// the origin and its vector.
    type SortPlace = (
        &'static str,
        &'static str,
        i64,
        &'static [f64],
        Option<[f64; 3]>,
        [f64; 2],
    );

    /// The places, in none of the orders the tests expect. "twin" has two
    /// points, and "nowhere" has none.
    const SORT_PLACES: [SortPlace; 6] = [
        (
            "far",
            "cafe",
            2002,
            &[0.1],
            Some([0.0, 0.0, 300.0]),
            [1.0, 0.0],
        ),
        (
            "near",
            "cafe",
            2003,
            &[0.001],
            Some([3.0, 4.0, 0.0]),
            [0.0, 1.0],
        ),
        ("nowhere", "cafe", 2000, &[], None, [0.9, 0.1]),
        (
            "twin",
            "cafe",
            2004,
            &[1.0, 0.05],
            Some([2000.0, 0.0, 0.0]),
            [0.5, 0.5],
        ),
        (
            "mid",
            "cafe",
            2001,
            &[0.01],
            Some([0.0, 30.0, 40.0]),
            [0.6, 0.4],
        ),
        (
            "bar",
            "bar",
            1999,
            &[0.0],
            Some([0.0, 0.0, 0.0]),
            [0.1, 0.9],
        ),
    ];

    const NEAREST_FIRST: [&str; 5] = ["near", "mid", "twin", "far", "nowhere"];
    const FARTHEST_FIRST: [&str; 5] = ["far", "twin", "mid", "near", "nowhere"];
    const BY_YEAR: [&str; 5] = ["nowhere", "mid", "far", "near", "twin"];

    /// The distance in meters of a place from the center.
    fn from_center(id: &str) -> Option<f64> {
        let degrees: f64 = match id {
            "near" => 0.001,
            "mid" => 0.01,
            "twin" => 0.05,
            "far" => 0.1,
            _ => return None,
        };
        Some(6_371_000.0 * degrees.to_radians())
    }

    /// The distance in meters of a place from the origin.
    fn from_origin(id: &str) -> Option<f64> {
        match id {
            "near" => Some(5.0),
            "mid" => Some(50.0),
            "far" => Some(300.0),
            "twin" => Some(2000.0),
            _ => None,
        }
    }

    /// The `sortBy` or `distance` of the field `location` from the center.
    fn by_location() -> serde_json::Value {
        json!({ "field": "location", "center": { "lat": 10, "lon": 30 } })
    }

    /// The `sortBy` or `distance` of the field `position` from the origin.
    fn by_position() -> serde_json::Value {
        json!({ "field": "position", "center": { "x": 0, "y": 0, "z": 0 } })
    }

    async fn sort_index() -> WasmIndex {
        let mut schema = WasmSchema::new();
        schema
            .add_text_field(
                "kind".to_string(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap();
        schema
            .add_integer_field("year".to_string(), None, None, None, None)
            .unwrap();
        schema
            .add_geo_field("location".to_string(), None, None, Some(true), None)
            .unwrap();
        schema
            .add_geo_field("unstored".to_string(), Some(false), None, None, None)
            .unwrap();
        schema
            .add_geo3d_field("position".to_string(), None, None, None, None)
            .unwrap();
        // The callback embeds any query text as [1, 0].
        let config = js_object(json!({ "type": "callback" }));
        let embed = js_sys::Function::new_with_args("text", "return Promise.resolve([1, 0]);");
        js_sys::Reflect::set(&config, &JsValue::from_str("embed"), &embed).unwrap();
        let embedder = "query".to_string();
        schema
            .add_embedder(embedder.clone(), config.into())
            .unwrap();
        schema
            .add_flat_field("vec".to_string(), 2.0, None, Some(embedder), None, None)
            .unwrap();
        let index = WasmIndex::create(Some(schema), None, None, None)
            .await
            .unwrap();
        for (id, kind, year, degrees, position, vec) in SORT_PLACES {
            let mut doc = json!({ "kind": kind, "year": year, "vec": vec });
            if let Some([x, y, z]) = position {
                let point = |d: &f64| json!({ "lat": 10.0 + d, "lon": 30 });
                doc["location"] = degrees.iter().map(point).collect();
                doc["unstored"] = point(&degrees[0]);
                doc["position"] = json!({ "x": x, "y": y, "z": z });
            }
            index
                .put_document(id.to_string(), plain(doc))
                .await
                .unwrap();
            // Two segments, so that the order is merged from both.
            if id == "nowhere" {
                index.commit().await.unwrap();
            }
        }
        index.commit().await.unwrap();
        index
    }

    /// `Index.search` of `query` with only `sortBy` and `distance`; an error
    /// as its string.
    async fn sorted(
        index: &WasmIndex,
        query: &str,
        sort_by: Option<serde_json::Value>,
        distance: Option<serde_json::Value>,
    ) -> Result<serde_json::Value, String> {
        index
            .search(
                query.to_string(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                sort_by.map(js_object),
                distance.map(js_object),
            )
            .await
            .map(results_json)
            .map_err(|e| e.as_string().unwrap_or_default())
    }

    /// The results are those of `ids`, in this order, at the distances that
    /// `expected` gives.
    fn assert_distances(
        results: &serde_json::Value,
        ids: &[&str],
        expected: impl Fn(&str) -> Option<f64>,
    ) {
        let results = results.as_array().unwrap();
        let found: Vec<&str> = results.iter().map(|r| r["id"].as_str().unwrap()).collect();
        assert_eq!(found, ids);
        for (result, id) in results.iter().zip(ids) {
            // The key is there, `null` without a distance.
            let distance = result.get("distance").expect("a result has a distance");
            match expected(id) {
                Some(expected) => {
                    let distance = distance.as_f64().unwrap();
                    assert!((distance - expected).abs() < 1e-6, "{id}: {distance}");
                }
                None => assert!(distance.is_null(), "{id}: {distance}"),
            }
        }
    }

    #[wasm_bindgen_test]
    async fn sort_by_a_center_orders_by_distance() {
        let index = sort_index().await;
        let sort = async |by| sorted(&index, "kind:cafe", Some(by), None).await.unwrap();
        assert_distances(&sort(by_location()).await, &NEAREST_FIRST, from_center);
        // "twin" counts with its closest point, and "nowhere" is still last.
        let mut farthest = by_location();
        farthest["order"] = json!("desc");
        assert_distances(&sort(farthest).await, &FARTHEST_FIRST, from_center);
        // A Geo3d field is measured in a straight line.
        assert_distances(
            &sort(by_position()).await,
            &["near", "mid", "far", "twin", "nowhere"],
            from_origin,
        );
    }

    #[wasm_bindgen_test]
    async fn sort_by_a_field_orders_by_its_value() {
        let index = sort_index().await;
        let mut descending = BY_YEAR;
        descending.reverse();
        for (order, expected) in [
            (json!(null), BY_YEAR),
            (json!("ASC"), BY_YEAR),
            (json!("desc"), descending),
        ] {
            let by = json!({ "field": "year", "order": order, "center": null });
            let results = sorted(&index, "kind:cafe", Some(by), None).await.unwrap();
            assert_distances(&results, &expected, |_| None);
        }
    }

    #[wasm_bindgen_test]
    async fn a_distance_does_not_order_the_results() {
        let index = sort_index().await;
        let plain = sorted(&index, "kind:cafe", None, None).await.unwrap();
        let order: Vec<&str> = plain
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["id"].as_str().unwrap())
            .collect();
        assert_ne!(order, NEAREST_FIRST);
        assert_distances(&plain, &order, |_| None);
        let results = sorted(&index, "kind:cafe", None, Some(by_location()))
            .await
            .unwrap();
        assert_distances(&results, &order, from_center);

        // The distance asked for wins over the one from the sort's center.
        let results = sorted(
            &index,
            "kind:cafe",
            Some(by_location()),
            Some(by_position()),
        )
        .await
        .unwrap();
        assert_distances(&results, &NEAREST_FIRST, from_origin);
    }

    /// The vector searches, which cannot be sorted, take a distance too, and
    /// so do the hits of a group.
    #[wasm_bindgen_test]
    async fn a_vector_search_returns_a_distance() {
        let index = sort_index().await;
        let vec = || "vec".to_string();
        let distance = || Some(js_object(by_location()));
        let limit = Some(3.0);
        let by_vector = index
            .search_vector(vec(), vec![1.0, 0.0], limit, None, None, None, distance())
            .await;
        let by_text = index
            .search_vector_text(vec(), "q".into(), limit, None, None, None, distance())
            .await;
        for response in [by_vector, by_text] {
            let results = results_json(response.unwrap());
            assert_distances(&results, &["far", "nowhere", "mid"], from_center);
        }

        let group_by = Some(js_object(json!({ "field": "kind", "groupSize": 3 })));
        let response = index
            .search_vector(
                vec(),
                vec![1.0, 0.0],
                None,
                None,
                None,
                group_by,
                distance(),
            )
            .await;
        let results = results_json(response.unwrap());
        assert_eq!(results[0]["id"], "far");
        let inner_hits = &results[0]["innerHits"];
        assert_distances(inner_hits, &["nowhere", "mid"], from_center);
    }

    #[wasm_bindgen_test]
    async fn a_sort_by_or_a_distance_it_cannot_use_is_refused() {
        const SHAPE: &str = "must be { lat, lon } for a Geo field or { x, y, z } for a Geo3d field";
        let index = sort_index().await;
        let center = |center: serde_json::Value| json!({ "field": "location", "center": center });
        // Only the sort is given, or only the distance.
        let sorts = [
            (
                json!({ "field": "year", "order": "down" }),
                "Index.search: sortBy.order must be \"asc\" or \"desc\", got \"down\"".to_string(),
            ),
            (
                center(json!({ "lat": 1 })),
                format!("Index.search: sortBy.center {SHAPE}"),
            ),
            (
                center(json!({ "lat": 1, "lon": 2, "x": 3 })),
                format!("Index.search: sortBy.center {SHAPE}"),
            ),
            (
                json!({ "center": { "lat": 1, "lon": 2 } }),
                "Invalid sortBy options: ".to_string(),
            ),
            (
                center(json!("tokyo")),
                "Invalid sortBy options: ".to_string(),
            ),
            (
                json!({ "field": "yaer" }),
                "unknown field 'yaer'".to_string(),
            ),
            (json!({ "field": "location" }), "give a center".to_string()),
            (
                json!({ "field": "unstored", "center": { "lat": 1, "lon": 2 } }),
                "is not stored".to_string(),
            ),
            (
                json!({ "field": "position", "center": { "lat": 1, "lon": 2 } }),
                "is a Geo3d field".to_string(),
            ),
            (
                center(json!({ "lat": 95, "lon": 0 })),
                "latitude must be between -90 and 90, got 95".to_string(),
            ),
        ];
        let distances = [
            (
                json!({ "field": "position", "center": { "x": 1, "y": 2 } }),
                format!("Index.search: distance.center {SHAPE}"),
            ),
            (
                json!({ "field": "location" }),
                "Invalid distance options: ".to_string(),
            ),
            (
                json!({ "field": "year", "center": { "lat": 1, "lon": 2 } }),
                "holds no points".to_string(),
            ),
        ];
        let cases = sorts
            .into_iter()
            .map(|(by, message)| (Some(by), None, message))
            .chain(
                distances
                    .into_iter()
                    .map(|(from, message)| (None, Some(from), message)),
            );
        let mut wrong = Vec::new();
        for (sort_by, distance, message) in cases {
            let label = format!("{sort_by:?}, {distance:?}");
            match sorted(&index, "kind:cafe", sort_by, distance).await {
                Err(error) if error.contains(&message) => {}
                other => wrong.push(format!("{label}: {other:?}, expected {message}")),
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");

        // A query with a vector part is ordered by score.
        let error = sorted(&index, "kind:cafe vec:\"q\"", Some(by_location()), None)
            .await
            .unwrap_err();
        assert!(
            error.contains("cannot be combined with a vector query"),
            "{error}"
        );
    }
}
