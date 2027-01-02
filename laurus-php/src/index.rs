//! PHP-facing `Index` class — the primary entry point for the laurus binding.
//!
//! Multi-word parameters are camelCase (`$groupBy`, `$walSyncPolicy`), as
//! everywhere in this binding; see "Parameter names" in the crate docs.
#![allow(non_snake_case)]

use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

use ext_php_rs::convert::FromZval;
use ext_php_rs::prelude::*;
use ext_php_rs::types::{ZendHashTable, Zval};
use ext_php_rs::zend::ce;
use laurus::index_dir::IndexDirClaim;
use laurus::{
    CommitPolicy, DEFAULT_GROUP_MAX_BYTES, DEFAULT_GROUP_MAX_RECORDS, Engine, EngineStats,
    QueryCacheLimits, Storage, StorageConfig, StorageFactory, WalSyncPolicy,
};

use crate::convert::{document_to_hashtable, hashtable_to_document, unsigned_param};
use crate::errors::{closed_err, index_dir_err, laurus_err, with_context};
use crate::phrase_suggest::{
    PhraseOptions, phrase_suggest_request, phrase_suggest_response_to_zval,
};
use crate::schema::PhpSchema;
use crate::search::{
    PhpSearchResponse, build_request_from_php, parse_group_by_option, parse_highlight_option,
    parse_rescore_option, parse_track_total_hits_option, to_php_search_response,
};
use crate::sort::{parse_distance_option, parse_sort_by_option};
use crate::spell_correction::parse_spell_correction;
use crate::suggest::{SuggestOptions, suggest_request, suggest_response_to_zval};

// ---------------------------------------------------------------------------
// WalSyncPolicy
// ---------------------------------------------------------------------------

/// Write-ahead-log (WAL) durability policy (`Laurus\WalSyncPolicy`).
///
/// This is a value object wrapping the Rust [`laurus::WalSyncPolicy`]. It is
/// passed to [`PhpIndex::__construct`] as the optional third argument and
/// controls when the engine forces appended records durable (fsync).
///
/// Construct one with the static factory methods rather than `new`:
///
/// ```php
/// use Laurus\Index;
/// use Laurus\WalSyncPolicy;
///
/// // Per-record durability (the default): every add/put is fsynced before
/// // it returns, so a successful write can never be lost to a crash.
/// $policy = WalSyncPolicy::perRecord();
///
/// // Group commit with the built-in default thresholds.
/// $policy = WalSyncPolicy::group();
///
/// // Group commit with custom thresholds and a 1 s periodic flush.
/// $policy = WalSyncPolicy::group(4096, 4 * 1024 * 1024, 1000);
///
/// $index = new Index(null, null, $policy);
/// ```
#[php_class]
#[php(name = "Laurus\\WalSyncPolicy")]
#[derive(Clone, Copy)]
pub struct PhpWalSyncPolicy {
    /// The wrapped Rust durability policy passed to the engine builder.
    pub inner: WalSyncPolicy,
}

#[php_impl]
impl PhpWalSyncPolicy {
    /// Create a per-record durability policy.
    ///
    /// Every `addDocument` / `putDocument` is fsynced before it returns, so a
    /// successful write can never be lost to a crash. This is the safest policy
    /// and the engine default when no `walSyncPolicy` is supplied to
    /// [`PhpIndex::__construct`], at the cost of the lowest ingest throughput.
    ///
    /// # Returns
    ///
    /// A `WalSyncPolicy` wrapping [`WalSyncPolicy::PerRecord`].
    pub fn per_record() -> Self {
        Self {
            inner: WalSyncPolicy::PerRecord,
        }
    }

    /// Create a group-commit durability policy.
    ///
    /// The engine defers the fsync and amortizes it over a batch: it flushes
    /// when **either** `maxRecords` records **or** `maxBytes` bytes have
    /// accumulated since the last sync (whichever comes first), and
    /// unconditionally at `commit()`. This trades per-record durability for
    /// ingest throughput — a crash can lose the most recent unsynced batch of
    /// appends. `commit()` is still a hard durability barrier, and `flushWal()`
    /// forces a flush on demand.
    ///
    /// # Arguments
    ///
    /// * `maxRecords` - Flush after this many records accumulate since the
    ///   last sync. Defaults to laurus' built-in
    ///   [`DEFAULT_GROUP_MAX_RECORDS`] (1024) when null.
    /// * `maxBytes` - Flush after this many appended bytes accumulate since
    ///   the last sync. Defaults to laurus' built-in
    ///   [`DEFAULT_GROUP_MAX_BYTES`] (1 MiB) when null.
    /// * `maxIntervalMs` - Optional periodic flush interval in milliseconds.
    ///   When provided, the engine runs a background timer that forces the WAL
    ///   durable at least this often so a trailing partial batch under a low
    ///   ingest rate is not left unsynced indefinitely. Null disables the
    ///   timer. `0` runs no timer either, but flushes on every append.
    ///
    /// # Returns
    ///
    /// A `WalSyncPolicy` wrapping [`WalSyncPolicy::Group`].
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if an argument is negative (Issue #1609).
    pub fn group(
        maxRecords: Option<i64>,
        maxBytes: Option<i64>,
        maxIntervalMs: Option<i64>,
    ) -> PhpResult<Self> {
        const CONTEXT: &str = "WalSyncPolicy::group";
        Ok(Self {
            inner: WalSyncPolicy::Group {
                max_records: maxRecords
                    .map(|v| unsigned_param(CONTEXT, "maxRecords", v))
                    .transpose()?
                    .unwrap_or(DEFAULT_GROUP_MAX_RECORDS),
                max_bytes: maxBytes
                    .map(|v| unsigned_param(CONTEXT, "maxBytes", v))
                    .transpose()?
                    .unwrap_or(DEFAULT_GROUP_MAX_BYTES),
                max_interval: maxIntervalMs
                    .map(|v| unsigned_param(CONTEXT, "maxIntervalMs", v))
                    .transpose()?
                    .map(std::time::Duration::from_millis),
            },
        })
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        match self.inner {
            WalSyncPolicy::PerRecord => "WalSyncPolicy.perRecord()".to_string(),
            WalSyncPolicy::Group {
                max_records,
                max_bytes,
                max_interval,
            } => format!(
                "WalSyncPolicy.group(maxRecords={}, maxBytes={}, maxIntervalMs={})",
                max_records,
                max_bytes,
                match max_interval {
                    Some(d) => d.as_millis().to_string(),
                    None => "null".to_string(),
                }
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// CommitPolicy
// ---------------------------------------------------------------------------

/// Auto-commit policy controlling when the engine automatically runs the commit
/// ladder during ingestion.
///
/// By default the engine commits only when `commit()` is called explicitly; a
/// non-`manual` policy makes it commit automatically at an ingestion-driven
/// cadence. This is orthogonal to [`PhpWalSyncPolicy`].
///
/// ```php
/// use Laurus\CommitPolicy;
/// use Laurus\Index;
///
/// // Manual (the default): the caller drives every commit().
/// $policy = CommitPolicy::manual();
///
/// // Auto-commit after every 1000 applied documents.
/// $policy = CommitPolicy::everyDocs(1000);
///
/// $index = new Index(null, null, null, $policy);
/// ```
#[php_class]
#[php(name = "Laurus\\CommitPolicy")]
#[derive(Clone, Copy)]
pub struct PhpCommitPolicy {
    /// The wrapped Rust auto-commit policy passed to the engine builder.
    pub inner: CommitPolicy,
}

#[php_impl]
impl PhpCommitPolicy {
    /// Create a manual (no auto-commit) policy.
    ///
    /// The engine commits only when `commit()` is called explicitly. This is
    /// the engine default when no `commitPolicy` is supplied to
    /// [`PhpIndex::__construct`].
    ///
    /// # Returns
    ///
    /// A `CommitPolicy` wrapping [`CommitPolicy::Manual`].
    pub fn manual() -> Self {
        Self {
            inner: CommitPolicy::Manual,
        }
    }

    /// Create an auto-commit-every-`n`-documents policy.
    ///
    /// The engine runs the commit ladder after every `n` applied documents,
    /// across the singular and batch ingest APIs (and every `n` documents
    /// within a single batch). `everyDocs(0)` disables auto-commit, which is
    /// equivalent to [`PhpCommitPolicy::manual`].
    ///
    /// # Arguments
    ///
    /// * `n` - Commit after this many applied documents. `0` disables
    ///   auto-commit.
    ///
    /// # Returns
    ///
    /// A `CommitPolicy` wrapping [`CommitPolicy::EveryDocs`].
    pub fn every_docs(n: i64) -> Self {
        Self {
            inner: CommitPolicy::EveryDocs(n.max(0) as usize),
        }
    }

    /// Create an auto-commit-every-`ms`-milliseconds policy (#892).
    ///
    /// The engine runs the commit ladder at least every `ms` milliseconds via a
    /// background timer, so a trailing partial batch is flushed even when
    /// ingestion goes idle. This is the time-based counterpart of
    /// [`PhpCommitPolicy::every_docs`].
    ///
    /// # Platform behavior
    ///
    /// Native only: on `wasm32` the engine never starts the timer, so `Interval`
    /// is a documented no-op there. The factory still constructs the value.
    ///
    /// # Arguments
    ///
    /// * `ms` - Commit at least this often, in milliseconds. `0` disables
    ///   auto-commit, and negative values are clamped to `0`.
    ///
    /// # Returns
    ///
    /// A `CommitPolicy` wrapping [`CommitPolicy::Interval`].
    pub fn interval_ms(ms: i64) -> Self {
        Self {
            inner: CommitPolicy::Interval(std::time::Duration::from_millis(ms.max(0) as u64)),
        }
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        match self.inner {
            CommitPolicy::Manual => "CommitPolicy.manual()".to_string(),
            CommitPolicy::EveryDocs(n) => format!("CommitPolicy.everyDocs({n})"),
            CommitPolicy::Interval(d) => {
                format!("CommitPolicy.intervalMs({})", d.as_millis())
            }
            // `CommitPolicy` is #[non_exhaustive]; render a future variant
            // generically rather than failing to compile.
            _ => "CommitPolicy(<unknown>)".to_string(),
        }
    }
}

// ---------------------------------------------------------------------------
// QueryCacheLimits
// ---------------------------------------------------------------------------

/// Memory that an index may keep taken with what earlier searches read and
/// computed (`Laurus\QueryCacheLimits`).
///
/// This is a value object wrapping the Rust [`laurus::QueryCacheLimits`]. It
/// is passed to [`PhpIndex::__construct`] as the optional fifth argument.
/// Both limits are in bytes, for the whole index, and `0` turns the caches
/// off. They are settings of the process, not of the index: they are not
/// stored in it.
///
/// ```php
/// use Laurus\Index;
/// use Laurus\QueryCacheLimits;
///
/// // Up to 1 GiB of posting lists and term statistics (default: 512 MiB).
/// $limits = new QueryCacheLimits(1024 * 1024 * 1024);
///
/// $index = new Index(null, null, null, null, $limits);
/// ```
#[php_class]
#[php(name = "Laurus\\QueryCacheLimits")]
#[derive(Clone, Copy)]
pub struct PhpQueryCacheLimits {
    /// The wrapped Rust limits passed to the engine builder.
    pub inner: QueryCacheLimits,
}

#[php_impl]
impl PhpQueryCacheLimits {
    /// Create the limits. An omitted or null one keeps its default.
    ///
    /// # Arguments
    ///
    /// * `maxCacheMemory` - Bytes that the posting lists and the statistics
    ///   of the terms searched may take, all segments together. `0` turns
    ///   these caches off. Defaults to 512 MiB when null.
    /// * `maxFilterCacheMemory` - Bytes that the documents matched by filters
    ///   may take. `0` turns this cache off. Defaults to 128 MiB when null.
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if an argument is negative.
    pub fn __construct(
        maxCacheMemory: Option<i64>,
        maxFilterCacheMemory: Option<i64>,
    ) -> PhpResult<Self> {
        const CONTEXT: &str = "QueryCacheLimits";
        let default = QueryCacheLimits::default();
        Ok(Self {
            inner: QueryCacheLimits {
                max_cache_memory: maxCacheMemory
                    .map(|v| unsigned_param(CONTEXT, "maxCacheMemory", v))
                    .transpose()?
                    .unwrap_or(default.max_cache_memory),
                max_filter_cache_memory: maxFilterCacheMemory
                    .map(|v| unsigned_param(CONTEXT, "maxFilterCacheMemory", v))
                    .transpose()?
                    .unwrap_or(default.max_filter_cache_memory),
            },
        })
    }

    /// Bytes that the posting lists and the statistics of the terms searched
    /// may take.
    pub fn get_max_cache_memory(&self) -> i64 {
        self.inner.max_cache_memory as i64
    }

    /// Bytes that the documents matched by filters may take.
    pub fn get_max_filter_cache_memory(&self) -> i64 {
        self.inner.max_filter_cache_memory as i64
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "QueryCacheLimits(maxCacheMemory={}, maxFilterCacheMemory={})",
            self.inner.max_cache_memory, self.inner.max_filter_cache_memory
        )
    }
}

// ---------------------------------------------------------------------------
// Index
// ---------------------------------------------------------------------------

/// Laurus search index — the main entry point for the PHP binding
/// (`Laurus\Index`).
///
/// # Creating an index
///
/// ```php
/// use Laurus\Index;
/// use Laurus\Schema;
///
/// // In-memory (ephemeral)
/// $index = new Index();
///
/// // File-based (persistent)
/// $schema = new Schema();
/// $schema->addTextField("title");
/// $index = new Index("./myindex", $schema);
/// ```
///
/// # Searching
///
/// ```php
/// $results = $index->search("title:hello", 10)->getResults();
/// $results = $index->search(new \Laurus\TermQuery("body", "rust"), 5)->getResults();
/// ```
#[php_class]
#[php(name = "Laurus\\Index")]
pub struct PhpIndex {
    engine: RefCell<Option<Arc<Engine>>>,
    rt: Arc<tokio::runtime::Runtime>,
}

#[php_impl]
impl PhpIndex {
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
    ///   index: `schema` must be omitted (null) — the persisted schema is
    ///   loaded instead. Passing an explicit `schema` here throws a
    ///   `ValueError`, since it would be ambiguous which one should win.
    ///
    /// # Arguments
    ///
    /// * `path` - Directory path for persistent storage. Pass null (default)
    ///   for an ephemeral in-memory index.
    /// * `schema` - Schema definition. Required (or optional) only when
    ///   *creating* a new index; must be omitted when reopening an existing
    ///   one. If omitted for both an in-memory index and a brand-new
    ///   file-backed one, an empty schema is used.
    /// * `walSyncPolicy` - Optional [`PhpWalSyncPolicy`] controlling when the
    ///   write-ahead log is forced durable. Defaults to per-record durability
    ///   ([`WalSyncPolicy::PerRecord`]) when null. Use
    ///   [`PhpWalSyncPolicy::group`] for higher-throughput group commit.
    /// * `commitPolicy` - Optional [`PhpCommitPolicy`] controlling automatic
    ///   commits during ingestion. Defaults to manual (caller-driven commits)
    ///   when null. Use [`PhpCommitPolicy::every_docs`] to auto-commit every
    ///   `n` documents.
    /// * `queryCacheLimits` - Optional [`PhpQueryCacheLimits`] limiting the
    ///   memory the query caches take. The defaults apply when null.
    ///
    /// # Exceptions
    ///
    /// Throws a `ValueError` if `path` points at an existing index and
    /// `schema` was also given, if `path` contains an index in the
    /// pre-existing (pre-Issue-1059) flat layout, if `path` has a `store/`
    /// but no `schema.toml` (Issue #1560; the store is kept, so restoring
    /// `schema.toml` opens it again), or if a new index's
    /// `schema` defines a custom analyzer under a name reserved for a
    /// built-in analyzer (nothing is written then). If engine construction
    /// itself then fails (e.g. analyzer resolution against a malformed
    /// regex, embedder construction), whatever this call wrote is rolled
    /// back too: `path` ends up exactly as it was before the call, so a
    /// retry after fixing the schema is not blocked by leftover state
    /// (Issue #1308).
    pub fn __construct(
        path: Option<String>,
        schema: Option<&PhpSchema>,
        walSyncPolicy: Option<&PhpWalSyncPolicy>,
        commitPolicy: Option<&PhpCommitPolicy>,
        queryCacheLimits: Option<&PhpQueryCacheLimits>,
    ) -> PhpResult<Self> {
        let rt = tokio::runtime::Runtime::new()
            .map_err(|e| ext_php_rs::exception::PhpException::from_message(e.to_string()))?;

        let schema_val = schema.map(|php_schema| php_schema.inner.borrow().clone());
        // A file-backed index's claim is held until the engine is built
        // (Issue #1665).
        let (schema_val, storage, claim) = resolve_storage_and_schema(path.as_deref(), schema_val)?;

        let mut builder = Engine::builder(storage, schema_val);
        if let Some(policy) = walSyncPolicy {
            builder = builder.wal_sync_policy(policy.inner);
        }
        if let Some(policy) = commitPolicy {
            builder = builder.commit_policy(policy.inner);
        }
        if let Some(limits) = queryCacheLimits {
            builder = builder.query_cache_limits(limits.inner);
        }

        match rt.block_on(builder.build()) {
            Ok(engine) => {
                drop(claim);
                Ok(Self {
                    engine: RefCell::new(Some(Arc::new(engine))),
                    rt: Arc::new(rt),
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
    /// dropping its storage lock (Issue #1086/#1097) instead of waiting on
    /// PHP's garbage collector's non-deterministic timing.
    ///
    /// Idempotent: calling `close()` more than once is a no-op. Every other
    /// method throws after `close()` has been called.
    pub fn close(&self) {
        self.engine.borrow_mut().take();
    }

    // ── Document CRUD ─────────────────────────────────────────────────────

    /// Index a document, replacing any existing document with the same id.
    ///
    /// Call `commit()` to make the change visible to searches.
    ///
    /// # Arguments
    ///
    /// * `id` - External document identifier (string).
    /// * `doc` - An associative array mapping field names to values.
    pub fn put_document(&self, id: String, doc: &ZendHashTable) -> PhpResult<()> {
        let document = hashtable_to_document(doc)?;
        let engine = self.engine()?;
        self.rt
            .block_on(engine.put_document(&id, document))
            .map_err(laurus_err)
    }

    /// Append a document version without removing existing versions.
    ///
    /// Laurus supports multiple versions of the same id (chunk-per-document
    /// RAG pattern). Use `putDocument()` to replace.
    ///
    /// # Arguments
    ///
    /// * `id` - External document identifier.
    /// * `doc` - An associative array mapping field names to values.
    pub fn add_document(&self, id: String, doc: &ZendHashTable) -> PhpResult<()> {
        let document = hashtable_to_document(doc)?;
        let engine = self.engine()?;
        self.rt
            .block_on(engine.add_document(&id, document))
            .map_err(laurus_err)
    }

    /// Index many documents in one call, replacing existing documents by id.
    ///
    /// Batched form of `putDocument()`: the `[id, doc]` pairs are applied
    /// sequentially, in order, with one WAL fsync for the whole batch.
    /// Duplicate ids within one batch deduplicate exactly like the same puts
    /// issued one by one (the last occurrence wins). Fails fast at the first
    /// document that cannot be indexed, throwing the exception
    /// `putDocument()` throws for that document (`\ValueError` for a
    /// caller's mistake, Issue #1627) with a message naming the failing
    /// position and id; documents applied before the failure are **not**
    /// rolled back (retrying the batch is idempotent).
    ///
    /// Every pair is converted before any is applied: an entry that is not
    /// an `[id, doc]` pair of a string and an array throws `\TypeError`
    /// (`\ValueError` for an array that does not hold two elements), and a
    /// document that cannot be converted throws what `putDocument()` throws
    /// for it, each message starting with `documents[i]: ` (Issue #1630).
    ///
    /// # Arguments
    ///
    /// * `docs` - An array of `[id, doc]` pairs.
    pub fn put_documents(&self, docs: &Zval) -> PhpResult<()> {
        let batch = pairs_to_documents(docs)?;
        if batch.is_empty() {
            return Ok(());
        }
        let engine = self.engine()?;
        self.rt
            .block_on(engine.put_documents(batch))
            .map_err(laurus_err)
    }

    /// Append many document versions in one call, without removing existing
    /// versions.
    ///
    /// Batched form of `addDocument()`. Ordering, single-fsync durability, and
    /// fail-fast error semantics match `putDocuments()`, but repeated ids
    /// accumulate as separate versions instead of deduplicating.
    ///
    /// # Arguments
    ///
    /// * `docs` - An array of `[id, doc]` pairs.
    pub fn add_documents(&self, docs: &Zval) -> PhpResult<()> {
        let batch = pairs_to_documents(docs)?;
        if batch.is_empty() {
            return Ok(());
        }
        let engine = self.engine()?;
        self.rt
            .block_on(engine.add_documents(batch))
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
    /// An array of associative arrays, one per indexed version.
    pub fn get_documents(&self, id: String) -> PhpResult<Zval> {
        let engine = self.engine()?;
        let docs = self
            .rt
            .block_on(engine.get_documents(&id))
            .map_err(laurus_err)?;
        let mut arr = ZendHashTable::new();
        for (i, doc) in docs.iter().enumerate() {
            let ht = document_to_hashtable(doc)?;
            let mut zv = Zval::new();
            zv.set_hashtable(ht);
            arr.insert_at_index(i as i64, zv)
                .map_err(|_| "failed to insert document")?;
        }
        let mut result = Zval::new();
        result.set_hashtable(arr);
        Ok(result)
    }

    /// Delete all document versions stored under `id`.
    ///
    /// Call `commit()` to make the deletion visible to searches.
    ///
    /// # Arguments
    ///
    /// * `id` - External document identifier.
    pub fn delete_documents(&self, id: String) -> PhpResult<()> {
        let engine = self.engine()?;
        self.rt
            .block_on(engine.delete_documents(&id))
            .map_err(laurus_err)
    }

    /// Flush buffered writes and make all pending changes searchable.
    pub fn commit(&self) -> PhpResult<()> {
        let engine = self.engine()?;
        self.rt.block_on(engine.commit()).map_err(laurus_err)
    }

    /// Force the write-ahead log (WAL) durable without materializing the index.
    ///
    /// This synchronously fsyncs any appended-but-unsynced records and returns
    /// once they are on stable storage. It runs directly on the calling thread
    /// (the underlying `Engine::flush_wal` is synchronous), so unlike
    /// `commit()` it does not block on the tokio runtime.
    ///
    /// # Durability trade-off
    ///
    /// This matters only under a group-commit [`PhpWalSyncPolicy`]
    /// ([`PhpWalSyncPolicy::group`]), where individual appends are batched and
    /// not yet durable. Under the default per-record policy
    /// ([`PhpWalSyncPolicy::per_record`]) every append is already durable, so
    /// this call is a cheap no-op-ish flush.
    ///
    /// With group commit a crash can lose the most recent unsynced batch of
    /// appends. Call `flushWal()` to bound that window on demand without paying
    /// the cost of a full `commit()` (which also fsyncs the WAL but additionally
    /// materializes the in-memory index state). Use `flushWal()` when you want
    /// the WAL durable but do not yet need the new documents to be searchable.
    pub fn flush_wal(&self) -> PhpResult<()> {
        self.engine()?.flush_wal().map_err(laurus_err)
    }

    // ── Search ────────────────────────────────────────────────────────────

    /// Search the index and return a `SearchResponse` with the page of
    /// `SearchResult` objects and, when asked for, the total hit count.
    ///
    /// `$query` may be:
    ///   - A **DSL string** (e.g. `"title:hello"`)
    ///   - A **lexical query** object (`TermQuery`, `BooleanQuery`, etc.)
    ///   - A **vector query** object (`VectorQuery`, `VectorTextQuery`)
    ///   - A **`SearchRequest`** for full control
    ///
    /// # Arguments
    ///
    /// * `query` - The query to execute.
    /// * `limit` - Maximum number of results (default: 10).
    /// * `offset` - Pagination offset (default: 0).
    /// * `highlight` - Request highlighted fragments per field (Issue
    ///   #1134): a list of field names or an associative array adding
    ///   `HighlightConfig` knobs. Highlighting follows this query, and only
    ///   `stored: true` text fields can be highlighted.
    /// * `rescore` - `LateInteractionRescore` reordering the top results by
    ///   MaxSim against a multi-vector field (Issue #1351).
    /// * `groupBy` - `GroupBy` grouping the results by a field's value
    ///   (Issue #1297); `$limit` and `$offset` then count groups.
    /// * `trackTotalHits` - How many matches to count for the response's
    ///   `getTotalHits()` (Issue #1472): an int from 0 up counts exactly up
    ///   to it, `true` counts every match, and `false` or `null` (the
    ///   default) counts nothing. Counting has a cost, and what a total
    ///   means for vector, hybrid and grouped searches is the engine's
    ///   (`laurus/engine.md`, "Total hits").
    /// * `spellCorrection` - Correct the spelling of the query string when
    ///   the search finds few documents (Issue #1960): an associative array
    ///   with any of the keys `field`, `suggest_below`, `replace_below` and
    ///   the settings of `suggest` in snake_case (`num_sug`, `suggest_mode`,
    ///   ...), each left out or `null` keeping its default; `[]` corrects
    ///   with the defaults (`laurus/spelling_correction.md`).
    ///   `language_model` (Issue #2004) orders the collations by an n-gram
    ///   language model over a field of shingles: an array with `field` and
    ///   any of `smoothing` (as for `suggestPhrase`),
    ///   `real_word_error_likelihood`, `max_errors`, `gram_size`,
    ///   `separator` and `confidence` (Issue #2019: a collation is tried
    ///   only when it scores above the query as written times it; no bound
    ///   by default, 1 with `readings`). `readings` (Issue #2019), with a
    ///   `language_model`, also suggests each word the terms of its field
    ///   that read as it does, for a Japanese word typed with the wrong
    ///   kanji for its reading, on a field that records readings. The
    ///   query must be a DSL string.
    /// * `sortBy` - `SortBy` ordering the results by the value of a field, or
    ///   by the distance of its points from a center, instead of by score
    ///   (Issue #2143). It cannot be combined with a vector query.
    /// * `distance` - `DistanceFrom` returning with each result the distance
    ///   in meters of a field's points from a center, whatever the results
    ///   are ordered by (Issue #2143).
    ///
    /// When `$query` is a `SearchRequest`, the other arguments are ignored
    /// in favor of the request's own values, though they are still checked.
    ///
    /// # Returns
    ///
    /// A `SearchResponse`: `getResults()` is an array of `SearchResult`
    /// objects; `getTotalHits()` is a `TotalHits` when `$trackTotalHits`
    /// asked for one, null otherwise; and `getSpellCorrection()` is a
    /// `SpellCorrectionResult` when `$spellCorrection` asked for one, null
    /// otherwise.
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if `limit`, `offset` or `trackTotalHits` is
    /// negative (Issue #1609), `\TypeError` if `trackTotalHits` is not
    /// `null`, a bool or an int, and `\ValueError` from the engine for a
    /// `trackTotalHits` of 0 (Issue #1472). Throws `\TypeError` if
    /// `spellCorrection` is not an array, `\ValueError` for a key it does
    /// not take, and, naming the key, `\TypeError` or `\ValueError` for a
    /// value it cannot read or the engine refuses; `\ValueError` from the
    /// engine for a query that is not a DSL string. Throws `\TypeError` if
    /// `sortBy` is not a `SortBy` or `distance` not a `DistanceFrom`, and
    /// `\ValueError` from the engine for one it cannot use: a `sortBy` beside
    /// a vector query, or a field that is unknown, not stored or of another
    /// kind.
    #[php(defaults(limit = 10, offset = 0))]
    #[allow(clippy::too_many_arguments)]
    pub fn search(
        &self,
        query: &Zval,
        limit: i64,
        offset: i64,
        highlight: Option<&ZendHashTable>,
        rescore: Option<&Zval>,
        groupBy: Option<&Zval>,
        trackTotalHits: Option<&Zval>,
        spellCorrection: Option<&Zval>,
        sortBy: Option<&Zval>,
        distance: Option<&Zval>,
    ) -> PhpResult<PhpSearchResponse> {
        let limit = unsigned_param("Index::search", "limit", limit)?;
        let offset = unsigned_param("Index::search", "offset", offset)?;
        let highlight = parse_highlight_option(highlight)?;
        let rescore = parse_rescore_option(rescore)?;
        let group_by = parse_group_by_option(groupBy)?;
        let track_total_hits = parse_track_total_hits_option("Index::search", trackTotalHits)?;
        let spell_correction = parse_spell_correction("Index::search", spellCorrection)?;
        let sort_by = parse_sort_by_option(sortBy)?;
        let distance = parse_distance_option(distance)?;
        let request = build_request_from_php(
            query,
            limit,
            offset,
            highlight.as_ref(),
            rescore.as_ref(),
            group_by.as_ref(),
            track_total_hits,
            spell_correction.as_ref(),
            sort_by.as_ref(),
            distance.as_ref(),
        )?;

        let engine = self.engine()?;
        let response = self
            .rt
            .block_on(engine.search(request))
            .map_err(laurus_err)?;

        Ok(to_php_search_response(response))
    }

    /// Execute multiple independent searches in one call.
    ///
    /// Each entry of `queries` is dispatched in parallel on the
    /// underlying tokio runtime via `laurus::Engine::search_batch`.
    /// The same `limit` and `offset` are applied to every query in the
    /// batch. Each entry accepts the same kinds of values as `search`:
    /// a DSL string, a lexical / vector query object, or a
    /// `SearchRequest`.
    ///
    /// # Arguments
    ///
    /// * `queries` - An array of queries to execute.
    /// * `limit` - Maximum number of results per query (default: 10).
    /// * `offset` - Pagination offset per query (default: 0).
    /// * `highlight` - Request highlighted fragments per field, applied
    ///   identically to every query in the batch — same format as
    ///   `search`'s `$highlight` (Issue #1134).
    /// * `groupBy` - `GroupBy` applied identically to every query in the
    ///   batch (Issue #1297). A `SearchRequest` element uses its own.
    /// * `trackTotalHits` - How many matches to count for each query's
    ///   `getTotalHits()`, applied identically to every query in the batch
    ///   and read as `search`'s (Issue #1472). A `SearchRequest` element
    ///   uses its own.
    /// * `spellCorrection` - Correct the spelling of each query string, read
    ///   as `search`'s (Issue #1960). A `SearchRequest` element uses its own.
    /// * `sortBy` - `SortBy` applied identically to every query in the batch
    ///   (Issue #2143). A `SearchRequest` element uses its own.
    /// * `distance` - `DistanceFrom` applied identically to every query in the
    ///   batch (Issue #2143). A `SearchRequest` element uses its own.
    ///
    /// # Returns
    ///
    /// An array of `SearchResponse` objects: `responses[i]` is the response
    /// for `queries[i]`, with its own `getTotalHits()` and
    /// `getSpellCorrection()`. Empty input returns an empty array without
    /// invoking the engine.
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if `limit`, `offset` or `trackTotalHits` is
    /// negative (Issue #1609), and `\TypeError` if `trackTotalHits` is not
    /// `null`, a bool or an int (Issue #1472), even when `queries` is empty;
    /// likewise what `search` throws for `spellCorrection`, `sortBy` and
    /// `distance`.
    ///
    /// Throws the exception `search` throws for a query that cannot be
    /// converted or that the engine rejects, its message starting with
    /// `queries[i]: ` for the query's position `i` among the elements
    /// (Issue #1627).
    ///
    /// Issue [#720](https://github.com/mosuka/laurus/issues/720)
    /// Phase 3e of [#648](https://github.com/mosuka/laurus/issues/648).
    #[php(defaults(limit = 10, offset = 0))]
    #[allow(clippy::too_many_arguments)]
    pub fn search_batch(
        &self,
        queries: &Zval,
        limit: i64,
        offset: i64,
        highlight: Option<&ZendHashTable>,
        groupBy: Option<&Zval>,
        trackTotalHits: Option<&Zval>,
        spellCorrection: Option<&Zval>,
        sortBy: Option<&Zval>,
        distance: Option<&Zval>,
    ) -> PhpResult<Vec<PhpSearchResponse>> {
        let limit = unsigned_param("Index::searchBatch", "limit", limit)?;
        let offset = unsigned_param("Index::searchBatch", "offset", offset)?;
        let highlight = parse_highlight_option(highlight)?;
        let group_by = parse_group_by_option(groupBy)?;
        let track_total_hits = parse_track_total_hits_option("Index::searchBatch", trackTotalHits)?;
        let spell_correction = parse_spell_correction("Index::searchBatch", spellCorrection)?;
        let sort_by = parse_sort_by_option(sortBy)?;
        let distance = parse_distance_option(distance)?;
        let arr = queries.array().ok_or_else(|| {
            PhpException::from(
                "search_batch: expected an array of queries (DSL string, Query object, or SearchRequest)".to_string(),
            )
        })?;

        if arr.is_empty() {
            return Ok(Vec::new());
        }

        let mut requests = Vec::with_capacity(arr.len());
        for (index, (_, value)) in arr.iter().enumerate() {
            // Name the query a conversion error came from, as the engine's
            // errors are (Issue #1627). The position counts the elements in
            // order, whatever the array's keys.
            let request = build_request_from_php(
                value,
                limit,
                offset,
                highlight.as_ref(),
                None,
                group_by.as_ref(),
                track_total_hits,
                spell_correction.as_ref(),
                sort_by.as_ref(),
                distance.as_ref(),
            )
            .map_err(|e| with_context(e, &format!("queries[{index}]")))?;
            requests.push(request);
        }

        let engine = self.engine()?;
        let batch_results = self
            .rt
            .block_on(engine.search_batch(requests))
            .map_err(laurus_err)?;

        Ok(batch_results
            .into_iter()
            .map(to_php_search_response)
            .collect())
    }

    // ── Schema & stats ────────────────────────────────────────────────────

    /// Return index statistics as an associative array.
    ///
    /// # Returns
    ///
    /// An associative array with keys:
    ///   - `"documentCount"` (int): total indexed documents.
    ///   - `"vectorFields"` (array): per-field vector statistics.
    pub fn stats(&self) -> PhpResult<Zval> {
        let engine = self.engine()?;
        let stats: EngineStats = self
            .rt
            .block_on(async { engine.stats() })
            .map_err(laurus_err)?;

        let mut ht = ZendHashTable::new();
        let mut count_zv = Zval::new();
        count_zv.set_long(stats.document_count as i64);
        ht.insert("documentCount", count_zv)
            .map_err(|_| "failed to insert documentCount")?;

        let mut vf_ht = ZendHashTable::new();
        for (field, field_stats) in &stats.vector_fields {
            let mut fd_ht = ZendHashTable::new();
            let mut count_zv = Zval::new();
            count_zv.set_long(field_stats.vector_count as i64);
            fd_ht
                .insert("count", count_zv)
                .map_err(|_| "failed to insert count")?;
            let mut dim_zv = Zval::new();
            dim_zv.set_long(field_stats.dimension as i64);
            fd_ht
                .insert("dimension", dim_zv)
                .map_err(|_| "failed to insert dimension")?;
            let mut fd_zv = Zval::new();
            fd_zv.set_hashtable(fd_ht);
            vf_ht
                .insert(field.as_str(), fd_zv)
                .map_err(|_| "failed to insert vector field")?;
        }
        let mut vf_zv = Zval::new();
        vf_zv.set_hashtable(vf_ht);
        ht.insert("vectorFields", vf_zv)
            .map_err(|_| "failed to insert vectorFields")?;

        let mut result = Zval::new();
        result.set_hashtable(ht);
        Ok(result)
    }

    /// Suggest spelling corrections for each word of a text from the terms
    /// of an indexed Text field, as Elasticsearch's term suggester does
    /// (Issue #1945).
    ///
    /// ```php
    /// $index->suggest('body', 'serch engne', numSug: 3, suggestMode: 'more_popular');
    /// ```
    ///
    /// The text is analyzed with the field's analyzer, and each token is
    /// checked against the field's committed terms, all on one snapshot of
    /// the index. The other arguments are the settings of laurus's
    /// `SuggestRequest`, in camelCase; one left out, or `null`, keeps its
    /// default. `$suggestMode` is `'when_not_in_index'` (the default; only
    /// a token no document holds), `'more_popular'` (only words more
    /// documents hold than hold the token) or `'always'`, and
    /// `$comparator` is `'noisy_channel'` (the default), `'score'` or
    /// `'frequency'`, and `$stringDistance` (Issue #1994), the measure
    /// that scores the candidates, is `'internal'` (the default),
    /// `'damerau_levenshtein'`, `'levenshtein'`, `'jaro_winkler'` or
    /// `'ngram'`, in any ASCII case.
    ///
    /// # Returns
    ///
    /// An associative array `['tokens' => [...]]` with one entry per token,
    /// in the order the analyzer gives them: `'token'`, its byte offsets in
    /// the text (`'startOffset'`, `'endOffset'`, in UTF-8) and its
    /// `'suggestions'`, best first, each with `'word'`, `'score'` and
    /// `'freq'`. A token without suggestions has an empty array.
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` for a field that is not an indexed Text field,
    /// a setting out of range (a negative count included), or a mode,
    /// comparator or string distance name laurus does not read.
    #[allow(clippy::too_many_arguments)]
    pub fn suggest(
        &self,
        field: String,
        text: String,
        numSug: Option<i64>,
        suggestMode: Option<String>,
        maxEdits: Option<i64>,
        minPrefix: Option<i64>,
        maxInspections: Option<i64>,
        accuracy: Option<f64>,
        thresholdFrequency: Option<f64>,
        minQueryLength: Option<i64>,
        maxQueryLength: Option<i64>,
        maxQueryFrequency: Option<f64>,
        comparator: Option<String>,
        stringDistance: Option<String>,
    ) -> PhpResult<Zval> {
        let request = suggest_request(
            field,
            text,
            SuggestOptions {
                numSug,
                suggestMode,
                maxEdits,
                minPrefix,
                maxInspections,
                accuracy,
                thresholdFrequency,
                minQueryLength,
                maxQueryLength,
                maxQueryFrequency,
                comparator,
                stringDistance,
            },
        )?;
        let engine = self.engine()?;
        let response = engine.suggest(request).map_err(laurus_err)?;
        suggest_response_to_zval(&response)
    }

    /// Suggest corrections of a whole text, as Elasticsearch's phrase
    /// suggester does (Issue #2004).
    ///
    /// ```php
    /// $index->suggestPhrase('title_shingles', 'noble prize', suggestMode: 'always', preTag: '<em>', postTag: '</em>');
    /// ```
    ///
    /// Each word's candidates come from the terms of an indexed Text field,
    /// and each combination of them is scored by how likely each word was
    /// written for its candidate and how likely the candidates follow each
    /// other in the field. The field must be analyzed with a `shingle`
    /// filter that emits unigrams, so that its terms hold the words and
    /// their runs of words with their frequencies. The other arguments are
    /// the settings of laurus's `PhraseSuggestRequest`, in camelCase; one
    /// left out, or `null`, keeps its default: `$size` (1 to 100, default
    /// 5), `$gramSize` (default: the field's shingle filter's
    /// `max_shingle_size`, else 1), `$realWordErrorLikelihood` (default
    /// 0.95), `$confidence` (default 1.0; 0 returns the best suggestions
    /// whatever they score), `$maxErrors` (default 0.5), `$separator`
    /// (default a space), `$tokenLimit` (1 to 1000, default 10),
    /// `$smoothing` (an array with exactly one of the keys
    /// `'stupid_backoff'` (`['discount' => 0.4]`, the default), `'laplace'`
    /// (`['alpha' => 0.5]`) and `'linear_interpolation'`
    /// (`['trigram_lambda' => ..., 'bigram_lambda' => ...,
    /// 'unigram_lambda' => ...]`, all three required)), `$preTag` and
    /// `$postTag` (both or neither), and the spell checker's settings of
    /// `suggest` (`$numSug`, `$suggestMode`, ...; `$comparator` defaults to
    /// `'score'`), and, last, `$readings` (default false; true also offers
    /// each word the terms of the field that read as it does, for a
    /// Japanese word typed with the wrong kanji for its reading, on a
    /// field that records readings; Issue #2019).
    ///
    /// # Returns
    ///
    /// An associative array `['suggestions' => [...]]`, best first, each
    /// with `'text'` (the analyzed words, joined by spaces), `'score'` and
    /// `'highlighted'` (the text with each run of changed words between
    /// `$preTag` and `$postTag`, null without them). Only those that score
    /// above the text as written times `$confidence` are returned.
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` for a field that is not an indexed Text field,
    /// a setting out of range (a negative count included), a mode,
    /// comparator or string distance name laurus does not read, a
    /// `$preTag` without a `$postTag` or the reverse, or a malformed
    /// `$smoothing` key (naming it); `\TypeError` for a `$smoothing` value
    /// of the wrong type.
    #[allow(clippy::too_many_arguments)]
    pub fn suggest_phrase(
        &self,
        field: String,
        text: String,
        size: Option<i64>,
        gramSize: Option<i64>,
        realWordErrorLikelihood: Option<f64>,
        confidence: Option<f64>,
        maxErrors: Option<f64>,
        separator: Option<String>,
        tokenLimit: Option<i64>,
        smoothing: Option<&Zval>,
        preTag: Option<String>,
        postTag: Option<String>,
        numSug: Option<i64>,
        suggestMode: Option<String>,
        maxEdits: Option<i64>,
        minPrefix: Option<i64>,
        maxInspections: Option<i64>,
        accuracy: Option<f64>,
        thresholdFrequency: Option<f64>,
        minQueryLength: Option<i64>,
        maxQueryLength: Option<i64>,
        maxQueryFrequency: Option<f64>,
        comparator: Option<String>,
        stringDistance: Option<String>,
        readings: Option<bool>,
    ) -> PhpResult<Zval> {
        let request = phrase_suggest_request(
            field,
            text,
            PhraseOptions {
                size,
                gramSize,
                realWordErrorLikelihood,
                confidence,
                maxErrors,
                separator,
                tokenLimit,
                smoothing,
                preTag,
                postTag,
                readings,
            },
            SuggestOptions {
                numSug,
                suggestMode,
                maxEdits,
                minPrefix,
                maxInspections,
                accuracy,
                thresholdFrequency,
                minQueryLength,
                maxQueryLength,
                maxQueryFrequency,
                comparator,
                stringDistance,
            },
        )?;
        let engine = self.engine()?;
        let response = engine.suggest_phrase(request).map_err(laurus_err)?;
        phrase_suggest_response_to_zval(&response)
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        "Index()".to_string()
    }
}

impl PhpIndex {
    /// Return a clone of the underlying engine handle, or a `closed_err`
    /// exception if [`Self::close`] has already been called.
    fn engine(&self) -> Result<Arc<Engine>, PhpException> {
        self.engine.borrow().clone().ok_or_else(closed_err)
    }
}

// ---------------------------------------------------------------------------
// Storage factory helper
// ---------------------------------------------------------------------------

/// Convert an array of `[id, doc]` pairs into the engine's
/// `(String, Document)` batch, naming the position of the pair that fails
/// as `documents[i]`, counted in the order of the elements whatever the
/// array's keys (Issue #1630).
///
/// An entry that is not an array, an id that is not a string or a document
/// that is not an array throws `\TypeError`, and an array that does not hold
/// two elements throws `\ValueError`. A document whose content cannot be
/// converted throws the exception `putDocument` throws for it.
///
/// # Arguments
///
/// * `docs` - A PHP array of `[id, doc]` pairs.
fn pairs_to_documents(docs: &Zval) -> PhpResult<Vec<(String, laurus::Document)>> {
    let arr = docs
        .array()
        .ok_or_else(|| PhpException::from("expected an array of [id, doc] pairs".to_string()))?;

    let mut batch = Vec::with_capacity(arr.len());
    for (index, (_, pair_zv)) in arr.iter().enumerate() {
        let context = format!("documents[{index}]");
        let type_error =
            |what: &str| PhpException::new(format!("{context}: {what}"), 0, ce::type_error());
        let pair = pair_zv
            .array()
            .ok_or_else(|| type_error("expected an [id, doc] pair"))?;
        let values: Vec<&Zval> = pair.iter().map(|(_, v)| v).collect();
        if values.len() != 2 {
            return Err(PhpException::new(
                format!(
                    "{context}: expected a 2-element [id, doc] pair, got {} elements",
                    values.len()
                ),
                0,
                ce::value_error(),
            ));
        }
        let id = String::from_zval(values[0]).ok_or_else(|| type_error("id must be a string"))?;
        let doc = values[1]
            .array()
            .ok_or_else(|| type_error("document must be an array"))?;
        let document = hashtable_to_document(doc).map_err(|e| with_context(e, &context))?;
        batch.push((id, document));
    }
    Ok(batch)
}

/// Read the persisted commit generation for `path` directly from disk,
/// without building an `Engine` -- no storage lock, no WAL recovery, no
/// embedder loading (Issue #1101).
///
/// Unlike `Index::stats()`, this is not tied to any `Index` instance: it
/// works even when no `Index` for `path` has ever been constructed in this
/// process, which is the point -- it lets a caller cheaply decide whether
/// opening the index is worth doing at all.
///
/// # Arguments
///
/// * `path` - Directory path of a file-backed index (the same value passed
///   as the first argument to `new Index(...)`).
///
/// # Returns
///
/// `0` if the index exists but nothing has been committed yet.
///
/// # Exceptions
///
/// Throws a `ValueError` if `path` has no persisted schema at all (not a
/// laurus index directory).
#[php_function]
#[php(name = "Laurus\\peek_commit_generation")]
pub fn peek_commit_generation(path: String) -> PhpResult<u64> {
    laurus::index_dir::peek_commit_generation(Path::new(&path)).map_err(index_dir_err)
}

/// Build the PHP function entry for [`peek_commit_generation`], for
/// `lib.rs`'s `#[php_module]` registration.
///
/// `wrap_function!` expands to a reference to a `#[doc(hidden)]` struct
/// that `#[php_function]` generates in *this* module, so it must be called
/// from here rather than from `lib.rs` directly.
pub fn peek_commit_generation_function_entry() -> ext_php_rs::builders::FunctionBuilder<'static> {
    wrap_function!(peek_commit_generation)
}

/// Resolve the `(Schema, Storage)` pair for [`PhpIndex::__construct`].
///
/// `path=None` keeps the pre-existing in-memory behavior (schema defaults
/// to empty, no persistence, no conflict checking). `path=Some(p)` defers
/// to [`laurus::index_dir::open_or_create`], which applies the
/// `<p>/schema.toml` + `<p>/store/` convention shared with `laurus-cli`.
///
/// # Arguments
///
/// * `path` - Optional directory path. `None` means in-memory storage.
/// * `schema` - Schema explicitly passed by the caller, if any, prior to
///   defaulting. Must stay `None` (rather than a defaulted `Schema`) so
///   `open_or_create` can distinguish "no schema passed" from "schema
///   explicitly passed" for its reopen-conflict check.
///
/// # Returns
///
/// The resolved `(Schema, Storage)` pair for the engine builder, plus the
/// directory's [`IndexDirClaim`], which the caller holds until the engine
/// is built and uses to undo whatever `open_or_create` wrote if the build
/// fails (Issue #1308, #1665). `None` for the in-memory path, since nothing
/// is ever written to disk there.
fn resolve_storage_and_schema(
    path: Option<&str>,
    schema: Option<laurus::Schema>,
) -> PhpResult<(laurus::Schema, Arc<dyn Storage>, Option<IndexDirClaim>)> {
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
