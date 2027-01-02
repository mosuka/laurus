//! Python-facing [`Index`] class — the primary entry point for the laurus binding.

use std::path::Path;
use std::sync::Arc;

use crate::convert::{dict_to_document, document_to_dict};
use crate::errors::{
    closed_err, index_dir_err, laurus_err, reload_requires_path_err, with_context,
};
use crate::phrase_suggest::{
    PhraseOptions, phrase_suggest_request, phrase_suggest_response_to_dict,
};
use crate::schema::PySchema;
use crate::search::{
    PyGroupBy, PyLateInteractionRescore, PySearchResponse, build_request_from_py,
    to_py_search_response, track_total_hits_from_py,
};
use crate::sort::{PyDistanceFrom, PySortBy};
use crate::spell_correction::spell_correction_from_py;
use crate::suggest::{SuggestOptions, suggest_request, suggest_response_to_dict};
use laurus::index_dir::IndexDirClaim;
use laurus::{
    CommitPolicy, DEFAULT_GROUP_MAX_BYTES, DEFAULT_GROUP_MAX_RECORDS, Embedder, Engine,
    EngineStats, QueryCacheLimits, Schema, Storage, StorageConfig, StorageFactory, WalSyncPolicy,
};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

// ---------------------------------------------------------------------------
// WalSyncPolicy
// ---------------------------------------------------------------------------

/// Durability policy that controls when Write-Ahead Log (WAL) appends are
/// flushed (`fsync`'d) to durable storage.
///
/// This is a value object wrapping the Rust [`laurus::WalSyncPolicy`]. It is
/// passed to [`Index`] at construction time via the `wal_sync_policy` keyword
/// argument. It trades the durability of an *individual* write against ingest
/// throughput; [`Index.commit`] is always a hard durability barrier regardless
/// of the policy in effect.
///
/// ## Constructing a policy
///
/// ```python
/// import laurus
///
/// # Per-record durability (the default): every append is fsync'd
/// # before it returns. Safest, lowest ingest throughput.
/// policy = laurus.WalSyncPolicy.per_record()
///
/// # Group-commit durability with default thresholds (batch fsyncs).
/// policy = laurus.WalSyncPolicy.group()
///
/// # Group-commit with explicit thresholds and a flush interval.
/// policy = laurus.WalSyncPolicy.group(
///     max_records=4096,
///     max_bytes=4 * 1024 * 1024,
///     max_interval_ms=1000,
/// )
///
/// index = laurus.Index(wal_sync_policy=policy)
/// ```
#[pyclass(name = "WalSyncPolicy")]
#[derive(Clone)]
pub struct PyWalSyncPolicy {
    /// The wrapped Rust durability policy.
    pub inner: WalSyncPolicy,
}

#[pymethods]
impl PyWalSyncPolicy {
    /// Create a per-record durability policy.
    ///
    /// Every WAL append is fsync'd to durable storage before the write call
    /// returns. This is the safest policy and the default behaviour when no
    /// `wal_sync_policy` is supplied to [`Index`], at the cost of the lowest
    /// ingest throughput.
    ///
    /// Returns:
    ///     A `WalSyncPolicy` wrapping `WalSyncPolicy::PerRecord`.
    #[staticmethod]
    pub fn per_record() -> Self {
        Self {
            inner: WalSyncPolicy::PerRecord,
        }
    }

    /// Create a group-commit durability policy.
    ///
    /// WAL appends are batched and fsync'd together once any of the configured
    /// thresholds is reached, rather than one fsync per record. This increases
    /// ingest throughput at the cost of potentially losing the last unsynced
    /// batch on a crash. [`Index.commit`] remains a hard durability barrier,
    /// and [`Index.flush_wal`] forces a flush on demand.
    ///
    /// Args:
    ///     max_records: Flush after this many records accumulate since the last
    ///         flush. Defaults to laurus' built-in
    ///         `DEFAULT_GROUP_MAX_RECORDS` (1024) when `None`.
    ///     max_bytes: Flush after this many bytes accumulate since the last
    ///         flush. Defaults to laurus' built-in `DEFAULT_GROUP_MAX_BYTES`
    ///         (1 MiB) when `None`.
    ///     max_interval_ms: Optional time-based flush interval in milliseconds.
    ///         When set, a background timer flushes the WAL at least this often
    ///         even if the size thresholds have not been reached. When `None`
    ///         (the default) no time-based flushing occurs. `0` runs no timer
    ///         but flushes on every append.
    ///
    /// Returns:
    ///     A `WalSyncPolicy` wrapping `WalSyncPolicy::Group { .. }`.
    #[staticmethod]
    #[pyo3(signature = (max_records=None, max_bytes=None, max_interval_ms=None))]
    pub fn group(
        max_records: Option<usize>,
        max_bytes: Option<usize>,
        max_interval_ms: Option<u64>,
    ) -> Self {
        Self {
            inner: WalSyncPolicy::Group {
                max_records: max_records.unwrap_or(DEFAULT_GROUP_MAX_RECORDS),
                max_bytes: max_bytes.unwrap_or(DEFAULT_GROUP_MAX_BYTES),
                max_interval: max_interval_ms.map(std::time::Duration::from_millis),
            },
        }
    }

    fn __repr__(&self) -> String {
        match self.inner {
            WalSyncPolicy::PerRecord => "WalSyncPolicy.per_record()".to_string(),
            WalSyncPolicy::Group {
                max_records,
                max_bytes,
                max_interval,
            } => format!(
                "WalSyncPolicy.group(max_records={}, max_bytes={}, max_interval_ms={})",
                max_records,
                max_bytes,
                match max_interval {
                    Some(d) => d.as_millis().to_string(),
                    None => "None".to_string(),
                }
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// CommitPolicy
// ---------------------------------------------------------------------------

/// Auto-commit policy that controls when the engine automatically runs the
/// commit ladder during ingestion.
///
/// This is a value object wrapping the Rust [`laurus::CommitPolicy`]. It is
/// passed to [`Index`] at construction time via the `commit_policy` keyword
/// argument. By default the engine commits only when [`Index.commit`] is
/// called explicitly; a non-`manual` policy makes it commit automatically at
/// an ingestion-driven cadence. This is orthogonal to `wal_sync_policy`.
///
/// ## Constructing a policy
///
/// ```python
/// import laurus
///
/// # Manual (the default): the caller drives every commit().
/// policy = laurus.CommitPolicy.manual()
///
/// # Auto-commit after every 1000 applied documents.
/// policy = laurus.CommitPolicy.every_docs(1000)
///
/// index = laurus.Index(commit_policy=policy)
/// ```
#[pyclass(name = "CommitPolicy")]
#[derive(Clone)]
pub struct PyCommitPolicy {
    /// The wrapped Rust auto-commit policy.
    pub inner: CommitPolicy,
}

#[pymethods]
impl PyCommitPolicy {
    /// Create a manual (no auto-commit) policy.
    ///
    /// The engine commits only when [`Index.commit`] is called explicitly.
    /// This is the default when no `commit_policy` is supplied to [`Index`].
    ///
    /// Returns:
    ///     A `CommitPolicy` wrapping `CommitPolicy::Manual`.
    #[staticmethod]
    pub fn manual() -> Self {
        Self {
            inner: CommitPolicy::Manual,
        }
    }

    /// Create an auto-commit-every-`n`-documents policy.
    ///
    /// The engine runs the commit ladder after every `n` applied documents,
    /// across the singular and batch ingest APIs (and every `n` documents
    /// within a single batch). `every_docs(0)` disables auto-commit, which is
    /// equivalent to [`CommitPolicy.manual`].
    ///
    /// Args:
    ///     n: Commit after this many applied documents. `0` disables
    ///         auto-commit.
    ///
    /// Returns:
    ///     A `CommitPolicy` wrapping `CommitPolicy::EveryDocs(n)`.
    #[staticmethod]
    pub fn every_docs(n: usize) -> Self {
        Self {
            inner: CommitPolicy::EveryDocs(n),
        }
    }

    /// Create an auto-commit-every-`ms`-milliseconds policy.
    ///
    /// A background timer runs the commit ladder at least every `ms`
    /// milliseconds while ingestion is in progress. This is the time-based
    /// counterpart of [`CommitPolicy.every_docs`].
    ///
    /// Note:
    ///     This policy is native-only. On the `wasm32` target the engine never
    ///     starts the background timer, so this policy is a documented no-op
    ///     there (the value still constructs).
    ///
    /// Args:
    ///     ms: Commit at least this often, in milliseconds. `0` disables
    ///         auto-commit.
    ///
    /// Returns:
    ///     A `CommitPolicy` wrapping `CommitPolicy::Interval(Duration)`.
    #[staticmethod]
    pub fn interval_ms(ms: u64) -> Self {
        Self {
            inner: CommitPolicy::Interval(std::time::Duration::from_millis(ms)),
        }
    }

    fn __repr__(&self) -> String {
        match self.inner {
            CommitPolicy::Manual => "CommitPolicy.manual()".to_string(),
            CommitPolicy::EveryDocs(n) => format!("CommitPolicy.every_docs({n})"),
            CommitPolicy::Interval(d) => {
                format!("CommitPolicy.interval_ms({})", d.as_millis())
            }
            // `CommitPolicy` is #[non_exhaustive]; a future variant renders
            // generically rather than failing to compile.
            _ => "CommitPolicy(<unknown>)".to_string(),
        }
    }
}

// ---------------------------------------------------------------------------
// QueryCacheLimits
// ---------------------------------------------------------------------------

/// Memory that an index may keep taken with what earlier searches read and
/// computed.
///
/// This is a value object wrapping the Rust [`laurus::QueryCacheLimits`]. It
/// is passed to [`Index`] at construction time via the `query_cache_limits`
/// keyword argument. Both limits are in bytes, for the whole index, and `0`
/// turns the caches off. They are settings of the process, not of the index:
/// they are not stored in it.
///
/// ## Setting the limits
///
/// ```python
/// import laurus
///
/// # Up to 1 GiB of posting lists and term statistics (default: 512 MiB).
/// limits = laurus.QueryCacheLimits(max_cache_memory=1024 * 1024 * 1024)
///
/// index = laurus.Index(query_cache_limits=limits)
/// ```
#[pyclass(name = "QueryCacheLimits")]
#[derive(Clone)]
pub struct PyQueryCacheLimits {
    /// The wrapped Rust limits.
    pub inner: QueryCacheLimits,
}

#[pymethods]
impl PyQueryCacheLimits {
    /// Create the limits. An omitted one keeps its default.
    ///
    /// Args:
    ///     max_cache_memory: Bytes that the posting lists and the statistics
    ///         of the terms searched may take, all segments together. `0`
    ///         turns these caches off. Defaults to 512 MiB when `None`.
    ///     max_filter_cache_memory: Bytes that the documents matched by
    ///         filters may take. `0` turns this cache off. Defaults to
    ///         128 MiB when `None`.
    #[new]
    #[pyo3(signature = (max_cache_memory=None, max_filter_cache_memory=None))]
    pub fn new(max_cache_memory: Option<usize>, max_filter_cache_memory: Option<usize>) -> Self {
        let default = QueryCacheLimits::default();
        Self {
            inner: QueryCacheLimits {
                max_cache_memory: max_cache_memory.unwrap_or(default.max_cache_memory),
                max_filter_cache_memory: max_filter_cache_memory
                    .unwrap_or(default.max_filter_cache_memory),
            },
        }
    }

    /// Bytes that the posting lists and the statistics of the terms searched
    /// may take.
    #[getter]
    pub fn max_cache_memory(&self) -> usize {
        self.inner.max_cache_memory
    }

    /// Bytes that the documents matched by filters may take.
    #[getter]
    pub fn max_filter_cache_memory(&self) -> usize {
        self.inner.max_filter_cache_memory
    }

    fn __repr__(&self) -> String {
        format!(
            "QueryCacheLimits(max_cache_memory={}, max_filter_cache_memory={})",
            self.inner.max_cache_memory, self.inner.max_filter_cache_memory
        )
    }
}

// ---------------------------------------------------------------------------
// Index
// ---------------------------------------------------------------------------

/// Laurus search index — the main entry point for the Python binding.
///
/// ## Creating an index
///
/// ```python
/// import laurus
///
/// # In-memory (ephemeral, great for prototyping)
/// index = laurus.Index()
///
/// # File-based (persistent)
/// schema = laurus.Schema()
/// schema.add_text_field("title")
/// schema.add_text_field("body")
/// schema.add_hnsw_field("embedding", dimension=384)
/// index = laurus.Index(path="./myindex", schema=schema)
/// ```
///
/// ## Adding documents
///
/// ```python
/// index.put_document("doc1", {"title": "Hello", "body": "World"})
/// index.commit()
/// ```
///
/// ## Searching
///
/// ```python
/// # DSL string
/// results = index.search("title:hello", limit=10).results
///
/// # Query object
/// results = index.search(laurus.TermQuery("body", "rust"), limit=5).results
///
/// # Pre-computed vector
/// results = index.search(laurus.VectorQuery("embedding", vec), limit=5).results
///
/// # Hybrid via SearchRequest
/// request = laurus.SearchRequest(
///     lexical_query=laurus.TermQuery("body", "async"),
///     vector_query=laurus.VectorTextQuery("embedding", "concurrent"),
///     fusion=laurus.RRF(k=60.0),
///     limit=3,
/// )
/// results = index.search(request).results
/// ```
#[pyclass(name = "Index")]
pub struct PyIndex {
    engine: Option<Arc<Engine>>,
    rt: Arc<tokio::runtime::Runtime>,
    /// Directory path this index was constructed with, retained so
    /// [`Self::reload`] can reopen the same directory. `None` for an
    /// in-memory index.
    path: Option<String>,
    /// Durability policy this index was constructed with, retained so a
    /// [`Self::reload`] doesn't silently reset it back to the default.
    wal_sync_policy: Option<PyWalSyncPolicy>,
    /// Auto-commit policy this index was constructed with, retained for the
    /// same reason as `wal_sync_policy`.
    commit_policy: Option<PyCommitPolicy>,
    /// Limits of the query caches this index was constructed with, retained
    /// for the same reason as `wal_sync_policy`.
    query_cache_limits: Option<PyQueryCacheLimits>,
    /// Schema of the most recently built `Engine` (construction or
    /// `reload`), used to decide whether [`Self::reload`] can reuse
    /// `last_embedder` instead of rebuilding the embedder(s) from scratch.
    last_schema: Option<Schema>,
    /// Embedder of the most recently built `Engine`, reused by
    /// [`Self::reload`] when `last_schema` matches the freshly-read schema.
    last_embedder: Option<Arc<dyn Embedder>>,
    /// Commit generation of the most recently built `Engine`, used as the
    /// baseline [`Self::reload`] compares against to report whether
    /// anything actually changed.
    last_generation: u64,
}

// Every engine call below releases the GIL via `py.detach`, so two Python
// threads can now hold `&PyIndex` at the same time. pyo3 only enforces
// `Send` on GIL-enabled builds, so assert `Sync` here: a future field that
// isn't `Sync` must not silently break that.
const _: () = {
    const fn assert_sync<T: Sync>() {}
    assert_sync::<PyIndex>();
};

#[pymethods]
impl PyIndex {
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
    ///   index: `schema` must be omitted (`None`) — the persisted schema
    ///   is loaded instead. Passing an explicit `schema` here raises
    ///   `ValueError`, since it would be ambiguous which one should win.
    ///
    /// Args:
    ///     path: Directory path for persistent storage.
    ///           Pass `None` (default) for an ephemeral in-memory index.
    ///     schema: Schema definition. Required (or optional) only when
    ///           *creating* a new index; must be omitted when reopening an
    ///           existing one. If omitted for both an in-memory index and a
    ///           brand-new file-backed one, an empty schema is used.
    ///     wal_sync_policy: Optional [`WalSyncPolicy`] controlling when WAL
    ///           appends are fsync'd. When `None` (the default), laurus uses
    ///           per-record durability (every append is fsync'd before it
    ///           returns).
    ///     commit_policy: Optional [`CommitPolicy`] controlling automatic
    ///           commits during ingestion. When `None` (the default), the
    ///           engine is manual — the caller drives every `commit()`.
    ///
    /// Raises:
    ///     ValueError: if `path` points at an existing index and `schema`
    ///         was also given, if `path` contains an index in the
    ///         pre-existing (pre-Issue-1059) flat layout, if `path` has a
    ///         `store/` but no `schema.toml` (Issue #1560; the store is
    ///         kept, so restoring `schema.toml` opens it again), or if a new
    ///         index's `schema` defines a custom analyzer under a name
    ///         reserved for a built-in analyzer (nothing is written then).
    ///         A failure while *building* the engine (e.g. analyzer
    ///         resolution against a malformed regex, or embedder
    ///         construction) likewise leaves nothing behind -- `schema.toml`
    ///         and `store/` are rolled back to whatever `path` held before
    ///         this call, so retrying with a fixed schema at the same `path`
    ///         works (Issue #1308).
    #[new]
    #[pyo3(signature = (path=None, schema=None, wal_sync_policy=None, commit_policy=None, query_cache_limits=None))]
    pub fn new(
        py: Python,
        path: Option<String>,
        schema: Option<&PySchema>,
        wal_sync_policy: Option<&PyWalSyncPolicy>,
        commit_policy: Option<&PyCommitPolicy>,
        query_cache_limits: Option<&PyQueryCacheLimits>,
    ) -> PyResult<Self> {
        let rt =
            tokio::runtime::Runtime::new().map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        let schema_arg = schema.map(|s| s.inner.clone());
        let wal_sync_policy_inner = wal_sync_policy.map(|p| p.inner);
        let commit_policy_inner = commit_policy.map(|p| p.inner);
        let query_cache_limits_inner = query_cache_limits.map(|l| l.inner);
        let path_for_resolve = path.clone();

        let engine = py.detach(|| -> PyResult<Engine> {
            // A file-backed index's claim is held until the engine is built
            // (Issue #1665).
            let (schema_arg, storage, claim) =
                resolve_storage_and_schema(path_for_resolve.as_deref(), schema_arg)?;

            let mut builder = Engine::builder(storage, schema_arg);
            if let Some(p) = wal_sync_policy_inner {
                builder = builder.wal_sync_policy(p);
            }
            if let Some(p) = commit_policy_inner {
                builder = builder.commit_policy(p);
            }
            if let Some(limits) = query_cache_limits_inner {
                builder = builder.query_cache_limits(limits);
            }

            match rt.block_on(builder.build()) {
                Ok(engine) => {
                    drop(claim);
                    Ok(engine)
                }
                Err(e) => {
                    // A failure here must not leave schema.toml/store/
                    // behind to block a retry (Issue #1308).
                    if let Some(claim) = claim {
                        claim.rollback();
                    }
                    Err(laurus_err(e))
                }
            }
        })?;

        Ok(Self {
            last_schema: Some(engine.schema()),
            last_embedder: Some(engine.embedder()),
            last_generation: engine.commit_generation(),
            engine: Some(Arc::new(engine)),
            rt: Arc::new(rt),
            path,
            wal_sync_policy: wal_sync_policy.cloned(),
            commit_policy: commit_policy.cloned(),
            query_cache_limits: query_cache_limits.cloned(),
        })
    }

    /// Release this index's handle on the underlying engine, deterministically
    /// dropping its storage lock (Issue #1086/#1097) instead of waiting on
    /// CPython's garbage collector.
    ///
    /// Idempotent: calling `close()` more than once is a no-op. Every other
    /// method raises `RuntimeError` after `close()` has been called --
    /// **except** [`Self::reload`], which is documented to work after
    /// `close()` too.
    pub fn close(&mut self, py: Python) {
        let engine = self.engine.take();
        // Dropping the last `Arc<Engine>` releases the storage lock
        // (Issue #1086/#1097), which is blocking I/O -- do it with the GIL
        // released.
        py.detach(|| drop(engine));
    }

    /// Rebuild this index's `Engine` from the directory it was constructed
    /// with, picking up any changes committed by another process since it
    /// was last (re)opened -- without paying the cost of reconstructing the
    /// embedding model(s) when the schema's embedding configuration hasn't
    /// changed.
    ///
    /// Unlike every other method, `reload()` works whether this `Index` is
    /// currently open **or already `close()`d** -- it reopens the same
    /// directory either way. This is deliberate: it lets a caller hold onto
    /// one `Index` object across a full reload cycle instead of having to
    /// construct a new one and swap references, and it means "another
    /// process wrote while I wasn't looking" is exactly what `close()` then
    /// `reload()` naturally expresses.
    ///
    /// # Why the storage lock isn't held continuously across the swap
    ///
    /// Issue #1086's directory lock is a single, process-agnostic exclusive
    /// lock: while it is held, no other `Engine` -- in this process or any
    /// other -- can be built over the same directory. Holding it
    /// continuously across every `reload()` call would therefore be
    /// self-defeating: an external writer could never acquire it in the
    /// first place, so there would be nothing for `reload()` to ever pick
    /// up. `reload()` instead releases the lock and immediately reacquires
    /// it while rebuilding, back to back within this one call. This is safe
    /// from same-process races without any extra locking: `reload()` and
    /// `close()` take `&mut self`, which pyo3 only grants as an *exclusive*
    /// borrow (`PyRefMut`) -- it cannot be acquired while any other method
    /// call (an ordinary `&self` / shared borrow, held for that call's full
    /// duration, GIL released or not) is in flight on this object. A
    /// `reload()`/`close()` that overlaps another in-flight call instead
    /// fails fast with `RuntimeError: Already borrowed`, rather than racing
    /// silently; callers that see this are expected to retry.
    ///
    /// # Embedder reuse
    ///
    /// If the freshly-read schema is identical to the schema of the
    /// previously-built engine, the already-loaded embedder(s) are reused
    /// as-is instead of being reconstructed (which, for `CandleBertEmbedder`
    /// et al., means skipping a fresh HF-cache lookup, safetensors mmap, and
    /// tokenizer load). This comparison is on the *whole* schema, not just
    /// the embedding-relevant subset, so an unrelated schema change (e.g. a
    /// new non-vector field) forfeits this optimization even though it
    /// didn't strictly need to -- a deliberate simplification.
    ///
    /// # Errors
    ///
    /// Raises `ValueError` if this index has no directory (was constructed
    /// with `path=None`). Raises the usual construction errors if rebuilding
    /// the engine fails, including a `RuntimeError` when another call is
    /// creating or opening the index at that moment (Issue #1665); in that
    /// case this index is left `close()`d (the old engine's lock was already
    /// released), anything the rebuild wrote is removed again as by the
    /// constructor, and every cached value needed for a retry (path, schema,
    /// embedder) is preserved, so calling `reload()` again retries cleanly.
    ///
    /// Returns:
    ///     `True` if the commit generation advanced (something was actually
    ///     picked up), `False` if the index was already up to date.
    pub fn reload(&mut self, py: Python) -> PyResult<bool> {
        let path = self.path.clone().ok_or_else(reload_requires_path_err)?;

        // Read the generation off the *live* engine, if there is one, not
        // the `last_generation` cache: a commit made through this same
        // `Index` since it was last (re)opened already advanced the live
        // engine's generation without updating the cache (only `new`/
        // `reload` do that), so comparing against the cache here would
        // wrongly report changes the caller already knows about via their
        // own `commit()` call. Falls back to the cache when already
        // `close()`d, since there's no live engine to read at that point.
        let baseline_generation = self
            .engine
            .as_ref()
            .map_or(self.last_generation, |engine| engine.commit_generation());

        // Release the current engine's storage lock deterministically
        // before rebuilding -- see the doc comment above for why this
        // cannot instead hold the lock across the whole call.
        self.engine = None;

        let last_schema = self.last_schema.clone();
        let last_embedder = self.last_embedder.clone();
        let wal_sync_policy = self.wal_sync_policy.as_ref().map(|p| p.inner);
        let commit_policy = self.commit_policy.as_ref().map(|p| p.inner);
        let query_cache_limits = self.query_cache_limits.as_ref().map(|l| l.inner);
        let rt = self.rt.clone();

        let engine = py.detach(move || -> PyResult<Engine> {
            // Held until the engine is built, as in `new` (Issue #1665).
            let (new_schema, storage, claim) =
                laurus::index_dir::open_or_create(Path::new(&path), None).map_err(index_dir_err)?;

            let reuse_embedder = last_schema.as_ref().is_some_and(|old_schema| {
                schemas_match_for_embedder_reuse(old_schema, &new_schema)
            });

            let mut builder = Engine::builder(storage, new_schema);
            if reuse_embedder && let Some(embedder) = &last_embedder {
                builder = builder.embedder(embedder.clone());
            }
            if let Some(policy) = wal_sync_policy {
                builder = builder.wal_sync_policy(policy);
            }
            if let Some(policy) = commit_policy {
                builder = builder.commit_policy(policy);
            }
            if let Some(limits) = query_cache_limits {
                builder = builder.query_cache_limits(limits);
            }

            match rt.block_on(builder.build()) {
                Ok(engine) => {
                    drop(claim);
                    Ok(engine)
                }
                Err(e) => {
                    // Undo what this call wrote, as `new` does (Issue #1308).
                    claim.rollback();
                    Err(laurus_err(e))
                }
            }
        })?;

        let changed = engine.commit_generation() != baseline_generation;
        self.last_schema = Some(engine.schema());
        self.last_embedder = Some(engine.embedder());
        self.last_generation = engine.commit_generation();
        self.engine = Some(Arc::new(engine));
        Ok(changed)
    }

    /// Return the current commit generation (Issue #1088) in O(1).
    ///
    /// A monotonically increasing counter, persisted across restarts, that
    /// advances by 1 on every commit that actually applied a document
    /// (put/add/delete) since the previous one. Unlike reading
    /// `commit_generation` through [`Self::stats`], this does not scan any
    /// vector fields, so it's cheap to call as often as needed.
    ///
    /// This is a snapshot held in memory by the currently-loaded `Engine`,
    /// not re-read from disk on every call: it only reflects commits made
    /// through *this* `Index` object (confirming that [`Self::reload`] or
    /// your own `commit()` actually advanced the state), not commits made
    /// by another process. Only [`Self::reload`] can pick those up.
    pub fn commit_generation(&self) -> PyResult<u64> {
        Ok(self.engine()?.commit_generation())
    }

    // ── Document CRUD ─────────────────────────────────────────────────────

    /// Index a document, replacing any existing document with the same id.
    ///
    /// Args:
    ///     id: External document identifier (string).
    ///     doc: A `dict` mapping field names to values.
    ///
    /// Call [`commit`] to make the change visible to searches.
    pub fn put_document(&self, py: Python, id: &str, doc: &Bound<PyDict>) -> PyResult<()> {
        let document = dict_to_document(py, doc)?;
        let engine = self.engine()?;
        let id = id.to_string();
        py.detach(|| self.rt.block_on(engine.put_document(&id, document)))
            .map_err(laurus_err)
    }

    /// Append a document version without removing existing versions.
    ///
    /// Laurus supports multiple versions of the same id (chunk-per-document
    /// RAG pattern).  Use [`put_document`] to replace.
    ///
    /// Args:
    ///     id: External document identifier.
    ///     doc: A `dict` mapping field names to values.
    pub fn add_document(&self, py: Python, id: &str, doc: &Bound<PyDict>) -> PyResult<()> {
        let document = dict_to_document(py, doc)?;
        let engine = self.engine()?;
        let id = id.to_string();
        py.detach(|| self.rt.block_on(engine.add_document(&id, document)))
            .map_err(laurus_err)
    }

    /// Index many documents in one call, replacing existing documents by id.
    ///
    /// Batched form of [`put_document`]: the `(id, dict)` pairs are applied
    /// sequentially, in order, with a single WAL fsync for the whole batch.
    /// Duplicate ids within one batch deduplicate exactly like the same puts
    /// issued one by one (the last occurrence wins).
    ///
    /// Args:
    ///     docs: An iterable of `(id, dict)` pairs.
    ///
    /// Fails fast at the first document that cannot be indexed, raising the
    /// exception `put_document` raises for that document (`ValueError` for
    /// a caller's mistake, Issue #1627); its message names the failing
    /// position and id. Documents applied before the failure are **not**
    /// rolled back (retrying the batch is idempotent).
    /// Every pair is converted before any is applied: an entry that is not
    /// a `(str, dict)` tuple raises `TypeError` (`ValueError` for a tuple
    /// that does not hold two elements), and a document that cannot be
    /// converted raises what `put_document` raises for it, each message
    /// starting with `documents[i]: ` (Issue #1630).
    /// Call [`commit`] to make the changes visible to searches.
    pub fn put_documents(&self, py: Python, docs: &Bound<PyAny>) -> PyResult<()> {
        let batch = pairs_to_documents(py, docs)?;
        if batch.is_empty() {
            return Ok(());
        }
        let engine = self.engine()?;
        py.detach(|| self.rt.block_on(engine.put_documents(batch)))
            .map_err(laurus_err)
    }

    /// Append many document versions in one call, without removing existing
    /// versions.
    ///
    /// Batched form of [`add_document`]. Ordering, single-fsync durability,
    /// and fail-fast error semantics match [`put_documents`], but repeated
    /// ids accumulate as separate versions instead of deduplicating.
    ///
    /// Args:
    ///     docs: An iterable of `(id, dict)` pairs.
    pub fn add_documents(&self, py: Python, docs: &Bound<PyAny>) -> PyResult<()> {
        let batch = pairs_to_documents(py, docs)?;
        if batch.is_empty() {
            return Ok(());
        }
        let engine = self.engine()?;
        py.detach(|| self.rt.block_on(engine.add_documents(batch)))
            .map_err(laurus_err)
    }

    /// Retrieve all document versions stored under `id`.
    ///
    /// Returns a list of dicts, one per indexed version.
    pub fn get_documents(&self, py: Python, id: &str) -> PyResult<Vec<Py<PyAny>>> {
        let engine = self.engine()?;
        let id = id.to_string();
        let docs = py
            .detach(|| self.rt.block_on(engine.get_documents(&id)))
            .map_err(laurus_err)?;
        docs.iter().map(|doc| document_to_dict(py, doc)).collect()
    }

    /// Delete all document versions stored under `id`.
    ///
    /// Call [`commit`] to make the deletion visible to searches.
    pub fn delete_documents(&self, py: Python, id: &str) -> PyResult<()> {
        let engine = self.engine()?;
        let id = id.to_string();
        py.detach(|| self.rt.block_on(engine.delete_documents(&id)))
            .map_err(laurus_err)
    }

    /// Flush buffered writes and make all pending changes searchable.
    pub fn commit(&self, py: Python) -> PyResult<()> {
        let engine = self.engine()?;
        py.detach(|| self.rt.block_on(engine.commit()))
            .map_err(laurus_err)
    }

    /// Force any buffered Write-Ahead Log (WAL) appends to be flushed
    /// (`fsync`'d) to durable storage.
    ///
    /// This matters only under a group-commit [`WalSyncPolicy`]
    /// ([`WalSyncPolicy.group`]), where individual appends are batched and not
    /// fsync'd immediately. Under the default per-record policy
    /// ([`WalSyncPolicy.per_record`]) every append is already durable, so this
    /// call is effectively a no-op.
    ///
    /// Durability trade-off: with group commit, a crash can lose the most
    /// recent unsynced batch of appends. Call `flush_wal()` to bound that
    /// window on demand without paying for a full [`commit`], which would also
    /// materialize the in-memory index state. Use `flush_wal()` when you want
    /// the WAL durable but do not yet need the pending changes to be
    /// searchable; use [`commit`] when you need both.
    ///
    /// This call is synchronous and does not make any pending changes
    /// searchable; use [`commit`] for that.
    ///
    /// Raises:
    ///     An exception if the underlying WAL flush fails (for example, an I/O
    ///     error while fsync'ing).
    pub fn flush_wal(&self, py: Python) -> PyResult<()> {
        let engine = self.engine()?;
        py.detach(|| engine.flush_wal()).map_err(laurus_err)
    }

    // ── Search ────────────────────────────────────────────────────────────

    /// Search the index and return a [`SearchResponse`] with the page of
    /// [`SearchResult`] objects and, when asked for, the total hit count.
    ///
    /// `query` may be:
    ///   - A **DSL string** (e.g. `"title:hello"`, `"text_vec:\"memory safety\""`)
    ///   - A **lexical query** object (`TermQuery`, `BooleanQuery`, `GeoDistanceQuery`, …)
    ///   - A **vector query** object (`VectorQuery`, `VectorTextQuery`)
    ///   - A **[`SearchRequest`]** for full control (hybrid, filter, fusion)
    ///
    /// Args:
    ///     query: The query to execute.
    ///     limit: Maximum number of results to return (default 10).
    ///     offset: Pagination offset (default 0).
    ///     highlight: Request highlighted fragments per field (Issue
    ///         #1134). Either a list of field names (`["body"]`) or a dict
    ///         adding `HighlightConfig` knobs (`{"fields": ["body"],
    ///         "max_fragments": 2, "tag": "em"}`). Highlighting follows
    ///         this query, and only `stored: true` text fields can be
    ///         highlighted. `None` (the default) leaves every result's
    ///         `highlights` empty.
    ///     rescore: A `LateInteractionRescore` that reorders the top
    ///         results by late interaction over a multi-vector field
    ///         (Issue #1351). Ignored when `query` is a `SearchRequest`,
    ///         which carries its own.
    ///     group_by: A `GroupBy` that groups the results by a field's value
    ///         (Issue #1297); `limit` and `offset` then count groups.
    ///         Ignored when `query` is a `SearchRequest`, which carries its
    ///         own.
    ///     track_total_hits: How many matches to count for the response's
    ///         `total_hits` (Issue #1472): an `int` from 0 up counts exactly
    ///         up to it, `True` counts every match, and `False` or `None`
    ///         (the default) counts nothing. Counting has a cost, and what
    ///         a total means for vector, hybrid and grouped searches is the
    ///         engine's (`laurus/engine.md`, "Total hits"). Ignored when
    ///         `query` is a `SearchRequest`, which carries its own.
    ///     spell_correction: Correct the spelling of the query string when
    ///         the search finds few documents (Issue #1960): a dict with any
    ///         of the keys `field`, `suggest_below`, `replace_below` and
    ///         the settings of `suggest()` (`num_sug`, `suggest_mode`, ...),
    ///         each left out or `None` keeping its default; `{}` corrects
    ///         with the defaults (`laurus/spelling_correction.md`).
    ///         `language_model` (Issue #2004) orders the collations by an
    ///         n-gram language model over a field of shingles: a dict with
    ///         `field` and any of `smoothing` (as for `suggest_phrase()`),
    ///         `real_word_error_likelihood`, `max_errors`, `gram_size`,
    ///         `separator` and `confidence` (Issue #2019: a collation is
    ///         tried only when it scores above the query as written times
    ///         it; no bound by default, 1 with `readings`). `readings`
    ///         (Issue #2019), with a `language_model`, also suggests each
    ///         word the terms of its field that read as it does, for a
    ///         Japanese word typed with the wrong kanji for its reading,
    ///         on a field that records readings. The
    ///         query must be a DSL string. Ignored when `query` is a
    ///         `SearchRequest`, which carries its own.
    ///     sort_by: A `SortBy` that orders the results by the value of a
    ///         field, or by the distance of its points from a center, instead
    ///         of by score (Issue #2143). It cannot be combined with a vector
    ///         query. Ignored when `query` is a `SearchRequest`, which
    ///         carries its own.
    ///     distance: A `DistanceFrom` that returns with each result the
    ///         distance in meters of a field's points from a center, whatever
    ///         the results are ordered by (Issue #2143). Ignored when `query`
    ///         is a `SearchRequest`, which carries its own.
    ///
    /// Returns:
    ///     A [`SearchResponse`]: `.results` is a list of [`SearchResult`]
    ///     objects with `.id`, `.score`, `.document`, `.highlights`,
    ///     `.group_key`, `.inner_hits`, `.distance`; `.total_hits` is a
    ///     [`TotalHits`]
    ///     when `track_total_hits` asked for one, `None` otherwise; and
    ///     `.spell_correction` is a `SpellCorrectionResult` when
    ///     `spell_correction` asked for one, `None` otherwise.
    ///
    /// Raises:
    ///     `TypeError` or `ValueError` if `track_total_hits` is not `True`,
    ///     `False`, `None` or an integer from 0 to `u64::MAX`, and
    ///     `ValueError` from the engine for `track_total_hits=0`.
    ///     `TypeError` if `spell_correction` is not a dict, `ValueError`
    ///     for a key it does not take, and, naming the key, `TypeError`,
    ///     `OverflowError` or `ValueError` for a value it cannot read or
    ///     the engine refuses; `ValueError` from the engine for a query
    ///     that is not a DSL string. `ValueError` from the engine for a
    ///     `sort_by` or a `distance` it cannot use: a `sort_by` beside a
    ///     vector query, or a field that is unknown, not stored or of another
    ///     kind.
    #[pyo3(signature = (query, *, limit=10, offset=0, highlight=None, rescore=None, group_by=None, track_total_hits=None, spell_correction=None, sort_by=None, distance=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn search(
        &self,
        py: Python,
        query: &Bound<PyAny>,
        limit: usize,
        offset: usize,
        highlight: Option<&Bound<PyAny>>,
        rescore: Option<PyLateInteractionRescore>,
        group_by: Option<PyGroupBy>,
        track_total_hits: Option<&Bound<PyAny>>,
        spell_correction: Option<&Bound<PyAny>>,
        sort_by: Option<PySortBy>,
        distance: Option<PyDistanceFrom>,
    ) -> PyResult<PySearchResponse> {
        let spell_correction = spell_correction.map(spell_correction_from_py).transpose()?;
        let request = build_request_from_py(
            py,
            query,
            limit,
            offset,
            highlight,
            rescore.as_ref(),
            group_by.as_ref(),
            track_total_hits_from_py(track_total_hits)?,
            spell_correction.as_ref(),
            sort_by.as_ref(),
            distance.as_ref(),
        )?;

        let engine = self.engine()?;
        let response = py
            .detach(|| self.rt.block_on(engine.search(request)))
            .map_err(laurus_err)?;

        to_py_search_response(py, response)
    }

    /// Execute multiple independent searches in one call.
    ///
    /// Each query in `queries` is dispatched in parallel on the underlying
    /// tokio runtime via `laurus::Engine::search_batch`. Each entry can
    /// be the same kind of value `search()` accepts: a DSL string, a
    /// `LexicalQuery` / `VectorQuery` / `VectorTextQuery` object, or a
    /// `SearchRequest`. The same `limit` and `offset` are applied to
    /// every query in the batch.
    ///
    /// Args:
    ///     queries: A list of queries to execute. Order is preserved in
    ///         the output.
    ///     limit: Maximum number of results to return per query
    ///         (default 10).
    ///     offset: Pagination offset applied to each query (default 0).
    ///     highlight: Request highlighted fragments per field, applied
    ///         identically to every query in the batch — same format as
    ///         `search`'s `highlight` parameter (Issue #1134).
    ///     group_by: A `GroupBy` applied identically to every query in the
    ///         batch (Issue #1297). A `SearchRequest` entry uses its own.
    ///     track_total_hits: How many matches to count for each query's
    ///         `total_hits`, applied identically to every query in the batch
    ///         and read as `search`'s (Issue #1472). A `SearchRequest` entry
    ///         uses its own.
    ///     spell_correction: Correct the spelling of each query string,
    ///         read as `search`'s (Issue #1960). A `SearchRequest` entry
    ///         uses its own.
    ///     sort_by: A `SortBy` applied identically to every query in the
    ///         batch (Issue #2143). A `SearchRequest` entry uses its own.
    ///     distance: A `DistanceFrom` applied identically to every query in
    ///         the batch (Issue #2143). A `SearchRequest` entry uses its own.
    ///
    /// Returns:
    ///     A list of [`SearchResponse`] objects: `responses[i]` is the
    ///     response for `queries[i]`, with its own `total_hits` and
    ///     `spell_correction`. Empty input returns an empty list without
    ///     invoking the engine.
    ///
    /// Raises:
    ///     The exception `search()` raises for a query that cannot be
    ///     converted or that the engine rejects, its message starting with
    ///     `queries[i]: ` for the query's position `i` (Issue #1627), and
    ///     the exception `search()` raises for `track_total_hits` or
    ///     `spell_correction`.
    ///
    /// Issue [#717](https://github.com/mosuka/laurus/issues/717)
    /// Phase 3b of [#648](https://github.com/mosuka/laurus/issues/648).
    #[pyo3(signature = (queries, *, limit=10, offset=0, highlight=None, group_by=None, track_total_hits=None, spell_correction=None, sort_by=None, distance=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn search_batch(
        &self,
        py: Python,
        queries: &Bound<PyAny>,
        limit: usize,
        offset: usize,
        highlight: Option<&Bound<PyAny>>,
        group_by: Option<PyGroupBy>,
        track_total_hits: Option<&Bound<PyAny>>,
        spell_correction: Option<&Bound<PyAny>>,
        sort_by: Option<PySortBy>,
        distance: Option<PyDistanceFrom>,
    ) -> PyResult<Vec<PySearchResponse>> {
        let track_total_hits = track_total_hits_from_py(track_total_hits)?;
        let spell_correction = spell_correction.map(spell_correction_from_py).transpose()?;
        let queries_seq = queries.try_iter().map_err(|_| {
            PyRuntimeError::new_err(
                "search_batch: expected an iterable of queries (DSL string, Query object, or SearchRequest)",
            )
        })?;

        let mut requests = Vec::new();
        for (index, item) in queries_seq.enumerate() {
            let item = item?;
            // Name the query a conversion error came from, as the engine's
            // errors are (Issue #1627).
            let request = build_request_from_py(
                py,
                &item,
                limit,
                offset,
                highlight,
                None,
                group_by.as_ref(),
                track_total_hits,
                spell_correction.as_ref(),
                sort_by.as_ref(),
                distance.as_ref(),
            )
            .map_err(|e| with_context(py, e, &format!("queries[{index}]")))?;
            requests.push(request);
        }

        if requests.is_empty() {
            return Ok(Vec::new());
        }

        let engine = self.engine()?;
        let batch_results = py
            .detach(|| self.rt.block_on(engine.search_batch(requests)))
            .map_err(laurus_err)?;

        batch_results
            .into_iter()
            .map(|response| to_py_search_response(py, response))
            .collect()
    }

    // ── Schema & stats ────────────────────────────────────────────────────

    /// Return index statistics.
    ///
    /// Returns a dict with keys:
    ///   - `document_count` (int): total indexed documents.
    ///   - `vector_fields` (dict): per-field vector statistics.
    ///   - `commit_generation` (int): monotonically increasing counter,
    ///     persisted across restarts, that advances by 1 on every commit
    ///     that actually applied a document (put/add/delete) since the
    ///     previous one (Issue #1088). Lets a separate process/instance
    ///     reopening this same index directory detect "something changed
    ///     since I last checked" in O(1) instead of hashing the whole
    ///     store directory on a timer. Does not reflect schema changes
    ///     made via `update_field`, and does not advance on a commit with
    ///     nothing new to apply (e.g. an idle auto-commit tick).
    pub fn stats(&self, py: Python) -> PyResult<Py<PyAny>> {
        let engine = self.engine()?;
        let stats: EngineStats = py.detach(|| engine.stats()).map_err(laurus_err)?;
        let dict = PyDict::new(py);
        dict.set_item("document_count", stats.document_count)?;
        let vf = PyDict::new(py);
        for (field, field_stats) in &stats.vector_fields {
            let fd = PyDict::new(py);
            fd.set_item("count", field_stats.vector_count)?;
            fd.set_item("dimension", field_stats.dimension)?;
            vf.set_item(field, fd)?;
        }
        dict.set_item("vector_fields", vf)?;
        dict.set_item("commit_generation", stats.commit_generation)?;
        Ok(dict.into_any().unbind())
    }

    /// Suggest spelling corrections for each word of a text from the terms
    /// of an indexed Text field, as Elasticsearch's term suggester does
    /// (Issue #1945).
    ///
    /// The text is analyzed with the field's analyzer, and each token is
    /// checked against the field's committed terms, all on one snapshot of
    /// the index. The settings have the names of laurus's `SuggestRequest`,
    /// and one left out (or `None`) keeps its default.
    ///
    /// Args:
    ///     field: The indexed Text field whose analyzer analyzes `text`
    ///         and whose terms are suggested. Not `_id`.
    ///     text: The text to correct.
    ///     num_sug: The most suggestions per token, 1 or more (default 5).
    ///     suggest_mode: When a token gets suggestions:
    ///         `"when_not_in_index"` (the default; only a token no
    ///         document holds), `"more_popular"` (only words more
    ///         documents hold than hold the token) or `"always"`, in any
    ///         ASCII case.
    ///     max_edits: The most edits between a suggestion and the token,
    ///         1 or 2 (default 2).
    ///     min_prefix: How many leading code points a suggestion shares
    ///         with the token (default 1).
    ///     max_inspections: How many candidates are kept for each
    ///         suggestion asked for, 1 or more (default 5).
    ///     accuracy: The least score of a suggestion, by `string_distance`
    ///         (`1 - edits / length` by default; default 0.5).
    ///     threshold_frequency: How many documents a suggestion must be
    ///         in: from 1 up, a whole number it must be in more than; below
    ///         1, a fraction of the documents (default 0).
    ///     min_query_length: The shortest token, in code points, that gets
    ///         suggestions (default 4).
    ///     max_query_length: The longest token, in code points, that gets
    ///         suggestions, at least `min_query_length` (no limit by
    ///         default).
    ///     max_query_frequency: The most documents that can hold a token
    ///         that gets suggestions: from 1 up, a whole number; below 1, a
    ///         fraction of the documents (default 0.01).
    ///     comparator: The order of the suggestions: `"noisy_channel"`
    ///         (the default; by a noisy-channel score of the document
    ///         frequency and the edits), `"score"` (by score, then document
    ///         frequency; Lucene's default) or `"frequency"` (by document
    ///         frequency, then score).
    ///     string_distance: The string distance that scores the candidates
    ///         (Issue #1994): `"internal"` (the default; 1 - edits / the
    ///         shorter length), `"damerau_levenshtein"` (the same values),
    ///         `"levenshtein"` (1 - edits / the longer length, a swap two
    ///         edits), `"jaro_winkler"` or `"ngram"`, as Elasticsearch's
    ///         term suggester's `string_distance`.
    ///
    /// Returns:
    ///     A dict `{"tokens": [...]}` with one entry per token, in the
    ///     order the analyzer gives them: `"field"` (Issue #1960),
    ///     `"token"`, its byte offsets in
    ///     the text (`"start_offset"`, `"end_offset"`, in UTF-8) and its
    ///     `"suggestions"`, best first, each a dict with `"word"`,
    ///     `"score"` and `"freq"`. A token without suggestions has an
    ///     empty list; a token is never its own suggestion.
    ///
    /// Raises:
    ///     `ValueError` for a field that is not an indexed Text field, a
    ///     setting out of range, or a mode, comparator or string distance
    ///     name laurus does not read; `OverflowError` for a negative count; `TypeError` for
    ///     a keyword the method does not take.
    #[pyo3(signature = (field, text, *, num_sug=None, suggest_mode=None, max_edits=None, min_prefix=None, max_inspections=None, accuracy=None, threshold_frequency=None, min_query_length=None, max_query_length=None, max_query_frequency=None, comparator=None, string_distance=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn suggest(
        &self,
        py: Python,
        field: String,
        text: String,
        num_sug: Option<u32>,
        suggest_mode: Option<String>,
        max_edits: Option<u32>,
        min_prefix: Option<u32>,
        max_inspections: Option<u32>,
        accuracy: Option<f32>,
        threshold_frequency: Option<f32>,
        min_query_length: Option<u32>,
        max_query_length: Option<u32>,
        max_query_frequency: Option<f32>,
        comparator: Option<String>,
        string_distance: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        let request = suggest_request(
            field,
            text,
            SuggestOptions {
                num_sug,
                suggest_mode,
                max_edits,
                min_prefix,
                max_inspections,
                accuracy,
                threshold_frequency,
                min_query_length,
                max_query_length,
                max_query_frequency,
                comparator,
                string_distance,
            },
        )?;
        let engine = self.engine()?;
        let response = py.detach(|| engine.suggest(request)).map_err(laurus_err)?;
        suggest_response_to_dict(py, &response)
    }

    /// Suggest corrections of a whole text, as Elasticsearch's phrase
    /// suggester does (Issue #2004).
    ///
    /// Each word's candidates come from the terms of an indexed Text field,
    /// and each combination of them is scored by how likely each word was
    /// written for its candidate and how likely the candidates follow each
    /// other in the field. The field must be analyzed with a `shingle`
    /// filter that emits unigrams, so that its terms hold the words and
    /// their runs of words with their frequencies. The settings have the
    /// names of laurus's `PhraseSuggestRequest`, and one left out (or
    /// `None`) keeps its default.
    ///
    /// Args:
    ///     field: The indexed Text field whose terms give the candidates and
    ///         the n-gram frequencies; `text` is analyzed with its analyzer.
    ///         Not `_id`.
    ///     text: The text to correct.
    ///     size: The most suggestions returned, 1 to 100 (default 5).
    ///     gram_size: The largest n-gram scored, 1 or more (default: the
    ///         field's shingle filter's `max_shingle_size`, else 1).
    ///     real_word_error_likelihood: The channel score of a word kept as
    ///         written, above 0 (default 0.95).
    ///     confidence: A suggestion must score above the text as written
    ///         times this, 0 or more (default 1.0); 0 returns the best
    ///         suggestions whatever they score.
    ///     max_errors: The most words a suggestion changes, above 0: from 1,
    ///         a number; below 1, a share of the words, at least 1 (default
    ///         0.5).
    ///     separator: What joins an n-gram's words in the field's terms, the
    ///         shingle filter's `token_separator`, not empty (default a
    ///         space).
    ///     token_limit: A text of this many words or more gets no
    ///         suggestion, 1 to 1000 (default 10).
    ///     smoothing: How an n-gram the field holds rarely or never gets a
    ///         probability: a dict with exactly one of the keys
    ///         `"stupid_backoff"` (`{"discount": 0.4}`, the default),
    ///         `"laplace"` (`{"alpha": 0.5}`) and `"linear_interpolation"`
    ///         (`{"trigram_lambda": ..., "bigram_lambda": ...,
    ///         "unigram_lambda": ...}`). A `discount` or `alpha` left out
    ///         keeps the value shown; the three lambdas are required and
    ///         must sum to 1.
    ///     pre_tag: The tag before each run of changed words in a
    ///         suggestion's `"highlighted"`, with `post_tag`.
    ///     post_tag: The tag after each run, with `pre_tag`.
    ///     num_sug: The most candidates per word, 1 or more (default 5).
    ///     suggest_mode: When a word gets candidates, as for `suggest()`
    ///         (default `"when_not_in_index"`). A word the field holds gets
    ///         none in `"when_not_in_index"`, so a real-word error needs
    ///         `"always"`.
    ///     comparator: The order of a word's candidates before the most
    ///         promising are kept: `"score"` (the default), `"noisy_channel"`
    ///         or `"frequency"`.
    ///     max_edits: As for `suggest()`.
    ///     min_prefix: As for `suggest()`.
    ///     max_inspections: As for `suggest()`.
    ///     accuracy: As for `suggest()`.
    ///     threshold_frequency: As for `suggest()`.
    ///     min_query_length: As for `suggest()`.
    ///     max_query_length: As for `suggest()`.
    ///     max_query_frequency: As for `suggest()`.
    ///     string_distance: As for `suggest()`.
    ///     readings: Also offer each word the terms of the field that
    ///         read as it does, for a Japanese word typed with the wrong
    ///         kanji for its reading (Issue #2019); the field must record
    ///         readings (default False).
    ///
    /// Returns:
    ///     A dict `{"suggestions": [...]}`, best first, each a dict with
    ///     `"text"` (the analyzed words, joined by spaces), `"score"` and
    ///     `"highlighted"` (the text with each run of changed words between
    ///     `pre_tag` and `post_tag`, `None` without them). Only those that
    ///     score above the text as written times `confidence` are returned.
    ///
    /// Raises:
    ///     `ValueError` for a field that is not an indexed Text field, a
    ///     setting out of range, a mode, comparator or string distance name
    ///     laurus does not read, a `pre_tag` without a `post_tag` or the
    ///     reverse, or a malformed `smoothing` (naming the key);
    ///     `TypeError` for a value of the wrong type or a keyword the method
    ///     does not take; `OverflowError` for a negative count.
    #[pyo3(signature = (field, text, *, size=None, gram_size=None, real_word_error_likelihood=None, confidence=None, max_errors=None, separator=None, token_limit=None, smoothing=None, pre_tag=None, post_tag=None, num_sug=None, suggest_mode=None, max_edits=None, min_prefix=None, max_inspections=None, accuracy=None, threshold_frequency=None, min_query_length=None, max_query_length=None, max_query_frequency=None, comparator=None, string_distance=None, readings=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn suggest_phrase(
        &self,
        py: Python,
        field: String,
        text: String,
        size: Option<u32>,
        gram_size: Option<u32>,
        real_word_error_likelihood: Option<f32>,
        confidence: Option<f32>,
        max_errors: Option<f32>,
        separator: Option<String>,
        token_limit: Option<u32>,
        smoothing: Option<&Bound<PyAny>>,
        pre_tag: Option<String>,
        post_tag: Option<String>,
        num_sug: Option<u32>,
        suggest_mode: Option<String>,
        max_edits: Option<u32>,
        min_prefix: Option<u32>,
        max_inspections: Option<u32>,
        accuracy: Option<f32>,
        threshold_frequency: Option<f32>,
        min_query_length: Option<u32>,
        max_query_length: Option<u32>,
        max_query_frequency: Option<f32>,
        comparator: Option<String>,
        string_distance: Option<String>,
        readings: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let request = phrase_suggest_request(
            field,
            text,
            PhraseOptions {
                size,
                gram_size,
                real_word_error_likelihood,
                confidence,
                max_errors,
                separator,
                token_limit,
                smoothing,
                pre_tag,
                post_tag,
                readings,
            },
            SuggestOptions {
                num_sug,
                suggest_mode,
                max_edits,
                min_prefix,
                max_inspections,
                accuracy,
                threshold_frequency,
                min_query_length,
                max_query_length,
                max_query_frequency,
                comparator,
                string_distance,
            },
        )?;
        let engine = self.engine()?;
        let response = py
            .detach(|| engine.suggest_phrase(request))
            .map_err(laurus_err)?;
        phrase_suggest_response_to_dict(py, &response)
    }

    fn __repr__(&self) -> String {
        "Index()".to_string()
    }
}

impl PyIndex {
    /// Return a clone of the underlying engine handle, or `RuntimeError` if
    /// [`Self::close`] has already been called.
    fn engine(&self) -> PyResult<Arc<Engine>> {
        self.engine.clone().ok_or_else(closed_err)
    }
}

// ---------------------------------------------------------------------------
// Batch-ingestion helper
// ---------------------------------------------------------------------------

/// Convert a Python iterable of `(id, dict)` pairs into the engine's
/// `(String, Document)` batch, naming the position of the pair that fails
/// as `documents[i]` (Issue #1630).
///
/// An entry that is not a tuple, an id that is not a `str` or a document
/// that is not a `dict` raises `TypeError`, and a tuple that does not hold
/// two elements raises `ValueError`. A document whose content cannot be
/// converted raises the exception `put_document` raises for it.
fn pairs_to_documents(
    py: Python,
    docs: &Bound<PyAny>,
) -> PyResult<Vec<(String, laurus::Document)>> {
    let iter = docs.try_iter().map_err(|_| {
        PyRuntimeError::new_err(
            "expected an iterable of (id, dict) pairs, e.g. [(\"doc1\", {\"title\": \"...\"}), ...]",
        )
    })?;

    let mut batch = Vec::new();
    for (index, item) in iter.enumerate() {
        let item = item?;
        let context = format!("documents[{index}]");
        let pair = item.cast::<PyTuple>().map_err(|_| {
            PyTypeError::new_err(format!("{context}: expected a (id: str, doc: dict) pair"))
        })?;
        if pair.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "{context}: expected a 2-element (id, doc) pair, got {} elements",
                pair.len()
            )));
        }
        let id: String = pair
            .get_item(0)?
            .extract()
            .map_err(|_| PyTypeError::new_err(format!("{context}: id must be a str")))?;
        let doc = pair.get_item(1)?;
        let doc = doc
            .cast::<PyDict>()
            .map_err(|_| PyTypeError::new_err(format!("{context}: document must be a dict")))?;
        let document = dict_to_document(py, doc).map_err(|e| with_context(py, e, &context))?;
        batch.push((id, document));
    }
    Ok(batch)
}

// ---------------------------------------------------------------------------
// Storage factory helper
// ---------------------------------------------------------------------------

/// Resolve the `(Schema, Storage, IndexDirClaim)` triple for [`PyIndex::new`].
///
/// `path=None` keeps the pre-existing in-memory behavior (schema defaults
/// to empty, no persistence, no conflict checking) and returns `None` for
/// the claim, since nothing is ever written to disk on that path.
/// `path=Some(p)` defers to [`laurus::index_dir::open_or_create`] (which
/// applies the `<p>/schema.toml` + `<p>/store/` convention shared with
/// `laurus-cli`), and returns the directory's claim, which the caller holds
/// until the engine is built and uses to undo the write if the build fails
/// (Issue #1308, #1665).
fn resolve_storage_and_schema(
    path: Option<&str>,
    schema: Option<Schema>,
) -> PyResult<(Schema, Arc<dyn Storage>, Option<IndexDirClaim>)> {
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

// ---------------------------------------------------------------------------
// Module-level functions
// ---------------------------------------------------------------------------

/// Read the persisted commit generation for `path` directly from disk,
/// without building an `Engine` -- no storage lock, no WAL recovery, no
/// embedder loading (Issue #1101).
///
/// Unlike [`PyIndex.reload`], this is not an `Index` method: it works even
/// when no `Index` for `path` has ever been constructed in this process,
/// which is the point -- it lets a caller cheaply decide whether opening
/// (or [`PyIndex.reload`]-ing) the index is worth doing at all.
///
/// Args:
///     path: Directory path of a file-backed index (the same value passed
///         to `Index(path=...)`).
///
/// Returns:
///     `0` if the index exists but nothing has been committed yet.
///
/// Raises:
///     ValueError: if `path` has no persisted schema at all (not a laurus
///         index directory).
#[pyfunction]
pub fn peek_commit_generation(py: Python, path: String) -> PyResult<u64> {
    py.detach(|| laurus::index_dir::peek_commit_generation(Path::new(&path)))
        .map_err(index_dir_err)
}

// ---------------------------------------------------------------------------
// Reload helper
// ---------------------------------------------------------------------------

/// Decide whether [`PyIndex::reload`] can reuse the previously-built
/// embedder instead of reconstructing it from `new_schema`.
///
/// Deliberately compares the *whole* schema (via `Serialize`, since `Schema`
/// has no `PartialEq`) rather than just the embedding-relevant subset: an
/// unrelated schema change (e.g. a new non-vector field) forfeits the reuse
/// optimization even though it didn't strictly need to, but this avoids
/// having to reason about `PerFieldEmbedder`'s field-to-embedder-name
/// routing across a partial schema diff.
fn schemas_match_for_embedder_reuse(old_schema: &Schema, new_schema: &Schema) -> bool {
    serde_json::to_value(old_schema).ok() == serde_json::to_value(new_schema).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schemas_match_for_embedder_reuse_true_when_identical() {
        let schema = Schema::default();
        assert!(schemas_match_for_embedder_reuse(&schema, &schema.clone()));
    }

    #[test]
    fn schemas_match_for_embedder_reuse_false_when_a_field_is_added() {
        let old_schema = Schema::default();
        let new_schema = Schema::builder()
            .add_text_field("title", laurus::lexical::core::field::TextOption::default())
            .build();

        assert!(!schemas_match_for_embedder_reuse(&old_schema, &new_schema));
    }
}
