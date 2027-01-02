//! Ruby-facing `Index` class — the primary entry point for the laurus binding.

use std::path::Path;
use std::sync::{Arc, RwLock};

use crate::cache_limits::RbQueryCacheLimits;
use crate::commit_policy::RbCommitPolicy;
use crate::convert::{document_to_hash, hash_to_document};
use crate::errors::{closed_err, index_dir_err, laurus_err, with_context};
use crate::gvl::without_gvl;
use crate::phrase_suggest::{phrase_suggest_request, phrase_suggest_response_to_hash};
use crate::schema::RbSchema;
use crate::search::{
    RbSearchResponse, build_request_from_rb, rb_to_group_by, rb_to_highlight_options,
    rb_to_rescore_options, rb_to_track_total_hits, to_rb_search_response,
};
use crate::sort::{rb_to_distance, rb_to_sort_by};
use crate::spell_correction::rb_to_spell_correction;
use crate::suggest::{suggest_request, suggest_response_to_hash};
use crate::wal::RbWalSyncPolicy;
use laurus::index_dir::IndexDirClaim;
use laurus::{Engine, EngineStats, Schema, Storage, StorageConfig, StorageFactory};
use magnus::prelude::*;
use magnus::scan_args::{get_kwargs, scan_args};
use magnus::{Error, RArray, RHash, RModule, Ruby, TryConvert, Value};

// ---------------------------------------------------------------------------
// Index
// ---------------------------------------------------------------------------

/// Laurus search index — the main entry point for the Ruby binding
/// (`Laurus::Index`).
///
/// # Creating an index
///
/// ```ruby
/// require "laurus"
///
/// # In-memory (ephemeral)
/// index = Laurus::Index.new
///
/// # File-based (persistent)
/// schema = Laurus::Schema.new
/// schema.add_text_field("title")
/// index = Laurus::Index.new(path: "./myindex", schema: schema)
/// ```
///
/// # Searching
///
/// ```ruby
/// results = index.search("title:hello", limit: 10).results
/// results = index.search(Laurus::TermQuery.new("body", "rust"), limit: 5).results
/// ```
#[magnus::wrap(class = "Laurus::Index")]
pub struct RbIndex {
    engine: RwLock<Option<Arc<Engine>>>,
    rt: Arc<tokio::runtime::Runtime>,
}

// Every engine call below releases the GVL via `without_gvl`, so two Ruby
// threads can now hold `&RbIndex` at the same time. magnus only requires
// `Send` for a `#[magnus::wrap]` type (`Sync` is checked only for the
// opt-in `frozen_shareable` flag, which this type does not use), so assert
// `Sync` here: a future field that isn't `Sync` must not silently break
// that. `RwLock` (unlike the `RefCell` this replaces) is fine under
// concurrent access from multiple threads.
const _: () = {
    const fn assert_sync<T: Sync>() {}
    assert_sync::<RbIndex>();
};

impl RbIndex {
    /// Create a new index, or reopen an existing one.
    ///
    /// When `path:` is given, the directory follows the same
    /// `<path>/schema.toml` + `<path>/store/` layout `laurus-cli create
    /// index`/`--index-dir` uses, so an index built here can be opened by
    /// the CLI (and vice versa) without any path juggling.
    ///
    /// * If `<path>/schema.toml` does not yet exist, this **creates** a new
    ///   index: the given `schema:` (or an empty one, if omitted) is
    ///   persisted to `<path>/schema.toml`.
    /// * If `<path>/schema.toml` already exists, this **reopens** the
    ///   index: `schema:` must be omitted (`nil`) — the persisted schema is
    ///   loaded instead. Passing an explicit `schema:` here raises
    ///   `ArgumentError`, since it would be ambiguous which one should win.
    ///
    /// # Arguments
    ///
    /// * `args` - Keyword arguments:
    ///   - `path:` (String, optional): Directory path for persistent storage.
    ///     Pass `nil` (default) for an ephemeral in-memory index.
    ///   - `schema:` (Schema, optional): Schema definition. Required (or
    ///     optional) only when *creating* a new index; must be omitted when
    ///     reopening an existing one. If omitted for both an in-memory index
    ///     and a brand-new file-backed one, an empty schema is used.
    ///   - `wal_sync_policy:` (WalSyncPolicy, optional): WAL durability policy.
    ///     Defaults to per-record fsync (highest durability). Pass
    ///     `Laurus::WalSyncPolicy.group(...)` to enable group commit for higher
    ///     write throughput; use `flush_wal` to force durability on demand.
    ///   - `commit_policy:` (CommitPolicy, optional): auto-commit policy.
    ///     Defaults to manual (the caller drives every commit). Pass
    ///     `Laurus::CommitPolicy.every_docs(n)` to auto-commit every `n`
    ///     applied documents.
    ///   - `query_cache_limits:` (QueryCacheLimits, optional): limits of the
    ///     memory the query caches take. Defaults to the engine's.
    ///
    /// # Errors
    ///
    /// Raises a Ruby `ArgumentError` if `path:` points at an existing index
    /// and `schema:` was also given, if `path:` contains an index in the
    /// pre-existing (pre-Issue-1059) flat layout, if `path:` has a `store/`
    /// but no `schema.toml` (Issue #1560; the store is kept, so restoring
    /// `schema.toml` opens it again), or if a new index's
    /// `schema:` defines a custom analyzer under a name reserved for a
    /// built-in analyzer (nothing is written then). A build-time failure
    /// (e.g. analyzer resolution against a malformed regex, embedder
    /// construction) likewise leaves `path:` in the state it was in before
    /// this call -- nothing is left behind to block a retry (Issue #1308).
    fn new(args: &[Value]) -> Result<Self, Error> {
        let ruby = Ruby::get().expect("called from Ruby thread");
        let args = scan_args::<(), (), (), (), RHash, ()>(args)?;
        let kwargs = get_kwargs::<
            _,
            (),
            (
                Option<Option<String>>,
                Option<Option<&RbSchema>>,
                Option<Option<&RbWalSyncPolicy>>,
                Option<Option<&RbCommitPolicy>>,
                Option<Option<&RbQueryCacheLimits>>,
            ),
            (),
        >(
            args.keywords,
            &[],
            &[
                "path",
                "schema",
                "wal_sync_policy",
                "commit_policy",
                "query_cache_limits",
            ],
        )?;
        let (path, schema, wal_sync_policy, commit_policy, query_cache_limits) = kwargs.optional;
        let path = path.flatten();
        let schema_ref = schema.flatten();
        let wal_sync_policy = wal_sync_policy.flatten();
        let commit_policy = commit_policy.flatten();
        let query_cache_limits = query_cache_limits.flatten();

        let rt = tokio::runtime::Runtime::new()
            .map_err(|e| Error::new(ruby.exception_runtime_error(), e.to_string()))?;
        let rt = Arc::new(rt);

        let schema = schema_ref.map(|s| s.inner.borrow().clone());
        // Returns `magnus::Error` (holds a `Value`, so it's `!Send`); must
        // run with the GVL held, before entering `without_gvl` below.
        // A file-backed index's claim is held until the engine is built
        // (Issue #1665); it is `Send`, so it moves into `without_gvl`.
        let (schema, storage, claim) = resolve_storage_and_schema(path.as_deref(), schema)?;
        let wal_sync_policy = wal_sync_policy.map(|p| p.inner);
        let commit_policy = commit_policy.map(|p| p.inner);
        let query_cache_limits = query_cache_limits.map(|l| l.inner);

        let rt_for_build = rt.clone();
        let engine = without_gvl(move || -> Result<Engine, laurus::LaurusError> {
            let mut builder = Engine::builder(storage, schema);
            if let Some(policy) = wal_sync_policy {
                builder = builder.wal_sync_policy(policy);
            }
            if let Some(policy) = commit_policy {
                builder = builder.commit_policy(policy);
            }
            if let Some(limits) = query_cache_limits {
                builder = builder.query_cache_limits(limits);
            }
            // A build failure must not leave schema.toml/store/ behind to
            // block a retry (Issue #1308), so undo exactly what
            // `resolve_storage_and_schema` added above.
            match rt_for_build.block_on(builder.build()) {
                Ok(engine) => {
                    drop(claim);
                    Ok(engine)
                }
                Err(err) => {
                    if let Some(claim) = claim {
                        claim.rollback();
                    }
                    Err(err)
                }
            }
        })
        .map_err(laurus_err)?;

        Ok(Self {
            engine: RwLock::new(Some(Arc::new(engine))),
            rt,
        })
    }

    /// Return a clone of the underlying engine handle, or a `RuntimeError`
    /// if `close` has already been called.
    fn engine(&self) -> Result<Arc<Engine>, Error> {
        self.engine.read().unwrap().clone().ok_or_else(closed_err)
    }

    /// Release this index's handle on the underlying engine, deterministically
    /// dropping its storage lock (Issue #1086/#1097) instead of waiting on
    /// Ruby's garbage collector's non-deterministic timing.
    ///
    /// Idempotent: calling `close` more than once is a no-op. Every other
    /// method raises `RuntimeError` after `close` has been called.
    ///
    /// # Concurrent calls (Issue #1103)
    ///
    /// Unlike the Python binding's `close()`/`reload()`, this method takes
    /// `&self`, not an exclusive borrow -- magnus only ever hands out `&self`
    /// to `#[magnus::wrap]` methods, so there is no borrow-checker mechanism
    /// here to make `close()` wait for an in-flight call on another thread.
    /// If some other thread still holds a cloned `Arc<Engine>` (returned by
    /// [`Self::engine`]) when `close()` runs, this only drops *this* handle's
    /// reference: the storage lock is released once every in-flight call
    /// finishes and drops its own reference, not necessarily by the time
    /// `close()` returns.
    fn close(&self) {
        let engine = self.engine.write().unwrap().take();
        // Dropping the last `Arc<Engine>` releases the storage lock (Issue
        // #1086/#1097), which is blocking I/O -- do it with the GVL
        // released.
        without_gvl(|| drop(engine));
    }

    // ── Document CRUD ─────────────────────────────────────────────────────

    /// Index a document, replacing any existing document with the same id.
    ///
    /// Call `commit` to make the change visible to searches.
    ///
    /// # Arguments
    ///
    /// * `id` - External document identifier (String).
    /// * `doc` - A Hash mapping field names to values.
    fn put_document(&self, id: String, doc: RHash) -> Result<(), Error> {
        let ruby = Ruby::get().expect("called from Ruby thread");
        let document = hash_to_document(&ruby, doc)?;
        let engine = self.engine()?;
        without_gvl(|| self.rt.block_on(engine.put_document(&id, document))).map_err(laurus_err)
    }

    /// Append a document version without removing existing versions.
    ///
    /// Laurus supports multiple versions of the same id (chunk-per-document
    /// RAG pattern). Use `put_document` to replace.
    ///
    /// # Arguments
    ///
    /// * `id` - External document identifier.
    /// * `doc` - A Hash mapping field names to values.
    fn add_document(&self, id: String, doc: RHash) -> Result<(), Error> {
        let ruby = Ruby::get().expect("called from Ruby thread");
        let document = hash_to_document(&ruby, doc)?;
        let engine = self.engine()?;
        without_gvl(|| self.rt.block_on(engine.add_document(&id, document))).map_err(laurus_err)
    }

    /// Index many documents in one call, replacing existing documents by id.
    ///
    /// Batched form of `put_document`: the `[id, hash]` pairs are applied
    /// sequentially, in order, with one WAL fsync for the whole batch.
    /// Duplicate ids within one batch deduplicate exactly like the same puts
    /// issued one by one (the last occurrence wins). Fails fast at the first
    /// document that cannot be indexed, raising the exception
    /// `put_document` raises for that document (`ArgumentError` for a
    /// caller's mistake, Issue #1627) with a message naming the failing
    /// position and id; documents applied before the failure are **not**
    /// rolled back (retrying the batch is idempotent).
    ///
    /// Every pair is converted before any is applied: an entry that is not
    /// an `[id, hash]` pair of a String and a Hash raises `TypeError`
    /// (`ArgumentError` for an Array that does not hold two elements), and a
    /// document that cannot be converted raises what `put_document` raises
    /// for it, each message starting with `documents[i]: ` (Issue #1630).
    ///
    /// # Arguments
    ///
    /// * `docs` - An Array of `[id, hash]` pairs.
    fn put_documents(&self, docs: RArray) -> Result<(), Error> {
        let ruby = Ruby::get().expect("called from Ruby thread");
        let batch = pairs_to_documents(&ruby, docs)?;
        if batch.is_empty() {
            return Ok(());
        }
        let engine = self.engine()?;
        without_gvl(|| self.rt.block_on(engine.put_documents(batch))).map_err(laurus_err)
    }

    /// Append many document versions in one call, without removing existing
    /// versions.
    ///
    /// Batched form of `add_document`. Ordering, single-fsync durability, and
    /// fail-fast error semantics match `put_documents`, but repeated ids
    /// accumulate as separate versions instead of deduplicating.
    ///
    /// # Arguments
    ///
    /// * `docs` - An Array of `[id, hash]` pairs.
    fn add_documents(&self, docs: RArray) -> Result<(), Error> {
        let ruby = Ruby::get().expect("called from Ruby thread");
        let batch = pairs_to_documents(&ruby, docs)?;
        if batch.is_empty() {
            return Ok(());
        }
        let engine = self.engine()?;
        without_gvl(|| self.rt.block_on(engine.add_documents(batch))).map_err(laurus_err)
    }

    /// Retrieve all document versions stored under `id`.
    ///
    /// # Arguments
    ///
    /// * `id` - External document identifier.
    ///
    /// # Returns
    ///
    /// An Array of Hashes, one per indexed version.
    fn get_documents(&self, id: String) -> Result<RArray, Error> {
        let ruby = Ruby::get().expect("called from Ruby thread");
        let engine = self.engine()?;
        let docs =
            without_gvl(|| self.rt.block_on(engine.get_documents(&id))).map_err(laurus_err)?;
        let arr = ruby.ary_new_capa(docs.len());
        for doc in &docs {
            let hash = document_to_hash(&ruby, doc)?;
            arr.push(hash)?;
        }
        Ok(arr)
    }

    /// Delete all document versions stored under `id`.
    ///
    /// Call `commit` to make the deletion visible to searches.
    ///
    /// # Arguments
    ///
    /// * `id` - External document identifier.
    fn delete_documents(&self, id: String) -> Result<(), Error> {
        let engine = self.engine()?;
        without_gvl(|| self.rt.block_on(engine.delete_documents(&id))).map_err(laurus_err)
    }

    /// Flush buffered writes and make all pending changes searchable.
    fn commit(&self) -> Result<(), Error> {
        let engine = self.engine()?;
        without_gvl(|| self.rt.block_on(engine.commit())).map_err(laurus_err)
    }

    /// Force any buffered Write-Ahead Log (WAL) appends to durable storage.
    ///
    /// This is an on-demand durability barrier and runs synchronously (no async
    /// runtime is involved). Its effect depends on the configured
    /// `wal_sync_policy`:
    ///
    /// * Under the default `Laurus::WalSyncPolicy.per_record`, every append is
    ///   already fsync'd as it happens, so this is effectively a no-op.
    /// * Under `Laurus::WalSyncPolicy.group(...)`, appends are buffered and
    ///   their fsync is deferred for throughput; `flush_wal` fsyncs the
    ///   outstanding batch immediately, guaranteeing those records survive a
    ///   crash without waiting for a threshold or the next `commit`.
    ///
    /// Unlike `commit`, this does **not** make pending documents searchable; it
    /// only guarantees their durability in the WAL. Call `commit` to publish
    /// changes to searches.
    ///
    /// # Returns
    ///
    /// `nil` on success, or raises if the underlying fsync fails.
    fn flush_wal(&self) -> Result<(), Error> {
        let engine = self.engine()?;
        without_gvl(|| engine.flush_wal()).map_err(laurus_err)
    }

    // ── Search ────────────────────────────────────────────────────────────

    /// Search the index and return a `SearchResponse` with the page of
    /// `SearchResult` objects and, when asked for, the total hit count.
    ///
    /// `query` may be:
    ///   - A **DSL string** (e.g. `"title:hello"`)
    ///   - A **lexical query** object (`TermQuery`, `BooleanQuery`, etc.)
    ///   - A **vector query** object (`VectorQuery`, `VectorTextQuery`)
    ///   - A **`SearchRequest`** for full control
    ///
    /// # Arguments
    ///
    /// * `args` - Positional and keyword arguments:
    ///   - `query`: The query to execute.
    ///   - `limit:` (Integer, default 10): Maximum number of results.
    ///   - `offset:` (Integer, default 0): Pagination offset.
    ///   - `highlight:` - Request highlighted fragments per field (Issue
    ///     #1134): an Array of field names or a config Hash. Highlighting
    ///     follows this query, and only `stored: true` text fields can be
    ///     highlighted.
    ///   - `rescore:` - `LateInteractionRescore` reordering the top results
    ///     by MaxSim against a multi-vector field (Issue #1351).
    ///   - `group_by:` - `GroupBy` grouping the results by a field's value
    ///     (Issue #1297); `limit:` and `offset:` then count groups.
    ///   - `track_total_hits:` - How many matches to count for the
    ///     response's `total_hits` (Issue #1472): an Integer from 0 up counts
    ///     exactly up to it, `true` counts every match, and `false` or `nil`
    ///     (the default) counts nothing. Counting has a cost, and what a
    ///     total means for vector, hybrid and grouped searches is the
    ///     engine's (`laurus/engine.md`, "Total hits").
    ///   - `spell_correction:` - Correct the spelling of the query string
    ///     when the search finds few documents (Issue #1960): a Hash with any
    ///     of the keys `field`, `suggest_below`, `replace_below` and the
    ///     settings of `suggest` (`num_sug`, `suggest_mode`, ...), as Symbols
    ///     or Strings, each left out or `nil` keeping its default; `{}`
    ///     corrects with the defaults (`laurus/spelling_correction.md`).
    ///     `language_model` (Issue #2004) orders the collations by an n-gram
    ///     language model over a field of shingles: a Hash with `field` and
    ///     any of `smoothing` (as for `suggest_phrase`),
    ///     `real_word_error_likelihood`, `max_errors`, `gram_size`,
    ///     `separator` and `confidence` (Issue #2019: a collation is tried
    ///     only when it scores above the query as written times it; no
    ///     bound by default, 1 with `readings`). `readings` (Issue #2019),
    ///     with a `language_model`, also suggests each word the terms of
    ///     its field that read as it does, for a Japanese word typed with
    ///     the wrong kanji for its reading, on a field that records
    ///     readings. The query must be a DSL string.
    ///   - `sort_by:` - `SortBy` ordering the results by the value of a
    ///     field, or by the distance of its points from a center, instead of
    ///     by score (Issue #2143). It cannot be combined with a vector query.
    ///   - `distance:` - `DistanceFrom` returning with each result the
    ///     distance in meters of a field's points from a center, whatever the
    ///     results are ordered by (Issue #2143).
    ///
    /// When `query` is a `SearchRequest`, the keyword arguments are ignored
    /// in favor of the request's own values.
    ///
    /// # Returns
    ///
    /// A `SearchResponse`: `results` is an Array of `SearchResult` objects;
    /// `total_hits` is a `TotalHits` when `track_total_hits:` asked for
    /// one, `nil` otherwise; and `spell_correction` is a
    /// `SpellCorrectionResult` when `spell_correction:` asked for one, `nil`
    /// otherwise.
    ///
    /// # Errors
    ///
    /// Raises `TypeError` or `ArgumentError` if `track_total_hits:` is not
    /// `true`, `false`, `nil` or an Integer from 0 to `u64::MAX`, and
    /// `ArgumentError` from the engine for `track_total_hits: 0`. Raises
    /// `TypeError` if `spell_correction:` is not a Hash, `ArgumentError` for
    /// a key it does not take, and, naming the key, `TypeError` or
    /// `ArgumentError` for a value it cannot read or the engine refuses;
    /// `ArgumentError` from the engine for a query that is not a DSL string.
    /// Raises `TypeError` if `sort_by:` is not a `SortBy` or `distance:` not
    /// a `DistanceFrom`, and `ArgumentError` from the engine for one it
    /// cannot use: a `sort_by:` beside a vector query, or a field that is
    /// unknown, not stored or of another kind.
    fn search(&self, args: &[Value]) -> Result<RbSearchResponse, Error> {
        let ruby = Ruby::get().expect("called from Ruby thread");
        let args = scan_args::<(Value,), (), (), (), RHash, ()>(args)?;
        let (query,) = args.required;
        // `Option<Option<Value>>`: an explicit `nil` for `highlight:`,
        // `rescore:`, `group_by:`, `track_total_hits:`, `spell_correction:`,
        // `sort_by:` or `distance:` is the same as leaving it out (Issue
        // #1616).
        let kwargs = get_kwargs::<
            _,
            (),
            (
                Option<usize>,
                Option<usize>,
                Option<Option<Value>>,
                Option<Option<Value>>,
                Option<Option<Value>>,
                Option<Option<Value>>,
                Option<Option<Value>>,
                Option<Option<Value>>,
                Option<Option<Value>>,
            ),
            (),
        >(
            args.keywords,
            &[],
            &[
                "limit",
                "offset",
                "highlight",
                "rescore",
                "group_by",
                "track_total_hits",
                "spell_correction",
                "sort_by",
                "distance",
            ],
        )?;
        let (
            limit,
            offset,
            highlight,
            rescore,
            group_by,
            track_total_hits,
            spell_correction,
            sort_by,
            distance,
        ) = kwargs.optional;
        let limit = limit.unwrap_or(10);
        let offset = offset.unwrap_or(0);
        let highlight = highlight
            .flatten()
            .map(|v| rb_to_highlight_options(&ruby, v))
            .transpose()?;
        let rescore = rescore.flatten().map(rb_to_rescore_options).transpose()?;
        let group_by = group_by.flatten().map(rb_to_group_by).transpose()?;
        let track_total_hits = rb_to_track_total_hits(track_total_hits.flatten())?;
        let spell_correction = spell_correction
            .flatten()
            .map(rb_to_spell_correction)
            .transpose()?;
        let sort_by = sort_by.flatten().map(rb_to_sort_by).transpose()?;
        let distance = distance.flatten().map(rb_to_distance).transpose()?;

        let request = build_request_from_rb(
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
        let response =
            without_gvl(|| self.rt.block_on(engine.search(request))).map_err(laurus_err)?;

        Ok(to_rb_search_response(response))
    }

    /// Execute multiple independent searches in one call.
    ///
    /// Each entry in `queries` is dispatched in parallel on the
    /// underlying tokio runtime via `laurus::Engine::search_batch`.
    /// The same `limit:` and `offset:` keyword arguments apply to every
    /// query in the batch. Each entry accepts the same kinds of values
    /// as `search`: a DSL string, a lexical / vector query object, or
    /// a `SearchRequest`.
    ///
    /// # Arguments
    ///
    /// * `args` - Positional and keyword arguments:
    ///   - `queries`: An Array of queries to execute.
    ///   - `limit:` (Integer, default 10): Maximum number of results per query.
    ///   - `offset:` (Integer, default 0): Pagination offset per query.
    ///   - `highlight:` - Request highlighted fragments per field, applied
    ///     identically to every query in the batch — same format as
    ///     `search`'s `highlight:` (Issue #1134).
    ///   - `group_by:` - `GroupBy` applied identically to every query in the
    ///     batch (Issue #1297). A `SearchRequest` entry uses its own.
    ///   - `track_total_hits:` - How many matches to count for each query's
    ///     `total_hits`, applied identically to every query in the batch and
    ///     read as `search`'s (Issue #1472). A `SearchRequest` entry uses its
    ///     own.
    ///   - `spell_correction:` - Correct the spelling of each query string,
    ///     read as `search`'s (Issue #1960). A `SearchRequest` entry uses its
    ///     own.
    ///   - `sort_by:` - `SortBy` applied identically to every query in the
    ///     batch (Issue #2143). A `SearchRequest` entry uses its own.
    ///   - `distance:` - `DistanceFrom` applied identically to every query in
    ///     the batch (Issue #2143). A `SearchRequest` entry uses its own.
    ///
    /// # Returns
    ///
    /// An Array of `SearchResponse` objects: `responses[i]` is the response
    /// for `queries[i]`, with its own `total_hits` and `spell_correction`.
    /// Empty input returns an empty Array without invoking the engine.
    ///
    /// # Errors
    ///
    /// Raises the exception `search` raises for a query that cannot be
    /// converted or that the engine rejects, its message starting with
    /// `queries[i]: ` for the query's position `i` (Issue #1627), and the
    /// exception `search` raises for `track_total_hits:`,
    /// `spell_correction:`, `sort_by:` or `distance:`.
    ///
    /// Issue [#719](https://github.com/mosuka/laurus/issues/719)
    /// Phase 3d of [#648](https://github.com/mosuka/laurus/issues/648).
    fn search_batch(&self, args: &[Value]) -> Result<RArray, Error> {
        let ruby = Ruby::get().expect("called from Ruby thread");
        let args = scan_args::<(Value,), (), (), (), RHash, ()>(args)?;
        let (queries,) = args.required;
        // `Option<Option<Value>>`: an explicit `nil` for `highlight:`,
        // `group_by:`, `track_total_hits:`, `spell_correction:`, `sort_by:`
        // or `distance:` is the same as leaving it out (Issue #1616).
        let kwargs = get_kwargs::<
            _,
            (),
            (
                Option<usize>,
                Option<usize>,
                Option<Option<Value>>,
                Option<Option<Value>>,
                Option<Option<Value>>,
                Option<Option<Value>>,
                Option<Option<Value>>,
                Option<Option<Value>>,
            ),
            (),
        >(
            args.keywords,
            &[],
            &[
                "limit",
                "offset",
                "highlight",
                "group_by",
                "track_total_hits",
                "spell_correction",
                "sort_by",
                "distance",
            ],
        )?;
        let (
            limit,
            offset,
            highlight,
            group_by,
            track_total_hits,
            spell_correction,
            sort_by,
            distance,
        ) = kwargs.optional;
        let limit = limit.unwrap_or(10);
        let offset = offset.unwrap_or(0);
        let highlight = highlight
            .flatten()
            .map(|v| rb_to_highlight_options(&ruby, v))
            .transpose()?;
        let group_by = group_by.flatten().map(rb_to_group_by).transpose()?;
        let track_total_hits = rb_to_track_total_hits(track_total_hits.flatten())?;
        let spell_correction = spell_correction
            .flatten()
            .map(rb_to_spell_correction)
            .transpose()?;
        let sort_by = sort_by.flatten().map(rb_to_sort_by).transpose()?;
        let distance = distance.flatten().map(rb_to_distance).transpose()?;

        let queries_array: RArray = TryConvert::try_convert(queries).map_err(|_| {
            Error::new(
                ruby.exception_arg_error(),
                "search_batch: expected an Array of queries (DSL string, Query object, or SearchRequest)",
            )
        })?;

        if queries_array.is_empty() {
            return Ok(ruby.ary_new());
        }

        let mut requests = Vec::with_capacity(queries_array.len());
        for (index, item) in queries_array.into_iter().enumerate() {
            // Name the query a conversion error came from, as the engine's
            // errors are (Issue #1627).
            let request = build_request_from_rb(
                item,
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
        let batch_results =
            without_gvl(|| self.rt.block_on(engine.search_batch(requests))).map_err(laurus_err)?;

        let responses = ruby.ary_new_capa(batch_results.len());
        for response in batch_results {
            responses.push(ruby.into_value(to_rb_search_response(response)))?;
        }
        Ok(responses)
    }

    // ── Schema & stats ────────────────────────────────────────────────────

    /// Return index statistics.
    ///
    /// # Returns
    ///
    /// A Hash with keys:
    ///   - `"document_count"` (Integer): total indexed documents.
    ///   - `"vector_fields"` (Hash): per-field vector statistics.
    fn stats(&self) -> Result<RHash, Error> {
        let ruby = Ruby::get().expect("called from Ruby thread");
        let engine = self.engine()?;
        let stats: EngineStats = without_gvl(|| engine.stats()).map_err(laurus_err)?;
        let dict = ruby.hash_new();
        dict.aset(ruby.str_new("document_count"), stats.document_count)?;
        let vf = ruby.hash_new();
        for (field, field_stats) in &stats.vector_fields {
            let fd = ruby.hash_new();
            fd.aset(ruby.str_new("count"), field_stats.vector_count)?;
            fd.aset(ruby.str_new("dimension"), field_stats.dimension)?;
            vf.aset(ruby.str_new(field), fd)?;
        }
        dict.aset(ruby.str_new("vector_fields"), vf)?;
        Ok(dict)
    }

    /// Suggest spelling corrections for each word of a text from the terms
    /// of an indexed Text field, as Elasticsearch's term suggester does
    /// (Issue #1945).
    ///
    /// ```ruby
    /// index.suggest("body", "serch engne", num_sug: 3, suggest_mode: "more_popular")
    /// ```
    ///
    /// The text is analyzed with the field's analyzer, and each token is
    /// checked against the field's committed terms, all on one snapshot of
    /// the index. The keywords are the settings of laurus's
    /// `SuggestRequest`: `num_sug:`, `suggest_mode:`, `max_edits:`,
    /// `min_prefix:`, `max_inspections:`, `accuracy:`,
    /// `threshold_frequency:`, `min_query_length:`, `max_query_length:`,
    /// `max_query_frequency:`, `comparator:` and `string_distance:` (Issue
    /// #1994: `"internal"`, the default, `"damerau_levenshtein"`,
    /// `"levenshtein"`, `"jaro_winkler"` or `"ngram"`, the measure that
    /// scores the candidates); one left out, or `nil`, keeps its default.
    ///
    /// # Returns
    ///
    /// A Hash `{"tokens" => [...]}` with one entry per token, in the order
    /// the analyzer gives them: `"field"` (Issue #1960), `"token"`, its byte
    /// offsets in the text
    /// (`"start_offset"`, `"end_offset"`, in UTF-8) and its
    /// `"suggestions"`, best first, each a Hash with `"word"`, `"score"`
    /// and `"freq"`. A token without suggestions has an empty Array.
    ///
    /// # Errors
    ///
    /// Raises `ArgumentError` for a field that is not an indexed Text
    /// field, a setting out of range (a count that is negative or past
    /// 4294967295 included), a mode, comparator or string distance name
    /// laurus does not read, or a keyword the method does not take; `TypeError` for a value
    /// of the wrong type (a count that is not an Integer included).
    fn suggest(&self, args: &[Value]) -> Result<RHash, Error> {
        let args = scan_args::<(String, String), (), (), (), RHash, ()>(args)?;
        let (field, text) = args.required;
        let request = suggest_request(field, text, args.keywords)?;
        let engine = self.engine()?;
        let response = without_gvl(|| engine.suggest(request)).map_err(laurus_err)?;
        suggest_response_to_hash(&response)
    }

    /// Suggest corrections of a whole text, as Elasticsearch's phrase
    /// suggester does (Issue #2004).
    ///
    /// ```ruby
    /// index.suggest_phrase("title_shingles", "noble prize", suggest_mode: "always",
    ///                      pre_tag: "<em>", post_tag: "</em>")
    /// ```
    ///
    /// Each word's candidates come from the terms of an indexed Text field,
    /// and each combination of them is scored by how likely each word was
    /// written for its candidate and how likely the candidates follow each
    /// other in the field. The field must be analyzed with a `shingle`
    /// filter that emits unigrams, so that its terms hold the words and
    /// their runs of words with their frequencies. The keywords are the
    /// settings of laurus's `PhraseSuggestRequest`: `size:` (1 to 100,
    /// default 5), `gram_size:` (default: the field's shingle filter's
    /// `max_shingle_size`, else 1), `real_word_error_likelihood:` (default
    /// 0.95), `confidence:` (default 1.0; 0 returns the best suggestions
    /// whatever they score), `max_errors:` (default 0.5), `separator:`
    /// (default a space), `token_limit:` (1 to 1000, default 10),
    /// `smoothing:` (a Hash with exactly one of the keys `stupid_backoff`
    /// (`{ discount: 0.4 }`, the default), `laplace` (`{ alpha: 0.5 }`) and
    /// `linear_interpolation` (`{ trigram_lambda:, bigram_lambda:,
    /// unigram_lambda: }`, all three required)), `pre_tag:` and `post_tag:`
    /// (both or neither), `readings:` (default false; true also offers
    /// each word the terms of the field that read as it does, for a
    /// Japanese word typed with the wrong kanji for its reading, on a
    /// field that records readings; Issue #2019), and the spell checker's
    /// settings of `suggest`
    /// (`num_sug:`, `suggest_mode:`, ...; `comparator:` defaults to
    /// `"score"`); one left out, or `nil`, keeps its default.
    ///
    /// # Returns
    ///
    /// A Hash `{"suggestions" => [...]}`, best first, each a Hash with
    /// `"text"` (the analyzed words, joined by spaces), `"score"` and
    /// `"highlighted"` (the text with each run of changed words between
    /// `pre_tag:` and `post_tag:`, `nil` without them). Only those that
    /// score above the text as written times `confidence:` are returned.
    ///
    /// # Errors
    ///
    /// Raises `ArgumentError` for a field that is not an indexed Text field,
    /// a setting out of range (a count that is negative or past 4294967295
    /// included), a mode, comparator or string distance name laurus does
    /// not read, a `pre_tag:` without a `post_tag:` or the reverse, a
    /// malformed `smoothing:` (naming the key), or a keyword the method does
    /// not take; `TypeError` for a value of the wrong type.
    fn suggest_phrase(&self, args: &[Value]) -> Result<RHash, Error> {
        let args = scan_args::<(String, String), (), (), (), RHash, ()>(args)?;
        let (field, text) = args.required;
        let request = phrase_suggest_request(field, text, args.keywords)?;
        let engine = self.engine()?;
        let response = without_gvl(|| engine.suggest_phrase(request)).map_err(laurus_err)?;
        phrase_suggest_response_to_hash(&response)
    }

    fn inspect(&self) -> String {
        "Index()".to_string()
    }
}

// ---------------------------------------------------------------------------
// Batch-ingestion helper
// ---------------------------------------------------------------------------

/// Convert an Array of `[id, hash]` pairs into the engine's
/// `(String, Document)` batch, naming the position of the pair that fails
/// as `documents[i]` (Issue #1630).
///
/// An entry that is not an Array, an id that is not a String or a document
/// that is not a Hash raises `TypeError`, and an Array that does not hold
/// two elements raises `ArgumentError`. A document whose content cannot be
/// converted raises the exception `put_document` raises for it.
///
/// # Arguments
///
/// * `ruby` - The current Ruby interpreter handle.
/// * `docs` - An Array of `[id, hash]` pairs.
fn pairs_to_documents(ruby: &Ruby, docs: RArray) -> Result<Vec<(String, laurus::Document)>, Error> {
    let mut batch = Vec::with_capacity(docs.len());
    for (index, item) in docs.into_iter().enumerate() {
        let context = format!("documents[{index}]");
        let pair: RArray = TryConvert::try_convert(item).map_err(|_| {
            Error::new(
                ruby.exception_type_error(),
                format!("{context}: expected an [id, hash] pair"),
            )
        })?;
        if pair.len() != 2 {
            return Err(Error::new(
                ruby.exception_arg_error(),
                format!(
                    "{context}: expected a 2-element [id, hash] pair, got {} elements",
                    pair.len()
                ),
            ));
        }
        let id: String = TryConvert::try_convert(pair.entry(0)?).map_err(|_| {
            Error::new(
                ruby.exception_type_error(),
                format!("{context}: id must be a String"),
            )
        })?;
        let hash: RHash = TryConvert::try_convert(pair.entry(1)?).map_err(|_| {
            Error::new(
                ruby.exception_type_error(),
                format!("{context}: document must be a Hash"),
            )
        })?;
        let document = hash_to_document(ruby, hash).map_err(|e| with_context(e, &context))?;
        batch.push((id, document));
    }
    Ok(batch)
}

// ---------------------------------------------------------------------------
// Storage factory helper
// ---------------------------------------------------------------------------

/// Return type of [`resolve_storage_and_schema`], named so the explicit
/// `Result<T, magnus::Error>` spelling (unlike `PyResult`/`napi::Result`,
/// `magnus` has no single-generic result alias) doesn't trip clippy's
/// `type_complexity` lint, which this crate denies via `#![deny(clippy::all)]`.
type ResolvedIndex = (Schema, Arc<dyn Storage>, Option<IndexDirClaim>);

/// Resolve the `(Schema, Storage)` pair for [`RbIndex::new`], plus the
/// directory's [`IndexDirClaim`], which the caller holds until the engine
/// is built and uses to undo a failed build (Issue #1308, #1665).
///
/// `path: nil` keeps the pre-existing in-memory behavior (schema defaults
/// to empty, no persistence, no conflict checking) -- nothing is ever
/// written to disk there, so the claim is always `None`. `path: Some(p)`
/// defers to `laurus::index_dir::open_or_create`, which applies the
/// `<p>/schema.toml` + `<p>/store/` convention shared with `laurus-cli` and
/// returns the claim.
///
/// # Arguments
///
/// * `path` - Optional directory path. `None` means in-memory storage.
/// * `schema` - Optional schema. Only meaningful when creating a new
///   file-backed index; see `laurus::index_dir::open_or_create` for the
///   reopen-conflict rule.
///
/// # Returns
///
/// The resolved `Schema`, an `Arc<dyn Storage>` for the engine, and the
/// claim to hold until the engine is built and to call `rollback()` on if
/// the build fails (`None` for an in-memory index).
fn resolve_storage_and_schema(
    path: Option<&str>,
    schema: Option<Schema>,
) -> Result<ResolvedIndex, Error> {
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
/// Unlike `Index#stats`, this is not tied to any `Index` instance: it works
/// even when no `Index` for `path` has ever been constructed in this
/// process, which is the point -- it lets a caller cheaply decide whether
/// opening the index is worth doing at all.
///
/// # Arguments
///
/// * `path` - Directory path of a file-backed index (the same value passed
///   as `path:` to `Laurus::Index.new`).
///
/// # Returns
///
/// `0` if the index exists but nothing has been committed yet.
///
/// # Errors
///
/// Raises a Ruby `ArgumentError` if `path` has no persisted schema at all
/// (not a laurus index directory).
fn peek_commit_generation(path: String) -> Result<u64, Error> {
    laurus::index_dir::peek_commit_generation(Path::new(&path)).map_err(index_dir_err)
}

// ---------------------------------------------------------------------------
// Class registration
// ---------------------------------------------------------------------------

/// Register the `Laurus::Index` class and its methods.
///
/// # Arguments
///
/// * `ruby` - Ruby interpreter handle.
/// * `module` - The `Laurus` module.
pub fn define(ruby: &Ruby, module: &RModule) -> Result<(), Error> {
    let class = module.define_class("Index", ruby.class_object())?;
    class.define_singleton_method("new", magnus::function!(RbIndex::new, -1))?;
    class.define_method("put_document", magnus::method!(RbIndex::put_document, 2))?;
    class.define_method("add_document", magnus::method!(RbIndex::add_document, 2))?;
    class.define_method("put_documents", magnus::method!(RbIndex::put_documents, 1))?;
    class.define_method("add_documents", magnus::method!(RbIndex::add_documents, 1))?;
    class.define_method("get_documents", magnus::method!(RbIndex::get_documents, 1))?;
    class.define_method(
        "delete_documents",
        magnus::method!(RbIndex::delete_documents, 1),
    )?;
    class.define_method("commit", magnus::method!(RbIndex::commit, 0))?;
    class.define_method("flush_wal", magnus::method!(RbIndex::flush_wal, 0))?;
    class.define_method("search", magnus::method!(RbIndex::search, -1))?;
    class.define_method("search_batch", magnus::method!(RbIndex::search_batch, -1))?;
    class.define_method("stats", magnus::method!(RbIndex::stats, 0))?;
    class.define_method("suggest", magnus::method!(RbIndex::suggest, -1))?;
    class.define_method(
        "suggest_phrase",
        magnus::method!(RbIndex::suggest_phrase, -1),
    )?;
    class.define_method("close", magnus::method!(RbIndex::close, 0))?;
    class.define_method("inspect", magnus::method!(RbIndex::inspect, 0))?;
    class.define_method("to_s", magnus::method!(RbIndex::inspect, 0))?;
    module.define_module_function(
        "peek_commit_generation",
        magnus::function!(peek_commit_generation, 1),
    )?;
    Ok(())
}
