#[cfg(test)]
mod analyze_ahead_tests;
mod applied_seqs;
#[cfg(test)]
mod batch_turn_tests;
pub mod cache_limits;
#[cfg(test)]
mod cache_limits_tests;
#[cfg(test)]
mod dsl_vector_patterns_tests;
#[cfg(test)]
mod durable_writes_tests;
mod grouping;
#[cfg(test)]
mod highlight_offsets_tests;
pub mod interrupt;
#[cfg(test)]
mod interrupt_tests;
pub mod json_document;
pub mod limits;
#[cfg(test)]
mod multi_vector_tests;
#[cfg(test)]
mod partial_results_tests;
pub mod phrase_suggest;
pub mod query;
#[cfg(test)]
mod query_limits_tests;
#[cfg(test)]
mod reading_candidates_tests;
#[cfg(test)]
mod readings_tests;
mod rescore;
pub mod schema;
pub mod search;
mod sort;
pub mod spell_correction;
pub mod suggest;
pub mod type_coercion;
pub mod type_inference;
#[cfg(test)]
mod unsaved_schema_tests;

use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use parking_lot::RwLock;

use crate::analysis::analyzer::analyzer::Analyzer;
use crate::analysis::analyzer::keyword::KeywordAnalyzer;
use crate::analysis::analyzer::per_field::PerFieldAnalyzer;
use crate::analysis::analyzer::standard::StandardAnalyzer;
use crate::data::{DataValue, Document};
use crate::embedding::cache::{EmbeddingCache, embed_batch_with_cache};
use crate::embedding::embedder::Embedder;
use crate::error::{LaurusError, Result};
use crate::lexical::index::inverted::fanout::{self, SegmentJobs};
use crate::lexical::index::inverted::inverted_document::InvertedDocument;
use crate::lexical::query::nearest::DocsQuery;
use crate::lexical::store::LexicalStore;
use crate::lexical::store::config::LexicalIndexConfig;
use crate::lexical::writer::FieldAnalyzer;
use crate::storage::Storage;
use crate::storage::prefixed::PrefixedStorage;
use crate::store::document::DocumentPin;
use crate::store::log::{DocumentLog, LogEntry, SeqNumber, WalSyncPolicy};
use crate::vector::core::field::{VectorIndexKind, quantizer_support_error};
use crate::vector::core::vector::Vector;
use crate::vector::store::config::VectorIndexConfig;
use crate::vector::store::{FieldEmbedderChange, VectorStore, VectorWriteLock};

use self::applied_seqs::AppliedSeqs;
use self::interrupt::{Interrupt, Site};
use self::schema::Schema;

/// Callback invoked to persist a [`Schema`] snapshot outside the engine's own
/// [`Storage`] (Issue #1078).
///
/// The engine's `storage` only ever covers its `store/` subdirectory —
/// `schema.toml` conventionally lives one level up, alongside it, and where
/// (or whether) to write it is a decision that belongs to the caller, not the
/// engine. Set via [`EngineBuilder::persist_schema_with`]; when set,
/// [`Engine::add_field`], [`Engine::delete_field`], [`Engine::update_field`]
/// and a put that adds a field under
/// [`DynamicFieldPolicy::Dynamic`](schema::DynamicFieldPolicy::Dynamic)
/// invoke it with the updated schema instead of leaving persistence to the
/// caller.
pub type SchemaPersistHook = Arc<dyn Fn(&Schema) -> Result<()> + Send + Sync>;

/// Options for [`Engine::update_field`] (Issue #1079).
#[derive(Debug, Clone, Copy, Default)]
pub struct UpdateFieldOptions {
    /// Must be `true` to actually apply a
    /// [`schema::FieldChangeKind::Reindex`]- or
    /// [`schema::FieldChangeKind::Destructive`]-classified change
    /// (mirroring Typesense's opt-in reindex step, rather than silently
    /// doing potentially expensive -- or destructive -- work on every
    /// call). Ignored for a [`schema::FieldChangeKind::MetadataOnly`]
    /// change, which always applies. `false` (the default) rejects both
    /// `Reindex` and `Destructive` changes with an
    /// [`InvalidArgument`](crate::error::LaurusError::InvalidArgument)
    /// error naming the classification: `updating field '<name>' requires
    /// rebuilding or discarding existing data (classified as Reindex);
    /// enable `reindex` to proceed`.
    pub reindex: bool,
    /// When `true`, classify the change and report the outcome without
    /// applying anything — not even a
    /// [`schema::FieldChangeKind::MetadataOnly`] change.
    pub dry_run: bool,
}

/// The outcome of a call to [`Engine::update_field`] (Issue #1079).
#[derive(Debug, Clone)]
pub struct UpdateFieldOutcome {
    /// How the requested change was classified.
    pub classification: schema::FieldChangeKind,
    /// The schema as it stands after the call. Unchanged from before the
    /// call when [`UpdateFieldOptions::dry_run`] was `true`, or when the
    /// change was rejected.
    pub schema: Schema,
}

/// Policy controlling when the engine automatically runs the commit ladder
/// during ingestion (Issue #890).
///
/// The commit ladder ([`Engine::commit`]) materializes and fsyncs the lexical,
/// vector, and document stores and truncates the WAL. By default it runs only
/// when the caller invokes [`Engine::commit`] explicitly; a non-`Manual` policy
/// makes the engine run it automatically at an ingestion-driven cadence, one
/// full ladder per auto-commit (group-commit semantics are preserved).
///
/// This is orthogonal to [`WalSyncPolicy`]: that governs *WAL fsync
/// durability*, while `CommitPolicy` governs *when the stores materialize*. An
/// auto-commit works under any `WalSyncPolicy` because [`Engine::commit`] always
/// begins with a WAL flush.
///
/// The enum is `#[non_exhaustive]`, so downstream `match`es must carry a
/// wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CommitPolicy {
    /// Never auto-commit; the caller drives every commit explicitly. This is
    /// the default and preserves the historical behavior.
    #[default]
    Manual,
    /// Auto-commit after every `n` applied documents, across the singular
    /// ([`Engine::put_document`] / [`Engine::add_document`]) and batch
    /// ([`Engine::put_documents`] / [`Engine::add_documents`]) APIs. Within a
    /// batch the commit fires every `n` documents (chunked), so a large batch
    /// materializes incrementally rather than in one final ladder.
    ///
    /// The exact cadence, and the usual "acknowledged write is durable"
    /// guarantee, hold for **single-writer ingestion** (the model the engine's
    /// write path is built around — the CLI and language bindings drive a
    /// single ingest task). Under **concurrent writers on a shared engine**,
    /// auto-commit is best-effort: the commit ladder is not atomic with respect
    /// to another thread's in-flight write, so a write acknowledged while a
    /// concurrent auto-commit is running may only become durable at the
    /// following commit, and the cadence may drift. This is a property of
    /// commit-vs-concurrent-write in general (a concurrent manual `commit()`
    /// races the same way); auto-commit merely triggers it from inside the
    /// ingest path. Use explicit commits, or a single ingest task, when you
    /// need these guarantees under concurrency.
    ///
    /// `EveryDocs(0)` disables auto-commit (equivalent to
    /// [`CommitPolicy::Manual`]).
    EveryDocs(usize),
    /// Auto-commit at least every `Duration` via a background timer, so a
    /// trailing partial batch is committed even while ingestion is idle (the
    /// time-based counterpart of [`CommitPolicy::EveryDocs`]).
    ///
    /// The timer runs the full commit ladder on its own thread; the same
    /// best-effort concurrency caveat as `EveryDocs` applies (a commit racing a
    /// concurrent in-flight write may leave that write durable only at the next
    /// commit). A tick with nothing new to commit does nothing, as
    /// [`Engine::commit`] then does (Issue #1509): an idle engine does no I/O
    /// and keeps its cached searchers, however short the interval.
    /// **Native targets only** — on `wasm32` there are no background
    /// threads, so `Interval` is a no-op (the timer is never started), just like
    /// a non-zero [`WalSyncPolicy::Group`] `max_interval`.
    ///
    /// `Interval(Duration::ZERO)` disables auto-commit (equivalent to
    /// [`CommitPolicy::Manual`]): no timer is started (Issue #1504). A timer
    /// with a zero interval would never wait, and would run the ladder back to
    /// back for the engine's whole lifetime.
    Interval(Duration),
}

/// Combined statistics from both the lexical and vector stores.
#[derive(Debug, Clone, Default)]
pub struct EngineStats {
    /// Total number of documents in the index (from the lexical store).
    pub document_count: u64,
    /// Per-field vector statistics, keyed by field name.
    /// Empty when the schema contains no vector fields.
    pub vector_fields: HashMap<String, crate::vector::index::field::VectorFieldStats>,
    /// Monotonically increasing counter, persisted across restarts, that
    /// advances by 1 on every [`Engine::commit`] that actually applied a
    /// document (put/add/delete) since the previous one (Issue #1088).
    ///
    /// It never runs ahead of what `commit_generation.json` publishes (Issue
    /// #1963). A commit whose save of the generation published nothing
    /// leaves it unchanged. When the file was published and only the sync
    /// after its rename failed, it is the published value; a crash before a
    /// later sync may then bring back the previous file, and with it the
    /// previous value.
    ///
    /// Lets a separate process/instance reopening this same storage detect
    /// "something changed since I last checked" in O(1), instead of
    /// hashing the whole store directory on a timer. Does **not** reflect
    /// [`Engine::update_field`] schema changes (those have no ingest to
    /// compare against) — a `CommitPolicy::Interval` tick with nothing new
    /// to apply also leaves it unchanged, so idle auto-commits don't make
    /// this look like a false positive.
    pub commit_generation: u64,
}

/// Summary of a shared PQ codebook produced by
/// [`Engine::train_pq_codebook`] (Issue #631).
#[derive(Debug, Clone)]
pub struct PqCodebookInfo {
    /// Storage-relative file name the codebook was written to, inside the
    /// engine's vector storage namespace (e.g. `"embedding.pqcb"`). This is
    /// the value the field's
    /// [`HnswOption::pq_codebook_path`](crate::vector::core::field::HnswOption::pq_codebook_path)
    /// must be set to for subsequent commits to pick the codebook up.
    pub path: String,
    /// Number of sub-vectors (`m`) the codebook was trained for.
    pub subvector_count: usize,
    /// Centroids per sub-vector (`k`): `256` for standard 8-bit PQ
    /// fields, `16` for FastScan fields (Issue #920).
    pub centroids: usize,
    /// Sub-vector dimension (`dimension / subvector_count`).
    pub sub_dimension: usize,
    /// Original vector dimension the codebook encodes.
    pub dimension: usize,
    /// Number of vectors the codebook was trained on.
    pub training_vectors: usize,
}

/// Background timer that periodically forces the WAL durable under a
/// [`WalSyncPolicy::Group`] configured with a `max_interval` (Issue #542, Phase
/// 4b).
///
/// Runs a dedicated thread that calls [`DocumentLog::flush_wal`] every interval
/// — a no-op when nothing is pending, thanks to the dirty guard — so a trailing
/// partial batch under a low ingest rate is not left unsynced indefinitely (the
/// record/byte thresholds may never be reached). Dropping the timer wakes the
/// thread immediately and joins it. Never started for a zero `max_interval`
/// ([`WalSyncPolicy::flush_interval`] reports none), which syncs every append
/// instead (Issue #1504). Native targets only; on `wasm32` (no background
/// threads) the timer is never constructed and a non-zero interval is ignored.
#[cfg(not(target_arch = "wasm32"))]
struct WalFlushTimer {
    /// Sending on (or dropping) this channel signals the thread to stop.
    stop: std::sync::mpsc::Sender<()>,
    /// Join handle for the flush thread, taken and joined on drop.
    handle: Option<std::thread::JoinHandle<()>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl WalFlushTimer {
    /// Spawn the flush thread for `doc_log`, forcing the WAL durable every
    /// `interval`.
    ///
    /// # Arguments
    ///
    /// * `doc_log` - The document log whose WAL is flushed on each tick.
    /// * `interval` - How often to flush the WAL.
    ///
    /// # Errors
    ///
    /// Returns an error if the OS thread cannot be spawned.
    fn spawn(doc_log: Arc<DocumentLog>, interval: std::time::Duration) -> Result<Self> {
        use std::sync::mpsc::RecvTimeoutError;

        let (stop, rx) = std::sync::mpsc::channel::<()>();
        let handle = std::thread::Builder::new()
            .name("laurus-wal-flush".to_string())
            .spawn(move || {
                // Keep ticking while each wait ends in a timeout: flush the WAL
                // (a no-op when there is nothing pending). Any other outcome — a
                // stop signal (`Ok`) or the sender being dropped (`Disconnected`)
                // — ends the loop and the thread.
                while let Err(RecvTimeoutError::Timeout) = rx.recv_timeout(interval) {
                    if let Err(e) = doc_log.flush_wal() {
                        log::warn!("WAL flush timer: failed to flush WAL: {e}");
                        // Every later flush would fail as well.
                        if doc_log.is_closed_by_a_failed_sync() {
                            break;
                        }
                    }
                }
            })?;
        Ok(Self {
            stop,
            handle: Some(handle),
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for WalFlushTimer {
    fn drop(&mut self) {
        // Wake the thread immediately so it exits without waiting out the
        // current interval, then join it.
        let _ = self.stop.send(());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Run the commit durability ladder over the borrowed store sub-parts and reset
/// the auto-commit counter (Issue #821, extracted for reuse by [`CommitTimer`]
/// in #892).
///
/// The fixed order makes a crash at any step recoverable: `flush_wal` (the hard
/// barrier) → `lexical.commit_through` (persists `last_wal_seq`) →
/// `vector.commit_through` → `commit_documents` → `truncate`. Both
/// [`Engine::commit`] and the background [`CommitTimer`] call this, so the
/// timer needs only the `Arc` sub-parts — not the whole `Engine` (which would
/// be a reference cycle).
///
/// The document store's merges drop the documents lexical no longer holds
/// live (Issue #1798), and its new segment leaves out the pending ones
/// lexical no longer holds live (Issue #1822). The ladder offers lexical's
/// liveness right after committing it, and the document store uses a
/// snapshot only once every mutation it may show has finished, as of a
/// watermark read before the vector commit, which drops the cached vector
/// searcher built before: no search started after the documents are dropped
/// can obtain their ids. A search already running on that searcher keeps it
/// (Issue #1842), and took its pin before, which keeps the documents it may
/// return. Only doc ids at or below the largest put at or below
/// the starting watermark are dropped, since a racing commit can write a
/// document to the document store, or find it pending, before lexical holds
/// it.
///
/// A commit with nothing to commit returns `Ok` before the first step (Issue
/// #1509); see [`CommitGenerationTracker::has_nothing_to_commit`].
///
/// # Errors
///
/// Returns [`LaurusError::WritesStopped`] without committing anything once
/// writes stopped (Issue #1492): a commit would persist in-memory state that
/// may disagree with the WAL, and truncate the record the replay needs.
/// Otherwise returns an error if any ladder step fails; the counter is reset
/// only after a fully successful commit.
async fn run_commit_ladder(
    lexical: &LexicalStore,
    vector: &VectorStore,
    log: &DocumentLog,
    docs_since_commit: &AtomicU64,
    applied: &AppliedSeqs,
    commit_generation: &CommitGenerationTracker,
    write_stop: &WriteStop,
) -> Result<()> {
    write_stop.check()?;
    // Snapshot the watermark BEFORE any store materializes (Issues #876,
    // #1499): every mutation at or below it has landed in BOTH stores' NRT
    // buffers, while mutations of other ids may still be applying above it.
    // Each store commit below takes its writer lock after this point, so it
    // includes everything at or below the snapshot, and records the snapshot
    // as its checkpoint under that same lock. A mutation above it may be
    // partly included too, but its record survives the truncate and the
    // checkpoint does not cover it, so recovery replays it (idempotently).
    // With it comes the largest doc id of the puts at or below it, which
    // bounds what the document store's merges may drop (Issue #1798).
    let (applied_before, droppable_through) = applied.snapshot();
    // Whether anything finished at all, for the commit generation below.
    let progress_before = applied.progress();
    // A commit with nothing to commit does nothing (Issue #1509), as
    // Lucene's `IndexWriter.commit` skips a commit with no change since the
    // last one: no I/O, and the stores keep their cached searchers. Without
    // this an idle `CommitPolicy::Interval` tick ran every step below.
    if commit_generation.has_nothing_to_commit(progress_before, applied_before) {
        return Ok(());
    }
    // Hard durability barrier: force the WAL durable before any store
    // materializes its state, so the WAL is never less durable than the
    // committed lexical/vector indexes. It syncs the records of writes that
    // have not made them durable themselves: those applied but not yet
    // acknowledged, those of a batch in flight, and those the group policy
    // defers (#542 Phase 3, #2062). Others append meanwhile, so each store
    // flushes the WAL again once it holds its writer's lock, under which
    // nothing more is applied to it: a commit that persisted the deletion of
    // a put's previous version, but not yet its new one, would otherwise lose
    // both in a crash (Issue #2063). Here most of it is synced while nobody waits.
    let flush_wal = || {
        log.flush_wal()
            .map_err(|e| write_stop.record_if_closed(log, e))
    };
    flush_wal()?;
    #[cfg(test)]
    test_hooks::run_after_wal_flush();
    lexical.commit_through(applied_before, flush_wal)?;
    #[cfg(test)]
    test_hooks::run_after_lexical_commit();
    // Which doc ids lexical holds live, for the document store's merges
    // (Issue #1798). The last sequence number is read after it, so every
    // mutation whose deletions it shows is at or below that number. A
    // failure only leaves this commit's snapshot out.
    match lexical.liveness() {
        Ok(Some(liveness)) => {
            let last_seq = log.last_seq();
            log.offer_liveness(Arc::new(liveness), droppable_through, last_seq);
        }
        Ok(None) => {}
        Err(e) => log::warn!(
            "the document store's merges keep every document this commit, as reading \
             the lexical index's liveness failed: {e}"
        ),
    }
    // Read before the vector commit, which then drops every vector searcher
    // built before any mutation at or below it finished: a snapshot no newer
    // than this lets the document store drop what it shows dead.
    let settled = applied.watermark();
    vector.commit_through(applied_before, flush_wal).await?;
    #[cfg(test)]
    test_hooks::run_after_vector_commit();
    log.commit_documents_settled(settled)?;
    // Truncate the log, but RETAIN every record above the snapshot (Issue
    // #876). The ladder is not serialized against ingestion, so a mutation
    // can append its WAL record while the commit runs — wiping the whole
    // file would destroy that record while its data lives only in the fresh
    // in-memory writer, losing an acknowledged write on the next crash.
    // Retaining from the pre-commit snapshot is conservative: a record that
    // was in fact materialized is merely replayed again on recovery, which
    // is idempotent.
    log.truncate_retaining_after(applied_before)?;
    // Reset the auto-commit counter so a manual commit and an `EveryDocs`
    // auto-commit keep the same cadence going forward (#890).
    docs_since_commit.store(0, Ordering::Release);

    // Issue #1088: advance (and persist) the commit generation ONLY when
    // something was actually applied (put/add/delete) since the previous
    // commit. `progress_before` grows with every mutation that finished
    // before the snapshot, also one that finished above a slower one, which
    // this commit makes visible while the watermark stays below both (Issue
    // #1499). Comparing against the last commit's value is what keeps a
    // commit whose only work is truncating a record the last commit already
    // counted (its watermark moved, Issue #1509) from making external
    // readers see a false "something changed" signal; a commit with nothing
    // to commit at all returned above. After a reopen over an empty
    // WAL, `recover()` marks the progress of raising the watermark to the
    // stores' highest checkpoint (Issue #1502) as committed.
    commit_generation.advance_if_changed(progress_before)?;
    // With `advance_if_changed`'s progress, what the next commit compares
    // against to tell whether it has anything to do (Issue #1509). Recorded
    // only now, after every step succeeded: a failed commit records
    // nothing, so the next one runs.
    commit_generation.record_watermark(applied_before);

    Ok(())
}

/// Points where a test can act in the middle of a commit or a read on the
/// same thread (Issue #1798). Each hook runs once, at the next commit or
/// read that reaches its point.
#[cfg(test)]
pub(crate) mod test_hooks {
    use std::cell::{Cell, RefCell};
    use std::time::Duration;

    type Hook = Box<dyn FnOnce()>;

    thread_local! {
        static AFTER_VECTOR_COMMIT: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static AFTER_IDS: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static AFTER_WAL_FLUSH: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static AFTER_LEXICAL_COMMIT: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static AFTER_PREVIOUS_DELETED: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static FROM_STORED_TOKENS: Cell<usize> = const { Cell::new(0) };
        static ANALYZED_AHEAD: Cell<usize> = const { Cell::new(0) };
        static WINDOWS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
        static LONGEST_TURN: Cell<Duration> = const { Cell::new(Duration::MAX) };
    }

    /// Have the turns of the batches on this thread last for `longest`
    /// (Issue #2060), and not, as in the other tests, up to 256 documents
    /// however long they take.
    pub(crate) fn set_longest_turn(longest: Duration) {
        LONGEST_TURN.set(longest);
    }

    pub(super) fn longest_turn() -> Duration {
        LONGEST_TURN.get()
    }

    /// Record the documents of a window analyzed ahead (Issue #2053).
    pub(super) fn record_window(len: usize) {
        WINDOWS.with(|windows| windows.borrow_mut().push(len));
    }

    /// The windows analyzed ahead on this thread since the last call.
    pub(crate) fn take_windows() -> Vec<usize> {
        WINDOWS.with(RefCell::take)
    }

    /// Count one document of a batch indexed with the analysis made ahead of
    /// its turn (Issue #2053): the index is the same either way.
    pub(super) fn record_analyzed_ahead() {
        ANALYZED_AHEAD.with(|count| count.set(count.get() + 1));
    }

    /// Documents indexed on this thread with an analysis made ahead so far.
    pub(crate) fn analyzed_ahead() -> usize {
        ANALYZED_AHEAD.with(Cell::get)
    }

    /// Count one text value highlighted from its stored tokens (Issue
    /// #596), so a test can tell them from values analyzed again: the
    /// highlights are the same either way.
    pub(super) fn record_highlight_from_stored_tokens() {
        FROM_STORED_TOKENS.with(|count| count.set(count.get() + 1));
    }

    /// Text values highlighted from stored tokens on this thread so far.
    pub(crate) fn highlighted_from_stored_tokens() -> usize {
        FROM_STORED_TOKENS.with(Cell::get)
    }

    fn run(slot: &'static std::thread::LocalKey<RefCell<Option<Hook>>>) {
        let hook = slot.with(|slot| slot.borrow_mut().take());
        if let Some(hook) = hook {
            hook();
        }
    }

    /// Run `hook` in the next commit on this thread, right after it has
    /// committed the vector store and before it commits the documents.
    pub(crate) fn set_after_vector_commit(hook: impl FnOnce() + 'static) {
        AFTER_VECTOR_COMMIT.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    pub(super) fn run_after_vector_commit() {
        run(&AFTER_VECTOR_COMMIT);
    }

    /// Run `hook` in the next commit on this thread, right after it has
    /// flushed the WAL and before it commits the lexical store.
    pub(crate) fn set_after_wal_flush(hook: impl FnOnce() + 'static) {
        AFTER_WAL_FLUSH.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    pub(super) fn run_after_wal_flush() {
        run(&AFTER_WAL_FLUSH);
    }

    /// Run `hook` in the next commit on this thread, right after it has
    /// committed the lexical store and before it commits the vector store.
    pub(crate) fn set_after_lexical_commit(hook: impl FnOnce() + 'static) {
        AFTER_LEXICAL_COMMIT.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    pub(super) fn run_after_lexical_commit() {
        run(&AFTER_LEXICAL_COMMIT);
    }

    /// Run `hook` in the next put on this thread, right after it has deleted
    /// the previous versions and before it applies the document.
    pub(crate) fn set_after_previous_deleted(hook: impl FnOnce() + 'static) {
        AFTER_PREVIOUS_DELETED.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    pub(super) fn run_after_previous_deleted() {
        run(&AFTER_PREVIOUS_DELETED);
    }

    /// Run `hook` in the next read on this thread that takes doc ids from
    /// lexical or vector (`get_documents`, a search), right after it has
    /// them and before it reads their documents.
    pub(crate) fn set_after_ids(hook: impl FnOnce() + 'static) {
        AFTER_IDS.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    pub(super) fn run_after_ids() {
        run(&AFTER_IDS);
    }
}

/// Storage-root file name for the persisted commit generation counter
/// (Issue #1088). Lives alongside `schema.toml`, outside any
/// `PrefixedStorage` sub-namespace, since it represents the whole engine.
///
/// `pub(crate)` so [`crate::index_dir::peek_commit_generation`] (Issue
/// #1101) can read it directly without building an `Engine`.
pub(crate) const COMMIT_GENERATION_FILE: &str = "commit_generation.json";

/// On-disk payload for [`COMMIT_GENERATION_FILE`], written via
/// [`crate::storage::manifest::save_checksummed_json_until_published`] and
/// read via `load_checksummed_json` -- the same crash-atomic, checksummed
/// framing every other small control file in laurus uses (Issue #1022).
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct CommitGenerationFile {
    pub(crate) generation: u64,
}

/// Records the last successful commit: the cross-process commit generation
/// counter it persisted (Issue #1088), and the [`AppliedSeqs`] progress and
/// watermark it took as its snapshot, which tell whether a later commit has
/// anything to do (Issue #1509). Grouped into one struct so it can be
/// threaded through [`run_commit_ladder`]/[`CommitTimer::spawn`] as a
/// single parameter. Two ladders at once save the generation one after
/// another (Issue #1961).
#[derive(Clone)]
struct CommitGenerationTracker {
    /// Bare root storage (outside any `PrefixedStorage` namespace) that
    /// `commit_generation.json` lives in, alongside `schema.toml`.
    root_storage: Arc<dyn Storage>,
    /// In-memory cache of the persisted counter, seeded from
    /// `commit_generation.json` at build time; read back by
    /// [`Engine::stats`].
    generation: Arc<AtomicU64>,
    /// [`AppliedSeqs::progress`] as of the last commit, purely in-memory.
    /// See [`Self::advance_if_changed`] and [`Self::has_nothing_to_commit`].
    last_progress: Arc<AtomicU64>,
    /// [`AppliedSeqs::watermark`] as of the last commit, purely in-memory.
    /// See [`Self::has_nothing_to_commit`].
    last_watermark: Arc<AtomicU64>,
    /// Held by [`Self::advance_if_changed`] across its check, its save of
    /// `commit_generation.json` and its update of the in-memory generation
    /// (Issues #1961 and #1963). The file's
    /// staging name is fixed, so two saves at once made the second rename
    /// fail, and a generation taken before one save could reach the file
    /// after a later one.
    save_lock: Arc<parking_lot::Mutex<()>>,
}

impl CommitGenerationTracker {
    /// Load the persisted generation from `commit_generation.json` under
    /// `root_storage` (or start at 0 if it doesn't exist yet).
    fn load(root_storage: Arc<dyn Storage>) -> Result<Self> {
        let generation = crate::storage::manifest::load_checksummed_json::<CommitGenerationFile>(
            root_storage.as_ref(),
            COMMIT_GENERATION_FILE,
            None,
        )?
        .map(|(value, _format)| value.generation)
        .unwrap_or_default();
        Ok(Self {
            root_storage,
            generation: Arc::new(AtomicU64::new(generation)),
            last_progress: Arc::new(AtomicU64::new(0)),
            last_watermark: Arc::new(AtomicU64::new(0)),
            save_lock: Arc::new(parking_lot::Mutex::new(())),
        })
    }

    /// Whether a commit whose snapshot is `progress` and `watermark` has
    /// nothing to do (Issue #1509): both are what the last successful
    /// commit took.
    ///
    /// Progress alone is not enough. The ladder snapshots the watermark
    /// before progress, so a mutation right above the watermark that
    /// finishes between the two reads is counted in progress while the
    /// commit keeps its WAL record and covers it with no checkpoint. The
    /// watermark has moved past it by the next commit, which then truncates
    /// it.
    ///
    /// Nothing is left to commit when both are unchanged: a change in a
    /// store's buffer grows progress once it finishes (and one that has
    /// not finished is one a commit keeps in the WAL anyway), every WAL
    /// record at or below the watermark was truncated by the last commit,
    /// and a failed commit records neither, so the next one runs.
    fn has_nothing_to_commit(&self, progress: u64, watermark: u64) -> bool {
        progress == self.last_progress.load(Ordering::Acquire)
            && watermark == self.last_watermark.load(Ordering::Acquire)
    }

    /// Record `watermark` as what a successful commit took (Issue #1509).
    /// `fetch_max`: a concurrent ladder with an older snapshot must not
    /// lower it.
    fn record_watermark(&self, watermark: u64) {
        self.last_watermark.fetch_max(watermark, Ordering::AcqRel);
    }

    /// Advance and persist the generation IF `progress_before` (the commit
    /// ladder's snapshot of [`AppliedSeqs::progress`]) shows something was
    /// applied since the last commit; a no-op (no I/O at all) otherwise --
    /// the gate that keeps a commit that only truncates a record the last
    /// commit already counted from advancing it for no reason. (A commit
    /// with nothing to commit at all never gets here, Issue #1509.)
    ///
    /// Two ladders at once run this one after another, under
    /// [`Self::save_lock`] (Issue #1961). Each store's commit already holds
    /// a lock of its own, and `commit_generation.json` was the one file two
    /// ladders could save at the same time. The check is under the lock
    /// too: once the other ladder's save succeeded, a ladder that waited
    /// sees the progress it recorded, and does not advance the generation
    /// again for the same progress. After a failed save it does, as any
    /// commit after a failed one does.
    ///
    /// The in-memory generation follows what the file publishes, which is
    /// what the next open reads unless a crash undoes a publication whose
    /// sync failed (Issue #1963). A save that published nothing
    /// leaves it where it was. A save that published the file but failed
    /// the sync after its rename moves it to the published value, as the
    /// lexical manifest does (Issue #1542), and returns the sync error; the
    /// failed commit records no progress, so the next one runs even with no
    /// write in between, and saves the next generation with a sync.
    fn advance_if_changed(&self, progress_before: u64) -> Result<()> {
        let _save = self.save_lock.lock();
        if progress_before > self.last_progress.load(Ordering::Acquire) {
            // Under the lock, nothing else writes the generation.
            let new_generation = self.generation.load(Ordering::Acquire) + 1;
            let sync_error = crate::storage::manifest::save_checksummed_json_until_published(
                self.root_storage.as_ref(),
                COMMIT_GENERATION_FILE,
                None,
                &CommitGenerationFile {
                    generation: new_generation,
                },
            )?;
            self.generation.store(new_generation, Ordering::Release);
            if let Some(error) = sync_error {
                return Err(error);
            }
            // `fetch_max`: a concurrent ladder with an older snapshot must
            // not lower it, or the next commit would advance it again.
            self.last_progress
                .fetch_max(progress_before, Ordering::AcqRel);
        }
        Ok(())
    }

    /// Record that everything up to `progress` (an
    /// [`AppliedSeqs::progress`]) and `watermark` (an
    /// [`AppliedSeqs::watermark`]) is already committed, so a later commit
    /// with nothing newer to apply does nothing and leaves the generation
    /// alone.
    ///
    /// For a reopen over an empty WAL (Issue #1502): raising the watermark
    /// to the stores' highest checkpoint counts as progress, and without
    /// this the first idle commit would advance the generation for nothing,
    /// and run the whole ladder for nothing (Issue #1509).
    fn mark_committed(&self, progress: u64, watermark: u64) {
        self.last_progress.fetch_max(progress, Ordering::AcqRel);
        self.record_watermark(watermark);
    }

    /// The current generation, for [`Engine::stats`].
    fn current(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }
}

/// Background timer that runs the full commit ladder at least every interval for
/// [`CommitPolicy::Interval`] (Issue #892), so a trailing partial batch is
/// committed even while ingestion is idle. Once that is committed, each tick
/// finds nothing to commit and returns at once (Issue #1509).
///
/// Mirrors [`WalFlushTimer`]: a dedicated thread with an mpsc stop channel,
/// joined on drop. Unlike the WAL timer (which calls the synchronous
/// `flush_wal` on `Arc<DocumentLog>`), the commit ladder is `async` and spans
/// the lexical + vector stores, so the thread owns a private single-threaded
/// tokio runtime and `block_on`s [`run_commit_ladder`] each tick. It holds only
/// the `Arc` sub-parts the ladder needs — never the `Engine` — so there is no
/// reference cycle and dropping the engine cleanly stops the timer. Never
/// started for `Interval(Duration::ZERO)`, which disables auto-commit (Issue
/// #1504). Native targets only; on `wasm32` (no background threads) `Interval`
/// is a no-op.
#[cfg(not(target_arch = "wasm32"))]
struct CommitTimer {
    /// Sending on (or dropping) this channel signals the thread to stop.
    stop: std::sync::mpsc::Sender<()>,
    /// Join handle for the commit thread, taken and joined on drop.
    handle: Option<std::thread::JoinHandle<()>>,
}

/// The engine sub-parts [`run_commit_ladder`] operates on, shared with the
/// [`CommitTimer`] as one parameter.
#[cfg(not(target_arch = "wasm32"))]
struct CommitParts {
    lexical: Arc<LexicalStore>,
    vector: Arc<VectorStore>,
    log: Arc<DocumentLog>,
    docs_since_commit: Arc<AtomicU64>,
    applied: Arc<AppliedSeqs>,
    commit_generation: CommitGenerationTracker,
    /// While writes are stopped (Issue #1492) a tick runs no commit and
    /// logs nothing more.
    write_stop: Arc<WriteStop>,
}

#[cfg(not(target_arch = "wasm32"))]
impl CommitTimer {
    /// Spawn the commit thread, running the ladder every `interval`.
    ///
    /// # Arguments
    ///
    /// * `parts` - The sub-parts the commit ladder operates on, shared with
    ///   the engine.
    /// * `interval` - How often to run the commit ladder.
    ///
    /// # Errors
    ///
    /// Returns an error if the private runtime or the OS thread cannot be
    /// created.
    fn spawn(parts: CommitParts, interval: Duration) -> Result<Self> {
        use std::sync::mpsc::RecvTimeoutError;

        let CommitParts {
            lexical,
            vector,
            log,
            docs_since_commit,
            applied,
            commit_generation,
            write_stop,
        } = parts;
        let (stop, rx) = std::sync::mpsc::channel::<()>();
        let handle = std::thread::Builder::new()
            .name("laurus-commit-timer".to_string())
            .spawn(move || {
                // A private current-thread runtime drives the async ladder. The
                // ladder's only runtime-bound await is a `tokio::sync::Mutex`
                // lock (in `VectorStore::commit`), which is runtime-agnostic, so
                // this is independent of whatever runtime the caller uses.
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        log::warn!("commit timer: failed to build runtime: {e}");
                        return;
                    }
                };
                // Tick while each wait ends in a timeout: run the commit ladder.
                // A stop signal (`Ok`) or a dropped sender (`Disconnected`) ends
                // the loop and the thread.
                while let Err(RecvTimeoutError::Timeout) = rx.recv_timeout(interval) {
                    // The stop was logged when it was recorded; the ladder
                    // would only refuse every tick (Issue #1492).
                    if write_stop.reason().is_some() {
                        continue;
                    }
                    // Catch a panic from deep in the ladder so a single failure
                    // does not silently kill the timer thread — which would stop
                    // auto-commit for the engine's whole lifetime with no
                    // diagnostic. The stores guard their own state behind locks,
                    // so the next tick simply retries. `AssertUnwindSafe` is
                    // sound here: after a caught panic the closure only re-reads
                    // the shared `Arc` sub-parts and retries the commit.
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        rt.block_on(run_commit_ladder(
                            &lexical,
                            &vector,
                            &log,
                            &docs_since_commit,
                            &applied,
                            &commit_generation,
                            &write_stop,
                        ))
                    }));
                    match outcome {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => log::warn!("commit timer: failed to commit: {e}"),
                        Err(_) => {
                            log::error!("commit timer: commit panicked; retrying on the next tick")
                        }
                    }
                }
            })?;
        Ok(Self {
            stop,
            handle: Some(handle),
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for CommitTimer {
    fn drop(&mut self) {
        // Wake the thread immediately so it exits without waiting out the
        // current interval, then join it.
        let _ = self.stop.send(());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Number of shards in [`Engine::id_locks`]. Fixed rather than derived from
/// the core count so behavior is identical everywhere; a power of two keeps
/// the hash-to-shard mapping cheap and even.
const ID_LOCK_SHARDS: usize = 64;

/// How many doc ids a warning of [`Engine::warn_missing_documents`] names
/// (Issue #1821). The rest are counted, so that a read with many missing
/// documents logs one line of bounded length.
const MISSING_DOCUMENTS_NAMED: usize = 10;

/// Whether the engine stopped accepting writes, and why (Issue #1492).
///
/// Recorded when a mutation fails at or after its WAL append, or panics
/// after it before it finished applying to both stores (Issue #1499; see
/// [`Applying`]). From
/// then on the in-memory stores may disagree with the WAL: a commit could
/// persist the disagreement and truncate the record, and a later write
/// could build on it (a put that cannot see a failed put's version of the
/// same id does not replace it, so the replay would bring both back).
/// Every write, commit and schema change is refused instead, until the
/// index is reopened and the replay of the WAL decides what it holds.
/// Shared with the [`CommitTimer`], which skips its ticks while stopped.
#[derive(Debug, Default)]
struct WriteStop {
    /// The first failure, as the message of every later refusal.
    reason: std::sync::OnceLock<String>,
}

impl WriteStop {
    /// Record `err`, a failure at or after a mutation's WAL append, as the
    /// reason writes stopped, unless one is already recorded, and return it
    /// unchanged for the failing call to report.
    fn record(&self, err: LaurusError) -> LaurusError {
        let reason = format!(
            "a write failed at or after its write-ahead-log append ({err}); reopen the index \
             to replay the log, which applies that write if its record reached the log in full"
        );
        if self.reason.set(reason).is_ok() {
            log::error!("engine: stopped accepting writes: {err}");
        }
        err
    }

    /// Stop writes with `err`, of a flush of `log`, as the reason if the log
    /// takes no more records because of it (Issue #2062). A flush can also
    /// fail in a way that the next one mends, as on a full disk.
    fn record_if_closed(&self, log: &DocumentLog, err: LaurusError) -> LaurusError {
        if log.is_closed_by_a_failed_sync() {
            self.record(err)
        } else {
            err
        }
    }

    /// Fail with [`LaurusError::WritesStopped`] once a reason is recorded.
    fn check(&self) -> Result<()> {
        match self.reason.get() {
            Some(reason) => Err(LaurusError::writes_stopped(reason.clone())),
            None => Ok(()),
        }
    }

    /// The recorded reason, if writes stopped.
    fn reason(&self) -> Option<&str> {
        self.reason.get().map(String::as_str)
    }
}

/// A WAL record from its append until its mutation finished applying to both
/// stores (Issue #1499).
///
/// [`Self::finish`] marks the record finished, which lets commits truncate
/// the WAL and checkpoint the stores past it. Every other way out stops
/// writes (Issue #1492): the stores may then hold the mutation only in part,
/// and the [watermark](AppliedSeqs::watermark) can never pass its record, so
/// only reopening the index, which replays it, settles it. [`Self::fail`]
/// records the error that ended the mutation; dropping the guard with
/// neither records that it panicked. Both make the record durable first, as
/// far as the [`WalSyncPolicy`] promises, so that the reopen finds it and
/// applies the mutation whole (Issue #2062). A mutation runs from its WAL
/// append to its finish without an await (Issue #1517), so its future cannot
/// be dropped in between, for example by laurus-server when a client
/// disconnects; the guard would still record that as a cancellation.
#[must_use = "a record dropped without `finish` or `fail` stops writes"]
struct Applying<'a> {
    log: &'a DocumentLog,
    applied: &'a AppliedSeqs,
    write_stop: &'a WriteStop,
    /// The record's sequence number.
    seq: u64,
    /// The doc id the record's put assigned; `None` for a delete.
    doc_id: Option<u64>,
    /// Whether `finish` or `fail` ran.
    settled: bool,
}

impl Applying<'_> {
    /// The mutation finished applying to both stores.
    fn finish(mut self) {
        self.settled = true;
        self.applied.finish(self.seq, self.doc_id);
    }

    /// The mutation failed with `err`: stop writes with it as the reason,
    /// and return it unchanged for the failing call to report.
    fn fail(mut self, err: LaurusError) -> LaurusError {
        self.settled = true;
        self.keep_record();
        self.write_stop.record(err)
    }

    /// Make the record durable if possible: the write has failed already, and
    /// without its record the reopen finds that it changed nothing.
    fn keep_record(&self) {
        let _ = self.log.ensure_durable(self.seq);
    }
}

impl Drop for Applying<'_> {
    fn drop(&mut self) {
        if self.settled {
            return;
        }
        let how = if std::thread::panicking() {
            "panicked"
        } else {
            "was cancelled"
        };
        self.keep_record();
        self.write_stop.record(LaurusError::cancelled(format!(
            "the write of WAL record {} {how} before it finished applying",
            self.seq
        )));
    }
}

/// A document of a batch analyzed ahead of its turn (Issue #2053).
struct AnalyzedAhead {
    /// The generation of the fields it was analyzed for (see
    /// [`Engine::schema_change_lock`]).
    generation: u64,
    analyzed: InvertedDocument,
}

/// The next documents of a batch, from [`Engine::analyze_ahead`].
struct Window {
    /// An entry for each document that is not applied yet: its analysis, or
    /// `None` for one to analyze when it is applied.
    ahead: std::collections::VecDeque<Option<AnalyzedAhead>>,
    /// Whether to apply them in turns (see [`BatchTurns`]).
    in_turns: bool,
}

impl Window {
    /// `len` documents to analyze when they are applied, as single puts are.
    fn not_analyzed(len: usize) -> Self {
        Self {
            ahead: std::iter::repeat_with(|| None).take(len).collect(),
            in_turns: false,
        }
    }
}

/// The turns a batch takes, one after another, at one of
/// [`Engine::batch_turns`].
struct BatchTurns<'a> {
    lock: &'a tokio::sync::Mutex<()>,
    held: Option<BatchTurn<'a>>,
    /// Whether to apply the documents left of the window in turns.
    wanted: bool,
}

struct BatchTurn<'a> {
    _guard: tokio::sync::MutexGuard<'a, ()>,
    started: crate::util::time::Timer,
}

impl<'a> BatchTurns<'a> {
    /// The largest batch that uses each lock of [`Engine::batch_turns`] but
    /// the last, which all longer ones use.
    ///
    /// A batch of 8 documents or more waits for turns of at most four times as
    /// many this way. Behind turns of 256, a short one would wait much longer
    /// than it does when the batches alternate by documents.
    const SIZES: [usize; 2] = [32, 128];

    /// How long a turn may last, which is looked at before each document:
    /// other tasks of its thread wait for it as well. 256 passages of 60 words
    /// take less than 2 ms.
    #[cfg_attr(test, allow(dead_code))]
    const LONGEST: Duration = Duration::from_millis(5);

    /// The turns of a batch of `docs` documents.
    fn new(engine: &'a Engine, docs: usize) -> Self {
        let size = Self::SIZES.partition_point(|&most| most < docs);
        Self {
            lock: &engine.batch_turns[size],
            held: None,
            wanted: false,
        }
    }

    /// Before each document: wait for a turn if it is to be applied in one,
    /// unless the current turn goes on.
    async fn next_document(&mut self) {
        if !self.wanted {
            return;
        }
        #[cfg(not(test))]
        let longest = Self::LONGEST;
        #[cfg(test)]
        let longest = test_hooks::longest_turn();
        if let Some(turn) = &self.held
            && turn.started.elapsed() >= longest
        {
            self.end().await;
        }
        if self.held.is_none() {
            self.held = Some(BatchTurn {
                _guard: self.lock.lock().await,
                started: crate::util::time::Timer::now(),
            });
        }
    }

    /// End this turn, and yield to the other tasks of the thread.
    ///
    /// The documents applied in a turn do not yield themselves. The next batch
    /// has the turn from here on, and it may be a task that only this thread
    /// can run: it must not wait until a commit or a sync of this call is over.
    async fn end(&mut self) {
        self.held = None;
        #[cfg(feature = "native")]
        if self.wanted {
            tokio::task::yield_now().await;
        }
    }

    /// Run `apply`, which applies a document during a turn, without yielding.
    ///
    /// Tokio makes a task yield after a number of lock operations, even if the
    /// locks are free. During a turn, that would keep other batches waiting as
    /// well.
    async fn without_yielding<T>(apply: impl Future<Output = T>) -> T {
        #[cfg(feature = "native")]
        let apply = tokio::task::unconstrained(apply);
        apply.await
    }

    /// End this turn before the call waits for something else. The next
    /// document waits for another turn.
    fn give_back(&mut self) {
        self.held = None;
    }

    /// End this turn, and apply the rest of the window without one.
    fn give_up(&mut self) {
        self.held = None;
        self.wanted = false;
    }
}

/// The analyses of a window of a batch, for [`fanout::run`], one document
/// each (Issue #2053).
struct AnalyzeJobs {
    docs: Arc<Vec<(String, Document)>>,
    /// The position in `docs` of the window's first document, and how many it
    /// holds.
    first: usize,
    len: usize,
    /// The fields to analyze, besides `_id`.
    lexical_fields: ahash::AHashSet<String>,
    analyzer: Arc<dyn FieldAnalyzer>,
}

impl SegmentJobs for AnalyzeJobs {
    /// Positions in the window, with the analyses of their documents. A
    /// document that could not be analyzed is left out.
    type Part = Vec<(usize, InvertedDocument)>;

    fn len(&self) -> usize {
        self.len
    }

    fn new_part(&self) -> Self::Part {
        Vec::new()
    }

    /// Half of the pool. The rest of an ingestion runs on the calling thread,
    /// so that more threads hardly speed it up, while the searches meanwhile
    /// wait for them.
    #[cfg(not(target_arch = "wasm32"))]
    fn helper_limit(&self) -> usize {
        rayon::current_num_threads() / 2
    }

    fn search(&self, position: usize, part: &mut Self::Part) -> Result<()> {
        let (id, doc) = &self.docs[self.first + position];
        let id = DataValue::Text(id.clone());
        let mut fields = doc
            .fields
            .iter()
            .filter(|(name, _)| self.lexical_fields.contains(*name))
            .map(|(name, value)| (name.as_str(), value))
            .chain([(schema::RESERVED_ID_FIELD, &id)]);
        // An analyzer that panics does so again at the document's turn, once
        // those before it were applied (unless the panic broke the analyzer
        // for them too, as a lock it poisoned would).
        let analyzed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.analyzer.analyze_fields(&mut fields)
        }));
        if let Ok(Ok(analyzed)) = analyzed {
            part.push((position, analyzed));
        }
        Ok(())
    }
}

/// About how much memory the analysis of `value` takes, in units of a byte of
/// text: an element of an array, which gives a term and a point, counts as a
/// few words.
fn analysis_weight(value: &DataValue) -> usize {
    const ELEMENT: usize = 16;
    match value {
        DataValue::Text(text) => text.len(),
        DataValue::TextArray(texts) => texts.iter().map(|text| text.len() + ELEMENT).sum(),
        DataValue::Bytes(bytes, _) => bytes.len(),
        DataValue::BytesArray(values) => values.iter().map(|(bytes, _)| bytes.len()).sum(),
        DataValue::Int64Array(values) => values.len() * ELEMENT,
        DataValue::Float64Array(values) => values.len() * ELEMENT,
        DataValue::BoolArray(values) => values.len() * ELEMENT,
        DataValue::DateTimeArray(values) => values.len() * ELEMENT,
        DataValue::GeoArray(values) => values.len() * ELEMENT,
        DataValue::GeoEcefArray(values) => values.len() * ELEMENT,
        DataValue::Null
        | DataValue::Bool(_)
        | DataValue::Int64(_)
        | DataValue::Float64(_)
        | DataValue::DateTime(_)
        | DataValue::Geo(_)
        | DataValue::GeoEcef(_) => ELEMENT,
        // No lexical field holds these.
        DataValue::Vector(_) | DataValue::VectorArray(_) => 0,
    }
}

/// What a put works out before its WAL append and applies after it
/// (Issues #1326, #1492, #1517).
///
/// Preparing everything that can reject the document before the append
/// leaves no WAL record when it does, and preparing everything that does
/// not need the internal id the append assigns keeps the vector writer
/// lock, held from before the append to the finish, short.
struct PreparedPut {
    /// The document's stored fields, for the document store.
    stored: Document,
    /// The document's lexical fields, analyzed.
    lexical: crate::lexical::store::PreparedLexicalDocument,
    /// The document's vector fields, embedded, validated and pooled.
    vectors: Vec<crate::vector::writer::FieldVectors>,
}

/// Unified Engine that manages both Lexical and Vector indices.
///
/// This engine acts as a facade, coordinating document ingestion and search
/// across the underlying specialized engines. All index mutations are
/// WAL-backed via [`DocumentLog`] for crash-recovery durability.
///
/// A system field `_id` is automatically injected into every indexed document
/// to track the external document identifier.
pub struct Engine {
    schema: RwLock<Schema>,
    /// The lexical store. `Arc` so the [`CommitTimer`] can share it as a
    /// sub-part (a timer holding the whole `Engine` would be a reference cycle);
    /// every access is through `&self` methods, so the `Arc` is transparent.
    lexical: Arc<LexicalStore>,
    /// The vector store. `Arc` for the same reason as [`Self::lexical`].
    ///
    /// A put, and a delete that needs the writer, lock its writer (see
    /// [`VectorWriteLock`]) after [`Self::id_locks`] and
    /// [`Self::schema_change_lock`], before their WAL append, and
    /// hold it to their finish (Issue #1517): the WAL, lexical, document
    /// store and watermark locks are taken inside it. Nothing takes the
    /// writer lock while holding one of those; the commit ladder releases
    /// each of them before it takes the next.
    vector: Arc<VectorStore>,
    log: Arc<DocumentLog>,
    /// Pre-constructed analyzers registered at build time and consulted
    /// before built-in names and `schema.analyzers` when resolving
    /// per-field analyzer references. See
    /// [`EngineBuilder::register_runtime_analyzer`].
    runtime_analyzers: HashMap<String, Arc<dyn Analyzer>>,
    /// Optional LRU cache for query-time embeddings (Issue #678).
    ///
    /// `None` when the cache is disabled (the default); enabled via
    /// [`EngineBuilder::embedding_cache_capacity`]. Shared (via `Arc`) with
    /// the [`VectorQueryParser`](crate::vector::query::parser::VectorQueryParser)
    /// built in [`Self::unified_query_parser`], so both the direct
    /// `Payloads` path and the DSL path hit the same cache.
    embedding_cache: Option<Arc<EmbeddingCache>>,
    /// The DSL's patterns for the schema's vector fields (Issue #1823),
    /// shared by the parsers [`Self::unified_query_parser`] builds and
    /// rebuilt by the first of them after the vector fields change.
    dsl_vector_patterns: parking_lot::Mutex<Option<Arc<self::query::VectorClausePatterns>>>,
    /// Auto-commit policy (Issue #890). `Manual` by default; a non-`Manual`
    /// policy runs the commit ladder automatically during ingestion, except
    /// `EveryDocs(0)` and `Interval(Duration::ZERO)`, which disable it.
    commit_policy: CommitPolicy,
    /// Limits on the shape of one search or suggest request (Issue #1965),
    /// checked before any work starts. Set with
    /// [`EngineBuilder::query_limits`].
    query_limits: self::limits::QueryLimits,
    /// Budgets of the query caches (Issue #2105), as the lexical store was
    /// opened with. Set with [`EngineBuilder::query_cache_limits`].
    query_cache_limits: self::cache_limits::QueryCacheLimits,
    /// Documents applied since the last commit, tracking progress toward the
    /// [`CommitPolicy::EveryDocs`] threshold. Incremented once per applied
    /// document in [`Self::index_internal`] and reset to `0` by
    /// [`Self::commit`], so both manual and auto commits keep the count
    /// consistent. Lock-free (mirrors [`DocumentLog`]'s counters); exact for
    /// serial ingestion, best-effort under concurrent writers. `Arc` so the
    /// [`CommitTimer`] shares the same counter and resets it on each timed
    /// commit.
    docs_since_commit: Arc<AtomicU64>,
    /// The WAL records whose mutation has been applied to **both** stores'
    /// NRT buffers (Issues #876, #1499).
    ///
    /// A mutation marks its record finished only after both stores accepted
    /// it (see [`Applying`]), so a commit can snapshot the
    /// [watermark](AppliedSeqs::watermark) up front and know that everything
    /// at or below it will be materialized by that commit, even while
    /// mutations of other ids are still applying below records that already
    /// finished. [`run_commit_ladder`] uses the snapshot as the WAL retain
    /// point and as both stores' checkpoint, so a record appended by a
    /// mutation racing the commit is preserved instead of being wiped by the
    /// truncate. `Arc` so the [`CommitTimer`] shares it.
    ///
    /// Sequence numbers continue across opens (Issue #1502), so
    /// [`Self::recover`] raises the watermark to the log's last sequence
    /// number (at least the stores' highest checkpoint) once every WAL record
    /// is replayed or covered: everything at or below it is then in both
    /// stores.
    applied: Arc<AppliedSeqs>,
    /// Per-external-id serialization for the delete-then-add upsert (#1049).
    ///
    /// [`Self::index_internal`] deletes any existing versions of an id and
    /// then indexes the new one; every step takes the underlying store locks
    /// separately, so without this two threads upserting the same id both
    /// find-and-delete, then both add, and the id ends up with several live
    /// versions. Sharded by hash so only genuine same-id contention
    /// serializes here — distinct ids keep embedding and analyzing in
    /// parallel, and only their WAL appends and store writes run one at a
    /// time, under the vector writer lock (Issue #1517; see [`Self::vector`]).
    ///
    /// A `tokio::sync::Mutex` because the guard is held across `await`
    /// points. Only one of [`Self::batch_turns`] is ever held when it is taken,
    /// so it cannot invert against the lexical writer → searcher order that
    /// [`LexicalStore::find_doc_ids_by_term`] maintains.
    id_locks: Arc<Vec<tokio::sync::Mutex<()>>>,
    /// One of them is held by a batch while it applies the documents it
    /// analyzed ahead (Issue #2060); see [`BatchTurns`].
    ///
    /// They make batches at the same time faster, and the index does not
    /// depend on them: without them, batches hand each other the locks of the
    /// stores and of the WAL for every document, which takes longer than
    /// applying it. [`Self::id_locks`], [`Self::schema_change_lock`] and the
    /// vector writer protect the documents of a batch as they do any other.
    /// Single writes, commits, schema changes, and batches of another size,
    /// go in between them.
    ///
    /// The outermost locks: a batch takes one of them while it holds no other
    /// lock, and nothing that a batch waits for during its turn waits for a
    /// turn itself. What keeps only some batches waiting must not keep all of
    /// them, so a batch gives the turn back before it waits for an id's lock,
    /// which a put may hold while it embeds, and before it embeds or analyzes
    /// a document, commits, or waits for its last fsync.
    batch_turns: [tokio::sync::Mutex<()>; BatchTurns::SIZES.len() + 1],
    /// Guards ingestion against a concurrent [`Self::update_field`] (Issue
    /// #1079), [`Self::add_field`] or [`Self::delete_field`] (Issue #1492).
    /// Ingestion (`index_internal`, `delete_documents`) takes a read lock —
    /// any number of writers can ingest concurrently — while the schema
    /// changes take a write lock, so a schema change never races a document
    /// that assumes the old fields. A put checks its document against the
    /// schema's `DynamicFieldPolicy` and coerces its values under the read
    /// lock, so it is coerced to the options it is indexed under (Issue
    /// #1498). Under `DynamicFieldPolicy::Dynamic` it first adds its
    /// undeclared fields with `add_field`, holding no lock, and adds a field
    /// again if a `delete_field` removed it before the put took the lock.
    ///
    /// A `tokio::sync::RwLock` because the guard must be held across
    /// `await` points (a `parking_lot::RwLock` guard is not `Send` across
    /// one). Taken *after* an [`Self::id_lock`] guard wherever both are
    /// held.
    ///
    /// It holds the generation of the fields, which every schema change
    /// raises as soon as it has the lock (Issue #2053): what was worked out
    /// from the fields under a read lock still holds under a later one if
    /// the generation is the same.
    schema_change_lock: tokio::sync::RwLock<u64>,
    /// Set once a mutation fails at or after its WAL append (Issue #1492);
    /// see [`WriteStop`]. `Arc` so the [`CommitTimer`] shares it.
    write_stop: Arc<WriteStop>,
    /// Background WAL flush timer for a [`WalSyncPolicy::Group`] configured with
    /// a `max_interval`. `None` when no interval is set, or when it is zero
    /// (Issue #1504; every append syncs instead). Held only to keep the
    /// timer thread alive for the engine's lifetime; dropping the engine stops
    /// it. Absent on `wasm32` (no background threads — the interval is ignored).
    #[cfg(not(target_arch = "wasm32"))]
    _wal_flush_timer: Option<WalFlushTimer>,
    /// Background auto-commit timer for [`CommitPolicy::Interval`] (Issue #892).
    /// `None` under any other policy, and under `Interval(Duration::ZERO)`
    /// (Issue #1504). Held only to keep the timer thread alive
    /// for the engine's lifetime; dropping the engine stops and joins it.
    /// Absent on `wasm32` (no background threads — `Interval` is a no-op).
    #[cfg(not(target_arch = "wasm32"))]
    _commit_timer: Option<CommitTimer>,
    /// Optional callback that persists the schema outside the engine's own
    /// storage (Issue #1078). See [`SchemaPersistHook`].
    schema_persist_hook: Option<SchemaPersistHook>,
    /// Held while [`Self::persist_current_schema`] copies the schema and
    /// saves the copy (Issue #1890), so that a save never leaves on disk a
    /// copy older than one already saved. A commit removes fields from
    /// [`Schema::pending_reindex`] and saves without the schema lock, which
    /// ingestion holds, alongside a schema change that saves too.
    schema_save_lock: parking_lot::Mutex<()>,
    /// Whether the last save of a schema change failed, and none succeeded
    /// since (Issue #2070). A document written then would lose the changed
    /// field when the index is opened again, under the schema saved before:
    /// [`Self::save_unsaved_schema`] saves it before the next put, `add_field`
    /// or commit, which fails while that fails.
    schema_unsaved: std::sync::atomic::AtomicBool,
    /// Exclusive lock on the root storage directory (Issue #1086), held for
    /// the engine's lifetime so a second `Engine` built over the same
    /// storage — another process, or another instance in this one — is
    /// rejected instead of silently corrupting data through unsynchronized
    /// concurrent writes. `None` when the storage backend doesn't support
    /// locking (see [`Storage::lock_manager`]). Held only to keep the lock
    /// alive; dropping the engine releases it (the concrete `StorageLock`
    /// types release themselves in their own `Drop` impl).
    _storage_lock: Option<Box<dyn crate::storage::StorageLock>>,
    /// Persisted, cross-process commit generation counter (Issue #1088),
    /// seeded from `commit_generation.json` at build time. Saved by
    /// [`run_commit_ladder`] whenever a commit actually applied something
    /// new, and advanced in memory once the save published it (Issue
    /// #1963); read back by [`Self::stats`].
    commit_generation: CommitGenerationTracker,
    /// How many warnings [`Self::warn_missing_documents`] logged, so that a
    /// test can count its own engine's (Issue #1821).
    #[cfg(test)]
    missing_document_warnings: std::sync::atomic::AtomicUsize,
}

impl Drop for Engine {
    /// While writes are accepted, record the watermark as the cached lexical
    /// writer's checkpoint, which the commit it runs when dropped persists
    /// (Issue #1499). No mutation is in flight while the engine is dropped,
    /// so every record up to the watermark is in that writer or already
    /// committed, and the next open replays the uncommitted records to the
    /// vector store only, as when mutations still set the checkpoint
    /// themselves. That commit runs outside the commit ladder, so the WAL is
    /// made durable first, as the ladder does (Issue #1537): otherwise the
    /// writer's state and checkpoint would be durable while records they
    /// cover are not.
    ///
    /// While writes are stopped (Issue #1492), discard the cached lexical
    /// writer without that commit instead: its buffer can hold a mutation
    /// that failed halfway, and only the replay decides what the index
    /// holds. No commit ran after the stop, so the WAL still holds every
    /// record since the last one, and the next open replays them all. The
    /// commit timer is stopped first, since it shares the lexical store.
    /// The writer is discarded the same way when making the WAL durable
    /// fails, and the next open replays the records the WAL kept.
    fn drop(&mut self) {
        if self.write_stop.reason().is_none() {
            match self.log.flush_wal() {
                Ok(()) => {
                    // A failure only leaves the checkpoint where the last
                    // commit put it, so the next open replays more.
                    let _ = self.lexical.set_pending_wal_seq(self.applied.watermark());
                    return;
                }
                Err(e) => log::warn!(
                    "dropping the engine: making the WAL durable failed, so the cached \
                     lexical writer is discarded without a commit: {e}"
                ),
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        drop(self._commit_timer.take());
        self.lexical.abandon_writer();
    }
}

use crate::engine::search::{FusionAlgorithm, SearchResult};

/// Whether a WAL record that fails to re-apply during recovery may be
/// discarded instead of failing the whole recovery (Issue #1326).
///
/// Only [`InvalidArgument`](LaurusError::InvalidArgument) qualifies: by
/// convention (Issue #1253) it means the input itself was invalid, so
/// retrying the exact same bytes on a later open can never succeed. Every
/// other error kind (I/O, an unreachable remote embedder, ...) may be
/// transient, and `recover`'s caller relies on retrying those on the next
/// open, so they keep propagating.
fn is_quarantinable(err: &LaurusError) -> bool {
    matches!(err, LaurusError::InvalidArgument(_))
}

/// Prefix an analyzer-resolution failure with the field it was resolved for.
///
/// The variant is kept, so an unknown analyzer name stays
/// [`InvalidArgument`](crate::error::LaurusError::InvalidArgument) (a caller
/// error) while a dictionary that fails to load stays
/// [`Analysis`](crate::error::LaurusError::Analysis) (a server-side failure).
fn analyzer_resolution_error(
    field: &str,
    err: crate::error::LaurusError,
) -> crate::error::LaurusError {
    use crate::error::LaurusError;

    let context = format!("Failed to resolve analyzer for field '{field}'");
    match err {
        LaurusError::InvalidArgument(msg) => {
            LaurusError::InvalidArgument(format!("{context}: {msg}"))
        }
        LaurusError::Analysis(msg) => LaurusError::Analysis(format!("{context}: {msg}")),
        other => other,
    }
}

/// Look up the definition of the embedder that vector field `field` names
/// in `option`, if it names one, and check that it fits the field.
///
/// A multi-vector field needs an embedder that produces token vectors, and
/// a single-vector field one that produces a vector per input; a
/// precomputed embedder fits either (Issue #1349).
///
/// # Errors
///
/// Returns [`InvalidArgument`](crate::error::LaurusError::InvalidArgument)
/// if `schema.embedders` does not declare the embedder or its output does
/// not fit the field.
fn field_embedder_definition<'a>(
    schema: &'a Schema,
    field: &str,
    option: &schema::FieldOption,
) -> Result<Option<&'a schema::embedder::EmbedderDefinition>> {
    use schema::embedder::EmbedderOutput;

    let Some(embedder) = option.embedder_name() else {
        return Ok(None);
    };
    let definition = schema.embedders.get(embedder).ok_or_else(|| {
        crate::error::LaurusError::invalid_argument(format!(
            "Unknown embedder '{embedder}' for field '{field}': not defined in schema.embedders"
        ))
    })?;
    let multi_vector = matches!(option, schema::FieldOption::MultiVector(_));
    let kind = definition.type_name();
    match (multi_vector, definition.output()) {
        (_, EmbedderOutput::Precomputed)
        | (true, EmbedderOutput::TokenVectors)
        | (false, EmbedderOutput::Vector) => Ok(Some(definition)),
        (true, EmbedderOutput::Vector) => {
            Err(crate::error::LaurusError::invalid_argument(format!(
                "Embedder '{embedder}' ({kind}) produces one vector per input, but field \
                 '{field}' is a multi-vector field that needs token vectors"
            )))
        }
        (false, EmbedderOutput::TokenVectors) => {
            Err(crate::error::LaurusError::invalid_argument(format!(
                "Embedder '{embedder}' ({kind}) produces token vectors, so it can only serve a \
                 multi-vector field, but field '{field}' holds one vector per document"
            )))
        }
    }
}

/// Check an embedder that serves multi-vector field `field` against the
/// field (Issue #1349): it must produce token vectors of the field's
/// dimension, or be a [`PrecomputedEmbedder`](crate::embedding::precomputed::PrecomputedEmbedder).
///
/// Single-vector fields are not checked: their dimension is only known
/// once a vector is embedded, which ingestion already validates.
///
/// # Errors
///
/// Returns [`InvalidArgument`](crate::error::LaurusError::InvalidArgument)
/// when the embedder does not fit.
fn check_field_embedder(
    field: &str,
    option: &schema::FieldOption,
    embedder: &dyn Embedder,
) -> Result<()> {
    let schema::FieldOption::MultiVector(multi) = option else {
        return Ok(());
    };
    match embedder.as_token_embedder() {
        Some(tokens) if tokens.token_dimension() != multi.dimension => {
            Err(crate::error::LaurusError::invalid_argument(format!(
                "Field '{field}' has dimension {}, but its embedder '{}' produces {}-dimensional \
                 token vectors",
                multi.dimension,
                embedder.name(),
                tokens.token_dimension()
            )))
        }
        Some(_) => Ok(()),
        None if embedder
            .as_any()
            .is::<crate::embedding::precomputed::PrecomputedEmbedder>() =>
        {
            Ok(())
        }
        None => Err(crate::error::LaurusError::invalid_argument(format!(
            "Field '{field}' is a multi-vector field, but its embedder '{}' produces one vector \
             per input instead of token vectors",
            embedder.name()
        ))),
    }
}

/// The first stage of a search, built once before the search runs.
///
/// [`Engine::rank_round`] runs it for a given candidate count; a grouped
/// search runs it once per pool size it tries (Issue #1297), so the query
/// is parsed, the filter evaluated and the vectors embedded only once.
struct FirstStage {
    /// Whether both lists run and are fused.
    hybrid: bool,
    /// The lexical request, without its limit.
    lexical: Option<crate::lexical::search::searcher::LexicalSearchRequest>,
    /// The vector request with embedded vectors, without its limit.
    vector: Option<crate::vector::store::request::VectorSearchRequest>,
    /// How a hybrid search fuses the lists.
    fusion_algorithm: FusionAlgorithm,
    /// Which documents a hybrid search keeps.
    hybrid_mode: self::search::HybridMode,
    /// How many matches the request counts for its total (Issue #1472).
    track_total_hits: self::search::TrackTotalHits,
}

/// One run of a [`FirstStage`]: the ranking, and how many hits each list
/// returned for what it was asked.
struct RankedRound {
    /// The ranked candidates as `(doc id, score)`, best first, rescored.
    ranked: Vec<(u64, f32)>,
    /// The lexical list's counts, if the search has one.
    lexical: Option<self::grouping::ListCount>,
    /// The vector list's counts, if the search has one.
    vector: Option<self::grouping::ListCount>,
    /// The search's total, if the request asked for one (Issue #1472).
    total_hits: Option<self::search::TotalHits>,
    /// The distances that a sort by distance ranked the candidates by, of
    /// those with a point (Issue #2143). Empty for any other search.
    distances: ahash::AHashMap<u64, f64>,
}

/// Refuse a `track_total_hits` of `UpTo(0)`, which would count nothing and
/// still ask every search to count (Issue #1472).
///
/// # Errors
///
/// [`LaurusError::InvalidArgument`] for `UpTo(0)`.
fn check_track_total_hits(track: self::search::TrackTotalHits) -> Result<()> {
    if track == self::search::TrackTotalHits::UpTo(0) {
        return Err(LaurusError::invalid_argument(
            "track_total_hits must count at least 1 match, got UpTo(0)",
        ));
    }
    Ok(())
}

/// The interrupt a search reads its page's documents under: its own, or,
/// for a search that allows partial results, its flag only, so that the
/// page is read past the time limit that cut the search (Issue #1980). The
/// page is bounded by the request's `offset + limit`.
fn page_interrupt(interrupt: &Interrupt) -> std::borrow::Cow<'_, Interrupt> {
    if interrupt.accepts_partial_results() {
        std::borrow::Cow::Owned(interrupt.flag_only())
    } else {
        std::borrow::Cow::Borrowed(interrupt)
    }
}

/// Combine lexical and vector hits into one ranking, best first.
///
/// `vector_hits` must be ranked best first: `WeightedSum` breaks its ties by
/// that order.
///
/// Lexical hits are fetched with `load_documents(false)`, so documents are
/// resolved after ranking (and pagination) instead of carried through here.
fn fuse_scores(
    lexical_hits: Vec<crate::lexical::query::SearchHit>,
    vector_hits: Vec<crate::vector::store::response::VectorHit>,
    fusion: FusionAlgorithm,
    mode: self::search::HybridMode,
) -> Vec<(u64, f32)> {
    // Collected upfront, for intersection filtering and for the ties.
    let lexical_ids: HashSet<u64> = lexical_hits.iter().map(|h| h.doc_id).collect();
    let vector_ranks: HashMap<u64, usize> = vector_hits
        .iter()
        .enumerate()
        .map(|(rank, h)| (h.doc_id, rank))
        .collect();
    let sums_scores = matches!(fusion, FusionAlgorithm::WeightedSum { .. });

    let mut fused_scores: HashMap<u64, f32> = HashMap::new();

    match fusion {
        FusionAlgorithm::RRF { k } => {
            for (rank, hit) in lexical_hits.into_iter().enumerate() {
                let rrf_score = 1.0 / (k + (rank + 1) as f64);
                *fused_scores.entry(hit.doc_id).or_insert(0.0) += rrf_score as f32;
            }
            for (rank, hit) in vector_hits.into_iter().enumerate() {
                let rrf_score = 1.0 / (k + (rank + 1) as f64);
                *fused_scores.entry(hit.doc_id).or_insert(0.0) += rrf_score as f32;
            }
        }
        FusionAlgorithm::WeightedSum {
            lexical_weight,
            vector_weight,
        } => {
            let lexical_min = lexical_hits
                .iter()
                .map(|h| h.score)
                .fold(f32::INFINITY, f32::min);
            let lexical_max = lexical_hits
                .iter()
                .map(|h| h.score)
                .fold(f32::NEG_INFINITY, f32::max);

            for hit in lexical_hits {
                let norm_score = if lexical_max > lexical_min {
                    (hit.score - lexical_min) / (lexical_max - lexical_min)
                } else {
                    1.0
                };
                *fused_scores.entry(hit.doc_id).or_insert(0.0) += norm_score * lexical_weight;
            }

            let vector_min = vector_hits
                .iter()
                .map(|h| h.score)
                .fold(f32::INFINITY, f32::min);
            let vector_max = vector_hits
                .iter()
                .map(|h| h.score)
                .fold(f32::NEG_INFINITY, f32::max);

            for hit in vector_hits {
                let norm_score = if vector_max > vector_min {
                    (hit.score - vector_min) / (vector_max - vector_min)
                } else {
                    1.0
                };
                *fused_scores.entry(hit.doc_id).or_insert(0.0) += norm_score * vector_weight;
            }
        }
    }

    // Intersection mode: keep only documents appearing in BOTH result sets.
    if mode == self::search::HybridMode::Intersection {
        fused_scores.retain(|id, _| lexical_ids.contains(id) && vector_ranks.contains_key(id));
    }

    let mut fused: Vec<(u64, f32)> = fused_scores.into_iter().collect();
    // `WeightedSum` normalizes vector scores that are all equal to 1.0, which
    // drops the order they were ranked in by distance, so a tie falls back to
    // that order, hits without a vector rank last (Issue #2081). RRF is a sum
    // of ranks already.
    let tie_rank = |id: &u64| match sums_scores {
        true => vector_ranks.get(id).copied().unwrap_or(usize::MAX),
        false => 0,
    };
    // Sort by fused score descending, breaking the remaining ties by
    // ascending doc id (Issue #1456) so identical requests return the same
    // order on every run -- the `HashMap` above iterates in a per-process
    // random order.
    fused.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| tie_rank(&a.0).cmp(&tie_rank(&b.0)))
            .then_with(|| a.0.cmp(&b.0))
    });
    fused
}

impl Engine {
    /// Create a new Unified Engine with default analyzer and no embedder.
    ///
    /// For custom analyzer or embedder configuration, use [`Engine::builder`].
    ///
    /// # Errors
    ///
    /// Returns an error if storage initialization, index creation, or
    /// WAL recovery fails, and
    /// [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument)
    /// if `schema` gives a vector field another dimension or distance than
    /// its files were written with, or an index kind that does not read them
    /// (Issue #1547), or a lexical field an option that differs from the one
    /// its segments were written with by a change that rewrites them (Issue
    /// #1873); see [`EngineBuilder::build`].
    pub async fn new(storage: Arc<dyn Storage>, schema: Schema) -> Result<Self> {
        EngineBuilder::new(storage, schema).build().await
    }

    /// Create an [`EngineBuilder`] for custom configuration.
    ///
    /// # Example
    ///
    /// ```ignore
    /// let engine = Engine::builder(storage, schema)
    ///     .analyzer(Arc::new(StandardAnalyzer::default()))
    ///     .embedder(Arc::new(MyEmbedder))
    ///     .build()
    ///     .await?;
    /// ```
    pub fn builder(storage: Arc<dyn Storage>, schema: Schema) -> EngineBuilder {
        EngineBuilder::new(storage, schema)
    }

    /// Recover index state from the document log.
    ///
    /// Replays every WAL record that is newer than each store's persisted
    /// `last_wal_seq` checkpoint. Recovery is **idempotent**: each record is
    /// re-applied under its originally recorded `doc_id`, so re-running it
    /// overwrites rather than duplicates. The lexical and vector stores track
    /// their checkpoints independently, so a commit that failed partway (leaving
    /// the stores at different `last_wal_seq` values) is reconciled here — each
    /// store re-applies only what it is missing. See [`Self::commit`] for the
    /// ordering guarantees that make this safe (Issue #821).
    ///
    /// Before reading the WAL, the log's sequence counter is raised above
    /// the highest checkpoint any store persisted (Issue #1502), so a record
    /// appended after this open is never at or below a checkpoint and is
    /// always replayed after a crash. Must run before anything else commits:
    /// [`EngineBuilder::build`] starts the [`CommitTimer`] only afterwards.
    ///
    /// The replay sets no checkpoint. Once every record is applied, discarded
    /// or covered, the [watermark](AppliedSeqs::watermark) is raised to the
    /// log's last sequence number, and the commit that ends the recovery
    /// records it as both stores' checkpoint (Issue #1499). A recovery that
    /// fails partway leaves the checkpoints where the last commit put them,
    /// so the next open replays those records again.
    ///
    /// A record whose re-application fails is normally a fatal error for
    /// recovery (and therefore for [`EngineBuilder::build`]), since retrying
    /// a deterministic rejection would just fail the same way on every
    /// future open. As a backstop for an index a build predating Issue
    /// #1326 already left in that state — new writes can no longer produce
    /// such a record, see [`Engine::index_internal`] — a record neither
    /// store has checkpointed yet (so its originating `put`/`add` already
    /// returned this same error to its caller) is instead logged and
    /// discarded when the failure is [`quarantinable`](is_quarantinable):
    /// an [`InvalidArgument`](crate::error::LaurusError::InvalidArgument),
    /// meaning the input itself, not a transient condition, was the problem.
    ///
    /// Each record is one whole mutation (Issue #1522): a put's record
    /// names the versions it replaces, which each store deletes together
    /// with the insert, and a delete's record every document it deletes.
    /// Everything that can reject a put's document runs before either store
    /// changes, so a discarded put also keeps the versions it would have
    /// replaced. A WAL from before v4 holds a put's deletes as records of
    /// their own and replays as it always did. A WAL whose version this
    /// build does not know fails the open (Issue #1507; see
    /// [`DocumentLog::replay`]). A replay that fails partway leaves the
    /// lexical writer with the records before the failure: the caller
    /// discards it, so that the next open replays them all.
    ///
    /// A record an older build left for a put whose lexical analysis failed
    /// (Issue #1492) still fails the open with that
    /// [`Analysis`](crate::error::LaurusError::Analysis) error, which is not
    /// quarantinable: an analyzer can also fail for a transient reason, and
    /// a record no store has checkpointed may just as well be an
    /// acknowledged put that was not committed yet. Such an index opens
    /// again once the analyzer accepts the text. New builds analyze before
    /// the WAL append and leave no such record, and a write that fails after
    /// its append stops writes instead, so that this replay applies it.
    async fn recover(&self) -> Result<()> {
        // Sequence numbers continue across opens (Issue #1502). A commit
        // empties the WAL, so the replay alone would let the next append
        // restart at 1, at or below the checkpoints the stores persisted,
        // and the replay below would skip that write after a crash. Assign
        // every new sequence number above the HIGHEST checkpoint: the
        // lexical one and every vector field's, not the vector store's
        // `last_wal_seq()` (a minimum, see `VectorStore::highest_wal_seq`).
        let seq_floor = self
            .lexical
            .last_wal_seq()
            .max(self.vector.highest_wal_seq());
        self.log.advance_seq_past(seq_floor);

        // The replay syncs next_doc_id with the doc_store segments, and reads
        // one record at a time (Issue #630): the WAL may hold more documents
        // than fit in memory. Finishing it cuts a partially written record
        // off the end of the WAL (Issue #1503), so the next append follows
        // the last complete record even when nothing below is applied and no
        // commit rewrites the WAL.
        let mut replay = self.log.replay()?;
        let mut next = replay.next_record()?;

        if next.is_none() {
            replay.finish()?;
            // Nothing to replay: every record at or below the floor was
            // truncated by a commit that completed in both stores. Start
            // the watermark there: the next append gets the number after
            // it, which could never finish into a watermark left at 0, and
            // the next commit's `truncate_retaining_after` would see
            // `last_seq()` above its retain point and rewrite the empty WAL
            // instead of taking its fast path (Issue #1499). And record it
            // as committed, or that same commit would advance the generation
            // with nothing applied (#1088) and run the whole ladder for
            // nothing (#1509). Every doc id the log has assigned is in every
            // store, so the document store's merges may drop any of them
            // that lexical holds dead (Issue #1798).
            self.applied
                .raise_to(seq_floor, self.log.next_doc_id().saturating_sub(1));
            self.commit_generation
                .mark_committed(self.applied.progress(), self.applied.watermark());
            return Ok(());
        }

        // `vector.last_wal_seq()` is itself an aggregate when the vector
        // store is a `MultiFieldVectorIndex` (Issue #948): each vector
        // field has its own independent sub-index and therefore its own
        // checkpoint, and the store reports the MINIMUM across all of
        // them -- the least-caught-up field, never the most. A `max`
        // would let a lagging field's WAL records be skipped here forever
        // (`record.seq <= vector_last_seq` would already be true for them).
        // The `min` instead makes an already-caught-up field replay a few
        // extra records it does not need; that is safe because recovery
        // re-applies each record's upsert under its recorded `doc_id`
        // (delete-then-add), which is idempotent.
        let vector_last_seq = self.vector.last_wal_seq();
        let lexical_last_seq = self.lexical.last_wal_seq();

        let mut applied = false;
        while let Some(record) = next.take() {
            next = replay.next_record()?;
            // As before a put, so that the replay takes no more memory than
            // the puts did (Issue #630).
            self.log.flush_documents_if_full()?;
            if record.seq <= vector_last_seq && record.seq <= lexical_last_seq {
                // Covered by both INDEX checkpoints — their replay can be
                // skipped. Before the lexical checkpoint became real this
                // branch was unreachable (the trait default pinned
                // `lexical_last_seq` to 0), so both obligations below are
                // new with #1023.
                //
                // The document store is NOT covered by the guard: it has no
                // checkpoint of its own, and the commit ladder persists it
                // AFTER the indexes — so a crash between those steps leaves
                // both indexes checkpointed at N while the documents exist
                // only in the WAL. Re-store the payload unconditionally;
                // for a document that did reach disk this rewrites identical
                // content, so it is idempotent. Deletes need nothing here:
                // liveness is decided by the lexical index, which the
                // checkpoint does cover. A document the document store's
                // merges had dropped as dead (Issue #1798), or a commit had
                // left out (Issue #1822), is pending this way only until a
                // commit leaves it out again; lexical and vector hold it
                // deleted, so no read obtains its id.
                if let LogEntry::Upsert {
                    doc_id, document, ..
                } = &record.entry
                {
                    let stored_doc = self.filter_stored_fields(document);
                    self.log.store_document(*doc_id, stored_doc);
                    // Persist the restored documents via the commit below,
                    // exactly as a full replay would have.
                    applied = true;
                }
                continue;
            }
            applied = true;

            match record.entry {
                LogEntry::Upsert {
                    doc_id,
                    external_id,
                    document,
                    replaces,
                } => {
                    // Restore document into document store
                    let stored_doc = self.filter_stored_fields(&document);
                    self.log.store_document(doc_id, stored_doc);

                    // Re-index into both stores using the recorded doc_id, in
                    // the same order `index_internal` uses (Issues #1326,
                    // #1522): embed+validate the vector fields and analyze
                    // the lexical ones before touching either store, so
                    // neither store is mutated for a record this build would
                    // reject, and a quarantined put keeps the versions it
                    // would have replaced. `neither_checkpointed` is true
                    // only when BOTH stores still need this record applied —
                    // i.e. the record was never durably committed anywhere,
                    // so the `put`/`add` that wrote it already returned this
                    // same error to its caller, and quarantining it here loses
                    // no acknowledged write. A record only one store still
                    // needs (a commit that crashed between the two stores)
                    // is NOT quarantined even on the same error kind: the
                    // other store already holds it durably.
                    let neither_checkpointed =
                        record.seq > lexical_last_seq && record.seq > vector_last_seq;
                    let discard = |e: &LaurusError| {
                        log::warn!(
                            "recover: discarding WAL record {} (doc_id {doc_id}, id '{external_id}'): {e}",
                            record.seq
                        );
                    };

                    let vectors = if record.seq > vector_last_seq {
                        let vector_fields = self.vector_field_refs(&document);
                        match self.vector.embed_fields(&vector_fields).await {
                            Ok(vectors) => Some(vectors),
                            Err(e) if neither_checkpointed && is_quarantinable(&e) => {
                                discard(&e);
                                continue;
                            }
                            Err(e) => return Err(e),
                        }
                    } else {
                        None
                    };

                    let lexical = if record.seq > lexical_last_seq {
                        let prepared = {
                            let schema = self.schema.read();
                            self.lexical
                                .prepare_upsert(&mut Self::lexical_fields(&schema, &document))
                        };
                        match prepared {
                            Ok(prepared) => Some(prepared),
                            Err(e) if neither_checkpointed && is_quarantinable(&e) => {
                                discard(&e);
                                continue;
                            }
                            Err(e) => return Err(e),
                        }
                    } else {
                        None
                    };

                    // A put's previous versions are deleted together with the
                    // insert, in each store that has not checkpointed the
                    // record. Records older than WAL v4 replace nothing: their
                    // deletes are records of their own.
                    if let Some(prepared) = lexical {
                        for &previous in &replaces {
                            self.lexical.delete_document_by_internal_id(previous)?;
                        }
                        self.lexical.apply_prepared_upsert(doc_id, prepared)?;
                    }
                    if let Some(vectors) = vectors {
                        for &previous in &replaces {
                            self.vector.delete_document_by_internal_id(previous).await?;
                        }
                        self.vector.write_prepared(doc_id, vectors).await?;
                    }
                }
                LogEntry::Delete {
                    doc_ids,
                    external_id: _,
                } => {
                    if record.seq > lexical_last_seq {
                        for &doc_id in &doc_ids {
                            self.lexical.delete_document_by_internal_id(doc_id)?;
                        }
                    }
                    if record.seq > vector_last_seq {
                        for &doc_id in &doc_ids {
                            self.vector.delete_document_by_internal_id(doc_id).await?;
                        }
                    }
                }
            }
        }

        replay.finish()?;

        // Every record is now applied, discarded or covered by both
        // checkpoints, so everything at or below the log's last sequence
        // number (at least the floor, Issue #1502) is in both stores. Raised
        // only now, so no commit can take it as its retain point or
        // checkpoint while a store still lacks a record at or below it. The
        // replay sets no checkpoint itself: the commit below records this
        // watermark as both stores' (Issue #1499). The generation's baseline
        // stays at 0: the commit below advances the generation for a replay,
        // and a WAL holding only covered `Delete`s (no commit here) advances
        // it at the next commit, as the session that wrote them never got
        // to. Likewise every doc id the log has assigned is in every store
        // that holds it at all, so the document store's merges may drop any
        // of them that lexical holds dead (Issue #1798).
        self.applied.raise_to(
            self.log.last_seq(),
            self.log.next_doc_id().saturating_sub(1),
        );

        // Persist the replayed state right away (Issue #875). Deletion
        // persistence is deferred to commit, so without this a freshly
        // reopened index would serve the *old* versions of upserted/deleted
        // documents to searchers until the caller's next commit — replayed
        // deletions only exist in the writer's in-memory bitmaps until then.
        // Committing here also bounds re-replay work: the WAL is truncated,
        // so a subsequent crash replays nothing instead of the same records
        // again. Safe against a crash *during* this commit: the WAL is only
        // truncated after every store has committed, and replay is
        // idempotent.
        if applied {
            self.commit_accepted().await?;
        }
        Ok(())
    }

    /// Put (upsert) a document.
    ///
    /// Everything that can reject the document runs first: its vector
    /// fields are embedded and validated, its lexical fields are analyzed,
    /// a full lexical, document or vector buffer is flushed, and both stores'
    /// writers are created (Issues #1326, #1479, #1492, #630). Only once that
    /// succeeds are a document with the same external ID's chunks deleted and
    /// the new document indexed. A rejection (e.g. an unsupported input
    /// type, the wrong dimension, a vector field the index cannot build
    /// with, an analyzer error) thus leaves the previous version in place
    /// and never reaches the WAL. A `_id` field is automatically inserted into the document
    /// with the provided `id` value. A WAL entry is written before any
    /// index mutation, to ensure durability.
    ///
    /// The put is one WAL record, which holds the document and names the
    /// previous versions it replaces (Issue #1522). They are deleted only
    /// after that record is written, and the replay deletes them and adds
    /// the document together, so after any failure the reopened index holds
    /// either the previous versions or the new one, never neither.
    ///
    /// The document fields are routed to the appropriate underlying stores
    /// (lexical or vector) based on the schema field configuration.
    ///
    /// From the WAL append on, a failure, such as an I/O error writing the
    /// record or loading a deletion bitmap, can no longer be undone in this
    /// process (Issue #1492). The call returns that error, and the engine
    /// stops accepting writes: every later write, commit and schema change
    /// fails with [`LaurusError::WritesStopped`] until the index is
    /// reopened (see [`Self::write_stop_reason`]). Until then a lookup by
    /// `_id` may show the failed put. Reopening replays the
    /// WAL, which applies this put, replacing the previous version, if its
    /// record reached the WAL in full; otherwise the previous version stays.
    /// Writes stop the same way when the call panics after the append but
    /// before the put finished applying to both stores (Issue #1499): the
    /// stores may then hold it in part, and no commit may truncate its
    /// record. Cancelling the call (dropping its future) does not stop
    /// writes: the put waits for everything it needs, such as the vector
    /// writer a commit holds, before its WAL record, and runs from there to
    /// its finish without an await (Issue #1517), so a cancelled put has
    /// either written nothing or finished. It then waits for its record to
    /// be durable (Issue #2062): cancelled there, it stays applied, and its
    /// record becomes durable at the WAL's next fsync.
    ///
    /// # Parameters
    ///
    /// - `id` - The external document identifier. It must not be empty.
    /// - `doc` - The document to index.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`], and writes nothing, if `id`
    /// is empty (Issue #2160).
    ///
    /// Returns an error if embedding/validating the document's vector
    /// fields or analyzing its lexical fields fails, if the WAL write,
    /// deletion of existing documents, or indexing into either the lexical
    /// or vector store fails, or [`LaurusError::WritesStopped`] once writes
    /// stopped. Writes nothing and returns the error of the schema-persist
    /// hook while a changed schema cannot be saved (Issue #2070; see
    /// [`EngineBuilder::persist_schema_with`]).
    pub async fn put_document(&self, id: &str, doc: Document) -> Result<()> {
        let seq = self.index_internal(id, doc, false, None, None).await?;
        self.make_durable(seq).await?;
        // Auto-commit if the CommitPolicy threshold was reached (#890).
        self.maybe_auto_commit().await?;
        Ok(())
    }

    /// Add a document as a new chunk (always appends, never deletes existing).
    ///
    /// Unlike [`put_document`](Self::put_document), this method does **not**
    /// delete existing documents with the same external ID. Multiple chunks
    /// can share the same ID, which is useful for indexing parts of a large
    /// document (e.g. paragraphs or pages) separately while keeping them
    /// associated with the same logical document.
    ///
    /// A `_id` field is automatically inserted into the document with the
    /// provided `id` value. Everything that can reject the chunk runs first,
    /// as for [`Self::put_document`] (Issues #1326, #1479, #1492); a WAL
    /// entry is written only once that succeeds, before any index mutation,
    /// to ensure durability. A failure at or after the WAL append stops
    /// writes until the index is reopened, and the reopen applies the
    /// chunk if its entry reached the WAL in full, also as for
    /// [`Self::put_document`].
    ///
    /// # Parameters
    ///
    /// - `id` - The external document identifier (may duplicate existing IDs).
    ///   It must not be empty.
    /// - `doc` - The document chunk to index.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`], and writes nothing, if `id`
    /// is empty (Issue #2160).
    ///
    /// Returns an error if embedding/validating the chunk's vector fields
    /// or analyzing its lexical fields fails, if the WAL write or indexing
    /// into either the lexical or vector store fails, or
    /// [`LaurusError::WritesStopped`] once writes stopped. Also fails, as
    /// [`Self::put_document`] does, while the schema cannot be saved (Issue
    /// #2070).
    pub async fn add_document(&self, id: &str, doc: Document) -> Result<()> {
        let seq = self.index_internal(id, doc, true, None, None).await?;
        self.make_durable(seq).await?;
        // Auto-commit if the CommitPolicy threshold was reached (#890).
        self.maybe_auto_commit().await?;
        Ok(())
    }

    /// Index a batch of documents, replacing any existing documents that
    /// share an external ID (batched form of [`Self::put_document`]).
    ///
    /// Documents are applied **sequentially, in input order** — the WAL
    /// doc_id/seq allocation order is the crash-recovery replay order, and
    /// duplicate external IDs within one batch must dedup exactly like the
    /// equivalent sequence of [`Self::put_document`] calls (the last
    /// occurrence wins). Only their lexical analysis runs ahead of that, for
    /// up to 256 documents at a time, on the calling thread and on up to half
    /// of the threads of rayon's pool (Issue #2053).
    ///
    /// Batches put at the same time take turns with the documents they
    /// analyzed ahead (Issue #2060), up to 256 of them or for a few
    /// milliseconds, which is faster than one document each. Those of at most
    /// 32 documents, those of at most 128, and longer ones do not wait for each
    /// other. Single writes, commits and searches do not wait for a turn,
    /// except on the call's own thread, which it yields at the end of each
    /// turn. A batch that is no longer polled may keep others waiting, as any
    /// call that holds a lock may: drop it instead.
    ///
    /// Under the default [`WalSyncPolicy::PerRecord`](crate::store::log::WalSyncPolicy)
    /// the whole batch is made durable with a **single WAL fsync** at batch
    /// end instead of one per record, on both the success and the error path.
    /// When the call returns `Ok`, every document in the batch is as durable
    /// as a singular put.
    ///
    /// # Parameters
    ///
    /// - `docs` - `(external_id, document)` pairs, applied in order.
    ///   An empty batch is a no-op.
    ///
    /// # Errors
    ///
    /// Fails fast at the first document that cannot be applied, returning
    /// [`LaurusError::BatchIngest`](crate::error::LaurusError::BatchIngest) with the failing position, its external
    /// id, and the number of documents already applied. Applied documents
    /// are **not** rolled back: they stay in the WAL and NRT buffers,
    /// resolvable by `_id` at once, searchable after the next commit,
    /// durable at that commit, and replayed on crash recovery — so retrying
    /// the batch (or its suffix from `failed_index`) is idempotent. The
    /// failing document inherits the singular-put semantics: a rejection for
    /// an empty external id (Issue #2160), during embedding/validation,
    /// analysis, or while creating a writer
    /// (Issues #1326, #1479, #1492) never reaches the WAL, so there is
    /// nothing to replay or discard for it and its previous version, if
    /// any, is untouched; a failure at or after its WAL append stops
    /// writes, and reopening the index applies it whole or not at all,
    /// exactly as for a singular put. Once writes stopped, the first
    /// document fails the batch, with [`LaurusError::WritesStopped`] in the
    /// error's `source` field, and so it does with the error of the
    /// schema-persist hook while the schema cannot be saved (Issue #2070).
    ///
    /// If the fsync at the end fails, returns its error, with every document
    /// applied but perhaps lost in a crash, and writes stop until the index is
    /// reopened, unless a later flush can still mend it (Issue #2062).
    pub async fn put_documents(&self, docs: Vec<(String, Document)>) -> Result<()> {
        self.index_batch_internal(docs, false).await
    }

    /// Index a batch of document chunks, always appending (batched form of
    /// [`Self::add_document`]).
    ///
    /// Unlike [`Self::put_documents`], existing documents with the same
    /// external ID are **not** deleted, so a batch may legitimately repeat
    /// an ID to add multiple chunks of the same logical document in one
    /// call.
    ///
    /// Ordering, durability (single WAL fsync per batch under the default
    /// per-record policy), and fail-fast error semantics are identical to
    /// [`Self::put_documents`].
    ///
    /// # Parameters
    ///
    /// - `docs` - `(external_id, document)` pairs, applied in order.
    ///   An empty batch is a no-op.
    ///
    /// # Errors
    ///
    /// Fails fast with [`LaurusError::BatchIngest`](crate::error::LaurusError::BatchIngest); see
    /// [`Self::put_documents`] for the exact semantics.
    pub async fn add_documents(&self, docs: Vec<(String, Document)>) -> Result<()> {
        self.index_batch_internal(docs, true).await
    }

    /// Shared sequential loop behind [`Self::put_documents`] /
    /// [`Self::add_documents`].
    ///
    /// Calls [`Self::index_internal`] per document, which leaves the
    /// document's WAL record unsynced, and flushes the WAL exactly once at
    /// batch end on both exit paths, converting the first per-document
    /// failure into
    /// [`LaurusError::BatchIngest`](crate::error::LaurusError::BatchIngest).
    /// The documents of a [`Window`] are applied in turns if it says so (see
    /// [`BatchTurns`]). Dropping the call gives the turn back.
    ///
    /// # Parameters
    ///
    /// - `docs` - `(external_id, document)` pairs, applied in order.
    /// - `as_chunk` - `false` for put (delete-first) semantics, `true` for
    ///   add (append-chunk) semantics.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::BatchIngest`](crate::error::LaurusError::BatchIngest) on the first failing document,
    /// or the WAL flush error if the batch applied fully but the final
    /// fsync failed, after which writes stop until the index is reopened
    /// (Issue #2062); retrying the whole batch then is idempotent.
    async fn index_batch_internal(
        &self,
        docs: Vec<(String, Document)>,
        as_chunk: bool,
    ) -> Result<()> {
        if docs.is_empty() {
            return Ok(());
        }
        let total = docs.len();
        let mut docs = Arc::new(docs);
        let mut last_seq = 0;
        let mut window = Window::not_analyzed(0);
        let mut turns = BatchTurns::new(self, total);
        for index in 0..total {
            if window.ahead.is_empty() {
                turns.end().await;
                window = self.analyze_ahead(&docs, index).await;
                turns.wanted = window.in_turns;
            }
            turns.next_document().await;
            let analyzed = window.ahead.pop_front().flatten();
            let taken = Arc::get_mut(&mut docs).expect("the analysis gave the batch back");
            let (id, doc) = std::mem::take(&mut taken[index]);
            let in_a_turn = turns.held.is_some();
            let apply = self.index_internal(&id, doc, as_chunk, analyzed, Some(&mut turns));
            let applied = if in_a_turn {
                BatchTurns::without_yielding(apply).await
            } else {
                apply.await
            };
            match applied {
                Ok(seq) => last_seq = seq,
                Err(e) => {
                    turns.end().await;
                    // Make the applied prefix durable before reporting the
                    // failure, keeping the per-record durability contract at
                    // batch granularity. If the fsync itself fails, the next
                    // write and the next commit report that, so the
                    // per-document error remains the primary one.
                    let _ = self.log.wait_durable(last_seq).await;
                    return Err(crate::error::LaurusError::BatchIngest {
                        failed_index: index,
                        failed_id: id,
                        applied: index,
                        source: Box::new(e),
                    });
                }
            }
            // Auto-commit every `n` documents *within* the batch (#890). The
            // commit flushes the WAL itself, so each chunk becomes durable in
            // one fsync + one ladder (group-commit per chunk). A commit
            // failure is distinct from a per-document failure: surface it
            // directly (the applied prefix stays in the WAL and replays on
            // recovery) rather than as a `BatchIngest`.
            if self.auto_commit_is_due() {
                turns.end().await;
                // Another call may have committed meanwhile.
                self.maybe_auto_commit().await?;
            }
        }
        turns.end().await;
        self.log
            .wait_durable(last_seq)
            .await
            .map_err(|e| self.write_stop.record_if_closed(&self.log, e))
    }

    /// Analyze the next of a batch's documents ahead of their turn, on this
    /// thread and up to half of those of the rayon pool, without the lexical
    /// writer's lock (Issue #2053).
    ///
    /// Only saves work: [`Self::index_internal`] checks, converts and applies
    /// each document at its turn as it does any other, and analyzes it there
    /// unless its analysis from here still holds. A document whose analysis
    /// fails here is analyzed again at its turn, after the documents before
    /// it were applied, and fails there if the engine does not drop the value
    /// it fails for (`DynamicFieldPolicy::Ignore`).
    ///
    /// Analyzing a value before the engine has converted it to its field's
    /// type gives the analysis of the converted value: the analysis converts
    /// it by the same rules
    /// ([`coerce_for_option`](type_coercion::coerce_for_option)).
    ///
    /// # Arguments
    ///
    /// * `docs` - The documents of the batch. No other reference to them is
    ///   left once this returns.
    /// * `first` - The position of the next one, which is in `docs`.
    ///
    /// # Returns
    ///
    /// The next documents, at least one, with their analyses. They are to be
    /// applied in turns if all of them were analyzed here, and none has
    /// vectors that take long to prepare.
    async fn analyze_ahead(&self, docs: &Arc<Vec<(String, Document)>>, first: usize) -> Window {
        /// The documents of a window, and their weight (see
        /// [`analysis_weight`]), which bound the memory the analyses take:
        /// that of a text takes about ten times the text, and some fifty
        /// times while the text is split into tokens.
        const MAX_DOCS: usize = 256;
        const MAX_WEIGHT: usize = 1 << 20;
        /// Below both, asking other threads for help costs about what it
        /// saves.
        const MIN_DOCS: usize = 8;
        const MIN_WEIGHT: usize = 16 << 10;

        let left = &docs[first..];
        if cfg!(target_arch = "wasm32") || left.len() < 2 || self.write_stop.check().is_err() {
            return Window::not_analyzed(1);
        }
        let schema_guard = self.schema_change_lock.read().await;
        // A writer that cannot be created fails the document at its turn.
        let Ok(analyzer) = self.lexical.field_analyzer() else {
            return Window::not_analyzed(1);
        };
        // The names of the fields to analyze are copied, so that the schema's
        // lock is not held during the analysis: a commit may wait for it, and
        // the searches behind that commit.
        let mut lexical_fields = ahash::AHashSet::new();
        let (mut len, mut weight) = (0, 0);
        let mut in_turns = true;
        {
            let schema = self.schema.read();
            let dynamic = schema.dynamic_field_policy == schema::DynamicFieldPolicy::Dynamic;
            for (_, doc) in &left[..left.len().min(MAX_DOCS)] {
                // This document changes the fields, and with them the
                // analyses of those after it.
                let adds_fields = dynamic
                    && doc
                        .fields
                        .iter()
                        .any(|(name, value)| Self::needs_field(&schema, name, value));
                if adds_fields || weight >= MAX_WEIGHT {
                    break;
                }
                len += 1;
                in_turns &= !Self::prepares_vectors_at_length(&schema, doc);
                for (name, value) in Self::lexical_fields(&schema, doc) {
                    weight += analysis_weight(value);
                    if name != schema::RESERVED_ID_FIELD && !lexical_fields.contains(name) {
                        lexical_fields.insert(name.to_string());
                    }
                }
            }
        }
        let generation = *schema_guard;
        drop(schema_guard);
        if len < 2 || (len < MIN_DOCS && weight < MIN_WEIGHT) {
            return Window::not_analyzed(len.max(1));
        }

        #[cfg(test)]
        test_hooks::record_window(len);
        let mut analyses: Vec<Option<AnalyzedAhead>> =
            std::iter::repeat_with(|| None).take(len).collect();
        // The jobs return no error of their own.
        let parts = fanout::run(AnalyzeJobs {
            docs: Arc::clone(docs),
            first,
            len,
            lexical_fields,
            analyzer,
        })
        .unwrap_or_default();
        for (position, analyzed) in parts.into_iter().flatten() {
            analyses[position] = Some(AnalyzedAhead {
                generation,
                analyzed,
            });
        }
        Window {
            // One that is missing would be analyzed during the turn.
            in_turns: in_turns && analyses.iter().all(Option::is_some),
            ahead: analyses.into(),
        }
    }

    /// Whether `doc` holds a value for a vector field that takes more than a
    /// copy to prepare: text or bytes, which are embedded, or an array of
    /// token vectors, which may be pooled.
    fn prepares_vectors_at_length(schema: &Schema, doc: &Document) -> bool {
        doc.fields.iter().any(|(name, value)| {
            matches!(
                value,
                DataValue::Text(_) | DataValue::Bytes(..) | DataValue::VectorArray(_)
            ) && schema
                .fields
                .get(name)
                .is_some_and(|option| option.is_vector())
        })
    }

    /// Check that `id` can name a document (Issue #2160).
    ///
    /// The analyzer of the `_id` field gives no term for an empty text, so
    /// a document stored under an empty ID could not be found by it: it could
    /// not be replaced, read or deleted.
    ///
    /// # Arguments
    ///
    /// * `id` - The external ID that the caller passed.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] if `id` is empty.
    fn check_external_id(id: &str) -> Result<()> {
        if id.is_empty() {
            return Err(LaurusError::invalid_argument(
                "the external id of a document must not be empty",
            ));
        }
        Ok(())
    }

    /// Index one document: the body of the single and the batched puts.
    ///
    /// # Arguments
    ///
    /// * `id` - The document's external id.
    /// * `doc` - The document.
    /// * `as_chunk` - `false` to replace the id's versions, `true` to add one.
    /// * `ahead` - The document's analysis, when [`Self::analyze_ahead`] made
    ///   one. It is used if the fields have not changed since.
    /// * `turns` - Those of the batch it belongs to. The current one, if any,
    ///   ends early if the document has to wait for its id's lock, and with it
    ///   all of the window's if the fields have changed, so that the documents
    ///   are analyzed again.
    ///
    /// # Returns
    ///
    /// The sequence number of the document's WAL record, for the caller to
    /// make durable before it acknowledges the write (Issue #2062).
    async fn index_internal(
        &self,
        id: &str,
        mut doc: Document,
        as_chunk: bool,
        ahead: Option<AnalyzedAhead>,
        mut turns: Option<&mut BatchTurns<'_>>,
    ) -> Result<SeqNumber> {
        Self::check_external_id(id)?;

        // 1. Inject _id field
        use crate::data::DataValue;
        doc.fields
            .insert("_id".to_string(), DataValue::Text(id.to_string()));

        // 1b. Reject a field name in the reserved namespace before waiting
        // for anything. `_id` was just injected by the engine.
        for name in doc.fields.keys() {
            if name != schema::RESERVED_ID_FIELD {
                schema::validate_field_name(name)?;
            }
        }
        let dynamic =
            self.schema.read().dynamic_field_policy == schema::DynamicFieldPolicy::Dynamic;

        let (_id_guard, schema_guard) = loop {
            // 1c. Under `DynamicFieldPolicy::Dynamic`, add the document's
            // undeclared fields to the schema. `add_field` takes
            // `schema_change_lock` for writing, so this runs before the put
            // takes it below (Issue #1498).
            let undeclared = dynamic && {
                let schema = self.schema.read();
                let mut fields = doc.fields.iter();
                fields.any(|(name, value)| Self::needs_field(&schema, name, value))
            };
            if undeclared {
                if let Some(turns) = &mut turns {
                    turns.give_up();
                }
                self.add_undeclared_fields(&doc).await?;
            }
            // Serialize everything that follows against other mutations of
            // this same id (#1049). The delete and the add below take the
            // store locks separately, so without this guard two concurrent
            // upserts of one id both delete-then-add and leave two live
            // versions. Held across the whole sequence, including the WAL
            // append, so the log's record order for an id matches the order
            // the stores applied them in.
            let id_lock = self.id_lock(id);
            let id_guard = match id_lock.try_lock() {
                Ok(guard) => guard,
                Err(_) => {
                    if let Some(turns) = &mut turns {
                        turns.give_back();
                    }
                    id_lock.lock().await
                }
            };
            // Keep `update_field`, `add_field` and `delete_field` from
            // changing the fields from here to the end of this mutation,
            // including the internal delete below (Issues #1079, #1492):
            // the document is checked against the schema, coerced to its
            // fields' options, embedded, analyzed and written under the same
            // fields (Issue #1498). Taken after `id_guard`, as everywhere.
            let schema_guard = self.schema_change_lock.read().await;
            // Refuse before any work once writes stopped (Issue #1492), and
            // while the schema cannot be saved (Issue #2070).
            self.write_stop.check()?;
            self.save_unsaved_schema()?;
            // 1d. Apply the schema's `DynamicFieldPolicy` and coerce the
            // values, under the lock.
            let fits = {
                let schema = self.schema.read();
                Self::apply_dynamic_schema(&schema, &mut doc)?
            };
            if fits {
                break (id_guard, schema_guard);
            }
            // A `delete_field` removed a field of this document after 1c
            // added it, or after the put found it declared. The guards drop
            // here, and the put adds the field again, as a put that came
            // after the delete does.
        };

        // The fields the document was analyzed for are those it is indexed
        // under, or it is analyzed below (Issue #2053), and perhaps embedded:
        // the rest of its window no longer is what it was analyzed as.
        let ahead = ahead.filter(|ahead| ahead.generation == *schema_guard);
        if let (None, Some(turns)) = (&ahead, turns) {
            turns.give_up();
        }

        // 2. Prepare the vector document (extract vector fields only) and embed
        // it BEFORE anything durable or destructive happens (Issue #1326): a
        // document whose embedding is rejected (unsupported input type, wrong
        // dimension, an unconfigured field, NaN/infinity) must leave no WAL
        // record and must not delete a `put`'s previous version. Embedding was
        // already performed under both guards above (unchanged), just later in
        // the sequence; moving it here changes only the ordering, not the lock
        // scope.
        let vector_fields = self.vector_field_refs(&doc);
        let vectors = self.vector.embed_fields(&vector_fields).await?;
        // Analyze the lexical fields here as well, and flush the lexical
        // writer's buffer if it is full (Issue #1492): an analyzer error or
        // a failed flush after the WAL append likewise deleted the previous
        // version, and the record replayed into the same analyzer error on
        // every later open. Only buffering is left for after the append.
        let lexical = match ahead {
            Some(ahead) => {
                #[cfg(test)]
                test_hooks::record_analyzed_ahead();
                self.lexical.prepare_analyzed(ahead.analyzed)?
            }
            None => {
                // The fields cannot change under `schema_guard`, but a commit
                // may still wait to write to the schema, and the searches
                // behind it: its lock is not held during the analysis.
                let fields: Vec<_> = Self::lexical_fields(&self.schema.read(), &doc).collect();
                self.lexical.prepare_upsert(&mut fields.into_iter())?
            }
        };
        // The stored fields and the previous versions do not depend on the
        // internal id the append assigns, so they are worked out before the
        // vector writer is locked below, keeping that lock short. No other
        // mutation of this id can change the previous versions meanwhile
        // (`_id_guard`), and a commit does not change internal ids.
        let prepared = PreparedPut {
            stored: self.filter_stored_fields(&doc),
            lexical,
            vectors,
        };
        let previous = if as_chunk {
            Vec::new()
        } else {
            self.lexical.find_doc_ids_by_term("_id", id)?
        };

        // Lock the vector writer before the WAL append and hold it until
        // the put finished (Issue #1517). This is the put's last await: a
        // put cancelled while it waits here, for example for a commit that
        // holds the writer, has written nothing, and from the append on it
        // runs to its finish without waiting, so its future cannot be
        // dropped halfway (Issue #1499). Locking also
        // creates the writer, which fails for a field the index cannot
        // build with (an HNSW `m` below 2 in a schema persisted before the
        // field checks), even for a document without vectors (Issue
        // #1479); failing after the WAL append deleted the previous version
        // and left a record that every later open replayed into the same
        // error.
        let mut vector = self.vector.lock_writer().await?;
        // Writes may have stopped while this put embedded and analyzed its
        // document or waited for the vector writer; nothing durable has
        // happened yet (Issue #1492).
        self.write_stop.check()?;
        // Write the stored documents and the vectors out if they fill their
        // buffers, still before the append, as the lexical buffer above
        // (Issue #630). Under the vector writer's lock, for which the other
        // puts wait without blocking their threads; on the document store's
        // lock, they would block them until the segment is written.
        self.log.flush_documents_if_full()?;
        vector.flush_if_full()?;
        let seq = self.write_put(id, &doc, previous, prepared, &mut vector)?;
        drop(vector);

        // 7. Count the applied document toward the auto-commit threshold. The
        // trigger itself lives at the API boundary (see `maybe_auto_commit`),
        // not here, so this method's `Ok` keeps meaning "document applied" —
        // a commit failure never masquerades as a per-document index failure.
        self.docs_since_commit.fetch_add(1, Ordering::AcqRel);

        Ok(seq)
    }

    /// Wait until a single write's WAL record, and all before it, are durable
    /// as the [`WalSyncPolicy`] requires, before the write is acknowledged
    /// (Issue #2062). The write has released its locks by now, so that others
    /// go on, and those that wait as well share one fsync. Cancelled here, the
    /// write stays applied, and is durable after the WAL's next fsync.
    ///
    /// # Arguments
    ///
    /// * `seq` - The record's sequence number.
    ///
    /// # Errors
    ///
    /// Returns an error if the fsync fails, and stops writes (Issue #1492):
    /// the stores hold the write, the WAL may not.
    async fn make_durable(&self, seq: SeqNumber) -> Result<()> {
        self.log
            .wait_acknowledgeable(seq)
            .await
            .map_err(|e| self.write_stop.record(e))
    }

    /// Everything of a put from its WAL append to its finish: append one
    /// record holding the document and `previous`, the internal ids of the
    /// id's existing versions, then delete those from both stores and apply
    /// the document (Issues #1492, #1499, #1517, #1522).
    ///
    /// One record makes the put all or nothing on the next open: the
    /// previous versions are deleted only after the record is in the WAL,
    /// whose replay deletes them and adds the document together. A failed
    /// append thus changes nothing, and the previous versions stay. Each
    /// previous version used to get a delete record of its own before the
    /// document's, so a failure appending a later record left the earlier
    /// deletes for the replay, without the document.
    ///
    /// Synchronous on purpose: the caller took everything the put waits
    /// for, the vector writer last, before calling it, so nothing here
    /// waits, and dropping the put's future cannot leave it half applied.
    /// A failure from the append on stops writes.
    ///
    /// # Arguments
    ///
    /// * `id` - The document's external id.
    /// * `doc` - The document to append, with its `_id` field.
    /// * `previous` - The internal ids of `id`'s versions the document
    ///   replaces; empty for a chunk.
    /// * `prepared` - What the prepare step filtered, analyzed and embedded.
    /// * `vector` - The vector writer, locked before the append.
    ///
    /// # Returns
    ///
    /// The sequence number of the WAL record, which is not durable yet (see
    /// [`Self::make_durable`]).
    ///
    /// # Errors
    ///
    /// Returns an error if the WAL append, or applying a delete or the
    /// document to either store, fails.
    fn write_put(
        &self,
        id: &str,
        doc: &Document,
        previous: Vec<u64>,
        prepared: PreparedPut,
        vector: &mut VectorWriteLock<'_>,
    ) -> Result<SeqNumber> {
        // 3. Write-Ahead Log: assign doc_id + persist (before any index
        // updates). From here on a failure stops writes (Issue #1492): the
        // WAL then holds a mutation the stores may not, and the replay on
        // the next open, not this process, decides its outcome.
        let (doc_id, seq) = self
            .log
            .record_put(id, doc, &previous)
            .map_err(|e| self.write_stop.record(e))?;
        // Until both stores hold the whole put, the guard keeps commits from
        // truncating or checkpointing past its record (Issue #1499).
        let applying = self.applying(seq, Some(doc_id));
        let applied = previous
            .iter()
            .try_for_each(|&previous| self.apply_delete(previous, vector))
            .and_then(|()| {
                #[cfg(test)]
                test_hooks::run_after_previous_deleted();
                self.apply_upsert(doc_id, prepared, vector)
            });
        match applied {
            Ok(()) => applying.finish(),
            Err(e) => return Err(applying.fail(e)),
        }
        Ok(seq)
    }

    /// Steps 4 and 5 of [`Self::index_internal`]: everything after the
    /// document's WAL append, which the caller turns into a stop of writes
    /// on failure (Issue #1492).
    ///
    /// # Arguments
    ///
    /// * `doc_id` - What the WAL append assigned to the document.
    /// * `prepared` - What the prepare step filtered, analyzed and embedded.
    /// * `vector` - The vector writer, locked before the append.
    ///
    /// # Errors
    ///
    /// Returns an error if buffering the document in either store fails.
    fn apply_upsert(
        &self,
        doc_id: u64,
        prepared: PreparedPut,
        vector: &mut VectorWriteLock<'_>,
    ) -> Result<()> {
        // 4. Store only stored fields for retrieval (WAL has full data for recovery)
        self.log.store_document(doc_id, prepared.stored);

        // 5. Index into Lexical and Vector stores. Neither side can fail
        // here any more on a rejection it already had the chance to raise
        // before the append (see `VectorStore::write_vectors`'s doc
        // comment), where the lexical document was analyzed and the vector
        // writer created when it was locked; the vector side can still fail
        // on e.g. an I/O error loading a deletion bitmap. The lexical
        // rollback on failure keeps the two stores consistent for reads
        // until the index is reopened.
        self.lexical
            .apply_prepared_upsert(doc_id, prepared.lexical)?;
        if let Err(e) = vector.write_prepared(doc_id, prepared.vectors) {
            // Rollback lexical insert to maintain consistency
            let _ = self.lexical.delete_document_by_internal_id(doc_id);
            return Err(e);
        }
        // The stores' checkpoints are not set here: the commit records its
        // watermark as both (Issue #1499), once the caller marked this
        // record finished.
        Ok(())
    }

    /// Run the commit ladder if the [`CommitPolicy`] threshold has been reached
    /// (see [`Self::auto_commit_is_due`]).
    ///
    /// # Errors
    ///
    /// Propagates any error from [`Self::commit_accepted`].
    async fn maybe_auto_commit(&self) -> Result<()> {
        if self.auto_commit_is_due() {
            self.commit_accepted().await?;
        }
        Ok(())
    }

    /// Whether the [`CommitPolicy`] asks for a commit now.
    ///
    /// Never under [`CommitPolicy::Manual`] and [`CommitPolicy::EveryDocs`]
    /// with a zero count. Under `EveryDocs(n)` with `n > 0`, once the
    /// documents applied since the last commit reach `n`; [`Self::commit`]
    /// resets the counter. Asked at ingestion API boundaries (after each
    /// singular put/add, and after each document inside a batch), never inside
    /// [`Self::index_internal`], so the commit's error is reported as a commit
    /// error rather than a document-index failure.
    ///
    /// Not once writes stopped either (Issue #1492): the document that
    /// reached the threshold was applied and is in the WAL, so its caller is
    /// told `Ok`, and the next write reports the stop.
    fn auto_commit_is_due(&self) -> bool {
        let CommitPolicy::EveryDocs(n) = self.commit_policy else {
            return false;
        };
        self.write_stop.reason().is_none()
            && n > 0
            && self.docs_since_commit.load(Ordering::Acquire) >= n as u64
    }

    /// Whether [`DynamicFieldPolicy::Dynamic`](schema::DynamicFieldPolicy::Dynamic)
    /// adds the field `name`, holding `value`, to `current` before a put of
    /// it: a field other than `_id`, with a value other than null, that
    /// `current` does not declare.
    ///
    /// [`Self::add_undeclared_fields`] adds these fields, and
    /// [`Self::apply_dynamic_schema`] checks under the lock that none is
    /// left, both through this one predicate (Issue #1498): a field that one
    /// of them left out and the other still required would be added over
    /// and over.
    ///
    /// # Arguments
    ///
    /// * `current` - The schema as it stands.
    /// * `name` - The field's name.
    /// * `value` - The document's value for the field.
    ///
    /// # Returns
    ///
    /// `true` if the field must be added before the put.
    fn needs_field(current: &Schema, name: &str, value: &crate::data::DataValue) -> bool {
        name != schema::RESERVED_ID_FIELD
            && !matches!(value, crate::data::DataValue::Null)
            && !current.fields.contains_key(name)
    }

    /// Add to the schema every field of `doc` that
    /// [`DynamicFieldPolicy::Dynamic`](schema::DynamicFieldPolicy::Dynamic)
    /// adds (see [`Self::needs_field`]), with the type inferred from its
    /// value (see [`type_inference::infer_option_from_data_value`]).
    ///
    /// [`Self::index_internal`] calls this before it takes its locks, since
    /// [`Self::add_field`] takes [`Engine`]'s `schema_change_lock` for
    /// writing (Issue #1498). The values are left as they are:
    /// [`Self::apply_dynamic_schema`] coerces them under the lock, to the
    /// option each field has then. That is the inferred one unless another
    /// call changed it in between, or added the field first with another
    /// type.
    ///
    /// # Arguments
    ///
    /// * `doc` - The document whose undeclared fields to add.
    ///
    /// # Errors
    ///
    /// Returns an error when an undeclared field's value holds a `NaN` or
    /// infinite number, or has a type that cannot be inferred (raw vectors
    /// or bytes), or when adding a field fails, as [`Self::add_field`]
    /// does, also when only saving the schema fails. A field another call
    /// added first is not an error.
    async fn add_undeclared_fields(&self, doc: &Document) -> Result<()> {
        for (name, value) in &doc.fields {
            let needed = Self::needs_field(&self.schema.read(), name, value);
            if !needed {
                continue;
            }
            // An undeclared value is checked here, before its field is
            // added to the schema, for a `NaN` or infinite number, as a
            // declared field's value is when it is coerced (Issue #1604).
            type_coercion::check_finite(name, value)?;
            let Some(option) = type_inference::infer_option_from_data_value(value)? else {
                continue;
            };
            // `None` when another put, or an `add_field` call, added the
            // field since the check above, as this put needs. Every failure
            // is returned, also the lexical index's "already exists" when
            // the field is in the index but not in the schema, which the put
            // would otherwise retry forever (Issue #1498). The schema is not
            // looked at here: it may have changed again (Issue #2065).
            self.add_field_unless_declared(name, option).await?;
        }
        Ok(())
    }

    /// Apply the schema's [`DynamicFieldPolicy`](schema::DynamicFieldPolicy)
    /// to a document's fields and coerce their values, in place.
    ///
    /// [`Self::index_internal`] calls this holding its id lock and
    /// [`Engine`]'s `schema_change_lock` for reading, so the fields cannot
    /// change until the document is written: it is coerced to the options
    /// it is indexed under (Issue #1498). Reserved names were rejected
    /// before.
    ///
    /// - **Declared fields**, including one this put added: the value is
    ///   coerced to the field's option (see [`type_coercion::coerce_value`]).
    ///   A value that cannot be is dropped under `Ignore` and an error
    ///   otherwise.
    /// - **Undeclared fields**: handled according to the policy:
    ///   - `Strict`: the put fails with an error.
    ///   - `Dynamic`: [`Self::add_undeclared_fields`] added each before the
    ///     lock was taken. When one is missing, a `delete_field` removed it
    ///     in between, and this returns `false` without changing the
    ///     document, for the put to add it again. A null value is dropped.
    ///   - `Ignore`: the field is dropped.
    /// - `_id` is kept as it is.
    ///
    /// # Arguments
    ///
    /// * `current` - The schema, read under the lock.
    /// * `doc` - The document to normalise in place.
    ///
    /// # Returns
    ///
    /// `true` once the document fits `current`, or `false` when, under
    /// `Dynamic`, a field must be added first.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LaurusError::invalid_argument`] when:
    ///
    /// - Strict policy is set and the document has an undeclared field.
    /// - A declared field's value cannot be coerced to its type, under
    ///   Strict or Dynamic.
    fn apply_dynamic_schema(current: &Schema, doc: &mut Document) -> Result<bool> {
        let policy = current.dynamic_field_policy;
        match policy {
            schema::DynamicFieldPolicy::Dynamic => {
                if doc
                    .fields
                    .iter()
                    .any(|(name, value)| Self::needs_field(current, name, value))
                {
                    return Ok(false);
                }
            }
            schema::DynamicFieldPolicy::Strict => {
                let names: Vec<&str> = doc
                    .fields
                    .keys()
                    .filter(|name| {
                        *name != schema::RESERVED_ID_FIELD && !current.fields.contains_key(*name)
                    })
                    .map(String::as_str)
                    .collect();
                if !names.is_empty() {
                    return Err(crate::error::LaurusError::invalid_argument(format!(
                        "undeclared fields {names:?} are not permitted \
                         (DynamicFieldPolicy::Strict)"
                    )));
                }
            }
            schema::DynamicFieldPolicy::Ignore => {}
        }

        let mut error = None;
        doc.fields.retain(|name, value| {
            if error.is_some() || name == schema::RESERVED_ID_FIELD {
                return true;
            }
            let Some(option) = current.fields.get(name) else {
                // A null under Dynamic, any undeclared field under Ignore.
                if policy == schema::DynamicFieldPolicy::Ignore {
                    log::debug!(
                        target: "laurus::engine::dynamic_schema",
                        "dropping undeclared field '{name}' \
                         (DynamicFieldPolicy::Ignore)",
                    );
                }
                return false;
            };
            let raw = std::mem::replace(value, crate::data::DataValue::Null);
            match type_coercion::coerce_value(name, option, raw) {
                Ok(coerced) => {
                    *value = coerced;
                    true
                }
                Err(e) if policy == schema::DynamicFieldPolicy::Ignore => {
                    log::debug!(
                        target: "laurus::engine::dynamic_schema",
                        "dropping declared field '{name}' due to coercion \
                         failure ({e}) (DynamicFieldPolicy::Ignore)",
                    );
                    false
                }
                Err(e) => {
                    error = Some(e);
                    true
                }
            }
        });
        match error {
            Some(e) => Err(e),
            None => Ok(true),
        }
    }

    /// Delete all documents (including chunks) by external ID.
    ///
    /// Looks up all internal document IDs associated with the given external
    /// `id` via the `_id` field in the lexical index, then removes each one
    /// from both the lexical and vector stores. One WAL delete entry naming
    /// every matched document is written before mutation (Issue #1522), so
    /// the replay deletes all of them or, without the entry, none.
    ///
    /// If no documents match the given ID, the operation completes
    /// successfully without error (non-existent IDs are silently ignored).
    ///
    /// A failure at or after the WAL append, or a panic before the delete
    /// finished applying, stops writes until the index is reopened (Issues
    /// #1492, #1499). The reopen applies the delete if its record reached
    /// the WAL in full, and keeps every document otherwise. Cancelling the
    /// call does not stop writes, as for a put (Issue #1517; see
    /// [`Self::put_document`]).
    ///
    /// # Parameters
    ///
    /// - `id` - The external document identifier to delete. It must not be
    ///   empty.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] if `id` is empty (Issue
    /// #2160).
    ///
    /// Returns an error if the WAL write, lexical deletion, or vector
    /// deletion fails for any matched document, or
    /// [`LaurusError::WritesStopped`] once writes stopped.
    pub async fn delete_documents(&self, id: &str) -> Result<()> {
        Self::check_external_id(id)?;
        let seq = self.delete_internal(id).await?;
        self.make_durable(seq).await
    }

    /// Delete the documents of an id: [`Self::delete_documents`] up to its
    /// finish, with every lock released when it returns.
    ///
    /// # Returns
    ///
    /// The sequence number of the delete's WAL record, for the caller to make
    /// durable. Without a document to delete it is that of the last record
    /// appended: a delete of the same id at the same time may be why there is
    /// none, and until its record is durable, a crash brings the documents
    /// back (Issue #2062).
    async fn delete_internal(&self, id: &str) -> Result<SeqNumber> {
        // Same-id serialization as the upsert path (#1049): without it a
        // delete can interleave between a concurrent upsert's own delete and
        // its add, so the upsert's new version outlives the delete that was
        // acknowledged after it.
        let _id_guard = self.id_lock(id).lock().await;
        // See `index_internal`'s comment on `schema_change_lock` (Issue
        // #1079).
        let _schema_guard = self.schema_change_lock.read().await;
        self.write_stop.check()?;
        // A failure looking up the documents does not stop writes, since
        // nothing is durable yet.
        let doc_ids = self.lexical.find_doc_ids_by_term("_id", id)?;
        if doc_ids.is_empty() {
            return Ok(self.log.last_seq());
        }
        // Lock what the vector deletes need before the WAL append, as a
        // put locks the vector writer (Issue #1517): this is the
        // delete's last await, so from the append on it runs to its
        // finish without waiting. Soft deletion needs no lock, so it
        // does not wait for a commit either. The delete is then applied
        // only once its record is durable (see `write_delete`), which a
        // policy that defers the fsync would have to do for each delete:
        // there it takes the writer as a put does (Issue #2063).
        let mut vector = if self.log.acknowledges_before_durable() {
            self.vector.lock_writer().await?
        } else {
            self.vector.lock_writer_for_delete().await?
        };
        self.write_stop.check()?;
        self.write_delete(id, &doc_ids, &mut vector)
    }

    /// The shard serializing mutations of `id` (#1049).
    ///
    /// # Parameters
    ///
    /// - `id` - The external document identifier to map to a shard.
    ///
    /// # Returns
    ///
    /// The [`tokio::sync::Mutex`] guarding every mutation of this id.
    fn id_lock(&self, id: &str) -> &tokio::sync::Mutex<()> {
        use std::hash::{Hash, Hasher};
        let mut hasher = ahash::AHasher::default();
        id.hash(&mut hasher);
        // ID_LOCK_SHARDS is a power of two, so the mask is exact.
        &self.id_locks[hasher.finish() as usize & (ID_LOCK_SHARDS - 1)]
    }

    /// Everything of [`Self::delete_documents`] from its WAL append to its
    /// finish: append one record for every document in `doc_ids`, then
    /// delete each from both stores (Issues #1492, #1499, #1522).
    ///
    /// One record makes the delete all or nothing on the next open, as for
    /// [`Self::write_put`]: each document used to get a record of its own,
    /// so a failure appending a later one left the earlier documents
    /// deleted and the rest in place.
    ///
    /// Any failure, from the WAL append on, stops writes (Issue #1492).
    /// Synchronous, as [`Self::write_put`] is (Issue #1517).
    ///
    /// # Arguments
    ///
    /// * `id` - The documents' external id.
    /// * `doc_ids` - Their internal ids.
    /// * `vector` - What the vector store needs to delete them, locked
    ///   before the WAL append.
    ///
    /// # Returns
    ///
    /// The sequence number of the WAL record, which may not be durable yet
    /// (see [`Self::make_durable`]).
    ///
    /// # Errors
    ///
    /// Returns an error if the WAL append, or a lexical or vector deletion,
    /// fails.
    fn write_delete(
        &self,
        id: &str,
        doc_ids: &[u64],
        vector: &mut VectorWriteLock<'_>,
    ) -> Result<SeqNumber> {
        // 1. Write to log
        let seq = self
            .log
            .record_delete(doc_ids, id)
            .map_err(|e| self.write_stop.record(e))?;
        // Without the vector writer's lock (Issue #624), a commit may persist
        // the marks of the deleted vectors at any moment once they are made,
        // so the record is made durable first. Under that lock, a commit
        // flushes the WAL before it persists anything, and the caller waits
        // for the record after the lock is released (Issue #2063).
        if !vector.holds_writer() {
            self.log
                .ensure_durable(seq)
                .map_err(|e| self.write_stop.record(e))?;
        }
        // Until both stores hold the whole delete, the guard keeps commits
        // from truncating or checkpointing past its record (Issue #1499).
        let applying = self.applying(seq, None);
        let deleted = doc_ids
            .iter()
            .try_for_each(|&doc_id| self.apply_delete(doc_id, vector));
        match deleted {
            Ok(()) => {
                applying.finish();
                Ok(seq)
            }
            Err(e) => Err(applying.fail(e)),
        }
    }

    /// Delete the document `doc_id` from both stores, for a delete or a
    /// put's previous version whose WAL record is already written: 2. from
    /// the lexical store, 3. from the vector store.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - The document's internal id.
    /// * `vector` - What the vector store needs to delete it, locked
    ///   before the mutation's WAL append.
    ///
    /// # Errors
    ///
    /// Returns an error if the lexical or the vector deletion fails.
    fn apply_delete(&self, doc_id: u64, vector: &mut VectorWriteLock<'_>) -> Result<()> {
        self.lexical
            .delete_document_by_internal_id(doc_id)
            .and_then(|()| vector.delete_document_by_internal_id(doc_id))
    }

    /// Guard WAL record `seq` from its append until its mutation finished
    /// applying to both stores (Issue #1499); see [`Applying`]. `doc_id` is
    /// the doc id the record's put assigned, `None` for a delete (Issue
    /// #1798).
    fn applying(&self, seq: u64, doc_id: Option<u64>) -> Applying<'_> {
        Applying {
            log: &self.log,
            applied: &self.applied,
            write_stop: &self.write_stop,
            seq,
            doc_id,
            settled: false,
        }
    }

    /// Commit changes to both stores and truncate the WAL.
    ///
    /// Persists state in a fixed order — the **commit durability ladder** — that
    /// makes a crash at any step recoverable (Issue #821):
    ///
    /// 1. `flush_wal()` — force the WAL durable (the hard barrier). Steps 2
    ///    and 3 do so again once they hold their writer's lock, for the writes
    ///    applied since (Issue #2063).
    /// 2. `lexical.commit_through(watermark)` — materialize + fsync the
    ///    lexical store, persisting the watermark as its `last_wal_seq`
    ///    checkpoint.
    /// 3. `vector.commit_through(watermark)` — materialize + fsync the vector
    ///    store, publishing the watermark as each field's checkpoint.
    /// 4. `commit_documents()` — materialize + fsync the document store.
    /// 5. `truncate_retaining_after(watermark)` — discard everything this
    ///    commit covered; **retain** everything above the watermark, which
    ///    includes anything appended (or still being applied) concurrently
    ///    (Issues #876, #1499).
    ///
    /// The watermark is snapshotted before step 1: the highest WAL sequence
    /// number at or below which every put, add and delete has finished
    /// applying to both stores. Mutations of different ids finish in any
    /// order, so it can stay below a record that already finished above an
    /// unfinished one.
    /// This order upholds two invariants. First, `last_wal_seq` is persisted
    /// only in step 2+, always *after* the step-1 barrier, so a committed index
    /// can never reference a WAL record that is not yet durable. Second, every
    /// store is fully fsync'd (steps 2–4) before the WAL is truncated (step 5),
    /// so the WAL is discarded only once the data it described is durable. A
    /// crash between any two steps therefore leaves enough in the WAL for the
    /// idempotent replay in `Self::recover` to reconstruct a consistent state.
    ///
    /// This method itself is **not** serialized against concurrent
    /// `put`/`add`/`delete` calls. After a successful commit with no concurrent
    /// mutation, the WAL is empty and all data is durable, exactly as before
    /// Issue #876. Under a mutation that raced this commit, the WAL is **not**
    /// necessarily empty afterward: it retains that mutation's record, and no
    /// checkpoint covers it, so the next crash can still recover it.
    /// `CommitPolicy::Interval`'s background timer runs this same ladder, so
    /// the same caveat applies to auto-commits.
    ///
    /// The automatic segment merge each store runs after its own commit in
    /// steps 2 and 3 does not fail the commit (Issue #1500): the store's
    /// changes and checkpoint are durable by then, so a failed merge is
    /// logged as a warning and the next commit with something to commit
    /// retries it.
    ///
    /// A commit with nothing to commit returns at once and does no I/O
    /// (Issue #1509): when no put, add or delete finished applying since the
    /// last successful commit and the watermark has not moved, the steps
    /// above would only rewrite what is already durable, so none runs, and
    /// the stores keep their cached searchers. As in Lucene, whose
    /// `IndexWriter.commit` skips a commit with no change since the last
    /// one, such a commit neither continues an automatic merge nor retries
    /// one that failed. `CommitPolicy::Interval`'s ticks while ingestion is
    /// idle are such commits.
    ///
    /// After the commit, a field in [`Schema::pending_reindex`] whose
    /// documents that may have lost its data are all deleted or put again
    /// leaves it, and the schema is saved (Issue #1890); a failed save is
    /// logged and fails no commit. This runs for each commit called here,
    /// `CommitPolicy::EveryDocs`'s among them. `CommitPolicy::Interval`'s
    /// background ticks do not check, so such a field leaves at the next
    /// commit called here, the next [`Self::update_field`] that rebuilds a
    /// field, or the next time the engine is built.
    ///
    /// # Errors
    ///
    /// Returns an error if flushing the WAL, committing the lexical store,
    /// vector store, document store, truncating the WAL, or saving
    /// `commit_generation.json` fails (see
    /// [`EngineStats::commit_generation`] for what a failed save leaves), or
    /// [`LaurusError::WritesStopped`], committing nothing, once writes
    /// stopped (Issue #1492): the commit would persist in-memory state that
    /// may disagree with the WAL, and truncate the record the replay needs.
    /// Commits nothing either, and returns the error of the hook, while a
    /// changed schema cannot be saved (Issue #2070; see
    /// [`EngineBuilder::persist_schema_with`]).
    pub async fn commit(&self) -> Result<()> {
        self.write_stop.check()?;
        self.save_unsaved_schema()?;
        self.commit_accepted().await
    }

    /// [`Self::commit`] without saving a schema that could not be saved
    /// before (Issue #2070), for the commits that the engine makes itself:
    /// [`CommitPolicy::EveryDocs`]'s, after a document that was applied and
    /// whose call must not fail for a schema change made since, those of the
    /// schema changes, which save the schema afterwards, and that of the
    /// recovery, before which there is no schema change. As the
    /// background commits of [`CommitPolicy::Interval`], they only write
    /// deletes and puts that were accepted under a saved schema.
    async fn commit_accepted(&self) -> Result<()> {
        run_commit_ladder(
            &self.lexical,
            &self.vector,
            &self.log,
            &self.docs_since_commit,
            &self.applied,
            &self.commit_generation,
            &self.write_stop,
        )
        .await?;
        // Issue #1890: the commit may have deleted the last document that
        // keeps a field in `pending_reindex`. Without the schema lock, which
        // a put holds and a schema change committing through here holds
        // too; the save lock orders the saves.
        let pending = !self.schema.read().pending_reindex.is_empty();
        if pending {
            self.release_and_persist_pending_reindex("a commit");
        }
        Ok(())
    }

    /// Why the engine stopped accepting writes, or `None` while it accepts
    /// them (Issue #1492).
    ///
    /// Writes stop when a put, add or delete fails at or after its
    /// write-ahead-log append, or panics before the write finished applying
    /// (a cancelled call does not stop them): from then on every write,
    /// commit and schema change returns [`LaurusError::WritesStopped`] until
    /// the index is reopened, and reopening replays the WAL, which applies
    /// that write whole if its record reached the WAL in full, and
    /// otherwise not at all (Issue #1522). A failing call itself returned
    /// its original error.
    pub fn write_stop_reason(&self) -> Option<&str> {
        self.write_stop.reason()
    }

    /// Force every appended-but-unsynced WAL record durable, without a full
    /// [`commit`](Self::commit) (Issue #542).
    ///
    /// Under the default [`WalSyncPolicy::PerRecord`] this is a near-no-op: each
    /// `add`/`delete` that returned is durable already, so that only those
    /// still running, such as a batch, have anything pending. Under
    /// [`WalSyncPolicy::Group`] appends defer their fsync, so this is the way to
    /// bound the crash-loss window at an application-chosen point — analogous to
    /// SQLite's manual WAL checkpoint — without paying the cost of materializing
    /// the lexical/vector indexes that [`commit`](Self::commit) entails.
    ///
    /// # Errors
    ///
    /// Returns an error if flushing or fsyncing the open WAL writer fails, or
    /// if an fsync failed before (Issue #2062).
    pub fn flush_wal(&self) -> Result<()> {
        self.log
            .flush_wal()
            .map_err(|e| self.write_stop.record_if_closed(&self.log, e))
    }

    /// Get combined index statistics from both the lexical and vector stores.
    ///
    /// Returns an [`EngineStats`] containing:
    /// - `document_count` from the lexical index (authoritative source).
    /// - Per-field vector statistics from the vector store (empty when no
    ///   vector fields are defined in the schema).
    ///
    /// # Errors
    ///
    /// Returns an error if the lexical index statistics cannot be retrieved.
    pub fn stats(&self) -> Result<EngineStats> {
        // The counts alone: the lexical stats' segment count and size list
        // the storage, which nothing here reads (Issue #1824).
        let (doc_count, deleted_count) = self.lexical.document_counts()?;

        let vector_fields = match self.vector.stats() {
            Ok(vs) => vs.fields,
            Err(_) => std::collections::HashMap::new(),
        };

        // doc_count includes deleted documents (soft-deleted, pending merge).
        // Subtract deleted_count for the live document count.
        let live_count = doc_count.saturating_sub(deleted_count);

        Ok(EngineStats {
            document_count: live_count,
            vector_fields,
            commit_generation: self.commit_generation.current(),
        })
    }

    /// Return a clone of the current schema.
    ///
    /// This can be used to inspect the schema after dynamic field additions
    /// or to persist it to storage (e.g., `schema.toml`).
    pub fn schema(&self) -> Schema {
        self.schema.read().clone()
    }

    /// Return the current commit generation (Issue #1088) in O(1).
    ///
    /// Unlike reading `commit_generation` through [`Engine::stats`], this
    /// does not touch the lexical/vector stores at all -- it is a single
    /// atomic load, safe to call as often as needed (e.g. to cheaply decide
    /// whether a reload is worth doing).
    ///
    /// It never runs ahead of `commit_generation.json`: a commit whose save
    /// of the generation published nothing leaves it unchanged (Issue
    /// #1963). See [`EngineStats::commit_generation`].
    pub fn commit_generation(&self) -> u64 {
        self.commit_generation.current()
    }

    /// Return the budgets of the query caches, as set with
    /// [`EngineBuilder::query_cache_limits`] or by default (Issue #2105).
    pub fn query_cache_limits(&self) -> self::cache_limits::QueryCacheLimits {
        self.query_cache_limits
    }

    /// Returns the embedder used by the vector store.
    ///
    /// This is useful for constructing a
    /// [`VectorQueryParser`](crate::vector::VectorQueryParser) or
    /// [`UnifiedQueryParser`](crate::engine::query::UnifiedQueryParser) that
    /// shares the same embedder configuration as the engine.
    pub fn embedder(&self) -> Arc<dyn Embedder> {
        self.vector.embedder()
    }

    /// Create a [`UnifiedQueryParser`](crate::engine::query::UnifiedQueryParser)
    /// configured for this engine.
    ///
    /// The returned parser uses the engine's analyzer for lexical queries
    /// and the engine's embedder for vector queries. Default fields are
    /// derived from the schema: `default_fields` for lexical queries, and
    /// all vector fields for vector queries. It checks each query string
    /// against the engine's limits on one request (Issue #1965; see
    /// [`EngineBuilder::query_limits`]).
    ///
    /// The patterns that find the clauses on the vector fields are compiled
    /// once for the schema's vector fields and shared by the parsers this
    /// returns, until those fields change (Issue #1823).
    ///
    /// # Errors
    ///
    /// Returns an error if the lexical query parser cannot be constructed
    /// (e.g. the analyzer is misconfigured).
    pub fn unified_query_parser(&self) -> Result<self::query::UnifiedQueryParser> {
        // The schema's default fields, not the ones the lexical index was
        // opened with (Issue #1635).
        let lexical_parser = self.lexical_query_parser()?;
        let embedder = self.embedder();

        let (vector_fields, multi_vector_fields, known_fields) = {
            let schema = self.schema.read();
            // Multi-vector fields are not vector-search targets (Issue #1177):
            // they are kept out of the default vector fields and the DSL's
            // vector-clause routing, and the parser rejects a clause naming
            // one. `schema.fields` lists the names in order, as the key of
            // the DSL's vector patterns takes them.
            let vector_fields: Vec<String> = schema
                .fields
                .iter()
                .filter(|(_, opt)| opt.is_vector() && !opt.is_multi_vector())
                .map(|(name, _)| name.clone())
                .collect();
            let multi_vector_fields: std::collections::HashSet<String> = schema
                .fields
                .iter()
                .filter(|(_, opt)| opt.is_multi_vector())
                .map(|(name, _)| name.clone())
                .collect();

            // All declared field names (lexical + vector), used by the parser
            // to reject typo'd field references at parse time.
            //
            // `_id` is injected by the engine at ingest and indexed with a
            // `KeywordAnalyzer` (see `split_schema`), but it is never present
            // in `schema.fields` — users cannot declare it. Add it explicitly
            // so that `_id:doc-001` keeps working instead of being rejected
            // as an unknown field.
            let mut known_fields: std::collections::HashSet<String> =
                schema.fields.keys().cloned().collect();
            known_fields.insert(schema::RESERVED_ID_FIELD.to_string());
            (vector_fields, multi_vector_fields, known_fields)
        };

        // After the schema's lock is released: a change of the vector fields
        // compiles the patterns here, which a schema write need not wait for.
        let vector_patterns = self.dsl_vector_patterns_for(&vector_fields);

        let mut vector_parser = crate::vector::query::parser::VectorQueryParser::new(embedder);
        if !vector_fields.is_empty() {
            vector_parser = vector_parser.with_default_fields(vector_fields);
        }
        if let Some(cache) = &self.embedding_cache {
            // Share the engine's cache so DSL queries hit the same entries
            // as the direct Payloads path (Issue #678).
            vector_parser = vector_parser.with_embedding_cache(cache.clone());
        }

        Ok(self::query::UnifiedQueryParser::with_vector_patterns(
            lexical_parser,
            vector_parser,
            vector_patterns,
        )
        .with_known_fields(known_fields)
        .with_multi_vector_fields(multi_vector_fields)
        .with_query_limits(self.query_limits))
    }

    /// The DSL's patterns for the vector fields named `fields`, in name
    /// order, or `None` with no vector field (Issue #1823).
    ///
    /// They are the ones the engine holds when those are for `fields`.
    /// Otherwise they are compiled now and held instead, so a change of the
    /// vector fields, however the schema changed, rebuilds them at the next
    /// DSL search, and only then.
    ///
    /// # Arguments
    ///
    /// * `fields` - The schema's vector field names, in name order.
    fn dsl_vector_patterns_for(
        &self,
        fields: &[String],
    ) -> Option<Arc<self::query::VectorClausePatterns>> {
        if fields.is_empty() {
            return None;
        }
        let mut held = self.dsl_vector_patterns.lock();
        if let Some(patterns) = held.as_ref()
            && patterns.are_for(fields)
        {
            return Some(Arc::clone(patterns));
        }
        let patterns = Arc::new(self::query::VectorClausePatterns::new(fields.to_vec()));
        *held = Some(Arc::clone(&patterns));
        Some(patterns)
    }

    /// Persist the current schema via the configured hook, if any (Issue
    /// #1078), and return the copy it saved.
    ///
    /// The hook is not called when [`EngineBuilder::persist_schema_with`]
    /// was not called (the caller remains responsible for persisting the
    /// schema itself, as before). Called when fields enter or leave
    /// [`Schema::pending_reindex`]: the schema saved before still fits the
    /// index when that fails. A changed field is saved with
    /// [`Self::save_changed_schema`].
    ///
    /// The copy is taken and saved under [`Self::schema_save_lock`] (Issue
    /// #1890): a commit saves the schema alongside a schema change, and a
    /// copy taken before the other's change but saved after it would undo
    /// that change on disk.
    fn persist_current_schema(&self) -> Result<Schema> {
        self.persist_schema_under(&self.schema_save_lock.lock())
    }

    /// [`Self::persist_current_schema`] for a caller that holds
    /// [`Self::schema_save_lock`]. A save that succeeds has every change made
    /// so far, also one that could not be saved before (Issue #2070).
    fn persist_schema_under(&self, _save: &parking_lot::MutexGuard<'_, ()>) -> Result<Schema> {
        let current = self.schema.read().clone();
        if let Some(hook) = &self.schema_persist_hook {
            hook(&current)?;
        }
        self.schema_unsaved.store(false, Ordering::Release);
        Ok(current)
    }

    /// [`Self::persist_current_schema`] after a schema change updated the
    /// in-memory schema. The stores have changed too by then, so a failure
    /// undoes nothing: puts, [`Self::add_field`] and [`Self::commit`] save
    /// the schema first from then on (Issue #2070; see
    /// [`Self::save_unsaved_schema`]).
    ///
    /// The caller holds the schema-change lock for writing, so no put gets
    /// between the change and the failure.
    fn save_changed_schema(&self) -> Result<Schema> {
        /// Marks the schema as unsaved when dropped, also by a hook that
        /// panics. Not before the hook runs: a commit on another thread
        /// would wait for it.
        struct Unsaved<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for Unsaved<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let save = self.schema_save_lock.lock();
        let unsaved = Unsaved(&self.schema_unsaved);
        let saved = self.persist_schema_under(&save)?;
        std::mem::forget(unsaved);
        Ok(saved)
    }

    /// Save the schema if a schema change could not be saved and no save
    /// succeeded since (Issue #2070).
    ///
    /// Called before a write is accepted, so that the schema it is written
    /// under is saved once it is acknowledged. A put holds the schema-change
    /// lock for reading by then, and until it is written, so that no schema
    /// change comes in between. After a crash the replay of the WAL gives the
    /// index only the fields that the saved schema has, so it is not enough
    /// that a commit does this. [`Self::commit`] does it too, so that `Ok`
    /// means that the index opens again as it is. Deletes need no field, and
    /// the engine's own commits only write what was accepted (see
    /// [`Self::commit_accepted`]).
    ///
    /// [`Self::delete_field`] and [`Self::update_field`] do not call it
    /// first. They save the schema themselves once they changed it, and
    /// `delete_field` can remove what the hook refuses to save.
    ///
    /// # Errors
    ///
    /// Returns the hook's error if saving fails again.
    fn save_unsaved_schema(&self) -> Result<()> {
        if !self.schema_unsaved.load(Ordering::Acquire) {
            return Ok(());
        }
        let save = self.schema_save_lock.lock();
        // Another call may have saved it while this one waited.
        if self.schema_unsaved.load(Ordering::Acquire) {
            self.persist_schema_under(&save)?;
        }
        Ok(())
    }

    /// Remove from [`Schema::pending_reindex`] each field that no live
    /// document below its [`Schema::pending_reindex_below`] keeps there
    /// (Issue #1890), and return the names removed.
    ///
    /// Every document that lost a field's data has an id below the field's,
    /// and the lexical index holds every document. Its liveness bound
    /// counts no fewer live documents than there are, so a field leaves no
    /// earlier than the last such document. A field without an id stays. A
    /// failure to read the liveness leaves every field, with a warning.
    ///
    /// Saves nothing: the caller saves the schema.
    fn release_pending_reindex(&self) -> Vec<String> {
        let pending: Vec<(String, u64)> = {
            let schema = self.schema.read();
            schema
                .pending_reindex
                .iter()
                .filter_map(|name| {
                    let below = schema.pending_reindex_below.get(name)?;
                    Some((name.clone(), *below))
                })
                .collect()
        };
        if pending.is_empty() {
            return Vec::new();
        }
        let liveness = match self.lexical.liveness() {
            Ok(Some(liveness)) => liveness,
            Ok(None) => return Vec::new(),
            Err(e) => {
                log::warn!("pending_reindex: cannot read which documents are live: {e}");
                return Vec::new();
            }
        };
        let mut schema = self.schema.write();
        let mut released = Vec::new();
        for (name, below) in pending {
            // A change that recorded the field again since the read gave it
            // a larger id, which this check did not look at.
            if liveness.may_hold_live_below(below)
                || schema.pending_reindex_below.get(&name) != Some(&below)
            {
                continue;
            }
            schema.pending_reindex.remove(&name);
            schema.pending_reindex_below.remove(&name);
            released.push(name);
        }
        released
    }

    /// Check [`Schema::pending_reindex`] when the engine is built, after
    /// recovery (Issue #1890), and save the schema if that changed it.
    ///
    /// A field there without an id in [`Schema::pending_reindex_below`], as
    /// one written before #1890, gets the next internal id, above every
    /// document there is: the documents that lost its data are among them.
    /// Then each field whose documents are gone leaves. A failed save is
    /// logged: the saved schema is checked again at the next open.
    fn settle_pending_reindex_on_open(&self) {
        let filled = {
            let mut schema = self.schema.write();
            let next = self.log.next_doc_id();
            let missing: Vec<String> = schema
                .pending_reindex
                .iter()
                .filter(|name| !schema.pending_reindex_below.contains_key(*name))
                .cloned()
                .collect();
            for name in &missing {
                schema.pending_reindex_below.insert(name.clone(), next);
            }
            !missing.is_empty()
        };
        let released = self.release_pending_reindex();
        if !filled && released.is_empty() {
            return;
        }
        if let Err(e) = self.persist_current_schema() {
            log::warn!("pending_reindex: saving the schema after opening failed: {e}");
        }
    }

    /// [`Self::release_pending_reindex`], then save the schema if it
    /// removed a field (Issue #1890).
    ///
    /// A failed save is logged and nothing else: the saved schema keeps the
    /// fields, so after a reopen they are checked again and leave then.
    fn release_and_persist_pending_reindex(&self, after: &str) {
        let released = self.release_pending_reindex();
        if released.is_empty() {
            return;
        }
        if let Err(e) = self.persist_current_schema() {
            log::warn!(
                "pending_reindex: {released:?} left it after {after}, but saving the schema \
                 failed: {e}"
            );
        }
    }

    /// Record the field `name` in [`Schema::pending_reindex`], below the
    /// next internal id, and save the schema, before a step of a schema
    /// change that may discard the field's data (Issue #1875). Returns the
    /// field's entry from before, for [`Self::restore_pending_entry`].
    ///
    /// The schema is saved before the data goes, so a crash, or a failed
    /// save of the changed schema, cannot leave the data discarded and the
    /// saved schema without the field. The saved schema still has the
    /// field's old option. The caller holds the schema-change lock, so no
    /// document is put or deleted meanwhile.
    ///
    /// It commits first, so every document below the id is committed: the
    /// check that releases a field ([`Self::release_pending_reindex`]) reads
    /// the committed documents only, and a commit running meanwhile would
    /// otherwise count a document still in a writer as gone, and release
    /// the field before the change discards that document's data. Where
    /// the caller has just committed, the commit does nothing.
    ///
    /// # Errors
    ///
    /// Returns an error if the commit fails, as in [`Self::commit`], or if
    /// saving the schema fails, as in [`Self::persist_current_schema`]. The
    /// field's entry is then as it was, and nothing has been discarded.
    async fn record_loss_ahead(&self, name: &str) -> Result<Option<u64>> {
        self.commit_accepted().await?;
        let previous = {
            let mut schema = self.schema.write();
            let previous = schema
                .pending_reindex
                .contains(name)
                .then(|| schema.pending_reindex_below.get(name).copied())
                .flatten();
            schema.record_pending_reindex(name, self.log.next_doc_id());
            previous
        };
        if let Err(e) = self.persist_current_schema() {
            Self::restore_pending_entry(&mut self.schema.write(), name, previous);
            return Err(e);
        }
        Ok(previous)
    }

    /// Put back in `schema` the entry of the field `name` in
    /// [`Schema::pending_reindex`] that [`Self::record_loss_ahead`]
    /// returned: the field below `previous` when it was recorded, and out of
    /// `pending_reindex` otherwise (Issue #1875).
    ///
    /// The id is set as it was, not through
    /// [`Schema::record_pending_reindex`], which keeps the larger one: the
    /// documents between the two lost nothing. Saves nothing.
    fn restore_pending_entry(schema: &mut Schema, name: &str, previous: Option<u64>) {
        match previous {
            Some(below) => {
                schema.pending_reindex.insert(name.to_string());
                schema.pending_reindex_below.insert(name.to_string(), below);
            }
            None => {
                schema.pending_reindex.remove(name);
                schema.pending_reindex_below.remove(name);
            }
        }
    }

    /// [`Self::restore_pending_entry`] after a step of a schema change
    /// failed with the field's data as it was, then save the schema, so the
    /// saved one no longer records a loss that did not happen (Issue
    /// #1875). A failed save is logged: the field then stays recorded on
    /// disk, as one that may have lost its data.
    fn restore_pending_entry_after_failure(&self, name: &str, previous: Option<u64>) {
        Self::restore_pending_entry(&mut self.schema.write(), name, previous);
        if let Err(e) = self.persist_current_schema() {
            log::warn!(
                "pending_reindex: changing field '{name}' failed with its data as it was, but \
                 saving the schema without the field recorded failed: {e}"
            );
        }
    }

    /// Drop every cached query embedding.
    ///
    /// Called after a vector field is added, deleted or rebuilt: the
    /// embedder behind a field name may have changed, and the cache keys
    /// entries by field name.
    fn clear_embedding_cache(&self) {
        if let Some(cache) = &self.embedding_cache {
            cache.clear();
        }
    }

    /// Build the embedder that a vector field option names, if any.
    ///
    /// # Errors
    ///
    /// Returns an error if the schema does not declare the named embedder,
    /// if it does not fit the field (see [`field_embedder_definition`] and
    /// [`check_field_embedder`]), or if constructing it fails.
    async fn field_embedder(
        &self,
        field: &str,
        option: &schema::FieldOption,
    ) -> Result<Option<Arc<dyn Embedder>>> {
        // Clone the definition out of the `parking_lot` guard, which is not
        // `Send`, before the `await`.
        let def = {
            let schema = self.schema.read();
            field_embedder_definition(&schema, field, option)?.cloned()
        };
        let (Some(def), Some(embedder_name)) = (def, option.embedder_name()) else {
            return Ok(None);
        };
        let embedder =
            crate::embedding::registry::create_embedder_from_definition(embedder_name, &def)
                .await?;
        check_field_embedder(field, option, embedder.as_ref())?;
        Ok(Some(embedder))
    }

    /// Build the per-field analyzer that a lexical field option names, if
    /// any: a Text field's `analyzer`. `None` means the lexical index's
    /// default analyzer, which [`LexicalStore::add_field`] uses when given
    /// no analyzer.
    ///
    /// # Errors
    ///
    /// Returns an error if the analyzer cannot be resolved from the schema's
    /// and the engine's analyzers.
    fn field_analyzer(
        &self,
        field: &str,
        option: &schema::FieldOption,
    ) -> Result<Option<Arc<dyn Analyzer>>> {
        let schema::FieldOption::Text(text_opt) = option else {
            return Ok(None);
        };
        let Some(analyzer_spec) = &text_opt.analyzer else {
            return Ok(None);
        };
        let schema = self.schema.read();
        crate::analysis::analyzer::registry::create_analyzer_from_spec(
            analyzer_spec,
            &schema.analyzers,
            &self.runtime_analyzers,
        )
        .map(Some)
        .map_err(|e| analyzer_resolution_error(field, e))
    }

    /// Dynamically add a new field to the engine at runtime.
    ///
    /// This method registers the field in both the engine schema and the
    /// appropriate underlying store (lexical or vector). Only field addition
    /// is supported; removal or type changes are not allowed.
    ///
    /// After adding a field, new documents can include values for this field
    /// and searches can target it. Existing documents are unaffected (they
    /// simply do not have a value for the new field).
    ///
    /// A vector field starts empty, also under the name of a field that
    /// [`Self::delete_field`] removed: the files that field left are
    /// discarded (Issue #1535). The stored documents keep the values they
    /// were put with, so a document put before the removal returns its old
    /// value for the field again, although no vector search finds it by that
    /// value; put the document again to index it. Adding a vector field first
    /// commits, as [`Self::commit`] does, so recovery never replays a record
    /// written before the field was added into it.
    ///
    /// A lexical field starts empty too: [`Self::delete_field`] discards a
    /// lexical field's data when it removes the field, also for a field from
    /// the schema the engine was opened with, which can be added again in
    /// the same process (Issue #1546). Its stored values come back as a
    /// vector field's do.
    ///
    /// Registering a field commits the stores' cached writers, so this first
    /// makes the WAL durable, as [`Self::commit`] does (Issue #1537). A
    /// [`DynamicFieldPolicy::Dynamic`](schema::DynamicFieldPolicy::Dynamic)
    /// put that adds a field does the same, also inside a batch put.
    ///
    /// Like [`Self::update_field`], this waits for in-flight ingestion and
    /// blocks new ingestion until it returns (Issue #1492; see [`Engine`]'s
    /// `schema_change_lock`), so a document is never written against fields
    /// that changed after it was embedded and analyzed. A
    /// [`DynamicFieldPolicy::Dynamic`](schema::DynamicFieldPolicy::Dynamic)
    /// put calls this for its undeclared fields before it takes that lock,
    /// and coerces their values once it holds the lock, to the options the
    /// fields have then (Issue #1498): when another call added a field
    /// first with another type, the value is coerced to that type, or the
    /// put fails.
    ///
    /// Everything this waits for, the commit before a vector field is added
    /// and the vector writer among them, comes before either store changes,
    /// so a call whose future is dropped, as when a laurus-server client
    /// disconnects, has added nothing (Issue #1530).
    ///
    /// # Arguments
    ///
    /// * `name` - The field name. Must not collide with an existing field.
    /// * `option` - The field configuration (e.g., `FieldOption::Text`,
    ///   `FieldOption::Hnsw`, etc.).
    ///
    /// # Returns
    ///
    /// Returns the updated [`Schema`] on success. If
    /// [`EngineBuilder::persist_schema_with`] was configured, the returned
    /// schema has already been persisted via that hook; otherwise the
    /// caller remains responsible for persisting it (e.g., writing
    /// `schema.toml`).
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The name is reserved or holds `:`, as
    ///   [`validate_field_name`](schema::validate_field_name) checks.
    /// - A field with the same name already exists.
    /// - Making the WAL durable fails, as in [`Self::flush_wal`].
    /// - The field references an unknown analyzer or embedder.
    /// - The commit before a vector field is added fails.
    /// - The underlying store rejects the field.
    /// - A configured schema-persist hook fails. The in-memory schema has
    ///   already been updated at that point, and this is not rolled back: the
    ///   next put or commit saves it first, and fails while that fails
    ///   (Issue #2070; see [`EngineBuilder::persist_schema_with`]).
    /// - Writes stopped ([`LaurusError::WritesStopped`], Issue #1492).
    pub async fn add_field(&self, name: &str, option: schema::FieldOption) -> Result<Schema> {
        let added = self.add_field_unless_declared(name, option).await?;
        added.ok_or_else(|| {
            crate::error::LaurusError::invalid_argument(format!(
                "Field '{name}' already exists in the schema"
            ))
        })
    }

    /// Add a field as [`Self::add_field`] does, unless the schema declares
    /// one of that name.
    ///
    /// Which of the two it is, is decided under `schema_change_lock` and
    /// returned. A caller that looks at the schema after a failed
    /// `add_field` cannot tell: a `delete_field` may have removed the field
    /// in between, and a field whose schema could not be saved is there too
    /// (Issue #2065).
    ///
    /// # Arguments
    ///
    /// * `name` - The field name.
    /// * `option` - The field configuration.
    ///
    /// # Returns
    ///
    /// The updated [`Schema`], or `None` when the field was declared
    /// already, with whatever option, and nothing changed.
    ///
    /// # Errors
    ///
    /// Returns an error as [`Self::add_field`] does, but for a field that
    /// the schema declares.
    async fn add_field_unless_declared(
        &self,
        name: &str,
        option: schema::FieldOption,
    ) -> Result<Option<Schema>> {
        // 1a. Reject reserved field names (e.g. `_`-prefixed except `_id`)
        // and options the field's index would reject.
        schema::validate_field_name(name)?;
        schema::validate_field_option(name, &option)?;

        // Wait for in-flight ingestion and block new ingestion while the
        // field is registered (Issue #1492), as `update_field` does: a put
        // holds the read lock from its embedding and analysis to its
        // writes, and registering the field drops the cached writers it
        // prepared against. Taken before the duplicate check, so two
        // `DynamicFieldPolicy::Dynamic` puts adding the same field cannot
        // both pass it.
        let mut schema_guard = self.schema_change_lock.write().await;
        *schema_guard += 1;
        // Registering a field commits the stores' cached writers.
        self.write_stop.check()?;
        self.save_unsaved_schema()?;

        // 1. Check for duplicates.
        if self.schema.read().fields.contains_key(name) {
            return Ok(None);
        }

        // The stores commit their cached writers below, outside the commit
        // ladder. As the ladder does first, make every WAL record that state
        // covers durable (Issue #1537). A batch put defers the fsync across
        // documents and releases the schema lock between them, and a
        // `DynamicFieldPolicy::Dynamic` put adds its fields from inside such
        // a batch, so records can be unsynced here under any sync policy.
        self.log.flush_wal()?;

        // 2. Register in the appropriate store.
        if option.is_lexical() {
            let field_analyzer = self.field_analyzer(name, &option)?;

            let lexical_opt = option
                .to_lexical()
                .expect("is_lexical() was true but to_lexical() returned None");
            // The store commits its cached writer here; nothing is in flight
            // under the schema write lock, so it may persist the watermark
            // as its checkpoint (Issue #1499).
            self.lexical.set_pending_wal_seq(self.applied.watermark())?;
            self.lexical.add_field(name, lexical_opt, field_analyzer)?;
        }

        if option.is_vector() {
            let field_embedder = self.field_embedder(name, &option).await?;

            // The field starts empty, also under the name of a deleted field
            // (Issue #1535), so it starts after a commit. Until the next
            // commit its checkpoint is 0, and recovery would replay into it
            // every record the WAL still holds, a put into the deleted field
            // among them; under another dimension that replay fails, and the
            // index no longer opens. Puts and deletes wait on the schema
            // lock, so the commit leaves the WAL empty.
            self.commit_accepted().await?;

            let vector_opt = option
                .to_vector()
                .expect("is_vector() was true but to_vector() returned None");
            self.vector
                .add_field(name, &vector_opt, field_embedder)
                .await?;
            self.clear_embedding_cache();
        }

        // 3. Update the schema.
        {
            let mut schema = self.schema.write();
            schema.fields.insert(name.to_string(), option);
        }

        self.save_changed_schema().map(Some)
    }

    /// Dynamically remove a field from the engine schema at runtime.
    ///
    /// This removes the field definition from the schema so that it is no longer
    /// available for indexing or searching.
    ///
    /// A lexical field's data is discarded: the [`LexicalStore`] commits its
    /// cached writer, then rewrites every segment without the field's
    /// postings, points, norms, doc values and stored values, and removes
    /// the field, also one from the schema the engine was opened with (Issue
    /// #1546). Like a lexical `Reindex`, this takes time in proportion to
    /// the index, and puts wait for it. Its per-field analyzer is
    /// unregistered. A field deleted by an earlier version keeps its data in
    /// the segments.
    ///
    /// A vector field's files stay until a field with the same name is added
    /// again: [`Self::add_field`] discards them and starts the field empty
    /// (Issue #1535). Deletes stop reaching the field when it is removed, so
    /// its data would bring deleted documents back. Its per-field embedder is
    /// unregistered and the writer and searcher caches are invalidated.
    ///
    /// The document store keeps the values documents were put with, so a
    /// field added again under the same name returns them, though no search
    /// finds a document by them.
    ///
    /// If the deleted field appears in [`Schema::default_fields`], it is removed
    /// from that list as well. It is also removed from
    /// [`Schema::pending_reindex`], so the schema no longer reports it as
    /// having lost its data (Issue #1548).
    ///
    /// Like [`Self::update_field`], this waits for in-flight ingestion and
    /// blocks new ingestion until it returns (Issue #1492; see [`Engine`]'s
    /// `schema_change_lock`). A put between its embedding and its vector
    /// write used to find the field gone and fail after its WAL append. A
    /// put that waits for this call and has a value for the field handles
    /// it as its schema's
    /// [`DynamicFieldPolicy`](schema::DynamicFieldPolicy) says for an
    /// undeclared field, as a put after the call would (Issue #1498):
    /// `Strict` fails, `Dynamic` adds the field again, and `Ignore` drops
    /// the value.
    ///
    /// Everything this waits for, the vector writer among them, comes before
    /// either store changes, so a call whose future is dropped, as when a
    /// laurus-server client disconnects, has removed nothing (Issue #1530).
    ///
    /// Removing a field commits the stores' cached writers, so this first
    /// makes the WAL durable, as [`Self::commit`] does (Issue #1537).
    ///
    /// # Arguments
    ///
    /// * `name` - The name of the field to delete
    ///
    /// # Returns
    ///
    /// The updated [`Schema`] after the field has been removed. If
    /// [`EngineBuilder::persist_schema_with`] was configured, it has
    /// already been persisted via that hook; otherwise the caller remains
    /// responsible for persisting it.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - No field with the given name exists in the schema.
    /// - Making the WAL durable fails, as in [`Self::flush_wal`].
    /// - The underlying store rejects the deletion.
    /// - A configured schema-persist hook fails. The in-memory schema has
    ///   already been updated at that point, and this is not rolled back: the
    ///   next put or commit saves it first, and fails while that fails
    ///   (Issue #2070; see [`EngineBuilder::persist_schema_with`]).
    /// - Writes stopped ([`LaurusError::WritesStopped`], Issue #1492).
    pub async fn delete_field(&self, name: &str) -> Result<Schema> {
        // Wait for in-flight ingestion and block new ingestion while the
        // field is removed (Issue #1492), as `update_field` does: a put
        // between its embedding and its vector write used to find the field
        // unregistered, and failed after its WAL append.
        let mut schema_guard = self.schema_change_lock.write().await;
        *schema_guard += 1;
        // Removing a field commits the stores' cached writers.
        self.write_stop.check()?;

        // 1. Check that the field exists.
        let option = self.schema.read().fields.get(name).cloned();
        let Some(option) = option else {
            // An earlier call may have removed it without saving the schema
            // (Issue #2070).
            self.save_unsaved_schema()?;
            return Err(crate::error::LaurusError::invalid_argument(format!(
                "Field '{name}' does not exist in the schema"
            )));
        };

        // The stores commit their cached writers below, outside the commit
        // ladder, so make the WAL durable first, as `add_field` does (Issue
        // #1537).
        self.log.flush_wal()?;

        // 2. Remove from the appropriate store.
        if option.is_lexical() {
            // The store commits its cached writer here; nothing is in flight
            // under the schema write lock, so it may persist the watermark
            // as its checkpoint (Issue #1499).
            self.lexical.set_pending_wal_seq(self.applied.watermark())?;
            self.lexical.delete_field(name)?;
        }

        if option.is_vector() {
            self.vector.delete_field(name).await?;
            self.clear_embedding_cache();
        }

        // 3. Update the schema.
        {
            let mut schema = self.schema.write();
            schema.fields.remove(name);
            schema.default_fields.retain(|f| f != name);
            // Otherwise the schema keeps reporting the deleted field as
            // having lost its data (Issue #1548).
            schema.pending_reindex.remove(name);
            schema.pending_reindex_below.remove(name);
        }

        let updated = self.save_changed_schema()?;
        Ok(updated)
    }

    /// Dynamically change an existing field's type or options at runtime
    /// (Issue #1077/#1079/#1080/#1081).
    ///
    /// Unlike [`Self::add_field`]/[`Self::delete_field`], a field option
    /// change may or may not require existing on-disk data to be rebuilt.
    /// [`schema::classify_change`] decides which, from the two options, and
    /// a lexical `Reindex` can turn out `Destructive` from the data (see
    /// below):
    ///
    /// - [`FieldChangeKind::MetadataOnly`](schema::FieldChangeKind::MetadataOnly):
    ///   applied to the open index at once, with no reopen and no existing
    ///   data touched (Issue #1494). A vector field's `default_ef_search`,
    ///   `n_probe` and `base_weight` take effect from the next search; a
    ///   lexical field's `stored`, `indexed`, `doc_values` and
    ///   `term_vectors` from the next document written, after the lexical
    ///   store commits the documents it buffered under the old option.
    ///   `indexed` is not metadata only on an Integer, Float, DateTime or
    ///   Geo field (Issue #1868): see `Reindex`.
    /// - [`FieldChangeKind::Reindex`](schema::FieldChangeKind::Reindex):
    ///   rebuilt in place from the field's existing on-disk data, or, for a
    ///   change that empties a field no live document holds data of,
    ///   recreated empty as a `Destructive` change is (Issue #1902; see
    ///   below). For a
    ///   **vector** field (e.g. HNSW `m`/`ef_construction`, any index
    ///   kind's `quantizer`/`rerank_storage`, IVF `n_clusters`, or the index
    ///   kind among HNSW, Flat and IVF, Issue #1579) this reads
    ///   only the field's own segments, no document-store read. For a
    ///   **lexical** field (e.g. a text field's `analyzer`,
    ///   `indexed: false -> true`, `indexed: true -> false` on an Integer,
    ///   Float, DateTime or Geo field, a change between two lexical types,
    ///   or `multi_valued: true -> false`) every segment is rebuilt,
    ///   re-deriving this field from its stored value while every other
    ///   field is carried over unchanged — see
    ///   `crate::lexical::index::inverted::InvertedIndex::rebuild_field`.
    ///   Each stored value is first converted to the new option, as a put
    ///   to the field converts its value (Issue #1683), so a document
    ///   written before a change of type is indexed as one written after
    ///   it; for a single-valued option a one-element array is unwrapped
    ///   and an empty array leaves no value. A value the new option cannot
    ///   take fails the call under every
    ///   [`DynamicFieldPolicy`](schema::DynamicFieldPolicy), and nothing
    ///   changes; a dry run does not check the values. The document store
    ///   keeps the values documents were put with, which
    ///   [`Self::get_documents`] returns. Requires `opts.reindex == true`.
    /// - [`FieldChangeKind::Destructive`](schema::FieldChangeKind::Destructive):
    ///   the field's existing data is discarded rather than rebuilt (data
    ///   loss — "warn and proceed", see #1077's investigation). For a
    ///   **vector** field (`dimension`/`distance`/`embedder`, or the index
    ///   kind to or from MultiVector) this physically deletes the
    ///   field's data and recreates it empty under the new option; the
    ///   change is `Destructive` when a live document holds a vector of the
    ///   field (see below). For a
    ///   **lexical** field there is no separate purge step: the rebuild
    ///   above leaves the field empty for a document that has no stored
    ///   value to re-derive it from, unless the new option indexes the
    ///   field as the old one did, and the change is `Destructive` when it
    ///   does so for a live document (see below). A change between a
    ///   **lexical and a vector** option
    ///   moves the field to the other store, empty, and removes it from the
    ///   store it leaves with its data, as [`Self::delete_field`] does: the
    ///   lexical data is discarded from every segment, and the vector
    ///   field's files are deleted. A field that becomes a vector field
    ///   also leaves [`Schema::default_fields`](schema::Schema::default_fields),
    ///   where a lexical query cannot match it (Issue #1876); the change is
    ///   `Destructive` when a live document holds the field's data in the
    ///   store it leaves (see below). A `Destructive` change records the
    ///   field in
    ///   [`Schema::pending_reindex`](schema::Schema::pending_reindex) so
    ///   the loss stays discoverable via `GetSchema`, and this also
    ///   requires `opts.reindex == true` — this crate does not gate
    ///   destructive changes behind a separate flag; see #1077's design
    ///   discussion.
    ///
    /// A later `Reindex` does not remove the field from `pending_reindex`:
    /// it re-derives the field from stored values and raw vectors, which a
    /// document that lost the data has not (Issue #1890). The field leaves
    /// once every document written before the destructive change has been
    /// deleted or put again; a call that rebuilds a field checks that, for
    /// every recorded field, before it saves the schema.
    ///
    /// A change that may discard the field's data records the field in
    /// `pending_reindex`, and saves the schema through the hook
    /// [`EngineBuilder::persist_schema_with`] set, before it discards
    /// anything (Issue #1875). Such a change is a change of a vector field,
    /// or between a lexical and a vector option, that the data of the store
    /// it empties makes `Destructive` (Issue #1902; see below), and a
    /// lexical rebuild whose new option indexes the field, and not as the
    /// old one did, or turns `indexed` on for a field that is not stored.
    /// The schema saved then still has the field's old option. After a
    /// crash, or a failed save of the changed schema, the saved schema
    /// records the field: the index reopened under it, or under it with the
    /// field's new option where the lexical check refuses the old one (Issue
    /// #1873), reports the field. When nothing was discarded, the field's
    /// entry is put back as it was: after a lexical rebuild that discarded
    /// nothing, and after a step that fails with the field's data as it was,
    /// that is a lexical rebuild, which publishes nothing when it fails, and
    /// either step of a change between a lexical and a vector option. A
    /// field can stay recorded although it lost nothing: after a crash
    /// between that save and the end of the call, after a vector rebuild
    /// that fails once its data may be gone, and after a call dropped
    /// meanwhile. It leaves `pending_reindex` as any field does.
    ///
    /// A change between two lexical options is classified by the data its
    /// rebuild discards, whether the field is stored or not (Issues #1872
    /// and #1889). A document has no stored value of a field that is not
    /// stored, nor of one stored now that was not when it was written:
    /// turning `stored` on is metadata only. The rebuild discards such a
    /// document's data when the new option indexes the field differently:
    /// another analyzer, `term_vectors` or `position_increment_gap`, type, or
    /// `multi_valued: true -> false`. When it indexes the field as the old
    /// option did, as a change of `doc_values` or `highlight_offsets` does,
    /// such a document keeps the field's terms, points and norms. So the
    /// change is `Destructive`, and recorded in `pending_reindex`, when it
    /// discards a live document's data, and a `Reindex` otherwise, also for
    /// a field that is not stored or holds no document. A new option that
    /// does not index the field drops every document's terms and points, as
    /// turning `indexed` off does (Issue #1868), and is a `Reindex` too: a
    /// document put under it would hold none either. One change is
    /// `Destructive` without discarding anything: turning `indexed` on for
    /// a field that is not stored, as the documents written while it was
    /// neither indexed nor stored kept nothing of their values, and nothing
    /// tells them from documents without the field.
    ///
    /// An applied call classifies from the documents the rebuild discarded.
    /// A dry run, or a call refused for want of `opts.reindex`, reads the
    /// stored documents of the lexical segments and the documents written
    /// since the last commit to find whether it would, which costs a pass
    /// over them for a change of the first kind; it stops at the first such
    /// document.
    ///
    /// A change that empties the field, one of a vector field that
    /// [`schema::classify_change`] calls `Destructive` or one between a
    /// lexical and a vector option, is classified the same way by the data
    /// of the store it empties (Issue #1902): `Destructive`, and recorded,
    /// when a live document holds a vector of the field, or a length or a
    /// stored value of the lexical field, and a `Reindex` otherwise. The
    /// field is recreated empty, or moved to the other store, either way,
    /// after the commit such a change makes first. One such change is
    /// `Destructive` without discarding anything: a change of a lexical
    /// field neither indexed nor stored, or a `Bytes` field not stored, to
    /// a vector option, for the reason above. An applied call reads the
    /// store after its commit; a dry run, or a call refused for want of
    /// `opts.reindex`, reads it with the documents written since the last
    /// commit.
    ///
    /// A `Reindex` or `Destructive` change first makes the WAL durable, as
    /// [`Self::commit`] does, and a `Reindex` keeps every delete and update
    /// made since the last commit (Issue #1527). A change that recreates a
    /// vector field empty, one [`schema::classify_change`] calls
    /// `Destructive` whatever it is then classified as, first commits, so
    /// recovery never replays a record written before the change into the
    /// recreated field (Issue #1535), and so do a change between a lexical
    /// and a vector option (Issue #1876) and a lexical rebuild that records
    /// the field first (Issue #1875).
    ///
    /// Blocks concurrently with ingestion via an internal write lock (see
    /// [`Engine`]'s `schema_change_lock`), so a document is never coerced
    /// against a field option that is being replaced mid-write: a put that
    /// holds the lock first finishes under the old option, and a put that
    /// waits for this call is coerced to the new one (Issue #1498). A value
    /// that cannot be is handled as any coercion error under the schema's
    /// [`DynamicFieldPolicy`](schema::DynamicFieldPolicy): `Ignore` drops
    /// it, and the other policies fail the put.
    ///
    /// # Arguments
    ///
    /// * `name` - The name of the field to update. Must already exist.
    /// * `option` - The new field configuration.
    /// * `opts` - See [`UpdateFieldOptions`].
    ///
    /// # Returns
    ///
    /// The classification the change was given, and the schema as it
    /// stands after the call (unchanged from before the call when
    /// `opts.dry_run` was `true`, or when the change was rejected).
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - No field with the given name exists in the schema.
    /// - `option` names an embedder that the schema does not declare, also
    ///   when `opts.dry_run` is `true`.
    /// - The change is classified as [`FieldChangeKind::Reindex`](schema::FieldChangeKind::Reindex)
    ///   or [`FieldChangeKind::Destructive`](schema::FieldChangeKind::Destructive)
    ///   and `opts.reindex` is `false`.
    /// - Reading the lexical segments, to find whether a dry run or a
    ///   refused call of a lexical rebuild would discard data, fails. A
    ///   failure to read the store a change empties is not an error: the
    ///   change stays `Destructive`, with a warning.
    /// - Making the WAL durable before the rebuild, or before a lexical
    ///   `MetadataOnly` change commits the store's writer, fails, as in
    ///   [`Self::flush_wal`], or for a change that recreates a vector field
    ///   empty, a change between a lexical and a vector option or a lexical
    ///   rebuild that records the field first, the commit before it.
    /// - Saving the schema with the field recorded in `pending_reindex`,
    ///   before the data is discarded, fails (Issue #1875). Nothing has been
    ///   discarded, and the field's entry is as it was.
    /// - The underlying vector or lexical rebuild/recreate fails, or a store
    ///   refuses a `MetadataOnly` change (the schema then stays as it was).
    ///   A lexical rebuild fails with [`LaurusError::InvalidArgument`] on
    ///   a document whose stored value the new option cannot take, naming
    ///   the document and the value (Issue #1683).
    /// - A configured schema-persist hook fails. The in-memory schema has
    ///   already been updated at that point, and this is not rolled back: the
    ///   next put or commit saves it first, and fails while that fails
    ///   (Issue #2070; see [`EngineBuilder::persist_schema_with`]). A
    ///   lexical rebuild has then recorded the field's new option with the
    ///   rebuilt segments, so until the schema is saved the index does not
    ///   open under the one saved before, when the change back would rewrite
    ///   them (Issue #1873; see [`EngineBuilder::build`]). A change that may
    ///   have discarded the field's data saved the schema with the field
    ///   recorded before it did (Issue #1875).
    /// - Writes stopped ([`LaurusError::WritesStopped`], Issue #1492).
    pub async fn update_field(
        &self,
        name: &str,
        option: schema::FieldOption,
        opts: UpdateFieldOptions,
    ) -> Result<UpdateFieldOutcome> {
        // Block ingestion for the duration of the classification + apply so
        // a document is never coerced against a field option this call is
        // in the middle of replacing.
        let mut schema_guard = self.schema_change_lock.write().await;
        *schema_guard += 1;
        // A rebuild, and a metadata-only change of a lexical field, commit
        // the stores' cached writers; a dry run reports what the real call
        // would do (Issue #1492).
        self.write_stop.check()?;

        let old_option = {
            let schema = self.schema.read();
            schema.fields.get(name).cloned().ok_or_else(|| {
                crate::error::LaurusError::invalid_argument(format!(
                    "Field '{name}' does not exist in the schema"
                ))
            })?
        };

        // Checked before the dry-run return so that a dry run reports what
        // the real call would do, and before anything is purged: a
        // destructive change discards the field's data before re-creating
        // it, so an option the new index would reject must fail here.
        schema::validate_field_option(name, &option)?;
        field_embedder_definition(&self.schema.read(), name, &option)?;

        // From the options alone: what the change does to the stores, such
        // as recreating a vector field empty, follows it.
        let options_classification = schema::classify_change(&old_option, &option);
        let mut classification = options_classification;

        // Issues #1872 and #1889: a lexical rebuild is classified by the
        // data it discards, that of a document without a stored value of
        // the field, such as one written while the field was not stored,
        // unless the new option indexes the field as the old one did. A dry
        // run, and a call refused below, read whether it would; an applied
        // call counts what it did.
        let lexical_rebuild = classification != schema::FieldChangeKind::MetadataOnly
            && old_option.is_lexical()
            && option.is_lexical();
        if lexical_rebuild
            && (opts.dry_run || !opts.reindex)
            && let Some(lexical_opt) = option.to_lexical()
        {
            let discards = self.lexical.rebuild_would_discard(name, &lexical_opt)?;
            classification = schema::classify_by_data(&old_option, &option, discards);
        }

        // Issue #1902: a change that empties the field, a `Destructive`
        // change within the vector options or a change between a lexical
        // and a vector option, is classified by whether a live document
        // holds the field's data. A dry run, and a call refused below, read
        // it now; an applied call reads it after the commit it makes first.
        let kind_change = old_option.is_vector() != option.is_vector();
        let empties_field = kind_change
            || (option.is_vector()
                && options_classification == schema::FieldChangeKind::Destructive);
        if empties_field && (opts.dry_run || !opts.reindex) {
            classification = self
                .classify_emptying_change(name, &old_option, &option)
                .await;
        }

        if opts.dry_run {
            return Ok(UpdateFieldOutcome {
                classification,
                schema: self.schema.read().clone(),
            });
        }

        match classification {
            schema::FieldChangeKind::MetadataOnly => {
                // Apply the change to the open stores before the schema, so
                // the open index uses the new value at once and the schema
                // never reports one the stores do not use (Issue #1494).
                if option.is_vector() {
                    let vector_opt = option
                        .to_vector()
                        .expect("is_vector() was true but to_vector() returned None");
                    self.vector.update_field_config(name, &vector_opt)?;
                } else {
                    let lexical_opt = option
                        .to_lexical()
                        .expect("is_lexical() was true but to_lexical() returned None");
                    // The store commits its cached writer, which writes store
                    // state outside the commit ladder: make the WAL records it
                    // covers durable first, as the rebuild below does (Issue
                    // #1527), and hand it the watermark as its checkpoint, as
                    // `add_field` does (Issue #1499).
                    self.log.flush_wal()?;
                    self.lexical.set_pending_wal_seq(self.applied.watermark())?;
                    self.lexical.update_field_option(name, lexical_opt)?;
                }
                {
                    let mut schema = self.schema.write();
                    schema.fields.insert(name.to_string(), option);
                }
                let updated = self.save_changed_schema()?;
                Ok(UpdateFieldOutcome {
                    classification,
                    schema: updated,
                })
            }
            schema::FieldChangeKind::Reindex | schema::FieldChangeKind::Destructive => {
                if !opts.reindex {
                    // The message names the opt-in by the name every front end
                    // gives it (`--reindex`, the `reindex` field or parameter,
                    // `UpdateFieldOptions::reindex`), not by a Rust type a CLI,
                    // HTTP, gRPC or MCP user cannot pass (Issue #1512).
                    return Err(crate::error::LaurusError::invalid_argument(format!(
                        "updating field '{name}' requires rebuilding or discarding existing \
                         data (classified as {classification:?}); enable `reindex` to proceed"
                    )));
                }

                // Issue #1876: the field moves to the other store, and leaves
                // nothing in the one it leaves.
                if kind_change {
                    return self.change_field_kind(name, &old_option, option).await;
                }

                // From the options: a change of a vector field they call
                // `Destructive` recreates it empty, also when it holds no
                // vector, under a new dimension for one. Whether that is
                // recorded follows the data (Issue #1902).
                let recreate = empties_field;
                let mut record = false;

                // Issue #1875: a lexical rebuild that can discard a
                // document's data for want of a stored value, or that is
                // `Destructive` whatever it discards, records the field
                // before it runs (`record_loss_ahead`, below).
                let lexical_may_discard = match option.to_lexical() {
                    Some(lexical_opt) => {
                        self.lexical.rebuild_may_discard(name, &lexical_opt)?
                            || schema::classify_by_data(&old_option, &option, false)
                                == schema::FieldChangeKind::Destructive
                    }
                    None => false,
                };

                // The rebuild writes store state outside the commit ladder:
                // the stores commit their writers, and a vector rebuild writes
                // the deletion marks and drops the deleted documents' vectors.
                // As the ladder does first, make every WAL record that state
                // covers durable (Issue #1527). A batch put defers the fsync
                // across documents and releases the schema lock between them,
                // so records can be unsynced here under any sync policy.
                //
                // A destructive change of a vector field recreates it empty,
                // so it commits instead, as `add_field` does (Issue #1535):
                // recovery would otherwise replay into the new field the puts
                // the WAL still holds, under the old dimension too. A lexical
                // rebuild that records the field first commits there.
                if recreate {
                    self.commit_accepted().await?;
                } else if !lexical_may_discard {
                    self.log.flush_wal()?;
                }
                // The field's entry in `pending_reindex` from before a lexical
                // rebuild that recorded it first, put back if the rebuild
                // turns out to discard nothing.
                let mut recorded_ahead = None;

                // Issue #1902: after the commit, the field's segments hold
                // every document, and puts and deletes wait on the schema
                // lock. A lexical rebuild's loss is known once it has run,
                // and is logged then, with the number of documents (Issue
                // #1872).
                if recreate {
                    classification = self
                        .classify_emptying_change(name, &old_option, &option)
                        .await;
                    record = classification == schema::FieldChangeKind::Destructive;
                    if record {
                        log::warn!(
                            "update_field: field '{name}' has a destructive change; its existing \
                             data will be discarded"
                        );
                    }
                }

                if option.is_vector() {
                    // Issue #1354: `field_embedder` is `None` both when the
                    // name is removed and when there never was one; only
                    // the former may drop the registration, so that an
                    // embedder registered directly through
                    // `EngineBuilder::embedder` survives unrelated changes.
                    let embedder_change = match self.field_embedder(name, &option).await? {
                        Some(embedder) => FieldEmbedderChange::Register(embedder),
                        None if old_option.embedder_name().is_some() => {
                            FieldEmbedderChange::Unregister
                        }
                        None => FieldEmbedderChange::Keep,
                    };

                    let vector_opt = option
                        .to_vector()
                        .expect("is_vector() was true but to_vector() returned None");
                    // Issue #1875: the purge discards the vectors a live
                    // document holds (Issue #1902), so the field is recorded
                    // first, once what can fail before it has been checked. A
                    // rebuild that fails after that keeps the record: the
                    // purge or the re-creation after it may have discarded
                    // the data.
                    if record {
                        self.vector.check_rebuild_option(name, &vector_opt)?;
                        self.record_loss_ahead(name).await?;
                    }
                    self.vector
                        .rebuild_field(name, &vector_opt, embedder_change, recreate)
                        .await?;
                    self.clear_embedding_cache();
                } else {
                    let lexical_opt = option
                        .to_lexical()
                        .expect("is_lexical() was true but to_lexical() returned None");

                    // `reconstruct_segment_with_field_override` reads
                    // `analyzer: None` as "this field is switching to
                    // `indexed: false`" and skips generating any
                    // terms/points for it (mirroring a fresh document's
                    // `should_index` gate). So `field_analyzer` must be
                    // `Some` whenever the NEW option is indexed --
                    // including a Text field with no explicit `analyzer`
                    // spec (which just means "use the index's default
                    // analyzer", not "no analyzer") and every non-text
                    // lexical field type (`analyze_field_value` never
                    // reads the analyzer for those, but still requires a
                    // reference to be passed through).
                    // `FieldOption::indexed` centralizes this 8-arm match
                    // (Issue #1114); `InvertedIndexWriter::analyze_document`
                    // and `DocumentParser::parse` need the same decision.
                    let field_is_indexed = lexical_opt.indexed();

                    // Same analyzer-resolution pattern as `add_field`
                    // above. Note there is no `purge`-driven branch here,
                    // unlike the vector side: `LexicalStore::rebuild_field`
                    // re-derives `name`'s terms/points from its stored
                    // value, converted to `lexical_opt` (Issue #1683),
                    // when one exists, and simply leaves them empty
                    // when it doesn't (a `stored: false` field never has
                    // one — this is exactly what makes a `Destructive`
                    // lexical change "discard existing data" without a
                    // separate purge step). The resolved analyzer is
                    // passed through either way so future documents use
                    // it regardless of classification.
                    let field_analyzer = if !field_is_indexed {
                        None
                    } else if let schema::FieldOption::Text(ref text_opt) = option
                        && let Some(ref analyzer_spec) = text_opt.analyzer
                    {
                        let schema = self.schema.read();
                        Some(
                            crate::analysis::analyzer::registry::create_analyzer_from_spec(
                                analyzer_spec,
                                &schema.analyzers,
                                &self.runtime_analyzers,
                            )
                            .map_err(|e| analyzer_resolution_error(name, e))?,
                        )
                    } else {
                        // A Text field with no explicit override (uses
                        // the index's default analyzer), or a non-text
                        // lexical field type. Resolve the store's plain
                        // default analyzer directly -- NOT whatever is
                        // presently registered for `name` in the
                        // `PerFieldAnalyzer` map, which may still hold a
                        // stale override from a previous change this call
                        // is in the middle of clearing (that removal only
                        // takes effect after `rebuild_field` below
                        // succeeds).
                        let index_analyzer = self.lexical.analyzer()?;
                        Some(
                            index_analyzer
                                .as_any()
                                .downcast_ref::<crate::analysis::analyzer::per_field::PerFieldAnalyzer>()
                                .map(|pfa| pfa.default_analyzer().clone())
                                .unwrap_or(index_analyzer),
                        )
                    };

                    // Issue #1875: recorded before the rebuild discards
                    // anything, after the analyzer that can still fail.
                    if lexical_may_discard {
                        recorded_ahead = Some(self.record_loss_ahead(name).await?);
                    }

                    // As in `add_field` (Issue #1499).
                    let rebuilt = self
                        .lexical
                        .set_pending_wal_seq(self.applied.watermark())
                        .and_then(|()| {
                            self.lexical
                                .rebuild_field(name, lexical_opt, field_analyzer)
                        });
                    let discarded = match rebuilt {
                        Ok(discarded) => discarded,
                        Err(e) => {
                            // A failed rebuild published nothing, so the
                            // field's data is as it was.
                            if let Some(previous) = recorded_ahead {
                                self.restore_pending_entry_after_failure(name, previous);
                            }
                            return Err(e);
                        }
                    };
                    // Issues #1872 and #1889: the rebuild is classified by
                    // the documents whose data it discarded for want of a
                    // stored value, whether the field is stored or not.
                    classification = schema::classify_by_data(&old_option, &option, discarded > 0);
                    record = classification == schema::FieldChangeKind::Destructive;
                    if discarded > 0 {
                        log::warn!(
                            "update_field: field '{name}' has a destructive change; the data \
                             of {discarded} document(s) without a stored value of it was \
                             discarded"
                        );
                    } else if record {
                        log::warn!(
                            "update_field: field '{name}' has a destructive change; indexing \
                             it now does not index the documents written while it was neither \
                             indexed nor stored"
                        );
                    }
                }

                {
                    let mut schema = self.schema.write();
                    schema.fields.insert(name.to_string(), option);
                    // Ingestion waits on the schema lock, so every document
                    // that lost the field's data has a smaller id (Issue
                    // #1890).
                    if record {
                        schema.record_pending_reindex(name, self.log.next_doc_id());
                    } else if let Some(previous) = recorded_ahead {
                        // Issue #1875: the lexical rebuild recorded the field
                        // first and discarded nothing, so the field's entry
                        // is put back as it was, with the new option.
                        Self::restore_pending_entry(&mut schema, name, previous);
                    }
                }
                // A rebuild re-derives the field from stored values and raw
                // vectors, so it brings back no data an earlier destructive
                // change discarded (Issue #1890): the field stays recorded
                // until no document that lost it is live, as any other.
                self.release_pending_reindex();
                let updated = self.save_changed_schema()?;
                Ok(UpdateFieldOutcome {
                    classification,
                    schema: updated,
                })
            }
        }
    }

    /// Apply a change of the field `name` from `old_option` to `option`,
    /// between a lexical and a vector option, which
    /// [`schema::classify_change`] classifies as `Destructive` (Issue #1876),
    /// for [`Self::update_field`], whose locks the caller holds. The
    /// returned classification is from the data instead (Issue #1902; see
    /// [`Self::classify_emptying_change`]).
    ///
    /// The field moves to the other store and starts empty there, and the
    /// store it leaves keeps nothing of it, as [`Self::delete_field`] would
    /// leave it. The steps:
    ///
    /// 1. Resolve the new option's embedder or analyzer.
    /// 2. Commit, as [`Self::commit`] does, so the WAL holds no record with
    ///    a value of the field of the old kind: recovery would replay it into
    ///    the new field, and after a crash before the schema is saved, back
    ///    into the field emptied under the old schema. Then classify the
    ///    change from the old kind's store, which holds every document and
    ///    has discarded nothing yet, and log a warning for a `Destructive`.
    /// 3. For a `Destructive`, record the field in
    ///    [`Schema::pending_reindex`] and save the schema, still with the
    ///    field's old option (Issue #1875). A crash or a failed save from
    ///    here on leaves a saved schema that reports the field.
    /// 4. Create the field, empty, in the new kind's store: a vector field is
    ///    recreated as a `Destructive` vector change recreates one, and a
    ///    lexical field is registered after the name's data is discarded
    ///    from every lexical segment, also the data an earlier version left.
    /// 5. Remove the field from the old kind's store: a lexical field with
    ///    its data from every segment, as [`Self::delete_field`] does, and a
    ///    vector field with its files.
    /// 6. Update the schema: the new option, the field in
    ///    [`Schema::pending_reindex`] for a `Destructive`, and, for a field
    ///    that becomes a vector field, the field out of
    ///    [`Schema::default_fields`], as
    ///    [`Self::delete_field`] does, since a bare term of a lexical query
    ///    cannot match a vector field.
    ///
    /// The new side comes first, so a failure never leaves the schema's
    /// field without a registration in its store. When removing a lexical
    /// field fails, the vector field created for it is removed again and the
    /// error returned: the schema and the lexical data stay as they were.
    /// Removing a vector field does not fail after the commit of step 2.
    /// When step 4 or 5 fails after step 3 recorded the field, the old
    /// side's data is as it was, so the field's entry in `pending_reindex`
    /// is put back as it was before step 3, and the schema saved again.
    ///
    /// # Errors
    ///
    /// Returns an error if resolving the embedder or analyzer, the commit,
    /// saving the schema in step 3, creating the field in the new store or
    /// removing it from the old one fails, which leaves the schema's options
    /// unchanged, or if the schema-persist hook fails in step 6, as in
    /// [`Self::update_field`].
    async fn change_field_kind(
        &self,
        name: &str,
        old_option: &schema::FieldOption,
        option: schema::FieldOption,
    ) -> Result<UpdateFieldOutcome> {
        // 1. Before anything changes.
        let (field_embedder, field_analyzer) = if option.is_vector() {
            (self.field_embedder(name, &option).await?, None)
        } else {
            (None, self.field_analyzer(name, &option)?)
        };

        // 2. Puts and deletes wait on the schema lock, so the commit leaves
        // the WAL empty.
        self.commit_accepted().await?;

        // Issue #1902: the old kind's store now holds every document, and
        // nothing has been discarded yet.
        let classification = self
            .classify_emptying_change(name, old_option, &option)
            .await;
        let record = classification == schema::FieldChangeKind::Destructive;
        if record {
            log::warn!(
                "update_field: field '{name}' changes between a lexical and a vector option; \
                 its existing data is discarded"
            );
        }

        // 3. The field in `pending_reindex`, and the schema saved, before
        // anything is discarded (Issue #1875), when a live document holds
        // data that will be (Issue #1902). A failure of step 4 or 5, such
        // as a PQ codebook that cannot be read, puts the entry back.
        let previous = if record {
            Some(self.record_loss_ahead(name).await?)
        } else {
            None
        };

        let moved: Result<()> = async {
            if let Some(vector_opt) = option.to_vector() {
                // 4. The new vector field, empty.
                let embedder_change = match field_embedder {
                    Some(embedder) => FieldEmbedderChange::Register(embedder),
                    None => FieldEmbedderChange::Keep,
                };
                self.vector
                    .rebuild_field(name, &vector_opt, embedder_change, true)
                    .await?;
                self.clear_embedding_cache();

                // 5. The lexical field and its data. As in `delete_field`
                // (Issue #1499).
                self.lexical.set_pending_wal_seq(self.applied.watermark())?;
                if let Err(e) = self.lexical.delete_field(name) {
                    if let Err(undo) = self.vector.delete_field(name).await {
                        log::warn!(
                            "update_field: removing lexical field '{name}' failed, and so did \
                             removing the vector field created for it: {undo}"
                        );
                    }
                    self.clear_embedding_cache();
                    return Err(e);
                }
            } else {
                let lexical_opt = option
                    .to_lexical()
                    .expect("is_vector() was false but to_lexical() returned None");

                // 4. The new lexical field, empty. As in `add_field` (Issue
                // #1499).
                self.lexical.set_pending_wal_seq(self.applied.watermark())?;
                self.lexical
                    .recreate_field(name, lexical_opt, field_analyzer)?;

                // 5. The vector field and its files. This fails only when the
                // store's cached writer fails to commit pending changes, and
                // the commit above left it none, under the schema lock.
                self.vector.discard_field(name).await?;
                self.clear_embedding_cache();
            }
            Ok(())
        }
        .await;
        // Neither step discards the old side's data when it fails: creating
        // the new side does not touch it, and a removal that fails leaves it.
        if let Err(e) = moved {
            if let Some(previous) = previous {
                self.restore_pending_entry_after_failure(name, previous);
            }
            return Err(e);
        }

        // 6. The schema.
        {
            let mut schema = self.schema.write();
            if option.is_vector() {
                schema.default_fields.retain(|f| f != name);
            }
            schema.fields.insert(name.to_string(), option);
            // As in `update_field`'s rebuild (Issue #1890).
            if record {
                schema.record_pending_reindex(name, self.log.next_doc_id());
            }
        }
        self.release_pending_reindex();
        let updated = self.save_changed_schema()?;
        Ok(UpdateFieldOutcome {
            classification,
            schema: updated,
        })
    }

    /// Classify a change of the field `name` from `old` to `new` that empties
    /// the field, a change within the vector options that
    /// [`schema::classify_change`] calls `Destructive` or a change between a
    /// lexical and a vector option, by whether a live document holds the
    /// field's data in the store the change empties (Issue #1902; see
    /// [`schema::classify_by_data`]).
    ///
    /// A change from a lexical option that keeps nothing of a value to one
    /// that indexes the field is `Destructive` without reading anything.
    /// Otherwise the old kind's store is asked: whether a live document
    /// holds a vector of the field, or a length or stored value of the
    /// lexical field, in its segments and among the documents its writer
    /// holds since the last commit.
    ///
    /// The read only lowers the classification: when it fails, the change
    /// stays `Destructive`, as [`schema::classify_change`] calls it, with a
    /// warning, so a field that may hold data is recorded rather than not,
    /// as [`Self::release_pending_reindex`] keeps a field it cannot check.
    /// That also leaves a field a failed change left unregistered in the
    /// vector store to an applied call, which recreates it.
    async fn classify_emptying_change(
        &self,
        name: &str,
        old: &schema::FieldOption,
        new: &schema::FieldOption,
    ) -> schema::FieldChangeKind {
        if schema::classify_by_data(old, new, false) == schema::FieldChangeKind::Destructive {
            return schema::FieldChangeKind::Destructive;
        }
        let holds_data = if old.is_vector() {
            self.vector.field_holds_live_vector(name).await
        } else {
            self.lexical.field_holds_live_data(name)
        };
        match holds_data {
            Ok(holds_data) => schema::classify_by_data(old, new, holds_data),
            Err(e) => {
                log::warn!(
                    "update_field: cannot read whether a document holds data of field '{name}', \
                     so the change is taken as destructive: {e}"
                );
                schema::FieldChangeKind::Destructive
            }
        }
    }

    /// Resolve a [`LexicalSearchQuery`] into a concrete [`Query`] object.
    ///
    /// If the query is already an `Obj` variant, it is returned as-is.
    /// If it is a `Dsl` string, it is parsed with
    /// [`Self::lexical_query_parser`] (the configured analyzer and the
    /// schema's default fields). [`Self::search`] checks the fields of
    /// either against the schema afterwards
    /// ([`Self::validate_lexical_field_refs`], Issue #1635).
    ///
    /// # Arguments
    ///
    /// * `query` - The query to resolve.
    ///
    /// # Errors
    ///
    /// Returns an error if the DSL string cannot be parsed.
    fn resolve_query(
        &self,
        query: crate::lexical::search::searcher::LexicalSearchQuery,
    ) -> Result<Box<dyn crate::lexical::query::Query>> {
        match query {
            crate::lexical::search::searcher::LexicalSearchQuery::Obj(q) => Ok(q),
            crate::lexical::search::searcher::LexicalSearchQuery::Dsl(dsl) => {
                // Issue #1965: before the parser recurses into its groups.
                self.query_limits.check_query_string(&dsl)?;
                let parser = self.lexical_query_parser()?;
                parser.parse(&dsl)
            }
        }
    }

    /// The lexical query parser for a query the engine parses: the lexical
    /// part of the unified DSL and a [`LexicalSearchQuery::Dsl`], with the
    /// schema's default fields (Issue #1635).
    ///
    /// [`LexicalStore::query_parser`] takes the default fields the lexical
    /// index was opened with, which [`Self::delete_field`] does not change,
    /// so a bare term kept expanding to a deleted default field: the unified
    /// DSL then rejected it as unknown, and a `LexicalSearchQuery::Dsl`
    /// searched the deleted field. With no default field, a bare term fails
    /// to parse ("No field specified").
    ///
    /// # Errors
    ///
    /// Returns an error if the lexical store cannot build its parser.
    fn lexical_query_parser(&self) -> Result<crate::lexical::query::parser::LexicalQueryParser> {
        let default_fields = self.schema.read().default_fields.clone();
        Ok(self
            .lexical
            .query_parser()?
            .with_default_fields(default_fields))
    }

    /// Reject a lexical query that reads a field the schema has no lexical
    /// field for (Issue #1635): a field the schema does not have (e.g. a
    /// typo, or a field deleted with its data left by an earlier version),
    /// or a vector field, which a lexical query can never match. Either
    /// used to return no hits, as if nothing matched.
    ///
    /// The fields are the ones [`Query::collect_field_refs`] reports; `_id`
    /// is always allowed. This is the rule [`Self::validate_field_boosts`]
    /// follows (Issue #1374). The unified DSL checks its query against every
    /// schema field instead, since it sends a clause on a vector field to
    /// vector search; the lexical query it hands on reads only lexical
    /// fields and `_id`, so it passes this check too.
    ///
    /// [`Query::collect_field_refs`]: crate::lexical::query::Query::collect_field_refs
    ///
    /// # Arguments
    ///
    /// * `query` - A lexical query or `filter_query` about to be executed.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument)
    /// naming the unknown fields, or else the non-lexical ones, in sorted
    /// order.
    fn validate_lexical_field_refs(&self, query: &dyn crate::lexical::query::Query) -> Result<()> {
        let mut refs = HashSet::new();
        query.collect_field_refs(&mut refs);
        refs.remove(schema::RESERVED_ID_FIELD);
        if refs.is_empty() {
            return Ok(());
        }

        let schema = self.schema.read();
        let mut unknown = Vec::new();
        let mut not_lexical = Vec::new();
        for field in refs {
            match schema.fields.get(&field) {
                None => unknown.push(field),
                Some(option) if !option.is_lexical() => not_lexical.push(field),
                Some(_) => {}
            }
        }
        unknown.sort_unstable();
        not_lexical.sort_unstable();
        if !unknown.is_empty() {
            return Err(crate::error::LaurusError::invalid_argument(format!(
                "query references unknown field(s) {unknown:?}; \
                 declare them in the schema or check for typos"
            )));
        }
        if !not_lexical.is_empty() {
            return Err(crate::error::LaurusError::invalid_argument(format!(
                "query references field(s) {not_lexical:?} that are not a lexical field; \
                 a lexical query cannot match them"
            )));
        }
        Ok(())
    }

    /// Reject `field_boosts` keys that name no lexical field (Issue #1374),
    /// and boosts that are not a finite number of at least `0` (Issue
    /// #1540).
    ///
    /// A boost on an unknown field (e.g. a typo) or on a vector field can
    /// never match a lexical clause, so it used to be silently ignored. This
    /// uses the same field set as the DSL's unknown-field check (#1253): the
    /// schema's fields plus `_id`. A lexical field the query does not
    /// reference is accepted; its boost is simply unused.
    ///
    /// A boost multiplies the score. A negative one (`-0.0` included, as in
    /// Lucene's `BoostQuery`) makes the score negative, which the collectors'
    /// `0.0` threshold drops or ranks below every `+0.0`, and a non-finite
    /// one gives `NaN` or infinite scores.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument)
    /// naming the unknown fields, or else the non-lexical ones, in sorted
    /// order, or else the first field in sorted order whose boost is out of
    /// range.
    fn validate_field_boosts(&self, boosts: &std::collections::HashMap<String, f32>) -> Result<()> {
        if boosts.is_empty() {
            return Ok(());
        }
        let schema = self.schema.read();
        let mut unknown = Vec::new();
        let mut not_lexical = Vec::new();
        for field in boosts.keys() {
            if field == schema::RESERVED_ID_FIELD {
                continue;
            }
            match schema.fields.get(field) {
                None => unknown.push(field.as_str()),
                Some(option) if !option.is_lexical() => not_lexical.push(field.as_str()),
                Some(_) => {}
            }
        }
        unknown.sort_unstable();
        not_lexical.sort_unstable();
        if !unknown.is_empty() {
            return Err(crate::error::LaurusError::invalid_argument(format!(
                "field_boosts names unknown field(s): {}",
                unknown.join(", ")
            )));
        }
        if !not_lexical.is_empty() {
            return Err(crate::error::LaurusError::invalid_argument(format!(
                "field_boosts names field(s) that are not a lexical field: {}; boosts apply \
                 to lexical clauses only",
                not_lexical.join(", ")
            )));
        }
        crate::lexical::query::check_field_boosts("field_boosts: boost", boosts)
    }

    /// Reject phrase and span queries on fields that store no positions.
    ///
    /// A `Text` field indexed with `term_vectors: false` has no positions,
    /// so a phrase of two or more terms or a span query over it can never
    /// match (#1247). Returning an empty result would look like a real
    /// "no hits", so the search fails instead, like Lucene's "field was
    /// indexed without position data". The check reads the schema, not the
    /// segments: after a `true -> false` change, positions written earlier
    /// stay on disk but are not queried.
    ///
    /// # Arguments
    ///
    /// * `query` - A lexical query about to be executed.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::Query`](crate::error::LaurusError::Query)
    /// naming the offending fields, in sorted order.
    fn validate_positional_field_refs(
        &self,
        query: &dyn crate::lexical::query::Query,
    ) -> Result<()> {
        let mut refs = HashSet::new();
        query.collect_positional_field_refs(&mut refs);
        if refs.is_empty() {
            return Ok(());
        }

        let schema = self.schema.read();
        let mut positionless: Vec<String> = refs
            .into_iter()
            .filter(|field| {
                matches!(
                    schema.fields.get(field),
                    Some(schema::FieldOption::Text(opt)) if opt.indexed && !opt.term_vectors
                )
            })
            .collect();
        if positionless.is_empty() {
            return Ok(());
        }

        positionless.sort();
        Err(crate::error::LaurusError::query(format!(
            "phrase and span queries need term positions, but field(s) {positionless:?} \
             are indexed with term_vectors = false; use a term query, \
             or set term_vectors = true and reindex"
        )))
    }

    /// Resolve a [`SearchQuery`](self::search::SearchQuery) into internal
    /// search request types for the lexical and vector stores.
    ///
    /// This method converts the public query enum variants into the
    /// internal `LexicalSearchRequest` and `VectorSearchRequest` types,
    /// applying the relevant options.
    ///
    /// # Parameters
    ///
    /// * `query` - The search query to resolve.
    /// * `fetch_count` - How many first-stage candidates the vector request
    ///   should return.
    /// * `fusion_algorithm` - The caller-specified fusion algorithm, if any.
    /// * `lexical_options` - Lexical search options.
    /// * `vector_options` - Vector search options.
    ///
    /// # Errors
    ///
    /// Panics (via `unreachable!`) if called with `SearchQuery::Dsl`, which
    /// must be resolved before calling this method.
    #[allow(clippy::type_complexity)]
    fn resolve_search_query_from_parts(
        &self,
        query: self::search::SearchQuery,
        fetch_count: usize,
        fusion_algorithm: Option<FusionAlgorithm>,
        lexical_options: &self::search::LexicalSearchOptions,
        vector_options: &self::search::VectorSearchOptions,
    ) -> Result<(
        Option<crate::lexical::search::searcher::LexicalSearchRequest>,
        Option<crate::vector::store::request::VectorSearchRequest>,
        Option<FusionAlgorithm>,
        self::search::HybridMode,
    )> {
        match query {
            self::search::SearchQuery::Dsl(_)
            | self::search::SearchQuery::DslWithVectors { .. } => {
                // DSL should be parsed by UnifiedQueryParser before calling this
                unreachable!("DSL should be resolved before resolve_search_query_from_parts")
            }
            self::search::SearchQuery::Lexical(lexical_query) => {
                let lex_req = crate::lexical::search::searcher::LexicalSearchRequest {
                    query: lexical_query,
                    params: crate::lexical::search::searcher::LexicalSearchParams {
                        limit: 0, // Controlled by engine
                        min_score: lexical_options.min_score,
                        load_documents: true,
                        timeout_ms: lexical_options.timeout_ms,
                        parallel: lexical_options.parallel,
                        sort_by: lexical_options.sort_by.clone(),
                        // Set from the engine request in `rank_round` (Issue #1472).
                        track_total_hits:
                            crate::lexical::search::searcher::TrackTotalHits::Disabled,
                    },
                    field_boosts: lexical_options.field_boosts.clone(),
                };
                Ok((Some(lex_req), None, None, self::search::HybridMode::Union))
            }
            self::search::SearchQuery::Vector(vector_query) => {
                let vec_req = self.build_vector_request(vector_query, vector_options, fetch_count);
                Ok((None, Some(vec_req), None, self::search::HybridMode::Union))
            }
            self::search::SearchQuery::Hybrid {
                lexical,
                vector,
                mode,
            } => {
                let lex_req = crate::lexical::search::searcher::LexicalSearchRequest {
                    query: lexical,
                    params: crate::lexical::search::searcher::LexicalSearchParams {
                        limit: 0, // Controlled by engine
                        min_score: lexical_options.min_score,
                        load_documents: true,
                        timeout_ms: lexical_options.timeout_ms,
                        parallel: lexical_options.parallel,
                        sort_by: lexical_options.sort_by.clone(),
                        // Set from the engine request in `rank_round` (Issue #1472).
                        track_total_hits:
                            crate::lexical::search::searcher::TrackTotalHits::Disabled,
                    },
                    field_boosts: lexical_options.field_boosts.clone(),
                };
                let vec_req = self.build_vector_request(vector, vector_options, fetch_count);
                let fusion = fusion_algorithm.or(Some(FusionAlgorithm::RRF {
                    k: FusionAlgorithm::DEFAULT_RRF_K,
                }));
                Ok((Some(lex_req), Some(vec_req), fusion, mode))
            }
        }
    }

    /// Embed query payloads into query vectors.
    ///
    /// Text and bytes payloads are embedded in one batch (Issue #671), through
    /// the embedding cache and per-field routing; other payloads are skipped.
    /// Each vector keeps its payload's weight and is routed to its field.
    async fn embed_query_payloads(
        &self,
        payloads: &[crate::vector::store::request::QueryPayload],
    ) -> Result<Vec<crate::vector::store::request::QueryVector>> {
        use crate::data::DataValue;
        use crate::embedding::embedder::EmbedInput;
        use crate::vector::store::request::QueryVector;

        // Owned payload data for the embeddable (Text / Bytes) payloads,
        // keeping each one's field and weight. Owned buffers must outlive the
        // borrowed `EmbedInput`s handed to the batch call below.
        enum Owned {
            Text(String),
            Bytes(Vec<u8>, Option<String>),
        }
        let mut owned: Vec<(String, f32, Owned)> = Vec::new();
        for payload in payloads {
            let data = match &payload.payload {
                DataValue::Text(t) => Owned::Text(t.clone()),
                DataValue::Bytes(b, m) => Owned::Bytes(b.clone(), m.clone()),
                _ => continue,
            };
            owned.push((payload.field.clone(), payload.weight, data));
        }

        let items: Vec<(String, EmbedInput<'_>)> = owned
            .iter()
            .map(|(field, _, data)| {
                let input = match data {
                    Owned::Text(t) => EmbedInput::Text(t),
                    Owned::Bytes(b, m) => EmbedInput::Bytes(b, m.as_deref()),
                };
                (field.clone(), input)
            })
            .collect();
        let embedder = self.vector.embedder();
        let vectors =
            embed_batch_with_cache(self.embedding_cache.as_ref(), &embedder, &items).await?;

        Ok(owned
            .iter()
            .zip(vectors)
            .map(|((field, weight, _), vector)| QueryVector {
                vector,
                weight: *weight,
                fields: Some(vec![field.clone()]),
            })
            .collect())
    }

    /// Parse a unified DSL string into a Lexical / Vector / Hybrid query.
    async fn parse_unified_dsl(
        &self,
        dsl: &str,
        fusion: Option<FusionAlgorithm>,
    ) -> Result<self::search::SearchQuery> {
        // The parser checks the string against the engine's limits before
        // it parses it, and its clauses before it embeds any (Issue #1965).
        let parser = self.unified_query_parser()?;
        let parser = match fusion {
            Some(fusion) => parser.with_fusion(fusion),
            None => parser,
        };
        Ok(parser.parse(dsl).await?.query)
    }

    /// The query vectors of `query`, embedding `Payloads` first.
    async fn query_vectors_of(
        &self,
        query: self::search::VectorSearchQuery,
    ) -> Result<Vec<crate::vector::store::request::QueryVector>> {
        match query {
            self::search::VectorSearchQuery::Vectors(vectors) => Ok(vectors),
            self::search::VectorSearchQuery::Payloads(payloads) => {
                self.embed_query_payloads(&payloads).await
            }
        }
    }

    /// Add `extra` to the vector part of a query parsed from a DSL string
    /// (Issue #1366, [`SearchQuery::DslWithVectors`](self::search::SearchQuery::DslWithVectors)).
    ///
    /// A lexical-only query becomes a [`Union`](self::search::HybridMode::Union)
    /// hybrid; a hybrid query keeps its mode. With no extra vectors (or none
    /// left after embedding) the parsed query is returned unchanged.
    async fn add_vectors_to_parsed_dsl(
        &self,
        parsed: self::search::SearchQuery,
        extra: self::search::VectorSearchQuery,
    ) -> Result<self::search::SearchQuery> {
        use self::search::{HybridMode, SearchQuery, VectorSearchQuery};

        let extra = self.query_vectors_of(extra).await?;
        if extra.is_empty() {
            return Ok(parsed);
        }
        let with_extra = |mut vectors: Vec<_>| {
            vectors.extend(extra.iter().cloned());
            VectorSearchQuery::Vectors(vectors)
        };
        Ok(match parsed {
            SearchQuery::Lexical(lexical) => SearchQuery::Hybrid {
                lexical,
                vector: VectorSearchQuery::Vectors(extra.clone()),
                mode: HybridMode::Union,
            },
            SearchQuery::Vector(vector) => {
                SearchQuery::Vector(with_extra(self.query_vectors_of(vector).await?))
            }
            SearchQuery::Hybrid {
                lexical,
                vector,
                mode,
            } => SearchQuery::Hybrid {
                lexical,
                vector: with_extra(self.query_vectors_of(vector).await?),
                mode,
            },
            SearchQuery::Dsl(_) | SearchQuery::DslWithVectors { .. } => {
                return Err(crate::error::LaurusError::internal(
                    "a parsed DSL query cannot itself be a DSL query",
                ));
            }
        })
    }

    /// Build a [`VectorSearchRequest`](crate::vector::store::request::VectorSearchRequest)
    /// from a [`VectorSearchQuery`](self::search::VectorSearchQuery) and options.
    ///
    /// # Parameters
    ///
    /// * `query` - The vector search query (payloads or pre-embedded vectors).
    /// * `opts` - Vector search options; every field is forwarded.
    /// * `limit` - Maximum number of results to fetch.
    fn build_vector_request(
        &self,
        query: self::search::VectorSearchQuery,
        opts: &self::search::VectorSearchOptions,
        limit: usize,
    ) -> crate::vector::store::request::VectorSearchRequest {
        crate::vector::store::request::VectorSearchRequest {
            query,
            params: crate::vector::search::searcher::VectorSearchParams {
                fields: opts.fields.clone(),
                limit,
                score_mode: opts.score_mode,
                overfetch: opts.overfetch,
                min_score: opts.min_score,
                allowed_ids: None,
                allowed_filter: None,
                rerank_factor: opts.rerank_factor,
                ef_search: opts.ef_search,
            },
        }
    }

    /// Get all documents (including chunks) by external ID.
    ///
    /// Only fields marked as stored in the schema are included in the
    /// returned documents. If no documents match the given ID, an empty
    /// `Vec` is returned (not an error). A document the index finds but the
    /// document store does not hold is left out and logged as a warning
    /// (Issue #1821).
    ///
    /// # Parameters
    ///
    /// - `id` - The external document identifier to look up. It must not be
    ///   empty.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] if `id` is empty (Issue
    /// #2160), or an error if the internal ID lookup or document retrieval
    /// fails.
    pub async fn get_documents(&self, id: &str) -> Result<Vec<Document>> {
        Self::check_external_id(id)?;
        // Before the ids are found, so that a document a merge drops after
        // its id was found is still read (Issue #1798).
        let pin = self.log.pin();
        let doc_ids = self.lexical.find_doc_ids_by_term("_id", id)?;
        #[cfg(test)]
        test_hooks::run_after_ids();
        let mut docs = Vec::with_capacity(doc_ids.len());
        let mut missing = Vec::new();
        for doc_id in doc_ids {
            match self.get_document_by_internal_id(&pin, doc_id)? {
                Some(doc) => docs.push(doc),
                None => missing.push(doc_id),
            }
        }
        self.warn_missing_documents("get_documents", "they are left out", &missing);
        Ok(docs)
    }

    /// Check if a field should be stored, decided against an
    /// already-acquired schema guard.
    ///
    /// - `_id`: always stored (system field)
    /// - Lexical fields: stored only if `stored=true`
    /// - Vector fields: always stored
    /// - Unknown fields: not stored
    ///
    /// Takes the guard rather than locking internally so callers that
    /// test many fields (i.e. [`Self::filter_stored_fields`] and the
    /// search-result resolver, which run once per returned hit) acquire
    /// the schema lock once instead of once per field (#1010).
    ///
    /// # Arguments
    ///
    /// * `schema` - The already-locked schema.
    /// * `name` - The field name to test.
    ///
    /// # Returns
    ///
    /// `true` when the field's value is kept in the document store.
    fn is_field_stored_in(schema: &Schema, name: &str) -> bool {
        use crate::engine::schema::FieldOption;

        if name == "_id" {
            return true;
        }
        if let Some(field_opt) = schema.fields.get(name) {
            match field_opt {
                FieldOption::Text(o) => o.stored,
                FieldOption::Integer(o) => o.stored,
                FieldOption::Float(o) => o.stored,
                FieldOption::Boolean(o) => o.stored,
                FieldOption::DateTime(o) => o.stored,
                FieldOption::Geo(o) => o.stored,
                FieldOption::Geo3d(o) => o.stored,
                FieldOption::Bytes(o) => o.stored,
                // Vector fields are always stored
                FieldOption::Hnsw(_) | FieldOption::Flat(_) | FieldOption::Ivf(_) => true,
                // Token vectors (~150 KB per document as JSON floats) live
                // only in the vector store; the WAL keeps them for recovery.
                FieldOption::MultiVector(_) => false,
            }
        } else {
            false
        }
    }

    /// Borrowed `(field_name, value)` pairs of `doc`'s fields for the
    /// lexical store: `_id` and the schema's lexical fields (Issues #1177,
    /// #1492, #1634). The counterpart of [`Self::vector_field_refs`], as an
    /// iterator so that a put allocates nothing for it.
    ///
    /// The lexical store skips a field it does not declare, except when it
    /// declares none: it then indexes and stores every field it gets. So
    /// with no lexical field in the schema, a vector field's value passed
    /// here would be copied into the lexical segments' stored fields, where
    /// nothing reads it (Issue #1634), and token vectors likewise (Issue
    /// #1177).
    fn lexical_fields<'a>(
        schema: &Schema,
        doc: &'a Document,
    ) -> impl Iterator<Item = (&'a str, &'a DataValue)> {
        doc.fields
            .iter()
            .filter(|(name, _)| Self::is_lexical_store_field(schema, name))
            .map(|(name, val)| (name.as_str(), val))
    }

    /// Whether the lexical store gets `name`'s value: `_id`, or a lexical
    /// field of `schema`.
    fn is_lexical_store_field(schema: &Schema, name: &str) -> bool {
        name == schema::RESERVED_ID_FIELD
            || schema
                .fields
                .get(name)
                .is_some_and(|option| option.is_lexical())
    }

    /// Borrowed `(field_name, value)` pairs of `doc`'s vector fields, for
    /// [`VectorStore::embed_fields`] (Issue #1416).
    ///
    /// No field value is cloned: unlike building a vector-only `Document`,
    /// this just names which of `doc.fields` are vector fields. The schema
    /// read lock is dropped before returning, so the borrow it would
    /// otherwise hold never crosses an `.await`.
    fn vector_field_refs<'a>(&self, doc: &'a Document) -> Vec<(&'a str, &'a DataValue)> {
        let schema = self.schema.read();
        doc.fields
            .iter()
            .filter(|(name, _)| {
                schema
                    .fields
                    .get(name.as_str())
                    .is_some_and(|fc| fc.is_vector())
            })
            .map(|(name, val)| (name.as_str(), val))
            .collect()
    }

    /// Filter a document to only include fields that should be stored.
    ///
    /// The document log (WAL) stores ALL fields for recovery, but the
    /// document store only keeps stored fields to save space.
    fn filter_stored_fields(&self, doc: &Document) -> Document {
        // One schema lock for the whole document, not one per field
        // (#1010): this runs once per returned search hit.
        let schema = self.schema.read();
        let mut stored_doc = Document::new();
        for (name, val) in &doc.fields {
            if Self::is_field_stored_in(&schema, name) {
                stored_doc.fields.insert(name.clone(), val.clone());
            }
        }
        stored_doc
    }

    /// Log one warning for the doc ids `read` found but the document store
    /// has no document for (Issue #1821), saying what `read` does with
    /// them (`outcome`).
    ///
    /// A put stores its document before lexical or vector hold its id, a
    /// read takes a pin before it finds its ids, and a commit drops only the
    /// documents no reader can find again (Issues #1798, #1822): a missing
    /// document is a bug. One warning per read, naming the first
    /// [`MISSING_DOCUMENTS_NAMED`] doc ids, so that a search with many such
    /// hits logs one line.
    fn warn_missing_documents(&self, read: &str, outcome: &str, doc_ids: &[u64]) {
        if doc_ids.is_empty() {
            return;
        }
        #[cfg(test)]
        self.missing_document_warnings
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let named: Vec<String> = doc_ids
            .iter()
            .take(MISSING_DOCUMENTS_NAMED)
            .map(u64::to_string)
            .collect();
        let more = match doc_ids.len().saturating_sub(MISSING_DOCUMENTS_NAMED) {
            0 => String::new(),
            more => format!(" and {more} more"),
        };
        log::warn!(
            "{read}: the document store has no document for {} doc id(s) ({}{more}); {outcome}",
            doc_ids.len(),
            named.join(", ")
        );
    }

    /// Get a document by its internal ID (private helper).
    ///
    /// Retrieves from the document log and filters out non-stored fields.
    /// `pin`, taken before `doc_id` was obtained, finds the document if a
    /// merge dropped it since (Issue #1798).
    fn get_document_by_internal_id(
        &self,
        pin: &DocumentPin,
        doc_id: u64,
    ) -> Result<Option<Document>> {
        let doc = self.log.get_document_pinned(pin, doc_id)?;

        if let Some(doc) = doc {
            Ok(Some(self.filter_stored_fields(&doc)))
        } else {
            Ok(None)
        }
    }

    /// Batch-resolve external IDs and documents for multiple internal IDs.
    ///
    /// Fetches all documents in one pass through the document store,
    /// reducing per-document lock acquisition overhead. An id given twice is
    /// resolved once.
    ///
    /// # Arguments
    ///
    /// * `pin` - Taken before the ids were obtained, so that a document a
    ///   merge dropped since is still found (Issue #1798).
    /// * `internal_ids` - Slice of internal document IDs.
    ///
    /// # Returns
    ///
    /// A map from internal ID to `(external_id, Option<Document>)`. An id the
    /// document store has no document for maps to `unknown_<id>` and no
    /// document, and the ids are named in one warning (Issue #1821).
    fn resolve_ids_and_documents_batch(
        &self,
        pin: &DocumentPin,
        internal_ids: &[u64],
    ) -> Result<HashMap<u64, (String, Option<Document>)>> {
        // One batched store call instead of one lookup per id (#1010):
        // the store opens each segment file once and seeks in offset
        // order, and consults / populates the document cache for the
        // whole batch under a single lock.
        let mut fetched = self.log.get_documents_batch_pinned(pin, internal_ids)?;

        // One schema lock for every document in the batch, rather than
        // one per field per document (#1010).
        let schema = self.schema.read();
        let mut results = HashMap::with_capacity(internal_ids.len());
        let mut missing = Vec::new();
        for &id in internal_ids {
            // A repeated id keeps what its first turn took out of `fetched`
            // (Issue #1743).
            if results.contains_key(&id) {
                continue;
            }
            match fetched.remove(&id) {
                Some(doc) => {
                    let external_id = doc
                        .fields
                        .get("_id")
                        .and_then(|v| v.as_text())
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| format!("unknown_{}", id));
                    let mut filtered = Document::new();
                    for (name, val) in doc.fields {
                        if Self::is_field_stored_in(&schema, &name) {
                            filtered.fields.insert(name, val);
                        }
                    }
                    results.insert(id, (external_id, Some(filtered)));
                }
                None => {
                    missing.push(id);
                    results.insert(id, (format!("unknown_{}", id), None));
                }
            }
        }
        drop(schema);
        self.warn_missing_documents(
            "search",
            "each is returned as a hit with the id unknown_<doc id> and no document",
            &missing,
        );
        Ok(results)
    }

    /// Split the unified schema into specialized configs, with the budgets of
    /// the query caches in the lexical one.
    async fn split_schema(
        schema: &Schema,
        analyzer: Option<Arc<dyn Analyzer>>,
        embedder: Option<Arc<dyn Embedder>>,
        runtime_analyzers: &HashMap<String, Arc<dyn Analyzer>>,
        query_cache_limits: self::cache_limits::QueryCacheLimits,
    ) -> Result<(LexicalIndexConfig, VectorIndexConfig)> {
        // Construct Lexical Config
        let analyzer = match analyzer {
            Some(a) => a,
            None => Arc::new(StandardAnalyzer::new()?),
        };

        // If the user passed a PerFieldAnalyzer, clone it and ensure _id uses KeywordAnalyzer.
        // Otherwise, wrap the simple analyzer in a new PerFieldAnalyzer.
        let per_field_analyzer =
            if let Some(existing) = analyzer.as_any().downcast_ref::<PerFieldAnalyzer>() {
                let pfa = existing.clone();
                pfa.add_analyzer("_id", Arc::new(KeywordAnalyzer::new()));
                pfa
            } else {
                let pfa = PerFieldAnalyzer::new(analyzer);
                pfa.add_analyzer("_id", Arc::new(KeywordAnalyzer::new()));
                pfa
            };

        // New schemas reject these entries (`Schema::validate_for_create`);
        // a persisted one may still hold them, and must keep opening.
        for name in schema
            .analyzers
            .keys()
            .filter(|name| crate::analysis::analyzer::registry::is_reserved_analyzer_name(name))
        {
            log::warn!(
                "schema.analyzers entry '{name}' is never used: the name is reserved for a \
                 built-in analyzer, which a field naming '{name}' gets instead; rename the entry"
            );
        }

        // Same tolerance for a persisted reserved field name (`validate_for_create`
        // rejects it on create, but a schema persisted before that check may hold one).
        for name in schema
            .fields
            .keys()
            .filter(|name| name.starts_with('_') && !schema::is_allowed_reserved_field(name))
        {
            log::warn!(
                "schema.fields entry '{name}' cannot receive values: names starting with '_' \
                 are reserved for system fields, so every document setting it is rejected; \
                 rename the field"
            );
        }

        // No such tolerance for a Flat / IVF field with a product quantizer
        // (Issue #1457): opening would keep storing int8 vectors under a
        // schema that says PQ. Builds before the check wrote that field
        // exactly as `Scalar8Bit`, so the error says how to reopen as is.
        for (name, field_option) in &schema.fields {
            let unsupported = match field_option {
                schema::FieldOption::Flat(opt) => {
                    quantizer_support_error(VectorIndexKind::Flat, opt.quantizer)
                }
                schema::FieldOption::Ivf(opt) => {
                    quantizer_support_error(VectorIndexKind::Ivf, opt.quantizer)
                }
                _ => None,
            };
            if let Some(reason) = unsupported {
                return Err(crate::error::LaurusError::invalid_argument(format!(
                    "field '{name}': {reason}; an index that already holds this field stored \
                     it as Scalar8Bit, so set its quantizer to Scalar8Bit in schema.toml to \
                     reopen it unchanged"
                )));
            }
        }

        // No such tolerance for a field name holding `:` either (Issue
        // #2007): the field takes values, and every merge or field rebuild
        // of the index would keep mixing its terms with those of the field
        // its name starts with. A schema persisted before the check may
        // hold one; `Engine::builder` called directly does not run
        // `validate_for_create`, so this also catches a new schema. The
        // names the segments record are checked when the lexical store
        // opens (`check_lexical_field_records`).
        if let Some(err) = schema
            .fields
            .keys()
            .find_map(|name| schema::field_name_colon_open_error(name))
        {
            return Err(err);
        }

        // A vector field whose parameters `validate_for_create` rejects
        // (Issue #1479: e.g. HNSW `m` 0, IVF `n_probe` 0, which gRPC and
        // HTTP used to persist for an omitted key; Issue #1491: an HNSW
        // product quantizer's `subvector_count` 0 or one not dividing the
        // dimension; Issue #1458: an HNSW product quantizer's unsupported
        // distance) opens with a warning instead: refusing to open would
        // leave no way to repair it with `update_field`. Until then a put
        // fails before its WAL append wherever creating the field's writer
        // does (HNSW `m`, `subvector_count`). The warning is logged before
        // `recover`, so it also explains a WAL replay that fails on the
        // field.
        for (name, field_option) in &schema.fields {
            if let Some(reason) = field_option
                .to_vector()
                .and_then(|vector_option| vector_option.params_error())
            {
                log::warn!(
                    "schema.fields entry '{name}' is not usable as persisted: {reason}; \
                     fix it with update_field (a new m, ef_construction, n_clusters or \
                     quantizer rebuilds the field, a new n_probe applies at once, a new \
                     distance or dimension discards the field's vectors), or in \
                     schema.toml while the index is closed, which is the only way when a \
                     pending write keeps the index from opening"
                );
            }
        }

        // Register per-field analyzers declared in the schema.
        // Resolution order: parameterized built-in → runtime registration →
        // built-in name → custom definition in schema.analyzers.
        for (name, field_option) in &schema.fields {
            if let schema::FieldOption::Text(text_opt) = field_option
                && let Some(spec) = &text_opt.analyzer
            {
                let field_analyzer =
                    crate::analysis::analyzer::registry::create_analyzer_from_spec(
                        spec,
                        &schema.analyzers,
                        runtime_analyzers,
                    )
                    .map_err(|e| analyzer_resolution_error(name, e))?;
                per_field_analyzer.add_analyzer(name, field_analyzer);
            }
        }

        let mut lexical_builder = LexicalIndexConfig::builder()
            .analyzer(Arc::new(per_field_analyzer))
            .max_cache_memory(query_cache_limits.max_cache_memory)
            .max_filter_cache_memory(query_cache_limits.max_filter_cache_memory);

        if !schema.default_fields.is_empty() {
            lexical_builder = lexical_builder.default_fields(schema.default_fields.clone());
        }

        for (name, field_option) in &schema.fields {
            if let Some(lexical_opt) = field_option.to_lexical() {
                lexical_builder = lexical_builder.add_field(name, lexical_opt);
            }
        }

        let lexical_config = lexical_builder.build();

        // Every embedder name must be declared, and fit its field, even when
        // an explicit embedder serves the fields: the persisted schema is
        // also opened by front ends that do not pass that embedder (Issue
        // #1309).
        for (name, field_option) in &schema.fields {
            field_embedder_definition(schema, name, field_option)?;
        }

        // Construct Vector Config — resolve embedder from schema if not explicitly provided.
        let embedder = if let Some(explicit) = embedder {
            // The fields an explicit `PerFieldEmbedder` routes must fit their
            // embedder; fields falling back to its default embedder are left
            // alone, since they may receive precomputed vectors.
            if let Some(per_field) = explicit
                .as_any()
                .downcast_ref::<crate::embedding::per_field::PerFieldEmbedder>()
            {
                for name in per_field.configured_fields() {
                    if let Some(field_option) = schema.fields.get(&name) {
                        check_field_embedder(
                            &name,
                            field_option,
                            per_field.get_embedder(&name).as_ref(),
                        )?;
                    }
                }
            }
            Some(explicit)
        } else if !schema.embedders.is_empty() {
            // Build a PerFieldEmbedder from schema.embedders declarations.
            let mut embedder_cache: HashMap<String, Arc<dyn crate::embedding::embedder::Embedder>> =
                HashMap::new();
            let default_embedder: Arc<dyn crate::embedding::embedder::Embedder> =
                Arc::new(crate::embedding::precomputed::PrecomputedEmbedder::new());
            let per_field = crate::embedding::per_field::PerFieldEmbedder::new(default_embedder);

            for (name, field_option) in &schema.fields {
                if let (Some(embedder_name), Some(def)) = (
                    field_option.embedder_name(),
                    field_embedder_definition(schema, name, field_option)?,
                ) {
                    let emb = if let Some(cached) = embedder_cache.get(embedder_name) {
                        cached.clone()
                    } else {
                        let emb = crate::embedding::registry::create_embedder_from_definition(
                            embedder_name,
                            def,
                        )
                        .await?;
                        embedder_cache.insert(embedder_name.to_string(), emb.clone());
                        emb
                    };
                    check_field_embedder(name, field_option, emb.as_ref())?;
                    per_field.add_embedder(name, emb);
                }
            }

            let emb: Arc<dyn crate::embedding::embedder::Embedder> = Arc::new(per_field);
            Some(emb)
        } else {
            None
        };

        let mut vector_builder = VectorIndexConfig::builder();
        if let Some(embedder) = &embedder {
            vector_builder = vector_builder.embedder(embedder.clone());
        }

        for (name, field_option) in &schema.fields {
            if let Some(vector_opt) = field_option.to_vector() {
                vector_builder = vector_builder.add_field(name, vector_opt)?;
            }
        }

        let vector_config = vector_builder.build()?;

        Ok((lexical_config, vector_config))
    }

    /// Warm the vector searcher so the first vector / hybrid query does not pay
    /// the searcher-construction and page-fault cost (Issue #677).
    ///
    /// Delegates to [`VectorStore::warmup`](crate::vector::VectorStore::warmup):
    /// it eagerly builds the cached searcher (loading the reader) and pre-faults
    /// the vector data read in place from every segment's mapped files into
    /// the OS page cache where applicable (the `Scalar8Bit` and `Float16` rows
    /// and the f32 rerank sidecar of HNSW, Flat and IVF fields in `Mmap`
    /// mode). Call once after building the engine, before serving traffic.
    /// Safe to call multiple times; lexical search needs no warming.
    ///
    /// # Errors
    ///
    /// Returns an error if building the vector searcher (reader load) fails.
    pub fn warmup(&self) -> Result<()> {
        self.vector.warmup()
    }

    /// Sample up to `sample_size` vectors already committed for `field`,
    /// suitable as [`Self::train_pq_codebook`] input without a separate
    /// JSONL export (Issue #920).
    ///
    /// Ordered by ascending doc_id for determinism — the same "first N"
    /// semantics `laurus train pq-codebook`'s JSONL path already uses,
    /// just drawn from committed segments instead of a training file. See
    /// [`VectorStore::sample_field_vectors`](crate::vector::store::VectorStore::sample_field_vectors)
    /// for the full ordering/emptiness contract.
    ///
    /// # Arguments
    ///
    /// * `field` - Vector field to sample. An unknown or vector-less
    ///   field yields an empty `Vec`, not an error.
    /// * `sample_size` - Maximum number of vectors to return. `None`
    ///   returns every committed vector for the field.
    ///
    /// # Errors
    ///
    /// Returns an error if obtaining the reader or reading the field's
    /// vectors fails.
    pub fn sample_committed_vectors(
        &self,
        field: &str,
        sample_size: Option<usize>,
    ) -> Result<Vec<Vector>> {
        Ok(self
            .vector
            .sample_field_vectors(field, sample_size)?
            .into_iter()
            .map(|(_, v)| v)
            .collect())
    }

    /// Train a shared PQ codebook for `field` and persist it into the
    /// engine's vector storage namespace (Issue #631).
    ///
    /// The codebook is trained once on `vectors` and then reused by every
    /// segment write instead of re-running k-means on every commit and
    /// merge. Training is synchronous and CPU-bound (like
    /// [`stats`](Self::stats) / [`warmup`](Self::warmup)); expect seconds
    /// for thousands of training vectors.
    ///
    /// The codebook file is picked up when the index is (re)opened with the
    /// field's
    /// [`HnswOption::pq_codebook_path`](crate::vector::core::field::HnswOption::pq_codebook_path)
    /// naming it — an engine instance that is already open does **not** hot-swap
    /// codebooks mid-flight (intentional: a codebook must not change between
    /// the commits of one session). Train first, then open the engine that
    /// will ingest. [`Self::add_field`] and an [`Self::update_field`] that
    /// rebuilds or recreates the field open the field's index, so they pick
    /// the file up too (Issue #1735).
    ///
    /// When the field's distance metric is Cosine, the training set is
    /// L2-normalized before k-means so the codebook matches the normalized
    /// vectors the writer encodes (the #794 basis-mismatch trap).
    ///
    /// # Arguments
    ///
    /// * `field` - Schema field to train for. Must be an HNSW vector field
    ///   configured with
    ///   [`QuantizationMethod::ProductQuantization`](crate::vector::core::quantization::QuantizationMethod::ProductQuantization).
    /// * `vectors` - Training vectors; each must have the field's configured
    ///   dimension. A representative sample of the corpus (thousands of
    ///   vectors) is enough — the full corpus is not required.
    /// * `output` - Optional storage-relative file name override. `None`
    ///   writes to the field's configured `pq_codebook_path`, falling back
    ///   to the default `"{field}.pqcb"`. Pass `Some` to train a new
    ///   codebook alongside a live one (e.g. `"embedding.v2.pqcb"`) and
    ///   flip the schema afterwards.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LaurusError::invalid_argument`] when `field`
    /// is not in the schema, is not an HNSW field, or does not use PQ
    /// quantization; forwards
    /// [`train_and_write_pq_codebook`](crate::vector::index::pq_codebook::train_and_write_pq_codebook)'s
    /// errors for an empty/mis-dimensioned training set or storage I/O
    /// failures.
    pub fn train_pq_codebook(
        &self,
        field: &str,
        vectors: &[Vector],
        output: Option<&str>,
    ) -> Result<PqCodebookInfo> {
        use crate::vector::core::distance::DistanceMetric;
        use crate::vector::core::quantization::QuantizationMethod;
        use crate::vector::index::pq_codebook::{
            default_codebook_name, train_and_write_pq_codebook,
        };

        let (dimension, subvector_count, k, normalize, configured_path) = {
            let schema = self.schema.read();
            let Some(option) = schema.fields.get(field) else {
                return Err(crate::error::LaurusError::invalid_argument(format!(
                    "cannot train a PQ codebook: field '{field}' is not defined in the schema"
                )));
            };
            let schema::FieldOption::Hnsw(o) = option else {
                return Err(crate::error::LaurusError::invalid_argument(format!(
                    "cannot train a PQ codebook: field '{field}' is not an HNSW vector field \
                     (shared PQ codebooks are HNSW-only)"
                )));
            };
            // The quantizer variant fixes the centroid count the segments
            // will encode against: k=256 for standard 8-bit PQ, k=16 for
            // the FastScan 4-bit variant (Issue #920).
            let (subvector_count, k): (usize, u16) = match o.quantizer {
                QuantizationMethod::ProductQuantization { subvector_count } => {
                    (subvector_count, 256)
                }
                #[cfg(feature = "pq-fastscan")]
                QuantizationMethod::ProductQuantizationFastScan { subvector_count } => {
                    (subvector_count, 16)
                }
                other => {
                    return Err(crate::error::LaurusError::invalid_argument(format!(
                        "cannot train a PQ codebook: field '{field}' does not use \
                         ProductQuantization (quantizer is {other:?})"
                    )));
                }
            };
            (
                o.dimension,
                subvector_count,
                k,
                o.distance == DistanceMetric::Cosine,
                o.pq_codebook_path.clone(),
            )
        };

        let name = output
            .map(str::to_string)
            .or(configured_path)
            .unwrap_or_else(|| default_codebook_name(field));

        let codebook = train_and_write_pq_codebook(
            self.vector.storage().as_ref(),
            &name,
            dimension,
            subvector_count,
            k,
            normalize,
            vectors,
        )?;

        Ok(PqCodebookInfo {
            path: name,
            subvector_count: codebook.params.m as usize,
            centroids: codebook.params.k as usize,
            sub_dimension: codebook.params.sub_dim as usize,
            dimension,
            training_vectors: vectors.len(),
        })
    }

    /// Search the index.
    ///
    /// Supports three modes depending on how the
    /// [`SearchRequest`](self::search::SearchRequest) is configured:
    ///
    /// - **Unified query DSL** (via `query_dsl`): The query string is
    ///   parsed using [`UnifiedQueryParser`](self::query::UnifiedQueryParser)
    ///   to automatically extract lexical and/or vector components. This is
    ///   the recommended approach for external callers.
    /// - **Structured fields** (via `lexical_search_request` /
    ///   `vector_search_request`): Lower-level API for programmatic use.
    ///
    /// When `query_dsl` is set, it is parsed first, and the resulting
    /// lexical/vector components replace any explicitly set fields. The
    /// `fusion_algorithm`, `limit`, `offset`, and `filter_query` fields
    /// from the original request are preserved.
    ///
    /// After resolving the query source, the engine executes the
    /// appropriate search mode:
    ///
    /// - **Lexical only**: BM25-scored inverted index search.
    /// - **Vector only**: Nearest-neighbor vector search.
    /// - **Hybrid**: Both searches run and results are merged using the
    ///   configured `fusion_algorithm` (defaults to
    ///   [`RRF { k: 60.0 }`](FusionAlgorithm::RRF)).
    ///
    /// When a `filter_query` is present, it is evaluated first to determine
    /// the set of candidate documents. For lexical search, the filter is
    /// combined with the user query via a boolean `must` + `filter` clause.
    /// For vector search, the filter produces an `allowed_ids` list that
    /// restricts candidate scoring. If the filter matches zero documents,
    /// an empty result is returned immediately.
    ///
    /// When both lexical and vector search requests are present, both fetch
    /// limits are doubled (2x overfetch) to improve fusion quality.
    ///
    /// Results are paginated via `offset` and `limit` on the
    /// [`SearchRequest`](self::search::SearchRequest).
    ///
    /// When [`rescore`](self::search::SearchRequest::rescore) is set, the
    /// first stage ranks `max(window_size, offset + limit)` candidates and
    /// the top `window_size` of them are reordered by the rescorer before
    /// the page is cut (see [`RescoreOptions`](self::search::RescoreOptions)).
    ///
    /// When [`group_by`](self::search::SearchRequest::group_by) is set, the
    /// ranked hits (after rescore) are grouped by the field's value and
    /// `offset` and `limit` count groups; the first stage widens its
    /// candidate pool until it holds `offset + limit` groups or runs out of
    /// hits (see [`GroupBy`](self::search::GroupBy)). A grouped search with
    /// `limit` 0 checks the request as any other search does, and then
    /// returns no hits without searching (Issue #1592).
    ///
    /// When `lexical_options.highlight` is set, each returned hit's
    /// [`highlights`](self::search::SearchResult::highlights) is filled from
    /// its stored document using the request's lexical query (without the
    /// request-level `filter_query`), each field tokenized with its own
    /// index analyzer. Vector-only requests ignore the option.
    ///
    /// # Parameters
    ///
    /// - `request` - The unified search request.
    ///
    /// # Errors
    ///
    /// Returns an error if the unified query parsing, filter query
    /// execution, lexical search, vector search, embedding, rescoring, or
    /// document retrieval fails.
    ///
    /// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument)
    /// if a [`field_boosts`](self::search::LexicalSearchOptions::field_boosts)
    /// key names no lexical field or its boost is not a finite number of at
    /// least `0`, if the lexical
    /// [`min_score`](self::search::LexicalSearchOptions::min_score) is not
    /// finite, or if the
    /// [`fusion_algorithm`](self::search::SearchRequest::fusion_algorithm)
    /// has an RRF `k` that is not a finite number of at least `0`, a
    /// `WeightedSum` weight outside `0.0..=1.0`, or two `WeightedSum`
    /// weights of `0` (Issue #1540). These are checked even when the
    /// request has no lexical or hybrid part.
    ///
    /// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument)
    /// if the lexical query (a [`SearchQuery::Lexical`](self::search::SearchQuery::Lexical)
    /// query, `Obj` or `Dsl`, or the lexical part of a hybrid search) or the
    /// `filter_query` reads a field the schema does not have, or a field
    /// that is not lexical, such as a vector field (Issue #1635). `_id` is
    /// always allowed. The unified DSL rejects an unknown field the same way.
    ///
    /// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument)
    /// if a boost of the lexical query or of the `filter_query`, or of any
    /// of their sub-queries, is not finite or is negative (`-0.0` included),
    /// such as a DSL `^` boost too large for an `f32` (Issue #1550; see
    /// [`Query::validate_boosts`](crate::lexical::query::Query::validate_boosts)),
    /// or if a `MultiFieldQuery`'s `tie_breaker` among them is outside
    /// `[0, 1]` (Issue #1570). The lexical query is checked with the
    /// request's `field_boosts` multiplied in, and both before a filter that
    /// matches nothing returns early. A DSL phrase slop or fuzziness too
    /// large for a `u32` is rejected the same way, when the DSL is parsed
    /// (Issue #1570).
    ///
    /// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument)
    /// if the [`weight`](crate::vector::store::request::QueryVector::weight)
    /// of a query vector or payload, or of a DSL vector clause (`^`), is not
    /// finite or is negative (`-0.0` included), or if the vector
    /// [`min_score`](self::search::VectorSearchOptions::min_score) is not
    /// finite (Issue #1552). A query vector or payload is checked before
    /// anything is embedded, and a DSL clause before the clauses are
    /// embedded; both before a filter that matches nothing returns early.
    /// The `min_score` is checked even when the request has no vector part.
    ///
    /// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument)
    /// if a query vector has a `NaN` or infinite
    /// [component](crate::vector::store::request::QueryVector::vector)
    /// (Issue #1573): one the request gives is checked with the weights,
    /// and one the embedder returns for a payload or a DSL vector clause
    /// as soon as it is embedded.
    ///
    /// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument)
    /// if a query vector's dimension differs from a field it is searched
    /// in: a field it names, the field of a DSL vector clause or payload,
    /// or a field the request's
    /// [`fields`](self::search::VectorSearchOptions::fields) pick for it
    /// (Issue #1575). A query vector the request gives is checked with the
    /// weights, and the embedding of a DSL vector clause or of a
    /// `DslWithVectors` payload once the DSL is parsed, before a filter that
    /// matches nothing returns early; a `Vector` or `Hybrid` payload is
    /// checked once it is embedded, after the filter. A field-less query
    /// vector is searched only in the fields of its own dimension and is
    /// not checked.
    ///
    /// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument)
    /// if the rescore options are invalid: a window outside
    /// `1..=RescoreOptions::MAX_WINDOW_SIZE`, a target that is not a
    /// multi-vector field, query vectors of the wrong dimension or count, or
    /// a lexical `sort_by` other than the score.
    ///
    /// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument)
    /// if the lexical [`sort_by`](self::search::LexicalSearchOptions::sort_by)
    /// is not the score in a search with a vector part, or sorts by the value
    /// of a field that is unknown, not stored, or of points or vectors; or if
    /// it, or
    /// [`distance`](self::search::SearchRequest::distance), measures a field
    /// that is not a stored `Geo` or `Geo3d` field, or from a center that is
    /// not of the field's kind or not a valid point (Issue #2143). This is
    /// checked before the search embeds anything, except that a query string
    /// has a vector part only once it is parsed, which embeds it.
    ///
    /// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument)
    /// if the `group_by` options are invalid: a `group_size` outside
    /// `1..=GroupBy::MAX_GROUP_SIZE`, an `offset + limit` above
    /// `GroupBy::MAX_CANDIDATES`, or a field that cannot group (see
    /// [`GroupBy::field`](self::search::GroupBy::field)).
    ///
    /// Returns [`LaurusError::Query`](crate::error::LaurusError::Query) if
    /// the lexical query or `filter_query` runs a phrase of two or more
    /// terms or a span query on a `Text` field indexed with
    /// `term_vectors: false`, which stores no positions to match against.
    pub async fn search(
        &self,
        request: self::search::SearchRequest,
    ) -> Result<self::search::SearchResponse> {
        self.search_with(request, &Interrupt::never()).await
    }

    /// [`Self::search`], stopping at `interrupt` (Issue #1965): once its
    /// time limit is reached or its flag raised, the search stops at its
    /// next check instead of running to its end.
    ///
    /// The search checks it at its start, after each embedding it awaits,
    /// while it reads a filter's documents, walks a field's terms or scans
    /// a field's postings or vectors (every few thousand documents, terms
    /// or vectors), at each round of a grouped search, at each candidate a
    /// rescore scores, before it reads the page's documents and at each hit
    /// it highlights. A lexical
    /// [`timeout_ms`](self::search::LexicalSearchOptions::timeout_ms) still
    /// bounds the lexical search alone, when it comes before the
    /// interrupt's limit. An embedding is not stopped while it is awaited:
    /// to stop it, drop the future, as a server does when its client goes
    /// away.
    ///
    /// # Arguments
    ///
    /// * `request` - The search, as for [`Self::search`].
    /// * `interrupt` - When to stop.
    ///
    /// # Errors
    ///
    /// As [`Self::search`], and [`LaurusError::OperationCancelled`] once the
    /// interrupt's [`CancelFlag`](self::interrupt::CancelFlag) is raised, or
    /// [`LaurusError::DeadlineExceeded`] naming its time limit once that is
    /// reached, at the work's next check.
    ///
    /// # Example
    ///
    /// ```
    /// # tokio_test::block_on(async {
    /// use std::time::Duration;
    ///
    /// use laurus::storage::memory::MemoryStorageConfig;
    /// use laurus::{
    ///     CancelFlag, Engine, FieldOption, Interrupt, LaurusError, Schema, SearchRequestBuilder,
    ///     StorageConfig, StorageFactory, TextOption,
    /// };
    ///
    /// let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    /// let schema = Schema::builder()
    ///     .add_field("title", FieldOption::Text(TextOption::default()))
    ///     .build();
    /// let engine = Engine::new(storage, schema).await?;
    ///
    /// let flag = CancelFlag::new();
    /// let interrupt = Interrupt::after(Duration::from_secs(5), "the caller's limit of 5 s")
    ///     .cancelled_by(&flag);
    /// let request = || SearchRequestBuilder::new().query_dsl("title:search").build();
    /// engine.search_with(request(), &interrupt).await?;
    ///
    /// flag.raise();
    /// let err = engine.search_with(request(), &interrupt).await.unwrap_err();
    /// assert!(matches!(err, LaurusError::OperationCancelled(_)));
    /// # Ok::<(), laurus::LaurusError>(())
    /// # }).unwrap();
    /// ```
    pub async fn search_with(
        &self,
        request: self::search::SearchRequest,
        interrupt: &Interrupt,
    ) -> Result<self::search::SearchResponse> {
        if !request.allow_partial_results {
            return self.search_once(request, interrupt).await;
        }
        // Issue #1980: the search runs under an interrupt that records where
        // its time limit cut it, and whose loops keep what they collected.
        // An invalid total is refused first, as a cut at the search's start
        // would answer it with an empty partial response.
        check_track_total_hits(request.track_total_hits)?;
        let tracking = request.track_total_hits.threshold().is_some();
        let interrupt = interrupt.for_partial_results();
        let mut response = match self.search_once(request, &interrupt).await {
            // Cut before any hit was kept: at its start, while embedding,
            // while reading the filter, or at the head of the first round.
            Err(LaurusError::DeadlineExceeded(_)) if interrupt.cut().is_some() => {
                self::search::SearchResponse {
                    total_hits: tracking.then(|| self::search::TotalHits::at_least(0)),
                    ..Default::default()
                }
            }
            other => other?,
        };
        if let Some(cut) = interrupt.cut() {
            response.partial = true;
            response.partial_reason = Some(cut.reason());
        }
        Ok(response)
    }

    /// The body of [`Self::search_with`]: the search itself, under
    /// `interrupt`, which records the cut of a search that allows partial
    /// results.
    async fn search_once(
        &self,
        mut request: self::search::SearchRequest,
        interrupt: &Interrupt,
    ) -> Result<self::search::SearchResponse> {
        interrupt.check_at(Site::Start)?;

        // Issue #1960: a spell correction searches the query, and its
        // collations, through this function without the correction.
        if let Some(correction) = request.spell_correction.take() {
            return self.correct_spelling(request, correction, interrupt).await;
        }

        // 0a. Resolve query to internal search components
        //
        // When the query is a DSL string, parse it with UnifiedQueryParser to
        // extract both lexical and vector components. For other variants,
        // construct the internal request types from the query + options.
        //
        // Destructure the request upfront so that `query` can be moved
        // independently while the remaining fields stay available.
        let self::search::SearchRequest {
            query: request_query,
            limit: request_limit,
            offset: request_offset,
            fusion_algorithm: request_fusion,
            filter_query: request_filter,
            lexical_options,
            vector_options,
            rescore: request_rescore,
            group_by: request_group_by,
            distance: request_distance,
            track_total_hits: request_track_total_hits,
            // Taken above: a corrected search runs here without it.
            spell_correction: _,
            // Read by `search_with`, which made `interrupt` keep what the
            // search collects.
            allow_partial_results: _,
        } = request;

        check_track_total_hits(request_track_total_hits)?;
        // The total of a search that finds nothing before it ranks.
        let no_matches = || self::search::SearchResponse {
            results: Vec::new(),
            total_hits: request_track_total_hits
                .threshold()
                .map(|_| self::search::TotalHits::exact(0)),
            spell_correction: None,
            ..Default::default()
        };

        self.validate_field_boosts(&lexical_options.field_boosts)?;
        // Issue #1540: checked whether or not the request has a lexical or a
        // hybrid part, and before `group_by` returns early for `limit 0`.
        lexical_options.validate_min_score()?;
        if let Some(fusion) = &request_fusion {
            fusion.validate()?;
        }
        // Issue #1552: the same for the vector `min_score` and the weights of
        // the request's vector part, which are also checked before anything
        // is embedded and before a filter that matches nothing returns early.
        // A DSL clause's weight is checked by the vector parser, before it
        // embeds the clauses. Issue #1573: this call also checks the
        // components of the request's query vectors; a vector the embedder
        // returns is checked as it is embedded (`embed_batch_with_cache`).
        // Issue #1575: and their dimensions against the fields they are
        // searched in; an embedding's is checked once the DSL is parsed
        // below, or once a payload is embedded after the filter.
        vector_options.validate_min_score()?;
        match &request_query {
            self::search::SearchQuery::Vector(vector)
            | self::search::SearchQuery::Hybrid { vector, .. }
            | self::search::SearchQuery::DslWithVectors {
                vectors: vector, ..
            } => {
                vector.validate()?;
                if let self::search::VectorSearchQuery::Vectors(vectors) = vector {
                    self.vector.check_query_dimensions(
                        vectors,
                        vector_options.fields.as_deref(),
                        |i| format!("query vector {i}"),
                    )?;
                }
            }
            self::search::SearchQuery::Dsl(_) | self::search::SearchQuery::Lexical(_) => {}
        }
        if let Some(group_by) = &request_group_by {
            self::grouping::validate(&self.schema.read(), group_by, request_offset, request_limit)?;
        }
        // Issue #2143: what the distance of each hit is measured from, if it is
        // not the one of the sort.
        let distance = self::sort::validate(
            &self.schema.read(),
            &lexical_options.sort_by,
            request_distance,
        )?;

        // Validate the rescore options, and embed a text query, before any
        // search runs. Two statements on purpose: the `parking_lot` schema
        // guard is not `Send`, so it must be dropped before the `await`
        // (holding it across would make this future `!Send`).
        let plan = match request_rescore {
            Some(options) => Some(self::rescore::RescorePlan::new(
                &self.schema.read(),
                self.vector.embedder(),
                options,
                &lexical_options.sort_by,
            )?),
            None => None,
        };
        let rescore = match plan {
            Some(plan) => {
                let prepared = plan.prepare(self.embedding_cache.as_ref()).await?;
                interrupt.check_at(Site::Embedded)?;
                Some(prepared)
            }
            None => None,
        };

        // How many first-stage candidates to rank: enough for the requested
        // page, and for the rescore window when there is one. A grouped
        // search counts its page in groups, so it starts from a pool sized
        // for them and may widen it later.
        let page_end = request_offset.saturating_add(request_limit);
        let first_count = match &request_group_by {
            Some(group_by) => self::grouping::first_request(page_end, group_by.group_size),
            None => page_end,
        };
        let fetch_count = rescore
            .as_ref()
            .map_or(first_count, |rescore| rescore.depth(first_count));

        // Turn a DSL string into Lexical / Vector / Hybrid parts first. Every
        // variant is listed explicitly, so a new one fails to compile here
        // instead of reaching `resolve_search_query_from_parts`'s
        // `unreachable!` at run time.
        let parses_dsl = matches!(
            request_query,
            self::search::SearchQuery::Dsl(_) | self::search::SearchQuery::DslWithVectors { .. }
        );
        let resolved = match request_query {
            self::search::SearchQuery::Dsl(dsl) => {
                let parsed = self.parse_unified_dsl(&dsl, request_fusion).await?;
                interrupt.check_at(Site::Embedded)?;
                parsed
            }
            self::search::SearchQuery::DslWithVectors { dsl, vectors } => {
                let parsed = self.parse_unified_dsl(&dsl, request_fusion).await?;
                interrupt.check_at(Site::Embedded)?;
                let parsed = self.add_vectors_to_parsed_dsl(parsed, vectors).await?;
                interrupt.check_at(Site::Embedded)?;
                parsed
            }
            query @ (self::search::SearchQuery::Lexical(_)
            | self::search::SearchQuery::Vector(_)
            | self::search::SearchQuery::Hybrid { .. }) => query,
        };
        let (lexical_search_request, vector_search_request, fusion_algorithm, hybrid_mode) = self
            .resolve_search_query_from_parts(
            resolved,
            fetch_count,
            request_fusion,
            &lexical_options,
            &vector_options,
        )?;
        // Issue #2143: under a vector search or a hybrid fusion the ranking
        // is the score, and `sort_by` used to be ignored (#942). A DSL string
        // tells whether it has a vector part once it is parsed.
        if vector_search_request.is_some() {
            self::sort::reject_beside_vectors(&lexical_options.sort_by)?;
        }
        // Issue #1575: parsing the DSL embedded its vector clauses and a
        // `DslWithVectors` payload, so their dimensions are checked here,
        // before a filter that matches nothing returns early. The vectors
        // the request gave passed this check at the top.
        if parses_dsl
            && let Some(vector_request) = &vector_search_request
            && let self::search::VectorSearchQuery::Vectors(vectors) = &vector_request.query
        {
            self.vector.check_query_dimensions(
                vectors,
                vector_request.params.fields.as_deref(),
                |_| "the embedding of a query".to_string(),
            )?;
        }

        // 0b. Resolve the user's lexical query once. The searcher gets it
        // boosted here and filter-wrapped below; the highlighter gets this
        // unwrapped form, so request-level filter terms never highlight.
        let mut user_lexical_query: Option<Box<dyn crate::lexical::query::Query>> =
            match &lexical_search_request {
                Some(lex_req) => Some(self.resolve_query(lex_req.query.clone())?),
                None => None,
            };
        let highlight_query = match (&lexical_options.highlight, &user_lexical_query) {
            (Some(options), Some(query)) if !options.fields.is_empty() => Some(query.clone_box()),
            _ => None,
        };

        if let Some(query) = &mut user_lexical_query {
            self.validate_lexical_field_refs(query.as_ref())?;
            self.validate_positional_field_refs(query.as_ref())?;
            // The request's field boosts apply to the user's query only: a
            // filter does not score (Issue #1550).
            if let Some(lex_req) = &lexical_search_request
                && !lex_req.field_boosts.is_empty()
            {
                query.apply_field_boosts(&lex_req.field_boosts);
            }
            // Issue #1550: checked with the field boosts multiplied in, and
            // before a filter that matches nothing returns early below, so
            // the outcome does not depend on the data.
            query.validate_boosts()?;
        }
        if let Some(filter_query) = &request_filter {
            self.validate_lexical_field_refs(filter_query.as_ref())?;
            self.validate_positional_field_refs(filter_query.as_ref())?;
            filter_query.validate_boosts()?;
        }
        // Issue #1965: the query's, the filter's and the vector clauses
        // together, and how deep the query and the filter nest, before
        // anything is searched. A DSL's vector clauses were also counted
        // before they were embedded (`UnifiedQueryParser::parse`).
        let vector_clauses = match vector_search_request.as_ref().map(|request| &request.query) {
            Some(self::search::VectorSearchQuery::Payloads(payloads)) => payloads.len(),
            Some(self::search::VectorSearchQuery::Vectors(vectors)) => vectors.len(),
            None => 0,
        };
        self.query_limits.check_queries(
            user_lexical_query.as_deref(),
            request_filter.as_deref(),
            vector_clauses,
        )?;

        // A grouped search counts its page in groups, so with `limit` 0 it
        // has nothing to return. It returns here, after every check of the
        // request above and before anything is searched, so that it rejects
        // what the same search with `limit` 1 rejects (Issue #1592); it
        // used to return right after `grouping::validate`, before the DSL,
        // the boosts and the rescore were checked.
        // A search that asks for a total goes on, to count it (Issue #1472).
        if request_group_by.is_some()
            && request_limit == 0
            && request_track_total_hits == self::search::TrackTotalHits::Disabled
        {
            return Ok(self::search::SearchResponse {
                results: Vec::new(),
                total_hits: None,
                spell_correction: None,
                ..Default::default()
            });
        }

        // Before any doc id is taken from lexical or vector, and held until
        // the last of their documents is read: a document a merge drops in
        // between is still found (Issue #1798).
        let pin = self.log.pin();

        // 0c. Pre-process Filter
        let (allowed_filter, lexical_query_override) = if let Some(filter_query) = &request_filter {
            // Evaluate the filter through the snapshot-scoped query/filter cache
            // (Issue #578): a repeated filter is served as a cached doc-id set
            // instead of re-walking posting lists. Unlike the previous path,
            // this is not capped at 1M matches. The resulting `Arc<RoaringTreemap>`
            // is handed to the vector side as-is (Issue #739) — no `Vec<u64>` /
            // `AHashSet` round trip.
            // Issue #1965: the filter's documents are read under the
            // interrupt, which is this thread's current one meanwhile (no
            // await in between).
            let allowed = {
                let _entered = interrupt.enter();
                self.lexical.matching_doc_ids(filter_query.clone_box())
            }?;

            if allowed.is_empty() {
                return Ok(no_matches());
            }

            let new_lexical_query = user_lexical_query.as_ref().map(|user_query| {
                use crate::lexical::query::boolean::BooleanQueryBuilder;
                // A filter's nearest documents are those of the filter alone,
                // as the vector side takes them: beside the user's query, they
                // would be picked among its matches (Issue #2142).
                let filter: Box<dyn crate::lexical::query::Query> = if filter_query.has_nearest() {
                    Box::new(DocsQuery::of_set(Arc::clone(&allowed)))
                } else {
                    filter_query.clone_box()
                };
                Box::new(
                    BooleanQueryBuilder::new()
                        .must(user_query.clone_box())
                        .filter(filter)
                        .build(),
                ) as Box<dyn crate::lexical::query::Query>
            });

            (Some(allowed), new_lexical_query)
        } else {
            (None, None)
        };

        // 1. Execute Lexical Search
        let lexical_query_to_use = lexical_query_override.or(user_lexical_query);

        // Build the lexical request; its limit is set per round below.
        let lexical = if let Some(query) = &lexical_query_to_use {
            let mut req =
                crate::lexical::search::searcher::LexicalSearchRequest::new(query.clone_box())
                    .load_documents(false);
            // Carry the caller's resolved lexical params through (#942):
            // rebuilding the request from scratch silently dropped them.
            // `limit` / `load_documents` stay engine-controlled (overfetch
            // and engine-side document resolution). `sort_by` is the score
            // here when there is a vector part: any other was rejected above.
            if let Some(src) = &lexical_search_request {
                req.params.min_score = src.params.min_score;
                // Its `timeout_ms` becomes `lexical_interrupt` below.
                req.params.parallel = src.params.parallel;
                req.params.sort_by = src.params.sort_by.clone();
            }
            Some(req)
        } else {
            None
        };

        // 2. Build the vector request — including the async payload embedding,
        // which must complete before the (synchronous) search runs in parallel
        // below. Its limit is set per round.
        let vector = if let Some(vector_req) = &vector_search_request {
            let mut vreq = vector_req.clone();
            if let Some(filter) = &allowed_filter {
                vreq.params.allowed_filter = Some(filter.clone());
            }
            // Embed Payloads into Vectors before searching.
            // NOTE: When using VectorQueryParser, query is already Vectors
            // at parse time, so this block is skipped. This fallback remains for
            // VectorSearchRequestBuilder users who populate Payloads directly.
            if let crate::vector::search::searcher::VectorSearchQuery::Payloads(ref payloads) =
                vreq.query
            {
                let vectors = self.embed_query_payloads(payloads).await?;
                interrupt.check_at(Site::Embedded)?;
                // Issue #1575: named as an embedding, as after the DSL is
                // parsed (the store would name its position among the
                // embedded payloads only).
                self.vector.check_query_dimensions(
                    &vectors,
                    vreq.params.fields.as_deref(),
                    |_| "the embedding of a query".to_string(),
                )?;
                vreq.query = crate::vector::search::searcher::VectorSearchQuery::Vectors(vectors);
            }
            Some(vreq)
        } else {
            None
        };

        let stage = FirstStage {
            hybrid: lexical_search_request.is_some() && vector_search_request.is_some(),
            lexical,
            vector,
            fusion_algorithm: fusion_algorithm.unwrap_or(FusionAlgorithm::RRF {
                k: FusionAlgorithm::DEFAULT_RRF_K,
            }),
            hybrid_mode,
            track_total_hits: request_track_total_hits,
        };

        // Issue #1965: the lexical `timeout_ms` bounds the lexical search,
        // every round of a grouped search together, as this search's
        // interrupt brought forward to it, from here. It is named as the
        // caller set it.
        let lexical_interrupt = match lexical_search_request
            .as_ref()
            .and_then(|request| request.params.timeout_ms)
        {
            Some(timeout_ms) => interrupt
                .tightened(std::time::Duration::from_millis(timeout_ms), || {
                    format!("the lexical timeout_ms of {timeout_ms} ms")
                }),
            None => interrupt.clone(),
        };

        let Some(group_by) = request_group_by else {
            // 3–4. Rank and rescore once.
            let mut scores = self::rescore::RescoreScores::default();
            let round = self.rank_round(
                &stage,
                interrupt,
                &lexical_interrupt,
                fetch_count,
                rescore.as_ref().map(|rescore| (rescore, &mut scores)),
            )?;

            // 5. Paginate once, then resolve ids and documents for the page only.
            let total_hits = round.total_hits;
            let page: Vec<(u64, f32)> = round
                .ranked
                .into_iter()
                .skip(request_offset)
                .take(request_limit)
                .collect();
            #[cfg(test)]
            test_hooks::run_after_ids();
            let (mut results, result_ids) = self.resolve_hits(
                &pin,
                page,
                distance.as_ref(),
                &round.distances,
                &page_interrupt(interrupt),
            )?;

            // 6. Highlighting: after pagination, so the cost is bounded by
            // `limit × fields` analyzer passes, fewer where the fields store
            // their tokens (Issue #596).
            if let (Some(options), Some(query)) = (&lexical_options.highlight, &highlight_query) {
                self.apply_highlights(
                    &mut results,
                    &result_ids,
                    query.as_ref(),
                    options,
                    interrupt,
                )?;
            }

            return Ok(self::search::SearchResponse {
                results,
                total_hits,
                spell_correction: None,
                ..Default::default()
            });
        };

        // 3–4 for a grouped search (Issue #1297): rank, rescore and group
        // a pool, widening it until it holds `offset + limit` groups or the
        // first stage runs out. The lexical timeout bounds every round
        // together (`lexical_interrupt`).
        let mut scores = self::rescore::RescoreScores::default();
        let mut keys: ahash::AHashMap<u64, Option<crate::data::DataValue>> = ahash::AHashMap::new();
        let mut distances = ahash::AHashMap::new();
        let mut fetch_count = fetch_count;
        let mut previous_vector = None;
        // The total of the search the groups are formed from, as the last
        // round counted it (Issue #1472).
        let mut total_hits = None;
        // Issue #1980: the groups of the last round that finished, which a
        // search that allows partial results returns when the next round is
        // cut. Each round runs the first stage again with a larger pool, so
        // a cut round may lack the best hits the round before found.
        let mut finished_groups: Option<Vec<self::grouping::Group>> = None;
        let groups = loop {
            if let Err(err) = interrupt.check_at(Site::GroupRound) {
                match finished_groups.take() {
                    Some(groups) => {
                        interrupt.keep_at_cut(err)?;
                        break groups;
                    }
                    None => return Err(err),
                }
            }
            let round = self.rank_round(
                &stage,
                interrupt,
                &lexical_interrupt,
                fetch_count,
                rescore.as_ref().map(|rescore| (rescore, &mut scores)),
            )?;
            // A round of a search that allows partial results was cut: the
            // round before it, if any, stands; else this one's hits do.
            let cut = interrupt.cut().is_some();
            if cut && let Some(groups) = finished_groups.take() {
                break groups;
            }
            total_hits = round.total_hits;
            distances.extend(round.distances);
            #[cfg(test)]
            test_hooks::run_after_ids();
            self.resolve_group_keys(&pin, &group_by.field, &round.ranked, &mut keys)?;
            let groups =
                self::grouping::group_ranked(&round.ranked, &keys, group_by.group_size, page_end);
            // A first round that was cut ends the rounds with its groups,
            // before a short list reads as exhausted, and before a next round
            // runs: one cut by the lexical `timeout_ms` would pass the head
            // check, which reads the search's own limit, and search on to be
            // dropped (Issue #1980).
            if cut
                || groups.len() >= page_end
                || self::grouping::first_stage_exhausted(
                    round.lexical,
                    round.vector,
                    previous_vector,
                )
            {
                break groups;
            }
            let Some(next) = self::grouping::next_request(fetch_count) else {
                break groups;
            };
            fetch_count = rescore.as_ref().map_or(next, |rescore| rescore.depth(next));
            previous_vector = round.vector;
            // Kept only where a later cut may fall back to them.
            if interrupt.accepts_partial_results() {
                finished_groups = Some(groups);
            }
        };

        // 5. Paginate over groups, then resolve and highlight the page's
        // hits in one batch, leaders and inner hits alike.
        let page: Vec<self::grouping::Group> = groups
            .into_iter()
            .skip(request_offset)
            .take(request_limit)
            .collect();
        let hits: Vec<(u64, f32)> = page
            .iter()
            .flat_map(|group| group.hits.iter().copied())
            .collect();
        let (mut results, result_ids) = self.resolve_hits(
            &pin,
            hits,
            distance.as_ref(),
            &distances,
            &page_interrupt(interrupt),
        )?;
        if let (Some(options), Some(query)) = (&lexical_options.highlight, &highlight_query) {
            self.apply_highlights(
                &mut results,
                &result_ids,
                query.as_ref(),
                options,
                interrupt,
            )?;
        }

        // 6. Nest each group's hits under its best one.
        let mut results = results.into_iter();
        let mut grouped = Vec::with_capacity(page.len());
        for group in page {
            let mut members = results.by_ref().take(group.hits.len()).map(|mut hit| {
                hit.group_key = group.key.clone();
                hit
            });
            let Some(mut leader) = members.next() else {
                continue;
            };
            leader.inner_hits = members.collect();
            grouped.push(leader);
        }
        Ok(self::search::SearchResponse {
            results: grouped,
            total_hits,
            spell_correction: None,
            ..Default::default()
        })
    }

    /// Run the first stage for `fetch_count` candidates, rank them, and
    /// rescore the top (steps 1–4 of [`Self::search`]).
    ///
    /// A grouped search runs this once per pool size it tries (Issue
    /// #1297); every other search runs it once.
    ///
    /// # Arguments
    ///
    /// * `stage` - The prepared first stage.
    /// * `interrupt` - When to stop (Issue #1965).
    /// * `lexical_interrupt` - When the lexical search stops: `interrupt`,
    ///   brought forward to the request's lexical `timeout_ms`.
    /// * `fetch_count` - How many candidates to rank. A hybrid search asks
    ///   each list for twice as many before fusing.
    /// * `rescore` - The rescore stage and the scores it keeps across
    ///   rounds, if the request rescores.
    ///
    /// # Errors
    ///
    /// Returns an error if the lexical or vector search, or the rescore,
    /// fails.
    fn rank_round(
        &self,
        stage: &FirstStage,
        interrupt: &Interrupt,
        lexical_interrupt: &Interrupt,
        fetch_count: usize,
        rescore: Option<(
            &self::rescore::PreparedRescore,
            &mut self::rescore::RescoreScores,
        )>,
    ) -> Result<RankedRound> {
        // 1–2. Each list fetches `fetch_count` candidates, or twice that
        // when two lists are fused.
        let list_limit = if stage.hybrid {
            fetch_count.saturating_mul(2)
        } else {
            fetch_count
        };
        let lex_req = stage.lexical.as_ref().map(|template| {
            let mut request = template.clone().limit(list_limit);
            request.params.track_total_hits = stage.track_total_hits;
            request
        });
        let vec_req = stage.vector.as_ref().map(|template| {
            let mut request = template.clone();
            request.params.limit = list_limit;
            request
        });

        // Run the independent lexical and vector searches (#659). On native
        // builds both synchronous searches overlap via `rayon::join`, so the
        // hybrid latency drops from `lex + vec` toward `max(lex, vec)`. The
        // closures take disjoint immutable borrows of `self.lexical` /
        // `self.vector` plus the moved requests, so they are `Send`. On wasm32
        // (no rayon) they run sequentially. Fusion below is order-independent,
        // so the result set is identical either way.
        //
        // A search with no vector side has nothing to overlap, and runs on
        // this thread: `rayon::join` would send it to a worker, which has to
        // wake, and wake this thread again at the end (Issue #2043).
        // Issue #1965: each side reads the search's interrupt, on whichever
        // thread rayon runs it.
        let run_lexical = || {
            let _entered = lexical_interrupt.enter();
            lex_req.map(|r| self.lexical.search(r)).transpose()
        };
        let run_vector = || {
            let _entered = interrupt.enter();
            vec_req.map(|r| self.vector.search(r)).transpose()
        };
        #[cfg(feature = "native")]
        let (lex_res, vec_res) = if stage.vector.is_some() {
            rayon::join(run_lexical, run_vector)
        } else {
            (run_lexical(), run_vector())
        };
        #[cfg(not(feature = "native"))]
        let (lex_res, vec_res) = (run_lexical(), run_vector());
        // Issue #1980: a side whose partial result would be wrong (a term
        // expansion, a filter, a parallel Boolean query, summed query
        // vectors) fails at its cut; a search that allows partial results
        // takes no hits from it, and the other side's.
        let lex_res = interrupt.absorb_cut(lex_res);
        let vec_res = interrupt.absorb_cut(vec_res);
        let first_stage_cut = interrupt.cut().is_some();
        let (lexical_hits, lexical_total) =
            lex_res?.map(|r| (r.hits, r.total_hits)).unwrap_or_default();
        let vector_hits = vec_res?.map(|r| r.hits).unwrap_or_default();
        let vector_returned = vector_hits.len();
        let lexical = stage.lexical.as_ref().map(|_| self::grouping::ListCount {
            requested: list_limit,
            returned: lexical_hits.len(),
        });
        let vector = stage.vector.as_ref().map(|_| self::grouping::ListCount {
            requested: list_limit,
            returned: vector_hits.len(),
        });

        // 3. Rank: every mode reduces to one list of (doc id, score), best
        // first, before any page is cut or any document is read.
        //
        // The total (Issue #1472): a lexical search's is the lexical
        // store's. An approximate vector search has no set of matches, so
        // its total is at least what it ranked. A union keeps every lexical
        // match, so its total is at least the larger of the lexical value
        // and the fused candidates; an intersection keeps only some of them,
        // so the lexical count bounds it from above, and its total is at
        // least the fused candidates.
        let tracking = stage.track_total_hits.threshold().is_some();
        let mut total_hits = None;
        let mut distances = ahash::AHashMap::new();
        let ranked: Vec<(u64, f32)> = if stage.hybrid {
            let mut fused = fuse_scores(
                lexical_hits,
                vector_hits,
                stage.fusion_algorithm,
                stage.hybrid_mode,
            );
            if tracking {
                let fused_count = fused.len() as u64;
                let value = match stage.hybrid_mode {
                    self::search::HybridMode::Union => {
                        fused_count.max(lexical_total.map_or(0, |total| total.value))
                    }
                    self::search::HybridMode::Intersection => fused_count,
                };
                total_hits = Some(self::search::TotalHits::at_least(value));
            }
            fused.truncate(fetch_count);
            fused
        } else if stage.vector.is_some() {
            if tracking {
                total_hits = Some(self::search::TotalHits::at_least(vector_returned as u64));
            }
            vector_hits
                .into_iter()
                .map(|h| (h.doc_id, h.score))
                .collect()
        } else {
            // Only lexical results (or both empty).
            total_hits = lexical_total;
            let measured = |h: &crate::lexical::query::SearchHit| Some((h.doc_id, h.distance?));
            distances.extend(lexical_hits.iter().filter_map(measured));
            lexical_hits
                .into_iter()
                .map(|h| (h.doc_id, h.score))
                .collect()
        };
        // Issue #1980: a first stage that was cut counted only part of its
        // matches, never all of them.
        if first_stage_cut && tracking {
            total_hits = Some(self::search::TotalHits::at_least(
                total_hits.map_or(0, |total| total.value),
            ));
        }

        // 4. Rescore the top of the ranking.
        let ranked = match rescore {
            Some((rescore, scores)) => rescore.apply(&self.vector, ranked, scores, interrupt)?,
            None => ranked,
        };

        Ok(RankedRound {
            ranked,
            lexical,
            vector,
            total_hits,
            distances,
        })
    }

    /// Record the group value of every hit in `ranked` that `keys` does not
    /// hold yet (Issue #1297).
    ///
    /// Values come from the lexical DocValues of the search's snapshot. A
    /// hit no DocValues column answers for (its segment predates the column,
    /// or a commit landed between the search and this lookup) is read from
    /// its stored document, without touching the document cache. A hit the
    /// document store has no document for has no value, as before, and is
    /// named in a warning (Issue #1821).
    ///
    /// # Arguments
    ///
    /// * `pin` - Taken before the hits were obtained, so that a stored
    ///   document a merge dropped since is still read (Issue #1798).
    /// * `field` - The grouping field.
    /// * `ranked` - The ranked hits as `(doc id, score)`.
    /// * `keys` - Each looked-up hit's value, `None` for no value; filled in
    ///   place, so a later round only looks up new hits.
    ///
    /// # Errors
    ///
    /// Returns an error if the DocValues or the stored documents cannot be
    /// read.
    fn resolve_group_keys(
        &self,
        pin: &DocumentPin,
        field: &str,
        ranked: &[(u64, f32)],
        keys: &mut ahash::AHashMap<u64, Option<crate::data::DataValue>>,
    ) -> Result<()> {
        use crate::lexical::search::searcher::DocValueLookup;

        let new: Vec<u64> = ranked
            .iter()
            .map(|(doc_id, _)| *doc_id)
            .filter(|doc_id| !keys.contains_key(doc_id))
            .collect();
        if new.is_empty() {
            return Ok(());
        }
        let mut unknown = Vec::new();
        for (doc_id, answer) in new.iter().zip(self.lexical.doc_values_batch(field, &new)?) {
            match answer {
                DocValueLookup::Value(value) => {
                    keys.insert(*doc_id, Some(value));
                }
                DocValueLookup::Absent => {
                    keys.insert(*doc_id, None);
                }
                DocValueLookup::Unknown => unknown.push(*doc_id),
            }
        }
        if !unknown.is_empty() {
            let (mut stored, absent) = self
                .log
                .get_field_values_batch_pinned(pin, &unknown, field)?;
            for doc_id in unknown {
                keys.insert(doc_id, stored.remove(&doc_id));
            }
            self.warn_missing_documents(
                &format!("grouping by {field}"),
                "each is grouped as a hit with no value",
                &absent,
            );
        }
        Ok(())
    }

    /// Fill [`highlights`](self::search::SearchResult::highlights) for every
    /// field in `options.fields` (#1134).
    ///
    /// Text comes from the already-resolved `document`, so only `stored:
    /// true` fields are reachable; a field that is absent or not text is
    /// skipped. One [`Highlighter`] per requested field, driven by that
    /// field's index-time analyzer (`PerFieldAnalyzer::get_analyzer`), so
    /// what highlights is what matched. `query` is the user's lexical query
    /// without the request-level `filter_query`.
    ///
    /// A field that stores its tokens (`highlight_offsets`, Issue #596) is
    /// highlighted from them, read by `doc_ids` (each result's internal id)
    /// from the snapshot the search ranked: the highlights are the same, at
    /// no analysis. A hit whose tokens do not answer (a segment without
    /// them, a document no longer live there) is analyzed as before.
    ///
    /// [`Highlighter`]: crate::lexical::search::features::highlight::Highlighter
    fn apply_highlights(
        &self,
        results: &mut [self::search::SearchResult],
        doc_ids: &[u64],
        query: &dyn crate::lexical::query::Query,
        options: &self::search::HighlightOptions,
        interrupt: &Interrupt,
    ) -> Result<()> {
        use crate::lexical::search::features::highlight::Highlighter;
        use crate::lexical::search::searcher::{HighlightTokensLookup, StoredTokens};

        if options.fields.is_empty() || results.is_empty() {
            return Ok(());
        }
        debug_assert_eq!(results.len(), doc_ids.len(), "one internal id per result");

        // One analyzer lookup per search: `LexicalStore::analyzer` opens a
        // fresh index reader.
        let index_analyzer = self.lexical.analyzer()?;
        let per_field = index_analyzer.as_any().downcast_ref::<PerFieldAnalyzer>();

        // Each requested field's highlighter, and the stored tokens of each
        // result for a field that keeps them (one lookup per field).
        let mut highlighters: Vec<(&str, Highlighter, Vec<HighlightTokensLookup>)> =
            Vec::with_capacity(options.fields.len());
        for field in &options.fields {
            if highlighters
                .iter()
                .any(|(name, _, _)| *name == field.as_str())
            {
                continue;
            }
            let analyzer = per_field
                .map(|analyzer| analyzer.get_analyzer(field))
                .unwrap_or_else(|| Arc::clone(&index_analyzer));
            let stores_tokens = matches!(
                self.schema.read().fields.get(field.as_str()),
                Some(schema::FieldOption::Text(opt))
                    if opt.highlight_offsets && opt.indexed && opt.stored
            );
            let tokens = if stores_tokens {
                self.lexical.highlight_tokens_batch(field, doc_ids)?
            } else {
                Vec::new()
            };
            highlighters.push((
                field.as_str(),
                Highlighter::with_shared_analyzer(options.config.clone(), analyzer),
                tokens,
            ));
        }

        for (i, result) in results.iter_mut().enumerate() {
            // Issue #1965: each hit's fields are analyzed. A search that
            // allows partial results keeps the hits after its cut without
            // highlights (Issue #1980).
            if let Err(err) = interrupt.check_at(Site::Highlight) {
                interrupt.keep_at_cut(err)?;
                break;
            }
            let Some(document) = result.document.as_ref() else {
                continue;
            };
            for (field, highlighter, tokens) in &mut highlighters {
                let Some(value) = document.get(field) else {
                    continue;
                };
                // This hit's stored tokens, one list per element of the
                // value, when its segment keeps them.
                let stored = match tokens.get_mut(i) {
                    Some(HighlightTokensLookup::Tokens(elements)) => Some(std::mem::take(elements)),
                    _ => None,
                };
                // From the stored tokens of exactly this text, or by
                // analyzing it: a text too long for them is cut and
                // analyzed again.
                let highlight_one = |text: &str, tokens: Option<StoredTokens>| match tokens {
                    Some(tokens) if highlighter.reads_tokens_for(text) => {
                        #[cfg(test)]
                        test_hooks::record_highlight_from_stored_tokens();
                        highlighter.highlight_stored(query, field, text, &tokens)
                    }
                    _ => highlighter.highlight(query, field, text),
                };
                // A multi-valued text field is highlighted element by
                // element (#1175), so a fragment can never straddle two
                // elements. `is_entire_field` results are dropped: with
                // `return_entire_field_if_no_highlight` every non-matching
                // element would otherwise come back verbatim. The
                // concatenated list is capped at `max_fragments`, which
                // `Highlighter::highlight` enforces per call.
                let fragments: Vec<String> = match value {
                    crate::data::DataValue::Text(text) => {
                        let tokens = stored
                            .filter(|elements| elements.len() == 1)
                            .and_then(|mut elements| elements.pop());
                        let highlight = highlight_one(text, tokens)?;
                        highlight
                            .fragments
                            .into_iter()
                            .map(|fragment| fragment.text)
                            .collect()
                    }
                    crate::data::DataValue::TextArray(values) => {
                        // The stored elements line up with the values only
                        // when there is one per value.
                        let mut elements = stored
                            .filter(|elements| elements.len() == values.len())
                            .map(Vec::into_iter);
                        let mut collected = Vec::new();
                        for text in values {
                            let tokens = elements.as_mut().and_then(Iterator::next);
                            let highlight = highlight_one(text, tokens)?;
                            if highlight.is_entire_field {
                                continue;
                            }
                            collected.extend(highlight.fragments.into_iter().map(|f| f.text));
                        }
                        collected.truncate(options.config.max_fragments);
                        collected
                    }
                    _ => continue,
                };
                if fragments.is_empty() {
                    continue;
                }
                result.highlights.insert((*field).to_string(), fragments);
            }
        }

        Ok(())
    }

    /// Resolve external ids and stored documents for ranked hits, keeping
    /// their order.
    ///
    /// One batch lookup for the whole page. A hit whose id appears twice
    /// keeps only its first position. `pin`, taken before the hits were
    /// obtained, finds the documents merges dropped since (Issue #1798).
    /// `distance` is what each hit's distance is measured from, from the
    /// document read for it; without it, a hit has the one of `distances`, that
    /// a sort ranked it by, if any (Issue #2143).
    ///
    /// # Returns
    ///
    /// The results, and the internal id of each, in the same order: the ids
    /// the highlighting reads stored tokens by (Issue #596).
    fn resolve_hits(
        &self,
        pin: &DocumentPin,
        hits: Vec<(u64, f32)>,
        distance: Option<&self::search::DistanceFrom>,
        distances: &ahash::AHashMap<u64, f64>,
        interrupt: &Interrupt,
    ) -> Result<(Vec<SearchResult>, Vec<u64>)> {
        // Issue #1965: before the page's documents are read.
        interrupt.check_at(Site::Resolve)?;
        let ids: Vec<u64> = hits.iter().map(|(doc_id, _)| *doc_id).collect();
        let mut resolved = self.resolve_ids_and_documents_batch(pin, &ids)?;
        let mut results = Vec::with_capacity(hits.len());
        let mut result_ids = Vec::with_capacity(hits.len());
        for (doc_id, score) in hits {
            // `remove` moves the id and document out instead of cloning
            // them per hit (#1010).
            if let Some((external_id, document)) = resolved.remove(&doc_id) {
                results.push(SearchResult {
                    id: external_id,
                    score,
                    distance: match distance {
                        Some(distance) => document.as_ref().and_then(|doc| distance.of(doc)),
                        None => distances.get(&doc_id).copied(),
                    },
                    document,
                    highlights: HashMap::new(),
                    group_key: None,
                    inner_hits: Vec::new(),
                });
                result_ids.push(doc_id);
            }
        }
        Ok((results, result_ids))
    }

    /// Execute multiple independent search requests.
    ///
    /// Batched form of [`Self::search`]. The requests are polled together
    /// through [`futures::future::try_join_all`], so their embeddings
    /// overlap, but a search runs on the thread that polls it once its
    /// embeddings are done, so the searches run one after another on the
    /// caller's task. Internal vector-search work
    /// additionally parallelises per-request via rayon (Phase 1 of
    /// issue [#648](https://github.com/mosuka/laurus/issues/648), PR
    /// [#711](https://github.com/mosuka/laurus/pull/711)), so a batch
    /// of `B` requests benefits from two-level parallelism: `B`
    /// requests in parallel on tokio, each request's multi-vector
    /// path in parallel on rayon.
    ///
    /// External callers (gRPC service, REST gateway, language
    /// bindings) invoke this method to amortise IPC and serialisation
    /// overhead across multiple queries, in addition to the per-query
    /// parallelism already provided by Phases 1 and 2 of
    /// [#648](https://github.com/mosuka/laurus/issues/648).
    ///
    /// # Parameters
    ///
    /// - `requests` - The list of independent search requests. Order
    ///   is preserved in the output.
    ///
    /// # Returns
    ///
    /// A `Vec<Vec<SearchResult>>` where `results[i]` is the result of
    /// `requests[i]`. Empty input returns an empty `Vec` without
    /// invoking [`Self::search`] at all.
    ///
    /// # Errors
    ///
    /// Short-circuits with the first error encountered; the other
    /// in-flight requests are dropped per
    /// [`futures::future::try_join_all`] semantics. The error is
    /// [`LaurusError::BatchSearch`], which carries the failing request's
    /// position and, in its `source` field, the error that request's
    /// [`Self::search`] returned (Issue #1553).
    ///
    /// Issue [#715](https://github.com/mosuka/laurus/issues/715)
    /// (Phase 3 prerequisite of
    /// [#648](https://github.com/mosuka/laurus/issues/648)).
    pub async fn search_batch(
        &self,
        requests: Vec<self::search::SearchRequest>,
    ) -> Result<Vec<self::search::SearchResponse>> {
        self.search_batch_with(requests, &Interrupt::never()).await
    }

    /// [`Self::search_batch`], every request stopping at `interrupt`
    /// (Issue #1965): one time limit and one flag for the whole batch, as
    /// [`Self::search_with`] takes them.
    ///
    /// # Arguments
    ///
    /// * `requests` - The searches, as for [`Self::search_batch`].
    /// * `interrupt` - When to stop.
    ///
    /// # Errors
    ///
    /// As [`Self::search_batch`], and [`LaurusError::OperationCancelled`] once the
    /// interrupt's [`CancelFlag`](self::interrupt::CancelFlag) is raised, or
    /// [`LaurusError::DeadlineExceeded`] naming its time limit once that is
    /// reached, at the work's next check.
    /// The error is a [`LaurusError::BatchSearch`] naming the request that
    /// stopped.
    pub async fn search_batch_with(
        &self,
        requests: Vec<self::search::SearchRequest>,
        interrupt: &Interrupt,
    ) -> Result<Vec<self::search::SearchResponse>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        futures::future::try_join_all(requests.into_iter().enumerate().map(
            |(failed_index, request)| async move {
                self.search_with(request, interrupt)
                    .await
                    .map_err(|source| LaurusError::BatchSearch {
                        failed_index,
                        source: Box::new(source),
                    })
            },
        ))
        .await
    }

    /// Suggest spelling corrections for a text from the terms of a field
    /// (Issue #1945), as Elasticsearch's term suggester does.
    ///
    /// The text is analyzed with the field's analyzer, and each token gets
    /// the suggestions [`DirectSpellChecker::suggest_similar`] gives for it
    /// from the field's terms, with the request's settings. Every token the
    /// analyzer gives is checked, and a token without suggestions is listed
    /// with none, as in Elasticsearch; so are tokens the analyzer stacks at
    /// one position, and tokens a stop filter marks stopped but keeps
    /// (`StopFilter::remove_stopped(false)`), since the index keeps them as
    /// terms. A token is never its own suggestion. All tokens are checked on
    /// one snapshot of the index, the one searches see: committed documents
    /// only, and, as in [`DirectSpellChecker`], a deleted document's terms
    /// and frequencies count until a merge removes them.
    ///
    /// # Arguments
    ///
    /// * `request` - The text, the field and the checker's settings.
    ///
    /// # Returns
    ///
    /// One entry per token, in the analyzer's order, with the byte offsets
    /// the analyzer gives it in the text. Past a char filter that changes
    /// the text's length, those need not fall on a character boundary. An
    /// empty text, or one the analyzer gives no tokens for, gives none.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] if the field is not an
    /// indexed Text field of the schema, or if a setting is invalid (see
    /// [`SuggestRequest`](self::suggest::SuggestRequest)), and an error if
    /// the index cannot be read (after the engine is closed, for example),
    /// the text cannot be analyzed, or a terms dictionary cannot be read.
    ///
    /// [`DirectSpellChecker`]: crate::spelling::DirectSpellChecker
    ///
    /// # Example
    ///
    /// ```
    /// # tokio_test::block_on(async {
    /// use laurus::storage::memory::MemoryStorageConfig;
    /// use laurus::{
    ///     Document, Engine, FieldOption, Schema, StorageConfig, StorageFactory, SuggestRequest,
    ///     TextOption,
    /// };
    ///
    /// let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    /// let schema = Schema::builder()
    ///     .add_field("title", FieldOption::Text(TextOption::default()))
    ///     .build();
    /// let engine = Engine::new(storage, schema).await?;
    /// for (id, title) in [("1", "search engine"), ("2", "search index")] {
    ///     let doc = Document::builder().add_text("title", title).build();
    ///     engine.put_document(id, doc).await?;
    /// }
    /// engine.commit().await?;
    ///
    /// let response = engine.suggest(SuggestRequest::new("title", "serch engne"))?;
    /// let serch = &response.tokens[0];
    /// assert_eq!(
    ///     (serch.token.as_str(), serch.start_offset, serch.end_offset),
    ///     ("serch", 0, 5)
    /// );
    /// assert_eq!(serch.words[0].string, "search");
    /// assert_eq!(response.tokens[1].words[0].string, "engine");
    /// # Ok::<(), laurus::LaurusError>(())
    /// # }).unwrap();
    /// ```
    ///
    /// [`DirectSpellChecker::suggest_similar`]: crate::spelling::DirectSpellChecker::suggest_similar
    pub fn suggest(
        &self,
        request: self::suggest::SuggestRequest,
    ) -> Result<self::suggest::SuggestResponse> {
        self.suggest_with(request, &Interrupt::never())
    }

    /// [`Self::suggest`], stopping at `interrupt` (Issue #1965): it is
    /// checked at the start, at each token, and as each token walks the
    /// field's terms (every few thousand terms).
    ///
    /// # Arguments
    ///
    /// * `request` - The text, the field and the checker's settings, as for
    ///   [`Self::suggest`].
    /// * `interrupt` - When to stop.
    ///
    /// # Errors
    ///
    /// As [`Self::suggest`], and [`LaurusError::OperationCancelled`] once the
    /// interrupt's [`CancelFlag`](self::interrupt::CancelFlag) is raised, or
    /// [`LaurusError::DeadlineExceeded`] naming its time limit once that is
    /// reached, at the work's next check.
    pub fn suggest_with(
        &self,
        request: self::suggest::SuggestRequest,
        interrupt: &Interrupt,
    ) -> Result<self::suggest::SuggestResponse> {
        interrupt.check_at(Site::Start)?;
        // The walks over the field's terms read it as this thread's
        // current one.
        let _entered = interrupt.enter();
        self::suggest::validate_field(&self.schema.read(), &request.field)?;
        let checker = request.checker()?;

        // The field's index-time analyzer, as highlighting takes it.
        let index_analyzer = self.lexical.analyzer()?;
        let analyzer = match index_analyzer.as_any().downcast_ref::<PerFieldAnalyzer>() {
            Some(per_field) => per_field.get_analyzer(&request.field),
            None => Arc::clone(&index_analyzer),
        };
        // Issue #1965: each token walks the field's terms below. One token
        // past the limit is enough to refuse the text, so the analysis
        // stops there.
        let tokens: Vec<_> = analyzer
            .analyze(&request.text)?
            .take(self.query_limits.max_suggest_tokens.get().saturating_add(1))
            .collect();
        self.query_limits.check_suggest_tokens(tokens.len())?;
        if tokens.is_empty() {
            return Ok(self::suggest::SuggestResponse::default());
        }

        let words = self.lexical.with_index_reader(|reader| {
            tokens
                .iter()
                .map(|token| {
                    interrupt.check_at(Site::SuggestToken)?;
                    checker.suggest_similar(
                        reader,
                        &request.field,
                        &token.text,
                        request.num_sug,
                        request.suggest_mode,
                    )
                })
                .collect::<Result<Vec<_>>>()
        })?;
        Ok(self::suggest::SuggestResponse::new(
            &request.field,
            tokens,
            words.unwrap_or_default(),
        ))
    }

    /// The phrase suggestions of a text (Issue #2004), as Elasticsearch's
    /// phrase suggester gives them: corrections of the whole text, scored
    /// by a noisy channel model over the word n-grams of `request.field`, a
    /// Text field analyzed with a shingle filter that emits unigrams.
    ///
    /// The text is analyzed with the field's analyzer; its shingles, and
    /// tokens stacked on another (synonyms), are left out, so that each
    /// word is one position. Each word gets candidates from the field's
    /// terms, as [`Self::suggest`] gives them. Every combination that
    /// changes at most `max_errors` words is scored, and those that score
    /// above `confidence` times the text as written are returned, best
    /// first. See `laurus/spelling_correction.md` for the scores and the
    /// settings.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] for a field that is not an
    /// indexed Text field, a refused setting, a text of more words than the
    /// engine's `max_suggest_tokens`, or a search past
    /// [`crate::spelling::phrase::MAX_STEPS`]; and the error of reading the
    /// index.
    ///
    /// # Examples
    ///
    /// ```
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// use laurus::storage::memory::MemoryStorageConfig;
    /// use laurus::{
    ///     Document, Engine, PhraseSuggestRequest, Schema, StorageConfig, StorageFactory,
    ///     SuggestMode,
    /// };
    ///
    /// let schema = Schema::from_toml(
    ///     r#"
    /// [analyzers.shingles]
    /// tokenizer = { type = "regex" }
    /// token_filters = [{ type = "lowercase" }, { type = "shingle", max_shingle_size = 3 }]
    ///
    /// [fields.title.Text]
    /// analyzer = "shingles"
    /// "#,
    /// )?;
    /// let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    /// let engine = Engine::new(storage, schema).await?;
    /// for (id, title) in [("1", "noble warriors"), ("2", "nobel prize")] {
    ///     let doc = Document::builder().add_text("title", title).build();
    ///     engine.put_document(id, doc).await?;
    /// }
    /// engine.commit().await?;
    ///
    /// let request = PhraseSuggestRequest::new("title", "noble prize")
    ///     .suggest_mode(SuggestMode::Always)
    ///     .min_query_length(1);
    /// let response = engine.suggest_phrase(request)?;
    /// assert_eq!(response.suggestions[0].text, "nobel prize");
    /// # Ok::<(), laurus::LaurusError>(())
    /// # }).unwrap();
    /// ```
    pub fn suggest_phrase(
        &self,
        request: self::phrase_suggest::PhraseSuggestRequest,
    ) -> Result<self::phrase_suggest::PhraseSuggestResponse> {
        self.suggest_phrase_with(request, &Interrupt::never())
    }

    /// [`Self::suggest_phrase`], stopping at `interrupt`: it is checked at
    /// the start, at each word, and every few thousand steps of the search.
    ///
    /// # Errors
    ///
    /// As [`Self::suggest_phrase`], and the interrupt's error once it stops
    /// the work.
    pub fn suggest_phrase_with(
        &self,
        request: self::phrase_suggest::PhraseSuggestRequest,
        interrupt: &Interrupt,
    ) -> Result<self::phrase_suggest::PhraseSuggestResponse> {
        interrupt.check_at(Site::Start)?;
        let _entered = interrupt.enter();
        let gram_size = {
            let schema = self.schema.read();
            self::phrase_suggest::validate_field(&schema, &request.field)?;
            if request.readings {
                self::phrase_suggest::validate_readings(&schema, &request.field)?;
            }
            request.gram_size.unwrap_or_else(|| {
                self::phrase_suggest::shingle_gram_size(&schema, &request.field).unwrap_or(1)
            })
        };
        let checker = request.checker()?;

        let index_analyzer = self.lexical.analyzer()?;
        let analyzer = match index_analyzer.as_any().downcast_ref::<PerFieldAnalyzer>() {
            Some(per_field) => per_field.get_analyzer(&request.field),
            None => Arc::clone(&index_analyzer),
        };
        // One word per position: the shingles the field's analyzer adds,
        // and stacked tokens, are not words of the text.
        let tokens: Vec<_> = analyzer
            .analyze(&request.text)?
            .filter(self::phrase_suggest::is_word)
            .take(self.query_limits.max_suggest_tokens.get().saturating_add(1))
            .collect();
        // Each word's reading, from its token (Issue #2019), when asked.
        let readings: Vec<Option<String>> = if request.readings {
            tokens
                .iter()
                .map(|token| token.reading().map(str::to_string))
                .collect()
        } else {
            Vec::new()
        };
        let words: Vec<String> = tokens.into_iter().map(|token| token.text).collect();
        self.query_limits.check_suggest_tokens(words.len())?;
        if words.is_empty() || words.len() >= request.token_limit {
            return Ok(self::phrase_suggest::PhraseSuggestResponse::default());
        }
        let response = self.lexical.with_index_reader(|reader| {
            self::phrase_suggest::suggest(
                reader,
                &request,
                gram_size,
                &checker,
                &words,
                &readings,
                || interrupt.check_at(Site::SuggestToken),
            )
        })?;
        Ok(response.unwrap_or_default())
    }
}

/// Builder for constructing an [`Engine`] with custom configuration.
///
/// Use this when you need to specify a custom text analyzer or embedding
/// model. For simple cases with default settings (StandardAnalyzer, no
/// embedder), use [`Engine::new`] directly.
///
/// # Example
///
/// ```ignore
/// use std::sync::Arc;
///
/// let schema = Schema::builder()
///     .add_field("content", FieldOption::Text(TextOption::default()))
///     .add_field("content_vec", FieldOption::Flat(FlatOption { dimension: 384, ..Default::default() }))
///     .build();
///
/// let engine = Engine::builder(storage, schema)
///     .analyzer(Arc::new(StandardAnalyzer::default()))
///     .embedder(Arc::new(MyEmbedder))
///     .build()
///     .await?;
/// ```
pub struct EngineBuilder {
    storage: Arc<dyn Storage>,
    schema: Schema,
    analyzer: Option<Arc<dyn Analyzer>>,
    embedder: Option<Arc<dyn Embedder>>,
    runtime_analyzers: HashMap<String, Arc<dyn Analyzer>>,
    embedding_cache_capacity: Option<usize>,
    wal_sync_policy: WalSyncPolicy,
    commit_policy: CommitPolicy,
    query_limits: self::limits::QueryLimits,
    query_cache_limits: self::cache_limits::QueryCacheLimits,
    schema_persist_hook: Option<SchemaPersistHook>,
    /// The size limit of the buffered stored documents, for a test to reach.
    #[cfg(test)]
    max_pending_document_bytes: Option<usize>,
}

impl EngineBuilder {
    /// Create a new builder with the given storage and schema.
    pub fn new(storage: Arc<dyn Storage>, schema: Schema) -> Self {
        Self {
            storage,
            schema,
            analyzer: None,
            embedder: None,
            runtime_analyzers: HashMap::new(),
            embedding_cache_capacity: None,
            wal_sync_policy: WalSyncPolicy::default(),
            commit_policy: CommitPolicy::default(),
            query_limits: self::limits::QueryLimits::default(),
            query_cache_limits: self::cache_limits::QueryCacheLimits::default(),
            schema_persist_hook: None,
            #[cfg(test)]
            max_pending_document_bytes: None,
        }
    }

    /// Flush the buffered stored documents at `bytes`, during recovery too.
    #[cfg(test)]
    fn max_pending_document_bytes(mut self, bytes: usize) -> Self {
        self.max_pending_document_bytes = Some(bytes);
        self
    }

    /// Register a callback that persists the schema whenever
    /// [`Engine::add_field`], [`Engine::delete_field`],
    /// [`Engine::update_field`] or a put that adds a field under
    /// [`DynamicFieldPolicy::Dynamic`](schema::DynamicFieldPolicy::Dynamic)
    /// changes it (Issue #1078).
    ///
    /// Without this, callers are responsible for persisting the `Schema`
    /// those methods return (e.g. writing `schema.toml`) themselves, and
    /// forgetting to do so silently loses the change on the next restart.
    /// `laurus-cli` and `laurus-server` both set this to write
    /// `<index_dir>/schema.toml`.
    ///
    /// # Arguments
    ///
    /// * `hook` - Called with the updated schema after each such change. An
    ///   error from the hook is propagated to the caller, and a put then
    ///   fails before it writes its document (Issue #2065). The in-memory
    ///   schema has already been updated by that point, and this does not
    ///   roll back. As long as this engine lives, each put,
    ///   [`Engine::add_field`] and [`Engine::commit`] then calls the hook
    ///   again first. It goes on once the hook succeeds, and returns its
    ///   error without writing anything otherwise (Issue #2070): under the
    ///   schema saved before, the index would lose the changed field when it
    ///   is opened again, or not open. Deletes, searches and the commits of
    ///   the [`CommitPolicy`] go on meanwhile. So do
    ///   [`Engine::delete_field`] and [`Engine::update_field`], which save
    ///   the schema after their change, so a field that the hook does not
    ///   accept can be deleted. Only an `update_field` that may discard the
    ///   field's data has to save the schema before it, too.
    ///
    ///   The hook runs on the thread of the call, one call at a time. It must
    ///   not wait for a put, a commit or a schema change of this engine.
    pub fn persist_schema_with(mut self, hook: SchemaPersistHook) -> Self {
        self.schema_persist_hook = Some(hook);
        self
    }

    /// Set the analyzer for text fields.
    ///
    /// Both simple analyzers (e.g., [`StandardAnalyzer`]) and [`PerFieldAnalyzer`] are
    /// supported. When a `PerFieldAnalyzer` is passed, it is used directly (with `_id`
    /// automatically set to `KeywordAnalyzer` if not already configured).
    ///
    /// If not set, [`StandardAnalyzer`] is used as the default.
    pub fn analyzer(mut self, analyzer: Arc<dyn Analyzer>) -> Self {
        self.analyzer = Some(analyzer);
        self
    }

    /// Register a pre-constructed analyzer under a name, resolved at
    /// build time before built-in names and `schema.analyzers`.
    ///
    /// Useful when an analyzer cannot be expressed as a serializable
    /// [`crate::AnalyzerSpec`] — for example, a Japanese analyzer
    /// constructed from raw dictionary bytes loaded from OPFS in a
    /// browser WASM context. Schema text fields can refer to the
    /// runtime-registered analyzer by its `Named` form.
    ///
    /// # Arguments
    ///
    /// * `name` - The name used in `TextOption.analyzer` (e.g.
    ///   `"ja-ipadic"`).
    /// * `analyzer` - The pre-built analyzer instance.
    pub fn register_runtime_analyzer(
        mut self,
        name: impl Into<String>,
        analyzer: Arc<dyn Analyzer>,
    ) -> Self {
        self.runtime_analyzers.insert(name.into(), analyzer);
        self
    }

    /// Set the embedder for vector fields.
    ///
    /// Both simple embedders and [`PerFieldEmbedder`](crate::embedding::per_field::PerFieldEmbedder)
    /// are supported. When a `PerFieldEmbedder` is passed, each vector field will use
    /// the embedder registered for that field name, falling back to the default.
    ///
    /// The given embedder serves the vector fields in place of the ones
    /// declared in [`Schema::embedders`], but every vector field's `embedder`
    /// name must still be declared there: the persisted schema is also opened
    /// by front ends that do not pass this embedder, so [`Self::build`]
    /// rejects an undeclared name either way.
    ///
    /// If not set, the vector fields use the embedders that the schema
    /// declares, or none if it declares none.
    pub fn embedder(mut self, embedder: Arc<dyn Embedder>) -> Self {
        self.embedder = Some(embedder);
        self
    }

    /// Enable an LRU cache for query-time embeddings, holding up to
    /// `capacity` entries (Issue #678).
    ///
    /// When set, identical query payloads embedded by the same field /
    /// embedder are produced only once and reused on subsequent searches,
    /// avoiding repeated model inference (or network round trips for remote
    /// embedders). Disabled by default; `capacity = 0` is treated as
    /// disabled.
    ///
    /// The cache only affects query-time embedding in [`Engine::search`];
    /// document-ingestion embedding is unaffected.
    pub fn embedding_cache_capacity(mut self, capacity: usize) -> Self {
        self.embedding_cache_capacity = Some(capacity);
        self
    }

    /// Set the WAL durability policy (Issue #542).
    ///
    /// Defaults to [`WalSyncPolicy::PerRecord`], where every `add`/`delete`
    /// waits for an fsync of the WAL before returning, so a successful write can
    /// never be lost to a crash; writes that wait at the same time share one. Switch to [`WalSyncPolicy::Group`] to defer and batch the
    /// fsync — much higher ingest throughput at the cost of losing up to the
    /// last unsynced batch on a crash. [`Engine::commit`] is a hard durability
    /// barrier under both policies, and [`Engine::flush_wal`] forces a flush on
    /// demand.
    ///
    /// # Arguments
    ///
    /// * `policy` - The durability policy. Use
    ///   [`WalSyncPolicy::group_with_defaults`] for group commit with the
    ///   default batch thresholds.
    pub fn wal_sync_policy(mut self, policy: WalSyncPolicy) -> Self {
        self.wal_sync_policy = policy;
        self
    }

    /// Set the auto-commit policy (Issue #890).
    ///
    /// Defaults to [`CommitPolicy::Manual`] — the engine commits only when the
    /// caller invokes [`Engine::commit`]. Use [`CommitPolicy::EveryDocs`] to
    /// run the commit ladder automatically every `n` applied documents (across
    /// the singular and batch ingest APIs, and every `n` documents *within* a
    /// batch), or [`CommitPolicy::Interval`] to run it from a background timer
    /// at least every interval (native targets only). Orthogonal to
    /// [`Self::wal_sync_policy`]: an auto-commit works under any WAL sync
    /// policy because [`Engine::commit`] always begins with a WAL flush.
    ///
    /// # Arguments
    ///
    /// * `policy` - The auto-commit policy. `EveryDocs(0)` and
    ///   `Interval(Duration::ZERO)` disable auto-commit (equivalent to
    ///   `Manual`).
    pub fn commit_policy(mut self, policy: CommitPolicy) -> Self {
        self.commit_policy = policy;
        self
    }

    /// Set the limits on the shape of one search or suggest request (Issue
    /// #1965): the clauses of a query, how deep it nests, and the tokens of
    /// a suggest request's text. [`Engine::search`] and [`Engine::suggest`]
    /// refuse a request past them with [`LaurusError::InvalidArgument`]
    /// before any work starts. Defaults to [`QueryLimits::default`]:
    /// 1024 clauses, 30 levels and 1000 tokens, as in Lucene and
    /// Elasticsearch.
    ///
    /// [`QueryLimits::default`]: self::limits::QueryLimits::default
    ///
    /// # Arguments
    ///
    /// * `limits` - The limits.
    pub fn query_limits(mut self, limits: self::limits::QueryLimits) -> Self {
        self.query_limits = limits;
        self
    }

    /// Set the budgets of the caches that searches share (Issue #2105): the
    /// posting lists and statistics of the terms they looked up, and the
    /// documents their filters match. Defaults to
    /// [`QueryCacheLimits::default`]: 512 MiB and 128 MiB for the whole
    /// index.
    ///
    /// They hold for as long as the engine lives, whatever is committed and
    /// however the schema changes, and are not saved with the index.
    ///
    /// [`QueryCacheLimits::default`]: self::cache_limits::QueryCacheLimits::default
    ///
    /// # Arguments
    ///
    /// * `limits` - The budgets, in bytes. `0` turns a cache off.
    pub fn query_cache_limits(mut self, limits: self::cache_limits::QueryCacheLimits) -> Self {
        self.query_cache_limits = limits;
        self
    }

    /// Build the [`Engine`].
    ///
    /// Creates the lexical store, vector store, and document log (WAL),
    /// then runs WAL recovery to replay any uncommitted changes from a
    /// previous session.
    ///
    /// Drops from [`Schema::pending_reindex`] the names of fields the schema
    /// does not have. Before Issue #1548, [`Engine::delete_field`] left a
    /// deleted field's name there, so a `schema.toml` written then can hold
    /// one.
    ///
    /// After recovery, gives a field in `pending_reindex` without an id in
    /// [`Schema::pending_reindex_below`], as one written before Issue #1890,
    /// the next internal id, and removes each field whose documents that
    /// may have lost its data are gone. It saves the schema if that changed
    /// it, and logs a failure to save.
    ///
    /// Drops from [`Schema::default_fields`] the names of vector fields, with
    /// a warning: a lexical query cannot match them, and one there fails
    /// every lexical query with a bare term. Before Issue #1876,
    /// [`Engine::update_field`] left a field changed to a vector option
    /// there.
    ///
    /// # Errors
    ///
    /// Returns an error if storage initialization, index creation, WAL
    /// opening, or recovery replay fails, or if a vector field names an
    /// embedder that [`Schema::embedders`] does not declare. Returns
    /// [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument)
    /// if the schema gives a vector field another dimension or distance than
    /// its files were written with, or an index kind that does not read them
    /// (Issue #1547): HNSW, Flat and IVF read each other's, and MultiVector
    /// only its own (Issue #1579). Returns
    /// [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument)
    /// too if the schema gives a lexical field an option that differs from
    /// the one its segments were written with by a change
    /// [`Engine::update_field`] makes by rewriting them, one it classifies
    /// as other than [`FieldChangeKind::MetadataOnly`](schema::FieldChangeKind::MetadataOnly)
    /// (Issue #1873). An index without segments, a field the index has no
    /// record of, and an index written before the record are not checked.
    /// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument)
    /// as well if a field name in the schema, or one the segments record,
    /// holds `:` (Issue #2007); such an index has to be rebuilt from the
    /// source data.
    pub async fn build(mut self) -> Result<Engine> {
        // Acquire an exclusive lock on the root storage before doing
        // anything else (Issue #1086): a second `Engine` built over the
        // same storage -- another process, or another instance in this
        // one -- must fail fast here instead of silently racing this
        // one's writes. Must happen while `self.storage` is still the
        // bare root storage, before it's wrapped into the
        // lexical/vector/document `PrefixedStorage` namespaces below and
        // before it's moved into `DocumentLog::with_sync_policy` further
        // down.
        const LOCK_NAME: &str = "engine";
        let storage_lock = match self.storage.lock_manager() {
            Some(lock_manager) => match lock_manager.try_acquire_lock(LOCK_NAME)? {
                Some(lock) => Some(lock),
                None => {
                    return Err(crate::error::LaurusError::storage(format!(
                        "Index directory is already locked by another Engine \
                         instance (in this process or another process). If \
                         the previous session did not shut down cleanly, \
                         remove the stale `{LOCK_NAME}.lock` file under the \
                         storage directory manually, once you have \
                         confirmed no Engine is still using it."
                    )));
                }
            },
            None => None, // This storage backend doesn't support locking.
        };

        // `update_field` records only fields in the schema, so any other
        // name is one `delete_field` left behind before Issue #1548.
        self.schema
            .pending_reindex
            .retain(|name| self.schema.fields.contains_key(name));
        // An id outlives no name (Issue #1890).
        let pending = self.schema.pending_reindex.clone();
        self.schema
            .pending_reindex_below
            .retain(|name, _| pending.contains(name));

        // A bare term of a lexical query is searched in every default field,
        // and a lexical query that names a vector field fails (Issue #1635),
        // so a vector field there fails every such query. Before Issue #1876,
        // `update_field` left a field changed to a vector option there. A
        // name the schema does not have stays: a `Dynamic` put may add it.
        let vector_defaults: Vec<String> = self
            .schema
            .default_fields
            .iter()
            .filter(|name| {
                self.schema
                    .fields
                    .get(*name)
                    .is_some_and(|option| option.is_vector())
            })
            .cloned()
            .collect();
        if !vector_defaults.is_empty() {
            log::warn!(
                "the schema names vector field(s) {vector_defaults:?} in default_fields, \
                 where a lexical query cannot match them; they are dropped from it"
            );
            self.schema
                .default_fields
                .retain(|name| !vector_defaults.contains(name));
        }

        let (lexical_config, vector_config) = Engine::split_schema(
            &self.schema,
            self.analyzer,
            self.embedder,
            &self.runtime_analyzers,
            self.query_cache_limits,
        )
        .await?;

        // Loaded while `self.storage` is still the bare root storage
        // (Issue #1088): `commit_generation.json` lives here, alongside
        // `schema.toml`, not inside any of the lexical/vector/document
        // `PrefixedStorage` sub-namespaces below.
        let commit_generation = CommitGenerationTracker::load(self.storage.clone())?;

        let lexical_storage = Arc::new(PrefixedStorage::new("lexical", self.storage.clone()));
        let vector_storage = Arc::new(PrefixedStorage::new("vector", self.storage.clone()));
        let document_storage: Arc<dyn Storage> =
            Arc::new(PrefixedStorage::new("documents", self.storage.clone()));

        // The commit-able stores and counter are `Arc` so the background
        // `CommitTimer` (Issue #892) can share them as sub-parts without a
        // reference cycle back to the `Engine`.
        let lexical = Arc::new(LexicalStore::new(lexical_storage, lexical_config)?);
        // Before anything writes under the schema's options, as the vector
        // store checks its fields when it opens them (Issue #1547): a lexical
        // field whose option changed while the index was closed by a change
        // that rewrites its segments fails the open (Issue #1873).
        if let Some(recorded) = lexical.recorded_field_options() {
            schema::check_lexical_field_records(&self.schema, &recorded)?;
        }
        let vector = Arc::new(VectorStore::new(vector_storage, vector_config)?);
        let docs_since_commit = Arc::new(AtomicU64::new(0));
        let applied = Arc::new(AppliedSeqs::default());
        let write_stop = Arc::new(WriteStop::default());

        let log = Arc::new(DocumentLog::with_sync_policy(
            self.storage,
            "engine.wal",
            document_storage,
            self.wal_sync_policy,
        )?);
        #[cfg(test)]
        if let Some(bytes) = self.max_pending_document_bytes {
            log.set_max_pending_document_bytes(bytes);
        }

        let embedding_cache = self
            .embedding_cache_capacity
            .and_then(NonZeroUsize::new)
            .map(|cap| Arc::new(EmbeddingCache::new(cap)));

        // Start the periodic WAL flush timer when the policy is a group commit
        // with a non-zero interval (`flush_interval` reports a zero one as
        // none, Issue #1504). Native only; on wasm32 the interval is ignored.
        #[cfg(not(target_arch = "wasm32"))]
        let wal_flush_timer = match self.wal_sync_policy.flush_interval() {
            Some(interval) => Some(WalFlushTimer::spawn(Arc::clone(&log), interval)?),
            None => None,
        };

        // Only the commit timer below needs `engine` mutable, and it does not
        // exist on wasm32.
        #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
        let mut engine = Engine {
            schema: RwLock::new(self.schema),
            lexical,
            vector,
            log,
            runtime_analyzers: self.runtime_analyzers,
            embedding_cache,
            dsl_vector_patterns: parking_lot::Mutex::new(None),
            commit_policy: self.commit_policy,
            query_limits: self.query_limits,
            query_cache_limits: self.query_cache_limits,
            docs_since_commit,
            applied,
            id_locks: Arc::new(
                (0..ID_LOCK_SHARDS)
                    .map(|_| tokio::sync::Mutex::new(()))
                    .collect(),
            ),
            batch_turns: Default::default(),
            schema_change_lock: tokio::sync::RwLock::new(0),
            write_stop,
            #[cfg(not(target_arch = "wasm32"))]
            _wal_flush_timer: wal_flush_timer,
            #[cfg(not(target_arch = "wasm32"))]
            _commit_timer: None,
            schema_persist_hook: self.schema_persist_hook,
            schema_save_lock: parking_lot::Mutex::new(()),
            schema_unsaved: std::sync::atomic::AtomicBool::new(false),
            _storage_lock: storage_lock,
            commit_generation,
            #[cfg(test)]
            missing_document_warnings: std::sync::atomic::AtomicUsize::new(0),
        };

        if let Err(e) = engine.recover().await {
            // The replay may have applied part of the WAL already (Issue
            // #630). Without this, dropping the engine would commit that
            // part; the WAL still holds every record, for the next open.
            engine.lexical.abandon_writer();
            return Err(e);
        }
        engine.settle_pending_reindex_on_open();

        // Start the auto-commit timer for `CommitPolicy::Interval` only now
        // that recovery is done (Issue #1502). A tick during recovery would
        // run the commit ladder against a WAL that is not replayed yet: on
        // an index no commit has checkpointed, `last_seq()` and the
        // watermark are both still 0 before the replay, so
        // `truncate_retaining_after` takes its fast path and empties the WAL
        // a crash left behind before it is read. `recover` also sets the
        // commit generation's baseline, which a tick must not see unset.
        // `Interval(Duration::ZERO)` starts no timer (Issue #1504): it means
        // no auto-commit, and a zero `recv_timeout` never waits, so the
        // ladder would run back to back. Native only; on wasm32 `Interval` is
        // a no-op (no background threads).
        #[cfg(not(target_arch = "wasm32"))]
        if let CommitPolicy::Interval(interval) = engine.commit_policy
            && !interval.is_zero()
        {
            engine._commit_timer = Some(CommitTimer::spawn(
                CommitParts {
                    lexical: Arc::clone(&engine.lexical),
                    vector: Arc::clone(&engine.vector),
                    log: Arc::clone(&engine.log),
                    docs_since_commit: Arc::clone(&engine.docs_since_commit),
                    applied: Arc::clone(&engine.applied),
                    commit_generation: engine.commit_generation.clone(),
                    write_stop: Arc::clone(&engine.write_stop),
                },
                interval,
            )?);
        }

        Ok(engine)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding::per_field::PerFieldEmbedder;
    use crate::embedding::precomputed::PrecomputedEmbedder;
    use crate::storage::memory::MemoryStorage;
    use crate::vector::index::segment::segmented_core::test_hooks::small_buffer;
    use std::collections::BTreeSet;

    /// Issue #1456: ties (identical fused score) must be ordered by
    /// ascending doc id, like the vector store's multi-query path and the
    /// late-interaction rescore. Before the fix, ties kept the `HashMap`'s
    /// iteration order, which is unrelated to doc id. Every lexical hit
    /// gets the same raw score, so `WeightedSum`'s min-max normalization
    /// collapses them all to a guaranteed tie regardless of score magnitude.
    #[test]
    fn fuse_scores_breaks_ties_by_ascending_doc_id() {
        use crate::lexical::query::SearchHit;
        use crate::vector::store::response::VectorHit;

        let doc_ids: Vec<u64> = vec![17, 3, 42, 9, 25, 1, 38, 12, 30, 6];
        let lexical_hits: Vec<SearchHit> = doc_ids
            .iter()
            .map(|&doc_id| SearchHit {
                doc_id,
                score: 1.0,
                distance: None,
                document: None,
            })
            .collect();

        let fused = fuse_scores(
            lexical_hits,
            Vec::<VectorHit>::new(),
            FusionAlgorithm::WeightedSum {
                lexical_weight: 1.0,
                vector_weight: 0.0,
            },
            search::HybridMode::Union,
        );

        let mut expected: Vec<u64> = doc_ids;
        expected.sort_unstable();
        let actual: Vec<u64> = fused.iter().map(|&(doc_id, _)| doc_id).collect();
        assert_eq!(actual, expected);
    }

    /// Issue #2081: vector hits whose scores are all equal keep the order
    /// the store ranked them in, by distance, in a `WeightedSum`, before the
    /// documents that only the lexical search found. RRF gives them
    /// different scores, and its own ties stay ordered by doc id.
    #[test]
    fn fuse_scores_breaks_weighted_ties_by_the_vector_order() {
        use crate::lexical::query::SearchHit;
        use crate::vector::store::response::VectorHit;

        let fused = |lexical: &[u64], vector: &[u64], fusion| -> Vec<u64> {
            let lexical = lexical
                .iter()
                .map(|&doc_id| SearchHit {
                    doc_id,
                    score: 2.0,
                    distance: None,
                    document: None,
                })
                .collect();
            let vector = vector
                .iter()
                .map(|&doc_id| VectorHit {
                    doc_id,
                    score: 0.0,
                    field_hits: vec![],
                })
                .collect();
            fuse_scores(lexical, vector, fusion, search::HybridMode::Union)
                .into_iter()
                .map(|(doc_id, _)| doc_id)
                .collect()
        };
        let weighted = FusionAlgorithm::WeightedSum {
            lexical_weight: 0.5,
            vector_weight: 0.5,
        };
        // 7 is in both lists; the others tie at 0.5.
        assert_eq!(
            fused(&[2, 1, 7], &[9, 7, 8, 3], weighted),
            [7, 9, 8, 3, 1, 2]
        );
        // The first of each list ties, and so does the second.
        let rrf = FusionAlgorithm::RRF { k: 60.0 };
        assert_eq!(fused(&[2, 1], &[9, 0], rrf), [2, 9, 0, 1]);
    }

    /// Issue #1342: every `VectorSearchOptions` field reaches the vector
    /// search parameters; `fields` and `overfetch` used to be hard-coded.
    #[tokio::test]
    async fn build_vector_request_forwards_every_vector_option() {
        use crate::vector::store::request::{FieldSelector, VectorScoreMode};

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let engine = Engine::builder(storage, Schema::new())
            .build()
            .await
            .unwrap();
        let opts = search::VectorSearchOptions {
            score_mode: VectorScoreMode::MaxSim,
            min_score: 0.5,
            rerank_factor: Some(3),
            ef_search: Some(64),
            fields: Some(vec![FieldSelector::Exact("a".to_string())]),
            overfetch: 4.0,
        };

        let request =
            engine.build_vector_request(search::VectorSearchQuery::Vectors(Vec::new()), &opts, 7);

        let params = &request.params;
        assert!(matches!(params.score_mode, VectorScoreMode::MaxSim));
        assert_eq!(params.min_score, 0.5);
        assert_eq!(params.rerank_factor, Some(3));
        assert_eq!(params.ef_search, Some(64));
        assert!(
            matches!(params.fields.as_deref(), Some([FieldSelector::Exact(f)]) if f == "a"),
            "{:?}",
            params.fields
        );
        assert_eq!(params.overfetch, 4.0);
        assert_eq!(params.limit, 7);
    }

    /// Issue #1086: a second `Engine` built over the same storage (the
    /// realistic in-process analogue of two processes opening the same
    /// index directory) must be rejected, not silently allowed to race
    /// the first one's writes.
    #[tokio::test]
    async fn build_rejects_a_second_engine_over_the_same_storage() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));

        let _first = Engine::builder(storage.clone(), Schema::new())
            .build()
            .await
            .unwrap();

        let second = Engine::builder(storage, Schema::new()).build().await;
        assert!(
            second.is_err(),
            "a second Engine over the same storage must be rejected while the first is alive"
        );
    }

    /// Issue #1253: adding the field name must not turn a server-side
    /// analyzer failure into a caller error, or the reverse.
    #[test]
    fn analyzer_resolution_error_keeps_the_variant() {
        use crate::error::LaurusError;

        let caller = LaurusError::invalid_argument("Unknown analyzer 'nope'");
        match analyzer_resolution_error("body", caller) {
            LaurusError::InvalidArgument(msg) => assert_eq!(
                msg,
                "Failed to resolve analyzer for field 'body': Unknown analyzer 'nope'"
            ),
            other => panic!("expected InvalidArgument, got {other:?}"),
        }

        let server = LaurusError::analysis("failed to load dictionary");
        match analyzer_resolution_error("body", server) {
            LaurusError::Analysis(msg) => assert_eq!(
                msg,
                "Failed to resolve analyzer for field 'body': failed to load dictionary"
            ),
            other => panic!("expected Analysis, got {other:?}"),
        }
    }

    /// Issue #1253: an unknown analyzer name is the caller's mistake.
    #[tokio::test]
    async fn add_field_with_an_unknown_analyzer_is_a_caller_error() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let engine = Engine::builder(storage, Schema::new())
            .build()
            .await
            .unwrap();

        let option = schema::FieldOption::Text(
            crate::lexical::core::field::TextOption::default().analyzer("no_such_analyzer"),
        );
        let err = engine.add_field("body", option).await.unwrap_err();
        assert!(
            matches!(
                &err,
                crate::error::LaurusError::InvalidArgument(m)
                    if m.contains("'body'") && m.contains("no_such_analyzer")
            ),
            "unexpected error: {err:?}"
        );
    }

    /// A 4-dimensional HNSW field option that names `embedder`.
    fn hnsw_naming(embedder: &str) -> schema::FieldOption {
        let mut option = crate::vector::core::field::HnswOption::default().dimension(4);
        option.embedder = Some(embedder.to_string());
        schema::FieldOption::Hnsw(option)
    }

    fn assert_undeclared_embedder(err: &crate::error::LaurusError, field: &str, embedder: &str) {
        let expected = format!("Unknown embedder '{embedder}' for field '{field}'");
        assert!(
            matches!(err, crate::error::LaurusError::InvalidArgument(m) if m.contains(&expected)),
            "unexpected error: {err:?}"
        );
    }

    /// Issue #1309: build rejects an undeclared embedder name whether or
    /// not the schema declares other embedders, and also when an explicit
    /// embedder is passed.
    #[tokio::test]
    async fn build_rejects_an_undeclared_embedder_name() {
        use crate::engine::schema::embedder::EmbedderDefinition;

        let with_other_embedders = Schema::builder()
            .add_embedder("pre", EmbedderDefinition::Precomputed)
            .add_field("vec", hnsw_naming("missing"))
            .build();
        let without_embedders = Schema::builder()
            .add_field("vec", hnsw_naming("missing"))
            .build();
        let explicit: Arc<dyn Embedder> = Arc::new(PrecomputedEmbedder::new());

        let cases = [
            ("other embedders declared", with_other_embedders, None),
            ("no embedder declared", without_embedders.clone(), None),
            ("explicit embedder", without_embedders, Some(explicit)),
        ];
        for (case, schema, embedder) in cases {
            let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
            let mut builder = Engine::builder(storage, schema);
            if let Some(embedder) = embedder {
                builder = builder.embedder(embedder);
            }
            let err = builder
                .build()
                .await
                .err()
                .unwrap_or_else(|| panic!("{case}: build must fail"));
            assert_undeclared_embedder(&err, "vec", "missing");
        }
    }

    /// Issue #1309: `add_field` rejects an undeclared embedder name before
    /// touching the vector store or the schema. It used to fall back to no
    /// embedder and persist the name, and when the schema declared other
    /// embedders the next build then rejected it, leaving the index
    /// unopenable.
    #[tokio::test]
    async fn add_field_rejects_an_undeclared_embedder_name() {
        use crate::engine::schema::embedder::EmbedderDefinition;

        let schemas = [
            ("no embedder declared", Schema::new()),
            (
                "other embedders declared",
                Schema::builder()
                    .add_embedder("pre", EmbedderDefinition::Precomputed)
                    .build(),
            ),
        ];
        for (case, schema) in schemas {
            let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
            let persisted = Arc::new(AtomicU64::new(0));
            let persisted_clone = Arc::clone(&persisted);
            let engine = Engine::builder(storage.clone(), schema)
                .persist_schema_with(Arc::new(move |_: &Schema| {
                    persisted_clone.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }))
                .build()
                .await
                .unwrap();

            let err = engine
                .add_field("vec", hnsw_naming("missing"))
                .await
                .unwrap_err();
            assert_undeclared_embedder(&err, "vec", "missing");
            assert!(
                !engine.schema().fields.contains_key("vec"),
                "{case}: the schema must not gain the field"
            );
            assert_eq!(
                persisted.load(Ordering::SeqCst),
                0,
                "{case}: nothing must be persisted"
            );

            // The vector store has no half-registered field either.
            engine
                .add_field(
                    "vec",
                    schema::FieldOption::Hnsw(
                        crate::vector::core::field::HnswOption::default().dimension(4),
                    ),
                )
                .await
                .unwrap_or_else(|e| panic!("{case}: re-adding the field failed: {e:?}"));

            let schema = engine.schema();
            drop(engine);
            Engine::builder(storage, schema)
                .build()
                .await
                .unwrap_or_else(|e| panic!("{case}: reopening failed: {e:?}"));
        }
    }

    #[tokio::test]
    async fn add_field_accepts_a_declared_embedder_name() {
        use crate::engine::schema::embedder::EmbedderDefinition;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_embedder("pre", EmbedderDefinition::Precomputed)
            .build();
        let engine = Engine::builder(storage.clone(), schema)
            .build()
            .await
            .unwrap();

        let updated = engine.add_field("vec", hnsw_naming("pre")).await.unwrap();
        assert_eq!(updated.fields["vec"].embedder_name(), Some("pre"));

        drop(engine);
        Engine::builder(storage, updated)
            .build()
            .await
            .unwrap_or_else(|e| panic!("reopening failed: {e:?}"));
    }

    /// Issue #1527: a Reindex makes the WAL durable before it rebuilds, as
    /// the commit ladder does before the stores commit. Under `Group` with
    /// neither threshold reachable and no timer, a delete's record stays
    /// unsynced until then, for a vector and for a lexical Reindex.
    #[tokio::test]
    async fn update_field_reindex_flushes_the_wal_first() {
        use crate::data::DataValue;
        use crate::lexical::core::field::TextOption;
        use crate::vector::core::field::FlatOption;
        use crate::vector::core::quantization::QuantizationMethod;

        let flat = |quantizer| {
            schema::FieldOption::Flat(FlatOption {
                dimension: 2,
                quantizer,
                ..FlatOption::default()
            })
        };
        let text = |term_vectors| {
            schema::FieldOption::Text(TextOption::default().term_vectors(term_vectors))
        };
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field("title", text(false))
            .add_field("vec", flat(QuantizationMethod::Scalar8Bit))
            .build();
        let engine = Engine::builder(storage, schema)
            .wal_sync_policy(WalSyncPolicy::Group {
                max_records: usize::MAX,
                max_bytes: usize::MAX,
                max_interval: None,
            })
            .build()
            .await
            .unwrap();
        let reindex = UpdateFieldOptions {
            reindex: true,
            ..Default::default()
        };

        let mut unsynced = Vec::new();
        for (field, option) in [
            ("vec", flat(QuantizationMethod::Float16)),
            ("title", text(true)),
        ] {
            let doc = Document::builder()
                .add_text("title", "a")
                .add_field("vec", DataValue::Vector(vec![1.0, 0.5]))
                .build();
            engine.put_document("doc", doc).await.unwrap();
            engine.commit().await.unwrap();
            engine.delete_documents("doc").await.unwrap();
            assert!(engine.log.wal_is_dirty(), "{field}: the delete is unsynced");

            let outcome = engine.update_field(field, option, reindex).await.unwrap();
            assert_eq!(
                outcome.classification,
                schema::FieldChangeKind::Reindex,
                "{field}"
            );
            if engine.log.wal_is_dirty() {
                unsynced.push(field);
            }
        }
        assert!(
            unsynced.is_empty(),
            "the WAL is unsynced after these Reindexes: {unsynced:?}"
        );
    }

    /// An engine over a fresh in-memory storage with [`title_schema`]`(&["vec"])`
    /// under `policy`, whose WAL syncs only on a flush: `Group` with neither
    /// threshold reachable and no timer (Issue #1537).
    async fn unsynced_wal_engine(policy: schema::DynamicFieldPolicy) -> Engine {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let mut schema = title_schema(&["vec"]);
        schema.dynamic_field_policy = policy;
        Engine::builder(storage, schema)
            .wal_sync_policy(WalSyncPolicy::Group {
                max_records: usize::MAX,
                max_bytes: usize::MAX,
                max_interval: None,
            })
            .build()
            .await
            .unwrap()
    }

    /// Issue #1537: `add_field` and `delete_field` make the WAL durable
    /// before the stores commit their cached writers, as the commit ladder
    /// does. Each case leaves a put's record unsynced first. Adding a vector
    /// field already committed first (Issue #1535). A metadata-only change
    /// of a lexical field commits the lexical writer too (Issue #1494).
    #[tokio::test]
    async fn add_field_and_delete_field_flush_the_wal_first() {
        use crate::lexical::core::field::TextOption;
        use crate::vector::core::field::FlatOption;

        let mut unsynced = Vec::new();
        for case in [
            "add a lexical field",
            "add a vector field",
            "delete a lexical field",
            "delete a vector field",
            "change a lexical field's metadata",
        ] {
            let engine = unsynced_wal_engine(schema::DynamicFieldPolicy::Strict).await;
            engine
                .put_document("doc", vector_doc("alpha", "vec", [1.0, 0.0, 0.0]))
                .await
                .unwrap();
            assert!(engine.log.wal_is_dirty(), "{case}: the put is unsynced");

            match case {
                "add a lexical field" => engine
                    .add_field("body", schema::FieldOption::Text(TextOption::default()))
                    .await
                    .unwrap(),
                "add a vector field" => engine
                    .add_field(
                        "vec2",
                        schema::FieldOption::Flat(FlatOption::default().dimension(3)),
                    )
                    .await
                    .unwrap(),
                "delete a lexical field" => engine.delete_field("title").await.unwrap(),
                "delete a vector field" => engine.delete_field("vec").await.unwrap(),
                "change a lexical field's metadata" => {
                    let outcome = engine
                        .update_field(
                            "title",
                            schema::FieldOption::Text(TextOption::default().indexed(false)),
                            UpdateFieldOptions::default(),
                        )
                        .await
                        .unwrap();
                    assert_eq!(
                        outcome.classification,
                        schema::FieldChangeKind::MetadataOnly,
                        "{case}"
                    );
                    outcome.schema
                }
                _ => unreachable!(),
            };
            if engine.log.wal_is_dirty() {
                unsynced.push(case);
            }
        }
        assert!(
            unsynced.is_empty(),
            "the WAL is unsynced after these schema changes: {unsynced:?}"
        );
    }

    /// Issue #1537: a `DynamicFieldPolicy::Dynamic` put that adds an
    /// undeclared field makes the WAL durable before the field's
    /// registration commits the lexical writer, which holds the earlier
    /// put. The put's own record is appended afterwards and stays unsynced,
    /// as the policy allows.
    #[tokio::test]
    async fn a_dynamic_put_syncs_the_wal_before_it_adds_a_field() {
        let engine = unsynced_wal_engine(schema::DynamicFieldPolicy::Dynamic).await;
        engine
            .put_document("first", title_doc("alpha"))
            .await
            .unwrap();
        assert_eq!(engine.log.wal_sync_count(), 0, "the first put is unsynced");

        let second = Document::builder()
            .add_text("title", "beta")
            .add_text("body", "undeclared")
            .build();
        engine.put_document("second", second).await.unwrap();
        assert!(engine.schema().fields.contains_key("body"));
        assert_eq!(
            engine.log.wal_sync_count(),
            1,
            "adding the field must sync the first put's record"
        );
    }

    /// Issue #1309: `update_field` rejects an undeclared embedder name,
    /// also in a dry run, and leaves the field as it was. It used to fall
    /// back to no embedder and persist the name.
    #[tokio::test]
    async fn update_field_rejects_an_undeclared_embedder_name() {
        use crate::engine::schema::embedder::EmbedderDefinition;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_embedder("pre", EmbedderDefinition::Precomputed)
            .add_field("vec", hnsw_naming("pre"))
            .build();
        let persisted = Arc::new(AtomicU64::new(0));
        let persisted_clone = Arc::clone(&persisted);
        let engine = Engine::builder(storage, schema)
            .persist_schema_with(Arc::new(move |_: &Schema| {
                persisted_clone.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }))
            .build()
            .await
            .unwrap();

        let dry_run = UpdateFieldOptions {
            dry_run: true,
            ..Default::default()
        };
        let reindex = UpdateFieldOptions {
            reindex: true,
            ..Default::default()
        };
        for opts in [dry_run, reindex] {
            let err = engine
                .update_field("vec", hnsw_naming("missing"), opts)
                .await
                .err()
                .unwrap_or_else(|| panic!("{opts:?}: update_field must fail"));
            assert_undeclared_embedder(&err, "vec", "missing");
            assert_eq!(
                engine.schema().fields["vec"].embedder_name(),
                Some("pre"),
                "{opts:?}: the field must keep its embedder"
            );
        }
        assert_eq!(persisted.load(Ordering::SeqCst), 0);
    }

    /// A 2-dimensional multi-vector field option that names `embedder`.
    fn multi_vector_naming(embedder: &str) -> schema::FieldOption {
        schema::FieldOption::MultiVector(
            crate::vector::core::field::MultiVectorOption::new(2).embedder(embedder),
        )
    }

    fn assert_invalid_containing(err: &crate::error::LaurusError, expected: &str) {
        assert!(
            matches!(err, crate::error::LaurusError::InvalidArgument(m) if m.contains(expected)),
            "expected InvalidArgument containing {expected:?}, got {err:?}"
        );
    }

    /// Issue #1349: build, `add_field` and `update_field` reject an
    /// embedder whose output does not fit the field. The check runs on the
    /// definition, before any embedder is built, so no model is downloaded.
    #[tokio::test]
    async fn embedder_output_must_fit_the_field() {
        use crate::engine::schema::embedder::EmbedderDefinition;

        let colbert = EmbedderDefinition::CandleColbert {
            model: "colbert-ir/colbertv2.0".to_string(),
            revision: None,
            query_maxlen: None,
            doc_maxlen: None,
        };
        let bert = EmbedderDefinition::CandleBert {
            model: "sentence-transformers/all-MiniLM-L6-v2".to_string(),
        };

        let cases = [
            (
                Schema::builder()
                    .add_embedder("colbert", colbert.clone())
                    .add_field("vec", hnsw_naming("colbert"))
                    .build(),
                "produces token vectors",
            ),
            (
                Schema::builder()
                    .add_embedder("bert", bert.clone())
                    .add_field("tokens", multi_vector_naming("bert"))
                    .build(),
                "needs token vectors",
            ),
        ];
        for (schema, expected) in cases {
            let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
            let err = Engine::builder(storage, schema)
                .build()
                .await
                .err()
                .unwrap();
            assert_invalid_containing(&err, expected);
        }

        // A precomputed embedder fits a multi-vector field.
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_embedder("colbert", colbert)
            .add_embedder("bert", bert)
            .add_embedder("pre", EmbedderDefinition::Precomputed)
            .add_field("tokens", multi_vector_naming("pre"))
            .build();
        let engine = Engine::builder(storage, schema).build().await.unwrap();

        let err = engine
            .add_field("vec", hnsw_naming("colbert"))
            .await
            .unwrap_err();
        assert_invalid_containing(&err, "produces token vectors");
        let err = engine
            .add_field("more", multi_vector_naming("bert"))
            .await
            .unwrap_err();
        assert_invalid_containing(&err, "needs token vectors");
        let dry_run = UpdateFieldOptions {
            dry_run: true,
            ..Default::default()
        };
        let err = engine
            .update_field("tokens", multi_vector_naming("bert"), dry_run)
            .await
            .unwrap_err();
        assert_invalid_containing(&err, "needs token vectors");
        assert_eq!(
            engine.schema().fields["tokens"].embedder_name(),
            Some("pre")
        );
    }

    /// Embedder producing `tokens`-dimensional token vectors, or plain
    /// 2-d vectors when `tokens` is `None`.
    #[derive(Debug)]
    struct ShapeEmbedder {
        tokens: Option<usize>,
    }

    #[async_trait::async_trait]
    impl crate::embedding::embedder::TokenEmbedder for ShapeEmbedder {
        async fn embed_tokens(
            &self,
            inputs: &[crate::embedding::embedder::EmbedInput<'_>],
            _role: crate::embedding::embedder::EmbedRole,
        ) -> Result<Vec<Vec<crate::vector::core::vector::Vector>>> {
            let dim = self.tokens.unwrap_or(2);
            Ok(inputs
                .iter()
                .map(|_| vec![crate::vector::core::vector::Vector::new(vec![1.0; dim])])
                .collect())
        }

        fn token_dimension(&self) -> usize {
            self.tokens.unwrap_or(2)
        }
    }

    #[async_trait::async_trait]
    impl Embedder for ShapeEmbedder {
        async fn embed(
            &self,
            _input: &crate::embedding::embedder::EmbedInput<'_>,
        ) -> Result<crate::vector::core::vector::Vector> {
            Ok(crate::vector::core::vector::Vector::new(vec![1.0; 2]))
        }

        fn supported_input_types(&self) -> Vec<crate::embedding::embedder::EmbedInputType> {
            vec![crate::embedding::embedder::EmbedInputType::Text]
        }

        fn name(&self) -> &str {
            "shape"
        }

        fn as_token_embedder(&self) -> Option<&dyn crate::embedding::embedder::TokenEmbedder> {
            self.tokens
                .map(|_| self as &dyn crate::embedding::embedder::TokenEmbedder)
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// Issue #1349: an explicit `PerFieldEmbedder` must route a
    /// multi-vector field to a token embedder of the field's dimension (or
    /// to a precomputed embedder); the default embedder is not checked.
    #[tokio::test]
    async fn build_checks_the_embedder_routed_to_a_multi_vector_field() {
        let schema = Schema::builder()
            .add_field(
                "tokens",
                schema::FieldOption::MultiVector(
                    crate::vector::core::field::MultiVectorOption::new(2),
                ),
            )
            .build();
        let cases: [(&str, Arc<dyn Embedder>, Option<&str>); 4] = [
            (
                "single-vector",
                Arc::new(ShapeEmbedder { tokens: None }),
                Some("instead of token vectors"),
            ),
            (
                "wrong dimension",
                Arc::new(ShapeEmbedder { tokens: Some(3) }),
                Some("3-dimensional"),
            ),
            (
                "matching",
                Arc::new(ShapeEmbedder { tokens: Some(2) }),
                None,
            ),
            ("precomputed", Arc::new(PrecomputedEmbedder::new()), None),
        ];
        for (case, routed, expected) in cases {
            let per_field = PerFieldEmbedder::new(Arc::new(ShapeEmbedder { tokens: None }));
            per_field.add_embedder("tokens", routed);
            let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
            let result = Engine::builder(storage, schema.clone())
                .embedder(Arc::new(per_field))
                .build()
                .await;
            match expected {
                Some(expected) => assert_invalid_containing(&result.err().unwrap(), expected),
                None => assert!(result.is_ok(), "{case}: {:?}", result.err()),
            }
        }
    }

    /// Companion to the above: once the first `Engine` is dropped, its
    /// lock releases automatically (Issue #1086's `Drop for
    /// FileLockWrapper`/`MemoryLockWrapper`), so a fresh `Engine` build
    /// over the same storage -- e.g. a CLI's `open_index` called again in
    /// a later, separate call -- succeeds.
    #[tokio::test]
    async fn build_succeeds_again_after_the_first_engine_is_dropped() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));

        let first = Engine::builder(storage.clone(), Schema::new())
            .build()
            .await
            .unwrap();
        drop(first);

        let second = Engine::builder(storage, Schema::new()).build().await;
        assert!(
            second.is_ok(),
            "a fresh Engine build must succeed once the previous one's lock is released"
        );
    }

    /// Issue #1088: `commit_generation` must advance by exactly 1 on a
    /// commit that actually applied a document, and must NOT advance on a
    /// commit that had nothing new to apply -- the scenario a
    /// `CommitPolicy::Interval` idle tick produces, since it runs the same
    /// ladder unconditionally on a timer.
    #[tokio::test]
    async fn commit_generation_advances_only_when_something_was_applied() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .build();
        let engine = Engine::builder(storage, schema).build().await.unwrap();

        assert_eq!(engine.stats().unwrap().commit_generation, 0);

        engine
            .add_document(
                "doc1",
                Document::builder().add_text("title", "hello").build(),
            )
            .await
            .unwrap();
        engine.commit().await.unwrap();
        assert_eq!(
            engine.stats().unwrap().commit_generation,
            1,
            "a commit that applied a document must advance the generation"
        );

        // No documents pending -- mirrors an idle CommitPolicy::Interval
        // tick. Must be a complete no-op for the generation, called twice
        // to also confirm it doesn't creep up from repeated no-op commits.
        engine.commit().await.unwrap();
        engine.commit().await.unwrap();
        assert_eq!(
            engine.stats().unwrap().commit_generation,
            1,
            "a commit with nothing new to apply must not advance the generation"
        );

        engine
            .add_document(
                "doc2",
                Document::builder().add_text("title", "world").build(),
            )
            .await
            .unwrap();
        engine.commit().await.unwrap();
        assert_eq!(
            engine.stats().unwrap().commit_generation,
            2,
            "a second commit that applied a document must advance the generation again"
        );
    }

    /// Issue #1088: the commit generation must be readable by a fresh
    /// `Engine` built over the same storage -- e.g. a separate process
    /// reopening the same index directory -- not just reflect an
    /// in-memory counter reset to 0 on every build.
    #[tokio::test]
    async fn commit_generation_persists_across_engine_rebuild() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .build();

        {
            let engine = Engine::builder(storage.clone(), schema.clone())
                .build()
                .await
                .unwrap();
            engine
                .add_document(
                    "doc1",
                    Document::builder().add_text("title", "hello").build(),
                )
                .await
                .unwrap();
            engine.commit().await.unwrap();
            assert_eq!(engine.stats().unwrap().commit_generation, 1);
            // Dropped here, releasing the storage lock (Issue #1086).
        }

        let reopened = Engine::builder(storage, schema).build().await.unwrap();
        assert_eq!(
            reopened.stats().unwrap().commit_generation,
            1,
            "a fresh Engine over the same storage must see the persisted generation"
        );
    }

    /// The commit a [`GenerationRenameHook`] starts, and its outcome once it
    /// ends.
    type SecondCommit = Arc<parking_lot::Mutex<Option<std::thread::JoinHandle<Result<()>>>>>;

    /// A storage that runs a closure at the first rename of the staging file
    /// of [`COMMIT_GENERATION_FILE`], between the write of that file and its
    /// rename, and passes every call through (Issue #1961). While
    /// `fail_next_sync` is set, the next `sync` fails and clears it, which
    /// a closure arms to fail the sync after the rename (Issue #1963).
    struct GenerationRenameHook {
        inner: Arc<dyn Storage>,
        hook: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>,
        fail_next_sync: Arc<std::sync::atomic::AtomicBool>,
    }

    impl std::fmt::Debug for GenerationRenameHook {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("GenerationRenameHook")
                .field("inner", &self.inner)
                .finish_non_exhaustive()
        }
    }

    impl Storage for GenerationRenameHook {
        fn loading_mode(&self) -> crate::storage::LoadingMode {
            self.inner.loading_mode()
        }
        fn open_input(&self, name: &str) -> Result<Box<dyn crate::storage::StorageInput>> {
            self.inner.open_input(name)
        }
        fn create_output(&self, name: &str) -> Result<Box<dyn crate::storage::StorageOutput>> {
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
        fn try_file_exists(&self, name: &str) -> Result<bool> {
            self.inner.try_file_exists(name)
        }
        fn delete_file(&self, name: &str) -> Result<()> {
            self.inner.delete_file(name)
        }
        fn list_files(&self) -> Result<Vec<String>> {
            self.inner.list_files()
        }
        fn list_files_with_prefix(&self, prefix: &str) -> Result<Vec<String>> {
            self.inner.list_files_with_prefix(prefix)
        }
        fn file_size(&self, name: &str) -> Result<u64> {
            self.inner.file_size(name)
        }
        fn metadata(&self, name: &str) -> Result<crate::storage::FileMetadata> {
            self.inner.metadata(name)
        }
        fn rename_file(&self, old_name: &str, new_name: &str) -> Result<()> {
            if old_name == crate::storage::manifest::staging_file_name(COMMIT_GENERATION_FILE) {
                let hook = self.hook.lock().take();
                if let Some(hook) = hook {
                    hook();
                }
            }
            self.inner.rename_file(old_name, new_name)
        }
        fn create_temp_output(
            &self,
            prefix: &str,
        ) -> Result<(String, Box<dyn crate::storage::StorageOutput>)> {
            self.inner.create_temp_output(prefix)
        }
        fn sync(&self) -> Result<()> {
            if self.fail_next_sync.swap(false, Ordering::SeqCst) {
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

    /// Two commits at once over `inner`: the second starts on a thread of
    /// its own while the first saves `commit_generation.json`, between its
    /// write of the staging file and its rename, and the first waits up to a
    /// second for the second to end. `Err` lists what went wrong.
    async fn two_commits_at_once(inner: Arc<dyn Storage>) -> std::result::Result<(), String> {
        let hooked = Arc::new(GenerationRenameHook {
            inner: Arc::clone(&inner),
            hook: parking_lot::Mutex::new(None),
            fail_next_sync: Arc::default(),
        });
        let schema = Schema::builder()
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .build();
        let storage: Arc<dyn Storage> = hooked.clone();
        let engine = Arc::new(Engine::builder(storage, schema).build().await.unwrap());
        engine
            .add_document(
                "doc1",
                Document::builder().add_text("title", "hello").build(),
            )
            .await
            .unwrap();
        let before = engine.stats().unwrap().commit_generation;

        let second: SecondCommit = Arc::default();
        *hooked.hook.lock() = Some(Box::new({
            let engine = Arc::clone(&engine);
            let second = Arc::clone(&second);
            move || {
                let handle = std::thread::spawn(move || {
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .unwrap()
                        .block_on(engine.commit())
                });
                // Without the fix the second commit saves the generation and
                // ends at once; with it, the second waits for this one.
                let deadline = std::time::Instant::now() + Duration::from_secs(1);
                while !handle.is_finished() && std::time::Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(1));
                }
                *second.lock() = Some(handle);
            }
        }));

        let first = engine.commit().await;
        let second = second
            .lock()
            .take()
            .expect("the first commit's rename started the second")
            .join()
            .expect("the second commit did not panic");

        let mut problems = Vec::new();
        if let Err(e) = &first {
            problems.push(format!("the first commit failed: {e}"));
        }
        if let Err(e) = &second {
            problems.push(format!("the second commit failed: {e}"));
        }
        match crate::storage::manifest::load_checksummed_json::<CommitGenerationFile>(
            inner.as_ref(),
            COMMIT_GENERATION_FILE,
            None,
        ) {
            Ok(Some((saved, _))) => {
                let current = engine.stats().unwrap().commit_generation;
                if saved.generation != current || current != before + 1 {
                    problems.push(format!(
                        "generation {} saved and {current} in memory, after {before}",
                        saved.generation
                    ));
                }
            }
            Ok(None) => problems.push(format!("no {COMMIT_GENERATION_FILE}")),
            Err(e) => problems.push(format!("{COMMIT_GENERATION_FILE} did not load: {e}")),
        }
        if problems.is_empty() {
            Ok(())
        } else {
            Err(problems.join("; "))
        }
    }

    /// Issue #1961: two commits at once both succeed, and leave a
    /// `commit_generation.json` that loads and that grew by one, on a
    /// `MemoryStorage` and on a `FileStorage`. Each commit saved the file
    /// through the same staging name, so the one that renamed second found
    /// no file; now they save it one after another, and the one that waited
    /// finds nothing new to count.
    #[tokio::test]
    async fn two_commits_at_once_both_succeed() {
        use crate::storage::file::FileStorageConfig;
        use crate::storage::{StorageConfig, StorageFactory};

        let dir = tempfile::TempDir::new().unwrap();
        let storages: [(&str, Arc<dyn Storage>); 2] = [
            ("memory", unlocked_memory_storage()),
            (
                "file",
                StorageFactory::create(StorageConfig::File(FileStorageConfig::new(dir.path())))
                    .unwrap(),
            ),
        ];
        let mut failures = Vec::new();
        for (label, storage) in storages {
            if let Err(problems) = two_commits_at_once(storage).await {
                failures.push(format!("{label}: {problems}"));
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// A schema of one text field, `title`, for the generation's tests.
    fn generation_schema() -> Schema {
        Schema::builder()
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .build()
    }

    /// The generation `engine` reports, and the one `storage`'s
    /// [`COMMIT_GENERATION_FILE`] holds (`None` when it is absent).
    fn generations(engine: &Engine, storage: &dyn Storage) -> (u64, Option<u64>) {
        let saved = crate::storage::manifest::load_checksummed_json::<CommitGenerationFile>(
            storage,
            COMMIT_GENERATION_FILE,
            None,
        )
        .unwrap()
        .map(|(file, _)| file.generation);
        (engine.commit_generation(), saved)
    }

    /// A commit whose save of the generation fails before its rename, as
    /// the staging file cannot be created: nothing is published, so the
    /// generation stays at 1 in memory and in the file, and the next commit
    /// takes it to 2. The mismatches it finds.
    async fn a_save_that_fails_before_its_rename() -> Vec<String> {
        let storage = FaultStorage::new();
        let engine = Engine::builder(storage.clone(), generation_schema())
            .build()
            .await
            .unwrap();
        engine
            .add_document("doc1", Document::builder().add_text("title", "one").build())
            .await
            .unwrap();
        engine.commit().await.unwrap();
        engine
            .add_document("doc2", Document::builder().add_text("title", "two").build())
            .await
            .unwrap();

        let mut problems = Vec::new();
        storage.fail_create(|name| {
            name == crate::storage::manifest::staging_file_name(COMMIT_GENERATION_FILE)
        });
        let failed = engine.commit().await;
        let fired = storage.fired();
        storage.disarm();
        if failed.is_ok() {
            problems.push("before the rename: the commit succeeded".to_string());
        }
        // The premise: the failure hit the generation's staging file.
        if fired == 0 {
            problems
                .push("before the rename: the staging file's creation never failed".to_string());
        }
        let after_failure = generations(&engine, storage.as_ref());
        if after_failure != (1, Some(1)) {
            problems.push(format!(
                "before the rename: (memory, file) {after_failure:?} after the failure, not (1, 1)"
            ));
        }
        if let Err(e) = engine.commit().await {
            problems.push(format!("before the rename: the next commit failed: {e}"));
        }
        let after_retry = generations(&engine, storage.as_ref());
        if after_retry != (2, Some(2)) {
            problems.push(format!(
                "before the rename: (memory, file) {after_retry:?} after the next commit, not (2, 2)"
            ));
        }
        drop(engine);
        let reopened = Engine::builder(storage.clone(), generation_schema())
            .build()
            .await
            .unwrap();
        if reopened.commit_generation() != 2 {
            problems.push(format!(
                "before the rename: {} after reopening, not 2",
                reopened.commit_generation()
            ));
        }
        problems
    }

    /// A commit whose save of the generation publishes the file but fails
    /// the sync after its rename: memory follows the published 2, the
    /// commit fails and does not count, so the next commit runs with no
    /// write in between and takes the generation to 3. The mismatches it
    /// finds.
    async fn a_save_whose_sync_fails_after_its_rename() -> Vec<String> {
        let inner = unlocked_memory_storage();
        let hooked = Arc::new(GenerationRenameHook {
            inner: Arc::clone(&inner),
            hook: parking_lot::Mutex::new(None),
            fail_next_sync: Arc::default(),
        });
        let storage: Arc<dyn Storage> = hooked.clone();
        let engine = Engine::builder(storage.clone(), generation_schema())
            .build()
            .await
            .unwrap();
        engine
            .add_document("doc1", Document::builder().add_text("title", "one").build())
            .await
            .unwrap();
        engine.commit().await.unwrap();
        engine
            .add_document("doc2", Document::builder().add_text("title", "two").build())
            .await
            .unwrap();

        let mut problems = Vec::new();
        *hooked.hook.lock() = Some(Box::new({
            let fail_next_sync = Arc::clone(&hooked.fail_next_sync);
            move || fail_next_sync.store(true, Ordering::SeqCst)
        }));
        let failed = engine.commit().await;
        // The premise: the commit failed at the sync after the generation's
        // rename, which `save_checksummed_until_published` reports this way.
        match &failed {
            Ok(()) => problems.push("after the rename: the commit succeeded".to_string()),
            Err(e) if !e.to_string().contains("is published, but syncing") => problems.push(
                format!("after the rename: the commit failed elsewhere: {e}"),
            ),
            Err(_) => {}
        }
        let after_failure = generations(&engine, inner.as_ref());
        if after_failure != (2, Some(2)) {
            problems.push(format!(
                "after the rename: (memory, file) {after_failure:?} after the failure, not (2, 2)"
            ));
        }
        if let Err(e) = engine.commit().await {
            problems.push(format!("after the rename: the next commit failed: {e}"));
        }
        let after_retry = generations(&engine, inner.as_ref());
        if after_retry != (3, Some(3)) {
            problems.push(format!(
                "after the rename: (memory, file) {after_retry:?} after the next commit, not (3, 3)"
            ));
        }
        drop(engine);
        let reopened = Engine::builder(storage, generation_schema())
            .build()
            .await
            .unwrap();
        if reopened.commit_generation() != 3 {
            problems.push(format!(
                "after the rename: {} after reopening, not 3",
                reopened.commit_generation()
            ));
        }
        problems
    }

    /// Issue #1963: a commit whose save of `commit_generation.json` fails
    /// leaves the in-memory generation where the file is. When the save
    /// fails before its rename, both stay where they were; when it published
    /// the file and only the sync after the rename failed, memory follows
    /// the published value, and the next commit, which runs with no write
    /// in between, advances both. The generation used to advance in memory
    /// before the save, so a save that failed before its rename left it one
    /// ahead of the file.
    #[tokio::test]
    async fn a_failed_generation_save_leaves_the_generation_where_the_file_is() {
        let mut problems = a_save_that_fails_before_its_rename().await;
        problems.extend(a_save_whose_sync_fails_after_its_rename().await);
        assert!(problems.is_empty(), "{problems:#?}");
    }

    #[tokio::test]
    async fn test_accepts_per_field_analyzer() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::new();

        let per_field = PerFieldAnalyzer::new(Arc::new(StandardAnalyzer::default()));

        let result = Engine::builder(storage, schema)
            .analyzer(Arc::new(per_field))
            .build()
            .await;

        assert!(result.is_ok(), "Should accept PerFieldAnalyzer");
    }

    #[tokio::test]
    async fn test_accepts_per_field_embedder() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::new();

        let dummy_embedder = Arc::new(PrecomputedEmbedder::new());
        let per_field = PerFieldEmbedder::new(dummy_embedder);

        let result = Engine::builder(storage, schema)
            .embedder(Arc::new(per_field))
            .build()
            .await;

        assert!(result.is_ok(), "Should accept PerFieldEmbedder");
    }

    #[tokio::test]
    async fn test_accepts_simple_analyzer() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::new();

        let result = Engine::builder(storage, schema)
            .analyzer(Arc::new(StandardAnalyzer::default()))
            .build()
            .await;

        assert!(result.is_ok(), "Should accept StandardAnalyzer");
    }

    #[tokio::test]
    async fn test_accepts_simple_embedder() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::new();

        let dummy_embedder = Arc::new(PrecomputedEmbedder::new());

        let result = Engine::builder(storage, schema)
            .embedder(dummy_embedder)
            .build()
            .await;

        assert!(result.is_ok(), "Should accept simple embedder");
    }

    #[tokio::test]
    async fn test_schema_per_field_analyzer() {
        use crate::data::DataValue;
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::TextOption;
        use crate::lexical::search::searcher::LexicalSearchQuery;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));

        // "category" uses keyword analyzer (no tokenization).
        // "body" uses default (standard) analyzer.
        let schema = Schema::builder()
            .add_field(
                "category",
                FieldOption::Text(TextOption::default().analyzer("keyword")),
            )
            .add_field("body", FieldOption::Text(TextOption::default()))
            .build();

        let engine = Engine::new(storage, schema).await.unwrap();

        let mut doc = crate::data::Document::new();
        doc.fields
            .insert("category".into(), DataValue::Text("Rust Lang".into()));
        doc.fields.insert(
            "body".into(),
            DataValue::Text("Rust is a systems programming language".into()),
        );
        engine.put_document("doc1", doc).await.unwrap();
        engine.commit().await.unwrap();

        // "Rust Lang" as keyword — exact match required.
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("category:\"Rust Lang\""))
            .limit(10)
            .build();
        let results = engine.search(request).await.unwrap().results;
        assert_eq!(
            results.len(),
            1,
            "Keyword analyzer should match exact phrase"
        );

        // Partial token "Rust" should NOT match keyword-analyzed category.
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("category:Rust"))
            .limit(10)
            .build();
        let results = engine.search(request).await.unwrap().results;
        assert!(
            results.is_empty(),
            "Keyword analyzer should not match partial tokens"
        );

        // Standard-analyzed "body" field should match single token "rust".
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("body:rust"))
            .limit(10)
            .build();
        let results = engine.search(request).await.unwrap().results;
        assert_eq!(
            results.len(),
            1,
            "Standard analyzer should tokenize and match"
        );
    }

    #[tokio::test]
    async fn test_custom_analyzer_definition_in_schema() {
        use crate::data::DataValue;
        use crate::engine::schema::FieldOption;
        use crate::engine::schema::analyzer::{
            AnalyzerDefinition, CharFilterConfig, TokenFilterConfig, TokenizerConfig,
        };
        use crate::lexical::core::field::TextOption;
        use crate::lexical::search::searcher::LexicalSearchQuery;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));

        // Define a custom analyzer: whitespace + NFKC normalization + lowercase.
        let schema = Schema::builder()
            .add_analyzer(
                "my_custom",
                AnalyzerDefinition {
                    char_filters: vec![CharFilterConfig::UnicodeNormalization {
                        form: "nfkc".into(),
                    }],
                    tokenizer: TokenizerConfig::Whitespace,
                    token_filters: vec![TokenFilterConfig::Lowercase],
                },
            )
            .add_field(
                "content",
                FieldOption::Text(TextOption::default().analyzer("my_custom")),
            )
            .build();

        let engine = Engine::new(storage, schema).await.unwrap();

        let mut doc = crate::data::Document::new();
        // Fullwidth "ＨＥＬＬＯ" should be normalized to "HELLO", then lowercased.
        doc.fields.insert(
            "content".into(),
            DataValue::Text("\u{ff28}\u{ff25}\u{ff2c}\u{ff2c}\u{ff2f} world".into()),
        );
        engine.put_document("doc1", doc).await.unwrap();
        engine.commit().await.unwrap();

        // Search for "hello" should match (NFKC + lowercase).
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("content:hello"))
            .limit(10)
            .build();
        let results = engine.search(request).await.unwrap().results;
        assert_eq!(
            results.len(),
            1,
            "Custom analyzer (NFKC + lowercase) should match normalized text"
        );
    }

    #[tokio::test]
    async fn test_add_lexical_field() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));

        // Start with a schema containing only "title".
        let schema = Schema::builder()
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .build();

        let engine = Engine::new(storage, schema).await.unwrap();

        // Dynamically add a "category" field.
        let updated = engine
            .add_field(
                "category",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .await
            .unwrap();

        assert!(updated.fields.contains_key("category"));
        assert!(updated.fields.contains_key("title"));

        // Index a document that uses the new field.
        engine
            .add_document(
                "doc1",
                Document::builder()
                    .add_text("title", "Rust Programming")
                    .add_text("category", "programming")
                    .build(),
            )
            .await
            .unwrap();
        engine.commit().await.unwrap();

        // Search on the dynamically added field.
        use crate::lexical::search::searcher::LexicalSearchQuery;
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("category:programming"))
            .limit(10)
            .build();
        let results = engine.search(request).await.unwrap().results;
        assert_eq!(
            results.len(),
            1,
            "Should find doc via dynamically added field"
        );
    }

    /// An engine built with [`WalSyncPolicy::Group`] plumbs the policy through to
    /// the WAL, accepts [`Engine::flush_wal`] as an on-demand durability barrier,
    /// and commits searchable results (Issue #542, Phase 4).
    #[tokio::test]
    async fn test_group_commit_policy_is_wired_and_searchable() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .build();

        let engine = Engine::builder(storage, schema)
            .wal_sync_policy(WalSyncPolicy::group_with_defaults())
            .build()
            .await
            .unwrap();

        engine
            .add_document(
                "doc1",
                Document::builder()
                    .add_text("title", "group commit")
                    .build(),
            )
            .await
            .unwrap();

        // Under the group policy the append defers its fsync; an on-demand
        // flush_wal (no full commit) must succeed as a durability barrier.
        engine.flush_wal().unwrap();

        engine.commit().await.unwrap();

        use crate::lexical::search::searcher::LexicalSearchQuery;
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("title:group"))
            .limit(10)
            .build();
        let results = engine.search(request).await.unwrap().results;
        assert_eq!(results.len(), 1, "group-committed doc must be searchable");
    }

    /// The background flush timer forces a dirty (deferred) WAL writer durable
    /// within its interval, then stops cleanly on drop (Issue #542, Phase 4b).
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn wal_flush_timer_flushes_dirty_writer_and_stops_on_drop() {
        use std::time::Duration;

        let wal_storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let doc_storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        // Thresholds high enough that a single append never trips them, so only
        // the timer can flush the writer.
        let log = Arc::new(
            DocumentLog::with_sync_policy(
                wal_storage,
                "engine.wal",
                doc_storage,
                WalSyncPolicy::Group {
                    max_records: usize::MAX,
                    max_bytes: usize::MAX,
                    max_interval: Some(Duration::from_millis(20)),
                },
            )
            .unwrap(),
        );

        log.append("doc1", &Document::builder().add_text("title", "x").build())
            .unwrap();
        assert!(
            log.wal_is_dirty(),
            "the deferred append leaves the writer dirty"
        );

        let timer = WalFlushTimer::spawn(Arc::clone(&log), Duration::from_millis(20)).unwrap();

        // Poll up to ~2s for the timer to flush the writer.
        let mut flushed = false;
        for _ in 0..200 {
            if !log.wal_is_dirty() {
                flushed = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            flushed,
            "the timer should flush the dirty writer within its interval"
        );

        // Dropping the timer must return promptly (clean shutdown / thread join).
        drop(timer);
    }

    /// An engine built with a group-commit policy that includes a flush interval
    /// starts and stops its background timer without hanging on drop (Issue
    /// #542, Phase 4b).
    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn test_group_commit_with_interval_builds_and_drops_cleanly() {
        use std::time::Duration;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .build();

        let engine = Engine::builder(storage, schema)
            .wal_sync_policy(WalSyncPolicy::group_with_interval(Duration::from_millis(
                20,
            )))
            .build()
            .await
            .unwrap();

        engine
            .add_document(
                "doc1",
                Document::builder().add_text("title", "timer").build(),
            )
            .await
            .unwrap();

        // Dropping the engine must stop the background timer without hanging.
        drop(engine);
    }

    /// Issue #1504: a zero `Group` `max_interval` starts no WAL flush timer,
    /// which would never wait between flushes. Every append syncs instead,
    /// although neither batch threshold is reached.
    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn group_zero_max_interval_starts_no_flush_timer() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .build();

        let engine = Engine::builder(storage, schema)
            .wal_sync_policy(WalSyncPolicy::Group {
                max_records: usize::MAX,
                max_bytes: usize::MAX,
                max_interval: Some(Duration::ZERO),
            })
            .build()
            .await
            .unwrap();
        assert!(
            engine._wal_flush_timer.is_none(),
            "a zero max_interval must start no WAL flush timer"
        );

        engine
            .add_document(
                "doc1",
                Document::builder().add_text("title", "zero").build(),
            )
            .await
            .unwrap();
        assert!(
            !engine.log.wal_is_dirty(),
            "a zero max_interval must sync the append at once"
        );
    }

    #[tokio::test]
    async fn test_add_field_duplicate_rejected() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));

        let schema = Schema::builder()
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .build();

        let engine = Engine::new(storage, schema).await.unwrap();

        // Adding a field with the same name should fail.
        let result = engine
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .await;
        let error = result.expect_err("Duplicate field should be rejected");
        assert!(
            error
                .to_string()
                .contains("'title' already exists in the schema"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn test_add_vector_field() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));

        let schema = Schema::builder()
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .build();

        let dummy_embedder = Arc::new(PrecomputedEmbedder::new());
        let per_field = PerFieldEmbedder::new(dummy_embedder);

        let engine = Engine::builder(storage, schema)
            .embedder(Arc::new(per_field))
            .build()
            .await
            .unwrap();

        // Dynamically add a vector field with dimension 128 (matching PrecomputedEmbedder default).
        let updated = engine
            .add_field(
                "embedding",
                schema::FieldOption::Flat(
                    crate::vector::core::field::FlatOption::default().dimension(128),
                ),
            )
            .await
            .unwrap();

        assert!(updated.fields.contains_key("embedding"));

        // Index a document with the vector field.
        let vec_data: Vec<f32> = (0..128).map(|i| i as f32 / 128.0).collect();
        engine
            .add_document(
                "doc1",
                Document::builder()
                    .add_text("title", "Hello")
                    .add_vector("embedding", vec_data)
                    .build(),
            )
            .await
            .unwrap();
        engine.commit().await.unwrap();

        // Verify document was indexed successfully.
        let docs = engine.get_documents("doc1").await.unwrap();
        assert_eq!(docs.len(), 1);
    }

    #[tokio::test]
    async fn test_schema_returns_current_state() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::new();

        let engine = Engine::new(storage, schema).await.unwrap();

        // Initially empty (no user fields).
        assert!(engine.schema().fields.is_empty());

        // Add a field.
        engine
            .add_field(
                "body",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .await
            .unwrap();

        // schema() should reflect the addition.
        let current = engine.schema();
        assert!(current.fields.contains_key("body"));
    }

    #[tokio::test]
    async fn test_delete_lexical_field() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));

        let schema = Schema::builder()
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .build();

        let engine = Engine::new(storage, schema).await.unwrap();

        // Dynamically add a "category" field, then delete it.
        engine
            .add_field(
                "category",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .await
            .unwrap();
        assert!(engine.schema().fields.contains_key("category"));

        let updated = engine.delete_field("category").await.unwrap();
        assert!(!updated.fields.contains_key("category"));
        assert!(updated.fields.contains_key("title"));
    }

    #[tokio::test]
    async fn test_delete_field_removes_from_default_fields() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));

        let schema = Schema::builder()
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .add_default_field("title")
            .build();

        let engine = Engine::new(storage, schema).await.unwrap();

        let updated = engine.delete_field("title").await.unwrap();
        assert!(!updated.fields.contains_key("title"));
        assert!(!updated.default_fields.contains(&"title".to_string()));
    }

    #[tokio::test]
    async fn test_delete_field_nonexistent_rejected() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::new();

        let engine = Engine::new(storage, schema).await.unwrap();

        let result = engine.delete_field("nonexistent").await;
        assert!(result.is_err(), "Deleting a nonexistent field should fail");
    }

    /// Issue #1078: `add_field`/`delete_field` invoke the configured
    /// schema-persist hook with the up-to-date schema, and propagate its
    /// error (rather than silently swallowing it) when it fails.
    #[tokio::test]
    async fn test_add_field_invokes_schema_persist_hook() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::new();

        let persisted: Arc<parking_lot::Mutex<Vec<Schema>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));
        let persisted_clone = Arc::clone(&persisted);

        let engine = Engine::builder(storage, schema)
            .persist_schema_with(Arc::new(move |schema: &Schema| {
                persisted_clone.lock().push(schema.clone());
                Ok(())
            }))
            .build()
            .await
            .unwrap();

        engine
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .await
            .unwrap();

        let calls = persisted.lock();
        assert_eq!(calls.len(), 1, "hook should be called exactly once");
        assert!(calls[0].fields.contains_key("title"));
    }

    #[tokio::test]
    async fn test_delete_field_invokes_schema_persist_hook() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .build();

        let persisted: Arc<parking_lot::Mutex<Vec<Schema>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));
        let persisted_clone = Arc::clone(&persisted);

        let engine = Engine::builder(storage, schema)
            .persist_schema_with(Arc::new(move |schema: &Schema| {
                persisted_clone.lock().push(schema.clone());
                Ok(())
            }))
            .build()
            .await
            .unwrap();

        engine.delete_field("title").await.unwrap();

        let calls = persisted.lock();
        assert_eq!(calls.len(), 1, "hook should be called exactly once");
        assert!(!calls[0].fields.contains_key("title"));
    }

    #[tokio::test]
    async fn test_add_field_without_hook_does_not_persist() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::new();

        // No `persist_schema_with` configured: this is the pre-#1078
        // behavior, preserved for callers that persist the schema
        // themselves.
        let engine = Engine::new(storage, schema).await.unwrap();

        let updated = engine
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .await
            .unwrap();
        assert!(updated.fields.contains_key("title"));
    }

    #[tokio::test]
    async fn test_add_field_propagates_schema_persist_hook_error() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::new();

        let engine = Engine::builder(storage, schema)
            .persist_schema_with(Arc::new(|_schema: &Schema| {
                Err(crate::error::LaurusError::invalid_argument(
                    "simulated persistence failure",
                ))
            }))
            .build()
            .await
            .unwrap();

        let result = engine
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .await;
        assert!(
            result.is_err(),
            "a failing schema-persist hook must fail add_field"
        );

        // The in-memory schema was already updated before the hook ran
        // (this phase does not add rollback — see #1077).
        assert!(engine.schema().fields.contains_key("title"));
    }

    /// Issue #1079: a `MetadataOnly`-classified change (here, an HNSW
    /// field's `default_ef_search`) is applied and persisted.
    #[tokio::test]
    async fn test_update_field_applies_metadata_only_change() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field(
                "embedding",
                schema::FieldOption::Hnsw(
                    crate::vector::core::field::HnswOption::default().dimension(4),
                ),
            )
            .build();

        let persisted: Arc<parking_lot::Mutex<Vec<Schema>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));
        let persisted_clone = Arc::clone(&persisted);

        let engine = Engine::builder(storage, schema)
            .persist_schema_with(Arc::new(move |schema: &Schema| {
                persisted_clone.lock().push(schema.clone());
                Ok(())
            }))
            .build()
            .await
            .unwrap();

        let mut new_option = crate::vector::core::field::HnswOption::default().dimension(4);
        new_option.default_ef_search = Some(64);

        let outcome = engine
            .update_field(
                "embedding",
                schema::FieldOption::Hnsw(new_option),
                UpdateFieldOptions::default(),
            )
            .await
            .unwrap();

        assert_eq!(
            outcome.classification,
            schema::FieldChangeKind::MetadataOnly
        );
        match outcome.schema.fields.get("embedding") {
            Some(schema::FieldOption::Hnsw(opt)) => {
                assert_eq!(opt.default_ef_search, Some(64));
            }
            other => panic!("expected FieldOption::Hnsw, got {other:?}"),
        }
        // The hook was invoked with the updated schema.
        assert_eq!(persisted.lock().len(), 1);
    }

    /// Issue #1494: a metadata-only `base_weight` change takes effect from
    /// the next search of the open engine, without a reopen. `b`'s vector is
    /// a little farther from the query than `a`'s, so `a` ranks first until
    /// `b_vec`'s weight outweighs the difference. The query names both
    /// fields, because a field-less search applies no `base_weight` (Issue
    /// #1084).
    #[tokio::test]
    async fn metadata_only_base_weight_applies_to_the_next_search() {
        use crate::vector::core::field::FlatOption;
        use crate::vector::store::request::QueryVector;

        async fn nearest_id(engine: &Engine, vector: [f32; 3]) -> Vec<String> {
            let request = search::SearchRequestBuilder::new()
                .vector_query(search::VectorSearchQuery::Vectors(vec![QueryVector {
                    vector: Vector::new(vector.to_vec()),
                    weight: 1.0,
                    fields: Some(vec!["a_vec".to_string(), "b_vec".to_string()]),
                }]))
                .limit(1)
                .build();
            hit_ids(engine, request).await
        }

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let engine = Engine::new(storage, title_schema(&["a_vec", "b_vec"]))
            .await
            .unwrap();
        engine
            .put_document("a", vector_doc("a", "a_vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        engine
            .put_document("b", vector_doc("b", "b_vec", [0.9, 0.1, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        assert_eq!(nearest_id(&engine, [1.0, 0.0, 0.0]).await, vec!["a"]);

        let outcome = engine
            .update_field(
                "b_vec",
                schema::FieldOption::Flat(FlatOption::default().dimension(3).base_weight(5.0)),
                UpdateFieldOptions::default(),
            )
            .await
            .unwrap();

        assert_eq!(
            outcome.classification,
            schema::FieldChangeKind::MetadataOnly
        );
        assert_eq!(nearest_id(&engine, [1.0, 0.0, 0.0]).await, vec!["b"]);
    }

    /// Issue #1494: a metadata-only change of a lexical field (here,
    /// `indexed` going to `false`) takes effect for the next document
    /// written, without a reopen. A document put before it and not yet
    /// committed is committed under the option it was put with, not lost.
    #[tokio::test]
    async fn metadata_only_lexical_change_applies_to_the_next_document() {
        use crate::lexical::core::field::TextOption;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let engine = Engine::new(storage, title_schema(&[])).await.unwrap();
        let rust = || Document::builder().add_text("title", "rust").build();
        // Still buffered in the lexical writer when the change comes.
        engine.put_document("before", rust()).await.unwrap();

        let outcome = engine
            .update_field(
                "title",
                schema::FieldOption::Text(TextOption::default().indexed(false)),
                UpdateFieldOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(
            outcome.classification,
            schema::FieldChangeKind::MetadataOnly
        );

        engine.put_document("after", rust()).await.unwrap();
        engine.commit().await.unwrap();
        assert_eq!(title_hits(&engine, "rust").await, vec!["before"]);
    }

    /// Issue #1494: after a metadata-only change of an integer field's
    /// `doc_values` to `false`, a document written next has no DocValues,
    /// without a reopen, while one put before it keeps its value.
    #[tokio::test]
    async fn metadata_only_doc_values_change_applies_to_the_next_document() {
        use crate::lexical::core::field::IntegerOption;
        use crate::lexical::search::searcher::DocValueLookup;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field("n", schema::FieldOption::Integer(IntegerOption::default()))
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();
        let doc = |n: i64| Document::builder().add_integer("n", n).build();
        engine.put_document("before", doc(1)).await.unwrap();

        let outcome = engine
            .update_field(
                "n",
                schema::FieldOption::Integer(IntegerOption::default().doc_values(false)),
                UpdateFieldOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(
            outcome.classification,
            schema::FieldChangeKind::MetadataOnly
        );

        engine.put_document("after", doc(2)).await.unwrap();
        engine.commit().await.unwrap();
        let doc_ids = [
            internal_id(&engine, "before"),
            internal_id(&engine, "after"),
        ];
        let answers = engine.lexical.doc_values_batch("n", &doc_ids).unwrap();
        assert_eq!(answers[0], DocValueLookup::Value(DataValue::Int64(1)));
        assert!(
            !matches!(answers[1], DocValueLookup::Value(_)),
            "a document written after doc_values became false has a value: {:?}",
            answers[1]
        );
    }

    /// Issue #1081 (Phase 3): a `Reindex`-classified change on a LEXICAL
    /// field (here, an analyzer swap from the default tokenizing analyzer
    /// to `keyword`) is rejected while `opts.reindex` is left at its
    /// default (`false`) -- the opt-in gate applies to lexical fields the
    /// same way it does to vector fields.
    #[tokio::test]
    async fn test_update_field_rejects_reindex_change_without_opt_in() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        let new_option = schema::FieldOption::Text(
            crate::lexical::core::field::TextOption::default().analyzer("english"),
        );
        let result = engine
            .update_field("title", new_option, UpdateFieldOptions::default())
            .await;

        // A Reindex change without opts.reindex is rejected, and the message
        // names the opt-in as every front end does, not by the library's type
        // (Issue #1512).
        match result {
            Err(crate::error::LaurusError::InvalidArgument(message)) => {
                assert!(
                    message.ends_with("(classified as Reindex); enable `reindex` to proceed"),
                    "{message}"
                );
                assert!(!message.contains("UpdateFieldOptions"), "{message}");
            }
            other => panic!("expected InvalidArgument, got {other:?}"),
        }
        // The schema is untouched: still the original (analyzer: None) option.
        match engine.schema().fields.get("title") {
            Some(schema::FieldOption::Text(opt)) => assert!(opt.analyzer.is_none()),
            other => panic!("expected FieldOption::Text, got {other:?}"),
        }
    }

    /// Issue #1081 (Phase 3): a `Reindex`-classified change on a LEXICAL
    /// field (an analyzer swap from the default analyzer to `keyword`) with
    /// `opts.reindex: true` rebuilds the field's postings from the stored
    /// original text -- not just the schema -- so search results reflect
    /// the new analyzer's tokenization immediately.
    #[tokio::test]
    async fn test_update_field_rebuilds_lexical_field_reindex_change() {
        use crate::lexical::search::searcher::LexicalSearchQuery;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        engine
            .add_document(
                "doc1",
                Document::builder()
                    .add_text("title", "Rust Programming")
                    .build(),
            )
            .await
            .unwrap();
        engine.commit().await.unwrap();

        // Before the change: the default analyzer tokenizes the field, so a
        // single-word query matches.
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("title:programming"))
            .limit(10)
            .build();
        assert_eq!(
            engine.search(request).await.unwrap().results.len(),
            1,
            "default analyzer should tokenize and match a single word"
        );

        let new_option = schema::FieldOption::Text(
            crate::lexical::core::field::TextOption::default().analyzer("keyword"),
        );
        let outcome = engine
            .update_field(
                "title",
                new_option,
                UpdateFieldOptions {
                    reindex: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        assert_eq!(outcome.classification, schema::FieldChangeKind::Reindex);
        match outcome.schema.fields.get("title") {
            Some(schema::FieldOption::Text(opt)) => assert_eq!(
                opt.analyzer,
                Some(schema::analyzer::AnalyzerSpec::Named("keyword".into()))
            ),
            other => panic!("expected FieldOption::Text, got {other:?}"),
        }
        assert!(
            outcome.schema.pending_reindex.is_empty(),
            "a Reindex (non-destructive) change must not appear in pending_reindex"
        );

        // After the change: postings were rebuilt from the stored original
        // text under `keyword`, so a single-word query no longer matches...
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("title:programming"))
            .limit(10)
            .build();
        assert!(
            engine.search(request).await.unwrap().results.is_empty(),
            "keyword analyzer must not match a partial token"
        );

        // ...but the exact original phrase, as a single keyword term, does.
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("title:\"Rust Programming\""))
            .limit(10)
            .build();
        assert_eq!(
            engine.search(request).await.unwrap().results.len(),
            1,
            "keyword analyzer should match the exact stored phrase as one term"
        );
    }

    /// Issue #1081 (Phase 3): a lexical field's `indexed: false -> true`
    /// change, with NO explicit analyzer override in the new option (i.e.
    /// it uses the index's default analyzer), still rebuilds the field's
    /// postings from its stored value and makes it searchable. Regression
    /// test for a bug where `field_analyzer` incorrectly resolved to
    /// `None` in this case -- indistinguishable, to
    /// `reconstruct_segment_with_field_override`, from switching the field
    /// to `indexed: false` -- silently producing empty postings instead of
    /// tokenizing under the default analyzer.
    #[tokio::test]
    async fn test_update_field_rebuilds_lexical_field_indexed_false_to_true() {
        use crate::lexical::search::searcher::LexicalSearchQuery;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field(
                "title",
                schema::FieldOption::Text(
                    crate::lexical::core::field::TextOption::default().indexed(false),
                ),
            )
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        engine
            .add_document(
                "doc1",
                Document::builder()
                    .add_text("title", "Rust Programming")
                    .build(),
            )
            .await
            .unwrap();
        engine.commit().await.unwrap();

        // Before the change: the field is not indexed, so it is not
        // searchable at all.
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("title:programming"))
            .limit(10)
            .build();
        assert!(
            engine.search(request).await.unwrap().results.is_empty(),
            "an indexed: false field must not be searchable"
        );

        let new_option = schema::FieldOption::Text(
            crate::lexical::core::field::TextOption::default().indexed(true),
        );
        let outcome = engine
            .update_field(
                "title",
                new_option,
                UpdateFieldOptions {
                    reindex: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        assert_eq!(outcome.classification, schema::FieldChangeKind::Reindex);

        // After the change: postings were rebuilt from the stored
        // original text under the index's default analyzer -- even
        // though the new option names no explicit analyzer -- so the
        // same query now matches.
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("title:programming"))
            .limit(10)
            .build();
        assert_eq!(
            engine.search(request).await.unwrap().results.len(),
            1,
            "indexed: false -> true must rebuild postings from the stored value, \
             even with no explicit analyzer override"
        );
    }

    /// Issue #1080: a `Reindex`/`Destructive`-classified change on a
    /// VECTOR field is rejected when `opts.reindex` is left at its default
    /// (`false`) -- the opt-in gate applies to destructive changes too, not
    /// just expensive-but-safe rebuilds (Issue #1077's design decision).
    #[tokio::test]
    async fn test_update_field_rejects_destructive_change() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field(
                "embedding",
                schema::FieldOption::Hnsw(
                    crate::vector::core::field::HnswOption::default().dimension(4),
                ),
            )
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();
        // The field holds a vector, so the change discards data and is
        // Destructive: one holding none would be a Reindex (Issue #1902).
        engine
            .put_document(
                "d",
                Document::builder()
                    .add_vector("embedding", vec![1.0, 0.0, 0.0, 0.0])
                    .build(),
            )
            .await
            .unwrap();
        engine.commit().await.unwrap();

        let new_option = schema::FieldOption::Hnsw(
            crate::vector::core::field::HnswOption::default().dimension(8),
        );
        let result = engine
            .update_field("embedding", new_option, UpdateFieldOptions::default())
            .await;

        // Rejected, with the message of a Reindex change (Issue #1512).
        match result {
            Err(crate::error::LaurusError::InvalidArgument(message)) => {
                assert!(
                    message.ends_with("(classified as Destructive); enable `reindex` to proceed"),
                    "{message}"
                );
                assert!(!message.contains("UpdateFieldOptions"), "{message}");
            }
            other => panic!("expected InvalidArgument, got {other:?}"),
        }
        match engine.schema().fields.get("embedding") {
            Some(schema::FieldOption::Hnsw(opt)) => assert_eq!(opt.dimension, 4),
            other => panic!("expected FieldOption::Hnsw, got {other:?}"),
        }
    }

    /// Issue #1080: a `Reindex`-classified vector change (HNSW `m`) with
    /// `opts.reindex: true` actually rebuilds the field in place, keeping
    /// existing vectors and applying the new schema.
    #[tokio::test]
    async fn test_update_field_rebuilds_vector_field_reindex_change() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field(
                "embedding",
                schema::FieldOption::Hnsw(
                    crate::vector::core::field::HnswOption::default().dimension(4),
                ),
            )
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        engine
            .add_document(
                "doc1",
                Document::builder()
                    .add_vector("embedding", vec![1.0, 0.0, 0.0, 0.0])
                    .build(),
            )
            .await
            .unwrap();
        engine.commit().await.unwrap();

        let mut new_hnsw = crate::vector::core::field::HnswOption::default().dimension(4);
        new_hnsw.m = 32;
        new_hnsw.ef_construction = 400;
        let outcome = engine
            .update_field(
                "embedding",
                schema::FieldOption::Hnsw(new_hnsw),
                UpdateFieldOptions {
                    reindex: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        assert_eq!(outcome.classification, schema::FieldChangeKind::Reindex);
        match outcome.schema.fields.get("embedding") {
            Some(schema::FieldOption::Hnsw(opt)) => assert_eq!(opt.m, 32),
            other => panic!("expected FieldOption::Hnsw, got {other:?}"),
        }
        assert!(
            outcome.schema.pending_reindex.is_empty(),
            "a Reindex (non-destructive) change must not appear in pending_reindex"
        );

        // The existing document's vector survived the rebuild.
        let docs = engine.get_documents("doc1").await.unwrap();
        assert_eq!(docs.len(), 1);
    }

    /// Issue #1080: a `Destructive`-classified vector change (dimension)
    /// with `opts.reindex: true` discards existing data, applies the new
    /// schema, and records the field in `pending_reindex` so the loss
    /// stays discoverable.
    #[tokio::test]
    async fn test_update_field_destructive_change_discards_data_and_records_pending_reindex() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field(
                "embedding",
                schema::FieldOption::Hnsw(
                    crate::vector::core::field::HnswOption::default().dimension(4),
                ),
            )
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        engine
            .add_document(
                "doc1",
                Document::builder()
                    .add_vector("embedding", vec![1.0, 0.0, 0.0, 0.0])
                    .build(),
            )
            .await
            .unwrap();
        engine.commit().await.unwrap();

        let new_option = schema::FieldOption::Hnsw(
            crate::vector::core::field::HnswOption::default().dimension(8),
        );
        let outcome = engine
            .update_field(
                "embedding",
                new_option,
                UpdateFieldOptions {
                    reindex: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        assert_eq!(outcome.classification, schema::FieldChangeKind::Destructive);
        match outcome.schema.fields.get("embedding") {
            Some(schema::FieldOption::Hnsw(opt)) => assert_eq!(opt.dimension, 8),
            other => panic!("expected FieldOption::Hnsw, got {other:?}"),
        }
        assert!(
            outcome.schema.pending_reindex.contains("embedding"),
            "a Destructive change must be recorded in pending_reindex"
        );
    }

    /// Issue #1902: a failure to read whether the field holds data keeps a
    /// change that empties it `Destructive`, also in a dry run. A field
    /// that a failed recreation left unregistered in the vector store, as
    /// `VectorStore::rebuild_field` with `purge` can after removing it, is
    /// then recreated by the applied call, and recorded.
    #[tokio::test]
    async fn a_failed_read_keeps_a_change_that_empties_the_field_destructive() {
        use crate::vector::core::field::HnswOption;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let hnsw =
            |dimension| schema::FieldOption::Hnsw(HnswOption::default().dimension(dimension));
        let schema = Schema::builder()
            .add_field("embedding", hnsw(4))
            .add_text_field("body", crate::lexical::core::field::TextOption::default())
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();
        // A live document, so a record stays after the commit.
        engine
            .put_document("b", Document::builder().add_text("body", "x").build())
            .await
            .unwrap();
        engine.commit().await.unwrap();
        // As a recreation that failed after removing the field.
        engine.vector.delete_field("embedding").await.unwrap();

        let dry = UpdateFieldOptions {
            reindex: false,
            dry_run: true,
        };
        let outcome = engine
            .update_field("embedding", hnsw(8), dry)
            .await
            .unwrap();
        assert_eq!(outcome.classification, schema::FieldChangeKind::Destructive);

        let applied = UpdateFieldOptions {
            reindex: true,
            dry_run: false,
        };
        let outcome = engine
            .update_field("embedding", hnsw(8), applied)
            .await
            .unwrap();
        assert_eq!(outcome.classification, schema::FieldChangeKind::Destructive);
        assert!(outcome.schema.pending_reindex.contains("embedding"));
        engine
            .put_document(
                "d",
                Document::builder()
                    .add_vector("embedding", vec![1.0; 8])
                    .build(),
            )
            .await
            .unwrap();
        engine.commit().await.unwrap();
    }

    /// Issue #1548: `delete_field` removes the field from `pending_reindex`
    /// in the schema it returns, keeps and persists, so the deleted field is
    /// not reported as having lost its data, and a field added again under
    /// its name, which starts empty (Issue #1535), is not recorded either.
    #[tokio::test]
    async fn delete_field_removes_the_field_from_pending_reindex() {
        use crate::vector::core::field::FlatOption;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field(
                "embedding",
                schema::FieldOption::Flat(FlatOption::default().dimension(24)),
            )
            .build();
        let persisted: Arc<parking_lot::Mutex<Vec<Schema>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));
        let persisted_clone = Arc::clone(&persisted);
        let engine = Engine::builder(storage, schema)
            .persist_schema_with(Arc::new(move |schema: &Schema| {
                persisted_clone.lock().push(schema.clone());
                Ok(())
            }))
            .build()
            .await
            .unwrap();

        engine
            .add_document(
                "doc1",
                Document::builder()
                    .add_vector("embedding", vec![1.0; 24])
                    .build(),
            )
            .await
            .unwrap();
        engine.commit().await.unwrap();

        let outcome = engine
            .update_field(
                "embedding",
                schema::FieldOption::Flat(FlatOption::default().dimension(16)),
                UpdateFieldOptions {
                    reindex: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(outcome.classification, schema::FieldChangeKind::Destructive);
        assert!(outcome.schema.pending_reindex.contains("embedding"));

        let updated = engine.delete_field("embedding").await.unwrap();
        assert!(
            updated.pending_reindex.is_empty(),
            "the returned schema still records the deleted field: {:?}",
            updated.pending_reindex
        );
        assert!(engine.schema().pending_reindex.is_empty());
        let last_persisted = persisted.lock().last().cloned().unwrap();
        assert!(!last_persisted.fields.contains_key("embedding"));
        assert!(
            last_persisted.pending_reindex.is_empty(),
            "the persisted schema still records the deleted field: {:?}",
            last_persisted.pending_reindex
        );

        let readded = engine
            .add_field(
                "embedding",
                schema::FieldOption::Flat(FlatOption::default().dimension(16)),
            )
            .await
            .unwrap();
        assert!(readded.pending_reindex.is_empty());
    }

    /// Issue #1548: an engine built with a schema whose `pending_reindex`
    /// names a field that is not in the schema, as a `schema.toml` written
    /// before the fix can after a Destructive change and a `delete_field`,
    /// drops that name and keeps the others.
    ///
    /// The index holds a document written before, which may have lost
    /// `title`'s data and so keeps it recorded (Issue #1890).
    #[tokio::test]
    async fn build_drops_pending_reindex_names_of_fields_not_in_the_schema() {
        let storage = unlocked_memory_storage();
        let titled = || {
            Schema::builder()
                .add_field(
                    "title",
                    schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
                )
                .build()
        };
        {
            let engine = Engine::new(storage.clone(), titled()).await.unwrap();
            let doc = Document::builder().add_text("title", "alpha").build();
            engine.put_document("a", doc).await.unwrap();
            engine.commit().await.unwrap();
        }
        let mut schema = titled();
        schema.pending_reindex.insert("title".to_string());
        schema.pending_reindex.insert("embedding".to_string());
        // Issue #1890: the id goes with the name; `title` gets one at build.
        schema
            .pending_reindex_below
            .insert("embedding".to_string(), 7);

        let engine = Engine::new(storage, schema).await.unwrap();
        assert_eq!(
            engine
                .schema()
                .pending_reindex_below
                .keys()
                .collect::<Vec<_>>(),
            vec!["title"]
        );

        assert_eq!(
            engine.schema().pending_reindex,
            std::collections::BTreeSet::from(["title".to_string()])
        );
    }

    /// Issue #1890: a commit checks `pending_reindex` while a put holds the
    /// schema lock, as a server ingesting all the time has one in flight at
    /// every commit; the field whose documents were all put again leaves,
    /// and the schema without it is saved.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_commit_checks_pending_reindex_while_a_put_holds_the_schema_lock() {
        use crate::lexical::core::field::{FloatOption, IntegerOption};

        let saved = Arc::new(parking_lot::Mutex::new(None::<Schema>));
        let hook = {
            let saved = Arc::clone(&saved);
            move |schema: &Schema| {
                *saved.lock() = Some(schema.clone());
                Ok(())
            }
        };
        let schema = Schema::builder()
            .add_field(
                "n",
                schema::FieldOption::Integer(IntegerOption::default().stored(false)),
            )
            .build();
        let engine = Engine::builder(unlocked_memory_storage(), schema)
            .persist_schema_with(Arc::new(hook))
            .build()
            .await
            .unwrap();
        for i in 1..=4 {
            let doc = Document::builder().add_integer("n", i).build();
            engine.put_document(&format!("d{i}"), doc).await.unwrap();
        }
        engine.commit().await.unwrap();
        let float = schema::FieldOption::Float(FloatOption::default().stored(false));
        let reindex = UpdateFieldOptions {
            reindex: true,
            dry_run: false,
        };
        let outcome = engine.update_field("n", float, reindex).await.unwrap();
        assert_eq!(outcome.classification, schema::FieldChangeKind::Destructive);
        for i in 1..=4 {
            let doc = Document::builder().add_float("n", i as f64).build();
            engine.put_document(&format!("d{i}"), doc).await.unwrap();
        }

        let in_flight = engine.schema_change_lock.read().await;
        engine.commit().await.unwrap();
        drop(in_flight);

        assert!(engine.schema().pending_reindex.is_empty());
        let saved = saved.lock().clone().unwrap();
        assert!(saved.pending_reindex.is_empty(), "{saved:?}");
        assert!(saved.pending_reindex_below.is_empty(), "{saved:?}");
    }

    /// Issue #1875: a field recorded before a change discards its data
    /// stays recorded through a release, as a commit running meanwhile
    /// makes, while the only document below its id was put and not yet
    /// committed. The release reads the committed documents only, so the
    /// record commits first: otherwise it would count that document as
    /// gone, and a crash after the change discarded the document's data
    /// would leave a saved schema without the field.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_field_recorded_before_a_change_stays_while_an_uncommitted_document_is_below_it() {
        let text = crate::lexical::core::field::TextOption::default().stored(false);
        let schema = Schema::builder()
            .add_field("v", schema::FieldOption::Text(text))
            .build();
        let engine = Engine::new(unlocked_memory_storage(), schema)
            .await
            .unwrap();
        let doc = || Document::builder().add_text("v", "alpha").build();
        engine.put_document("d1", doc()).await.unwrap();
        engine.commit().await.unwrap();
        engine.delete_documents("d1").await.unwrap();
        engine.commit().await.unwrap();
        engine.put_document("d2", doc()).await.unwrap();

        let _schema_change = engine.schema_change_lock.write().await;
        assert_eq!(engine.record_loss_ahead("v").await.unwrap(), None);
        let released = engine.release_pending_reindex();

        assert!(released.is_empty(), "{released:?}");
        assert!(engine.schema().pending_reindex.contains("v"));
    }

    /// Issue #1079: `dry_run: true` reports the classification without
    /// mutating the schema, even for a `MetadataOnly` change.
    #[tokio::test]
    async fn test_update_field_dry_run_does_not_mutate() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field(
                "embedding",
                schema::FieldOption::Hnsw(
                    crate::vector::core::field::HnswOption::default().dimension(4),
                ),
            )
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        let mut new_option = crate::vector::core::field::HnswOption::default().dimension(4);
        new_option.default_ef_search = Some(64);

        let outcome = engine
            .update_field(
                "embedding",
                schema::FieldOption::Hnsw(new_option),
                UpdateFieldOptions {
                    dry_run: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        assert_eq!(
            outcome.classification,
            schema::FieldChangeKind::MetadataOnly
        );
        // Not applied: the schema still has the original (unset) value.
        match engine.schema().fields.get("embedding") {
            Some(schema::FieldOption::Hnsw(opt)) => assert_eq!(opt.default_ef_search, None),
            other => panic!("expected FieldOption::Hnsw, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn test_update_field_nonexistent_rejected() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let engine = Engine::new(storage, Schema::new()).await.unwrap();

        let result = engine
            .update_field(
                "nonexistent",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
                UpdateFieldOptions::default(),
            )
            .await;
        assert!(result.is_err(), "updating a nonexistent field should fail");
    }

    #[tokio::test]
    async fn test_delete_vector_field() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));

        let schema = Schema::builder()
            .add_field(
                "title",
                schema::FieldOption::Text(crate::lexical::core::field::TextOption::default()),
            )
            .build();

        let dummy_embedder = Arc::new(PrecomputedEmbedder::new());
        let per_field = PerFieldEmbedder::new(dummy_embedder);

        let engine = Engine::builder(storage, schema)
            .embedder(Arc::new(per_field))
            .build()
            .await
            .unwrap();

        // Add then delete a vector field.
        engine
            .add_field(
                "embedding",
                schema::FieldOption::Hnsw(crate::vector::core::field::HnswOption {
                    dimension: 4,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        assert!(engine.schema().fields.contains_key("embedding"));

        let updated = engine.delete_field("embedding").await.unwrap();
        assert!(!updated.fields.contains_key("embedding"));
    }

    /// Regression test for the InvertedIndexWriter `delete_document` bug
    /// where the in-memory inverted index and DocValues were not rebuilt
    /// after a buffered doc was retained out, leaving ghost postings that
    /// survived into the next flushed segment.
    ///
    /// Symptom in callers: `put_document(id, doc1)` then
    /// `put_document(id, doc2)` in the same uncommitted batch ended up
    /// with two live docs sharing the same external `_id` after commit,
    /// and `get_documents(id)` / `engine.search(`_id:id`)` returned both.
    ///
    /// Fix lives in `lexical/index/inverted/writer.rs::delete_document`:
    /// it calls `remove_pending_document` instead of doing a bare
    /// `buffered_docs.retain`.
    #[tokio::test]
    async fn test_put_document_replaces_within_uncommitted_batch() {
        use crate::data::DataValue;
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::TextOption;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field("title", FieldOption::Text(TextOption::default()))
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        let mut doc1 = crate::data::Document::new();
        doc1.fields
            .insert("title".into(), DataValue::Text("first".into()));
        engine.put_document("X", doc1).await.unwrap();

        // Second put for the same external id, BEFORE commit. The first
        // doc must be fully replaced — not appended.
        let mut doc2 = crate::data::Document::new();
        doc2.fields
            .insert("title".into(), DataValue::Text("second".into()));
        engine.put_document("X", doc2).await.unwrap();

        engine.commit().await.unwrap();

        let docs = engine.get_documents("X").await.unwrap();
        assert_eq!(
            docs.len(),
            1,
            "exactly one doc should exist for id=X after two puts in the \
             same uncommitted batch (got {} docs: {:?})",
            docs.len(),
            docs.iter()
                .map(|d| d.fields.get("title").cloned())
                .collect::<Vec<_>>(),
        );

        let title = docs[0]
            .fields
            .get("title")
            .and_then(|v| v.as_text())
            .map(String::from);
        assert_eq!(
            title.as_deref(),
            Some("second"),
            "the surviving doc must be the latest put"
        );

        let stats = engine.stats().unwrap();
        assert_eq!(
            stats.document_count, 1,
            "engine.stats().document_count must agree with get_documents",
        );
    }

    /// Regression test for the same bug under a heavier put-pattern that
    /// mirrors the `laurus-wasm/examples/geo3d/` workload: put many docs,
    /// many of them carrying the same external id, in a single
    /// uncommitted batch.
    ///
    /// Before the fix, the engine reported `document_count` equal to the
    /// raw put count (with duplicates) instead of the unique-id count.
    #[tokio::test]
    async fn test_put_document_dedupes_duplicate_ids_in_batch() {
        use crate::data::DataValue;
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::TextOption;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field("title", FieldOption::Text(TextOption::default()))
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        // 10 unique ids, each put 3 times in a row before commit.
        for i in 0..10 {
            for rev in 0..3 {
                let mut doc = crate::data::Document::new();
                doc.fields
                    .insert("title".into(), DataValue::Text(format!("id{i}-rev{rev}")));
                engine.put_document(&format!("id{i}"), doc).await.unwrap();
            }
        }

        engine.commit().await.unwrap();

        let stats = engine.stats().unwrap();
        assert_eq!(
            stats.document_count, 10,
            "exactly 10 unique docs should be live; the 20 redundant puts \
             must have been replaced, not accumulated"
        );

        // Each id should resolve to exactly one doc — the last put wins.
        for i in 0..10 {
            let docs = engine.get_documents(&format!("id{i}")).await.unwrap();
            assert_eq!(docs.len(), 1, "id{i} should resolve to a single doc");
            let title = docs[0]
                .fields
                .get("title")
                .and_then(|v| v.as_text())
                .map(String::from);
            assert_eq!(
                title.as_deref(),
                Some(format!("id{i}-rev2").as_str()),
                "id{i} should retain the last put's title"
            );
        }
    }

    /// Build a `(id, doc)` batch entry with a single `title` text field, for
    /// the `put_documents` / `add_documents` tests below.
    fn batch_entry(id: &str, title: &str) -> (String, crate::data::Document) {
        use crate::data::DataValue;
        let mut doc = crate::data::Document::new();
        doc.fields
            .insert("title".into(), DataValue::Text(title.into()));
        (id.to_string(), doc)
    }

    /// Build an engine over `MemoryStorage` with a single `title` text field,
    /// for the `put_documents` / `add_documents` tests below.
    async fn title_only_engine() -> Engine {
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::TextOption;
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field("title", FieldOption::Text(TextOption::default()))
            .build();
        Engine::new(storage, schema).await.unwrap()
    }

    /// #551: an empty batch is a no-op — no WAL activity, no error.
    #[tokio::test]
    async fn test_put_documents_empty_batch_is_noop() {
        let engine = title_only_engine().await;
        engine.put_documents(Vec::new()).await.unwrap();
        engine.add_documents(Vec::new()).await.unwrap();
        assert!(
            !engine.log.wal_is_dirty(),
            "an empty batch must not leave unsynced WAL bytes"
        );
        assert_eq!(engine.stats().unwrap().document_count, 0);
    }

    /// #551: `put_documents` must produce exactly the same final state as the
    /// equivalent sequence of singular `put_document` calls.
    #[tokio::test]
    async fn test_put_documents_matches_sequential_puts() {
        let batch_engine = title_only_engine().await;
        let sequential_engine = title_only_engine().await;

        let docs: Vec<_> = (0..20)
            .map(|i| batch_entry(&format!("id{i}"), &format!("title-{i}")))
            .collect();

        for (id, doc) in docs.clone() {
            sequential_engine.put_document(&id, doc).await.unwrap();
        }
        batch_engine.put_documents(docs).await.unwrap();

        batch_engine.commit().await.unwrap();
        sequential_engine.commit().await.unwrap();

        assert_eq!(
            batch_engine.stats().unwrap().document_count,
            sequential_engine.stats().unwrap().document_count,
        );
        for i in 0..20 {
            let batch_docs = batch_engine.get_documents(&format!("id{i}")).await.unwrap();
            let seq_docs = sequential_engine
                .get_documents(&format!("id{i}"))
                .await
                .unwrap();
            assert_eq!(batch_docs.len(), 1, "id{i} must resolve to one doc");
            assert_eq!(
                batch_docs[0].fields.get("title"),
                seq_docs[0].fields.get("title"),
                "id{i} must carry the same title on both paths"
            );
        }
    }

    /// #551: duplicate external ids **within one batch** must dedup exactly
    /// like the same puts issued sequentially (last occurrence wins) — the
    /// batch mirror of `test_put_document_dedupes_duplicate_ids_in_batch`.
    #[tokio::test]
    async fn test_put_documents_dedupes_duplicate_ids_in_batch() {
        let engine = title_only_engine().await;

        // 10 unique ids × 3 revisions interleaved in a single batch call.
        let mut docs = Vec::new();
        for rev in 0..3 {
            for i in 0..10 {
                docs.push(batch_entry(&format!("id{i}"), &format!("id{i}-rev{rev}")));
            }
        }
        engine.put_documents(docs).await.unwrap();
        engine.commit().await.unwrap();

        assert_eq!(
            engine.stats().unwrap().document_count,
            10,
            "exactly 10 unique docs should be live after in-batch dedup"
        );
        for i in 0..10 {
            let docs = engine.get_documents(&format!("id{i}")).await.unwrap();
            assert_eq!(docs.len(), 1, "id{i} should resolve to a single doc");
            let title = docs[0]
                .fields
                .get("title")
                .and_then(|v| v.as_text())
                .map(String::from);
            assert_eq!(
                title.as_deref(),
                Some(format!("id{i}-rev2").as_str()),
                "id{i} must retain the last occurrence in the batch"
            );
        }
    }

    /// #551: `add_documents` never delete-firsts, so repeating an id within
    /// one batch legitimately accumulates chunks.
    #[tokio::test]
    async fn test_add_documents_same_id_creates_chunks() {
        let engine = title_only_engine().await;

        let docs: Vec<_> = (0..4)
            .map(|i| batch_entry("doc", &format!("chunk-{i}")))
            .collect();
        engine.add_documents(docs).await.unwrap();
        engine.commit().await.unwrap();

        let chunks = engine.get_documents("doc").await.unwrap();
        assert_eq!(
            chunks.len(),
            4,
            "all four chunks sharing the external id must be live"
        );
    }

    /// #551: fail-fast semantics — the batch stops at the first failing doc,
    /// reports its position/id and the applied count, and the applied prefix
    /// stays NRT-visible (no rollback).
    #[tokio::test]
    async fn test_put_documents_failfast_reports_index_and_applied() {
        use crate::engine::schema::{DynamicFieldPolicy, FieldOption};
        use crate::lexical::core::field::TextOption;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field("title", FieldOption::Text(TextOption::default()))
            .dynamic_field_policy(DynamicFieldPolicy::Strict)
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        // Docs 0-2 are fine; doc 3 carries an undeclared field, which the
        // Strict policy rejects in apply_dynamic_schema (before any WAL /
        // store mutation for that doc).
        let mut docs: Vec<_> = (0..3)
            .map(|i| batch_entry(&format!("ok{i}"), &format!("title-{i}")))
            .collect();
        let mut bad = crate::data::Document::new();
        bad.fields.insert(
            "undeclared".into(),
            crate::data::DataValue::Text("boom".into()),
        );
        docs.push(("bad".to_string(), bad));
        docs.push(batch_entry("never", "never-applied"));

        let err = engine
            .put_documents(docs)
            .await
            .expect_err("Strict policy must fail the batch at doc 3");
        match err {
            crate::error::LaurusError::BatchIngest {
                failed_index,
                failed_id,
                applied,
                ..
            } => {
                assert_eq!(failed_index, 3);
                assert_eq!(failed_id, "bad");
                assert_eq!(applied, 3);
            }
            other => panic!("expected BatchIngest, got: {other}"),
        }
        assert!(
            !engine.log.wal_is_dirty(),
            "the applied prefix must be flushed durable on the error path"
        );

        // The applied prefix must be live (NRT) — doc 4 must not have been
        // attempted.
        for i in 0..3 {
            let docs = engine.get_documents(&format!("ok{i}")).await.unwrap();
            assert_eq!(docs.len(), 1, "applied doc ok{i} must stay visible");
        }
        assert!(
            engine.get_documents("never").await.unwrap().is_empty(),
            "docs after the failing one must not be applied"
        );
    }

    /// #551: under the default `PerRecord` policy a batch of N docs must fsync
    /// the WAL exactly once (deferred-fsync scope), not once per record, and
    /// leave nothing unsynced.
    #[tokio::test]
    async fn test_put_documents_single_wal_fsync_per_batch() {
        let engine = title_only_engine().await;

        // Prime the WAL writer so the sync counter exists, then baseline it.
        engine
            .put_document("prime", batch_entry("prime", "prime").1)
            .await
            .unwrap();
        let baseline = engine.log.wal_sync_count();

        let docs: Vec<_> = (0..50)
            .map(|i| batch_entry(&format!("id{i}"), &format!("title-{i}")))
            .collect();
        engine.put_documents(docs).await.unwrap();

        assert_eq!(
            engine.log.wal_sync_count(),
            baseline + 1,
            "a 50-doc batch must amortize to exactly one WAL fsync"
        );
        assert!(
            !engine.log.wal_is_dirty(),
            "the batch-end flush must leave no unsynced WAL bytes"
        );
    }

    /// Issues #551 and #2062: a singular write is durable when it is
    /// acknowledged, and with it the records other writes left unsynced, such
    /// as those of a batch in flight. A delete that finds nothing is no
    /// exception: another delete of the id may be why, whose record a crash
    /// would lose otherwise.
    #[tokio::test]
    async fn a_singular_write_is_durable_when_it_is_acknowledged() {
        let engine = title_only_engine().await;
        let foreign = |i: usize| {
            let doc = batch_entry("foreign", "foreign").1;
            engine
                .log
                .record_put(&format!("foreign{i}"), &doc, &[])
                .unwrap();
            assert!(engine.log.wal_is_dirty(), "the batch's record is unsynced");
        };

        foreign(0);
        engine
            .put_document("a", batch_entry("a", "a").1)
            .await
            .unwrap();
        assert!(!engine.log.wal_is_dirty(), "a put must be synced");

        foreign(1);
        engine
            .add_document("b", batch_entry("b", "b").1)
            .await
            .unwrap();
        assert!(!engine.log.wal_is_dirty(), "an add must be synced");

        foreign(2);
        engine.delete_documents("a").await.unwrap();
        assert!(!engine.log.wal_is_dirty(), "a delete must be synced");

        foreign(3);
        engine.delete_documents("a").await.unwrap();
        assert!(
            !engine.log.wal_is_dirty(),
            "a delete that finds nothing must sync what it saw"
        );
    }

    /// #828: updating many docs that are still in the uncommitted buffer must
    /// stay correct while the replaced versions' postings stay in the buffer.
    /// Each update goes through `delete_documents` →
    /// `delete_document(old_buffered_id)` → `remove_pending_document`, which
    /// leaves them for the flush to skip (Issue #2055). After
    /// commit, every external id must resolve to exactly its latest version and
    /// the live doc count must equal the number of unique ids (no ghosts from
    /// the superseded buffered versions).
    #[tokio::test]
    async fn test_put_document_update_many_before_commit() {
        use crate::data::DataValue;
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::TextOption;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field("title", FieldOption::Text(TextOption::default()))
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        let n = 200usize;

        // Phase 1: add N distinct docs into one uncommitted buffer.
        for i in 0..n {
            let mut doc = crate::data::Document::new();
            doc.fields
                .insert("title".into(), DataValue::Text(format!("v0-{i}")));
            engine.put_document(&format!("id{i}"), doc).await.unwrap();
        }

        // Phase 2: update every one of them BEFORE committing. Each update hits
        // the deferred-rebuild path (the old version is still buffered).
        for i in 0..n {
            let mut doc = crate::data::Document::new();
            doc.fields
                .insert("title".into(), DataValue::Text(format!("v1-{i}")));
            engine.put_document(&format!("id{i}"), doc).await.unwrap();
        }

        engine.commit().await.unwrap();

        let stats = engine.stats().unwrap();
        assert_eq!(
            stats.document_count, n as u64,
            "every external id must collapse to exactly one live doc after the \
             pre-commit updates (no ghost versions from the deferred rebuild)"
        );

        // Each id resolves to exactly one doc carrying the updated content.
        for i in [0usize, 1, n / 2, n - 1] {
            let docs = engine.get_documents(&format!("id{i}")).await.unwrap();
            assert_eq!(docs.len(), 1, "id{i} must resolve to a single doc");
            let title = docs[0]
                .fields
                .get("title")
                .and_then(|v| v.as_text())
                .map(String::from);
            assert_eq!(
                title.as_deref(),
                Some(format!("v1-{i}").as_str()),
                "id{i} must carry the updated (v1) content after commit"
            );
        }
    }

    /// Regression test for the geo3d demo's "departure + re-arrival"
    /// pattern: put → commit → delete → commit → put-with-same-id →
    /// commit. The post-commit search must return exactly one doc and
    /// `engine.stats().document_count` must agree.
    ///
    /// This exercises the path where the previous version of the
    /// document is in a *committed* segment (not the writer buffer)
    /// when the next put runs `delete_documents` internally — which
    /// is what happens when an aircraft drops out of an
    /// `airplanes.live` snapshot and re-enters on a later refresh.
    #[tokio::test]
    async fn test_put_document_replaces_after_delete_across_commits() {
        use crate::data::DataValue;
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::TextOption;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field("title", FieldOption::Text(TextOption::default()))
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        // Round 1: put + commit so the doc lives in a flushed segment.
        let mut doc1 = crate::data::Document::new();
        doc1.fields
            .insert("title".into(), DataValue::Text("first".into()));
        engine.put_document("X", doc1).await.unwrap();
        engine.commit().await.unwrap();

        // Round 2: delete + commit so the previous version is
        // soft-deleted in the segment.
        engine.delete_documents("X").await.unwrap();
        engine.commit().await.unwrap();
        assert!(
            engine.get_documents("X").await.unwrap().is_empty(),
            "after delete + commit, get_documents must return empty"
        );

        // Round 3: re-arrival with the same external id. The new put
        // must produce a single live doc; the soft-deleted segment
        // version must not resurface.
        let mut doc2 = crate::data::Document::new();
        doc2.fields
            .insert("title".into(), DataValue::Text("second".into()));
        engine.put_document("X", doc2).await.unwrap();
        engine.commit().await.unwrap();

        let docs = engine.get_documents("X").await.unwrap();
        assert_eq!(
            docs.len(),
            1,
            "exactly one doc should exist for id=X after departure + re-arrival"
        );
        assert_eq!(
            docs[0]
                .fields
                .get("title")
                .and_then(|v| v.as_text())
                .map(String::from)
                .as_deref(),
            Some("second"),
            "the surviving doc must be the latest put"
        );

        let stats = engine.stats().unwrap();
        assert_eq!(
            stats.document_count, 1,
            "engine.stats().document_count must agree with get_documents \
             across the departure + re-arrival cycle"
        );
    }

    /// Issue #1420 — a put finds the previous version of its id in the
    /// segments' term dictionaries rather than through a search. With the
    /// earlier versions spread over many sealed segments, re-putting an id
    /// must still replace its one live version, before and after the commit.
    #[tokio::test]
    async fn test_put_document_replaces_a_version_among_many_sealed_segments() {
        use crate::data::DataValue;
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::TextOption;

        let title = |text: &str| {
            let mut doc = crate::data::Document::new();
            doc.fields
                .insert("title".into(), DataValue::Text(text.into()));
            doc
        };
        let title_of = |docs: &[crate::data::Document]| -> Vec<String> {
            docs.iter()
                .filter_map(|doc| doc.fields.get("title").and_then(|v| v.as_text()))
                .map(String::from)
                .collect()
        };

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field("title", FieldOption::Text(TextOption::default()))
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        // One sealed segment per id: "id0" in the first, "id6" in the middle.
        for i in 0..12 {
            engine
                .put_document(&format!("id{i}"), title(&format!("v1 of id{i}")))
                .await
                .unwrap();
            engine.commit().await.unwrap();
        }

        engine
            .put_document("id0", title("v2 of id0"))
            .await
            .unwrap();
        engine
            .put_document("id6", title("v2 of id6"))
            .await
            .unwrap();
        for (id, expected) in [("id0", "v2 of id0"), ("id6", "v2 of id6")] {
            assert_eq!(
                title_of(&engine.get_documents(id).await.unwrap()),
                vec![expected.to_string()],
                "before the commit, {id} must have only its new version"
            );
        }

        engine.commit().await.unwrap();
        for (id, expected) in [
            ("id0", "v2 of id0"),
            ("id6", "v2 of id6"),
            ("id11", "v1 of id11"),
        ] {
            assert_eq!(
                title_of(&engine.get_documents(id).await.unwrap()),
                vec![expected.to_string()],
                "after the commit, {id} must have exactly one version"
            );
        }
        assert_eq!(engine.stats().unwrap().document_count, 12);
    }

    /// Regression test for the geo3d-side stale-id bug: spatial queries
    /// (BKD-backed: Geo / Geo3d) used to return soft-deleted docs
    /// because the BKD tree itself does not consult the segment
    /// deletion bitmap. The fix lives in the
    /// `lexical/query/geo3d.rs::*::find_matches` helpers (and the 2D
    /// counterparts in `lexical/query/geo.rs`), which now skip
    /// `reader.is_deleted(doc_id)` hits.
    ///
    /// Steps:
    ///   1. Put a doc with a geo3d position, commit.
    ///   2. Run `geo3d_bbox(...)` over a region containing the point —
    ///      should find 1 hit (sanity check).
    ///   3. Delete the doc, commit. The BKD tree still contains the
    ///      point until a merge, but the deletion bitmap is set.
    ///   4. Run the same `geo3d_bbox(...)` query — must find 0 hits.
    #[tokio::test]
    async fn test_geo3d_query_filters_soft_deleted_docs() {
        use crate::data::DataValue;
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::Geo3dOption;
        use crate::lexical::search::searcher::LexicalSearchQuery;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field("position", FieldOption::Geo3d(Geo3dOption::default()))
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        // Tokyo Tower in ECEF (approx).
        let mut doc = crate::data::Document::new();
        doc.fields.insert(
            "position".into(),
            DataValue::GeoEcef(crate::data::GeoEcefPoint::new(
                -3955182.0, 3350553.0, 3700276.0,
            )),
        );
        engine.put_document("FW52", doc).await.unwrap();
        engine.commit().await.unwrap();

        // Sanity check: a wide bbox around the point matches it.
        let bbox_dsl = "position:geo3d_bbox(-3956000.0, 3349000.0, 3699000.0, \
                       -3954000.0, 3352000.0, 3702000.0)";
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from(bbox_dsl))
            .limit(10)
            .build();
        let before = engine.search(request).await.unwrap().results;
        assert_eq!(before.len(), 1, "live doc should match the bbox");

        // Delete + commit. The doc is soft-deleted in the segment but
        // its BKD entry stays in place until merge.
        engine.delete_documents("FW52").await.unwrap();
        engine.commit().await.unwrap();

        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from(bbox_dsl))
            .limit(10)
            .build();
        let after = engine.search(request).await.unwrap().results;
        assert_eq!(
            after.len(),
            0,
            "soft-deleted doc must NOT be returned by geo3d_bbox \
             (BKD entry survives in-tree until merge)",
        );

        // Same expectation for geo3d_nearest.
        let nearest_dsl = "position:geo3d_nearest(-3955182.0, 3350553.0, 3700276.0, 5)";
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from(nearest_dsl))
            .limit(10)
            .build();
        let after_nearest = engine.search(request).await.unwrap().results;
        assert_eq!(
            after_nearest.len(),
            0,
            "soft-deleted doc must NOT be returned by geo3d_nearest",
        );

        // And for geo3d_distance.
        let distance_dsl = "position:geo3d_distance(-3955182.0, 3350553.0, 3700276.0, 100000.0)";
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from(distance_dsl))
            .limit(10)
            .build();
        let after_distance = engine.search(request).await.unwrap().results;
        assert_eq!(
            after_distance.len(),
            0,
            "soft-deleted doc must NOT be returned by geo3d_distance",
        );
    }

    /// Regression test for #480 (`e7c206ad`): the per-segment fanout
    /// path in [`InvertedIndexSearcher::search_with_collector_parallel`]
    /// wraps each segment in a [`PerSegmentReaderView`] that did not
    /// override `get_bkd_tree`, so the trait default (`Ok(None)`)
    /// silently disabled every BKD-backed query (geo / geo3d / numeric
    /// range) once an index accumulated two or more segments. Reported
    /// in production via the `laurus-wasm/examples/geo3d` demo, where
    /// the second auto-refresh commit added a second segment and every
    /// subsequent `geo3d_nearest` returned 0 hits.
    ///
    /// Steps:
    ///   1. Put one doc, commit — segment 0.
    ///   2. Put another doc, commit — segment 1. Reader now has
    ///      `segment_count() == 2`, the fanout condition triggers.
    ///   3. Run `geo3d_distance(...)` over a sphere covering both
    ///      points — must find 2 hits, NOT 0.
    #[tokio::test]
    async fn test_geo3d_distance_multi_segment_returns_hits() {
        use crate::data::DataValue;
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::Geo3dOption;
        use crate::lexical::search::searcher::LexicalSearchQuery;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field("position", FieldOption::Geo3d(Geo3dOption::default()))
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        // Two distinct ECEF points roughly 50 km apart near Tokyo.
        let mut doc_a = crate::data::Document::new();
        doc_a.fields.insert(
            "position".into(),
            DataValue::GeoEcef(crate::data::GeoEcefPoint::new(
                -3955182.0, 3350553.0, 3700276.0,
            )),
        );
        engine.put_document("A", doc_a).await.unwrap();
        engine.commit().await.unwrap();

        let mut doc_b = crate::data::Document::new();
        doc_b.fields.insert(
            "position".into(),
            DataValue::GeoEcef(crate::data::GeoEcefPoint::new(
                -3960000.0, 3350000.0, 3700000.0,
            )),
        );
        engine.put_document("B", doc_b).await.unwrap();
        engine.commit().await.unwrap();

        // 100 km sphere covers both points. With the bug, fanout makes
        // this return 0 because PerSegmentReaderView.get_bkd_tree falls
        // through to the trait default `Ok(None)`.
        let dsl = "position:geo3d_distance(-3957000.0, 3350000.0, 3700000.0, 100000.0)";
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from(dsl))
            .limit(10)
            .build();
        let hits = engine.search(request).await.unwrap().results;
        assert_eq!(
            hits.len(),
            2,
            "geo3d_distance must find both docs across two segments; \
             got {} (bug: per-segment fanout drops BKD-backed queries)",
            hits.len()
        );
    }

    /// Regression test for #480: same as
    /// [`test_geo3d_distance_multi_segment_returns_hits`] but for
    /// `geo3d_nearest`, which is the query path the demo exercises. Since
    /// Issue #1869 this query runs on the whole reader, whose BKD tree joins
    /// the segments' trees, instead of through the per-segment fanout.
    #[tokio::test]
    async fn test_geo3d_nearest_multi_segment_returns_hits() {
        use crate::data::DataValue;
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::Geo3dOption;
        use crate::lexical::search::searcher::LexicalSearchQuery;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field("position", FieldOption::Geo3d(Geo3dOption::default()))
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        let mut doc_a = crate::data::Document::new();
        doc_a.fields.insert(
            "position".into(),
            DataValue::GeoEcef(crate::data::GeoEcefPoint::new(
                -3955182.0, 3350553.0, 3700276.0,
            )),
        );
        engine.put_document("A", doc_a).await.unwrap();
        engine.commit().await.unwrap();

        let mut doc_b = crate::data::Document::new();
        doc_b.fields.insert(
            "position".into(),
            DataValue::GeoEcef(crate::data::GeoEcefPoint::new(
                -3960000.0, 3350000.0, 3700000.0,
            )),
        );
        engine.put_document("B", doc_b).await.unwrap();
        engine.commit().await.unwrap();

        let dsl = "position:geo3d_nearest(-3957000.0, 3350000.0, 3700000.0, 5)";
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from(dsl))
            .limit(10)
            .build();
        let hits = engine.search(request).await.unwrap().results;
        assert_eq!(
            hits.len(),
            2,
            "geo3d_nearest must find both docs across two segments; \
             got {} (bug: the reader returns no BKD tree for them)",
            hits.len()
        );
    }

    /// Regression test for #480 on numeric range queries. Same
    /// underlying cause — BKD-backed query through the fanout view.
    #[tokio::test]
    async fn test_numeric_range_multi_segment_returns_hits() {
        use crate::data::DataValue;
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::IntegerOption;
        use crate::lexical::search::searcher::LexicalSearchQuery;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field("score", FieldOption::Integer(IntegerOption::default()))
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        let mut doc_a = crate::data::Document::new();
        doc_a.fields.insert("score".into(), DataValue::Int64(10));
        engine.put_document("A", doc_a).await.unwrap();
        engine.commit().await.unwrap();

        let mut doc_b = crate::data::Document::new();
        doc_b.fields.insert("score".into(), DataValue::Int64(20));
        engine.put_document("B", doc_b).await.unwrap();
        engine.commit().await.unwrap();

        let dsl = "score:[5 TO 25]";
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from(dsl))
            .limit(10)
            .build();
        let hits = engine.search(request).await.unwrap().results;
        assert_eq!(
            hits.len(),
            2,
            "numeric range query must find both docs across two \
             segments; got {} (bug: per-segment fanout drops BKD tree)",
            hits.len()
        );
    }

    /// Regression for #1179: the documented `date:{2024-01-01 TO 2024-12-31}`
    /// DSL form used to parse into a literal `TermQuery` and return nothing.
    /// It must now reach the field's BKD tree across segments.
    #[tokio::test]
    async fn test_datetime_range_dsl_multi_segment_returns_hits() {
        use crate::data::DataValue;
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::DateTimeOption;
        use crate::lexical::search::searcher::LexicalSearchQuery;
        use chrono::TimeZone;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field("date", FieldOption::DateTime(DateTimeOption::default()))
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        let put = |id: &'static str, y: i32, m: u32| {
            let mut doc = crate::data::Document::new();
            doc.fields.insert(
                "date".into(),
                DataValue::DateTime(chrono::Utc.with_ymd_and_hms(y, m, 1, 0, 0, 0).unwrap()),
            );
            (id, doc)
        };
        let (id, doc) = put("A", 2024, 3);
        engine.put_document(id, doc).await.unwrap();
        engine.commit().await.unwrap();
        let (id, doc) = put("B", 2024, 9);
        engine.put_document(id, doc).await.unwrap();
        let (id, doc) = put("C", 2025, 3);
        engine.put_document(id, doc).await.unwrap();
        engine.commit().await.unwrap();

        let search = |dsl: &str| {
            crate::engine::search::SearchRequestBuilder::new()
                .lexical_query(LexicalSearchQuery::from(dsl))
                .limit(10)
                .build()
        };
        let hits = engine
            .search(search("date:{2024-01-01 TO 2024-12-31}"))
            .await
            .unwrap()
            .results;
        assert_eq!(
            hits.len(),
            2,
            "date range must find both 2024 docs across two segments; got {}",
            hits.len()
        );
        let hits = engine
            .search(search("date:[2024-06-01 TO 2024-12-31]"))
            .await
            .unwrap()
            .results;
        assert_eq!(hits.len(), 1);
    }

    /// Build an engine with `body` (text) + `popularity` (integer) and
    /// four docs whose popularity order differs from doc order (#942).
    async fn options_test_engine() -> Engine {
        use crate::data::DataValue;
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::{IntegerOption, TextOption};

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field("body", FieldOption::Text(TextOption::default()))
            .add_field("popularity", FieldOption::Integer(IntegerOption::default()))
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        for (id, popularity) in [("A", 30i64), ("B", 10), ("C", 40), ("D", 20)] {
            let mut doc = crate::data::Document::new();
            doc.fields
                .insert("body".into(), DataValue::Text("alpha".into()));
            doc.fields
                .insert("popularity".into(), DataValue::Int64(popularity));
            engine.put_document(id, doc).await.unwrap();
        }
        engine.commit().await.unwrap();
        engine
    }

    /// Issue #2043: a search with no vector side runs its lexical search on
    /// the thread that called it, not on a rayon worker that has to wake.
    /// The hook is the thread's own.
    #[tokio::test]
    async fn a_lexical_search_runs_on_the_calling_thread() {
        use crate::lexical::search::searcher::LexicalSearchQuery;

        let engine = options_test_engine().await;
        let ran = std::rc::Rc::new(std::cell::Cell::new(false));
        crate::lexical::store::test_hooks::set_in_search({
            let ran = ran.clone();
            move || ran.set(true)
        });
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("body:alpha"))
            .limit(4)
            .build();
        let hits = engine.search(request).await.unwrap().results;
        assert_eq!(hits.len(), 4);
        assert!(ran.get(), "the lexical search ran on another thread");
    }

    /// #942 regression: `SearchRequestBuilder::sort_by` must take effect
    /// through `Engine::search` — it used to be a silent no-op because
    /// the execution path rebuilt the lexical request without params.
    #[tokio::test]
    async fn test_engine_search_honors_sort_by() {
        use crate::lexical::search::searcher::{LexicalSearchQuery, SortField, SortOrder};

        let engine = options_test_engine().await;

        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("body:alpha"))
            .sort_by(SortField::Field {
                name: "popularity".into(),
                order: SortOrder::Desc,
            })
            .limit(4)
            .build();
        let hits = engine.search(request).await.unwrap().results;

        let ids: Vec<&str> = hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["C", "A", "D", "B"],
            "results must be ordered by popularity desc, not by score"
        );
    }

    /// #942 regression: `lexical_min_score` must take effect through
    /// `Engine::search`.
    #[tokio::test]
    async fn test_engine_search_honors_min_score() {
        use crate::lexical::search::searcher::LexicalSearchQuery;

        let engine = options_test_engine().await;

        let baseline = engine
            .search(
                crate::engine::search::SearchRequestBuilder::new()
                    .lexical_query(LexicalSearchQuery::from("body:alpha"))
                    .limit(4)
                    .build(),
            )
            .await
            .unwrap()
            .results;
        assert_eq!(baseline.len(), 4);
        let max_score = baseline
            .iter()
            .map(|h| h.score)
            .fold(f32::NEG_INFINITY, f32::max);

        // A threshold above every real score must exclude everything.
        let filtered = engine
            .search(
                crate::engine::search::SearchRequestBuilder::new()
                    .lexical_query(LexicalSearchQuery::from("body:alpha"))
                    .lexical_min_score(max_score + 1.0)
                    .limit(4)
                    .build(),
            )
            .await
            .unwrap()
            .results;
        assert!(
            filtered.is_empty(),
            "min_score above every score must exclude all hits; got {}",
            filtered.len()
        );
    }

    /// #942: `lexical_parallel` must be honored and produce the same
    /// result set as the serial path (wiring equality gate).
    #[tokio::test]
    async fn test_engine_search_parallel_matches_serial() {
        use crate::lexical::search::searcher::LexicalSearchQuery;

        let engine = options_test_engine().await;

        let mut serial_ids: Vec<String> = engine
            .search(
                crate::engine::search::SearchRequestBuilder::new()
                    .lexical_query(LexicalSearchQuery::from("body:alpha"))
                    .lexical_parallel(false)
                    .limit(4)
                    .build(),
            )
            .await
            .unwrap()
            .results
            .iter()
            .map(|h| h.id.clone())
            .collect();
        let mut parallel_ids: Vec<String> = engine
            .search(
                crate::engine::search::SearchRequestBuilder::new()
                    .lexical_query(LexicalSearchQuery::from("body:alpha"))
                    .lexical_parallel(true)
                    .limit(4)
                    .build(),
            )
            .await
            .unwrap()
            .results
            .iter()
            .map(|h| h.id.clone())
            .collect();
        serial_ids.sort();
        parallel_ids.sort();
        assert_eq!(serial_ids, parallel_ids);
    }

    /// Combined regression test: per-segment fanout must restore BKD
    /// query hits (#480 fix) AND continue to filter out soft-deleted
    /// hits within each segment (#400 fix). Without per-segment
    /// deletion filtering in `PerSegmentReaderView::get_bkd_tree`,
    /// the #480 fix would re-introduce the #400 ghost-hit regression.
    #[tokio::test]
    async fn test_geo3d_distance_multi_segment_filters_deleted() {
        use crate::data::DataValue;
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::Geo3dOption;
        use crate::lexical::search::searcher::LexicalSearchQuery;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field("position", FieldOption::Geo3d(Geo3dOption::default()))
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        // Segment 0: two docs near Tokyo.
        for id in &["A", "B"] {
            let mut doc = crate::data::Document::new();
            doc.fields.insert(
                "position".into(),
                DataValue::GeoEcef(crate::data::GeoEcefPoint::new(
                    -3955182.0, 3350553.0, 3700276.0,
                )),
            );
            engine.put_document(id, doc).await.unwrap();
        }
        engine.commit().await.unwrap();

        // Soft-delete A in segment 0 and commit so segment 0 carries
        // a deletion bitmap when the fanout view consults it.
        engine.delete_documents("A").await.unwrap();
        engine.commit().await.unwrap();

        // Segment 1: one new doc.
        let mut doc_c = crate::data::Document::new();
        doc_c.fields.insert(
            "position".into(),
            DataValue::GeoEcef(crate::data::GeoEcefPoint::new(
                -3960000.0, 3350000.0, 3700000.0,
            )),
        );
        engine.put_document("C", doc_c).await.unwrap();
        engine.commit().await.unwrap();

        let dsl = "position:geo3d_distance(-3957000.0, 3350000.0, 3700000.0, 100000.0)";
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from(dsl))
            .limit(10)
            .build();
        let hits = engine.search(request).await.unwrap().results;
        assert_eq!(
            hits.len(),
            2,
            "must return live docs B and C across two segments; \
             got {} (regression: either #480 fanout BKD or #400 \
             per-segment deletion filter)",
            hits.len()
        );
    }

    // ---- #890 CommitPolicy (auto-commit) gates ----

    /// Build a `title`-only engine with the given auto-commit policy, returning
    /// the engine plus a handle to the root storage so tests can observe the
    /// WAL file directly. The WAL lives at `engine.wal` on the root storage;
    /// the commit ladder truncates it to zero bytes, so [`wal_bytes`] is a
    /// side-effect-free "are there uncommitted records?" probe.
    async fn commit_policy_engine(policy: CommitPolicy) -> (Engine, Arc<dyn Storage>) {
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::TextOption;
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field("title", FieldOption::Text(TextOption::default()))
            .build();
        let engine = Engine::builder(storage.clone(), schema)
            .commit_policy(policy)
            .build()
            .await
            .unwrap();
        (engine, storage)
    }

    /// Bytes in the WAL file: `0` right after a commit (the ladder truncates
    /// the WAL) or before the first append; `> 0` while uncommitted records are
    /// buffered.
    fn wal_bytes(storage: &Arc<dyn Storage>) -> u64 {
        storage.file_size("engine.wal").unwrap_or(0)
    }

    fn title_doc(title: &str) -> Document {
        Document::builder().add_text("title", title).build()
    }

    /// #890: `EveryDocs(n)` auto-commits after exactly every n-th applied
    /// document — the WAL is truncated right after each n-th put and non-empty
    /// in between (a deterministic commit-boundary counter).
    #[tokio::test]
    async fn every_docs_commits_at_exact_multiples() {
        let (engine, storage) = commit_policy_engine(CommitPolicy::EveryDocs(3)).await;
        for i in 1..=7u64 {
            engine
                .put_document(&format!("d{i}"), title_doc("x"))
                .await
                .unwrap();
            if i % 3 == 0 {
                assert_eq!(
                    wal_bytes(&storage),
                    0,
                    "an auto-commit must truncate the WAL at doc {i}"
                );
            } else {
                assert!(
                    wal_bytes(&storage) > 0,
                    "docs between commit points stay uncommitted (doc {i})"
                );
            }
        }
    }

    /// #890: within a batch the auto-commit fires every n documents *inside*
    /// the call (chunked), not once at the end. `EveryDocs(3)` over 7 docs
    /// commits at docs 3 and 6, leaving exactly the 1-document remainder
    /// uncommitted — a single end-of-batch commit would empty the WAL entirely.
    #[tokio::test]
    async fn every_docs_commits_within_batch() {
        let (engine, storage) = commit_policy_engine(CommitPolicy::EveryDocs(3)).await;
        let docs: Vec<_> = (1..=7u64)
            .map(|i| batch_entry(&format!("d{i}"), "x"))
            .collect();
        engine.put_documents(docs).await.unwrap();
        assert!(
            wal_bytes(&storage) > 0,
            "chunked auto-commit must leave the 1-doc remainder uncommitted; \
             an empty WAL would mean a single end-of-batch commit instead"
        );

        // A clean multiple leaves nothing uncommitted (both chunks committed).
        let (engine2, storage2) = commit_policy_engine(CommitPolicy::EveryDocs(3)).await;
        let docs2: Vec<_> = (1..=6u64)
            .map(|i| batch_entry(&format!("d{i}"), "x"))
            .collect();
        engine2.put_documents(docs2).await.unwrap();
        assert_eq!(
            wal_bytes(&storage2),
            0,
            "6 docs at EveryDocs(3) commits both chunks, leaving an empty WAL"
        );
    }

    /// #890: `EveryDocs(0)` disables auto-commit (equivalent to `Manual`).
    #[tokio::test]
    async fn every_docs_zero_is_manual() {
        let (engine, storage) = commit_policy_engine(CommitPolicy::EveryDocs(0)).await;
        for i in 1..=5u64 {
            engine
                .put_document(&format!("d{i}"), title_doc("x"))
                .await
                .unwrap();
        }
        assert!(wal_bytes(&storage) > 0, "EveryDocs(0) must not auto-commit");
        engine.commit().await.unwrap();
        assert_eq!(
            wal_bytes(&storage),
            0,
            "an explicit commit still truncates the WAL"
        );
    }

    /// #890: the default policy is `Manual` — no auto-commit until the caller
    /// commits explicitly.
    #[tokio::test]
    async fn manual_default_no_autocommit() {
        assert_eq!(CommitPolicy::default(), CommitPolicy::Manual);
        let (engine, storage) = commit_policy_engine(CommitPolicy::Manual).await;
        for i in 1..=5u64 {
            engine
                .put_document(&format!("d{i}"), title_doc("x"))
                .await
                .unwrap();
        }
        assert!(wal_bytes(&storage) > 0, "Manual must never auto-commit");
    }

    /// #890: a manual commit between auto-commits resets the counter, so the
    /// next auto-commit lands n documents after the reset — not at a stale
    /// offset carried over from before the manual commit.
    #[tokio::test]
    async fn commit_resets_autocommit_counter() {
        let (engine, storage) = commit_policy_engine(CommitPolicy::EveryDocs(3)).await;
        // 2 docs, then a manual commit resets the counter to 0.
        for i in 1..=2u64 {
            engine
                .put_document(&format!("d{i}"), title_doc("x"))
                .await
                .unwrap();
        }
        engine.commit().await.unwrap();
        assert_eq!(wal_bytes(&storage), 0);

        // The next auto-commit must be 3 docs after the reset (at d5), not 1
        // (which would happen if the counter still held its pre-commit value 2).
        engine.put_document("d3", title_doc("x")).await.unwrap();
        assert!(
            wal_bytes(&storage) > 0,
            "1 doc after a manual commit must not auto-commit (counter was reset)"
        );
        engine.put_document("d4", title_doc("x")).await.unwrap();
        assert!(wal_bytes(&storage) > 0);
        engine.put_document("d5", title_doc("x")).await.unwrap();
        assert_eq!(
            wal_bytes(&storage),
            0,
            "auto-commit lands exactly 3 docs after the manual-commit reset"
        );
    }

    /// #890: an auto-committed document is durably searchable without any
    /// explicit commit from the caller (end-to-end wiring through the ladder).
    #[tokio::test]
    async fn every_docs_autocommit_is_searchable_without_explicit_commit() {
        let (engine, _storage) = commit_policy_engine(CommitPolicy::EveryDocs(2)).await;
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        engine.put_document("b", title_doc("bravo")).await.unwrap();
        // No explicit commit — the 2nd put reached the threshold and committed.
        use crate::lexical::search::searcher::LexicalSearchQuery;
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("title:alpha"))
            .limit(10)
            .build();
        assert_eq!(
            engine.search(request).await.unwrap().results.len(),
            1,
            "an auto-committed doc must be searchable without an explicit commit"
        );
    }

    /// #892: under `CommitPolicy::Interval` the background timer commits a
    /// trailing doc even while ingestion is idle — the WAL is truncated within
    /// the interval with no explicit commit from the caller.
    #[tokio::test(flavor = "multi_thread")]
    async fn interval_commits_while_idle() {
        let (engine, storage) =
            commit_policy_engine(CommitPolicy::Interval(Duration::from_millis(30))).await;
        engine.put_document("d1", title_doc("idle")).await.unwrap();
        assert!(
            wal_bytes(&storage) > 0,
            "the doc is uncommitted immediately after the put"
        );

        // Poll up to ~2s for the timer to run the commit ladder (WAL truncated).
        let mut committed = false;
        for _ in 0..200 {
            if wal_bytes(&storage) == 0 {
                committed = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            committed,
            "the Interval timer must commit the idle doc within its interval (#892)"
        );
    }

    /// #892: dropping an engine built with `CommitPolicy::Interval` returns
    /// promptly — the timer holds only `Arc` sub-parts (not the `Engine`), so
    /// there is no reference cycle and the drop stops and joins the thread.
    #[tokio::test(flavor = "multi_thread")]
    async fn interval_engine_drops_cleanly() {
        let (engine, _storage) =
            commit_policy_engine(CommitPolicy::Interval(Duration::from_millis(20))).await;
        engine.put_document("d1", title_doc("drop")).await.unwrap();
        // Let the timer tick at least once, then drop and time the shutdown.
        std::thread::sleep(Duration::from_millis(50));
        let started = std::time::Instant::now();
        drop(engine);
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "dropping an Interval engine must not hang (no reference cycle, clean join)"
        );
    }

    /// #892: a doc committed by the Interval timer is durably searchable without
    /// any explicit commit from the caller (end-to-end through the ladder).
    #[tokio::test(flavor = "multi_thread")]
    async fn interval_commits_are_searchable() {
        let (engine, storage) =
            commit_policy_engine(CommitPolicy::Interval(Duration::from_millis(30))).await;
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        // Wait for the timer to commit.
        for _ in 0..200 {
            if wal_bytes(&storage) == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        use crate::lexical::search::searcher::LexicalSearchQuery;
        let request = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("title:alpha"))
            .limit(10)
            .build();
        assert_eq!(
            engine.search(request).await.unwrap().results.len(),
            1,
            "an Interval-committed doc must be searchable without an explicit commit"
        );
    }

    /// Issue #1504: `Interval(Duration::ZERO)` disables auto-commit, like
    /// `EveryDocs(0)`, and starts no timer. A timer with a zero interval never
    /// waits, so it would run the ladder back to back and empty the WAL right
    /// after the put.
    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn interval_zero_starts_no_commit_timer() {
        let (engine, storage) = commit_policy_engine(CommitPolicy::Interval(Duration::ZERO)).await;
        engine.put_document("d1", title_doc("zero")).await.unwrap();
        // A zero-interval timer would commit within microseconds.
        std::thread::sleep(Duration::from_millis(50));
        assert!(
            wal_bytes(&storage) > 0,
            "Interval(Duration::ZERO) must not auto-commit"
        );
        assert!(
            engine._commit_timer.is_none(),
            "Interval(Duration::ZERO) must start no commit timer"
        );

        engine.commit().await.unwrap();
        assert_eq!(
            wal_bytes(&storage),
            0,
            "an explicit commit still truncates the WAL"
        );
    }

    /// A [`Storage`] over a [`MemoryStorage`] that records every call that
    /// writes, as `<call> <file>`: creating an output or a temporary one,
    /// renaming or deleting a file, syncing the storage, and each
    /// `flush_and_sync` of an output it opened (Issue #1509).
    #[derive(Debug)]
    struct WriteRecordingStorage {
        inner: Arc<dyn Storage>,
        writes: Arc<parking_lot::Mutex<Vec<String>>>,
    }

    impl WriteRecordingStorage {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: Arc::new(MemoryStorage::new(Default::default())),
                writes: Arc::default(),
            })
        }

        /// The calls recorded since the last call to this, which it clears.
        fn take_writes(&self) -> Vec<String> {
            std::mem::take(&mut *self.writes.lock())
        }

        fn record(&self, call: &str, name: &str) {
            self.writes.lock().push(format!("{call} {name}"));
        }

        fn wrap(
            &self,
            name: &str,
            inner: Box<dyn crate::storage::StorageOutput>,
        ) -> Box<dyn crate::storage::StorageOutput> {
            Box::new(WriteRecordingOutput {
                inner,
                name: name.to_string(),
                writes: Arc::clone(&self.writes),
            })
        }
    }

    impl Storage for WriteRecordingStorage {
        fn loading_mode(&self) -> crate::storage::LoadingMode {
            self.inner.loading_mode()
        }
        fn open_input(&self, name: &str) -> Result<Box<dyn crate::storage::StorageInput>> {
            self.inner.open_input(name)
        }
        fn create_output(&self, name: &str) -> Result<Box<dyn crate::storage::StorageOutput>> {
            self.record("create_output", name);
            let out = self.inner.create_output(name)?;
            Ok(self.wrap(name, out))
        }
        fn create_output_append(
            &self,
            name: &str,
        ) -> Result<Box<dyn crate::storage::StorageOutput>> {
            self.record("create_output_append", name);
            let out = self.inner.create_output_append(name)?;
            Ok(self.wrap(name, out))
        }
        fn file_exists(&self, name: &str) -> bool {
            self.inner.file_exists(name)
        }
        fn delete_file(&self, name: &str) -> Result<()> {
            self.record("delete_file", name);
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
            self.record("rename_file", new_name);
            self.inner.rename_file(old_name, new_name)
        }
        fn create_temp_output(
            &self,
            prefix: &str,
        ) -> Result<(String, Box<dyn crate::storage::StorageOutput>)> {
            self.record("create_temp_output", prefix);
            let (name, out) = self.inner.create_temp_output(prefix)?;
            let out = self.wrap(&name, out);
            Ok((name, out))
        }
        fn sync(&self) -> Result<()> {
            self.record("sync", "(storage)");
            self.inner.sync()
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    /// An output a [`WriteRecordingStorage`] opened: it records each
    /// `flush_and_sync` and passes everything through.
    #[derive(Debug)]
    struct WriteRecordingOutput {
        inner: Box<dyn crate::storage::StorageOutput>,
        name: String,
        writes: Arc<parking_lot::Mutex<Vec<String>>>,
    }

    impl std::io::Write for WriteRecordingOutput {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.inner.write(buf)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }

    impl std::io::Seek for WriteRecordingOutput {
        fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    impl crate::storage::StorageOutput for WriteRecordingOutput {
        fn flush_and_sync(&mut self) -> Result<()> {
            self.writes
                .lock()
                .push(format!("flush_and_sync {}", self.name));
            self.inner.flush_and_sync()
        }

        fn position(&self) -> Result<u64> {
            self.inner.position()
        }

        fn close(&mut self) -> Result<()> {
            self.inner.close()
        }
    }

    /// Issue #1509: a commit with nothing to commit does nothing. After a
    /// put and its commit, more commits make no call that writes, and the
    /// lexical store keeps the searcher the search between them cached. A
    /// put after that is committed as before.
    #[tokio::test]
    async fn a_commit_with_nothing_new_does_no_io_and_keeps_the_searcher() {
        let storage = WriteRecordingStorage::new();
        let engine = Engine::new(storage.clone(), title_schema(&[]))
            .await
            .unwrap();
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        engine.commit().await.unwrap();
        assert_eq!(title_hits(&engine, "alpha").await, vec!["a"]);
        assert!(
            engine.lexical.has_cached_searcher(),
            "the search must cache a searcher"
        );

        storage.take_writes();
        engine.commit().await.unwrap();
        engine.commit().await.unwrap();
        assert_eq!(
            storage.take_writes(),
            Vec::<String>::new(),
            "a commit with nothing to commit wrote"
        );
        assert!(
            engine.lexical.has_cached_searcher(),
            "a commit with nothing to commit dropped the cached searcher"
        );

        engine.put_document("b", title_doc("beta")).await.unwrap();
        storage.take_writes();
        engine.commit().await.unwrap();
        assert!(
            !storage.take_writes().is_empty(),
            "a commit after a put must commit it"
        );
        assert_eq!(title_hits(&engine, "beta").await, vec!["b"]);
    }

    /// Issue #1509: an idle `CommitPolicy::Interval` tick does nothing. The
    /// timer commits a put, and after that its ticks write nothing, however
    /// many run.
    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn an_interval_tick_with_nothing_new_does_no_io() {
        let storage = WriteRecordingStorage::new();
        let dyn_storage: Arc<dyn Storage> = storage.clone();
        let engine = Engine::builder(dyn_storage.clone(), title_schema(&[]))
            .commit_policy(CommitPolicy::Interval(Duration::from_millis(5)))
            .build()
            .await
            .unwrap();
        engine.put_document("a", title_doc("alpha")).await.unwrap();

        // The ladder truncates the WAL before it advances the generation,
        // so a generation of 1 means the timer's commit of the put got
        // through both.
        let mut committed = false;
        for _ in 0..200 {
            if engine.stats().unwrap().commit_generation == 1 {
                committed = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(committed, "the timer must commit the put");
        assert_eq!(wal_bytes(&dyn_storage), 0);
        // Let the tick that committed the put return.
        std::thread::sleep(Duration::from_millis(20));

        storage.take_writes();
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(
            storage.take_writes(),
            Vec::<String>::new(),
            "an idle tick wrote"
        );
    }

    /// Issue #1509: a commit after a delete still commits it, and the
    /// commit after that has nothing to commit.
    #[tokio::test]
    async fn a_commit_after_a_delete_still_commits() {
        let storage = unlocked_memory_storage();
        let engine = Engine::new(storage.clone(), title_schema(&[]))
            .await
            .unwrap();
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        engine.commit().await.unwrap();
        let generation = engine.stats().unwrap().commit_generation;

        engine.delete_documents("a").await.unwrap();
        assert!(wal_bytes(&storage) > 0, "the delete must be in the WAL");
        engine.commit().await.unwrap();
        assert_eq!(
            wal_bytes(&storage),
            0,
            "the commit must truncate the delete's record"
        );
        assert_eq!(engine.stats().unwrap().commit_generation, generation + 1);
        assert!(title_hits(&engine, "alpha").await.is_empty());

        engine.commit().await.unwrap();
        assert_eq!(
            engine.stats().unwrap().commit_generation,
            generation + 1,
            "the commit after it has nothing to commit"
        );
        drop(engine);

        let reopened = Engine::new(storage, title_schema(&[])).await.unwrap();
        assert!(
            title_hits(&reopened, "alpha").await.is_empty(),
            "the delete must be durable"
        );
    }

    /// Issue #1509: a failed commit records nothing, so the next commit
    /// runs even with no write in between, and commits what the failed one
    /// did not.
    #[tokio::test]
    async fn a_commit_after_a_failed_one_retries() {
        let storage = FaultStorage::new();
        let dyn_storage: Arc<dyn Storage> = storage.clone();
        let engine = boom_engine(storage.clone()).await.unwrap();
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        let generation = engine.stats().unwrap().commit_generation;

        // The document store's manifest, which the ladder writes after both
        // stores committed and before it truncates the WAL.
        storage.fail_create(|name| name.starts_with("documents/"));
        assert!(
            engine.commit().await.is_err(),
            "the commit must fail at the document store"
        );
        assert!(storage.fired() > 0, "the injected failure must fire");
        assert!(wal_bytes(&dyn_storage) > 0, "a failed commit keeps the WAL");

        storage.disarm();
        engine.commit().await.unwrap();
        assert_eq!(
            wal_bytes(&dyn_storage),
            0,
            "the commit after the failed one must run and truncate the WAL"
        );
        assert_eq!(engine.stats().unwrap().commit_generation, generation + 1);
    }

    /// Issue #1804: a commit that fails at the document store keeps the
    /// documents the store had pending, so the commit after it writes them.
    /// It used to drop them, and that commit truncated the WAL, so their
    /// stored fields were lost while the lexical index still held them.
    #[tokio::test]
    async fn a_failed_commit_keeps_the_document_store_s_pending_documents() {
        let storage = FaultStorage::new();
        let engine = boom_engine(storage.clone()).await.unwrap();
        engine.put_document("a", title_doc("alpha")).await.unwrap();

        storage.fail_create(|name| name.starts_with("documents/"));
        assert!(
            engine.commit().await.is_err(),
            "the commit must fail at the document store"
        );
        assert!(storage.fired() > 0, "the injected failure must fire");
        assert_eq!(
            titles(&engine, "a").await,
            ["alpha"],
            "after the failed commit"
        );

        storage.disarm();
        engine.commit().await.unwrap();
        assert_eq!(
            titles(&engine, "a").await,
            ["alpha"],
            "after the commit that succeeded"
        );

        drop(engine);
        let engine = boom_engine(storage).await.unwrap();
        assert_eq!(titles(&engine, "a").await, ["alpha"], "after reopening");
    }

    /// Issue #1798: an engine's commits merge the document store's
    /// segments, and every id keeps returning its latest version. A commit
    /// whose document store fails to publish its merges fails, keeping the
    /// WAL, so a crash after it loses nothing.
    #[tokio::test]
    async fn document_store_merges_keep_every_document() {
        let storage = FaultStorage::new();
        let dyn_storage: Arc<dyn Storage> = storage.clone();
        let engine = boom_engine(storage.clone()).await.unwrap();
        let mut expected = std::collections::BTreeMap::new();
        let mut put_and_commit = async |commit: u32| {
            let id = format!("id{}", commit % 5);
            let title = format!("t{commit}");
            engine.put_document(&id, title_doc(&title)).await.unwrap();
            expected.insert(id, title);
            engine.commit().await
        };
        for commit in 0..30 {
            put_and_commit(commit).await.unwrap();
        }
        let segment_files = || {
            dyn_storage
                .list_files_with_prefix("documents/doc_segment_")
                .unwrap()
        };
        assert!(segment_files().len() < 15, "{:?}", segment_files());

        // The 31st commit merges the last 10 commits' segments.
        storage.fail_create(|name| name == "documents/segments.json.tmp");
        assert!(put_and_commit(30).await.is_err());
        assert!(storage.fired() > 0, "the injected failure must fire");
        storage.disarm();
        std::mem::forget(engine);

        let engine = boom_engine(storage.clone()).await.unwrap();
        for (id, title) in &expected {
            assert_eq!(titles(&engine, id).await, [title.as_str()], "{id}");
        }
        engine.commit().await.unwrap();
        drop(engine);
        let engine = boom_engine(storage).await.unwrap();
        for (id, title) in &expected {
            assert_eq!(titles(&engine, id).await, [title.as_str()], "{id}");
        }
    }

    /// Issue #1509: whether a commit has anything to do takes both the
    /// progress and the watermark the last commit recorded. A mutation can
    /// count in a commit's progress while the commit keeps its record; the
    /// next commit sees only the watermark move past it.
    #[test]
    fn the_last_commit_needs_both_its_progress_and_its_watermark() {
        let tracker =
            CommitGenerationTracker::load(Arc::new(MemoryStorage::new(Default::default())))
                .unwrap();
        tracker.mark_committed(5, 3);
        assert!(tracker.has_nothing_to_commit(5, 3));
        assert!(
            !tracker.has_nothing_to_commit(5, 4),
            "a moved watermark is something to commit"
        );
        assert!(
            !tracker.has_nothing_to_commit(6, 3),
            "grown progress is something to commit"
        );
    }

    /// #876: a mutation whose WAL record was appended but not yet applied to
    /// the stores when a commit starts must not lose that record to the WAL
    /// truncate.
    ///
    /// `index_internal` appends the WAL record for a mutation *before* applying
    /// it to the lexical/vector stores, so there is a real window — between the
    /// append and the apply — where a concurrent commit could run. This test
    /// makes that window deterministic instead of racing threads (which would
    /// deadlock: every ladder step holds a lock the "racing" apply needs): it
    /// appends "b"'s WAL record directly via `log.append`, exactly as
    /// `index_internal` does, but — like a mutation caught mid-flight — does
    /// NOT apply it to the stores before `commit()` runs. `commit()` must
    /// snapshot the watermark (covering only "a", already applied) BEFORE
    /// materializing, so "b"'s un-applied record is retained by the truncate
    /// and replayed on the next recovery.
    #[tokio::test]
    async fn wal_record_appended_but_not_yet_applied_survives_commit_truncate() {
        let (engine, storage) = commit_policy_engine(CommitPolicy::Manual).await;

        // "a" goes through the normal path: WAL-appended AND applied to both
        // stores before `commit()` runs.
        engine.put_document("a", title_doc("alpha")).await.unwrap();

        // "b" simulates a mutation caught between its WAL append and its store
        // apply: append the WAL record directly (mirrors `index_internal`'s
        // step 2) without upserting it into `lexical`/`vector` (which would be
        // steps 4-5) — its record never finishes, holding the watermark
        // below it.
        engine.log.append("b", &title_doc("bravo")).unwrap();

        // The commit ladder must snapshot the watermark before materializing,
        // so "b" — appended but never applied — is retained by the truncate
        // rather than wiped with the rest of the (now-covered) WAL.
        engine.commit().await.unwrap();
        assert!(
            wal_bytes(&storage) > 0,
            "the WAL record for the not-yet-applied mutation must survive the \
             commit's truncate (#876)"
        );

        // Recovery must replay it: reopen on the same storage.
        drop(engine);
        let reopened = Engine::new(storage.clone(), {
            use crate::engine::schema::FieldOption;
            use crate::lexical::core::field::TextOption;
            Schema::builder()
                .add_field("title", FieldOption::Text(TextOption::default()))
                .build()
        })
        .await
        .unwrap();

        use crate::lexical::search::searcher::LexicalSearchQuery;
        let alpha = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("title:alpha"))
            .limit(10)
            .build();
        assert_eq!(reopened.search(alpha).await.unwrap().results.len(), 1);

        let bravo = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("title:bravo"))
            .limit(10)
            .build();
        assert_eq!(
            reopened.search(bravo).await.unwrap().results.len(),
            1,
            "the mutation caught mid-flight during commit must be recovered \
             from its retained WAL record (#876)"
        );
    }

    /// #876: `recover()`'s own internal `commit()` must actually empty the
    /// WAL, not just replay the records into the stores.
    ///
    /// `recover()` mutates the stores directly rather than through
    /// `index_internal`, so it must raise the watermark itself; otherwise
    /// the `commit()` it calls at the end snapshots the stale build-time `0`,
    /// `truncate_retaining_after` takes the slow path unconditionally, and
    /// re-retains every record it just durably committed — the WAL never
    /// shrinks.
    #[tokio::test]
    async fn recover_commit_empties_the_wal() {
        let (engine, storage) = commit_policy_engine(CommitPolicy::Manual).await;
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        // Crash: drop without an explicit commit, leaving "a" WAL-only.
        drop(engine);
        assert!(
            wal_bytes(&storage) > 0,
            "precondition: WAL has a pending record"
        );

        // Reopen: recover() replays "a" and commits internally.
        let schema = {
            use crate::engine::schema::FieldOption;
            use crate::lexical::core::field::TextOption;
            Schema::builder()
                .add_field("title", FieldOption::Text(TextOption::default()))
                .build()
        };
        let reopened = Engine::new(storage.clone(), schema).await.unwrap();
        assert_eq!(
            wal_bytes(&storage),
            0,
            "recovery's own commit must empty the WAL, matching the documented \
             post-commit invariant (#876)"
        );

        // An immediately-following no-op commit must stay a no-op (fast path),
        // not repeat a read-back/rewrite of the same stale tail forever.
        reopened.commit().await.unwrap();
        assert_eq!(wal_bytes(&storage), 0);
    }

    /// An in-memory storage without a lock manager, so that a test can
    /// `std::mem::forget` an engine to stand for a crash (no drop-time
    /// writer close, no commit) and still build a new engine over the same
    /// storage.
    fn unlocked_memory_storage() -> Arc<dyn Storage> {
        Arc::new(PrefixedStorage::new(
            "index",
            Arc::new(MemoryStorage::new(Default::default())),
        ))
    }

    /// The external ids of a search's hits, in rank order.
    async fn hit_ids(engine: &Engine, request: search::SearchRequest) -> Vec<String> {
        engine
            .search(request)
            .await
            .unwrap()
            .results
            .into_iter()
            .map(|hit| hit.id)
            .collect()
    }

    /// The external ids a lexical query on `title` returns.
    async fn title_hits(engine: &Engine, term: &str) -> Vec<String> {
        use crate::lexical::search::searcher::LexicalSearchQuery;
        let request = search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from(format!("title:{term}").as_str()))
            .limit(10)
            .build();
        hit_ids(engine, request).await
    }

    /// A schema with one text field, `title`, and a 3-dimensional `Flat`
    /// vector field per name in `vector_fields`.
    fn title_schema(vector_fields: &[&str]) -> Schema {
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::TextOption;
        use crate::vector::core::field::FlatOption;
        let mut builder =
            Schema::builder().add_field("title", FieldOption::Text(TextOption::default()));
        for &name in vector_fields {
            builder =
                builder.add_field(name, FieldOption::Flat(FlatOption::default().dimension(3)));
        }
        builder.build()
    }

    /// A document with a `title` and one 3-dimensional vector in `field`.
    fn vector_doc(title: &str, field: &str, vector: [f32; 3]) -> Document {
        Document::builder()
            .add_text("title", title)
            .add_vector(field, vector.to_vec())
            .build()
    }

    /// The external id of the document nearest to `vector`, over every
    /// vector field.
    async fn nearest_id(engine: &Engine, vector: [f32; 3]) -> Vec<String> {
        use crate::vector::store::request::QueryVector;
        let request = search::SearchRequestBuilder::new()
            .vector_query(search::VectorSearchQuery::Vectors(vec![QueryVector {
                vector: Vector::new(vector.to_vec()),
                weight: 1.0,
                fields: None,
            }]))
            .limit(1)
            .build();
        hit_ids(engine, request).await
    }

    /// A schema with one 3-dimensional `Flat` vector field, `vec`, and no
    /// lexical field.
    fn vector_only_schema() -> Schema {
        use crate::engine::schema::FieldOption;
        use crate::vector::core::field::FlatOption;
        Schema::builder()
            .add_field("vec", FieldOption::Flat(FlatOption::default().dimension(3)))
            .build()
    }

    /// The names of the fields the lexical store keeps for `id`'s document,
    /// sorted, read back from its stored fields (Issue #1634).
    fn lexical_stored_field_names(engine: &Engine, id: &str) -> Vec<String> {
        use crate::lexical::query::term::TermQuery;
        use crate::lexical::search::searcher::LexicalSearchRequest;
        let hits = engine
            .lexical
            .search(
                LexicalSearchRequest::new(Box::new(TermQuery::new("_id", id))).load_documents(true),
            )
            .unwrap()
            .hits;
        assert_eq!(hits.len(), 1, "the lexical store has one document for {id}");
        let document = hits[0]
            .document
            .as_ref()
            .expect("the lexical store returns the stored document");
        let mut names: Vec<String> = document.fields.keys().cloned().collect();
        names.sort();
        names
    }

    /// Issue #1634: with no lexical field in the schema, the lexical store
    /// keeps a document's `_id` only. Its field table is empty, and it then
    /// stores every field it gets, so it used to keep a copy of the vector.
    #[tokio::test]
    async fn a_vector_only_schema_keeps_vectors_out_of_the_lexical_store() {
        let engine = Engine::new(unlocked_memory_storage(), vector_only_schema())
            .await
            .unwrap();
        engine
            .put_document(
                "a",
                Document::builder()
                    .add_vector("vec", vec![1.0, 0.0, 0.0])
                    .build(),
            )
            .await
            .unwrap();
        engine.commit().await.unwrap();

        assert_eq!(nearest_id(&engine, [1.0, 0.0, 0.0]).await, vec!["a"]);
        assert_eq!(lexical_stored_field_names(&engine, "a"), vec!["_id"]);
    }

    /// Issue #1634: once `delete_field` removed the schema's last lexical
    /// field, the lexical store keeps a later put's `_id` only, as for a
    /// schema that never had a lexical field.
    #[tokio::test]
    async fn deleting_the_last_lexical_field_keeps_vectors_out_of_the_lexical_store() {
        let engine = Engine::new(unlocked_memory_storage(), title_schema(&["vec"]))
            .await
            .unwrap();
        engine
            .put_document("a", vector_doc("alpha", "vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        engine.delete_field("title").await.unwrap();
        engine
            .put_document(
                "b",
                Document::builder()
                    .add_vector("vec", vec![0.0, 1.0, 0.0])
                    .build(),
            )
            .await
            .unwrap();
        engine.commit().await.unwrap();

        assert_eq!(nearest_id(&engine, [0.0, 1.0, 0.0]).await, vec!["b"]);
        assert_eq!(lexical_stored_field_names(&engine, "b"), vec!["_id"]);
        assert_eq!(lexical_stored_field_names(&engine, "a"), vec!["_id"]);
    }

    /// Issue #1634: a put the WAL replays on open goes to the lexical store
    /// like a live one, `_id` only for a schema with no lexical field.
    #[tokio::test]
    async fn a_replayed_put_keeps_vectors_out_of_the_lexical_store() {
        let storage = unlocked_memory_storage();
        let engine = Engine::new(storage.clone(), vector_only_schema())
            .await
            .unwrap();
        engine
            .put_document(
                "a",
                Document::builder()
                    .add_vector("vec", vec![1.0, 0.0, 0.0])
                    .build(),
            )
            .await
            .unwrap();
        // Crash: no drop-time writer close and no commit, so "a" is in the
        // WAL only.
        std::mem::forget(engine);

        let reopened = Engine::new(storage, vector_only_schema()).await.unwrap();
        assert_eq!(nearest_id(&reopened, [1.0, 0.0, 0.0]).await, vec!["a"]);
        assert_eq!(lexical_stored_field_names(&reopened, "a"), vec!["_id"]);
    }

    /// Issue #1502: a put made after a commit and a clean reopen must survive
    /// a crash before the next commit. The WAL's sequence numbers used to
    /// restart at 1 on every open, at or below the checkpoint the last commit
    /// persisted, so recovery skipped the record for the lexical store and the
    /// acknowledged put was gone from the index.
    #[tokio::test]
    async fn put_after_a_clean_reopen_survives_a_crash() {
        let storage = unlocked_memory_storage();
        let schema = title_schema(&[]);

        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        engine.put_document("b", title_doc("beta")).await.unwrap();
        engine.commit().await.unwrap();
        drop(engine);

        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine.put_document("c", title_doc("gamma")).await.unwrap();
        // Crash: no drop-time writer close and no commit, so "c" is in the
        // WAL only.
        std::mem::forget(engine);

        let reopened = Engine::new(storage, schema).await.unwrap();
        assert_eq!(reopened.get_documents("c").await.unwrap().len(), 1);
        assert_eq!(title_hits(&reopened, "gamma").await, vec!["c"]);
        assert_eq!(title_hits(&reopened, "alpha").await, vec!["a"]);
    }

    /// Issue #1502, with a vector field: the put made after a clean reopen
    /// must come back in both stores after a crash, not in neither (both
    /// checkpoints covered the restarted sequence number).
    #[tokio::test]
    async fn put_after_a_clean_reopen_survives_a_crash_with_a_vector_field() {
        let storage = unlocked_memory_storage();
        let schema = title_schema(&["vec"]);

        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine
            .put_document("a", vector_doc("alpha", "vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        engine
            .put_document("b", vector_doc("beta", "vec", [0.0, 1.0, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        drop(engine);

        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine
            .put_document("c", vector_doc("gamma", "vec", [0.0, 0.0, 1.0]))
            .await
            .unwrap();
        // Crash, as in the text-only test above.
        std::mem::forget(engine);

        let reopened = Engine::new(storage, schema).await.unwrap();
        assert_eq!(reopened.get_documents("c").await.unwrap().len(), 1);
        assert_eq!(title_hits(&reopened, "gamma").await, vec!["c"]);
        assert_eq!(nearest_id(&reopened, [0.0, 0.0, 1.0]).await, vec!["c"]);
    }

    /// Issue #1502: an overwrite and a delete made after a clean reopen must
    /// survive a crash too. A put of an existing id logs a `Delete` of the
    /// previous version before its `Upsert`; with sequence numbers restarted
    /// at or below the checkpoint, recovery skipped all three records, so the
    /// old version of `a` and the deleted `b` were back.
    #[tokio::test]
    async fn overwrite_and_delete_after_a_clean_reopen_survive_a_crash() {
        let storage = unlocked_memory_storage();
        let schema = title_schema(&[]);

        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        engine.put_document("b", title_doc("beta")).await.unwrap();
        engine.put_document("c", title_doc("gamma")).await.unwrap();
        engine.commit().await.unwrap();
        drop(engine);

        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine.put_document("a", title_doc("delta")).await.unwrap();
        engine.delete_documents("b").await.unwrap();
        std::mem::forget(engine);

        let reopened = Engine::new(storage, schema).await.unwrap();
        assert_eq!(reopened.get_documents("a").await.unwrap().len(), 1);
        assert_eq!(title_hits(&reopened, "delta").await, vec!["a"]);
        assert!(title_hits(&reopened, "alpha").await.is_empty());
        assert!(reopened.get_documents("b").await.unwrap().is_empty());
        assert!(title_hits(&reopened, "beta").await.is_empty());
    }

    /// Issue #1502: every open continues the sequence from the checkpoints
    /// the previous session's commit left, not only the first reopen.
    #[tokio::test]
    async fn put_after_two_clean_reopens_survives_a_crash() {
        let storage = unlocked_memory_storage();
        let schema = title_schema(&[]);

        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        engine.put_document("b", title_doc("beta")).await.unwrap();
        engine.commit().await.unwrap();
        drop(engine);

        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine.put_document("c", title_doc("gamma")).await.unwrap();
        let seq_of_c = engine.log.last_seq();
        engine.commit().await.unwrap();
        drop(engine);

        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine.put_document("d", title_doc("delta")).await.unwrap();
        assert!(
            engine.log.last_seq() > seq_of_c,
            "a put after the second reopen must get a sequence number above \
             the one the first reopen's put got"
        );
        std::mem::forget(engine);

        let reopened = Engine::new(storage, schema).await.unwrap();
        assert_eq!(title_hits(&reopened, "delta").await, vec!["d"]);
        assert_eq!(title_hits(&reopened, "gamma").await, vec!["c"]);
    }

    /// Issue #1502: dropping an engine without a commit commits the lexical
    /// store (its writer commits when closed on drop) but not the vector
    /// store, so the next open must replay the put to the vector store only.
    /// With the sequence restarted at or below both checkpoints, the put was
    /// skipped for both and kept its text but lost its vector.
    #[tokio::test]
    async fn put_after_a_reopen_keeps_its_vector_when_dropped_without_a_commit() {
        let storage = unlocked_memory_storage();
        let schema = title_schema(&["vec"]);

        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine
            .put_document("a", vector_doc("alpha", "vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        drop(engine);

        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine
            .put_document("c", vector_doc("gamma", "vec", [0.0, 0.0, 1.0]))
            .await
            .unwrap();
        drop(engine);

        let reopened = Engine::new(storage, schema).await.unwrap();
        assert_eq!(title_hits(&reopened, "gamma").await, vec!["c"]);
        assert_eq!(nearest_id(&reopened, [0.0, 0.0, 1.0]).await, vec!["c"]);
    }

    /// Puts the committed `a_vec` checkpoint of an engine over
    /// `title_schema(&["a_vec", "b_vec"])` at 50, ahead of `b_vec` and of the
    /// lexical store: unregisters `b_vec`, publishes 50 for the remaining
    /// field, and registers `b_vec` again. It starts empty (Issue #1535), with
    /// no checkpoint published; the one `add_field` seeds stays pending,
    /// since nothing commits it.
    async fn run_a_vec_ahead(engine: &Engine, schema: &Schema) {
        engine.vector.delete_field("b_vec").await.unwrap();
        engine.vector.set_last_wal_seq(50);
        engine.vector.commit().await.unwrap();
        let b_vec = schema.fields["b_vec"].to_vector().unwrap();
        engine
            .vector
            .add_field("b_vec", &b_vec, None)
            .await
            .unwrap();
        assert!(engine.lexical.last_wal_seq() < 50);
        assert!(engine.vector.last_wal_seq() < 50);
        assert_eq!(engine.vector.highest_wal_seq(), 50);
    }

    /// Issue #1502: when the stores' highest checkpoint is above every record
    /// recovery replays, recovery's own commit must still empty the WAL, and
    /// the idle commits after it must keep it empty. The watermark is raised
    /// to the log's last sequence number, at least the floor, after the
    /// replay; left at the last replayed record, every commit would rewrite
    /// the WAL.
    #[tokio::test]
    async fn recovery_below_the_floor_leaves_an_empty_wal() {
        let storage = unlocked_memory_storage();
        let both = title_schema(&["a_vec", "b_vec"]);

        let engine = Engine::new(storage.clone(), both.clone()).await.unwrap();
        engine
            .put_document("x", vector_doc("xi", "a_vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        run_a_vec_ahead(&engine, &both).await;
        // Below `a_vec`'s checkpoint, above the lexical one and `b_vec`'s.
        engine
            .put_document("y", vector_doc("ypsilon", "a_vec", [0.0, 1.0, 0.0]))
            .await
            .unwrap();
        assert!(engine.log.last_seq() < 50);
        std::mem::forget(engine);

        let reopened = Engine::new(storage.clone(), both).await.unwrap();
        assert_eq!(title_hits(&reopened, "ypsilon").await, vec!["y"]);
        assert_eq!(wal_bytes(&storage), 0, "recovery's commit rewrote the WAL");
        reopened.commit().await.unwrap();
        assert_eq!(wal_bytes(&storage), 0, "an idle commit rewrote the WAL");
    }

    /// Issue #1502, acceptance criterion 2: the floor is the highest
    /// checkpoint of every vector field, not the vector store's
    /// `last_wal_seq()` (the minimum). Here `a_vec` is ahead of `b_vec` and
    /// of the lexical store. A put after the reopen at or below `a_vec`'s
    /// checkpoint would be replayed only while `b_vec` holds the minimum
    /// down: opened without `b_vec`, the minimum rises to `a_vec`'s
    /// checkpoint and recovery skips the put for the vector store.
    #[tokio::test]
    async fn put_after_a_reopen_lands_above_every_vector_fields_checkpoint() {
        let storage = unlocked_memory_storage();
        let both = title_schema(&["a_vec", "b_vec"]);

        let engine = Engine::new(storage.clone(), both.clone()).await.unwrap();
        engine
            .put_document("x", vector_doc("xi", "a_vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        run_a_vec_ahead(&engine, &both).await;
        drop(engine);

        let engine = Engine::new(storage.clone(), both).await.unwrap();
        engine
            .put_document("c", vector_doc("gamma", "a_vec", [0.0, 0.0, 1.0]))
            .await
            .unwrap();
        assert!(engine.log.last_seq() > 50);
        std::mem::forget(engine);

        let reopened = Engine::new(storage, title_schema(&["a_vec"]))
            .await
            .unwrap();
        assert_eq!(title_hits(&reopened, "gamma").await, vec!["c"]);
        assert_eq!(nearest_id(&reopened, [0.0, 0.0, 1.0]).await, vec!["c"]);
    }

    /// Issue #1502: after a clean reopen over an empty WAL, a commit with
    /// nothing new to apply must stay a no-op, as before the sequence
    /// continued across opens: the watermark starts at the floor, so the
    /// truncate takes its fast path and leaves the WAL at 0 bytes, and the
    /// commit generation's baseline starts there too, so the generation does
    /// not move (#1088). A real write after that still advances it.
    #[tokio::test]
    async fn idle_commit_after_a_clean_reopen_is_a_no_op() {
        let storage = unlocked_memory_storage();
        let schema = title_schema(&[]);

        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        engine.commit().await.unwrap();
        assert_eq!(engine.stats().unwrap().commit_generation, 1);
        drop(engine);

        let reopened = Engine::new(storage.clone(), schema).await.unwrap();
        reopened.commit().await.unwrap();
        reopened.commit().await.unwrap();
        assert_eq!(wal_bytes(&storage), 0, "an idle commit rewrote the WAL");
        assert_eq!(
            reopened.stats().unwrap().commit_generation,
            1,
            "an idle commit after a reopen must not advance the generation"
        );

        reopened.put_document("b", title_doc("beta")).await.unwrap();
        reopened.commit().await.unwrap();
        assert_eq!(reopened.stats().unwrap().commit_generation, 2);
        assert_eq!(wal_bytes(&storage), 0);
    }

    /// Drops the last 3 bytes of the WAL, as a crash partway through
    /// writing its last record would.
    fn tear_last_wal_record(storage: &Arc<dyn Storage>) {
        use std::io::{Read as _, Write as _};
        let mut wal = Vec::new();
        storage
            .open_input("engine.wal")
            .unwrap()
            .read_to_end(&mut wal)
            .unwrap();
        let mut out = storage.create_output("engine.wal").unwrap();
        out.write_all(&wal[..wal.len() - 3]).unwrap();
        out.flush_and_sync().unwrap();
        out.close().unwrap();
    }

    /// Issue #1503: a put made after reopening over a WAL that holds only a
    /// partially written record must survive a crash. Recovery found no
    /// complete record, so it did not commit, and the put was appended
    /// behind the partial frame, where the next recovery stopped before
    /// reaching it.
    #[tokio::test]
    async fn put_after_reopening_over_a_lone_partial_record_survives_a_crash() {
        let storage = unlocked_memory_storage();
        let schema = title_schema(&[]);

        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        engine.commit().await.unwrap();
        // The first record after the commit emptied the WAL.
        engine.put_document("b", title_doc("beta")).await.unwrap();
        // Crash partway through writing it.
        std::mem::forget(engine);
        tear_last_wal_record(&storage);

        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        assert!(title_hits(&engine, "beta").await.is_empty());
        engine.put_document("c", title_doc("gamma")).await.unwrap();
        std::mem::forget(engine);

        let reopened = Engine::new(storage, schema).await.unwrap();
        assert_eq!(reopened.get_documents("c").await.unwrap().len(), 1);
        assert_eq!(title_hits(&reopened, "gamma").await, vec!["c"]);
        assert_eq!(title_hits(&reopened, "alpha").await, vec!["a"]);
    }

    /// Issue #1503: the same when every complete record before the partial
    /// one is a `Delete` both stores' checkpoints cover, which recovery
    /// skips without committing. A crash between a commit's store commits
    /// and its WAL truncate leaves such records. A vector field is needed:
    /// without one, the vector checkpoint stays 0 and covers nothing.
    #[tokio::test]
    async fn put_after_reopening_over_covered_deletes_and_a_partial_record_survives_a_crash() {
        let storage = unlocked_memory_storage();
        let schema = title_schema(&["vec"]);

        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine
            .put_document("a", vector_doc("alpha", "vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        engine
            .put_document("b", vector_doc("beta", "vec", [0.0, 1.0, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        engine.delete_documents("a").await.unwrap();
        let delete_seq = engine.log.last_seq();
        // The store commits of a commit that crashes before its truncate.
        let watermark = engine.applied.watermark();
        engine.lexical.commit_through(watermark, || Ok(())).unwrap();
        engine
            .vector
            .commit_through(watermark, || Ok(()))
            .await
            .unwrap();
        assert!(engine.lexical.last_wal_seq() >= delete_seq);
        assert!(engine.vector.last_wal_seq() >= delete_seq);
        engine
            .put_document("c", vector_doc("gamma", "vec", [0.0, 0.0, 1.0]))
            .await
            .unwrap();
        // Crash partway through writing the record of "c".
        std::mem::forget(engine);
        tear_last_wal_record(&storage);

        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        assert!(
            wal_bytes(&storage) > 0,
            "precondition: recovery did not commit, so the delete is still in the WAL"
        );
        engine
            .put_document("d", vector_doc("delta", "vec", [0.0, 0.0, 1.0]))
            .await
            .unwrap();
        std::mem::forget(engine);

        let reopened = Engine::new(storage, schema).await.unwrap();
        assert_eq!(title_hits(&reopened, "delta").await, vec!["d"]);
        assert_eq!(nearest_id(&reopened, [0.0, 0.0, 1.0]).await, vec!["d"]);
        assert!(reopened.get_documents("a").await.unwrap().is_empty());
        assert_eq!(title_hits(&reopened, "beta").await, vec!["b"]);
    }

    /// Issue #630: recovery applies the records before it cuts a partially
    /// written one off the WAL. When the cut fails, the open fails without
    /// committing what it applied, and the next one replays all of it.
    #[tokio::test]
    async fn an_open_that_cannot_cut_the_wal_leaves_the_index_as_it_was() {
        let faults = FaultStorage::new();
        let storage: Arc<dyn Storage> = faults.clone();
        let schema = title_schema(&[]);

        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        engine.commit().await.unwrap();
        for (id, title) in [("a", "beta"), ("b", "gamma"), ("c", "delta")] {
            engine.put_document(id, title_doc(title)).await.unwrap();
        }
        std::mem::forget(engine);
        tear_last_wal_record(&storage);
        let files = || {
            let mut names = storage.list_files().unwrap();
            names.sort();
            names
                .into_iter()
                .map(|name| (storage.file_size(&name).unwrap(), name))
                .collect::<Vec<_>>()
        };
        let before = files();

        faults.fail_create(|name| name.starts_with("engine.wal"));
        let error = Engine::new(storage.clone(), schema.clone())
            .await
            .err()
            .expect("the WAL cannot be cut");
        assert!(error.to_string().contains("injected failure"), "{error}");
        assert_eq!(files(), before);
        faults.disarm();

        let reopened = Engine::new(storage.clone(), schema).await.unwrap();
        assert!(title_hits(&reopened, "alpha").await.is_empty());
        assert_eq!(title_hits(&reopened, "beta").await, vec!["a"]);
        assert_eq!(title_hits(&reopened, "gamma").await, vec!["b"]);
        assert!(title_hits(&reopened, "delta").await.is_empty());
    }

    /// Issue #1509: a commit after a reopen over a WAL that holds only
    /// `Delete`s both stores' checkpoints cover still runs. Recovery skipped
    /// them without committing, so their records are still in the WAL, and
    /// the commit truncates them and advances the generation, which the
    /// session that wrote them never got to (see the test above for how
    /// such a WAL comes to be). The commit after it has nothing to commit.
    #[tokio::test]
    async fn a_commit_after_reopening_over_covered_deletes_still_runs() {
        let storage = unlocked_memory_storage();
        let schema = title_schema(&["vec"]);

        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine
            .put_document("a", vector_doc("alpha", "vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        engine
            .put_document("b", vector_doc("beta", "vec", [0.0, 1.0, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        engine.delete_documents("a").await.unwrap();
        // The store commits of a commit that crashes before its truncate.
        let watermark = engine.applied.watermark();
        engine.lexical.commit_through(watermark, || Ok(())).unwrap();
        engine
            .vector
            .commit_through(watermark, || Ok(()))
            .await
            .unwrap();
        std::mem::forget(engine);

        let reopened = Engine::new(storage.clone(), schema).await.unwrap();
        assert!(
            wal_bytes(&storage) > 0,
            "precondition: recovery did not commit, so the delete is still in the WAL"
        );
        let generation = reopened.stats().unwrap().commit_generation;

        reopened.commit().await.unwrap();
        assert_eq!(
            wal_bytes(&storage),
            0,
            "the commit after the recovery must truncate the delete's record"
        );
        assert_eq!(reopened.stats().unwrap().commit_generation, generation + 1);
        assert_eq!(title_hits(&reopened, "beta").await, vec!["b"]);
        assert!(title_hits(&reopened, "alpha").await.is_empty());

        reopened.commit().await.unwrap();
        assert_eq!(
            reopened.stats().unwrap().commit_generation,
            generation + 1,
            "the commit after it has nothing to commit"
        );
    }

    /// A put caught between its WAL append and its apply to the stores, as
    /// a mutation of another id that is still applying (Issue #1499).
    ///
    /// A put holds the vector writer across that gap (Issue #1517), so two
    /// puts no longer finish out of order, but a delete served by soft
    /// deletion takes no writer lock and still finishes in any order
    /// relative to a put. This stands in for any such mutation, without
    /// holding the vector writer, so the tests can run other mutations and
    /// commits meanwhile.
    struct UnappliedPut<'a> {
        applying: Applying<'a>,
        doc_id: u64,
        prepared: PreparedPut,
    }

    impl UnappliedPut<'_> {
        /// The record's sequence number.
        fn seq(&self) -> u64 {
            self.applying.seq
        }

        /// Apply the put to both stores and mark its record finished under
        /// the vector writer lock, the rest of `index_internal`.
        async fn finish(self, engine: &Engine) {
            let mut vector = engine.vector.lock_writer().await.unwrap();
            engine
                .apply_upsert(self.doc_id, self.prepared, &mut vector)
                .unwrap();
            self.applying.finish();
        }

        /// Fail the put before it applied anything, as its vector write
        /// would after its append.
        fn fail(self, err: LaurusError) -> LaurusError {
            self.applying.fail(err)
        }
    }

    /// Run `index_internal`'s steps for a put of a new `id` up to and
    /// including its WAL append, and stop there.
    async fn append_unapplied_put<'a>(
        engine: &'a Engine,
        id: &str,
        mut doc: Document,
    ) -> UnappliedPut<'a> {
        doc.fields
            .insert("_id".to_string(), DataValue::Text(id.to_string()));
        let vectors = engine
            .vector
            .embed_fields(&engine.vector_field_refs(&doc))
            .await
            .unwrap();
        let lexical = {
            let schema = engine.schema.read();
            engine
                .lexical
                .prepare_upsert(&mut Engine::lexical_fields(&schema, &doc))
                .unwrap()
        };
        let prepared = PreparedPut {
            stored: engine.filter_stored_fields(&doc),
            lexical,
            vectors,
        };
        // A put creates the writer before its append; the lock is released
        // at once, so other mutations can run until `finish`.
        drop(engine.vector.lock_writer().await.unwrap());
        let (doc_id, seq) = engine.log.append(id, &doc).unwrap();
        UnappliedPut {
            applying: engine.applying(seq, Some(doc_id)),
            doc_id,
            prepared,
        }
    }

    /// Issue #1499: a commit that runs while a put is still applying, after
    /// a put of another id appended later already finished, keeps the
    /// earlier put's record. Both survive a crash after the earlier put
    /// finished in the fresh writers. Commits used to truncate the WAL
    /// through the highest finished sequence number, which lost it.
    #[tokio::test]
    async fn puts_finishing_out_of_order_around_a_commit_survive_a_crash() {
        let storage = unlocked_memory_storage();
        let schema = title_schema(&["vec"]);
        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();

        let a =
            append_unapplied_put(&engine, "a", vector_doc("alpha", "vec", [1.0, 0.0, 0.0])).await;
        engine
            .put_document("b", vector_doc("beta", "vec", [0.0, 1.0, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        a.finish(&engine).await;
        std::mem::forget(engine);

        let reopened = Engine::new(storage, schema).await.unwrap();
        assert_eq!(title_hits(&reopened, "alpha").await, vec!["a"]);
        assert_eq!(nearest_id(&reopened, [1.0, 0.0, 0.0]).await, vec!["a"]);
        assert_eq!(title_hits(&reopened, "beta").await, vec!["b"]);
        assert_eq!(nearest_id(&reopened, [0.0, 1.0, 0.0]).await, vec!["b"]);
    }

    /// Issue #1499: neither store's persisted checkpoint covers a mutation
    /// that had not finished when the commit ran, for a put and for a
    /// delete, and a crash after both finished loses neither.
    #[tokio::test]
    async fn a_commit_checkpoints_no_store_past_an_unfinished_mutation() {
        let storage = unlocked_memory_storage();
        let schema = title_schema(&["vec"]);
        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine
            .put_document("x", vector_doc("xray", "vec", [0.0, 0.0, 1.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();

        // A put still applying while a later put finishes.
        let a =
            append_unapplied_put(&engine, "a", vector_doc("alpha", "vec", [1.0, 0.0, 0.0])).await;
        engine
            .put_document("b", vector_doc("beta", "vec", [0.0, 1.0, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        assert!(
            engine.lexical.last_wal_seq() < a.seq(),
            "the lexical checkpoint covers the unfinished put"
        );
        assert!(
            engine.vector.last_wal_seq() < a.seq(),
            "the vector checkpoint covers the unfinished put"
        );
        a.finish(&engine).await;
        engine.commit().await.unwrap();
        assert_eq!(engine.lexical.last_wal_seq(), engine.log.last_seq());
        assert_eq!(engine.vector.last_wal_seq(), engine.log.last_seq());

        // A delete still applying while a later put finishes.
        let x = engine.lexical.find_doc_ids_by_term("_id", "x").unwrap()[0];
        let delete_seq = engine.log.append_delete(&[x], "x").unwrap();
        let deleting = engine.applying(delete_seq, None);
        engine
            .put_document("c", vector_doc("charlie", "vec", [1.0, 1.0, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        assert!(
            engine.lexical.last_wal_seq() < delete_seq,
            "the lexical checkpoint covers the unfinished delete"
        );
        assert!(
            engine.vector.last_wal_seq() < delete_seq,
            "the vector checkpoint covers the unfinished delete"
        );
        engine.lexical.delete_document_by_internal_id(x).unwrap();
        engine
            .vector
            .delete_document_by_internal_id(x)
            .await
            .unwrap();
        deleting.finish();
        std::mem::forget(engine);

        let reopened = Engine::new(storage, schema).await.unwrap();
        assert!(title_hits(&reopened, "xray").await.is_empty());
        assert!(reopened.get_documents("x").await.unwrap().is_empty());
        assert_eq!(title_hits(&reopened, "alpha").await, vec!["a"]);
        assert_eq!(title_hits(&reopened, "beta").await, vec!["b"]);
        assert_eq!(title_hits(&reopened, "charlie").await, vec!["c"]);
    }

    /// Issue #1499: a commit that makes a put visible advances the commit
    /// generation even while an earlier put is still applying, which holds
    /// the watermark below both.
    #[tokio::test]
    async fn a_commit_advances_the_generation_past_an_unfinished_put() {
        let storage = unlocked_memory_storage();
        let schema = title_schema(&[]);
        let engine = Engine::new(storage, schema).await.unwrap();
        let before = engine.commit_generation.current();

        let a = append_unapplied_put(&engine, "a", title_doc("alpha")).await;
        engine.put_document("b", title_doc("beta")).await.unwrap();
        engine.commit().await.unwrap();
        assert_eq!(title_hits(&engine, "beta").await, vec!["b"]);
        assert_eq!(
            engine.commit_generation.current(),
            before + 1,
            "the commit made \"b\" visible"
        );

        a.finish(&engine).await;
        engine.commit().await.unwrap();
        assert_eq!(engine.commit_generation.current(), before + 2);
        engine.commit().await.unwrap();
        assert_eq!(
            engine.commit_generation.current(),
            before + 2,
            "an idle commit leaves it"
        );
    }

    /// Issue #1499 (the window #1492 left): a put that fails after its WAL
    /// append, while a commit that started before the failure runs, keeps
    /// its record. Writes stop, and the reopen applies the put.
    #[tokio::test]
    async fn a_put_failing_after_a_running_commit_is_applied_on_reopen() {
        let storage = unlocked_memory_storage();
        let schema = title_schema(&["vec"]);
        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();

        let a =
            append_unapplied_put(&engine, "a", vector_doc("alpha", "vec", [1.0, 0.0, 0.0])).await;
        engine
            .put_document("b", vector_doc("beta", "vec", [0.0, 1.0, 0.0]))
            .await
            .unwrap();
        // A commit runs while "a" is unfinished, as one that was already
        // past its stop check when "a" failed would.
        engine.commit().await.unwrap();
        a.fail(LaurusError::storage("injected vector write failure"));
        assert!(engine.write_stop_reason().is_some());
        drop(engine);

        let reopened = Engine::new(storage, schema).await.unwrap();
        assert_eq!(title_hits(&reopened, "alpha").await, vec!["a"]);
        assert_eq!(nearest_id(&reopened, [1.0, 0.0, 0.0]).await, vec!["a"]);
        assert_eq!(title_hits(&reopened, "beta").await, vec!["b"]);
    }

    /// Issue #1499: the guard between a record's append and its finish.
    /// `finish` advances the watermark; `fail` stops writes with its error;
    /// dropping it with neither, which only a panic does since Issue #1517,
    /// stops writes and holds the watermark below it. Outside a panic, as
    /// here, the drop is recorded as a cancellation.
    #[tokio::test]
    async fn a_record_dropped_before_it_finished_stops_writes() {
        let (engine, _storage) = commit_policy_engine(CommitPolicy::Manual).await;
        let (_, seq) = engine.log.append("a", &title_doc("alpha")).unwrap();
        engine.applying(seq, None).finish();
        assert_eq!(engine.applied.watermark(), seq);
        assert!(engine.write_stop_reason().is_none());

        let (_, seq) = engine.log.append("b", &title_doc("bravo")).unwrap();
        let err = engine
            .applying(seq, None)
            .fail(LaurusError::storage("disk full"));
        assert!(err.to_string().contains("disk full"));
        let reason = engine.write_stop_reason().expect("fail stops writes");
        assert!(reason.contains("disk full"), "{reason}");
        assert_eq!(engine.applied.watermark(), seq - 1);

        let (engine, _storage) = commit_policy_engine(CommitPolicy::Manual).await;
        let (_, seq) = engine.log.append("c", &title_doc("charlie")).unwrap();
        drop(engine.applying(seq, None));
        let reason = engine
            .write_stop_reason()
            .expect("a record dropped unfinished stops writes");
        assert!(
            reason.contains("was cancelled before it finished"),
            "{reason}"
        );
        assert_eq!(engine.applied.watermark(), seq - 1);
        assert!(matches!(
            engine.put_document("d", title_doc("delta")).await,
            Err(LaurusError::WritesStopped(_))
        ));
    }

    /// Issue #1499: mutations no longer set the checkpoints, so an engine
    /// dropped without a commit records the watermark for the commit its
    /// lexical writer runs when dropped. The lexical checkpoint is then
    /// persisted as before, and the next open replays the put to the vector
    /// store only.
    #[tokio::test]
    async fn an_engine_dropped_without_a_commit_persists_its_lexical_checkpoint() {
        let storage = unlocked_memory_storage();
        let schema = title_schema(&[]);
        let engine = Engine::new(storage.clone(), schema).await.unwrap();
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        let seq = engine.log.last_seq();
        drop(engine);

        let lexical = LexicalStore::new(
            Arc::new(PrefixedStorage::new("lexical", storage)),
            LexicalIndexConfig::default(),
        )
        .unwrap();
        assert_eq!(lexical.last_wal_seq(), seq);
    }

    /// Issue #1499: a schema change commits the lexical writer outside the
    /// commit ladder, with no mutation in flight, and persists the
    /// watermark as the lexical checkpoint.
    #[tokio::test]
    async fn a_lexical_schema_change_persists_the_lexical_checkpoint() {
        use crate::lexical::core::field::TextOption;
        let (engine, _storage) = commit_policy_engine(CommitPolicy::Manual).await;
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        engine
            .add_field("body", schema::FieldOption::Text(TextOption::default()))
            .await
            .unwrap();
        assert_eq!(engine.lexical.last_wal_seq(), engine.log.last_seq());

        engine.put_document("b", title_doc("beta")).await.unwrap();
        engine.delete_field("body").await.unwrap();
        assert_eq!(engine.lexical.last_wal_seq(), engine.log.last_seq());

        // A lexical rebuild by `update_field`.
        engine.put_document("c", title_doc("gamma")).await.unwrap();
        engine
            .update_field(
                "title",
                schema::FieldOption::Text(TextOption::default().analyzer("keyword")),
                UpdateFieldOptions {
                    reindex: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(engine.lexical.last_wal_seq(), engine.log.last_seq());

        // A metadata-only change commits the lexical writer too (Issue
        // #1494). The analyzer stays, so only `indexed` changes.
        engine.put_document("d", title_doc("delta")).await.unwrap();
        let outcome = engine
            .update_field(
                "title",
                schema::FieldOption::Text(TextOption::default().analyzer("keyword").indexed(false)),
                UpdateFieldOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(
            outcome.classification,
            schema::FieldChangeKind::MetadataOnly
        );
        assert_eq!(engine.lexical.last_wal_seq(), engine.log.last_seq());
    }

    /// Issue #1517: a put takes the vector writer before its WAL append
    /// and holds it to its finish, so nothing after that append waits and
    /// dropping the put's future cannot interrupt it there. The writer lock
    /// is fair: the test holds it, as a running commit would, the put
    /// queues for it, and a request queued behind the put gets it only once
    /// the put released it. The put replaces a previous version, which its
    /// one record names (Issue #1522). Under #1499 the put took the writer
    /// before its appends and again after them, so it waited after its
    /// upsert append, and on an engine without vector fields, whose deletes
    /// need the writer, after the previous version's delete record too,
    /// where a cancellation left the previous version deleted and no new
    /// one.
    #[tokio::test]
    async fn a_put_holds_the_vector_writer_from_before_its_wal_append_to_its_finish() {
        for vector_fields in [&["vec"][..], &[]] {
            let doc = |title: &str, vector: [f32; 3]| {
                if vector_fields.is_empty() {
                    title_doc(title)
                } else {
                    vector_doc(title, "vec", vector)
                }
            };
            let engine = Engine::new(unlocked_memory_storage(), title_schema(vector_fields))
                .await
                .unwrap();
            engine
                .put_document("a", doc("alpha", [1.0, 0.0, 0.0]))
                .await
                .unwrap();
            let seq_before = engine.log.last_seq();

            let held = engine.vector.lock_writer_for_tests().await;
            let mut put = std::pin::pin!(engine.put_document("a", doc("bravo", [0.0, 1.0, 0.0])));
            assert!(futures::poll!(put.as_mut()).is_pending());
            assert_eq!(
                engine.log.last_seq(),
                seq_before,
                "the put waits before its append ({vector_fields:?})"
            );
            let mut queued = Box::pin(engine.vector.lock_writer_for_tests());
            assert!(futures::poll!(queued.as_mut()).is_pending());
            drop(held);
            assert!(
                matches!(futures::poll!(put.as_mut()), std::task::Poll::Ready(Ok(()))),
                "the put does not wait after its append ({vector_fields:?})"
            );
            assert_eq!(
                engine.log.last_seq(),
                seq_before + 1,
                "the put's one record, which names the previous version"
            );
            assert_eq!(engine.applied.watermark(), engine.log.last_seq());
            assert!(engine.write_stop_reason().is_none());
            assert!(futures::poll!(queued.as_mut()).is_ready());
            drop(queued);

            engine.commit().await.unwrap();
            assert_eq!(title_hits(&engine, "bravo").await, vec!["a"]);
            assert!(title_hits(&engine, "alpha").await.is_empty());
        }
    }

    /// Issue #1517: a put whose future is dropped while it waits for the
    /// vector writer, as when a laurus-server client disconnects while a
    /// commit holds the writer, has written nothing: it leaves no WAL
    /// record, keeps the previous version and does not stop writes.
    #[tokio::test]
    async fn a_put_cancelled_while_it_waits_for_the_vector_writer_writes_nothing() {
        let storage = unlocked_memory_storage();
        let schema = title_schema(&["vec"]);
        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine
            .put_document("a", vector_doc("alpha", "vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        let seq_before = engine.log.last_seq();

        let held = engine.vector.lock_writer_for_tests().await;
        let mut put =
            Box::pin(engine.put_document("a", vector_doc("bravo", "vec", [0.0, 1.0, 0.0])));
        assert!(futures::poll!(put.as_mut()).is_pending());
        // The client goes away while the put waits.
        drop(put);
        drop(held);
        assert_eq!(engine.log.last_seq(), seq_before, "no WAL record");
        assert!(engine.write_stop_reason().is_none());
        assert_eq!(title_hits(&engine, "alpha").await, vec!["a"]);
        assert_eq!(nearest_id(&engine, [1.0, 0.0, 0.0]).await, vec!["a"]);

        engine
            .put_document("b", vector_doc("charlie", "vec", [0.0, 0.0, 1.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        drop(engine);

        let reopened = Engine::new(storage, schema).await.unwrap();
        assert_eq!(title_hits(&reopened, "alpha").await, vec!["a"]);
        assert!(title_hits(&reopened, "bravo").await.is_empty());
        assert_eq!(title_hits(&reopened, "charlie").await, vec!["b"]);
    }

    /// Issue #1517: on an engine without vector fields, whose vector store
    /// cannot delete softly, a delete takes the vector writer before its
    /// WAL append. Dropped while it waits for it, the delete has written
    /// nothing and does not stop writes. It used to append its record and
    /// wait in the vector delete after it, where the drop stopped writes.
    #[tokio::test]
    async fn a_delete_cancelled_while_it_waits_for_the_vector_writer_writes_nothing() {
        let engine = Engine::new(unlocked_memory_storage(), title_schema(&[]))
            .await
            .unwrap();
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        engine.commit().await.unwrap();
        let seq_before = engine.log.last_seq();

        let held = engine.vector.lock_writer_for_tests().await;
        let mut delete = Box::pin(engine.delete_documents("a"));
        assert!(futures::poll!(delete.as_mut()).is_pending());
        assert_eq!(
            engine.log.last_seq(),
            seq_before,
            "the delete waits before its append"
        );
        drop(delete);
        drop(held);
        assert!(engine.write_stop_reason().is_none());
        assert_eq!(title_hits(&engine, "alpha").await, vec!["a"]);

        engine.delete_documents("a").await.unwrap();
        engine.commit().await.unwrap();
        assert!(title_hits(&engine, "alpha").await.is_empty());
    }

    /// Issue #1530: `delete_field` of a vector field takes the vector writer
    /// before the index changes. Dropped while it waits for it, as when a
    /// laurus-server client disconnects while a commit holds the writer, it
    /// has removed nothing: the field stays in the schema and the index, and
    /// a later put of it is applied. It used to remove the field from the
    /// index first, so the schema kept a field the index no longer had, and
    /// the next put of it failed after its WAL append, which stopped writes.
    #[tokio::test]
    async fn a_delete_field_cancelled_while_it_waits_for_the_vector_writer_removes_nothing() {
        let engine = Engine::new(unlocked_memory_storage(), title_schema(&["vec"]))
            .await
            .unwrap();
        engine
            .put_document("a", vector_doc("alpha", "vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();

        let held = engine.vector.lock_writer_for_tests().await;
        let mut delete = Box::pin(engine.delete_field("vec"));
        assert!(futures::poll!(delete.as_mut()).is_pending());
        // The client goes away while the call waits.
        drop(delete);
        drop(held);
        assert!(engine.schema().fields.contains_key("vec"));

        engine
            .put_document("b", vector_doc("bravo", "vec", [0.0, 1.0, 0.0]))
            .await
            .unwrap();
        assert!(engine.write_stop_reason().is_none());
        engine.commit().await.unwrap();
        assert_eq!(nearest_id(&engine, [1.0, 0.0, 0.0]).await, vec!["a"]);
        assert_eq!(nearest_id(&engine, [0.0, 1.0, 0.0]).await, vec!["b"]);

        let schema = engine.delete_field("vec").await.unwrap();
        assert!(!schema.fields.contains_key("vec"));
    }

    /// Issue #1530: `add_field` of a vector field commits, then takes the
    /// vector writer before the index changes (Issue #1545). Dropped while
    /// it waits for the writer after its commit, it has added nothing: the
    /// field is in neither the schema nor the index, so adding it again
    /// succeeds. The writer lock is fair: the test holds it, as a running
    /// commit would, `add_field`'s commit queues for it, and a request
    /// queued behind that commit gets the writer before `add_field` asks
    /// for it again in the store. Before #1545 the store added the field
    /// to the index first, and adding it again failed as already existing.
    #[tokio::test]
    async fn an_add_field_cancelled_while_it_waits_for_the_vector_writer_adds_nothing() {
        let engine = Engine::new(unlocked_memory_storage(), title_schema(&["vec"]))
            .await
            .unwrap();
        engine
            .put_document("a", vector_doc("alpha", "vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        let option = schema::FieldOption::Flat(
            crate::vector::core::field::FlatOption::default().dimension(3),
        );

        let held = engine.vector.lock_writer_for_tests().await;
        let mut add = Box::pin(engine.add_field("vec2", option.clone()));
        assert!(futures::poll!(add.as_mut()).is_pending());
        let mut queued = Box::pin(engine.vector.lock_writer_for_tests());
        assert!(futures::poll!(queued.as_mut()).is_pending());
        drop(held);
        assert!(futures::poll!(add.as_mut()).is_pending());
        assert_eq!(
            nearest_id(&engine, [1.0, 0.0, 0.0]).await,
            vec!["a"],
            "add_field's commit ran, so it waits in the store"
        );
        // The client goes away while the call waits.
        drop(add);
        assert!(futures::poll!(queued.as_mut()).is_ready());
        drop(queued);
        assert!(!engine.schema().fields.contains_key("vec2"));

        engine.add_field("vec2", option).await.unwrap();
        engine
            .put_document("b", vector_doc("bravo", "vec2", [0.0, 1.0, 0.0]))
            .await
            .unwrap();
        assert!(engine.write_stop_reason().is_none());
        engine.commit().await.unwrap();
        assert_eq!(nearest_id(&engine, [0.0, 1.0, 0.0]).await, vec!["b"]);
    }

    /// Issue #1517: a delete served by soft deletion, as on an engine whose
    /// vector fields all support it, takes no vector writer lock, so it
    /// does not wait for a commit that holds the writer.
    #[tokio::test]
    async fn a_soft_delete_does_not_wait_for_the_vector_writer() {
        let engine = Engine::new(unlocked_memory_storage(), title_schema(&["vec"]))
            .await
            .unwrap();
        engine
            .put_document("a", vector_doc("alpha", "vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        let seq_before = engine.log.last_seq();

        let held = engine.vector.lock_writer_for_tests().await;
        let mut delete = std::pin::pin!(engine.delete_documents("a"));
        assert!(matches!(
            futures::poll!(delete.as_mut()),
            std::task::Poll::Ready(Ok(()))
        ));
        assert_eq!(engine.log.last_seq(), seq_before + 1);
        drop(held);

        engine.commit().await.unwrap();
        assert!(title_hits(&engine, "alpha").await.is_empty());
        assert!(nearest_id(&engine, [1.0, 0.0, 0.0]).await.is_empty());
    }

    /// Issue #1517: a put that soft-deletes its previous version drops the
    /// cached vector searcher, which waits for whoever holds the searcher
    /// cache's lock, only after it released the vector writer, so other
    /// puts and commits do not wait behind it. The test holds the cache's
    /// read lock, as a search does while it takes the searcher (Issue
    /// #1842), and runs the put on another thread, where it blocks; the
    /// writer must be free by then.
    #[test]
    fn a_put_releases_the_vector_writer_before_it_waits_for_the_searcher_cache() {
        let runtime = || {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap()
        };
        let engine = runtime().block_on(async {
            let engine = Engine::new(unlocked_memory_storage(), title_schema(&["vec"]))
                .await
                .unwrap();
            engine
                .put_document("a", vector_doc("alpha", "vec", [1.0, 0.0, 0.0]))
                .await
                .unwrap();
            engine.commit().await.unwrap();
            engine
        });
        let seq_before = engine.log.last_seq();

        let search = engine.vector.read_searcher_cache_for_tests();
        let (written, writer_free, waiting) = std::thread::scope(|scope| {
            let put = scope.spawn(|| {
                runtime()
                    .block_on(engine.put_document("a", vector_doc("bravo", "vec", [0.0, 1.0, 0.0])))
            });
            // Wait until the put wrote its record (Issue #1522: one, which
            // names the previous version) and released the writer. Without
            // the deferral it blocks in its soft delete, after the append
            // but holding the writer, so this times out.
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            let (mut written, mut writer_free) = (false, false);
            while !(written && writer_free) && std::time::Instant::now() < deadline {
                written = engine.log.last_seq() == seq_before + 1;
                writer_free = written && engine.vector.writer_lock_is_free_for_tests();
                std::thread::sleep(Duration::from_millis(1));
            }
            let waiting = !put.is_finished();
            drop(search);
            put.join().unwrap().unwrap();
            (written, writer_free, waiting)
        });
        assert!(written, "the put wrote its record");
        assert!(writer_free, "the put released the vector writer");
        assert!(waiting, "the put waited for the searcher cache after that");
        assert!(engine.write_stop_reason().is_none());
    }

    /// Delays the first `file_exists` of the WAL (`engine.wal`), the first
    /// thing recovery does with it, so that a timer running alongside
    /// recovery gets many ticks before the WAL is read.
    #[derive(Debug)]
    struct SlowWalStorage {
        inner: Arc<dyn Storage>,
        delay: std::sync::atomic::AtomicBool,
    }

    impl Storage for SlowWalStorage {
        fn open_input(&self, name: &str) -> Result<Box<dyn crate::storage::StorageInput>> {
            self.inner.open_input(name)
        }
        fn create_output(&self, name: &str) -> Result<Box<dyn crate::storage::StorageOutput>> {
            self.inner.create_output(name)
        }
        fn create_output_append(
            &self,
            name: &str,
        ) -> Result<Box<dyn crate::storage::StorageOutput>> {
            self.inner.create_output_append(name)
        }
        fn file_exists(&self, name: &str) -> bool {
            if name == "engine.wal" && self.delay.swap(false, Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(300));
            }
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
            self.inner.sync()
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    /// Issue #1502: the `CommitPolicy::Interval` timer starts only after
    /// recovery. It used to run alongside `recover`: on an index no commit
    /// had checkpointed, a tick before the replay saw `last_seq()` and its
    /// retain point both at 0, took `truncate_retaining_after`'s fast path
    /// and emptied the WAL a crash had left before it was replayed.
    #[tokio::test]
    async fn interval_timer_does_not_commit_before_recovery_reads_the_wal() {
        let inner = unlocked_memory_storage();
        let schema = title_schema(&[]);

        let engine = Engine::new(inner.clone(), schema.clone()).await.unwrap();
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        // Crash before any commit: no store has a checkpoint yet.
        std::mem::forget(engine);

        let storage: Arc<dyn Storage> = Arc::new(SlowWalStorage {
            inner,
            delay: std::sync::atomic::AtomicBool::new(true),
        });
        let reopened = Engine::builder(storage, schema)
            .commit_policy(CommitPolicy::Interval(Duration::from_millis(1)))
            .build()
            .await
            .unwrap();
        assert_eq!(title_hits(&reopened, "alpha").await, vec!["a"]);
    }

    /// Issue #1326: an index a build predating the fix already left with a
    /// deterministically-rejected WAL record must still open. `index_internal`
    /// can no longer produce such a record (it validates before appending),
    /// so this test bypasses it and appends directly via `log.append` —
    /// exactly as the old binary's `index_internal` would have, after its
    /// vector-store rejection left the record behind.
    #[tokio::test]
    async fn recover_discards_a_record_an_older_build_already_poisoned() {
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::TextOption;
        use crate::vector::core::field::FlatOption;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field("title", FieldOption::Text(TextOption::default()))
            .add_field("vec", FieldOption::Flat(FlatOption::default().dimension(3)))
            .build();
        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();

        // "a" is a normal, fully-applied document.
        engine.put_document("a", title_doc("alpha")).await.unwrap();

        // "poison" is appended directly, skipping `index_internal`'s
        // pre-append validation — the 2-dimensional vector can never apply
        // against the 3-dimensional field, so this reproduces exactly what
        // an old build's post-append rejection would have left in the WAL.
        let poison_doc = Document::builder()
            .add_text("title", "poison")
            .add_vector("vec", vec![1.0, 0.0])
            .build();
        engine.log.append("poison", &poison_doc).unwrap();

        // Crash: drop without a commit, leaving both records WAL-only.
        drop(engine);
        assert!(
            wal_bytes(&storage) > 0,
            "precondition: WAL has pending records"
        );

        // Reopen must succeed — recovery discards the poisoned record
        // instead of failing `Engine::new`/`build` outright.
        let reopened = Engine::new(storage.clone(), schema)
            .await
            .expect("recovery must discard the poisoned record, not fail to open");

        assert_eq!(
            wal_bytes(&storage),
            0,
            "the discarded record must not linger in the WAL after recovery's own commit"
        );
        assert_eq!(
            reopened.stats().unwrap().document_count,
            1,
            "only 'a' must exist; the poisoned record must not have been applied"
        );

        use crate::lexical::search::searcher::LexicalSearchQuery;
        let alpha = crate::engine::search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("title:alpha"))
            .limit(10)
            .build();
        assert_eq!(reopened.search(alpha).await.unwrap().results.len(), 1);
    }

    /// Issue #1604: an index an older build left with a `NaN` in an indexed
    /// field's WAL record must open again. That build accepted the value at
    /// put, and the BKD writer rejected it at every commit, the commit that
    /// ends `recover` included, so the index could not open; the CLI, which
    /// opens the index for every command, could not even delete the
    /// document. Put now rejects such a value before the append, so this
    /// test appends the record directly, as that build did. The lexical
    /// analysis rejects the `NaN` point with `InvalidArgument`, and
    /// `recover` discards the record.
    #[tokio::test]
    async fn recover_discards_a_record_with_a_nan_point_an_older_build_left() {
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::{FloatOption, TextOption};

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field("title", FieldOption::Text(TextOption::default()))
            .add_field("price", FieldOption::Float(FloatOption::default()))
            .build();
        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine.put_document("a", title_doc("alpha")).await.unwrap();

        let nan_doc = Document::builder()
            .add_text("title", "nan")
            .add_float("price", f64::NAN)
            .build();
        engine.log.append("nan", &nan_doc).unwrap();

        // Crash: drop without a commit, leaving both records WAL-only.
        drop(engine);
        assert!(
            wal_bytes(&storage) > 0,
            "precondition: WAL has pending records"
        );

        let reopened = Engine::new(storage.clone(), schema)
            .await
            .expect("recovery must discard the NaN record, not fail to open");
        assert_eq!(
            wal_bytes(&storage),
            0,
            "the discarded record must not linger in the WAL"
        );
        assert_eq!(
            reopened.stats().unwrap().document_count,
            1,
            "only 'a' must exist; the NaN record must not have been applied"
        );
        assert_eq!(title_hits(&reopened, "alpha").await, vec!["a"]);

        // And the index commits again.
        reopened.put_document("b", title_doc("beta")).await.unwrap();
        reopened.commit().await.unwrap();
        assert_eq!(title_hits(&reopened, "beta").await, vec!["b"]);
    }

    /// Issue #1522: a put's record that recovery discards keeps the
    /// versions it would have replaced. A put is one record, naming its
    /// previous versions, and recovery deletes them only after everything
    /// that can reject the document, as a put does before its append. As in
    /// the test above, the record is appended directly, past the
    /// validation of `index_internal`, with a vector of the wrong
    /// dimension.
    #[tokio::test]
    async fn recover_discards_a_put_record_and_keeps_the_versions_it_replaces() {
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::TextOption;
        use crate::vector::core::field::FlatOption;

        // Unlocked: the crash below leaves the engine's lock held.
        let storage = unlocked_memory_storage();
        let schema = Schema::builder()
            .add_field("title", FieldOption::Text(TextOption::default()))
            .add_field("vec", FieldOption::Flat(FlatOption::default().dimension(3)))
            .build();
        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        engine.commit().await.unwrap();

        let previous = engine.lexical.find_doc_ids_by_term("_id", "a").unwrap();
        assert_eq!(previous.len(), 1, "precondition: one version of a");
        let poison_doc = Document::builder()
            .add_text("_id", "a")
            .add_text("title", "poison")
            .add_vector("vec", vec![1.0, 0.0])
            .build();
        engine.log.append_put("a", &poison_doc, &previous).unwrap();
        // Crash: the record is in the WAL only.
        std::mem::forget(engine);

        let reopened = Engine::new(storage.clone(), schema)
            .await
            .expect("recovery must discard the poisoned record, not fail to open");
        let titles: Vec<_> = reopened
            .get_documents("a")
            .await
            .unwrap()
            .iter()
            .filter_map(|doc| doc.fields.get("title").cloned())
            .collect();
        assert_eq!(
            titles,
            [DataValue::Text("alpha".to_string())],
            "the discarded put keeps its previous version"
        );
    }

    /// Issue #1479: a `put` whose vector writer cannot be created must fail
    /// before anything durable or destructive happens: no WAL record, the
    /// previous version kept, and the index still opens. The writer fails
    /// here for an HNSW field with `m` 0, which a schema an older server
    /// persisted for an omitted `m` can hold, and it fails even for a
    /// document without vectors. The `put` used to delete the previous
    /// version and leave a WAL record whose replay failed every later open
    /// with the same error.
    #[tokio::test]
    async fn put_failing_to_create_the_vector_writer_leaves_no_trace() {
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::TextOption;
        use crate::lexical::search::searcher::LexicalSearchQuery;
        use crate::vector::core::field::HnswOption;

        async fn alpha_hits(engine: &Engine) -> usize {
            let request = crate::engine::search::SearchRequestBuilder::new()
                .lexical_query(LexicalSearchQuery::from("title:alpha"))
                .limit(10)
                .build();
            engine.search(request).await.unwrap().results.len()
        }

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let text_only = Schema::builder()
            .add_field("title", FieldOption::Text(TextOption::default()))
            .build();
        let engine = Engine::new(storage.clone(), text_only.clone())
            .await
            .unwrap();
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        engine.commit().await.unwrap();
        drop(engine);

        // Not checked by `validate_for_create`, like the persisted schema.
        let mut broken = text_only;
        broken.fields.insert(
            "vec".to_string(),
            FieldOption::Hnsw(HnswOption::new(2).m(0)),
        );
        let engine = Engine::new(storage.clone(), broken.clone()).await.unwrap();

        let err = engine
            .put_document("a", title_doc("bravo"))
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("HNSW parameter m must be >= 2"),
            "unexpected error: {err}"
        );
        assert_eq!(
            wal_bytes(&storage),
            0,
            "a put rejected while creating the vector writer must not reach the WAL"
        );
        assert_eq!(
            alpha_hits(&engine).await,
            1,
            "the previous version must stay"
        );
        drop(engine);

        let reopened = Engine::new(storage.clone(), broken)
            .await
            .expect("the index must still open");
        assert_eq!(alpha_hits(&reopened).await, 1);
    }

    /// Which file names a [`FaultStorage`] fails, and on which calls.
    type FaultRule = fn(&str) -> bool;

    /// A [`Storage`] over `inner` that, while armed, fails `open_input` or
    /// file creation (`create_output`, `create_temp_output`) for the file
    /// names a rule accepts, and records the failures (Issue #1492). It can
    /// also fail `flush_and_sync` on the outputs it opened for appending,
    /// which only the WAL opens (Issue #1537).
    ///
    /// It has no lock manager, so a test can open the index over it again
    /// after `std::mem::forget`ting the engine. That is how these tests
    /// crash an engine: forgetting it runs no drop-time commit.
    #[derive(Debug)]
    struct FaultStorage {
        inner: Arc<dyn Storage>,
        fail_open: parking_lot::Mutex<Option<FaultRule>>,
        fail_create: parking_lot::Mutex<Option<FaultRule>>,
        /// Shared with every [`FaultOutput`] this storage opened.
        fail_sync: Arc<std::sync::atomic::AtomicBool>,
        fired: Arc<AtomicU64>,
        /// The name of each `open_input` or file creation that was failed,
        /// in order.
        failed_names: parking_lot::Mutex<Vec<String>>,
    }

    impl FaultStorage {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: Arc::new(MemoryStorage::new(Default::default())),
                fail_open: parking_lot::Mutex::new(None),
                fail_create: parking_lot::Mutex::new(None),
                fail_sync: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                fired: Arc::new(AtomicU64::new(0)),
                failed_names: parking_lot::Mutex::new(Vec::new()),
            })
        }

        /// Fail every `open_input` of a name `rule` accepts until disarmed.
        fn fail_open(&self, rule: FaultRule) {
            *self.fail_open.lock() = Some(rule);
        }

        /// Fail every file creation of a name `rule` accepts until disarmed.
        fn fail_create(&self, rule: FaultRule) {
            *self.fail_create.lock() = Some(rule);
        }

        /// Fail every `flush_and_sync` of an output opened for appending
        /// until disarmed, also of one opened before this call.
        fn fail_sync(&self) {
            self.fail_sync.store(true, Ordering::SeqCst);
        }

        fn disarm(&self) {
            *self.fail_open.lock() = None;
            *self.fail_create.lock() = None;
            self.fail_sync.store(false, Ordering::SeqCst);
        }

        /// How many calls were failed so far.
        fn fired(&self) -> u64 {
            self.fired.load(Ordering::SeqCst)
        }

        /// How many calls were failed so far on the file that `error`, an
        /// injected failure, names.
        fn fired_on_the_file_of(&self, error: &LaurusError) -> usize {
            let error = error.to_string();
            let names = self.failed_names.lock();
            names.iter().filter(|name| error.contains(*name)).count()
        }

        fn check(&self, rule: &parking_lot::Mutex<Option<FaultRule>>, name: &str) -> Result<()> {
            // Not held while the rule runs, which may block.
            let rule = *rule.lock();
            if rule.is_some_and(|rule| rule(name)) {
                self.fired.fetch_add(1, Ordering::SeqCst);
                self.failed_names.lock().push(name.to_string());
                return Err(LaurusError::storage(format!("injected failure on {name}")));
            }
            Ok(())
        }
    }

    impl Storage for FaultStorage {
        fn loading_mode(&self) -> crate::storage::LoadingMode {
            self.inner.loading_mode()
        }
        fn open_input(&self, name: &str) -> Result<Box<dyn crate::storage::StorageInput>> {
            self.check(&self.fail_open, name)?;
            self.inner.open_input(name)
        }
        fn create_output(&self, name: &str) -> Result<Box<dyn crate::storage::StorageOutput>> {
            self.check(&self.fail_create, name)?;
            self.inner.create_output(name)
        }
        fn create_output_append(
            &self,
            name: &str,
        ) -> Result<Box<dyn crate::storage::StorageOutput>> {
            Ok(Box::new(FaultOutput {
                inner: self.inner.create_output_append(name)?,
                fail_sync: Arc::clone(&self.fail_sync),
                fired: Arc::clone(&self.fired),
            }))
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
            self.check(&self.fail_create, prefix)?;
            self.inner.create_temp_output(prefix)
        }
        fn sync(&self) -> Result<()> {
            self.inner.sync()
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    /// An output a [`FaultStorage`] opened for appending: it fails
    /// `flush_and_sync` while the storage's sync failure is armed, and
    /// passes everything else through (Issue #1537).
    #[derive(Debug)]
    struct FaultOutput {
        inner: Box<dyn crate::storage::StorageOutput>,
        fail_sync: Arc<std::sync::atomic::AtomicBool>,
        fired: Arc<AtomicU64>,
    }

    impl std::io::Write for FaultOutput {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.inner.write(buf)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }

    impl std::io::Seek for FaultOutput {
        fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    impl crate::storage::StorageOutput for FaultOutput {
        fn flush_and_sync(&mut self) -> Result<()> {
            if self.fail_sync.load(Ordering::SeqCst) {
                self.fired.fetch_add(1, Ordering::SeqCst);
                return Err(LaurusError::storage("injected sync failure"));
            }
            self.inner.flush_and_sync()
        }

        fn position(&self) -> Result<u64> {
            self.inner.position()
        }

        fn close(&mut self) -> Result<()> {
            self.inner.close()
        }
    }

    /// An analyzer that fails on any text containing "boom" and analyzes
    /// everything else like [`StandardAnalyzer`] (Issue #1492).
    ///
    /// It fails with [`LaurusError::Analysis`], the error the Lindera
    /// tokenizer returns, rather than `InvalidArgument`, which recovery
    /// would quarantine instead of failing the open.
    #[derive(Debug)]
    struct BoomAnalyzer(StandardAnalyzer);

    impl Analyzer for BoomAnalyzer {
        fn analyze(&self, text: &str) -> Result<crate::analysis::token::TokenStream> {
            if text.contains("boom") {
                return Err(LaurusError::analysis(format!("cannot analyze '{text}'")));
            }
            self.0.analyze(text)
        }

        fn name(&self) -> &str {
            "boom"
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// An engine over `storage` with one text field, `title`, analyzed by
    /// [`BoomAnalyzer`].
    async fn boom_engine(storage: Arc<FaultStorage>) -> Result<Engine> {
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::TextOption;

        let schema = Schema::builder()
            .add_field("title", FieldOption::Text(TextOption::default()))
            .build();
        Engine::builder(storage, schema)
            .analyzer(Arc::new(BoomAnalyzer(StandardAnalyzer::new()?)))
            .build()
            .await
    }

    /// The `title` of every live version of `id`, sorted.
    async fn titles(engine: &Engine, id: &str) -> Vec<String> {
        let mut titles: Vec<String> = engine
            .get_documents(id)
            .await
            .unwrap()
            .iter()
            .filter_map(|doc| match doc.fields.get("title") {
                Some(DataValue::Text(title)) => Some(title.clone()),
                _ => None,
            })
            .collect();
        titles.sort();
        titles
    }

    /// Issue #1492: a put whose lexical analysis fails must fail before
    /// anything durable or destructive happens, as an embedding rejection
    /// does (Issue #1326): the previous version stays, the WAL gets no
    /// record, and the index still opens. Analysis used to run only after
    /// the WAL append, so the put deleted the previous version and left a
    /// record whose replay failed every later open with the same error.
    #[tokio::test]
    async fn put_failing_lexical_analysis_leaves_no_trace() {
        for commit_first in [true, false] {
            let storage = FaultStorage::new();
            let dyn_storage: Arc<dyn Storage> = storage.clone();
            let engine = boom_engine(storage.clone()).await.unwrap();
            engine.put_document("a", title_doc("alpha")).await.unwrap();
            if commit_first {
                engine.commit().await.unwrap();
            }
            let wal_before = wal_bytes(&dyn_storage);

            let err = engine
                .put_document("a", title_doc("boom"))
                .await
                .unwrap_err();
            assert!(matches!(err, LaurusError::Analysis(_)), "put: {err}");
            let err = engine
                .add_document("a", title_doc("boom"))
                .await
                .unwrap_err();
            assert!(matches!(err, LaurusError::Analysis(_)), "add: {err}");
            let err = engine
                .put_documents(vec![("a".to_string(), title_doc("boom"))])
                .await
                .unwrap_err();
            assert!(
                matches!(
                    &err,
                    LaurusError::BatchIngest { source, .. }
                        if matches!(**source, LaurusError::Analysis(_))
                ),
                "put_documents: {err}"
            );

            assert_eq!(
                wal_bytes(&dyn_storage),
                wal_before,
                "a document the analyzer rejects must not reach the WAL (commit first: {commit_first})"
            );
            assert_eq!(
                titles(&engine, "a").await,
                ["alpha"],
                "the previous version must stay (commit first: {commit_first})"
            );

            std::mem::forget(engine);
            let reopened = boom_engine(storage.clone())
                .await
                .expect("the index must still open");
            assert_eq!(titles(&reopened, "a").await, ["alpha"]);
        }
    }

    /// Whether `error` refuses an empty external id.
    fn refuses_an_empty_id(error: &LaurusError) -> bool {
        matches!(
            error,
            LaurusError::InvalidArgument(message)
                if message == "the external id of a document must not be empty"
        )
    }

    /// Issue #2160: a document with an empty external id is refused before
    /// anything is written. It was stored, and could then not be replaced,
    /// read or deleted by its id.
    #[tokio::test]
    async fn a_document_with_an_empty_id_is_refused_and_leaves_no_trace() {
        let (engine, storage) = commit_policy_engine(CommitPolicy::Manual).await;
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        let wal_before = wal_bytes(&storage);
        // The default policy adds an undeclared field of a put to the schema.
        let doc = || {
            Document::builder()
                .add_text("title", "nameless")
                .add_text("undeclared", "nameless")
                .build()
        };
        let batch = || vec![(String::new(), doc())];

        let refused = [
            ("put_document", engine.put_document("", doc()).await),
            ("add_document", engine.add_document("", doc()).await),
        ];
        for (call, result) in refused {
            let err = result.expect_err(call);
            assert!(refuses_an_empty_id(&err), "{call}: {err}");
        }
        let refused = [
            ("put_documents", engine.put_documents(batch()).await),
            ("add_documents", engine.add_documents(batch()).await),
        ];
        for (call, result) in refused {
            let err = result.expect_err(call);
            assert!(
                matches!(
                    &err,
                    LaurusError::BatchIngest { failed_index: 0, applied: 0, source, .. }
                        if refuses_an_empty_id(source)
                ),
                "{call}: {err}"
            );
        }

        assert_eq!(wal_bytes(&storage), wal_before, "nothing reaches the WAL");
        assert!(
            !engine.schema().fields.contains_key("undeclared"),
            "the fields of a refused document are not added to the schema"
        );
        engine.commit().await.unwrap();
        assert!(title_hits(&engine, "nameless").await.is_empty());
        assert_eq!(title_hits(&engine, "alpha").await, ["a"]);
    }

    /// Issue #2160: an empty external id within a batch fails the batch at its
    /// position, and the documents before it stay applied, as for any other
    /// document that is refused. The batch is long enough for its documents to
    /// be analyzed ahead of their turn.
    #[tokio::test]
    async fn an_empty_id_within_a_batch_keeps_the_documents_before_it() {
        for as_chunk in [false, true] {
            let engine = title_only_engine().await;
            let mut docs: Vec<_> = (0..40)
                .map(|i| batch_entry(&format!("d{i}"), "common"))
                .collect();
            docs[30].0 = String::new();

            let result = if as_chunk {
                engine.add_documents(docs).await
            } else {
                engine.put_documents(docs).await
            };
            let err = result.unwrap_err();
            assert!(
                matches!(
                    &err,
                    LaurusError::BatchIngest { failed_index: 30, failed_id, applied: 30, source }
                        if failed_id.is_empty() && refuses_an_empty_id(source)
                ),
                "as_chunk {as_chunk}: {err}"
            );
            assert_eq!(engine.get_documents("d29").await.unwrap().len(), 1);
            assert!(engine.get_documents("d31").await.unwrap().is_empty());
            engine.commit().await.unwrap();
            assert_eq!(engine.stats().unwrap().document_count, 30);
        }
    }

    /// Issue #2160: reading or deleting by an empty external id is a mistake
    /// of the caller. The read gave no documents, and the delete succeeded
    /// without deleting anything. An id that no document has still does so.
    #[tokio::test]
    async fn reading_or_deleting_by_an_empty_id_is_refused() {
        let engine = title_only_engine().await;
        engine.put_document("a", title_doc("alpha")).await.unwrap();

        let err = engine.get_documents("").await.unwrap_err();
        assert!(refuses_an_empty_id(&err), "get_documents: {err}");
        let err = engine.delete_documents("").await.unwrap_err();
        assert!(refuses_an_empty_id(&err), "delete_documents: {err}");

        assert!(engine.get_documents("missing").await.unwrap().is_empty());
        engine.delete_documents("missing").await.unwrap();
        assert_eq!(titles(&engine, "a").await, ["alpha"]);
    }

    /// Issue #2160: an index whose WAL holds a document that an older build
    /// stored under an empty external id still opens, with that document in
    /// it. A put refuses the id now, so the test appends the record itself.
    #[tokio::test]
    async fn a_wal_record_with_an_empty_id_is_still_replayed() {
        let (engine, storage) = commit_policy_engine(CommitPolicy::Manual).await;
        let schema = engine.schema();
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        let nameless = Document::builder()
            .add_text("title", "nameless")
            .add_text(schema::RESERVED_ID_FIELD, "")
            .build();
        engine.log.append("", &nameless).unwrap();
        drop(engine);
        assert!(
            wal_bytes(&storage) > 0,
            "both documents are only in the WAL"
        );

        let reopened = Engine::new(storage, schema).await.unwrap();
        assert_eq!(title_hits(&reopened, "alpha").await, ["a"]);
        assert_eq!(title_hits(&reopened, "nameless").await, [""]);
    }

    /// Issue #1492: the lexical writer flushes a full buffer before a
    /// document's WAL record is written, not after the document entered
    /// the buffer. Segments are written in the background, two at a time
    /// (Issues #2057 and #2067), so a flush that fails, twice, fails the first
    /// put after two more buffers are full.
    /// It does so before anything durable or destructive happens, and all
    /// three buffers keep their documents, so a later put flushes them. The
    /// flush used to run after the append and after the document was buffered:
    /// the put failed with its previous version deleted, and the document
    /// stayed buffered, without its vectors, and in the WAL.
    #[tokio::test]
    async fn put_failing_to_flush_the_lexical_buffer_leaves_no_trace() {
        // One below the writer's default `max_buffered_docs`, which the
        // engine does not expose.
        const FILL: usize = crate::lexical::index::inverted::writer::DEFAULT_MAX_BUFFERED_DOCS - 1;

        let storage = FaultStorage::new();
        let dyn_storage: Arc<dyn Storage> = storage.clone();
        let engine = boom_engine(storage.clone()).await.unwrap();
        engine
            .put_document("keep", title_doc("alpha"))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        let fill = async |prefix: &str| {
            let docs = (0..FILL).map(|i| (format!("{prefix}-{i}"), title_doc("fill")));
            engine.put_documents(docs.collect()).await.unwrap();
        };
        fill("first").await;

        storage.fail_create(|name| name.starts_with("lexical/segment_"));
        // The first put fills the buffer. Each of the others hands a full one
        // over to a write that fails, and the next buffer fills.
        engine
            .put_document("keep", title_doc("alpha two"))
            .await
            .unwrap();
        for (title, prefix) in [("bravo", "second"), ("charlie", "third")] {
            engine.put_document("keep", title_doc(title)).await.unwrap();
            fill(prefix).await;
        }
        assert_eq!(titles(&engine, "keep").await, ["charlie"]);

        let wal_before = wal_bytes(&dyn_storage);
        let err = engine
            .put_document("keep", title_doc("delta"))
            .await
            .expect_err("the put must hit the failing flush");
        // Once on the thread of the older of the two writes, and once more
        // here. The put does not wait for the newer one, whose thread may not
        // have come to its first file yet (Issue #2073).
        assert_eq!(
            storage.fired_on_the_file_of(&err),
            2,
            "the write must be made again: {err}"
        );
        assert!(
            err.to_string().contains("injected failure"),
            "unexpected error: {err}"
        );
        assert_eq!(
            wal_bytes(&dyn_storage),
            wal_before,
            "the failed put must not reach the WAL"
        );
        assert_eq!(
            titles(&engine, "keep").await,
            ["charlie"],
            "the version before the failed put must stay"
        );
        engine
            .commit()
            .await
            .expect_err("nor can the segment be committed");

        storage.disarm();
        engine
            .put_document("keep", title_doc("echo"))
            .await
            .expect("the writer must still accept documents and flush them");
        assert_eq!(titles(&engine, "keep").await, ["echo"]);

        // A crash, but for the segment being written, whose thread would
        // outlive it.
        engine.lexical.abandon_writer();
        std::mem::forget(engine);
        let reopened = boom_engine(storage.clone()).await.unwrap();
        assert_eq!(titles(&reopened, "keep").await, ["echo"]);
        assert_eq!(
            reopened.stats().unwrap().document_count,
            3 * FILL as u64 + 1,
            "every buffered document must survive the failed flush"
        );
    }

    /// How many segment files the document store in `storage` has.
    fn document_segment_files(storage: &dyn Storage) -> usize {
        let names = storage.list_files().unwrap();
        let segments = names
            .iter()
            .filter(|name| name.starts_with("documents/doc_segment_"));
        segments.count()
    }

    /// Issue #630: a put writes the stored documents out before its WAL
    /// append when they fill their buffer. When that fails, the put fails
    /// alone: it leaves no record and keeps the previous version, and the
    /// next put writes them.
    #[tokio::test]
    async fn put_failing_to_flush_the_stored_documents_leaves_no_trace() {
        let faults = FaultStorage::new();
        let storage: Arc<dyn Storage> = faults.clone();
        let builder = || {
            Engine::builder(storage.clone(), title_schema(&["vec"])).max_pending_document_bytes(1)
        };
        let engine = builder().build().await.unwrap();
        engine
            .put_document("keep", title_doc("alpha"))
            .await
            .unwrap();

        faults.fail_create(|name| name.starts_with("documents/doc_segment_"));
        let wal_before = wal_bytes(&storage);
        let err = engine
            .put_document("keep", title_doc("bravo"))
            .await
            .expect_err("the put must hit the failing flush");
        assert!(err.to_string().contains("injected failure"), "{err}");
        assert_eq!(wal_bytes(&storage), wal_before, "no record of the put");
        assert_eq!(titles(&engine, "keep").await, ["alpha"]);
        assert!(engine.write_stop_reason().is_none());

        faults.disarm();
        engine
            .put_document("keep", title_doc("charlie"))
            .await
            .unwrap();
        assert_eq!(document_segment_files(&*storage), 1);
        assert_eq!(titles(&engine, "keep").await, ["charlie"]);
        std::mem::forget(engine);
        let reopened = builder().build().await.unwrap();
        assert_eq!(titles(&reopened, "keep").await, ["charlie"]);
    }

    /// Issue #630: while a put writes the stored documents out, other puts
    /// wait without blocking a thread of the runtime, so reads go on.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn puts_waiting_for_a_flush_of_the_stored_documents_block_no_thread() {
        use std::sync::atomic::AtomicBool;
        use std::time::{Duration, Instant};

        const LIMIT: Duration = Duration::from_secs(10);
        static WRITING: AtomicBool = AtomicBool::new(false);
        static RELEASED: AtomicBool = AtomicBool::new(false);
        // Whether the write went on without being released. A timeout on the
        // read could not tell: with both threads blocked, no timer fires.
        static GAVE_UP: AtomicBool = AtomicBool::new(false);
        let storage = FaultStorage::new();
        let engine = Engine::builder(storage.clone(), title_schema(&["vec"]))
            .max_pending_document_bytes(1)
            .build()
            .await
            .unwrap();
        let engine = Arc::new(engine);
        engine.put_document("a", title_doc("alpha")).await.unwrap();

        storage.fail_create(|name| {
            if name.starts_with("documents/doc_segment_") {
                WRITING.store(true, Ordering::SeqCst);
                let start = Instant::now();
                while !RELEASED.load(Ordering::SeqCst) {
                    if start.elapsed() > LIMIT {
                        GAVE_UP.store(true, Ordering::SeqCst);
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            false
        });
        let put = |id: &'static str| {
            let engine = engine.clone();
            tokio::spawn(async move { engine.put_document(id, title_doc("beta")).await })
        };
        let mut puts = vec![put("b")];
        let start = Instant::now();
        while !WRITING.load(Ordering::SeqCst) {
            assert!(start.elapsed() < LIMIT, "the write must begin");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        // One of the two threads writes. The other runs these puts up to
        // where they wait, and then the read.
        puts.extend(["c", "d", "e"].map(put));
        let reader = engine.clone();
        let read = tokio::spawn(async move { titles(&reader, "a").await });
        let read = read.await.unwrap();
        assert!(!GAVE_UP.load(Ordering::SeqCst), "the read must not wait");

        RELEASED.store(true, Ordering::SeqCst);
        for put in puts {
            put.await.unwrap().unwrap();
        }
        assert_eq!(read, ["alpha"]);
    }

    /// Issue #630: documents whose stored fields are written before a commit
    /// can be replaced and deleted like others, and are found by no search
    /// until the commit.
    #[tokio::test]
    async fn documents_stored_before_a_commit_follow_it() {
        let storage = unlocked_memory_storage();
        let builder =
            || Engine::builder(storage.clone(), title_schema(&[])).max_pending_document_bytes(1);
        let engine = builder().build().await.unwrap();
        for (id, title) in [
            ("a", "alpha"),
            ("b", "beta"),
            ("c", "gamma"),
            ("a", "delta"),
        ] {
            engine.put_document(id, title_doc(title)).await.unwrap();
        }
        engine.delete_documents("b").await.unwrap();
        assert_eq!(engine.log.document_segments().len(), 3);
        assert_eq!(titles(&engine, "a").await, ["delta"]);
        assert!(titles(&engine, "b").await.is_empty());
        assert_eq!(titles(&engine, "c").await, ["gamma"]);
        assert!(title_hits(&engine, "gamma").await.is_empty());

        engine.commit().await.unwrap();
        for engine in [engine, builder().build().await.unwrap()] {
            assert_eq!(titles(&engine, "a").await, ["delta"]);
            assert_eq!(title_hits(&engine, "delta").await, ["a"]);
            assert_eq!(title_hits(&engine, "gamma").await, ["c"]);
            assert!(title_hits(&engine, "alpha").await.is_empty());
            assert!(title_hits(&engine, "beta").await.is_empty());
        }
    }

    /// Issue #630: a recovery writes the stored documents out as puts do, so
    /// that it does not hold every document of the WAL in memory. The files
    /// the crashed engine wrote are deleted before.
    #[tokio::test]
    async fn a_recovery_writes_the_stored_documents_it_replays() {
        let storage = unlocked_memory_storage();
        let builder =
            || Engine::builder(storage.clone(), title_schema(&[])).max_pending_document_bytes(1);
        let engine = builder().build().await.unwrap();
        let documents = [
            ("a", "alpha"),
            ("b", "beta"),
            ("c", "gamma"),
            ("d", "delta"),
        ];
        for (id, title) in documents {
            engine.put_document(id, title_doc(title)).await.unwrap();
        }
        assert_eq!(engine.log.document_segments().len(), 3);
        std::mem::forget(engine);

        let reopened = builder().build().await.unwrap();
        // One before each record but the first, and the one of the commit
        // that ends the recovery.
        assert_eq!(reopened.log.document_segments().len(), 4);
        assert_eq!(document_segment_files(&*storage), 4);
        for (id, title) in documents {
            assert_eq!(titles(&reopened, id).await, [title]);
            assert_eq!(title_hits(&reopened, title).await, [id]);
        }
    }

    /// The ids of the segments the vector field `field` has files of in
    /// `storage`.
    fn vector_segment_files(storage: &dyn Storage, field: &str) -> BTreeSet<String> {
        let prefix = format!("vector/{field}/");
        let names = storage.list_files().unwrap();
        names
            .iter()
            .filter_map(|name| name.strip_prefix(&prefix))
            .filter(|name| name.starts_with("segment_"))
            .filter_map(|name| name.split('.').next())
            .map(str::to_string)
            .collect()
    }

    /// Documents of [`vector_doc`]s with an axis each, for `vector_fields`
    /// of [`title_schema`].
    const AXES: [(&str, [f32; 3]); 3] = [
        ("a", [1.0, 0.0, 0.0]),
        ("b", [0.0, 1.0, 0.0]),
        ("c", [0.0, 0.0, 1.0]),
    ];

    /// Issue #630: a put writes the vectors out before its WAL append when
    /// they fill their buffer. When that fails, the put fails alone: it
    /// leaves no record and no file, and keeps the previous version, and the
    /// next put writes them.
    #[tokio::test]
    async fn put_failing_to_flush_the_vectors_leaves_no_trace() {
        use crate::engine::schema::FieldOption;
        use crate::vector::core::field::FlatOption;
        use crate::vector::core::quantization::QuantizationMethod;
        use crate::vector::core::rerank::RerankStorageKind;

        let _limits = small_buffer(1, usize::MAX);
        // Fails while the segment's file, or, once that is in place, its
        // rerank sidecar is written.
        let faults: [(&str, FaultRule); 2] = [
            ("primary", |name| name.ends_with(".flat.tmp")),
            ("sidecar", |name| name.ends_with(".flat.f32.tmp")),
        ];
        for (case, rule) in faults {
            let storage = FaultStorage::new();
            let dyn_storage: Arc<dyn Storage> = storage.clone();
            let option = FlatOption::default()
                .dimension(3)
                .quantizer(QuantizationMethod::Scalar8Bit)
                .rerank_storage(RerankStorageKind::F32);
            let schema = Schema::builder()
                .add_field("title", FieldOption::Text(Default::default()))
                .add_field("vec", FieldOption::Flat(option))
                .build();
            let engine = Engine::new(dyn_storage.clone(), schema.clone())
                .await
                .unwrap();
            engine
                .put_document("keep", vector_doc("alpha", "vec", AXES[0].1))
                .await
                .unwrap();

            storage.fail_create(rule);
            let wal_before = wal_bytes(&dyn_storage);
            let err = engine
                .put_document("keep", vector_doc("bravo", "vec", AXES[1].1))
                .await
                .expect_err("the put must hit the failing flush");
            assert!(
                err.to_string().contains("injected failure"),
                "{case}: {err}"
            );
            assert_eq!(wal_bytes(&dyn_storage), wal_before, "{case}: no record");
            assert_eq!(titles(&engine, "keep").await, ["alpha"], "{case}");
            assert!(engine.write_stop_reason().is_none(), "{case}");
            assert!(
                vector_segment_files(&*dyn_storage, "vec").is_empty(),
                "{case}: a file is left"
            );

            storage.disarm();
            engine
                .put_document("other", vector_doc("charlie", "vec", AXES[2].1))
                .await
                .unwrap();
            assert_eq!(vector_segment_files(&*dyn_storage, "vec").len(), 1);
            engine.commit().await.unwrap();
            for engine in [engine, Engine::new(dyn_storage, schema).await.unwrap()] {
                assert_eq!(nearest_id(&engine, AXES[0].1).await, ["keep"], "{case}");
                assert_eq!(nearest_id(&engine, AXES[2].1).await, ["other"], "{case}");
            }
        }
    }

    /// Issue #630: vectors written out before a commit follow it: no search
    /// finds them until then, and the ones replaced or deleted meanwhile are
    /// not found after it.
    #[tokio::test]
    async fn vectors_written_before_a_commit_follow_it() {
        let _limits = small_buffer(1, usize::MAX);
        let storage = unlocked_memory_storage();
        let schema = title_schema(&["vec"]);
        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        for (id, vector) in [
            ("a", AXES[0].1),
            ("b", AXES[1].1),
            ("c", AXES[2].1),
            ("a", [1.0, 1.0, 0.0]),
        ] {
            let doc = vector_doc("alpha", "vec", vector);
            engine.put_document(id, doc).await.unwrap();
        }
        // Without a vector, so the commit finds an empty buffer.
        engine.put_document("d", title_doc("alpha")).await.unwrap();
        engine.delete_documents("b").await.unwrap();
        assert_eq!(vector_segment_files(&*storage, "vec").len(), 4);
        assert!(nearest_id(&engine, AXES[0].1).await.is_empty());

        engine.commit().await.unwrap();
        for engine in [engine, Engine::new(storage, schema).await.unwrap()] {
            assert_eq!(nearest_id(&engine, AXES[0].1).await, ["a"]);
            assert_eq!(nearest_id(&engine, AXES[2].1).await, ["c"]);
            let reader = engine.vector.field_holds_live_vector("vec").await.unwrap();
            assert!(reader);
            assert_eq!(engine.vector.stats().unwrap().document_count, 2);
        }
    }

    /// Issue #630: after a crash the segments written out before the commit
    /// are deleted, and the recovery, which writes full buffers out as puts
    /// do, brings their vectors back from the WAL.
    #[tokio::test]
    async fn a_recovery_replaces_the_vectors_written_before_the_crash() {
        let _limits = small_buffer(1, usize::MAX);
        let storage = unlocked_memory_storage();
        let schema = title_schema(&["vec"]);
        let engine = Engine::new(storage.clone(), schema.clone()).await.unwrap();
        for (id, vector) in AXES {
            let doc = vector_doc("alpha", "vec", vector);
            engine.put_document(id, doc).await.unwrap();
        }
        let before = vector_segment_files(&*storage, "vec");
        assert_eq!(before.len(), 2);
        std::mem::forget(engine);

        let reopened = Engine::new(storage.clone(), schema).await.unwrap();
        // One before each record but the first, and the one of the commit
        // that ends the recovery.
        let after = vector_segment_files(&*storage, "vec");
        assert_eq!(after.len(), 3);
        assert!(after.is_disjoint(&before), "{before:?} and {after:?}");
        for (id, vector) in AXES {
            assert_eq!(nearest_id(&reopened, vector).await, [id]);
        }
    }

    /// Issue #630: when a commit cannot save one field's manifest, the
    /// segments written out for the field stay for the next commit, which
    /// registers each once, and so do the ones the puts in between write.
    /// The other field's are registered by the first commit alone. Neither a
    /// failure to write the last one again nor a rollback deletes a file:
    /// the failed save may have published them.
    #[tokio::test]
    async fn a_failed_commit_keeps_the_vectors_written_before_it() {
        let _limits = small_buffer(1, usize::MAX);
        let doc = |vector: [f32; 3]| {
            Document::builder()
                .add_text("title", "alpha")
                .add_vector("bad", vector.to_vec())
                .add_vector("good", vector.to_vec())
                .build()
        };
        for rollback in [false, true] {
            let storage = FaultStorage::new();
            let dyn_storage: Arc<dyn Storage> = storage.clone();
            let schema = title_schema(&["bad", "good"]);
            let engine = Engine::new(dyn_storage.clone(), schema.clone())
                .await
                .unwrap();
            for (id, vector) in &AXES[..2] {
                engine.put_document(id, doc(*vector)).await.unwrap();
            }
            storage.fail_create(|name| name.starts_with("vector/bad/segments.json"));
            engine
                .commit()
                .await
                .expect_err("the manifest cannot be saved");
            storage.disarm();
            let files = |field| vector_segment_files(&*dyn_storage, field);
            assert_eq!((files("bad").len(), files("good").len()), (2, 2));

            if rollback {
                storage.fail_create(|name| name.starts_with("vector/bad/segment_"));
                engine
                    .commit()
                    .await
                    .expect_err("nor can the last segment be written again");
                assert_eq!(files("bad").len(), 2);
                let mut writer = engine.vector.lock_writer_for_tests().await;
                writer.as_mut().unwrap().rollback().unwrap();
                assert_eq!(files("bad").len(), 2);
                continue;
            }
            engine.put_document("c", doc(AXES[2].1)).await.unwrap();
            engine.commit().await.unwrap();
            assert_eq!((files("bad").len(), files("good").len()), (3, 3));
            for engine in [engine, Engine::new(dyn_storage, schema).await.unwrap()] {
                assert_eq!(engine.vector.stats().unwrap().document_count, 6);
                for (id, vector) in AXES {
                    assert_eq!(nearest_id(&engine, vector).await, [id]);
                }
            }
        }
    }

    /// Issue #630: a multi-vector field writes its full buffer out before
    /// the WAL append too. When that fails, the put fails alone and leaves
    /// no record and no file. When the commit cannot save the field's
    /// manifest, the segments written out stay for the next commit, which
    /// registers each once, whether or not it must write the last one again.
    #[tokio::test]
    async fn failures_around_the_token_vectors_written_before_a_commit() {
        use crate::engine::schema::FieldOption;
        use crate::vector::core::distance::DistanceMetric;
        use crate::vector::core::field::MultiVectorOption;

        let _limits = small_buffer(1, usize::MAX);
        let storage = FaultStorage::new();
        let dyn_storage: Arc<dyn Storage> = storage.clone();
        let option = MultiVectorOption::new(2).distance(DistanceMetric::DotProduct);
        let schema = Schema::builder()
            .add_field("title", FieldOption::Text(Default::default()))
            .add_field("tokens", FieldOption::MultiVector(option))
            .build();
        let doc = |title: &str, x: f32| {
            Document::builder()
                .add_text("title", title)
                .add_vector_array("tokens", vec![vec![x, 0.0], vec![0.0, x]])
                .build()
        };
        let stored = |engine: &Engine, id: &str| {
            let ids = engine.lexical.find_doc_ids_by_term("_id", id).unwrap();
            let snapshot = engine.vector.multi_vector_snapshot("tokens").unwrap();
            let rows = |doc_id: &u64| snapshot.vectors(*doc_id).unwrap().unwrap().into_owned();
            ids.iter().map(rows).collect::<Vec<_>>()
        };
        let files = || vector_segment_files(&*dyn_storage, "tokens").len();
        let engine = Engine::new(dyn_storage.clone(), schema.clone())
            .await
            .unwrap();

        engine.put_document("a", doc("alpha", 1.0)).await.unwrap();
        storage.fail_create(|name| name.ends_with(".mv.tmp"));
        let wal_before = wal_bytes(&dyn_storage);
        let err = engine
            .put_document("a", doc("bravo", 2.0))
            .await
            .expect_err("the put must hit the failing flush");
        assert!(err.to_string().contains("injected failure"), "{err}");
        assert_eq!(wal_bytes(&dyn_storage), wal_before, "no record");
        assert_eq!(titles(&engine, "a").await, ["alpha"]);
        assert!(engine.write_stop_reason().is_none());
        assert_eq!(files(), 0);

        storage.disarm();
        engine.put_document("b", doc("bravo", 2.0)).await.unwrap();
        assert_eq!(files(), 1);
        storage.fail_create(|name| name.starts_with("vector/tokens/segments.json"));
        engine
            .commit()
            .await
            .expect_err("the manifest cannot be saved");
        assert_eq!(files(), 2);
        storage.fail_create(|name| name.ends_with(".mv.tmp"));
        engine
            .commit()
            .await
            .expect_err("nor can the last segment be written again");
        // The failed save may have published them.
        assert_eq!(files(), 2);

        storage.disarm();
        engine.put_document("c", doc("charlie", 3.0)).await.unwrap();
        engine.commit().await.unwrap();
        assert_eq!(files(), 3);
        for engine in [engine, Engine::new(dyn_storage, schema).await.unwrap()] {
            assert_eq!(engine.vector.stats().unwrap().document_count, 3);
            for (id, x) in [("a", 1.0), ("b", 2.0), ("c", 3.0)] {
                assert_eq!(stored(&engine, id), [[x, 0.0, 0.0, x]], "{id}");
            }
        }
    }

    /// An embedder that signals `entered` and then waits for `release`
    /// before it returns a 2-d vector, so a test can act while a put is
    /// between its embedding and its writes (Issue #1492).
    #[derive(Debug, Default)]
    struct BlockingEmbedder {
        entered: tokio::sync::Notify,
        release: tokio::sync::Notify,
    }

    #[async_trait::async_trait]
    impl Embedder for BlockingEmbedder {
        async fn embed(
            &self,
            _input: &crate::embedding::embedder::EmbedInput<'_>,
        ) -> Result<crate::vector::core::vector::Vector> {
            self.entered.notify_one();
            self.release.notified().await;
            Ok(crate::vector::core::vector::Vector::new(vec![1.0, 0.0]))
        }

        fn supported_input_types(&self) -> Vec<crate::embedding::embedder::EmbedInputType> {
            vec![crate::embedding::embedder::EmbedInputType::Text]
        }

        fn name(&self) -> &str {
            "blocking"
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// Issue #1492: `add_field` and `delete_field` wait for a put that is
    /// between its embedding and its writes, as `update_field` does (Issue
    /// #1079), and the put succeeds. Neither took the schema lock, so
    /// `delete_field` could unregister a vector field in that window: the
    /// put then failed in `write_prepared` with "unknown vector field",
    /// after its WAL append and with its previous version deleted.
    #[tokio::test]
    async fn schema_changes_wait_for_a_put_between_its_embedding_and_its_writes() {
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::TextOption;
        use crate::vector::core::field::FlatOption;

        for change in ["delete_field", "add_field"] {
            let embedder = Arc::new(BlockingEmbedder::default());
            let schema = Schema::builder()
                .add_field("title", FieldOption::Text(TextOption::default()))
                .add_field("vec", FieldOption::Flat(FlatOption::default().dimension(2)))
                .build();
            let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
            let engine = Arc::new(
                Engine::builder(storage, schema)
                    .embedder(embedder.clone())
                    .build()
                    .await
                    .unwrap(),
            );

            let doc = Document::builder()
                .add_text("title", "alpha")
                .add_text("vec", "alpha")
                .build();
            let put = tokio::spawn({
                let engine = engine.clone();
                async move { engine.put_document("a", doc).await }
            });
            embedder.entered.notified().await;

            let schema_change = tokio::spawn({
                let engine = engine.clone();
                async move {
                    match change {
                        "delete_field" => engine.delete_field("vec").await,
                        _ => {
                            engine
                                .add_field("body", FieldOption::Text(TextOption::default()))
                                .await
                        }
                    }
                }
            });
            tokio::time::sleep(Duration::from_millis(200)).await;
            let waited = !schema_change.is_finished();

            embedder.release.notify_one();
            let put = put.await.unwrap();
            schema_change.await.unwrap().unwrap();
            put.unwrap_or_else(|err| panic!("the put must succeed ({change}): {err}"));
            assert!(waited, "{change} must wait for the put");
            assert_eq!(titles(&engine, "a").await, ["alpha"], "{change}");
        }
    }

    /// Whether `name` is a deletion bitmap of a vector field.
    fn is_vector_delmap(name: &str) -> bool {
        name.starts_with("vector/") && name.ends_with(".delmap")
    }

    /// A document with a `title` and a precomputed 2-d `vec`.
    fn flat_doc(title: &str, vector: [f32; 2]) -> Document {
        Document::builder()
            .add_text("title", title)
            .add_vector("vec", vector.to_vec())
            .build()
    }

    /// An engine over `storage` with a text field, `title`, and a 2-d flat
    /// vector field, `vec`.
    async fn vector_engine(storage: Arc<FaultStorage>) -> Result<Engine> {
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::TextOption;
        use crate::vector::core::field::FlatOption;

        let schema = Schema::builder()
            .add_field("title", FieldOption::Text(TextOption::default()))
            .add_field("vec", FieldOption::Flat(FlatOption::default().dimension(2)))
            .build();
        Engine::new(storage, schema).await
    }

    /// How many vector hits for `vector` belong to `id`.
    async fn vector_hits(engine: &Engine, id: &str, vector: [f32; 2]) -> usize {
        use crate::vector::store::request::QueryVector;

        let request = self::search::SearchRequestBuilder::new()
            .vector_query(self::search::VectorSearchQuery::Vectors(vec![
                QueryVector {
                    vector: Vector::new(vector.to_vec()),
                    weight: 1.0,
                    fields: None,
                },
            ]))
            .limit(10)
            .build();
        engine
            .search(request)
            .await
            .unwrap()
            .results
            .iter()
            .filter(|hit| hit.id == id)
            .count()
    }

    /// An engine over a fresh [`FaultStorage`] whose next vector write
    /// fails after its WAL append: its vector field has a committed
    /// deletion bitmap that this engine has not loaded yet, and opening it
    /// is armed to fail. The first vector write loads the bitmap (Issue
    /// #1492).
    async fn engine_with_a_failing_vector_write() -> (Engine, Arc<FaultStorage>) {
        let storage = FaultStorage::new();
        let engine = vector_engine(storage.clone()).await.unwrap();
        engine
            .put_document("b", flat_doc("bravo", [0.0, 1.0]))
            .await
            .unwrap();
        // Enough documents in the segment that deleting one leaves a
        // bitmap rather than a compacted segment.
        for i in 0..20 {
            engine
                .put_document(&format!("fill-{i}"), flat_doc("fill", [0.7, 0.7]))
                .await
                .unwrap();
        }
        engine.commit().await.unwrap();
        engine.delete_documents("fill-0").await.unwrap();
        engine.commit().await.unwrap();
        drop(engine);
        let files = storage.list_files().unwrap();
        assert!(
            files.iter().any(|name| is_vector_delmap(name)),
            "precondition: the vector field has a deletion bitmap: {files:?}"
        );

        // Nothing may load the bitmap before the put: no search, no stats.
        let engine = vector_engine(storage.clone()).await.unwrap();
        storage.fail_open(is_vector_delmap);
        (engine, storage)
    }

    /// Issue #1492: a put that fails after its WAL append stops writes.
    /// Every later write, commit and schema change is refused with
    /// `WritesStopped`, reads keep working, and reopening the index
    /// replays the WAL, which applies the failed put once. Writes used to
    /// go on: a second put of the same id could not see the first one's
    /// version, which its failure had rolled back from the lexical store,
    /// so it wrote no delete for it, and after a crash the replay of both
    /// records left the id with two versions.
    #[tokio::test]
    async fn a_put_failing_after_its_wal_append_stops_writes_until_reopened() {
        use crate::engine::schema::FieldOption;
        use crate::lexical::core::field::TextOption;

        let (engine, storage) = engine_with_a_failing_vector_write().await;
        let err = engine
            .put_document("z", flat_doc("zulu", [-1.0, 0.0]))
            .await
            .unwrap_err();
        assert!(storage.fired() > 0, "the injected failure must fire: {err}");
        assert!(
            err.to_string().contains("injected failure"),
            "the failing put reports its own error: {err}"
        );
        storage.disarm();
        assert!(
            engine
                .write_stop_reason()
                .is_some_and(|reason| reason.contains("injected failure")),
            "{:?}",
            engine.write_stop_reason()
        );

        let stopped = |result: Result<()>, what: &str| match result {
            Err(LaurusError::WritesStopped(_)) => {}
            other => panic!("{what} must be refused with WritesStopped: {other:?}"),
        };
        stopped(
            engine
                .put_document("z", flat_doc("zulu-2", [-1.0, 0.1]))
                .await,
            "a second put of the same id",
        );
        stopped(
            engine
                .add_document("y", flat_doc("yankee", [0.0, -1.0]))
                .await,
            "an add",
        );
        stopped(engine.delete_documents("b").await, "a delete");
        stopped(engine.commit().await, "a commit");
        stopped(
            engine
                .add_field("body", FieldOption::Text(TextOption::default()))
                .await
                .map(|_| ()),
            "add_field",
        );
        stopped(
            engine.delete_field("title").await.map(|_| ()),
            "delete_field",
        );
        match engine
            .put_documents(vec![("y".to_string(), flat_doc("yankee", [0.0, -1.0]))])
            .await
        {
            Err(LaurusError::BatchIngest { source, .. })
                if matches!(*source, LaurusError::WritesStopped(_)) => {}
            other => panic!("a batch must be refused with WritesStopped: {other:?}"),
        }
        assert_eq!(titles(&engine, "b").await, ["bravo"], "reads keep working");
        assert_eq!(vector_hits(&engine, "b", [0.0, 1.0]).await, 1);

        std::mem::forget(engine);
        let reopened = vector_engine(storage.clone()).await.unwrap();
        assert!(reopened.write_stop_reason().is_none());
        assert_eq!(
            titles(&reopened, "z").await,
            ["zulu"],
            "the replay applies the failed put, once"
        );
        assert_eq!(vector_hits(&reopened, "z", [-1.0, 0.0]).await, 1);
        assert!(titles(&reopened, "y").await.is_empty());
        assert_eq!(titles(&reopened, "b").await, ["bravo"]);
    }

    /// Issue #1492: an engine dropped while writes are stopped discards its
    /// lexical writer instead of committing it on drop. This test sets the
    /// writer's checkpoint past the failed put's record directly, as a
    /// mutation that finished after the stop did before Issue #1499 (now
    /// only commits set it). The drop-time commit used to persist it, the
    /// replay then skipped the failed put in the lexical store while
    /// applying it in the vector store, and the document was left without
    /// its lexical side.
    #[tokio::test]
    async fn an_engine_dropped_while_stopped_does_not_commit_its_lexical_writer() {
        let (engine, storage) = engine_with_a_failing_vector_write().await;
        engine
            .put_document("z", flat_doc("zulu", [-1.0, 0.0]))
            .await
            .unwrap_err();
        assert!(storage.fired() > 0, "the injected failure must fire");
        storage.disarm();

        engine
            .lexical
            .set_last_wal_seq(engine.log.last_seq())
            .unwrap();
        drop(engine);

        let reopened = vector_engine(storage.clone()).await.unwrap();
        assert_eq!(
            titles(&reopened, "z").await,
            ["zulu"],
            "the replay applies the failed put to the lexical store too"
        );
        assert_eq!(vector_hits(&reopened, "z", [-1.0, 0.0]).await, 1);
    }

    /// An engine over `storage` with [`title_schema`]`(&[])`, whose WAL
    /// syncs only on a flush: `Group` with neither threshold reachable and
    /// no timer (Issue #1537).
    async fn unsynced_wal_engine_over(storage: Arc<FaultStorage>) -> Engine {
        Engine::builder(storage, title_schema(&[]))
            .wal_sync_policy(WalSyncPolicy::Group {
                max_records: usize::MAX,
                max_bytes: usize::MAX,
                max_interval: None,
            })
            .build()
            .await
            .unwrap()
    }

    /// The lexical store `storage` holds, opened on its own.
    fn lexical_store_of(storage: Arc<FaultStorage>) -> LexicalStore {
        LexicalStore::new(
            Arc::new(PrefixedStorage::new("lexical", storage)),
            LexicalIndexConfig::default(),
        )
        .unwrap()
    }

    /// Issue #1537: the commit the cached lexical writer runs when the
    /// engine is dropped comes after the WAL is made durable, as in the
    /// commit ladder. The put's record used to stay unsynced while that
    /// commit persisted the document and a checkpoint covering it.
    #[tokio::test]
    async fn dropping_the_engine_flushes_the_wal_first() {
        let storage = FaultStorage::new();
        let engine = unsynced_wal_engine_over(storage.clone()).await;
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        let seq = engine.log.last_seq();
        let log = Arc::clone(&engine.log);
        assert!(log.wal_is_dirty(), "the put is unsynced");

        drop(engine);
        assert!(!log.wal_is_dirty(), "the drop must sync the put's record");
        assert_eq!(lexical_store_of(storage).last_wal_seq(), seq);
    }

    /// Issue #1537: when making the WAL durable fails as the engine is
    /// dropped, the cached lexical writer is discarded without its
    /// commit, as while writes are stopped. Its commit would persist a
    /// document and a checkpoint the WAL may not hold.
    #[tokio::test]
    async fn a_drop_whose_wal_flush_fails_commits_no_lexical_writer() {
        let storage = FaultStorage::new();
        let engine = unsynced_wal_engine_over(storage.clone()).await;
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        storage.fail_sync();

        drop(engine);
        assert!(storage.fired() > 0, "the injected failure must fire");
        storage.disarm();
        let lexical = lexical_store_of(storage);
        assert_eq!(lexical.last_wal_seq(), 0, "the checkpoint must not move");
        assert_eq!(
            lexical.stats().unwrap().doc_count,
            0,
            "the document must not be committed"
        );
    }

    fn grouping_doc(title: &str, parent: Option<&str>) -> Document {
        let builder = Document::builder().add_text("title", title);
        match parent {
            Some(parent) => builder.add_text("parent", parent),
            None => builder,
        }
        .build()
    }

    /// Issue #1743: a hit given twice keeps its first position, with its id
    /// and document. It used to come back as `unknown_<n>`, with no document.
    #[tokio::test]
    async fn resolve_hits_keeps_the_first_of_a_repeated_id() {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_text_field("title", crate::lexical::core::field::TextOption::default())
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();
        for id in ["a", "b"] {
            engine
                .put_document(id, Document::builder().add_text("title", id).build())
                .await
                .unwrap();
        }
        engine.commit().await.unwrap();
        let (a, b) = (internal_id(&engine, "a"), internal_id(&engine, "b"));

        let (results, ids) = engine
            .resolve_hits(
                &engine.log.pin(),
                vec![(a, 2.0), (a, 1.0), (b, 0.5), (a, 0.1)],
                None,
                &ahash::AHashMap::new(),
                &Interrupt::never(),
            )
            .unwrap();
        let resolved: Vec<(&str, f32, bool)> = results
            .iter()
            .map(|r| (r.id.as_str(), r.score, r.document.is_some()))
            .collect();
        assert_eq!(resolved, [("a", 2.0, true), ("b", 0.5, true)]);
        // The internal ids line up with the results (Issue #596).
        assert_eq!(ids, [a, b]);
    }

    fn internal_id(engine: &Engine, external_id: &str) -> u64 {
        engine
            .log
            .find_by_external_id(external_id)
            .unwrap()
            .unwrap()
    }

    /// Issue #1297: a DocValues lookup tells a document's value, a document
    /// with no value (its segment has the column), and a document no column
    /// answers for (its segment has no column, or the copy was deleted).
    #[tokio::test]
    async fn doc_values_batch_tells_values_absent_and_unknown_apart() {
        use crate::lexical::search::searcher::DocValueLookup;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_text_field("title", crate::lexical::core::field::TextOption::default())
            .add_text_field("parent", crate::lexical::core::field::TextOption::default())
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();

        // The first segment has a `parent` column; "absent" has no value.
        engine
            .put_document("with", grouping_doc("one", Some("x")))
            .await
            .unwrap();
        engine
            .put_document("absent", grouping_doc("two", None))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        // No document of the second segment has `parent`: no column.
        engine
            .put_document("no_column", grouping_doc("three", None))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        // Re-adding "with" deletes its first copy.
        let deleted = internal_id(&engine, "with");
        engine
            .put_document("with", grouping_doc("four", Some("y")))
            .await
            .unwrap();
        engine.commit().await.unwrap();

        let doc_ids = [
            internal_id(&engine, "with"),
            internal_id(&engine, "absent"),
            internal_id(&engine, "no_column"),
            deleted,
        ];
        assert_ne!(doc_ids[0], deleted);
        let answers = engine.lexical.doc_values_batch("parent", &doc_ids).unwrap();
        assert_eq!(
            answers,
            vec![
                DocValueLookup::Value(DataValue::Text("y".to_string())),
                DocValueLookup::Absent,
                DocValueLookup::Unknown,
                DocValueLookup::Unknown,
            ]
        );
    }

    /// Issue #1297: a key no DocValues column answers for is read from the
    /// stored document.
    #[tokio::test]
    async fn group_keys_fall_back_to_the_stored_document() {
        use crate::lexical::core::field::IntegerOption;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_text_field("title", crate::lexical::core::field::TextOption::default())
            .add_integer_field(
                "rank",
                IntegerOption {
                    doc_values: false,
                    ..Default::default()
                },
            )
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();
        engine
            .put_document(
                "ranked",
                Document::builder()
                    .add_text("title", "one")
                    .add_integer("rank", 7)
                    .build(),
            )
            .await
            .unwrap();
        engine
            .put_document("unranked", grouping_doc("two", None))
            .await
            .unwrap();
        engine.commit().await.unwrap();

        let (ranked, unranked) = (
            internal_id(&engine, "ranked"),
            internal_id(&engine, "unranked"),
        );
        let mut keys = ahash::AHashMap::new();
        engine
            .resolve_group_keys(
                &engine.log.pin(),
                "rank",
                &[(ranked, 1.0), (unranked, 0.5)],
                &mut keys,
            )
            .unwrap();
        assert_eq!(keys[&ranked], Some(DataValue::Int64(7)));
        assert_eq!(keys[&unranked], None);
    }

    /// Issue #1297: a rescore that keeps its scores across the rounds of a
    /// grouped search scores each candidate once.
    #[tokio::test]
    async fn rescore_scores_only_candidates_new_to_the_window() {
        use crate::lexical::search::searcher::SortField;
        use crate::vector::core::field::MultiVectorOption;

        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_field(
                "tokens",
                schema::FieldOption::MultiVector(MultiVectorOption::new(2)),
            )
            .build();
        let engine = Engine::new(storage, schema).await.unwrap();
        for id in ["a", "b", "c", "d"] {
            let doc = Document::builder()
                .add_vector_array("tokens", vec![vec![1.0, 0.0]])
                .build();
            engine.put_document(id, doc).await.unwrap();
        }
        engine.commit().await.unwrap();
        let ranked: Vec<(u64, f32)> = ["a", "b", "c", "d"]
            .iter()
            .map(|id| (internal_id(&engine, id), 0.0))
            .collect();

        let options = self::search::RescoreOptions::late_interaction(
            "tokens",
            vec![Vector::new(vec![1.0, 0.0])],
        )
        .window_size(3);
        let plan = self::rescore::RescorePlan::new(
            &engine.schema.read(),
            engine.vector.embedder(),
            options,
            &SortField::Score,
        )
        .unwrap();
        let rescore = plan.prepare(None).await.unwrap();

        let mut scores = self::rescore::RescoreScores::default();
        rescore
            .apply(
                &engine.vector,
                ranked[..3].to_vec(),
                &mut scores,
                &Interrupt::never(),
            )
            .unwrap();
        assert_eq!(scores.scored, 3);
        // The next round's window holds b, c and d: only d is new.
        rescore
            .apply(
                &engine.vector,
                ranked[1..].to_vec(),
                &mut scores,
                &Interrupt::never(),
            )
            .unwrap();
        assert_eq!(scores.scored, 4);
    }

    /// Issues #1483, #1485 and #663: `warmup` pre-faults the mapped rows and
    /// rerank sidecars of every segment of every HNSW, Flat and IVF field, and
    /// touches nothing when they are on the heap. Each field's searcher fans
    /// out over its sealed segments; the fan-out used to keep the trait's
    /// no-op `warmup` (#1483), and so did the Flat and IVF searchers (#1485).
    /// Both kinds of rows read in place from `Lazy` segments are covered for
    /// each index type (`Scalar8Bit`, `Float16`), and so is the f32 rerank
    /// sidecar (#663); three commits seal three segments per field, below the
    /// default `merge_factor` of 10.
    #[tokio::test]
    async fn warmup_touches_the_mapped_rows_of_every_segment() {
        use crate::storage::file::FileStorageConfig;
        use crate::storage::{StorageConfig, StorageFactory};
        use crate::vector::core::field::{FlatOption, HnswOption, IvfOption};
        use crate::vector::core::quantization::QuantizationMethod::{Float16, Scalar8Bit};
        use crate::vector::core::rerank::RerankStorageKind::F32;
        use crate::vector::index::storage::warmup_calls;
        use crate::vector::store::request::QueryVector;

        const SEGMENTS: usize = 3;
        const FIELDS: [&str; 9] = [
            "hnsw_sq8",
            "hnsw_f16",
            "hnsw_rerank",
            "flat_sq8",
            "flat_f16",
            "flat_rerank",
            "ivf_sq8",
            "ivf_f16",
            "ivf_rerank",
        ];
        // The fields whose segments also have an f32 rerank sidecar.
        const SIDECARS: usize = 3;
        // `Lazy` (mmap) segments read their rows and sidecars in place, so
        // every pool of every segment is touched; `Eager` segments copy them
        // to the heap.
        for (use_mmap, expected) in [(true, (FIELDS.len() + SIDECARS) * SEGMENTS), (false, 0)] {
            // Declared before the engine, so the mapped files are dropped first.
            let dir = tempfile::TempDir::new().unwrap();
            let mut file_config = FileStorageConfig::new(dir.path());
            file_config.use_mmap = use_mmap; // the same on every platform
            let storage = StorageFactory::create(StorageConfig::File(file_config)).unwrap();
            let schema = Schema::builder()
                .add_hnsw_field("hnsw_sq8", HnswOption::new(4).quantizer(Scalar8Bit))
                .add_hnsw_field("hnsw_f16", HnswOption::new(4).quantizer(Float16))
                .add_hnsw_field(
                    "hnsw_rerank",
                    HnswOption::new(4).quantizer(Scalar8Bit).rerank_storage(F32),
                )
                .add_flat_field("flat_sq8", FlatOption::new(4).quantizer(Scalar8Bit))
                .add_flat_field("flat_f16", FlatOption::new(4).quantizer(Float16))
                .add_flat_field(
                    "flat_rerank",
                    FlatOption::new(4).quantizer(Scalar8Bit).rerank_storage(F32),
                )
                .add_ivf_field("ivf_sq8", IvfOption::new(4).quantizer(Scalar8Bit))
                .add_ivf_field("ivf_f16", IvfOption::new(4).quantizer(Float16))
                .add_ivf_field(
                    "ivf_rerank",
                    IvfOption::new(4).quantizer(Scalar8Bit).rerank_storage(F32),
                )
                .build();
            let engine = Engine::new(storage, schema).await.unwrap();
            for segment in 0..SEGMENTS {
                for i in 0..4 {
                    let vector = vec![1.0 + i as f32, segment as f32, 0.5, -(i as f32)];
                    let mut document = Document::builder();
                    for field in FIELDS {
                        document = document.add_vector(field, vector.clone());
                    }
                    engine
                        .put_document(&format!("{segment}-{i}"), document.build())
                        .await
                        .unwrap();
                }
                engine.commit().await.unwrap();
            }

            // `Engine::warmup` runs on this thread, so the thread-local count
            // sees only this engine's pools.
            let before = warmup_calls::on_this_thread();
            engine.warmup().unwrap();
            assert_eq!(
                warmup_calls::on_this_thread() - before,
                expected,
                "use_mmap = {use_mmap}: warmup must touch the mapped rows and \
                 sidecars of every segment of each field, and nothing on the heap"
            );

            let request = self::search::SearchRequestBuilder::new()
                .vector_query(self::search::VectorSearchQuery::Vectors(vec![
                    QueryVector {
                        vector: Vector::new(vec![1.0, 0.0, 0.5, 0.0]),
                        weight: 1.0,
                        fields: None,
                    },
                ]))
                .limit(3)
                .build();
            assert_eq!(engine.search(request).await.unwrap().results.len(), 3);
        }
    }

    /// A schema with a `title` text field and, when `n` is given, a field
    /// `n` of that option, under `policy` (Issue #1498).
    fn coercion_schema(
        n: Option<schema::FieldOption>,
        policy: schema::DynamicFieldPolicy,
    ) -> Schema {
        let mut builder = Schema::builder()
            .add_field("title", text_option())
            .dynamic_field_policy(policy);
        if let Some(option) = n {
            builder = builder.add_field("n", option);
        }
        builder.build()
    }

    fn text_option() -> schema::FieldOption {
        schema::FieldOption::Text(crate::lexical::core::field::TextOption::default())
    }

    fn integer_option() -> schema::FieldOption {
        schema::FieldOption::Integer(crate::lexical::core::field::IntegerOption::default())
    }

    fn rebuild() -> UpdateFieldOptions {
        UpdateFieldOptions {
            reindex: true,
            ..Default::default()
        }
    }

    const POLICIES: [schema::DynamicFieldPolicy; 3] = [
        schema::DynamicFieldPolicy::Strict,
        schema::DynamicFieldPolicy::Dynamic,
        schema::DynamicFieldPolicy::Ignore,
    ];

    /// The value of `field` in the one stored document of `id`.
    async fn stored_value(
        engine: &Engine,
        id: &str,
        field: &str,
    ) -> Option<crate::data::DataValue> {
        let docs = engine.get_documents(id).await.unwrap();
        assert_eq!(docs.len(), 1, "one stored document of {id}");
        docs[0].fields.get(field).cloned()
    }

    /// The document of the last WAL upsert of `id`.
    fn logged_document(engine: &Engine, id: &str) -> Option<Document> {
        use crate::store::log::LogEntry;
        engine
            .log
            .read_all()
            .unwrap()
            .into_iter()
            .rev()
            .find_map(|record| match record.entry {
                LogEntry::Upsert {
                    external_id,
                    document,
                    ..
                } if external_id == id => Some(document),
                _ => None,
            })
    }

    /// Await `future`, failing the test if it has not finished in 30
    /// seconds. Only stops a put that retries forever (Issue #1498).
    async fn within_a_while<F: std::future::Future>(future: F) -> F::Output {
        tokio::time::timeout(std::time::Duration::from_secs(30), future)
            .await
            .expect("the call did not finish")
    }

    /// Issue #1498: a put that waits for an `update_field` changing its
    /// field's type is coerced to the new type. The test holds
    /// `schema_change_lock` for reading, so the change queues for the write
    /// lock and the put queues behind it. The put used to coerce its
    /// document before it took the lock, and the value it coerced to
    /// `Integer` went into the field, now `Text`, as an integer.
    #[tokio::test]
    async fn a_put_waiting_for_update_field_is_coerced_to_the_new_option() {
        let mut wrong = Vec::new();
        for policy in POLICIES {
            let schema = coercion_schema(Some(integer_option()), policy);
            let engine = Engine::new(unlocked_memory_storage(), schema)
                .await
                .unwrap();
            let held = engine.schema_change_lock.read().await;
            let mut change = Box::pin(engine.update_field("n", text_option(), rebuild()));
            assert!(futures::poll!(change.as_mut()).is_pending());
            let mut put =
                Box::pin(engine.put_document("a", Document::builder().add_text("n", "42").build()));
            assert!(futures::poll!(put.as_mut()).is_pending());
            drop(held);
            change.await.unwrap();
            if let Err(e) = put.await {
                wrong.push(format!("{policy:?}: the put failed: {e}"));
                continue;
            }
            let stored = stored_value(&engine, "a", "n").await;
            if stored != Some(crate::data::DataValue::Text("42".to_string())) {
                wrong.push(format!("{policy:?}: stored {stored:?}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1498: a value that the new type of its field rejects is a
    /// coercion error for a put that waits for the change: Strict and
    /// Dynamic fail the put before its WAL append, and Ignore drops the
    /// value. It used to go in as text, into a field now `Integer`.
    #[tokio::test]
    async fn a_put_waiting_for_update_field_with_a_value_the_new_option_rejects() {
        let mut wrong = Vec::new();
        for policy in POLICIES {
            let schema = coercion_schema(Some(text_option()), policy);
            let engine = Engine::new(unlocked_memory_storage(), schema)
                .await
                .unwrap();
            let seq_before = engine.log.last_seq();
            let held = engine.schema_change_lock.read().await;
            let mut change = Box::pin(engine.update_field("n", integer_option(), rebuild()));
            assert!(futures::poll!(change.as_mut()).is_pending());
            let doc = Document::builder()
                .add_text("title", "t")
                .add_text("n", "abc")
                .build();
            let mut put = Box::pin(engine.put_document("a", doc));
            assert!(futures::poll!(put.as_mut()).is_pending());
            drop(held);
            change.await.unwrap();
            let result = put.await;
            if policy == schema::DynamicFieldPolicy::Ignore {
                if let Err(e) = result {
                    wrong.push(format!("{policy:?}: the put failed: {e}"));
                    continue;
                }
                let stored = stored_value(&engine, "a", "n").await;
                if stored.is_some() {
                    wrong.push(format!("{policy:?}: stored {stored:?}"));
                }
            } else {
                let docs = engine.get_documents("a").await.unwrap();
                if result.is_ok() || engine.log.last_seq() != seq_before || !docs.is_empty() {
                    wrong.push(format!(
                        "{policy:?}: {result:?}, {} records appended, stored {docs:?}",
                        engine.log.last_seq() - seq_before
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1498: a Dynamic put coerces the value of a field it added to
    /// the option the field has once the put holds the lock. Here `x` is
    /// added as `Text` from `"42"`, and an `update_field` queued behind that
    /// `add_field` changes it to `Integer` before the put takes the lock.
    /// The put used to keep the value of a field it added as it was.
    #[tokio::test]
    async fn a_dynamic_put_coerces_a_field_it_added_to_its_option_under_the_lock() {
        let schema = coercion_schema(None, schema::DynamicFieldPolicy::Dynamic);
        let engine = Engine::new(unlocked_memory_storage(), schema)
            .await
            .unwrap();
        let held = engine.schema_change_lock.read().await;
        let mut put =
            Box::pin(engine.put_document("a", Document::builder().add_text("x", "42").build()));
        assert!(futures::poll!(put.as_mut()).is_pending(), "waits to add x");
        let mut change = Box::pin(engine.update_field("x", integer_option(), rebuild()));
        assert!(futures::poll!(change.as_mut()).is_pending());
        drop(held);
        assert!(
            futures::poll!(put.as_mut()).is_pending(),
            "added x, waits for the change"
        );
        assert!(matches!(
            engine.schema().fields.get("x"),
            Some(schema::FieldOption::Text(_))
        ));
        change.await.unwrap();
        put.await.unwrap();
        assert_eq!(
            stored_value(&engine, "a", "x").await,
            Some(crate::data::DataValue::Int64(42))
        );
    }

    /// Issue #1498: two Dynamic puts that add the same field with values
    /// of different types both succeed, and the second's value is coerced
    /// to the type the first added. Both wait for `add_field` holding no
    /// lock of the engine: their id locks are free meanwhile. The second
    /// put used to keep its text, in an `Integer` field.
    #[tokio::test]
    async fn dynamic_puts_adding_one_field_both_get_the_type_it_was_added_with() {
        let schema = coercion_schema(None, schema::DynamicFieldPolicy::Dynamic);
        let engine = Engine::new(unlocked_memory_storage(), schema)
            .await
            .unwrap();
        let held = engine.schema_change_lock.read().await;
        let mut first =
            Box::pin(engine.put_document("a", Document::builder().add_integer("x", 7).build()));
        assert!(futures::poll!(first.as_mut()).is_pending());
        let mut second =
            Box::pin(engine.put_document("b", Document::builder().add_text("x", "7").build()));
        assert!(futures::poll!(second.as_mut()).is_pending());
        assert!(
            engine.id_lock("a").try_lock().is_ok() && engine.id_lock("b").try_lock().is_ok(),
            "a put waiting to add a field holds no id lock"
        );
        drop(held);
        let (first, second) = futures::join!(first, second);
        first.unwrap();
        second.unwrap();
        assert!(matches!(
            engine.schema().fields.get("x"),
            Some(schema::FieldOption::Integer(_))
        ));
        for id in ["a", "b"] {
            assert_eq!(
                stored_value(&engine, id, "x").await,
                Some(crate::data::DataValue::Int64(7)),
                "{id}"
            );
        }
    }

    /// Issue #1498: a Dynamic put adds again a field that a `delete_field`
    /// removed after the put added it and before the put took the lock, as
    /// a put after the delete would. The put used to drop the field's value
    /// and leave the field out of the schema.
    #[tokio::test]
    async fn a_dynamic_put_adds_again_a_field_deleted_before_it_took_the_lock() {
        let schema = coercion_schema(None, schema::DynamicFieldPolicy::Dynamic);
        let engine = Engine::new(unlocked_memory_storage(), schema)
            .await
            .unwrap();
        let held = engine.schema_change_lock.read().await;
        let doc = Document::builder()
            .add_text("title", "t")
            .add_integer("x", 1)
            .build();
        let mut put = Box::pin(engine.put_document("a", doc));
        assert!(futures::poll!(put.as_mut()).is_pending(), "waits to add x");
        let mut delete = Box::pin(engine.delete_field("x"));
        assert!(futures::poll!(delete.as_mut()).is_pending());
        drop(held);
        assert!(
            futures::poll!(put.as_mut()).is_pending(),
            "added x, waits for the delete"
        );
        assert!(engine.schema().fields.contains_key("x"));
        delete.await.unwrap();
        assert!(!engine.schema().fields.contains_key("x"));
        within_a_while(put).await.unwrap();
        assert!(matches!(
            engine.schema().fields.get("x"),
            Some(schema::FieldOption::Integer(_))
        ));
        assert_eq!(
            stored_value(&engine, "a", "x").await,
            Some(crate::data::DataValue::Int64(1))
        );
        let logged = logged_document(&engine, "a").expect("the put's WAL record");
        assert_eq!(
            logged.fields.get("x"),
            Some(&crate::data::DataValue::Int64(1))
        );
    }

    /// Runs a call to its end where it is first woken.
    struct RunOnWake(parking_lot::Mutex<Option<futures::future::BoxFuture<'static, ()>>>);

    impl std::task::Wake for RunOnWake {
        fn wake(self: Arc<Self>) {
            let call = self.0.lock().take();
            if let Some(call) = call {
                futures::executor::block_on(call);
            }
        }
    }

    /// Issue #2065: a Dynamic put adds again a field that another call added
    /// first and a third deleted right after the put found it added. The put
    /// used to look at the schema only then, and failed because the field
    /// "already exists", while it did not. The delete runs as soon as the
    /// put's `add_field` gives the lock back, before the put goes on.
    #[tokio::test]
    async fn a_dynamic_put_adds_again_a_field_deleted_after_another_call_added_it() {
        let schema = coercion_schema(None, schema::DynamicFieldPolicy::Dynamic);
        let engine = Engine::new(unlocked_memory_storage(), schema)
            .await
            .unwrap();
        let engine = Arc::new(engine);
        let held = engine.schema_change_lock.read().await;
        let mut add = Box::pin(engine.add_field("x", integer_option()));
        assert!(futures::poll!(add.as_mut()).is_pending());
        let doc = Document::builder().add_integer("x", 1).build();
        let mut put = Box::pin(engine.put_document("a", doc));
        assert!(futures::poll!(put.as_mut()).is_pending(), "waits to add x");
        let deleted = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut delete: futures::future::BoxFuture<'static, ()> = Box::pin({
            let (engine, deleted) = (engine.clone(), deleted.clone());
            async move {
                engine.delete_field("x").await.unwrap();
                deleted.store(true, Ordering::SeqCst);
            }
        });
        let run_delete = Arc::new(RunOnWake(parking_lot::Mutex::new(None)));
        let waker = std::task::Waker::from(run_delete.clone());
        let mut context = std::task::Context::from_waker(&waker);
        assert!(delete.as_mut().poll(&mut context).is_pending());
        *run_delete.0.lock() = Some(delete);
        drop(held);
        add.await.unwrap();
        assert!(engine.schema().fields.contains_key("x"));
        assert!(!deleted.load(Ordering::SeqCst), "the put is before it");

        within_a_while(put).await.unwrap();
        assert!(deleted.load(Ordering::SeqCst));
        assert!(matches!(
            engine.schema().fields.get("x"),
            Some(schema::FieldOption::Integer(_))
        ));
        assert_eq!(
            stored_value(&engine, "a", "x").await,
            Some(crate::data::DataValue::Int64(1))
        );
    }

    /// Issue #2065: a Dynamic put whose new field cannot be saved with the
    /// schema fails, as `add_field` does, and writes nothing. It used to
    /// take the field for one another call had added, and to succeed.
    #[tokio::test]
    async fn a_dynamic_put_fails_when_the_schema_with_its_field_cannot_be_saved() {
        let schema = coercion_schema(None, schema::DynamicFieldPolicy::Dynamic);
        let engine = Engine::builder(unlocked_memory_storage(), schema)
            .persist_schema_with(Arc::new(|schema: &Schema| {
                if schema.fields.contains_key("y") {
                    return Err(crate::error::LaurusError::invalid_argument("disk full"));
                }
                Ok(())
            }))
            .build()
            .await
            .unwrap();
        let doc = |field: &str| Document::builder().add_integer(field, 1).build();
        let batch = [("a", "x"), ("b", "y"), ("c", "x")];
        let batch = batch.map(|(id, field)| (id.to_string(), doc(field)));
        // A batch stops at the document whose field is not saved.
        let error = within_a_while(engine.put_documents(batch.to_vec()))
            .await
            .expect_err("y is not saved");
        assert!(
            matches!(
                &error,
                crate::error::LaurusError::BatchIngest { failed_index: 1, source, .. }
                    if source.to_string().contains("disk full")
            ),
            "{error:?}"
        );
        assert_eq!(
            stored_value(&engine, "a", "x").await,
            Some(crate::data::DataValue::Int64(1))
        );
        let seq_before = engine.log.last_seq();
        let put = within_a_while(engine.put_document("d", doc("y")));
        let error = put.await.expect_err("y is not saved");
        assert!(error.to_string().contains("disk full"), "{error}");
        assert_eq!(engine.log.last_seq(), seq_before);
        for id in ["b", "c", "d"] {
            assert!(engine.get_documents(id).await.unwrap().is_empty(), "{id}");
        }
    }

    /// Issue #2071: a Dynamic put whose new field cannot be added, because
    /// the lexical store fails to commit the documents it buffers, adds
    /// nothing, so the same put succeeds once the cause is gone, without a
    /// reopen. The field used to stay in the lexical index while the schema
    /// did not have it, and every later put with it failed with "already
    /// exists". The buffered replacement of `a`, with its deletion of the
    /// committed version, is not lost (Issue #875).
    #[tokio::test]
    async fn a_dynamic_put_succeeds_again_after_its_field_could_not_be_added() {
        let storage = FaultStorage::new();
        let schema = coercion_schema(None, schema::DynamicFieldPolicy::Dynamic);
        let engine = Engine::new(storage.clone(), schema).await.unwrap();
        engine.put_document("a", title_doc("alpha")).await.unwrap();
        engine.commit().await.unwrap();
        engine.put_document("a", title_doc("beta")).await.unwrap();
        let doc = || Document::builder().add_integer("x", 7).build();

        storage.fail_create(|name| name.starts_with("lexical/segment_"));
        let error = engine
            .put_document("b", doc())
            .await
            .expect_err("the lexical commit before adding x fails");
        assert!(error.to_string().contains("injected failure"), "{error}");
        assert!(storage.fired() > 0);
        storage.disarm();
        assert!(!engine.schema().fields.contains_key("x"));
        assert!(engine.write_stop_reason().is_none());

        engine.put_document("b", doc()).await.unwrap();
        assert!(engine.schema().fields.contains_key("x"));
        engine.commit().await.unwrap();
        let hits = async |dsl: &str| {
            let request = crate::SearchRequestBuilder::new().query_dsl(dsl).build();
            let results = engine.search(request).await.unwrap().results;
            results.into_iter().map(|r| r.id).collect::<Vec<_>>()
        };
        assert_eq!(hits("x:[7 TO 7]").await, vec!["b".to_string()]);
        assert_eq!(hits("title:beta").await, vec!["a".to_string()]);
        assert!(hits("title:alpha").await.is_empty());
    }

    /// Issue #1498: a Strict put rejects a field that a `delete_field`
    /// removed while the put waited for it, as a put after the delete
    /// would, and writes nothing. It used to drop the value and succeed.
    #[tokio::test]
    async fn a_strict_put_rejects_a_field_deleted_while_it_waited() {
        let schema = coercion_schema(Some(integer_option()), schema::DynamicFieldPolicy::Strict);
        let engine = Engine::new(unlocked_memory_storage(), schema)
            .await
            .unwrap();
        let seq_before = engine.log.last_seq();
        let held = engine.schema_change_lock.read().await;
        let mut delete = Box::pin(engine.delete_field("n"));
        assert!(futures::poll!(delete.as_mut()).is_pending());
        let doc = Document::builder()
            .add_text("title", "t")
            .add_integer("n", 1)
            .build();
        let mut put = Box::pin(engine.put_document("a", doc));
        assert!(futures::poll!(put.as_mut()).is_pending());
        drop(held);
        delete.await.unwrap();
        let error = put.await.expect_err("n is undeclared now");
        assert!(error.to_string().contains("\"n\""), "{error}");
        assert_eq!(engine.log.last_seq(), seq_before);
        assert!(engine.get_documents("a").await.unwrap().is_empty());
    }

    /// Issue #1498: an Ignore put drops the value of a field that a
    /// `delete_field` removed while the put waited, before its WAL append.
    /// It used to log the value, which the stores then dropped.
    #[tokio::test]
    async fn an_ignore_put_drops_a_field_deleted_while_it_waited() {
        let schema = coercion_schema(Some(integer_option()), schema::DynamicFieldPolicy::Ignore);
        let engine = Engine::new(unlocked_memory_storage(), schema)
            .await
            .unwrap();
        let held = engine.schema_change_lock.read().await;
        let mut delete = Box::pin(engine.delete_field("n"));
        assert!(futures::poll!(delete.as_mut()).is_pending());
        let doc = Document::builder()
            .add_text("title", "t")
            .add_integer("n", 1)
            .build();
        let mut put = Box::pin(engine.put_document("a", doc));
        assert!(futures::poll!(put.as_mut()).is_pending());
        drop(held);
        delete.await.unwrap();
        put.await.unwrap();
        let logged = logged_document(&engine, "a").expect("the put's WAL record");
        assert!(!logged.fields.contains_key("n"), "{logged:?}");
        assert!(logged.fields.contains_key("title"));
        assert_eq!(stored_value(&engine, "a", "n").await, None);
    }

    /// Issue #1498: a Dynamic put of a null value for an undeclared field
    /// adds no field and drops the value. The check before the lock and the
    /// check under it share one predicate; were a null a field to add for
    /// one and not the other, the put would retry forever.
    #[tokio::test]
    async fn a_dynamic_put_of_a_null_value_adds_no_field() {
        let schema = coercion_schema(None, schema::DynamicFieldPolicy::Dynamic);
        let engine = Engine::new(unlocked_memory_storage(), schema)
            .await
            .unwrap();
        let doc = Document::builder()
            .add_text("title", "t")
            .add_field("x", crate::data::DataValue::Null)
            .build();
        within_a_while(engine.put_document("a", doc)).await.unwrap();
        assert!(!engine.schema().fields.contains_key("x"));
        assert_eq!(stored_value(&engine, "a", "x").await, None);
    }

    /// Issue #1498: when the lexical index has a field that the schema
    /// lacks, as a lexical `add_field` whose commit failed leaves it, a
    /// Dynamic put of that field fails with the lexical index's error. A
    /// put accepted any "already exists" error, and with the retry it would
    /// add the field forever; before the retry it dropped the value.
    #[tokio::test]
    async fn a_dynamic_put_fails_for_a_field_only_the_lexical_index_has() {
        let schema = coercion_schema(None, schema::DynamicFieldPolicy::Dynamic);
        let engine = Engine::new(unlocked_memory_storage(), schema)
            .await
            .unwrap();
        engine
            .lexical
            .add_field("x", integer_option().to_lexical().unwrap(), None)
            .unwrap();
        let put = engine.put_document("a", Document::builder().add_integer("x", 1).build());
        let error = within_a_while(put)
            .await
            .expect_err("x is in the lexical index");
        assert!(
            error
                .to_string()
                .contains("already exists in the lexical index"),
            "{error}"
        );
        assert!(!engine.schema().fields.contains_key("x"));
    }

    /// The value of `field` in the lexical store's stored document of `id`
    /// (Issue #1683): what a rebuild writes back, which the doc values, the
    /// range queries' stored-document scan and later rebuilds read.
    fn lexical_stored_value(
        engine: &Engine,
        id: &str,
        field: &str,
    ) -> Option<crate::data::DataValue> {
        use crate::lexical::query::term::TermQuery;
        use crate::lexical::search::searcher::LexicalSearchRequest;
        let hits = engine
            .lexical
            .search(
                LexicalSearchRequest::new(Box::new(TermQuery::new("_id", id))).load_documents(true),
            )
            .unwrap()
            .hits;
        assert_eq!(hits.len(), 1, "the lexical store has one document for {id}");
        hits[0]
            .document
            .as_ref()
            .expect("the lexical store returns the stored document")
            .fields
            .get(field)
            .cloned()
    }

    /// The external ids a lexical query finds, sorted.
    async fn query_hits(engine: &Engine, query: &str) -> Vec<String> {
        use crate::lexical::search::searcher::LexicalSearchQuery;
        let request = search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from(query))
            .limit(20)
            .build();
        let mut ids = hit_ids(engine, request).await;
        ids.sort();
        ids
    }

    /// The external ids of the documents with `title: item`, sorted by
    /// `field` in ascending order.
    async fn item_ids_sorted_by(engine: &Engine, field: &str) -> Vec<String> {
        use crate::lexical::search::searcher::{LexicalSearchQuery, SortField, SortOrder};
        let request = search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("title:item"))
            .sort_by(SortField::Field {
                name: field.into(),
                order: SortOrder::Asc,
            })
            .limit(20)
            .build();
        hit_ids(engine, request).await
    }

    /// A document with `title: item` and `field` set to `value`.
    fn item_doc(field: &str, value: crate::data::DataValue) -> Document {
        Document::builder()
            .add_text("title", "item")
            .add_field(field, value)
            .build()
    }

    /// The bytes of the lexical store's segment manifest.
    fn lexical_manifest(engine: &Engine) -> Vec<u8> {
        use std::io::Read;
        let mut bytes = Vec::new();
        engine
            .lexical
            .storage()
            .open_input(crate::lexical::index::inverted::segment_manifest::MANIFEST_FILE)
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        bytes
    }

    /// Issue #1683: a change of a lexical field's type converts the stored
    /// values of the documents put before it, so they are indexed as the
    /// documents put after it. The stored value, the doc value built from
    /// it, the sort order and, once a merge has given the segment a BKD tree,
    /// the range query used to see the old `Text("50")`. The document store
    /// keeps what was put.
    #[tokio::test]
    async fn a_type_change_converts_the_stored_values_of_documents_put_before_it() {
        use crate::data::DataValue;
        use crate::lexical::search::searcher::DocValueLookup;

        let schema = coercion_schema(Some(text_option()), schema::DynamicFieldPolicy::Dynamic);
        let engine = Engine::new(unlocked_memory_storage(), schema)
            .await
            .unwrap();
        engine
            .put_document("a", item_doc("n", DataValue::Text("50".into())))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        let outcome = engine
            .update_field("n", integer_option(), rebuild())
            .await
            .unwrap();
        assert_eq!(outcome.classification, schema::FieldChangeKind::Reindex);
        for (id, n) in [("b", "43"), ("c", "60")] {
            engine
                .put_document(id, item_doc("n", DataValue::Text(n.into())))
                .await
                .unwrap();
        }
        engine.commit().await.unwrap();

        let mut wrong = Vec::new();
        let stored = lexical_stored_value(&engine, "a", "n");
        if stored != Some(DataValue::Int64(50)) {
            wrong.push(format!("lexical stored value {stored:?}"));
        }
        let doc_values = engine
            .lexical
            .doc_values_batch("n", &[internal_id(&engine, "a")])
            .unwrap();
        if !matches!(
            doc_values.as_slice(),
            [DocValueLookup::Value(DataValue::Int64(50))]
        ) {
            wrong.push(format!("doc value {doc_values:?}"));
        }
        let sorted = item_ids_sorted_by(&engine, "n").await;
        if sorted != ["b", "a", "c"] {
            wrong.push(format!("sorted by n: {sorted:?}"));
        }
        engine.lexical.optimize().unwrap();
        for (query, want) in [
            ("n:[45 TO 55]", vec!["a"]),
            ("n:[40 TO 70]", vec!["a", "b", "c"]),
        ] {
            let got = query_hits(&engine, query).await;
            if got != want {
                wrong.push(format!("{query} after the merge: {got:?}"));
            }
        }
        let put_value = stored_value(&engine, "a", "n").await;
        if put_value != Some(DataValue::Text("50".into())) {
            wrong.push(format!("document store {put_value:?}"));
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1683: a stored value the field's new type cannot take fails
    /// `update_field` with an error naming the document and the value, and
    /// nothing changes: the schema, the manifest, the other documents'
    /// stored values, the search, and no rebuilt segment is left on disk. A
    /// deleted document's value is not converted. The change used to
    /// succeed and keep `Text("abc")` in a field now `Integer`.
    #[tokio::test]
    async fn a_type_change_over_a_value_the_new_option_rejects_changes_nothing() {
        use crate::data::DataValue;

        let schema = coercion_schema(Some(text_option()), schema::DynamicFieldPolicy::Dynamic);
        let engine = Engine::new(unlocked_memory_storage(), schema)
            .await
            .unwrap();
        // One segment per commit; `doc-7` is in the last one, so a segment
        // is rebuilt before the rebuild fails.
        engine
            .put_document("b", item_doc("n", DataValue::Text("42".into())))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        engine
            .put_document("gone", item_doc("n", DataValue::Text("xyz".into())))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        engine.delete_documents("gone").await.unwrap();
        engine.commit().await.unwrap();
        engine
            .put_document("doc-7", item_doc("n", DataValue::Text("abc".into())))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        let manifest = lexical_manifest(&engine);
        let files_before = engine.lexical.storage().list_files().unwrap();

        let error = engine
            .update_field("n", integer_option(), rebuild())
            .await
            .expect_err("Integer cannot take \"abc\"");

        let mut wrong = Vec::new();
        let message = error.to_string();
        if !matches!(error, LaurusError::InvalidArgument(_))
            || !message.contains("'doc-7'")
            || !message.contains("abc")
            || message.contains("gone")
            || message.contains("xyz")
        {
            wrong.push(format!("error {error:?}"));
        }
        let schema = engine.schema();
        if !matches!(schema.fields.get("n"), Some(schema::FieldOption::Text(_)))
            || !schema.pending_reindex.is_empty()
        {
            wrong.push(format!(
                "schema {:?}, pending_reindex {:?}",
                schema.fields.get("n"),
                schema.pending_reindex
            ));
        }
        if lexical_manifest(&engine) != manifest {
            wrong.push("the manifest changed".to_string());
        }
        let left: Vec<String> = engine
            .lexical
            .storage()
            .list_files()
            .unwrap()
            .into_iter()
            .filter(|file| !files_before.contains(file))
            .collect();
        if !left.is_empty() {
            wrong.push(format!("files left by the failed rebuild: {left:?}"));
        }
        let stored = lexical_stored_value(&engine, "b", "n");
        if stored != Some(DataValue::Text("42".into())) {
            wrong.push(format!("b's lexical stored value {stored:?}"));
        }
        let found = query_hits(&engine, "n:abc").await;
        if found != ["doc-7"] {
            wrong.push(format!("n:abc finds {found:?}"));
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1683: a change from `Integer` to `Geo` over an integer fails
    /// naming the value, which the coercion's own message does not quote,
    /// and leaves the field an `Integer`. It used to succeed, keep the
    /// integer's one-dimensional point, and fail every later merge of the
    /// field with two-dimensional points.
    #[tokio::test]
    async fn a_type_change_to_geo_over_an_integer_fails_naming_the_value() {
        use crate::data::DataValue;

        let schema = coercion_schema(Some(integer_option()), schema::DynamicFieldPolicy::Dynamic);
        let engine = Engine::new(unlocked_memory_storage(), schema)
            .await
            .unwrap();
        engine
            .put_document("doc-7", item_doc("n", DataValue::Int64(7341)))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        let geo = schema::FieldOption::Geo(crate::lexical::core::field::GeoOption::default());

        let error = engine
            .update_field("n", geo, rebuild())
            .await
            .expect_err("Geo cannot take an integer");

        let message = error.to_string();
        assert!(
            message.contains("'doc-7'") && message.contains("7341"),
            "{message}"
        );
        assert!(matches!(
            engine.schema().fields.get("n"),
            Some(schema::FieldOption::Integer(_))
        ));
        engine
            .put_document("b", item_doc("n", DataValue::Int64(2)))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        engine.lexical.optimize().unwrap();
        assert_eq!(query_hits(&engine, "n:[0 TO 10000]").await, ["b", "doc-7"]);
    }

    /// Issue #1683: turning `multi_valued` off unwraps the one-element
    /// array a `multi_valued` field stores even one value as, and leaves no
    /// value for an empty array; an array of two values fails the change
    /// and changes nothing. The change used to succeed and keep every array.
    #[tokio::test]
    async fn turning_multi_valued_off_unwraps_one_value_and_fails_on_two() {
        use crate::data::DataValue;

        let multi = schema::FieldOption::Integer(crate::lexical::core::field::IntegerOption {
            multi_valued: true,
            ..Default::default()
        });
        let schema = coercion_schema(Some(multi), schema::DynamicFieldPolicy::Dynamic);
        let engine = Engine::new(unlocked_memory_storage(), schema)
            .await
            .unwrap();
        for (id, values) in [("a", vec![1]), ("b", Vec::new()), ("c", vec![1, 2])] {
            engine
                .put_document(id, item_doc("n", DataValue::Int64Array(values)))
                .await
                .unwrap();
        }
        engine.commit().await.unwrap();

        let error = engine
            .update_field("n", integer_option(), rebuild())
            .await
            .expect_err("c has two values");
        assert!(error.to_string().contains("'c'"), "{error}");
        assert!(matches!(
            engine.schema().fields.get("n"),
            Some(schema::FieldOption::Integer(option)) if option.multi_valued
        ));
        assert_eq!(
            lexical_stored_value(&engine, "a", "n"),
            Some(DataValue::Int64Array(vec![1]))
        );

        engine.delete_documents("c").await.unwrap();
        engine.commit().await.unwrap();
        engine
            .update_field("n", integer_option(), rebuild())
            .await
            .unwrap();

        let mut wrong = Vec::new();
        let a = lexical_stored_value(&engine, "a", "n");
        if a != Some(DataValue::Int64(1)) {
            wrong.push(format!("a: {a:?}"));
        }
        let b = lexical_stored_value(&engine, "b", "n");
        if b.is_some() {
            wrong.push(format!("b: {b:?}"));
        }
        let found = query_hits(&engine, "n:[1 TO 1]").await;
        if found != ["a"] {
            wrong.push(format!("n:[1 TO 1] finds {found:?}"));
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// `update_field(name, new, ..)` as a dry run and then for real, with
    /// `reindex: true`, returning both classifications (Issue #1685).
    async fn classify_and_apply(
        engine: &Engine,
        name: &str,
        new: schema::FieldOption,
    ) -> (schema::FieldChangeKind, schema::FieldChangeKind) {
        let dry = engine
            .update_field(
                name,
                new.clone(),
                UpdateFieldOptions {
                    reindex: true,
                    dry_run: true,
                },
            )
            .await
            .unwrap()
            .classification;
        let applied = engine
            .update_field(name, new, rebuild())
            .await
            .unwrap()
            .classification;
        (dry, applied)
    }

    /// Issue #1685: a type change of a `stored: false` lexical field is
    /// `Destructive`, as a dry run and for real, and the schema records the
    /// field in `pending_reindex`: the rebuild has no stored value to
    /// convert, so the field's data is discarded. It used to be a
    /// `Reindex`, recorded nowhere.
    #[tokio::test]
    async fn a_type_change_of_an_unstored_field_is_destructive() {
        use crate::data::DataValue;
        use crate::lexical::core::field::{IntegerOption, TextOption};

        let unstored_text = schema::FieldOption::Text(TextOption::default().stored(false));
        let schema = coercion_schema(Some(unstored_text), schema::DynamicFieldPolicy::Dynamic);
        let engine = Engine::new(unlocked_memory_storage(), schema)
            .await
            .unwrap();
        engine
            .put_document("a", item_doc("n", DataValue::Text("42".into())))
            .await
            .unwrap();
        engine.commit().await.unwrap();

        let unstored_integer = schema::FieldOption::Integer(IntegerOption::default().stored(false));
        let (dry, applied) = classify_and_apply(&engine, "n", unstored_integer).await;
        assert_eq!(dry, schema::FieldChangeKind::Destructive, "dry run");
        assert_eq!(applied, schema::FieldChangeKind::Destructive);
        assert!(
            engine.schema().pending_reindex.contains("n"),
            "{:?}",
            engine.schema().pending_reindex
        );
    }

    /// Issue #1685: turning `multi_valued` off on a `stored: false`
    /// BKD-backed field (here `Integer`) is `Destructive` and recorded in
    /// `pending_reindex`: a field rebuild does not read the field's points
    /// back from its BKD tree. It used to be a `Reindex` that left the
    /// field without points.
    #[tokio::test]
    async fn turning_multi_valued_off_on_an_unstored_numeric_field_is_destructive() {
        use crate::data::DataValue;
        use crate::lexical::core::field::IntegerOption;

        let multi = schema::FieldOption::Integer(IntegerOption {
            multi_valued: true,
            stored: false,
            ..Default::default()
        });
        let schema = coercion_schema(Some(multi), schema::DynamicFieldPolicy::Dynamic);
        let engine = Engine::new(unlocked_memory_storage(), schema)
            .await
            .unwrap();
        engine
            .put_document("a", item_doc("n", DataValue::Int64Array(vec![7])))
            .await
            .unwrap();
        engine.commit().await.unwrap();

        let single = schema::FieldOption::Integer(IntegerOption::default().stored(false));
        let (dry, applied) = classify_and_apply(&engine, "n", single).await;
        assert_eq!(dry, schema::FieldChangeKind::Destructive, "dry run");
        assert_eq!(applied, schema::FieldChangeKind::Destructive);
        assert!(
            engine.schema().pending_reindex.contains("n"),
            "{:?}",
            engine.schema().pending_reindex
        );
    }

    // ── The document store drops dead documents (Issue #1798) ───────────

    /// A policy merging runs of two segments, so that a few commits merge.
    fn merging_policy() -> crate::store::document::MergePolicy {
        crate::store::document::MergePolicy {
            merge_factor: 2,
            max_segments: 100,
            max_merged_bytes: u64::MAX,
            max_inputs_per_commit: 1000,
            max_read_bytes_per_commit: u64::MAX,
        }
    }

    /// An engine with a `title` and a 3-dimensional `vec` field, committing
    /// only when asked, whose document store merges under
    /// [`merging_policy`].
    async fn dropping_engine(storage: Arc<dyn Storage>) -> Engine {
        let engine = Engine::builder(storage, title_schema(&["vec"]))
            .commit_policy(CommitPolicy::Manual)
            .build()
            .await
            .unwrap();
        engine.log.set_merge_policy(merging_policy());
        engine
    }

    /// The hits of a lexical query on `title`, with their documents.
    async fn title_results(engine: &Engine, term: &str) -> Vec<SearchResult> {
        use crate::lexical::search::searcher::LexicalSearchQuery;
        let request = search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from(format!("title:{term}").as_str()))
            .limit(50)
            .build();
        engine.search(request).await.unwrap().results
    }

    /// The hits of a vector query near `vector`, with their documents.
    async fn vector_results(engine: &Engine, vector: [f32; 3]) -> Vec<SearchResult> {
        use crate::vector::store::request::QueryVector;
        let request = search::SearchRequestBuilder::new()
            .vector_query(search::VectorSearchQuery::Vectors(vec![QueryVector {
                vector: Vector::new(vector.to_vec()),
                weight: 1.0,
                fields: None,
            }]))
            .limit(50)
            .build();
        engine.search(request).await.unwrap().results
    }

    /// The title of the document of `results`' hit for `id`.
    fn hit_title(results: &[SearchResult], id: &str) -> String {
        let hit = results.iter().find(|hit| hit.id == id).unwrap_or_else(|| {
            let ids: Vec<&str> = results.iter().map(|hit| hit.id.as_str()).collect();
            panic!("no hit for {id}: {ids:?}")
        });
        hit.document
            .as_ref()
            .and_then(|doc| doc.fields.get("title"))
            .and_then(|value| value.as_text())
            .unwrap_or_else(|| panic!("the hit for {id} has no document"))
            .to_string()
    }

    /// Issue #1798: a search whose hit's document a commit drops after the
    /// hits are ranked and before their documents are read still returns the
    /// document, through the pin it took first.
    #[tokio::test]
    async fn a_search_reads_a_document_a_commit_drops_meanwhile() {
        let engine = Arc::new(dropping_engine(unlocked_memory_storage()).await);
        for id in ["x", "y"] {
            let doc = vector_doc(&format!("shared {id}"), "vec", [1.0, 0.0, 0.0]);
            engine.put_document(id, doc).await.unwrap();
            engine.commit().await.unwrap();
        }
        let x = internal_id(&engine, "x");

        let deleting = Arc::clone(&engine);
        test_hooks::set_after_ids(move || {
            futures::executor::block_on(async {
                deleting.delete_documents("x").await.unwrap();
                deleting.commit().await.unwrap();
            });
            assert!(
                !deleting.log.segments_hold(x),
                "precondition: the commit dropped x"
            );
        });
        let results = title_results(&engine, "shared").await;
        assert_eq!(hit_title(&results, "x"), "shared x");

        let after = title_results(&engine, "shared").await;
        assert!(after.iter().all(|hit| hit.id != "x"), "x is deleted");
    }

    /// Issue #1798: `get_documents` reads a document a commit drops after
    /// the document's id is found.
    #[tokio::test]
    async fn get_documents_reads_a_document_a_commit_drops_after_its_id_is_found() {
        let engine = Arc::new(dropping_engine(unlocked_memory_storage()).await);
        for id in ["x", "y"] {
            let doc = vector_doc(id, "vec", [1.0, 0.0, 0.0]);
            engine.put_document(id, doc).await.unwrap();
            engine.commit().await.unwrap();
        }
        let x = internal_id(&engine, "x");

        let deleting = Arc::clone(&engine);
        test_hooks::set_after_ids(move || {
            futures::executor::block_on(async {
                deleting.delete_documents("x").await.unwrap();
                deleting.commit().await.unwrap();
            });
            assert!(
                !deleting.log.segments_hold(x),
                "precondition: the commit dropped x"
            );
        });
        assert_eq!(engine.get_documents("x").await.unwrap().len(), 1);
        assert!(engine.get_documents("x").await.unwrap().is_empty());
    }

    /// Issue #1798: a delete whose lexical half is applied and whose vector
    /// half is not yet, as a soft delete's can be, drops nothing through any
    /// number of commits, since a vector search still returns the document;
    /// once the delete finishes, the next commit drops it.
    #[tokio::test]
    async fn a_delete_still_applying_drops_nothing() {
        let engine = dropping_engine(unlocked_memory_storage()).await;
        engine
            .put_document("x", vector_doc("x", "vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        let x = internal_id(&engine, "x");

        let seq = engine.log.append_delete(&[x], "x").unwrap();
        let deleting = engine.applying(seq, None);
        engine.lexical.delete_document_by_internal_id(x).unwrap();
        for (i, filler) in ["f1", "f2"].into_iter().enumerate() {
            let doc = vector_doc(filler, "vec", [0.0, 1.0, i as f32]);
            engine.put_document(filler, doc).await.unwrap();
            engine.commit().await.unwrap();
        }
        assert!(engine.log.segments_hold(x), "x's delete has not finished");
        let near_x = vector_results(&engine, [1.0, 0.0, 0.0]).await;
        assert_eq!(hit_title(&near_x, "x"), "x");

        let mut vector = engine.vector.lock_writer_for_delete().await.unwrap();
        vector.delete_document_by_internal_id(x).unwrap();
        deleting.finish();
        drop(vector);
        engine.commit().await.unwrap();
        assert!(
            !engine.log.segments_hold(x),
            "the delete finished: x is dropped"
        );
    }

    /// Issue #1798: a delete that finishes after the vector commit, its
    /// vector half applied but its lock still held, drops nothing in that
    /// commit: the commit reads its settled watermark before the vector
    /// commit. Until the lock drops it, a vector searcher cached before the
    /// soft delete can still return the document, for index types whose
    /// searchers do not see later soft deletes.
    #[tokio::test]
    async fn a_delete_finishing_after_the_vector_commit_drops_nothing_in_that_commit() {
        use std::cell::RefCell;
        use std::rc::Rc;

        // Leaked, so that the hook below can hold borrows of it.
        let engine: &'static Engine =
            Box::leak(Box::new(dropping_engine(unlocked_memory_storage()).await));
        engine
            .put_document("x", vector_doc("x", "vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        let x = internal_id(engine, "x");

        // The delete's WAL record and lexical half, before the commit.
        let seq = engine.log.append_delete(&[x], "x").unwrap();
        let deleting = engine.applying(seq, None);
        engine.lexical.delete_document_by_internal_id(x).unwrap();
        engine
            .put_document("f", vector_doc("f", "vec", [0.0, 1.0, 0.0]))
            .await
            .unwrap();

        let held: Rc<RefCell<Option<VectorWriteLock<'static>>>> = Rc::default();
        let holding = Rc::clone(&held);
        test_hooks::set_after_vector_commit(move || {
            // A search caches a vector searcher built before the soft
            // delete.
            let near_x = futures::executor::block_on(vector_results(engine, [1.0, 0.0, 0.0]));
            assert_eq!(hit_title(&near_x, "x"), "x");
            let mut vector =
                futures::executor::block_on(engine.vector.lock_writer_for_delete()).unwrap();
            vector.delete_document_by_internal_id(x).unwrap();
            deleting.finish();
            *holding.borrow_mut() = Some(vector);
        });
        engine.commit().await.unwrap();
        assert!(
            engine.log.segments_hold(x),
            "the commit used no snapshot showing the delete that finished after its vector commit"
        );

        // Once the delete's lock is released, the next commit drops x.
        drop(held.borrow_mut().take());
        engine
            .put_document("g", vector_doc("g", "vec", [0.0, 0.0, 1.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        assert!(!engine.log.segments_hold(x));
    }

    /// Issue #1798: a put whose document the document store holds before
    /// lexical does, as `apply_upsert` stores it first, is not dropped by a
    /// commit that uses a liveness snapshot taken in between.
    #[tokio::test]
    async fn a_document_stored_before_lexical_holds_it_is_kept() {
        let engine = dropping_engine(unlocked_memory_storage()).await;
        engine
            .put_document("a", vector_doc("a", "vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();

        // y's put stores its document, as `apply_upsert` does first, and goes
        // no further: the commit takes a snapshot without y and writes y to
        // a segment.
        let UnappliedPut {
            applying,
            doc_id: y_id,
            prepared,
        } = append_unapplied_put(&engine, "y", vector_doc("y", "vec", [0.0, 1.0, 0.0])).await;
        engine.log.store_document(y_id, prepared.stored);
        engine
            .put_document("b", vector_doc("b", "vec", [0.0, 0.0, 1.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();

        // z, in flight across the next commit, keeps it from using its own
        // snapshot, so it uses the one without y.
        let z = append_unapplied_put(&engine, "z", vector_doc("z", "vec", [1.0, 1.0, 0.0])).await;
        // The rest of y's `apply_upsert`, which stores the document only
        // once.
        {
            let mut vector = engine.vector.lock_writer().await.unwrap();
            engine
                .lexical
                .apply_prepared_upsert(y_id, prepared.lexical)
                .unwrap();
            vector.write_prepared(y_id, prepared.vectors).unwrap();
            applying.finish();
        }
        engine.commit().await.unwrap();

        assert!(engine.log.segments_hold(y_id));
        assert_eq!(engine.get_documents("y").await.unwrap().len(), 1);
        z.finish(&engine).await;
    }

    /// Issue #1798: dropping the document of the highest doc id keeps an
    /// empty segment reaching it, so a reopened engine numbers new documents
    /// above it.
    #[tokio::test]
    async fn dropping_the_highest_doc_id_keeps_new_ids_above_it() {
        let storage = unlocked_memory_storage();
        let engine = dropping_engine(storage.clone()).await;
        for id in ["a", "c"] {
            engine
                .put_document(id, vector_doc(id, "vec", [1.0, 0.0, 0.0]))
                .await
                .unwrap();
            engine.commit().await.unwrap();
        }
        let c = internal_id(&engine, "c");
        engine.delete_documents("c").await.unwrap();
        engine.commit().await.unwrap();
        assert!(!engine.log.segments_hold(c), "precondition: c was dropped");
        let segments = engine.log.document_segments();
        assert_eq!(
            segments.iter().map(|segment| segment.end_doc_id).max(),
            Some(c),
            "{segments:?}"
        );
        drop(engine);

        let reopened = dropping_engine(storage).await;
        reopened
            .put_document("d", vector_doc("d", "vec", [0.0, 1.0, 0.0]))
            .await
            .unwrap();
        reopened.commit().await.unwrap();
        assert!(internal_id(&reopened, "d") > c);
    }

    /// Issue #1798: replaced documents leave the document store under the
    /// default policy, which ends up holding about the live documents.
    #[tokio::test]
    async fn replaced_documents_leave_the_document_store() {
        let engine = Engine::builder(unlocked_memory_storage(), title_schema(&[]))
            .commit_policy(CommitPolicy::Manual)
            .build()
            .await
            .unwrap();
        for i in 0..300u64 {
            let id = format!("id{}", i % 10);
            engine
                .put_document(&id, title_doc(&format!("v{i}")))
                .await
                .unwrap();
            engine.commit().await.unwrap();
        }
        let stored: usize = engine
            .log
            .document_segments()
            .iter()
            .map(|segment| segment.doc_count)
            .sum();
        assert!(stored <= 2 * 10, "{stored} documents stored for 10 live");
        for k in 0..10u64 {
            let docs = engine.get_documents(&format!("id{k}")).await.unwrap();
            assert_eq!(docs.len(), 1);
            assert_eq!(
                docs[0]
                    .fields
                    .get("title")
                    .and_then(|value| value.as_text()),
                Some(format!("v{}", 290 + k).as_str())
            );
        }
    }

    /// Issue #1798: under concurrent puts, deletes, searches and automatic
    /// commits that drop dead documents, every hit a search returns has its
    /// document.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn every_hit_has_its_document_while_commits_drop_dead_ones() {
        let engine = Arc::new(
            Engine::builder(unlocked_memory_storage(), title_schema(&["vec"]))
                .commit_policy(CommitPolicy::Interval(Duration::from_millis(5)))
                .build()
                .await
                .unwrap(),
        );
        engine.log.set_merge_policy(merging_policy());
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        // How many readers have seen hits so far.
        let saw_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        let readers: Vec<_> = (0..2)
            .map(|_| {
                let engine = Arc::clone(&engine);
                let stop = Arc::clone(&stop);
                let saw_hits = Arc::clone(&saw_hits);
                tokio::spawn(async move {
                    let mut hits = 0;
                    while !stop.load(Ordering::Acquire) {
                        let mut results = title_results(&engine, "common").await;
                        results.extend(vector_results(&engine, [1.0, 0.0, 0.0]).await);
                        for hit in &results {
                            assert!(hit.document.is_some(), "hit {} has no document", hit.id);
                        }
                        if hits == 0 && !results.is_empty() {
                            saw_hits.fetch_add(1, Ordering::AcqRel);
                        }
                        hits += results.len();
                        tokio::task::yield_now().await;
                    }
                    hits
                })
            })
            .collect();

        for i in 0..1500u64 {
            let id = format!("id{}", i % 20);
            if i % 7 == 3 {
                engine.delete_documents(&id).await.unwrap();
            } else {
                let doc = vector_doc(&format!("common {i}"), "vec", [1.0, (i % 5) as f32, 0.0]);
                engine.put_document(&id, doc).await.unwrap();
            }
        }
        // The writes take a few tens of milliseconds, so under a loaded test
        // run they can end before a reader has run, or before a commit has
        // given it hits. Stop once every reader has seen hits, or once one
        // has ended, whose panic the await below then reports.
        tokio::time::timeout(Duration::from_secs(30), async {
            while saw_hits.load(Ordering::Acquire) < readers.len()
                && !readers.iter().any(|reader| reader.is_finished())
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("every reader saw hits within 30 seconds");
        stop.store(true, Ordering::Release);
        for reader in readers {
            assert!(reader.await.unwrap() > 0, "the reader saw hits");
        }
        engine.commit().await.unwrap();
        let stored: usize = engine
            .log
            .document_segments()
            .iter()
            .map(|segment| segment.doc_count)
            .sum();
        assert!(
            stored < 1500,
            "{stored} documents stored for at most 20 live"
        );
        // Issue #1821: no read found a hit without its document.
        assert_eq!(missing_document_warnings(&engine), 0);
    }

    // ── Commits leave out dead pending documents (Issue #1822) ──────────

    /// How many documents the engine's document store holds in segments.
    fn stored_documents(engine: &Engine) -> usize {
        engine
            .log
            .document_segments()
            .iter()
            .map(|segment| segment.doc_count)
            .sum()
    }

    /// Issue #1822: a document replaced, or put and deleted, before its
    /// first commit is never written to the document store.
    #[tokio::test]
    async fn documents_dead_before_their_first_commit_are_never_written() {
        let engine = dropping_engine(unlocked_memory_storage()).await;
        engine
            .put_document("x", vector_doc("x v1", "vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        let x1 = internal_id(&engine, "x");
        engine
            .put_document("x", vector_doc("x v2", "vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        let x2 = internal_id(&engine, "x");
        engine
            .put_document("y", vector_doc("y", "vec", [0.0, 1.0, 0.0]))
            .await
            .unwrap();
        let y = internal_id(&engine, "y");
        engine.delete_documents("y").await.unwrap();
        engine.commit().await.unwrap();

        assert!(!engine.log.segments_hold(x1), "x's first version");
        assert!(!engine.log.segments_hold(y), "the deleted y");
        assert!(engine.log.segments_hold(x2));
        assert_eq!(stored_documents(&engine), 1);
        let docs = engine.get_documents("x").await.unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(
            docs[0]
                .fields
                .get("title")
                .and_then(|value| value.as_text()),
            Some("x v2")
        );
    }

    /// Issue #1822: of ids replaced several times between two commits, the
    /// commit writes the last version of each only.
    #[tokio::test]
    async fn versions_replaced_before_a_commit_are_written_once() {
        let engine = Engine::builder(unlocked_memory_storage(), title_schema(&[]))
            .commit_policy(CommitPolicy::Manual)
            .build()
            .await
            .unwrap();
        for version in 0..5 {
            for k in 0..10 {
                engine
                    .put_document(&format!("id{k}"), title_doc(&format!("v{version}")))
                    .await
                    .unwrap();
            }
        }
        engine.commit().await.unwrap();

        assert_eq!(stored_documents(&engine), 10);
        for k in 0..10 {
            let docs = engine.get_documents(&format!("id{k}")).await.unwrap();
            assert_eq!(docs.len(), 1);
            assert_eq!(
                docs[0]
                    .fields
                    .get("title")
                    .and_then(|value| value.as_text()),
                Some("v4")
            );
        }
    }

    /// Issue #1822: leaving out the pending document of the highest doc id
    /// keeps a segment reaching it, so a reopened engine numbers new
    /// documents above it.
    #[tokio::test]
    async fn leaving_out_the_highest_pending_doc_id_keeps_new_ids_above_it() {
        let storage = unlocked_memory_storage();
        let engine = dropping_engine(storage.clone()).await;
        engine
            .put_document("a", vector_doc("a", "vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        engine
            .put_document("c", vector_doc("c", "vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        let c = internal_id(&engine, "c");
        engine.delete_documents("c").await.unwrap();
        engine.commit().await.unwrap();
        assert!(
            !engine.log.segments_hold(c),
            "precondition: c was never written"
        );
        drop(engine);

        let reopened = dropping_engine(storage).await;
        reopened
            .put_document("d", vector_doc("d", "vec", [0.0, 1.0, 0.0]))
            .await
            .unwrap();
        reopened.commit().await.unwrap();
        assert!(internal_id(&reopened, "d") > c);
    }

    /// Issue #1822: `get_documents` reads a pending document that a commit
    /// left out after the document's id was found.
    #[tokio::test]
    async fn get_documents_reads_a_pending_document_a_commit_left_out_after_its_id_is_found() {
        let engine = Arc::new(dropping_engine(unlocked_memory_storage()).await);
        engine
            .put_document("y", vector_doc("y", "vec", [0.0, 1.0, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        engine
            .put_document("x", vector_doc("x", "vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        let x = internal_id(&engine, "x");

        let deleting = Arc::clone(&engine);
        test_hooks::set_after_ids(move || {
            futures::executor::block_on(async {
                deleting.delete_documents("x").await.unwrap();
                deleting.commit().await.unwrap();
            });
            assert!(
                !deleting.log.segments_hold(x),
                "precondition: the commit left x out"
            );
        });
        assert_eq!(engine.get_documents("x").await.unwrap().len(), 1);
        assert!(engine.get_documents("x").await.unwrap().is_empty());
    }

    /// Issue #1822: a pending document whose delete has applied to lexical
    /// but not yet to vector is written, since a vector search still returns
    /// it; once the delete finishes, a later commit drops it.
    #[tokio::test]
    async fn a_pending_document_whose_delete_is_still_applying_is_written() {
        let engine = dropping_engine(unlocked_memory_storage()).await;
        engine
            .put_document("a", vector_doc("a", "vec", [0.0, 1.0, 0.0]))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        engine
            .put_document("x", vector_doc("x", "vec", [1.0, 0.0, 0.0]))
            .await
            .unwrap();
        let x = internal_id(&engine, "x");

        let seq = engine.log.append_delete(&[x], "x").unwrap();
        let deleting = engine.applying(seq, None);
        engine.lexical.delete_document_by_internal_id(x).unwrap();
        engine.commit().await.unwrap();
        assert!(engine.log.segments_hold(x), "x's delete has not finished");
        let near_x = vector_results(&engine, [1.0, 0.0, 0.0]).await;
        assert_eq!(hit_title(&near_x, "x"), "x");

        let mut vector = engine.vector.lock_writer_for_delete().await.unwrap();
        vector.delete_document_by_internal_id(x).unwrap();
        deleting.finish();
        drop(vector);
        engine.commit().await.unwrap();
        assert!(
            !engine.log.segments_hold(x),
            "the delete finished: x is dropped"
        );
    }

    // ── Warnings for reads that find no document (Issue #1821) ──────────

    /// Captures the warnings this crate's tests log (Issue #1821).
    ///
    /// The first test to call [`install`](warnings::install) sets the logger
    /// of the whole test binary. Tests run in parallel, so a test looks only
    /// at the warnings naming a doc id no other test uses.
    mod warnings {
        use std::sync::{Mutex, Once};

        /// Every warning (and error) logged since the logger was installed.
        static LOGGED: Mutex<Vec<String>> = Mutex::new(Vec::new());

        /// A logger that keeps every warning and error in [`LOGGED`].
        struct Capture;

        impl log::Log for Capture {
            fn enabled(&self, metadata: &log::Metadata) -> bool {
                metadata.level() <= log::Level::Warn
            }

            fn log(&self, record: &log::Record) {
                if self.enabled(record.metadata()) {
                    LOGGED.lock().unwrap().push(record.args().to_string());
                }
            }

            fn flush(&self) {}
        }

        /// Install the capturing logger, once per test binary.
        pub(super) fn install() {
            static INSTALL: Once = Once::new();
            INSTALL.call_once(|| {
                log::set_logger(&Capture).expect("no other logger in the crate's tests");
                log::set_max_level(log::LevelFilter::Warn);
            });
        }

        /// The warnings logged so far that name `doc_id`.
        pub(super) fn naming(doc_id: u64) -> Vec<String> {
            let doc_id = doc_id.to_string();
            LOGGED
                .lock()
                .unwrap()
                .iter()
                .filter(|warning| warning.contains(&doc_id))
                .cloned()
                .collect()
        }
    }

    /// How many warnings `engine` logged for reads that found no document.
    fn missing_document_warnings(engine: &Engine) -> usize {
        engine.missing_document_warnings.load(Ordering::Relaxed)
    }

    /// A document with `title` "shared", and a `rank` when one is given.
    fn shared_doc(rank: Option<i64>) -> Document {
        let builder = Document::builder().add_text("title", "shared");
        match rank {
            Some(rank) => builder.add_integer("rank", rank),
            None => builder,
        }
        .build()
    }

    /// An engine holding `real` (rank 1), with a `rank` field to group by.
    async fn ranked_engine() -> Engine {
        use crate::lexical::core::field::{IntegerOption, TextOption};

        let schema = Schema::builder()
            .add_text_field("title", TextOption::default())
            .add_integer_field("rank", IntegerOption::default())
            .build();
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let engine = Engine::new(storage, schema).await.unwrap();
        engine
            .put_document("real", shared_doc(Some(1)))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        engine
    }

    /// [`ranked_engine`], whose index also finds `ghost` under `doc_id`, a
    /// document the document store does not hold: the state a lost document
    /// would leave. `ghost` has no `rank` and a segment of its own, which has
    /// no `rank` column, so grouping by `rank` reads its stored document.
    async fn engine_losing_a_document(doc_id: u64) -> Engine {
        let engine = ranked_engine().await;
        let mut ghost = shared_doc(None);
        ghost
            .fields
            .insert("_id".to_string(), DataValue::Text("ghost".to_string()));
        engine.lexical.upsert_document(doc_id, ghost).unwrap();
        engine.lexical.commit().unwrap();
        assert!(
            engine.log.get_document(doc_id).unwrap().is_none(),
            "precondition: the document store does not hold {doc_id}"
        );
        assert_no_rank_column(&engine, doc_id);
        engine
    }

    /// Assert that no `rank` DocValues column answers for `doc_id`, so that
    /// grouping by `rank` reads its stored document.
    fn assert_no_rank_column(engine: &Engine, doc_id: u64) {
        use crate::lexical::search::searcher::DocValueLookup;
        assert_eq!(
            engine.lexical.doc_values_batch("rank", &[doc_id]).unwrap(),
            vec![DocValueLookup::Unknown],
            "precondition: grouping reads the stored document of {doc_id}"
        );
    }

    /// A lexical query on `title` for "shared", grouped by `rank` when
    /// `grouped`.
    fn shared_request(grouped: bool) -> search::SearchRequest {
        use crate::lexical::search::searcher::LexicalSearchQuery;
        let builder = search::SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("title:shared"))
            .limit(10);
        if grouped {
            builder.group_by(search::GroupBy::new("rank")).build()
        } else {
            builder.build()
        }
    }

    /// Issue #1821: a search hit the document store has no document for is
    /// returned as before, as `unknown_<doc id>` with no document, and is
    /// named in a warning.
    #[tokio::test]
    async fn a_search_hit_without_its_document_is_logged() {
        warnings::install();
        let ghost = 1_821_001;
        let engine = engine_losing_a_document(ghost).await;

        let mut hits: Vec<(String, bool)> = engine
            .search(shared_request(false))
            .await
            .unwrap()
            .results
            .into_iter()
            .map(|hit| (hit.id, hit.document.is_some()))
            .collect();
        hits.sort();
        assert_eq!(
            hits,
            [
                ("real".to_string(), true),
                (format!("unknown_{ghost}"), false)
            ]
        );
        assert_eq!(missing_document_warnings(&engine), 1);
        assert_eq!(
            warnings::naming(ghost),
            [format!(
                "search: the document store has no document for 1 doc id(s) ({ghost}); \
                 each is returned as a hit with the id unknown_<doc id> and no document"
            )]
        );
    }

    /// Issue #1821: `get_documents` leaves out, as before, a document the
    /// document store does not hold, and names it in a warning.
    #[tokio::test]
    async fn get_documents_logs_a_document_it_leaves_out() {
        warnings::install();
        let ghost = 1_821_002;
        let engine = engine_losing_a_document(ghost).await;

        assert!(engine.get_documents("ghost").await.unwrap().is_empty());
        assert_eq!(engine.get_documents("real").await.unwrap().len(), 1);
        assert_eq!(missing_document_warnings(&engine), 1);
        assert_eq!(
            warnings::naming(ghost),
            [format!(
                "get_documents: the document store has no document for 1 doc id(s) ({ghost}); \
                 they are left out"
            )]
        );
    }

    /// Issue #1821: grouping by a field read from the stored documents
    /// groups, as before, a hit the document store has no document for as
    /// one with no value, and names it in a warning, besides the search's
    /// warning for the hit.
    #[tokio::test]
    async fn grouping_logs_a_hit_without_its_document() {
        warnings::install();
        let ghost = 1_821_003;
        let engine = engine_losing_a_document(ghost).await;

        let mut groups: Vec<(String, Option<DataValue>)> = engine
            .search(shared_request(true))
            .await
            .unwrap()
            .results
            .into_iter()
            .map(|hit| (hit.id, hit.group_key))
            .collect();
        groups.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(
            groups,
            [
                ("real".to_string(), Some(DataValue::Int64(1))),
                (format!("unknown_{ghost}"), None)
            ]
        );
        assert_eq!(missing_document_warnings(&engine), 2);
        assert_eq!(
            warnings::naming(ghost),
            [
                format!(
                    "grouping by rank: the document store has no document for 1 doc id(s) \
                     ({ghost}); each is grouped as a hit with no value"
                ),
                format!(
                    "search: the document store has no document for 1 doc id(s) ({ghost}); \
                     each is returned as a hit with the id unknown_<doc id> and no document"
                ),
            ]
        );
    }

    /// Issue #1821: searches, grouped searches and `get_documents` whose
    /// documents the document store holds log no warning. `other` has no
    /// `rank` and a segment of its own, so grouping reads its stored
    /// document, as it reads `ghost`'s in the tests above.
    #[tokio::test]
    async fn reads_of_held_documents_log_no_warning() {
        let engine = ranked_engine().await;
        engine
            .put_document("other", shared_doc(None))
            .await
            .unwrap();
        engine.commit().await.unwrap();
        assert_no_rank_column(&engine, internal_id(&engine, "other"));

        for grouped in [false, true] {
            let results = engine
                .search(shared_request(grouped))
                .await
                .unwrap()
                .results;
            assert_eq!(results.len(), 2);
            assert!(results.iter().all(|hit| hit.document.is_some()));
        }
        assert_eq!(engine.get_documents("real").await.unwrap().len(), 1);
        assert_eq!(missing_document_warnings(&engine), 0);
    }

    /// Issue #1821: a warning names the first ten doc ids and counts the
    /// rest, so that a read with many missing documents logs one line of
    /// bounded length.
    #[tokio::test]
    async fn a_warning_names_ten_doc_ids_and_counts_the_rest() {
        warnings::install();
        let engine = ranked_engine().await;
        let doc_ids: Vec<u64> = (1_821_100..1_821_112).collect();

        engine.warn_missing_documents("search", "outcome", &doc_ids);
        let named: Vec<String> = doc_ids[..10].iter().map(u64::to_string).collect();
        assert_eq!(missing_document_warnings(&engine), 1);
        assert_eq!(
            warnings::naming(doc_ids[0]),
            [format!(
                "search: the document store has no document for 12 doc id(s) ({} and 2 more); \
                 outcome",
                named.join(", ")
            )]
        );
    }
}
