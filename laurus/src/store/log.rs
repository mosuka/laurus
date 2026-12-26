//! Unified document log combining WAL, doc_id generation, and document storage.
//!
//! [`DocumentLog`] provides a single component that:
//!
//! - Generates monotonically increasing document IDs
//! - Writes all operations to a durable append-only log (WAL)
//! - Stores documents in segmented files for retrieval
//! - Supports recovery by replaying the log
//!
//! ## Architecture
//!
//! ```text
//! DocumentLog
//! ├── WAL (append-only log file)
//! │   └── All fields stored for recovery
//! └── Document Store (segmented files)
//!     └── Only stored fields kept for retrieval
//! ```
//!
//! ## File format
//!
//! The WAL log file stores a sequence of length-prefixed records, one per
//! put, add or delete (Issue #1522): a put's record names the versions it
//! replaces, and a delete's record every document it deletes, so the replay
//! applies a mutation whole or not at all. There are four framings:
//!
//! - **v4** (current, #1522): a 5-byte file header (`b"LWAL"` magic + version
//!   byte `4`), then `[u32 len][u32 crc32][rkyv payload]` per entry, the
//!   payload a [`LogRecord`].
//! - **v3** (#822): the same framing with version byte `3`, whose rkyv
//!   payloads hold one record per deleted document and a put's document in
//!   a record of its own. Read only.
//! - **v2** (#815): version byte `2`, with a JSON payload of the same records
//!   as v3. Read only.
//! - **legacy** (pre-#542): no header, `[u32 len][json payload]` per entry, no
//!   checksum. Read only.
//!
//! The CRC-32 is computed over `len || payload`, so both a corrupted length
//! and a corrupted body are detected. Every append is written in v4: a file in
//! an older framing that survives an upgrade is rewritten in v4 before the
//! first append to it, unless a commit empties it first, so the framings are
//! never mixed within one file. A file whose header names a version this
//! build does not know, written by a newer build, is not read, appended to or
//! rewritten: opening it fails (Issue #1507).
//!
//! ## Durability
//!
//! Appending a record and making it durable are two steps (Issue #2062). An
//! append writes the record under the WAL's lock and returns its sequence
//! number; [`DocumentLog::ensure_durable`] then waits until the WAL is durable
//! up to that number. The sync runs without the lock, so that others append
//! meanwhile, and one sync serves every record written before it began. No
//! write may be acknowledged before a sync that began after its append has
//! succeeded.
//!
//! ## Recovery
//!
//! [`DocumentLog::read_all`] replays the file and stops at the first record it
//! cannot read in full — a short length prefix, a short body, or a body that
//! fails to deserialize. Such a torn trailing record (e.g. from a crash
//! mid-append) is dropped along with everything after it, and the valid prefix
//! is recovered so the engine can still open. Recovery never skips a bad record
//! to continue, which keeps the recovered sequence gap-free and consistent. It
//! also cuts the file back to the end of the last valid record, so a record
//! appended after the open is not written behind the bad one, where the next
//! recovery would stop before reaching it (Issue #1503). A file of a version
//! this build does not know fails [`DocumentLog::read_all`] instead, and is
//! left as it is (Issue #1507).

use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use parking_lot::{Mutex, MutexGuard, RwLock};
use rkyv::api::high::HighSerializer;
use rkyv::ser::allocator::ArenaHandle;
use rkyv::util::AlignedVec;
use rkyv::with::{AsVec, Inline};
use rkyv::{Archive, Deserialize as RkyvDeserialize, Serialize as RkyvSerialize};
use tokio::sync::Notify;

use crate::data::Document;
use crate::error::Result;
use crate::storage::{PendingSync, Storage, StorageInput};
use crate::store::document::{DocLiveness, DocumentPin, DropRule, UnifiedDocumentStore};
use crate::util::rkyv_buffer::read_aligned;

/// Sequence number for log entries.
pub type SeqNumber = u64;

/// One mutation in the document log: a put, an add or a delete, each
/// written as a single record so that its replay applies it whole or not at
/// all (Issue #1522).
#[derive(Debug, Clone, Archive, RkyvSerialize, RkyvDeserialize)]
pub enum LogEntry {
    /// Insert a document, deleting the versions it replaces: a put, or an
    /// add, which replaces nothing.
    Upsert {
        doc_id: u64,
        external_id: String,
        document: Document,
        /// The internal ids of `external_id`'s versions this upsert
        /// replaces, deleted together with the insert. Empty for an add,
        /// and for every upsert a WAL older than v4 holds, which logged a
        /// put's deletes as records of their own.
        replaces: Vec<u64>,
    },
    /// Delete documents of one external id.
    Delete {
        /// The internal ids to delete. A WAL older than v4 holds one record
        /// per deleted document.
        doc_ids: Vec<u64>,
        /// External ID of the deleted documents.
        external_id: String,
    },
}

/// A log record combining a sequence number with an entry.
#[derive(Debug, Clone, Archive, RkyvSerialize, RkyvDeserialize)]
pub struct LogRecord {
    pub seq: SeqNumber,
    pub entry: LogEntry,
}

/// A borrowed mirror of [`LogEntry`], field for field and variant for
/// variant, used only to *write* a record without cloning its `Document` or
/// its internal ids (Issues #1416, #1522). `document` is archived with
/// [`Inline`], which gives the exact same archived bytes as the owned
/// `Document` field in [`LogEntry`] (`Inline`'s `Archived` type is
/// `Document`'s own, see `rkyv::with::Inline`), and each id slice with
/// [`AsVec`], which archives a slice as the `Vec` it mirrors. References
/// archived this way cannot be deserialized, so this type derives rkyv's
/// `Serialize` but never `Deserialize`.
#[derive(Debug, Archive, RkyvSerialize)]
enum LogEntryRef<'a> {
    Upsert {
        doc_id: u64,
        external_id: String,
        #[rkyv(with = Inline)]
        document: &'a Document,
        #[rkyv(with = AsVec)]
        replaces: &'a [u64],
    },
    Delete {
        #[rkyv(with = AsVec)]
        doc_ids: &'a [u64],
        external_id: String,
    },
}

/// A borrowed mirror of [`LogRecord`]; see [`LogEntryRef`].
#[derive(Debug, Archive, RkyvSerialize)]
struct LogRecordRef<'a> {
    seq: SeqNumber,
    entry: LogEntryRef<'a>,
}

/// Either [`LogRecord`] (owned, used by the rewrite path) or
/// [`LogRecordRef`] (borrowed, used by the appends) can be encoded through
/// the same WAL-writing path (Issue #1416). The bound mirrors what
/// `rkyv::to_bytes` itself requires (`rkyv::Serialize<S>` already has
/// `Archive` as a supertrait).
trait WalEncodable:
    for<'x> RkyvSerialize<HighSerializer<AlignedVec, ArenaHandle<'x>, rkyv::rancor::Error>>
{
}

impl<T> WalEncodable for T where
    T: for<'x> RkyvSerialize<HighSerializer<AlignedVec, ArenaHandle<'x>, rkyv::rancor::Error>>
{
}

/// The records of WAL v3 and older, frozen as they were before every
/// mutation became one record (Issue #1522): a v3 payload is an rkyv archive
/// of [`LogRecord`](v3::LogRecord), a v2 or legacy payload its JSON. rkyv
/// finds an archive's root by the root's size, which the v4 records changed,
/// so these types keep the old layout. They are only read, and converted
/// into the current records; tests also write them, to build WAL files of
/// these versions.
mod v3 {
    use serde::Deserialize;

    use super::{Archive, Document, RkyvDeserialize, SeqNumber};

    /// A v3 entry: a put wrote one [`Self::Delete`] per previous version
    /// before its [`Self::Upsert`].
    #[derive(Debug, Deserialize, Archive, RkyvDeserialize)]
    #[cfg_attr(test, derive(serde::Serialize, rkyv::Serialize))]
    pub(super) enum LogEntry {
        Upsert {
            doc_id: u64,
            external_id: String,
            document: Document,
        },
        Delete {
            doc_id: u64,
            /// Absent from the oldest JSON entries.
            #[serde(default)]
            external_id: String,
        },
    }

    /// A v3 record.
    #[derive(Debug, Deserialize, Archive, RkyvDeserialize)]
    #[cfg_attr(test, derive(serde::Serialize, rkyv::Serialize))]
    pub(super) struct LogRecord {
        pub(super) seq: SeqNumber,
        pub(super) entry: LogEntry,
    }

    impl From<LogRecord> for super::LogRecord {
        /// An upsert replaces nothing, since a put's deletes are records of
        /// their own, and a delete deletes one document.
        fn from(record: LogRecord) -> Self {
            let entry = match record.entry {
                LogEntry::Upsert {
                    doc_id,
                    external_id,
                    document,
                } => super::LogEntry::Upsert {
                    doc_id,
                    external_id,
                    document,
                    replaces: Vec::new(),
                },
                LogEntry::Delete {
                    doc_id,
                    external_id,
                } => super::LogEntry::Delete {
                    doc_ids: vec![doc_id],
                    external_id,
                },
            };
            Self {
                seq: record.seq,
                entry,
            }
        }
    }
}

/// Durability policy governing when WAL appends are fsync'd.
///
/// This trades the durability of an individual `append` against ingest
/// throughput; [`commit`](crate::Engine::commit) is a hard barrier under both
/// policies (it always forces the WAL durable before materializing any store).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WalSyncPolicy {
    /// Every write waits for an fsync that covers its record (the default). An
    /// `append` returns only once its record is durable, so a successful add/put
    /// can never be lost to a crash. Writes that wait at the same time share one
    /// fsync (Issue #2062).
    PerRecord,
    /// Defer the fsync and amortize it over a batch: flush when **either**
    /// `max_records` records **or** `max_bytes` bytes have accumulated since the
    /// last sync (whichever comes first), and unconditionally at
    /// [`commit`](crate::Engine::commit). An `append` may return before its
    /// record is durable, so a crash can lose up to the last unsynced batch —
    /// comparable to SQLite's `synchronous = NORMAL`. A torn trailing record is
    /// never resurrected: it is dropped on recovery via the CRC + prefix-stop
    /// path, keeping the recovered log gap-free.
    Group {
        /// Flush once this many records have accumulated since the last sync.
        max_records: usize,
        /// Flush once this many appended bytes have accumulated since the last
        /// sync.
        max_bytes: usize,
        /// Optional periodic flush interval. When `Some`, the engine runs a
        /// background timer that forces the WAL durable at least this often, so
        /// a trailing partial batch under a low ingest rate is not left unsynced
        /// indefinitely (the record/byte thresholds may never be reached).
        /// `None` disables the timer, leaving durability to the thresholds,
        /// [`commit`](crate::Engine::commit), and
        /// [`flush_wal`](crate::Engine::flush_wal).
        ///
        /// `Some(Duration::ZERO)` allows no unsynced time at all: no timer is
        /// started and every append syncs, the same as a zero `max_records`
        /// or `max_bytes` (Issue #1504).
        ///
        /// A non-zero interval is honored on native targets only; on `wasm32`
        /// (no background threads) it is ignored. A zero interval needs no
        /// timer, so it applies on every target.
        max_interval: Option<Duration>,
    },
}

impl Default for WalSyncPolicy {
    /// The default is [`WalSyncPolicy::PerRecord`], preserving per-record
    /// durability for callers that do not opt into group commit.
    fn default() -> Self {
        Self::PerRecord
    }
}

/// Default batch size (record count) for [`WalSyncPolicy::Group`].
pub const DEFAULT_GROUP_MAX_RECORDS: usize = 1024;

/// Default batch size (bytes) for [`WalSyncPolicy::Group`]: 1 MiB.
pub const DEFAULT_GROUP_MAX_BYTES: usize = 1024 * 1024;

impl WalSyncPolicy {
    /// A [`WalSyncPolicy::Group`] policy using the default batch thresholds
    /// ([`DEFAULT_GROUP_MAX_RECORDS`] records / [`DEFAULT_GROUP_MAX_BYTES`]
    /// bytes, whichever is reached first) and **no** periodic flush timer.
    pub fn group_with_defaults() -> Self {
        Self::Group {
            max_records: DEFAULT_GROUP_MAX_RECORDS,
            max_bytes: DEFAULT_GROUP_MAX_BYTES,
            max_interval: None,
        }
    }

    /// A [`WalSyncPolicy::Group`] policy using the default batch thresholds plus
    /// a periodic flush `interval`, so a trailing partial batch is forced
    /// durable at least every `interval` even under a low ingest rate.
    ///
    /// The timer is honored on native targets only; on `wasm32` the interval is
    /// ignored (see [`WalSyncPolicy::Group::max_interval`]).
    ///
    /// # Arguments
    ///
    /// * `interval` - Maximum time a partial batch may remain unsynced.
    ///   `Duration::ZERO` starts no timer and syncs every append instead.
    pub fn group_with_interval(interval: Duration) -> Self {
        Self::Group {
            max_records: DEFAULT_GROUP_MAX_RECORDS,
            max_bytes: DEFAULT_GROUP_MAX_BYTES,
            max_interval: Some(interval),
        }
    }

    /// The periodic flush interval for this policy, if any.
    ///
    /// Returns the `max_interval` of a [`WalSyncPolicy::Group`], or `None` for
    /// [`WalSyncPolicy::PerRecord`] or a `Group` without a timer. A zero
    /// `max_interval` also reports `None`: it syncs every append instead of
    /// running a timer (Issue #1504).
    pub fn flush_interval(&self) -> Option<Duration> {
        match self {
            Self::Group { max_interval, .. } => max_interval.filter(|d| !d.is_zero()),
            Self::PerRecord => None,
        }
    }
}

/// Magic bytes at the start of a CRC-framed (v2 and later) WAL file.
const WAL_MAGIC: &[u8; 4] = b"LWAL";

/// Current WAL file-format version, the only one written: every append, and
/// the header of a fresh, truncated or rewritten file. v4 keeps v3's CRC
/// framing and rkyv payload, with one record per mutation (Issue #1522).
const WAL_VERSION: u8 = 4;

/// v3 file-format version: CRC framing with an rkyv payload of the
/// [`v3`] records (#822). Still read; never written.
const WAL_VERSION_V3: u8 = 3;

/// v2 file-format version: CRC framing with a JSON payload of the [`v3`]
/// records (#815). Still read; never written.
const WAL_VERSION_V2: u8 = 2;

/// Length of the file header: 4-byte [`WAL_MAGIC`] + 1-byte version.
const WAL_HEADER_LEN: u64 = 5;

/// On-disk framing of a WAL file, detected once from its header.
///
/// Only [`WalFormat::V4`] is written. A file in an older framing that
/// survives an upgrade is read as it is, and rewritten in v4 before the
/// first append to it (Issue #1522), so the formats are never mixed within a
/// file.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum WalFormat {
    /// Pre-#542 frames: `[u32 len][json payload]`, no per-record checksum.
    Legacy,
    /// v2 frames (#815): `[u32 len][u32 crc32][json payload]`, CRC over
    /// `len || payload`.
    V2,
    /// v3 frames (#822): `[u32 len][u32 crc32][rkyv payload]`, same CRC framing
    /// as v2 but a compact binary payload.
    V3,
    /// v4 frames (#1522): v3's framing, with a payload of the current
    /// [`LogRecord`], one per mutation.
    V4,
    /// A header with [`WAL_MAGIC`] and a version this build does not know,
    /// which a newer build wrote (Issue #1507). Neither read nor written.
    Unknown(u8),
}

impl WalFormat {
    /// Whether this framing carries a per-record CRC-32 (all but the
    /// pre-#542 legacy framing do).
    fn has_crc(self) -> bool {
        !matches!(self, WalFormat::Legacy)
    }

    /// The length of the file header in front of the records: 0 for the
    /// pre-#542 legacy framing, which has none.
    fn header_len(self) -> u64 {
        match self {
            WalFormat::Legacy => 0,
            _ => WAL_HEADER_LEN,
        }
    }
}

/// The open WAL append handle, always on a [`WalFormat::V4`] file.
#[derive(Debug)]
struct WalWriterState {
    out: Box<dyn crate::storage::StorageOutput>,
    /// Whether bytes have been appended since the last sync began. Set by
    /// [`DocumentLog::append_record_bytes`] and cleared by
    /// [`DocumentLog::sync_locked`]; it lets a sync with nothing to write skip
    /// the fsync, as at a commit after writes that were each made durable.
    dirty: bool,
    /// Number of records appended since the last sync began. Drives the
    /// [`WalSyncPolicy::Group`] record-count threshold.
    unsynced_records: usize,
    /// Number of bytes appended since the last sync began (framed length,
    /// including the CRC). Drives the [`WalSyncPolicy::Group`] byte threshold.
    unsynced_bytes: usize,
    /// Test-only: number of syncs begun on this writer.
    /// Lets tests assert fsync amortization exactly (e.g. the batch-ingest
    /// path syncing once per batch instead of once per record).
    #[cfg(test)]
    sync_count: usize,
}

impl WalWriterState {
    /// A clean state for `out`, a handle on a v4 file.
    fn new(out: Box<dyn crate::storage::StorageOutput>) -> Self {
        Self {
            out,
            dirty: false,
            unsynced_records: 0,
            unsynced_bytes: 0,
            #[cfg(test)]
            sync_count: 0,
        }
    }

    /// Note that a sync covers everything appended so far.
    fn begin_sync(&mut self) {
        self.dirty = false;
        self.unsynced_records = 0;
        self.unsynced_bytes = 0;
        #[cfg(test)]
        {
            self.sync_count += 1;
        }
    }
}

/// Holds [`DocumentLog::sync_lock`], and wakes the writes that wait for it
/// once it is released (Issue #2062).
struct SyncGuard<'a> {
    /// `Some` until the drop.
    lock: Option<MutexGuard<'a, ()>>,
    released: &'a Notify,
}

impl Drop for SyncGuard<'_> {
    fn drop(&mut self) {
        // Released first: a write that is woken tries to take it.
        drop(self.lock.take());
        self.released.notify_waiters();
    }
}

/// Reads the records of a WAL file one at a time, up to the first one that is
/// incomplete or does not verify.
///
/// Only the record being read is in memory, so a WAL larger than memory can
/// be read (Issue #630). Opened by [`DocumentLog::open_wal`] and read through
/// [`DocumentLog::next_record`].
#[derive(Debug)]
struct WalReader {
    input: Box<dyn StorageInput>,
    format: WalFormat,
    /// The size of the file.
    size: u64,
    /// How many bytes were read.
    position: u64,
    /// Where the last complete record ends, or the header without one, or 0
    /// without a complete header.
    valid_len: u64,
    /// How many complete records were read.
    records: usize,
    /// Set at the end of the file, and at the first bad record: reading stops
    /// there (never skip-and-continue), so a later intact-looking record can
    /// never resurrect an op whose predecessors were dropped.
    ended: bool,
}

impl WalReader {
    /// A reader at the first record of `input`, a WAL file of `size` bytes in
    /// `format`.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the file header fails.
    fn new(mut input: Box<dyn StorageInput>, size: u64, format: WalFormat) -> Result<Self> {
        let position = format.header_len();
        if position > 0 {
            let mut header = [0u8; WAL_HEADER_LEN as usize];
            input.read_exact(&mut header)?;
        }
        Ok(Self {
            input,
            format,
            size,
            position,
            valid_len: position,
            records: 0,
            ended: false,
        })
    }

    /// The next record, or `None` at the end of the file and from the first
    /// bad record on.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the file fails.
    fn next(&mut self) -> Result<Option<LogRecord>> {
        if self.ended {
            return Ok(None);
        }
        let record = self.read_frame()?;
        match &record {
            Some(_) => {
                self.valid_len = self.position;
                self.records += 1;
            }
            None => self.ended = true,
        }
        Ok(record)
    }

    /// Reads one frame, or returns `None` when none is left or it is bad.
    fn read_frame(&mut self) -> Result<Option<LogRecord>> {
        if self.position + 4 > self.size {
            return Ok(None);
        }
        let mut len_bytes = [0u8; 4];
        self.input.read_exact(&mut len_bytes)?;
        let len = u32::from_le_bytes(len_bytes) as u64;
        self.position += 4;

        // v2 and later frames carry a CRC-32 (over `len || payload`) after
        // the length; legacy frames do not.
        let crc_expected = if self.format.has_crc() {
            if self.position + 4 > self.size {
                return Ok(None);
            }
            let mut crc_bytes = [0u8; 4];
            self.input.read_exact(&mut crc_bytes)?;
            self.position += 4;
            Some(u32::from_le_bytes(crc_bytes))
        } else {
            None
        };

        if self.position + len > self.size {
            return Ok(None);
        }

        // Aligned for rkyv, whatever the allocator aligns (Issue #1977).
        let buffer = read_aligned(&mut self.input, len as usize)?;
        self.position += len;

        // Verify the CRC before trusting the body: a mismatch means a torn
        // or bit-rotted record and is treated exactly like a short read —
        // stop at the valid prefix (Issue #542, Phase 1).
        if let Some(expected) = crc_expected {
            let mut hasher = crc32fast::Hasher::new();
            hasher.update(&len_bytes);
            hasher.update(&buffer);
            if hasher.finalize() != expected {
                ::log::warn!(
                    "WAL recovery: CRC mismatch at byte offset {} ({len} body bytes); \
                     recovered {} valid record(s) before it",
                    self.position - len,
                    self.records
                );
                return Ok(None);
            }
        }

        // A trailing record with an intact length prefix but a corrupt or
        // partially written body indicates a torn write (e.g. a crash
        // mid-append). Stop at the last valid record and recover the durable
        // prefix instead of aborting recovery — this mirrors the short reads
        // above and lets the engine open (Issue #542, Phase 0).
        match DocumentLog::decode_payload(&buffer, self.format) {
            Ok(record) => Ok(Some(record)),
            Err(e) => {
                ::log::warn!(
                    "WAL recovery: dropping corrupt trailing record at byte offset {} \
                     ({len} body bytes): {e}; recovered {} valid record(s) before it",
                    self.position - len,
                    self.records
                );
                Ok(None)
            }
        }
    }
}

/// The records of the WAL, for an open to apply one at a time (Issue #630):
/// see [`DocumentLog::replay`].
#[derive(Debug)]
#[must_use = "`finish` cuts an incomplete record off the end of the WAL"]
pub(crate) struct WalReplay<'a> {
    log: &'a DocumentLog,
    /// `None` when there is no WAL file.
    reader: Option<WalReader>,
}

impl WalReplay<'_> {
    /// The next record, or `None` after the last complete one.
    ///
    /// Raises the log's counters above the record's sequence number and
    /// document id.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the WAL fails.
    pub(crate) fn next_record(&mut self) -> Result<Option<LogRecord>> {
        match &mut self.reader {
            Some(reader) => self.log.next_record(reader),
            None => Ok(None),
        }
    }

    /// Ends the replay: cuts the WAL back to the end of its last complete
    /// record, as [`DocumentLog::read_all`] does.
    ///
    /// Called once [`Self::next_record`] returned `None`, and before the
    /// first append and the commit that ends the recovery, which replace or
    /// extend the file.
    ///
    /// # Errors
    ///
    /// Returns an error if cutting the WAL back fails.
    pub(crate) fn finish(self) -> Result<()> {
        let writer_guard = self.log.wal_writer.lock();
        self.log.end_read(&writer_guard, self.reader)
    }
}

/// Whether `name` is a temporary file of a replacement of the WAL at
/// `wal_path` (Issue #1588): `<wal_path>_<n>.tmp`, with `n` one or more
/// ASCII digits, the name `FileStorage` and `MemoryStorage` give to
/// `create_temp_output(wal_path)`.
///
/// # Arguments
///
/// * `wal_path` - The WAL's path, relative to the storage root.
/// * `name` - A file name, relative to the same root.
fn is_wal_temp_file(wal_path: &str, name: &str) -> bool {
    name.strip_prefix(wal_path)
        .and_then(|rest| rest.strip_prefix('_'))
        .and_then(|rest| rest.strip_suffix(".tmp"))
        .is_some_and(|number| !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()))
}

/// Unified document log providing WAL, doc_id generation, and document storage.
///
/// This component replaces the separate `WalManager` and `UnifiedDocumentStore`,
/// combining:
/// - **WAL**: durable append-only log for crash recovery
/// - **doc_id generation**: monotonically increasing document IDs
/// - **Document storage**: segmented files for stored-field retrieval
///
/// # Thread safety
///
/// WAL writes are serialized through an internal [`Mutex`], and its syncs
/// through another, so that a sync does not keep others from writing.
/// Document store access uses [`parking_lot::RwLock`] for concurrent reads.
/// The `next_doc_id` and `next_seq` counters use [`AtomicU64`] for lock-free reads.
#[derive(Debug)]
pub struct DocumentLog {
    wal_storage: Arc<dyn Storage>,
    wal_path: String,
    next_doc_id: AtomicU64,
    wal_writer: Mutex<Option<WalWriterState>>,
    next_seq: AtomicU64,
    doc_store: RwLock<UnifiedDocumentStore>,
    /// Durability policy controlling when appends are fsync'd. Defaults to
    /// [`WalSyncPolicy::PerRecord`]; [`WalSyncPolicy::Group`] defers the fsync to
    /// amortize it over a batch.
    sync_policy: WalSyncPolicy,
    /// Held while the WAL is synced, and while a commit replaces its file, so
    /// that syncs run one after the other (Issue #2062). Two syncs at once
    /// would not do: Linux reports that a file could not be written to only
    /// one of them, and the other would take the records for durable. Taken
    /// before [`Self::wal_writer`], never while holding it, through
    /// [`Self::lock_syncs`] or [`Self::wait_durable`].
    sync_lock: Mutex<()>,
    /// Notified each time [`Self::sync_lock`] is released, for the writes that
    /// wait in [`Self::wait_durable`].
    sync_released: Notify,
    /// The sequence number up to which every record is durable, in the WAL or,
    /// once a commit truncated them, in the stores (Issue #2062). Raised only
    /// under [`Self::sync_lock`].
    durable_seq: AtomicU64,
    /// Why a sync of the WAL failed, once one did (Issue #2062). What the file
    /// holds after its last durable record is unknown then, and stays so even
    /// if a later sync succeeds: Linux can drop what it could not write and
    /// report that only once. So nothing after [`Self::durable_seq`] is taken
    /// for durable any more, and nothing more is appended, until the log is
    /// opened again. Set under [`Self::sync_lock`].
    sync_failed: OnceLock<String>,
    /// Set when writing an appended record to the WAL file failed partway
    /// (Issue #1492). The file may then end in a partial frame, and
    /// [`Self::read_all`] stops at the first bad record, so a record
    /// appended after it would be lost on the next open although its append
    /// returned `Ok`. Once set, every append fails, until the log is opened
    /// again (its [`Self::read_all`] cuts the partial frame off, Issue
    /// #1503). Set under the WAL writer lock, so no append can slip in
    /// between the failure and the flag.
    torn: AtomicBool,
    /// Whether the name of the WAL file is known to survive a crash: the
    /// storage was synced since the file was last created or replaced
    /// (Issue #1566). Creating the file, or renaming another over it,
    /// changes only its directory, which fsyncing the file does not make
    /// durable. Until a storage sync succeeds, a crash can take the file
    /// away again, or bring back the one it replaced, with every record
    /// appended to it since. [`Self::ensure_writer`] therefore syncs the
    /// storage before it opens an append handle while this is unset, and
    /// fails if that sync fails, so that no append is acknowledged on such
    /// a file.
    ///
    /// A new log starts unset, since it cannot tell whether an earlier one
    /// left a rename whose sync failed, or a file it created. This assumes
    /// that a later successful sync makes an earlier rename durable too, as
    /// on ext4 and xfs, where a failed metadata commit aborts the journal and
    /// every later sync fails as well. Read and written under the WAL writer
    /// lock, like [`Self::torn`].
    wal_name_synced: AtomicBool,
    /// The liveness snapshots commits offered for the document store's
    /// merges to drop dead documents with (Issue #1798), by ascending
    /// [`LivenessCandidate::last_seq`]; see [`Self::offer_liveness`].
    liveness: Mutex<Vec<LivenessCandidate>>,
}

/// How many liveness snapshots [`DocumentLog`] keeps waiting for the
/// mutations they may show in flight to finish (Issue #1798). Commits that
/// overlap offer several at once; when they are all newer than what any
/// commit can use, the oldest goes.
const MAX_LIVENESS_CANDIDATES: usize = 4;

/// A liveness snapshot a commit offered (Issue #1798): what a merge may drop
/// once every mutation it may show has finished.
#[derive(Debug)]
struct LivenessCandidate {
    /// What a merge drops with the snapshot.
    rule: DropRule,
    /// The last sequence number the log had assigned when the snapshot was
    /// taken: every mutation whose deletions it shows has a number at or
    /// below this.
    last_seq: SeqNumber,
}

impl DocumentLog {
    /// Create a new document log with WAL and document storage.
    ///
    /// The internal `next_doc_id` counter starts at **1** and is **not**
    /// automatically recovered from any existing WAL file or document store.
    /// Callers must invoke [`read_all`](Self::read_all) after construction to
    /// replay the WAL and synchronize both the `next_doc_id` and `next_seq`
    /// counters with the persisted state. Failing to do so may cause
    /// duplicate document IDs. `read_all` only raises `next_seq` above the
    /// records it finds, so a caller whose stores keep WAL checkpoints must
    /// also call [`advance_seq_past`](Self::advance_seq_past) with the
    /// highest of them. `read_all` also cuts a partially written record off
    /// the end of the WAL, so it must run before the first append.
    ///
    /// Equivalent to [`with_sync_policy`](Self::with_sync_policy) with the
    /// default [`WalSyncPolicy::PerRecord`], where every append is fsync'd before
    /// returning.
    ///
    /// # Arguments
    ///
    /// * `wal_storage` - Storage backend for the WAL file.
    /// * `wal_path` - Path (relative to the storage root) of the WAL file.
    /// * `doc_store_storage` - Storage backend for the document store.
    ///
    /// # Errors
    ///
    /// Returns an error if the document store cannot be opened.
    pub fn new(
        wal_storage: Arc<dyn Storage>,
        wal_path: &str,
        doc_store_storage: Arc<dyn Storage>,
    ) -> Result<Self> {
        Self::with_sync_policy(
            wal_storage,
            wal_path,
            doc_store_storage,
            WalSyncPolicy::PerRecord,
        )
    }

    /// Create a new document log with WAL and document storage under an explicit
    /// [`WalSyncPolicy`].
    ///
    /// The internal `next_doc_id` counter starts at **1** and is **not**
    /// automatically recovered from any existing WAL file or document store.
    /// Callers must invoke [`read_all`](Self::read_all) after construction to
    /// replay the WAL and synchronize both the `next_doc_id` and `next_seq`
    /// counters with the persisted state. Failing to do so may cause
    /// duplicate document IDs. `read_all` only raises `next_seq` above the
    /// records it finds, so a caller whose stores keep WAL checkpoints must
    /// also call [`advance_seq_past`](Self::advance_seq_past) with the
    /// highest of them. `read_all` also cuts a partially written record off
    /// the end of the WAL, so it must run before the first append.
    ///
    /// # Arguments
    ///
    /// * `wal_storage` - Storage backend for the WAL file.
    /// * `wal_path` - Path (relative to the storage root) of the WAL file.
    /// * `doc_store_storage` - Storage backend for the document store.
    /// * `sync_policy` - When to fsync WAL appends. [`WalSyncPolicy::PerRecord`]
    ///   syncs each append; [`WalSyncPolicy::Group`] defers and batches the
    ///   fsync.
    ///
    /// # Errors
    ///
    /// Returns an error if the document store cannot be opened.
    pub fn with_sync_policy(
        wal_storage: Arc<dyn Storage>,
        wal_path: &str,
        doc_store_storage: Arc<dyn Storage>,
        sync_policy: WalSyncPolicy,
    ) -> Result<Self> {
        let doc_store = UnifiedDocumentStore::open(doc_store_storage)?;
        Ok(Self {
            wal_storage,
            wal_path: wal_path.to_string(),
            next_doc_id: AtomicU64::new(1),
            wal_writer: Mutex::new(None),
            next_seq: AtomicU64::new(1),
            doc_store: RwLock::new(doc_store),
            sync_policy,
            sync_lock: Mutex::new(()),
            sync_released: Notify::new(),
            durable_seq: AtomicU64::new(0),
            sync_failed: OnceLock::new(),
            torn: AtomicBool::new(false),
            wal_name_synced: AtomicBool::new(false),
            liveness: Mutex::new(Vec::new()),
        })
    }

    /// Detect the framing of an existing (non-empty) WAL file from its header.
    ///
    /// Reads the 5-byte header and classifies the file: the [`WAL_MAGIC`] magic
    /// followed by version `4`, `3` or `2` is [`WalFormat::V4`],
    /// [`WalFormat::V3`] or [`WalFormat::V2`], followed by any other version
    /// [`WalFormat::Unknown`], and anything without the magic is the pre-#542
    /// [`WalFormat::Legacy`] framing.
    ///
    /// # Arguments
    ///
    /// * `existing_size` - Size in bytes of the file to classify.
    fn detect_existing_format(&self, existing_size: u64) -> Result<WalFormat> {
        if existing_size < WAL_HEADER_LEN {
            return Ok(WalFormat::Legacy);
        }
        let mut header = [0u8; WAL_HEADER_LEN as usize];
        let mut input = self.wal_storage.open_input(&self.wal_path)?;
        if input.read_exact(&mut header).is_err() || &header[0..4] != WAL_MAGIC {
            return Ok(WalFormat::Legacy);
        }
        Ok(match header[4] {
            WAL_VERSION => WalFormat::V4,
            WAL_VERSION_V3 => WalFormat::V3,
            WAL_VERSION_V2 => WalFormat::V2,
            version => WalFormat::Unknown(version),
        })
    }

    /// The error for a WAL whose header names `version`, a version this
    /// build does not know (Issue #1507).
    fn unknown_version_error(&self, version: u8) -> crate::error::LaurusError {
        crate::error::LaurusError::IncompatibleFormat(format!(
            "WAL '{}' has format version {version}, which this build does not know: a newer \
             build wrote it, so open the index with that build",
            self.wal_path
        ))
    }

    /// Open or create the WAL file for appending, in [`WalFormat::V4`].
    ///
    /// Operates on an already-held writer guard so a caller can ensure the
    /// writer and append within a single critical section. A fresh or
    /// truncated (empty) file is initialized by writing the 5-byte header. A
    /// file in an older framing is first rewritten in v4 with the records it
    /// holds (Issue #1522), before the append handle is opened: a handle
    /// opened on the file it replaces would write to the replaced file. A
    /// file of a version this build does not know is refused (Issue #1507);
    /// [`Self::read_all`] already refuses it on open.
    ///
    /// Only the append paths call this, before they assign an id and a
    /// sequence number, so it is also where an append is refused once an
    /// earlier one left a partial frame (see [`Self::torn`]) or a sync failed
    /// (see [`Self::sync_failed`]), and where it waits for the WAL file's
    /// name to be durable: while [`Self::wal_name_synced`] is unset, as on
    /// the first append of this log and after a sync of a rename failed, it
    /// syncs the storage before the handle opens.
    ///
    /// # Errors
    ///
    /// Returns an error if the WAL may end in a partial frame, if a sync of
    /// it failed, or if it has an unknown version or cannot be read,
    /// rewritten, opened or synced.
    fn ensure_writer(&self, writer_guard: &mut Option<WalWriterState>) -> Result<()> {
        if self.torn.load(Ordering::Acquire) {
            return Err(crate::error::LaurusError::storage(format!(
                "WAL '{}' may end in a partially written record, so nothing more can be \
                 appended to it until it is opened again",
                self.wal_path
            )));
        }
        self.check_syncs()?;
        if writer_guard.is_some() {
            return Ok(());
        }

        // Inspect the existing file (if any) before opening the append handle.
        // One that cannot be checked is an error, rather than a WAL to start
        // with a fresh header (Issue #1907).
        let existing_size = if self.wal_storage.try_file_exists(&self.wal_path)? {
            self.wal_storage.open_input(&self.wal_path)?.size()?
        } else {
            0
        };
        let fresh = existing_size == 0;
        if !fresh {
            match self.detect_existing_format(existing_size)? {
                WalFormat::V4 => {}
                WalFormat::Unknown(version) => return Err(self.unknown_version_error(version)),
                WalFormat::Legacy | WalFormat::V2 | WalFormat::V3 => {
                    self.rewrite_wal(|_| true)?;
                }
            }
        }

        let mut out = self.wal_storage.create_output_append(&self.wal_path)?;
        // Until a storage sync succeeds after the file was created or
        // replaced, by this log or an earlier one, a crash can undo that and
        // lose every record appended to the file (Issue #1566). On a
        // failure, `out` is dropped with nothing written.
        if !self.wal_name_synced.load(Ordering::Acquire) {
            self.sync_wal_storage()?;
        }
        if fresh {
            out.write_all(WAL_MAGIC)?;
            out.write_all(&[WAL_VERSION])?;
        }
        *writer_guard = Some(WalWriterState::new(out));
        Ok(())
    }

    // ── WAL operations ──────────────────────────────────────────────

    /// Append an upsert entry that replaces nothing, as for an add.
    ///
    /// Equivalent to [`Self::append_put`] with no versions to replace.
    ///
    /// Returns `(doc_id, seq_number)`.
    pub fn append(&self, external_id: &str, doc: &Document) -> Result<(u64, SeqNumber)> {
        self.append_put(external_id, doc, &[])
    }

    /// Append an upsert entry that replaces the documents `replaces`, a
    /// put's previous versions, in one record (Issue #1522).
    ///
    /// Atomically assigns a new doc_id and sequence number, then writes the
    /// entry to the log file. Whether it is durable when this returns depends
    /// on the configured [`WalSyncPolicy`]: always under
    /// [`WalSyncPolicy::PerRecord`], or only when the batch threshold is reached
    /// under [`WalSyncPolicy::Group`].
    ///
    /// Takes `doc` and `replaces` by reference and serializes them borrowed
    /// (Issue #1416): a caller that still needs `doc` after this call (the
    /// engine's put path does, for the lexical store and stored-field
    /// filtering) no longer has to clone it just to hand the WAL a copy to
    /// own and drop.
    ///
    /// # Arguments
    ///
    /// * `external_id` - The document's external id.
    /// * `doc` - The document.
    /// * `replaces` - The internal ids of `external_id`'s versions the
    ///   document replaces, which the replay deletes with it.
    ///
    /// # Returns
    ///
    /// `(doc_id, seq_number)`.
    ///
    /// # Errors
    ///
    /// Returns an error if the WAL cannot be opened for appending (see
    /// `Self::ensure_writer`, which can sync the storage first), or
    /// encoding, writing or syncing the record fails.
    pub fn append_put(
        &self,
        external_id: &str,
        doc: &Document,
        replaces: &[u64],
    ) -> Result<(u64, SeqNumber)> {
        let (doc_id, seq) = self.record_put(external_id, doc, replaces)?;
        self.ensure_durable(seq)?;
        Ok((doc_id, seq))
    }

    /// [`Self::append_put`] that leaves a record of
    /// [`WalSyncPolicy::PerRecord`] for the caller to make durable, with
    /// [`Self::ensure_durable`], before it acknowledges the write (Issue
    /// #2062): the engine does so once it has applied the write and released
    /// its locks. [`WalSyncPolicy::Group`]'s thresholds apply here.
    pub(crate) fn record_put(
        &self,
        external_id: &str,
        doc: &Document,
        replaces: &[u64],
    ) -> Result<(u64, SeqNumber)> {
        // Single critical section: ensure the writer, allocate ids, and write
        // under one lock so the on-disk record order matches id/seq allocation.
        let mut writer_guard = self.wal_writer.lock();
        self.ensure_writer(&mut writer_guard)?;

        let doc_id = self.next_doc_id.fetch_add(1, Ordering::SeqCst);
        let seq = self.next_seq.fetch_add(1, Ordering::SeqCst);

        let record = LogRecordRef {
            seq,
            entry: LogEntryRef::Upsert {
                doc_id,
                external_id: external_id.to_string(),
                document: doc,
                replaces,
            },
        };

        Self::append_record_bytes(&mut writer_guard, &record, Some(&self.torn))?;
        self.sync_group_if_due(writer_guard, seq)?;

        Ok((doc_id, seq))
    }

    /// Append a delete entry for the documents `doc_ids` of `external_id`,
    /// in one record (Issue #1522).
    ///
    /// As with [`Self::append_put`], when it becomes durable follows the
    /// configured [`WalSyncPolicy`].
    ///
    /// # Arguments
    ///
    /// * `doc_ids` - The internal ids to delete.
    /// * `external_id` - Their external id.
    ///
    /// # Returns
    ///
    /// The assigned sequence number.
    ///
    /// # Errors
    ///
    /// As for [`Self::append_put`].
    pub fn append_delete(&self, doc_ids: &[u64], external_id: &str) -> Result<SeqNumber> {
        let seq = self.record_delete(doc_ids, external_id)?;
        self.ensure_durable(seq)?;
        Ok(seq)
    }

    /// [`Self::append_delete`] that leaves it to the caller to make the
    /// record durable, as [`Self::record_put`] does.
    pub(crate) fn record_delete(&self, doc_ids: &[u64], external_id: &str) -> Result<SeqNumber> {
        let mut writer_guard = self.wal_writer.lock();
        self.ensure_writer(&mut writer_guard)?;

        let seq = self.next_seq.fetch_add(1, Ordering::SeqCst);

        let record = LogRecordRef {
            seq,
            entry: LogEntryRef::Delete {
                doc_ids,
                external_id: external_id.to_string(),
            },
        };

        Self::append_record_bytes(&mut writer_guard, &record, Some(&self.torn))?;
        self.sync_group_if_due(writer_guard, seq)?;

        Ok(seq)
    }

    /// Encode a record's v4 payload: a compact rkyv binary record. The bytes
    /// returned here are the *payload* only — the length prefix and the CRC
    /// are added by [`Self::append_record_bytes`].
    ///
    /// # Arguments
    ///
    /// * `record` - The log record to encode.
    ///
    /// # Errors
    ///
    /// Returns a [`LaurusError::SerializationError`](crate::error::LaurusError::SerializationError)
    /// if rkyv encoding fails.
    fn encode_payload<T: WalEncodable>(record: &T) -> Result<Vec<u8>> {
        rkyv::to_bytes::<rkyv::rancor::Error>(record)
            .map(|bytes| bytes.to_vec())
            .map_err(|e| {
                crate::error::LaurusError::SerializationError(format!(
                    "WAL rkyv encode failed: {e}"
                ))
            })
    }

    /// Decode a record's payload according to the file's framing.
    ///
    /// v4 reads the current [`LogRecord`] (validated by `rkyv`/`bytecheck`),
    /// v3 an rkyv archive of the [`v3`] record, and v2 and legacy its JSON.
    /// A [`v3`] record is converted into the current one.
    ///
    /// # Arguments
    ///
    /// * `buffer` - The payload bytes (length prefix and CRC already stripped),
    ///   in a buffer aligned as rkyv requires, which a `Vec<u8>` is not
    ///   guaranteed to be (Issue #1977).
    /// * `format` - The framing of the file being read.
    ///
    /// # Errors
    ///
    /// Returns an error if the bytes do not decode under `format`; the caller
    /// ([`WalReader::next`]) treats this as a torn trailing record and stops at
    /// the last valid record. [`WalFormat::Unknown`] decodes nothing.
    fn decode_payload(buffer: &AlignedVec, format: WalFormat) -> Result<LogRecord> {
        let rkyv_error = |e: rkyv::rancor::Error| {
            crate::error::LaurusError::SerializationError(format!("WAL rkyv decode failed: {e}"))
        };
        match format {
            WalFormat::V4 => {
                rkyv::from_bytes::<LogRecord, rkyv::rancor::Error>(buffer).map_err(rkyv_error)
            }
            WalFormat::V3 => rkyv::from_bytes::<v3::LogRecord, rkyv::rancor::Error>(buffer)
                .map(LogRecord::from)
                .map_err(rkyv_error),
            WalFormat::V2 | WalFormat::Legacy => {
                Ok(serde_json::from_slice::<v3::LogRecord>(buffer)?.into())
            }
            WalFormat::Unknown(version) => Err(crate::error::LaurusError::SerializationError(
                format!("WAL format version {version} is unknown"),
            )),
        }
    }

    /// Encode and append a record's framed bytes to the WAL buffer **without**
    /// fsyncing.
    ///
    /// Emits a v4 frame, `[u32 len][u32 crc32][payload]` (CRC over `len ||
    /// payload`). Durability is the caller's responsibility via
    /// [`Self::ensure_durable`] — this split lets one fsync serve many appended
    /// records (#542, #2062). A no-op if no writer is open.
    ///
    /// `torn`, when given, is set if writing the frame fails after it may
    /// have written part of it (see [`Self::torn`]); a failure to encode the
    /// record writes nothing and leaves it unset.
    fn append_record_bytes<T: WalEncodable>(
        state: &mut Option<WalWriterState>,
        record: &T,
        torn: Option<&AtomicBool>,
    ) -> Result<()> {
        let Some(state) = state.as_mut() else {
            return Ok(());
        };

        let bytes = Self::encode_payload(record)?;
        let len: u32 = bytes.len().try_into().map_err(|_| {
            crate::error::LaurusError::InvalidOperation(format!(
                "WAL record size {} exceeds u32::MAX",
                bytes.len()
            ))
        })?;
        let len_bytes = len.to_le_bytes();
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(&len_bytes);
        hasher.update(&bytes);
        let crc = hasher.finalize().to_le_bytes();

        // Frame size: length prefix + CRC + payload.
        let frame_len = len_bytes.len() + crc.len() + bytes.len();
        let written = (|| -> Result<()> {
            state.out.write_all(&len_bytes)?;
            state.out.write_all(&crc)?;
            state.out.write_all(&bytes)?;
            Ok(())
        })();
        if let Err(e) = written {
            if let Some(torn) = torn {
                torn.store(true, Ordering::Release);
            }
            return Err(e);
        }
        // Bytes are now buffered/written but not yet fsynced. Track how much
        // is pending so a Group policy can flush once its batch threshold is
        // reached.
        state.dirty = true;
        state.unsynced_records += 1;
        state.unsynced_bytes = state.unsynced_bytes.saturating_add(frame_len);

        Ok(())
    }

    /// The error of every sync and append once a sync of the WAL failed (see
    /// [`Self::sync_failed`]).
    fn check_syncs(&self) -> Result<()> {
        match self.sync_failed.get() {
            None => Ok(()),
            Some(reason) => Err(crate::error::LaurusError::storage(format!(
                "a sync of WAL '{}' failed, so what it holds is unknown and nothing more can be \
                 written to it until it is opened again: {reason}",
                self.wal_path
            ))),
        }
    }

    /// Take [`Self::sync_lock`], waiting for the sync that is running.
    fn lock_syncs(&self) -> SyncGuard<'_> {
        self.sync_guard(self.sync_lock.lock())
    }

    fn sync_guard<'a>(&'a self, lock: MutexGuard<'a, ()>) -> SyncGuard<'a> {
        SyncGuard {
            lock: Some(lock),
            released: &self.sync_released,
        }
    }

    fn is_durable(&self, seq: SeqNumber) -> bool {
        self.durable_seq.load(Ordering::Acquire) >= seq
    }

    /// Make every record up to `seq` durable, or do nothing if they are.
    ///
    /// Waits for the sync that is running, if any: one that began before the
    /// record `seq` was appended does not cover it. Then either another call
    /// that waited as well has synced it, or this one syncs everything
    /// appended so far, for itself and all that wait with it.
    ///
    /// # Errors
    ///
    /// Returns an error if the sync that was to cover `seq` failed, whichever
    /// call ran it, or an earlier one (see [`Self::sync_failed`]).
    fn sync_through(&self, seq: SeqNumber) -> Result<()> {
        if self.is_durable(seq) {
            return Ok(());
        }
        self.sync_through_locked(seq, self.lock_syncs())
    }

    /// [`Self::sync_through`] once no other sync is running.
    fn sync_through_locked(&self, seq: SeqNumber, _syncs: SyncGuard<'_>) -> Result<()> {
        if self.is_durable(seq) {
            return Ok(());
        }
        let mut writer_guard = self.wal_writer.lock();
        if let Some((pending, through)) = self.sync_locked(&mut writer_guard)? {
            drop(writer_guard);
            self.finish_sync(pending, through)?;
        }
        Ok(())
    }

    /// Sync everything appended so far: in place, or, for an output that can
    /// sync on its own, by returning the rest of the sync, for
    /// [`Self::finish_sync`], and the sequence number it covers.
    ///
    /// The caller holds [`Self::sync_lock`] until the sync has finished, so
    /// that no other sync is running, and a writer that is not `dirty` holds
    /// only durable records.
    ///
    /// # Errors
    ///
    /// Returns an error if a sync failed before, or if flushing or syncing
    /// the writer fails. The writer keeps what it could not flush, and the
    /// next call retries it.
    fn sync_locked(
        &self,
        state: &mut Option<WalWriterState>,
    ) -> Result<Option<(PendingSync, SeqNumber)>> {
        self.check_syncs()?;
        // Read under the writer's lock, before the sync begins: every number
        // assigned so far belongs to a record already written, or to one that
        // could not be encoded.
        let through = self.last_seq();
        if let Some(state) = state.as_mut()
            && state.dirty
        {
            if let Some(pending) = state.out.start_sync()? {
                state.begin_sync();
                return Ok(Some((pending, through)));
            }
            // Apart, to tell a flush that failed from a sync that did.
            state.out.flush()?;
            state.begin_sync();
            self.run_sync(|| state.out.flush_and_sync())?;
        }
        self.durable_seq.fetch_max(through, Ordering::Release);
        Ok(None)
    }

    /// Run the sync [`Self::sync_locked`] returned, and record that the WAL is
    /// durable up to `through`, or that it failed.
    ///
    /// # Errors
    ///
    /// Returns an error if the sync fails.
    fn finish_sync(&self, pending: PendingSync, through: SeqNumber) -> Result<()> {
        self.run_sync(|| pending.run())?;
        self.durable_seq.fetch_max(through, Ordering::Release);
        Ok(())
    }

    /// Run `sync`, and record in [`Self::sync_failed`] if it fails or panics.
    fn run_sync(&self, sync: impl FnOnce() -> Result<()>) -> Result<()> {
        /// Dropped by a panic of the sync only.
        struct Panicked<'a>(&'a OnceLock<String>);
        impl Drop for Panicked<'_> {
            fn drop(&mut self) {
                let _ = self.0.set("it panicked".to_string());
            }
        }
        let panicked = Panicked(&self.sync_failed);
        let synced = sync();
        std::mem::forget(panicked);
        synced.inspect_err(|error| {
            let _ = self.sync_failed.set(error.to_string());
        })
    }

    /// Whether a sync of the WAL failed, so that it takes no more records
    /// until the log is opened again (see [`Self::sync_failed`]).
    pub(crate) fn is_closed_by_a_failed_sync(&self) -> bool {
        self.sync_failed.get().is_some()
    }

    /// After an append of the record `seq`, release the writer, and sync if a
    /// threshold of [`WalSyncPolicy::Group`] is reached.
    ///
    /// # Errors
    ///
    /// Returns an error if the sync fails.
    fn sync_group_if_due(
        &self,
        writer_guard: MutexGuard<'_, Option<WalWriterState>>,
        seq: SeqNumber,
    ) -> Result<()> {
        let due = Self::batch_ready(&writer_guard, self.sync_policy);
        drop(writer_guard);
        if due { self.sync_through(seq) } else { Ok(()) }
    }

    /// Whether [`WalSyncPolicy::Group`]'s pending (unsynced) batch should be
    /// synced now.
    ///
    /// `true` once either batch threshold is met, or always under a zero
    /// `max_interval`, which allows no unsynced time (Issue #1504). `false`
    /// when no writer is open, and for [`WalSyncPolicy::PerRecord`], whose
    /// writes wait for their own record in [`Self::ensure_durable`].
    fn batch_ready(state: &Option<WalWriterState>, policy: WalSyncPolicy) -> bool {
        match policy {
            WalSyncPolicy::PerRecord => false,
            WalSyncPolicy::Group {
                max_records,
                max_bytes,
                // A non-zero interval is a timer, driven by the engine rather
                // than the per-append path.
                max_interval,
            } => state.as_ref().is_some_and(|s| {
                max_interval.is_some_and(|d| d.is_zero())
                    || s.unsynced_records >= max_records.max(1)
                    || s.unsynced_bytes >= max_bytes.max(1)
            }),
        }
    }

    /// Force every record appended so far durable, under either policy.
    ///
    /// [`Engine::commit`](crate::engine::Engine::commit) calls it before any
    /// store materializes its state, so the WAL is never less durable than the
    /// committed lexical/vector indexes, and a batch of writes once at its
    /// end. Without an fsync if they all are durable already, as when each
    /// write made its own record durable or no writer is open (e.g. right
    /// after a [`Self::truncate`]).
    ///
    /// # Errors
    ///
    /// Returns an error if flushing or fsyncing the open WAL writer fails, or
    /// an earlier fsync did.
    pub fn flush_wal(&self) -> Result<()> {
        self.sync_through(self.last_seq())
    }

    /// Wait until the record `seq`, and all before it, are as durable as the
    /// [`WalSyncPolicy`] promises an acknowledged write to be.
    ///
    /// Under [`WalSyncPolicy::PerRecord`] that is after a sync that began once
    /// the record was written: this call runs it, or another one that covers
    /// the record as well did (Issue #2062). Under [`WalSyncPolicy::Group`]
    /// it is a no-op by design — that policy's bounded loss window applies to
    /// every write.
    ///
    /// # Arguments
    ///
    /// * `seq` - The sequence number an append returned.
    ///
    /// # Errors
    ///
    /// Returns an error if the sync fails, whichever call ran it. The record
    /// may then be lost, and the log takes no more of them until it is opened
    /// again.
    pub fn ensure_durable(&self, seq: SeqNumber) -> Result<()> {
        match self.sync_policy {
            WalSyncPolicy::PerRecord => self.sync_through(seq),
            WalSyncPolicy::Group { .. } => Ok(()),
        }
    }

    /// [`Self::flush_wal`] for the records up to `seq` alone, without blocking
    /// the thread while another call's sync runs: of all the writes that wait
    /// at the same time, only the one that syncs for them blocks its thread,
    /// so that the other tasks of an async runtime go on.
    ///
    /// Dropping the future leaves the records to the WAL's next sync.
    ///
    /// # Arguments
    ///
    /// * `seq` - The sequence number an append returned.
    ///
    /// # Errors
    ///
    /// As for [`Self::ensure_durable`].
    pub(crate) async fn wait_durable(&self, seq: SeqNumber) -> Result<()> {
        loop {
            if self.is_durable(seq) {
                return Ok(());
            }
            // Listens before it tries the lock: whoever holds it then has yet
            // to release it, and to notify.
            let released = self.sync_released.notified();
            tokio::pin!(released);
            released.as_mut().enable();
            if let Some(lock) = self.sync_lock.try_lock() {
                return self.sync_through_locked(seq, self.sync_guard(lock));
            }
            released.await;
        }
    }

    /// Whether a write may be acknowledged before its record is durable.
    pub(crate) fn acknowledges_before_durable(&self) -> bool {
        matches!(self.sync_policy, WalSyncPolicy::Group { .. })
    }

    /// [`Self::wait_durable`] for a single write about to be acknowledged: a
    /// no-op under [`WalSyncPolicy::Group`], as [`Self::ensure_durable`] is.
    pub(crate) async fn wait_acknowledgeable(&self, seq: SeqNumber) -> Result<()> {
        match self.sync_policy {
            WalSyncPolicy::PerRecord => self.wait_durable(seq).await,
            WalSyncPolicy::Group { .. } => Ok(()),
        }
    }

    /// Test-only: whether the open writer has appended-but-unsynced bytes.
    ///
    /// Lets tests observe that a deferred (group-commit) batch has been flushed
    /// — e.g. by the background flush timer — without exposing the writer
    /// internals outside the crate.
    #[cfg(test)]
    pub(crate) fn wal_is_dirty(&self) -> bool {
        self.wal_writer
            .lock()
            .as_ref()
            .is_some_and(|state| state.dirty)
    }

    /// Test-only: number of fsyncs performed by the currently open WAL writer.
    ///
    /// The counter belongs to the open [`WalWriterState`] and therefore resets
    /// when the writer is recreated (e.g. after [`Self::truncate`]). Used to
    /// assert fsync amortization exactly — e.g. that a deferred batch of N
    /// appends syncs once, not N times.
    #[cfg(test)]
    pub(crate) fn wal_sync_count(&self) -> usize {
        self.wal_writer
            .lock()
            .as_ref()
            .map_or(0, |state| state.sync_count)
    }

    /// Read all records from the WAL.
    ///
    /// Also updates internal counters (`next_seq`, `next_doc_id`) to be
    /// greater than the maximum values found in the log, and syncs
    /// `next_doc_id` with the committed document store segments. An empty
    /// or missing WAL leaves `next_seq` where it is: raising it above the
    /// stores' checkpoints is [`Self::advance_seq_past`]'s job.
    ///
    /// Reading stops at the first record that is incomplete or does not
    /// verify, as a crash partway through an append leaves it. The file is
    /// then cut back to the end of the last complete record (Issue #1503),
    /// so the next append follows that record: appended behind the bytes
    /// that stopped the reading, a record would be lost on the next open,
    /// since reading would stop before it again. The cut copies the bytes
    /// it keeps into a temporary file and renames it over the WAL. It is
    /// skipped while an append handle is open, since the handle would go on
    /// writing to the replaced file (under [`WalSyncPolicy::Group`] a
    /// buffered writer can leave part of a record in the file and the rest
    /// in its buffer). A file in an older framing keeps it; the first append
    /// rewrites it in v4 (see `Self::ensure_writer`).
    ///
    /// A WAL whose header names a version this build does not know was
    /// written by a newer build, whose records this build can neither read
    /// nor keep: appending to it, or a commit truncating it, would lose
    /// them. Reading it fails, and the file is left as it is, so the index
    /// does not open until the newer build opens it (Issue #1507).
    ///
    /// Before reading, it deletes the temporary files that an earlier
    /// replacement of the WAL (the cut, or a commit's rewrite) left, as a
    /// crash before its rename leaves one: files named `<wal_path>_<n>.tmp`
    /// with `n` a number (Issue #1588). This is best-effort: a failure to
    /// list or delete them is logged as a warning and does not fail the
    /// read. Another log writing to the same WAL meanwhile would lose its
    /// temporary file, so only one log may use a WAL at a time, as the
    /// engine's storage lock ensures.
    ///
    /// # Errors
    ///
    /// Returns an error if the WAL has a version this build does not know,
    /// or if reading the WAL, syncing it, or cutting it back, fails. A cut whose only
    /// failure is the storage sync after its rename leaves the cut file in
    /// place (see `Self::cut_wal`).
    pub fn read_all(&self) -> Result<Vec<LogRecord>> {
        // Held across the sweep, the read and the cut, so that no append
        // opens the file, and no replacement writes a temporary file, in
        // between.
        let writer_guard = self.wal_writer.lock();
        let mut reader = self.begin_read(&writer_guard)?;
        let mut records = Vec::new();
        if let Some(reader) = &mut reader {
            while let Some(record) = self.next_record(reader)? {
                records.push(record);
            }
        }
        self.end_read(&writer_guard, reader)?;
        Ok(records)
    }

    /// Start reading the WAL one record at a time, for an open to replay it
    /// (Issue #630).
    ///
    /// Does what [`Self::read_all`] does, without holding every record in
    /// memory: once the writers' buffers are bounded, an index can hold more
    /// uncommitted documents in its WAL than fit in memory, and must still
    /// open. The records are durable in the WAL before the first one is
    /// returned (Issue #2063). The caller reads them all, then calls
    /// [`WalReplay::finish`].
    ///
    /// The writer lock is not held between the records, as the caller awaits
    /// while it applies them: nothing may append to the WAL, or replace it,
    /// before the replay is finished. The engine replays before it is handed
    /// out, so nothing can.
    ///
    /// # Errors
    ///
    /// Returns an error if the WAL has a version this build does not know,
    /// or if reading or syncing it fails.
    pub(crate) fn replay(&self) -> Result<WalReplay<'_>> {
        let writer_guard = self.wal_writer.lock();
        let reader = self.begin_read(&writer_guard)?;
        Ok(WalReplay { log: self, reader })
    }

    /// The start of [`Self::read_all`] and [`Self::replay`]: delete leftover
    /// temporary files, make the records durable, and open the WAL.
    ///
    /// # Arguments
    ///
    /// * `writer` - The append handle, under the writer lock the caller holds.
    ///
    /// # Returns
    ///
    /// A reader at the first record, or `None` when there is no WAL file.
    ///
    /// # Errors
    ///
    /// The same as [`Self::replay`]'s.
    fn begin_read(&self, writer: &Option<WalWriterState>) -> Result<Option<WalReader>> {
        // Best-effort, like the sweep of vector segment files (Issue
        // #1532): a leftover costs only disk space, so it does not keep the
        // index from opening.
        if let Err(error) = self.sweep_temp_files() {
            ::log::warn!(
                "WAL '{}': could not delete every temporary file an earlier replacement \
                 left: {error}",
                self.wal_path
            );
        }
        if let Some((size, format)) = self.existing_wal()?
            && size > format.header_len()
            && writer.is_none()
        {
            // The records may be with the operating system only: the process
            // that wrote them ended, and this one reads them, before a sync
            // (Issue #2063). They are about to be applied and committed, and
            // what a commit persists must be durable in the WAL first.
            let mut wal = self.wal_storage.create_output_append(&self.wal_path)?;
            wal.flush_and_sync()?;
            wal.close()?;
        }
        self.open_wal()
    }

    /// The end of [`Self::read_all`] and [`WalReplay::finish`]: cut the WAL
    /// back to the end of its last complete record when `reader` stopped
    /// before the end of the file, unless an append handle is open.
    ///
    /// # Arguments
    ///
    /// * `writer` - The append handle, under the writer lock the caller holds.
    /// * `reader` - The reader [`Self::begin_read`] returned, read to its end.
    ///
    /// # Errors
    ///
    /// Returns an error if cutting the WAL fails.
    fn end_read(&self, writer: &Option<WalWriterState>, reader: Option<WalReader>) -> Result<()> {
        // Dropped before the cut: on Windows, a mapping of the file that is
        // still open (an mmap `FileStorage` input) fails its rename.
        let Some((valid_len, size)) = reader.map(|reader| (reader.valid_len, reader.size)) else {
            return Ok(());
        };
        if valid_len < size && writer.is_none() {
            ::log::warn!(
                "WAL recovery: cutting '{}' back to {valid_len} bytes, the end of its last \
                 complete record",
                self.wal_path
            );
            self.cut_wal(valid_len)?;
        }
        Ok(())
    }

    /// The size and framing of the WAL file, or `None` when there is none.
    ///
    /// The framing is detected from the file header: v2 and later files start
    /// with the magic + version byte, a legacy file goes straight into
    /// `[u32 len]` records. The payload encoding (rkyv for v3 and v4, JSON for
    /// v2 and legacy) and CRC presence (all but legacy) follow from it.
    ///
    /// # Errors
    ///
    /// Returns an error if the WAL has a version this build does not know, or
    /// cannot be checked or read. A WAL that cannot be checked is an error,
    /// rather than an empty one whose records are never replayed (Issue
    /// #1907).
    fn existing_wal(&self) -> Result<Option<(u64, WalFormat)>> {
        if !self.wal_storage.try_file_exists(&self.wal_path)? {
            return Ok(None);
        }
        let size = self.wal_storage.open_input(&self.wal_path)?.size()?;
        match self.detect_existing_format(size)? {
            WalFormat::Unknown(version) => Err(self.unknown_version_error(version)),
            format => Ok(Some((size, format))),
        }
    }

    /// Open the WAL at its first record, and sync `next_doc_id` with the
    /// committed document store segments, whether or not there is a WAL file.
    ///
    /// # Returns
    ///
    /// A reader for [`Self::next_record`], or `None` when there is no file.
    ///
    /// # Errors
    ///
    /// The same as [`Self::existing_wal`]'s.
    fn open_wal(&self) -> Result<Option<WalReader>> {
        let existing = self.existing_wal()?;
        let store_next = self.doc_store.read().next_doc_id();
        self.set_next_doc_id(store_next);
        existing
            .map(|(size, format)| {
                let input = self.wal_storage.open_input(&self.wal_path)?;
                WalReader::new(input, size, format)
            })
            .transpose()
    }

    /// The next record of `reader`, raising the counters to continue above
    /// it. They are only ever raised, so reading a record again is safe.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the WAL fails.
    fn next_record(&self, reader: &mut WalReader) -> Result<Option<LogRecord>> {
        let record = reader.next()?;
        if let Some(record) = &record {
            self.advance_seq_past(record.seq);
            if let LogEntry::Upsert { doc_id, .. } = &record.entry {
                self.next_doc_id
                    .fetch_max(doc_id.saturating_add(1), Ordering::SeqCst);
            }
        }
        Ok(record)
    }

    /// Cut the WAL back to its first `valid_len` bytes, the end of its last
    /// complete record (Issue #1503).
    ///
    /// Copies those bytes unchanged into a temporary file, so the file
    /// keeps its framing, and renames it over the WAL with
    /// [`Self::replace_wal`], as [`Self::truncate_retaining_after`] does: a
    /// crash leaves either the whole old file or the cut one. Only
    /// [`Self::end_read`] calls this, holding the writer lock with no append
    /// handle open, so the file cannot change during the copy.
    ///
    /// The storage is synced after the rename, which makes it durable before
    /// an append lands on the cut file. [`Self::rewrite_wal`] says what a
    /// failure of only that sync leaves: here too, the file a crash could
    /// bring back holds every record the cut one does.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the WAL, writing the temporary file,
    /// renaming it, or syncing the storage fails. A failure before the
    /// rename leaves the WAL as it was and deletes the temporary file.
    fn cut_wal(&self, valid_len: u64) -> Result<()> {
        self.replace_wal(|mut tmp_out| {
            {
                // Dropped before the rename: on Windows, a mapping of the
                // file that is still open (an mmap `FileStorage` input)
                // fails it.
                let mut input = self.wal_storage.open_input(&self.wal_path)?;
                std::io::copy(&mut (&mut input).take(valid_len), &mut tmp_out)?;
            }
            tmp_out.flush_and_sync()?;
            tmp_out.close()
        })
    }

    /// Truncate (clear) the WAL.
    ///
    /// Called after a successful commit to discard processed entries.
    pub fn truncate(&self) -> Result<()> {
        // Retain nothing: the caller asserts every record is covered by a
        // durable checkpoint. `SeqNumber::MAX` leaves no record with a greater
        // seq, so this is the historical whole-file truncate.
        self.truncate_retaining_after(SeqNumber::MAX)
    }

    /// Truncate the WAL, **retaining every record whose seq is greater than
    /// `retain_after_seq`** (Issue #876).
    ///
    /// [`Self::truncate`] wipes the whole file, which is only safe when every
    /// record it discards is already covered by the stores' persisted
    /// checkpoints. A mutation that lands *while* a commit is running is not:
    /// the commit ladder is not serialized against ingestion, so a record can
    /// be appended after the stores materialized their state but before the
    /// truncate. Wiping it would lose an acknowledged write on the next crash —
    /// its data lives only in the fresh in-memory writer. Passing the stores'
    /// durable checkpoint keeps exactly those uncovered records, so recovery
    /// replays them.
    ///
    /// # Arguments
    ///
    /// * `retain_after_seq` - The highest sequence number the caller has made
    ///   durable. Records with `seq > retain_after_seq` are preserved; the rest
    ///   are discarded.
    ///
    /// # Errors
    ///
    /// Returns an error if flushing, reading back, recreating, or re-appending
    /// to the WAL file, or syncing the storage after it, fails. When the slow
    /// path fails only at the sync after its rename, the WAL is the new file
    /// already (see `Self::rewrite_wal`).
    pub fn truncate_retaining_after(&self, retain_after_seq: SeqNumber) -> Result<()> {
        // Wait for the sync that is running: it holds a handle on the file
        // this replaces (Issue #2062).
        let _syncs = self.lock_syncs();
        // Hold the writer lock across the whole operation so a concurrent
        // append cannot interleave with the read-back and rewrite; it blocks
        // and lands cleanly on the file this call produces.
        let mut writer_guard = self.wal_writer.lock();
        // Flush + close the open handle before reading/discarding it. The flush
        // is guarded by `dirty`, so it's skipped when every record is already
        // synced but still runs for records no write waited for yet —
        // dropping the handle with unsynced bytes would lose them
        // (#542 Phase 2/3). It flushes the handle in place (Issue #1804): one
        // taken out first and then failing to flush was dropped with the
        // records it still buffered, so the WAL lost them while the stores
        // held them only in memory. A failed flush leaves the handle open and
        // dirty, and the next flush retries it.
        if let Some((pending, through)) = self.sync_locked(&mut writer_guard)? {
            self.finish_sync(pending, through)?;
        }
        if let Some(mut state) = writer_guard.take() {
            state.out.close()?;
        }

        // Fast path: nothing was appended past the caller's checkpoint, so the
        // whole file is covered and an in-place wipe is safe — every record it
        // discards is already durably represented in the stores' committed
        // segments, so there is nothing at risk in the moment the file is
        // empty. This is the no-concurrency common case and is byte-identical
        // to the historical `truncate()`.
        if self.last_seq() <= retain_after_seq {
            let mut writer = self.wal_storage.create_output(&self.wal_path)?;
            writer.flush_and_sync()?;
            writer.close()?;
            self.wal_storage.sync()?;
            return Ok(());
        }

        // Slow path: a mutation raced this commit. The writer is closed, so the
        // file is complete. The records kept are exactly those that are NOT yet
        // durably represented anywhere else (that is why this path exists at
        // all), so they must never be missing from the WAL, not even for a
        // moment: see `rewrite_wal`.
        self.rewrite_wal(|record| record.seq > retain_after_seq)
    }

    /// Replace the WAL with a v4 file holding those of its records that
    /// `keep` keeps, atomically.
    ///
    /// Copies them one at a time, so a WAL larger than memory can be rewritten
    /// (Issue #630).
    ///
    /// Builds the new file under a TEMP name and renames it over the WAL,
    /// rather than truncating the live file in place and rewriting it
    /// afterwards: an in-place wipe would make the WAL durably empty until
    /// the rewrite completes, so a crash in that window would lose the records
    /// for good (#876). The rename is a single atomic filesystem operation,
    /// so the WAL is never observably missing a record, and the storage is
    /// synced after it, so that the rename survives a crash. Serves the slow
    /// path of [`Self::truncate_retaining_after`] and the upgrade of an
    /// older framing before the first append (Issue #1522).
    ///
    /// When only that sync fails, the error is returned with the rename
    /// done: the WAL is the new file, but a crash can still bring back the
    /// replaced one. That loses none of the records, which the replaced file
    /// holds as well, but it would lose any record appended to the new file
    /// since, so [`Self::wal_name_synced`] stays unset, and the next append
    /// syncs the storage before it is acknowledged (Issue #1566).
    ///
    /// The caller holds the writer lock with no append handle open: a handle
    /// open on the replaced file would go on writing to it.
    ///
    /// # Arguments
    ///
    /// * `keep` - Whether the new WAL holds a record of the current one.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the WAL, writing the temporary file,
    /// renaming it or syncing the storage fails. A failure before the rename leaves the
    /// live WAL untouched and deletes the temporary file (see
    /// [`Self::replace_wal`]).
    fn rewrite_wal(&self, keep: impl Fn(&LogRecord) -> bool) -> Result<()> {
        self.replace_wal(|mut tmp_out| {
            tmp_out.write_all(WAL_MAGIC)?;
            tmp_out.write_all(&[WAL_VERSION])?;
            let mut tmp_state = Some(WalWriterState::new(tmp_out));
            // Dropped before the rename: on Windows, a mapping of the file
            // that is still open (an mmap `FileStorage` input) fails it.
            if let Some(mut reader) = self.open_wal()? {
                while let Some(record) = self.next_record(&mut reader)? {
                    if keep(&record) {
                        // No `torn` flag: a failure here leaves the live WAL
                        // untouched.
                        Self::append_record_bytes(&mut tmp_state, &record, None)?;
                    }
                }
            }
            if let Some(state) = tmp_state.as_mut() {
                state.out.flush_and_sync()?;
                state.out.close()?;
            }
            Ok(())
        })
    }

    /// Replace the WAL with a new file, atomically: create a temporary file
    /// next to it, let `write` fill it, and rename it over the WAL.
    ///
    /// `write` gets the temporary file's output, writes the new file into
    /// it, and flushes, syncs and closes it; the output is dropped by the
    /// time `write` returns. The storage is synced after the rename, so that
    /// the rename survives a crash: on Unix, `FileStorage::sync` fsyncs the
    /// directories, which is where a rename is recorded. Until that sync
    /// succeeds, [`Self::wal_name_synced`] stays unset (Issue #1566).
    ///
    /// When `write` or the rename fails, the temporary file is deleted
    /// before the error is returned (Issue #1588): nothing else would, and
    /// each failure would leave one more, since the storage names each new
    /// temporary file after the first free number. The output is dropped
    /// first, as a `MemoryOutput` dropped after the deletion would publish
    /// the file again. A temporary file a crash leaves, or one whose
    /// deletion fails, is deleted the next time the log opens (see
    /// [`Self::sweep_temp_files`]).
    ///
    /// The caller holds the writer lock with no append handle open: a handle
    /// open on the replaced file would go on writing to it.
    ///
    /// # Arguments
    ///
    /// * `write` - Writes the new file into the given output, and flushes,
    ///   syncs and closes it.
    ///
    /// # Errors
    ///
    /// Returns an error if creating the temporary file, `write`, the rename
    /// or the storage sync fails. A failure before the rename leaves the
    /// live WAL untouched.
    fn replace_wal(
        &self,
        write: impl FnOnce(Box<dyn crate::storage::StorageOutput>) -> Result<()>,
    ) -> Result<()> {
        let (tmp_name, tmp_out) = self.wal_storage.create_temp_output(&self.wal_path)?;
        let renamed = write(tmp_out).and_then(|()| {
            // A crash can undo the rename until a storage sync succeeds
            // (Issue #1566).
            self.wal_name_synced.store(false, Ordering::Release);
            self.wal_storage.rename_file(&tmp_name, &self.wal_path)
        });
        if let Err(error) = renamed {
            self.delete_temp_file(&tmp_name);
            return Err(error);
        }
        self.sync_wal_storage()
    }

    /// Delete the temporary file `name` of a replacement of the WAL that
    /// failed (Issue #1588), logging a warning if that fails: the file
    /// costs only disk space, and the next open sweeps it (see
    /// [`Self::sweep_temp_files`]).
    fn delete_temp_file(&self, name: &str) {
        // A file that cannot be checked is deleted too, and a failure logged
        // (Issue #1907).
        if matches!(self.wal_storage.try_file_exists(name), Ok(false)) {
            return;
        }
        if let Err(error) = self.wal_storage.delete_file(name) {
            ::log::warn!(
                "WAL '{}': could not delete the temporary file '{name}' of a failed \
                 replacement: {error}",
                self.wal_path
            );
        }
    }

    /// Delete every temporary file that an earlier replacement of the WAL
    /// left (Issue #1588): a crash before its rename leaves one, and so does
    /// a failure whose deletion failed too (see [`Self::replace_wal`]).
    ///
    /// Only names of the form `<wal_path>_<n>.tmp` are deleted (see
    /// [`is_wal_temp_file`]), the name `FileStorage` and `MemoryStorage`
    /// give a temporary file of the WAL, so files of other names are never
    /// affected. A file that cannot be deleted does not stop the deletion of
    /// the others. Only the names that start with `<wal_path>_` are listed
    /// (Issue #1799): the engine's WAL lies in the index root, so on a
    /// `FileStorage` listing every file read every store's files too.
    ///
    /// The caller holds the writer lock. Every temporary file of this log is
    /// created, and renamed or deleted, under that lock, so none of them is
    /// being written. The engine also holds its storage lock, so that no
    /// other engine writes to the same WAL.
    ///
    /// # Errors
    ///
    /// Returns an error if listing the files fails, or the first error of a
    /// deletion that failed.
    fn sweep_temp_files(&self) -> Result<()> {
        let mut first_error = None;
        for name in self
            .wal_storage
            .list_files_with_prefix(&format!("{}_", self.wal_path))?
            .iter()
            .filter(|name| is_wal_temp_file(&self.wal_path, name))
        {
            if let Err(error) = self.wal_storage.delete_file(name) {
                first_error.get_or_insert(error);
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    /// Sync the WAL's storage, which makes the WAL file's name durable, and
    /// record in [`Self::wal_name_synced`] whether it succeeded (Issue
    /// #1566).
    ///
    /// The caller holds the WAL writer lock.
    ///
    /// # Errors
    ///
    /// Returns an error if syncing the storage fails.
    fn sync_wal_storage(&self) -> Result<()> {
        let synced = self.wal_storage.sync();
        self.wal_name_synced
            .store(synced.is_ok(), Ordering::Release);
        synced
    }

    /// Get the last used sequence number.
    pub fn last_seq(&self) -> SeqNumber {
        self.next_seq.load(Ordering::SeqCst).saturating_sub(1)
    }

    /// Make every sequence number assigned from now on greater than `seq`.
    ///
    /// A WAL that a commit emptied gives [`Self::read_all`] nothing to
    /// continue from, so on its own the next append would get sequence
    /// number 1 again. The engine calls this with the highest checkpoint
    /// its stores persisted before reading the WAL (Issue #1502): a record
    /// at or below a store's checkpoint is skipped for that store on
    /// recovery, so a write appended after a reopen must land above all of
    /// them. Never lowers the counter.
    pub fn advance_seq_past(&self, seq: SeqNumber) {
        self.next_seq
            .fetch_max(seq.saturating_add(1), Ordering::SeqCst);
    }

    /// Get the current next_doc_id value.
    pub fn next_doc_id(&self) -> u64 {
        self.next_doc_id.load(Ordering::SeqCst)
    }

    /// Set the next_doc_id if the given value is higher than the current one.
    pub fn set_next_doc_id(&self, id: u64) {
        let current = self.next_doc_id.load(Ordering::SeqCst);
        if id > current {
            self.next_doc_id.store(id, Ordering::SeqCst);
        }
    }

    // ── Document store operations ───────────────────────────────────

    /// Store a document with a specific doc_id.
    ///
    /// This stores the document in the segmented document store for later
    /// retrieval. The document should already have non-stored fields
    /// filtered out.
    pub fn store_document(&self, doc_id: u64, doc: Document) {
        self.doc_store.write().put_document_with_id(doc_id, doc);
    }

    /// Write the documents stored since the last commit as a segment if they
    /// reached their size limit (Issue #630): see
    /// [`UnifiedDocumentStore::flush_if_full`].
    ///
    /// The engine calls this before a put's WAL append, so that a failure
    /// fails that put alone and leaves nothing of it, and before it stores
    /// each record of a replay. The puts of the engine take turns: another
    /// one would block its thread on the document store's lock.
    ///
    /// # Errors
    ///
    /// Returns an error if the segment cannot be written. The documents then
    /// stay in memory, and the next call tries again.
    pub(crate) fn flush_documents_if_full(&self) -> Result<()> {
        UnifiedDocumentStore::flush_if_full(&self.doc_store)
    }

    /// Replaces the size limit of [`Self::flush_documents_if_full`], so that
    /// a test can reach it with fewer documents.
    #[cfg(test)]
    pub(crate) fn set_max_pending_document_bytes(&self, bytes: usize) {
        self.doc_store.write().set_max_pending_bytes(bytes);
    }

    /// Get a document by its internal doc_id.
    pub fn get_document(&self, doc_id: u64) -> Result<Option<Document>> {
        self.doc_store.read().get_document(doc_id)
    }

    /// Retrieve multiple documents by their internal IDs in a single batch.
    ///
    /// More efficient than individual [`get_document()`](Self::get_document) calls
    /// because each segment file is opened and scanned only once.
    ///
    /// # Arguments
    ///
    /// * `doc_ids` - Slice of internal document IDs to retrieve.
    ///
    /// # Returns
    ///
    /// A map of doc_id to [`Document`] for all found documents.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`](crate::error::LaurusError) on storage I/O or
    /// deserialization failure.
    pub fn get_documents_batch(
        &self,
        doc_ids: &[u64],
    ) -> Result<std::collections::HashMap<u64, Document>> {
        self.doc_store.read().get_documents_batch(doc_ids)
    }

    /// The value of `field` in the stored documents of `doc_ids`, without
    /// populating the document cache (see
    /// [`UnifiedDocumentStore::get_field_values_batch`](crate::store::document::UnifiedDocumentStore::get_field_values_batch)).
    ///
    /// # Arguments
    ///
    /// * `doc_ids` - Internal document IDs to look up.
    /// * `field` - The stored field to read.
    ///
    /// # Returns
    ///
    /// A map of doc_id to the field's value, for every document found that
    /// has the field.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`](crate::error::LaurusError) on storage I/O or
    /// deserialization failure.
    pub fn get_field_values_batch(
        &self,
        doc_ids: &[u64],
        field: &str,
    ) -> Result<std::collections::HashMap<u64, crate::data::DataValue>> {
        self.doc_store.read().get_field_values_batch(doc_ids, field)
    }

    /// Find internal doc_id by external ID.
    pub fn find_by_external_id(&self, external_id: &str) -> Result<Option<u64>> {
        self.doc_store.read().find_by_external_id(external_id)
    }

    /// Find all internal doc_ids by external ID.
    pub fn find_all_by_external_id(&self, external_id: &str) -> Result<Vec<u64>> {
        self.doc_store.read().find_all_by_external_id(external_id)
    }

    /// Commit the document store: flush pending docs to a new segment,
    /// merge segments, and publish the manifest.
    ///
    /// Like [`UnifiedDocumentStore::commit`], but the merges (Issue #1798)
    /// read their segments and write their results without the store's
    /// lock, which reads and puts take: only reserving the results' IDs and
    /// publishing the manifest take its write lock. One commit merges at a
    /// time; a commit that runs while another merges only publishes its
    /// own segment. It writes every pending document; the engine's commits
    /// leave out those already deleted or replaced instead
    /// (`commit_documents_settled`, Issue #1822).
    ///
    /// # Errors
    ///
    /// The same as [`UnifiedDocumentStore::commit`].
    pub fn commit_documents(&self) -> Result<()> {
        self.commit_documents_with(None)
    }

    /// Offer a liveness snapshot for the document store's merges to drop
    /// dead documents with (Issue #1798).
    ///
    /// The engine's commit takes `liveness` from lexical right after
    /// committing it, and only then reads `last_seq`, so every mutation
    /// whose deletions the snapshot shows has a sequence number at or below
    /// it. A deletion lexical shows can belong to a mutation still applying
    /// it to the vector store, whose searches would still return the
    /// document: [`Self::commit_documents_settled`] uses the snapshot only
    /// once every such mutation has finished.
    ///
    /// # Arguments
    ///
    /// * `liveness` - Which doc ids lexical holds live.
    /// * `droppable_through` - The largest doc id of the puts every store
    ///   held when the commit began: one above it may be in the document
    ///   store but not yet in lexical.
    /// * `last_seq` - [`Self::last_seq`], read after `liveness` was taken.
    pub(crate) fn offer_liveness(
        &self,
        liveness: Arc<dyn DocLiveness>,
        droppable_through: u64,
        last_seq: SeqNumber,
    ) {
        let mut candidates = self.liveness.lock();
        let at = candidates.partition_point(|candidate| candidate.last_seq <= last_seq);
        candidates.insert(
            at,
            LivenessCandidate {
                rule: DropRule::new(liveness, droppable_through),
                last_seq,
            },
        );
        if candidates.len() > MAX_LIVENESS_CANDIDATES {
            candidates.remove(0);
        }
    }

    /// [`Self::commit_documents`], whose merges drop the documents the
    /// newest offered liveness snapshot says are dead, once every mutation
    /// it may show has finished (Issue #1798), and whose new segment leaves
    /// out the pending documents it says are dead (Issue #1822).
    ///
    /// The snapshot is one whose `last_seq` is at most `settled`. The
    /// engine's commit reads `settled`, its watermark, before it commits the
    /// vector store, which drops the cached vector searcher built before: so
    /// no search started after this commit returns a document dropped here.
    /// A search already running on that searcher keeps it (Issue #1842), and
    /// took its pin before, which keeps the documents it may return.
    /// Only doc ids at or below the snapshot's own `droppable_through` are
    /// dropped, which for an older snapshot is that of the commit that
    /// offered it. Without such a snapshot, nothing is dropped.
    ///
    /// # Errors
    ///
    /// The same as [`UnifiedDocumentStore::commit`].
    pub(crate) fn commit_documents_settled(&self, settled: SeqNumber) -> Result<()> {
        let rule = {
            let mut candidates = self.liveness.lock();
            let usable = candidates.partition_point(|candidate| candidate.last_seq <= settled);
            // The older usable ones show no more than the newest does.
            candidates.drain(..usable.saturating_sub(1));
            (usable > 0).then(|| candidates[0].rule.clone())
        };
        self.commit_documents_with(rule.as_ref())
    }

    /// The body of [`Self::commit_documents`] and
    /// [`Self::commit_documents_settled`].
    fn commit_documents_with(&self, drop: Option<&DropRule>) -> Result<()> {
        let state = self.doc_store.read().merge_state();
        // Taken before the list is, and held until the merges are
        // published, so that a commit merges the list the last merge
        // published, and no other commit merges the same segments again in
        // the meantime.
        let mut merging = state.try_lock();
        let merges = match merging.as_deref_mut() {
            Some(state) => {
                let snapshot = self.doc_store.read().merge_snapshot();
                snapshot.run(
                    state,
                    |count| self.doc_store.write().reserve_segment_ids(count),
                    drop,
                )
            }
            None => Vec::new(),
        };
        let published = self.doc_store.write().publish(merges, drop);
        std::mem::drop(merging);
        published.finish()
    }

    /// Replaces the document store's merge policy, so that an engine test
    /// can merge with fewer segments.
    #[cfg(test)]
    pub(crate) fn set_merge_policy(&self, policy: crate::store::document::MergePolicy) {
        self.doc_store.write().set_merge_policy(policy);
    }

    /// The document store's segments, in list order.
    #[cfg(test)]
    pub(crate) fn document_segments(&self) -> Vec<crate::store::document::DocumentSegment> {
        self.doc_store.read().segments().to_vec()
    }

    /// Whether the document store's segments hold `doc_id`, read past its
    /// document cache.
    #[cfg(test)]
    pub(crate) fn segments_hold(&self, doc_id: u64) -> bool {
        self.doc_store.read().segments_hold(doc_id)
    }

    /// A pin for a read that takes its doc ids from lexical or vector
    /// before it reads their documents (Issue #1798): taken before the doc
    /// ids are, it keeps every document a merge drops in the meantime
    /// readable through the `*_pinned` reads.
    pub(crate) fn pin(&self) -> DocumentPin {
        self.doc_store.read().pin()
    }

    /// [`Self::get_document`], also looking in the segments merges removed
    /// since `pin` was taken (Issue #1798).
    ///
    /// # Errors
    ///
    /// The same as [`Self::get_document`]'s.
    pub(crate) fn get_document_pinned(
        &self,
        pin: &DocumentPin,
        doc_id: u64,
    ) -> Result<Option<Document>> {
        if let Some(doc) = self.get_document(doc_id)? {
            return Ok(Some(doc));
        }
        Ok(pin
            .get_documents_batch(&std::collections::HashSet::from([doc_id]))?
            .remove(&doc_id))
    }

    /// [`Self::get_documents_batch`], also looking in the segments merges
    /// removed since `pin` was taken (Issue #1798).
    ///
    /// # Errors
    ///
    /// The same as [`Self::get_documents_batch`]'s.
    pub(crate) fn get_documents_batch_pinned(
        &self,
        pin: &DocumentPin,
        doc_ids: &[u64],
    ) -> Result<std::collections::HashMap<u64, Document>> {
        let mut found = self.get_documents_batch(doc_ids)?;
        let missing: std::collections::HashSet<u64> = doc_ids
            .iter()
            .copied()
            .filter(|doc_id| !found.contains_key(doc_id))
            .collect();
        if !missing.is_empty() {
            for (doc_id, doc) in pin.get_documents_batch(&missing)? {
                found.entry(doc_id).or_insert(doc);
            }
        }
        Ok(found)
    }

    /// [`Self::get_field_values_batch`], also looking in the segments merges
    /// removed since `pin` was taken (Issue #1798).
    ///
    /// # Returns
    ///
    /// The field's value of every document found that has the field, and
    /// the doc ids of `doc_ids`, in their order and each once, that neither
    /// the store nor `pin` has a document for, so that the caller can tell
    /// them from documents without the field (Issue #1821).
    ///
    /// # Errors
    ///
    /// The same as [`Self::get_field_values_batch`]'s.
    pub(crate) fn get_field_values_batch_pinned(
        &self,
        pin: &DocumentPin,
        doc_ids: &[u64],
        field: &str,
    ) -> Result<(
        std::collections::HashMap<u64, crate::data::DataValue>,
        Vec<u64>,
    )> {
        let (mut values, mut missing) = self
            .doc_store
            .read()
            .field_values_and_missing(doc_ids, field)?;
        if !missing.is_empty() {
            for (doc_id, mut doc) in pin.get_documents_batch(&missing)? {
                missing.remove(&doc_id);
                if let Some(value) = doc.fields.remove(field) {
                    values.insert(doc_id, value);
                }
            }
        }
        let absent = doc_ids
            .iter()
            .copied()
            .filter(|doc_id| missing.remove(doc_id))
            .collect();
        Ok((values, absent))
    }
}

#[cfg(test)]
pub(crate) mod crash_storage;
#[cfg(test)]
mod sync_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{DataValue, Document};
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

    fn make_storage() -> Arc<dyn Storage> {
        Arc::new(MemoryStorage::new(MemoryStorageConfig::default()))
    }

    /// `LogRecordRef` (the borrowed type the appends build, Issues #1416,
    /// #1522) must encode to exactly the same bytes as the owned
    /// `LogRecord` holding the same values — otherwise the WAL format would
    /// silently change. Fails if `LogEntryRef`'s variant order, field order,
    /// `external_id`'s representation (e.g. switched to `&str` +
    /// `InlineAsBox`, which archives as `ArchivedBox<str>` instead of
    /// `ArchivedString`) or an id slice's (e.g. without `AsVec`) drifts from
    /// `LogEntry`'s.
    #[test]
    fn borrowed_record_encodes_identically_to_owned() {
        let doc = Document::builder()
            .add_field(
                "tokens",
                DataValue::VectorArray(vec![vec![0.1, 0.2, 0.3], vec![1.0, 2.0, 3.0]]),
            )
            .add_field("title", DataValue::Text("hello".to_string()))
            .build();

        let upsert = (
            LogRecord {
                seq: 7,
                entry: LogEntry::Upsert {
                    doc_id: 9,
                    external_id: "ext_1".to_string(),
                    document: doc.clone(),
                    replaces: vec![3, 5],
                },
            },
            LogRecordRef {
                seq: 7,
                entry: LogEntryRef::Upsert {
                    doc_id: 9,
                    external_id: "ext_1".to_string(),
                    document: &doc,
                    replaces: &[3, 5],
                },
            },
        );
        let delete = (
            LogRecord {
                seq: 8,
                entry: LogEntry::Delete {
                    doc_ids: vec![9, 11, 12],
                    external_id: "ext_1".to_string(),
                },
            },
            LogRecordRef {
                seq: 8,
                entry: LogEntryRef::Delete {
                    doc_ids: &[9, 11, 12],
                    external_id: "ext_1".to_string(),
                },
            },
        );
        for (name, owned, borrowed) in [
            ("upsert", &upsert.0, &upsert.1),
            ("delete", &delete.0, &delete.1),
        ] {
            assert_eq!(
                DocumentLog::encode_payload(owned).unwrap(),
                DocumentLog::encode_payload(borrowed).unwrap(),
                "archived bytes of the {name} must match"
            );
        }

        // `decode_payload` takes a buffer aligned as rkyv requires (Issue #1977).
        let aligned = |bytes: Vec<u8>| {
            let mut buffer = AlignedVec::new();
            buffer.extend_from_slice(&bytes);
            buffer
        };
        let bytes = aligned(DocumentLog::encode_payload(&upsert.1).unwrap());
        let decoded = DocumentLog::decode_payload(&bytes, WalFormat::V4).unwrap();
        assert_eq!(decoded.seq, 7);
        match decoded.entry {
            LogEntry::Upsert {
                doc_id,
                external_id,
                document,
                replaces,
            } => {
                assert_eq!(doc_id, 9);
                assert_eq!(external_id, "ext_1");
                assert_eq!(document.fields.len(), doc.fields.len());
                assert_eq!(replaces, [3, 5]);
            }
            _ => panic!("wrong variant"),
        }
        let bytes = aligned(DocumentLog::encode_payload(&delete.1).unwrap());
        match DocumentLog::decode_payload(&bytes, WalFormat::V4)
            .unwrap()
            .entry
        {
            LogEntry::Delete {
                doc_ids,
                external_id,
            } => {
                assert_eq!(doc_ids, [9, 11, 12]);
                assert_eq!(external_id, "ext_1");
            }
            _ => panic!("wrong variant"),
        }
    }

    /// Issue #1522: the v4 record's archived layout is pinned, by its size
    /// and by the bytes of one record of each kind. rkyv finds an archive's
    /// root by the root's size, so a change to these types makes every
    /// record older builds wrote unreadable, or makes an older build of v4
    /// read the new records as torn and cut them: such a change needs a new
    /// WAL version, with a frozen copy of these types to read the old one
    /// (as [`v3`] is for v3), and then these expected values change.
    #[test]
    fn the_v4_record_layout_is_pinned() {
        assert_eq!(size_of::<ArchivedLogRecord>(), 56);

        let mut fields = std::collections::HashMap::new();
        fields.insert("_id".to_string(), DataValue::Text("a".to_string()));
        let upsert = LogRecord {
            seq: 3,
            entry: LogEntry::Upsert {
                doc_id: 2,
                external_id: "a".to_string(),
                document: Document { fields },
                replaces: vec![1],
            },
        };
        let delete = LogRecord {
            seq: 4,
            entry: LogEntry::Delete {
                doc_ids: vec![2, 5],
                external_id: "a".to_string(),
            },
        };
        let hex = |record: &LogRecord| -> String {
            DocumentLog::encode_payload(record)
                .unwrap()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect()
        };
        assert_eq!(
            (hex(&upsert).as_str(), hex(&delete).as_str()),
            (V4_UPSERT_HEX, V4_DELETE_HEX),
            "(upsert, delete)"
        );
    }

    /// The v4 payload of `the_v4_record_layout_is_pinned`'s upsert.
    const V4_UPSERT_HEX: &str = "000000000000000000000000000000000000000000000000000000000000000000000000000000005f6964ffffffffff0400000061ffffffffffffff000000000000000000000000000000000000000003ff03ffffffffffffffffffffffffffffffffffffffffffffffffffffffff00010000000000000003000000000000000000000000000000020000000000000061ffffffffffffffb8ffffff0100000002000000ccffffff0100000000000000";

    /// The v4 payload of `the_v4_record_layout_is_pinned`'s delete.
    const V4_DELETE_HEX: &str = "02000000000000000500000000000000040000000000000001000000e4ffffff0200000061ffffffffffffff00000000000000000000000000000000000000000000000000000000";

    fn make_log() -> DocumentLog {
        let wal_storage = make_storage();
        let doc_storage = make_storage();
        DocumentLog::new(wal_storage, "test.log", doc_storage).unwrap()
    }

    /// A log under [`WalSyncPolicy::Group`] with the given batch thresholds and
    /// no flush timer.
    fn make_group_log(max_records: usize, max_bytes: usize) -> DocumentLog {
        DocumentLog::with_sync_policy(
            make_storage(),
            "test.log",
            make_storage(),
            WalSyncPolicy::Group {
                max_records,
                max_bytes,
                max_interval: None,
            },
        )
        .unwrap()
    }

    /// A small upsert document for tests that only care about append counting.
    fn small_doc() -> Document {
        Document::builder()
            .add_field("body", DataValue::Text("x".to_string()))
            .build()
    }

    #[test]
    fn test_append_and_read() {
        let log = make_log();

        let doc = Document::builder()
            .add_field("body", DataValue::Text("hello".to_string()))
            .build();

        // Append upsert.
        let (doc_id, seq1) = log.append("ext_1", &doc).unwrap();
        assert_eq!(doc_id, 1);
        assert_eq!(seq1, 1);

        // Append a put replacing it, then a delete of both.
        let (put_id, seq2) = log.append_put("ext_1", &doc, &[doc_id]).unwrap();
        assert_eq!((put_id, seq2), (2, 2));
        let seq3 = log.append_delete(&[doc_id, put_id], "ext_1").unwrap();
        assert_eq!(seq3, 3);

        // Read all.
        let records = log.read_all().unwrap();
        assert_eq!(records.len(), 3);

        assert_eq!(records[0].seq, 1);
        match &records[0].entry {
            LogEntry::Upsert {
                doc_id,
                external_id,
                replaces,
                ..
            } => {
                assert_eq!(*doc_id, 1);
                assert_eq!(external_id, "ext_1");
                assert!(replaces.is_empty());
            }
            _ => panic!("Expected Upsert"),
        }

        assert_eq!(records[1].seq, 2);
        match &records[1].entry {
            LogEntry::Upsert {
                doc_id, replaces, ..
            } => {
                assert_eq!(*doc_id, 2);
                assert_eq!(replaces, &[1]);
            }
            _ => panic!("Expected Upsert"),
        }

        assert_eq!(records[2].seq, 3);
        match &records[2].entry {
            LogEntry::Delete {
                doc_ids,
                external_id,
            } => {
                assert_eq!(doc_ids, &[1, 2]);
                assert_eq!(external_id, "ext_1");
            }
            _ => panic!("Expected Delete"),
        }
    }

    #[test]
    fn test_truncate() {
        let log = make_log();

        let doc = Document::builder()
            .add_field("body", DataValue::Text("hello".to_string()))
            .build();

        log.append("ext_1", &doc).unwrap();
        log.truncate().unwrap();

        let records = log.read_all().unwrap();
        assert!(records.is_empty());

        // Sequence and doc_id should continue monotonically.
        let doc2 = Document::builder()
            .add_field("body", DataValue::Text("world".to_string()))
            .build();
        let (doc_id, seq) = log.append("ext_2", &doc2).unwrap();
        assert_eq!(doc_id, 2);
        assert_eq!(seq, 2);
    }

    /// After a truncate the WAL is recreated as a fresh file in the current
    /// version: the discarded handle is flushed and closed, the file is reset
    /// to empty, and the next append re-stamps the magic+version header so
    /// records round-trip gap-free. Guards the Phase 2 truncate seam, which
    /// now flushes and closes the open writer before dropping it rather than
    /// discarding the handle outright (Issue #542, Phase 2).
    #[test]
    fn truncate_recreates_a_fresh_wal() {
        use std::io::Read as _;

        let wal_storage = make_storage();
        let doc_storage = make_storage();
        let log = DocumentLog::new(wal_storage.clone(), "test.log", doc_storage).unwrap();

        let doc = Document::builder()
            .add_field("body", DataValue::Text("hello".to_string()))
            .build();
        log.append("ext_1", &doc).unwrap();
        log.append("ext_2", &doc).unwrap();

        log.truncate().unwrap();

        // Truncate resets the file to empty (the header is re-stamped lazily
        // on the next append), so recovery finds nothing.
        assert_eq!(
            wal_storage.open_input("test.log").unwrap().size().unwrap(),
            0,
            "truncate leaves an empty WAL file"
        );
        assert!(log.read_all().unwrap().is_empty());

        // The next append re-initializes the file in the current framing.
        log.append("ext_3", &doc).unwrap();
        let mut header = [0u8; WAL_HEADER_LEN as usize];
        wal_storage
            .open_input("test.log")
            .unwrap()
            .read_exact(&mut header)
            .unwrap();
        assert_eq!(&header[0..4], WAL_MAGIC);
        assert_eq!(header[4], WAL_VERSION);

        // The post-truncate record round-trips and the sequence stays gap-free.
        let records = log.read_all().unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].seq, 3);
    }

    /// `flush_wal` is a no-op when no writer is open — before the first append
    /// or right after a truncate — returning Ok without opening anything
    /// (Issue #542, Phase 3).
    #[test]
    fn flush_wal_is_noop_without_writer() {
        let log = make_log();
        log.flush_wal().unwrap();
        assert!(
            log.wal_writer.lock().is_none(),
            "flush_wal must not open a writer"
        );
    }

    /// Under the per-record default `append` syncs its record, leaving the writer
    /// clean, so a commit-time `flush_wal` skips the fsync (a true no-op) while
    /// the records stay intact (Issue #542, Phase 3).
    #[test]
    fn append_leaves_writer_clean_so_flush_wal_is_noop() {
        let log = make_log();
        let doc = Document::builder()
            .add_field("body", DataValue::Text("hello".to_string()))
            .build();
        log.append("ext_1", &doc).unwrap();

        assert!(
            !log.wal_writer.lock().as_ref().unwrap().dirty,
            "a per-record append leaves the writer synced/clean"
        );
        log.flush_wal().unwrap();
        assert!(
            !log.wal_writer.lock().as_ref().unwrap().dirty,
            "flush_wal on a clean writer stays clean"
        );

        assert_eq!(log.read_all().unwrap().len(), 1);
    }

    /// Issues #551 and #2062: `record_put` leaves its record unsynced, and one
    /// `flush_wal` makes all of them durable with a single sync, after which
    /// the records round-trip.
    #[test]
    fn records_stay_unsynced_until_one_flush_syncs_them_all() {
        let log = make_log();

        for i in 0..5 {
            log.record_put(&format!("ext_{i}"), &small_doc(), &[])
                .unwrap();
        }
        assert!(log.wal_is_dirty(), "nothing synced the records yet");
        assert_eq!(log.wal_sync_count(), 0, "record_put must not sync");

        log.flush_wal().unwrap();
        assert!(!log.wal_is_dirty());
        assert_eq!(
            log.wal_sync_count(),
            1,
            "the whole batch must amortize to exactly one fsync"
        );
        log.flush_wal().unwrap();
        assert_eq!(log.wal_sync_count(), 1, "nothing is left to sync");
        assert_eq!(log.read_all().unwrap().len(), 5);
    }

    /// Issues #551 and #2062: an `append` syncs the records before its own as
    /// well, such as those of a batch that was cancelled before its flush.
    #[test]
    fn an_append_syncs_the_records_before_it() {
        let log = make_log();

        log.record_put("ext_0", &small_doc(), &[]).unwrap();
        assert!(log.wal_is_dirty());

        log.append("ext_1", &small_doc()).unwrap();
        assert!(
            !log.wal_is_dirty(),
            "the append must sync itself and the leftover record"
        );
        assert_eq!(log.wal_sync_count(), 1);
        assert_eq!(log.read_all().unwrap().len(), 2);
    }

    /// Issues #551 and #2062: `record_put` syncs at the `Group` policy's batch
    /// thresholds — its bounded loss window holds even mid-batch.
    #[test]
    fn record_put_syncs_at_the_group_thresholds() {
        let log = make_group_log(2, usize::MAX);

        log.record_put("ext_0", &small_doc(), &[]).unwrap();
        assert!(
            log.wal_is_dirty(),
            "below the record threshold the group batch stays unsynced"
        );
        log.record_put("ext_1", &small_doc(), &[]).unwrap();
        assert!(!log.wal_is_dirty(), "the group record threshold must fire");
        assert_eq!(log.wal_sync_count(), 1);
    }

    /// The default policy is per-record, and `group_with_defaults` uses the
    /// documented batch thresholds with no flush timer (Issue #542, Phase 4).
    #[test]
    fn sync_policy_defaults() {
        assert_eq!(WalSyncPolicy::default(), WalSyncPolicy::PerRecord);
        assert_eq!(
            WalSyncPolicy::group_with_defaults(),
            WalSyncPolicy::Group {
                max_records: DEFAULT_GROUP_MAX_RECORDS,
                max_bytes: DEFAULT_GROUP_MAX_BYTES,
                max_interval: None,
            }
        );
        assert_eq!(WalSyncPolicy::group_with_defaults().flush_interval(), None);
        assert_eq!(
            WalSyncPolicy::group_with_interval(Duration::from_millis(50)).flush_interval(),
            Some(Duration::from_millis(50))
        );
        // A zero interval runs no timer; it syncs every append instead (Issue
        // #1504).
        assert_eq!(
            WalSyncPolicy::group_with_interval(Duration::ZERO).flush_interval(),
            None
        );
    }

    /// Under `Group`, appends below the record threshold buffer their bytes
    /// without fsyncing; the append that reaches the threshold flushes the whole
    /// batch and resets the counters, and every record round-trips (Issue #542,
    /// Phase 4).
    #[test]
    fn group_policy_defers_then_flushes_at_record_threshold() {
        // Flush every 3 records; effectively no byte limit.
        let log = make_group_log(3, usize::MAX);

        log.append("e1", &small_doc()).unwrap();
        log.append("e2", &small_doc()).unwrap();
        {
            let guard = log.wal_writer.lock();
            let state = guard.as_ref().unwrap();
            assert!(state.dirty, "appends under the threshold stay unsynced");
            assert_eq!(state.unsynced_records, 2);
            assert!(state.unsynced_bytes > 0);
        }

        log.append("e3", &small_doc()).unwrap();
        {
            let guard = log.wal_writer.lock();
            let state = guard.as_ref().unwrap();
            assert!(
                !state.dirty,
                "reaching the record threshold flushes the batch"
            );
            assert_eq!(state.unsynced_records, 0);
            assert_eq!(state.unsynced_bytes, 0);
        }

        assert_eq!(log.read_all().unwrap().len(), 3);
    }

    /// Under `Group`, a single record that exceeds the byte threshold flushes
    /// immediately even when the record-count limit is far from reached (Issue
    /// #542, Phase 4).
    #[test]
    fn group_policy_flushes_at_byte_threshold() {
        // 1-byte budget so any record trips the byte threshold; no count limit.
        let log = make_group_log(usize::MAX, 1);

        log.append("e1", &small_doc()).unwrap();
        let guard = log.wal_writer.lock();
        let state = guard.as_ref().unwrap();
        assert!(
            !state.dirty,
            "a record past the byte threshold flushes immediately"
        );
        assert_eq!(state.unsynced_bytes, 0);
    }

    /// Under `Group`, a zero `max_interval` allows no unsynced time: every
    /// append syncs, one that leaves the sync to its caller too, although
    /// neither threshold is reached (Issue #1504).
    #[test]
    fn group_zero_max_interval_syncs_every_append() {
        let log = DocumentLog::with_sync_policy(
            make_storage(),
            "test.log",
            make_storage(),
            WalSyncPolicy::Group {
                max_records: usize::MAX,
                max_bytes: usize::MAX,
                max_interval: Some(Duration::ZERO),
            },
        )
        .unwrap();

        log.append("e1", &small_doc()).unwrap();
        assert!(
            !log.wal_is_dirty(),
            "a zero max_interval syncs the append at once"
        );
        log.record_put("e2", &small_doc(), &[]).unwrap();
        assert!(!log.wal_is_dirty(), "record_put syncs under it as well");
        assert_eq!(log.wal_sync_count(), 2, "one fsync per append");
        assert_eq!(log.read_all().unwrap().len(), 2);
    }

    /// Under `Group`, a trailing partial batch (below both thresholds) is left
    /// unsynced until `flush_wal` — the commit-time barrier — makes it durable
    /// and round-trips it (Issue #542, Phase 4).
    #[test]
    fn group_partial_batch_is_made_durable_by_flush_wal() {
        let log = make_group_log(1000, usize::MAX);

        log.append("e1", &small_doc()).unwrap();
        log.append("e2", &small_doc()).unwrap();
        assert!(
            log.wal_writer.lock().as_ref().unwrap().dirty,
            "a partial batch stays unsynced"
        );

        log.flush_wal().unwrap();
        {
            let guard = log.wal_writer.lock();
            let state = guard.as_ref().unwrap();
            assert!(!state.dirty, "flush_wal forces the partial batch durable");
            assert_eq!(state.unsynced_records, 0);
            assert_eq!(state.unsynced_bytes, 0);
        }

        assert_eq!(log.read_all().unwrap().len(), 2);
    }

    #[test]
    fn test_doc_id_recovery() {
        let wal_storage = make_storage();
        let doc_storage = make_storage();

        // Write some entries.
        {
            let log =
                DocumentLog::new(wal_storage.clone(), "test.log", doc_storage.clone()).unwrap();
            let doc = Document::builder()
                .add_field("body", DataValue::Text("hello".to_string()))
                .build();
            log.append("ext_1", &doc).unwrap();
            log.append("ext_2", &doc).unwrap();
        }

        // Reopen and verify counters are restored.
        {
            let log =
                DocumentLog::new(wal_storage.clone(), "test.log", doc_storage.clone()).unwrap();
            let records = log.read_all().unwrap();
            assert_eq!(records.len(), 2);
            assert_eq!(log.next_doc_id(), 3); // max doc_id was 2

            let doc = Document::builder()
                .add_field("body", DataValue::Text("world".to_string()))
                .build();
            let (doc_id, seq) = log.append("ext_3", &doc).unwrap();
            assert_eq!(doc_id, 3);
            assert_eq!(seq, 3);
        }
    }

    /// Write one framed record manually, returning its `[u32 len][body]` bytes.
    fn frame(body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + body.len());
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(body);
        out
    }

    /// A trailing record with an intact length prefix but a corrupt body (e.g. a
    /// crash mid-append) must NOT abort recovery: `read_all` recovers the valid
    /// prefix, drops the torn record, and resyncs counters from the prefix only
    /// (Issue #542, Phase 0).
    #[test]
    fn read_all_recovers_prefix_when_trailing_record_body_is_corrupt() {
        use std::io::Write as _;

        let wal_storage = make_storage();
        let doc_storage = make_storage();

        // One valid record followed by a frame whose length prefix is intact but
        // whose body is not valid JSON.
        let valid = v3_upsert(
            1,
            1,
            Document::builder()
                .add_field("body", DataValue::Text("hello".to_string()))
                .build(),
        );
        {
            let mut out = wal_storage.create_output("test.log").unwrap();
            out.write_all(&frame(&serde_json::to_vec(&valid).unwrap()))
                .unwrap();
            out.write_all(&frame(b"this is not valid json")).unwrap();
            out.flush_and_sync().unwrap();
            out.close().unwrap();
        }

        let log = DocumentLog::new(wal_storage, "test.log", doc_storage).unwrap();

        // Recovery must succeed (not error) and yield only the valid prefix.
        let records = log.read_all().unwrap();
        assert_eq!(records.len(), 1, "only the valid prefix is recovered");
        assert_eq!(records[0].seq, 1);

        // Counters are resynced from the recovered prefix only: the next append
        // continues monotonically without a gap.
        assert_eq!(log.last_seq(), 1);
        assert_eq!(log.next_doc_id(), 2);
        let doc = Document::builder()
            .add_field("body", DataValue::Text("next".to_string()))
            .build();
        let (doc_id, seq) = log.append("ext_2", &doc).unwrap();
        assert_eq!(doc_id, 2);
        assert_eq!(seq, 2);
    }

    /// An empty/garbage-only WAL (no valid leading record) recovers nothing
    /// rather than erroring.
    #[test]
    fn read_all_recovers_nothing_when_first_record_is_corrupt() {
        use std::io::Write as _;

        let wal_storage = make_storage();
        let doc_storage = make_storage();
        {
            let mut out = wal_storage.create_output("test.log").unwrap();
            out.write_all(&frame(b"garbage")).unwrap();
            out.flush_and_sync().unwrap();
            out.close().unwrap();
        }

        let log = DocumentLog::new(wal_storage, "test.log", doc_storage).unwrap();
        let records = log.read_all().unwrap();
        assert!(records.is_empty(), "no valid prefix to recover");
    }

    /// A fresh WAL is written in v4 framing: the file starts with the magic +
    /// version (4) header and records round-trip through `read_all` with CRC
    /// verification (Issue #542, Phase 1; #822 binary payload; #1522).
    #[test]
    fn wal_v4_fresh_file_has_header_and_round_trips() {
        use std::io::Read as _;

        let wal_storage = make_storage();
        let doc_storage = make_storage();
        let log = DocumentLog::new(wal_storage.clone(), "test.log", doc_storage).unwrap();

        let doc = Document::builder()
            .add_field("body", DataValue::Text("hello".to_string()))
            .build();
        log.append("ext_1", &doc).unwrap();
        log.append_delete(&[1], "ext_1").unwrap();

        // The file begins with the v4 header.
        let mut header = [0u8; WAL_HEADER_LEN as usize];
        wal_storage
            .open_input("test.log")
            .unwrap()
            .read_exact(&mut header)
            .unwrap();
        assert_eq!(&header[0..4], WAL_MAGIC);
        assert_eq!(header[4], WAL_VERSION);

        let records = log.read_all().unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].seq, 1);
        assert_eq!(records[1].seq, 2);
    }

    /// A v4 record whose payload is corrupted fails CRC verification and is
    /// dropped as a torn tail, recovering the valid prefix (Issue #542, Phase 1;
    /// #822 binary payload).
    #[test]
    fn wal_v4_crc_mismatch_recovers_prefix() {
        use std::io::{Read as _, Write as _};

        let wal_storage = make_storage();
        let doc_storage = make_storage();
        {
            let log =
                DocumentLog::new(wal_storage.clone(), "test.log", doc_storage.clone()).unwrap();
            let doc = Document::builder()
                .add_field("body", DataValue::Text("first".to_string()))
                .build();
            log.append("ext_1", &doc).unwrap();
            log.append("ext_2", &doc).unwrap();
        }

        // Flip the last byte (inside the 2nd record's payload) so its CRC fails.
        let mut bytes = Vec::new();
        wal_storage
            .open_input("test.log")
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        {
            let mut out = wal_storage.create_output("test.log").unwrap();
            out.write_all(&bytes).unwrap();
            out.flush_and_sync().unwrap();
            out.close().unwrap();
        }

        let log = DocumentLog::new(wal_storage, "test.log", doc_storage).unwrap();
        let records = log.read_all().unwrap();
        assert_eq!(
            records.len(),
            1,
            "CRC mismatch drops the corrupt 2nd record"
        );
        assert_eq!(records[0].seq, 1);
    }

    /// A v3 upsert record of `doc_id` (`ext_{doc_id}`) holding `document`.
    fn v3_upsert(seq: u64, doc_id: u64, document: Document) -> v3::LogRecord {
        v3::LogRecord {
            seq,
            entry: v3::LogEntry::Upsert {
                doc_id,
                external_id: format!("ext_{doc_id}"),
                document,
            },
        }
    }

    /// A v3 delete record of `doc_id` (`ext_{doc_id}`).
    fn v3_delete(seq: u64, doc_id: u64) -> v3::LogRecord {
        v3::LogRecord {
            seq,
            entry: v3::LogEntry::Delete {
                doc_id,
                external_id: format!("ext_{doc_id}"),
            },
        }
    }

    /// The WAL framings older than v4, which a file in this build is never
    /// appended to as it is.
    #[derive(Clone, Copy, Debug)]
    enum OldFormat {
        Legacy,
        V2,
        V3,
    }

    /// Write a complete WAL file in `format` with the given (v3) records.
    fn write_old_file(
        storage: &Arc<dyn Storage>,
        path: &str,
        format: OldFormat,
        records: &[v3::LogRecord],
    ) {
        use std::io::Write as _;
        let mut out = storage.create_output(path).unwrap();
        match format {
            OldFormat::Legacy => {}
            OldFormat::V2 => out
                .write_all(&[&WAL_MAGIC[..], &[WAL_VERSION_V2]].concat())
                .unwrap(),
            OldFormat::V3 => out
                .write_all(&[&WAL_MAGIC[..], &[WAL_VERSION_V3]].concat())
                .unwrap(),
        }
        for rec in records {
            let frame = match format {
                OldFormat::Legacy => frame(&serde_json::to_vec(rec).unwrap()),
                OldFormat::V2 => frame_v2(&serde_json::to_vec(rec).unwrap()),
                OldFormat::V3 => frame_v2(&rkyv::to_bytes::<rkyv::rancor::Error>(rec).unwrap()),
            };
            out.write_all(&frame).unwrap();
        }
        out.flush_and_sync().unwrap();
        out.close().unwrap();
    }

    /// Issue #1522: a WAL in every older framing recovers through the frozen
    /// [`v3`] records: an upsert replaces nothing, and a delete deletes the
    /// one document its record names.
    #[test]
    fn an_older_wal_recovers_as_records_of_one_document_each() {
        for format in [OldFormat::Legacy, OldFormat::V2, OldFormat::V3] {
            let wal_storage = make_storage();
            write_old_file(
                &wal_storage,
                "test.log",
                format,
                &[v3_delete(1, 4), v3_upsert(2, 5, small_doc())],
            );
            let log = reopen(&wal_storage);
            let records = log.read_all().unwrap();
            assert_eq!(records.len(), 2, "{format:?}");
            match &records[0].entry {
                LogEntry::Delete {
                    doc_ids,
                    external_id,
                } => {
                    assert_eq!(doc_ids, &[4], "{format:?}");
                    assert_eq!(external_id, "ext_4", "{format:?}");
                }
                other => panic!("{format:?}: expected Delete, got {other:?}"),
            }
            match &records[1].entry {
                LogEntry::Upsert {
                    doc_id,
                    document,
                    replaces,
                    ..
                } => {
                    assert_eq!(*doc_id, 5, "{format:?}");
                    assert_eq!(document.fields, small_doc().fields, "{format:?}");
                    assert!(replaces.is_empty(), "{format:?}");
                }
                other => panic!("{format:?}: expected Upsert, got {other:?}"),
            }
        }
    }

    /// Issue #1522: an append to a WAL in an older framing rewrites the
    /// file in v4 first, keeping its records, so the framings never mix in
    /// one file and the new record, which a v3 record cannot hold, is
    /// written in v4. The old records keep their sequence numbers. A file
    /// in an older framing used to be appended to in that framing until
    /// the next commit.
    #[test]
    fn an_append_rewrites_an_older_wal_in_v4() {
        for format in [OldFormat::Legacy, OldFormat::V2, OldFormat::V3] {
            let wal_storage = make_storage();
            write_old_file(
                &wal_storage,
                "test.log",
                format,
                &[v3_upsert(1, 1, small_doc()), v3_delete(2, 1)],
            );
            let written = wal_file(&wal_storage);
            let log = reopen(&wal_storage);
            assert_eq!(log.read_all().unwrap().len(), 2, "{format:?}");
            assert_eq!(
                wal_file(&wal_storage),
                written,
                "{format:?}: opening leaves the file in its own framing"
            );
            log.append_put("ext_1", &small_doc(), &[1]).unwrap();
            drop(log);

            let bytes = wal_file(&wal_storage);
            assert_eq!(
                bytes[..WAL_HEADER_LEN as usize],
                [&WAL_MAGIC[..], &[WAL_VERSION]].concat(),
                "{format:?}: the file is v4"
            );
            let records = reopen(&wal_storage).read_all().unwrap();
            let seqs: Vec<u64> = records.iter().map(|record| record.seq).collect();
            assert_eq!(seqs, [1, 2, 3], "{format:?}");
            assert!(
                matches!(&records[2].entry, LogEntry::Upsert { replaces, .. } if replaces == &[1]),
                "{format:?}: {:?}",
                records[2].entry
            );
        }
    }

    /// Build a CRC-framed v2 frame (`[u32 len][u32 crc32][payload]`) for a JSON
    /// payload — the framing produced by pre-#822 writers, and by v3 and v4
    /// writers for an rkyv payload.
    fn frame_v2(body: &[u8]) -> Vec<u8> {
        let len_bytes = (body.len() as u32).to_le_bytes();
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(&len_bytes);
        hasher.update(body);
        let crc = hasher.finalize().to_le_bytes();
        let mut out = Vec::with_capacity(4 + 4 + body.len());
        out.extend_from_slice(&len_bytes);
        out.extend_from_slice(&crc);
        out.extend_from_slice(body);
        out
    }

    /// Write a complete v2 (CRC-framed JSON) WAL file with the given records.
    fn write_v2_file(storage: &Arc<dyn Storage>, path: &str, records: &[v3::LogRecord]) {
        write_old_file(storage, path, OldFormat::V2, records);
    }

    fn sample_record(seq: u64, doc_id: u64) -> v3::LogRecord {
        v3_upsert(
            seq,
            doc_id,
            Document::builder()
                .add_field("title", DataValue::Text("hello world".to_string()))
                .add_field("score", DataValue::Float64(1.5))
                .add_field("embedding", DataValue::Vector(vec![0.25; 64]))
                .build(),
        )
    }

    /// A pre-#822 v2 WAL (CRC-framed JSON payloads) still recovers fully through
    /// the back-compat reader (#822 acceptance: back-compat for JSON WALs).
    #[test]
    fn wal_v2_json_payload_recovers() {
        let wal_storage = make_storage();
        let doc_storage = make_storage();
        let records = [sample_record(1, 1), sample_record(2, 2)];
        write_v2_file(&wal_storage, "test.log", &records);

        let log = DocumentLog::new(wal_storage, "test.log", doc_storage).unwrap();
        let recovered = log.read_all().unwrap();
        assert_eq!(recovered.len(), 2, "both v2 JSON records recover");
        assert_eq!(recovered[0].seq, 1);
        assert_eq!(recovered[1].seq, 2);
        // The vector field round-trips through the JSON reader unchanged.
        if let LogEntry::Upsert { document, .. } = &recovered[0].entry {
            assert_eq!(
                document.fields.get("embedding"),
                Some(&DataValue::Vector(vec![0.25; 64]))
            );
        } else {
            panic!("expected an Upsert");
        }
    }

    /// v4 (rkyv binary) records round-trip exactly through `read_all`, including
    /// a vector field, across both Upsert and Delete entries (#822, #1522).
    #[test]
    fn wal_v4_binary_round_trips_all_value_types() {
        let wal_storage = make_storage();
        let doc_storage = make_storage();
        let log = DocumentLog::new(wal_storage, "test.log", doc_storage).unwrap();

        let doc = Document::builder()
            .add_field("title", DataValue::Text("hello".to_string()))
            .add_field("count", DataValue::Int64(-7))
            .add_field("score", DataValue::Float64(2.5))
            .add_field("flag", DataValue::Bool(true))
            .add_field("embedding", DataValue::Vector(vec![0.1, 0.2, 0.3, 0.4]))
            .add_field("tags", DataValue::Int64Array(vec![1, 2, 3]))
            .build();
        log.append("ext_1", &doc).unwrap();
        log.append_delete(&[1], "ext_1").unwrap();

        let records = log.read_all().unwrap();
        assert_eq!(records.len(), 2);
        match &records[0].entry {
            LogEntry::Upsert {
                doc_id,
                external_id,
                document,
                replaces,
            } => {
                assert_eq!(*doc_id, 1);
                assert_eq!(external_id, "ext_1");
                assert_eq!(document.fields, doc.fields, "all value types round-trip");
                assert!(replaces.is_empty());
            }
            _ => panic!("expected Upsert first"),
        }
        match &records[1].entry {
            LogEntry::Delete {
                doc_ids,
                external_id,
            } => {
                assert_eq!(doc_ids, &[1]);
                assert_eq!(external_id, "ext_1");
            }
            _ => panic!("expected Delete second"),
        }
    }

    /// Upgrade path: a v2 file recovers, then a `truncate` recreates the file in
    /// v4 framing and subsequent appends round-trip — old and new formats are
    /// never mixed within one file (#822, #1522).
    #[test]
    fn wal_upgrade_v2_to_v4_after_truncate() {
        use std::io::Read as _;

        let wal_storage = make_storage();
        let doc_storage = make_storage();
        write_v2_file(&wal_storage, "test.log", &[sample_record(1, 1)]);

        let log = DocumentLog::new(wal_storage.clone(), "test.log", doc_storage).unwrap();
        assert_eq!(log.read_all().unwrap().len(), 1, "v2 record recovers");

        // Truncate recreates the file; the next append stamps a v4 header.
        log.truncate().unwrap();
        let doc = Document::builder()
            .add_field("embedding", DataValue::Vector(vec![0.5; 32]))
            .build();
        log.append("ext_2", &doc).unwrap();

        let mut header = [0u8; WAL_HEADER_LEN as usize];
        wal_storage
            .open_input("test.log")
            .unwrap()
            .read_exact(&mut header)
            .unwrap();
        assert_eq!(&header[0..4], WAL_MAGIC);
        assert_eq!(header[4], WAL_VERSION, "recreated file is v4");

        let records = log.read_all().unwrap();
        assert_eq!(records.len(), 1, "post-upgrade v4 record recovers");
        assert_eq!(records[0].seq, 2);
    }

    /// Measurement (#822 acceptance): for a vector-heavy record the rkyv
    /// payload (v3, and v4 since #1522) is materially smaller than the v2
    /// JSON payload, because each `f32` is 4 raw bytes instead of a decimal
    /// string. Prints the ratio for the implementation report
    /// (`cargo test -- --nocapture`).
    #[test]
    fn wal_v4_payload_smaller_than_v2_for_vectors() {
        // A 384-dim embedding — the dominant payload in a vector workload.
        let document = || {
            Document::builder()
                .add_field(
                    "title",
                    DataValue::Text("a representative title".to_string()),
                )
                .add_field("embedding", DataValue::Vector(vec![0.123_456_7; 384]))
                .build()
        };

        let json = serde_json::to_vec(&v3_upsert(1, 1, document())).unwrap();
        let rkyv =
            DocumentLog::encode_payload(&LogRecord::from(v3_upsert(1, 1, document()))).unwrap();

        println!(
            "WAL payload size (384-dim vector record): v2 JSON = {} B, v4 rkyv = {} B, ratio = {:.2}x",
            json.len(),
            rkyv.len(),
            json.len() as f64 / rkyv.len() as f64,
        );
        assert!(
            rkyv.len() < json.len(),
            "v4 binary payload ({} B) must be smaller than v2 JSON ({} B)",
            rkyv.len(),
            json.len()
        );
        // The raw vector alone is 384 * 4 = 1536 B; the binary record should be
        // close to that, far below JSON's decimal-string encoding.
        assert!(
            rkyv.len() < json.len() / 2,
            "expected a large reduction for vector-heavy records: v2 {} B vs v4 {} B",
            json.len(),
            rkyv.len()
        );
    }

    /// Measurement (#822 acceptance): replay time of an rkyv WAL (v4, written
    /// by the current writer) versus a v2 (JSON) WAL of the same vector-heavy
    /// records. Print-only — wall-clock is environment-dependent, so this
    /// asserts nothing and just reports the parse speedup for the
    /// implementation report (`cargo test -- --nocapture`).
    #[test]
    fn wal_v4_replay_time_vs_v2() {
        use std::time::Instant;

        const N: u64 = 2000;
        let records: Vec<v3::LogRecord> = (1..=N).map(|i| sample_record(i, i)).collect();

        // v2 (JSON) file.
        let v2_storage = make_storage();
        let v2_doc = make_storage();
        write_v2_file(&v2_storage, "test.log", &records);
        let v2_log = DocumentLog::new(v2_storage, "test.log", v2_doc).unwrap();

        // v4 (rkyv) file, produced by the current writer.
        let v4_storage = make_storage();
        let v4_doc = make_storage();
        let v4_log = DocumentLog::new(v4_storage, "test.log", v4_doc).unwrap();
        for rec in &records {
            if let v3::LogEntry::Upsert {
                external_id,
                document,
                ..
            } = &rec.entry
            {
                v4_log.append(external_id, document).unwrap();
            }
        }

        let t0 = Instant::now();
        let v2_recovered = v2_log.read_all().unwrap();
        let v2_elapsed = t0.elapsed();

        let t1 = Instant::now();
        let v4_recovered = v4_log.read_all().unwrap();
        let v4_elapsed = t1.elapsed();

        assert_eq!(v2_recovered.len() as u64, N);
        assert_eq!(v4_recovered.len() as u64, N);
        println!(
            "WAL replay ({N} vector records): v2 JSON = {:?}, v4 rkyv = {:?}, speedup = {:.2}x",
            v2_elapsed,
            v4_elapsed,
            v2_elapsed.as_secs_f64() / v4_elapsed.as_secs_f64().max(f64::MIN_POSITIVE),
        );
    }

    #[test]
    fn test_set_next_doc_id() {
        let log = make_log();

        // Sync with a higher doc_id from document store.
        log.set_next_doc_id(100);
        assert_eq!(log.next_doc_id(), 100);

        // Setting a lower value should be ignored.
        log.set_next_doc_id(50);
        assert_eq!(log.next_doc_id(), 100);

        // Append should use the higher value.
        let doc = Document::builder()
            .add_field("body", DataValue::Text("hello".to_string()))
            .build();
        let (doc_id, _) = log.append("ext_1", &doc).unwrap();
        assert_eq!(doc_id, 100);
    }

    #[test]
    fn test_store_and_get_document() {
        let log = make_log();

        let doc = Document::builder()
            .add_field("body", DataValue::Text("hello world".to_string()))
            .build();

        // Store document.
        log.store_document(1, doc.clone());

        // Retrieve from pending.
        let retrieved = log.get_document(1).unwrap();
        assert!(retrieved.is_some());
        assert_eq!(
            retrieved.unwrap().fields.get("body"),
            doc.fields.get("body")
        );

        // After commit, retrieve from segment.
        log.commit_documents().unwrap();
        let retrieved = log.get_document(1).unwrap();
        assert!(retrieved.is_some());
    }

    /// Liveness that holds every doc id live but those it lists.
    #[derive(Debug)]
    struct AllBut(Vec<u64>);

    impl DocLiveness for AllBut {
        fn may_be_live(&self, doc_id: u64) -> bool {
            !self.0.contains(&doc_id)
        }

        fn live_upper_bound(&self, start: u64, end: u64) -> u64 {
            (start..=end)
                .filter(|&doc_id| self.may_be_live(doc_id))
                .count() as u64
        }
    }

    /// Issue #1798: a commit drops what an offered liveness snapshot shows
    /// dead only once its watermark reaches the snapshot's last sequence
    /// number, and the pinned reads find what it dropped after the pin was
    /// taken.
    #[test]
    fn pinned_reads_find_what_a_settled_commit_dropped() {
        let log = make_log();
        for doc_id in 1..=2 {
            let doc = Document::builder()
                .add_field("body", DataValue::Text(format!("doc {doc_id}")))
                .build();
            log.store_document(doc_id, doc);
            log.commit_documents().unwrap();
        }
        let pin = log.pin();
        log.offer_liveness(Arc::new(AllBut(vec![1])), 2, 5);
        log.commit_documents_settled(4).unwrap();
        assert!(
            log.segments_hold(1),
            "the snapshot may show a mutation above 4"
        );
        log.commit_documents_settled(5).unwrap();
        assert!(!log.segments_hold(1), "the settled snapshot drops 1");

        let body = |doc: Option<Document>| doc.and_then(|doc| doc.fields.get("body").cloned());
        let expected = Some(DataValue::Text("doc 1".to_string()));
        assert_eq!(body(log.get_document_pinned(&pin, 1).unwrap()), expected);
        assert_eq!(
            body(
                log.get_documents_batch_pinned(&pin, &[1, 2])
                    .unwrap()
                    .remove(&1)
            ),
            expected
        );
        let (mut values, absent) = log
            .get_field_values_batch_pinned(&pin, &[1, 2], "body")
            .unwrap();
        assert_eq!(values.remove(&1), expected);
        assert!(absent.is_empty(), "{absent:?}");
        let after = log.pin();
        assert_eq!(
            log.get_field_values_batch_pinned(&after, &[1, 1], "body")
                .unwrap(),
            (std::collections::HashMap::new(), vec![1]),
            "no document for 1 under a later pin, named once (Issue #1821)"
        );
    }

    /// A log holding the documents of `doc_ids` pending, with nothing
    /// committed.
    fn pending_log(doc_ids: &[u64]) -> DocumentLog {
        let log = make_log();
        for &doc_id in doc_ids {
            let doc = Document::builder()
                .add_field("body", DataValue::Text(format!("doc {doc_id}")))
                .build();
            log.store_document(doc_id, doc);
        }
        log
    }

    /// Issue #1822: a commit leaves out of its new segment the pending
    /// documents a settled liveness snapshot shows dead, and only those; the
    /// pinned reads find what it left out after the pin was taken.
    #[test]
    fn pinned_reads_find_what_a_settled_commit_left_out_of_its_segment() {
        let log = pending_log(&[1, 2]);
        log.offer_liveness(Arc::new(AllBut(vec![1])), 2, 5);
        log.commit_documents_settled(4).unwrap();
        assert!(
            log.segments_hold(1),
            "the snapshot may show a mutation above 4"
        );

        let log = pending_log(&[1, 2]);
        let pin = log.pin();
        log.offer_liveness(Arc::new(AllBut(vec![1])), 2, 5);
        log.commit_documents_settled(5).unwrap();
        assert!(!log.segments_hold(1), "the settled snapshot leaves out 1");
        assert!(log.segments_hold(2));
        assert!(log.get_document(1).unwrap().is_none());

        let body = |doc: Option<Document>| doc.and_then(|doc| doc.fields.get("body").cloned());
        let expected = Some(DataValue::Text("doc 1".to_string()));
        assert_eq!(body(log.get_document_pinned(&pin, 1).unwrap()), expected);
        assert_eq!(
            body(
                log.get_documents_batch_pinned(&pin, &[1, 2])
                    .unwrap()
                    .remove(&1)
            ),
            expected
        );
        let (mut values, absent) = log
            .get_field_values_batch_pinned(&pin, &[1, 2], "body")
            .unwrap();
        assert_eq!(values.remove(&1), expected);
        assert!(absent.is_empty(), "{absent:?}");
        let after = log.pin();
        assert_eq!(
            log.get_field_values_batch_pinned(&after, &[1, 1], "body")
                .unwrap(),
            (std::collections::HashMap::new(), vec![1]),
            "no document for 1 under a later pin, named once (Issue #1821)"
        );
    }

    /// Issue #1822: the public `commit_documents` writes every pending
    /// document, whatever liveness was offered.
    #[test]
    fn commit_documents_writes_every_pending_document() {
        let log = pending_log(&[1, 2]);
        log.offer_liveness(Arc::new(AllBut(vec![1])), 2, 5);
        log.commit_documents().unwrap();
        assert!(log.segments_hold(1) && log.segments_hold(2));
    }

    /// Append `external_id` and return the seq the WAL assigned it.
    fn append_named(log: &DocumentLog, external_id: &str) -> SeqNumber {
        log.append(external_id, &small_doc()).unwrap().1
    }

    /// The `external_id`s still present in the WAL, in seq order.
    fn surviving_ids(log: &DocumentLog) -> Vec<String> {
        log.read_all().unwrap().into_iter().map(id_of).collect()
    }

    /// The external id `record` is for.
    fn id_of(record: LogRecord) -> String {
        match record.entry {
            LogEntry::Upsert { external_id, .. } | LogEntry::Delete { external_id, .. } => {
                external_id
            }
        }
    }

    /// #876: `truncate_retaining_after` keeps only records with `seq` strictly
    /// greater than the retain point — this is the primitive the commit ladder
    /// relies on to preserve a mutation that raced the commit instead of losing
    /// it to a whole-file truncate.
    #[test]
    fn truncate_retaining_after_keeps_only_later_records() {
        let log = make_log();
        append_named(&log, "a"); // seq 1
        let retain_from = append_named(&log, "b"); // seq 2 — the commit's snapshot
        append_named(&log, "c"); // seq 3 — raced the commit
        append_named(&log, "d"); // seq 4 — also raced

        log.truncate_retaining_after(retain_from).unwrap();

        assert_eq!(
            surviving_ids(&log),
            vec!["c".to_string(), "d".to_string()],
            "only records appended after the retain point must survive"
        );
    }

    /// #876: when nothing was appended past the retain point, the result must
    /// be indistinguishable from the historical whole-file truncate — the
    /// no-concurrency common case must not pay for the read-back/rewrite path.
    #[test]
    fn truncate_retaining_after_is_a_full_truncate_when_nothing_raced() {
        let log = make_log();
        append_named(&log, "a");
        let retain_from = append_named(&log, "b");

        log.truncate_retaining_after(retain_from).unwrap();

        assert!(
            surviving_ids(&log).is_empty(),
            "no record raced the retain point, so none should survive"
        );
        // The file itself is empty (the fast path recreates it, same as `truncate`).
        assert_eq!(
            log.wal_storage.file_size(&log.wal_path).unwrap(),
            0,
            "the fast path must leave a zero-byte file, matching `truncate()`"
        );
    }

    /// #876: `truncate()` (used by every caller that has nothing to retain,
    /// e.g. tests exercising the historical behavior) is unaffected — it is
    /// `truncate_retaining_after(SeqNumber::MAX)`, so it always takes the fast
    /// path and wipes everything.
    #[test]
    fn truncate_still_wipes_everything() {
        let log = make_log();
        append_named(&log, "a");
        append_named(&log, "b");

        log.truncate().unwrap();

        assert!(surviving_ids(&log).is_empty());
    }

    /// #876: a delete record appended after the retain point must survive the
    /// truncate exactly like an upsert — the retain filter is entry-agnostic.
    #[test]
    fn truncate_retaining_after_preserves_a_racing_delete() {
        let log = make_log();
        let retain_from = append_named(&log, "a");
        log.append_delete(&[1], "b").unwrap();

        log.truncate_retaining_after(retain_from).unwrap();

        assert_eq!(surviving_ids(&log), vec!["b".to_string()]);
    }

    /// #876: after a partial truncate, the WAL is still a well-formed file that
    /// further appends and a fresh `read_all` can build on — the rewritten tail
    /// must stamp a valid header, not just raw frames.
    #[test]
    fn truncate_retaining_after_leaves_a_well_formed_wal_for_further_appends() {
        let log = make_log();
        let retain_from = append_named(&log, "a");
        append_named(&log, "b");

        log.truncate_retaining_after(retain_from).unwrap();
        append_named(&log, "c");

        assert_eq!(
            surviving_ids(&log),
            vec!["b".to_string(), "c".to_string()],
            "a further append after the partial truncate must be readable \
             alongside the retained tail"
        );
    }

    /// #1010: the batch fetch must agree with N individual fetches,
    /// including the newest-wins resolution when the same doc id exists
    /// in several committed segments (`get_document` scans segments in
    /// reverse and takes the first hit; the batch path scans forward and
    /// overwrites — both must land on the newest copy).
    #[test]
    fn get_documents_batch_matches_individual_gets() {
        let log = make_log();

        let body = |t: &str| {
            Document::builder()
                .add_field("body", DataValue::Text(t.to_string()))
                .build()
        };

        // Segment 1: docs 1 and 2.
        log.store_document(1, body("one-old"));
        log.store_document(2, body("two"));
        log.commit_documents().unwrap();
        // Segment 2: doc 1 superseded, doc 3 added.
        log.store_document(1, body("one-new"));
        log.store_document(3, body("three"));
        log.commit_documents().unwrap();

        let ids = [1u64, 2, 3, 999];
        let batch = log.get_documents_batch(&ids).unwrap();

        for id in ids {
            let single = log.get_document(id).unwrap();
            assert_eq!(
                batch.get(&id).map(|d| d.fields.get("body")),
                single.as_ref().map(|d| d.fields.get("body")),
                "batch and single fetch must agree for doc {id}"
            );
        }
        assert_eq!(
            batch.get(&1).unwrap().fields.get("body"),
            Some(&DataValue::Text("one-new".to_string())),
            "the newest copy must win across segments"
        );
        assert!(!batch.contains_key(&999), "missing ids must be absent");
    }

    /// #1010: the batch path now populates and reads the document cache.
    /// A doc superseded after being cached must still resolve to its new
    /// content — i.e. the cache stays coherent.
    #[test]
    fn get_documents_batch_stays_coherent_after_update() {
        let log = make_log();

        let body = |t: &str| {
            Document::builder()
                .add_field("body", DataValue::Text(t.to_string()))
                .build()
        };

        log.store_document(1, body("before"));
        log.commit_documents().unwrap();

        // Warm the cache through the batch path.
        let warm = log.get_documents_batch(&[1]).unwrap();
        assert_eq!(
            warm.get(&1).unwrap().fields.get("body"),
            Some(&DataValue::Text("before".to_string()))
        );

        // Supersede it and re-fetch: the stale cached copy must not win.
        log.store_document(1, body("after"));
        log.commit_documents().unwrap();

        let refetched = log.get_documents_batch(&[1]).unwrap();
        assert_eq!(
            refetched.get(&1).unwrap().fields.get("body"),
            Some(&DataValue::Text("after".to_string())),
            "the batch path must not serve a stale cached document"
        );
        // And the single-document path must agree.
        assert_eq!(
            log.get_document(1).unwrap().unwrap().fields.get("body"),
            Some(&DataValue::Text("after".to_string()))
        );
    }

    /// An output that writes only the first `budget` bytes of the next
    /// `write` and fails it, then passes every later write through: one
    /// append torn partway (Issue #1492).
    #[derive(Debug)]
    struct TornOutput {
        inner: Box<dyn crate::storage::StorageOutput>,
        budget: Option<usize>,
    }

    impl std::io::Write for TornOutput {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            match self.budget.take() {
                Some(budget) => {
                    self.inner.write_all(&buf[..budget.min(buf.len())])?;
                    Err(std::io::Error::other("injected torn write"))
                }
                None => self.inner.write(buf),
            }
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }

    impl std::io::Seek for TornOutput {
        fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    impl crate::storage::StorageOutput for TornOutput {
        fn flush_and_sync(&mut self) -> Result<()> {
            self.inner.flush_and_sync()
        }

        fn position(&self) -> Result<u64> {
            self.inner.position()
        }

        fn close(&mut self) -> Result<()> {
            self.inner.close()
        }
    }

    /// Issue #1492: an append that wrote only part of its frame makes every
    /// later append fail. `read_all` stops at the first bad record, so a
    /// record appended after the partial frame used to be lost on the next
    /// open although its append returned `Ok`.
    #[test]
    fn a_partially_written_record_refuses_later_appends() {
        let wal_storage = make_storage();
        let doc_storage = make_storage();
        let log = DocumentLog::new(wal_storage.clone(), "test.log", doc_storage.clone()).unwrap();
        let doc = |text: &str| {
            Document::builder()
                .add_field("body", DataValue::Text(text.to_string()))
                .build()
        };
        log.append("first", &doc("first")).unwrap();

        // Tear the next append two bytes into its length prefix.
        {
            let mut guard = log.wal_writer.lock();
            let state = guard.as_mut().unwrap();
            let scratch = wal_storage.create_output("scratch").unwrap();
            let inner = std::mem::replace(&mut state.out, scratch);
            state.out = Box::new(TornOutput {
                inner,
                budget: Some(2),
            });
        }
        let err = log.append("second", &doc("second")).unwrap_err();
        assert!(err.to_string().contains("injected torn write"), "{err}");

        // The output works again; the log must refuse anyway.
        let err = log.append("third", &doc("third")).unwrap_err();
        assert!(err.to_string().contains("partially written"), "{err}");
        let err = log.append_delete(&[1], "first").unwrap_err();
        assert!(err.to_string().contains("partially written"), "{err}");

        drop(log);
        let reopened = DocumentLog::new(wal_storage, "test.log", doc_storage).unwrap();
        let records = reopened.read_all().unwrap();
        assert_eq!(
            records.len(),
            1,
            "only the record before the partial frame is in the WAL"
        );
    }

    /// An output whose writes, flushes and syncs fail while `failing` is
    /// set.
    #[derive(Debug)]
    struct FlakyOutput {
        inner: Box<dyn crate::storage::StorageOutput>,
        failing: Arc<AtomicBool>,
    }

    impl FlakyOutput {
        fn check(&self) -> std::io::Result<()> {
            if self.failing.load(Ordering::SeqCst) {
                return Err(std::io::Error::other("injected flush failure"));
            }
            Ok(())
        }
    }

    impl std::io::Write for FlakyOutput {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.check()?;
            self.inner.write(buf)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.check()?;
            self.inner.flush()
        }
    }

    impl std::io::Seek for FlakyOutput {
        fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    impl crate::storage::StorageOutput for FlakyOutput {
        fn flush_and_sync(&mut self) -> Result<()> {
            self.check()?;
            self.inner.flush_and_sync()
        }

        fn position(&self) -> Result<u64> {
            self.inner.position()
        }

        fn close(&mut self) -> Result<()> {
            self.inner.close()
        }
    }

    /// Issue #1804: when the WAL cannot be flushed as a commit truncates
    /// it, the writer keeps the record it has not synced, so a later flush
    /// writes it. The truncation used to take the writer out first and drop
    /// it on the failure, with no mark that the WAL was torn, so the WAL
    /// lost the record and a later flush did nothing.
    #[test]
    fn a_truncation_that_cannot_flush_keeps_the_unsynced_records() {
        let wal_storage = make_storage();
        let log = DocumentLog::with_sync_policy(
            wal_storage.clone(),
            "test.log",
            make_storage(),
            WalSyncPolicy::Group {
                max_records: usize::MAX,
                max_bytes: usize::MAX,
                max_interval: None,
            },
        )
        .unwrap();
        let doc = Document::builder()
            .add_field("body", DataValue::Text("first".to_string()))
            .build();
        log.append("first", &doc).unwrap();
        assert!(log.wal_is_dirty(), "precondition: the record is unsynced");

        let failing = Arc::new(AtomicBool::new(true));
        {
            let mut guard = log.wal_writer.lock();
            let state = guard.as_mut().unwrap();
            let scratch = wal_storage.create_output("scratch").unwrap();
            let inner = std::mem::replace(&mut state.out, scratch);
            state.out = Box::new(FlakyOutput {
                inner,
                failing: Arc::clone(&failing),
            });
        }
        let err = log.truncate_retaining_after(0).unwrap_err();
        assert!(err.to_string().contains("injected flush failure"), "{err}");
        assert!(
            log.wal_is_dirty(),
            "the writer must keep the record it could not flush"
        );

        failing.store(false, Ordering::SeqCst);
        log.flush_wal().unwrap();
        assert!(!log.wal_is_dirty(), "the later flush must write the record");
        drop(log);
        assert_eq!(reopen(&wal_storage).read_all().unwrap().len(), 1);
    }

    /// A log over the WAL `test.log` in `wal_storage`, as an open after a
    /// crash sees it, with a fresh document store.
    fn reopen(wal_storage: &Arc<dyn Storage>) -> DocumentLog {
        DocumentLog::new(wal_storage.clone(), "test.log", make_storage()).unwrap()
    }

    /// The bytes of the WAL `test.log`.
    fn wal_file(wal_storage: &Arc<dyn Storage>) -> Vec<u8> {
        let mut bytes = Vec::new();
        wal_storage
            .open_input("test.log")
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        bytes
    }

    /// Replace the WAL `test.log` with `bytes`.
    fn write_wal_file(wal_storage: &Arc<dyn Storage>, bytes: &[u8]) {
        let mut out = wal_storage.create_output("test.log").unwrap();
        out.write_all(bytes).unwrap();
        out.flush_and_sync().unwrap();
        out.close().unwrap();
    }

    /// Drop the last 3 bytes of the WAL `test.log`, as a crash partway
    /// through writing its last record would.
    fn tear_last_record(wal_storage: &Arc<dyn Storage>) {
        let bytes = wal_file(wal_storage);
        write_wal_file(wal_storage, &bytes[..bytes.len() - 3]);
    }

    /// Issue #1503: `read_all` cuts a WAL that ends in a partially written
    /// record back to its last complete record, so a record appended after
    /// it survives the next open. Appended behind the partial frame, it was
    /// lost: the next `read_all` stopped at the partial frame again.
    #[test]
    fn an_append_after_a_partial_frame_survives_a_reopen() {
        let wal_storage = make_storage();
        let log = reopen(&wal_storage);
        append_named(&log, "a");
        let complete_len = wal_storage.file_size("test.log").unwrap();
        append_named(&log, "b");
        drop(log);
        tear_last_record(&wal_storage);

        let log = reopen(&wal_storage);
        assert_eq!(surviving_ids(&log), vec!["a"]);
        assert_eq!(
            wal_storage.file_size("test.log").unwrap(),
            complete_len,
            "the WAL ends where the record of `a` ends"
        );
        append_named(&log, "c");
        drop(log);

        assert_eq!(surviving_ids(&reopen(&wal_storage)), vec!["a", "c"]);
    }

    /// The ids of the records `replay` has left.
    fn replayed_ids(replay: &mut WalReplay<'_>) -> Vec<String> {
        std::iter::from_fn(|| replay.next_record().unwrap())
            .map(id_of)
            .collect()
    }

    /// Issue #630: a replay reads a record only when it is asked for, so an
    /// open needs no memory for the whole WAL. It returns the records
    /// `read_all` does, and raises the counters as it does.
    #[test]
    fn a_replay_reads_one_record_at_a_time() {
        let wal_storage = make_storage();
        let log = reopen(&wal_storage);
        for id in ["a", "b", "c"] {
            append_named(&log, id);
        }
        let counters = (log.last_seq(), log.next_doc_id());
        drop(log);

        let log = reopen(&wal_storage);
        let mut replay = log.replay().unwrap();
        for read in 1..=2 {
            assert!(replay.next_record().unwrap().is_some());
            let reader = replay.reader.as_ref().unwrap();
            assert_eq!(reader.records, read);
            assert!(reader.position < reader.size, "read past record {read}");
        }
        assert_eq!(replayed_ids(&mut replay), vec!["c"]);
        replay.finish().unwrap();
        assert_eq!((log.last_seq(), log.next_doc_id()), counters);

        // Nothing was cut: the records are still there.
        assert_eq!(surviving_ids(&reopen(&wal_storage)), vec!["a", "b", "c"]);
    }

    /// Issue #630: a finished replay cuts a partially written record off the
    /// end of the WAL, as `read_all` does, so an append after it survives.
    #[test]
    fn a_finished_replay_cuts_a_partial_frame() {
        let wal_storage = make_storage();
        let log = reopen(&wal_storage);
        append_named(&log, "a");
        let complete_len = wal_storage.file_size("test.log").unwrap();
        append_named(&log, "b");
        drop(log);
        tear_last_record(&wal_storage);

        let log = reopen(&wal_storage);
        let mut replay = log.replay().unwrap();
        assert_eq!(replayed_ids(&mut replay), vec!["a"]);
        replay.finish().unwrap();
        assert_eq!(wal_storage.file_size("test.log").unwrap(), complete_len);
        append_named(&log, "c");
        drop(log);

        assert_eq!(surviving_ids(&reopen(&wal_storage)), vec!["a", "c"]);
    }

    /// Issue #630: a replay stops for good at the first bad record, however
    /// often the next one is asked for: a record after it must not be applied
    /// without the one that was lost.
    #[test]
    fn a_replay_returns_nothing_after_a_bad_record() {
        let wal_storage = make_storage();
        let log = reopen(&wal_storage);
        append_named(&log, "a");
        let second = wal_storage.file_size("test.log").unwrap() as usize;
        append_named(&log, "b");
        append_named(&log, "c");
        drop(log);
        let mut bytes = wal_file(&wal_storage);
        // The first byte of the body of `b`, after its length and CRC.
        bytes[second + 8] ^= 0xFF;
        write_wal_file(&wal_storage, &bytes);

        let log = reopen(&wal_storage);
        let mut replay = log.replay().unwrap();
        assert_eq!(replayed_ids(&mut replay), vec!["a"]);
        assert!(replay.next_record().unwrap().is_none());
        replay.finish().unwrap();
        assert_eq!(wal_storage.file_size("test.log").unwrap(), second as u64);
    }

    /// Issue #1503: the same with no complete record before the partial
    /// one, as a crash during the first append after a commit emptied the
    /// WAL leaves it: `read_all` keeps only the header.
    #[test]
    fn an_append_after_a_lone_partial_frame_survives_a_reopen() {
        let wal_storage = make_storage();
        let log = reopen(&wal_storage);
        append_named(&log, "a");
        drop(log);
        tear_last_record(&wal_storage);

        let log = reopen(&wal_storage);
        assert!(surviving_ids(&log).is_empty());
        assert_eq!(
            wal_file(&wal_storage),
            [&WAL_MAGIC[..], &[WAL_VERSION]].concat()
        );
        append_named(&log, "b");
        drop(log);

        assert_eq!(surviving_ids(&reopen(&wal_storage)), vec!["b"]);
    }

    /// Issue #1503: a crash while the first append after a commit wrote the
    /// file header leaves only part of it. `read_all` empties the file, so
    /// the next append writes a whole header first. Kept, the partial
    /// header made the file read as a header-less legacy WAL that the
    /// append's record could not be read back from.
    #[test]
    fn an_append_after_a_partial_header_survives_a_reopen() {
        let wal_storage = make_storage();
        write_wal_file(&wal_storage, &WAL_MAGIC[..3]);

        let log = reopen(&wal_storage);
        assert!(surviving_ids(&log).is_empty());
        assert_eq!(wal_storage.file_size("test.log").unwrap(), 0);
        append_named(&log, "a");
        drop(log);

        assert_eq!(surviving_ids(&reopen(&wal_storage)), vec!["a"]);
    }

    /// Issues #1503, #1507: a WAL whose header names a version this build
    /// does not know holds records a newer build can read, so `read_all`
    /// fails with an error that names the version and leaves the file as it
    /// is, instead of cutting the records it cannot read (#1503) or reading
    /// nothing, which let the next append write behind them and the next
    /// commit truncate them (#1507). An append without a `read_all` first is
    /// refused the same way.
    #[test]
    fn a_wal_of_an_unknown_version_is_refused_and_left_as_it_is() {
        let wal_storage = make_storage();
        let mut bytes = WAL_MAGIC.to_vec();
        bytes.push(WAL_VERSION + 1);
        bytes.extend_from_slice(&frame_v2(b"a record this build cannot decode"));
        write_wal_file(&wal_storage, &bytes);

        let log = reopen(&wal_storage);
        let err = log.read_all().unwrap_err();
        assert!(
            matches!(&err, crate::error::LaurusError::IncompatibleFormat(message)
                if message.contains(&format!("format version {}", WAL_VERSION + 1))),
            "{err}"
        );
        let err = log.append("a", &small_doc()).unwrap_err();
        assert!(
            matches!(err, crate::error::LaurusError::IncompatibleFormat(_)),
            "{err}"
        );
        let err = reopen(&wal_storage).append_delete(&[1], "a").unwrap_err();
        assert!(
            matches!(err, crate::error::LaurusError::IncompatibleFormat(_)),
            "{err}"
        );
        assert_eq!(wal_file(&wal_storage), bytes);
    }

    /// Issue #1799: the sweep of the WAL's temporary files on open lists
    /// only the names that start with the WAL's, so on a `FileStorage` it
    /// reads the directory that holds the WAL and none under it, such as
    /// the stores' directories next to the engine's WAL.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn the_sweep_of_temporary_files_reads_no_directory_under_the_wal_s() {
        use crate::storage::file::{FileStorage, FileStorageConfig, ListTrace};

        let dir = tempfile::TempDir::new().unwrap();
        let root = dir.path();
        std::fs::write(root.join("test.log_0.tmp"), b"leftover").unwrap();
        std::fs::create_dir(root.join("documents")).unwrap();
        std::fs::write(root.join("documents").join("doc_segment_0.docs"), b"x").unwrap();
        let wal_storage: Arc<dyn Storage> =
            Arc::new(FileStorage::new(root, FileStorageConfig::new(root)).unwrap());
        let log = DocumentLog::new(wal_storage, "test.log", make_storage()).unwrap();

        let trace = ListTrace::start();
        log.read_all().unwrap();
        let dirs = trace.dirs();
        drop(trace);

        assert!(
            !root.join("test.log_0.tmp").exists(),
            "the leftover was kept"
        );
        assert!(
            dirs.contains(&root.to_path_buf()),
            "the root was not read: {dirs:?}"
        );
        assert!(
            !dirs.contains(&root.join("documents")),
            "documents was read: {dirs:?}"
        );
    }

    /// Issue #1503: `read_all` does not cut the WAL while an append handle
    /// is open. Under [`WalSyncPolicy::Group`], a `FileStorage` writer
    /// writes its buffer out when the buffer fills, which can be partway
    /// through a record, so the file ends in a partial frame whose rest is
    /// still in the buffer. A cut would replace the file under the handle,
    /// and the rest of that record would go to the replaced file.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn read_all_does_not_cut_a_record_an_open_writer_is_still_writing() {
        use crate::storage::file::{FileStorage, FileStorageConfig};

        let dir = tempfile::TempDir::new().unwrap();
        let mut config = FileStorageConfig::new(dir.path());
        config.buffer_size = 64 * 1024;
        let wal_storage: Arc<dyn Storage> = Arc::new(FileStorage::new(dir.path(), config).unwrap());
        let log = DocumentLog::with_sync_policy(
            wal_storage.clone(),
            "test.log",
            make_storage(),
            WalSyncPolicy::group_with_defaults(),
        )
        .unwrap();
        // 40 KiB each: the second record does not fit in the buffer after
        // the first, so the writer writes the buffer out after its length
        // prefix and CRC, and keeps its payload.
        let big = Document::builder()
            .add_field("body", DataValue::Text("x".repeat(40 * 1024)))
            .build();
        log.append("a", &big).unwrap();
        log.append("b", &big).unwrap();
        assert_eq!(
            log.read_all().unwrap().len(),
            1,
            "precondition: the file ends partway through the record of `b`"
        );
        log.flush_wal().unwrap();
        drop(log);

        let reopened = DocumentLog::new(wal_storage, "test.log", make_storage()).unwrap();
        assert_eq!(surviving_ids(&reopened), vec!["a", "b"]);
    }
}
