//! Segmented storage for documents (Unified).
//!
//! This module provides a way to store and retrieve documents in segments,
//! avoiding the need to keep all documents in memory or a single massive JSON file.
//!
//! Documents wait in memory until they are written as a segment: by the next
//! commit, or by the engine before a put that finds more than 64 MiB of them
//! (Issue #630), so that memory does not grow with the number of documents
//! put between two commits. A segment the engine writes this way is read like
//! any other, but the manifest names it only from the next commit on. After a
//! crash before that, opening the store deletes its file, and the WAL still
//! holds its documents.
//!
//! A commit writes the documents still in memory as one segment, and also
//! merges adjacent runs of segments into one (Issue #1798), so the number of
//! segments stays bounded as commits add them. A run of 10 segments merges
//! when their file sizes are within a factor of 8, and a run of any sizes
//! once there are more than 100 segments; the cheapest run goes first, and
//! no merge writes a segment over 5 GiB. A commit takes no more merges once
//! they have read 64 MiB of segment files, but those that bound the number
//! of segments (Issue #1820): its first merge always runs, so it reads at
//! most that and its last merge's inputs, and the commits after it take over
//! the rest.
//!
//! The engine's commits also tell the merges which documents are deleted or
//! replaced, and the merges drop them. A segment's size then counts only the
//! share of its documents estimated live, as Lucene's `LogMergePolicy` does
//! by default, and a segment at least half of whose documents are dead is
//! rewritten alone. A commit also leaves the pending documents that are
//! already deleted or replaced out of its new segment, under the same rule
//! (Issue #1822), so they are never written. Neither lowers the largest doc
//! id the segments cover, from which an opened store numbers new documents:
//! a merge result and a commit's segment cover the ids of all their
//! documents, even those left out. A read that took its doc ids from another
//! store before a merge or a commit dropped their documents still finds
//! them: it holds a pin, which keeps the segments merges remove readable,
//! and their files on storage, and the pending documents commits leave out
//! in memory, until it drops.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use lru::LruCache;
use serde::{Deserialize, Serialize};

use crate::data::Document;
use crate::error::{LaurusError, Result};
use crate::storage::manifest as manifest_io;
use crate::storage::structured::{ChecksumStatus, StructReader, StructWriter, ends_in_footer};
use crate::storage::{Storage, StorageInput};
use crate::util::alloc_bounds::checked_capacity_u64;

/// Default capacity for the document LRU cache.
const DEFAULT_DOC_CACHE_CAPACITY: usize = 1024;

/// How large the pending documents may get, as estimated, before the engine
/// writes them as a segment ahead of the next put (Issue #630): 64 MiB, as
/// the lexical writer's buffer.
const MAX_PENDING_BYTES: usize = 64 * 1024 * 1024;

/// How many adjacent segments one merge takes (Issue #1798), as the lexical
/// store's default `merge_factor`.
const MERGE_FACTOR: usize = 10;

/// Above this many segments, a merge takes the cheapest run of segments
/// whatever their sizes (Issue #1798), as the lexical store's default
/// `max_segments`.
const MAX_SEGMENTS: usize = 100;

/// The largest segment a merge writes, in bytes (Issue #1798): 5 GiB, the
/// default of Lucene's `TieredMergePolicy.maxMergedSegmentMB`.
const MAX_MERGED_SEGMENT_BYTES: u64 = 5 * 1024 * 1024 * 1024;

/// How many segments one commit merges at most (Issue #1798). It lets a
/// store left with thousands of segments by an older build catch up in tens
/// of commits rather than thousands, and bounds how many segments one commit
/// merges.
const MAX_MERGE_INPUTS_PER_COMMIT: usize = 1000;

/// How many bytes of segment files one commit's merges read before it takes
/// no more merges, but those that bound the segment count (Issue #1820):
/// 64 MiB. A merge reads its inputs whole, so after a large deletion, when
/// many segments are mostly dead at once, the commit that rewrites them all
/// takes about 1 ms per MB read (Linux, NVMe); the commits after it take
/// over the rest. At 64 MiB, a commit's merges add about 70 to 100 ms.
const MAX_MERGE_READ_BYTES_PER_COMMIT: u64 = 64 * 1024 * 1024;

/// How far apart the file sizes of a run of segments may be for it to merge
/// while the store is within [`MAX_SEGMENTS`]: the largest at most this many
/// times the smallest, as in the lexical store's auto-merge.
const MERGE_TIER_RATIO: u64 = 8;

/// When a document store merges its segments (Issue #1798).
///
/// A merge takes an adjacent run of segments, in the order of the store's
/// list, and writes one segment in its place. Reads resolve a document id
/// held by several segments to the copy of the last one in the list, so a
/// run merged in place, keeping the copy of its last segment holding each
/// id, returns the same document for every id as before.
///
/// Like Lucene's `TieredMergePolicy`, a run is taken while its segments'
/// file sizes are similar, which bounds how often a byte is rewritten, and
/// a run of any sizes is taken while the store has more than
/// [`max_segments`](Self::max_segments). The cheapest run (the smallest
/// total size) goes first.
///
/// When the merges drop dead documents, a segment's size is its file size
/// scaled by the share of its documents estimated live, as Lucene's
/// `LogMergePolicy` does by default (`calibrateSizeByDeletes`), so a segment
/// that is mostly dead merges with smaller ones. A segment at least half of
/// whose documents are dead can also be rewritten alone, as Lucene's
/// `TieredMergePolicy` may merge a single segment to reclaim deletes.
///
/// A commit takes no more merges once they read
/// [`max_read_bytes_per_commit`](Self::max_read_bytes_per_commit) bytes of
/// segment files (Issue #1820), but those that bound the segment count, so
/// that a large deletion spreads its rewrites over several commits. Its
/// first merge always runs, so a commit reads at most that budget plus its
/// last merge's inputs, besides the merges that bound the count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MergePolicy {
    /// How many adjacent segments one merge takes.
    pub(crate) merge_factor: usize,
    /// Above this many segments, a run of any sizes merges.
    pub(crate) max_segments: usize,
    /// A run whose total file size is over this does not merge.
    pub(crate) max_merged_bytes: u64,
    /// How many segments one commit merges at most.
    pub(crate) max_inputs_per_commit: usize,
    /// How many bytes of segment files one commit's merges read before it
    /// takes no more, but those that bound the segment count.
    pub(crate) max_read_bytes_per_commit: u64,
}

impl Default for MergePolicy {
    fn default() -> Self {
        Self {
            merge_factor: MERGE_FACTOR,
            max_segments: MAX_SEGMENTS,
            max_merged_bytes: MAX_MERGED_SEGMENT_BYTES,
            max_inputs_per_commit: MAX_MERGE_INPUTS_PER_COMMIT,
            max_read_bytes_per_commit: MAX_MERGE_READ_BYTES_PER_COMMIT,
        }
    }
}

impl MergePolicy {
    /// The runs of segments one commit merges, as ranges of positions in
    /// the store's list, in ascending order and not overlapping.
    ///
    /// A run has `merge_factor` segments (at least 2), a total size of at
    /// most `max_merged_bytes`, and, while the count is within
    /// `max_segments`, sizes within [`MERGE_TIER_RATIO`] of each other. A
    /// segment `alone` allows is also a run on its own, within
    /// `max_merged_bytes`. Runs are taken cheapest first, until none
    /// qualifies or the next would take the commit past
    /// `max_inputs_per_commit` segments. On a tie, the run that reads fewer
    /// bytes goes first, then a run of `merge_factor` before one of one
    /// segment, then the earliest (Issue #1820): a window of segments whose
    /// documents are all dead costs no more than each of them alone, but
    /// reads all their files at once. The count each run leaves is what
    /// decides whether the next must be of similar sizes.
    ///
    /// Once the runs taken read `max_read_bytes_per_commit` bytes, only
    /// runs of any sizes taken while the count is over `max_segments` are
    /// still taken: they bound the count (Issue #1820).
    ///
    /// # Arguments
    ///
    /// * `sizes` - The size of each segment, in list order, as merges weigh
    ///   it.
    /// * `reads` - The bytes a merge reads of each segment: its file size.
    /// * `blocked` - For each segment, whether it must not be merged.
    /// * `failed` - Runs not to take again.
    /// * `alone` - For each segment, whether it may be rewritten alone.
    pub(crate) fn select(
        &self,
        sizes: &[u64],
        reads: &[u64],
        blocked: &[bool],
        failed: &HashSet<Range<usize>>,
        alone: &[bool],
    ) -> Vec<Range<usize>> {
        let width = self.merge_factor.max(2);
        let n = sizes.len();
        let cap = u128::from(self.max_merged_bytes);
        let budget = u128::from(self.max_read_bytes_per_commit);
        // u128, so that the sum of any run is exact.
        let prefix_sums = |values: &[u64]| {
            let mut prefix = Vec::with_capacity(values.len() + 1);
            prefix.push(0u128);
            for &value in values {
                prefix.push(prefix[prefix.len() - 1] + u128::from(value));
            }
            prefix
        };
        let prefix = prefix_sums(sizes);
        let read_prefix = prefix_sums(reads);
        // A run's order key: its total size, the bytes it reads, and 0 for a
        // run of `merge_factor` or 1 for one of one segment.
        type Key = (u128, u128, u8);
        let mut taken = blocked.to_vec();
        let mut count = n;
        let mut inputs = 0;
        let mut read = 0u128;
        let mut runs = Vec::new();
        loop {
            let any_sizes = count > self.max_segments;
            // Past the budget, only the runs that bound the count.
            let spent = read >= budget;
            // The cheapest run so far: its key and its positions.
            let mut best: Option<(Key, Range<usize>)> = None;
            let beats = |key: &Key, best: &Option<(Key, Range<usize>)>| {
                best.as_ref().is_none_or(|(cheapest, _)| key < cheapest)
            };
            if inputs + width <= self.max_inputs_per_commit && (any_sizes || !spent) {
                // How many segments up to `end` are free to take.
                let mut free = 0;
                for end in 0..n {
                    free = if taken[end] { 0 } else { free + 1 };
                    if free < width {
                        continue;
                    }
                    let start = end + 1 - width;
                    let total = prefix[end + 1] - prefix[start];
                    let key = (total, read_prefix[end + 1] - read_prefix[start], 0);
                    if total > cap
                        || !beats(&key, &best)
                        || (!any_sizes && !similar_sizes(&sizes[start..=end]))
                        || failed.contains(&(start..end + 1))
                    {
                        continue;
                    }
                    best = Some((key, start..end + 1));
                }
            }
            if inputs < self.max_inputs_per_commit && !spent {
                for position in 0..n {
                    let total = u128::from(sizes[position]);
                    let key = (total, u128::from(reads[position]), 1);
                    if !alone[position]
                        || taken[position]
                        || total > cap
                        || !beats(&key, &best)
                        || failed.contains(&(position..position + 1))
                    {
                        continue;
                    }
                    best = Some((key, position..position + 1));
                }
            }
            let Some(((_, run_read, _), run)) = best else {
                break;
            };
            taken[run.clone()].fill(true);
            count -= run.len() - 1;
            inputs += run.len();
            read += run_read;
            runs.push(run);
        }
        runs.sort_by_key(|run| run.start);
        runs
    }
}

/// `size` scaled by `kept / count`: the size of a segment of `count`
/// documents counting only the `kept` estimated live.
fn pro_rated(size: u64, kept: u64, count: u64) -> u64 {
    if count == 0 || size == u64::MAX {
        return size;
    }
    // At most `size`, since `kept` is at most `count`.
    (u128::from(size) * u128::from(kept.min(count)) / u128::from(count)) as u64
}

/// Which doc ids may still be live, for a merge to drop the others (Issue
/// #1798). The engine gives the document store its lexical index's, which
/// every stored document enters through `_id`.
pub(crate) trait DocLiveness: Send + Sync + std::fmt::Debug {
    /// Whether `doc_id` may still be live: `false` only when no segment of
    /// the index holds it live.
    fn may_be_live(&self, doc_id: u64) -> bool;

    /// An upper bound on how many ids of `[start, end]`
    /// [`may_be_live`](Self::may_be_live) accepts.
    fn live_upper_bound(&self, start: u64, end: u64) -> u64;
}

/// What a commit's merges drop (Issue #1798), and what the commit leaves out
/// of its new segment of the pending documents (Issue #1822): the documents
/// whose doc id is at most `droppable_through` and that `liveness` says are
/// not live.
///
/// The bound leaves out the documents a racing commit may have written to
/// the document store, or a commit may find pending, before lexical held
/// them: lexical's liveness says nothing about those.
#[derive(Debug, Clone)]
pub(crate) struct DropRule {
    liveness: Arc<dyn DocLiveness>,
    droppable_through: u64,
}

impl DropRule {
    /// A rule dropping what `liveness` says is dead, at or below
    /// `droppable_through`.
    pub(crate) fn new(liveness: Arc<dyn DocLiveness>, droppable_through: u64) -> Self {
        Self {
            liveness,
            droppable_through,
        }
    }

    /// Whether a merge drops, or a commit leaves out, the document of
    /// `doc_id`.
    fn drops(&self, doc_id: u64) -> bool {
        doc_id <= self.droppable_through && !self.liveness.may_be_live(doc_id)
    }

    /// How many of `segment`'s documents a merge keeps, at most: the ids of
    /// its range that may be live, and every id above `droppable_through`.
    /// So a merge drops at least `doc_count` minus this.
    fn kept_estimate(&self, segment: &DocumentSegment) -> u64 {
        let count = segment.doc_count as u64;
        if segment.start_doc_id > self.droppable_through {
            return count;
        }
        let checked_end = segment.end_doc_id.min(self.droppable_through);
        let unchecked = segment.end_doc_id - checked_end;
        count.min(
            self.liveness
                .live_upper_bound(segment.start_doc_id, checked_end)
                .saturating_add(unchecked),
        )
    }
}

/// Whether the largest of `sizes` is at most [`MERGE_TIER_RATIO`] times the
/// smallest (a size of `0` counting as `1`).
fn similar_sizes(sizes: &[u64]) -> bool {
    let smallest = sizes.iter().copied().min().unwrap_or(0).max(1);
    let largest = sizes.iter().copied().max().unwrap_or(0);
    largest <= smallest.saturating_mul(MERGE_TIER_RATIO)
}

/// A segment of stored documents.
///
/// Each segment is a single binary file holding the documents of one
/// commit, or of an adjacent run of segments merged into it (Issue #1798).
/// The segment tracks the range of document IDs it covers, enabling
/// efficient lookup without scanning every file. Ranges of different
/// segments may overlap, and a document ID may be in several segments; the
/// last of them in the store's list holds the copy reads return.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentSegment {
    /// Unique identifier for this segment, used to derive the segment file name.
    pub id: u32,
    /// Lowest (inclusive) document ID stored in this segment.
    pub start_doc_id: u64,
    /// Highest (inclusive) document ID stored in this segment.
    pub end_doc_id: u64,
    /// Number of documents stored in this segment.
    pub doc_count: usize,
}

impl DocumentSegment {
    /// Returns the file name for this segment's binary data file.
    ///
    /// The file name is derived from the segment [`id`](Self::id) with zero-padded
    /// formatting (e.g. `doc_segment_000042.docs`).
    ///
    /// # Returns
    ///
    /// A `String` containing the segment file name.
    pub fn file_name(&self) -> String {
        segment_file_name(self.id)
    }

    /// Checks whether the given document ID falls within this segment's range.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - The document ID to check.
    ///
    /// # Returns
    ///
    /// `true` if `doc_id` is between [`start_doc_id`](Self::start_doc_id) and
    /// [`end_doc_id`](Self::end_doc_id) (inclusive), `false` otherwise.
    pub fn contains(&self, doc_id: u64) -> bool {
        doc_id >= self.start_doc_id && doc_id <= self.end_doc_id
    }
}

/// The segment ID in a segment file name (`doc_segment_<digits>.docs`, see
/// [`DocumentSegment::file_name`]), or `None` for any other name.
fn segment_id_of(file_name: &str) -> Option<u32> {
    let digits = file_name
        .strip_prefix("doc_segment_")?
        .strip_suffix(".docs")?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// Writer for document segments.
#[derive(Debug)]
pub struct DocumentSegmentWriter {
    storage: Arc<dyn Storage>,
}

impl DocumentSegmentWriter {
    /// Creates a new `DocumentSegmentWriter` backed by the given storage.
    ///
    /// # Arguments
    ///
    /// * `storage` - The storage backend used to persist segment files.
    ///
    /// # Returns
    ///
    /// A new `DocumentSegmentWriter` instance.
    pub fn new(storage: Arc<dyn Storage>) -> Self {
        Self { storage }
    }

    /// Writes a set of documents to a new segment file and returns the resulting
    /// [`DocumentSegment`] metadata.
    ///
    /// Documents are serialized to JSON and written in ascending document-ID order
    /// using a simple binary format: `[u32: doc_count] ([u64: doc_id][bytes: json_data])*`,
    /// followed by the [`StructWriter`] footer that readers verify.
    ///
    /// # Arguments
    ///
    /// * `segment_id` - The unique ID to assign to the new segment.
    /// * `docs` - A map of document IDs to [`Document`] values to be written.
    ///
    /// # Returns
    ///
    /// A [`DocumentSegment`] describing the segment that was written.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`] if `docs` is empty, serialization fails, or the
    /// underlying storage I/O fails.
    pub fn write_segment(
        &self,
        segment_id: u32,
        docs: &HashMap<u64, Document>,
    ) -> Result<DocumentSegment> {
        let (Some(&start), Some(&end)) = (docs.keys().min(), docs.keys().max()) else {
            return Err(LaurusError::internal("cannot write empty document segment"));
        };
        self.write_segment_covering(segment_id, docs, start, end)
    }

    /// Like [`write_segment`](Self::write_segment), for a segment covering
    /// `start..=end` whatever ids `docs` holds, possibly none (Issue #1822):
    /// a commit that leaves out its dead pending documents keeps the range of
    /// all of them, so the next doc id an opened store derives does not go
    /// down.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`] if a doc id of `docs` is outside
    /// `start..=end`, serialization fails, or the storage I/O fails.
    pub(crate) fn write_segment_covering(
        &self,
        segment_id: u32,
        docs: &HashMap<u64, Document>,
        start_doc_id: u64,
        end_doc_id: u64,
    ) -> Result<DocumentSegment> {
        let mut sorted_ids: Vec<_> = docs.keys().cloned().collect();
        sorted_ids.sort();
        if let (Some(&first), Some(&last)) = (sorted_ids.first(), sorted_ids.last())
            && (first < start_doc_id || last > end_doc_id)
        {
            return Err(LaurusError::internal(format!(
                "document ids {first}..={last} are outside the segment's range \
                 {start_doc_id}..={end_doc_id}"
            )));
        }
        let doc_count = docs.len();

        let segment = DocumentSegment {
            id: segment_id,
            start_doc_id,
            end_doc_id,
            doc_count,
        };

        let file_name = segment.file_name();
        let output = self.storage.create_output(&file_name)?;
        let mut writer = StructWriter::new(output);

        // Simple binary format using StructWriter:
        // [u32: doc_count]
        // [u64: doc_id][bytes: json_data] * doc_count
        // [footer: CRC-32 of everything above + magic] (written by close)

        let doc_count_u32: u32 = doc_count.try_into().map_err(|_| {
            LaurusError::InvalidOperation(format!("document count {doc_count} exceeds u32::MAX"))
        })?;
        writer.write_u32(doc_count_u32)?;
        for id in sorted_ids {
            let doc = docs.get(&id).unwrap();
            let json = serde_json::to_vec(doc)
                .map_err(|e| LaurusError::index(format!("failed to serialize document: {e}")))?;
            writer.write_u64(id)?;
            writer.write_bytes(&json)?;
        }

        writer.close()?;
        Ok(segment)
    }
}

/// Why a merge failed (Issue #1798).
#[derive(Debug)]
enum MergeFailure {
    /// Reading one of the merged segments failed, or found it corrupted.
    Input { segment: u32, error: LaurusError },
    /// Writing the result, or reading it back, failed.
    Output(LaurusError),
}

/// A merge whose result is written, synced and verified, but not yet in the
/// manifest (Issue #1798).
#[derive(Debug)]
pub(crate) struct CompletedMerge {
    /// The IDs of the merged segments, in list order.
    inputs: Vec<u32>,
    /// A reader of the result, its offset index built.
    reader: DocumentSegmentReader,
}

/// One segment of a merge, read front to back.
struct MergeInput {
    segment: DocumentSegment,
    reader: StructReader<Box<dyn StorageInput>>,
    /// Entries not read yet.
    left: u32,
    /// Whether the file ends in a trailer from before Issue #1214, which
    /// verifies nothing.
    legacy: bool,
    /// The doc id last read, which the next must be above.
    last: Option<u64>,
    /// The entry read and not yet merged.
    head: Option<(u64, Vec<u8>)>,
}

impl MergeInput {
    /// Opens `segment` and reads its first entry.
    fn open(storage: &dyn Storage, segment: &DocumentSegment) -> Result<Self> {
        let name = segment.file_name();
        let legacy = !ends_in_footer(storage.open_input(&name)?)?;
        let mut reader = StructReader::new(storage.open_input(&name)?)?;
        let left = reader.read_u32()?;
        if u64::from(left) != segment.doc_count as u64 {
            return Err(LaurusError::index(format!(
                "document segment {name} holds {left} documents, but the manifest says {} — \
                 the file is corrupted",
                segment.doc_count
            )));
        }
        let mut input = Self {
            segment: segment.clone(),
            reader,
            left,
            legacy,
            last: None,
            head: None,
        };
        input.advance()?;
        Ok(input)
    }

    /// Reads the next entry into `head`, or, past the last one, checks the
    /// file's footer and leaves `head` empty.
    ///
    /// The doc ids must ascend and fall within the segment's range. An
    /// input with a legacy trailer, which verifies nothing, has each
    /// document decoded instead, as a read of it would (Issue #1798): its
    /// bytes are otherwise copied without decoding.
    fn advance(&mut self) -> Result<()> {
        self.head = None;
        let name = self.segment.file_name();
        if self.left == 0 {
            return match (self.reader.verify_checksum()?, self.legacy) {
                (ChecksumStatus::Verified, false) | (ChecksumStatus::Legacy(_), true) => Ok(()),
                _ => Err(LaurusError::index(format!(
                    "document segment {name}: checksum mismatch — the file is corrupted"
                ))),
            };
        }
        let doc_id = self.reader.read_u64()?;
        let json = self.reader.read_bytes()?;
        if self.last.is_some_and(|last| doc_id <= last) || !self.segment.contains(doc_id) {
            return Err(LaurusError::index(format!(
                "document segment {name}: document {doc_id} is out of order or outside the \
                 segment's range — the file is corrupted"
            )));
        }
        if self.legacy {
            serde_json::from_slice::<Document>(&json).map_err(|e| {
                LaurusError::index(format!(
                    "document segment {name}: failed to deserialize document {doc_id}: {e}"
                ))
            })?;
        }
        self.left -= 1;
        self.last = Some(doc_id);
        self.head = Some((doc_id, json));
        Ok(())
    }
}

/// Merges the adjacent run `inputs` into a new segment with ID `id`
/// (Issue #1798).
///
/// The inputs are read as sorted streams, one entry of each at a time, so
/// memory grows with their number and not their size. For a doc id in
/// several inputs, the copy of the last of them is kept, which is the copy a
/// read returns, unless `drop` drops the doc id. Each entry's bytes are
/// copied without decoding. The result covers the inputs' doc id range, from
/// the smallest to the largest, even when it holds fewer documents or none,
/// so the next doc id the store derives from it does not change.
///
/// The result is synced and read back in full before it is returned, which
/// verifies its footer and builds its offset index. Every input is checked
/// against its footer, so a corrupted one fails the merge instead of being
/// copied under a fresh checksum. On a failure, a partly written result is
/// deleted.
fn merge_run(
    storage: &Arc<dyn Storage>,
    inputs: &[DocumentSegment],
    id: u32,
    drop: Option<&DropRule>,
) -> std::result::Result<CompletedMerge, MergeFailure> {
    let mut segment = DocumentSegment {
        id,
        start_doc_id: inputs.iter().map(|s| s.start_doc_id).min().unwrap_or(0),
        end_doc_id: inputs.iter().map(|s| s.end_doc_id).max().unwrap_or(0),
        doc_count: 0,
    };
    let name = segment.file_name();
    let merged = match write_merged(storage.as_ref(), inputs, &name, drop) {
        Ok(doc_count) => {
            segment.doc_count = doc_count;
            DocumentSegmentReader::with_index(storage.clone(), segment)
                .map_err(MergeFailure::Output)
        }
        Err(failure) => Err(failure),
    };
    match merged {
        Ok(reader) => Ok(CompletedMerge {
            inputs: inputs.iter().map(|s| s.id).collect(),
            reader,
        }),
        Err(failure) => {
            delete_partial(storage.as_ref(), &name);
            Err(failure)
        }
    }
}

/// The name of the file of the segment `id`.
fn segment_file_name(id: u32) -> String {
    format!("doc_segment_{id:06}.docs")
}

/// Deletes what a failed write left of the segment file `name`, so that it
/// takes no space, which may be what the write ran out of.
///
/// A file that cannot be checked is deleted too: the delete's result is
/// ignored, and the write's error is the one returned (Issue #1907).
fn delete_partial(storage: &dyn Storage, name: &str) {
    if !matches!(storage.try_file_exists(name), Ok(false)) {
        let _ = storage.delete_file(name);
    }
}

/// Writes the merge of `inputs` to `name`, without the documents `drop`
/// drops, and returns how many documents it holds.
fn write_merged(
    storage: &dyn Storage,
    inputs: &[DocumentSegment],
    name: &str,
    drop: Option<&DropRule>,
) -> std::result::Result<usize, MergeFailure> {
    let mut readers = inputs
        .iter()
        .map(|segment| {
            MergeInput::open(storage, segment).map_err(|error| MergeFailure::Input {
                segment: segment.id,
                error,
            })
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;

    let output = |result: Result<()>| result.map_err(MergeFailure::Output);
    let mut writer = StructWriter::new(storage.create_output(name).map_err(MergeFailure::Output)?);
    // The count is known at the end, so it is written last.
    output(writer.reserve_header(4))?;
    let mut doc_count: u64 = 0;
    let mut holders = Vec::with_capacity(readers.len());
    while let Some(doc_id) = readers
        .iter()
        .filter_map(|input| input.head.as_ref().map(|(doc_id, _)| *doc_id))
        .min()
    {
        holders.clear();
        holders.extend(
            (0..readers.len()).filter(|&k| readers[k].head.as_ref().map(|h| h.0) == Some(doc_id)),
        );
        // The last input in the list holding the doc id wins. Every holder
        // advances past it, also when it is dropped.
        let winner = holders[holders.len() - 1];
        let (_, json) = readers[winner].head.take().expect("a holder has a head");
        if !drop.is_some_and(|rule| rule.drops(doc_id)) {
            output(writer.write_u64(doc_id))?;
            output(writer.write_bytes(&json))?;
            doc_count += 1;
        }
        for &k in &holders {
            let segment = readers[k].segment.id;
            readers[k]
                .advance()
                .map_err(|error| MergeFailure::Input { segment, error })?;
        }
    }
    let doc_count_u32: u32 = doc_count.try_into().map_err(|_| {
        MergeFailure::Output(LaurusError::InvalidOperation(format!(
            "document count {doc_count} exceeds u32::MAX"
        )))
    })?;
    output(writer.fill_header(|w| w.write_u32(doc_count_u32)))?;
    output(writer.close())?;
    Ok(doc_count as usize)
}

/// Reader for document segments.
///
/// Every lookup goes through an in-memory offset index (`doc_id -> byte
/// position`), built on the reader's first read by one pass over the whole
/// file. That pass also verifies the file against its footer (Issue #1264),
/// so a reader never serves a document from a segment it has not verified.
#[derive(Debug)]
pub struct DocumentSegmentReader {
    storage: Arc<dyn Storage>,
    segment: DocumentSegment,
    /// doc_id -> byte position of the doc_id field in the segment file.
    /// Built once, by [`offsets`](Self::offsets), and reused for all lookups.
    offsets: OnceLock<HashMap<u64, u64>>,
}

impl DocumentSegmentReader {
    /// Creates a new `DocumentSegmentReader` for the specified segment.
    ///
    /// No I/O happens here: the offset index is built, and the file
    /// verified, on the first read. Use [`with_index`](Self::with_index) to
    /// do that up front.
    ///
    /// # Arguments
    ///
    /// * `storage` - The storage backend from which segment files are read.
    /// * `segment` - The [`DocumentSegment`] metadata describing the segment to read.
    ///
    /// # Returns
    ///
    /// A new `DocumentSegmentReader` instance.
    pub fn new(storage: Arc<dyn Storage>, segment: DocumentSegment) -> Self {
        Self {
            storage,
            segment,
            offsets: OnceLock::new(),
        }
    }

    /// Creates a `DocumentSegmentReader` whose offset index is already built.
    ///
    /// The segment file is read once during construction and verified
    /// against its footer.
    ///
    /// # Arguments
    ///
    /// * `storage` - The storage backend from which segment files are read.
    /// * `segment` - The [`DocumentSegment`] metadata describing the segment to read.
    ///
    /// # Returns
    ///
    /// A `DocumentSegmentReader` with an offset index that enables O(1) lookups.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`] if the segment file cannot be opened or read,
    /// or is corrupted.
    pub fn with_index(storage: Arc<dyn Storage>, segment: DocumentSegment) -> Result<Self> {
        let reader = Self::new(storage, segment);
        reader.offsets()?;
        Ok(reader)
    }

    /// The offset index, built on first use.
    ///
    /// A failed build is not remembered, so every read of a corrupted
    /// segment fails rather than finding nothing. Concurrent first reads
    /// may each build the index; one of them is kept.
    fn offsets(&self) -> Result<&HashMap<u64, u64>> {
        if let Some(offsets) = self.offsets.get() {
            return Ok(offsets);
        }
        let built = Self::build_index(&*self.storage, &self.segment)?;
        Ok(self.offsets.get_or_init(|| built))
    }

    /// Reads the segment file once, front to back, recording the byte
    /// offset of each document entry (positioned at the `doc_id` field),
    /// then checks the footer against every byte read.
    ///
    /// A legacy 4-byte trailer (a segment written before Issue #1214)
    /// passes unverified.
    fn build_index(storage: &dyn Storage, segment: &DocumentSegment) -> Result<HashMap<u64, u64>> {
        let input = storage.open_input(&segment.file_name())?;
        let mut reader = StructReader::new(input)?;
        let doc_count = reader.read_u32()?;
        // Each entry is at least a u64 doc id and a one-byte length prefix
        // (Issue #1220).
        let doc_count = checked_capacity_u64(
            u64::from(doc_count),
            8 + 1,
            reader.remaining(),
            "document segment doc count",
        )?;

        let mut offsets = HashMap::with_capacity(doc_count);
        for _ in 0..doc_count {
            let offset = reader.position();
            let doc_id = reader.read_u64()?;
            // Skip the document bytes (varint-prefixed)
            let _json = reader.read_bytes()?;
            offsets.insert(doc_id, offset);
        }
        reader.expect_checksum(&format!("document segment {}", segment.file_name()))?;
        Ok(offsets)
    }

    /// Reads the entry at `offset`, which the index says holds `doc_id`.
    fn read_entry<R: StorageInput>(
        &self,
        reader: &mut StructReader<R>,
        doc_id: u64,
        offset: u64,
    ) -> Result<Document> {
        reader.seek(std::io::SeekFrom::Start(offset))?;
        let found = reader.read_u64()?;
        if found != doc_id {
            return Err(LaurusError::index(format!(
                "document segment {}: expected document {doc_id} at offset {offset}, \
                 found {found} — the file is corrupted",
                self.segment.file_name()
            )));
        }
        let json = reader.read_bytes()?;
        serde_json::from_slice(&json)
            .map_err(|e| LaurusError::index(format!("failed to deserialize document: {e}")))
    }

    /// Retrieves a single document by its internal document ID.
    ///
    /// The document is read by one seek through the offset index, which the
    /// first read builds (see [`DocumentSegmentReader`]).
    ///
    /// If the `doc_id` is outside this segment's range the method returns `Ok(None)`
    /// without performing any I/O.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - The internal document ID to look up.
    ///
    /// # Returns
    ///
    /// `Ok(Some(document))` if found, `Ok(None)` if the document is not in this segment.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`] on storage I/O or deserialization failure, or
    /// if the segment is corrupted.
    pub fn get_document(&self, doc_id: u64) -> Result<Option<Document>> {
        if !self.segment.contains(doc_id) {
            return Ok(None);
        }
        let Some(&offset) = self.offsets()?.get(&doc_id) else {
            return Ok(None);
        };
        let input = self.storage.open_input(&self.segment.file_name())?;
        let mut reader = StructReader::new(input)?;
        self.read_entry(&mut reader, doc_id, offset).map(Some)
    }

    /// Retrieve multiple documents from this segment.
    ///
    /// Each document is read by a seek through the offset index, which the
    /// first read builds (see [`DocumentSegmentReader`]); the seeks are
    /// sorted by offset for sequential I/O.
    ///
    /// # Arguments
    ///
    /// * `doc_ids` - Set of document IDs to retrieve.
    ///
    /// # Returns
    ///
    /// A map of doc_id to [`Document`] for all found documents in this segment.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`] on storage I/O or deserialization failure, or
    /// if the segment is corrupted.
    pub fn get_documents_batch(
        &self,
        doc_ids: &std::collections::HashSet<u64>,
    ) -> Result<HashMap<u64, Document>> {
        let mut results = HashMap::with_capacity(doc_ids.len());
        // Quick check: are any requested IDs within this segment's range?
        if !doc_ids.iter().any(|id| self.segment.contains(*id)) {
            return Ok(results);
        }

        let offsets = self.offsets()?;
        let mut indexed: Vec<(u64, u64)> = doc_ids
            .iter()
            .filter_map(|id| offsets.get(id).map(|&off| (*id, off)))
            .collect();
        if indexed.is_empty() {
            return Ok(results);
        }
        indexed.sort_unstable_by_key(|&(_, off)| off);

        let input = self.storage.open_input(&self.segment.file_name())?;
        let mut reader = StructReader::new(input)?;
        for (doc_id, offset) in indexed {
            results.insert(doc_id, self.read_entry(&mut reader, doc_id, offset)?);
        }
        Ok(results)
    }

    /// Finds the newest internal document ID whose `_id` field matches the
    /// given external ID.
    ///
    /// The method performs a linear scan over the documents in this segment,
    /// after the first read has verified it, and returns the largest
    /// matching doc id: doc ids are allocated in ascending order, and a
    /// merged segment can hold several versions of one external ID (Issue
    /// #1798).
    ///
    /// # Arguments
    ///
    /// * `external_id` - The external document identifier to search for (value of the `_id` field).
    ///
    /// # Returns
    ///
    /// `Ok(Some(doc_id))` if a matching document is found, `Ok(None)` otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`] on storage I/O or deserialization failure, or
    /// if the segment is corrupted.
    pub fn find_by_external_id(&self, external_id: &str) -> Result<Option<u64>> {
        Ok(self.find_all_by_external_id(external_id)?.into_iter().max())
    }

    /// Finds all internal document IDs whose `_id` field matches the given external ID.
    ///
    /// Unlike [`find_by_external_id`](Self::find_by_external_id), which returns
    /// the newest of them, this method returns every matching document ID in
    /// the segment.
    ///
    /// # Arguments
    ///
    /// * `external_id` - The external document identifier to search for (value of the `_id` field).
    ///
    /// # Returns
    ///
    /// A `Vec<u64>` of all matching internal document IDs (may be empty).
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`] on storage I/O or deserialization failure, or
    /// if the segment is corrupted.
    pub fn find_all_by_external_id(&self, external_id: &str) -> Result<Vec<u64>> {
        // Not needed for the scan, but building it verifies the file.
        self.offsets()?;
        let input = self.storage.open_input(&self.segment.file_name())?;
        let mut reader = StructReader::new(input)?;
        let doc_count = reader.read_u32()?;
        let mut results = Vec::new();

        for _ in 0..doc_count {
            let current_id = reader.read_u64()?;
            let json = reader.read_bytes()?;
            let doc: Document = serde_json::from_slice(&json)
                .map_err(|e| LaurusError::index(format!("failed to deserialize document: {e}")))?;
            if doc.fields.get("_id").and_then(|v| v.as_text()) == Some(external_id) {
                results.push(current_id);
            }
        }

        Ok(results)
    }
}

const MANIFEST_FILE: &str = "segments.json";

#[derive(Debug, Serialize, Deserialize)]
struct StoreManifest {
    version: u32,
    segments: Vec<DocumentSegment>,
    next_segment_id: u32,
}

/// The documents of a [`UnifiedDocumentStore`] that no segment holds yet, with
/// an estimate of the memory they take (Issue #630).
#[derive(Debug, Default)]
struct PendingDocuments {
    docs: HashMap<u64, Document>,
    /// The sum of [`Self::size_of`] over `docs`.
    bytes: usize,
}

impl PendingDocuments {
    /// What `doc` adds to [`Self::bytes`].
    fn size_of(doc: &Document) -> usize {
        std::mem::size_of::<u64>() + doc.estimated_size()
    }

    /// Adds `doc` under `doc_id`, replacing the document it had.
    fn insert(&mut self, doc_id: u64, doc: Document) {
        self.bytes += Self::size_of(&doc);
        if let Some(replaced) = self.docs.insert(doc_id, doc) {
            self.bytes -= Self::size_of(&replaced);
        }
    }

    /// Adds every document of `docs`.
    fn extend(&mut self, docs: HashMap<u64, Document>) {
        for (doc_id, doc) in docs {
            self.insert(doc_id, doc);
        }
    }

    /// The smallest and the largest doc id, unless there is none.
    fn doc_id_range(&self) -> Option<(u64, u64)> {
        Some((*self.docs.keys().min()?, *self.docs.keys().max()?))
    }
}

/// Unified segmented document store.
///
/// `UnifiedDocumentStore` manages document persistence across multiple binary segment
/// files. Newly added documents are held in an in-memory pending buffer until
/// [`commit`](Self::commit) is called, at which point they are flushed to a new segment
/// file and the manifest is atomically updated. The engine also writes the
/// buffer as a segment once it is full, which the next commit publishes (see
/// the [module docs](self)).
///
/// A JSON manifest (`segments.json`) tracks all committed segments and the next
/// segment ID so that the store can be re-opened across process restarts.
///
/// A segment is verified against its footer on its first read after it is
/// written or the store is opened, when its reader builds the offset index.
///
/// A commit also merges adjacent runs of segments, each into one segment
/// in its place (Issue #1798, see the [module docs](self)), and publishes
/// them in the same manifest as its own segment. A merge of this type's
/// [`commit`](Self::commit) keeps every document, so every doc id returns
/// the same document before and after it; the engine's commits also drop
/// the documents that are deleted or replaced, and leave the pending ones
/// already deleted or replaced out of their new segment (Issue #1822).
#[derive(Debug)]
pub struct UnifiedDocumentStore {
    storage: Arc<dyn Storage>,
    /// The segments of the manifest, then those written since, which the
    /// next publication adds to it.
    segments: Vec<DocumentSegment>,
    next_segment_id: u32,
    pending: PendingDocuments,
    /// The size of `pending` from which [`Self::flush_if_full`] writes it.
    max_pending_bytes: usize,
    next_doc_id: u64,
    /// One reader per entry of `segments`, in the same order. Each builds
    /// its offset index on its first read and keeps it for later lookups.
    readers: Vec<Arc<SegmentHandle>>,
    /// LRU cache for recently accessed documents, avoiding repeated I/O
    /// for hot documents.  Wrapped in `parking_lot::Mutex` so that
    /// [`get_document`](Self::get_document) can remain `&self`.
    doc_cache: parking_lot::Mutex<LruCache<u64, Document>>,
    /// Whether a manifest is on storage (Issue #1798). The first segment
    /// is written only after one is, so that segment files without a
    /// manifest mean a lost manifest, which [`open`](Self::open) refuses.
    /// An older release wrote the first segment first, so a crash in its
    /// first commit leaves the same state, with every document in the WAL.
    manifest_published: bool,
    /// When a commit merges.
    merge_policy: MergePolicy,
    /// What merges learned, shared with the commits that run them; its
    /// lock lets one merge run at a time.
    merges: Arc<parking_lot::Mutex<MergeState>>,
    /// Merged segments no longer in the manifest, which a crash may bring
    /// back: the sync after the manifest's rename failed. They are retired
    /// by the next publication whose sync succeeds.
    doomed: Vec<Arc<SegmentHandle>>,
    /// The interval from which no publication has removed a segment yet,
    /// which a [`DocumentPin`] taken now holds.
    current: Arc<Retirement>,
}

/// What merges learned (Issue #1798), kept from one commit to the next.
#[derive(Debug, Default)]
pub(crate) struct MergeState {
    /// The file size of each segment, by segment ID. A segment file never
    /// changes, so each size is read from storage once.
    sizes: HashMap<u32, u64>,
    /// Segments whose merge failed on reading them, which this process
    /// does not try to merge again.
    unmergeable: HashSet<u32>,
    /// Runs (segment IDs in list order) whose merge failed on writing the
    /// result, which this process does not try again.
    failed_runs: HashSet<Vec<u32>>,
}

/// What a commit's merges need, taken from the store under its read lock,
/// so that they run without it (Issue #1798). It is taken after the merge
/// state is locked, so that it holds what the last merge published.
#[derive(Debug)]
pub(crate) struct MergeSnapshot {
    storage: Arc<dyn Storage>,
    segments: Vec<DocumentSegment>,
    policy: MergePolicy,
}

impl MergeSnapshot {
    /// Chooses the runs this commit merges and merges them, without the
    /// store's lock.
    ///
    /// With `drop`, the merges drop the documents it drops, each segment's
    /// size counts only the share of its documents it may keep, and a
    /// segment of which it drops at least half may be rewritten alone (see
    /// [`MergePolicy`]). Without it, every document is kept.
    ///
    /// A merge that fails is logged and left out; the commit goes on, as
    /// a lexical merge's failure does (Issue #1500). A segment that failed
    /// to be read, and a run that failed to be written, are not tried
    /// again by this process, so each failure is logged once.
    ///
    /// # Arguments
    ///
    /// * `state` - The merge state, locked by the caller.
    /// * `reserve` - Reserves the given number of consecutive segment IDs
    ///   and returns the first.
    /// * `drop` - What the merges drop, if anything.
    pub(crate) fn run(
        &self,
        state: &mut MergeState,
        reserve: impl FnOnce(u32) -> u32,
        drop: Option<&DropRule>,
    ) -> Vec<CompletedMerge> {
        let segments = &self.segments;
        // A store of one segment can still rewrite it alone.
        if segments.len() < self.policy.merge_factor.max(2) && drop.is_none() {
            return Vec::new();
        }
        let positions: HashMap<u32, usize> = segments
            .iter()
            .enumerate()
            .map(|(position, segment)| (segment.id, position))
            .collect();
        state.sizes.retain(|id, _| positions.contains_key(id));
        state.unmergeable.retain(|id| positions.contains_key(id));
        let mut failed = HashSet::new();
        state.failed_runs.retain(|run| {
            let found = run_position(segments, &positions, run);
            if let Some(start) = found {
                failed.insert(start..start + run.len());
            }
            found.is_some()
        });
        let mut sizes = Vec::with_capacity(segments.len());
        // What a merge reads of each segment: its whole file (Issue #1820).
        let mut reads = Vec::with_capacity(segments.len());
        let mut alone = vec![false; segments.len()];
        for (position, segment) in segments.iter().enumerate() {
            let size = match state.sizes.get(&segment.id) {
                Some(&size) => size,
                // A size that cannot be read keeps the segment out of
                // merges, without being remembered.
                None => match self.storage.file_size(&segment.file_name()) {
                    Ok(size) => *state.sizes.entry(segment.id).or_insert(size),
                    Err(_) => u64::MAX,
                },
            };
            reads.push(size);
            let count = segment.doc_count as u64;
            match drop {
                Some(rule) if count > 0 => {
                    let kept = rule.kept_estimate(segment);
                    // Rewritten alone, it drops at least as many documents
                    // as it keeps, so no segment is rewritten again and
                    // again.
                    alone[position] = (count - kept) * 2 >= count;
                    sizes.push(pro_rated(size, kept, count));
                }
                _ => sizes.push(size),
            }
        }
        let blocked: Vec<bool> = segments
            .iter()
            .map(|segment| state.unmergeable.contains(&segment.id))
            .collect();

        let runs = self
            .policy
            .select(&sizes, &reads, &blocked, &failed, &alone);
        if runs.is_empty() {
            return Vec::new();
        }
        let first_id = reserve(runs.len() as u32);
        let mut merges = Vec::with_capacity(runs.len());
        for (offset, run) in runs.into_iter().enumerate() {
            let inputs = &segments[run];
            match merge_run(&self.storage, inputs, first_id + offset as u32, drop) {
                Ok(merge) => merges.push(merge),
                Err(MergeFailure::Input { segment, error }) => {
                    log::warn!(
                        "document segment {segment} cannot be merged, so it is left out of \
                         merges until the store is reopened: {error}"
                    );
                    state.unmergeable.insert(segment);
                }
                Err(MergeFailure::Output(error)) => {
                    let ids: Vec<u32> = inputs.iter().map(|s| s.id).collect();
                    log::warn!(
                        "merging document segments {ids:?} failed, so they are not merged \
                         together again until the store is reopened: {error}"
                    );
                    state.failed_runs.insert(ids);
                }
            }
        }
        merges
    }
}

/// Where the run of segment IDs `run` starts in `segments`, if it is there,
/// adjacent and in the same order.
fn run_position(
    segments: &[DocumentSegment],
    positions: &HashMap<u32, usize>,
    run: &[u32],
) -> Option<usize> {
    let start = *positions.get(run.first()?)?;
    let found = segments.get(start..start + run.len())?;
    found
        .iter()
        .map(|segment| segment.id)
        .eq(run.iter().copied())
        .then_some(start)
}

/// What a commit's publication leaves to do after the store's lock is
/// released (Issue #1798).
#[derive(Debug)]
#[must_use = "the commit's result and the files to delete are in it"]
pub(crate) struct Published {
    storage: Arc<dyn Storage>,
    result: Result<()>,
    /// Files no reader ever read: results that no manifest names.
    delete: Vec<String>,
    /// The store's references to the segments the publication retired,
    /// whose files are deleted once no pin holds them.
    release: Vec<Arc<SegmentHandle>>,
    /// The interval the publication closed, which only pins hold from now
    /// on.
    closed: Option<Arc<Retirement>>,
}

impl Published {
    /// Deletes the files the publication left behind, and returns the
    /// commit's result.
    ///
    /// A retired segment's file is deleted here unless a pin still holds
    /// it, in which case it is deleted when the last such pin drops. A file
    /// that cannot be deleted is logged and left to the next open, which
    /// deletes the segment files its manifest does not name.
    pub(crate) fn finish(self) -> Result<()> {
        let Published {
            storage,
            result,
            delete,
            release,
            closed,
        } = self;
        drop(closed);
        drop(release);
        for name in &delete {
            if let Err(error) = storage.delete_file(name) {
                log::warn!(
                    "deleting document segment {name} failed; the next open deletes it: {error}"
                );
            }
        }
        result
    }
}

/// A segment's reader, shared by the store's list and by the pins that can
/// still read the segment after a publication removed it (Issue #1798).
///
/// A publication whose sync succeeded retires the segments it removed;
/// once retired, the handle deletes the segment's file when its last
/// reference drops, as a lexical segment's lease did (Issue #1680) until
/// Issue #1848 moved that deletion to the lexical writer's side.
#[derive(Debug)]
struct SegmentHandle {
    reader: DocumentSegmentReader,
    retired: AtomicBool,
}

impl SegmentHandle {
    /// A handle to `reader`'s segment, not retired.
    fn new(reader: DocumentSegmentReader) -> Arc<Self> {
        Arc::new(Self {
            reader,
            retired: AtomicBool::new(false),
        })
    }

    /// Delete the segment's file when the last reference drops.
    fn retire(&self) {
        self.retired.store(true, Ordering::Release);
    }
}

impl Drop for SegmentHandle {
    fn drop(&mut self) {
        if !*self.retired.get_mut() {
            return;
        }
        let name = self.reader.segment.file_name();
        if let Err(error) = self.reader.storage.delete_file(&name) {
            log::warn!(
                "deleting document segment {name} failed; the next open deletes it: {error}"
            );
        }
    }
}

/// The segments one publication removed from the store's list, the pending
/// documents it left out, and the interval after it (Issues #1798, #1822).
///
/// The store holds the current interval, from which no publication has
/// removed anything yet. A [`DocumentPin`] holds the interval that was
/// current when it was taken, and through `next` reaches every segment
/// removed, and every pending document left out, since.
#[derive(Debug, Default)]
struct Retirement {
    /// What the publication that closed this interval removed.
    removed: OnceLock<Vec<Arc<SegmentHandle>>>,
    /// The pending documents the publication that closed this interval left
    /// out of its new segment, which no segment holds.
    left_out: OnceLock<HashMap<u64, Document>>,
    /// The interval the publication opened.
    next: OnceLock<Arc<Retirement>>,
}

impl Drop for Retirement {
    fn drop(&mut self) {
        // Unlink the chain one interval at a time, rather than letting each
        // interval drop the next, which would recurse once per interval.
        let mut next = self.next.take();
        while let Some(interval) = next {
            next = match Arc::try_unwrap(interval) {
                Ok(mut interval) => interval.next.take(),
                // A pin or the store still holds the rest of the chain.
                Err(_) => None,
            };
        }
    }
}

/// What a read that takes its doc ids from another store can still find in
/// the document store (Issue #1798).
///
/// The engine takes a pin before it obtains any doc id from lexical or
/// vector, and holds it until it has read their documents. Every segment a
/// publication removes from the list in the meantime stays readable through
/// the pin, and its file stays on storage until the pin drops; so does every
/// pending document a commit leaves out of its new segment (Issue #1822), in
/// memory. So a document a merge or a commit drops after the read could
/// obtain its id is still found.
#[derive(Debug, Clone)]
pub(crate) struct DocumentPin(Arc<Retirement>);

impl DocumentPin {
    /// The documents of `doc_ids` held by the segments removed from the
    /// list, or left out of a commit's new segment, since the pin was taken.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`] on storage I/O or deserialization failure, or
    /// if a segment holding a requested document is corrupted.
    pub(crate) fn get_documents_batch(
        &self,
        doc_ids: &HashSet<u64>,
    ) -> Result<HashMap<u64, Document>> {
        let mut found = HashMap::new();
        let mut interval = Some(&self.0);
        // Removed in that order, so a later segment's copy wins, as in the
        // list. Within an interval, a left-out pending copy wins over a
        // segment's, as a pending document does in the store.
        while let Some(current) = interval {
            for handle in current.removed.get().into_iter().flatten() {
                found.extend(handle.reader.get_documents_batch(doc_ids)?);
            }
            if let Some(left_out) = current.left_out.get() {
                for doc_id in doc_ids {
                    if let Some(doc) = left_out.get(doc_id) {
                        found.insert(*doc_id, doc.clone());
                    }
                }
            }
            interval = current.next.get();
        }
        Ok(found)
    }
}

impl UnifiedDocumentStore {
    /// Creates a new, empty `UnifiedDocumentStore`.
    ///
    /// No manifest file is read or written; the store starts with zero segments and
    /// document IDs beginning at 1.
    ///
    /// # Arguments
    ///
    /// * `storage` - The storage backend for segment and manifest files.
    ///
    /// # Returns
    ///
    /// A fresh `UnifiedDocumentStore` instance.
    pub fn new(storage: Arc<dyn Storage>) -> Self {
        // SAFETY: DEFAULT_DOC_CACHE_CAPACITY is a compile-time constant > 0.
        let cap = NonZeroUsize::new(DEFAULT_DOC_CACHE_CAPACITY).unwrap();
        Self {
            storage,
            segments: Vec::new(),
            next_segment_id: 0,
            pending: PendingDocuments::default(),
            max_pending_bytes: MAX_PENDING_BYTES,
            next_doc_id: 1,
            readers: Vec::new(),
            doc_cache: parking_lot::Mutex::new(LruCache::new(cap)),
            manifest_published: false,
            merge_policy: MergePolicy::default(),
            merges: Arc::default(),
            doomed: Vec::new(),
            current: Arc::default(),
        }
    }

    /// Opens an existing document store from the given storage backend.
    ///
    /// If a manifest file (`segments.json`) exists it is read and the segment list and
    /// ID counters are restored. Otherwise a fresh, empty store is returned (equivalent
    /// to calling [`new`](Self::new)).
    ///
    /// When the manifest was read, the segment files it does not name,
    /// which a crash or a failed deletion leaves behind (a merge's inputs
    /// or result, a segment no commit published), are deleted, as is
    /// a staging file of the manifest (Issue #1798), once a sync of the
    /// storage has made the manifest durable (Issue #1812): when the sync
    /// after its rename failed, a crash may still bring back the previous
    /// manifest, which names the segments the new one replaced. This is best
    /// effort: a file that cannot be deleted stays, as do all of them when
    /// the sync fails, and the next segment ID is above every segment file
    /// listed, so it is never reused.
    ///
    /// # Arguments
    ///
    /// * `storage` - The storage backend containing the manifest and segment files.
    ///
    /// # Returns
    ///
    /// A `UnifiedDocumentStore` populated from the persisted manifest.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`] if the storage cannot be listed, if the
    /// manifest file exists but cannot be opened, read or deserialized, or
    /// if there is no manifest but there are segment files (Issue #1798):
    /// the manifest was then lost, and opening would serve an empty store
    /// that numbers new documents from 1 again.
    pub fn open(storage: Arc<dyn Storage>) -> Result<Self> {
        // One listing serves the lost-manifest guard, the next segment ID
        // and the sweep, as in the lexical store (Issue #1024). The
        // manifest is opened only when it is listed, and an error opening it
        // then fails the open, rather than being read as no manifest: the
        // sweep would delete every segment.
        let files = storage.list_files()?;
        // The CRC-32 trailer this writes is now verified on the way back in
        // (#1022): it used to be written and never checked, so a corrupted
        // manifest was read as though it were valid.
        let loaded = if files.iter().any(|name| name == MANIFEST_FILE) {
            manifest_io::load_listed_checksummed_json::<StoreManifest>(
                storage.as_ref(),
                MANIFEST_FILE,
                None,
            )?
        } else {
            None
        };
        let listed_ids: Vec<u32> = files
            .iter()
            .filter_map(|name| segment_id_of(name))
            .collect();
        let Some((manifest, format)) = loaded else {
            if !listed_ids.is_empty() {
                return Err(LaurusError::index(format!(
                    "the document store's {MANIFEST_FILE} is missing, but {} document segment \
                     files are present; refusing to open, as that would number new documents \
                     from 1 again and lose the segments: restore the manifest. An older \
                     release that crashed in the index's first commit leaves this too; the \
                     WAL then still holds those documents, and removing the segment files is \
                     safe",
                    listed_ids.len()
                )));
            }
            return Ok(Self::new(storage));
        };

        let mut next_doc_id = 1;
        for segment in &manifest.segments {
            if segment.end_doc_id >= next_doc_id {
                next_doc_id = segment.end_doc_id + 1;
            }
        }
        // Above every ID in use, and every file left behind, so that no new
        // segment takes the name of a file the sweep could not delete.
        let next_segment_id = manifest
            .segments
            .iter()
            .map(|segment| segment.id)
            .chain(listed_ids.iter().copied())
            .map(|id| id.saturating_add(1))
            .max()
            .unwrap_or(0)
            .max(manifest.next_segment_id);

        // A manifest from before the checksummed form (#1022) was written
        // in place, so it is not trusted to name every segment.
        if format == manifest_io::ManifestFormat::Checksummed {
            Self::sweep(storage.as_ref(), &manifest.segments, &files);
        }

        let readers = manifest
            .segments
            .iter()
            .map(|segment| {
                SegmentHandle::new(DocumentSegmentReader::new(storage.clone(), segment.clone()))
            })
            .collect();

        // SAFETY: DEFAULT_DOC_CACHE_CAPACITY is a compile-time constant > 0.
        let cap = NonZeroUsize::new(DEFAULT_DOC_CACHE_CAPACITY).unwrap();
        Ok(Self {
            storage,
            segments: manifest.segments,
            next_segment_id,
            pending: PendingDocuments::default(),
            max_pending_bytes: MAX_PENDING_BYTES,
            next_doc_id,
            readers,
            doc_cache: parking_lot::Mutex::new(LruCache::new(cap)),
            manifest_published: true,
            merge_policy: MergePolicy::default(),
            merges: Arc::default(),
            doomed: Vec::new(),
            current: Arc::default(),
        })
    }

    /// Deletes the segment files of `files` that `segments` does not name,
    /// and the manifest's staging file, after a sync of the storage, ignoring
    /// failures (Issue #1812).
    fn sweep(storage: &dyn Storage, segments: &[DocumentSegment], files: &[String]) {
        let named: HashSet<u32> = segments.iter().map(|segment| segment.id).collect();
        let staging = manifest_io::staging_file_name(MANIFEST_FILE);
        let unnamed: Vec<&str> = files
            .iter()
            .filter(|name| {
                segment_id_of(name).is_some_and(|id| !named.contains(&id)) || **name == staging
            })
            .map(String::as_str)
            .collect();
        manifest_io::delete_after_sync(storage, &unnamed, "document store");
    }

    /// Flushes pending documents to a new segment, merges segments, and
    /// atomically updates the manifest.
    ///
    /// The merges (see the [module docs](self)) are published in the same
    /// manifest as the new segment. A merge that fails is logged and left
    /// out. If there are no pending documents the manifest is still written
    /// so that any previously added segments are persisted. After the
    /// manifest is written the storage is synced to ensure durability.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`] on serialization or storage I/O failure. If
    /// writing the new segment fails, the pending documents stay pending, so
    /// they are still readable and the next commit writes them. If only the
    /// storage sync after the manifest's rename fails, the new manifest is
    /// what the store reads from then on, but a crash may bring back the
    /// previous one, so the files of the merged segments are kept until a
    /// later commit's sync succeeds.
    pub fn commit(&mut self) -> Result<()> {
        self.commit_with(None)
    }

    /// [`commit`](Self::commit), with merges that drop what `drop` drops
    /// (Issue #1798), and a new segment that leaves it out of the pending
    /// documents (Issue #1822).
    pub(crate) fn commit_with(&mut self, drop: Option<&DropRule>) -> Result<()> {
        let state = self.merge_state();
        let merges = match state.try_lock() {
            Some(mut state) => {
                self.merge_snapshot()
                    .run(&mut state, |count| self.reserve_segment_ids(count), drop)
            }
            None => Vec::new(),
        };
        self.publish(merges, drop).finish()
    }

    /// A pin for a read that takes its doc ids from another store (Issue
    /// #1798): see [`DocumentPin`].
    pub(crate) fn pin(&self) -> DocumentPin {
        DocumentPin(Arc::clone(&self.current))
    }

    /// Whether a segment holds `doc_id`, read past the document cache, which
    /// can still hold a document a merge dropped.
    #[cfg(test)]
    pub(crate) fn segments_hold(&self, doc_id: u64) -> bool {
        self.readers
            .iter()
            .any(|handle| handle.reader.get_document(doc_id).unwrap().is_some())
    }

    /// The state merges keep from one commit to the next (Issue #1798). Its
    /// lock lets one merge run at a time: a commit takes it before
    /// [`merge_snapshot`](Self::merge_snapshot), and holds it until its
    /// merges are published.
    pub(crate) fn merge_state(&self) -> Arc<parking_lot::Mutex<MergeState>> {
        Arc::clone(&self.merges)
    }

    /// What a commit's merges need, for [`MergeSnapshot::run`] to merge
    /// without the store's lock (Issue #1798).
    pub(crate) fn merge_snapshot(&self) -> MergeSnapshot {
        MergeSnapshot {
            storage: self.storage.clone(),
            segments: self.segments.clone(),
            policy: self.merge_policy,
        }
    }

    /// Reserves `count` consecutive segment IDs for merged segments, and
    /// returns the first. An ID whose merge fails is not reused.
    pub(crate) fn reserve_segment_ids(&mut self, count: u32) -> u32 {
        let first = self.next_segment_id;
        self.next_segment_id += count;
        first
    }

    /// Replaces the merge policy, so that a test can merge with fewer
    /// segments.
    #[cfg(test)]
    pub(crate) fn set_merge_policy(&mut self, policy: MergePolicy) {
        self.merge_policy = policy;
    }

    /// Writes the pending documents to a new segment, without those `drop`
    /// drops (Issue #1822), and publishes the manifest with it and with
    /// `merges`, each in place of the run of segments it merged (Issue
    /// #1798).
    ///
    /// The new segment covers the doc ids of all the pending documents, the
    /// left-out ones included, even when it holds none of them; it is not
    /// written only when every pending document is left out and a listed
    /// segment already reaches the largest of them. The list in memory
    /// changes only once the manifest is published. A merge whose run is no
    /// longer in the list is left out, and so is a merge that kept no
    /// document, unless no other segment of the list reaches its largest doc
    /// id: the next doc id an opened store derives from the list never goes
    /// down. The segments the publication removes, and the pending documents
    /// it leaves out, stay readable through the pins taken before it
    /// ([`DocumentPin`]). When the new segment or the manifest cannot be
    /// written, every pending document stays pending. The deletions it calls
    /// for, of the merged segments and of results not published, are left to
    /// [`Published::finish`], after the store's lock is released.
    pub(crate) fn publish(
        &mut self,
        merges: Vec<CompletedMerge>,
        drop: Option<&DropRule>,
    ) -> Published {
        let storage = self.storage.clone();
        let result_names = |merges: &[CompletedMerge]| -> Vec<String> {
            merges
                .iter()
                .map(|merge| merge.reader.segment.file_name())
                .collect()
        };

        // Flush pending documents if any, but those `drop` drops. A failed
        // write puts them all back (Issue #1804): the engine's next commit
        // truncates the WAL, so documents dropped here would lose their
        // stored fields for good. `&mut self` means none can have been added
        // in between.
        let mut left_out_pending = HashMap::new();
        if let Some((start, end)) = self.pending.doc_id_range() {
            let mut docs = std::mem::take(&mut self.pending).docs;
            if let Some(rule) = drop {
                left_out_pending = docs.extract_if(|doc_id, _| rule.drops(*doc_id)).collect();
            }
            // The segment keeps the range of every pending document, so that
            // the next doc id does not go down (Issue #1822). With none left
            // to write, a listed segment reaching the range's end already
            // keeps it.
            let reached = docs.is_empty() && self.segments.iter().any(|s| s.end_doc_id >= end);
            if !reached && let Err(error) = self.add_segment_covering(&docs, start, end) {
                self.pending.extend(docs);
                self.pending.extend(left_out_pending);
                return Published {
                    storage,
                    result: Err(error),
                    delete: result_names(&merges),
                    release: Vec::new(),
                    closed: None,
                };
            }
        }

        // Place each merge where its run is, in list order.
        let positions: HashMap<u32, usize> = self
            .segments
            .iter()
            .enumerate()
            .map(|(position, segment)| (segment.id, position))
            .collect();
        let mut placed: Vec<(usize, CompletedMerge)> = Vec::with_capacity(merges.len());
        let mut delete = Vec::new();
        for merge in merges {
            match run_position(&self.segments, &positions, &merge.inputs) {
                Some(start) => placed.push((start, merge)),
                None => delete.push(merge.reader.segment.file_name()),
            }
        }
        placed.sort_by_key(|(start, _)| *start);
        let mut end = 0;
        placed.retain(|(start, merge)| {
            let disjoint = *start >= end;
            if disjoint {
                end = start + merge.inputs.len();
            } else {
                delete.push(merge.reader.segment.file_name());
            }
            disjoint
        });

        // The list with each merge in place of its run, and where each merge
        // is in it.
        let mut segments = Vec::with_capacity(self.segments.len());
        let mut at = Vec::with_capacity(placed.len());
        let mut next = 0;
        for (start, merge) in &placed {
            segments.extend_from_slice(&self.segments[next..*start]);
            at.push(segments.len());
            segments.push(merge.reader.segment.clone());
            next = start + merge.inputs.len();
        }
        segments.extend_from_slice(&self.segments[next..]);

        // A merge that kept no document goes when another segment reaches
        // its largest doc id, so of several, one stays.
        let mut left_out = vec![false; placed.len()];
        let mut gone = HashSet::new();
        for (k, (_, merge)) in placed.iter().enumerate() {
            let result = &merge.reader.segment;
            if result.doc_count != 0 {
                continue;
            }
            let reached = segments.iter().enumerate().any(|(position, other)| {
                position != at[k]
                    && !gone.contains(&position)
                    && other.end_doc_id >= result.end_doc_id
            });
            if reached {
                left_out[k] = true;
                gone.insert(at[k]);
            }
        }
        let segments: Vec<DocumentSegment> = segments
            .into_iter()
            .enumerate()
            .filter(|(position, _)| !gone.contains(position))
            .map(|(_, segment)| segment)
            .collect();

        let manifest = StoreManifest {
            version: 1,
            segments,
            next_segment_id: self.next_segment_id,
        };
        // temp + CRC-32 trailer + rename + sync, shared with every other
        // control file in the tree (#1022). The sync before the write makes
        // the new segment files durable before the manifest names them, and
        // the sync after it makes the rename durable.
        let sync_error = match manifest_io::save_checksummed_json_until_published(
            storage.as_ref(),
            MANIFEST_FILE,
            None,
            &manifest,
        ) {
            Ok(sync_error) => sync_error,
            Err(error) => {
                delete.extend(
                    placed
                        .iter()
                        .map(|(_, merge)| merge.reader.segment.file_name()),
                );
                // Nothing was published, so the left-out documents are pending
                // again; the next commit leaves them out again.
                self.pending.extend(left_out_pending);
                return Published {
                    storage,
                    result: Err(error),
                    delete,
                    release: Vec::new(),
                    closed: None,
                };
            }
        };
        self.manifest_published = true;

        // The manifest is published: the list in memory follows it.
        let mut old = std::mem::take(&mut self.readers).into_iter();
        let mut readers = Vec::with_capacity(manifest.segments.len());
        let mut removed = Vec::new();
        let mut next = 0;
        for ((start, merge), left_out) in placed.into_iter().zip(left_out) {
            readers.extend(old.by_ref().take(start - next));
            removed.extend(old.by_ref().take(merge.inputs.len()));
            if left_out {
                delete.push(merge.reader.segment.file_name());
            } else {
                readers.push(SegmentHandle::new(merge.reader));
            }
            next = start + merge.inputs.len();
        }
        readers.extend(old);
        self.segments = manifest.segments;
        self.readers = readers;

        // Close the current interval with what was removed and left out, for
        // the pins that hold it to reach, and open the next. Both are set
        // before the store's lock is released, so a read after this one finds
        // them. The left-out documents go there also when only the sync
        // failed: the manifest is published, so the store no longer holds
        // them.
        let closed = (!removed.is_empty() || !left_out_pending.is_empty()).then(|| {
            let closed = std::mem::take(&mut self.current);
            closed
                .removed
                .set(removed.clone())
                .expect("an interval is closed once");
            closed
                .left_out
                .set(left_out_pending)
                .expect("an interval is closed once");
            closed
                .next
                .set(Arc::clone(&self.current))
                .expect("an interval is closed once");
            closed
        });

        let mut release = Vec::new();
        let result = match sync_error {
            None => {
                for handle in self.doomed.iter().chain(&removed) {
                    handle.retire();
                }
                release.append(&mut self.doomed);
                release.extend(removed);
                Ok(())
            }
            // A crash may bring back the previous manifest, which names the
            // merged segments: their files stay until a later publication
            // is synced.
            Some(error) => {
                self.doomed.extend(removed);
                Err(error)
            }
        };
        Published {
            storage,
            result,
            delete,
            release,
            closed,
        }
    }

    /// Adds a document to the pending buffer and assigns it a new internal document ID.
    ///
    /// The document is **not** written to storage until [`commit`](Self::commit) is called.
    ///
    /// # Arguments
    ///
    /// * `doc` - The [`Document`] to add.
    ///
    /// # Returns
    ///
    /// The newly assigned internal document ID.
    ///
    /// # Errors
    ///
    /// Currently infallible, but returns `Result` for forward compatibility.
    pub fn add_document(&mut self, doc: Document) -> Result<u64> {
        let doc_id = self.next_doc_id;
        self.next_doc_id += 1;
        self.pending.insert(doc_id, doc);
        // Flushing is intentionally left to the caller via `commit()` to give full
        // control over transaction boundaries and batch sizes.
        Ok(doc_id)
    }

    /// Get the current next_doc_id counter.
    ///
    /// Used by [`DocumentLog`](super::log::DocumentLog) to sync its own
    /// counter with committed document store segments on startup.
    pub fn next_doc_id(&self) -> u64 {
        self.next_doc_id
    }

    /// Insert a document with a specific doc_id (used during WAL recovery).
    ///
    /// Updates `next_doc_id` if the given `doc_id` is >= current counter
    /// to avoid ID conflicts on subsequent `add_document()` calls.
    pub fn put_document_with_id(&mut self, doc_id: u64, doc: Document) {
        self.pending.insert(doc_id, doc);
        // Invalidate stale cache entry
        self.doc_cache.get_mut().pop(&doc_id);
        if doc_id >= self.next_doc_id {
            self.next_doc_id = doc_id + 1;
        }
    }

    /// Writes the pending documents of `store` as a segment if they reached
    /// their size limit, 64 MiB as estimated, so that they do not grow with
    /// the number of documents put between two commits (Issue #630).
    ///
    /// The segment is read like any other from then on. The next publication
    /// adds it to the manifest; until then, an opened store does not have it,
    /// and deletes its file. It holds every pending document, also those
    /// already deleted or replaced, which a later merge drops.
    ///
    /// Reads go on while the segment is written, and find its documents still
    /// pending; whatever changes the store waits. The caller must not hold
    /// the lock.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`] if publishing the first manifest or writing the
    /// segment fails. Every pending document then stays pending, and the next
    /// call tries again.
    pub(crate) fn flush_if_full(store: &parking_lot::RwLock<Self>) -> Result<()> {
        // Nothing changes the store between the check and the upgrade: an
        // upgradable read keeps every writer out, but no reader.
        let full = store.upgradable_read();
        if full.pending.bytes < full.max_pending_bytes {
            return Ok(());
        }
        let Some((start, end)) = full.pending.doc_id_range() else {
            return Ok(());
        };
        let segment = full.write_segment(&full.pending.docs, start, end)?;
        let mut store = parking_lot::RwLockUpgradableReadGuard::upgrade(full);
        store.list_segment(segment);
        let written = std::mem::take(&mut store.pending);
        // Freeing the documents takes a while, which no read has to wait for.
        drop(store);
        drop(written);
        Ok(())
    }

    /// Replaces the size limit of the pending documents, so that a test can
    /// reach it with fewer.
    #[cfg(test)]
    pub(crate) fn set_max_pending_bytes(&mut self, bytes: usize) {
        self.max_pending_bytes = bytes;
    }

    /// Writes a set of documents into a new segment file and registers it in the store.
    ///
    /// This is a lower-level method; most callers should use [`add_document`](Self::add_document)
    /// followed by [`commit`](Self::commit) instead.
    ///
    /// # Arguments
    ///
    /// * `docs` - A map of internal document IDs to [`Document`] values.
    ///
    /// # Returns
    ///
    /// The [`DocumentSegment`] metadata for the newly created segment.
    ///
    /// A store with no manifest on storage yet publishes one first (Issue
    /// #1798), so that segment files are never on storage without a
    /// manifest unless it was lost, which [`open`](Self::open) refuses.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`] if `docs` is empty, publishing the first
    /// manifest fails, or the segment write fails.
    pub fn add_segment(&mut self, docs: &HashMap<u64, Document>) -> Result<DocumentSegment> {
        let (Some(&start), Some(&end)) = (docs.keys().min(), docs.keys().max()) else {
            return Err(LaurusError::internal("cannot write empty document segment"));
        };
        self.add_segment_covering(docs, start, end)
    }

    /// Like [`add_segment`](Self::add_segment), for a segment covering
    /// `start..=end`, possibly with no document (Issue #1822); see
    /// [`DocumentSegmentWriter::write_segment_covering`].
    fn add_segment_covering(
        &mut self,
        docs: &HashMap<u64, Document>,
        start: u64,
        end: u64,
    ) -> Result<DocumentSegment> {
        let segment = self.write_segment(docs, start, end)?;
        self.list_segment(segment.clone());
        Ok(segment)
    }

    /// Writes `docs` to the file of the next segment, covering `start..=end`,
    /// after a manifest if none is on storage yet, without adding the segment
    /// to the list ([`Self::list_segment`] does).
    ///
    /// # Errors
    ///
    /// The same as [`Self::add_segment`]'s. The store is unchanged, and what
    /// was written of the file is deleted.
    fn write_segment(
        &self,
        docs: &HashMap<u64, Document>,
        start: u64,
        end: u64,
    ) -> Result<DocumentSegment> {
        if !self.manifest_published {
            let manifest = StoreManifest {
                version: 1,
                segments: self.segments.clone(),
                next_segment_id: self.next_segment_id,
            };
            manifest_io::save_checksummed_json(
                self.storage.as_ref(),
                MANIFEST_FILE,
                None,
                &manifest,
            )?;
        }
        let id = self.next_segment_id;
        DocumentSegmentWriter::new(self.storage.clone())
            .write_segment_covering(id, docs, start, end)
            .inspect_err(|_| delete_partial(self.storage.as_ref(), &segment_file_name(id)))
    }

    /// Adds a segment [`Self::write_segment`] wrote to the end of the list,
    /// for reads to find and for the next publication to name.
    fn list_segment(&mut self, segment: DocumentSegment) {
        self.manifest_published = true;
        self.next_segment_id = segment.id + 1;
        self.readers
            .push(SegmentHandle::new(DocumentSegmentReader::new(
                self.storage.clone(),
                segment.clone(),
            )));
        self.segments.push(segment);
    }

    /// Retrieves a document by its internal document ID.
    ///
    /// Pending documents are checked first, followed by the segments from the
    /// last in the list to the first: the last segment holding the doc id has
    /// the copy returned.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - The internal document ID.
    ///
    /// # Returns
    ///
    /// `Ok(Some(document))` if found, `Ok(None)` otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`] on storage I/O or deserialization failure, or
    /// if a segment holding `doc_id` is corrupted.
    pub fn get_document(&self, doc_id: u64) -> Result<Option<Document>> {
        // Check pending docs first
        if let Some(doc) = self.pending.docs.get(&doc_id) {
            return Ok(Some(doc.clone()));
        }

        // Check LRU cache
        {
            let mut cache = self.doc_cache.lock();
            if let Some(doc) = cache.get(&doc_id) {
                return Ok(Some(doc.clone()));
            }
        }

        // Search segments from the last in the list, whose copy wins. A
        // reader answers a doc_id outside its segment's range without I/O.
        for reader in self.readers.iter().rev() {
            if let Some(doc) = reader.reader.get_document(doc_id)? {
                // Insert into LRU cache
                self.doc_cache.lock().put(doc_id, doc.clone());
                return Ok(Some(doc));
            }
        }
        Ok(None)
    }

    /// Retrieve multiple documents by their internal IDs in a single batch.
    ///
    /// More efficient than individual [`get_document()`](Self::get_document) calls because
    /// each segment file is opened and scanned only once.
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
    /// Returns [`LaurusError`] on storage I/O or deserialization failure, or
    /// if a segment holding a requested document is corrupted.
    pub fn get_documents_batch(&self, doc_ids: &[u64]) -> Result<HashMap<u64, Document>> {
        let mut results = HashMap::with_capacity(doc_ids.len());
        if doc_ids.is_empty() {
            return Ok(results);
        }

        let id_set: std::collections::HashSet<u64> = doc_ids.iter().copied().collect();

        // Check pending docs first.
        for &doc_id in doc_ids {
            if let Some(doc) = self.pending.docs.get(&doc_id) {
                results.insert(doc_id, doc.clone());
            }
        }

        // Then the LRU cache, under a single lock for the whole batch
        // rather than one lock per document as `get_document` takes
        // (#1010). Without this the batch path bypassed the cache
        // entirely, so wiring it into the search path would have made
        // repeated / paginated queries slower.
        {
            let mut cache = self.doc_cache.lock();
            for &doc_id in &id_set {
                if results.contains_key(&doc_id) {
                    continue;
                }
                if let Some(doc) = cache.get(&doc_id) {
                    results.insert(doc_id, doc.clone());
                }
            }
        }

        // Find remaining IDs not yet resolved.
        let remaining: std::collections::HashSet<u64> = id_set
            .iter()
            .filter(|id| !results.contains_key(id))
            .copied()
            .collect();

        if remaining.is_empty() {
            return Ok(results);
        }

        // Batch-load from segments (at most one file open per segment; a
        // reader whose range holds none of the IDs does no I/O). Segments
        // are read in list order and a later one overwrites an earlier
        // hit, matching `get_document`'s resolution to the last segment
        // holding the ID (which reaches the same answer by scanning
        // `.rev()` and taking the first hit).
        let mut loaded: HashMap<u64, Document> = HashMap::new();
        for reader in &self.readers {
            loaded.extend(reader.reader.get_documents_batch(&remaining)?);
        }

        // Populate the LRU with what we just read, mirroring
        // `get_document` (#1010), so a repeat of the same query is served
        // from cache.
        if !loaded.is_empty() {
            let mut cache = self.doc_cache.lock();
            for (doc_id, doc) in &loaded {
                cache.put(*doc_id, doc.clone());
            }
        }
        results.extend(loaded);

        Ok(results)
    }

    /// The value of `field` in the stored documents of `doc_ids`, for a
    /// caller that needs one field of many documents rather than the
    /// documents (result grouping, Issue #1297).
    ///
    /// Unlike [`get_documents_batch`](Self::get_documents_batch), documents
    /// read from segments are not added to the document cache, and cached
    /// documents keep their recency: a lookup over a large candidate pool
    /// would otherwise evict the documents other searches return.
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
    /// Returns [`LaurusError`] on storage I/O or deserialization failure, or
    /// if a segment holding a requested document is corrupted.
    pub fn get_field_values_batch(
        &self,
        doc_ids: &[u64],
        field: &str,
    ) -> Result<HashMap<u64, crate::data::DataValue>> {
        Ok(self.field_values_and_missing(doc_ids, field)?.0)
    }

    /// [`get_field_values_batch`](Self::get_field_values_batch), and the
    /// doc ids of `doc_ids` the store does not hold, for a pinned read to
    /// look up in the segments merges removed (Issue #1798).
    pub(crate) fn field_values_and_missing(
        &self,
        doc_ids: &[u64],
        field: &str,
    ) -> Result<(HashMap<u64, crate::data::DataValue>, HashSet<u64>)> {
        let mut results = HashMap::new();
        let mut remaining = std::collections::HashSet::new();
        {
            let cache = self.doc_cache.lock();
            for &doc_id in doc_ids {
                match self
                    .pending
                    .docs
                    .get(&doc_id)
                    .or_else(|| cache.peek(&doc_id))
                {
                    Some(doc) => {
                        if let Some(value) = doc.fields.get(field) {
                            results.insert(doc_id, value.clone());
                        }
                    }
                    None => {
                        remaining.insert(doc_id);
                    }
                }
            }
        }
        if remaining.is_empty() {
            return Ok((results, remaining));
        }

        // In list order, so the copy of a later segment overwrites an
        // earlier one's, as in `get_documents_batch`.
        let mut loaded: HashMap<u64, Document> = HashMap::new();
        for reader in &self.readers {
            loaded.extend(reader.reader.get_documents_batch(&remaining)?);
        }
        for (doc_id, mut doc) in loaded {
            remaining.remove(&doc_id);
            if let Some(value) = doc.fields.remove(field) {
                results.insert(doc_id, value);
            }
        }
        Ok((results, remaining))
    }

    /// Finds the newest internal document ID whose `_id` field matches the
    /// given external ID.
    ///
    /// Pending documents are searched first, then the segments from the last
    /// in the list to the first. Within the pending documents and within a
    /// segment, the largest matching doc id is the newest: doc ids are
    /// allocated in ascending order.
    ///
    /// # Arguments
    ///
    /// * `external_id` - The external document identifier to search for.
    ///
    /// # Returns
    ///
    /// `Ok(Some(doc_id))` if a matching document is found, `Ok(None)` otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`] on storage I/O or deserialization failure, or
    /// if a segment searched is corrupted.
    pub fn find_by_external_id(&self, external_id: &str) -> Result<Option<u64>> {
        // Check pending docs first
        let pending = self
            .pending
            .docs
            .iter()
            .filter(|(_, doc)| doc.fields.get("_id").and_then(|v| v.as_text()) == Some(external_id))
            .map(|(id, _)| *id)
            .max();
        if pending.is_some() {
            return Ok(pending);
        }

        for reader in self.readers.iter().rev() {
            if let Some(id) = reader.reader.find_by_external_id(external_id)? {
                return Ok(Some(id));
            }
        }
        Ok(None)
    }

    /// Finds all internal document IDs whose `_id` field matches the given external ID.
    ///
    /// Both pending documents and all segments are searched.
    ///
    /// # Arguments
    ///
    /// * `external_id` - The external document identifier to search for.
    ///
    /// # Returns
    ///
    /// A `Vec<u64>` of all matching internal document IDs (may be empty).
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`] on storage I/O or deserialization failure, or
    /// if a segment is corrupted.
    pub fn find_all_by_external_id(&self, external_id: &str) -> Result<Vec<u64>> {
        let mut results = Vec::new();

        // Check pending docs
        for (id, doc) in &self.pending.docs {
            if doc.fields.get("_id").and_then(|v| v.as_text()) == Some(external_id) {
                results.push(*id);
            }
        }

        for reader in &self.readers {
            results.extend(reader.reader.find_all_by_external_id(external_id)?);
        }
        Ok(results)
    }

    /// Marks a document as deleted.
    ///
    /// Logical deletion is handled externally by the deletion bitmap / deletion manager;
    /// this method is a no-op placeholder that exists for API symmetry.
    ///
    /// # Arguments
    ///
    /// * `_doc_id` - The internal document ID to delete (currently unused).
    ///
    /// # Errors
    ///
    /// Currently infallible.
    pub fn delete_document(&mut self, _doc_id: u64) -> Result<()> {
        // Logical deletion is handled by DeletionBitmap/DeletionManager.
        Ok(())
    }

    /// Returns a slice of all [`DocumentSegment`]s, those written since the
    /// last commit included, which the next one publishes.
    ///
    /// # Returns
    ///
    /// A borrowed slice of segment metadata, in the order reads resolve
    /// them: for a doc id in several segments, the last holds the copy
    /// returned. A segment merged from a run of segments takes the run's
    /// place (Issue #1798), so the order is not that of the segment IDs.
    pub fn segments(&self) -> &[DocumentSegment] {
        &self.segments
    }

    /// Deletes the underlying data file for the segment with the given ID.
    ///
    /// If no segment with `segment_id` exists in the store the call is a no-op.
    ///
    /// # Arguments
    ///
    /// * `segment_id` - The ID of the segment whose file should be removed.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`] if the storage backend fails to delete the file.
    pub fn delete_segment_files(&self, segment_id: u32) -> Result<()> {
        if let Some(segment) = self.segments.iter().find(|s| s.id == segment_id) {
            self.storage.delete_file(&segment.file_name())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::{Read, Write};

    use super::*;
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
    use crate::storage::structured::FOOTER_LEN;

    fn memory_storage() -> Arc<dyn Storage> {
        Arc::new(MemoryStorage::new(MemoryStorageConfig::default()))
    }

    fn doc(external_id: &str, title: &str) -> Document {
        Document::builder()
            .add_text("_id", external_id)
            .add_text("title", title)
            .build()
    }

    fn read_file(storage: &dyn Storage, name: &str) -> Vec<u8> {
        let mut bytes = Vec::new();
        storage
            .open_input(name)
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        bytes
    }

    fn write_file(storage: &dyn Storage, name: &str, bytes: &[u8]) {
        let mut output = storage.create_output(name).unwrap();
        output.write_all(bytes).unwrap();
        output.close().unwrap();
    }

    /// Overwrites the first `from` in the file with `to`, of the same
    /// length. Aimed at a JSON string value, it leaves the document
    /// parseable, so only the footer can tell that it changed.
    fn corrupt(storage: &dyn Storage, name: &str, from: &[u8], to: &[u8]) {
        let mut bytes = read_file(storage, name);
        let at = bytes
            .windows(from.len())
            .position(|window| window == from)
            .expect("the bytes to corrupt are in the file");
        bytes[at..at + from.len()].copy_from_slice(to);
        write_file(storage, name, &bytes);
    }

    fn assert_checksum_mismatch<T: std::fmt::Debug>(result: Result<T>) {
        match result {
            Err(LaurusError::Index(msg)) => assert!(msg.contains("checksum mismatch"), "{msg}"),
            other => panic!("expected a checksum mismatch, got {other:?}"),
        }
    }

    /// A store with one committed segment holding document 1 (`ext-1`,
    /// titled `alpha`), and that segment's file name.
    fn committed_store(storage: &Arc<dyn Storage>) -> (UnifiedDocumentStore, String) {
        let mut store = UnifiedDocumentStore::new(storage.clone());
        store.add_document(doc("ext-1", "alpha")).unwrap();
        store.commit().unwrap();
        let name = store.segments()[0].file_name();
        (store, name)
    }

    /// Issue #1297: reading one field of many documents takes it from
    /// pending, cached and committed documents alike, and leaves the
    /// document cache as it was.
    #[test]
    fn get_field_values_batch_reads_one_field_without_caching() {
        let mut store = UnifiedDocumentStore::new(memory_storage());
        store.add_document(doc("ext-1", "alpha")).unwrap();
        store.add_document(doc("ext-2", "beta")).unwrap();
        store
            .add_document(Document::builder().add_text("_id", "ext-3").build())
            .unwrap();
        store.commit().unwrap();
        store.add_document(doc("ext-4", "delta")).unwrap();
        store
            .get_document(1)
            .unwrap()
            .expect("document 1 is committed");
        assert_eq!(store.doc_cache.lock().len(), 1);

        let values = store
            .get_field_values_batch(&[1, 2, 3, 4, 99], "title")
            .unwrap();

        let text = |value: &str| crate::data::DataValue::Text(value.to_string());
        assert_eq!(
            values,
            HashMap::from([(1, text("alpha")), (2, text("beta")), (4, text("delta"))])
        );
        assert_eq!(
            store.doc_cache.lock().len(),
            1,
            "documents read from segments are not cached"
        );
    }

    /// A segment corrupted after the commit that wrote it is reported by
    /// every read, not served (Issue #1264).
    #[test]
    fn a_segment_corrupted_after_its_commit_fails_every_read() {
        let storage = memory_storage();
        let (store, name) = committed_store(&storage);
        corrupt(&*storage, &name, b"alpha", b"alphb");

        assert_checksum_mismatch(store.get_document(1));
        // The failure is not remembered as "no such document".
        assert_checksum_mismatch(store.get_document(1));
        assert_checksum_mismatch(store.get_documents_batch(&[1]));
        assert_checksum_mismatch(store.find_by_external_id("ext-1"));
        assert_checksum_mismatch(store.find_all_by_external_id("ext-1"));
    }

    /// A reopened store verifies a segment on its first read, rather than
    /// scanning it unverified until the next commit (Issue #1264).
    #[test]
    fn a_segment_corrupted_before_a_reopen_fails_its_first_read() {
        let storage = memory_storage();
        let (_store, name) = committed_store(&storage);
        corrupt(&*storage, &name, b"alpha", b"alphb");

        let reopened = UnifiedDocumentStore::open(storage).unwrap();
        assert_checksum_mismatch(reopened.get_document(1));
        assert_checksum_mismatch(reopened.get_documents_batch(&[1]));
    }

    /// `commit` does not read segments back, so a segment corrupted before
    /// it is reported by the first read instead of being dropped from the
    /// commit's index build (Issue #1264).
    #[test]
    fn a_segment_corrupted_before_its_commit_fails_its_first_read() {
        let storage = memory_storage();
        let mut store = UnifiedDocumentStore::new(storage.clone());
        let segment = store
            .add_segment(&HashMap::from([(1, doc("ext-1", "alpha"))]))
            .unwrap();
        corrupt(&*storage, &segment.file_name(), b"alpha", b"alphb");

        store.commit().unwrap();
        assert_checksum_mismatch(store.get_document(1));
    }

    /// A segment written before Issue #1214, ending in a 4-byte trailer
    /// instead of a footer, still opens and serves its documents.
    #[test]
    fn a_segment_with_a_legacy_trailer_still_opens() {
        let storage = memory_storage();
        let (_store, name) = committed_store(&storage);
        let bytes = read_file(&*storage, &name);
        let mut legacy = bytes[..bytes.len() - FOOTER_LEN as usize].to_vec();
        legacy.extend_from_slice(&0x1234_5678u32.to_le_bytes());
        write_file(&*storage, &name, &legacy);

        let reopened = UnifiedDocumentStore::open(storage).unwrap();
        let found = reopened.get_document(1).unwrap().expect("document 1");
        assert_eq!(
            found.fields.get("title").and_then(|v| v.as_text()),
            Some("alpha")
        );
    }

    /// A reader trusts its offset index once built; an entry whose doc id
    /// no longer matches is reported as corruption instead of panicking or
    /// being served as another document.
    #[test]
    fn a_doc_id_changed_after_the_index_is_built_is_reported() {
        let storage = memory_storage();
        let segment = DocumentSegmentWriter::new(storage.clone())
            .write_segment(0, &HashMap::from([(1, doc("ext-1", "alpha"))]))
            .unwrap();
        let reader = DocumentSegmentReader::new(storage.clone(), segment.clone());
        assert!(reader.get_document(1).unwrap().is_some());

        // The first entry's doc id follows the u32 doc count.
        let mut bytes = read_file(&*storage, &segment.file_name());
        bytes[4..12].copy_from_slice(&2u64.to_le_bytes());
        write_file(&*storage, &segment.file_name(), &bytes);

        for result in [
            reader.get_document(1).map(|_| ()),
            reader
                .get_documents_batch(&std::collections::HashSet::from([1]))
                .map(|_| ()),
        ] {
            match result {
                Err(LaurusError::Index(msg)) => {
                    assert!(msg.contains("expected document 1"), "{msg}")
                }
                other => panic!("expected an Index error, got {other:?}"),
            }
        }
    }

    /// A segment file's document count is bounded by the file before the
    /// offset index is sized from it (Issue #1220). One million documents
    /// cannot fit in a file holding one; an unbounded reader reserves the
    /// index and then runs out of file instead.
    #[test]
    fn a_doc_count_the_segment_file_cannot_hold_is_rejected() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let docs = HashMap::from([(1u64, Document::builder().add_text("title", "a").build())]);
        let segment = DocumentSegmentWriter::new(storage.clone())
            .write_segment(0, &docs)
            .unwrap();
        assert!(DocumentSegmentReader::with_index(storage.clone(), segment.clone()).is_ok());

        let mut bytes = Vec::new();
        storage
            .open_input(&segment.file_name())
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        bytes[0..4].copy_from_slice(&1_000_000u32.to_le_bytes());
        let mut output = storage.create_output(&segment.file_name()).unwrap();
        output.write_all(&bytes).unwrap();
        output.close().unwrap();

        match DocumentSegmentReader::with_index(storage, segment) {
            Err(LaurusError::Index(msg)) => {
                assert!(msg.contains("document segment doc count"), "{msg}");
            }
            Err(other) => panic!("expected Index error, got {other:?}"),
            Ok(_) => panic!("a doc count the file cannot hold must be rejected"),
        }
    }

    /// Which file names a [`FaultyStorage`] fails, called once per call.
    type Rule = Box<dyn FnMut(&str) -> bool + Send>;

    /// A [`MemoryStorage`] that fails the calls its rules accept: creating,
    /// opening or deleting a file, the sync of an output it created, and
    /// the storage sync that follows a rename (Issues #1804, #1798).
    struct FaultyStorage {
        inner: MemoryStorage,
        fail_create: parking_lot::Mutex<Option<Rule>>,
        fail_open: parking_lot::Mutex<Option<Rule>>,
        fail_delete: parking_lot::Mutex<Option<Rule>>,
        /// Fails `flush_and_sync` of the outputs created for these names.
        fail_output_sync: parking_lot::Mutex<Option<Rule>>,
        /// While set, fails the first storage sync after each rename.
        fail_sync_after_rename: std::sync::atomic::AtomicBool,
        renamed: std::sync::atomic::AtomicBool,
    }

    impl std::fmt::Debug for FaultyStorage {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("FaultyStorage").finish_non_exhaustive()
        }
    }

    impl FaultyStorage {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: MemoryStorage::new(MemoryStorageConfig::default()),
                fail_create: parking_lot::Mutex::new(None),
                fail_open: parking_lot::Mutex::new(None),
                fail_delete: parking_lot::Mutex::new(None),
                fail_output_sync: parking_lot::Mutex::new(None),
                fail_sync_after_rename: std::sync::atomic::AtomicBool::new(false),
                renamed: std::sync::atomic::AtomicBool::new(false),
            })
        }

        fn set(
            rule: &parking_lot::Mutex<Option<Rule>>,
            new: impl FnMut(&str) -> bool + Send + 'static,
        ) {
            *rule.lock() = Some(Box::new(new));
        }

        fn disarm(&self) {
            *self.fail_create.lock() = None;
            *self.fail_open.lock() = None;
            *self.fail_delete.lock() = None;
            *self.fail_output_sync.lock() = None;
            self.fail_sync_after_rename
                .store(false, std::sync::atomic::Ordering::SeqCst);
        }

        fn hits(rule: &parking_lot::Mutex<Option<Rule>>, name: &str) -> bool {
            rule.lock().as_mut().is_some_and(|rule| rule(name))
        }

        fn injected(name: &str) -> LaurusError {
            LaurusError::storage(format!("injected failure on {name}"))
        }
    }

    /// An output whose `flush_and_sync` fails.
    #[derive(Debug)]
    struct UnsyncableOutput(Box<dyn crate::storage::StorageOutput>);

    impl Write for UnsyncableOutput {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.write(buf)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.0.flush()
        }
    }

    impl std::io::Seek for UnsyncableOutput {
        fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
            self.0.seek(pos)
        }
    }

    impl crate::storage::StorageOutput for UnsyncableOutput {
        fn flush_and_sync(&mut self) -> Result<()> {
            Err(LaurusError::storage("injected sync failure"))
        }
        fn position(&self) -> Result<u64> {
            self.0.position()
        }
        fn close(&mut self) -> Result<()> {
            self.0.close()
        }
    }

    impl Storage for FaultyStorage {
        fn open_input(&self, name: &str) -> Result<Box<dyn StorageInput>> {
            if Self::hits(&self.fail_open, name) {
                return Err(Self::injected(name));
            }
            self.inner.open_input(name)
        }
        fn create_output(&self, name: &str) -> Result<Box<dyn crate::storage::StorageOutput>> {
            if Self::hits(&self.fail_create, name) {
                return Err(Self::injected(name));
            }
            let output = self.inner.create_output(name)?;
            if Self::hits(&self.fail_output_sync, name) {
                return Ok(Box::new(UnsyncableOutput(output)));
            }
            Ok(output)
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
            if Self::hits(&self.fail_delete, name) {
                return Err(Self::injected(name));
            }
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
            self.inner.rename_file(old_name, new_name)?;
            self.renamed
                .store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
        fn create_temp_output(
            &self,
            prefix: &str,
        ) -> Result<(String, Box<dyn crate::storage::StorageOutput>)> {
            self.inner.create_temp_output(prefix)
        }
        fn sync(&self) -> Result<()> {
            let after_rename = self
                .renamed
                .swap(false, std::sync::atomic::Ordering::SeqCst);
            if after_rename
                && self
                    .fail_sync_after_rename
                    .load(std::sync::atomic::Ordering::SeqCst)
            {
                return Err(LaurusError::storage("injected sync failure after a rename"));
            }
            self.inner.sync()
        }
        fn close(&mut self) -> Result<()> {
            self.inner.close()
        }
    }

    fn title_of(document: Option<Document>) -> Option<String> {
        document?
            .fields
            .get("title")
            .and_then(|value| value.as_text())
            .map(str::to_string)
    }

    /// Issue #1804: a commit whose segment cannot be written keeps its
    /// pending documents, so they stay readable and the next commit writes
    /// them. It used to drop them, and the engine's next commit then
    /// truncated the WAL, so their stored fields were lost.
    #[test]
    fn a_failed_commit_keeps_its_pending_documents() {
        let storage = FaultyStorage::new();
        let mut store = UnifiedDocumentStore::new(storage.clone());
        let doc_id = store.add_document(doc("a", "alpha")).unwrap();

        FaultyStorage::set(&storage.fail_create, |name| {
            name.starts_with("doc_segment_")
        });
        assert!(store.commit().is_err(), "writing the segment must fail");
        assert_eq!(
            title_of(store.get_document(doc_id).unwrap()).as_deref(),
            Some("alpha"),
            "after the failed commit"
        );

        storage.disarm();
        store.commit().unwrap();
        assert_eq!(store.segments().len(), 1, "the next commit wrote them");

        let reopened = UnifiedDocumentStore::open(storage).unwrap();
        assert_eq!(
            title_of(reopened.get_document(doc_id).unwrap()).as_deref(),
            Some("alpha"),
            "after reopening"
        );
    }

    // ── Merges (Issue #1798) ────────────────────────────────────────────

    /// A policy that merges runs of 3 segments of any similar size.
    fn policy_of_three() -> MergePolicy {
        MergePolicy {
            merge_factor: 3,
            max_segments: 100,
            max_merged_bytes: u64::MAX,
            max_inputs_per_commit: 1000,
            max_read_bytes_per_commit: u64::MAX,
        }
    }

    /// The runs `policy` selects of segments whose files have their sizes.
    fn select(policy: &MergePolicy, sizes: &[u64]) -> Vec<Range<usize>> {
        policy.select(
            sizes,
            sizes,
            &vec![false; sizes.len()],
            &HashSet::new(),
            &vec![false; sizes.len()],
        )
    }

    /// `runs` as `(start, end)` pairs.
    fn spans(runs: Vec<Range<usize>>) -> Vec<(usize, usize)> {
        runs.into_iter().map(|run| (run.start, run.end)).collect()
    }

    /// The segment sizes after `commits` commits, each first merging what
    /// `policy` selects (a merge's size being the sum of its inputs') and
    /// then adding a segment of the size `size_of` gives it, and the
    /// largest count after any commit.
    fn simulate(
        policy: &MergePolicy,
        commits: usize,
        mut size_of: impl FnMut(usize) -> u64,
    ) -> (Vec<u64>, usize) {
        let mut sizes: Vec<u64> = Vec::new();
        let mut largest = 0;
        for commit in 0..commits {
            for run in select(policy, &sizes).into_iter().rev() {
                let total = sizes[run.clone()].iter().sum();
                sizes.splice(run, [total]);
            }
            sizes.push(size_of(commit));
            largest = largest.max(sizes.len());
        }
        (sizes, largest)
    }

    #[test]
    fn a_run_of_similar_segments_merges() {
        let policy = MergePolicy::default();
        assert_eq!(spans(select(&policy, &[100; 10])), [(0, 10)]);
        assert!(select(&policy, &[100; 9]).is_empty(), "too few");
        // Within `max_segments`, a run whose largest is over 8 times its
        // smallest does not merge.
        assert!(select(&policy, &[900, 100, 100, 100, 100, 100, 100, 100, 100, 100]).is_empty());
        assert_eq!(
            spans(select(
                &policy,
                &[800, 100, 100, 100, 100, 100, 100, 100, 100, 100]
            )),
            [(0, 10)]
        );
    }

    #[test]
    fn over_max_segments_a_run_of_any_sizes_merges() {
        let policy = MergePolicy {
            max_segments: 10,
            ..MergePolicy::default()
        };
        let mut sizes = vec![1_000_000, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1_000_000];
        assert_eq!(
            spans(select(&policy, &sizes)),
            [(0, 10)],
            "the cheapest run"
        );
        sizes.pop();
        assert!(select(&policy, &sizes).is_empty(), "within max_segments");
    }

    #[test]
    fn the_cheapest_run_merges_first_and_the_earliest_on_a_tie() {
        let policy = MergePolicy {
            max_inputs_per_commit: 10,
            ..MergePolicy::default()
        };
        let mut sizes = vec![50; 10];
        sizes.extend([10; 10]);
        assert_eq!(spans(select(&policy, &sizes)), [(10, 20)]);
        assert_eq!(spans(select(&policy, &[10; 15])), [(0, 10)]);
    }

    #[test]
    fn a_run_over_the_size_cap_does_not_merge() {
        let policy = MergePolicy {
            merge_factor: 2,
            max_segments: 0,
            max_merged_bytes: 1000,
            max_inputs_per_commit: 1000,
            max_read_bytes_per_commit: u64::MAX,
        };
        assert!(select(&policy, &[600, 600]).is_empty());
        assert_eq!(spans(select(&policy, &[600, 400])), [(0, 2)]);
    }

    #[test]
    fn blocked_segments_and_failed_runs_are_left_out() {
        let policy = policy_of_three();
        let sizes = [10; 5];
        let blocked = [false, true, false, false, false];
        assert_eq!(
            spans(policy.select(&sizes, &sizes, &blocked, &HashSet::new(), &[false; 5])),
            [(2, 5)]
        );
        let failed: HashSet<Range<usize>> = std::iter::once(0..3).collect();
        assert_eq!(
            spans(policy.select(&sizes, &sizes, &[false; 5], &failed, &[false; 5])),
            [(1, 4)]
        );
    }

    /// A store left with 30,000 one-document segments by an older build
    /// catches up 1,000 segments at a time, whatever the read budget: those
    /// merges bound the segment count (Issue #1820).
    #[test]
    fn one_commit_merges_at_most_max_inputs_per_commit_segments() {
        for budget in [MAX_MERGE_READ_BYTES_PER_COMMIT, 1] {
            let policy = MergePolicy {
                max_read_bytes_per_commit: budget,
                ..MergePolicy::default()
            };
            let runs = select(&policy, &vec![150; 30_000]);
            assert_eq!(runs.len(), 100, "budget {budget}");
            assert!(runs.windows(2).all(|pair| pair[0].end <= pair[1].start));

            // Each commit removes 900 segments and adds one.
            let mut sizes = vec![150u64; 30_000];
            let mut commits = 0;
            while sizes.len() > MAX_SEGMENTS && commits < 100 {
                for run in select(&policy, &sizes).into_iter().rev() {
                    let total = sizes[run.clone()].iter().sum();
                    sizes.splice(run, [total]);
                }
                sizes.push(150);
                commits += 1;
            }
            assert_eq!(commits, 34, "budget {budget}");
        }
    }

    /// With one segment of the same size per commit, segments merge in
    /// tiers of 10: the count stays at most 9 per digit of the commit count.
    #[test]
    fn the_count_of_equal_segments_stays_logarithmic() {
        let (sizes, largest) = simulate(&MergePolicy::default(), 20_000, |_| 150);
        assert!(largest <= 9 * 5 + 1, "largest count {largest}");
        assert_eq!(sizes.iter().sum::<u64>(), 20_000 * 150);
    }

    /// With segments of very different sizes, the count stays at most one
    /// above `max_segments`.
    #[test]
    fn the_count_of_mixed_segments_stays_within_max_segments() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let (_, largest) = simulate(&MergePolicy::default(), 5_000, |_| {
            // xorshift: sizes from 1 byte to about 1 MB, log-uniform.
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            1u64 << (state % 20)
        });
        assert!(largest <= MAX_SEGMENTS + 1, "largest count {largest}");
    }

    /// Commits each `(doc id, external id, title)` group, as one segment.
    fn commit_groups(store: &mut UnifiedDocumentStore, groups: &[&[(u64, &str, &str)]]) {
        for group in groups {
            for &(doc_id, external_id, title) in *group {
                store.put_document_with_id(doc_id, doc(external_id, title));
            }
            store.commit().unwrap();
        }
    }

    /// The title each doc id up to `up_to` reads as, by `get_document`,
    /// `get_documents_batch` and `get_field_values_batch`, from segments
    /// rather than the document cache. Asserts the three agree.
    fn read_titles(store: &UnifiedDocumentStore, up_to: u64) -> BTreeMap<u64, String> {
        let ids: Vec<u64> = (0..=up_to).collect();
        store.doc_cache.lock().clear();
        let single: BTreeMap<u64, String> = ids
            .iter()
            .filter_map(|&id| Some((id, title_of(store.get_document(id).unwrap())?)))
            .collect();
        store.doc_cache.lock().clear();
        let batch: BTreeMap<u64, String> = store
            .get_documents_batch(&ids)
            .unwrap()
            .into_iter()
            .filter_map(|(id, doc)| Some((id, title_of(Some(doc))?)))
            .collect();
        store.doc_cache.lock().clear();
        let values: BTreeMap<u64, String> = store
            .get_field_values_batch(&ids, "title")
            .unwrap()
            .into_iter()
            .filter_map(|(id, value)| Some((id, value.as_text()?.to_string())))
            .collect();
        assert_eq!(single, batch, "get_document and get_documents_batch");
        assert_eq!(single, values, "get_document and get_field_values_batch");
        single
    }

    /// Commits whose doc id ranges overlap, with doc ids 1, 4 and 9 in two
    /// segments each, the later holding the copy reads return, and the
    /// external id `dup` given to doc ids 11 and 12, which the first merge
    /// puts in one segment. That merge's segment is followed by the
    /// commit's own, with the copy of doc id 9 reads return.
    const OVERLAPPING: &[&[(u64, &str, &str)]] = &[
        &[
            (5, "e5", "five"),
            (1, "e1", "one-old"),
            (11, "dup", "eleven"),
        ],
        &[(3, "e3", "three"), (9, "e9", "nine-old")],
        &[
            (1, "e1", "one-new"),
            (7, "e7", "seven"),
            (12, "dup", "twelve"),
        ],
        &[
            (2, "e2", "two"),
            (4, "e4", "four-old"),
            (9, "e9", "nine-new"),
        ],
        &[(4, "e4", "four-new")],
        &[(6, "e6", "six")],
        &[(8, "e8", "eight")],
    ];

    fn overlapping_titles() -> BTreeMap<u64, String> {
        let mut titles = BTreeMap::new();
        for group in OVERLAPPING {
            for &(doc_id, _, title) in *group {
                titles.insert(doc_id, title.to_string());
            }
        }
        titles
    }

    /// A merge returns the same document for every doc id, also where the
    /// ranges of its inputs overlap and a doc id is in several of them, and
    /// so does the store reopened after it; the next doc id does not
    /// change.
    #[test]
    fn merges_return_the_same_document_for_every_doc_id() {
        let storage = memory_storage();
        let mut store = UnifiedDocumentStore::new(storage.clone());
        store.set_merge_policy(policy_of_three());
        commit_groups(&mut store, OVERLAPPING);

        assert!(
            store.segments().len() < OVERLAPPING.len(),
            "segments merged: {:?}",
            store.segments()
        );
        assert!(
            !storage.file_exists("doc_segment_000000.docs"),
            "the first segment was merged and deleted"
        );
        assert_eq!(read_titles(&store, 13), overlapping_titles());
        assert_eq!(store.next_doc_id(), 13);
        assert_eq!(store.find_by_external_id("dup").unwrap(), Some(12));

        let reopened = UnifiedDocumentStore::open(storage).unwrap();
        assert_eq!(read_titles(&reopened, 13), overlapping_titles());
        assert_eq!(reopened.next_doc_id(), 13);
        assert_eq!(reopened.segments().len(), store.segments().len());
    }

    /// Among pending documents too, the newest doc id of an external id is
    /// found, whatever the order of the pending map.
    #[test]
    fn the_newest_pending_document_of_an_external_id_is_found() {
        let mut store = UnifiedDocumentStore::new(memory_storage());
        for doc_id in 1..=50 {
            store.put_document_with_id(doc_id, doc("same", &doc_id.to_string()));
        }
        assert_eq!(store.find_by_external_id("same").unwrap(), Some(50));
    }

    /// One-document commits under the default policy keep the count of
    /// segments, and of their files, logarithmic in the commit count.
    #[test]
    fn the_segment_count_stays_bounded_over_many_commits() {
        let storage = memory_storage();
        let mut store = UnifiedDocumentStore::new(storage.clone());
        for doc_id in 1..=1000u64 {
            store.put_document_with_id(doc_id, doc(&format!("e{doc_id}"), &doc_id.to_string()));
            store.commit().unwrap();
            assert!(
                store.segments().len() <= 9 * 3 + 1,
                "{} segments after {doc_id} commits",
                store.segments().len()
            );
        }
        let files = storage
            .list_files()
            .unwrap()
            .into_iter()
            .filter(|name| segment_id_of(name).is_some())
            .count();
        assert_eq!(files, store.segments().len());

        let reopened = UnifiedDocumentStore::open(storage).unwrap();
        let titles = read_titles(&reopened, 1000);
        assert_eq!(titles.len(), 1000);
        assert!(titles.iter().all(|(id, title)| *title == id.to_string()));
    }

    /// Three committed one-document segments, `alpha`, `beta` and `gamma`
    /// (doc ids 1 to 3, segment ids 0 to 2), under [`policy_of_three`]: the
    /// next commit merges them.
    fn three_segments(storage: Arc<dyn Storage>) -> UnifiedDocumentStore {
        let mut store = UnifiedDocumentStore::new(storage);
        store.set_merge_policy(policy_of_three());
        commit_groups(
            &mut store,
            &[
                &[(1, "a", "alpha")],
                &[(2, "b", "beta")],
                &[(3, "c", "gamma")],
            ],
        );
        assert_eq!(store.segments().len(), 3);
        store
    }

    fn segment_ids(store: &UnifiedDocumentStore) -> Vec<u32> {
        store.segments().iter().map(|segment| segment.id).collect()
    }

    fn all_four() -> BTreeMap<u64, String> {
        BTreeMap::from([
            (1, "alpha".to_string()),
            (2, "beta".to_string()),
            (3, "gamma".to_string()),
            (4, "delta".to_string()),
        ])
    }

    /// The commit that merges the three segments, adding `delta` (doc id
    /// 4). The merge's result takes segment id 3, the commit's own segment
    /// segment id 4.
    fn commit_delta(store: &mut UnifiedDocumentStore) -> Result<()> {
        store.put_document_with_id(4, doc("d", "delta"));
        store.commit()
    }

    #[test]
    fn a_merge_is_published_with_the_commit_s_segment() {
        let storage = memory_storage();
        let mut store = three_segments(storage.clone());
        commit_delta(&mut store).unwrap();
        assert_eq!(segment_ids(&store), [3, 4]);
        for name in [
            "doc_segment_000000.docs",
            "doc_segment_000001.docs",
            "doc_segment_000002.docs",
        ] {
            assert!(!storage.file_exists(name), "{name} was deleted");
        }
        let merged = &store.segments()[0];
        assert_eq!(
            (merged.start_doc_id, merged.end_doc_id, merged.doc_count),
            (1, 3, 3)
        );
        assert_eq!(read_titles(&store, 5), all_four());
    }

    /// A segment corrupted on storage fails the merge instead of being
    /// copied under a fresh checksum: the commit goes on, every segment
    /// stays, and the segment is left out of later merges.
    #[test]
    fn a_corrupted_segment_fails_its_merge_and_stays() {
        let storage = memory_storage();
        let mut store = three_segments(storage.clone());
        corrupt(&*storage, "doc_segment_000001.docs", b"beta", b"betb");

        commit_delta(&mut store).unwrap();
        assert_eq!(segment_ids(&store), [0, 1, 2, 4]);
        assert!(storage.file_exists("doc_segment_000001.docs"));
        assert!(
            !storage.file_exists("doc_segment_000003.docs"),
            "no result is left"
        );
        assert_checksum_mismatch(store.get_document(2));
        assert_eq!(
            title_of(store.get_document(1).unwrap()).as_deref(),
            Some("alpha")
        );

        // Later commits merge the run after it rather than retrying it.
        store.put_document_with_id(5, doc("e", "epsilon"));
        store.commit().unwrap();
        assert_eq!(segment_ids(&store), [0, 1, 2, 4, 5]);
        store.put_document_with_id(6, doc("f", "zeta"));
        store.commit().unwrap();
        assert_eq!(segment_ids(&store), [0, 1, 6, 7]);
    }

    /// A segment whose footer verifies, but whose doc id is outside the
    /// segment's range, fails the merge.
    #[test]
    fn a_segment_with_a_doc_id_outside_its_range_fails_its_merge() {
        let storage = memory_storage();
        let mut store = three_segments(storage.clone());
        let name = "doc_segment_000001.docs";
        let mut bytes = read_file(&*storage, name);
        // The first entry's doc id follows the u32 doc count.
        bytes[4..12].copy_from_slice(&99u64.to_le_bytes());
        crate::storage::structured::restamp_footer(&mut bytes);
        write_file(&*storage, name, &bytes);

        commit_delta(&mut store).unwrap();
        assert_eq!(segment_ids(&store), [0, 1, 2, 4]);
        assert!(storage.file_exists(name));
    }

    /// Rewrites segment file `name` to end in a 4-byte trailer, as written
    /// before Issue #1214.
    fn make_legacy(storage: &dyn Storage, name: &str) {
        let bytes = read_file(storage, name);
        let mut legacy = bytes[..bytes.len() - FOOTER_LEN as usize].to_vec();
        legacy.extend_from_slice(&0x1234_5678u32.to_le_bytes());
        write_file(storage, name, &legacy);
    }

    /// A segment with a legacy trailer merges once its documents decode,
    /// and the result ends in a footer.
    #[test]
    fn a_segment_with_a_legacy_trailer_merges() {
        let storage = memory_storage();
        let mut store = three_segments(storage.clone());
        make_legacy(&*storage, "doc_segment_000001.docs");

        commit_delta(&mut store).unwrap();
        assert_eq!(segment_ids(&store), [3, 4]);
        let merged = storage.open_input("doc_segment_000003.docs").unwrap();
        assert!(ends_in_footer(merged).unwrap());
        let reopened = UnifiedDocumentStore::open(storage).unwrap();
        assert_eq!(read_titles(&reopened, 5), all_four());
    }

    /// A segment with a legacy trailer, which verifies nothing, and a
    /// document that does not decode does not merge.
    #[test]
    fn a_legacy_segment_with_a_document_that_does_not_decode_fails_its_merge() {
        let storage = memory_storage();
        let mut store = three_segments(storage.clone());
        let name = "doc_segment_000001.docs";
        corrupt(&*storage, name, b"\"beta\"", b"'beta'");
        make_legacy(&*storage, name);

        commit_delta(&mut store).unwrap();
        assert_eq!(segment_ids(&store), [0, 1, 2, 4]);
    }

    /// Issue #1798: a result that cannot be written leaves the run as it
    /// was, and nothing of the result; the commit goes on.
    #[test]
    fn a_merge_whose_result_cannot_be_written_is_left_out() {
        for fail_sync in [false, true] {
            let storage = FaultyStorage::new();
            let mut store = three_segments(storage.clone());
            let result = |name: &str| name == "doc_segment_000003.docs";
            if fail_sync {
                FaultyStorage::set(&storage.fail_output_sync, result);
            } else {
                FaultyStorage::set(&storage.fail_create, result);
            }

            commit_delta(&mut store).unwrap();
            assert_eq!(segment_ids(&store), [0, 1, 2, 4], "fail_sync {fail_sync}");
            assert!(!storage.file_exists("doc_segment_000003.docs"));
            assert_eq!(read_titles(&store, 5), all_four());

            // The next commit does not try the same run again.
            store.put_document_with_id(5, doc("e", "epsilon"));
            store.commit().unwrap();
            assert_eq!(segment_ids(&store), [0, 5, 6], "fail_sync {fail_sync}");
            let mut five = all_four();
            five.insert(5, "epsilon".to_string());
            assert_eq!(read_titles(&store, 5), five);

            storage.disarm();
            let reopened = UnifiedDocumentStore::open(storage).unwrap();
            assert_eq!(read_titles(&reopened, 5), five);
        }
    }

    /// A commit while another merges publishes its own segment only.
    #[test]
    fn a_commit_does_not_merge_while_another_merges() {
        let mut store = three_segments(memory_storage());
        let state = store.merge_state();
        let merging = state.try_lock().expect("no merge is running");
        commit_delta(&mut store).unwrap();
        assert_eq!(segment_ids(&store), [0, 1, 2, 3]);
        drop(merging);
        store.commit().unwrap();
        assert_eq!(segment_ids(&store), [4, 3]);
    }

    /// Issue #1798: a manifest that cannot be published fails the commit
    /// and leaves the list as it was; the result is deleted, and the next
    /// commit merges again.
    #[test]
    fn a_merge_whose_manifest_cannot_be_published_changes_nothing() {
        for reopen in [false, true] {
            let storage = FaultyStorage::new();
            let mut store = three_segments(storage.clone());
            FaultyStorage::set(&storage.fail_create, |name| name == "segments.json.tmp");

            assert!(commit_delta(&mut store).is_err());
            // The commit's own segment stays in memory, as before Issue #1798.
            assert_eq!(segment_ids(&store), [0, 1, 2, 4]);
            assert!(!storage.file_exists("doc_segment_000003.docs"));
            assert_eq!(read_titles(&store, 5), all_four());
            storage.disarm();

            if reopen {
                // Reopened, the store holds what the last published
                // manifest names, and deletes the segment it did not
                // publish.
                drop(store);
                let reopened = UnifiedDocumentStore::open(storage.clone()).unwrap();
                let mut committed = all_four();
                committed.remove(&4);
                assert_eq!(read_titles(&reopened, 5), committed);
                assert!(!storage.file_exists("doc_segment_000004.docs"));
            } else {
                store.commit().unwrap();
                assert_eq!(segment_ids(&store), [5, 4]);
                assert_eq!(read_titles(&store, 5), all_four());
            }
        }
    }

    /// Issue #1798: when the sync after the manifest's rename fails, the
    /// commit fails, the store reads the new manifest, and the merged
    /// segments' files stay, as a crash may bring back the manifest naming
    /// them, until a later commit's sync succeeds.
    #[test]
    fn a_merge_whose_manifest_sync_fails_keeps_its_inputs_until_a_sync_succeeds() {
        let storage = FaultyStorage::new();
        let mut store = three_segments(storage.clone());
        storage
            .fail_sync_after_rename
            .store(true, std::sync::atomic::Ordering::SeqCst);

        let error = commit_delta(&mut store).unwrap_err();
        assert!(error.to_string().contains("is published"), "{error}");
        assert_eq!(segment_ids(&store), [3, 4]);
        for name in [
            "doc_segment_000000.docs",
            "doc_segment_000001.docs",
            "doc_segment_000002.docs",
        ] {
            assert!(storage.file_exists(name), "{name} is kept");
        }
        assert_eq!(read_titles(&store, 5), all_four());

        // Reopened without a crash, the store reads the new manifest and
        // deletes the merged segments.
        storage.disarm();
        let reopened = UnifiedDocumentStore::open(storage.clone()).unwrap();
        assert_eq!(read_titles(&reopened, 5), all_four());
        assert!(!storage.file_exists("doc_segment_000000.docs"));
    }

    #[test]
    fn the_next_synced_commit_deletes_the_inputs_kept_after_a_failed_sync() {
        let storage = FaultyStorage::new();
        let mut store = three_segments(storage.clone());
        storage
            .fail_sync_after_rename
            .store(true, std::sync::atomic::Ordering::SeqCst);
        assert!(commit_delta(&mut store).is_err());
        assert!(storage.file_exists("doc_segment_000000.docs"));

        storage.disarm();
        store.commit().unwrap();
        for name in [
            "doc_segment_000000.docs",
            "doc_segment_000001.docs",
            "doc_segment_000002.docs",
        ] {
            assert!(!storage.file_exists(name), "{name} was deleted");
        }
        assert_eq!(read_titles(&store, 5), all_four());
    }

    /// Issue #1798: merged segments that cannot be deleted are left to the
    /// next open, which deletes them.
    #[test]
    fn merged_segments_that_cannot_be_deleted_are_deleted_by_the_next_open() {
        let storage = FaultyStorage::new();
        let mut store = three_segments(storage.clone());
        FaultyStorage::set(&storage.fail_delete, |name| {
            name.starts_with("doc_segment_")
        });

        commit_delta(&mut store).unwrap();
        assert_eq!(segment_ids(&store), [3, 4]);
        assert!(storage.file_exists("doc_segment_000000.docs"));

        storage.disarm();
        let reopened = UnifiedDocumentStore::open(storage.clone()).unwrap();
        assert_eq!(read_titles(&reopened, 5), all_four());
        for name in [
            "doc_segment_000000.docs",
            "doc_segment_000001.docs",
            "doc_segment_000002.docs",
        ] {
            assert!(!storage.file_exists(name), "{name} was deleted");
        }
    }

    /// Issue #1798: a store whose manifest is missing while segment files
    /// are present refuses to open, and deletes nothing.
    #[test]
    fn opening_refuses_segment_files_without_a_manifest() {
        let storage = memory_storage();
        let (_store, name) = committed_store(&storage);
        storage.delete_file(MANIFEST_FILE).unwrap();

        let error = UnifiedDocumentStore::open(storage.clone()).unwrap_err();
        assert!(error.to_string().contains("is missing"), "{error}");
        assert!(storage.file_exists(&name));
    }

    /// Issue #1798: a manifest that is there but cannot be opened fails the
    /// open, rather than being read as no manifest, and nothing is deleted.
    #[test]
    fn opening_fails_when_the_manifest_cannot_be_opened() {
        let storage = FaultyStorage::new();
        let dyn_storage: Arc<dyn Storage> = storage.clone();
        let (_store, name) = committed_store(&dyn_storage);
        let orphan = "doc_segment_000042.docs";
        write_file(&*storage, orphan, b"left behind");
        FaultyStorage::set(&storage.fail_open, |name| name == MANIFEST_FILE);

        let error = UnifiedDocumentStore::open(dyn_storage).unwrap_err();
        assert!(error.to_string().contains("injected failure"), "{error}");
        assert!(storage.file_exists(&name));
        assert!(storage.file_exists(orphan), "nothing is swept");
    }

    /// Issue #1798: opening deletes the segment files the manifest does not
    /// name and its staging file, and numbers new segments above them.
    #[test]
    fn opening_deletes_the_files_the_manifest_does_not_name() {
        let storage = memory_storage();
        let (_store, name) = committed_store(&storage);
        write_file(&*storage, "doc_segment_000042.docs", b"left behind");
        write_file(&*storage, "segments.json.tmp", b"left behind");
        write_file(&*storage, "unrelated.bin", b"kept");

        let mut reopened = UnifiedDocumentStore::open(storage.clone()).unwrap();
        assert!(storage.file_exists(&name));
        assert!(!storage.file_exists("doc_segment_000042.docs"));
        assert!(!storage.file_exists("segments.json.tmp"));
        assert!(storage.file_exists("unrelated.bin"));
        reopened.add_document(doc("ext-2", "beta")).unwrap();
        reopened.commit().unwrap();
        assert_eq!(segment_ids(&reopened), [0, 43]);
    }

    /// A manifest from before the checksummed form, which was written in
    /// place, is not trusted to name every segment: nothing is swept.
    #[test]
    fn opening_with_a_legacy_manifest_deletes_nothing() {
        let storage = memory_storage();
        let (store, _name) = committed_store(&storage);
        let manifest = StoreManifest {
            version: 1,
            segments: store.segments().to_vec(),
            next_segment_id: 1,
        };
        write_file(
            &*storage,
            MANIFEST_FILE,
            &serde_json::to_vec(&manifest).unwrap(),
        );
        write_file(&*storage, "doc_segment_000042.docs", b"left behind");

        let reopened = UnifiedDocumentStore::open(storage.clone()).unwrap();
        assert!(storage.file_exists("doc_segment_000042.docs"));
        assert_eq!(
            title_of(reopened.get_document(1).unwrap()).as_deref(),
            Some("alpha")
        );
    }

    /// Issue #1798: a new store publishes a manifest before its first
    /// segment, so a crash before the commit's own manifest leaves a store
    /// that opens, with the unpublished segment deleted.
    #[test]
    fn the_first_segment_is_written_after_a_manifest() {
        let storage = FaultyStorage::new();
        let mut saves = 0;
        FaultyStorage::set(&storage.fail_create, move |name| {
            if name != "segments.json.tmp" {
                return false;
            }
            saves += 1;
            saves == 2
        });
        let mut store = UnifiedDocumentStore::new(storage.clone());
        store.add_document(doc("ext-1", "alpha")).unwrap();
        assert!(store.commit().is_err(), "the commit's manifest fails");
        assert!(storage.file_exists("doc_segment_000000.docs"));

        storage.disarm();
        let reopened = UnifiedDocumentStore::open(storage.clone()).unwrap();
        assert!(reopened.segments().is_empty());
        assert!(!storage.file_exists("doc_segment_000000.docs"));
    }

    // ── Dropping dead documents (Issue #1798) ───────────────────────────

    /// Liveness that holds every doc id live but those it lists.
    #[derive(Debug)]
    struct AllBut(HashSet<u64>);

    impl DocLiveness for AllBut {
        fn may_be_live(&self, doc_id: u64) -> bool {
            !self.0.contains(&doc_id)
        }

        fn live_upper_bound(&self, start: u64, end: u64) -> u64 {
            if start > end {
                return 0;
            }
            let dead = self
                .0
                .iter()
                .filter(|&&id| id >= start && id <= end)
                .count();
            end - start + 1 - dead as u64
        }
    }

    /// A rule dropping `dead`, at or below `droppable_through`.
    fn dropping(dead: &[u64], droppable_through: u64) -> DropRule {
        DropRule::new(
            Arc::new(AllBut(dead.iter().copied().collect())),
            droppable_through,
        )
    }

    fn titles(pairs: &[(u64, &str)]) -> BTreeMap<u64, String> {
        pairs
            .iter()
            .map(|&(doc_id, title)| (doc_id, title.to_string()))
            .collect()
    }

    /// A segment whose documents are all dead is rewritten alone, and the
    /// empty result is left out of the list, as a later segment reaches
    /// its largest doc id; neither file stays.
    #[test]
    fn a_dead_segment_is_rewritten_alone_and_left_out() {
        let storage = memory_storage();
        let mut store = three_segments(storage.clone());
        store.put_document_with_id(4, doc("d", "delta"));
        store.commit_with(Some(&dropping(&[2], 4))).unwrap();

        // Segment 3 was the result's, left out; 4 is the commit's own.
        assert_eq!(segment_ids(&store), [0, 2, 4]);
        for name in ["doc_segment_000001.docs", "doc_segment_000003.docs"] {
            assert!(!storage.file_exists(name), "{name} was deleted");
        }
        let left = titles(&[(1, "alpha"), (3, "gamma"), (4, "delta")]);
        assert_eq!(read_titles(&store, 5), left);

        let reopened = UnifiedDocumentStore::open(storage).unwrap();
        assert_eq!(read_titles(&reopened, 5), left);
        assert_eq!(reopened.next_doc_id(), 5);
    }

    /// A merge drops a dead doc id only at or below the rule's bound: one
    /// above may be in the store before lexical holds it.
    #[test]
    fn a_merge_keeps_the_doc_ids_above_the_droppable_bound() {
        let storage = memory_storage();
        let mut store = three_segments(storage.clone());
        // 3 is dead to the liveness but above the bound, so no segment is
        // rewritten alone and the three merge as one run.
        store.commit_with(Some(&dropping(&[3], 2))).unwrap();

        assert_eq!(segment_ids(&store), [3]);
        assert_eq!(
            read_titles(&store, 4),
            titles(&[(1, "alpha"), (2, "beta"), (3, "gamma")])
        );
    }

    /// A merge that drops every document keeps an empty segment while no
    /// other segment reaches its largest doc id, so a reopened store does
    /// not number new documents from below it.
    #[test]
    fn an_empty_result_that_ends_highest_stays() {
        let storage = memory_storage();
        let mut store = three_segments(storage.clone());
        store.commit_with(Some(&dropping(&[1, 2, 3], 3))).unwrap();

        // Each segment is rewritten alone, which reads less than the run of
        // three and costs as much (Issue #1820); of the three empty
        // results, the one ending highest stays.
        assert_eq!(store.segments().len(), 1);
        let empty = &store.segments()[0];
        assert_eq!(
            (empty.doc_count, empty.start_doc_id, empty.end_doc_id),
            (0, 3, 3)
        );
        assert!(read_titles(&store, 4).is_empty());

        let reopened = UnifiedDocumentStore::open(storage).unwrap();
        assert_eq!(reopened.next_doc_id(), 4);
        assert!(read_titles(&reopened, 4).is_empty());
    }

    /// A pin taken before a merge drops a document still reads it, and the
    /// merged segment's file stays until the pin drops.
    #[test]
    fn a_pin_reads_a_document_a_later_merge_dropped() {
        let storage = memory_storage();
        let mut store = three_segments(storage.clone());
        let pin = store.pin();
        store.put_document_with_id(4, doc("d", "delta"));
        store.commit_with(Some(&dropping(&[2], 4))).unwrap();

        assert!(store.get_document(2).unwrap().is_none());
        let found = pin.get_documents_batch(&HashSet::from([1, 2])).unwrap();
        assert_eq!(
            found.keys().copied().collect::<Vec<_>>(),
            [2],
            "1 is not removed"
        );
        assert_eq!(title_of(found.get(&2).cloned()).as_deref(), Some("beta"));
        assert!(storage.file_exists("doc_segment_000001.docs"));

        drop(pin);
        assert!(!storage.file_exists("doc_segment_000001.docs"));
    }

    /// A pin taken after a merge reaches nothing it removed.
    #[test]
    fn a_pin_taken_after_a_merge_keeps_nothing() {
        let storage = memory_storage();
        let mut store = three_segments(storage.clone());
        store.put_document_with_id(4, doc("d", "delta"));
        store.commit_with(Some(&dropping(&[2], 4))).unwrap();

        let pin = store.pin();
        assert!(
            pin.get_documents_batch(&HashSet::from([2]))
                .unwrap()
                .is_empty()
        );
        assert!(!storage.file_exists("doc_segment_000001.docs"));
    }

    /// After a merge whose sync failed, the merged segment's file stays
    /// until a publication is synced and the last pin that reaches it has
    /// dropped, in either order.
    #[test]
    fn a_failed_sync_keeps_dropped_inputs_until_a_synced_publication_and_the_last_pin() {
        let storage = FaultyStorage::new();
        let mut store = three_segments(storage.clone());
        let pin = store.pin();
        storage
            .fail_sync_after_rename
            .store(true, std::sync::atomic::Ordering::SeqCst);
        store.put_document_with_id(4, doc("d", "delta"));
        assert!(store.commit_with(Some(&dropping(&[2], 4))).is_err());
        storage.disarm();
        assert!(store.get_document(2).unwrap().is_none());

        drop(pin);
        assert!(
            storage.file_exists("doc_segment_000001.docs"),
            "a crash may bring back the manifest naming it"
        );

        let pin = store.pin();
        store.put_document_with_id(5, doc("e", "epsilon"));
        store.commit().unwrap();
        assert!(
            !storage.file_exists("doc_segment_000001.docs"),
            "no pin reaches it: the pin was taken after the merge"
        );
        drop(pin);

        // Again, with a pin taken before the merge kept past the synced
        // publication.
        let storage = FaultyStorage::new();
        let mut store = three_segments(storage.clone());
        let pin = store.pin();
        storage
            .fail_sync_after_rename
            .store(true, std::sync::atomic::Ordering::SeqCst);
        store.put_document_with_id(4, doc("d", "delta"));
        assert!(store.commit_with(Some(&dropping(&[2], 4))).is_err());
        storage.disarm();
        store.put_document_with_id(5, doc("e", "epsilon"));
        store.commit().unwrap();
        assert!(storage.file_exists("doc_segment_000001.docs"));
        assert_eq!(
            title_of(
                pin.get_documents_batch(&HashSet::from([2]))
                    .unwrap()
                    .remove(&2)
            )
            .as_deref(),
            Some("beta")
        );
        drop(pin);
        assert!(!storage.file_exists("doc_segment_000001.docs"));
    }

    /// A pin holding the first of many intervals drops them one at a time,
    /// not by a recursion as deep as the chain.
    #[test]
    fn a_long_chain_of_intervals_drops_without_overflowing_the_stack() {
        let first = Arc::new(Retirement::default());
        let mut last = Arc::clone(&first);
        for _ in 0..200_000 {
            let next = Arc::new(Retirement::default());
            last.next.set(Arc::clone(&next)).unwrap();
            last = next;
        }
        drop(last);
        drop(DocumentPin(first));
    }

    /// A segment `alone` allows is a run of its own, and a full run of the
    /// same cost and reads goes first.
    #[test]
    fn a_segment_alone_allows_is_a_run_of_its_own() {
        let policy = policy_of_three();
        let none = HashSet::new();
        let sizes = [10, 1, 10];
        assert_eq!(
            spans(policy.select(&sizes, &sizes, &[false; 3], &none, &[false, true, false])),
            [(1, 2)]
        );
        let sizes = [0, 0, 1];
        assert_eq!(
            spans(policy.select(&sizes, &sizes, &[false; 3], &none, &[false, false, true])),
            [(0, 3)],
            "the run of three costs and reads as much as the segment alone does"
        );
        let sizes = [1, 1];
        assert_eq!(
            spans(policy.select(&sizes, &sizes, &[true, false], &none, &[true, true])),
            [(1, 2)],
            "a blocked segment is not rewritten alone"
        );
        let capped = MergePolicy {
            max_inputs_per_commit: 2,
            ..policy
        };
        let sizes = [1, 2, 3];
        assert_eq!(
            spans(capped.select(&sizes, &sizes, &[false; 3], &none, &[true; 3])),
            [(0, 1), (1, 2)],
            "runs of one count against the inputs per commit"
        );
    }

    // ── The read budget (Issue #1820) ───────────────────────────────────

    /// `policy_of_three` with a read budget of `bytes`.
    fn budget_of(bytes: u64) -> MergePolicy {
        MergePolicy {
            max_read_bytes_per_commit: bytes,
            ..policy_of_three()
        }
    }

    /// The runs `policy` selects of segments weighed at `sizes`, reading
    /// `reads`, which `alone` lets be rewritten alone.
    fn select_reading(
        policy: &MergePolicy,
        sizes: &[u64],
        reads: &[u64],
        alone: &[bool],
    ) -> Vec<(usize, usize)> {
        spans(policy.select(
            sizes,
            reads,
            &vec![false; sizes.len()],
            &HashSet::new(),
            alone,
        ))
    }

    /// A commit takes no more merges once they have read the budget.
    #[test]
    fn a_commit_takes_no_more_merges_once_they_read_the_budget() {
        // Five segments that may be rewritten alone, each reading 10 bytes.
        assert_eq!(
            select_reading(&budget_of(25), &[1; 5], &[10; 5], &[true; 5]),
            [(0, 1), (1, 2), (2, 3)]
        );
        assert_eq!(
            select_reading(&budget_of(u64::MAX), &[1; 5], &[10; 5], &[true; 5]).len(),
            5
        );
    }

    /// A commit's first merge runs even when it reads more than the budget.
    #[test]
    fn a_commit_s_first_merge_runs_past_the_budget() {
        assert_eq!(
            select_reading(&budget_of(10), &[1, 1], &[100, 100], &[true, true]),
            [(0, 1)]
        );
    }

    /// Until the budget is reached, a merge reading more than what is left
    /// of it still runs, so cheaper merges cannot keep it out alone.
    #[test]
    fn a_merge_reading_past_what_is_left_of_the_budget_still_runs() {
        assert_eq!(
            select_reading(&budget_of(50), &[1, 5], &[1, 100], &[true, true]),
            [(0, 1), (1, 2)]
        );
    }

    /// Merges of segments of any sizes, which bound the segment count, run
    /// whatever the budget.
    #[test]
    fn merges_that_bound_the_segment_count_ignore_the_budget() {
        let policy = MergePolicy {
            max_segments: 10,
            ..budget_of(1)
        };
        // Each run of three leaves two fewer segments: five bring 20 to 10.
        assert_eq!(
            select_reading(&policy, &[1; 20], &[100; 20], &[false; 20]).len(),
            5
        );
    }

    /// On a tie, the run that reads less goes first, so a run of segments
    /// whose documents are all dead does not read all their files at once.
    #[test]
    fn on_a_tie_the_run_that_reads_less_goes_first() {
        assert_eq!(
            select_reading(&budget_of(u64::MAX), &[0; 3], &[100; 3], &[true; 3]),
            [(0, 1), (1, 2), (2, 3)]
        );
    }

    /// After a large deletion, the commits rewrite the dead segments a
    /// budget at a time, each reading at most the budget and one segment,
    /// and the store ends with the live documents alone.
    #[test]
    fn a_large_deletion_is_reclaimed_over_several_commits_within_the_budget() {
        for live_every in [Some(10u64), None] {
            let storage = memory_storage();
            let mut store = UnifiedDocumentStore::new(storage.clone());
            // Nine segments of ten documents, which no commit merges yet.
            store.set_merge_policy(MergePolicy {
                max_inputs_per_commit: 0,
                ..policy_of_three()
            });
            for segment in 0..9u64 {
                for k in 1..=10 {
                    let doc_id = segment * 10 + k;
                    let title = long(&format!("t{doc_id}"));
                    store.put_document_with_id(doc_id, doc(&format!("e{doc_id}"), &title));
                }
                store.commit().unwrap();
            }
            assert_eq!(store.segments().len(), 9);
            let segment_bytes = storage.file_size(&store.segments()[0].file_name()).unwrap();
            let budget = segment_bytes * 5 / 2;
            store.set_merge_policy(budget_of(budget));
            let dead: Vec<u64> = (1..=90)
                .filter(|doc_id| live_every.is_none_or(|every| doc_id % every != 0))
                .collect();
            let rule = dropping(&dead, 90);

            let mut reads = Vec::new();
            for _ in 0..20 {
                let before: HashMap<u32, u64> = store
                    .segments()
                    .iter()
                    .map(|segment| {
                        let size = storage.file_size(&segment.file_name()).unwrap();
                        (segment.id, size)
                    })
                    .collect();
                store.commit_with(Some(&rule)).unwrap();
                let listed: HashSet<u32> = store.segments().iter().map(|s| s.id).collect();
                let read: u64 = before
                    .iter()
                    .filter(|(id, _)| !listed.contains(id))
                    .map(|(_, size)| size)
                    .sum();
                if read == 0 {
                    break;
                }
                reads.push(read);
            }
            let case = format!("live every {live_every:?}: reads {reads:?}, budget {budget}");
            assert!(reads.len() >= 3, "{case}");
            assert!(
                reads.iter().all(|&read| read <= budget + segment_bytes),
                "{case}"
            );
            assert!(reads.iter().sum::<u64>() >= 9 * segment_bytes, "{case}");

            let live: BTreeMap<u64, String> = (1..=90)
                .filter(|doc_id| !dead.contains(doc_id))
                .map(|doc_id| (doc_id, long(&format!("t{doc_id}"))))
                .collect();
            let stored: usize = store.segments().iter().map(|s| s.doc_count).sum();
            assert_eq!(stored, live.len(), "{case}");
            assert_eq!(read_titles(&store, 91), live, "{case}");
            let reopened = UnifiedDocumentStore::open(storage).unwrap();
            assert_eq!(read_titles(&reopened, 91), live, "{case}");
            assert_eq!(reopened.next_doc_id(), 91, "{case}");
        }
    }

    /// A long title, so that the size of a segment's file is about its
    /// documents', not its header's and footer's.
    fn long(title: &str) -> String {
        format!("{title}{}", "-".repeat(200))
    }

    /// A segment's size counts only the share of its documents it may keep:
    /// a segment of 12 documents, 5 of them dead, merges with two of one
    /// document each, which its file size, 12 times theirs, would not.
    #[test]
    fn a_shrunken_segment_merges_with_smaller_ones() {
        let build = |storage: Arc<dyn Storage>| {
            let mut store = UnifiedDocumentStore::new(storage);
            store.set_merge_policy(policy_of_three());
            let big: Vec<(u64, String, String)> = (1..=12)
                .map(|id| (id, format!("e{id}"), long(&id.to_string())))
                .collect();
            for (doc_id, external_id, title) in &big {
                store.put_document_with_id(*doc_id, doc(external_id, title));
            }
            store.commit().unwrap();
            for doc_id in [13, 14] {
                store.put_document_with_id(doc_id, doc(&format!("e{doc_id}"), &long("small")));
                store.commit().unwrap();
            }
            assert_eq!(store.segments().len(), 3);
            store
        };

        let mut kept_whole = build(memory_storage());
        kept_whole.commit().unwrap();
        assert_eq!(kept_whole.segments().len(), 3, "file sizes 12 times apart");

        let mut shrunk = build(memory_storage());
        shrunk
            .commit_with(Some(&dropping(&[1, 2, 3, 4, 5], 14)))
            .unwrap();
        assert_eq!(shrunk.segments().len(), 1);
        assert_eq!(shrunk.segments()[0].doc_count, 7 + 2);
    }

    /// The live count `kept_estimate` gives a segment is never below what a
    /// merge keeps of it, so its dead count never exceeds what the merge
    /// drops, for random segments, deaths and bounds.
    #[test]
    fn the_estimate_never_keeps_fewer_than_a_merge_does() {
        // xorshift64, so the cases are the same on every run.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        for _ in 0..2000 {
            let ids: Vec<u64> = (1..=40).filter(|_| next(3) == 0).collect();
            let (Some(&start), Some(&end)) = (ids.first(), ids.last()) else {
                continue;
            };
            let dead: Vec<u64> = (1..=40).filter(|_| next(2) == 0).collect();
            let rule = dropping(&dead, next(45));
            let segment = DocumentSegment {
                id: 0,
                start_doc_id: start,
                end_doc_id: end,
                doc_count: ids.len(),
            };
            let kept = ids.iter().filter(|&&id| !rule.drops(id)).count() as u64;
            assert!(
                kept <= rule.kept_estimate(&segment),
                "{ids:?} dead {dead:?} through {}: keeps {kept}, estimated {}",
                rule.droppable_through,
                rule.kept_estimate(&segment)
            );
        }
    }

    // ── Leaving out dead pending documents (Issue #1822) ────────────────

    /// A store, with the default policy, holding `pending` as pending
    /// documents and no segment.
    fn pending_store(
        storage: Arc<dyn Storage>,
        pending: &[(u64, &str, &str)],
    ) -> UnifiedDocumentStore {
        let mut store = UnifiedDocumentStore::new(storage);
        for &(doc_id, external_id, title) in pending {
            store.put_document_with_id(doc_id, doc(external_id, title));
        }
        store
    }

    /// The store's only segment, as `(doc_count, start_doc_id, end_doc_id)`.
    fn only_segment(store: &UnifiedDocumentStore) -> (usize, u64, u64) {
        assert_eq!(store.segments().len(), 1, "{:?}", store.segments());
        let segment = &store.segments()[0];
        (segment.doc_count, segment.start_doc_id, segment.end_doc_id)
    }

    /// A segment written over an explicit range refuses a document outside
    /// it, which readers would later take for corruption.
    #[test]
    fn a_segment_refuses_a_document_outside_its_range() {
        let writer = DocumentSegmentWriter::new(memory_storage());
        let docs = HashMap::from([(5, doc("e", "epsilon"))]);
        for (start, end) in [(6, 9), (1, 4)] {
            let error = writer
                .write_segment_covering(0, &docs, start, end)
                .unwrap_err();
            assert!(error.to_string().contains("outside"), "{error}");
        }
        let segment = writer.write_segment_covering(0, &docs, 1, 9).unwrap();
        assert_eq!(
            (segment.doc_count, segment.start_doc_id, segment.end_doc_id),
            (1, 1, 9)
        );
    }

    /// A commit with a drop rule does not write the pending documents it
    /// drops, and its segment still covers them.
    #[test]
    fn a_commit_leaves_out_its_dead_pending_documents() {
        let storage = memory_storage();
        let mut store = pending_store(
            storage.clone(),
            &[(1, "a", "alpha"), (2, "b", "beta"), (3, "c", "gamma")],
        );
        store.commit_with(Some(&dropping(&[2], 3))).unwrap();

        assert_eq!(only_segment(&store), (2, 1, 3));
        assert!(!store.segments_hold(2));
        let left = titles(&[(1, "alpha"), (3, "gamma")]);
        assert_eq!(read_titles(&store, 4), left);

        let reopened = UnifiedDocumentStore::open(storage).unwrap();
        assert_eq!(read_titles(&reopened, 4), left);
        assert_eq!(reopened.next_doc_id(), 4);
    }

    /// A commit writes a dead pending document above the rule's bound: it
    /// may be in the store before lexical holds it.
    #[test]
    fn a_commit_keeps_the_pending_documents_above_the_droppable_bound() {
        let mut store = pending_store(
            memory_storage(),
            &[(1, "a", "alpha"), (2, "b", "beta"), (3, "c", "gamma")],
        );
        store.commit_with(Some(&dropping(&[2, 3], 2))).unwrap();

        assert_eq!(only_segment(&store), (2, 1, 3));
        assert!(store.segments_hold(3));
        assert!(!store.segments_hold(2));
    }

    /// Leaving out the largest pending doc id keeps it in the segment's
    /// range, so a reopened store numbers new documents above it.
    #[test]
    fn leaving_out_the_largest_pending_document_keeps_the_range() {
        let storage = memory_storage();
        let mut store = pending_store(storage.clone(), &[(1, "a", "alpha"), (2, "b", "beta")]);
        store.commit_with(Some(&dropping(&[2], 2))).unwrap();

        assert_eq!(only_segment(&store), (1, 1, 2));
        let reopened = UnifiedDocumentStore::open(storage).unwrap();
        assert_eq!(reopened.next_doc_id(), 3);
        assert_eq!(read_titles(&reopened, 3), titles(&[(1, "alpha")]));
    }

    /// A commit whose pending documents are all dead writes an empty
    /// segment over their ids, also as a new store's first segment, so a
    /// reopened store numbers new documents above them.
    #[test]
    fn an_all_dead_commit_writes_an_empty_segment_over_their_ids() {
        for committed_first in [true, false] {
            let storage = memory_storage();
            let mut store = UnifiedDocumentStore::new(storage.clone());
            let mut expected = BTreeMap::new();
            if committed_first {
                store.put_document_with_id(1, doc("a", "alpha"));
                store.commit().unwrap();
                expected = titles(&[(1, "alpha")]);
            }
            store.put_document_with_id(2, doc("b", "beta"));
            store.put_document_with_id(3, doc("c", "gamma"));
            store.commit_with(Some(&dropping(&[2, 3], 3))).unwrap();

            let empty = store.segments().last().unwrap();
            assert_eq!(
                (empty.doc_count, empty.start_doc_id, empty.end_doc_id),
                (0, 2, 3),
                "committed first: {committed_first}"
            );
            assert_eq!(read_titles(&store, 4), expected);

            let reopened = UnifiedDocumentStore::open(storage).unwrap();
            assert_eq!(
                reopened.next_doc_id(),
                4,
                "committed first: {committed_first}"
            );
            assert_eq!(read_titles(&reopened, 4), expected);
        }
    }

    /// When every pending document is dead and a listed segment already
    /// reaches the largest of them, as after a WAL replay stores a document
    /// again, the commit writes no segment.
    #[test]
    fn an_all_dead_commit_below_a_listed_segment_s_end_writes_nothing() {
        let storage = memory_storage();
        let mut store = pending_store(
            storage.clone(),
            &[
                (1, "a", "alpha"),
                (2, "b", "beta"),
                (3, "c", "gamma"),
                (4, "d", "delta"),
                (5, "e", "epsilon"),
            ],
        );
        store.commit().unwrap();
        store.put_document_with_id(3, doc("c", "gamma"));
        store.commit_with(Some(&dropping(&[3], 5))).unwrap();

        assert_eq!(segment_ids(&store), [0]);
        assert!(!storage.file_exists("doc_segment_000001.docs"));
        let reopened = UnifiedDocumentStore::open(storage).unwrap();
        assert_eq!(reopened.next_doc_id(), 6);
    }

    /// A pin taken before a commit leaves out a pending document still
    /// reads it, also when the commit removes no segment; a pin taken after
    /// does not.
    #[test]
    fn a_pin_reads_a_pending_document_a_later_commit_left_out() {
        let mut store = pending_store(memory_storage(), &[(1, "a", "alpha"), (2, "b", "beta")]);
        let pin = store.pin();
        store.commit_with(Some(&dropping(&[2], 2))).unwrap();

        assert!(store.get_document(2).unwrap().is_none());
        let found = pin.get_documents_batch(&HashSet::from([1, 2])).unwrap();
        assert_eq!(
            found.keys().copied().collect::<Vec<_>>(),
            [2],
            "1 is in the store"
        );
        assert_eq!(title_of(found.get(&2).cloned()).as_deref(), Some("beta"));

        let after = store.pin();
        assert!(
            after
                .get_documents_batch(&HashSet::from([2]))
                .unwrap()
                .is_empty()
        );
    }

    /// When one publication removes a segment holding a doc id and leaves
    /// out a pending copy of it, a pin taken before reads the pending copy,
    /// as the store did.
    #[test]
    fn a_pin_reads_a_left_out_copy_over_a_removed_segment_s() {
        let mut store = three_segments(memory_storage());
        // A WAL replay stores 2 again.
        store.put_document_with_id(2, doc("b", "beta again"));
        let pin = store.pin();
        store.commit_with(Some(&dropping(&[2], 3))).unwrap();
        assert!(
            !store.segments_hold(2),
            "the segment holding 2 was merged away"
        );

        let found = pin.get_documents_batch(&HashSet::from([2])).unwrap();
        assert_eq!(
            title_of(found.get(&2).cloned()).as_deref(),
            Some("beta again")
        );
    }

    /// When the new segment cannot be written, every pending document stays
    /// pending, the dead ones included, and a later commit writes them.
    #[test]
    fn a_failed_segment_write_keeps_the_left_out_documents_pending() {
        for all_dead in [false, true] {
            let storage = FaultyStorage::new();
            let mut store = pending_store(storage.clone(), &[(1, "a", "alpha"), (2, "b", "beta")]);
            FaultyStorage::set(&storage.fail_create, |name| {
                name.starts_with("doc_segment_")
            });
            let dead: &[u64] = if all_dead { &[1, 2] } else { &[2] };
            assert!(store.commit_with(Some(&dropping(dead, 2))).is_err());
            assert_eq!(
                read_titles(&store, 3),
                titles(&[(1, "alpha"), (2, "beta")]),
                "all dead: {all_dead}"
            );

            storage.disarm();
            store.commit().unwrap();
            assert!(store.segments_hold(1) && store.segments_hold(2));
        }
    }

    /// When the manifest cannot be written, the left-out documents are
    /// pending again; the next commit leaves them out again, and a pin
    /// taken before both still reads them.
    #[test]
    fn a_failed_manifest_keeps_the_left_out_documents_pending() {
        let storage = FaultyStorage::new();
        let mut store = pending_store(storage.clone(), &[(1, "a", "alpha")]);
        store.commit().unwrap();
        store.put_document_with_id(2, doc("b", "beta"));
        store.put_document_with_id(3, doc("c", "gamma"));
        let pin = store.pin();
        FaultyStorage::set(&storage.fail_create, |name| name == "segments.json.tmp");

        assert!(store.commit_with(Some(&dropping(&[3], 3))).is_err());
        assert_eq!(
            title_of(store.get_document(3).unwrap()).as_deref(),
            Some("gamma")
        );

        storage.disarm();
        store.commit_with(Some(&dropping(&[3], 3))).unwrap();
        assert!(store.get_document(3).unwrap().is_none());
        let found = pin.get_documents_batch(&HashSet::from([3])).unwrap();
        assert_eq!(title_of(found.get(&3).cloned()).as_deref(), Some("gamma"));

        let reopened = UnifiedDocumentStore::open(storage.clone()).unwrap();
        assert_eq!(
            read_titles(&reopened, 4),
            titles(&[(1, "alpha"), (2, "beta")])
        );
        assert_eq!(reopened.next_doc_id(), 4);
    }

    /// When only the sync after the manifest's rename fails, the commit is
    /// published: the store no longer holds the left-out documents, and a
    /// pin taken before still reads them.
    #[test]
    fn a_failed_manifest_sync_still_leaves_out_the_dead_pending_documents() {
        let storage = FaultyStorage::new();
        let mut store = pending_store(storage.clone(), &[(1, "a", "alpha")]);
        store.commit().unwrap();
        store.put_document_with_id(2, doc("b", "beta"));
        let pin = store.pin();
        storage
            .fail_sync_after_rename
            .store(true, std::sync::atomic::Ordering::SeqCst);

        assert!(store.commit_with(Some(&dropping(&[2], 2))).is_err());
        storage.disarm();
        assert!(store.get_document(2).unwrap().is_none());
        let found = pin.get_documents_batch(&HashSet::from([2])).unwrap();
        assert_eq!(title_of(found.get(&2).cloned()).as_deref(), Some("beta"));

        let reopened = UnifiedDocumentStore::open(storage.clone()).unwrap();
        assert_eq!(reopened.next_doc_id(), 3);
    }

    // ── Writing the pending documents once they are full (Issue #630) ───

    /// A store over `storage` that writes its pending documents once they
    /// are as large as `full` documents titled `title 1`.
    fn bounded_store(
        storage: Arc<dyn Storage>,
        full: usize,
    ) -> parking_lot::RwLock<UnifiedDocumentStore> {
        let mut store = UnifiedDocumentStore::new(storage);
        store.set_max_pending_bytes(full * PendingDocuments::size_of(&doc("1", "title 1")));
        parking_lot::RwLock::new(store)
    }

    /// Puts documents `title 1` to `title 9` of the ids in `doc_ids` as the
    /// engine does.
    fn put_all(
        store: &parking_lot::RwLock<UnifiedDocumentStore>,
        doc_ids: std::ops::RangeInclusive<u64>,
    ) -> Result<()> {
        for doc_id in doc_ids {
            UnifiedDocumentStore::flush_if_full(store)?;
            let document = doc(&doc_id.to_string(), &format!("title {doc_id}"));
            store.write().put_document_with_id(doc_id, document);
        }
        Ok(())
    }

    fn numbered_titles(doc_ids: std::ops::RangeInclusive<u64>) -> BTreeMap<u64, String> {
        doc_ids.map(|id| (id, format!("title {id}"))).collect()
    }

    /// The segment files in `storage`.
    fn segment_files(storage: &dyn Storage) -> Vec<String> {
        let mut files = storage.list_files().unwrap();
        files.retain(|name| segment_id_of(name).is_some());
        files.sort();
        files
    }

    /// The pending documents are written as a segment before a document that
    /// finds them full, and stay readable. The next commit publishes the
    /// segments along with its own.
    #[test]
    fn full_pending_documents_are_written_before_the_next_one() {
        let storage = memory_storage();
        let store = bounded_store(storage.clone(), 2);
        put_all(&store, 1..=2).unwrap();
        assert!(store.read().segments().is_empty(), "full, but not written");
        put_all(&store, 3..=5).unwrap();

        let mut store = store.into_inner();
        let ranges = |store: &UnifiedDocumentStore| -> Vec<(u64, u64)> {
            let segments = store.segments().iter();
            segments.map(|s| (s.start_doc_id, s.end_doc_id)).collect()
        };
        assert_eq!(ranges(&store), [(1, 2), (3, 4)]);
        assert_eq!(store.pending.docs.len(), 1);
        assert_eq!(read_titles(&store, 6), numbered_titles(1..=5));
        assert_eq!(store.find_by_external_id("2").unwrap(), Some(2));

        store.commit().unwrap();
        assert_eq!(ranges(&store), [(1, 2), (3, 4), (5, 5)]);
        let reopened = UnifiedDocumentStore::open(storage).unwrap();
        assert_eq!(ranges(&reopened), [(1, 2), (3, 4), (5, 5)]);
        assert_eq!(read_titles(&reopened, 6), numbered_titles(1..=5));
        assert_eq!(reopened.next_doc_id(), 6);
    }

    /// Without a commit, an opened store holds none of the segments written
    /// since the last one, and deletes their files: the WAL holds their
    /// documents, which a replay stores again.
    #[test]
    fn an_open_deletes_the_segments_no_commit_published() {
        let storage = memory_storage();
        let store = bounded_store(storage.clone(), 2);
        put_all(&store, 1..=1).unwrap();
        store.write().commit().unwrap();
        put_all(&store, 2..=6).unwrap();
        assert_eq!(segment_files(&*storage).len(), 3);
        drop(store);

        let reopened = UnifiedDocumentStore::open(storage.clone()).unwrap();
        assert_eq!(segment_files(&*storage).len(), 1);
        assert_eq!(read_titles(&reopened, 6), numbered_titles(1..=1));
        assert_eq!(reopened.next_doc_id(), 2);

        let store = parking_lot::RwLock::new(reopened);
        put_all(&store, 2..=6).unwrap();
        store.write().commit().unwrap();
        let reopened = UnifiedDocumentStore::open(storage).unwrap();
        assert_eq!(read_titles(&reopened, 7), numbered_titles(1..=6));
    }

    /// When the segment cannot be written, the documents stay pending, no
    /// partly written file stays, and the next call writes them.
    #[test]
    fn full_pending_documents_that_cannot_be_written_stay_pending() {
        let storage = FaultyStorage::new();
        let store = bounded_store(storage.clone(), 2);
        put_all(&store, 1..=2).unwrap();
        for output in [false, true] {
            let rule = if output {
                &storage.fail_output_sync
            } else {
                &storage.fail_create
            };
            FaultyStorage::set(rule, |name| name.starts_with("doc_segment_"));
            assert!(put_all(&store, 3..=3).is_err());
            assert!(store.read().segments().is_empty());
            assert!(segment_files(&*storage).is_empty());
            assert_eq!(read_titles(&store.read(), 4), numbered_titles(1..=2));
            storage.disarm();
        }

        put_all(&store, 3..=3).unwrap();
        assert_eq!(store.read().segments().len(), 1);
        store.write().commit().unwrap();
        let reopened = UnifiedDocumentStore::open(storage).unwrap();
        assert_eq!(read_titles(&reopened, 4), numbered_titles(1..=3));
    }

    /// The segments written since the last commit stay in the store when a
    /// commit cannot publish the manifest, and the next commit publishes
    /// each of them once.
    #[test]
    fn a_commit_publishes_the_written_segments_after_a_failed_one() {
        let storage = FaultyStorage::new();
        let store = bounded_store(storage.clone(), 1);
        put_all(&store, 1..=3).unwrap();
        FaultyStorage::set(&storage.fail_create, |name| name == "segments.json.tmp");
        assert!(store.write().commit().is_err());
        storage.disarm();
        put_all(&store, 4..=4).unwrap();
        store.write().commit().unwrap();

        let reopened = UnifiedDocumentStore::open(storage).unwrap();
        assert_eq!(segment_ids(&reopened), [0, 1, 2, 3]);
        assert_eq!(read_titles(&reopened, 5), numbered_titles(1..=4));
    }

    /// A commit merges the segments written since the last one, which the
    /// manifest never named, and drops the dead documents they hold.
    #[test]
    fn a_commit_merges_the_segments_written_since_the_last_one() {
        // Without a dead document, the three merge into one. A segment whose
        // documents are all dead goes instead, as its own cheapest merge.
        for (dead, segments) in [(&[][..], &[3, 4][..]), (&[2], &[0, 2, 4])] {
            let storage = memory_storage();
            let store = bounded_store(storage.clone(), 1);
            store.write().set_merge_policy(policy_of_three());
            put_all(&store, 1..=4).unwrap();
            let mut store = store.into_inner();
            assert_eq!(segment_ids(&store), [0, 1, 2]);

            store.commit_with(Some(&dropping(dead, 4))).unwrap();
            assert_eq!(segment_ids(&store), segments);
            let mut left = numbered_titles(1..=4);
            left.retain(|doc_id, _| !dead.contains(doc_id));
            assert_eq!(read_titles(&store, 5), left);
            assert_eq!(segment_files(&*storage).len(), segments.len());
            let reopened = UnifiedDocumentStore::open(storage).unwrap();
            assert_eq!(read_titles(&reopened, 5), left);
        }
    }

    /// The size of the pending documents counts each document once, also
    /// after one is replaced and after a failed commit put them back.
    #[test]
    fn the_size_of_the_pending_documents_follows_them() {
        let storage = FaultyStorage::new();
        let mut store = pending_store(storage.clone(), &[(1, "a", "alpha"), (2, "b", "beta")]);
        let expected = |store: &UnifiedDocumentStore| -> usize {
            let docs = store.pending.docs.values();
            docs.map(PendingDocuments::size_of).sum()
        };
        let small = store.pending.bytes;
        assert_eq!(small, expected(&store));

        store.put_document_with_id(1, doc("a", &long("alpha")));
        assert_eq!(store.pending.bytes, expected(&store));
        assert!(store.pending.bytes >= small + long("alpha").len() - "alpha".len());
        store.put_document_with_id(1, doc("a", "alpha"));
        assert_eq!(store.pending.bytes, small);

        for failing in ["doc_segment_000000.docs", "segments.json.tmp"] {
            FaultyStorage::set(&storage.fail_create, move |name| name == failing);
            assert!(store.commit_with(Some(&dropping(&[2], 2))).is_err());
            assert!(!store.pending.docs.is_empty(), "{failing}");
            assert_eq!(store.pending.bytes, expected(&store), "{failing}");
        }
        storage.disarm();
        store.commit().unwrap();
        assert_eq!(store.pending.bytes, 0);
    }

    /// A read does not wait for the segment being written, and finds its
    /// documents; a write to the store waits.
    #[test]
    fn reads_go_on_while_full_pending_documents_are_written() {
        const LIMIT: std::time::Duration = std::time::Duration::from_secs(30);
        let storage = FaultyStorage::new();
        let store = &bounded_store(storage.clone(), 2);
        put_all(store, 1..=2).unwrap();
        let (entered, writing) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel::<()>();
        FaultyStorage::set(&storage.fail_create, move |name| {
            if name.starts_with("doc_segment_") {
                entered.send(()).unwrap();
                // Dropping `release` lets the write go on as well.
                let _ = released.recv_timeout(LIMIT);
            }
            false
        });

        std::thread::scope(|scope| {
            let release = release;
            let write = scope.spawn(|| UnifiedDocumentStore::flush_if_full(store));
            writing.recv_timeout(LIMIT).expect("the write must begin");
            let reading = store
                .try_read_for(LIMIT / 10)
                .expect("a read must not wait");
            assert_eq!(read_titles(&reading, 3), numbered_titles(1..=2));
            drop(reading);
            assert!(store.try_write().is_none(), "the store must not change");

            drop(release);
            write.join().unwrap().unwrap();
        });
        assert_eq!(store.read().segments().len(), 1);
        assert_eq!(read_titles(&store.read(), 3), numbered_titles(1..=2));
    }
}
