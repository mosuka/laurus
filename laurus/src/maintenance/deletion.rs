//! Document deletion and compaction system.
//!
//! This module provides efficient document deletion using set-based
//! logical deletion and periodic compaction for space reclamation.

use std::ops::RangeInclusive;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use ahash::AHashMap;
use roaring::RoaringTreemap;
use serde::{Deserialize, Serialize};

use super::deleted_bits::DeletedBits;
use crate::error::{LaurusError, Result};
use crate::storage::structured::{FOOTER_MAGIC, StructReader, StructWriter};
use crate::storage::{Storage, StorageInput, StorageOutput};

/// Configuration for deletion management.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeletionConfig {
    /// Compaction threshold (deletion ratio 0.0-1.0).
    pub compaction_threshold: f64,

    /// Enable automatic compaction.
    pub auto_compaction: bool,

    /// Enable deletion log for recovery.
    pub enable_deletion_log: bool,
}

impl Default for DeletionConfig {
    fn default() -> Self {
        DeletionConfig {
            compaction_threshold: 0.3,
            auto_compaction: true,
            enable_deletion_log: true,
        }
    }
}

/// The deleted documents of a segment, or of all segments of a vector field.
#[derive(Debug)]
pub struct DeletionBitmap {
    /// Segment ID this bitmap belongs to.
    pub segment_id: String,

    /// Set of deleted document IDs, stored as a Roaring bitmap (Issue #684).
    ///
    /// `RoaringTreemap` (u64) is far more compact than the previous
    /// `AHashSet<u64>` for the dense deletion sets that accumulate over a
    /// segment's life. It is what is stored, listed and compared, while
    /// [`Self::is_deleted`] reads `bits`.
    ///
    /// Only [`Self::delete_document`] and [`Self::undelete_document`] may
    /// change it, since they change `bits` and `deleted_count` with it.
    pub deleted_docs: RwLock<RoaringTreemap>,

    /// The ids of `deleted_docs` once more, as bits that are read without a
    /// lock (Issue #2137). Changed only under the write lock of
    /// `deleted_docs`.
    bits: DeletedBits,

    /// Total number of documents in the segment.
    pub total_docs: AtomicU64,

    /// Minimum document ID in this segment.
    pub min_doc_id: u64,

    /// Maximum document ID in this segment.
    pub max_doc_id: u64,

    /// Number of deleted documents.
    pub deleted_count: AtomicU64,

    /// Timestamp of last modification.
    pub last_modified: AtomicU64,

    /// Version number for consistency.
    pub version: AtomicU64,
}

/// What a [`DeletionBitmap`] is made of.
struct BitmapParts {
    segment_id: String,
    deleted_docs: RoaringTreemap,
    total_docs: u64,
    min_doc_id: u64,
    max_doc_id: u64,
    last_modified: u64,
    version: u64,
}

impl From<BitmapParts> for DeletionBitmap {
    /// Counts the deleted documents, and makes their bits, from the set.
    fn from(parts: BitmapParts) -> Self {
        DeletionBitmap {
            segment_id: parts.segment_id,
            bits: DeletedBits::from(&parts.deleted_docs),
            deleted_count: AtomicU64::new(parts.deleted_docs.len()),
            deleted_docs: RwLock::new(parts.deleted_docs),
            total_docs: AtomicU64::new(parts.total_docs),
            min_doc_id: parts.min_doc_id,
            max_doc_id: parts.max_doc_id,
            last_modified: AtomicU64::new(parts.last_modified),
            version: AtomicU64::new(parts.version),
        }
    }
}

impl DeletionBitmap {
    /// Create a new deletion bitmap for a segment.
    pub fn new(segment_id: String, min_doc_id: u64, max_doc_id: u64) -> Self {
        let total_docs = if max_doc_id >= min_doc_id {
            max_doc_id - min_doc_id + 1
        } else {
            0
        };
        DeletionBitmap::from(BitmapParts {
            segment_id,
            deleted_docs: RoaringTreemap::new(),
            total_docs,
            min_doc_id,
            max_doc_id,
            last_modified: crate::util::time::now_secs(),
            version: 1,
        })
    }

    /// Mark a document as deleted.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - The document ID to mark as deleted. Must be within the
    ///   `[min_doc_id, max_doc_id]` range of this segment.
    ///
    /// # Returns
    ///
    /// Returns `Ok(true)` if the document was newly deleted, or `Ok(false)` if
    /// it was already marked as deleted (idempotent). Returns `Err` if the
    /// document ID is outside this segment's range.
    pub fn delete_document(&self, doc_id: u64) -> Result<bool> {
        // Range check
        if doc_id < self.min_doc_id || doc_id > self.max_doc_id {
            return Err(LaurusError::index(format!(
                "Document ID {doc_id} is out of range [{}, {}] for segment {}",
                self.min_doc_id, self.max_doc_id, self.segment_id
            )));
        }

        let mut docs = self.deleted_docs.write().unwrap();
        // `RoaringTreemap::insert` returns `true` when the id was newly added.
        let newly_deleted = docs.insert(doc_id);
        if newly_deleted {
            self.bits.set(doc_id, true);
            self.deleted_count.fetch_add(1, Ordering::SeqCst);
            self.last_modified
                .store(crate::util::time::now_secs(), Ordering::SeqCst);
            self.version.fetch_add(1, Ordering::SeqCst);
        }

        Ok(newly_deleted)
    }

    /// Clear a document's deletion mark (Issue #880).
    ///
    /// Used by the segmented vector path's same-id upsert dance: the
    /// delete-first step marks the id so sealed-segment copies stop matching,
    /// and the following re-add clears the mark so the *new* copy is not
    /// shadowed by its own delete once flushed. The revived old copies are
    /// masked by newest-generation-wins deduplication at search and removed
    /// physically at merge.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - The document ID to unmark. Must be within the
    ///   `[min_doc_id, max_doc_id]` range of this segment.
    ///
    /// # Returns
    ///
    /// Returns `Ok(true)` if the document had been marked deleted, or
    /// `Ok(false)` if it was not marked (idempotent). Returns `Err` if the
    /// document ID is outside this segment's range.
    pub fn undelete_document(&self, doc_id: u64) -> Result<bool> {
        // Range check
        if doc_id < self.min_doc_id || doc_id > self.max_doc_id {
            return Err(LaurusError::index(format!(
                "Document ID {doc_id} is out of range [{}, {}] for segment {}",
                self.min_doc_id, self.max_doc_id, self.segment_id
            )));
        }

        let mut docs = self.deleted_docs.write().unwrap();
        // `RoaringTreemap::remove` returns `true` when the id was present.
        let was_deleted = docs.remove(doc_id);
        if was_deleted {
            self.bits.set(doc_id, false);
            self.deleted_count.fetch_sub(1, Ordering::SeqCst);
            self.last_modified
                .store(crate::util::time::now_secs(), Ordering::SeqCst);
            self.version.fetch_add(1, Ordering::SeqCst);
        }

        Ok(was_deleted)
    }

    /// A copy of this bitmap as it is now (Issue #1518).
    ///
    /// Later changes to either bitmap do not reach the other. A merge filters
    /// with such a copy, so the documents it drops are exactly the ones the
    /// copy marks, whatever is deleted while it runs.
    pub fn snapshot(&self) -> Self {
        let parts = {
            let docs = self.deleted_docs.read().unwrap();
            BitmapParts {
                segment_id: self.segment_id.clone(),
                deleted_docs: docs.clone(),
                total_docs: self.total_docs.load(Ordering::SeqCst),
                min_doc_id: self.min_doc_id,
                max_doc_id: self.max_doc_id,
                last_modified: self.last_modified.load(Ordering::SeqCst),
                version: self.version.load(Ordering::SeqCst),
            }
        };
        // Makes the bits without holding the lock.
        parts.into()
    }

    /// A new bitmap that marks what this one marks and `other` does not
    /// (Issue #1518).
    pub fn difference(&self, other: &DeletionBitmap) -> Self {
        // One lock at a time, so `other` may be `self`.
        let mut docs = self.deleted_docs.read().unwrap().clone();
        docs -= &*other.deleted_docs.read().unwrap();
        DeletionBitmap::from(BitmapParts {
            segment_id: self.segment_id.clone(),
            deleted_docs: docs,
            total_docs: self.total_docs.load(Ordering::SeqCst),
            min_doc_id: self.min_doc_id,
            max_doc_id: self.max_doc_id,
            last_modified: crate::util::time::now_secs(),
            version: self.version.load(Ordering::SeqCst) + 1,
        })
    }

    /// Resize the bitmap to accommodate more documents.
    pub fn resize(&self, new_size: u64) {
        self.total_docs.store(new_size, Ordering::SeqCst);
    }

    /// Check if a document is deleted.
    ///
    /// Takes no lock, and writes nothing that other threads read, so a search
    /// may ask it about each document it looks at (Issue #2137). Only ids that
    /// are far greater than the number of documents, or spread very far, can
    /// be without a bit, and take the lock of the set. Sees every change that
    /// ended before the call.
    #[inline]
    pub fn is_deleted(&self, doc_id: u64) -> bool {
        match self.bits.get(doc_id) {
            Some(deleted) => deleted,
            None => self.is_deleted_in_set(doc_id),
        }
    }

    /// [`Self::is_deleted`] for an id without a bit. Kept out of line, as it
    /// bloats the callers that check each document.
    #[cold]
    #[inline(never)]
    fn is_deleted_in_set(&self, doc_id: u64) -> bool {
        self.deleted_docs.read().unwrap().contains(doc_id)
    }

    /// Whether any document is deleted.
    ///
    /// A search asks this once, and skips [`Self::is_deleted`] for each
    /// document where nothing is deleted.
    pub fn has_deletions(&self) -> bool {
        self.deleted_count.load(Ordering::Relaxed) > 0
    }

    /// How many ids in `ids` are deleted, unless the set is being changed: a
    /// search asks this to choose its way (Issue #2138), and does not wait for
    /// a change (Issue #2137).
    pub(crate) fn deleted_in(&self, ids: RangeInclusive<u64>) -> Option<u64> {
        if !self.has_deletions() {
            return Some(0);
        }
        let deleted = self.deleted_docs.try_read().ok()?;
        Some(deleted.range_cardinality(ids))
    }

    /// Get deletion ratio (0.0 to 1.0).
    pub fn deletion_ratio(&self) -> f64 {
        if self.total_docs.load(Ordering::SeqCst) == 0 {
            0.0
        } else {
            self.deleted_count.load(Ordering::SeqCst) as f64
                / self.total_docs.load(Ordering::SeqCst) as f64
        }
    }

    /// Get number of live (non-deleted) documents, assuming the segment
    /// holds every id of its range.
    ///
    /// `total_docs` is the range width, so this over-counts a segment whose
    /// ids have gaps; `SegmentReader::doc_count` computes the live count from
    /// the documents the segment holds instead (Issue #1211).
    pub fn live_count(&self) -> u64 {
        self.total_docs.load(Ordering::SeqCst) - self.deleted_count.load(Ordering::SeqCst)
    }

    /// Check if compaction is needed.
    pub fn needs_compaction(&self, threshold: f64) -> bool {
        self.deletion_ratio() > threshold
    }

    /// Get all deleted document IDs, in ascending order.
    pub fn get_deleted_docs(&self) -> Vec<u64> {
        let docs = self.deleted_docs.read().unwrap();
        docs.iter().collect()
    }

    /// Get an approximate memory usage of this deletion tracker in bytes.
    ///
    /// The estimate includes the struct itself, the segment ID string buffer,
    /// the bits of the deleted documents, and the Roaring bitmap's serialized
    /// size (Issue #684) as a proxy for its in-memory footprint — far more
    /// accurate, and far smaller for dense deletion sets, than the previous
    /// `AHashSet::capacity()` heuristic.
    pub fn memory_usage(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.deleted_docs.read().unwrap().serialized_size()
            + self.bits.heap_bytes()
            + self.segment_id.capacity()
    }

    /// Write bitmap to storage.
    ///
    /// Writes the v4 format (Issue #684): the metadata header is unchanged from
    /// v3, but the deleted-id set is a `RoaringTreemap::serialize_into` payload
    /// rather than a raw `u64` list — orders of magnitude smaller for dense
    /// deletion sets. v1/v2/v3 remain readable (see [`Self::read_from_storage`]).
    ///
    /// The set stays locked meanwhile, so the count, the version and the set
    /// that are stored belong together (Issue #2137).
    pub fn write_to_storage<W: StorageOutput>(&self, writer: &mut StructWriter<W>) -> Result<()> {
        let docs = self.deleted_docs.read().unwrap();

        // Write header
        writer.write_u32(0x44454C42)?; // "DELB" - Deletion Bitmap
        writer.write_u32(4)?; // Version 4 (Roaring bitmap with min/max doc_id)

        // Write metadata
        writer.write_string(&self.segment_id)?;
        writer.write_u64(self.total_docs.load(Ordering::SeqCst))?;
        writer.write_u64(docs.len())?;
        writer.write_u64(self.last_modified.load(Ordering::SeqCst))?;
        writer.write_u64(self.version.load(Ordering::SeqCst))?;
        writer.write_u64(self.min_doc_id)?;
        writer.write_u64(self.max_doc_id)?;

        // Write the deleted-id set as a Roaring payload (length-prefixed bytes).
        let mut payload = Vec::with_capacity(docs.serialized_size());
        docs.serialize_into(&mut payload)
            .map_err(|e| LaurusError::index(format!("Failed to serialize deletion bitmap: {e}")))?;
        writer.write_bytes(&payload)?;

        Ok(())
    }

    /// Read bitmap from storage, and check the file's checksum (Issue #1214).
    ///
    /// The deleted documents are counted from the set. The count in the file
    /// is not used, as an earlier version could store one that missed a
    /// document (Issue #2137).
    ///
    /// # Errors
    ///
    /// Returns an error if the file is not a deletion bitmap, has an
    /// unsupported version, does not decode, or fails its checksum.
    pub fn read_from_storage<R: StorageInput>(reader: &mut StructReader<R>) -> Result<Self> {
        Ok(Self::read_parts(reader)?.into())
    }

    /// Read only the set of deleted documents from storage, for a caller that
    /// needs nothing else. Skips what [`Self::read_from_storage`] makes from
    /// it.
    ///
    /// # Errors
    ///
    /// Returns an error where [`Self::read_from_storage`] does.
    pub fn read_deleted_docs<R: StorageInput>(
        reader: &mut StructReader<R>,
    ) -> Result<RoaringTreemap> {
        Ok(Self::read_parts(reader)?.deleted_docs)
    }

    /// Read what a file holds, and check its checksum.
    fn read_parts<R: StorageInput>(reader: &mut StructReader<R>) -> Result<BitmapParts> {
        let parts = Self::read_fields(reader)?;
        reader.expect_checksum("deletion bitmap")?;
        Ok(parts)
    }

    /// Parse every version's fields; each one reads to the end of the payload.
    fn read_fields<R: StorageInput>(reader: &mut StructReader<R>) -> Result<BitmapParts> {
        // Read header
        let magic = reader.read_u32()?;
        if magic != 0x44454C42 {
            return Err(LaurusError::index("Invalid deletion bitmap format"));
        }

        let version = reader.read_u32()?;
        if version == 1 {
            // Legacy BitVec format
            let segment_id = reader.read_string()?;
            let total_docs = reader.read_u64()?;
            let _deleted_count = reader.read_u64()?;
            let last_modified = reader.read_u64()?;
            let bitmap_version = reader.read_u64()?;

            let _bitmap_size = reader.read_varint()? as usize;
            let bitmap_bytes = reader.read_bytes()?;
            let bitvec = bit_vec::BitVec::from_bytes(&bitmap_bytes);

            let mut deleted_docs = RoaringTreemap::new();
            let mut min_doc_id = u64::MAX;
            let mut max_doc_id = 0;
            for (idx, bit) in bitvec.iter().enumerate() {
                if bit {
                    let doc_id = idx as u64;
                    deleted_docs.insert(doc_id);
                    min_doc_id = min_doc_id.min(doc_id);
                    max_doc_id = max_doc_id.max(doc_id);
                }
            }
            // If no docs were deleted, min/max might be default values,
            // but total_docs should give a hint for the range.
            // For version 1, we don't have explicit min/max, so we infer.
            // If total_docs is 0, min/max can be 0. Otherwise, assume 0 to total_docs-1.
            if total_docs > 0 && deleted_docs.is_empty() {
                min_doc_id = 0;
                max_doc_id = total_docs - 1;
            } else if total_docs == 0 {
                min_doc_id = 0;
                max_doc_id = 0;
            }

            Ok(BitmapParts {
                segment_id,
                deleted_docs,
                total_docs,
                min_doc_id,
                max_doc_id,
                last_modified,
                version: bitmap_version,
            })
        } else if version == 2 {
            // New HashSet format
            let segment_id = reader.read_string()?;
            let total_docs = reader.read_u64()?;
            let _deleted_count = reader.read_u64()?;
            let last_modified = reader.read_u64()?;
            let bitmap_version = reader.read_u64()?;

            let deleted_id_count = reader.read_varint()? as usize;
            let _ = deleted_id_count; // count is informational; Roaring grows as needed
            let mut deleted_docs = RoaringTreemap::new();
            let mut min_doc_id = u64::MAX;
            let mut max_doc_id = 0;
            for _ in 0..deleted_id_count {
                let doc_id = reader.read_u64()?;
                deleted_docs.insert(doc_id);
                min_doc_id = min_doc_id.min(doc_id);
                max_doc_id = max_doc_id.max(doc_id);
            }
            // For version 2, we don't have explicit min/max, so we infer.
            // If total_docs is 0, min/max can be 0. Otherwise, assume 0 to total_docs-1.
            if total_docs > 0 && deleted_docs.is_empty() {
                min_doc_id = 0;
                max_doc_id = total_docs - 1;
            } else if total_docs == 0 {
                min_doc_id = 0;
                max_doc_id = 0;
            }

            Ok(BitmapParts {
                segment_id,
                deleted_docs,
                total_docs,
                min_doc_id,
                max_doc_id,
                last_modified,
                version: bitmap_version,
            })
        } else if version == 3 {
            // Version 3 (HashSet based with min/max doc_id)
            let segment_id = reader.read_string()?;
            let total_docs = reader.read_u64()?;
            let _deleted_count = reader.read_u64()?;
            let last_modified = reader.read_u64()?;
            let bitmap_version = reader.read_u64()?;
            let min_doc_id = reader.read_u64()?;
            let max_doc_id = reader.read_u64()?;

            let deleted_id_count = reader.read_varint()? as usize;
            let _ = deleted_id_count; // count is informational; Roaring grows as needed
            let mut deleted_docs = RoaringTreemap::new();
            for _ in 0..deleted_id_count {
                deleted_docs.insert(reader.read_u64()?);
            }

            Ok(BitmapParts {
                segment_id,
                deleted_docs,
                total_docs,
                min_doc_id,
                max_doc_id,
                last_modified,
                version: bitmap_version,
            })
        } else if version == 4 {
            // Version 4 (Roaring bitmap with min/max doc_id) — Issue #684.
            let segment_id = reader.read_string()?;
            let total_docs = reader.read_u64()?;
            let _deleted_count = reader.read_u64()?;
            let last_modified = reader.read_u64()?;
            let bitmap_version = reader.read_u64()?;
            let min_doc_id = reader.read_u64()?;
            let max_doc_id = reader.read_u64()?;

            let payload = reader.read_bytes()?;
            let deleted_docs = RoaringTreemap::deserialize_from(&payload[..]).map_err(|e| {
                LaurusError::index(format!("Failed to deserialize deletion bitmap: {e}"))
            })?;

            Ok(BitmapParts {
                segment_id,
                deleted_docs,
                total_docs,
                min_doc_id,
                max_doc_id,
                last_modified,
                version: bitmap_version,
            })
        } else {
            Err(LaurusError::index(format!(
                "Unsupported bitmap version: {version}"
            )))
        }
    }
}

/// Entry in the deletion log for recovery.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeletionLogEntry {
    /// Timestamp of the deletion.
    pub timestamp: u64,

    /// Segment ID.
    pub segment_id: String,

    /// Document ID that was deleted.
    pub doc_id: u64,

    /// Reason for deletion.
    pub reason: String,

    /// Log sequence number.
    pub sequence: u64,
}

/// Log for tracking deletion operations.
#[derive(Debug)]
pub struct DeletionLog {
    /// Storage backend.
    storage: Arc<dyn Storage>,

    /// Current sequence number.
    sequence: std::sync::atomic::AtomicU64,

    /// Log file path.
    log_path: String,
}

impl DeletionLog {
    /// Create a new deletion log.
    pub fn new(storage: Arc<dyn Storage>, log_path: String) -> Result<Self> {
        let log = DeletionLog {
            storage,
            sequence: std::sync::atomic::AtomicU64::new(0),
            log_path,
        };

        // Load existing sequence number
        log.load_sequence()?;

        Ok(log)
    }

    /// Log a deletion operation.
    pub fn log_deletion(&self, segment_id: &str, doc_id: u64, reason: &str) -> Result<()> {
        let entry = DeletionLogEntry {
            timestamp: crate::util::time::now_secs(),
            segment_id: segment_id.to_string(),
            doc_id,
            reason: reason.to_string(),
            sequence: self
                .sequence
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst),
        };

        // Append to log file
        let output = self.storage.create_output_append(&self.log_path)?;
        let mut writer = StructWriter::new(output);

        // Write entry
        let json = serde_json::to_string(&entry)?;
        writer.write_string(&json)?;
        writer.write_u8(b'\n')?; // Newline separator
        writer.close()?;

        Ok(())
    }

    /// Load sequence number from existing log.
    ///
    /// A log that the storage cannot check, or that is there and cannot be
    /// opened, is an error, rather than an empty log whose sequence starts
    /// again from 0 (Issue #1914).
    fn load_sequence(&self) -> Result<()> {
        if self.storage.try_file_exists(&self.log_path)? {
            let input = self.storage.open_input(&self.log_path)?;
            let mut reader = StructReader::new(input)?;
            let mut max_sequence = 0;

            // Read all entries to find max sequence
            while reader.remaining() > 0 {
                if let Ok(json) = reader.read_string() {
                    if let Ok(entry) = serde_json::from_str::<DeletionLogEntry>(&json) {
                        max_sequence = max_sequence.max(entry.sequence);
                    }
                    // Skip newline
                    if reader.read_u8().is_err() {
                        // EOF or error after string
                        break;
                    }
                    // Each append uses a fresh StructWriter, whose close() ends
                    // this entry with a CRC — followed by the footer magic
                    // since Issue #1214, and by the next entry before it.
                    if reader.read_u32().is_err() {
                        // EOF or a truncated checksum trailer
                        break;
                    }
                    if reader.peek_u32()? == Some(FOOTER_MAGIC) {
                        reader.read_u32()?;
                    }
                } else {
                    // Failed to read string (EOF or corruption)
                    break;
                }
            }

            self.sequence
                .store(max_sequence + 1, std::sync::atomic::Ordering::SeqCst);
        }

        Ok(())
    }
}

/// Core deletion manager.
#[derive(Debug)]
pub struct DeletionManager {
    /// Storage backend.
    storage: Arc<dyn Storage>,

    /// Deletion bitmaps per segment.
    bitmaps: RwLock<AHashMap<String, Arc<DeletionBitmap>>>,

    /// Deletion log for recovery.
    deletion_log: Option<DeletionLog>,

    /// Segments whose in-memory bitmap has changed since the last
    /// [`flush`](Self::flush) (Issue #875).
    ///
    /// Mutations ([`delete_document`](Self::delete_document) and
    /// [`initialize_segment`](Self::initialize_segment)) only update the in-memory
    /// bitmap and record the segment here; the `.delmap` files are written
    /// once per group by [`flush`](Self::flush) instead of once per delete.
    /// This removes the per-delete full-bitmap rewrite (+ fsync) from the
    /// upsert hot path — the caller is responsible for flushing at its
    /// durability point (the lexical writer flushes on commit).
    dirty_segments: RwLock<ahash::AHashSet<String>>,
}

impl DeletionManager {
    /// Create a new deletion manager.
    ///
    /// It reads no `.delmap` yet: [`initialize_segment`](Self::initialize_segment)
    /// reads a segment's bitmap when it first touches the segment.
    pub fn new(config: DeletionConfig, storage: Arc<dyn Storage>) -> Result<Self> {
        let deletion_log = if config.enable_deletion_log {
            Some(DeletionLog::new(
                storage.clone(),
                "deletions.log".to_string(),
            )?)
        } else {
            None
        };

        Ok(DeletionManager {
            storage,
            bitmaps: RwLock::new(AHashMap::new()),
            deletion_log,
            dirty_segments: RwLock::new(ahash::AHashSet::new()),
        })
    }

    /// Initialize deletion tracking for a segment: read its `.delmap`, or
    /// start an empty bitmap if it has none.
    ///
    /// Only the segments a caller touches are read (Issue #1842). The
    /// lexical writer touches only the live segments it knows, whose files
    /// stay while it holds its lock. Reading every `.delmap` on storage also
    /// read those of the segments a merge had replaced, which go once no
    /// reader holds them (Issue #1680), and failed when one went between the
    /// listing and the read: the last reader deleted them, at any moment,
    /// until Issue #1848 moved that deletion to the writer's side.
    ///
    /// # Errors
    ///
    /// Returns an error if the segment's `.delmap` cannot be read or is
    /// corrupted. Starting an empty bitmap instead would let the next
    /// flush overwrite the file, losing every earlier deletion.
    pub fn initialize_segment(
        &self,
        segment_id: &str,
        min_doc_id: u64,
        max_doc_id: u64,
    ) -> Result<()> {
        if self.bitmaps.read().unwrap().contains_key(segment_id) {
            return Ok(());
        }

        let persisted = self.load_bitmap(segment_id)?;
        let fresh = persisted.is_none();
        let bitmap = persisted
            .unwrap_or_else(|| DeletionBitmap::new(segment_id.to_string(), min_doc_id, max_doc_id));
        // A bitmap another call registered meanwhile is kept, with the
        // deletions marked in it since.
        let inserted = match self.bitmaps.write().unwrap().entry(segment_id.to_string()) {
            std::collections::hash_map::Entry::Occupied(_) => false,
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(Arc::new(bitmap));
                true
            }
        };

        // An empty bitmap is persisted by the next `flush` together with the
        // deletions that prompted the initialization (Issue #875).
        if inserted && fresh {
            self.mark_dirty(segment_id);
        }

        Ok(())
    }

    /// Mark a document as deleted.
    ///
    /// The deletion is applied to the in-memory bitmap immediately but is only
    /// persisted to the segment's `.delmap` file by the next
    /// [`flush`](Self::flush) (Issue #875) — callers must flush at their
    /// durability point (the lexical writer flushes on commit; crash recovery
    /// is covered by the engine WAL, which records every delete before the
    /// index mutation).
    pub fn delete_document(&self, segment_id: &str, doc_id: u64, reason: &str) -> Result<bool> {
        let was_deleted = {
            let bitmaps = self.bitmaps.read().unwrap();

            if let Some(bitmap) = bitmaps.get(segment_id) {
                bitmap.delete_document(doc_id)?
            } else {
                return Err(LaurusError::index(format!(
                    "Segment {segment_id} not found in deletion manager"
                )));
            }
        };

        // Log the deletion
        if let Some(ref log) = self.deletion_log {
            log.log_deletion(segment_id, doc_id, reason)?;
        }

        // Defer bitmap persistence to the next `flush` (Issue #875)
        if was_deleted {
            self.mark_dirty(segment_id);
        }

        Ok(was_deleted)
    }

    /// Forget a segment's in-memory deletion state without persisting it.
    ///
    /// For a segment the caller is discarding — the lexical writer's
    /// `rollback()` drops segments an automatic flush wrote but no commit
    /// published (Issue #1204). The bitmap and its pending
    /// [`flush`](Self::flush) are dropped; a `.delmap` already on storage is
    /// left for the caller, which deletes the segment's files itself.
    /// Forgetting an unknown segment is a no-op.
    pub fn forget_segment(&self, segment_id: &str) {
        self.bitmaps.write().unwrap().remove(segment_id);
        self.dirty_segments.write().unwrap().remove(segment_id);
    }

    /// `segment_id`'s deletion bitmap — its persisted `.delmap` plus every
    /// deletion made through this manager since — if it tracks one (Issue
    /// #1212).
    pub fn bitmap(&self, segment_id: &str) -> Option<Arc<DeletionBitmap>> {
        self.bitmaps.read().unwrap().get(segment_id).cloned()
    }

    /// Whether `doc_id` is marked deleted in `segment_id`'s bitmap.
    ///
    /// `false` for a segment this manager does not track, one it has not
    /// initialized, whatever its `.delmap` holds. The lexical writer asks
    /// this of the segments it flushed but has not committed, whose
    /// deletions all go through its manager, to skip exactly the copies
    /// superseded since the flush (Issue #1207).
    pub fn is_deleted(&self, segment_id: &str, doc_id: u64) -> bool {
        self.bitmaps
            .read()
            .unwrap()
            .get(segment_id)
            .is_some_and(|bitmap| bitmap.is_deleted(doc_id))
    }

    /// Record that a segment's in-memory bitmap diverged from its `.delmap`
    /// file and needs persisting by the next [`flush`](Self::flush).
    fn mark_dirty(&self, segment_id: &str) {
        self.dirty_segments
            .write()
            .unwrap()
            .insert(segment_id.to_string());
    }

    /// Persist every dirty segment's deletion bitmap to its `.delmap` file
    /// (Issue #875).
    ///
    /// This is the single durability point for deletion state: mutations only
    /// update the in-memory bitmaps and mark their segment dirty, and this
    /// method group-commits all of them (one `.delmap` write per dirty
    /// segment instead of one per delete). Idempotent — a second call without
    /// intervening mutations writes nothing.
    ///
    /// # Returns
    ///
    /// The IDs of the segments whose bitmap was written, in unspecified
    /// order (empty when nothing was dirty).
    ///
    /// # Errors
    ///
    /// Returns an error if writing a bitmap fails; segments not yet written
    /// (including the failed one) remain marked dirty so a retry or a later
    /// flush persists them.
    pub fn flush(&self) -> Result<Vec<String>> {
        // Claim the dirty set up front: a mutation racing with this flush
        // re-marks its segment dirty on its own, so draining first can never
        // drop an unpersisted change (removing after the save could).
        let dirty: Vec<String> = self.dirty_segments.write().unwrap().drain().collect();

        let mut flushed = Vec::with_capacity(dirty.len());
        for (i, segment_id) in dirty.iter().enumerate() {
            if let Err(e) = self.save_bitmap(segment_id) {
                // Restore the failed segment and every not-yet-written one so
                // a retry (or the next flush) persists them.
                let mut dirty_guard = self.dirty_segments.write().unwrap();
                for seg in &dirty[i..] {
                    dirty_guard.insert(seg.clone());
                }
                return Err(e);
            }
            flushed.push(segment_id.clone());
        }
        Ok(flushed)
    }

    /// Save bitmap to storage.
    fn save_bitmap(&self, segment_id: &str) -> Result<()> {
        // Clone out and drop the read lock before doing I/O: `write_to_storage`
        // only needs `&DeletionBitmap`, and holding the lock across a syscall
        // (now two: the tmp write and the rename below) would needlessly stall
        // concurrent readers/writers of other segments.
        let bitmap = {
            let bitmaps = self.bitmaps.read().unwrap();
            bitmaps.get(segment_id).cloned()
        };

        if let Some(bitmap) = bitmap {
            let bitmap_file = format!("{segment_id}.delmap");
            // Temp-then-rename for crash safety (#1267), matching the vector
            // index's own `.delmap` writer (`SegmentedHnswIndex::persist_deletions`).
            // No extra `storage.sync()` after the rename: the writer only
            // marks a segment dirty together with queueing its manifest flip
            // (`update_segment_meta_deletions`, called on every delete
            // regardless of whether the bit was already set), so the writer's
            // commit (or `flush_deletions`) saves the manifest right after
            // this, and that save syncs the directory before it writes the
            // manifest (Issue #1809).
            let tmp_file = format!("{bitmap_file}.tmp");
            let output = self.storage.create_output(&tmp_file)?;
            let mut writer = StructWriter::new(output);
            bitmap.write_to_storage(&mut writer)?;
            writer.close()?;
            self.storage.rename_file(&tmp_file, &bitmap_file)?;
        }

        Ok(())
    }

    /// `segment_id`'s persisted bitmap, `None` if it has no `.delmap`.
    ///
    /// # Errors
    ///
    /// Returns an error if the `.delmap` cannot be read or is corrupted.
    fn load_bitmap(&self, segment_id: &str) -> Result<Option<DeletionBitmap>> {
        let file = format!("{segment_id}.delmap");
        // A bitmap that cannot be checked is an error, rather than none: a
        // fresh one would be written over it at the next flush, losing the
        // segment's deletions (Issue #1907).
        if !self.storage.try_file_exists(&file)? {
            return Ok(None);
        }
        let mut reader = StructReader::new(self.storage.open_input(&file)?)?;
        let bitmap = DeletionBitmap::read_from_storage(&mut reader).map_err(|e| {
            LaurusError::index(format!("Failed to load deletion bitmap {file}: {e}"))
        })?;
        Ok(Some(bitmap))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{Receiver, Sender, channel};

    use super::*;

    use crate::storage::memory::MemoryStorage;
    use crate::storage::memory::MemoryStorageConfig;

    #[test]
    fn test_deletion_bitmap_creation() {
        let bitmap = DeletionBitmap::new("seg001".to_string(), 0, 999);

        assert_eq!(bitmap.segment_id, "seg001");
        assert_eq!(bitmap.total_docs.load(Ordering::SeqCst), 1000);
        assert_eq!(bitmap.deleted_count.load(Ordering::SeqCst), 0);
        assert_eq!(bitmap.deletion_ratio(), 0.0);
        assert_eq!(bitmap.live_count(), 1000);
    }

    #[test]
    fn test_deletion_bitmap_operations() {
        let bitmap = DeletionBitmap::new("seg001".to_string(), 0, 99);

        // Delete some documents
        assert!(bitmap.delete_document(5).unwrap());
        assert!(bitmap.delete_document(10).unwrap());
        assert!(bitmap.delete_document(15).unwrap());

        // Check deletion status
        assert!(bitmap.is_deleted(5));
        assert!(bitmap.is_deleted(10));
        assert!(bitmap.is_deleted(15));
        assert!(!bitmap.is_deleted(20));

        // Check counts
        assert_eq!(bitmap.deleted_count.load(Ordering::SeqCst), 3);
        assert_eq!(bitmap.live_count(), 97);
        assert_eq!(bitmap.deletion_ratio(), 0.03);

        // Try to delete same document again
        assert!(!bitmap.delete_document(5).unwrap());
        assert_eq!(bitmap.deleted_count.load(Ordering::SeqCst), 3);
    }

    /// Issue #1518: a snapshot does not follow later deletes, and a
    /// difference keeps only the marks the other bitmap lacks, counted from
    /// its set.
    #[test]
    fn test_snapshot_and_difference() {
        let bitmap = DeletionBitmap::new("index".to_string(), 0, 99);
        bitmap.delete_document(1).unwrap();
        bitmap.delete_document(2).unwrap();
        let snapshot = bitmap.snapshot();
        bitmap.delete_document(3).unwrap();
        assert_eq!(snapshot.get_deleted_docs(), vec![1, 2]);
        assert_eq!(snapshot.deleted_count.load(Ordering::SeqCst), 2);

        // A count that drifted from the set is not carried over.
        bitmap.deleted_count.store(5, Ordering::SeqCst);
        let remaining = bitmap.difference(&snapshot);
        assert_eq!(remaining.get_deleted_docs(), vec![3]);
        assert_eq!(remaining.deleted_count.load(Ordering::SeqCst), 1);
        assert_eq!(
            bitmap.get_deleted_docs(),
            vec![1, 2, 3],
            "self is unchanged"
        );
        assert!(bitmap.difference(&bitmap).get_deleted_docs().is_empty());
    }

    #[test]
    fn test_deletion_bitmap_out_of_range() {
        let bitmap = DeletionBitmap::new("seg001".to_string(), 0, 99);

        let result = bitmap.delete_document(150);
        assert!(result.is_err());

        assert!(!bitmap.is_deleted(150));
    }

    /// Ids on both sides of the edges of the bits: a word, a chunk, and the
    /// last id that has a bit.
    const EDGES: [u64; 10] = [
        0,
        63,
        64,
        65_535,
        65_536,
        3 << 16,
        (1 << 36) - (1 << 16) - 1,
        (1 << 36) - (1 << 16),
        1 << 36,
        1 << 40,
    ];

    /// Write a file of an earlier `version`, or of the current one, that
    /// marks `ids` and says that it marks `count`.
    fn store_by_hand(storage: &MemoryStorage, version: u32, ids: &[u64], count: u64) {
        let mut writer = StructWriter::new(storage.create_output("by_hand.delmap").unwrap());
        writer.write_u32(0x44454C42).unwrap();
        writer.write_u32(version).unwrap();
        writer.write_string("by_hand").unwrap();
        writer.write_u64(1000).unwrap(); // total_docs
        writer.write_u64(count).unwrap();
        writer.write_u64(12345).unwrap(); // last_modified
        writer.write_u64(7).unwrap(); // bitmap version
        if version >= 3 {
            writer.write_u64(0).unwrap(); // min_doc_id
            writer.write_u64(u64::MAX - 1).unwrap(); // max_doc_id
        }
        match version {
            1 => {
                let last = ids.last().map_or(0, |&id| id as usize + 1);
                let mut bits = bit_vec::BitVec::from_elem(last, false);
                ids.iter().for_each(|&id| bits.set(id as usize, true));
                writer.write_varint(last as u64).unwrap();
                writer.write_bytes(&bits.to_bytes()).unwrap();
            }
            2 | 3 => {
                writer.write_varint(ids.len() as u64).unwrap();
                ids.iter().for_each(|&id| writer.write_u64(id).unwrap());
            }
            _ => {
                let mut payload = Vec::new();
                let docs = RoaringTreemap::from_iter(ids);
                docs.serialize_into(&mut payload).unwrap();
                writer.write_bytes(&payload).unwrap();
            }
        }
        writer.close().unwrap();
    }

    /// Issue #2137: `is_deleted` and the count agree with the set however the
    /// bitmap was made, also where its file says that fewer documents are
    /// deleted than its set holds.
    #[test]
    fn a_bitmap_agrees_with_its_set_however_it_was_made() {
        #[track_caller]
        fn check(bitmap: &DeletionBitmap, marked: &[u64], case: &str) {
            assert_eq!(bitmap.get_deleted_docs(), marked, "{case}");
            for id in EDGES.iter().flat_map(|&id| [id, id + 1, id + 2]) {
                let expected = marked.contains(&id);
                assert_eq!(bitmap.is_deleted(id), expected, "{case}, id {id}");
            }
            let count = bitmap.deleted_count.load(Ordering::SeqCst);
            assert_eq!(count, marked.len() as u64, "{case}");
            assert_eq!(bitmap.has_deletions(), !marked.is_empty(), "{case}");
        }

        let bitmap = DeletionBitmap::new("index".to_string(), 0, u64::MAX - 1);
        check(&bitmap, &[], "new");
        for id in EDGES {
            assert!(bitmap.delete_document(id).unwrap());
        }
        check(&bitmap, &EDGES, "deleted");
        let all = bitmap.snapshot();
        let (kept, taken_off) = EDGES.split_at(4);
        for &id in taken_off {
            assert!(bitmap.undelete_document(id).unwrap());
        }
        check(&bitmap, kept, "marks taken off");
        check(&all, &EDGES, "snapshot");
        check(&all.difference(&bitmap), taken_off, "difference");
        check(&all.difference(&all), &[], "nothing left");

        for version in 1..=4 {
            let case = format!("version {version}");
            // Version 1 has a bit for each id up to the last one.
            let marked = if version == 1 {
                &EDGES[..6]
            } else {
                &EDGES[..]
            };
            let storage = MemoryStorage::new(MemoryStorageConfig::default());
            store_by_hand(&storage, version, marked, 0);
            let open = || StructReader::new(storage.open_input("by_hand.delmap").unwrap()).unwrap();
            check(
                &DeletionBitmap::read_from_storage(&mut open()).unwrap(),
                marked,
                &case,
            );
            let docs = DeletionBitmap::read_deleted_docs(&mut open()).unwrap();
            assert_eq!(docs, RoaringTreemap::from_iter(marked), "{case}");
        }
    }

    /// Issue #2138: the deletions in a range are counted, unless that would
    /// have to wait for a change of the set.
    #[test]
    fn counts_the_deletions_in_a_range_without_waiting() {
        let bitmap = DeletionBitmap::new("index".to_string(), 0, 99);
        assert_eq!(bitmap.deleted_in(0..=99), Some(0));
        for doc_id in [3, 10, 11, 20, 21] {
            bitmap.delete_document(doc_id).unwrap();
        }
        assert_eq!(bitmap.deleted_in(10..=20), Some(3));
        assert_eq!(bitmap.deleted_in(0..=u64::MAX), Some(5));
        let _changing = bitmap.deleted_docs.write().unwrap();
        assert_eq!(bitmap.deleted_in(10..=20), None);
    }

    /// An output that has another thread delete a document before each write,
    /// until such a deletion does not end in time.
    #[derive(Debug)]
    struct DeletingOutput {
        inner: Box<dyn StorageOutput>,
        ask: Option<Sender<()>>,
        deleted: Receiver<()>,
    }

    impl std::io::Write for DeletingOutput {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if let Some(ask) = &self.ask {
                ask.send(()).unwrap();
                let timeout = std::time::Duration::from_millis(200);
                if self.deleted.recv_timeout(timeout).is_err() {
                    self.ask = None;
                }
            }
            self.inner.write(bytes)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }

    impl std::io::Seek for DeletingOutput {
        fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(to)
        }
    }

    impl StorageOutput for DeletingOutput {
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

    /// Issue #2137: a file holds the count of the set that it holds, also if
    /// another thread deletes a document before each part of it is written.
    #[test]
    fn a_stored_count_is_that_of_the_stored_set() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        let bitmap = DeletionBitmap::new("index".to_string(), 0, 999);
        bitmap.delete_document(0).unwrap();
        let (ask, asked) = channel();
        let (done, deleted) = channel();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for (id, ()) in (1..).zip(asked) {
                    bitmap.delete_document(id).unwrap();
                    // The output may have given up on it by now.
                    let _ = done.send(());
                }
            });
            let mut writer = StructWriter::new(DeletingOutput {
                inner: storage.create_output("index.delmap").unwrap(),
                ask: Some(ask),
                deleted,
            });
            bitmap.write_to_storage(&mut writer).unwrap();
            writer.close().unwrap();
        });
        assert!(bitmap.is_deleted(1), "a document was deleted meanwhile");

        let input = storage.open_input("index.delmap").unwrap();
        let mut file = StructReader::new(input).unwrap();
        file.read_u32().unwrap(); // magic
        file.read_u32().unwrap(); // version
        file.read_string().unwrap(); // segment_id
        file.read_u64().unwrap(); // total_docs
        let count = file.read_u64().unwrap();
        let input = storage.open_input("index.delmap").unwrap();
        let docs =
            DeletionBitmap::read_deleted_docs(&mut StructReader::new(input).unwrap()).unwrap();
        assert!(docs.contains(0));
        assert_eq!(count, docs.len());
    }

    #[test]
    fn test_deletion_log_resumes_sequence_after_restart() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let log_path = "deletion.log";
        let log = DeletionLog::new(storage.clone(), log_path.to_string()).unwrap();

        for doc_id in 0..3 {
            log.log_deletion("segment", doc_id, "test").unwrap();
        }

        let reopened = DeletionLog::new(storage.clone(), log_path.to_string()).unwrap();
        assert_eq!(reopened.sequence.load(Ordering::SeqCst), 3);

        reopened
            .log_deletion("segment", 3, "after restart")
            .unwrap();
        let reopened_again = DeletionLog::new(storage, log_path.to_string()).unwrap();
        assert_eq!(reopened_again.sequence.load(Ordering::SeqCst), 4);
    }

    /// Issue #1914: a deletion log whose existence cannot be checked, here
    /// a symlink to itself, and one that is there and cannot be opened,
    /// here one with no permissions, fail the log's creation, rather than
    /// reading as an empty log whose sequence starts again from 0.
    #[cfg(unix)]
    #[test]
    fn a_deletion_log_that_cannot_be_opened_is_an_error() {
        use crate::storage::file::{FileStorage, FileStorageConfig};
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::TempDir::new().unwrap();
        let storage: Arc<dyn Storage> =
            Arc::new(FileStorage::new(dir.path(), FileStorageConfig::new(dir.path())).unwrap());
        std::os::unix::fs::symlink("deletion.log", dir.path().join("deletion.log")).unwrap();
        let closed = dir.path().join("closed.log");
        std::fs::write(&closed, b"").unwrap();
        std::fs::set_permissions(&closed, std::fs::Permissions::from_mode(0o000)).unwrap();

        assert!(DeletionLog::new(Arc::clone(&storage), "deletion.log".to_string()).is_err());
        // Root opens it anyway, so the case cannot be made there.
        if std::fs::File::open(&closed).is_err() {
            assert!(DeletionLog::new(Arc::clone(&storage), "closed.log".to_string()).is_err());
        }
        std::fs::set_permissions(&closed, std::fs::Permissions::from_mode(0o600)).unwrap();
        let fresh = DeletionLog::new(storage, "other.log".to_string()).unwrap();
        assert_eq!(fresh.sequence.load(Ordering::SeqCst), 0);
    }

    /// v4 (Roaring) `.delmap` round-trips: write then read yields the same
    /// deleted set, ordering, and metadata (Issue #684).
    #[test]
    fn test_deletion_bitmap_v4_round_trip() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());

        let bitmap = DeletionBitmap::new("seg-v4".to_string(), 0, 999);
        for id in [3u64, 7, 42, 900, 999] {
            bitmap.delete_document(id).unwrap();
        }

        {
            let output = storage.create_output("seg-v4.delmap").unwrap();
            let mut writer = StructWriter::new(output);
            bitmap.write_to_storage(&mut writer).unwrap();
            writer.close().unwrap();
        }

        let loaded = {
            let input = storage.open_input("seg-v4.delmap").unwrap();
            let mut reader = StructReader::new(input).unwrap();
            DeletionBitmap::read_from_storage(&mut reader).unwrap()
        };

        assert_eq!(loaded.segment_id, "seg-v4");
        assert_eq!(loaded.min_doc_id, 0);
        assert_eq!(loaded.max_doc_id, 999);
        assert_eq!(loaded.deleted_count.load(Ordering::SeqCst), 5);
        // `get_deleted_docs` is ascending for a Roaring bitmap.
        assert_eq!(loaded.get_deleted_docs(), vec![3, 7, 42, 900, 999]);
        assert!(loaded.is_deleted(42));
        assert!(!loaded.is_deleted(43));
    }

    /// Legacy v3 (raw-`u64`-list) `.delmap` payloads must still be readable
    /// after the Roaring migration (Issue #684 back-compat).
    #[test]
    fn test_deletion_bitmap_reads_v3_format() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());

        // Hand-write a v3 payload (the format prior to this change).
        {
            let output = storage.create_output("seg-v3.delmap").unwrap();
            let mut writer = StructWriter::new(output);
            writer.write_u32(0x44454C42).unwrap(); // magic "DELB"
            writer.write_u32(3).unwrap(); // version 3
            writer.write_string("seg-v3").unwrap();
            writer.write_u64(1000).unwrap(); // total_docs
            writer.write_u64(3).unwrap(); // deleted_count
            writer.write_u64(12345).unwrap(); // last_modified
            writer.write_u64(7).unwrap(); // bitmap version
            writer.write_u64(0).unwrap(); // min_doc_id
            writer.write_u64(999).unwrap(); // max_doc_id
            writer.write_varint(3).unwrap(); // deleted id count
            for id in [11u64, 222, 888] {
                writer.write_u64(id).unwrap();
            }
            writer.close().unwrap();
        }

        let loaded = {
            let input = storage.open_input("seg-v3.delmap").unwrap();
            let mut reader = StructReader::new(input).unwrap();
            DeletionBitmap::read_from_storage(&mut reader).unwrap()
        };

        assert_eq!(loaded.segment_id, "seg-v3");
        assert_eq!(loaded.min_doc_id, 0);
        assert_eq!(loaded.max_doc_id, 999);
        assert_eq!(loaded.get_deleted_docs(), vec![11, 222, 888]);
        assert!(loaded.is_deleted(222));
        assert!(!loaded.is_deleted(223));
    }

    /// Deferred persistence (Issue #875): mutations must not write the
    /// `.delmap` file; `flush` persists every dirty segment and is
    /// idempotent. Rewritten on the live mutation API after #1024 removed
    /// the speculative `DeletionManager` surface.
    #[test]
    fn flush_persists_dirty_bitmaps_deferred() {
        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let manager = DeletionManager::new(DeletionConfig::default(), storage.clone()).unwrap();
        manager.initialize_segment("seg001", 0, 999).unwrap();
        manager.delete_document("seg001", 5, "test").unwrap();

        assert!(
            !storage.file_exists("seg001.delmap"),
            "mutations must not write the .delmap before flush (#875)"
        );
        manager.flush().unwrap();
        assert!(
            storage.file_exists("seg001.delmap"),
            "flush must persist the dirty bitmap"
        );
        // Idempotent: a second flush finds nothing dirty and succeeds.
        manager.flush().unwrap();
    }

    /// `forget_segment` drops a segment's unflushed deletions (Issue #1204):
    /// a later flush writes no `.delmap` for it, and deleting from it again
    /// is an error until it is re-initialised — while another segment's
    /// pending deletions still flush.
    #[test]
    fn forget_segment_drops_unflushed_deletions() {
        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let manager = DeletionManager::new(DeletionConfig::default(), storage.clone()).unwrap();
        manager.initialize_segment("seg001", 0, 999).unwrap();
        manager.initialize_segment("seg002", 1000, 1999).unwrap();
        manager.delete_document("seg001", 5, "test").unwrap();
        manager.delete_document("seg002", 1005, "test").unwrap();

        manager.forget_segment("seg001");
        manager.forget_segment("unknown"); // no-op
        manager.flush().unwrap();

        assert!(!storage.file_exists("seg001.delmap"));
        assert!(storage.file_exists("seg002.delmap"));
        assert!(manager.delete_document("seg001", 6, "test").is_err());
    }

    /// `is_deleted` answers per segment (Issue #1207): the same id can be
    /// deleted in one segment and live in another, and an untracked segment
    /// has nothing deleted.
    #[test]
    fn is_deleted_is_scoped_to_the_segment() {
        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let manager = DeletionManager::new(DeletionConfig::default(), storage).unwrap();
        manager.initialize_segment("seg001", 0, 999).unwrap();
        manager.initialize_segment("seg002", 0, 999).unwrap();
        manager.delete_document("seg001", 5, "test").unwrap();

        assert!(manager.is_deleted("seg001", 5));
        assert!(!manager.is_deleted("seg001", 6));
        assert!(!manager.is_deleted("seg002", 5));
        assert!(!manager.is_deleted("untracked", 5));
    }

    fn read_file(storage: &dyn Storage, name: &str) -> Vec<u8> {
        use std::io::Read;

        let mut bytes = Vec::new();
        storage
            .open_input(name)
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        bytes
    }

    fn write_file(storage: &dyn Storage, name: &str, bytes: &[u8]) {
        use std::io::Write;

        let mut output = storage.create_output(name).unwrap();
        output.write_all(bytes).unwrap();
        output.close().unwrap();
    }

    /// Flushes a bitmap for `seg001` with doc 5 deleted and returns its
    /// bytes.
    fn flushed_bitmap(storage: &Arc<dyn Storage>) -> Vec<u8> {
        let manager = DeletionManager::new(DeletionConfig::default(), storage.clone()).unwrap();
        manager.initialize_segment("seg001", 0, 999).unwrap();
        manager.delete_document("seg001", 5, "test").unwrap();
        manager.flush().unwrap();
        read_file(storage.as_ref(), "seg001.delmap")
    }

    fn load_bitmap(storage: &dyn Storage) -> Result<DeletionBitmap> {
        let mut reader = StructReader::new(storage.open_input("seg001.delmap").unwrap())?;
        DeletionBitmap::read_from_storage(&mut reader)
    }

    /// Issue #1842: a manager reads a segment's `.delmap` when it first
    /// touches the segment, and no other. The lexical writer touches only
    /// the live segments it knows. The `.delmap` of a segment a merge
    /// replaced goes once its last reader drops the segment's lease (Issue
    /// #1680), which until Issue #1848 deleted it at any moment; reading
    /// every `.delmap` on storage failed a put when one went between the
    /// listing and the read. Here the other bitmap cannot be read at all.
    #[test]
    fn a_manager_reads_only_the_bitmaps_of_the_segments_it_touches() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        flushed_bitmap(&storage);
        write_file(storage.as_ref(), "replaced.delmap", b"not a bitmap");

        let manager = DeletionManager::new(DeletionConfig::default(), storage.clone()).unwrap();
        manager.initialize_segment("seg001", 0, 999).unwrap();
        assert!(manager.is_deleted("seg001", 5), "the persisted deletion");
        manager.delete_document("seg001", 6, "test").unwrap();
        manager.flush().unwrap();

        let reopened = DeletionManager::new(DeletionConfig::default(), storage.clone()).unwrap();
        reopened.initialize_segment("seg001", 0, 999).unwrap();
        assert!(reopened.is_deleted("seg001", 5) && reopened.is_deleted("seg001", 6));
        assert_eq!(
            read_file(storage.as_ref(), "replaced.delmap"),
            b"not a bitmap"
        );
    }

    /// A flipped byte in a field nothing else checks — `last_modified` —
    /// fails the checksum (Issue #1214), and the manager refuses to load the
    /// bitmap rather than skipping it: a skipped bitmap would be restarted
    /// empty by the next deletion and overwrite the file, losing doc 5's.
    #[test]
    fn a_corrupted_bitmap_is_refused_rather_than_skipped() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut bytes = flushed_bitmap(&storage);
        // magic (4) + version (4) + "seg001" (1 + 6) + total_docs (8) +
        // deleted_count (8), then last_modified.
        bytes[31] ^= 0x01;
        write_file(storage.as_ref(), "seg001.delmap", &bytes);

        let err = load_bitmap(storage.as_ref()).unwrap_err();
        assert!(err.to_string().contains("checksum mismatch"), "{err}");
        let manager = DeletionManager::new(DeletionConfig::default(), storage.clone()).unwrap();
        let err = manager.initialize_segment("seg001", 0, 999).unwrap_err();
        assert!(err.to_string().contains("seg001.delmap"), "{err}");
        assert_eq!(read_file(storage.as_ref(), "seg001.delmap"), bytes);
    }

    /// A bitmap written before the footer, ending in a 4-byte trailer, still
    /// loads.
    #[test]
    fn a_bitmap_with_a_legacy_trailer_still_loads() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let bytes = flushed_bitmap(&storage);
        let mut legacy = bytes[..bytes.len() - 8].to_vec();
        legacy.extend_from_slice(&0x1234_5678u32.to_le_bytes());
        write_file(storage.as_ref(), "seg001.delmap", &legacy);

        assert!(load_bitmap(storage.as_ref()).unwrap().is_deleted(5));
        let manager = DeletionManager::new(DeletionConfig::default(), storage).unwrap();
        manager.initialize_segment("seg001", 0, 999).unwrap();
        assert!(manager.is_deleted("seg001", 5));
    }

    /// A log holding entries from before the footer (CRC only) and after it
    /// (CRC + magic) resumes after its highest sequence.
    #[test]
    fn a_log_mixing_legacy_and_footed_entries_resumes_its_sequence() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let log_path = "deletion.log";
        let legacy_entry = |sequence: u64| {
            let json = serde_json::to_string(&DeletionLogEntry {
                timestamp: 0,
                segment_id: "segment".to_string(),
                doc_id: sequence,
                reason: "legacy".to_string(),
                sequence,
            })
            .unwrap();
            let mut bytes = crate::util::varint::encode_u64(json.len() as u64);
            bytes.extend_from_slice(json.as_bytes());
            bytes.push(b'\n');
            bytes.extend_from_slice(&crc32fast::hash(b"\n").to_le_bytes());
            bytes
        };

        write_file(storage.as_ref(), log_path, &legacy_entry(0));
        DeletionLog::new(storage.clone(), log_path.to_string())
            .unwrap()
            .log_deletion("segment", 1, "footed")
            .unwrap();
        let mut bytes = read_file(storage.as_ref(), log_path);
        bytes.extend_from_slice(&legacy_entry(7));
        write_file(storage.as_ref(), log_path, &bytes);

        let reopened = DeletionLog::new(storage, log_path.to_string()).unwrap();
        assert_eq!(reopened.sequence.load(Ordering::SeqCst), 8);
    }

    /// A `Storage` decorator whose `create_output` returns an output whose
    /// `close()` fails, exactly once, for one armed file name — simulating a
    /// crash after bytes reached the temp file but before it (and the
    /// rename that follows) durably landed. Every other call passes straight
    /// through to `inner`.
    #[derive(Debug)]
    struct FailCloseOnce {
        inner: Arc<dyn Storage>,
        armed_for: std::sync::Mutex<Option<String>>,
    }

    impl FailCloseOnce {
        fn new(inner: Arc<dyn Storage>) -> Self {
            Self {
                inner,
                armed_for: std::sync::Mutex::new(None),
            }
        }

        fn arm(&self, name: &str) {
            *self.armed_for.lock().unwrap() = Some(name.to_string());
        }
    }

    #[derive(Debug)]
    struct FailingOutput {
        inner: Box<dyn StorageOutput>,
    }

    impl std::io::Write for FailingOutput {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.inner.write(buf)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }

    impl std::io::Seek for FailingOutput {
        fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    impl StorageOutput for FailingOutput {
        fn flush_and_sync(&mut self) -> Result<()> {
            self.inner.flush_and_sync()
        }

        fn position(&self) -> Result<u64> {
            self.inner.position()
        }

        fn close(&mut self) -> Result<()> {
            Err(LaurusError::internal("injected close failure"))
        }
    }

    impl Storage for FailCloseOnce {
        fn loading_mode(&self) -> crate::storage::LoadingMode {
            self.inner.loading_mode()
        }

        fn open_input(&self, name: &str) -> Result<Box<dyn StorageInput>> {
            self.inner.open_input(name)
        }

        fn create_output(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
            let output = self.inner.create_output(name)?;
            let mut armed = self.armed_for.lock().unwrap();
            if armed.as_deref() == Some(name) {
                *armed = None;
                return Ok(Box::new(FailingOutput { inner: output }));
            }
            Ok(output)
        }

        fn create_output_append(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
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

        fn create_temp_output(&self, prefix: &str) -> Result<(String, Box<dyn StorageOutput>)> {
            self.inner.create_temp_output(prefix)
        }

        fn sync(&self) -> Result<()> {
            self.inner.sync()
        }

        fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    /// A crash between the tmp write and the rename (Issue #1267) must leave
    /// the previously committed `.delmap` intact and readable, not a torn
    /// file — `flush()`'s existing dirty-segment retry (#875) must still
    /// pick the segment back up afterward.
    #[test]
    fn an_interrupted_write_leaves_the_previous_bitmap_intact() {
        let real_storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let failing = Arc::new(FailCloseOnce::new(real_storage.clone()));
        let manager = DeletionManager::new(
            DeletionConfig::default(),
            failing.clone() as Arc<dyn Storage>,
        )
        .unwrap();
        manager.initialize_segment("seg001", 0, 999).unwrap();
        manager.delete_document("seg001", 5, "test").unwrap();
        manager.flush().unwrap();

        let before = read_file(real_storage.as_ref(), "seg001.delmap");

        failing.arm("seg001.delmap.tmp");
        manager.delete_document("seg001", 6, "test").unwrap();
        let err = manager.flush().unwrap_err();
        assert!(err.to_string().contains("injected close failure"), "{err}");

        // The real file was never touched: `close()` failed before the
        // rename that would have replaced it, so the tmp file (whatever
        // state it is in) never got promoted to the final name.
        assert_eq!(read_file(real_storage.as_ref(), "seg001.delmap"), before);

        // Reopening (simulating a restart after the crash) sees only the
        // previously committed deletion.
        let reopened =
            DeletionManager::new(DeletionConfig::default(), real_storage.clone()).unwrap();
        reopened.initialize_segment("seg001", 0, 999).unwrap();
        assert!(reopened.is_deleted("seg001", 5));
        assert!(!reopened.is_deleted("seg001", 6));

        // The failed segment stayed dirty (#875), so an unarmed retry
        // persists the deletion the crash had interrupted.
        manager.flush().unwrap();
        let retried = DeletionManager::new(DeletionConfig::default(), real_storage).unwrap();
        retried.initialize_segment("seg001", 0, 999).unwrap();
        assert!(retried.is_deleted("seg001", 5));
        assert!(retried.is_deleted("seg001", 6));
    }

    /// Issue #1907: a `.delmap` that cannot be checked, here a symlink to
    /// itself, fails `initialize_segment`, rather than starting an empty
    /// bitmap that the next flush would write over the file, losing the
    /// segment's deletions.
    #[cfg(unix)]
    #[test]
    fn a_delmap_that_cannot_be_checked_fails_initialize_segment() {
        use crate::storage::file::{FileStorage, FileStorageConfig};

        let dir = tempfile::TempDir::new().unwrap();
        let storage: Arc<dyn Storage> =
            Arc::new(FileStorage::new(dir.path(), FileStorageConfig::new(dir.path())).unwrap());
        let delmap = dir.path().join("seg001.delmap");
        std::os::unix::fs::symlink("seg001.delmap", &delmap).unwrap();
        let manager = DeletionManager::new(DeletionConfig::default(), storage).unwrap();

        assert!(manager.initialize_segment("seg001", 0, 999).is_err());
        assert!(manager.bitmap("seg001").is_none());
        assert!(manager.flush().unwrap().is_empty());
        assert!(
            std::fs::symlink_metadata(&delmap)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }
}
