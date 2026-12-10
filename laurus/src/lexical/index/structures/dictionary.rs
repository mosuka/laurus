//! Term dictionary data structures for mapping terms to posting list metadata.
//!
//! This module provides [`BlockTermDictionary`] — a Lucene
//! `BlockTreeTermsWriter`-style dictionary that maps each term to its
//! [`TermInfo`] (posting list offset, length, document frequency, total
//! frequency, and Block-Max-WAND metadata). The dictionary is built
//! through [`TermDictionaryBuilder`] from an in-memory `BTreeMap`.
//!
//! See Issue [#487](https://github.com/mosuka/laurus/issues/487) for
//! the design rationale and the migration path away from the legacy
//! parallel-array / `AHashMap` representation that this module replaced.

use std::collections::BTreeMap;
use std::sync::Arc;

use bytes::Bytes;
use fst::Map as FstMap;

use crate::error::{LaurusError, Result};
use crate::storage::in_place::{BytesInput, Content, content_in_place};
use crate::storage::structured::{StructReader, StructWriter};
use crate::storage::{StorageInput, StorageOutput};
use crate::util::alloc_bounds::checked_capacity_u64;

// Sub-modules backing the new Lucene BlockTreeTerms-style
// implementation (Issue #487). These will gradually take over as the
// legacy `Hybrid` / `Sorted` / `Hash` dictionaries are decommissioned
// in Phase 9.
mod block_index;
mod block_max_data;
mod block_reader;
mod builder;
mod cursor;
mod front_coding;
mod term_info_block;

pub(crate) use cursor::TermCursor;

/// Magic number for the v1 BlockTermDictionary on-disk format ("LTDD"
/// = Laurus Term Dictionary, block-tree). Issue #487.
const MAGIC_LTDD: u32 = 0x4C544444;
/// Legacy magic for the removed sorted-array dictionary ("STDC").
/// Reading a file with this magic now yields an explicit "rebuild
/// required" error.
const LEGACY_MAGIC_STDC: u32 = 0x53544443;
/// Legacy magic for the removed hash-table dictionary ("HTDC").
/// Reading a file with this magic now yields an explicit "rebuild
/// required" error.
const LEGACY_MAGIC_HTDC: u32 = 0x48544443;
/// The posting format a new dictionary records, the one the writer encodes
/// its posting lists in: v4, without the skip table (Issue #1929).
pub(crate) const POSTING_FORMAT_VERSION: u32 = 4;

/// One block's max-impact metadata for Block-Max-WAND (#403 PR-C).
///
/// Each block covers up to [`BLOCK_SIZE`] consecutive postings of a
/// term. The pair records:
///
/// - `last_doc_id` — the doc id of the last posting in the block; used
///   to locate the block containing a target doc id, and to seek to the
///   next block during WAND skipping.
/// - `max_factor` — the tightest possible BM25 TF-component value over
///   the postings in this block, computed with default BM25 parameters
///   (`k1 = 1.2`, `b = 0.75`) and the segment's average field length.
///   `BM25Scorer::block_max_score_at` multiplies it by `boost · idf`
///   to expose a per-block upper bound to the searcher loop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockMax {
    /// Last doc id covered by this block.
    pub last_doc_id: u64,
    /// Block-level TF-component upper bound (default BM25 parameters).
    pub max_factor: f32,
}

/// Posting blocks are 128 entries wide, matching Lucene 9 / Tantivy.
pub const BLOCK_SIZE: usize = 128;

/// Information about a term in the dictionary.
#[derive(Debug, Clone, PartialEq)]
pub struct TermInfo {
    /// Offset to the posting list in the posting file.
    pub posting_offset: u64,
    /// Length of the posting list in bytes.
    pub posting_length: u64,
    /// Document frequency (number of documents containing this term).
    pub doc_frequency: u64,
    /// Total frequency across all documents.
    pub total_frequency: u64,
    /// Term-level tightened BM25 TF-component upper bound (#403 PR-B2).
    ///
    /// Maximum of `(tf · (k1 + 1)) / (tf + k1 · (1 - b + b · (L / avg_L)))`
    /// over every posting in the list. `0.0` means "unset"; scorers
    /// fall back to the loose `k1 + 1` synthetic ceiling.
    pub max_score_factor: f32,
    /// Per-block (`BLOCK_SIZE`-wide) max-impact metadata used by
    /// Block-Max-WAND (#403 PR-C). Empty if not available
    /// (legacy v2 dictionaries or aggregated cross-segment views) —
    /// scorers then fall back to [`Self::max_score_factor`].
    pub block_max: Vec<BlockMax>,
}

impl TermInfo {
    /// Create new term info with `max_score_factor = 0.0` (loose bound).
    ///
    /// Use [`TermInfo::with_max_score_factor`] to build a value with the
    /// tightened block-max bound from the index. Existing call sites
    /// keep working — the searcher silently falls back to the synthetic
    /// upper bound when the field is `0.0`.
    pub fn new(
        posting_offset: u64,
        posting_length: u64,
        doc_frequency: u64,
        total_frequency: u64,
    ) -> Self {
        TermInfo {
            posting_offset,
            posting_length,
            doc_frequency,
            total_frequency,
            max_score_factor: 0.0,
            block_max: Vec::new(),
        }
    }

    /// Create new term info with a precomputed tightened max-score
    /// factor (#403 PR-B2). Pass `0.0` if the factor is not available
    /// — scorers will fall back to the loose `k1 + 1` bound.
    pub fn with_max_score_factor(
        posting_offset: u64,
        posting_length: u64,
        doc_frequency: u64,
        total_frequency: u64,
        max_score_factor: f32,
    ) -> Self {
        TermInfo {
            posting_offset,
            posting_length,
            doc_frequency,
            total_frequency,
            max_score_factor,
            block_max: Vec::new(),
        }
    }

    /// Create new term info with both the term-level factor and the
    /// per-block max-impact metadata used by Block-Max-WAND (#403 PR-C).
    pub fn with_block_max(
        posting_offset: u64,
        posting_length: u64,
        doc_frequency: u64,
        total_frequency: u64,
        max_score_factor: f32,
        block_max: Vec<BlockMax>,
    ) -> Self {
        TermInfo {
            posting_offset,
            posting_length,
            doc_frequency,
            total_frequency,
            max_score_factor,
            block_max,
        }
    }
}

/// Lucene `BlockTreeTermsWriter`-style block term dictionary
/// (Issue [#487](https://github.com/mosuka/laurus/issues/487)).
///
/// Replaces the legacy parallel-array / `AHashMap`-backed dictionary
/// triad (removed in #487 Phase 9) with a two-layer structure designed
/// for production scale (10M-100M+ terms / segment):
///
/// - an [`fst::Map`] keyed by each block's **last** term, valued by the
///   block's start offset within the BlockSection — typically 1-2
///   orders of magnitude smaller than a flat per-term FST
/// - a flat BlockSection holding 128-term blocks, each with
///   front-coded term bytes, a bit-packed
///   `term_info_block::FixedTermInfoBlock`, and a
///   `block_max_data::BlockMaxData` for variable-length per-term
///   block_max arrays
///
/// Lookup (Issue #550): a block index, built from the BlockSection when
/// the dictionary is built or loaded, keeps the first 16 bytes of each
/// block's last term, where the block starts and the ordinal of its first
/// term (24 bytes per block). A binary search over it finds the block that
/// may hold the term, and a scan over that block's front-coded terms finds
/// it, without rebuilding the terms it passes; the term's [`TermInfo`] is
/// then decoded from the block. The FST, which maps the same last terms to
/// the same starts, is checked against the blocks when the dictionary is
/// loaded, and kept to write the dictionary again.
///
/// Enumeration (Issue #550): a cursor at the first key at or above a
/// target, found through the same block index, walks the BlockSection's
/// keys in ascending order and decodes a key's entry only when asked.
/// [`Self::iter`], [`Self::find_prefix`] and [`Self::find_range`] walk with
/// it, as do the crate's walks over keys (multi-term expansion, merge, the
/// `_id` filters, the term enumerator).
///
/// # Storage
///
/// The dictionary keeps only the disk format and the block index: no term
/// and no [`TermInfo`] is kept in memory, and every lookup and walk reads
/// the BlockSection.
///
/// 1. **The disk format** (`fst` + `block_section`): the FST and the
///    128-term BlockSection written to `.dict`, kept so that
///    [`Self::write_to_storage`] can write it again unchanged, and the
///    BlockSection read by lookups and walks. A segment's reader reads them
///    in place when its storage maps `.dict` (`Lazy` loading, as
///    `FileStorage` with mmap does), loose or a part of a compound
///    container. The dictionary then holds the mapped input, and the
///    segment's lease, which keeps a replaced segment's files until the
///    dictionary is dropped (Issue #550). Otherwise, and for a dictionary
///    read through [`Self::read_from_storage`] or built, they are a heap
///    buffer.
/// 2. **The block index** described above.
///
/// Loading checks every block and every entry once, in a pass that keeps
/// no term (see [`Self::read_from_storage`]); building encodes them from
/// entries checked by the same rules. A dictionary's lookups and walks
/// therefore never meet a malformed block or entry.
#[derive(Clone, Debug)]
pub struct BlockTermDictionary {
    // ----- Disk format -----
    /// FST: each block's last term bytes → block start offset within
    /// `block_section`.
    fst: Arc<FstMap<Bytes>>,
    /// Concatenated block bytes (one entry per block): a part of the
    /// `.dict` read in place, or a heap buffer (Issue #550; see the type's
    /// documentation). Cloning it shares the bytes, so cloning a
    /// `BlockTermDictionary` does not copy the term data.
    block_section: Bytes,

    /// Which block may hold a term, built from `block_section` (Issue
    /// #550). Shared via `Arc`.
    block_index: Arc<block_index::BlockIndex>,

    /// Total number of terms across all blocks.
    total_term_count: u64,
    /// Number of blocks in `block_section`.
    block_count: u32,
    /// On-disk version of the segment's posting-list format implied by
    /// this dictionary (#503). The dictionary itself does not contain
    /// the posting lists, but it is the only segment-level file with a
    /// magic + version, so its version implies the format used by the
    /// sibling `.post` file. `1` = legacy (no on-disk skip levels);
    /// `2` = multi-level skip table embedded per posting list (#503);
    /// `3` = the weights section is gated by an `any_weights` header
    /// byte and omitted when every weight is `1.0` (#553); `4` = v3
    /// without the skip table (Issue #1929).
    ///
    /// Because this drives which decoder `SegmentReader::postings`
    /// selects, bumping the posting format **requires** bumping this
    /// version in the same change — otherwise new payloads are handed to
    /// an old decoder and misparse without erroring.
    posting_format_version: u32,
}

impl BlockTermDictionary {
    /// Look up a term and return its [`TermInfo`], decoded from its block.
    ///
    /// Finds the term's block through the block index and scans the block
    /// (Issue #550), see the type's documentation.
    ///
    /// Returns `None` if `term` is not present in the dictionary.
    pub fn get(&self, term: &str) -> Option<TermInfo> {
        let entry = self.entry(term);
        // A dictionary's blocks and entries are well formed (see the type's
        // documentation), so a lookup never meets a malformed one.
        debug_assert!(entry.is_ok(), "{entry:?}");
        entry.ok()?
    }

    /// Whether `term` is a key of the dictionary, without decoding its
    /// [`TermInfo`].
    pub fn contains_key(&self, term: &str) -> bool {
        let found = self
            .block_index
            .locate(&self.block_section, term.as_bytes());
        debug_assert!(found.is_ok(), "{found:?}");
        matches!(found, Ok(Some(_)))
    }

    /// The body of [`Self::get`].
    fn entry(&self, term: &str) -> Result<Option<TermInfo>> {
        let Some((block, inner)) = self
            .block_index
            .locate(&self.block_section, term.as_bytes())?
        else {
            return Ok(None);
        };
        let (reader, _) =
            block_reader::BlockReader::read(&self.block_section, self.block_index.start(block))?;
        reader.term_info(inner).map(Some)
    }

    /// Iterate `(term, term_info)` pairs in ascending term order, each
    /// decoded from the BlockSection by a cursor (Issue #550).
    pub fn iter(&self) -> impl Iterator<Item = (String, TermInfo)> + '_ {
        self.walk("", |_| true)
    }

    /// A cursor at the first key at or above `target`, which walks the keys
    /// in ascending order over the BlockSection (Issue #550).
    ///
    /// Finds the block through the block index, as [`Self::get`] does, and
    /// decodes that block's keys up to the target. A key's entry is decoded
    /// only when the cursor is asked for it.
    ///
    /// # Arguments
    ///
    /// * `target` - The full dictionary key (e.g. `"field:term"`), or a
    ///   prefix of the keys to walk.
    ///
    /// # Errors
    ///
    /// [`LaurusError::Index`] when a block it reads is malformed, which a
    /// dictionary's blocks never are (see the type's documentation).
    pub(crate) fn seek(&self, target: &str) -> Result<TermCursor> {
        TermCursor::seek(
            self.block_section.clone(),
            Arc::clone(&self.block_index),
            self.total_term_count,
            target.as_bytes(),
        )
    }

    /// The `(term, term_info)` pairs from the first term at or above `start`
    /// on, in ascending order, while `keep` holds for the term.
    fn walk<'d>(
        &'d self,
        start: &str,
        mut keep: impl FnMut(&str) -> bool + 'd,
    ) -> impl Iterator<Item = (String, TermInfo)> + 'd {
        let cursor = self.seek(start);
        // A dictionary's blocks and entries are well formed (see the type's
        // documentation), so a walk never meets a malformed one.
        debug_assert!(cursor.is_ok(), "{:?}", cursor.as_ref().err());
        let mut cursor = cursor.ok();
        std::iter::from_fn(move || {
            let walking = cursor.as_mut()?;
            let key = walking.key().filter(|key| keep(key))?.to_string();
            let entry = walking.term_info();
            debug_assert!(entry.is_ok(), "{entry:?}");
            let Ok(info) = entry else {
                cursor = None;
                return None;
            };
            // A failed advance leaves the cursor past the last key, so the
            // walk ends after this entry.
            let advanced = walking.advance();
            debug_assert!(advanced.is_ok(), "{advanced:?}");
            Some((key, info))
        })
    }

    /// Collect the `(term, term_info)` pairs whose term begins with
    /// `prefix`, in ascending term order, walking from the prefix with a
    /// cursor (Issue #550).
    pub fn find_prefix(&self, prefix: &str) -> Vec<(String, TermInfo)> {
        self.walk(prefix, |term| term.starts_with(prefix)).collect()
    }

    /// Collect the `(term, term_info)` pairs in the half-open range
    /// `[start, end)`, in ascending term order, walking from `start` with a
    /// cursor (Issue #550).
    pub fn find_range(&self, start: &str, end: &str) -> Vec<(String, TermInfo)> {
        if start >= end {
            return Vec::new();
        }
        self.walk(start, |term| term < end).collect()
    }

    /// Total number of terms in the dictionary.
    pub fn len(&self) -> u64 {
        self.total_term_count
    }

    /// Returns `true` if the dictionary contains no terms.
    pub fn is_empty(&self) -> bool {
        self.total_term_count == 0
    }

    /// Number of blocks in the dictionary's BlockSection.
    pub fn block_count(&self) -> u32 {
        self.block_count
    }

    /// Read the dictionary from storage.
    ///
    /// Format (`LTDD` layout):
    ///
    /// ```text
    /// [magic:              u32 = 0x4C544444 "LTDD"]
    /// [version:            u32 = 1 | 2 | 3 | 4]
    /// [fst_bytes_len:      u32]
    /// [fst_bytes:          u8 × fst_bytes_len]
    /// [block_section_len:  u32]
    /// [block_section:      u8 × block_section_len]
    /// [total_term_count:   u64]
    /// [block_count:        u32]
    /// [reserved:           u32 = 0]
    /// ```
    ///
    /// Rejects legacy `STDC` (sorted) / `HTDC` (hash) magic numbers
    /// with an explicit error — pre-release semantics apply.
    ///
    /// Checks the bytes once, keeping no term (Issue #550): the checksum
    /// (Issue #1214), the FST's header, then, in one pass over the
    /// BlockSection, every block's parts, every key (valid UTF-8, strictly
    /// ascending), every entry (as a lookup decodes it, block-max entries
    /// included), the term count, and that the FST maps each block's last
    /// key to the block's start. Lookups and walks then read the bytes
    /// without failing.
    ///
    /// The FST and the BlockSection are copied into the heap.
    pub fn read_from_storage<R: StorageInput>(reader: &mut StructReader<R>) -> Result<Self> {
        Self::read_from_storage_inner(reader, None, None)
    }

    /// Read the dictionary of a segment that holds `max_docs` documents
    /// (Issue #1235), copying the FST and the BlockSection into the heap.
    ///
    /// On top of [`Self::read_from_storage`]'s checks, a term is rejected
    /// as corruption when:
    ///
    /// - its `doc_frequency` exceeds `max_docs`. The frequency is the
    ///   term's posting count, and a posting list cannot hold more postings
    ///   than its segment has documents (see
    ///   `PostingList::decode_soa_for_segment`) — `max_docs` counts deleted
    ///   documents too, which stay in the postings until the reader filters
    ///   them out;
    /// - its key lacks the `:` between field and term. Every segment writer
    ///   keys the dictionary by `"<field>:<term>"`.
    ///
    /// Both hold only for a segment's dictionary. A dictionary read on its
    /// own knows no document count, and its keys are free-form — the tests
    /// here use plain words such as `"apple"` — so
    /// [`Self::read_from_storage`] applies neither.
    pub(crate) fn read_from_storage_for_segment<R: StorageInput>(
        reader: &mut StructReader<R>,
        max_docs: u64,
    ) -> Result<Self> {
        Self::read_from_storage_inner(reader, Some(max_docs), None)
    }

    /// Read the dictionary of a segment that holds `max_docs` documents from
    /// `input`, its mapped `.dict`, in place (Issue #550), with the checks of
    /// [`Self::read_from_storage_for_segment`].
    ///
    /// When `input` lends the whole file as one slice (a file `FileStorage`
    /// maps, loose or a part of a compound container over one), the
    /// dictionary reads the FST and the BlockSection where they lie: it holds
    /// `input` instead of a copy, and holds `keep` for as long as any of its
    /// bytes can be read, through the dictionary or a cursor. `keep` is the
    /// segment's lease, which keeps the segment's files until then.
    /// Otherwise the bytes are copied and `keep` is dropped. The checks and
    /// the errors are the same either way.
    pub(crate) fn read_from_input_for_segment<K: Send + 'static>(
        input: Box<dyn StorageInput>,
        max_docs: u64,
        keep: K,
    ) -> Result<Self> {
        Self::read_from_input(input, Some(max_docs), keep)
    }

    /// Read a dictionary from `input`, in place when it lends the whole
    /// file, holding `keep` then (see [`Self::read_from_input_for_segment`]);
    /// `max_docs` as in [`Self::read_from_storage_inner`].
    fn read_from_input<K: Send + 'static>(
        input: Box<dyn StorageInput>,
        max_docs: Option<u64>,
        keep: K,
    ) -> Result<Self> {
        match content_in_place(input, keep)? {
            Content::InPlace(file) => {
                let mut reader = StructReader::new(BytesInput::new(file.clone()))?;
                Self::read_from_storage_inner(&mut reader, max_docs, Some(&file))
            }
            Content::Input(input) => {
                Self::read_from_storage_inner(&mut StructReader::new(input)?, max_docs, None)
            }
        }
    }

    /// The body of [`Self::read_from_storage`],
    /// [`Self::read_from_storage_for_segment`] and
    /// [`Self::read_from_input_for_segment`]; `max_docs` is the segment's
    /// document count when the dictionary belongs to one, and `file` the
    /// whole file `reader` reads, when the dictionary reads it in place.
    fn read_from_storage_inner<R: StorageInput>(
        reader: &mut StructReader<R>,
        max_docs: Option<u64>,
        file: Option<&Bytes>,
    ) -> Result<Self> {
        let magic = reader.read_u32()?;
        match magic {
            MAGIC_LTDD => {} // proceed
            LEGACY_MAGIC_STDC | LEGACY_MAGIC_HTDC => {
                return Err(LaurusError::index(
                    "Unsupported legacy term dictionary format. Rebuild required.",
                ));
            }
            _ => {
                return Err(LaurusError::index(format!(
                    "Invalid term dictionary magic: 0x{magic:08X}"
                )));
            }
        }

        let version = reader.read_u32()?;
        // The posting formats this build reads (v4 since Issue #1929); a
        // build from before one refuses it here rather than misreading it.
        if !matches!(version, 1..=4) {
            return Err(LaurusError::index(format!(
                "Unsupported BlockTermDictionary version: {version}"
            )));
        }

        let fst_bytes_len = reader.read_u32()? as usize;
        let fst_bytes = read_part(reader, file, fst_bytes_len)?;

        let block_section_len = reader.read_u32()? as usize;
        let block_section = read_part(reader, file, block_section_len)?;

        let total_term_count = reader.read_u64()?;
        let block_count = reader.read_u32()?;
        let _reserved = reader.read_u32()?;
        // Checked before anything is decoded, so corrupted bytes never reach
        // the FST or the BlockSection decoder (Issue #1214).
        reader.expect_checksum("term dictionary")?;

        // Built only once `block_count` is known, which its header is
        // checked against first (Issue #1224).
        check_fst_header(&fst_bytes, block_count)?;
        let fst = FstMap::new(fst_bytes).map_err(|e| {
            LaurusError::index(format!("FST parse error: {e} — segment is corrupted"))
        })?;

        // Every term costs at least its 4-byte block-max offset, so the
        // count cannot exceed a quarter of the BlockSection (Issue #1220).
        let expected_terms = checked_capacity_u64(
            total_term_count,
            4,
            block_section.len() as u64,
            "term dictionary term count",
        )?;

        // Check every block and every entry, and build the block index, by
        // streaming the BlockSection once, keeping no term; check that the
        // FST agrees with each block as it ends (Issue #550).
        let mut fst_check = FstCheck::new(&fst, block_count);
        let block_index = check_blocks(
            &block_section,
            block_count,
            expected_terms,
            max_docs,
            |block, last, start| fst_check.block(block, last, start),
        )?;
        fst_check.finish()?;

        Ok(BlockTermDictionary {
            fst: Arc::new(fst),
            block_section,
            block_index: Arc::new(block_index),
            total_term_count,
            block_count,
            posting_format_version: version,
        })
    }

    /// Return the on-disk posting-list format version implied by this
    /// dictionary (#503): 1 to 4, of which a new dictionary records 4, the
    /// format without the skip table (Issue #1929). Readers decode each
    /// posting list by this value.
    pub fn posting_format_version(&self) -> u32 {
        self.posting_format_version
    }

    /// Write the dictionary to storage in the `LTDD` layout.
    /// See [`Self::read_from_storage`] for the byte layout.
    pub fn write_to_storage<W: StorageOutput>(&self, writer: &mut StructWriter<W>) -> Result<()> {
        writer.write_u32(MAGIC_LTDD)?;
        // Stamp the version this dictionary actually carries rather than
        // a literal. Fresh builds set it to the current format in
        // `build()`; a dictionary loaded from disk keeps whatever its
        // segment was written with, so re-serialising one can never
        // claim a newer format than its sibling `.post` file holds
        // (#553).
        //
        // v1 = no on-disk skip levels; v2 = skip table per posting list
        // (#503); v3 = weights section gated by `any_weights` (#553);
        // v4 = v3 without the skip table (Issue #1929).
        writer.write_u32(self.posting_format_version)?;

        let fst_bytes = self.fst.as_fst().as_inner();
        writer.write_u32(
            u32::try_from(fst_bytes.len())
                .map_err(|_| LaurusError::index("FST bytes length exceeds u32::MAX"))?,
        )?;
        writer.write_raw(fst_bytes)?;

        writer.write_u32(
            u32::try_from(self.block_section.len())
                .map_err(|_| LaurusError::index("BlockSection length exceeds u32::MAX"))?,
        )?;
        writer.write_raw(&self.block_section)?;

        writer.write_u64(self.total_term_count)?;
        writer.write_u32(self.block_count)?;
        writer.write_u32(0)?; // reserved

        Ok(())
    }

    /// Get aggregate statistics about the dictionary.
    ///
    /// Walks the dictionary once to compute term-length statistics and
    /// frequency totals. `memory_size` reports the encoded size of the
    /// FST plus the BlockSection in bytes.
    pub fn stats(&self) -> DictionaryStats {
        let term_count = self.total_term_count as usize;

        let mut total_term_length = 0usize;
        let mut total_doc_frequency = 0u64;
        let mut total_term_frequency = 0u64;

        // A cursor decoding each term's frequencies alone (Issue #550).
        let walk = self.seek("").and_then(|mut cursor| {
            while let Some(term) = cursor.key() {
                total_term_length += term.len();
                let frequencies = cursor.frequencies()?;
                // Saturating: on-disk statistics a corrupt segment can push
                // past u64 (Issue #1224).
                total_doc_frequency = total_doc_frequency.saturating_add(frequencies.doc_frequency);
                total_term_frequency =
                    total_term_frequency.saturating_add(frequencies.total_frequency);
                cursor.advance()?;
            }
            Ok(())
        });
        // A dictionary's blocks and entries are well formed (see the type's
        // documentation), so the walk never fails.
        debug_assert!(walk.is_ok(), "{walk:?}");

        let avg_term_length = if term_count > 0 {
            total_term_length as f64 / term_count as f64
        } else {
            0.0
        };

        let memory_size = self.fst.as_fst().as_inner().len() + self.block_section.len();

        DictionaryStats {
            term_count,
            memory_size,
            avg_term_length,
            total_doc_frequency,
            total_term_frequency,
        }
    }
}

/// Builder for creating term dictionaries.
pub struct TermDictionaryBuilder {
    terms: BTreeMap<String, TermInfo>,
}

impl TermDictionaryBuilder {
    /// Create a new builder.
    pub fn new() -> Self {
        TermDictionaryBuilder {
            terms: BTreeMap::new(),
        }
    }

    /// Add a term with its info.
    pub fn add_term(&mut self, term: String, info: TermInfo) {
        self.terms.insert(term, info);
    }

    /// Build a [`BlockTermDictionary`] (Lucene BlockTreeTerms-style,
    /// Issue [#487](https://github.com/mosuka/laurus/issues/487)).
    ///
    /// Splits the sorted term map into 128-term blocks, encodes each
    /// block via `builder::encode_block_into`, and indexes the
    /// blocks' last terms in an FST keyed by block byte offset.
    ///
    /// Returns an empty dictionary (no FST keys, empty BlockSection)
    /// for an empty builder.
    pub fn build(self) -> Result<BlockTermDictionary> {
        let total_term_count = self.terms.len() as u64;

        if self.terms.is_empty() {
            // Build an empty FST so that the dictionary can be written like
            // any other.
            let fst_builder = fst::MapBuilder::memory();
            let bytes = fst_builder
                .into_inner()
                .map_err(|e| LaurusError::index(format!("FST finish error: {e}")))?;
            let fst = FstMap::new(Bytes::from(bytes))
                .map_err(|e| LaurusError::index(format!("FST construct error: {e}")))?;
            return Ok(BlockTermDictionary {
                fst: Arc::new(fst),
                block_section: Bytes::new(),
                block_index: Arc::new(block_index::BlockIndex::default()),
                total_term_count: 0,
                block_count: 0,
                // Fresh builds always emit the latest format (#503).
                posting_format_version: POSTING_FORMAT_VERSION,
            });
        }

        // BTreeMap iteration is already ascending key order.
        let entries: Vec<(String, TermInfo)> = self.terms.into_iter().collect();

        let mut block_section: Vec<u8> = Vec::new();
        let mut fst_builder = fst::MapBuilder::memory();
        let mut block_count: u32 = 0;

        // The block index is built while the blocks are encoded, so the
        // BlockSection is not walked again.
        let mut index = block_index::BlockIndex::with_capacity(
            entries.len().div_ceil(term_info_block::BLOCK_TERM_COUNT),
        );

        // Each entry's block-max entries keep the rules loading checks, so
        // that a built dictionary's lookups never fail either (Issue #550).
        for (term, info) in &entries {
            let mut rules = block_max_data::EntryRules::default();
            for entry in &info.block_max {
                if let Some(rule) = rules.violation(entry) {
                    return Err(LaurusError::index(format!(
                        "term dictionary: term {term:?} has block-max entries that cannot be \
                         written: {rule}"
                    )));
                }
            }
        }

        for (block, chunk) in entries
            .chunks(term_info_block::BLOCK_TERM_COUNT)
            .enumerate()
        {
            let block_offset = block_section.len() as u64;

            let term_byte_refs: Vec<&[u8]> = chunk.iter().map(|(t, _)| t.as_bytes()).collect();
            let fixed_infos: Vec<term_info_block::FixedTermInfo> = chunk
                .iter()
                .map(|(_, info)| term_info_block::FixedTermInfo {
                    posting_offset: info.posting_offset,
                    posting_length: info.posting_length,
                    doc_frequency: info.doc_frequency,
                    total_frequency: info.total_frequency,
                    max_score_factor: info.max_score_factor,
                })
                .collect();
            let block_max_per_term: Vec<Vec<BlockMax>> = chunk
                .iter()
                .map(|(_, info)| info.block_max.clone())
                .collect();

            builder::encode_block_into(
                &mut block_section,
                &term_byte_refs,
                &fixed_infos,
                &block_max_per_term,
            );

            let last_term = chunk.last().expect("chunk non-empty").0.as_bytes();
            let first_ordinal = block * term_info_block::BLOCK_TERM_COUNT;
            index.push(last_term, block_offset as usize, first_ordinal as u64)?;

            fst_builder
                .insert(last_term, block_offset)
                .map_err(|e| LaurusError::index(format!("FST insert error: {e}")))?;
            block_count += 1;
        }

        let fst_bytes = fst_builder
            .into_inner()
            .map_err(|e| LaurusError::index(format!("FST finish error: {e}")))?;
        let fst = FstMap::new(Bytes::from(fst_bytes))
            .map_err(|e| LaurusError::index(format!("FST construct error: {e}")))?;

        Ok(BlockTermDictionary {
            fst: Arc::new(fst),
            block_section: Bytes::from(block_section),
            block_index: Arc::new(index),
            total_term_count,
            block_count,
            // Fresh builds always emit the latest format (#503).
            posting_format_version: POSTING_FORMAT_VERSION,
        })
    }

    /// Get the current number of terms.
    pub fn len(&self) -> usize {
        self.terms.len()
    }

    /// Check if empty.
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }
}

impl Default for TermDictionaryBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// The next `len` bytes `reader` reads, which its checksum covers either
/// way: a part of `file`, the whole file `reader` reads, when the
/// dictionary reads it in place (Issue #550), or a copy.
///
/// # Errors
///
/// Returns an error if fewer than `len` bytes are left, as
/// [`StructReader::read_raw`] does.
fn read_part<R: StorageInput>(
    reader: &mut StructReader<R>,
    file: Option<&Bytes>,
    len: usize,
) -> Result<Bytes> {
    let Some(file) = file else {
        return reader.read_raw(len).map(Bytes::from);
    };
    let start = usize::try_from(reader.position())
        .map_err(|_| LaurusError::index("term dictionary: offset exceeds usize::MAX"))?;
    // Hashes the bytes where they lie and moves past them.
    reader.read_raw_with(len, |_| ())?;
    match start.checked_add(len) {
        Some(end) if end <= file.len() => Ok(file.slice(start..end)),
        _ => Err(LaurusError::index(format!(
            "term dictionary: {len} bytes at offset {start} lie past the end of its \
             {}-byte file",
            file.len()
        ))),
    }
}

/// Check the two header fields `fst::Map::new` trusts, before it sees the
/// bytes (Issue #1224).
///
/// fst 0.4 reads a root address and a key count from the FST's trailer and
/// narrows both to `usize`, panicking on a 32-bit target when either
/// exceeds `usize::MAX`; on any target it accepts a non-zero root address
/// without a range check. This reads the trailer the same way
/// (`fst::raw::Fst::new`): the root address and the key count are the last
/// two `u64`s, before a CRC32 from version 3 on.
///
/// - The root node is written last, so its address lies inside the bytes.
/// - The dictionary adds one key per block — the block's last term — so the
///   key count equals `block_count` exactly.
///
/// Input that fst rejects by itself — shorter than its 36-byte minimum, or
/// of an unknown version — is left to fst's own error.
///
/// # Errors
///
/// [`LaurusError::Index`] when the root address lies outside the FST or
/// the key count differs from `block_count`.
fn check_fst_header(bytes: &[u8], block_count: u32) -> Result<()> {
    const FST_MIN_LEN: usize = 36;
    if bytes.len() < FST_MIN_LEN {
        return Ok(());
    }
    let read_u64 = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    let end = match read_u64(0) {
        1 | 2 => bytes.len(),
        3 => bytes.len() - 4,
        _ => return Ok(()),
    };
    let root_addr = read_u64(end - 8);
    if root_addr >= bytes.len() as u64 {
        return Err(LaurusError::index(format!(
            "term dictionary: FST root address {root_addr} lies outside its {} bytes — segment \
             is corrupted",
            bytes.len()
        )));
    }
    let key_count = read_u64(end - 16);
    if key_count != u64::from(block_count) {
        return Err(LaurusError::index(format!(
            "term dictionary: FST holds {key_count} keys but the header declares {block_count} \
             blocks — segment is corrupted"
        )));
    }
    Ok(())
}

/// Checks that the FST maps each block's last term to where the block
/// starts, as the writer builds it, one block at a time as loading reads
/// them (Issue #550).
///
/// Lookups go through the block index, which is built from the blocks
/// themselves, so the FST is only written again. Without this check, an
/// FST that disagrees with the blocks would go unnoticed and be written
/// again as it is. The header check matched the key count the FST's
/// trailer declares to the block count, but fst does not check that count
/// against the keys it holds, so the keys are counted here too.
struct FstCheck<'f> {
    /// The FST's entries, in key order.
    stream: fst::map::Stream<'f>,
    /// The block count the dictionary's header declares.
    block_count: u32,
}

impl<'f> FstCheck<'f> {
    /// A check of `fst` against a BlockSection of `block_count` blocks.
    fn new(fst: &'f FstMap<Bytes>, block_count: u32) -> Self {
        Self {
            stream: fst.stream(),
            block_count,
        }
    }

    /// Check the FST's next entry against block `block`, which ends with
    /// `last` and starts at `start`.
    ///
    /// # Errors
    ///
    /// [`LaurusError::Index`] when the entry is not `last` mapped to
    /// `start`, or the FST holds no more entries.
    fn block(&mut self, block: usize, last: &[u8], start: usize) -> Result<()> {
        use fst::Streamer;

        let Some((key, value)) = self.stream.next() else {
            return Err(LaurusError::index(format!(
                "term dictionary: the FST holds {block} keys for {} blocks — segment is \
                 corrupted",
                self.block_count
            )));
        };
        if key != last || value != start as u64 {
            return Err(LaurusError::index(format!(
                "term dictionary: the FST maps {:?} to offset {value}, where block {block} ends \
                 with {:?} and starts at offset {start} — segment is corrupted",
                String::from_utf8_lossy(key),
                String::from_utf8_lossy(last)
            )));
        }
        Ok(())
    }

    /// Check that the FST holds no entry past the blocks.
    ///
    /// # Errors
    ///
    /// [`LaurusError::Index`] when it does.
    fn finish(mut self) -> Result<()> {
        use fst::Streamer;

        match self.stream.next() {
            Some((key, value)) => Err(LaurusError::index(format!(
                "term dictionary: the FST maps {:?} to offset {value}, past the {} blocks — \
                 segment is corrupted",
                String::from_utf8_lossy(key),
                self.block_count
            ))),
            None => Ok(()),
        }
    }
}

/// The dictionary blocks the lookups on this thread have scanned since the
/// last call, for tests (Issue #550).
#[cfg(test)]
pub(crate) fn take_block_scans() -> usize {
    block_index::test_hooks::take_block_scans()
}

/// Stream the BlockSection bytes once, checking every block and every entry
/// and building the block index of a freshly-loaded [`BlockTermDictionary`],
/// keeping no term (Issue #550).
///
/// Each entry is checked as a lookup or a walk decodes it, so that neither
/// fails afterwards: the key is valid UTF-8 and above the previous one, and
/// the entry's fixed fields and block-max entries decode. `on_block` is
/// called with each block's number, last key and start as the block ends.
///
/// `max_docs` is the document count of the segment the dictionary belongs
/// to, if any; see [`BlockTermDictionary::read_from_storage_for_segment`]
/// for the checks it enables.
///
/// # Errors
///
/// Returns an error when a block fails to parse or decode, when the terms
/// are not strictly ascending, when a term fails a `max_docs` check, when
/// `on_block` fails, or when the BlockSection yields a different number of
/// terms than `total_term_count`, the header's count.
fn check_blocks(
    block_section: &[u8],
    block_count: u32,
    total_term_count: usize,
    max_docs: Option<u64>,
    mut on_block: impl FnMut(usize, &[u8], usize) -> Result<()>,
) -> Result<block_index::BlockIndex> {
    // Every block holds a term, and the term count is bounded by the
    // BlockSection, as the header's block count is not.
    let mut index =
        block_index::BlockIndex::with_capacity((block_count as usize).min(total_term_count));
    // The key read last, and how many keys were read.
    let mut previous: Vec<u8> = Vec::new();
    let mut read = 0usize;
    // The block of the key read last: its start and its first key's ordinal.
    let mut open: Option<(usize, usize)> = None;
    let mut close = |index: &mut block_index::BlockIndex,
                     (start, first): (usize, usize),
                     last: &[u8]|
     -> Result<()> {
        index.push(last, start, first as u64)?;
        on_block(index.len() - 1, last, start)
    };

    let mut iter = block_reader::BlockSectionIter::new(block_section, block_count);
    // A block that fails to parse is reported with its own cause (Issue
    // #1224).
    while let Some((key, fixed, start)) = iter.next_checked()? {
        if let Some(block) = open
            && block.0 != start
        {
            close(&mut index, block, &previous)?;
            open = None;
        }
        let block = *open.get_or_insert((start, read));
        debug_assert_eq!(block.0, start);
        // The writer emits each key once, in ascending order, within and
        // across blocks. The block index and the cursor find a term by its
        // order, and a repeated key would be found once while a walk still
        // yielded both (Issue #1235).
        if read > 0 && previous.as_slice() >= key.as_bytes() {
            return Err(LaurusError::index(format!(
                "term dictionary: terms {:?} then {key:?} are not in ascending order — segment \
                 is corrupted",
                String::from_utf8_lossy(&previous)
            )));
        }
        if let Some(max_docs) = max_docs {
            if fixed.doc_frequency > max_docs {
                return Err(LaurusError::index(format!(
                    "term dictionary: term {key:?} declares {} documents but the segment holds \
                     only {max_docs} documents — segment is corrupted",
                    fixed.doc_frequency
                )));
            }
            if !key.contains(':') {
                return Err(LaurusError::index(format!(
                    "term dictionary: key {key:?} has no field separator — segment is corrupted"
                )));
            }
        }
        previous.clear();
        previous.extend_from_slice(key.as_bytes());
        read += 1;
    }
    if let Some(block) = open {
        close(&mut index, block, &previous)?;
    }

    // The writer records exactly the terms it encodes, so a count that
    // disagrees with the terms read means the header or the section is
    // corrupt. A dictionary loaded short would lack its later terms — and a
    // merge walking it would drop them for good (Issue #1220).
    if read != total_term_count {
        return Err(LaurusError::index(format!(
            "term dictionary: read {read} terms but the header declares {total_term_count} — \
             segment is corrupted"
        )));
    }
    Ok(index)
}

/// Dictionary statistics.
#[derive(Debug, Clone)]
pub struct DictionaryStats {
    /// Number of terms.
    pub term_count: usize,
    /// Total size in memory (bytes).
    pub memory_size: usize,
    /// Average term length.
    pub avg_term_length: f64,
    /// Total document frequency.
    pub total_doc_frequency: u64,
    /// Total term frequency.
    pub total_term_frequency: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::Storage;

    use crate::storage::memory::MemoryStorage;
    use crate::storage::memory::MemoryStorageConfig;
    use std::sync::Arc;

    fn create_test_term_info(offset: u64) -> TermInfo {
        TermInfo::new(offset, 100, 5, 20)
    }

    #[test]
    fn test_dictionary_builder_basic() {
        let mut builder = TermDictionaryBuilder::new();
        assert!(builder.is_empty());

        builder.add_term("test".to_string(), create_test_term_info(0));
        assert_eq!(builder.len(), 1);

        let dict = builder.build().unwrap();
        assert_eq!(dict.len(), 1);
        assert!(dict.get("test").is_some());
    }

    // ----- Posting format version (#553) -----

    /// Copy a dictionary file, overwriting only its `version` header
    /// field.
    ///
    /// Everything after the header is version-independent, so a body
    /// written by the current code with an older stamp is byte-identical
    /// to what that older release produced — which is what makes this a
    /// genuine backward-compatibility fixture rather than a re-encoding.
    /// The footer is recomputed, since `read_from_storage` verifies it.
    ///
    /// # Arguments
    ///
    /// * `storage` - Storage holding both files.
    /// * `src` - Path of the file to copy.
    /// * `dst` - Path to write the restamped copy to.
    /// * `version` - Version number to stamp.
    fn stamp_version(storage: &Arc<MemoryStorage>, src: &str, dst: &str, version: u32) {
        use std::io::{Read, Write};

        let mut bytes = Vec::new();
        {
            let mut input = storage.open_input(src).unwrap();
            input.read_to_end(&mut bytes).unwrap();
        }
        // [magic: u32][version: u32], little-endian per `StructWriter`.
        bytes[4..8].copy_from_slice(&version.to_le_bytes());
        crate::storage::structured::restamp_footer(&mut bytes);
        {
            let mut output = storage.create_output(dst).unwrap();
            output.write_all(&bytes).unwrap();
            output.flush_and_sync().unwrap();
            output.close().unwrap();
        }
    }

    /// #553 — the `.dict` header version is what tells the reader which
    /// `.post` decoder to use, so a fresh build must stamp the current
    /// version and a round trip must carry it back unchanged.
    ///
    /// Nothing asserted this value before, which is how the two version
    /// gates could have drifted apart unnoticed.
    #[test]
    fn fresh_dictionary_stamps_and_round_trips_posting_format_v4() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut builder = TermDictionaryBuilder::new();
        builder.add_term("alpha".to_string(), create_test_term_info(0));
        builder.add_term("beta".to_string(), create_test_term_info(100));
        let dict = builder.build().unwrap();

        // v4 since Issue #1929: the posting format without the skip table.
        assert_eq!(
            dict.posting_format_version(),
            4,
            "fresh builds must emit the current posting format"
        );

        let path = "dict_v4.bin";
        {
            let output = storage.create_output(path).unwrap();
            let mut writer = StructWriter::new(output);
            dict.write_to_storage(&mut writer).unwrap();
            writer.close().unwrap();
        }
        let loaded = load_both(storage.as_ref(), path, None).unwrap();

        assert_eq!(loaded.posting_format_version(), 4);
        assert!(loaded.get("alpha").is_some());
        assert!(loaded.get("beta").is_some());
    }

    /// #553 — an existing v2 dictionary must keep loading and must keep
    /// reporting **2**, so its sibling `.post` file is decoded with the
    /// v2 decoder rather than a newer one.
    ///
    /// This is the backward-compatibility guarantee for every index
    /// written before this change. `index-interop` CI cannot cover it —
    /// both of its jobs build the same commit, so it tests platforms,
    /// not versions.
    #[test]
    fn v2_dictionary_still_loads_and_reports_v2() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut builder = TermDictionaryBuilder::new();
        builder.add_term("gamma".to_string(), create_test_term_info(0));
        let dict = builder.build().unwrap();

        // Rewrite the version field in place: everything after the
        // header is version-independent, so a body written now with a v2
        // stamp is byte-identical to what a v2 release produced.
        let path = "dict_v2.bin";
        {
            let output = storage.create_output(path).unwrap();
            let mut writer = StructWriter::new(output);
            dict.write_to_storage(&mut writer).unwrap();
            writer.close().unwrap();
        }
        let patched = "dict_v2_patched.bin";
        stamp_version(&storage, path, patched, 2);

        let loaded = load_both(storage.as_ref(), patched, None).unwrap();

        assert_eq!(
            loaded.posting_format_version(),
            2,
            "a v2 dictionary must not be silently promoted to a newer version"
        );
        assert!(loaded.get("gamma").is_some());

        // Re-serialising it must keep the v2 stamp. Writing a literal
        // here instead of the carried version would tell the reader to
        // use a newer posting decoder on a sibling `.post` file that is
        // still v2 — a silent misparse, and the reason
        // `write_to_storage` stamps `self.posting_format_version`.
        let rewritten = "dict_v2_rewritten.bin";
        {
            let output = storage.create_output(rewritten).unwrap();
            let mut writer = StructWriter::new(output);
            loaded.write_to_storage(&mut writer).unwrap();
            writer.close().unwrap();
        }
        let again = load_both(storage.as_ref(), rewritten, None).unwrap();
        assert_eq!(
            again.posting_format_version(),
            2,
            "re-serialising a v2 dictionary must not promote it to a newer version"
        );
    }

    /// #553 — an unknown version must be rejected rather than assumed
    /// compatible, which is what keeps the exact-match dispatch in
    /// `SegmentReader::postings` sound.
    #[test]
    fn unknown_dictionary_version_is_rejected() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut builder = TermDictionaryBuilder::new();
        builder.add_term("delta".to_string(), create_test_term_info(0));
        let dict = builder.build().unwrap();

        let path = "dict_v99_src.bin";
        {
            let output = storage.create_output(path).unwrap();
            let mut writer = StructWriter::new(output);
            dict.write_to_storage(&mut writer).unwrap();
            writer.close().unwrap();
        }
        // 5 is the first version past the newest, v4 (Issue #1929).
        for version in [5, 99] {
            let patched = format!("dict_v{version}.bin");
            stamp_version(&storage, path, &patched, version);

            let err = load_both(storage.as_ref(), &patched, None).unwrap_err();
            assert!(
                err.to_string()
                    .contains("Unsupported BlockTermDictionary version"),
                "version {version}: unexpected error: {err}"
            );
        }
    }

    // ----- BlockTermDictionary tests (#487 PR1) -----

    fn make_test_term_info_with_block_max(offset: u64, block_max: Vec<BlockMax>) -> TermInfo {
        TermInfo {
            posting_offset: offset,
            posting_length: 100,
            doc_frequency: 5,
            total_frequency: 20,
            max_score_factor: 1.0,
            block_max,
        }
    }

    #[test]
    fn block_dict_empty_builder_yields_empty_dict() {
        let builder = TermDictionaryBuilder::new();
        let dict = builder.build().unwrap();
        assert!(dict.is_empty());
        assert_eq!(dict.len(), 0);
        assert_eq!(dict.block_count(), 0);
        assert!(dict.get("anything").is_none());
        assert_eq!(dict.iter().count(), 0);
    }

    #[test]
    fn block_dict_single_term_round_trip() {
        let mut builder = TermDictionaryBuilder::new();
        builder.add_term("hello".to_string(), create_test_term_info(42));
        let dict = builder.build().unwrap();
        assert_eq!(dict.len(), 1);
        assert_eq!(dict.block_count(), 1);

        let info = dict.get("hello").unwrap();
        assert_eq!(info.posting_offset, 42);
        assert!(dict.get("missing").is_none());
    }

    #[test]
    fn block_dict_get_within_single_block() {
        let mut builder = TermDictionaryBuilder::new();
        for (i, term) in ["apple", "banana", "cherry", "date"].iter().enumerate() {
            builder.add_term(term.to_string(), create_test_term_info(i as u64 * 100));
        }
        let dict = builder.build().unwrap();
        assert_eq!(dict.len(), 4);
        assert_eq!(dict.block_count(), 1);

        for (i, term) in ["apple", "banana", "cherry", "date"].iter().enumerate() {
            assert_eq!(dict.get(term).unwrap().posting_offset, i as u64 * 100);
        }
        assert!(dict.get("aardvark").is_none());
        assert!(dict.get("blueberry").is_none());
        assert!(dict.get("zulu").is_none());
    }

    #[test]
    fn block_dict_iter_yields_in_sorted_order() {
        let mut builder = TermDictionaryBuilder::new();
        for term in ["zulu", "alpha", "mike", "bravo"] {
            builder.add_term(term.to_string(), create_test_term_info(0));
        }
        let dict = builder.build().unwrap();
        let collected: Vec<String> = dict.iter().map(|(t, _)| t.to_string()).collect();
        assert_eq!(collected, vec!["alpha", "bravo", "mike", "zulu"]);
    }

    /// Issue #845, #550: a cursor seeks to the first key `>= target`,
    /// including boundaries, and reads its ordinal and entry; past the last
    /// key it stays there.
    #[test]
    fn a_cursor_seeks_to_the_first_key_at_or_above_a_target() {
        let mut builder = TermDictionaryBuilder::new();
        for (ordinal, term) in ["a:x", "a:y", "b:m", "b:n", "c:z"].into_iter().enumerate() {
            builder.add_term(term.to_string(), create_test_term_info(ordinal as u64));
        }
        let dict = builder.build().unwrap();
        let at = |target: &str| {
            let cursor = dict.seek(target).unwrap();
            (cursor.key().map(str::to_string), cursor.ordinal())
        };

        // Exact hit, in-between miss, prefix boundary, past-the-end.
        assert_eq!(at("a:x"), (Some("a:x".to_string()), 0));
        assert_eq!(
            at("a:xx"),
            (Some("a:y".to_string()), 1),
            "between a:x and a:y"
        );
        assert_eq!(
            at("b:"),
            (Some("b:m".to_string()), 2),
            "field-prefix start of b"
        );
        assert_eq!(at("d:"), (None, 5), "past every term");

        let mut cursor = dict.seek("b:n").unwrap();
        assert_eq!(cursor.term_info().unwrap(), create_test_term_info(3));
        cursor.advance().unwrap();
        assert_eq!((cursor.key(), cursor.ordinal()), (Some("c:z"), 4));
        assert_eq!(cursor.term_info().unwrap(), create_test_term_info(4));
        for _ in 0..2 {
            cursor.advance().unwrap();
            assert_eq!(
                (cursor.key(), cursor.ordinal()),
                (None, 5),
                "stays past the end"
            );
        }
        assert!(cursor.term_info().is_err(), "no entry past the end");
    }

    #[test]
    fn block_dict_multi_block_get_hit_and_miss() {
        // 300 terms → 3 blocks of 128/128/44 (BLOCK_TERM_COUNT = 128).
        let mut builder = TermDictionaryBuilder::new();
        for i in 0..300 {
            builder.add_term(format!("term{i:04}"), create_test_term_info(i as u64));
        }
        let dict = builder.build().unwrap();
        assert_eq!(dict.len(), 300);
        assert_eq!(dict.block_count(), 3);

        // Hits across all blocks.
        for i in [0, 1, 100, 127, 128, 129, 200, 299] {
            let key = format!("term{i:04}");
            assert_eq!(
                dict.get(&key).unwrap().posting_offset,
                i as u64,
                "miss on hit probe {key}"
            );
        }

        // Misses (after, between, before existing keys).
        assert!(dict.get("term0300").is_none());
        assert!(dict.get("term9999").is_none());
        assert!(dict.get("aaa").is_none());
        assert!(dict.get("zzz").is_none());
    }

    #[test]
    fn block_dict_iter_walks_multi_block() {
        let mut builder = TermDictionaryBuilder::new();
        for i in 0..200 {
            builder.add_term(format!("term{i:04}"), create_test_term_info(i as u64));
        }
        let dict = builder.build().unwrap();
        let collected: Vec<(String, u64)> = dict
            .iter()
            .map(|(t, info)| (t.to_string(), info.posting_offset))
            .collect();
        assert_eq!(collected.len(), 200);
        for (i, (term, offset)) in collected.iter().enumerate() {
            assert_eq!(term, &format!("term{i:04}"));
            assert_eq!(*offset, i as u64);
        }
    }

    #[test]
    fn block_dict_find_prefix_within_block() {
        let mut builder = TermDictionaryBuilder::new();
        for term in ["alpha", "apple", "apricot", "axis", "banana"] {
            builder.add_term(term.to_string(), create_test_term_info(0));
        }
        let dict = builder.build().unwrap();

        let ap = dict.find_prefix("ap");
        let ap_terms: Vec<&str> = ap.iter().map(|(t, _)| t.as_str()).collect();
        assert_eq!(ap_terms, vec!["apple", "apricot"]);

        // Empty prefix → all terms.
        let all = dict.find_prefix("");
        assert_eq!(all.len(), 5);

        // No matches.
        let zzz = dict.find_prefix("zzz");
        assert!(zzz.is_empty());
    }

    #[test]
    fn block_dict_find_prefix_across_block_boundary() {
        // Force a prefix to span the block boundary at 128.
        let mut builder = TermDictionaryBuilder::new();
        for i in 0..200 {
            builder.add_term(format!("term{i:04}"), create_test_term_info(i as u64));
        }
        let dict = builder.build().unwrap();
        // "term01" matches term0100..term0199 → 100 entries spanning
        // both blocks (128-term boundary at "term0127"/"term0128").
        let matches = dict.find_prefix("term01");
        assert_eq!(matches.len(), 100);
        assert_eq!(matches[0].0, "term0100");
        assert_eq!(matches[99].0, "term0199");
    }

    #[test]
    fn block_dict_find_range_basic() {
        let mut builder = TermDictionaryBuilder::new();
        for term in ["apple", "banana", "cherry", "date", "fig"] {
            builder.add_term(term.to_string(), create_test_term_info(0));
        }
        let dict = builder.build().unwrap();
        let r = dict.find_range("banana", "fig");
        let r_terms: Vec<&str> = r.iter().map(|(t, _)| t.as_str()).collect();
        assert_eq!(r_terms, vec!["banana", "cherry", "date"]);

        // Empty range when start >= end.
        assert!(dict.find_range("date", "banana").is_empty());
        assert!(dict.find_range("date", "date").is_empty());
    }

    #[test]
    fn block_dict_term_info_with_block_max_round_trip() {
        let mut builder = TermDictionaryBuilder::new();
        let bm = vec![
            BlockMax {
                last_doc_id: 5,
                max_factor: 0.5,
            },
            BlockMax {
                last_doc_id: 10,
                max_factor: 1.5,
            },
        ];
        builder.add_term(
            "hello".to_string(),
            make_test_term_info_with_block_max(99, bm.clone()),
        );
        let dict = builder.build().unwrap();
        let info = dict.get("hello").unwrap();
        assert_eq!(info.posting_offset, 99);
        assert_eq!(info.block_max.len(), 2);
        assert_eq!(info.block_max[0].last_doc_id, 5);
        assert_eq!(info.block_max[1].last_doc_id, 10);
    }

    #[test]
    fn block_dict_clone_shares_storage() {
        let mut builder = TermDictionaryBuilder::new();
        for i in 0..50 {
            builder.add_term(format!("term{i:03}"), create_test_term_info(i as u64));
        }
        let dict = builder.build().unwrap();
        let dict2 = dict.clone();
        assert_eq!(dict.len(), dict2.len());
        assert_eq!(dict.get("term025").unwrap(), dict2.get("term025").unwrap());
        // Arc strong count should be > 1 because of clone.
        assert!(Arc::strong_count(&dict.fst) >= 2);
    }

    #[test]
    fn block_dict_stats() {
        let mut builder = TermDictionaryBuilder::new();
        builder.add_term("short".to_string(), TermInfo::new(0, 50, 1, 1));
        builder.add_term("longer_term".to_string(), TermInfo::new(50, 100, 5, 10));
        builder.add_term(
            "longest_term_here".to_string(),
            TermInfo::new(150, 200, 3, 8),
        );

        let dict = builder.build().unwrap();
        let stats = dict.stats();

        assert_eq!(stats.term_count, 3);
        assert!(stats.avg_term_length > 0.0);
        assert_eq!(stats.total_doc_frequency, 9); // 1 + 5 + 3
        assert_eq!(stats.total_term_frequency, 19); // 1 + 10 + 8
        assert!(stats.memory_size > 0);
    }

    /// Writes a 200-term dictionary to `name` and returns its bytes.
    fn written_dictionary_bytes(storage: &Arc<MemoryStorage>, name: &str) -> Vec<u8> {
        let terms = (0..200u64).map(|i| (format!("term{i:04}"), create_test_term_info(i * 16)));
        dictionary_bytes(storage, name, terms)
    }

    /// Writes a dictionary holding `terms` to `name` and returns its bytes.
    fn dictionary_bytes(
        storage: &Arc<MemoryStorage>,
        name: &str,
        terms: impl IntoIterator<Item = (String, TermInfo)>,
    ) -> Vec<u8> {
        use std::io::Read;

        let mut builder = TermDictionaryBuilder::new();
        for (term, info) in terms {
            builder.add_term(term, info);
        }
        let dict = builder.build().unwrap();
        let output = storage.create_output(name).unwrap();
        let mut writer = StructWriter::new(output);
        dict.write_to_storage(&mut writer).unwrap();
        writer.close().unwrap();

        let mut bytes = Vec::new();
        storage
            .open_input(name)
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        bytes
    }

    /// Writes the 200-term dictionary, lets `patch` edit its bytes, and
    /// loads the result back. The footer is recomputed after the patch, so
    /// the load reaches the check under test rather than the checksum.
    fn load_patched(patch: impl FnOnce(&mut Vec<u8>)) -> Result<BlockTermDictionary> {
        use std::io::Write;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut bytes = written_dictionary_bytes(&storage, "dict.bin");
        patch(&mut bytes);
        crate::storage::structured::restamp_footer(&mut bytes);
        let mut output = storage.create_output("patched.bin").unwrap();
        output.write_all(&bytes).unwrap();
        output.close().unwrap();

        load_both(storage.as_ref(), "patched.bin", None)
    }

    /// Loads dictionary `bytes` as they are, footer untouched.
    fn load_bytes(bytes: &[u8]) -> Result<BlockTermDictionary> {
        use std::io::Write;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut output = storage.create_output("raw.bin").unwrap();
        output.write_all(bytes).unwrap();
        output.close().unwrap();
        load_both(storage.as_ref(), "raw.bin", None)
    }

    /// Loads the dictionary file `name` both ways a dictionary reads one: a
    /// copy of its bytes, and the bytes in place (Issue #550). Checks that
    /// the two read the same dictionary, or fail with the same error, and
    /// returns the one read in place. `max_docs` as in
    /// [`BlockTermDictionary::read_from_storage_inner`].
    fn load_both(
        storage: &dyn Storage,
        name: &str,
        max_docs: Option<u64>,
    ) -> Result<BlockTermDictionary> {
        use crate::storage::in_place::{Content, content_in_place};

        assert!(
            matches!(
                content_in_place(storage.open_input(name).unwrap(), ()).unwrap(),
                Content::InPlace(_)
            ),
            "an in-memory file is read in place"
        );
        let copied = BlockTermDictionary::read_from_storage_inner(
            &mut StructReader::new(storage.open_input(name).unwrap()).unwrap(),
            max_docs,
            None,
        );
        let in_place =
            BlockTermDictionary::read_from_input(storage.open_input(name).unwrap(), max_docs, ());
        match (&copied, &in_place) {
            (Ok(copied), Ok(in_place)) => {
                assert_eq!(copied.len(), in_place.len());
                assert_eq!(
                    copied.posting_format_version(),
                    in_place.posting_format_version()
                );
                assert!(
                    copied.iter().eq(in_place.iter()),
                    "the two reads walk different entries"
                );
            }
            (Err(copied), Err(in_place)) => assert_eq!(copied.to_string(), in_place.to_string()),
            _ => panic!(
                "one read failed and the other did not: copied {:?}, in place {:?}",
                copied.as_ref().err(),
                in_place.as_ref().err()
            ),
        }
        in_place
    }

    /// A flipped byte inside the BlockSection fails the checksum before the
    /// block is decoded (Issue #1214) — the old trailer covered only the
    /// final `reserved` u32.
    #[test]
    fn a_flipped_byte_fails_the_checksum() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut bytes = written_dictionary_bytes(&storage, "dict.bin");
        let at = block_section_start(&bytes) + 3;
        bytes[at] ^= 0x01;
        assert_corrupted(load_bytes(&bytes), "term dictionary: checksum mismatch");
    }

    /// A dictionary written before the footer ends in a 4-byte trailer
    /// holding the CRC of its last write (the `reserved` u32); it still
    /// loads.
    #[test]
    fn a_dictionary_with_a_legacy_trailer_still_loads() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let bytes = written_dictionary_bytes(&storage, "dict.bin");
        let mut legacy = bytes[..bytes.len() - 8].to_vec();
        legacy.extend_from_slice(&crc32fast::hash(&0u32.to_le_bytes()).to_le_bytes());

        let loaded = load_bytes(&legacy).unwrap();
        assert_eq!(loaded.len(), 200);
    }

    /// Stores `total_term_count` into a dictionary file's trailer — the u64
    /// before `block_count`, `reserved` and the 8-byte footer — and loads it
    /// back.
    fn load_with_term_count(total_term_count: u64) -> Result<BlockTermDictionary> {
        load_patched(|bytes| {
            let at = bytes.len() - 24;
            bytes[at..at + 8].copy_from_slice(&total_term_count.to_le_bytes());
        })
    }

    /// Where a written dictionary's BlockSection starts: after the magic,
    /// the version, the FST (a u32 length and its bytes) and the section's
    /// own u32 length.
    fn block_section_start(bytes: &[u8]) -> usize {
        let fst_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        12 + fst_len + 4
    }

    fn assert_corrupted<T>(result: Result<T>, label: &str) {
        match result {
            Ok(_) => panic!("expected a corruption error mentioning {label:?}"),
            Err(LaurusError::Index(msg)) => {
                assert!(msg.contains("corrupted") && msg.contains(label), "{msg}");
            }
            Err(other) => panic!("expected Index error, got {other:?}"),
        }
    }

    /// The term count bounds the block index's capacity, so it is bounded by
    /// the BlockSection before anything is sized from it (Issue #1220).
    #[test]
    fn a_term_count_the_block_section_cannot_hold_is_rejected() {
        assert!(
            load_with_term_count(200).is_ok(),
            "the file as written loads"
        );
        assert_corrupted(load_with_term_count(u64::MAX), "term dictionary term count");
    }

    /// A dictionary must yield every term its header declares. One loaded
    /// short would lack its later terms — and a merge walking it would drop
    /// them for good (Issue #1220).
    #[test]
    fn a_dictionary_yielding_fewer_terms_than_declared_is_rejected() {
        assert_corrupted(load_with_term_count(201), "read 200 terms");
    }

    /// A block that fails to parse fails the load with its own cause, not
    /// with the term-count mismatch its missing terms would cause (Issue
    /// #1224).
    #[test]
    fn a_corrupt_block_fails_the_load_with_its_own_cause() {
        assert!(load_patched(|_| {}).is_ok(), "the file as written loads");
        let result = load_patched(|bytes| {
            let section_at = block_section_start(bytes);
            let (_, second_block_at) =
                block_reader::BlockReader::parse(&bytes[section_at..], 0).unwrap();
            // The second block's term count.
            bytes[section_at + second_block_at] = 0;
        });
        assert_corrupted(result, "declares 0 terms");
    }

    /// An FST root address outside the FST is rejected before the fst
    /// crate, which panics on it on a 32-bit target and does not
    /// range-check it on others (Issue #1224).
    #[test]
    fn an_fst_root_address_outside_the_fst_is_rejected() {
        let result = load_patched(|bytes| {
            let fst_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
            // Version 3: the root address is the u64 before the CRC32.
            let root_at = 12 + fst_len - 4 - 8;
            bytes[root_at..root_at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        });
        assert_corrupted(result, "FST root address");
    }

    /// The FST holds one key per block, so a header declaring another block
    /// count is rejected (Issue #1224).
    #[test]
    fn a_block_count_other_than_the_fsts_key_count_is_rejected() {
        let result = load_patched(|bytes| {
            // block_count: the u32 before `reserved` and the 8-byte footer.
            let at = bytes.len() - 16;
            bytes[at..at + 4].copy_from_slice(&3u32.to_le_bytes());
        });
        assert_corrupted(result, "FST holds 2 keys but the header declares 3 blocks");
    }

    /// Input fst rejects by itself is left to fst, and never read past its
    /// end by the header check (Issue #1224).
    #[test]
    fn the_fst_header_check_leaves_malformed_input_to_fst() {
        for len in [0, 20, 35] {
            assert!(check_fst_header(&vec![0; len], 0).is_ok(), "{len} bytes");
        }
        let mut unknown_version = vec![0; 36];
        unknown_version[0] = 9;
        assert!(check_fst_header(&unknown_version, 0).is_ok());
        assert!(FstMap::new(unknown_version).is_err());
    }

    /// Replaces a written dictionary's FST with one holding `entries`.
    fn replace_fst(bytes: &mut Vec<u8>, entries: &[(&str, u64)]) {
        let fst_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let mut builder = fst::MapBuilder::memory();
        for (key, value) in entries {
            builder.insert(key, *value).unwrap();
        }
        let fst = builder.into_inner().unwrap();
        let mut patched = bytes[..8].to_vec();
        patched.extend_from_slice(&(fst.len() as u32).to_le_bytes());
        patched.extend_from_slice(&fst);
        patched.extend_from_slice(&bytes[12 + fst_len..]);
        *bytes = patched;
    }

    /// Where the second block of a written dictionary starts, within its
    /// BlockSection.
    fn second_block_offset(bytes: &[u8]) -> u64 {
        let (_, second) =
            block_reader::BlockReader::parse(&bytes[block_section_start(bytes)..], 0).unwrap();
        second as u64
    }

    /// Issue #550: a dictionary whose FST does not map each block's last
    /// term to the block's offset is rejected when it is opened. Lookups go
    /// through the block index, which is built from the blocks, so nothing
    /// else would notice the FST disagree with them.
    #[test]
    fn a_dictionary_whose_fst_disagrees_with_its_blocks_is_rejected() {
        // The 200-term dictionary: block 0 ends with `term0127`, block 1 with
        // `term0199`.
        let load_with_fst = |entries: fn(u64) -> [(&'static str, u64); 2]| {
            load_patched(|bytes| {
                let second = second_block_offset(bytes);
                replace_fst(bytes, &entries(second));
            })
        };
        assert!(
            load_with_fst(|second| [("term0127", 0), ("term0199", second)]).is_ok(),
            "an FST built alike loads"
        );
        assert_corrupted(
            load_with_fst(|second| [("term0127", second), ("term0199", 0)]),
            "the FST maps",
        );
        assert_corrupted(
            load_with_fst(|second| [("term0126", 0), ("term0199", second)]),
            "the FST maps",
        );
        // One key, with the FST's trailer claiming two: fst neither counts
        // the keys nor checks its own checksum when it opens an FST, so the
        // header check passes and the walk finds one key short.
        let result = load_patched(|bytes| {
            replace_fst(bytes, &[("term0127", 0)]);
            let fst_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
            // Version 3: the key count is the u64 before the root address and
            // the checksum that end the FST.
            let count_at = 12 + fst_len - 4 - 16;
            bytes[count_at..count_at + 8].copy_from_slice(&2u64.to_le_bytes());
        });
        assert_corrupted(result, "the FST holds 1 keys for 2 blocks");
    }

    // ---- Lookup through the block index (Issue #550) ----------------------

    /// Builds a dictionary holding `terms`, the i-th with posting offset
    /// `i * 16`, and returns it with a copy written and loaded back.
    fn built_and_loaded(terms: &[String]) -> (BlockTermDictionary, BlockTermDictionary) {
        let entries = || {
            terms
                .iter()
                .enumerate()
                .map(|(i, term)| (term.clone(), create_test_term_info(i as u64 * 16)))
        };
        let mut builder = TermDictionaryBuilder::new();
        for (term, info) in entries() {
            builder.add_term(term, info);
        }
        let built = builder.build().unwrap();
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let loaded = load_bytes(&dictionary_bytes(&storage, "dict.bin", entries())).unwrap();
        (built, loaded)
    }

    /// Asserts that `dict` finds the i-th of `terms` with posting offset
    /// `i * 16`, and none of `missing`.
    fn assert_lookups(
        dict: &BlockTermDictionary,
        terms: &[String],
        missing: &[String],
        label: &str,
    ) {
        for (i, term) in terms.iter().enumerate() {
            assert_eq!(
                dict.get(term),
                Some(create_test_term_info(i as u64 * 16)),
                "{label}: {term:?}"
            );
        }
        for key in missing {
            assert_eq!(dict.get(key), None, "{label}: {key:?}");
        }
    }

    /// Issue #550: `get` finds every term with its own `TermInfo`, and no key
    /// between, before or after them, at the term counts around a block's
    /// 128 terms, built in memory and loaded from storage.
    #[test]
    fn get_finds_every_term_and_no_other_key_around_block_boundaries() {
        for count in [0usize, 1, 127, 128, 129, 255, 256, 257, 10_000] {
            let terms: Vec<String> = (0..count).map(|i| format!("body:t{:06}", i * 2)).collect();
            let mut missing: Vec<String> = ["", "a", "body:", "body:t", "body:t999998", "zzz"]
                .into_iter()
                .map(String::from)
                .collect();
            for (i, term) in terms.iter().enumerate() {
                missing.push(format!("body:t{:06}", i * 2 + 1));
                missing.push(format!("{term}\0"));
                missing.push(term[..term.len() - 1].to_string());
            }
            let (built, loaded) = built_and_loaded(&terms);
            assert_lookups(&built, &terms, &missing, &format!("built, {count} terms"));
            assert_lookups(&loaded, &terms, &missing, &format!("loaded, {count} terms"));
        }
    }

    /// Issue #550: blocks whose last terms share their first 16 bytes, all
    /// the block index compares, are told apart by their first terms, and
    /// keys that zero bytes extend, which the index pads alike, are not
    /// confused.
    #[test]
    fn get_tells_apart_blocks_whose_last_terms_share_sixteen_bytes() {
        let long = "x".repeat(20);
        // 400 keys, more than three blocks, that share 25 bytes.
        let mut terms: Vec<String> = (0..400).map(|i| format!("body:{long}{i:04}")).collect();
        terms.extend(
            ["body:y", "body:y\0", "body:y\0\0", "body:y\0\0\u{1}"]
                .into_iter()
                .map(String::from),
        );
        terms.sort();
        let missing: Vec<String> = [
            format!("body:{long}"),
            format!("body:{long}0400"),
            format!("body:{long}0127\0"),
            format!("body:{long}0255\0"),
            "body:x".to_string(),
            "body:y\0\0\0".to_string(),
            "body:y\0\u{1}".to_string(),
        ]
        .into_iter()
        .collect();
        let (built, loaded) = built_and_loaded(&terms);
        assert_lookups(&built, &terms, &missing, "built");
        assert_lookups(&loaded, &terms, &missing, "loaded");
    }

    /// Issue #550: under a field name of 16 bytes or more, every key of the
    /// field shares its first 16 bytes with every other, so the block index
    /// tells none of the field's blocks apart. A lookup still scans one
    /// block, not every block up to the key's.
    #[test]
    fn a_lookup_scans_one_block_under_a_long_field_name() {
        // 10,000 keys over 79 blocks, all sharing "content_japanese".
        let terms: Vec<String> = (0..10_000)
            .map(|i| format!("content_japanese:t{:06}", i * 2))
            .collect();
        let (built, loaded) = built_and_loaded(&terms);
        for (label, dict) in [("built", &built), ("loaded", &loaded)] {
            block_index::test_hooks::take_block_scans();
            for (i, term) in terms.iter().enumerate() {
                assert_eq!(
                    dict.get(term),
                    Some(create_test_term_info(i as u64 * 16)),
                    "{label}: {term:?}"
                );
                let scans = block_index::test_hooks::take_block_scans();
                assert_eq!(scans, 1, "{label}: {term:?} scanned {scans} blocks");
                let between = format!("content_japanese:t{:06}", i * 2 + 1);
                assert_eq!(dict.get(&between), None, "{label}: {between:?}");
                let scans = block_index::test_hooks::take_block_scans();
                assert!(scans <= 1, "{label}: {between:?} scanned {scans} blocks");
            }
        }
    }

    // ---- Cursors (Issue #550) ----------------------------------------------

    /// The term sets the cursor tests run over, each sorted: the term counts
    /// around a block's 128 terms, keys under a field name of 16 bytes or
    /// more, whose blocks the block index cannot tell apart, and keys sharing
    /// 25 bytes next to keys that zero bytes extend.
    fn cursor_term_sets() -> Vec<(String, Vec<String>)> {
        let mut sets: Vec<(String, Vec<String>)> =
            [0usize, 1, 127, 128, 129, 255, 256, 257, 10_000]
                .into_iter()
                .map(|count| {
                    let terms = (0..count).map(|i| format!("body:t{:06}", i * 2)).collect();
                    (format!("{count} terms"), terms)
                })
                .collect();
        sets.push((
            "a long field name".to_string(),
            (0..2_000)
                .map(|i| format!("content_japanese:t{:06}", i * 2))
                .collect(),
        ));
        let long = "x".repeat(20);
        let mut shared: Vec<String> = (0..400).map(|i| format!("body:{long}{i:04}")).collect();
        shared.extend(
            ["body:y", "body:y\0", "body:y\0\0", "body:y\0\0\u{1}"]
                .into_iter()
                .map(String::from),
        );
        shared.sort();
        sets.push(("25 shared bytes".to_string(), shared));
        // Issue #1946: lengths of two bytes, suffixes longer than the 16
        // bytes `advance` copies at once, multibyte characters, and a field
        // that ends at a block's last key.
        sets.push((
            "nested prefixes past 128 bytes".to_string(),
            (1..=200)
                .map(|n| format!("body:{}", "a".repeat(n)))
                .collect(),
        ));
        sets.push((
            "long suffixes".to_string(),
            (0..300)
                .map(|i| format!("body:{i:03}{}", "z".repeat(i % 40)))
                .collect(),
        ));
        let letters = ['a', 'é', 'ê', '日'];
        let mut multibyte: Vec<String> = Vec::new();
        for a in letters {
            for b in letters {
                for c in letters {
                    for d in letters {
                        multibyte.push(format!("body:{a}{b}{c}{d}"));
                    }
                }
            }
        }
        multibyte.sort();
        sets.push(("multibyte siblings".to_string(), multibyte));
        sets.push((
            "a field ending at a block boundary".to_string(),
            (0..term_info_block::BLOCK_TERM_COUNT)
                .map(|i| format!("body:t{i:03}"))
                .chain((0..100).map(|i| format!("title:t{i:03}")))
                .collect(),
        ));
        sets
    }

    /// Keys to seek in a dictionary of `terms`: every term, a key just above
    /// each (the term and a zero byte), the term without its last byte, and
    /// keys before, between and after the fields.
    fn seek_targets(terms: &[String]) -> Vec<String> {
        let mut targets: Vec<String> = ["", "a", "body:", "body:t", "body:y\0\u{1}", "zzz"]
            .into_iter()
            .map(String::from)
            .collect();
        for term in terms {
            targets.push(term.clone());
            targets.push(format!("{term}\0"));
            let mut shorter = term.clone();
            shorter.pop();
            targets.push(shorter);
        }
        targets
    }

    /// Issue #550: a walk over keys whose suffixes take at most 16 bytes
    /// rebuilds them on the fast path of `advance`, which copies a whole 16
    /// bytes into a key buffer kept longer than the key: the slow path is
    /// taken once per block, to enter the next.
    #[test]
    fn a_walk_takes_the_slow_path_only_into_the_next_block() {
        let terms: Vec<String> = (0..10_000).map(|i| format!("body:t{:06}", i * 2)).collect();
        let (built, loaded) = built_and_loaded(&terms);
        for (label, dict) in [("built", &built), ("loaded", &loaded)] {
            let mut cursor = dict.seek("").unwrap();
            cursor::test_hooks::take_slow_advances();
            let mut walked = 0;
            while cursor.key().is_some() {
                walked += 1;
                cursor.advance().unwrap();
            }
            assert_eq!(walked, terms.len(), "{label}");
            assert_eq!(
                cursor::test_hooks::take_slow_advances(),
                dict.block_count() as usize,
                "{label}: slow advances"
            );
        }
    }

    /// Issue #1946: from any key, `skip_prefix(depth)` lands on the first
    /// later key that does not start with the key's first `depth` bytes,
    /// with its ordinal and entry, as a partition of the sorted terms does,
    /// whatever the depth (inside a character too), across blocks and past
    /// the last key; and `shared` is the length of the prefix a key shares
    /// with the key before it, 0 after a seek, at a block's first key and
    /// past the last key.
    #[test]
    fn a_cursor_skips_a_prefix_as_a_partition_of_the_sorted_terms() {
        fn common(a: &str, b: &str) -> usize {
            a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count()
        }
        for (label, terms) in cursor_term_sets() {
            let shared_of = |i: usize| {
                if i.is_multiple_of(term_info_block::BLOCK_TERM_COUNT) {
                    0
                } else {
                    common(&terms[i - 1], &terms[i])
                }
            };
            let (built, loaded) = built_and_loaded(&terms);
            let stride = (terms.len() / 300).max(1);
            for (side, dict) in [("built", &built), ("loaded", &loaded)] {
                for start in (0..terms.len()).step_by(stride) {
                    let mut cursor = dict.seek(&terms[start]).unwrap();
                    assert_eq!(cursor.shared(), 0, "{side}, {label}: seek {start}");
                    let mut at = start;
                    for step in 0..12 {
                        let context = format!("{side}, {label}: from {start}, step {step}");
                        let current = terms[at].as_bytes();
                        if step % 3 == 2 {
                            cursor.advance().unwrap();
                            at += 1;
                        } else {
                            let depth = (step * 7 + start) % (current.len() + 1);
                            cursor.skip_prefix(depth).unwrap();
                            at = terms.partition_point(|term| {
                                let term = term.as_bytes();
                                term <= current || term.starts_with(&current[..depth])
                            });
                        }
                        if at == terms.len() {
                            assert_eq!(cursor.key(), None, "{context}");
                            assert_eq!(cursor.ordinal(), terms.len() as u64, "{context}");
                            assert_eq!(cursor.shared(), 0, "{context}");
                            break;
                        }
                        assert_eq!(cursor.key(), Some(terms[at].as_str()), "{context}");
                        assert_eq!(cursor.ordinal(), at as u64, "{context}");
                        assert_eq!(cursor.shared(), shared_of(at), "{context}");
                        assert_eq!(
                            cursor.term_info().unwrap(),
                            create_test_term_info(at as u64 * 16),
                            "{context}"
                        );
                    }
                }
            }
        }
    }

    /// Issue #1946: a skip passes over a key that shares exactly the
    /// prefix's bytes with the key before it, on the fast path (lengths of
    /// one byte) and on the slow path (a suffix of 128 bytes or more, whose
    /// length takes two).
    #[test]
    fn a_skip_passes_keys_that_share_exactly_the_prefix() {
        for suffix in [4, 130] {
            let mut terms: Vec<String> = ('a'..='e')
                .map(|c| format!("body:p{c}{}", "x".repeat(suffix)))
                .collect();
            terms.push("body:q".to_string());
            let (built, loaded) = built_and_loaded(&terms);
            for (label, dict) in [("built", &built), ("loaded", &loaded)] {
                let mut cursor = dict.seek("body:p").unwrap();
                // Each key after the first shares "body:p", 6 bytes, with
                // the one before it.
                cursor.skip_prefix("body:p".len()).unwrap();
                assert_eq!(cursor.key(), Some("body:q"), "{label}, suffix {suffix}");
                assert_eq!(cursor.shared(), "body:".len(), "{label}, suffix {suffix}");
            }
        }
    }

    /// Issue #1946: keys longer than the one a skip starts from, each
    /// sharing more bytes with the key before it than that key has, are
    /// passed over on the fast path: the bound on what a key shares is the
    /// length of the key passed over before it.
    #[test]
    fn a_skip_over_longer_keys_stays_on_the_fast_path() {
        let terms: Vec<String> = (1..=60)
            .map(|n| format!("body:t{}", "0".repeat(n)))
            .collect();
        let (built, loaded) = built_and_loaded(&terms);
        for (label, dict) in [("built", &built), ("loaded", &loaded)] {
            let mut cursor = dict.seek("body:t0").unwrap();
            cursor::test_hooks::take_slow_skips();
            cursor.skip_prefix("body:t".len()).unwrap();
            assert_eq!(cursor.key(), None, "{label}");
            // Only past the block, which ends the dictionary.
            assert_eq!(
                cursor::test_hooks::take_slow_skips(),
                1,
                "{label}: keys read on the slow path"
            );
        }
    }

    /// Issue #1946: a skip passes over whole blocks on its fast path, and
    /// reads one key on the slow path per block it enters: the block's first
    /// key, coded whole.
    #[test]
    fn a_skip_takes_the_slow_path_only_into_the_next_block() {
        let terms: Vec<String> = (0..10_000).map(|i| format!("body:t{:06}", i * 2)).collect();
        let (built, loaded) = built_and_loaded(&terms);
        for (label, dict) in [("built", &built), ("loaded", &loaded)] {
            let mut cursor = dict.seek("body:t000000").unwrap();
            cursor::test_hooks::take_slow_skips();
            // The 5,000 terms below "body:t010000" start with "body:t00".
            cursor.skip_prefix("body:t00".len()).unwrap();
            assert_eq!(cursor.key(), Some("body:t010000"), "{label}");
            assert_eq!(
                cursor::test_hooks::take_slow_skips(),
                5_000 / term_info_block::BLOCK_TERM_COUNT,
                "{label}: keys read on the slow path"
            );
        }
    }

    /// Issue #1965: a cursor given an interrupt checks it at every
    /// `BLOCKS_PER_CHECK`th block it moves into, by `advance` and by
    /// `skip_prefix`, so that a walk stops once it has visited or passed
    /// over `CHECK_INTERVAL` keys, and is then past the last key. With the
    /// flag down, the checks let it walk to the end.
    #[test]
    fn a_cursor_checks_its_interrupt_as_it_moves_into_blocks() {
        use crate::engine::interrupt::{CHECK_INTERVAL, CancelFlag, Interrupt, Site, test_hooks};
        use crate::error::LaurusError;

        assert_eq!(
            cursor::BLOCKS_PER_CHECK * term_info_block::BLOCK_TERM_COUNT as u64,
            CHECK_INTERVAL
        );
        let terms: Vec<String> = (0..10_000).map(|i| format!("body:t{:06}", i * 2)).collect();
        let (built, loaded) = built_and_loaded(&terms);
        for (label, dict) in [("built", &built), ("loaded", &loaded)] {
            let mut cursor = dict.seek("").unwrap();
            cursor.interrupt_by(Interrupt::never().cancelled_by(&CancelFlag::new()));
            let mut walked = 0;
            while cursor.key().is_some() {
                walked += 1;
                cursor.advance().unwrap();
            }
            assert_eq!(walked, terms.len(), "{label}: flag down");
            let mut cursor = dict.seek("body:t000000").unwrap();
            cursor.interrupt_by(Interrupt::never().cancelled_by(&CancelFlag::new()));
            cursor.skip_prefix("body:t00".len()).unwrap();
            assert_eq!(cursor.key(), Some("body:t010000"), "{label}: flag down");

            // Advancing, the cursor stops as it moves into block 16, past
            // the keys of blocks 0 to 15.
            let flag = CancelFlag::new();
            let armed = test_hooks::arm(&flag, Some(Site::TermBlocks));
            let mut cursor = dict.seek("").unwrap();
            cursor.interrupt_by(Interrupt::never().cancelled_by(&flag));
            let mut walked: u64 = 0;
            let err = loop {
                assert!(cursor.key().is_some(), "{label}: walked to the end");
                walked += 1;
                if let Err(err) = cursor.advance() {
                    break err;
                }
            };
            assert!(
                matches!(err, LaurusError::OperationCancelled(_)),
                "{label}: {err:?}"
            );
            assert_eq!(walked, CHECK_INTERVAL, "{label}: keys visited");
            assert_eq!(cursor.key(), None, "{label}: stopped advancing");
            assert_eq!(armed.stops(), [Site::TermBlocks], "{label}");
            drop(armed);

            // Skipping the 5,000 terms that start with "body:t00", over 39
            // blocks, the cursor stops as it moves into the 16th.
            let flag = CancelFlag::new();
            let armed = test_hooks::arm(&flag, Some(Site::TermBlocks));
            let mut cursor = dict.seek("body:t000000").unwrap();
            cursor.interrupt_by(Interrupt::never().cancelled_by(&flag));
            let err = cursor.skip_prefix("body:t00".len()).unwrap_err();
            assert!(
                matches!(err, LaurusError::OperationCancelled(_)),
                "{label}: {err:?}"
            );
            assert_eq!(cursor.key(), None, "{label}: stopped skipping");
            assert_eq!(armed.stops(), [Site::TermBlocks], "{label}");
        }
    }

    /// Issue #550: a cursor sought to any key is at the first term at or
    /// above it, with that term's ordinal and entry, and walks on in order
    /// across blocks, as a `BTreeMap` range over the builder's input does,
    /// for a dictionary built in memory and one loaded from storage.
    #[test]
    fn a_cursor_walks_from_any_key_as_a_btree_map_range() {
        /// Steps walked from each target: past a block boundary.
        const STEPS: usize = 130;
        for (label, terms) in cursor_term_sets() {
            let expected: BTreeMap<&str, u64> = terms
                .iter()
                .enumerate()
                .map(|(i, term)| (term.as_str(), i as u64))
                .collect();
            let (built, loaded) = built_and_loaded(&terms);
            for (side, dict) in [("built", &built), ("loaded", &loaded)] {
                for target in seek_targets(&terms) {
                    let context = format!("{side}, {label}: seek {target:?}");
                    let mut cursor = dict.seek(&target).unwrap();
                    let mut range = expected.range::<str, _>((
                        std::ops::Bound::Included(target.as_str()),
                        std::ops::Bound::Unbounded,
                    ));
                    for step in 0..=STEPS {
                        match range.next() {
                            Some((&term, &ordinal)) => {
                                assert_eq!(cursor.key(), Some(term), "{context}, step {step}");
                                assert_eq!(cursor.ordinal(), ordinal, "{context}, step {step}");
                                if step > 1 {
                                    // Entries are checked next to the seek;
                                    // the whole walk below checks the rest.
                                    cursor.advance().unwrap();
                                    continue;
                                }
                                let info = create_test_term_info(ordinal * 16);
                                assert_eq!(cursor.term_info().unwrap(), info, "{context}");
                                let frequencies = cursor.frequencies().unwrap();
                                assert_eq!(
                                    (frequencies.doc_frequency, frequencies.total_frequency),
                                    (info.doc_frequency, info.total_frequency),
                                    "{context}"
                                );
                            }
                            None => {
                                assert_eq!(cursor.key(), None, "{context}, step {step}");
                                assert_eq!(cursor.ordinal(), terms.len() as u64, "{context}");
                                break;
                            }
                        }
                        cursor.advance().unwrap();
                    }
                }
                // One walk over every term and its entry.
                let mut cursor = dict.seek("").unwrap();
                let mut walked = Vec::new();
                while let Some(key) = cursor.key() {
                    let info = create_test_term_info(walked.len() as u64 * 16);
                    assert_eq!(
                        cursor.term_info().unwrap(),
                        info,
                        "{side}, {label}: {key:?}"
                    );
                    walked.push(key.to_string());
                    cursor.advance().unwrap();
                }
                assert_eq!(walked, terms, "{side}, {label}: the whole walk");
            }
        }
    }

    /// Issue #550: with no term kept in memory, `get` decodes each term's
    /// entry from its block, `contains_key` finds the keys and no other, and
    /// `iter`, `find_prefix` and `find_range` walk the blocks as a
    /// `BTreeMap` of the builder's input does, built in memory and loaded
    /// from storage.
    #[test]
    fn lookups_and_walks_read_the_blocks_as_a_btree_map_does() {
        for (label, terms) in cursor_term_sets() {
            let expected: BTreeMap<String, TermInfo> = terms
                .iter()
                .enumerate()
                .map(|(i, term)| (term.clone(), create_test_term_info(i as u64 * 16)))
                .collect();
            let (built, loaded) = built_and_loaded(&terms);
            for (side, dict) in [("built", &built), ("loaded", &loaded)] {
                let context = format!("{side}, {label}");
                for (term, info) in &expected {
                    assert_eq!(dict.get(term).as_ref(), Some(info), "{context}: {term:?}");
                    assert!(dict.contains_key(term), "{context}: {term:?}");
                }
                for target in seek_targets(&terms) {
                    if !expected.contains_key(&target) {
                        assert_eq!(dict.get(&target), None, "{context}: {target:?}");
                        assert!(!dict.contains_key(&target), "{context}: {target:?}");
                    }
                }
                let all: Vec<(String, TermInfo)> = expected.clone().into_iter().collect();
                assert_eq!(dict.iter().collect::<Vec<_>>(), all, "{context}: iter");
                for prefix in [
                    "",
                    "body:",
                    "body:t0001",
                    "body:x",
                    "body:y\0",
                    "content",
                    "z",
                ] {
                    let want: Vec<(String, TermInfo)> = all
                        .iter()
                        .filter(|(term, _)| term.starts_with(prefix))
                        .cloned()
                        .collect();
                    assert_eq!(dict.find_prefix(prefix), want, "{context}: {prefix:?}");
                }
                let targets = seek_targets(&terms);
                for (start, end) in targets.iter().zip(targets.iter().skip(97)).step_by(89) {
                    let want: Vec<(String, TermInfo)> = expected
                        .range::<str, _>((
                            std::ops::Bound::Included(start.as_str()),
                            std::ops::Bound::Excluded(end.as_str()),
                        ))
                        .map(|(term, info)| (term.clone(), info.clone()))
                        .collect();
                    let got = dict.find_range(start, end);
                    if start < end {
                        assert_eq!(got, want, "{context}: {start:?}..{end:?}");
                    } else {
                        assert!(got.is_empty(), "{context}: {start:?}..{end:?}");
                    }
                }
            }
        }
    }

    /// Encodes one block of `terms`, each with the block-max entries given,
    /// and checks it as loading does.
    fn check_block_with_block_max(terms: &[&str], block_max: Vec<Vec<BlockMax>>) -> Result<()> {
        let term_bytes: Vec<&[u8]> = terms.iter().map(|term| term.as_bytes()).collect();
        let infos: Vec<term_info_block::FixedTermInfo> = (0..terms.len() as u64)
            .map(|i| term_info_block::FixedTermInfo {
                posting_offset: i * 16,
                posting_length: 16,
                doc_frequency: 1,
                total_frequency: 1,
                max_score_factor: 1.0,
            })
            .collect();
        let mut section = Vec::new();
        builder::encode_block_into(&mut section, &term_bytes, &infos, &block_max);
        check_blocks(&section, 1, terms.len(), None, |_, _, _| Ok(())).map(|_| ())
    }

    /// Issue #550: a lookup decodes a term's block-max entries, and turns an
    /// entry it cannot decode into "not found". Loading therefore checks
    /// every term's entries by the rules decoding applies (Issue #1235), and
    /// the builder refuses entries that break them, so that no dictionary
    /// holds one.
    #[test]
    fn loading_and_building_keep_the_block_max_rules_lookups_decode_by() {
        let bm = |last_doc_id: u64, max_factor: f32| BlockMax {
            last_doc_id,
            max_factor,
        };
        let terms = ["apple", "banana", "cherry"];
        let with_banana = |entries: Vec<BlockMax>| vec![Vec::new(), entries, Vec::new()];

        check_block_with_block_max(&terms, with_banana(vec![bm(10, 1.0), bm(20, 2.0)])).unwrap();
        assert_corrupted(
            check_block_with_block_max(&terms, with_banana(vec![bm(20, 1.0), bm(10, 2.0)])),
            "20 then 10 are not strictly ascending",
        );
        assert_corrupted(
            check_block_with_block_max(&terms, with_banana(vec![bm(10, f32::NAN)])),
            "NaN or negative",
        );

        let build = |entries: Vec<BlockMax>| {
            let mut builder = TermDictionaryBuilder::new();
            for (i, term) in terms.iter().enumerate() {
                let info = if *term == "banana" {
                    make_test_term_info_with_block_max(i as u64 * 16, entries.clone())
                } else {
                    create_test_term_info(i as u64 * 16)
                };
                builder.add_term(term.to_string(), info);
            }
            builder.build()
        };
        build(vec![bm(10, 1.0), bm(20, 2.0)]).unwrap();
        for (entries, why) in [
            (
                vec![bm(20, 1.0), bm(10, 2.0)],
                "20 then 10 are not strictly ascending",
            ),
            (vec![bm(10, -1.0)], "NaN or negative"),
        ] {
            match build(entries) {
                Err(LaurusError::Index(msg)) => {
                    assert!(
                        msg.contains("term \"banana\"") && msg.contains(why),
                        "{msg}"
                    );
                }
                other => panic!("the builder must refuse entries that {why}: {other:?}"),
            }
        }
    }

    /// What [`check_blocks`] returns for a BlockSection: the block index, and
    /// each block's number, last key and start as it was handed to
    /// `on_block`.
    type CheckedBlocks = (block_index::BlockIndex, Vec<(usize, String, usize)>);

    /// Encodes each of `blocks` — its terms in the order given, as the
    /// builder's block encoder does not sort them — into a BlockSection, and
    /// checks it as a dictionary read on its own does.
    fn populate_from_blocks(blocks: &[&[&str]]) -> Result<CheckedBlocks> {
        let mut section = Vec::new();
        let mut term_count = 0;
        for terms in blocks {
            let term_bytes: Vec<&[u8]> = terms.iter().map(|term| term.as_bytes()).collect();
            let infos: Vec<term_info_block::FixedTermInfo> = (0..terms.len() as u64)
                .map(|i| term_info_block::FixedTermInfo {
                    posting_offset: (term_count + i) * 16,
                    posting_length: 16,
                    doc_frequency: 1,
                    total_frequency: 1,
                    max_score_factor: 1.0,
                })
                .collect();
            builder::encode_block_into(
                &mut section,
                &term_bytes,
                &infos,
                &vec![Vec::new(); terms.len()],
            );
            term_count += terms.len() as u64;
        }
        let mut ended = Vec::new();
        let index = check_blocks(
            &section,
            blocks.len() as u32,
            term_count as usize,
            None,
            |block, last, start| {
                ended.push((block, String::from_utf8(last.to_vec()).unwrap(), start));
                Ok(())
            },
        )?;
        Ok((index, ended))
    }

    /// Terms load only in the strictly ascending order the writer emits
    /// them, within a block and across blocks: the block index and the
    /// cursor find them by their order, and a repeated key would shadow its
    /// first entry (Issue #1235).
    #[test]
    fn terms_out_of_ascending_order_are_rejected() {
        let (index, ended) = populate_from_blocks(&[&["apple", "banana"], &["cherry"]]).unwrap();
        assert_eq!(index.len(), 2);
        assert_eq!((index.first_ordinal(0), index.first_ordinal(1)), (0, 2));
        let lasts: Vec<(usize, &str)> = ended
            .iter()
            .map(|(block, last, _)| (*block, last.as_str()))
            .collect();
        assert_eq!(lasts, [(0, "banana"), (1, "cherry")]);
        assert_eq!(ended[0].2, 0, "the first block starts the section");
        assert_eq!(ended[1].2, index.start(1));

        assert_corrupted(
            populate_from_blocks(&[&["banana", "apple"]]),
            r#""banana" then "apple" are not in ascending order"#,
        );
        assert_corrupted(
            populate_from_blocks(&[&["apple", "apple"]]),
            r#""apple" then "apple" are not in ascending order"#,
        );
        assert_corrupted(
            populate_from_blocks(&[&["apple", "cherry"], &["banana"]]),
            r#""cherry" then "banana" are not in ascending order"#,
        );
    }

    /// 200 segment keys, `body:term0000` to `body:term0199`, the i-th in
    /// `i + 1` documents: two blocks, the largest document frequency (200)
    /// the last term's.
    fn segment_terms() -> Vec<(String, TermInfo)> {
        (0..200u64)
            .map(|i| {
                let info = TermInfo::new(i * 16, 16, i + 1, i + 1);
                (format!("body:term{i:04}"), info)
            })
            .collect()
    }

    /// Writes a dictionary holding `terms` and loads it back — as the
    /// dictionary of a segment holding `max_docs` documents when given, as
    /// one read on its own otherwise.
    fn reload(
        terms: Vec<(String, TermInfo)>,
        max_docs: Option<u64>,
    ) -> Result<BlockTermDictionary> {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        dictionary_bytes(&storage, "dict.bin", terms);
        load_both(storage.as_ref(), "dict.bin", max_docs)
    }

    /// A segment's term occurs in no more documents than the segment
    /// holds, so a larger document frequency is rejected (Issue #1235).
    #[test]
    fn a_segment_term_in_more_documents_than_the_segment_holds_is_rejected() {
        let loaded = reload(segment_terms(), Some(200)).unwrap();
        assert_eq!(
            loaded.len(),
            200,
            "the largest frequency may equal the count"
        );

        assert_corrupted(
            reload(segment_terms(), Some(199)),
            r#""body:term0199" declares 200 documents but the segment holds only 199 documents"#,
        );
    }

    /// Every segment key names its field before a `:`, so a key without one
    /// is rejected — but only for a segment: a dictionary read on its own
    /// keys its terms freely (Issue #1235).
    #[test]
    fn a_segment_key_without_a_field_separator_is_rejected() {
        let mut terms = segment_terms();
        terms[199].0 = "bodyterm0199".to_string();
        assert_corrupted(
            reload(terms.clone(), Some(200)),
            r#"key "bodyterm0199" has no field separator"#,
        );
        assert!(
            reload(terms, None).is_ok(),
            "a dictionary read on its own keeps the key"
        );
    }

    /// The statistic totals saturate rather than overflow on the huge
    /// per-term values a corrupt segment can carry (Issue #1224).
    #[test]
    fn stats_totals_saturate_at_u64_max() {
        let mut builder = TermDictionaryBuilder::new();
        for term in ["a", "b"] {
            builder.add_term(term.to_string(), TermInfo::new(0, 0, 1 << 63, 1 << 63));
        }
        let stats = builder.build().unwrap().stats();
        assert_eq!(stats.total_doc_frequency, u64::MAX);
        assert_eq!(stats.total_term_frequency, u64::MAX);
    }

    #[test]
    fn block_dict_round_trip_via_storage() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        let mut builder = TermDictionaryBuilder::new();
        for i in 0..200u64 {
            // 200 terms exercises 2 blocks (BLOCK_TERM_COUNT = 128 +
            // partial second block).
            let mut info = create_test_term_info(i * 16);
            // Sprinkle non-trivial block_max on every 5th term to
            // exercise the variable-length BlockMaxData encoding.
            if i.is_multiple_of(5) {
                info.block_max = vec![BlockMax {
                    last_doc_id: i,
                    max_factor: 1.0 + (i as f32) * 0.01,
                }];
            }
            builder.add_term(format!("term{i:04}"), info);
        }
        let original_dict = builder.build().unwrap();

        // Write
        {
            let output = storage.create_output("test_block_dict.bin").unwrap();
            let mut writer = StructWriter::new(output);
            original_dict.write_to_storage(&mut writer).unwrap();
            writer.close().unwrap();
        }

        // Read
        let loaded_dict = load_both(storage.as_ref(), "test_block_dict.bin", None).unwrap();

        assert_eq!(loaded_dict.len(), original_dict.len());
        assert_eq!(loaded_dict.block_count(), original_dict.block_count());

        // All-term spot check.
        for i in 0..200 {
            let key = format!("term{i:04}");
            let orig = original_dict.get(&key).unwrap();
            let loaded = loaded_dict.get(&key).unwrap();
            assert_eq!(orig, loaded, "mismatch for {key}");
        }
        // iter order
        let orig_iter: Vec<_> = original_dict.iter().collect();
        let loaded_iter: Vec<_> = loaded_dict.iter().collect();
        assert_eq!(orig_iter.len(), loaded_iter.len());
        for (a, b) in orig_iter.iter().zip(loaded_iter.iter()) {
            assert_eq!(a, b);
        }
    }

    #[test]
    fn block_dict_read_rejects_legacy_stdc_magic() {
        // Synthesise a file starting with the legacy `STDC` magic.
        // Real legacy writers no longer exist (#487 Phase 9); we emit
        // just the magic so `read_from_storage` short-circuits before
        // trying to decode any payload.
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        {
            let output = storage.create_output("legacy_stdc.bin").unwrap();
            let mut writer = StructWriter::new(output);
            writer.write_u32(LEGACY_MAGIC_STDC).unwrap();
            writer.write_u32(3).unwrap(); // dummy version
            writer.close().unwrap();
        }

        let err = load_both(storage.as_ref(), "legacy_stdc.bin", None);
        assert!(err.is_err());
        let msg = format!("{}", err.unwrap_err());
        assert!(
            msg.contains("Unsupported legacy term dictionary format"),
            "unexpected error message: {msg}"
        );
    }

    #[test]
    fn block_dict_read_rejects_legacy_htdc_magic() {
        // Same idea as `..._stdc_magic`: emit only the legacy magic.
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        {
            let output = storage.create_output("legacy_htdc.bin").unwrap();
            let mut writer = StructWriter::new(output);
            writer.write_u32(LEGACY_MAGIC_HTDC).unwrap();
            writer.write_u32(3).unwrap();
            writer.close().unwrap();
        }

        let err = load_both(storage.as_ref(), "legacy_htdc.bin", None);
        assert!(err.is_err());
        let msg = format!("{}", err.unwrap_err());
        assert!(
            msg.contains("Unsupported legacy term dictionary format"),
            "unexpected error message: {msg}"
        );
    }

    #[test]
    fn block_dict_read_rejects_unknown_magic() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        {
            let output = storage.create_output("garbage.bin").unwrap();
            let mut writer = StructWriter::new(output);
            writer.write_u32(0xDEADBEEF).unwrap(); // bogus magic
            writer.write_u32(0).unwrap();
            writer.close().unwrap();
        }
        let err = load_both(storage.as_ref(), "garbage.bin", None);
        let msg = format!("{}", err.unwrap_err());
        assert!(msg.contains("Invalid term dictionary magic"));
    }

    #[test]
    fn block_dict_round_trip_empty() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let original_dict = TermDictionaryBuilder::new().build().unwrap();
        {
            let output = storage.create_output("empty.bin").unwrap();
            let mut writer = StructWriter::new(output);
            original_dict.write_to_storage(&mut writer).unwrap();
            writer.close().unwrap();
        }
        let loaded = load_both(storage.as_ref(), "empty.bin", None).unwrap();
        assert!(loaded.is_empty());
        assert_eq!(loaded.block_count(), 0);
    }

    #[test]
    fn block_dict_exact_block_boundary_term_count() {
        // Exactly 128 terms → 1 block, fully filled.
        let mut builder = TermDictionaryBuilder::new();
        for i in 0..128 {
            builder.add_term(format!("term{i:03}"), create_test_term_info(i as u64));
        }
        let dict = builder.build().unwrap();
        assert_eq!(dict.len(), 128);
        assert_eq!(dict.block_count(), 1);

        // 129 terms → 2 blocks (128 + 1).
        let mut builder2 = TermDictionaryBuilder::new();
        for i in 0..129 {
            builder2.add_term(format!("term{i:03}"), create_test_term_info(i as u64));
        }
        let dict2 = builder2.build().unwrap();
        assert_eq!(dict2.len(), 129);
        assert_eq!(dict2.block_count(), 2);
        assert_eq!(dict2.get("term128").unwrap().posting_offset, 128);
    }
}
