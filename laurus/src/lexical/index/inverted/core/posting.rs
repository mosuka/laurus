//! Posting lists and inverted index implementation.
//!
//! This module provides the core inverted index data structures for efficient
//! term-to-document mapping with frequency and position information.

use std::borrow::Cow;

use ahash::AHashMap;
use bitpacking::{BitPacker, BitPacker4x};

use crate::error::{LaurusError, Result};
use crate::storage::structured::{StructReader, StructWriter};
use crate::storage::{StorageInput, StorageOutput};
use crate::util::alloc_bounds::{checked_capacity_u64, checked_usize};

/// Block length for `BitPacker4x` (SSE3 / scalar fallback): 128 ints per block.
const POSTING_BLOCK_LEN: usize = BitPacker4x::BLOCK_LEN;

/// Branching factor for the multi-level skip table over a posting list
/// (#503). Matches Lucene 90's `Lucene90PostingsFormat` — every level
/// has 1/`SKIP_INTERVAL` of the lower level's entries. The table is part
/// of the v2 and v3 formats, checked on read, and no longer written: v4
/// leaves it out (Issue #1929).
/// [`InvertedIndexPostingIterator::skip_to`][super::super::reader::InvertedIndexPostingIterator]
/// no longer reads it, and gallops over the decoded doc ids instead
/// (Issue #1854).
///
/// The constant is co-located with the on-disk encoder
/// ([`PostingList::encode_v2`]) because the writer and reader must
/// agree on the same interval; bumping it requires a format bump.
pub const SKIP_INTERVAL: usize = 8;

/// Build the multi-level skip table over a sorted doc-id slice: the table
/// of the v2 and v3 posting formats, which v4 no longer writes (Issue
/// #1929).
///
/// Each output level holds the "last doc id" of each `step`-wide window
/// of `doc_ids`, where `step = SKIP_INTERVAL^(level + 1)`. The function
/// keeps adding levels until the top one has at most `SKIP_INTERVAL`
/// entries.
///
/// Returns an empty `Vec` when `doc_ids.len() < SKIP_INTERVAL`, which is
/// the shape the format gives such a short list.
///
/// # Arguments
///
/// * `doc_ids` - Ascending-sorted doc ids of the posting list.
///
/// # Returns
///
/// `Vec<Vec<u32>>` where index `0` is level 0 (step = `SKIP_INTERVAL`)
/// and the last index is the top level (≤ `SKIP_INTERVAL` entries).
pub fn build_skip_levels(doc_ids: &[u32]) -> Vec<Vec<u32>> {
    skip_level_shape(doc_ids.len())
        .map(|(step, len)| {
            // Last doc id of the i-th window of `step` postings.
            (0..len).map(|i| doc_ids[(i + 1) * step - 1]).collect()
        })
        .collect()
}

/// The shape of the table [`build_skip_levels`] builds over `n` doc ids:
/// each level's stride and entry count, bottom level first.
///
/// The one definition of that shape, shared with [`skip_levels_match`] so
/// the decoder checks a table against exactly what the writer builds.
fn skip_level_shape(n: usize) -> impl Iterator<Item = (usize, usize)> {
    // Level 0: stride directly over `doc_ids`. None once the table is done.
    let mut step = (n >= SKIP_INTERVAL).then_some(SKIP_INTERVAL);
    std::iter::from_fn(move || {
        let current = step?;
        let len = n / current;
        if len == 0 {
            step = None;
            return None;
        }
        step = if len <= 1 {
            // Stop once the top level has collapsed to a single window —
            // a further level would have zero entries.
            None
        } else {
            // Stop rather than overflow on absurdly large lists.
            current.checked_mul(SKIP_INTERVAL)
        };
        Some((current, len))
    })
}

/// Whether `levels` is exactly the table [`build_skip_levels`] builds from
/// `doc_ids`, compared in place without building it.
///
/// A table decoded from a v2 or v3 posting list must pass this (Issue
/// #1224), and is then dropped (Issue #1858). `skip_to` no longer reads the
/// table (Issue #1854), so a wrong one could not make it skip a matching
/// document; the check stays because a table that disagrees with its doc
/// ids shows the posting list is damaged, its doc ids included. A v4 list
/// carries no table (Issue #1929). What `skip_to` relies on is that the doc
/// ids strictly ascend, which `check_ascending_doc_ids` checks.
fn skip_levels_match(levels: &[Vec<u32>], doc_ids: &[u32]) -> bool {
    let mut levels = levels.iter();
    let shape_matches = skip_level_shape(doc_ids.len()).all(|(step, len)| {
        levels.next().is_some_and(|level| {
            level.len() == len
                && level
                    .iter()
                    .enumerate()
                    .all(|(i, &doc_id)| doc_id == doc_ids[(i + 1) * step - 1])
        })
    });
    shape_matches && levels.next().is_none()
}

/// A single posting in a posting list.
#[derive(Debug, Clone, PartialEq)]
pub struct Posting {
    /// Document ID.
    pub doc_id: u64,
    /// Term frequency in the document.
    pub frequency: u32,
    /// Positions of the term in the document (for phrase queries).
    pub positions: Option<Vec<u32>>,
    /// Weight/score for this posting.
    pub weight: f32,
}

impl Posting {
    /// Create a new posting.
    pub fn new(doc_id: u64) -> Self {
        Posting {
            doc_id,
            frequency: 1,
            positions: None,
            weight: 1.0,
        }
    }

    /// Create a posting with frequency.
    pub fn with_frequency(doc_id: u64, frequency: u32) -> Self {
        Posting {
            doc_id,
            frequency,
            positions: None,
            weight: 1.0,
        }
    }

    /// Create a posting with positions.
    pub fn with_positions(doc_id: u64, positions: Vec<u32>) -> Self {
        let frequency = positions.len() as u32;
        Posting {
            doc_id,
            frequency,
            positions: Some(positions),
            weight: 1.0,
        }
    }

    /// Set the weight for this posting.
    pub fn with_weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }

    /// Add a position to this posting.
    pub fn add_position(&mut self, position: u32) {
        match &mut self.positions {
            Some(positions) => {
                positions.push(position);
                self.frequency = positions.len() as u32;
            }
            None => {
                self.positions = Some(vec![position]);
                self.frequency = 1;
            }
        }
    }

    /// Get the term frequency.
    pub fn frequency(&self) -> u32 {
        self.frequency
    }

    /// Get positions if available.
    pub fn positions(&self) -> Option<&[u32]> {
        self.positions.as_deref()
    }
}

/// Structure-of-Arrays posting list for cache-efficient iteration.
///
/// Unlike the AoS [`PostingList`] which stores each posting as a struct with
/// `doc_id`, `frequency`, `positions`, and `weight`, this layout stores each
/// field in its own contiguous array.  Sequential access to a single field
/// (e.g. all `doc_ids`) hits a tight cache line sequence instead of striding
/// over position data.
///
/// Position data is **not** included; use the original [`PostingList`] for
/// phrase queries.
#[derive(Debug, Clone)]
pub struct SoAPostingList {
    /// The term this posting list represents.
    pub term: String,
    /// Document IDs, sorted ascending.
    pub doc_ids: Vec<u64>,
    /// Term frequencies, parallel to `doc_ids`.
    pub frequencies: Vec<u32>,
    /// Per-document weights, parallel to `doc_ids`.
    pub weights: Vec<f32>,
    /// Total term frequency across all documents.
    pub total_frequency: u64,
    /// Document frequency (number of documents containing this term).
    pub doc_frequency: u64,
}

impl SoAPostingList {
    /// Returns the number of postings.
    pub fn len(&self) -> usize {
        self.doc_ids.len()
    }

    /// Returns `true` if the posting list is empty.
    pub fn is_empty(&self) -> bool {
        self.doc_ids.is_empty()
    }

    /// Returns an iterator that yields `(doc_id, frequency, weight)` tuples.
    pub fn iter(&self) -> SoAPostingIterator<'_> {
        SoAPostingIterator {
            list: self,
            position: 0,
        }
    }
}

/// Iterator over a [`SoAPostingList`] that yields
/// `(doc_id, frequency, weight)` tuples.
#[derive(Debug)]
pub struct SoAPostingIterator<'a> {
    list: &'a SoAPostingList,
    position: usize,
}

impl<'a> SoAPostingIterator<'a> {
    /// Skip forward until the current doc_id is >= `target`.
    ///
    /// Returns `true` if a posting with `doc_id >= target` was found,
    /// or `false` if the iterator is exhausted.
    ///
    /// # Arguments
    ///
    /// * `target` - The minimum doc_id to seek to.
    pub fn skip_to(&mut self, target: u64) -> bool {
        while self.position < self.list.doc_ids.len() {
            if self.list.doc_ids[self.position] >= target {
                return true;
            }
            self.position += 1;
        }
        // Exhausted — position the cursor at end so next() returns None.
        true
    }
}

impl<'a> Iterator for SoAPostingIterator<'a> {
    /// `(doc_id, frequency, weight)`
    type Item = (u64, u32, f32);

    fn next(&mut self) -> Option<Self::Item> {
        if self.position < self.list.doc_ids.len() {
            let i = self.position;
            self.position += 1;
            Some((
                self.list.doc_ids[i],
                self.list.frequencies[i],
                self.list.weights[i],
            ))
        } else {
            None
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.list.doc_ids.len() - self.position;
        (remaining, Some(remaining))
    }
}

impl<'a> ExactSizeIterator for SoAPostingIterator<'a> {}

/// Compact posting for hot-path scanning where positions are not needed.
///
/// This reduces memory footprint per posting from ~40+ bytes to 16 bytes,
/// improving cache efficiency during posting list traversal.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactPosting {
    /// Document ID.
    pub doc_id: u64,
    /// Term frequency in the document.
    pub frequency: u32,
    /// Document-level weight/boost.
    pub weight: f32,
}

impl CompactPosting {
    /// Create a new compact posting.
    ///
    /// # Arguments
    /// * `doc_id` - Document ID
    /// * `frequency` - Term frequency
    /// * `weight` - Document weight
    pub fn new(doc_id: u64, frequency: u32, weight: f32) -> Self {
        CompactPosting {
            doc_id,
            frequency,
            weight,
        }
    }
}

/// A posting list for a specific term.
#[derive(Debug, Clone)]
pub struct PostingList {
    /// The term this posting list represents.
    pub term: String,
    /// The postings in this list.
    pub postings: Vec<Posting>,
    /// Total frequency across all documents.
    pub total_frequency: u64,
    /// Document frequency (number of documents containing this term).
    pub doc_frequency: u64,
}

/// SoA-native decoded posting data, produced directly by
/// [`PostingList::decode_soa`] without an intermediate `Vec<Posting>`
/// reassembly.
///
/// Designed for the query hot path: the iterator can be backed by parallel
/// arrays and serve `doc_id` / `term_freq` / `weight` from sequential `u32` /
/// `f32` slices instead of striding over a 40-byte `Posting` struct.
///
/// Doc IDs are kept as `u32` because per-segment doc-id space is bounded to
/// `u32::MAX` (Lucene / Tantivy convention) — see [`PostingList::encode`] for
/// the matching invariant on the writer side.
///
/// It holds no skip table. The v2 and v3 formats carry one, but nothing
/// reads it since `skip_to` gallops over `doc_ids` (Issue #1854), so the
/// decoder checks it against the doc ids and drops it (Issue #1858), and
/// v4 no longer writes it (Issue #1929).
#[derive(Debug, Clone)]
pub struct DecodedPostingList {
    /// The term this posting list represents.
    pub term: String,
    /// Doc IDs, sorted ascending. Parallel to `frequencies` / `weights`.
    pub doc_ids: Vec<u32>,
    /// Term frequencies. Parallel to `doc_ids` / `weights`.
    pub frequencies: Vec<u32>,
    /// Per-document weights. Parallel to `doc_ids` / `frequencies`, or
    /// **empty**, which means every weight is the `1.0` default.
    ///
    /// The empty form is what a v3 segment produces when it omitted
    /// Section 3, and what reader paths that do not consume weights
    /// leave behind. Consumers must therefore not assume
    /// `weights.len() == doc_ids.len()`;
    /// [`Self::into_posting_list`] expands the empty form on demand
    /// (#553).
    pub weights: Vec<f32>,
    /// Optional per-posting positions sidecar. `None` when **no** posting in
    /// this list carries position data (the common case for boolean / BM25
    /// queries that don't need phrases). When `Some(v)`, `v[i]` is the
    /// positions for posting `i`: `Some(Vec<u32>)` if positions are present,
    /// `None` otherwise.
    pub positions: Option<Vec<Option<Vec<u32>>>>,
    /// Total term frequency across all documents.
    pub total_frequency: u64,
    /// Document frequency (number of documents containing this term).
    pub doc_frequency: u64,
}

/// A posting list decoded as far as its doc ids (Issue #1740): the header,
/// the skip levels' shape and Section 1.
#[derive(Debug)]
pub(crate) struct DecodedDocIds {
    /// The `"field:term"` key this posting list represents.
    pub(crate) term: String,
    /// Doc IDs, sorted ascending.
    pub(crate) doc_ids: Vec<u32>,
    /// Total term frequency across all documents.
    total_frequency: u64,
    /// Document frequency (number of documents containing this term).
    doc_frequency: u64,
    /// Whether any posting carries positions, in Section 4.
    any_positions: bool,
    /// Whether the weights, Section 3, are there.
    any_weights: bool,
}

impl DecodedPostingList {
    /// Number of postings in this list.
    pub fn len(&self) -> usize {
        self.doc_ids.len()
    }

    /// Returns `true` if there are no postings.
    pub fn is_empty(&self) -> bool {
        self.doc_ids.is_empty()
    }

    /// Build a SoA decoded view from an AoS [`PostingList`]. Used by callers
    /// that already hold an in-memory `Vec<Posting>` and want the SoA-native
    /// iterator path.
    ///
    /// # Arguments
    ///
    /// * `list` - The AoS posting list to convert.
    pub fn from_posting_list(list: &PostingList) -> Self {
        let n = list.postings.len();
        let mut doc_ids = Vec::with_capacity(n);
        let mut frequencies = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        let any_positions = list.postings.iter().any(|p| p.positions.is_some());
        let mut positions: Option<Vec<Option<Vec<u32>>>> = if any_positions {
            Some(Vec::with_capacity(n))
        } else {
            None
        };

        for posting in &list.postings {
            doc_ids.push(posting.doc_id as u32);
            frequencies.push(posting.frequency);
            weights.push(posting.weight);
            if let Some(out) = positions.as_mut() {
                out.push(posting.positions.clone());
            }
        }

        DecodedPostingList {
            term: list.term.clone(),
            doc_ids,
            frequencies,
            weights,
            positions,
            total_frequency: list.total_frequency,
            doc_frequency: list.doc_frequency,
        }
    }

    /// Reassemble an AoS [`PostingList`] from this SoA view. Useful for tests
    /// and back-compat code paths that still expect `Vec<Posting>`.
    pub fn into_posting_list(self) -> PostingList {
        let n = self.doc_ids.len();
        let positions_iter: Box<dyn Iterator<Item = Option<Vec<u32>>>> = match self.positions {
            Some(v) => Box::new(v.into_iter()),
            None => Box::new(std::iter::repeat_with(|| None).take(n)),
        };

        // An empty `weights` means "all 1.0" — the v3 decoder leaves it
        // empty when the segment omitted Section 3 (#553). Zipping it
        // directly would truncate the result to zero postings, so expand
        // it lazily here, exactly as `positions: None` is expanded above.
        let weights_iter: Box<dyn Iterator<Item = f32>> = if self.weights.is_empty() {
            Box::new(std::iter::repeat_n(1.0, n))
        } else {
            Box::new(self.weights.into_iter())
        };

        let postings: Vec<Posting> = self
            .doc_ids
            .into_iter()
            .zip(self.frequencies)
            .zip(weights_iter)
            .zip(positions_iter)
            .map(|(((did, freq), w), pos)| Posting {
                doc_id: did as u64,
                frequency: freq,
                positions: pos,
                weight: w,
            })
            .collect();

        PostingList {
            term: self.term,
            postings,
            total_frequency: self.total_frequency,
            doc_frequency: self.doc_frequency,
        }
    }
}

/// On-disk version of a single posting-list payload.
///
/// The versions differ on two independent axes: whether the multi-level
/// skip table sits between the header and Section 1 (v2 and v3), and
/// whether an `any_weights` header byte gates the weights section (v3
/// and v4). Carrying the version as a type rather than as a pair of
/// booleans keeps "what does v2 contain?" answerable in one place.
///
/// Which version a segment is in is not recorded in the payload itself.
/// It comes from the sibling `.dict` file's header, the only
/// segment-level file carrying a magic and a version (#503).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PostingFormat {
    /// The original layout: no on-disk skip table, weights always present.
    V1,
    /// Adds the multi-level skip table between the header and Section 1
    /// (#503).
    V2,
    /// Adds the `any_weights` header byte and makes Section 3
    /// conditional on it (#553).
    V3,
    /// v3 without the skip table (Issue #1929): nothing has read it since
    /// `skip_to` gallops over the doc ids (Issue #1854), and it took 6-9%
    /// of a segment's postings.
    V4,
}

impl PostingFormat {
    /// The format a dictionary's posting-format `version` stands for: 1 to
    /// 3 by number, anything else v4. The dictionary refuses a version it
    /// does not know before this is asked.
    ///
    /// Only tests call it since segments are read in posting format v5
    /// (Issue #589); it goes with the v1 to v4 readers.
    #[cfg(test)]
    fn from_version(version: u32) -> Self {
        match version {
            1 => Self::V1,
            2 => Self::V2,
            3 => Self::V3,
            _ => Self::V4,
        }
    }

    /// Whether the payload carries a multi-level skip table between the
    /// header and Section 1.
    ///
    /// # Returns
    ///
    /// `true` for v2 and v3.
    fn has_skip_levels(self) -> bool {
        matches!(self, Self::V2 | Self::V3)
    }

    /// Whether the header carries the `any_weights` byte that gates
    /// Section 3.
    ///
    /// # Returns
    ///
    /// `true` for v3 and v4. When `false`, Section 3 is
    /// unconditionally present, which is how v1 and v2 payloads are
    /// read.
    fn has_weight_flag(self) -> bool {
        matches!(self, Self::V3 | Self::V4)
    }
}

impl PostingList {
    /// Create a new empty posting list.
    pub fn new(term: String) -> Self {
        PostingList {
            term,
            postings: Vec::new(),
            total_frequency: 0,
            doc_frequency: 0,
        }
    }

    /// Add a posting to this list, returning how many heap bytes the list
    /// grew by. Capacity-based, so it follows what the allocator holds
    /// rather than what is in use (Issue #1168: the writer's memory estimate
    /// counts postings through it).
    pub fn add_posting(&mut self, posting: Posting) -> usize {
        let postings_capacity = self.postings.capacity();
        let mut positions_growth = 0;

        // Insert in sorted order by doc_id
        match self
            .postings
            .binary_search_by_key(&posting.doc_id, |p| p.doc_id)
        {
            Ok(pos) => {
                // Document already exists, merge the posting.
                // Only update total_frequency (not doc_frequency, since doc already counted).
                let existing = &mut self.postings[pos];
                existing.frequency += posting.frequency;
                self.total_frequency += posting.frequency as u64;

                if let Some(new_positions) = posting.positions {
                    match &mut existing.positions {
                        Some(positions) => {
                            let before = positions.capacity();
                            positions.extend(new_positions);
                            positions_growth = positions.capacity() - before;
                        }
                        None => {
                            positions_growth = new_positions.capacity();
                            existing.positions = Some(new_positions);
                        }
                    }
                }
            }
            Err(pos) => {
                // Insert new posting. Update both counters.
                self.total_frequency += posting.frequency as u64;
                self.doc_frequency += 1;
                positions_growth = posting.positions.as_ref().map_or(0, Vec::capacity);
                self.postings.insert(pos, posting);
            }
        }

        (self.postings.capacity() - postings_capacity) * std::mem::size_of::<Posting>()
            + positions_growth * std::mem::size_of::<u32>()
    }

    /// Heap bytes this list holds: its term string, its postings vector and
    /// every posting's positions, all by capacity.
    fn heap_bytes(&self) -> usize {
        self.term.capacity()
            + self.postings.capacity() * std::mem::size_of::<Posting>()
            + self
                .postings
                .iter()
                .map(|p| p.positions.as_ref().map_or(0, Vec::capacity))
                .sum::<usize>()
                * std::mem::size_of::<u32>()
    }

    /// Get the length of the posting list.
    pub fn len(&self) -> usize {
        self.postings.len()
    }

    /// Check if the posting list is empty.
    pub fn is_empty(&self) -> bool {
        self.postings.is_empty()
    }

    /// Get an iterator over the postings.
    pub fn iter(&'_ self) -> std::slice::Iter<'_, Posting> {
        self.postings.iter()
    }

    /// Optimize the posting list by removing duplicates and sorting.
    pub fn optimize(&mut self) {
        self.postings.sort_by_key(|p| p.doc_id);
        self.postings.dedup_by_key(|p| p.doc_id);
    }

    /// Convert postings to compact format, dropping position data.
    ///
    /// Useful for query types that don't need position information (e.g., TermQuery, BooleanQuery).
    ///
    /// # Returns
    /// Vector of compact postings without position data.
    pub fn to_compact(&self) -> Vec<CompactPosting> {
        self.postings
            .iter()
            .map(|p| CompactPosting {
                doc_id: p.doc_id,
                frequency: p.frequency,
                weight: p.weight,
            })
            .collect()
    }

    /// Convert to Structure-of-Arrays layout for cache-efficient iteration.
    ///
    /// The returned [`SoAPostingList`] stores `doc_ids`, `frequencies`, and
    /// `weights` in separate contiguous arrays.  This layout is faster for
    /// sequential BM25 scoring because each field is read in a tight loop
    /// without skipping over position data.
    ///
    /// # Returns
    ///
    /// A new `SoAPostingList` with the same data (positions are dropped).
    pub fn to_soa(&self) -> SoAPostingList {
        let len = self.postings.len();
        let mut doc_ids = Vec::with_capacity(len);
        let mut frequencies = Vec::with_capacity(len);
        let mut weights = Vec::with_capacity(len);

        for p in &self.postings {
            doc_ids.push(p.doc_id);
            frequencies.push(p.frequency);
            weights.push(p.weight);
        }

        SoAPostingList {
            term: self.term.clone(),
            doc_ids,
            frequencies,
            weights,
            total_frequency: self.total_frequency,
            doc_frequency: self.doc_frequency,
        }
    }

    /// Encode the posting list to binary format using block-based bit-packing.
    ///
    /// # Layout
    ///
    /// The on-disk format is structure-of-arrays (SoA), with each field stored
    /// in its own contiguous section:
    ///
    /// ```text
    /// [term: string]
    /// [total_frequency: varint]
    /// [doc_frequency: varint]
    /// [posting_count N: varint]
    /// [any_positions: u8]                     (1 if any posting has positions)
    ///
    /// // Section 1: doc_ids — sorted ascending, FOR + delta bit-packed
    /// repeat (N / 128) times: [num_bits: u8] [packed: num_bits * 16 bytes]
    /// repeat (N % 128) times: [delta: varint]
    ///
    /// // Section 2: frequencies — raw bit-packed
    /// repeat (N / 128) times: [num_bits: u8] [packed: num_bits * 16 bytes]
    /// repeat (N % 128) times: [freq: varint]
    ///
    /// // Section 3: weights — raw f32 array
    /// repeat N times: [weight: f32]
    ///
    /// // Section 4: positions (only when any_positions == 1)
    /// repeat N times:
    ///   [has_positions: u8]
    ///   if 1: [count: varint] [delta: varint] * count
    /// ```
    ///
    /// # Constraints
    ///
    /// - `doc_id` must fit in `u32` (i.e. < 2^32). Per-segment doc-id space is
    ///   bounded by Lucene/Tantivy convention; this is enforced at encode time.
    /// - Each posting's positions are stored as unsigned deltas, so they are
    ///   written in ascending order — sorted first when they are not.
    ///
    /// # Arguments
    ///
    /// * `writer` - The structured output writer.
    pub fn encode<W: StorageOutput>(&self, writer: &mut StructWriter<W>) -> Result<()> {
        self.encode_header_and_payload(writer, PostingFormat::V1)
    }

    /// Encode the posting list in v2 format, which adds a multi-level
    /// skip table after the header (#503).
    ///
    /// Superseded by [`Self::encode_v4`] for new segments; kept so that
    /// v2 payloads can still be produced in round-trip and
    /// backward-compatibility tests.
    ///
    /// The header and payload sections (doc_ids / frequencies / weights /
    /// positions) are byte-identical to [`Self::encode`]; the only
    /// difference is the new **Skip levels** section inserted between
    /// `any_positions` and Section 1. Concretely:
    ///
    /// ```text
    /// [term: string]
    /// [total_frequency: varint]
    /// [doc_frequency: varint]
    /// [posting_count N: varint]
    /// [any_positions: u8]
    ///
    /// // ───── New v2 section: multi-level skip table ─────
    /// [num_skip_levels: u8]
    /// repeat num_skip_levels times:
    ///   [level_len: varint]
    ///   repeat level_len times: [doc_id: u32]   // raw little-endian u32
    ///
    /// // Sections 1-4 identical to v1
    /// ```
    ///
    /// A v1 reader cannot decode a v2 payload — the format is gated by
    /// [`TermPostingIndex`]'s on-disk version field, which v2 readers
    /// inspect before dispatching to [`Self::decode_soa_v2`].
    ///
    /// # Arguments
    ///
    /// * `writer` - The structured output writer.
    pub fn encode_v2<W: StorageOutput>(&self, writer: &mut StructWriter<W>) -> Result<()> {
        self.encode_header_and_payload(writer, PostingFormat::V2)
    }

    /// Encode the posting list in v3 format, which makes the weights
    /// section optional (#553).
    ///
    /// v3 adds an `any_weights: u8` header byte immediately after
    /// `any_positions`, mirroring how `any_positions` already gates
    /// Section 4, and emits **Section 3 only when some posting carries a
    /// weight other than `1.0`**:
    ///
    /// ```text
    /// [term: string]
    /// [total_frequency: varint]
    /// [doc_frequency: varint]
    /// [posting_count N: varint]
    /// [any_positions: u8]
    /// [any_weights: u8]                       (new in v3)
    ///
    /// // Skip levels — unchanged from v2
    /// [num_skip_levels: u8]
    /// repeat num_skip_levels times:
    ///   [level_len: varint] [doc_id: u32] * level_len
    ///
    /// // Sections 1 and 2 — unchanged from v1/v2
    ///
    /// // Section 3: weights — only when any_weights == 1
    /// repeat N times: [weight: f32]
    ///
    /// // Section 4: positions — only when any_positions == 1
    /// ```
    ///
    /// Every posting the writer produces carries the default weight of
    /// `1.0`, so in practice Section 3 disappears entirely and the list
    /// shrinks by `4N - 1` bytes: four per posting, less the one header
    /// byte per list.
    ///
    /// The saving is not paid for with a lossy format. A non-`1.0`
    /// weight still round-trips exactly, because it flips `any_weights`
    /// and brings Section 3 back.
    ///
    /// Which decoder a reader must use is gated by the sibling `.dict`
    /// file's version, not by anything in this payload — see
    /// [`BlockTermDictionary::posting_format_version`](crate::lexical::index::structures::dictionary::BlockTermDictionary::posting_format_version).
    ///
    /// # Arguments
    ///
    /// * `writer` - The structured output writer.
    pub fn encode_v3<W: StorageOutput>(&self, writer: &mut StructWriter<W>) -> Result<()> {
        self.encode_header_and_payload(writer, PostingFormat::V3)
    }

    /// Encode the posting list in v4 format, the one the writer uses: v3
    /// without the skip table (Issue #1929).
    ///
    /// ```text
    /// [term: string]
    /// [total_frequency: varint]
    /// [doc_frequency: varint]
    /// [posting_count N: varint]
    /// [any_positions: u8]
    /// [any_weights: u8]
    ///
    /// // Sections 1 and 2 — unchanged
    ///
    /// // Section 3: weights — only when any_weights == 1
    /// repeat N times: [weight: f32]
    ///
    /// // Section 4: positions — only when any_positions == 1
    /// ```
    ///
    /// Nothing read the table since `skip_to` gallops over the doc ids
    /// (Issue #1854); the decoder only checked it against them and dropped
    /// it (Issue #1858). It took one level-count byte per list and a `u32`
    /// for every eighth posting, and more for the upper levels: about 4/7
    /// of a byte per posting and 6-9% of a segment's postings. Which
    /// decoder a reader must use is gated by the sibling `.dict` file's
    /// version, as for v3.
    ///
    /// # Arguments
    ///
    /// * `writer` - The structured output writer.
    pub fn encode_v4<W: StorageOutput>(&self, writer: &mut StructWriter<W>) -> Result<()> {
        self.encode_header_and_payload(writer, PostingFormat::V4)
    }

    /// Shared encoder for every on-disk version.
    ///
    /// The versions differ on two independent axes, both carried by
    /// [`PostingFormat`]: whether the **Skip levels** section is emitted
    /// between the header and Section 1 (v2 and v3), and whether the
    /// **weights** section is gated by an `any_weights` header byte
    /// rather than written unconditionally (v3 and v4).
    ///
    /// # Arguments
    ///
    /// * `writer` - The structured output writer.
    /// * `format` - The on-disk version to emit.
    fn encode_header_and_payload<W: StorageOutput>(
        &self,
        writer: &mut StructWriter<W>,
        format: PostingFormat,
    ) -> Result<()> {
        writer.write_string(&self.term)?;
        writer.write_varint(self.total_frequency)?;
        writer.write_varint(self.doc_frequency)?;

        let n = self.postings.len();
        writer.write_varint(n as u64)?;

        let any_positions = self.postings.iter().any(|p| p.positions.is_some());
        writer.write_u8(u8::from(any_positions))?;

        // v3 onward: one byte per posting *list* buys the right to drop
        // four bytes per *posting*. Written even when N is 0 so the
        // decoder's header read stays fixed-width.
        let any_weights = format.has_weight_flag() && self.postings.iter().any(|p| p.weight != 1.0);
        if format.has_weight_flag() {
            writer.write_u8(u8::from(any_weights))?;
        }

        if format.has_skip_levels() {
            // Build the skip table from the in-memory postings. The
            // doc_ids we send through `build_skip_levels` must match
            // the ones the bit-packer is about to emit — we already
            // enforce `doc_id ≤ u32::MAX` in Section 1, so reuse the
            // same conversion + overflow check here.
            let mut doc_ids_u32 = Vec::with_capacity(n);
            for posting in &self.postings {
                let did = posting.doc_id;
                doc_ids_u32.push(u32::try_from(did).map_err(|_| {
                    LaurusError::index(format!(
                        "doc_id {did} exceeds u32::MAX; segment is too large for bit-packed posting format"
                    ))
                })?);
            }
            let levels = build_skip_levels(&doc_ids_u32);
            writer.write_u8(u8::try_from(levels.len()).map_err(|_| {
                LaurusError::index(format!(
                    "skip level count {} exceeds u8::MAX; refusing to encode",
                    levels.len()
                ))
            })?)?;
            for level in &levels {
                writer.write_varint(level.len() as u64)?;
                for &did in level {
                    writer.write_u32(did)?;
                }
            }
        }

        if n == 0 {
            return Ok(());
        }

        let bitpacker = BitPacker4x::new();
        let full_blocks = n / POSTING_BLOCK_LEN;
        let tail = n % POSTING_BLOCK_LEN;

        // Section 1: doc_ids (FOR + sorted-delta bit-pack).
        let mut doc_buf = [0u32; POSTING_BLOCK_LEN];
        // Reusable scratch for the largest possible packed block (32 bits per
        // value * 128 / 8 = 512 bytes).
        let mut packed = vec![0u8; 32 * POSTING_BLOCK_LEN / 8];
        let mut initial: u32 = 0;
        for b in 0..full_blocks {
            for (i, slot) in doc_buf.iter_mut().enumerate() {
                let did = self.postings[b * POSTING_BLOCK_LEN + i].doc_id;
                *slot = u32::try_from(did).map_err(|_| {
                    LaurusError::index(format!(
                        "doc_id {did} exceeds u32::MAX; segment is too large for bit-packed posting format"
                    ))
                })?;
            }
            let num_bits = bitpacker.num_bits_sorted(initial, &doc_buf);
            let bytes = num_bits as usize * POSTING_BLOCK_LEN / 8;
            bitpacker.compress_sorted(initial, &doc_buf, &mut packed[..bytes], num_bits);
            writer.write_u8(num_bits)?;
            writer.write_raw(&packed[..bytes])?;
            initial = doc_buf[POSTING_BLOCK_LEN - 1];
        }
        // Tail doc_ids (varint deltas continuing from `initial`).
        let mut prev_did: u64 = initial as u64;
        for i in 0..tail {
            let did = self.postings[full_blocks * POSTING_BLOCK_LEN + i].doc_id;
            // Reject overflow even in the tail so reads stay symmetric.
            u32::try_from(did).map_err(|_| {
                LaurusError::index(format!(
                    "doc_id {did} exceeds u32::MAX; segment is too large for bit-packed posting format"
                ))
            })?;
            writer.write_varint(did - prev_did)?;
            prev_did = did;
        }

        // Section 2: frequencies (raw bit-pack).
        let mut freq_buf = [0u32; POSTING_BLOCK_LEN];
        for b in 0..full_blocks {
            for (i, slot) in freq_buf.iter_mut().enumerate() {
                *slot = self.postings[b * POSTING_BLOCK_LEN + i].frequency;
            }
            let num_bits = bitpacker.num_bits(&freq_buf);
            let bytes = num_bits as usize * POSTING_BLOCK_LEN / 8;
            bitpacker.compress(&freq_buf, &mut packed[..bytes], num_bits);
            writer.write_u8(num_bits)?;
            writer.write_raw(&packed[..bytes])?;
        }
        for i in 0..tail {
            let freq = self.postings[full_blocks * POSTING_BLOCK_LEN + i].frequency;
            writer.write_varint(freq as u64)?;
        }

        // Section 3: weights (raw f32). v1/v2 always carry it; v3 emits
        // it only when some posting deviates from the 1.0 default, which
        // no writer in this crate ever does (#553).
        if !format.has_weight_flag() || any_weights {
            for posting in &self.postings {
                writer.write_f32(posting.weight)?;
            }
        }

        // Section 4: positions (only when at least one posting carries them).
        if any_positions {
            for posting in &self.postings {
                if let Some(positions) = &posting.positions {
                    // Positions are written in ascending order, sorting a
                    // copy when they are not (Issue #1235). Each is stored as
                    // an unsigned delta from the previous one, so a position
                    // below its predecessor cannot be written: the saturating
                    // delta used before flattened it to a repeat, and
                    // `[5, 3]` read back as `[5, 5]`. Sorting keeps every
                    // position: `Posting` holds nothing parallel to them, and
                    // phrase matching looks positions up with `contains`.
                    // Repeats stay — positions saturated at `u32::MAX` repeat
                    // in a valid list. Only a hand-built `AnalyzedDocument`,
                    // or `add_posting` appending a second upsert of the same
                    // document, produces them out of order.
                    let positions: Cow<'_, [u32]> = if positions.is_sorted() {
                        Cow::Borrowed(positions)
                    } else {
                        let mut sorted = positions.clone();
                        sorted.sort_unstable();
                        Cow::Owned(sorted)
                    };
                    writer.write_u8(1)?;
                    writer.write_varint(positions.len() as u64)?;
                    let mut prev_pos = 0u32;
                    for &pos in positions.iter() {
                        writer.write_varint(u64::from(pos - prev_pos))?;
                        prev_pos = pos;
                    }
                } else {
                    writer.write_u8(0)?;
                }
            }
        }

        Ok(())
    }

    /// Decode a posting list previously written by [`Self::encode`] in
    /// SoA-native form, **without** an intermediate `Vec<Posting>`
    /// reassembly.
    ///
    /// This is the fast path for the query hot loop: callers can store the
    /// returned [`DecodedPostingList`] in their iterator directly and serve
    /// `doc_id` / `term_freq` / `weight` from the parallel `u32` / `f32`
    /// slices, avoiding both the malloc and the AoS struct stride that the
    /// `Vec<Posting>` form pays.
    ///
    /// # Arguments
    ///
    /// * `reader` - The structured input reader positioned at a posting-list
    ///   header.
    pub fn decode_soa<R: StorageInput>(reader: &mut StructReader<R>) -> Result<DecodedPostingList> {
        Self::decode_soa_inner(reader, PostingFormat::V1, None)
    }

    /// Decode a posting list previously written by [`Self::encode_v2`]
    /// (#503). The on-disk skip levels are checked against `doc_ids` (Issue
    /// #1224), then dropped (Issue #1858).
    ///
    /// # Arguments
    ///
    /// * `reader` - The structured input reader positioned at a v2
    ///   posting-list header.
    pub fn decode_soa_v2<R: StorageInput>(
        reader: &mut StructReader<R>,
    ) -> Result<DecodedPostingList> {
        Self::decode_soa_inner(reader, PostingFormat::V2, None)
    }

    /// Decode a posting list previously written by [`Self::encode_v3`]
    /// (#553).
    ///
    /// When the segment omitted Section 3 — the ordinary case, since
    /// every weight is `1.0` — the returned
    /// [`DecodedPostingList::weights`] is left **empty** rather than
    /// filled with `n` copies of `1.0`. Materialising them would add an
    /// allocation to the read path to represent exactly the information
    /// the format just finished not storing. Empty therefore means
    /// "all `1.0`", and
    /// [`DecodedPostingList::into_posting_list`] expands it on demand.
    ///
    /// # Arguments
    ///
    /// * `reader` - The structured input reader positioned at a v3
    ///   posting-list header.
    pub fn decode_soa_v3<R: StorageInput>(
        reader: &mut StructReader<R>,
    ) -> Result<DecodedPostingList> {
        Self::decode_soa_inner(reader, PostingFormat::V3, None)
    }

    /// Decode a posting list previously written by [`Self::encode_v4`]:
    /// as [`Self::decode_soa_v3`], with no skip table to read (Issue
    /// #1929).
    ///
    /// # Arguments
    ///
    /// * `reader` - The structured input reader positioned at a v4
    ///   posting-list header.
    pub fn decode_soa_v4<R: StorageInput>(
        reader: &mut StructReader<R>,
    ) -> Result<DecodedPostingList> {
        Self::decode_soa_inner(reader, PostingFormat::V4, None)
    }

    /// Decode a posting list of a segment that holds `max_postings`
    /// documents (Issue #1220), dispatching on the dictionary's
    /// posting-format `version`: 1 to 3 by number, anything else as v4.
    ///
    /// A posting list cannot hold more postings than its segment has
    /// documents, so a larger `n` is rejected as corruption before anything
    /// is allocated for it. The byte count cannot give this bound: a
    /// bit-packed block whose `num_bits` is 0 holds 128 postings in a single
    /// byte. It holds for every segment that reaches this decoder:
    ///
    /// - a flush builds its lists from the buffered documents, and
    ///   `add_posting` folds repeats of one document into a single posting;
    /// - a merge writes only the documents it emits;
    /// - `max_postings` counts deleted documents too, which stay in the
    ///   postings until the reader filters them out.
    ///
    /// Writers before #400 could leave postings of deleted buffered
    /// documents behind, but their dictionaries (HTDC / STDC) are rejected
    /// before any posting list is decoded.
    ///
    /// Only tests call it since segments are read in posting format v5
    /// (Issue #589); it goes with the v1 to v4 readers.
    #[cfg(test)]
    pub(crate) fn decode_soa_for_segment<R: StorageInput>(
        reader: &mut StructReader<R>,
        version: u32,
        max_postings: u64,
    ) -> Result<DecodedPostingList> {
        Self::decode_soa_inner(
            reader,
            PostingFormat::from_version(version),
            Some(max_postings),
        )
    }

    /// Decode a posting list of a segment that holds `max_postings` documents
    /// as far as its doc ids, for a caller that needs no more than the set of
    /// documents (Issue #1740). `version` and `max_postings` are those of
    /// [`Self::decode_soa_for_segment`], and so are the checks on what is
    /// read.
    ///
    /// # Arguments
    ///
    /// * `reader` - The structured input reader positioned at a posting-list
    ///   header. It is left after the doc ids.
    /// * `version` - The dictionary's posting-format version.
    /// * `max_postings` - The number of documents the segment holds, deleted
    ///   ones included.
    ///
    /// # Errors
    ///
    /// Returns an error if the list cannot be read or is corrupted.
    ///
    /// Only tests call it since segments are read in posting format v5
    /// (Issue #589); it goes with the v1 to v4 readers.
    #[cfg(test)]
    pub(crate) fn decode_doc_ids_for_segment<R: StorageInput>(
        reader: &mut StructReader<R>,
        version: u32,
        max_postings: u64,
    ) -> Result<DecodedDocIds> {
        Self::decode_doc_ids(
            reader,
            PostingFormat::from_version(version),
            Some(max_postings),
        )
    }

    /// Bound a posting list's declared count `n` before anything is
    /// allocated for it, and narrow it to `usize` (Issue #1220).
    ///
    /// Two bounds apply: the segment's document count, when the caller
    /// knows it (see `decode_soa_for_segment`), and the fewest bytes
    /// the rest of the list can occupy. Each full block of 128 postings
    /// costs at least its two `num_bits` bytes (doc ids and frequencies, the
    /// packed payloads possibly empty); each tail posting at least a
    /// one-byte doc-id delta and a one-byte frequency; each weight four
    /// bytes; and each posting's positions at least their presence byte. A
    /// valid list always fits both.
    fn bounded_posting_count<R: StorageInput>(
        reader: &StructReader<R>,
        n: u64,
        any_weights: bool,
        any_positions: bool,
        max_postings: Option<u64>,
    ) -> Result<usize> {
        if let Some(max_postings) = max_postings
            && n > max_postings
        {
            return Err(LaurusError::index(format!(
                "posting list: header declares {n} postings but the segment holds only \
                 {max_postings} documents — segment is corrupted"
            )));
        }
        let block = POSTING_BLOCK_LEN as u64;
        let per_posting = if any_weights { 4 } else { 0 } + u64::from(any_positions);
        let min_bytes = (n / block)
            .saturating_mul(2)
            .saturating_add((n % block).saturating_mul(2))
            .saturating_add(n.saturating_mul(per_posting));
        let available = reader.remaining();
        if min_bytes > available {
            return Err(LaurusError::index(format!(
                "posting list: header declares {n} postings, which take at least {min_bytes} \
                 bytes, but only {available} bytes are left in the file — segment is corrupted"
            )));
        }
        checked_usize(n, "posting list posting count")
    }

    /// A block's `num_bits` byte, rejected above 32 (Issue #1220): no `u32`
    /// needs more, and `bitpacking` panics on a wider one.
    fn checked_num_bits(num_bits: u8) -> Result<u8> {
        if num_bits > 32 {
            return Err(LaurusError::index(format!(
                "posting list: a block declares {num_bits} bits per value, more than 32 — \
                 segment is corrupted"
            )));
        }
        Ok(num_bits)
    }

    /// A presence flag byte — `any_positions`, `any_weights` or a posting's
    /// `has_positions` — rejected unless it is 0 or 1 (Issue #1235). Every
    /// writer stores a `bool`, so another value means the bytes are not
    /// the list the header describes.
    fn read_flag<R: StorageInput>(reader: &mut StructReader<R>, what: &str) -> Result<bool> {
        match reader.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            byte => Err(LaurusError::index(format!(
                "posting list: the {what} flag is {byte}, not 0 or 1 — segment is corrupted"
            ))),
        }
    }

    /// Decoded doc ids, rejected unless strictly ascending (Issue #1235).
    ///
    /// `add_posting` keeps a list sorted and free of repeats, and the
    /// readers depend on it: `skip_to` gallops over the doc ids and
    /// binary-searches them (Issue #1854), and a repeated id would be
    /// yielded twice. The
    /// encoding does not guarantee it: a full block is unpacked with
    /// wrapping deltas, so a corrupt one can descend, and a tail delta of 0
    /// repeats an id.
    ///
    /// The scan folds without an early exit so it vectorises; the offending
    /// pair is located only once it has failed.
    fn check_ascending_doc_ids(doc_ids: &[u32]) -> Result<()> {
        let out_of_order = doc_ids
            .windows(2)
            .fold(false, |bad, pair| bad | (pair[0] >= pair[1]));
        if !out_of_order {
            return Ok(());
        }
        let i = doc_ids
            .windows(2)
            .position(|pair| pair[0] >= pair[1])
            .unwrap_or_default();
        Err(LaurusError::index(format!(
            "posting list: doc ids are not strictly ascending, {} at posting {} follows {} — \
             segment is corrupted",
            doc_ids[i + 1],
            i + 1,
            doc_ids[i]
        )))
    }

    /// A skip table read from disk, rejected unless it is the one the
    /// writer builds from `doc_ids` (Issue #1224). Formats without an
    /// on-disk table have nothing to check.
    fn check_skip_levels(
        format: PostingFormat,
        levels: &[Vec<u32>],
        doc_ids: &[u32],
    ) -> Result<()> {
        if format.has_skip_levels() && !skip_levels_match(levels, doc_ids) {
            return Err(LaurusError::index(format!(
                "posting list: the skip table does not match the one built from its {} doc ids \
                 (level count {}) — segment is corrupted",
                doc_ids.len(),
                levels.len()
            )));
        }
        Ok(())
    }

    /// Decode a posting list's header, skip levels and doc ids: the part that
    /// [`Self::decode_soa_inner`] goes on from.
    ///
    /// # Arguments
    ///
    /// Those of [`Self::decode_soa_inner`].
    fn decode_doc_ids<R: StorageInput>(
        reader: &mut StructReader<R>,
        format: PostingFormat,
        max_postings: Option<u64>,
    ) -> Result<DecodedDocIds> {
        let term = reader.read_string()?;
        let total_frequency = reader.read_varint()?;
        let doc_frequency = reader.read_varint()?;
        let n = reader.read_varint()?;
        let any_positions = Self::read_flag(reader, "any_positions")?;

        // v3 onward: does Section 3 exist at all? Older versions always
        // wrote it, so they read as if the flag were set (#553).
        let any_weights = if format.has_weight_flag() {
            Self::read_flag(reader, "any_weights")?
        } else {
            true
        };

        // v2 and v3 section: multi-level skip table, absent from v4 (Issue
        // #1929). In v2 and v3 it is always present (even for short
        // posting lists where `num_skip_levels = 0`), so the byte layout
        // stays deterministic. It is read only to be checked
        // against the doc ids below, then dropped (Issue #1858): nothing
        // reads it since `skip_to` gallops over the doc ids (Issue #1854),
        // but a table that disagrees with them shows a damaged posting list,
        // including some damage to the doc ids themselves.
        let mut disk_skip_levels: Vec<Vec<u32>> = Vec::new();
        if format.has_skip_levels() {
            let num_levels = reader.read_u8()? as usize;
            disk_skip_levels.reserve(num_levels);
            for _ in 0..num_levels {
                let level_len = reader.read_varint()?;
                // Each skip entry is a fixed-width u32 (Issue #1220).
                let level_len = checked_capacity_u64(
                    level_len,
                    4,
                    reader.remaining(),
                    "posting skip level length",
                )?;
                let mut level = Vec::with_capacity(level_len);
                for _ in 0..level_len {
                    level.push(reader.read_u32()?);
                }
                disk_skip_levels.push(level);
            }
        }

        let n = Self::bounded_posting_count(reader, n, any_weights, any_positions, max_postings)?;
        let bitpacker = BitPacker4x::new();
        let full_blocks = n / POSTING_BLOCK_LEN;
        let tail = n % POSTING_BLOCK_LEN;

        // Section 1: doc_ids.
        //
        // Issue #504: prefer the zero-copy `read_raw_with` path so
        // mmap-backed segments hand the compressed block straight to
        // `bitpacking` without the intermediate `Vec<u8>` allocation +
        // `copy_from_slice` that `read_raw` would otherwise perform.
        // The fallback (buffered file I/O) still works through the
        // same callback — it just routes through a heap buffer.
        let mut doc_ids: Vec<u32> = Vec::with_capacity(n);
        let mut buf = [0u32; POSTING_BLOCK_LEN];
        let mut initial: u32 = 0;
        for _ in 0..full_blocks {
            let num_bits = Self::checked_num_bits(reader.read_u8()?)?;
            let bytes = num_bits as usize * POSTING_BLOCK_LEN / 8;
            reader.read_raw_with(bytes, |compressed| {
                bitpacker.decompress_sorted(initial, compressed, &mut buf, num_bits);
            })?;
            doc_ids.extend_from_slice(&buf);
            initial = buf[POSTING_BLOCK_LEN - 1];
        }
        let mut prev_did = initial;
        for _ in 0..tail {
            let delta = reader.read_varint()?;
            // Added in u64 and checked, so a corrupt delta can neither
            // overflow the add nor be truncated (Issue #1224).
            let did = u64::from(prev_did)
                .checked_add(delta)
                .and_then(|did| u32::try_from(did).ok())
                .ok_or_else(|| {
                    LaurusError::index(format!(
                        "posting list: doc id delta {delta} after {prev_did} exceeds u32::MAX — \
                         segment is corrupted"
                    ))
                })?;
            doc_ids.push(did);
            prev_did = did;
        }
        Self::check_ascending_doc_ids(&doc_ids)?;
        Self::check_skip_levels(format, &disk_skip_levels, &doc_ids)?;

        Ok(DecodedDocIds {
            term,
            doc_ids,
            total_frequency,
            doc_frequency,
            any_positions,
            any_weights,
        })
    }

    /// Shared decoder for every on-disk version.
    ///
    /// The versions differ on two independent axes, both carried by
    /// [`PostingFormat`]: whether the **Skip levels** section is in the
    /// input stream, to be checked and dropped (v2 and v3; v1 and v4 have
    /// none),
    /// and whether the **weights** section is gated by an `any_weights`
    /// header byte rather than always present (v3 onward).
    ///
    /// # Arguments
    ///
    /// * `reader` - The structured input reader positioned at a
    ///   posting-list header.
    /// * `format` - The on-disk version the stream is known to be in.
    /// * `max_postings` - The segment's document count, when known: an upper
    ///   bound on the list's postings (see `decode_soa_for_segment`).
    fn decode_soa_inner<R: StorageInput>(
        reader: &mut StructReader<R>,
        format: PostingFormat,
        max_postings: Option<u64>,
    ) -> Result<DecodedPostingList> {
        let DecodedDocIds {
            term,
            doc_ids,
            total_frequency,
            doc_frequency,
            any_positions,
            any_weights,
        } = Self::decode_doc_ids(reader, format, max_postings)?;
        let n = doc_ids.len();
        if n == 0 {
            return Ok(DecodedPostingList {
                term,
                doc_ids,
                frequencies: Vec::new(),
                weights: Vec::new(),
                positions: if any_positions {
                    Some(Vec::new())
                } else {
                    None
                },
                total_frequency,
                doc_frequency,
            });
        }

        let bitpacker = BitPacker4x::new();
        let full_blocks = n / POSTING_BLOCK_LEN;
        let tail = n % POSTING_BLOCK_LEN;
        let mut buf = [0u32; POSTING_BLOCK_LEN];

        // Section 2: frequencies (same zero-copy block path).
        let mut frequencies: Vec<u32> = Vec::with_capacity(n);
        for _ in 0..full_blocks {
            let num_bits = Self::checked_num_bits(reader.read_u8()?)?;
            let bytes = num_bits as usize * POSTING_BLOCK_LEN / 8;
            reader.read_raw_with(bytes, |compressed| {
                bitpacker.decompress(compressed, &mut buf, num_bits);
            })?;
            frequencies.extend_from_slice(&buf);
        }
        for _ in 0..tail {
            let frequency = reader.read_varint()?;
            frequencies.push(u32::try_from(frequency).map_err(|_| {
                LaurusError::index(format!(
                    "posting list: frequency {frequency} exceeds u32::MAX — segment is corrupted"
                ))
            })?);
        }

        // Section 3: weights — absent in v3 when every weight is the
        // 1.0 default. Left empty rather than expanded, so the common
        // case costs no allocation; empty means all-1.0 (#553).
        let mut weights: Vec<f32> = Vec::new();
        if any_weights {
            weights.reserve_exact(n);
            for _ in 0..n {
                weights.push(reader.read_f32()?);
            }
        }

        // Section 4: positions (only materialised when at least one posting
        // carries them; absent otherwise to keep the SoA path zero-allocation
        // for the common BM25 / boolean case).
        let positions = if any_positions {
            let mut out: Vec<Option<Vec<u32>>> = Vec::with_capacity(n);
            for (&doc_id, &frequency) in doc_ids.iter().zip(&frequencies) {
                let has = Self::read_flag(reader, "has_positions")?;
                if has {
                    let count = reader.read_varint()?;
                    // Each position is a varint of at least one byte (Issue
                    // #1220).
                    let count = checked_capacity_u64(
                        count,
                        1,
                        reader.remaining(),
                        "posting position count",
                    )?;
                    // A posting's frequency is the number of its positions:
                    // `Posting::with_positions` sets it so, and
                    // `add_posting` adds both when it merges (Issue #1235).
                    if count as u64 != u64::from(frequency) {
                        return Err(LaurusError::index(format!(
                            "posting list: doc {doc_id} has {count} positions but a frequency \
                             of {frequency} — segment is corrupted"
                        )));
                    }
                    let mut p = Vec::with_capacity(count);
                    let mut prev_pos = 0u32;
                    for _ in 0..count {
                        let delta = reader.read_varint()?;
                        // The writer stores `pos - prev_pos` over sorted
                        // positions, so every real position stays within u32 —
                        // including a saturated, repeated `u32::MAX` (Issue
                        // #1224).
                        let pos = u32::try_from(delta)
                            .ok()
                            .and_then(|delta| prev_pos.checked_add(delta))
                            .ok_or_else(|| {
                                LaurusError::index(format!(
                                    "posting list: position delta {delta} after {prev_pos} \
                                     exceeds u32::MAX — segment is corrupted"
                                ))
                            })?;
                        p.push(pos);
                        prev_pos = pos;
                    }
                    out.push(Some(p));
                } else {
                    out.push(None);
                }
            }
            Some(out)
        } else {
            None
        };

        Ok(DecodedPostingList {
            term,
            doc_ids,
            frequencies,
            weights,
            positions,
            total_frequency,
            doc_frequency,
        })
    }

    /// Decode a posting list previously written by [`Self::encode`] into the
    /// AoS [`Vec<Posting>`] form. Thin wrapper over [`Self::decode_soa`] kept
    /// for callers that need positions per `Posting` or want a back-compat
    /// view.
    ///
    /// # Arguments
    ///
    /// * `reader` - The structured input reader positioned at a posting-list
    ///   header.
    pub fn decode<R: StorageInput>(reader: &mut StructReader<R>) -> Result<Self> {
        Ok(Self::decode_soa(reader)?.into_posting_list())
    }

    /// Decode a posting list previously written by [`Self::encode_v2`]
    /// into the AoS [`Vec<Posting>`] form (#503). The on-disk skip
    /// levels are consumed but discarded — AoS callers (tests, legacy
    /// code paths) do not use them.
    ///
    /// # Arguments
    ///
    /// * `reader` - The structured input reader positioned at a v2
    ///   posting-list header.
    pub fn decode_v2<R: StorageInput>(reader: &mut StructReader<R>) -> Result<Self> {
        Ok(Self::decode_soa_v2(reader)?.into_posting_list())
    }

    /// Decode a posting list previously written by [`Self::encode_v3`]
    /// into AoS form (#553).
    ///
    /// A v3 segment that omitted Section 3 yields postings whose
    /// `weight` is `1.0`, reconstructed from the empty-weights
    /// convention rather than read from disk.
    ///
    /// # Arguments
    ///
    /// * `reader` - The structured input reader positioned at a v3
    ///   posting-list header.
    ///
    /// # Returns
    ///
    /// The decoded posting list.
    pub fn decode_v3<R: StorageInput>(reader: &mut StructReader<R>) -> Result<Self> {
        Ok(Self::decode_soa_v3(reader)?.into_posting_list())
    }
}

/// Simple in-memory posting list iterator.
///
/// # Purpose
/// Used for sequentially processing a `Vec<Posting>` in memory.
///
/// # Implemented Traits
/// - Standard Rust `Iterator` trait
/// - Does NOT implement `reader::PostingIterator` trait
///
/// # Features
/// - Basic iteration (`next()` only)
/// - No skip functionality
/// - No block caching
///
/// # Use Cases
/// - When you need to process an in-memory `Vec<Posting>` rather than reading from an index
/// - When advanced query features (like `skip_to()`) are not needed
pub struct PostingIterator {
    postings: Vec<Posting>,
    position: usize,
}

impl PostingIterator {
    /// Create a new posting iterator.
    pub fn new(postings: Vec<Posting>) -> Self {
        PostingIterator {
            postings,
            position: 0,
        }
    }

    /// Create an empty iterator.
    pub fn empty() -> Self {
        PostingIterator {
            postings: Vec::new(),
            position: 0,
        }
    }

    /// Get the current posting.
    pub fn current(&self) -> Option<&Posting> {
        self.postings.get(self.position)
    }

    /// Advance to the next posting.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Option<&Posting> {
        if self.position < self.postings.len() {
            let posting = &self.postings[self.position];
            self.position += 1;
            Some(posting)
        } else {
            None
        }
    }

    /// Skip to the first posting with doc_id >= target.
    pub fn skip_to(&mut self, target_doc_id: u64) -> bool {
        while self.position < self.postings.len() {
            if self.postings[self.position].doc_id >= target_doc_id {
                return true;
            }
            self.position += 1;
        }
        false
    }

    /// Check if the iterator is exhausted.
    pub fn is_exhausted(&self) -> bool {
        self.position >= self.postings.len()
    }

    /// Get the total number of postings.
    pub fn len(&self) -> usize {
        self.postings.len()
    }

    /// Check if empty.
    pub fn is_empty(&self) -> bool {
        self.postings.is_empty()
    }
}

impl Iterator for PostingIterator {
    type Item = Posting;

    fn next(&mut self) -> Option<Self::Item> {
        if self.position < self.postings.len() {
            let posting = self.postings[self.position].clone();
            self.position += 1;
            Some(posting)
        } else {
            None
        }
    }
}

/// An in-memory index mapping terms to posting lists.
///
/// This is a lightweight data structure used for building segments.
/// It maintains a hash map from terms to their posting lists and provides
/// efficient methods for adding postings and serializing to storage.
#[derive(Debug)]
pub struct TermPostingIndex {
    /// Term dictionary mapping terms to posting lists.
    terms: AHashMap<String, PostingList>,
    /// Total number of documents indexed.
    doc_count: u64,
    /// Total number of terms indexed.
    term_count: u64,
    /// Heap bytes held by the posting lists and every term string, keys
    /// included (Issue #1168). Kept up to date by [`Self::add_posting`] and
    /// recomputed by [`Self::retain_docs`]; [`Self::heap_bytes`] adds the
    /// hash table's own slots on top.
    list_bytes: usize,
}

impl TermPostingIndex {
    /// Create a new empty term posting index.
    pub fn new() -> Self {
        TermPostingIndex {
            terms: AHashMap::new(),
            doc_count: 0,
            term_count: 0,
            list_bytes: 0,
        }
    }

    /// Add a posting to the index.
    pub fn add_posting(&mut self, term: String, posting: Posting) {
        if let Some(list) = self.terms.get_mut(&term) {
            self.list_bytes += list.add_posting(posting);
            return;
        }
        let mut list = PostingList::new(term.clone());
        self.list_bytes += term.capacity() + list.term.capacity() + list.add_posting(posting);
        self.terms.insert(term, list);
        self.term_count += 1;
    }

    /// Estimated heap bytes this index holds: every posting list (postings,
    /// positions, term strings) by capacity, plus the hash table's slots
    /// (Issue #1168). O(1); feeds the writer's flush budget.
    pub fn heap_bytes(&self) -> usize {
        // One `(key, list)` pair plus hashbrown's one control byte per slot.
        let slot = std::mem::size_of::<(String, PostingList)>() + 1;
        self.list_bytes + self.terms.capacity() * slot
    }

    /// [`Self::list_bytes`] computed from the lists themselves.
    fn list_bytes_from_scratch(&self) -> usize {
        self.terms
            .iter()
            .map(|(key, list)| key.capacity() + list.heap_bytes())
            .sum()
    }

    /// Add multiple postings for a document.
    pub fn add_document(&mut self, doc_id: u64, terms: Vec<(String, u32, Option<Vec<u32>>)>) {
        for (term, frequency, positions) in terms {
            let posting = if let Some(positions) = positions {
                Posting::with_positions(doc_id, positions)
            } else {
                Posting::with_frequency(doc_id, frequency)
            };

            self.add_posting(term, posting);
        }

        self.doc_count = self.doc_count.max(doc_id + 1);
    }

    /// Get a posting list for a term.
    pub fn get_posting_list(&self, term: &str) -> Option<&PostingList> {
        self.terms.get(term)
    }

    /// Get an iterator for a term.
    pub fn get_posting_iterator(&self, term: &str) -> PostingIterator {
        match self.terms.get(term) {
            Some(posting_list) => PostingIterator::new(posting_list.postings.clone()),
            None => PostingIterator::empty(),
        }
    }

    /// Get the number of documents in the index.
    pub fn doc_count(&self) -> u64 {
        self.doc_count
    }

    /// Get the number of unique terms in the index.
    pub fn term_count(&self) -> u64 {
        self.term_count
    }

    /// Get all terms in the index.
    pub fn terms(&self) -> impl Iterator<Item = &String> {
        self.terms.keys()
    }

    /// Optimize the index by optimizing all posting lists.
    pub fn optimize(&mut self) {
        for posting_list in self.terms.values_mut() {
            posting_list.optimize();
        }
    }

    /// Keep only the postings whose doc_id satisfies `keep`, and drop every
    /// posting list that ends up empty (Issue #1168: how the writer purges
    /// removed documents without re-deriving the postings it keeps).
    ///
    /// Each list keeps its order, so a doc_id-ascending list stays
    /// ascending. `total_frequency` and `doc_frequency` are recomputed from
    /// the postings left, which is what `PostingList::add_posting` keeps them
    /// equal to. `term_count` follows the lists that remain; `doc_count` is
    /// left alone.
    ///
    /// # Returns
    ///
    /// The number of postings left across all lists.
    pub fn retain_docs(&mut self, keep: impl Fn(u64) -> bool) -> u64 {
        let mut remaining = 0u64;
        self.terms.retain(|_, list| {
            list.postings.retain(|posting| keep(posting.doc_id));
            list.doc_frequency = list.postings.len() as u64;
            list.total_frequency = list.postings.iter().map(|p| p.frequency as u64).sum();
            remaining += list.doc_frequency;
            !list.postings.is_empty()
        });
        self.term_count = self.terms.len() as u64;
        self.list_bytes = self.list_bytes_from_scratch();
        remaining
    }

    /// On-disk version of the [`TermPostingIndex`] format used by
    /// [`Self::write_to_storage`]. Version 2 introduces the
    /// multi-level skip table per posting list (#503); version 3 makes
    /// the per-posting weights section conditional (#553). v1 and v2
    /// containers remain readable via [`Self::read_from_storage`]'s
    /// back-compat branches.
    ///
    /// Note that this `INVX` container is **not** what gates production
    /// segment reads — those dispatch on the sibling `.dict` header. See
    /// [`BlockTermDictionary::posting_format_version`](crate::lexical::index::structures::dictionary::BlockTermDictionary::posting_format_version).
    const ON_DISK_VERSION: u32 = 3;

    /// Write the inverted index to storage.
    pub fn write_to_storage<W: StorageOutput>(&self, writer: &mut StructWriter<W>) -> Result<()> {
        // Write header
        writer.write_u32(0x494E5658)?; // Magic number "INVX"
        writer.write_u32(Self::ON_DISK_VERSION)?;
        writer.write_varint(self.doc_count)?;
        writer.write_varint(self.term_count)?;
        writer.write_varint(self.terms.len() as u64)?;

        // Sort terms for deterministic output
        let mut sorted_terms: Vec<_> = self.terms.iter().collect();
        sorted_terms.sort_by_key(|(term, _)| *term);

        // v3: every posting list carries an on-disk skip table, and
        // omits its weights section unless some weight is not 1.0.
        for (_, posting_list) in sorted_terms {
            posting_list.encode_v3(writer)?;
        }

        Ok(())
    }

    /// Read an inverted index from storage.
    pub fn read_from_storage<R: StorageInput>(reader: &mut StructReader<R>) -> Result<Self> {
        // Read header
        let magic = reader.read_u32()?;
        if magic != 0x494E5658 {
            return Err(LaurusError::index("Invalid inverted index file format"));
        }

        let version = reader.read_u32()?;
        if !matches!(version, 1..=3) {
            return Err(LaurusError::index(format!(
                "Unsupported index version: {version}"
            )));
        }

        let doc_count = reader.read_varint()?;
        let term_count = reader.read_varint()?;
        let posting_list_count = reader.read_varint()?;
        // A v1 list takes at least five bytes — an empty term's length,
        // three varints and the positions flag — and later versions more
        // (Issue #1220).
        let posting_list_count = checked_capacity_u64(
            posting_list_count,
            5,
            reader.remaining(),
            "posting list count",
        )?;

        let mut terms = AHashMap::with_capacity(posting_list_count);

        // Dispatch posting-list decode by on-disk version. v1 segments
        // do not carry skip levels; v2 and v3 do, and the SoA decoder
        // checks them against the doc ids and drops them (Issue #1858). v3 additionally gates
        // the weights section on a header byte (#553).
        //
        // Matched exactly rather than with an ordered comparison: a
        // `>=` here would hand a newer payload to an older decoder,
        // which misreads the added header byte as the next field and
        // corrupts silently instead of failing.
        for _ in 0..posting_list_count {
            let posting_list = match version {
                1 => PostingList::decode(reader)?,
                2 => PostingList::decode_v2(reader)?,
                _ => PostingList::decode_v3(reader)?,
            };
            terms.insert(posting_list.term.clone(), posting_list);
        }

        let mut index = TermPostingIndex {
            terms,
            doc_count,
            term_count,
            list_bytes: 0,
        };
        index.list_bytes = index.list_bytes_from_scratch();
        Ok(index)
    }
}

impl Default for TermPostingIndex {
    fn default() -> Self {
        Self::new()
    }
}

/// Statistics about posting lists and the inverted index.
#[derive(Debug, Clone)]
pub struct PostingStats {
    /// Total number of posting lists.
    pub posting_list_count: usize,
    /// Total number of postings.
    pub total_postings: usize,
    /// Average postings per list.
    pub avg_postings_per_list: f64,
    /// Largest posting list size.
    pub max_posting_list_size: usize,
    /// Total compressed size in bytes.
    pub compressed_size: usize,
}

impl TermPostingIndex {
    /// Get statistics about the inverted index.
    pub fn stats(&self) -> PostingStats {
        let posting_list_count = self.terms.len();
        let total_postings: usize = self.terms.values().map(|pl| pl.postings.len()).sum();
        let avg_postings_per_list = if posting_list_count > 0 {
            total_postings as f64 / posting_list_count as f64
        } else {
            0.0
        };
        let max_posting_list_size = self
            .terms
            .values()
            .map(|pl| pl.postings.len())
            .max()
            .unwrap_or(0);

        PostingStats {
            posting_list_count,
            total_postings,
            avg_postings_per_list,
            max_posting_list_size,
            compressed_size: 0, // TODO: Calculate actual compressed size
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::Storage;

    use crate::storage::memory::MemoryStorage;
    use crate::storage::memory::MemoryStorageConfig;
    use std::sync::Arc;

    /// Issue #1168: `retain_docs` must leave each list's counters equal to
    /// what `add_posting` would have built from the postings kept, and must
    /// drop lists it empties.
    #[test]
    fn retain_docs_keeps_order_and_recomputes_counters() {
        let mut index = TermPostingIndex::new();
        index.add_posting("body:a".to_string(), Posting::with_positions(1, vec![0, 3]));
        index.add_posting("body:a".to_string(), Posting::with_positions(2, vec![1]));
        index.add_posting("body:a".to_string(), Posting::with_positions(4, vec![0]));
        index.add_posting("body:b".to_string(), Posting::with_frequency(2, 5));
        // Same doc again: merged into one posting with summed frequency.
        index.add_posting("body:a".to_string(), Posting::with_positions(4, vec![7]));

        let remaining = index.retain_docs(|id| id != 2);

        assert_eq!(remaining, 2);
        assert_eq!(index.term_count(), 1, "`body:b` only had doc 2");
        assert!(index.get_posting_list("body:b").is_none());

        let list = index.get_posting_list("body:a").unwrap();
        let ids: Vec<u64> = list.postings.iter().map(|p| p.doc_id).collect();
        assert_eq!(ids, vec![1, 4], "order is kept");
        assert_eq!(list.doc_frequency, 2);
        assert_eq!(list.total_frequency, 2 + 2);
        assert_eq!(list.postings[1].positions(), Some(&[0u32, 7][..]));
    }

    /// Issue #1168: the heap estimate `add_posting` maintains incrementally
    /// must equal the one computed from the lists, both while growing and
    /// after `retain_docs`.
    #[test]
    fn incremental_heap_bytes_match_a_recomputation() {
        let mut index = TermPostingIndex::new();
        assert_eq!(index.heap_bytes(), 0);

        for doc_id in 0..200u64 {
            for term in ["body:alpha", "body:beta", "tags:gamma"] {
                let positions: Vec<u32> = (0..(doc_id % 4) as u32 + 1).collect();
                index.add_posting(term.to_string(), Posting::with_positions(doc_id, positions));
            }
            // A second occurrence batch for the same doc merges positions in.
            index.add_posting(
                "body:alpha".to_string(),
                Posting::with_positions(doc_id, vec![9, 10]),
            );
            index.add_posting(
                format!("body:rare{doc_id}"),
                Posting::with_frequency(doc_id, 2),
            );
        }
        assert_eq!(index.list_bytes, index.list_bytes_from_scratch());
        let grown = index.heap_bytes();
        assert!(grown > 200 * 3 * std::mem::size_of::<Posting>());

        index.retain_docs(|id| id % 3 == 0);
        assert_eq!(index.list_bytes, index.list_bytes_from_scratch());
        assert!(
            index.heap_bytes() < grown,
            "dropped postings free their positions"
        );
    }

    #[test]
    fn test_posting_creation() {
        let posting = Posting::new(1);
        assert_eq!(posting.doc_id, 1);
        assert_eq!(posting.frequency, 1);
        assert_eq!(posting.positions, None);
        assert_eq!(posting.weight, 1.0);

        let posting = Posting::with_frequency(2, 5);
        assert_eq!(posting.doc_id, 2);
        assert_eq!(posting.frequency, 5);

        let posting = Posting::with_positions(3, vec![10, 20, 30]);
        assert_eq!(posting.doc_id, 3);
        assert_eq!(posting.frequency, 3);
        assert_eq!(posting.positions, Some(vec![10, 20, 30]));
    }

    #[test]
    fn test_posting_list() {
        let mut list = PostingList::new("test".to_string());
        assert!(list.is_empty());

        list.add_posting(Posting::new(1));
        list.add_posting(Posting::new(3));
        list.add_posting(Posting::new(2));

        assert_eq!(list.len(), 3);
        assert_eq!(list.doc_frequency, 3);

        // Should be sorted by doc_id
        let doc_ids: Vec<u64> = list.postings.iter().map(|p| p.doc_id).collect();
        assert_eq!(doc_ids, vec![1, 2, 3]);
    }

    #[test]
    fn test_posting_iterator() {
        let postings = vec![
            Posting::new(1),
            Posting::new(3),
            Posting::new(5),
            Posting::new(7),
        ];

        let mut iter = PostingIterator::new(postings);

        assert_eq!(iter.current().unwrap().doc_id, 1);
        assert_eq!(iter.next().unwrap().doc_id, 1);
        assert_eq!(iter.current().unwrap().doc_id, 3);

        // Test skip_to
        assert!(iter.skip_to(5));
        assert_eq!(iter.current().map(|p| p.doc_id), Some(5));
        assert_eq!(iter.current().unwrap().doc_id, 5);

        // Skip past end
        assert!(!iter.skip_to(10));
        assert!(iter.is_exhausted());
    }

    #[test]
    fn test_inverted_index() {
        let mut index = TermPostingIndex::new();

        // Add document 1: "hello world"
        index.add_document(
            1,
            vec![
                ("hello".to_string(), 1, Some(vec![0])),
                ("world".to_string(), 1, Some(vec![1])),
            ],
        );

        // Add document 2: "hello rust world"
        index.add_document(
            2,
            vec![
                ("hello".to_string(), 1, Some(vec![0])),
                ("rust".to_string(), 1, Some(vec![1])),
                ("world".to_string(), 1, Some(vec![2])),
            ],
        );

        assert_eq!(index.doc_count(), 3); // doc_id 2 + 1
        assert_eq!(index.term_count(), 3); // hello, world, rust

        // Test posting lists
        let hello_list = index.get_posting_list("hello").unwrap();
        assert_eq!(hello_list.postings.len(), 2);
        assert_eq!(hello_list.doc_frequency, 2);

        let rust_list = index.get_posting_list("rust").unwrap();
        assert_eq!(rust_list.postings.len(), 1);
        assert_eq!(rust_list.doc_frequency, 1);

        assert!(index.get_posting_list("nonexistent").is_none());
    }

    #[test]
    fn test_posting_list_encoding() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        let mut original_list = PostingList::new("test".to_string());
        original_list.add_posting(Posting::with_positions(1, vec![0, 5, 10]));
        original_list.add_posting(Posting::with_frequency(3, 2));
        original_list.add_posting(Posting::new(5));

        // Encode
        {
            let output = storage.create_output("test_posting.bin").unwrap();
            let mut writer = StructWriter::new(output);
            original_list.encode(&mut writer).unwrap();
            writer.close().unwrap();
        }

        // Decode
        {
            let input = storage.open_input("test_posting.bin").unwrap();
            let mut reader = StructReader::new(input).unwrap();
            let decoded_list = PostingList::decode(&mut reader).unwrap();

            assert_eq!(decoded_list.term, original_list.term);
            assert_eq!(decoded_list.postings.len(), original_list.postings.len());
            assert_eq!(decoded_list.doc_frequency, original_list.doc_frequency);
            assert_eq!(decoded_list.total_frequency, original_list.total_frequency);

            for (orig, decoded) in original_list
                .postings
                .iter()
                .zip(decoded_list.postings.iter())
            {
                assert_eq!(orig.doc_id, decoded.doc_id);
                assert_eq!(orig.frequency, decoded.frequency);
                assert_eq!(orig.positions, decoded.positions);
            }
        }
    }

    #[test]
    fn test_inverted_index_serialization() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        let mut original_index = TermPostingIndex::new();
        original_index.add_document(
            1,
            vec![
                ("hello".to_string(), 2, Some(vec![0, 5])),
                ("world".to_string(), 1, Some(vec![1])),
            ],
        );
        original_index.add_document(
            2,
            vec![
                ("hello".to_string(), 1, Some(vec![2])),
                ("rust".to_string(), 3, Some(vec![0, 3, 6])),
            ],
        );

        // Write to storage
        {
            let output = storage.create_output("test_index.bin").unwrap();
            let mut writer = StructWriter::new(output);
            original_index.write_to_storage(&mut writer).unwrap();
            writer.close().unwrap();
        }

        // Read from storage
        {
            let input = storage.open_input("test_index.bin").unwrap();
            let mut reader = StructReader::new(input).unwrap();
            let loaded_index = TermPostingIndex::read_from_storage(&mut reader).unwrap();

            assert_eq!(loaded_index.doc_count(), original_index.doc_count());
            assert_eq!(loaded_index.term_count(), original_index.term_count());

            // Test specific terms
            for term in ["hello", "world", "rust"] {
                let orig_list = original_index.get_posting_list(term);
                let loaded_list = loaded_index.get_posting_list(term);

                match (orig_list, loaded_list) {
                    (Some(orig), Some(loaded)) => {
                        assert_eq!(orig.postings.len(), loaded.postings.len());
                        assert_eq!(orig.doc_frequency, loaded.doc_frequency);
                    }
                    (None, None) => {}
                    _ => panic!("Mismatch in term existence: {term}"),
                }
            }
        }
    }

    #[test]
    fn test_posting_stats() {
        let mut index = TermPostingIndex::new();

        // Add several documents
        for doc_id in 0..100 {
            index.add_document(
                doc_id,
                vec![
                    ("common".to_string(), 1, None),
                    (format!("term_{}", doc_id % 10), 1, None),
                ],
            );
        }

        let stats = index.stats();
        assert!(stats.posting_list_count > 0);
        assert!(stats.total_postings > 0);
        assert!(stats.avg_postings_per_list > 0.0);
        assert!(stats.max_posting_list_size > 0);
    }

    #[test]
    fn test_soa_posting_list() {
        let mut list = PostingList::new("hello".to_string());
        list.add_posting(Posting::with_frequency(1, 3).with_weight(1.0));
        list.add_posting(Posting::with_frequency(5, 1).with_weight(2.0));
        list.add_posting(Posting::with_frequency(9, 2).with_weight(0.5));

        let soa = list.to_soa();
        assert_eq!(soa.len(), 3);
        assert_eq!(soa.doc_ids, &[1, 5, 9]);
        assert_eq!(soa.frequencies, &[3, 1, 2]);
        assert_eq!(soa.weights, &[1.0, 2.0, 0.5]);
        assert_eq!(soa.term, "hello");
        assert_eq!(soa.total_frequency, list.total_frequency);
        assert_eq!(soa.doc_frequency, list.doc_frequency);

        // Test iterator
        let mut iter = soa.iter();
        let first = iter.next().unwrap();
        assert_eq!(first, (1, 3, 1.0));
        let second = iter.next().unwrap();
        assert_eq!(second, (5, 1, 2.0));
        let third = iter.next().unwrap();
        assert_eq!(third, (9, 2, 0.5));
        assert!(iter.next().is_none());

        // Test skip_to
        let mut iter = soa.iter();
        assert!(iter.skip_to(5));
        assert_eq!(iter.next().unwrap(), (5, 1, 2.0));
        assert!(iter.skip_to(100));
        assert!(iter.next().is_none());
    }

    #[test]
    fn test_compact_posting() {
        let posting = CompactPosting::new(42, 3, 1.5);
        assert_eq!(posting.doc_id, 42);
        assert_eq!(posting.frequency, 3);
        assert_eq!(posting.weight, 1.5);
    }

    #[test]
    fn test_posting_list_to_compact() {
        let mut list = PostingList::new("test".to_string());
        list.add_posting(Posting::with_positions(1, vec![0, 5, 10]).with_weight(1.0));
        list.add_posting(Posting::with_positions(2, vec![3, 7]).with_weight(2.0));

        let compact = list.to_compact();
        assert_eq!(compact.len(), 2);
        assert_eq!(compact[0].doc_id, 1);
        assert_eq!(compact[0].frequency, 3);
        assert_eq!(compact[0].weight, 1.0);
        assert_eq!(compact[1].doc_id, 2);
        assert_eq!(compact[1].frequency, 2);
        assert_eq!(compact[1].weight, 2.0);
    }

    #[test]
    fn test_compact_posting_size() {
        assert_eq!(std::mem::size_of::<CompactPosting>(), 16);
    }

    /// Round-trip a posting list of size `n` through encode/decode and assert
    /// that every field is preserved. `with_positions` controls whether each
    /// posting carries position data.
    fn round_trip_n(n: usize, with_positions: bool) {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        let mut original = PostingList::new(format!("term_n{n}"));
        // Build deterministic but non-trivial postings: doc_id step 3, frequency
        // varying 1..=7, weight derived from doc_id.
        for i in 0..n {
            let did = (i as u64) * 3 + 1;
            let freq = ((i % 7) + 1) as u32;
            let weight = 0.25 + (i % 4) as f32 * 0.5;
            let posting = if with_positions {
                let mut positions = Vec::with_capacity(freq as usize);
                let mut p = (i % 11) as u32;
                for _ in 0..freq {
                    positions.push(p);
                    p += 2;
                }
                Posting::with_positions(did, positions).with_weight(weight)
            } else {
                Posting::with_frequency(did, freq).with_weight(weight)
            };
            original.add_posting(posting);
        }

        let path = format!("rt_n{n}_pos{with_positions}.bin");
        {
            let output = storage.create_output(&path).unwrap();
            let mut writer = StructWriter::new(output);
            original.encode(&mut writer).unwrap();
            writer.close().unwrap();
        }
        let input = storage.open_input(&path).unwrap();
        let mut reader = StructReader::new(input).unwrap();
        let decoded = PostingList::decode(&mut reader).unwrap();

        assert_eq!(decoded.term, original.term, "term mismatch (n={n})");
        assert_eq!(
            decoded.total_frequency, original.total_frequency,
            "total_frequency mismatch (n={n})"
        );
        assert_eq!(
            decoded.doc_frequency, original.doc_frequency,
            "doc_frequency mismatch (n={n})"
        );
        assert_eq!(
            decoded.postings.len(),
            original.postings.len(),
            "len mismatch (n={n})"
        );
        for (i, (orig, dec)) in original
            .postings
            .iter()
            .zip(decoded.postings.iter())
            .enumerate()
        {
            assert_eq!(orig.doc_id, dec.doc_id, "doc_id mismatch at i={i} (n={n})");
            assert_eq!(
                orig.frequency, dec.frequency,
                "frequency mismatch at i={i} (n={n})"
            );
            assert_eq!(orig.weight, dec.weight, "weight mismatch at i={i} (n={n})");
            assert_eq!(
                orig.positions, dec.positions,
                "positions mismatch at i={i} (n={n})"
            );
        }
    }

    #[test]
    fn test_round_trip_empty() {
        round_trip_n(0, false);
        round_trip_n(0, true);
    }

    #[test]
    fn test_round_trip_single() {
        round_trip_n(1, false);
        round_trip_n(1, true);
    }

    /// Block size minus one: tail-only path, no full bit-packed block.
    #[test]
    fn test_round_trip_below_block() {
        round_trip_n(127, false);
        round_trip_n(127, true);
    }

    /// Exactly one full block, zero tail.
    #[test]
    fn test_round_trip_exact_block() {
        round_trip_n(128, false);
        round_trip_n(128, true);
    }

    /// One full block plus a single tail element.
    #[test]
    fn test_round_trip_block_plus_one() {
        round_trip_n(129, false);
        round_trip_n(129, true);
    }

    #[test]
    fn test_round_trip_two_blocks() {
        round_trip_n(256, false);
        round_trip_n(256, true);
    }

    #[test]
    fn test_round_trip_many_blocks() {
        round_trip_n(1000, false);
        round_trip_n(1000, true);
    }

    /// Mixed positions (some postings carry positions, some don't) verifies
    /// that the per-posting `has_positions` flag inside section 4 still works.
    #[test]
    fn test_round_trip_mixed_positions() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut original = PostingList::new("mixed".to_string());
        for i in 0..200u64 {
            let mut posting = Posting::with_frequency(i * 2, ((i % 5) + 1) as u32);
            if i % 3 == 0 {
                posting.add_position((i % 17) as u32);
                posting.add_position(((i % 17) + 5) as u32);
            }
            original.add_posting(posting);
        }

        let path = "rt_mixed.bin";
        {
            let output = storage.create_output(path).unwrap();
            let mut writer = StructWriter::new(output);
            original.encode(&mut writer).unwrap();
            writer.close().unwrap();
        }
        let input = storage.open_input(path).unwrap();
        let mut reader = StructReader::new(input).unwrap();
        let decoded = PostingList::decode(&mut reader).unwrap();

        assert_eq!(decoded.postings.len(), original.postings.len());
        for (orig, dec) in original.postings.iter().zip(decoded.postings.iter()) {
            assert_eq!(orig, dec);
        }
    }

    /// `decode_soa` must produce the same data as the AoS `decode` path
    /// across full-block / tail / mixed-positions sizes. This protects the
    /// fast SoA path against drift from the back-compat AoS path.
    #[test]
    fn test_decode_soa_matches_decode_aos() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        for &(n, with_pos) in &[
            (0usize, false),
            (1, false),
            (1, true),
            (127, false),
            (128, true),
            (129, false),
            (256, true),
            (1000, false),
        ] {
            let mut original = PostingList::new(format!("term_n{n}_p{with_pos}"));
            for i in 0..n {
                let did = (i as u64) * 3 + 1;
                let freq = ((i % 7) + 1) as u32;
                let weight = 0.25 + (i % 4) as f32 * 0.5;
                let p = if with_pos {
                    let mut positions = Vec::with_capacity(freq as usize);
                    let mut p = (i % 11) as u32;
                    for _ in 0..freq {
                        positions.push(p);
                        p += 2;
                    }
                    Posting::with_positions(did, positions).with_weight(weight)
                } else {
                    Posting::with_frequency(did, freq).with_weight(weight)
                };
                original.add_posting(p);
            }

            let path = format!("soa_match_n{n}_p{with_pos}.bin");
            {
                let output = storage.create_output(&path).unwrap();
                let mut writer = StructWriter::new(output);
                original.encode(&mut writer).unwrap();
                writer.close().unwrap();
            }

            // Decode through both paths and compare.
            let aos_decoded = {
                let input = storage.open_input(&path).unwrap();
                let mut reader = StructReader::new(input).unwrap();
                PostingList::decode(&mut reader).unwrap()
            };
            let soa_decoded = {
                let input = storage.open_input(&path).unwrap();
                let mut reader = StructReader::new(input).unwrap();
                PostingList::decode_soa(&mut reader).unwrap()
            };

            assert_eq!(aos_decoded.term, soa_decoded.term);
            assert_eq!(aos_decoded.total_frequency, soa_decoded.total_frequency);
            assert_eq!(aos_decoded.doc_frequency, soa_decoded.doc_frequency);
            assert_eq!(aos_decoded.postings.len(), soa_decoded.len());
            for (i, p) in aos_decoded.postings.iter().enumerate() {
                assert_eq!(p.doc_id as u32, soa_decoded.doc_ids[i], "doc_id at {i}");
                assert_eq!(p.frequency, soa_decoded.frequencies[i], "freq at {i}");
                assert_eq!(p.weight, soa_decoded.weights[i], "weight at {i}");
                let soa_pos = soa_decoded.positions.as_ref().and_then(|v| v[i].clone());
                assert_eq!(p.positions, soa_pos, "positions at {i}");
            }
        }
    }

    /// `DecodedPostingList::from_posting_list` followed by
    /// `into_posting_list` must round-trip every field on both
    /// positions-present and positions-absent shapes.
    #[test]
    fn test_decoded_posting_list_aos_soa_roundtrip() {
        let mut list = PostingList::new("term".to_string());
        for i in 0..200u64 {
            let mut p = Posting::with_frequency(i * 2 + 7, ((i % 5) + 1) as u32)
                .with_weight(0.5 + (i % 3) as f32);
            if i % 4 == 0 {
                p.add_position((i % 13) as u32);
                p.add_position(((i % 13) + 4) as u32);
            }
            list.add_posting(p);
        }

        let soa = DecodedPostingList::from_posting_list(&list);
        assert_eq!(soa.len(), list.postings.len());
        let rebuilt = soa.into_posting_list();
        assert_eq!(rebuilt.term, list.term);
        assert_eq!(rebuilt.total_frequency, list.total_frequency);
        assert_eq!(rebuilt.doc_frequency, list.doc_frequency);
        for (orig, dec) in list.postings.iter().zip(rebuilt.postings.iter()) {
            assert_eq!(orig, dec);
        }
    }

    // ─────────────────────────────────────────────────────────────
    // #503: multi-level skip table — build + on-disk v2 round-trip.
    // ─────────────────────────────────────────────────────────────

    /// `build_skip_levels` must return an empty `Vec` for posting lists
    /// shorter than `SKIP_INTERVAL`, the shape the format gives them.
    #[test]
    fn test_build_skip_levels_below_interval() {
        for n in 0..SKIP_INTERVAL {
            let doc_ids: Vec<u32> = (0..n as u32).collect();
            let levels = build_skip_levels(&doc_ids);
            assert!(
                levels.is_empty(),
                "expected empty skip levels at n={n}, got {levels:?}"
            );
        }
    }

    /// Exactly one bottom-level entry: `n = SKIP_INTERVAL`. The top
    /// level should have a single entry equal to the last doc id.
    #[test]
    fn test_build_skip_levels_single_block() {
        let doc_ids: Vec<u32> = (0..SKIP_INTERVAL as u32).collect();
        let levels = build_skip_levels(&doc_ids);
        assert_eq!(levels.len(), 1, "{levels:?}");
        assert_eq!(levels[0], vec![SKIP_INTERVAL as u32 - 1]);
    }

    /// At `n = SKIP_INTERVAL * SKIP_INTERVAL` the table should top out
    /// at exactly two levels: L0 with `SKIP_INTERVAL` entries, L1 with
    /// 1 entry pointing at the last doc id.
    #[test]
    fn test_build_skip_levels_two_levels() {
        let n = SKIP_INTERVAL * SKIP_INTERVAL;
        let doc_ids: Vec<u32> = (0..n as u32).collect();
        let levels = build_skip_levels(&doc_ids);
        assert_eq!(levels.len(), 2);
        assert_eq!(levels[0].len(), SKIP_INTERVAL);
        for (i, &v) in levels[0].iter().enumerate() {
            assert_eq!(v, ((i + 1) * SKIP_INTERVAL - 1) as u32);
        }
        assert_eq!(levels[1], vec![(n - 1) as u32]);
    }

    /// 5000 sequential doc ids exercises 4 levels (8, 64, 512, 4096
    /// strides). Verify each entry equals `doc_ids[(i + 1) * step - 1]`.
    #[test]
    fn test_build_skip_levels_5k_dense() {
        let n: usize = 5_000;
        let doc_ids: Vec<u32> = (0..n as u32).collect();
        let levels = build_skip_levels(&doc_ids);
        let mut step = SKIP_INTERVAL;
        for level in &levels {
            let expected_len = n / step;
            assert_eq!(level.len(), expected_len, "step={step}");
            for (i, &v) in level.iter().enumerate() {
                assert_eq!(v, ((i + 1) * step - 1) as u32, "step={step} i={i}");
            }
            step *= SKIP_INTERVAL;
        }
        assert!(
            levels.last().unwrap().len() <= SKIP_INTERVAL,
            "top level should fit in a single skip window: {levels:?}"
        );
    }

    /// Encoding via `encode_v2` and decoding via `decode_soa_v2` must
    /// round-trip every posting, and the bytes must carry the multi-level
    /// skip table `build_skip_levels` builds, which an older laurus still
    /// checks (the decoder skips it since Issue #1858).
    #[test]
    fn test_round_trip_v2_writes_the_skip_table() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        // Pick a size that triggers ≥ 2 skip levels so the encoder's
        // count varint actually runs.
        let n: usize = 2_000;
        let mut original = PostingList::new("v2_round_trip".to_string());
        for i in 0..n {
            let did = (i as u64) * 3 + 1;
            let freq = ((i % 7) + 1) as u32;
            let weight = 0.25 + (i % 4) as f32 * 0.5;
            original.add_posting(Posting::with_frequency(did, freq).with_weight(weight));
        }

        let path = "v2_round_trip.bin";
        {
            let output = storage.create_output(path).unwrap();
            let mut writer = StructWriter::new(output);
            original.encode_v2(&mut writer).unwrap();
            writer.close().unwrap();
        }
        let input = storage.open_input(path).unwrap();
        let mut reader = StructReader::new(input).unwrap();
        let decoded = PostingList::decode_soa_v2(&mut reader).unwrap();

        // Postings preserved.
        assert_eq!(decoded.len(), n);
        for (i, posting) in original.postings.iter().enumerate() {
            assert_eq!(decoded.doc_ids[i], posting.doc_id as u32, "doc at {i}");
            assert_eq!(decoded.frequencies[i], posting.frequency, "freq at {i}");
        }

        // The written levels are what `build_skip_levels` produces.
        let mut reader = StructReader::new(storage.open_input(path).unwrap()).unwrap();
        let written = written_skip_table(&mut reader, false);
        assert_eq!(written, build_skip_levels(&decoded.doc_ids));
        assert!(written.len() >= 2, "{} levels", written.len());
    }

    /// A v1-encoded posting list, which carries no skip table, decodes its
    /// postings; no table is built for it (Issue #1858).
    #[test]
    fn test_v1_decodes_without_a_skip_table() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let n: usize = 1_000;
        let mut original = PostingList::new("v1_compat".to_string());
        for i in 0..n {
            let did = (i as u64) * 2;
            original.add_posting(Posting::with_frequency(did, 1));
        }

        let path = "v1_compat.bin";
        {
            let output = storage.create_output(path).unwrap();
            let mut writer = StructWriter::new(output);
            original.encode(&mut writer).unwrap();
            writer.close().unwrap();
        }
        let input = storage.open_input(path).unwrap();
        let mut reader = StructReader::new(input).unwrap();
        let decoded = PostingList::decode_soa(&mut reader).unwrap();

        assert_eq!(decoded.len(), n);
        let expected: Vec<u32> = (0..n as u32).map(|i| i * 2).collect();
        assert_eq!(decoded.doc_ids, expected);
    }

    /// `TermPostingIndex` v1 segments (no skip levels on disk) must
    /// still load correctly through `read_from_storage`'s back-compat
    /// branch. We synthesize a v1 byte stream by writing the magic +
    /// version=1 header and then `encode` (v1) for each posting list.
    #[test]
    fn test_term_posting_index_v1_back_compat() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        let mut original = TermPostingIndex::new();
        original.add_document(
            1,
            vec![
                ("hello".to_string(), 2, Some(vec![0, 5])),
                ("world".to_string(), 1, Some(vec![1])),
            ],
        );
        original.add_document(
            2,
            vec![
                ("hello".to_string(), 1, Some(vec![2])),
                ("rust".to_string(), 3, Some(vec![0, 3, 6])),
            ],
        );

        // Synthesize a v1 file by hand (write_to_storage emits v2).
        let path = "tpi_v1.bin";
        {
            let output = storage.create_output(path).unwrap();
            let mut writer = StructWriter::new(output);
            writer.write_u32(0x494E5658).unwrap(); // "INVX"
            writer.write_u32(1).unwrap(); // version = 1 (legacy)
            writer.write_varint(original.doc_count()).unwrap();
            writer.write_varint(original.term_count()).unwrap();
            writer.write_varint(3).unwrap(); // 3 distinct terms
            let mut terms: Vec<_> = original.terms.iter().collect();
            terms.sort_by_key(|(t, _)| *t);
            for (_, posting_list) in terms {
                posting_list.encode(&mut writer).unwrap();
            }
            writer.close().unwrap();
        }

        let input = storage.open_input(path).unwrap();
        let mut reader = StructReader::new(input).unwrap();
        let loaded = TermPostingIndex::read_from_storage(&mut reader).unwrap();

        assert_eq!(loaded.doc_count(), original.doc_count());
        assert_eq!(loaded.term_count(), original.term_count());
        for term in ["hello", "world", "rust"] {
            let want = original.get_posting_list(term).expect("term exists");
            let got = loaded.get_posting_list(term).expect("term loaded");
            assert_eq!(got.postings.len(), want.postings.len(), "term={term}");
        }
    }

    /// #553 — the deterministic size gate. Dropping the always-1.0
    /// weights section must shrink a v3 payload by exactly `4N - 1`
    /// bytes against v2: four bytes per posting recovered, less the one
    /// `any_weights` header byte per list.
    ///
    /// An exact assertion rather than "v3 is smaller" — an exact number
    /// fails loudly if the header or a section silently changes size,
    /// which is the whole point of gating a format change on bytes.
    #[test]
    fn v3_omits_weight_section_saving_exactly_four_bytes_per_posting() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        // N = 0 is the one case where v3 is *larger*: there are no
        // weights to drop but the flag byte is still written, so the
        // header stays fixed-width. Asserted rather than skipped.
        {
            let empty = PostingList::new("empty".to_string());
            let measure = |path: &str, v3: bool| -> u64 {
                let output = storage.create_output(path).unwrap();
                let mut writer = StructWriter::new(output);
                if v3 {
                    empty.encode_v3(&mut writer).unwrap();
                } else {
                    empty.encode_v2(&mut writer).unwrap();
                }
                let len = writer.position();
                writer.close().unwrap();
                len
            };
            assert_eq!(
                measure("v3_empty.bin", true) - measure("v2_empty.bin", false),
                1,
                "an empty list pays the flag byte and recovers nothing"
            );
        }

        for n in [1usize, 7, 128, 300] {
            let mut list = PostingList::new("sizes".to_string());
            for i in 0..n {
                list.add_posting(Posting::with_frequency(i as u64 * 3, (i % 5) as u32 + 1));
            }

            let encode_to = |path: &str, v3: bool| -> u64 {
                let output = storage.create_output(path).unwrap();
                let mut writer = StructWriter::new(output);
                if v3 {
                    list.encode_v3(&mut writer).unwrap();
                } else {
                    list.encode_v2(&mut writer).unwrap();
                }
                let len = writer.position();
                writer.close().unwrap();
                len
            };

            let len_v2 = encode_to(&format!("v2_{n}.bin"), false);
            let len_v3 = encode_to(&format!("v3_{n}.bin"), true);

            assert_eq!(
                len_v2 - len_v3,
                (4 * n - 1) as u64,
                "n={n}: expected v3 to save exactly 4N-1 bytes (v2={len_v2}, v3={len_v3})"
            );
        }
    }

    /// #553 — the ordinary case: every weight is the 1.0 default, so
    /// Section 3 is absent on disk and the decoder leaves `weights`
    /// empty rather than materialising N copies of 1.0.
    ///
    /// The AoS view must still report 1.0 for every posting, which is
    /// what proves the empty vec is a representation of all-1.0 and not
    /// a dropped section.
    #[test]
    fn v3_round_trip_without_weights_reports_all_ones() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let n: usize = 260;
        let mut original = PostingList::new("plain".to_string());
        for i in 0..n {
            original.add_posting(Posting::with_frequency(i as u64 * 2, (i % 7) as u32 + 1));
        }

        let path = "v3_plain.bin";
        {
            let output = storage.create_output(path).unwrap();
            let mut writer = StructWriter::new(output);
            original.encode_v3(&mut writer).unwrap();
            writer.close().unwrap();
        }

        let input = storage.open_input(path).unwrap();
        let mut reader = StructReader::new(input).unwrap();
        let decoded = PostingList::decode_soa_v3(&mut reader).unwrap();

        assert_eq!(decoded.len(), n);
        assert!(
            decoded.weights.is_empty(),
            "Section 3 must be absent, leaving weights empty; got {} entries",
            decoded.weights.len()
        );
        for (i, posting) in original.postings.iter().enumerate() {
            assert_eq!(decoded.doc_ids[i], posting.doc_id as u32, "doc at {i}");
            assert_eq!(decoded.frequencies[i], posting.frequency, "freq at {i}");
        }

        // The AoS reassembly expands the empty vec back to 1.0 — this is
        // the assertion that would fail on a naive `.zip(self.weights)`,
        // which truncates to zero postings.
        let aos = decoded.into_posting_list();
        assert_eq!(aos.postings.len(), n, "empty weights must not truncate");
        assert!(aos.postings.iter().all(|p| p.weight == 1.0));
    }

    /// #553 — the saving must not be bought with silent data loss. One
    /// non-1.0 weight flips `any_weights`, brings Section 3 back, and
    /// every value must round-trip bit-exactly.
    #[test]
    fn v3_round_trip_preserves_non_default_weights_exactly() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        // Past the 128-posting bit-packed block boundary, so Section 3
        // is exercised alongside a full block plus a varint tail rather
        // than only in the small-list path.
        let n: usize = 300;
        let mut original = PostingList::new("weighted".to_string());
        for i in 0..n {
            original.add_posting(Posting::with_frequency(i as u64, 1).with_weight(match i {
                17 => 0.25,
                200 => 2.5,
                _ => 1.0,
            }));
        }

        let path = "v3_weighted.bin";
        {
            let output = storage.create_output(path).unwrap();
            let mut writer = StructWriter::new(output);
            original.encode_v3(&mut writer).unwrap();
            writer.close().unwrap();
        }

        let input = storage.open_input(path).unwrap();
        let mut reader = StructReader::new(input).unwrap();
        let decoded = PostingList::decode_soa_v3(&mut reader).unwrap();

        assert_eq!(
            decoded.weights.len(),
            n,
            "a single non-1.0 weight must bring Section 3 back"
        );
        for (i, posting) in original.postings.iter().enumerate() {
            assert_eq!(decoded.weights[i], posting.weight, "weight at {i}");
        }
        assert_eq!(decoded.weights[17], 0.25);
        assert_eq!(decoded.weights[200], 2.5);

        // The AoS wrapper is a separate code path from the SoA decode
        // above and must carry the same values through.
        let input = storage.open_input(path).unwrap();
        let mut reader = StructReader::new(input).unwrap();
        let aos = PostingList::decode_v3(&mut reader).unwrap();
        assert_eq!(aos.postings.len(), n);
        for (got, want) in aos.postings.iter().zip(original.postings.iter()) {
            assert_eq!(got.doc_id, want.doc_id);
            assert_eq!(got.frequency, want.frequency);
            assert_eq!(got.weight, want.weight);
        }
    }

    /// #553 — an empty `weights` on a non-empty `DecodedPostingList`
    /// must expand to all-1.0 rather than truncating the result. Pins
    /// the convention directly, independent of any encoder.
    #[test]
    fn into_posting_list_treats_empty_weights_as_all_ones() {
        let decoded = DecodedPostingList {
            term: "convention".to_string(),
            doc_ids: vec![1, 4, 9],
            frequencies: vec![2, 1, 3],
            weights: Vec::new(),
            positions: None,
            total_frequency: 6,
            doc_frequency: 3,
        };

        let list = decoded.into_posting_list();
        assert_eq!(list.postings.len(), 3, "empty weights must not truncate");
        assert!(list.postings.iter().all(|p| p.weight == 1.0));
        assert_eq!(
            list.postings.iter().map(|p| p.doc_id).collect::<Vec<_>>(),
            vec![1, 4, 9]
        );
    }

    /// Issue #1929: a v4 posting list is the same list in v3 without the
    /// skip table, exactly the table's bytes shorter, and decodes to the
    /// same doc ids, frequencies, weights and positions. The lengths cover
    /// a list too short for a table, a one-level table and a multi-level
    /// one; one list carries positions and one a weight other than 1.0.
    #[test]
    fn v4_is_v3_without_the_skip_table() {
        fn varint_len(mut value: u64) -> u64 {
            let mut len = 1;
            while value >= 0x80 {
                value >>= 7;
                len += 1;
            }
            len
        }
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        let cases: [(usize, bool, bool); 6] = [
            (0, false, false),
            (7, false, false),
            (8, false, false),
            (63, true, false),
            (600, false, false),
            (600, true, true),
        ];
        for (n, with_positions, weighted) in cases {
            let mut list = PostingList::new(format!("t{n}"));
            for i in 0..n {
                let doc_id = i as u64 * 3 + 1;
                let mut posting = if with_positions {
                    Posting::with_positions(doc_id, vec![i as u32 % 5, i as u32 % 5 + 4])
                } else {
                    Posting::with_frequency(doc_id, (i % 7) as u32 + 1)
                };
                if weighted && i == 17 {
                    posting = posting.with_weight(0.25);
                }
                list.add_posting(posting);
            }
            let doc_ids: Vec<u32> = list.postings.iter().map(|p| p.doc_id as u32).collect();
            let table_bytes: u64 = 1 + build_skip_levels(&doc_ids)
                .iter()
                .map(|level| varint_len(level.len() as u64) + 4 * level.len() as u64)
                .sum::<u64>();

            let v3 = format!("v3_{n}_{with_positions}_{weighted}");
            let v4 = format!("v4_{n}_{with_positions}_{weighted}");
            let mut v3_reader = reader_over(&storage, &v3, |w| list.encode_v3(w).unwrap());
            let mut v4_reader = reader_over(&storage, &v4, |w| list.encode_v4(w).unwrap());
            let v3_len = storage.file_size(&v3).unwrap();
            let v4_len = storage.file_size(&v4).unwrap();
            assert_eq!(v3_len - v4_len, table_bytes, "n = {n}");

            let from_v3 = PostingList::decode_soa_v3(&mut v3_reader).unwrap();
            let from_v4 = PostingList::decode_soa_v4(&mut v4_reader).unwrap();
            assert_eq!(from_v4.doc_ids, from_v3.doc_ids, "n = {n}");
            assert_eq!(from_v4.frequencies, from_v3.frequencies, "n = {n}");
            assert_eq!(from_v4.weights, from_v3.weights, "n = {n}");
            assert_eq!(from_v4.positions, from_v3.positions, "n = {n}");
            assert_eq!(from_v4.doc_ids, doc_ids, "n = {n}");
            if weighted {
                assert_eq!(from_v4.weights[17], 0.25, "n = {n}");
            }
        }
    }

    /// #553 — a v2 payload must keep decoding as v2 after v3 exists,
    /// **and the two formats must be genuinely distinct**.
    ///
    /// A plain `encode_v2` → `decode_soa_v2` round trip would prove
    /// neither: both sides could drift together and it would stay green.
    /// So this also feeds the same v2 bytes to the *v3* decoder and
    /// requires that to fail or disagree. That is precisely the hazard
    /// the exact-match dispatch guards — an ordered comparison would
    /// hand a payload to the wrong decoder, and if the two formats were
    /// somehow interchangeable this test would be worthless.
    #[test]
    fn v2_payload_decodes_as_v2_and_not_as_v3() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let n: usize = 200;
        let mut original = PostingList::new("v2_pin".to_string());
        for i in 0..n {
            original.add_posting(Posting::with_frequency(i as u64 * 5, (i % 3) as u32 + 1));
        }

        let path = "v2_pin.bin";
        {
            let output = storage.create_output(path).unwrap();
            let mut writer = StructWriter::new(output);
            original.encode_v2(&mut writer).unwrap();
            writer.close().unwrap();
        }

        // Correct decoder: full fidelity, Section 3 present.
        let input = storage.open_input(path).unwrap();
        let mut reader = StructReader::new(input).unwrap();
        let decoded = PostingList::decode_soa_v2(&mut reader).unwrap();

        assert_eq!(decoded.len(), n);
        assert_eq!(
            decoded.weights.len(),
            n,
            "v2 always carries Section 3, regardless of the values"
        );
        assert!(decoded.weights.iter().all(|&w| w == 1.0));
        for (i, posting) in original.postings.iter().enumerate() {
            assert_eq!(decoded.doc_ids[i], posting.doc_id as u32, "doc at {i}");
            assert_eq!(decoded.frequencies[i], posting.frequency, "freq at {i}");
        }

        // Wrong decoder: v3 reads an `any_weights` byte that v2 never
        // wrote, so every field after the header shifts. It must not
        // quietly reproduce the correct list.
        let input = storage.open_input(path).unwrap();
        let mut reader = StructReader::new(input).unwrap();
        match PostingList::decode_soa_v3(&mut reader) {
            Err(_) => {}
            Ok(mis) => {
                assert!(
                    mis.doc_ids != decoded.doc_ids || mis.frequencies != decoded.frequencies,
                    "v2 and v3 payloads must not be interchangeable, or the \
                     version dispatch guards nothing"
                );
            }
        }
    }

    /// #553 — `TermPostingIndex` must dispatch on the exact version.
    ///
    /// A hand-synthesized v2 container and the v3 container the writer
    /// now emits must both load. An ordered `>=` dispatch would send the
    /// v3 bytes to the v2 decoder, which reads the `any_weights` byte as
    /// the skip-level count and corrupts the list without erroring —
    /// so this asserts on decoded content, not merely on success.
    #[test]
    fn term_posting_index_dispatches_v2_and_v3_exactly() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        let mut original = TermPostingIndex::new();
        original.add_document(
            1,
            vec![
                ("hello".to_string(), 2, Some(vec![0, 5])),
                ("world".to_string(), 1, Some(vec![1])),
            ],
        );
        original.add_document(
            2,
            vec![
                ("hello".to_string(), 1, Some(vec![2])),
                ("rust".to_string(), 3, Some(vec![0, 3, 6])),
            ],
        );

        let check = |loaded: &TermPostingIndex, label: &str| {
            assert_eq!(loaded.doc_count(), original.doc_count(), "{label}");
            assert_eq!(loaded.term_count(), original.term_count(), "{label}");
            for term in ["hello", "world", "rust"] {
                let want = original.get_posting_list(term).expect("term exists");
                let got = loaded
                    .get_posting_list(term)
                    .unwrap_or_else(|| panic!("{label}: term {term} missing"));
                assert_eq!(got.postings.len(), want.postings.len(), "{label} {term}");
                for (g, w) in got.postings.iter().zip(want.postings.iter()) {
                    assert_eq!(g.doc_id, w.doc_id, "{label} {term}");
                    assert_eq!(g.frequency, w.frequency, "{label} {term}");
                    assert_eq!(g.weight, w.weight, "{label} {term}");
                    assert_eq!(g.positions, w.positions, "{label} {term}");
                }
            }
        };

        // Hand-written v2 container (write_to_storage now emits v3).
        let v2_path = "tpi_v2.bin";
        {
            let output = storage.create_output(v2_path).unwrap();
            let mut writer = StructWriter::new(output);
            writer.write_u32(0x494E5658).unwrap(); // "INVX"
            writer.write_u32(2).unwrap();
            writer.write_varint(original.doc_count()).unwrap();
            writer.write_varint(original.term_count()).unwrap();
            writer.write_varint(3).unwrap();
            let mut terms: Vec<_> = original.terms.iter().collect();
            terms.sort_by_key(|(t, _)| *t);
            for (_, posting_list) in terms {
                posting_list.encode_v2(&mut writer).unwrap();
            }
            writer.close().unwrap();
        }
        let input = storage.open_input(v2_path).unwrap();
        let mut reader = StructReader::new(input).unwrap();
        check(
            &TermPostingIndex::read_from_storage(&mut reader).unwrap(),
            "v2",
        );

        // v3 container, straight from the current writer.
        let v3_path = "tpi_v3.bin";
        {
            let output = storage.create_output(v3_path).unwrap();
            let mut writer = StructWriter::new(output);
            original.write_to_storage(&mut writer).unwrap();
            writer.close().unwrap();
        }
        let input = storage.open_input(v3_path).unwrap();
        let mut reader = StructReader::new(input).unwrap();
        check(
            &TermPostingIndex::read_from_storage(&mut reader).unwrap(),
            "v3",
        );
    }

    /// #553 — an unknown future version must be rejected, not guessed
    /// at. This is what keeps the exact-match dispatch honest.
    #[test]
    fn term_posting_index_rejects_unknown_version() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let path = "tpi_v99.bin";
        {
            let output = storage.create_output(path).unwrap();
            let mut writer = StructWriter::new(output);
            writer.write_u32(0x494E5658).unwrap();
            writer.write_u32(99).unwrap();
            writer.write_varint(0u64).unwrap();
            writer.write_varint(0u64).unwrap();
            writer.write_varint(0u64).unwrap();
            writer.close().unwrap();
        }
        let input = storage.open_input(path).unwrap();
        let mut reader = StructReader::new(input).unwrap();
        let err = TermPostingIndex::read_from_storage(&mut reader).unwrap_err();
        assert!(
            err.to_string().contains("Unsupported index version: 99"),
            "unexpected error: {err}"
        );
    }

    /// Encoding a doc_id beyond `u32::MAX` must fail with a clear error so we
    /// don't silently corrupt the bit-packed segment.
    #[test]
    fn test_encode_rejects_u64_doc_id_overflow() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut list = PostingList::new("overflow".to_string());
        // Fill a full block so the overflow check exercises the bit-packed
        // path, not just the tail.
        for i in 0..127u64 {
            list.add_posting(Posting::new(i));
        }
        list.add_posting(Posting::new(u64::from(u32::MAX) + 1));

        let output = storage.create_output("overflow.bin").unwrap();
        let mut writer = StructWriter::new(output);
        let err = list
            .encode(&mut writer)
            .expect_err("expected overflow error");
        let msg = format!("{err}");
        assert!(
            msg.contains("exceeds u32::MAX"),
            "unexpected error message: {msg}"
        );
    }

    // Issue #1220: every count the decoder reads is bounded before it sizes
    // an allocation. `u64::MAX` counts make an unbounded decoder panic with a
    // capacity overflow, where a smaller impossible count would abort.

    /// Writes `build` into `name` and opens a reader over it.
    fn reader_over(
        storage: &MemoryStorage,
        name: &str,
        build: impl FnOnce(&mut StructWriter<Box<dyn StorageOutput>>),
    ) -> StructReader<Box<dyn StorageInput>> {
        let output = storage.create_output(name).unwrap();
        let mut writer = StructWriter::new(output);
        build(&mut writer);
        writer.close().unwrap();
        StructReader::new(storage.open_input(name).unwrap()).unwrap()
    }

    /// A v3 posting-list header declaring `n` postings, up to its skip-level
    /// count (not included).
    fn write_v3_header(
        writer: &mut StructWriter<Box<dyn StorageOutput>>,
        n: u64,
        any_positions: bool,
        any_weights: bool,
    ) {
        write_v3_header_flags(writer, n, u8::from(any_positions), u8::from(any_weights));
    }

    /// [`write_v3_header`] with its flag bytes as given, so a test can
    /// store a value no writer produces.
    fn write_v3_header_flags(
        writer: &mut StructWriter<Box<dyn StorageOutput>>,
        n: u64,
        any_positions: u8,
        any_weights: u8,
    ) {
        writer.write_string("t").unwrap();
        writer.write_varint(1).unwrap(); // total_frequency
        writer.write_varint(1).unwrap(); // doc_frequency
        writer.write_varint(n).unwrap();
        writer.write_u8(any_positions).unwrap();
        writer.write_u8(any_weights).unwrap();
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

    #[test]
    fn a_posting_count_the_file_cannot_hold_is_rejected() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        // Weights cost four bytes per posting.
        let mut reader = reader_over(&storage, "weighted", |w| {
            write_v3_header(w, u64::MAX, false, true);
            w.write_u8(0).unwrap(); // num_levels
        });
        assert_corrupted(PostingList::decode_soa_v3(&mut reader), "postings");
        // With neither weights nor positions, each block still costs its
        // two `num_bits` bytes.
        let mut reader = reader_over(&storage, "bare", |w| {
            write_v3_header(w, u64::MAX, false, false);
            w.write_u8(0).unwrap();
        });
        assert_corrupted(PostingList::decode_soa_v3(&mut reader), "postings");
    }

    /// A list cannot hold more postings than its segment has documents —
    /// the bound bytes cannot give, since an all-zero block encodes 128
    /// postings in one byte.
    #[test]
    fn a_posting_count_above_the_segments_documents_is_rejected() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        let n = 1000u64;
        let mut reader = reader_over(&storage, "capped", |w| {
            write_v3_header(w, n, false, false);
            w.write_u8(0).unwrap(); // num_levels
            // The fewest bytes 1000 bare postings take: 7 blocks and 104
            // tail postings, twice (doc ids, frequencies). Enough to pass
            // the byte bound, so only the segment's count rejects it.
            let min = 2 * (n / 128) + 2 * (n % 128);
            w.write_raw(&vec![0u8; min as usize]).unwrap();
        });
        assert_corrupted(
            PostingList::decode_soa_for_segment(&mut reader, 3, 10),
            "segment holds only 10 documents",
        );
    }

    #[test]
    fn a_skip_level_longer_than_the_file_is_rejected() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        let mut reader = reader_over(&storage, "levels", |w| {
            write_v3_header(w, 0, false, false);
            w.write_u8(1).unwrap(); // num_levels
            w.write_varint(u64::MAX).unwrap(); // level_len
        });
        assert_corrupted(
            PostingList::decode_soa_v3(&mut reader),
            "posting skip level length",
        );
    }

    #[test]
    fn a_position_count_longer_than_the_file_is_rejected() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        let mut reader = reader_over(&storage, "positions", |w| {
            write_v3_header(w, 1, true, false);
            w.write_u8(0).unwrap(); // num_levels
            w.write_varint(5).unwrap(); // doc-id delta
            w.write_varint(1).unwrap(); // frequency
            w.write_u8(1).unwrap(); // has positions
            w.write_varint(u64::MAX).unwrap(); // position count
        });
        assert_corrupted(
            PostingList::decode_soa_v3(&mut reader),
            "posting position count",
        );
    }

    /// `bitpacking` panics on more than 32 bits per value; the decoder
    /// rejects such a block instead.
    #[test]
    fn a_block_wider_than_32_bits_is_rejected() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        let mut reader = reader_over(&storage, "wide", |w| {
            write_v3_header(w, 128, false, false);
            w.write_u8(0).unwrap(); // num_levels
            w.write_u8(33).unwrap(); // num_bits of the doc-id block
            // The packed bytes a 33-bit block would span, so an unchecked
            // decoder reaches `bitpacking` rather than the end of the file.
            w.write_raw(&[0u8; 33 * POSTING_BLOCK_LEN / 8]).unwrap();
        });
        assert_corrupted(PostingList::decode_soa_v3(&mut reader), "bits per value");
    }

    /// The byte bound never rejects a valid list: bare v3 and v4 lists (no
    /// weights, no positions — v4, without the skip table, is the smallest
    /// encoding) round-trip at block boundaries, each alone in its file, so
    /// the bound is as tight as it gets.
    #[test]
    fn bare_v3_and_v4_lists_round_trip_under_the_byte_bound() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        for n in [1u64, 127, 128, 129, 256, 1000] {
            let mut list = PostingList::new("t".to_string());
            for doc_id in 0..n {
                list.add_posting(Posting::with_frequency(doc_id, 1));
            }
            for version in [3u32, 4] {
                let name = format!("bare_{n}_v{version}");
                let mut reader = reader_over(&storage, &name, |w| {
                    if version == 3 {
                        list.encode_v3(w).unwrap();
                    } else {
                        list.encode_v4(w).unwrap();
                    }
                });
                let decoded = if version == 3 {
                    PostingList::decode_soa_v3(&mut reader).unwrap()
                } else {
                    PostingList::decode_soa_v4(&mut reader).unwrap()
                };
                assert_eq!(decoded.doc_ids.len() as u64, n, "{name}");

                let mut reader = StructReader::new(storage.open_input(&name).unwrap()).unwrap();
                let decoded = PostingList::decode_soa_for_segment(&mut reader, version, n).unwrap();
                assert_eq!(decoded.doc_ids, (0..n as u32).collect::<Vec<_>>(), "{name}");
            }
        }
    }

    /// The doc ids of a list alone are those of the whole list, in every
    /// format, with and without positions (Issue #1740).
    #[test]
    fn the_doc_ids_alone_are_those_of_the_whole_list() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        for n in [0u64, 1, 7, 8, 127, 128, 129, 1000] {
            for positions in [false, true] {
                let mut list = PostingList::new("body:t".to_string());
                for i in 0..n {
                    // Gaps that vary, so that the blocks differ in width.
                    let doc_id = i * 3 + (i / 50) * 1000;
                    list.add_posting(if positions {
                        Posting::with_positions(doc_id, vec![1, 5])
                    } else {
                        Posting::with_frequency(doc_id, 2)
                    });
                }
                for version in [1u32, 2, 3, 4] {
                    let name = format!("ids_{n}_{positions}_{version}");
                    let mut reader = reader_over(&storage, &name, |w| {
                        match version {
                            1 => list.encode(w),
                            2 => list.encode_v2(w),
                            3 => list.encode_v3(w),
                            _ => list.encode_v4(w),
                        }
                        .unwrap()
                    });
                    let ids =
                        PostingList::decode_doc_ids_for_segment(&mut reader, version, n).unwrap();
                    let read = reader.position();
                    let mut reader = StructReader::new(storage.open_input(&name).unwrap()).unwrap();
                    let whole =
                        PostingList::decode_soa_for_segment(&mut reader, version, n).unwrap();
                    assert_eq!(ids.doc_ids, whole.doc_ids, "{name}");
                    assert_eq!(ids.term, whole.term, "{name}");
                    assert_eq!(whole.frequencies.len() as u64, n, "{name}");
                    assert!(read < reader.position() || n == 0, "{name}");
                }
            }
        }
    }

    /// What makes the doc ids of a list unreadable is refused when they are
    /// read alone, as it is when the whole list is read (Issue #1740).
    #[test]
    fn corrupt_doc_ids_are_rejected_when_read_alone() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        let mut reader = reader_over(&storage, "alone_capped", |w| {
            write_v3_header(w, 1000, false, false);
            w.write_u8(0).unwrap(); // num_levels
            w.write_raw(&[0u8; 2000]).unwrap();
        });
        assert_corrupted(
            PostingList::decode_doc_ids_for_segment(&mut reader, 3, 10),
            "segment holds only 10 documents",
        );
        let mut reader = reader_over(&storage, "alone_wide", |w| {
            write_v3_header(w, 128, false, false);
            w.write_u8(0).unwrap(); // num_levels
            w.write_u8(33).unwrap(); // num_bits of the doc-id block
            w.write_raw(&[0u8; 33 * POSTING_BLOCK_LEN / 8]).unwrap();
        });
        assert_corrupted(
            PostingList::decode_doc_ids_for_segment(&mut reader, 3, 128),
            "bits per value",
        );
        let mut reader = reader_over(&storage, "alone_repeated", |w| {
            write_v3_header(w, 2, false, false);
            w.write_u8(0).unwrap(); // num_levels
            w.write_varint(5).unwrap(); // doc-id delta
            w.write_varint(0).unwrap(); // a repeated doc id
            w.write_varint(1).unwrap(); // frequency
            w.write_varint(1).unwrap(); // frequency
        });
        assert_corrupted(
            PostingList::decode_doc_ids_for_segment(&mut reader, 3, 10),
            "not strictly ascending",
        );
        let mut reader = reader_over(&storage, "alone_levels", |w| {
            write_v3_header(w, 2, false, false);
            w.write_u8(1).unwrap(); // num_levels
            w.write_varint(1).unwrap(); // level_len
            w.write_u32(7).unwrap(); // an entry that two doc ids have not
            w.write_varint(5).unwrap(); // doc-id delta
            w.write_varint(1).unwrap(); // doc-id delta
            w.write_varint(1).unwrap(); // frequency
            w.write_varint(1).unwrap(); // frequency
        });
        assert_corrupted(
            PostingList::decode_doc_ids_for_segment(&mut reader, 3, 10),
            "the skip table does not match",
        );
    }

    #[test]
    fn a_posting_list_count_the_file_cannot_hold_is_rejected() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        let mut reader = reader_over(&storage, "index", |w| {
            w.write_u32(0x494E5658).unwrap(); // magic
            w.write_u32(3).unwrap(); // version
            w.write_varint(1).unwrap(); // doc_count
            w.write_varint(1).unwrap(); // term_count
            w.write_varint(u64::MAX).unwrap(); // posting_list_count
        });
        assert_corrupted(
            TermPostingIndex::read_from_storage(&mut reader),
            "posting list count",
        );
    }

    // Issue #1224: a skip table other than the one the writer builds from
    // the doc ids is rejected as a damaged posting list, and delta
    // arithmetic is checked. (The reader's skip walk that once read the
    // table was replaced by galloping over the doc ids in Issue #1854.)

    /// `build_skip_levels` as it was before its loop moved into
    /// `skip_level_shape`, kept as the reference the shape must reproduce.
    fn reference_build_skip_levels(doc_ids: &[u32]) -> Vec<Vec<u32>> {
        let n = doc_ids.len();
        if n < SKIP_INTERVAL {
            return Vec::new();
        }
        let mut levels: Vec<Vec<u32>> = Vec::new();
        let mut step = SKIP_INTERVAL;
        loop {
            let len = n / step;
            if len == 0 {
                break;
            }
            levels.push((0..len).map(|i| doc_ids[(i + 1) * step - 1]).collect());
            if len <= 1 {
                break;
            }
            step = match step.checked_mul(SKIP_INTERVAL) {
                Some(s) => s,
                None => break,
            };
        }
        levels
    }

    /// The skip table an encoded posting list carries, read from its bytes.
    /// The decoder drops the table once it has checked it (Issue #1858), so
    /// only the bytes show it. `weight_flag` is whether the format has the
    /// v3 weights flag.
    fn written_skip_table(
        reader: &mut StructReader<Box<dyn StorageInput>>,
        weight_flag: bool,
    ) -> Vec<Vec<u32>> {
        reader.read_string().unwrap(); // term
        reader.read_varint().unwrap(); // total_frequency
        reader.read_varint().unwrap(); // doc_frequency
        reader.read_varint().unwrap(); // n
        reader.read_u8().unwrap(); // any_positions
        if weight_flag {
            reader.read_u8().unwrap(); // any_weights
        }
        let levels = reader.read_u8().unwrap();
        (0..levels)
            .map(|_| {
                let len = reader.read_varint().unwrap();
                (0..len).map(|_| reader.read_u32().unwrap()).collect()
            })
            .collect()
    }

    /// Every table the writer writes matches its doc ids, and the shape
    /// is unchanged by the refactor — through four levels (8^4 = 4096), and
    /// both loop exits: a top level of one entry, and a next level of none
    /// (Issue #1224). The decoded list no longer holds the table (Issue
    /// #1858), so it is read from the bytes `encode_v3` writes, and the
    /// decoder accepts them.
    #[test]
    fn every_written_skip_table_matches_its_doc_ids() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        for n in 0..=4200u32 {
            let ids: Vec<u32> = (0..n).map(|i| i * 3 + 1).collect();
            let expected = reference_build_skip_levels(&ids);
            assert_eq!(build_skip_levels(&ids), expected, "n = {n}");
            let mut list = PostingList::new("t".to_string());
            for &id in &ids {
                list.add_posting(Posting::with_frequency(u64::from(id), 1));
            }
            let mut reader = reader_over(&storage, "written", |w| list.encode_v3(w).unwrap());
            assert_eq!(written_skip_table(&mut reader, true), expected, "n = {n}");
            let mut reader = StructReader::new(storage.open_input("written").unwrap()).unwrap();
            let decoded =
                PostingList::decode_soa_v3(&mut reader).unwrap_or_else(|e| panic!("n = {n}: {e}"));
            assert_eq!(decoded.doc_ids, ids, "n = {n}");
        }
    }

    /// A v3 list of `n` postings with doc ids `1..=n` and frequency 1,
    /// after the skip table `write_levels` writes.
    fn skip_table_list(
        storage: &MemoryStorage,
        n: u64,
        write_levels: impl FnOnce(&mut StructWriter<Box<dyn StorageOutput>>),
    ) -> StructReader<Box<dyn StorageInput>> {
        reader_over(storage, "skip", |w| {
            write_v3_header(w, n, false, false);
            write_levels(w);
            for _ in 0..n {
                w.write_varint(1).unwrap(); // doc-id delta
            }
            for _ in 0..n {
                w.write_varint(1).unwrap(); // frequency
            }
        })
    }

    /// Twenty-three levels saturate the reader's top stride and divide it
    /// down to zero — a division by zero in release builds too (Issue
    /// #1224).
    #[test]
    fn a_skip_table_with_too_many_levels_is_rejected() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        let mut valid = skip_table_list(&storage, 8, |w| {
            w.write_u8(1).unwrap(); // num_levels
            w.write_varint(1).unwrap(); // level_len
            w.write_u32(8).unwrap(); // last doc id of the window
        });
        assert!(
            PostingList::decode_soa_v3(&mut valid).is_ok(),
            "the table the writer builds decodes"
        );

        let mut reader = skip_table_list(&storage, 8, |w| {
            w.write_u8(23).unwrap(); // num_levels
            for _ in 0..22 {
                w.write_varint(0).unwrap(); // empty level
            }
            w.write_varint(1).unwrap(); // top level_len
            w.write_u32(8).unwrap();
        });
        assert_corrupted(
            PostingList::decode_soa_v3(&mut reader),
            "its 8 doc ids (level count 23)",
        );
    }

    /// A table of the right shape whose entry is not the window's last doc
    /// id is rejected (Issue #1224): before Issue #1854 it would have made
    /// `skip_to` jump past matching documents, and it still shows a damaged
    /// posting list, whose doc ids may be the damaged part. The decoder
    /// checks the table before it drops it (Issue #1858).
    #[test]
    fn a_skip_table_with_a_wrong_entry_is_rejected() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        let mut reader = skip_table_list(&storage, 8, |w| {
            w.write_u8(1).unwrap(); // num_levels
            w.write_varint(1).unwrap(); // level_len
            w.write_u32(7).unwrap(); // not the last doc id, 8
        });
        assert_corrupted(
            PostingList::decode_soa_v3(&mut reader),
            "its 8 doc ids (level count 1)",
        );
    }

    /// A level whose length is not the shape's is rejected (Issue #1224):
    /// sixteen doc ids make one level of two entries, not one.
    #[test]
    fn a_skip_level_of_the_wrong_length_is_rejected() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        let mut reader = skip_table_list(&storage, 16, |w| {
            w.write_u8(1).unwrap(); // num_levels
            w.write_varint(1).unwrap(); // level_len, not 2
            w.write_u32(8).unwrap();
        });
        assert_corrupted(
            PostingList::decode_soa_v3(&mut reader),
            "its 16 doc ids (level count 1)",
        );
    }

    /// An empty list carries no skip table (Issue #1224).
    #[test]
    fn an_empty_list_with_a_skip_table_is_rejected() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        let mut reader = skip_table_list(&storage, 0, |w| {
            w.write_u8(1).unwrap(); // num_levels
            w.write_varint(1).unwrap(); // level_len
            w.write_u32(5).unwrap();
        });
        assert_corrupted(
            PostingList::decode_soa_v3(&mut reader),
            "its 0 doc ids (level count 1)",
        );
    }

    /// A doc-id delta that overflows the add is rejected (Issue #1224).
    /// The first delta is 1, since after doc id 0 the u32 narrowing alone
    /// would catch it.
    #[test]
    fn a_doc_id_delta_overflowing_the_add_is_rejected() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        let mut reader = reader_over(&storage, "delta", |w| {
            write_v3_header(w, 2, false, false);
            w.write_u8(0).unwrap(); // num_levels
            w.write_varint(1).unwrap(); // doc-id delta
            w.write_varint(u64::MAX).unwrap(); // doc-id delta
            w.write_varint(1).unwrap(); // frequency
            w.write_varint(1).unwrap(); // frequency
        });
        assert_corrupted(
            PostingList::decode_soa_v3(&mut reader),
            "doc id delta 18446744073709551615 after 1",
        );
    }

    /// A frequency beyond u32 is rejected rather than truncated (Issue
    /// #1224).
    #[test]
    fn a_frequency_beyond_u32_is_rejected() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        let mut reader = reader_over(&storage, "freq", |w| {
            write_v3_header(w, 1, false, false);
            w.write_u8(0).unwrap(); // num_levels
            w.write_varint(1).unwrap(); // doc-id delta
            w.write_varint(1 << 32).unwrap(); // frequency
        });
        assert_corrupted(
            PostingList::decode_soa_v3(&mut reader),
            "frequency 4294967296",
        );
    }

    /// One posting at doc id 1 whose positions are the `deltas`.
    fn position_list(
        storage: &MemoryStorage,
        deltas: &[u64],
    ) -> StructReader<Box<dyn StorageInput>> {
        position_list_with_frequency(storage, deltas.len() as u64, deltas)
    }

    /// [`position_list`] with its frequency as given rather than the number
    /// of positions.
    fn position_list_with_frequency(
        storage: &MemoryStorage,
        frequency: u64,
        deltas: &[u64],
    ) -> StructReader<Box<dyn StorageInput>> {
        reader_over(storage, "positions", |w| {
            write_v3_header(w, 1, true, false);
            w.write_u8(0).unwrap(); // num_levels
            w.write_varint(1).unwrap(); // doc-id delta
            w.write_varint(frequency).unwrap();
            w.write_u8(1).unwrap(); // has positions
            w.write_varint(deltas.len() as u64).unwrap(); // position count
            for &delta in deltas {
                w.write_varint(delta).unwrap();
            }
        })
    }

    /// A position delta beyond u32, or one that carries the position past
    /// it, is rejected rather than truncated or overflowed (Issue #1224).
    #[test]
    fn a_position_delta_leaving_u32_is_rejected() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        assert_corrupted(
            PostingList::decode_soa_v3(&mut position_list(&storage, &[1 << 32])),
            "position delta 4294967296 after 0",
        );
        assert_corrupted(
            PostingList::decode_soa_v3(&mut position_list(&storage, &[1, u64::from(u32::MAX)])),
            "position delta 4294967295 after 1",
        );
    }

    /// Positions the writer saturates at `u32::MAX` (a large
    /// `position_increment_gap`) still decode, repeated or not (Issue
    /// #1224).
    #[test]
    fn positions_saturated_at_u32_max_round_trip() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut list = PostingList::new("saturated".to_string());
        list.add_posting(Posting::with_positions(1, vec![u32::MAX, u32::MAX]));
        list.add_posting(Posting::with_positions(2, vec![1, u32::MAX]));
        let output = storage.create_output("saturated.bin").unwrap();
        let mut writer = StructWriter::new(output);
        list.encode_v3(&mut writer).unwrap();
        writer.close().unwrap();

        let mut reader = StructReader::new(storage.open_input("saturated.bin").unwrap()).unwrap();
        let decoded = PostingList::decode_soa_v3(&mut reader).unwrap();
        assert_eq!(
            decoded.positions,
            Some(vec![
                Some(vec![u32::MAX, u32::MAX]),
                Some(vec![1, u32::MAX]),
            ])
        );
    }

    // Issue #1235: contradictions the decoder used to read silently — a flag
    // byte other than 0 or 1, doc ids out of order, a frequency that is not
    // the posting's position count — are rejected, and the encoder no longer
    // loses positions that are out of order.

    /// One posting at doc id 1 with frequency 1, under the flag bytes
    /// given: its weight follows when `any_weights` is not 0, and its
    /// `has_positions` byte when `any_positions` is not 0, then the single
    /// position 3 when `has` is not 0.
    fn flag_list(
        storage: &MemoryStorage,
        any_positions: u8,
        any_weights: u8,
        has: u8,
    ) -> StructReader<Box<dyn StorageInput>> {
        reader_over(storage, "flags", |w| {
            write_v3_header_flags(w, 1, any_positions, any_weights);
            w.write_u8(0).unwrap(); // num_levels
            w.write_varint(1).unwrap(); // doc-id delta
            w.write_varint(1).unwrap(); // frequency
            if any_weights != 0 {
                w.write_f32(1.0).unwrap();
            }
            if any_positions != 0 {
                w.write_u8(has).unwrap();
                if has != 0 {
                    w.write_varint(1).unwrap(); // position count
                    w.write_varint(3).unwrap(); // position delta
                }
            }
        })
    }

    #[test]
    fn a_flag_other_than_0_or_1_is_rejected() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        let decoded = PostingList::decode_soa_v3(&mut flag_list(&storage, 1, 1, 1)).unwrap();
        assert_eq!(decoded.weights, vec![1.0]);
        assert_eq!(decoded.positions, Some(vec![Some(vec![3])]));
        let decoded = PostingList::decode_soa_v3(&mut flag_list(&storage, 1, 0, 0)).unwrap();
        assert_eq!(decoded.positions, Some(vec![None]));

        assert_corrupted(
            PostingList::decode_soa_v3(&mut flag_list(&storage, 2, 0, 0)),
            "any_positions flag is 2",
        );
        assert_corrupted(
            PostingList::decode_soa_v3(&mut flag_list(&storage, 0, 2, 0)),
            "any_weights flag is 2",
        );
        assert_corrupted(
            PostingList::decode_soa_v3(&mut flag_list(&storage, 1, 0, 2)),
            "has_positions flag is 2",
        );
    }

    /// A tail doc-id delta of 0 repeats the previous id. The first posting's
    /// delta is from 0, so a first doc id of 0 is not a repeat.
    #[test]
    fn a_repeated_doc_id_is_rejected() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        let tail_list = |deltas: [u64; 2]| {
            reader_over(&storage, "repeat", |w| {
                write_v3_header(w, 2, false, false);
                w.write_u8(0).unwrap(); // num_levels
                for delta in deltas {
                    w.write_varint(delta).unwrap(); // doc-id delta
                }
                for _ in deltas {
                    w.write_varint(1).unwrap(); // frequency
                }
            })
        };
        let decoded = PostingList::decode_soa_v3(&mut tail_list([0, 1])).unwrap();
        assert_eq!(decoded.doc_ids, vec![0, 1]);

        assert_corrupted(
            PostingList::decode_soa_v3(&mut tail_list([5, 0])),
            "not strictly ascending, 5 at posting 1 follows 5",
        );
    }

    /// One full block of 128 postings with frequency 1 whose doc ids are
    /// `ids`, bit-packed as the writer packs them and after the skip table
    /// the writer builds from them.
    fn block_list(
        storage: &MemoryStorage,
        ids: &[u32; POSTING_BLOCK_LEN],
    ) -> StructReader<Box<dyn StorageInput>> {
        reader_over(storage, "block", |w| {
            write_v3_header(w, POSTING_BLOCK_LEN as u64, false, false);
            let levels = build_skip_levels(ids);
            w.write_u8(levels.len() as u8).unwrap(); // num_levels
            for level in &levels {
                w.write_varint(level.len() as u64).unwrap();
                for &doc_id in level {
                    w.write_u32(doc_id).unwrap();
                }
            }
            let bitpacker = BitPacker4x::new();
            let mut packed = [0u8; 4 * POSTING_BLOCK_LEN];
            let num_bits = bitpacker.num_bits_sorted(0, ids);
            let bytes = bitpacker.compress_sorted(0, ids, &mut packed, num_bits);
            w.write_u8(num_bits).unwrap();
            w.write_raw(&packed[..bytes]).unwrap();
            let frequencies = [1u32; POSTING_BLOCK_LEN];
            let num_bits = bitpacker.num_bits(&frequencies);
            let bytes = bitpacker.compress(&frequencies, &mut packed, num_bits);
            w.write_u8(num_bits).unwrap();
            w.write_raw(&packed[..bytes]).unwrap();
        })
    }

    /// A bit-packed block is unpacked with wrapping deltas, so a corrupt one
    /// descends rather than failing. The skip table matches the ids, so only
    /// their order is wrong.
    #[test]
    fn a_block_whose_doc_ids_descend_is_rejected() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        let mut ids: [u32; POSTING_BLOCK_LEN] = std::array::from_fn(|i| i as u32 * 2 + 1);
        let decoded = PostingList::decode_soa_v3(&mut block_list(&storage, &ids)).unwrap();
        assert_eq!(decoded.doc_ids, ids);

        ids[64] = 10; // after 127
        assert_corrupted(
            PostingList::decode_soa_v3(&mut block_list(&storage, &ids)),
            "not strictly ascending, 10 at posting 64 follows 127",
        );
    }

    /// A posting's frequency is its position count whenever it carries
    /// positions; one without positions keeps any frequency (see
    /// `test_round_trip_mixed_positions`).
    #[test]
    fn a_frequency_other_than_the_position_count_is_rejected() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        let decoded =
            PostingList::decode_soa_v3(&mut position_list_with_frequency(&storage, 2, &[1, 1]))
                .unwrap();
        assert_eq!(decoded.frequencies, vec![2]);
        assert_eq!(decoded.positions, Some(vec![Some(vec![1, 2])]));

        assert_corrupted(
            PostingList::decode_soa_v3(&mut position_list_with_frequency(&storage, 3, &[1, 1])),
            "doc 1 has 2 positions but a frequency of 3",
        );
    }

    /// Positions out of order are written sorted rather than flattened to a
    /// repeat (`[5, 3]` used to read back as `[5, 5]`), repeats kept and
    /// sorted ones unchanged — including those `add_posting` appends when
    /// the same document is added twice.
    #[test]
    fn positions_out_of_order_are_written_sorted() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        let mut list = PostingList::new("unsorted".to_string());
        list.add_posting(Posting::with_positions(1, vec![5, 3]));
        list.add_posting(Posting::with_positions(2, vec![5, 5, 3]));
        list.add_posting(Posting::with_positions(3, vec![1, 4, 4, 9]));
        list.add_posting(Posting::with_positions(4, vec![7, 8]));
        list.add_posting(Posting::with_positions(4, vec![2]));
        let mut reader = reader_over(&storage, "unsorted", |w| list.encode_v3(w).unwrap());

        let decoded = PostingList::decode_soa_v3(&mut reader).unwrap();
        assert_eq!(decoded.frequencies, vec![2, 3, 4, 3]);
        assert_eq!(
            decoded.positions,
            Some(vec![
                Some(vec![3, 5]),
                Some(vec![3, 5, 5]),
                Some(vec![1, 4, 4, 9]),
                Some(vec![2, 7, 8]),
            ])
        );
    }
}
