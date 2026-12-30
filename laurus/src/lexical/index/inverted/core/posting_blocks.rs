//! Posting list format v5: blocks a reader can decode one at a time
//! (Issue #589).
//!
//! Format v4, which this replaces, stored a list section by section: every
//! doc-id block, then every frequency block, then each posting's positions
//! in one stream with no offsets. A reader that needed one block's postings
//! had to decode, or at least walk, everything before it. Format v5 groups
//! each block's doc ids and frequencies together, puts each block's
//! positions in a separate area, and puts a fixed-width directory of the
//! blocks' last doc ids and byte ends in front, so that a reader can reach
//! block `b` without touching blocks `0..b`.
//!
//! # Layout
//!
//! ```text
//! Header     [term: varint length + UTF-8 bytes]
//!            [total_frequency: varint]
//!            [n: varint]                  posting count, also the doc frequency
//!            [flags: u8]                  POSITIONS | MIXED_POSITIONS | WIDE_OFFSETS
//! Directory  only when the list has two blocks or more; little-endian
//!            [last_doc: u32 × blocks]     block b's last doc id
//!            [df_end:   uW  × blocks]     end of block b in the doc/freq area
//!            [pos_end:  uW  × blocks]     end of block b in the positions area,
//!                                         only with POSITIONS
//! Doc/freq   for each block, in order:
//!              full block (128 postings):
//!                [nb_doc: u8] [doc-id deltas from the base, bit-packed: 16 × nb_doc bytes]
//!                [nb_freq: u8] [frequencies, bit-packed: 16 × nb_freq bytes]
//!              last block, when shorter than 128 postings:
//!                [doc-id delta from the previous id: varint × len]
//!                [frequency: varint × len]
//! Positions  only with POSITIONS; for each block, in order:
//!              [presence bitmap: ceil(len / 8) bytes]   only with MIXED_POSITIONS
//!              for each posting with positions, exactly `frequency` varints:
//!                its positions in ascending order, each as the delta from
//!                the previous one (the first from 0)
//! ```
//!
//! `W` is 4, or 8 with `WIDE_OFFSETS`, which the writer sets only when an
//! area exceeds `u32::MAX` bytes. Ends are relative to the start of their
//! area. Block `b`'s doc-id deltas start from block `b - 1`'s last doc id,
//! read from the directory, and from 0 for block 0.
//!
//! A posting's positions carry no count: it is the posting's frequency, as
//! `Posting::with_positions` and `PostingList::add_posting` keep it. Weights
//! are not stored: every segment posting has the default weight 1.0
//! (Issue #553), and the encoder refuses any other.
//!
//! Block `b` holds the same 128 postings as entry `b` of the term's
//! `BlockMax` in the term dictionary.
//!
//! # Checks
//!
//! [`PostingBlocks::open`] checks what it can without decoding a block:
//! the header's flags, that the posting count fits the segment, that the
//! directory and the areas exactly fill the list, that the last doc ids
//! strictly ascend and that the ends never decrease. Each block's decoder
//! checks the rest when the block is decoded: the bit widths, that the
//! block spans exactly its directory range, that its doc ids strictly
//! ascend from the previous block's last doc id to its own. A reader of any
//! of a block's positions checks that they are as many as the block's
//! frequencies say and fill exactly their range, and that those it reads fit
//! in `u32`. A reader that decodes every block and every posting's positions
//! has therefore checked the whole list.

use std::borrow::Cow;

use bitpacking::{BitPacker, BitPacker4x};
use bytes::Bytes;

use crate::error::{LaurusError, Result};
use crate::lexical::index::inverted::core::posting::{DecodedPostingList, PostingList};
use crate::lexical::index::structures::dictionary::BLOCK_SIZE;
use crate::util::varint::{read_varint, write_varint};

/// Postings per block. The last block of a list may hold fewer.
pub const BLOCK_LEN: usize = BitPacker4x::BLOCK_LEN;

// A list's blocks line up with the dictionary's per-block score bounds.
const _: () = assert!(BLOCK_LEN == BLOCK_SIZE);

/// Bytes of a bit-packed block of [`BLOCK_LEN`] values per bit of width.
const PACKED_BYTES_PER_BIT: usize = BLOCK_LEN / 8;

/// Some posting carries positions; the positions area is present.
const FLAG_POSITIONS: u8 = 1;
/// Some posting carries no positions; each block's positions start with a
/// presence bitmap.
const FLAG_MIXED_POSITIONS: u8 = 1 << 1;
/// The directory's ends are `u64` rather than `u32`.
const FLAG_WIDE_OFFSETS: u8 = 1 << 2;
/// Every flag this version defines.
const KNOWN_FLAGS: u8 = FLAG_POSITIONS | FLAG_MIXED_POSITIONS | FLAG_WIDE_OFFSETS;

/// A corruption error naming what was found.
fn corrupted(what: impl std::fmt::Display) -> LaurusError {
    LaurusError::index(format!("posting list: {what} — segment is corrupted"))
}

/// A varint at `*cursor`, as a corruption error when it is truncated or
/// overflows.
///
/// Most of a list's varints take one byte, which is read in place (Issue
/// #2116).
#[inline]
fn varint(bytes: &[u8], cursor: &mut usize) -> Result<u64> {
    if let Some(&byte) = bytes.get(*cursor)
        && byte < 0x80
    {
        *cursor += 1;
        return Ok(u64::from(byte));
    }
    long_varint(bytes, cursor)
}

/// [`varint`] for one of several bytes, or none.
#[cold]
fn long_varint(bytes: &[u8], cursor: &mut usize) -> Result<u64> {
    read_varint(bytes, cursor, "posting list").map_err(|e| corrupted(e.to_string()))
}

/// Move `*cursor` past the next `n` varints without decoding them, by their
/// last bytes, the only ones below 0x80.
fn skip_varints(bytes: &[u8], cursor: &mut usize, n: u64) -> Result<()> {
    /// The top bit of each byte.
    const TOP_BITS: u64 = 0x8080_8080_8080_8080;
    let mut left = n;
    // A word ends at most eight varints, so none of them is one too many.
    while left >= 8 {
        let Some(word) = bytes
            .get(*cursor..)
            .and_then(|rest| rest.first_chunk::<8>())
        else {
            break;
        };
        left -= u64::from((!u64::from_le_bytes(*word) & TOP_BITS).count_ones());
        *cursor += 8;
    }
    while left > 0 {
        let byte = *bytes
            .get(*cursor)
            .ok_or_else(|| corrupted("the varints end before their count"))?;
        left -= u64::from(byte < 0x80);
        *cursor += 1;
    }
    Ok(())
}

/// How many varints end in `bytes`.
fn varint_ends(bytes: &[u8]) -> u64 {
    // Counts of up to 255 bytes fit in a byte, which lets the inner loop
    // work on many bytes at a time.
    bytes
        .chunks(255)
        .map(|chunk| {
            let ends = chunk
                .iter()
                .fold(0u8, |ends, &byte| ends + u8::from(byte < 0x80));
            u64::from(ends)
        })
        .sum()
}

/// A block's bit width, rejected above 32: no `u32` needs more, and
/// `bitpacking` panics on a wider one.
fn checked_num_bits(num_bits: u8) -> Result<u8> {
    if num_bits > 32 {
        return Err(corrupted(format_args!(
            "a block declares {num_bits} bits per value, more than 32"
        )));
    }
    Ok(num_bits)
}

/// Buffers the encoder reuses from one list to the next.
#[derive(Debug, Default)]
pub struct EncodeScratch {
    /// The columns of a [`PostingList`] being encoded.
    columns: PostingColumns,
    doc_freq: Vec<u8>,
    positions: Vec<u8>,
    last_doc: Vec<u32>,
    df_end: Vec<u64>,
    pos_end: Vec<u64>,
    packed: Vec<u8>,
}

/// An error refusing to encode the posting list of `term`.
fn refuse(term: &str, what: impl std::fmt::Display) -> LaurusError {
    LaurusError::index(format!(
        "posting list {term:?}: {what}; refusing to encode it"
    ))
}

/// The error for a posting whose doc id a segment cannot hold.
pub(crate) fn doc_id_too_large(term: &str, doc_id: u64) -> LaurusError {
    refuse(
        term,
        format_args!("doc id {doc_id} exceeds u32::MAX, too large for the bit-packed format"),
    )
}

/// One term's postings as flat columns, the form the encoder reads
/// (Issue #2055).
#[derive(Debug, Default)]
pub(crate) struct PostingColumns {
    doc_ids: Vec<u32>,
    /// Parallel to `doc_ids`.
    frequencies: Vec<u32>,
    /// Whether each posting has positions. Parallel to `doc_ids`.
    has_positions: Vec<bool>,
    /// The positions of every posting that has some, one posting's after the
    /// other's: as many as its frequency.
    positions: Vec<u32>,
}

impl PostingColumns {
    /// Drop every posting.
    pub(crate) fn clear(&mut self) {
        self.doc_ids.clear();
        self.frequencies.clear();
        self.has_positions.clear();
        self.positions.clear();
    }

    /// Append a posting.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - Above that of every posting before it.
    /// * `frequency` - How often the term occurs in the document.
    /// * `positions` - `None`, or as many as `frequency`, in any order.
    pub(crate) fn push(&mut self, doc_id: u32, frequency: u32, positions: Option<&[u32]>) {
        debug_assert!(self.doc_ids.last().is_none_or(|&last| last < doc_id));
        debug_assert!(positions.is_none_or(|p| p.len() == frequency as usize));
        self.doc_ids.push(doc_id);
        self.frequencies.push(frequency);
        self.has_positions.push(positions.is_some());
        self.positions.extend_from_slice(positions.unwrap_or(&[]));
    }

    /// Hold `list`'s postings instead of the present ones.
    ///
    /// # Errors
    ///
    /// Returns an error when the list is not one a segment holds: see
    /// [`PostingList::encode_v5`].
    pub(crate) fn copy_from_list(&mut self, list: &PostingList) -> Result<()> {
        self.clear();
        let term = &list.term;
        let n = list.postings.len();
        if list.doc_frequency != n as u64 {
            return Err(refuse(
                term,
                format_args!(
                    "its doc frequency is {} but it has {n} postings",
                    list.doc_frequency
                ),
            ));
        }
        for posting in &list.postings {
            let did = posting.doc_id;
            let doc_id = u32::try_from(did).map_err(|_| doc_id_too_large(term, did))?;
            if self.doc_ids.last().is_some_and(|&last| last >= doc_id) {
                return Err(refuse(
                    term,
                    format_args!("its doc ids do not strictly ascend at doc id {did}"),
                ));
            }
            if posting.weight != 1.0 {
                return Err(refuse(
                    term,
                    format_args!(
                        "doc {did} has weight {}, and format v5 stores only the default 1.0",
                        posting.weight
                    ),
                ));
            }
            if let Some(positions) = &posting.positions
                && positions.len() as u64 != u64::from(posting.frequency)
            {
                return Err(refuse(
                    term,
                    format_args!(
                        "doc {did} has {} positions but a frequency of {}",
                        positions.len(),
                        posting.frequency
                    ),
                ));
            }
            self.push(doc_id, posting.frequency, posting.positions.as_deref());
        }
        let total_frequency = self.total_frequency();
        if total_frequency != list.total_frequency {
            return Err(refuse(
                term,
                format_args!(
                    "its total frequency is {} but its postings' frequencies sum to \
                     {total_frequency}",
                    list.total_frequency
                ),
            ));
        }
        Ok(())
    }

    /// Doc ids, in ascending order.
    pub(crate) fn doc_ids(&self) -> &[u32] {
        &self.doc_ids
    }

    /// Frequencies, parallel to [`Self::doc_ids`].
    pub(crate) fn frequencies(&self) -> &[u32] {
        &self.frequencies
    }

    /// The sum of the frequencies.
    pub(crate) fn total_frequency(&self) -> u64 {
        self.frequencies.iter().map(|&f| u64::from(f)).sum()
    }

    /// Each posting's doc id, frequency and positions.
    #[cfg(test)]
    pub(crate) fn to_postings(&self) -> Vec<(u32, u32, Option<Vec<u32>>)> {
        let mut positions = self.positions.iter().copied();
        let has_positions = self.has_positions.iter();
        let mut postings = Vec::new();
        for ((&doc_id, &freq), &has) in self
            .doc_ids
            .iter()
            .zip(&self.frequencies)
            .zip(has_positions)
        {
            let positions = has.then(|| positions.by_ref().take(freq as usize).collect());
            postings.push((doc_id, freq, positions));
        }
        postings
    }

    /// Append these postings of `term` to `out` in posting format v5 (see
    /// the [module docs](crate::lexical::index::inverted::core::posting_blocks)).
    pub(crate) fn encode_v5(&self, term: &str, out: &mut Vec<u8>, scratch: &mut EncodeScratch) {
        self.encode_v5_with(term, out, scratch, false);
    }

    /// [`Self::encode_v5`], with `force_wide` writing `u64` ends even when
    /// `u32` ones would do, so that tests can reach the wide form.
    fn encode_v5_with(
        &self,
        term: &str,
        out: &mut Vec<u8>,
        scratch: &mut EncodeScratch,
        force_wide: bool,
    ) {
        let any_positions = self.has_positions.contains(&true);
        let mixed = any_positions && self.has_positions.contains(&false);

        let EncodeScratch {
            columns: _,
            doc_freq,
            positions: pos_area,
            last_doc,
            df_end,
            pos_end,
            packed,
        } = scratch;
        doc_freq.clear();
        pos_area.clear();
        last_doc.clear();
        df_end.clear();
        pos_end.clear();
        packed.resize(32 * PACKED_BYTES_PER_BIT, 0);

        let bitpacker = BitPacker4x::new();
        let mut base = 0u32;
        // The positions of the postings not encoded yet.
        let mut positions_left = self.positions.as_slice();
        let blocks = self
            .doc_ids
            .chunks(BLOCK_LEN)
            .zip(self.frequencies.chunks(BLOCK_LEN))
            .zip(self.has_positions.chunks(BLOCK_LEN));
        for ((ids, freqs), has_positions) in blocks {
            let len = ids.len();
            if len == BLOCK_LEN {
                let nb = bitpacker.num_bits_sorted(base, ids);
                let bytes = usize::from(nb) * PACKED_BYTES_PER_BIT;
                bitpacker.compress_sorted(base, ids, &mut packed[..bytes], nb);
                doc_freq.push(nb);
                doc_freq.extend_from_slice(&packed[..bytes]);
                let nb = bitpacker.num_bits(freqs);
                let bytes = usize::from(nb) * PACKED_BYTES_PER_BIT;
                bitpacker.compress(freqs, &mut packed[..bytes], nb);
                doc_freq.push(nb);
                doc_freq.extend_from_slice(&packed[..bytes]);
            } else {
                let mut prev = base;
                for &id in ids {
                    write_varint(doc_freq, u64::from(id - prev));
                    prev = id;
                }
                for &freq in freqs {
                    write_varint(doc_freq, u64::from(freq));
                }
            }
            base = ids[len - 1];
            last_doc.push(base);
            df_end.push(doc_freq.len() as u64);

            if any_positions {
                if mixed {
                    let start = pos_area.len();
                    pos_area.resize(start + len.div_ceil(8), 0);
                    for (i, &has_positions) in has_positions.iter().enumerate() {
                        if has_positions {
                            pos_area[start + i / 8] |= 1 << (i % 8);
                        }
                    }
                }
                for (&freq, &has_positions) in freqs.iter().zip(has_positions) {
                    if !has_positions {
                        continue;
                    }
                    let (positions, rest) = positions_left.split_at(freq as usize);
                    positions_left = rest;
                    // Stored as unsigned deltas, so in ascending order,
                    // sorting a copy when needed (Issue #1235). Repeats
                    // stay: positions saturated at `u32::MAX` repeat in a
                    // valid list.
                    let positions: Cow<'_, [u32]> = if positions.is_sorted() {
                        Cow::Borrowed(positions)
                    } else {
                        let mut sorted = positions.to_vec();
                        sorted.sort_unstable();
                        Cow::Owned(sorted)
                    };
                    let mut prev = 0u32;
                    for &pos in positions.iter() {
                        write_varint(pos_area, u64::from(pos - prev));
                        prev = pos;
                    }
                }
                pos_end.push(pos_area.len() as u64);
            }
        }

        let wide = force_wide
            || doc_freq.len() as u64 > u64::from(u32::MAX)
            || pos_area.len() as u64 > u64::from(u32::MAX);
        let mut flags = 0u8;
        if any_positions {
            flags |= FLAG_POSITIONS;
        }
        if mixed {
            flags |= FLAG_MIXED_POSITIONS;
        }
        if wide {
            flags |= FLAG_WIDE_OFFSETS;
        }

        write_varint(out, term.len() as u64);
        out.extend_from_slice(term.as_bytes());
        write_varint(out, self.total_frequency());
        write_varint(out, self.doc_ids.len() as u64);
        out.push(flags);
        if last_doc.len() >= 2 {
            for &id in last_doc.iter() {
                out.extend_from_slice(&id.to_le_bytes());
            }
            let ends = if any_positions {
                [df_end.as_slice(), pos_end.as_slice()]
            } else {
                [df_end.as_slice(), &[]]
            };
            for &end in ends.iter().flat_map(|column| column.iter()) {
                if wide {
                    out.extend_from_slice(&end.to_le_bytes());
                } else {
                    // At most `u32::MAX`, or `wide` would be set.
                    out.extend_from_slice(&(end as u32).to_le_bytes());
                }
            }
        }
        out.extend_from_slice(doc_freq);
        out.extend_from_slice(pos_area);
    }
}

impl PostingList {
    /// Append this list to `out` in posting format v5 (see the
    /// [module docs](crate::lexical::index::inverted::core::posting_blocks)).
    ///
    /// # Arguments
    ///
    /// * `out` - The buffer to append the encoded list to.
    /// * `scratch` - Buffers reused across calls.
    ///
    /// # Errors
    ///
    /// Returns an error, writing nothing, when the list is not one a
    /// segment holds: its doc ids do not strictly ascend or exceed
    /// `u32::MAX`, a posting's weight is not 1.0, a posting's positions are
    /// not as many as its frequency, or `doc_frequency` or
    /// `total_frequency` disagree with the postings.
    pub fn encode_v5(&self, out: &mut Vec<u8>, scratch: &mut EncodeScratch) -> Result<()> {
        self.encode_v5_with(out, scratch, false)
    }

    /// [`Self::encode_v5`], with `force_wide` as in
    /// [`PostingColumns::encode_v5_with`].
    fn encode_v5_with(
        &self,
        out: &mut Vec<u8>,
        scratch: &mut EncodeScratch,
        force_wide: bool,
    ) -> Result<()> {
        let mut columns = std::mem::take(&mut scratch.columns);
        let copied = columns.copy_from_list(self);
        if copied.is_ok() {
            columns.encode_v5_with(&self.term, out, scratch, force_wide);
        }
        scratch.columns = columns;
        copied
    }
}

/// One posting list in format v5, opened over its bytes without decoding
/// a block (see the [module docs](crate::lexical::index::inverted::core::posting_blocks)).
///
/// Cloning shares the bytes.
#[derive(Debug, Clone)]
pub struct PostingBlocks {
    /// The whole encoded list.
    bytes: Bytes,
    /// Where the term's bytes start.
    term_start: usize,
    /// Where the term's bytes end.
    term_end: usize,
    total_frequency: u64,
    /// Posting count.
    len: usize,
    flags: u8,
    /// `ceil(len / BLOCK_LEN)`.
    block_count: usize,
    /// Where the directory starts. Only meaningful with two blocks or
    /// more.
    dir_start: usize,
    /// Bytes per end in the directory: 4, or 8 with `WIDE_OFFSETS`.
    width: usize,
    /// Where the doc/freq area starts.
    df_start: usize,
    /// Where the positions area starts, which is where the doc/freq area
    /// ends.
    pos_start: usize,
    /// The lowest doc id the list may hold: its segment's (see
    /// [`Self::check_against`]).
    min_doc: u32,
    /// The highest doc id the list may hold.
    max_doc: u32,
    /// The last doc id of a one-block list's block, as its dictionary
    /// entry records it, which no directory holds to check it against.
    single_last: Option<u32>,
}

impl PostingBlocks {
    /// Open the list in `bytes`, which must hold exactly one encoded list.
    ///
    /// # Arguments
    ///
    /// * `bytes` - The encoded list.
    /// * `max_postings` - The most postings a list can hold: its segment's
    ///   document count.
    ///
    /// # Errors
    ///
    /// Returns a corruption error when the header, the directory or the
    /// areas' sizes are not those of a list (see the module docs' Checks).
    pub fn open(bytes: Bytes, max_postings: u64) -> Result<Self> {
        let data: &[u8] = &bytes;
        let mut cursor = 0usize;
        let term_len = varint(data, &mut cursor)?;
        let term_start = cursor;
        let term_end = usize::try_from(term_len)
            .ok()
            .and_then(|len| term_start.checked_add(len))
            .filter(|&end| end <= data.len())
            .ok_or_else(|| {
                corrupted(format_args!(
                    "the term takes {term_len} bytes, more than the {} left",
                    data.len() - term_start
                ))
            })?;
        cursor = term_end;
        let total_frequency = varint(data, &mut cursor)?;
        let n = varint(data, &mut cursor)?;
        if n > max_postings {
            return Err(corrupted(format_args!(
                "the header declares {n} postings but the segment holds only {max_postings} \
                 documents"
            )));
        }
        let flags = *data
            .get(cursor)
            .ok_or_else(|| corrupted("the header ends before its flags"))?;
        cursor += 1;
        if flags & !KNOWN_FLAGS != 0 {
            return Err(corrupted(format_args!("unknown flags {flags:#04x}")));
        }
        if flags & FLAG_MIXED_POSITIONS != 0 && flags & FLAG_POSITIONS == 0 {
            return Err(corrupted(
                "the flags mark positions as mixed but not present",
            ));
        }
        // Each block takes at least two bytes of the doc/freq area (a full
        // block's two widths, or a varint for each of a short block's doc
        // ids and frequencies), so a count needing more blocks than the
        // bytes left can hold is corrupt. Checking it first means nothing is
        // sized by a corrupt count.
        let left = (data.len() - cursor) as u64;
        if n > 0 && n.div_ceil(BLOCK_LEN as u64).saturating_mul(2) > left {
            return Err(corrupted(format_args!(
                "the header declares {n} postings but only {left} bytes are left"
            )));
        }
        let len = usize::try_from(n).map_err(|_| {
            corrupted(format_args!(
                "the header declares {n} postings, more than usize"
            ))
        })?;
        let block_count = len.div_ceil(BLOCK_LEN);
        let width = if flags & FLAG_WIDE_OFFSETS != 0 { 8 } else { 4 };
        let mut blocks = PostingBlocks {
            bytes: bytes.clone(),
            term_start,
            term_end,
            total_frequency,
            len,
            flags,
            block_count,
            dir_start: cursor,
            width,
            df_start: cursor,
            pos_start: cursor,
            min_doc: 0,
            max_doc: u32::MAX,
            single_last: None,
        };
        match block_count {
            0 => {
                if flags != 0 || cursor != data.len() {
                    return Err(corrupted(format_args!(
                        "an empty list has flags {flags:#04x} and {} trailing bytes",
                        data.len() - cursor
                    )));
                }
            }
            1 => blocks.open_single_block(data)?,
            _ => blocks.open_directory(data)?,
        }
        Ok(blocks)
    }

    /// Find where a one-block list's doc/freq area ends, which no
    /// directory records: from the full block's two widths, or by counting
    /// a short block's varints, which are checked when it is decoded.
    fn open_single_block(&mut self, data: &[u8]) -> Result<()> {
        let start = self.df_start;
        let end = if self.len == BLOCK_LEN {
            let width_at = |at: usize| -> Result<usize> {
                let nb = *data
                    .get(at)
                    .ok_or_else(|| corrupted("the block ends before its bit width"))?;
                Ok(usize::from(checked_num_bits(nb)?) * PACKED_BYTES_PER_BIT)
            };
            let freq_at = start + 1 + width_at(start)?;
            freq_at + 1 + width_at(freq_at)?
        } else {
            let mut cursor = start;
            skip_varints(data, &mut cursor, 2 * self.len as u64)?;
            cursor
        };
        if end > data.len() {
            return Err(corrupted(format_args!(
                "the block takes {} bytes, more than the {} left",
                end - start,
                data.len() - start
            )));
        }
        self.pos_start = end;
        if !self.has_positions() && end != data.len() {
            return Err(corrupted(format_args!(
                "a list without positions has {} bytes after its block",
                data.len() - end
            )));
        }
        Ok(())
    }

    /// Check the directory of a list of two blocks or more, and find where
    /// its areas start.
    fn open_directory(&mut self, data: &[u8]) -> Result<()> {
        let columns = if self.has_positions() { 2 } else { 1 };
        let blocks = self.block_count;
        let dir_len = blocks
            .checked_mul(4 + columns * self.width)
            .filter(|&len| len <= data.len() - self.dir_start)
            .ok_or_else(|| {
                corrupted(format_args!(
                    "the directory of {blocks} blocks is longer than the {} bytes left",
                    data.len() - self.dir_start
                ))
            })?;
        let df_start = self.dir_start + dir_len;
        let areas = (data.len() - df_start) as u64;

        // Every check folds without an early exit, so that the scans
        // vectorise; the offending entry is found only once one has failed.
        let last_docs = &data[self.dir_start..self.dir_start + 4 * blocks];
        let ascending = last_docs
            .as_chunks::<4>()
            .0
            .windows(2)
            .fold(true, |ok, pair| {
                ok & (u32::from_le_bytes(pair[0]) < u32::from_le_bytes(pair[1]))
            });
        if !ascending {
            return Err(corrupted(
                "the directory's last doc ids do not strictly ascend",
            ));
        }
        let df_last = self.check_ends(data, 0, 2)?;
        let pos_last = if columns == 2 {
            self.check_ends(data, 1, 0)?
        } else {
            0
        };
        if df_last.checked_add(pos_last) != Some(areas) {
            return Err(corrupted(format_args!(
                "the directory's areas end at {df_last} and {pos_last} bytes, but {areas} \
                 bytes follow it"
            )));
        }
        self.df_start = df_start;
        // Within `data`, by the check just made.
        self.pos_start = df_start + df_last as usize;
        Ok(())
    }

    /// Check that one column of directory ends grows by at least
    /// `min_step` per block, from 0, and return its last end.
    fn check_ends(&self, data: &[u8], column: usize, min_step: u64) -> Result<u64> {
        let start = self.dir_start + 4 * self.block_count + column * self.block_count * self.width;
        let column_bytes = &data[start..start + self.block_count * self.width];
        let ends = (0..self.block_count).map(|b| read_end(column_bytes, self.width, b));
        let (ok, last) = ends.fold((true, 0u64), |(ok, prev), end| {
            (ok & (end >= prev.saturating_add(min_step)), end)
        });
        if !ok {
            let what = if column == 0 { "doc/freq" } else { "positions" };
            return Err(corrupted(format_args!(
                "the directory's {what} ends do not grow by at least {min_step} bytes per \
                 block"
            )));
        }
        Ok(last)
    }

    /// Check the list against what its segment and its dictionary entry say
    /// of it, as far as the directory allows without decoding a block, and
    /// keep the rest to check as blocks are decoded.
    ///
    /// A list that decodes cleanly can still hold ids outside its segment,
    /// or end its blocks where the dictionary's per-block score bounds do
    /// not, which would apply one block's bound to another's documents.
    ///
    /// # Arguments
    ///
    /// * `min_doc` - The segment's lowest doc id.
    /// * `max_doc` - The segment's highest doc id.
    /// * `block_last` - The last doc id of each of the term's block-max
    ///   entries in the dictionary; empty when it stores none, which the
    ///   scorer then does without.
    ///
    /// # Errors
    ///
    /// Returns a corruption error when the block-max entries are not one per
    /// block, or end other than where the directory's blocks do, or when the
    /// directory's last doc ids fall outside the segment.
    pub fn check_against(mut self, min_doc: u64, max_doc: u64, block_last: &[u64]) -> Result<Self> {
        let blocks = self.block_count;
        if !block_last.is_empty() && block_last.len() != blocks {
            return Err(corrupted(format_args!(
                "the dictionary has {} block-max entries for {} postings, not {blocks}",
                block_last.len(),
                self.len
            )));
        }
        if blocks >= 2 {
            for (b, &expected) in block_last.iter().enumerate() {
                let last = self.last_doc(b).unwrap_or_default();
                if u64::from(last) != expected {
                    return Err(corrupted(format_args!(
                        "block-max entry {b} ends at doc id {expected}, but block {b} of the list \
                         ends at {last}"
                    )));
                }
            }
            let first_last = self.last_doc(0).unwrap_or_default();
            if u64::from(first_last) < min_doc {
                return Err(corrupted(format_args!(
                    "doc id {first_last} is below the segment's min_doc_id {min_doc}"
                )));
            }
            let last = self.last_doc(blocks - 1).unwrap_or_default();
            if u64::from(last) > max_doc {
                return Err(corrupted(format_args!(
                    "doc id {last} is above the segment's max_doc_id {max_doc}"
                )));
            }
        } else if let Some(&expected) = block_last.first() {
            self.single_last = Some(u32::try_from(expected).map_err(|_| {
                corrupted(format_args!(
                    "block-max entry 0 ends at doc id {expected}, past u32::MAX"
                ))
            })?);
        }
        // Ids are u32, so bounds past it hold every id.
        self.min_doc = u32::try_from(min_doc).unwrap_or(u32::MAX);
        self.max_doc = u32::try_from(max_doc).unwrap_or(u32::MAX);
        Ok(self)
    }

    /// The term's bytes: the `"field:term"` key the list was written for.
    pub fn term_bytes(&self) -> &[u8] {
        &self.bytes[self.term_start..self.term_end]
    }

    /// The total frequency the header records.
    pub fn total_frequency(&self) -> u64 {
        self.total_frequency
    }

    /// The number of postings.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the list has no postings.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether some posting carries positions.
    pub fn has_positions(&self) -> bool {
        self.flags & FLAG_POSITIONS != 0
    }

    /// The length of the encoded list in bytes.
    pub fn encoded_len(&self) -> usize {
        self.bytes.len()
    }

    /// The number of blocks, `ceil(len / BLOCK_LEN)`.
    pub fn block_count(&self) -> usize {
        self.block_count
    }

    /// The number of postings in block `b`: [`BLOCK_LEN`], or fewer for
    /// the last block.
    ///
    /// # Panics
    ///
    /// Panics if `b` is not below [`Self::block_count`].
    pub fn block_len(&self, b: usize) -> usize {
        assert!(b < self.block_count, "block {b} of {}", self.block_count);
        (self.len - b * BLOCK_LEN).min(BLOCK_LEN)
    }

    /// Block `b`'s last doc id, from the directory, or `None` for a list of
    /// one block, which has no directory.
    ///
    /// # Panics
    ///
    /// Panics if `b` is not below [`Self::block_count`].
    pub fn last_doc(&self, b: usize) -> Option<u32> {
        assert!(b < self.block_count, "block {b} of {}", self.block_count);
        if self.block_count < 2 {
            return None;
        }
        let at = self.dir_start + 4 * b;
        let mut le = [0u8; 4];
        le.copy_from_slice(&self.bytes[at..at + 4]);
        Some(u32::from_le_bytes(le))
    }

    /// The first block at or after `from` whose last doc id is at least
    /// `target`, or [`Self::block_count`] when there is none.
    ///
    /// It gallops over the directory's last doc ids from `from`, probing
    /// `from`, `from + 1`, `from + 2`, `from + 4`, … and then
    /// binary-searching the last interval, so a block `d` blocks ahead costs
    /// about `2 · log2(d)` reads. A list of one block has no directory: its
    /// block is the answer for `from` 0, as its last doc id is not known
    /// without decoding it.
    pub fn first_block_at_or_after(&self, from: usize, target: u32) -> usize {
        let count = self.block_count;
        if from >= count || count < 2 {
            return from.min(count);
        }
        let last = |b: usize| {
            let at = self.dir_start + 4 * b;
            let mut le = [0u8; 4];
            le.copy_from_slice(&self.bytes[at..at + 4]);
            u32::from_le_bytes(le)
        };
        if last(from) >= target {
            return from;
        }
        // Invariant: `last(lo) < target`; `hi` is the next probe.
        let (mut lo, mut step) = (from, 1usize);
        let mut hi = from + 1;
        while hi < count && last(hi) < target {
            lo = hi;
            step *= 2;
            hi = from + step;
        }
        let (mut lo, mut hi) = (lo + 1, hi.min(count));
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if last(mid) < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Block `b`'s range in the doc/freq area, as offsets into the list.
    fn doc_freq_range(&self, b: usize) -> (usize, usize) {
        if self.block_count < 2 {
            return (self.df_start, self.pos_start);
        }
        let column = self.dir_start + 4 * self.block_count;
        let end = |b: usize| self.df_start + self.dir_end(column, b);
        (if b == 0 { self.df_start } else { end(b - 1) }, end(b))
    }

    /// Block `b`'s range in the positions area, as offsets into the list.
    fn positions_range(&self, b: usize) -> (usize, usize) {
        if self.block_count < 2 {
            return (self.pos_start, self.bytes.len());
        }
        let column = self.dir_start + 4 * self.block_count + self.block_count * self.width;
        let end = |b: usize| self.pos_start + self.dir_end(column, b);
        (if b == 0 { self.pos_start } else { end(b - 1) }, end(b))
    }

    /// The `b`th end of the directory column at `column`, which
    /// [`Self::open`] checked lies within the list.
    fn dir_end(&self, column: usize, b: usize) -> usize {
        let column_bytes = &self.bytes[column..column + self.block_count * self.width];
        // At most the list's length, by the checks in `open_directory`.
        read_end(column_bytes, self.width, b) as usize
    }

    /// Decode block `b`'s doc ids and frequencies into the first
    /// [`Self::block_len`] entries of `ids` and `freqs`.
    ///
    /// # Errors
    ///
    /// Returns a corruption error when the block is not one the encoder
    /// writes (see the module docs' Checks).
    ///
    /// # Panics
    ///
    /// Panics if `b` is not below [`Self::block_count`].
    pub fn decode_block(
        &self,
        b: usize,
        ids: &mut [u32; BLOCK_LEN],
        freqs: &mut [u32; BLOCK_LEN],
    ) -> Result<usize> {
        self.decode_doc_freq(b, ids, Some(freqs))
    }

    /// Decode block `b`'s doc ids only into the first
    /// [`Self::block_len`] entries of `ids`, checking the block as
    /// [`Self::decode_block`] does except for its frequencies' values.
    ///
    /// # Errors
    ///
    /// As [`Self::decode_block`].
    ///
    /// # Panics
    ///
    /// Panics if `b` is not below [`Self::block_count`].
    pub fn decode_block_doc_ids(&self, b: usize, ids: &mut [u32; BLOCK_LEN]) -> Result<usize> {
        self.decode_doc_freq(b, ids, None)
    }

    fn decode_doc_freq(
        &self,
        b: usize,
        ids: &mut [u32; BLOCK_LEN],
        freqs: Option<&mut [u32; BLOCK_LEN]>,
    ) -> Result<usize> {
        let len = self.block_len(b);
        let (start, end) = self.doc_freq_range(b);
        let block = &self.bytes[start..end];
        let base = if b == 0 { None } else { self.last_doc(b - 1) };
        if len == BLOCK_LEN {
            let bitpacker = BitPacker4x::new();
            let nb_doc = checked_num_bits(*block.first().unwrap_or(&0))?;
            let doc_bytes = usize::from(nb_doc) * PACKED_BYTES_PER_BIT;
            let freq_at = 1 + doc_bytes;
            let nb_freq = checked_num_bits(*block.get(freq_at).unwrap_or(&0))?;
            let span = freq_at + 1 + usize::from(nb_freq) * PACKED_BYTES_PER_BIT;
            if block.len() < 2 || span != block.len() {
                return Err(corrupted(format_args!(
                    "block {b} spans {} bytes, but its bit widths make {span}",
                    block.len()
                )));
            }
            bitpacker.decompress_sorted(base.unwrap_or(0), &block[1..freq_at], ids, nb_doc);
            if let Some(freqs) = freqs {
                bitpacker.decompress(&block[freq_at + 1..], freqs, nb_freq);
            }
        } else {
            let mut cursor = 0usize;
            let mut prev = base.unwrap_or(0);
            for slot in &mut ids[..len] {
                let delta = varint(block, &mut cursor)?;
                *slot = u64::from(prev)
                    .checked_add(delta)
                    .and_then(|id| u32::try_from(id).ok())
                    .ok_or_else(|| {
                        corrupted(format_args!(
                            "doc id delta {delta} after {prev} exceeds u32::MAX"
                        ))
                    })?;
                prev = *slot;
            }
            match freqs {
                Some(freqs) => {
                    for slot in &mut freqs[..len] {
                        let freq = varint(block, &mut cursor)?;
                        *slot = u32::try_from(freq).map_err(|_| {
                            corrupted(format_args!("frequency {freq} exceeds u32::MAX"))
                        })?;
                    }
                }
                None => {
                    for _ in 0..len {
                        varint(block, &mut cursor)?;
                    }
                }
            }
            if cursor != block.len() {
                return Err(corrupted(format_args!(
                    "block {b} spans {} bytes, but its postings take {cursor}",
                    block.len()
                )));
            }
        }
        self.check_block_doc_ids(b, base, &ids[..len])?;
        Ok(len)
    }

    /// Check that a decoded block's doc ids strictly ascend from the
    /// previous block's last doc id and end at the directory's.
    fn check_block_doc_ids(&self, b: usize, base: Option<u32>, ids: &[u32]) -> Result<()> {
        // A full block is unpacked with wrapping deltas, so a corrupt one
        // can descend, and a tail delta of 0 repeats an id.
        let ascending = ids
            .windows(2)
            .fold(true, |ok, pair| ok & (pair[0] < pair[1]));
        let first = ids[0];
        let last = ids[ids.len() - 1];
        if !ascending || base.is_some_and(|base| first <= base) {
            return Err(corrupted(format_args!(
                "block {b}'s doc ids do not strictly ascend from {}",
                base.map_or_else(|| "the list's start".to_string(), |base| base.to_string())
            )));
        }
        if let Some(expected) = self.last_doc(b)
            && last != expected
        {
            return Err(corrupted(format_args!(
                "block {b} ends at doc id {last}, but the directory says {expected}"
            )));
        }
        if let Some(expected) = self.single_last
            && last != expected
        {
            return Err(corrupted(format_args!(
                "block-max entry 0 ends at doc id {expected}, but block 0 of the list ends at \
                 {last}"
            )));
        }
        // Strictly ascending, so the first block's first id and the last
        // block's last id bound the rest.
        if b == 0 && first < self.min_doc {
            return Err(corrupted(format_args!(
                "doc id {first} is below the segment's min_doc_id {}",
                self.min_doc
            )));
        }
        if last > self.max_doc {
            return Err(corrupted(format_args!(
                "doc id {last} is above the segment's max_doc_id {}",
                self.max_doc
            )));
        }
        Ok(())
    }

    /// Start reading the positions of block `b`, whose postings
    /// [`Self::read_positions`] then reads one at a time.
    ///
    /// It checks that the block holds as many positions as its frequencies
    /// say, whichever of them are read.
    ///
    /// # Arguments
    ///
    /// * `b` - The block.
    /// * `freqs` - The block's frequencies, as [`Self::decode_block`]
    ///   decodes them: one per posting of the block.
    ///
    /// # Errors
    ///
    /// Returns a corruption error when the positions are not as many as the
    /// frequencies say, or the presence bitmap marks a posting past the
    /// block's.
    ///
    /// # Panics
    ///
    /// Panics if `b` is not below [`Self::block_count`], or if `freqs` is
    /// not as long as the block.
    pub fn start_positions(&self, b: usize, freqs: &[u32]) -> Result<PositionsCursor> {
        let len = self.block_len(b);
        assert_eq!(freqs.len(), len, "frequencies of block {b}");
        if !self.has_positions() {
            return Ok(PositionsCursor::default());
        }
        let (start, end) = self.positions_range(b);
        let block = &self.bytes[start..end];
        let (bitmap, positions, count) = if self.flags & FLAG_MIXED_POSITIONS != 0 {
            let (bitmap, positions) = block.split_at_checked(len.div_ceil(8)).ok_or_else(|| {
                corrupted(format_args!(
                    "block {b}'s positions end before their presence bitmap"
                ))
            })?;
            let padding = if len.is_multiple_of(8) {
                0
            } else {
                bitmap[len / 8] >> (len % 8)
            };
            if padding != 0 {
                return Err(corrupted(format_args!(
                    "block {b}'s presence bitmap marks postings past its {len}"
                )));
            }
            (bitmap, positions, positions_of(freqs, Some((bitmap, 0))))
        } else {
            (&block[..0], block, positions_of(freqs, None))
        };
        let ends = varint_ends(positions);
        if ends != count || positions.last().is_some_and(|&byte| byte >= 0x80) {
            return Err(corrupted(format_args!(
                "block {b}'s frequencies make {count} positions, but its {} bytes of them hold \
                 {ends}",
                positions.len()
            )));
        }
        Ok(PositionsCursor {
            bitmap: start,
            first: start + bitmap.len(),
            end,
            i: 0,
            at: start + bitmap.len(),
        })
    }

    /// Append the positions of posting `i` of a block to `out`, in ascending
    /// order.
    ///
    /// The positions of the postings before it are passed over without
    /// decoding them. `cursor` is left behind posting `i`, so that reading a
    /// block's postings in turn passes over each only once.
    ///
    /// # Arguments
    ///
    /// * `freqs` - The block's frequencies, as for [`Self::start_positions`].
    /// * `i` - The posting's index in its block.
    /// * `cursor` - What [`Self::start_positions`] returned for the block.
    /// * `out` - Where to append them.
    ///
    /// # Returns
    ///
    /// Whether the posting carries positions.
    ///
    /// # Errors
    ///
    /// Returns a corruption error when one of the positions exceeds
    /// `u32::MAX`. What was appended to `out` before is unspecified then.
    ///
    /// # Panics
    ///
    /// Panics if `i` is not a posting of the block.
    pub fn read_positions<T: From<u32>>(
        &self,
        freqs: &[u32],
        i: usize,
        cursor: &mut PositionsCursor,
        out: &mut Vec<T>,
    ) -> Result<bool> {
        let freq = freqs[i];
        if cursor.end == 0 {
            // The list has no positions.
            return Ok(false);
        }
        let bitmap = &self.bytes[cursor.bitmap..cursor.first];
        let mixed = !bitmap.is_empty();
        if mixed && !is_present(bitmap, i) {
            return Ok(false);
        }
        let block = &self.bytes[..cursor.end];
        if i < cursor.i {
            (cursor.i, cursor.at) = (0, cursor.first);
        }
        let between = positions_of(&freqs[cursor.i..i], mixed.then_some((bitmap, cursor.i)));
        let mut at = cursor.at;
        skip_varints(block, &mut at, between)?;
        out.reserve(freq as usize);
        let mut prev = 0u32;
        for _ in 0..freq {
            let delta = varint(block, &mut at)?;
            prev = u32::try_from(delta)
                .ok()
                .and_then(|delta| prev.checked_add(delta))
                .ok_or_else(|| {
                    corrupted(format_args!(
                        "position delta {delta} after {prev} exceeds u32::MAX"
                    ))
                })?;
            out.push(T::from(prev));
        }
        (cursor.i, cursor.at) = (i + 1, at);
        Ok(true)
    }

    /// Decode the whole list, checking every block.
    ///
    /// `weights` comes back empty, which means every weight is 1.0, and
    /// `doc_frequency` is the posting count.
    ///
    /// # Errors
    ///
    /// Returns a corruption error when a block is corrupt or the term is
    /// not UTF-8.
    pub fn decode_all(&self) -> Result<DecodedPostingList> {
        let term = String::from_utf8(self.term_bytes().to_vec())
            .map_err(|_| corrupted("the term is not UTF-8"))?;
        let mut doc_ids = Vec::with_capacity(self.len);
        let mut frequencies = Vec::with_capacity(self.len);
        let mut positions = self.has_positions().then(|| Vec::with_capacity(self.len));
        let mut ids = [0u32; BLOCK_LEN];
        let mut freqs = [0u32; BLOCK_LEN];
        for b in 0..self.block_count {
            let len = self.decode_block(b, &mut ids, &mut freqs)?;
            doc_ids.extend_from_slice(&ids[..len]);
            frequencies.extend_from_slice(&freqs[..len]);
            if let Some(positions) = positions.as_mut() {
                let mut cursor = self.start_positions(b, &freqs[..len])?;
                for i in 0..len {
                    let mut own = Vec::new();
                    let present = self.read_positions(&freqs[..len], i, &mut cursor, &mut own)?;
                    positions.push(present.then_some(own));
                }
            }
        }
        Ok(DecodedPostingList {
            term,
            doc_ids,
            frequencies,
            weights: Vec::new(),
            positions,
            total_frequency: self.total_frequency,
            doc_frequency: self.len as u64,
        })
    }
}

/// The `b`th little-endian end of `width` bytes in `column`.
fn read_end(column: &[u8], width: usize, b: usize) -> u64 {
    let at = b * width;
    let mut le = [0u8; 8];
    le[..width].copy_from_slice(&column[at..at + width]);
    u64::from_le_bytes(le)
}

/// Where a reader of a block's positions is, between two calls of
/// [`PostingBlocks::read_positions`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PositionsCursor {
    /// Where the block's presence bitmap starts in the list; it ends at
    /// `first`, so it is empty when every posting carries positions.
    bitmap: usize,
    /// Where the first posting's positions start in the list.
    first: usize,
    /// Where the block's positions end in the list; 0 for a list without
    /// positions.
    end: usize,
    /// The posting whose positions start at `at`, or would if it had any.
    i: usize,
    /// Where the next positions to read start in the list.
    at: usize,
}

/// Whether a presence bitmap marks posting `i` of its block.
fn is_present(bitmap: &[u8], i: usize) -> bool {
    bitmap[i / 8] & (1 << (i % 8)) != 0
}

/// How many positions the postings of the frequencies `freqs` carry together.
/// Where only some carry any, `present` is the block's presence bitmap and
/// the index in the block of the first of them.
fn positions_of(freqs: &[u32], present: Option<(&[u8], usize)>) -> u64 {
    match present {
        None => freqs.iter().map(|&freq| u64::from(freq)).sum(),
        Some((bitmap, first)) => freqs
            .iter()
            .enumerate()
            .filter(|&(i, _)| is_present(bitmap, first + i))
            .map(|(_, &freq)| u64::from(freq))
            .sum(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexical::index::inverted::core::posting::Posting;

    /// How the postings of a test list carry positions.
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Positions {
        None,
        All,
        /// Every third posting has none.
        Mixed,
    }

    /// A deterministic xorshift generator.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// A list of `n` postings with random gaps, frequencies and positions.
    fn random_list(n: usize, positions: Positions, rng: &mut Rng) -> PostingList {
        let mut list = PostingList::new(format!("body:t{n}"));
        let mut doc = rng.below(3);
        for i in 0..n {
            // Mostly small gaps, sometimes a large one, so that block
            // widths vary.
            doc += 1 + if rng.below(16) == 0 {
                rng.below(100_000)
            } else {
                rng.below(5)
            };
            let max_freq = if rng.below(8) == 0 { 300 } else { 4 };
            let freq = 1 + rng.below(max_freq) as u32;
            let posting = match positions {
                Positions::Mixed if i % 3 == 2 => Posting::with_frequency(doc, freq),
                Positions::None => Posting::with_frequency(doc, freq),
                _ => {
                    let mut at = rng.below(10) as u32;
                    let mut p = Vec::with_capacity(freq as usize);
                    for _ in 0..freq {
                        p.push(at);
                        at += rng.below(20) as u32;
                    }
                    Posting::with_positions(doc, p)
                }
            };
            list.add_posting(posting);
        }
        list
    }

    fn encode(list: &PostingList) -> Bytes {
        let mut out = Vec::new();
        list.encode_v5(&mut out, &mut EncodeScratch::default())
            .unwrap();
        Bytes::from(out)
    }

    /// Assert that `decoded` holds exactly `list`'s postings.
    fn assert_same(list: &PostingList, decoded: &DecodedPostingList, label: &str) {
        assert_eq!(decoded.term, list.term, "{label}");
        assert_eq!(decoded.total_frequency, list.total_frequency, "{label}");
        assert_eq!(decoded.doc_frequency, list.doc_frequency, "{label}");
        assert!(decoded.weights.is_empty(), "{label}");
        let ids: Vec<u32> = list.postings.iter().map(|p| p.doc_id as u32).collect();
        let freqs: Vec<u32> = list.postings.iter().map(|p| p.frequency).collect();
        assert_eq!(decoded.doc_ids, ids, "{label}");
        assert_eq!(decoded.frequencies, freqs, "{label}");
        let any = list.postings.iter().any(|p| p.positions.is_some());
        match &decoded.positions {
            None => assert!(!any, "{label}: positions lost"),
            Some(positions) => {
                let expected: Vec<Option<Vec<u32>>> =
                    list.postings.iter().map(|p| p.positions.clone()).collect();
                assert_eq!(positions, &expected, "{label}");
            }
        }
    }

    const SIZES: [usize; 10] = [0, 1, 127, 128, 129, 255, 256, 257, 300, 5000];

    #[test]
    fn every_size_round_trips() {
        let mut rng = Rng(589);
        for n in SIZES {
            for positions in [Positions::None, Positions::All, Positions::Mixed] {
                let list = random_list(n, positions, &mut rng);
                let blocks = PostingBlocks::open(encode(&list), n as u64).unwrap();
                let label = format!("n={n} {positions:?}");
                assert_eq!(blocks.len(), n, "{label}");
                assert_eq!(blocks.block_count(), n.div_ceil(BLOCK_LEN), "{label}");
                assert_eq!(blocks.term_bytes(), list.term.as_bytes(), "{label}");
                assert_eq!(
                    blocks.has_positions(),
                    positions != Positions::None && n > 0,
                    "{label}"
                );
                assert_same(&list, &blocks.decode_all().unwrap(), &label);
            }
        }
    }

    #[test]
    fn wide_offsets_round_trip() {
        let mut rng = Rng(7);
        for positions in [Positions::None, Positions::Mixed] {
            let list = random_list(1000, positions, &mut rng);
            let mut narrow = Vec::new();
            list.encode_v5(&mut narrow, &mut EncodeScratch::default())
                .unwrap();
            let mut wide = Vec::new();
            list.encode_v5_with(&mut wide, &mut EncodeScratch::default(), true)
                .unwrap();
            let columns = if positions == Positions::None { 1 } else { 2 };
            assert_eq!(
                wide.len() - narrow.len(),
                4 * columns * 1000usize.div_ceil(BLOCK_LEN)
            );
            let blocks = PostingBlocks::open(Bytes::from(wide), 1000).unwrap();
            assert_same(
                &list,
                &blocks.decode_all().unwrap(),
                &format!("{positions:?}"),
            );
        }
    }

    /// Each block decodes alone, in any order, to the postings it holds,
    /// and the directory gives each block's last doc id.
    #[test]
    fn blocks_decode_alone_in_any_order() {
        let mut rng = Rng(11);
        let list = random_list(1000, Positions::Mixed, &mut rng);
        let blocks = PostingBlocks::open(encode(&list), 1000).unwrap();
        let mut ids = [0u32; BLOCK_LEN];
        let mut freqs = [0u32; BLOCK_LEN];
        let mut doc_ids_only = [0u32; BLOCK_LEN];
        for b in (0..blocks.block_count()).rev() {
            let chunk = &list.postings[b * BLOCK_LEN..(b * BLOCK_LEN + BLOCK_LEN).min(1000)];
            let len = blocks.decode_block(b, &mut ids, &mut freqs).unwrap();
            assert_eq!(len, chunk.len());
            assert_eq!(
                blocks.decode_block_doc_ids(b, &mut doc_ids_only).unwrap(),
                len
            );
            assert_eq!(doc_ids_only[..len], ids[..len]);
            assert_eq!(
                blocks.last_doc(b),
                Some(chunk[len - 1].doc_id as u32),
                "block {b}"
            );
            let mut cursor = blocks.start_positions(b, &freqs[..len]).unwrap();
            for (i, posting) in chunk.iter().enumerate() {
                assert_eq!(ids[i], posting.doc_id as u32);
                assert_eq!(freqs[i], posting.frequency);
                assert_eq!(
                    positions_at(&blocks, &freqs[..len], i, &mut cursor),
                    posting.positions,
                    "{b}/{i}"
                );
            }
        }
    }

    /// The positions of posting `i` of the block `cursor` is in.
    fn positions_at(
        blocks: &PostingBlocks,
        freqs: &[u32],
        i: usize,
        cursor: &mut PositionsCursor,
    ) -> Option<Vec<u32>> {
        let mut out = vec![7];
        let present = blocks.read_positions(freqs, i, cursor, &mut out).unwrap();
        assert_eq!(out.remove(0), 7, "appended to what was there");
        assert!(present || out.is_empty());
        present.then_some(out)
    }

    /// A posting's positions do not depend on which postings of its block
    /// were read before: none, some of those before it, itself, or ones past
    /// it. Positions of one byte, of several, and a mix of them.
    #[test]
    fn positions_are_read_in_any_order() {
        let mut rng = Rng(2116);
        for (kind, largest_step) in [
            (Positions::All, 100),
            (Positions::All, 100_000),
            (Positions::Mixed, 300),
        ] {
            for n in [1, 5, 127, 128, 200] {
                let mut list = PostingList::new("body:t".to_string());
                for doc in 0..n {
                    let most = if rng.below(8) == 0 { 60 } else { 3 };
                    let freq = 1 + rng.below(most);
                    let mut at = 0;
                    let positions = (0..freq).map(|_| {
                        at += rng.below(largest_step) as u32;
                        at
                    });
                    let positions = positions.collect();
                    list.add_posting(if kind == Positions::Mixed && doc % 3 == 0 {
                        Posting::with_frequency(doc, freq as u32)
                    } else {
                        Posting::with_positions(doc, positions)
                    });
                }
                let blocks = PostingBlocks::open(encode(&list), n).unwrap();
                let mut ids = [0u32; BLOCK_LEN];
                let mut freqs = [0u32; BLOCK_LEN];
                for b in 0..blocks.block_count() {
                    let len = blocks.decode_block(b, &mut ids, &mut freqs).unwrap();
                    let freqs = &freqs[..len];
                    let expected = &list.postings[b * BLOCK_LEN..][..len];
                    let mut cursor = blocks.start_positions(b, freqs).unwrap();
                    for _ in 0..4 * len {
                        let i = rng.below(len as u64) as usize;
                        for _ in 0..1 + rng.below(2) {
                            assert_eq!(
                                positions_at(&blocks, freqs, i, &mut cursor),
                                expected[i].positions,
                                "{kind:?}, {largest_step}, n={n}, {b}/{i}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Varints are passed over and counted by their last bytes, wherever
    /// they fall in the words of eight bytes.
    #[test]
    fn varints_are_skipped_and_counted() {
        let mut rng = Rng(9);
        for _ in 0..200 {
            let mut bytes = Vec::new();
            let mut starts = vec![0];
            for _ in 0..rng.below(700) {
                let bits = 1 + rng.below(33);
                write_varint(&mut bytes, rng.below(1 << bits));
                starts.push(bytes.len());
            }
            let count = starts.len() - 1;
            assert_eq!(varint_ends(&bytes), count as u64);
            let from = rng.below(starts.len() as u64) as usize;
            for n in 0..=count - from {
                let mut cursor = starts[from];
                skip_varints(&bytes, &mut cursor, n as u64).unwrap();
                assert_eq!(cursor, starts[from + n]);
            }
            let mut cursor = starts[from];
            let past = (count - from) as u64 + 1;
            assert_corrupted(skip_varints(&bytes, &mut cursor, past), "end before");
        }
        for n in [254, 255, 256, 257, 1000] {
            assert_eq!(varint_ends(&vec![0; n]), n as u64);
        }
    }

    /// Random lists of random lengths, with and without positions, decode
    /// to exactly the postings they were encoded from.
    #[test]
    fn random_lists_round_trip() {
        let mut rng = Rng(4);
        for round in 0..40 {
            let n = rng.below(1500) as usize;
            let positions = [Positions::None, Positions::All, Positions::Mixed][round % 3];
            let list = random_list(n, positions, &mut rng);
            let decoded = PostingBlocks::open(encode(&list), n as u64)
                .unwrap()
                .decode_all()
                .unwrap();
            assert_same(&list, &decoded, &format!("round {round}, n={n}"));
        }
    }

    /// Positions are stored sorted, with repeats kept, and a posting with
    /// no positions in a mixed list stays without them.
    #[test]
    fn positions_are_stored_sorted() {
        let mut list = PostingList::new("body:p".to_string());
        list.add_posting(Posting::with_positions(
            3,
            vec![9, 2, 2, u32::MAX, u32::MAX],
        ));
        list.add_posting(Posting::with_frequency(5, 2));
        list.add_posting(Posting::with_positions(8, vec![]));
        let decoded = PostingBlocks::open(encode(&list), 10)
            .unwrap()
            .decode_all()
            .unwrap();
        assert_eq!(
            decoded.positions,
            Some(vec![
                Some(vec![2, 2, 9, u32::MAX, u32::MAX]),
                None,
                Some(vec![]),
            ])
        );
    }

    #[test]
    fn lists_a_segment_does_not_hold_are_refused() {
        let encode = |list: &PostingList| {
            let mut out = Vec::new();
            let result = list.encode_v5(&mut out, &mut EncodeScratch::default());
            assert!(out.is_empty(), "{}: wrote {} bytes", list.term, out.len());
            match result {
                Err(LaurusError::Index(msg)) => msg,
                other => panic!("{}: {other:?}", list.term),
            }
        };
        let mut weighted = PostingList::new("body:weighted".to_string());
        weighted.add_posting(Posting::new(1).with_weight(0.5));
        assert!(encode(&weighted).contains("weight 0.5"));

        let mut wide = PostingList::new("body:wide".to_string());
        wide.add_posting(Posting::new(u64::from(u32::MAX) + 1));
        assert!(encode(&wide).contains("exceeds u32::MAX"));

        let mut descending = PostingList::new("body:descending".to_string());
        descending.add_posting(Posting::new(1));
        descending.add_posting(Posting::new(2));
        descending.postings.swap(0, 1);
        assert!(encode(&descending).contains("strictly ascend"));

        let mut miscounted = PostingList::new("body:miscounted".to_string());
        miscounted.add_posting(Posting::with_positions(1, vec![0, 1]));
        miscounted.postings[0].frequency = 3;
        miscounted.total_frequency = 3;
        assert!(encode(&miscounted).contains("2 positions but a frequency of 3"));

        let mut doc_frequency = PostingList::new("body:df".to_string());
        doc_frequency.add_posting(Posting::new(1));
        doc_frequency.doc_frequency = 2;
        assert!(encode(&doc_frequency).contains("doc frequency is 2"));

        let mut total = PostingList::new("body:total".to_string());
        total.add_posting(Posting::new(1));
        total.total_frequency = 5;
        assert!(encode(&total).contains("total frequency is 5"));
    }

    /// A corruption error mentioning `label`.
    fn assert_corrupted<T: std::fmt::Debug>(result: Result<T>, label: &str) {
        match result {
            Err(LaurusError::Index(msg)) => {
                assert!(msg.contains("corrupted") && msg.contains(label), "{msg}");
            }
            other => panic!("expected a corruption error mentioning {label:?}, got {other:?}"),
        }
    }

    /// A list of 300 postings with positions: two full blocks and a tail
    /// of 44, its encoding, and the list opened over it.
    fn three_blocks() -> (PostingList, Vec<u8>, PostingBlocks) {
        let mut rng = Rng(300);
        let list = random_list(300, Positions::Mixed, &mut rng);
        let bytes = encode(&list).to_vec();
        let opened = PostingBlocks::open(Bytes::from(bytes.clone()), 300).unwrap();
        assert_eq!(opened.block_count(), 3);
        assert!(opened.has_positions());
        (list, bytes, opened)
    }

    /// Decode every block of `bytes`, as `decode_all` does.
    fn decode(bytes: Vec<u8>) -> Result<DecodedPostingList> {
        PostingBlocks::open(Bytes::from(bytes), 300)?.decode_all()
    }

    #[test]
    fn a_corrupt_header_is_rejected_at_open() {
        let (_, bytes, opened) = three_blocks();
        let flags_at = opened.dir_start - 1;
        assert_corrupted(
            PostingBlocks::open(Bytes::from(bytes.clone()), 299),
            "holds only 299",
        );

        let mut unknown = bytes.clone();
        unknown[flags_at] |= 1 << 5;
        assert_corrupted(
            PostingBlocks::open(Bytes::from(unknown), 300),
            "unknown flags",
        );

        let mut mixed_only = bytes.clone();
        mixed_only[flags_at] = FLAG_MIXED_POSITIONS;
        assert_corrupted(PostingBlocks::open(Bytes::from(mixed_only), 300), "mixed");

        let mut truncated = bytes.clone();
        truncated.pop();
        assert_corrupted(
            PostingBlocks::open(Bytes::from(truncated), 300),
            "bytes follow it",
        );

        let mut longer = bytes.clone();
        longer.push(0);
        assert_corrupted(
            PostingBlocks::open(Bytes::from(longer), 300),
            "bytes follow it",
        );

        // A count the bytes cannot hold is refused before it sizes anything.
        let mut huge = Vec::new();
        write_varint(&mut huge, 1);
        huge.push(b't');
        write_varint(&mut huge, 1);
        write_varint(&mut huge, u64::MAX);
        huge.push(0);
        assert_corrupted(
            PostingBlocks::open(Bytes::from(huge), u64::MAX),
            "bytes are left",
        );
    }

    #[test]
    fn a_corrupt_directory_is_rejected_at_open() {
        let (_, bytes, opened) = three_blocks();
        let dir_start = opened.dir_start;
        let last_doc = |b: usize| dir_start + 4 * b;
        let mut descending = bytes.clone();
        descending.copy_within(last_doc(1)..last_doc(1) + 4, last_doc(0));
        assert_corrupted(
            PostingBlocks::open(Bytes::from(descending), 300),
            "last doc ids",
        );

        let df_end = |b: usize| dir_start + 4 * 3 + 4 * b;
        let mut shrinking = bytes.clone();
        shrinking.copy_within(df_end(0)..df_end(0) + 4, df_end(1));
        assert_corrupted(
            PostingBlocks::open(Bytes::from(shrinking), 300),
            "doc/freq ends",
        );

        let pos_end = |b: usize| dir_start + 4 * 6 + 4 * b;
        let mut shrinking = bytes.clone();
        shrinking[pos_end(0)..pos_end(0) + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_corrupted(
            PostingBlocks::open(Bytes::from(shrinking), 300),
            "positions ends",
        );
    }

    /// A list whose doc/freq block `b` is replaced by `block`, with the
    /// directory's ends moved to fit.
    fn with_block(list: &PostingList, b: usize, block: &[u8]) -> Vec<u8> {
        let bytes = encode(list).to_vec();
        let opened = PostingBlocks::open(Bytes::from(bytes.clone()), 300).unwrap();
        let (start, end) = opened.doc_freq_range(b);
        let shift = block.len() as i64 - (end - start) as i64;
        let mut out = bytes[..start].to_vec();
        out.extend_from_slice(block);
        out.extend_from_slice(&bytes[end..]);
        let df_end = opened.dir_start + 4 * 3;
        for e in b..3 {
            let at = df_end + 4 * e;
            let old = u32::from_le_bytes(out[at..at + 4].try_into().unwrap());
            out[at..at + 4].copy_from_slice(&((i64::from(old) + shift) as u32).to_le_bytes());
        }
        out
    }

    #[test]
    fn a_corrupt_block_is_rejected_when_decoded() {
        let (list, bytes, opened) = three_blocks();
        let (start, end) = opened.doc_freq_range(1);
        let block = bytes[start..end].to_vec();

        let mut wide = block.clone();
        wide[0] = 33;
        assert_corrupted(decode(with_block(&list, 1, &wide)), "33 bits");

        // One more byte than its widths make.
        let mut long = block.clone();
        long.push(0);
        assert_corrupted(decode(with_block(&list, 1, &long)), "bit widths make");

        // All-zero deltas repeat the base.
        let mut flat = block.clone();
        let nb = usize::from(flat[0]);
        flat[1..1 + 16 * nb].fill(0);
        assert_corrupted(decode(with_block(&list, 1, &flat)), "strictly ascend");

        // The directory's last doc id of block 1 no longer matches.
        let mut moved = bytes.clone();
        let at = opened.dir_start + 4;
        let last = u32::from_le_bytes(moved[at..at + 4].try_into().unwrap());
        moved[at..at + 4].copy_from_slice(&(last + 1).to_le_bytes());
        // Still below block 2's, so the directory itself is fine.
        let opened = PostingBlocks::open(Bytes::from(moved), 300).unwrap();
        let mut ids = [0u32; BLOCK_LEN];
        let mut freqs = [0u32; BLOCK_LEN];
        assert!(opened.decode_block(0, &mut ids, &mut freqs).is_ok());
        assert_corrupted(
            opened.decode_block(1, &mut ids, &mut freqs),
            "the directory says",
        );
    }

    #[test]
    fn a_corrupt_tail_is_rejected_when_decoded() {
        let (list, bytes, opened) = three_blocks();
        let (start, end) = opened.doc_freq_range(2);
        let tail = bytes[start..end].to_vec();
        // The first doc-id delta's varint.
        let mut first = 0;
        read_varint(&tail, &mut first, "test").unwrap();

        let mut overflow = Vec::new();
        write_varint(&mut overflow, u64::from(u32::MAX));
        overflow.extend_from_slice(&tail[first..]);
        assert_corrupted(decode(with_block(&list, 2, &overflow)), "exceeds u32::MAX");

        let mut long = tail.clone();
        long.push(1);
        assert_corrupted(decode(with_block(&list, 2, &long)), "postings take");

        let mut short = tail.clone();
        short.pop();
        assert_corrupted(decode(with_block(&list, 2, &short)), "posting list");

        // A first delta of 0 repeats block 1's last doc id.
        let mut repeat = vec![0];
        repeat.extend_from_slice(&tail[first..]);
        assert_corrupted(decode(with_block(&list, 2, &repeat)), "strictly ascend");

        // A second delta of 0 repeats the block's first doc id, which is
        // above the base.
        let mut second = first;
        read_varint(&tail, &mut second, "test").unwrap();
        let mut repeat_inside = tail[..first].to_vec();
        repeat_inside.push(0);
        repeat_inside.extend_from_slice(&tail[second..]);
        assert_corrupted(
            decode(with_block(&list, 2, &repeat_inside)),
            "strictly ascend",
        );

        // A frequency past `u32::MAX`, in place of the first frequency,
        // which follows the block's 44 doc-id deltas.
        let mut freqs_at = 0;
        for _ in 0..44 {
            read_varint(&tail, &mut freqs_at, "test").unwrap();
        }
        let mut after = freqs_at;
        read_varint(&tail, &mut after, "test").unwrap();
        let mut huge_freq = tail[..freqs_at].to_vec();
        write_varint(&mut huge_freq, u64::from(u32::MAX) + 1);
        huge_freq.extend_from_slice(&tail[after..]);
        assert_corrupted(
            decode(with_block(&list, 2, &huge_freq)),
            "frequency 4294967296",
        );
    }

    #[test]
    fn corrupt_positions_are_rejected_when_decoded() {
        let (list, bytes, opened) = three_blocks();

        // Block 2's tail of 44 postings has a partial last bitmap byte,
        // whose padding bits must be 0.
        let (tail_start, _) = opened.positions_range(2);
        let mut padding = bytes.clone();
        padding[tail_start + 5] |= 1 << 7;
        assert_corrupted(decode(padding), "past its 44");

        let mut ids = [0u32; BLOCK_LEN];
        let mut freqs = [0u32; BLOCK_LEN];
        let len = opened.decode_block(0, &mut ids, &mut freqs).unwrap();
        let start = |freqs: &[u32]| opened.start_positions(0, freqs);
        assert!(start(&freqs[..len]).is_ok());

        // Frequencies of a posting that has positions which make more of
        // them than the bytes hold, by many and by one, and one fewer.
        let i = (0..len)
            .find(|&i| list.postings[i].positions.is_some() && freqs[i] > 0)
            .unwrap();
        for wrong in [u32::MAX, freqs[i] + 1, freqs[i] - 1] {
            let mut freqs = freqs;
            freqs[i] = wrong;
            assert_corrupted(start(&freqs[..len]), "positions, but its");
        }

        // The last position of the block goes on past it.
        let (_, end) = opened.positions_range(0);
        let mut open_end = bytes.clone();
        open_end[end - 1] |= 0x80;
        assert_corrupted(decode(open_end), "positions, but its");

        // As many positions as there should be, and the start of another.
        let mut one_block = PostingList::new("body:t100".to_string());
        for posting in &list.postings[..100] {
            one_block.add_posting(posting.clone());
        }
        let mut one_block = encode(&one_block).to_vec();
        assert!(
            PostingBlocks::open(Bytes::from(one_block.clone()), 100)
                .unwrap()
                .decode_all()
                .is_ok()
        );
        one_block.push(0x80);
        let one_block = PostingBlocks::open(Bytes::from(one_block), 100).unwrap();
        assert_corrupted(one_block.decode_all(), "positions, but its");

        // A position delta past `u32::MAX`: the first posting with
        // positions gets a five-byte varint in place of its first delta, and
        // the positions ends move to fit.
        let (start, _) = opened.positions_range(0);
        let first = start + BLOCK_LEN / 8;
        let mut cursor = first;
        read_varint(&bytes, &mut cursor, "test").unwrap();
        let mut overflow = bytes[..first].to_vec();
        write_varint(&mut overflow, u64::from(u32::MAX) + 1);
        let grown = overflow.len() - first - (cursor - first);
        overflow.extend_from_slice(&bytes[cursor..]);
        let pos_end = opened.dir_start + 4 * 3 + 4 * 3;
        for b in 0..3 {
            let at = pos_end + 4 * b;
            let old = u32::from_le_bytes(overflow[at..at + 4].try_into().unwrap());
            overflow[at..at + 4].copy_from_slice(&(old + grown as u32).to_le_bytes());
        }
        assert_corrupted(decode(overflow.clone()), "exceeds u32::MAX");
        // Only a read of that posting finds it.
        let opened = PostingBlocks::open(Bytes::from(overflow), 300).unwrap();
        let freqs = &freqs[..len];
        let mut cursor = opened.start_positions(0, freqs).unwrap();
        let first = (0..len)
            .find(|&i| list.postings[i].positions.is_some())
            .unwrap();
        for (i, posting) in list.postings[..len].iter().enumerate().skip(first + 1) {
            assert_eq!(
                positions_at(&opened, freqs, i, &mut cursor),
                posting.positions
            );
        }
        assert_corrupted(
            opened.read_positions(freqs, first, &mut cursor, &mut Vec::<u32>::new()),
            "exceeds u32::MAX",
        );
    }

    #[test]
    fn a_corrupt_single_block_is_rejected() {
        let mut rng = Rng(5);
        for n in [5usize, 128] {
            let list = random_list(n, Positions::None, &mut rng);
            let mut bytes = encode(&list).to_vec();
            bytes.push(0);
            assert_corrupted(
                PostingBlocks::open(Bytes::from(bytes.clone()), n as u64),
                "after its block",
            );
            bytes.truncate(bytes.len() - 2);
            assert!(
                PostingBlocks::open(Bytes::from(bytes), n as u64).is_err(),
                "n={n}"
            );
        }
    }

    #[test]
    fn an_empty_list_round_trips_and_rejects_trailing_bytes() {
        let list = PostingList::new("body:none".to_string());
        let mut bytes = encode(&list).to_vec();
        let blocks = PostingBlocks::open(Bytes::from(bytes.clone()), 0).unwrap();
        assert!(blocks.is_empty());
        assert_eq!(blocks.block_count(), 0);
        bytes.push(0);
        assert_corrupted(PostingBlocks::open(Bytes::from(bytes), 0), "trailing bytes");
    }

    /// `first_block_at_or_after` finds what a scan of the directory finds,
    /// from every block, for targets on, between and past the blocks' last
    /// doc ids.
    #[test]
    fn first_block_at_or_after_finds_what_a_scan_finds() {
        let mut rng = Rng(21);
        for n in [1usize, 127, 128, 129, 1000, 5000] {
            let list = random_list(n, Positions::None, &mut rng);
            let blocks = PostingBlocks::open(encode(&list), n as u64).unwrap();
            let count = blocks.block_count();
            let lasts: Vec<u32> = (0..count)
                .map(|b| {
                    let end = ((b + 1) * BLOCK_LEN).min(n);
                    list.postings[end - 1].doc_id as u32
                })
                .collect();
            let mut targets = vec![0, u32::MAX];
            for &last in &lasts {
                targets.extend([last.saturating_sub(1), last, last + 1]);
            }
            for from in 0..=count {
                for &target in &targets {
                    let expected = if count < 2 {
                        from.min(count)
                    } else {
                        (from..count).find(|&b| lasts[b] >= target).unwrap_or(count)
                    };
                    assert_eq!(
                        blocks.first_block_at_or_after(from, target),
                        expected,
                        "n={n} from={from} target={target}"
                    );
                }
            }
        }
    }

    /// The last doc id of each 128-posting block of `list`.
    fn block_lasts(list: &PostingList) -> Vec<u64> {
        list.postings
            .chunks(BLOCK_LEN)
            .map(|block| block[block.len() - 1].doc_id)
            .collect()
    }

    /// Decode every block of `blocks`.
    fn decode_every_block(blocks: &PostingBlocks) -> Result<()> {
        let mut ids = [0u32; BLOCK_LEN];
        let mut freqs = [0u32; BLOCK_LEN];
        for b in 0..blocks.block_count() {
            blocks.decode_block(b, &mut ids, &mut freqs)?;
        }
        Ok(())
    }

    /// `check_against` refuses, at once from the directory, a list whose
    /// blocks end other than where the dictionary's block-max entries do or
    /// whose last doc ids fall outside the segment; and keeps what the
    /// directory cannot tell to check as blocks are decoded: a one-block
    /// list's last doc id, and the first block's first doc id.
    #[test]
    fn check_against_refuses_a_list_its_entry_and_segment_do_not_describe() {
        let mut rng = Rng(77);
        let list = random_list(300, Positions::None, &mut rng);
        let lasts = block_lasts(&list);
        let first = list.postings[0].doc_id;
        let last = *lasts.last().unwrap();
        let open = || PostingBlocks::open(encode(&list), 300).unwrap();

        // As written: passes, and every block decodes.
        let checked = open().check_against(first, last, &lasts).unwrap();
        decode_every_block(&checked).unwrap();
        // No entries: the scorer does without, and nothing is compared.
        open().check_against(first, last, &[]).unwrap();

        assert_corrupted(
            open().check_against(first, last, &lasts[..2]),
            "2 block-max entries for 300 postings, not 3",
        );
        let mut early = lasts.clone();
        early[1] -= 1;
        assert_corrupted(
            open().check_against(first, last, &early),
            "block-max entry 1 ends at doc id",
        );
        assert_corrupted(
            open().check_against(first, last - 1, &lasts),
            "is above the segment's max_doc_id",
        );
        assert_corrupted(
            open().check_against(lasts[0] + 1, last, &lasts),
            "is below the segment's min_doc_id",
        );
        // A min between the first doc id and block 0's last: only decoding
        // block 0 tells.
        let checked = open().check_against(first + 1, last, &lasts).unwrap();
        assert_corrupted(
            decode_every_block(&checked),
            &format!(
                "doc id {first} is below the segment's min_doc_id {}",
                first + 1
            ),
        );

        // One block: no directory, so its last doc id is checked when it is
        // decoded, against the entry and the segment.
        let short = random_list(5, Positions::None, &mut rng);
        let short_last = short.postings[4].doc_id;
        let short_first = short.postings[0].doc_id;
        let open = || PostingBlocks::open(encode(&short), 5).unwrap();
        decode_every_block(
            &open()
                .check_against(short_first, short_last, &[short_last])
                .unwrap(),
        )
        .unwrap();
        let checked = open()
            .check_against(short_first, short_last, &[short_last - 1])
            .unwrap();
        assert_corrupted(
            decode_every_block(&checked),
            &format!(
                "block-max entry 0 ends at doc id {}, but block 0 of the list ends at {short_last}",
                short_last - 1
            ),
        );
        let checked = open()
            .check_against(short_first, short_last - 1, &[])
            .unwrap();
        assert_corrupted(
            decode_every_block(&checked),
            &format!("doc id {short_last} is above the segment's max_doc_id"),
        );
    }
}
