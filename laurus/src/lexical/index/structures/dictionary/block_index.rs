//! Which block of a [`BlockTermDictionary`](super::BlockTermDictionary)'s
//! BlockSection may hold a key (Issue #550).
//!
//! For each block, [`BlockIndex`] keeps the first 16 bytes of the block's
//! last term ([`prefix16`]), where the block starts within the BlockSection,
//! and the ordinal of its first term: 24 bytes per block of up to 128
//! terms, against the hash map of every term it replaces.
//!
//! A lookup binary-searches the prefixes for the first block whose last
//! term may be at or above the key, then scans that block's front-coded
//! terms. Blocks whose last terms share their first 16 bytes with the key
//! are told apart by a binary search over their first terms
//! ([`BlockIndex::place`]). A cursor seeks to the first term at or above a
//! key through the same placement (`super::cursor`).
//!
//! The 16-byte prefixes keep the order of the terms: for terms `a < b`,
//! `prefix16(a) <= prefix16(b)`. A term shorter than 16 bytes is padded with
//! zero bytes, as a term ending in zero bytes is, and the two are told apart
//! by the scan like any other equal prefixes.

use std::ops::Range;

use crate::error::{LaurusError, Result};

use super::front_coding::read_varint;

/// The first 16 bytes of `term`, big-endian, padded with zero bytes on the
/// right when it is shorter.
pub(super) fn prefix16(term: &[u8]) -> u128 {
    let mut bytes = [0u8; 16];
    let len = term.len().min(16);
    bytes[..len].copy_from_slice(&term[..len]);
    u128::from_be_bytes(bytes)
}

/// Where each block of a BlockSection starts, the first 16 bytes of its last
/// term and the ordinal of its first term, in block order.
#[derive(Debug, Default)]
pub(super) struct BlockIndex {
    /// [`prefix16`] of each block's last term, ascending.
    last_term_prefixes: Vec<u128>,
    /// Where each block starts within the BlockSection, whose length the
    /// format stores as a `u32`.
    starts: Vec<u32>,
    /// The ordinal of each block's first term. A term takes at least four
    /// bytes of the BlockSection, so every ordinal fits a `u32`.
    first_ordinals: Vec<u32>,
}

/// What [`scan`] found in a block.
#[derive(Debug, PartialEq)]
enum Scan {
    /// The key is the block's term at this position.
    Found(usize),
    /// The key would sort between two of the block's terms, or before the
    /// first: it is not a key of the dictionary.
    Absent,
    /// Every term of the block is below the key.
    Beyond,
}

impl BlockIndex {
    /// An empty index with room for `block_count` blocks.
    pub(super) fn with_capacity(block_count: usize) -> Self {
        Self {
            last_term_prefixes: Vec::with_capacity(block_count),
            starts: Vec::with_capacity(block_count),
            first_ordinals: Vec::with_capacity(block_count),
        }
    }

    /// Append the next block: it starts at `start` within the BlockSection,
    /// its first term has ordinal `first_ordinal`, and its last term is
    /// `last_term`. Blocks are pushed in BlockSection order.
    ///
    /// # Errors
    ///
    /// [`LaurusError::Index`] when `start` or `first_ordinal` exceeds
    /// `u32::MAX`, which a BlockSection the format can store never reaches.
    pub(super) fn push(
        &mut self,
        last_term: &[u8],
        start: usize,
        first_ordinal: u64,
    ) -> Result<()> {
        let too_large = || {
            LaurusError::index(format!(
                "term dictionary: a block starting at {start}, with its first term at ordinal \
                 {first_ordinal}, lies past what the format can store"
            ))
        };
        let start = u32::try_from(start).map_err(|_| too_large())?;
        let first_ordinal = u32::try_from(first_ordinal).map_err(|_| too_large())?;
        self.last_term_prefixes.push(prefix16(last_term));
        self.starts.push(start);
        self.first_ordinals.push(first_ordinal);
        Ok(())
    }

    /// The number of blocks.
    pub(super) fn len(&self) -> usize {
        self.starts.len()
    }

    /// Where block `block` starts within the BlockSection.
    pub(super) fn start(&self, block: usize) -> usize {
        self.starts[block] as usize
    }

    /// The ordinal of block `block`'s last term, in a dictionary of
    /// `term_count` terms. `block` is one of the index's blocks, so the
    /// dictionary has at least one term.
    pub(super) fn last_ordinal(&self, block: usize, term_count: u64) -> u64 {
        debug_assert!(
            block < self.len() && term_count > 0,
            "{block} of {}",
            self.len()
        );
        match self.first_ordinals.get(block + 1) {
            Some(&next) => u64::from(next) - 1,
            None => term_count - 1,
        }
    }

    /// The ordinal of block `block`'s first term.
    pub(super) fn first_ordinal(&self, block: usize) -> u64 {
        u64::from(self.first_ordinals[block])
    }

    /// Where `key` falls among the blocks of `blocks`, the BlockSection the
    /// index was built over.
    ///
    /// The blocks whose last terms share their first 16 bytes with `key`
    /// form a run, which the prefixes cannot tell apart: every key of a
    /// field whose name takes 16 bytes or more falls in one. Among the run
    /// and the block after it, the block that may hold `key` is the last
    /// one whose first term is at most `key`, found by a binary search over
    /// the first terms, which a block stores whole.
    ///
    /// # Errors
    ///
    /// [`LaurusError::Index`] when a block it reads is malformed, which a
    /// dictionary's blocks never are: building one encodes them, and loading
    /// one decodes and checks each.
    pub(super) fn place(&self, blocks: &[u8], key: &[u8]) -> Result<Place> {
        let key_prefix = prefix16(key);
        // Blocks before `first` end below `key` within their first 16 bytes;
        // blocks from `past_run` on end above it there, so the first of them
        // is the last that may hold `key`.
        let first = self.last_term_prefixes.partition_point(|&p| p < key_prefix);
        if first == self.len() {
            return Ok(Place::Before(first));
        }
        let past_run =
            first + self.last_term_prefixes[first..].partition_point(|&p| p == key_prefix);
        let candidates_end = (past_run + 1).min(self.len());
        if candidates_end - first == 1 {
            return Ok(Place::In(first));
        }
        // The first candidate whose first term is above `key`.
        let (mut low, mut high) = (first, candidates_end);
        while low < high {
            let middle = low + (high - low) / 2;
            if first_term(blocks, self.start(middle))? <= key {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        Ok(if low == first {
            // Below the first term of the first block that may hold it, and
            // above the last term of every block before.
            Place::Before(first)
        } else {
            Place::In(low - 1)
        })
    }

    /// The ordinal of `key` among the terms of `blocks`, the BlockSection the
    /// index was built over, or `None` when it is not a term.
    ///
    /// Scans one block: the one [`Self::place`] finds.
    ///
    /// # Errors
    ///
    /// [`LaurusError::Index`] when a block it reads is malformed, which a
    /// dictionary never meets (see [`Self::place`]).
    pub(super) fn ordinal_of(&self, blocks: &[u8], key: &[u8]) -> Result<Option<u64>> {
        let block = match self.place(blocks, key)? {
            Place::In(block) => block,
            Place::Before(_) => return Ok(None),
        };
        let (term_count, front_coded) = block_terms(blocks, self.start(block))?;
        #[cfg(test)]
        test_hooks::record_block_scan();
        Ok(match scan(&blocks[front_coded], term_count, key)? {
            Scan::Found(inner) => Some(self.first_ordinal(block) + inner as u64),
            // Every term of the block is below `key`, and every term of the
            // next block above it.
            Scan::Absent | Scan::Beyond => None,
        })
    }
}

/// Where a key falls among a dictionary's blocks, as [`BlockIndex::place`]
/// finds it.
#[derive(Debug, PartialEq)]
pub(super) enum Place {
    /// The key sorts above every term of the blocks before this one, and
    /// below every term of the blocks after it: only this block may hold it.
    In(usize),
    /// The key sorts below this block's first term, and above every term of
    /// the blocks before it. The block count when it sorts above every term.
    Before(usize),
}

/// The first term of the block starting at `start` within `blocks`, which
/// the front coding stores whole.
fn first_term(blocks: &[u8], start: usize) -> Result<&[u8]> {
    let (_, front_coded) = block_terms(blocks, start)?;
    let front_coded = &blocks[front_coded];
    let mut cursor = 0usize;
    let len = read_varint(front_coded, &mut cursor)?;
    if len > front_coded.len().saturating_sub(cursor) as u64 {
        return Err(malformed());
    }
    Ok(&front_coded[cursor..cursor + len as usize])
}

/// The term count of the block starting at `start` within `blocks`, and
/// where its front-coded terms lie within `blocks`, without decoding the rest
/// of the block.
pub(super) fn block_terms(blocks: &[u8], start: usize) -> Result<(usize, Range<usize>)> {
    let mut cursor = start;
    let term_count = read_varint(blocks, &mut cursor)? as usize;
    let front_coded_len = read_varint(blocks, &mut cursor)?;
    if front_coded_len > blocks.len().saturating_sub(cursor) as u64 {
        return Err(malformed());
    }
    Ok((term_count, cursor..cursor + front_coded_len as usize))
}

/// The length that starts at `cursor` within `bytes`, read as the varint it
/// is. A length below 128 takes one byte, as nearly every length of a
/// block's front coding does.
#[inline(always)]
pub(super) fn read_length(bytes: &[u8], cursor: &mut usize) -> Result<usize> {
    match bytes.get(*cursor) {
        Some(&byte) if byte < 0x80 => {
            *cursor += 1;
            Ok(byte as usize)
        }
        _ => read_varint(bytes, cursor).map(|value| value as usize),
    }
}

pub(super) fn malformed() -> LaurusError {
    LaurusError::index("term dictionary: a block's front-coded terms are malformed")
}

/// Where `key` sorts among the `term_count` front-coded terms of a block, in
/// one pass over their bytes and without rebuilding any term.
///
/// It tracks `matched`, how many leading bytes the previous term shares with
/// `key`, while the previous term is below `key`. A term then shares
/// `shared` bytes with the previous one:
///
/// - `shared > matched`: it equals the previous term past `matched`, where
///   that term is below `key`, so it is below `key` too and shares the same
///   `matched` bytes;
/// - `shared <= matched`: its first `shared` bytes equal `key`'s, and its
///   suffix is compared with the rest of `key`.
///
/// It does not rely on `shared` being the longest prefix the two terms
/// share, which the writer records but no reader checks.
fn scan(front_coded: &[u8], term_count: usize, key: &[u8]) -> Result<Scan> {
    let length = read_length;
    let mut cursor = 0usize;
    let mut matched = 0usize;
    let mut previous_len = 0usize;
    for inner in 0..term_count {
        let shared = if inner == 0 {
            0
        } else {
            length(front_coded, &mut cursor)?
        };
        let suffix_len = length(front_coded, &mut cursor)?;
        if shared > previous_len || suffix_len > front_coded.len() - cursor {
            return Err(malformed());
        }
        let suffix = &front_coded[cursor..cursor + suffix_len];
        cursor += suffix_len;
        previous_len = shared + suffix_len;
        if shared > matched {
            continue;
        }
        let rest = &key[shared..];
        let common = suffix
            .iter()
            .zip(rest)
            .position(|(a, b)| a != b)
            .unwrap_or(suffix.len().min(rest.len()));
        if common == suffix.len() && common == rest.len() {
            return Ok(Scan::Found(inner));
        }
        if common == rest.len() || (common < suffix.len() && suffix[common] > rest[common]) {
            return Ok(Scan::Absent);
        }
        matched = shared + common;
    }
    Ok(Scan::Beyond)
}

/// Counts the blocks lookups scan on this thread, for tests (Issue #550).
#[cfg(test)]
pub(super) mod test_hooks {
    use std::cell::Cell;

    thread_local! {
        static BLOCK_SCANS: Cell<usize> = const { Cell::new(0) };
    }

    pub(super) fn record_block_scan() {
        BLOCK_SCANS.with(|scans| scans.set(scans.get() + 1));
    }

    /// The blocks scanned on this thread since the last call.
    pub(in super::super) fn take_block_scans() -> usize {
        BLOCK_SCANS.with(|scans| scans.replace(0))
    }
}

#[cfg(test)]
mod tests {
    use super::super::front_coding::encode_block_terms;
    use super::*;

    fn scan_terms(terms: &[&str], key: &str) -> Scan {
        let bytes: Vec<&[u8]> = terms.iter().map(|term| term.as_bytes()).collect();
        scan(&encode_block_terms(&bytes), terms.len(), key.as_bytes()).unwrap()
    }

    /// The prefixes keep the terms' order, and a term padded with zero bytes
    /// ties with one that zero bytes extend.
    #[test]
    fn prefix16_keeps_the_order_of_terms() {
        let terms = [
            "",
            "a",
            "a\0",
            "a\u{1}",
            "ab",
            "b",
            "bbbbbbbbbbbbbbbbbbbb",
            "c",
        ];
        for pair in terms.windows(2) {
            assert!(
                prefix16(pair[0].as_bytes()) <= prefix16(pair[1].as_bytes()),
                "{pair:?}"
            );
        }
        assert_eq!(prefix16(b"a"), prefix16(b"a\0"));
        assert_eq!(
            prefix16(b"bbbbbbbbbbbbbbbbbbbb"),
            prefix16(b"bbbbbbbbbbbbbbbbzzzz")
        );
    }

    /// A scan finds each term at its position, and tells a key below the
    /// first term, between two terms, or above the last apart.
    #[test]
    fn scan_finds_terms_and_places_other_keys() {
        let terms = ["apple", "applesauce", "apply", "banana", "band", "bandana"];
        for (inner, term) in terms.iter().enumerate() {
            assert_eq!(scan_terms(&terms, term), Scan::Found(inner), "{term}");
        }
        for key in [
            "",
            "a",
            "appl",
            "applf",
            "applesauc",
            "apples",
            "applz",
            "bandan",
            "bandanaa",
        ] {
            let expected = if key == "bandanaa" {
                Scan::Beyond
            } else {
                Scan::Absent
            };
            assert_eq!(scan_terms(&terms, key), expected, "{key:?}");
        }
        assert_eq!(scan_terms(&terms, "c"), Scan::Beyond);
    }

    /// A block whose terms record a shared length shorter than the longest
    /// one they share is scanned right: the scan compares the rest of the
    /// key from the shared length on.
    #[test]
    fn scan_does_not_rely_on_the_longest_shared_prefix() {
        // "ab" then "ac" recorded as sharing nothing, then "ad" sharing "a".
        let mut front_coded = vec![2, b'a', b'b'];
        front_coded.extend_from_slice(&[0, 2, b'a', b'c']);
        front_coded.extend_from_slice(&[1, 1, b'd']);
        assert_eq!(scan(&front_coded, 3, b"ac").unwrap(), Scan::Found(1));
        assert_eq!(scan(&front_coded, 3, b"ad").unwrap(), Scan::Found(2));
        assert_eq!(scan(&front_coded, 3, b"abz").unwrap(), Scan::Absent);
        assert_eq!(scan(&front_coded, 3, b"ae").unwrap(), Scan::Beyond);
    }

    /// A front-coded section that ends inside a term, or that shares more
    /// bytes than the previous term holds, is reported, never read past.
    #[test]
    fn scan_reports_malformed_terms() {
        assert!(scan(&[5, b'a'], 1, b"a").is_err());
        assert!(scan(&[1, b'a', 3, 1, b'b'], 2, b"az").is_err());
    }
}
