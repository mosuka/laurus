//! Per-block storage of variable-length [`crate::lexical::index::structures::dictionary::BlockMax`] arrays.
//!
//! Each term in a dictionary block has its own `Vec<BlockMax>` (used by
//! block-max pruning, #403 PR-C). Lengths vary widely (proportional to
//! `doc_frequency`), so this layer stores the data as:
//!
//! - `offsets`: `term_count + 1` little-endian `u32`s, where
//!   `data[offsets[i]..offsets[i + 1]]` is the `BlockMax` byte stream
//!   for the i-th term in the block
//! - a flat `data` of all `BlockMax` entries concatenated
//!   (12 bytes each: `u64 last_doc_id` little-endian followed by
//!   `f32 max_factor` little-endian)
//!
//! Both are kept as their bytes, as they lie in the BlockSection, so that
//! a block is read without copying them (Issue #550).
//!
//! Random access to ordinal `i` is `O(1)`: read `offsets[i..=i+1]`,
//! slice `data`, decode 12 bytes per `BlockMax`.

// Skeleton wiring: these `pub(super)` items are consumed by
// `block_reader` (Phase 5) and `builder` (Phase 6). Until then,
// `cargo check` flags them as dead code. Remove this allow once the
// integration is complete.
#![allow(dead_code)]

use crate::error::{LaurusError, Result};
use crate::lexical::index::structures::dictionary::BlockMax;

/// Bytes per [`BlockMax`] entry on the wire (`u64 last_doc_id` +
/// `f32 max_factor`).
pub(super) const BLOCK_MAX_BYTES: usize = 12;

/// Variable-length per-term `BlockMax` data for a single dictionary
/// block.
///
/// On disk layout (within the BlockSection of `.dict`):
///
/// ```text
/// [bm_offsets:     u32 × (term_count + 1)]
/// [bm_data_len:    u32]
/// [bm_data:        u8 × bm_data_len]
/// ```
///
/// `B` holds the bytes: `Vec<u8>` when the block is encoded, and the bytes
/// within the BlockSection when a block is read (Issue #550).
pub(super) struct BlockMaxData<B = Vec<u8>> {
    /// `term_count + 1` little-endian `u32` byte offsets into `data`. The
    /// i-th term's `BlockMax` byte slice is `data[offsets[i]..offsets[i + 1]]`.
    pub(super) offsets: B,
    /// Flat byte stream of all `BlockMax` entries concatenated.
    pub(super) data: B,
}

impl BlockMaxData {
    /// Encode `per_term[i]` as the i-th term's `BlockMax` array. The
    /// resulting `offsets` holds `per_term.len() + 1` offsets.
    ///
    /// # Panics
    ///
    /// Panics if the total encoded size would exceed `u32::MAX` (4 GB
    /// per block, far beyond any realistic block).
    pub(super) fn encode(per_term: &[Vec<BlockMax>]) -> Self {
        let mut offsets = Vec::with_capacity((per_term.len() + 1) * 4);
        offsets.extend_from_slice(&0u32.to_le_bytes());

        let total_block_max_count: usize = per_term.iter().map(|blocks| blocks.len()).sum();
        let mut data = Vec::with_capacity(total_block_max_count * BLOCK_MAX_BYTES);

        for blocks in per_term {
            for bm in blocks {
                data.extend_from_slice(&bm.last_doc_id.to_le_bytes());
                data.extend_from_slice(&bm.max_factor.to_le_bytes());
            }
            assert!(
                data.len() <= u32::MAX as usize,
                "BlockMaxData: encoded size exceeds u32::MAX"
            );
            offsets.extend_from_slice(&(data.len() as u32).to_le_bytes());
        }

        BlockMaxData { offsets, data }
    }
}

impl<B: AsRef<[u8]>> BlockMaxData<B> {
    /// The i-th offset, `None` past the last one.
    #[inline]
    fn offset(&self, i: usize) -> Option<usize> {
        let bytes = self.offsets.as_ref().get(4 * i..4 * i + 4)?;
        Some(u32::from_le_bytes(bytes.try_into().expect("4-byte slice")) as usize)
    }

    /// Check that the offsets start at 0, never decrease, span whole
    /// entries and end at the data's length, as the writer's do (Issue
    /// #1220).
    ///
    /// Run once per block, when the dictionary is loaded. [`Self::get`]
    /// checks the two offsets it reads itself, so that a block read without
    /// this check still never reads out of bounds.
    ///
    /// # Errors
    ///
    /// [`LaurusError::Index`] when an offset breaks any of these.
    pub(super) fn check(&self) -> Result<()> {
        let mut previous = 0usize;
        let mut whole_spans = self.offset(0) == Some(0);
        for i in 1..=self.term_count() {
            let Some(offset) = self.offset(i) else {
                whole_spans = false;
                break;
            };
            whole_spans &=
                previous <= offset && (offset - previous).is_multiple_of(BLOCK_MAX_BYTES);
            previous = offset;
        }
        if !whole_spans || previous != self.data.as_ref().len() {
            return Err(LaurusError::index(
                "BlockReader: BlockMaxData offsets are not ascending spans of whole entries \
                 ending at the data length — segment is corrupted",
            ));
        }
        Ok(())
    }

    /// Decode the `BlockMax` array for the i-th term in the block.
    /// Returns an empty `Vec` if the term has no block_max.
    ///
    /// # Errors
    ///
    /// [`LaurusError::Index`] when the term's two offsets do not span whole
    /// entries within the data, or an entry breaks [`EntryRules`] (Issue
    /// #1235).
    ///
    /// # Panics
    ///
    /// Panics if `inner_offset >= self.term_count()`.
    #[inline]
    pub(super) fn get(&self, inner_offset: usize) -> Result<Vec<BlockMax>> {
        assert!(
            inner_offset < self.term_count(),
            "BlockMaxData::get: inner_offset {} >= term_count {}",
            inner_offset,
            self.term_count()
        );

        let data = self.data.as_ref();
        let span = match (self.offset(inner_offset), self.offset(inner_offset + 1)) {
            (Some(start), Some(end))
                if start <= end
                    && end <= data.len()
                    && (end - start).is_multiple_of(BLOCK_MAX_BYTES) =>
            {
                &data[start..end]
            }
            _ => {
                return Err(LaurusError::index(format!(
                    "BlockMaxData: the offsets of term {inner_offset} do not span whole \
                     entries within the data — segment is corrupted"
                )));
            }
        };

        let mut result: Vec<BlockMax> = Vec::with_capacity(span.len() / BLOCK_MAX_BYTES);
        decode_span(span, |entry| result.push(entry))?;
        Ok(result)
    }

    /// Check the i-th term's `BlockMax` array as [`Self::get`] does, without
    /// collecting it (Issue #550: loading checks every term this way, so
    /// that a later `get` never fails).
    ///
    /// # Errors
    ///
    /// As [`Self::get`].
    ///
    /// # Panics
    ///
    /// As [`Self::get`].
    pub(super) fn check_term(&self, inner_offset: usize) -> Result<()> {
        assert!(
            inner_offset < self.term_count(),
            "BlockMaxData::check_term: inner_offset {} >= term_count {}",
            inner_offset,
            self.term_count()
        );
        let data = self.data.as_ref();
        match (self.offset(inner_offset), self.offset(inner_offset + 1)) {
            (Some(start), Some(end))
                if start <= end
                    && end <= data.len()
                    && (end - start).is_multiple_of(BLOCK_MAX_BYTES) =>
            {
                decode_span(&data[start..end], |_| {})
            }
            _ => Err(LaurusError::index(format!(
                "BlockMaxData: the offsets of term {inner_offset} do not span whole entries \
                 within the data — segment is corrupted"
            ))),
        }
    }

    /// Number of terms covered by this block_max data (one less than the
    /// offsets).
    pub(super) fn term_count(&self) -> usize {
        (self.offsets.as_ref().len() / 4).saturating_sub(1)
    }

    /// Total encoded data size in bytes.
    pub(super) fn data_len(&self) -> usize {
        self.data.as_ref().len()
    }
}

/// Decode the whole entries of `span`, one term's block-max bytes, checking
/// each against [`EntryRules`] before handing it to `f`.
#[inline]
fn decode_span(span: &[u8], mut f: impl FnMut(BlockMax)) -> Result<()> {
    let mut rules = EntryRules::default();
    let (entries, _) = span.as_chunks::<BLOCK_MAX_BYTES>();
    for entry in entries {
        let entry = BlockMax {
            last_doc_id: u64::from_le_bytes(entry[0..8].try_into().expect("8-byte slice for u64")),
            max_factor: f32::from_le_bytes(entry[8..12].try_into().expect("4-byte slice for f32")),
        };
        rules.check(&entry)?;
        f(entry);
    }
    Ok(())
}

/// The rules a term's `BlockMax` entries keep (Issue #1235), checked one
/// entry at a time. Decoding, loading and the builder share them, so that
/// every dictionary's entries decode (Issue #550).
///
/// The writer emits one entry per 128-posting block in doc-id order, its
/// factor the largest of the block's BM25 components and at least `0.0`.
/// A scorer finds a document's block by these doc ids, which it takes to
/// ascend, and the searchers take the factors as score upper bounds, so a doc
/// id out of order, or a NaN or negative factor, would let a search skip
/// matching documents silently. No upper cap is imposed: a
/// factor that is too large only loosens the bound.
#[derive(Default)]
pub(super) struct EntryRules {
    /// The previous entry's `last_doc_id`.
    previous: Option<u64>,
    /// How many entries were checked.
    checked: usize,
}

impl EntryRules {
    /// The rule the next entry of a term breaks, said in words, or `None`
    /// when it keeps them.
    pub(super) fn violation(&mut self, entry: &BlockMax) -> Option<String> {
        if let Some(previous) = self.previous
            && previous >= entry.last_doc_id
        {
            return Some(format!(
                "last doc ids {previous} then {} are not strictly ascending",
                entry.last_doc_id
            ));
        }
        if entry.max_factor.is_nan() || entry.max_factor < 0.0 {
            return Some(format!(
                "block {} has max_factor {}, which is NaN or negative",
                self.checked, entry.max_factor
            ));
        }
        self.previous = Some(entry.last_doc_id);
        self.checked += 1;
        None
    }

    /// Check the next entry of a term read from a BlockSection.
    ///
    /// # Errors
    ///
    /// [`LaurusError::Index`] naming the corruption when the entry breaks a
    /// rule (see [`Self::violation`]).
    pub(super) fn check(&mut self, entry: &BlockMax) -> Result<()> {
        match self.violation(entry) {
            Some(rule) => Err(LaurusError::index(format!(
                "BlockMaxData: {rule} — segment is corrupted"
            ))),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The offsets of `data`, decoded.
    fn offsets(data: &BlockMaxData) -> Vec<u32> {
        let (offsets, _) = data.offsets.as_chunks::<4>();
        offsets
            .iter()
            .map(|&bytes| u32::from_le_bytes(bytes))
            .collect()
    }

    fn bm(doc: u64, factor: f32) -> BlockMax {
        BlockMax {
            last_doc_id: doc,
            max_factor: factor,
        }
    }

    #[test]
    fn empty_block() {
        let data = BlockMaxData::encode(&[]);
        assert_eq!(data.term_count(), 0);
        assert_eq!(data.data_len(), 0);
        assert_eq!(offsets(&data), vec![0u32]);
    }

    #[test]
    fn all_terms_empty() {
        let per_term: Vec<Vec<BlockMax>> = vec![Vec::new(); 5];
        let data = BlockMaxData::encode(&per_term);
        assert_eq!(data.term_count(), 5);
        assert_eq!(data.data_len(), 0);
        // offsets all zero
        for off in offsets(&data) {
            assert_eq!(off, 0);
        }
        for i in 0..5 {
            assert!(data.get(i).unwrap().is_empty());
        }
    }

    #[test]
    fn single_term_with_blocks() {
        let per_term = vec![vec![bm(10, 1.5), bm(20, 2.5), bm(30, 3.5)]];
        let data = BlockMaxData::encode(&per_term);
        assert_eq!(data.term_count(), 1);
        assert_eq!(data.data_len(), 3 * BLOCK_MAX_BYTES);
        assert_eq!(offsets(&data), vec![0, 36]);

        let got = data.get(0).unwrap();
        assert_eq!(got.len(), 3);
        assert_eq!(got[0].last_doc_id, 10);
        assert!((got[0].max_factor - 1.5).abs() < 1e-6);
        assert_eq!(got[2].last_doc_id, 30);
    }

    #[test]
    fn mixed_lengths() {
        let per_term = vec![
            Vec::new(),
            vec![bm(100, 0.5)],
            (0..10).map(|i| bm(i, i as f32 * 0.1)).collect(),
            vec![bm(1, 9.9), bm(2, 8.8)],
        ];
        let data = BlockMaxData::encode(&per_term);
        assert_eq!(data.term_count(), 4);

        // term 0: empty
        assert!(data.get(0).unwrap().is_empty());

        // term 1: 1 entry
        let t1 = data.get(1).unwrap();
        assert_eq!(t1.len(), 1);
        assert_eq!(t1[0].last_doc_id, 100);
        assert!((t1[0].max_factor - 0.5).abs() < 1e-6);

        // term 2: 10 entries
        let t2 = data.get(2).unwrap();
        assert_eq!(t2.len(), 10);
        for (i, b) in t2.iter().enumerate() {
            assert_eq!(b.last_doc_id, i as u64);
            assert!((b.max_factor - i as f32 * 0.1).abs() < 1e-6);
        }

        // term 3: 2 entries
        let t3 = data.get(3).unwrap();
        assert_eq!(t3.len(), 2);
        assert_eq!(t3[0].last_doc_id, 1);
        assert_eq!(t3[1].last_doc_id, 2);
    }

    #[test]
    fn round_trip_128_terms_random() {
        let mut state: u64 = 0xBADC0FFE_E0DDF00D;
        let mut next_u64 = || -> u64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state
        };

        let per_term: Vec<Vec<BlockMax>> = (0..128)
            .map(|i| {
                let count = (i as u64 % 6) as usize; // 0..5 entries per term
                // Random gaps between doc ids, which `get` requires to be
                // strictly ascending, as the writer emits them.
                let mut last_doc_id = 0;
                (0..count)
                    .map(|j| {
                        last_doc_id += 1 + next_u64() % 1_000_000;
                        bm(last_doc_id, j as f32 * 1.5)
                    })
                    .collect()
            })
            .collect();
        let data = BlockMaxData::encode(&per_term);
        for (i, expected) in per_term.iter().enumerate() {
            let got = data.get(i).unwrap();
            assert_eq!(got.len(), expected.len(), "length mismatch at i={i}");
            for (g, e) in got.iter().zip(expected.iter()) {
                assert_eq!(g.last_doc_id, e.last_doc_id);
                assert_eq!(g.max_factor.to_bits(), e.max_factor.to_bits());
            }
        }
    }

    #[test]
    #[should_panic(expected = "inner_offset 5 >= term_count 3")]
    fn get_panics_on_out_of_range() {
        let data = BlockMaxData::encode(&[Vec::new(), Vec::new(), Vec::new()]);
        let _ = data.get(5);
    }

    // Issue #1235: `get` rejects entries block-max pruning would misuse.

    fn assert_corrupted<T>(result: Result<T>, label: &str) {
        match result {
            Ok(_) => panic!("expected a corruption error mentioning {label:?}"),
            Err(LaurusError::Index(msg)) => {
                assert!(msg.contains("corrupted") && msg.contains(label), "{msg}");
            }
            Err(other) => panic!("expected Index error, got {other:?}"),
        }
    }

    /// A scorer finds a document's block by a term's last doc ids, so they
    /// must be strictly ascending (Issue #1235).
    #[test]
    fn last_doc_ids_that_do_not_ascend_are_rejected() {
        let descending = BlockMaxData::encode(&[vec![bm(10, 1.0), bm(30, 1.0), bm(20, 1.0)]]);
        assert_corrupted(descending.get(0), "30 then 20 are not strictly ascending");

        let repeated = BlockMaxData::encode(&[vec![bm(10, 1.0), bm(20, 1.0), bm(20, 1.0)]]);
        assert_corrupted(repeated.get(0), "20 then 20 are not strictly ascending");
    }

    /// A block's factor is a score upper bound, so NaN and negative ones
    /// are rejected. Zero and large ones are sound, and are accepted
    /// (Issue #1235).
    #[test]
    fn nan_and_negative_max_factors_are_rejected() {
        let with_factor =
            |factor: f32| BlockMaxData::encode(&[vec![bm(10, 1.0), bm(20, factor), bm(30, 1.0)]]);
        for factor in [f32::NAN, -0.5] {
            assert_corrupted(with_factor(factor).get(0), "NaN or negative");
        }
        for factor in [0.0, 9.9] {
            let got = with_factor(factor).get(0).unwrap();
            assert_eq!(got[1].max_factor.to_bits(), factor.to_bits());
        }
    }
}
