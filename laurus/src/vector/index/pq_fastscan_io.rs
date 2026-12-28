//! Writer / reader helpers for the HNSW PQ FastScan segment payload
//! (Issue [#695](https://github.com/mosuka/laurus/issues/695) / part D
//! of [#651](https://github.com/mosuka/laurus/issues/651)).
//!
//! Parallel to [`crate::vector::index::pq_io`] (the K=256 8-bit PQ
//! variant). The on-disk layout for the FastScan region is identical
//! to the K=256 PQ region in the segment header (LVS1 with
//! `quant_kind = PRODUCT_QUANTIZATION_FASTSCAN` and the same
//! `m / k / sub_dim` + codebook payload), but each per-vector record
//! stores its `m` codes packed into `ceil(m / 2)` bytes (2 codes per
//! byte, low nibble first):
//!
//! ```text
//! [ VectorSegmentHeader  (LVS1 + PQ params + codebook, k = 16) ]
//! repeat num_vectors times:
//!   [ doc_id            u64 LE  8 bytes ]
//!   [ field ref: v3+ = field_id u16 (per-segment dictionary,     ]
//!   [   Issue #633); v1/v2 = name_len u32 + UTF-8 name           ]
//!   [ codes_packed             ceil(m / 2) bytes (4-bit packed) ]
//! ```
//!
//! The 4-bit packing matches the FAISS `pq4_pack_codes` convention so
//! the reader can hand the codes straight to
//! [`crate::vector::index::pq_fastscan_storage::PqFastScanPool::build`]
//! after unpacking back to `Vec<u8>` (one byte per sub-quantiser code,
//! values in `[0, 15]`).

use std::io::{Read, Write};

use crate::error::{LaurusError, Result};
use crate::vector::core::quantization::{PqParams, pq_decode};
use crate::vector::index::pq_io::encode_pq_row;

/// Bytes consumed by the per-vector codes section (everything after
/// the field_name string ends), i.e. `ceil(m / 2)`.
///
/// Currently only used by in-module round-trip tests; the writer and
/// reader inline `m.div_ceil(2)` since they already have `params.m`
/// in scope.
#[inline]
#[cfg(test)]
pub(super) const fn pq_fastscan_record_payload_size(m: u16) -> usize {
    (m as usize).div_ceil(2)
}

/// Pack `m` 4-bit codes into `ceil(m / 2)` bytes, low nibble first.
///
/// Mirrors the FAISS `pq4_pack_codes_1` per-vector helper. Codes must
/// fit in 4 bits, as those of [`write_pq_fastscan_row`] do.
#[inline]
fn pack_one_record(codes: &[u8]) -> Vec<u8> {
    let m = codes.len();
    let mut packed = vec![0u8; m.div_ceil(2)];
    for (i, &c) in codes.iter().enumerate() {
        let nibble = c & 0x0F;
        if i % 2 == 0 {
            packed[i / 2] |= nibble;
        } else {
            packed[i / 2] |= nibble << 4;
        }
    }
    packed
}

/// Unpack `ceil(m / 2)` bytes back into `m` 4-bit codes (`Vec<u8>` of
/// length `m`, each entry in `[0, 15]`).
#[inline]
fn unpack_one_record(packed: &[u8], m: usize) -> Vec<u8> {
    let mut codes = vec![0u8; m];
    for (i, slot) in codes.iter_mut().enumerate().take(m) {
        let byte = packed[i / 2];
        *slot = if i % 2 == 0 {
            byte & 0x0F
        } else {
            (byte >> 4) & 0x0F
        };
    }
    codes
}

/// Encode `row` and write its codes, the 4-bit packed tail of one FastScan
/// record. The caller writes the preceding `doc_id` and field id.
///
/// # Errors
///
/// * [`LaurusError::InvalidOperation`] if the codebook does not have 16
///   centroids per sub-vector, whose codes fit in 4 bits, or if `row` does
///   not have its dimension.
/// * [`LaurusError::Io`] on a write failure.
pub(super) fn write_pq_fastscan_row<W: Write>(
    output: &mut W,
    params: PqParams,
    codebook: &[f32],
    row: &[f32],
) -> Result<()> {
    if params.k != 16 {
        return Err(LaurusError::InvalidOperation(format!(
            "PQ FastScan must use k == 16, got k = {}",
            params.k
        )));
    }
    let codes = encode_pq_row(row, params, codebook)?;
    output.write_all(&pack_one_record(&codes))?;
    Ok(())
}

/// Read the 4-bit packed codes tail of one FastScan record and unpack
/// it into a `Vec<u8>` of length `m`, ready to feed
/// [`crate::vector::index::pq_fastscan_storage::PqFastScanPool::build`].
pub(super) fn read_pq_fastscan_record<R: Read>(input: &mut R, params: PqParams) -> Result<Vec<u8>> {
    let m = params.m as usize;
    let packed_len = m.div_ceil(2);
    let mut packed = vec![0u8; packed_len];
    input.read_exact(&mut packed)?;
    Ok(unpack_one_record(&packed, m))
}

/// Read the 4-bit packed codes tail of one FastScan record and
/// reconstruct it back to a `Vec<f32>` of length `params.original_dim()`
/// via the codebook. Used by HNSW writer's load path that keeps the
/// in-memory representation as f32 on rebuild — mirrors
/// [`crate::vector::index::pq_io::read_dequantized_pq_vector`] for the
/// 8-bit PQ variant.
pub(super) fn read_dequantized_pq_fastscan_vector<R: Read>(
    input: &mut R,
    params: PqParams,
    codebook: &[f32],
) -> Result<Vec<f32>> {
    let codes = read_pq_fastscan_record(input, params)?;
    Ok(pq_decode(&codes, params, codebook))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn payload_size_is_ceil_m_over_two() {
        assert_eq!(pq_fastscan_record_payload_size(0), 0);
        assert_eq!(pq_fastscan_record_payload_size(1), 1);
        assert_eq!(pq_fastscan_record_payload_size(2), 1);
        assert_eq!(pq_fastscan_record_payload_size(3), 2);
        assert_eq!(pq_fastscan_record_payload_size(8), 4);
        assert_eq!(pq_fastscan_record_payload_size(16), 8);
    }

    #[test]
    fn pack_unpack_round_trip_even_m() {
        let codes = vec![0, 1, 2, 15, 8, 7, 4, 3];
        let packed = pack_one_record(&codes);
        assert_eq!(packed.len(), 4);
        let unpacked = unpack_one_record(&packed, codes.len());
        assert_eq!(unpacked, codes);
    }

    #[test]
    fn pack_unpack_round_trip_odd_m() {
        let codes = vec![5, 10, 15];
        let packed = pack_one_record(&codes);
        assert_eq!(packed.len(), 2);
        let unpacked = unpack_one_record(&packed, codes.len());
        assert_eq!(unpacked, codes);
    }

    #[test]
    fn write_then_read_pq_fastscan_round_trips_codes() {
        // The centroids of each of the 4 sub-vectors are 0, 1, ... 15.
        let params = PqParams::new(4, 16, 1).unwrap();
        let codebook: Vec<f32> = (0..4 * 16).map(|i| (i % 16) as f32).collect();
        let codes: Vec<Vec<u8>> = vec![vec![0, 1, 2, 3], vec![15, 14, 13, 12], vec![7, 8, 9, 10]];
        let mut buf = Vec::new();
        for c in &codes {
            let row: Vec<f32> = c.iter().map(|&code| code as f32 + 0.2).collect();
            write_pq_fastscan_row(&mut buf, params, &codebook, &row).unwrap();
        }
        // 4 codes per record → 2 bytes per record.
        assert_eq!(buf.len(), codes.len() * pq_fastscan_record_payload_size(4));

        let mut cursor = Cursor::new(&buf);
        for original in &codes {
            let recovered = read_pq_fastscan_record(&mut cursor, params).unwrap();
            assert_eq!(&recovered, original);
        }
    }

    /// The codes of 256 centroids do not fit in 4 bits.
    #[test]
    fn a_codebook_of_256_centroids_is_an_error() {
        let params = PqParams::new(2, 256, 2).unwrap();
        let codebook = vec![0.0; params.codebook_len()];
        let err = write_pq_fastscan_row(&mut Vec::new(), params, &codebook, &[0.0; 4]).unwrap_err();
        assert!(err.to_string().contains("k = 256"), "{err}");
    }
}
