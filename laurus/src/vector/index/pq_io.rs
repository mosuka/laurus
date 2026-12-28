//! Shared writer / reader helpers for the HNSW PQ segment payload
//! (Issue #481 Stage 3, parallel to
//! [`crate::vector::index::quantized_io`] for the Scalar8Bit variant).
//!
//! # On-disk layout for the PQ region
//!
//! ```text
//! [ VectorSegmentHeader        (LVS1 + PQ params + codebook) ]
//! repeat num_vectors times:
//!   [ doc_id            u64 LE  8 bytes ]
//!   [ field ref: v3+ = field_id u16 (per-segment dictionary,     ]
//!   [   Issue #633); v1/v2 = name_len u32 + UTF-8 name           ]
//!   [ codes                   m bytes (per sub-vector centroid index) ]
//! ```
//!
//! Unlike the Stage 1 layout, PQ records have no per-vector metadata
//! block — the codebook covers all the affine corrections SQ needs to
//! reconstruct distances.

use std::io::{Read, Write};

use crate::error::{LaurusError, Result};
use crate::vector::core::quantization::{
    PqParams, pq_decode, pq_encode, pq_train_codebook_from_rows,
};
use crate::vector::index::pq_codebook::SharedPqCodebook;

/// Bytes consumed by the per-vector codes (everything after the
/// field_name string ends). Equal to `m`.
///
/// Currently only used by the in-module roundtrip test; the writer
/// (Phase 3b) inlines `codes.len()` and the reader inlines
/// `params.m as usize` since both already carry that information.
#[inline]
#[cfg(test)]
pub(super) const fn pq_record_payload_size(m: u16) -> usize {
    m as usize
}

/// How many vectors the codebook of a segment is trained on at most (Issue
/// #2076).
///
/// The time of the training, and its copies of the sub-vectors, grow with
/// them. For the 256 centroids of 8-bit PQ this is 256 vectors each, as in
/// FAISS (`max_points_per_centroid`) and Lance (`sample_rate`). FastScan
/// has only 16 centroids, but takes as many vectors: 256 for each of them
/// lost a point of recall on SIFT.
const PQ_MAX_TRAIN_VECTORS: usize = 65_536;

/// The PQ codebook to write a segment with: the `shared` one (Issue #631:
/// trained once and used by every segment) or a new one.
///
/// A new one is trained on a [`sample`] of [`PQ_MAX_TRAIN_VECTORS`] rows,
/// or on all when there are no more. The memory that this takes does not
/// grow with the segment.
///
/// # Arguments
///
/// * `rows` - The vectors of the segment, in the order of the records.
/// * `dim` - The field dimension.
/// * `subvector_count` - PQ `m` (must divide `dim`).
/// * `k` - Centroids per sub-vector: 256, or 16 for FastScan.
/// * `shared` - The shared codebook, if the field has one.
///
/// # Errors
///
/// * Forwards [`SharedPqCodebook::validate_for`]'s error if `shared` does
///   not match `dim`, `subvector_count` or `k`.
/// * [`LaurusError::InvalidOperation`]
///   if there are no rows to train on, a row does not have `dim` values, or
///   `subvector_count` does not divide `dim`.
pub(super) fn segment_pq_codebook<'a>(
    rows: impl ExactSizeIterator<Item = &'a [f32]>,
    dim: usize,
    subvector_count: usize,
    k: u16,
    shared: Option<&SharedPqCodebook>,
) -> Result<(PqParams, Vec<f32>)> {
    if let Some(shared) = shared {
        shared.validate_for(dim, subvector_count, k)?;
        return Ok((shared.params, shared.codebook.clone()));
    }
    let params = PqParams::from_dim_and_m_k(dim, subvector_count, k)?;
    let rows = sample(rows, PQ_MAX_TRAIN_VECTORS);
    let codebook = pq_train_codebook_from_rows(dim, params, &rows)?;
    Ok((params, codebook))
}

/// `most` of `rows` in their order, or all of them when there are no more.
///
/// The rows are split into `most` equal parts, and a pseudo-random one of
/// each part is taken. Rows at a fixed distance would miss a part of the
/// data where the documents alternate, such as those of two languages. The
/// generator has a fixed seed, so the same rows always give the same sample.
fn sample<'a>(mut rows: impl ExactSizeIterator<Item = &'a [f32]>, most: usize) -> Vec<&'a [f32]> {
    // `usize` has 32 bits on wasm32, too few for the products.
    let count = rows.len() as u64;
    let parts = count.min(most as u64);
    let mut state: u64 = 0xCAFE_F00D_DEAD_BEEF;
    let mut next = 0;
    (0..parts)
        .map(|part| {
            let start = part * count / parts;
            let end = (part + 1) * count / parts;
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let taken = start + (state >> 32) % (end - start);
            let row = rows.nth((taken - next) as usize);
            next = taken + 1;
            row.expect("a part ends within the rows")
        })
        .collect()
}

/// The PQ codes of `row`, one byte for each sub-vector.
///
/// # Errors
///
/// [`LaurusError::InvalidOperation`]
/// if `row` does not have the dimension of `params`.
pub(super) fn encode_pq_row(row: &[f32], params: PqParams, codebook: &[f32]) -> Result<Vec<u8>> {
    if row.len() != params.original_dim() {
        return Err(LaurusError::InvalidOperation(format!(
            "Vector dimension mismatch: expected {}, got {}",
            params.original_dim(),
            row.len()
        )));
    }
    Ok(pq_encode(row, params, codebook))
}

/// Encode `row` and write its codes, the PQ tail of one vector record. The
/// caller writes the preceding `doc_id` and field id.
///
/// # Errors
///
/// As [`encode_pq_row`], or
/// [`LaurusError::Io`] on a write failure.
pub(super) fn write_pq_row<W: Write>(
    output: &mut W,
    params: PqParams,
    codebook: &[f32],
    row: &[f32],
) -> Result<()> {
    output.write_all(&encode_pq_row(row, params, codebook)?)?;
    Ok(())
}

/// Read the PQ codes tail of one vector record and reconstruct it
/// back to a `Vec<f32>` of length `params.original_dim()` via the
/// codebook. Used by load paths that keep the in-memory representation
/// as f32 (the HNSW writer's `load` path on rebuild).
pub(super) fn read_dequantized_pq_vector<R: Read>(
    input: &mut R,
    params: PqParams,
    codebook: &[f32],
) -> Result<Vec<f32>> {
    let mut codes = vec![0u8; params.m as usize];
    input.read_exact(&mut codes)?;
    Ok(pq_decode(&codes, params, codebook))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// `count` rows of pseudo-random values in `[-1, 1)`.
    fn random_rows(count: usize, dim: usize) -> Vec<Vec<f32>> {
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut value = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        };
        (0..count)
            .map(|_| (0..dim).map(|_| value()).collect())
            .collect()
    }

    fn slices(rows: &[Vec<f32>]) -> impl ExactSizeIterator<Item = &[f32]> {
        rows.iter().map(|row| &row[..])
    }

    #[test]
    fn write_then_read_pq_roundtrips_to_codebook() {
        let rows = [
            vec![10.0, 10.0, 20.0, 20.0],
            vec![-10.0, -10.0, -20.0, -20.0],
            vec![10.1, 10.1, 20.1, 20.1],
        ];
        let (params, codebook) = segment_pq_codebook(slices(&rows), 4, 2, 256, None).unwrap();
        assert_eq!((params.m, params.k, params.sub_dim), (2, 256, 2));
        assert_eq!(codebook.len(), params.codebook_len());

        let mut buf = Vec::new();
        for row in &rows {
            write_pq_row(&mut buf, params, &codebook, row).unwrap();
        }
        assert_eq!(buf.len(), rows.len() * pq_record_payload_size(params.m));

        let mut cursor = Cursor::new(&buf);
        for (i, original) in rows.iter().enumerate() {
            let recovered = read_dequantized_pq_vector(&mut cursor, params, &codebook).unwrap();
            assert_eq!(recovered.len(), 4);
            // PQ is lossy; just require that the reconstruction is on
            // the correct side of zero for this well-separated fixture.
            assert_eq!(
                recovered[0].signum(),
                original[0].signum(),
                "vector {i} sign flip on first coord"
            );
        }
    }

    #[test]
    fn payload_size_equals_m() {
        assert_eq!(pq_record_payload_size(0), 0);
        assert_eq!(pq_record_payload_size(16), 16);
    }

    /// Issue #631: a shared codebook is used as it is, without training on
    /// the rows, and only if it fits the field.
    #[test]
    fn segment_pq_codebook_takes_the_shared_one() {
        let rows = random_rows(300, 32);
        let (params, codebook) = segment_pq_codebook(slices(&rows), 32, 4, 256, None).unwrap();
        let shared = SharedPqCodebook {
            params,
            codebook: codebook.clone(),
        };
        let other = random_rows(1, 32);
        let (shared_params, shared_codebook) =
            segment_pq_codebook(slices(&other), 32, 4, 256, Some(&shared)).unwrap();
        assert_eq!(shared_params, params);
        assert_eq!(shared_codebook, codebook);

        // Issue #920: a codebook of 256 centroids is not for FastScan.
        let err = segment_pq_codebook(slices(&rows), 32, 4, 16, Some(&shared)).unwrap_err();
        assert!(err.to_string().contains("k = 256"), "{err}");
    }

    /// Issue #2076: a codebook is trained on 65,536 rows, or on all when
    /// there are no more.
    #[test]
    fn segment_pq_codebook_trains_on_a_sample() {
        let most = 65_536;
        let rows = random_rows(most + 10_000, 4);
        let codebook = |rows: &[Vec<f32>]| segment_pq_codebook(slices(rows), 4, 2, 16, None);
        let trained_on = |rows: &[&[f32]]| {
            let params = PqParams::from_dim_and_m_k(4, 2, 16).unwrap();
            pq_train_codebook_from_rows(4, params, rows).unwrap()
        };

        let all: Vec<&[f32]> = slices(&rows).collect();
        assert_eq!(codebook(&rows[..most]).unwrap().1, trained_on(&all[..most]));
        let sample = sample(slices(&rows), most);
        assert_eq!(codebook(&rows).unwrap().1, trained_on(&sample));
    }

    /// The numbers of the rows that [`sample`] takes of `count`.
    fn sampled(count: usize, most: usize) -> Vec<usize> {
        let rows: Vec<Vec<f32>> = (0..count).map(|i| vec![i as f32]).collect();
        let rows = sample(slices(&rows), most);
        rows.iter().map(|row| row[0] as usize).collect()
    }

    #[test]
    fn sample_takes_one_row_of_each_part() {
        assert_eq!(sampled(0, 4), [0; 0]);
        assert_eq!(sampled(3, 4), [0, 1, 2]);
        assert_eq!(sampled(4, 4), [0, 1, 2, 3]);
        for count in [5, 7, 8, 1000] {
            let taken = sampled(count, 4);
            assert_eq!(taken.len(), 4);
            for (part, row) in taken.into_iter().enumerate() {
                let (start, end) = (part * count / 4, (part + 1) * count / 4);
                assert!((start..end).contains(&row), "{row} of {start}..{end}");
            }
        }
    }

    /// Documents of two kinds that alternate are both in the sample.
    #[test]
    fn sample_does_not_follow_a_pattern_in_the_rows() {
        for every in [2, 4, 10] {
            let taken = sampled(1000 * every, 1000);
            let odd = taken.iter().filter(|&&row| row % 2 == 1).count();
            assert!((400..600).contains(&odd), "{odd} odd rows of 1000");
        }
    }

    #[test]
    fn a_row_of_another_dimension_is_an_error() {
        let rows = random_rows(16, 4);
        let (params, codebook) = segment_pq_codebook(slices(&rows), 4, 2, 16, None).unwrap();
        for dim in [3, 5] {
            let row = vec![0.0; dim];
            let err = write_pq_row(&mut Vec::new(), params, &codebook, &row).unwrap_err();
            assert!(err.to_string().contains("expected 4"), "{err}");
        }
    }
}
