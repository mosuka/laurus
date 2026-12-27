//! The merge of vector index segments that Flat, HNSW and IVF share (Issue
//! #1579).
//!
//! A merge reads every live vector of its source segments, each through the
//! reader of the kind it was written as, and writes the survivors into one
//! new segment, or, for a merge of a whole index, into as many as a limit on
//! their size takes (Issue #630). Only the writer of a new segment depends on
//! the index type, so each type's own merge engine (e.g.
//! `hnsw::segment::merge_engine::MergeEngine`) supplies it and leaves the
//! rest to `merge_segments`. Merging every segment of a field as another
//! kind is how `update_field` changes the kind. [`MergeStats`] and
//! [`MergeResult`] are what a merge returns.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::{LaurusError, Result};
use crate::maintenance::deletion::DeletionBitmap;
use crate::storage::Storage;
use crate::vector::core::distance::DistanceMetric;
use crate::vector::core::vector::Vector;
use crate::vector::index::segment::kind::{LoadedSegment, SegmentKind};
use crate::vector::index::segment::manager::ManagedSegmentInfo;
use crate::vector::writer::VectorIndexWriter;

/// Statistics about a merge operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MergeStats {
    /// Number of segments merged.
    pub segments_merged: u32,

    /// Number of vectors in merged segment.
    pub vectors_merged: u64,

    /// Number of deleted vectors removed.
    pub deletions_removed: u64,

    /// Number of stale cross-segment duplicates removed — copies of a
    /// `(doc_id, field)` key shadowed by a newer segment's copy
    /// (Issue #880). Defaults to 0 when deserializing older stats.
    #[serde(default)]
    pub duplicates_removed: u64,

    /// Time taken for merge (in milliseconds).
    pub merge_time_ms: u64,

    /// Size of merged segment (in bytes).
    pub merged_size_bytes: u64,
}

impl MergeStats {
    /// Create new merge stats.
    pub fn new() -> Self {
        Self {
            segments_merged: 0,
            vectors_merged: 0,
            deletions_removed: 0,
            duplicates_removed: 0,
            merge_time_ms: 0,
            merged_size_bytes: 0,
        }
    }

    /// Calculate compression ratio.
    pub fn compression_ratio(&self) -> f64 {
        if self.vectors_merged == 0 {
            return 1.0;
        }
        1.0 - (self.deletions_removed as f64 / self.vectors_merged as f64)
    }
}

impl Default for MergeStats {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of a merge operation.
#[derive(Debug, Clone)]
pub struct MergeResult {
    /// Information about the new merged segment.
    pub merged_segment: ManagedSegmentInfo,

    /// Statistics about the merge.
    pub stats: MergeStats,

    /// IDs of segments that were merged.
    pub merged_segment_ids: Vec<String>,
}

/// Where a merge reads its source segments, and as what.
pub(crate) struct MergeSources<'a> {
    /// The storage the segments are in.
    pub(crate) storage: &'a Arc<dyn Storage>,

    /// The kind of a segment that does not say its own.
    pub(crate) kind: SegmentKind,

    /// The distance metric the vectors are read under.
    pub(crate) distance: DistanceMetric,
}

impl MergeSources<'_> {
    /// Load `segment` through the reader of its kind. The reader filters no
    /// deletions, or the merge could not count them.
    fn load(&self, segment: &ManagedSegmentInfo) -> Result<LoadedSegment> {
        let kind = match segment.kind.as_deref() {
            Some(name) => SegmentKind::of_segment(&segment.segment_id, name)?,
            None => self.kind,
        };
        kind.load(self.storage, &segment.segment_id, self.distance, None)
    }
}

/// The copies in a merge's source segments that the merged segments leave
/// out.
struct LeftOut {
    deletions: u64,
    duplicates: u64,
}

/// Pass every live vector of `segments` to `keep`, the newest generation
/// first.
///
/// A vector of a document `deletions` marks is left out, and so is a copy of
/// a `(doc_id, field)` that a newer segment holds (Issue #880: a same-id
/// upsert replayed from the WAL lands in a newer segment and must shadow the
/// stale copy).
///
/// A segment's f32 rerank sidecar is preferred over the iterator's value,
/// which is decoded from the quantized one, so a merge does not bake a round
/// of quantization error into the merged segment (Issues #795, #1348). It is
/// addressed by `(doc_id, field)`, never by the iterator's position. Without
/// a sidecar (none configured, or a segment written before it was), the
/// decoded value is the best there is.
fn for_each_live_vector(
    segments: &[ManagedSegmentInfo],
    deletions: Option<&DeletionBitmap>,
    sources: &MergeSources<'_>,
    mut keep: impl FnMut((u64, String, Vector)) -> Result<()>,
) -> Result<LeftOut> {
    let mut left_out = LeftOut {
        deletions: 0,
        duplicates: 0,
    };

    // Newest generation FIRST, so the first occurrence of a
    // `(doc_id, field)` key is the authoritative (newest) copy and every
    // later one is a stale duplicate (Issue #880).
    let mut newest_first: Vec<&ManagedSegmentInfo> = segments.iter().collect();
    newest_first.sort_by_key(|s| std::cmp::Reverse(s.generation));
    // By field, so that a document costs its id alone: this holds every
    // document of the merge, whatever the limit on a merged segment.
    let mut seen: HashMap<String, HashSet<u64>> = HashMap::new();

    for segment in newest_first {
        let source = sources.load(segment)?;
        let mut iterator = source.reader.vector_iterator()?;
        while let Some((doc_id, field, vector)) = iterator.next()? {
            if deletions.is_some_and(|bitmap| bitmap.is_deleted(doc_id)) {
                left_out.deletions += 1;
                continue;
            }
            let is_newest = match seen.get_mut(&field) {
                Some(docs) => docs.insert(doc_id),
                None => seen.entry(field.clone()).or_default().insert(doc_id),
            };
            if !is_newest {
                // A newer segment already contributed this key.
                left_out.duplicates += 1;
                continue;
            }
            let vector = match source
                .rerank
                .as_ref()
                .and_then(|pool| pool.get_f32_slice(doc_id, &field))
            {
                Some(f32_vector) => Vector::new(f32_vector.to_vec()),
                None => vector,
            };
            keep((doc_id, field, vector))?;
        }
    }
    Ok(left_out)
}

/// What [`merge_segments`] wrote.
pub(crate) struct MergeOutput {
    /// The merged segments, at least one. No two hold a copy of the same
    /// `(doc_id, field)`.
    pub(crate) merged: Vec<ManagedSegmentInfo>,

    /// Statistics about the merge.
    stats: MergeStats,

    /// The ids of the source segments.
    source_ids: Vec<String>,
}

impl MergeOutput {
    /// The result of a merge without a limit, which writes one segment.
    ///
    /// # Errors
    ///
    /// Returns an error if the merge wrote several.
    pub(crate) fn into_single(self) -> Result<MergeResult> {
        let [merged_segment] = <[_; 1]>::try_from(self.merged).map_err(|merged| {
            LaurusError::internal(format!("a merge into one segment wrote {}", merged.len()))
        })?;
        Ok(MergeResult {
            merged_segment,
            stats: self.stats,
            merged_segment_ids: self.source_ids,
        })
    }
}

/// Merge `segments` into new segments of at most `max_vectors` vectors,
/// without the documents `deletions` marks.
///
/// Every merged segment but the last holds `max_vectors`. A merge holds the
/// vectors of one merged segment in memory at a time, so the limit also
/// bounds what a merge of any size takes (Issue #630). There is one merged
/// segment, an empty one, when nothing is live.
///
/// # Arguments
///
/// * `segments` - The source segments, in any order.
/// * `max_vectors` - The most vectors a merged segment holds; `u64::MAX` to
///   merge into one segment.
/// * `new_segment_id` - Names the next merged segment.
/// * `deletions` - The documents to leave out, if any.
/// * `sources` - Where and as what to read the source segments.
/// * `new_writer` - Creates the empty writer of a merged segment, called
///   once the vectors of that segment have been read.
///
/// # Errors
///
/// Returns an error if a source cannot be read or a merged segment cannot
/// be written. The merged segments written before are left on storage.
pub(crate) fn merge_segments<W: VectorIndexWriter>(
    segments: Vec<ManagedSegmentInfo>,
    max_vectors: u64,
    mut new_segment_id: impl FnMut() -> String,
    deletions: Option<&DeletionBitmap>,
    sources: &MergeSources<'_>,
    new_writer: impl Fn(&str) -> Result<W>,
) -> Result<MergeOutput> {
    let start_time = crate::util::time::Timer::now();

    // The merged output represents data no newer than its newest source, so
    // it inherits max(source generations) — NOT max+1 (Issue #880): with +1
    // a merge over non-adjacent sources would out-rank untouched newer
    // segments, laundering a stale copy from an old source above a
    // genuinely newer one under the newest-generation-wins dedup.
    // Generations are unique (stamped max+1 at flush) and the sources are
    // removed with the merge, so inheriting the maximum cannot collide with
    // a live segment. The merged segments of one merge share it: no two
    // hold a copy of the same key, so none has to win over another.
    let generation = segments.iter().map(|s| s.generation).max().unwrap_or(0);

    let mut merged = Vec::new();
    let mut write = |vectors: Vec<(u64, String, Vector)>| -> Result<()> {
        let segment_id = new_segment_id();
        let vector_count = vectors.len() as u64;
        // Issue #636: move instead of clone -- the vectors are not read
        // again after this call, and merges are routine under
        // segment-per-commit's tiered policy rather than rare full rewrites,
        // so the clone's peak-memory doubling recurs on every merge instead
        // of occasionally.
        let mut writer = new_writer(&segment_id)?;
        writer.add_vectors(vectors)?;
        writer.finalize()?;
        writer.write()?;
        merged.push(ManagedSegmentInfo {
            segment_id,
            vector_count,
            vector_offset: 0,
            generation,
            // Dummy estimate; measured from storage when published.
            size_bytes: vector_count * 128,
            // The manager that publishes the merge makes it one of its own
            // kind.
            kind: None,
        });
        Ok(())
    };

    let mut vectors = Vec::new();
    let left_out = for_each_live_vector(&segments, deletions, sources, |vector| {
        // Written only once another vector follows, so the last segment is
        // never empty.
        if vectors.len() as u64 >= max_vectors {
            write(std::mem::take(&mut vectors))?;
        }
        vectors.push(vector);
        Ok(())
    })?;
    write(vectors)?;

    Ok(MergeOutput {
        stats: MergeStats {
            segments_merged: segments.len() as u32,
            vectors_merged: merged.iter().map(|s| s.vector_count).sum(),
            deletions_removed: left_out.deletions,
            duplicates_removed: left_out.duplicates,
            merge_time_ms: start_time.elapsed_ms(),
            merged_size_bytes: merged.iter().map(|s| s.size_bytes).sum(),
        },
        merged,
        source_ids: segments.into_iter().map(|s| s.segment_id).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
    use crate::vector::core::rerank::RerankStorageKind;
    use crate::vector::index::config::FlatIndexConfig;
    use crate::vector::index::flat::reader::FlatVectorIndexReader;
    use crate::vector::index::flat::segment::merge_engine::MergeEngine;
    use crate::vector::index::flat::writer::FlatIndexWriter;
    use crate::vector::writer::VectorIndexWriterConfig;

    #[test]
    fn test_merge_stats() {
        let stats = MergeStats {
            segments_merged: 3,
            vectors_merged: 1000,
            deletions_removed: 200,
            duplicates_removed: 0,
            merge_time_ms: 100,
            merged_size_bytes: 102400,
        };

        assert_eq!(stats.compression_ratio(), 0.8);
    }

    fn flat_config() -> FlatIndexConfig {
        FlatIndexConfig {
            dimension: 2,
            distance_metric: DistanceMetric::Euclidean,
            normalize_vectors: false,
            rerank_storage: Some(RerankStorageKind::F32),
            ..Default::default()
        }
    }

    /// A source segment: its id, its generation, and its documents, each
    /// with the `x` of its vector `[x, 1]`.
    type Source<'a> = (&'a str, u64, &'a [(u64, f32)]);

    /// Write a Flat segment for each of `sources` and return their infos.
    fn write_sources(storage: &Arc<dyn Storage>, sources: &[Source]) -> Vec<ManagedSegmentInfo> {
        let write = |&(id, generation, docs): &Source| {
            let mut writer = FlatIndexWriter::with_storage(
                flat_config(),
                VectorIndexWriterConfig::default(),
                id,
                storage.clone(),
            )
            .unwrap();
            let vectors = docs
                .iter()
                .map(|&(doc, x)| (doc, "v".to_string(), Vector::new(vec![x, 1.0])))
                .collect();
            writer.add_vectors(vectors).unwrap();
            writer.finalize().unwrap();
            writer.write().unwrap();
            ManagedSegmentInfo::new(id.to_string(), docs.len() as u64, 0, generation)
        };
        sources.iter().map(write).collect()
    }

    /// The documents of segment `id`, each with its `x`, in id order.
    fn documents(storage: &Arc<dyn Storage>, id: &str) -> Vec<(u64, f32)> {
        let reader =
            FlatVectorIndexReader::load(storage.clone(), id, DistanceMetric::Euclidean).unwrap();
        let pool = reader.rerank_storage().unwrap();
        (1..=9)
            .filter_map(|doc| pool.get_f32_slice(doc, "v").map(|v| (doc, v[0])))
            .collect()
    }

    /// An engine that leaves the documents `deleted` out.
    fn engine(storage: &Arc<dyn Storage>, deleted: &[u64]) -> MergeEngine {
        let deletions = DeletionBitmap::new("index".to_string(), 0, u64::MAX - 1);
        for &doc in deleted {
            assert!(deletions.delete_document(doc).unwrap());
        }
        let mut engine = MergeEngine::new(
            storage.clone(),
            flat_config(),
            VectorIndexWriterConfig::default(),
        );
        engine.set_deletion_bitmap(Arc::new(deletions));
        engine
    }

    /// The merged segment takes the generation of its newest source, neither
    /// above it nor below (Issue #880), and the result counts what the merge
    /// left out.
    #[test]
    fn a_merge_takes_its_newest_generation_and_counts_what_it_left_out() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        // Listed the older first.
        let segments = write_sources(
            &storage,
            &[
                ("segment_0", 2, &[(3, 30.0), (4, 40.0), (5, 50.0)]),
                ("segment_1", 5, &[(1, 1.0), (2, 2.0), (3, 3.0)]),
            ],
        );

        let result = engine(&storage, &[2, 4])
            .merge_segments(segments, "segment_2".to_string())
            .unwrap();

        assert_eq!(result.merged_segment.segment_id, "segment_2");
        assert_eq!(result.merged_segment.generation, 5);
        assert_eq!(result.merged_segment.vector_count, 3);
        assert_eq!(result.merged_segment_ids, ["segment_0", "segment_1"]);
        assert_eq!(result.stats.segments_merged, 2);
        assert_eq!(result.stats.vectors_merged, 3);
        assert_eq!(result.stats.deletions_removed, 2);
        assert_eq!(result.stats.duplicates_removed, 1);
        assert_eq!(
            documents(&storage, "segment_2"),
            [(1, 1.0), (3, 3.0), (5, 50.0)]
        );
    }

    /// Issue #630: a merge with a limit fills one segment after another, all
    /// of the newest source's generation. A document whose newest copy is in
    /// a segment already written is not written again from an older source,
    /// and no segment is empty unless nothing is live.
    #[test]
    fn a_merge_with_a_limit_splits_its_output() {
        let live = [
            (1, 10.0),
            (2, 2.0),
            (3, 3.0),
            (4, 40.0),
            (5, 50.0),
            (7, 7.0),
        ];
        let cases: [(u64, &[u64], &[u64]); 7] = [
            (1, &[6], &[1, 1, 1, 1, 1, 1]),
            (2, &[6], &[2, 2, 2]),
            (4, &[6], &[4, 2]),
            (5, &[6], &[5, 1]),
            (6, &[6], &[6]),
            (u64::MAX, &[6], &[6]),
            (2, &[1, 2, 3, 4, 5, 6, 7], &[0]),
        ];
        for (limit, deleted, counts) in cases {
            let case = format!("limit {limit}, {deleted:?} deleted");
            let storage: Arc<dyn Storage> =
                Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let old = [(1, 10.0), (2, 20.0), (3, 30.0), (4, 40.0), (5, 50.0)];
            let new = [(2, 2.0), (3, 3.0), (6, 6.0), (7, 7.0)];
            let segments =
                write_sources(&storage, &[("segment_0", 2, &old), ("segment_1", 5, &new)]);

            let mut id = 1;
            let output = engine(&storage, deleted)
                .merge_segments_up_to(segments, limit, || {
                    id += 1;
                    format!("segment_{id}")
                })
                .unwrap();

            let written: Vec<u64> = output.merged.iter().map(|s| s.vector_count).collect();
            assert_eq!(written, counts, "{case}");
            assert_eq!(id, 1 + counts.len(), "{case}: an id a segment");
            let mut all = Vec::new();
            for segment in &output.merged {
                assert_eq!(segment.generation, 5, "{case}");
                let docs = documents(&storage, &segment.segment_id);
                assert_eq!(docs.len() as u64, segment.vector_count, "{case}");
                all.extend(docs);
            }
            all.sort_by_key(|&(doc, _)| doc);
            let expected: &[(u64, f32)] = if counts == [0] { &[] } else { &live };
            assert_eq!(all, expected, "{case}");
            assert_eq!(output.stats.vectors_merged, all.len() as u64, "{case}");
        }
    }
}
