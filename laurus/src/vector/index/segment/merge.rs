//! The merge of vector index segments that Flat, HNSW and IVF share (Issue
//! #1579).
//!
//! A merge reads every live vector of its source segments, each through the
//! reader of the kind it was written as, and writes the survivors into one
//! new segment, or, for a merge of a whole index, into as many as a limit on
//! their size takes (Issue #630). Until a new segment is written, its vectors
//! are in a temporary file (`row_spool`, Issue #2076). Only how a segment is
//! made of them depends on the index type, so each type's own merge engine
//! (e.g. `hnsw::segment::merge_engine::MergeEngine`) supplies that and leaves
//! the rest to `merge_segments`. Merging every segment of a field as another
//! kind is how `update_field` changes the kind. [`MergeStats`] and
//! [`MergeResult`] are what a merge returns.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::{LaurusError, Result};
use crate::maintenance::deletion::DeletionBitmap;
use crate::storage::Storage;
use crate::vector::core::distance::DistanceMetric;
use crate::vector::index::row::Row;
use crate::vector::index::segment::kind::{LoadedSegment, SegmentKind};
use crate::vector::index::segment::manager::ManagedSegmentInfo;
use crate::vector::index::segment::row_spool::RowSpool;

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

/// The field whose segments are merged.
pub(crate) struct MergeField<'a> {
    /// The storage the segments are in.
    pub(crate) storage: &'a Arc<dyn Storage>,

    /// The kind of the merged segments, and of a source segment that does
    /// not say its own.
    pub(crate) kind: SegmentKind,

    /// The distance metric the vectors are read under.
    pub(crate) distance: DistanceMetric,

    /// The dimension of the vectors.
    pub(crate) dimension: usize,

    /// Whether the merged segments hold the vectors normalized.
    pub(crate) normalize: bool,

    /// The heap that building a segment takes per vector beside the rows,
    /// in bytes, as its writer estimates it.
    pub(crate) build_size: usize,

    /// The most bytes of heap a merged segment may take.
    pub(crate) memory_limit: Option<usize>,
}

impl MergeField<'_> {
    /// Load `segment` through the reader of its kind. The reader filters no
    /// deletions, or the merge could not count them.
    fn load(&self, segment: &ManagedSegmentInfo) -> Result<LoadedSegment> {
        let kind = match segment.kind.as_deref() {
            Some(name) => SegmentKind::of_segment(&segment.segment_id, name)?,
            None => self.kind,
        };
        kind.load(self.storage, &segment.segment_id, self.distance, None)
    }

    /// An empty spool for the vectors of the merged segment `segment_id`.
    fn spool(&self, segment_id: &str) -> Result<RowSpool<'_>> {
        RowSpool::new(
            self.storage.as_ref(),
            format!("{segment_id}{}", self.kind.layout().spool_suffix()),
            self.dimension,
            self.normalize,
        )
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
    field: &MergeField<'_>,
    mut keep: impl FnMut(u64, &str, &[f32]) -> Result<()>,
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
        let source = field.load(segment)?;
        let mut iterator = source.reader.vector_iterator()?;
        while let Some((doc_id, name, vector)) = iterator.next()? {
            if deletions.is_some_and(|bitmap| bitmap.is_deleted(doc_id)) {
                left_out.deletions += 1;
                continue;
            }
            let is_newest = match seen.get_mut(&name) {
                Some(docs) => docs.insert(doc_id),
                None => seen.entry(name.clone()).or_default().insert(doc_id),
            };
            if !is_newest {
                // A newer segment already contributed this key.
                left_out.duplicates += 1;
                continue;
            }
            let rerank = source.rerank.as_ref();
            let exact = rerank.and_then(|pool| pool.get_f32_slice(doc_id, &name));
            keep(doc_id, &name, exact.unwrap_or(&vector.data))?;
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
/// vectors of one merged segment at a time, so the limit also bounds what a
/// merge of any size takes (Issue #630): in a temporary file, 4 bytes per
/// value, and on the heap what [`RowSpool`] and the segment's own structure
/// take per vector, whatever the dimension (Issue #2076). There is one
/// merged segment, an empty one, when nothing is live.
///
/// # Arguments
///
/// * `segments` - The source segments, in any order.
/// * `max_vectors` - The most vectors a merged segment holds; `u64::MAX` to
///   merge into one segment.
/// * `new_segment_id` - Names the next merged segment.
/// * `deletions` - The documents to leave out, if any.
/// * `field` - The field whose segments they are.
/// * `write_segment` - Makes the segment of the given name out of its
///   vectors, in the order they were read, and writes it.
///
/// # Errors
///
/// Returns an error if a source cannot be read, a merged segment cannot be
/// written, it takes more heap than the limit of `field`, or the storage
/// did not keep its vectors as they were. The merged segments written before
/// are left on storage, and so is one written from such vectors.
pub(crate) fn merge_segments(
    segments: Vec<ManagedSegmentInfo>,
    max_vectors: u64,
    mut new_segment_id: impl FnMut() -> String,
    deletions: Option<&DeletionBitmap>,
    field: &MergeField<'_>,
    write_segment: impl Fn(&str, Vec<Row<'_>>) -> Result<()>,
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
    let mut write = |segment_id: String, spool: RowSpool<'_>| -> Result<()> {
        let vector_count = spool.len() as u64;
        let heap_size = spool.heap_size() + spool.len() * field.build_size;
        if let Some(limit) = field.memory_limit.filter(|&limit| heap_size > limit) {
            return Err(LaurusError::ResourceExhausted(format!(
                "Memory usage {heap_size} bytes exceeds limit {limit} bytes"
            )));
        }
        let spooled = spool.finish()?;
        write_segment(&segment_id, spooled.rows())?;
        spooled.verify()?;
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

    let mut segment_id = new_segment_id();
    let mut spool = field.spool(&segment_id)?;
    let left_out = for_each_live_vector(&segments, deletions, field, |doc_id, name, values| {
        // Written only once another vector follows, so the last segment is
        // never empty.
        if spool.len() as u64 >= max_vectors {
            let next_id = new_segment_id();
            let next = field.spool(&next_id)?;
            write(
                std::mem::replace(&mut segment_id, next_id),
                std::mem::replace(&mut spool, next),
            )?;
        }
        spool.push(doc_id, name, values)
    })?;
    write(segment_id, spool)?;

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
    use crate::storage::LoadingMode;
    use crate::storage::file::{FileStorage, FileStorageConfig};
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
    use crate::vector::core::rerank::RerankStorageKind;
    use crate::vector::core::vector::Vector;
    use crate::vector::index::config::{FlatIndexConfig, HnswIndexConfig, IvfIndexConfig};
    use crate::vector::index::flat::reader::FlatVectorIndexReader;
    use crate::vector::index::flat::segment::merge_engine::MergeEngine;
    use crate::vector::index::flat::writer::FlatIndexWriter;
    use crate::vector::index::hnsw::segment::merge_engine::MergeEngine as HnswMergeEngine;
    use crate::vector::index::hnsw::writer::HnswIndexWriter;
    use crate::vector::index::ivf::segment::merge_engine::MergeEngine as IvfMergeEngine;
    use crate::vector::index::ivf::writer::IvfIndexWriter;
    use crate::vector::writer::{VectorIndexWriter, VectorIndexWriterConfig};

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

    /// A storage that maps its files, whose merges keep the vectors in one,
    /// and two that do not, whose merges keep them on the heap (Issue #2076).
    /// The files are in `dir`.
    fn storages(dir: &std::path::Path) -> [(&'static str, Arc<dyn Storage>); 3] {
        let files = |name: &str, use_mmap| -> Arc<dyn Storage> {
            let path = dir.join(name);
            let mut config = FileStorageConfig::new(&path);
            config.use_mmap = use_mmap;
            Arc::new(FileStorage::new(&path, config).unwrap())
        };
        let memory = MemoryStorage::new(MemoryStorageConfig::default());
        let storages: [(_, Arc<dyn Storage>); 3] = [
            ("mapped", files("mapped", true)),
            ("read", files("read", false)),
            ("memory", Arc::new(memory)),
        ];
        let lazy = storages
            .each_ref()
            .map(|(_, s)| s.loading_mode() == LoadingMode::Lazy);
        assert_eq!(lazy, [true, false, false]);
        storages
    }

    /// The files of `storage` that merges keep vectors in.
    fn spools(storage: &Arc<dyn Storage>) -> Vec<String> {
        let mut files = storage.list_files().unwrap();
        files.retain(|file| file.contains(".rows."));
        files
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
        let dir = tempfile::tempdir().unwrap();
        for (case, storage) in storages(dir.path()) {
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

            assert_eq!(result.merged_segment.segment_id, "segment_2", "{case}");
            assert_eq!(result.merged_segment.generation, 5, "{case}");
            assert_eq!(result.merged_segment.vector_count, 3, "{case}");
            assert_eq!(result.merged_segment_ids, ["segment_0", "segment_1"]);
            assert_eq!(result.stats.segments_merged, 2, "{case}");
            assert_eq!(result.stats.vectors_merged, 3, "{case}");
            assert_eq!(result.stats.deletions_removed, 2, "{case}");
            assert_eq!(result.stats.duplicates_removed, 1, "{case}");
            assert_eq!(
                documents(&storage, "segment_2"),
                [(1, 1.0), (3, 3.0), (5, 50.0)],
                "{case}"
            );
            assert!(spools(&storage).is_empty(), "{case}");
        }
    }

    /// Issue #2076: a merge that fails leaves no file with vectors, neither
    /// when it cannot read them all nor when it cannot write the segment.
    #[test]
    fn a_failed_merge_leaves_no_vectors_on_storage() {
        let dir = tempfile::tempdir().unwrap();
        for (case, storage) in storages(dir.path()) {
            let segments = write_sources(
                &storage,
                &[("segment_0", 1, &[(1, 1.0)]), ("segment_1", 2, &[(2, 2.0)])],
            );
            let merge = |config: FlatIndexConfig, limit: Option<usize>| {
                let writer_config = VectorIndexWriterConfig {
                    memory_limit: limit,
                    ..Default::default()
                };
                MergeEngine::new(storage.clone(), config, writer_config)
                    .merge_segments(segments.clone(), "segment_2".to_string())
                    .map(|_| ())
            };

            let other_dimension = FlatIndexConfig {
                dimension: 3,
                ..flat_config()
            };
            let error = merge(other_dimension, None).unwrap_err().to_string();
            assert!(
                error.contains("has dimension 2, expected 3"),
                "{case}: {error}"
            );
            assert!(spools(&storage).is_empty(), "{case}");

            let unsupported = FlatIndexConfig {
                quantization_method:
                    crate::vector::core::quantization::QuantizationMethod::ProductQuantization {
                        subvector_count: 1,
                    },
                ..flat_config()
            };
            merge(unsupported, None).unwrap_err();
            assert!(spools(&storage).is_empty(), "{case}");

            // On the heap, the values of the vectors count, too.
            let ids_alone = 2 * (size_of::<(u64, u32)>() + size_of::<Row<'_>>());
            let error = merge(flat_config(), Some(ids_alone - 1)).unwrap_err();
            assert!(
                matches!(error, LaurusError::ResourceExhausted(_)),
                "{case}: {error}"
            );
            assert!(spools(&storage).is_empty(), "{case}");
            let result = merge(flat_config(), Some(ids_alone));
            assert_eq!(result.is_ok(), case == "mapped", "{case}: {result:?}");
        }
    }

    /// Issue #2076: the limit on the heap counts the graph of an HNSW
    /// segment, as that of a writer does.
    #[test]
    fn the_limit_on_the_heap_counts_the_graph() {
        let dir = tempfile::tempdir().unwrap();
        let [(_, storage), ..] = storages(dir.path());
        write_segment(
            SegmentKind::Hnsw,
            &storage,
            "segment_0",
            (0..100)
                .map(|doc| (doc, "v".to_string(), Vector::new(vec![1.0; DIMENSION])))
                .collect(),
        );
        let merge = |limit| {
            let writer_config = VectorIndexWriterConfig {
                memory_limit: Some(limit),
                ..Default::default()
            };
            let segments = vec![ManagedSegmentInfo::new("segment_0".to_string(), 100, 0, 1)];
            HnswMergeEngine::new(storage.clone(), hnsw(), writer_config)
                .merge_segments(segments, "segment_1".to_string())
        };
        let rows = 100 * (size_of::<(u64, u32)>() + size_of::<Row<'_>>());
        let graph = 100 * HnswIndexWriter::graph_memory_per_vector(hnsw().m);
        let error = merge(rows + graph - 1).unwrap_err();
        assert!(
            matches!(error, LaurusError::ResourceExhausted(_)),
            "{error}"
        );
        merge(rows + graph).unwrap();
    }

    /// Issue #2076: a merge fails when the file does not hold its vectors
    /// any more once the segment is written.
    #[test]
    fn a_merge_fails_when_its_vectors_changed_in_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let [(_, storage), ..] = storages(dir.path());
        let segments = write_sources(&storage, &[("segment_0", 1, &[(1, 1.0), (2, 2.0)])]);
        let field = MergeField {
            storage: &storage,
            kind: SegmentKind::Flat,
            distance: DistanceMetric::Euclidean,
            dimension: 2,
            normalize: false,
            build_size: 0,
            memory_limit: None,
        };
        let spool = dir.path().join("mapped/segment_1.flat.rows.tmp");
        for damage in [false, true] {
            let new_id = || "segment_1".to_string();
            let result = merge_segments(segments.clone(), 9, new_id, None, &field, |_, rows| {
                assert_eq!(rows.len(), 2);
                if damage {
                    let mut file = std::fs::OpenOptions::new().write(true).open(&spool)?;
                    std::io::Write::write_all(&mut file, &[1])?;
                }
                Ok(())
            });
            let error = result.err().map(|e| e.to_string());
            let mismatch = error.as_ref().map(|e| e.contains("checksum mismatch"));
            assert_eq!(mismatch, damage.then_some(true), "{error:?}");
            assert!(spools(&storage).is_empty());
        }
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
        let dir = tempfile::tempdir().unwrap();
        let cases = cases.into_iter().enumerate().flat_map(|(i, case)| {
            let storages = storages(&dir.path().join(i.to_string()));
            storages.map(|storage| (case, storage))
        });
        for ((limit, deleted, counts), (kept, storage)) in cases {
            let case = format!("{kept}, limit {limit}, {deleted:?} deleted");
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
            assert!(spools(&storage).is_empty(), "{case}");
        }
    }

    /// Write `vectors` as the segment `id` of `kind`, through a writer.
    fn write_segment(
        kind: SegmentKind,
        storage: &Arc<dyn Storage>,
        id: &str,
        vectors: Vec<(u64, String, Vector)>,
    ) {
        fn write(mut writer: impl VectorIndexWriter, vectors: Vec<(u64, String, Vector)>) {
            writer.add_vectors(vectors).unwrap();
            writer.finalize().unwrap();
            writer.write().unwrap();
        }
        let (writer_config, storage) = (VectorIndexWriterConfig::default(), storage.clone());
        match kind {
            SegmentKind::Flat => write(
                FlatIndexWriter::with_storage(flat(), writer_config, id, storage).unwrap(),
                vectors,
            ),
            SegmentKind::Hnsw => write(
                HnswIndexWriter::with_storage(hnsw(), writer_config, id, storage).unwrap(),
                vectors,
            ),
            SegmentKind::Ivf => write(
                IvfIndexWriter::with_storage(ivf(), writer_config, id, storage).unwrap(),
                vectors,
            ),
        }
    }

    const DIMENSION: usize = 8;

    fn flat() -> FlatIndexConfig {
        FlatIndexConfig {
            dimension: DIMENSION,
            rerank_storage: Some(RerankStorageKind::F32),
            ..Default::default()
        }
    }

    fn hnsw() -> HnswIndexConfig {
        HnswIndexConfig {
            dimension: DIMENSION,
            rerank_storage: Some(RerankStorageKind::F32),
            ..Default::default()
        }
    }

    fn ivf() -> IvfIndexConfig {
        IvfIndexConfig {
            dimension: DIMENSION,
            n_clusters: 10,
            rerank_storage: Some(RerankStorageKind::F32),
            ..Default::default()
        }
    }

    /// Issue #2076: a merge writes, byte for byte, the segment that a writer
    /// makes of the same vectors in the same order, whether it keeps them in
    /// a file or on the heap. That holds for a document with two fields,
    /// too, of which HNSW keeps the last one.
    #[test]
    fn a_merge_writes_what_a_writer_writes() {
        assert!(flat().normalize_vectors && hnsw().normalize_vectors && ivf().normalize_vectors);
        let vector = |doc: u64, field: &str| {
            let value = |i: usize| ((doc * 31 + i as u64 * 17 + field.len() as u64) as f32).sin();
            let vector = Vector::new((0..DIMENSION).map(value).collect());
            (doc, field.to_string(), vector)
        };
        let old: Vec<_> = (0..700).map(|doc| vector(doc, "field")).collect();
        let new: Vec<_> = (690..1500).map(|doc| vector(doc, "f")).collect();

        // A graph depends on the threads that build it.
        let one_thread = rayon::ThreadPoolBuilder::new().num_threads(1).build();
        let one_thread = one_thread.unwrap();
        let dir = tempfile::tempdir().unwrap();
        for (case, storage) in storages(dir.path()) {
            for kind in SegmentKind::ALL {
                let case = format!("{case}, {kind:?}");
                let [older, newer, merged, written] =
                    ["older", "newer", "merged", "written"].map(|id| format!("{kind:?}_{id}"));
                write_segment(kind, &storage, &older, old.clone());
                write_segment(kind, &storage, &newer, new.clone());
                let segments = vec![
                    ManagedSegmentInfo::new(older, old.len() as u64, 0, 1),
                    ManagedSegmentInfo::new(newer, new.len() as u64, 0, 2),
                ];
                let (storage_of, writer_config) =
                    (storage.clone(), VectorIndexWriterConfig::default());
                one_thread
                    .install(|| match kind {
                        SegmentKind::Flat => MergeEngine::new(storage_of, flat(), writer_config)
                            .merge_segments(segments, merged.clone()),
                        SegmentKind::Hnsw => {
                            HnswMergeEngine::new(storage_of, hnsw(), writer_config)
                                .merge_segments(segments, merged.clone())
                        }
                        SegmentKind::Ivf => IvfMergeEngine::new(storage_of, ivf(), writer_config)
                            .merge_segments(segments, merged.clone()),
                    })
                    .unwrap();

                // What the merge reads: the newest first, normalized once.
                let mut read: Vec<_> = new.iter().chain(&old).cloned().collect();
                read.iter_mut()
                    .for_each(|(_, _, vector)| vector.normalize());
                one_thread.install(|| write_segment(kind, &storage, &written, read));

                let bytes = |id: &str, suffix: &str| {
                    let mut bytes = Vec::new();
                    let mut input = storage.open_input(&format!("{id}{suffix}")).unwrap();
                    std::io::Read::read_to_end(&mut input, &mut bytes).unwrap();
                    bytes
                };
                let layout = kind.layout();
                for suffix in [layout.primary, layout.sidecars[0]] {
                    assert!(
                        bytes(&merged, suffix) == bytes(&written, suffix),
                        "{case}: {suffix}"
                    );
                }
            }
        }
    }
}
