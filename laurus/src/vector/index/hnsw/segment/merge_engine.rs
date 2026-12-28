//! Merge engine for HNSW vector index segments.
//!
//! The merge is the one Flat, HNSW and IVF share, in
//! [`crate::vector::index::segment::merge`]; this engine supplies
//! `HnswIndexWriter::write_rows`, which builds a new graph over the live
//! vectors of the sources and writes the segment.

use std::sync::Arc;

use crate::error::Result;
use crate::storage::Storage;

use crate::vector::index::segment::kind::SegmentKind;
use crate::vector::index::segment::manager::ManagedSegmentInfo;
use crate::vector::index::segment::merge::{self, MergeField, MergeOutput, MergeResult};

use crate::maintenance::deletion::DeletionBitmap;
use crate::vector::index::config::HnswIndexConfig;
use crate::vector::index::hnsw::writer::HnswIndexWriter;
use crate::vector::writer::VectorIndexWriterConfig;

/// Engine for merging vector index segments.
pub struct MergeEngine {
    storage: Arc<dyn Storage>,
    index_config: HnswIndexConfig,
    writer_config: VectorIndexWriterConfig,
    deletion_bitmap: Option<Arc<DeletionBitmap>>,
}

impl MergeEngine {
    /// Create a new merge engine.
    pub fn new(
        storage: Arc<dyn Storage>,
        index_config: HnswIndexConfig,
        writer_config: VectorIndexWriterConfig,
    ) -> Self {
        Self {
            storage,
            index_config,
            writer_config,
            deletion_bitmap: None,
        }
    }

    /// Set deletion bitmap for filtering deleted vectors during merge.
    pub fn set_deletion_bitmap(&mut self, bitmap: Arc<DeletionBitmap>) {
        self.deletion_bitmap = Some(bitmap);
    }

    /// Merge multiple segments into a single segment.
    ///
    /// Reads every live vector from the source segments (deletion-filtered
    /// via the configured bitmap, losslessly sourced from the f32 rerank
    /// sidecar when present — Issue #795), deduplicates cross-segment
    /// duplicates of the same `(doc_id, field)` with **newest-generation
    /// wins** semantics (Issue #880 — same-id upserts replayed from the WAL
    /// land in newer segments and must shadow the stale copies), and writes
    /// the survivors into a new segment.
    pub fn merge_segments(
        &self,
        segments: Vec<ManagedSegmentInfo>,
        new_segment_id: String,
    ) -> Result<MergeResult> {
        self.merge_segments_up_to(segments, u64::MAX, || new_segment_id.clone())?
            .into_single()
    }

    /// Merge multiple segments into segments of at most `max_vectors`
    /// vectors, each named by `new_segment_id` (Issue #630); otherwise as
    /// [`Self::merge_segments`].
    pub(crate) fn merge_segments_up_to(
        &self,
        segments: Vec<ManagedSegmentInfo>,
        max_vectors: u64,
        new_segment_id: impl FnMut() -> String,
    ) -> Result<MergeOutput> {
        merge::merge_segments(
            segments,
            max_vectors,
            new_segment_id,
            self.deletion_bitmap.as_deref(),
            &MergeField {
                storage: &self.storage,
                kind: SegmentKind::Hnsw,
                distance: self.index_config.distance_metric,
                dimension: self.index_config.dimension,
                normalize: self.index_config.normalize_vectors,
                build_size: HnswIndexWriter::graph_memory_per_vector(self.index_config.m),
                memory_limit: self.writer_config.memory_limit,
            },
            |segment_id, rows| {
                HnswIndexWriter::write_rows(
                    self.storage.as_ref(),
                    segment_id,
                    &self.index_config,
                    rows,
                )
            },
        )
    }

    /// Get storage reference.
    pub fn storage(&self) -> &Arc<dyn Storage> {
        &self.storage
    }
}
