//! Merge engine for IVF vector index segments.
//!
//! The merge is the one Flat, HNSW and IVF share, in
//! [`crate::vector::index::segment::merge`]; this engine supplies
//! `IvfIndexWriter::write_rows`.
//!
//! Unlike Flat/HNSW, an IVF segment's inverted-list structure is meaningless
//! across a merge — cluster ids are assigned independently per segment (each
//! trains its own centroids from adaptive K over its own buffer, Issue #889),
//! so there is no way to reconcile cluster `i` in one source with cluster `i`
//! in another. A merge therefore discards every source's inverted lists
//! entirely, takes the live vectors of all of them, as Flat's merge does, and
//! clusters them from scratch, with the code that a flush uses. The number of
//! clusters follows the number of merged vectors, up to the `n_clusters` of
//! the schema (Issue #889), and is zero for a segment without a vector.

use std::sync::Arc;

use crate::error::Result;
use crate::storage::Storage;

use crate::vector::index::segment::kind::SegmentKind;
use crate::vector::index::segment::manager::ManagedSegmentInfo;
use crate::vector::index::segment::merge::{self, MergeField, MergeOutput, MergeResult};

use crate::maintenance::deletion::DeletionBitmap;
use crate::vector::index::config::IvfIndexConfig;
use crate::vector::index::ivf::writer::IvfIndexWriter;
use crate::vector::writer::VectorIndexWriterConfig;

/// Engine for merging IVF vector index segments.
pub struct MergeEngine {
    storage: Arc<dyn Storage>,
    index_config: IvfIndexConfig,
    writer_config: VectorIndexWriterConfig,
    deletion_bitmap: Option<Arc<DeletionBitmap>>,
}

impl MergeEngine {
    /// Create a new merge engine.
    pub fn new(
        storage: Arc<dyn Storage>,
        index_config: IvfIndexConfig,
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

    /// Merge multiple segments into a single, freshly-reclustered segment.
    ///
    /// Reads every live vector from the source segments (deletion-filtered
    /// via the configured bitmap), deduplicates cross-segment duplicates of
    /// the same `(doc_id, field)` with **newest-generation wins** semantics
    /// (same reasoning as Issue #880 for Flat/HNSW), then trains a fresh set
    /// of centroids over the deduplicated union and rebuilds the inverted
    /// lists from scratch — the per-segment cluster ids being merged carry
    /// no cross-segment meaning, so there is nothing to reconcile.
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
                kind: SegmentKind::Ivf,
                distance: self.index_config.distance_metric,
                dimension: self.index_config.dimension,
                normalize: self.index_config.normalize_vectors,
                // Its rows are nearly all it takes.
                build_size: 0,
                memory_limit: self.writer_config.memory_limit,
            },
            |segment_id, rows| {
                IvfIndexWriter::write_rows(
                    self.storage.as_ref(),
                    segment_id,
                    &self.index_config,
                    self.writer_config.parallel_build,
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
