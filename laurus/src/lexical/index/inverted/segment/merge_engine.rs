//! Merge engine for combining segments efficiently.
//!
//! This module provides the core functionality for merging multiple segments
//! into a single optimized segment with proper handling of deletions and updates.

use std::collections::HashMap;
use std::sync::Arc;

use ahash::{AHashMap, AHashSet};
use roaring::RoaringTreemap;

use crate::analysis::analyzer::analyzer::Analyzer;
use crate::analysis::analyzer::standard::StandardAnalyzer;
use crate::error::{LaurusError, Result};
use crate::lexical::core::analyzed::{AnalyzedDocument, AnalyzedTerm, field_length_from_terms};
use crate::lexical::core::field::FieldOption;
use crate::lexical::index::inverted::reader::SegmentReader;
use crate::lexical::index::inverted::segment::SegmentInfo;
use crate::lexical::index::inverted::segment::{ManagedSegmentInfo, MergeCandidate, MergeStrategy};
use crate::lexical::index::inverted::writer::{
    DEFAULT_SEGMENT_PREFIX, InvertedIndexWriter, InvertedIndexWriterConfig,
    analyze_field_value_for, highlight_offsets_for, readings_for,
};
use crate::lexical::index::structures::aabb::AABB;
use crate::lexical::index::structures::doc_id_set::read_doc_id_set;
use crate::lexical::index::structures::highlight_offsets::HighlightOffsetsReader;
use crate::lexical::index::structures::visitor::{CellRelation, IntersectVisitor};
use crate::storage::Storage;

/// Configuration for merge operations.
#[derive(Debug, Clone)]
pub struct MergeConfig {
    /// Write the merged segment as a compound `.cfs` container (#554).
    ///
    /// Set from the owning index's `use_compound`, so the merged output
    /// follows the same layout as fresh flushes.
    pub use_compound: bool,

    /// Verify integrity after merge.
    pub verify_after_merge: bool,

    /// The current schema's per-field `doc_values` setting, keyed by
    /// field name (Issue #1047).
    ///
    /// Unlike term positions (which are detected from what a source
    /// segment already has on disk, since a discarded position cannot be
    /// recovered -- see [`Self::default_doc_values`]'s doc comment for
    /// why this is deliberately different), DocValues columns can always
    /// be regenerated from `stored_fields`. So the CURRENT schema wins
    /// here: a field this map declares is written (or not) according to
    /// the schema regardless of what any source segment happened to have.
    /// Only a field this map does *not* mention falls back to detecting
    /// each source segment's existing column.
    ///
    /// Populated by the caller from the owning index's `config.fields` +
    /// `extra_fields` (`InvertedIndex::merge_segment_set` /
    /// `InvertedIndex::rebuild_field`); empty for a bare
    /// `MergeConfig::default()`, which makes every field fall through to
    /// pure detection, then [`Self::default_doc_values`].
    pub field_doc_values: HashMap<String, bool>,

    /// The current schema's per-field `highlight_offsets` setting, keyed by
    /// field name (Issue #596).
    ///
    /// A merge copies the `.hlo` records its source segments have, without
    /// analyzing anything, except for a field this map sets to `false`,
    /// whose records it drops: the schema turned the option off, which
    /// needs no rebuild. A field the map does not mention keeps whatever
    /// records the sources have. A field rebuild sets its target field
    /// separately, from the target option.
    ///
    /// Populated by the caller from the owning index's fields, as
    /// [`Self::field_doc_values`] is; empty for a bare
    /// `MergeConfig::default()`.
    pub field_highlight_offsets: HashMap<String, bool>,

    /// Per-field "does the current schema record this field's readings"
    /// (Issue #2019), as [`Self::field_highlight_offsets`] is for the
    /// `.hlo` records: a merge adds up the reading counts of its sources
    /// for every field except one this map sets to `false`. A field rebuild
    /// sets its target field separately, from the target option.
    ///
    /// Populated by the caller from the owning index's fields; empty for a
    /// bare `MergeConfig::default()`.
    pub field_readings: HashMap<String, bool>,

    /// Index-wide default for whether a field's value is written to
    /// DocValues, used only for a field neither `field_doc_values` nor
    /// per-segment detection resolves (i.e. no source segment ever had a
    /// candidate value for it at all -- so this is rarely, if ever,
    /// actually consulted). Mirrors
    /// [`InvertedIndexConfig::store_doc_values`](crate::lexical::index::config::InvertedIndexConfig::store_doc_values).
    pub default_doc_values: bool,

    /// The index analyzer, handed to every source `SegmentReader` so the
    /// `.post`-less scan fallback the replay may take analyzes stored values
    /// like the writer did (Issue #1196), and set on every writer the
    /// replay writes into (Issue #1819). `None` (the `Default`) leaves the
    /// fallback on `StandardAnalyzer`, and builds one for each such writer.
    /// Not to be confused with the *target field's* new analyzer that
    /// `rebuild_field_across_segments` takes as a parameter.
    pub index_analyzer: Option<Arc<dyn Analyzer>>,

    /// Soft budget (bytes) for a single output segment's buffered memory
    /// during `MergeEngine::perform_merge` (Issue #1164).
    ///
    /// Checked only at source-segment boundaries, after each source has
    /// been fully replayed: when the writer's estimated buffered memory
    /// (`InvertedIndexWriter::buffered_memory_usage`) reaches this budget
    /// and sources remain, the current bucket is flushed and a fresh writer
    /// takes over for the rest. This bounds the writer's own buffer only --
    /// it does not bound BKD write spikes, the one DocValues column a flush
    /// builds at a time, or the per-source-segment
    /// `replay_segment_into_writer` Pass 1 / stored-document-cache floor,
    /// so it is a best-effort reduction in
    /// peak memory, not a hard ceiling. `usize::MAX` (the default) always
    /// produces exactly one output segment, matching every merge path's
    /// behavior before this field existed.
    pub max_merge_buffer_memory: usize,
}

impl Default for MergeConfig {
    fn default() -> Self {
        MergeConfig {
            use_compound: crate::lexical::index::inverted::compound::default_use_compound(),
            verify_after_merge: true,
            field_doc_values: HashMap::new(),
            field_highlight_offsets: HashMap::new(),
            field_readings: HashMap::new(),
            default_doc_values: true,
            index_analyzer: None,
            max_merge_buffer_memory: usize::MAX,
        }
    }
}

/// Statistics about a merge operation.
#[derive(Debug, Clone, Default)]
pub struct MergeStats {
    /// Number of segments merged.
    pub segments_merged: usize,

    /// Number of documents processed.
    pub docs_processed: u64,

    /// Number of deleted documents removed.
    pub deleted_docs_removed: u64,

    /// Size before merge (in bytes).
    pub size_before: u64,

    /// Size after merge (in bytes).
    pub size_after: u64,

    /// Time taken for merge (in milliseconds).
    pub merge_time_ms: u64,

    /// Compression ratio achieved.
    pub compression_ratio: f64,

    /// Terms merged.
    pub terms_merged: u64,

    /// Postings merged.
    pub postings_merged: u64,

    /// Shard ID for the merged segment.
    pub shard_id: u16,
}

impl MergeStats {
    /// Calculate space savings percentage.
    pub fn space_savings(&self) -> f64 {
        if self.size_before == 0 {
            0.0
        } else {
            ((self.size_before - self.size_after) as f64 / self.size_before as f64) * 100.0
        }
    }
}

/// Result of a merge operation.
#[derive(Debug)]
pub struct MergeResult {
    /// Information about the new merged segment.
    pub new_segment: ManagedSegmentInfo,

    /// Statistics about the merge operation.
    pub stats: MergeStats,

    /// File paths of the new segment.
    pub file_paths: Vec<String>,
}

/// What a field rewrite does with the rewritten field's stored value (see
/// `MergeEngine::reconstruct_segment_with_field_override`).
#[derive(Debug, Clone, Copy)]
enum TargetValue<'a> {
    /// Convert it to this option, the field's new one: a rebuild for
    /// `Engine::update_field` (Issue #1683).
    CoerceTo(&'a crate::engine::schema::FieldOption),
    /// Drop it: `delete_field` discards the field (Issue #1546).
    Discard,
}

/// The longest `{:?}` of a value an error quotes, in characters.
const QUOTED_VALUE_CHARS: usize = 200;

/// Convert `document`'s stored value of `field`, if it has one, to `option`
/// in place, as a rebuild does before it writes the value back and analyzes
/// it (Issue #1683). A value that becomes no value (an empty array, for a
/// single-valued `option`) is removed.
///
/// # Arguments
///
/// * `document` - A live document read back from the segment.
/// * `field` - The field being rebuilt.
/// * `option` - The field's new option.
/// * `doc_id` - The document's internal id, named in the error when the
///   document has no `_id`.
///
/// # Errors
///
/// Returns [`LaurusError::InvalidArgument`] when `option` cannot take the
/// value, naming the field, the document's `_id` and the value, and saying
/// why.
fn coerce_target_value(
    document: &mut crate::lexical::core::document::Document,
    field: &str,
    option: &crate::engine::schema::FieldOption,
    doc_id: u64,
) -> Result<()> {
    let Some(slot) = document.fields.get_mut(field) else {
        return Ok(());
    };
    let value = std::mem::replace(slot, crate::data::DataValue::Null);
    // Kept for the error only: the coercion consumes the value, and its
    // message does not always quote it.
    let original = value.clone();
    match crate::engine::type_coercion::coerce_stored_value(field, option, value) {
        Ok(Some(coerced)) => {
            *slot = coerced;
            Ok(())
        }
        Ok(None) => {
            document.fields.remove(field);
            Ok(())
        }
        Err(e) => {
            let document_name = match document
                .fields
                .get(crate::engine::schema::RESERVED_ID_FIELD)
            {
                Some(crate::data::DataValue::Text(id)) => format!("document '{id}'"),
                _ => format!("the document with internal id {doc_id}"),
            };
            let mut quoted = format!("{original:?}");
            if let Some((end, _)) = quoted.char_indices().nth(QUOTED_VALUE_CHARS) {
                quoted.truncate(end);
                quoted.push('…');
            }
            let reason = match e {
                LaurusError::InvalidArgument(message) => message,
                other => other.to_string(),
            };
            Err(LaurusError::invalid_argument(format!(
                "the stored value {quoted} of field '{field}' in {document_name} cannot be \
                 converted to the field's new option: {reason}"
            )))
        }
    }
}

/// Core merge engine for segment operations (schema-less mode).
#[derive(Debug)]
pub struct MergeEngine {
    /// Configuration for merge operations.
    config: MergeConfig,

    /// Storage backend.
    storage: Arc<dyn Storage>,
}

impl MergeEngine {
    /// Create a new merge engine (schema-less mode).
    pub fn new(config: MergeConfig, storage: Arc<dyn Storage>) -> Self {
        MergeEngine { config, storage }
    }

    /// Merge segments according to the merge candidate into one or more
    /// output segments (Issue #1164: more than one only when
    /// [`MergeConfig::max_merge_buffer_memory`] is reached before every
    /// source has been replayed). `new_segment_ids` must hold at least
    /// `segments.len()` entries reserved by the caller (mirrors
    /// [`Self::rebuild_field_across_segments`]'s reservation pattern); not
    /// every id is necessarily consumed.
    pub fn merge_segments(
        &self,
        candidate: &MergeCandidate,
        segments: &[ManagedSegmentInfo],
        new_segment_ids: &[String],
    ) -> Result<Vec<MergeResult>> {
        let start_millis = crate::util::time::now_millis();

        // Filter segments to merge
        let segments_to_merge: Vec<_> = segments
            .iter()
            .filter(|seg| candidate.segments.contains(&seg.segment_info.segment_id))
            .collect();

        if segments_to_merge.is_empty() {
            return Err(LaurusError::index("No segments found to merge"));
        }

        // Perform merge based on strategy. `perform_merge` already fills in
        // `segments_merged`, `docs_processed`, `deleted_docs_removed`,
        // `postings_merged`, `terms_merged`, and `shard_id` on each result's
        // `stats` -- only the fields below are this function's to compute,
        // so they're added onto every result instead of overwriting them
        // wholesale (that used to discard every field `perform_merge` set).
        let mut results = match candidate.strategy {
            MergeStrategy::SizeBased => self.merge_by_size(&segments_to_merge, new_segment_ids)?,
            MergeStrategy::DeletionBased => {
                self.merge_by_deletion(&segments_to_merge, new_segment_ids)?
            }
            MergeStrategy::TimeBased => self.merge_by_time(&segments_to_merge, new_segment_ids)?,
            MergeStrategy::Balanced => self.merge_balanced(&segments_to_merge, new_segment_ids)?,
        };

        let end_millis = crate::util::time::now_millis();
        let merge_time_ms = end_millis.saturating_sub(start_millis);
        let size_before: u64 = segments_to_merge.iter().map(|s| s.size_bytes).sum();
        let size_after: u64 = results.iter().map(|r| r.new_segment.size_bytes).sum();
        let compression_ratio = if size_before > 0 {
            size_after as f64 / size_before as f64
        } else {
            1.0
        };
        for result in &mut results {
            result.stats.merge_time_ms = merge_time_ms;
            result.stats.size_before = size_before;
            result.stats.size_after = size_after;
            result.stats.compression_ratio = compression_ratio;
        }

        // Verify merge if configured
        if self.config.verify_after_merge {
            for result in &results {
                self.verify_merged_segment(&result.new_segment)?;
            }
        }

        Ok(results)
    }

    /// Merge segments prioritizing size efficiency.
    fn merge_by_size(
        &self,
        segments: &[&ManagedSegmentInfo],
        new_segment_ids: &[String],
    ) -> Result<Vec<MergeResult>> {
        // Sort segments by size (smallest first for better merging efficiency)
        let mut sorted_segments = segments.to_vec();
        sorted_segments.sort_by_key(|s| s.size_bytes);

        self.perform_merge(&sorted_segments, new_segment_ids)
    }

    /// Merge segments prioritizing deletion removal.
    fn merge_by_deletion(
        &self,
        segments: &[&ManagedSegmentInfo],
        new_segment_ids: &[String],
    ) -> Result<Vec<MergeResult>> {
        // Sort by deletion ratio (highest first for better compaction)
        let mut sorted_segments = segments.to_vec();
        sorted_segments.sort_by(|a, b| b.deletion_ratio().total_cmp(&a.deletion_ratio()));

        self.perform_merge(&sorted_segments, new_segment_ids)
    }

    /// Merge segments prioritizing age.
    fn merge_by_time(
        &self,
        segments: &[&ManagedSegmentInfo],
        new_segment_ids: &[String],
    ) -> Result<Vec<MergeResult>> {
        // Sort by creation time (oldest first)
        let mut sorted_segments = segments.to_vec();
        sorted_segments.sort_by_key(|s| s.created_at);

        self.perform_merge(&sorted_segments, new_segment_ids)
    }

    /// Balanced merge considering multiple factors.
    fn merge_balanced(
        &self,
        segments: &[&ManagedSegmentInfo],
        new_segment_ids: &[String],
    ) -> Result<Vec<MergeResult>> {
        // Calculate composite score for each segment
        let mut scored_segments: Vec<_> = segments
            .iter()
            .map(|seg| {
                let size_score = 1.0 / (seg.size_bytes as f64 + 1.0); // Prefer smaller
                let deletion_score = seg.deletion_ratio() * 2.0; // Prefer high deletion
                let age_score = 1.0 / (seg.created_at as f64 + 1.0); // Prefer older

                let composite_score = size_score + deletion_score + age_score;
                (*seg, composite_score)
            })
            .collect();

        // Sort by composite score (highest first)
        scored_segments.sort_by(|a, b| b.1.total_cmp(&a.1));

        let sorted_segments: Vec<_> = scored_segments.into_iter().map(|(seg, _)| seg).collect();

        self.perform_merge(&sorted_segments, new_segment_ids)
    }

    /// Core merge implementation, producing one or more output segments
    /// (Issue #1164: more than one only when a source-segment boundary is
    /// reached with [`MergeConfig::max_merge_buffer_memory`] already met).
    /// `new_segment_ids` must hold at least `segments.len()` entries,
    /// pre-reserved by the caller -- output count is structurally
    /// `<= segments.len()` since rollover only happens between sources, so
    /// this many ids always suffice. An id left unused is a harmless gap
    /// (see `InvertedIndex::next_generation`'s doc comment).
    fn perform_merge(
        &self,
        segments: &[&ManagedSegmentInfo],
        new_segment_ids: &[String],
    ) -> Result<Vec<MergeResult>> {
        let shard_id = segments
            .first()
            .map(|s| s.segment_info.shard_id)
            .unwrap_or(0);

        // Issue #1163: which doc_ids each source segment is authoritative
        // for (last-processed segment wins, matching this function's
        // long-standing collision policy), so each segment's live documents
        // can stream straight into the writer as they're reconstructed
        // instead of accumulating in an intermediate `docs`/`order` pair
        // first. `None` in the common case (no two segments' doc_id ranges
        // overlap) — every live doc_id then belongs to its only segment,
        // with zero extra I/O.
        let owned_doc_ids = self.resolve_owned_doc_ids(segments)?;

        // Replay each source segment's live documents (no re-tokenization;
        // #753 — the postings are the source of truth for the inverted
        // index, so index-only (non-stored) fields are preserved, and
        // original doc_ids are kept: they encode the shard and are
        // referenced by deletion bitmaps / external-id maps) through a
        // writer so each output segment is written by the same complete,
        // typed write path as a normal flush.
        //
        // `field_term_positions`/`field_doc_values` start empty (aside from
        // the schema seed) and get pinned lazily, per field, the moment
        // `replay_segment_into_writer` first encounters that field — sound
        // because neither is cached at construction: term positions are
        // resolved per document at upsert time, DocValues at flush time,
        // and a pin never changes once set (see
        // `InvertedIndexWriter::pin_field_term_positions`/
        // `pin_field_doc_values`). A rollover (Issue #1164) rebuilds the
        // writer from the retiring one's config, so this pinned state
        // carries forward into the next output segment instead of being
        // re-detected from scratch.
        let base_writer_config = self.replay_writer_config(
            shard_id,
            HashMap::new(),
            self.config.field_doc_values.clone(),
        )?;
        // Deliberately `new`, not `with_shared_metadata` (#1023): this
        // writer exists only to replay documents into merged output
        // segments. With no metadata handle, its implicit Drop-commit
        // cannot touch `metadata.json` — the historical bug here re-added
        // the whole merged output to `doc_count` on every merge,
        // compounding on each auto-merging commit.
        let mut writer = InvertedIndexWriter::new(self.storage.clone(), base_writer_config)?;

        let budget = self.config.max_merge_buffer_memory;
        let mut emitted = RoaringTreemap::new();
        let mut results: Vec<MergeResult> = Vec::new();
        let mut next_id = 0usize;
        let mut bucket_segments_merged = 0usize;
        let mut bucket_deleted_docs_removed: u64 = 0;

        // Reconstruct + replay + flush as one fallible unit. On ANY error
        // the writer is aborted before it can drop: `Drop` would otherwise
        // commit the partially replayed buffer into a fresh `segment_*` and
        // publish it (#1032) — silent document duplication, since the
        // source segments are only deleted after a successful merge. This
        // closure's scope is wider than it used to be (Issue #1163):
        // reconstruction errors used to surface before the writer existed;
        // streaming interleaves them with replay, so they need the same
        // abort coverage. A bucket already flushed to disk before a later
        // error stays unpublished (the manifest publish happens once, after
        // this whole function returns) and is reclaimed as an orphan by the
        // next open's sweep — the same safety `rebuild_field` relies on.
        let merge_outcome = (|| -> Result<()> {
            for (i, segment) in segments.iter().enumerate() {
                let reader = self.open_source_segment(&segment.segment_info)?;
                let deleted = self.load_deleted_docs(&segment.segment_info)?;
                bucket_deleted_docs_removed += deleted.len();
                bucket_segments_merged += 1;
                let owned = owned_doc_ids.as_ref().map(|o| &o[i]);
                self.replay_segment_into_writer(
                    &reader,
                    &deleted,
                    owned,
                    &mut emitted,
                    &mut writer,
                )?;

                // Issue #1164: only roll over between sources, never mid-
                // replay, and never after the last source (whose bucket is
                // always the function's final flush below).
                let is_last_source = i + 1 == segments.len();
                if !is_last_source && writer.buffered_memory_usage() >= budget {
                    let new_segment_id = &new_segment_ids[next_id];
                    next_id += 1;
                    // Sampled before the flush below resets `inverted_index`
                    // (and with it `WriterStats::unique_terms`).
                    let terms_merged = writer.stats().unique_terms;
                    let (min_doc_id, max_doc_id, doc_count) = writer.buffered_doc_stats();
                    let file_paths = writer.flush_buffered_to_segment(new_segment_id)?;
                    results.push(self.build_merge_result(
                        new_segment_id,
                        doc_count,
                        min_doc_id,
                        max_doc_id,
                        shard_id,
                        bucket_segments_merged,
                        bucket_deleted_docs_removed,
                        terms_merged,
                        file_paths,
                    )?);
                    bucket_segments_merged = 0;
                    bucket_deleted_docs_removed = 0;
                    // Roll over to a fresh writer instead of reusing this
                    // one, so nothing but the config carries into the next
                    // bucket: the retiring writer's NRT caches
                    // (`segment_ranges`, and `segment_members` with every
                    // flushed doc id) would otherwise pile up across all
                    // the buckets of a bounded merge. Cloning the config
                    // carries forward the pinned field settings noted
                    // above.
                    writer =
                        InvertedIndexWriter::new(self.storage.clone(), writer.config().clone())?;
                }
            }
            Ok(())
        })();
        if let Err(e) = merge_outcome {
            writer.abort();
            return Err(e);
        }

        // Final bucket: whatever remains buffered. Always produced when
        // `results` is still empty, even if nothing is buffered (every
        // source was fully deleted) — matching every merge path's
        // pre-#1164 behavior of returning exactly one `MergeResult`
        // (doc_count 0, no files) in that case.
        let new_segment_id = &new_segment_ids[next_id];
        let terms_merged = writer.stats().unique_terms;
        let (min_doc_id, max_doc_id, doc_count) = writer.buffered_doc_stats();
        let file_paths = match writer.flush_buffered_to_segment(new_segment_id) {
            Ok(paths) => paths,
            Err(e) => {
                writer.abort();
                return Err(e);
            }
        };
        if doc_count > 0 || results.is_empty() {
            results.push(self.build_merge_result(
                new_segment_id,
                doc_count,
                min_doc_id,
                max_doc_id,
                shard_id,
                bucket_segments_merged,
                bucket_deleted_docs_removed,
                terms_merged,
                file_paths,
            )?);
        }

        Ok(results)
    }

    /// The config of a writer that a merge or a field rebuild replays
    /// analyzed documents into, writing segments of shard `shard_id` with
    /// the given per-field overrides of the term positions and DocValues.
    ///
    /// Every field is set here, with no `..Default::default()`, which would
    /// build a `StandardAnalyzer`, compiling its regex, at each merge only to
    /// drop it (Issue #1819). The replay never uses the writer's analyzer:
    /// the documents come analyzed (`upsert_analyzed_document`), and
    /// `flush_buffered_to_segment` keeps no reader over what it writes. So
    /// the writer takes the index's ([`MergeConfig::index_analyzer`]), which
    /// costs nothing and keeps the analyzer the same everywhere
    /// (Issue #1196). Only a bare `MergeConfig`, which has none, builds a
    /// `StandardAnalyzer`.
    ///
    /// # Errors
    ///
    /// Returns an error if building that `StandardAnalyzer` fails.
    fn replay_writer_config(
        &self,
        shard_id: u16,
        field_term_positions: HashMap<String, bool>,
        field_doc_values: HashMap<String, bool>,
    ) -> Result<InvertedIndexWriterConfig> {
        let analyzer: Arc<dyn Analyzer> = match &self.config.index_analyzer {
            Some(analyzer) => Arc::clone(analyzer),
            None => Arc::new(StandardAnalyzer::new()?),
        };
        Ok(InvertedIndexWriterConfig {
            use_compound: self.config.use_compound,
            // The replay flushes when it chooses to, never on these.
            max_buffered_docs: usize::MAX,
            max_buffer_memory: usize::MAX,
            segment_prefix: DEFAULT_SEGMENT_PREFIX.to_string(),
            // The fallback for a field the overrides and `fields` leave
            // unresolved, as the writer's `Default` has it.
            store_term_positions: true,
            store_doc_values: self.config.default_doc_values,
            analyzer,
            shard_id,
            fields: HashMap::new(),
            field_term_positions,
            field_doc_values,
            field_highlight_offsets: self.config.field_highlight_offsets.clone(),
            field_readings: self.config.field_readings.clone(),
        })
    }

    /// Assemble one bucket's [`MergeResult`] from its flushed file paths and
    /// per-bucket tallies (Issue #1164). [`Self::merge_segments`] fills in
    /// the cross-bucket `size_before`/`size_after`/`compression_ratio`/
    /// `merge_time_ms` stats afterward.
    #[allow(clippy::too_many_arguments)]
    fn build_merge_result(
        &self,
        segment_id: &str,
        doc_count: u64,
        min_doc_id: u64,
        max_doc_id: u64,
        shard_id: u16,
        segments_merged: usize,
        deleted_docs_removed: u64,
        terms_merged: u64,
        file_paths: Vec<String>,
    ) -> Result<MergeResult> {
        let segment_info = SegmentInfo {
            segment_id: segment_id.to_string(),
            doc_count,
            min_doc_id,
            max_doc_id,
            generation: 0,        // Will be assigned by segment manager
            has_deletions: false, // New merged segment has no deleted docs until updated
            deleted_count: Some(0),
            shard_id,
        };

        let size_bytes = file_paths
            .iter()
            .map(|path| {
                self.storage
                    .metadata(path)
                    .map(|meta| meta.size)
                    .unwrap_or(0)
            })
            .sum();

        let mut managed_info = ManagedSegmentInfo::new(segment_info);
        managed_info.size_bytes = size_bytes;
        managed_info.file_paths = file_paths.clone();

        Ok(MergeResult {
            new_segment: managed_info,
            stats: MergeStats {
                segments_merged,
                deleted_docs_removed,
                docs_processed: doc_count,
                postings_merged: doc_count,
                terms_merged,
                shard_id,
                ..Default::default()
            },
            file_paths,
        })
    }

    /// Rebuild every one of `segments` into a same-count set of NEW
    /// segments, with `target_field` re-derived per
    /// `Self::reconstruct_segment_with_field_override` and every other
    /// field carried over unchanged (Issue #1081: `Engine::update_field`
    /// rebuilding a lexical field's analyzer/indexed setting).
    ///
    /// Unlike [`Self::merge_segments`] (N sources -> 1 output), this is a
    /// 1:1 transform — one new segment per source, each keeping that
    /// source's document set — so the caller
    /// (`InvertedIndex::rebuild_field`)
    /// can publish the whole batch as a single atomic manifest swap
    /// without disturbing segment count or merge policy.
    ///
    /// `new_segment_ids` must have the same length as `segments`, in the
    /// same order (the caller reserves one fresh ID per source via
    /// `InvertedIndex`'s segment ID generator).
    ///
    /// `target_term_vectors` is `target_field`'s new `term_vectors` setting
    /// (#1083): since `target_field`'s own postings are discarded and
    /// re-derived rather than detected from what is on disk, this is
    /// seeded into the per-field positions map up front so every rebuilt
    /// segment stores (or omits) `target_field`'s positions according to
    /// the NEW schema, not the old one. Every other field keeps whatever
    /// positions state it already had, detected the same way
    /// `Self::perform_merge` does.
    ///
    /// `target_doc_values` is `target_field`'s new `doc_values` setting
    /// (#1047), seeded the same way into the per-field DocValues map for
    /// the same reason. Every other field resolves from
    /// [`MergeConfig::field_doc_values`] first, detection second, exactly
    /// as `Self::perform_merge` does.
    ///
    /// `target_option` is `target_field`'s new option. Each document's
    /// stored value of `target_field` is converted to it, with the put
    /// path's coercion, before it is written back and analyzed (Issue
    /// #1683), so a change of the field's type or `multi_valued` rebuilds
    /// the documents written before it as a document written after it is
    /// written: a `Text("42")` becomes an `Int64(42)` with a point, for a
    /// field changed to `Integer`. For a single-valued option, a
    /// one-element array is unwrapped first and an empty array leaves no
    /// value.
    ///
    /// `keep_unstored` says whether a document without a stored value of
    /// `target_field` keeps the field's existing terms, points and norms
    /// length (Issue #1872): set it when `target_option` indexes them as the
    /// old option did. Returned besides the results is the number of such
    /// documents whose data of the field was discarded instead, which is
    /// what makes the change lose data.
    ///
    /// # Errors
    ///
    /// Returns the first error encountered and aborts the writer that hit
    /// it (no partial segment is left committed). The caller is expected
    /// to treat any error here as "nothing published yet" and leave the
    /// existing segments completely untouched — this function never
    /// touches a manifest itself. A live document's stored value that
    /// `target_option` cannot take is such an error, an
    /// [`LaurusError::InvalidArgument`] naming the field, the document's
    /// `_id` and the value.
    ///
    /// # Panics
    ///
    /// Panics if `new_segment_ids.len() != segments.len()`.
    #[allow(clippy::too_many_arguments)]
    pub fn rebuild_field_across_segments(
        &self,
        segments: &[ManagedSegmentInfo],
        target_field: &str,
        target_option: &FieldOption,
        analyzer: Option<&Arc<dyn Analyzer>>,
        target_term_vectors: bool,
        target_doc_values: bool,
        target_position_increment_gap: u32,
        keep_unstored: bool,
        new_segment_ids: &[String],
    ) -> Result<(Vec<MergeResult>, u64)> {
        let option = crate::engine::schema::FieldOption::from_lexical(target_option.clone());
        self.rewrite_field_across_segments(
            segments,
            target_field,
            analyzer,
            target_term_vectors,
            target_doc_values,
            highlight_offsets_for(Some(target_option)),
            readings_for(Some(target_option)),
            target_position_increment_gap,
            TargetValue::CoerceTo(&option),
            keep_unstored,
            new_segment_ids,
        )
    }

    /// Rewrite every one of `segments` into a same-count set of NEW
    /// segments, as [`Self::rebuild_field_across_segments`] does, with
    /// `target_field` dropped from every document: its postings, BKD
    /// points, norms, doc values and stored value (Issue #1546:
    /// `InvertedIndex::delete_field` discards a deleted field's data, so
    /// a field added again under the same name starts empty).
    ///
    /// The doc values go with the stored value, since a flush builds them
    /// from the stored values, and no norms are recorded for a field that
    /// is not re-analyzed. Every other field is carried over unchanged.
    ///
    /// # Errors
    ///
    /// The same as [`Self::rebuild_field_across_segments`]'s: nothing is
    /// committed when an error is returned.
    ///
    /// # Panics
    ///
    /// Panics if `new_segment_ids.len() != segments.len()`.
    pub fn discard_field_across_segments(
        &self,
        segments: &[ManagedSegmentInfo],
        target_field: &str,
        new_segment_ids: &[String],
    ) -> Result<Vec<MergeResult>> {
        self.rewrite_field_across_segments(
            segments,
            target_field,
            None,
            false,
            false,
            false,
            false,
            0,
            TargetValue::Discard,
            false,
            new_segment_ids,
        )
        .map(|(results, _)| results)
    }

    /// The body of [`Self::rebuild_field_across_segments`] and
    /// [`Self::discard_field_across_segments`]. `target_value` says what
    /// becomes of `target_field`'s stored value, and `keep_unstored` what
    /// becomes of a document's data without one (see
    /// [`Self::reconstruct_segment_with_field_override`]). Also returns the
    /// number of documents whose data of `target_field` was discarded for
    /// want of a stored value.
    #[allow(clippy::too_many_arguments)]
    fn rewrite_field_across_segments(
        &self,
        segments: &[ManagedSegmentInfo],
        target_field: &str,
        analyzer: Option<&Arc<dyn Analyzer>>,
        target_term_vectors: bool,
        target_doc_values: bool,
        target_highlight_offsets: bool,
        target_readings: bool,
        target_position_increment_gap: u32,
        target_value: TargetValue<'_>,
        keep_unstored: bool,
        new_segment_ids: &[String],
    ) -> Result<(Vec<MergeResult>, u64)> {
        assert_eq!(
            segments.len(),
            new_segment_ids.len(),
            "one new segment ID is required per source segment"
        );

        // Every other field's positions state is detected from the first
        // posting seen across ALL segments (shared with
        // `reconstruct_segment_with_field_override`'s signature), so every
        // rebuilt segment agrees. `target_field` is seeded up front so its
        // own detection (skipped in Pass 1, since its postings are stale)
        // never overrides the new schema's setting.
        let mut positions_by_field: HashMap<String, bool> = HashMap::new();
        positions_by_field.insert(target_field.to_string(), target_term_vectors);
        // Same idea for DocValues (#1047): seed the CURRENT schema (minus
        // `target_field`, whose stale on-disk column must not leak
        // through), then pin `target_field` to its NEW setting so
        // detection can never override either.
        let mut doc_values_by_field: HashMap<String, bool> = self.config.field_doc_values.clone();
        doc_values_by_field.insert(target_field.to_string(), target_doc_values);
        let mut results = Vec::with_capacity(segments.len());
        let mut discarded = 0u64;

        for (segment, new_segment_id) in segments.iter().zip(new_segment_ids) {
            let reader = self.open_source_segment(&segment.segment_info)?;
            let deleted = self.load_deleted_docs(&segment.segment_info)?;
            let (reconstructed, segment_discarded) = self.reconstruct_segment_with_field_override(
                &reader,
                &deleted,
                &mut positions_by_field,
                &mut doc_values_by_field,
                target_field,
                analyzer,
                target_highlight_offsets,
                target_readings,
                target_position_increment_gap,
                target_value,
                keep_unstored,
            )?;
            discarded += segment_discarded;

            let doc_count = reconstructed.len() as u64;
            let min_doc_id = reconstructed.iter().map(|(id, _)| *id).min().unwrap_or(0);
            let max_doc_id = reconstructed.iter().map(|(id, _)| *id).max().unwrap_or(0);

            let writer_config = self.replay_writer_config(
                segment.segment_info.shard_id,
                positions_by_field.clone(),
                doc_values_by_field.clone(),
            )?;
            // Deliberately `new`, not `with_shared_metadata` (#1023): see
            // `perform_merge`'s identical comment above.
            let mut writer = InvertedIndexWriter::new(self.storage.clone(), writer_config)?;
            let replayed = (|| -> Result<Vec<String>> {
                // Every other field's reading counts, as the source has
                // them; the target field's come from its re-analysis.
                self.add_reading_counts(&reader, Some(target_field), &mut writer)?;
                for (doc_id, analyzed) in reconstructed {
                    writer.upsert_analyzed_document(doc_id, analyzed)?;
                }
                writer.flush_buffered_to_segment(new_segment_id)
            })();
            let file_paths = match replayed {
                Ok(paths) => paths,
                Err(e) => {
                    writer.abort();
                    return Err(e);
                }
            };

            let segment_info = SegmentInfo {
                segment_id: new_segment_id.clone(),
                doc_count,
                min_doc_id,
                max_doc_id,
                generation: 0, // The caller assigns the final generation.
                has_deletions: false,
                deleted_count: Some(0),
                shard_id: segment.segment_info.shard_id,
            };
            let size_bytes = file_paths
                .iter()
                .map(|path| {
                    self.storage
                        .metadata(path)
                        .map(|meta| meta.size)
                        .unwrap_or(0)
                })
                .sum();
            let mut managed_info = ManagedSegmentInfo::new(segment_info);
            managed_info.size_bytes = size_bytes;
            managed_info.file_paths = file_paths.clone();

            results.push(MergeResult {
                new_segment: managed_info,
                stats: MergeStats {
                    segments_merged: 1,
                    docs_processed: doc_count,
                    postings_merged: doc_count,
                    shard_id: segment.segment_info.shard_id,
                    ..Default::default()
                },
                file_paths,
            });
        }

        Ok((results, discarded))
    }

    /// Whether a rebuild of `field` that keeps nothing of a document
    /// without a stored value would discard the data of any live document
    /// of `segments` (Issue #1872): the read-only check behind a dry run of
    /// such a rebuild, and behind refusing one called without `reindex`.
    ///
    /// Applies the rebuild's test ([`documents_without_stored_value`]) to
    /// each segment, and stops at the first document it finds. A document
    /// deleted in a segment's deletion bitmap is left out by the segment
    /// reader itself, as [`SegmentReader::open`] reads the bitmap;
    /// `pending_deleted` adds a writer's deletes and updates since its last
    /// commit, which no bitmap holds yet. The segments are not checked for
    /// integrity, which reads every part: the rebuild does that.
    ///
    /// # Errors
    ///
    /// Returns an error if a segment's norms, stored documents or deletion
    /// bitmap cannot be read.
    pub(crate) fn any_document_without_stored_value(
        &self,
        segments: &[SegmentInfo],
        field: &str,
        pending_deleted: &dyn Fn(u64) -> bool,
    ) -> Result<bool> {
        for info in segments {
            let reader = SegmentReader::open(info.clone(), self.storage.clone())?;
            if !documents_without_stored_value(&reader, field, pending_deleted, true)?.is_empty() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether a live document of `segments` holds data of `field` (Issue
    /// #1902): a length of it, which the writer records for every value it
    /// gives terms or points, or a stored value of it, from which doc
    /// values and stored tokens are built. What discarding the field from
    /// every segment, as a change of the field to a vector option does,
    /// would discard.
    ///
    /// A document deleted in a segment's deletion bitmap is left out, and
    /// `pending_deleted` adds a writer's deletes and updates since its last
    /// commit, as in [`Self::any_document_without_stored_value`]. Stops at
    /// the first document found.
    ///
    /// # Errors
    ///
    /// Returns an error if a segment's norms, stored documents or deletion
    /// bitmap cannot be read.
    pub(crate) fn any_document_with_field_data(
        &self,
        segments: &[SegmentInfo],
        field: &str,
        pending_deleted: &dyn Fn(u64) -> bool,
    ) -> Result<bool> {
        for info in segments {
            let reader = SegmentReader::open(info.clone(), self.storage.clone())?;
            let has_lengths = reader.norms_field_names()?.iter().any(|name| name == field);
            for doc_id in reader.doc_ids()? {
                if pending_deleted(doc_id) || reader.is_deleted(doc_id)? {
                    continue;
                }
                if (has_lengths && reader.field_length(doc_id, field)?.is_some())
                    || reader.has_stored_field(doc_id, field)? == Some(true)
                {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Whether any two of `segments`' doc_id ranges overlap, from
    /// [`SegmentInfo::min_doc_id`]/[`SegmentInfo::max_doc_id`] alone (no
    /// I/O). A segment with `doc_count == 0` is skipped: its `(0, 0)` range
    /// is a placeholder, not a real one, and would otherwise spuriously
    /// "overlap" every other segment.
    fn doc_id_ranges_overlap(segments: &[&ManagedSegmentInfo]) -> bool {
        let mut ranges: Vec<(u64, u64)> = segments
            .iter()
            .map(|s| &s.segment_info)
            .filter(|info| info.doc_count > 0)
            .map(|info| (info.min_doc_id, info.max_doc_id))
            .collect();
        ranges.sort_unstable();
        ranges.windows(2).any(|w| w[0].1 >= w[1].0)
    }

    /// Per-segment bitmaps of the doc_ids each source segment is
    /// authoritative for, replicating `perform_merge`'s "last-processed
    /// segment wins" doc_id-collision semantics (Issue #1163). Returns
    /// `None` when [`Self::doc_id_ranges_overlap`] is `false` — every live
    /// doc_id then belongs to its only segment, and
    /// [`Self::replay_segment_into_writer`] skips its `owned`-membership
    /// check entirely, with zero extra I/O.
    ///
    /// A same-doc_id collision between live documents in different segments
    /// is not currently reachable through `Engine`'s update path (it
    /// deletes the old document via `mark_persisted_doc_deleted` —
    /// recording it in the `.delmap` this reads — before assigning a fresh
    /// doc_id to the new version), but this stays as a defensive fallback
    /// matching `perform_merge`'s existing (previously untested)
    /// collision-handling intent, at the cost of one extra `.docs` decode
    /// per segment, and only when ranges actually overlap.
    fn resolve_owned_doc_ids(
        &self,
        segments: &[&ManagedSegmentInfo],
    ) -> Result<Option<Vec<RoaringTreemap>>> {
        if !Self::doc_id_ranges_overlap(segments) {
            return Ok(None);
        }

        let mut live: Vec<RoaringTreemap> = Vec::with_capacity(segments.len());
        for segment in segments {
            let reader = SegmentReader::open(segment.segment_info.clone(), self.storage.clone())?;
            let deleted = self.load_deleted_docs(&segment.segment_info)?;
            let mut ids = RoaringTreemap::new();
            for doc_id in reader.doc_ids()? {
                if !deleted.contains(doc_id) {
                    ids.insert(doc_id);
                }
            }
            live.push(ids);
            // `reader` drops here, before the next segment's `.docs` is
            // decoded — holding every segment's stored documents resident
            // simultaneously would be worse than the peak this function
            // exists to avoid.
        }

        let mut owned: Vec<RoaringTreemap> = vec![RoaringTreemap::new(); segments.len()];
        let mut seen = RoaringTreemap::new();
        for i in (0..segments.len()).rev() {
            owned[i] = &live[i] - &seen;
            seen |= &live[i];
        }
        Ok(Some(owned))
    }

    /// Load the set of deleted doc_ids for a segment from its `.delmap`.
    ///
    /// # Errors
    ///
    /// Returns an error if the bitmap exists but cannot be read or is
    /// corrupted. Taking it as empty would republish the segment's deleted
    /// documents and then remove the segment — the only record that they
    /// were deleted. A missing bitmap still means no deletions, as it does
    /// for [`SegmentReader`].
    fn load_deleted_docs(&self, segment_info: &SegmentInfo) -> Result<RoaringTreemap> {
        use crate::maintenance::deletion::DeletionBitmap;
        use crate::storage::structured::StructReader;

        if !segment_info.has_deletions {
            return Ok(RoaringTreemap::new());
        }
        let bitmap_file = format!("{}.delmap", segment_info.segment_id);
        // A bitmap that cannot be checked is an error, rather than no
        // deletions, which the merge would publish again (Issue #1907).
        if !self.storage.try_file_exists(&bitmap_file)? {
            return Ok(RoaringTreemap::new());
        }
        let mut reader = StructReader::new(self.storage.open_input(&bitmap_file)?)?;
        let bitmap = DeletionBitmap::read_from_storage(&mut reader).map_err(|e| {
            LaurusError::index(format!(
                "merge: segment {}: failed to load its deletion bitmap: {e}",
                segment_info.segment_id
            ))
        })?;
        // The `.delmap` payload already *is* a Roaring bitmap, and the merge
        // only ever asks it for a count and membership — both of which it
        // answers directly. Expanding it into a `Vec` and then a hash set
        // turned ~125 KB into tens of megabytes of transient allocation for
        // a segment with a million deletions, and replaced a bit test with a
        // hashed probe on the merge's innermost loops (#541).
        Ok(bitmap.into_deleted_docs())
    }

    /// Reconstruct every live document's [`AnalyzedDocument`] from one source
    /// segment, without re-tokenizing (Issue #753), and hand each one this
    /// segment is authoritative for straight to `writer` — never collecting
    /// them into an intermediate map (Issue #1163).
    ///
    /// `field_terms` are rebuilt from the segment's postings (the authoritative
    /// source for the inverted index, so index-only fields survive);
    /// `stored_fields` from the stored documents; `point_values` (BKD entries)
    /// are read back from the segment's BKD trees — the authoritative source
    /// for numeric/geo points, so index-only (`stored=false`) and multi-valued
    /// numeric fields are preserved (Issue #758); `field_lengths` are read back
    /// from the segment. Deleted docs are excluded.
    ///
    /// `owned` is this segment's slice of [`Self::resolve_owned_doc_ids`]
    /// (`None` when every live doc_id in the whole merge belongs to only
    /// one segment — the common case). A doc_id `owned` excludes is a
    /// "losing" copy superseded by a later-processed segment: its full
    /// `AnalyzedDocument` is never built and it is never upserted, but
    /// field-setting detection (below) still runs over it, unconditionally,
    /// exactly as if it were kept.
    ///
    /// `writer.pin_field_term_positions` is called from the first posting
    /// seen for each field (whether the source stored term positions) so
    /// the merged segment reproduces each field's positions state
    /// independently — fields can disagree, e.g. one `term_vectors: true`
    /// and one `false` (#1083). This runs for EVERY live document's
    /// postings, owned or not: the setting is a property of the field
    /// within this segment, not of which specific document triggers its
    /// detection.
    ///
    /// `writer.pin_field_doc_values` (#1047) works the same way, and is
    /// itself a no-op once a field is already pinned (by the caller's
    /// schema-derived seed, or by an earlier-processed segment) — for a
    /// field not yet pinned, the first live document (owned or not) in
    /// *this* segment with a DocValues-candidate value for it records
    /// whether this segment's `.dv` currently has a column for that field.
    fn replay_segment_into_writer(
        &self,
        reader: &SegmentReader,
        deleted: &RoaringTreemap,
        owned: Option<&RoaringTreemap>,
        emitted: &mut RoaringTreemap,
        writer: &mut InvertedIndexWriter,
    ) -> Result<()> {
        // Pass 1: bucket postings into per-doc analyzed terms, for owned
        // doc_ids only — a non-owned doc_id's terms are never referenced
        // again after this loop (Pass 2 only assembles owned documents), so
        // building them would be pure waste.
        let mut field_terms: AHashMap<u64, AHashMap<String, Vec<AnalyzedTerm>>> = AHashMap::new();
        if let Some(dict) = reader.term_dictionary()? {
            // A cursor over the dictionary's blocks. Each term's postings are
            // read through the entry it decodes, so that the term is not
            // looked up a second time (Issue #550).
            let mut cursor = dict.seek("")?;
            while let Some(term_key) = cursor.key() {
                let (field, term) = split_term_key(&reader.segment_info().segment_id, term_key)?;
                if let Some(mut iter) =
                    reader.postings_with_term_info(field, term, cursor.term_info()?)?
                {
                    while iter.next()? {
                        // No deletion check here: `SegmentReader::postings`
                        // already excludes deleted documents on both of its
                        // paths — each block dropping them as it is decoded
                        // for the normal one (Issue #589) and
                        // `scan_documents_for_term` for the no-inverted-index
                        // fallback — gating on the same `has_deletions` flag
                        // and the same `.delmap` this merge reads.
                        //
                        // That invariant is pinned by
                        // `postings_never_yields_a_deleted_document` (normal
                        // path) and `scan_fallback_never_yields_a_deleted_document`
                        // (`.post`-less fallback, #1194) in reader.rs, which
                        // is stronger protection than a second test that can
                        // never fire, on the innermost loop of the merge. The
                        // BKD and stored-document loops below get no such
                        // filtering and do check (#541).
                        let doc_id = iter.doc_id();
                        let positions = iter.positions()?;
                        let freq = iter.term_freq();
                        writer.pin_field_term_positions(field, || !positions.is_empty());
                        if owned.is_some_and(|o| !o.contains(doc_id)) {
                            continue;
                        }
                        let terms = field_terms
                            .entry(doc_id)
                            .or_default()
                            .entry(field.to_string())
                            .or_default();
                        push_replayed_terms(terms, term, positions, freq);
                    }
                }
                cursor.advance()?;
            }
        }

        // Collect BKD points per (doc, field) straight from the segment's BKD
        // trees — the authoritative source for numeric/geo points. This keeps
        // index-only (`stored=false`) and multi-valued numeric fields, which a
        // stored-field derivation would miss (Issue #758). Owned doc_ids only,
        // for the same reason as Pass 1.
        let mut points: AHashMap<u64, AHashMap<String, Vec<Vec<f64>>>> = AHashMap::new();
        // Enumerate through the reader (#554): a raw `list_files` scan
        // finds no `.bkd` files once the parts live inside a compound
        // container, and the merged segment would silently drop every
        // numeric/geo point (`verify_after_merge` only checks doc_count).
        for field in reader.bkd_field_names()? {
            let field = field.as_str();
            if let Some(tree) = reader.get_bkd_tree(field)? {
                let mut visitor = CollectPointsVisitor::default();
                tree.intersect(&mut visitor)?;
                for (doc_id, point) in visitor.entries {
                    // Load-bearing: `get_bkd_tree` hands back the raw
                    // `BKDReader`, which knows nothing about deletions.
                    if deleted.contains(doc_id) {
                        continue;
                    }
                    if owned.is_some_and(|o| !o.contains(doc_id)) {
                        continue;
                    }
                    points
                        .entry(doc_id)
                        .or_default()
                        .entry(field.to_string())
                        .or_default()
                        .push(point);
                }
            }
        }

        // Every field name this segment ever recorded a length for,
        // fetched once (not per document): a field that analyzed to zero
        // tokens for a document has no term postings, so it never appears
        // in that document's `field_terms` -- enumerating from
        // `field_terms.keys()` alone would silently drop its `Some(0)`
        // length across the merge (Issue #1122). `reader.field_length`
        // already returns `None` for a field this particular document
        // doesn't have, so unioning this segment-wide set in is safe.
        let recorded_length_fields = reader.norms_field_names()?;

        // The source's reading counts, added once for the whole segment
        // (Issue #2019): a merge adds up its sources' counts, those of
        // deleted documents included.
        self.add_reading_counts(reader, None, writer)?;

        // Pass 2: assemble and upsert each document this segment owns.
        let highlight = reader.highlight_offsets()?;
        for doc_id in reader.doc_ids()? {
            // Load-bearing: `doc_ids()` returns every stored key, deleted
            // ones included.
            if deleted.contains(doc_id) {
                continue;
            }
            let Some(stored) = reader.document(doc_id)? else {
                continue;
            };

            // DocValues detection runs for every live document, owned or
            // not (Issue #1163): `reader.doc_values_has_field` is a
            // per-segment, not per-document, property, so which specific
            // document triggers it is incidental — but some live document
            // must trigger it, matching today's exact semantics. A `.dv`
            // that cannot be read fails the merge rather than reading as no
            // column (Issue #1905).
            for (field_name, value) in &stored.fields {
                if InvertedIndexWriter::is_doc_values_candidate(value) {
                    writer.pin_field_doc_values(field_name, || {
                        reader.doc_values_has_field(field_name)
                    })?;
                }
            }

            if owned.is_some_and(|o| !o.contains(doc_id)) {
                continue;
            }

            let mut analyzed = AnalyzedDocument::new();
            analyzed.field_terms = field_terms.remove(&doc_id).unwrap_or_default();
            analyzed.point_values = points.remove(&doc_id).unwrap_or_default();
            // `stored` is already an owned, per-call clone out of the
            // reader's cache (Issue #1163) — moving its fields straight in
            // avoids cloning every value a second time.
            analyzed.stored_fields = stored.fields.into_iter().collect();
            // The `.hlo` records are copied, not derived again: the
            // postings replay above has no offsets (Issue #596).
            self.copy_highlight_records(highlight.as_deref(), doc_id, None, &mut analyzed);

            // Field lengths are read back from the segment so BM25 length
            // normalization is preserved, up to the `.norms` quantisation
            // (Issue #555); the quantisation is idempotent, so re-merging a
            // `.norms` segment does not compound the rounding.
            let mut indexed_fields: AHashSet<String> =
                analyzed.field_terms.keys().cloned().collect();
            indexed_fields.extend(recorded_length_fields.iter().cloned());
            for field_name in indexed_fields {
                if let Some(len) = reader.field_length(doc_id, &field_name)? {
                    analyzed.field_lengths.insert(field_name, len);
                }
            }

            if !emitted.insert(doc_id) {
                // Belt-and-braces (Issue #1163): `owned` should make this
                // unreachable, but a silent duplicate document in the
                // merged output is far worse than a loud failure here.
                return Err(LaurusError::index(format!(
                    "merge: doc_id {doc_id} emitted twice across source segments \
                     (corrupt segment metadata or a bug in owned-doc-id resolution)"
                )));
            }
            writer.upsert_analyzed_document(doc_id, analyzed)?;
        }

        Ok(())
    }

    /// Reconstruct a segment's analyzed documents like
    /// [`Self::replay_segment_into_writer`] did before Issue #1163 (this
    /// function still returns a `Vec` and is unaffected by that streaming
    /// change — see [`Self::rebuild_field_across_segments`]'s doc comment
    /// for why: it is a 1:1 transform with no doc_id-collision question),
    /// but with `target_field`'s existing postings/BKD points discarded and
    /// re-derived from its stored value using `analyzer` (Issue #1081).
    ///
    /// Every other field is carried over unchanged, exactly as
    /// [`Self::replay_segment_into_writer`] does — this is the "field-conversion
    /// hook" that lets a rebuild change one field's analyzer/indexed
    /// setting without perturbing the rest of the segment. `analyzer` is
    /// `None` when the field is being switched to `indexed: false`: its
    /// terms/points are simply omitted (skipped in Pass 1/1.5 below), the
    /// same as [`InvertedIndexWriter::analyze_document`]'s `should_index`
    /// gate for a fresh document.
    ///
    /// A live document whose stored fields lack `target_field` has nothing
    /// to re-derive the field from. When it has the field's data (a norms
    /// length; see [`documents_without_stored_value`]), as a document
    /// written while the field was not stored does, and `analyzer` is
    /// `Some` (Issue #1872):
    ///
    /// - with `keep_unstored`, its existing terms, points and norms length
    ///   are kept, as a document put under the new option with
    ///   `stored: false` would have them. The caller sets it when the new
    ///   option indexes the field as the old one did
    ///   ([`FieldOption::keeps_index_data_under`](crate::lexical::core::field::FieldOption::keeps_index_data_under)).
    ///   A document whose kept postings have no positions, for a field
    ///   whose positions the rebuild stores, is discarded instead: the
    ///   writer would give it made-up positions;
    /// - otherwise its data is discarded, and the document is counted in
    ///   the number this returns besides the documents.
    ///
    /// A document without the field, or without its data, is left without
    /// it. With `analyzer` `None` the new option indexes nothing, so nothing
    /// is kept or counted (Issue #1868).
    ///
    /// `target_value` says what becomes of `target_field`'s stored value
    /// before anything reads it:
    ///
    /// - [`TargetValue::CoerceTo`] (a rebuild): it is converted to the
    ///   field's new option (Issue #1683), so the value written back, the
    ///   doc values a flush builds from it and the terms and points
    ///   analyzed from it are those of a document written under the new
    ///   option. This runs also when `analyzer` is `None`, since the
    ///   stored value and its doc values remain.
    /// - [`TargetValue::Discard`] (Issue #1546, with `analyzer` `None`):
    ///   it is dropped, and with it the doc values a flush builds from it,
    ///   so nothing of the field is left in the segment.
    ///
    /// `target_field`'s `.hlo` records (Issue #596) come from its re-analysis
    /// when `target_highlight_offsets` is set, and are dropped otherwise;
    /// every other field's records are copied as a merge copies them.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the segment fails, if analysis fails,
    /// or, for [`TargetValue::CoerceTo`], if a live document's value cannot
    /// be converted (see [`coerce_target_value`]).
    #[allow(clippy::too_many_arguments)]
    fn reconstruct_segment_with_field_override(
        &self,
        reader: &SegmentReader,
        deleted: &RoaringTreemap,
        positions_by_field: &mut HashMap<String, bool>,
        doc_values_by_field: &mut HashMap<String, bool>,
        target_field: &str,
        analyzer: Option<&Arc<dyn Analyzer>>,
        target_highlight_offsets: bool,
        target_readings: bool,
        target_position_increment_gap: u32,
        target_value: TargetValue<'_>,
        keep_unstored: bool,
    ) -> Result<(Vec<(u64, AnalyzedDocument)>, u64)> {
        // The live documents with `target_field`'s data and no stored value
        // to re-derive it from (Issue #1872), read from the segment's stored
        // documents as written, before any value is converted below: an
        // empty array that a single-valued option turns into no value is a
        // stored value, rebuilt with nothing kept. With `analyzer` `None`
        // the new option indexes nothing, so there is nothing to keep or
        // count. A deleted document may be in the set (the reader leaves
        // out only those of the segment's own bitmap); Pass 2 skips it.
        let unstored = match analyzer {
            Some(_) => documents_without_stored_value(reader, target_field, &|_| false, false)?,
            None => RoaringTreemap::new(),
        };
        // `target_field`'s existing terms and points are read only to keep
        // those of such documents, and not at all when there are none.
        let keep = keep_unstored && !unstored.is_empty();
        let mut kept_terms: AHashMap<u64, Vec<AnalyzedTerm>> = AHashMap::new();
        let mut kept_without_positions: AHashSet<u64> = AHashSet::new();
        let mut kept_points: AHashMap<u64, Vec<Vec<f64>>> = AHashMap::new();

        // Pass 1: bucket postings into per-doc analyzed terms, EXCEPT
        // `target_field` — its old postings were built under the previous
        // analyzer/indexed setting and are stale under the new one — unless
        // they are kept, apart from the others.
        let mut field_terms: AHashMap<u64, AHashMap<String, Vec<AnalyzedTerm>>> = AHashMap::new();
        if let Some(dict) = reader.term_dictionary()? {
            // As in `replay_segment_into_writer`, a cursor and each term's
            // entry it decodes (Issue #550).
            let mut cursor = dict.seek("")?;
            while let Some(term_key) = cursor.key() {
                let (field, term) = split_term_key(&reader.segment_info().segment_id, term_key)?;
                let is_target = field == target_field;
                if (keep || !is_target)
                    && let Some(mut iter) =
                        reader.postings_with_term_info(field, term, cursor.term_info()?)?
                {
                    while iter.next()? {
                        // See `reconstruct_segment`'s identical comment:
                        // `postings` already excludes deleted documents.
                        let doc_id = iter.doc_id();
                        let positions = iter.positions()?;
                        let freq = iter.term_freq();
                        if is_target {
                            if unstored.contains(doc_id) {
                                if positions.is_empty() {
                                    kept_without_positions.insert(doc_id);
                                }
                                push_replayed_terms(
                                    kept_terms.entry(doc_id).or_default(),
                                    term,
                                    positions,
                                    freq,
                                );
                            }
                            continue;
                        }
                        positions_by_field
                            .entry(field.to_string())
                            .or_insert_with(|| !positions.is_empty());
                        let terms = field_terms
                            .entry(doc_id)
                            .or_default()
                            .entry(field.to_string())
                            .or_default();
                        push_replayed_terms(terms, term, positions, freq);
                    }
                }
                cursor.advance()?;
            }
        }

        // BKD points, EXCEPT `target_field` for the same reason (a numeric
        // field switching `indexed: false -> true`, or being re-derived
        // for consistency, needs fresh points from its stored value) --
        // unless they are kept, as its postings are.
        let mut points: AHashMap<u64, AHashMap<String, Vec<Vec<f64>>>> = AHashMap::new();
        for field in reader.bkd_field_names()? {
            let field = field.as_str();
            let is_target = field == target_field;
            if is_target && !keep {
                continue;
            }
            if let Some(tree) = reader.get_bkd_tree(field)? {
                let mut visitor = CollectPointsVisitor::default();
                tree.intersect(&mut visitor)?;
                for (doc_id, point) in visitor.entries {
                    if deleted.contains(doc_id) {
                        continue;
                    }
                    if is_target {
                        if unstored.contains(doc_id) {
                            kept_points.entry(doc_id).or_default().push(point);
                        }
                        continue;
                    }
                    points
                        .entry(doc_id)
                        .or_default()
                        .entry(field.to_string())
                        .or_default()
                        .push(point);
                }
            }
        }

        // Every field name this segment ever recorded a length for,
        // fetched once (not per document) -- see `reconstruct_segment`'s
        // identical comment (Issue #1122).
        let recorded_length_fields = reader.norms_field_names()?;

        // Pass 2: assemble each live document, re-deriving `target_field`
        // from its stored value via the SAME per-value analysis
        // `InvertedIndexWriter::analyze_document` uses for fresh ingestion
        // (`analyze_field_value`), so a rebuilt field is indistinguishable
        // from one indexed fresh under the new option.
        let highlight = reader.highlight_offsets()?;
        let mut out = Vec::new();
        let mut discarded = 0u64;
        for doc_id in reader.doc_ids()? {
            if deleted.contains(doc_id) {
                continue;
            }
            let Some(mut stored) = reader.document(doc_id)? else {
                continue;
            };
            match target_value {
                TargetValue::CoerceTo(option) => {
                    coerce_target_value(&mut stored, target_field, option, doc_id)?;
                }
                TargetValue::Discard => {
                    stored.fields.remove(target_field);
                }
            }

            let mut analyzed = AnalyzedDocument::new();
            analyzed.field_terms = field_terms.remove(&doc_id).unwrap_or_default();
            analyzed.point_values = points.remove(&doc_id).unwrap_or_default();

            for (field_name, value) in &stored.fields {
                if InvertedIndexWriter::is_doc_values_candidate(value) {
                    // `target_field` is pre-seeded by
                    // `rebuild_field_across_segments` with the field's NEW
                    // `doc_values` setting, so this never overrides it
                    // with the stale on-disk state (#1047, mirrors
                    // `positions_by_field`'s identical pre-seeding for
                    // `target_term_vectors`). A `.dv` that cannot be read
                    // fails the rebuild (Issue #1905).
                    if !doc_values_by_field.contains_key(field_name) {
                        let has_column = reader.doc_values_has_field(field_name)?;
                        doc_values_by_field.insert(field_name.clone(), has_column);
                    }
                }
                analyzed
                    .stored_fields
                    .insert(field_name.clone(), value.clone());
            }

            // `target_field` must not get a phantom `Some(0)` length
            // below when a document never had it at all (#1122) -- record
            // presence before the re-analysis block, which only inserts
            // into `field_terms` when re-analysis actually produced terms.
            let target_field_present_for_doc = stored.fields.contains_key(target_field);

            self.copy_highlight_records(
                highlight.as_deref(),
                doc_id,
                Some(target_field),
                &mut analyzed,
            );
            if let (Some(analyzer), Some(converted)) = (analyzer, stored.fields.get(target_field)) {
                let (terms, pts, record, readings) = analyze_field_value_for(
                    target_field,
                    converted,
                    analyzer,
                    target_position_increment_gap,
                    target_highlight_offsets,
                    target_readings,
                )?;
                if !readings.is_empty() {
                    analyzed
                        .term_readings
                        .insert(target_field.to_string(), readings);
                }
                if !terms.is_empty() {
                    analyzed.field_terms.insert(target_field.to_string(), terms);
                }
                if !pts.is_empty() {
                    analyzed.point_values.insert(target_field.to_string(), pts);
                }
                if let Some(record) = record {
                    analyzed
                        .highlight_tokens
                        .insert(target_field.to_string(), record);
                }
            }
            // `analyzer.is_none()` (switching to `indexed: false`):
            // `target_field`'s terms/points are already absent (Pass 1/1.5
            // skipped it above), so there is nothing further to do here.

            // A document without a stored value keeps its terms, points and
            // length, or is counted as discarded (Issue #1872). Postings
            // without positions are not kept for a field whose positions the
            // rebuild stores: the writer would give them position 0.
            let mut kept_length = None;
            if unstored.contains(doc_id) {
                let lacks_positions = positions_by_field
                    .get(target_field)
                    .copied()
                    .unwrap_or(false)
                    && kept_without_positions.contains(&doc_id);
                if keep && !lacks_positions {
                    if let Some(terms) = kept_terms.remove(&doc_id) {
                        analyzed.field_terms.insert(target_field.to_string(), terms);
                    }
                    if let Some(pts) = kept_points.remove(&doc_id) {
                        analyzed.point_values.insert(target_field.to_string(), pts);
                    }
                    kept_length = reader.field_length(doc_id, target_field)?;
                } else {
                    discarded += 1;
                }
            }

            let mut indexed_fields: AHashSet<String> =
                analyzed.field_terms.keys().cloned().collect();
            indexed_fields.extend(recorded_length_fields.iter().cloned());
            for field_name in indexed_fields {
                if field_name == target_field {
                    // Only record a length when `target_field` was
                    // actually (re)analyzed for this document -- covers
                    // the field re-analyzing to zero tokens (#1122, via
                    // `map_or(0, ..)` since a zero-token result leaves no
                    // `field_terms` entry) without inventing a length for
                    // a document that never had the field at all.
                    if analyzer.is_some() && target_field_present_for_doc {
                        let len = analyzed
                            .field_terms
                            .get(target_field)
                            .map_or(0, |t| field_length_from_terms(t));
                        analyzed.field_lengths.insert(field_name, len);
                    } else if let Some(len) = kept_length {
                        analyzed.field_lengths.insert(field_name, len);
                    }
                } else if let Some(len) = reader.field_length(doc_id, &field_name)? {
                    analyzed.field_lengths.insert(field_name, len);
                }
            }

            out.push((doc_id, analyzed));
        }

        Ok((out, discarded))
    }

    /// Copy `doc_id`'s `.hlo` records from a source segment's `highlight`
    /// part into `analyzed` (Issue #596), as they are.
    ///
    /// Skips `except` (a field rebuild's target, whose records come from
    /// its re-analysis) and every field
    /// [`MergeConfig::field_highlight_offsets`] sets to `false`: the schema
    /// turned the option off, and a merge is where its records go.
    fn copy_highlight_records(
        &self,
        highlight: Option<&HighlightOffsetsReader>,
        doc_id: u64,
        except: Option<&str>,
        analyzed: &mut AnalyzedDocument,
    ) {
        let Some(highlight) = highlight else {
            return;
        };
        for field in highlight.field_names() {
            if Some(field) == except
                || self.config.field_highlight_offsets.get(field) == Some(&false)
            {
                continue;
            }
            if let Some(record) = highlight.record(field, doc_id) {
                analyzed
                    .highlight_tokens
                    .insert(field.to_string(), record.to_vec());
            }
        }
    }

    /// Add a source segment's reading counts to `writer` (Issue #2019),
    /// as they are.
    ///
    /// Skips `except` (a field rebuild's target, whose counts come from its
    /// re-analysis) and every field [`MergeConfig::field_readings`] sets to
    /// `false`: the schema turned the option off, and a merge is where its
    /// counts go.
    fn add_reading_counts(
        &self,
        reader: &SegmentReader,
        except: Option<&str>,
        writer: &mut InvertedIndexWriter,
    ) -> Result<()> {
        let Some(part) = reader.readings()? else {
            return Ok(());
        };
        writer.add_reading_counts(&part, |field| {
            Some(field) != except && self.config.field_readings.get(field) != Some(&false)
        });
        Ok(())
    }

    /// Verify the integrity of a merged segment.
    fn verify_merged_segment(&self, segment: &ManagedSegmentInfo) -> Result<()> {
        // The segment metadata's `doc_count` is `emitted.len()`, the number
        // of documents the replay *handed* to the writer; a merged segment
        // has no deletions, so `SegmentReader::doc_count` would just echo
        // that same number back. Compare it against the stored-fields
        // header instead — the number of documents that actually reached
        // disk (Issue #1166). A flush that wrote only part of the replay
        // (e.g. a mid-replay auto-flush into unregistered files) shows up
        // here as a mismatch rather than as silently lost documents.
        let info = &segment.segment_info;
        let reader = SegmentReader::open(info.clone(), self.storage.clone())?;
        // Every part was just written with a footer, so every part must
        // carry one that matches (Issue #1214).
        reader.check_integrity(true)?;
        match reader.stored_doc_count()? {
            Some(written) if written != info.doc_count => {
                return Err(LaurusError::index(format!(
                    "Document count mismatch after merge: segment {} claims {} documents but \
                     its stored-fields part holds {written}",
                    info.segment_id, info.doc_count
                )));
            }
            // A merge whose every source document was deleted writes no
            // files at all (`flush_buffered_to_segment` returns early on an
            // empty buffer), so "no `.docs`" is correct exactly when nothing
            // was emitted.
            None if info.doc_count > 0 => {
                return Err(LaurusError::index(format!(
                    "merged segment {} claims {} documents but has no stored-fields part",
                    info.segment_id, info.doc_count
                )));
            }
            _ => {}
        }

        // The `.ids` part must list exactly the documents the segment claims
        // (Issue #1210): a later deletion trusts it to decide whether this
        // segment holds a doc, and a set missing one would make that
        // deletion skip a live copy.
        if info.doc_count > 0 {
            match read_doc_id_set(self.storage.as_ref(), &info.segment_id)? {
                Some(ids)
                    if ids.len() == info.doc_count
                        && ids.min() == Some(info.min_doc_id)
                        && ids.max() == Some(info.max_doc_id) => {}
                Some(ids) => {
                    return Err(LaurusError::index(format!(
                        "merged segment {} claims {} documents in [{}, {}] but its doc-id set \
                         holds {} in [{:?}, {:?}]",
                        info.segment_id,
                        info.doc_count,
                        info.min_doc_id,
                        info.max_doc_id,
                        ids.len(),
                        ids.min(),
                        ids.max()
                    )));
                }
                None => {
                    return Err(LaurusError::index(format!(
                        "merged segment {} claims {} documents but has no doc-id set",
                        info.segment_id, info.doc_count
                    )));
                }
            }
        }
        Ok(())

        // TODO: Add more verification checks
        // - Posting list consistency
        // - Document field validation
    }

    /// Get merge configuration.
    pub fn get_config(&self) -> &MergeConfig {
        &self.config
    }
}

/// BKD visitor that enumerates **every** `(doc_id, point)` entry in a tree.
///
/// Used by the merge to read back all stored points (Issue #758). `compare`
/// always returns [`CellRelation::Crosses`] so the traversal descends to every
/// leaf and yields each point through `visit` (a `CellRelation::Inside` verdict
/// would report doc ids via `visit_inside` *without* the point coordinates,
/// which the merge needs). `visit_inside` is therefore never called.
#[derive(Default)]
struct CollectPointsVisitor {
    entries: Vec<(u64, Vec<f64>)>,
}

impl IntersectVisitor for CollectPointsVisitor {
    fn compare(&self, _cell: &AABB) -> CellRelation {
        // Force a full descent so every point is reported via `visit`.
        CellRelation::Crosses
    }

    fn visit_inside(&mut self, _doc_id: u64) {
        // Unreachable: `compare` never returns `Inside`. Points (not just doc
        // ids) are required, so all entries must arrive through `visit`.
    }

    fn visit(&mut self, doc_id: u64, point: &[f64]) {
        self.entries.push((doc_id, point.to_vec()));
    }
}

impl MergeEngine {
    /// Open a source segment for replay or reconstruction, carrying the index
    /// analyzer into the reader so a `.post`-less segment's terms are derived
    /// like the writer derived them (Issue #1196).
    ///
    /// The parts it will read by random access are verified first (Issue
    /// #1214): a merge rewrites what it reads under a new, valid checksum,
    /// so corruption let through here could no longer be detected.
    fn open_source_segment(
        &self,
        info: &crate::lexical::index::inverted::segment::SegmentInfo,
    ) -> Result<SegmentReader> {
        let reader = SegmentReader::open(info.clone(), self.storage.clone())?;
        reader.check_integrity(false)?;
        Ok(match &self.config.index_analyzer {
            Some(analyzer) => reader.with_analyzer(Arc::clone(analyzer)),
            None => reader,
        })
    }
}

/// Split a source segment's dictionary key into its field and term, refusing
/// a key without the `:` separator (Issue #1235).
///
/// The first `:` ends the field in an index written through `Engine`, which
/// refuses a field name holding one (`validate_field_name`, Issue #2007);
/// the lexical store under it does not check names.
///
/// The segment's dictionary load already refuses such a key, so this is
/// defence in depth. The merge used to skip it, which dropped the term's
/// postings from every rebuilt document for good.
fn split_term_key<'a>(segment_id: &str, term_key: &'a str) -> Result<(&'a str, &'a str)> {
    term_key.split_once(':').ok_or_else(|| {
        LaurusError::index(format!(
            "merge: segment {segment_id}: dictionary key {term_key:?} has no field separator — \
             segment is corrupted"
        ))
    })
}

/// Append the analyzed terms that make a writer write a source posting of
/// `term` again: one per stored position, so the rebuilt posting list
/// reproduces the positions, or one carrying the whole frequency for a
/// frequency-only posting.
fn push_replayed_terms(terms: &mut Vec<AnalyzedTerm>, term: &str, positions: Vec<u64>, freq: u64) {
    if positions.is_empty() {
        terms.push(AnalyzedTerm {
            term: term.to_string(),
            position: 0,
            frequency: freq as u32,
            offset: (0, 0),
        });
    } else {
        for pos in positions {
            terms.push(AnalyzedTerm {
                term: term.to_string(),
                position: pos as u32,
                frequency: freq as u32,
                offset: (0, 0),
            });
        }
    }
}

/// The documents of `reader` whose `field` data a field rebuild must keep
/// or discard, as it cannot re-derive it (Issue #1872): those with a norms
/// length for the field, so the field was indexed for them, and no stored
/// value of it.
///
/// The writer records a length for every field it gives terms (numeric,
/// Boolean and geo values give one too), and a merge copies the lengths, so
/// a length marks the documents with the field's terms or points. A segment
/// without the field's norms reads no stored document.
///
/// A document the segment holds deleted is left out by the reader itself:
/// [`SegmentReader::field_length`] answers `None` for it. `skip` leaves out
/// more, such as a writer's deletes since its last commit. With
/// `first_only`, it stops at the first document found.
///
/// Shared by the rebuild and by
/// [`MergeEngine::any_document_without_stored_value`], so that a dry run
/// and the rebuild it reports on decide alike.
fn documents_without_stored_value(
    reader: &SegmentReader,
    field: &str,
    skip: &dyn Fn(u64) -> bool,
    first_only: bool,
) -> Result<RoaringTreemap> {
    let mut found = RoaringTreemap::new();
    if !reader.norms_field_names()?.iter().any(|name| name == field) {
        return Ok(found);
    }
    for doc_id in reader.doc_ids()? {
        if skip(doc_id) {
            continue;
        }
        if reader.has_stored_field(doc_id, field)? == Some(false)
            && reader.field_length(doc_id, field)?.is_some()
        {
            found.insert(doc_id);
            if first_only {
                break;
            }
        }
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexical::index::inverted::segment::ManagedSegmentInfo;
    use crate::lexical::index::inverted::segment::SegmentInfo;

    use crate::storage::memory::MemoryStorage;
    use crate::storage::memory::MemoryStorageConfig;

    /// #541 — the deterministic gate.
    ///
    /// The merge used to expand the `.delmap`'s Roaring bitmap into a
    /// `Vec<u64>` and then an `AHashSet<u64>`, both discarded when the
    /// merge finished. This pins what that cost, without a stopwatch:
    /// wall-clock benchmarks are noise-dominated on this host, and no
    /// benchmark reaches `MergeEngine` at all.
    ///
    /// `serialized_size()` is the repository's own yardstick for this
    /// comparison — `DeletionBitmap::memory_usage` is defined as exactly
    /// that, and its doc comment records that it replaced "the previous
    /// `AHashSet::capacity()` heuristic".
    ///
    /// The point asserted is structural rather than a single ratio: over a
    /// dense run of deletions the bitmap's size **does not grow at all**
    /// while the hash set grows with the deletion count. A ratio measured
    /// at one size would have hidden that, and would also have been
    /// measured at whichever container boundary happened to be worst.
    ///
    /// The hash-set figure, `capacity() * size_of::<u64>()`, deliberately
    /// UNDERSTATES the old cost: it ignores hashbrown's one control byte
    /// per bucket and its 8/7 over-allocation, and ignores the `Vec<u64>`
    /// materialised alongside it. Every number here is a floor.
    #[test]
    fn roaring_deletion_set_is_far_smaller_than_the_hash_set_it_replaced() {
        use ahash::AHashSet;
        use roaring::RoaringTreemap;

        let mut measured: Vec<(u64, usize, usize)> = Vec::new();

        // Dense runs — the shape a segment accumulates over its life.
        for deleted_count in [4_096u64, 16_384, 65_536] {
            let mut bitmap = RoaringTreemap::new();
            for doc_id in 0..deleted_count {
                bitmap.insert(doc_id);
            }

            let old: AHashSet<u64> = bitmap.iter().collect();
            assert_eq!(
                old.len() as u64,
                bitmap.len(),
                "the substitution must be lossless at {deleted_count} deletions"
            );

            measured.push((
                deleted_count,
                bitmap.serialized_size(),
                old.capacity() * std::mem::size_of::<u64>(),
            ));
        }

        // The bitmap is flat across a 16x growth in deletions; the hash set
        // is not. This is the mechanism, and it is what makes the saving
        // scale with segment size rather than being a fixed discount.
        let bitmap_sizes: Vec<usize> = measured.iter().map(|(_, b, _)| *b).collect();
        assert!(
            bitmap_sizes.iter().all(|b| *b == bitmap_sizes[0]),
            "a dense run must stay one container regardless of length: {measured:?}"
        );

        let first = measured[0];
        let last = measured[measured.len() - 1];
        assert!(
            last.2 >= first.2 * 8,
            "the hash set must grow with the deletion count: {measured:?}"
        );

        // Even at the worst container boundary the hash set alone — before
        // counting the transient Vec — is several times the bitmap.
        for (count, roaring_bytes, hash_set_bytes) in &measured {
            let discarded_vec_bytes = (*count as usize) * std::mem::size_of::<u64>();
            assert!(
                hash_set_bytes >= &(6 * roaring_bytes),
                "at {count} deletions: hash set {hash_set_bytes} B vs bitmap {roaring_bytes} B, \
                 plus a further {discarded_vec_bytes} B of transient Vec"
            );
        }
    }

    /// #541 — `into_deleted_docs` must hand over exactly what
    /// `get_deleted_docs` used to collect, so switching the merge to the
    /// bitmap changes what it allocates and nothing else.
    #[test]
    fn into_deleted_docs_matches_the_vec_it_replaces() {
        use crate::maintenance::deletion::DeletionBitmap;

        let bitmap = DeletionBitmap::new("seg_x".to_string(), 0, 999);
        for doc_id in [3u64, 7, 42, 900, 999] {
            bitmap.delete_document(doc_id).unwrap();
        }

        let as_vec = bitmap.get_deleted_docs();
        let as_bitmap = bitmap.into_deleted_docs();

        assert_eq!(as_bitmap.len(), as_vec.len() as u64);
        assert_eq!(as_bitmap.iter().collect::<Vec<u64>>(), as_vec);
        for doc_id in &as_vec {
            assert!(as_bitmap.contains(*doc_id));
        }
        assert!(!as_bitmap.contains(4));
    }

    #[allow(dead_code)]
    fn create_test_segment(id: &str, doc_count: u64) -> ManagedSegmentInfo {
        let segment_info = SegmentInfo {
            segment_id: id.to_string(),
            doc_count,
            min_doc_id: 0,
            max_doc_id: doc_count.saturating_sub(1),
            generation: 1,
            has_deletions: false,
            deleted_count: None,
            shard_id: 0, // Added shard_id for test segments
        };

        ManagedSegmentInfo::new(segment_info)
    }

    #[test]
    fn test_merge_engine_creation() {
        let config = MergeConfig::default();
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        let engine = MergeEngine::new(config, storage);
        assert!(engine.config.verify_after_merge);
        assert!(engine.config.default_doc_values);
    }

    #[test]
    fn test_merge_config_default() {
        let config = MergeConfig::default();

        assert_eq!(
            config.use_compound,
            crate::lexical::index::inverted::compound::default_use_compound()
        );
        assert!(config.verify_after_merge);
        assert!(config.default_doc_values);
        assert!(config.field_doc_values.is_empty());
        assert!(config.index_analyzer.is_none());
    }

    #[test]
    fn test_merge_stats_space_savings() {
        let stats = MergeStats {
            size_before: 1000,
            size_after: 800,
            ..Default::default()
        };

        assert_eq!(stats.space_savings(), 20.0);

        let stats_zero = MergeStats {
            size_before: 0,
            size_after: 0,
            ..Default::default()
        };
        assert_eq!(stats_zero.space_savings(), 0.0);
    }

    use crate::data::{DataValue, Document};
    use crate::lexical::index::inverted::reader::{InvertedIndexReader, SegmentReader};
    use crate::lexical::index::inverted::writer::{InvertedIndexWriter, InvertedIndexWriterConfig};
    use crate::lexical::reader::LexicalIndexReader;

    fn text_int_doc(title: &str, num: i64) -> Document {
        Document::builder()
            .add_field("title", DataValue::Text(title.to_string()))
            .add_field("num", DataValue::Int64(num))
            .build()
    }

    /// Describe a segment a standalone writer just flushed (#1024: such
    /// writers register their segments nowhere, so the test provides the
    /// descriptor the manifest would normally hold).
    fn segment_info(
        seg_id: &str,
        doc_count: u64,
        min: u64,
        max: u64,
        generation: u64,
    ) -> SegmentInfo {
        SegmentInfo {
            segment_id: seg_id.to_string(),
            doc_count,
            min_doc_id: min,
            max_doc_id: max,
            generation,
            has_deletions: false,
            deleted_count: None,
            shard_id: 0,
        }
    }

    /// End-to-end correctness of the rewritten merge (Issue #753, closes #556):
    /// merging two segments must produce one segment that preserves the
    /// documents, their *typed* stored fields (int stays int — the #556 bug
    /// stringified everything), and their searchable postings.
    #[test]
    fn merge_preserves_docs_typed_fields_and_postings() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        // Two segments via two commits.
        let mut writer =
            InvertedIndexWriter::new(storage.clone(), InvertedIndexWriterConfig::default())
                .unwrap();
        let d0 = writer
            .add_document(text_int_doc("alpha bravo", 10))
            .unwrap();
        let d1 = writer
            .add_document(text_int_doc("bravo charlie", 20))
            .unwrap();
        writer.commit().unwrap(); // segment_000000
        let d2 = writer
            .add_document(text_int_doc("charlie delta", 30))
            .unwrap();
        writer.commit().unwrap(); // segment_000001
        drop(writer);

        let si0 = segment_info("segment_000000", 2, d0, d1, 0);
        let si1 = segment_info("segment_000001", 1, d2, d2, 1);
        let candidate = MergeCandidate {
            segments: vec![si0.segment_id.clone(), si1.segment_id.clone()],
            priority: 1.0,
            estimated_size: 0,
            strategy: MergeStrategy::SizeBased,
        };
        let engine = MergeEngine::new(MergeConfig::default(), storage.clone());
        let result = engine
            .merge_segments(
                &candidate,
                &[ManagedSegmentInfo::new(si0), ManagedSegmentInfo::new(si1)],
                &["merged_1".to_string()],
            )
            .unwrap()
            .into_iter()
            .next()
            .unwrap();

        // All three docs survive the merge (verify_after_merge also checks this).
        assert_eq!(result.new_segment.segment_info.doc_count, 3);

        // Typed stored fields round-trip: `num` stays an Int64 (the #556 bug
        // wrote it as a stringified value).
        let merged =
            SegmentReader::open(result.new_segment.segment_info.clone(), storage.clone()).unwrap();
        for (doc_id, expected) in [(d0, 10i64), (d1, 20), (d2, 30)] {
            let doc = merged
                .document(doc_id)
                .unwrap()
                .unwrap_or_else(|| panic!("doc {doc_id} missing after merge"));
            match doc.fields.get("num") {
                Some(DataValue::Int64(n)) => assert_eq!(*n, expected, "doc {doc_id} num"),
                other => panic!("doc {doc_id} `num` not Int64 after merge: {other:?}"),
            }
        }

        // Postings are reconstructed (not empty): "bravo" appears in d0 and d1.
        let reader = InvertedIndexReader::new(
            vec![result.new_segment.segment_info.clone()],
            storage.clone(),
            Default::default(),
        )
        .unwrap();
        let mut got = Vec::new();
        if let Some(mut it) = reader.postings("title", "bravo").unwrap() {
            while it.next().unwrap() {
                got.push(it.doc_id());
            }
        }
        got.sort_unstable();
        let mut want = vec![d0, d1];
        want.sort_unstable();
        assert_eq!(got, want, "`title:bravo` postings after merge");
    }

    /// #1083: after merging two segments, each field must keep its OWN
    /// `term_vectors` state independently — one field can carry positions
    /// while another does not, and the merged segment must not collapse
    /// them into a single index-wide setting. Run with both field-name
    /// orderings so the result cannot depend on `HashMap`/dictionary
    /// iteration order.
    #[test]
    fn merge_preserves_per_field_term_vectors_independently() {
        use crate::lexical::core::field::{FieldOption, TextOption};
        use crate::lexical::query::Query;
        use crate::lexical::query::phrase::PhraseQuery;

        let run = |vec_field: &str, novec_field: &str| {
            let storage: Arc<dyn Storage> =
                Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

            let mut fields = std::collections::HashMap::new();
            fields.insert(
                vec_field.to_string(),
                FieldOption::Text(TextOption {
                    term_vectors: true,
                    ..Default::default()
                }),
            );
            fields.insert(
                novec_field.to_string(),
                FieldOption::Text(TextOption {
                    term_vectors: false,
                    ..Default::default()
                }),
            );
            let config = InvertedIndexWriterConfig {
                fields,
                ..Default::default()
            };

            let mut writer = InvertedIndexWriter::new(storage.clone(), config).unwrap();
            let d0 = writer
                .add_document(
                    Document::builder()
                        .add_field(vec_field, DataValue::Text("quick brown fox".to_string()))
                        .add_field(novec_field, DataValue::Text("quick brown fox".to_string()))
                        .build(),
                )
                .unwrap();
            writer.commit().unwrap(); // segment_000000
            let d1 = writer
                .add_document(
                    Document::builder()
                        .add_field(vec_field, DataValue::Text("lazy dog".to_string()))
                        .add_field(novec_field, DataValue::Text("lazy dog".to_string()))
                        .build(),
                )
                .unwrap();
            writer.commit().unwrap(); // segment_000001
            drop(writer);

            let si0 = segment_info("segment_000000", 1, d0, d0, 0);
            let si1 = segment_info("segment_000001", 1, d1, d1, 1);
            let candidate = MergeCandidate {
                segments: vec![si0.segment_id.clone(), si1.segment_id.clone()],
                priority: 1.0,
                estimated_size: 0,
                strategy: MergeStrategy::SizeBased,
            };
            let engine = MergeEngine::new(MergeConfig::default(), storage.clone());
            let result = engine
                .merge_segments(
                    &candidate,
                    &[ManagedSegmentInfo::new(si0), ManagedSegmentInfo::new(si1)],
                    &["merged_1".to_string()],
                )
                .unwrap()
                .into_iter()
                .next()
                .unwrap();

            let reader = InvertedIndexReader::new(
                vec![result.new_segment.segment_info.clone()],
                storage.clone(),
                Default::default(),
            )
            .unwrap();

            let with_vectors =
                PhraseQuery::new(vec_field, vec!["quick".to_string(), "brown".to_string()]);
            let matcher = with_vectors.matcher(&reader).unwrap();
            assert!(
                !matcher.is_exhausted(),
                "{vec_field} must keep its positions after merge"
            );

            let without_vectors =
                PhraseQuery::new(novec_field, vec!["quick".to_string(), "brown".to_string()]);
            let matcher = without_vectors.matcher(&reader).unwrap();
            assert!(
                matcher.is_exhausted(),
                "{novec_field} must not have positions after merge"
            );
        };

        // Both orderings, so the result cannot depend on field-name sort order.
        run("a_vec", "b_novec");
        run("a_novec", "b_vec");
    }

    /// Issue #1164: a rollover must carry the pinned `field_term_positions`
    /// state forward into the next output segment's writer, not just the
    /// first one. Three single-document source segments, merged with a
    /// one-byte budget that forces a rollover after every source, so each
    /// of the three output buckets is built by its own writer -- if the
    /// rollover dropped the pin, only the FIRST bucket's writer would have
    /// detected `vec_field`'s positions from its source; buckets 2 and 3
    /// would re-detect from an empty `field_term_positions` map and could
    /// disagree.
    #[test]
    fn bounded_merge_carries_positions_pinning_into_every_rolled_over_bucket() {
        use crate::lexical::core::field::{FieldOption, TextOption};
        use crate::lexical::query::Query;
        use crate::lexical::query::phrase::PhraseQuery;

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        let mut fields = std::collections::HashMap::new();
        fields.insert(
            "vec_field".to_string(),
            FieldOption::Text(TextOption {
                term_vectors: true,
                ..Default::default()
            }),
        );
        let config = InvertedIndexWriterConfig {
            fields,
            ..Default::default()
        };

        let mut writer = InvertedIndexWriter::new(storage.clone(), config).unwrap();
        let mut doc_ids = Vec::new();
        for _ in 0..3 {
            let doc_id = writer
                .add_document(
                    Document::builder()
                        .add_field("vec_field", DataValue::Text("quick brown fox".to_string()))
                        .build(),
                )
                .unwrap();
            writer.commit().unwrap(); // one segment per document
            doc_ids.push(doc_id);
        }
        drop(writer);

        let managed: Vec<ManagedSegmentInfo> = (0..3)
            .map(|i| {
                ManagedSegmentInfo::new(segment_info(
                    &format!("segment_{i:06}"),
                    1,
                    doc_ids[i],
                    doc_ids[i],
                    i as u64,
                ))
            })
            .collect();
        let candidate = MergeCandidate {
            segments: managed
                .iter()
                .map(|m| m.segment_info.segment_id.clone())
                .collect(),
            priority: 1.0,
            estimated_size: 0,
            strategy: MergeStrategy::SizeBased,
        };
        let engine = MergeEngine::new(
            MergeConfig {
                max_merge_buffer_memory: 1,
                ..MergeConfig::default()
            },
            storage.clone(),
        );
        let results = engine
            .merge_segments(
                &candidate,
                &managed,
                &[
                    "merged_1".to_string(),
                    "merged_2".to_string(),
                    "merged_3".to_string(),
                ],
            )
            .unwrap();
        assert_eq!(
            results.len(),
            3,
            "sanity: the one-byte budget must have rolled over after every source"
        );

        let reader = InvertedIndexReader::new(
            results
                .iter()
                .map(|r| r.new_segment.segment_info.clone())
                .collect(),
            storage.clone(),
            Default::default(),
        )
        .unwrap();
        let phrase = PhraseQuery::new("vec_field", vec!["quick".to_string(), "brown".to_string()]);
        let mut matcher = phrase.matcher(&reader).unwrap();
        let mut hits = 0;
        while !matcher.is_exhausted() {
            hits += 1;
            matcher.next().unwrap();
        }
        assert_eq!(
            hits, 3,
            "the term_vectors pin must survive every rollover, so all three \
             single-document buckets keep their positions"
        );
    }

    /// #1234: a merge must not reset a term's frequency to 1 in a field
    /// that does not store positions (`term_vectors: false`).
    ///
    /// `replay_segment_into_writer` collapses a frequency-only posting's
    /// occurrences into a single `AnalyzedTerm` carrying the source
    /// segment's original frequency; before the fix,
    /// `add_analyzed_document_to_index` ignored that frequency and
    /// rebuilt the posting from the replayed term count, which is always
    /// 1 for a collapsed posting. "cat" occurs 3 times in `d0`, alone in
    /// its own segment, so the merge exercises the replay path and the
    /// frequency it carries.
    #[test]
    fn merge_preserves_term_frequency_in_a_field_without_positions() {
        use crate::lexical::core::field::{FieldOption, TextOption};

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        let mut fields = std::collections::HashMap::new();
        fields.insert(
            "body".to_string(),
            FieldOption::Text(TextOption {
                term_vectors: false,
                ..Default::default()
            }),
        );
        let config = InvertedIndexWriterConfig {
            fields,
            ..Default::default()
        };

        let mut writer = InvertedIndexWriter::new(storage.clone(), config).unwrap();
        let d0 = writer
            .add_document(
                Document::builder()
                    .add_field("body", DataValue::Text("cat cat cat".to_string()))
                    .build(),
            )
            .unwrap();
        writer.commit().unwrap(); // segment_000000
        let d1 = writer
            .add_document(
                Document::builder()
                    .add_field("body", DataValue::Text("dog".to_string()))
                    .build(),
            )
            .unwrap();
        writer.commit().unwrap(); // segment_000001
        drop(writer);

        let si0 = segment_info("segment_000000", 1, d0, d0, 0);
        let si1 = segment_info("segment_000001", 1, d1, d1, 1);
        let candidate = MergeCandidate {
            segments: vec![si0.segment_id.clone(), si1.segment_id.clone()],
            priority: 1.0,
            estimated_size: 0,
            strategy: MergeStrategy::SizeBased,
        };
        let engine = MergeEngine::new(MergeConfig::default(), storage.clone());
        let result = engine
            .merge_segments(
                &candidate,
                &[ManagedSegmentInfo::new(si0), ManagedSegmentInfo::new(si1)],
                &["merged_1".to_string()],
            )
            .unwrap()
            .into_iter()
            .next()
            .unwrap();

        let reader = InvertedIndexReader::new(
            vec![result.new_segment.segment_info.clone()],
            storage.clone(),
            Default::default(),
        )
        .unwrap();

        let mut it = reader
            .postings("body", "cat")
            .unwrap()
            .expect("\"cat\" must survive the merge");
        assert!(it.next().unwrap(), "posting for \"cat\" must have a match");
        assert_eq!(it.doc_id(), d0);
        assert_eq!(
            it.term_freq(),
            3,
            "merge must not reset \"cat\"'s frequency to 1"
        );
        assert!(
            !it.next().unwrap(),
            "\"cat\" must appear in exactly one document"
        );
    }

    /// #1047: mirrors [`merge_preserves_per_field_term_vectors_independently`]
    /// for DocValues -- after merging two segments, each field must keep its
    /// OWN `doc_values` state independently, detected per field from what
    /// each source segment actually has on disk (`MergeConfig::default()`,
    /// no schema override). Run with both field-name orderings.
    #[test]
    fn merge_preserves_per_field_doc_values_independently() {
        use crate::lexical::core::field::{FieldOption, TextOption};

        let run = |dv_field: &str, nodv_field: &str| {
            let storage: Arc<dyn Storage> =
                Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

            let mut fields = std::collections::HashMap::new();
            fields.insert(
                dv_field.to_string(),
                FieldOption::Text(TextOption {
                    doc_values: true,
                    ..Default::default()
                }),
            );
            fields.insert(
                nodv_field.to_string(),
                FieldOption::Text(TextOption {
                    doc_values: false,
                    ..Default::default()
                }),
            );
            let config = InvertedIndexWriterConfig {
                fields,
                ..Default::default()
            };

            let mut writer = InvertedIndexWriter::new(storage.clone(), config).unwrap();
            let d0 = writer
                .add_document(
                    Document::builder()
                        .add_field(dv_field, DataValue::Text("alpha".to_string()))
                        .add_field(nodv_field, DataValue::Text("alpha".to_string()))
                        .build(),
                )
                .unwrap();
            writer.commit().unwrap(); // segment_000000
            let d1 = writer
                .add_document(
                    Document::builder()
                        .add_field(dv_field, DataValue::Text("bravo".to_string()))
                        .add_field(nodv_field, DataValue::Text("bravo".to_string()))
                        .build(),
                )
                .unwrap();
            writer.commit().unwrap(); // segment_000001
            drop(writer);

            let si0 = segment_info("segment_000000", 1, d0, d0, 0);
            let si1 = segment_info("segment_000001", 1, d1, d1, 1);
            let candidate = MergeCandidate {
                segments: vec![si0.segment_id.clone(), si1.segment_id.clone()],
                priority: 1.0,
                estimated_size: 0,
                strategy: MergeStrategy::SizeBased,
            };
            let engine = MergeEngine::new(MergeConfig::default(), storage.clone());
            let result = engine
                .merge_segments(
                    &candidate,
                    &[ManagedSegmentInfo::new(si0), ManagedSegmentInfo::new(si1)],
                    &["merged_1".to_string()],
                )
                .unwrap()
                .into_iter()
                .next()
                .unwrap();

            let merged =
                SegmentReader::open(result.new_segment.segment_info.clone(), storage.clone())
                    .unwrap();
            assert!(
                merged.doc_values_has_field(dv_field).unwrap(),
                "{dv_field} must keep its DocValues column after merge"
            );
            assert!(
                !merged.doc_values_has_field(nodv_field).unwrap(),
                "{nodv_field} must not have a DocValues column after merge"
            );
        };

        // Both orderings, so the result cannot depend on field-name sort order.
        run("a_dv", "b_nodv");
        run("a_nodv", "b_dv");
    }

    /// #1047: the merge's CURRENT schema (`MergeConfig::field_doc_values`)
    /// must win over a source segment's stale on-disk DocValues state --
    /// the deliberate deviation from `term_vectors`' detection-only
    /// resolution (Issue #1047's design rationale: a DocValues column can
    /// always be regenerated from `stored_fields`, so there is no harm in
    /// re-deriving it from the current schema on every merge).
    #[test]
    fn merge_resolves_doc_values_from_the_current_schema_over_stale_segments() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        // Written with a bare (pre-flag-change) writer, so "notes" gets a
        // DocValues column the ordinary way (doc_values defaults to true).
        let mut writer =
            InvertedIndexWriter::new(storage.clone(), InvertedIndexWriterConfig::default())
                .unwrap();
        let d0 = writer
            .add_document(
                Document::builder()
                    .add_field("title", DataValue::Text("alpha".to_string()))
                    .add_field("notes", DataValue::Text("legacy note".to_string()))
                    .build(),
            )
            .unwrap();
        writer.commit().unwrap(); // segment_000000
        drop(writer);

        let si0 = segment_info("segment_000000", 1, d0, d0, 0);
        assert!(
            SegmentReader::open(si0.clone(), storage.clone())
                .unwrap()
                .doc_values_has_field("notes")
                .unwrap(),
            "sanity: the source segment must have the column before the merge"
        );

        // The schema has SINCE changed "notes" to `doc_values: false`. Even
        // though the only source segment still has the column on disk, the
        // merge must honor the new schema.
        let mut field_doc_values = std::collections::HashMap::new();
        field_doc_values.insert("notes".to_string(), false);
        let config = MergeConfig {
            field_doc_values,
            ..MergeConfig::default()
        };
        let candidate = MergeCandidate {
            segments: vec![si0.segment_id.clone()],
            priority: 1.0,
            estimated_size: 0,
            strategy: MergeStrategy::SizeBased,
        };
        let engine = MergeEngine::new(config, storage.clone());
        let result = engine
            .merge_segments(
                &candidate,
                &[ManagedSegmentInfo::new(si0)],
                &["merged_1".to_string()],
            )
            .unwrap()
            .into_iter()
            .next()
            .unwrap();

        let merged =
            SegmentReader::open(result.new_segment.segment_info.clone(), storage.clone()).unwrap();
        assert!(
            !merged.doc_values_has_field("notes").unwrap(),
            "the current schema's doc_values: false must win over the \
             source segment's on-disk column"
        );
        assert!(
            merged.doc_values_has_field("title").unwrap(),
            "a field the schema doesn't mention still detects from the source segment"
        );
    }

    /// #1047: a source segment with no value at all for some field must
    /// not be misread as that field having opted out of DocValues --
    /// another segment's real column, and its values, must still survive
    /// the merge intact. Deliberately processes the value-less segment
    /// FIRST so a naive "first segment seen decides" bug (as opposed to
    /// "first segment that actually HAS the field decides") would be
    /// caught.
    #[test]
    fn merge_does_not_misdetect_a_valueless_field_as_opted_out() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        let mut writer =
            InvertedIndexWriter::new(storage.clone(), InvertedIndexWriterConfig::default())
                .unwrap();
        // segment_000000: no "extra" field at all.
        let d0 = writer
            .add_document(
                Document::builder()
                    .add_field("title", DataValue::Text("alpha".to_string()))
                    .build(),
            )
            .unwrap();
        writer.commit().unwrap();
        // segment_000001: "extra" is present, with its own real column.
        let d1 = writer
            .add_document(
                Document::builder()
                    .add_field("title", DataValue::Text("bravo".to_string()))
                    .add_field("extra", DataValue::Text("present".to_string()))
                    .build(),
            )
            .unwrap();
        writer.commit().unwrap();
        drop(writer);

        let si0 = segment_info("segment_000000", 1, d0, d0, 0);
        let si1 = segment_info("segment_000001", 1, d1, d1, 1);
        let candidate = MergeCandidate {
            segments: vec![si0.segment_id.clone(), si1.segment_id.clone()],
            priority: 1.0,
            estimated_size: 0,
            strategy: MergeStrategy::SizeBased,
        };
        let engine = MergeEngine::new(MergeConfig::default(), storage.clone());
        let result = engine
            .merge_segments(
                &candidate,
                &[ManagedSegmentInfo::new(si0), ManagedSegmentInfo::new(si1)],
                &["merged_1".to_string()],
            )
            .unwrap()
            .into_iter()
            .next()
            .unwrap();

        let merged =
            SegmentReader::open(result.new_segment.segment_info.clone(), storage.clone()).unwrap();
        assert!(
            merged.doc_values_has_field("extra").unwrap(),
            "segment_000000 having no value for \"extra\" at all must not be \
             misread as an opt-out; segment_000001's real column must still win"
        );
        assert_eq!(
            merged.get_doc_value("extra", d1).unwrap(),
            Some(DataValue::Text("present".to_string())),
            "the merged value itself must be intact"
        );
    }

    /// #1122: a field that analyzes to zero tokens has no term postings,
    /// so `reconstruct_segment`'s old `field_terms.keys()`-only enumeration
    /// silently dropped its length across a merge (`Some(0)` -> `None`).
    ///
    /// The normal flush path (`InvertedIndexWriter::analyze_document`)
    /// never records `Some(0)` in the first place -- it skips inserting a
    /// field into `field_terms`/`field_lengths` whenever analysis produces
    /// no terms. `DocumentParser::parse` has no such guard (Issue #1114's
    /// investigation), so this fixture goes through
    /// `DocumentParser::parse` + `InvertedIndexWriter::add_analyzed_document`
    /// -- the exact usage `add_analyzed_document`'s own doc comment
    /// recommends -- to produce a document with a real, recorded zero
    /// length to begin with.
    #[test]
    fn merge_preserves_a_zero_length_field_produced_by_document_parser() {
        use crate::analysis::analyzer::per_field::PerFieldAnalyzer;
        use crate::analysis::analyzer::standard::StandardAnalyzer;
        use crate::lexical::core::field::{FieldOption, TextOption};
        use crate::lexical::core::parser::DocumentParser;

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        let mut fields = std::collections::HashMap::new();
        fields.insert("body".to_string(), FieldOption::Text(TextOption::default()));
        let config = InvertedIndexWriterConfig {
            fields: fields.clone(),
            ..Default::default()
        };
        let mut writer = InvertedIndexWriter::new(storage.clone(), config).unwrap();

        let per_field = PerFieldAnalyzer::new(Arc::new(StandardAnalyzer::new().unwrap()));
        let doc_parser = DocumentParser::new(Arc::new(per_field)).with_fields(fields);
        let analyzed = doc_parser
            .parse(Document::builder().add_text("body", "").build())
            .unwrap();
        assert_eq!(
            analyzed.field_lengths.get("body"),
            Some(&0),
            "test precondition: DocumentParser must record a zero length, \
             not skip the field entirely"
        );
        let d0 = writer.add_analyzed_document(analyzed).unwrap();
        writer.commit().unwrap(); // segment_000000

        let d1 = writer
            .add_document(
                Document::builder()
                    .add_text("body", "quick brown fox")
                    .build(),
            )
            .unwrap();
        writer.commit().unwrap(); // segment_000001
        drop(writer);

        let si0 = segment_info("segment_000000", 1, d0, d0, 0);
        assert_eq!(
            SegmentReader::open(si0.clone(), storage.clone())
                .unwrap()
                .field_length(d0, "body")
                .unwrap(),
            Some(0),
            "pre-merge: the zero-token field must read back as Some(0)"
        );

        let si1 = segment_info("segment_000001", 1, d1, d1, 1);
        let candidate = MergeCandidate {
            segments: vec![si0.segment_id.clone(), si1.segment_id.clone()],
            priority: 1.0,
            estimated_size: 0,
            strategy: MergeStrategy::SizeBased,
        };
        let engine = MergeEngine::new(MergeConfig::default(), storage.clone());
        let result = engine
            .merge_segments(
                &candidate,
                &[ManagedSegmentInfo::new(si0), ManagedSegmentInfo::new(si1)],
                &["merged_1".to_string()],
            )
            .unwrap()
            .into_iter()
            .next()
            .unwrap();

        let merged =
            SegmentReader::open(result.new_segment.segment_info.clone(), storage.clone()).unwrap();
        assert_eq!(
            merged.field_length(d0, "body").unwrap(),
            Some(0),
            "post-merge: the zero-token field's length must survive as \
             Some(0), not vanish to None"
        );
        assert!(
            merged.field_length(d1, "body").unwrap().unwrap() > 0,
            "sanity: the ordinary document's real length must be unaffected"
        );
    }

    /// #1122 via the field-rebuild path (`reconstruct_segment_with_field_override`,
    /// Issue #1081): `target_field` itself re-analyzing to zero tokens must
    /// also survive as `Some(0)`, not `None` -- and a document that never
    /// had `target_field` at all must not gain a phantom `Some(0)` merely
    /// because the field is in the segment's recorded-length set.
    #[test]
    fn field_rebuild_preserves_a_target_field_that_re_analyzes_to_zero_tokens() {
        use crate::analysis::analyzer::per_field::PerFieldAnalyzer;
        use crate::analysis::analyzer::standard::StandardAnalyzer;
        use crate::lexical::core::field::{FieldOption, TextOption};
        use crate::lexical::core::parser::DocumentParser;

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        let mut fields = std::collections::HashMap::new();
        fields.insert("body".to_string(), FieldOption::Text(TextOption::default()));
        fields.insert(
            "other".to_string(),
            FieldOption::Text(TextOption::default()),
        );
        let config = InvertedIndexWriterConfig {
            fields: fields.clone(),
            ..Default::default()
        };
        let mut writer = InvertedIndexWriter::new(storage.clone(), config).unwrap();

        // d0: "body" recorded as Some(0) via DocumentParser (same
        // precondition as the plain-merge test above) -- this is what the
        // rebuild's re-analysis of the still-empty stored value must
        // reproduce.
        let per_field = PerFieldAnalyzer::new(Arc::new(StandardAnalyzer::new().unwrap()));
        let doc_parser = DocumentParser::new(Arc::new(per_field)).with_fields(fields);
        let analyzed = doc_parser
            .parse(Document::builder().add_text("body", "").build())
            .unwrap();
        let d0 = writer.add_analyzed_document(analyzed).unwrap();

        // d1: no "body" field at all -- must never gain a phantom length.
        let d1 = writer
            .add_document(Document::builder().add_text("other", "hello").build())
            .unwrap();
        writer.commit().unwrap(); // segment_000000
        drop(writer);

        let si0 = segment_info("segment_000000", 2, d0.min(d1), d0.max(d1), 0);
        assert_eq!(
            SegmentReader::open(si0.clone(), storage.clone())
                .unwrap()
                .field_length(d1, "body")
                .unwrap(),
            None,
            "sanity: a document without the field has no recorded length"
        );

        let rebuild_analyzer: Arc<dyn Analyzer> = Arc::new(PerFieldAnalyzer::new(Arc::new(
            StandardAnalyzer::new().unwrap(),
        )));
        let engine = MergeEngine::new(MergeConfig::default(), storage.clone());
        let (results, _) = engine
            .rebuild_field_across_segments(
                &[ManagedSegmentInfo::new(si0)],
                "body",
                &FieldOption::Text(crate::lexical::core::field::TextOption::default()),
                Some(&rebuild_analyzer),
                false,
                false,
                crate::lexical::core::field::DEFAULT_POSITION_INCREMENT_GAP,
                false,
                &["segment_rebuilt".to_string()],
            )
            .unwrap();
        assert_eq!(results.len(), 1);

        let rebuilt =
            SegmentReader::open(results[0].new_segment.segment_info.clone(), storage).unwrap();
        assert_eq!(
            rebuilt.field_length(d0, "body").unwrap(),
            Some(0),
            "the rebuilt target_field's zero-token re-analysis must survive \
             as Some(0), not None"
        );
        assert_eq!(
            rebuilt.field_length(d1, "body").unwrap(),
            None,
            "a document that never had target_field must not gain a \
             phantom Some(0) from being in the segment's recorded-length set"
        );
    }

    /// Issue #1872: a field rebuild keeps or discards the data of exactly
    /// the live documents with a norms length of the field and no stored
    /// value of it, and the read-only check finds exactly those.
    ///
    /// One segment holds a document of each kind: with a stored value; a
    /// term and a length but no stored value; a deleted copy of the
    /// latter; without the field; with an empty array stored, which the
    /// single-valued option turns into no value; and with a length of zero
    /// (a value that analyzed to no token) but no stored value.
    #[test]
    fn a_field_rebuild_keeps_or_counts_the_documents_without_a_stored_value() {
        use crate::analysis::analyzer::standard::StandardAnalyzer;
        use crate::data::DataValue;
        use crate::lexical::core::analyzed::{AnalyzedDocument, AnalyzedTerm};
        use crate::lexical::core::field::{FieldOption, TextOption};

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut fields = std::collections::HashMap::new();
        fields.insert("v".to_string(), FieldOption::Text(TextOption::default()));
        fields.insert(
            "other".to_string(),
            FieldOption::Text(TextOption::default()),
        );
        let mut writer = InvertedIndexWriter::new(
            storage.clone(),
            InvertedIndexWriterConfig {
                fields,
                ..Default::default()
            },
        )
        .unwrap();
        let mut add = |terms: bool, length: Option<u32>, stored: Option<DataValue>| {
            let mut doc = AnalyzedDocument::new();
            if terms {
                doc.field_terms.insert(
                    "v".to_string(),
                    vec![AnalyzedTerm::new("alpha".to_string(), 0, 1, (0, 5))],
                );
            }
            if let Some(length) = length {
                doc.field_lengths.insert("v".to_string(), length);
            }
            if let Some(value) = stored {
                doc.stored_fields.insert("v".to_string(), value);
            }
            doc.stored_fields
                .insert("other".to_string(), DataValue::Text("x".into()));
            writer.add_analyzed_document(doc).unwrap()
        };
        let stored = add(true, Some(1), Some(DataValue::Text("alpha".into())));
        let unstored = add(true, Some(1), None);
        let deleted = add(true, Some(1), None);
        let absent = add(false, None, None);
        let empty_array = add(true, Some(1), Some(DataValue::TextArray(Vec::new())));
        let zero_length = add(false, Some(0), None);
        writer.commit().unwrap();
        drop(writer);

        let ids = [stored, unstored, deleted, absent, empty_array, zero_length];
        let info = segment_info(
            "segment_000000",
            ids.len() as u64,
            *ids.iter().min().unwrap(),
            *ids.iter().max().unwrap(),
            0,
        );
        let reader = SegmentReader::open(info.clone(), storage.clone()).unwrap();
        let mut deletions = RoaringTreemap::new();
        deletions.insert(deleted);
        let analyzer: Arc<dyn Analyzer> = Arc::new(StandardAnalyzer::new().unwrap());
        let option = crate::engine::schema::FieldOption::Text(TextOption::default());
        let engine = MergeEngine::new(MergeConfig::default(), storage.clone());
        let rebuild = |keep_unstored: bool| {
            let mut positions = HashMap::from([("v".to_string(), true)]);
            engine
                .reconstruct_segment_with_field_override(
                    &reader,
                    &deletions,
                    &mut positions,
                    &mut HashMap::new(),
                    "v",
                    Some(&analyzer),
                    false,
                    false,
                    crate::lexical::core::field::DEFAULT_POSITION_INCREMENT_GAP,
                    TargetValue::CoerceTo(&option),
                    keep_unstored,
                )
                .unwrap()
        };

        let (_, discarded) = rebuild(false);
        assert_eq!(discarded, 2, "the unstored and the zero-length documents");

        let (docs, discarded) = rebuild(true);
        assert_eq!(discarded, 0);
        let doc = |id: u64| &docs.iter().find(|(doc_id, _)| *doc_id == id).unwrap().1;
        let terms = |id: u64| {
            doc(id)
                .field_terms
                .get("v")
                .map(|terms| terms.iter().map(|t| t.term.clone()).collect::<Vec<_>>())
        };
        assert!(
            docs.iter().all(|(id, _)| *id != deleted),
            "deleted is left out"
        );
        assert_eq!(
            terms(stored),
            Some(vec!["alpha".to_string()]),
            "re-analyzed once"
        );
        assert_eq!(terms(unstored), Some(vec!["alpha".to_string()]), "kept");
        assert_eq!(doc(unstored).field_lengths.get("v"), Some(&1), "kept");
        assert_eq!(doc(zero_length).field_lengths.get("v"), Some(&0), "kept");
        assert_eq!(terms(empty_array), None, "rebuilt from no value");
        assert_eq!(terms(absent), None);
        assert_eq!(doc(absent).field_lengths.get("v"), None);

        // The check reads the deletions from storage, which has none: the
        // deleted copy is found unless the pending deletions say otherwise.
        let found_with = |pending: &[u64]| {
            engine
                .any_document_without_stored_value(std::slice::from_ref(&info), "v", &|id| {
                    pending.contains(&id)
                })
                .unwrap()
        };
        assert!(found_with(&[]));
        assert!(found_with(&[unstored, zero_length]), "the deleted copy");
        assert!(!found_with(&[unstored, deleted, zero_length]));
        assert!(
            !engine
                .any_document_without_stored_value(std::slice::from_ref(&info), "other", &|_| {
                    false
                })
                .unwrap(),
            "every document has a stored value of other"
        );
    }

    /// Issue #1163: `resolve_owned_doc_ids` must replicate `perform_merge`'s
    /// long-standing "last-processed segment wins" collision policy exactly
    /// -- a doc_id belongs to the LAST segment (in processing order) that
    /// has it live; a doc_id live in only one segment belongs to that
    /// segment alone. Also confirms the disjoint-ranges fast path returns
    /// `None` (no resolution I/O) when no two segments could possibly
    /// collide.
    #[test]
    fn resolve_owned_doc_ids_matches_last_processed_segment_wins() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        // seg0 live {1, 5}, seg1 live {7}, seg2 live {5, 9} -- doc_id 5
        // collides between seg0 and seg2; the LAST one processed (seg2)
        // must own it.
        let build_segment = |name: &str, doc_ids: &[u64]| {
            let mut writer =
                InvertedIndexWriter::new(storage.clone(), InvertedIndexWriterConfig::default())
                    .unwrap();
            for &doc_id in doc_ids {
                writer
                    .upsert_analyzed_document(doc_id, AnalyzedDocument::new())
                    .unwrap();
            }
            writer.flush_buffered_to_segment(name).unwrap();
        };
        build_segment("seg0", &[1, 5]);
        build_segment("seg1", &[7]);
        build_segment("seg2", &[5, 9]);

        let seg0 = ManagedSegmentInfo::new(segment_info("seg0", 2, 1, 5, 0));
        let seg1 = ManagedSegmentInfo::new(segment_info("seg1", 1, 7, 7, 1));
        let seg2 = ManagedSegmentInfo::new(segment_info("seg2", 2, 5, 9, 2));

        assert!(
            MergeEngine::doc_id_ranges_overlap(&[&seg0, &seg1, &seg2]),
            "seg0's [1,5] and seg2's [5,9] ranges overlap"
        );

        let engine = MergeEngine::new(MergeConfig::default(), storage.clone());
        let owned = engine
            .resolve_owned_doc_ids(&[&seg0, &seg1, &seg2])
            .unwrap()
            .expect("overlapping ranges must trigger resolution, not the None fast path");

        assert_eq!(owned[0].iter().collect::<Vec<_>>(), vec![1]);
        assert_eq!(owned[1].iter().collect::<Vec<_>>(), vec![7]);
        assert_eq!(owned[2].iter().collect::<Vec<_>>(), vec![5, 9]);

        // Disjoint ranges: the common case must short-circuit to `None`
        // without ever opening a reader (these segment names deliberately
        // do not exist in storage -- opening one would panic/error).
        let disjoint_a = ManagedSegmentInfo::new(segment_info("nonexistent_a", 1, 100, 100, 0));
        let disjoint_b = ManagedSegmentInfo::new(segment_info("nonexistent_b", 1, 200, 200, 1));
        assert!(!MergeEngine::doc_id_ranges_overlap(&[
            &disjoint_a,
            &disjoint_b
        ]));
        assert!(
            engine
                .resolve_owned_doc_ids(&[&disjoint_a, &disjoint_b])
                .unwrap()
                .is_none()
        );
    }

    /// Issue #1163: an end-to-end regression for `perform_merge`'s doc_id
    /// collision policy -- previously completely untested anywhere in the
    /// repo, despite the function's own long-standing comment documenting
    /// the intended "last-processed segment wins" behavior. The collision
    /// is constructed directly (two independent handle-less writers, each
    /// upserting the same doc_id) since `Engine`'s update path cannot
    /// produce live cross-segment doc_id collisions in production -- see
    /// `resolve_owned_doc_ids`'s doc comment -- but the streaming rewrite's
    /// `owned`/`emitted` machinery must still handle it correctly as a
    /// defensive fallback.
    #[test]
    fn merge_with_overlapping_doc_ids_keeps_the_last_processed_copy() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        let build_segment = |name: &str, value: &str| {
            let mut writer =
                InvertedIndexWriter::new(storage.clone(), InvertedIndexWriterConfig::default())
                    .unwrap();
            let mut doc = AnalyzedDocument::new();
            doc.stored_fields
                .insert("title".to_string(), DataValue::Text(value.to_string()));
            doc.field_terms.insert(
                "title".to_string(),
                vec![AnalyzedTerm {
                    term: value.to_string(),
                    position: 0,
                    frequency: 1,
                    offset: (0, 0),
                }],
            );
            writer.upsert_analyzed_document(5, doc).unwrap();
            writer.flush_buffered_to_segment(name).unwrap();
        };
        build_segment("seg_a", "alpha");
        build_segment("seg_b", "bravo");

        let seg_a = segment_info("seg_a", 1, 5, 5, 0);
        let seg_b = segment_info("seg_b", 1, 5, 5, 1);
        let candidate = MergeCandidate {
            segments: vec![seg_a.segment_id.clone(), seg_b.segment_id.clone()],
            priority: 1.0,
            estimated_size: 0,
            strategy: MergeStrategy::SizeBased,
        };
        let engine = MergeEngine::new(MergeConfig::default(), storage.clone());
        let result = engine
            .merge_segments(
                &candidate,
                &[
                    ManagedSegmentInfo::new(seg_a),
                    ManagedSegmentInfo::new(seg_b),
                ],
                &["merged_1".to_string()],
            )
            .unwrap()
            .into_iter()
            .next()
            .unwrap();

        assert_eq!(
            result.new_segment.segment_info.doc_count, 1,
            "the collision must resolve to exactly one surviving document"
        );
        let merged =
            SegmentReader::open(result.new_segment.segment_info.clone(), storage.clone()).unwrap();
        let doc = merged.document(5).unwrap().unwrap();
        match doc.fields.get("title") {
            Some(DataValue::Text(t)) => assert_eq!(
                t, "bravo",
                "the later-processed segment's copy must win a doc_id collision"
            ),
            other => panic!("unexpected title field after merge: {other:?}"),
        }

        let reader = InvertedIndexReader::new(
            vec![result.new_segment.segment_info.clone()],
            storage.clone(),
            Default::default(),
        )
        .unwrap();
        let mut got_bravo = Vec::new();
        if let Some(mut it) = reader.postings("title", "bravo").unwrap() {
            while it.next().unwrap() {
                got_bravo.push(it.doc_id());
            }
        }
        assert_eq!(got_bravo, vec![5]);

        let alpha_survives = match reader.postings("title", "alpha").unwrap() {
            Some(mut it) => it.next().unwrap(),
            None => false,
        };
        assert!(
            !alpha_survives,
            "the losing segment's postings must not appear in the merged output"
        );
    }

    /// Issue #1163: field-setting detection (now `writer.pin_field_*`) must
    /// keep running over EVERY live document in a segment, including one
    /// that turns out to be a "losing" copy superseded by a
    /// later-processed segment -- the `owned` filter must only gate the
    /// expensive `AnalyzedDocument` assembly, never the cheap
    /// per-posting/per-value detection side effects. A regression that
    /// gated detection on `owned` would detect "title"'s positions state
    /// from seg_b (the winner) instead of seg_a (the loser, processed
    /// first), flipping the assertion below.
    ///
    /// Calls `replay_segment_into_writer` directly (bypassing
    /// `perform_merge`) for precise control over which segment "owns"
    /// doc 5.
    #[test]
    fn merge_detects_field_settings_from_a_losing_copy() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        // seg_a: doc 5's "title:widget" genuinely carries positions
        // (default `store_term_positions: true`). This is seg_a's only
        // document, so if detection were gated on ownership, seg_a would
        // contribute nothing.
        let mut writer_a =
            InvertedIndexWriter::new(storage.clone(), InvertedIndexWriterConfig::default())
                .unwrap();
        let mut doc_a = AnalyzedDocument::new();
        doc_a.field_terms.insert(
            "title".to_string(),
            vec![
                AnalyzedTerm {
                    term: "widget".to_string(),
                    position: 0,
                    frequency: 1,
                    offset: (0, 0),
                },
                AnalyzedTerm {
                    term: "widget".to_string(),
                    position: 1,
                    frequency: 1,
                    offset: (0, 0),
                },
            ],
        );
        writer_a.upsert_analyzed_document(5, doc_a).unwrap();
        writer_a.flush_buffered_to_segment("seg_a").unwrap();

        // seg_b: doc 5 (collides with seg_a, and wins) is written with
        // positions disabled -- if this segment's copy drove detection,
        // "title" would pin to `false`.
        let seg_b_config = InvertedIndexWriterConfig {
            store_term_positions: false,
            ..Default::default()
        };
        let mut writer_b = InvertedIndexWriter::new(storage.clone(), seg_b_config).unwrap();
        let mut doc_b = AnalyzedDocument::new();
        doc_b.field_terms.insert(
            "title".to_string(),
            vec![AnalyzedTerm {
                term: "gadget".to_string(),
                position: 0,
                frequency: 1,
                offset: (0, 0),
            }],
        );
        writer_b.upsert_analyzed_document(5, doc_b).unwrap();
        writer_b.flush_buffered_to_segment("seg_b").unwrap();

        let reader_a =
            SegmentReader::open(segment_info("seg_a", 1, 5, 5, 0), storage.clone()).unwrap();
        let reader_b =
            SegmentReader::open(segment_info("seg_b", 1, 5, 5, 1), storage.clone()).unwrap();

        // seg_a does not own doc 5 (seg_b, processed after it, does).
        let not_owned_by_a = RoaringTreemap::new();
        let mut owned_by_b = RoaringTreemap::new();
        owned_by_b.insert(5);

        let engine = MergeEngine::new(MergeConfig::default(), storage.clone());
        let mut out_writer =
            InvertedIndexWriter::new(storage.clone(), InvertedIndexWriterConfig::default())
                .unwrap();
        let mut emitted = RoaringTreemap::new();
        engine
            .replay_segment_into_writer(
                &reader_a,
                &RoaringTreemap::new(),
                Some(&not_owned_by_a),
                &mut emitted,
                &mut out_writer,
            )
            .unwrap();
        engine
            .replay_segment_into_writer(
                &reader_b,
                &RoaringTreemap::new(),
                Some(&owned_by_b),
                &mut emitted,
                &mut out_writer,
            )
            .unwrap();
        out_writer.flush_buffered_to_segment("merged").unwrap();

        let reader = InvertedIndexReader::new(
            vec![segment_info("merged", 1, 5, 5, 2)],
            storage.clone(),
            Default::default(),
        )
        .unwrap();
        let mut it = reader
            .postings("title", "gadget")
            .unwrap()
            .expect("doc 5's surviving term (from seg_b) must be present");
        assert!(it.next().unwrap());
        assert_eq!(it.doc_id(), 5);
        assert!(
            !it.positions().unwrap().is_empty(),
            "\"title\" must be detected as positions=true from seg_a's losing copy, \
             even though the surviving document came from seg_b (built with \
             positions disabled)"
        );
    }

    /// Issue #1163: `emitted` is a belt-and-braces safety net independent
    /// of `resolve_owned_doc_ids` -- if two segments were ever
    /// (mis-)configured to both own the same doc_id, the second attempt to
    /// emit it must be a hard error, not a silent duplicate in the merged
    /// output.
    #[test]
    fn replay_segment_into_writer_rejects_a_doc_id_emitted_twice() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut writer =
            InvertedIndexWriter::new(storage.clone(), InvertedIndexWriterConfig::default())
                .unwrap();
        writer
            .upsert_analyzed_document(5, AnalyzedDocument::new())
            .unwrap();
        writer.flush_buffered_to_segment("seg").unwrap();

        let reader = SegmentReader::open(segment_info("seg", 1, 5, 5, 0), storage.clone()).unwrap();
        let mut owned = RoaringTreemap::new();
        owned.insert(5);

        let engine = MergeEngine::new(MergeConfig::default(), storage.clone());
        let mut out_writer =
            InvertedIndexWriter::new(storage.clone(), InvertedIndexWriterConfig::default())
                .unwrap();
        let mut emitted = RoaringTreemap::new();
        engine
            .replay_segment_into_writer(
                &reader,
                &RoaringTreemap::new(),
                Some(&owned),
                &mut emitted,
                &mut out_writer,
            )
            .unwrap();

        let err = engine
            .replay_segment_into_writer(
                &reader,
                &RoaringTreemap::new(),
                Some(&owned),
                &mut emitted,
                &mut out_writer,
            )
            .unwrap_err();
        assert!(
            format!("{err:?}").contains("emitted twice"),
            "a doc_id emitted by two (mis-)owned segments must be a hard error: {err:?}"
        );
    }

    /// A source dictionary key without the `:` separator fails the replay
    /// and the field-override reconstruction instead of being skipped, which
    /// dropped the term's postings from every rebuilt document (Issue #1235).
    ///
    /// The segment's dictionary load refuses such a key first, so the
    /// doctored dictionary is put in place of the loaded one — on a loose
    /// segment whose `.dict` part is removed, as a reload would otherwise
    /// overwrite it.
    #[test]
    fn a_source_dictionary_key_without_a_field_separator_fails_the_merge() {
        use crate::lexical::index::structures::dictionary::TermDictionaryBuilder;

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut writer = InvertedIndexWriter::new(
            storage.clone(),
            InvertedIndexWriterConfig {
                use_compound: false,
                ..Default::default()
            },
        )
        .unwrap();
        let doc_id = writer.add_document(text_int_doc("alpha", 10)).unwrap();
        writer.flush_buffered_to_segment("seg").unwrap();
        let reader =
            SegmentReader::open(segment_info("seg", 1, doc_id, doc_id, 0), storage.clone())
                .unwrap();
        let engine = MergeEngine::new(MergeConfig::default(), storage.clone());
        let replay = |reader: &SegmentReader| {
            let mut out_writer =
                InvertedIndexWriter::new(storage.clone(), InvertedIndexWriterConfig::default())
                    .unwrap();
            engine.replay_segment_into_writer(
                reader,
                &RoaringTreemap::new(),
                None,
                &mut RoaringTreemap::new(),
                &mut out_writer,
            )
        };
        replay(&reader).expect("the segment as written replays");

        // `title:alpha` with its separator lost.
        let loaded = reader
            .term_dictionary()
            .unwrap()
            .expect("the segment has a term dictionary");
        assert!(loaded.get("title:alpha").is_some());
        let mut builder = TermDictionaryBuilder::new();
        for (key, info) in loaded.iter() {
            let key = if key == "title:alpha" {
                "titlealpha".to_string()
            } else {
                key
            };
            builder.add_term(key, info);
        }
        storage.delete_file("seg.dict").unwrap();
        reader.set_term_dictionary(Arc::new(builder.build().unwrap()));

        let assert_rejected = |result: Result<()>| match result {
            Err(LaurusError::Index(msg)) => {
                assert!(
                    msg.contains(
                        "merge: segment seg: dictionary key \"titlealpha\" has no field separator"
                    ),
                    "{msg}"
                );
                assert!(msg.contains("segment is corrupted"), "{msg}");
            }
            Err(other) => panic!("expected Index error, got {other:?}"),
            Ok(()) => panic!("a dictionary key without a field separator must fail the merge"),
        };
        assert_rejected(replay(&reader));
        assert_rejected(
            engine
                .reconstruct_segment_with_field_override(
                    &reader,
                    &RoaringTreemap::new(),
                    &mut HashMap::new(),
                    &mut HashMap::new(),
                    "num",
                    None,
                    false,
                    false,
                    0,
                    TargetValue::Discard,
                    false,
                )
                .map(|_| ()),
        );
    }

    /// Issue #550: the replay and the field-override reconstruction walk a
    /// segment's dictionary with a cursor and read each term's postings
    /// through the entry the cursor decodes, so that no term is looked up in
    /// the dictionary a second time.
    #[test]
    fn a_merge_looks_no_term_up_in_the_dictionary() {
        use crate::lexical::index::structures::dictionary::take_block_scans;

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut writer = InvertedIndexWriter::new(
            storage.clone(),
            InvertedIndexWriterConfig {
                use_compound: false,
                ..Default::default()
            },
        )
        .unwrap();
        let doc_ids: Vec<u64> = (0..300)
            .map(|i| {
                writer
                    .add_document(text_int_doc(&format!("t{i:04}"), i))
                    .unwrap()
            })
            .collect();
        writer.flush_buffered_to_segment("seg").unwrap();
        let info = segment_info("seg", 300, doc_ids[0], doc_ids[299], 0);
        let reader = SegmentReader::open(info, storage.clone()).unwrap();
        let terms = reader.term_dictionary().unwrap().unwrap().len();
        assert!(
            terms > 2 * 128,
            "the dictionary spans blocks: {terms} terms"
        );
        let engine = MergeEngine::new(MergeConfig::default(), storage.clone());
        let mut out_writer =
            InvertedIndexWriter::new(storage.clone(), InvertedIndexWriterConfig::default())
                .unwrap();

        take_block_scans();
        engine
            .replay_segment_into_writer(
                &reader,
                &RoaringTreemap::new(),
                None,
                &mut RoaringTreemap::new(),
                &mut out_writer,
            )
            .unwrap();
        assert_eq!(take_block_scans(), 0, "the replay looks no term up");
        let (rebuilt, _) = engine
            .reconstruct_segment_with_field_override(
                &reader,
                &RoaringTreemap::new(),
                &mut HashMap::new(),
                &mut HashMap::new(),
                "num",
                None,
                false,
                false,
                0,
                TargetValue::Discard,
                false,
            )
            .unwrap();
        assert_eq!(take_block_scans(), 0, "the reconstruction looks no term up");
        assert_eq!(rebuilt.len(), 300);
    }

    /// Issue #1163: `perform_merge`'s abort-on-error coverage widened to
    /// include source-segment reconstruction (previously, only the final
    /// `flush_buffered_to_segment` could fail while the writer existed --
    /// reconstruction ran entirely before the writer was even constructed).
    /// A read failure partway through the SECOND source segment, after the
    /// first has already been replayed into the writer's buffer, must
    /// still abort cleanly with no merged segment published.
    #[test]
    fn merge_aborts_without_publishing_when_a_source_read_fails() {
        use crate::storage::{StorageInput, StorageOutput};

        /// Storage decorator that fails the next `open_input` whose name
        /// has the armed prefix -- simulates a source-segment read failure
        /// partway through a merge.
        #[derive(Debug)]
        struct FailingReadStorage {
            inner: Arc<dyn Storage>,
            fail_open_with_prefix: parking_lot::Mutex<Option<String>>,
        }

        impl FailingReadStorage {
            fn fail_next_open_with_prefix(&self, prefix: &str) {
                *self.fail_open_with_prefix.lock() = Some(prefix.to_string());
            }
        }

        impl Storage for FailingReadStorage {
            fn open_input(&self, name: &str) -> Result<Box<dyn StorageInput>> {
                let armed = {
                    let mut guard = self.fail_open_with_prefix.lock();
                    if guard.as_ref().is_some_and(|p| name.starts_with(p)) {
                        *guard = None;
                        true
                    } else {
                        false
                    }
                };
                if armed {
                    return Err(LaurusError::storage(format!(
                        "injected read failure opening {name}"
                    )));
                }
                self.inner.open_input(name)
            }
            fn create_output(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
                self.inner.create_output(name)
            }
            fn create_output_append(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
                self.inner.create_output_append(name)
            }
            fn file_exists(&self, name: &str) -> bool {
                self.inner.file_exists(name)
            }
            fn delete_file(&self, name: &str) -> Result<()> {
                self.inner.delete_file(name)
            }
            fn rename_file(&self, old_name: &str, new_name: &str) -> Result<()> {
                self.inner.rename_file(old_name, new_name)
            }
            fn list_files(&self) -> Result<Vec<String>> {
                self.inner.list_files()
            }
            fn file_size(&self, name: &str) -> Result<u64> {
                self.inner.file_size(name)
            }
            fn sync(&self) -> Result<()> {
                self.inner.sync()
            }
            fn metadata(&self, name: &str) -> Result<crate::storage::FileMetadata> {
                self.inner.metadata(name)
            }
            fn create_temp_output(&self, prefix: &str) -> Result<(String, Box<dyn StorageOutput>)> {
                self.inner.create_temp_output(prefix)
            }
            fn close(&mut self) -> Result<()> {
                Ok(())
            }
        }

        let inner: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));

        let mut writer =
            InvertedIndexWriter::new(inner.clone(), InvertedIndexWriterConfig::default()).unwrap();
        let d0 = writer
            .add_document(text_int_doc("alpha bravo", 10))
            .unwrap();
        writer.commit().unwrap(); // segment_000000
        let d1 = writer
            .add_document(text_int_doc("charlie delta", 20))
            .unwrap();
        writer.commit().unwrap(); // segment_000001
        drop(writer);

        let si0 = segment_info("segment_000000", 1, d0, d0, 0);
        let si1 = segment_info("segment_000001", 1, d1, d1, 1);
        let candidate = MergeCandidate {
            segments: vec![si0.segment_id.clone(), si1.segment_id.clone()],
            priority: 1.0,
            estimated_size: 0,
            strategy: MergeStrategy::SizeBased,
        };

        let failing = Arc::new(FailingReadStorage {
            inner: inner.clone(),
            fail_open_with_prefix: parking_lot::Mutex::new(None),
        });
        // Fail opening the SECOND source segment's compound container --
        // by the time this fires, the first segment must already have been
        // replayed into the writer's buffer.
        failing.fail_next_open_with_prefix("segment_000001");
        let storage: Arc<dyn Storage> = failing;

        let engine = MergeEngine::new(MergeConfig::default(), storage.clone());
        let result = engine.merge_segments(
            &candidate,
            &[ManagedSegmentInfo::new(si0), ManagedSegmentInfo::new(si1)],
            &["merged_1".to_string()],
        );
        assert!(result.is_err(), "the injected read failure must surface");

        let leaked: Vec<String> = storage
            .list_files()
            .unwrap()
            .into_iter()
            .filter(|f| f.starts_with("merged_"))
            .collect();
        assert!(
            leaked.is_empty(),
            "a merge that fails during source reconstruction must not publish \
             any merged_* file: {leaked:?}"
        );
    }

    // ---- `verify_after_merge` checks what reached disk, Issue #1166 ------

    fn two_segment_candidate() -> MergeCandidate {
        MergeCandidate {
            segments: vec!["segment_000000".to_string(), "segment_000001".to_string()],
            priority: 1.0,
            estimated_size: 0,
            strategy: MergeStrategy::SizeBased,
        }
    }

    /// Two committed source segments holding three documents, merged with
    /// the given output layout. Returns the storage, the engine and the
    /// merged segment's descriptor.
    fn merged_two_segments(
        use_compound: bool,
    ) -> (Arc<dyn Storage>, MergeEngine, ManagedSegmentInfo) {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut writer =
            InvertedIndexWriter::new(storage.clone(), InvertedIndexWriterConfig::default())
                .unwrap();
        let d0 = writer
            .add_document(text_int_doc("alpha bravo", 10))
            .unwrap();
        let d1 = writer
            .add_document(text_int_doc("bravo charlie", 20))
            .unwrap();
        writer.commit().unwrap();
        let d2 = writer
            .add_document(text_int_doc("charlie delta", 30))
            .unwrap();
        writer.commit().unwrap();
        drop(writer);

        let engine = MergeEngine::new(
            MergeConfig {
                use_compound,
                ..MergeConfig::default()
            },
            storage.clone(),
        );
        let result = engine
            .merge_segments(
                &two_segment_candidate(),
                &[
                    ManagedSegmentInfo::new(segment_info("segment_000000", 2, d0, d1, 0)),
                    ManagedSegmentInfo::new(segment_info("segment_000001", 1, d2, d2, 1)),
                ],
                &["merged_1".to_string()],
            )
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        (storage, engine, result.new_segment)
    }

    #[test]
    fn verify_merged_segment_accepts_the_segment_it_wrote() {
        for use_compound in [false, true] {
            let (storage, engine, merged) = merged_two_segments(use_compound);
            let id = &merged.segment_info.segment_id;
            assert_eq!(merged.segment_info.doc_count, 3);
            // Both layouts are really exercised: the stored-fields part is a
            // standalone file or lives inside the compound container.
            assert_eq!(
                storage.file_exists(&format!("{id}.cfs")),
                use_compound,
                "layout of {id}"
            );
            engine
                .verify_merged_segment(&merged)
                .unwrap_or_else(|e| panic!("use_compound={use_compound}: {e}"));
        }
    }

    /// A merge writes the `.ids` part (Issue #1210), in both layouts, and
    /// it lists exactly the documents the merged segment holds.
    #[test]
    fn merged_segment_records_the_doc_ids_it_holds() {
        for use_compound in [false, true] {
            let (storage, _engine, merged) = merged_two_segments(use_compound);
            let info = &merged.segment_info;
            let ids = read_doc_id_set(storage.as_ref(), &info.segment_id)
                .unwrap()
                .unwrap_or_else(|| panic!("use_compound={use_compound}: no doc-id set"));
            assert_eq!(ids.len(), info.doc_count);
            assert_eq!(ids.min(), Some(info.min_doc_id));
            assert_eq!(ids.max(), Some(info.max_doc_id));
        }
    }

    /// The merged segment's doc-id set must match its claim (Issue #1210):
    /// a set missing a document would make a later deletion skip that copy.
    #[test]
    fn verify_merged_segment_rejects_a_doc_id_set_that_disagrees() {
        let (storage, engine, merged) = merged_two_segments(false);
        let info = &merged.segment_info;
        let name = format!("{}.ids", info.segment_id);
        crate::lexical::index::structures::doc_id_set::write_doc_id_set(
            storage.create_output(&name).unwrap(),
            &[info.min_doc_id, info.max_doc_id],
        )
        .unwrap();

        let err = engine.verify_merged_segment(&merged).unwrap_err();
        assert!(err.to_string().contains("doc-id set"), "{err}");
    }

    #[test]
    fn verify_merged_segment_rejects_a_missing_doc_id_set() {
        let (storage, engine, merged) = merged_two_segments(false);
        storage
            .delete_file(&format!("{}.ids", merged.segment_info.segment_id))
            .unwrap();

        let err = engine.verify_merged_segment(&merged).unwrap_err();
        assert!(err.to_string().contains("no doc-id set"), "{err}");
    }

    #[test]
    fn verify_merged_segment_rejects_an_overstated_doc_count() {
        // The state a merge writer that flushed part of its replay elsewhere
        // would leave: the metadata claims more documents than the segment
        // holds. The old check compared the claim with itself and passed.
        let (_storage, engine, merged) = merged_two_segments(false);
        let overstated = ManagedSegmentInfo::new(SegmentInfo {
            doc_count: merged.segment_info.doc_count + 1,
            ..merged.segment_info.clone()
        });
        let err = engine.verify_merged_segment(&overstated).unwrap_err();
        assert!(err.to_string().contains("mismatch"), "{err}");
    }

    #[test]
    fn verify_merged_segment_rejects_a_missing_stored_fields_part() {
        let (storage, engine, merged) = merged_two_segments(false);
        let docs = format!("{}.docs", merged.segment_info.segment_id);
        storage.delete_file(&docs).unwrap();
        let err = engine.verify_merged_segment(&merged).unwrap_err();
        assert!(err.to_string().contains("no stored-fields part"), "{err}");
    }

    #[test]
    fn merge_of_fully_deleted_segments_verifies_as_empty() {
        use crate::maintenance::deletion::{DeletionConfig, DeletionManager};

        // Every source document is deleted, so the replay emits nothing and
        // the merge writes no files at all. The verification must accept
        // that: rejecting it would fail the merge and, through auto-merge,
        // every later commit.
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut writer =
            InvertedIndexWriter::new(storage.clone(), InvertedIndexWriterConfig::default())
                .unwrap();
        let d0 = writer.add_document(text_int_doc("alpha", 1)).unwrap();
        writer.commit().unwrap();
        let d1 = writer.add_document(text_int_doc("bravo", 2)).unwrap();
        writer.commit().unwrap();
        drop(writer);

        let manager = DeletionManager::new(
            DeletionConfig {
                enable_deletion_log: false,
                ..Default::default()
            },
            storage.clone(),
        )
        .unwrap();
        for (segment_id, doc_id) in [("segment_000000", d0), ("segment_000001", d1)] {
            manager
                .initialize_segment(segment_id, doc_id, doc_id)
                .unwrap();
            manager.delete_document(segment_id, doc_id, "test").unwrap();
        }
        manager.flush().unwrap();

        let deleted = |id: &str, doc_id: u64, generation: u64| {
            ManagedSegmentInfo::new(SegmentInfo {
                has_deletions: true,
                deleted_count: None,
                ..segment_info(id, 1, doc_id, doc_id, generation)
            })
        };
        let engine = MergeEngine::new(MergeConfig::default(), storage.clone());
        let result = engine
            .merge_segments(
                &two_segment_candidate(),
                &[
                    deleted("segment_000000", d0, 0),
                    deleted("segment_000001", d1, 1),
                ],
                &["merged_1".to_string()],
            )
            .expect("a merge of fully deleted segments must not fail verification")
            .into_iter()
            .next()
            .unwrap();
        // Had the deletions not been applied, both documents would have
        // been emitted and the merged segment would claim 2.
        assert_eq!(result.new_segment.segment_info.doc_count, 0);
        let id = &result.new_segment.segment_info.segment_id;
        assert!(!storage.file_exists(&format!("{id}.docs")));
        assert!(!storage.file_exists(&format!("{id}.cfs")));
        engine.verify_merged_segment(&result.new_segment).unwrap();

        // Issue #1202: `merge_segments` used to overwrite `perform_merge`'s
        // computed stats wholesale, so `deleted_docs_removed` came back 0
        // even though both source documents were dropped.
        assert_eq!(result.stats.segments_merged, 2);
        assert_eq!(result.stats.deleted_docs_removed, 2);
        assert_eq!(result.stats.docs_processed, 0);
        assert_eq!(result.stats.postings_merged, 0);
        assert_eq!(result.stats.terms_merged, 0);
    }

    /// Issue #1164: a tiny `max_merge_buffer_memory` budget must not change
    /// `merge_of_fully_deleted_segments_verifies_as_empty`'s outcome --
    /// sources that are entirely logical deletions still produce exactly
    /// one empty `MergeResult`, never zero, regardless of the budget (there
    /// is nothing buffered to roll over on, so no rollover can fire).
    #[test]
    fn bounded_merge_of_fully_deleted_segments_still_produces_one_empty_result() {
        use crate::maintenance::deletion::{DeletionConfig, DeletionManager};

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut writer =
            InvertedIndexWriter::new(storage.clone(), InvertedIndexWriterConfig::default())
                .unwrap();
        let d0 = writer.add_document(text_int_doc("alpha", 1)).unwrap();
        writer.commit().unwrap();
        let d1 = writer.add_document(text_int_doc("bravo", 2)).unwrap();
        writer.commit().unwrap();
        drop(writer);

        let manager = DeletionManager::new(
            DeletionConfig {
                enable_deletion_log: false,
                ..Default::default()
            },
            storage.clone(),
        )
        .unwrap();
        for (segment_id, doc_id) in [("segment_000000", d0), ("segment_000001", d1)] {
            manager
                .initialize_segment(segment_id, doc_id, doc_id)
                .unwrap();
            manager.delete_document(segment_id, doc_id, "test").unwrap();
        }
        manager.flush().unwrap();

        let deleted = |id: &str, doc_id: u64, generation: u64| {
            ManagedSegmentInfo::new(SegmentInfo {
                has_deletions: true,
                deleted_count: None,
                ..segment_info(id, 1, doc_id, doc_id, generation)
            })
        };
        let engine = MergeEngine::new(
            MergeConfig {
                max_merge_buffer_memory: 1,
                ..MergeConfig::default()
            },
            storage.clone(),
        );
        let results = engine
            .merge_segments(
                &two_segment_candidate(),
                &[
                    deleted("segment_000000", d0, 0),
                    deleted("segment_000001", d1, 1),
                ],
                &["merged_1".to_string(), "merged_2".to_string()],
            )
            .expect("a bounded merge of fully deleted segments must not fail verification");

        assert_eq!(
            results.len(),
            1,
            "a tiny budget must not fabricate extra output segments when \
             nothing was ever buffered to roll over"
        );
        assert_eq!(results[0].new_segment.segment_info.doc_count, 0);
    }

    /// Issue #1202: the stats a merge reports for the documents it actually
    /// kept, alongside the ones only `merge_segments` itself can compute
    /// (`size_before`/`size_after`/`compression_ratio`/`merge_time_ms`).
    /// Complements `merge_of_fully_deleted_segments_verifies_as_empty`
    /// above, which pins the all-deleted case.
    #[test]
    fn merge_segments_reports_the_strategys_computed_stats() {
        // `merged_two_segments` discards the `MergeResult`, so this test
        // rebuilds the same two-segment, three-document setup directly to
        // inspect `stats`.
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut writer =
            InvertedIndexWriter::new(storage.clone(), InvertedIndexWriterConfig::default())
                .unwrap();
        let d0 = writer
            .add_document(text_int_doc("alpha bravo", 10))
            .unwrap();
        let d1 = writer
            .add_document(text_int_doc("bravo charlie", 20))
            .unwrap();
        writer.commit().unwrap();
        let d2 = writer
            .add_document(text_int_doc("charlie delta", 30))
            .unwrap();
        writer.commit().unwrap();
        drop(writer);

        // `size_bytes` isn't set by `segment_info`/`ManagedSegmentInfo::new`
        // (both default it to 0), so it's set explicitly here to pin
        // `size_before`, which `merge_segments` sums straight from it.
        let mut seg0 = ManagedSegmentInfo::new(segment_info("segment_000000", 2, d0, d1, 0));
        seg0.size_bytes = 100;
        let mut seg1 = ManagedSegmentInfo::new(segment_info("segment_000001", 1, d2, d2, 1));
        seg1.size_bytes = 50;

        let engine = MergeEngine::new(MergeConfig::default(), storage.clone());
        let result = engine
            .merge_segments(
                &two_segment_candidate(),
                &[seg0, seg1],
                &["merged_1".to_string()],
            )
            .unwrap()
            .into_iter()
            .next()
            .unwrap();

        assert_eq!(result.stats.segments_merged, 2);
        assert_eq!(result.stats.deleted_docs_removed, 0);
        assert_eq!(result.stats.docs_processed, 3);
        assert_eq!(result.stats.postings_merged, 3);
        // Distinct terms across all three documents: "title" contributes
        // alpha, bravo, charlie, delta (4), and "num" is indexed as terms
        // too, contributing its three distinct values 10, 20, 30 (3).
        assert_eq!(result.stats.terms_merged, 7);
        assert_eq!(result.stats.size_before, 150);
        assert!(result.stats.size_after > 0);
        assert!(result.stats.compression_ratio > 0.0);
    }

    // ---- An unreadable `.delmap` is corruption, not "no deletions",
    // ---- Issue #1265 ---------------------------------------------------

    /// Overwrites `{segment_id}.delmap` with a file whose magic is not
    /// "DELB", so it exists but does not parse.
    fn plant_unreadable_delmap(storage: &Arc<dyn Storage>, segment_id: &str) {
        use crate::storage::structured::StructWriter;

        let output = storage
            .create_output(&format!("{segment_id}.delmap"))
            .unwrap();
        let mut w = StructWriter::new(output);
        w.write_u32(0xDEAD_BEEF).unwrap();
        w.close().unwrap();
    }

    /// Merging over an unreadable `.delmap` must fail: going on with an empty
    /// bitmap would write the segment's deleted documents into the merged
    /// segment and delete the sources, making the loss permanent.
    #[test]
    fn merge_over_an_unreadable_deletion_bitmap_fails_instead_of_resurrecting_documents() {
        use crate::maintenance::deletion::{DeletionConfig, DeletionManager};

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut writer =
            InvertedIndexWriter::new(storage.clone(), InvertedIndexWriterConfig::default())
                .unwrap();
        let d0 = writer.add_document(text_int_doc("alpha", 1)).unwrap();
        writer.commit().unwrap();
        let d1 = writer.add_document(text_int_doc("bravo", 2)).unwrap();
        writer.commit().unwrap();
        drop(writer);

        let manager = DeletionManager::new(
            DeletionConfig {
                enable_deletion_log: false,
                ..Default::default()
            },
            storage.clone(),
        )
        .unwrap();
        manager
            .initialize_segment("segment_000000", d0, d0)
            .unwrap();
        manager
            .delete_document("segment_000000", d0, "test")
            .unwrap();
        manager.flush().unwrap();
        plant_unreadable_delmap(&storage, "segment_000000");

        let sources = [
            ManagedSegmentInfo::new(SegmentInfo {
                has_deletions: true,
                ..segment_info("segment_000000", 1, d0, d0, 0)
            }),
            ManagedSegmentInfo::new(segment_info("segment_000001", 1, d1, d1, 1)),
        ];
        let engine = MergeEngine::new(MergeConfig::default(), storage.clone());
        let err = engine
            .merge_segments(
                &two_segment_candidate(),
                &sources,
                &["merged_1".to_string()],
            )
            .expect_err("a merge must not read an unreadable deletion bitmap as empty");
        assert!(
            err.to_string()
                .contains("segment segment_000000: failed to load its deletion bitmap"),
            "{err}"
        );
    }

    /// `load_deleted_docs` itself refuses an unreadable `.delmap` — the merge
    /// paths open the source segment first, which already fails, so this is
    /// checked directly.
    #[test]
    fn load_deleted_docs_rejects_an_unreadable_deletion_bitmap() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        plant_unreadable_delmap(&storage, "segment_bad");
        let engine = MergeEngine::new(MergeConfig::default(), storage);

        let info = SegmentInfo {
            has_deletions: true,
            ..segment_info("segment_bad", 1, 0, 0, 0)
        };
        let err = engine.load_deleted_docs(&info).unwrap_err();
        assert!(
            err.to_string()
                .contains("merge: segment segment_bad: failed to load its deletion bitmap"),
            "the error names the segment: {err}"
        );
    }

    /// A missing `.delmap` is still "no deletions", as in
    /// `SegmentReader::load_deletion_bitmap`.
    #[test]
    fn load_deleted_docs_treats_a_missing_deletion_bitmap_as_no_deletions() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let engine = MergeEngine::new(MergeConfig::default(), storage);

        let info = SegmentInfo {
            has_deletions: true,
            ..segment_info("segment_absent", 1, 0, 0, 0)
        };
        assert!(engine.load_deleted_docs(&info).unwrap().is_empty());
    }

    /// Source segments on a storage that fails opening a file once armed;
    /// see [`loose_sources_failing_on`].
    struct FailingSources {
        failing: Arc<crate::storage::manifest::test_support::FailOn>,
        storage: Arc<dyn Storage>,
        sources: [ManagedSegmentInfo; 2],
    }

    /// Two loose segments of one document each, `segment_000000` and
    /// `segment_000001`, on a storage that fails opening every file whose
    /// name contains `target` once armed, with an error other than a
    /// missing file. Built disarmed.
    fn loose_sources_failing_on(target: &'static str) -> FailingSources {
        use crate::storage::manifest::test_support::FailOn;
        use std::sync::atomic::Ordering;

        let inner: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let failing = Arc::new(FailOn::open(inner, target));
        failing.armed.store(false, Ordering::SeqCst);
        let storage: Arc<dyn Storage> = failing.clone();
        let mut writer = InvertedIndexWriter::new(
            storage.clone(),
            InvertedIndexWriterConfig {
                use_compound: false,
                ..Default::default()
            },
        )
        .unwrap();
        let d0 = writer.add_document(text_int_doc("alpha", 10)).unwrap();
        writer.commit().unwrap();
        let d1 = writer.add_document(text_int_doc("bravo", 20)).unwrap();
        writer.commit().unwrap();
        drop(writer);
        assert!(storage.file_exists(target), "{target} is a file of its own");
        FailingSources {
            failing,
            storage,
            sources: [
                ManagedSegmentInfo::new(segment_info("segment_000000", 1, d0, d0, 0)),
                ManagedSegmentInfo::new(segment_info("segment_000001", 1, d1, d1, 1)),
            ],
        }
    }

    /// A merge whose source part exists but fails to open fails, rather
    /// than reading the part as absent and writing a merged segment without
    /// the source's documents, field lengths or DocValues column (Issue
    /// #1905). The source check (`check_integrity(false)`) opens none of
    /// these parts, and only the source's file fails, not the merged
    /// segment's, which the verification after the merge opens.
    #[test]
    fn a_merge_fails_when_a_source_part_fails_to_open() {
        use std::sync::atomic::Ordering;

        for target in [
            "segment_000000.docs",
            "segment_000000.norms",
            "segment_000000.dv",
        ] {
            let fixture = loose_sources_failing_on(target);
            let engine = MergeEngine::new(MergeConfig::default(), fixture.storage.clone());
            fixture.failing.armed.store(true, Ordering::SeqCst);
            let result = engine.merge_segments(
                &two_segment_candidate(),
                &fixture.sources,
                &["merged_1".to_string()],
            );
            fixture.failing.armed.store(false, Ordering::SeqCst);
            let err = match result {
                Ok(merged) => panic!(
                    "{target}: the merge succeeded with {:?} documents",
                    merged
                        .iter()
                        .map(|m| m.new_segment.segment_info.doc_count)
                        .collect::<Vec<_>>()
                ),
                Err(err) => err,
            };
            assert!(
                err.to_string().contains("injected failure opening"),
                "{target}: {err}"
            );

            let merged = engine
                .merge_segments(
                    &two_segment_candidate(),
                    &fixture.sources,
                    &["merged_2".to_string()],
                )
                .unwrap()
                .into_iter()
                .next()
                .unwrap();
            assert_eq!(
                merged.new_segment.segment_info.doc_count, 2,
                "{target}: once the failure stops"
            );
        }
    }

    /// The dry run of a field change fails when a part it reads exists but
    /// fails to open, rather than finding no document without a stored
    /// value (Issue #1905).
    #[test]
    fn a_dry_run_fails_when_a_part_fails_to_open() {
        use std::sync::atomic::Ordering;

        for target in ["segment_000000.docs", "segment_000000.norms"] {
            let fixture = loose_sources_failing_on(target);
            let engine = MergeEngine::new(MergeConfig::default(), fixture.storage.clone());
            let infos = [fixture.sources[0].segment_info.clone()];
            fixture.failing.armed.store(true, Ordering::SeqCst);
            let result = engine.any_document_without_stored_value(&infos, "title", &|_| false);
            fixture.failing.armed.store(false, Ordering::SeqCst);
            let err = match result {
                Ok(found) => panic!("{target}: the dry run answered {found}"),
                Err(err) => err,
            };
            assert!(
                err.to_string().contains("injected failure opening"),
                "{target}: {err}"
            );
            assert!(
                !engine
                    .any_document_without_stored_value(&infos, "title", &|_| false)
                    .unwrap(),
                "{target}: every document stores its title"
            );
        }
    }

    /// A field rebuild of a segment whose part exists but fails to open
    /// fails, rather than rebuilding the segment without its documents or
    /// another field's DocValues column (Issue #1905).
    #[test]
    fn a_field_rebuild_fails_when_a_part_fails_to_open() {
        use std::sync::atomic::Ordering;

        for target in ["segment_000000.docs", "segment_000000.dv"] {
            let fixture = loose_sources_failing_on(target);
            let engine = MergeEngine::new(MergeConfig::default(), fixture.storage.clone());
            let reader = SegmentReader::open(
                fixture.sources[0].segment_info.clone(),
                fixture.storage.clone(),
            )
            .unwrap();
            // Drops `title`; `num` keeps the DocValues column the segment
            // has for it.
            let rebuild = || {
                engine.reconstruct_segment_with_field_override(
                    &reader,
                    &RoaringTreemap::new(),
                    &mut HashMap::new(),
                    &mut HashMap::new(),
                    "title",
                    None,
                    false,
                    false,
                    0,
                    TargetValue::Discard,
                    false,
                )
            };
            fixture.failing.armed.store(true, Ordering::SeqCst);
            let result = rebuild();
            fixture.failing.armed.store(false, Ordering::SeqCst);
            let err = match result {
                Ok((docs, _)) => panic!("{target}: rebuilt {} documents", docs.len()),
                Err(err) => err,
            };
            assert!(
                err.to_string().contains("injected failure opening"),
                "{target}: {err}"
            );
            let (docs, _) = rebuild().unwrap();
            assert_eq!(docs.len(), 1, "{target}: once the failure stops");
        }
    }
}
