//! Inverted index implementation for full-text search.
//!
//! This module provides the core inverted index implementation:
//! - Core data structures (posting lists, term enumeration)
//! - Index creation and management
//! - Writer for building the index
//! - Reader for querying the index
//! - Searcher for executing searches
//! - Segment management and merging
//! - Index maintenance operations
//! - Query types for searching

use std::collections::HashMap;
use std::io::Read;
use std::ops::Range;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::RwLock;

use serde::{Deserialize, Serialize};

use crate::analysis::analyzer::analyzer::Analyzer;
use crate::error::{LaurusError, Result};
use crate::lexical::core::field::FieldOption;
use crate::lexical::index::LexicalIndex;
use crate::lexical::index::config::InvertedIndexConfig;
use crate::lexical::reader::LexicalIndexReader;
use crate::lexical::search::searcher::LexicalSearcher;
use crate::lexical::writer::LexicalIndexWriter;
use crate::storage::Storage;
#[cfg(not(target_arch = "wasm32"))]
use crate::storage::file::{FileStorage, FileStorageConfig};
use crate::storage::manifest as manifest_io;

pub mod block_postings;
pub(crate) mod byte_lru;
pub(crate) mod cache_budget;
pub(crate) mod compound;
pub mod core;
pub(crate) mod deleted_docs;
pub(crate) mod document_buffer;
pub(crate) mod fanout;
pub(crate) mod filter_docs;
pub(crate) mod flushed_segments;
#[cfg(test)]
mod flushed_segments_tests;
pub(crate) mod id_filter;
pub mod inverted_document;
pub(crate) mod liveness;
pub(crate) mod maxscore;
pub mod parsed_query_cache;
pub(crate) mod per_segment_view;
pub(crate) mod point_columns;
pub(crate) mod posting_buffer;
pub mod posting_cache;
pub mod query_cache;
pub mod reader;
#[cfg(test)]
mod readings_tests;
#[cfg(test)]
mod search_read_error_tests;
pub mod searcher;
pub mod segment;
pub(crate) mod segment_manifest;
pub(crate) mod segment_reader_cache;
pub(crate) mod segment_write;
#[cfg(test)]
mod segment_write_tests;
pub mod writer;

use self::reader::{InvertedIndexReader, InvertedIndexReaderConfig};
use self::searcher::InvertedIndexSearcher;
use self::segment::{Membership, SegmentInfo};
use self::segment_reader_cache::delete_files_of_segments;
use self::writer::{
    DEFAULT_SEGMENT_PREFIX, InvertedIndexWriter, InvertedIndexWriterConfig, highlight_offsets_for,
    readings_for,
};

/// Metadata about an inverted index.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexMetadata {
    /// Version of the index format.
    pub version: u32,

    /// Creation time (seconds since epoch).
    pub created: u64,

    /// Last modified time (seconds since epoch).
    pub modified: u64,

    /// Number of documents the committed segments hold, deleted ones
    /// included.
    ///
    /// Derived from the segment manifest at every commit and after a merge
    /// (Issue #1212); it used to be a running total of documents ever added,
    /// which merges never reduced.
    pub doc_count: u64,

    /// Generation number for updates.
    pub generation: u64,

    /// Number of those documents that are deleted, summed from the segment
    /// manifest's per-segment counts (Issue #1212).
    #[serde(default)]
    pub deleted_count: u64,

    /// Last processed WAL sequence number.
    #[serde(default)]
    pub last_wal_seq: u64,
}

/// Statistics about an inverted index.
#[derive(Debug, Clone)]
pub struct InvertedIndexStats {
    /// Number of documents in the index, the deleted ones included: the live
    /// documents are `doc_count - deleted_count`.
    pub doc_count: u64,

    /// Number of segments the index publishes: the ones its manifest lists
    /// (Issue #1824).
    pub segment_count: u32,

    /// Bytes of every file named `<segment id>.<suffix>` for the segments
    /// [`Self::segment_count`] counts, as the storage lists them when the
    /// stats are taken (Issue #1824): their parts or compound file, their
    /// deletion bitmaps (`.delmap`), and any leftover of theirs a crash
    /// left. The manifest and the index's metadata are not counted. A merge
    /// publishing meanwhile can leave out the files of a segment it
    /// replaced.
    pub total_size: u64,

    /// Number of deleted documents.
    pub deleted_count: u64,

    /// Last modified time (seconds since epoch).
    pub last_modified: u64,
}

impl Default for IndexMetadata {
    fn default() -> Self {
        let now = crate::util::time::now_secs();

        IndexMetadata {
            version: 1,
            created: now,
            modified: now,
            doc_count: 0,
            generation: 0,
            deleted_count: 0,
            last_wal_seq: 0,
        }
    }
}

/// A concrete inverted index implementation for schema-less lexical indexing.
pub struct InvertedIndex {
    /// The storage backend.
    storage: Arc<dyn Storage>,

    /// Inverted index specific configuration.
    config: InvertedIndexConfig,

    /// The fields the index has now and their options: `config.fields` at
    /// create or open, then changed by [`add_field()`](Self::add_field),
    /// [`delete_field()`](Self::delete_field),
    /// [`update_field_option()`](Self::update_field_option) and
    /// [`rebuild_field()`](Self::rebuild_field). A new writer is built with
    /// these. `config.fields` keeps the fields the index was opened with and
    /// decides nothing once the index is open, so a field from it can be
    /// deleted and added again like any other (Issue #1546).
    fields: RwLock<HashMap<String, FieldOption>>,

    /// Whether the index is closed (thread-safe).
    closed: AtomicBool,

    /// Index metadata (thread-safe).
    ///
    /// This in-memory copy is the AUTHORITY over `metadata.json` (#1023):
    /// the handle is cloned into every writer this index constructs (see
    /// [`Self::writer`]), which updates it under this lock and persists a
    /// snapshot of it. Nothing re-reads the file into this lock after
    /// `open`, so disk can never clobber fresher state. Its document and
    /// deletion counts mirror sums over the manifest (Issue #1212), which is
    /// what [`LexicalIndex::stats`] reads.
    metadata: Arc<RwLock<IndexMetadata>>,

    /// The committed segment set, mirroring `segments.json` (#1021).
    ///
    /// Mutated only through [`segment_manifest::publish_with`] and
    /// [`segment_manifest::publish_with_until_published`] (save-then-swap),
    /// so it is never ahead of the published manifest. Shared with writers built by
    /// [`Self::writer`]; writers built through the public
    /// `InvertedIndexWriter::new` get no handle. Deliberately NOT part of
    /// the `Debug` impl: publication holds the write guard across storage
    /// I/O, and a blocking `.read()` in `Debug` would deadlock any error
    /// path that formats the index mid-publish.
    segment_manifest: segment_manifest::SharedSegmentManifest,

    /// A Bloom filter over the `_id` keys of the committed segments, handed
    /// to every reader [`Self::reader`] builds, so a put of an id no segment
    /// holds does not probe each segment (Issue #1420).
    id_filter: Arc<id_filter::CommittedIdFilter>,

    /// The segment readers of the last reader [`Self::reader`] built, which
    /// the next one reuses for the segments a commit left unchanged (Issue
    /// #1423).
    segment_readers: segment_reader_cache::SegmentReaderCache,

    /// The option each field's data in the segments was written with, as
    /// [`Self::open`] read it from `segments.json` (Issue #1873), for the
    /// caller to compare with the options it opened the index with. `None`
    /// when there is nothing to compare: a created index, an index without
    /// segments, or a manifest without records, such as one an earlier build
    /// wrote. The records the next manifest save writes are in
    /// [`Self::segment_manifest`].
    recorded_fields: Option<segment_manifest::FieldRecords>,
}

/// The field records of the field table `fields` (Issue #1873).
fn records_of_fields(fields: &HashMap<String, FieldOption>) -> segment_manifest::FieldRecords {
    fields
        .iter()
        .map(|(name, option)| (name.clone(), option.clone()))
        .collect()
}

impl std::fmt::Debug for InvertedIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InvertedIndex")
            .field("storage", &self.storage)
            .field("config", &self.config)
            .field("closed", &self.closed.load(Ordering::SeqCst))
            .field("metadata", &*self.metadata.read())
            .finish()
    }
}

impl InvertedIndex {
    /// Create a new index in the given storage.
    pub fn create(storage: Arc<dyn Storage>, config: InvertedIndexConfig) -> Result<Self> {
        let metadata = IndexMetadata::default();
        let records = records_of_fields(&config.fields);

        let index = InvertedIndex {
            storage,
            fields: RwLock::new(config.fields.clone()),
            config,
            closed: AtomicBool::new(false),
            metadata: Arc::new(RwLock::new(metadata)),
            segment_manifest: Arc::new(RwLock::new(segment_manifest::ManifestState {
                segments: Vec::new(),
                next_generation: 0,
                fields: records.clone(),
            })),
            id_filter: Arc::new(id_filter::CommittedIdFilter::new()),
            segment_readers: Default::default(),
            recorded_fields: None,
        };

        index.write_metadata()?;
        // An empty manifest from birth (#1021): "manifest present" then
        // reliably means "authoritative record exists", and a fresh index
        // is never mistaken for a legacy one. It records the fields the
        // index is created with (Issue #1873).
        segment_manifest::save(index.storage.as_ref(), &[], &records)?;
        Ok(index)
    }

    /// Open an existing index from storage.
    pub fn open(storage: Arc<dyn Storage>, config: InvertedIndexConfig) -> Result<Self> {
        if !storage.try_file_exists("metadata.json")? {
            return Err(LaurusError::index("Index does not exist"));
        }

        let metadata = Self::read_metadata(storage.as_ref())?;

        // Manifest, or legacy migration (#1021). Two legacy shapes read
        // through the committed `.meta` scan instead: no manifest at all
        // (pre-#1021), and a version-1 manifest (written while discovery
        // still ran on the scan — it was never the authority, so it is a
        // hint at best and NEVER a deletion warrant). The migration is in
        // memory only — `open` writes nothing (read-only and WASM storages
        // must keep opening) — and the first mutation persists it at the
        // current version.
        let loaded = segment_manifest::load(storage.as_ref())?;
        let authoritative = matches!(
            &loaded,
            Some(manifest) if manifest.version >= segment_manifest::AUTHORITATIVE_VERSION
        );
        // One listing serves the lost-manifest guard, the generation-counter
        // seed and the sweep. Taken BEFORE the sweep on purpose: seeding
        // from pre-sweep stems is conservative (a swept ordinal leaves a
        // harmless gap), and it is what covers ordinals whose files survive
        // a failed best-effort deletion.
        let files = storage.list_files()?;
        let (segments, recorded_fields) = match loaded {
            Some(manifest) if manifest.version >= segment_manifest::AUTHORITATIVE_VERSION => {
                (manifest.segments, manifest.fields)
            }
            _ => {
                // Lost-manifest guard (#1024): segment-shaped files with
                // neither a manifest nor any `.meta` to migrate from means
                // the manifest was deleted or lost. Opening anyway would
                // serve a silently empty index, and the first commit would
                // publish a fresh manifest that the NEXT open's sweep
                // enforces by deleting every pre-existing segment —
                // delayed, permanent data loss the WAL cannot cover (the
                // metadata.json checkpoint is intact, so replay skips
                // everything). Refuse loudly instead.
                let has_meta = files
                    .iter()
                    .any(|f| f.ends_with(".meta") && segment_manifest::stem_ordinal(f).is_some());
                let has_segment_files = files
                    .iter()
                    .any(|f| segment_manifest::stem_ordinal(f).is_some());
                if loaded.is_none() && !has_meta && has_segment_files {
                    return Err(LaurusError::index(
                        "segments.json is missing but segment files are present; refusing to                          open — restore the manifest (or remove the segment files) instead of                          losing the segments to the next sweep",
                    ));
                }
                (Self::scan_segment_metas_from(storage.as_ref())?, None)
            }
        };
        let segments = Self::recount_unrecorded_deletions(storage.as_ref(), segments);
        let next_generation = segment_manifest::derive_next_generation(&segments, &files);
        // Issue #1873: an index without segments holds no data an option
        // could have been written with, so it takes any option, as a vector
        // field without segments does (Issue #1547).
        let recorded_fields = recorded_fields.filter(|_| !segments.is_empty());

        // Orphan sweep (#1021): reclaim segment files the manifest does not
        // know — crash-orphaned uncommitted flushes, and the leftovers of a
        // merge whose cleanup did not finish. Gated on an authoritative
        // manifest: a legacy or version-1 index is never swept, so nothing
        // is deleted on the word of a record that was never the authority.
        // It deletes only after a storage sync makes that manifest durable
        // (Issue #1812). Best-effort by design: a failed sync or deletion
        // (read-only storage included) leaves the files for the next open,
        // and correctness never depends on the sweep — WAL replay covers
        // anything a crash left unpublished.
        if authoritative {
            Self::sweep_orphans(storage.as_ref(), &segments, &files);
        }

        // The records the next save writes are the configured fields: the
        // caller compares them with `recorded_fields` before anything writes
        // under them (Issue #1873).
        let records = records_of_fields(&config.fields);
        Ok(InvertedIndex {
            storage,
            fields: RwLock::new(config.fields.clone()),
            config,
            closed: AtomicBool::new(false),
            metadata: Arc::new(RwLock::new(metadata)),
            segment_manifest: Arc::new(RwLock::new(segment_manifest::ManifestState {
                segments,
                next_generation,
                fields: records,
            })),
            id_filter: Arc::new(id_filter::CommittedIdFilter::new()),
            segment_readers: Default::default(),
            recorded_fields,
        })
    }

    /// Create an index in a directory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn create_in_dir<P: AsRef<Path>>(dir: P, config: InvertedIndexConfig) -> Result<Self> {
        let storage_config = FileStorageConfig::new(&dir);
        let storage = Arc::new(FileStorage::new(&dir, storage_config)?);
        Self::create(storage, config)
    }

    /// Open an index from a directory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open_dir<P: AsRef<Path>>(dir: P, config: InvertedIndexConfig) -> Result<Self> {
        let storage_config = FileStorageConfig::new(&dir);
        let storage = Arc::new(FileStorage::new(&dir, storage_config)?);
        Self::open(storage, config)
    }

    /// Open or create an index.
    ///
    /// # Errors
    ///
    /// Returns an error if the storage cannot tell whether `metadata.json`
    /// exists (Issue #1907): creating the index then would write over one
    /// that is there, and the next open would delete its segments.
    pub fn open_or_create(storage: Arc<dyn Storage>, config: InvertedIndexConfig) -> Result<Self> {
        if storage.try_file_exists("metadata.json")? {
            Self::open(storage, config)
        } else {
            Self::create(storage, config)
        }
    }

    /// Write metadata to storage.
    ///
    /// Atomic and checksummed (#1023). This file is what `open` gates on, so
    /// a torn write does not lose a counter — it stops the whole engine from
    /// opening, vector and document data included, with nothing to recreate
    /// it. Serialization happens under the lock and the write outside it,
    /// because holding a `parking_lot::RwLock` across I/O would deadlock the
    /// moment an error path formatted `self`.
    fn write_metadata(&self) -> Result<()> {
        let metadata_json = {
            let metadata = self.metadata.read();
            serde_json::to_vec(&*metadata)
                .map_err(|e| LaurusError::index(format!("Failed to serialize metadata: {e}")))?
        };

        manifest_io::save_checksummed(self.storage.as_ref(), "metadata.json", None, &metadata_json)
    }

    /// Read metadata from storage.
    pub(crate) fn read_metadata(storage: &dyn Storage) -> Result<IndexMetadata> {
        // Verifies the checksum and refuses a corrupted file rather than
        // reading it as valid; pre-#1023 raw-JSON files still load (#1023).
        match manifest_io::load_checksummed_json::<IndexMetadata>(storage, "metadata.json", None)? {
            Some((metadata, _format)) => Ok(metadata),
            None => Err(LaurusError::index("metadata.json is missing or empty")),
        }
    }

    /// Update metadata and write to storage.
    ///
    /// The counts are refreshed from the manifest too (Issue #1212): this
    /// runs after `optimize`'s force-merge, which drops deleted documents,
    /// and would otherwise persist the counts from before the merge.
    fn update_metadata(&self) -> Result<()> {
        let (doc_count, deleted_count) = segment_manifest::index_counts(&self.segment_manifest);
        {
            let mut metadata = self.metadata.write();
            metadata.modified = crate::util::time::now_secs();
            metadata.doc_count = doc_count;
            metadata.deleted_count = deleted_count;
        }

        self.write_metadata()
    }

    /// Fill in the per-segment deletion count of manifest entries that do
    /// not record one (Issue #1212) — entries written by an older build,
    /// which also drops the field when it rewrites the manifest.
    ///
    /// Read-only and in memory: `open` writes nothing, and the next manifest
    /// write persists the filled-in list as it is. An entry without
    /// deletions holds none; otherwise its `.delmap` is read and counted
    /// against the ids the segment holds. An unreadable bitmap is warned
    /// about and left unrecorded, so a transient read error is never
    /// persisted as zero deletions; the next open retries it.
    fn recount_unrecorded_deletions(
        storage: &dyn Storage,
        mut segments: Vec<SegmentInfo>,
    ) -> Vec<SegmentInfo> {
        for info in segments.iter_mut().filter(|s| s.deleted_count.is_none()) {
            info.deleted_count = Self::recount_deletions(storage, info);
        }
        segments
    }

    /// Recount one segment's deletions (Issue #1212): the bits of its
    /// `.delmap` that fall on documents it holds. `Some(0)` without
    /// deletions or without a bitmap, which its readers also treat as none;
    /// `None` when the bitmap cannot be read, or when the doc-id set of a
    /// segment with gaps cannot be read now (Issue #1909), so that neither
    /// is persisted as a count.
    fn recount_deletions(storage: &dyn Storage, info: &SegmentInfo) -> Option<u64> {
        if !info.has_deletions {
            return Some(0);
        }
        let name = format!("{}.delmap", info.segment_id);
        // A bitmap that cannot be checked is left uncounted, as one that
        // cannot be read is below, rather than counted as none (Issue
        // #1907).
        match storage.try_file_exists(&name) {
            Ok(true) => {}
            Ok(false) => return Some(0),
            Err(e) => {
                log::warn!(
                    "cannot check the deletion bitmap of segment {}: {e}; its deletions are left \
                     uncounted until the index is next opened",
                    info.segment_id
                );
                return None;
            }
        }
        let deleted_docs = storage.open_input(&name).and_then(|input| {
            let mut reader = crate::storage::structured::StructReader::new(input)?;
            crate::maintenance::deletion::DeletionBitmap::read_deleted_docs(&mut reader)
        });
        let deleted_docs = match deleted_docs {
            Ok(deleted_docs) => deleted_docs,
            Err(e) => {
                log::warn!(
                    "cannot read the deletion bitmap of segment {}: {e}; its deletions are left \
                     uncounted until the index is next opened",
                    info.segment_id
                );
                return None;
            }
        };
        let membership = match Membership::from_shape(
            info.min_doc_id,
            info.max_doc_id,
            info.doc_count,
        ) {
            Some(membership) => membership,
            None => {
                let loaded = crate::lexical::index::structures::doc_id_set::load_segment_doc_ids(
                    storage,
                    &info.segment_id,
                );
                if let Err(err) = &loaded
                    && Membership::load_error_may_pass(err)
                {
                    log::warn!(
                        "cannot read the doc-id set of segment {}: {err}; its deletions are left \
                         uncounted until the index is next opened",
                        info.segment_id
                    );
                    return None;
                }
                Membership::from_loaded(
                    &info.segment_id,
                    info.min_doc_id,
                    info.max_doc_id,
                    info.doc_count,
                    loaded,
                )
            }
        };
        Some(membership.held_deletions(
            &deleted_docs,
            info.min_doc_id,
            info.max_doc_id,
            info.doc_count,
        ))
    }

    /// Check if the index is closed.
    fn check_closed(&self) -> Result<()> {
        if self.closed.load(Ordering::SeqCst) {
            Err(LaurusError::index("Index is closed"))
        } else {
            Ok(())
        }
    }

    /// The config a writer created now is built with: the index's current
    /// fields (`self.fields`), which [`LexicalIndex::add_field`],
    /// [`LexicalIndex::delete_field`], [`LexicalIndex::rebuild_field`] and
    /// [`LexicalIndex::update_field_option`] change (Issues #1494, #1546).
    fn writer_config(&self) -> InvertedIndexWriterConfig {
        let fields = self.fields.read().clone();

        // Every field is set here, with no `..Default::default()`: it would
        // mask a writer setting the index config carries — the flush
        // thresholds were silently ignored until Issue #1200 — and it
        // builds a `StandardAnalyzer`, compiling its regex, only to drop it
        // at each writer, such as the one the first put or delete after each
        // commit builds (Issue #1819).
        InvertedIndexWriterConfig {
            analyzer: self.config.analyzer.clone(),
            shard_id: self.config.shard_id,
            fields,
            use_compound: self.config.use_compound,
            max_buffered_docs: self.config.max_buffered_docs,
            max_buffer_memory: self.config.max_buffer_memory,
            segment_prefix: DEFAULT_SEGMENT_PREFIX.to_string(),
            store_term_positions: self.config.store_term_vectors,
            store_doc_values: self.config.store_doc_values,
            // Set only when a merge or a field rebuild replays documents.
            field_term_positions: HashMap::new(),
            field_doc_values: HashMap::new(),
            field_highlight_offsets: HashMap::new(),
            field_readings: HashMap::new(),
        }
    }

    /// Rewrite every published segment into a new one with `rewrite`, and
    /// publish all of them in one manifest write: what
    /// [`LexicalIndex::rebuild_field`] and [`LexicalIndex::delete_field`]
    /// (Issue #1546) do to one field. `rewrite` gets the merge engine, the
    /// published segments and one fresh segment ID per segment, in order,
    /// and returns one result per segment, as
    /// [`MergeEngine::rebuild_field_across_segments`] does. With no
    /// segment, nothing is rewritten. `field` names the field in the log.
    ///
    /// `record` is the option `field`'s data is rewritten with, or `None`
    /// when the rewrite discards it: the manifest that publishes the
    /// rewritten segments records it, so a crash or a failed sync that brings
    /// the previous manifest back brings back the previous record with the
    /// previous segments (Issue #1873). With no segment, it is recorded in
    /// memory for the next save.
    ///
    /// [`MergeEngine::rebuild_field_across_segments`]: self::segment::merge_engine::MergeEngine::rebuild_field_across_segments
    ///
    /// # Errors
    ///
    /// An error means nothing was published: the manifest lists the same
    /// segments as before, and the segments `rewrite` wrote before it
    /// failed are deleted (Issue #1683; a failure to delete them is logged
    /// at `warn`, and the orphan sweep reclaims them at the next open).
    /// Deleting the replaced segments' files after the
    /// manifest write is cleanup only: a failure there is logged at `warn`
    /// and not returned (Issue #1436), and the files left behind are
    /// reclaimed by the orphan sweep when the index is next opened. A
    /// manifest whose sync failed after its rename is published too, as the
    /// next open reads it: that failure is logged at `warn` and not
    /// returned, and the replaced segments' files are kept for the sweep,
    /// because a crash may bring back the previous manifest that lists them
    /// (Issue #1542).
    fn rewrite_segments(
        &self,
        field: &str,
        record: Option<&FieldOption>,
        rewrite: impl FnOnce(
            &self::segment::merge_engine::MergeEngine,
            &[self::segment::ManagedSegmentInfo],
            &[String],
        ) -> Result<Vec<self::segment::merge_engine::MergeResult>>,
    ) -> Result<()> {
        let apply_record = |records: &mut segment_manifest::FieldRecords| match record {
            Some(option) => {
                records.insert(field.to_string(), option.clone());
            }
            None => {
                records.remove(field);
            }
        };
        let segments = self.load_segments()?;
        if segments.is_empty() {
            apply_record(&mut self.segment_manifest.write().fields);
        } else {
            use self::segment::ManagedSegmentInfo;
            use self::segment::merge_engine::{MergeConfig, MergeEngine};

            let managed: Vec<ManagedSegmentInfo> = segments
                .iter()
                .map(|info| {
                    let mut mi = ManagedSegmentInfo::new(info.clone());
                    mi.size_bytes = self.segment_size_bytes(&info.segment_id);
                    mi
                })
                .collect();

            // Reserve one fresh generation per source segment up front, so
            // every rebuilt segment has a final ID before any I/O runs —
            // the merge engine writes to `new_segment_ids` directly, no
            // renumbering needed after the fact.
            let mut new_segment_ids = Vec::with_capacity(segments.len());
            for _ in &segments {
                let generation = self.next_generation()?;
                new_segment_ids.push(format!("merged_{generation}"));
            }

            let engine = MergeEngine::new(
                MergeConfig {
                    use_compound: self.config.use_compound,
                    field_doc_values: self.current_field_doc_values(),
                    field_highlight_offsets: self.current_field_highlight_offsets(),
                    field_readings: self.current_field_readings(),
                    default_doc_values: self.config.store_doc_values,
                    index_analyzer: Some(self.config.analyzer.clone()),
                    ..MergeConfig::default()
                },
                self.storage.clone(),
            );
            // Nothing is published yet: a failure here leaves every source
            // segment and the manifest completely untouched (Issue #1081's
            // acceptance criterion). The segments rewritten before the
            // failure are on disk, though, referenced by no manifest; they
            // are deleted here, since a rebuild now fails on a stored value
            // the field's new option cannot take (Issue #1683), and a
            // caller fixing such values one by one would otherwise leave a
            // copy of most of the index per attempt until the next open's
            // orphan sweep. A failure to delete them is logged only: the
            // sweep still reclaims them.
            let results = match rewrite(&engine, &managed, &new_segment_ids) {
                Ok(results) => results,
                Err(e) => {
                    if let Err(cleanup) =
                        delete_files_of_segments(self.storage.as_ref(), &new_segment_ids)
                    {
                        log::warn!(
                            "cannot delete every file of the segments {}, written by a \
                             rewrite of field '{field}' that failed: {cleanup}; what is left \
                             goes at the next open's orphan sweep",
                            new_segment_ids.join(", ")
                        );
                    }
                    return Err(e);
                }
            };

            // Publish the whole batch as ONE manifest write (mirrors
            // `merge_segment_set`): drop every source and insert every
            // rebuilt segment, each keeping the generation its own ID
            // already encodes.
            let mut new_infos: Vec<SegmentInfo> = Vec::with_capacity(results.len());
            for (result, new_segment_id) in results.into_iter().zip(&new_segment_ids) {
                let mut info = result.new_segment.segment_info;
                if let Some(generation) = segment_manifest::stem_ordinal(new_segment_id) {
                    info.generation = generation;
                }
                new_infos.push(info);
            }
            let source_ids: Vec<String> = segments.iter().map(|s| s.segment_id.clone()).collect();
            // Once the manifest is published the rewrite has taken effect,
            // even when the sync after its rename failed: the next open
            // reads the rewritten segments, so memory and the caller's
            // change to the field must follow (Issue #1542).
            let sync_error = segment_manifest::publish_with_until_published(
                self.storage.as_ref(),
                &self.segment_manifest,
                |list, records| {
                    list.retain(|entry| !source_ids.contains(&entry.segment_id));
                    for info in new_infos {
                        segment_manifest::upsert_entry(list, info);
                    }
                    apply_record(records);
                },
            )?;

            if let Some(e) = sync_error {
                // A crash may bring back the previous manifest, which lists
                // the replaced segments, so their files stay, even once no
                // reader can read them: only their cached readers go. The
                // next open's orphan sweep removes whichever segments the
                // manifest it reads does not list.
                self.release_replaced_segment_readers();
                log::warn!(
                    "the rewrite of field {field} has taken effect: {e}. The files of the \
                     segments it replaced are left for the next open's orphan sweep"
                );
            } else {
                // Physical cleanup only: the manifest write above already
                // removed the sources from discovery atomically, so a file
                // left behind is an unreferenced orphan the next open's
                // sweep reclaims. Returning its error would skip the
                // caller's change to the field and report a rewrite that
                // took effect as a failed one, so a rebuild would keep the
                // old analyzer (Issue #1436), so a failure is only logged. A
                // segment some reader can still read keeps its files until
                // that reader is dropped (Issue #1680), and a later
                // writer-side call deletes them (Issue #1848).
                self.retire_replaced_segments(&source_ids);
            }
        }
        Ok(())
    }

    /// Load the segments a reader may see, i.e. the published ones.
    ///
    /// The writer flushes a segment as soon as its buffer fills, so a
    /// segment can be fully written while its documents are not committed.
    /// Skipping those here is what makes the documented contract hold —
    /// documents become searchable only after `commit()` — instead of
    /// depending on whether a searcher happened to be built in between
    /// (#1017).
    ///
    /// # Returns
    ///
    /// Published segments, ordered by generation.
    fn load_segments(&self) -> Result<Vec<SegmentInfo>> {
        // A pure in-memory read since #1021: the shared manifest mirrors
        // the last successfully persisted `segments.json` (save-then-swap),
        // and every entry in it is committed by construction. Zero storage
        // I/O per reader construction, where the `.meta` scan paid
        // O(segments) opens + parses.
        let mut segments = self.segment_manifest.read().segments.clone();
        segments.sort_by_key(|s| s.generation);
        Ok(segments)
    }

    /// Delete segment-shaped files the manifest does not list (#1021).
    ///
    /// A file participates when the stem before its first `.` is
    /// `segment_` or `merged_` followed by ASCII digits only — the two
    /// shapes this index mints — which also covers their `.delmap`s and
    /// per-field `.bkd`s while rejecting foreign names. A stem present in
    /// `manifest` is live and kept. Deletions are best-effort: the sweep is
    /// an optimization, never a correctness requirement.
    ///
    /// The files are deleted only after a sync of the storage succeeds
    /// (Issue #1812): when the sync after the manifest's rename failed, the
    /// previous manifest may still come back after a crash, and it names
    /// the segments the new one replaced.
    fn sweep_orphans(storage: &dyn Storage, manifest: &[SegmentInfo], files: &[String]) {
        let mut orphans = Vec::new();
        for file in files {
            if file == "segments.json.tmp" {
                orphans.push(file.as_str());
                continue;
            }
            let Some(stem) = file.split('.').next() else {
                continue;
            };
            let ordinal = stem
                .strip_prefix("segment_")
                .or_else(|| stem.strip_prefix("merged_"));
            let Some(ordinal) = ordinal else {
                continue;
            };
            if ordinal.is_empty() || !ordinal.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            if manifest.iter().any(|s| s.segment_id == stem) {
                continue;
            }
            // No content inspection (#1024): `.meta` files are legacy
            // artifacts, and the manifest is the sole authority — a file
            // the manifest does not list is an orphan by definition
            // (a crash in a publication window, an unfinished merge
            // cleanup, or a segment written by a standalone writer).
            orphans.push(file.as_str());
        }
        manifest_io::delete_after_sync(storage, &orphans, "lexical store");
    }

    /// The legacy-migration scan (#1021/#1024): read every pre-manifest
    /// `.meta` on storage — the ONE sanctioned `.meta` read left, used by
    /// `open` when no authoritative manifest exists. Unpublished records
    /// (`committed: false`, written by pre-#1024 builds for
    /// flushed-but-uncommitted segments) are skipped.
    fn scan_segment_metas_from(storage: &dyn Storage) -> Result<Vec<SegmentInfo>> {
        /// The on-disk shape of a pre-#1024 `.meta`, parsed only here.
        /// `committed` defaulted to true for records older than #1017.
        #[derive(serde::Deserialize)]
        struct LegacyMetaRecord {
            segment_id: String,
            doc_count: u64,
            min_doc_id: u64,
            max_doc_id: u64,
            generation: u64,
            has_deletions: bool,
            shard_id: u16,
            #[serde(default = "legacy_committed_default")]
            committed: bool,
        }
        fn legacy_committed_default() -> bool {
            true
        }

        let files = storage.list_files()?;
        let mut segments = Vec::new();

        for file in &files {
            // Both freshly flushed segments (`segment_*`) and segments produced
            // by a merge (`merged_*`, Issue #754) are discovered here.
            if (file.starts_with("segment_") || file.starts_with("merged_"))
                && file.ends_with(".meta")
            {
                let mut input = storage.open_input(file)?;
                let mut data = Vec::new();
                Read::read_to_end(&mut input, &mut data)?;

                let record: LegacyMetaRecord = serde_json::from_slice(&data).map_err(|e| {
                    LaurusError::index(format!("Failed to parse segment metadata: {e}"))
                })?;
                if !record.committed {
                    continue;
                }
                segments.push(SegmentInfo {
                    segment_id: record.segment_id,
                    doc_count: record.doc_count,
                    min_doc_id: record.min_doc_id,
                    max_doc_id: record.max_doc_id,
                    generation: record.generation,
                    has_deletions: record.has_deletions,
                    deleted_count: None,
                    shard_id: record.shard_id,
                });
            }
        }

        Ok(segments)
    }

    /// Force-merge every current segment into a single new segment (Issue
    /// #754), the classic `optimize()` / force-merge semantics.
    ///
    /// Discovers the current segments, merges them with the (correct, typed)
    /// [`MergeEngine`](self::segment::merge_engine::MergeEngine), rewrites the
    /// merged segment's metadata generation so it sorts as the newest segment,
    /// and deletes the now-merged source segments' files so segment discovery
    /// ([`Self::load_segments`]) sees only the merged result. A no-op when
    /// fewer than two segments exist.
    fn force_merge_all(&self) -> Result<()> {
        self.force_merge_all_within_budget(usize::MAX)
    }

    /// Like [`Self::force_merge_all`], but caps a single output segment's
    /// buffered memory during the merge at `budget` bytes (Issue #1164).
    ///
    /// `usize::MAX` reproduces [`Self::force_merge_all`] exactly (always one
    /// output segment); a smaller budget may split the result into several
    /// output segments instead of the usual one, trading a single-segment
    /// index for a bounded peak merge memory. See
    /// [`MergeConfig::max_merge_buffer_memory`](self::segment::merge_engine::MergeConfig::max_merge_buffer_memory)
    /// for exactly what this does and does not bound.
    fn force_merge_all_within_budget(&self, budget: usize) -> Result<()> {
        let segments = self.load_segments()?;
        if segments.len() < 2 {
            // Zero or one segment: nothing to compact.
            return Ok(());
        }
        self.merge_segment_set_bounded(&segments, budget)
    }

    /// Auto-merge implementation behind the [`LexicalIndex::maybe_merge`] hook
    /// run after each commit (Issue #755).
    ///
    /// Keeps the segment count bounded without a manual
    /// [`optimize()`](LexicalIndex::optimize): when the number of segments
    /// exceeds [`InvertedIndexConfig::max_segments`], runs of up to
    /// [`merge_factor`](InvertedIndexConfig::merge_factor) segments of
    /// similar size are merged, each into one segment, the smallest run of
    /// `merge_factor` segments first, else the smallest run of two or more
    /// (see [`auto_merge_window`]). Cheap when no merge is needed (a
    /// segment count check). Disable by raising `max_segments`.
    ///
    /// Merging only similar sizes (Issue #1397) bounds write amplification:
    /// a large segment is not rewritten to absorb a much smaller one, so
    /// each byte is rewritten a logarithmic number of times instead of once
    /// per merge.
    ///
    /// The count decides only when a call starts merging (Issue #1836).
    /// Once it has merged, the call keeps merging until it has removed
    /// `merge_factor - 1` segments (what a single merge of `merge_factor`
    /// segments removes) or no run qualifies, even after the count is back
    /// at or below `max_segments` (see [`auto_merge_continues`]). So a call
    /// does one full run's work, and a commit that publishes several
    /// segments of very different sizes, where one merge of the small tier
    /// may remove a single segment, does not leave the count behind. Every
    /// merge turns two or more segments into one, so the loop always
    /// terminates.
    ///
    /// With commits of one segment each, two commits that merge are at
    /// least `merge_factor - 1` commits apart, as long as the count stays
    /// within `max_segments` between commits and every call that merges
    /// removes its `merge_factor - 1`: such a call leaves at most
    /// `max_segments + 2 - merge_factor` segments, and the next one starts
    /// only once later commits have raised the count past `max_segments`.
    /// A call that stopped as soon as the count was back at `max_segments`
    /// removed a single segment instead, so that every commit could merge.
    ///
    /// The count can stay above `max_segments` while small segments wait
    /// for partners of similar size. As long as each commit publishes
    /// fewer than `merge_factor` segments, it stays within
    /// `max(max_segments, 1 + log_8(index size / smallest segment))`
    /// (uncapped), whichever way a call ends:
    ///
    /// - It returns before merging: the count is at most `max_segments`.
    /// - It has removed `merge_factor - 1` segments, at least as many as
    ///   the commit added: the count is at most what it was before the
    ///   commit.
    /// - No run qualifies: every two size-adjacent segments differ by more
    ///   than [`AUTO_MERGE_TIER_RATIO`], so there are at most
    ///   `1 + log_8(largest / smallest)` of them.
    ///
    /// A call that cannot list the segment sizes merges nothing, and the
    /// bound assumes it does not happen. With `merge_factor = 2` one call
    /// only offsets the commit's own segment, so a count that has risen
    /// stays there.
    ///
    /// [`InvertedIndexConfig::max_merged_segment_bytes`] (Issue #1394) limits
    /// which segments are taken, like Lucene's `maxMergedSegmentMB`: a run
    /// stops before its total would exceed it, and a segment already at or
    /// over it is never taken. The cap is applied to the candidates and not
    /// passed as the merge budget, because a budgeted merge can split into
    /// as many outputs as it has sources, which would leave the count
    /// unchanged and re-run the same merge on every commit.
    fn auto_merge(&self) -> Result<()> {
        let merge_factor = self.config.merge_factor as usize;
        let max_segments = self.config.max_segments as usize;
        let mut removed = 0;
        loop {
            let segments = self.load_segments()?;
            if !auto_merge_continues(segments.len(), max_segments, merge_factor, removed) {
                // Under the threshold before any merge, or the call has
                // removed what one full run removes.
                return Ok(());
            }

            let segment_ids: Vec<String> = segments.iter().map(|s| s.segment_id.clone()).collect();
            let Ok(sizes) = self.segment_sizes(&segment_ids) else {
                // Listing failed: skip this commit's merge rather than fail
                // it, the next commit's auto-merge will retry.
                return Ok(());
            };

            let mut by_size: Vec<(SegmentInfo, u64)> = segments.into_iter().zip(sizes).collect();
            by_size.sort_by_key(|(_, size)| *size);
            let sizes_sorted: Vec<u64> = by_size.iter().map(|(_, size)| *size).collect();

            let Some(window) = auto_merge_window(
                &sizes_sorted,
                merge_factor,
                self.config.max_merged_segment_bytes,
            ) else {
                return Ok(());
            };
            removed += window.len() - 1;
            let subset: Vec<SegmentInfo> = by_size.drain(window).map(|(s, _)| s).collect();

            self.merge_segment_set_bounded(&subset, usize::MAX)?;
        }
    }

    /// Reserve the generation for a newly merged segment (#1024).
    ///
    /// Taken from the shared in-memory counter, which every flush also
    /// reserves from — so a merge can no longer collide with a segment
    /// flushed but not yet committed (#1017), nor tie with a surviving
    /// writer's next flush (both used to compute `max + 1` independently).
    /// A reservation consumed by a merge that later fails leaves a gap in
    /// the numbering, which is harmless.
    ///
    /// # Returns
    ///
    /// The generation a newly merged segment should take.
    fn next_generation(&self) -> Result<u64> {
        Ok(segment_manifest::reserve_generation(&self.segment_manifest))
    }

    /// Merge a set of source segments into a single new segment.
    ///
    /// Shared by [`Self::force_merge_all`] (all segments) and
    /// [`Self::maybe_merge`] (a policy-selected subset). Runs the (correct,
    /// typed) [`MergeEngine`](self::segment::merge_engine::MergeEngine), rewrites
    /// the merged segment's generation to `next_generation` so it sorts as the
    /// newest, and deletes the source segments (their `.meta` first, so they
    /// drop out of `.meta` file-scan discovery before their now-orphaned data
    /// files are removed — minimizing any window in which a document could be
    /// seen in both a source and the merged segment). A no-op for fewer than
    /// two sources.
    /// Every currently-declared field's `doc_values` setting, from the
    /// index's current fields (`self.fields`) -- the same table
    /// [`Self::writer`] builds `InvertedIndexWriterConfig::fields` from. Feeds
    /// [`MergeConfig::field_doc_values`](self::segment::merge_engine::MergeConfig::field_doc_values)
    /// so a merge or field rebuild resolves DocValues from the CURRENT
    /// schema first (Issue #1047), not from whatever a source segment
    /// happens to have on disk.
    fn current_field_doc_values(&self) -> HashMap<String, bool> {
        let mut out = HashMap::new();
        for (name, option) in self.fields.read().iter() {
            if let Some(dv) = option.doc_values() {
                out.insert(name.clone(), dv);
            }
        }
        out
    }

    /// Every currently-declared `Text` field's effective `highlight_offsets`
    /// setting (Issue #596), from the index's current fields. Feeds
    /// [`MergeConfig::field_highlight_offsets`](self::segment::merge_engine::MergeConfig::field_highlight_offsets),
    /// so a merge drops the `.hlo` records of a field whose schema turned
    /// the option off.
    fn current_field_highlight_offsets(&self) -> HashMap<String, bool> {
        self.fields
            .read()
            .iter()
            .filter(|(_, option)| matches!(option, FieldOption::Text(_)))
            .map(|(name, option)| (name.clone(), highlight_offsets_for(Some(option))))
            .collect()
    }

    /// Every currently-declared `Text` field's effective `readings` setting
    /// (Issue #2019), from the index's current fields. Feeds
    /// [`MergeConfig::field_readings`](self::segment::merge_engine::MergeConfig::field_readings),
    /// so a merge drops the reading counts of a field whose schema turned
    /// the option off.
    fn current_field_readings(&self) -> HashMap<String, bool> {
        self.fields
            .read()
            .iter()
            .filter(|(_, option)| matches!(option, FieldOption::Text(_)))
            .map(|(name, option)| (name.clone(), readings_for(Some(option))))
            .collect()
    }

    /// Merge a set of source segments, producing one or more new segments
    /// (Issue #1164: more than one only when `budget` is reached before
    /// every source has been replayed; `usize::MAX` always produces one,
    /// the pre-#1164 behavior).
    ///
    /// Shared by [`Self::force_merge_all_within_budget`] (all segments) and
    /// [`Self::maybe_merge`] (a policy-selected subset, always called with
    /// `usize::MAX`). Runs the (correct, typed)
    /// [`MergeEngine`](self::segment::merge_engine::MergeEngine), reserving one
    /// fresh generation per source up front -- output count is structurally
    /// `<= sources.len()`, so this always reserves enough (an unused
    /// reservation is a harmless gap, see [`Self::next_generation`]'s doc
    /// comment) -- and deletes the source segments (their `.meta` first, so
    /// they drop out of `.meta` file-scan discovery before their
    /// now-orphaned data files are removed — minimizing any window in which
    /// a document could be seen in both a source and a merged output). A
    /// no-op for fewer than two sources.
    fn merge_segment_set_bounded(&self, sources: &[SegmentInfo], budget: usize) -> Result<()> {
        use self::segment::merge_engine::{MergeConfig, MergeEngine};
        use self::segment::{ManagedSegmentInfo, MergeCandidate, MergeStrategy};

        if sources.len() < 2 {
            return Ok(());
        }

        let managed: Vec<ManagedSegmentInfo> = sources
            .iter()
            .map(|info| {
                let mut mi = ManagedSegmentInfo::new(info.clone());
                mi.size_bytes = self.segment_size_bytes(&info.segment_id);
                mi
            })
            .collect();
        let candidate = MergeCandidate {
            segments: sources.iter().map(|s| s.segment_id.clone()).collect(),
            priority: 1.0,
            estimated_size: 0,
            strategy: MergeStrategy::SizeBased,
        };

        // The merged output must sort as the newest, so each reserved
        // generation is one past the highest on storage — including
        // segments flushed but not yet published, which a merge must not
        // collide with (#1017).
        let mut new_segment_ids = Vec::with_capacity(sources.len());
        for _ in sources {
            let generation = self.next_generation()?;
            new_segment_ids.push(format!("merged_{generation}"));
        }

        let engine = MergeEngine::new(
            MergeConfig {
                use_compound: self.config.use_compound,
                field_doc_values: self.current_field_doc_values(),
                field_highlight_offsets: self.current_field_highlight_offsets(),
                field_readings: self.current_field_readings(),
                default_doc_values: self.config.store_doc_values,
                index_analyzer: Some(self.config.analyzer.clone()),
                max_merge_buffer_memory: budget,
                ..MergeConfig::default()
            },
            self.storage.clone(),
        );
        let results = engine.merge_segments(&candidate, &managed, &new_segment_ids)?;

        // Publish the merge transition as ONE manifest write (#1021/#1164):
        // drop the sources and insert every output segment with its final
        // generation (recovered from its id, same as `Self::rebuild_field`),
        // applied as a delta to the LIVE list — never a snapshot
        // replacement, which would lose a mutation that landed since this
        // merge computed its sources. Everything after this is advisory
        // (`.meta`) or physical cleanup, and every crash window below
        // resolves in the manifest's favor.
        let mut new_infos: Vec<SegmentInfo> = Vec::with_capacity(results.len());
        for result in &results {
            let mut info = result.new_segment.segment_info.clone();
            if let Some(generation) = segment_manifest::stem_ordinal(&info.segment_id) {
                info.generation = generation;
            }
            new_infos.push(info);
        }
        let source_ids: Vec<String> = sources.iter().map(|s| s.segment_id.clone()).collect();
        segment_manifest::publish_with(self.storage.as_ref(), &self.segment_manifest, |list| {
            list.retain(|entry| !source_ids.contains(&entry.segment_id));
            for info in new_infos {
                segment_manifest::upsert_entry(list, info);
            }
        })?;

        // Physical cleanup only (#1024): the manifest write above already
        // removed the sources from discovery atomically, so file deletion
        // order no longer matters — anything a crash leaves behind is an
        // unreferenced orphan the next open's sweep reclaims. The merge has
        // taken effect, so a failed deletion is logged, not returned (Issue
        // #1848). A source some reader can still read keeps its files until
        // that reader is dropped (Issue #1680), and a later writer-side call
        // deletes them.
        self.retire_replaced_segments(&source_ids);
        #[cfg(test)]
        segment_reader_cache::test_hooks::run_after_merge();

        Ok(())
    }

    /// Drop the cached readers of the segments the manifest no longer lists
    /// (Issue #1423), right after a merge or a field rebuild publishes. Left
    /// to the next reader build, the replaced segments' parts would stay in
    /// memory until something reads the index again.
    fn release_replaced_segment_readers(&self) {
        let segments = self.segment_manifest.read().segments.clone();
        self.segment_readers.retain(&segments);
    }

    /// Release the cached readers of the segments `replaced`, as
    /// [`Self::release_replaced_segment_readers`] does, right after a merge
    /// or a field rebuild published the manifest without them, and delete
    /// the files of those no reader can read.
    ///
    /// The files of a replaced segment a reader can still read stay until
    /// the last such reader is dropped (Issue #1680): a segment reader opens
    /// its parts on first use, so a searcher built before the publish may
    /// read them later. Dropping that reader only records the segment as
    /// released, and the next writer-side call deletes its files (Issue
    /// #1848).
    fn retire_replaced_segments(&self, replaced: &[String]) {
        let segments = self.segment_manifest.read().segments.clone();
        self.segment_readers.retire(&segments, replaced);
        self.delete_released_segments();
    }

    /// Delete the files of the replaced segments no reader holds any more
    /// (Issue #1848): the writer's side of
    /// [`SegmentReaderCache::delete_released`](segment_reader_cache::SegmentReaderCache::delete_released),
    /// run by every call that holds the writer lock in a store: a commit's
    /// automatic merge, an optimize, a field rewrite, a close, and
    /// [`LexicalIndex::delete_unused_files`]. With nothing released it does
    /// no I/O.
    fn delete_released_segments(&self) {
        self.segment_readers.delete_released(self.storage.as_ref());
    }

    /// Sum the on-disk size of every file belonging to `segment_id`.
    fn segment_size_bytes(&self, segment_id: &str) -> u64 {
        let prefix = format!("{segment_id}.");
        self.storage
            .list_files()
            .map(|files| {
                files
                    .iter()
                    .filter(|f| f.starts_with(&prefix))
                    .map(|f| self.storage.metadata(f).map(|m| m.size).unwrap_or(0))
                    .sum()
            })
            .unwrap_or(0)
    }

    /// Sum the on-disk size of every file belonging to each of `segment_ids`,
    /// in the same order, from a single directory listing (Issue #1394).
    ///
    /// [`Self::segment_size_bytes`] does the same lookup per segment, which
    /// on [`FileStorage`] is a full
    /// recursive directory walk; calling it once per segment in
    /// [`Self::auto_merge`] would redo that walk on every commit once a
    /// [`InvertedIndexConfig::max_merged_segment_bytes`] cap can leave
    /// "computed every size, merged nothing" as a steady state. This lists
    /// once and buckets by segment id instead.
    fn segment_sizes(&self, segment_ids: &[String]) -> Result<Vec<u64>> {
        let files = self.storage.list_files()?;
        Ok(segment_ids
            .iter()
            .map(|id| {
                let prefix = format!("{id}.");
                files
                    .iter()
                    .filter(|f| f.starts_with(&prefix))
                    .map(|f| self.storage.metadata(f).map(|m| m.size).unwrap_or(0))
                    .sum()
            })
            .collect())
    }

    /// Delete an index from the given directory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn delete_in_dir<P: AsRef<Path>>(dir: P) -> Result<()> {
        let storage_config = FileStorageConfig::new(&dir);
        let storage = FileStorage::new(&dir, storage_config)?;

        for file in storage.list_files()? {
            storage.delete_file(&file)?;
        }

        Ok(())
    }

    /// List all files in the index.
    pub fn list_files(&self) -> Result<Vec<String>> {
        self.check_closed()?;
        self.storage.list_files()
    }

    /// Returns the last WAL (Write-Ahead Log) sequence number recorded in the index metadata.
    ///
    /// Also exposed through the [`LexicalIndex`] trait (#1023): before that
    /// override existed, calls through `Box<dyn LexicalIndex>` resolved to
    /// the trait default `0`, making the checkpoint invisible to
    /// [`LexicalStore`](crate::lexical::store::LexicalStore) and
    /// `Engine::recover`.
    ///
    /// # Returns
    ///
    /// The last WAL sequence number as a `u64`.
    pub fn last_wal_seq(&self) -> u64 {
        self.metadata.read().last_wal_seq
    }

    /// Sets the last WAL (Write-Ahead Log) sequence number in the index metadata
    /// and persists the updated metadata to storage.
    ///
    /// # Arguments
    ///
    /// * `seq` - The new WAL sequence number to record.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success, or an error if the index is closed or the metadata write fails.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError`] if the index has been closed
    /// or if persisting the metadata fails.
    pub fn set_last_wal_seq(&self, seq: u64) -> Result<()> {
        self.check_closed()?;
        {
            let mut metadata = self.metadata.write();
            metadata.last_wal_seq = seq;
        }
        self.update_metadata()
    }
}

/// Largest size ratio [`InvertedIndex::auto_merge`] allows between the
/// biggest and the smallest segment of one merge (Issue #1397).
///
/// The tier idea from Lucene's `TieredMergePolicy`: small segments merge
/// with each other first and climb in size tiers, instead of a large
/// segment being rewritten to absorb each small one. Same value as the
/// vector index's `TieredMergePolicy::tier_ratio` default; the two policies
/// stay separate because the vector one only merges generation-contiguous
/// segments, while lexical auto-merge deliberately merges non-adjacent ones.
const AUTO_MERGE_TIER_RATIO: u64 = 8;

/// How many segments one [`InvertedIndex::auto_merge`] call keeps merging
/// to remove (Issue #1397): what a single merge of `merge_factor` segments
/// removes, with `merge_factor` below `2` acting as `2`.
fn auto_merge_removal_target(merge_factor: usize) -> usize {
    merge_factor.max(2) - 1
}

/// Whether an [`InvertedIndex::auto_merge`] call that has removed `removed`
/// segments so far should look for another run to merge, with `count`
/// segments now (Issue #1836).
///
/// The count decides only whether a call starts: before its first merge,
/// the call goes on only while the count exceeds `max_segments`. Once it has
/// merged, it goes on until it has removed
/// [`auto_merge_removal_target`] segments, even when the count is back at
/// or below `max_segments`. Stopping there instead made a call that started
/// at `max_segments + 1` remove a single segment, so that with commits of
/// one segment every commit merged.
fn auto_merge_continues(
    count: usize,
    max_segments: usize,
    merge_factor: usize,
    removed: usize,
) -> bool {
    removed < auto_merge_removal_target(merge_factor) && (removed > 0 || count > max_segments)
}

/// How many of the size-ascending `sizes`, starting from `sizes[0]`, one
/// merge should take (Issues #1394, #1397). `0` means no merge from this
/// anchor: fewer than two segments exist, or fewer than two qualify.
///
/// Takes segments in order, up to `merge_factor` of them, and stops at the
/// first one that is at or over `cap`, would push the running total over
/// it, or is more than [`AUTO_MERGE_TIER_RATIO`] times `sizes[0]` (a size
/// of `0`, from a failed size lookup, counts as `1`). Whatever is taken
/// still becomes exactly one segment, so every merge lowers the count by at
/// least one.
fn auto_merge_take(sizes: &[u64], merge_factor: usize, cap: u64) -> usize {
    if sizes.len() < 2 {
        return 0;
    }
    let limit = merge_factor.clamp(2, sizes.len());
    let ceiling = sizes[0].max(1).saturating_mul(AUTO_MERGE_TIER_RATIO);
    let (mut sum, mut take) = (0u64, 0usize);
    for &size in &sizes[..limit] {
        if size >= cap || size > ceiling || sum.saturating_add(size) > cap {
            break;
        }
        sum += size;
        take += 1;
    }
    if take < 2 { 0 } else { take }
}

/// The run of the size-ascending `sizes` [`InvertedIndex::auto_merge`]
/// should merge next, or `None` when no run qualifies (Issue #1397).
///
/// Tries each segment in ascending order as the run's anchor, and returns
/// the first full run, of `merge_factor` segments (at least 2), that
/// [`auto_merge_take`] accepts; when there is none, the first run of two or
/// more it accepts. Sliding the anchor matters: anchored at the smallest
/// segment only, a newly flushed tiny segment whose neighbors have outgrown
/// it would block every merge above it, and the count would grow with each
/// commit.
///
/// A full run comes first (Issue #1836) because it removes the most
/// segments per segment rewritten. Taking the first run of any length
/// instead paired each new tiny segment with the one neighbor still within
/// [`AUTO_MERGE_TIER_RATIO`] of it, rewriting that neighbor to absorb one
/// segment at a time while a full run waited above them.
fn auto_merge_window(sizes: &[u64], merge_factor: usize, cap: u64) -> Option<Range<usize>> {
    let full = merge_factor.max(2);
    let mut shorter = None;
    for start in 0..sizes.len() {
        let take = auto_merge_take(&sizes[start..], merge_factor, cap);
        if take == full {
            return Some(start..start + take);
        }
        if take >= 2 && shorter.is_none() {
            shorter = Some(start..start + take);
        }
    }
    shorter
}

impl LexicalIndex for InvertedIndex {
    fn reader(&self) -> Result<Arc<dyn LexicalIndexReader>> {
        self.check_closed()?;

        // Every field is set here, with no
        // `..InvertedIndexReaderConfig::default()`: it would mask the values
        // configured on the index — the query/filter cache budget
        // (Issue #578) and the posting-cache settings (Issue #1200) — and it
        // builds a `StandardAnalyzer`, compiling its regex, only to drop it
        // at each reader (Issue #1819). The index has no preload setting.
        let reader_config = InvertedIndexReaderConfig {
            analyzer: self.config.analyzer.clone(),
            max_filter_cache_memory: self.config.max_filter_cache_memory,
            enable_posting_cache: self.config.enable_posting_cache,
            max_cache_memory: self.config.max_cache_memory,
            preload_segments: false,
        };

        // The segments a commit left unchanged keep their readers, and with
        // them their term dictionaries and the rest of what they loaded
        // (Issue #1423): the first search or `_id` lookup after a commit
        // reads only what the commit changed. The snapshot is taken under
        // the cache's lock, so a build of an older snapshot cannot overwrite
        // a newer one's readers.
        let reader = InvertedIndexReader::with_segment_cache(
            self.storage.clone(),
            reader_config,
            &self.segment_readers,
            || self.load_segments(),
        )?
        .with_id_filter(Arc::clone(&self.id_filter));
        Ok(Arc::new(reader))
    }

    fn writer(&self) -> Result<Box<dyn LexicalIndexWriter>> {
        self.check_closed()?;

        let writer_config = self.writer_config();
        // Hand the writer the shared metadata and manifest handles
        // (#1023 / #1021). This is the ONLY constructor that does: writers
        // built through the public `InvertedIndexWriter::new` — the merge
        // engine's internal replay writer included — get neither handle
        // and therefore can touch neither `metadata.json` nor
        // `segments.json`.
        let writer = InvertedIndexWriter::with_shared_state(
            self.storage.clone(),
            writer_config,
            Arc::clone(&self.metadata),
            Arc::clone(&self.segment_manifest),
        )?;
        Ok(Box::new(writer))
    }

    fn storage(&self) -> &Arc<dyn Storage> {
        &self.storage
    }

    fn close(&self) -> Result<()> {
        self.closed.store(true, Ordering::SeqCst);
        // A closed index builds no more readers (Issue #1423).
        self.segment_readers.clear();
        // What a reader dropped after this releases is left to the next
        // open's orphan sweep (Issue #1848).
        self.delete_released_segments();
        Ok(())
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }

    fn stats(&self) -> Result<InvertedIndexStats> {
        self.check_closed()?;

        // Summed from the manifest, not read from the metadata counters
        // (Issue #1212): the manifest records each segment's documents and
        // deletions as they are persisted, so the counts cannot drift. The
        // segments are taken from the same read (Issue #1824).
        let (doc_count, deleted_count, segment_ids) = {
            let manifest = self.segment_manifest.read();
            let (doc_count, deleted_count) = segment_manifest::index_counts_of(&manifest);
            let segment_ids: Vec<String> = manifest
                .segments
                .iter()
                .map(|segment| segment.segment_id.clone())
                .collect();
            (doc_count, deleted_count, segment_ids)
        };
        let total_size = self.segment_sizes(&segment_ids)?.into_iter().sum();
        let metadata = self.metadata.read();
        Ok(InvertedIndexStats {
            doc_count,
            segment_count: u32::try_from(segment_ids.len()).unwrap_or(u32::MAX),
            total_size,
            deleted_count,
            last_modified: metadata.modified,
        })
    }

    fn document_counts(&self) -> Result<(u64, u64)> {
        self.check_closed()?;
        // The manifest alone: no listing of the storage (Issue #1824).
        Ok(segment_manifest::index_counts(&self.segment_manifest))
    }

    fn optimize(&self) -> Result<()> {
        self.check_closed()?;
        // Before the merge, which a single segment skips (Issue #1848).
        self.delete_released_segments();
        self.force_merge_all()?;
        self.update_metadata()?;
        Ok(())
    }

    fn optimize_within_budget(&self, max_merge_buffer_memory: usize) -> Result<()> {
        self.check_closed()?;
        self.delete_released_segments();
        self.force_merge_all_within_budget(max_merge_buffer_memory)?;
        self.update_metadata()?;
        Ok(())
    }

    fn maybe_merge(&self) -> Result<()> {
        self.check_closed()?;
        // Every commit that reaches the store runs this, merging or not
        // (Issue #1848).
        self.delete_released_segments();
        self.auto_merge()
    }

    fn delete_unused_files(&self) {
        self.delete_released_segments();
    }

    fn refresh(&self) -> Result<()> {
        // Deliberately does NOT re-read `metadata.json` (#1023): the
        // in-memory copy is the authority — every writer this index hands
        // out applies its commit deltas directly to the shared lock, so the
        // lock is always at least as fresh as the file. Re-reading used to
        // be how `LexicalStore::commit` picked up the writer's values, and
        // it was also how the merge engine's inflated counts were laundered
        // back into memory.
        self.check_closed()?;
        Ok(())
    }

    fn last_wal_seq(&self) -> u64 {
        InvertedIndex::last_wal_seq(self)
    }

    fn set_last_wal_seq(&self, seq: u64) -> Result<()> {
        InvertedIndex::set_last_wal_seq(self, seq)
    }

    fn searcher(&self) -> Result<Box<dyn LexicalSearcher>> {
        self.check_closed()?;
        let reader = self.reader()?;
        let searcher = InvertedIndexSearcher::from_arc(reader)
            .with_default_fields(self.config.default_fields.clone())
            .with_parsed_query_cache_capacity(self.config.parsed_query_cache_capacity);
        Ok(Box::new(searcher))
    }

    fn default_fields(&self) -> Result<Vec<String>> {
        Ok(self.config.default_fields.clone())
    }

    fn add_field(&self, name: &str, option: FieldOption) -> Result<()> {
        let mut fields = self.fields.write();
        if fields.contains_key(name) {
            return Err(LaurusError::invalid_argument(format!(
                "Field '{name}' already exists in the lexical index"
            )));
        }
        // The next manifest save records it (Issue #1873).
        self.segment_manifest
            .write()
            .fields
            .insert(name.to_string(), option.clone());
        fields.insert(name.to_string(), option);
        Ok(())
    }

    /// Discard `name`'s data from every segment, then remove it from the
    /// index's fields (Issue #1546).
    ///
    /// The discard rewrites every segment, as [`Self::rebuild_field`] does,
    /// without the field's postings, BKD points, norms, doc values and
    /// stored value ([`MergeEngine::discard_field_across_segments`]), and
    /// publishes the rewritten segments in one manifest write. So the next
    /// writer no longer indexes the field, and a field added again under
    /// the same name starts empty, whether it came from the config the
    /// index was opened with or was added later. A name the index does not
    /// have is left alone.
    ///
    /// [`MergeEngine::discard_field_across_segments`]: self::segment::merge_engine::MergeEngine::discard_field_across_segments
    ///
    /// # Errors
    ///
    /// An error means nothing was published: the segments still hold the
    /// field's data and the field stays. Failing to delete the replaced
    /// segments' files after the manifest write is logged and not returned,
    /// as in [`Self::rebuild_field`]. So is a failed sync after the
    /// manifest's rename: the rewritten segments are published, so the
    /// field is removed, and the replaced segments' files are kept for the
    /// next open's orphan sweep (Issue #1542).
    fn delete_field(&self, name: &str) -> Result<()> {
        self.check_closed()?;
        if !self.fields.read().contains_key(name) {
            return Ok(());
        }
        self.rewrite_segments(name, None, |engine, segments, new_segment_ids| {
            engine.discard_field_across_segments(segments, name, new_segment_ids)
        })?;
        self.fields.write().remove(name);
        Ok(())
    }

    /// Discard `name`'s data from every segment, as [`Self::delete_field`]
    /// does, then register `name` under `option` (Issue #1876).
    ///
    /// The discard runs also when the index has not registered `name`, so
    /// the data an earlier version left in the segments under the name goes
    /// too: a field changed from a vector option to a lexical one starts
    /// empty. Errors, and a failed sync after the manifest's rename, are as
    /// in [`Self::delete_field`].
    /// The records `segments.json` held when the index was opened (Issue
    /// #1873): its segments' manifest records the option each field's data
    /// was written with, and every save of the manifest writes the fields of
    /// the segments it publishes.
    fn recorded_field_options(&self) -> Option<segment_manifest::FieldRecords> {
        self.recorded_fields.clone()
    }

    fn recreate_field(&self, name: &str, option: FieldOption) -> Result<()> {
        self.check_closed()?;
        self.rewrite_segments(name, Some(&option), |engine, segments, new_segment_ids| {
            engine.discard_field_across_segments(segments, name, new_segment_ids)
        })?;
        self.fields.write().insert(name.to_string(), option);
        Ok(())
    }

    /// Replace `name`'s option in the index's fields (`self.fields`), which
    /// the next writer is built with -- the same table
    /// [`Self::rebuild_field`] ends with, without its segment rewrite
    /// (Issue #1494).
    ///
    /// A change of `indexed` on a field whose queries read its values beside
    /// its BKD tree (Integer, Float, DateTime and Geo, which scan the stored
    /// documents of a segment without the tree, and Geo3d, which checks
    /// documents from DocValues) is refused: applied to the segments written
    /// afterwards only, it would leave some segments with the tree and
    /// others without, which the whole reader, a segment's view and a merge
    /// read differently (Issues #1868 and #1951). [`Self::rebuild_field`]
    /// makes that change.
    fn update_field_option(&self, name: &str, option: FieldOption) -> Result<()> {
        let mut fields = self.fields.write();
        let Some(slot) = fields.get_mut(name) else {
            return Err(LaurusError::invalid_argument(format!(
                "Field '{name}' does not exist in the lexical index"
            )));
        };
        if (slot.rewrites_segments_on_indexed_change()
            || option.rewrites_segments_on_indexed_change())
            && slot.indexed() != option.indexed()
        {
            return Err(LaurusError::invalid_argument(format!(
                "Changing whether field '{name}' is indexed rewrites every segment, \
                 so that none keeps a BKD tree the others lack: use rebuild_field"
            )));
        }
        // The segments written before and after the change take the same
        // queries (a change of `indexed` that would not is refused above),
        // so the next manifest save records the new option (Issue #1873).
        self.segment_manifest
            .write()
            .fields
            .insert(name.to_string(), option.clone());
        *slot = option;
        Ok(())
    }

    /// Rebuild `name` in every segment and publish the rebuilt segments in
    /// one manifest write.
    ///
    /// # Errors
    ///
    /// An error means nothing was published: the manifest lists the same
    /// segments as before and the field's option is unchanged. Once the
    /// manifest is published, the call returns `Ok` and the field's option
    /// is the new `option`, so documents indexed afterwards use it.
    /// Deleting the replaced segments' files after that is cleanup only: a
    /// failure there is logged at `warn` and not returned (Issue #1436),
    /// and the files left behind are reclaimed by the orphan sweep when the
    /// index is next opened. A manifest whose sync failed after its rename
    /// is published too: that failure is logged at `warn`, and the replaced
    /// segments' files are kept for the sweep, since a crash may bring back
    /// the previous manifest that lists them (Issue #1542).
    ///
    /// Returns the number of live documents whose data of the field was
    /// discarded for want of a stored value (Issue #1872; see
    /// [`LexicalIndex::rebuild_field`]).
    fn rebuild_field(
        &self,
        name: &str,
        option: FieldOption,
        analyzer: Option<Arc<dyn Analyzer>>,
    ) -> Result<u64> {
        self.check_closed()?;

        // #1083: `option` is the field's NEW setting. For anything other
        // than `Text`, term positions fall back to the index-wide default,
        // matching `InvertedIndexWriterConfig::stores_term_positions`'s
        // 3-level resolution.
        let target_term_vectors = match &option {
            FieldOption::Text(text_option) => text_option.term_vectors,
            _ => self.config.store_term_vectors,
        };
        // #1175: same shape again -- the NEW gap must win, so a rebuild
        // triggered by a `position_increment_gap` change re-numbers the
        // field's multi-valued positions under the new value instead of
        // silently falling back to the default.
        let target_position_increment_gap = self::writer::position_increment_gap_for(Some(&option));
        // #1047: same idea for DocValues -- `option.doc_values()` is
        // `None` only for `Bytes` (which has no such flag), so this falls
        // back to the index-wide default in exactly that one case.
        let target_doc_values = option.doc_values().unwrap_or(self.config.store_doc_values);

        // Issue #1868: the rebuild indexes the field only when `option` does,
        // as the writer does (`InvertedIndexWriterConfig::analyze_fields`). An
        // analyzer passed with an option that is not indexed would give the
        // rewritten segments the field's terms and points, and the segments
        // written afterwards none: a numeric field would then have a BKD tree
        // in some segments only.
        let analyzer = analyzer.filter(|_| option.indexed());

        // Issue #1872: a document without a stored value keeps the field's
        // data when `option` indexes it as the old option did.
        let keep_unstored = self
            .fields
            .read()
            .get(name)
            .is_some_and(|old| old.keeps_index_data_under(&option));

        // #1683: the stored values are converted to `option` as well, so a
        // change of the field's type rebuilds the documents written before
        // it as documents written after it.
        let mut discarded = 0;
        self.rewrite_segments(name, Some(&option), |engine, segments, new_segment_ids| {
            let (results, count) = engine.rebuild_field_across_segments(
                segments,
                name,
                &option,
                analyzer.as_ref(),
                target_term_vectors,
                target_doc_values,
                target_position_increment_gap,
                keep_unstored,
                new_segment_ids,
            )?;
            discarded = count;
            Ok(results)
        })?;

        // Update the field's option in the index's fields, which the next
        // writer is built with (#1081: also for a field from the config the
        // index was opened with).
        self.fields.write().insert(name.to_string(), option);
        Ok(discarded)
    }

    /// Whether [`Self::rebuild_field`] to `option` would discard a live
    /// document's data for want of a stored value (Issue #1872), without
    /// rebuilding.
    ///
    /// No segment is read when `option` does not index the field, or
    /// indexes it as the old option did: the rebuild then discards nothing
    /// for want of a stored value. Otherwise each published segment is read
    /// with the rebuild's own per-document test.
    fn rebuild_would_discard(
        &self,
        name: &str,
        option: &FieldOption,
        pending_deleted: &dyn Fn(u64) -> bool,
    ) -> Result<bool> {
        if !self.rebuild_may_discard(name, option)? {
            return Ok(false);
        }
        use self::segment::merge_engine::{MergeConfig, MergeEngine};
        let segments = self.load_segments()?;
        MergeEngine::new(MergeConfig::default(), self.storage.clone())
            .any_document_without_stored_value(&segments, name, pending_deleted)
    }

    /// Whether [`Self::rebuild_field`] to `option` can discard a document's
    /// data for want of a stored value, from the options alone (Issue
    /// #1875): `option` against the field's option in the index's fields,
    /// the one [`Self::rebuild_field`] keeps a document's data by.
    fn rebuild_may_discard(&self, name: &str, option: &FieldOption) -> Result<bool> {
        self.check_closed()?;
        Ok(FieldOption::rebuild_may_discard(
            self.fields.read().get(name),
            option,
        ))
    }

    /// Whether a live document of the published segments holds data of
    /// `name` (Issue #1902), read from each segment's norms and stored
    /// documents; stops at the first document found.
    fn field_holds_live_data(
        &self,
        name: &str,
        pending_deleted: &dyn Fn(u64) -> bool,
    ) -> Result<bool> {
        self.check_closed()?;
        use self::segment::merge_engine::{MergeConfig, MergeEngine};
        let segments = self.load_segments()?;
        MergeEngine::new(MergeConfig::default(), self.storage.clone()).any_document_with_field_data(
            &segments,
            name,
            pending_deleted,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexical::core::document::Document;
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
    use std::sync::Arc;

    #[allow(dead_code)]
    fn create_test_document(title: &str, body: &str) -> Document {
        Document::builder()
            .add_text("title", title)
            .add_text("body", body)
            .build()
    }

    /// Issue #1394: an uncapped merge of segments within the tier ratio
    /// takes `merge_factor` (clamped) of them.
    #[test]
    fn auto_merge_take_uncapped_matches_merge_factor() {
        assert_eq!(auto_merge_take(&[10, 20, 30, 40], 2, u64::MAX), 2);
        assert_eq!(auto_merge_take(&[10, 20, 30, 40], 10, u64::MAX), 4);
    }

    /// `merge_factor` bounds the run, and a value below 2 acts as 2.
    #[test]
    fn auto_merge_take_is_bounded_by_merge_factor() {
        assert_eq!(auto_merge_take(&[1, 1, 1, 1], 3, u64::MAX), 3);
        assert_eq!(auto_merge_take(&[1, 1, 1, 1], 0, u64::MAX), 2);
    }

    /// A segment at or over the cap, and everything after it (sizes are
    /// ascending), is excluded.
    #[test]
    fn auto_merge_take_excludes_segments_at_or_over_the_cap() {
        assert_eq!(auto_merge_take(&[10, 60, 100, 200], 10, 100), 2);
    }

    /// Issue #1397: the run stops at the first segment more than
    /// `AUTO_MERGE_TIER_RATIO` times its anchor, with room left under both
    /// `merge_factor` and the cap.
    #[test]
    fn auto_merge_take_stops_past_the_tier_ratio() {
        assert_eq!(auto_merge_take(&[10, 80, 81], 10, u64::MAX), 2);
        assert_eq!(auto_merge_take(&[10, 81], 10, u64::MAX), 0);
    }

    /// A zero size, from a failed size lookup, anchors as one byte rather
    /// than accepting only other zero sizes.
    #[test]
    fn auto_merge_take_treats_a_zero_size_anchor_as_one_byte() {
        assert_eq!(auto_merge_take(&[0, 8, 9], 10, u64::MAX), 2);
    }

    /// A run within the tier ratio still stops before its total exceeds the
    /// cap.
    #[test]
    fn auto_merge_take_applies_the_cap_within_a_tier() {
        assert_eq!(auto_merge_take(&[10, 20, 30, 40], 10, 60), 3);
    }

    /// Issue #1397: a small segment with no partner within the tier ratio
    /// does not block the runs above it, and the smallest qualifying run
    /// wins.
    #[test]
    fn auto_merge_window_slides_past_an_isolated_small_segment() {
        assert_eq!(auto_merge_window(&[1, 100, 100], 10, u64::MAX), Some(1..3));
        assert_eq!(
            auto_merge_window(&[1, 2, 100, 100], 10, u64::MAX),
            Some(0..2)
        );
        assert_eq!(auto_merge_window(&[1, 100, 10_000], 10, u64::MAX), None);
    }

    /// Anchors the cap rules out are skipped like any other anchor without
    /// a run.
    #[test]
    fn auto_merge_window_applies_the_cap_at_every_anchor() {
        assert_eq!(
            auto_merge_window(&[1, 30, 40, 200, 200], 10, 100),
            Some(1..3)
        );
        assert_eq!(auto_merge_window(&[1, 50, 60, 70], 10, 100), None);
    }

    /// Issue #1836: a run of `merge_factor` segments is taken before a
    /// shorter run below it, and the first shorter run when no run is full.
    #[test]
    fn auto_merge_window_takes_a_full_run_before_a_shorter_one() {
        let mut sizes = vec![1, 2];
        sizes.extend([100; 10]);
        assert_eq!(auto_merge_window(&sizes, 10, u64::MAX), Some(2..12));
        // The cap fits only nine of the ten: no run is full.
        assert_eq!(auto_merge_window(&sizes, 10, 950), Some(0..2));
    }

    /// Issue #1836: the count decides only whether a call starts merging.
    /// Once it has merged, it goes on, even at or below `max_segments`,
    /// until it has removed `merge_factor - 1` segments.
    #[test]
    fn auto_merge_continues_below_max_segments_once_it_has_merged() {
        assert!(!auto_merge_continues(100, 100, 10, 0));
        assert!(auto_merge_continues(101, 100, 10, 0));
        assert!(auto_merge_continues(95, 100, 10, 1));
        assert!(!auto_merge_continues(92, 100, 10, 9));
        // `merge_factor` below 2 acts as 2: one segment removed is enough.
        assert!(!auto_merge_continues(101, 100, 0, 1));
    }

    /// What [`simulate_auto_merge`] saw.
    struct SimulatedAutoMerge {
        /// (bytes flushed + bytes merged) / bytes flushed.
        write_amplification: f64,
        /// The largest segment count after any commit.
        max_count: usize,
        /// The first commit after which the count exceeded the bound
        /// documented on [`InvertedIndex::auto_merge`], if any.
        first_over_bound: Option<usize>,
        /// The commits, numbered from 1, whose call merged.
        merging_commits: Vec<usize>,
        /// How many segments each merge took.
        merge_lengths: Vec<usize>,
    }

    impl SimulatedAutoMerge {
        /// The fewest commits between two commits that merged, if two did.
        fn smallest_gap(&self) -> Option<usize> {
            self.merging_commits
                .windows(2)
                .map(|pair| pair[1] - pair[0])
                .min()
        }
    }

    /// Replay `commits` commits, each publishing segments of `batch` sizes,
    /// through the decisions of [`InvertedIndex::auto_merge`] --
    /// [`auto_merge_continues`] and [`auto_merge_window`] -- with a merged
    /// segment's size the sum of its sources, uncapped.
    fn simulate_auto_merge(
        commits: usize,
        batch: &[u64],
        max_segments: usize,
        merge_factor: usize,
    ) -> SimulatedAutoMerge {
        let smallest = batch.iter().copied().min().unwrap_or(1).max(1);
        let mut sizes: Vec<u64> = Vec::new();
        let (mut flushed, mut merged) = (0u64, 0u64);
        let mut sim = SimulatedAutoMerge {
            write_amplification: 0.0,
            max_count: 0,
            first_over_bound: None,
            merging_commits: Vec::new(),
            merge_lengths: Vec::new(),
        };
        for commit in 1..=commits {
            sizes.extend_from_slice(batch);
            flushed += batch.iter().sum::<u64>();
            let mut removed = 0;
            while auto_merge_continues(sizes.len(), max_segments, merge_factor, removed) {
                sizes.sort_unstable();
                let Some(window) = auto_merge_window(&sizes, merge_factor, u64::MAX) else {
                    break;
                };
                removed += window.len() - 1;
                sim.merge_lengths.push(window.len());
                let output: u64 = sizes.drain(window).sum();
                merged += output;
                sizes.push(output);
            }
            if removed > 0 {
                sim.merging_commits.push(commit);
            }
            sim.max_count = sim.max_count.max(sizes.len());
            // Merges keep the total, so the index size is what was flushed.
            let waiting = 1 + (flushed / smallest).ilog(AUTO_MERGE_TIER_RATIO) as usize;
            if sizes.len() > max_segments.max(waiting) && sim.first_over_bound.is_none() {
                sim.first_over_bound = Some(commit);
            }
        }
        sim.write_amplification = (flushed + merged) as f64 / flushed as f64;
        sim
    }

    /// Issue #1397: under a steady stream of equal commits, cumulative
    /// bytes written per byte indexed grow like a logarithm, and the count
    /// stays within `max(max_segments, 1 + log_8(index size / smallest
    /// segment))` (see [`InvertedIndex::auto_merge`]). Taking the smallest
    /// segments regardless of size rewrites linearly instead (about 250x vs
    /// 2,500x at these two lengths).
    #[test]
    fn auto_merge_write_amplification_is_logarithmic_in_simulation() {
        let wa_short = simulate_auto_merge(1_000, &[1], 2, 2).write_amplification;
        let long = simulate_auto_merge(10_000, &[1], 2, 2);
        let (wa_long, max_count) = (long.write_amplification, long.max_count);
        assert!(
            wa_long < 2.0 * wa_short,
            "10x the commits must not double write amplification: {wa_short:.1} -> {wa_long:.1}"
        );
        let waiting = 1 + 10_000u64.ilog(AUTO_MERGE_TIER_RATIO) as usize;
        assert!(
            max_count <= 2.max(waiting),
            "segment count reached {max_count}, over {waiting}"
        );
    }

    /// Issue #1397: a commit that publishes segments of very different
    /// sizes (a full flush plus a small remainder) adds two or more
    /// segments, while a merge of the small tier may remove only one. The
    /// repeat rule keeps up, so the count never exceeds `max_segments`;
    /// a single merge per commit lets it grow without bound.
    #[test]
    fn auto_merge_keeps_up_with_multi_segment_commits_in_simulation() {
        for batch in [&[100, 1][..], &[100, 10, 1][..]] {
            let max_count = simulate_auto_merge(10_000, batch, 100, 10).max_count;
            assert!(
                max_count <= 100,
                "commits of {batch:?}: segment count reached {max_count}"
            );
        }
    }

    /// Issue #1836: under a stream of one-segment commits, every merge is a
    /// full run of `merge_factor` segments, two commits that merge are at
    /// least `merge_factor - 1` commits apart, and the count stays within
    /// its bound after every commit. Calls that stopped as soon as the
    /// count was back at `max_segments` merged on two consecutive commits
    /// by commit 999, absorbing each new segment into a growing one.
    #[test]
    fn auto_merge_merges_full_runs_under_one_segment_commits_in_simulation() {
        let sim = simulate_auto_merge(10_000, &[1], 100, 10);
        assert!(
            sim.merging_commits.len() > 1_000,
            "sanity: {} commits merged",
            sim.merging_commits.len()
        );
        let short_runs = sim.merge_lengths.iter().filter(|&&len| len < 10).count();
        assert_eq!(short_runs, 0, "merges of fewer than 10 segments");
        let gap = sim.smallest_gap();
        assert!(gap >= Some(9), "two merging commits {gap:?} apart");
        assert_eq!(sim.first_over_bound, None, "the count exceeded its bound");
    }

    /// Issue #1836: under a `max_segments` low enough that a run of
    /// `merge_factor` does not always fit, a call that has merged still
    /// removes `merge_factor - 1` segments, so two commits that merge stay
    /// at least `merge_factor - 1` commits apart and the count within
    /// `max_segments`. Calls that stopped as soon as the count was back at
    /// `max_segments` merged on two consecutive commits by commit 199.
    #[test]
    fn auto_merge_spaces_its_merges_under_a_low_max_segments_in_simulation() {
        let sim = simulate_auto_merge(10_000, &[1], 20, 10);
        assert!(
            sim.merging_commits.len() > 1_000,
            "sanity: {} commits merged",
            sim.merging_commits.len()
        );
        let gap = sim.smallest_gap();
        assert!(gap >= Some(9), "two merging commits {gap:?} apart");
        assert!(
            sim.max_count <= 20,
            "segment count reached {}",
            sim.max_count
        );
        assert_eq!(sim.first_over_bound, None, "the count exceeded its bound");
    }

    /// The running total stops growing the candidate set before it would
    /// exceed the cap, even if more segments would otherwise fit
    /// `merge_factor`.
    #[test]
    fn auto_merge_take_stops_before_the_cumulative_total_overflows() {
        assert_eq!(auto_merge_take(&[30, 30, 30, 30], 10, 70), 2);
    }

    /// Fewer than two candidates fit under the cap: no merge.
    #[test]
    fn auto_merge_take_is_zero_below_two_candidates() {
        // Only the smallest segment fits; the second is excluded by the cap.
        assert_eq!(auto_merge_take(&[1, 1000], 10, 2), 0);
        assert_eq!(auto_merge_take(&[500, 1000], 10, 600), 0);
    }

    /// `cap == 0` disables auto-merge entirely: no segment is ever eligible.
    #[test]
    fn auto_merge_take_zero_cap_disables_merging() {
        assert_eq!(auto_merge_take(&[1, 2, 3], 10, 0), 0);
    }

    /// Regression: fewer than two segments must never reach
    /// `merge_factor.clamp(2, sizes.len())`, which panics when
    /// `sizes.len() == 1` (`Ord::clamp` requires `min <= max`).
    #[test]
    fn auto_merge_take_single_segment_does_not_panic() {
        assert_eq!(auto_merge_take(&[], 10, u64::MAX), 0);
        assert_eq!(auto_merge_take(&[100], 0, u64::MAX), 0);
    }

    #[test]
    fn test_inverted_index_writer_creation() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexWriterConfig::default();

        let writer = InvertedIndexWriter::new(storage, config).unwrap();

        assert_eq!(writer.pending_docs(), 0);
        assert_eq!(writer.stats().docs_added, 0);
    }

    #[test]
    fn test_add_document() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexWriterConfig::default();

        let mut writer = InvertedIndexWriter::new(storage, config).unwrap();
        let doc = create_test_document("Test Title", "This is test content");

        writer.add_document(doc).unwrap();

        assert_eq!(writer.pending_docs(), 1);
        assert_eq!(writer.stats().docs_added, 1);
        assert!(writer.stats().unique_terms > 0);
    }

    #[test]
    fn test_auto_flush() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexWriterConfig {
            max_buffered_docs: 2,
            ..Default::default()
        };

        let mut writer = InvertedIndexWriter::new(storage.clone(), config).unwrap();

        // Add first document
        writer
            .add_document(create_test_document("Doc 1", "Content 1"))
            .unwrap();
        assert_eq!(writer.pending_docs(), 1);

        // Add second document - should trigger flush
        writer
            .add_document(create_test_document("Doc 2", "Content 2"))
            .unwrap();
        // Flushed to a segment, but not committed: both documents are still
        // pending (Issue #1204).
        assert_eq!(writer.pending_docs(), 2);
        writer.finish_writes().unwrap();
        assert_eq!(writer.pending_docs(), 2);
        assert_eq!(writer.stats().segments_created, 1);

        // Check that files were created
        let files = storage.list_files().unwrap();
        assert!(files.iter().any(|f| f.contains("segment_000000")));
    }

    /// #557: the flush memory budget must account for a document's actual
    /// buffered size, not a flat per-document constant.
    ///
    /// `estimate_memory_usage` charged 1 KB per document plus 256 bytes per
    /// distinct term, so a document carrying thousands of BKD points — a
    /// multi-valued numeric or geo field — slipped past `max_buffer_memory`
    /// entirely. The repeated values keep the term vocabulary small and
    /// constant, so the term half of the old estimate cannot compensate:
    /// only the point/term *instances* grow, and those were uncounted.
    #[test]
    fn flush_budget_counts_multi_valued_point_data() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexWriterConfig {
            // Effectively disable the count trigger so only the memory
            // budget can fire.
            max_buffered_docs: 100_000,
            max_buffer_memory: 1024 * 1024,
            ..Default::default()
        };

        let mut writer = InvertedIndexWriter::new(storage, config).unwrap();

        // Each document carries 2000 points drawn from a 100-value
        // vocabulary: ~64 KB of real point data per document, while the
        // distinct-term count stays pinned at 100 for the whole run.
        let values: Vec<i64> = (0..2000).map(|i| i % 100).collect();
        for _ in 0..40 {
            let doc = Document::builder()
                .add_field(
                    "readings",
                    crate::data::DataValue::Int64Array(values.clone()),
                )
                .build();
            writer.add_document(doc).unwrap();
        }

        // 40 documents x ~64 KB is far past the 1 MB budget, so the writer
        // must have flushed at least once instead of buffering all of them.
        // The segments count once the writer has taken them back.
        writer.finish_writes().unwrap();
        assert!(
            writer.stats().segments_created >= 1,
            "the memory budget must fire on point-heavy documents: \
             {} docs still buffered, no segment flushed",
            writer.pending_docs()
        );
    }

    #[test]
    fn test_commit() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexWriterConfig::default();

        let mut writer = InvertedIndexWriter::new(storage.clone(), config).unwrap();

        writer
            .add_document(create_test_document("Test", "Content"))
            .unwrap();
        writer.commit().unwrap();

        assert_eq!(writer.pending_docs(), 0);

        // A standalone writer flushes data files; it registers them
        // nowhere (#1024 — index.meta is gone, and only an index-owned
        // writer publishes into segments.json).
        let files = storage.list_files().unwrap();
        assert!(
            files
                .iter()
                .any(|f| f.starts_with("segment_") && f.ends_with(".cfs")),
            "the default layout is the compound container (#554)"
        );
    }

    #[test]
    fn test_rollback() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexWriterConfig::default();

        let mut writer = InvertedIndexWriter::new(storage, config).unwrap();

        writer
            .add_document(create_test_document("Test", "Content"))
            .unwrap();
        assert_eq!(writer.pending_docs(), 1);

        writer.rollback().unwrap();
        assert_eq!(writer.pending_docs(), 0);
        // A rolled-back document is not counted as added (Issue #1204).
        assert_eq!(writer.stats().docs_added, 0);
    }

    #[test]
    fn test_multiple_field_types() {
        // Schema-less mode: fields are inferred from document
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexWriterConfig::default();

        let mut writer = InvertedIndexWriter::new(storage, config).unwrap();

        let doc = Document::builder()
            .add_text("title", "Test Document")
            .add_text("id", "doc1")
            .add_float("count", 42.0)
            .build();

        writer.add_document(doc).unwrap();
        writer.commit().unwrap();

        assert_eq!(writer.stats().docs_added, 1);
        assert!(writer.stats().unique_terms >= 3); // At least title, id, count fields
    }

    /// Whether a flushed segment — committed or not — exists on `storage`.
    fn has_flushed_segment(storage: &Arc<MemoryStorage>) -> bool {
        storage
            .list_files()
            .unwrap()
            .iter()
            .any(|f| f.starts_with("segment_"))
    }

    /// The index config's document threshold reaches the writer `writer()`
    /// builds (Issue #1200): with `max_buffered_docs: 2` the second document
    /// flushes an uncommitted segment. Were it ignored, the writer's
    /// 10,000-document default would keep both documents in memory.
    #[test]
    fn writer_honours_the_index_max_buffered_docs() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            max_buffered_docs: 2,
            ..Default::default()
        };
        let index = InvertedIndex::create(storage.clone(), config).unwrap();
        let mut writer = index.writer().unwrap();

        writer
            .add_document(create_test_document("Doc 1", "Content 1"))
            .unwrap();
        assert!(
            !has_flushed_segment(&storage),
            "one document stays buffered"
        );

        writer
            .add_document(create_test_document("Doc 2", "Content 2"))
            .unwrap();
        // The second document reaches max_buffered_docs and flushes a segment
        // before commit.
        wait_for_segments(&storage, 1);
    }

    /// Likewise for the memory threshold (Issue #1200): any document exceeds
    /// a one-byte budget, so the first one flushes. Ignored, the writer's
    /// 64 MiB default would keep it in memory.
    #[test]
    fn writer_honours_the_index_max_buffer_memory() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            max_buffer_memory: 1,
            ..Default::default()
        };
        let index = InvertedIndex::create(storage.clone(), config).unwrap();
        let mut writer = index.writer().unwrap();

        writer
            .add_document(create_test_document("Doc 1", "Content 1"))
            .unwrap();
        // A document over max_buffer_memory flushes a segment before commit.
        wait_for_segments(&storage, 1);
    }

    /// The index-level flush thresholds default to the writer's own values
    /// (Issue #1200), so wiring them changed nothing for a config that does
    /// not set them.
    #[test]
    fn index_flush_threshold_defaults_match_the_writer() {
        let index = InvertedIndexConfig::default();
        let writer = InvertedIndexWriterConfig::default();
        assert_eq!(index.max_buffered_docs, writer.max_buffered_docs);
        assert_eq!(index.max_buffer_memory, writer.max_buffer_memory);
    }

    /// Commit three documents whose `body` holds "shared" into an index built
    /// from `config` (one segment), and return the index's query reader.
    fn committed_reader(config: InvertedIndexConfig) -> Arc<dyn LexicalIndexReader> {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, config).unwrap();
        let mut writer = index.writer().unwrap();
        for i in 0..3 {
            writer
                .add_document(create_test_document(&format!("Doc {i}"), "shared term"))
                .unwrap();
        }
        writer.commit().unwrap();
        index.reader().unwrap()
    }

    /// `max_cache_memory` on the index config reaches the reader `reader()`
    /// builds (Issue #1200), whose caches share it (Issue #2105): 1/8 for the
    /// term statistics, and the rest for the posting lists. Ignored, the
    /// reader's 512 MiB default applies.
    #[test]
    fn reader_honours_the_index_max_cache_memory() {
        let reader = committed_reader(InvertedIndexConfig {
            max_cache_memory: 4096,
            ..Default::default()
        });
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        assert_eq!(inverted.cache_stats().memory_limit, 512);
        let segment = inverted.segment_readers()[0].read().unwrap();
        assert_eq!(segment.posting_cache_stats().memory_limit, 3584);
    }

    /// `reader()` reserves none of `max_cache_memory` (Issue #1431): with a
    /// `usize::MAX` budget, whose term-info table could never be allocated
    /// up front, the reader still builds, and a repeated term lookup is
    /// served from the term-info cache.
    #[test]
    fn reader_does_not_reserve_the_index_max_cache_memory() {
        let reader = committed_reader(InvertedIndexConfig {
            max_cache_memory: usize::MAX,
            ..Default::default()
        });
        for _ in 0..2 {
            let info = reader.term_info("body", "shared").unwrap().unwrap();
            assert_eq!(info.doc_freq, 3);
        }
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        assert_eq!(inverted.cache_stats().hits, 1);
    }

    /// `enable_posting_cache: false` on the index config reaches the reader
    /// (Issue #1200): a repeated lookup decodes again and never consults the
    /// cache, and the term statistics get the whole budget (Issue #2105).
    /// Ignored, the default-on cache records a miss and then a hit.
    #[test]
    fn reader_honours_the_index_enable_posting_cache() {
        let reader = committed_reader(InvertedIndexConfig {
            enable_posting_cache: false,
            max_cache_memory: 4096,
            ..Default::default()
        });
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        assert_eq!(inverted.cache_stats().memory_limit, 4096);
        let segment = inverted.segment_readers()[0].read().unwrap();

        for _ in 0..2 {
            // A non-empty result rules out a term that simply does not exist
            // (which would leave the counters at zero with the cache on).
            let mut postings = segment
                .postings("body", "shared")
                .unwrap()
                .expect("the term is indexed");
            let mut docs = 0;
            while postings.next().unwrap() {
                docs += 1;
            }
            assert_eq!(docs, 3);
        }

        let stats = segment.posting_cache_stats();
        assert_eq!(
            (stats.hits, stats.misses),
            (0, 0),
            "a disabled posting cache is never consulted"
        );
    }

    /// `pending_docs()` counts documents an automatic flush has written to a
    /// segment no commit has published yet (Issue #1204). It used to count
    /// only the buffer, so the store / engine stats built on it dropped the
    /// flushed documents until the commit.
    #[test]
    fn pending_docs_counts_flushed_unpublished_documents() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            max_buffered_docs: 2,
            ..Default::default()
        };
        let index = InvertedIndex::create(storage.clone(), config).unwrap();
        let mut writer = index.writer().unwrap();

        for i in 0..3 {
            writer
                .add_document(create_test_document(&format!("Doc {i}"), "Content"))
                .unwrap();
        }
        wait_for_segments(&storage, 1);
        assert_eq!(
            writer.pending_docs(),
            3,
            "flushed + buffered, all uncommitted"
        );

        writer.commit().unwrap();
        assert_eq!(
            writer.pending_docs(),
            0,
            "a commit publishes every pending document"
        );
    }

    /// Wait until `n` segments are on `storage`: a flush writes one on a
    /// thread of its own (Issue #2057).
    fn wait_for_segments(storage: &Arc<MemoryStorage>, n: usize) {
        let started = std::time::Instant::now();
        while flushed_segment_ids(storage).len() < n {
            assert!(started.elapsed().as_secs() < 30, "no {n} segments");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Stems (`segment_NNNNNN`) of every flushed segment on `storage`.
    fn flushed_segment_ids(storage: &Arc<MemoryStorage>) -> Vec<String> {
        let mut ids: Vec<String> = storage
            .list_files()
            .unwrap()
            .iter()
            .filter(|f| f.starts_with("segment_"))
            .map(|f| f.split('.').next().unwrap().to_string())
            .collect();
        ids.sort();
        ids.dedup();
        ids
    }

    /// An index whose writer flushes after every second document.
    fn index_flushing_every_two_docs() -> (Arc<MemoryStorage>, InvertedIndex) {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            max_buffered_docs: 2,
            ..Default::default()
        };
        let index = InvertedIndex::create(storage.clone(), config).unwrap();
        (storage, index)
    }

    /// `rollback()` discards a segment an automatic flush wrote but no commit
    /// published (Issue #1204): its files are deleted, the following commit
    /// publishes and counts nothing, and the writer keeps working. It used to
    /// clear only the buffer, so that commit published the flushed documents.
    #[test]
    fn rollback_discards_auto_flushed_segments() {
        let (storage, index) = index_flushing_every_two_docs();
        let mut writer = index.writer().unwrap();
        for i in 0..3 {
            writer
                .add_document(create_test_document(&format!("Doc {i}"), "Content"))
                .unwrap();
        }
        wait_for_segments(&storage, 1);

        writer.rollback().unwrap();
        assert!(
            !has_flushed_segment(&storage),
            "the discarded segment's files are deleted"
        );
        assert_eq!(writer.pending_docs(), 0);

        writer.commit().unwrap();
        assert_eq!(index.stats().unwrap().doc_count, 0);
        assert_eq!(index.reader().unwrap().doc_count(), 0);

        // The writer stays usable.
        writer
            .add_document(create_test_document("Kept", "Content"))
            .unwrap();
        writer.commit().unwrap();
        assert_eq!(index.stats().unwrap().doc_count, 1);
        assert_eq!(index.reader().unwrap().doc_count(), 1);
    }

    /// A rolled-back batch is not counted by the next commit (Issue #1204),
    /// even when nothing was flushed: `rollback()` left the writer's
    /// `docs_added` delta in place, so the commit added the discarded
    /// documents to the index's `doc_count`.
    #[test]
    fn rollback_does_not_inflate_doc_count() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        for i in 0..2 {
            writer
                .add_document(create_test_document(&format!("Doc {i}"), "Content"))
                .unwrap();
        }
        writer.rollback().unwrap();

        writer
            .add_document(create_test_document("Kept", "Content"))
            .unwrap();
        writer.commit().unwrap();

        assert_eq!(index.stats().unwrap().doc_count, 1);
        assert_eq!(index.reader().unwrap().doc_count(), 1);
    }

    /// Deletions recorded against a discarded segment are discarded with it
    /// (Issue #1204): upserting a document that sits in the flushed segment
    /// deletes it there, and after the rollback the commit neither writes
    /// that segment's `.delmap` nor counts the deletion.
    #[test]
    fn rollback_forgets_deletions_against_discarded_segments() {
        let (storage, index) = index_flushing_every_two_docs();
        let mut writer = index.writer().unwrap();
        for i in 0..2 {
            writer
                .add_document(create_test_document(&format!("Doc {i}"), "Content"))
                .unwrap();
        }
        wait_for_segments(&storage, 1);
        let flushed = flushed_segment_ids(&storage);
        assert_eq!(flushed.len(), 1, "both documents flushed into one segment");

        // Supersede doc 0, whose copy is in the flushed segment.
        writer
            .upsert_document(0, create_test_document("Doc 0 v2", "Content"))
            .unwrap();

        writer.rollback().unwrap();
        writer.commit().unwrap();

        assert!(!storage.file_exists(&format!("{}.delmap", flushed[0])));
        let stats = index.stats().unwrap();
        assert_eq!((stats.doc_count, stats.deleted_count), (0, 0));
    }

    /// A commit whose manifest rename landed but whose directory sync failed
    /// leaves a `segments.json` on storage that already lists the flushed
    /// segment, while the in-memory manifest never took it. `rollback()` must
    /// rewrite that manifest before deleting the segment's files, or it would
    /// point at missing files after a restart (Issue #1204). The state is
    /// reproduced by saving such a manifest directly.
    #[test]
    fn rollback_rewrites_a_manifest_that_already_lists_the_discarded_segment() {
        let (storage, index) = index_flushing_every_two_docs();
        let mut writer = index.writer().unwrap();
        for i in 0..2 {
            writer
                .add_document(create_test_document(&format!("Doc {i}"), "Content"))
                .unwrap();
        }
        wait_for_segments(&storage, 1);
        let flushed = flushed_segment_ids(&storage);
        assert_eq!(flushed.len(), 1);

        let landed = vec![SegmentInfo {
            segment_id: flushed[0].clone(),
            doc_count: 2,
            min_doc_id: 0,
            max_doc_id: 1,
            generation: segment_manifest::stem_ordinal(&flushed[0]).unwrap(),
            has_deletions: false,
            deleted_count: None,
            shard_id: 0,
        }];
        segment_manifest::save(
            storage.as_ref(),
            &landed,
            &segment_manifest::FieldRecords::new(),
        )
        .unwrap();

        writer.rollback().unwrap();

        let on_storage = manifest_on(storage.as_ref());
        assert!(
            on_storage.iter().all(|s| s.segment_id != flushed[0]),
            "the manifest on storage must not list the discarded segment: {on_storage:?}"
        );
        assert!(!has_flushed_segment(&storage));
    }

    // ---- Deletions check segment membership, Issue #1210 ------------------

    /// Whether `segment_id`'s persisted deletion bitmap marks `doc_id`.
    fn marks_deleted(storage: &Arc<MemoryStorage>, segment_id: &str, doc_id: u64) -> bool {
        let name = format!("{segment_id}.delmap");
        if !storage.file_exists(&name) {
            return false;
        }
        let mut reader =
            crate::storage::structured::StructReader::new(storage.open_input(&name).unwrap())
                .unwrap();
        crate::maintenance::deletion::DeletionBitmap::read_from_storage(&mut reader)
            .unwrap()
            .is_deleted(doc_id)
    }

    /// The committed segments, in manifest order.
    fn committed_segments(index: &InvertedIndex) -> Vec<SegmentInfo> {
        index.segment_manifest.read().segments.clone()
    }

    /// The committed segment holding exactly `ids`.
    fn segment_holding(index: &InvertedIndex, ids: &[u64]) -> SegmentInfo {
        committed_segments(index)
            .into_iter()
            .find(|s| {
                s.doc_count == ids.len() as u64
                    && s.min_doc_id == ids[0]
                    && s.max_doc_id == *ids.last().unwrap()
            })
            .unwrap_or_else(|| panic!("no committed segment holds {ids:?}"))
    }

    fn doc_with_body(body: &str) -> Document {
        create_test_document("t", body)
    }

    /// A merge of non-adjacent segments spans the one it left out, and a
    /// deletion of a document in that one must not also mark the merged
    /// segment: the merged range covers the id, but the segment does not
    /// hold it. Before the membership check the delete set a bit in both
    /// and counted twice.
    #[test]
    fn deleting_across_a_non_adjacent_merge_marks_only_the_holder() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            max_segments: 2,
            merge_factor: 2,
            ..Default::default()
        };
        let index = InvertedIndex::create(storage.clone(), config).unwrap();
        let mut writer = index.writer().unwrap();
        // A {0,1,2} and C {6,7,8} are small; B {3,4,5} is large, so the
        // smallest-first auto-merge picks A and C around it.
        for (body, count) in [("a", 3), (&"large body ".repeat(400)[..], 3), ("c", 3)] {
            for _ in 0..count {
                writer.add_document(doc_with_body(body)).unwrap();
            }
            writer.commit().unwrap();
        }
        drop(writer);
        index.maybe_merge().unwrap();
        let merged = segment_holding(&index, &[0, 1, 2, 6, 7, 8]);
        assert_eq!((merged.min_doc_id, merged.max_doc_id), (0, 8), "spans B");
        let b = segment_holding(&index, &[3, 4, 5]);

        let mut writer = index.writer().unwrap();
        writer.delete_document(4).unwrap();
        writer.commit().unwrap();

        assert!(marks_deleted(&storage, &b.segment_id, 4));
        assert!(!marks_deleted(&storage, &merged.segment_id, 4));
        assert_eq!(index.stats().unwrap().deleted_count, 1);
    }

    /// A caller-chosen id inside another segment's range is not that
    /// segment's document: upserting it deletes nothing there.
    #[test]
    fn upserting_an_id_inside_another_segments_range_marks_nothing() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage.clone(), InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        writer.upsert_document(1, doc_with_body("one")).unwrap();
        writer.upsert_document(10, doc_with_body("ten")).unwrap();
        writer.commit().unwrap();
        let s = segment_holding(&index, &[1, 10]);

        let mut writer = index.writer().unwrap();
        writer.upsert_document(5, doc_with_body("five")).unwrap();
        writer.commit().unwrap();

        assert!(!marks_deleted(&storage, &s.segment_id, 5));
        assert_eq!(index.stats().unwrap().deleted_count, 0);
    }

    /// Ids can reach the writer out of order (concurrent puts): a flushed
    /// segment {9, 11} covers 10 without holding it, so buffering 10 and
    /// later deleting it must mark only the segment that holds 10.
    #[test]
    fn out_of_order_ids_across_a_flush_mark_only_the_holder() {
        let (storage, index) = index_flushing_every_two_docs();
        let mut writer = index.writer().unwrap();
        writer.upsert_document(9, doc_with_body("nine")).unwrap();
        writer.upsert_document(11, doc_with_body("eleven")).unwrap(); // flushes {9, 11}
        writer.upsert_document(10, doc_with_body("ten")).unwrap();
        writer.commit().unwrap();
        let s = segment_holding(&index, &[9, 11]);
        assert_eq!(
            index.stats().unwrap().deleted_count,
            0,
            "10 superseded nothing"
        );

        let mut writer = index.writer().unwrap();
        writer.delete_document(10).unwrap();
        writer.commit().unwrap();

        assert!(!marks_deleted(&storage, &s.segment_id, 10));
        assert_eq!(index.stats().unwrap().deleted_count, 1);
    }

    /// A merge whose every source document was deleted publishes an empty
    /// segment with range (0, 0); it holds no document 0 to delete.
    #[test]
    fn an_empty_merged_segment_holds_nothing() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage.clone(), InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        for _ in 0..2 {
            for _ in 0..2 {
                writer.add_document(doc_with_body("x")).unwrap();
            }
            writer.commit().unwrap();
        }
        for id in 0..4 {
            writer.delete_document(id).unwrap();
        }
        writer.commit().unwrap();
        drop(writer);
        index.optimize().unwrap();
        let empty = committed_segments(&index)
            .into_iter()
            .find(|s| s.doc_count == 0)
            .expect("the fully deleted merge publishes an empty segment");
        let deleted_before = index.stats().unwrap().deleted_count;

        let mut writer = index.writer().unwrap();
        writer.delete_document(0).unwrap();
        writer.commit().unwrap();

        assert!(!marks_deleted(&storage, &empty.segment_id, 0));
        assert_eq!(index.stats().unwrap().deleted_count, deleted_before);
    }

    /// A committed segment written before `.ids` existed still answers from
    /// its `.norms` slot map.
    #[test]
    fn a_segment_without_ids_falls_back_to_its_norms() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            use_compound: false,
            ..Default::default()
        };
        let index = InvertedIndex::create(storage.clone(), config).unwrap();
        let mut writer = index.writer().unwrap();
        writer.upsert_document(1, doc_with_body("one")).unwrap();
        writer.upsert_document(10, doc_with_body("ten")).unwrap();
        writer.commit().unwrap();
        let s = segment_holding(&index, &[1, 10]);
        storage
            .delete_file(&format!("{}.ids", s.segment_id))
            .unwrap();

        let mut writer = index.writer().unwrap();
        writer.upsert_document(5, doc_with_body("five")).unwrap();
        writer.commit().unwrap();

        assert!(!marks_deleted(&storage, &s.segment_id, 5));
    }

    /// A doc-id set that disagrees with the segment's recorded count is not
    /// trusted: deletions fall back to the id range, so a real copy is still
    /// deleted instead of being skipped (and left as a duplicate).
    #[test]
    fn an_inconsistent_doc_id_set_falls_back_to_the_range() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            use_compound: false,
            ..Default::default()
        };
        let index = InvertedIndex::create(storage.clone(), config).unwrap();
        let mut writer = index.writer().unwrap();
        writer.upsert_document(1, doc_with_body("one")).unwrap();
        writer.upsert_document(10, doc_with_body("ten")).unwrap();
        writer.commit().unwrap();
        let s = segment_holding(&index, &[1, 10]);
        // A valid part that lists only one of the two documents.
        crate::lexical::index::structures::doc_id_set::write_doc_id_set(
            storage
                .create_output(&format!("{}.ids", s.segment_id))
                .unwrap(),
            &[1],
        )
        .unwrap();

        let mut writer = index.writer().unwrap();
        writer.delete_document(10).unwrap();
        writer.commit().unwrap();

        assert!(
            marks_deleted(&storage, &s.segment_id, 10),
            "the untrusted set must not make the deletion skip doc 10"
        );
    }

    // ---- Per-segment deletion counts in the manifest, Issue #1212 --------

    fn manifest_entry(index: &InvertedIndex, ids: &[u64]) -> SegmentInfo {
        segment_holding(index, ids)
    }

    /// A commit records each touched segment's deletion count in the
    /// manifest, counted from its bitmap: a repeated upsert of one id sets
    /// one bit, so it counts once (the writer's delta counted it twice).
    #[test]
    fn a_commit_records_each_segments_deletion_count() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        for i in 0..4 {
            writer
                .add_document(doc_with_body(&format!("doc {i}")))
                .unwrap();
        }
        writer.commit().unwrap();
        assert_eq!(manifest_entry(&index, &[0, 1, 2, 3]).deleted_count, Some(0));

        let mut writer = index.writer().unwrap();
        writer.delete_document(1).unwrap();
        writer.upsert_document(2, doc_with_body("v2")).unwrap();
        writer.upsert_document(2, doc_with_body("v3")).unwrap();
        writer.commit().unwrap();

        let entry = manifest_entry(&index, &[0, 1, 2, 3]);
        assert!(entry.has_deletions);
        assert_eq!(entry.deleted_count, Some(2), "docs 1 and 2, each once");
    }

    /// A segment flushed and deleted from within one commit enters the
    /// manifest with its deletion count already recorded.
    #[test]
    fn a_segment_deleted_from_before_publication_records_its_count() {
        let (_storage, index) = index_flushing_every_two_docs();
        let mut writer = index.writer().unwrap();
        for i in 0..2 {
            writer
                .add_document(doc_with_body(&format!("doc {i}")))
                .unwrap();
        }
        writer.upsert_document(0, doc_with_body("v2")).unwrap();
        writer.commit().unwrap();

        assert_eq!(manifest_entry(&index, &[0, 1]).deleted_count, Some(1));
    }

    /// A merge drops deleted documents, so its output records no deletions.
    #[test]
    fn a_merged_segment_records_no_deletions() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        for _ in 0..2 {
            for _ in 0..2 {
                writer.add_document(doc_with_body("x")).unwrap();
            }
            writer.commit().unwrap();
        }
        writer.delete_document(0).unwrap();
        writer.commit().unwrap();
        drop(writer);
        index.optimize().unwrap();

        let merged = manifest_entry(&index, &[1, 2, 3]);
        assert_eq!(
            (merged.has_deletions, merged.deleted_count),
            (false, Some(0))
        );
    }

    /// The index's counts are summed from the manifest (Issue #1212): a
    /// repeated upsert of one id deletes its committed copy once, so it is
    /// counted once — in the stats and in `metadata.json`. The running delta
    /// counted it twice, leaving 0 live.
    #[test]
    fn stats_count_a_reupserted_document_once() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage.clone(), InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        writer.upsert_document(0, doc_with_body("v1")).unwrap();
        writer.commit().unwrap();
        let mut writer = index.writer().unwrap();
        writer.upsert_document(0, doc_with_body("v2")).unwrap();
        writer.upsert_document(0, doc_with_body("v3")).unwrap();
        writer.commit().unwrap();

        let stats = index.stats().unwrap();
        assert_eq!(stats.deleted_count, 1);
        assert_eq!(stats.doc_count - stats.deleted_count, 1, "one live copy");
        let on_disk = InvertedIndex::read_metadata(storage.as_ref()).unwrap();
        assert_eq!(
            (on_disk.doc_count, on_disk.deleted_count),
            (stats.doc_count, stats.deleted_count),
            "the commit persists the derived counts"
        );
    }

    /// Stats come from the manifest, not from `metadata.json`'s counters, so
    /// counters left wrong on disk — by a crash between the manifest save and
    /// the metadata write, or by an older build — cannot skew them.
    #[test]
    fn stats_ignore_the_metadata_counters_on_disk() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage.clone(), InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        for i in 0..3 {
            writer
                .add_document(doc_with_body(&format!("doc {i}")))
                .unwrap();
        }
        writer.commit().unwrap();
        let mut writer = index.writer().unwrap();
        writer.delete_document(1).unwrap();
        writer.commit().unwrap();
        drop(writer);
        let mut wrong = index.metadata.read().clone();
        wrong.doc_count = 999;
        wrong.deleted_count = 0;
        crate::storage::manifest::save_checksummed_json(
            storage.as_ref(),
            "metadata.json",
            None,
            &wrong,
        )
        .unwrap();
        drop(index);

        let reopened = InvertedIndex::open(storage, InvertedIndexConfig::default()).unwrap();
        let stats = reopened.stats().unwrap();
        assert_eq!((stats.doc_count, stats.deleted_count), (3, 1));
    }

    /// A merge drops deleted documents, and the counts follow — in the stats
    /// and in `metadata.json`. Both used to keep the running totals.
    #[test]
    fn counts_after_optimize_drop_the_merged_away_deletions() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage.clone(), InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        for _ in 0..2 {
            for _ in 0..2 {
                writer.add_document(doc_with_body("x")).unwrap();
            }
            writer.commit().unwrap();
        }
        writer.delete_document(0).unwrap();
        writer.commit().unwrap();
        drop(writer);
        assert_eq!(index.stats().unwrap().deleted_count, 1);

        index.optimize().unwrap();

        let stats = index.stats().unwrap();
        assert_eq!((stats.doc_count, stats.deleted_count), (3, 0));
        let on_disk = InvertedIndex::read_metadata(storage.as_ref()).unwrap();
        assert_eq!((on_disk.doc_count, on_disk.deleted_count), (3, 0));
    }

    /// A manifest written by an older build records no per-segment deletion
    /// counts; open recounts them from the segments' bitmaps (read-only),
    /// and the next manifest write persists them.
    #[test]
    fn open_recounts_deletions_an_older_manifest_did_not_record() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage.clone(), InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        for i in 0..4 {
            writer
                .add_document(doc_with_body(&format!("doc {i}")))
                .unwrap();
        }
        writer.commit().unwrap();
        let mut writer = index.writer().unwrap();
        writer.delete_document(1).unwrap();
        writer.delete_document(2).unwrap();
        writer.commit().unwrap();
        drop(writer);
        let unrecorded: Vec<SegmentInfo> = committed_segments(&index)
            .into_iter()
            .map(|s| SegmentInfo {
                deleted_count: None,
                ..s
            })
            .collect();
        segment_manifest::save(
            storage.as_ref(),
            &unrecorded,
            &segment_manifest::FieldRecords::new(),
        )
        .unwrap();
        drop(index);

        let reopened =
            InvertedIndex::open(storage.clone(), InvertedIndexConfig::default()).unwrap();
        assert_eq!(reopened.stats().unwrap().deleted_count, 2);

        let mut writer = reopened.writer().unwrap();
        writer.add_document(doc_with_body("more")).unwrap();
        writer.commit().unwrap();
        let on_disk = manifest_on(storage.as_ref());
        let first = on_disk.iter().find(|s| s.min_doc_id == 0).unwrap();
        assert_eq!(first.deleted_count, Some(2), "persisted by the next write");
    }

    // ---- One manifest save per commit, Issue #1809 ---------------------

    /// The segment manifest on `storage`.
    fn manifest_on(storage: &dyn Storage) -> Vec<SegmentInfo> {
        segment_manifest::load(storage).unwrap().unwrap().segments
    }

    /// An index over `storage` whose writer flushes after every second
    /// document.
    fn index_over_flushing_every_two_docs(storage: Arc<dyn Storage>) -> InvertedIndex {
        let config = InvertedIndexConfig {
            max_buffered_docs: 2,
            ..Default::default()
        };
        InvertedIndex::create(storage, config).unwrap()
    }

    /// Issue #1809: a commit that both deletes and adds publishes the
    /// deletion flag and the new segment in one manifest save. When the sync
    /// after that save's rename fails, storage already holds both, while
    /// memory took neither, and the retained writer's retry publishes them
    /// once. While the flags had a save of their own, the failure left
    /// storage with the flag but without the new segment.
    #[test]
    fn a_commit_whose_manifest_sync_fails_has_published_its_deletions_and_segments_together() {
        use crate::storage::manifest::test_support::FailSyncAfterRename;
        use std::sync::atomic::Ordering;

        let inner: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let failing = Arc::new(FailSyncAfterRename::new(inner.clone(), "segments.json"));
        let index = InvertedIndex::create(failing.clone(), InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        for i in 0..3 {
            writer
                .add_document(doc_with_body(&format!("doc {i}")))
                .unwrap();
        }
        writer.commit().unwrap();

        let mut writer = index.writer().unwrap();
        writer.delete_document(1).unwrap();
        writer.add_document(doc_with_body("doc 3")).unwrap();
        failing.armed.store(true, Ordering::SeqCst);
        let failed = writer.commit();
        failing.armed.store(false, Ordering::SeqCst);
        assert!(failed.is_err(), "the injected sync failure must surface");
        assert_eq!(failing.failures.load(Ordering::SeqCst), 1);

        let on_storage = manifest_on(inner.as_ref());
        assert_eq!(
            on_storage.len(),
            2,
            "the save that published the flag also published the new segment: {on_storage:?}"
        );
        let first = on_storage.iter().find(|s| s.min_doc_id == 0).unwrap();
        assert!(first.has_deletions, "{first:?}");
        assert_eq!(first.deleted_count, Some(1), "{first:?}");
        let stats = index.stats().unwrap();
        assert_eq!(
            (stats.doc_count, stats.deleted_count),
            (3, 0),
            "memory takes nothing from a failed save"
        );

        writer.commit().unwrap();
        let on_storage = manifest_on(inner.as_ref());
        let mut ids: Vec<&str> = on_storage.iter().map(|s| s.segment_id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 2, "the retry adds no duplicate: {on_storage:?}");
        let first = on_storage.iter().find(|s| s.min_doc_id == 0).unwrap();
        assert_eq!(first.deleted_count, Some(1), "{first:?}");
        let stats = index.stats().unwrap();
        assert_eq!((stats.doc_count, stats.deleted_count), (4, 1));
    }

    /// Issue #1809: after a commit whose manifest save failed, a rollback
    /// discards the segment the commit would have published, and the next
    /// commit still records the deletion in a committed segment.
    ///
    /// The one save of the commit carries both, so memory takes neither
    /// when it fails, and the rollback rewrites the manifest without the
    /// flag; the flag is kept queued and the next commit records it.
    #[test]
    fn rollback_after_a_failed_commit_keeps_the_committed_segments_deletions() {
        use crate::storage::manifest::test_support::FailSyncAfterRename;
        use std::sync::atomic::Ordering;

        let memory = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let inner: Arc<dyn Storage> = memory.clone();
        let failing = Arc::new(FailSyncAfterRename::new(inner.clone(), "segments.json"));
        let index = index_over_flushing_every_two_docs(failing.clone());
        let mut writer = index.writer().unwrap();
        for i in 0..2 {
            writer
                .add_document(doc_with_body(&format!("doc {i}")))
                .unwrap();
        }
        writer.commit().unwrap();
        let committed = flushed_segment_ids(&memory);
        assert_eq!(committed.len(), 1, "docs 0 and 1 are one committed segment");

        let mut writer = index.writer().unwrap();
        writer.delete_document(0).unwrap();
        for i in 2..4 {
            writer
                .add_document(doc_with_body(&format!("doc {i}")))
                .unwrap();
        }
        // Docs 2 and 3 flushed, not yet published.
        wait_for_segments(&memory, 2);

        failing.fail_rename.store(true, Ordering::SeqCst);
        failing.armed.store(true, Ordering::SeqCst);
        let failed = writer.commit();
        failing.armed.store(false, Ordering::SeqCst);
        failing.fail_rename.store(false, Ordering::SeqCst);
        assert!(failed.is_err(), "the injected rename failure must surface");
        assert_eq!(failing.failures.load(Ordering::SeqCst), 1);

        writer.rollback().unwrap();
        writer.commit().unwrap();

        assert_eq!(
            flushed_segment_ids(&memory),
            committed,
            "the discarded segment's files are deleted"
        );
        let on_storage = manifest_on(inner.as_ref());
        assert_eq!(on_storage.len(), 1, "{on_storage:?}");
        assert!(on_storage[0].has_deletions, "{on_storage:?}");
        assert_eq!(on_storage[0].deleted_count, Some(1), "{on_storage:?}");
        let stats = index.stats().unwrap();
        assert_eq!((stats.doc_count, stats.deleted_count), (2, 1));
    }

    /// `flush_deletions` called on its own records the flags of the
    /// committed segments in the manifest, and publishes no segment: a
    /// segment flushed since the last commit takes its flag in memory and
    /// carries it into the manifest when the commit publishes it (Issue
    /// #1809 kept this, while the commit records its flags in its own save).
    #[test]
    fn flush_deletions_alone_records_the_flags_without_publishing() {
        let (storage, index) = index_flushing_every_two_docs();
        let mut writer = index.writer().unwrap();
        for i in 0..2 {
            writer
                .add_document(doc_with_body(&format!("doc {i}")))
                .unwrap();
        }
        writer.commit().unwrap();

        let mut writer = index.writer().unwrap();
        for i in 2..4 {
            writer
                .add_document(doc_with_body(&format!("doc {i}")))
                .unwrap();
        }
        writer.delete_document(0).unwrap();
        writer.delete_document(2).unwrap();

        writer.flush_deletions().unwrap();
        let on_storage = manifest_on(storage.as_ref());
        assert_eq!(on_storage.len(), 1, "nothing is published: {on_storage:?}");
        assert!(on_storage[0].has_deletions, "{on_storage:?}");
        assert_eq!(on_storage[0].deleted_count, Some(1), "{on_storage:?}");

        writer.commit().unwrap();
        let on_storage = manifest_on(storage.as_ref());
        assert_eq!(on_storage.len(), 2, "{on_storage:?}");
        let flushed = on_storage.iter().find(|s| s.min_doc_id == 2).unwrap();
        assert!(flushed.has_deletions, "{flushed:?}");
        assert_eq!(flushed.deleted_count, Some(1), "{flushed:?}");
        let stats = index.stats().unwrap();
        assert_eq!((stats.doc_count, stats.deleted_count), (4, 2));
    }

    // ---- Segment readers kept across the readers `reader()` builds,
    // ---- Issue #1423 ---------------------------------------------------

    use segment_reader_cache::SharedSegmentReader;

    /// The segment readers of `reader`, one `InvertedIndex::reader` built.
    fn segment_readers_of(reader: &Arc<dyn LexicalIndexReader>) -> Vec<SharedSegmentReader> {
        reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap()
            .segment_readers()
            .to_vec()
    }

    /// The live documents `segment` reads for `body:term`.
    fn body_matches(segment: &SharedSegmentReader, term: &str) -> Vec<u64> {
        let segment = segment.read().unwrap();
        let mut postings = segment
            .postings("body", term)
            .unwrap()
            .expect("the term is indexed");
        let mut doc_ids = Vec::new();
        while postings.next().unwrap() {
            doc_ids.push(postings.doc_id());
        }
        doc_ids
    }

    /// An index holding one segment per body in `bodies`, and its writer.
    fn index_with_segments(bodies: &[&str]) -> (InvertedIndex, Box<dyn LexicalIndexWriter>) {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        for body in bodies {
            writer.add_document(doc_with_body(body)).unwrap();
            writer.commit().unwrap();
        }
        (index, writer)
    }

    /// A segment a commit left unchanged keeps its reader in the next reader
    /// `reader()` builds: its term dictionary is not read again, and its
    /// posting cache stays warm.
    #[test]
    fn reader_keeps_the_segment_readers_a_commit_left_unchanged() {
        let (index, mut writer) = index_with_segments(&["alpha"]);
        let first = segment_readers_of(&index.reader().unwrap());
        let dictionary = first[0].read().unwrap().term_dictionary().unwrap().unwrap();
        let alpha = body_matches(&first[0], "alpha");
        assert_eq!(alpha.len(), 1);

        writer.add_document(doc_with_body("beta")).unwrap();
        writer.commit().unwrap();
        let second = segment_readers_of(&index.reader().unwrap());

        assert_eq!(second.len(), 2);
        assert!(Arc::ptr_eq(&first[0], &second[0]));
        let again = second[0]
            .read()
            .unwrap()
            .term_dictionary()
            .unwrap()
            .unwrap();
        assert!(Arc::ptr_eq(&dictionary, &again));
        assert_eq!(body_matches(&second[0], "alpha"), alpha);
        let stats = second[0].read().unwrap().posting_cache_stats();
        assert_eq!((stats.hits, stats.misses), (1, 1));
    }

    /// The part of the budget each posting cache of `reader` has.
    fn posting_limits(reader: &Arc<dyn LexicalIndexReader>) -> Vec<usize> {
        segment_readers_of(reader)
            .iter()
            .map(|segment| segment.read().unwrap().posting_cache_stats().memory_limit)
            .collect()
    }

    /// Every reader splits the budget among the segments there are then, by
    /// their number and their documents, whether a segment's reader is new,
    /// kept, or new over the same core. A segment that stays keeps the lists
    /// that fit in its part, also when a reader built before is still in use
    /// (Issue #2105).
    #[test]
    fn each_reader_splits_the_cache_budget_anew() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            max_cache_memory: 64_000,
            ..Default::default()
        };
        let index = InvertedIndex::create(storage, config).unwrap();
        let mut writer = index.writer().unwrap();
        let add = |writer: &mut Box<dyn LexicalIndexWriter>, docs: usize| {
            let ids: Vec<u64> = (0..docs)
                .map(|_| writer.add_document(doc_with_body("alpha")).unwrap())
                .collect();
            writer.commit().unwrap();
            ids
        };

        let ids = add(&mut writer, 3);
        let first = index.reader().unwrap();
        assert_eq!(posting_limits(&first), [56_000]);
        let kept = segment_readers_of(&first)[0].clone();
        assert_eq!(body_matches(&kept, "alpha"), ids);

        // 14,000 for being one of two, and 28,000 by 3 and by 1 of 4 documents.
        add(&mut writer, 1);
        let second = index.reader().unwrap();
        assert_eq!(posting_limits(&second), [35_000, 21_000]);
        assert_eq!(posting_limits(&first), [35_000], "the same segment reader");
        assert_eq!(body_matches(&kept, "alpha"), ids);
        let stats = kept.read().unwrap().posting_cache_stats();
        assert_eq!((stats.hits, stats.misses), (1, 1));

        // A reader that shares no segment readers splits its budget as well.
        let own = InvertedIndexReader::new(
            index.load_segments().unwrap(),
            index.storage.clone(),
            InvertedIndexReaderConfig {
                max_cache_memory: 640,
                ..Default::default()
            },
        );
        let own: Arc<dyn LexicalIndexReader> = Arc::new(own.unwrap());
        assert_eq!(posting_limits(&own), [350, 210]);

        // A deletion gives the segment a new reader, and changes no part: the
        // lists on storage still hold the document.
        writer.delete_document(ids[0]).unwrap();
        writer.commit().unwrap();
        let third = index.reader().unwrap();
        assert!(!Arc::ptr_eq(&segment_readers_of(&third)[0], &kept));
        assert_eq!(posting_limits(&third), [35_000, 21_000]);

        drop(writer);
        index.optimize().unwrap();
        assert_eq!(posting_limits(&index.reader().unwrap()), [56_000]);
    }

    /// A commit that only adds a deletion to a segment gives the next reader
    /// a new reader of it over the same core: the new one leaves the deleted
    /// document out, while the reader built before still has it, as its
    /// snapshot did.
    #[test]
    fn a_deletion_commit_gives_a_new_segment_reader_over_the_same_core() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        let ids: Vec<u64> = (0..5)
            .map(|_| writer.add_document(doc_with_body("shared")).unwrap())
            .collect();
        writer.commit().unwrap();
        let before = segment_readers_of(&index.reader().unwrap());
        assert_eq!(body_matches(&before[0], "shared"), ids);

        writer.delete_document(ids[2]).unwrap();
        writer.commit().unwrap();
        let after = segment_readers_of(&index.reader().unwrap());

        assert!(!Arc::ptr_eq(&before[0], &after[0]));
        assert!(Arc::ptr_eq(
            before[0].read().unwrap().core(),
            after[0].read().unwrap().core()
        ));
        let live: Vec<u64> = ids.iter().copied().filter(|&id| id != ids[2]).collect();
        assert_eq!(body_matches(&after[0], "shared"), live);
        assert_eq!(after[0].read().unwrap().doc_count(), 4);
        assert_eq!(body_matches(&before[0], "shared"), ids);
        assert_eq!(before[0].read().unwrap().doc_count(), 5);
    }

    /// A merge releases the readers of the segments it replaced as soon as
    /// it publishes, so their parts are freed once no reader uses them,
    /// without waiting for the next reader. A reader built before the merge
    /// keeps them and still answers from its snapshot.
    #[test]
    fn a_merge_releases_the_segment_readers_it_replaced() {
        let (index, writer) = index_with_segments(&["alpha", "beta", "gamma"]);
        drop(writer);
        let reader = index.reader().unwrap();
        let replaced: Vec<_> = segment_readers_of(&reader)
            .iter()
            .map(Arc::downgrade)
            .collect();
        assert_eq!(replaced.len(), 3);
        assert!(reader.term_info("body", "beta").unwrap().is_some());

        index.optimize().unwrap();
        assert_eq!(committed_segments(&index).len(), 1);
        assert_eq!(segment_readers_of(&reader).len(), 3);
        assert!(reader.term_info("body", "beta").unwrap().is_some());

        drop(reader);
        assert!(replaced.iter().all(|segment| segment.upgrade().is_none()));
    }

    /// A field rebuild releases the readers of the segments it rewrote as
    /// soon as it publishes, as a merge does.
    #[test]
    fn a_field_rebuild_releases_the_segment_readers_it_replaced() {
        use crate::lexical::core::field::TextOption;

        let (index, writer) = index_with_segments(&["alpha", "beta"]);
        drop(writer);
        let replaced: Vec<_> = segment_readers_of(&index.reader().unwrap())
            .iter()
            .map(Arc::downgrade)
            .collect();
        assert_eq!(replaced.len(), 2);

        index
            .rebuild_field("body", FieldOption::Text(TextOption::default()), None)
            .unwrap();
        assert!(replaced.iter().all(|segment| segment.upgrade().is_none()));
    }

    /// The index holds its segment readers between the readers it builds,
    /// and releases them when it closes.
    #[test]
    fn closing_the_index_releases_its_segment_readers() {
        let (index, writer) = index_with_segments(&["alpha"]);
        drop(writer);
        let held: Vec<_> = segment_readers_of(&index.reader().unwrap())
            .iter()
            .map(Arc::downgrade)
            .collect();
        assert!(held.iter().all(|segment| segment.upgrade().is_some()));

        index.close().unwrap();
        assert!(held.iter().all(|segment| segment.upgrade().is_none()));
    }

    // ---- A searcher built before a merge, Issue #1680 ------------------

    /// A case of [`storages_and_layouts`]: its name, the storage, whether
    /// segments are compound, and the temporary directory under a
    /// `FileStorage`, which must outlive the storage.
    type StorageCase = (String, Arc<dyn Storage>, bool, Option<tempfile::TempDir>);

    /// The storages and layouts a reader must keep reading over: loose
    /// segments, whose parts are files of their own, and compound segments
    /// on `FileStorage`, which re-opens the container for every part read.
    fn storages_and_layouts() -> Vec<StorageCase> {
        use crate::storage::file::{FileStorage, FileStorageConfig};

        let mut cases: Vec<StorageCase> = vec![(
            "loose, memory".to_string(),
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default())),
            false,
            None,
        )];
        for use_mmap in [true, false] {
            let dir = tempfile::TempDir::new().unwrap();
            let config = FileStorageConfig {
                use_mmap,
                ..FileStorageConfig::new(dir.path())
            };
            cases.push((
                format!("compound, file, mmap {use_mmap}"),
                Arc::new(FileStorage::new(dir.path(), config).unwrap()),
                true,
                Some(dir),
            ));
        }
        cases
    }

    /// An index over `storage` holding one segment per body in `bodies`.
    fn index_over(storage: Arc<dyn Storage>, use_compound: bool, bodies: &[&str]) -> InvertedIndex {
        let index = InvertedIndex::create(
            storage,
            InvertedIndexConfig {
                use_compound,
                ..Default::default()
            },
        )
        .unwrap();
        let mut writer = index.writer().unwrap();
        for body in bodies {
            writer.add_document(doc_with_body(body)).unwrap();
            writer.commit().unwrap();
        }
        index
    }

    /// The ids of the segments that have files on `storage`.
    fn segment_files(storage: &dyn Storage) -> std::collections::BTreeSet<String> {
        storage
            .list_files()
            .unwrap()
            .into_iter()
            .filter(|file| file.starts_with("segment_") || file.starts_with("merged_"))
            .map(|file| file.split('.').next().unwrap_or_default().to_string())
            .collect()
    }

    /// The documents `searcher` finds for `body:term`.
    fn body_hits(searcher: &dyn LexicalSearcher, term: &str) -> Result<Vec<u64>> {
        use crate::lexical::search::searcher::LexicalSearchRequest;

        let query = Box::new(crate::lexical::query::term::TermQuery::new("body", term));
        let results = searcher.search(LexicalSearchRequest::new(query).limit(100))?;
        let mut ids: Vec<u64> = results.hits.iter().map(|hit| hit.doc_id).collect();
        ids.sort_unstable();
        Ok(ids)
    }

    /// Issue #1680: a searcher and a reader built before a merge still read
    /// the segments they were built over once the merge has published.
    /// Dropping the last of them deletes nothing, and the next writer-side
    /// call deletes the replaced segments' files (Issue #1848).
    ///
    /// A segment reader opens its parts on first use, so without the leases
    /// the merge deleted the files under them: a reader that had loaded
    /// nothing found no term dictionary and no hits, and one that had
    /// loaded its dictionaries failed to open the postings of a compound
    /// segment on `FileStorage`.
    #[test]
    fn a_searcher_built_before_a_merge_reads_the_segments_it_was_built_over() {
        let mut failures = Vec::new();
        for warmed in [false, true] {
            for (layout, storage, use_compound, _dir) in storages_and_layouts() {
                let case = format!("{layout}, warmed {warmed}");
                let index = index_over(storage.clone(), use_compound, &["alpha", "beta", "gamma"]);
                let sources = segment_files(storage.as_ref());
                let searcher = index.searcher().unwrap();
                let reader = index.reader().unwrap();
                if warmed {
                    // Loads every segment's term dictionary.
                    assert_eq!(body_hits(searcher.as_ref(), "alpha").unwrap(), vec![0]);
                }

                index.optimize().unwrap();
                let merged = segment_files(storage.as_ref());
                if !sources.is_subset(&merged) || merged.len() != sources.len() + 1 {
                    failures.push(format!(
                        "{case}: segments {sources:?} before the merge and {merged:?} while \
                         the old readers live, expected the sources and the merged one"
                    ));
                }
                for (term, expected) in [("alpha", vec![0]), ("beta", vec![1]), ("gamma", vec![2])]
                {
                    match body_hits(searcher.as_ref(), term) {
                        Ok(ids) if ids == expected => {}
                        other => failures.push(format!(
                            "{case}: body:{term} found {other:?}, expected {expected:?}"
                        )),
                    }
                }
                match reader.document(1) {
                    Ok(Some(_)) => {}
                    other => failures.push(format!(
                        "{case}: the reader fetched document 1 as {other:?}"
                    )),
                }

                drop(searcher);
                drop(reader);
                let left = segment_files(storage.as_ref());
                if !sources.is_subset(&left) || left.len() != sources.len() + 1 {
                    failures.push(format!(
                        "{case}: segments {left:?} are left once the old readers are dropped, \
                         expected the sources and the merged one"
                    ));
                }
                index.maybe_merge().unwrap();
                let left = segment_files(storage.as_ref());
                if left.len() != 1 || !left.is_disjoint(&sources) {
                    failures.push(format!(
                        "{case}: segments {left:?} are left after the next automatic merge, \
                         expected only the merged one"
                    ));
                }
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// Issue #1680: when no reader can read the segments a merge replaced
    /// (the only one built has been dropped), the merge deletes their files
    /// before it returns.
    #[test]
    fn a_merge_no_reader_can_see_deletes_the_replaced_files_at_once() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = index_over(storage.clone(), false, &["alpha", "beta"]);
        let sources = segment_files(storage.as_ref());
        drop(index.reader().unwrap());

        index.optimize().unwrap();
        let left = segment_files(storage.as_ref());
        assert_eq!(left.len(), 1, "{left:?}");
        assert!(
            left.is_disjoint(&sources),
            "{left:?} still holds a source of {sources:?}"
        );
    }

    /// Issue #1680: a field rebuild leaves the files of the segments it
    /// rewrote to a searcher built before it, as a merge does. Dropping the
    /// searcher deletes nothing, and a writer-side call deletes them then
    /// (Issue #1848). When the manifest's sync failed after the publish, the
    /// files stay even then: a crash may bring back the manifest that lists
    /// them (Issue #1542).
    #[test]
    fn a_field_rebuild_leaves_the_rewritten_segments_to_a_searcher_built_before() {
        use crate::lexical::core::field::TextOption;
        use crate::storage::manifest::test_support::FailSyncAfterRename;
        use std::sync::atomic::Ordering;

        let mut failures = Vec::new();
        for sync_fails in [false, true] {
            let case = format!("sync fails {sync_fails}");
            let inner: Arc<dyn Storage> =
                Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let failing = Arc::new(FailSyncAfterRename::new(inner.clone(), "segments.json"));
            let index = index_over(failing.clone(), false, &["alpha", "beta"]);
            let sources = segment_files(inner.as_ref());
            let searcher = index.searcher().unwrap();

            failing.armed.store(sync_fails, Ordering::SeqCst);
            index
                .rebuild_field("body", FieldOption::Text(TextOption::default()), None)
                .unwrap();
            failing.armed.store(false, Ordering::SeqCst);
            if failing.failures.load(Ordering::SeqCst) != usize::from(sync_fails) {
                failures.push(format!(
                    "{case}: the sync failure was not injected as expected"
                ));
            }

            for (term, expected) in [("alpha", vec![0]), ("beta", vec![1])] {
                match body_hits(searcher.as_ref(), term) {
                    Ok(ids) if ids == expected => {}
                    other => failures.push(format!(
                        "{case}: body:{term} found {other:?}, expected {expected:?}"
                    )),
                }
            }
            drop(searcher);
            let left = segment_files(inner.as_ref());
            if !sources.is_subset(&left) {
                failures.push(format!(
                    "{case}: segments {left:?} are left once the searcher is dropped, expected \
                     every source of {sources:?}"
                ));
            }
            index.delete_unused_files();
            let left = segment_files(inner.as_ref());
            let sources_left = !left.is_disjoint(&sources);
            if sources_left != sync_fails {
                failures.push(format!(
                    "{case}: segments {left:?} are left after a writer-side call, sources \
                     {sources:?}"
                ));
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// An index whose config holds `body` as a text field, over `storage`,
    /// with one segment per body in `bodies`, so that a field rewrite of
    /// `body` runs.
    fn index_with_body_field(storage: Arc<dyn Storage>, bodies: &[&str]) -> InvertedIndex {
        use crate::lexical::core::field::TextOption;

        let mut config = InvertedIndexConfig::default();
        config
            .fields
            .insert("body".to_string(), FieldOption::Text(TextOption::default()));
        let index = InvertedIndex::create(storage, config).unwrap();
        let mut writer = index.writer().unwrap();
        for body in bodies {
            writer.add_document(doc_with_body(body)).unwrap();
            writer.commit().unwrap();
        }
        index
    }

    /// Issue #1848: dropping the last reader of a replaced segment deletes
    /// nothing, and every writer-side call deletes it: the automatic merge a
    /// commit runs, an optimize (even of one segment, which merges nothing),
    /// a field rewrite, a close, and `delete_unused_files`.
    #[test]
    fn each_writer_side_call_deletes_the_released_segments() {
        use crate::lexical::core::field::TextOption;

        type Call = fn(&InvertedIndex);
        let calls: [(&str, Call); 7] = [
            ("maybe_merge", |index| index.maybe_merge().unwrap()),
            ("optimize", |index| index.optimize().unwrap()),
            ("optimize_within_budget", |index| {
                index.optimize_within_budget(usize::MAX).unwrap()
            }),
            ("rebuild_field", |index| {
                index
                    .rebuild_field("body", FieldOption::Text(TextOption::default()), None)
                    .unwrap();
            }),
            ("delete_field", |index| index.delete_field("body").unwrap()),
            ("close", |index| index.close().unwrap()),
            ("delete_unused_files", |index| index.delete_unused_files()),
        ];
        let mut failures = Vec::new();
        for (call, run) in calls {
            let storage: Arc<dyn Storage> =
                Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let index = index_with_body_field(storage.clone(), &["alpha", "beta"]);
            let sources = segment_files(storage.as_ref());
            let searcher = index.searcher().unwrap();
            index.optimize().unwrap();
            drop(searcher);
            let left = segment_files(storage.as_ref());
            if !sources.is_subset(&left) {
                failures.push(format!(
                    "{call}: dropping the last reader deleted sources of {sources:?}: {left:?}"
                ));
            }
            run(&index);
            let left = segment_files(storage.as_ref());
            if !left.is_disjoint(&sources) {
                failures.push(format!(
                    "{call}: sources of {sources:?} are left after the call: {left:?}"
                ));
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// Issue #1848: an index dropped while the segments a merge replaced
    /// are released and not deleted yet leaves their files, and the open's
    /// orphan sweep removes them, over every storage and layout.
    #[test]
    fn released_segments_left_by_a_dropped_index_are_swept_at_the_next_open() {
        let mut failures = Vec::new();
        for (layout, storage, use_compound, _dir) in storages_and_layouts() {
            let index = index_over(storage.clone(), use_compound, &["alpha", "beta"]);
            let sources = segment_files(storage.as_ref());
            let searcher = index.searcher().unwrap();
            index.optimize().unwrap();
            drop(searcher);
            drop(index);
            let left = segment_files(storage.as_ref());
            if !sources.is_subset(&left) {
                failures.push(format!(
                    "{layout}: sources of {sources:?} are gone before the reopen: {left:?}"
                ));
            }

            let reopened = InvertedIndex::open(
                storage.clone(),
                InvertedIndexConfig {
                    use_compound,
                    ..Default::default()
                },
            )
            .unwrap();
            let left = segment_files(storage.as_ref());
            if left.len() != 1 || !left.is_disjoint(&sources) {
                failures.push(format!(
                    "{layout}: segments {left:?} are left after the reopen, sources {sources:?}"
                ));
            }
            drop(reopened);
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// Both layouts over every storage, each with whether a segment's term
    /// dictionary reads its `.dict` in place (Issue #550): a mapped file
    /// does, loose or as a part of a compound container, and an in-memory
    /// file and a file read without mmap are copied.
    fn every_storage_and_layout() -> Vec<(StorageCase, bool)> {
        use crate::storage::file::{FileStorage, FileStorageConfig};

        let mut cases: Vec<(StorageCase, bool)> = Vec::new();
        for use_compound in [false, true] {
            let layout = if use_compound { "compound" } else { "loose" };
            cases.push((
                (
                    format!("{layout}, memory"),
                    Arc::new(MemoryStorage::new(MemoryStorageConfig::default())),
                    use_compound,
                    None,
                ),
                false,
            ));
            for use_mmap in [true, false] {
                let dir = tempfile::TempDir::new().unwrap();
                let config = FileStorageConfig {
                    use_mmap,
                    ..FileStorageConfig::new(dir.path())
                };
                cases.push((
                    (
                        format!("{layout}, file, mmap {use_mmap}"),
                        Arc::new(FileStorage::new(dir.path(), config).unwrap()),
                        use_compound,
                        Some(dir),
                    ),
                    use_mmap,
                ));
            }
        }
        cases
    }

    /// Issue #550: a term dictionary that reads its segment's mapped `.dict`
    /// in place holds the segment's lease, so the files of a segment that a
    /// merge replaced stay while the dictionary lives, even once every reader
    /// of the segment is dropped, and the next writer-side call deletes them
    /// once the dictionary is dropped too. A dictionary that copied its bytes
    /// holds no lease: the files go with the last reader, and the dictionary
    /// keeps reading its copy.
    ///
    /// Without the lease, the writer-side call after the readers were
    /// dropped deleted the files under the dictionaries' mappings.
    #[test]
    fn a_term_dictionary_read_in_place_keeps_a_replaced_segments_files_until_it_is_dropped() {
        use crate::lexical::index::structures::dictionary::BlockTermDictionary;

        let mut failures = Vec::new();
        for ((layout, storage, use_compound, _dir), in_place) in every_storage_and_layout() {
            let index = index_over(storage.clone(), use_compound, &["alpha", "beta"]);
            let sources = segment_files(storage.as_ref());
            let reader = index.reader().unwrap();
            let dictionaries: Vec<Arc<BlockTermDictionary>> = reader
                .as_any()
                .downcast_ref::<InvertedIndexReader>()
                .unwrap()
                .segment_readers()
                .iter()
                .map(|segment| segment.read().unwrap().term_dictionary().unwrap().unwrap())
                .collect();

            index.optimize().unwrap();
            drop(reader);
            index.delete_unused_files();
            let left = segment_files(storage.as_ref());
            if in_place && !sources.is_subset(&left) {
                failures.push(format!(
                    "{layout}: sources of {sources:?} are gone while their dictionaries live: \
                     {left:?}"
                ));
            }
            if !in_place && !left.is_disjoint(&sources) {
                failures.push(format!(
                    "{layout}: sources of {sources:?} are left once their readers are dropped, \
                     though their dictionaries copied them: {left:?}"
                ));
            }
            for term in ["body:alpha", "body:beta"] {
                let holding = dictionaries
                    .iter()
                    .filter(|dictionary| dictionary.contains_key(term))
                    .count();
                if holding != 1 {
                    failures.push(format!(
                        "{layout}: {holding} of the dictionaries hold {term}, expected one"
                    ));
                }
            }
            for dictionary in &dictionaries {
                let walked = dictionary.iter().count() as u64;
                if walked != dictionary.len() {
                    failures.push(format!(
                        "{layout}: a walk over a dictionary of {} keys met {walked}",
                        dictionary.len()
                    ));
                }
            }

            drop(dictionaries);
            index.delete_unused_files();
            let left = segment_files(storage.as_ref());
            if !left.is_disjoint(&sources) {
                failures.push(format!(
                    "{layout}: sources of {sources:?} are left once their dictionaries are \
                     dropped: {left:?}"
                ));
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// Issue #1848: an optimize whose deletion of the replaced segments
    /// fails still succeeds, since the merge has been published, and the
    /// files left go at the next open. The merge returned that failure
    /// before.
    #[test]
    fn an_optimize_whose_clean_up_fails_succeeds_and_leaves_the_files_to_the_sweep() {
        use crate::storage::manifest::test_support::FailOn;
        use std::sync::atomic::Ordering;

        let inner: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let failing = Arc::new(FailOn::delete(inner.clone(), "segment_"));
        failing.armed.store(false, Ordering::SeqCst);
        let index = index_over(failing.clone(), false, &["alpha", "beta"]);
        let sources = segment_files(inner.as_ref());

        failing.armed.store(true, Ordering::SeqCst);
        index.optimize().unwrap();
        failing.armed.store(false, Ordering::SeqCst);
        assert!(
            failing.failures.load(Ordering::SeqCst) > 0,
            "the deletion failure was injected"
        );
        let left = segment_files(inner.as_ref());
        assert!(
            sources.is_subset(&left),
            "{left:?} lost a source of {sources:?}"
        );
        drop(index);

        let _reopened = InvertedIndex::open(inner.clone(), InvertedIndexConfig::default()).unwrap();
        let left = segment_files(inner.as_ref());
        assert_eq!(left.len(), 1, "{left:?}");
        assert!(
            left.is_disjoint(&sources),
            "{left:?} still holds a source of {sources:?}"
        );
    }

    /// Issue #1494: `update_field_option` replaces a base-config field's
    /// option in the config the next writer is built with, so a
    /// metadata-only `stored` or `term_vectors` change reaches the documents
    /// written next (the engine cannot observe either: it answers `stored`
    /// from the document store and rejects phrase queries once
    /// `term_vectors` is off). A field the index does not have is refused.
    #[test]
    fn update_field_option_replaces_the_option_the_next_writer_uses() {
        use crate::lexical::core::field::TextOption;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut config = InvertedIndexConfig::default();
        config.fields.insert(
            "title".to_string(),
            FieldOption::Text(TextOption::default().term_vectors(true)),
        );
        let index = InvertedIndex::create(storage, config).unwrap();
        assert!(index.writer_config().stores_term_positions("title"));

        let new_option = FieldOption::Text(TextOption::default().stored(false).term_vectors(false));
        index
            .update_field_option("title", new_option.clone())
            .unwrap();
        let writer_config = index.writer_config();
        assert!(!writer_config.stores_term_positions("title"));
        assert_eq!(
            writer_config.fields.get("title").map(FieldOption::stored),
            Some(false)
        );

        let error = index.update_field_option("nosuch", new_option).unwrap_err();
        assert!(matches!(error, LaurusError::InvalidArgument(_)), "{error}");
    }

    /// Issue #1546: a field from the config the index was created with is
    /// deleted like one added later. Adding it while the index has it is
    /// refused; once deleted, the next writer no longer has it, and adding
    /// it again uses the re-added option, not one `update_field_option`
    /// set before the deletion.
    #[test]
    fn a_field_from_the_config_can_be_deleted_and_added_again() {
        use crate::lexical::core::field::TextOption;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut config = InvertedIndexConfig::default();
        config.fields.insert(
            "title".to_string(),
            FieldOption::Text(TextOption::default()),
        );
        let index = InvertedIndex::create(storage, config).unwrap();
        let readded = FieldOption::Text(TextOption::default());

        let error = index.add_field("title", readded.clone()).unwrap_err();
        assert!(matches!(error, LaurusError::InvalidArgument(_)), "{error}");

        index
            .update_field_option(
                "title",
                FieldOption::Text(TextOption::default().stored(false)),
            )
            .unwrap();
        index.delete_field("title").unwrap();
        assert!(!index.writer_config().fields.contains_key("title"));

        index.add_field("title", readded).unwrap();
        assert_eq!(
            index
                .writer_config()
                .fields
                .get("title")
                .map(FieldOption::stored),
            Some(true)
        );
    }
}
