//! Multi-field vector index: one independent sub-index per vector field
//! (Issue [#948](https://github.com/mosuka/laurus/issues/948)).
//!
//! # The bug this fixes
//!
//! Before this module existed, [`crate::vector::store::VectorStore`] routed
//! every configured vector field through a *single* [`VectorIndex`]
//! instance (see the old `VectorStore::extract_index_type_config`, which
//! picked one field's config and silently discarded the rest). For HNSW in
//! particular this was silently data-destroying: the graph's node IDs *are*
//! `doc_id`s, so a document with vectors in two fields (e.g. `title_vec` and
//! `body_vec`) landed as two nodes with the same ID in the same graph — the
//! second `add_vectors` call overwrote the first, and which field "won" was
//! non-deterministic across runs.
//!
//! # The fix
//!
//! [`MultiFieldVectorIndex`] gives each vector field its own independent
//! sub-index (typically a [`SegmentedHnswIndex`](crate::vector::index::hnsw::segmented::SegmentedHnswIndex),
//! but any [`VectorIndex`] works), each backed by its own storage namespace
//! via [`PrefixedStorage::new(field_name, storage)`](PrefixedStorage::new)
//! — the same technique [`crate::engine::Engine`] already uses to separate
//! `lexical/` / `vector/` / `documents/` under one physical backend. Because
//! every field gets its own graph, its own `segments.json` manifest, and
//! its own deletion bitmap, two fields sharing a `doc_id` can never collide
//! — the bug's root cause is structurally impossible here, not just
//! patched over.
//!
//! No on-disk format changes: each field's sub-index is a completely
//! ordinary `SegmentedHnswIndex`/`SegmentedFlatIndex`/`SegmentedIvfIndex`
//! (see [`SegmentedHnswIndex`](crate::vector::index::hnsw::segmented::SegmentedHnswIndex)
//! above), read exactly as before. Only the *routing* above them is new.
//!
//! # No migration from the pre-#948 layout
//!
//! [`MultiFieldVectorIndex::open_or_create`] does NOT detect or migrate the old
//! single-index layout every prior release used for vector fields (one
//! [`VectorIndex`] shared by all fields, opened under the fixed name
//! `"vector_index"`). Opening a collection that has data in that layout
//! creates fresh, empty per-field sub-indexes instead: the old root-level
//! files are left on disk untouched (not deleted) but become invisible to
//! the new per-field routing, so existing vector search results
//! disappear until the collection is reindexed. This was a deliberate
//! scope decision (not an oversight): the affected data is
//! reconstructible by reindexing, and adding automatic migration would
//! have added substantial, security/correctness-sensitive complexity
//! (detecting the legacy layout, resolving its index type, splitting
//! mixed-field data, crash-resumability) for a pre-1.0 project. Lexical
//! and document data are unaffected either way.
//!
//! # PQ codebook namespacing caveat (for callers of [`MultiFieldVectorIndex::open_or_create`],
//! [`add_field`](VectorIndex::add_field) and [`rebuild_field`](VectorIndex::rebuild_field))
//!
//! [`crate::vector::index::config::HnswIndexConfig::pq_codebook_path`] is a
//! path relative to the *root* storage (the one passed to `open_or_create`,
//! not any per-field [`PrefixedStorage`]) — see
//! `laurus-cli/src/commands/train.rs`'s path contract. Callers that resolve
//! a shared PQ codebook (Issue #631) MUST call
//! [`HnswIndexConfig::resolve_pq_codebook`](crate::vector::index::config::HnswIndexConfig::resolve_pq_codebook)
//! against the *root* storage before building the per-field config passed
//! here, as [`VectorStore`](crate::vector::store::VectorStore) does for all
//! three (Issue #1735). A config passed to
//! [`update_field_config`](VectorIndex::update_field_config) need not be: the
//! index keeps the codebook it has.
//! Nothing looks for the codebook in a field's own directory: a field name
//! may contain `/`, so a file of that name there may be the codebook of
//! another field (Issue #1738). A config that names a codebook and does not
//! hold one fails where a segment is written.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use parking_lot::RwLock;

use crate::embedding::embedder::Embedder;
use crate::error::{LaurusError, Result};
use crate::storage::Storage;
use crate::storage::prefixed::PrefixedStorage;
use crate::vector::core::distance::DistanceMetric;
use crate::vector::core::token_pooling::TokenPooling;
use crate::vector::core::vector::Vector;
use crate::vector::index::config::VectorIndexTypeConfig;
use crate::vector::index::factory::VectorIndexFactory;
use crate::vector::index::multivector::MultiVectorSnapshot;
use crate::vector::index::segment::manager::{MANIFEST_FILE, SegmentManager};
use crate::vector::index::{VectorIndex, VectorIndexStats};
use crate::vector::reader::{
    SimpleVectorIterator, ValidationReport, VectorIndexMetadata, VectorIndexReader, VectorIterator,
    VectorStats,
};
use crate::vector::search::searcher::{
    VectorIndexQuery, VectorIndexQueryResults, VectorIndexSearcher,
};
use crate::vector::writer::{FieldVectors, VectorIndexWriter};

/// `(doc_id, field_name, Vector)` triples bucketed by field name -- the
/// output of [`MultiFieldWriter::group_by_field`].
type FieldGroupedVectors = BTreeMap<String, Vec<(u64, String, Vector)>>;

/// Fixed sub-index name used inside every field's [`PrefixedStorage`]
/// namespace (as opposed to `"vector_index"`, the historical single-index
/// name). A fixed, non-field-derived name sidesteps
/// [`SegmentedHnswIndex::open_or_create`](crate::vector::index::hnsw::segmented::SegmentedHnswIndex::open_or_create)'s
/// reserved `segment_<digits>` name check: since it is never the field
/// name itself, a field literally named `"segment_0"` still works.
pub(crate) const SUB_INDEX_NAME: &str = "index";

/// Open or create the sub-index of field `name` over `storage`, the field's
/// own [`PrefixedStorage`] namespace.
///
/// The factory sees only the field's directory, so an
/// [`LaurusError::InvalidArgument`] it returns, such as a config the field's
/// segments were not written with (Issue #1547), is given the field name,
/// and so is an [`LaurusError::Index`], such as segment files whose manifest
/// was lost (Issue #1816).
fn open_field_index(
    storage: Arc<dyn Storage>,
    name: &str,
    config: VectorIndexTypeConfig,
) -> Result<Box<dyn VectorIndex>> {
    VectorIndexFactory::open_or_create_resolved(storage, SUB_INDEX_NAME, config).map_err(
        |e| match e {
            LaurusError::InvalidArgument(reason) => {
                LaurusError::invalid_argument(format!("vector field '{name}': {reason}"))
            }
            // Such as a field whose manifest was lost (Issue #1816), whose
            // recovery is in the field's directory.
            LaurusError::Index(reason) => {
                LaurusError::index(format!("vector field '{name}': {reason}"))
            }
            e => e,
        },
    )
}

/// Run `f` over every value in `map`, tolerating individual failures until
/// every entry has been attempted.
///
/// Used for the "always try every field" contract this module leans on
/// throughout (`close`, `optimize`, `commit`, soft-delete propagation, ...):
/// a transient failure on one field's storage must not leave a sibling
/// field silently uncommitted or unclosed. Returns the *first* error seen,
/// after every entry has had a chance to run.
fn try_all<'a, V: 'a, F>(values: impl Iterator<Item = &'a V>, mut f: F) -> Result<()>
where
    F: FnMut(&'a V) -> Result<()>,
{
    let mut first_err = None;
    for v in values {
        if let Err(e) = f(v)
            && first_err.is_none()
        {
            first_err = Some(e);
        }
    }
    first_err.map_or(Ok(()), Err)
}

/// Same as [`try_all`] but over mutable references (for writer methods,
/// which take `&mut self`).
fn try_all_mut<'a, V: 'a, F>(values: impl Iterator<Item = &'a mut V>, mut f: F) -> Result<()>
where
    F: FnMut(&'a mut V) -> Result<()>,
{
    let mut first_err = None;
    for v in values {
        if let Err(e) = f(v)
            && first_err.is_none()
        {
            first_err = Some(e);
        }
    }
    first_err.map_or(Ok(()), Err)
}

/// Whether `file`, a name in a field's directory, is one the field's
/// sub-index creates (Issue #1535): a segment file (`segment_<ordinal>.…`),
/// a file of the single-file layout or the deletion bitmap (named after
/// [`SUB_INDEX_NAME`]), or a manifest (`segments.json`, `metadata.json`),
/// each also with its `.tmp` staging suffix.
///
/// Anything else stays: a field name may contain `/`, so the directory of a
/// field `a` also holds the directory of a field `a/b` and that field's PQ
/// codebook `a/b.pqcb`, and a caller may place a codebook there too.
fn is_sub_index_file(file: &str) -> bool {
    if file.contains('/') {
        return false;
    }
    if is_segment_file(file) {
        return true;
    }
    let staged = file.strip_suffix(".tmp").unwrap_or(file);
    staged == "segments.json"
        || staged == "metadata.json"
        || file
            .strip_prefix(SUB_INDEX_NAME)
            .is_some_and(|rest| rest.starts_with('.'))
}

/// Whether `file`, a name in a field's directory, is a segment file
/// (`segment_<ordinal>.…`), a staging one among them.
fn is_segment_file(file: &str) -> bool {
    !file.contains('/')
        && file
            .strip_prefix("segment_")
            .and_then(|rest| rest.split_once('.'))
            .is_some_and(|(ordinal, _)| {
                !ordinal.is_empty() && ordinal.bytes().all(|b| b.is_ascii_digit())
            })
}

/// Check that a new field `name` gets a directory of its own (Issue #1535).
///
/// [`PrefixedStorage::new`] trims leading and trailing `/`, so `a/` shares
/// the directory of `a` and an empty name is the root, and a storage
/// resolves empty, `.` and `..` segments and may read `\` as a separator.
/// Such a name would make a re-add discard the files of another field.
///
/// # Errors
///
/// Returns [`LaurusError::invalid_argument`] when `name` has such a segment
/// or character, or when a registered field shares its directory.
fn check_own_directory(name: &str, fields: &BTreeMap<String, FieldEntry>) -> Result<()> {
    if name.contains('\\')
        || name
            .split('/')
            .any(|segment| matches!(segment, "" | "." | ".."))
    {
        return Err(LaurusError::invalid_argument(format!(
            "vector field name '{name}' does not name a directory of its own: it must not \
             be empty, start or end with '/', or have an empty, '.' or '..' segment or a '\\'"
        )));
    }
    if let Some(other) = fields.keys().find(|other| other.trim_matches('/') == name) {
        return Err(LaurusError::invalid_argument(format!(
            "vector field '{name}' would share its directory with vector field '{other}'"
        )));
    }
    Ok(())
}

/// One field's sub-index plus the cached geometry
/// ([`FieldEntry::dimension`] / [`FieldEntry::distance_metric`]) needed for
/// fan-out routing without paying for a `reader()`/`stats()` round trip on
/// every query.
#[derive(Debug, Clone)]
struct FieldEntry {
    index: Arc<dyn VectorIndex>,
    dimension: usize,
    distance_metric: DistanceMetric,
    /// Holds token vectors for late-interaction rescoring (Issue #1177)
    /// rather than searchable vectors.
    multi_vector: bool,
}

impl FieldEntry {
    fn new(index: Box<dyn VectorIndex>, config: &VectorIndexTypeConfig) -> Self {
        Self {
            dimension: config.dimension(),
            distance_metric: config.distance_metric(),
            multi_vector: config.is_multi_vector(),
            index: Arc::from(index),
        }
    }
}

/// A [`VectorIndex`] that routes each vector field to its own independent
/// sub-index (see the module docs for the bug this fixes).
///
/// `fields` is a [`BTreeMap`] (not a `HashMap`): iteration order feeds
/// directly into deterministic aggregate behavior — e.g. [`Self::stats`]'s
/// representative `dimension` and `MultiFieldReaderFacade`'s
/// single-value `dimension()`/`distance_metric()` fall back to the
/// *first* field in iteration order, which must not depend on hash seed.
pub struct MultiFieldVectorIndex {
    /// The fields' sub-indexes.
    ///
    /// Its read lock is held across rayon work: the automatic merge and
    /// `optimize` build HNSW graphs in parallel under it. That cannot
    /// deadlock the way a search holding a lock across its fanout did
    /// (Issue #1842), where a worker steals a search whose read lock waits
    /// behind a queued writer: every caller that takes the write lock
    /// (`add_field`, `remove_field`, `rebuild_field`) runs under the
    /// `VectorStore`'s writer lock, which the commit and the optimize that
    /// merge hold too, so no writer queues while they do. Keep it so.
    fields: RwLock<BTreeMap<String, FieldEntry>>,
    /// Root storage namespace (pre-[`PrefixedStorage`]). Exposed via
    /// [`VectorIndex::storage`] because callers such as PQ codebook
    /// training (`Engine::train_pq_codebook`, `laurus-cli`'s `train`
    /// command) write/read root-relative paths — see the module docs'
    /// PQ codebook caveat.
    storage: Arc<dyn Storage>,
    embedder: Arc<dyn Embedder>,
    closed: AtomicBool,
}

impl std::fmt::Debug for MultiFieldVectorIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Mirrors `HnswIndexConfig`'s `Debug` impl: print the embedder's
        // *name*, not its full contents -- a real embedder (e.g. a loaded
        // BERT model) can hold megabytes of tensor data that would make a
        // derived `Debug` unreadable.
        f.debug_struct("MultiFieldVectorIndex")
            .field("fields", &*self.fields.read())
            .field("embedder", &self.embedder.name())
            .field("closed", &self.is_closed())
            .finish()
    }
}

impl MultiFieldVectorIndex {
    /// Open an existing multi-field index or create a new one, one
    /// sub-index per entry in `field_configs`.
    ///
    /// Does NOT detect or migrate the pre-#948 single-index layout — see
    /// the module docs' "No migration" section.
    ///
    /// # Arguments
    ///
    /// * `storage` - Root storage namespace; each field gets its own
    ///   `PrefixedStorage::new(field_name, storage.clone())` sub-namespace.
    /// * `field_configs` - Per-field index configuration. A `BTreeMap` so
    ///   construction order (and therefore any first-error reporting) is
    ///   deterministic.
    /// * `embedder` - Shared embedder (typically a
    ///   [`PerFieldEmbedder`](crate::embedding::per_field::PerFieldEmbedder))
    ///   used by every field.
    pub fn open_or_create(
        storage: Arc<dyn Storage>,
        field_configs: &BTreeMap<String, VectorIndexTypeConfig>,
        embedder: Arc<dyn Embedder>,
    ) -> Result<Self> {
        let mut fields = BTreeMap::new();
        for (name, config) in field_configs {
            let field_storage: Arc<dyn Storage> =
                Arc::new(PrefixedStorage::new(name.clone(), storage.clone()));
            let index = open_field_index(field_storage, name, config.clone())?;
            let others = index.segments_of_other_kinds();
            if others > 0 {
                log::warn!(
                    "vector field '{name}' has {others} segments that were written as another \
                     index kind; a search scans them exactly, until a merge or an update of the \
                     field that rebuilds it rewrites them"
                );
            }
            fields.insert(name.clone(), FieldEntry::new(index, config));
        }

        Ok(Self {
            fields: RwLock::new(fields),
            storage,
            embedder,
            closed: AtomicBool::new(false),
        })
    }

    /// The minimum `last_wal_seq` across every field (see
    /// [`VectorIndex::last_wal_seq`]'s override below for why `min`, not
    /// `max`, is the safe aggregate). `0` when there are no fields yet.
    fn min_wal_seq(fields: &BTreeMap<String, FieldEntry>) -> u64 {
        fields
            .values()
            .map(|f| f.index.last_wal_seq())
            .min()
            .unwrap_or(0)
    }

    /// Delete the files the sub-index of field `name` created in its
    /// directory ([`is_sub_index_file`]), trying every one.
    ///
    /// The field can be opened again before the purge is complete: a
    /// Destructive update purges the field before the engine saves the new
    /// schema, so when a deletion fails, as it can on Windows for a file in
    /// use, or a crash interrupts the purge, the schema still names the
    /// field (Issue #1816). So, when there are segment files, an empty
    /// manifest is written first, and the manifest is deleted last, once
    /// every other file is gone. Such an open then finds a manifest that
    /// names nothing and sweeps the files left. Without it, the open would
    /// refuse segment files without a manifest as a lost manifest, or read a
    /// manifest that names deleted files.
    ///
    /// # Errors
    ///
    /// Returns the error of writing the empty manifest, before anything is
    /// deleted, or the first error listing or deleting the files gives.
    fn purge_field_files(&self, name: &str) -> Result<()> {
        let field_storage = PrefixedStorage::new(name.to_string(), self.storage.clone());
        if field_storage
            .list_files()?
            .iter()
            .any(|file| is_segment_file(file))
        {
            SegmentManager::publish_empty(&field_storage)?;
        }
        // Listed again: the save of the empty manifest renamed away a
        // staging file of the manifest that a crash may have left.
        let files = field_storage.list_files()?;
        try_all(
            files
                .iter()
                .filter(|file| is_sub_index_file(file) && file.as_str() != MANIFEST_FILE),
            |file| field_storage.delete_file(file),
        )?;
        if files.iter().any(|file| file == MANIFEST_FILE) {
            field_storage.delete_file(MANIFEST_FILE)?;
        }
        Ok(())
    }
}

impl VectorIndex for MultiFieldVectorIndex {
    fn reader(&self) -> Result<Arc<dyn VectorIndexReader>> {
        let fields = self.fields.read();
        let mut readers = BTreeMap::new();
        for (name, entry) in fields.iter() {
            readers.insert(name.clone(), entry.index.reader()?);
        }
        Ok(Arc::new(MultiFieldReaderFacade::new(readers)))
    }

    fn writer(&self) -> Result<Box<dyn VectorIndexWriter>> {
        let fields = self.fields.read();
        let mut writers = BTreeMap::new();
        let mut indexes = BTreeMap::new();
        for (name, entry) in fields.iter() {
            writers.insert(name.clone(), entry.index.writer()?);
            indexes.insert(name.clone(), entry.index.clone());
        }
        Ok(Box::new(MultiFieldWriter::new(writers, indexes)))
    }

    fn storage(&self) -> &Arc<dyn Storage> {
        &self.storage
    }

    fn close(&self) -> Result<()> {
        self.closed.store(true, Ordering::Release);
        try_all(self.fields.read().values(), |f| f.index.close())
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    fn stats(&self) -> Result<VectorIndexStats> {
        let fields = self.fields.read();
        let mut vector_count = 0u64;
        let mut total_size = 0u64;
        let mut deleted_count = 0u64;
        let mut last_modified = 0u64;
        let mut dimension = 0usize;
        for entry in fields.values() {
            let s = entry.index.stats()?;
            vector_count += s.vector_count;
            total_size += s.total_size;
            deleted_count += s.deleted_count;
            last_modified = last_modified.max(s.last_modified);
            if dimension == 0 {
                // Representative only: a genuinely per-field breakdown is
                // `VectorStore::stats()`'s job (via `field_dimensions` /
                // per-field readers), not this low-level aggregate.
                dimension = s.dimension;
            }
        }
        Ok(VectorIndexStats {
            vector_count,
            dimension,
            total_size,
            deleted_count,
            last_modified,
        })
    }

    fn optimize(&self) -> Result<()> {
        try_all(self.fields.read().values(), |f| f.index.optimize())
    }

    fn refresh(&self) -> Result<()> {
        try_all(self.fields.read().values(), |f| f.index.refresh())
    }

    fn retain_writer_after_commit(&self) -> bool {
        let fields = self.fields.read();
        // Conservative AND: retaining is sound only when every field's
        // sub-index individually certifies it (see the trait doc's two
        // conditions); one field opting out must not let a store keep a
        // stale writer for the others.
        !fields.is_empty()
            && fields
                .values()
                .all(|f| f.index.retain_writer_after_commit())
    }

    fn searcher(&self) -> Result<Box<dyn VectorIndexSearcher>> {
        let fields = self.fields.read();
        let mut searchers = BTreeMap::new();
        for (name, entry) in fields.iter() {
            searchers.insert(
                name.clone(),
                SearcherEntry {
                    searcher: entry.index.searcher()?,
                    dimension: entry.dimension,
                    distance_metric: entry.distance_metric,
                    multi_vector: entry.multi_vector,
                },
            );
        }
        Ok(Box::new(MultiFieldFanoutSearcher::new(searchers)))
    }

    fn segments_of_other_kinds(&self) -> usize {
        self.fields
            .read()
            .values()
            .map(|f| f.index.segments_of_other_kinds())
            .sum()
    }

    fn embedder(&self) -> Arc<dyn Embedder> {
        self.embedder.clone()
    }

    fn last_wal_seq(&self) -> u64 {
        // The MINIMUM across fields, not the maximum: this value is the
        // replay checkpoint, and a field that lags behind still needs its
        // WAL records replayed. Since upsert is a delete-then-add (Issue
        // #948 plan), re-applying an already-applied record to an
        // up-to-date field is idempotent and safe; the reverse (skipping a
        // record a lagging field still needs) would lose data.
        Self::min_wal_seq(&self.fields.read())
    }

    fn highest_wal_seq(&self) -> u64 {
        // The MAXIMUM across fields: the bound a WAL must assign sequence
        // numbers above after a reopen (Issue #1502). The minimum is not
        // enough: a record at or below a field that is ahead of the others
        // is replayed only while a lagging field holds `last_wal_seq()`
        // down, and is skipped for the vector store once that field is
        // gone from the schema.
        self.fields
            .read()
            .values()
            .map(|f| f.index.highest_wal_seq())
            .max()
            .unwrap_or(0)
    }

    fn set_last_wal_seq(&self, seq: u64) -> Result<()> {
        try_all(self.fields.read().values(), |f| {
            f.index.set_last_wal_seq(seq)
        })
    }

    fn supports_soft_delete(&self) -> bool {
        let fields = self.fields.read();
        !fields.is_empty() && fields.values().all(|f| f.index.supports_soft_delete())
    }

    fn soft_delete_document(&self, doc_id: u64) -> Result<()> {
        try_all(self.fields.read().values(), |f| {
            f.index.soft_delete_document(doc_id)
        })
    }

    fn persist_deletions(&self) -> Result<()> {
        try_all(self.fields.read().values(), |f| f.index.persist_deletions())
    }

    fn write_deletions(&self) -> Result<()> {
        try_all(self.fields.read().values(), |f| f.index.write_deletions())
    }

    fn maybe_auto_compact(&self) -> Result<bool> {
        let fields = self.fields.read();
        let mut compacted_any = false;
        // Every field's error, named (Issue #1500): the store only logs it,
        // and an error without the field would not say which one to repair.
        let mut failures = Vec::new();
        for (name, f) in fields.iter() {
            match f.index.maybe_auto_compact() {
                Ok(true) => compacted_any = true,
                Ok(false) => {}
                Err(e) => failures.push(format!("vector field '{name}': {e}")),
            }
        }
        if failures.is_empty() {
            Ok(compacted_any)
        } else {
            Err(LaurusError::index(failures.join("; ")))
        }
    }

    fn supports_dynamic_fields(&self) -> bool {
        true
    }

    fn add_field(&self, name: &str, config: VectorIndexTypeConfig) -> Result<()> {
        let mut fields = self.fields.write();
        if fields.contains_key(name) {
            return Err(LaurusError::invalid_argument(format!(
                "vector field '{name}' already exists"
            )));
        }
        check_own_directory(name, &fields)?;
        // A field removed without a purge left its files here. They stopped
        // following the documents when it was removed -- a delete marks only
        // the registered fields, and a commit truncates the WAL past it -- so
        // the field starts empty instead of reopening them (Issue #1535), even
        // when they were written under the same option.
        self.purge_field_files(name)?;
        let field_storage: Arc<dyn Storage> =
            Arc::new(PrefixedStorage::new(name.to_string(), self.storage.clone()));
        let index = open_field_index(field_storage, name, config.clone())?;
        // Seed the new field's checkpoint with the current aggregate
        // (min-across-fields) so it does not drag `last_wal_seq()` (also a
        // min) backwards -- a fresh field starting at 0 would otherwise
        // make replay re-walk WAL records every other field already
        // applied, on every open, forever.
        let current_min = Self::min_wal_seq(&fields);
        index.set_last_wal_seq(current_min)?;
        fields.insert(name.to_string(), FieldEntry::new(index, &config));
        Ok(())
    }

    fn remove_field(&self, name: &str, purge: bool) -> Result<()> {
        // Unregister first. Without `purge` the files stay until a re-add of
        // the same name discards them (Issue #1535).
        self.fields.write().remove(name);

        if purge {
            // Issue #1080: physically remove the field's files now, so the
            // space is freed even if the re-add that follows fails.
            self.purge_field_files(name)?;
        }
        Ok(())
    }

    fn rebuild_field(&self, name: &str, new_config: VectorIndexTypeConfig) -> Result<()> {
        let Some(current) = self.fields.read().get(name).map(|f| f.index.clone()) else {
            return Err(LaurusError::invalid_argument(format!(
                "vector field '{name}' does not exist"
            )));
        };

        // The reopened index reads the deletions from storage only, so the
        // marks made since the last commit, which the current index holds in
        // memory, must be there first (Issue #1527). The merge below then
        // drops their documents. The WAL checkpoint stays where the last
        // commit published it.
        current.write_deletions()?;

        // Reopen the SAME physical namespace under the new config -- this
        // does not move or lose any data, it only changes which config the
        // existing segments are read/merged under. The segmented index picks
        // up the existing segment manifest as-is, and refuses a config whose
        // dimension or distance the segments were not written with, or whose
        // kind does not read theirs (Issue #1547): a Reindex keeps the first
        // two, and the kind or a kind of the same family (Issue #1579), since
        // any other change of them is Destructive.
        let field_storage: Arc<dyn Storage> =
            Arc::new(PrefixedStorage::new(name.to_string(), self.storage.clone()));
        let index = open_field_index(field_storage, name, new_config.clone())?;

        // Force-merge every existing segment into one new segment under
        // the new config. The merge writes the new segment fully before it
        // publishes the manifest, so an error here means nothing was
        // published, and the field keeps its existing index over untouched
        // data. Once the merge has published, the manifest lists only the
        // merged segment and only the new index can read the field, so it
        // replaces the old one whatever a later step returns (Issue #1538).
        //
        // The merge stops once it has published (Issue #1543). Until the
        // swap below, the old index is the field's: a search builds readers
        // over the source segments it lists, and loads the deletion marks
        // from storage if it has not yet. The steps that change those files,
        // deleting the sources' files and forgetting the marks of the
        // documents the merge dropped, are the cleanup, run once the field
        // uses the new index. The swap takes the `fields` write lock, so it
        // waits for every read of the old index made under the read lock,
        // and none starts after it. The cleanup does neither step when the
        // sync of the published manifest failed, keeping the files and the
        // marks in case a crash brings back the previous manifest (Issue
        // #1542). Marks left behind hide nothing more until the next full
        // merge forgets them.
        let cleanup = index.publish_full_merge()?;

        #[cfg(test)]
        test_hooks::run_before_swap();

        self.fields
            .write()
            .insert(name.to_string(), FieldEntry::new(index, &new_config));
        if let Some(e) = cleanup.run() {
            log::warn!(
                "vector field '{name}' was rebuilt and uses the rebuilt segments, but a step \
                 after its merge published failed: {e}"
            );
        }
        Ok(())
    }

    /// Swap the field's config in its own index, in place (Issue #1494).
    /// Unlike [`Self::rebuild_field`], nothing is reopened or merged: the
    /// field keeps its index object, so no second object ever shares its
    /// storage namespace. Its `FieldEntry` caches only the dimension, the
    /// distance and whether it is multi-vector, which a config update cannot
    /// change.
    fn update_field_config(&self, name: &str, new_config: VectorIndexTypeConfig) -> Result<()> {
        let Some(index) = self.fields.read().get(name).map(|f| f.index.clone()) else {
            return Err(LaurusError::invalid_argument(format!(
                "vector field '{name}' does not exist"
            )));
        };
        index.update_config(new_config).map_err(|e| match e {
            LaurusError::InvalidArgument(reason) => {
                LaurusError::invalid_argument(format!("vector field '{name}': {reason}"))
            }
            e => e,
        })
    }

    fn field_dimensions(&self) -> BTreeMap<String, usize> {
        self.fields
            .read()
            .iter()
            .map(|(name, entry)| (name.clone(), entry.dimension))
            .collect()
    }

    /// The field's snapshot, built while the `fields` read lock is held, as
    /// [`Self::searcher`] builds its searchers. A rebuild swaps the field
    /// under the write lock and deletes the replaced segments' files after
    /// it (Issue #1543), so a snapshot of the old index is done loading them
    /// by then.
    fn multi_vector_snapshot(&self, field: &str) -> Result<Option<MultiVectorSnapshot>> {
        let fields = self.fields.read();
        let Some(entry) = fields.get(field) else {
            return Err(LaurusError::invalid_argument(format!(
                "unknown vector field '{field}': no index configured for it"
            )));
        };
        #[cfg(test)]
        test_hooks::run_in_snapshot();
        entry.index.multi_vector_snapshot(field)
    }

    /// The field's own index answers (Issue #1902), so the other fields'
    /// segments are not read.
    fn holds_live_vector(&self, field: &str) -> Result<bool> {
        let fields = self.fields.read();
        let Some(entry) = fields.get(field) else {
            return Err(LaurusError::invalid_argument(format!(
                "unknown vector field '{field}': no index configured for it"
            )));
        };
        entry.index.holds_live_vector(field)
    }

    fn late_interaction_fields(&self) -> BTreeSet<String> {
        self.fields
            .read()
            .iter()
            .filter(|(_, entry)| entry.multi_vector)
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// The field's own pooling. The `fields` lock is released before
    /// asking: the pooling comes from the index's config, and no segment is
    /// read, unlike in [`Self::multi_vector_snapshot`].
    fn token_pooling(&self, field: &str) -> Option<TokenPooling> {
        let index = self.fields.read().get(field)?.index.clone();
        index.token_pooling(field)
    }
}

/// Writer over a [`MultiFieldVectorIndex`]'s per-field sub-writers.
///
/// This is the core of the bug fix: [`Self::add_vectors`] groups the
/// incoming `(doc_id, field_name, Vector)` triples by `field_name` and
/// routes each group to that field's own writer, so vectors for one field
/// are never buffered into the same `doc_id`-keyed structure as another
/// field's vectors.
///
/// No cross-field "poisoning" on a partial [`Self::commit`] failure: the
/// ordinary "commit failed, keep buffering, retry later" workflow that
/// callers (e.g. `VectorStore::commit`'s writer retention on failure) rely
/// on keeps working. A field that failed still holds its buffered changes
/// and retries them in the next commit. A field that committed gets a fresh
/// writer from its index (Issue #1807): its own writer may have sealed a
/// segment, and a sealed writer refuses any later change, so the next put
/// would otherwise make every later commit fail at that field.
#[derive(Debug)]
struct MultiFieldWriter {
    writers: BTreeMap<String, Box<dyn VectorIndexWriter>>,
    /// Each field's index, which gives the field a fresh writer after a
    /// commit that failed for another field. A field with no index here
    /// keeps its writer.
    indexes: BTreeMap<String, Arc<dyn VectorIndex>>,
    closed: bool,
}

impl MultiFieldWriter {
    fn new(
        writers: BTreeMap<String, Box<dyn VectorIndexWriter>>,
        indexes: BTreeMap<String, Arc<dyn VectorIndex>>,
    ) -> Self {
        Self {
            writers,
            indexes,
            closed: false,
        }
    }

    /// Group `vectors` by field name, validating every field name against
    /// this writer's known fields *before* routing any of them -- an
    /// unknown field name rejects the whole batch rather than silently
    /// dropping just that field's vectors while applying the rest.
    fn group_by_field(&self, vectors: Vec<(u64, String, Vector)>) -> Result<FieldGroupedVectors> {
        let mut grouped: FieldGroupedVectors = BTreeMap::new();
        for (doc_id, field_name, vector) in vectors {
            if !self.writers.contains_key(&field_name) {
                return Err(Self::unknown_field(&field_name));
            }
            grouped
                .entry(field_name.clone())
                .or_default()
                .push((doc_id, field_name, vector));
        }
        Ok(grouped)
    }

    fn unknown_field(field_name: &str) -> LaurusError {
        LaurusError::invalid_argument(format!(
            "unknown vector field '{field_name}': no index configured for it"
        ))
    }

    /// Commit every field's writer, with `commit_publishing_checkpoint` when
    /// `publish` is set and with `commit` otherwise: the body of both.
    fn commit_fields(&mut self, publish: bool) -> Result<()> {
        // Always attempt every field, even once one has failed, so a
        // transient failure on field A's storage does not leave field B's
        // otherwise-successful commit silently undone by an early return.
        let mut first_err = None;
        let mut committed = Vec::new();
        for (name, w) in self.writers.iter_mut() {
            let result = if publish {
                w.commit_publishing_checkpoint()
            } else {
                w.commit()
            };
            match result {
                Ok(()) => committed.push(name.clone()),
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        let Some(err) = first_err else {
            return Ok(());
        };
        // The store keeps this writer to retry the fields that failed
        // (Issue #1807). A field that committed may have sealed its segment,
        // and a sealed writer refuses any later change, so the next put
        // would make every later commit fail at that field. Give each such
        // field a fresh writer, which starts from what the field committed.
        for name in committed {
            let Some(index) = self.indexes.get(&name) else {
                continue;
            };
            match index.writer() {
                Ok(fresh) => {
                    self.writers.insert(name, fresh);
                }
                Err(e) => log::warn!(
                    "vector field '{name}' committed while another field's commit failed, \
                     but a fresh writer for it could not be made, so it keeps its writer; \
                     once a later change reaches the field, commits fail at it until the \
                     index is reopened: {e}"
                ),
            }
        }
        Err(err)
    }
}

#[async_trait]
impl VectorIndexWriter for MultiFieldWriter {
    fn next_vector_id(&self) -> u64 {
        self.writers
            .values()
            .map(|w| w.next_vector_id())
            .max()
            .unwrap_or(0)
    }

    fn build(&mut self, vectors: Vec<(u64, String, Vector)>) -> Result<()> {
        self.add_vectors(vectors)
    }

    fn add_vectors(&mut self, vectors: Vec<(u64, String, Vector)>) -> Result<()> {
        let grouped = self.group_by_field(vectors)?;
        for (field_name, field_vectors) in grouped {
            let writer = self
                .writers
                .get_mut(&field_name)
                .expect("field name validated by group_by_field");
            writer.add_vectors(field_vectors)?;
        }
        Ok(())
    }

    /// Route each field's vectors to that field's writer, as
    /// [`Self::add_prepared_document_vectors`] does with nothing pooled in
    /// advance.
    fn add_document_vectors(
        &mut self,
        doc_id: u64,
        fields: Vec<(String, Vec<Vector>)>,
    ) -> Result<()> {
        self.add_prepared_document_vectors(
            doc_id,
            fields
                .into_iter()
                .map(|(field, vectors)| FieldVectors::new(field, vectors))
                .collect(),
        )
    }

    /// Route each field's vectors, with any pooled in advance, to that
    /// field's writer, moving the name rather than cloning it per vector.
    /// As with [`Self::add_vectors`], an unknown field rejects the whole
    /// document before any field is routed.
    fn add_prepared_document_vectors(
        &mut self,
        doc_id: u64,
        fields: Vec<FieldVectors>,
    ) -> Result<()> {
        if let Some(field) = fields
            .iter()
            .find(|field| !self.writers.contains_key(&field.field))
        {
            return Err(Self::unknown_field(&field.field));
        }
        for field in fields {
            let writer = self
                .writers
                .get_mut(&field.field)
                .expect("field name validated above");
            writer.add_prepared_document_vectors(doc_id, vec![field])?;
        }
        Ok(())
    }

    fn finalize(&mut self) -> Result<()> {
        try_all_mut(self.writers.values_mut(), |w| w.finalize())
    }

    fn progress(&self) -> f32 {
        if self.writers.is_empty() {
            return 1.0;
        }
        self.writers.values().map(|w| w.progress()).sum::<f32>() / self.writers.len() as f32
    }

    fn estimated_memory_usage(&self) -> usize {
        self.writers
            .values()
            .map(|w| w.estimated_memory_usage())
            .sum()
    }

    fn vectors(&self) -> &[(u64, String, Vector)] {
        // Contract mismatch, by necessity: this method borrows a single
        // contiguous buffer, but a `MultiFieldWriter` holds N independent
        // per-field buffers with no such backing slice to lend out. The
        // only production caller is `ManagedVectorIndex::vectors()`, which
        // is used for the single-index bench/direct-use construction path,
        // never for a `MultiFieldVectorIndex`; callers that need to inspect
        // buffered vectors here should go through `VectorIndex::reader()`
        // instead (via `Self::build_reader`).
        &[]
    }

    fn write(&self) -> Result<()> {
        try_all(self.writers.values(), |w| w.write())
    }

    fn has_storage(&self) -> bool {
        self.writers.values().all(|w| w.has_storage())
    }

    /// Each field's writer has a buffer of its own, with its own limit.
    fn flush_if_full(&mut self) -> Result<()> {
        try_all_mut(self.writers.values_mut(), |w| w.flush_if_full())
    }

    fn delete_document(&mut self, doc_id: u64) -> Result<()> {
        // A logical document spans every field it was indexed with; delete
        // it from ALL fields, not just whichever one the caller happens to
        // pass vectors for in the same batch.
        try_all_mut(self.writers.values_mut(), |w| w.delete_document(doc_id))
    }

    fn has_pending_changes(&self) -> bool {
        self.writers.values().any(|w| w.has_pending_changes())
    }

    /// The field's own writer answers (Issue #1902).
    fn holds_live_buffered_vector(&self, field: &str) -> Result<bool> {
        self.writers
            .get(field)
            .ok_or_else(|| Self::unknown_field(field))?
            .holds_live_buffered_vector(field)
    }

    fn delete_documents(&mut self, field: &str, value: &str) -> Result<usize> {
        let mut total = 0usize;
        let mut first_err = None;
        for w in self.writers.values_mut() {
            match w.delete_documents(field, value) {
                Ok(n) => total += n,
                Err(e) if first_err.is_none() => first_err = Some(e),
                Err(_) => {}
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(total),
        }
    }

    fn commit(&mut self) -> Result<()> {
        self.commit_fields(false)
    }

    fn commit_publishing_checkpoint(&mut self) -> Result<()> {
        // Each field's index has its own manifest and checkpoint, so each
        // field's writer publishes its own (Issue #1810). When the commit
        // fails for one field, the fields that committed have published
        // theirs, and the failed field keeps its old one, below which the
        // replay starts.
        self.commit_fields(true)
    }

    async fn add_value(
        &mut self,
        doc_id: u64,
        field_name: String,
        value: crate::data::DataValue,
    ) -> Result<()> {
        let writer = self.writers.get_mut(&field_name).ok_or_else(|| {
            LaurusError::invalid_argument(format!(
                "unknown vector field '{field_name}': no index configured for it"
            ))
        })?;
        writer.add_value(doc_id, field_name.clone(), value).await
    }

    fn rollback(&mut self) -> Result<()> {
        try_all_mut(self.writers.values_mut(), |w| w.rollback())
    }

    fn pending_docs(&self) -> u64 {
        // An approximation (max across fields), not a true union of
        // pending doc IDs: this is a diagnostic/monitoring value. The
        // correctness-critical boolean is `has_pending_changes`, which is
        // computed precisely above.
        self.writers
            .values()
            .map(|w| w.pending_docs())
            .max()
            .unwrap_or(0)
    }

    fn close(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        let result = try_all_mut(self.writers.values_mut(), |w| w.close());
        self.closed = true;
        result
    }

    fn is_closed(&self) -> bool {
        self.closed || self.writers.values().all(|w| w.is_closed())
    }

    fn optimize(&mut self) -> Result<()> {
        try_all_mut(self.writers.values_mut(), |w| w.optimize())
    }

    fn build_reader(&self) -> Result<Arc<dyn VectorIndexReader>> {
        let mut readers = BTreeMap::new();
        for (name, w) in &self.writers {
            readers.insert(name.clone(), w.build_reader()?);
        }
        Ok(Arc::new(MultiFieldReaderFacade::new(readers)))
    }
}

/// One field's searcher plus the cached geometry needed for fan-out
/// routing (mirrors [`FieldEntry`]).
#[derive(Debug)]
struct SearcherEntry {
    searcher: Box<dyn VectorIndexSearcher>,
    dimension: usize,
    distance_metric: DistanceMetric,
    /// A multi-vector field: rejected when targeted explicitly, never a
    /// fan-out candidate.
    multi_vector: bool,
}

impl SearcherEntry {
    /// Check that a query of `dimension` fits this field, `field_name`
    /// (Issue #1575). A multi-vector field is not checked: its searcher
    /// rejects every query.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] if the dimensions differ.
    fn check_dimension(&self, field_name: &str, dimension: usize) -> Result<()> {
        if !self.multi_vector && self.dimension != dimension {
            return Err(LaurusError::invalid_argument(format!(
                "query vector has dimension {dimension}, but field '{field_name}' has {}",
                self.dimension
            )));
        }
        Ok(())
    }
}

/// Searcher over a [`MultiFieldVectorIndex`]'s per-field sub-searchers.
///
/// A field-targeted query (`request.field_name.is_some()`) is delegated
/// directly to that field's searcher. A field-less query fans out to every
/// field whose configured dimension matches the query vector's, merging
/// results by distance (ascending) when every candidate field shares the
/// same metric, or by similarity (descending) when metrics differ.
///
/// A document present in several candidate fields collapses to a single
/// hit, keeping its best-scoring field (Issue #1343) — so `top_k` counts
/// documents, not `(document, field)` pairs. [`Self::count`] is unaffected
/// and stays per-vector: a document in N fields still counts as N.
#[derive(Debug)]
struct MultiFieldFanoutSearcher {
    fields: BTreeMap<String, SearcherEntry>,
}

impl MultiFieldFanoutSearcher {
    fn new(fields: BTreeMap<String, SearcherEntry>) -> Self {
        Self { fields }
    }

    fn resolve_field(&self, field_name: &str) -> Result<&SearcherEntry> {
        self.fields.get(field_name).ok_or_else(|| {
            LaurusError::invalid_argument(format!(
                "unknown vector field '{field_name}': no index configured for it"
            ))
        })
    }

    /// [`Self::resolve_field`], also checking that a query of `dimension`
    /// fits the field (Issue #1575).
    ///
    /// The engine and the store check the dimension against the live field
    /// configuration before searching. This searcher may still hold a field
    /// that a concurrent `delete_field` or `update_field` has since removed
    /// or changed, so the query is checked again against the field it
    /// actually reaches. A multi-vector field keeps its own rejection.
    fn resolve_field_for(&self, field_name: &str, dimension: usize) -> Result<&SearcherEntry> {
        let entry = self.resolve_field(field_name)?;
        entry.check_dimension(field_name, dimension)?;
        Ok(entry)
    }

    /// Searchable fields whose configured dimension matches `dim`, in
    /// deterministic (field-name-sorted) order. Multi-vector fields are
    /// never candidates.
    fn candidates_for_dimension(&self, dim: usize) -> Vec<&SearcherEntry> {
        self.fields
            .values()
            .filter(|e| e.dimension == dim && !e.multi_vector)
            .collect()
    }

    fn search_fanout(&self, request: &VectorIndexQuery) -> Result<VectorIndexQueryResults> {
        let dim = request.query.data.len();
        let candidates = self.candidates_for_dimension(dim);

        if candidates.is_empty() {
            return Ok(VectorIndexQueryResults::new());
        }
        if candidates.len() == 1 {
            return candidates[0].searcher.search(request);
        }

        let homogeneous_metric = candidates
            .windows(2)
            .all(|w| w[0].distance_metric == w[1].distance_metric);

        let mut merged = VectorIndexQueryResults::new();
        let mut candidates_examined = 0usize;
        let mut search_time_ms = 0f64;
        for entry in &candidates {
            let r = entry.searcher.search(request)?;
            candidates_examined += r.candidates_examined;
            search_time_ms += r.search_time_ms;
            merged.results.extend(r.results);
            merged.query_metadata.extend(r.query_metadata);
        }
        merged.candidates_examined = candidates_examined;
        merged.search_time_ms = search_time_ms;

        if homogeneous_metric {
            merged.sort_by_distance();
        } else {
            merged.sort_by_similarity();
        }
        // Issue #1343: a document present in several candidate fields must
        // count once, not once per field, otherwise `top_k` is cut at
        // (doc_id, field) granularity and the same document can surface
        // twice. The sort above already orders each doc_id's hits
        // best-first — ties break by field name, since `candidates` walks
        // the fields `BTreeMap` in that order and `sort_by` is stable — so
        // keeping the first occurrence per doc_id keeps its best-scoring
        // field.
        let mut seen_doc_ids = std::collections::HashSet::with_capacity(merged.results.len());
        merged.results.retain(|r| seen_doc_ids.insert(r.doc_id));
        merged.take_top_k(request.params.top_k);
        Ok(merged)
    }
}

impl VectorIndexSearcher for MultiFieldFanoutSearcher {
    fn search(&self, request: &VectorIndexQuery) -> Result<VectorIndexQueryResults> {
        match &request.field_name {
            Some(field_name) => self
                .resolve_field_for(field_name, request.query.data.len())?
                .searcher
                .search(request),
            None => self.search_fanout(request),
        }
    }

    fn count(&self, request: VectorIndexQuery) -> Result<u64> {
        if let Some(field_name) = request.field_name.clone() {
            return self
                .resolve_field_for(&field_name, request.query.data.len())?
                .searcher
                .count(request);
        }
        let dim = request.query.data.len();
        let mut total = 0u64;
        for entry in self.candidates_for_dimension(dim) {
            total += entry.searcher.count(request.clone())?;
        }
        Ok(total)
    }

    fn warmup(&mut self) -> Result<()> {
        for entry in self.fields.values_mut() {
            entry.searcher.warmup()?;
        }
        Ok(())
    }

    fn parallel_threshold(&self) -> usize {
        self.fields
            .values()
            .map(|e| e.searcher.parallel_threshold())
            .min()
            .unwrap_or(4)
    }

    fn search_batch_with_threshold(
        &self,
        queries: &[VectorIndexQuery],
        parallel_threshold: usize,
    ) -> Result<Vec<VectorIndexQueryResults>> {
        // Bucket query INDICES by field name (`None` = field-less fan-out),
        // dispatch each field-targeted bucket as one `search_batch_with_threshold`
        // call (preserving per-field batching amortization), then reassemble
        // in the ORIGINAL query order. Order preservation is required:
        // `VectorStore::search_impl` zips this return value against a
        // same-order `query_weights` vector and would silently misattribute
        // scores to the wrong query otherwise.
        let mut buckets: BTreeMap<Option<String>, Vec<usize>> = BTreeMap::new();
        for (i, q) in queries.iter().enumerate() {
            buckets.entry(q.field_name.clone()).or_default().push(i);
        }

        let mut results: Vec<Option<VectorIndexQueryResults>> =
            (0..queries.len()).map(|_| None).collect();

        for (field_name, indices) in buckets {
            match field_name {
                Some(field_name) => {
                    let entry = self.resolve_field(&field_name)?;
                    for &i in &indices {
                        entry.check_dimension(&field_name, queries[i].query.data.len())?;
                    }
                    let bucket_queries: Vec<VectorIndexQuery> =
                        indices.iter().map(|&i| queries[i].clone()).collect();
                    let bucket_results = entry
                        .searcher
                        .search_batch_with_threshold(&bucket_queries, parallel_threshold)?;
                    for (i, r) in indices.into_iter().zip(bucket_results) {
                        results[i] = Some(r);
                    }
                }
                None => {
                    for i in indices {
                        results[i] = Some(self.search_fanout(&queries[i])?);
                    }
                }
            }
        }

        Ok(results
            .into_iter()
            .map(|r| r.expect("every query index is populated by exactly one bucket above"))
            .collect())
    }
}

/// Reader over a [`MultiFieldVectorIndex`]'s per-field sub-readers.
#[derive(Debug)]
struct MultiFieldReaderFacade {
    readers: BTreeMap<String, Arc<dyn VectorIndexReader>>,
}

impl MultiFieldReaderFacade {
    fn new(readers: BTreeMap<String, Arc<dyn VectorIndexReader>>) -> Self {
        Self { readers }
    }
}

impl VectorIndexReader for MultiFieldReaderFacade {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn get_vector(&self, doc_id: u64, field_name: &str) -> Result<Option<Vector>> {
        match self.readers.get(field_name) {
            Some(r) => r.get_vector(doc_id, field_name),
            None => Ok(None),
        }
    }

    fn get_vectors_for_doc(&self, doc_id: u64) -> Result<Vec<(String, Vector)>> {
        let mut out = Vec::new();
        for r in self.readers.values() {
            out.extend(r.get_vectors_for_doc(doc_id)?);
        }
        Ok(out)
    }

    fn get_vectors(&self, doc_ids: &[(u64, String)]) -> Result<Vec<Option<Vector>>> {
        doc_ids
            .iter()
            .map(|(doc_id, field_name)| self.get_vector(*doc_id, field_name))
            .collect()
    }

    fn vector_ids(&self) -> Result<Vec<(u64, String)>> {
        let mut out = Vec::new();
        for r in self.readers.values() {
            out.extend(r.vector_ids()?);
        }
        Ok(out)
    }

    fn doc_ids_for_field(&self, field_name: &str) -> Arc<[u64]> {
        match self.readers.get(field_name) {
            Some(r) => r.doc_ids_for_field(field_name),
            None => Vec::new().into(),
        }
    }

    fn vector_count(&self) -> usize {
        self.readers.values().map(|r| r.vector_count()).sum()
    }

    fn dimension(&self) -> usize {
        // No single dimension generalizes across heterogeneous fields.
        // This is a legacy single-index accessor kept only for trait-object
        // callers that assume one homogeneous index; callers that need a
        // specific field's dimension should use
        // `MultiFieldVectorIndex::field_dimensions` instead. Falls back to
        // the first field in (deterministic, sorted) iteration order.
        self.readers
            .values()
            .next()
            .map(|r| r.dimension())
            .unwrap_or(0)
    }

    fn distance_metric(&self) -> DistanceMetric {
        self.readers
            .values()
            .next()
            .map(|r| r.distance_metric())
            .unwrap_or(DistanceMetric::Cosine)
    }

    fn stats(&self) -> VectorStats {
        let mut vector_count = 0;
        let mut memory_usage = 0;
        let mut build_time_ms = 0;
        for r in self.readers.values() {
            let s = r.stats();
            vector_count += s.vector_count;
            memory_usage += s.memory_usage;
            build_time_ms = build_time_ms.max(s.build_time_ms);
        }
        VectorStats {
            vector_count,
            dimension: self.dimension(),
            memory_usage,
            build_time_ms,
        }
    }

    fn contains_vector(&self, doc_id: u64, field_name: &str) -> bool {
        self.readers
            .get(field_name)
            .map(|r| r.contains_vector(doc_id, field_name))
            .unwrap_or(false)
    }

    fn get_vector_range(
        &self,
        start_doc_id: u64,
        end_doc_id: u64,
    ) -> Result<Vec<(u64, String, Vector)>> {
        let mut out = Vec::new();
        for r in self.readers.values() {
            out.extend(r.get_vector_range(start_doc_id, end_doc_id)?);
        }
        Ok(out)
    }

    fn get_vectors_by_field(&self, field_name: &str) -> Result<Vec<(u64, Vector)>> {
        match self.readers.get(field_name) {
            Some(r) => r.get_vectors_by_field(field_name),
            None => Ok(Vec::new()),
        }
    }

    fn field_names(&self) -> Result<Vec<String>> {
        Ok(self.readers.keys().cloned().collect())
    }

    fn vector_iterator(&self) -> Result<Box<dyn VectorIterator>> {
        let mut all = Vec::new();
        for r in self.readers.values() {
            let mut it = r.vector_iterator()?;
            while let Some(item) = it.next()? {
                all.push(item);
            }
        }
        Ok(Box::new(SimpleVectorIterator::new(all)))
    }

    fn metadata(&self) -> Result<VectorIndexMetadata> {
        Ok(VectorIndexMetadata {
            index_type: "MultiField".to_string(),
            created_at: chrono::Utc::now(),
            modified_at: chrono::Utc::now(),
            version: "1.0".to_string(),
            build_config: serde_json::json!({
                "fields": self.readers.keys().cloned().collect::<Vec<_>>(),
            }),
            custom_metadata: std::collections::HashMap::new(),
        })
    }

    fn validate(&self) -> Result<ValidationReport> {
        let mut errors = Vec::new();
        let mut warnings = Vec::new();
        let mut repair_suggestions = Vec::new();
        for (name, r) in &self.readers {
            let report = r.validate()?;
            errors.extend(report.errors.into_iter().map(|e| format!("[{name}] {e}")));
            warnings.extend(report.warnings.into_iter().map(|w| format!("[{name}] {w}")));
            repair_suggestions.extend(report.repair_suggestions);
        }
        Ok(ValidationReport {
            is_valid: errors.is_empty(),
            errors,
            warnings,
            repair_suggestions,
        })
    }
}

/// Hooks a test can run in the middle of
/// [`MultiFieldVectorIndex::rebuild_field`] and
/// [`MultiFieldVectorIndex::multi_vector_snapshot`], on the thread that set
/// them, to read the field at a fixed point (Issue #1543).
#[cfg(test)]
pub(crate) mod test_hooks {
    use std::cell::RefCell;

    type Hook = Box<dyn FnOnce()>;

    thread_local! {
        static BEFORE_SWAP: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static IN_SNAPSHOT: RefCell<Option<Hook>> = const { RefCell::new(None) };
    }

    /// Run `hook` once, in the next rebuild on this thread, after its merge
    /// has published and before it swaps the field to the rebuilt index.
    pub(crate) fn set_before_swap(hook: impl FnOnce() + 'static) {
        BEFORE_SWAP.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    pub(super) fn run_before_swap() {
        // Taken out before it runs, so a rebuild inside the hook runs none.
        let hook = BEFORE_SWAP.with(|slot| slot.borrow_mut().take());
        if let Some(hook) = hook {
            hook();
        }
    }

    /// Run `hook` once, in the next `multi_vector_snapshot` on this thread,
    /// just before the field's index builds the snapshot.
    pub(crate) fn set_in_snapshot(hook: impl FnOnce() + 'static) {
        IN_SNAPSHOT.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    pub(super) fn run_in_snapshot() {
        let hook = IN_SNAPSHOT.with(|slot| slot.borrow_mut().take());
        if let Some(hook) = hook {
            hook();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    /// A [`VectorIndexWriter`] whose `commit()` always fails, for
    /// exercising [`MultiFieldWriter::commit`]'s "always attempt every
    /// field, never poison" contract without needing a real storage fault.
    #[derive(Debug)]
    struct FailingWriter {
        commit_attempts: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl VectorIndexWriter for FailingWriter {
        fn next_vector_id(&self) -> u64 {
            0
        }
        fn build(&mut self, vectors: Vec<(u64, String, Vector)>) -> Result<()> {
            self.add_vectors(vectors)
        }
        fn add_vectors(&mut self, _vectors: Vec<(u64, String, Vector)>) -> Result<()> {
            Ok(())
        }
        fn finalize(&mut self) -> Result<()> {
            Ok(())
        }
        fn progress(&self) -> f32 {
            1.0
        }
        fn estimated_memory_usage(&self) -> usize {
            0
        }
        fn vectors(&self) -> &[(u64, String, Vector)] {
            &[]
        }
        fn write(&self) -> Result<()> {
            Ok(())
        }
        fn has_storage(&self) -> bool {
            true
        }
        fn delete_document(&mut self, _doc_id: u64) -> Result<()> {
            Ok(())
        }
        fn commit(&mut self) -> Result<()> {
            self.commit_attempts.fetch_add(1, Ordering::SeqCst);
            Err(LaurusError::internal("simulated commit failure"))
        }
        fn rollback(&mut self) -> Result<()> {
            Ok(())
        }
        fn pending_docs(&self) -> u64 {
            0
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
        fn is_closed(&self) -> bool {
            false
        }
        fn build_reader(&self) -> Result<Arc<dyn VectorIndexReader>> {
            Ok(Arc::new(MultiFieldReaderFacade::new(BTreeMap::new())))
        }
    }

    /// A [`VectorIndexWriter`] that always succeeds and counts `commit()`
    /// calls.
    #[derive(Debug)]
    struct SucceedingWriter {
        commit_attempts: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl VectorIndexWriter for SucceedingWriter {
        fn next_vector_id(&self) -> u64 {
            0
        }
        fn build(&mut self, vectors: Vec<(u64, String, Vector)>) -> Result<()> {
            self.add_vectors(vectors)
        }
        fn add_vectors(&mut self, _vectors: Vec<(u64, String, Vector)>) -> Result<()> {
            Ok(())
        }
        fn finalize(&mut self) -> Result<()> {
            Ok(())
        }
        fn progress(&self) -> f32 {
            1.0
        }
        fn estimated_memory_usage(&self) -> usize {
            0
        }
        fn vectors(&self) -> &[(u64, String, Vector)] {
            &[]
        }
        fn write(&self) -> Result<()> {
            Ok(())
        }
        fn has_storage(&self) -> bool {
            true
        }
        fn delete_document(&mut self, _doc_id: u64) -> Result<()> {
            Ok(())
        }
        fn commit(&mut self) -> Result<()> {
            self.commit_attempts.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn rollback(&mut self) -> Result<()> {
            Ok(())
        }
        fn pending_docs(&self) -> u64 {
            0
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
        fn is_closed(&self) -> bool {
            false
        }
        fn build_reader(&self) -> Result<Arc<dyn VectorIndexReader>> {
            Ok(Arc::new(MultiFieldReaderFacade::new(BTreeMap::new())))
        }
    }

    /// Issue #948: `commit()` must always attempt EVERY field (never
    /// short-circuit on the first failure), report the failure to the
    /// caller, and -- critically -- must NOT poison the writer against
    /// further mutation. A caller that keeps buffering new documents on a
    /// writer whose commit just failed and retries later (exactly what
    /// `VectorStore::commit`'s failure-path writer retention does) must
    /// keep working, the same way a single-field writer already does.
    #[test]
    fn commit_always_attempts_every_field_and_never_poisons() {
        let good_commits = Arc::new(AtomicUsize::new(0));
        let bad_commits = Arc::new(AtomicUsize::new(0));

        let mut writers: BTreeMap<String, Box<dyn VectorIndexWriter>> = BTreeMap::new();
        writers.insert(
            "good".to_string(),
            Box::new(SucceedingWriter {
                commit_attempts: good_commits.clone(),
            }),
        );
        writers.insert(
            "bad".to_string(),
            Box::new(FailingWriter {
                commit_attempts: bad_commits.clone(),
            }),
        );

        // No indexes, so the field that committed keeps its writer, and the
        // retry below counts its commits.
        let mut writer = MultiFieldWriter::new(writers, BTreeMap::new());
        let err = writer.commit().unwrap_err();
        assert!(format!("{err:?}").contains("simulated commit failure"));

        // BOTH fields were attempted, not just the one that happened to
        // fail (nor short-circuited after it).
        assert_eq!(good_commits.load(Ordering::SeqCst), 1);
        assert_eq!(bad_commits.load(Ordering::SeqCst), 1);

        // The writer must still accept further mutation after the failed
        // commit -- no poisoning -- and a retry must attempt every field
        // again.
        writer
            .add_vectors(vec![(1, "good".to_string(), Vector::new(vec![0.0]))])
            .unwrap();
        writer.commit().unwrap_err();
        assert_eq!(good_commits.load(Ordering::SeqCst), 2);
        assert_eq!(bad_commits.load(Ordering::SeqCst), 2);
    }

    /// A writer over two Flat fields, `a` and `b`, whose sub-writers lend
    /// their buffered triples through `vectors()`.
    fn flat_fields_writer() -> MultiFieldWriter {
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
        use crate::vector::index::config::FlatIndexConfig;
        use crate::vector::index::flat::writer::FlatIndexWriter;
        use crate::vector::writer::VectorIndexWriterConfig;

        let mut writers: BTreeMap<String, Box<dyn VectorIndexWriter>> = BTreeMap::new();
        for name in ["a", "b"] {
            let storage: Arc<dyn Storage> =
                Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let config = FlatIndexConfig {
                dimension: 2,
                normalize_vectors: false,
                ..Default::default()
            };
            let writer = FlatIndexWriter::with_storage(
                config,
                VectorIndexWriterConfig::default(),
                name.to_string(),
                storage,
            )
            .unwrap();
            writers.insert(name.to_string(), Box::new(writer));
        }
        MultiFieldWriter::new(writers, BTreeMap::new())
    }

    fn v(x: f32) -> Vector {
        Vector::new(vec![x, 0.0])
    }

    #[test]
    fn add_document_vectors_routes_each_field_to_its_own_writer() {
        let mut writer = flat_fields_writer();
        writer
            .add_document_vectors(
                7,
                vec![
                    ("b".to_string(), vec![v(3.0)]),
                    ("a".to_string(), vec![v(1.0), v(2.0)]),
                ],
            )
            .unwrap();

        // The Flat writers take the default implementation, which expands
        // each field into one triple per vector.
        assert_eq!(
            writer.writers["a"].vectors(),
            &[(7, "a".to_string(), v(1.0)), (7, "a".to_string(), v(2.0))]
        );
        assert_eq!(
            writer.writers["b"].vectors(),
            &[(7, "b".to_string(), v(3.0))]
        );
    }

    #[test]
    fn add_document_vectors_rejects_an_unknown_field_before_routing_any() {
        let mut writer = flat_fields_writer();
        let err = writer
            .add_document_vectors(
                7,
                vec![
                    ("a".to_string(), vec![v(1.0)]),
                    ("gone".to_string(), vec![v(2.0)]),
                ],
            )
            .unwrap_err();
        assert!(
            err.to_string().contains("unknown vector field 'gone'"),
            "{err}"
        );
        assert!(writer.writers["a"].vectors().is_empty());
    }

    /// An index with a multi-vector field `tokens` (2 dimensions, Cosine,
    /// pool factor 2) and a Flat field `flat`.
    fn pooling_index() -> (
        MultiFieldVectorIndex,
        crate::vector::index::config::MultiVectorIndexConfig,
    ) {
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
        use crate::vector::index::config::{FlatIndexConfig, MultiVectorIndexConfig};

        let tokens = MultiVectorIndexConfig {
            dimension: 2,
            pool_factor: 2,
            ..MultiVectorIndexConfig::default()
        };
        let configs = BTreeMap::from([
            (
                "tokens".to_string(),
                VectorIndexTypeConfig::MultiVector(tokens.clone()),
            ),
            (
                "flat".to_string(),
                VectorIndexTypeConfig::Flat(FlatIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
        ]);
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index =
            MultiFieldVectorIndex::open_or_create(storage, &configs, tokens.embedder.clone())
                .unwrap();
        (index, tokens)
    }

    #[test]
    fn token_pooling_comes_from_the_fields_own_index() {
        use crate::vector::index::config::MultiVectorIndexConfig;

        let (index, tokens) = pooling_index();
        assert_eq!(
            index.token_pooling("tokens"),
            Some(TokenPooling::new(2, 2, true))
        );
        assert_eq!(index.token_pooling("flat"), None);
        assert_eq!(index.token_pooling("gone"), None);
        index
            .rebuild_field(
                "tokens",
                VectorIndexTypeConfig::MultiVector(MultiVectorIndexConfig {
                    pool_factor: 4,
                    ..tokens
                }),
            )
            .unwrap();
        assert_eq!(
            index.token_pooling("tokens"),
            Some(TokenPooling::new(2, 4, true))
        );
    }

    /// The field's writer receives the vectors pooled in advance, and keeps
    /// them since they were pooled the way it pools.
    #[test]
    fn add_prepared_document_vectors_hands_pooled_vectors_to_the_fields_writer() {
        use crate::vector::core::token_pooling::PooledTokens;

        let (index, _) = pooling_index();
        let raw: Vec<Vector> = (0..5)
            .map(|i| Vector::new(vec![1.0 + i as f32, 0.5]))
            .collect();
        let kept = vec![
            Vector::new(vec![0.25, 0.0]),
            Vector::new(vec![0.0, 0.25]),
            Vector::new(vec![0.125, 0.125]),
        ];
        let mut writer = index.writer().unwrap();
        writer
            .add_prepared_document_vectors(
                1,
                vec![FieldVectors {
                    pooled: Some(PooledTokens::tagged(TokenPooling::new(2, 2, true), 5, kept)),
                    ..FieldVectors::new("tokens", raw)
                }],
            )
            .unwrap();
        writer.commit().unwrap();
        let snapshot = index.multi_vector_snapshot("tokens").unwrap().unwrap();
        assert_eq!(
            snapshot.vectors(1).unwrap().unwrap().into_owned(),
            [0.25, 0.0, 0.0, 0.25, 0.125, 0.125]
        );
    }

    /// Issue #1527: a soft delete since the last `persist_deletions` survives
    /// `rebuild_field`, which drops the document, for every index kind.
    #[test]
    fn rebuild_field_drops_the_documents_deleted_since_the_last_persist() {
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
        use crate::vector::index::config::{
            FlatIndexConfig, HnswIndexConfig, IvfIndexConfig, MultiVectorIndexConfig,
        };

        let configs = BTreeMap::from([
            (
                "flat".to_string(),
                VectorIndexTypeConfig::Flat(FlatIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
            (
                "hnsw".to_string(),
                VectorIndexTypeConfig::HNSW(HnswIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
            (
                "ivf".to_string(),
                VectorIndexTypeConfig::IVF(IvfIndexConfig {
                    dimension: 2,
                    n_clusters: 1,
                    n_probe: 1,
                    ..Default::default()
                }),
            ),
            (
                "monolithic".to_string(),
                VectorIndexTypeConfig::HNSW(HnswIndexConfig {
                    dimension: 2,
                    segmented: false,
                    ..Default::default()
                }),
            ),
            (
                "tokens".to_string(),
                VectorIndexTypeConfig::MultiVector(MultiVectorIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
        ]);
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let embedder = match &configs["tokens"] {
            VectorIndexTypeConfig::MultiVector(config) => config.embedder.clone(),
            _ => unreachable!(),
        };
        let index =
            MultiFieldVectorIndex::open_or_create(storage.clone(), &configs, embedder).unwrap();
        let mut writer = index.writer().unwrap();
        for doc_id in 1..=3u64 {
            let x = doc_id as f32;
            let fields = configs
                .keys()
                .map(|name| {
                    let vectors = if name == "tokens" {
                        vec![v(x), Vector::new(vec![0.0, x])]
                    } else {
                        vec![Vector::new(vec![x, 1.0])]
                    };
                    (name.clone(), vectors)
                })
                .collect();
            writer.add_document_vectors(doc_id, fields).unwrap();
        }
        writer.commit().unwrap();
        drop(writer);
        index.persist_deletions().unwrap();

        index.soft_delete_document(2).unwrap();
        let mut failures = Vec::new();
        for (name, config) in &configs {
            index.rebuild_field(name, config.clone()).unwrap();
            let present = |doc_id| {
                if name == "tokens" {
                    let snapshot = index.multi_vector_snapshot(name).unwrap().unwrap();
                    snapshot.vectors(doc_id).unwrap().is_some()
                } else {
                    let reader = index.reader().unwrap();
                    reader.get_vector(doc_id, name).unwrap().is_some()
                }
            };
            if present(2) {
                failures.push(format!("{name}: deleted doc 2 came back"));
            }
            if !present(1) || !present(3) {
                failures.push(format!("{name}: a live document is gone"));
            }
            if storage.file_exists(&format!("{name}/{SUB_INDEX_NAME}.delmap")) {
                failures.push(format!("{name}: the reclaimed mark is still on storage"));
            }
        }
        if index.stats().unwrap().deleted_count != 0 {
            failures.push("a reclaimed mark is still counted".to_string());
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// A [`Storage`] over `inner` that fails `delete_file` of a `.delmap`
    /// while armed, and counts those failures (Issue #1538).
    #[derive(Debug)]
    struct FailingDelmapDelete {
        inner: Arc<dyn Storage>,
        armed: AtomicBool,
        failures: AtomicUsize,
    }

    impl Storage for FailingDelmapDelete {
        fn loading_mode(&self) -> crate::storage::LoadingMode {
            self.inner.loading_mode()
        }
        fn open_input(&self, name: &str) -> Result<Box<dyn crate::storage::StorageInput>> {
            self.inner.open_input(name)
        }
        fn create_output(&self, name: &str) -> Result<Box<dyn crate::storage::StorageOutput>> {
            self.inner.create_output(name)
        }
        fn create_output_append(
            &self,
            name: &str,
        ) -> Result<Box<dyn crate::storage::StorageOutput>> {
            self.inner.create_output_append(name)
        }
        fn file_exists(&self, name: &str) -> bool {
            self.inner.file_exists(name)
        }
        fn delete_file(&self, name: &str) -> Result<()> {
            if self.armed.load(Ordering::SeqCst) && name.ends_with(".delmap") {
                self.failures.fetch_add(1, Ordering::SeqCst);
                return Err(LaurusError::storage(format!(
                    "injected failure deleting {name}"
                )));
            }
            self.inner.delete_file(name)
        }
        fn list_files(&self) -> Result<Vec<String>> {
            self.inner.list_files()
        }
        fn file_size(&self, name: &str) -> Result<u64> {
            self.inner.file_size(name)
        }
        fn metadata(&self, name: &str) -> Result<crate::storage::FileMetadata> {
            self.inner.metadata(name)
        }
        fn rename_file(&self, old_name: &str, new_name: &str) -> Result<()> {
            self.inner.rename_file(old_name, new_name)
        }
        fn create_temp_output(
            &self,
            prefix: &str,
        ) -> Result<(String, Box<dyn crate::storage::StorageOutput>)> {
            self.inner.create_temp_output(prefix)
        }
        fn sync(&self) -> Result<()> {
            self.inner.sync()
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    /// Record in `failures` when field `name` of `index` finds the deleted
    /// doc 2, misses doc 1 or 3, or cannot be read.
    fn check_rebuilt_documents(
        index: &MultiFieldVectorIndex,
        name: &str,
        when: &str,
        failures: &mut Vec<String>,
    ) {
        let present = |doc_id| -> Result<bool> {
            if name == "tokens" {
                let snapshot = index
                    .multi_vector_snapshot(name)?
                    .ok_or_else(|| LaurusError::internal("no multi-vector snapshot"))?;
                Ok(snapshot.vectors(doc_id)?.is_some())
            } else {
                Ok(index.reader()?.get_vector(doc_id, name)?.is_some())
            }
        };
        for (doc_id, live) in [(1, true), (2, false), (3, true)] {
            match present(doc_id) {
                Ok(found) if found == live => {}
                Ok(found) => failures.push(format!(
                    "{name} {when}: doc {doc_id} is found: {found}, expected: {live}"
                )),
                Err(e) => failures.push(format!("{name} {when}: reading doc {doc_id} failed: {e}")),
            }
        }
    }

    /// Issue #1538: once the rebuild's merge has published, the field uses
    /// the rebuilt index, and the call succeeds, even when forgetting the
    /// deletion marks of the documents the merge dropped fails. The old
    /// index lists the source segments, whose files the merge deleted.
    #[test]
    fn rebuild_field_keeps_the_rebuilt_index_when_forgetting_deletions_fails() {
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
        use crate::vector::index::config::{
            FlatIndexConfig, HnswIndexConfig, IvfIndexConfig, MultiVectorIndexConfig,
        };

        // One index per kind: reading another field before the rebuild
        // would cache the old index's readers, which hide a missing file.
        let cases = [
            (
                "flat",
                VectorIndexTypeConfig::Flat(FlatIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
            (
                "hnsw",
                VectorIndexTypeConfig::HNSW(HnswIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
            (
                "ivf",
                VectorIndexTypeConfig::IVF(IvfIndexConfig {
                    dimension: 2,
                    n_clusters: 1,
                    n_probe: 1,
                    ..Default::default()
                }),
            ),
            (
                "tokens",
                VectorIndexTypeConfig::MultiVector(MultiVectorIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
        ];
        let embedder = MultiVectorIndexConfig::default().embedder;
        let mut failures = Vec::new();
        for (name, config) in cases {
            let failing = Arc::new(FailingDelmapDelete {
                inner: Arc::new(MemoryStorage::new(MemoryStorageConfig::default())),
                armed: AtomicBool::new(false),
                failures: AtomicUsize::new(0),
            });
            let storage: Arc<dyn Storage> = failing.clone();
            let configs = BTreeMap::from([(name.to_string(), config.clone())]);
            let index =
                MultiFieldVectorIndex::open_or_create(storage.clone(), &configs, embedder.clone())
                    .unwrap();
            let mut writer = index.writer().unwrap();
            for doc_id in 1..=3u64 {
                let x = doc_id as f32;
                let vectors = if name == "tokens" {
                    vec![v(x), Vector::new(vec![0.0, x])]
                } else {
                    vec![Vector::new(vec![x, 1.0])]
                };
                writer
                    .add_document_vectors(doc_id, vec![(name.to_string(), vectors)])
                    .unwrap();
            }
            writer.commit().unwrap();
            drop(writer);
            index.persist_deletions().unwrap();
            index.soft_delete_document(2).unwrap();

            failing.armed.store(true, Ordering::SeqCst);
            let rebuilt = index.rebuild_field(name, config.clone());
            failing.armed.store(false, Ordering::SeqCst);
            if let Err(e) = rebuilt {
                failures.push(format!("{name}: the rebuild failed: {e}"));
            }
            if failing.failures.load(Ordering::SeqCst) == 0 {
                failures.push(format!("{name}: the injected failure was not hit"));
            }
            check_rebuilt_documents(&index, name, "after the rebuild", &mut failures);

            // The marks the failure left are on storage too, and hide nothing
            // more after a reopen.
            let reopened =
                MultiFieldVectorIndex::open_or_create(storage.clone(), &configs, embedder.clone())
                    .unwrap();
            check_rebuilt_documents(&reopened, name, "after a reopen", &mut failures);
            drop(reopened);

            // The next full merge forgets them.
            if let Err(e) = index.optimize() {
                failures.push(format!("{name}: the next optimize failed: {e}"));
            }
            check_rebuilt_documents(&index, name, "after the next optimize", &mut failures);
            if index.stats().unwrap().deleted_count != 0 {
                failures.push(format!(
                    "{name}: a mark is still counted after the next optimize"
                ));
            }
            if storage.file_exists(&format!("{name}/{SUB_INDEX_NAME}.delmap")) {
                failures.push(format!(
                    "{name}: a mark is still on storage after the next optimize"
                ));
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// Issue #1816: a purge that fails part way leaves a field that opens,
    /// empty, under the config it had. A Destructive update purges the field
    /// before the engine saves the new schema, so the schema still names the
    /// field when the purge fails, as it can on Windows for a file in use.
    /// The purge writes an empty manifest before it deletes the field's
    /// files, and deletes the manifest last, so whichever deletion fails,
    /// the open finds a manifest that names nothing and sweeps the files
    /// left. Deleting in listing order could leave segment files without a
    /// manifest, which the open refuses as a lost manifest, or a manifest
    /// that names deleted files.
    #[test]
    fn a_purge_that_fails_part_way_leaves_a_field_that_opens_empty() {
        use crate::storage::manifest::test_support::FailOn;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
        use crate::vector::index::config::{
            FlatIndexConfig, HnswIndexConfig, IvfIndexConfig, MultiVectorIndexConfig,
        };

        let kinds = [
            (
                "flat",
                VectorIndexTypeConfig::Flat(FlatIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
            (
                "hnsw",
                VectorIndexTypeConfig::HNSW(HnswIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
            (
                "ivf",
                VectorIndexTypeConfig::IVF(IvfIndexConfig {
                    dimension: 2,
                    n_clusters: 1,
                    n_probe: 1,
                    ..Default::default()
                }),
            ),
            (
                "tokens",
                VectorIndexTypeConfig::MultiVector(MultiVectorIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
        ];
        let embedder = MultiVectorIndexConfig::default().embedder;
        let mut failures = Vec::new();
        for (name, config) in kinds {
            for target in ["segments.json", "segment_"] {
                let case = format!("{name}, failing to delete {target}");
                let inner: Arc<dyn Storage> =
                    Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
                let failing = Arc::new(FailOn::delete(inner.clone(), target));
                failing.armed.store(false, Ordering::SeqCst);
                let storage: Arc<dyn Storage> = failing.clone();
                let configs = BTreeMap::from([(name.to_string(), config.clone())]);
                let index = MultiFieldVectorIndex::open_or_create(
                    storage.clone(),
                    &configs,
                    embedder.clone(),
                )
                .unwrap();
                let mut writer = index.writer().unwrap();
                for doc_id in 1..=3u64 {
                    let x = doc_id as f32;
                    let vectors = if name == "tokens" {
                        vec![v(x), Vector::new(vec![0.0, x])]
                    } else {
                        vec![Vector::new(vec![x, 1.0])]
                    };
                    writer
                        .add_document_vectors(doc_id, vec![(name.to_string(), vectors)])
                        .unwrap();
                }
                writer.commit().unwrap();
                drop(writer);
                index.persist_deletions().unwrap();

                failing.armed.store(true, Ordering::SeqCst);
                let purged = index.remove_field(name, true);
                failing.armed.store(false, Ordering::SeqCst);
                if purged.is_ok() || failing.failures.load(Ordering::SeqCst) == 0 {
                    failures.push(format!("{case}: the purge must fail: {purged:?}"));
                    continue;
                }
                drop(index);

                let reopened = match MultiFieldVectorIndex::open_or_create(
                    storage.clone(),
                    &configs,
                    embedder.clone(),
                ) {
                    Ok(index) => index,
                    Err(e) => {
                        failures.push(format!("{case}: the field does not open: {e}"));
                        continue;
                    }
                };
                let found = |doc_id| -> Result<bool> {
                    if name == "tokens" {
                        let snapshot = reopened
                            .multi_vector_snapshot(name)?
                            .ok_or_else(|| LaurusError::internal("no multi-vector snapshot"))?;
                        Ok(snapshot.vectors(doc_id)?.is_some())
                    } else {
                        Ok(reopened.reader()?.get_vector(doc_id, name)?.is_some())
                    }
                };
                for doc_id in 1..=3u64 {
                    match found(doc_id) {
                        Ok(false) => {}
                        other => failures.push(format!("{case}: doc {doc_id} is found: {other:?}")),
                    }
                }
                let left = segment_ids(&inner, name);
                if !left.is_empty() {
                    failures.push(format!("{case}: the files of {left:?} are left"));
                }
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// Issue #1488: a field can be merged and purged while a reader of it
    /// maps its segments, and the reader keeps reading them. A reader built
    /// over a `FileStorage` with mmap (`Lazy` loading) keeps each segment's
    /// input for its lifetime: Flat, HNSW and IVF read their int8 rows in
    /// place, as an HNSW field with a rerank sidecar reads the sidecar's
    /// rows (Issue #1853), and a MultiVector segment reader keeps the whole
    /// file. The
    /// merge of `optimize` then deletes the files of the segments it
    /// replaced, and a purge, as a Destructive update runs it before the
    /// field is added again, deletes every file of the field. On Windows
    /// this relies on NTFS letting a mapped file be deleted.
    #[test]
    fn a_field_whose_readers_map_its_segments_can_be_merged_and_purged() {
        use crate::storage::file::{FileStorage, FileStorageConfig};
        use crate::vector::core::rerank::RerankStorageKind;
        use crate::vector::index::config::{
            FlatIndexConfig, HnswIndexConfig, IvfIndexConfig, MultiVectorIndexConfig,
        };

        let kinds = [
            (
                "flat",
                VectorIndexTypeConfig::Flat(FlatIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
            (
                "hnsw",
                VectorIndexTypeConfig::HNSW(HnswIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
            // With a rerank sidecar, which a `Lazy` reader maps too (Issue
            // #1853): the merge and the purge delete it while it is mapped.
            (
                "hnsw_rerank",
                VectorIndexTypeConfig::HNSW(HnswIndexConfig {
                    dimension: 2,
                    rerank_storage: Some(RerankStorageKind::F32),
                    ..Default::default()
                }),
            ),
            (
                "ivf",
                VectorIndexTypeConfig::IVF(IvfIndexConfig {
                    dimension: 2,
                    n_clusters: 1,
                    n_probe: 1,
                    ..Default::default()
                }),
            ),
            (
                "tokens",
                VectorIndexTypeConfig::MultiVector(MultiVectorIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
        ];
        let embedder = MultiVectorIndexConfig::default().embedder;
        let mut failures = Vec::new();
        for (name, config) in kinds {
            let dir = tempfile::TempDir::new().unwrap();
            let mut storage_config = FileStorageConfig::new(dir.path());
            storage_config.use_mmap = true;
            let storage: Arc<dyn Storage> =
                Arc::new(FileStorage::new(dir.path(), storage_config).unwrap());
            assert_eq!(
                storage.loading_mode(),
                crate::storage::LoadingMode::Lazy,
                "the readers must map their segments"
            );
            let configs = BTreeMap::from([(name.to_string(), config.clone())]);
            let index =
                MultiFieldVectorIndex::open_or_create(storage.clone(), &configs, embedder.clone())
                    .unwrap();
            for docs in [1..=3u64, 4..=6] {
                let mut writer = index.writer().unwrap();
                for doc_id in docs {
                    let x = doc_id as f32;
                    let vectors = if name == "tokens" {
                        vec![v(x), Vector::new(vec![0.0, x])]
                    } else {
                        vec![Vector::new(vec![x, 1.0])]
                    };
                    writer
                        .add_document_vectors(doc_id, vec![(name.to_string(), vectors)])
                        .unwrap();
                }
                writer.commit().unwrap();
            }
            let sources = segment_ids(&storage, name);
            if sources.len() != 2 {
                failures.push(format!("{name}: two commits made the segments {sources:?}"));
                continue;
            }

            // Reads every document through `reader`, or a snapshot taken
            // now for a MultiVector field.
            let kept_reader = index.reader().unwrap();
            let kept_snapshot = index.multi_vector_snapshot(name).unwrap();
            let kept_reads = |doc_id| -> Result<bool> {
                match &kept_snapshot {
                    Some(snapshot) => Ok(snapshot.vectors(doc_id)?.is_some()),
                    None => Ok(kept_reader.get_vector(doc_id, name)?.is_some()),
                }
            };
            let new_reads = |doc_id| -> Result<bool> {
                if name == "tokens" {
                    let snapshot = index
                        .multi_vector_snapshot(name)?
                        .ok_or_else(|| LaurusError::internal("no multi-vector snapshot"))?;
                    Ok(snapshot.vectors(doc_id)?.is_some())
                } else {
                    Ok(index.reader()?.get_vector(doc_id, name)?.is_some())
                }
            };
            /// Record in `failures` each document of 1 to 6 that `reads`
            /// does not find as `live` says.
            fn check(
                failures: &mut Vec<String>,
                name: &str,
                when: &str,
                reads: &dyn Fn(u64) -> Result<bool>,
                live: bool,
            ) {
                for doc_id in 1..=6u64 {
                    match reads(doc_id) {
                        Ok(found) if found == live => {}
                        other => failures.push(format!(
                            "{name}, {when}: doc {doc_id} is found: {other:?}, expected: {live}"
                        )),
                    }
                }
            }
            check(
                &mut failures,
                name,
                "the kept reader before the merge",
                &kept_reads,
                true,
            );

            if let Err(e) = index.optimize() {
                failures.push(format!("{name}: the merge failed: {e}"));
                continue;
            }
            let merged = segment_ids(&storage, name);
            if merged.len() != 1 || !merged.is_disjoint(&sources) {
                failures.push(format!(
                    "{name}: after the merge the segments are {merged:?}, from {sources:?}"
                ));
            }
            check(
                &mut failures,
                name,
                "the kept reader after the merge",
                &kept_reads,
                true,
            );
            check(
                &mut failures,
                name,
                "a new reader after the merge",
                &new_reads,
                true,
            );

            if let Err(e) = index.remove_field(name, true) {
                failures.push(format!("{name}: the purge failed: {e}"));
                continue;
            }
            if let Err(e) = index.add_field(name, config.clone()) {
                failures.push(format!("{name}: the re-add failed: {e}"));
                continue;
            }
            let left = segment_ids(&storage, name);
            if !left.is_empty() {
                failures.push(format!("{name}: the purge left the files of {left:?}"));
            }
            check(
                &mut failures,
                name,
                "the kept reader after the purge",
                &kept_reads,
                true,
            );
            check(
                &mut failures,
                name,
                "the field added again",
                &new_reads,
                false,
            );
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// The ids of the segments that have files in field `name`'s directory.
    fn segment_ids(storage: &Arc<dyn Storage>, name: &str) -> BTreeSet<String> {
        PrefixedStorage::new(name.to_string(), storage.clone())
            .list_files()
            .unwrap()
            .into_iter()
            .filter(|file| file.starts_with("segment_"))
            .map(|file| file.split('.').next().unwrap_or_default().to_string())
            .collect()
    }

    /// Issue #1543: a read of a field while it is rebuilt, after the
    /// rebuild's merge has published and before the field uses the rebuilt
    /// index, sees the field as it was. The old index lists the source
    /// segments, and an index reopened over the field has loaded neither
    /// their readers nor the deletion marks, so the read loads both from
    /// storage: the sources' files must still be there, and the marks must
    /// still name the documents the merge dropped. Once the rebuild returns,
    /// the sources' files are gone. So it is when the field is rebuilt as
    /// another kind (Issue #1579), whose index reads the sources too.
    #[test]
    fn a_read_before_a_rebuild_swaps_the_field_sees_the_field_as_it_was() {
        use std::cell::{Cell, RefCell};
        use std::rc::Rc;

        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
        use crate::vector::index::config::{
            FlatIndexConfig, HnswIndexConfig, IvfIndexConfig, MultiVectorIndexConfig,
        };

        let cases = [
            (
                "flat",
                VectorIndexTypeConfig::Flat(FlatIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
            (
                "hnsw",
                VectorIndexTypeConfig::HNSW(HnswIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
            (
                "ivf",
                VectorIndexTypeConfig::IVF(IvfIndexConfig {
                    dimension: 2,
                    n_clusters: 1,
                    n_probe: 1,
                    ..Default::default()
                }),
            ),
            (
                "tokens",
                VectorIndexTypeConfig::MultiVector(MultiVectorIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
        ];
        // Every kind as itself, and the three that read each other as one
        // another.
        let rebuilds: Vec<_> = cases
            .iter()
            .flat_map(|(name, before)| {
                cases
                    .iter()
                    .filter(move |(after, _)| {
                        after == name || (*after != "tokens" && *name != "tokens")
                    })
                    .map(move |(_, after)| (*name, before.clone(), after.clone()))
            })
            .collect();
        assert_eq!(rebuilds.len(), 10);
        let embedder = MultiVectorIndexConfig::default().embedder;
        let failures = Rc::new(RefCell::new(Vec::new()));
        for (name, config, rebuilt_as) in rebuilds {
            let storage: Arc<dyn Storage> =
                Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let configs = BTreeMap::from([(name.to_string(), config.clone())]);
            {
                let index = MultiFieldVectorIndex::open_or_create(
                    storage.clone(),
                    &configs,
                    embedder.clone(),
                )
                .unwrap();
                let mut writer = index.writer().unwrap();
                for doc_id in 1..=3u64 {
                    let x = doc_id as f32;
                    let vectors = if name == "tokens" {
                        vec![v(x), Vector::new(vec![0.0, x])]
                    } else {
                        vec![Vector::new(vec![x, 1.0])]
                    };
                    writer
                        .add_document_vectors(doc_id, vec![(name.to_string(), vectors)])
                        .unwrap();
                }
                writer.commit().unwrap();
                drop(writer);
                index.soft_delete_document(2).unwrap();
                index.persist_deletions().unwrap();
            }
            let sources = segment_ids(&storage, name);
            if sources.is_empty() {
                failures
                    .borrow_mut()
                    .push(format!("{name}: no segment before the rebuild"));
                continue;
            }

            let index = Arc::new(
                MultiFieldVectorIndex::open_or_create(storage.clone(), &configs, embedder.clone())
                    .unwrap(),
            );
            let ran = Rc::new(Cell::new(false));
            {
                let index = Arc::clone(&index);
                let failures = Rc::clone(&failures);
                let ran = Rc::clone(&ran);
                test_hooks::set_before_swap(move || {
                    ran.set(true);
                    let mut failures = failures.borrow_mut();
                    check_rebuilt_documents(&index, name, "before the swap", &mut failures);
                    if name == "tokens" {
                        return;
                    }
                    let query = VectorIndexQuery::new(Vector::new(vec![1.0, 1.0]))
                        .field_name(name.to_string())
                        .top_k(10);
                    match index
                        .searcher()
                        .and_then(|searcher| searcher.search(&query))
                    {
                        Ok(results) => {
                            let ids: Vec<u64> = results.results.iter().map(|r| r.doc_id).collect();
                            if ids.is_empty() || ids.iter().any(|id| *id != 1 && *id != 3) {
                                failures.push(format!(
                                    "{name} before the swap: the search returned {ids:?}, \
                                     expected docs among 1 and 3"
                                ));
                            }
                        }
                        Err(e) => {
                            failures.push(format!("{name} before the swap: the search failed: {e}"))
                        }
                    }
                });
            }
            if let Err(e) = index.rebuild_field(name, rebuilt_as) {
                failures
                    .borrow_mut()
                    .push(format!("{name}: the rebuild failed: {e}"));
            }
            if !ran.get() {
                failures
                    .borrow_mut()
                    .push(format!("{name}: the hook before the swap did not run"));
            }
            let rebuilt = segment_ids(&storage, name);
            if rebuilt.len() != 1 || !rebuilt.is_disjoint(&sources) {
                failures.borrow_mut().push(format!(
                    "{name}: segments {sources:?} before the rebuild and {rebuilt:?} after it, \
                     expected one new segment only"
                ));
            }
            check_rebuilt_documents(
                &index,
                name,
                "after the rebuild",
                &mut failures.borrow_mut(),
            );
        }
        let failures = failures.borrow();
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// Issue #1543: `multi_vector_snapshot` builds the snapshot while it
    /// holds the `fields` read lock, so a rebuild cannot swap the field, and
    /// then delete the replaced segments' files, while the snapshot loads
    /// them.
    #[test]
    fn multi_vector_snapshot_reads_under_the_fields_lock() {
        use std::cell::Cell;
        use std::rc::Rc;

        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
        use crate::vector::index::config::MultiVectorIndexConfig;

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = MultiVectorIndexConfig {
            dimension: 2,
            ..Default::default()
        };
        let embedder = config.embedder.clone();
        let configs = BTreeMap::from([(
            "tokens".to_string(),
            VectorIndexTypeConfig::MultiVector(config),
        )]);
        let index =
            Arc::new(MultiFieldVectorIndex::open_or_create(storage, &configs, embedder).unwrap());
        let mut writer = index.writer().unwrap();
        writer
            .add_document_vectors(1, vec![("tokens".to_string(), vec![v(1.0)])])
            .unwrap();
        writer.commit().unwrap();
        drop(writer);

        let swap_blocked = Rc::new(Cell::new(None));
        {
            let index = Arc::clone(&index);
            let swap_blocked = Rc::clone(&swap_blocked);
            test_hooks::set_in_snapshot(move || {
                swap_blocked.set(Some(index.fields.try_write().is_none()));
            });
        }
        let snapshot = index.multi_vector_snapshot("tokens").unwrap().unwrap();
        assert!(snapshot.vectors(1).unwrap().is_some());
        assert_eq!(
            swap_blocked.get(),
            Some(true),
            "a swap could take the fields lock while the snapshot was built"
        );
    }

    /// A searcher that answers every query with no hits.
    #[derive(Debug)]
    struct EmptySearcher;

    impl VectorIndexSearcher for EmptySearcher {
        fn search(&self, _request: &VectorIndexQuery) -> Result<VectorIndexQueryResults> {
            Ok(VectorIndexQueryResults::new())
        }
        fn count(&self, _request: VectorIndexQuery) -> Result<u64> {
            Ok(0)
        }
    }

    /// Issue #1575: a query naming a field is checked against the dimension
    /// of the field it reaches in this searcher, which can be older than
    /// the field configuration the store checked it against (a concurrent
    /// `delete_field` or `update_field`). A field-less query and a
    /// multi-vector field are not checked here.
    #[test]
    fn fanout_searcher_rejects_a_query_of_another_dimension_than_its_field() {
        let entry = |dimension, multi_vector| SearcherEntry {
            searcher: Box::new(EmptySearcher),
            dimension,
            distance_metric: DistanceMetric::Cosine,
            multi_vector,
        };
        let searcher = MultiFieldFanoutSearcher::new(BTreeMap::from([
            ("a".to_string(), entry(2, false)),
            ("tokens".to_string(), entry(4, true)),
        ]));
        let query = |dimension: usize, field: Option<&str>| {
            let query = VectorIndexQuery::new(Vector::new(vec![1.0; dimension]));
            match field {
                Some(field) => query.field_name(field.to_string()),
                None => query,
            }
        };
        let rejected = |result: Result<()>, dimension: usize| {
            matches!(
                result,
                Err(LaurusError::InvalidArgument(m))
                    if m == format!("query vector has dimension {dimension}, but field 'a' has 2")
            )
        };

        // A shorter and a longer query.
        let mut accepted = Vec::new();
        for dimension in [1, 3] {
            if !rejected(
                searcher.search(&query(dimension, Some("a"))).map(|_| ()),
                dimension,
            ) {
                accepted.push(format!("search {dimension}"));
            }
            if !rejected(
                searcher.count(query(dimension, Some("a"))).map(|_| ()),
                dimension,
            ) {
                accepted.push(format!("count {dimension}"));
            }
            let batch = [query(2, Some("a")), query(dimension, Some("a"))];
            if !rejected(
                searcher.search_batch_with_threshold(&batch, 4).map(|_| ()),
                dimension,
            ) {
                accepted.push(format!("search_batch_with_threshold {dimension}"));
            }
        }
        assert!(accepted.is_empty(), "not rejected: {accepted:?}");

        searcher.search(&query(2, Some("a"))).unwrap();
        searcher.search(&query(3, None)).unwrap();
        searcher.search(&query(5, Some("tokens"))).unwrap();
    }

    /// Issue #1542: a merge whose `segments.json` sync fails after the
    /// rename is published, so a rebuild keeps the rebuilt index and
    /// succeeds, and `optimize_until_published` reports the failure as one
    /// after the publish. The deleted doc 2 stays hidden in process and
    /// after a reopen, both when the reopen reads the published manifest
    /// and when a crash brings back the previous one: the merge keeps the
    /// sources' files and the deletion marks.
    #[test]
    fn a_merge_whose_manifest_sync_fails_is_published() {
        use crate::storage::manifest::test_support::{FailSyncAfterRename, read_file, write_file};
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
        use crate::vector::index::config::{
            FlatIndexConfig, HnswIndexConfig, IvfIndexConfig, MultiVectorIndexConfig,
        };

        let cases = [
            (
                "flat",
                VectorIndexTypeConfig::Flat(FlatIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
            (
                "hnsw",
                VectorIndexTypeConfig::HNSW(HnswIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
            (
                "ivf",
                VectorIndexTypeConfig::IVF(IvfIndexConfig {
                    dimension: 2,
                    n_clusters: 1,
                    n_probe: 1,
                    ..Default::default()
                }),
            ),
            (
                "tokens",
                VectorIndexTypeConfig::MultiVector(MultiVectorIndexConfig {
                    dimension: 2,
                    ..Default::default()
                }),
            ),
        ];
        let embedder = MultiVectorIndexConfig::default().embedder;
        let mut failures = Vec::new();
        for (name, config) in cases {
            for rebuild in [true, false] {
                for crash in [false, true] {
                    let case = format!(
                        "{} with crash: {crash}",
                        if rebuild { "rebuild_field" } else { "optimize" }
                    );
                    let inner: Arc<dyn Storage> =
                        Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
                    let failing =
                        Arc::new(FailSyncAfterRename::new(inner.clone(), "segments.json"));
                    let storage: Arc<dyn Storage> = failing.clone();
                    let configs = BTreeMap::from([(name.to_string(), config.clone())]);
                    let index = MultiFieldVectorIndex::open_or_create(
                        storage.clone(),
                        &configs,
                        embedder.clone(),
                    )
                    .unwrap();
                    let mut writer = index.writer().unwrap();
                    for doc_id in 1..=3u64 {
                        let x = doc_id as f32;
                        let vectors = if name == "tokens" {
                            vec![v(x), Vector::new(vec![0.0, x])]
                        } else {
                            vec![Vector::new(vec![x, 1.0])]
                        };
                        writer
                            .add_document_vectors(doc_id, vec![(name.to_string(), vectors)])
                            .unwrap();
                    }
                    writer.commit().unwrap();
                    drop(writer);
                    index.soft_delete_document(2).unwrap();
                    // A committed delete: its mark is on storage, as a
                    // crash after the merge finds it.
                    index.persist_deletions().unwrap();
                    let manifests: Vec<String> = inner
                        .list_files()
                        .unwrap()
                        .into_iter()
                        .filter(|file| file.ends_with("segments.json"))
                        .collect();
                    let [manifest] = manifests.as_slice() else {
                        panic!("{name}: one manifest expected: {manifests:?}");
                    };
                    let previous_manifest = read_file(inner.as_ref(), manifest);

                    failing.armed.store(true, Ordering::SeqCst);
                    if rebuild {
                        if let Err(e) = index.rebuild_field(name, config.clone()) {
                            failures.push(format!("{name} {case}: the rebuild failed: {e}"));
                        }
                    } else {
                        let field = index.fields.read()[name].index.clone();
                        match field.optimize_until_published() {
                            Ok(Some(e)) if e.to_string().contains("injected sync failure") => {}
                            outcome => failures.push(format!(
                                "{name} {case}: expected the sync failure after the publish, \
                                 got {outcome:?}"
                            )),
                        }
                    }
                    failing.armed.store(false, Ordering::SeqCst);
                    if failing.failures.load(Ordering::SeqCst) == 0 {
                        failures.push(format!("{name} {case}: the sync failure was not hit"));
                    }
                    check_rebuilt_documents(&index, name, &case, &mut failures);

                    if crash {
                        write_file(inner.as_ref(), manifest, &previous_manifest);
                    }
                    let reopened = MultiFieldVectorIndex::open_or_create(
                        inner.clone(),
                        &configs,
                        embedder.clone(),
                    )
                    .unwrap();
                    check_rebuilt_documents(
                        &reopened,
                        name,
                        &format!("{case}, after a reopen"),
                        &mut failures,
                    );
                }
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }
}
