//! Inverted index writer implementation.
//!
//! This module provides the writer for building inverted indexes in schema-less mode.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use ahash::{AHashMap, AHashSet};
use roaring::RoaringTreemap;

use crate::analysis::analyzer::analyzer::Analyzer;
use crate::analysis::analyzer::per_field::PerFieldAnalyzer;
use crate::analysis::analyzer::standard::StandardAnalyzer;
use crate::analysis::token::{Token, TokenPositions, flatten_token_graph};
use crate::data::DataValue;
use crate::error::{LaurusError, Result};
use crate::lexical::core::analyzed::{
    AnalyzedDocument, AnalyzedTerm, BufferedDocument, TermReading, field_length_from_terms,
};
use crate::lexical::core::document::Document;

use crate::lexical::core::field::FieldOption;
use crate::lexical::index::inverted::IndexMetadata;
use crate::lexical::index::inverted::core::posting::{Posting, TermPostingIndex};
use crate::lexical::index::inverted::core::posting_blocks::EncodeScratch;
use crate::lexical::index::inverted::point_columns::{PointColumn, PointColumns};
use crate::lexical::index::inverted::reader::SegmentReader;
use crate::lexical::index::inverted::segment::{Membership, SegmentInfo};
use crate::lexical::index::structures::bkd_tree::BKDWriter;
use crate::lexical::index::structures::dictionary::{TermDictionaryBuilder, TermInfo};
use crate::lexical::index::structures::doc_id_set::{
    DOC_ID_SET_SUFFIX, load_segment_doc_ids, write_doc_id_set,
};
use crate::lexical::index::structures::doc_values;
use crate::lexical::index::structures::highlight_offsets::{
    HIGHLIGHT_OFFSETS_SUFFIX, HighlightOffsetsBuilder, RecordEncoder,
};
use crate::lexical::index::structures::norms::{NormsBuilder, TermTotals};
use crate::lexical::index::structures::readings::{
    READINGS_SUFFIX, ReadingCounts, ReadingsReader, term_readings,
};
use crate::lexical::writer::{FieldAnalyzer, LexicalIndexWriter};

use crate::storage::Storage;
use crate::storage::structured::StructWriter;

// ============================================================================
// Inverted index writer implementation
// ============================================================================

/// Default [`InvertedIndexWriterConfig::max_buffered_docs`], shared with
/// `InvertedIndexConfig` so the index-level default cannot drift from the
/// writer's (Issue #1200).
pub(crate) const DEFAULT_MAX_BUFFERED_DOCS: usize = 10_000;

/// Default [`InvertedIndexWriterConfig::max_buffer_memory`] (64 MiB), shared
/// with `InvertedIndexConfig` like [`DEFAULT_MAX_BUFFERED_DOCS`].
pub(crate) const DEFAULT_MAX_BUFFER_MEMORY: usize = 64 * 1024 * 1024;

/// Default [`InvertedIndexWriterConfig::segment_prefix`], shared with the
/// configs the index and its merges build field by field (Issue #1819).
pub(crate) const DEFAULT_SEGMENT_PREFIX: &str = "segment";

/// Inverted index writer configuration.
#[derive(Clone)]
pub struct InvertedIndexWriterConfig {
    /// Write flushed segments as one compound `.cfs` container instead of
    /// loose per-part files (#554).
    ///
    /// One `create` + one fsync per segment instead of one per part.
    /// Readers detect the layout per segment, so loose and compound
    /// segments coexist freely in one index. On by default;
    /// `LAURUS_NO_COMPOUND=1` restores the loose layout for one release
    /// as an escape hatch.
    pub use_compound: bool,

    /// Maximum number of documents to buffer before flushing to disk.
    /// Default: 10,000.
    pub max_buffered_docs: usize,

    /// Maximum memory usage for buffering (in bytes).
    /// Default: 64 MiB.
    pub max_buffer_memory: usize,

    /// Segment name prefix.
    pub segment_prefix: String,

    /// Whether to store term positions for phrase queries.
    pub store_term_positions: bool,

    /// Index-wide default for whether a field's value is also copied into
    /// DocValues (Issue #1047). See `Self::stores_doc_values`.
    pub store_doc_values: bool,

    /// Analyzer for text fields (can be PerFieldAnalyzer for field-specific analysis).
    pub analyzer: Arc<dyn Analyzer>,

    /// Shard ID for this writer.
    pub shard_id: u16,

    /// Field-specific configurations.
    pub fields: HashMap<String, FieldOption>,

    /// Per-field override for whether to store term positions, keyed by
    /// field name.
    ///
    /// Set only when replaying documents during a segment merge or a
    /// field rebuild, to reproduce the positions state each field already
    /// had on disk regardless of the current schema. Empty in the normal
    /// document-indexing path, where `Self::stores_term_positions`
    /// instead resolves from `fields` and `store_term_positions`.
    pub field_term_positions: HashMap<String, bool>,

    /// Per-field override for whether to write a DocValues column, keyed
    /// by field name.
    ///
    /// Set only when replaying documents during a segment merge or a
    /// field rebuild, to reproduce the DocValues state each field already
    /// had on disk regardless of the current schema. Empty in the normal
    /// document-indexing path, where `Self::stores_doc_values` instead
    /// resolves from `fields` and `store_doc_values`.
    pub field_doc_values: HashMap<String, bool>,

    /// Per-field override for whether to store a field's tokens for
    /// highlighting (Issue #596), keyed by field name.
    ///
    /// Set only when a segment merge or a field rebuild writes documents,
    /// from the current schema: a merge copies the records a source segment
    /// has only for a field this map does not set to `false`, and a field
    /// rebuild derives the target field's records only when this map sets
    /// it to `true`. Empty in the normal document-indexing path, where
    /// `Self::stores_highlight_offsets` resolves from `fields`.
    pub field_highlight_offsets: HashMap<String, bool>,

    /// Per-field override for whether a field records how its terms are
    /// read (Issue #2019), keyed by field name.
    ///
    /// Set only when a segment merge or a field rebuild writes documents,
    /// from the current schema, as [`Self::field_highlight_offsets`] is: a
    /// merge adds up the counts a source segment has only for a field this
    /// map does not set to `false`, and a field rebuild counts the target
    /// field's readings only when this map sets it to `true`. Empty in the
    /// normal document-indexing path, where `Self::records_readings`
    /// resolves from `fields`.
    pub field_readings: HashMap<String, bool>,
}

impl std::fmt::Debug for InvertedIndexWriterConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InvertedIndexWriterConfig")
            .field("max_buffered_docs", &self.max_buffered_docs)
            .field("max_buffer_memory", &self.max_buffer_memory)
            .field("segment_prefix", &self.segment_prefix)
            .field("store_term_positions", &self.store_term_positions)
            .field("store_doc_values", &self.store_doc_values)
            .field("analyzer", &self.analyzer.name())
            .finish()
    }
}

impl Default for InvertedIndexWriterConfig {
    fn default() -> Self {
        InvertedIndexWriterConfig {
            use_compound: super::compound::default_use_compound(),
            max_buffered_docs: DEFAULT_MAX_BUFFERED_DOCS,
            max_buffer_memory: DEFAULT_MAX_BUFFER_MEMORY,
            segment_prefix: DEFAULT_SEGMENT_PREFIX.to_string(),
            store_term_positions: true,
            store_doc_values: true,
            analyzer: Arc::new(StandardAnalyzer::new().unwrap()),
            shard_id: 0,
            fields: HashMap::new(),
            field_term_positions: HashMap::new(),
            field_doc_values: HashMap::new(),
            field_highlight_offsets: HashMap::new(),
            field_readings: HashMap::new(),
        }
    }
}

impl InvertedIndexWriterConfig {
    /// Analyze a document given as its `(field name, value)` pairs into
    /// terms, exactly as [`InvertedIndexWriter::upsert_document`] does under
    /// this configuration, buffering nothing (Issue #1492).
    ///
    /// Reads nothing but this configuration, so the engine runs it before
    /// it writes a document's WAL record, where a document the analyzer
    /// rejects never reaches the WAL, and without the writer's lock, for
    /// several documents at once (Issue #2053). Field names and stored
    /// values are copied into the result, so borrowing the fields costs no
    /// extra allocation.
    ///
    /// A field the schema has is indexed and stored with its value converted
    /// to the field's type, by the rules `Engine` converts with (Issue
    /// #1874). A value `Engine` converted is used as it is. A field the
    /// schema does not have is skipped, unless the schema is empty or the
    /// field is reserved (its name starts with `_`); such a field is
    /// analyzed by its value's own type.
    ///
    /// # Errors
    ///
    /// Returns an error if a value of a field the schema has cannot be
    /// converted to the field's type, naming the field, or if the analyzer
    /// fails on a field's value.
    pub fn analyze_fields<'a>(
        &self,
        fields: impl IntoIterator<Item = (&'a str, &'a DataValue)>,
    ) -> Result<AnalyzedDocument> {
        let mut field_terms = AHashMap::new();
        let mut stored_fields = AHashMap::new();
        let mut point_values = AHashMap::new();
        let mut highlight_tokens = AHashMap::new();
        let mut term_readings = AHashMap::new();

        // Process each field in the document
        for (field_name, val) in fields {
            // 1. Get field option (Schema-aware)
            // If the field is not in schema, we check if it starts with "_" (internal)
            // Internal fields are indexed/stored by default unless explicitly disabled?
            // For now, let's say if NOT in schema, we follow a "relaxed" schema-less mode:
            // - If config.fields is empty, we index/store everything (backward compat)
            // - If config.fields is NOT empty, we ONLY index/store what's in schema,
            //   plus reserved fields like "_id".
            let option = if let Some(opt) = self.fields.get(field_name) {
                Some(opt)
            } else if field_name.starts_with('_') || self.fields.is_empty() {
                // If it's an internal field or we are in schema-less mode (empty config)
                None // Uses default behavior below
            } else {
                continue; // Skip fields not in schema
            };

            // `FieldOption::indexed`/`stored` centralize this 8-arm match
            // (Issue #1114) -- `DocumentParser::parse` and
            // `Engine::update_field`'s rebuild path need the same
            // decision and must agree on it.
            let (should_index, should_store) = match option {
                Some(opt) => (opt.indexed(), opt.stored()),
                None => (true, true), // Internal or schema-less default
            };

            // A field the schema has takes the value converted to its type,
            // by the rules `Engine` converts with, or refuses it (Issue
            // #1874). Without this, a value would be indexed by its own type:
            // the text of a number in an Integer field gave terms and no BKD
            // point. A value `Engine` converted is borrowed as it is.
            let converted = match option {
                Some(opt) => crate::engine::type_coercion::coerce_for_option(field_name, opt, val)?,
                None => std::borrow::Cow::Borrowed(val),
            };
            let val = converted.as_ref();

            // Index the field if enabled
            if should_index {
                let (terms, points, record, readings) = analyze_field_value_for(
                    field_name,
                    val,
                    &self.analyzer,
                    position_increment_gap_for(option),
                    self.stores_highlight_offsets(field_name),
                    self.records_readings(field_name),
                )?;
                if !terms.is_empty() {
                    field_terms.insert(field_name.to_string(), terms);
                }
                if !points.is_empty() {
                    point_values.insert(field_name.to_string(), points);
                }
                if let Some(record) = record {
                    highlight_tokens.insert(field_name.to_string(), record);
                }
                if !readings.is_empty() {
                    term_readings.insert(field_name.to_string(), readings);
                }
            }

            // Store the field if enabled: a converted value is moved, a
            // borrowed one copied.
            if should_store {
                stored_fields.insert(field_name.to_string(), converted.into_owned());
            }
        }

        // Calculate field lengths (number of positions per field; a
        // stacked synonym shares its anchor's position and does not add to
        // the length, Issue #1257).
        let mut field_lengths = AHashMap::new();
        for (field_name, terms) in &field_terms {
            field_lengths.insert(field_name.clone(), field_length_from_terms(terms));
        }

        Ok(AnalyzedDocument {
            field_terms,
            stored_fields,
            field_lengths,
            point_values,
            highlight_tokens,
            term_readings,
        })
    }

    /// Resolves whether term positions should be stored for `field_name`.
    ///
    /// Resolution order (most specific wins):
    /// 1. `field_term_positions[field_name]` — set only when replaying
    ///    documents during a segment merge or field rebuild, to preserve
    ///    each field's on-disk positions state.
    /// 2. `fields[field_name]`, if it is `FieldOption::Text` — the
    ///    field's own `term_vectors` schema setting.
    /// 3. `store_term_positions` — the index-wide default, used for
    ///    schema-less fields, reserved fields (names starting with `_`),
    ///    and every non-`Text` lexical field variant.
    pub(crate) fn stores_term_positions(&self, field_name: &str) -> bool {
        if let Some(&override_value) = self.field_term_positions.get(field_name) {
            return override_value;
        }
        if let Some(FieldOption::Text(opt)) = self.fields.get(field_name) {
            return opt.term_vectors;
        }
        self.store_term_positions
    }

    /// Resolves whether `field_name`'s value should also be written to
    /// DocValues.
    ///
    /// Resolution order (most specific wins):
    /// 1. `field_doc_values[field_name]` — set only when replaying
    ///    documents during a segment merge or field rebuild, to preserve
    ///    each field's on-disk DocValues state.
    /// 2. `fields[field_name]`'s own `doc_values` setting — every field
    ///    option except `BytesOption` carries one.
    /// 3. `store_doc_values` — the index-wide default, used for
    ///    schema-less fields, reserved fields (names starting with `_`),
    ///    and any field declared `Bytes` (moot in practice: a `Bytes`
    ///    value is excluded from DocValues by [`Self`]'s caller
    ///    regardless of this result, via `is_doc_values_candidate`).
    ///
    /// Note this only decides *whether* a candidate value is written --
    /// [`InvertedIndexWriter::is_doc_values_candidate`] separately
    /// excludes `Bytes`/`Vector` values by type unconditionally.
    pub(crate) fn stores_doc_values(&self, field_name: &str) -> bool {
        if let Some(&override_value) = self.field_doc_values.get(field_name) {
            return override_value;
        }
        self.fields
            .get(field_name)
            .and_then(FieldOption::doc_values)
            .unwrap_or(self.store_doc_values)
    }

    /// Resolves whether `field_name`'s tokens are stored for highlighting
    /// (Issue #596).
    ///
    /// Resolution order (most specific wins):
    /// 1. `field_highlight_offsets[field_name]` — set only when a merge or
    ///    a field rebuild writes documents, from the current schema.
    /// 2. `fields[field_name]`, if it is `FieldOption::Text`: its
    ///    `highlight_offsets`, which takes effect only on a field that is
    ///    `indexed` and `stored`.
    /// 3. `false` for every other field: the option has no index-wide
    ///    default.
    pub(crate) fn stores_highlight_offsets(&self, field_name: &str) -> bool {
        if let Some(&override_value) = self.field_highlight_offsets.get(field_name) {
            return override_value;
        }
        highlight_offsets_for(self.fields.get(field_name))
    }

    /// Resolves whether `field_name` records how its terms are read
    /// (Issue #2019), as [`Self::stores_highlight_offsets`] resolves its
    /// option: `field_readings[field_name]` when set, else the schema's
    /// `readings` of an indexed `Text` field, else `false`.
    pub(crate) fn records_readings(&self, field_name: &str) -> bool {
        if let Some(&override_value) = self.field_readings.get(field_name) {
            return override_value;
        }
        readings_for(self.fields.get(field_name))
    }
}

/// Whether a field with `option` records how its terms are read
/// (Issue #2019): a `Text` field that sets `readings` and is `indexed`.
/// Shared by the writer and
/// [`DocumentParser`](crate::lexical::core::parser::DocumentParser), as
/// [`highlight_offsets_for`] is.
pub(crate) fn readings_for(option: Option<&FieldOption>) -> bool {
    matches!(
        option,
        Some(FieldOption::Text(opt)) if opt.readings && opt.indexed
    )
}

/// Whether a field with `option` stores its tokens for highlighting
/// (Issue #596): a `Text` field that sets `highlight_offsets` and is both
/// `indexed` and `stored`. Shared by the writer and
/// [`DocumentParser`](crate::lexical::core::parser::DocumentParser), so a
/// parsed document carries the same records an added one would.
pub(crate) fn highlight_offsets_for(option: Option<&FieldOption>) -> bool {
    matches!(
        option,
        Some(FieldOption::Text(opt)) if opt.highlight_offsets && opt.indexed && opt.stored
    )
}

/// Statistics about the writing process.
#[derive(Debug, Clone)]
pub struct WriterStats {
    /// Number of documents added.
    ///
    /// For a writer that maintains the index's shared metadata (built via
    /// `InvertedIndex::writer`), this is the tally **since the last
    /// successful commit**, reset by it. For a stand-alone writer (built
    /// via [`InvertedIndexWriter::new`]) it is a lifetime total. The index's
    /// counts do not come from it: they are summed from the segment manifest
    /// (Issue #1212).
    pub docs_added: u64,
    /// Number of unique terms indexed.
    pub unique_terms: u64,
    /// Total postings created.
    pub total_postings: u64,
    /// Memory currently used.
    pub memory_used: usize,
    /// Number of segments created.
    pub segments_created: u32,
    /// Deletion marks recorded against persisted segments — a diagnostic
    /// tally, counting a repeated mark of one copy each time.
    ///
    /// Since-last-commit for a metadata-maintaining writer, lifetime total
    /// for a stand-alone one — see [`WriterStats::docs_added`]. The index's
    /// deletion count comes from the manifest instead (Issue #1212).
    pub deleted_count: u64,
}

/// One entry of the writer's segment-range cache: a segment's doc-id range
/// and how many documents it holds (Issue #1210).
#[derive(Debug, Clone)]
struct SegmentRange {
    segment_id: String,
    min_doc_id: u64,
    max_doc_id: u64,
    /// Documents the segment holds — its [`SegmentInfo::doc_count`].
    doc_count: u64,
}

impl SegmentRange {
    fn from_info(info: &SegmentInfo) -> Self {
        SegmentRange {
            segment_id: info.segment_id.clone(),
            min_doc_id: info.min_doc_id,
            max_doc_id: info.max_doc_id,
            doc_count: info.doc_count,
        }
    }

    fn covers(&self, doc_id: u64) -> bool {
        doc_id >= self.min_doc_id && doc_id <= self.max_doc_id
    }
}

/// Inverted index writer implementation (schema-less mode).
pub struct InvertedIndexWriter {
    /// The storage backend.
    storage: Arc<dyn Storage>,

    /// Writer configuration, shared with the analyses that run without the
    /// writer (Issue #2053). Only the pins of a merge or a field rebuild
    /// change it, which nothing analyzes by.
    config: Arc<InvertedIndexWriterConfig>,

    /// In-memory inverted index being built.
    inverted_index: TermPostingIndex,

    /// Buffered documents with their assigned doc IDs. Their analyzed terms
    /// are already in [`Self::inverted_index`] and are not kept here (Issue
    /// #1168).
    buffered_docs: Vec<(u64, BufferedDocument)>,
    /// Running estimate of the heap `buffered_docs` occupies (#557).
    ///
    /// Maintained incrementally because `should_flush` consults it on every
    /// document; walking the buffer instead would make ingestion quadratic.
    buffered_bytes: usize,

    /// Doc ids removed from [`Self::buffered_docs`] whose postings are still
    /// in [`Self::inverted_index`].
    ///
    /// Filled by [`Self::remove_pending_document`], which drops the doc from
    /// `buffered_docs` (cheap, order-preserving `retain`) but **defers**
    /// purging its postings rather than paying for it per removal. The
    /// purge ([`Self::purge_stale_postings`]) runs once at flush time, and
    /// before any of these ids is added again, turning an `update × M` over
    /// an `N`-doc uncommitted buffer from `O(M·N)` into `O(M) + O(N)` (Issue
    /// #828). Until then the in-memory index still holds the removed docs'
    /// postings, so the NRT lookups ([`Self::find_doc_id_by_term`] /
    /// [`Self::find_doc_ids_by_term`]) filter their results by
    /// [`Self::buffered_doc_ids`] (the physically-correct live set).
    stale_doc_ids: AHashSet<u64>,

    /// Membership index of the doc IDs currently in [`Self::buffered_docs`].
    ///
    /// Kept perfectly in sync with `buffered_docs` (every push inserts, every
    /// clear empties it) so [`Self::remove_pending_document`] can answer
    /// "is this id buffered?" in O(1). Without it the upsert path scanned the
    /// whole buffer on every call — `O(N)` per upsert, `O(N²)` over an
    /// `add × N` ingest, since newly assigned doc IDs are never already
    /// buffered yet still paid the full scan (Issue #570).
    buffered_doc_ids: AHashSet<u64>,

    /// The buffered documents' BKD points, as per-field columns (Issue
    /// #1165), each tagged with its entry's [`BufferedDocument::seq`]. Also
    /// holds the points of entries removed since the buffer was last
    /// emptied: removing an entry leaves its points in place, and the flush
    /// skips them because the entry is no longer in [`Self::buffered_docs`].
    point_columns: PointColumns,

    /// The reading counts of the segment being buffered (Issue #2019), of
    /// every field that records readings, added up as documents arrive and
    /// as a merge adds its sources' counts. Kept for the whole segment
    /// rather than per document, so the buffer grows with the fields'
    /// vocabulary, not with the documents.
    reading_counts: ReadingCounts,

    /// Sequence number the next buffered entry takes (Issue #1165). Reset
    /// with the buffer, so it also counts the entries since then, removed
    /// ones included.
    next_seq: u32,

    /// Document ID counter.
    next_doc_id: u64,

    /// Generation ordinal of the segment currently being buffered.
    ///
    /// For a writer holding the shared manifest handle this is (re)reserved
    /// from the shared counter at each flush (#1024), so it can never tie
    /// with a concurrent merge's generation. For a handle-less writer it is
    /// a plain local counter seeded by the constructor scan, exactly as
    /// before. Widened to `u64`: it doubles as `SegmentInfo::generation`.
    current_segment: u64,

    /// Whether the writer is closed.
    closed: bool,

    /// Writer statistics.
    stats: WriterStats,

    /// Shared handle to the index's authoritative metadata (#1023).
    ///
    /// `Some` only for writers built by
    /// [`InvertedIndex::writer`](crate::lexical::index::inverted::InvertedIndex),
    /// via [`Self::with_shared_metadata`]: at commit the writer applies its
    /// per-commit deltas under this lock and persists a snapshot of it.
    /// Writers built through [`Self::new`] — the merge engine's internal
    /// replay writer, direct constructions in tests — carry `None` and never
    /// touch `metadata.json`. This replaces the old frozen `base_metadata`
    /// snapshot, whose stale base silently reverted any interleaved write
    /// (and whose failed read was silently defaulted, wiping the WAL
    /// checkpoint on the next commit).
    metadata: Option<Arc<parking_lot::RwLock<IndexMetadata>>>,

    /// Shared handle to the index's committed-segment manifest (#1021).
    ///
    /// `Some` only for writers built via [`Self::with_shared_state`] —
    /// like [`Self::metadata`], and with the same rationale: handle-less
    /// writers (the merge engine's replay writer, direct test
    /// constructions) keep today's `.meta`-only behavior and cannot touch
    /// `segments.json`.
    segment_manifest: Option<super::segment_manifest::SharedSegmentManifest>,

    /// Last processed WAL sequence number.
    last_wal_seq: u64,

    /// Ids whose persisted copy this writer superseded since the last
    /// commit (NRT).
    ///
    /// `LexicalStore` filters hits from its cached searcher with this set
    /// ([`Self::is_updated_deleted`]): that searcher predates the deletions
    /// this writer has only buffered. Cleared once a commit publishes them
    /// (Issue #1207). Flushed-but-unpublished segments are not checked
    /// against it — the set names an id, not a copy — but against their own
    /// deletion bitmap.
    pending_deletions: std::collections::HashSet<u64>,

    /// Readers for the segments this writer has flushed but not yet
    /// committed (#1016).
    ///
    /// `flush_segment` empties the in-memory buffer, which is the only
    /// thing [`Self::find_doc_ids_by_term`] used to search — so a
    /// document written before an automatic flush stopped resolving by
    /// `_id` until the next commit, silently breaking `get` and `delete`
    /// for it. Keeping a reader per flushed segment lets the NRT lookup
    /// follow the documents out of the buffer.
    ///
    /// This is deliberately **not** every persisted segment, only the
    /// ones this writer produced since its last commit — normally none.
    /// That is what makes probing them affordable on a path that runs
    /// once per written document.
    ///
    /// [`SegmentReader::open`] reads a segment's parts lazily, except
    /// `.delmap` for a segment with `has_deletions` — which these never
    /// have. So registering one opens at most the compound container; each
    /// part is read only if a lookup actually reaches it.
    flushed_segments: Vec<SegmentReader>,

    /// Segments flushed but not yet published to readers (#1017).
    ///
    /// `flush_segment` writes a segment as soon as the buffer fills, and
    /// discovery skips it until the manifest lists it. `commit` publishes
    /// this list — one manifest write adds every entry (#1021), together
    /// with the commit's deletion flags (#1809) — which is the moment those
    /// documents become searchable.
    ///
    /// Holds the full [`SegmentInfo`] as flushed, so publication needs no
    /// re-read. A segment deleted from before it is published takes its
    /// `has_deletions` flag and count in the same save that publishes it
    /// (or here, from a [`Self::flush_deletions`] called on its own);
    /// otherwise it would enter the manifest with the flag still false and
    /// resurrect its deleted documents.
    ///
    /// Kept separate from [`Self::flushed_segments`], which exists for NRT
    /// `_id` resolution and is cleared on the same events: the two answer
    /// different questions and one is not derivable from the other.
    pending_publish: Vec<SegmentInfo>,

    /// Cached `(segment_id, min_doc_id, max_doc_id)` for every committed
    /// segment, mirroring the `*.meta` files on storage (Issue #559 / #864).
    ///
    /// Built from the constructor's existing recovery scan (no extra I/O),
    /// extended in place whenever this writer flushes a segment, and rebuilt
    /// by [`Self::invalidate_segment_cache`] after an external segment
    /// rewrite ([`LexicalStore::optimize`](crate::lexical::store::LexicalStore::optimize)
    /// force-merge — the only path that rewrites segments behind a live
    /// writer; `LexicalStore::commit` drops the writer before it merges).
    /// Lets [`Self::find_segments_for_doc`] answer from memory instead of
    /// listing + JSON-parsing every `.meta` file per upsert.
    segment_ranges: Vec<SegmentRange>,

    /// Exact doc-id sets of the segments whose range alone cannot tell
    /// which ids they hold (Issue #1210), keyed by segment id.
    ///
    /// Filled from memory for every segment this writer flushes, and
    /// loaded lazily from a committed segment's `.ids` part (or its `.norms`
    /// slot map) the first time a deletion's range lookup lands on it with
    /// gaps in its range. `None` records a segment whose set is unavailable
    /// or untrustworthy, which then falls back to range matching. Kept in
    /// step with [`Self::segment_ranges`]. A set the storage cannot open
    /// or read now is not recorded, so the next lookup reads it again
    /// (Issue #1909).
    segment_members: AHashMap<String, Membership>,

    /// The segments whose doc-id set failed to read with an error that may
    /// pass, already warned about, so that the lookups that read it again
    /// do not warn again (Issue #1909).
    unreadable_members_warned: AHashSet<String>,

    /// Highest `max_doc_id` across [`Self::segment_ranges`] (0 when no
    /// segments exist). Fresh doc IDs handed out by the WAL are strictly
    /// greater, so the steady-state ingest path rejects the "is this doc in a
    /// committed segment?" question with one integer compare.
    max_committed_doc_id: u64,

    /// Lazily created [`DeletionManager`](crate::maintenance::deletion::DeletionManager)
    /// reused across upserts of already-committed documents (Issue #571).
    /// It reads a segment's `.delmap` when it first deletes from the segment
    /// (Issue #1842), so building it once per writer — and only when an
    /// overwrite actually needs it — reads each bitmap once. Dropped together with
    /// [`Self::segment_ranges`] on [`Self::invalidate_segment_cache`] because
    /// a force-merge deletes the segments (and bitmaps) it holds in memory.
    ///
    /// Deletion persistence is deferred (Issue #875): the manager buffers
    /// bitmap changes in memory, and [`Self::commit`] (or
    /// [`Self::flush_deletions`]) group-commits them, one `.delmap` write
    /// per dirty segment.
    deletion_manager: Option<crate::maintenance::deletion::DeletionManager>,

    /// Segments deleted from since their deletions were last recorded in
    /// the manifest (Issue #875), whose `has_deletions` flag and deletion
    /// count (Issue #1212) the next manifest save must record.
    ///
    /// The `has_deletions` flip used to open + JSON-parse the segment's
    /// `.meta` file on **every** delete (and rewrite + fsync it on the
    /// first); deferring the flip removes both from the upsert hot path.
    /// Persisted together with the deletion bitmaps — `.delmap` first, then
    /// the manifest — so a reader that sees the flag always finds the
    /// bitmap. Cleared only once that save succeeds.
    pending_meta_deletions: AHashSet<String>,
}

impl std::fmt::Debug for InvertedIndexWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InvertedIndexWriter")
            .field("config", &self.config)
            .field("next_doc_id", &self.next_doc_id)
            .field("current_segment", &self.current_segment)
            .field("closed", &self.closed)
            .field("buffered_docs_count", &self.buffered_docs.len())
            .field("stats", &self.stats)
            .finish()
    }
}

/// Analyze one field's raw value into its indexed terms and/or BKD point
/// values, using `analyzer` for text (a [`PerFieldAnalyzer`] resolves a
/// field-specific analyzer by name; any other [`Analyzer`] is applied
/// uniformly).
///
/// Shared by [`InvertedIndexWriter::analyze_document`] (fresh ingestion),
/// [`MergeEngine`](crate::lexical::index::inverted::segment::merge_engine::MergeEngine)'s
/// field-override rebuild (Issue #1081) and
/// [`DocumentParser::parse`](crate::lexical::core::parser::DocumentParser::parse)
/// (Issue #1243), so a field rebuilt under a new analyzer/option, or parsed
/// ahead of `add_analyzed_document`, is indistinguishable from one indexed
/// fresh — every path derives a field's analyzed form through this one
/// function.
///
/// Returns `(terms, points)`; either may be empty (e.g. a `Bool` or
/// `BoolArray` value produces terms but no points; an unindexable value
/// like `Bytes` produces neither).
///
/// `position_increment_gap` applies only to [`DataValue::TextArray`]
/// (Issue #1175) and should come from
/// [`position_increment_gap_for`] so every ingestion path — fresh writes,
/// the standalone `DocumentParser`, and the merge engine's field rebuild —
/// derives it the same way.
pub(crate) fn analyze_field_value(
    field_name: &str,
    val: &DataValue,
    analyzer: &Arc<dyn Analyzer>,
    position_increment_gap: u32,
) -> Result<(Vec<AnalyzedTerm>, Vec<Vec<f64>>)> {
    let (terms, points, _, _) = analyze_field_value_for(
        field_name,
        val,
        analyzer,
        position_increment_gap,
        false,
        false,
    )?;
    Ok((terms, points))
}

/// A field value's analyzed terms, its BKD points, its `.hlo` record
/// (Issue #596) and its terms' readings (Issue #2019): what
/// [`analyze_field_value_for`] returns.
pub(crate) type AnalyzedValue = (
    Vec<AnalyzedTerm>,
    Vec<Vec<f64>>,
    Option<Vec<u8>>,
    Vec<TermReading>,
);

/// [`analyze_field_value`], and, with `highlight_offsets`, the `.hlo`
/// record of a text value's tokens (Issue #596), and, with `readings`, how
/// its tokens were read (Issue #2019).
///
/// The record holds the tokens exactly as the analyzer produced them, one
/// element per value of a [`DataValue::TextArray`], so the highlighter
/// finds the same spans in them as in a fresh analysis of the stored text.
///
/// # Returns
///
/// `(terms, points, record, readings)`, where `record` is `None` without
/// `highlight_offsets` or for a value that is not text, and `readings` is
/// empty without `readings`, for a value that is not text, and for tokens
/// the analyzer gave no reading.
pub(crate) fn analyze_field_value_for(
    field_name: &str,
    val: &DataValue,
    analyzer: &Arc<dyn Analyzer>,
    position_increment_gap: u32,
    highlight_offsets: bool,
    readings: bool,
) -> Result<AnalyzedValue> {
    let mut terms = Vec::new();
    let mut points = Vec::new();
    let mut record = None;
    let mut read = Vec::new();
    match val {
        DataValue::Text(text) => {
            // Use analyzer from config (can be PerFieldAnalyzer for field-specific analysis)
            let tokens =
                if let Some(per_field) = analyzer.as_any().downcast_ref::<PerFieldAnalyzer>() {
                    per_field.analyze_field(field_name, text)?
                } else {
                    analyzer.analyze(text)?
                };
            let token_vec: Vec<Token> = tokens.collect();
            if highlight_offsets {
                let mut encoder = RecordEncoder::new(1);
                encoder.push_element(&token_vec);
                record = Some(encoder.finish());
            }
            if readings {
                read = term_readings(&token_vec);
            }
            terms = tokens_to_analyzed_terms(token_vec);
        }

        DataValue::Int64(num) => {
            // Convert integer to text for indexing
            let text = num.to_string();
            terms.push(AnalyzedTerm {
                term: text.clone(),
                position: 0,
                frequency: 1,
                offset: (0, text.len()),
            });
            points.push(vec![*num as f64]);
        }
        DataValue::Float64(num) => {
            terms.push(AnalyzedTerm {
                term: num.to_string(),
                position: 0,
                frequency: 1,
                offset: (0, num.to_string().len()),
            });
            points.push(vec![*num]);
        }
        DataValue::DateTime(dt) => {
            // The term keeps its historical whole-second epoch text; the
            // BKD point uses the shared micro-second encoding (#1179) so
            // range bounds compare like-for-like with indexed values.
            let text = dt.timestamp().to_string();
            terms.push(AnalyzedTerm {
                term: text.clone(),
                position: 0,
                frequency: 1,
                offset: (0, text.len()),
            });
            points.push(vec![crate::lexical::core::datetime::datetime_to_point(dt)]);
        }
        DataValue::Bool(b) => {
            // A bool is indexed as a single "true"/"false" term and nothing
            // else: no BKD point, so it is term-queryable (`flag:true`) but
            // not range-queryable.
            let text = if *b { "true" } else { "false" };
            terms.push(AnalyzedTerm {
                term: text.to_string(),
                position: 0,
                frequency: 1,
                offset: (0, text.len()),
            });
        }
        DataValue::Geo(p) => {
            // Geo points are indexed as 2D points in BKD
            let text = format!("{},{}", p.lat, p.lon);
            terms.push(AnalyzedTerm {
                term: text.clone(),
                position: 0,
                frequency: 1,
                offset: (0, text.len()),
            });
            points.push(vec![p.lat, p.lon]);
        }
        DataValue::GeoEcef(p) => {
            // 3D ECEF point: emitting a 3-element point here is what tells
            // `BKDWriter::new` to build a 3D BKD when the per-field tree is
            // materialized. Schema-side, `FieldOption::Geo3d` (#298)
            // classifies the field as lexical and respects the (indexed,
            // stored) flags exactly like 2D Geo.
            let text = format!("{},{},{}", p.x, p.y, p.z);
            terms.push(AnalyzedTerm {
                term: text.clone(),
                position: 0,
                frequency: 1,
                offset: (0, text.len()),
            });
            points.push(vec![p.x, p.y, p.z]);
        }
        DataValue::Int64Array(arr) => {
            // Multi-valued integer field. Each element is a distinct
            // analyzed term and a distinct 1D BKD point so range queries
            // match if any value falls in range (Lucene "any match"
            // semantics).
            let mut offset = 0usize;
            for (idx, num) in arr.iter().enumerate() {
                let text = num.to_string();
                let len = text.len();
                terms.push(AnalyzedTerm {
                    term: text,
                    position: idx as u32,
                    frequency: 1,
                    offset: (offset, offset + len),
                });
                offset += len + 1;
                points.push(vec![*num as f64]);
            }
        }
        DataValue::Float64Array(arr) => {
            // Multi-valued float field. Same shape as Int64Array.
            let mut offset = 0usize;
            for (idx, num) in arr.iter().enumerate() {
                let text = num.to_string();
                let len = text.len();
                terms.push(AnalyzedTerm {
                    term: text,
                    position: idx as u32,
                    frequency: 1,
                    offset: (offset, offset + len),
                });
                offset += len + 1;
                points.push(vec![*num]);
            }
        }
        DataValue::GeoArray(arr) => {
            // Multi-valued geo field (#1174): one 2-D BKD point per element,
            // same shape as Int64Array.
            let mut offset = 0usize;
            for (idx, p) in arr.iter().enumerate() {
                let text = format!("{},{}", p.lat, p.lon);
                let len = text.len();
                terms.push(AnalyzedTerm {
                    term: text,
                    position: idx as u32,
                    frequency: 1,
                    offset: (offset, offset + len),
                });
                offset += len + 1;
                points.push(vec![p.lat, p.lon]);
            }
        }
        DataValue::GeoEcefArray(arr) => {
            // Multi-valued ECEF field (#1174): one 3-D BKD point per element.
            let mut offset = 0usize;
            for (idx, p) in arr.iter().enumerate() {
                let text = format!("{},{},{}", p.x, p.y, p.z);
                let len = text.len();
                terms.push(AnalyzedTerm {
                    term: text,
                    position: idx as u32,
                    frequency: 1,
                    offset: (offset, offset + len),
                });
                offset += len + 1;
                points.push(vec![p.x, p.y, p.z]);
            }
        }
        DataValue::DateTimeArray(arr) => {
            // Multi-valued datetime field (#1184): one 1-D BKD point per
            // element, same shape as Int64Array; the term keeps the single
            // arm's whole-second epoch text.
            let mut offset = 0usize;
            for (idx, dt) in arr.iter().enumerate() {
                let text = dt.timestamp().to_string();
                let len = text.len();
                terms.push(AnalyzedTerm {
                    term: text,
                    position: idx as u32,
                    frequency: 1,
                    offset: (offset, offset + len),
                });
                offset += len + 1;
                points.push(vec![crate::lexical::core::datetime::datetime_to_point(dt)]);
            }
        }
        DataValue::BoolArray(arr) => {
            // Multi-valued boolean field (#1180): one "true"/"false" term per
            // element and, like the scalar arm, no BKD point. A term query
            // matches the document if any element carries that term;
            // repeated elements accumulate into the term frequency (Lucene
            // multi-valued parity) rather than producing extra hits.
            let mut offset = 0usize;
            for (idx, b) in arr.iter().enumerate() {
                let text = if *b { "true" } else { "false" };
                terms.push(AnalyzedTerm {
                    term: text.to_string(),
                    position: idx as u32,
                    frequency: 1,
                    offset: (offset, offset + text.len()),
                });
                offset += text.len() + 1;
            }
        }
        DataValue::TextArray(arr) => {
            // Multi-valued text field (#1175): every element is analyzed on
            // its own and its tokens are appended to ONE ascending position
            // sequence, `position_increment_gap` positions past the previous
            // element's last position. The continuity matters beyond the gap
            // itself: restarting each element at 0 would number the
            // elements' tokens alike (the encoder sorts a posting's
            // positions, Issue #1235), so a phrase could match across two
            // elements.
            // A gap of 0 therefore means "numbered as if concatenated", not
            // "restart". The gap is charged per element, including one that
            // analyzes to no tokens, matching Lucene's per-value
            // `positionIncrementGap`.
            let mut base = 0u32;
            // The record keeps each element's tokens with offsets in that
            // element's own text, as the engine highlights element by
            // element (#1175).
            let mut encoder = highlight_offsets.then(|| RecordEncoder::new(arr.len()));
            let mut read_at: AHashMap<(String, String), usize> = AHashMap::new();
            for (idx, text) in arr.iter().enumerate() {
                if idx > 0 {
                    base = base.saturating_add(position_increment_gap);
                }
                let tokens =
                    if let Some(per_field) = analyzer.as_any().downcast_ref::<PerFieldAnalyzer>() {
                        per_field.analyze_field(field_name, text)?
                    } else {
                        analyzer.analyze(text)?
                    };
                let element_tokens: Vec<Token> = tokens.collect();
                if let Some(encoder) = encoder.as_mut() {
                    encoder.push_element(&element_tokens);
                }
                if readings {
                    // The same term and reading in two elements is one entry
                    // with their counts added.
                    for element_reading in term_readings(&element_tokens) {
                        let key = (
                            element_reading.term.clone(),
                            element_reading.reading.clone(),
                        );
                        match read_at.get(&key) {
                            Some(&index) => {
                                let entry: &mut TermReading = &mut read[index];
                                entry.count += element_reading.count;
                            }
                            None => {
                                read_at.insert(key, read.len());
                                read.push(element_reading);
                            }
                        }
                    }
                }
                let element_terms = tokens_to_analyzed_terms(element_tokens);
                // Positions, not tokens: stacked synonyms share one.
                let element_span = element_terms
                    .last()
                    .map_or(0, |last| last.position.saturating_add(1));
                for mut term in element_terms {
                    term.position = term.position.saturating_add(base);
                    terms.push(term);
                }
                base = base.saturating_add(element_span);
            }
            record = encoder.map(RecordEncoder::finish);
        }
        // Not lexically indexable: no term representation exists for these.
        // Spelled out rather than a wildcard `_ =>` so a new `DataValue`
        // variant fails exhaustiveness checking here instead of being
        // silently skipped at indexing time.
        DataValue::Bytes(_, _)
        | DataValue::BytesArray(_)
        | DataValue::Vector(_)
        | DataValue::VectorArray(_)
        | DataValue::Null => {}
    }
    // The BKD writer rejects a `NaN` coordinate, but only when the segment
    // is written at commit, after the document reached the WAL, so every
    // later commit failed too (Issue #1604). Rejected here with
    // `InvalidArgument` instead, before anything is buffered: the engine
    // checks values at put already, and `recover` analyzes a WAL record
    // before applying it, so a record an older build left with such a value
    // is discarded rather than failing every open. An infinite coordinate is
    // a valid point.
    if points.iter().flatten().any(|c| c.is_nan()) {
        return Err(LaurusError::invalid_argument(format!(
            "field '{field_name}': a NaN value cannot be indexed"
        )));
    }
    Ok((terms, points, record, read))
}

/// The position-increment gap [`analyze_field_value`] must use for
/// `field_name`, given that field's schema option (Issue #1175).
///
/// Single-sourced so the fresh-ingest path, the standalone
/// [`DocumentParser`](crate::lexical::core::parser::DocumentParser) and the
/// merge engine's field rebuild cannot drift apart — in particular, none of
/// them can accidentally index a multi-valued Text field at gap 0, which
/// would let phrase queries span element boundaries.
pub(crate) fn position_increment_gap_for(option: Option<&FieldOption>) -> u32 {
    match option {
        Some(FieldOption::Text(opt)) => opt.position_increment_gap,
        _ => crate::lexical::core::field::DEFAULT_POSITION_INCREMENT_GAP,
    }
}

/// Convert tokens to analyzed terms.
///
/// The index stores no `position_length`, so the token graph is first laid
/// out on flat positions ([`flatten_token_graph`]): the words of a
/// multi-word synonym's members share positions. Positions then come from
/// [`TokenPositions`], whatever `Token::position` says: a token stacked
/// with increment 0 (a synonym) shares the previous token's position, and
/// every other token takes the next one. The highlighter's `phrase_spans`
/// numbers tokens the same way, so a phrase compares the positions stored
/// here.
///
/// The same term stacked twice at one position is kept once, so it does not
/// inflate the term frequency.
pub(crate) fn tokens_to_analyzed_terms(tokens: Vec<Token>) -> Vec<AnalyzedTerm> {
    let tokens = flatten_token_graph(tokens);
    let mut term_frequencies = AHashMap::new();
    let mut analyzed_terms: Vec<AnalyzedTerm> = Vec::with_capacity(tokens.len());
    let mut positions = TokenPositions::default();
    // Stacked tokens are contiguous, so duplicates are looked for only among
    // the terms at the current position, from this index on.
    let mut current_position_start = 0;

    for token in tokens {
        let position = positions.assign(&token);
        if analyzed_terms
            .last()
            .is_some_and(|last| last.position != position)
        {
            current_position_start = analyzed_terms.len();
        }
        if analyzed_terms[current_position_start..]
            .iter()
            .any(|t| t.term == token.text)
        {
            continue;
        }

        let frequency = term_frequencies.entry(token.text.clone()).or_insert(0);
        *frequency += 1;
        analyzed_terms.push(AnalyzedTerm {
            term: token.text,
            position,
            frequency: *frequency,
            offset: (token.start_offset, token.end_offset),
        });
    }

    analyzed_terms
}

impl InvertedIndexWriter {
    /// Create a new inverted index writer (schema-less mode).
    ///
    /// A writer built this way has no handle to an index's shared state
    /// and therefore never writes `metadata.json` (#1023) or
    /// `segments.json` (#1021) — this is what keeps the merge engine's
    /// internal replay writer (and every direct test construction) from
    /// competing with the index over the control files. Segments committed
    /// by a standalone writer are recorded only in their `.meta` files and
    /// are NOT registered with an index's manifest. Writers that should
    /// maintain the shared state are built by
    /// [`InvertedIndex::writer`](crate::lexical::index::inverted::InvertedIndex)
    /// through `Self::with_shared_state`.
    pub fn new(storage: Arc<dyn Storage>, config: InvertedIndexWriterConfig) -> Result<Self> {
        Self::build(storage, config, None, None)
    }

    /// Create a writer that maintains the index's shared state
    /// (#1023 / #1021).
    ///
    /// # Arguments
    ///
    /// * `storage` - The storage backend to write to.
    /// * `config` - The writer configuration.
    /// * `metadata` - Handle to the owning index's authoritative metadata;
    ///   the writer applies its per-commit deltas to it and persists a
    ///   snapshot at every commit.
    /// * `segment_manifest` - Handle to the owning index's committed-segment
    ///   manifest; `commit` publishes flushed segments into it atomically.
    ///
    /// # Errors
    ///
    /// Returns an error if recovering writer state from storage fails.
    pub(crate) fn with_shared_state(
        storage: Arc<dyn Storage>,
        config: InvertedIndexWriterConfig,
        metadata: Arc<parking_lot::RwLock<IndexMetadata>>,
        segment_manifest: super::segment_manifest::SharedSegmentManifest,
    ) -> Result<Self> {
        Self::build(storage, config, Some(metadata), Some(segment_manifest))
    }

    /// Pin `field_name`'s term-positions setting for every document upserted
    /// from here on, unless it is already pinned. `detect` runs only on the
    /// first call for a field (Issue #1163: lets a segment merge decide a
    /// field's setting the moment it first encounters that field, streaming
    /// documents straight into the writer, instead of pre-computing every
    /// field's setting across all source segments before any document can
    /// be written).
    ///
    /// Sound because [`InvertedIndexWriterConfig::stores_term_positions`] is
    /// resolved per document at upsert time
    /// ([`Self::add_analyzed_document_to_index`]), never cached at
    /// construction — a value pinned here takes effect starting with the
    /// very next document that carries this field.
    pub(crate) fn pin_field_term_positions(
        &mut self,
        field_name: &str,
        detect: impl FnOnce() -> bool,
    ) {
        if !self.config.field_term_positions.contains_key(field_name) {
            let value = detect();
            Arc::make_mut(&mut self.config)
                .field_term_positions
                .insert(field_name.to_string(), value);
        }
    }

    /// Same idea as [`Self::pin_field_term_positions`], for DocValues (see
    /// [`InvertedIndexWriterConfig::stores_doc_values`]).
    ///
    /// DocValues columns are built from the buffer at flush time (Issue
    /// #1168), so `stores_doc_values` is resolved then, not at upsert. That
    /// gives the same answer as resolving it per upsert only because a pin
    /// is insert-only and a merge pins a field before upserting any
    /// document that carries it (`MergeEngine::replay_segment_into_writer`):
    /// the setting a buffered document's value is written under can never
    /// change after the document arrives.
    ///
    /// # Errors
    ///
    /// Returns what `detect` returns when it fails, such as a source
    /// segment's `.dv` that cannot be read (Issue #1905), and pins nothing
    /// then.
    pub(crate) fn pin_field_doc_values(
        &mut self,
        field_name: &str,
        detect: impl FnOnce() -> Result<bool>,
    ) -> Result<()> {
        if !self.config.field_doc_values.contains_key(field_name) {
            let value = detect()?;
            Arc::make_mut(&mut self.config)
                .field_doc_values
                .insert(field_name.to_string(), value);
        }
        Ok(())
    }

    /// Shared constructor body behind [`Self::new`] and
    /// [`Self::with_shared_state`].
    fn build(
        storage: Arc<dyn Storage>,
        config: InvertedIndexWriterConfig,
        metadata: Option<Arc<parking_lot::RwLock<IndexMetadata>>>,
        segment_manifest: Option<super::segment_manifest::SharedSegmentManifest>,
    ) -> Result<Self> {
        // Recover state from the committed segment set — read from the
        // shared manifest, in memory, zero I/O (#1024; the `.meta` scan
        // this replaces paid O(segments) opens + parses). The same pass
        // seeds the segment-range cache (Issue #559 / #864).
        //
        // A handle-less writer (the merge replay writer, standalone
        // constructions) seeds NOTHING: it is an ephemeral tool whose
        // segments are never registered anywhere, so there is no committed
        // state for it to recover — and no `.meta` files exist for it to
        // scan on a post-#1024 index anyway.
        let mut next_doc_id = 0;
        let mut current_segment = 0u64;
        let mut segment_ranges = Vec::new();
        let mut max_committed_doc_id = 0u64;

        if let Some(manifest) = &segment_manifest {
            let state = manifest.read();
            for entry in &state.segments {
                if entry.shard_id == config.shard_id {
                    let local_id = crate::util::id::get_local_id(entry.max_doc_id);
                    next_doc_id = next_doc_id.max(local_id + 1);
                }
                max_committed_doc_id = max_committed_doc_id.max(entry.max_doc_id);
                segment_ranges.push(SegmentRange::from_info(entry));
            }
            // Advisory only — the real ordinal is reserved at flush time.
            current_segment = state.next_generation;
        }

        // The WAL checkpoint starts at the shared authority's current value;
        // a handle-less writer has no checkpoint to maintain. The old code
        // read `metadata.json` here and silently defaulted on failure, which
        // turned a transient read error into a durable checkpoint wipe at
        // the next commit (#1023).
        let last_wal_seq = metadata.as_ref().map_or(0, |m| m.read().last_wal_seq);

        Ok(InvertedIndexWriter {
            storage,
            config: Arc::new(config),
            inverted_index: TermPostingIndex::new(),
            buffered_docs: Vec::new(),
            buffered_bytes: 0,
            stale_doc_ids: AHashSet::new(),
            buffered_doc_ids: AHashSet::new(),
            point_columns: PointColumns::default(),
            reading_counts: ReadingCounts::default(),
            next_seq: 0,
            next_doc_id,
            current_segment,
            closed: false,
            stats: WriterStats {
                docs_added: 0,
                unique_terms: 0,
                total_postings: 0,
                memory_used: 0,
                segments_created: 0,
                deleted_count: 0,
            },
            last_wal_seq,
            metadata,
            segment_manifest,
            pending_deletions: std::collections::HashSet::new(),
            flushed_segments: Vec::new(),
            pending_publish: Vec::new(),
            segment_ranges,
            segment_members: AHashMap::new(),
            unreadable_members_warned: AHashSet::new(),
            max_committed_doc_id,
            deletion_manager: None,
            pending_meta_deletions: AHashSet::new(),
        })
    }

    /// Add a document to the index with automatic ID assignment.
    /// Returns the assigned document ID.
    pub fn add_document(&mut self, doc: Document) -> Result<u64> {
        self.check_closed()?;

        // Analyze the document, converting the values of the fields the
        // schema has to their types (Issue #1874)
        let analyzed_doc = self.analyze_document(doc)?;

        // Add the analyzed document and return the assigned ID
        self.add_analyzed_document(analyzed_doc)
    }

    /// Upsert a document to the index with a specific document ID.
    pub fn upsert_document(&mut self, doc_id: u64, doc: Document) -> Result<()> {
        self.check_closed()?;

        // Analyze the document
        let analyzed_doc = self.analyze_document(doc)?;

        self.buffer_analyzed_document(doc_id, analyzed_doc)?;
        self.flush_if_full()
    }

    /// Buffer an already analyzed document under `doc_id`, replacing any
    /// version of `doc_id` this writer buffered or a flushed segment holds,
    /// and never flush (Issue #1492).
    ///
    /// [`Self::upsert_document`] is this plus the analysis before it and the
    /// automatic flush after it. Split out so that a caller can analyze and
    /// flush before it writes the document's WAL record
    /// ([`InvertedIndexWriterConfig::analyze_fields`],
    /// [`Self::flush_if_full`]) and buffer it
    /// afterwards, when no rejection may happen any more.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer is closed, or if marking a flushed
    /// copy of `doc_id` deleted fails.
    pub fn buffer_analyzed_document(
        &mut self,
        doc_id: u64,
        analyzed_doc: AnalyzedDocument,
    ) -> Result<()> {
        self.check_closed()?;

        // Upsert: remove any pending document with the same ID before adding.
        // The removed version's postings stay until purged, and
        // `buffer_analyzed` purges them before re-adding this id.
        self.remove_pending_document(doc_id)?;
        // Upsert: mark persisted occurrences as deleted (flushed segments)
        self.mark_persisted_doc_deleted(doc_id)?;

        self.buffer_analyzed(doc_id, analyzed_doc)
    }

    /// Flush the buffer to an unpublished segment if it has reached
    /// `max_buffered_docs` or `max_buffer_memory`.
    ///
    /// A failed flush keeps the documents buffered (see `flush_segment`), so
    /// a later call or the commit flushes them.
    ///
    /// # Errors
    ///
    /// Returns an error if writing the segment or opening a reader over it
    /// fails.
    pub fn flush_if_full(&mut self) -> Result<()> {
        if self.should_flush() {
            self.flush_segment()?;
        }
        Ok(())
    }

    /// Close the writer without committing it and without any I/O (Issue
    /// #1492).
    ///
    /// Everything since the last commit is discarded: the buffer, the
    /// deletions, and the segments an automatic flush wrote, whose files no
    /// manifest lists and the next open sweeps. Dropping the writer then
    /// commits nothing. The engine abandons its writer when it is dropped
    /// after it stopped accepting writes, so that the replay of the WAL,
    /// not this writer's state, decides what the index holds.
    pub fn abandon(&mut self) {
        self.closed = true;
    }

    /// Add an already analyzed document to the index with a specific document ID.
    pub fn upsert_analyzed_document(
        &mut self,
        doc_id: u64,
        analyzed_doc: AnalyzedDocument,
    ) -> Result<()> {
        self.buffer_analyzed(doc_id, analyzed_doc)?;
        self.flush_if_full()
    }

    /// Buffer an already analyzed document under `doc_id` without
    /// replacing anything and without flushing: the body of
    /// [`Self::upsert_analyzed_document`] and
    /// [`Self::buffer_analyzed_document`].
    fn buffer_analyzed(&mut self, doc_id: u64, analyzed_doc: AnalyzedDocument) -> Result<()> {
        self.check_closed()?;

        // Checked before anything changes, so a writer that has buffered
        // `u32::MAX` entries since its last flush rejects the document
        // whole. Unreachable in practice: that many entries would need
        // hundreds of gigabytes of buffer.
        let seq = self.next_seq;
        let next_seq = seq.checked_add(1).ok_or_else(|| {
            LaurusError::index(
                "Writer buffered u32::MAX entries since its last flush; flush before adding more"
                    .to_string(),
            )
        })?;

        // Update next_doc_id if necessary to avoid ID collisions
        if doc_id >= self.next_doc_id {
            self.next_doc_id = doc_id + 1;
        }

        // A removed version of this id may still have postings in the
        // in-memory index. They carry the same doc_id as the postings about
        // to be added, so once added nothing could tell them apart: purge
        // them first (Issue #1168). This covers a same-id re-upsert and a
        // delete followed by a re-upsert alike.
        if self.stale_doc_ids.contains(&doc_id) {
            self.purge_stale_postings();
        }

        // Destructured in full so a new `AnalyzedDocument` field cannot be
        // silently dropped here: it must be either indexed or buffered.
        let AnalyzedDocument {
            field_terms,
            stored_fields,
            field_lengths,
            point_values,
            highlight_tokens,
            term_readings,
        } = analyzed_doc;

        // The postings are the only consumer of the analyzed terms, so they
        // are dropped once indexed rather than buffered too (Issue #1168).
        self.add_analyzed_document_to_index(doc_id, &field_terms)?;
        drop(field_terms);

        // Points go to the per-field columns, tagged with this entry's
        // sequence number (Issue #1165). Nothing fallible runs between here
        // and the push below, so the columns never hold points of an entry
        // that was not buffered.
        for (field, points) in point_values {
            self.point_columns.append(field, seq, points);
        }
        self.next_seq = next_seq;

        // The readings go to the segment's counts (Issue #2019). A version
        // of the document removed before the flush keeps its counts, as a
        // deleted document does in a merge.
        for (field, readings) in &term_readings {
            self.reading_counts.add_document(field, readings);
        }

        // Buffer the rest with the assigned ID
        let buffered = BufferedDocument {
            stored_fields,
            field_lengths,
            highlight_tokens,
            seq,
        };
        self.track_buffered(&buffered);
        self.buffered_docs.push((doc_id, buffered));
        self.buffered_doc_ids.insert(doc_id);
        self.stats.docs_added += 1;

        Ok(())
    }

    /// Add an already analyzed document to the index with automatic ID assignment.
    /// Returns the assigned document ID.
    ///
    /// This method allows you to add pre-analyzed documents directly,
    /// bypassing the internal document analysis step. This is useful when:
    /// - You want to use DocumentParser explicitly for better control
    /// - You have pre-tokenized documents from external systems
    /// - You need to customize the analysis process
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// use laurus::lexical::core::document::Document;
    /// use laurus::lexical::core::field::{FieldOption, TextOption};
    /// use laurus::lexical::core::parser::DocumentParser;
    /// use laurus::analysis::analyzer::per_field::PerFieldAnalyzer;
    /// use laurus::analysis::analyzer::standard::StandardAnalyzer;
    /// use laurus::lexical::index::inverted::writer::{InvertedIndexWriter, InvertedIndexWriterConfig};
    /// use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
    /// use laurus::storage::StorageConfig;
    /// use std::collections::HashMap;
    /// use std::sync::Arc;
    ///
    /// let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    /// let per_field = PerFieldAnalyzer::new(Arc::new(StandardAnalyzer::new().unwrap()));
    /// let mut fields = HashMap::new();
    /// fields.insert("title".to_string(), FieldOption::Text(TextOption::default()));
    /// let config = InvertedIndexWriterConfig {
    ///     analyzer: Arc::new(per_field.clone()),
    ///     fields: fields.clone(),
    ///     ..Default::default()
    /// };
    /// let mut writer = InvertedIndexWriter::new(storage, config).unwrap();
    ///
    /// let doc = Document::builder()
    ///     .add_text("title", "Rust Programming")
    ///     .build();
    ///
    /// // `.with_fields(fields)` makes the parser apply the same
    /// // indexed/stored gating `add_document` would for the same schema
    /// // (Issue #1114) -- pass the writer config's own `fields` map to
    /// // keep the two paths in agreement.
    /// let doc_parser = DocumentParser::new(Arc::new(per_field)).with_fields(fields);
    /// let analyzed = doc_parser.parse(doc).unwrap();
    /// let doc_id = writer.add_analyzed_document(analyzed).unwrap();
    /// ```
    pub fn add_analyzed_document(&mut self, analyzed_doc: AnalyzedDocument) -> Result<u64> {
        self.check_closed()?;

        // Assign document ID using shard-prefixed strategy
        let local_id = self.next_doc_id;
        self.next_doc_id += 1;
        let doc_id = crate::util::id::create_doc_id(self.config.shard_id, local_id);

        // Add the analyzed document with the assigned ID
        self.upsert_analyzed_document(doc_id, analyzed_doc)?;

        Ok(doc_id)
    }

    /// Find the internal document ID for a given term (field:value).
    ///
    /// This searches both the in-memory buffer (uncommitted) and, in the future,
    /// persisted segments (committed).
    ///
    /// Currently only searches the in-memory buffer for NRT (Near Real-Time) lookups.
    pub fn find_doc_id_by_term(&self, field: &str, term: &str) -> Result<Option<u64>> {
        let full_term = format!("{field}:{term}");

        // 1. Check in-memory inverted index. The index may hold stale postings
        // for docs removed since the last rebuild (deferred under #828), so keep
        // only ids still in the live buffer and return the highest (latest).
        if let Some(posting_list) = self.inverted_index.get_posting_list(&full_term)
            && let Some(doc_id) = posting_list
                .postings
                .iter()
                .map(|p| p.doc_id)
                .filter(|id| self.buffered_doc_ids.contains(id))
                .max()
        {
            return Ok(Some(doc_id));
        }

        // 2. TODO: Check persisted segments
        // This requires opening readers for existing segments, which is expensive if done on every write.
        // For now, we rely on the upper layer (LexicalStore/HybridEngine) to check committed segments via Readers,
        // and use this method specifically for the "In-Memory / NRT" part of the check.
        // Or we implement a BloomFilter cache for segments here.

        Ok(None)
    }

    /// Find all internal document IDs for a given term (field:value).
    ///
    /// Searches everything this writer is responsible for that a shared
    /// searcher cannot yet see: the in-memory buffer, and the segments
    /// flushed since the last commit.
    ///
    /// The second half matters because `flush_segment` fires automatically
    /// at `max_buffered_docs` and empties the buffer. Without it a document
    /// written earlier in an uncommitted batch stopped resolving by `_id`,
    /// which silently broke `get` and `delete` for it and let a later
    /// document with the same `_id` fail to supersede it (#1016).
    ///
    /// # Arguments
    ///
    /// * `field` - Field to look the term up in.
    /// * `term` - Term to look up.
    ///
    /// # Returns
    ///
    /// The matching document ids, or `None` when there are none.
    fn find_doc_ids_by_term(&self, field: &str, term: &str) -> Result<Option<Vec<u64>>> {
        let full_term = format!("{field}:{term}");
        let mut seen = AHashSet::new();
        let mut ids: Vec<u64> = Vec::new();

        // 1. In-memory buffer. The index may hold stale postings for docs
        // removed since the last rebuild (deferred under #828), so keep only
        // ids still in the live buffer; a same-id re-upsert can also leave
        // two postings for one id, so dedup.
        if let Some(posting_list) = self.inverted_index.get_posting_list(&full_term) {
            ids.extend(
                posting_list
                    .postings
                    .iter()
                    .map(|p| p.doc_id)
                    .filter(|id| self.buffered_doc_ids.contains(id) && seen.insert(*id)),
            );
        }

        // 2. Segments flushed but not yet committed. Usually empty, in
        // which case this loop costs nothing. A copy superseded since its
        // flush is skipped by asking this segment's own deletion bitmap
        // (Issue #1207). The flat `pending_deletions` set used here named
        // the id rather than the copy, so it also hid a newer version of the
        // id that a later flush had written. No deletion manager means
        // nothing was superseded: it is created before the first bit is
        // set, and never on this lookup path.
        for segment in &self.flushed_segments {
            let Some(mut postings) = segment.postings(field, term)? else {
                continue;
            };
            let segment_id = &segment.segment_info().segment_id;
            while postings.next()? {
                let doc_id = postings.doc_id();
                let superseded = self
                    .deletion_manager
                    .as_ref()
                    .is_some_and(|manager| manager.is_deleted(segment_id, doc_id));
                if !superseded && seen.insert(doc_id) {
                    ids.push(doc_id);
                }
            }
        }

        if ids.is_empty() {
            Ok(None)
        } else {
            Ok(Some(ids))
        }
    }

    /// Analyze a document into terms.
    fn analyze_document(&self, doc: Document) -> Result<AnalyzedDocument> {
        self.config.analyze_fields(
            doc.fields
                .iter()
                .map(|(name, value)| (name.as_str(), value)),
        )
    }

    /// Add a document's analyzed terms to the inverted index.
    fn add_analyzed_document_to_index(
        &mut self,
        doc_id: u64,
        field_terms: &AHashMap<String, Vec<AnalyzedTerm>>,
    ) -> Result<()> {
        for (field_name, terms) in field_terms {
            let store_positions = self.config.stores_term_positions(field_name);

            // `terms` holds one `AnalyzedTerm` per occurrence, so the same
            // term text can appear multiple times (e.g. "cat cat cat").
            // `PostingList::add_posting` merges at most one posting per call
            // into the existing one for this doc — calling it once per
            // occurrence with a positions-less posting would have each
            // occurrence's `AnalyzedTerm::frequency` (itself already a
            // running occurrence count) added on top of the previous
            // occurrences', turning 3 occurrences into a triangular-number
            // frequency of 6 instead of 3. Aggregate occurrences per term
            // first so exactly one posting is added per (doc, term) pair.
            let mut per_term: AHashMap<&str, Vec<&AnalyzedTerm>> = AHashMap::new();
            for analyzed_term in terms {
                per_term
                    .entry(analyzed_term.term.as_str())
                    .or_default()
                    .push(analyzed_term);
            }

            for (term, occurrences) in per_term {
                let full_term = format!("{field_name}:{term}");

                let posting = if store_positions {
                    let positions = occurrences.iter().map(|t| t.position).collect();
                    Posting::with_positions(doc_id, positions)
                } else {
                    // With more than one occurrence, `frequency` is a
                    // running per-occurrence count (or, for non-text
                    // fields, always 1), so only `occurrences.len()` is
                    // meaningful — same as before. A single occurrence is
                    // ambiguous: it is either a genuine one-time term
                    // (`frequency: 1`) or a segment merge's replay of an
                    // entire frequency-only posting, collapsed into one
                    // `AnalyzedTerm` that carries the source segment's
                    // already-aggregated frequency
                    // (`merge_engine::replay_segment_into_writer`).
                    // Trusting that occurrence's `frequency` resolves both
                    // cases correctly and lets the replayed frequency
                    // survive the rebuild (#1234).
                    let frequency = match occurrences.as_slice() {
                        [only] => only.frequency,
                        _ => occurrences.len() as u32,
                    };
                    Posting::with_frequency(doc_id, frequency)
                };

                self.inverted_index.add_posting(full_term, posting);
                self.stats.total_postings += 1;
            }
        }

        self.stats.unique_terms = self.inverted_index.term_count();
        Ok(())
    }

    /// Check if we should flush the current segment.
    /// Whether a stored value is worth a DocValues column (#1047).
    ///
    /// DocValues serves sorting and faceting only, and both fall back to
    /// reading the stored document when a column is absent
    /// ([`TopFieldCollector::get_field_value`], `FacetCollector::collect_doc`)
    /// — so excluding a value from DocValues costs a stored-document decode
    /// per hit, not correctness (#1053). `Vector` values genuinely have no
    /// ordering ([`sort_type_rank`] gives every `Vector` the same rank, so
    /// they always compare as ties regardless of where the value comes
    /// from); `Bytes` *does* order lexicographically (`compare_sort_key`'s
    /// explicit `Bytes` arm) but is excluded anyway, purely because copying
    /// it into a second on-disk structure doubles what the segment writes
    /// for no benefit — a thumbnail or a small blob is often the largest
    /// value in the document, and the stored-document fallback already
    /// recovers correct ordering when one is needed.
    ///
    /// [`sort_type_rank`]: crate::lexical::query::collector
    /// [`TopFieldCollector::get_field_value`]: crate::lexical::query::collector::TopFieldCollector
    pub(crate) fn is_doc_values_candidate(value: &crate::data::DataValue) -> bool {
        !matches!(
            value,
            crate::data::DataValue::Bytes(_, _)
                | crate::data::DataValue::Vector(_)
                | crate::data::DataValue::VectorArray(_)
        )
    }

    /// Estimate the heap a [`BufferedDocument`] occupies while buffered.
    ///
    /// Deliberately an estimate, not an exact accounting: it exists to keep
    /// `max_buffer_memory` proportional to what a document actually costs, so
    /// stored-payload-heavy documents cannot slip past the flush budget
    /// (#557). Stored values scale with document content; field lengths and
    /// the buffer entry itself are a fixed cost per field and per document.
    /// Analyzed terms and BKD points are not buffered per document (Issues
    /// #1168, #1165): the posting index and the point columns count their
    /// own heap instead (see [`Self::estimate_memory_usage`]).
    fn estimate_buffered_size(doc: &BufferedDocument) -> usize {
        /// Per-field overhead: the name plus its slot in each of the maps.
        const FIELD_OVERHEAD: usize = 64;

        let mut bytes = std::mem::size_of::<(u64, BufferedDocument)>();

        for name in doc.field_lengths.keys() {
            bytes += FIELD_OVERHEAD + name.len();
        }

        for (name, value) in &doc.stored_fields {
            bytes += FIELD_OVERHEAD + name.len() + Self::estimate_value_size(value);
        }

        // The `.hlo` records (Issue #596) stay buffered until the flush too.
        for (name, record) in &doc.highlight_tokens {
            bytes += FIELD_OVERHEAD + name.len() + record.capacity();
        }

        bytes
    }

    /// Estimate the heap a stored [`DataValue`] occupies.
    fn estimate_value_size(value: &crate::data::DataValue) -> usize {
        use crate::data::DataValue;

        let inline = std::mem::size_of::<DataValue>();
        let heap = match value {
            DataValue::Text(s) => s.len(),
            DataValue::Bytes(b, mime) => b.len() + mime.as_ref().map_or(0, String::len),
            DataValue::Vector(v) => v.len() * std::mem::size_of::<f32>(),
            DataValue::Int64Array(v) => v.len() * std::mem::size_of::<i64>(),
            DataValue::Float64Array(v) => v.len() * std::mem::size_of::<f64>(),
            DataValue::GeoArray(v) => v.len() * std::mem::size_of::<crate::data::GeoPoint>(),
            DataValue::GeoEcefArray(v) => {
                v.len() * std::mem::size_of::<crate::data::GeoEcefPoint>()
            }
            DataValue::DateTimeArray(v) => {
                v.len() * std::mem::size_of::<chrono::DateTime<chrono::Utc>>()
            }
            DataValue::BoolArray(v) => v.len(),
            DataValue::TextArray(v) => {
                v.iter().map(String::len).sum::<usize>() + v.len() * std::mem::size_of::<String>()
            }
            DataValue::BytesArray(v) => {
                v.iter()
                    .map(|(data, mime)| data.len() + mime.as_ref().map_or(0, String::len))
                    .sum::<usize>()
                    + v.len() * std::mem::size_of::<(Vec<u8>, Option<String>)>()
            }
            DataValue::VectorArray(v) => {
                v.iter()
                    .map(|vector| vector.len() * std::mem::size_of::<f32>())
                    .sum::<usize>()
                    + v.len() * std::mem::size_of::<Vec<f32>>()
            }
            // The remaining variants are fixed-size and already covered by
            // `size_of::<DataValue>()`.
            _ => 0,
        };
        inline + heap
    }

    fn should_flush(&self) -> bool {
        self.buffered_docs.len() >= self.config.max_buffered_docs
            || self.estimate_memory_usage() >= self.config.max_buffer_memory
    }

    /// Estimate current memory usage.
    ///
    /// None of the parts walks the buffered documents or postings: this runs
    /// from [`Self::should_flush`] on every document, so doing so would make
    /// ingestion quadratic. The buffered-document part is a running total
    /// maintained by [`Self::track_buffered`] and the removal path. The
    /// posting index counts its own heap (Issue #1168): postings grow with
    /// every term occurrence, not with the vocabulary, so a per-distinct-term
    /// constant undercounts long text by a wide margin. The point columns
    /// are summed from their capacities, one step per point field (Issue
    /// #1165); points of removed documents stay counted until the columns
    /// are dropped, because their memory is not returned before then.
    fn estimate_memory_usage(&self) -> usize {
        self.buffered_bytes + self.inverted_index.heap_bytes() + self.point_columns.heap_bytes()
    }

    /// Public wrapper over [`Self::estimate_memory_usage`] for callers
    /// outside this module (Issue #1164: a bounded merge checks this after
    /// replaying each source segment to decide whether to roll over to a
    /// new output segment).
    pub(crate) fn buffered_memory_usage(&self) -> usize {
        self.estimate_memory_usage()
    }

    /// Add `doc`'s estimated footprint to the buffered total.
    fn track_buffered(&mut self, doc: &BufferedDocument) {
        self.buffered_bytes = self
            .buffered_bytes
            .saturating_add(Self::estimate_buffered_size(doc));
    }

    /// Empty everything that holds buffered documents: the entries, their
    /// postings, their points, and the bookkeeping over them. Shared by a
    /// successful flush, a merge flush, and a rollback, so none of them can
    /// leave one of these behind. The point columns are dropped rather than
    /// cleared so their capacity is returned and counted out of
    /// [`Self::estimate_memory_usage`].
    fn reset_buffer(&mut self) {
        self.buffered_docs.clear();
        self.buffered_bytes = 0;
        self.buffered_doc_ids.clear();
        self.stale_doc_ids.clear();
        self.inverted_index = TermPostingIndex::new();
        self.point_columns = PointColumns::default();
        self.reading_counts = ReadingCounts::default();
        self.next_seq = 0;
    }

    /// Add a source segment's reading counts (Issue #2019) to the segment
    /// being buffered, for each field `keep` accepts: a merge adds up its
    /// sources' counts, as it has no tokens to read them from.
    pub(crate) fn add_reading_counts(
        &mut self,
        part: &ReadingsReader,
        keep: impl Fn(&str) -> bool,
    ) {
        self.reading_counts.add_part(part, keep);
    }

    /// Flush the current segment to disk.
    ///
    /// On failure the documents stay buffered (Issue #1492): the buffer is
    /// reset only once the segment is written and a reader over it opened,
    /// so a later flush or the commit writes the same documents again under
    /// a new segment name. The failed attempt's files, which nothing
    /// publishes, are swept by the next open.
    fn flush_segment(&mut self) -> Result<()> {
        if self.buffered_docs.is_empty() {
            return Ok(());
        }

        // Materialize any deferred removals (#828) so the in-memory index
        // matches `buffered_docs` before it is written to disk.
        self.purge_stale_postings();

        // Reserve the generation ordinal from the shared counter (#1024) —
        // at flush time, not at construction, so a merge that ran since
        // this writer was built cannot end up tied with (or above) this
        // segment's generation. Handle-less writers keep their local
        // counter, seeded by the constructor scan.
        if let Some(manifest) = &self.segment_manifest {
            self.current_segment = super::segment_manifest::reserve_generation(manifest);
        }
        let segment_name = format!("{}_{:06}", self.config.segment_prefix, self.current_segment);

        // A buffer flush is not a publication: these documents are not
        // committed yet, so discovery must skip the segment until `commit`
        // publishes it (#1017).
        self.write_segment_files(&segment_name)?;

        // Mirror the freshly written `.meta` into the segment-range cache
        // (Issue #559 / #864) so an overwrite of one of these docs later in
        // this writer's life resolves without rescanning storage.
        self.extend_segment_cache(&segment_name);

        // Keep a reader over the segment just written so `_id` lookups
        // survive the buffer being emptied below (#1016). Built from the
        // same `SegmentInfo` the `.meta` was serialised from, and before
        // the buffers that description is computed from are cleared.
        self.flushed_segments.push(
            SegmentReader::open(self.segment_info_for(&segment_name), self.storage.clone())?
                // `_id` lookups against this segment take the `.post`-less
                // scan only if the part is lost, but keep the analyzer
                // invariant uniform (Issue #1196).
                .with_analyzer(self.config.analyzer.clone()),
        );

        // Remember to publish it at the next commit (#1017). The full
        // description is retained so publication needs no re-read (#1021);
        // the commit's manifest save sets its `has_deletions` flag if it is
        // deleted from before then (#1809).
        self.pending_publish
            .push(self.segment_info_for(&segment_name));

        self.reset_buffer();

        self.current_segment += 1;
        self.stats.segments_created += 1;

        Ok(())
    }

    /// Write all per-segment files for the currently buffered documents under
    /// `segment_name`, returning the written file paths.
    ///
    /// Shared by the normal flush path ([`Self::flush_segment`]) and the merge
    /// path ([`Self::flush_buffered_to_segment`], Issue #753) so both produce an
    /// identical, complete, typed segment. Does not touch buffers or the
    /// auto-naming counter — callers manage those.
    ///
    /// # Arguments
    ///
    /// * `segment_name` - Name the segment's files are written under.
    fn write_segment_files(&self, segment_name: &str) -> Result<Vec<String>> {
        // Which entries' points to write: those still buffered. Worked out
        // before anything is created, together with the column list, which
        // fails on a field whose live points have two dimensionalities and
        // so must not leave a partial segment behind.
        let live = self.live_entries();
        let point_columns = self.point_columns.flush_columns(|seq| live[seq as usize])?;
        // Data files only (#1024): a segment becomes discoverable through
        // the manifest at publication, never through its files — which is
        // also what makes a crash mid-write harmless (the sweep reclaims
        // unreferenced files at the next open).
        //
        // The same orchestration serves both layouts (#554): loose files
        // (one create per part) or one compound container (`.cfs` — one
        // create, one fsync). The parts themselves cannot tell the
        // difference: the sink hands them a `StorageOutput` either way.
        let mut sink = if self.config.use_compound {
            PartSink::Compound(super::compound::CompoundSegmentWriter::create(
                self.storage.as_ref(),
                segment_name,
            )?)
        } else {
            PartSink::Loose {
                storage: self.storage.as_ref(),
                segment_name: segment_name.to_string(),
                paths: Vec::new(),
            }
        };
        // Built once and shared by `write_inverted_index` (BM25 score-bound
        // precomputation) and `write_norms` (the `.norms` part itself) —
        // #555 Phase 3. A single instance is what guarantees the two agree
        // on the same decoded (quantised-then-decoded) length; two
        // independent traversals of `buffered_docs` (as `.lens`/`.fstats`
        // did) is how the score bound and the on-disk length could
        // silently diverge once quantisation was introduced.
        let mut norms = NormsBuilder::from_buffered(&self.buffered_docs);
        let term_totals = self.write_inverted_index(&mut sink, &norms)?;
        // Each field's term totals, counted as the dictionary was written,
        // go in `.norms` (Issue #2004).
        norms.set_term_totals(term_totals);
        self.write_stored_documents(&mut sink)?;
        // `.lens`/`.fstats` are no longer written (#555 Phase 5); `.norms`
        // is the sole field-length/statistics source. A segment that still
        // carries `.lens`/`.fstats` instead is refused with a rebuild error
        // (#1121).
        self.write_norms(&mut sink, &norms)?;
        // The same sorted, deduplicated ids the `.norms` slot map records.
        self.write_doc_ids(&mut sink, norms.doc_ids())?;
        self.write_doc_values(&mut sink)?;
        self.write_bkd_trees(&mut sink, &point_columns, &live)?;
        self.write_highlight_offsets(&mut sink, norms.doc_ids())?;
        self.write_readings(&mut sink)?;
        sink.finish()
    }

    /// Write the `.rdg` part (Issue #2019): the reading counts of every
    /// field that records them. A segment with none gets no part.
    fn write_readings(&self, sink: &mut PartSink<'_>) -> Result<()> {
        if self.reading_counts.is_empty() {
            return Ok(());
        }
        let output = sink.part(READINGS_SUFFIX)?;
        let mut writer = StructWriter::new(output);
        self.reading_counts.write_to(&mut writer)?;
        writer.close()?;
        sink.seal()?;
        Ok(())
    }

    /// Write the `.hlo` part (Issue #596): the tokens of every field that
    /// stores them, over the segment's doc ids. A segment none of whose
    /// documents stores any gets no part.
    fn write_highlight_offsets(&self, sink: &mut PartSink<'_>, doc_ids: &[u64]) -> Result<()> {
        let Some(builder) = HighlightOffsetsBuilder::from_buffered(doc_ids, &self.buffered_docs)
        else {
            return Ok(());
        };
        let output = sink.part(HIGHLIGHT_OFFSETS_SUFFIX)?;
        let mut writer = StructWriter::new(output);
        builder.write_to(&mut writer)?;
        writer.close()?;
        sink.seal()?;
        Ok(())
    }

    /// Flush the currently buffered documents to a caller-named segment,
    /// returning the written file paths (Issue #753).
    ///
    /// Unlike `Self::flush_segment`, the segment name is supplied by the
    /// caller (the merge engine names the merged segment) and the auto-naming
    /// counter is left untouched. Buffers are cleared afterwards so the writer
    /// can be dropped. Returns an empty vector when nothing is buffered.
    ///
    /// # Arguments
    ///
    /// * `segment_name` - Name the merged segment's files are written under.
    pub fn flush_buffered_to_segment(&mut self, segment_name: &str) -> Result<Vec<String>> {
        if self.buffered_docs.is_empty() {
            return Ok(Vec::new());
        }
        // Materialize any deferred removals (#828) before writing. The merge
        // path only adds distinct, pre-deduped docs so this is normally a no-op,
        // but it keeps the invariant if that ever changes.
        self.purge_stale_postings();
        // Published immediately, unlike a buffer flush. The merge's inputs
        // were already visible, and the merge engine deletes them once this
        // returns — hiding the output until some later commit would make an
        // `optimize()` lose everything it just consolidated (#1017).
        let paths = self.write_segment_files(segment_name)?;
        self.extend_segment_cache(segment_name);
        self.reset_buffer();
        self.stats.segments_created += 1;
        Ok(paths)
    }

    /// Write the inverted index to storage.
    /// Write the `.post` and `.dict` parts, and return each field's term
    /// totals (Issue #2004), counted on the way.
    fn write_inverted_index(
        &self,
        sink: &mut PartSink<'_>,
        norms: &NormsBuilder,
    ) -> Result<BTreeMap<String, TermTotals>> {
        // Write posting lists
        let posting_output = sink.part("post")?;
        let mut posting_writer = StructWriter::new(posting_output);

        let mut term_dict_builder = TermDictionaryBuilder::new();
        let mut term_totals: BTreeMap<String, TermTotals> = BTreeMap::new();

        // Collect and sort terms for deterministic output
        let mut terms: Vec<_> = self.inverted_index.terms().collect();
        terms.sort();

        // Reused from term to term.
        let mut scratch = EncodeScratch::default();
        let mut encoded = Vec::new();
        for term in terms {
            if let Some(posting_list) = self.inverted_index.get_posting_list(term) {
                let start_offset = posting_writer.position();

                // Write posting list in format v5, whose blocks a reader
                // decodes one at a time (Issue #589). Every posting here has
                // the default weight, which v5 does not store (#553). The
                // `.dict` records version 5.
                encoded.clear();
                posting_list.encode_v5(&mut encoded, &mut scratch)?;
                posting_writer.write_raw(&encoded)?;

                let end_offset = posting_writer.position();
                let length = end_offset - start_offset;

                // The internal term key is `"<field>:<term>"`; split on
                // the first `:` to recover the field name. Terms that
                // somehow lack a field prefix get a `0.0` factor and
                // the BM25 scorer will fall back to the loose bound.
                // The term's field for its totals (Issue #2004): the longest
                // field name with lengths that the key starts with, since a
                // field name may hold `:`. A field with no lengths has no
                // `.norms` column to keep totals in.
                if let Some(field_name) = norms.field_of_term_key(term) {
                    match term_totals.get_mut(field_name) {
                        Some(totals) => totals.add_term(posting_list.total_frequency),
                        None => {
                            let mut totals = TermTotals::default();
                            totals.add_term(posting_list.total_frequency);
                            term_totals.insert(field_name.to_string(), totals);
                        }
                    }
                }
                let (max_score_factor, block_max) = match term.split_once(':') {
                    Some((field_name, _)) => {
                        let avg_len = norms.avg_length_f32(field_name);
                        let term_factor = Self::compute_term_max_score_factor(
                            posting_list,
                            field_name,
                            avg_len,
                            norms,
                        );
                        // Compute per-block max-impact metadata for
                        // block-max pruning (#403 PR-C). A term with no
                        // postings naturally produces no blocks.
                        let blocks =
                            Self::compute_term_block_max(posting_list, field_name, avg_len, norms);
                        (term_factor, blocks)
                    }
                    None => (0.0_f32, Vec::new()),
                };

                // Add to term dictionary
                let term_info = TermInfo::with_block_max(
                    start_offset,
                    length,
                    posting_list.doc_frequency,
                    posting_list.total_frequency,
                    max_score_factor,
                    block_max,
                );
                term_dict_builder.add_term(term.clone(), term_info);
            }
        }

        posting_writer.close()?;
        sink.seal()?;

        // Write term dictionary
        let dict_output = sink.part("dict")?;
        let mut dict_writer = StructWriter::new(dict_output);

        let term_dict = term_dict_builder.build()?;
        term_dict.write_to_storage(&mut dict_writer)?;
        dict_writer.close()?;
        sink.seal()?;

        Ok(term_totals)
    }

    /// Compute the per-term tightened BM25 TF-component upper bound
    /// using the default `k1 = 1.2`, `b = 0.75` parameters and the
    /// segment's average field length (#403 PR-B2).
    ///
    /// Returns the maximum of
    /// `(tf · (k1 + 1)) / (tf + k1 · (1 - b + b · (L / avg_L)))`
    /// taken over every posting in `posting_list`. `0.0` if the
    /// posting list is empty or no doc lengths are resolvable.
    ///
    /// `L` is read via [`NormsBuilder::decoded_length`] — the same
    /// quantised-then-decoded value the reader will substitute back in at
    /// search time (#555) — not the exact length, so this bound stays a
    /// true upper bound once `.norms` is what the reader consults.
    fn compute_term_max_score_factor(
        posting_list: &crate::lexical::index::inverted::core::posting::PostingList,
        field_name: &str,
        avg_field_length: f32,
        norms: &NormsBuilder,
    ) -> f32 {
        const K1: f32 = 1.2;
        const B: f32 = 0.75;

        let mut max_factor: f32 = 0.0;
        for posting in &posting_list.postings {
            let tf = posting.frequency as f32;
            if tf == 0.0 {
                continue;
            }
            let field_len = norms
                .decoded_length(posting.doc_id, field_name)
                .unwrap_or(0) as f32;
            let len_ratio = if avg_field_length > 0.0 {
                field_len / avg_field_length
            } else {
                1.0
            };
            let denom = tf + K1 * (1.0 - B + B * len_ratio);
            if denom == 0.0 {
                continue;
            }
            let factor = (tf * (K1 + 1.0)) / denom;
            if factor > max_factor {
                max_factor = factor;
            }
        }
        max_factor
    }

    /// Compute the per-block max-impact metadata used by block-max pruning
    /// (#403 PR-C). Walks the posting list in
    /// [`BLOCK_SIZE`](crate::lexical::index::structures::dictionary::BLOCK_SIZE)-wide
    /// chunks and records `(last_doc_id, max_factor)` for each block.
    ///
    /// `max_factor` is computed with the same formula as
    /// [`Self::compute_term_max_score_factor`] but restricted to the
    /// block's postings; the per-term factor is the max over all per-
    /// block factors.
    fn compute_term_block_max(
        posting_list: &crate::lexical::index::inverted::core::posting::PostingList,
        field_name: &str,
        avg_field_length: f32,
        norms: &NormsBuilder,
    ) -> Vec<crate::lexical::index::structures::dictionary::BlockMax> {
        use crate::lexical::index::structures::dictionary::{BLOCK_SIZE, BlockMax};

        const K1: f32 = 1.2;
        const B: f32 = 0.75;

        if posting_list.postings.is_empty() {
            return Vec::new();
        }

        let mut blocks = Vec::with_capacity(posting_list.postings.len().div_ceil(BLOCK_SIZE));
        for chunk in posting_list.postings.chunks(BLOCK_SIZE) {
            let mut block_max: f32 = 0.0;
            for posting in chunk {
                let tf = posting.frequency as f32;
                if tf == 0.0 {
                    continue;
                }
                let field_len = norms
                    .decoded_length(posting.doc_id, field_name)
                    .unwrap_or(0) as f32;
                let len_ratio = if avg_field_length > 0.0 {
                    field_len / avg_field_length
                } else {
                    1.0
                };
                let denom = tf + K1 * (1.0 - B + B * len_ratio);
                if denom == 0.0 {
                    continue;
                }
                let factor = (tf * (K1 + 1.0)) / denom;
                if factor > block_max {
                    block_max = factor;
                }
            }
            // `chunks` always yields at least one element (we early-
            // returned on empty above), so unwrap is safe.
            let last_doc_id = chunk.last().unwrap().doc_id;
            blocks.push(BlockMax {
                last_doc_id,
                max_factor: block_max,
            });
        }
        blocks
    }

    /// Write stored documents to storage, chunked and LZ4-compressed
    /// (Issue #548). See
    /// [`crate::lexical::index::structures::stored_fields`] for the format.
    fn write_stored_documents(&self, sink: &mut PartSink<'_>) -> Result<()> {
        let stored_output = sink.part("docs")?;
        let mut stored_writer = StructWriter::new(stored_output);
        crate::lexical::index::structures::stored_fields::StoredFieldsWriter::write_to(
            &mut stored_writer,
            &self.buffered_docs,
        )?;
        stored_writer.close()?;
        sink.seal()?;
        Ok(())
    }

    /// Write the `.norms` segment part (Issue #555): a columnar,
    /// 1-byte-quantised field-length column that replaces the old
    /// `.lens`/`.fstats` files.
    fn write_norms(&self, sink: &mut PartSink<'_>, norms: &NormsBuilder) -> Result<()> {
        let norms_output = sink.part("norms")?;
        let mut norms_writer = StructWriter::new(norms_output);
        norms.write_to(&mut norms_writer)?;
        norms_writer.close()?;
        sink.seal()?;
        Ok(())
    }

    /// Write the `.ids` part: exactly the doc ids this segment holds, which
    /// a deletion consults before marking a document in it (Issue #1210).
    fn write_doc_ids(&self, sink: &mut PartSink<'_>, doc_ids: &[u64]) -> Result<()> {
        let output = sink.part(DOC_ID_SET_SUFFIX)?;
        write_doc_id_set(output, doc_ids)?;
        sink.seal()?;
        Ok(())
    }

    /// Write the `.dv` part.
    ///
    /// Each column is built from the buffer here, at flush time, and one
    /// column is collected, serialized and dropped before the next (Issue
    /// #1168). Building every column at upsert time instead, as a
    /// writer-wide DocValues buffer used to, kept a second copy of every
    /// eligible value alive until the flush — and the flush is the peak.
    /// The filter is the one the upsert path used to apply
    /// (`is_doc_values_candidate` and `stores_doc_values`); see
    /// [`Self::pin_field_doc_values`] for why applying it at flush time
    /// gives the same columns.
    fn write_doc_values(&self, sink: &mut PartSink<'_>) -> Result<()> {
        // Pass 1: which columns exist, and how many values each holds.
        let mut column_sizes: BTreeMap<&str, usize> = BTreeMap::new();
        for (_, doc) in &self.buffered_docs {
            for (field_name, value) in &doc.stored_fields {
                if Self::is_doc_values_candidate(value) && self.config.stores_doc_values(field_name)
                {
                    *column_sizes.entry(field_name.as_str()).or_default() += 1;
                }
            }
        }

        // Pass 2, lazily: one column at a time, in field-name order.
        let columns = column_sizes.into_iter().map(|(field_name, size)| {
            let mut values = Vec::with_capacity(size);
            // Newest first, so that after the stable sort `dedup_by_key`
            // keeps the value buffered last for a doc_id — the
            // last-write-wins a doc_id-keyed map used to give.
            for (doc_id, doc) in self.buffered_docs.iter().rev() {
                if let Some(value) = doc.stored_fields.get(field_name)
                    && Self::is_doc_values_candidate(value)
                {
                    values.push((*doc_id, value.clone()));
                }
            }
            values.sort_by_key(|(doc_id, _)| *doc_id);
            values.dedup_by_key(|(doc_id, _)| *doc_id);
            (field_name, values)
        });

        let mut output = sink.part("dv")?;
        doc_values::write_columns(&mut output, columns)?;
        output.flush()?;
        sink.seal()?;
        Ok(())
    }

    /// Whether each entry sequence number belongs to an entry still in
    /// [`Self::buffered_docs`], indexed by sequence number (Issue #1165).
    /// The point columns only hold sequence numbers below
    /// [`Self::next_seq`], so every point's entry has a slot.
    fn live_entries(&self) -> Vec<bool> {
        let mut live = vec![false; self.next_seq as usize];
        for (_, doc) in &self.buffered_docs {
            if let Some(slot) = live.get_mut(doc.seq as usize) {
                *slot = true;
            }
        }
        live
    }

    /// Write one BKD tree per point-bearing field, in field-name order, from
    /// `columns` (see [`PointColumns::flush_columns`]), skipping every point
    /// whose entry `live` marks as removed.
    ///
    /// Each column holds a field's points in arrival order, which is the
    /// order entries were pushed onto [`Self::buffered_docs`], with each
    /// entry's points in document order (Issue #1165). Points carry their
    /// entry's sequence number, resolved to a doc id here, at the only
    /// stage that needs one. [`BKDWriter::write_sorted_by_doc_id`] then
    /// feeds the live points to the builder stably sorted by doc id, the
    /// order the writer used to copy them into a flat buffer in, so the
    /// trees are byte-identical to that copy's without making it. A doc id
    /// buffered twice (Issue #1210) contributes both entries' points, in
    /// push order.
    fn write_bkd_trees(
        &self,
        sink: &mut PartSink<'_>,
        columns: &[(&str, &PointColumn)],
        live: &[bool],
    ) -> Result<()> {
        if columns.is_empty() {
            return Ok(());
        }
        // Each entry's doc id, by sequence number. Removed entries keep 0:
        // their points are skipped, so the slot is never read.
        let mut entry_doc_ids = vec![0u64; live.len()];
        for (doc_id, doc) in &self.buffered_docs {
            if let Some(slot) = entry_doc_ids.get_mut(doc.seq as usize) {
                *slot = *doc_id;
            }
        }
        for (field, column) in columns {
            let seqs = column.seqs();
            let doc_ids: Vec<u64> = seqs
                .iter()
                .map(|&seq| entry_doc_ids[seq as usize])
                .collect();
            let output = sink.part(&format!("{field}.bkd"))?;
            let mut writer = BKDWriter::new(output, column.dims() as u32);
            writer.write_sorted_by_doc_id(column.values(), &doc_ids, |i| live[seqs[i] as usize])?;
            writer.finish()?;
            sink.seal()?;
        }
        Ok(())
    }

    /// Doc-ID range `(min, max)` of the currently buffered documents,
    /// `(0, 0)` when the buffer is empty. Shared by
    /// [`Self::write_segment_metadata`] and [`Self::extend_segment_cache`] so
    /// the on-storage `.meta` and the in-memory segment-range cache can never
    /// disagree.
    fn buffered_doc_id_range(&self) -> (u64, u64) {
        let min_id = self
            .buffered_docs
            .iter()
            .map(|(id, _)| *id)
            .min()
            .unwrap_or(0);
        let max_id = self
            .buffered_docs
            .iter()
            .map(|(id, _)| *id)
            .max()
            .unwrap_or(0);
        (min_id, max_id)
    }

    /// `(min_doc_id, max_doc_id, doc_count)` of the currently buffered
    /// documents, read right before a bounded merge flushes this writer's
    /// buffer to a bucket segment (Issue #1164) -- mirrors what
    /// [`Self::extend_segment_cache`] computes from the same buffer for its
    /// own `SegmentRange`.
    pub(crate) fn buffered_doc_stats(&self) -> (u64, u64, u64) {
        let (min_id, max_id) = self.buffered_doc_id_range();
        (min_id, max_id, self.buffered_docs.len() as u64)
    }

    /// Append the segment just written from the current buffer to
    /// [`Self::segment_ranges`] and raise [`Self::max_committed_doc_id`]
    /// (Issue #559 / #864). Callers must invoke this after
    /// [`Self::write_segment_files`] and **before** clearing the buffers the
    /// range is computed from.
    ///
    /// # Parameters
    ///
    /// - `segment_name` - Name the segment's files were written under.
    fn extend_segment_cache(&mut self, segment_name: &str) {
        let (min_id, max_id) = self.buffered_doc_id_range();
        self.max_committed_doc_id = self.max_committed_doc_id.max(max_id);
        self.segment_ranges.push(SegmentRange {
            segment_id: segment_name.to_string(),
            min_doc_id: min_id,
            max_doc_id: max_id,
            // What `segment_info_for` records for the same buffer.
            doc_count: self.buffered_docs.len() as u64,
        });
        // The exact ids are in hand: no later deletion needs to read the
        // `.ids` part back (Issue #1210).
        let ids: RoaringTreemap = self.buffered_docs.iter().map(|(id, _)| *id).collect();
        self.segment_members
            .insert(segment_name.to_string(), Membership::Set(Arc::new(ids)));
    }

    /// Describe the segment about to be written from the current buffer.
    ///
    /// Shared by [`Self::write_segment_metadata`], which serialises it to
    /// `<segment>.meta`, and [`Self::flush_segment`], which opens a
    /// [`SegmentReader`] over the same description so NRT `_id` lookups
    /// keep working after the buffer is cleared (#1016). Building it in
    /// one place keeps the on-storage `.meta` and the in-memory reader
    /// from describing the same segment differently — the same reason
    /// [`Self::buffered_doc_id_range`] exists.
    ///
    /// Must be called **before** the buffers it summarises are cleared.
    ///
    /// # Arguments
    ///
    /// * `segment_name` - Name the segment's files are written under.
    /// * `committed` - Whether the segment is already published. A buffer
    ///   flush passes `false` — the documents are not committed yet, so
    ///   discovery must skip the segment until [`Self::commit`] publishes it
    ///   (#1017). The merge path passes `true`: its inputs were already
    ///   published, and hiding the merged output would make an `optimize()`
    ///   lose everything it just consolidated.
    ///
    /// # Returns
    ///
    /// The segment's metadata.
    fn segment_info_for(&self, segment_name: &str) -> SegmentInfo {
        let (min_id, max_id) = self.buffered_doc_id_range();
        SegmentInfo {
            segment_id: segment_name.to_string(),
            doc_count: self.buffered_docs.len() as u64,
            min_doc_id: min_id,
            max_doc_id: max_id,
            generation: self.current_segment,
            has_deletions: false, // New segments initially have no deletions
            deleted_count: Some(0),
            shard_id: self.config.shard_id,
        }
    }

    /// Commit all pending changes.
    ///
    /// Flushes the buffered documents as a segment, writes the buffered
    /// deletion bitmaps, publishes the new segments and the deletion flags
    /// in one save of the segment manifest (Issue #1809), and then records
    /// the counts and the WAL checkpoint in `metadata.json`.
    pub fn commit(&mut self) -> Result<()> {
        self.check_closed()?;

        // Flush any remaining documents
        if !self.buffered_docs.is_empty() {
            self.flush_segment()?;
        }

        // Group-commit buffered deletion state (Issue #875), starting with
        // the `.delmap` files. This must run BEFORE `write_metadata_json`
        // persists `last_wal_seq`: once the checkpoint is durable, WAL
        // replay skips the delete records, so a crash between the checkpoint
        // and a later deletion flush would lose the deletions permanently.
        // In this order a mid-commit crash keeps the records replayable. It
        // also runs before `LexicalStore::commit`'s `maybe_merge`, so the
        // merge engine always sees the deletions.
        let deletions = self.flush_deletion_bitmaps()?;

        // Publish the segments flushed since the last commit (#1017) and
        // the deletion flags, in ONE manifest save (#1809): the manifest is
        // the commit point, so a commit that both deletes and adds no
        // longer saves it twice. Its position is load-bearing on both sides.
        //
        // After the bitmaps: the save syncs before it writes the manifest,
        // so a segment's `.delmap` is durable before any manifest flags it,
        // and a segment published here enters the manifest with its flags
        // already set. A reader that can see the segment at all can also
        // filter it. Deletion correctness holds by construction rather than
        // by filtering after the fact.
        //
        // Before `write_metadata_json`: `last_wal_seq` is not advanced yet,
        // so a crash midway leaves every affected record replayable — the
        // same crash contract #875 established.
        self.publish_commit(&deletions)?;

        self.write_metadata_json()?;

        // The committed searcher can serve these segments now, so stop
        // carrying our own readers for them (#1016). `LexicalStore::commit`
        // drops the cached searcher right after this, so the next one is
        // rebuilt over the full committed set.
        self.flushed_segments.clear();
        // Every copy this writer superseded is now recorded where that
        // searcher looks — the published `.delmap` files and manifest flags —
        // so the NRT filter set has nothing left to add (Issue #1207). A
        // failed commit returns above and keeps it for the retry.
        self.pending_deletions.clear();

        Ok(())
    }

    /// Apply this commit's deltas to the shared metadata and persist it.
    ///
    /// A handle-less writer (built via [`Self::new`]) returns `Ok(())`
    /// without touching anything: an `Err` here would be swallowed by
    /// `Drop`'s `let _ = self.close()` at exactly the call site this guard
    /// protects — the merge engine's internal replay writer.
    ///
    /// The document and deletion counts are sums over the segment manifest
    /// this commit has just published (Issue #1212), not deltas: each
    /// manifest entry records its segment's documents and deletions as they
    /// are persisted, so a re-upsert, a crash-recovery replay or a merge can
    /// no longer make the counts drift. `Drop` runs the whole commit ladder
    /// a second time after every explicit [`Self::commit`]; writing a sum
    /// again is idempotent. On a failed persist the shared metadata is
    /// rolled back to its persisted state, so the retry finds the change
    /// still to record (#1044).
    ///
    /// A pass with nothing to record — the counts already persisted and the
    /// shared WAL checkpoint already at or ahead of the writer's — skips the
    /// persist entirely (#1041): `Drop`'s second ladder run and idle closes
    /// used to rewrite a byte-equivalent file (one create + rename + fsync
    /// per commit) whose only changes were `generation`, which nothing
    /// reads, and the `modified` timestamp.
    ///
    /// # Errors
    ///
    /// Returns an error if serializing or persisting the snapshot fails.
    fn write_metadata_json(&mut self) -> Result<()> {
        let Some(handle) = &self.metadata else {
            return Ok(());
        };

        // The counts are sums over the manifest, which this commit has just
        // published (Issue #1212), not deltas: a delta drifted on re-upserts,
        // on crash-recovery replays and on merges, and nothing corrected it.
        // Read before taking the metadata lock; the manifest lock is a leaf.
        let (doc_count, deleted_count) = match &self.segment_manifest {
            Some(manifest) => super::segment_manifest::index_counts(manifest),
            None => {
                let meta = handle.read();
                (meta.doc_count, meta.deleted_count)
            }
        };

        // Update under the lock, snapshot, and RELEASE before I/O:
        // `parking_lot::RwLock` is not reentrant and the `Debug` impls read
        // this lock, so holding it across a failing write would deadlock
        // the moment an error path formatted the index or store.
        let (previous, snapshot) = {
            let mut meta = handle.write();
            // Nothing to record: skip the persist (#1041). `generation` and
            // `modified` intentionally do not advance on a skipped pass.
            if meta.doc_count == doc_count
                && meta.deleted_count == deleted_count
                && meta.last_wal_seq >= self.last_wal_seq
            {
                return Ok(());
            }
            let previous = meta.clone();
            meta.doc_count = doc_count;
            meta.deleted_count = deleted_count;
            meta.modified = crate::util::time::now_secs();
            meta.generation += 1;
            // Monotonic: the writer's local value can only be at or ahead
            // of the shared one (it was seeded from it and only ever raised
            // by `set_last_wal_seq`), but `max` makes the invariant local.
            meta.last_wal_seq = meta.last_wal_seq.max(self.last_wal_seq);
            (previous, meta.clone())
        };

        // Atomic and checksummed (#1023): a torn write here would leave the
        // index unopenable, not merely lose a counter.
        if let Err(e) = crate::storage::manifest::save_checksummed_json(
            self.storage.as_ref(),
            "metadata.json",
            None,
            &snapshot,
        ) {
            // Roll the shared state back to what the file still holds, so
            // the retry sees a change to record and persists it (#1044).
            // Restoring wholesale is race-free: `LexicalStore`
            // holds the writer-cache lock across the whole commit ladder,
            // and every other mutation path (`set_last_wal_seq`,
            // `optimize`/`update_metadata`) takes that same lock.
            *handle.write() = previous;
            return Err(e);
        }

        // Reset the since-last-commit tallies.
        self.stats.docs_added = 0;
        self.stats.deleted_count = 0;
        Ok(())
    }

    /// Rollback all pending changes.
    ///
    /// Discards every document added since the last commit: the in-memory
    /// buffer, and every segment an automatic flush wrote but no commit has
    /// published yet (Issue #1204). Those segments' files are deleted along
    /// with the deletions recorded against them, so the next commit neither
    /// publishes the discarded documents nor counts them: the index's counts
    /// are summed from the manifest, which never listed them (Issue #1212).
    /// The writer stays usable.
    ///
    /// Deletion state for **committed** segments (deferred bitmap writes and
    /// `has_deletions` flips, Issue #875) is intentionally NOT discarded:
    /// deletions were never rollback-able (they used to be persisted
    /// synchronously at delete time) and their WAL records are already
    /// acknowledged, so they are kept and persisted by the next
    /// [`Self::commit`] (or [`Self::flush_deletions`]). Rolling back an
    /// upsert of a committed document therefore still removes its old
    /// version.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer is closed, or if rewriting the segment
    /// manifest or deleting a discarded segment's files fails. The in-memory
    /// rollback is complete by then — no later commit can publish the
    /// discarded segments — and files left behind are reclaimed by the orphan
    /// sweep when the index is next opened.
    pub fn rollback(&mut self) -> Result<()> {
        self.check_closed()?;

        // Every document this rollback discards, buffered or flushed —
        // counted before the buffer is cleared.
        let rolled_back = self.pending_docs() as u64;

        // Forget the flushed-but-unpublished segments first, so from here on
        // no commit (including the implicit one `Drop` runs) can publish them.
        let dropped: Vec<String> = std::mem::take(&mut self.pending_publish)
            .into_iter()
            .map(|info| info.segment_id)
            .collect();
        self.flushed_segments.clear();
        let dropped_ids: AHashSet<&str> = dropped.iter().map(String::as_str).collect();
        // `max_committed_doc_id` keeps its value: an over-estimate only
        // disables the fast path that skips this range lookup.
        self.segment_ranges
            .retain(|range| !dropped_ids.contains(range.segment_id.as_str()));
        for segment_id in &dropped {
            self.segment_members.remove(segment_id);
            self.unreadable_members_warned.remove(segment_id);
            self.pending_meta_deletions.remove(segment_id);
            if let Some(manager) = &self.deletion_manager {
                manager.forget_segment(segment_id);
            }
        }

        // Undo the batch's tally. The index's counts need no correction:
        // they are summed from the manifest, which never saw the dropped
        // segments (Issue #1212).
        self.stats.docs_added = self.stats.docs_added.saturating_sub(rolled_back);

        // Clear all buffers. DocValues are built from `buffered_docs` at
        // flush time (Issue #1168), so clearing the buffer discards the
        // rolled-back documents' DocValues too.
        self.reset_buffer();

        if dropped.is_empty() {
            return Ok(());
        }

        // A commit whose manifest rename landed but whose directory sync
        // failed left a `segments.json` on storage that already lists these
        // segments, while the in-memory manifest never took them — the state
        // #875's commit retry relies on. Rewrite the manifest from memory
        // before deleting their files, or it could point at missing files
        // after a restart. If the rewrite fails the files stay: the next
        // commit rewrites the manifest and the orphan sweep reclaims them.
        if let Some(manifest) = &self.segment_manifest {
            super::segment_manifest::publish_with(self.storage.as_ref(), manifest, |_| {})?;
        }
        self.delete_segment_files(&dropped)
    }

    /// Delete every file belonging to `segment_ids` (`{segment}.*`, the
    /// compound `.cfs`, loose parts and `.delmap` alike), listing the storage
    /// once.
    fn delete_segment_files(&self, segment_ids: &[String]) -> Result<()> {
        let prefixes: Vec<String> = segment_ids.iter().map(|id| format!("{id}.")).collect();
        for file in self.storage.list_files()? {
            if prefixes
                .iter()
                .any(|prefix| file.starts_with(prefix.as_str()))
            {
                self.storage.delete_file(&file)?;
            }
        }
        Ok(())
    }

    /// Discard all pending state and make [`Drop`] fully inert (#1032).
    ///
    /// [`Drop`] runs `close()`, which commits anything still buffered — the
    /// right default for a store-owned writer, but fatal for the merge
    /// engine's replay writer: if the merge dies partway, that implicit
    /// commit would flush the partially replayed documents into a fresh
    /// `segment_*` and publish it, leaving every document live twice while
    /// the source segments still exist. This discards the buffers (via
    /// [`Self::rollback`]) and marks the writer closed so `close()` does
    /// nothing at all — no flush, no publish, no `index.meta` write.
    ///
    /// Buffered deletion state is untouched, exactly as `rollback`
    /// documents; the merge replay never creates any.
    pub(crate) fn abort(&mut self) {
        // Infallible in practice: the callers are merge writers, whose
        // unbounded flush thresholds mean they never hold a flushed segment,
        // so `rollback` only clears in-memory state — and the writer cannot
        // be closed here, since `abort` is what closes it.
        let _ = self.rollback();
        self.closed = true;
    }

    /// Get writer statistics.
    pub fn stats(&self) -> &WriterStats {
        &self.stats
    }

    /// Get the writer's configuration, so a bounded merge can clone it into
    /// a fresh writer on rollover (Issue #1164), carrying the pinned
    /// `field_term_positions`/`field_doc_values` state forward instead of
    /// re-detecting it.
    pub(crate) fn config(&self) -> &InvertedIndexWriterConfig {
        &self.config
    }

    /// Close the writer.
    pub fn close(&mut self) -> Result<()> {
        if !self.closed {
            self.commit()?;
            self.closed = true;
        }
        Ok(())
    }

    /// Check if the writer is closed.
    fn check_closed(&self) -> Result<()> {
        if self.closed {
            Err(LaurusError::index("Writer is closed"))
        } else {
            Ok(())
        }
    }

    /// Get the number of documents added since the last commit.
    ///
    /// Counts both the in-memory buffer and every segment an automatic
    /// flush has written but no commit has published yet (Issue #1204):
    /// until the commit, those documents are just as pending as the
    /// buffered ones. Like the buffered count, it includes a document whose
    /// newer version was upserted before the commit — the superseding
    /// deletion is only applied to the index's counts at commit time.
    pub fn pending_docs(&self) -> usize {
        let flushed: u64 = self.pending_publish.iter().map(|s| s.doc_count).sum();
        self.buffered_docs.len() + flushed as usize
    }

    /// Check if the writer is closed.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Remove a pending document with the given ID from in-memory buffers and rebuild indices.
    fn remove_pending_document(&mut self, doc_id: u64) -> Result<()> {
        // Fast path: nothing buffered.
        if self.buffered_docs.is_empty() {
            return Ok(());
        }

        // O(1) membership probe. Newly assigned doc IDs (the common `add`
        // case) are never already buffered, so this returns early and skips
        // the full-buffer scan + index rebuild below — turning the per-upsert
        // cost from O(N) into O(1) and the `add × N` ingest from O(N²) into
        // O(N) (Issue #570). `remove` also drops the id, keeping the set in
        // sync with the `retain` that follows.
        if !self.buffered_doc_ids.remove(&doc_id) {
            return Ok(());
        }

        // The id was buffered: drop it from the buffer (cheap, order-preserving
        // so postings stay doc-id-ascending for the skip-table encode) and
        // **defer** purging its postings, recording the id in
        // `stale_doc_ids`. The purge runs once at flush time, or before this
        // id is added again, so updating M docs in an N-doc uncommitted
        // buffer is O(M)+O(N) instead of O(M·N) (Issue #828). Until then the
        // in-memory index still holds this doc's postings; the NRT lookups
        // filter them out via `buffered_doc_ids`.
        // Drop the removed documents' footprint from the running total
        // before they go (#557). Summed over every match, because `retain`
        // below removes all of them, and computed first so the immutable
        // borrow ends before `buffered_bytes` is written.
        let removed_bytes: usize = self
            .buffered_docs
            .iter()
            .filter(|(id, _)| *id == doc_id)
            .map(|(_, doc)| Self::estimate_buffered_size(doc))
            .sum();
        self.buffered_bytes = self.buffered_bytes.saturating_sub(removed_bytes);
        self.buffered_docs.retain(|(id, _)| *id != doc_id);
        self.stale_doc_ids.insert(doc_id);

        // Decrement docs_added for the removed (un-done) document.
        if self.stats.docs_added > 0 {
            self.stats.docs_added -= 1;
        }
        Ok(())
    }

    /// Drop the postings of every id in [`Self::stale_doc_ids`] from the
    /// in-memory index (Issue #1168), leaving it exactly as if only the
    /// documents still buffered had ever been added. A no-op when nothing is
    /// stale. (Their points stay in the point columns, where the flush skips
    /// them; see [`Self::point_columns`].)
    ///
    /// Filters the postings the index already holds instead of re-deriving
    /// them from the buffer: each remaining doc_id's postings come from the
    /// single upsert that added it (`upsert_analyzed_document` purges a
    /// stale id before it can be added again), so they are exactly what a
    /// re-derivation would produce — positions, the replayed frequency of a
    /// collapsed frequency-only posting (#1234), weights and doc_id order
    /// included.
    fn purge_stale_postings(&mut self) {
        if self.stale_doc_ids.is_empty() {
            return;
        }
        let stale = std::mem::take(&mut self.stale_doc_ids);
        let remaining = self.inverted_index.retain_docs(|id| !stale.contains(&id));
        // Counts for the buffer only, as a full rebuild left them; docs_added
        // is adjusted in `remove_pending_document`.
        self.stats.unique_terms = self.inverted_index.term_count();
        self.stats.total_postings = remaining;
    }

    /// Mark a persisted document as deleted.
    ///
    /// This updates the deletion bitmap for the segment containing the document.
    fn mark_persisted_doc_deleted(&mut self, doc_id: u64) -> Result<()> {
        let segments = self.find_segments_for_doc(doc_id)?;

        if !segments.is_empty() {
            // Create the deletion manager on first use and keep it for the
            // writer's lifetime (Issue #571): it keeps every `.delmap` it
            // read, one per segment deleted from (Issue #1842), and the
            // fresh-id ingest path (empty `segments`) never needs it at all.
            if self.deletion_manager.is_none() {
                // The deletion log is disabled (Issue #875): nothing replays
                // it — crash recovery is fully covered by the engine WAL,
                // whose records, deletes included, precede every index
                // mutation — so its
                // per-delete append + fsync is pure overhead.
                let config = crate::maintenance::deletion::DeletionConfig {
                    enable_deletion_log: false,
                    ..Default::default()
                };
                self.deletion_manager = Some(crate::maintenance::deletion::DeletionManager::new(
                    config,
                    self.storage.clone(),
                )?);
            }
            let mut deleted = 0;
            for (segment_id, min_doc_id, max_doc_id) in &segments {
                let manager = self.deletion_manager.as_ref().ok_or_else(|| {
                    LaurusError::internal("deletion manager missing after initialization")
                })?;

                manager.initialize_segment(segment_id, *min_doc_id, *max_doc_id)?;

                let delete_result = manager.delete_document(segment_id, doc_id, "upsert");
                if delete_result.is_err() {
                    // If initializing failed (e.g. bitmap corrupted), try force re-init
                    // In production code we should be more careful, but here we prioritize consistency
                    manager.initialize_segment(segment_id, *min_doc_id, *max_doc_id)?;
                    manager.delete_document(segment_id, doc_id, "upsert")?;
                }

                // Queue the segment's `has_deletions` flip; persisted by the
                // commit's manifest save (Issues #875, #1809), which also
                // recounts the segment's deletions for the manifest (Issue
                // #1212). Queued even when the bit was already set: WAL
                // replay after a crash between a commit's `.delmap` write and
                // its manifest save re-deletes copies whose bit is persisted
                // but whose count the manifest never recorded, and only this
                // queueing makes that replay recount them.
                self.update_segment_meta_deletions(segment_id);

                // A diagnostic tally: every mark counts, including a repeated
                // one. The index's counts come from the manifest's
                // per-segment counts instead (Issue #1212).
                deleted += 1;
            }
            // Track globally
            self.stats.deleted_count += deleted;

            // Record that this id's *persisted* copy is superseded, so the
            // store's filter over its pre-commit searcher does not hand back
            // the stale version.
            //
            // Scoped to the branch that actually deleted something. It used
            // to run unconditionally, which flagged every freshly inserted
            // document with its own id — nothing had been deleted, so after an
            // automatic flush the lookup discarded the document it was looking
            // for (#1016).
            self.pending_deletions.insert(doc_id);
        }

        Ok(())
    }

    /// Whether this writer superseded `doc_id`'s persisted copy since the
    /// last commit, a deletion a searcher built before it cannot see yet.
    ///
    /// Returns `false` for every id once a commit has published the
    /// deletions (Issue #1207).
    pub fn is_updated_deleted(&self, doc_id: u64) -> bool {
        self.pending_deletions.contains(&doc_id)
    }

    /// Whether a field rebuild to `option` would discard the data of `name`
    /// of a document this writer holds since its last commit, for want of a
    /// stored value (Issue #1889; see
    /// [`LexicalIndexWriter::rebuild_would_discard_uncommitted`]).
    ///
    /// Nothing is read when `option` does not index the field, or indexes it
    /// as the writer's option of it does, as in
    /// [`InvertedIndex::rebuild_would_discard`](crate::lexical::index::LexicalIndex::rebuild_would_discard).
    /// Otherwise the buffered documents are checked first (a delete removes
    /// a buffered document, so each is live), then each segment flushed and
    /// not yet published, skipping the documents deleted since the last
    /// commit, with the rebuild's own test.
    ///
    /// # Errors
    ///
    /// Returns an error if reading a flushed segment fails.
    pub(crate) fn rebuild_would_discard_uncommitted(
        &self,
        name: &str,
        option: &FieldOption,
    ) -> Result<bool> {
        if !FieldOption::rebuild_may_discard(self.config.fields.get(name), option) {
            return Ok(false);
        }
        if self.buffered_docs.iter().any(|(_, doc)| {
            doc.field_lengths.contains_key(name) && !doc.stored_fields.contains_key(name)
        }) {
            return Ok(true);
        }
        // A deleted document is skipped by its id, which names one copy:
        // `Engine` gives every put a new internal id, so a flushed segment
        // never holds a second copy of an id another one holds.
        use crate::lexical::index::inverted::segment::merge_engine::{MergeConfig, MergeEngine};
        MergeEngine::new(MergeConfig::default(), self.storage.clone())
            .any_document_without_stored_value(&self.pending_publish, name, &|doc_id| {
                self.is_updated_deleted(doc_id)
            })
    }

    /// Whether a live document this writer holds since its last commit
    /// holds data of `name`, a length or a stored value of it (Issue #1902;
    /// see [`LexicalIndexWriter::field_holds_live_data_uncommitted`]).
    ///
    /// The buffered documents are checked first (a delete removes a
    /// buffered document, so each is live), then each segment flushed and
    /// not yet published, skipping the documents deleted since the last
    /// commit, as in [`Self::rebuild_would_discard_uncommitted`].
    ///
    /// # Errors
    ///
    /// Returns an error if reading a flushed segment fails.
    pub(crate) fn field_holds_live_data_uncommitted(&self, name: &str) -> Result<bool> {
        if self.buffered_docs.iter().any(|(_, doc)| {
            doc.field_lengths.contains_key(name) || doc.stored_fields.contains_key(name)
        }) {
            return Ok(true);
        }
        use crate::lexical::index::inverted::segment::merge_engine::{MergeConfig, MergeEngine};
        MergeEngine::new(MergeConfig::default(), self.storage.clone()).any_document_with_field_data(
            &self.pending_publish,
            name,
            &|doc_id| self.is_updated_deleted(doc_id),
        )
    }

    /// Find all segments holding the global doc_id.
    /// Returns a list of (segment_id, min_doc_id, max_doc_id).
    ///
    /// Served from [`Self::segment_ranges`] (Issue #559 / #864) — the cache
    /// mirrors the committed segment set, so this no longer lists and
    /// JSON-parses segment metadata per call. Fresh doc IDs (the
    /// steady-state ingest path) are rejected with a single compare against
    /// [`Self::max_committed_doc_id`].
    ///
    /// A segment's id range is only a prefilter (Issue #1210): a merge of
    /// non-adjacent segments spans the ones it left out, concurrent puts can
    /// reach the writer out of id order, and callers may choose ids, so a
    /// range can contain ids the segment does not hold. Each candidate is
    /// kept only if it holds the id ([`Self::segment_holds`]); a deletion
    /// then never sets a bit in a segment that does not hold the document.
    fn find_segments_for_doc(&mut self, doc_id: u64) -> Result<Vec<(String, u64, u64)>> {
        // Fast path: WAL doc IDs are monotonic, so an ID above every
        // committed segment's max cannot be in any of them.
        if doc_id > self.max_committed_doc_id {
            return Ok(Vec::new());
        }
        let candidates: Vec<SegmentRange> = self
            .segment_ranges
            .iter()
            .filter(|range| range.covers(doc_id))
            .cloned()
            .collect();
        let mut holding = Vec::with_capacity(candidates.len());
        for range in candidates {
            if self.segment_holds(&range, doc_id) {
                holding.push((range.segment_id, range.min_doc_id, range.max_doc_id));
            }
        }
        Ok(holding)
    }

    /// Whether the segment described by `range`, whose range already covers
    /// `doc_id`, holds it (Issue #1210).
    ///
    /// Most segments answer without I/O: an empty one (a merge whose every
    /// source document was deleted publishes range `(0, 0)`) holds nothing,
    /// and one without gaps holds its whole range. Only a segment with gaps
    /// consults its exact doc-id set.
    fn segment_holds(&mut self, range: &SegmentRange, doc_id: u64) -> bool {
        // Unknown membership keeps range matching: a set trusted wrongly
        // would skip a real copy's deletion and leave a duplicate, which is
        // worse than an extra deletion bit. A set that cannot be read now
        // counts as unknown for this lookup (Issue #1909).
        self.segment_membership(range)
            .and_then(|membership| membership.holds(doc_id))
            .unwrap_or(true)
    }

    /// What the segment described by `range` holds (Issues #1210 / #1212),
    /// resolved once and cached.
    ///
    /// Answered from the segment's shape when it decides (empty, or no
    /// gaps); otherwise from its doc-id set — in memory for a segment this
    /// writer flushed, loaded from `.ids` (or `.norms`) for a committed one.
    /// A set that is missing, unreadable or disagrees with the segment's
    /// recorded count and range yields [`Membership::Unknown`].
    ///
    /// # Returns
    ///
    /// `None` when the storage cannot open or read the set now
    /// ([`Membership::load_error_may_pass`]): nothing is recorded, so the
    /// next lookup reads the set again, and the caller decides what the
    /// lookup answers (Issue #1909).
    fn segment_membership(&mut self, range: &SegmentRange) -> Option<Membership> {
        if let Some(cached) = self.segment_members.get(&range.segment_id) {
            return Some(cached.clone());
        }
        let membership =
            match Membership::from_shape(range.min_doc_id, range.max_doc_id, range.doc_count) {
                Some(membership) => membership,
                None => {
                    let loaded = load_segment_doc_ids(self.storage.as_ref(), &range.segment_id);
                    if let Err(err) = &loaded
                        && Membership::load_error_may_pass(err)
                    {
                        if self
                            .unreadable_members_warned
                            .insert(range.segment_id.clone())
                        {
                            Membership::warn_unreadable(&range.segment_id, err);
                        }
                        return None;
                    }
                    Membership::from_loaded(
                        &range.segment_id,
                        range.min_doc_id,
                        range.max_doc_id,
                        range.doc_count,
                        loaded,
                    )
                }
            };
        self.segment_members
            .insert(range.segment_id.clone(), membership.clone());
        Some(membership)
    }

    /// How many documents of `segment_id` are deleted, as the manifest
    /// records it (Issue #1212): the deletions its bitmap holds for
    /// documents the segment holds. `None` when it cannot be counted — no
    /// cached range, no bitmap, or a doc-id set that cannot be read now
    /// (Issue #1909) — which the index then recounts.
    fn segment_deletion_count(&mut self, segment_id: &str) -> Option<u64> {
        let range = self
            .segment_ranges
            .iter()
            .find(|range| range.segment_id == segment_id)?
            .clone();
        let bitmap = self.deletion_manager.as_ref()?.bitmap(segment_id)?;
        let membership = self.segment_membership(&range)?;
        Some(membership.held_deletions(
            &bitmap.deleted_docs.read().unwrap(),
            range.min_doc_id,
            range.max_doc_id,
            range.doc_count,
        ))
    }

    /// Rebuild `Self::segment_ranges` / `Self::max_committed_doc_id`
    /// and drop the cached `Self::deletion_manager`.
    ///
    /// A writer holding the shared manifest handle rebuilds from memory —
    /// infallible and I/O-free (#1024); a handle-less writer re-scans the
    /// `*.meta` files as before.
    ///
    /// Must be called after an external segment rewrite that this writer did
    /// not perform itself — today that is only
    /// [`LexicalStore::optimize`](crate::lexical::store::LexicalStore::optimize)'s
    /// force-merge, which replaces every segment (and its deletion bitmap)
    /// behind a live writer. `LexicalStore::commit` needs no call: it drops
    /// the cached writer before merging, so the next writer rebuilds the
    /// cache in its constructor.
    ///
    /// # Errors
    ///
    /// Returns an error if listing the storage fails (handle-less path
    /// only); malformed `.meta` files are skipped, matching the
    /// constructor's recovery scan.
    pub fn invalidate_segment_cache(&mut self) -> Result<()> {
        if let Some(manifest) = &self.segment_manifest {
            // The merge published its transition to the shared manifest
            // before this call, so memory is already the post-merge truth.
            let state = manifest.read();
            self.segment_ranges = state.segments.iter().map(SegmentRange::from_info).collect();
            self.max_committed_doc_id = state
                .segments
                .iter()
                .map(|entry| entry.max_doc_id)
                .max()
                .unwrap_or(0);
            drop(state);
            self.segment_members.clear();
            self.unreadable_members_warned.clear();
            self.deletion_manager = None;
            self.pending_meta_deletions.clear();
            self.flushed_segments.clear();
            return Ok(());
        }

        // Handle-less writers are ephemeral (#1024): their segments are
        // registered nowhere, so after an external rewrite there is no
        // record to rebuild from — clear to empty.
        self.segment_ranges = Vec::new();
        self.segment_members.clear();
        self.unreadable_members_warned.clear();
        self.max_committed_doc_id = 0;
        self.deletion_manager = None;
        self.pending_meta_deletions.clear();
        self.flushed_segments.clear();
        Ok(())
    }

    /// Record that a segment's `has_deletions` flag must flip at the next
    /// manifest save of [`Self::commit`] or [`Self::flush_deletions`]
    /// (Issue #875) — a set insert, so the per-delete hot path pays no
    /// storage I/O. The flip lands in the segment's manifest entry, or in
    /// its pending publication for a segment flushed in the same commit
    /// (#1024).
    fn update_segment_meta_deletions(&mut self, segment_id: &str) {
        self.pending_meta_deletions.insert(segment_id.to_string());
    }

    /// Write every dirty deletion bitmap to its `.delmap` (Issue #875) and
    /// count the deletions of each segment queued in
    /// `Self::pending_meta_deletions`.
    ///
    /// The first half of persisting deletions, shared by [`Self::commit`]
    /// and [`Self::flush_deletions`]: the bitmaps must be on storage before
    /// a manifest flags their segments, which each caller then saves. It
    /// consumes nothing, so a manifest save that fails leaves every queued
    /// flip for the retry.
    ///
    /// # Returns
    ///
    /// Each queued segment with its deletion count, recounted in full from
    /// its bitmap (Issue #1212): the manifest records it so the index's
    /// counts are sums over persisted state instead of drifting deltas.
    /// `None` when the count cannot be taken.
    ///
    /// # Errors
    ///
    /// Returns an error if writing a bitmap fails; the bitmaps not written
    /// stay dirty for the retry.
    fn flush_deletion_bitmaps(&mut self) -> Result<Vec<(String, Option<u64>)>> {
        if let Some(manager) = &self.deletion_manager {
            manager.flush()?;
        }
        let pending: Vec<String> = self.pending_meta_deletions.iter().cloned().collect();
        Ok(pending
            .into_iter()
            .map(|segment_id| {
                let count = self.segment_deletion_count(&segment_id);
                (segment_id, count)
            })
            .collect())
    }

    /// Publish a commit: every segment flushed since the last commit
    /// (#1017) and the deletion flags and counts in `deletions`, in one
    /// manifest save (#1809).
    ///
    /// Entering the manifest is what makes a segment's documents
    /// searchable, so this is the point at which a commit becomes visible.
    /// It runs after [`Self::flush_deletion_bitmaps`] and before the
    /// `metadata.json` checkpoint — see [`Self::commit`] for why both
    /// halves of that sandwich matter.
    ///
    /// The pending segments are added first and the flags set after, so a
    /// segment flushed and deleted from in this commit enters the manifest
    /// with its flag and count already set (#1021).
    ///
    /// # Arguments
    ///
    /// * `deletions` - The segments deleted from, with their deletion
    ///   counts, as [`Self::flush_deletion_bitmaps`] returns them.
    ///
    /// # Errors
    ///
    /// Returns an error if saving the manifest fails. The pending segments
    /// and flips are then kept for the retry.
    fn publish_commit(&mut self, deletions: &[(String, Option<u64>)]) -> Result<()> {
        if self.pending_publish.is_empty() && deletions.is_empty() {
            return Ok(());
        }

        // ONE atomic manifest write covers every pending segment and every
        // flip (#1021, #1809) — all-or-nothing. save-then-swap: memory takes
        // the new list, and the pending segments and flips are consumed,
        // only after the save succeeds, so the #875 retained-writer retry
        // simply re-runs it; the upsert dedups by segment_id and the flips
        // are idempotent, so a retry whose save had already landed cannot
        // double-add. A handle-less writer publishes nowhere (#1024): its
        // segments are ephemeral by definition — data files with no
        // registration.
        if let Some(manifest) = &self.segment_manifest {
            let pending = &self.pending_publish;
            super::segment_manifest::publish_with(self.storage.as_ref(), manifest, |list| {
                for info in pending {
                    super::segment_manifest::upsert_entry(list, info.clone());
                }
                record_deletions(list, deletions);
            })?;
        }
        self.pending_meta_deletions.clear();
        self.pending_publish.clear();
        Ok(())
    }

    /// Persist all buffered deletion state without committing (Issue #875).
    ///
    /// Writes every dirty deletion bitmap to its `.delmap`, and then
    /// records the deleted-from segments' `has_deletions` flags and
    /// deletion counts (Issue #1212) in one manifest save — in that order,
    /// so a reader (or the merge engine) that observes a flag always finds
    /// the corresponding `.delmap` on storage. The segments flushed since
    /// the last commit are not published: their pending descriptions take
    /// the flags, which they carry into the manifest when a commit
    /// publishes them.
    ///
    /// [`Self::commit`] does not call this: it records the flags in the
    /// same manifest save that publishes its segments (Issue #1809).
    /// Idempotent — a second call without intervening deletions writes
    /// nothing.
    ///
    /// # Errors
    ///
    /// Returns an error if writing a bitmap or saving the manifest fails;
    /// unpersisted state stays buffered so a later flush or commit retries
    /// it.
    pub fn flush_deletions(&mut self) -> Result<()> {
        let deletions = self.flush_deletion_bitmaps()?;
        if deletions.is_empty() {
            return Ok(());
        }

        // Record the flips in the manifest (#1021), AFTER the bitmaps above
        // are written: the save syncs before it writes the manifest, so a
        // reader that sees the flag always finds the `.delmap` (#875's
        // contract). One atomic write covers every flipped segment. A failed
        // save leaves `pending_meta_deletions` intact for the retry.
        if let Some(manifest) = &self.segment_manifest {
            super::segment_manifest::publish_with(self.storage.as_ref(), manifest, |list| {
                record_deletions(list, &deletions);
            })?;
        }

        // A segment flushed since the last commit has no manifest entry yet
        // — it is still in `pending_publish`. Update the retained
        // description, or the deleted-from-then-published segment would
        // enter the manifest with `has_deletions: false` and resurrect its
        // deleted documents (#1021).
        record_deletions(&mut self.pending_publish, &deletions);

        // Consumed only now that both destinations hold the flips; a
        // handle-less writer records them nowhere (#1024) — its segments
        // are unregistered to begin with.
        self.pending_meta_deletions.clear();
        Ok(())
    }

    /// Delete a document by ID.
    ///
    /// Removes the document from the buffered documents if it exists. The
    /// in-memory inverted index and DocValues are rebuilt from the remaining
    /// buffered docs so the deleted doc's postings and stored fields do not
    /// leak into the next flushed segment. For documents that have already
    /// been committed to disk, the deletion is recorded through the
    /// `DeletionManager` (i.e. soft-deleted via the segment's deletion
    /// bitmap).
    ///
    /// This mirrors the pattern used by [`Self::upsert_document`], which also
    /// runs `remove_pending_document` + `mark_persisted_doc_deleted` before
    /// indexing the new version. Deleting via `buffered_docs.retain` alone
    /// (the previous behaviour) left the doc's postings in the in-memory
    /// inverted index, so subsequent puts of the same external id within the
    /// same uncommitted batch would accumulate ghost postings — see the
    /// regression test `delete_document_clears_inverted_index_postings`.
    pub fn delete_document(&mut self, doc_id: u64) -> Result<()> {
        self.remove_pending_document(doc_id)?;
        self.mark_persisted_doc_deleted(doc_id)?;
        Ok(())
    }
}

/// Mark each segment of `list` that `deletions` names as deleted from, with
/// the deletion count recounted from its bitmap (Issues #1021, #1212).
///
/// Entries that `deletions` does not name, and names that `list` does not
/// hold, are left alone. Shared by the manifest saves of
/// [`InvertedIndexWriter::commit`] and [`InvertedIndexWriter::flush_deletions`],
/// and by the latter's update of the pending publications.
///
/// # Arguments
///
/// * `list` - The segment descriptions to update.
/// * `deletions` - The segments deleted from, with their deletion counts.
fn record_deletions(list: &mut [SegmentInfo], deletions: &[(String, Option<u64>)]) {
    for (segment_id, count) in deletions {
        if let Some(entry) = list.iter_mut().find(|s| &s.segment_id == segment_id) {
            entry.has_deletions = true;
            entry.deleted_count = *count;
        }
    }
}

impl Drop for InvertedIndexWriter {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

// Implement LexicalIndexWriter trait for compatibility with existing code
impl FieldAnalyzer for InvertedIndexWriterConfig {
    fn analyze_fields<'a>(
        &self,
        fields: &mut dyn Iterator<Item = (&'a str, &'a DataValue)>,
    ) -> Result<AnalyzedDocument> {
        InvertedIndexWriterConfig::analyze_fields(self, fields)
    }
}

impl LexicalIndexWriter for InvertedIndexWriter {
    fn add_document(&mut self, doc: Document) -> Result<u64> {
        InvertedIndexWriter::add_document(self, doc)
    }

    fn invalidate_segment_cache(&mut self) -> Result<()> {
        InvertedIndexWriter::invalidate_segment_cache(self)
    }

    fn flush_deletions(&mut self) -> Result<()> {
        InvertedIndexWriter::flush_deletions(self)
    }

    fn upsert_document(&mut self, doc_id: u64, doc: Document) -> Result<()> {
        InvertedIndexWriter::upsert_document(self, doc_id, doc)
    }

    fn add_analyzed_document(&mut self, doc: AnalyzedDocument) -> Result<u64> {
        InvertedIndexWriter::add_analyzed_document(self, doc)
    }

    fn field_analyzer(&self) -> Arc<dyn FieldAnalyzer> {
        self.config.clone()
    }

    fn flush_if_full(&mut self) -> Result<()> {
        InvertedIndexWriter::flush_if_full(self)
    }

    fn buffer_analyzed_document(&mut self, doc_id: u64, doc: AnalyzedDocument) -> Result<()> {
        InvertedIndexWriter::buffer_analyzed_document(self, doc_id, doc)
    }

    fn abandon(&mut self) {
        InvertedIndexWriter::abandon(self)
    }

    fn upsert_analyzed_document(&mut self, doc_id: u64, doc: AnalyzedDocument) -> Result<()> {
        InvertedIndexWriter::upsert_analyzed_document(self, doc_id, doc)
    }

    fn delete_document(&mut self, doc_id: u64) -> Result<()> {
        InvertedIndexWriter::delete_document(self, doc_id)
    }

    fn commit(&mut self) -> Result<()> {
        InvertedIndexWriter::commit(self)
    }

    fn rollback(&mut self) -> Result<()> {
        InvertedIndexWriter::rollback(self)
    }

    fn pending_docs(&self) -> u64 {
        InvertedIndexWriter::pending_docs(self) as u64
    }

    fn close(&mut self) -> Result<()> {
        InvertedIndexWriter::close(self)
    }

    fn is_closed(&self) -> bool {
        InvertedIndexWriter::is_closed(self)
    }

    fn set_last_wal_seq(&mut self, seq: u64) -> Result<()> {
        self.last_wal_seq = seq;
        Ok(())
    }

    fn is_updated_deleted(&self, doc_id: u64) -> bool {
        InvertedIndexWriter::is_updated_deleted(self, doc_id)
    }

    fn rebuild_would_discard_uncommitted(&self, name: &str, option: &FieldOption) -> Result<bool> {
        InvertedIndexWriter::rebuild_would_discard_uncommitted(self, name, option)
    }

    fn field_holds_live_data_uncommitted(&self, name: &str) -> Result<bool> {
        InvertedIndexWriter::field_holds_live_data_uncommitted(self, name)
    }

    fn next_doc_id(&self) -> u64 {
        self.next_doc_id
    }

    fn find_doc_id_by_term(&self, field: &str, term: &str) -> Result<Option<u64>> {
        InvertedIndexWriter::find_doc_id_by_term(self, field, term)
    }

    fn find_doc_ids_by_term(&self, field: &str, term: &str) -> Result<Option<Vec<u64>>> {
        InvertedIndexWriter::find_doc_ids_by_term(self, field, term)
    }
}

/// Where a flushing segment's parts are written (#554).
///
/// The part-writing functions receive a `StorageOutput` per part and
/// cannot tell the layouts apart: `Loose` hands out one real file per
/// part (each closed by its `StructWriter`), `Compound` hands out
/// [`super::compound::PartOutput`] views over one shared container
/// (whose `close` is a no-op; the container fsyncs once in `finish`).
enum PartSink<'a> {
    /// One file per part: `{segment_name}.{suffix}`.
    Loose {
        storage: &'a dyn crate::storage::Storage,
        segment_name: String,
        paths: Vec<String>,
    },
    /// One `.cfs` container for every part.
    Compound(super::compound::CompoundSegmentWriter),
}

impl PartSink<'_> {
    /// Open the output for the next part.
    fn part(&mut self, suffix: &str) -> crate::Result<Box<dyn crate::storage::StorageOutput>> {
        match self {
            PartSink::Loose {
                storage,
                segment_name,
                paths,
            } => {
                let name = format!("{segment_name}.{suffix}");
                paths.push(name.clone());
                storage.create_output(&name)
            }
            PartSink::Compound(writer) => Ok(Box::new(writer.begin_part(suffix)?)),
        }
    }

    /// Seal the part opened by the last [`Self::part`]. Must be called
    /// after the part's writer has finished (its `close` included).
    fn seal(&mut self) -> crate::Result<()> {
        match self {
            PartSink::Loose { .. } => Ok(()),
            PartSink::Compound(writer) => writer.end_part(),
        }
    }

    /// Finish the layout and return the written file paths.
    fn finish(self) -> crate::Result<Vec<String>> {
        match self {
            PartSink::Loose { paths, .. } => Ok(paths),
            PartSink::Compound(writer) => {
                let container = writer.container_name_owned();
                writer.finish()?;
                Ok(vec![container])
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::DataValue;
    use crate::lexical::index::inverted::core::posting::PostingList;

    /// #555 Phase 3: the score-bound precomputation must anchor to the
    /// *decoded* (quantised-then-decoded) length, not the exact one --
    /// otherwise the reader (which will only ever see the decoded length
    /// once Phase 4 lands) could score a document above the bound `.dict`
    /// stored for it, letting block-max pruning wrongly prune a real match.
    #[test]
    fn score_bound_uses_decoded_length_and_never_tightens_relative_to_exact() {
        let exact_len = 10_000u32; // above EXACT_LENGTH_BOUND, so quantisation is lossy
        let mut doc = BufferedDocument::default();
        doc.field_lengths.insert("body".to_string(), exact_len);
        let docs = vec![(7u64, doc)];
        let norms = NormsBuilder::from_buffered(&docs);

        let decoded_len = norms.decoded_length(7, "body").unwrap();
        assert!(
            decoded_len < exact_len,
            "test is only meaningful if quantisation actually lost precision"
        );

        let mut postings = PostingList::new("body:widget".to_string());
        postings.add_posting(Posting::with_frequency(7, 3));

        let avg_len = norms.avg_length_f32("body");
        assert_eq!(avg_len, exact_len as f32); // single doc: avg == exact

        let factor_from_decoded =
            InvertedIndexWriter::compute_term_max_score_factor(&postings, "body", avg_len, &norms);

        const K1: f32 = 1.2;
        const B: f32 = 0.75;
        let bm25_tf_factor = |length: f32| -> f32 {
            let tf = 3.0_f32;
            let len_ratio = length / avg_len;
            let denom = tf + K1 * (1.0 - B + B * len_ratio);
            (tf * (K1 + 1.0)) / denom
        };

        assert_eq!(
            factor_from_decoded,
            bm25_tf_factor(decoded_len as f32),
            "the writer's bound must be anchored to the decoded length, not the exact one"
        );

        // Soundness: a bound computed from a length that never overestimates
        // the true (quantised) length can only be looser (>=) than one
        // computed from the exact length -- never tighter, which is what
        // would let block-max pruning wrongly prune a matching document.
        let factor_from_exact = bm25_tf_factor(exact_len as f32);
        assert!(
            factor_from_decoded >= factor_from_exact,
            "decoded-length bound ({factor_from_decoded}) must never be tighter than \
             the exact-length bound ({factor_from_exact})"
        );
    }

    /// An `AnalyzedDocument` carrying only `count` points of `dims`
    /// dimensions in one field.
    fn analyzed_with_points(count: usize, dims: usize) -> AnalyzedDocument {
        let mut doc = AnalyzedDocument::new();
        doc.point_values.insert(
            "coords".to_string(),
            (0..count).map(|i| vec![i as f64; dims]).collect(),
        );
        doc
    }

    /// How much the writer's memory estimate grows when one document with
    /// `count` points of `dims` dimensions is buffered.
    fn estimate_growth_for_points(count: usize, dims: usize) -> usize {
        let config = InvertedIndexWriterConfig {
            max_buffered_docs: usize::MAX,
            max_buffer_memory: usize::MAX,
            ..Default::default()
        };
        let mut writer = InvertedIndexWriter::new(memory_storage(), config).unwrap();
        let before = writer.buffered_memory_usage();
        writer
            .upsert_analyzed_document(1, analyzed_with_points(count, dims))
            .unwrap();
        writer.buffered_memory_usage() - before
    }

    /// The raw bytes `count` points of `dims` dimensions occupy in the point
    /// columns: their coordinates plus one entry sequence number each.
    fn raw_point_bytes(count: usize, dims: usize) -> usize {
        count * (dims * std::mem::size_of::<f64>() + std::mem::size_of::<u32>())
    }

    /// Issue #1163: `pin_field_term_positions`/`pin_field_doc_values` are
    /// only sound because a field's setting is consulted fresh at EVERY
    /// upsert (`stores_term_positions`/`stores_doc_values`), never cached
    /// once at writer construction — this test is the regression guard for
    /// that assumption. Without it, a future refactor that reads
    /// `field_term_positions`/`field_doc_values` once up front would
    /// silently corrupt any merge relying on lazy, mid-replay pinning.
    #[test]
    fn late_pinned_field_config_applies_to_subsequent_documents() {
        let storage: Arc<dyn Storage> = Arc::new(crate::storage::memory::MemoryStorage::new(
            crate::storage::memory::MemoryStorageConfig::default(),
        ));
        // The index-wide default is `true`
        // (`InvertedIndexWriterConfig::default`), so if pinning were read
        // only at construction rather than at upsert time, this document's
        // "body" field would still end up with positions.
        let mut writer =
            InvertedIndexWriter::new(storage, InvertedIndexWriterConfig::default()).unwrap();

        writer.pin_field_term_positions("body", || false);

        let mut doc = AnalyzedDocument::new();
        doc.field_terms.insert(
            "body".to_string(),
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
        writer.upsert_analyzed_document(1, doc).unwrap();

        let list = writer
            .inverted_index
            .get_posting_list("body:widget")
            .unwrap();
        assert_eq!(list.postings.len(), 1);
        assert!(
            list.postings[0].positions.is_none(),
            "a field pinned to `false` before the document arrives must not carry \
             positions, proving the setting is read at upsert time, not at writer \
             construction"
        );
    }

    /// #557, #1165: the memory estimate must cover every buffered point.
    ///
    /// Probed on a document with *no* terms and *no* stored fields, because
    /// every field type that produces points also produces terms — so an
    /// end-to-end test is satisfied by the term half alone and would pass
    /// even with the point accounting removed. The bound is a floor, not a
    /// ratio: the point columns are counted by capacity, which grows in
    /// steps.
    #[test]
    fn size_estimate_scales_with_point_count() {
        for count in [10, 1000] {
            let growth = estimate_growth_for_points(count, 2);
            let floor = raw_point_bytes(count, 2);
            assert!(
                growth >= floor,
                "{count} points must estimate at least their {floor} raw bytes, got {growth}"
            );
        }
    }

    /// #557: dimensionality is part of a point's cost — a 3D point holds
    /// more doubles than a 1D one.
    #[test]
    fn size_estimate_scales_with_point_dimensionality() {
        let one_d = estimate_growth_for_points(1000, 1);
        let three_d = estimate_growth_for_points(1000, 3);

        assert!(
            three_d > one_d,
            "3D points must estimate above 1D points, got {three_d} vs {one_d}"
        );
        assert!(three_d >= raw_point_bytes(1000, 3), "got {three_d}");
    }

    /// #557: a field whose point list is empty must not produce a `.bkd`
    /// part. Documents never carry one (field analysis and the merge replay
    /// both skip empty lists), but a caller-built `AnalyzedDocument` can,
    /// and since #1165 it reaches the point columns, which create no column
    /// for an empty list.
    #[test]
    fn write_bkd_trees_skips_a_field_whose_points_are_empty() {
        let storage: Arc<dyn Storage> = Arc::new(crate::storage::memory::MemoryStorage::new(
            crate::storage::memory::MemoryStorageConfig::default(),
        ));
        // Loose layout, explicitly: this test pins per-field `.bkd` FILE
        // creation on disk, which only exists as standalone files under the
        // loose layout (compound layout embeds parts inside one `.cfs`).
        let config = InvertedIndexWriterConfig {
            use_compound: false,
            ..Default::default()
        };
        let mut writer = InvertedIndexWriter::new(storage.clone(), config).unwrap();

        let mut doc = AnalyzedDocument::new();
        doc.point_values
            .insert("empty_field".to_string(), Vec::<Vec<f64>>::new());
        writer.upsert_analyzed_document(1, doc).unwrap();
        writer.flush_segment().unwrap();

        assert!(
            !storage.file_exists("segment_000000.empty_field.bkd"),
            "a field with an empty point list must not produce a spurious .bkd part"
        );
    }

    /// #1047 gate: the DocValues payload must not scale with binary
    /// stored fields.
    #[test]
    fn doc_values_payload_does_not_scale_with_binary_fields() {
        let build = |payload: usize| -> usize {
            let storage = memory_storage();
            let mut writer = InvertedIndexWriter::new(storage.clone(), loose_config()).unwrap();
            for i in 0..20u64 {
                let doc = Document::builder()
                    .add_field("title", crate::data::DataValue::Text(format!("doc {i}")))
                    .add_field(
                        "blob",
                        crate::data::DataValue::Bytes(vec![7u8; payload], None),
                    )
                    .build();
                writer.upsert_document(i, doc).unwrap();
            }
            flushed_dv(&mut writer, &storage).len()
        };

        let small = build(64);
        let large = build(16 * 1024);
        assert_eq!(
            small, large,
            "the DocValues payload must be identical regardless of binary field size, \
             got {small} vs {large}"
        );
    }

    /// A flushed segment records exactly the doc ids it holds in its `.ids`
    /// part (Issue #1210), gaps included, in both layouts.
    #[test]
    fn flush_writes_the_segment_doc_id_set() {
        for use_compound in [false, true] {
            let storage: Arc<dyn Storage> = Arc::new(crate::storage::memory::MemoryStorage::new(
                crate::storage::memory::MemoryStorageConfig::default(),
            ));
            let config = InvertedIndexWriterConfig {
                use_compound,
                ..InvertedIndexWriterConfig::default()
            };
            let mut writer = InvertedIndexWriter::new(storage.clone(), config).unwrap();
            for id in [1u64, 5, 9] {
                writer
                    .upsert_document(id, Document::builder().add_text("title", "x").build())
                    .unwrap();
            }
            writer.commit().unwrap();

            let ids = crate::lexical::index::structures::doc_id_set::read_doc_id_set(
                storage.as_ref(),
                "segment_000000",
            )
            .unwrap()
            .unwrap_or_else(|| panic!("use_compound={use_compound}: no doc-id set"));
            assert_eq!(ids.iter().collect::<Vec<_>>(), vec![1, 5, 9]);
        }
    }

    /// `rollback()` discards the buffered documents' DocValues too (Issue
    /// #1204). They used to stay in the DocValues writer and be written into
    /// the next flushed segment's `.dv`, under ids that segment does not hold.
    #[test]
    fn rollback_discards_buffered_doc_values() {
        let storage = memory_storage();
        let mut writer = InvertedIndexWriter::new(storage.clone(), loose_config()).unwrap();
        writer
            .add_document(
                Document::builder()
                    .add_text("rolled_back_field", "discarded")
                    .build(),
            )
            .unwrap();
        writer.rollback().unwrap();
        writer
            .add_document(Document::builder().add_text("title", "kept").build())
            .unwrap();

        let serialized = flushed_dv(&mut writer, &storage);
        let names = String::from_utf8_lossy(&serialized).to_string();
        assert!(names.contains("title"));
        assert!(
            !names.contains("rolled_back_field"),
            "a rolled-back document's DocValues must not reach the next segment"
        );
    }

    /// #1047: binary payloads must not be copied into DocValues.
    ///
    /// DocValues exists to serve sorting and faceting. Neither can do
    /// anything with a `Bytes` or `Vector` value — `sort_type_rank` gives
    /// every such value the same rank with no inner comparison, and facet
    /// values are read from the stored document when a column is absent —
    /// so copying multi-kilobyte payloads into a second on-disk structure
    /// buys nothing and doubles what the segment writes.
    ///
    /// Asserted on the serialized DocValues payload rather than on writer
    /// internals: bytes on disk are what this is about.
    #[test]
    fn binary_payloads_are_kept_out_of_doc_values() {
        let storage = memory_storage();
        let mut writer = InvertedIndexWriter::new(storage.clone(), loose_config()).unwrap();

        const PAYLOAD: usize = 32 * 1024;
        let doc = Document::builder()
            .add_field("title", crate::data::DataValue::Text("sortable".into()))
            .add_field(
                "thumbnail",
                crate::data::DataValue::Bytes(vec![7u8; PAYLOAD], None),
            )
            .add_field(
                "embedding",
                crate::data::DataValue::Vector(vec![0.5f32; 4096]),
            )
            .build();
        writer.add_document(doc).unwrap();

        let serialized = flushed_dv(&mut writer, &storage);

        let names = String::from_utf8_lossy(&serialized).to_string();
        assert!(
            names.contains("title"),
            "a sortable field must still get a DocValues column"
        );
        assert!(
            !names.contains("thumbnail"),
            "a Bytes payload must not be copied into DocValues"
        );
        assert!(
            !names.contains("embedding"),
            "a Vector payload must not be copied into DocValues"
        );
        assert!(
            serialized.len() < PAYLOAD,
            "the DocValues payload must not carry the binary blob: {} bytes",
            serialized.len()
        );
    }

    /// #557: stored values count too. A `Bytes` field is the clean probe —
    /// it is stored but never lexically indexed, so it contributes no terms
    /// and no points.
    #[test]
    fn size_estimate_scales_with_stored_payload() {
        let mut small = BufferedDocument::default();
        let mut large = small.clone();
        small
            .stored_fields
            .insert("blob".to_string(), DataValue::Bytes(vec![0u8; 16], None));
        large.stored_fields.insert(
            "blob".to_string(),
            DataValue::Bytes(vec![0u8; 64 * 1024], None),
        );

        let small_estimate = InvertedIndexWriter::estimate_buffered_size(&small);
        let large_estimate = InvertedIndexWriter::estimate_buffered_size(&large);
        assert!(
            large_estimate > small_estimate + 60_000,
            "a 64 KiB payload must dominate the estimate, got {large_estimate} vs {small_estimate}"
        );
    }

    /// #1083: `stores_term_positions` must resolve `field_term_positions`
    /// before the field's own schema setting, and the field's schema
    /// setting before the index-wide default.
    #[test]
    fn stores_term_positions_resolution_order() {
        use crate::lexical::core::field::{FieldOption, TextOption};

        let mut config = InvertedIndexWriterConfig {
            store_term_positions: false,
            ..Default::default()
        };
        config.fields.insert(
            "with_vectors".to_string(),
            FieldOption::Text(TextOption {
                term_vectors: true,
                ..Default::default()
            }),
        );
        config.fields.insert(
            "without_vectors".to_string(),
            FieldOption::Text(TextOption {
                term_vectors: false,
                ..Default::default()
            }),
        );

        // Level 3: no field entry, no override -> index-wide default.
        assert!(!config.stores_term_positions("schemaless_field"));

        // Level 2: field's own `term_vectors` setting overrides the
        // index-wide default in both directions.
        assert!(config.stores_term_positions("with_vectors"));
        assert!(!config.stores_term_positions("without_vectors"));

        // Level 1: `field_term_positions` overrides everything, including
        // a field with an opposite schema setting.
        config
            .field_term_positions
            .insert("with_vectors".to_string(), false);
        config
            .field_term_positions
            .insert("schemaless_field".to_string(), true);
        assert!(!config.stores_term_positions("with_vectors"));
        assert!(config.stores_term_positions("schemaless_field"));
    }

    /// #1047: `stores_doc_values` must resolve `field_doc_values` before
    /// the field's own schema setting, and the field's schema setting
    /// before the index-wide default -- for every field option type that
    /// carries `doc_values`, not just `Text`.
    #[test]
    fn stores_doc_values_resolution_order() {
        use crate::lexical::core::field::{FieldOption, IntegerOption, TextOption};

        let mut config = InvertedIndexWriterConfig {
            store_doc_values: false,
            ..Default::default()
        };
        config.fields.insert(
            "with_dv".to_string(),
            FieldOption::Text(TextOption {
                doc_values: true,
                ..Default::default()
            }),
        );
        config.fields.insert(
            "without_dv".to_string(),
            FieldOption::Text(TextOption {
                doc_values: false,
                ..Default::default()
            }),
        );
        config.fields.insert(
            "integer_without_dv".to_string(),
            FieldOption::Integer(IntegerOption {
                doc_values: false,
                ..Default::default()
            }),
        );

        // Level 3: no field entry, no override -> index-wide default.
        assert!(!config.stores_doc_values("schemaless_field"));

        // Level 2: the field's own `doc_values` setting overrides the
        // index-wide default in both directions, for Text and non-Text
        // field options alike.
        assert!(config.stores_doc_values("with_dv"));
        assert!(!config.stores_doc_values("without_dv"));
        assert!(!config.stores_doc_values("integer_without_dv"));

        // Level 1: `field_doc_values` overrides everything, including a
        // field with an opposite schema setting.
        config.field_doc_values.insert("with_dv".to_string(), false);
        config
            .field_doc_values
            .insert("schemaless_field".to_string(), true);
        assert!(!config.stores_doc_values("with_dv"));
        assert!(config.stores_doc_values("schemaless_field"));
    }

    /// #1047: a `Text` field declared `doc_values: false` must not get a
    /// DocValues column, even though its value is a perfectly ordinary
    /// sortable type (unlike the type-based exclusion `Bytes`/`Vector`
    /// values already get). Asserted on the serialized payload, mirroring
    /// [`binary_payloads_are_kept_out_of_doc_values`].
    #[test]
    fn doc_values_false_excludes_a_sortable_field() {
        use crate::lexical::core::field::{FieldOption, TextOption};

        let storage = memory_storage();
        let mut config = loose_config();
        // Declaring any field switches `analyze_document` out of
        // schema-less mode (undeclared, non-`_`-prefixed fields are then
        // skipped entirely) -- so "title" must be declared too, with the
        // default `doc_values: true`, to stay a fair comparison.
        config.fields.insert(
            "title".to_string(),
            FieldOption::Text(TextOption::default()),
        );
        config.fields.insert(
            "internal_note".to_string(),
            FieldOption::Text(TextOption {
                doc_values: false,
                ..Default::default()
            }),
        );
        let mut writer = InvertedIndexWriter::new(storage.clone(), config).unwrap();

        let doc = Document::builder()
            .add_field("title", crate::data::DataValue::Text("sortable".into()))
            .add_field(
                "internal_note",
                crate::data::DataValue::Text("opted out via schema".into()),
            )
            .build();
        writer.add_document(doc).unwrap();

        let serialized = flushed_dv(&mut writer, &storage);
        let names = String::from_utf8_lossy(&serialized).to_string();

        assert!(
            names.contains("title"),
            "a field without doc_values: false must still get a column"
        );
        assert!(
            !names.contains("internal_note"),
            "doc_values: false must keep the field out of DocValues even \
             though its value type (Text) is otherwise a DocValues candidate"
        );
    }

    /// #1047: `doc_values: false` on a large field must measurably shrink
    /// the `.dv` payload, mirroring
    /// [`doc_values_payload_does_not_scale_with_binary_fields`] but for
    /// the schema flag rather than a type-based exclusion.
    #[test]
    fn doc_values_false_shrinks_the_dv_payload_for_a_large_field() {
        use crate::lexical::core::field::{FieldOption, TextOption};

        let build = |doc_values: bool| -> usize {
            let storage = memory_storage();
            let mut config = loose_config();
            config.fields.insert(
                "title".to_string(),
                FieldOption::Text(TextOption::default()),
            );
            config.fields.insert(
                "notes".to_string(),
                FieldOption::Text(TextOption {
                    doc_values,
                    ..Default::default()
                }),
            );
            let mut writer = InvertedIndexWriter::new(storage.clone(), config).unwrap();
            for i in 0..20u64 {
                let doc = Document::builder()
                    .add_field("title", crate::data::DataValue::Text(format!("doc {i}")))
                    .add_field("notes", crate::data::DataValue::Text("x".repeat(4096)))
                    .build();
                writer.upsert_document(i, doc).unwrap();
            }
            flushed_dv(&mut writer, &storage).len()
        };

        let with_dv = build(true);
        let without_dv = build(false);
        assert!(
            without_dv < with_dv,
            "doc_values: false on a large field must shrink the .dv payload: \
             {without_dv} (false) vs {with_dv} (true)"
        );
    }

    /// #1083: repeated occurrences of the same term in one document must
    /// aggregate into a single posting whose frequency equals the actual
    /// occurrence count, in both the positions-enabled and
    /// positions-disabled paths.
    ///
    /// Before the aggregation fix, each occurrence's `AnalyzedTerm`
    /// carried a running frequency count (1, 2, 3, ...) and
    /// `PostingList::add_posting` summed those across occurrences,
    /// turning 3 occurrences of "cat" into a triangular-number frequency
    /// of 6 instead of 3.
    #[test]
    fn repeated_term_frequency_does_not_accumulate_triangularly() {
        use crate::lexical::index::inverted::core::posting::TermPostingIndex;

        let run = |store_term_positions: bool| -> u32 {
            let storage = Arc::new(crate::storage::memory::MemoryStorage::new(
                crate::storage::memory::MemoryStorageConfig::default(),
            ));
            let config = InvertedIndexWriterConfig {
                store_term_positions,
                ..Default::default()
            };
            let mut writer = InvertedIndexWriter::new(storage, config).unwrap();
            let doc = Document::builder()
                .add_field(
                    "title",
                    crate::data::DataValue::Text("cat cat cat".to_string()),
                )
                .build();
            writer.upsert_document(0, doc).unwrap();

            let index: &TermPostingIndex = &writer.inverted_index;
            let posting_list = index
                .get_posting_list("title:cat")
                .expect("term must be indexed");
            assert_eq!(posting_list.len(), 1);
            posting_list.iter().next().unwrap().frequency
        };

        assert_eq!(run(true), 3, "positions-enabled path");
        assert_eq!(run(false), 3, "positions-disabled path");
    }

    fn stacked(text: &str, increment: usize) -> Token {
        Token::new(text, 0).with_position_increment(increment)
    }

    fn term_positions(terms: &[AnalyzedTerm]) -> Vec<(&str, u32)> {
        terms
            .iter()
            .map(|t| (t.term.as_str(), t.position))
            .collect()
    }

    /// #1252: a synonym stacked with increment 0 shares its word's position,
    /// so a phrase through it compares the same positions as without it.
    #[test]
    fn stacked_tokens_are_indexed_at_one_position() {
        let terms = tokens_to_analyzed_terms(vec![
            stacked("a", 1),
            stacked("big", 1),
            stacked("large", 0),
            stacked("dog", 1),
        ]);
        assert_eq!(
            term_positions(&terms),
            vec![("a", 0), ("big", 1), ("large", 1), ("dog", 2)]
        );
    }

    /// Several synonyms of one group can stack the same word twice at one
    /// node ("united" for "united states" and "united states of america");
    /// it must count once, or its term frequency would be inflated.
    #[test]
    fn the_same_term_twice_at_one_position_is_indexed_once() {
        let terms = tokens_to_analyzed_terms(vec![
            stacked("usa", 1),
            stacked("united", 0),
            stacked("united", 0),
            stacked("states", 1),
            stacked("states", 0),
            stacked("of", 1),
            stacked("america", 1),
            stacked("united", 1),
        ]);
        assert_eq!(
            term_positions(&terms),
            vec![
                ("usa", 0),
                ("united", 0),
                ("states", 1),
                ("of", 2),
                ("america", 3),
                ("united", 4)
            ]
        );
        let united: Vec<u32> = terms
            .iter()
            .filter(|t| t.term == "united")
            .map(|t| t.frequency)
            .collect();
        assert_eq!(united, vec![1, 2], "a skipped duplicate is not counted");
    }

    /// The next element of a multi-valued field starts `gap` positions
    /// after the previous element's last position, not after its token
    /// count, so a stacked synonym does not push it further out.
    #[test]
    fn text_array_gap_follows_positions_not_token_count() {
        use crate::analysis::analyzer::pipeline::PipelineAnalyzer;
        use crate::analysis::synonym::dictionary::SynonymDictionary;
        use crate::analysis::token_filter::synonym_graph::SynonymGraphFilter;
        use crate::analysis::tokenizer::whitespace::WhitespaceTokenizer;

        let mut dict = SynonymDictionary::new(None).unwrap();
        dict.add_synonym_group(vec!["big".to_string(), "large".to_string()]);
        let analyzer: Arc<dyn Analyzer> = Arc::new(
            PipelineAnalyzer::new(Arc::new(WhitespaceTokenizer::new()))
                .add_filter(Arc::new(SynonymGraphFilter::new(dict, true))),
        );
        let value = DataValue::TextArray(vec!["big".to_string(), "dog".to_string()]);

        let (terms, _) = analyze_field_value("tags", &value, &analyzer, 100).unwrap();
        assert_eq!(
            term_positions(&terms),
            vec![("big", 0), ("large", 0), ("dog", 101)]
        );
    }

    fn synonym_pipeline(
        groups: &[&[&str]],
        keep_original: bool,
    ) -> crate::analysis::analyzer::pipeline::PipelineAnalyzer {
        use crate::analysis::analyzer::pipeline::PipelineAnalyzer;
        use crate::analysis::synonym::dictionary::SynonymDictionary;
        use crate::analysis::token_filter::synonym_graph::SynonymGraphFilter;
        use crate::analysis::tokenizer::whitespace::WhitespaceTokenizer;

        let mut dict = SynonymDictionary::new(None).unwrap();
        for group in groups {
            dict.add_synonym_group(group.iter().map(|s| s.to_string()).collect());
        }
        PipelineAnalyzer::new(Arc::new(WhitespaceTokenizer::new()))
            .add_filter(Arc::new(SynonymGraphFilter::new(dict, keep_original)))
    }

    fn synonym_analyzer(groups: &[&[&str]], keep_original: bool) -> Arc<dyn Analyzer> {
        Arc::new(synonym_pipeline(groups, keep_original))
    }

    fn term_occurrences(terms: &[AnalyzedTerm]) -> Vec<(&str, u32, u32)> {
        terms
            .iter()
            .map(|t| (t.term.as_str(), t.position, t.frequency))
            .collect()
    }

    const ML_GROUP: &[&str] = &["ml", "machine learning", "statistical machine learning"];

    /// Synonym groups, `keep_original`, the text, and its `(term, position,
    /// frequency)` in order.
    type IndexedCase<'a> = (
        &'a [&'a [&'a str]],
        bool,
        &'a str,
        &'a [(&'a str, u32, u32)],
    );

    /// #1262: the synonym filter gives each multi-word member its own inner
    /// nodes, and indexing flattens that graph so the members' words share
    /// positions again. These are the positions the index has stored since
    /// #1252, and they must not change.
    #[test]
    fn multi_word_synonyms_are_indexed_at_flat_positions() {
        let cases: &[IndexedCase] = &[
            (
                &[ML_GROUP],
                true,
                "ml is fun",
                &[
                    ("ml", 0, 1),
                    ("machine", 0, 1),
                    ("statistical", 0, 1),
                    ("learning", 1, 1),
                    ("machine", 1, 2),
                    ("learning", 2, 2),
                    ("is", 3, 1),
                    ("fun", 4, 1),
                ],
            ),
            (
                &[ML_GROUP],
                true,
                "machine learning is fun",
                &[
                    ("machine", 0, 1),
                    ("ml", 0, 1),
                    ("statistical", 0, 1),
                    ("learning", 1, 1),
                    ("machine", 1, 2),
                    ("learning", 2, 2),
                    ("is", 3, 1),
                    ("fun", 4, 1),
                ],
            ),
            (
                &[ML_GROUP],
                true,
                "statistical machine learning is fun",
                &[
                    ("statistical", 0, 1),
                    ("ml", 0, 1),
                    ("machine", 0, 1),
                    ("machine", 1, 2),
                    ("learning", 1, 1),
                    ("learning", 2, 2),
                    ("is", 3, 1),
                    ("fun", 4, 1),
                ],
            ),
            (
                &[ML_GROUP],
                true,
                "ml ml",
                &[
                    ("ml", 0, 1),
                    ("machine", 0, 1),
                    ("statistical", 0, 1),
                    ("learning", 1, 1),
                    ("machine", 1, 2),
                    ("learning", 2, 2),
                    ("ml", 3, 2),
                    ("machine", 3, 3),
                    ("statistical", 3, 2),
                    ("learning", 4, 3),
                    ("machine", 4, 4),
                    ("learning", 5, 4),
                ],
            ),
            (
                &[ML_GROUP],
                true,
                "fun ml",
                &[
                    ("fun", 0, 1),
                    ("ml", 1, 1),
                    ("machine", 1, 1),
                    ("statistical", 1, 1),
                    ("learning", 2, 1),
                    ("machine", 2, 2),
                    ("learning", 3, 2),
                ],
            ),
            (
                &[ML_GROUP],
                false,
                "ml is fun",
                &[
                    ("machine", 0, 1),
                    ("statistical", 0, 1),
                    ("learning", 1, 1),
                    ("machine", 1, 2),
                    ("learning", 2, 2),
                    ("is", 3, 1),
                    ("fun", 4, 1),
                ],
            ),
            (
                &[ML_GROUP],
                false,
                "machine learning is fun",
                &[
                    ("ml", 0, 1),
                    ("statistical", 0, 1),
                    ("machine", 1, 1),
                    ("learning", 2, 1),
                    ("is", 3, 1),
                    ("fun", 4, 1),
                ],
            ),
            (
                &[ML_GROUP],
                false,
                "statistical machine learning is fun",
                &[
                    ("ml", 0, 1),
                    ("machine", 0, 1),
                    ("learning", 1, 1),
                    ("is", 2, 1),
                    ("fun", 3, 1),
                ],
            ),
            (
                &[ML_GROUP],
                false,
                "ml ml",
                &[
                    ("machine", 0, 1),
                    ("statistical", 0, 1),
                    ("learning", 1, 1),
                    ("machine", 1, 2),
                    ("learning", 2, 2),
                    ("machine", 3, 3),
                    ("statistical", 3, 2),
                    ("learning", 4, 3),
                    ("machine", 4, 4),
                    ("learning", 5, 4),
                ],
            ),
            (
                &[ML_GROUP],
                false,
                "fun ml",
                &[
                    ("fun", 0, 1),
                    ("machine", 1, 1),
                    ("statistical", 1, 1),
                    ("learning", 2, 1),
                    ("machine", 2, 2),
                    ("learning", 3, 2),
                ],
            ),
            (
                &[&["machine learning", "deep vision"]],
                true,
                "machine learning",
                &[
                    ("machine", 0, 1),
                    ("deep", 0, 1),
                    ("learning", 1, 1),
                    ("vision", 1, 1),
                ],
            ),
            (
                &[&["machine learning", "deep vision"]],
                true,
                "deep vision",
                &[
                    ("deep", 0, 1),
                    ("machine", 0, 1),
                    ("vision", 1, 1),
                    ("learning", 1, 1),
                ],
            ),
            // Both members end in "learning": it is indexed once.
            (
                &[&["machine learning", "deep learning"]],
                true,
                "machine learning",
                &[("machine", 0, 1), ("deep", 0, 1), ("learning", 1, 1)],
            ),
        ];
        for (groups, keep_original, text, expected) in cases {
            let analyzer = synonym_analyzer(groups, *keep_original);
            let value = DataValue::Text(text.to_string());
            let (terms, _) = analyze_field_value("body", &value, &analyzer, 100).unwrap();
            assert_eq!(
                term_occurrences(&terms),
                expected.to_vec(),
                "{text:?}, keep_original = {keep_original}"
            );
        }
    }

    /// The next element starts after the flat positions of the previous
    /// one, however many nodes its graph had.
    #[test]
    fn text_array_gap_follows_flat_positions_of_multi_word_synonyms() {
        let analyzer = synonym_analyzer(&[ML_GROUP], true);
        let value = DataValue::TextArray(vec![
            "statistical machine learning".to_string(),
            "fun".to_string(),
        ]);

        let (terms, _) = analyze_field_value("tags", &value, &analyzer, 100).unwrap();
        assert_eq!(
            term_positions(&terms),
            vec![
                ("statistical", 0),
                ("ml", 0),
                ("machine", 0),
                ("machine", 1),
                ("learning", 1),
                ("learning", 2),
                ("fun", 103)
            ]
        );
    }

    /// #1259: stop words removed after the synonym filter leave no
    /// position, inside a member as elsewhere, and do not move the other
    /// members' words. Without synonyms the positions are those stored
    /// before.
    #[test]
    fn stop_words_removed_after_the_synonym_filter_leave_no_position() {
        use crate::analysis::token_filter::stop::StopFilter;

        let analyzer = |groups: &[&[&str]]| -> Arc<dyn Analyzer> {
            Arc::new(
                synonym_pipeline(groups, true)
                    .add_filter(Arc::new(StopFilter::from_words(vec!["of", "the"]))),
            )
        };
        let positions = |groups: &[&[&str]], text: &str| {
            let value = DataValue::Text(text.to_string());
            let (terms, _) = analyze_field_value("body", &value, &analyzer(groups), 100).unwrap();
            terms
                .into_iter()
                .map(|t| (t.term, t.position))
                .collect::<Vec<_>>()
        };
        let expected = |pairs: &[(&str, u32)]| {
            pairs
                .iter()
                .map(|&(term, position)| (term.to_string(), position))
                .collect::<Vec<_>>()
        };

        assert_eq!(
            positions(&[], "the statue of liberty"),
            expected(&[("statue", 0), ("liberty", 1)])
        );
        assert_eq!(
            positions(
                &[&["statue of liberty", "lady liberty"]],
                "the statue of liberty"
            ),
            expected(&[("statue", 0), ("lady", 0), ("liberty", 1)])
        );
        assert_eq!(
            positions(
                &[&["usa", "united states of america", "united states"]],
                "usa rocks"
            ),
            expected(&[
                ("usa", 0),
                ("united", 0),
                ("states", 1),
                ("america", 2),
                ("rocks", 3)
            ])
        );
        assert_eq!(
            positions(&[&["the", "a"]], "big the dog"),
            expected(&[("big", 0), ("a", 1), ("dog", 2)])
        );
    }

    // ---- Issue #1168: rebuild equivalence and `.dv` byte pins ------------

    fn memory_storage() -> Arc<dyn Storage> {
        Arc::new(crate::storage::memory::MemoryStorage::new(
            crate::storage::memory::MemoryStorageConfig::default(),
        ))
    }

    /// Loose layout, so each part of a flushed segment is its own file.
    fn loose_config() -> InvertedIndexWriterConfig {
        InvertedIndexWriterConfig {
            use_compound: false,
            ..Default::default()
        }
    }

    /// Every file in `storage`, keyed by name.
    fn stored_files(storage: &Arc<dyn Storage>) -> std::collections::BTreeMap<String, Vec<u8>> {
        storage
            .list_files()
            .unwrap()
            .into_iter()
            .map(|name| {
                let mut input = storage.open_input(&name).unwrap();
                let mut bytes = Vec::new();
                std::io::Read::read_to_end(&mut input, &mut bytes).unwrap();
                (name, bytes)
            })
            .collect()
    }

    /// Commits `writer` (a loose-layout writer over `storage` holding no
    /// earlier segment) and returns the `.dv` part it flushed.
    fn flushed_dv(writer: &mut InvertedIndexWriter, storage: &Arc<dyn Storage>) -> Vec<u8> {
        writer.commit().unwrap();
        let mut dv: Vec<(String, Vec<u8>)> = stored_files(storage)
            .into_iter()
            .filter(|(name, _)| name.ends_with(".dv"))
            .collect();
        assert_eq!(dv.len(), 1, "expected exactly one .dv part");
        dv.pop().unwrap().1
    }

    fn golden_doc(id: u64) -> Document {
        let builder = Document::builder()
            .add_text("title", format!("title {id}"))
            .add_integer("count", id as i64 * 10)
            .add_boolean("flag", id.is_multiple_of(2))
            .add_int64_array("tags", vec![id as i64, 100 - id as i64])
            .add_field("blob", DataValue::Bytes(vec![1, 2, 3], None));
        // A sparse column: one document has no `price`.
        if id == 5 {
            builder.build()
        } else {
            builder.add_float("price", id as f64 + 0.5).build()
        }
    }

    /// Pins the exact `.dv` bytes a flush writes (Issue #1168), so changing
    /// when or how DocValues are built cannot change the on-disk format.
    /// Documents go in out of doc_id order on purpose, and a second writer
    /// fed the same documents in another order must write the same bytes.
    #[test]
    fn flushed_doc_values_bytes_are_pinned() {
        let build = |order: &[u64]| -> Vec<u8> {
            let storage = memory_storage();
            let mut writer = InvertedIndexWriter::new(storage.clone(), loose_config()).unwrap();
            for &id in order {
                writer.upsert_document(id, golden_doc(id)).unwrap();
            }
            flushed_dv(&mut writer, &storage)
        };

        let bytes = build(&[7, 2, 5]);
        let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, GOLDEN_DV_HEX, "the flushed .dv bytes changed");
        assert_eq!(
            build(&[2, 5, 7]),
            bytes,
            "insertion order must not change the flushed .dv bytes"
        );
    }

    /// `golden_doc` for ids 2, 5 and 7, as `DocValuesWriter` serialized it
    /// before Issue #1168, but for the version (2.0) and the checksum footer
    /// of Issue #1978. Columns `count`, `flag`, `price` (absent for 5),
    /// `tags`, `title`; the `Bytes` field `blob` is excluded by type.
    const GOLDEN_DV_HEX: &str = concat!(
        "4456464602000500000005000000636f756e7403000000000000008000000000",
        "0000000200000000000000020000000000000014000000000000000000000000",
        "0000000000000000000000050000000000000002000000000000003200000000",
        "0000000000000000000000000000000000000007000000000000000200000000",
        "00000046000000000000000000000000000000000000000000000088ffffff03",
        "00000004000000666c6167030000000000000080000000000000000200000000",
        "0000000101000000000000000000000000000000000000000000000000000000",
        "0000000500000000000000010000000000000000000000000000000000000000",
        "0000000000000000000000070000000000000001000000000000000000000000",
        "0000000000000000000000000000000000000088ffffff030000000500000070",
        "7269636502000000000000005800000000000000020000000000000003000000",
        "0000000000000000000004400000000000000000000000000000000007000000",
        "0000000003000000000000000000000000001e40000000000000000000000000",
        "00000000b0ffffff0200000004000000746167730300000000000000b0000000",
        "000000000200000000000000620000000000000005000000000000005f000000",
        "0000000007000000000000005d0000000000000002000000000000000a000000",
        "c4ffffff02000000000000000000000000000000000000000000000005000000",
        "000000000a000000acffffff0200000000000000000000000000000000000000",
        "0000000007000000000000000a00000094ffffff020000000000000000000000",
        "00000000000000000000000088ffffff03000000050000007469746c65030000",
        "000000000080000000000000000200000000000000040000007469746c652032",
        "ff00000000000000000000000000000000000000000500000000000000040000",
        "007469746c652035ff0000000000000000000000000000000000000000070000",
        "0000000000040000007469746c652037ff000000000000000000000000000000",
        "000000000088ffffff03000000cd1ba7184c435243",
    );

    /// Deterministic 64-bit LCG (Knuth's MMIX constants), so the oracle
    /// below replays identically without a `rand` dependency.
    struct Lcg(u64);

    impl Lcg {
        fn below(&mut self, n: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) % n
        }
    }

    /// `body` keeps positions, `tags` does not, `n` is numeric (points and
    /// DocValues).
    fn oracle_config() -> InvertedIndexWriterConfig {
        use crate::lexical::core::field::{FieldOption, IntegerOption, TextOption};

        let mut config = loose_config();
        config
            .fields
            .insert("body".to_string(), FieldOption::Text(TextOption::default()));
        config.fields.insert(
            "tags".to_string(),
            FieldOption::Text(TextOption {
                term_vectors: false,
                ..Default::default()
            }),
        );
        config.fields.insert(
            "n".to_string(),
            FieldOption::Integer(IntegerOption::default()),
        );
        config
    }

    const ORACLE_WORDS: [&str; 4] = ["alpha", "beta", "gamma", "delta"];

    fn oracle_words(rng: &mut Lcg, count: u64) -> String {
        (0..count)
            .map(|_| ORACLE_WORDS[rng.below(ORACLE_WORDS.len() as u64) as usize])
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn oracle_doc(rng: &mut Lcg) -> Document {
        let body_len = 2 + rng.below(4);
        let body = oracle_words(rng, body_len);
        let tags_len = 1 + rng.below(3);
        let tags = oracle_words(rng, tags_len);
        Document::builder()
            .add_text("body", body)
            .add_text("tags", tags)
            .add_integer("n", rng.below(50) as i64)
            .build()
    }

    /// A merge-replay-shaped document: one analyzed term carrying an
    /// already-aggregated frequency on a positions-off field (#1234).
    fn collapsed_frequency_doc() -> AnalyzedDocument {
        let mut doc = AnalyzedDocument::new();
        doc.field_terms.insert(
            "tags".to_string(),
            vec![AnalyzedTerm {
                term: "gamma".to_string(),
                position: 0,
                frequency: 5,
                offset: (0, 0),
            }],
        );
        doc.field_lengths.insert("tags".to_string(), 5);
        doc
    }

    #[derive(Clone)]
    enum OracleEntry {
        Document(Document),
        Analyzed(Box<AnalyzedDocument>),
    }

    /// Runs a seeded mix of upserts, same-id re-upserts, deletes,
    /// delete-then-re-upserts and #1234-shaped analyzed documents against
    /// writer A, and returns A plus the surviving entries in A's final
    /// buffer order (a re-upserted document moves to the end, exactly as
    /// `remove_pending_document`'s `retain` and the following push do).
    fn run_oracle_ops(
        seed: u64,
        storage: &Arc<dyn Storage>,
    ) -> (InvertedIndexWriter, Vec<(u64, OracleEntry)>) {
        let mut rng = Lcg(seed);
        let mut writer = InvertedIndexWriter::new(storage.clone(), oracle_config()).unwrap();
        let mut live: Vec<(u64, OracleEntry)> = Vec::new();
        let mut deleted: AHashSet<u64> = AHashSet::new();
        let mut next_fresh_id = 1_000u64;
        let mut delete_then_reupserts = 0;
        let mut same_id_reupserts = 0;

        for _ in 0..300 {
            match rng.below(10) {
                0..=5 => {
                    let id = rng.below(12);
                    let doc = oracle_doc(&mut rng);
                    if deleted.remove(&id) {
                        delete_then_reupserts += 1;
                    }
                    if live.iter().any(|(live_id, _)| *live_id == id) {
                        same_id_reupserts += 1;
                    }
                    writer.upsert_document(id, doc.clone()).unwrap();
                    live.retain(|(live_id, _)| *live_id != id);
                    live.push((id, OracleEntry::Document(doc)));
                }
                6..=8 => {
                    let id = rng.below(12);
                    writer.delete_document(id).unwrap();
                    if live.iter().any(|(live_id, _)| *live_id == id) {
                        deleted.insert(id);
                    }
                    live.retain(|(live_id, _)| *live_id != id);
                }
                _ => {
                    let id = next_fresh_id;
                    next_fresh_id += 1;
                    let doc = collapsed_frequency_doc();
                    writer.upsert_analyzed_document(id, doc.clone()).unwrap();
                    live.push((id, OracleEntry::Analyzed(Box::new(doc))));
                }
            }
        }
        assert!(
            delete_then_reupserts > 0 && same_id_reupserts > 0,
            "seed {seed} must exercise both re-upsert paths \
             ({delete_then_reupserts} delete-then-re-upserts, {same_id_reupserts} same-id)"
        );
        (writer, live)
    }

    /// Writer B: only the surviving entries, in A's final buffer order.
    fn clean_writer(
        storage: &Arc<dyn Storage>,
        live: &[(u64, OracleEntry)],
    ) -> InvertedIndexWriter {
        let mut writer = InvertedIndexWriter::new(storage.clone(), oracle_config()).unwrap();
        for (id, entry) in live {
            match entry {
                OracleEntry::Document(doc) => writer.upsert_document(*id, doc.clone()).unwrap(),
                OracleEntry::Analyzed(doc) => writer
                    .upsert_analyzed_document(*id, doc.as_ref().clone())
                    .unwrap(),
            }
        }
        writer
    }

    /// Issue #1168: a document deleted and then upserted again under the
    /// same id before a flush must not keep answering NRT lookups for terms
    /// only its deleted version had. `delete_document` drops the id from
    /// `buffered_doc_ids`, so the re-upsert used to skip the eager purge and
    /// merge its new postings into the deleted version's stale ones.
    #[test]
    fn delete_then_reupsert_leaves_no_stale_postings() {
        let mut writer = InvertedIndexWriter::new(memory_storage(), loose_config()).unwrap();
        writer
            .upsert_document(
                1,
                Document::builder().add_text("body", "alpha beta").build(),
            )
            .unwrap();
        writer.delete_document(1).unwrap();
        writer
            .upsert_document(
                1,
                Document::builder().add_text("body", "alpha gamma").build(),
            )
            .unwrap();

        let nrt = |term: &str| writer.find_doc_ids_by_term("body", term).unwrap();
        assert_eq!(nrt("beta"), None, "only the deleted version had `beta`");
        assert_eq!(nrt("gamma"), Some(vec![1]));
        assert_eq!(nrt("alpha"), Some(vec![1]));

        let alpha = writer
            .inverted_index
            .get_posting_list("body:alpha")
            .unwrap();
        assert_eq!(alpha.postings.len(), 1);
        assert_eq!(
            alpha.postings[0].frequency, 1,
            "the live version has one `alpha`; the deleted one's must not be merged in"
        );
    }

    /// Issue #1168: whatever the writer does with removed documents before a
    /// flush, its NRT lookups must answer, and its flushed segment must be
    /// byte-identical to, those of a writer that only ever saw the surviving
    /// documents.
    #[test]
    fn deferred_removals_flush_the_same_bytes_as_a_clean_writer() {
        let nrt = |writer: &InvertedIndexWriter, field: &str, term: &str| {
            let mut ids = writer.find_doc_ids_by_term(field, term).unwrap();
            if let Some(ids) = ids.as_mut() {
                ids.sort_unstable();
            }
            ids
        };

        for seed in [1u64, 7, 42, 1168] {
            let storage_a = memory_storage();
            let (mut a, live) = run_oracle_ops(seed, &storage_a);
            let storage_b = memory_storage();
            let mut b = clean_writer(&storage_b, &live);

            for field in ["body", "tags"] {
                for term in ORACLE_WORDS {
                    assert_eq!(
                        nrt(&a, field, term),
                        nrt(&b, field, term),
                        "seed {seed}: NRT lookup of {field}:{term} before the flush"
                    );
                }
            }

            a.commit().unwrap();
            b.commit().unwrap();
            assert_eq!(
                stored_files(&storage_a),
                stored_files(&storage_b),
                "seed {seed}: the flushed segment must not depend on removal history"
            );
        }
    }

    // ---- Issue #1165: buffered points as per-field columns ---------------

    /// A loose-layout writer that flushes only when told to.
    fn manual_flush_writer(storage: Arc<dyn Storage>) -> InvertedIndexWriter {
        let config = InvertedIndexWriterConfig {
            max_buffered_docs: usize::MAX,
            max_buffer_memory: usize::MAX,
            ..loose_config()
        };
        InvertedIndexWriter::new(storage, config).unwrap()
    }

    fn float_doc(field: &str, value: f64) -> Document {
        Document::builder().add_float(field, value).build()
    }

    /// Whether any committed `.bkd` part belongs to `field`.
    fn has_bkd(storage: &Arc<dyn Storage>, field: &str) -> bool {
        let suffix = format!(".{field}.bkd");
        storage
            .list_files()
            .unwrap()
            .iter()
            .any(|f| f.ends_with(&suffix))
    }

    /// The columns are dropped with the rest of the buffer, so the estimate
    /// returns to an empty writer's after a flush and after a rollback.
    #[test]
    fn estimate_returns_to_baseline_after_commit_and_rollback() {
        let mut writer = manual_flush_writer(memory_storage());
        let baseline = writer.buffered_memory_usage();
        let tagged = |id: u64| {
            Document::builder()
                .add_int64_array("tags", vec![id as i64, 1, 2])
                .build()
        };

        for id in 0..50 {
            writer.upsert_document(id, tagged(id)).unwrap();
        }
        assert!(writer.buffered_memory_usage() > baseline);
        writer.commit().unwrap();
        assert_eq!(writer.buffered_memory_usage(), baseline, "after commit");

        for id in 50..100 {
            writer.upsert_document(id, tagged(id)).unwrap();
        }
        writer.rollback().unwrap();
        assert_eq!(writer.buffered_memory_usage(), baseline, "after rollback");
    }

    /// Rolled-back points must not reach the next segment.
    #[test]
    fn rollback_discards_buffered_points() {
        let storage = memory_storage();
        let mut writer = manual_flush_writer(storage.clone());
        writer.upsert_document(1, float_doc("gone", 1.0)).unwrap();
        writer.rollback().unwrap();
        writer.upsert_document(2, float_doc("kept", 2.0)).unwrap();
        writer.commit().unwrap();

        assert!(has_bkd(&storage, "kept"));
        assert!(!has_bkd(&storage, "gone"));
    }

    /// A deleted document's points are skipped at flush time, so a field
    /// only it carried writes no `.bkd`.
    #[test]
    fn a_field_whose_points_were_all_deleted_writes_no_bkd() {
        let storage = memory_storage();
        let mut writer = manual_flush_writer(storage.clone());
        let both = Document::builder()
            .add_float("gone", 1.0)
            .add_float("kept", 1.0)
            .build();
        writer.upsert_document(1, both).unwrap();
        writer.upsert_document(2, float_doc("kept", 2.0)).unwrap();
        writer.delete_document(1).unwrap();
        writer.commit().unwrap();

        assert!(has_bkd(&storage, "kept"));
        assert!(!has_bkd(&storage, "gone"));
    }

    /// A point of a version replaced while buffered never reaches the BKD
    /// writer, and the replacement's point, which shares the doc id, is
    /// written. The replaced version holds a 2-dimensional point in the
    /// 1-dimensional field, so a leak would fail the flush on the mixed
    /// dimensionalities. (This test used a `NaN`, which the BKD writer
    /// rejects too, until the analysis began rejecting a `NaN` point before
    /// it is buffered, Issue #1604.)
    #[test]
    fn a_replaced_point_does_not_fail_the_flush() {
        let storage = memory_storage();
        let mut writer = manual_flush_writer(storage.clone());
        let geo = Document::builder().add_geo("f", 35.0, 139.0).build();
        writer.upsert_document(1, geo).unwrap();
        writer.upsert_document(1, float_doc("f", 1.0)).unwrap();
        writer.commit().unwrap();

        assert!(has_bkd(&storage, "f"));
    }

    /// Issue #1604: a document with a `NaN` point is rejected when it is
    /// upserted, so nothing is buffered and the next commit succeeds; the
    /// BKD writer used to reject it only at that commit.
    #[test]
    fn a_nan_point_is_rejected_at_upsert() {
        let storage = memory_storage();
        let mut writer = manual_flush_writer(storage.clone());
        let err = writer
            .upsert_document(1, float_doc("f", f64::NAN))
            .unwrap_err();
        assert!(
            matches!(&err, LaurusError::InvalidArgument(m) if m.contains("a NaN value cannot be indexed")),
            "{err:?}"
        );
        writer.upsert_document(2, float_doc("f", 1.0)).unwrap();
        writer.commit().unwrap();
        assert!(has_bkd(&storage, "f"));
    }

    /// A field whose buffered points have two dimensionalities fails the
    /// flush before any part is written; the buffer is kept, so once the
    /// offending document is deleted the retried commit succeeds.
    #[test]
    fn mixed_point_dimensionalities_fail_the_flush_before_any_part() {
        let storage = memory_storage();
        let mut writer = manual_flush_writer(storage.clone());
        let points = |points: Vec<Vec<f64>>| {
            let mut doc = AnalyzedDocument::new();
            doc.point_values.insert("x".to_string(), points);
            doc
        };
        writer
            .upsert_analyzed_document(1, points(vec![vec![1.0]]))
            .unwrap();
        writer
            .upsert_analyzed_document(2, points(vec![vec![1.0, 2.0]]))
            .unwrap();

        let err = writer.commit().unwrap_err().to_string();
        assert!(err.contains("1 and 2 dimensions"), "{err}");
        let files = storage.list_files().unwrap();
        assert!(
            files.iter().all(|f| !f.starts_with("segment_")),
            "a failed flush must leave no segment parts: {files:?}"
        );

        writer.delete_document(2).unwrap();
        writer.commit().unwrap();
        assert!(has_bkd(&storage, "x"));
    }

    /// Issue #1604: a `NaN` coordinate of a BKD point is rejected with
    /// `InvalidArgument` when the value is analyzed, before anything is
    /// buffered, rather than by the BKD writer at commit. An infinite
    /// coordinate is still a point.
    #[test]
    fn analysis_rejects_a_nan_point_and_keeps_an_infinite_one() {
        use crate::analysis::analyzer::pipeline::PipelineAnalyzer;
        use crate::analysis::tokenizer::whitespace::WhitespaceTokenizer;
        use crate::data::{GeoEcefPoint, GeoPoint};

        let analyzer: Arc<dyn Analyzer> =
            Arc::new(PipelineAnalyzer::new(Arc::new(WhitespaceTokenizer::new())));
        let nan = f64::NAN;
        let inf = f64::INFINITY;
        let mut wrong = Vec::new();
        for (name, value, rejected) in [
            ("Float64 NaN", DataValue::Float64(nan), true),
            (
                "Float64Array NaN",
                DataValue::Float64Array(vec![1.0, nan]),
                true,
            ),
            (
                "Geo NaN",
                DataValue::Geo(GeoPoint { lat: nan, lon: 0.0 }),
                true,
            ),
            (
                "GeoArray NaN",
                DataValue::GeoArray(vec![GeoPoint { lat: 0.0, lon: nan }]),
                true,
            ),
            (
                "GeoEcef NaN",
                DataValue::GeoEcef(GeoEcefPoint::new(0.0, 0.0, nan)),
                true,
            ),
            (
                "GeoEcefArray NaN",
                DataValue::GeoEcefArray(vec![GeoEcefPoint::new(nan, 0.0, 0.0)]),
                true,
            ),
            ("Float64 inf", DataValue::Float64(inf), false),
            (
                "Float64Array -inf",
                DataValue::Float64Array(vec![-inf]),
                false,
            ),
            ("Float64 finite", DataValue::Float64(1.5), false),
        ] {
            let result = analyze_field_value("price", &value, &analyzer, 100);
            let ok = if rejected {
                matches!(
                    &result,
                    Err(LaurusError::InvalidArgument(m))
                        if m.contains("field 'price': a NaN value cannot be indexed")
                )
            } else {
                matches!(&result, Ok((_, points)) if !points.is_empty())
            };
            if !ok {
                wrong.push(format!("{name}: {:?}", result.map(|(_, p)| p)));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1889: a field rebuild that cannot keep the data of a document
    /// without a stored value would discard that of a document the writer
    /// holds since its last commit, in a segment it flushed and has not
    /// published as well as in its buffer. A deleted document does not
    /// count, and a change that keeps the data finds none.
    #[test]
    fn rebuild_would_discard_uncommitted_reads_the_unpublished_segments_and_the_buffer() {
        use crate::lexical::core::field::TextOption;

        let unstored = FieldOption::Text(TextOption::default().stored(false));
        let mut fields = HashMap::new();
        fields.insert("v".to_string(), unstored);
        let config = InvertedIndexWriterConfig {
            max_buffered_docs: 2,
            fields,
            ..Default::default()
        };
        let mut writer = InvertedIndexWriter::new(memory_storage(), config).unwrap();
        let doc = || {
            Document::builder()
                .add_text("v", "alpha beta")
                .add_text("body", "common")
                .build()
        };
        let discards = FieldOption::Text(TextOption::default().stored(false).analyzer("simple"));
        let keeps = FieldOption::Text(TextOption::default().stored(false).doc_values(false));

        writer.upsert_document(1, doc()).unwrap();
        writer.upsert_document(2, doc()).unwrap();
        writer.flush_if_full().unwrap();
        assert_eq!(
            (writer.pending_publish.len(), writer.buffered_docs.len()),
            (1, 0),
            "the two documents are in a flushed, unpublished segment"
        );
        let mut wrong = Vec::new();
        let mut check = |label: &str, writer: &InvertedIndexWriter, option, expected| {
            let found = writer
                .rebuild_would_discard_uncommitted("v", option)
                .unwrap();
            if found != expected {
                wrong.push(format!("{label}: {found}"));
            }
        };
        check("unpublished segment", &writer, &discards, true);
        check("unpublished segment, kept", &writer, &keeps, false);

        writer.delete_document(1).unwrap();
        writer.delete_document(2).unwrap();
        check("unpublished segment, deleted", &writer, &discards, false);

        writer.upsert_document(3, doc()).unwrap();
        assert_eq!(writer.buffered_docs.len(), 1, "the document is buffered");
        check("buffer", &writer, &discards, true);
        check("buffer, kept", &writer, &keeps, false);
        assert!(wrong.is_empty(), "{wrong:#?}");
    }
}
