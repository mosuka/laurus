//! Configuration for lexical index types.
//!
//! This module provides configuration types for lexical indexes.

use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::analysis::analyzer::analyzer::Analyzer;
use crate::analysis::analyzer::standard::StandardAnalyzer;
use crate::lexical::core::field::FieldOption;

/// serde default for [`InvertedIndexConfig::use_compound`].
fn default_use_compound() -> bool {
    crate::lexical::index::inverted::compound::default_use_compound()
}

/// serde default for [`InvertedIndexConfig::max_buffered_docs`] -- the
/// writer's own default, so wiring the field (Issue #1200) changed nothing
/// for a config that does not set it.
fn default_max_buffered_docs() -> usize {
    crate::lexical::index::inverted::writer::DEFAULT_MAX_BUFFERED_DOCS
}

/// serde default for [`InvertedIndexConfig::max_buffer_memory`]; see
/// [`default_max_buffered_docs`].
fn default_max_buffer_memory() -> usize {
    crate::lexical::index::inverted::writer::DEFAULT_MAX_BUFFER_MEMORY
}

/// serde default for [`InvertedIndexConfig::max_cache_memory`] -- the
/// reader's own default, like [`default_max_buffered_docs`] is the writer's.
fn default_max_cache_memory() -> usize {
    crate::lexical::index::inverted::reader::DEFAULT_MAX_CACHE_MEMORY
}

/// serde default for the flags that default on:
/// [`InvertedIndexConfig::store_doc_values`] -- a config missing the field
/// (every index created before Issue #1047) must behave exactly as it did
/// before the flag existed -- and [`InvertedIndexConfig::enable_posting_cache`].
fn default_true() -> bool {
    true
}

/// Configuration specific to inverted index.
///
/// These settings control the behavior of the inverted index implementation,
/// including segment management, buffering, compression, and term storage options.
#[derive(Clone, Serialize, Deserialize)]
pub struct InvertedIndexConfig {
    /// Write flushed segments as one compound `.cfs` container instead of
    /// loose per-part files (#554).
    ///
    /// One `create` + one fsync per segment instead of one per part.
    /// Readers detect the layout per segment, so loose and compound
    /// segments coexist freely. On by default;
    /// `LAURUS_NO_COMPOUND=1` restores the loose layout for one release
    /// as an escape hatch.
    #[serde(default = "default_use_compound")]
    pub use_compound: bool,

    /// Maximum number of documents the writer buffers in memory before
    /// flushing them to a new segment (Issue #1200). Defaults to `10_000`.
    ///
    /// Reaching this or [`Self::max_buffer_memory`], whichever comes first,
    /// writes the buffer out as an uncommitted segment; `commit()` flushes
    /// what remains and publishes all of them at once. Lower values bound
    /// ingestion memory more tightly, but one commit then publishes more
    /// segments, each flush pays its own write and fsync, and every query
    /// searches every segment. Auto-merge removes at most
    /// `merge_factor - 1` segments per commit (see [`Self::merge_factor`]),
    /// so the count can stay above [`Self::max_segments`] for several
    /// commits. `0` flushes after every document. Merges are unaffected:
    /// their writers are unbounded.
    ///
    /// The segment is written in the background while the writer fills the
    /// next buffer, so that puts do not wait for it, at most two at a time
    /// (Issues #2057 and #2067).
    #[serde(default = "default_max_buffered_docs")]
    pub max_buffered_docs: usize,

    /// Estimated memory, in bytes, the writer buffers before flushing to a
    /// new segment (Issue #1200). Defaults to 64 MiB.
    ///
    /// The estimate is the stored values and field lengths of the buffered
    /// documents, plus the memory that their postings and points take, those
    /// of documents removed since the last flush included. Otherwise this
    /// behaves like [`Self::max_buffered_docs`]: whichever threshold is
    /// reached first triggers the flush. It limits one buffer: up to two more
    /// are in memory while they are written.
    #[serde(default = "default_max_buffer_memory")]
    pub max_buffer_memory: usize,

    /// Index-wide default for whether term positions are stored.
    ///
    /// Positions are what phrase (`PhraseQuery` of two or more terms) and
    /// span (`SpanNearQuery` and friends) queries read — they are not a
    /// separate structure but section 4 of each posting list, gated per
    /// list by an `any_positions` byte. Nothing else consults them: BM25
    /// reads the posting list's own frequency section, and highlighting
    /// reads the tokens a field stores with
    /// [`TextOption::highlight_offsets`](crate::lexical::core::field::TextOption::highlight_offsets),
    /// or re-tokenizes the stored text.
    ///
    /// This is only the **default**. A `Text` field with an explicit
    /// [`TextOption::term_vectors`](crate::lexical::core::field::TextOption)
    /// overrides it (Issue #1083); this value governs schema-less fields,
    /// reserved `_`-prefixed fields, and non-`Text` lexical variants.
    /// Disabling it shrinks segments at the cost of phrase and span
    /// queries over the fields it applies to.
    pub store_term_vectors: bool,

    /// Index-wide default for whether a field's value is also copied into
    /// DocValues (Issue #1047).
    ///
    /// Like [`Self::store_term_vectors`], this is only the **default**: a
    /// field's own [`TextOption::doc_values`](crate::lexical::core::field::TextOption::doc_values)
    /// (or the equivalent on the other six field options that carry the
    /// flag) overrides it. This value governs schema-less fields,
    /// reserved `_`-prefixed fields, and any lexical field type declared
    /// without an explicit `doc_values` setting.
    ///
    /// Disabling it index-wide shrinks every segment at the cost of
    /// losing sort/facet/aggregation support on every field that does not
    /// explicitly opt back in via its own `doc_values: true`.
    #[serde(default = "default_true")]
    pub store_doc_values: bool,

    /// Merge factor for segment merging.
    ///
    /// Controls how many segments are merged at once: one merge takes at
    /// most this many segments, and a run of this many segments of similar
    /// size is merged before a shorter one. Once a commit's auto-merge has
    /// merged, it keeps merging until it has removed `merge_factor - 1`
    /// segments or no segments of similar size are left to merge, even
    /// when the count is back at or below [`Self::max_segments`] (Issue
    /// #1836). So commits that publish one segment each merge about once
    /// every `merge_factor - 1` commits. Higher values reduce the number of
    /// merge operations but create larger temporary segments. Values below
    /// `2` act as `2`.
    pub merge_factor: u32,

    /// Maximum number of segments before merging.
    ///
    /// When the number of segments exceeds this threshold, auto-merge runs
    /// after the commit to consolidate them, and once started it can take
    /// the count below the threshold (see [`Self::merge_factor`]). It only
    /// merges segments of similar size, at most 8 times apart (Issue
    /// #1397), so that a large segment is not rewritten every time it
    /// absorbs a small one. The count can therefore stay above this
    /// threshold while small segments wait for partners of similar size:
    /// as long as each commit publishes fewer than [`Self::merge_factor`]
    /// segments, it stays within
    /// `max(max_segments, 1 + log_8(index size / smallest segment))`.
    pub max_segments: u32,

    /// Upper bound, in bytes, on the estimated on-disk size of a segment
    /// auto-merge is willing to produce (Issue #1394). Defaults to
    /// `u64::MAX`: no cap.
    ///
    /// Auto-merge takes segments of similar size, up to
    /// [`Self::merge_factor`] of them, only while their combined on-disk
    /// size stays within this cap, and still merges them into exactly one
    /// segment. A segment at or over the cap is never merged again, so once
    /// the remaining segments no longer fit together the count can stay
    /// above [`Self::max_segments`]. A cap smaller than two freshly flushed
    /// segments stops auto-merge altogether, and `0` disables it.
    ///
    /// The cap approximates merge memory rather than bounding it: the
    /// sources' on-disk size and the merge writer's buffered memory are not
    /// 1:1 (a 20,000-document, 4-segment force-merge peaked at about 79 MB
    /// in `merge_stress_bench`), so set it well below the memory you can
    /// afford and confirm with a measurement.
    #[serde(default = "default_max_merged_segment_bytes")]
    pub max_merged_segment_bytes: u64,

    /// Analyzer for text fields.
    ///
    /// This analyzer is used to tokenize text during indexing and querying.
    /// Can be a PerFieldAnalyzer to use different analyzers for different fields.
    #[serde(skip)]
    #[serde(default = "default_analyzer")]
    pub analyzer: Arc<dyn Analyzer>,

    /// Default fields to search when no field is specified.
    #[serde(default)]
    pub default_fields: Vec<String>,

    /// Shard ID for the index.
    #[serde(default)]
    pub shard_id: u16,

    /// Field-specific configurations.
    /// If empty, all fields are indexed with default options (schema-less).
    #[serde(default)]
    pub fields: HashMap<String, FieldOption>,

    /// Budget of the snapshot-scoped query / filter result cache (Issue #578),
    /// in bytes. Defaults to 128 MiB.
    ///
    /// Repeated filter clauses (tenancy, category, status, …) are memoised as
    /// document-id sets so they are evaluated once per reader snapshot instead
    /// of on every request. The budget bounds the heap that the sets and their
    /// keys take (Issue #2101); the least recently used go first. A filter that
    /// matches more than 1/16 of the documents takes about a bit for each
    /// document of the index, and one that matches fewer about 2 bytes for
    /// each match: of filters that match 1%, the default holds about 6,300 with
    /// 1,000,000 documents, and about 65 with 100,000,000. If the filters your
    /// searches repeat do not fit together, they are evaluated again: raise the
    /// budget then. None of it is reserved up front. `0` disables the cache.
    ///
    /// It is a budget of its own, beside [`Self::max_cache_memory`].
    #[serde(default = "default_max_filter_cache_memory")]
    pub max_filter_cache_memory: usize,

    /// Maximum number of entries in the snapshot-scoped parsed-DSL query cache
    /// (Issue #590).
    ///
    /// A repeated DSL query string is parsed once per searcher snapshot and
    /// reused, avoiding the pest parse + analyzer tokenisation on every call.
    /// `0` disables the cache. Defaults to `1024`.
    #[serde(default = "default_parsed_query_cache_capacity")]
    pub parsed_query_cache_capacity: usize,

    /// Whether query readers cache posting lists per segment (Issue #612).
    /// Defaults to `true`.
    ///
    /// A repeated `(field, term)` lookup on a segment reader reuses the
    /// opened list and the blocks earlier searches decoded, with the
    /// segment's deletions applied, instead of reading and decoding them
    /// again (Issue #589). [`Self::max_cache_memory`] bounds the caches of all
    /// the segments, and the term-info cache with them. A commit keeps the
    /// readers, and so the caches, of the segments it left unchanged; a
    /// segment whose deletions changed gets a new reader with an empty cache
    /// (Issue #1423). Looking documents up by id, to get, replace or delete
    /// them, does not use the caches (Issue #2084).
    #[serde(default = "default_true")]
    pub enable_posting_cache: bool,

    /// Cache budget of query readers, in bytes (Issue #1200). Defaults to
    /// 512 MiB.
    ///
    /// It bounds the heap of the reader's term-info cache and of the posting
    /// caches of its segments, all together (Issue #2105). The term-info cache
    /// gets 1/8: it holds the statistics of the terms searches looked up,
    /// about 240,000 short terms in the default budget (Issue #2095). The
    /// posting caches get the rest, or nothing while
    /// [`Self::enable_posting_cache`] is off, and the term-info cache all of
    /// it. Half of their budget is split evenly among the segments, and half
    /// by the documents they hold. A commit or a merge that changes the
    /// segments changes the parts: the caches of the segments that stay keep
    /// what fits in their new part.
    ///
    /// Two things come on top of the budget for a while. A posting cache
    /// accounts what a search decoded when the search lets go of the list
    /// (Issue #2084), and a search that goes on over an older reader after a
    /// commit keeps the caches that only that reader has.
    ///
    /// The caches grow as they fill; building a reader reserves none of the
    /// budget (Issue #1431). `0` disables them all. The cache of filter
    /// results is not among them: see [`Self::max_filter_cache_memory`].
    #[serde(default = "default_max_cache_memory")]
    pub max_cache_memory: usize,
}

fn default_analyzer() -> Arc<dyn Analyzer> {
    Arc::new(StandardAnalyzer::new().expect("StandardAnalyzer should be creatable"))
}

/// serde default for [`InvertedIndexConfig::max_filter_cache_memory`] -- the
/// reader's own default, as for [`default_max_cache_memory`].
fn default_max_filter_cache_memory() -> usize {
    crate::lexical::index::inverted::reader::DEFAULT_MAX_FILTER_CACHE_MEMORY
}

/// serde default for [`InvertedIndexConfig::max_merged_segment_bytes`].
fn default_max_merged_segment_bytes() -> u64 {
    u64::MAX
}

fn default_parsed_query_cache_capacity() -> usize {
    1024
}

impl Default for InvertedIndexConfig {
    fn default() -> Self {
        InvertedIndexConfig {
            use_compound: default_use_compound(),
            max_buffered_docs: default_max_buffered_docs(),
            max_buffer_memory: default_max_buffer_memory(),
            store_term_vectors: true,
            store_doc_values: true,
            merge_factor: 10,
            max_segments: 100,
            max_merged_segment_bytes: default_max_merged_segment_bytes(),
            analyzer: std::sync::Arc::new(
                crate::analysis::analyzer::standard::StandardAnalyzer::new()
                    .expect("StandardAnalyzer should be creatable"),
            ),
            default_fields: Vec::new(),
            shard_id: 0,
            fields: HashMap::new(),
            max_filter_cache_memory: default_max_filter_cache_memory(),
            parsed_query_cache_capacity: default_parsed_query_cache_capacity(),
            enable_posting_cache: default_true(),
            max_cache_memory: default_max_cache_memory(),
        }
    }
}

impl std::fmt::Debug for InvertedIndexConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InvertedIndexConfig")
            .field("max_buffered_docs", &self.max_buffered_docs)
            .field("max_buffer_memory", &self.max_buffer_memory)
            .field("store_term_vectors", &self.store_term_vectors)
            .field("store_doc_values", &self.store_doc_values)
            .field("merge_factor", &self.merge_factor)
            .field("max_segments", &self.max_segments)
            .field("max_merged_segment_bytes", &self.max_merged_segment_bytes)
            .field("analyzer", &self.analyzer.name())
            .field("default_fields", &self.default_fields)
            .field("max_filter_cache_memory", &self.max_filter_cache_memory)
            .field(
                "parsed_query_cache_capacity",
                &self.parsed_query_cache_capacity,
            )
            .field("enable_posting_cache", &self.enable_posting_cache)
            .field("max_cache_memory", &self.max_cache_memory)
            .finish()
    }
}
