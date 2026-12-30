//! Configuration for the lexical engine.

use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::analysis::analyzer::analyzer::Analyzer;
use crate::lexical::index::config::InvertedIndexConfig;

/// Configuration for lexical index types.
///
/// This enum provides type-safe configuration for different index implementations.
/// Each variant contains the configuration specific to that index type.
///
/// # Design Pattern
///
/// This follows an enum-based configuration pattern where:
/// - Each index type has its own dedicated config struct
/// - Pattern matching ensures exhaustive handling of all index types
/// - New index types can be added without breaking existing code
///
/// # Index Types
///
/// - **Inverted**: Traditional inverted index (default)
///   - Fast full-text search
///   - Good for keyword queries
///   - Supports boolean operations
///
/// # Example
///
/// ```no_run
/// use laurus::lexical::store::config::LexicalIndexConfig;
/// use laurus::lexical::index::config::InvertedIndexConfig;
///
/// // Use default inverted index
/// let config = LexicalIndexConfig::default();
///
/// // Custom inverted index configuration
/// let mut inverted_config = InvertedIndexConfig::default();
/// inverted_config.max_buffered_docs = 50_000;
/// let config = LexicalIndexConfig::Inverted(inverted_config);
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum LexicalIndexConfig {
    /// Inverted index configuration
    Inverted(InvertedIndexConfig),
}

impl Default for LexicalIndexConfig {
    fn default() -> Self {
        LexicalIndexConfig::Inverted(InvertedIndexConfig::default())
    }
}

impl LexicalIndexConfig {
    /// Create a new builder for LexicalIndexConfig.
    ///
    /// This provides a fluent API for constructing configuration,
    /// consistent with `VectorIndexConfig::builder()`.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use laurus::lexical::store::config::LexicalIndexConfig;
    /// use laurus::analysis::analyzer::standard::StandardAnalyzer;
    /// use std::sync::Arc;
    ///
    /// let config = LexicalIndexConfig::builder()
    ///     .analyzer(Arc::new(StandardAnalyzer::default()))
    ///     .max_buffered_docs(50_000)
    ///     .build();
    /// ```
    pub fn builder() -> LexicalIndexConfigBuilder {
        LexicalIndexConfigBuilder::new()
    }

    /// Get a human-readable name for the index type.
    pub fn index_type_name(&self) -> &str {
        match self {
            LexicalIndexConfig::Inverted(_) => "Inverted",
            // Future index types:
            // LexicalIndexConfig::ColumnStore(_) => "ColumnStore",
            // LexicalIndexConfig::LSMTree(_) => "LSMTree",
        }
    }

    /// Get the analyzer from the configuration.
    ///
    /// Returns the analyzer used for text tokenization.
    pub fn analyzer(&self) -> &Arc<dyn Analyzer> {
        match self {
            LexicalIndexConfig::Inverted(config) => &config.analyzer,
        }
    }
}

/// Builder for LexicalIndexConfig.
///
/// Provides a fluent API for constructing LexicalIndexConfig,
/// consistent with `VectorIndexConfigBuilder`.
///
/// # Example
///
/// ```no_run
/// use laurus::lexical::store::config::LexicalIndexConfig;
/// use laurus::analysis::analyzer::standard::StandardAnalyzer;
/// use laurus::analysis::analyzer::per_field::PerFieldAnalyzer;
/// use std::sync::Arc;
///
/// // Simple usage with defaults
/// let config = LexicalIndexConfig::builder().build();
///
/// // With custom analyzer
/// let analyzer = Arc::new(StandardAnalyzer::default());
/// let config = LexicalIndexConfig::builder()
///     .analyzer(analyzer)
///     .build();
///
/// // With per-field analyzer (similar to VectorStore's PerFieldEmbedder)
/// let default_analyzer = Arc::new(StandardAnalyzer::default());
/// let per_field = PerFieldAnalyzer::new(default_analyzer);
/// let config = LexicalIndexConfig::builder()
///     .analyzer(Arc::new(per_field))
///     .max_buffered_docs(50_000)
///     .build();
/// ```
pub struct LexicalIndexConfigBuilder {
    analyzer: Option<Arc<dyn Analyzer>>,
    max_buffered_docs: Option<usize>,
    max_buffer_memory: Option<usize>,
    store_term_vectors: Option<bool>,
    store_doc_values: Option<bool>,
    merge_factor: Option<u32>,
    max_segments: Option<u32>,
    max_merged_segment_bytes: Option<u64>,
    default_fields: Vec<String>,
    fields: HashMap<String, FieldOption>,
    max_filter_cache_memory: Option<usize>,
    parsed_query_cache_capacity: Option<usize>,
    enable_posting_cache: Option<bool>,
    max_cache_memory: Option<usize>,
}

use crate::lexical::core::field::FieldOption;

impl Default for LexicalIndexConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl LexicalIndexConfigBuilder {
    /// Create a new builder.
    pub fn new() -> Self {
        Self {
            analyzer: None,
            max_buffered_docs: None,
            max_buffer_memory: None,
            store_term_vectors: None,
            store_doc_values: None,
            merge_factor: None,
            max_segments: None,
            max_merged_segment_bytes: None,
            default_fields: Vec::new(),
            fields: HashMap::new(),
            max_filter_cache_memory: None,
            parsed_query_cache_capacity: None,
            enable_posting_cache: None,
            max_cache_memory: None,
        }
    }

    /// Set the analyzer for text fields.
    ///
    /// Use `PerFieldAnalyzer` for field-specific analyzers.
    /// This is analogous to `VectorIndexConfigBuilder::embedder()`.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use laurus::lexical::store::config::LexicalIndexConfig;
    /// use laurus::analysis::analyzer::standard::StandardAnalyzer;
    /// use laurus::analysis::analyzer::per_field::PerFieldAnalyzer;
    /// use std::sync::Arc;
    ///
    /// // With a single analyzer
    /// let config = LexicalIndexConfig::builder()
    ///     .analyzer(Arc::new(StandardAnalyzer::default()))
    ///     .build();
    ///
    /// // With per-field analyzers
    /// let default_analyzer = Arc::new(StandardAnalyzer::default());
    /// let per_field = PerFieldAnalyzer::new(default_analyzer);
    /// let config = LexicalIndexConfig::builder()
    ///     .analyzer(Arc::new(per_field))
    ///     .build();
    /// ```
    pub fn analyzer(mut self, analyzer: Arc<dyn Analyzer>) -> Self {
        self.analyzer = Some(analyzer);
        self
    }

    /// Set how many documents the writer buffers before flushing them to a
    /// new, uncommitted segment (Issue #1200).
    ///
    /// Lower values bound ingestion memory more tightly but publish more
    /// segments per commit. See [`InvertedIndexConfig::max_buffered_docs`].
    /// Default: 10,000
    pub fn max_buffered_docs(mut self, max_docs: usize) -> Self {
        self.max_buffered_docs = Some(max_docs);
        self
    }

    /// Set the estimated memory, in bytes, the writer buffers before
    /// flushing to a new, uncommitted segment (Issue #1200).
    ///
    /// Whichever of this and [`Self::max_buffered_docs`] is reached first
    /// triggers the flush. See [`InvertedIndexConfig::max_buffer_memory`].
    /// Default: 64 MiB (67,108,864 bytes)
    pub fn max_buffer_memory(mut self, bytes: usize) -> Self {
        self.max_buffer_memory = Some(bytes);
        self
    }

    /// Enable or disable the index-wide default for term position storage.
    ///
    /// Positions are what phrase and span queries read; a `Text` field
    /// with an explicit `term_vectors` option overrides this default
    /// (Issue #1083). See [`InvertedIndexConfig::store_term_vectors`].
    /// Default: true
    pub fn store_term_vectors(mut self, store: bool) -> Self {
        self.store_term_vectors = Some(store);
        self
    }

    /// Enable or disable the index-wide default for writing a field's
    /// value into DocValues (Issue #1047).
    ///
    /// A field's own `doc_values` option (present on every field option
    /// except `BytesOption`) overrides this default. See
    /// [`InvertedIndexConfig::store_doc_values`].
    /// Default: true
    pub fn store_doc_values(mut self, store: bool) -> Self {
        self.store_doc_values = Some(store);
        self
    }

    /// Set the merge factor for segment merging.
    ///
    /// Controls how many segments are merged at once, and how many one
    /// commit's auto-merge removes at most (`merge_factor - 1`). Higher
    /// values reduce the number of merge operations but create larger
    /// temporary segments. See [`InvertedIndexConfig::merge_factor`].
    /// Default: 10
    pub fn merge_factor(mut self, factor: u32) -> Self {
        self.merge_factor = Some(factor);
        self
    }

    /// Set the maximum number of segments before merging.
    ///
    /// When the number of segments exceeds this threshold, auto-merge
    /// consolidates segments of similar size after the commit. The count
    /// can stay above it while small segments wait for partners of similar
    /// size. See [`InvertedIndexConfig::max_segments`].
    /// Default: 100
    pub fn max_segments(mut self, max: u32) -> Self {
        self.max_segments = Some(max);
        self
    }

    /// Set the upper bound, in bytes, on the estimated on-disk size of a
    /// segment auto-merge is willing to produce (Issue #1394).
    ///
    /// A segment at or over this cap is excluded from every future
    /// auto-merge, so the segment count can stabilize above `max_segments`.
    /// See [`InvertedIndexConfig::max_merged_segment_bytes`].
    /// Default: `u64::MAX` (no cap)
    pub fn max_merged_segment_bytes(mut self, bytes: u64) -> Self {
        self.max_merged_segment_bytes = Some(bytes);
        self
    }

    /// Add a default field to search when no field is specified.
    pub fn default_field(mut self, field: impl Into<String>) -> Self {
        let field = field.into();
        if !self.default_fields.contains(&field) {
            self.default_fields.push(field);
        }
        self
    }

    /// Set the default fields to search when no field is specified.
    ///
    /// This replaces any previously set default fields.
    pub fn default_fields(mut self, fields: Vec<String>) -> Self {
        self.default_fields = fields;
        self
    }

    /// Set field-specific configurations.
    pub fn fields(mut self, fields: HashMap<String, FieldOption>) -> Self {
        self.fields = fields;
        self
    }

    /// Set the budget of the snapshot-scoped query / filter result cache
    /// (Issue #578), in bytes.
    ///
    /// Repeated filter clauses are memoised as document-id sets and reused
    /// within a reader snapshot. The budget bounds the heap they take (Issue
    /// #2101). `0` disables the cache. See
    /// [`InvertedIndexConfig::max_filter_cache_memory`].
    /// Default: 128 MiB (134,217,728 bytes)
    pub fn max_filter_cache_memory(mut self, bytes: usize) -> Self {
        self.max_filter_cache_memory = Some(bytes);
        self
    }

    /// Set the maximum number of entries in the snapshot-scoped parsed-DSL
    /// query cache (Issue #590).
    ///
    /// A repeated DSL query string is parsed once per searcher snapshot and
    /// reused. `0` disables the cache.
    /// Default: 1024
    pub fn parsed_query_cache_capacity(mut self, capacity: usize) -> Self {
        self.parsed_query_cache_capacity = Some(capacity);
        self
    }

    /// Enable or disable the per-segment cache of posting lists (Issue
    /// #612).
    ///
    /// A repeated term lookup within a reader snapshot reuses the list and
    /// the blocks earlier searches decoded (Issue #589). See
    /// [`InvertedIndexConfig::enable_posting_cache`].
    /// Default: true
    pub fn enable_posting_cache(mut self, enable: bool) -> Self {
        self.enable_posting_cache = Some(enable);
        self
    }

    /// Set the cache budget of query readers, in bytes (Issue #1200).
    ///
    /// It bounds the heap of the term-info cache and of the posting caches of
    /// all the segments together (Issue #2105). See
    /// [`InvertedIndexConfig::max_cache_memory`].
    /// Default: 512 MiB (536,870,912 bytes)
    pub fn max_cache_memory(mut self, bytes: usize) -> Self {
        self.max_cache_memory = Some(bytes);
        self
    }

    /// Add a field-specific configuration.
    pub fn add_field(mut self, name: impl Into<String>, option: FieldOption) -> Self {
        self.fields.insert(name.into(), option);
        self
    }

    /// Build the configuration.
    ///
    /// Returns `LexicalIndexConfig::Inverted` with the configured settings.
    /// Any unset values will use defaults.
    pub fn build(self) -> LexicalIndexConfig {
        let mut config = InvertedIndexConfig::default();

        if let Some(analyzer) = self.analyzer {
            config.analyzer = analyzer;
        }
        if let Some(max_docs) = self.max_buffered_docs {
            config.max_buffered_docs = max_docs;
        }
        if let Some(bytes) = self.max_buffer_memory {
            config.max_buffer_memory = bytes;
        }
        if let Some(store) = self.store_term_vectors {
            config.store_term_vectors = store;
        }
        if let Some(store) = self.store_doc_values {
            config.store_doc_values = store;
        }
        if let Some(factor) = self.merge_factor {
            config.merge_factor = factor;
        }
        if let Some(max) = self.max_segments {
            config.max_segments = max;
        }
        if let Some(bytes) = self.max_merged_segment_bytes {
            config.max_merged_segment_bytes = bytes;
        }
        if !self.default_fields.is_empty() {
            config.default_fields = self.default_fields;
        }
        if !self.fields.is_empty() {
            config.fields = self.fields;
        }
        if let Some(bytes) = self.max_filter_cache_memory {
            config.max_filter_cache_memory = bytes;
        }
        if let Some(capacity) = self.parsed_query_cache_capacity {
            config.parsed_query_cache_capacity = capacity;
        }
        if let Some(enable) = self.enable_posting_cache {
            config.enable_posting_cache = enable;
        }
        if let Some(bytes) = self.max_cache_memory {
            config.max_cache_memory = bytes;
        }

        LexicalIndexConfig::Inverted(config)
    }
}
