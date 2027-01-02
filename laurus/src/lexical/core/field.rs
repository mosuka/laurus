//! Field value types and field options for documents.
//!
//! This module defines:
//! - [`Field`] - A struct combining a value and its indexing options
//! - [`FieldValue`] - The value stored in a field (Text, Integer, etc.)
//!   **Note:** This is now an alias for [`crate::data::DataValue`].
//! - [`FieldOption`] - Type-specific indexing options (TextOption, VectorOption, etc.)
//!
//! # Field Structure
//!
//! Each field consists of:
//! - **value**: The actual data (FieldValue)
//! - **option**: How the field should be indexed (FieldOption)
//!
//! # Supported Types
//!
//! - **Text** - String data for full-text search
//! - **Bytes** - Raw byte data or vectors
//! - **DateTime** - UTC timestamps with timezone
//! - **Geo** - Geographic coordinates (latitude/longitude)
//! - **Null** - Explicit null values
//!
//! # Type Conversion
//!
//! The `FieldValue` enum provides conversion methods for extracting typed values:
//!
//! ```
//! use laurus::lexical::core::field::FieldValue;
//!
//! let text_value = FieldValue::Text("hello".to_string());
//! assert_eq!(text_value.as_text(), Some("hello"));
//!
//! let int_value = FieldValue::Int64(42);
//! assert_eq!(int_value.as_integer(), Some(42));
//!
//! let bool_value = FieldValue::Bool(true);
//! assert_eq!(bool_value.as_boolean(), Some(true));
//! ```
//!
//! // Type inference is not supported on DataValue alias.
//! let text = FieldValue::Text("true".to_string());
//! assert_eq!(text.as_boolean(), None);

use rkyv::{Archive, Deserialize as RkyvDeserialize, Serialize as RkyvSerialize};
use serde::{Deserialize, Serialize};

/// Helper for archiving DateTime as micros timestamp (i64)
pub struct MicroSeconds;

impl rkyv::with::ArchiveWith<chrono::DateTime<chrono::Utc>> for MicroSeconds {
    type Archived = rkyv::Archived<i64>;
    type Resolver = ();

    fn resolve_with(
        field: &chrono::DateTime<chrono::Utc>,
        _: (),
        out: rkyv::Place<Self::Archived>,
    ) {
        let ts = field.timestamp_micros();
        // unsafe block not strictly needed if we don't call unsafe fns, but resolve might be unsafe?
        // In 0.8 traits resolve is safe? No ArchiveWith::resolve_with might not be unsafe?
        // Actually ArchiveWith::resolve_with is NOT unsafe in 0.8? Check docs or assume consistent with signature.
        // Wait, standard trait is: fn resolve_with(field: &F, resolver: <Self as ArchiveWith<F>>::Resolver, out: Place<<Self as ArchiveWith<F>>::Archived>)
        // It is not unsafe.
        ts.resolve((), out);
    }
}

impl<S: rkyv::rancor::Fallible + ?Sized> rkyv::with::SerializeWith<chrono::DateTime<chrono::Utc>, S>
    for MicroSeconds
{
    fn serialize_with(
        field: &chrono::DateTime<chrono::Utc>,
        serializer: &mut S,
    ) -> Result<Self::Resolver, S::Error> {
        RkyvSerialize::serialize(&field.timestamp_micros(), serializer)
    }
}

impl<D: rkyv::rancor::Fallible + ?Sized>
    rkyv::with::DeserializeWith<rkyv::Archived<i64>, chrono::DateTime<chrono::Utc>, D>
    for MicroSeconds
{
    fn deserialize_with(
        archived: &rkyv::Archived<i64>,
        _deserializer: &mut D,
    ) -> Result<chrono::DateTime<chrono::Utc>, D::Error> {
        use chrono::TimeZone;
        let ts: i64 = (*archived).into();
        Ok(chrono::Utc.timestamp_micros(ts).single().unwrap())
    }
}

/// A field combines a value with indexing options.
///
/// This struct represents a complete field in a document, containing both
/// the data (value) and metadata about how it should be indexed (option).
///
/// # Examples
///
/// ```
/// use laurus::lexical::core::field::{Field, FieldValue, FieldOption, TextOption};
///
/// // Create a text field with custom options
/// let field = Field {
///     value: FieldValue::Text("Rust Programming".to_string()),
///     option: FieldOption::Text(TextOption {
///         indexed: true,
///         stored: true,
///         ..Default::default()
///     }),
/// };
/// ```
#[derive(
    Debug, Clone, PartialEq, Serialize, Deserialize, Archive, RkyvSerialize, RkyvDeserialize,
)]
pub struct Field {
    /// The field value.
    pub value: FieldValue,

    /// The field indexing options.
    pub option: FieldOption,
}

impl Field {
    /// Create a new field with a value and option.
    pub fn new(value: FieldValue, option: FieldOption) -> Self {
        Self { value, option }
    }

    /// Create a field with the option inferred from the value type.
    pub fn with_default_option(value: FieldValue) -> Self {
        let option = FieldOption::from_field_value(&value);
        Self { value, option }
    }
}

/// Numeric type classification for numeric range queries.
///
/// This enum is used internally to distinguish between integer and
/// floating-point numeric types when performing range queries.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Serialize,
    Deserialize,
    Archive,
    RkyvSerialize,
    RkyvDeserialize,
)]

pub enum NumericType {
    /// Integer type (i64).
    Integer,
    /// Float type (f64).
    Float,
}

/// Alias to the unified [`crate::data::DataValue`].
///
/// For backward compatibility, `FieldValue` is preserved as an alias.
pub type FieldValue = crate::data::DataValue;

fn default_true() -> bool {
    true
}

/// Positions inserted between the elements of a multi-valued Text field
/// (Issue #1175), matching Lucene's and Elasticsearch's default.
///
/// Large enough that no realistic phrase or span query spans two elements:
/// crossing the boundary needs a slop of at least this many positions.
pub const DEFAULT_POSITION_INCREMENT_GAP: u32 = 100;

fn default_position_increment_gap() -> u32 {
    DEFAULT_POSITION_INCREMENT_GAP
}

// FieldValue (alias to DataValue) methods moved to src/data.rs

// ============================================================================
// Field Options - Configuration for indexing and storage
// ============================================================================

/// Options for Text fields (used by Lexical indexing).
///
/// Controls how text fields are analyzed, indexed, and stored.
///
/// An unknown key is an error (Issue #1700).
#[derive(
    Debug, Clone, PartialEq, Serialize, Deserialize, Archive, RkyvSerialize, RkyvDeserialize,
)]
#[serde(deny_unknown_fields)]
pub struct TextOption {
    /// Whether to index this field for search.
    #[serde(default = "default_true")]
    pub indexed: bool,

    /// Whether to store the original field value.
    #[serde(default = "default_true")]
    pub stored: bool,

    /// Whether this field accepts multiple values per document
    /// (Issue #1175).
    ///
    /// When `true`, the field accepts [`DataValue::TextArray`] (a single
    /// `Text` is auto-wrapped into a one-element array). Every element is
    /// analyzed on its own and its tokens are appended to one position
    /// sequence, separated by [`Self::position_increment_gap`] positions,
    /// so a term query matches if **any** element contains the term while
    /// a phrase query cannot span two elements. Repeated terms across
    /// elements raise the term frequency, not the hit count.
    ///
    /// When `false` (the default), a `TextArray` value is rejected at
    /// ingestion instead of being silently truncated.
    ///
    /// [`DataValue::TextArray`]: crate::data::DataValue::TextArray
    #[serde(default)]
    pub multi_valued: bool,

    /// Positions skipped between the elements of a multi-valued Text field
    /// (Issue #1175); Lucene's `positionIncrementGap`. Ignored unless
    /// [`Self::multi_valued`] is `true`.
    ///
    /// Element `n + 1`'s first token is placed this many positions past
    /// element `n`'s last token, so a phrase query needs a slop of at
    /// least this value to match across the boundary. The default
    /// ([`DEFAULT_POSITION_INCREMENT_GAP`], 100) is larger than any
    /// realistic slop.
    ///
    /// `0` means the elements are numbered contiguously, as if they had
    /// been concatenated — phrases then match across element boundaries.
    #[serde(default = "default_position_increment_gap")]
    pub position_increment_gap: u32,

    /// Whether to store term positions for this field ("term vectors").
    ///
    /// Positions are what phrase (`PhraseQuery` of two or more terms) and
    /// span (`SpanNearQuery` and friends) queries read; without them those
    /// queries cannot match this field, and
    /// [`Engine::search`](crate::engine::Engine::search) rejects them with
    /// a query error. Nothing else uses them — a one-term phrase (including
    /// a quoted DSL value that analyzes to one token) matches from the
    /// posting list, BM25 scores from the posting list's own frequency
    /// section, and highlighting reads the tokens [`Self::highlight_offsets`]
    /// stores, or re-tokenizes the stored text. Costs a small per-posting
    /// section on disk.
    #[serde(default = "default_true")]
    pub term_vectors: bool,

    /// Whether this field's value is also copied into DocValues, the
    /// column-oriented store `SortField::Field`, faceting, and
    /// aggregations read from (Issue #1047).
    ///
    /// Effective rule: a DocValues column is written only when `stored
    /// && doc_values` are both `true`. `doc_values: true` with `stored:
    /// false` is silently ignored (no error) rather than rejected, the
    /// same precedent as an `indexed: false` + `term_vectors: true`
    /// combination. Turning this off for a large field that is never
    /// sorted or faceted on shrinks the segment at the cost of losing
    /// that field from sort/facet/aggregation until the field is
    /// rebuilt or the segment merges.
    #[serde(default = "default_true")]
    pub doc_values: bool,

    /// Whether this field's tokens are stored for highlighting (Issue #596).
    ///
    /// With `true`, the writer keeps each document's tokens for this field
    /// (their terms, position increments and byte offsets in the stored
    /// text) in a segment part of their own, and
    /// [`Engine::search`](crate::engine::Engine::search) highlights the
    /// field from them, instead of running the field's analyzer over the
    /// stored text of every hit again. The highlights are the same either
    /// way.
    ///
    /// Takes effect only when `indexed` and `stored` are both `true`, and
    /// is ignored otherwise, as `doc_values` is without `stored`. Off by
    /// default: the tokens take segment space in proportion to the field's
    /// text. Turning it on rebuilds the field from its stored values.
    #[serde(default)]
    pub highlight_offsets: bool,

    /// Whether this field records how its terms are read (Issue #2019),
    /// for spell correction to suggest the terms that read as a word does.
    ///
    /// With `true`, the writer counts, for each term of the field, how
    /// many times its tokens were read each way, as the analyzer gave
    /// their reading (the token attribute
    /// [`READING_ATTRIBUTE`](crate::analysis::token::READING_ATTRIBUTE),
    /// which a Lindera tokenizer gives with its `reading` setting), and
    /// keeps the counts in a segment part of their own. A merge adds up the
    /// counts of its segments, those of deleted documents included, so the
    /// counts are what the field was given rather than what it holds now;
    /// rebuilding the field counts its stored values again.
    ///
    /// Takes effect only when `indexed` is `true`. Off by default. Turning
    /// it on rebuilds the field from its stored values.
    #[serde(default)]
    pub readings: bool,

    /// Analyzer reference for this field. Either a bare name
    /// (e.g. `"standard"`, `"english"`) or a parameterized built-in
    /// preset (e.g. `{"language": "japanese", "dict": "/path/to/ipadic"}`).
    /// When `None`, the engine's default analyzer is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[rkyv(with = rkyv::with::Skip)]
    pub analyzer: Option<crate::engine::schema::analyzer::AnalyzerSpec>,
}

impl TextOption {
    /// Sets whether the field should be indexed (i.e., searchable).
    ///
    /// # Arguments
    ///
    /// * `indexed` - `true` to make the field searchable, `false` otherwise.
    ///
    /// # Returns
    ///
    /// The modified `TextOption` for method chaining.
    pub fn indexed(mut self, indexed: bool) -> Self {
        self.indexed = indexed;
        self
    }

    /// Sets whether the field value should be stored in the index for retrieval.
    ///
    /// # Arguments
    ///
    /// * `stored` - `true` to store the original field value, `false` otherwise.
    ///
    /// # Returns
    ///
    /// The modified `TextOption` for method chaining.
    pub fn stored(mut self, stored: bool) -> Self {
        self.stored = stored;
        self
    }

    /// Sets whether term positions ("term vectors") are stored for this
    /// field.
    ///
    /// Term positions are required by phrase (`PhraseQuery`) and span
    /// (`SpanNearQuery` and friends) queries over this field; with
    /// `false`, those queries return no matches for it. Every other query
    /// type, BM25 scoring, and highlighting are unaffected.
    ///
    /// # Arguments
    ///
    /// * `term_vectors` - `true` to store term vectors, `false` otherwise.
    ///
    /// # Returns
    ///
    /// The modified `TextOption` for method chaining.
    pub fn term_vectors(mut self, term_vectors: bool) -> Self {
        self.term_vectors = term_vectors;
        self
    }

    /// Sets whether this field's value is also copied into DocValues.
    ///
    /// Takes effect only when `stored` is also `true` (Issue #1047); see
    /// the field's doc comment for the full effective rule.
    ///
    /// # Arguments
    ///
    /// * `doc_values` - `true` to write a DocValues column, `false` otherwise.
    ///
    /// # Returns
    ///
    /// The modified `TextOption` for method chaining.
    pub fn doc_values(mut self, doc_values: bool) -> Self {
        self.doc_values = doc_values;
        self
    }

    /// Sets whether this field's tokens are stored for highlighting
    /// (Issue #596).
    ///
    /// Takes effect only when `indexed` and `stored` are also `true`; see
    /// the field's doc comment.
    ///
    /// # Arguments
    ///
    /// * `highlight_offsets` - `true` to store the tokens, `false` to
    ///   re-tokenize the stored text when highlighting.
    ///
    /// # Returns
    ///
    /// The modified `TextOption` for method chaining.
    pub fn highlight_offsets(mut self, highlight_offsets: bool) -> Self {
        self.highlight_offsets = highlight_offsets;
        self
    }

    /// Sets whether this field records how its terms are read
    /// ([`Self::readings`], Issue #2019).
    ///
    /// # Arguments
    ///
    /// * `readings` - `true` to count each term's readings, as the
    ///   analyzer gives them.
    ///
    /// # Returns
    ///
    /// The modified `TextOption` for method chaining.
    pub fn readings(mut self, readings: bool) -> Self {
        self.readings = readings;
        self
    }

    /// Sets the analyzer for this field.
    ///
    /// Accepts either a bare name (`&str` / `String`) for analyzers that
    /// require no parameters (`"standard"`, `"keyword"`, `"english"`,
    /// `"simple"`, `"noop"`, or any user-defined analyzer registered in
    /// `Schema::analyzers`) or a [`BuiltinAnalyzerSpec`] for parameterized
    /// presets (currently only Japanese, which requires a Lindera
    /// dictionary path).
    ///
    /// # Arguments
    ///
    /// * `spec` - The analyzer reference.
    ///
    /// # Returns
    ///
    /// The modified `TextOption` for method chaining.
    ///
    /// [`BuiltinAnalyzerSpec`]: crate::engine::schema::analyzer::BuiltinAnalyzerSpec
    pub fn analyzer(
        mut self,
        spec: impl Into<crate::engine::schema::analyzer::AnalyzerSpec>,
    ) -> Self {
        self.analyzer = Some(spec.into());
        self
    }

    /// Set whether the field accepts multiple values per document
    /// (Issue #1175).
    ///
    /// # Arguments
    ///
    /// * `multi_valued` - Whether arrays of strings are accepted.
    ///
    /// # Returns
    ///
    /// The modified `TextOption` for method chaining.
    pub fn multi_valued(mut self, multi_valued: bool) -> Self {
        self.multi_valued = multi_valued;
        self
    }

    /// Set the positions skipped between the elements of a multi-valued
    /// field (Issue #1175).
    ///
    /// Takes effect only when [`Self::multi_valued`] is `true`.
    ///
    /// # Arguments
    ///
    /// * `gap` - Positions between elements; `0` numbers them contiguously.
    ///
    /// # Returns
    ///
    /// The modified `TextOption` for method chaining.
    pub fn position_increment_gap(mut self, gap: u32) -> Self {
        self.position_increment_gap = gap;
        self
    }
}

impl Default for TextOption {
    fn default() -> Self {
        Self {
            indexed: true,
            stored: true,
            multi_valued: false,
            position_increment_gap: DEFAULT_POSITION_INCREMENT_GAP,
            term_vectors: true,
            doc_values: true,
            highlight_offsets: false,
            readings: false,
            analyzer: None,
        }
    }
}

/// Option for Bytes field.
///
/// Has no `doc_values` flag, unlike the other six field options: a
/// `Bytes` (or `Vector`) value is never written to DocValues regardless
/// of any flag (`is_doc_values_candidate` excludes both types
/// unconditionally, Issue #1052/#1053), so a `doc_values` field here
/// would always be a dead setting.
///
/// An unknown key is an error (Issue #1700).
#[derive(
    Debug, Clone, PartialEq, Serialize, Deserialize, Archive, RkyvSerialize, RkyvDeserialize,
)]
#[serde(deny_unknown_fields)]
pub struct BytesOption {
    /// If true, the value is stored.
    #[serde(default = "default_true")]
    pub stored: bool,

    /// Whether this field accepts multiple values per document
    /// (Issue #1176).
    ///
    /// When `true`, the field accepts
    /// [`DataValue::BytesArray`](crate::data::DataValue::BytesArray) (a single
    /// `Bytes` is auto-wrapped into a one-element array), each element
    /// carrying its own optional MIME type just like the scalar variant.
    /// `Bytes` fields are never indexed, so unlike the other multi-valued
    /// types this has no BKD/term-posting "any match" query semantics — it
    /// only governs the stored shape and ingestion arity.
    ///
    /// When `false` (the default), a `BytesArray` value is rejected at
    /// ingestion instead of being silently truncated.
    #[serde(default)]
    pub multi_valued: bool,
}

impl BytesOption {
    /// Set whether the field is stored.
    pub fn stored(mut self, stored: bool) -> Self {
        self.stored = stored;
        self
    }

    /// Set whether this field accepts multiple values per document.
    pub fn multi_valued(mut self, multi_valued: bool) -> Self {
        self.multi_valued = multi_valued;
        self
    }
}

impl Default for BytesOption {
    fn default() -> Self {
        Self {
            stored: true,
            multi_valued: false,
        }
    }
}

impl BytesOption {
    /// Create a new bytes option.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Options for Integer fields.
///
/// An unknown key is an error (Issue #1700).
#[derive(
    Debug, Clone, PartialEq, Serialize, Deserialize, Archive, RkyvSerialize, RkyvDeserialize,
)]
#[serde(deny_unknown_fields)]
pub struct IntegerOption {
    /// Whether to index this field for range queries.
    #[serde(default = "default_true")]
    pub indexed: bool,

    /// Whether to store the original value.
    #[serde(default = "default_true")]
    pub stored: bool,

    /// Whether this field can hold multiple values per document.
    ///
    /// When `true`, the field accepts [`DataValue::Int64Array`](crate::data::DataValue::Int64Array)
    /// (and auto-wraps single integers) and range queries match a document
    /// if **any** value satisfies the predicate (Lucene-style "any match"
    /// with constant scoring). Defaults to `false`.
    #[serde(default)]
    pub multi_valued: bool,

    /// Whether this field's value is also copied into DocValues, the
    /// column-oriented store `SortField::Field`, faceting, and
    /// aggregations read from (Issue #1047).
    ///
    /// Effective rule: a DocValues column is written only when `stored
    /// && doc_values` are both `true`; `doc_values: true` with `stored:
    /// false` is silently ignored (no error).
    #[serde(default = "default_true")]
    pub doc_values: bool,
}

impl IntegerOption {
    /// Set whether the field is indexed.
    pub fn indexed(mut self, indexed: bool) -> Self {
        self.indexed = indexed;
        self
    }

    /// Set whether the field is stored.
    pub fn stored(mut self, stored: bool) -> Self {
        self.stored = stored;
        self
    }

    /// Set whether this field's value is also copied into DocValues.
    ///
    /// Takes effect only when `stored` is also `true` (Issue #1047).
    pub fn doc_values(mut self, doc_values: bool) -> Self {
        self.doc_values = doc_values;
        self
    }
}

impl Default for IntegerOption {
    fn default() -> Self {
        Self {
            indexed: true,
            stored: true,
            multi_valued: false,
            doc_values: true,
        }
    }
}

/// Options for Float fields.
///
/// An unknown key is an error (Issue #1700).
#[derive(
    Debug, Clone, PartialEq, Serialize, Deserialize, Archive, RkyvSerialize, RkyvDeserialize,
)]
#[serde(deny_unknown_fields)]
pub struct FloatOption {
    /// Whether to index this field for range queries.
    #[serde(default = "default_true")]
    pub indexed: bool,

    /// Whether to store the original value.
    #[serde(default = "default_true")]
    pub stored: bool,

    /// Whether this field can hold multiple values per document.
    ///
    /// When `true`, the field accepts [`DataValue::Float64Array`](crate::data::DataValue::Float64Array)
    /// (and auto-wraps single floats) and range queries match a document
    /// if **any** value satisfies the predicate (Lucene-style "any match"
    /// with constant scoring). Defaults to `false`.
    #[serde(default)]
    pub multi_valued: bool,

    /// Whether this field's value is also copied into DocValues, the
    /// column-oriented store `SortField::Field`, faceting, and
    /// aggregations read from (Issue #1047).
    ///
    /// Effective rule: a DocValues column is written only when `stored
    /// && doc_values` are both `true`; `doc_values: true` with `stored:
    /// false` is silently ignored (no error).
    #[serde(default = "default_true")]
    pub doc_values: bool,
}

impl FloatOption {
    /// Set whether the field is indexed.
    pub fn indexed(mut self, indexed: bool) -> Self {
        self.indexed = indexed;
        self
    }

    /// Set whether the field is stored.
    pub fn stored(mut self, stored: bool) -> Self {
        self.stored = stored;
        self
    }

    /// Set whether this field's value is also copied into DocValues.
    ///
    /// Takes effect only when `stored` is also `true` (Issue #1047).
    pub fn doc_values(mut self, doc_values: bool) -> Self {
        self.doc_values = doc_values;
        self
    }
}

impl Default for FloatOption {
    fn default() -> Self {
        Self {
            indexed: true,
            stored: true,
            multi_valued: false,
            doc_values: true,
        }
    }
}

/// Options for Boolean fields.
///
/// An unknown key is an error (Issue #1700).
#[derive(
    Debug, Clone, PartialEq, Serialize, Deserialize, Archive, RkyvSerialize, RkyvDeserialize,
)]
#[serde(deny_unknown_fields)]
pub struct BooleanOption {
    /// Whether to index this field.
    #[serde(default = "default_true")]
    pub indexed: bool,

    /// Whether to store the original value.
    #[serde(default = "default_true")]
    pub stored: bool,

    /// Whether this field accepts multiple values per document
    /// (Issue #1180).
    ///
    /// When `true`, the field accepts
    /// [`DataValue::BoolArray`](crate::data::DataValue::BoolArray) (a single
    /// `Bool` is auto-wrapped into a one-element array). Every element is
    /// indexed as its own `"true"` / `"false"` term posting — Boolean fields
    /// have no BKD points — so a term query such as `flags:true` matches a
    /// document if **any** element equals the queried value. Repeated
    /// elements raise the term frequency, not the hit count (Lucene
    /// multi-valued parity).
    ///
    /// When `false` (the default), a `BoolArray` value is rejected at
    /// ingestion instead of being silently truncated.
    #[serde(default)]
    pub multi_valued: bool,

    /// Whether this field's value is also copied into DocValues, the
    /// column-oriented store `SortField::Field`, faceting, and
    /// aggregations read from (Issue #1047).
    ///
    /// Effective rule: a DocValues column is written only when `stored
    /// && doc_values` are both `true`; `doc_values: true` with `stored:
    /// false` is silently ignored (no error).
    #[serde(default = "default_true")]
    pub doc_values: bool,
}

impl BooleanOption {
    /// Set whether the field is indexed.
    pub fn indexed(mut self, indexed: bool) -> Self {
        self.indexed = indexed;
        self
    }

    /// Set whether the field is stored.
    pub fn stored(mut self, stored: bool) -> Self {
        self.stored = stored;
        self
    }

    /// Set whether this field's value is also copied into DocValues.
    ///
    /// Takes effect only when `stored` is also `true` (Issue #1047).
    pub fn doc_values(mut self, doc_values: bool) -> Self {
        self.doc_values = doc_values;
        self
    }
}

impl Default for BooleanOption {
    fn default() -> Self {
        Self {
            indexed: true,
            stored: true,
            multi_valued: false,
            doc_values: true,
        }
    }
}

/// Options for DateTime fields.
///
/// An unknown key is an error (Issue #1700).
#[derive(
    Debug, Clone, PartialEq, Serialize, Deserialize, Archive, RkyvSerialize, RkyvDeserialize,
)]
#[serde(deny_unknown_fields)]
pub struct DateTimeOption {
    /// Whether to index this field for range queries.
    #[serde(default = "default_true")]
    pub indexed: bool,

    /// Whether to store the original value.
    #[serde(default = "default_true")]
    pub stored: bool,

    /// Whether this field can hold multiple instants per document (Issue #1184).
    ///
    /// When `true`, the field accepts [`DataValue::DateTimeArray`](crate::data::DataValue::DateTimeArray)
    /// (and auto-wraps a single datetime) and range queries match a
    /// document if **any** instant satisfies the predicate. Defaults to
    /// `false`.
    #[serde(default)]
    pub multi_valued: bool,

    /// Whether this field's value is also copied into DocValues, the
    /// column-oriented store `SortField::Field`, faceting, and
    /// aggregations read from (Issue #1047).
    ///
    /// Effective rule: a DocValues column is written only when `stored
    /// && doc_values` are both `true`; `doc_values: true` with `stored:
    /// false` is silently ignored (no error).
    #[serde(default = "default_true")]
    pub doc_values: bool,
}

impl DateTimeOption {
    /// Set whether the field is indexed.
    pub fn indexed(mut self, indexed: bool) -> Self {
        self.indexed = indexed;
        self
    }

    /// Set whether the field is stored.
    pub fn stored(mut self, stored: bool) -> Self {
        self.stored = stored;
        self
    }

    /// Set whether this field's value is also copied into DocValues.
    ///
    /// Takes effect only when `stored` is also `true` (Issue #1047).
    pub fn doc_values(mut self, doc_values: bool) -> Self {
        self.doc_values = doc_values;
        self
    }
}

impl Default for DateTimeOption {
    fn default() -> Self {
        Self {
            indexed: true,
            stored: true,
            multi_valued: false,
            doc_values: true,
        }
    }
}

/// Options for Geo (geographic point) fields.
///
/// An unknown key is an error (Issue #1700).
#[derive(
    Debug, Clone, PartialEq, Serialize, Deserialize, Archive, RkyvSerialize, RkyvDeserialize,
)]
#[serde(deny_unknown_fields)]
pub struct GeoOption {
    /// Whether to index this field for geo queries.
    #[serde(default = "default_true")]
    pub indexed: bool,

    /// Whether to store the original value.
    #[serde(default = "default_true")]
    pub stored: bool,

    /// Whether this field can hold multiple points per document (Issue #1174).
    ///
    /// When `true`, the field accepts [`DataValue::GeoArray`](crate::data::DataValue::GeoArray)
    /// (and auto-wraps a single point) and distance / bounding-box queries
    /// match a document if **any** point satisfies the predicate, scoring
    /// it by its closest matching point. Defaults to `false`.
    #[serde(default)]
    pub multi_valued: bool,

    /// Whether this field's value is also copied into DocValues, the
    /// column-oriented store `SortField::Distance`, geo queries, faceting,
    /// and aggregations read from (Issue #1047).
    ///
    /// Effective rule: a DocValues column is written only when `stored
    /// && doc_values` are both `true`; `doc_values: true` with `stored:
    /// false` is silently ignored (no error).
    #[serde(default = "default_true")]
    pub doc_values: bool,
}

impl GeoOption {
    /// Set whether the field is indexed.
    pub fn indexed(mut self, indexed: bool) -> Self {
        self.indexed = indexed;
        self
    }

    /// Set whether the field is stored.
    pub fn stored(mut self, stored: bool) -> Self {
        self.stored = stored;
        self
    }

    /// Set whether this field's value is also copied into DocValues.
    ///
    /// Takes effect only when `stored` is also `true` (Issue #1047).
    pub fn doc_values(mut self, doc_values: bool) -> Self {
        self.doc_values = doc_values;
        self
    }
}

/// Options for 3D Earth-Centered Earth-Fixed (ECEF) geographic point fields.
///
/// ECEF stores points as `(x, y, z)` Cartesian meters (origin at Earth's
/// center of mass), enabling true 3D queries — sphere distance, k-NN, and
/// 3D bounding boxes — that 2D `GeoOption` cannot express. Schema fields
/// declared with `Geo3dOption` accept `DataValue::GeoEcef` values and are
/// indexed in a 3D BKD tree.
///
/// An unknown key is an error (Issue #1700).
#[derive(
    Debug, Clone, PartialEq, Serialize, Deserialize, Archive, RkyvSerialize, RkyvDeserialize,
)]
#[serde(deny_unknown_fields)]
pub struct Geo3dOption {
    /// Whether to index this field for 3D geo queries.
    #[serde(default = "default_true")]
    pub indexed: bool,

    /// Whether to store the original value.
    #[serde(default = "default_true")]
    pub stored: bool,

    /// Whether this field can hold multiple points per document (Issue #1174).
    ///
    /// When `true`, the field accepts [`DataValue::GeoEcefArray`](crate::data::DataValue::GeoEcefArray)
    /// (and auto-wraps a single point) and distance / bounding-box / nearest
    /// queries match a document if **any** point satisfies the predicate,
    /// scoring it by its closest matching point. Defaults to `false`.
    #[serde(default)]
    pub multi_valued: bool,

    /// Whether this field's value is also copied into DocValues, the
    /// column-oriented store `SortField::Distance`, geo queries, faceting,
    /// and aggregations read from (Issue #1047).
    ///
    /// Effective rule: a DocValues column is written only when `stored
    /// && doc_values` are both `true`; `doc_values: true` with `stored:
    /// false` is silently ignored (no error).
    #[serde(default = "default_true")]
    pub doc_values: bool,
}

impl Geo3dOption {
    /// Set whether the field is indexed.
    pub fn indexed(mut self, indexed: bool) -> Self {
        self.indexed = indexed;
        self
    }

    /// Set whether the field is stored.
    pub fn stored(mut self, stored: bool) -> Self {
        self.stored = stored;
        self
    }

    /// Set whether this field's value is also copied into DocValues.
    ///
    /// Takes effect only when `stored` is also `true` (Issue #1047).
    pub fn doc_values(mut self, doc_values: bool) -> Self {
        self.doc_values = doc_values;
        self
    }
}

impl Default for Geo3dOption {
    fn default() -> Self {
        Self {
            indexed: true,
            stored: true,
            multi_valued: false,
            doc_values: true,
        }
    }
}

/// Unified field option type that wraps all field-specific options.
///
/// This enum provides a type-safe way to store configuration options
/// for different field types within a Document structure.
///
/// # Examples
///
/// ```
/// use laurus::lexical::core::field::{FieldOption, TextOption, BytesOption};
///
/// // Text field with custom options
/// let text_opt = FieldOption::Text(TextOption {
///     indexed: true,
///     stored: true,
///     ..Default::default()
/// });
///
/// // Bytes field (e.g. for binary data)
/// let bytes_opt = FieldOption::Bytes(BytesOption::default());
/// ```
#[derive(
    Debug, Clone, PartialEq, Serialize, Deserialize, Archive, RkyvSerialize, RkyvDeserialize,
)]
pub enum FieldOption {
    /// Options for text fields (lexical search).
    Text(TextOption),

    /// Options for integer fields.
    Integer(IntegerOption),

    /// Options for float fields.
    Float(FloatOption),

    /// Options for boolean fields.
    Boolean(BooleanOption),

    /// Options for bytes fields (binary data and vectors).
    Bytes(BytesOption),

    /// Options for datetime fields.
    DateTime(DateTimeOption),

    /// Options for 2D geographic point fields (WGS84 lat/lon).
    Geo(GeoOption),

    /// Options for 3D Earth-Centered Earth-Fixed (ECEF) geographic point
    /// fields. See [`Geo3dOption`] for details.
    Geo3d(Geo3dOption),
}

impl Default for FieldOption {
    fn default() -> Self {
        FieldOption::Text(TextOption::default())
    }
}

impl FieldOption {
    /// Create a default option based on the field value type.
    ///
    /// This method infers appropriate default options based on the
    /// type of field value.
    pub fn from_field_value(value: &FieldValue) -> Self {
        match value {
            FieldValue::Text(_) => FieldOption::Text(TextOption::default()),
            FieldValue::Int64(_) => FieldOption::Integer(IntegerOption::default()),
            FieldValue::Float64(_) => FieldOption::Float(FloatOption::default()),
            FieldValue::Bool(_) => FieldOption::Boolean(BooleanOption::default()),
            FieldValue::Vector(_) | FieldValue::VectorArray(_) | FieldValue::Bytes(_, _) => {
                FieldOption::Bytes(BytesOption::default())
            }
            FieldValue::DateTime(_) => FieldOption::DateTime(DateTimeOption::default()),
            FieldValue::Geo(_) => FieldOption::Geo(GeoOption::default()),
            FieldValue::GeoEcef(_) => FieldOption::Geo3d(Geo3dOption::default()),
            FieldValue::Null => FieldOption::Text(TextOption::default()),
            FieldValue::Int64Array(_) => FieldOption::Integer(IntegerOption {
                multi_valued: true,
                ..Default::default()
            }),
            FieldValue::Float64Array(_) => FieldOption::Float(FloatOption {
                multi_valued: true,
                ..Default::default()
            }),
            FieldValue::GeoArray(_) => FieldOption::Geo(GeoOption {
                multi_valued: true,
                ..Default::default()
            }),
            FieldValue::GeoEcefArray(_) => FieldOption::Geo3d(Geo3dOption {
                multi_valued: true,
                ..Default::default()
            }),
            FieldValue::DateTimeArray(_) => FieldOption::DateTime(DateTimeOption {
                multi_valued: true,
                ..Default::default()
            }),
            FieldValue::BoolArray(_) => FieldOption::Boolean(BooleanOption {
                multi_valued: true,
                ..Default::default()
            }),
            FieldValue::TextArray(_) => FieldOption::Text(TextOption {
                multi_valued: true,
                ..Default::default()
            }),
            FieldValue::BytesArray(_) => FieldOption::Bytes(BytesOption {
                multi_valued: true,
                ..Default::default()
            }),
        }
    }

    /// This option's own `doc_values` setting, or `None` for `Bytes` (the
    /// one field option with no such flag -- Issue #1047).
    ///
    /// Centralizes the 7-arm match so callers that need a field's raw
    /// schema-level `doc_values` setting (as opposed to a fully resolved
    /// default-and-override decision, like
    /// [`InvertedIndexWriterConfig::stores_doc_values`](crate::lexical::index::inverted::writer::InvertedIndexWriterConfig::stores_doc_values))
    /// don't each duplicate it.
    pub(crate) fn doc_values(&self) -> Option<bool> {
        match self {
            FieldOption::Text(opt) => Some(opt.doc_values),
            FieldOption::Integer(opt) => Some(opt.doc_values),
            FieldOption::Float(opt) => Some(opt.doc_values),
            FieldOption::Boolean(opt) => Some(opt.doc_values),
            FieldOption::DateTime(opt) => Some(opt.doc_values),
            FieldOption::Geo(opt) => Some(opt.doc_values),
            FieldOption::Geo3d(opt) => Some(opt.doc_values),
            FieldOption::Bytes(_) => None,
        }
    }

    /// Whether this field is lexically indexed.
    ///
    /// `Bytes` is always `false`: `BytesOption` carries no `indexed` flag
    /// at all, since a binary payload has no term representation to
    /// index.
    ///
    /// Centralizes the 8-arm match (Issue #1114) -- `InvertedIndexWriter::
    /// analyze_document`, `DocumentParser::parse`, and
    /// `Engine::update_field`'s rebuild path all need this decision and
    /// must agree on it, the same rationale as [`Self::doc_values`]
    /// (#1047).
    pub(crate) fn indexed(&self) -> bool {
        match self {
            FieldOption::Text(opt) => opt.indexed,
            FieldOption::Integer(opt) => opt.indexed,
            FieldOption::Float(opt) => opt.indexed,
            FieldOption::Boolean(opt) => opt.indexed,
            FieldOption::DateTime(opt) => opt.indexed,
            FieldOption::Geo(opt) => opt.indexed,
            FieldOption::Geo3d(opt) => opt.indexed,
            FieldOption::Bytes(_) => false,
        }
    }

    /// Whether this field's queries scan a segment's stored documents when
    /// the segment holds no BKD tree for the field: Integer, Float,
    /// DateTime and Geo, whose range and geo queries fall back to the
    /// stored values (Issue #1600). Geo3d's queries match only through a
    /// tree, and the other options have none.
    pub(crate) fn scans_stored_without_tree(&self) -> bool {
        matches!(
            self,
            FieldOption::Integer(_)
                | FieldOption::Float(_)
                | FieldOption::DateTime(_)
                | FieldOption::Geo(_)
        )
    }

    /// Whether a change of `indexed` on this field rewrites every segment
    /// (Issue #1868). Applied to the segments written afterwards only, it
    /// would leave some segments with the field's tree and others without
    /// it but with the field's values, which a query reads beside the tree:
    ///
    /// - the stored documents that the queries of the fields of
    ///   [`scans_stored_without_tree`](Self::scans_stored_without_tree)
    ///   scan in a segment without the tree, which the whole reader, a
    ///   segment's view and a merge read differently;
    /// - the DocValues from which a Geo3d query checks the documents of a
    ///   more selective clause (Issue #1951), which a merge of the two kinds
    ///   of segments would write for documents whose points no tree holds.
    ///   The check trusts a segment's column only when it holds as many
    ///   points as the tree, which a column holding values without points
    ///   could match while holding other points.
    pub(crate) fn rewrites_segments_on_indexed_change(&self) -> bool {
        self.scans_stored_without_tree() || matches!(self, FieldOption::Geo3d(_))
    }

    /// Whether this field's original value is kept in the stored
    /// document. Unlike [`Self::indexed`], `Bytes` has a real `stored`
    /// setting of its own -- a binary payload can never be indexed, but
    /// it can still be stored or not.
    ///
    /// Centralizes the same 8-arm match as [`Self::indexed`] (Issue
    /// #1114).
    pub(crate) fn stored(&self) -> bool {
        match self {
            FieldOption::Text(opt) => opt.stored,
            FieldOption::Integer(opt) => opt.stored,
            FieldOption::Float(opt) => opt.stored,
            FieldOption::Boolean(opt) => opt.stored,
            FieldOption::DateTime(opt) => opt.stored,
            FieldOption::Geo(opt) => opt.stored,
            FieldOption::Geo3d(opt) => opt.stored,
            FieldOption::Bytes(opt) => opt.stored,
        }
    }

    /// Whether this field accepts an array of values per document.
    ///
    /// Centralizes the same 8-arm match as [`Self::stored`], for callers
    /// that need one value per document, such as result grouping (Issue
    /// #1297).
    pub(crate) fn multi_valued(&self) -> bool {
        match self {
            FieldOption::Text(opt) => opt.multi_valued,
            FieldOption::Integer(opt) => opt.multi_valued,
            FieldOption::Float(opt) => opt.multi_valued,
            FieldOption::Boolean(opt) => opt.multi_valued,
            FieldOption::DateTime(opt) => opt.multi_valued,
            FieldOption::Geo(opt) => opt.multi_valued,
            FieldOption::Geo3d(opt) => opt.multi_valued,
            FieldOption::Bytes(opt) => opt.multi_valued,
        }
    }

    /// Whether the terms, BKD points and norms a document was indexed with
    /// under this option are those `new` would index from the same value
    /// (Issue #1872).
    ///
    /// A field rebuild re-derives the field from each document's stored
    /// value. A document written while the field was not stored has none,
    /// so the rebuild keeps its existing data when this holds, and discards
    /// it otherwise. It holds when `new` indexes the field, of the same
    /// type, and:
    ///
    /// - for a `Text` field, with the same analyzer, without turning
    ///   `term_vectors` on, and with the same `position_increment_gap`
    ///   while both store positions. Turning `term_vectors` off keeps the
    ///   frequencies, as the writer drops positions it does not store;
    /// - without turning `multi_valued` off, which a document's existing
    ///   data cannot be checked against.
    ///
    /// `doc_values`, `highlight_offsets` and `stored` do not matter: what
    /// they add is derived from the stored value alone. Neither does
    /// `indexed: false -> true`: the terms of a document written while the
    /// field was indexed come from the analyzer it has now, since changing
    /// the analyzer rebuilds the field. A `new` that does not index the
    /// field writes no terms or points, so nothing is kept (Issue #1868).
    pub(crate) fn keeps_index_data_under(&self, new: &FieldOption) -> bool {
        if !new.indexed() || (self.multi_valued() && !new.multi_valued()) {
            return false;
        }
        match (self, new) {
            (FieldOption::Text(old), FieldOption::Text(new)) => {
                old.analyzer == new.analyzer
                    && (old.term_vectors || !new.term_vectors)
                    && !(old.term_vectors
                        && new.term_vectors
                        && old.position_increment_gap != new.position_increment_gap)
            }
            (old, new) => std::mem::discriminant(old) == std::mem::discriminant(new),
        }
    }

    /// Whether a field rebuild from `old`, the option the field's data was
    /// indexed with (`None` for a field the index does not know), to `new`
    /// can discard the data of a document without a stored value of the
    /// field: `new` indexes the field, and not as `old` did
    /// ([`Self::keeps_index_data_under`]).
    ///
    /// Decided from the options alone, before any document is read: the
    /// test a rebuild's dry run makes first (Issue #1889), and the condition
    /// on which `Engine::update_field` records the field as one that may
    /// lose its data before the rebuild (Issue #1875). A `new` that does not
    /// index the field drops every document's terms and points by design,
    /// and discards none (Issue #1868).
    pub(crate) fn rebuild_may_discard(old: Option<&FieldOption>, new: &FieldOption) -> bool {
        new.indexed() && !old.is_some_and(|old| old.keeps_index_data_under(new))
    }
}

impl Default for GeoOption {
    fn default() -> Self {
        Self {
            indexed: true,
            stored: true,
            multi_valued: false,
            doc_values: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Issue #1114: `FieldOption::indexed()`/`stored()` must read the
    /// right field for every variant, and `Bytes` (which has no
    /// `indexed` flag of its own) must report `indexed() == false`
    /// unconditionally while still reporting its own `stored` setting.
    #[test]
    fn indexed_and_stored_read_every_variant_correctly() {
        let cases: Vec<(FieldOption, bool, bool)> = vec![
            (
                FieldOption::Text(TextOption {
                    indexed: false,
                    stored: true,
                    ..Default::default()
                }),
                false,
                true,
            ),
            (
                FieldOption::Integer(IntegerOption {
                    indexed: true,
                    stored: false,
                    ..Default::default()
                }),
                true,
                false,
            ),
            (
                FieldOption::Float(FloatOption {
                    indexed: false,
                    stored: false,
                    ..Default::default()
                }),
                false,
                false,
            ),
            (
                FieldOption::Boolean(BooleanOption {
                    indexed: true,
                    stored: true,
                    ..Default::default()
                }),
                true,
                true,
            ),
            (
                FieldOption::DateTime(DateTimeOption {
                    indexed: true,
                    stored: false,
                    ..Default::default()
                }),
                true,
                false,
            ),
            (
                FieldOption::Geo(GeoOption {
                    indexed: false,
                    stored: true,
                    ..Default::default()
                }),
                false,
                true,
            ),
            (
                FieldOption::Geo3d(Geo3dOption {
                    indexed: false,
                    stored: false,
                    ..Default::default()
                }),
                false,
                false,
            ),
            (
                FieldOption::Bytes(BytesOption {
                    stored: true,
                    ..Default::default()
                }),
                false, // Bytes has no `indexed` flag: always false.
                true,
            ),
            (
                FieldOption::Bytes(BytesOption {
                    stored: false,
                    ..Default::default()
                }),
                false,
                false,
            ),
        ];

        for (option, want_indexed, want_stored) in cases {
            assert_eq!(
                option.indexed(),
                want_indexed,
                "indexed() mismatch for {option:?}"
            );
            assert_eq!(
                option.stored(),
                want_stored,
                "stored() mismatch for {option:?}"
            );
        }
    }

    /// Issue #1872: `keeps_index_data_under` holds exactly for the changes
    /// whose new option indexes a document's value as the old one did.
    #[test]
    fn keeps_index_data_under_holds_for_the_changes_that_index_alike() {
        use FieldOption::{Boolean, Bytes, DateTime, Float, Geo, Geo3d, Integer, Text};
        let text = TextOption::default;
        let int = IntegerOption::default;
        let mut cases: Vec<(&str, FieldOption, FieldOption, bool)> = vec![
            (
                "Text doc_values on",
                Text(text().doc_values(false)),
                Text(text()),
                true,
            ),
            (
                "Text highlight_offsets on",
                Text(text()),
                Text(text().highlight_offsets(true)),
                true,
            ),
            (
                "Text stored on",
                Text(text().stored(false)),
                Text(text()),
                true,
            ),
            (
                "Text indexed on",
                Text(text().indexed(false)),
                Text(text()),
                true,
            ),
            (
                "Text multi_valued on",
                Text(text()),
                Text(text().multi_valued(true)),
                true,
            ),
            (
                "Text term_vectors off",
                Text(text()),
                Text(text().term_vectors(false)),
                true,
            ),
            (
                "Text gap without positions",
                Text(text().term_vectors(false)),
                Text(text().term_vectors(false).position_increment_gap(7)),
                true,
            ),
            (
                "Text analyzer",
                Text(text()),
                Text(text().analyzer("simple")),
                false,
            ),
            (
                "Text term_vectors on",
                Text(text().term_vectors(false)),
                Text(text()),
                false,
            ),
            (
                "Text gap with positions",
                Text(text()),
                Text(text().position_increment_gap(7)),
                false,
            ),
            (
                "Text multi_valued off",
                Text(text().multi_valued(true)),
                Text(text()),
                false,
            ),
            (
                "Text indexed off",
                Text(text()),
                Text(text().indexed(false)),
                false,
            ),
            (
                "Integer indexed on",
                Integer(int().indexed(false)),
                Integer(int()),
                true,
            ),
            (
                "Integer indexed off",
                Integer(int()),
                Integer(int().indexed(false)),
                false,
            ),
            (
                "Integer multi_valued off",
                Integer(IntegerOption {
                    multi_valued: true,
                    ..int()
                }),
                Integer(int()),
                false,
            ),
            ("Text to Integer", Text(text()), Integer(int()), false),
            (
                "Integer to Float",
                Integer(int()),
                Float(FloatOption::default()),
                false,
            ),
            (
                "Bytes",
                Bytes(BytesOption::default()),
                Bytes(BytesOption::default()),
                false,
            ),
        ];
        // Turning `doc_values` on, for every type that has it.
        for (label, old, new) in [
            ("Integer", Integer(int().doc_values(false)), Integer(int())),
            (
                "Float",
                Float(FloatOption::default().doc_values(false)),
                Float(FloatOption::default()),
            ),
            (
                "Boolean",
                Boolean(BooleanOption::default().doc_values(false)),
                Boolean(BooleanOption::default()),
            ),
            (
                "DateTime",
                DateTime(DateTimeOption::default().doc_values(false)),
                DateTime(DateTimeOption::default()),
            ),
            (
                "Geo",
                Geo(GeoOption::default().doc_values(false)),
                Geo(GeoOption::default()),
            ),
            (
                "Geo3d",
                Geo3d(Geo3dOption::default().doc_values(false)),
                Geo3d(Geo3dOption::default()),
            ),
        ] {
            cases.push((label, old, new, true));
        }
        let wrong: Vec<&str> = cases
            .iter()
            .filter(|(_, old, new, keeps)| old.keeps_index_data_under(new) != *keeps)
            .map(|(label, ..)| *label)
            .collect();
        assert!(wrong.is_empty(), "{wrong:?}");
    }
}
