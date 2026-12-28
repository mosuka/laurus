//! PHP wrapper for the Laurus [`Schema`] type.
//!
//! Multi-word parameters are camelCase (`$efConstruction`, `$multiValued`),
//! as everywhere in this binding; see "Parameter names" in the crate docs.
#![allow(non_snake_case)]

use std::cell::RefCell;
use std::str::FromStr;

use ext_php_rs::prelude::*;
use ext_php_rs::types::ZendHashTable;
use laurus::vector::core::field::{
    DEFAULT_HNSW_EF_CONSTRUCTION, DEFAULT_HNSW_M, DEFAULT_IVF_N_CLUSTERS, DEFAULT_IVF_N_PROBE,
};
use laurus::{
    AnalyzerDefinition, BooleanOption, BytesOption, CharFilterConfig, DateTimeOption,
    DistanceMetric, DynamicFieldPolicy, EmbedderDefinition, FieldOption, FloatOption, Geo3dOption,
    GeoOption, HnswOption, IntegerOption, IvfOption, MultiVectorOption, MultiVectorStorage,
    QuantizationMethod, RerankStorageKind, Schema, TextOption, TokenFilterConfig, TokenizerConfig,
};

use crate::convert::{hashtable_to_json_value, unsigned_param};
use crate::errors::{io_err_with_path, laurus_err};

/// Parse a distance metric string into [`DistanceMetric`].
///
/// # Arguments
///
/// * `s` - Distance metric name (e.g. "cosine", "euclidean", "dot_product").
///
/// # Returns
///
/// The corresponding `DistanceMetric`.
fn parse_distance(s: &str) -> PhpResult<DistanceMetric> {
    match s.to_lowercase().as_str() {
        "cosine" => Ok(DistanceMetric::Cosine),
        "euclidean" => Ok(DistanceMetric::Euclidean),
        "dot_product" | "dot" => Ok(DistanceMetric::DotProduct),
        "manhattan" => Ok(DistanceMetric::Manhattan),
        "angular" => Ok(DistanceMetric::Angular),
        other => Err(format!(
            "Unknown distance metric: '{}'. Valid: cosine, euclidean, dot_product, manhattan, angular",
            other
        )
        .into()),
    }
}

/// Parse a quantizer name plus optional `subvector_count` into a
/// [`QuantizationMethod`].
///
/// Accepts `"scalar_8bit"` / `"scalar"` (the default when `name` is
/// `None`), `"float16"` (IEEE half precision, Issue #623) and
/// `"product_quantization"` / `"pq"`. Product quantization
/// requires a `subvector_count` (which must divide the field dimension —
/// validated by the core at index-build time); supplying it for any other
/// quantizer is rejected so an incoherent configuration cannot silently
/// reach the core.
fn parse_quantizer(
    name: Option<&str>,
    subvector_count: Option<usize>,
) -> PhpResult<QuantizationMethod> {
    const REJECT_SUBVECTOR_COUNT: &str =
        "subvectorCount is only valid with quantizer 'product_quantization'";
    match name.map(|s| s.to_lowercase()).as_deref() {
        None | Some("scalar_8bit") | Some("scalar") => {
            if subvector_count.is_some() {
                return Err(REJECT_SUBVECTOR_COUNT.into());
            }
            Ok(QuantizationMethod::Scalar8Bit)
        }
        Some("float16") => {
            if subvector_count.is_some() {
                return Err(REJECT_SUBVECTOR_COUNT.into());
            }
            Ok(QuantizationMethod::Float16)
        }
        Some("product_quantization") | Some("pq") => match subvector_count {
            Some(subvector_count) => {
                Ok(QuantizationMethod::ProductQuantization { subvector_count })
            }
            None => Err("quantizer 'product_quantization' requires subvectorCount \
                         (must divide the field dimension)"
                .into()),
        },
        Some(other) => Err(format!(
            "Unknown quantizer: '{other}'. Valid: scalar_8bit, float16, product_quantization"
        )
        .into()),
    }
}

/// Parse the `quantizer` of a Flat or IVF field.
///
/// Accepts the same names as [`parse_quantizer`] except product
/// quantization, which only HNSW fields support (Issue #1457); Flat and
/// IVF take no `subvector_count`.
fn parse_flat_ivf_quantizer(name: Option<&str>) -> PhpResult<QuantizationMethod> {
    match name.map(|s| s.to_lowercase()).as_deref() {
        Some("product_quantization") | Some("pq") => Err(
            "quantizer 'product_quantization' is only supported by HNSW fields \
                 (addHnswField); use scalar_8bit or float16"
                .into(),
        ),
        _ => parse_quantizer(name, None),
    }
}

/// Parse a rerank-storage name into an optional [`RerankStorageKind`].
///
/// `None` (the default) keeps the Stage-1 int8-only segment; `"f32"`
/// enables the Stage-2 full-precision rerank sidecar (`*.hnsw.f32`).
fn parse_rerank_storage(name: Option<&str>) -> PhpResult<Option<RerankStorageKind>> {
    match name.map(|s| s.to_lowercase()).as_deref() {
        None => Ok(None),
        Some("f32") => Ok(Some(RerankStorageKind::F32)),
        Some(other) => Err(format!("Unknown rerankStorage: '{other}'. Valid: f32").into()),
    }
}

/// Parse an on-disk storage kind string into [`MultiVectorStorage`].
///
/// # Arguments
///
/// * `s` - Storage kind name (e.g. "f32", "f16", "int8", "binary").
///
/// # Returns
///
/// The corresponding `MultiVectorStorage`.
fn parse_multi_vector_storage(s: &str) -> PhpResult<MultiVectorStorage> {
    match s.to_lowercase().as_str() {
        "f32" => Ok(MultiVectorStorage::F32),
        "f16" => Ok(MultiVectorStorage::F16),
        "int8" => Ok(MultiVectorStorage::Int8),
        "binary" => Ok(MultiVectorStorage::Binary),
        other => Err(format!(
            "Unknown multi-vector storage: '{}'. Valid: f32, f16, int8, binary",
            other
        )
        .into()),
    }
}

/// Convert a PHP array into a [`TokenizerConfig`], using the same
/// `{"type": "..."}`-tagged shape as the schema TOML/JSON format.
fn tokenizer_from_ht(ht: &ZendHashTable) -> PhpResult<TokenizerConfig> {
    let value = hashtable_to_json_value(ht)?;
    serde_json::from_value(value).map_err(|e| format!("invalid tokenizer: {e}").into())
}

/// Convert a PHP array into a [`CharFilterConfig`].
fn char_filter_from_ht(ht: &ZendHashTable, index: usize) -> PhpResult<CharFilterConfig> {
    let value = hashtable_to_json_value(ht)?;
    serde_json::from_value(value).map_err(|e| format!("invalid charFilters[{index}]: {e}").into())
}

/// Convert a PHP array into a [`TokenFilterConfig`].
fn token_filter_from_ht(ht: &ZendHashTable, index: usize) -> PhpResult<TokenFilterConfig> {
    let value = hashtable_to_json_value(ht)?;
    serde_json::from_value(value).map_err(|e| format!("invalid tokenFilters[{index}]: {e}").into())
}

/// Convert an optional PHP array of arrays into a `Vec<T>`, defaulting to an
/// empty vector when `None` (mirroring the core's `#[serde(default)]` on
/// `AnalyzerDefinition::char_filters`/`token_filters`).
fn filter_list_from_ht<T>(
    list: Option<&ZendHashTable>,
    label: &str,
    convert: impl Fn(&ZendHashTable, usize) -> PhpResult<T>,
) -> PhpResult<Vec<T>> {
    let Some(list) = list else {
        return Ok(Vec::new());
    };
    list.values()
        .enumerate()
        .map(|(i, v)| {
            let item = v
                .array()
                .ok_or_else(|| format!("{label}[{i}] must be an array"))?;
            convert(item, i)
        })
        .collect()
}

/// PHP-facing schema builder (`Laurus\Schema`).
///
/// Uses `RefCell` for interior mutability since ext-php-rs methods receive `&self`.
#[php_class]
#[php(name = "Laurus\\Schema")]
pub struct PhpSchema {
    pub inner: RefCell<Schema>,
}

#[php_impl]
impl PhpSchema {
    /// Create a new empty schema.
    pub fn __construct() -> Self {
        Self {
            inner: RefCell::new(Schema::new()),
        }
    }

    /// Add a full-text searchable text field.
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `stored` - Whether the original value is retrievable (default: true).
    /// * `indexed` - Whether the field is searchable (default: true).
    /// * `termVectors` - Whether term positions are stored, required by
    ///   phrase and span queries over this field (default: true).
    /// * `docValues` - Whether the value is also copied into DocValues,
    ///   the column-oriented store sort/facet/aggregation read from
    ///   (default: true). Takes effect only when `stored` is also true.
    /// * `analyzer` - Optional analyzer name. For parameter-less built-in
    ///   analyzers (`"standard"`, `"english"`, `"keyword"`, `"simple"`,
    ///   `"noop"`) pass the name directly. For parameterized presets such
    ///   as the Japanese analyzer (which needs a Lindera dictionary path),
    ///   register a custom analyzer via `addAnalyzer` and reference it by
    ///   name.
    /// * `multiValued` - When true, the field accepts a sequential array of
    ///   strings; a term query matches if any element contains the term,
    ///   and a phrase query never spans two elements (Lucene-style).
    ///   Default: false. Appended after `analyzer` so existing positional
    ///   callers keep working.
    /// * `positionIncrementGap` - Positions skipped between the elements
    ///   of a multi-valued field, so a phrase needs a slop of at least this
    ///   value to cross an element boundary (default 100; `0` numbers the
    ///   elements as if concatenated). Ignored unless `multiValued` is
    ///   true.
    /// * `highlightOffsets` - When true, the field's tokens are stored for
    ///   highlighting, so a search highlights it without analyzing each
    ///   hit's text again, with the same highlights, at the cost of index
    ///   space (default: false). Takes effect only when `indexed` and
    ///   `stored` are both true. Appended after `positionIncrementGap` so
    ///   earlier positional callers keep working.
    /// * `readings` - When true, the field records how its terms are read,
    ///   as its analyzer gives their readings (a Lindera tokenizer with
    ///   `reading` set, registered via `addAnalyzer`), so that spell
    ///   correction can suggest the terms that read as a typed word does,
    ///   at the cost of index space (default: false). Takes effect only
    ///   when `indexed` is true. Appended last so existing positional
    ///   callers keep working.
    ///
    /// # Errors
    ///
    /// Throws `\Exception` if `positionIncrementGap` is outside
    /// `0..=4294967295`, or `\ValueError` if `name` starts with `_` (other
    /// than `_id`), which is reserved for system fields.
    #[php(defaults(
        stored = true,
        indexed = true,
        termVectors = true,
        docValues = true,
        multiValued = false,
        positionIncrementGap = 100,
        highlightOffsets = false,
        readings = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_text_field(
        &self,
        name: String,
        stored: bool,
        indexed: bool,
        termVectors: bool,
        docValues: bool,
        analyzer: Option<String>,
        multiValued: bool,
        positionIncrementGap: i64,
        highlightOffsets: bool,
        readings: bool,
    ) -> PhpResult<()> {
        let positionIncrementGap = u32::try_from(positionIncrementGap)
            .map_err(|_| "positionIncrementGap must be between 0 and 4294967295")?;
        self.insert_field(
            name,
            FieldOption::Text(TextOption {
                indexed,
                stored,
                multi_valued: multiValued,
                position_increment_gap: positionIncrementGap,
                term_vectors: termVectors,
                doc_values: docValues,
                highlight_offsets: highlightOffsets,
                readings,
                analyzer: analyzer.map(laurus::AnalyzerSpec::Named),
            }),
        )
    }

    /// Add an integer (i64) field.
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `stored` - Whether the value is retrievable (default: true).
    /// * `indexed` - Whether the field is searchable (default: true).
    /// * `multiValued` - When true, the field accepts arrays of integers
    ///   and range queries match if any value satisfies the predicate
    ///   (Lucene-style "any match"). Default: false.
    /// * `docValues` - Whether the value is also copied into DocValues
    ///   (default: true). Takes effect only when `stored` is also true.
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if `name` starts with `_` (other than `_id`),
    /// which is reserved for system fields.
    #[php(defaults(stored = true, indexed = true, multiValued = false, docValues = true))]
    pub fn add_integer_field(
        &self,
        name: String,
        stored: bool,
        indexed: bool,
        multiValued: bool,
        docValues: bool,
    ) -> PhpResult<()> {
        self.insert_field(
            name,
            FieldOption::Integer(IntegerOption {
                indexed,
                stored,
                multi_valued: multiValued,
                doc_values: docValues,
            }),
        )
    }

    /// Add a float (f64) field.
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `stored` - Whether the value is retrievable (default: true).
    /// * `indexed` - Whether the field is searchable (default: true).
    /// * `multiValued` - When true, the field accepts arrays of floats
    ///   and range queries match if any value satisfies the predicate
    ///   (Lucene-style "any match"). Default: false.
    /// * `docValues` - Whether the value is also copied into DocValues
    ///   (default: true). Takes effect only when `stored` is also true.
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if `name` starts with `_` (other than `_id`),
    /// which is reserved for system fields.
    #[php(defaults(stored = true, indexed = true, multiValued = false, docValues = true))]
    pub fn add_float_field(
        &self,
        name: String,
        stored: bool,
        indexed: bool,
        multiValued: bool,
        docValues: bool,
    ) -> PhpResult<()> {
        self.insert_field(
            name,
            FieldOption::Float(FloatOption {
                indexed,
                stored,
                multi_valued: multiValued,
                doc_values: docValues,
            }),
        )
    }

    /// Add a boolean field.
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `stored` - Whether the value is retrievable (default: true).
    /// * `indexed` - Whether the field is searchable (default: true).
    /// * `multiValued` - When true, the field accepts an array of bools and
    ///   a term query / DSL `flags:true` matches if any element is `true`
    ///   (Lucene-style "any match"). Default: false.
    /// * `docValues` - Whether the value is also copied into DocValues
    ///   (default: true). Takes effect only when `stored` is also true.
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if `name` starts with `_` (other than `_id`),
    /// which is reserved for system fields.
    #[php(defaults(stored = true, indexed = true, multiValued = false, docValues = true))]
    pub fn add_boolean_field(
        &self,
        name: String,
        stored: bool,
        indexed: bool,
        multiValued: bool,
        docValues: bool,
    ) -> PhpResult<()> {
        self.insert_field(
            name,
            FieldOption::Boolean(BooleanOption {
                indexed,
                stored,
                multi_valued: multiValued,
                doc_values: docValues,
            }),
        )
    }

    /// Add a date/time field.
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `stored` - Whether the value is retrievable (default: true).
    /// * `indexed` - Whether the field is searchable (default: true).
    /// * `multiValued` - When true, the field accepts an array of RFC 3339
    ///   strings and range queries match if any instant satisfies the
    ///   predicate (Lucene-style "any match"). Default: false.
    /// * `docValues` - Whether the value is also copied into DocValues
    ///   (default: true). Takes effect only when `stored` is also true.
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if `name` starts with `_` (other than `_id`),
    /// which is reserved for system fields.
    #[php(defaults(stored = true, indexed = true, multiValued = false, docValues = true))]
    pub fn add_datetime_field(
        &self,
        name: String,
        stored: bool,
        indexed: bool,
        multiValued: bool,
        docValues: bool,
    ) -> PhpResult<()> {
        self.insert_field(
            name,
            FieldOption::DateTime(DateTimeOption {
                indexed,
                stored,
                multi_valued: multiValued,
                doc_values: docValues,
            }),
        )
    }

    /// Add a geographic coordinate field (latitude, longitude).
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `stored` - Whether the value is retrievable (default: true).
    /// * `indexed` - Whether the field is searchable (default: true).
    /// * `multiValued` - When true, the field accepts an array of
    ///   `["lat" => .., "lon" => ..]` arrays and distance / bounding-box
    ///   queries match if any point satisfies the predicate (Lucene-style
    ///   "any match"), scoring the document by its closest point. Default:
    ///   false.
    /// * `docValues` - Whether the value is also copied into DocValues
    ///   (default: true). Takes effect only when `stored` is also true.
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if `name` starts with `_` (other than `_id`),
    /// which is reserved for system fields.
    #[php(defaults(stored = true, indexed = true, multiValued = false, docValues = true))]
    pub fn add_geo_field(
        &self,
        name: String,
        stored: bool,
        indexed: bool,
        multiValued: bool,
        docValues: bool,
    ) -> PhpResult<()> {
        self.insert_field(
            name,
            FieldOption::Geo(GeoOption {
                indexed,
                stored,
                multi_valued: multiValued,
                doc_values: docValues,
            }),
        )
    }

    /// Add a 3D ECEF Cartesian point field (x, y, z in meters).
    ///
    /// Values are submitted as an associative array `["x" => ..., "y" => ...,
    /// "z" => ...]` and are queryable via `Geo3dDistanceQuery`,
    /// `Geo3dBoundingBoxQuery`, `Geo3dNearestQuery`, `Geo3dPolylineQuery`
    /// and `Geo3dPolygonQuery`. See the conceptual docs at
    /// `docs/src/concepts/geo3d.md`.
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `stored` - Whether the value is retrievable (default: true).
    /// * `indexed` - Whether the field is searchable (default: true).
    /// * `multiValued` - When true, the field accepts an array of
    ///   `["x" => .., "y" => .., "z" => ..]` arrays and the geo3d queries
    ///   match if any point satisfies the predicate (Lucene-style "any
    ///   match"), scoring the document by its closest point. Default: false.
    /// * `docValues` - Whether the value is also copied into DocValues
    ///   (default: true). Takes effect only when `stored` is also true.
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if `name` starts with `_` (other than `_id`),
    /// which is reserved for system fields.
    #[php(defaults(stored = true, indexed = true, multiValued = false, docValues = true))]
    pub fn add_geo3d_field(
        &self,
        name: String,
        stored: bool,
        indexed: bool,
        multiValued: bool,
        docValues: bool,
    ) -> PhpResult<()> {
        self.insert_field(
            name,
            FieldOption::Geo3d(Geo3dOption {
                indexed,
                stored,
                multi_valued: multiValued,
                doc_values: docValues,
            }),
        )
    }

    /// Add a binary data field.
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `stored` - Whether the value is retrievable (default: true).
    /// * `multiValued` - When true, the field accepts an array of binary
    ///   values (each with its own optional MIME type). Default: false.
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if `name` starts with `_` (other than `_id`),
    /// which is reserved for system fields.
    #[php(defaults(stored = true, multiValued = false))]
    pub fn add_bytes_field(&self, name: String, stored: bool, multiValued: bool) -> PhpResult<()> {
        self.insert_field(
            name,
            FieldOption::Bytes(BytesOption {
                stored,
                multi_valued: multiValued,
            }),
        )
    }

    /// Add an HNSW approximate nearest-neighbor vector index field.
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `dimension` - Vector dimensionality.
    /// * `distance` - Distance metric (default: "cosine").
    /// * `m` - HNSW branching factor (default: 16).
    /// * `efConstruction` - Build-time expansion factor (default: 200).
    /// * `defaultEfSearch` - Schema-level default for the search-time
    ///   `ef_search` candidate-list size (Issue #644). When `null`, the
    ///   searcher uses twice the larger of `efConstruction` and 50 (400
    ///   with the default of 200). Per-query overrides via the search
    ///   request still take precedence.
    /// * `embedder` - Embedder name registered via `addEmbedder` (default: "" for none).
    /// * `quantizer` - Vector quantizer — "scalar_8bit" (default),
    ///   "float16" (IEEE half precision, 2 bytes per dimension) or
    ///   "product_quantization" (requires `subvectorCount`).
    /// * `subvectorCount` - Number of PQ sub-vectors. Required when
    ///   `quantizer` is "product_quantization" and must divide `dimension`;
    ///   rejected for other quantizers.
    /// * `rerankStorage` - Stage-2 rerank sidecar — omitted (default) keeps
    ///   the int8-only segment, "f32" stores full-precision vectors in a
    ///   `*.hnsw.f32` sidecar for exact rerank distances.
    /// * `pqCodebookPath` - Storage-relative file name of a shared PQ
    ///   codebook (Issue #631), trained once via the
    ///   `laurus train pq-codebook` CLI command. Only meaningful when
    ///   `quantizer` is "product_quantization"; commits then encode against
    ///   the pre-trained codebook instead of re-training k-means per
    ///   segment. Omitted (default) keeps per-segment training.
    /// * `baseWeight` - This field's relative scoring priority when
    ///   searched alongside other vector fields (Issue #1084). Defaults to
    ///   1.0. Only matters when a query targets two or more specific
    ///   vector fields at once; has no effect on the lexical-vs-vector
    ///   balance of a hybrid search.
    ///
    /// # Errors
    ///
    /// Throws `\Exception` if `distance`, `quantizer` or `rerankStorage`
    /// is not a known name, or if `subvectorCount` is missing for, or
    /// supplied without, `"product_quantization"`. Throws `\ValueError` if
    /// `dimension`, `m`, `efConstruction`, `defaultEfSearch` or
    /// `subvectorCount` is negative (Issue #1493), or if `name` starts with
    /// `_` (other than `_id`), which is reserved for system fields.
    #[php(defaults(
        m = DEFAULT_HNSW_M as i64,
        efConstruction = DEFAULT_HNSW_EF_CONSTRUCTION as i64,
        baseWeight = 1.0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_hnsw_field(
        &self,
        name: String,
        dimension: i64,
        distance: Option<String>,
        m: i64,
        efConstruction: i64,
        defaultEfSearch: Option<i64>,
        embedder: Option<String>,
        quantizer: Option<String>,
        subvectorCount: Option<i64>,
        rerankStorage: Option<String>,
        pqCodebookPath: Option<String>,
        baseWeight: f64,
    ) -> PhpResult<()> {
        const CONTEXT: &str = "Schema::addHnswField";
        let dist_str = distance.unwrap_or_else(|| "cosine".to_string());
        let opt = HnswOption {
            dimension: unsigned_param(CONTEXT, "dimension", dimension)?,
            distance: parse_distance(&dist_str)?,
            m: unsigned_param(CONTEXT, "m", m)?,
            ef_construction: unsigned_param(CONTEXT, "efConstruction", efConstruction)?,
            default_ef_search: defaultEfSearch
                .map(|v| unsigned_param(CONTEXT, "defaultEfSearch", v))
                .transpose()?,
            quantizer: parse_quantizer(
                quantizer.as_deref(),
                subvectorCount
                    .map(|v| unsigned_param(CONTEXT, "subvectorCount", v))
                    .transpose()?,
            )?,
            rerank_storage: parse_rerank_storage(rerankStorage.as_deref())?,
            embedder,
            pq_codebook_path: pqCodebookPath,
            base_weight: baseWeight as f32,
        };
        self.insert_field(name, FieldOption::Hnsw(opt))
    }

    /// Add a flat (brute-force) vector index field.
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `dimension` - Vector dimensionality.
    /// * `distance` - Distance metric (default: "cosine").
    /// * `embedder` - Embedder name registered via `addEmbedder` (default: "" for none).
    /// * `baseWeight` - This field's relative scoring priority when
    ///   searched alongside other vector fields (Issue #1084). Defaults to
    ///   1.0. See `add_hnsw_field` for the full contract.
    /// * `quantizer` - Vector quantizer — "scalar_8bit" (default) or
    ///   "float16" (IEEE half precision, 2 bytes per dimension).
    ///   "product_quantization" is HNSW-only and throws here.
    ///
    /// # Errors
    ///
    /// Throws `\Exception` if `distance` or `quantizer` is not a known
    /// name or `quantizer` is `"product_quantization"`, or `\ValueError`
    /// if `dimension` is negative (Issue #1493) or `name` starts with `_`
    /// (other than `_id`), which is reserved for system fields.
    #[php(defaults(baseWeight = 1.0))]
    pub fn add_flat_field(
        &self,
        name: String,
        dimension: i64,
        distance: Option<String>,
        embedder: Option<String>,
        baseWeight: f64,
        quantizer: Option<String>,
    ) -> PhpResult<()> {
        let dist_str = distance.unwrap_or_else(|| "cosine".to_string());
        let opt = laurus::FlatOption {
            dimension: unsigned_param("Schema::addFlatField", "dimension", dimension)?,
            distance: parse_distance(&dist_str)?,
            quantizer: parse_flat_ivf_quantizer(quantizer.as_deref())?,
            embedder,
            base_weight: baseWeight as f32,
            ..Default::default()
        };
        self.insert_field(name, FieldOption::Flat(opt))
    }

    /// Add an IVF (Inverted File Index) approximate nearest-neighbor vector field.
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `dimension` - Vector dimensionality.
    /// * `distance` - Distance metric (default: "cosine").
    /// * `nClusters` - Number of Voronoi clusters (default: 100).
    /// * `nProbe` - Least number of clusters to probe at search time (default: 1).
    /// * `embedder` - Embedder name registered via `addEmbedder` (default: "" for none).
    /// * `baseWeight` - This field's relative scoring priority when
    ///   searched alongside other vector fields (Issue #1084). Defaults to
    ///   1.0. See `add_hnsw_field` for the full contract.
    /// * `quantizer` - Vector quantizer — "scalar_8bit" (default) or
    ///   "float16" (IEEE half precision, 2 bytes per dimension).
    ///   "product_quantization" is HNSW-only and throws here.
    ///
    /// # Errors
    ///
    /// Throws `\Exception` if `distance` or `quantizer` is not a known
    /// name or `quantizer` is `"product_quantization"`, or `\ValueError`
    /// if `dimension`, `nClusters` or `nProbe` is negative (Issue #1493)
    /// or `name` starts with `_` (other than `_id`), which is reserved for
    /// system fields.
    #[php(defaults(
        nClusters = DEFAULT_IVF_N_CLUSTERS as i64,
        nProbe = DEFAULT_IVF_N_PROBE as i64,
        baseWeight = 1.0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_ivf_field(
        &self,
        name: String,
        dimension: i64,
        distance: Option<String>,
        nClusters: i64,
        nProbe: i64,
        embedder: Option<String>,
        baseWeight: f64,
        quantizer: Option<String>,
    ) -> PhpResult<()> {
        const CONTEXT: &str = "Schema::addIvfField";
        let dist_str = distance.unwrap_or_else(|| "cosine".to_string());
        let opt = IvfOption {
            dimension: unsigned_param(CONTEXT, "dimension", dimension)?,
            distance: parse_distance(&dist_str)?,
            n_clusters: unsigned_param(CONTEXT, "nClusters", nClusters)?,
            n_probe: unsigned_param(CONTEXT, "nProbe", nProbe)?,
            quantizer: parse_flat_ivf_quantizer(quantizer.as_deref())?,
            embedder,
            base_weight: baseWeight as f32,
            ..Default::default()
        };
        self.insert_field(name, FieldOption::Ivf(opt))
    }

    /// Add a multi-vector field holding a variable number of token vectors
    /// per document, for the late-interaction rescore (Issue #1351).
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `dimension` - Dimensionality of each token vector.
    /// * `distance` - `"cosine"` (default) or `"dot_product"`.
    /// * `embedder` - A token-level embedder registered via `addEmbedder`
    ///   (a `"candle_colbert"` one), which embeds text values and rescore
    ///   query text (default: none).
    /// * `storage` - On-disk element kind of the token vectors (Issue
    ///   #1346): `"f32"` (default, exact), `"f16"` (2x smaller), `"int8"`
    ///   (~4x smaller), `"binary"` (~32x smaller, 1 bit per element;
    ///   requires `"cosine"`).
    /// * `poolFactor` - Token pooling (Issue #1346): each document keeps
    ///   about `1 / poolFactor` of its token vectors (default 1, all).
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if `name` starts with `_` (other than `_id`), if
    /// `dimension` is not positive, if `distance` is neither cosine nor
    /// dot_product, if `storage` is not a known kind, or if `poolFactor`
    /// is not positive.
    pub fn add_multi_vector_field(
        &self,
        name: String,
        dimension: i64,
        distance: Option<String>,
        embedder: Option<String>,
        storage: Option<String>,
        poolFactor: Option<i64>,
    ) -> PhpResult<()> {
        // A negative dimension (or pool factor) is rejected by `validate`
        // like 0.
        let dimension = usize::try_from(dimension).unwrap_or(0);
        let poolFactor = u32::try_from(poolFactor.unwrap_or(1)).unwrap_or(0);
        let mut opt = MultiVectorOption::new(dimension)
            .distance(parse_distance(distance.as_deref().unwrap_or("cosine"))?)
            .storage(parse_multi_vector_storage(
                storage.as_deref().unwrap_or("f32"),
            )?)
            .pool_factor(poolFactor);
        opt.embedder = embedder;
        opt.validate(&name).map_err(laurus_err)?;
        self.insert_field(name, FieldOption::MultiVector(opt))
    }

    /// Register a named embedder definition in the schema.
    ///
    /// The `config` array must have a `"type"` key selecting the backend:
    ///
    /// | type               | required keys | optional keys                                  | feature flag            |
    /// |--------------------|---------------|------------------------------------------------|-------------------------|
    /// | `"precomputed"`    | —             | —                                              | (always available)      |
    /// | `"candle_bert"`    | `"model"`     | —                                              | `embeddings-candle`     |
    /// | `"candle_clip"`    | `"model"`     | —                                              | `embeddings-multimodal` |
    /// | `"openai"`         | `"model"`     | —                                              | `embeddings-openai`     |
    /// | `"candle_colbert"` | `"model"`     | `"revision"`, `"query_maxlen"`, `"doc_maxlen"` | `embeddings-candle`     |
    ///
    /// `"candle_colbert"` produces token vectors and only serves a
    /// multi-vector field (`addMultiVectorField`).
    ///
    /// # Arguments
    ///
    /// * `name` - Unique embedder name referenced from vector fields.
    /// * `config` - Associative array describing the embedder.
    ///
    /// # Errors
    ///
    /// Throws `\Exception` if the type is missing or unknown, or a required
    /// key is missing.
    pub fn add_embedder(&self, name: String, config: &ZendHashTable) -> PhpResult<()> {
        // The core definition's serde decides the accepted types and keys,
        // so every embedder type the engine knows is available here.
        let definition: EmbedderDefinition =
            serde_json::from_value(hashtable_to_json_value(config)?)
                .map_err(|e| format!("invalid embedder config: {e}"))?;
        self.inner.borrow_mut().embedders.insert(name, definition);
        Ok(())
    }

    /// Register a named custom analyzer definition in the schema.
    ///
    /// `tokenizer` is required; `charFilters`/`tokenFilters` are optional
    /// lists of components, applied in list order. Each is an associative
    /// array with a `"type"` key, using the same shape as the schema
    /// TOML/JSON format shared with `laurus-cli` and the other language
    /// bindings (see the "Analyzer components" tables in the API
    /// reference). Semantic validity of the registered name (e.g.
    /// referencing an analyzer from `addTextField` that was never
    /// registered) is checked when the schema is used to build an
    /// `Index`, not here.
    ///
    /// # Arguments
    ///
    /// * `name` - Unique analyzer name, referenced from `addTextField`'s
    ///   `analyzer` parameter.
    /// * `tokenizer` - Associative array describing the tokenizer.
    /// * `charFilters` - Optional sequential array of char-filter
    ///   definitions, applied to raw text before tokenization.
    /// * `tokenFilters` - Optional sequential array of token-filter
    ///   definitions, applied to the token stream after tokenization.
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if `name` is reserved for a built-in analyzer
    /// (`standard`, `keyword`, `english`, `simple`, `noop`), or if a
    /// component does not match a known shape.
    pub fn add_analyzer(
        &self,
        name: String,
        tokenizer: &ZendHashTable,
        charFilters: Option<&ZendHashTable>,
        tokenFilters: Option<&ZendHashTable>,
    ) -> PhpResult<()> {
        laurus::analysis::analyzer::registry::validate_analyzer_name(&name).map_err(laurus_err)?;
        let definition = AnalyzerDefinition {
            tokenizer: tokenizer_from_ht(tokenizer)?,
            char_filters: filter_list_from_ht(charFilters, "charFilters", char_filter_from_ht)?,
            token_filters: filter_list_from_ht(tokenFilters, "tokenFilters", token_filter_from_ht)?,
        };
        self.inner.borrow_mut().analyzers.insert(name, definition);
        Ok(())
    }

    /// Return the names of custom analyzers registered via `addAnalyzer`
    /// or loaded from TOML.
    pub fn analyzer_names(&self) -> Vec<String> {
        self.inner.borrow().analyzers.keys().cloned().collect()
    }

    /// Parse a schema from a TOML string, in the same format
    /// `laurus-cli create index --schema` accepts.
    ///
    /// # Arguments
    ///
    /// * `tomlStr` - Schema definition in TOML.
    ///
    /// # Errors
    ///
    /// Throws a PHP `ValueError` if `tomlStr` is not a valid schema.
    pub fn from_toml(tomlStr: String) -> PhpResult<Self> {
        let inner = Schema::from_toml(&tomlStr).map_err(laurus_err)?;
        Ok(Self {
            inner: RefCell::new(inner),
        })
    }

    /// Load a schema from a TOML file (see `fromToml`).
    ///
    /// # Arguments
    ///
    /// * `path` - Path to the TOML file.
    ///
    /// # Errors
    ///
    /// Throws a PHP `Exception` if the file cannot be read, or a
    /// `ValueError` if its content is not a valid schema.
    pub fn from_toml_file(path: String) -> PhpResult<Self> {
        let content = std::fs::read_to_string(&path).map_err(|e| io_err_with_path(&path, e))?;
        Self::from_toml(content)
    }

    /// Serialize this schema to a TOML string in the same format
    /// `laurus-cli` accepts.
    ///
    /// Tables are emitted in sorted key order, not insertion order, so
    /// compare round-tripped schemas by their parsed content rather than
    /// by raw text.
    ///
    /// # Errors
    ///
    /// Throws a PHP `ValueError` if the schema cannot be serialized.
    pub fn to_toml(&self) -> PhpResult<String> {
        self.inner.borrow().to_toml().map_err(laurus_err)
    }

    /// Write this schema to a TOML file (see `toToml`).
    ///
    /// # Arguments
    ///
    /// * `path` - Destination path; an existing file is overwritten.
    ///
    /// # Errors
    ///
    /// Throws a PHP `Exception` if the file cannot be written, or a
    /// `ValueError` if the schema cannot be serialized.
    pub fn to_toml_file(&self, path: String) -> PhpResult<()> {
        let content = self.to_toml()?;
        std::fs::write(&path, content).map_err(|e| io_err_with_path(&path, e))
    }

    /// Set the default fields used when no field is specified in a query.
    ///
    /// # Arguments
    ///
    /// * `fields` - Array of field name strings.
    pub fn set_default_fields(&self, fields: Vec<String>) {
        self.inner.borrow_mut().default_fields = fields;
    }

    /// Set the policy for fields that are not declared in this schema.
    ///
    /// Accepted values (case-insensitive): `"strict"`, `"dynamic"`,
    /// `"ignore"`. Behaviour:
    ///
    /// - `"strict"`: reject documents containing undeclared fields.
    /// - `"dynamic"` (default): infer a type for each undeclared field and
    ///   add it to the schema during ingestion. **Warning**: integer fields
    ///   silently truncate incoming float values (e.g. `3.14` → `3`).
    /// - `"ignore"`: silently drop undeclared fields.
    ///
    /// # Arguments
    ///
    /// * `policy` - One of `"strict"`, `"dynamic"`, `"ignore"`.
    ///
    /// # Errors
    ///
    /// Throws a PHP `Exception` if `policy` is not one of the accepted names.
    pub fn set_dynamic_field_policy(&self, policy: String) -> PhpResult<()> {
        let parsed = DynamicFieldPolicy::from_str(&policy)
            .map_err(|e| PhpException::from_message(e.to_string()))?;
        self.inner.borrow_mut().dynamic_field_policy = parsed;
        Ok(())
    }

    /// Return the currently configured dynamic field policy as a lowercase
    /// string (`"strict"` / `"dynamic"` / `"ignore"`).
    pub fn dynamic_field_policy(&self) -> String {
        match self.inner.borrow().dynamic_field_policy {
            DynamicFieldPolicy::Strict => "strict".to_string(),
            DynamicFieldPolicy::Dynamic => "dynamic".to_string(),
            DynamicFieldPolicy::Ignore => "ignore".to_string(),
        }
    }

    /// Return the list of field names defined in this schema.
    pub fn field_names(&self) -> Vec<String> {
        self.inner.borrow().fields.keys().cloned().collect()
    }

    /// Return a string representation of this schema.
    pub fn __to_string(&self) -> String {
        format!(
            "Schema(fields={:?})",
            self.inner.borrow().fields.keys().collect::<Vec<_>>()
        )
    }
}

impl PhpSchema {
    /// Insert a field after rejecting a name reserved for system fields.
    fn insert_field(&self, name: String, option: FieldOption) -> PhpResult<()> {
        laurus::validate_field_name(&name).map_err(laurus_err)?;
        self.inner.borrow_mut().fields.insert(name, option);
        Ok(())
    }
}
