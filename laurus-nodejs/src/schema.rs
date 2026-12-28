//! Node.js wrapper for the Laurus [`Schema`] type.

use std::str::FromStr;

use laurus::vector::core::field::{
    DEFAULT_HNSW_EF_CONSTRUCTION, DEFAULT_HNSW_M, DEFAULT_IVF_N_CLUSTERS, DEFAULT_IVF_N_PROBE,
};
use laurus::{
    AnalyzerDefinition, BooleanOption, BytesOption, CharFilterConfig, DateTimeOption,
    DistanceMetric, DynamicFieldPolicy, EmbedderDefinition, FieldOption, FlatOption, FloatOption,
    Geo3dOption, GeoOption, HnswOption, IntegerOption, IvfOption, MultiVectorOption,
    MultiVectorStorage, QuantizationMethod, RerankStorageKind, Schema, TextOption,
    TokenFilterConfig, TokenizerConfig,
};
use napi::bindgen_prelude::*;
use napi_derive::napi;

use crate::convert::{optional_unsigned_param, unsigned_param};
use crate::errors::laurus_err;
use crate::json::Json;

/// Parse a distance metric string into [`DistanceMetric`].
///
/// # Arguments
///
/// * `s` - Distance metric name: "cosine", "euclidean", "dot_product"/"dot", "manhattan", "angular".
///
/// # Returns
///
/// The corresponding [`DistanceMetric`] variant.
fn parse_distance(s: &str) -> Result<DistanceMetric> {
    match s.to_lowercase().as_str() {
        "cosine" => Ok(DistanceMetric::Cosine),
        "euclidean" => Ok(DistanceMetric::Euclidean),
        "dot_product" | "dot" => Ok(DistanceMetric::DotProduct),
        "manhattan" => Ok(DistanceMetric::Manhattan),
        "angular" => Ok(DistanceMetric::Angular),
        other => Err(napi::Error::from_reason(format!(
            "Unknown distance metric: '{other}'. Valid: cosine, euclidean, dot_product, manhattan, angular"
        ))),
    }
}

/// Parse a multi-vector storage kind string into [`MultiVectorStorage`]
/// (Issue #1346).
///
/// # Arguments
///
/// * `s` - Storage kind name: "f32" (default, exact), "f16" (2x smaller),
///   "int8" (~4x smaller), "binary" (~32x smaller, cosine only).
///
/// # Returns
///
/// The corresponding [`MultiVectorStorage`] variant.
fn parse_multi_vector_storage(s: &str) -> Result<MultiVectorStorage> {
    match s.to_lowercase().as_str() {
        "f32" => Ok(MultiVectorStorage::F32),
        "f16" => Ok(MultiVectorStorage::F16),
        "int8" => Ok(MultiVectorStorage::Int8),
        "binary" => Ok(MultiVectorStorage::Binary),
        other => Err(napi::Error::from_reason(format!(
            "Unknown multi-vector storage: '{other}'. Valid: f32, f16, int8, binary"
        ))),
    }
}

/// Parse a quantizer name plus optional `subvectorCount` into a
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
) -> Result<QuantizationMethod> {
    let reject_subvector_count = || {
        napi::Error::from_reason(
            "subvectorCount is only valid with quantizer='product_quantization'",
        )
    };
    match name.map(|s| s.to_lowercase()).as_deref() {
        None | Some("scalar_8bit") | Some("scalar") => {
            if subvector_count.is_some() {
                return Err(reject_subvector_count());
            }
            Ok(QuantizationMethod::Scalar8Bit)
        }
        Some("float16") => {
            if subvector_count.is_some() {
                return Err(reject_subvector_count());
            }
            Ok(QuantizationMethod::Float16)
        }
        Some("product_quantization") | Some("pq") => {
            let subvector_count = subvector_count.ok_or_else(|| {
                napi::Error::from_reason(
                    "quantizer='product_quantization' requires subvectorCount \
                     (must divide the field dimension)",
                )
            })?;
            Ok(QuantizationMethod::ProductQuantization { subvector_count })
        }
        Some(other) => Err(napi::Error::from_reason(format!(
            "Unknown quantizer: '{other}'. Valid: scalar_8bit, float16, product_quantization"
        ))),
    }
}

/// Parse the `quantizer` of a Flat or IVF field.
///
/// Accepts the same names as [`parse_quantizer`] except product
/// quantization, which only HNSW fields support (Issue #1457); Flat and
/// IVF take no `subvectorCount`.
fn parse_flat_ivf_quantizer(name: Option<&str>) -> Result<QuantizationMethod> {
    match name.map(|s| s.to_lowercase()).as_deref() {
        Some("product_quantization") | Some("pq") => Err(napi::Error::from_reason(
            "quantizer='product_quantization' is only supported by HNSW fields \
             (addHnswField); use scalar_8bit or float16",
        )),
        _ => parse_quantizer(name, None),
    }
}

/// Parse a rerank-storage name into an optional [`RerankStorageKind`].
///
/// `None` (the default) keeps the Stage-1 int8-only segment; `"f32"`
/// enables the Stage-2 full-precision rerank sidecar (`*.hnsw.f32`).
fn parse_rerank_storage(name: Option<&str>) -> Result<Option<RerankStorageKind>> {
    match name.map(|s| s.to_lowercase()).as_deref() {
        None => Ok(None),
        Some("f32") => Ok(Some(RerankStorageKind::F32)),
        Some(other) => Err(napi::Error::from_reason(format!(
            "Unknown rerank_storage: '{other}'. Valid: f32"
        ))),
    }
}

/// Schema builder for defining index fields and embedders.
///
/// ## Example
///
/// ```javascript
/// const { Schema } = require("laurus-nodejs");
///
/// const schema = new Schema();
/// schema.addTextField("title");
/// schema.addHnswField("embedding", 384, "cosine");
/// schema.addIntegerField("year");
/// schema.setDefaultFields(["title"]);
/// ```
#[napi(js_name = "Schema")]
pub struct JsSchema {
    pub(crate) inner: Schema,
}

#[napi]
impl JsSchema {
    /// Create a new empty schema.
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: Schema::new(),
        }
    }

    /// Add a full-text searchable text field.
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `stored` - Whether the original value is retrievable (default `true`).
    /// * `indexed` - Whether the field is searchable (default `true`).
    /// * `term_vectors` - Whether term positions are stored, required by
    ///   phrase and span queries over this field (default `true`).
    /// * `docValues` - Whether the value is also copied into DocValues,
    ///   the column-oriented store sort/facet/aggregation read from
    ///   (default `true`). Takes effect only when `stored` is also `true`.
    /// * `analyzer` - Optional analyzer name. For parameter-less built-ins
    ///   (`"standard"`, `"english"`, `"keyword"`, `"simple"`, `"noop"`)
    ///   pass the name directly. For parameterized presets such as the
    ///   Japanese analyzer (which requires a Lindera dictionary path),
    ///   register a custom analyzer via `addAnalyzer` and reference it
    ///   here by name.
    /// * `multiValued` - When `true`, the field accepts arrays of strings;
    ///   a term query matches if any element contains the term, and a
    ///   phrase query never spans two elements (Lucene-style). Default
    ///   `false`. Appended after `analyzer` so existing positional callers
    ///   keep working.
    /// * `positionIncrementGap` - Positions skipped between the elements of
    ///   a multi-valued field, so a phrase needs a slop of at least this
    ///   value to cross an element boundary (default 100; `0` numbers the
    ///   elements as if concatenated). Ignored unless `multiValued` is
    ///   `true`.
    /// * `highlightOffsets` - When `true`, the field's tokens are stored for
    ///   highlighting, so a search highlights it without analyzing each
    ///   hit's text again, with the same highlights, at the cost of index
    ///   space (default `false`). Takes effect only when `indexed` and
    ///   `stored` are both `true`. Appended after `positionIncrementGap` so
    ///   earlier positional callers keep working.
    /// * `readings` - When `true`, the field records how its terms are read,
    ///   as its analyzer gives their readings (a Lindera tokenizer with
    ///   `reading` set, registered via `addAnalyzer`), so that spell
    ///   correction can suggest the terms that read as a typed word does,
    ///   at the cost of index space (default `false`). Takes effect only
    ///   when `indexed` is `true`. Appended last so existing positional
    ///   callers keep working.
    ///
    /// # Errors
    ///
    /// Throws if `name` starts with `_` (other than `_id`), which is
    /// reserved for system fields, and an `InvalidArg` error if
    /// `positionIncrementGap` is not an integer from 0 to 4294967295.
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn add_text_field(
        &mut self,
        name: String,
        stored: Option<bool>,
        indexed: Option<bool>,
        term_vectors: Option<bool>,
        doc_values: Option<bool>,
        analyzer: Option<String>,
        multi_valued: Option<bool>,
        position_increment_gap: Option<f64>,
        highlight_offsets: Option<bool>,
        readings: Option<bool>,
    ) -> Result<()> {
        let position_increment_gap = optional_unsigned_param(
            "Schema.addTextField",
            "positionIncrementGap",
            position_increment_gap,
        )?;
        self.insert_field(
            name,
            FieldOption::Text(TextOption {
                indexed: indexed.unwrap_or(true),
                stored: stored.unwrap_or(true),
                multi_valued: multi_valued.unwrap_or(false),
                position_increment_gap: position_increment_gap
                    .unwrap_or(laurus::lexical::core::field::DEFAULT_POSITION_INCREMENT_GAP),
                term_vectors: term_vectors.unwrap_or(true),
                doc_values: doc_values.unwrap_or(true),
                highlight_offsets: highlight_offsets.unwrap_or(false),
                readings: readings.unwrap_or(false),
                analyzer: analyzer.map(laurus::AnalyzerSpec::Named),
            }),
        )
    }

    /// Add an integer (i64) field.
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `stored` - Whether the value is retrievable (default `true`).
    /// * `indexed` - Whether the field is searchable (default `true`).
    /// * `multi_valued` - When `true`, the field accepts arrays of integers
    ///   and range queries match if any value satisfies the predicate
    ///   (Lucene-style "any match"). Default `false`.
    /// * `docValues` - Whether the value is also copied into DocValues
    ///   (default `true`). Takes effect only when `stored` is also `true`.
    ///
    /// # Errors
    ///
    /// Throws if `name` starts with `_` (other than `_id`), which is
    /// reserved for system fields.
    #[napi]
    pub fn add_integer_field(
        &mut self,
        name: String,
        stored: Option<bool>,
        indexed: Option<bool>,
        multi_valued: Option<bool>,
        doc_values: Option<bool>,
    ) -> Result<()> {
        self.insert_field(
            name,
            FieldOption::Integer(IntegerOption {
                indexed: indexed.unwrap_or(true),
                stored: stored.unwrap_or(true),
                multi_valued: multi_valued.unwrap_or(false),
                doc_values: doc_values.unwrap_or(true),
            }),
        )
    }

    /// Add a float (f64) field.
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `stored` - Whether the value is retrievable (default `true`).
    /// * `indexed` - Whether the field is searchable (default `true`).
    /// * `multi_valued` - When `true`, the field accepts arrays of floats
    ///   and range queries match if any value satisfies the predicate
    ///   (Lucene-style "any match"). Default `false`.
    /// * `docValues` - Whether the value is also copied into DocValues
    ///   (default `true`). Takes effect only when `stored` is also `true`.
    ///
    /// # Errors
    ///
    /// Throws if `name` starts with `_` (other than `_id`), which is
    /// reserved for system fields.
    #[napi]
    pub fn add_float_field(
        &mut self,
        name: String,
        stored: Option<bool>,
        indexed: Option<bool>,
        multi_valued: Option<bool>,
        doc_values: Option<bool>,
    ) -> Result<()> {
        self.insert_field(
            name,
            FieldOption::Float(FloatOption {
                indexed: indexed.unwrap_or(true),
                stored: stored.unwrap_or(true),
                multi_valued: multi_valued.unwrap_or(false),
                doc_values: doc_values.unwrap_or(true),
            }),
        )
    }

    /// Add a boolean field.
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `stored` - Whether the value is retrievable (default `true`).
    /// * `indexed` - Whether the field is searchable (default `true`).
    /// * `multiValued` - When `true`, the field accepts arrays of booleans
    ///   and a term query / DSL `flags:true` matches if any element is
    ///   `true` (Lucene-style "any match"). Default `false`.
    /// * `docValues` - Whether the value is also copied into DocValues
    ///   (default `true`). Takes effect only when `stored` is also `true`.
    ///
    /// # Errors
    ///
    /// Throws if `name` starts with `_` (other than `_id`), which is
    /// reserved for system fields.
    #[napi]
    pub fn add_boolean_field(
        &mut self,
        name: String,
        stored: Option<bool>,
        indexed: Option<bool>,
        multi_valued: Option<bool>,
        doc_values: Option<bool>,
    ) -> Result<()> {
        self.insert_field(
            name,
            FieldOption::Boolean(BooleanOption {
                indexed: indexed.unwrap_or(true),
                stored: stored.unwrap_or(true),
                multi_valued: multi_valued.unwrap_or(false),
                doc_values: doc_values.unwrap_or(true),
            }),
        )
    }

    /// Add a date/time field.
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `stored` - Whether the value is retrievable (default `true`).
    /// * `indexed` - Whether the field is searchable (default `true`).
    /// * `multiValued` - When `true`, the field accepts arrays of RFC 3339
    ///   strings and range queries match if any instant satisfies the
    ///   predicate (Lucene-style "any match"). Default `false`.
    /// * `docValues` - Whether the value is also copied into DocValues
    ///   (default `true`). Takes effect only when `stored` is also `true`.
    ///
    /// # Errors
    ///
    /// Throws if `name` starts with `_` (other than `_id`), which is
    /// reserved for system fields.
    #[napi]
    pub fn add_datetime_field(
        &mut self,
        name: String,
        stored: Option<bool>,
        indexed: Option<bool>,
        multi_valued: Option<bool>,
        doc_values: Option<bool>,
    ) -> Result<()> {
        self.insert_field(
            name,
            FieldOption::DateTime(DateTimeOption {
                indexed: indexed.unwrap_or(true),
                stored: stored.unwrap_or(true),
                multi_valued: multi_valued.unwrap_or(false),
                doc_values: doc_values.unwrap_or(true),
            }),
        )
    }

    /// Add a geographic coordinate field (latitude, longitude).
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `stored` - Whether the value is retrievable (default `true`).
    /// * `indexed` - Whether the field is searchable (default `true`).
    /// * `multiValued` - When `true`, the field accepts arrays of
    ///   `{ lat, lon }` objects and distance / bounding-box queries match if
    ///   any point satisfies the predicate (Lucene-style "any match"),
    ///   scoring the document by its closest point. Default `false`.
    /// * `docValues` - Whether the value is also copied into DocValues
    ///   (default `true`). Takes effect only when `stored` is also `true`.
    ///
    /// # Errors
    ///
    /// Throws if `name` starts with `_` (other than `_id`), which is
    /// reserved for system fields.
    #[napi]
    pub fn add_geo_field(
        &mut self,
        name: String,
        stored: Option<bool>,
        indexed: Option<bool>,
        multi_valued: Option<bool>,
        doc_values: Option<bool>,
    ) -> Result<()> {
        self.insert_field(
            name,
            FieldOption::Geo(GeoOption {
                indexed: indexed.unwrap_or(true),
                stored: stored.unwrap_or(true),
                multi_valued: multi_valued.unwrap_or(false),
                doc_values: doc_values.unwrap_or(true),
            }),
        )
    }

    /// Add a 3D ECEF Cartesian point field (x, y, z in meters).
    ///
    /// Values are submitted as a `{ x, y, z }` JSON object and are queryable
    /// via `Geo3dDistanceQuery`, `Geo3dBoundingBoxQuery`,
    /// `Geo3dNearestQuery`, `Geo3dPolylineQuery` and `Geo3dPolygonQuery`
    /// (passed through `SearchRequest.setLexicalGeo3d*` setters). See the
    /// conceptual docs at `docs/src/concepts/geo3d.md`.
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `stored` - Whether the value is retrievable (default `true`).
    /// * `indexed` - Whether the field is searchable (default `true`).
    /// * `multiValued` - When `true`, the field accepts arrays of
    ///   `{ x, y, z }` objects and the geo3d queries match if any point
    ///   satisfies the predicate (Lucene-style "any match"), scoring the
    ///   document by its closest point. Default `false`.
    /// * `docValues` - Whether the value is also copied into DocValues
    ///   (default `true`). Takes effect only when `stored` is also `true`.
    ///
    /// # Errors
    ///
    /// Throws if `name` starts with `_` (other than `_id`), which is
    /// reserved for system fields.
    #[napi(js_name = "addGeo3dField")]
    pub fn add_geo3d_field(
        &mut self,
        name: String,
        stored: Option<bool>,
        indexed: Option<bool>,
        multi_valued: Option<bool>,
        doc_values: Option<bool>,
    ) -> Result<()> {
        self.insert_field(
            name,
            FieldOption::Geo3d(Geo3dOption {
                indexed: indexed.unwrap_or(true),
                stored: stored.unwrap_or(true),
                multi_valued: multi_valued.unwrap_or(false),
                doc_values: doc_values.unwrap_or(true),
            }),
        )
    }

    /// Add a binary data field.
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `stored` - Whether the value is retrievable (default `true`).
    /// * `multiValued` - When `true`, the field accepts arrays of binary
    ///   values (each with its own optional MIME type). Default `false`.
    ///
    /// # Errors
    ///
    /// Throws if `name` starts with `_` (other than `_id`), which is
    /// reserved for system fields.
    #[napi]
    pub fn add_bytes_field(
        &mut self,
        name: String,
        stored: Option<bool>,
        multi_valued: Option<bool>,
    ) -> Result<()> {
        self.insert_field(
            name,
            FieldOption::Bytes(BytesOption {
                stored: stored.unwrap_or(true),
                multi_valued: multi_valued.unwrap_or(false),
            }),
        )
    }

    /// Add an HNSW approximate nearest-neighbor vector index field.
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `dimension` - Vector dimensionality.
    /// * `distance` - Distance metric — "cosine" (default), "euclidean", "dot_product".
    /// * `m` - HNSW branching factor (default 16).
    /// * `ef_construction` - Build-time expansion factor (default 200).
    /// * `defaultEfSearch` - Schema-level default for the search-time
    ///   `ef_search` candidate-list size (Issue #644). When omitted, the
    ///   searcher uses twice the larger of `ef_construction` and 50 (400
    ///   with the default of 200). Per-query overrides via the search
    ///   request still take precedence.
    /// * `embedder` - Optional embedder name registered via `addEmbedder`.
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
    /// Throws if `name` starts with `_` (other than `_id`), which is
    /// reserved for system fields; if `distance`, `quantizer` or
    /// `rerankStorage` is not a known name; or if `subvectorCount` is
    /// missing for "product_quantization" or given for another quantizer.
    /// Throws an `InvalidArg` error if `dimension`, `m`, `efConstruction`,
    /// `defaultEfSearch` or `subvectorCount` is not an integer from 0 to
    /// 4294967295.
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn add_hnsw_field(
        &mut self,
        name: String,
        dimension: f64,
        distance: Option<String>,
        m: Option<f64>,
        ef_construction: Option<f64>,
        default_ef_search: Option<f64>,
        embedder: Option<String>,
        quantizer: Option<String>,
        subvector_count: Option<f64>,
        rerank_storage: Option<String>,
        pq_codebook_path: Option<String>,
        base_weight: Option<f64>,
    ) -> Result<()> {
        const CONTEXT: &str = "Schema.addHnswField";
        let dimension = unsigned_param(CONTEXT, "dimension", dimension)?;
        let m = optional_unsigned_param(CONTEXT, "m", m)?;
        let ef_construction = optional_unsigned_param(CONTEXT, "efConstruction", ef_construction)?;
        let default_ef_search =
            optional_unsigned_param(CONTEXT, "defaultEfSearch", default_ef_search)?;
        let subvector_count = optional_unsigned_param(CONTEXT, "subvectorCount", subvector_count)?;
        let opt = HnswOption {
            dimension: dimension as usize,
            distance: parse_distance(distance.as_deref().unwrap_or("cosine"))?,
            m: m.map_or(DEFAULT_HNSW_M, |m| m as usize),
            ef_construction: ef_construction.map_or(DEFAULT_HNSW_EF_CONSTRUCTION, |ef| ef as usize),
            default_ef_search: default_ef_search.map(|v| v as usize),
            quantizer: parse_quantizer(quantizer.as_deref(), subvector_count.map(|v| v as usize))?,
            rerank_storage: parse_rerank_storage(rerank_storage.as_deref())?,
            embedder,
            pq_codebook_path,
            base_weight: base_weight.unwrap_or(1.0) as f32,
        };
        self.insert_field(name, FieldOption::Hnsw(opt))
    }

    /// Add a flat (brute-force) vector index field.
    ///
    /// # Arguments
    ///
    /// * `name` - Field name.
    /// * `dimension` - Vector dimensionality.
    /// * `distance` - Distance metric — "cosine" (default), "euclidean", "dot_product".
    /// * `embedder` - Optional embedder name registered via `addEmbedder`.
    /// * `baseWeight` - This field's relative scoring priority when
    ///   searched alongside other vector fields (Issue #1084). Defaults to
    ///   1.0. See `addHnswField` for the full contract.
    /// * `quantizer` - Vector quantizer — "scalar_8bit" (default) or
    ///   "float16" (IEEE half precision, 2 bytes per dimension).
    ///   "product_quantization" is HNSW-only and throws here.
    ///
    /// # Errors
    ///
    /// Throws if `name` starts with `_` (other than `_id`), which is
    /// reserved for system fields, if `distance` or `quantizer` is not a
    /// known name, or if `quantizer` is "product_quantization". Throws an
    /// `InvalidArg` error if `dimension` is not an integer from 0 to
    /// 4294967295.
    #[napi]
    pub fn add_flat_field(
        &mut self,
        name: String,
        dimension: f64,
        distance: Option<String>,
        embedder: Option<String>,
        base_weight: Option<f64>,
        quantizer: Option<String>,
    ) -> Result<()> {
        let dimension = unsigned_param("Schema.addFlatField", "dimension", dimension)?;
        let opt = FlatOption {
            dimension: dimension as usize,
            distance: parse_distance(distance.as_deref().unwrap_or("cosine"))?,
            quantizer: parse_flat_ivf_quantizer(quantizer.as_deref())?,
            embedder,
            base_weight: base_weight.unwrap_or(1.0) as f32,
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
    /// * `distance` - Distance metric — "cosine" (default), "euclidean", "dot_product".
    /// * `n_clusters` - Number of Voronoi clusters (default 100).
    /// * `n_probe` - Least number of clusters to probe at search time (default 1).
    /// * `embedder` - Optional embedder name registered via `addEmbedder`.
    /// * `baseWeight` - This field's relative scoring priority when
    ///   searched alongside other vector fields (Issue #1084). Defaults to
    ///   1.0. See `addHnswField` for the full contract.
    /// * `quantizer` - Vector quantizer — "scalar_8bit" (default) or
    ///   "float16" (IEEE half precision, 2 bytes per dimension).
    ///   "product_quantization" is HNSW-only and throws here.
    ///
    /// # Errors
    ///
    /// Throws if `name` starts with `_` (other than `_id`), which is
    /// reserved for system fields, if `distance` or `quantizer` is not a
    /// known name, or if `quantizer` is "product_quantization". Throws an
    /// `InvalidArg` error if `dimension`, `nClusters` or `nProbe` is not an
    /// integer from 0 to 4294967295.
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn add_ivf_field(
        &mut self,
        name: String,
        dimension: f64,
        distance: Option<String>,
        n_clusters: Option<f64>,
        n_probe: Option<f64>,
        embedder: Option<String>,
        base_weight: Option<f64>,
        quantizer: Option<String>,
    ) -> Result<()> {
        const CONTEXT: &str = "Schema.addIvfField";
        let dimension = unsigned_param(CONTEXT, "dimension", dimension)?;
        let n_clusters = optional_unsigned_param(CONTEXT, "nClusters", n_clusters)?;
        let n_probe = optional_unsigned_param(CONTEXT, "nProbe", n_probe)?;
        let opt = IvfOption {
            dimension: dimension as usize,
            distance: parse_distance(distance.as_deref().unwrap_or("cosine"))?,
            n_clusters: n_clusters.map_or(DEFAULT_IVF_N_CLUSTERS, |n| n as usize),
            n_probe: n_probe.map_or(DEFAULT_IVF_N_PROBE, |n| n as usize),
            quantizer: parse_flat_ivf_quantizer(quantizer.as_deref())?,
            embedder,
            base_weight: base_weight.unwrap_or(1.0) as f32,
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
    /// * `distance` - "cosine" (default) or "dot_product".
    /// * `embedder` - Optional token-level embedder registered via
    ///   `addEmbedder` (a "candle_colbert" one), which embeds text values
    ///   and rescore query text.
    /// * `storage` - On-disk element kind of the token vectors (Issue
    ///   #1346): "f32" (default, exact), "f16" (2x smaller), "int8" (~4x
    ///   smaller), "binary" (~32x smaller, 1 bit per element; requires
    ///   "cosine").
    /// * `pool_factor` - Token pooling (Issue #1346): each document keeps
    ///   about `1 / pool_factor` of its token vectors (default 1, all).
    ///
    /// # Errors
    ///
    /// Throws if `name` starts with `_` (other than `_id`), if `dimension`
    /// is 0, if `distance` is neither cosine nor dot_product, if `storage`
    /// is not a known kind, or if `pool_factor` is 0. Throws an
    /// `InvalidArg` error if `dimension` or `poolFactor` is not an integer
    /// from 0 to 4294967295.
    #[napi]
    pub fn add_multi_vector_field(
        &mut self,
        name: String,
        dimension: f64,
        distance: Option<String>,
        embedder: Option<String>,
        storage: Option<String>,
        pool_factor: Option<f64>,
    ) -> Result<()> {
        const CONTEXT: &str = "Schema.addMultiVectorField";
        let dimension = unsigned_param(CONTEXT, "dimension", dimension)?;
        let pool_factor = optional_unsigned_param(CONTEXT, "poolFactor", pool_factor)?;
        let mut opt = MultiVectorOption::new(dimension as usize)
            .distance(parse_distance(distance.as_deref().unwrap_or("cosine"))?)
            .storage(parse_multi_vector_storage(
                storage.as_deref().unwrap_or("f32"),
            )?)
            .pool_factor(pool_factor.unwrap_or(1));
        opt.embedder = embedder;
        opt.validate(&name).map_err(laurus_err)?;
        self.insert_field(name, FieldOption::MultiVector(opt))
    }

    /// Register a named embedder definition in the schema.
    ///
    /// The embedder can then be referenced by name from a vector field's
    /// `embedder` argument (e.g.
    /// `addHnswField("embedding", 384, "cosine", undefined, undefined, undefined, "my-bert")`).
    ///
    /// The `config` object must have a `type` key selecting the backend:
    ///
    /// | type             | required keys | optional keys                            | feature flag            |
    /// |------------------|---------------|------------------------------------------|-------------------------|
    /// | "precomputed"    | —             | —                                        | (always available)      |
    /// | "candle_bert"    | "model"       | —                                        | `embeddings-candle`     |
    /// | "candle_clip"    | "model"       | —                                        | `embeddings-multimodal` |
    /// | "openai"         | "model"       | —                                        | `embeddings-openai`     |
    /// | "candle_colbert" | "model"       | "revision", "query_maxlen", "doc_maxlen" | `embeddings-candle`     |
    ///
    /// "candle_colbert" produces token vectors and only serves a
    /// multi-vector field (`addMultiVectorField`).
    ///
    /// # Arguments
    ///
    /// * `name` - Unique embedder name referenced from vector fields.
    /// * `config` - Object describing the embedder, e.g.
    ///     `{ type: "candle_bert", model: "sentence-transformers/all-MiniLM-L6-v2" }`.
    ///
    /// # Errors
    ///
    /// Throws if `config` is not an object, has no or an unknown `type`, or
    /// lacks a required key. Only the object's own enumerable keys are
    /// read, as `JSON.stringify` writes them: a key it only inherits is
    /// neither read nor refused (Issue #2014).
    #[napi]
    pub fn add_embedder(
        &mut self,
        name: String,
        #[napi(ts_arg_type = "any")] config: Json,
    ) -> Result<()> {
        let config = config.into_inner();
        if !config.is_object() {
            return Err(napi::Error::from_reason(
                "embedder config must be an object, e.g. { type: \"candle_bert\", model: \"...\" }",
            ));
        }
        // The core definition's serde decides the accepted types and keys,
        // so every embedder type the engine knows is available here.
        let definition: EmbedderDefinition = serde_json::from_value(config)
            .map_err(|e| napi::Error::from_reason(format!("invalid embedder config: {e}")))?;
        self.inner.embedders.insert(name, definition);
        Ok(())
    }

    /// Register a custom analyzer definition, composed of a required
    /// tokenizer plus optional char/token filter chains.
    ///
    /// Each of `tokenizer`/`charFilters[i]`/`tokenFilters[i]` uses the same
    /// `{ type: "...", ... }` shape as the schema TOML/JSON format (keys
    /// stay snake_case, matching the wire format shared with the other
    /// bindings and `laurus-cli`). Only each object's own enumerable keys
    /// are read, as `JSON.stringify` writes them: a key it only inherits is
    /// neither read nor refused (Issue #2014).
    ///
    /// # Arguments
    ///
    /// * `name` - Unique analyzer name, referenced from `addTextField`'s
    ///   `analyzer` option.
    /// * `tokenizer` - Tokenizer configuration, e.g.
    ///   `{ type: "ngram", min_gram: 3, max_gram: 3 }`.
    /// * `charFilters` - Optional char filters applied to raw text before
    ///   tokenization.
    /// * `tokenFilters` - Optional token filters applied to the token
    ///   stream after tokenization.
    ///
    /// # Errors
    ///
    /// Throws if `name` is reserved for a built-in analyzer (`standard`,
    /// `keyword`, `english`, `simple`, `noop`), or if `tokenizer` or any
    /// filter does not match a known component shape.
    #[napi]
    pub fn add_analyzer(
        &mut self,
        name: String,
        #[napi(ts_arg_type = "any")] tokenizer: Json,
        #[napi(ts_arg_type = "Array<any> | undefined | null")] char_filters: Option<Vec<Json>>,
        #[napi(ts_arg_type = "Array<any> | undefined | null")] token_filters: Option<Vec<Json>>,
    ) -> Result<()> {
        laurus::analysis::analyzer::registry::validate_analyzer_name(&name).map_err(laurus_err)?;
        let tokenizer: TokenizerConfig = serde_json::from_value(tokenizer.into_inner())
            .map_err(|e| napi::Error::from_reason(format!("invalid tokenizer: {e}")))?;
        let char_filters = char_filters
            .unwrap_or_default()
            .into_iter()
            .enumerate()
            .map(|(i, v)| -> Result<CharFilterConfig> {
                serde_json::from_value(v.into_inner())
                    .map_err(|e| napi::Error::from_reason(format!("invalid charFilters[{i}]: {e}")))
            })
            .collect::<Result<Vec<_>>>()?;
        let token_filters = token_filters
            .unwrap_or_default()
            .into_iter()
            .enumerate()
            .map(|(i, v)| -> Result<TokenFilterConfig> {
                serde_json::from_value(v.into_inner()).map_err(|e| {
                    napi::Error::from_reason(format!("invalid tokenFilters[{i}]: {e}"))
                })
            })
            .collect::<Result<Vec<_>>>()?;

        self.inner.analyzers.insert(
            name,
            AnalyzerDefinition {
                char_filters,
                tokenizer,
                token_filters,
            },
        );
        Ok(())
    }

    /// Return the names of custom analyzers registered in this schema, via
    /// `addAnalyzer` or loaded from TOML.
    #[napi]
    pub fn analyzer_names(&self) -> Vec<String> {
        self.inner.analyzers.keys().cloned().collect()
    }

    /// Parse a schema from a TOML string, using the same format accepted
    /// by `laurus-cli create index --schema`.
    ///
    /// # Errors
    ///
    /// Throws if the TOML is malformed or does not match the schema shape.
    #[napi(factory)]
    pub fn from_toml(toml_str: String) -> Result<Self> {
        let inner = Schema::from_toml(&toml_str).map_err(laurus_err)?;
        Ok(Self { inner })
    }

    /// Load a schema from a TOML file, e.g. one written by
    /// `laurus-cli create index --schema` or by `toTomlFile`.
    ///
    /// # Errors
    ///
    /// Throws if the file cannot be read, or its contents are not valid
    /// schema TOML.
    #[napi(factory)]
    pub fn from_toml_file(path: String) -> Result<Self> {
        let content = std::fs::read_to_string(&path)
            .map_err(|e| napi::Error::from_reason(format!("{path}: {e}")))?;
        let inner = Schema::from_toml(&content).map_err(laurus_err)?;
        Ok(Self { inner })
    }

    /// Serialize this schema to a TOML string, in the same format
    /// `laurus-cli create index --schema` accepts.
    #[napi]
    pub fn to_toml(&self) -> Result<String> {
        self.inner.to_toml().map_err(laurus_err)
    }

    /// Write this schema to a TOML file (see `toToml`).
    ///
    /// # Errors
    ///
    /// Throws if the file cannot be written.
    #[napi]
    pub fn to_toml_file(&self, path: String) -> Result<()> {
        let content = self.to_toml()?;
        std::fs::write(&path, content).map_err(|e| napi::Error::from_reason(format!("{path}: {e}")))
    }

    /// Set the default fields used when no field is specified in a query.
    ///
    /// # Arguments
    ///
    /// * `fields` - List of field names.
    #[napi]
    pub fn set_default_fields(&mut self, fields: Vec<String>) {
        self.inner.default_fields = fields;
    }

    /// Set the policy for fields that are not declared in this schema.
    ///
    /// Behaviour:
    /// - `"strict"`: reject documents containing undeclared fields.
    /// - `"dynamic"` (default): infer a type for each undeclared field and
    ///   add it to the schema during ingestion. **Warning**: integer fields
    ///   silently truncate incoming float values (e.g. `3.14` → `3`).
    /// - `"ignore"`: silently drop undeclared fields.
    ///
    /// # Arguments
    ///
    /// * `policy` - One of `"strict"`, `"dynamic"`, `"ignore"`
    ///   (case-insensitive).
    ///
    /// # Errors
    ///
    /// Throws a JavaScript `Error` if `policy` is not one of the accepted names.
    #[napi]
    pub fn set_dynamic_field_policy(&mut self, policy: String) -> Result<()> {
        let parsed =
            DynamicFieldPolicy::from_str(&policy).map_err(|e| Error::from_reason(e.to_string()))?;
        self.inner.dynamic_field_policy = parsed;
        Ok(())
    }

    /// Return the currently configured dynamic field policy as a lowercase
    /// string (`"strict"` / `"dynamic"` / `"ignore"`).
    #[napi]
    pub fn dynamic_field_policy(&self) -> String {
        match self.inner.dynamic_field_policy {
            DynamicFieldPolicy::Strict => "strict".to_string(),
            DynamicFieldPolicy::Dynamic => "dynamic".to_string(),
            DynamicFieldPolicy::Ignore => "ignore".to_string(),
        }
    }

    /// Return the list of field names defined in this schema.
    ///
    /// # Returns
    ///
    /// An array of field name strings.
    #[napi]
    pub fn field_names(&self) -> Vec<String> {
        self.inner.fields.keys().cloned().collect()
    }

    /// Return a string representation of this schema, listing the declared
    /// field names. Convenient for `console.log` / `String(schema)`.
    #[napi(js_name = "toString")]
    pub fn to_string_repr(&self) -> String {
        format!(
            "Schema(fields={:?})",
            self.inner.fields.keys().collect::<Vec<_>>()
        )
    }
}

impl JsSchema {
    /// Validate `name` against the reserved-name rule, then add the field.
    fn insert_field(&mut self, name: String, option: FieldOption) -> Result<()> {
        laurus::validate_field_name(&name).map_err(laurus_err)?;
        self.inner.fields.insert(name, option);
        Ok(())
    }
}
