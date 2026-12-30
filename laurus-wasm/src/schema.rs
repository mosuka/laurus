//! WASM wrapper for the Laurus [`Schema`] type.

use std::collections::HashMap;
use std::str::FromStr;
use std::sync::Arc;

use laurus::vector::core::field::{
    DEFAULT_HNSW_EF_CONSTRUCTION, DEFAULT_HNSW_M, DEFAULT_IVF_N_CLUSTERS, DEFAULT_IVF_N_PROBE,
};
use laurus::{
    Analyzer, AnalyzerDefinition, BooleanOption, BytesOption, CharFilterConfig, DateTimeOption,
    DistanceMetric, DynamicFieldPolicy, Embedder, EmbedderDefinition, FieldOption, FlatOption,
    FloatOption, Geo3dOption, GeoOption, HnswOption, IntegerOption, IvfOption, MultiVectorOption,
    MultiVectorStorage, QuantizationMethod, RerankStorageKind, Schema, TextOption,
    TokenFilterConfig, TokenizerConfig,
};
use wasm_bindgen::prelude::*;

use crate::analysis::WasmJapaneseAnalyzer;
use crate::convert::{optional_unsigned_param, own_keys_only, unsigned_param};
use crate::embedder::{JsCallbackEmbedder, JsTokenCallbackEmbedder};
use crate::errors::laurus_err;

/// Parse a distance metric string into [`DistanceMetric`].
///
/// # Arguments
///
/// * `s` - Distance metric name: "cosine", "euclidean", "dot_product"/"dot", "manhattan", "angular".
///
/// # Returns
///
/// The corresponding [`DistanceMetric`] variant.
fn parse_distance(s: &str) -> Result<DistanceMetric, JsValue> {
    match s.to_lowercase().as_str() {
        "cosine" => Ok(DistanceMetric::Cosine),
        "euclidean" => Ok(DistanceMetric::Euclidean),
        "dot_product" | "dot" => Ok(DistanceMetric::DotProduct),
        "manhattan" => Ok(DistanceMetric::Manhattan),
        "angular" => Ok(DistanceMetric::Angular),
        other => Err(JsValue::from_str(&format!(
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
fn parse_multi_vector_storage(s: &str) -> Result<MultiVectorStorage, JsValue> {
    match s.to_lowercase().as_str() {
        "f32" => Ok(MultiVectorStorage::F32),
        "f16" => Ok(MultiVectorStorage::F16),
        "int8" => Ok(MultiVectorStorage::Int8),
        "binary" => Ok(MultiVectorStorage::Binary),
        other => Err(JsValue::from_str(&format!(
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
) -> Result<QuantizationMethod, JsValue> {
    let reject_subvector_count =
        || JsValue::from_str("subvectorCount is only valid with quantizer='product_quantization'");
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
                JsValue::from_str(
                    "quantizer='product_quantization' requires subvectorCount \
                     (must divide the field dimension)",
                )
            })?;
            Ok(QuantizationMethod::ProductQuantization { subvector_count })
        }
        Some(other) => Err(JsValue::from_str(&format!(
            "Unknown quantizer: '{other}'. Valid: scalar_8bit, float16, product_quantization"
        ))),
    }
}

/// Parse the `quantizer` of a Flat or IVF field.
///
/// Accepts the same names as [`parse_quantizer`] except product
/// quantization, which only HNSW fields support (Issue #1457); Flat and
/// IVF take no `subvectorCount`.
fn parse_flat_ivf_quantizer(name: Option<&str>) -> Result<QuantizationMethod, JsValue> {
    match name.map(|s| s.to_lowercase()).as_deref() {
        Some("product_quantization") | Some("pq") => Err(JsValue::from_str(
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
fn parse_rerank_storage(name: Option<&str>) -> Result<Option<RerankStorageKind>, JsValue> {
    match name.map(|s| s.to_lowercase()).as_deref() {
        None => Ok(None),
        Some("f32") => Ok(Some(RerankStorageKind::F32)),
        Some(other) => Err(JsValue::from_str(&format!(
            "Unknown rerank_storage: '{other}'. Valid: f32"
        ))),
    }
}

/// Read the `embed` function of a callback embedder config.
///
/// # Arguments
///
/// * `config` - The `addEmbedder` config object.
/// * `signature` - The expected function shape, for the error message.
fn embed_function(config: &JsValue, signature: &str) -> Result<js_sys::Function, JsValue> {
    js_sys::Reflect::get(config, &JsValue::from_str("embed"))
        .ok()
        .and_then(|embed| embed.dyn_into::<js_sys::Function>().ok())
        .ok_or_else(|| {
            JsValue::from_str(&format!(
                "Callback embedder config must have an 'embed' function: {signature}"
            ))
        })
}

/// Fail if an `addEmbedder` config has a key its type does not take
/// (Issue #1700), as the other bindings' embedder definitions do.
///
/// The config holds a JS function, which serde cannot read, so its own
/// enumerable keys are checked instead.
///
/// # Arguments
///
/// * `config` - The `addEmbedder` config object.
/// * `embedder_type` - Its `type`, for the error message.
/// * `keys` - The keys that type takes, `type` included.
fn check_embedder_keys(
    config: &JsValue,
    embedder_type: &str,
    keys: &[&str],
) -> Result<(), JsValue> {
    // Not `dyn_ref`, which tests `instanceof Object` and so would refuse
    // an object without a prototype, as `own_keys_only`'s copy is.
    if !config.is_object() {
        return Err(JsValue::from_str("Embedder config must be an object"));
    }
    let object: &js_sys::Object = config.unchecked_ref();
    let unknown: Vec<String> = js_sys::Object::keys(object)
        .iter()
        .filter_map(|key| key.as_string())
        .filter(|key| !keys.contains(&key.as_str()))
        .map(|key| format!("`{key}`"))
        .collect();
    if unknown.is_empty() {
        return Ok(());
    }
    let expected: Vec<String> = keys.iter().map(|key| format!("`{key}`")).collect();
    Err(JsValue::from_str(&format!(
        "unknown key {} in a '{embedder_type}' embedder config, expected {}",
        unknown.join(", "),
        expected.join(", ")
    )))
}

/// The shape `addAnalyzerDefinition` takes, so that a key it does not
/// declare is an error (Issue #1700).
///
/// It is read from a [`serde_json::Value`] of the whole JS object, not
/// straight from the `JsValue`: serde-wasm-bindgen reads a struct by asking
/// for its declared keys only, so `deny_unknown_fields` would never see an
/// unknown one. A property set to `undefined` arrives as `null`. The
/// components stay `serde_json::Value`s here and are read into the core
/// types afterwards, each with its own error prefix.
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AnalyzerDefinitionInput {
    #[serde(default)]
    tokenizer: Option<serde_json::Value>,
    #[serde(default)]
    char_filters: Option<serde_json::Value>,
    #[serde(default)]
    token_filters: Option<serde_json::Value>,
}

impl AnalyzerDefinitionInput {
    /// Read `definition`, failing on a key the shape does not declare.
    ///
    /// # Errors
    ///
    /// Returns a JS error if `definition` is not an object, or has a key
    /// other than `tokenizer`, `charFilters` and `tokenFilters`.
    fn from_js(definition: JsValue) -> Result<Self, JsValue> {
        let value: serde_json::Value = serde_wasm_bindgen::from_value(definition)
            .map_err(|e| JsValue::from_str(&format!("invalid analyzer definition: {e}")))?;
        serde_json::from_value(value)
            .map_err(|e| JsValue::from_str(&format!("invalid analyzer definition: {e}")))
    }
}

/// Schema builder for defining index fields and embedders.
///
/// ```javascript
/// import { WasmSchema } from "laurus-wasm";
///
/// const schema = new WasmSchema();
/// schema.addTextField("title");
/// schema.addHnswField("embedding", 384);
/// schema.setDefaultFields(["title"]);
/// ```
#[wasm_bindgen(js_name = "Schema")]
#[derive(Clone)]
pub struct WasmSchema {
    pub(crate) inner: Schema,
    /// JS callback embedders registered via `addEmbedder({ type: "callback" })`
    /// or `addEmbedder({ type: "token_callback" })`. Stored separately
    /// because they can't be serialized into `EmbedderDefinition`.
    pub(crate) js_embedders: HashMap<String, Arc<dyn Embedder>>,
    /// Pre-constructed analyzers registered via `addAnalyzer(...)`.
    /// These are injected into the Engine at build time as runtime
    /// analyzers because they hold non-serializable state (e.g. a
    /// Lindera dictionary loaded from raw bytes).
    pub(crate) runtime_analyzers: HashMap<String, Arc<dyn Analyzer>>,
}

#[wasm_bindgen(js_class = "Schema")]
impl WasmSchema {
    /// A copy for `Index.create` and `Index.open`, which leave the caller's
    /// object as it is (Issue #2115).
    #[wasm_bindgen(js_name = "__copy", skip_typescript)]
    pub fn copy(&self) -> WasmSchema {
        self.clone()
    }

    /// Create a new empty schema.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: Schema::new(),
            js_embedders: HashMap::new(),
            runtime_analyzers: HashMap::new(),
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
    /// * `doc_values` - Whether the value is also copied into DocValues,
    ///   the column-oriented store sort/facet/aggregation read from
    ///   (default `true`). Takes effect only when `stored` is also `true`.
    /// * `analyzer` - Optional analyzer name. Pass a parameter-less
    ///   built-in directly: `"standard"`, `"english"`, `"keyword"`,
    ///   `"simple"`, `"noop"`. For the Japanese analyzer, build it
    ///   from raw IPADIC bytes via [`JapaneseAnalyzer.fromBytes`] and
    ///   register it on the schema via [`Schema.addAnalyzer`], then
    ///   reference it here by the registered name.
    ///
    /// [`JapaneseAnalyzer.fromBytes`]: crate::analysis::WasmJapaneseAnalyzer::from_bytes
    /// [`Schema.addAnalyzer`]: WasmSchema::add_analyzer
    /// * `multi_valued` - When `true`, the field accepts arrays of strings;
    ///   a term query matches if any element contains the term, and a
    ///   phrase query never spans two elements (Lucene-style). Default
    ///   `false`. Appended after `analyzer` so existing positional callers
    ///   keep working.
    /// * `position_increment_gap` - Positions skipped between the elements
    ///   of a multi-valued field, so a phrase needs a slop of at least this
    ///   value to cross an element boundary (default 100; `0` numbers the
    ///   elements as if concatenated). Ignored unless `multi_valued` is
    ///   `true`.
    /// * `highlight_offsets` - When `true`, the field's tokens are stored
    ///   for highlighting, so a search highlights it without analyzing each
    ///   hit's text again, with the same highlights, at the cost of index
    ///   space (default `false`). Takes effect only when `indexed` and
    ///   `stored` are both `true`. Appended after `position_increment_gap`
    ///   so earlier positional callers keep working.
    /// * `readings` - When `true`, the field records how its terms are read,
    ///   as its analyzer gives their readings (a Japanese analyzer built by
    ///   [`JapaneseAnalyzer.fromBytes`] with a `reading` field), so that
    ///   spell correction can suggest the terms that read as a typed word
    ///   does, at the cost of index space (default `false`). Takes effect
    ///   only when `indexed` is `true`. Appended last so existing positional
    ///   callers keep working.
    ///
    /// # Errors
    ///
    /// Throws if `name` starts with `_` (other than `_id`), which is
    /// reserved for system fields, or if `positionIncrementGap` is not an
    /// integer from 0 to 4294967295.
    #[wasm_bindgen(js_name = "addTextField")]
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
    ) -> Result<(), JsValue> {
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
    /// * `doc_values` - Whether the value is also copied into DocValues
    ///   (default `true`). Takes effect only when `stored` is also `true`.
    ///
    /// # Errors
    ///
    /// Throws if `name` starts with `_` (other than `_id`), which is
    /// reserved for system fields.
    #[wasm_bindgen(js_name = "addIntegerField")]
    pub fn add_integer_field(
        &mut self,
        name: String,
        stored: Option<bool>,
        indexed: Option<bool>,
        multi_valued: Option<bool>,
        doc_values: Option<bool>,
    ) -> Result<(), JsValue> {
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
    /// * `doc_values` - Whether the value is also copied into DocValues
    ///   (default `true`). Takes effect only when `stored` is also `true`.
    ///
    /// # Errors
    ///
    /// Throws if `name` starts with `_` (other than `_id`), which is
    /// reserved for system fields.
    #[wasm_bindgen(js_name = "addFloatField")]
    pub fn add_float_field(
        &mut self,
        name: String,
        stored: Option<bool>,
        indexed: Option<bool>,
        multi_valued: Option<bool>,
        doc_values: Option<bool>,
    ) -> Result<(), JsValue> {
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
    /// * `multi_valued` - When `true`, the field accepts arrays of booleans
    ///   and a term query / DSL `flags:true` matches if any element is
    ///   `true` (Lucene-style "any match"). Default `false`.
    /// * `doc_values` - Whether the value is also copied into DocValues
    ///   (default `true`). Takes effect only when `stored` is also `true`.
    ///
    /// # Errors
    ///
    /// Throws if `name` starts with `_` (other than `_id`), which is
    /// reserved for system fields.
    #[wasm_bindgen(js_name = "addBooleanField")]
    pub fn add_boolean_field(
        &mut self,
        name: String,
        stored: Option<bool>,
        indexed: Option<bool>,
        multi_valued: Option<bool>,
        doc_values: Option<bool>,
    ) -> Result<(), JsValue> {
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
    /// * `multi_valued` - When `true`, the field accepts arrays of RFC 3339
    ///   strings and range queries match if any instant satisfies the
    ///   predicate (Lucene-style "any match"). Default `false`.
    /// * `doc_values` - Whether the value is also copied into DocValues
    ///   (default `true`). Takes effect only when `stored` is also `true`.
    ///
    /// # Errors
    ///
    /// Throws if `name` starts with `_` (other than `_id`), which is
    /// reserved for system fields.
    #[wasm_bindgen(js_name = "addDatetimeField")]
    pub fn add_datetime_field(
        &mut self,
        name: String,
        stored: Option<bool>,
        indexed: Option<bool>,
        multi_valued: Option<bool>,
        doc_values: Option<bool>,
    ) -> Result<(), JsValue> {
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
    /// * `multi_valued` - When `true`, the field accepts arrays of
    ///   `{ lat, lon }` objects and distance / bounding-box queries match if
    ///   any point satisfies the predicate (Lucene-style "any match"),
    ///   scoring the document by its closest point. Default `false`.
    /// * `doc_values` - Whether the value is also copied into DocValues
    ///   (default `true`). Takes effect only when `stored` is also `true`.
    ///
    /// # Errors
    ///
    /// Throws if `name` starts with `_` (other than `_id`), which is
    /// reserved for system fields.
    #[wasm_bindgen(js_name = "addGeoField")]
    pub fn add_geo_field(
        &mut self,
        name: String,
        stored: Option<bool>,
        indexed: Option<bool>,
        multi_valued: Option<bool>,
        doc_values: Option<bool>,
    ) -> Result<(), JsValue> {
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
    /// Values are submitted as a `{ x, y, z }` JSON object and are
    /// queryable via `searchGeo3dDistance`, `searchGeo3dBoundingBox`,
    /// `searchGeo3dNearest`, `searchGeo3dPolyline` and `searchGeo3dPolygon`
    /// on `Index`. See the conceptual docs at `docs/src/concepts/geo3d.md`.
    ///
    /// * `multi_valued` - When `true`, the field accepts arrays of
    ///   `{ x, y, z }` objects and the geo3d queries match if any point
    ///   satisfies the predicate (Lucene-style "any match"), scoring the
    ///   document by its closest point. Default `false`.
    /// * `doc_values` - Whether the value is also copied into DocValues
    ///   (default `true`). Takes effect only when `stored` is also `true`.
    ///
    /// # Errors
    ///
    /// Throws if `name` starts with `_` (other than `_id`), which is
    /// reserved for system fields.
    #[wasm_bindgen(js_name = "addGeo3dField")]
    pub fn add_geo3d_field(
        &mut self,
        name: String,
        stored: Option<bool>,
        indexed: Option<bool>,
        multi_valued: Option<bool>,
        doc_values: Option<bool>,
    ) -> Result<(), JsValue> {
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
    /// * `multi_valued` - When `true`, the field accepts arrays of binary
    ///   values (each with its own optional MIME type). Default `false`.
    ///
    /// # Errors
    ///
    /// Throws if `name` starts with `_` (other than `_id`), which is
    /// reserved for system fields.
    #[wasm_bindgen(js_name = "addBytesField")]
    pub fn add_bytes_field(
        &mut self,
        name: String,
        stored: Option<bool>,
        multi_valued: Option<bool>,
    ) -> Result<(), JsValue> {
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
    /// * `distance` - Distance metric (default "cosine").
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
    /// `rerankStorage` is not a known value; or if `subvectorCount` is
    /// missing for "product_quantization" or supplied for another
    /// quantizer. Throws if `dimension`, `m`, `efConstruction`,
    /// `defaultEfSearch` or `subvectorCount` is not an integer from 0 to
    /// 4294967295.
    #[wasm_bindgen(js_name = "addHnswField")]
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
        base_weight: Option<f32>,
    ) -> Result<(), JsValue> {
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
            base_weight: base_weight.unwrap_or(1.0),
        };
        self.insert_field(name, FieldOption::Hnsw(opt))
    }

    /// Add a flat (brute-force) vector index field.
    ///
    /// # Arguments
    ///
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
    /// known name, or if `quantizer` is "product_quantization". Throws if
    /// `dimension` is not an integer from 0 to 4294967295.
    #[wasm_bindgen(js_name = "addFlatField")]
    pub fn add_flat_field(
        &mut self,
        name: String,
        dimension: f64,
        distance: Option<String>,
        embedder: Option<String>,
        base_weight: Option<f32>,
        quantizer: Option<String>,
    ) -> Result<(), JsValue> {
        let dimension = unsigned_param("Schema.addFlatField", "dimension", dimension)?;
        let opt = FlatOption {
            dimension: dimension as usize,
            distance: parse_distance(distance.as_deref().unwrap_or("cosine"))?,
            quantizer: parse_flat_ivf_quantizer(quantizer.as_deref())?,
            embedder,
            base_weight: base_weight.unwrap_or(1.0),
            ..Default::default()
        };
        self.insert_field(name, FieldOption::Flat(opt))
    }

    /// Add an IVF approximate nearest-neighbor vector field.
    ///
    /// # Arguments
    ///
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
    /// known name, or if `quantizer` is "product_quantization". Throws if
    /// `dimension`, `nClusters` or `nProbe` is not an integer from 0 to
    /// 4294967295.
    #[wasm_bindgen(js_name = "addIvfField")]
    #[allow(clippy::too_many_arguments)]
    pub fn add_ivf_field(
        &mut self,
        name: String,
        dimension: f64,
        distance: Option<String>,
        n_clusters: Option<f64>,
        n_probe: Option<f64>,
        embedder: Option<String>,
        base_weight: Option<f32>,
        quantizer: Option<String>,
    ) -> Result<(), JsValue> {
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
            base_weight: base_weight.unwrap_or(1.0),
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
    /// * `embedder` - Optional `"token_callback"` embedder registered via
    ///   `addEmbedder`, which embeds text values and rescore query text.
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
    /// is not a known kind, or if `pool_factor` is 0. Throws if `dimension`
    /// or `poolFactor` is not an integer from 0 to 4294967295.
    #[wasm_bindgen(js_name = "addMultiVectorField")]
    pub fn add_multi_vector_field(
        &mut self,
        name: String,
        dimension: f64,
        distance: Option<String>,
        embedder: Option<String>,
        storage: Option<String>,
        pool_factor: Option<f64>,
    ) -> Result<(), JsValue> {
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
    /// The `config` object must have a `type` key:
    ///
    /// | type               | extra keys           | description                             |
    /// |--------------------|----------------------|-----------------------------------------|
    /// | `"precomputed"`    | —                    | No embedding; vectors passed directly   |
    /// | `"callback"`       | `embed`              | JS function `(text) => Promise<number[]>` |
    /// | `"token_callback"` | `embed`, `dimension` | JS function `(text, role) => number[][] \| Promise<number[][]>`, for a multi-vector field |
    ///
    /// A `"token_callback"` function receives `role` as `"query"` or
    /// `"document"`, and returns one `dimension`-long vector per token.
    ///
    /// A key the type does not take is an error (Issue #1700), as in the
    /// other bindings' embedder definitions. Only the config's own
    /// enumerable keys are read: a key it only inherits is neither read nor
    /// refused (Issue #2016).
    ///
    /// ## Example — callback embedder with Transformers.js
    ///
    /// ```javascript
    /// const model = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');
    /// schema.addEmbedder("my-bert", {
    ///   type: "callback",
    ///   embed: async (text) => {
    ///     const out = await model(text, { pooling: 'mean', normalize: true });
    ///     return Array.from(out.data);
    ///   }
    /// });
    /// ```
    #[wasm_bindgen(js_name = "addEmbedder")]
    pub fn add_embedder(&mut self, name: String, config: JsValue) -> Result<(), JsValue> {
        // Issue #2016: only the config's own keys are read, as for an
        // options object; `embed` is a function and is kept as it is.
        let config = own_keys_only(&config)?;
        // Read the "type" field from the config object
        let type_key = js_sys::Reflect::get(&config, &JsValue::from_str("type"))
            .map_err(|_| JsValue::from_str("Embedder config must have a 'type' key"))?;
        let embedder_type = type_key
            .as_string()
            .ok_or_else(|| JsValue::from_str("Embedder 'type' must be a string"))?;

        let embedder: Arc<dyn Embedder> = match embedder_type.as_str() {
            "precomputed" => {
                check_embedder_keys(&config, "precomputed", &["type"])?;
                self.inner
                    .embedders
                    .insert(name, EmbedderDefinition::Precomputed);
                return Ok(());
            }
            "callback" => {
                check_embedder_keys(&config, "callback", &["type", "embed"])?;
                let func = embed_function(&config, "(text: string) => Promise<number[]>")?;
                Arc::new(JsCallbackEmbedder::new(name.clone(), func))
            }
            "token_callback" => {
                check_embedder_keys(&config, "token_callback", &["type", "embed", "dimension"])?;
                let func = embed_function(
                    &config,
                    "(text: string, role: \"query\" | \"document\") => number[][] | Promise<number[][]>",
                )?;
                let dimension = js_sys::Reflect::get(&config, &JsValue::from_str("dimension"))
                    .ok()
                    .and_then(|v| v.as_f64())
                    .filter(|d| d.fract() == 0.0 && *d >= 1.0 && *d <= u32::MAX as f64)
                    .ok_or_else(|| {
                        JsValue::from_str(
                            "Token callback embedder config must have a positive integer 'dimension'",
                        )
                    })?;
                Arc::new(JsTokenCallbackEmbedder::new(
                    name.clone(),
                    func,
                    dimension as usize,
                ))
            }
            other => {
                return Err(JsValue::from_str(&format!(
                    "Unsupported embedder type: '{other}'. Valid: 'precomputed', 'callback', \
                     'token_callback'"
                )));
            }
        };

        // Register as precomputed in the schema (so the engine creates the field)
        // and store the actual JS embedder separately.
        self.inner
            .embedders
            .insert(name.clone(), EmbedderDefinition::Precomputed);
        self.js_embedders.insert(name, embedder);
        Ok(())
    }

    /// Register a pre-built analyzer under a name.
    ///
    /// The registered analyzer takes precedence over the parameter-less
    /// built-in names (`"standard"`, `"english"`, `"keyword"`, `"simple"`,
    /// `"noop"`) and over `schema.analyzers` definitions when text fields
    /// reference an analyzer by `Named` form.
    ///
    /// Currently only Japanese analyzers built via
    /// [`JapaneseAnalyzer.fromBytes`] are supported here. The runtime
    /// registry is the only practical way to use the Japanese analyzer in
    /// browser WASM, where the `{ "language": "japanese", "dict": ... }`
    /// preset cannot resolve a filesystem path.
    ///
    /// ```javascript
    /// const ja = JapaneseAnalyzer.fromBytes(...);
    /// schema.addAnalyzer("ja-ipadic", ja);
    /// schema.addTextField("body", undefined, undefined, undefined, undefined, "ja-ipadic");
    /// ```
    ///
    /// [`JapaneseAnalyzer.fromBytes`]: crate::analysis::WasmJapaneseAnalyzer::from_bytes
    #[wasm_bindgen(js_name = "addAnalyzer")]
    pub fn add_analyzer(&mut self, name: String, analyzer: &WasmJapaneseAnalyzer) {
        self.runtime_analyzers.insert(name, analyzer.analyzer());
    }

    /// Register a custom analyzer definition, composed of a required
    /// tokenizer plus optional char/token filter chains.
    ///
    /// This is a distinct concept from [`Schema.addAnalyzer`](Self::add_analyzer):
    /// that method registers a pre-built runtime analyzer object (currently
    /// only [`JapaneseAnalyzer`](crate::analysis::WasmJapaneseAnalyzer)),
    /// while this one declares an analyzer from serializable JSON-shaped
    /// components — the same format `laurus-cli create index --schema` and
    /// the other language bindings use.
    ///
    /// `definition.tokenizer` is required; `definition.charFilters` and
    /// `definition.tokenFilters` are optional arrays. Each component uses
    /// the same `{ type: "...", ... }` shape as the schema TOML/JSON
    /// format (keys inside a component stay snake_case, matching that wire
    /// format) — only the two outer wrapper keys (`charFilters`/
    /// `tokenFilters`) follow this binding's own camelCase convention.
    ///
    /// # Arguments
    ///
    /// * `name` - Unique analyzer name, referenced from `addTextField`'s
    ///   `analyzer` option.
    /// * `definition` - `{ tokenizer, charFilters?, tokenFilters? }`.
    ///
    /// # Example
    ///
    /// ```javascript
    /// schema.addAnalyzerDefinition("ngram3", {
    ///   tokenizer: { type: "ngram", min_gram: 3, max_gram: 3 },
    /// });
    /// schema.addTextField("title", undefined, undefined, undefined, undefined, "ngram3");
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a JS error if `name` is reserved for a built-in analyzer
    /// (`standard`, `keyword`, `english`, `simple`, `noop`), if `definition`
    /// has a key other than the three above (Issue #1700), if `tokenizer`
    /// is missing, or if `tokenizer`/`charFilters`/`tokenFilters` do not
    /// match a known component shape, including a component with a key it
    /// does not take.
    #[wasm_bindgen(js_name = "addAnalyzerDefinition")]
    pub fn add_analyzer_definition(
        &mut self,
        name: String,
        definition: js_sys::Object,
    ) -> Result<(), JsValue> {
        laurus::analysis::analyzer::registry::validate_analyzer_name(&name).map_err(laurus_err)?;
        let definition = AnalyzerDefinitionInput::from_js(definition.into())?;

        let tokenizer: TokenizerConfig = match definition.tokenizer {
            Some(value) if !value.is_null() => serde_json::from_value(value)
                .map_err(|e| JsValue::from_str(&format!("invalid tokenizer: {e}")))?,
            _ => {
                return Err(JsValue::from_str(
                    "analyzer definition must have a 'tokenizer' key",
                ));
            }
        };

        let char_filters: Vec<CharFilterConfig> = match definition.char_filters {
            Some(value) if !value.is_null() => serde_json::from_value(value)
                .map_err(|e| JsValue::from_str(&format!("invalid charFilters: {e}")))?,
            _ => Vec::new(),
        };

        let token_filters: Vec<TokenFilterConfig> = match definition.token_filters {
            Some(value) if !value.is_null() => serde_json::from_value(value)
                .map_err(|e| JsValue::from_str(&format!("invalid tokenFilters: {e}")))?,
            _ => Vec::new(),
        };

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

    /// Return the names of custom analyzers registered via
    /// `addAnalyzerDefinition` or loaded from TOML.
    #[wasm_bindgen(js_name = "analyzerNames")]
    pub fn analyzer_names(&self) -> Vec<String> {
        self.inner.analyzers.keys().cloned().collect()
    }

    /// Parse a schema from a TOML string, using the same format accepted
    /// by `laurus-cli create index --schema`.
    ///
    /// No file-path variant is provided: the browser WASM target has no
    /// filesystem.
    ///
    /// # Errors
    ///
    /// Returns a JS error if the TOML is malformed or does not match the
    /// schema shape.
    #[wasm_bindgen(js_name = "fromToml")]
    pub fn from_toml(toml_str: String) -> Result<WasmSchema, JsValue> {
        let inner = Schema::from_toml(&toml_str).map_err(laurus_err)?;
        Ok(Self {
            inner,
            js_embedders: HashMap::new(),
            runtime_analyzers: HashMap::new(),
        })
    }

    /// Serialize this schema to a TOML string, in the same format
    /// `laurus-cli create index --schema` accepts.
    #[wasm_bindgen(js_name = "toToml")]
    pub fn to_toml(&self) -> Result<String, JsValue> {
        self.inner.to_toml().map_err(laurus_err)
    }

    /// Set the default fields used when no field is specified in a query.
    #[wasm_bindgen(js_name = "setDefaultFields")]
    pub fn set_default_fields(&mut self, fields: Vec<String>) {
        self.inner.default_fields = fields;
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
    /// # Errors
    ///
    /// Returns a `JsValue` error string if `policy` is not one of the
    /// accepted names.
    #[wasm_bindgen(js_name = "setDynamicFieldPolicy")]
    pub fn set_dynamic_field_policy(&mut self, policy: String) -> Result<(), JsValue> {
        let parsed =
            DynamicFieldPolicy::from_str(&policy).map_err(|e| JsValue::from_str(&e.to_string()))?;
        self.inner.dynamic_field_policy = parsed;
        Ok(())
    }

    /// Return the currently configured dynamic field policy as a lowercase
    /// string (`"strict"` / `"dynamic"` / `"ignore"`).
    #[wasm_bindgen(js_name = "dynamicFieldPolicy")]
    pub fn dynamic_field_policy(&self) -> String {
        match self.inner.dynamic_field_policy {
            DynamicFieldPolicy::Strict => "strict".into(),
            DynamicFieldPolicy::Dynamic => "dynamic".into(),
            DynamicFieldPolicy::Ignore => "ignore".into(),
        }
    }

    /// Return the list of field names defined in this schema.
    #[wasm_bindgen(js_name = "fieldNames")]
    pub fn field_names(&self) -> Vec<String> {
        self.inner.fields.keys().cloned().collect()
    }

    /// Return a string representation of this schema, listing the declared
    /// field names. Convenient for `console.log` / `String(schema)`.
    #[wasm_bindgen(js_name = "toString")]
    pub fn to_string_repr(&self) -> String {
        format!(
            "Schema(fields={:?})",
            self.inner.fields.keys().collect::<Vec<_>>()
        )
    }
}

impl WasmSchema {
    /// Insert a field after rejecting a name reserved for system fields.
    fn insert_field(&mut self, name: String, option: FieldOption) -> Result<(), JsValue> {
        laurus::validate_field_name(&name).map_err(laurus_err)?;
        self.inner.fields.insert(name, option);
        Ok(())
    }
}

// This crate's tests run on `wasm32` only (see the note on `wal.rs`'s
// tests).
#[cfg(test)]
#[cfg(target_arch = "wasm32")]
mod tests {
    use wasm_bindgen::{JsCast, JsValue};
    use wasm_bindgen_test::wasm_bindgen_test;

    use super::WasmSchema;

    fn object(json: &str) -> js_sys::Object {
        js_sys::JSON::parse(json).unwrap().dyn_into().unwrap()
    }

    /// The error message of `result`, or `None` if it succeeded.
    fn error_message<T>(result: Result<T, JsValue>) -> Option<String> {
        result.err().map(|e| e.as_string().unwrap_or_default())
    }

    /// Issue #1879: `addTextField`'s last argument sets the text field's
    /// `highlight_offsets`, which used to be fixed to `false`, and leaving
    /// it out keeps the default, `false`.
    #[wasm_bindgen_test]
    fn add_text_field_sets_highlight_offsets() {
        let highlight_offsets = |argument: Option<bool>| {
            let mut schema = WasmSchema::new();
            schema
                .add_text_field(
                    "body".into(),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    argument,
                    None,
                )
                .expect("addTextField must succeed");
            match schema.inner.fields.get("body") {
                Some(laurus::FieldOption::Text(option)) => option.highlight_offsets,
                other => panic!("expected a text field, got {other:?}"),
            }
        };
        assert!(highlight_offsets(Some(true)));
        assert!(!highlight_offsets(Some(false)));
        assert!(!highlight_offsets(None));
    }

    /// Issue #2019: `addTextField`'s last argument sets the text field's
    /// `readings`, which used to be fixed to `false`, and leaving it out
    /// keeps the default, `false`.
    #[wasm_bindgen_test]
    fn add_text_field_sets_readings() {
        let readings = |argument: Option<bool>| {
            let mut schema = WasmSchema::new();
            schema
                .add_text_field(
                    "body".into(),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    argument,
                )
                .expect("addTextField must succeed");
            match schema.inner.fields.get("body") {
                Some(laurus::FieldOption::Text(option)) => option.readings,
                other => panic!("expected a text field, got {other:?}"),
            }
        };
        assert!(readings(Some(true)));
        assert!(!readings(Some(false)));
        assert!(!readings(None));
    }

    /// Issue #2007: every `add*Field` goes through `insert_field`, which
    /// refuses a name holding `:` and adds nothing.
    #[wasm_bindgen_test]
    fn add_text_field_rejects_a_name_holding_a_colon() {
        let mut schema = WasmSchema::new();
        let message = error_message(schema.add_text_field(
            "a:b".into(),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ))
        .expect("a name holding ':' must be rejected");
        assert!(
            message.contains(
                "Field name 'a:b' is invalid: ':' separates a field from its terms in the index"
            ),
            "{message}"
        );
        assert!(schema.field_names().is_empty());
    }

    /// Issue #1700: a key the definition or a component does not take
    /// (also on a component that takes no parameters) is an error naming
    /// it, not a setting that silently keeps its default. A property set to
    /// `undefined` is the same as leaving it out.
    #[wasm_bindgen_test]
    fn add_analyzer_definition_rejects_an_unknown_key() {
        let cases = [
            (
                r#"{"tokenizer": {"type": "whitespace"}, "tokenFilter": [{"type": "lowercase"}]}"#,
                "invalid analyzer definition: unknown field `tokenFilter`",
            ),
            (
                r#"{"tokenizer": {"type": "regex", "gap": true}}"#,
                "invalid tokenizer: unknown field `gap`",
            ),
            (
                r#"{"tokenizer": {"type": "whitespace"}, "tokenFilters": [{"type": "lowercase", "words": ["the"]}]}"#,
                "invalid tokenFilters: unknown field `words`",
            ),
        ];
        let mut wrong = Vec::new();
        for (definition, expected) in cases {
            let result = WasmSchema::new().add_analyzer_definition("a".into(), object(definition));
            match error_message(result) {
                Some(message) if message.starts_with(expected) => {}
                other => wrong.push(format!("{definition}: {other:?}")),
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");

        let definition = object(r#"{"tokenizer": {"type": "whitespace"}}"#);
        js_sys::Reflect::set(&definition, &"tokenFilters".into(), &JsValue::UNDEFINED).unwrap();
        let mut schema = WasmSchema::new();
        schema
            .add_analyzer_definition("a".into(), definition)
            .unwrap();
        assert_eq!(schema.analyzer_names(), vec!["a".to_string()]);
    }

    /// Issue #1700: an `addEmbedder` config with a key its type does not
    /// take is an error naming it; each type still accepts its own keys.
    #[wasm_bindgen_test]
    fn add_embedder_rejects_a_key_its_type_does_not_take() {
        let embed = js_sys::Function::new_no_args("return [];");
        let config = |json: &str| -> JsValue {
            let config = object(json);
            if js_sys::Reflect::get(&config, &"type".into()).unwrap() != "precomputed" {
                js_sys::Reflect::set(&config, &"embed".into(), &embed).unwrap();
            }
            config.into()
        };

        let rejected = [
            (
                r#"{"type": "precomputed", "model": "x"}"#,
                "unknown key `model` in a 'precomputed' embedder config, expected `type`",
            ),
            (
                r#"{"type": "callback", "dimension": 4}"#,
                "unknown key `dimension` in a 'callback' embedder config, expected `type`, `embed`",
            ),
            (
                r#"{"type": "token_callback", "dimension": 4, "dimesion": 4}"#,
                "unknown key `dimesion` in a 'token_callback' embedder config, expected `type`, \
                 `embed`, `dimension`",
            ),
        ];
        let mut wrong = Vec::new();
        for (json, expected) in rejected {
            let result = WasmSchema::new().add_embedder("e".into(), config(json));
            if error_message(result).as_deref() != Some(expected) {
                wrong.push(json.to_string());
            }
        }
        for json in [
            r#"{"type": "precomputed"}"#,
            r#"{"type": "callback"}"#,
            r#"{"type": "token_callback", "dimension": 4}"#,
        ] {
            if let Some(message) =
                error_message(WasmSchema::new().add_embedder("e".into(), config(json)))
            {
                wrong.push(format!("{json}: {message}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1700: `fromToml` rejects a key the schema does not declare.
    #[wasm_bindgen_test]
    fn from_toml_rejects_an_unknown_key() {
        let message = error_message(WasmSchema::from_toml(
            "[fields.body.Text]\nindexd = false\n".into(),
        ));
        assert!(
            message
                .as_deref()
                .is_some_and(|m| m.contains("unknown field `indexd`")),
            "{message:?}"
        );
    }
}
