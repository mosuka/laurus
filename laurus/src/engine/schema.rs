pub mod analyzer;
pub mod embedder;
mod no_parameters;

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

use self::analyzer::AnalyzerDefinition;
use self::embedder::EmbedderDefinition;

use crate::lexical::core::field::{
    BooleanOption, BytesOption, DateTimeOption, FloatOption, Geo3dOption, GeoOption, IntegerOption,
    TextOption,
};
use crate::vector::core::field::{FlatOption, HnswOption, IvfOption, MultiVectorOption};

/// Policy for fields that are not declared in the schema.
///
/// Applied when a document is ingested with field names that do not appear in
/// [`Schema::fields`]. The default is [`DynamicFieldPolicy::Dynamic`], which
/// mirrors the "schema-less onboarding" design goal: users can start indexing
/// immediately without defining a schema upfront.
///
/// # Variants
///
/// - [`Strict`](Self::Strict): Unknown fields cause the ingest to fail. Use
///   when you want to enforce an exact schema contract.
/// - [`Dynamic`](Self::Dynamic) (default): Unknown fields are accepted; their
///   type is inferred from the value and a new field definition is added to
///   the schema automatically.
/// - [`Ignore`](Self::Ignore): Unknown fields are silently dropped. Use when
///   you want to ingest partially-structured data without rejecting it but
///   also without expanding the schema.
///
/// Under every policy, a field whose name [`validate_field_name`] rejects (a
/// reserved `_` name, or one holding `:`) fails the ingest.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DynamicFieldPolicy {
    /// Fail the ingest when any field is not declared in the schema.
    Strict,
    /// Infer the type of unknown fields and add them to the schema.
    #[default]
    Dynamic,
    /// Silently drop unknown fields, except those [`validate_field_name`]
    /// rejects, which fail the ingest.
    Ignore,
}

impl std::str::FromStr for DynamicFieldPolicy {
    type Err = crate::error::LaurusError;

    /// Parse a policy name (case-insensitive).
    ///
    /// Accepted values: `"strict"`, `"dynamic"`, `"ignore"`. This is the
    /// canonical policy parser used by all language bindings so the accepted
    /// spelling is identical across Python, Node.js, WASM, Ruby, and PHP.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LaurusError::invalid_argument`] for any
    /// unrecognised value.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "strict" => Ok(DynamicFieldPolicy::Strict),
            "dynamic" => Ok(DynamicFieldPolicy::Dynamic),
            "ignore" => Ok(DynamicFieldPolicy::Ignore),
            other => Err(crate::error::LaurusError::invalid_argument(format!(
                "unknown dynamic field policy '{other}' \
                 (expected 'strict', 'dynamic', or 'ignore')"
            ))),
        }
    }
}

/// Name of the automatically-injected external document ID field.
///
/// This is the sole field name with a `_` prefix that the engine accepts from
/// user code; all other `_`-prefixed names are rejected by
/// [`validate_field_name`].
pub const RESERVED_ID_FIELD: &str = "_id";

/// Returns `true` if `name` is a reserved field name that user code is
/// allowed to reference explicitly (currently only [`RESERVED_ID_FIELD`]).
///
/// # Arguments
///
/// * `name` - The field name to check.
pub fn is_allowed_reserved_field(name: &str) -> bool {
    name == RESERVED_ID_FIELD
}

/// Validates that a user-supplied field name does not collide with the
/// engine's reserved namespace, and can be told apart from its terms in the
/// index.
///
/// Field names whose first character is `_` are reserved for the engine
/// (e.g. `RESERVED_ID_FIELD`) and cannot be declared by users. The only
/// exception is the allow-listed names returned by
/// `is_allowed_reserved_field`.
///
/// A field name cannot contain `:` either (Issue #2007). The lexical index
/// keys a term as `<field>:<term>` and finds a key's field by its first
/// `:`, so fields `a` and `a:b` would mix up their terms in merges, field
/// rebuilds and term enumeration. Neither query syntax can name such a
/// field anyway.
///
/// # Arguments
///
/// * `name` - The field name to validate.
///
/// # Errors
///
/// Returns [`crate::error::LaurusError::invalid_argument`] if the name starts
/// with `_` and is not in the allow-list, or contains `:`.
pub fn validate_field_name(name: &str) -> crate::error::Result<()> {
    if name.starts_with('_') && !is_allowed_reserved_field(name) {
        return Err(crate::error::LaurusError::invalid_argument(format!(
            "Field name '{name}' is reserved: names starting with '_' are \
             reserved for system fields (allowed: '{RESERVED_ID_FIELD}')"
        )));
    }
    if let Some(reason) = field_name_colon_error(name) {
        return Err(crate::error::LaurusError::invalid_argument(reason));
    }
    Ok(())
}

/// The error for a field name holding `:`, or `None` if it holds none
/// (Issue #2007).
///
/// Shared by [`validate_field_name`] and [`field_name_colon_open_error`].
pub(crate) fn field_name_colon_error(name: &str) -> Option<String> {
    name.contains(':').then(|| {
        format!(
            "Field name '{name}' is invalid: ':' separates a field from its terms in the \
             index, so a field name cannot contain it"
        )
    })
}

/// The error that stops an `Engine` from being built over a schema, or
/// opened over segments, holding a field whose name holds `:`, or `None` if
/// `name` holds none (Issue #2007).
///
/// It adds to [`field_name_colon_error`] how to recover: the data such a
/// field wrote is already mixed up in merges and field rebuilds, so the
/// index has to be built again from the source data.
pub(crate) fn field_name_colon_open_error(name: &str) -> Option<crate::error::LaurusError> {
    field_name_colon_error(name).map(|reason| {
        crate::error::LaurusError::invalid_argument(format!(
            "{reason}; an index holding such a field mixes its terms with another field's in \
             merges and field rebuilds, so rebuild it from the source data with the field \
             renamed (renaming the field in schema.toml does not repair the data already \
             written)"
        ))
    })
}

/// Check that `option` describes a usable field named `name`: a vector
/// option must pass [`crate::vector::core::field::FieldOption::validate`]
/// (the check of its kind, e.g. [`HnswOption::validate`]).
///
/// Called by [`Schema::validate_for_create`] and before
/// `Engine::add_field` / `Engine::update_field` touch any data, so an
/// option the field's index would reject never purges the field first.
///
/// # Errors
///
/// Returns [`crate::error::LaurusError::invalid_argument`] when the option
/// is rejected.
pub(crate) fn validate_field_option(name: &str, option: &FieldOption) -> crate::error::Result<()> {
    match option.to_vector() {
        Some(vector_option) => vector_option.validate(name),
        None => Ok(()),
    }
}

/// Schema for the unified engine.
///
/// Declares what fields exist, their index types (lexical or vector),
/// and optional custom analyzer definitions. Custom analyzers are
/// referenced by name from [`TextOption::analyzer`].
///
/// The schema also carries a [`DynamicFieldPolicy`] that controls how
/// undeclared fields are handled during document ingestion. The default is
/// [`DynamicFieldPolicy::Dynamic`].
///
/// An unknown key is an error at every level of a schema: here, in a field
/// option, in an analyzer definition or component and in an embedder
/// definition (Issue #1700). A persisted schema is read by the same rule.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Schema {
    /// Custom analyzer definitions, keyed by name.
    /// These can be referenced from text field `analyzer` settings.
    ///
    /// A `BTreeMap` (not `HashMap`), so serialization (`to_toml`/`to_json`)
    /// always emits keys in the same sorted order (Issue #1060) instead of
    /// varying with `HashMap`'s per-process hash seed.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub analyzers: BTreeMap<String, AnalyzerDefinition>,
    /// Embedder definitions, keyed by name.
    /// These can be referenced from vector field `embedder` settings.
    ///
    /// A `BTreeMap` for the same determinism reason as [`Self::analyzers`].
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub embedders: BTreeMap<String, EmbedderDefinition>,
    /// Options for each field.
    ///
    /// A `BTreeMap` for the same determinism reason as [`Self::analyzers`].
    pub fields: BTreeMap<String, FieldOption>,
    /// Default fields for search.
    #[serde(default)]
    pub default_fields: Vec<String>,
    /// Policy for fields not declared in [`fields`](Self::fields).
    /// Defaults to [`DynamicFieldPolicy::Dynamic`].
    #[serde(default)]
    pub dynamic_field_policy: DynamicFieldPolicy,
    /// Fields whose `FieldOption` was changed via [`Engine::update_field`]
    /// with a [`FieldChangeKind::Destructive`] classification, and which
    /// therefore no longer have valid on-disk data matching the current
    /// schema (Issue #1079).
    ///
    /// This is a visibility mechanism, not an enforcement one: unlike Solr
    /// (which silently allows a schema and its index to drift apart, see
    /// #1077's investigation), laurus records every destructive change
    /// here so `GetSchema`/`laurus get schema` can surface it instead of
    /// leaving the inconsistency undiscoverable. A field is added when a
    /// destructive [`FieldChangeKind`] is applied, before the change
    /// discards any data: the engine saves the schema with the field here,
    /// and still with its old option, first, so a crash or a failed save
    /// during the change leaves a saved schema that reports the field
    /// (Issue #1875). Deleting the field removes it, and building an engine
    /// drops the name of any field the schema does not have (Issue #1548).
    ///
    /// A field stays while a document that may have lost its data is live
    /// (Issue #1890): one whose internal id is below the field's
    /// [`pending_reindex_below`](Self::pending_reindex_below). A rebuild
    /// re-derives a field from stored values and raw vectors, which such a
    /// document does not have, so no later change brings its data back.
    /// Once each of those documents has been deleted or put again, which
    /// gives it a new id, and committed, the field leaves: the engine checks
    /// after each [`Engine::commit`] called (not after
    /// `CommitPolicy::Interval`'s background ones), after each
    /// [`Engine::update_field`] that rebuilds a field, and when it is built.
    ///
    /// [`Engine::update_field`]: crate::engine::Engine::update_field
    /// [`Engine::commit`]: crate::engine::Engine::commit
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub pending_reindex: BTreeSet<String>,
    /// For each field in [`pending_reindex`](Self::pending_reindex), the
    /// next internal document id at the change that recorded it (Issue
    /// #1890): every document that lost the field's data has a smaller id.
    /// A later change that records the field again keeps the larger id.
    ///
    /// A field the schema lists in `pending_reindex` without an id here, as
    /// one written before #1890 does, gets the next internal id when an
    /// engine is built over it, which covers every document there is.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pending_reindex_below: BTreeMap<String, u64>,
}

impl Schema {
    pub fn new() -> Self {
        Self {
            analyzers: BTreeMap::new(),
            embedders: BTreeMap::new(),
            fields: BTreeMap::new(),
            default_fields: Vec::new(),
            dynamic_field_policy: DynamicFieldPolicy::default(),
            pending_reindex: BTreeSet::new(),
            pending_reindex_below: BTreeMap::new(),
        }
    }

    pub fn builder() -> SchemaBuilder {
        SchemaBuilder::default()
    }

    /// Record `name` in [`Self::pending_reindex`], with `below`, the next
    /// internal document id at the change that discarded its data (Issue
    /// #1890). A field recorded already keeps the larger id, below which
    /// every document that lost its data in either change is.
    pub(crate) fn record_pending_reindex(&mut self, name: &str, below: u64) {
        self.pending_reindex.insert(name.to_string());
        let recorded = self
            .pending_reindex_below
            .entry(name.to_string())
            .or_insert(below);
        *recorded = (*recorded).max(below);
    }
}

impl Default for Schema {
    fn default() -> Self {
        Self::new()
    }
}

impl Schema {
    /// Check a schema that is about to create a new index.
    ///
    /// Call this before the schema is persisted for a new index. A schema
    /// persisted earlier is not re-checked as a whole when its index is
    /// reopened, so a rule added here does not stop an existing index from
    /// opening unless `Engine` checks it again (the `:` rule and the last
    /// rule below).
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LaurusError::invalid_argument`] if:
    ///
    /// - An entry in [`Self::fields`] uses a name reserved for the engine
    ///   (see [`validate_field_name`]). Such a field could never receive a
    ///   value, because ingestion rejects it.
    /// - An entry in [`Self::fields`] has a name holding `:` (see
    ///   [`validate_field_name`], Issue #2007). Like the product quantizer
    ///   rule below, this one is also checked when the index is reopened,
    ///   against the schema and against the field names its segments record.
    /// - An entry in [`Self::analyzers`] uses a name reserved for a built-in
    ///   analyzer (see [`validate_analyzer_name`]). Such an entry would
    ///   never be used, because the built-in is resolved first.
    /// - An entry in [`Self::analyzers`] has a `boost` token filter whose
    ///   factor is not finite or is negative (see
    ///   [`validate_analyzer_definition`], Issue #1701). When the index is
    ///   reopened, such a filter is left out with a warning.
    /// - A [`FieldOption::MultiVector`] field has a zero dimension or a
    ///   distance other than `Cosine` / `DotProduct` (see
    ///   [`MultiVectorOption::validate`]).
    /// - A [`FieldOption::Hnsw`], [`FieldOption::Flat`] or
    ///   [`FieldOption::Ivf`] field has a zero dimension, an HNSW `m` below
    ///   2 or `ef_construction` of 0, an HNSW product quantizer whose
    ///   `subvector_count` is 0 or does not divide the dimension (Issue
    ///   #1491), a PQ distance other than `Euclidean` or `Cosine` (Issue
    ///   #1458), or an IVF `n_clusters` or `n_probe` of 0 (see
    ///   [`HnswOption::validate`], [`FlatOption::validate`] and
    ///   [`IvfOption::validate`], Issue #1479). When the index is reopened,
    ///   a persisted field that breaks one of these only logs a warning, so
    ///   it can still be repaired with `Engine::update_field`.
    /// - A [`FieldOption::Flat`] or [`FieldOption::Ivf`] field uses a
    ///   product quantizer, which only HNSW implements (see
    ///   [`FlatOption::validate`] / [`IvfOption::validate`]). Unlike the
    ///   rules above but the `:` rule, this one is also checked when the
    ///   index is reopened (Issue #1457).
    ///
    /// [`validate_analyzer_name`]: crate::analysis::analyzer::registry::validate_analyzer_name
    /// [`validate_analyzer_definition`]: crate::analysis::analyzer::registry::validate_analyzer_definition
    pub fn validate_for_create(&self) -> crate::error::Result<()> {
        for (name, option) in &self.fields {
            validate_field_name(name)?;
            validate_field_option(name, option)?;
        }
        for (name, definition) in &self.analyzers {
            crate::analysis::analyzer::registry::validate_analyzer_name(name)?;
            crate::analysis::analyzer::registry::validate_analyzer_definition(name, definition)?;
        }
        Ok(())
    }

    /// Parse a schema from a TOML string, in the same format
    /// `laurus-cli create index --schema` accepts (and what
    /// [`Schema::to_toml`] produces).
    ///
    /// This also reads schemas persisted by existing indexes, so it does
    /// not run [`Self::validate_for_create`]. An unknown key is an error
    /// either way (Issue #1700): a persisted schema with one was edited by
    /// hand or written by a newer laurus, and reading it anyway would run
    /// without what the key was meant to set.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LaurusError::Schema`] if `s` is not valid
    /// TOML, does not match the schema shape, or has a key the schema does
    /// not declare.
    pub fn from_toml(s: &str) -> crate::error::Result<Self> {
        toml::from_str(s).map_err(|e| {
            crate::error::LaurusError::schema(format!(
                "invalid schema TOML: {}",
                e.to_string().trim_end()
            ))
        })
    }

    /// Serialize this schema to a TOML string, in the same format
    /// `laurus-cli create index --schema` accepts.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LaurusError::Schema`] if serialization
    /// fails (this should not happen for a schema built through the
    /// public API).
    pub fn to_toml(&self) -> crate::error::Result<String> {
        toml::to_string_pretty(self).map_err(|e| {
            crate::error::LaurusError::schema(format!("failed to serialize schema to TOML: {e}"))
        })
    }
}

/// Options for a single field in the unified schema.
///
/// Each variant directly represents a concrete field type.
/// For hybrid search, define separate fields for vector and lexical indexing.
///
/// Serializes using serde's externally tagged representation:
/// ```json
/// { "Text": { "indexed": true, "stored": true, "term_vectors": false } }
/// { "Hnsw": { "dimension": 384, "distance": "Cosine" } }
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum FieldOption {
    /// Text field options (lexical search).
    Text(TextOption),
    /// Integer field options.
    Integer(IntegerOption),
    /// Float field options.
    Float(FloatOption),
    /// Boolean field options.
    Boolean(BooleanOption),
    /// DateTime field options.
    DateTime(DateTimeOption),
    /// 2D geo field options.
    Geo(GeoOption),
    /// 3D ECEF geo field options.
    Geo3d(Geo3dOption),
    /// Bytes field options.
    Bytes(BytesOption),
    /// HNSW vector index options.
    Hnsw(HnswOption),
    /// Flat vector index options.
    Flat(FlatOption),
    /// IVF vector index options.
    Ivf(IvfOption),
    /// Multi-vector (late-interaction) options: per-document token vectors
    /// with no ANN index, read by late-interaction rescoring.
    MultiVector(MultiVectorOption),
}

impl FieldOption {
    /// Returns true if this is a vector field.
    ///
    /// This includes [`Self::MultiVector`], which lives in the vector store
    /// but is not a vector-search target (see [`Self::is_multi_vector`]).
    pub fn is_vector(&self) -> bool {
        matches!(
            self,
            Self::Hnsw(_) | Self::Flat(_) | Self::Ivf(_) | Self::MultiVector(_)
        )
    }

    /// Returns true if this field stores per-document token vectors for
    /// late-interaction rescoring.
    pub fn is_multi_vector(&self) -> bool {
        matches!(self, Self::MultiVector(_))
    }

    /// Returns true if this is a lexical field.
    pub fn is_lexical(&self) -> bool {
        matches!(
            self,
            Self::Text(_)
                | Self::Integer(_)
                | Self::Float(_)
                | Self::Boolean(_)
                | Self::DateTime(_)
                | Self::Geo(_)
                | Self::Geo3d(_)
                | Self::Bytes(_)
        )
    }

    /// Converts to the vector-subsystem's `FieldOption` if this is a vector field.
    pub fn to_vector(&self) -> Option<crate::vector::core::field::FieldOption> {
        match self {
            Self::Hnsw(o) => Some(crate::vector::core::field::FieldOption::Hnsw(o.clone())),
            Self::Flat(o) => Some(crate::vector::core::field::FieldOption::Flat(o.clone())),
            Self::Ivf(o) => Some(crate::vector::core::field::FieldOption::Ivf(o.clone())),
            Self::MultiVector(o) => Some(crate::vector::core::field::FieldOption::MultiVector(
                o.clone(),
            )),
            _ => None,
        }
    }

    /// Returns the embedder name if this is a vector field with an embedder configured.
    pub fn embedder_name(&self) -> Option<&str> {
        match self {
            Self::Hnsw(o) => o.embedder.as_deref(),
            Self::Flat(o) => o.embedder.as_deref(),
            Self::Ivf(o) => o.embedder.as_deref(),
            Self::MultiVector(o) => o.embedder.as_deref(),
            _ => None,
        }
    }

    /// Converts to the lexical-subsystem's `FieldOption` if this is a lexical field.
    pub fn to_lexical(&self) -> Option<crate::lexical::core::field::FieldOption> {
        match self {
            Self::Text(o) => Some(crate::lexical::core::field::FieldOption::Text(o.clone())),
            Self::Integer(o) => Some(crate::lexical::core::field::FieldOption::Integer(o.clone())),
            Self::Float(o) => Some(crate::lexical::core::field::FieldOption::Float(o.clone())),
            Self::Boolean(o) => Some(crate::lexical::core::field::FieldOption::Boolean(o.clone())),
            Self::DateTime(o) => Some(crate::lexical::core::field::FieldOption::DateTime(
                o.clone(),
            )),
            Self::Geo(o) => Some(crate::lexical::core::field::FieldOption::Geo(o.clone())),
            Self::Geo3d(o) => Some(crate::lexical::core::field::FieldOption::Geo3d(o.clone())),
            Self::Bytes(o) => Some(crate::lexical::core::field::FieldOption::Bytes(o.clone())),
            _ => None,
        }
    }

    /// The engine's `FieldOption` for a lexical-subsystem `FieldOption`,
    /// the reverse of [`Self::to_lexical`]: a lexical rebuild converts the
    /// stored values to the option it is given with the put path's
    /// coercion, which takes this type (Issue #1683).
    ///
    /// Crate-private rather than a `From` impl, which would add public API.
    ///
    /// # Arguments
    ///
    /// * `option` - The lexical field option.
    ///
    /// # Returns
    ///
    /// The same option, as the engine's `FieldOption`.
    pub(crate) fn from_lexical(option: crate::lexical::core::field::FieldOption) -> Self {
        use crate::lexical::core::field::FieldOption as Lexical;
        match option {
            Lexical::Text(o) => Self::Text(o),
            Lexical::Integer(o) => Self::Integer(o),
            Lexical::Float(o) => Self::Float(o),
            Lexical::Boolean(o) => Self::Boolean(o),
            Lexical::DateTime(o) => Self::DateTime(o),
            Lexical::Geo(o) => Self::Geo(o),
            Lexical::Geo3d(o) => Self::Geo3d(o),
            Lexical::Bytes(o) => Self::Bytes(o),
        }
    }
}

/// The impact of changing a field's [`FieldOption`] via
/// [`Engine::update_field`](crate::engine::Engine::update_field) (Issue #1079).
///
/// Ordered from least to most disruptive (the derived [`Ord`] follows
/// declaration order): when several parameters change at once, the overall
/// classification is the most severe of the individual per-parameter
/// classifications — see [`classify_change`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FieldChangeKind {
    /// Only a schema-level setting changes; no existing on-disk data needs
    /// to be touched. For example, an HNSW field's `default_ef_search` is
    /// read only when a searcher is constructed, never persisted to a
    /// segment.
    MetadataOnly,
    /// Existing on-disk data must be rebuilt, but the values needed to do
    /// so are still available (the document store's stored fields, or —
    /// for vector fields — the raw vectors already on disk), or the data a
    /// document without them already has is kept as it is (Issue #1872),
    /// or no live document holds data the change discards, such as a
    /// vector field holding no vector recreated under a new dimension
    /// (Issue #1902).
    Reindex,
    /// The change cannot be applied from existing on-disk data at all.
    /// Applying it discards the field's existing data (e.g. a dimension
    /// change of a vector field a live document holds a vector of, or a
    /// rebuild of a lexical field that discards the data of a document
    /// without a stored value of it; see
    /// [`Engine::update_field`](crate::engine::Engine::update_field)).
    Destructive,
}

/// Classify a field option change from `old` to `new` (Issue #1079).
///
/// This is the core policy decision behind
/// [`Engine::update_field`](crate::engine::Engine::update_field): it never
/// touches storage and never fails, so it can be used both to decide how to
/// apply a change and, with `dry_run`, to report the impact of a
/// not-yet-applied one.
///
/// It reads the two options only, as if every document had the stored value
/// `old.stored` says, and calls every lexical change that rebuilds a field
/// that is not stored [`FieldChangeKind::Destructive`], except turning
/// `indexed` off on an Integer, Float, DateTime or Geo field (Issue #1868).
/// For a change between
/// two lexical options, `update_field` then classifies the rebuild by the
/// data it discards instead (Issues #1872 and #1889; see
/// [`Engine::update_field`](crate::engine::Engine::update_field)): a
/// document written while the field was not stored has no stored
/// value even after `stored` is turned on, and a rebuild of a field that is
/// not stored can keep every document's data, or find none to keep. So it
/// does for a `Destructive` change of a vector field and a change between a
/// lexical and a vector option, by whether a live document holds the
/// field's data (Issue #1902): a field holding none loses nothing.
///
/// # Cross-type changes
///
/// Changing between two lexical variants (e.g. `Text` -> `Integer`) is a
/// [`FieldChangeKind::Reindex`] when the old option is `stored` — the
/// rebuild converts each stored value to the new variant, as a put to the
/// field would (Issue #1683), and analyzes it again; a value the new
/// variant cannot take fails the change. When the old option is not
/// stored, it is [`FieldChangeKind::Destructive`]: a lexical rebuild
/// re-derives the field from its stored values only, so nothing of the
/// field is left (Issue #1685). Changing
/// between `Hnsw`, `Flat` and `Ivf` is a [`FieldChangeKind::Reindex`]: the
/// field is rebuilt as the new kind from the vectors its segments hold,
/// whichever of the three kinds they were written as (Issue #1579); it is
/// [`FieldChangeKind::Destructive`] together with a change of `dimension`,
/// `distance` or `embedder`, as within one variant. Between
/// [`FieldOption::MultiVector`] and any other vector variant a change is
/// always [`FieldChangeKind::Destructive`], since there is nothing to
/// rebuild from: per-document token vectors and one
/// searchable vector per document share no on-disk layout. Changing between
/// a lexical and a vector variant is always
/// [`FieldChangeKind::Destructive`] here: the two subsystems have no shared
/// "rebuild from existing data" path (vector fields are always stored as
/// raw vectors; lexical fields honor `stored` independently). Applying it
/// starts the field empty as the new variant, and discards its data of the
/// old one from the store it leaves (Issue #1876); `update_field` reports a
/// [`FieldChangeKind::Reindex`] when that store holds none, unless the field
/// is a lexical one that kept nothing of its values (Issue #1902).
pub fn classify_change(old: &FieldOption, new: &FieldOption) -> FieldChangeKind {
    match (old, new) {
        (FieldOption::Text(o), FieldOption::Text(n)) => {
            classify_text(o, n).max(classify_doc_values(o.doc_values, n.doc_values, o.stored))
        }
        (FieldOption::Integer(o), FieldOption::Integer(n)) => classify_rewritten_bkd_lexical(
            o.indexed,
            n.indexed,
            o.stored,
            o.multi_valued,
            n.multi_valued,
        )
        .max(classify_doc_values(o.doc_values, n.doc_values, o.stored)),
        (FieldOption::Float(o), FieldOption::Float(n)) => classify_rewritten_bkd_lexical(
            o.indexed,
            n.indexed,
            o.stored,
            o.multi_valued,
            n.multi_valued,
        )
        .max(classify_doc_values(o.doc_values, n.doc_values, o.stored)),
        (FieldOption::Boolean(o), FieldOption::Boolean(n)) => classify_term_lexical(
            o.indexed,
            n.indexed,
            o.stored,
            o.multi_valued,
            n.multi_valued,
        )
        .max(classify_doc_values(o.doc_values, n.doc_values, o.stored)),
        (FieldOption::DateTime(o), FieldOption::DateTime(n)) => classify_rewritten_bkd_lexical(
            o.indexed,
            n.indexed,
            o.stored,
            o.multi_valued,
            n.multi_valued,
        )
        .max(classify_doc_values(o.doc_values, n.doc_values, o.stored)),
        (FieldOption::Geo(o), FieldOption::Geo(n)) => classify_rewritten_bkd_lexical(
            o.indexed,
            n.indexed,
            o.stored,
            o.multi_valued,
            n.multi_valued,
        )
        .max(classify_doc_values(o.doc_values, n.doc_values, o.stored)),
        (FieldOption::Geo3d(o), FieldOption::Geo3d(n)) => classify_rewritten_bkd_lexical(
            o.indexed,
            n.indexed,
            o.stored,
            o.multi_valued,
            n.multi_valued,
        )
        .max(classify_doc_values(o.doc_values, n.doc_values, o.stored)),
        // `stored` changes (for every lexical variant, including Bytes) are
        // always metadata-only: they only affect documents ingested after
        // the change, never data already on disk. `Bytes` has no
        // `doc_values` flag (Issue #1047: is_doc_values_candidate excludes
        // it unconditionally), so there is no fold here. `multi_valued`
        // (Issue #1176) is handled by `classify_bytes`.
        (FieldOption::Bytes(o), FieldOption::Bytes(n)) => {
            classify_bytes(o.multi_valued, n.multi_valued, o.stored)
        }

        (FieldOption::Hnsw(o), FieldOption::Hnsw(n)) => {
            classify_vector_common(old, new).max(classify_hnsw_specific(o, n))
        }
        (FieldOption::Flat(o), FieldOption::Flat(n)) => {
            classify_vector_common(old, new).max(classify_flat_specific(o, n))
        }
        (FieldOption::Ivf(o), FieldOption::Ivf(n)) => {
            classify_vector_common(old, new).max(classify_ivf_specific(o, n))
        }
        (FieldOption::MultiVector(o), FieldOption::MultiVector(n)) => {
            classify_vector_common(old, new).max(classify_multi_vector_specific(o, n))
        }
        // The three kinds read each other's segments, so a field is rebuilt
        // as another of them from its own (Issue #1579).
        (
            FieldOption::Hnsw(_) | FieldOption::Flat(_) | FieldOption::Ivf(_),
            FieldOption::Hnsw(_) | FieldOption::Flat(_) | FieldOption::Ivf(_),
        ) => classify_vector_common(old, new).max(FieldChangeKind::Reindex),
        // Token vectors and a single searchable vector share no on-disk
        // layout.
        (o, n) if o.is_vector() && n.is_vector() => FieldChangeKind::Destructive,

        // A lexical rebuild re-derives the field from its stored values
        // only, so without them the change discards the field's data
        // (Issue #1685), as the helpers above say for a change within one
        // variant.
        (o, n) if o.is_lexical() && n.is_lexical() => {
            if o.to_lexical().is_some_and(|option| option.stored()) {
                FieldChangeKind::Reindex
            } else {
                FieldChangeKind::Destructive
            }
        }
        _ => FieldChangeKind::Destructive,
    }
}

/// Classify a change from `old` to `new` by what it does to the documents
/// (Issues #1872, #1889 and #1902), for a change that [`classify_change`]
/// calls [`FieldChangeKind::Reindex`] or [`FieldChangeKind::Destructive`]
/// and that `Engine::update_field` classifies from the data: a rebuild
/// between two lexical options, a `Destructive` change within the vector
/// options, and a change between a lexical and a vector option.
///
/// `discards` says whether the change discards the data of a live
/// document. For a lexical rebuild, that is a document with the field's
/// data and no stored value of it, whose data `new` does not index as `old`
/// did
/// ([`FieldOption::keeps_index_data_under`](crate::lexical::core::field::FieldOption::keeps_index_data_under)):
/// a document without a stored value has no doc values or stored tokens to
/// lose, since both are built from stored values only. For the other two,
/// it is a document holding the field's data in the store the change
/// empties: a vector, or a length or stored value of a lexical field.
///
/// The change is [`FieldChangeKind::Destructive`] when it discards such
/// data, and also when `old` is a lexical option that keeps nothing of a
/// value, neither indexed nor stored, and `new` indexes the field, as a
/// lexical option with `indexed` or as a vector option: a document written
/// under `old` kept nothing of its value, the index cannot tell it from a
/// document without the field, and it stays unfound under `new`, so it is
/// taken as one the change cannot be applied to. Otherwise it is
/// [`FieldChangeKind::Reindex`], whether the field is stored or not: every
/// document either has the data to rebuild from, keeps its data, or has
/// none to lose. A lexical `new` that does not index the field drops every
/// document's terms and points by design, and counts none, as turning
/// `indexed` off does (Issue #1868): a document put under `new` would hold
/// none either.
pub(crate) fn classify_by_data(
    old: &FieldOption,
    new: &FieldOption,
    discards: bool,
) -> FieldChangeKind {
    let indexes_what_old_kept_nothing_of = old
        .to_lexical()
        .is_some_and(|old| !old.indexed() && !old.stored())
        && (new.is_vector() || new.to_lexical().is_some_and(|new| new.indexed()));
    if discards || indexes_what_old_kept_nothing_of {
        FieldChangeKind::Destructive
    } else {
        FieldChangeKind::Reindex
    }
}

/// Check the lexical fields of `schema` against `recorded`, the option each
/// field's data in an index's segments was written with (Issue #1873), as
/// [`Engine`](crate::engine::Engine) does when it opens an existing index.
///
/// A difference is taken as a change [`Engine::update_field`] has not
/// applied: one that [`classify_change`] calls `MetadataOnly` touches no
/// written data, and the index opens under the schema's option, while any
/// other would leave the segments written before the open and those written
/// after it indexed differently, so the open fails. A field that `recorded`
/// does not hold, such as one added to the schema while the index was
/// closed, is not checked, nor is a recorded field the schema does not have
/// as a lexical field.
///
/// Every recorded name is checked for `:` first (Issue #2007), whether or
/// not the schema has the field: renaming such a field in `schema.toml`
/// leaves its data in the segments, where merges keep mixing its terms with
/// another field's.
///
/// [`Engine::update_field`]: crate::engine::Engine::update_field
///
/// # Errors
///
/// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument)
/// naming the first recorded field, in name order, whose name holds `:`;
/// or else the first changed field in name order, its recorded and
/// configured options and the change's classification.
pub(crate) fn check_lexical_field_records(
    schema: &Schema,
    recorded: &std::collections::BTreeMap<String, crate::lexical::core::field::FieldOption>,
) -> crate::error::Result<()> {
    if let Some(err) = recorded
        .keys()
        .find_map(|name| field_name_colon_open_error(name))
    {
        return Err(err);
    }
    for (name, written) in recorded {
        let Some(configured) = schema.fields.get(name).filter(|option| option.is_lexical()) else {
            continue;
        };
        let written = FieldOption::from_lexical(written.clone());
        let kind = classify_change(&written, configured);
        if kind != FieldChangeKind::MetadataOnly {
            return Err(crate::error::LaurusError::invalid_argument(format!(
                "lexical field '{name}': its segments were written with {written:?}, and the \
                 schema gives {configured:?}, a change that rewrites them (classified as \
                 {kind:?}); open the index with the field as it was written, then apply the \
                 change to the open index with update_field and `reindex` enabled"
            )));
        }
    }
    Ok(())
}

/// Shared classification for the `indexed` flag of every lexical option.
/// The BKD-backed options (Integer, Float, Geo, Geo3d, DateTime) layer
/// their `multi_valued` rule on top of this in [`classify_bkd_lexical`],
/// and the term-only Boolean option does so in [`classify_term_lexical`].
///
/// Only the `false -> true` transition requires rebuilding: documents
/// ingested while the field was `indexed: false` have no postings to
/// search, so turning indexing on only takes effect for documents ingested
/// afterward unless the field is rebuilt. The reverse direction
/// (`true -> false`) leaves existing postings in place (the query parser
/// does not consult `indexed` — see `laurus/src/lexical/index/inverted/writer.rs`,
/// which is the only place `indexed` is read, at document-ingestion time),
/// so it is metadata-only, matching the same limitation `delete_field`
/// already has (Issue #1077's investigation). The BKD-backed options whose
/// queries read the field's values beside its tree rebuild in that
/// direction too: see [`classify_rewritten_bkd_lexical`].
///
/// A rebuild needs the field's original values, which only exist when
/// `old_stored` is `true` (Issue #1081: laurus's lexical rebuild sources
/// original values from the segment's own stored fields, not a document
/// store, but the constraint is the same either way — nothing is stored
/// for `stored: false` fields once a segment is sealed). Without them the
/// change can only be applied by discarding the field's existing data, so
/// it is classified `Destructive` instead of `Reindex`.
fn classify_indexed_only(
    old_indexed: bool,
    new_indexed: bool,
    old_stored: bool,
) -> FieldChangeKind {
    if !old_indexed && new_indexed {
        if old_stored {
            FieldChangeKind::Reindex
        } else {
            FieldChangeKind::Destructive
        }
    } else {
        FieldChangeKind::MetadataOnly
    }
}

/// Classification for a `doc_values` change (Issue #1047), shared by
/// every lexical field option except `Bytes` (which has no such flag).
///
/// Identical reasoning to [`classify_indexed_only`], so it delegates to
/// the same function: turning DocValues ON needs the column regenerated
/// from the field's original values (existing segments simply have no
/// column to read), so `false -> true` is `Reindex` when `old_stored`
/// (the merge/field-rebuild path detects the gap and regenerates the
/// column from `stored_fields`, Issue #1047 Phase 4) or `Destructive`
/// otherwise. `true -> false` is `MetadataOnly`: an existing column is
/// simply never consulted once every reader treats the field as
/// `doc_values: false` (`InvertedIndexWriterConfig::stores_doc_values`
/// gates every future write), so there is no correctness risk in leaving
/// stale columns on disk until the next merge reclaims the space.
fn classify_doc_values(
    old_doc_values: bool,
    new_doc_values: bool,
    old_stored: bool,
) -> FieldChangeKind {
    classify_indexed_only(old_doc_values, new_doc_values, old_stored)
}

/// Classification for `TextOption`: `indexed` follows
/// [`classify_indexed_only`]; an `analyzer` change always requires
/// rebuilding from the field's original values, since existing postings
/// were built with the old analyzer — classified `Reindex` when
/// `old.stored` (the rebuild can source original text from the segment's
/// stored fields) or `Destructive` otherwise (see
/// [`classify_indexed_only`]'s doc comment).
///
/// `term_vectors: false -> true` needs the same rebuild as an analyzer
/// change: existing postings were written without positions, and there is
/// no way to recover them other than re-deriving the field from its
/// original value — `Reindex` when `old.stored`, `Destructive` otherwise.
/// `true -> false` is `MetadataOnly`: unlike `multi_valued` (where a stale
/// on-disk shape can be misread under the new setting), a reader tells
/// positions apart per-posting via the segment's own `any_positions`
/// header, so leftover positions on disk are harmless (#1083). Nothing
/// queries them either: once the field's setting is `false`,
/// `Engine::search` rejects the phrase and span queries that would (#1247).
fn classify_text(old: &TextOption, new: &TextOption) -> FieldChangeKind {
    // Text indexes terms only (no BKD points), so its `multi_valued` rule is
    // the term-only one: a rebuild can only source the field's original
    // values from stored fields (#1175).
    let mut kind = classify_term_lexical(
        old.indexed,
        new.indexed,
        old.stored,
        old.multi_valued,
        new.multi_valued,
    );
    // A `position_increment_gap` change re-numbers the positions a
    // multi-valued field wrote, so existing postings disagree with the new
    // setting. Gated on `old.term_vectors` for the same reason
    // `term_vectors: true -> false` is metadata-only: with no positions on
    // disk the gap is unobservable, and `false -> true` already forces a
    // rebuild that applies the new gap.
    if old.position_increment_gap != new.position_increment_gap && old.term_vectors {
        kind = kind.max(if old.stored {
            FieldChangeKind::Reindex
        } else {
            FieldChangeKind::Destructive
        });
    }
    if old.analyzer != new.analyzer {
        kind = kind.max(if old.stored {
            FieldChangeKind::Reindex
        } else {
            FieldChangeKind::Destructive
        });
    }
    if !old.term_vectors && new.term_vectors {
        kind = kind.max(if old.stored {
            FieldChangeKind::Reindex
        } else {
            FieldChangeKind::Destructive
        });
    }
    // Stored tokens for highlighting (Issue #596) take effect only on an
    // indexed and stored field. Starting to store them derives them from
    // the stored values, as an analyzer change does; stopping is
    // metadata-only, as the engine reads them only where the schema says
    // so, and the next merge drops them.
    let stores_tokens = |opt: &TextOption| opt.highlight_offsets && opt.indexed && opt.stored;
    if !stores_tokens(old) && stores_tokens(new) {
        kind = kind.max(if old.stored {
            FieldChangeKind::Reindex
        } else {
            FieldChangeKind::Destructive
        });
    }
    // Reading counts (Issue #2019) take effect only on an indexed field.
    // Starting to record them counts the stored values, as an analyzer
    // change does; stopping is metadata-only, as the engine reads them
    // only where the schema says so, and the next merge drops them.
    let records_readings = |opt: &TextOption| opt.readings && opt.indexed;
    if !records_readings(old) && records_readings(new) {
        kind = kind.max(if old.stored {
            FieldChangeKind::Reindex
        } else {
            FieldChangeKind::Destructive
        });
    }
    kind
}

/// Classification shared by the BKD-backed lexical options
/// (`IntegerOption`/`FloatOption`, since #1174 `GeoOption`/`Geo3dOption`,
/// and since #1184 `DateTimeOption`):
/// `indexed` follows [`classify_indexed_only`] (`stored`-dependent, since
/// turning indexing on has no BKD points to source from for a
/// `stored: false` field that was never indexed). `multi_valued: false ->
/// true` is metadata-only (existing single values are still valid
/// single-element matches under "any match" semantics); the reverse could
/// leave stale multi-value postings misread as single-valued, so it
/// requires a rebuild: `Reindex` when `old_stored`, and `Destructive`
/// otherwise (Issue #1685). A field rebuild re-derives the field's terms
/// and points from its stored values only; it does not read them back from
/// the segment's BKD tree, as an ordinary merge does (Issue #758). The
/// rule is the one [`classify_term_lexical`] applies to Boolean, which
/// indexes terms only. All five add one rule, in
/// [`classify_rewritten_bkd_lexical`].
fn classify_bkd_lexical(
    old_indexed: bool,
    new_indexed: bool,
    old_stored: bool,
    old_multi_valued: bool,
    new_multi_valued: bool,
) -> FieldChangeKind {
    let mut kind = classify_indexed_only(old_indexed, new_indexed, old_stored);
    if old_multi_valued && !new_multi_valued {
        kind = kind.max(if old_stored {
            FieldChangeKind::Reindex
        } else {
            FieldChangeKind::Destructive
        });
    }
    kind
}

/// Classification of the BKD-backed options whose queries read the field's
/// values beside its tree: Integer, Float, DateTime and Geo, whose queries
/// scan the stored documents of a segment without the tree (Issue #1600),
/// and Geo3d, whose queries check the documents of a more selective clause
/// from DocValues (Issue #1951). [`classify_bkd_lexical`], with
/// `indexed: true -> false` rebuilding the field too, whether it is stored
/// or not (Issue #1868).
///
/// Applied as metadata only, that change would leave the segments written
/// before it with the field's tree and those written after it without one,
/// holding the values only. The whole reader then searches the joined trees
/// and misses the second group, a segment's view scans it, and a merge
/// keeps only the trees' points, beside a column of DocValues that holds the
/// second group's values too. The rebuild leaves no segment with the tree,
/// so every segment is read alike. It needs no stored value: turning
/// indexing off only drops the field's terms and points, so it is
/// `Reindex`, not `Destructive`, for a field that is not stored too.
fn classify_rewritten_bkd_lexical(
    old_indexed: bool,
    new_indexed: bool,
    old_stored: bool,
    old_multi_valued: bool,
    new_multi_valued: bool,
) -> FieldChangeKind {
    let kind = classify_bkd_lexical(
        old_indexed,
        new_indexed,
        old_stored,
        old_multi_valued,
        new_multi_valued,
    );
    if old_indexed && !new_indexed {
        kind.max(FieldChangeKind::Reindex)
    } else {
        kind
    }
}

/// Classification for the term-only lexical option (`BooleanOption`, since
/// #1180): `indexed` follows [`classify_indexed_only`], and `multi_valued`
/// follows the same shape as [`classify_bkd_lexical`] — `false -> true` is
/// metadata-only (an existing single value is a valid one-element match),
/// `true -> false` needs a rebuild so stale multi-value postings are not
/// misread as single-valued. A Boolean field's on-disk data is one
/// `"true"` / `"false"` posting per element, and the rebuild path
/// re-derives a field from its stored value, as it does for every lexical
/// option (Issue #1685). So the rebuild is `Reindex`
/// only when `old_stored`, and `Destructive` otherwise (the field's
/// existing data is discarded) — the same `stored`-dependence
/// [`classify_indexed_only`] applies to turning `indexed` on.
fn classify_term_lexical(
    old_indexed: bool,
    new_indexed: bool,
    old_stored: bool,
    old_multi_valued: bool,
    new_multi_valued: bool,
) -> FieldChangeKind {
    let mut kind = classify_indexed_only(old_indexed, new_indexed, old_stored);
    if old_multi_valued && !new_multi_valued {
        kind = kind.max(if old_stored {
            FieldChangeKind::Reindex
        } else {
            FieldChangeKind::Destructive
        });
    }
    kind
}

/// Classification for `BytesOption` (Issue #1176). `Bytes` has no `indexed`
/// flag at all — it is never lexically indexed, unlike every other option —
/// so only `multi_valued` needs a rule, following the same shape as
/// [`classify_term_lexical`]'s `multi_valued` half: `false -> true` is
/// metadata-only (an existing scalar value is a valid one-element read even
/// without a rebuild); `true -> false` needs a rebuild so a pre-existing
/// multi-valued stored value is not silently read back as absent by
/// scalar-only accessors like `DataValue::as_bytes`, which returns `None`
/// for a `BytesArray`. That rebuild is `Reindex` when `old_stored` (the
/// rebuild can recover the original values from the segment's stored
/// fields) and `Destructive` otherwise (nothing to recover from).
fn classify_bytes(
    old_multi_valued: bool,
    new_multi_valued: bool,
    old_stored: bool,
) -> FieldChangeKind {
    if old_multi_valued && !new_multi_valued {
        if old_stored {
            FieldChangeKind::Reindex
        } else {
            FieldChangeKind::Destructive
        }
    } else {
        FieldChangeKind::MetadataOnly
    }
}

/// Classification for the parameters shared by every vector variant
/// (`dimension`, `distance`, `embedder`), for a change that keeps the
/// variant (a change between variants is always `Destructive`, see
/// [`classify_change`]).
///
/// All three are [`FieldChangeKind::Destructive`]: `dimension` makes
/// existing vectors the wrong shape; `embedder` changes what a document's
/// raw input should have produced (the stored vectors were produced by the
/// old embedder); `distance` is deceptively simple but
/// `laurus/src/vector/index/config.rs` normalizes stored vectors when
/// `distance == Cosine`, so a naive rebuild under a new distance would
/// misinterpret already-normalized vectors.
///
/// # Panics
///
/// Panics if `old` or `new` is not a vector `FieldOption` — callers must
/// only invoke this after matching on a vector variant.
fn classify_vector_common(old: &FieldOption, new: &FieldOption) -> FieldChangeKind {
    let old_v = old
        .to_vector()
        .expect("classify_vector_common: `old` must be a vector FieldOption");
    let new_v = new
        .to_vector()
        .expect("classify_vector_common: `new` must be a vector FieldOption");
    if old_v.dimension() != new_v.dimension()
        || old_v.distance() != new_v.distance()
        || old.embedder_name() != new.embedder_name()
    {
        FieldChangeKind::Destructive
    } else {
        FieldChangeKind::MetadataOnly
    }
}

/// Classification for HNSW-specific parameters. `default_ef_search` and
/// `base_weight` are metadata-only: both are read only at query time
/// (`base_weight` by `VectorStore::search_impl`'s per-field query-weight
/// computation, Issue #1084; `default_ef_search` by the searcher
/// construction path), so neither needs an on-disk rebuild.
/// `Engine::update_field`'s `MetadataOnly` arm swaps both into the open
/// `VectorStore` (`VectorStore::update_field_config`), so they take effect
/// from the next search without a reopen (Issue #1494).
/// `m`/`ef_construction`/`quantizer`/`rerank_storage`/`pq_codebook_path`
/// all require rebuilding the graph from the raw vectors already on disk.
fn classify_hnsw_specific(old: &HnswOption, new: &HnswOption) -> FieldChangeKind {
    let mut kind = FieldChangeKind::MetadataOnly;
    if old.m != new.m
        || old.ef_construction != new.ef_construction
        || old.quantizer != new.quantizer
        || old.rerank_storage != new.rerank_storage
        || old.pq_codebook_path != new.pq_codebook_path
    {
        kind = kind.max(FieldChangeKind::Reindex);
    }
    kind
}

/// Classification for `MultiVector`-specific parameters (Issue #1346).
/// `storage` (the on-disk element kind) changes the LMV1 payload layout of
/// every segment already on disk, so it requires re-encoding every stored
/// vector — exactly like `quantizer` on the ANN vector kinds (see
/// `classify_flat_specific`). The rebuild decodes what is stored, so it
/// cannot restore precision a lossy kind (`Int8`, `Binary`) already
/// dropped.
///
/// `pool_factor` (token pooling) is one-way: once a field pools, the
/// original token vectors are gone (the WAL is truncated at commit and the
/// document store never keeps them). Turning pooling on (`1` → `f`) is a
/// Reindex — the stored vectors are still the original ones, and the
/// rebuild's merge pools them exactly as ingest would have. Any other
/// change of a factor already in use is Destructive.
fn classify_multi_vector_specific(
    old: &MultiVectorOption,
    new: &MultiVectorOption,
) -> FieldChangeKind {
    let mut kind = FieldChangeKind::MetadataOnly;
    if old.storage != new.storage {
        kind = kind.max(FieldChangeKind::Reindex);
    }
    if old.pool_factor != new.pool_factor {
        kind = kind.max(if old.pool_factor <= 1 {
            FieldChangeKind::Reindex
        } else {
            FieldChangeKind::Destructive
        });
    }
    kind
}

/// Classification for Flat-specific parameters. `base_weight` is
/// metadata-only (read only at query time by `VectorStore::search_impl`'s
/// per-field query-weight computation, Issue #1084 — see
/// `classify_hnsw_specific`'s doc comment for how it reaches the open
/// store); `quantizer`/`rerank_storage` require rebuilding
/// from the raw vectors already on disk.
fn classify_flat_specific(old: &FlatOption, new: &FlatOption) -> FieldChangeKind {
    if old.quantizer != new.quantizer || old.rerank_storage != new.rerank_storage {
        FieldChangeKind::Reindex
    } else {
        FieldChangeKind::MetadataOnly
    }
}

/// Classification for IVF-specific parameters. `n_probe` and `base_weight`
/// are metadata-only (search-time only; the persisted `n_probe` value's
/// read-back is discarded — see `laurus/src/vector/index/ivf/writer.rs`).
/// `base_weight` is read at query time by `VectorStore::search_impl`'s
/// per-field query-weight computation (Issue #1084) — see
/// `classify_hnsw_specific`'s doc comment for how both reach the open
/// store. `n_clusters` requires re-running k-means;
/// `quantizer`/`rerank_storage` require rebuilding from the raw vectors
/// already on disk.
fn classify_ivf_specific(old: &IvfOption, new: &IvfOption) -> FieldChangeKind {
    if old.n_clusters != new.n_clusters
        || old.quantizer != new.quantizer
        || old.rerank_storage != new.rerank_storage
    {
        FieldChangeKind::Reindex
    } else {
        FieldChangeKind::MetadataOnly
    }
}

#[derive(Default)]
pub struct SchemaBuilder {
    analyzers: BTreeMap<String, AnalyzerDefinition>,
    embedders: BTreeMap<String, EmbedderDefinition>,
    fields: BTreeMap<String, FieldOption>,
    default_fields: Vec<String>,
    dynamic_field_policy: DynamicFieldPolicy,
}

impl SchemaBuilder {
    pub fn add_field(mut self, name: impl Into<String>, option: FieldOption) -> Self {
        let name = name.into();
        self.fields.insert(name, option);
        self
    }

    pub fn add_text_field(self, name: impl Into<String>, option: impl Into<TextOption>) -> Self {
        self.add_field(name, FieldOption::Text(option.into()))
    }

    pub fn add_integer_field(
        self,
        name: impl Into<String>,
        option: impl Into<IntegerOption>,
    ) -> Self {
        self.add_field(name, FieldOption::Integer(option.into()))
    }

    pub fn add_float_field(self, name: impl Into<String>, option: impl Into<FloatOption>) -> Self {
        self.add_field(name, FieldOption::Float(option.into()))
    }

    pub fn add_boolean_field(
        self,
        name: impl Into<String>,
        option: impl Into<BooleanOption>,
    ) -> Self {
        self.add_field(name, FieldOption::Boolean(option.into()))
    }

    pub fn add_datetime_field(
        self,
        name: impl Into<String>,
        option: impl Into<DateTimeOption>,
    ) -> Self {
        self.add_field(name, FieldOption::DateTime(option.into()))
    }

    pub fn add_geo_field(self, name: impl Into<String>, option: impl Into<GeoOption>) -> Self {
        self.add_field(name, FieldOption::Geo(option.into()))
    }

    /// Add a 3D ECEF geo field, indexed in a 3D BKD tree for sphere /
    /// k-NN queries (queries themselves arrive with #300–#302).
    pub fn add_geo3d_field(self, name: impl Into<String>, option: impl Into<Geo3dOption>) -> Self {
        self.add_field(name, FieldOption::Geo3d(option.into()))
    }

    pub fn add_bytes_field(self, name: impl Into<String>, option: impl Into<BytesOption>) -> Self {
        self.add_field(name, FieldOption::Bytes(option.into()))
    }

    pub fn add_hnsw_field(self, name: impl Into<String>, option: impl Into<HnswOption>) -> Self {
        self.add_field(name, FieldOption::Hnsw(option.into()))
    }

    pub fn add_flat_field(self, name: impl Into<String>, option: impl Into<FlatOption>) -> Self {
        self.add_field(name, FieldOption::Flat(option.into()))
    }

    pub fn add_ivf_field(self, name: impl Into<String>, option: impl Into<IvfOption>) -> Self {
        self.add_field(name, FieldOption::Ivf(option.into()))
    }

    /// Add a multi-vector field holding each document's token vectors for
    /// late-interaction rescoring (Issue #1177).
    pub fn add_multi_vector_field(
        self,
        name: impl Into<String>,
        option: impl Into<MultiVectorOption>,
    ) -> Self {
        self.add_field(name, FieldOption::MultiVector(option.into()))
    }

    pub fn add_default_field(mut self, name: impl Into<String>) -> Self {
        let name = name.into();
        self.default_fields.push(name);
        self
    }

    /// Add a custom analyzer definition to the schema.
    ///
    /// # Arguments
    ///
    /// * `name` - The analyzer name (referenced from `TextOption::analyzer`).
    /// * `definition` - The analyzer definition.
    pub fn add_analyzer(mut self, name: impl Into<String>, definition: AnalyzerDefinition) -> Self {
        self.analyzers.insert(name.into(), definition);
        self
    }

    /// Add an embedder definition to the schema.
    ///
    /// # Arguments
    ///
    /// * `name` - The embedder name (referenced from vector field `embedder`).
    /// * `definition` - The embedder definition.
    pub fn add_embedder(mut self, name: impl Into<String>, definition: EmbedderDefinition) -> Self {
        self.embedders.insert(name.into(), definition);
        self
    }

    /// Sets the policy for fields not declared in the schema.
    ///
    /// See [`DynamicFieldPolicy`] for the available options. When not set,
    /// the default is [`DynamicFieldPolicy::Dynamic`].
    ///
    /// # Arguments
    ///
    /// * `policy` - The dynamic field policy to apply during ingestion.
    pub fn dynamic_field_policy(mut self, policy: DynamicFieldPolicy) -> Self {
        self.dynamic_field_policy = policy;
        self
    }

    /// Build the schema, checking it with [`Schema::validate_for_create`].
    ///
    /// # Errors
    ///
    /// Returns an error for any schema [`Schema::validate_for_create`]
    /// rejects: a reserved field or analyzer name, a field name holding
    /// `:`, or a field option its
    /// index cannot use (such as a product quantizer on a Flat or IVF
    /// field).
    pub fn try_build(self) -> crate::error::Result<Schema> {
        let schema = Schema {
            analyzers: self.analyzers,
            embedders: self.embedders,
            fields: self.fields,
            default_fields: self.default_fields,
            dynamic_field_policy: self.dynamic_field_policy,
            pending_reindex: BTreeSet::new(),
            pending_reindex_below: BTreeMap::new(),
        };
        schema.validate_for_create()?;
        Ok(schema)
    }

    /// Build the schema.
    ///
    /// # Panics
    ///
    /// Panics for any schema [`try_build`](Self::try_build) rejects. Use
    /// `try_build` for a fallible variant.
    pub fn build(self) -> Schema {
        self.try_build()
            .expect("SchemaBuilder::build: schema validation failed")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexical::core::field::TextOption;

    #[test]
    fn default_dynamic_field_policy_is_dynamic() {
        assert_eq!(DynamicFieldPolicy::default(), DynamicFieldPolicy::Dynamic);
    }

    #[test]
    fn schema_new_uses_default_policy() {
        let schema = Schema::new();
        assert_eq!(schema.dynamic_field_policy, DynamicFieldPolicy::Dynamic);
    }

    #[test]
    fn schema_builder_sets_policy() {
        let schema = Schema::builder()
            .dynamic_field_policy(DynamicFieldPolicy::Strict)
            .build();
        assert_eq!(schema.dynamic_field_policy, DynamicFieldPolicy::Strict);
    }

    #[test]
    fn validate_field_name_accepts_regular_name() {
        assert!(validate_field_name("title").is_ok());
        assert!(validate_field_name("year_2024").is_ok());
        assert!(validate_field_name("a").is_ok());
    }

    #[test]
    fn validate_field_name_accepts_id() {
        assert!(validate_field_name(RESERVED_ID_FIELD).is_ok());
    }

    #[test]
    fn validate_field_name_rejects_underscore_prefix() {
        let err = validate_field_name("_score").unwrap_err();
        assert!(
            err.to_string().contains("reserved"),
            "unexpected error: {err}"
        );
        assert!(validate_field_name("_custom").is_err());
        assert!(validate_field_name("__foo").is_err());
    }

    #[test]
    fn schema_builder_try_build_rejects_reserved_name() {
        let result = Schema::builder()
            .add_field("_bad", FieldOption::Text(TextOption::default()))
            .try_build();
        assert!(result.is_err());
    }

    #[test]
    fn schema_builder_try_build_accepts_regular_names() {
        let result = Schema::builder()
            .add_field("title", FieldOption::Text(TextOption::default()))
            .try_build();
        assert!(result.is_ok());
    }

    #[test]
    fn validate_for_create_rejects_reserved_field_name() {
        let mut schema = Schema::new();
        schema.fields.insert(
            "_score".to_string(),
            FieldOption::Text(TextOption::default()),
        );
        let msg = schema.validate_for_create().unwrap_err().to_string();
        assert!(
            msg.contains("Field name '_score' is reserved"),
            "got: {msg}"
        );
    }

    /// Issue #2007: `:` separates a field from its terms in a term key.
    #[test]
    fn validate_field_name_rejects_a_colon() {
        let mut wrong = Vec::new();
        for name in ["a:b", ":a", "a:", "a::b"] {
            match validate_field_name(name) {
                Ok(()) => wrong.push(format!("{name}: accepted")),
                Err(err) => {
                    let expected = format!(
                        "Field name '{name}' is invalid: ':' separates a field from its \
                         terms in the index, so a field name cannot contain it"
                    );
                    if !err.to_string().contains(&expected) {
                        wrong.push(format!("{name}: {err}"));
                    }
                }
            }
        }
        for name in ["a.b", "a_b", "a-b", "日本語"] {
            if let Err(err) = validate_field_name(name) {
                wrong.push(format!("{name}: {err}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn validate_for_create_rejects_a_field_name_holding_a_colon() {
        let mut schema = Schema::new();
        schema
            .fields
            .insert("a:b".to_string(), FieldOption::Text(TextOption::default()));
        let msg = schema.validate_for_create().unwrap_err().to_string();
        assert!(msg.contains("Field name 'a:b' is invalid"), "got: {msg}");
    }

    #[test]
    fn validate_for_create_accepts_id_field() {
        let mut schema = Schema::new();
        schema.fields.insert(
            RESERVED_ID_FIELD.to_string(),
            FieldOption::Text(TextOption::default()),
        );
        assert!(schema.validate_for_create().is_ok());
    }

    /// Issue #1457: a new index cannot declare a Flat or IVF field with a
    /// product quantizer.
    #[test]
    fn validate_for_create_rejects_product_quantization_on_flat_and_ivf() {
        use crate::vector::core::quantization::QuantizationMethod;

        let pq = QuantizationMethod::ProductQuantization { subvector_count: 4 };
        let cases = [
            ("Flat", FieldOption::Flat(FlatOption::new(8).quantizer(pq))),
            ("IVF", FieldOption::Ivf(IvfOption::new(8).quantizer(pq))),
        ];
        for (kind, option) in cases {
            let mut schema = Schema::new();
            schema.fields.insert("vec".to_string(), option);
            let msg = schema.validate_for_create().unwrap_err().to_string();
            assert!(
                msg.contains(&format!("field 'vec': {kind} does not support quantizer")),
                "got: {msg}"
            );
        }

        let mut schema = Schema::new();
        schema.fields.insert(
            "vec".to_string(),
            FieldOption::Flat(FlatOption::new(8).quantizer(QuantizationMethod::Float16)),
        );
        assert!(schema.validate_for_create().is_ok());
    }

    #[test]
    fn from_toml_accepts_reserved_field_name() {
        // Persisted schemas are read with from_toml, so it must keep
        // accepting a field that validate_for_create rejects (Issue #1329).
        let schema = Schema::from_toml(
            r#"
            [fields._secret.Text]
            "#,
        )
        .unwrap();
        assert!(schema.fields.contains_key("_secret"));
        assert!(schema.validate_for_create().is_err());
    }

    fn whitespace_analyzer() -> AnalyzerDefinition {
        AnalyzerDefinition {
            char_filters: vec![],
            tokenizer: self::analyzer::TokenizerConfig::Whitespace,
            token_filters: vec![],
        }
    }

    #[test]
    fn validate_for_create_rejects_reserved_analyzer_name() {
        let mut schema = Schema::new();
        schema
            .analyzers
            .insert("standard".to_string(), whitespace_analyzer());
        let msg = schema.validate_for_create().unwrap_err().to_string();
        assert!(
            msg.contains("Analyzer name 'standard' is reserved for a built-in analyzer"),
            "got: {msg}"
        );
    }

    /// Issue #1701: a `boost` token filter's factor must be finite and at
    /// least 0, the range of a query boost, since the query parser
    /// multiplies a query term's boost by it. The message names the
    /// analyzer and the filter.
    #[test]
    fn validate_for_create_checks_the_factor_of_a_boost_token_filter() {
        use self::analyzer::TokenFilterConfig;

        let with_boost = |boost: f32| {
            let mut schema = Schema::new();
            let mut definition = whitespace_analyzer();
            definition.token_filters = vec![
                TokenFilterConfig::Lowercase,
                TokenFilterConfig::Boost { boost },
            ];
            schema.analyzers.insert("a".to_string(), definition);
            schema.validate_for_create()
        };
        for boost in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
            let msg = with_boost(boost).unwrap_err().to_string();
            assert!(
                msg.contains(&format!(
                    "Analyzer 'a': token_filters[1]: boost must be finite and at least 0, got {boost}"
                )),
                "{boost}: {msg}"
            );
        }
        for boost in [0.0, 1.0, 10.0] {
            assert!(with_boost(boost).is_ok(), "{boost}");
        }
    }

    #[test]
    fn validate_for_create_accepts_japanese_and_custom_names() {
        let mut schema = Schema::new();
        schema
            .analyzers
            .insert("japanese".to_string(), whitespace_analyzer());
        schema
            .analyzers
            .insert("my_custom".to_string(), whitespace_analyzer());
        assert!(schema.validate_for_create().is_ok());
    }

    #[test]
    fn validate_for_create_reports_the_field_error_before_the_analyzer_error() {
        let mut schema = Schema::new();
        schema
            .fields
            .insert("_bad".to_string(), FieldOption::Text(TextOption::default()));
        schema
            .analyzers
            .insert("standard".to_string(), whitespace_analyzer());
        let msg = schema.validate_for_create().unwrap_err().to_string();
        assert!(msg.contains("Field name '_bad' is reserved"), "got: {msg}");
    }

    #[test]
    fn schema_builder_try_build_rejects_reserved_analyzer_name() {
        let result = Schema::builder()
            .add_analyzer("keyword", whitespace_analyzer())
            .try_build();
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("Analyzer name 'keyword' is reserved"),
            "got: {msg}"
        );
    }

    #[test]
    fn from_toml_accepts_reserved_analyzer_name() {
        // Persisted schemas are read with from_toml, so it must keep
        // accepting an entry that validate_for_create rejects.
        let schema = Schema::from_toml(
            r#"
            [analyzers.standard]
            tokenizer = { type = "whitespace" }

            [fields.body.Text]
            analyzer = "standard"
            "#,
        )
        .unwrap();
        assert!(schema.analyzers.contains_key("standard"));
        assert!(schema.validate_for_create().is_err());
    }

    #[test]
    fn schema_builder_add_geo3d_field_round_trips() {
        let schema = Schema::builder()
            .add_geo3d_field("position", Geo3dOption::default())
            .build();
        let opt = schema.fields.get("position").expect("field declared");
        match opt {
            FieldOption::Geo3d(g3d) => {
                assert!(g3d.indexed);
                assert!(g3d.stored);
            }
            other => panic!("expected FieldOption::Geo3d, got {other:?}"),
        }

        // The engine schema -> lexical schema bridge must preserve Geo3d.
        let lexical = opt.to_lexical().expect("Geo3d is a lexical field");
        assert!(matches!(
            lexical,
            crate::lexical::core::field::FieldOption::Geo3d(_)
        ));
        assert!(opt.is_lexical());
        assert!(!opt.is_vector());
    }

    #[test]
    fn dynamic_field_policy_serde_round_trip() {
        for policy in [
            DynamicFieldPolicy::Strict,
            DynamicFieldPolicy::Dynamic,
            DynamicFieldPolicy::Ignore,
        ] {
            let json = serde_json::to_string(&policy).unwrap();
            let back: DynamicFieldPolicy = serde_json::from_str(&json).unwrap();
            assert_eq!(policy, back);
        }
    }

    /// Issue #1079: an empty `pending_reindex` (the common case — no
    /// destructive `update_field` has ever been applied) is omitted from
    /// the TOML entirely, keeping `schema.toml` unchanged for schemas that
    /// never touch the new field.
    #[test]
    fn pending_reindex_empty_is_omitted_from_toml() {
        let schema = Schema::new();
        let toml = schema.to_toml().unwrap();
        assert!(
            !toml.contains("pending_reindex"),
            "empty pending_reindex should not appear in TOML: {toml}"
        );
    }

    /// Issue #1079: a non-empty `pending_reindex` round-trips through TOML,
    /// so `laurus get schema` (or reopening the index) still surfaces which
    /// fields need a rebuild.
    #[test]
    fn pending_reindex_round_trips_through_toml() {
        let mut schema = Schema::new();
        schema.pending_reindex.insert("embedding".to_string());
        schema.pending_reindex.insert("body".to_string());

        let toml = schema.to_toml().unwrap();
        let back = Schema::from_toml(&toml).unwrap();
        assert_eq!(back.pending_reindex, schema.pending_reindex);
    }

    /// Issue #1079: table-driven coverage of `classify_change` for all 12
    /// `FieldOption` variants, plus the cross-variant (lexical<->lexical,
    /// vector<->vector, lexical<->vector) rules.
    #[test]
    fn classify_change_table() {
        use crate::vector::core::distance::DistanceMetric;
        use crate::vector::core::multi_vector::MultiVectorStorage;
        use crate::vector::core::quantization::QuantizationMethod;
        use crate::vector::core::rerank::RerankStorageKind;
        use FieldChangeKind::{Destructive, MetadataOnly, Reindex};

        let text = |f: fn(TextOption) -> TextOption| FieldOption::Text(f(TextOption::default()));
        let integer = |f: fn(IntegerOption) -> IntegerOption| {
            FieldOption::Integer(f(IntegerOption::default()))
        };
        let float =
            |f: fn(FloatOption) -> FloatOption| FieldOption::Float(f(FloatOption::default()));
        let boolean = |f: fn(BooleanOption) -> BooleanOption| {
            FieldOption::Boolean(f(BooleanOption::default()))
        };
        let datetime = |f: fn(DateTimeOption) -> DateTimeOption| {
            FieldOption::DateTime(f(DateTimeOption::default()))
        };
        let geo = |f: fn(GeoOption) -> GeoOption| FieldOption::Geo(f(GeoOption::default()));
        let geo3d =
            |f: fn(Geo3dOption) -> Geo3dOption| FieldOption::Geo3d(f(Geo3dOption::default()));
        let bytes =
            |f: fn(BytesOption) -> BytesOption| FieldOption::Bytes(f(BytesOption::default()));
        let hnsw = |f: fn(HnswOption) -> HnswOption| FieldOption::Hnsw(f(HnswOption::default()));
        let flat = |f: fn(FlatOption) -> FlatOption| FieldOption::Flat(f(FlatOption::default()));
        let ivf = |f: fn(IvfOption) -> IvfOption| FieldOption::Ivf(f(IvfOption::default()));
        let multi_vector = |f: fn(MultiVectorOption) -> MultiVectorOption| {
            FieldOption::MultiVector(f(MultiVectorOption::default()))
        };

        let cases: Vec<(&str, FieldOption, FieldOption, FieldChangeKind)> = vec![
            // ---- Text ----
            (
                "text: stored toggle is metadata-only",
                text(|o| o),
                text(|o| o.stored(false)),
                MetadataOnly,
            ),
            (
                "text: indexed false->true requires reindex",
                text(|o| o.indexed(false)),
                text(|o| o.indexed(true)),
                Reindex,
            ),
            (
                "text: indexed true->false is metadata-only",
                text(|o| o.indexed(true)),
                text(|o| o.indexed(false)),
                MetadataOnly,
            ),
            (
                "text: analyzer change requires reindex",
                text(|o| o),
                text(|o| o.analyzer("english")),
                Reindex,
            ),
            (
                "text: analyzer change on a stored:false field is destructive (no original text to re-analyze)",
                text(|o| o.stored(false)),
                text(|o| o.stored(false).analyzer("english")),
                Destructive,
            ),
            (
                "text: indexed false->true on a stored:false field is destructive (no original text to index)",
                text(|o| o.stored(false).indexed(false)),
                text(|o| o.stored(false).indexed(true)),
                Destructive,
            ),
            (
                "text: term_vectors false->true requires reindex",
                text(|o| o.term_vectors(false)),
                text(|o| o.term_vectors(true)),
                Reindex,
            ),
            (
                "text: term_vectors true->false is metadata-only",
                text(|o| o.term_vectors(true)),
                text(|o| o.term_vectors(false)),
                MetadataOnly,
            ),
            (
                "text: term_vectors false->true on a stored:false field is destructive (no original text to re-derive positions from)",
                text(|o| o.stored(false).term_vectors(false)),
                text(|o| o.stored(false).term_vectors(true)),
                Destructive,
            ),
            (
                "text: multi_valued false->true is metadata-only",
                text(|o| o),
                text(|o| o.multi_valued(true)),
                MetadataOnly,
            ),
            (
                "text: multi_valued true->false requires reindex (stored fields are the only source)",
                text(|o| o.multi_valued(true)),
                text(|o| o),
                Reindex,
            ),
            (
                "text: multi_valued true->false on a stored:false field is destructive (no points to rebuild from)",
                text(|o| o.stored(false).multi_valued(true)),
                text(|o| o.stored(false)),
                Destructive,
            ),
            (
                "text: position_increment_gap change requires reindex (existing positions used the old gap)",
                text(|o| o.multi_valued(true)),
                text(|o| o.multi_valued(true).position_increment_gap(0)),
                Reindex,
            ),
            (
                "text: position_increment_gap change without term_vectors is metadata-only (no positions on disk)",
                text(|o| o.multi_valued(true).term_vectors(false)),
                text(|o| {
                    o.multi_valued(true)
                        .term_vectors(false)
                        .position_increment_gap(0)
                }),
                MetadataOnly,
            ),
            (
                "text: doc_values false->true requires reindex",
                text(|o| o.doc_values(false)),
                text(|o| o.doc_values(true)),
                Reindex,
            ),
            (
                "text: doc_values true->false is metadata-only",
                text(|o| o.doc_values(true)),
                text(|o| o.doc_values(false)),
                MetadataOnly,
            ),
            (
                "text: doc_values false->true on a stored:false field is destructive (no original value to regenerate the column from)",
                text(|o| o.stored(false).doc_values(false)),
                text(|o| o.stored(false).doc_values(true)),
                Destructive,
            ),
            // ---- Integer ----
            (
                "integer: stored toggle is metadata-only",
                integer(|o| o),
                integer(|o| o.stored(false)),
                MetadataOnly,
            ),
            (
                "integer: indexed false->true requires reindex",
                integer(|o| o.indexed(false)),
                integer(|o| o.indexed(true)),
                Reindex,
            ),
            (
                "integer: indexed true->false requires reindex (a segment without a tree is scanned, Issue #1868)",
                integer(|o| o.indexed(true)),
                integer(|o| o.indexed(false)),
                Reindex,
            ),
            (
                "integer: indexed true->false on a stored:false field requires reindex too (dropping the tree needs no stored value, Issue #1868)",
                integer(|o| o.stored(false).indexed(true)),
                integer(|o| o.stored(false).indexed(false)),
                Reindex,
            ),
            (
                "integer: multi_valued false->true is metadata-only",
                integer(|o| o),
                integer(|mut o| {
                    o.multi_valued = true;
                    o
                }),
                MetadataOnly,
            ),
            (
                "integer: multi_valued true->false requires reindex",
                integer(|mut o| {
                    o.multi_valued = true;
                    o
                }),
                integer(|o| o),
                Reindex,
            ),
            (
                "integer: indexed false->true on a stored:false field is destructive (no BKD points, never indexed)",
                integer(|o| o.stored(false).indexed(false)),
                integer(|o| o.stored(false).indexed(true)),
                Destructive,
            ),
            (
                "integer: multi_valued true->false on a stored:false field is destructive (a rebuild has no stored values to rebuild from, Issue #1685)",
                integer(|mut o| {
                    o.stored = false;
                    o.multi_valued = true;
                    o
                }),
                integer(|o| o.stored(false)),
                Destructive,
            ),
            (
                "integer: doc_values false->true requires reindex",
                integer(|o| o.doc_values(false)),
                integer(|o| o.doc_values(true)),
                Reindex,
            ),
            // ---- Float ----
            (
                "float: stored toggle is metadata-only",
                float(|o| o),
                float(|o| o.stored(false)),
                MetadataOnly,
            ),
            (
                "float: indexed false->true requires reindex",
                float(|o| o.indexed(false)),
                float(|o| o.indexed(true)),
                Reindex,
            ),
            (
                "float: indexed true->false requires reindex (a segment without a tree is scanned, Issue #1868)",
                float(|o| o.indexed(true)),
                float(|o| o.indexed(false)),
                Reindex,
            ),
            (
                "float: indexed true->false on a stored:false field requires reindex too (dropping the tree needs no stored value, Issue #1868)",
                float(|o| o.stored(false).indexed(true)),
                float(|o| o.stored(false).indexed(false)),
                Reindex,
            ),
            (
                "float: multi_valued true->false requires reindex",
                float(|mut o| {
                    o.multi_valued = true;
                    o
                }),
                float(|o| o),
                Reindex,
            ),
            (
                "float: multi_valued true->false on a stored:false field is destructive (a rebuild has no stored values to rebuild from, Issue #1685)",
                float(|mut o| {
                    o.stored = false;
                    o.multi_valued = true;
                    o
                }),
                float(|o| o.stored(false)),
                Destructive,
            ),
            // ---- Boolean ----
            (
                "boolean: stored toggle is metadata-only",
                boolean(|o| o),
                boolean(|o| o.stored(false)),
                MetadataOnly,
            ),
            (
                "boolean: indexed false->true requires reindex",
                boolean(|o| o.indexed(false)),
                boolean(|o| o.indexed(true)),
                Reindex,
            ),
            (
                "boolean: indexed true->false is metadata-only (no query scans its stored values)",
                boolean(|o| o.indexed(true)),
                boolean(|o| o.indexed(false)),
                MetadataOnly,
            ),
            (
                "boolean: doc_values true->false is metadata-only",
                boolean(|o| o.doc_values(true)),
                boolean(|o| o.doc_values(false)),
                MetadataOnly,
            ),
            (
                "boolean: multi_valued false->true is metadata-only",
                boolean(|o| o),
                boolean(|mut o| {
                    o.multi_valued = true;
                    o
                }),
                MetadataOnly,
            ),
            (
                "boolean: multi_valued true->false requires reindex (stored fields are the only source)",
                boolean(|mut o| {
                    o.multi_valued = true;
                    o
                }),
                boolean(|o| o),
                Reindex,
            ),
            (
                "boolean: multi_valued true->false on a stored:false field is destructive (no BKD points to rebuild from)",
                boolean(|mut o| {
                    o.stored = false;
                    o.multi_valued = true;
                    o
                }),
                boolean(|o| o.stored(false)),
                Destructive,
            ),
            // ---- DateTime ----
            (
                "datetime: stored toggle is metadata-only",
                datetime(|o| o),
                datetime(|o| o.stored(false)),
                MetadataOnly,
            ),
            (
                "datetime: indexed false->true requires reindex",
                datetime(|o| o.indexed(false)),
                datetime(|o| o.indexed(true)),
                Reindex,
            ),
            (
                "datetime: indexed true->false requires reindex (a segment without a tree is scanned, Issue #1868)",
                datetime(|o| o.indexed(true)),
                datetime(|o| o.indexed(false)),
                Reindex,
            ),
            (
                "datetime: indexed true->false on a stored:false field requires reindex too (dropping the tree needs no stored value, Issue #1868)",
                datetime(|o| o.stored(false).indexed(true)),
                datetime(|o| o.stored(false).indexed(false)),
                Reindex,
            ),
            (
                "datetime: multi_valued false->true is metadata-only",
                datetime(|o| o),
                datetime(|mut o| {
                    o.multi_valued = true;
                    o
                }),
                MetadataOnly,
            ),
            (
                "datetime: multi_valued true->false requires reindex",
                datetime(|mut o| {
                    o.multi_valued = true;
                    o
                }),
                datetime(|o| o),
                Reindex,
            ),
            (
                "datetime: multi_valued true->false on a stored:false field is destructive (a rebuild has no stored values to rebuild from, Issue #1685)",
                datetime(|mut o| {
                    o.stored = false;
                    o.multi_valued = true;
                    o
                }),
                datetime(|o| o.stored(false)),
                Destructive,
            ),
            // ---- Geo ----
            (
                "geo: stored toggle is metadata-only",
                geo(|o| o),
                geo(|o| o.stored(false)),
                MetadataOnly,
            ),
            (
                "geo: indexed false->true requires reindex",
                geo(|o| o.indexed(false)),
                geo(|o| o.indexed(true)),
                Reindex,
            ),
            (
                "geo: indexed true->false requires reindex (a segment without a tree is scanned, Issue #1868)",
                geo(|o| o.indexed(true)),
                geo(|o| o.indexed(false)),
                Reindex,
            ),
            (
                "geo: indexed true->false on a stored:false field requires reindex too (dropping the tree needs no stored value, Issue #1868)",
                geo(|o| o.stored(false).indexed(true)),
                geo(|o| o.stored(false).indexed(false)),
                Reindex,
            ),
            (
                "geo: multi_valued false->true is metadata-only",
                geo(|o| o),
                geo(|mut o| {
                    o.multi_valued = true;
                    o
                }),
                MetadataOnly,
            ),
            (
                "geo: multi_valued true->false requires reindex",
                geo(|mut o| {
                    o.multi_valued = true;
                    o
                }),
                geo(|o| o),
                Reindex,
            ),
            (
                "geo: multi_valued true->false on a stored:false field is destructive (a rebuild has no stored values to rebuild from, Issue #1685)",
                geo(|mut o| {
                    o.stored = false;
                    o.multi_valued = true;
                    o
                }),
                geo(|o| o.stored(false)),
                Destructive,
            ),
            // ---- Geo3d ----
            (
                "geo3d: stored toggle is metadata-only",
                geo3d(|o| o),
                geo3d(|o| o.stored(false)),
                MetadataOnly,
            ),
            (
                "geo3d: indexed false->true requires reindex",
                geo3d(|o| o.indexed(false)),
                geo3d(|o| o.indexed(true)),
                Reindex,
            ),
            (
                "geo3d: indexed true->false requires reindex (its queries check documents from DocValues, which a merge would write for documents whose points no tree holds, Issues #1868 and #1951)",
                geo3d(|o| o.indexed(true)),
                geo3d(|o| o.indexed(false)),
                Reindex,
            ),
            (
                "geo3d: indexed true->false on a stored:false field requires reindex too (dropping the tree needs no stored value, Issue #1868)",
                geo3d(|o| o.stored(false).indexed(true)),
                geo3d(|o| o.stored(false).indexed(false)),
                Reindex,
            ),
            (
                "geo3d: multi_valued false->true is metadata-only",
                geo3d(|o| o),
                geo3d(|mut o| {
                    o.multi_valued = true;
                    o
                }),
                MetadataOnly,
            ),
            (
                "geo3d: multi_valued true->false requires reindex",
                geo3d(|mut o| {
                    o.multi_valued = true;
                    o
                }),
                geo3d(|o| o),
                Reindex,
            ),
            (
                "geo3d: multi_valued true->false on a stored:false field is destructive (a rebuild has no stored values to rebuild from, Issue #1685)",
                geo3d(|mut o| {
                    o.stored = false;
                    o.multi_valued = true;
                    o
                }),
                geo3d(|o| o.stored(false)),
                Destructive,
            ),
            // ---- Bytes (no `indexed`; only `stored` and `multi_valued`) ----
            (
                "bytes: stored toggle is metadata-only",
                bytes(|o| o),
                bytes(|o| o.stored(false)),
                MetadataOnly,
            ),
            (
                "bytes: multi_valued false->true is metadata-only",
                bytes(|o| o),
                bytes(|mut o| {
                    o.multi_valued = true;
                    o
                }),
                MetadataOnly,
            ),
            (
                "bytes: multi_valued true->false requires reindex (stored fields are the only source)",
                bytes(|mut o| {
                    o.multi_valued = true;
                    o
                }),
                bytes(|o| o),
                Reindex,
            ),
            (
                "bytes: multi_valued true->false on a stored:false field is destructive (nothing to rebuild from)",
                bytes(|mut o| {
                    o.stored = false;
                    o.multi_valued = true;
                    o
                }),
                bytes(|o| o.stored(false)),
                Destructive,
            ),
            // ---- Hnsw ----
            (
                "hnsw: default_ef_search change is metadata-only",
                hnsw(|o| o),
                hnsw(|mut o| {
                    o.default_ef_search = Some(64);
                    o
                }),
                MetadataOnly,
            ),
            (
                "hnsw: base_weight change is metadata-only",
                hnsw(|o| o),
                hnsw(|mut o| {
                    o.base_weight = 2.0;
                    o
                }),
                MetadataOnly,
            ),
            (
                "hnsw: m change requires reindex",
                hnsw(|o| o),
                hnsw(|mut o| {
                    o.m = 32;
                    o
                }),
                Reindex,
            ),
            (
                "hnsw: ef_construction change requires reindex",
                hnsw(|o| o),
                hnsw(|mut o| {
                    o.ef_construction = 400;
                    o
                }),
                Reindex,
            ),
            (
                "hnsw: quantizer change requires reindex",
                hnsw(|o| o),
                hnsw(|mut o| {
                    o.quantizer = QuantizationMethod::ProductQuantization { subvector_count: 8 };
                    o
                }),
                Reindex,
            ),
            (
                "hnsw: rerank_storage change requires reindex",
                hnsw(|o| o),
                hnsw(|mut o| {
                    o.rerank_storage = Some(RerankStorageKind::F32);
                    o
                }),
                Reindex,
            ),
            (
                "hnsw: pq_codebook_path change requires reindex",
                hnsw(|o| o),
                hnsw(|mut o| {
                    o.pq_codebook_path = Some("codebook.pqcb".to_string());
                    o
                }),
                Reindex,
            ),
            (
                "hnsw: dimension change is destructive",
                hnsw(|o| o),
                hnsw(|mut o| {
                    o.dimension = 256;
                    o
                }),
                Destructive,
            ),
            (
                "hnsw: distance change is destructive",
                hnsw(|o| o),
                hnsw(|mut o| {
                    o.distance = DistanceMetric::Euclidean;
                    o
                }),
                Destructive,
            ),
            (
                "hnsw: embedder change is destructive",
                hnsw(|o| o),
                hnsw(|mut o| {
                    o.embedder = Some("new-embedder".to_string());
                    o
                }),
                Destructive,
            ),
            // ---- Flat ----
            (
                "flat: base_weight change is metadata-only",
                flat(|o| o),
                flat(|mut o| {
                    o.base_weight = 2.0;
                    o
                }),
                MetadataOnly,
            ),
            (
                "flat: quantizer change requires reindex",
                flat(|o| o),
                flat(|mut o| {
                    o.quantizer = QuantizationMethod::Float16;
                    o
                }),
                Reindex,
            ),
            (
                "flat: rerank_storage change requires reindex",
                flat(|o| o),
                flat(|mut o| {
                    o.rerank_storage = Some(RerankStorageKind::F32);
                    o
                }),
                Reindex,
            ),
            (
                "flat: dimension change is destructive",
                flat(|o| o),
                flat(|mut o| {
                    o.dimension = 256;
                    o
                }),
                Destructive,
            ),
            // ---- Ivf ----
            (
                "ivf: n_probe change is metadata-only",
                ivf(|o| o),
                ivf(|mut o| {
                    o.n_probe = 8;
                    o
                }),
                MetadataOnly,
            ),
            (
                "ivf: base_weight change is metadata-only",
                ivf(|o| o),
                ivf(|mut o| {
                    o.base_weight = 2.0;
                    o
                }),
                MetadataOnly,
            ),
            (
                "ivf: n_clusters change requires reindex",
                ivf(|o| o),
                ivf(|mut o| {
                    o.n_clusters = 200;
                    o
                }),
                Reindex,
            ),
            (
                "ivf: quantizer change requires reindex",
                ivf(|o| o),
                ivf(|mut o| {
                    o.quantizer = QuantizationMethod::Float16;
                    o
                }),
                Reindex,
            ),
            (
                "ivf: dimension change is destructive",
                ivf(|o| o),
                ivf(|mut o| {
                    o.dimension = 256;
                    o
                }),
                Destructive,
            ),
            // ---- Cross-variant: lexical <-> lexical ----
            (
                "text -> integer is a reindex (lexical type change)",
                text(|o| o),
                integer(|o| o),
                Reindex,
            ),
            (
                "bytes -> text is a reindex (lexical type change)",
                bytes(|o| o),
                text(|o| o),
                Reindex,
            ),
            (
                "text -> integer on a stored:false field is destructive (no stored values to convert, Issue #1685)",
                text(|o| o.stored(false)),
                integer(|o| o.stored(false)),
                Destructive,
            ),
            (
                "integer -> text on a stored:false field is destructive, also when the new field is stored",
                integer(|o| o.stored(false)),
                text(|o| o),
                Destructive,
            ),
            // ---- Cross-variant: vector <-> vector ----
            // The three kinds read each other's segments (Issue #1579).
            (
                "hnsw -> flat with identical dimension/distance/embedder requires reindex",
                hnsw(|o| o),
                flat(|o| o),
                Reindex,
            ),
            (
                "hnsw -> flat with a dimension change is destructive",
                hnsw(|o| o),
                flat(|mut o| {
                    o.dimension = 256;
                    o
                }),
                Destructive,
            ),
            (
                "hnsw -> flat with a distance change is destructive",
                hnsw(|o| o),
                flat(|mut o| {
                    o.distance = DistanceMetric::Euclidean;
                    o
                }),
                Destructive,
            ),
            (
                "hnsw -> flat with an embedder change is destructive",
                hnsw(|o| o),
                flat(|mut o| {
                    o.embedder = Some("other".to_string());
                    o
                }),
                Destructive,
            ),
            (
                "hnsw -> ivf with identical dimension/distance/embedder requires reindex",
                hnsw(|o| o),
                ivf(|o| o),
                Reindex,
            ),
            (
                "hnsw -> ivf with a dimension change is destructive",
                hnsw(|o| o),
                ivf(|mut o| {
                    o.dimension = 256;
                    o
                }),
                Destructive,
            ),
            (
                "hnsw -> ivf with a distance change is destructive",
                hnsw(|o| o),
                ivf(|mut o| {
                    o.distance = DistanceMetric::Euclidean;
                    o
                }),
                Destructive,
            ),
            (
                "hnsw -> ivf with an embedder change is destructive",
                hnsw(|o| o),
                ivf(|mut o| {
                    o.embedder = Some("other".to_string());
                    o
                }),
                Destructive,
            ),
            (
                "flat -> hnsw with identical dimension/distance/embedder requires reindex",
                flat(|o| o),
                hnsw(|o| o),
                Reindex,
            ),
            (
                "flat -> hnsw with a dimension change is destructive",
                flat(|o| o),
                hnsw(|mut o| {
                    o.dimension = 256;
                    o
                }),
                Destructive,
            ),
            (
                "flat -> hnsw with a distance change is destructive",
                flat(|o| o),
                hnsw(|mut o| {
                    o.distance = DistanceMetric::Euclidean;
                    o
                }),
                Destructive,
            ),
            (
                "flat -> hnsw with an embedder change is destructive",
                flat(|o| o),
                hnsw(|mut o| {
                    o.embedder = Some("other".to_string());
                    o
                }),
                Destructive,
            ),
            (
                "flat -> ivf with identical dimension/distance/embedder requires reindex",
                flat(|o| o),
                ivf(|o| o),
                Reindex,
            ),
            (
                "flat -> ivf with a dimension change is destructive",
                flat(|o| o),
                ivf(|mut o| {
                    o.dimension = 256;
                    o
                }),
                Destructive,
            ),
            (
                "flat -> ivf with a distance change is destructive",
                flat(|o| o),
                ivf(|mut o| {
                    o.distance = DistanceMetric::Euclidean;
                    o
                }),
                Destructive,
            ),
            (
                "flat -> ivf with an embedder change is destructive",
                flat(|o| o),
                ivf(|mut o| {
                    o.embedder = Some("other".to_string());
                    o
                }),
                Destructive,
            ),
            (
                "ivf -> hnsw with identical dimension/distance/embedder requires reindex",
                ivf(|o| o),
                hnsw(|o| o),
                Reindex,
            ),
            (
                "ivf -> hnsw with a dimension change is destructive",
                ivf(|o| o),
                hnsw(|mut o| {
                    o.dimension = 256;
                    o
                }),
                Destructive,
            ),
            (
                "ivf -> hnsw with a distance change is destructive",
                ivf(|o| o),
                hnsw(|mut o| {
                    o.distance = DistanceMetric::Euclidean;
                    o
                }),
                Destructive,
            ),
            (
                "ivf -> hnsw with an embedder change is destructive",
                ivf(|o| o),
                hnsw(|mut o| {
                    o.embedder = Some("other".to_string());
                    o
                }),
                Destructive,
            ),
            (
                "ivf -> flat with identical dimension/distance/embedder requires reindex",
                ivf(|o| o),
                flat(|o| o),
                Reindex,
            ),
            (
                "ivf -> flat with a dimension change is destructive",
                ivf(|o| o),
                flat(|mut o| {
                    o.dimension = 256;
                    o
                }),
                Destructive,
            ),
            (
                "ivf -> flat with a distance change is destructive",
                ivf(|o| o),
                flat(|mut o| {
                    o.distance = DistanceMetric::Euclidean;
                    o
                }),
                Destructive,
            ),
            (
                "ivf -> flat with an embedder change is destructive",
                ivf(|o| o),
                flat(|mut o| {
                    o.embedder = Some("other".to_string());
                    o
                }),
                Destructive,
            ),
            // ---- MultiVector ----
            (
                "multi_vector: unchanged options are metadata-only",
                multi_vector(|o| o),
                multi_vector(|o| o),
                MetadataOnly,
            ),
            (
                "multi_vector: dimension change is destructive",
                multi_vector(|o| o),
                multi_vector(|o| o.dimension(96)),
                Destructive,
            ),
            (
                "multi_vector: adding an embedder is destructive",
                multi_vector(|o| o),
                multi_vector(|o| o.embedder("colbert")),
                Destructive,
            ),
            (
                "multi_vector: changing the embedder is destructive",
                multi_vector(|o| o.embedder("colbert")),
                multi_vector(|o| o.embedder("colbert-small")),
                Destructive,
            ),
            (
                "multi_vector: distance change is destructive",
                multi_vector(|o| o),
                multi_vector(|o| o.distance(DistanceMetric::DotProduct)),
                Destructive,
            ),
            (
                "multi_vector: storage f32 -> f16 requires reindex (#1346)",
                multi_vector(|o| o),
                multi_vector(|o| o.storage(MultiVectorStorage::F16)),
                Reindex,
            ),
            (
                "multi_vector: storage f16 -> int8 requires reindex (#1346)",
                multi_vector(|o| o.storage(MultiVectorStorage::F16)),
                multi_vector(|o| o.storage(MultiVectorStorage::Int8)),
                Reindex,
            ),
            (
                "multi_vector: storage int8 -> f32 requires reindex (#1346)",
                multi_vector(|o| o.storage(MultiVectorStorage::Int8)),
                multi_vector(|o| o),
                Reindex,
            ),
            (
                "multi_vector: storage change combined with a destructive dimension change stays destructive",
                multi_vector(|o| o),
                multi_vector(|o| o.dimension(96).storage(MultiVectorStorage::Int8)),
                Destructive,
            ),
            (
                "multi_vector: turning pooling on requires reindex (#1346)",
                multi_vector(|o| o),
                multi_vector(|o| o.pool_factor(4)),
                Reindex,
            ),
            (
                "multi_vector: changing a pool factor in use is destructive (#1346)",
                multi_vector(|o| o.pool_factor(2)),
                multi_vector(|o| o.pool_factor(4)),
                Destructive,
            ),
            (
                "multi_vector: lowering a pool factor is destructive (#1346)",
                multi_vector(|o| o.pool_factor(4)),
                multi_vector(|o| o.pool_factor(2)),
                Destructive,
            ),
            (
                "multi_vector: turning pooling off is destructive (#1346)",
                multi_vector(|o| o.pool_factor(4)),
                multi_vector(|o| o),
                Destructive,
            ),
            (
                "multi_vector: turning pooling on with a storage change requires reindex (#1346)",
                multi_vector(|o| o),
                multi_vector(|o| o.pool_factor(4).storage(MultiVectorStorage::Int8)),
                Reindex,
            ),
            (
                "multi_vector: a storage change under an unchanged pool factor requires reindex (#1346)",
                multi_vector(|o| o.pool_factor(4)),
                multi_vector(|o| o.pool_factor(4).storage(MultiVectorStorage::Int8)),
                Reindex,
            ),
            (
                "multi_vector: changing a pool factor with a storage change stays destructive (#1346)",
                multi_vector(|o| o.pool_factor(2)),
                multi_vector(|o| o.pool_factor(3).storage(MultiVectorStorage::F16)),
                Destructive,
            ),
            (
                "multi_vector: turning pooling on with a dimension change stays destructive (#1346)",
                multi_vector(|o| o),
                multi_vector(|o| o.pool_factor(4).dimension(96)),
                Destructive,
            ),
            (
                "hnsw -> multi_vector with identical dimension/distance is destructive (different layout)",
                hnsw(|o| o),
                multi_vector(|o| o),
                Destructive,
            ),
            (
                "multi_vector -> hnsw with identical dimension/distance is destructive (different layout)",
                multi_vector(|o| o),
                hnsw(|o| o),
                Destructive,
            ),
            (
                "flat -> multi_vector with identical dimension/distance is destructive (different layout)",
                flat(|o| o),
                multi_vector(|o| o),
                Destructive,
            ),
            (
                "multi_vector -> flat with identical dimension/distance is destructive (different layout)",
                multi_vector(|o| o),
                flat(|o| o),
                Destructive,
            ),
            (
                "ivf -> multi_vector with identical dimension/distance is destructive (different layout)",
                ivf(|o| o),
                multi_vector(|o| o),
                Destructive,
            ),
            (
                "multi_vector -> ivf with identical dimension/distance is destructive (different layout)",
                multi_vector(|o| o),
                ivf(|o| o),
                Destructive,
            ),
            (
                "multi_vector -> text is destructive (different storage subsystem)",
                multi_vector(|o| o),
                text(|o| o),
                Destructive,
            ),
            // ---- Cross-variant: lexical <-> vector ----
            (
                "text -> hnsw is destructive (different storage subsystem)",
                text(|o| o),
                hnsw(|o| o),
                Destructive,
            ),
            (
                "hnsw -> text is destructive (different storage subsystem)",
                hnsw(|o| o),
                text(|o| o),
                Destructive,
            ),
        ];

        // Every case that fails is reported, not only the first.
        let failures: Vec<String> = cases
            .into_iter()
            .filter_map(|(desc, old, new, expected)| {
                let got = classify_change(&old, &new);
                (got != expected).then(|| format!("{desc}: expected {expected:?}, got {got:?}"))
            })
            .collect();
        assert!(
            failures.is_empty(),
            "cases failed:\n{}",
            failures.join("\n")
        );
    }

    /// Issues #1889 and #1902: `classify_by_data` is `Destructive` when the
    /// change discards data, or makes a lexical field that kept nothing of
    /// its values indexed, lexically or as a vector field, and `Reindex`
    /// otherwise, stored or not.
    #[test]
    fn classify_by_data_table() {
        use FieldChangeKind::{Destructive, Reindex};

        let integer = |indexed: bool, stored: bool| {
            FieldOption::Integer(IntegerOption::default().indexed(indexed).stored(stored))
        };
        let text = |indexed: bool, stored: bool| {
            FieldOption::Text(TextOption::default().indexed(indexed).stored(stored))
        };
        let bytes = |stored: bool| FieldOption::Bytes(BytesOption::default().stored(stored));
        let hnsw = |dimension: usize| {
            FieldOption::Hnsw(HnswOption {
                dimension,
                ..HnswOption::default()
            })
        };
        // (old, new, discards, expected)
        let cases = [
            // Nothing discarded: a Reindex, stored or not.
            (integer(true, false), integer(true, false), false, Reindex),
            (integer(true, true), integer(true, true), false, Reindex),
            (text(true, false), integer(true, false), false, Reindex),
            (bytes(false), bytes(false), false, Reindex),
            // Data discarded: Destructive, stored or not.
            (
                integer(true, false),
                integer(true, false),
                true,
                Destructive,
            ),
            (integer(true, true), integer(true, true), true, Destructive),
            // `indexed` turned on for a field not stored: Destructive.
            (
                integer(false, false),
                integer(true, false),
                false,
                Destructive,
            ),
            (text(false, false), text(true, true), false, Destructive),
            (integer(false, false), text(true, false), false, Destructive),
            // ... but not for a stored one, nor turned off.
            (integer(false, true), integer(true, true), false, Reindex),
            (integer(true, false), integer(false, false), false, Reindex),
            // Issue #1902: a vector change, by the data alone.
            (hnsw(2), hnsw(3), false, Reindex),
            (hnsw(2), hnsw(3), true, Destructive),
            (hnsw(2), text(true, false), false, Reindex),
            (hnsw(2), text(false, false), false, Reindex),
            (hnsw(2), text(true, true), true, Destructive),
            // Lexical to vector: by the data, unless the lexical option
            // kept nothing of a value.
            (text(true, false), hnsw(2), false, Reindex),
            (text(false, true), hnsw(2), false, Reindex),
            (integer(true, true), hnsw(2), true, Destructive),
            (text(false, false), hnsw(2), false, Destructive),
            (integer(false, false), hnsw(2), false, Destructive),
            (bytes(false), hnsw(2), false, Destructive),
            (bytes(true), hnsw(2), false, Reindex),
        ];
        let wrong: Vec<String> = cases
            .iter()
            .filter(|(old, new, discards, expected)| {
                classify_by_data(old, new, *discards) != *expected
            })
            .map(|(old, new, discards, expected)| {
                format!("{old:?} -> {new:?} discards={discards}: expected {expected:?}")
            })
            .collect();
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1685: a lexical rebuild re-derives a field from its stored
    /// values only, so `classify_change`, which reads the options alone,
    /// calls no change from a `stored: false` lexical option a
    /// [`FieldChangeKind::Reindex`]. `Engine::update_field` lowers it from
    /// the data the rebuild discards (Issue #1889). Every pair of a
    /// `stored: false` old option and a new option is checked, across the
    /// eight lexical variants and their `indexed`, `multi_valued`,
    /// `doc_values` and, for text, `term_vectors`, `position_increment_gap`
    /// and `analyzer`. A change between two variants and turning
    /// `multi_valued` off on a BKD-backed variant used to be `Reindex`.
    ///
    /// One change is a `Reindex` from a `stored: false` option on purpose
    /// (Issue #1868): turning `indexed` off on an Integer, Float, DateTime
    /// or Geo field. The rebuild reads no value; it drops the field's terms
    /// and tree, and leaves the data the new option describes, so nothing is
    /// left for `pending_reindex` to record. The check skips those pairs,
    /// and that it skips some.
    #[test]
    fn no_change_from_an_unstored_lexical_option_is_a_reindex() {
        let flags = [false, true];
        let options = |stored: bool| -> Vec<FieldOption> {
            let mut out = Vec::new();
            for indexed in flags {
                for multi_valued in flags {
                    for doc_values in flags {
                        for term_vectors in flags {
                            for gap in [50, 100] {
                                for analyzer in [None, Some("english")] {
                                    out.push(FieldOption::Text(TextOption {
                                        indexed,
                                        stored,
                                        multi_valued,
                                        doc_values,
                                        term_vectors,
                                        // Varied with `term_vectors`, which
                                        // takes both values (Issue #596).
                                        highlight_offsets: term_vectors,
                                        // Varied with `doc_values` (Issue #2019).
                                        readings: doc_values,
                                        position_increment_gap: gap,
                                        analyzer: analyzer.map(Into::into),
                                    }));
                                }
                            }
                        }
                        out.push(FieldOption::Integer(IntegerOption {
                            indexed,
                            stored,
                            multi_valued,
                            doc_values,
                        }));
                        out.push(FieldOption::Float(FloatOption {
                            indexed,
                            stored,
                            multi_valued,
                            doc_values,
                        }));
                        out.push(FieldOption::Boolean(BooleanOption {
                            indexed,
                            stored,
                            multi_valued,
                            doc_values,
                        }));
                        out.push(FieldOption::DateTime(DateTimeOption {
                            indexed,
                            stored,
                            multi_valued,
                            doc_values,
                        }));
                        out.push(FieldOption::Geo(GeoOption {
                            indexed,
                            stored,
                            multi_valued,
                            doc_values,
                        }));
                        out.push(FieldOption::Geo3d(Geo3dOption {
                            indexed,
                            stored,
                            multi_valued,
                            doc_values,
                        }));
                    }
                }
                // Bytes has no `indexed`: this loop's flag varies its
                // `multi_valued` instead.
                out.push(FieldOption::Bytes(BytesOption {
                    stored,
                    multi_valued: indexed,
                }));
            }
            out
        };
        let new_options: Vec<FieldOption> =
            options(false).into_iter().chain(options(true)).collect();
        // Turning `indexed` off within one of the five variants whose
        // queries read their values beside the tree (Issues #1868 and
        // #1951).
        let turns_scanned_indexing_off =
            |old: &FieldOption, new: &FieldOption| match (old.to_lexical(), new.to_lexical()) {
                (Some(old), Some(new)) => {
                    std::mem::discriminant(&old) == std::mem::discriminant(&new)
                        && old.rewrites_segments_on_indexed_change()
                        && old.indexed()
                        && !new.indexed()
                }
                _ => false,
            };
        let mut reindexed = Vec::new();
        let mut skipped = 0;
        for old in options(false) {
            for new in &new_options {
                if classify_change(&old, new) == FieldChangeKind::Reindex {
                    if turns_scanned_indexing_off(&old, new) {
                        skipped += 1;
                    } else {
                        reindexed.push(format!("{old:?} -> {new:?}"));
                    }
                }
            }
        }
        assert!(
            skipped > 0,
            "no pair turned indexing off on a scanned field"
        );
        assert!(
            reindexed.is_empty(),
            "{} changes from a stored:false option are Reindex, e.g. {:#?}",
            reindexed.len(),
            &reindexed[..reindexed.len().min(5)]
        );
    }

    /// Issue #1060: `Schema`'s `analyzers`/`embedders`/`fields` are
    /// `BTreeMap`s, not `HashMap`s, so `to_toml()` must produce
    /// byte-identical output across repeated calls on the same schema.
    /// With `HashMap`, table order would instead vary with the
    /// process's per-instance hash seed.
    #[test]
    fn schema_toml_serialization_is_deterministic_across_calls() {
        use crate::engine::schema::analyzer::{AnalyzerDefinition, TokenizerConfig};
        use crate::engine::schema::embedder::EmbedderDefinition;
        use crate::lexical::core::field::{BooleanOption, DateTimeOption, IntegerOption};

        let schema = Schema::builder()
            .add_text_field("title", TextOption::default())
            .add_text_field("body", TextOption::default())
            .add_integer_field("year", IntegerOption::default())
            .add_boolean_field("published", BooleanOption::default())
            .add_datetime_field("created_at", DateTimeOption::default())
            .add_analyzer(
                "analyzer_z",
                AnalyzerDefinition {
                    char_filters: vec![],
                    tokenizer: TokenizerConfig::Whitespace,
                    token_filters: vec![],
                },
            )
            .add_analyzer(
                "analyzer_a",
                AnalyzerDefinition {
                    char_filters: vec![],
                    tokenizer: TokenizerConfig::Whitespace,
                    token_filters: vec![],
                },
            )
            .add_embedder("embedder_z", EmbedderDefinition::Precomputed)
            .add_embedder("embedder_a", EmbedderDefinition::Precomputed)
            .build();

        let first = schema.to_toml().unwrap();
        for _ in 0..10 {
            assert_eq!(
                schema.to_toml().unwrap(),
                first,
                "TOML output must be byte-identical across repeated calls"
            );
        }
    }

    /// Issue #1060: a `CharFilterConfig::Mapping`'s dictionary is also a
    /// `BTreeMap` for the same reason -- it's serialized as part of the
    /// schema's `analyzers` table.
    #[test]
    fn schema_toml_serialization_is_deterministic_with_mapping_char_filter() {
        use crate::CharFilterConfig;
        use crate::engine::schema::analyzer::{AnalyzerDefinition, TokenizerConfig};

        let mut mapping = std::collections::BTreeMap::new();
        mapping.insert("z".to_string(), "zed".to_string());
        mapping.insert("a".to_string(), "ay".to_string());
        mapping.insert("m".to_string(), "em".to_string());

        let schema = Schema::builder()
            .add_analyzer(
                "with_mapping",
                AnalyzerDefinition {
                    char_filters: vec![CharFilterConfig::Mapping { mapping }],
                    tokenizer: TokenizerConfig::Whitespace,
                    token_filters: vec![],
                },
            )
            .build();

        let first = schema.to_toml().unwrap();
        for _ in 0..10 {
            assert_eq!(
                schema.to_toml().unwrap(),
                first,
                "TOML output must be byte-identical across repeated calls"
            );
        }
    }

    /// Issue #596: starting to store a field's tokens derives them from its
    /// stored values, a `Reindex`; stopping is metadata-only. The option
    /// takes effect only on an indexed and stored field, so toggling it on
    /// any other field changes nothing on disk.
    #[test]
    fn highlight_offsets_changes_are_classified_by_what_they_store() {
        let text = |indexed: bool, stored: bool, highlight_offsets: bool| {
            FieldOption::Text(
                TextOption::default()
                    .indexed(indexed)
                    .stored(stored)
                    .highlight_offsets(highlight_offsets),
            )
        };
        assert_eq!(
            classify_change(&text(true, true, false), &text(true, true, true)),
            FieldChangeKind::Reindex
        );
        assert_eq!(
            classify_change(&text(true, true, true), &text(true, true, false)),
            FieldChangeKind::MetadataOnly
        );
        assert_eq!(
            classify_change(&text(false, true, false), &text(false, true, true)),
            FieldChangeKind::MetadataOnly,
            "not indexed: no tokens"
        );
        assert_eq!(
            classify_change(&text(true, false, false), &text(true, false, true)),
            FieldChangeKind::MetadataOnly,
            "not stored: no tokens"
        );
        // A schema without the key reads as `false`.
        let without: TextOption = serde_json::from_str("{}").unwrap();
        assert!(!without.highlight_offsets);
        // An unknown key lists it, as `laurus-cli/schema_format.md` quotes.
        let unknown = serde_json::from_str::<TextOption>(r#"{"indexd": true}"#)
            .unwrap_err()
            .to_string();
        assert!(
            unknown.contains(
                "expected one of `indexed`, `stored`, `multi_valued`, `position_increment_gap`, \
                 `term_vectors`, `doc_values`, `highlight_offsets`, `readings`, `analyzer`"
            ),
            "{unknown}"
        );
    }

    /// Issue #2019: starting to record a field's readings counts them from
    /// its stored values, a `Reindex` (`Destructive` without them);
    /// stopping is metadata-only. The option takes effect only on an
    /// indexed field.
    #[test]
    fn readings_changes_are_classified_by_what_they_record() {
        let text = |indexed: bool, stored: bool, readings: bool| {
            FieldOption::Text(
                TextOption::default()
                    .indexed(indexed)
                    .stored(stored)
                    .readings(readings),
            )
        };
        assert_eq!(
            classify_change(&text(true, true, false), &text(true, true, true)),
            FieldChangeKind::Reindex
        );
        assert_eq!(
            classify_change(&text(true, false, false), &text(true, false, true)),
            FieldChangeKind::Destructive,
            "not stored: nothing to count again"
        );
        assert_eq!(
            classify_change(&text(true, true, true), &text(true, true, false)),
            FieldChangeKind::MetadataOnly
        );
        assert_eq!(
            classify_change(&text(false, true, false), &text(false, true, true)),
            FieldChangeKind::MetadataOnly,
            "not indexed: no readings"
        );
        // A schema without the key reads as `false`.
        let without: TextOption = serde_json::from_str("{}").unwrap();
        assert!(!without.readings);
    }
}
