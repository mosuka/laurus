//! MCP server implementation for the laurus search engine.
//!
//! [`LaurusMcpServer`] is a [`rmcp::ServerHandler`] that proxies MCP tool calls
//! to a running laurus-server instance via gRPC.  Use [`run`] to start the
//! server on stdio.

use std::sync::Arc;

use anyhow::Context as _;
use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::*;
use rmcp::schemars;
use rmcp::{ErrorData as McpError, ServerHandler, ServiceExt, tool, tool_handler, tool_router};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::RwLock;
use tonic::transport::Channel;
use tracing::info;

use laurus_server::proto::laurus::v1::{
    AddDocumentRequest, AddDocumentsRequest, AddFieldRequest, CommitRequest, CreateIndexRequest,
    DeleteDocumentsRequest, DeleteFieldRequest, DistanceFrom, DocumentEntry, FieldChangeKind,
    GetDocumentsRequest, GetIndexRequest, GetSchemaRequest, LexicalParams, PutDocumentRequest,
    PutDocumentsRequest, SearchBatchRequest, SearchRequest, SpellCorrectionParams,
    SuggestPhraseRequest, SuggestRequest, TrackTotalHits, UpdateFieldRequest,
    document_service_client::DocumentServiceClient, index_service_client::IndexServiceClient,
    search_service_client::SearchServiceClient,
};

use crate::convert;

// ── Parameter structs ─────────────────────────────────────────────────────────
//
// Every tool reads its arguments into one of these structs, and each sets
// `deny_unknown_fields` (Issue #1707): rmcp reads the arguments with
// `serde_json::from_value` and turns a failure into a tool error, so an
// argument a tool does not take, such as `"dryrun"` for `dry_run`, is
// reported by name before the tool runs, instead of being dropped. A tool
// that takes no arguments reads them into `NoArguments` for the same reason.
// The rule also closes each tool's input schema (`"additionalProperties":
// false`). A struct's doc comment becomes its tool's schema description, so
// the rule is stated here rather than on each struct.

/// Arguments of a tool that takes none: an empty object.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct NoArguments {}

/// Parameters for the `connect` tool.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct ConnectParams {
    /// gRPC endpoint of the laurus-server to connect to.
    ///
    /// Must include the scheme and port, for example `http://localhost:50051`.
    endpoint: String,
}

/// Parameters for the `create_index` tool.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct CreateIndexParams {
    /// Schema definition as a JSON string.
    ///
    /// The schema must conform to the laurus schema format.  See the laurus
    /// documentation for the full field type reference
    /// (Text, Integer, Float, Boolean, DateTime, Geo, Hnsw, Flat, Ivf, …).
    ///
    /// FieldOption uses serde's externally-tagged representation where the
    /// variant name is the key.  The optional `dynamic_field_policy` key
    /// (values: `"Strict"`, `"Dynamic"`, `"Ignore"`) controls how fields
    /// that appear in ingested documents but are absent from the schema
    /// are handled.  It defaults to `"Dynamic"`, which silently truncates
    /// incoming float values for integer fields (e.g. `3.14` → `3`) —
    /// use `"Strict"` if you need to reject such type mismatches.
    ///
    /// Example:
    ///
    /// ```json
    /// {
    ///   "dynamic_field_policy": "Dynamic",
    ///   "fields": {
    ///     "title": { "Text": { "indexed": true, "stored": true } },
    ///     "body":  { "Text": {} },
    ///     "score": { "Float": {} },
    ///     "vec":   { "Hnsw": { "dimension": 384 } }
    ///   }
    /// }
    /// ```
    schema_json: String,
}

/// Parameters for the `put_document` tool.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct PutDocumentParams {
    /// External document identifier (used for retrieval and deduplication).
    id: String,

    /// Document fields as a JSON object, e.g. `{"title": "Hello", "year": 2024}`.
    ///
    /// Field names and value types must match the index schema.
    fields: Value,
}

/// Parameters for the `add_document` tool.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct AddDocumentParams {
    /// External document identifier (used for retrieval and deduplication).
    id: String,

    /// Document fields as a JSON object, e.g. `{"title": "Hello", "year": 2024}`.
    ///
    /// Field names and value types must match the index schema.
    fields: Value,
}

/// Parameters for the `put_documents` / `add_documents` tools.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct BulkDocumentsParams {
    /// Array of `{"id": "...", "fields": {...}}` entries, applied
    /// sequentially in input order with one WAL fsync for the whole batch.
    ///
    /// Each entry's `fields` is a JSON object of fields matching the index
    /// schema (the same shape as the `put_document` tool's `fields`).
    documents: Vec<Value>,
}

/// Parameters for the `get_documents` tool.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct GetDocumentsParams {
    /// External document identifier to look up.
    id: String,
}

/// Parameters for the `delete_documents` tool.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct DeleteDocumentsParams {
    /// External document identifier to delete.
    id: String,
}

/// Parameters for the `search` tool.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct SearchParams {
    /// Search query string in the laurus unified query DSL.
    ///
    /// Supports three search modes in a single query string:
    ///
    /// **Lexical search** — standard text search syntax:
    /// - Term queries: `title:hello`
    /// - Boolean operators, in capitals: `AND`, `OR`, `NOT` (`a NOT b` is
    ///   `a -b`); `and`, `or` and `not` are terms
    /// - Phrase queries: `"exact phrase"`
    /// - Fuzzy queries: `roam~2`
    /// - Range queries: `date:[2024-01-01 TO 2024-12-31]`
    ///
    /// **Vector search** — semantic similarity on vector fields:
    /// - `content:"cute kitten"` — vector search on a specific field
    /// - `content:python` — unquoted text vector search
    /// - `content:"cute kitten"^0.8` — with weight/boost (a weight too
    ///   large for a 32-bit float is an error)
    ///
    /// **Hybrid search** — combine both in one query:
    /// - `title:hello content:"cute kitten"` — OR: union of lexical + vector results
    /// - `title:hello +content:"cute kitten"` — AND: only documents matching both
    query: String,

    /// Maximum number of results to return. Defaults to `10`.
    limit: Option<u32>,

    /// Number of results to skip for pagination. Defaults to `0`.
    offset: Option<u32>,

    /// Fusion algorithm for hybrid search as a JSON string. Only used when
    /// the query contains both lexical and vector clauses, but an
    /// out-of-range value is an error either way: `k` must be at least `0`,
    /// and each weight between `0` and `1` with at least one greater than
    /// `0` (Issue #1540).
    ///
    /// Examples:
    /// - `{"rrf": {"k": 60.0}}` — Reciprocal Rank Fusion (default)
    /// - `{"weighted_sum": {"lexical_weight": 0.7, "vector_weight": 0.3}}`
    fusion: Option<String>,

    /// Per-field boost factors as a JSON string. Boosts the relevance score
    /// of matches in specific fields for lexical search. Each boost must be
    /// at least `0` (Issue #1540).
    ///
    /// Example: `{"title": 2.0, "body": 1.0}`
    field_boosts: Option<String>,

    /// Request highlighted fragments per field, as a JSON string (Issue
    /// #1134). Highlighting follows this tool's lexical query; a
    /// vector-only query produces no highlights. Only `stored: true` text
    /// fields can be highlighted.
    ///
    /// Accepts either a bare field-name array or an object adding
    /// `HighlightConfig` knobs:
    /// - `["title", "body"]`
    /// - `{"fields": ["body"], "max_fragments": 2, "tag": "em"}`
    highlight: Option<String>,

    /// Rescore the top results with late interaction (ColBERT MaxSim) over a
    /// MultiVector field, as a JSON string (Issue #1351). The query is
    /// either text, embedded by the field's token-level embedder (e.g. a
    /// `candle_colbert` one), or token vectors. `window_size` (default 100,
    /// at most 10,000) is how many top results are rescored; a rescored
    /// result's score is its MaxSim.
    ///
    /// Examples:
    /// - `{"late_interaction": {"field": "body_colbert", "text": "how do lifetimes work"}}`
    /// - `{"window_size": 50, "late_interaction": {"field": "body_colbert", "vectors": [[0.1, 0.2], [0.3, 0.4]]}}`
    rescore: Option<String>,

    /// Group the results by a field's value, as a JSON string (Issue
    /// #1297). Each result is then a group's best hit, its `inner_hits` hold
    /// the group's next best hits, its `group_key` the shared value, and
    /// `limit`/`offset` count groups. `field` is `_id` (chunks added under
    /// one id share it) or a single-valued, stored Text, Integer, Float,
    /// Boolean or DateTime field; `group_size` (default 1, at most 100) is
    /// how many hits each group keeps.
    ///
    /// Examples:
    /// - `{"field": "_id"}` — each document once, by its best chunk
    /// - `{"field": "parent", "group_size": 3}`
    group_by: Option<String>,

    /// Count the matching documents and return the count as `total_hits`,
    /// `{"value": 12, "relation": "eq"}` (Issue #1472). The same value as
    /// the HTTP gateway's `track_total_hits`, not a JSON string: an integer
    /// `n` counts exactly up to `n` matches (`"relation": "gte"` from `n`
    /// on), `true` counts every match, and `false`, the default, counts
    /// nothing. A vector or hybrid search's total is a lower bound, and a
    /// grouped search counts documents, not groups.
    // Without `default`, schemars lists a `schema_with` field as required
    // (Issue #1966).
    #[serde(default)]
    #[schemars(schema_with = "track_total_hits_schema")]
    track_total_hits: Option<Value>,

    /// Correct the spelling of the query when the search finds few
    /// documents, as an object (Issue #1960): the HTTP gateway's
    /// `spell_correction`, not a JSON string. `{}` corrects with the
    /// defaults. When the search's total is below `suggest_below` (default
    /// 10), each word of the query gets suggestions from the terms of its
    /// field, and the query with its words replaced by them (a collation)
    /// is searched to see that it finds documents: the best suggestion of
    /// each word first, then the next combinations, best first, up to
    /// `max_collation_tries` (default 1) tries and `max_collations`
    /// (default 1) collations found (Issue #1991). Below `replace_below`
    /// (default 0, never), the results are the first collation's. The
    /// other keys are the `suggest` tool's settings (`num_sug` defaults to
    /// 1 here; more collations need more suggestions per word).
    /// `break_words` also splits a word into two terms ("icecream" to
    /// `"ice cream"`, a phrase in the collation) and `combine_words` joins
    /// two adjacent words into one ("ice cream" to "icecream"); both are
    /// false by default (Issue #1998). `language_model`, an object with a
    /// `field` of shingles, tries the collations in the order of an n-gram
    /// language model's score over that field instead, so that of two
    /// suggestions for a word the one the next word fits comes first; its
    /// other keys are the `suggest_phrase` tool's `smoothing`,
    /// `real_word_error_likelihood`, `gram_size` and `separator`, and
    /// `max_errors` (every word by default) (Issue #2004), and `confidence`,
    /// which tries a collation only when it scores above the query as
    /// written times it (no bound by default, 1 with `readings`).
    /// `readings`, with a `language_model`, also suggests each word the
    /// terms of its field that read as it does, for a Japanese word typed
    /// with the wrong kanji for its reading, on a field that records
    /// readings (false by default, Issue #2019). The result
    /// then has a `spell_correction` object: `suggestions` (each word with
    /// its field, offsets and suggestions), `collations` (best first, each
    /// with its `query`, its `total_hits` when `track_total_hits` asked,
    /// and the `corrections` of its words; `[]` when none found
    /// documents), and `replaced`.
    ///
    /// Example: `{"replace_below": 1, "num_sug": 2, "max_collation_tries": 4,
    /// "max_collations": 2}`
    #[serde(default)]
    #[schemars(schema_with = "spell_correction_schema")]
    spell_correction: Option<Value>,

    /// Sort the results by a field or by distance instead of by score, as
    /// an object (Issue #2143): the HTTP gateway's `lexical_params.sort_by`,
    /// not a JSON string. `field` is the field, and `order` is `asc` (the
    /// default) or `desc`; a document without a value comes last in both
    /// orders. With a `center`, a Geo or Geo3d field sorts by
    /// its distance from that point, nearest first for `asc`, and each
    /// result has its `distance` in meters; a document with several points
    /// counts with its closest one, and one without a point comes last in
    /// both orders. Only for a lexical query: a vector or hybrid one is
    /// ordered by score, so sorting it is an error.
    ///
    /// Examples:
    /// - `{"field": "year", "order": "desc"}`
    /// - `{"field": "location", "center": {"lat": 35.68, "lon": 139.77}}`
    #[serde(default)]
    #[schemars(schema_with = "sort_by_schema")]
    sort_by: Option<Value>,

    /// Return with each result its `distance` in meters from a point, as an
    /// object (Issue #2143): the HTTP gateway's `distance`, not a JSON
    /// string. `field` is a stored Geo or Geo3d field and `center` the
    /// point. It works with any kind of query and does not order the
    /// results; a `sort_by` with a `center` orders them and returns the
    /// distance without this. A document without a point has no `distance`.
    ///
    /// Example: `{"field": "location", "center": {"lat": 35.68, "lon": 139.77}}`
    #[serde(default)]
    #[schemars(schema_with = "distance_schema")]
    distance: Option<Value>,

    /// Return the hits the search collected when the server's time limit
    /// cuts it, instead of an error (Issue #1980). The result then has
    /// `"partial": true` and a `partial_reason` naming the limit and the
    /// stage cut, and its `total_hits`, if asked, is a lower bound when the
    /// cut stopped the count. Such a
    /// search stops at 90% of the server's `search_timeout_ms`, to leave the
    /// call time to answer. A partial result is correct over the part
    /// searched: a stage whose partial work would give wrong hits, such as
    /// a filter or a term expansion, gives none. Defaults to `false`.
    allow_partial_results: Option<bool>,
}

/// The input schema of the search tools' `track_total_hits` (Issue #1472):
/// a non-negative integer or a boolean, which
/// [`convert::json_to_track_total_hits`] reads.
fn track_total_hits_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": ["integer", "boolean", "null"],
        "minimum": 0,
    })
}

/// The input schema of the search tools' `spell_correction` (Issue #1960):
/// an object with the keys
/// [`SPELL_CORRECTION_KEYS`](laurus_server::convert::spell_correction::SPELL_CORRECTION_KEYS)
/// that [`convert::json_to_spell_correction`] reads, or `null`.
fn spell_correction_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
    let count = json!({"type": ["integer", "null"], "minimum": 0});
    let number = json!({"type": ["number", "null"]});
    let switch = json!({"type": ["boolean", "null"]});
    let names = |names: &[&str]| {
        let mut values: Vec<Value> = names.iter().map(|name| json!(name)).collect();
        values.push(Value::Null);
        json!({"type": ["string", "null"], "enum": values})
    };
    let modes = laurus::SuggestMode::ALL.map(laurus::SuggestMode::as_str);
    let comparators = laurus::SuggestWordComparator::ALL.map(laurus::SuggestWordComparator::as_str);
    let distances = laurus::StringDistance::ALL.map(laurus::StringDistance::as_str);
    schemars::json_schema!({
        "type": ["object", "null"],
        "properties": {
            "field": {"type": ["string", "null"]},
            "suggest_below": count,
            "replace_below": count,
            "num_sug": count,
            "suggest_mode": names(&modes),
            "max_edits": count,
            "min_prefix": count,
            "max_inspections": count,
            "accuracy": number,
            "threshold_frequency": number,
            "min_query_length": count,
            "max_query_length": count,
            "max_query_frequency": number,
            "comparator": names(&comparators),
            "max_collations": count,
            "max_collation_tries": count,
            "string_distance": names(&distances),
            "break_words": switch,
            "combine_words": switch,
            "language_model": language_model_schema_value(),
            "readings": switch,
        },
        "additionalProperties": false,
    })
}

/// The input schema of the point a distance is from (Issue #2143): the keys
/// a 2D and a 3D point are written with. The gateway also takes the other
/// [names](laurus_server::convert::sort::CENTER_KEYS) of a coordinate.
fn center_schema_value() -> Value {
    let number = |description: &str| json!({"type": "number", "description": description});
    json!({
        "type": "object",
        "description": "lat and lon for a Geo field, or x, y and z for a Geo3d field",
        "properties": {
            "lat": number("Latitude in degrees, from -90 to 90"),
            "lon": number("Longitude in degrees, from -180 to 180"),
            "x": number("Earth-centered (ECEF) x in meters"),
            "y": number("Earth-centered (ECEF) y in meters"),
            "z": number("Earth-centered (ECEF) z in meters"),
        },
        "additionalProperties": false,
    })
}

/// The input schema of the search tools' `sort_by` (Issue #2143): an object
/// with the keys
/// [`SORT_BY_KEYS`](laurus_server::convert::sort::SORT_BY_KEYS) that
/// [`convert::json_to_sort_by`] reads, or `null`.
fn sort_by_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": ["object", "null"],
        "properties": {
            "field": {"type": "string"},
            "order": {"type": "string", "enum": ["asc", "desc"]},
            "center": center_schema_value(),
        },
        "required": ["field"],
        "additionalProperties": false,
    })
}

/// The input schema of the search tools' `distance` (Issue #2143): an object
/// with the keys
/// [`DISTANCE_KEYS`](laurus_server::convert::sort::DISTANCE_KEYS) that
/// [`convert::json_to_distance`] reads, or `null`.
fn distance_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": ["object", "null"],
        "properties": {
            "field": {"type": "string"},
            "center": center_schema_value(),
        },
        "required": ["field", "center"],
        "additionalProperties": false,
    })
}

/// The input schema of a smoothing (Issue #2004): an object with one of the
/// keys
/// [`SMOOTHING_KEYS`](laurus_server::convert::phrase_suggest::SMOOTHING_KEYS),
/// each an object of the model's numbers, or `null` for the default. A
/// discount or alpha may be left out for its default; the three lambdas are
/// required, as the gateway requires them. A model set to `null` counts as
/// left out, so the object needs at least one key, and the gateway refuses
/// more than one model set.
fn smoothing_schema_value() -> Value {
    let optional = json!({"type": ["number", "null"]});
    let model = |keys: &[&str], number: &Value, required: bool| {
        let properties: serde_json::Map<String, Value> = keys
            .iter()
            .map(|key| (key.to_string(), number.clone()))
            .collect();
        let mut schema = json!({
            "type": ["object", "null"],
            "properties": properties,
            "additionalProperties": false,
        });
        if required {
            schema["required"] = json!(keys);
        }
        schema
    };
    let lambdas = ["trigram_lambda", "bigram_lambda", "unigram_lambda"];
    json!({
        "type": ["object", "null"],
        "properties": {
            "stupid_backoff": model(&["discount"], &optional, false),
            "laplace": model(&["alpha"], &optional, false),
            "linear_interpolation": model(&lambdas, &json!({"type": "number"}), true),
        },
        "minProperties": 1,
        "additionalProperties": false,
    })
}

/// The input schema of the `suggest_phrase` tool's `smoothing`.
fn smoothing_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::Schema::try_from(smoothing_schema_value()).expect("an object schema")
}

/// The input schema of a spell correction's `language_model` (Issue
/// #2004): an object with the keys
/// [`LANGUAGE_MODEL_KEYS`](laurus_server::convert::phrase_suggest::LANGUAGE_MODEL_KEYS),
/// `field` required, or `null`.
fn language_model_schema_value() -> Value {
    let number = json!({"type": ["number", "null"]});
    json!({
        "type": ["object", "null"],
        "properties": {
            "field": {"type": "string"},
            "smoothing": smoothing_schema_value(),
            "real_word_error_likelihood": number,
            "max_errors": number,
            "gram_size": {"type": ["integer", "null"], "minimum": 0},
            "separator": {"type": ["string", "null"]},
            "confidence": number,
        },
        "required": ["field"],
        "additionalProperties": false,
    })
}

/// Parameters for the `search_batch` tool.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct SearchBatchParams {
    /// Array of query strings, each in the laurus unified query DSL (same
    /// syntax as the `search` tool's `query`). All queries are executed in
    /// parallel on the server in a single round trip.
    queries: Vec<String>,

    /// Maximum number of results to return per query. Defaults to `10`.
    limit: Option<u32>,

    /// Number of results to skip per query for pagination. Defaults to `0`.
    offset: Option<u32>,

    /// Request highlighted fragments per field, as a JSON string — same
    /// format as the `search` tool's `highlight` parameter. Applied
    /// identically to every query in the batch (Issue #1134).
    highlight: Option<String>,

    /// Group each query's results by a field's value, as a JSON string —
    /// same format as the `search` tool's `group_by` parameter. Applied
    /// identically to every query in the batch (Issue #1297).
    group_by: Option<String>,

    /// Count each query's matching documents — the same value as the
    /// `search` tool's `track_total_hits` parameter (Issue #1472). Applied
    /// identically to every query in the batch; each entry of `batch` then
    /// has its own `total_hits`.
    // See `SearchParams::track_total_hits` (Issue #1966).
    #[serde(default)]
    #[schemars(schema_with = "track_total_hits_schema")]
    track_total_hits: Option<Value>,

    /// Correct the spelling of each query — the same object as the
    /// `search` tool's `spell_correction` parameter (Issue #1960). Applied
    /// identically to every query in the batch; each entry of `batch` then
    /// has its own `spell_correction`.
    #[serde(default)]
    #[schemars(schema_with = "spell_correction_schema")]
    spell_correction: Option<Value>,

    /// Sort each query's results by a field or by distance — the same
    /// object as the `search` tool's `sort_by` parameter (Issue #2143).
    /// Applied identically to every query in the batch.
    #[serde(default)]
    #[schemars(schema_with = "sort_by_schema")]
    sort_by: Option<Value>,

    /// Return the distance of each query's results from a point — the same
    /// object as the `search` tool's `distance` parameter (Issue #2143).
    /// Applied identically to every query in the batch.
    #[serde(default)]
    #[schemars(schema_with = "distance_schema")]
    distance: Option<Value>,

    /// Let each query return partial results — the same value as the
    /// `search` tool's `allow_partial_results` parameter (Issue #1980).
    /// Applied identically to every query in the batch; each entry of
    /// `batch` then carries its own `partial` mark.
    allow_partial_results: Option<bool>,
}

/// Parameters for the `suggest` tool (Issue #1945): the keys of the HTTP
/// gateway's `POST /v1/suggest` body. [`suggest_request`] writes them back
/// as that JSON and reads it with the gateway's parser, so the two take the
/// same values and refuse the same ones.
#[derive(Debug, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct SuggestParams {
    /// The indexed Text field whose analyzer analyzes `text` and whose
    /// terms are suggested. Not `_id`.
    field: String,

    /// The text to correct. Each token the field's analyzer gives gets its
    /// suggestions.
    text: String,

    /// The most suggestions per token, 1 or more. Defaults to `5`.
    num_sug: Option<u32>,

    /// When a token gets suggestions: `when_not_in_index` (the default;
    /// only a token no document holds), `more_popular` (only words more
    /// documents hold than hold the token) or `always`.
    #[serde(default)]
    #[schemars(schema_with = "suggest_mode_schema")]
    suggest_mode: Option<String>,

    /// The most edits between a suggestion and the token, 1 or 2. Defaults
    /// to `2`.
    max_edits: Option<u32>,

    /// How many leading code points a suggestion shares with the token.
    /// Defaults to `1`.
    min_prefix: Option<u32>,

    /// How many candidates are kept for each suggestion asked for, 1 or
    /// more. Defaults to `5`.
    max_inspections: Option<u32>,

    /// The least score of a suggestion, by `string_distance`
    /// (`1 - edits / length` by default). Defaults to `0.5`.
    accuracy: Option<f64>,

    /// How many documents a suggestion must be in: from 1 up, a whole
    /// number it must be in more than; below 1, a fraction of the
    /// documents. Defaults to `0`.
    threshold_frequency: Option<f64>,

    /// The shortest token, in code points, that gets suggestions. Defaults
    /// to `4`.
    min_query_length: Option<u32>,

    /// The longest token, in code points, that gets suggestions, at least
    /// `min_query_length`. No limit by default.
    max_query_length: Option<u32>,

    /// The most documents that can hold a token that gets suggestions: from
    /// 1 up, a whole number; below 1, a fraction of the documents. Defaults
    /// to `0.01`.
    max_query_frequency: Option<f64>,

    /// The order of the suggestions: `noisy_channel` (the default; by
    /// `ln(freq + 1) + edits × ln 0.003`, Issue #1944), `score` (by score,
    /// then document frequency, Lucene's default) or `frequency` (by
    /// document frequency, then score).
    #[serde(default)]
    #[schemars(schema_with = "comparator_schema")]
    comparator: Option<String>,

    /// The string distance that scores the candidates (Issue #1994):
    /// `internal` (the default; `1 − edits ÷ the shorter length`),
    /// `damerau_levenshtein` (the same values), `levenshtein`
    /// (`1 − edits ÷ the longer length`, a swap two edits), `jaro_winkler`
    /// or `ngram`, as Elasticsearch's term suggester's `string_distance`.
    #[serde(default)]
    #[schemars(schema_with = "string_distance_schema")]
    string_distance: Option<String>,
}

/// Parameters for the `suggest_phrase` tool (Issue #2004): the keys of the
/// HTTP gateway's `POST /v1/suggest_phrase` body.
/// [`suggest_phrase_request`] writes them back as that JSON and reads it
/// with the gateway's parser, so the two take the same values and refuse
/// the same ones.
#[derive(Debug, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct SuggestPhraseParams {
    /// The indexed Text field whose terms give the candidates and the
    /// n-gram frequencies, analyzed with a shingle filter that emits
    /// unigrams; the text is analyzed with its analyzer.
    field: String,

    /// The text to correct.
    text: String,

    /// The most suggestions returned, 1 to 100. Defaults to `5`.
    size: Option<u32>,

    /// The largest n-gram scored, 1 or more. Defaults to the field's
    /// shingle filter's `max_shingle_size`, or 1 without one.
    gram_size: Option<u32>,

    /// The channel score of a word kept as written, above 0. Defaults to
    /// `0.95`.
    real_word_error_likelihood: Option<f64>,

    /// A suggestion must score above the text as written times this, 0 or
    /// more. Defaults to `1.0`; `0` returns the best suggestions whatever
    /// they score.
    confidence: Option<f64>,

    /// The most words a suggestion changes, above 0: from 1, a number;
    /// below 1, a share of the words, at least 1. Defaults to `0.5`.
    max_errors: Option<f64>,

    /// What joins an n-gram's words in the field's terms: the shingle
    /// filter's `token_separator`. Defaults to a space.
    separator: Option<String>,

    /// A text of this many words or more gets no suggestion, 1 to 1000.
    /// Defaults to `10`.
    token_limit: Option<u32>,

    /// How an n-gram the field holds rarely or never gets a probability:
    /// one of `{"stupid_backoff": {"discount": 0.4}}` (the default),
    /// `{"laplace": {"alpha": 0.5}}` and `{"linear_interpolation":
    /// {"trigram_lambda": ..., "bigram_lambda": ..., "unigram_lambda":
    /// ...}}`, the lambdas summing to 1.
    #[serde(default)]
    #[schemars(schema_with = "smoothing_schema")]
    smoothing: Option<Value>,

    /// The tag before each run of changed words in a suggestion's
    /// `highlighted`, with `post_tag`. No `highlighted` by default.
    pre_tag: Option<String>,

    /// The tag after each run of changed words, with `pre_tag`.
    post_tag: Option<String>,

    /// The most candidates per word, 1 or more. Defaults to `5`.
    num_sug: Option<u32>,

    /// When a word gets candidates: `when_not_in_index` (the default),
    /// `more_popular` or `always`, as the `suggest` tool's.
    #[serde(default)]
    #[schemars(schema_with = "suggest_mode_schema")]
    suggest_mode: Option<String>,

    /// The most edits between a candidate and the word, 1 or 2. Defaults
    /// to `2`.
    max_edits: Option<u32>,

    /// How many leading code points a candidate shares with the word.
    /// Defaults to `1`.
    min_prefix: Option<u32>,

    /// How many candidates are kept for each asked for, 1 or more.
    /// Defaults to `5`.
    max_inspections: Option<u32>,

    /// The least score of a candidate. Defaults to `0.5`.
    accuracy: Option<f64>,

    /// How many documents a candidate must be in, as the `suggest` tool's.
    /// Defaults to `0`.
    threshold_frequency: Option<f64>,

    /// The shortest word, in code points, that gets candidates. Defaults
    /// to `4`.
    min_query_length: Option<u32>,

    /// The longest word, in code points, that gets candidates. No limit
    /// by default.
    max_query_length: Option<u32>,

    /// The most documents that can hold a word that gets candidates, as
    /// the `suggest` tool's. Defaults to `0.01`.
    max_query_frequency: Option<f64>,

    /// The order of a word's candidates before the most promising are
    /// kept: `score` (the default, as Elasticsearch's phrase suggester),
    /// `noisy_channel` or `frequency`.
    #[serde(default)]
    #[schemars(schema_with = "comparator_schema")]
    comparator: Option<String>,

    /// The string distance that scores the candidates, as the `suggest`
    /// tool's. Defaults to `internal`.
    #[serde(default)]
    #[schemars(schema_with = "string_distance_schema")]
    string_distance: Option<String>,

    /// Whether each word also gets the terms of the field that read as it
    /// does, for a Japanese word typed with the wrong kanji for its reading
    /// (Issue #2019). The field must record readings. Defaults to `false`.
    readings: Option<bool>,
}

/// The input schema of the `suggest` tool's `suggest_mode`: one of the
/// names [`laurus::SuggestMode::as_str`] gives, or `null`.
fn suggest_mode_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
    names_schema(laurus::SuggestMode::ALL.map(laurus::SuggestMode::as_str))
}

/// The input schema of the `suggest` tool's `comparator`: one of the names
/// [`laurus::SuggestWordComparator::as_str`] gives, or `null`.
fn comparator_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
    names_schema(laurus::SuggestWordComparator::ALL.map(laurus::SuggestWordComparator::as_str))
}

/// The input schema of the `suggest` tool's `string_distance`: one of the
/// names [`laurus::StringDistance::as_str`] gives, or `null` (Issue
/// #1994).
fn string_distance_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
    names_schema(laurus::StringDistance::ALL.map(laurus::StringDistance::as_str))
}

/// A schema that takes one of `names`, or `null` for the default.
fn names_schema<const N: usize>(names: [&str; N]) -> schemars::Schema {
    let mut values: Vec<Value> = names.iter().map(|name| json!(name)).collect();
    values.push(Value::Null);
    schemars::json_schema!({ "type": ["string", "null"], "enum": values })
}

/// Parameters for the `add_field` tool.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct AddFieldParams {
    /// The name of the new field to add.
    name: String,

    /// Field configuration as a JSON string.
    ///
    /// Uses the same externally-tagged serde representation as the schema.
    /// The variant name is the key.  Example:
    ///
    /// ```json
    /// {"Text": {"indexed": true, "stored": true}}
    /// {"Hnsw": {"dimension": 384, "distance": "Cosine"}}
    /// {"Integer": {}}
    /// ```
    field_option_json: String,
}

/// Parameters for the `delete_field` tool.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct DeleteFieldParams {
    /// The name of the field to remove from the index schema.
    name: String,
}

/// Parameters for the `update_field` tool.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct UpdateFieldParams {
    /// The name of the field to update. Must already exist.
    name: String,

    /// The field's new configuration as a JSON string.
    ///
    /// Uses the same externally-tagged serde representation as the schema.
    /// Example:
    ///
    /// ```json
    /// {"Text": {"indexed": true, "stored": true, "analyzer": "english"}}
    /// {"Hnsw": {"dimension": 384, "m": 32, "ef_construction": 400}}
    /// ```
    field_option_json: String,

    /// Opt in to a change that requires rebuilding or discarding existing
    /// on-disk data (e.g. a text field's `analyzer`, or a vector field's
    /// `dimension`). Ignored for a metadata-only change. Defaults to
    /// `false`, which rejects such a change.
    #[serde(default)]
    reindex: bool,

    /// When `true`, classifies the change and reports it without applying
    /// anything. Defaults to `false`.
    #[serde(default)]
    dry_run: bool,
}

// ── Server struct ─────────────────────────────────────────────────────────────

/// MCP server that proxies tool calls to a laurus-server gRPC instance.
///
/// The gRPC channel is stored in [`Arc<RwLock<Option<Channel>>>`].  When
/// `None`, no connection has been established yet; use the `connect` tool to
/// connect to a running laurus-server.
#[derive(Clone)]
pub struct LaurusMcpServer {
    channel: Arc<RwLock<Option<Channel>>>,
    // Consumed by the `#[tool_handler]` macro expansion; not visible to dead-code analysis.
    #[allow(dead_code)]
    tool_router: ToolRouter<LaurusMcpServer>,
}

// ── Tool implementations ───────────────────────────────────────────────────────

#[tool_router]
impl LaurusMcpServer {
    fn new(channel: Option<Channel>) -> Self {
        Self {
            channel: Arc::new(RwLock::new(channel)),
            tool_router: Self::tool_router(),
        }
    }

    /// Return a tool-level error result (not a protocol error).
    fn tool_error(msg: impl Into<String>) -> CallToolResult {
        CallToolResult::error(vec![ContentBlock::text(msg.into())])
    }

    // ── Connection tool ───────────────────────────────────────────────────────

    /// Connect to a running laurus-server gRPC endpoint.
    ///
    /// Call this tool before using any other tools when the MCP server was
    /// started without an `--endpoint` argument.  You can also call it to
    /// switch to a different laurus-server at any time.
    #[tool(
        description = "Connect to a laurus-server gRPC endpoint (e.g. http://localhost:50051). Call this before using other tools if the server was started without --endpoint."
    )]
    async fn connect(
        &self,
        Parameters(params): Parameters<ConnectParams>,
    ) -> Result<CallToolResult, McpError> {
        match Channel::from_shared(params.endpoint.clone())
            .map_err(|e| format!("{e}"))
            .map(|b| b.connect_lazy())
        {
            Ok(ch) => {
                *self.channel.write().await = Some(ch);
                info!("Connected to laurus-server at {}", params.endpoint);
                Ok(CallToolResult::success(vec![ContentBlock::text(format!(
                    "Connected to laurus-server at {}.",
                    params.endpoint
                ))]))
            }
            Err(e) => Ok(Self::tool_error(format!("Failed to connect: {e}"))),
        }
    }

    // ── Index tools ───────────────────────────────────────────────────────────

    /// Create a new search index with the provided schema.
    ///
    /// The schema describes the fields of the documents that will be indexed.
    #[tool(
        description = "Create a new search index with the provided schema. The schema_json must be a JSON string defining index fields (Text, Integer, Float, Boolean, DateTime, Bytes, Hnsw, Flat, Ivf, MultiVector, etc.). A MultiVector field holds each document's token vectors (an array of equal-length numeric arrays, e.g. ColBERT embeddings) for late-interaction rescoring and cannot be queried directly; when it names a \"candle_colbert\" embedder from the schema's embedders, documents may give it text instead, which is embedded into token vectors. An optional top-level \"dynamic_field_policy\" key controls how fields not listed in the schema are treated at ingest time: \"Strict\" rejects them, \"Dynamic\" (default) infers a type and adds the field (note: Integer fields silently truncate incoming float values), \"Ignore\" drops them silently. Call this before add_document or search if the index does not exist yet."
    )]
    async fn create_index(
        &self,
        Parameters(params): Parameters<CreateIndexParams>,
    ) -> Result<CallToolResult, McpError> {
        let channel = match self.channel.read().await.clone() {
            Some(ch) => ch,
            None => {
                return Ok(Self::tool_error(
                    "Not connected. Call the connect tool first.",
                ));
            }
        };

        let laurus_schema: laurus::Schema = match serde_json::from_str(&params.schema_json) {
            Ok(s) => s,
            Err(e) => {
                return Ok(Self::tool_error(format!(
                    "Failed to parse schema JSON: {e}"
                )));
            }
        };

        let proto_schema = laurus_server::convert::schema::to_proto(&laurus_schema);
        let request = CreateIndexRequest {
            schema: Some(proto_schema),
        };

        match IndexServiceClient::new(channel).create_index(request).await {
            Ok(_) => Ok(CallToolResult::success(vec![ContentBlock::text(
                "Index created successfully.",
            )])),
            Err(e) => Ok(Self::tool_error(format!("Failed to create index: {e}"))),
        }
    }

    /// Get statistics for the open index.
    #[tool(
        description = "Get statistics for the current search index, including document count and vector field information."
    )]
    async fn get_stats(
        &self,
        Parameters(NoArguments {}): Parameters<NoArguments>,
    ) -> Result<CallToolResult, McpError> {
        let channel = match self.channel.read().await.clone() {
            Some(ch) => ch,
            None => {
                return Ok(Self::tool_error(
                    "Not connected. Call the connect tool first.",
                ));
            }
        };

        match IndexServiceClient::new(channel)
            .get_index(GetIndexRequest {})
            .await
        {
            Ok(resp) => {
                let r = resp.into_inner();
                let output = json!({
                    "document_count": r.document_count,
                    "vector_fields": r.vector_fields.keys().collect::<Vec<_>>(),
                });
                Ok(CallToolResult::success(vec![ContentBlock::text(
                    output.to_string(),
                )]))
            }
            Err(e) => Ok(Self::tool_error(format!("Failed to get index stats: {e}"))),
        }
    }

    /// Get the current index schema.
    #[tool(
        description = "Get the current index schema, including all field definitions and their configurations. Returns the schema as a JSON object."
    )]
    async fn get_schema(
        &self,
        Parameters(NoArguments {}): Parameters<NoArguments>,
    ) -> Result<CallToolResult, McpError> {
        let channel = match self.channel.read().await.clone() {
            Some(ch) => ch,
            None => {
                return Ok(Self::tool_error(
                    "Not connected. Call the connect tool first.",
                ));
            }
        };

        match IndexServiceClient::new(channel)
            .get_schema(GetSchemaRequest {})
            .await
        {
            Ok(resp) => {
                let r = resp.into_inner();
                match r.schema {
                    Some(proto_schema) => {
                        match laurus_server::convert::schema::from_proto(&proto_schema) {
                            Ok(schema) => {
                                let json = serde_json::to_value(&schema).unwrap_or_default();
                                Ok(CallToolResult::success(vec![ContentBlock::text(
                                    json.to_string(),
                                )]))
                            }
                            Err(e) => {
                                Ok(Self::tool_error(format!("Failed to convert schema: {e}")))
                            }
                        }
                    }
                    None => Ok(Self::tool_error("No schema returned by server.")),
                }
            }
            Err(e) => Ok(Self::tool_error(format!("Failed to get schema: {e}"))),
        }
    }

    /// Dynamically add a new field to the current index.
    #[tool(
        description = "Dynamically add a new field to an existing index. The field_option_json must be a JSON string describing the field type and options (e.g. '{\"Text\": {\"indexed\": true, \"stored\": true}}', '{\"Hnsw\": {\"dimension\": 384}}', '{\"Integer\": {}}'). Returns the updated schema."
    )]
    async fn add_field(
        &self,
        Parameters(params): Parameters<AddFieldParams>,
    ) -> Result<CallToolResult, McpError> {
        let channel = match self.channel.read().await.clone() {
            Some(ch) => ch,
            None => {
                return Ok(Self::tool_error(
                    "Not connected. Call the connect tool first.",
                ));
            }
        };

        let field_option: laurus::FieldOption =
            match serde_json::from_str(&params.field_option_json) {
                Ok(fo) => fo,
                Err(e) => {
                    return Ok(Self::tool_error(format!(
                        "Failed to parse field_option_json: {e}"
                    )));
                }
            };

        let proto_field_option =
            laurus_server::convert::schema::field_option_to_proto(&field_option);
        let request = AddFieldRequest {
            name: params.name.clone(),
            field_option: Some(proto_field_option),
        };

        match IndexServiceClient::new(channel).add_field(request).await {
            Ok(resp) => {
                let r = resp.into_inner();
                let output = if let Some(schema) = r.schema {
                    let field_names: Vec<&String> = schema.fields.keys().collect();
                    json!({
                        "message": format!("Field '{}' added successfully.", params.name),
                        "fields": field_names,
                    })
                } else {
                    json!({
                        "message": format!("Field '{}' added successfully.", params.name),
                    })
                };
                Ok(CallToolResult::success(vec![ContentBlock::text(
                    output.to_string(),
                )]))
            }
            Err(e) => Ok(Self::tool_error(format!("Failed to add field: {e}"))),
        }
    }

    /// Remove a field from the index schema.
    #[tool(
        description = "Remove a field from the index schema. The field will no longer be available for indexing or searching. A lexical field's data is deleted from the index (which rewrites every segment), and a field added again with the same name starts empty. Returns the updated schema."
    )]
    async fn delete_field(
        &self,
        Parameters(params): Parameters<DeleteFieldParams>,
    ) -> Result<CallToolResult, McpError> {
        let channel = match self.channel.read().await.clone() {
            Some(ch) => ch,
            None => {
                return Ok(Self::tool_error(
                    "Not connected. Call the connect tool first.",
                ));
            }
        };

        let request = DeleteFieldRequest {
            name: params.name.clone(),
        };

        match IndexServiceClient::new(channel).delete_field(request).await {
            Ok(resp) => {
                let r = resp.into_inner();
                let output = if let Some(schema) = r.schema {
                    let field_names: Vec<&String> = schema.fields.keys().collect();
                    json!({
                        "message": format!("Field '{}' deleted successfully.", params.name),
                        "fields": field_names,
                    })
                } else {
                    json!({
                        "message": format!("Field '{}' deleted successfully.", params.name),
                    })
                };
                Ok(CallToolResult::success(vec![ContentBlock::text(
                    output.to_string(),
                )]))
            }
            Err(e) => Ok(Self::tool_error(format!("Failed to delete field: {e}"))),
        }
    }

    /// Change an existing field's type/options.
    #[tool(
        description = "Change an existing field's type/options (e.g. a text field's analyzer, or a vector field's dimension/m/ef_construction). field_option_json is a JSON string in the same format as add_field's. Metadata-only changes (e.g. default_ef_search) apply immediately; a change that requires rebuilding or discarding existing on-disk data is rejected unless reindex is true. Set dry_run to true to see how a change would be classified (metadata_only / reindex / destructive) without applying it. Returns the classification and the updated schema."
    )]
    async fn update_field(
        &self,
        Parameters(params): Parameters<UpdateFieldParams>,
    ) -> Result<CallToolResult, McpError> {
        let channel = match self.channel.read().await.clone() {
            Some(ch) => ch,
            None => {
                return Ok(Self::tool_error(
                    "Not connected. Call the connect tool first.",
                ));
            }
        };

        let field_option: laurus::FieldOption =
            match serde_json::from_str(&params.field_option_json) {
                Ok(fo) => fo,
                Err(e) => {
                    return Ok(Self::tool_error(format!(
                        "Failed to parse field_option_json: {e}"
                    )));
                }
            };

        let proto_field_option =
            laurus_server::convert::schema::field_option_to_proto(&field_option);
        let request = UpdateFieldRequest {
            name: params.name.clone(),
            field_option: Some(proto_field_option),
            reindex: params.reindex,
            dry_run: params.dry_run,
        };

        match IndexServiceClient::new(channel).update_field(request).await {
            Ok(resp) => {
                let r = resp.into_inner();
                let classification = match FieldChangeKind::try_from(r.classification) {
                    Ok(FieldChangeKind::MetadataOnly) => Some("metadata_only"),
                    Ok(FieldChangeKind::Reindex) => Some("reindex"),
                    Ok(FieldChangeKind::Destructive) => Some("destructive"),
                    Ok(FieldChangeKind::Unspecified) | Err(_) => None,
                };
                let output = if let Some(schema) = r.schema {
                    let field_names: Vec<&String> = schema.fields.keys().collect();
                    json!({
                        "message": if params.dry_run {
                            format!("Dry run: change to field '{}' classified.", params.name)
                        } else {
                            format!("Field '{}' updated successfully.", params.name)
                        },
                        "classification": classification,
                        "fields": field_names,
                    })
                } else {
                    json!({
                        "message": format!("Field '{}' updated successfully.", params.name),
                        "classification": classification,
                    })
                };
                Ok(CallToolResult::success(vec![ContentBlock::text(
                    output.to_string(),
                )]))
            }
            Err(e) => Ok(Self::tool_error(format!("Failed to update field: {e}"))),
        }
    }

    // ── Document tools ────────────────────────────────────────────────────────

    /// Put (upsert) a document into the index.
    ///
    /// If a document with the same ID already exists, all its chunks are
    /// deleted before the new document is indexed.
    #[tool(
        description = "Put (upsert) a document into the index. If a document with the same id already exists, it is replaced. Call commit after adding documents to persist changes."
    )]
    async fn put_document(
        &self,
        Parameters(params): Parameters<PutDocumentParams>,
    ) -> Result<CallToolResult, McpError> {
        let channel = match self.channel.read().await.clone() {
            Some(ch) => ch,
            None => {
                return Ok(Self::tool_error(
                    "Not connected. Call the connect tool first.",
                ));
            }
        };

        let doc = match convert::json_to_document(&json!({"fields": params.fields})) {
            Ok(d) => d,
            Err(e) => {
                return Ok(Self::tool_error(format!("Invalid document: {e}")));
            }
        };

        match DocumentServiceClient::new(channel)
            .put_document(PutDocumentRequest {
                id: params.id.clone(),
                document: Some(doc),
            })
            .await
        {
            Ok(_) => Ok(CallToolResult::success(vec![ContentBlock::text(format!(
                "Document '{}' put (upserted). Call commit to persist changes.",
                params.id
            ))])),
            Err(e) => Ok(Self::tool_error(format!("Failed to put document: {e}"))),
        }
    }

    /// Add a document as a new chunk (append, never deletes existing).
    ///
    /// Multiple chunks can share the same ID, which is useful for indexing
    /// parts of a large document (e.g. paragraphs or pages) separately.
    #[tool(
        description = "Add a document as a new chunk to the index. Unlike put_document, this appends without deleting existing documents with the same id. Useful for splitting large documents into chunks. Call commit after adding documents to persist changes."
    )]
    async fn add_document(
        &self,
        Parameters(params): Parameters<AddDocumentParams>,
    ) -> Result<CallToolResult, McpError> {
        let channel = match self.channel.read().await.clone() {
            Some(ch) => ch,
            None => {
                return Ok(Self::tool_error(
                    "Not connected. Call the connect tool first.",
                ));
            }
        };

        let doc = match convert::json_to_document(&json!({"fields": params.fields})) {
            Ok(d) => d,
            Err(e) => {
                return Ok(Self::tool_error(format!("Invalid document: {e}")));
            }
        };

        match DocumentServiceClient::new(channel)
            .add_document(AddDocumentRequest {
                id: params.id.clone(),
                document: Some(doc),
            })
            .await
        {
            Ok(_) => Ok(CallToolResult::success(vec![ContentBlock::text(format!(
                "Document '{}' added as chunk. Call commit to persist changes.",
                params.id
            ))])),
            Err(e) => Ok(Self::tool_error(format!("Failed to add document: {e}"))),
        }
    }

    /// Convert the bulk tools' JSON entries — each a `{"id": "...", "fields":
    /// {...}}` object — into proto `DocumentEntry` values, naming the
    /// offending position on the first invalid entry.
    fn bulk_entries(documents: Vec<Value>) -> Result<Vec<DocumentEntry>, String> {
        documents
            .iter()
            .enumerate()
            .map(|(index, entry)| {
                let id = entry
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("documents[{index}]: missing string \"id\""))?
                    .to_string();
                let document = convert::json_to_document(entry)
                    .map_err(|e| format!("documents[{index}]: {e}"))?;
                Ok(DocumentEntry {
                    id,
                    document: Some(document),
                })
            })
            .collect()
    }

    /// Batched upsert of documents in one round trip.
    ///
    /// Entries are applied sequentially, in input order, with one WAL fsync
    /// for the whole batch; a failure aborts at the offending entry without
    /// rolling back the already-applied prefix (retrying is idempotent).
    #[tool(
        description = "Put (upsert) MANY documents in one call. Pass documents as an array of {\"id\": \"...\", \"fields\": {...}} entries; they are applied in order (duplicate ids dedup, last wins) with one WAL fsync for the whole batch, which is much faster than calling put_document per document. Call commit afterwards to persist changes."
    )]
    async fn put_documents(
        &self,
        Parameters(params): Parameters<BulkDocumentsParams>,
    ) -> Result<CallToolResult, McpError> {
        let channel = match self.channel.read().await.clone() {
            Some(ch) => ch,
            None => {
                return Ok(Self::tool_error(
                    "Not connected. Call the connect tool first.",
                ));
            }
        };

        let documents = match Self::bulk_entries(params.documents) {
            Ok(entries) => entries,
            Err(e) => return Ok(Self::tool_error(format!("Invalid batch: {e}"))),
        };

        match DocumentServiceClient::new(channel)
            .put_documents(PutDocumentsRequest { documents })
            .await
        {
            Ok(resp) => Ok(CallToolResult::success(vec![ContentBlock::text(format!(
                "{} documents put (upserted). Call commit to persist changes.",
                resp.into_inner().applied
            ))])),
            Err(e) => Ok(Self::tool_error(format!("Failed to put documents: {e}"))),
        }
    }

    /// Batched chunk append of documents in one round trip.
    ///
    /// Like `put_documents` but never deletes existing documents, so a batch
    /// may repeat an id to add multiple chunks of one logical document.
    #[tool(
        description = "Add MANY documents as new chunks in one call. Pass documents as an array of {\"id\": \"...\", \"fields\": {...}} entries; unlike put_documents, existing documents are never deleted, so repeating an id adds multiple chunks. One WAL fsync covers the whole batch. Call commit afterwards to persist changes."
    )]
    async fn add_documents(
        &self,
        Parameters(params): Parameters<BulkDocumentsParams>,
    ) -> Result<CallToolResult, McpError> {
        let channel = match self.channel.read().await.clone() {
            Some(ch) => ch,
            None => {
                return Ok(Self::tool_error(
                    "Not connected. Call the connect tool first.",
                ));
            }
        };

        let documents = match Self::bulk_entries(params.documents) {
            Ok(entries) => entries,
            Err(e) => return Ok(Self::tool_error(format!("Invalid batch: {e}"))),
        };

        match DocumentServiceClient::new(channel)
            .add_documents(AddDocumentsRequest { documents })
            .await
        {
            Ok(resp) => Ok(CallToolResult::success(vec![ContentBlock::text(format!(
                "{} documents added as chunks. Call commit to persist changes.",
                resp.into_inner().applied
            ))])),
            Err(e) => Ok(Self::tool_error(format!("Failed to add documents: {e}"))),
        }
    }

    /// Get all stored documents for a given ID.
    #[tool(
        description = "Retrieve all stored documents (including chunks) by external ID. Returns a JSON array of documents matching the ID."
    )]
    async fn get_documents(
        &self,
        Parameters(params): Parameters<GetDocumentsParams>,
    ) -> Result<CallToolResult, McpError> {
        let channel = match self.channel.read().await.clone() {
            Some(ch) => ch,
            None => {
                return Ok(Self::tool_error(
                    "Not connected. Call the connect tool first.",
                ));
            }
        };

        match DocumentServiceClient::new(channel)
            .get_documents(GetDocumentsRequest {
                id: params.id.clone(),
            })
            .await
        {
            Ok(resp) => {
                let json_docs: Vec<Value> = resp
                    .into_inner()
                    .documents
                    .iter()
                    .map(convert::document_to_json)
                    .collect();
                let output = json!({
                    "id": params.id,
                    "documents": json_docs,
                });
                Ok(CallToolResult::success(vec![ContentBlock::text(
                    output.to_string(),
                )]))
            }
            Err(e) => Ok(Self::tool_error(format!("Failed to get documents: {e}"))),
        }
    }

    /// Delete all documents (including chunks) with the given external ID.
    #[tool(
        description = "Delete all documents and chunks sharing the given external ID from the index. Call commit to persist changes."
    )]
    async fn delete_documents(
        &self,
        Parameters(params): Parameters<DeleteDocumentsParams>,
    ) -> Result<CallToolResult, McpError> {
        let channel = match self.channel.read().await.clone() {
            Some(ch) => ch,
            None => {
                return Ok(Self::tool_error(
                    "Not connected. Call the connect tool first.",
                ));
            }
        };

        match DocumentServiceClient::new(channel)
            .delete_documents(DeleteDocumentsRequest {
                id: params.id.clone(),
            })
            .await
        {
            Ok(_) => Ok(CallToolResult::success(vec![ContentBlock::text(format!(
                "Documents '{}' deleted. Call commit to persist changes.",
                params.id
            ))])),
            Err(e) => Ok(Self::tool_error(format!("Failed to delete documents: {e}"))),
        }
    }

    /// Commit pending changes to disk.
    #[tool(
        description = "Commit pending changes to disk. Must be called after put_document, add_document, or delete_documents to make changes searchable and durable."
    )]
    async fn commit(
        &self,
        Parameters(NoArguments {}): Parameters<NoArguments>,
    ) -> Result<CallToolResult, McpError> {
        let channel = match self.channel.read().await.clone() {
            Some(ch) => ch,
            None => {
                return Ok(Self::tool_error(
                    "Not connected. Call the connect tool first.",
                ));
            }
        };

        match DocumentServiceClient::new(channel)
            .commit(CommitRequest {})
            .await
        {
            Ok(_) => Ok(CallToolResult::success(vec![ContentBlock::text(
                "Changes committed successfully.",
            )])),
            Err(e) => Ok(Self::tool_error(format!("Failed to commit: {e}"))),
        }
    }

    // ── Search tools ──────────────────────────────────────────────────────────

    /// Search documents using the laurus unified query DSL.
    #[tool(
        description = "Search documents using the laurus unified query DSL. Supports three modes: (1) Lexical search: term queries (title:hello), boolean operators in capitals (AND, OR, NOT; lowercase and/or/not are terms), phrase queries (\"exact phrase\"), fuzzy queries (roam~2), range queries (field:[from TO to]). (2) Vector search: field:\"text\" on a vector field of the schema for semantic similarity (content:\"cute kitten\", content:\"cute kitten\"^0.8). (3) Hybrid search: mix both in one query (title:hello content:\"cute kitten\"). Optionally rescores the top results with late interaction over a MultiVector field (rescore parameter; query text needs a candle_colbert embedder on the field), and groups the results by a field's value (group_by parameter, e.g. _id to return each chunked document once). Counts the matching documents when asked (track_total_hits parameter: an integer threshold, true for an exact count; none by default). Corrects the spelling of the query when it finds few documents (spell_correction parameter, an object; {} for the defaults): suggests a correction for each word from the index's terms and reports the corrected queries (collations) that find documents, best first (max_collation_tries and max_collations try and return more than one; break_words and combine_words also split a word into two terms and join two adjacent words into one; language_model, with a field of shingles, tries them in the order of an n-gram language model instead, so that the suggestion the next word fits comes first, and with its confidence only those that score above the query as written times it; readings, with a language_model, also suggests the terms that read as each word does, for a Japanese word typed with the wrong kanji for its reading), searching the first in place of the query only below replace_below. Sorts the results of a lexical query by a field or by the distance from a point (sort_by parameter, an object), and returns each result's distance from a point for any query (distance parameter, an object). Returns what the search collected instead of an error when the server's time limit cuts it, if asked (allow_partial_results parameter; the search then stops at 90% of the limit, and a stage whose partial work would give wrong hits gives none; the call still fails at the full limit when its work is not done by then). Returns JSON with the array of results (id, score, distance in meters when asked for or sorted by, fields, highlights when requested via the highlight parameter, group_key and inner_hits when grouped), total_hits ({value, relation: eq or gte}) when track_total_hits asked for it, spell_correction ({suggestions, collations: [{query, total_hits, corrections}], replaced}) when asked for, and partial (true) with partial_reason when the time limit cut a search that allowed partial results."
    )]
    async fn search(
        &self,
        Parameters(params): Parameters<SearchParams>,
    ) -> Result<CallToolResult, McpError> {
        let channel = match self.channel.read().await.clone() {
            Some(ch) => ch,
            None => {
                return Ok(Self::tool_error(
                    "Not connected. Call the connect tool first.",
                ));
            }
        };

        let request = match search_request(params) {
            Ok(request) => request,
            Err(e) => return Ok(Self::tool_error(e)),
        };

        match SearchServiceClient::new(channel).search(request).await {
            Ok(resp) => {
                let output = convert::search_response_to_json(&resp.into_inner());
                Ok(CallToolResult::success(vec![ContentBlock::text(
                    output.to_string(),
                )]))
            }
            Err(e) => Ok(Self::tool_error(format!("Search failed: {e}"))),
        }
    }

    #[tool(
        description = "Execute multiple independent searches in a single round trip. Takes an array of query strings (each in the laurus unified query DSL, same syntax as the search tool) and runs them in parallel on the server. The same limit, offset, highlight, group_by, track_total_hits, spell_correction, sort_by, distance and allow_partial_results settings apply to every query. Returns JSON with a `batch` array; batch[i] holds the results (id, score, distance when asked for or sorted by, fields, highlights when requested, group_key and inner_hits when grouped) for queries[i], with its total_hits and spell_correction when asked for, and its partial mark when cut, in input order. Useful for agents issuing several sub-queries per turn."
    )]
    async fn search_batch(
        &self,
        Parameters(params): Parameters<SearchBatchParams>,
    ) -> Result<CallToolResult, McpError> {
        let channel = match self.channel.read().await.clone() {
            Some(ch) => ch,
            None => {
                return Ok(Self::tool_error(
                    "Not connected. Call the connect tool first.",
                ));
            }
        };

        let request = match search_batch_request(params) {
            Ok(request) => request,
            Err(e) => return Ok(Self::tool_error(e)),
        };

        // After the parameters are checked, so an empty batch still rejects
        // a malformed `highlight` or `group_by` (Issue #1523).
        if request.queries.is_empty() {
            let output = json!({ "batch": [] });
            return Ok(CallToolResult::success(vec![ContentBlock::text(
                output.to_string(),
            )]));
        }

        match SearchServiceClient::new(channel)
            .search_batch(request)
            .await
        {
            Ok(resp) => {
                let batch: Vec<Value> = resp
                    .into_inner()
                    .results
                    .iter()
                    .map(convert::search_response_to_json)
                    .collect();

                let output = json!({ "batch": batch });
                Ok(CallToolResult::success(vec![ContentBlock::text(
                    output.to_string(),
                )]))
            }
            Err(e) => Ok(Self::tool_error(format!("Batch search failed: {e}"))),
        }
    }

    /// Suggest spelling corrections for each word of a text (Issue #1945).
    #[tool(
        description = "Suggest spelling corrections for each word of a text from the terms of an indexed Text field, as Elasticsearch's term suggester does. The text is analyzed with the field's analyzer, and each token gets up to num_sug suggestions (default 5) from the committed index, best first. By default only a token no document holds gets suggestions (suggest_mode: when_not_in_index, more_popular or always), and a token is never its own suggestion. The other parameters are the spell checker's settings: max_edits, min_prefix, max_inspections, accuracy, threshold_frequency, min_query_length, max_query_length, max_query_frequency, comparator (noisy_channel, the default, score or frequency) and string_distance (internal, the default, damerau_levenshtein, levenshtein, jaro_winkler or ngram, the measure that scores the candidates). Returns JSON {tokens: [{token, start_offset, end_offset, suggestions: [{word, score, freq}]}]}, with the token's byte offsets in the text, one entry per token, a token without suggestions too. Useful to correct a query's words before searching it, or to offer \"did you mean\" when a search finds little."
    )]
    async fn suggest(
        &self,
        Parameters(params): Parameters<SuggestParams>,
    ) -> Result<CallToolResult, McpError> {
        let channel = match self.channel.read().await.clone() {
            Some(ch) => ch,
            None => {
                return Ok(Self::tool_error(
                    "Not connected. Call the connect tool first.",
                ));
            }
        };

        let request = match suggest_request(&params) {
            Ok(request) => request,
            Err(e) => return Ok(Self::tool_error(e)),
        };

        match SearchServiceClient::new(channel).suggest(request).await {
            Ok(resp) => {
                let output = laurus_server::convert::suggest::response_to_json(&resp.into_inner());
                Ok(CallToolResult::success(vec![ContentBlock::text(
                    output.to_string(),
                )]))
            }
            Err(e) => Ok(Self::tool_error(format!("Suggest failed: {e}"))),
        }
    }

    /// Suggest corrections of a whole text (Issue #2004).
    #[tool(
        description = "Suggest corrections of a whole text from an indexed Text field analyzed with shingles (word n-grams that include the single words), as Elasticsearch's phrase suggester does: each word's candidates come from the field's terms, and each combination is scored by how likely each word is written for its correction and how likely the corrected words follow each other, from the n-grams' frequencies in the field. Returns up to size suggestions (default 5) that score above the text as written times confidence (default 1.0; 0 returns the best whatever they score). Settings: gram_size, real_word_error_likelihood (0.95), max_errors (0.5: a number from 1, a share of the words below), separator (the shingle filter's token_separator), token_limit (10), smoothing (an object with one of stupid_backoff {discount}, laplace {alpha} and linear_interpolation {trigram_lambda, bigram_lambda, unigram_lambda}), pre_tag and post_tag (around each run of changed words in highlighted), readings (false; true also offers each word the terms of the field that read as it does, for a Japanese word typed with the wrong kanji for its reading, on a field that records readings), and the spell checker's settings as the suggest tool's (num_sug 5, suggest_mode, comparator score by default, ...). Returns JSON {suggestions: [{text, score, highlighted}]}, best first, highlighted only when pre_tag and post_tag are set."
    )]
    async fn suggest_phrase(
        &self,
        Parameters(params): Parameters<SuggestPhraseParams>,
    ) -> Result<CallToolResult, McpError> {
        let channel = match self.channel.read().await.clone() {
            Some(ch) => ch,
            None => {
                return Ok(Self::tool_error(
                    "Not connected. Call the connect tool first.",
                ));
            }
        };

        let request = match suggest_phrase_request(&params) {
            Ok(request) => request,
            Err(e) => return Ok(Self::tool_error(e)),
        };

        match SearchServiceClient::new(channel)
            .suggest_phrase(request)
            .await
        {
            Ok(resp) => {
                let output =
                    laurus_server::convert::phrase_suggest::response_to_json(&resp.into_inner());
                Ok(CallToolResult::success(vec![ContentBlock::text(
                    output.to_string(),
                )]))
            }
            Err(e) => Ok(Self::tool_error(format!("Phrase suggest failed: {e}"))),
        }
    }
}

/// Build the `suggest_phrase` tool's gRPC request from its parameters
/// (Issue #2004): write them back as the JSON body of the HTTP gateway's
/// `POST /v1/suggest_phrase`, an unset parameter as `null`, and read it
/// with the gateway's parser.
///
/// # Errors
///
/// Returns the tool error message: a name the parser does not know, or a
/// malformed smoothing, naming the parameter.
fn suggest_phrase_request(params: &SuggestPhraseParams) -> Result<SuggestPhraseRequest, String> {
    let json = serde_json::to_value(params).map_err(|e| format!("Invalid parameters: {e}"))?;
    laurus_server::convert::phrase_suggest::request_from_json(&json)
}

// ── Suggest requests ──────────────────────────────────────────────────────────

/// Build the `suggest` tool's gRPC request from its parameters (Issue
/// #1945): write them back as the JSON body of the HTTP gateway's
/// `POST /v1/suggest`, an unset parameter as `null`, and read it with the
/// gateway's parser.
///
/// # Errors
///
/// Returns the tool error message: a mode, comparator or string distance
/// name the parser does not know, naming the parameter.
fn suggest_request(params: &SuggestParams) -> Result<SuggestRequest, String> {
    let json = serde_json::to_value(params).map_err(|e| format!("Invalid parameters: {e}"))?;
    laurus_server::convert::suggest::request_from_json(&json)
}

// ── Search requests ───────────────────────────────────────────────────────────

/// Parse the optional JSON-string tool parameter `name` with `parse`; the
/// error is the tool error message.
fn parse_json_param<T>(
    name: &str,
    json: Option<&String>,
    parse: impl FnOnce(&str) -> anyhow::Result<T>,
) -> Result<Option<T>, String> {
    json.map(|json| parse(json).map_err(|e| format!("Invalid {name} JSON: {e}")))
        .transpose()
}

/// Build the `search` tool's gRPC request from its parameters.
///
/// # Errors
///
/// Returns the tool error message of the first malformed JSON parameter.
fn search_request(params: SearchParams) -> Result<SearchRequest, String> {
    let fusion = parse_json_param(
        "fusion",
        params.fusion.as_ref(),
        convert::json_to_fusion_algorithm,
    )?;
    let field_boosts = parse_json_param(
        "field_boosts",
        params.field_boosts.as_ref(),
        convert::json_to_field_boosts,
    )?
    .unwrap_or_default();
    // Issue #1134.
    let highlight = parse_json_param(
        "highlight",
        params.highlight.as_ref(),
        convert::json_to_highlight_params,
    )?;
    // Issue #1351.
    let rescore = parse_json_param(
        "rescore",
        params.rescore.as_ref(),
        convert::json_to_rescore_params,
    )?;
    // Issue #1297.
    let group_by = parse_json_param(
        "group_by",
        params.group_by.as_ref(),
        convert::json_to_group_by_params,
    )?;
    // Issue #1472.
    let track_total_hits = track_total_hits_param(params.track_total_hits.as_ref())?;
    // Issue #1960.
    let spell_correction = spell_correction_param(params.spell_correction.as_ref())?;
    // Issue #2143.
    let lexical_params = sort_by_param(params.sort_by.as_ref())?;
    let distance = distance_param(params.distance.as_ref())?;
    Ok(SearchRequest {
        query: params.query,
        limit: params.limit.unwrap_or(10),
        offset: params.offset.unwrap_or(0),
        fusion,
        field_boosts,
        highlight,
        rescore,
        group_by,
        track_total_hits,
        spell_correction,
        lexical_params,
        distance,
        allow_partial_results: params.allow_partial_results.unwrap_or(false),
        ..Default::default()
    })
}

/// Read the search tools' optional `track_total_hits` parameter (Issue
/// #1472); the error is the tool error message.
fn track_total_hits_param(value: Option<&Value>) -> Result<Option<TrackTotalHits>, String> {
    Ok(value
        .map(convert::json_to_track_total_hits)
        .transpose()?
        .flatten())
}

/// Read the search tools' optional `spell_correction` parameter (Issue
/// #1960): `null` and an absent parameter ask for none. The error is the
/// tool error message, which names the parameter.
fn spell_correction_param(value: Option<&Value>) -> Result<Option<SpellCorrectionParams>, String> {
    value
        .filter(|value| !value.is_null())
        .map(convert::json_to_spell_correction)
        .transpose()
}

/// Read the search tools' optional `sort_by` parameter (Issue #2143) as the
/// lexical parameters that carry it: `null` and an absent parameter sort by
/// score. The error is the tool error message, which names the parameter.
fn sort_by_param(value: Option<&Value>) -> Result<Option<LexicalParams>, String> {
    let sort_by = value
        .filter(|value| !value.is_null())
        .map(convert::json_to_sort_by)
        .transpose()?;
    Ok(sort_by.map(|sort_by| LexicalParams {
        sort_by: Some(sort_by),
        ..Default::default()
    }))
}

/// Read the search tools' optional `distance` parameter (Issue #2143):
/// `null` and an absent parameter ask for none. The error is the tool error
/// message, which names the parameter.
fn distance_param(value: Option<&Value>) -> Result<Option<DistanceFrom>, String> {
    value
        .filter(|value| !value.is_null())
        .map(convert::json_to_distance)
        .transpose()
}

/// Build the `search_batch` tool's gRPC request from its parameters: one
/// request per query, sharing the limit, offset, highlight (Issue #1134),
/// grouping (Issue #1297), total hit count (Issue #1472), spell correction
/// (Issue #1960), sort and distance (Issue #2143) and partial results
/// (Issue #1980).
///
/// # Errors
///
/// Returns the tool error message of the first malformed parameter.
fn search_batch_request(params: SearchBatchParams) -> Result<SearchBatchRequest, String> {
    let highlight = parse_json_param(
        "highlight",
        params.highlight.as_ref(),
        convert::json_to_highlight_params,
    )?;
    let group_by = parse_json_param(
        "group_by",
        params.group_by.as_ref(),
        convert::json_to_group_by_params,
    )?;
    let track_total_hits = track_total_hits_param(params.track_total_hits.as_ref())?;
    let spell_correction = spell_correction_param(params.spell_correction.as_ref())?;
    let lexical_params = sort_by_param(params.sort_by.as_ref())?;
    let distance = distance_param(params.distance.as_ref())?;
    let limit = params.limit.unwrap_or(10);
    let offset = params.offset.unwrap_or(0);
    let allow_partial_results = params.allow_partial_results.unwrap_or(false);
    let queries = params
        .queries
        .into_iter()
        .map(|query| SearchRequest {
            query,
            limit,
            offset,
            highlight: highlight.clone(),
            group_by: group_by.clone(),
            track_total_hits,
            spell_correction: spell_correction.clone(),
            lexical_params: lexical_params.clone(),
            distance: distance.clone(),
            allow_partial_results,
            ..Default::default()
        })
        .collect();
    Ok(SearchBatchRequest { queries })
}

// ── ServerHandler impl ────────────────────────────────────────────────────────

#[tool_handler]
impl ServerHandler for LaurusMcpServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::from_build_env())
            .with_instructions(
                "Laurus search engine MCP server (gRPC client). \
             Tools: connect, create_index, get_stats, get_schema, add_field, delete_field, \
             update_field, put_document, add_document, put_documents, add_documents, \
             get_documents, delete_documents, commit, search, search_batch, suggest, \
             suggest_phrase. \
             Start by calling connect(endpoint) to connect to a running laurus-server, \
             then use the other tools to manage and search the index."
                    .to_string(),
            )
    }
}

// ── Public entry point ─────────────────────────────────────────────────────────

/// Start the MCP server on stdio.
///
/// If `endpoint` is provided, connects to the laurus-server immediately.
/// Otherwise the server starts without a connection; use the `connect` tool
/// to connect to a running laurus-server before using other tools.
///
/// This function runs until stdin is closed or an unrecoverable error occurs.
///
/// # Arguments
///
/// * `endpoint` - Optional gRPC endpoint URL (e.g. `http://localhost:50051`).
///
/// # Errors
///
/// Returns an error if the server transport fails to start or encounters a
/// fatal runtime error.
pub async fn run(endpoint: Option<&str>) -> anyhow::Result<()> {
    let channel = if let Some(ep) = endpoint {
        info!("Connecting to laurus-server at {ep}");
        let ch = Channel::from_shared(ep.to_string())
            .context("Invalid endpoint URI")?
            .connect_lazy();
        Some(ch)
    } else {
        info!("No endpoint specified. Use the connect tool to connect to a laurus-server.");
        None
    };

    let server = LaurusMcpServer::new(channel);
    let transport = (tokio::io::stdin(), tokio::io::stdout());
    let service = server
        .serve(transport)
        .await
        .context("Failed to start MCP server")?;

    service.waiting().await.context("MCP server error")?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use laurus_server::proto::laurus::v1::{
        DistanceCenter, GeoPoint, GroupByParams, SortOrder, SortSpec, distance_center,
        track_total_hits,
    };
    use serde::de::DeserializeOwned;

    use super::*;

    /// Issue #2156: a number of 17 digits in the arguments of `put_document`
    /// used to reach the server as its neighbor, `12.96835472852642`.
    #[test]
    fn put_document_sends_a_decimal_exactly() {
        use laurus_server::proto::laurus::v1::value::Kind;

        let params: PutDocumentParams =
            serde_json::from_str(r#"{"id": "a", "fields": {"price": 12.968354728526421}}"#)
                .unwrap();
        let document = convert::json_to_document(&json!({"fields": params.fields})).unwrap();
        assert_eq!(
            document.fields["price"].kind,
            Some(Kind::Float64Value(12.968354728526421))
        );
    }

    /// Issue #1879: `add_field` and `update_field` read `field_option_json`
    /// into the core `FieldOption` with serde and send it to the server as
    /// proto. The proto carries a text field's `highlight_offsets` as set,
    /// where it used to drop it.
    #[test]
    fn field_option_json_keeps_highlight_offsets_on_the_way_to_the_server() {
        use laurus_server::proto::laurus::v1::field_option::Option as Opt;

        for value in [true, false] {
            let json = format!(r#"{{"Text": {{"highlight_offsets": {value}}}}}"#);
            let field_option: laurus::FieldOption = serde_json::from_str(&json).unwrap();
            let proto = laurus_server::convert::schema::field_option_to_proto(&field_option);
            match proto.option {
                Some(Opt::Text(text)) => {
                    assert_eq!(text.highlight_offsets, Some(value), "{json}");
                }
                other => panic!("{json}: expected a text option, got {other:?}"),
            }
        }
    }

    /// Issue #2019: as `highlight_offsets` above, the proto carries a text
    /// field's `readings` and its Japanese analyzer's `reading` as set,
    /// where it used to drop them.
    #[test]
    fn field_option_json_keeps_readings_on_the_way_to_the_server() {
        use laurus_server::proto::laurus::v1::{
            analyzer_spec::Spec, builtin_analyzer_spec::Preset, field_option::Option as Opt,
        };

        for (value, reading) in [(true, "reading"), (false, "")] {
            let analyzer = if reading.is_empty() {
                String::new()
            } else {
                format!(
                    r#", "analyzer": {{"language": "japanese", "dict": "d", "reading": "{reading}"}}"#
                )
            };
            let json = format!(r#"{{"Text": {{"readings": {value}{analyzer}}}}}"#);
            let field_option: laurus::FieldOption = serde_json::from_str(&json).unwrap();
            let proto = laurus_server::convert::schema::field_option_to_proto(&field_option);
            match proto.option {
                Some(Opt::Text(text)) => {
                    assert_eq!(text.readings, Some(value), "{json}");
                    let sent = match text.analyzer.and_then(|a| a.spec) {
                        Some(Spec::Builtin(builtin)) => match builtin.preset {
                            Some(Preset::Japanese(jp)) => jp.reading,
                            other => panic!("{json}: not a Japanese preset: {other:?}"),
                        },
                        None => String::new(),
                        other => panic!("{json}: unexpected analyzer: {other:?}"),
                    };
                    assert_eq!(sent, reading, "{json}");
                }
                other => panic!("{json}: expected a text option, got {other:?}"),
            }
        }
    }

    /// Issue #1707: every tool's input schema, generated from the type its
    /// arguments are read into, is closed (`"additionalProperties": false`),
    /// so every tool, including one added later, rejects an argument it
    /// does not take.
    #[test]
    fn every_tool_input_schema_is_closed() {
        let tools = LaurusMcpServer::tool_router().list_all();
        assert!(tools.len() >= 16, "only {} tools listed", tools.len());
        let open: Vec<String> = tools
            .iter()
            .filter(|tool| tool.input_schema.get("additionalProperties") != Some(&json!(false)))
            .map(|tool| tool.name.to_string())
            .collect();
        assert!(open.is_empty(), "tools with an open input schema: {open:?}");
    }

    /// Issue #1966: each tool's input schema lists as required exactly the
    /// arguments the tool requires, those its arguments type reads without
    /// a default. schemars lists a field whose schema comes from
    /// `schema_with` as required even when it is an `Option`, unless it
    /// also has `#[serde(default)]`, which is how `track_total_hits` came to
    /// be required. A tool added later has to be added here too.
    #[test]
    fn each_tool_requires_only_the_arguments_it_requires() {
        let expected: Vec<(&str, Vec<&str>)> = vec![
            ("add_document", vec!["fields", "id"]),
            ("add_documents", vec!["documents"]),
            ("add_field", vec!["field_option_json", "name"]),
            ("commit", vec![]),
            ("connect", vec!["endpoint"]),
            ("create_index", vec!["schema_json"]),
            ("delete_documents", vec!["id"]),
            ("delete_field", vec!["name"]),
            ("get_documents", vec!["id"]),
            ("get_schema", vec![]),
            ("get_stats", vec![]),
            ("put_document", vec!["fields", "id"]),
            ("put_documents", vec!["documents"]),
            ("search", vec!["query"]),
            ("search_batch", vec!["queries"]),
            ("suggest", vec!["field", "text"]),
            // Issue #2004.
            ("suggest_phrase", vec!["field", "text"]),
            ("update_field", vec!["field_option_json", "name"]),
        ];
        let mut actual: Vec<(String, Vec<String>)> = LaurusMcpServer::tool_router()
            .list_all()
            .iter()
            .map(|tool| {
                let mut required: Vec<String> = tool
                    .input_schema
                    .get("required")
                    .and_then(Value::as_array)
                    .map(|required| {
                        required
                            .iter()
                            .map(|name| name.as_str().unwrap_or_default().to_string())
                            .collect()
                    })
                    .unwrap_or_default();
                required.sort_unstable();
                (tool.name.to_string(), required)
            })
            .collect();
        actual.sort_unstable();
        let expected: Vec<(String, Vec<String>)> = expected
            .into_iter()
            .map(|(name, required)| {
                (
                    name.to_string(),
                    required.into_iter().map(str::to_string).collect(),
                )
            })
            .collect();
        assert_eq!(actual, expected);
    }

    /// Why `valid`, read as `T` the way rmcp reads a tool's arguments
    /// (`serde_json::from_value`), is not accepted alone and rejected, naming
    /// the key, with an unknown key added; `None` if it is.
    fn unknown_key_problem<T: DeserializeOwned + std::fmt::Debug>(valid: Value) -> Option<String> {
        if let Err(e) = serde_json::from_value::<T>(valid.clone()) {
            return Some(format!("the valid arguments were rejected: {e}"));
        }
        let mut with_unknown = valid;
        with_unknown
            .as_object_mut()
            .expect("arguments are an object")
            .insert("__unknown__".to_string(), json!(true));
        match serde_json::from_value::<T>(with_unknown) {
            Ok(arguments) => Some(format!("accepted as {arguments:?}")),
            Err(e) if !e.to_string().contains("unknown field `__unknown__`") => {
                Some(format!("rejected without naming the key: {e}"))
            }
            Err(_) => None,
        }
    }

    /// Issue #1707: each argument struct, and `NoArguments`, rejects a key
    /// it does not declare, naming it, and still reads valid arguments.
    #[test]
    fn every_argument_struct_rejects_an_unknown_key() {
        let document = json!({"id": "a", "fields": {"body": "x"}});
        let field = json!({"name": "body", "field_option_json": "{\"Text\": {}}"});
        let cases = [
            ("NoArguments", unknown_key_problem::<NoArguments>(json!({}))),
            (
                "ConnectParams",
                unknown_key_problem::<ConnectParams>(json!({"endpoint": "http://localhost:50051"})),
            ),
            (
                "CreateIndexParams",
                unknown_key_problem::<CreateIndexParams>(json!({"schema_json": "{}"})),
            ),
            (
                "PutDocumentParams",
                unknown_key_problem::<PutDocumentParams>(document.clone()),
            ),
            (
                "AddDocumentParams",
                unknown_key_problem::<AddDocumentParams>(document.clone()),
            ),
            (
                "BulkDocumentsParams",
                unknown_key_problem::<BulkDocumentsParams>(json!({"documents": [document]})),
            ),
            (
                "GetDocumentsParams",
                unknown_key_problem::<GetDocumentsParams>(json!({"id": "a"})),
            ),
            (
                "DeleteDocumentsParams",
                unknown_key_problem::<DeleteDocumentsParams>(json!({"id": "a"})),
            ),
            (
                "SearchParams",
                unknown_key_problem::<SearchParams>(json!({"query": "body:x"})),
            ),
            (
                "SearchBatchParams",
                unknown_key_problem::<SearchBatchParams>(json!({"queries": ["body:x"]})),
            ),
            (
                "SuggestParams",
                unknown_key_problem::<SuggestParams>(json!({"field": "body", "text": "x"})),
            ),
            (
                "AddFieldParams",
                unknown_key_problem::<AddFieldParams>(field.clone()),
            ),
            (
                "DeleteFieldParams",
                unknown_key_problem::<DeleteFieldParams>(json!({"name": "body"})),
            ),
            (
                "UpdateFieldParams",
                unknown_key_problem::<UpdateFieldParams>(field),
            ),
        ];
        let failures: Vec<String> = cases
            .into_iter()
            .filter_map(|(name, problem)| problem.map(|p| format!("{name}: {p}")))
            .collect();
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// Issue #1707: called through rmcp as an MCP client calls it,
    /// `update_field` with `"dryrun": true` (meant as `dry_run`) is a tool
    /// error naming `dryrun`, instead of a call that applies the change. The
    /// laurus server's endpoint here accepts no connection, so a call that
    /// got through to it would fail with a connection error instead.
    #[tokio::test]
    async fn update_field_with_a_misspelled_dry_run_is_a_tool_error_through_rmcp() {
        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        let channel = Channel::from_static("http://127.0.0.1:1").connect_lazy();
        let server = LaurusMcpServer::new(Some(channel));
        let server_task = tokio::spawn(async move {
            let running = server.serve(server_io).await?;
            running.waiting().await?;
            anyhow::Ok(())
        });
        let client = ().serve(client_io).await.expect("the client connects");

        let arguments = json!({
            "name": "body",
            "field_option_json": "{\"Text\": {\"stored\": false}}",
            "dryrun": true,
            "reindex": true,
        });
        let result = client
            .call_tool(
                CallToolRequestParams::new("update_field")
                    .with_arguments(arguments.as_object().unwrap().clone()),
            )
            .await
            .expect("the call returns a result");

        let result = serde_json::to_value(result).unwrap();
        assert_eq!(result["isError"], json!(true), "{result}");
        let text = result["content"][0]["text"].as_str().unwrap_or_default();
        assert!(text.contains("unknown field `dryrun`"), "{result}");

        client.cancel().await.expect("the client cancels");
        server_task
            .await
            .expect("the server task")
            .expect("the server");
    }

    fn search_params(group_by: Option<&str>) -> SearchParams {
        SearchParams {
            query: "title:rust".to_string(),
            limit: None,
            offset: None,
            fusion: None,
            field_boosts: None,
            highlight: None,
            rescore: None,
            group_by: group_by.map(str::to_string),
            track_total_hits: None,
            spell_correction: None,
            sort_by: None,
            distance: None,
            allow_partial_results: None,
        }
    }

    fn by_id(group_size: Option<u32>) -> Option<GroupByParams> {
        Some(GroupByParams {
            field: "_id".to_string(),
            group_size,
        })
    }

    /// Issue #1297: the `search` tool's `group_by` reaches the gRPC
    /// request, and a malformed one is a tool error naming the parameter.
    #[test]
    fn search_request_carries_group_by() {
        let request =
            search_request(search_params(Some(r#"{"field": "_id", "group_size": 3}"#))).unwrap();
        assert_eq!(request.group_by, by_id(Some(3)));
        assert_eq!((request.limit, request.offset), (10, 0));

        assert_eq!(search_request(search_params(None)).unwrap().group_by, None);

        let err = search_request(search_params(Some("{}"))).unwrap_err();
        assert!(err.starts_with("Invalid group_by JSON"), "{err}");
    }

    /// Issue #1523: a `highlight`, `fusion` or `field_boosts` value of the
    /// wrong type is a tool error naming the parameter and the key, and no
    /// request is built.
    #[test]
    fn search_request_rejects_values_of_the_wrong_type() {
        let cases = [
            (
                SearchParams {
                    highlight: Some(r#"{"fields": ["body"], "max_fragments": "2"}"#.to_string()),
                    ..search_params(None)
                },
                "Invalid highlight JSON: highlight: max_fragments must be an integer between 0 and 4294967295",
            ),
            (
                SearchParams {
                    fusion: Some(r#"{"rrf": {"k": "1"}}"#.to_string()),
                    ..search_params(None)
                },
                "Invalid fusion JSON: fusion: rrf: k must be a number",
            ),
            (
                SearchParams {
                    field_boosts: Some(r#"{"title": "2"}"#.to_string()),
                    ..search_params(None)
                },
                "Invalid field_boosts JSON: field_boosts: \"title\" must be a number",
            ),
        ];
        for (params, expected) in cases {
            assert_eq!(
                search_request(params).map(|_| ()),
                Err(expected.to_string())
            );
        }
    }

    /// Issue #1523: `search_batch` checks `highlight` as `search` does.
    #[test]
    fn search_batch_request_rejects_a_highlight_of_the_wrong_type() {
        let err = search_batch_request(SearchBatchParams {
            queries: vec!["title:rust".to_string()],
            limit: None,
            offset: None,
            highlight: Some(r#"{"fields": ["body"], "max_fragments": 4294967297}"#.to_string()),
            group_by: None,
            track_total_hits: None,
            spell_correction: None,
            sort_by: None,
            distance: None,
            allow_partial_results: None,
        })
        .map(|_| ())
        .unwrap_err();
        assert_eq!(
            err,
            "Invalid highlight JSON: highlight: max_fragments must be an integer between 0 and 4294967295"
        );
    }

    /// Issue #1700: the JSON of `create_index`, `add_field` and
    /// `update_field` is read with the core types, so an unknown key is a
    /// tool error naming it, returned before any request reaches the server
    /// (whose endpoint here accepts no connection), instead of a field whose
    /// `indexed` keeps its default.
    #[tokio::test]
    async fn schema_tools_reject_an_unknown_key() {
        let channel = Channel::from_static("http://127.0.0.1:1").connect_lazy();
        let server = LaurusMcpServer::new(Some(channel));
        let field_option_json = r#"{"Text": {"indexd": false}}"#.to_string();
        let results = [
            (
                "create_index",
                server
                    .create_index(Parameters(CreateIndexParams {
                        schema_json: r#"{"fields": {"body": {"Text": {"indexd": false}}}}"#
                            .to_string(),
                    }))
                    .await
                    .unwrap(),
                "Failed to parse schema JSON: unknown field `indexd`",
            ),
            (
                "add_field",
                server
                    .add_field(Parameters(AddFieldParams {
                        name: "title".to_string(),
                        field_option_json: field_option_json.clone(),
                    }))
                    .await
                    .unwrap(),
                "Failed to parse field_option_json: unknown field `indexd`",
            ),
            (
                "update_field",
                server
                    .update_field(Parameters(UpdateFieldParams {
                        name: "body".to_string(),
                        field_option_json,
                        reindex: false,
                        dry_run: true,
                    }))
                    .await
                    .unwrap(),
                "Failed to parse field_option_json: unknown field `indexd`",
            ),
        ];

        let mut wrong = Vec::new();
        for (tool, result, expected) in results {
            let result = serde_json::to_value(result).unwrap();
            let text = result["content"][0]["text"].as_str().unwrap_or_default();
            if result["isError"] != json!(true) || !text.starts_with(expected) {
                wrong.push(format!("{tool}: {result}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1523: the `search_batch` tool rejects a `highlight` of the
    /// wrong type even when `queries` is empty, and an empty batch with
    /// valid parameters still returns no results without calling the
    /// server, whose endpoint here accepts no connection.
    #[tokio::test]
    async fn search_batch_tool_checks_parameters_of_an_empty_batch() {
        let channel = Channel::from_static("http://127.0.0.1:1").connect_lazy();
        let server = LaurusMcpServer::new(Some(channel));
        let call = |highlight: Option<&str>| {
            server.search_batch(Parameters(SearchBatchParams {
                queries: Vec::new(),
                limit: None,
                offset: None,
                highlight: highlight.map(str::to_string),
                group_by: None,
                track_total_hits: None,
                spell_correction: None,
                sort_by: None,
                distance: None,
                allow_partial_results: None,
            }))
        };

        let result = serde_json::to_value(
            call(Some(r#"{"fields": ["body"], "max_fragments": "1"}"#))
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(result["isError"], json!(true), "{result}");
        assert_eq!(
            result["content"][0]["text"],
            json!(
                "Invalid highlight JSON: highlight: max_fragments must be an integer between 0 and 4294967295"
            )
        );

        let result = serde_json::to_value(call(None).await.unwrap()).unwrap();
        assert_ne!(result["isError"], json!(true), "{result}");
        assert_eq!(result["content"][0]["text"], json!(r#"{"batch":[]}"#));
    }

    /// Issue #1297: `search_batch` applies `group_by` to every query.
    #[test]
    fn search_batch_request_groups_every_query() {
        let request = search_batch_request(SearchBatchParams {
            queries: vec!["title:rust".to_string(), "title:go".to_string()],
            limit: Some(5),
            offset: None,
            highlight: None,
            group_by: Some(r#"{"field": "_id"}"#.to_string()),
            track_total_hits: None,
            spell_correction: None,
            sort_by: None,
            distance: None,
            allow_partial_results: None,
        })
        .unwrap();
        assert_eq!(request.queries.len(), 2);
        for query in &request.queries {
            assert_eq!(query.group_by, by_id(None));
            assert_eq!(query.limit, 5);
        }
    }

    fn track(mode: track_total_hits::Mode) -> Option<TrackTotalHits> {
        Some(TrackTotalHits { mode: Some(mode) })
    }

    /// Issue #1472: the `search` tool's `track_total_hits` reaches the gRPC
    /// request as the HTTP gateway reads it: an integer is `up_to`, `true`
    /// is `exact`, `false` and an absent parameter ask for no total.
    #[test]
    fn search_request_carries_track_total_hits() {
        let request = |value: Option<Value>| {
            search_request(SearchParams {
                track_total_hits: value,
                ..search_params(None)
            })
            .map(|request| request.track_total_hits)
        };
        assert_eq!(
            request(Some(json!(1000))),
            Ok(track(track_total_hits::Mode::UpTo(1000)))
        );
        assert_eq!(
            request(Some(json!(true))),
            Ok(track(track_total_hits::Mode::Exact(true)))
        );
        assert_eq!(request(Some(json!(false))), Ok(None));
        assert_eq!(request(None), Ok(None));

        let err = request(Some(json!("1000"))).unwrap_err();
        assert!(err.starts_with("track_total_hits must be"), "{err}");
    }

    /// Issue #1472: `search_batch` asks every query for the total.
    #[test]
    fn search_batch_request_counts_every_query() {
        let request = search_batch_request(SearchBatchParams {
            queries: vec!["title:rust".to_string(), "title:go".to_string()],
            limit: None,
            offset: None,
            highlight: None,
            group_by: None,
            track_total_hits: Some(json!(50)),
            spell_correction: None,
            sort_by: None,
            distance: None,
            allow_partial_results: None,
        })
        .unwrap();
        assert_eq!(request.queries.len(), 2);
        for query in &request.queries {
            assert_eq!(
                query.track_total_hits,
                track(track_total_hits::Mode::UpTo(50))
            );
        }
    }

    /// Issue #1980: the `search` tool's `allow_partial_results` reaches the
    /// gRPC request, false when absent, and the tool takes a boolean only.
    #[test]
    fn search_request_carries_allow_partial_results() {
        let request = |allow_partial_results: Option<bool>| {
            search_request(SearchParams {
                allow_partial_results,
                ..search_params(None)
            })
            .map(|request| request.allow_partial_results)
        };
        assert_eq!(request(Some(true)), Ok(true));
        assert_eq!(request(Some(false)), Ok(false));
        assert_eq!(request(None), Ok(false));

        let params = |value: Value| {
            serde_json::from_value::<SearchParams>(
                json!({"query": "title:rust", "allow_partial_results": value}),
            )
        };
        assert!(params(json!(true)).is_ok());
        assert!(params(json!("true")).is_err());
    }

    /// Issue #1980: `search_batch` lets every query return partial results.
    #[test]
    fn search_batch_request_allows_partial_results_for_every_query() {
        let request = search_batch_request(SearchBatchParams {
            queries: vec!["title:rust".to_string(), "title:go".to_string()],
            limit: None,
            offset: None,
            highlight: None,
            group_by: None,
            track_total_hits: None,
            spell_correction: None,
            sort_by: None,
            distance: None,
            allow_partial_results: Some(true),
        })
        .unwrap();
        assert_eq!(request.queries.len(), 2);
        assert!(
            request
                .queries
                .iter()
                .all(|query| query.allow_partial_results)
        );
    }

    /// Issue #1472: both search tools declare `track_total_hits` as an
    /// integer or a boolean, so a client does not send it as a JSON string
    /// as it sends `fusion`.
    #[test]
    fn the_search_tools_declare_track_total_hits_as_an_integer_or_a_boolean() {
        let tools = LaurusMcpServer::tool_router().list_all();
        for name in ["search", "search_batch"] {
            let tool = tools
                .iter()
                .find(|tool| tool.name == name)
                .unwrap_or_else(|| panic!("no {name} tool"));
            let schema = &tool.input_schema["properties"]["track_total_hits"];
            assert_eq!(
                schema["type"],
                json!(["integer", "boolean", "null"]),
                "{name}: {schema}"
            );
            assert_eq!(schema["minimum"], json!(0), "{name}: {schema}");
            assert!(
                schema["description"]
                    .as_str()
                    .is_some_and(|d| d.contains("Issue #1472")),
                "{name}: {schema}"
            );
        }
    }

    /// Issue #1472: a `track_total_hits` that is not an integer or a
    /// boolean is a tool error naming it, read through rmcp as a client
    /// sends it, before the server is asked.
    #[tokio::test]
    async fn search_with_a_string_track_total_hits_is_a_tool_error_through_rmcp() {
        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        let channel = Channel::from_static("http://127.0.0.1:1").connect_lazy();
        let server = LaurusMcpServer::new(Some(channel));
        let server_task = tokio::spawn(async move {
            let running = server.serve(server_io).await?;
            running.waiting().await?;
            anyhow::Ok(())
        });
        let client = ().serve(client_io).await.expect("the client connects");

        let arguments = json!({"query": "title:rust", "track_total_hits": "1000"});
        let result = client
            .call_tool(
                CallToolRequestParams::new("search")
                    .with_arguments(arguments.as_object().unwrap().clone()),
            )
            .await
            .expect("the call returns a result");

        let result = serde_json::to_value(result).unwrap();
        assert_eq!(result["isError"], json!(true), "{result}");
        let text = result["content"][0]["text"].as_str().unwrap_or_default();
        assert!(
            text.starts_with("track_total_hits must be true, false or an integer"),
            "{result}"
        );

        client.cancel().await.expect("the client cancels");
        server_task
            .await
            .expect("the server task")
            .expect("the server");
    }

    /// Issue #1960: the `search` tool's `spell_correction` reaches the gRPC
    /// request as the HTTP gateway reads it; `null` and an absent parameter
    /// ask for none, and a malformed one is a tool error naming it.
    #[test]
    fn search_request_carries_spell_correction() {
        let request = |value: Option<Value>| {
            search_request(SearchParams {
                spell_correction: value,
                ..search_params(None)
            })
            .map(|request| request.spell_correction)
        };
        assert_eq!(
            request(Some(json!({"replace_below": 1, "suggest_mode": "always"}))),
            Ok(Some(SpellCorrectionParams {
                replace_below: Some(1),
                suggest_mode: laurus_server::proto::laurus::v1::SuggestMode::Always.into(),
                ..Default::default()
            }))
        );
        assert_eq!(
            request(Some(json!({}))),
            Ok(Some(SpellCorrectionParams::default()))
        );
        // Issue #1991: the settings of several collations.
        assert_eq!(
            request(Some(json!({"max_collations": 2, "max_collation_tries": 4}))),
            Ok(Some(SpellCorrectionParams {
                max_collations: Some(2),
                max_collation_tries: Some(4),
                ..Default::default()
            }))
        );
        // Issue #1994: the string distance, by its name.
        assert_eq!(
            request(Some(json!({"string_distance": "NGRAM"}))),
            Ok(Some(SpellCorrectionParams {
                string_distance: laurus_server::proto::laurus::v1::StringDistance::Ngram.into(),
                ..Default::default()
            }))
        );
        // Issue #1998: the switches of word breaks.
        assert_eq!(
            request(Some(json!({"break_words": true, "combine_words": true}))),
            Ok(Some(SpellCorrectionParams {
                break_words: true,
                combine_words: true,
                ..Default::default()
            }))
        );
        // Issue #2004: the language model, with its smoothing.
        assert_eq!(
            request(Some(json!({"language_model": {
                "field": "body_lm",
                "smoothing": {"laplace": {"alpha": 0.7}},
                "max_errors": 1.0,
            }}))),
            Ok(Some(SpellCorrectionParams {
                language_model: Some(laurus_server::proto::laurus::v1::CollationLanguageModel {
                    field: "body_lm".into(),
                    smoothing: Some(laurus_server::proto::laurus::v1::Smoothing {
                        model: Some(laurus_server::proto::laurus::v1::smoothing::Model::Laplace(
                            laurus_server::proto::laurus::v1::Laplace { alpha: Some(0.7) }
                        )),
                    }),
                    max_errors: Some(1.0),
                    ..Default::default()
                }),
                ..Default::default()
            }))
        );
        // Issue #2019: readings, and the language model's confidence.
        assert_eq!(
            request(Some(json!({"readings": true, "language_model": {
                "field": "body_lm",
                "confidence": 2.0,
            }}))),
            Ok(Some(SpellCorrectionParams {
                readings: true,
                language_model: Some(laurus_server::proto::laurus::v1::CollationLanguageModel {
                    field: "body_lm".into(),
                    confidence: Some(2.0),
                    ..Default::default()
                }),
                ..Default::default()
            }))
        );
        assert_eq!(request(Some(Value::Null)), Ok(None));
        assert_eq!(request(None), Ok(None));

        let err = request(Some(json!("{}"))).unwrap_err();
        assert_eq!(err, "spell_correction must be an object");
        let err = request(Some(
            json!({"language_model": {"field": "f", "smoothing": {}}}),
        ))
        .unwrap_err();
        assert!(
            err.starts_with("spell_correction.language_model.smoothing must have exactly one of"),
            "{err}"
        );
        let err = request(Some(json!({"text": "serch"}))).unwrap_err();
        assert!(
            err.starts_with("unknown key \"text\" in spell_correction"),
            "{err}"
        );
    }

    /// Issue #1960: `search_batch` asks every query for the correction.
    #[test]
    fn search_batch_request_corrects_every_query() {
        let request = search_batch_request(SearchBatchParams {
            queries: vec!["title:rust".to_string(), "title:go".to_string()],
            limit: None,
            offset: None,
            highlight: None,
            group_by: None,
            track_total_hits: None,
            spell_correction: Some(json!({"num_sug": 2})),
            sort_by: None,
            distance: None,
            allow_partial_results: None,
        })
        .unwrap();
        assert_eq!(request.queries.len(), 2);
        for query in &request.queries {
            assert_eq!(
                query.spell_correction,
                Some(SpellCorrectionParams {
                    num_sug: Some(2),
                    ..Default::default()
                })
            );
        }
    }

    /// Issue #1960: both search tools declare `spell_correction` as an
    /// object with the gateway's keys, closed, so a client does not send it
    /// as a JSON string.
    #[test]
    fn the_search_tools_declare_spell_correction_as_an_object() {
        let tools = LaurusMcpServer::tool_router().list_all();
        for name in ["search", "search_batch"] {
            let tool = tools
                .iter()
                .find(|tool| tool.name == name)
                .unwrap_or_else(|| panic!("no {name} tool"));
            let schema = &tool.input_schema["properties"]["spell_correction"];
            assert_eq!(
                schema["type"],
                json!(["object", "null"]),
                "{name}: {schema}"
            );
            assert_eq!(schema["additionalProperties"], json!(false), "{name}");
            let mut keys: Vec<&str> = schema["properties"]
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            keys.sort_unstable();
            let mut expected =
                laurus_server::convert::spell_correction::SPELL_CORRECTION_KEYS.to_vec();
            expected.sort_unstable();
            assert_eq!(keys, expected, "{name}");
            // Issue #1998: the switches are booleans, as `readings` (Issue
            // #2019) is.
            for key in ["break_words", "combine_words", "readings"] {
                assert_eq!(
                    schema["properties"][key]["type"],
                    json!(["boolean", "null"]),
                    "{name}: {key}"
                );
            }
            // Issue #2004: the language model is a closed object with the
            // gateway's keys, `field` required, and its smoothing one.
            let model = &schema["properties"]["language_model"];
            assert_eq!(model["additionalProperties"], json!(false), "{name}");
            assert_eq!(model["required"], json!(["field"]), "{name}");
            let mut model_keys: Vec<&str> = model["properties"]
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            model_keys.sort_unstable();
            let mut expected = laurus_server::convert::phrase_suggest::LANGUAGE_MODEL_KEYS.to_vec();
            expected.sort_unstable();
            assert_eq!(model_keys, expected, "{name}");
            assert_eq!(
                model["properties"]["smoothing"],
                smoothing_schema_value(),
                "{name}"
            );
            assert!(
                schema["description"]
                    .as_str()
                    .is_some_and(|d| d.contains("Issue #1960")),
                "{name}: {schema}"
            );
        }
    }

    /// Issue #1960: a `spell_correction` sent as a JSON string is a tool
    /// error naming it, read through rmcp as a client sends it, before the
    /// server is asked.
    #[tokio::test]
    async fn search_with_a_string_spell_correction_is_a_tool_error_through_rmcp() {
        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        let channel = Channel::from_static("http://127.0.0.1:1").connect_lazy();
        let server = LaurusMcpServer::new(Some(channel));
        let server_task = tokio::spawn(async move {
            let running = server.serve(server_io).await?;
            running.waiting().await?;
            anyhow::Ok(())
        });
        let client = ().serve(client_io).await.expect("the client connects");

        let arguments = json!({"query": "title:rust", "spell_correction": "{}"});
        let result = client
            .call_tool(
                CallToolRequestParams::new("search")
                    .with_arguments(arguments.as_object().unwrap().clone()),
            )
            .await
            .expect("the call returns a result");

        let result = serde_json::to_value(result).unwrap();
        assert_eq!(result["isError"], json!(true), "{result}");
        let text = result["content"][0]["text"].as_str().unwrap_or_default();
        assert!(
            text.starts_with("spell_correction must be an object"),
            "{result}"
        );

        client.cancel().await.expect("the client cancels");
        server_task
            .await
            .expect("the server task")
            .expect("the server");
    }

    fn by_distance() -> SortSpec {
        SortSpec {
            field: "location".to_string(),
            order: SortOrder::Desc.into(),
            center: tokyo().center,
        }
    }

    fn tokyo() -> DistanceFrom {
        DistanceFrom {
            field: "location".to_string(),
            center: Some(DistanceCenter {
                point: Some(distance_center::Point::Geo(GeoPoint {
                    latitude: 35.5,
                    longitude: 139.5,
                })),
            }),
        }
    }

    /// Issue #2143: the `search` tool's `sort_by` and `distance` reach the
    /// gRPC request as the HTTP gateway reads them, each without the other;
    /// `null` and an absent parameter ask for neither, and a malformed one is
    /// a tool error naming it.
    #[test]
    fn search_request_carries_sort_by_and_distance() {
        let request = |sort_by: Option<Value>, distance: Option<Value>| {
            search_request(SearchParams {
                sort_by,
                distance,
                ..search_params(None)
            })
            .map(|request| {
                let sort_by = request.lexical_params.and_then(|params| params.sort_by);
                (sort_by, request.distance)
            })
        };
        let center = json!({"lat": 35.5, "lon": 139.5});
        let sort = json!({"field": "location", "order": "desc", "center": center});
        assert_eq!(request(Some(sort), None), Ok((Some(by_distance()), None)));
        let distance = json!({"field": "location", "center": center});
        assert_eq!(request(None, Some(distance)), Ok((None, Some(tokyo()))));
        assert_eq!(
            request(Some(json!({"field": "year"})), None),
            Ok((
                Some(SortSpec {
                    field: "year".to_string(),
                    ..Default::default()
                }),
                None
            ))
        );
        assert_eq!(
            request(Some(Value::Null), Some(Value::Null)),
            Ok((None, None))
        );
        assert_eq!(request(None, None), Ok((None, None)));

        let err = request(Some(json!("year")), None).unwrap_err();
        assert_eq!(err, "sort_by must be an object");
        let err = request(None, Some(json!({"field": "location"}))).unwrap_err();
        assert_eq!(err, "distance: center must be an object");
    }

    /// Issue #2143: `search_batch` sorts every query, and asks each for the
    /// distance.
    #[test]
    fn search_batch_request_sorts_every_query() {
        let center = json!({"lat": 35.5, "lon": 139.5});
        let request = search_batch_request(SearchBatchParams {
            queries: vec!["title:rust".to_string(), "title:go".to_string()],
            limit: None,
            offset: None,
            highlight: None,
            group_by: None,
            track_total_hits: None,
            spell_correction: None,
            sort_by: Some(json!({"field": "location", "order": "desc", "center": center})),
            distance: Some(json!({"field": "location", "center": center})),
            allow_partial_results: None,
        })
        .unwrap();
        assert_eq!(request.queries.len(), 2);
        for query in request.queries {
            let sort_by = query.lexical_params.and_then(|params| params.sort_by);
            assert_eq!(sort_by, Some(by_distance()));
            assert_eq!(query.distance, Some(tokyo()));
        }
    }

    /// Issue #2143: both search tools declare `sort_by` and `distance` as
    /// closed objects with the gateway's keys, and the gateway reads every
    /// key of the center they declare.
    #[test]
    fn the_search_tools_declare_sort_by_and_distance_as_objects() {
        use laurus_server::convert::sort::{CENTER_KEYS, DISTANCE_KEYS, SORT_BY_KEYS};

        let keys = |schema: &Value| -> Vec<String> {
            let mut keys: Vec<String> = schema["properties"]
                .as_object()
                .unwrap()
                .keys()
                .cloned()
                .collect();
            keys.sort_unstable();
            keys
        };
        let tools = LaurusMcpServer::tool_router().list_all();
        for name in ["search", "search_batch"] {
            let tool = tools
                .iter()
                .find(|tool| tool.name == name)
                .unwrap_or_else(|| panic!("no {name} tool"));
            for (key, expected, required) in [
                ("sort_by", SORT_BY_KEYS, json!(["field"])),
                ("distance", DISTANCE_KEYS, json!(["field", "center"])),
            ] {
                let schema = &tool.input_schema["properties"][key];
                let mut expected = expected.to_vec();
                expected.sort_unstable();
                assert_eq!(keys(schema), expected, "{name}: {schema}");
                assert_eq!(schema["type"], json!(["object", "null"]), "{name}");
                assert_eq!(schema["required"], required, "{name}");
                let center = &schema["properties"]["center"];
                assert!(
                    keys(center)
                        .iter()
                        .all(|k| CENTER_KEYS.contains(&k.as_str())),
                    "{name}: {center}"
                );
                for closed in [schema, center] {
                    assert_eq!(closed["additionalProperties"], json!(false), "{name}");
                }
                assert!(
                    schema["description"]
                        .as_str()
                        .is_some_and(|d| d.contains("Issue #2143")),
                    "{name}: {schema}"
                );
            }
        }
    }

    /// The `suggest` tool's input schema.
    fn suggest_input_schema() -> Value {
        let tool = LaurusMcpServer::tool_router()
            .list_all()
            .into_iter()
            .find(|tool| tool.name == "suggest")
            .expect("the suggest tool is listed");
        Value::Object((*tool.input_schema).clone())
    }

    /// Issue #1945: the `suggest` tool takes the keys of the HTTP gateway's
    /// `POST /v1/suggest` body, no more and no fewer, and requires `field`
    /// and `text`, as the gateway does.
    #[test]
    fn the_suggest_tool_takes_the_gateways_keys() {
        let schema = suggest_input_schema();
        let mut properties: Vec<&str> = schema["properties"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        properties.sort_unstable();
        let mut keys = laurus_server::convert::suggest::SUGGEST_REQUEST_KEYS.to_vec();
        keys.sort_unstable();
        assert_eq!(properties, keys);

        let mut required: Vec<&str> = schema["required"]
            .as_array()
            .unwrap()
            .iter()
            .map(|key| key.as_str().unwrap())
            .collect();
        required.sort_unstable();
        assert_eq!(required, ["field", "text"]);
    }

    /// Issue #1945: `suggest_mode` and `comparator` declare the names
    /// laurus reads, and `null`.
    #[test]
    fn the_suggest_tool_declares_the_mode_and_comparator_names() {
        let schema = suggest_input_schema();
        assert_eq!(
            schema["properties"]["suggest_mode"]["enum"],
            json!(["when_not_in_index", "more_popular", "always", null])
        );
        assert_eq!(
            schema["properties"]["comparator"]["enum"],
            json!(["noisy_channel", "score", "frequency", null])
        );
        // Issue #1994.
        assert_eq!(
            schema["properties"]["string_distance"]["enum"],
            json!([
                "internal",
                "damerau_levenshtein",
                "levenshtein",
                "jaro_winkler",
                "ngram",
                null
            ])
        );
    }

    /// Issue #1945: the `suggest` tool's request is the one the gateway
    /// reads from the same JSON, with every parameter set or none.
    #[test]
    fn suggest_request_is_the_gateways() {
        let every = json!({
            "field": "body",
            "text": "serch engne",
            "num_sug": 3,
            "suggest_mode": "Always",
            "max_edits": 1,
            "min_prefix": 0,
            "max_inspections": 2,
            "accuracy": 0.25,
            "threshold_frequency": 0.5,
            "min_query_length": 2,
            "max_query_length": 20,
            "max_query_frequency": 3.0,
            "comparator": "frequency",
            "string_distance": "jaro_winkler",
        });
        let only_required = json!({"field": "body", "text": "serch"});
        for json in [every, only_required] {
            let params: SuggestParams = serde_json::from_value(json.clone()).unwrap();
            assert_eq!(
                suggest_request(&params).unwrap(),
                laurus_server::convert::suggest::request_from_json(&json).unwrap(),
                "{json}"
            );
        }
    }

    /// Issue #1945: a mode name laurus does not read is a tool error
    /// naming the parameter, through rmcp as a client sends it, before the
    /// server is asked. The laurus server's endpoint here accepts no
    /// connection, so a call that got through to it would fail with a
    /// connection error instead.
    #[tokio::test]
    async fn suggest_with_an_unknown_mode_is_a_tool_error_through_rmcp() {
        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        let channel = Channel::from_static("http://127.0.0.1:1").connect_lazy();
        let server = LaurusMcpServer::new(Some(channel));
        let server_task = tokio::spawn(async move {
            let running = server.serve(server_io).await?;
            running.waiting().await?;
            anyhow::Ok(())
        });
        let client = ().serve(client_io).await.expect("the client connects");

        let arguments = json!({"field": "body", "text": "serch", "suggest_mode": "missing"});
        let result = client
            .call_tool(
                CallToolRequestParams::new("suggest")
                    .with_arguments(arguments.as_object().unwrap().clone()),
            )
            .await
            .expect("the call returns a result");

        let result = serde_json::to_value(result).unwrap();
        assert_eq!(result["isError"], json!(true), "{result}");
        let text = result["content"][0]["text"].as_str().unwrap_or_default();
        assert!(
            text.starts_with("suggest_mode: unknown suggest mode \"missing\""),
            "{result}"
        );

        client.cancel().await.expect("the client cancels");
        server_task
            .await
            .expect("the server task")
            .expect("the server");
    }

    /// The `suggest_phrase` tool's input schema.
    fn suggest_phrase_input_schema() -> Value {
        let tool = LaurusMcpServer::tool_router()
            .list_all()
            .into_iter()
            .find(|tool| tool.name == "suggest_phrase")
            .expect("the suggest_phrase tool is listed");
        Value::Object((*tool.input_schema).clone())
    }

    /// Issue #2004: the `suggest_phrase` tool takes the keys of the HTTP
    /// gateway's `POST /v1/suggest_phrase` body, no more and no fewer,
    /// requires `field` and `text`, and declares `smoothing` as an object.
    #[test]
    fn the_suggest_phrase_tool_takes_the_gateways_keys() {
        let schema = suggest_phrase_input_schema();
        let mut properties: Vec<&str> = schema["properties"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        properties.sort_unstable();
        let mut keys = laurus_server::convert::phrase_suggest::PHRASE_SUGGEST_REQUEST_KEYS.to_vec();
        keys.sort_unstable();
        assert_eq!(properties, keys);

        let mut required: Vec<&str> = schema["required"]
            .as_array()
            .unwrap()
            .iter()
            .map(|key| key.as_str().unwrap())
            .collect();
        required.sort_unstable();
        assert_eq!(required, ["field", "text"]);

        let smoothing = &schema["properties"]["smoothing"];
        assert_eq!(smoothing["type"], json!(["object", "null"]), "{smoothing}");
        let mut models: Vec<&str> = smoothing["properties"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        models.sort_unstable();
        let mut expected = laurus_server::convert::phrase_suggest::SMOOTHING_KEYS.to_vec();
        expected.sort_unstable();
        assert_eq!(models, expected);
        // `{}` and a linear interpolation without its lambdas are refused by
        // the gateway, so the schema refuses them too.
        assert_eq!(smoothing["minProperties"], json!(1), "{smoothing}");
        let linear = &smoothing["properties"]["linear_interpolation"];
        assert_eq!(
            linear["required"],
            json!(["trigram_lambda", "bigram_lambda", "unigram_lambda"]),
            "{linear}"
        );
        assert_eq!(
            linear["properties"]["unigram_lambda"]["type"],
            json!("number")
        );
        assert!(
            smoothing["properties"]["laplace"].get("required").is_none(),
            "{smoothing}"
        );
        assert_eq!(
            schema["properties"]["comparator"]["enum"],
            json!(["noisy_channel", "score", "frequency", null])
        );
    }

    /// Issue #2004: the `suggest_phrase` tool's request is the one the
    /// gateway reads from the same JSON, with every parameter set or none.
    #[test]
    fn suggest_phrase_request_is_the_gateways() {
        let every = json!({
            "field": "body_lm",
            "text": "noble prize",
            "size": 3,
            "gram_size": 2,
            "real_word_error_likelihood": 0.5,
            "confidence": 0.0,
            "max_errors": 2.0,
            "separator": "_",
            "token_limit": 20,
            "smoothing": {"linear_interpolation": {
                "trigram_lambda": 0.5, "bigram_lambda": 0.3, "unigram_lambda": 0.2,
            }},
            "pre_tag": "<em>",
            "post_tag": "</em>",
            "num_sug": 4,
            "suggest_mode": "always",
            "max_edits": 1,
            "min_prefix": 0,
            "max_inspections": 2,
            "accuracy": 0.25,
            "threshold_frequency": 0.5,
            "min_query_length": 1,
            "max_query_length": 20,
            "max_query_frequency": 3.0,
            "comparator": "frequency",
            "string_distance": "ngram",
            "readings": true,
        });
        let only_required = json!({"field": "body_lm", "text": "noble prize"});
        for json in [every, only_required] {
            let params: SuggestPhraseParams = serde_json::from_value(json.clone()).unwrap();
            assert_eq!(
                suggest_phrase_request(&params).unwrap(),
                laurus_server::convert::phrase_suggest::request_from_json(&json).unwrap(),
                "{json}"
            );
        }
    }

    /// Issue #2004: a malformed smoothing is a tool error naming it,
    /// through rmcp as a client sends it, before the server is asked. The
    /// laurus server's endpoint here accepts no connection, so a call that
    /// got through to it would fail with a connection error instead.
    #[tokio::test]
    async fn suggest_phrase_with_a_malformed_smoothing_is_a_tool_error_through_rmcp() {
        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        let channel = Channel::from_static("http://127.0.0.1:1").connect_lazy();
        let server = LaurusMcpServer::new(Some(channel));
        let server_task = tokio::spawn(async move {
            let running = server.serve(server_io).await?;
            running.waiting().await?;
            anyhow::Ok(())
        });
        let client = ().serve(client_io).await.expect("the client connects");

        let arguments = json!({
            "field": "body_lm",
            "text": "noble prize",
            "smoothing": {"laplace": {}, "stupid_backoff": {}},
        });
        let result = client
            .call_tool(
                CallToolRequestParams::new("suggest_phrase")
                    .with_arguments(arguments.as_object().unwrap().clone()),
            )
            .await
            .expect("the call returns a result");

        let result = serde_json::to_value(result).unwrap();
        assert_eq!(result["isError"], json!(true), "{result}");
        let text = result["content"][0]["text"].as_str().unwrap_or_default();
        assert!(
            text.starts_with("smoothing must have exactly one of"),
            "{result}"
        );

        client.cancel().await.expect("the client cancels");
        server_task
            .await
            .expect("the server task")
            .expect("the server");
    }
}
