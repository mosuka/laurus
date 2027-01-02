//! Conversion between search-related laurus domain types and protobuf types.
//!
//! [`from_proto`] builds a [`laurus::SearchRequest`] from the incoming proto
//! message, mapping the `query` field to
//! [`SearchQuery::Dsl`](laurus::SearchQuery::Dsl) so the engine
//! can parse unified query DSL (including vector clauses) internally.
//! [`response_to_proto`] and [`result_to_proto`] convert the engine's
//! response and results back to proto.

use std::collections::HashMap;

use laurus::vector::Vector;
use laurus::vector::store::request::FieldSelector;
use laurus::{
    FusionAlgorithm, GroupBy, HighlightConfig, QueryVector, RescoreOptions, SearchRequestBuilder,
    SearchResult, TotalHits, TotalHitsRelation, TrackTotalHits, VectorScoreMode, VectorSearchQuery,
};

use crate::convert::document;
use crate::convert::json::{
    json_optional_bool, json_optional_f64, json_optional_object, json_optional_str,
    json_optional_string_array, json_optional_u32, json_optional_u64, json_to_string_array,
    reject_unknown_keys,
};
use crate::proto::laurus::v1;

/// The `WeightedSum` weight a gRPC, HTTP or MCP request leaves unset (Issue
/// #1551). The engine has no default weight: this is the front ends'
/// convention, which the bindings share.
pub const DEFAULT_WEIGHTED_SUM_WEIGHT: f32 = 0.5;

/// Build a laurus SearchRequest from a proto SearchRequest.
///
/// The proto `query` field is always the unified query DSL
/// ([`SearchQuery::Dsl`](laurus::SearchQuery::Dsl)): the engine parses its
/// lexical and vector clauses. `query_vectors` are added to its vector part
/// (Issue #1366). `lexical_params` and `field_boosts` set the lexical options
/// of a request that has a `query`; `field_boosts`, `lexical_params.min_score`
/// and `lexical_params.sort_by` are passed without one too, so that the engine
/// rejects an out-of-range value (Issue #1540), and a sort in a vector search
/// (Issue #2143).
#[allow(clippy::result_large_err)]
pub fn from_proto(proto: &v1::SearchRequest) -> Result<laurus::SearchRequest, tonic::Status> {
    let mut builder = SearchRequestBuilder::new();

    // The boosts and the lexical min_score are passed even without a
    // `query`, where they have no effect, so that the engine rejects an
    // out-of-range value there too (Issue #1540). A vector-only search never
    // reads them. It rejects a sort, which used to be dropped here (Issue
    // #2143).
    for (field, boost) in &proto.field_boosts {
        builder = builder.add_field_boost(field.clone(), *boost);
    }
    if let Some(p) = &proto.lexical_params {
        builder = builder.lexical_min_score(p.min_score);
        if let Some(sort_by) = &p.sort_by {
            builder = builder.sort_by(super::sort::sort_by_from_proto(sort_by)?);
        }
    }

    if !proto.query.is_empty() {
        builder = builder.query_dsl(proto.query.clone());

        if let Some(p) = &proto.lexical_params {
            if let Some(timeout_ms) = p.timeout_ms
                && timeout_ms > 0
            {
                builder = builder.lexical_timeout_ms(timeout_ms);
            }
            if p.parallel {
                builder = builder.lexical_parallel(true);
            }
        }
    }

    // Explicit pre-embedded vectors
    if !proto.query_vectors.is_empty() {
        let query_vectors: Vec<QueryVector> = proto
            .query_vectors
            .iter()
            .map(|qv| QueryVector {
                vector: Vector::new(qv.vector.clone()),
                weight: if qv.weight == 0.0 { 1.0 } else { qv.weight },
                fields: if qv.fields.is_empty() {
                    None
                } else {
                    Some(qv.fields.clone())
                },
            })
            .collect();

        builder = builder.vector_query(VectorSearchQuery::Vectors(query_vectors));
    }

    if let Some(vp) = &proto.vector_params {
        builder = apply_vector_params(builder, vp, proto)?;
    }

    // Limit and offset
    if proto.limit > 0 {
        builder = builder.limit(proto.limit as usize);
    }
    builder = builder.offset(proto.offset as usize);

    // Fusion. An unset `k` or weight takes the default the HTTP gateway and
    // MCP fill in, and an explicit 0 is kept (Issue #1551); the engine checks
    // the values (Issue #1540).
    if let Some(fusion) = &proto.fusion
        && let Some(alg) = &fusion.algorithm
    {
        let fusion_alg = match alg {
            v1::fusion_algorithm::Algorithm::Rrf(rrf) => FusionAlgorithm::RRF {
                k: rrf.k.unwrap_or(FusionAlgorithm::DEFAULT_RRF_K),
            },
            v1::fusion_algorithm::Algorithm::WeightedSum(ws) => FusionAlgorithm::WeightedSum {
                lexical_weight: ws.lexical_weight.unwrap_or(DEFAULT_WEIGHTED_SUM_WEIGHT),
                vector_weight: ws.vector_weight.unwrap_or(DEFAULT_WEIGHTED_SUM_WEIGHT),
            },
        };
        builder = builder.fusion_algorithm(fusion_alg);
    }

    // Highlighting (Issue #1134). Independent of has_lexical_overrides: it
    // applies to whichever lexical query the request carries (DSL or the
    // overridden LexicalSearchQuery::Dsl above).
    if let Some(highlight) = &proto.highlight {
        if highlight.fields.is_empty() {
            return Err(tonic::Status::invalid_argument(
                "highlight.fields must not be empty",
            ));
        }
        builder = builder.highlight(highlight.fields.clone());
        if has_highlight_config(highlight) {
            builder = builder.highlight_config(highlight_config_from_proto(highlight)?);
        }
    }

    // Rescoring (Issue #1351). The engine validates the window, the field
    // and the query; only the message shape is checked here.
    if let Some(rescore) = &proto.rescore {
        builder = builder.rescore(rescore_from_proto(rescore)?);
    }

    // Grouping (Issue #1297). The engine validates the field and the size.
    if let Some(group_by) = &proto.group_by {
        builder = builder.group_by(group_by_from_proto(group_by));
    }

    // The total hit count (Issue #1472). The engine rejects `up_to: 0`.
    if let Some(track_total_hits) = &proto.track_total_hits {
        builder = builder.track_total_hits(track_total_hits_from_proto(track_total_hits));
    }

    // The spell correction (Issue #1960). The engine validates the values.
    if let Some(spell_correction) = &proto.spell_correction {
        builder = builder.spell_correction(super::spell_correction::from_proto(spell_correction)?);
    }

    // Partial results at the time limit (Issue #1980).
    builder = builder.allow_partial_results(proto.allow_partial_results);

    // The distance of each hit (Issue #2143). The engine validates the field
    // and the range of the center.
    if let Some(distance) = &proto.distance {
        let distance = super::sort::distance_from_proto(distance)?;
        builder = builder.distance(distance.field, distance.center);
    }

    Ok(builder.build())
}

/// Build the engine's [`TrackTotalHits`] from the proto message (Issue
/// #1472): `up_to` is [`TrackTotalHits::UpTo`] and `exact: true`
/// [`TrackTotalHits::Exact`]. `exact: false` and a message without `mode`
/// count nothing, as an unset `track_total_hits` does, and as an unset
/// `algorithm` in a set `fusion` is ignored.
fn track_total_hits_from_proto(proto: &v1::TrackTotalHits) -> TrackTotalHits {
    use v1::track_total_hits::Mode;

    match proto.mode {
        Some(Mode::UpTo(threshold)) => TrackTotalHits::UpTo(threshold),
        Some(Mode::Exact(true)) => TrackTotalHits::Exact,
        Some(Mode::Exact(false)) | None => TrackTotalHits::Disabled,
    }
}

/// Parse the JSON form of `track_total_hits`, shared by the HTTP gateway's
/// `POST /v1/search` and the MCP search tools (Issue #1472). As in
/// Elasticsearch, the value is
///
/// - an integer `n`: count exactly up to `n` matches (`up_to`). 0 is passed
///   on, and the engine rejects it as for gRPC;
/// - `true`: count every match (`exact`);
/// - `false` or `null`: count nothing, as an absent key does.
///
/// # Errors
///
/// Returns an error naming the key for any other value (`1.5`, `-1`,
/// `"1000"`, an object), instead of reading it as absent.
pub fn track_total_hits_from_json(
    json: &serde_json::Value,
) -> Result<Option<v1::TrackTotalHits>, String> {
    use serde_json::Value;
    use v1::track_total_hits::Mode;

    let mode = match json {
        Value::Null | Value::Bool(false) => return Ok(None),
        Value::Bool(true) => Mode::Exact(true),
        _ => Mode::UpTo(json.as_u64().ok_or_else(|| {
            format!(
                "track_total_hits must be true, false or an integer between 0 and {}",
                u64::MAX
            )
        })?),
    };
    Ok(Some(v1::TrackTotalHits { mode: Some(mode) }))
}

/// Convert the engine's total hit count to proto (Issue #1472).
pub fn total_hits_to_proto(total: &TotalHits) -> v1::TotalHits {
    let relation = match total.relation {
        TotalHitsRelation::Exact => v1::TotalHitsRelation::Exact,
        TotalHitsRelation::AtLeast => v1::TotalHitsRelation::AtLeast,
    };
    v1::TotalHits {
        value: total.value,
        relation: relation as i32,
    }
}

/// The JSON of a total hit count, shared by the HTTP gateway and the MCP
/// search tools (Issue #1472): `{"value": 12, "relation": "eq"}`. The
/// relation is written as Elasticsearch writes it, `"eq"` for an exact
/// count and `"gte"` for a lower bound. A relation the server does not send
/// (unspecified, or a value this build does not know) is read as `"gte"`,
/// which claims no more than `value`.
pub fn total_hits_to_json(total: &v1::TotalHits) -> serde_json::Value {
    let relation = match v1::TotalHitsRelation::try_from(total.relation) {
        Ok(v1::TotalHitsRelation::Exact) => "eq",
        _ => "gte",
    };
    serde_json::json!({ "value": total.value, "relation": relation })
}

/// Build a [`GroupBy`] from proto `GroupByParams`: an unset `group_size`
/// keeps one hit per group.
fn group_by_from_proto(params: &v1::GroupByParams) -> GroupBy {
    let group_by = GroupBy::new(params.field.clone());
    match params.group_size {
        Some(group_size) => group_by.group_size(group_size as usize),
        None => group_by,
    }
}

/// Parse the JSON form of [`v1::GroupByParams`], shared by the HTTP
/// gateway's `POST /v1/search` and the MCP search tools (Issue #1297):
///
/// ```json
/// {"field": "_id", "group_size": 3}
/// ```
///
/// `field` is required; `group_size` is optional. A malformed value is an
/// error rather than ignored, as for `rescore`: dropping it would change
/// what `limit` counts without telling the caller.
///
/// # Errors
///
/// Returns a message describing the first malformed part, a key other than
/// `field` and `group_size` included (Issue #1706).
pub fn group_by_params_from_json(json: &serde_json::Value) -> Result<v1::GroupByParams, String> {
    use serde_json::Value;

    let obj = json.as_object().ok_or("group_by must be an object")?;
    reject_unknown_keys(obj, "group_by", &["field", "group_size"])?;
    let field = obj
        .get("field")
        .and_then(Value::as_str)
        .ok_or("group_by.field must be a string")?
        .to_string();
    let group_size = match obj.get("group_size") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("group_by.group_size must be a non-negative integer")?,
        ),
    };
    Ok(v1::GroupByParams { field, group_size })
}

/// Apply proto `VectorParams` to the builder (Issue #1342).
///
/// Every field either takes effect or fails the request: nothing is
/// silently ignored. proto3 cannot tell an unset `float` from `0.0`, so a
/// zero `min_score` sets no threshold and a zero `overfetch` keeps the
/// engine default.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` when the request has no vector part, when
/// `fields` would reach no query vector, or when a value is out of range.
#[allow(clippy::result_large_err)]
fn apply_vector_params(
    mut builder: SearchRequestBuilder,
    vp: &v1::VectorParams,
    proto: &v1::SearchRequest,
) -> Result<SearchRequestBuilder, tonic::Status> {
    let invalid =
        |message: String| tonic::Status::invalid_argument(format!("vector_params: {message}"));

    // The vector part is `query_vectors` plus any vector clauses of `query`
    // (Issue #1366); the server cannot tell whether `query` has vector
    // clauses without parsing it, so the params are applied to them.
    if proto.query_vectors.is_empty() && proto.query.is_empty() {
        return Err(invalid(
            "the request has no vector part (no query_vectors and no query)".to_string(),
        ));
    }

    let score_mode = match v1::VectorScoreMode::try_from(vp.score_mode) {
        Ok(v1::VectorScoreMode::WeightedSum) => VectorScoreMode::WeightedSum,
        Ok(v1::VectorScoreMode::MaxSim) => VectorScoreMode::MaxSim,
        Ok(v1::VectorScoreMode::LateInteraction) => VectorScoreMode::LateInteraction,
        Err(_) => return Err(invalid(format!("unknown score_mode {}", vp.score_mode))),
    };
    builder = builder.vector_score_mode(score_mode);

    if !vp.min_score.is_finite() {
        return Err(invalid(format!(
            "min_score must be finite, got {}",
            vp.min_score
        )));
    }
    if vp.min_score > 0.0 {
        builder = builder.vector_min_score(vp.min_score);
    }

    // Issue #481 Stage 2: fields with rerank_storage (HNSW, Flat, IVF)
    // honor the factor; other fields fall back to Stage 1 ranking. A
    // zero value disables rerank, matching `None`.
    if let Some(factor) = vp.rerank_factor
        && factor > 0
    {
        builder = builder.vector_rerank_factor(factor as usize);
    }

    match vp.ef_search {
        Some(0) => return Err(invalid("ef_search must be greater than 0".to_string())),
        Some(ef) => builder = builder.vector_ef_search(ef as usize),
        None => {}
    }

    if !vp.overfetch.is_finite() || vp.overfetch < 0.0 {
        return Err(invalid(format!(
            "overfetch must be a finite, non-negative number, got {}",
            vp.overfetch
        )));
    }
    if vp.overfetch > 0.0 {
        builder = builder.vector_overfetch(vp.overfetch);
    }

    if !vp.fields.is_empty() {
        // A query vector's own fields win, and every DSL vector clause
        // names its field, so `fields` reaches only query_vectors entries
        // that name none.
        if !proto.query_vectors.iter().any(|qv| qv.fields.is_empty()) {
            return Err(invalid(
                "fields applies only to query_vectors entries that name no field; \
                 DSL vector clauses and query_vectors with their own fields ignore it"
                    .to_string(),
            ));
        }
        builder = builder.vector_fields(
            vp.fields
                .iter()
                .cloned()
                .map(FieldSelector::Exact)
                .collect(),
        );
    }

    Ok(builder)
}

/// Build [`RescoreOptions`] from proto `RescoreParams`.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` when no rescorer or no late-interaction query
/// is set.
#[allow(clippy::result_large_err)]
fn rescore_from_proto(params: &v1::RescoreParams) -> Result<RescoreOptions, tonic::Status> {
    let Some(v1::rescore_params::Rescorer::LateInteraction(late)) = &params.rescorer else {
        return Err(tonic::Status::invalid_argument(
            "rescore.late_interaction must be set",
        ));
    };
    let options = match &late.query {
        Some(v1::late_interaction_rescore::Query::Vectors(vectors)) => {
            let vectors = document::vector_array_from_proto(vectors)
                .into_iter()
                .map(Vector::new)
                .collect();
            RescoreOptions::late_interaction(late.field.clone(), vectors)
        }
        Some(v1::late_interaction_rescore::Query::Text(text)) => {
            RescoreOptions::late_interaction_text(late.field.clone(), text.clone())
        }
        None => {
            return Err(tonic::Status::invalid_argument(
                "rescore.late_interaction needs vectors or text",
            ));
        }
    };
    Ok(match params.window_size {
        Some(window_size) => options.window_size(window_size as usize),
        None => options,
    })
}

/// Parse the JSON form of [`v1::RescoreParams`], shared by the HTTP
/// gateway's `POST /v1/search` and the MCP `search` tool (Issue #1351):
///
/// ```json
/// {"window_size": 100,
///  "late_interaction": {"field": "body_colbert", "vectors": [[0.1, 0.2], [0.3, 0.4]]}}
/// ```
///
/// `late_interaction` takes exactly one of `vectors` (equal-length numeric
/// arrays) and `text`, where `null` is the same as omitting the key (Issue
/// #1524); `window_size` is optional. A malformed value is an error rather
/// than ignored: the caller asked for a rescore explicitly, and dropping it
/// would silently return the first-stage ranking.
///
/// # Errors
///
/// Returns a message describing the first malformed part, a key that
/// `rescore` or `late_interaction` does not take included (Issue #1706).
pub fn rescore_params_from_json(json: &serde_json::Value) -> Result<v1::RescoreParams, String> {
    use serde_json::Value;

    let obj = json.as_object().ok_or("rescore must be an object")?;
    reject_unknown_keys(obj, "rescore", &["window_size", "late_interaction"])?;
    let window_size = match obj.get("window_size") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("rescore.window_size must be a non-negative integer")?,
        ),
    };
    let late = obj
        .get("late_interaction")
        .ok_or("rescore.late_interaction is required")?
        .as_object()
        .ok_or("rescore.late_interaction must be an object")?;
    reject_unknown_keys(
        late,
        "rescore.late_interaction",
        &["field", "vectors", "text"],
    )?;
    let field = late
        .get("field")
        .and_then(Value::as_str)
        .ok_or("rescore.late_interaction.field must be a string")?
        .to_string();
    // `null` is the same as omitting the key, as for every other key of the
    // gateway (Issue #1524); it used to count as the key being set.
    let present = |key: &str| late.get(key).filter(|v| !v.is_null());
    let query = match (present("vectors"), present("text")) {
        (Some(vectors), None) => {
            v1::late_interaction_rescore::Query::Vectors(token_vectors_from_json(vectors)?)
        }
        (None, Some(text)) => v1::late_interaction_rescore::Query::Text(
            text.as_str()
                .ok_or("rescore.late_interaction.text must be a string")?
                .to_string(),
        ),
        _ => {
            return Err(
                "rescore.late_interaction needs exactly one of vectors and text".to_string(),
            );
        }
    };
    Ok(v1::RescoreParams {
        window_size,
        rescorer: Some(v1::rescore_params::Rescorer::LateInteraction(
            v1::LateInteractionRescore {
                field,
                query: Some(query),
            },
        )),
    })
}

/// Pack a JSON array of equal-length numeric arrays row-major.
///
/// An empty array packs to no vectors, which the engine rejects with its
/// own message.
fn token_vectors_from_json(json: &serde_json::Value) -> Result<v1::VectorArrayValue, String> {
    const WHAT: &str = "rescore.late_interaction.vectors";
    let rows = json
        .as_array()
        .ok_or_else(|| format!("{WHAT} must be an array of numeric arrays"))?;
    let dimension = rows
        .first()
        .and_then(serde_json::Value::as_array)
        .map_or(0, Vec::len);
    let mut values = Vec::with_capacity(rows.len() * dimension);
    for (i, row) in rows.iter().enumerate() {
        let row = row
            .as_array()
            .ok_or_else(|| format!("{WHAT}: element {i} is not an array"))?;
        if row.is_empty() || row.len() != dimension {
            return Err(format!(
                "{WHAT}: vector {i} has {} values, expected {dimension}",
                row.len()
            ));
        }
        for value in row {
            let number = value
                .as_f64()
                .ok_or_else(|| format!("{WHAT}: vector {i} holds a non-number"))?;
            values.push(number as f32);
        }
    }
    Ok(v1::VectorArrayValue {
        dimension: dimension as u32,
        values,
    })
}

/// Parse the JSON form of [`v1::FusionAlgorithm`], shared by the HTTP
/// gateway's `POST /v1/search` and the MCP `search` tool (Issue #1523):
/// exactly one of `{"rrf": {"k": 60}}` and `{"weighted_sum":
/// {"lexical_weight": 0.5, "vector_weight": 0.5}}`, whose numbers default to
/// the values shown.
///
/// # Errors
///
/// Returns a message when `json` is not an object, when `rrf` or
/// `weighted_sum` is present and not `null` but not an object, when one of
/// their keys is present and not `null` but not a number, or when neither or
/// both are set. These used to fall back to the default (k 60, weights 0.5,
/// or no `fusion`), and `rrf` won over `weighted_sum` (Issue #1524).
/// `"rrf": null` is the same as omitting `rrf`. A number of the right type
/// but out of range, such as a negative `k`, is rejected by the engine
/// (Issue #1540). A key that `fusion`, `rrf` or `weighted_sum` does not
/// take is an error too (Issue #1706).
pub fn fusion_algorithm_from_json(json: &serde_json::Value) -> Result<v1::FusionAlgorithm, String> {
    use v1::fusion_algorithm::Algorithm;
    let obj = json.as_object().ok_or("fusion must be an object")?;
    reject_unknown_keys(obj, "fusion", &["rrf", "weighted_sum"])?;
    let error = |message: String| format!("fusion: {message}");
    let rrf = json_optional_object(obj, "rrf").map_err(error)?;
    let weighted_sum = json_optional_object(obj, "weighted_sum").map_err(error)?;
    let algorithm = match (rrf, weighted_sum) {
        (Some(rrf), None) => {
            reject_unknown_keys(rrf, "fusion.rrf", &["k"])?;
            let k = json_optional_f64(rrf, "k")
                .map_err(|e| error(format!("rrf: {e}")))?
                .unwrap_or(FusionAlgorithm::DEFAULT_RRF_K);
            Algorithm::Rrf(v1::Rrf { k: Some(k) })
        }
        (None, Some(ws)) => {
            reject_unknown_keys(
                ws,
                "fusion.weighted_sum",
                &["lexical_weight", "vector_weight"],
            )?;
            let weight = |key: &str| {
                json_optional_f64(ws, key)
                    .map(|w| Some(w.map_or(DEFAULT_WEIGHTED_SUM_WEIGHT, |w| w as f32)))
                    .map_err(|e| error(format!("weighted_sum: {e}")))
            };
            Algorithm::WeightedSum(v1::WeightedSum {
                lexical_weight: weight("lexical_weight")?,
                vector_weight: weight("vector_weight")?,
            })
        }
        _ => {
            return Err("fusion must have exactly one of \"rrf\" and \"weighted_sum\"".to_string());
        }
    };
    Ok(v1::FusionAlgorithm {
        algorithm: Some(algorithm),
    })
}

/// Parse the JSON form of the field boosts (`{"title": 2.0}`), shared by the
/// HTTP gateway's `POST /v1/search` and the MCP `search` tool (Issue #1523).
/// A `null` boost is the same as omitting the field.
///
/// # Errors
///
/// Returns a message when `json` is not an object, or naming the field when
/// its boost is not a number, such as `"2"`, which used to be dropped (Issue
/// #1524). A negative or infinite boost is rejected by the engine (Issue
/// #1540).
pub fn field_boosts_from_json(json: &serde_json::Value) -> Result<HashMap<String, f32>, String> {
    json.as_object()
        .ok_or("field_boosts must be an object")?
        .iter()
        .filter(|(_, boost)| !boost.is_null())
        .map(|(field, boost)| {
            boost
                .as_f64()
                .map(|boost| (field.clone(), boost as f32))
                .ok_or_else(|| format!("field_boosts: \"{field}\" must be a number"))
        })
        .collect()
}

/// Parse the JSON form of [`v1::HighlightParams`], shared by the HTTP
/// gateway's `POST /v1/search` and the MCP search tools (Issues #1134,
/// #1523). Accepts either the array shorthand (just a field list) —
/// `["title", "body"]` — or the full object form —
/// `{"fields": ["body"], "max_fragments": 2, "tag": "em", ...}`. Returns
/// `Ok(None)` for `null` and for an empty field list (`[]`, `{}` or
/// `{"fields": []}`), which the gateway treats the same as an absent
/// `highlight` key and the MCP tools reject; [`from_proto`] rejects an
/// explicitly empty field list, but these have the right types and request
/// nothing.
///
/// # Errors
///
/// Returns an error when `json` is neither an array of strings nor an
/// object, when `fields` is present and not `null` but not an array of
/// strings, or `tag` or `css_class` not a string, instead of dropping the
/// value (Issue #1524), when `max_fragments` or `fragment_size` is present
/// and not `null` but not an integer that fits `u32`, or
/// `max_analyzed_chars` one that fits `u64`, instead of using the default or
/// wrapping (Issue #1490), or when `require_field_match` or
/// `return_entire_field_if_no_highlight` is present and not `null` but not
/// `true` or `false`, instead of using the default (Issue #1511). Every key
/// is checked even when the field list is empty, and a key the object does
/// not take is an error (Issue #1706).
pub fn highlight_params_from_json(
    json: &serde_json::Value,
) -> Result<Option<v1::HighlightParams>, String> {
    use serde_json::Value;

    const SHAPE: &str = "highlight must be an array of strings or an object";
    let obj = match json {
        Value::Null => return Ok(None),
        Value::Array(_) => {
            let fields = json_to_string_array(json).ok_or_else(|| SHAPE.to_string())?;
            return Ok((!fields.is_empty()).then(|| v1::HighlightParams {
                fields,
                ..Default::default()
            }));
        }
        Value::Object(obj) => obj,
        _ => return Err(SHAPE.to_string()),
    };
    reject_unknown_keys(
        obj,
        "highlight",
        &[
            "fields",
            "max_fragments",
            "fragment_size",
            "tag",
            "css_class",
            "max_analyzed_chars",
            "require_field_match",
            "return_entire_field_if_no_highlight",
        ],
    )?;
    let error = |message: String| format!("highlight: {message}");
    let fields = json_optional_string_array(obj, "fields")
        .map_err(error)?
        .unwrap_or_default();
    let max_fragments = json_optional_u32(obj, "max_fragments").map_err(error)?;
    let fragment_size = json_optional_u32(obj, "fragment_size").map_err(error)?;
    let tag = json_optional_str(obj, "tag").map_err(error)?;
    let css_class = json_optional_str(obj, "css_class").map_err(error)?;
    let max_analyzed_chars = json_optional_u64(obj, "max_analyzed_chars").map_err(error)?;
    let require_field_match = json_optional_bool(obj, "require_field_match").map_err(error)?;
    let return_entire_field_if_no_highlight =
        json_optional_bool(obj, "return_entire_field_if_no_highlight").map_err(error)?;
    if fields.is_empty() {
        return Ok(None);
    }
    Ok(Some(v1::HighlightParams {
        fields,
        max_fragments,
        fragment_size,
        tag: tag.map(str::to_string),
        css_class: css_class.map(str::to_string),
        require_field_match,
        max_analyzed_chars,
        return_entire_field_if_no_highlight,
    }))
}

/// Whether `params` sets any field beyond `fields`, i.e. whether a
/// non-default [`HighlightConfig`] needs to be built at all.
fn has_highlight_config(params: &v1::HighlightParams) -> bool {
    params.max_fragments.is_some()
        || params.fragment_size.is_some()
        || params.tag.as_deref().is_some_and(|s| !s.is_empty())
        || params.css_class.as_deref().is_some_and(|s| !s.is_empty())
        || params.require_field_match.is_some()
        || params.max_analyzed_chars.is_some()
        || params.return_entire_field_if_no_highlight.is_some()
}

/// Build a [`HighlightConfig`] from proto `HighlightParams`, layering set
/// fields onto [`HighlightConfig::default`]. `max_fragments` and
/// `fragment_size` reject zero (a zero-sized budget can never highlight
/// anything, which almost certainly indicates a client bug); an empty `tag`
/// or `css_class` is treated as unset rather than rejected, since an empty
/// tag is comparatively harmless and DSL-adjacent tooling may round-trip an
/// unset optional string as `""`.
#[allow(clippy::result_large_err)]
fn highlight_config_from_proto(
    params: &v1::HighlightParams,
) -> Result<HighlightConfig, tonic::Status> {
    let mut config = HighlightConfig::default();

    if let Some(max_fragments) = params.max_fragments {
        if max_fragments == 0 {
            return Err(tonic::Status::invalid_argument(
                "highlight.max_fragments must be greater than zero",
            ));
        }
        config = config.max_fragments(max_fragments as usize);
    }
    if let Some(fragment_size) = params.fragment_size {
        if fragment_size == 0 {
            return Err(tonic::Status::invalid_argument(
                "highlight.fragment_size must be greater than zero",
            ));
        }
        config = config.fragment_size(fragment_size as usize);
    }
    if let Some(tag) = &params.tag
        && !tag.is_empty()
    {
        config = config.tag(tag.clone());
    }
    if let Some(css_class) = &params.css_class
        && !css_class.is_empty()
    {
        config = config.css_class(css_class.clone());
    }
    if let Some(require_field_match) = params.require_field_match {
        config = config.require_field_match(require_field_match);
    }
    if let Some(max_analyzed_chars) = params.max_analyzed_chars {
        config.max_analyzed_chars = max_analyzed_chars as usize;
    }
    if let Some(return_entire) = params.return_entire_field_if_no_highlight {
        config.return_entire_field_if_no_highlight = return_entire;
    }

    Ok(config)
}

/// Convert the engine's response into a proto `SearchResponse`: its results,
/// its total hit count when the request asked for one (Issue #1472), what
/// its spell correction found when the request asked for one (Issue
/// #1960), and whether its time limit cut it, with the reason (Issue
/// #1980).
pub fn response_to_proto(response: &laurus::SearchResponse) -> v1::SearchResponse {
    v1::SearchResponse {
        results: response.results.iter().map(result_to_proto).collect(),
        total_hits: response.total_hits.as_ref().map(total_hits_to_proto),
        spell_correction: response
            .spell_correction
            .as_ref()
            .map(super::spell_correction::result_to_proto),
        partial: response.partial,
        partial_reason: response.partial_reason.clone(),
    }
}

/// Add a partial response's mark to `body`, the JSON of a search response
/// over the HTTP gateway or MCP (Issue #1980): `"partial": true` and
/// `"partial_reason"`. A complete response gets the body it got before.
pub fn add_partial_mark_to_json(response: &v1::SearchResponse, body: &mut serde_json::Value) {
    if response.partial {
        body["partial"] = serde_json::Value::Bool(true);
        if let Some(reason) = &response.partial_reason {
            body["partial_reason"] = serde_json::Value::String(reason.clone());
        }
    }
}

/// Convert a laurus SearchResult into a proto SearchResult, its group's
/// inner hits included (Issue #1297).
pub fn result_to_proto(result: &SearchResult) -> v1::SearchResult {
    v1::SearchResult {
        id: result.id.clone(),
        score: result.score,
        document: result.document.as_ref().map(document::to_proto),
        highlights: result
            .highlights
            .iter()
            .map(|(field, fragments)| {
                (
                    field.clone(),
                    v1::Highlights {
                        fragments: fragments.clone(),
                    },
                )
            })
            .collect::<HashMap<_, _>>(),
        group_key: result.group_key.as_ref().map(document::data_value_to_proto),
        inner_hits: result.inner_hits.iter().map(result_to_proto).collect(),
        distance: result.distance,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_request(highlight: Option<v1::HighlightParams>) -> v1::SearchRequest {
        v1::SearchRequest {
            query: "title:rust".to_string(),
            highlight,
            ..Default::default()
        }
    }

    #[test]
    fn from_proto_without_highlight_leaves_it_unset() {
        let request = from_proto(&base_request(None)).unwrap();
        assert!(request.lexical_options.highlight.is_none());
    }

    fn late_interaction(
        window_size: Option<u32>,
        query: Option<v1::late_interaction_rescore::Query>,
    ) -> v1::SearchRequest {
        v1::SearchRequest {
            rescore: Some(v1::RescoreParams {
                window_size,
                rescorer: Some(v1::rescore_params::Rescorer::LateInteraction(
                    v1::LateInteractionRescore {
                        field: "tokens".to_string(),
                        query,
                    },
                )),
            }),
            ..base_request(None)
        }
    }

    /// #1351: packed token vectors and query text become the engine's
    /// rescore options, with the default window when none is given.
    #[test]
    fn from_proto_builds_late_interaction_rescore() {
        let vectors = v1::late_interaction_rescore::Query::Vectors(v1::VectorArrayValue {
            dimension: 2,
            values: vec![1.0, 0.0, 0.0, 1.0],
        });
        let request = from_proto(&late_interaction(None, Some(vectors))).unwrap();
        let rescore = request.rescore.expect("rescore is set");
        assert_eq!(rescore.window_size, RescoreOptions::DEFAULT_WINDOW_SIZE);
        match rescore.rescorer {
            laurus::Rescorer::LateInteraction {
                field,
                query: laurus::LateInteractionQuery::Vectors(vectors),
            } => {
                assert_eq!(field, "tokens");
                assert_eq!(vectors.len(), 2);
                assert_eq!(vectors[1].data.as_slice(), [0.0, 1.0]);
            }
            other => panic!("unexpected rescorer {other:?}"),
        }

        let text = v1::late_interaction_rescore::Query::Text("rust".to_string());
        let rescore = from_proto(&late_interaction(Some(7), Some(text)))
            .unwrap()
            .rescore
            .unwrap();
        assert_eq!(rescore.window_size, 7);
        assert!(matches!(
            rescore.rescorer,
            laurus::Rescorer::LateInteraction {
                query: laurus::LateInteractionQuery::Text(ref t),
                ..
            } if t == "rust"
        ));
    }

    #[test]
    fn from_proto_rejects_a_rescore_without_rescorer_or_query() {
        let mut no_rescorer = base_request(None);
        no_rescorer.rescore = Some(v1::RescoreParams {
            window_size: None,
            rescorer: None,
        });
        for request in [no_rescorer, late_interaction(None, None)] {
            let Err(status) = from_proto(&request) else {
                panic!("expected INVALID_ARGUMENT for {request:?}");
            };
            assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
        }
    }

    #[test]
    fn rescore_params_from_json_parses_vectors_and_text() {
        let params = rescore_params_from_json(&serde_json::json!({
            "window_size": 50,
            "late_interaction": {"field": "tokens", "vectors": [[1, 0.5], [0, 1]]}
        }))
        .unwrap();
        assert_eq!(params.window_size, Some(50));
        let Some(v1::rescore_params::Rescorer::LateInteraction(late)) = params.rescorer else {
            panic!("late interaction expected");
        };
        assert_eq!(late.field, "tokens");
        assert_eq!(
            late.query,
            Some(v1::late_interaction_rescore::Query::Vectors(
                v1::VectorArrayValue {
                    dimension: 2,
                    values: vec![1.0, 0.5, 0.0, 1.0],
                }
            ))
        );

        let params = rescore_params_from_json(&serde_json::json!({
            "late_interaction": {"field": "tokens", "text": "rust"}
        }))
        .unwrap();
        assert_eq!(params.window_size, None);
    }

    /// Issue #1524: `null` for one of `vectors` and `text` is the same as
    /// omitting it; it used to count as set, so the request was rejected
    /// for having both.
    #[test]
    fn rescore_params_from_json_reads_null_as_omitted() {
        let query = |late_interaction: serde_json::Value| {
            let params = rescore_params_from_json(&serde_json::json!({
                "late_interaction": late_interaction
            }));
            match params.map(|p| p.rescorer) {
                Ok(Some(v1::rescore_params::Rescorer::LateInteraction(late))) => Ok(late.query),
                other => Err(format!("{other:?}")),
            }
        };
        assert_eq!(
            query(serde_json::json!({"field": "t", "text": "rust", "vectors": null})),
            Ok(Some(v1::late_interaction_rescore::Query::Text(
                "rust".to_string()
            )))
        );
        assert_eq!(
            query(serde_json::json!({"field": "t", "vectors": [[1, 0]], "text": null})),
            Ok(Some(v1::late_interaction_rescore::Query::Vectors(
                v1::VectorArrayValue {
                    dimension: 2,
                    values: vec![1.0, 0.0],
                }
            )))
        );
    }

    #[test]
    fn rescore_params_from_json_rejects_malformed_values() {
        let cases = [
            (serde_json::json!([]), "must be an object"),
            (serde_json::json!({}), "late_interaction is required"),
            (
                serde_json::json!({"window_size": -1, "late_interaction": {"field": "t", "text": "q"}}),
                "window_size",
            ),
            (
                serde_json::json!({"late_interaction": {"text": "q"}}),
                "field must be a string",
            ),
            (
                serde_json::json!({"late_interaction": {"field": "t"}}),
                "exactly one of vectors and text",
            ),
            (
                serde_json::json!({"late_interaction": {"field": "t", "text": "q", "vectors": [[1]]}}),
                "exactly one of vectors and text",
            ),
            (
                serde_json::json!({"late_interaction": {"field": "t", "text": null, "vectors": null}}),
                "exactly one of vectors and text",
            ),
            (
                serde_json::json!({"late_interaction": {"field": "t", "vectors": [[1, 0], [1]]}}),
                "vector 1 has 1 values, expected 2",
            ),
            (
                serde_json::json!({"late_interaction": {"field": "t", "vectors": [[1, "x"]]}}),
                "non-number",
            ),
            (
                serde_json::json!({"late_interaction": {"field": "t", "vectors": [1, 2]}}),
                "element 0 is not an array",
            ),
        ];
        for (json, expected) in cases {
            let err = rescore_params_from_json(&json).unwrap_err();
            assert!(err.contains(expected), "{json}: {err}");
        }
    }

    #[test]
    fn from_proto_with_highlight_sets_the_builder_option() {
        let proto = base_request(Some(v1::HighlightParams {
            fields: vec!["title".to_string(), "body".to_string()],
            ..Default::default()
        }));
        let request = from_proto(&proto).unwrap();
        let options = request.lexical_options.highlight.expect("highlight set");
        assert_eq!(options.fields, ["title", "body"]);
        // No config fields were set on the proto, so the default HighlightConfig applies.
        assert_eq!(options.config.tag, "mark");
        assert!(options.config.require_field_match);
    }

    #[test]
    fn from_proto_rejects_empty_highlight_fields() {
        let proto = base_request(Some(v1::HighlightParams::default()));
        match from_proto(&proto) {
            Err(err) => assert_eq!(err.code(), tonic::Code::InvalidArgument),
            Ok(_) => panic!("expected an error for empty highlight.fields"),
        }
    }

    #[test]
    fn from_proto_highlight_config_layers_settings_onto_defaults() {
        let proto = base_request(Some(v1::HighlightParams {
            fields: vec!["body".to_string()],
            max_fragments: Some(2),
            fragment_size: Some(80),
            tag: Some("em".to_string()),
            css_class: Some("hl".to_string()),
            require_field_match: Some(false),
            max_analyzed_chars: Some(500),
            return_entire_field_if_no_highlight: Some(true),
        }));
        let request = from_proto(&proto).unwrap();
        let options = request.lexical_options.highlight.expect("highlight set");
        assert_eq!(options.config.max_fragments, 2);
        assert_eq!(options.config.fragment_size, 80);
        assert_eq!(options.config.tag, "em");
        assert_eq!(options.config.css_class.as_deref(), Some("hl"));
        assert!(!options.config.require_field_match);
        assert_eq!(options.config.max_analyzed_chars, 500);
        assert!(options.config.return_entire_field_if_no_highlight);
    }

    #[test]
    fn from_proto_rejects_zero_max_fragments_and_zero_fragment_size() {
        let zero_fragments = base_request(Some(v1::HighlightParams {
            fields: vec!["body".to_string()],
            max_fragments: Some(0),
            ..Default::default()
        }));
        match from_proto(&zero_fragments) {
            Err(err) => assert_eq!(err.code(), tonic::Code::InvalidArgument),
            Ok(_) => panic!("expected an error for max_fragments = 0"),
        }

        let zero_size = base_request(Some(v1::HighlightParams {
            fields: vec!["body".to_string()],
            fragment_size: Some(0),
            ..Default::default()
        }));
        match from_proto(&zero_size) {
            Err(err) => assert_eq!(err.code(), tonic::Code::InvalidArgument),
            Ok(_) => panic!("expected an error for fragment_size = 0"),
        }
    }

    #[test]
    fn from_proto_treats_empty_tag_and_css_class_as_unset() {
        let proto = base_request(Some(v1::HighlightParams {
            fields: vec!["body".to_string()],
            tag: Some(String::new()),
            css_class: Some(String::new()),
            ..Default::default()
        }));
        let request = from_proto(&proto).unwrap();
        let options = request.lexical_options.highlight.expect("highlight set");
        assert_eq!(options.config.tag, "mark");
        assert_eq!(options.config.css_class, None);
    }

    #[test]
    fn result_to_proto_fills_the_highlights_map() {
        let mut highlights = HashMap::new();
        highlights.insert(
            "body".to_string(),
            vec!["<mark>Rust</mark> is great".to_string()],
        );
        let result = SearchResult {
            id: "doc1".to_string(),
            score: 1.5,
            distance: None,
            document: None,
            highlights,
            group_key: None,
            inner_hits: Vec::new(),
        };

        let proto = result_to_proto(&result);
        assert_eq!(
            proto.highlights["body"].fragments,
            ["<mark>Rust</mark> is great"]
        );
    }

    #[test]
    fn result_to_proto_omits_empty_highlights() {
        let result = SearchResult {
            id: "doc1".to_string(),
            score: 1.5,
            distance: None,
            document: None,
            highlights: HashMap::new(),
            group_key: None,
            inner_hits: Vec::new(),
        };

        let proto = result_to_proto(&result);
        assert!(proto.highlights.is_empty());
    }

    // ── vector_params (Issue #1342) ─────────────────────────────────────

    fn query_vector(fields: &[&str]) -> v1::QueryVector {
        v1::QueryVector {
            vector: vec![1.0, 0.0],
            weight: 1.0,
            fields: fields.iter().map(|f| f.to_string()).collect(),
        }
    }

    /// Every field set to a value distinct from its default.
    fn every_vector_param() -> v1::VectorParams {
        v1::VectorParams {
            fields: vec!["a".to_string()],
            score_mode: v1::VectorScoreMode::MaxSim as i32,
            overfetch: 3.0,
            min_score: 0.25,
            rerank_factor: Some(4),
            ef_search: Some(80),
        }
    }

    fn assert_fields(request: &laurus::SearchRequest, expected: &[&str]) {
        let fields = request
            .vector_options
            .fields
            .as_ref()
            .expect("fields must be set");
        let names: Vec<&str> = fields
            .iter()
            .map(|f| match f {
                FieldSelector::Exact(name) => name.as_str(),
                other => panic!("unexpected selector {other:?}"),
            })
            .collect();
        assert_eq!(names, expected);
    }

    fn assert_non_field_params(request: &laurus::SearchRequest) {
        let options = &request.vector_options;
        assert!(matches!(options.score_mode, VectorScoreMode::MaxSim));
        assert_eq!(options.min_score, 0.25);
        assert_eq!(options.rerank_factor, Some(4));
        assert_eq!(options.ef_search, Some(80));
        assert_eq!(options.overfetch, 3.0);
    }

    #[test]
    fn from_proto_applies_every_vector_param_to_query_vectors() {
        let request = from_proto(&v1::SearchRequest {
            query_vectors: vec![query_vector(&[])],
            vector_params: Some(every_vector_param()),
            ..Default::default()
        })
        .unwrap();
        assert_non_field_params(&request);
        assert_fields(&request, &["a"]);
    }

    /// The vector part of a DSL query gets `vector_params` too; `fields`
    /// is left out because a DSL vector clause names its own field.
    #[test]
    fn from_proto_applies_vector_params_to_a_dsl_query() {
        let request = from_proto(&v1::SearchRequest {
            query: "vec:\"rust\"".to_string(),
            vector_params: Some(v1::VectorParams {
                fields: Vec::new(),
                ..every_vector_param()
            }),
            ..Default::default()
        })
        .unwrap();
        assert!(matches!(request.query, laurus::SearchQuery::Dsl(_)));
        assert_non_field_params(&request);
        assert!(request.vector_options.fields.is_none());
    }

    /// `fields` is accepted when some query vector names no field, also
    /// alongside a DSL `query` with or without lexical overrides (#1366).
    #[test]
    fn from_proto_accepts_fields_when_a_query_vector_names_none() {
        let mixed = v1::SearchRequest {
            query_vectors: vec![query_vector(&["b"]), query_vector(&[])],
            vector_params: Some(every_vector_param()),
            ..Default::default()
        };
        let with_overrides = v1::SearchRequest {
            query: "title:rust".to_string(),
            lexical_params: Some(v1::LexicalParams::default()),
            query_vectors: vec![query_vector(&[])],
            vector_params: Some(every_vector_param()),
            ..Default::default()
        };
        let without_overrides = v1::SearchRequest {
            query: "title:rust".to_string(),
            query_vectors: vec![query_vector(&[])],
            vector_params: Some(every_vector_param()),
            ..Default::default()
        };
        for proto in [mixed, with_overrides, without_overrides] {
            let request = from_proto(&proto).unwrap();
            assert_fields(&request, &["a"]);
        }
    }

    /// Issue #1366: `query_vectors` sent with a DSL `query` are kept and
    /// added to the DSL's vector part.
    #[test]
    fn from_proto_keeps_query_vectors_with_a_dsl_query() {
        let request = from_proto(&v1::SearchRequest {
            query: "title:rust".to_string(),
            query_vectors: vec![query_vector(&[])],
            ..Default::default()
        })
        .unwrap();
        assert!(
            matches!(
                request.query,
                laurus::SearchQuery::DslWithVectors {
                    ref dsl,
                    vectors: VectorSearchQuery::Vectors(ref v),
                } if dsl == "title:rust" && v.len() == 1
            ),
            "{:?}",
            request.query
        );
    }

    /// Issue #1366: `lexical_params` / `field_boosts` no longer turn `query`
    /// into a lexical-only query; it stays a unified DSL query and the
    /// lexical options still apply.
    #[test]
    fn from_proto_parses_query_as_dsl_with_lexical_overrides() {
        let request = from_proto(&v1::SearchRequest {
            query: "title:rust".to_string(),
            lexical_params: Some(v1::LexicalParams {
                min_score: 0.5,
                ..Default::default()
            }),
            field_boosts: [("title".to_string(), 2.0)].into_iter().collect(),
            ..Default::default()
        })
        .unwrap();
        assert!(
            matches!(request.query, laurus::SearchQuery::Dsl(ref d) if d == "title:rust"),
            "{:?}",
            request.query
        );
        assert_eq!(request.lexical_options.min_score, 0.5);
        assert_eq!(
            request.lexical_options.field_boosts.get("title"),
            Some(&2.0)
        );

        // vector_params without `fields` now apply to the DSL's vector clauses.
        let with_vector_params = from_proto(&v1::SearchRequest {
            query: "title:rust".to_string(),
            lexical_params: Some(v1::LexicalParams::default()),
            vector_params: Some(v1::VectorParams {
                fields: Vec::new(),
                ..every_vector_param()
            }),
            ..Default::default()
        })
        .unwrap();
        assert_non_field_params(&with_vector_params);
    }

    /// Issue #1540: `field_boosts` and `lexical_params.min_score` reach the
    /// engine without a `query` too, so that it can reject an out-of-range
    /// value there, while the options only a lexical query uses stay unset.
    #[test]
    fn from_proto_passes_boosts_and_min_score_without_a_query() {
        let request = from_proto(&v1::SearchRequest {
            query_vectors: vec![query_vector(&[])],
            lexical_params: Some(v1::LexicalParams {
                min_score: f32::NAN,
                timeout_ms: Some(5),
                parallel: true,
                ..Default::default()
            }),
            field_boosts: [("title".to_string(), -1.0)].into_iter().collect(),
            ..Default::default()
        })
        .unwrap();
        let options = &request.lexical_options;
        assert!(options.min_score.is_nan(), "{options:?}");
        assert_eq!(options.field_boosts.get("title"), Some(&-1.0));
        assert_eq!(options.timeout_ms, None);
        assert!(!options.parallel);
    }

    /// Issue #1476: an unknown `SortOrder` is `INVALID_ARGUMENT` instead of
    /// an ascending sort, even without a `query` or with an empty `field`,
    /// and ASC and DESC sort as asked.
    #[test]
    fn from_proto_rejects_an_unknown_sort_order() {
        let request = |query: &str, field: &str, order: i32| v1::SearchRequest {
            query: query.to_string(),
            query_vectors: vec![query_vector(&[])],
            lexical_params: Some(v1::LexicalParams {
                sort_by: Some(v1::SortSpec {
                    field: field.to_string(),
                    order,
                    center: None,
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        // Every request that is not rejected as expected, so a failure lists
        // all of them rather than the first.
        let mut wrong = Vec::new();
        for (query, field) in [("title:rust", "year"), ("", "year"), ("title:rust", "")] {
            for order in [2, 7, -1] {
                let status = from_proto(&request(query, field, order)).err();
                let expected = format!("lexical_params: unknown sort_by.order {order}");
                let got = status.as_ref().map(|s| (s.code(), s.message()));
                if got != Some((tonic::Code::InvalidArgument, expected.as_str())) {
                    wrong.push(format!("{query:?} {field:?} {order}: {status:?}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");

        for (order, expected) in [
            (v1::SortOrder::Asc, laurus::SortOrder::Asc),
            (v1::SortOrder::Desc, laurus::SortOrder::Desc),
        ] {
            let sorted = from_proto(&request("title:rust", "year", order as i32)).unwrap();
            assert_eq!(
                sorted.lexical_options.sort_by,
                laurus::SortField::Field {
                    name: "year".to_string(),
                    order: expected
                }
            );
        }
    }

    /// Issue #2143: `sort_by` and `distance` reach the engine with a `query`
    /// and without one, where `sort_by` used to be dropped.
    #[test]
    fn from_proto_passes_the_sort_and_the_distance() {
        let center = v1::DistanceCenter {
            point: Some(v1::distance_center::Point::Geo(v1::GeoPoint {
                latitude: 35.5,
                longitude: 139.5,
            })),
        };
        let expected = laurus::DistanceCenter::Geo(laurus::GeoPoint::new(35.5, 139.5));
        for query in ["title:rust", ""] {
            let request = from_proto(&v1::SearchRequest {
                query: query.to_string(),
                query_vectors: vec![query_vector(&[])],
                lexical_params: Some(v1::LexicalParams {
                    sort_by: Some(v1::SortSpec {
                        field: "near".to_string(),
                        order: v1::SortOrder::Desc as i32,
                        center: Some(center),
                    }),
                    ..Default::default()
                }),
                distance: Some(v1::DistanceFrom {
                    field: "far".to_string(),
                    center: Some(center),
                }),
                ..Default::default()
            })
            .unwrap();
            assert_eq!(
                request.lexical_options.sort_by,
                laurus::SortField::Distance {
                    field: "near".to_string(),
                    center: expected,
                    order: laurus::SortOrder::Desc,
                },
                "{query:?}"
            );
            assert_eq!(
                request.distance,
                Some(laurus::DistanceFrom::new("far", expected)),
                "{query:?}"
            );
        }
        let neither = from_proto(&base_request(None)).unwrap();
        assert_eq!(neither.lexical_options.sort_by, laurus::SortField::Score);
        assert_eq!(neither.distance, None);
    }

    /// Issue #2143: a hit's distance, and that of its group's inner hits.
    #[test]
    fn result_to_proto_carries_the_distance() {
        let hit = |distance| SearchResult {
            id: "a".to_string(),
            score: 1.0,
            document: None,
            highlights: HashMap::new(),
            group_key: None,
            inner_hits: Vec::new(),
            distance,
        };
        let proto = result_to_proto(&SearchResult {
            inner_hits: vec![hit(Some(0.0)), hit(None)],
            ..hit(Some(420.5))
        });
        assert_eq!(proto.distance, Some(420.5));
        assert_eq!(proto.inner_hits[0].distance, Some(0.0));
        assert_eq!(proto.inner_hits[1].distance, None);
    }

    /// proto3 cannot tell an unset `float` from `0.0`: `overfetch == 0`
    /// keeps the engine default and `min_score == 0` sets no threshold.
    #[test]
    fn from_proto_treats_zero_floats_as_unset() {
        let request = from_proto(&v1::SearchRequest {
            query_vectors: vec![query_vector(&[])],
            vector_params: Some(v1::VectorParams::default()),
            ..Default::default()
        })
        .unwrap();
        let defaults = laurus::VectorSearchOptions::default();
        assert_eq!(request.vector_options.overfetch, defaults.overfetch);
        assert_eq!(request.vector_options.min_score, defaults.min_score);
        assert_eq!(request.vector_options.ef_search, None);
        assert!(request.vector_options.fields.is_none());
    }

    #[test]
    fn from_proto_rejects_vector_params_that_would_be_ignored() {
        let with = |f: fn(&mut v1::SearchRequest)| {
            let mut proto = v1::SearchRequest {
                query_vectors: vec![query_vector(&[])],
                vector_params: Some(every_vector_param()),
                ..Default::default()
            };
            f(&mut proto);
            proto
        };
        let cases = [
            ("no query at all", with(|p| p.query_vectors.clear())),
            (
                "fields with a DSL-only request",
                with(|p| {
                    p.query = "vec:\"rust\"".to_string();
                    p.query_vectors.clear();
                }),
            ),
            (
                "fields when every query vector names its own",
                with(|p| p.query_vectors = vec![query_vector(&["b"])]),
            ),
            (
                "unknown score_mode",
                with(|p| p.vector_params.as_mut().unwrap().score_mode = 99),
            ),
            (
                "NaN min_score",
                with(|p| p.vector_params.as_mut().unwrap().min_score = f32::NAN),
            ),
            (
                "negative overfetch",
                with(|p| p.vector_params.as_mut().unwrap().overfetch = -1.0),
            ),
            (
                "NaN overfetch",
                with(|p| p.vector_params.as_mut().unwrap().overfetch = f32::NAN),
            ),
            (
                "infinite overfetch",
                with(|p| p.vector_params.as_mut().unwrap().overfetch = f32::INFINITY),
            ),
            (
                "zero ef_search",
                with(|p| p.vector_params.as_mut().unwrap().ef_search = Some(0)),
            ),
        ];
        for (case, proto) in cases {
            let Err(status) = from_proto(&proto) else {
                panic!("{case}: expected INVALID_ARGUMENT");
            };
            assert_eq!(
                status.code(),
                tonic::Code::InvalidArgument,
                "{case}: {status:?}"
            );
            assert!(
                status.message().contains("vector_params"),
                "{case}: {status:?}"
            );
        }
    }

    // ── group_by (Issue #1297) ──────────────────────────────────────────

    fn grouped_request(group_by: Option<v1::GroupByParams>) -> v1::SearchRequest {
        v1::SearchRequest {
            query: "title:rust".to_string(),
            group_by,
            ..Default::default()
        }
    }

    #[test]
    fn from_proto_sets_group_by() {
        let request = from_proto(&grouped_request(Some(v1::GroupByParams {
            field: "_id".to_string(),
            group_size: Some(3),
        })))
        .unwrap();
        assert_eq!(request.group_by, Some(GroupBy::new("_id").group_size(3)));

        // An unset group_size keeps one hit per group.
        let request = from_proto(&grouped_request(Some(v1::GroupByParams {
            field: "parent".to_string(),
            group_size: None,
        })))
        .unwrap();
        assert_eq!(request.group_by, Some(GroupBy::new("parent")));

        assert_eq!(from_proto(&grouped_request(None)).unwrap().group_by, None);
    }

    #[test]
    fn group_by_params_from_json_parses_the_documented_shape() {
        assert_eq!(
            group_by_params_from_json(&serde_json::json!({"field": "_id", "group_size": 3})),
            Ok(v1::GroupByParams {
                field: "_id".to_string(),
                group_size: Some(3),
            })
        );
        for absent in [
            serde_json::json!({"field": "_id"}),
            serde_json::json!({"field": "_id", "group_size": null}),
        ] {
            assert_eq!(
                group_by_params_from_json(&absent),
                Ok(v1::GroupByParams {
                    field: "_id".to_string(),
                    group_size: None,
                })
            );
        }
    }

    #[test]
    fn group_by_params_from_json_rejects_malformed_values() {
        let cases = [
            (serde_json::json!("_id"), "must be an object"),
            (serde_json::json!({}), "group_by.field"),
            (serde_json::json!({"field": 1}), "group_by.field"),
            (
                serde_json::json!({"field": "_id", "group_size": -1}),
                "group_by.group_size",
            ),
            (
                serde_json::json!({"field": "_id", "group_size": 2.5}),
                "group_by.group_size",
            ),
            (
                serde_json::json!({"field": "_id", "group_size": u64::from(u32::MAX) + 1}),
                "group_by.group_size",
            ),
        ];
        for (json, fragment) in cases {
            let err = group_by_params_from_json(&json).unwrap_err();
            assert!(err.contains(fragment), "{json}: {err}");
        }
    }

    #[test]
    fn result_to_proto_carries_the_group_key_and_inner_hits() {
        let hit = |id: &str| SearchResult {
            id: id.to_string(),
            score: 1.0,
            distance: None,
            document: None,
            highlights: HashMap::new(),
            group_key: Some(laurus::DataValue::Text("doc".to_string())),
            inner_hits: Vec::new(),
        };
        let mut leader = hit("a");
        leader.inner_hits = vec![hit("b"), hit("c")];

        let proto = result_to_proto(&leader);
        assert_eq!(
            proto.group_key,
            Some(document::data_value_to_proto(&laurus::DataValue::Text(
                "doc".to_string()
            )))
        );
        let inner: Vec<&str> = proto.inner_hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(inner, ["b", "c"]);
        assert!(
            proto
                .inner_hits
                .iter()
                .all(|h| h.group_key == proto.group_key)
        );
    }

    fn track(mode: Option<v1::track_total_hits::Mode>) -> Option<v1::TrackTotalHits> {
        Some(v1::TrackTotalHits { mode })
    }

    /// Issue #1472: `track_total_hits` reaches the engine's request: `up_to`
    /// as `UpTo`, `exact: true` as `Exact`; `exact: false`, a message
    /// without `mode` and an unset field count nothing.
    #[test]
    fn from_proto_sets_track_total_hits() {
        use v1::track_total_hits::Mode;

        let converted = |track_total_hits: Option<v1::TrackTotalHits>| {
            from_proto(&v1::SearchRequest {
                track_total_hits,
                ..base_request(None)
            })
            .unwrap()
            .track_total_hits
        };
        assert_eq!(
            converted(track(Some(Mode::UpTo(1000)))),
            TrackTotalHits::UpTo(1000)
        );
        assert_eq!(
            converted(track(Some(Mode::Exact(true)))),
            TrackTotalHits::Exact
        );
        assert_eq!(
            converted(track(Some(Mode::Exact(false)))),
            TrackTotalHits::Disabled
        );
        assert_eq!(converted(track(None)), TrackTotalHits::Disabled);
        assert_eq!(converted(None), TrackTotalHits::Disabled);
        // 0 is passed on for the engine to reject, as other ranges are.
        assert_eq!(
            converted(track(Some(Mode::UpTo(0)))),
            TrackTotalHits::UpTo(0)
        );
    }

    /// Issue #1472: the JSON `track_total_hits` takes an integer, `true` or
    /// `false`, as Elasticsearch does, and rejects other values naming the
    /// key instead of reading them as absent.
    #[test]
    fn track_total_hits_from_json_reads_the_gateway_values() {
        use serde_json::json;
        use v1::track_total_hits::Mode;

        let mode = |json: serde_json::Value| {
            track_total_hits_from_json(&json).map(|t| t.and_then(|t| t.mode))
        };
        assert_eq!(mode(json!(1000)), Ok(Some(Mode::UpTo(1000))));
        assert_eq!(mode(json!(0)), Ok(Some(Mode::UpTo(0))));
        assert_eq!(mode(json!(u64::MAX)), Ok(Some(Mode::UpTo(u64::MAX))));
        assert_eq!(mode(json!(true)), Ok(Some(Mode::Exact(true))));
        assert_eq!(mode(json!(false)), Ok(None));
        assert_eq!(mode(serde_json::Value::Null), Ok(None));

        let expected = format!(
            "track_total_hits must be true, false or an integer between 0 and {}",
            u64::MAX
        );
        for wrong in [
            json!(1.5),
            json!(1000.0),
            json!(-1),
            json!("1000"),
            json!("true"),
            json!({"up_to": 10}),
            json!([10]),
        ] {
            assert_eq!(mode(wrong.clone()), Err(expected.clone()), "{wrong}");
        }
    }

    /// Issue #1472: the engine's total and its relation reach the proto
    /// response, and only when the search counted.
    #[test]
    fn response_to_proto_carries_the_total() {
        let response = |total_hits: Option<TotalHits>| {
            response_to_proto(&laurus::SearchResponse {
                results: Vec::new(),
                total_hits,
                spell_correction: None,
                ..Default::default()
            })
            .total_hits
        };
        assert_eq!(response(None), None);
        assert_eq!(
            response(Some(TotalHits::exact(12))),
            Some(v1::TotalHits {
                value: 12,
                relation: v1::TotalHitsRelation::Exact as i32,
            })
        );
        assert_eq!(
            response(Some(TotalHits::at_least(1000))),
            Some(v1::TotalHits {
                value: 1000,
                relation: v1::TotalHitsRelation::AtLeast as i32,
            })
        );
    }

    /// Issue #1980: `allow_partial_results` reaches the engine's request,
    /// false when unset.
    #[test]
    fn from_proto_sets_allow_partial_results() {
        let converted = |allow_partial_results: bool| {
            from_proto(&v1::SearchRequest {
                allow_partial_results,
                ..base_request(None)
            })
            .unwrap()
            .allow_partial_results
        };
        assert!(converted(true));
        assert!(!converted(false));
    }

    /// Issue #1980: the response's `partial` and `partial_reason` reach the
    /// proto response.
    #[test]
    fn response_to_proto_carries_the_partial_mark() {
        let reason = "the request ran past the lexical timeout_ms of 0 ms while scanning postings";
        let proto = response_to_proto(&laurus::SearchResponse {
            partial: true,
            partial_reason: Some(reason.to_string()),
            ..Default::default()
        });
        assert!(proto.partial);
        assert_eq!(proto.partial_reason.as_deref(), Some(reason));

        let proto = response_to_proto(&laurus::SearchResponse::default());
        assert!(!proto.partial);
        assert_eq!(proto.partial_reason, None);
    }

    /// Issue #1472: a total's JSON names its relation as Elasticsearch
    /// does, and reads a relation the server does not send as a lower
    /// bound.
    #[test]
    fn total_hits_to_json_writes_eq_and_gte() {
        use serde_json::json;

        let json = |relation: i32| total_hits_to_json(&v1::TotalHits { value: 7, relation });
        assert_eq!(
            json(v1::TotalHitsRelation::Exact as i32),
            json!({"value": 7, "relation": "eq"})
        );
        assert_eq!(
            json(v1::TotalHitsRelation::AtLeast as i32),
            json!({"value": 7, "relation": "gte"})
        );
        assert_eq!(
            json(v1::TotalHitsRelation::Unspecified as i32),
            json!({"value": 7, "relation": "gte"})
        );
        assert_eq!(json(99), json!({"value": 7, "relation": "gte"}));
    }
}
