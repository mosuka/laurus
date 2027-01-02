//! Output formatting utilities for CLI results.
//!
//! This module provides functions to render search results, documents, and
//! index statistics in either a human-readable table or JSON format. The
//! desired format is selected via the [`OutputFormat`] enum.

use std::collections::HashMap;

use base64::Engine as _;
use clap::ValueEnum;
use laurus::{
    DataValue, Document, EngineStats, PhraseSuggestResponse, SearchResponse, SearchResult,
    SpellCorrectionResult, SuggestResponse, TotalHits, TotalHitsRelation,
};
use serde_json::json;
use tabled::settings::location::ByColumnName;
use tabled::settings::{Remove, Style};
use tabled::{Table, Tabled};

/// Output format for CLI results.
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum OutputFormat {
    /// Human-readable table.
    Table,
    /// JSON output.
    Json,
}

/// Print a search's response to stdout: its results, and its total hit
/// count when the search asked for one (Issue #1472).
///
/// JSON is the object [`search_response_to_json`] builds, and a table the
/// text [`search_response_table`] builds.
///
/// # Arguments
///
/// * `response` - The [`SearchResponse`] returned by the engine.
/// * `format` - The desired output format (table or JSON).
pub fn print_search_response(response: &SearchResponse, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            let json = search_response_to_json(response);
            println!("{}", serde_json::to_string_pretty(&json).unwrap());
        }
        OutputFormat::Table => println!("{}", search_response_table(response)),
    }
}

/// The JSON [`print_search_response`] prints: `{"results": [...]}`, as the
/// HTTP gateway and laurus-mcp return a search, with `"total_hits"`,
/// `{"value": 12, "relation": "eq"}`, only when the search asked for a
/// total (Issue #1472), and `"spell_correction"`, in the gateway's form,
/// only when it asked for one (Issue #1960). The results used to be
/// printed as a bare array.
fn search_response_to_json(response: &SearchResponse) -> serde_json::Value {
    let mut json = json!({ "results": search_results_to_json(&response.results) });
    if let Some(total_hits) = &response.total_hits {
        let relation = match total_hits.relation {
            TotalHitsRelation::Exact => "eq",
            TotalHitsRelation::AtLeast => "gte",
        };
        json["total_hits"] = json!({ "value": total_hits.value, "relation": relation });
    }
    if let Some(correction) = &response.spell_correction {
        use laurus_server::convert::spell_correction;

        json["spell_correction"] =
            spell_correction::result_to_json(&spell_correction::result_to_proto(correction));
    }
    json
}

/// The line under a table that shows a search's total hit count (Issue
/// #1472): `Total hits: 12` when exact, `Total hits: at least 1000` when a
/// lower bound.
fn total_hits_line(total_hits: &TotalHits) -> String {
    match total_hits.relation {
        TotalHitsRelation::Exact => format!("Total hits: {}", total_hits.value),
        TotalHitsRelation::AtLeast => format!("Total hits: at least {}", total_hits.value),
    }
}

/// The table [`print_search_response`] prints: the results, or "No results
/// found." when there are none, followed by [`total_hits_line`] when the
/// search asked for a total (Issue #1472), and by
/// [`spell_correction_lines`] when its spell correction found collations
/// (Issue #1960).
fn search_response_table(response: &SearchResponse) -> String {
    let mut text = search_results_table(&response.results);
    if let Some(total_hits) = &response.total_hits {
        text.push('\n');
        text.push_str(&total_hits_line(total_hits));
    }
    if let Some(correction) = &response.spell_correction {
        for line in spell_correction_lines(correction) {
            text.push('\n');
            text.push_str(&line);
        }
    }
    text
}

/// The lines under a table that show a spell correction's collations, one
/// per line, since a query string can hold spaces and commas: the best
/// as `Showing results for: <collation>` when the results are its,
/// `Did you mean: <collation>` otherwise (Issue #1960), and each further
/// one as `Or: <collation>` (Issue #1991); none without a collation.
fn spell_correction_lines(correction: &SpellCorrectionResult) -> Vec<String> {
    correction
        .collations
        .iter()
        .enumerate()
        .map(|(i, collation)| {
            let query = &collation.query;
            match i {
                0 if correction.replaced => format!("Showing results for: {query}"),
                0 => format!("Did you mean: {query}"),
                _ => format!("Or: {query}"),
            }
        })
        .collect()
}

/// Search results as a table, or "No results found." when there are none.
fn search_results_table(results: &[SearchResult]) -> String {
    if results.is_empty() {
        return "No results found.".to_string();
    }

    let has_highlights = results.iter().any(|r| {
        std::iter::once(r)
            .chain(&r.inner_hits)
            .any(|hit| !hit.highlights.is_empty())
    });
    let grouped = results
        .iter()
        .any(|r| r.group_key.is_some() || !r.inner_hits.is_empty());
    let has_distances = results.iter().any(|r| {
        std::iter::once(r)
            .chain(&r.inner_hits)
            .any(|hit| hit.distance.is_some())
    });
    let mut rows = Vec::new();
    for result in results {
        rows.push(search_result_row(result, false));
        // A group's inner hits follow it, indented (Issue #1297).
        rows.extend(
            result
                .inner_hits
                .iter()
                .map(|hit| search_result_row(hit, true)),
        );
    }

    let mut table = Table::new(&rows);
    table.with(Style::rounded());
    // Highlighting was not requested for this search (Issue #1134):
    // drop the column instead of rendering it empty on every row.
    if !has_highlights {
        table.with(Remove::column(ByColumnName::new("Highlights")));
    }
    // Likewise for an ungrouped search (Issue #1297).
    if !grouped {
        table.with(Remove::column(ByColumnName::new("Group")));
    }
    // And for one without a distance (Issue #2143).
    if !has_distances {
        table.with(Remove::column(ByColumnName::new("Distance")));
    }
    table.to_string()
}

/// One table row of [`search_results_table`]: a result, or one of a group's
/// inner hits (`inner`), whose ID is indented under its group's result and
/// whose `Group` cell stays empty (Issue #1297). Each has its own distance
/// (Issue #2143), `-` without a point.
fn search_result_row(result: &SearchResult, inner: bool) -> SearchResultRow {
    let fields = result
        .document
        .as_ref()
        .map(|doc| format_fields_compact(&doc.fields))
        .unwrap_or_default();
    SearchResultRow {
        id: if inner {
            format!("  ↳ {}", result.id)
        } else {
            result.id.clone()
        },
        score: format!("{:.4}", result.score),
        distance: match result.distance {
            Some(distance) => format!("{distance:.1} m"),
            None => "-".to_string(),
        },
        group: match (&result.group_key, inner) {
            (_, true) => String::new(),
            (Some(key), false) => format_data_value(key),
            (None, false) => "-".to_string(),
        },
        fields,
        highlights: format_highlights_compact(&result.highlights),
    }
}

/// Convert search results to the JSON [`search_response_to_json`] puts
/// under `"results"`: `{"id", "score", "distance"?, "fields"?,
/// "highlights"?, "group_key"?, "inner_hits"?}` per result. `"highlights"`
/// is present only when at least one field actually highlighted (Issue
/// #1134); `"group_key"` only when set and `"inner_hits"` only when
/// non-empty, each inner hit in the same shape (Issue #1297); `"distance"`,
/// in meters, only when the hit has one (Issue #2143). This matches the HTTP
/// gateway's and laurus-mcp's `SearchResult` -> JSON conversions.
fn search_results_to_json(results: &[SearchResult]) -> Vec<serde_json::Value> {
    results
        .iter()
        .map(|r| {
            let mut obj = json!({
                "id": r.id,
                "score": r.score,
            });
            if let Some(distance) = r.distance {
                obj["distance"] = json!(distance);
            }
            if let Some(ref doc) = r.document {
                obj["fields"] = fields_to_json(&doc.fields);
            }
            if !r.highlights.is_empty() {
                obj["highlights"] = json!(r.highlights);
            }
            if let Some(ref group_key) = r.group_key {
                obj["group_key"] = data_value_to_json(group_key);
            }
            if !r.inner_hits.is_empty() {
                obj["inner_hits"] = serde_json::Value::Array(search_results_to_json(&r.inner_hits));
            }
            obj
        })
        .collect()
}

/// Print spelling suggestions to stdout (Issue #1945).
///
/// JSON is the body the HTTP gateway's `POST /v1/suggest` returns, built by
/// the same conversion, and a table the text [`suggest_response_table`]
/// builds.
///
/// # Arguments
///
/// * `response` - The [`SuggestResponse`] returned by the engine.
/// * `format` - The desired output format (table or JSON).
pub fn print_suggest_response(response: &SuggestResponse, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            let json = suggest_response_to_json(response);
            println!("{}", serde_json::to_string_pretty(&json).unwrap());
        }
        OutputFormat::Table => println!("{}", suggest_response_table(response)),
    }
}

/// The JSON [`print_suggest_response`] prints: `{"tokens": [{"field",
/// "token", "start_offset", "end_offset", "suggestions": [{"word",
/// "score", "freq"}]}]}`, through the conversion the HTTP gateway and
/// laurus-mcp use.
fn suggest_response_to_json(response: &SuggestResponse) -> serde_json::Value {
    use laurus_server::convert::suggest;

    suggest::response_to_json(&suggest::response_to_proto(response))
}

/// The table [`print_suggest_response`] prints: one row per suggestion,
/// with the token and its byte offsets on its first, and a token without
/// suggestions on a row of its own; "No tokens." when the text has none.
fn suggest_response_table(response: &SuggestResponse) -> String {
    if response.tokens.is_empty() {
        return "No tokens.".to_string();
    }
    let mut rows = Vec::new();
    for token in &response.tokens {
        let first = SuggestionRow {
            token: token.token.clone(),
            start: token.start_offset.to_string(),
            end: token.end_offset.to_string(),
            word: "-".to_string(),
            score: String::new(),
            freq: String::new(),
        };
        if token.words.is_empty() {
            rows.push(first);
            continue;
        }
        for (i, word) in token.words.iter().enumerate() {
            let row = SuggestionRow {
                word: word.string.clone(),
                score: format!("{:.4}", word.score),
                freq: word.freq.to_string(),
                ..if i == 0 {
                    first.clone()
                } else {
                    SuggestionRow::default()
                }
            };
            rows.push(row);
        }
    }
    let mut table = Table::new(&rows);
    table.with(Style::rounded());
    table.to_string()
}

/// Print a phrase suggest response (Issue #2004): a table of the
/// suggestions, best first, or the JSON the HTTP gateway's
/// `POST /v1/suggest_phrase` returns.
pub fn print_phrase_suggest_response(response: &PhraseSuggestResponse, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            let json = phrase_suggest_response_to_json(response);
            println!("{}", serde_json::to_string_pretty(&json).unwrap());
        }
        OutputFormat::Table => println!("{}", phrase_suggest_response_table(response)),
    }
}

/// The JSON [`print_phrase_suggest_response`] prints:
/// `{"suggestions": [{"text", "score", "highlighted"}]}`, through the
/// conversion the HTTP gateway and laurus-mcp use.
fn phrase_suggest_response_to_json(response: &PhraseSuggestResponse) -> serde_json::Value {
    use laurus_server::convert::phrase_suggest;

    phrase_suggest::response_to_json(&phrase_suggest::response_to_proto(response))
}

/// The table [`print_phrase_suggest_response`] prints: one row per
/// suggestion, with its highlighted text when the request asked for one;
/// "No suggestions." when there are none.
fn phrase_suggest_response_table(response: &PhraseSuggestResponse) -> String {
    if response.suggestions.is_empty() {
        return "No suggestions.".to_string();
    }
    let rows: Vec<PhraseSuggestionRow> = response
        .suggestions
        .iter()
        .map(|suggestion| PhraseSuggestionRow {
            text: suggestion.text.clone(),
            score: format!("{:.4e}", suggestion.score),
            highlighted: suggestion.highlighted.clone().unwrap_or_default(),
        })
        .collect();
    let mut table = Table::new(&rows);
    table.with(Style::rounded());
    if response
        .suggestions
        .iter()
        .all(|suggestion| suggestion.highlighted.is_none())
    {
        table.with(Remove::column(ByColumnName::new("Highlighted")));
    }
    table.to_string()
}

/// Print documents to stdout.
///
/// # Arguments
///
/// * `id` - The external document ID used for display.
/// * `documents` - Slice of [`Document`] entries (may contain multiple chunks).
/// * `format` - The desired output format (table or JSON).
pub fn print_documents(id: &str, documents: &[Document], format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            let json_docs: Vec<serde_json::Value> = documents
                .iter()
                .map(|doc| {
                    json!({
                        "id": id,
                        "fields": fields_to_json(&doc.fields),
                    })
                })
                .collect();
            println!("{}", serde_json::to_string_pretty(&json_docs).unwrap());
        }
        OutputFormat::Table => {
            if documents.is_empty() {
                println!("No documents found for id '{id}'.");
                return;
            }

            let rows: Vec<DocumentRow> = documents
                .iter()
                .enumerate()
                .map(|(i, doc)| DocumentRow {
                    id: if i == 0 {
                        id.to_string()
                    } else {
                        format!("{id} (chunk {i})")
                    },
                    fields: format_fields_compact(&doc.fields),
                })
                .collect();

            let table = Table::new(&rows).with(Style::rounded()).to_string();
            println!("{table}");
        }
    }
}

/// Print index statistics to stdout.
///
/// # Arguments
///
/// * `stats` - [`EngineStats`] containing document count and per-field vector
///   statistics.
/// * `format` - The desired output format (table or JSON).
pub fn print_stats(stats: &EngineStats, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            let vector_fields_json: serde_json::Value = stats
                .vector_fields
                .iter()
                .map(|(name, fs)| {
                    (
                        name.clone(),
                        json!({
                            "vector_count": fs.vector_count,
                            "dimension": fs.dimension,
                        }),
                    )
                })
                .collect::<serde_json::Map<String, serde_json::Value>>()
                .into();
            let output = json!({
                "document_count": stats.document_count,
                "vector_fields": vector_fields_json,
            });
            println!("{}", serde_json::to_string_pretty(&output).unwrap());
        }
        OutputFormat::Table => {
            println!("Document count: {}", stats.document_count);

            if !stats.vector_fields.is_empty() {
                let rows: Vec<FieldStatsRow> = stats
                    .vector_fields
                    .iter()
                    .map(|(name, fs)| FieldStatsRow {
                        field: name.clone(),
                        vector_count: fs.vector_count,
                        dimension: fs.dimension,
                    })
                    .collect();

                let table = Table::new(&rows).with(Style::rounded()).to_string();
                println!("\nVector fields:\n{table}");
            }
        }
    }
}

// --- Helper types and functions ---

/// One table row of [`phrase_suggest_response_table`] (Issue #2004).
#[derive(Tabled)]
struct PhraseSuggestionRow {
    #[tabled(rename = "Text")]
    text: String,
    #[tabled(rename = "Score")]
    score: String,
    #[tabled(rename = "Highlighted")]
    highlighted: String,
}

/// One table row of [`suggest_response_table`]: a suggestion, with its
/// token's cells set on the token's first row only.
#[derive(Tabled, Clone, Default)]
struct SuggestionRow {
    #[tabled(rename = "Token")]
    token: String,
    #[tabled(rename = "Start")]
    start: String,
    #[tabled(rename = "End")]
    end: String,
    #[tabled(rename = "Word")]
    word: String,
    #[tabled(rename = "Score")]
    score: String,
    #[tabled(rename = "Freq")]
    freq: String,
}

#[derive(Tabled)]
struct SearchResultRow {
    #[tabled(rename = "ID")]
    id: String,
    #[tabled(rename = "Score")]
    score: String,
    #[tabled(rename = "Distance")]
    distance: String,
    #[tabled(rename = "Group")]
    group: String,
    #[tabled(rename = "Fields")]
    fields: String,
    #[tabled(rename = "Highlights")]
    highlights: String,
}

#[derive(Tabled)]
struct DocumentRow {
    #[tabled(rename = "ID")]
    id: String,
    #[tabled(rename = "Fields")]
    fields: String,
}

#[derive(Tabled)]
struct FieldStatsRow {
    #[tabled(rename = "Field")]
    field: String,
    #[tabled(rename = "Vectors")]
    vector_count: usize,
    #[tabled(rename = "Dimension")]
    dimension: usize,
}

/// Convert field data to a compact display string.
fn format_fields_compact(fields: &HashMap<String, DataValue>) -> String {
    let mut parts: Vec<String> = fields
        .iter()
        .filter(|(k, _)| k.as_str() != "_id")
        .map(|(k, v)| format!("{k}: {}", format_data_value(v)))
        .collect();
    parts.sort();
    parts.join(", ")
}

/// Convert fields to JSON value.
fn fields_to_json(fields: &HashMap<String, DataValue>) -> serde_json::Value {
    let map: serde_json::Map<String, serde_json::Value> = fields
        .iter()
        .filter(|(k, _)| k.as_str() != "_id")
        .map(|(k, v)| (k.clone(), data_value_to_json(v)))
        .collect();
    serde_json::Value::Object(map)
}

/// Convert highlights (Issue #1134) to a compact display string, fields in
/// sorted order for deterministic output: `field: frag1 | frag2, other: ...`.
/// Each fragment is truncated the same way a text field value is.
fn format_highlights_compact(highlights: &HashMap<String, Vec<String>>) -> String {
    let mut fields: Vec<&String> = highlights.keys().collect();
    fields.sort();
    fields
        .into_iter()
        .map(|field| {
            let fragments = highlights[field]
                .iter()
                .map(|fragment| truncate_preview(fragment, TEXT_PREVIEW_CHARS))
                .collect::<Vec<_>>()
                .join(" | ");
            format!("{field}: {fragments}")
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Maximum number of characters rendered for a text value in table output.
///
/// Values longer than this are cut to `TEXT_PREVIEW_CHARS - 3` characters
/// and suffixed with `...` so the rendered cell never exceeds
/// `TEXT_PREVIEW_CHARS` characters.
const TEXT_PREVIEW_CHARS: usize = 80;

/// Truncate `s` to at most `max_chars` characters, on character boundaries
/// rather than byte boundaries — the previous inline version of this logic
/// (`&s[..77]`) sliced raw bytes and panicked whenever the cut point landed
/// inside a multi-byte character, i.e. on essentially any Japanese value.
/// A value cut short is suffixed with `...`.
///
/// `s.len()` (bytes) is always >= the character count, so the byte-length
/// guard short-circuits the O(n) `chars().count()` for the common
/// already-short case without changing the result.
fn truncate_preview(s: &str, max_chars: usize) -> String {
    if s.len() > max_chars && s.chars().count() > max_chars {
        let head: String = s.chars().take(max_chars.saturating_sub(3)).collect();
        format!("{head}...")
    } else {
        s.to_string()
    }
}

/// Format a DataValue for compact display.
fn format_data_value(value: &DataValue) -> String {
    match value {
        DataValue::Null => "null".to_string(),
        DataValue::Bool(b) => b.to_string(),
        DataValue::Int64(i) => i.to_string(),
        DataValue::Float64(f) => f.to_string(),
        DataValue::Text(s) => truncate_preview(s, TEXT_PREVIEW_CHARS),
        DataValue::Bytes(b, _) => format!("<{} bytes>", b.len()),
        DataValue::Vector(v) => format!("<vector dim={}>", v.len()),
        DataValue::DateTime(dt) => dt.to_rfc3339(),
        DataValue::Geo(p) => format!("({}, {})", p.lat, p.lon),
        DataValue::GeoEcef(p) => format!("({}, {}, {})", p.x, p.y, p.z),
        DataValue::Int64Array(arr) => format!(
            "[{}]",
            arr.iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
        DataValue::Float64Array(arr) => format!(
            "[{}]",
            arr.iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
        DataValue::GeoArray(arr) => format!(
            "[{}]",
            arr.iter()
                .map(|p| format!("({}, {})", p.lat, p.lon))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        DataValue::GeoEcefArray(arr) => format!(
            "[{}]",
            arr.iter()
                .map(|p| format!("({}, {}, {})", p.x, p.y, p.z))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        DataValue::DateTimeArray(arr) => format!(
            "[{}]",
            arr.iter()
                .map(|dt| dt.to_rfc3339())
                .collect::<Vec<_>>()
                .join(", ")
        ),
        DataValue::BoolArray(arr) => format!(
            "[{}]",
            arr.iter()
                .map(|b| b.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
        DataValue::TextArray(arr) => format!("[{}]", arr.join(", ")),
        // Same per-element format the scalar `Bytes` arm produces (#1176).
        DataValue::BytesArray(arr) => format!(
            "[{}]",
            arr.iter()
                .map(|(b, _)| format!("<{} bytes>", b.len()))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        DataValue::VectorArray(arr) => format!(
            "<{} vectors dim={}>",
            arr.len(),
            arr.first().map_or(0, Vec::len)
        ),
    }
}

/// Convert DataValue to serde_json::Value.
///
/// The output uses the same field-value shapes that
/// [`laurus::json_to_document`] accepts as input, so `get docs --format
/// json` output round-trips through `put docs` / `add doc --data`. In
/// particular, [`DataValue::Bytes`] is rendered as `{"data": "<base64>",
/// "mime": ...}` — the same object shape `json_to_document` parses back into
/// bytes — rather than a byte count, which would lose the payload entirely.
fn data_value_to_json(value: &DataValue) -> serde_json::Value {
    match value {
        DataValue::Null => serde_json::Value::Null,
        DataValue::Bool(b) => json!(b),
        DataValue::Int64(i) => json!(i),
        DataValue::Float64(f) => json!(f),
        DataValue::Text(s) => json!(s),
        DataValue::Bytes(b, mime) => {
            json!({"data": base64::engine::general_purpose::STANDARD.encode(b), "mime": mime})
        }
        DataValue::Vector(v) => json!(v),
        DataValue::DateTime(dt) => json!(dt.to_rfc3339()),
        DataValue::Geo(p) => json!({"lat": p.lat, "lon": p.lon}),
        DataValue::GeoEcef(p) => json!({"x": p.x, "y": p.y, "z": p.z}),
        DataValue::Int64Array(arr) => json!(arr),
        DataValue::Float64Array(arr) => json!(arr),
        // Same per-point object shape as the single-valued arms, so the
        // output feeds back into `json_to_document`'s geo-array inference.
        DataValue::GeoArray(arr) => json!(
            arr.iter()
                .map(|p| json!({"lat": p.lat, "lon": p.lon}))
                .collect::<Vec<_>>()
        ),
        DataValue::GeoEcefArray(arr) => json!(
            arr.iter()
                .map(|p| json!({"x": p.x, "y": p.y, "z": p.z}))
                .collect::<Vec<_>>()
        ),
        // RFC 3339 strings, the shape `json_to_document` infers back into a
        // multi-valued datetime (#1184).
        DataValue::DateTimeArray(arr) => {
            json!(arr.iter().map(|dt| dt.to_rfc3339()).collect::<Vec<_>>())
        }
        // JSON booleans, the shape `json_to_document` infers back into a
        // multi-valued boolean (#1180).
        DataValue::BoolArray(arr) => json!(arr),
        // JSON strings, the shape `json_to_document` infers back into a
        // multi-valued text field (#1175) — or a datetime array when every
        // element is RFC 3339.
        DataValue::TextArray(arr) => json!(arr),
        // Same per-value `{"data": "<base64>", "mime": ...}` object shape as
        // the single-valued `Bytes` arm (#1176). An *undeclared* field can
        // never infer this shape back (a JSON array of base64 strings is
        // indistinguishable from a plain text array — see
        // `type_inference::infer_option_from_data_value`), so this only
        // round-trips through `put docs` when the target field is already
        // declared `Bytes` with `multi_valued = true`.
        DataValue::BytesArray(arr) => json!(
            arr.iter()
                .map(|(b, mime)| json!({
                    "data": base64::engine::general_purpose::STANDARD.encode(b),
                    "mime": mime
                }))
                .collect::<Vec<_>>()
        ),
        // Nested arrays, the shape `json_to_document` infers back into a
        // MultiVector value (#1177).
        DataValue::VectorArray(arr) => json!(arr),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `format_data_value` used to slice `DataValue::Text` at byte offset
    /// 77, which panics with "byte index 77 is not a char boundary" on any
    /// multi-byte text whose 77th byte falls inside a character. Table
    /// output of a Japanese field triggered this on every search.
    #[test]
    fn format_data_value_truncates_japanese_text_without_panicking() {
        // 100 chars x 3 bytes = 300 bytes; byte 77 splits the 26th char.
        let text = "あ".repeat(100);
        let out = format_data_value(&DataValue::Text(text));
        assert!(out.ends_with("..."), "long text must be elided: {out}");
    }

    /// The 80 limit counts characters, not bytes: 79 Japanese characters
    /// (237 bytes) must survive untouched even though the byte length
    /// exceeds the old byte-based threshold.
    #[test]
    fn format_data_value_truncation_counts_characters_not_bytes() {
        let text = "あ".repeat(79);
        let out = format_data_value(&DataValue::Text(text.clone()));
        assert_eq!(out, text, "79 chars is under the limit despite 237 bytes");
    }

    /// ASCII behavior must stay exactly as before: byte length and
    /// character count coincide for ASCII input.
    #[test]
    fn format_data_value_keeps_short_ascii_text_verbatim() {
        let text = "hello world".to_string();
        let out = format_data_value(&DataValue::Text(text.clone()));
        assert_eq!(out, text);
    }

    /// A 4-byte character (e.g. an emoji) landing exactly at the cut point
    /// must not panic, and the result must remain valid UTF-8 (guaranteed
    /// by construction since we build it from `chars()`).
    #[test]
    fn format_data_value_handles_emoji_at_the_cut_point() {
        let mut text = "a".repeat(TEXT_PREVIEW_CHARS - 3);
        text.push('🍎');
        text.push_str(&"b".repeat(20));
        let out = format_data_value(&DataValue::Text(text));
        assert!(out.ends_with("..."), "long text must be elided: {out}");
    }

    fn result_with_highlights(id: &str, highlights: HashMap<String, Vec<String>>) -> SearchResult {
        SearchResult {
            id: id.to_string(),
            score: 1.0,
            distance: None,
            document: None,
            highlights,
            group_key: None,
            inner_hits: Vec::new(),
        }
    }

    #[test]
    fn format_highlights_compact_sorts_fields_and_joins_fragments() {
        let mut highlights = HashMap::new();
        highlights.insert("title".to_string(), vec!["<mark>Rust</mark>".to_string()]);
        highlights.insert(
            "body".to_string(),
            vec!["frag one".to_string(), "frag two".to_string()],
        );

        let out = format_highlights_compact(&highlights);
        assert_eq!(
            out, "body: frag one | frag two, title: <mark>Rust</mark>",
            "fields sorted alphabetically (body before title): {out}"
        );
    }

    #[test]
    fn format_highlights_compact_is_empty_for_no_highlights() {
        assert_eq!(format_highlights_compact(&HashMap::new()), "");
    }

    /// `search_results_to_json` (Issue #1134): the JSON output must gain a
    /// `"highlights"` key only for a result that actually has one.
    #[test]
    fn search_results_to_json_includes_highlights_only_when_present() {
        let mut highlights = HashMap::new();
        highlights.insert("body".to_string(), vec!["<mark>Rust</mark>".to_string()]);
        let results = vec![
            result_with_highlights("doc1", highlights),
            result_with_highlights("doc2", HashMap::new()),
        ];

        let json = search_results_to_json(&results);
        assert_eq!(
            json[0]["highlights"]["body"],
            serde_json::json!(["<mark>Rust</mark>"])
        );
        assert!(
            json[1].get("highlights").is_none(),
            "a result with no highlights must not have the key: {}",
            json[1]
        );
    }

    /// Table rendering with and without highlights must not panic, and the
    /// `Highlights` column must actually disappear when nothing in the
    /// result set has any (rather than rendering an all-empty column).
    #[test]
    fn print_search_response_table_drops_the_highlights_column_when_empty() {
        let no_highlights = vec![result_with_highlights("doc1", HashMap::new())];
        print_search_response(&response(no_highlights.clone()), OutputFormat::Table);
        print_search_response(&response(no_highlights.clone()), OutputFormat::Json);

        let mut highlights = HashMap::new();
        highlights.insert("body".to_string(), vec!["<mark>Rust</mark>".to_string()]);
        let with_highlights = vec![result_with_highlights("doc1", highlights)];
        print_search_response(&response(with_highlights.clone()), OutputFormat::Table);
        print_search_response(&response(with_highlights.clone()), OutputFormat::Json);
    }

    /// A grouped result: `a` with group key `doc` and inner hit `b`.
    fn grouped_result() -> SearchResult {
        let key = Some(DataValue::Text("doc".to_string()));
        let mut inner = result_with_highlights("b", HashMap::new());
        inner.group_key = key.clone();
        let mut leader = result_with_highlights("a", HashMap::new());
        leader.group_key = key;
        leader.inner_hits = vec![inner];
        leader
    }

    /// Issue #1297: JSON output carries a group's key and nests its inner
    /// hits in the same shape; an ungrouped result gains neither key.
    #[test]
    fn search_results_to_json_nests_inner_hits() {
        let json = search_results_to_json(&[grouped_result()]);
        assert_eq!(json[0]["group_key"], json!("doc"));
        assert_eq!(json[0]["inner_hits"][0]["id"], json!("b"));
        assert_eq!(json[0]["inner_hits"][0]["group_key"], json!("doc"));

        let ungrouped = search_results_to_json(&[result_with_highlights("c", HashMap::new())]);
        assert!(ungrouped[0].get("group_key").is_none(), "{}", ungrouped[0]);
        assert!(ungrouped[0].get("inner_hits").is_none(), "{}", ungrouped[0]);
    }

    /// Issue #1297: table rows show a group's key on its result and indent
    /// its inner hits under it.
    #[test]
    fn search_result_rows_show_the_group_and_indent_inner_hits() {
        let leader = grouped_result();
        let row = search_result_row(&leader, false);
        assert_eq!((row.id.as_str(), row.group.as_str()), ("a", "doc"));
        let row = search_result_row(&leader.inner_hits[0], true);
        assert_eq!((row.id.as_str(), row.group.as_str()), ("  ↳ b", ""));

        let no_key = result_with_highlights("c", HashMap::new());
        assert_eq!(search_result_row(&no_key, false).group, "-");

        // Smoke: both formats print a grouped search without panicking.
        print_search_response(&response(vec![grouped_result()]), OutputFormat::Table);
        print_search_response(&response(vec![grouped_result()]), OutputFormat::Json);
    }

    /// Issue #2143: a hit's distance is in the JSON, in meters, only when it
    /// has one, 0 included, and in the table as a column that is there only
    /// when a hit has one, an inner hit's included.
    #[test]
    fn a_distance_is_shown_only_when_a_hit_has_one() {
        let hit = |id: &str, distance| SearchResult {
            distance,
            ..result_with_highlights(id, HashMap::new())
        };
        let near = SearchResult {
            inner_hits: vec![hit("b", Some(0.0))],
            ..hit("a", None)
        };
        let results = [near.clone(), hit("c", Some(420.54))];

        let json = search_results_to_json(&results);
        assert!(json[0].get("distance").is_none(), "{}", json[0]);
        assert_eq!(json[0]["inner_hits"][0]["distance"], json!(0.0));
        assert_eq!(json[1]["distance"], json!(420.54));

        let cells = |row: SearchResultRow| row.distance;
        assert_eq!(cells(search_result_row(&near, false)), "-");
        assert_eq!(cells(search_result_row(&near.inner_hits[0], true)), "0.0 m");
        assert_eq!(cells(search_result_row(&results[1], false)), "420.5 m");
        for (results, expected) in [(&results[..1], true), (&[hit("d", None)], false)] {
            let table = search_results_table(results);
            assert_eq!(table.contains("Distance"), expected, "{table}");
        }
    }

    /// A response with `results` and no total.
    fn response(results: Vec<SearchResult>) -> SearchResponse {
        SearchResponse {
            results,
            total_hits: None,
            spell_correction: None,
            ..Default::default()
        }
    }

    /// Issue #1960: the JSON has `"spell_correction"`, in the HTTP
    /// gateway's form, only when the search asked for one, and the table
    /// shows the collations under the results, one per line (Issue #1991).
    #[test]
    fn a_spell_correction_is_shown_only_when_asked() {
        let correction = |replaced: bool, collations: &[&str]| SpellCorrectionResult {
            suggestions: Vec::new(),
            collations: collations
                .iter()
                .map(|query| laurus::Collation {
                    query: query.to_string(),
                    total_hits: None,
                    corrections: Vec::new(),
                })
                .collect(),
            replaced,
        };
        let with = |result: SpellCorrectionResult| SearchResponse {
            spell_correction: Some(result),
            ..response(Vec::new())
        };

        assert!(
            search_response_to_json(&response(Vec::new()))
                .get("spell_correction")
                .is_none()
        );
        assert_eq!(
            search_response_to_json(&with(correction(false, &["search"])))["spell_correction"],
            json!({
                "suggestions": [],
                "collations": [{"query": "search", "corrections": []}],
                "replaced": false,
            })
        );

        let table = |result: SpellCorrectionResult| search_response_table(&with(result));
        assert_eq!(
            table(correction(false, &["search"])),
            "No results found.\nDid you mean: search"
        );
        assert_eq!(
            table(correction(true, &["search"])),
            "No results found.\nShowing results for: search"
        );
        assert_eq!(
            table(correction(false, &["a b", "a, c", "d"])),
            "No results found.\nDid you mean: a b\nOr: a, c\nOr: d"
        );
        assert_eq!(
            table(correction(true, &["a b", "d"])),
            "No results found.\nShowing results for: a b\nOr: d"
        );
        assert_eq!(table(correction(false, &[])), "No results found.");
    }

    /// Issue #1472: the JSON output is an object, as the HTTP gateway's
    /// and laurus-mcp's are: `{"results": [...]}` without a total, and with
    /// `"total_hits"` when the search asked for one.
    #[test]
    fn search_response_to_json_is_an_object_with_the_total_only_when_asked() {
        let results = vec![result_with_highlights("doc1", HashMap::new())];
        assert_eq!(
            search_response_to_json(&response(results.clone())),
            json!({ "results": search_results_to_json(&results) })
        );

        let with_total = |total_hits: TotalHits| {
            search_response_to_json(&SearchResponse {
                results: Vec::new(),
                total_hits: Some(total_hits),
                spell_correction: None,
                ..Default::default()
            })
        };
        assert_eq!(
            with_total(TotalHits::exact(12)),
            json!({"results": [], "total_hits": {"value": 12, "relation": "eq"}})
        );
        assert_eq!(
            with_total(TotalHits::at_least(1000)),
            json!({"results": [], "total_hits": {"value": 1000, "relation": "gte"}})
        );
    }

    /// Issue #1472: the line under a table says whether the total is exact.
    #[test]
    fn total_hits_line_says_whether_the_total_is_exact() {
        assert_eq!(total_hits_line(&TotalHits::exact(12)), "Total hits: 12");
        assert_eq!(
            total_hits_line(&TotalHits::at_least(1000)),
            "Total hits: at least 1000"
        );
    }

    /// Issue #1472: the table is followed by the total line when the search
    /// asked for a total, after "No results found." too, and by nothing
    /// otherwise.
    #[test]
    fn search_response_table_ends_with_the_total_asked_for() {
        let table = |results: Vec<SearchResult>, total_hits: Option<TotalHits>| {
            search_response_table(&SearchResponse {
                results,
                total_hits,
                spell_correction: None,
                ..Default::default()
            })
        };
        assert_eq!(
            table(Vec::new(), Some(TotalHits::exact(0))),
            "No results found.\nTotal hits: 0"
        );
        assert_eq!(table(Vec::new(), None), "No results found.");

        let counted = table(vec![grouped_result()], Some(TotalHits::at_least(10)));
        assert!(counted.ends_with("╯\nTotal hits: at least 10"), "{counted}");
        let uncounted = table(vec![grouped_result()], None);
        assert!(uncounted.ends_with('╯'), "{uncounted}");
        assert!(!uncounted.contains("Total hits"), "{uncounted}");
    }

    /// Suggestions for "serch engne search": two for "engne" and none for
    /// "search".
    fn suggestions() -> SuggestResponse {
        let word = |string: &str, score: f32, freq: u64| laurus::SuggestWord {
            string: string.to_string(),
            score,
            freq,
        };
        let token = |token: &str, start: usize, words| laurus::TermSuggestions {
            field: "body".to_string(),
            token: token.to_string(),
            start_offset: start,
            end_offset: start + token.len(),
            words,
        };
        SuggestResponse {
            tokens: vec![
                token("serch", 0, vec![word("search", 0.8, 2)]),
                token(
                    "engne",
                    6,
                    vec![word("engine", 0.8, 2), word("engin", 0.6, 1)],
                ),
                token("search", 12, Vec::new()),
            ],
        }
    }

    /// Issue #1945: the table has a row per suggestion, the token and its
    /// offsets on the token's first, and a row with `-` for a token without
    /// suggestions.
    #[test]
    fn suggest_response_table_lists_each_suggestion() {
        let expected = "\
╭────────┬───────┬─────┬────────┬────────┬──────╮
│ Token  │ Start │ End │ Word   │ Score  │ Freq │
├────────┼───────┼─────┼────────┼────────┼──────┤
│ serch  │ 0     │ 5   │ search │ 0.8000 │ 2    │
│ engne  │ 6     │ 11  │ engine │ 0.8000 │ 2    │
│        │       │     │ engin  │ 0.6000 │ 1    │
│ search │ 12    │ 18  │ -      │        │      │
╰────────┴───────┴─────┴────────┴────────┴──────╯";
        assert_eq!(suggest_response_table(&suggestions()), expected);
        assert_eq!(
            suggest_response_table(&SuggestResponse::default()),
            "No tokens."
        );
    }

    /// Issue #1945: the JSON is the HTTP gateway's, with an empty list for a
    /// token without suggestions.
    #[test]
    fn suggest_response_json_is_the_gateways() {
        let json = suggest_response_to_json(&suggestions());
        let tokens = json["tokens"].as_array().unwrap();
        let shape: Vec<(String, u64, u64, Vec<String>)> = tokens
            .iter()
            .map(|token| {
                (
                    token["token"].as_str().unwrap().to_string(),
                    token["start_offset"].as_u64().unwrap(),
                    token["end_offset"].as_u64().unwrap(),
                    token["suggestions"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|s| s["word"].as_str().unwrap().to_string())
                        .collect(),
                )
            })
            .collect();
        assert_eq!(
            shape,
            [
                ("serch".to_string(), 0, 5, vec!["search".to_string()]),
                (
                    "engne".to_string(),
                    6,
                    11,
                    vec!["engine".to_string(), "engin".to_string()]
                ),
                ("search".to_string(), 12, 18, Vec::new()),
            ]
        );
        assert_eq!(tokens[1]["suggestions"][1]["freq"], json!(1));
        assert_eq!(
            suggest_response_to_json(&SuggestResponse::default()),
            json!({"tokens": []})
        );
    }

    /// Two phrase suggestions, the first with a highlighted text when
    /// `highlighted`.
    fn phrase_suggestions(highlighted: bool) -> PhraseSuggestResponse {
        PhraseSuggestResponse {
            suggestions: vec![
                laurus::PhraseSuggestion {
                    text: "nobel prize".to_string(),
                    highlighted: highlighted.then(|| "<em>nobel</em> prize".to_string()),
                    score: 0.5,
                },
                laurus::PhraseSuggestion {
                    text: "noble prize".to_string(),
                    highlighted: highlighted.then(|| "noble prize".to_string()),
                    score: 0.25,
                },
            ],
        }
    }

    /// Issue #2004: the table lists each suggestion, best first, with the
    /// highlighted text only when the request asked for one, and its score
    /// in scientific notation: a text of many words scores far below 1e-6.
    #[test]
    fn phrase_suggest_response_table_lists_each_suggestion() {
        let expected = "\
╭─────────────┬───────────┬──────────────────────╮
│ Text        │ Score     │ Highlighted          │
├─────────────┼───────────┼──────────────────────┤
│ nobel prize │ 5.0000e-1 │ <em>nobel</em> prize │
│ noble prize │ 2.5000e-1 │ noble prize          │
╰─────────────┴───────────┴──────────────────────╯";
        assert_eq!(
            phrase_suggest_response_table(&phrase_suggestions(true)),
            expected
        );
        let expected = "\
╭─────────────┬───────────╮
│ Text        │ Score     │
├─────────────┼───────────┤
│ nobel prize │ 5.0000e-1 │
│ noble prize │ 2.5000e-1 │
╰─────────────┴───────────╯";
        assert_eq!(
            phrase_suggest_response_table(&phrase_suggestions(false)),
            expected
        );
        let tiny = PhraseSuggestResponse {
            suggestions: vec![laurus::PhraseSuggestion {
                text: "a b c d e f g h".to_string(),
                highlighted: None,
                score: 1.25e-7,
            }],
        };
        let table = phrase_suggest_response_table(&tiny);
        assert!(table.contains("│ 1.2500e-7 │"), "{table}");
        assert_eq!(
            phrase_suggest_response_table(&PhraseSuggestResponse::default()),
            "No suggestions."
        );
    }

    /// Issue #2004: the JSON is the HTTP gateway's.
    #[test]
    fn phrase_suggest_response_json_is_the_gateways() {
        assert_eq!(
            phrase_suggest_response_to_json(&phrase_suggestions(true)),
            json!({"suggestions": [
                {"text": "nobel prize", "score": 0.5, "highlighted": "<em>nobel</em> prize"},
                {"text": "noble prize", "score": 0.25, "highlighted": "noble prize"},
            ]})
        );
        assert_eq!(
            phrase_suggest_response_to_json(&phrase_suggestions(false)),
            json!({"suggestions": [
                {"text": "nobel prize", "score": 0.5},
                {"text": "noble prize", "score": 0.25},
            ]})
        );
    }
}
