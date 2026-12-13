//! CLI argument definitions for the laurus command-line tool.
//!
//! This module defines the top-level [`Cli`] struct and all subcommand
//! structures parsed by [`clap`]. Each subcommand maps to a specific
//! operation such as creating an index, querying documents, or starting
//! a gRPC server.

use std::path::PathBuf;

use clap::{Parser, Subcommand};
use laurus::{
    LaurusError, SpellCorrection, StringDistance, SuggestMode, SuggestWordComparator,
    TrackTotalHits,
};

use crate::output::OutputFormat;

/// Laurus - Unified search engine CLI
#[derive(Parser)]
#[command(name = "laurus", version, about)]
pub struct Cli {
    /// Path to the index directory.
    #[arg(long, env = "LAURUS_INDEX_DIR", default_value = "./laurus_index")]
    pub index_dir: PathBuf,

    /// Output format.
    #[arg(long, value_enum, default_value_t = OutputFormat::Table)]
    pub format: OutputFormat,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
    /// Create a resource.
    Create(CreateCommand),
    /// Get a resource.
    Get(GetCommand),
    /// Add a resource.
    Add(AddCommand),
    /// Put (upsert) a resource.
    Put(PutCommand),
    /// Delete a resource.
    Delete(DeleteCommand),
    /// Update a resource.
    Update(UpdateCommand),
    /// Commit pending changes.
    Commit,
    /// Train an auxiliary index structure (e.g. a shared PQ codebook).
    Train(TrainCommand),
    /// Execute a search query. Boxed: its options (a spell correction's
    /// among them) make it far larger than the other commands.
    Search(Box<SearchCommand>),
    /// Suggest spelling corrections for each word of a text.
    Suggest(SuggestCommand),
    /// Start an interactive REPL session.
    Repl,
    /// Start the gRPC server.
    Serve(ServeCommand),
    /// Start the MCP (Model Context Protocol) server on stdio.
    Mcp(McpCommand),
}

// --- Create ---

/// CLI arguments for the `create` subcommand.
///
/// Holds the target resource to create (e.g. an index or a schema file).
#[derive(Parser)]
pub struct CreateCommand {
    #[command(subcommand)]
    pub resource: CreateResource,
}

#[derive(Subcommand)]
pub enum CreateResource {
    /// Create a new index. If --schema is given, uses that TOML file;
    /// otherwise launches the interactive schema wizard. With
    /// --train-pq-codebook, shared PQ codebooks are trained as part of
    /// creation (Issue #920), removing the train-before-first-commit
    /// ordering hazard for fields that configure pq_codebook_path.
    Index {
        /// Path to an existing schema TOML file. When omitted, the
        /// interactive schema wizard is launched instead.
        #[arg(long)]
        schema: Option<PathBuf>,
        /// Path to a JSONL training file (the `put docs` / `add docs` shape;
        /// each field value a plain numeric array, e.g. `"embedding": [0.1,
        /// 0.2, ...]`). When given, every HNSW field that configures
        /// ProductQuantization + pq_codebook_path gets its shared codebook
        /// trained from this file immediately after creation, so the very
        /// first commit can already encode against it.
        #[arg(long)]
        train_pq_codebook: Option<PathBuf>,
    },
    /// Interactively generate a schema TOML file.
    Schema {
        /// Output file path for the generated schema TOML.
        #[arg(long, default_value = "schema.toml")]
        output: PathBuf,
    },
}

// --- Get ---

/// CLI arguments for the `get` subcommand.
///
/// Holds the target resource to retrieve (e.g. index stats or a document).
#[derive(Parser)]
pub struct GetCommand {
    #[command(subcommand)]
    pub resource: GetResource,
}

#[derive(Subcommand)]
pub enum GetResource {
    /// Show index statistics.
    Stats,
    /// Show the current schema.
    Schema,
    /// Get all documents (including chunks) by ID.
    Docs {
        /// External document ID.
        #[arg(long)]
        id: String,
    },
}

// --- Add ---

/// CLI arguments for the `add` subcommand.
///
/// Holds the target resource to add (e.g. a document).
#[derive(Parser)]
pub struct AddCommand {
    #[command(subcommand)]
    pub resource: AddResource,
}

#[derive(Subcommand)]
pub enum AddResource {
    /// Add a document to the index.
    Doc {
        /// External document ID.
        #[arg(long)]
        id: String,
        /// Document data as a JSON string, e.g. `{"fields": {"title": "Hello"}}`.
        #[arg(long)]
        data: String,
    },
    /// Bulk-add document chunks from a JSONL file (one entry per line).
    ///
    /// Each line is `{"id": "...", "fields": {...}}` — the same document
    /// JSON shape as `add doc --data`, with the external ID as a sibling
    /// top-level key. Unlike `put docs`, repeated ids accumulate as chunks.
    /// Commits automatically (per `--commit-every` and once at the end).
    Docs {
        /// Path to the JSONL file to ingest.
        #[arg(long)]
        file: std::path::PathBuf,
        /// Documents per engine batch call.
        #[arg(long, default_value_t = 1000)]
        batch_size: usize,
        /// Commit every N applied documents (0 = only the final commit).
        #[arg(long, default_value_t = 0)]
        commit_every: usize,
    },
    /// Dynamically add a new field to an existing index.
    Field {
        /// The name of the new field.
        #[arg(long)]
        name: String,
        /// Field configuration as a JSON string.
        ///
        /// Uses the same externally-tagged format as the schema TOML.
        /// Examples:
        ///   '{"Text": {"indexed": true, "stored": true}}'
        ///   '{"Hnsw": {"dimension": 384}}'
        ///   '{"Integer": {}}'
        #[arg(long)]
        field_option: String,
    },
}

// --- Put ---

/// CLI arguments for the `put` subcommand.
///
/// Holds the target resource to put (upsert).
#[derive(Parser)]
pub struct PutCommand {
    #[command(subcommand)]
    pub resource: PutResource,
}

#[derive(Subcommand)]
pub enum PutResource {
    /// Put (upsert) a document into the index.
    ///
    /// If a document with the same ID already exists, all its chunks are
    /// deleted before the new document is indexed.
    Doc {
        /// External document ID.
        #[arg(long)]
        id: String,
        /// Document data as a JSON string, e.g. `{"fields": {"title": "Hello"}}`.
        #[arg(long)]
        data: String,
    },
    /// Bulk-upsert documents from a JSONL file (one entry per line).
    ///
    /// Each line is `{"id": "...", "fields": {...}}` — the same document
    /// JSON shape as `put doc --data`, with the external ID as a sibling
    /// top-level key. Entries are applied in order (duplicate ids dedup,
    /// last wins) with one WAL fsync per batch. Commits automatically (per
    /// `--commit-every` and once at the end).
    Docs {
        /// Path to the JSONL file to ingest.
        #[arg(long)]
        file: std::path::PathBuf,
        /// Documents per engine batch call.
        #[arg(long, default_value_t = 1000)]
        batch_size: usize,
        /// Commit every N applied documents (0 = only the final commit).
        #[arg(long, default_value_t = 0)]
        commit_every: usize,
    },
}

// --- Delete ---

/// CLI arguments for the `delete` subcommand.
///
/// Holds the target resource to delete (e.g. a document by ID).
#[derive(Parser)]
pub struct DeleteCommand {
    #[command(subcommand)]
    pub resource: DeleteResource,
}

#[derive(Subcommand)]
pub enum DeleteResource {
    /// Delete all documents (including chunks) by ID.
    Docs {
        /// External document ID.
        #[arg(long)]
        id: String,
    },
    /// Remove a field from the index schema.
    Field {
        /// The name of the field to delete.
        #[arg(long)]
        name: String,
    },
}

// --- Update ---

/// CLI arguments for the `update` subcommand.
///
/// Holds the target resource to update (e.g. an existing field).
#[derive(Parser)]
pub struct UpdateCommand {
    #[command(subcommand)]
    pub resource: UpdateResource,
}

#[derive(Subcommand)]
pub enum UpdateResource {
    /// Change an existing field's type/options.
    ///
    /// Metadata-only changes (e.g. an HNSW field's `default_ef_search`)
    /// apply immediately. A change that requires rebuilding or discarding
    /// existing on-disk data (e.g. a text field's `analyzer`, or a vector
    /// field's `dimension`) is rejected unless `--reindex` is given.
    Field {
        /// The name of the field to update. Must already exist.
        #[arg(long)]
        name: String,
        /// The field's new configuration as a JSON string.
        ///
        /// Uses the same externally-tagged format as the schema TOML.
        /// Examples:
        ///   '{"Text": {"indexed": true, "stored": true, "analyzer": "english"}}'
        ///   '{"Hnsw": {"dimension": 384, "m": 32, "ef_construction": 400}}'
        #[arg(long)]
        field_option: String,
        /// Opt in to a change that requires rebuilding or discarding
        /// existing on-disk data. Ignored for a metadata-only change.
        #[arg(long, default_value_t = false)]
        reindex: bool,
        /// Classify the change and print the result without applying
        /// anything.
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },
}

// --- Train ---

/// CLI arguments for the `train` subcommand.
///
/// Holds the target structure to train (currently only a shared PQ
/// codebook, Issue #631).
#[derive(Parser)]
pub struct TrainCommand {
    #[command(subcommand)]
    pub resource: TrainResource,
}

#[derive(Subcommand)]
pub enum TrainResource {
    /// Train a shared PQ codebook for an HNSW vector field (Issue #631).
    ///
    /// Reads training vectors either from a JSONL file (--input, the same
    /// `{"id": "...", "fields": {...}}` shape as `put docs` / `add docs`;
    /// the field value must be a plain numeric array, e.g. `"embedding":
    /// [0.1, 0.2, ...]`) or from the vectors already committed to this
    /// index (--from-index, Issue #920), and persists the codebook into
    /// the index's vector storage.
    /// Subsequent commits encode segments against it instead of re-training
    /// k-means per segment — provided the schema's `pq_codebook_path` names
    /// the trained file (pass --update-schema to set it automatically).
    PqCodebook {
        /// The HNSW vector field to train for. Must be configured with
        /// ProductQuantization.
        #[arg(long)]
        field: String,
        /// Path to the JSONL training file. Exactly one of --input and
        /// --from-index must be given.
        #[arg(long)]
        input: Option<std::path::PathBuf>,
        /// Sample the vectors already committed to this index instead of
        /// reading a JSONL file (Issue #920). Exactly one of --input and
        /// --from-index must be given.
        #[arg(long, default_value_t = false)]
        from_index: bool,
        /// Use only the first N vectors (deterministic: file order for
        /// --input, ascending doc_id for --from-index; omit to use all).
        #[arg(long)]
        sample_size: Option<usize>,
        /// Storage-relative codebook file name (defaults to the field's
        /// configured pq_codebook_path, else "{field}.pqcb").
        #[arg(long)]
        output: Option<String>,
        /// Rewrite schema.toml so the field's pq_codebook_path names the
        /// trained file.
        #[arg(long, default_value_t = false)]
        update_schema: bool,
    },
}

// --- Mcp ---

/// CLI arguments for the `mcp` subcommand.
///
/// Configures the MCP stdio server and its connection to a running
/// laurus-server instance.
#[derive(Parser)]
pub struct McpCommand {
    /// gRPC endpoint of a running laurus-server to connect to at startup.
    ///
    /// If omitted, the server starts without a connection.  Use the `connect`
    /// MCP tool to connect later.
    #[arg(long, env = "LAURUS_ENDPOINT")]
    pub endpoint: Option<String>,
}

// --- Serve ---

/// CLI arguments for the `serve` subcommand.
///
/// Configures the gRPC server (and optional HTTP gateway) including
/// listen address, ports, and an optional TOML configuration file.
/// Values can be supplied via CLI flags or environment variables.
/// Use the `RUST_LOG` environment variable to control log verbosity.
#[derive(Parser)]
pub struct ServeCommand {
    /// Path to the configuration file (TOML). It does not set the index
    /// directory, which is the global `--index-dir` (Issue #1718).
    #[arg(short = 'c', long = "config", env = "LAURUS_CONFIG")]
    pub config: Option<PathBuf>,

    /// Listen address.
    #[arg(short = 'H', long = "host", env = "LAURUS_HOST")]
    pub host: Option<String>,

    /// Listen port.
    #[arg(short = 'p', long = "port", env = "LAURUS_PORT")]
    pub port: Option<u16>,

    /// HTTP Gateway port. If set, starts an HTTP gateway alongside the gRPC server.
    #[arg(long = "http-port", env = "LAURUS_HTTP_PORT")]
    pub http_port: Option<u16>,

    /// Largest `offset + limit` a search may request (default 10000). Larger
    /// searches are rejected with INVALID_ARGUMENT (HTTP 400).
    #[arg(long = "max-result-window", env = "LAURUS_MAX_RESULT_WINDOW")]
    pub max_result_window: Option<std::num::NonZeroUsize>,

    /// The time limit of one search or suggest call, in milliseconds
    /// (default 30000; 0 for none). A call past it stops and fails with
    /// DEADLINE_EXCEEDED (HTTP 504); a client's shorter grpc-timeout also
    /// stops it.
    #[arg(long = "search-timeout-ms", env = "LAURUS_SEARCH_TIMEOUT_MS")]
    pub search_timeout_ms: Option<u64>,
}

// --- Search ---

/// CLI arguments for the `search` subcommand.
///
/// Accepts a query string written in the Laurus query DSL along with
/// pagination parameters (`limit` and `offset`).
#[derive(Parser)]
#[command(group(
    clap::ArgGroup::new("rescore_query")
        .args(["rescore_text", "rescore_vectors"])
        .multiple(false)
))]
pub struct SearchCommand {
    /// Search query string (Laurus query DSL).
    pub query: String,

    /// Maximum number of results.
    #[arg(long, default_value_t = 10)]
    pub limit: usize,

    /// Number of results to skip.
    #[arg(long, default_value_t = 0)]
    pub offset: usize,

    /// Stored text field to highlight (Issue #1134). Repeat to request
    /// highlights on multiple fields, e.g. `--highlight title --highlight
    /// body`. Highlighting follows this query's lexical clause — a
    /// vector-only query produces no highlights. Uses the default
    /// `HighlightConfig` (tag `mark`, up to 5 fragments); there is no flag
    /// for the other `HighlightConfig` knobs.
    #[arg(long = "highlight", value_name = "FIELD")]
    pub highlight: Vec<String>,

    /// MultiVector field whose token vectors rescore the top results with
    /// late interaction (ColBERT MaxSim) (Issue #1351). Takes the query
    /// from `--rescore-text` or `--rescore-vectors`.
    #[arg(long, value_name = "FIELD", requires = "rescore_query")]
    pub rescore_field: Option<String>,

    /// Rescore query text, embedded by the field's token-level embedder
    /// (e.g. a `candle_colbert` one).
    #[arg(long, value_name = "TEXT", requires = "rescore_field")]
    pub rescore_text: Option<String>,

    /// Rescore query token vectors as JSON, e.g. `[[0.1, 0.2], [0.3, 0.4]]`.
    #[arg(long, value_name = "JSON", requires = "rescore_field")]
    pub rescore_vectors: Option<String>,

    /// How many top results to rescore (default 100, at most 10,000).
    #[arg(long, value_name = "N", requires = "rescore_field")]
    pub rescore_window: Option<usize>,

    /// Group the results by this field's value (Issue #1297): `_id` shows
    /// each document once, by its best chunk; any other field must be a
    /// single-valued, stored Text, Integer, Float, Boolean or DateTime
    /// field. `--limit` and `--offset` then count groups.
    #[arg(long, value_name = "FIELD")]
    pub group_by: Option<String>,

    /// How many hits each group keeps, the shown result included (default
    /// 1, at most 100).
    #[arg(long, value_name = "N", requires = "group_by")]
    pub group_size: Option<usize>,

    /// Count the matching documents and show the count (Issue #1472), with
    /// the values of the HTTP gateway's `track_total_hits`: an integer N
    /// counts exactly up to N matches ("at least N" from N on), `true`
    /// counts every match, and `false`, as without the flag, counts
    /// nothing. A vector or hybrid search's total is a lower bound, and a
    /// grouped search counts documents, not groups.
    #[arg(long, value_name = "N|true|false", value_parser = parse_track_total_hits)]
    pub track_total_hits: Option<TrackTotalHits>,

    /// Correct the spelling of the query when the search finds few
    /// documents (Issue #1960). Alone, with the defaults; with
    /// `=JSON`, the HTTP gateway's `spell_correction` object, e.g.
    /// `--spell-correction='{"replace_below": 1}'`. When the total is
    /// below `suggest_below` (default 10), each word of the query gets
    /// suggestions, and a corrected query that finds documents is shown as
    /// "Did you mean"; below `replace_below` (default 0, never), its
    /// results are shown instead. `max_collation_tries` and
    /// `max_collations` (default 1 each) try and show more of them, each on
    /// its own line (Issue #1991). `break_words` and `combine_words`
    /// (default false) also split a word into two and join two adjacent
    /// words into one (Issue #1998).
    #[arg(
        long,
        value_name = "JSON",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "{}",
        value_parser = parse_spell_correction
    )]
    pub spell_correction: Option<SpellCorrection>,
}

/// Parse `--spell-correction` (Issue #1960) as the HTTP gateway reads
/// `spell_correction`: a JSON object with its keys, `{}` for the defaults.
///
/// # Errors
///
/// Returns a message for clap when `value` is not JSON, or the gateway's
/// message for an object it refuses: one that is not an object, or has a
/// key or value it does not take. The engine checks the settings.
fn parse_spell_correction(value: &str) -> Result<SpellCorrection, String> {
    use laurus_server::convert::spell_correction;

    let json: serde_json::Value =
        serde_json::from_str(value).map_err(|error| format!("not JSON: {error}"))?;
    let params = spell_correction::params_from_json(&json)?;
    spell_correction::from_proto(&params).map_err(|status| status.message().to_string())
}

/// Parse `--track-total-hits` (Issue #1472) as the HTTP gateway reads
/// `track_total_hits`: an integer is [`TrackTotalHits::UpTo`] (the engine
/// rejects 0), `true` is [`TrackTotalHits::Exact`], and `false` counts
/// nothing.
///
/// # Errors
///
/// Returns a message for clap when `value` is none of those.
fn parse_track_total_hits(value: &str) -> Result<TrackTotalHits, String> {
    match value {
        "true" => Ok(TrackTotalHits::Exact),
        "false" => Ok(TrackTotalHits::Disabled),
        _ => value
            .parse::<u64>()
            .map(TrackTotalHits::UpTo)
            .map_err(|_| format!("expected an integer from 0 to {}, true or false", u64::MAX)),
    }
}

// --- Suggest ---

/// CLI arguments for the `suggest` subcommand (Issue #1945).
///
/// Suggests spelling corrections for each word of a text from the terms of
/// an indexed Text field, as `laurus::Engine::suggest` does. Each setting
/// has the name of a `laurus::SuggestRequest` field, and one left out keeps
/// that field's default.
#[derive(Parser)]
pub struct SuggestCommand {
    /// The text to correct. Each token the field's analyzer gives gets its
    /// suggestions.
    pub text: String,

    /// The indexed Text field whose analyzer analyzes the text and whose
    /// terms are suggested.
    #[arg(long, value_name = "FIELD")]
    pub field: String,

    /// The most suggestions per token, 1 or more (default 5).
    #[arg(long, value_name = "N")]
    pub num_sug: Option<u32>,

    /// When a token gets suggestions: `when_not_in_index` (the default;
    /// only a token no document holds), `more_popular` (only words more
    /// documents hold than hold the token) or `always`.
    #[arg(long, value_name = "MODE", value_parser = parse_suggest_mode)]
    pub suggest_mode: Option<SuggestMode>,

    /// The most edits between a suggestion and the token, 1 or 2 (default
    /// 2).
    #[arg(long, value_name = "N")]
    pub max_edits: Option<u32>,

    /// How many leading code points a suggestion shares with the token
    /// (default 1).
    #[arg(long, value_name = "N")]
    pub min_prefix: Option<u32>,

    /// How many candidates are kept for each suggestion asked for, 1 or
    /// more (default 5).
    #[arg(long, value_name = "N")]
    pub max_inspections: Option<u32>,

    /// The least score of a suggestion, by `--string-distance`
    /// (`1 - edits / length` by default; default 0.5).
    #[arg(long, value_name = "SCORE")]
    pub accuracy: Option<f32>,

    /// How many documents a suggestion must be in: from 1 up, a whole
    /// number it must be in more than; below 1, a fraction of the
    /// documents (default 0).
    #[arg(long, value_name = "N")]
    pub threshold_frequency: Option<f32>,

    /// The shortest token, in code points, that gets suggestions (default
    /// 4).
    #[arg(long, value_name = "N")]
    pub min_query_length: Option<u32>,

    /// The longest token, in code points, that gets suggestions, at least
    /// `--min-query-length` (no limit by default).
    #[arg(long, value_name = "N")]
    pub max_query_length: Option<u32>,

    /// The most documents that can hold a token that gets suggestions: from
    /// 1 up, a whole number; below 1, a fraction of the documents (default
    /// 0.01).
    #[arg(long, value_name = "N")]
    pub max_query_frequency: Option<f32>,

    /// The order of the suggestions: `noisy_channel` (the default; by
    /// `ln(freq + 1) + edits × ln 0.003`, Issue #1944), `score` (by score,
    /// then document frequency, Lucene's default) or `frequency` (by
    /// document frequency, then score).
    #[arg(long, value_name = "ORDER", value_parser = parse_comparator)]
    pub comparator: Option<SuggestWordComparator>,

    /// The string distance that scores the candidates (Issue #1994):
    /// `internal` (the default; `1 − edits ÷ the shorter length`),
    /// `damerau_levenshtein` (the same values), `levenshtein`
    /// (`1 − edits ÷ the longer length`, a swap two edits), `jaro_winkler`
    /// or `ngram`, as Elasticsearch's term suggester's `string_distance`.
    #[arg(long, value_name = "NAME", value_parser = parse_string_distance)]
    pub string_distance: Option<StringDistance>,
}

/// Parse `--suggest-mode` with [`SuggestMode`]'s `FromStr`, as the HTTP
/// gateway reads `suggest_mode`: its snake-case name, in any ASCII case.
///
/// # Errors
///
/// Returns a message for clap, listing the names, for any other value.
fn parse_suggest_mode(value: &str) -> Result<SuggestMode, String> {
    value.parse().map_err(reason)
}

/// Parse `--comparator` with [`SuggestWordComparator`]'s `FromStr`, as the
/// HTTP gateway reads `comparator`.
///
/// # Errors
///
/// Returns a message for clap, listing the names, for any other value.
fn parse_comparator(value: &str) -> Result<SuggestWordComparator, String> {
    value.parse().map_err(reason)
}

/// Parse `--string-distance` with [`StringDistance`]'s `FromStr`, as the
/// HTTP gateway reads `string_distance` (Issue #1994).
///
/// # Errors
///
/// Returns a message for clap, listing the names, for any other value.
fn parse_string_distance(value: &str) -> Result<StringDistance, String> {
    value.parse().map_err(reason)
}

/// The reason an invalid-argument error gives, without its prefix.
fn reason(error: LaurusError) -> String {
    match error {
        LaurusError::InvalidArgument(reason) => reason,
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use laurus::TrackTotalHits;

    use laurus::{StringDistance, SuggestMode, SuggestWordComparator};

    use super::{Cli, Command, SearchCommand, SuggestCommand};
    use laurus::SpellCorrection;

    fn serve_max_result_window(args: &[&str]) -> Result<Option<usize>, clap::Error> {
        let cli = Cli::try_parse_from(["laurus", "serve"].iter().chain(args))?;
        match cli.command {
            Command::Serve(serve) => Ok(serve.max_result_window.map(|n| n.get())),
            _ => unreachable!("parsed a serve command"),
        }
    }

    /// Issue #1367: `serve --max-result-window` overrides the config value
    /// and must be at least 1.
    #[test]
    fn serve_parses_max_result_window() {
        assert_eq!(serve_max_result_window(&[]).unwrap(), None);
        assert_eq!(
            serve_max_result_window(&["--max-result-window", "50000"]).unwrap(),
            Some(50_000)
        );
        assert!(serve_max_result_window(&["--max-result-window", "0"]).is_err());
    }

    /// Issue #1965: `serve --search-timeout-ms` overrides the config value;
    /// `0` is accepted (no limit).
    #[test]
    fn serve_parses_search_timeout_ms() {
        let parse = |args: &[&str]| -> Option<u64> {
            let cli = Cli::try_parse_from(["laurus", "serve"].iter().chain(args)).unwrap();
            match cli.command {
                Command::Serve(serve) => serve.search_timeout_ms,
                _ => unreachable!("parsed a serve command"),
            }
        };
        assert_eq!(parse(&[]), None);
        assert_eq!(parse(&["--search-timeout-ms", "250"]), Some(250));
        assert_eq!(parse(&["--search-timeout-ms", "0"]), Some(0));
        // Read from the environment too.
        let command = <Cli as clap::CommandFactory>::command();
        let serve = command.find_subcommand("serve").unwrap();
        let arg = serve
            .get_arguments()
            .find(|arg| arg.get_long() == Some("search-timeout-ms"))
            .unwrap();
        assert_eq!(
            arg.get_env().and_then(|name| name.to_str()),
            Some("LAURUS_SEARCH_TIMEOUT_MS")
        );
    }

    fn search_group_by(args: &[&str]) -> Result<(Option<String>, Option<usize>), clap::Error> {
        let cli = Cli::try_parse_from(["laurus", "search", "title:rust"].iter().chain(args))?;
        match cli.command {
            Command::Search(search) => Ok((search.group_by, search.group_size)),
            _ => unreachable!("parsed a search command"),
        }
    }

    /// Issue #1297: `search --group-by` takes a field, and `--group-size`
    /// needs it.
    #[test]
    fn search_parses_group_by() {
        assert_eq!(search_group_by(&[]).unwrap(), (None, None));
        assert_eq!(
            search_group_by(&["--group-by", "_id"]).unwrap(),
            (Some("_id".to_string()), None)
        );
        assert_eq!(
            search_group_by(&["--group-by", "parent", "--group-size", "3"]).unwrap(),
            (Some("parent".to_string()), Some(3))
        );
        assert!(search_group_by(&["--group-size", "3"]).is_err());
    }

    fn search_track_total_hits(args: &[&str]) -> Result<Option<TrackTotalHits>, clap::Error> {
        let cli = Cli::try_parse_from(["laurus", "search", "title:rust"].iter().chain(args))?;
        match cli.command {
            Command::Search(search) => Ok(search.track_total_hits),
            _ => unreachable!("parsed a search command"),
        }
    }

    /// Issue #1472: `search --track-total-hits` takes the HTTP gateway's
    /// values, an integer, `true` or `false`, and nothing else.
    #[test]
    fn search_parses_track_total_hits() {
        // `=` keeps clap from reading `-1` as a flag.
        let parse = |value: &str| {
            search_track_total_hits(&[format!("--track-total-hits={value}").as_str()])
        };
        assert_eq!(search_track_total_hits(&[]).unwrap(), None);
        assert_eq!(parse("1000").unwrap(), Some(TrackTotalHits::UpTo(1000)));
        assert_eq!(parse("true").unwrap(), Some(TrackTotalHits::Exact));
        assert_eq!(parse("false").unwrap(), Some(TrackTotalHits::Disabled));
        for wrong in ["-1", "1.5", "yes", ""] {
            let error = parse(wrong).expect_err(wrong).to_string();
            assert!(
                error.contains("expected an integer from 0 to"),
                "{wrong}: {error}"
            );
        }
    }

    fn search_args(args: &[&str]) -> Result<SearchCommand, clap::Error> {
        let cli = Cli::try_parse_from(["laurus", "search"].iter().chain(args))?;
        match cli.command {
            Command::Search(search) => Ok(*search),
            _ => unreachable!("parsed a search command"),
        }
    }

    /// Issue #1960: `search --spell-correction` alone asks for the
    /// defaults, and `=JSON` takes the HTTP gateway's object. Without `=`,
    /// the next argument is not its value, so a query after it stays the
    /// query.
    #[test]
    fn search_parses_spell_correction() {
        let correction = |args: &[&str]| search_args(args).map(|search| search.spell_correction);
        assert_eq!(correction(&["title:rust"]).unwrap(), None);
        assert_eq!(
            correction(&["title:rust", "--spell-correction"]).unwrap(),
            Some(SpellCorrection::new())
        );
        assert_eq!(
            correction(&[
                "title:rust",
                r#"--spell-correction={"replace_below": 1, "suggest_mode": "always"}"#
            ])
            .unwrap(),
            Some(
                SpellCorrection::new()
                    .replace_below(1)
                    .suggest_mode(SuggestMode::Always)
            )
        );
        // Issue #1991: the settings of several collations.
        assert_eq!(
            correction(&[
                "title:rust",
                r#"--spell-correction={"max_collation_tries": 4, "max_collations": 2}"#
            ])
            .unwrap(),
            Some(
                SpellCorrection::new()
                    .max_collation_tries(4)
                    .max_collations(2)
            )
        );
        // Issue #1994: the string distance, by its name.
        assert_eq!(
            correction(&[
                "title:rust",
                r#"--spell-correction={"string_distance": "levenshtein"}"#
            ])
            .unwrap(),
            Some(SpellCorrection::new().string_distance(StringDistance::Levenshtein))
        );
        // Issue #1998: the switches of word breaks.
        assert_eq!(
            correction(&[
                "title:rust",
                r#"--spell-correction={"break_words": true, "combine_words": true}"#
            ])
            .unwrap(),
            Some(SpellCorrection::new().break_words(true).combine_words(true))
        );
        let search = search_args(&["--spell-correction", "title:rsut"]).unwrap();
        assert_eq!(search.query, "title:rsut");
        assert_eq!(search.spell_correction, Some(SpellCorrection::new()));

        for (value, part) in [
            ("{", "not JSON"),
            ("[]", "spell_correction must be an object"),
            (
                r#"{"text": "x"}"#,
                "unknown key \"text\" in spell_correction",
            ),
            (r#"{"num_sug": "1"}"#, "spell_correction.num_sug"),
        ] {
            let flag = format!("--spell-correction={value}");
            let error = correction(&["title:rust", flag.as_str()])
                .expect_err(value)
                .to_string();
            assert!(error.contains(part), "{value}: {error}");
        }
    }

    fn suggest(args: &[&str]) -> Result<SuggestCommand, clap::Error> {
        let cli = Cli::try_parse_from(["laurus", "suggest"].iter().chain(args))?;
        match cli.command {
            Command::Suggest(suggest) => Ok(suggest),
            _ => unreachable!("parsed a suggest command"),
        }
    }

    /// Issue #1945: `suggest` takes the text and `--field`, and leaves every
    /// setting unset unless its flag is given.
    #[test]
    fn suggest_needs_a_text_and_a_field() {
        let cmd = suggest(&["serch engne", "--field", "title"]).unwrap();
        assert_eq!(
            (cmd.text.as_str(), cmd.field.as_str()),
            ("serch engne", "title")
        );
        assert_eq!(cmd.num_sug, None);
        assert_eq!(cmd.suggest_mode, None);
        assert_eq!(cmd.max_edits, None);
        assert_eq!(cmd.min_prefix, None);
        assert_eq!(cmd.max_inspections, None);
        assert_eq!(cmd.accuracy, None);
        assert_eq!(cmd.threshold_frequency, None);
        assert_eq!(cmd.min_query_length, None);
        assert_eq!(cmd.max_query_length, None);
        assert_eq!(cmd.max_query_frequency, None);
        assert_eq!(cmd.comparator, None);

        assert!(suggest(&["serch"]).is_err());
        assert!(suggest(&["--field", "title"]).is_err());
        // The counts fit `u32`, as over the server.
        let error = suggest(&["t", "--field", "f", "--num-sug", "4294967296"])
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("--num-sug"), "{error}");
    }

    /// Issue #1945: each flag is read into its setting.
    #[test]
    fn suggest_reads_each_flag() {
        let cmd = suggest(&[
            "serch",
            "--field",
            "title",
            "--num-sug",
            "3",
            "--suggest-mode",
            "more_popular",
            "--max-edits",
            "1",
            "--min-prefix",
            "2",
            "--max-inspections",
            "7",
            "--accuracy",
            "0.25",
            "--threshold-frequency",
            "2",
            "--min-query-length",
            "3",
            "--max-query-length",
            "9",
            "--max-query-frequency",
            "0.5",
            "--comparator",
            "frequency",
            "--string-distance",
            "jaro_winkler",
        ])
        .unwrap();
        assert_eq!(cmd.num_sug, Some(3));
        assert_eq!(cmd.suggest_mode, Some(SuggestMode::MorePopular));
        assert_eq!(cmd.max_edits, Some(1));
        assert_eq!(cmd.min_prefix, Some(2));
        assert_eq!(cmd.max_inspections, Some(7));
        assert_eq!(cmd.accuracy, Some(0.25));
        assert_eq!(cmd.threshold_frequency, Some(2.0));
        assert_eq!(cmd.min_query_length, Some(3));
        assert_eq!(cmd.max_query_length, Some(9));
        assert_eq!(cmd.max_query_frequency, Some(0.5));
        assert_eq!(cmd.comparator, Some(SuggestWordComparator::Frequency));
        assert_eq!(cmd.string_distance, Some(StringDistance::JaroWinkler));
    }

    /// Issue #1945: the mode and comparator are read by the names the HTTP
    /// gateway reads, in any ASCII case; another name is refused, listing
    /// the names.
    #[test]
    fn suggest_reads_the_mode_and_comparator_names() {
        for mode in SuggestMode::ALL {
            for name in [mode.as_str().to_string(), mode.as_str().to_uppercase()] {
                let cmd = suggest(&["t", "--field", "f", "--suggest-mode", &name]).unwrap();
                assert_eq!(cmd.suggest_mode, Some(mode), "{name}");
            }
        }
        for comparator in SuggestWordComparator::ALL {
            let cmd = suggest(&["t", "--field", "f", "--comparator", comparator.as_str()]).unwrap();
            assert_eq!(cmd.comparator, Some(comparator));
        }

        let error = suggest(&["t", "--field", "f", "--suggest-mode", "missing"])
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains(
                "unknown suggest mode \"missing\", expected one of: when_not_in_index, \
                 more_popular, always"
            ),
            "{error}"
        );
        let error = suggest(&["t", "--field", "f", "--comparator", "sort"])
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains(
                "unknown comparator \"sort\", expected one of: noisy_channel, score, frequency"
            ),
            "{error}"
        );
    }

    /// Issue #1994: `--string-distance` is read by the names the HTTP
    /// gateway reads, in any ASCII case; another name is refused, listing
    /// the names.
    #[test]
    fn suggest_reads_the_string_distance_names() {
        let cmd = suggest(&["t", "--field", "f"]).unwrap();
        assert_eq!(cmd.string_distance, None);
        for distance in StringDistance::ALL {
            for name in [
                distance.as_str().to_string(),
                distance.as_str().to_uppercase(),
            ] {
                let cmd = suggest(&["t", "--field", "f", "--string-distance", &name]).unwrap();
                assert_eq!(cmd.string_distance, Some(distance), "{name}");
            }
        }
        let error = suggest(&["t", "--field", "f", "--string-distance", "hamming"])
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains(
                "unknown string distance \"hamming\", expected one of: internal, \
                 damerau_levenshtein, levenshtein, jaro_winkler, ngram"
            ),
            "{error}"
        );
    }
}
