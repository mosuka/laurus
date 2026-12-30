# Configuration

The laurus-server can be configured through CLI arguments, environment variables, and a TOML configuration file.

## Configuration Priority

Server and index settings are resolved in the following order (highest priority first):

```text
CLI arguments > Environment variables > Config file > Defaults
```

The index directory is not part of this order: as for every `laurus` command, only the global `--index-dir` option or the `LAURUS_INDEX_DIR` environment variable sets it (default `./laurus_index`), and the config file has no key for it (Issue #1718).

Log verbosity is controlled exclusively by the `RUST_LOG` environment variable (default: `info`).

For example:

```bash
# CLI argument wins over environment variable and config file
LAURUS_PORT=4567 laurus serve --config config.toml --port 1234
# -> Listens on port 1234

# Environment variable wins over config file
LAURUS_PORT=4567 laurus serve --config config.toml
# -> Listens on port 4567

# Config file value is used when no CLI argument or env var is set
laurus serve --config config.toml
# -> Uses port from config.toml (or default 50051 if not set)
```

## TOML Configuration File

### Format

```toml
[server]
host = "0.0.0.0"
port = 50051
http_port = 8080  # Optional: enables HTTP Gateway
max_result_window = 10000  # Optional; largest offset + limit per search
search_timeout_ms = 30000  # Optional; time limit of a search or suggest call, 0 for none

[index.wal]
sync_policy = "group"          # "per_record" (default) | "group"
group_max_records = 1024       # optional; default 1024
group_max_bytes = 1048576      # optional; default 1 MiB
group_max_interval_ms = 1000   # optional; no timer when unset, 0 syncs every append (native only)

[index.commit]
policy = "every_docs"          # "manual" (default) | "every_docs" | "interval"
every_docs = 1000              # optional; commit every N docs (0/unset disables)
interval_ms = 1000             # "interval" only; commit at least every N ms (0/unset disables, native only)

[index.query_limits]
max_clause_count = 1024        # optional; default 1024
max_nested_depth = 30          # optional; default 30
max_suggest_tokens = 1000      # optional; default 1000
max_collation_tries = 100      # optional; default 100

[index.query_cache]
max_cache_memory = 536870912         # optional; bytes, default 512 MiB, 0 for no cache
max_filter_cache_memory = 134217728  # optional; bytes, default 128 MiB, 0 for no cache
```

Log verbosity is controlled by the `RUST_LOG` environment variable (default: `info`), not through the config file.

### Unknown Keys

Every table accepts only the keys the [Field Reference](#field-reference) lists for it, and the file has no other tables. Any other key, such as a misspelled `prot` under `[server]` or a `port` written outside `[server]`, is not left at its default: the server does not start, and the error names the file and the key (Issue #1708). For example, with `prot = 50051` under `[server]`:

```text
$ laurus serve --config config.toml
Error: Failed to parse config file: config.toml

Caused by:
    TOML parse error at line 3, column 1
      |
    3 | prot = 50051
      | ^^^^
    unknown field `prot`, expected one of `host`, `port`, `http_port`, `max_result_window`, `search_timeout_ms`
```

### Field Reference

#### `[server]` Section

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `host` | String | `"0.0.0.0"` | Listen address for the gRPC server |
| `port` | Integer | `50051` | Listen port for the gRPC server |
| `http_port` | Integer | -- | HTTP Gateway port. When set, the HTTP/JSON gateway starts alongside gRPC. |
| `max_result_window` | Integer | `10000` | Largest `offset + limit` a search may request (the default `limit` of 10 counts when `limit` is unset). Larger searches (gRPC, HTTP and MCP) are rejected with `INVALID_ARGUMENT` / HTTP 400. Must be at least 1. Like Elasticsearch's `index.max_result_window` (Issue #1367). |
| `search_timeout_ms` | Integer | `30000` | Time limit, in milliseconds, of one `Search`, `SearchStream`, `SearchBatch`, `Suggest` or `SuggestPhrase` call (and of the HTTP and MCP calls over them), from when the server starts it. A call past it stops its work, frees the index and fails with `DEADLINE_EXCEEDED` / HTTP 504, naming this setting. A client's shorter deadline (gRPC `grpc-timeout`) also stops it. A search that allows partial results (`allow_partial_results`) stops at 90% of it and returns what it collected (Issue #1980). `0` sets no limit (Issue #1965). |

#### `[index]` Section

The `[index]` table only holds the `[index.wal]`, `[index.commit]`, `[index.query_limits]` and `[index.query_cache]` tables below. It does not set the index directory, which comes from `--index-dir` or `LAURUS_INDEX_DIR` (see [CLI Arguments](#cli-arguments)): a `data_dir` key is an error, and the server does not start (Issue #1718). Before, the key was accepted and ignored, and the server used `./laurus_index`, the default of `--index-dir`. For example, with `data_dir = "/var/lib/laurus/data"` under `[index]`:

```text
$ laurus serve --config config.toml
Error: Failed to parse config file: config.toml

Caused by:
    TOML parse error at line 2, column 12
      |
    2 | data_dir = "/var/lib/laurus/data"
      |            ^^^^^^^^^^^^^^^^^^^^^^
    the index directory is not read from the config file: `laurus serve` takes it from `--index-dir` or `LAURUS_INDEX_DIR` (default `./laurus_index`)
```

#### `[index.wal]` Section

Controls the Write-Ahead Log (WAL) durability policy. When the whole section is
omitted, the WAL uses **per-record** fsync (every write is durable before it
returns). The policy applies to both an index opened at boot and any index
created later through `CreateIndex`. See
[Persistence & WAL → WAL Durability Policy](../laurus/persistence.md#wal-durability-policy)
for the durability trade-off.

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `sync_policy` | String | `"per_record"` | Durability policy: `"per_record"` (fsync every write) or `"group"` (batch fsyncs) |
| `group_max_records` | Integer | `1024` | Group commit only. Flush once this many records accumulate since the last sync |
| `group_max_bytes` | Integer | `1048576` | Group commit only. Flush once this many bytes accumulate since the last sync (default 1 MiB) |
| `group_max_interval_ms` | Integer | -- | Group commit only. Periodic background flush interval in milliseconds. No timer runs when unset. `0` runs no timer either, but syncs every append, like `group_max_records = 0`. **Native targets only** — a non-zero interval is ignored on `wasm32` |

Under `sync_policy = "group"`, the WAL flushes when **either** `group_max_records`
records **or** `group_max_bytes` bytes have accumulated since the last sync
(whichever comes first), and unconditionally on commit. A crash can lose up to
the last unsynced batch (comparable to SQLite `synchronous = NORMAL`); a torn
trailing record is dropped on recovery, so the recovered log is gap-free.

#### `[index.commit]` Section

Controls the auto-commit policy. When the whole section is omitted, the engine
is **manual** — it commits only when the server materializes an index (there is
no automatic commit during ingestion). The policy applies to both an index
opened at boot and any index created later through `CreateIndex`. See
[Persistence & WAL → Auto-commit Policy](../laurus/persistence.md#auto-commit-policy)
for the semantics. `"interval"` is the time-based counterpart of `"every_docs"`
and is **native only** — under WebAssembly it is a no-op because there are no
background threads.

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `policy` | String | `"manual"` | Auto-commit policy: `"manual"` (caller-driven commits), `"every_docs"` (commit every `every_docs` applied documents), or `"interval"` (commit at least every `interval_ms` milliseconds) |
| `every_docs` | Integer | -- | `every_docs` policy only. Commit after this many applied documents. Unset (or `0`) disables auto-commit, equivalent to `"manual"` |
| `interval_ms` | Integer | -- | `interval` policy only. Auto-commit at least this often (milliseconds) via a background timer, so a trailing partial batch commits even while ingestion is idle — the time-based counterpart of `every_docs`. Unset (or `0`) disables auto-commit, equivalent to `"manual"`. **Native targets only** — treated as a no-op on `wasm32` (no background threads) |

`CommitPolicy` is orthogonal to `[index.wal]`: the WAL section governs *when
appends are fsync'd*, while this section governs *when the stores materialize*.
An auto-commit works under any WAL policy because a commit always begins with a
WAL flush.

#### `[index.query_limits]` Section

Limits on the shape of one search or suggest request (Issue #1965). The engine
checks them before any work starts, and a request past one gets
`INVALID_ARGUMENT` over gRPC and MCP and HTTP 400, with a message that names the
limit, such as `the query has 1500 clauses, more than max_clause_count (1024)`.
A key left unset keeps its default, the same as the engine's
[`QueryLimits`](../laurus/engine.md#query-limits) for the CLI and the
bindings. Every key must be at least 1. The limits apply to both an index
opened at boot and any index created later through `CreateIndex`.

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `max_clause_count` | Integer | `1024` | The clauses a search may have: those of its lexical query, as built (a word expanded over two default fields counts twice, and a fuzzy, wildcard or prefix term once), and each vector clause or query vector, counted before anything is embedded. Like Lucene's `IndexSearcher.maxClauseCount` and Solr's `maxBooleanClauses` |
| `max_nested_depth` | Integer | `30` | How deep a query's compound queries may nest, as built: a group is a level, and so is a word expanded over several default fields or a `^=` clause. The groups of the query string are also counted before it is parsed, a `(` in a phrase or a range bound aside (a geo shape's own parentheses may add 2 more). At most `256`, how deep the parser can safely recurse; a larger value is an error. Like Elasticsearch's `indices.query.bool.max_nested_depth` |
| `max_suggest_tokens` | Integer | `1000` | The tokens a suggest request's text may analyze to, and the words of a phrase suggest request's text (`SuggestPhrase`, the shingles not counted). The ceiling of Elasticsearch's phrase suggester `token_limit` |
| `max_collation_tries` | Integer | `100` | The collations a search's spell correction may ask to try, each of which can be a search of its own. Solr and Elasticsearch set no such limit |

A fuzzy term also takes at most 2 edits (`term~3` is refused), as in Lucene,
Elasticsearch and Solr; this is not a setting.

#### `[index.query_cache]` Section

Limits of the memory that the caches of searches take, in bytes (Issue #2105).
Searches keep what they read and compute, so that later searches need not do it
again. Each limit covers the whole index, however many segments it has. A key
left unset keeps its default, the same as the engine's
[`QueryCacheLimits`](../laurus/engine.md#query-cache-limits). `0` turns the
caches off: searches find the same documents, but read and compute everything
each time. The limits apply to both an index opened at boot and any index
created later through `CreateIndex`.

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `max_cache_memory` | Integer | `536870912` | Memory that the posting lists and the statistics of the terms searched may take (512 MiB). See [Posting Cache](../concepts/search/lexical_search.md#posting-cache) for when to raise it |
| `max_filter_cache_memory` | Integer | `134217728` | Memory that the documents filters match may take (128 MiB). See [Filter Result Cache](../concepts/search/lexical_search.md#filter-result-cache) for how many filters fit |

No memory is reserved up front, but a server that runs many different searches
fills the caches over time. Leave room for both limits, on top of what the
server takes otherwise, when you size a container.

## Environment Variables

| Variable | Maps To | Description |
| :--- | :--- | :--- |
| `LAURUS_HOST` | `server.host` | Listen address |
| `LAURUS_PORT` | `server.port` | gRPC listen port |
| `LAURUS_HTTP_PORT` | `server.http_port` | HTTP Gateway port |
| `LAURUS_MAX_RESULT_WINDOW` | `server.max_result_window` | Largest `offset + limit` per search |
| `LAURUS_SEARCH_TIMEOUT_MS` | `server.search_timeout_ms` | Time limit of a search or suggest call, in milliseconds (`0` for none) |
| `LAURUS_MAX_CACHE_MEMORY` | `index.query_cache.max_cache_memory` | Memory for the posting lists and the statistics of terms, in bytes (`0` for no cache) |
| `LAURUS_MAX_FILTER_CACHE_MEMORY` | `index.query_cache.max_filter_cache_memory` | Memory for the documents that filters match, in bytes (`0` for no cache) |
| `LAURUS_INDEX_DIR` | `--index-dir` (global option) | Index data directory |
| `RUST_LOG` | -- | Log filter directive (e.g. `info`, `debug`, `laurus=debug,tonic=warn`) |
| `LAURUS_CONFIG` | -- | Path to TOML config file |

## CLI Arguments

| Option | Short | Default | Description |
| :--- | :--- | :--- | :--- |
| `--config <PATH>` | `-c` | -- | Path to TOML configuration file |
| `--host <HOST>` | `-H` | `0.0.0.0` | Listen address |
| `--port <PORT>` | `-p` | `50051` | gRPC listen port |
| `--http-port <PORT>` | -- | -- | HTTP Gateway port |
| `--max-result-window <N>` | -- | `10000` | Largest `offset + limit` per search |
| `--search-timeout-ms <MS>` | -- | `30000` | Time limit of a search or suggest call, in milliseconds (`0` for none) |
| `--max-cache-memory <BYTES>` | -- | `536870912` | Memory for the posting lists and the statistics of terms (`0` for no cache) |
| `--max-filter-cache-memory <BYTES>` | -- | `134217728` | Memory for the documents that filters match (`0` for no cache) |
| `--index-dir <PATH>` | -- | `./laurus_index` | Index data directory (global option) |

## Common Configurations

### Development (gRPC only)

```toml
[server]
host = "127.0.0.1"
port = 50051
```

```bash
RUST_LOG=debug laurus --index-dir ./dev_data serve --config config.toml
```

### Production (gRPC + HTTP Gateway)

```toml
[server]
host = "0.0.0.0"
port = 50051
http_port = 8080
```

```bash
laurus --index-dir /var/lib/laurus/data serve --config config.toml
```

### Minimal (environment variables only)

```bash
export LAURUS_INDEX_DIR=/var/lib/laurus/data
export LAURUS_PORT=50051
export LAURUS_HTTP_PORT=8080
export RUST_LOG=info
laurus serve
```
