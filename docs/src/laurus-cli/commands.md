# Command Reference

## Global Options

Every command accepts these options:

| Option | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--index-dir <PATH>` | `LAURUS_INDEX_DIR` | `./laurus_index` | Path to the index data directory |
| `--format <FORMAT>` | — | `table` | Output format: `table` or `json` |

```bash
# Example: use JSON output with a custom data directory
laurus --index-dir /var/data/my_index --format json search "title:rust"
```

---

## `create` — Create a Resource

### `create index`

Create a new index. If `--schema` is given, uses that TOML file; otherwise launches the interactive schema wizard.

```bash
laurus create index [--schema <FILE>] [--train-pq-codebook <JSONL>]
```

**Arguments:**

| Flag | Required | Description |
| :--- | :--- | :--- |
| `--schema <FILE>` | No | Path to a TOML file defining the index schema. When omitted, the command checks if a `schema.toml` already exists in the index directory and uses it; otherwise the interactive wizard is launched. |
| `--train-pq-codebook <JSONL>` | No | Train shared PQ codebooks as part of creation (Issue #920). Every HNSW field configuring `ProductQuantization` (or, with the `pq-fastscan` feature, `ProductQuantizationFastScan`) + `pq_codebook_path` is trained from this JSONL file (the `put docs` / `add docs` shape; each field value a plain numeric array) immediately after the index is created, so the very first commit can already encode against the codebook — removing the create → `train pq-codebook` → ingest ordering the failure policy otherwise requires you to manage manually. Errors before creating anything if the file is missing or no field is eligible. |

**Schema file format:**

The schema file follows the same structure as the `Schema` type in the Laurus library. See [Schema Format Reference](schema_format.md) for full details. Example:

```toml
default_fields = ["title", "body"]

[fields.title.Text]
stored = true
indexed = true

[fields.body.Text]
stored = true
indexed = true

[fields.category.Text]
stored = true
indexed = true
```

**Examples:**

```bash
# From a schema file
laurus --index-dir ./my_index create index --schema schema.toml
# Index created at ./my_index.

# Interactive wizard (no --schema flag)
laurus --index-dir ./my_index create index
# === Laurus Schema Generator ===
# Field name: title
# ...
# Index created at ./my_index.

# Create and train the shared PQ codebook in one step (Issue #920)
laurus --index-dir ./my_index create index --schema schema.toml \
    --train-pq-codebook train.jsonl
# Index created at ./my_index.
# Training PQ codebook for field 'embedding' on 300 vectors...
# Trained codebook 'embedding.pqcb' (m = 4, k = 256, sub_dim = 8, dimension = 32) from 300 vectors.
```

> **Note:** If both `schema.toml` and `store/` already exist, an error is returned. Delete the index directory to recreate. If only `schema.toml` exists (e.g. after an interrupted creation), running `create index` without `--schema` recovers the index by creating the missing storage from the existing schema. Since `create index` makes `schema.toml` durable before it creates `store/`, an interrupted creation leaves at most `schema.toml`, never `store/` alone (see [Durability of the index directory](../laurus/persistence.md#durability-of-the-index-directory)). If only `store/` exists (e.g. `schema.toml` was removed by hand), an error is returned and nothing is written or removed, since `store/` may hold the documents of an earlier index: restore `schema.toml` to open that index, or remove `store/` to create a new one (Issue #1560). Before this check, `create index` opened such a `store/` as the new index's storage and served its documents.
>
> If another process (another `create index`, a server, or a binding) is creating or opening an index in the same directory at the same moment, `create index` fails at once with "an index already exists at ..., or another call ... is creating or opening one there", without writing anything, and every other command fails with "the index at ... is being created or opened by another call". A `schema.toml` that a create still in progress has written is therefore never taken for an interrupted creation (see [Concurrent creates and opens](../laurus/persistence.md#concurrent-creates-and-opens), Issue #1665).

### `create schema`

Interactively generate a schema TOML file through a guided wizard.

```bash
laurus create schema [--output <FILE>]
```

**Arguments:**

| Flag | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `--output <FILE>` | No | `schema.toml` | Output file path for the generated schema |

The wizard guides you through:

1. **Field definition** — Enter a field name, select the type, and configure type-specific options
2. **Repeat** — Add as many fields as needed
3. **Default fields** — Select which lexical fields to use as default search fields
4. **Preview** — Review the generated TOML before saving
5. **Save** — Write the schema file

**Supported field types:**

| Type | Category | Options |
| :--- | :--- | :--- |
| `Text` | Lexical | `indexed`, `stored`, `term_vectors`, `highlight_offsets` (asked for an indexed and stored field), the `japanese` analyzer's `reading` field, and `readings` (asked for an indexed field whose `japanese` analyzer has a `reading` field) |
| `Integer` | Lexical | `indexed`, `stored` |
| `Float` | Lexical | `indexed`, `stored` |
| `Boolean` | Lexical | `indexed`, `stored` |
| `DateTime` | Lexical | `indexed`, `stored` |
| `Geo` | Lexical | `indexed`, `stored` |
| `Geo3d` | Lexical | `indexed`, `stored` |
| `Bytes` | Lexical | `stored` |
| `Hnsw` | Vector | `dimension`, `distance`, `m`, `ef_construction` |
| `Flat` | Vector | `dimension`, `distance` |
| `Ivf` | Vector | `dimension`, `distance`, `n_clusters`, `n_probe` |

**Example:**

```bash
# Generate schema.toml interactively
laurus create schema

# Specify output path
laurus create schema --output my_schema.toml

# Then create an index from the generated schema
laurus create index --schema schema.toml
```

---

## `get` — Get a Resource

### `get stats`

Display statistics about the index.

```bash
laurus get stats
```

**Table output example:**

```text
Document count: 42

Vector fields:
╭──────────┬─────────┬───────────╮
│ Field    │ Vectors │ Dimension │
├──────────┼─────────┼───────────┤
│ text_vec │ 42      │ 384       │
╰──────────┴─────────┴───────────╯
```

**JSON output example:**

```bash
laurus --format json get stats
```

```json
{
  "document_count": 42,
  "fields": {
    "text_vec": {
      "vector_count": 42,
      "dimension": 384
    }
  }
}
```

### `get schema`

Display the current index schema as JSON.

```bash
laurus get schema
```

**Example:**

```bash
laurus get schema
# {
#   "fields": { ... },
#   "default_fields": ["title", "body"],
#   ...
# }
```

### `get docs`

Retrieve all documents (including chunks) by external ID.

```bash
laurus get docs --id <ID>
```

**Table output example:**

```text
╭──────┬─────────────────────────────────────────╮
│ ID   │ Fields                                  │
├──────┼─────────────────────────────────────────┤
│ doc1 │ body: This is a test, title: Hello World │
╰──────┴─────────────────────────────────────────╯
```

**JSON output example:**

```bash
laurus --format json get docs --id doc1
```

```json
[
  {
    "id": "doc1",
    "document": {
      "title": "Hello World",
      "body": "This is a test document."
    }
  }
]
```

---

## `add` — Add a Resource

### `add doc`

Add a document to the index. Documents are not searchable until `commit` is called.

```bash
laurus add doc --id <ID> --data <JSON>
```

**Arguments:**

| Flag | Required | Description |
| :--- | :--- | :--- |
| `--id <ID>` | Yes | External document ID (string) |
| `--data <JSON>` | Yes | Document fields as a JSON string |

The JSON is `{"fields": {...}}`: an object mapping each field name to its
plain value. There are no type tags — the value's declared schema type (or,
for an undeclared field, its inferred type) resolves any ambiguity:

```json
{
  "fields": {
    "title": "Introduction to Rust",
    "body": "Rust is a systems programming language.",
    "year": 2024
  }
}
```

**Example:**

```bash
laurus add doc --id doc1 --data '{"fields":{"title":"Hello World","body":"This is a test document."}}'
# Document 'doc1' added. Run 'commit' to persist changes.
```

> **Tip:** Multiple documents can share the same external ID (chunking pattern). Use `add doc` for each chunk.

### `add docs`

Bulk-add document chunks from a JSONL file — one `{"id": "...", "fields": {...}}` entry per line, with the external ID as a sibling top-level key alongside the same `fields` shape as `add doc --data`. Entries are applied through the engine's batch API (one WAL fsync per batch) and, unlike `add doc`, the command **commits automatically**: every `--commit-every` applied documents and once at the end.

```bash
laurus add docs --file <JSONL> [--batch-size 1000] [--commit-every 0]
```

**Arguments:**

| Flag | Required | Description |
| :--- | :--- | :--- |
| `--file <JSONL>` | Yes | Path to the JSONL file to ingest |
| `--batch-size <N>` | No | Documents per engine batch call (default `1000`) |
| `--commit-every <N>` | No | Commit every N applied documents; `0` = only the final commit (default) |

Repeated IDs accumulate as chunks. On a mid-file failure the error names the offending line, the applied prefix is committed (or, if that fails too, kept in the write-ahead log, as the error then says), and re-running the remaining lines continues the ingest.

### `add field`

Dynamically add a new field to an existing index.

```bash
laurus --index-dir ./my_index add field \
    --name category \
    --field-option '{"Text": {"indexed": true, "stored": true}}'
# Field 'category' added successfully.
```

The `--field-option` argument accepts a JSON string using the same
externally-tagged format as the schema file. The schema is automatically
persisted after the field is added.

---

## `put` — Put (Upsert) a Resource

### `put doc`

Put (upsert) a document into the index. If a document with the same ID already exists, all its chunks are deleted before the new document is indexed. Documents are not searchable until `commit` is called.

```bash
laurus put doc --id <ID> --data <JSON>
```

**Arguments:**

| Flag | Required | Description |
| :--- | :--- | :--- |
| `--id <ID>` | Yes | External document ID (string) |
| `--data <JSON>` | Yes | Document fields as a JSON string |

**Example:**

```bash
laurus put doc --id doc1 --data '{"fields":{"title":"Updated Title","body":"This replaces the existing document."}}'
# Document 'doc1' put (upserted). Run 'commit' to persist changes.
```

> **Note:** Unlike `add doc`, `put doc` replaces all existing chunks for the given ID. Use `add doc` when you want to append chunks, and `put doc` when you want to replace the entire document.

### `put docs`

Bulk-upsert documents from a JSONL file — one `{"id": "...", "fields": {...}}` entry per line, applied through the engine's batch API (one WAL fsync per batch). Duplicate IDs dedup in order (the last occurrence wins). Like `add docs`, the command **commits automatically**.

```bash
laurus put docs --file <JSONL> [--batch-size 1000] [--commit-every 0]
```

Arguments are the same as `add docs`. On a mid-file failure the error names the offending line and the applied prefix is committed, or kept in the write-ahead log as for `add docs`; because puts are idempotent, re-running the whole file (or its remaining suffix) is safe.

**Example:**

```bash
cat > docs.jsonl <<'JSONL'
{"id": "doc1", "fields": {"title": "Hello"}}
{"id": "doc2", "fields": {"title": "World"}}
JSONL
laurus put docs --file docs.jsonl
# 2 documents put (upserted) and committed.
```

---

## `delete` — Delete a Resource

### `delete docs`

Delete all documents (including chunks) by external ID.

```bash
laurus delete docs --id <ID>
```

**Example:**

```bash
laurus delete docs --id doc1
# Documents 'doc1' deleted. Run 'commit' to persist changes.
```

### `delete field`

Remove a field from the index schema.

```bash
laurus delete field --name <FIELD_NAME>
```

**Example:**

```bash
laurus --index-dir ./my_index delete field --name category
# Field 'category' deleted successfully.
```

A lexical field's data is discarded from every segment, which takes time
in proportion to the index. A vector field's files stay until a field with
the same name is added again. Per-field analyzers and embedders are
unregistered. A field added again with the same name starts empty (see
[Removing a Field](../concepts/schema_and_fields.md#removing-a-field)).

---

## `update` — Update a Resource

### `update field`

Change an existing field's type or options. The schema is automatically
persisted after the change is applied.

```bash
laurus update field --name <NAME> --field-option <JSON> [--reindex] [--dry-run]
```

**Arguments:**

| Flag | Required | Description |
| :--- | :--- | :--- |
| `--name <NAME>` | Yes | The field to change; it must already exist |
| `--field-option <JSON>` | Yes | The field's new configuration, as a JSON string in the same externally-tagged format as `add field` |
| `--reindex` | No | Apply a `Reindex` or `Destructive` change; ignored for a `MetadataOnly` change |
| `--dry-run` | No | Print how the change is classified without applying anything |

The change is classified by what it does to the data already in the index
(see [Changing a Field](../concepts/schema_and_fields.md#changing-a-field)
for the full rules):

| Classification | What happens to the field's data | Example | Applied |
| :--- | :--- | :--- | :--- |
| `MetadataOnly` | Nothing | An Hnsw field's `default_ef_search` | Always |
| `Reindex` | Rebuilt from the data already in the index, or recreated empty when no document holds data of it | An Hnsw field's `m` or `ef_construction`, a vector field's index kind among Hnsw, Flat and Ivf, a Text field's `analyzer`, a vector field's `dimension` while no document holds a vector of it | Only with `--reindex` |
| `Destructive` | Discarded | A vector field's `dimension`, `distance` or `embedder`, or its index kind to or from MultiVector, while a document holds a vector of it | Only with `--reindex` |

Applying a `Destructive` change also adds the field to the schema's
`pending_reindex` list, which `laurus get schema` shows, so you can find the
fields whose documents need to be indexed again. The field leaves the list
once every document written before the change has been deleted or put
again, and committed; a later `Reindex` does not remove it. The field is
added, and `schema.toml` saved, before any data is discarded, so a command
interrupted by a crash or a failed save still leaves it in the list.

`--field-option` replaces the field's whole option: a key you leave out gets
its default value, not the field's current one. For an Hnsw, Flat or
MultiVector field this includes `dimension`, which defaults to `128`, so
leaving it out on a 384-dimensional field holding vectors is a
`Destructive` change.

The command prints one line whatever `--format` is, and does not print the
schema. Run `laurus get schema` to see the result.

**Examples:**

For an index whose `embedding` field was created as `{"Hnsw": {"dimension": 384}}`:

```bash
# See how a larger m would be classified, without applying it
laurus --index-dir ./my_index update field --name embedding \
    --field-option '{"Hnsw": {"dimension": 384, "m": 32}}' --dry-run
# Dry run: change to field 'embedding' classified as Reindex. Nothing was applied.

# A Reindex change is rejected without --reindex
laurus --index-dir ./my_index update field --name embedding \
    --field-option '{"Hnsw": {"dimension": 384, "m": 32}}'
# Error: Invalid argument: updating field 'embedding' requires rebuilding or discarding existing data (classified as Reindex); enable `reindex` to proceed

# Apply it; the field's graph is rebuilt from its stored vectors
laurus --index-dir ./my_index update field --name embedding \
    --field-option '{"Hnsw": {"dimension": 384, "m": 32}}' --reindex
# Field 'embedding' updated successfully (classified as Reindex).

# A MetadataOnly change needs no --reindex (m is given again to keep 32)
laurus --index-dir ./my_index update field --name embedding \
    --field-option '{"Hnsw": {"dimension": 384, "m": 32, "default_ef_search": 100}}'
# Field 'embedding' updated successfully (classified as MetadataOnly).

# Leaving out dimension would change it to 128
laurus --index-dir ./my_index update field --name embedding \
    --field-option '{"Hnsw": {"m": 32}}' --dry-run
# Dry run: change to field 'embedding' classified as Destructive. Nothing was applied.
```

---

## `commit`

Commit pending changes (additions and deletions) to the index. Until committed, changes are not visible to search.

```bash
laurus commit
```

**Example:**

```bash
laurus --index-dir ./my_index commit
# Changes committed successfully.
```

---

## `train`

### `train pq-codebook`

Train a **shared PQ codebook** for an HNSW vector field (Issue #631).
The codebook is trained once on a representative sample and then reused
by every subsequent commit and merge, instead of re-training k-means
per segment — commits on PQ fields get dramatically faster, and even
tiny per-commit segments stay on PQ.

```bash
laurus train pq-codebook --field <FIELD> (--input <JSONL> | --from-index) \
    [--sample-size <N>] [--output <NAME>] [--update-schema]
```

| Argument | Description |
| :--- | :--- |
| `--field` | The HNSW vector field to train for. Must be configured with a `ProductQuantization` quantizer (or `ProductQuantizationFastScan` when the `pq-fastscan` feature is enabled — the codebook is then trained with k=16, Issue #920). |
| `--input` | JSONL training file — the same `{"id": "...", "fields": {...}}` shape as `put docs` / `add docs`. The field value must be a plain numeric array, e.g. `"embedding": [0.1, 0.2, ...]` (embedder-generated input is not supported). Exactly one of `--input` and `--from-index` must be given. |
| `--from-index` | Sample the vectors already committed to this index instead of reading a file (Issue #920) — no JSONL export needed. Exactly one of `--input` and `--from-index` must be given. Note: on a field that is already PQ-encoded, the sampled vectors are lossy reconstructions; the intended flow is to train from vectors committed **before** enabling PQ on the field. |
| `--sample-size` | Use only the first N vectors (deterministic: file order for `--input`, ascending doc_id for `--from-index`). Omit to use all of them; thousands of representative vectors are enough. |
| `--output` | Storage-relative codebook file name. Defaults to the field's configured `pq_codebook_path`, else `{field}.pqcb`. Use to train a v2 codebook alongside a live one. |
| `--update-schema` | Rewrite `schema.toml` so the field's `pq_codebook_path` names the trained file. The file is replaced atomically, as on any schema change. |

Commits use the codebook only when the schema's `pq_codebook_path`
names it (see [Schema Format](schema_format.md#product-quantization-hnsw-only)) —
pass `--update-schema` to set it as part of training. A commit made
while `pq_codebook_path` is set but the codebook has not been trained
yet fails with an error naming this command; there is no silent
fallback to per-segment training. The codebook is picked up when the
index is opened, so train **before** the ingesting `add` / `put` /
`commit` invocation (each CLI invocation opens the index fresh, so any
subsequent command sees it).

**Example:**

```bash
cat > train.jsonl <<'JSONL'
{"id": "t1", "fields": {"embedding": [0.1, 0.2, 0.3, 0.4]}}
{"id": "t2", "fields": {"embedding": [0.5, 0.6, 0.7, 0.8]}}
JSONL
laurus train pq-codebook --field embedding --input train.jsonl --update-schema
# Training PQ codebook for field 'embedding' on 2 vectors...
# Trained codebook 'embedding.pqcb' (m = 2, k = 256, sub_dim = 2, dimension = 4) from 2 vectors.
# Updated schema.toml: embedding.pq_codebook_path = "embedding.pqcb".
```

Or sample directly from the vectors already committed to the index —
no JSONL export needed:

```bash
laurus train pq-codebook --field embedding --from-index --sample-size 5000 --update-schema
```

---

## `search`

Execute a search query using the [Query DSL](../concepts/query_dsl.md).

```bash
laurus search <QUERY> [--limit <N>] [--offset <N>] [--highlight <FIELD>]...
              [--rescore-field <FIELD> (--rescore-text <TEXT> | --rescore-vectors <JSON>) [--rescore-window <N>]]
              [--group-by <FIELD> [--group-size <N>]]
              [--track-total-hits <N|true|false>]
              [--spell-correction[=<JSON>]]
              [--sort-by <FIELD> [--sort-center <LAT,LON|X,Y,Z>] [--sort-order <asc|desc>]]
              [--distance <FIELD> --distance-center <LAT,LON|X,Y,Z>]
```

The query string is analyzed with each field's own configured analyzer —
a field declared with a Japanese (Lindera) analyzer in `schema.toml`, for
example, is analyzed the same way at query time as it was at index time.
Referencing a field that is not declared in the schema is rejected with an
error naming the field (helpful for catching typos); the reserved `_id`
field is always queryable even though it does not appear in the schema.

**Arguments:**

| Argument / Flag | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `<QUERY>` | Yes | — | Query string in Laurus Query DSL |
| `--limit <N>` | No | `10` | Maximum number of results |
| `--offset <N>` | No | `0` | Number of results to skip |
| `--highlight <FIELD>` | No | (none) | Stored text field to highlight (Issue #1134); repeat for multiple fields. Uses the default `HighlightConfig` — one-shot only, not available in the [REPL](repl.md) |
| `--rescore-field <FIELD>` | No | (none) | `MultiVector` field whose token vectors rescore the top results with late interaction (Issue #1351). Needs `--rescore-text` or `--rescore-vectors` |
| `--rescore-text <TEXT>` | No | (none) | Rescore query text, embedded by the field's token-level embedder (a `candle_colbert` one) |
| `--rescore-vectors <JSON>` | No | (none) | Rescore query token vectors as JSON, e.g. `'[[0.1, 0.2], [0.3, 0.4]]'` |
| `--rescore-window <N>` | No | `100` | How many top results to rescore (at most 10,000) |
| `--group-by <FIELD>` | No | (none) | Group the results by this field's value (Issue #1297): `_id`, or a single-valued, stored `Text`, `Integer`, `Float`, `Boolean` or `DateTime` field. `--limit` and `--offset` then count groups |
| `--group-size <N>` | No | `1` | How many results each group keeps, the shown one included (at most 100). Needs `--group-by` |
| `--track-total-hits <N\|true\|false>` | No | `false` | Count the matching documents and show the count (Issue #1472): an integer `N` counts exactly up to `N` matches, `true` every match, `false` none. Not available in the [REPL](repl.md); see [Total hits](#total-hits) |
| `--spell-correction[=<JSON>]` | No | (none) | Correct the spelling of the query when the search finds few documents (Issue #1960): alone with the defaults, or with `=` and the HTTP gateway's `spell_correction` object. Not available in the [REPL](repl.md); see [Spell correction](#spell-correction) |
| `--sort-by <FIELD>` | No | (none) | Sort the results of a lexical query by this field instead of by score (Issue #2143). A `Geo` or `Geo3d` field needs `--sort-center`. Not available in the [REPL](repl.md); see [Sorting](#sorting) |
| `--sort-center <LAT,LON\|X,Y,Z>` | No | (none) | Sort by the distance of the field's points from this one, and show it: a latitude and a longitude in degrees for a `Geo` field, or x, y and z in meters for a `Geo3d` field. Needs `--sort-by` |
| `--sort-order <asc\|desc>` | No | `asc` | The order of `--sort-by`; `asc` is the nearest first with `--sort-center`. Needs `--sort-by` |
| `--distance <FIELD>` | No | (none) | Show with each result the distance of this stored `Geo` or `Geo3d` field from `--distance-center`, for any kind of query, without ordering the results by it. Needs `--distance-center`. Not available in the [REPL](repl.md) |
| `--distance-center <LAT,LON\|X,Y,Z>` | No | (none) | The point `--distance` is measured from, written as for `--sort-center`. Needs `--distance` |

A rescored result's score is its late-interaction (MaxSim) score; see
[Late-Interaction Rescore](../concepts/search/vector_search.md#late-interaction-rescore).
For example, with a `candle_colbert` embedder on `body_colbert`:

```bash
laurus search 'body:lifetimes' --rescore-field body_colbert --rescore-text 'how do lifetimes work'
```

`--group-by _id` shows each document added in chunks (`laurus add doc`)
once, by its best chunk; see
[Result Grouping](../concepts/search/result_grouping.md). With
`--group-size 2`, a group's next best chunk follows it, indented, and a
`Group` column shows each group's value:

```bash
laurus search "body:rust" --group-by _id --group-size 2
```

```text
╭────────────┬────────┬────────┬──────────────────────────────────────────────╮
│ ID         │ Score  │ Group  │ Fields                                       │
├────────────┼────────┼────────┼──────────────────────────────────────────────┤
│ manual     │ 0.0126 │ manual │ body: Rust ownership rules for Rust programs │
│   ↳ manual │ 0.0124 │        │ body: Borrowing in Rust                      │
│ faq        │ 0.0109 │ faq    │ body: Why Rust has no garbage collector      │
╰────────────┴────────┴────────┴──────────────────────────────────────────────╯
```

**Query syntax examples:**

```bash
# Term query
laurus search "body:rust"

# Phrase query
laurus search 'body:"machine learning"'

# Boolean query
laurus search "+body:programming -body:python"

# Fuzzy query (typo tolerance)
laurus search "body:programing~2"

# Wildcard query
laurus search "title:intro*"

# Range query
laurus search "price:[10 TO 50]"

# The 10 cafes nearest to Tokyo
laurus search "+category:cafe +location:geo_nearest(35.6895, 139.6917, 10)"

# 3D geographic queries (sphere / bounding box / k-NN)
laurus search "position:geo3d_distance(-3955182, 3350553, 3700276, 5000)"
laurus search "position:geo3d_bbox(-4000000, 3300000, 3650000, -3900000, 3400000, 3750000)"
laurus search "position:geo3d_nearest(-3955182, 3350553, 3700276, 10)"

# Highlighted fragments on the "body" field
laurus search "body:rust" --highlight body

# Highlight multiple fields
laurus search "body:rust" --highlight title --highlight body
```

**Table output example:**

```text
╭──────┬────────┬─────────────────────────────────────────╮
│ ID   │ Score  │ Fields                                  │
├──────┼────────┼─────────────────────────────────────────┤
│ doc1 │ 0.8532 │ body: Rust is a systems..., title: Intr │
│ doc3 │ 0.4210 │ body: JavaScript powers..., title: Web  │
╰──────┴────────┴─────────────────────────────────────────╯
```

A `Highlights` column appears only when `--highlight` was passed:

```text
╭──────┬────────┬─────────────────────────┬──────────────────────────────╮
│ ID   │ Score  │ Fields                  │ Highlights                   │
├──────┼────────┼─────────────────────────┼──────────────────────────────┤
│ doc1 │ 0.8532 │ body: Rust is a syst... │ body: <mark>Rust</mark> is a │
╰──────┴────────┴─────────────────────────┴──────────────────────────────╯
```

**JSON output example:**

The JSON output is an object whose `"results"` holds the results, as the
[HTTP gateway](../laurus-server/http_gateway.md#search) and the
[MCP server](../laurus-mcp/tools.md#search) return a search; it was a bare
array of results before Issue #1472.

```bash
laurus --format json search "body:rust" --limit 5
```

```json
{
  "results": [
    {
      "id": "doc1",
      "score": 0.8532,
      "fields": {
        "title": "Introduction to Rust",
        "body": "Rust is a systems programming language."
      }
    }
  ]
}
```

With `--highlight body`, each matching result also gains a `"highlights"`
key (present only when at least one field actually highlighted):

```json
{
  "results": [
    {
      "id": "doc1",
      "score": 0.8532,
      "fields": {
        "title": "Introduction to Rust",
        "body": "Rust is a systems programming language."
      },
      "highlights": {
        "body": ["<mark>Rust</mark> is a systems programming language."]
      }
    }
  ]
}
```

See [Highlighting](../laurus/highlighting.md) for the full semantics —
field selection, per-field analyzers, and why a `filter_query` never
highlights (not reachable from this one-shot form of `search`, but
relevant to any client using the same underlying option).

With `--group-by`, a result gains `"group_key"` (when it has a value) and
`"inner_hits"` (when the group has more results, each in the same shape):

```bash
laurus --format json search "body:rust" --group-by _id --group-size 2
```

```json
{
  "results": [
    {
      "fields": {
        "body": "Rust ownership rules for Rust programs"
      },
      "group_key": "manual",
      "id": "manual",
      "inner_hits": [
        {
          "fields": {
            "body": "Borrowing in Rust"
          },
          "group_key": "manual",
          "id": "manual",
          "score": 0.012359549291431904
        }
      ],
      "score": 0.012571428902447224
    },
    {
      "fields": {
        "body": "Why Rust has no garbage collector"
      },
      "group_key": "faq",
      "id": "faq",
      "score": 0.010891089215874672
    }
  ]
}
```

### Total hits

`--track-total-hits` counts the matching documents beyond the page
(Issue #1472), with the values of the HTTP gateway's
[`track_total_hits`](../laurus-server/http_gateway.md#search-with-a-total-hit-count).
Over the four chunks of the grouping example above, three of which contain
"rust", the table is followed by the total:

```bash
laurus search "body:rust" --limit 1 --track-total-hits true
```

```text
╭────────┬────────┬──────────────────────────────────────────────╮
│ ID     │ Score  │ Fields                                       │
├────────┼────────┼──────────────────────────────────────────────┤
│ manual │ 0.0126 │ body: Rust ownership rules for Rust programs │
╰────────┴────────┴──────────────────────────────────────────────╯
Total hits: 3
```

With `--track-total-hits 2`, the count stops at the threshold and the last
line is `Total hits: at least 2`. In JSON, the object gains `"total_hits"`,
whose `"relation"` is `"eq"` for an exact count and `"gte"` for a lower
bound:

```bash
laurus --format json search "body:rust" --limit 1 --track-total-hits 2
```

```json
{
  "results": [
    {
      "fields": {
        "body": "Rust ownership rules for Rust programs"
      },
      "id": "manual",
      "score": 0.012571428902447224
    }
  ],
  "total_hits": {
    "relation": "gte",
    "value": 2
  }
}
```

Without the flag, or with `false`, nothing is counted and no total is shown.
Counting has a cost, so ask for no more than you need; what the total counts
for a vector, hybrid or grouped search is described in
[Total hits](../laurus/engine.md#total-hits). A value other than an integer,
`true` or `false` is rejected:

```text
error: invalid value 'yes' for '--track-total-hits <N|true|false>': expected an integer from 0 to 18446744073709551615, true or false
```

### Sorting

`--sort-by` sorts the results of a lexical query by the value of `_id` or a
stored field instead of by score (Issue #2143), in the order of
`--sort-order`:

```bash
laurus search category:cafe --sort-by opened --sort-order desc
```

```text
╭────────────┬────────┬─────────────────────────────────────────────────────────────╮
│ ID         │ Score  │ Fields                                                      │
├────────────┼────────┼─────────────────────────────────────────────────────────────┤
│ ginza      │ 0.0100 │ category: cafe, location: (35.6717, 139.765), opened: 2023  │
│ online     │ 0.0100 │ category: cafe, opened: 2021                                │
│ ueno       │ 0.0100 │ category: cafe, location: (35.7141, 139.7774), opened: 2019 │
│ marunouchi │ 0.0100 │ category: cafe, location: (35.682, 139.765), opened: 2015   │
╰────────────┴────────┴─────────────────────────────────────────────────────────────╯
```

A document without a value of the field comes last, in both orders.

With `--sort-center`, it sorts by the distance of a `Geo` or `Geo3d` field's
points from that one, nearest first, and a `Distance` column shows it. A
document with several points is as far as its closest one, and one without a
point comes last in both orders:

```bash
laurus search category:cafe --sort-by location --sort-center 35.6812,139.7671
```

```text
╭────────────┬────────┬──────────┬─────────────────────────────────────────────────────────────╮
│ ID         │ Score  │ Distance │ Fields                                                      │
├────────────┼────────┼──────────┼─────────────────────────────────────────────────────────────┤
│ marunouchi │ 0.0100 │ 209.5 m  │ category: cafe, location: (35.682, 139.765), opened: 2015   │
│ ginza      │ 0.0100 │ 1073.2 m │ category: cafe, location: (35.6717, 139.765), opened: 2023  │
│ ueno       │ 0.0100 │ 3774.7 m │ category: cafe, location: (35.7141, 139.7774), opened: 2019 │
│ online     │ 0.0100 │ -        │ category: cafe, opened: 2021                                │
╰────────────┴────────┴──────────┴─────────────────────────────────────────────────────────────╯
```

In JSON, each result with a point has its `"distance"`, in meters:

```bash
laurus --format json search category:cafe --limit 1 --sort-by location --sort-center 35.6812,139.7671
```

```json
{
  "results": [
    {
      "distance": 209.49688969506573,
      "fields": {
        "category": "cafe",
        "location": {
          "lat": 35.682,
          "lon": 139.765
        },
        "opened": 2015
      },
      "id": "marunouchi",
      "score": 0.009999999776482582
    }
  ]
}
```

`--distance` and `--distance-center` show the distances without sorting by
them, for a vector or a hybrid query too:

```bash
laurus search category:cafe --distance location --distance-center 35.6812,139.7671
```

`--sort-by` does not work with a vector or a hybrid query, whose results are
ordered by score, nor with a field that is unknown, not stored or of vectors,
or a `Geo` or `Geo3d` field without `--sort-center`:

```text
Error: Failed to execute search

Caused by:
    Invalid argument: sort_by: field 'location' holds points, which have no order of their own; give a center to sort by their distance from it
```

See [Sorting by Distance](../concepts/search/lexical_search.md#sorting-by-distance)
for the rules, and for when `geo_nearest` is the better choice.

### Spell correction

`--spell-correction` corrects the spelling of the query when the search
finds few documents (Issue #1960), as the HTTP gateway's
[`spell_correction`](../laurus-server/http_gateway.md#search-with-spell-correction)
does: when the search's total is below `suggest_below` (10 by default),
each word of the query gets suggestions from the terms of its field, and the
query with its words replaced by them (a collation) is searched to see that
it finds documents: by default once, with the best suggestion of each word,
and with `max_collation_tries` and `max_collations`, the next combinations,
best first (Issue #1991). The collations that do are shown under the
results, one per line. Over the four chunks of the grouping example
above:

```bash
laurus search "body:ownrship body:ruls" --spell-correction
```

```text
No results found.
Did you mean: body:ownership body:rules
```

With `=` and a JSON object, the flag takes the gateway's keys and checks;
below `replace_below`, the results are the collation's:

```bash
laurus search "body:ownrship body:ruls" --spell-correction='{"replace_below": 1}'
```

```text
╭────────┬────────┬──────────────────────────────────────────────╮
│ ID     │ Score  │ Fields                                       │
├────────┼────────┼──────────────────────────────────────────────┤
│ manual │ 1.4912 │ body: Rust ownership rules for Rust programs │
╰────────┴────────┴──────────────────────────────────────────────╯
Showing results for: body:ownership body:rules
```

With `num_sug` 2, "ruls" gets "rules" and "rust", and both combinations find
documents; the further ones are shown with `Or:`:

```bash
laurus search "body:ownrship body:ruls" --spell-correction='{"num_sug": 2, "max_collation_tries": 4, "max_collations": 3}'
```

```text
No results found.
Did you mean: body:ownership body:rules
Or: body:ownership body:rust
```

`language_model` (Issue #2004) tries the collations in the order of an
n-gram language model's score over a field of shingles instead, as
[`suggest-phrase`](#suggest-phrase) scores a text: of two suggestions for a
word, the one the next word fits comes first; see
[Ordering by a Language Model](../laurus/spelling_correction.md#ordering-by-a-language-model).
Over the index of the [`suggest-phrase`](#suggest-phrase) example below,
"bxll" gets "bell", in three documents, before "ball", in one, so without
a language model "bell game" comes first:

```bash
laurus search "bxll game" --spell-correction='{"num_sug": 2, "max_collations": 2, "max_collation_tries": 2}'
```

```text
╭────┬────────┬──────────────────╮
│ ID │ Score  │ Fields           │
├────┼────────┼──────────────────┤
│ 3  │ 1.2993 │ title: ball game │
╰────┴────────┴──────────────────╯
Did you mean: bell game
Or: ball game
```

With a language model over `title_shingles`, which holds "ball game",
"ball game" comes first:

```bash
laurus search "bxll game" --spell-correction='{"num_sug": 2, "max_collations": 2, "max_collation_tries": 2, "language_model": {"field": "title_shingles"}}'
```

```text
╭────┬────────┬──────────────────╮
│ ID │ Score  │ Fields           │
├────┼────────┼──────────────────┤
│ 3  │ 1.2993 │ title: ball game │
╰────┴────────┴──────────────────╯
Did you mean: ball game
Or: bell game
```

The value needs the `=`: without it, the next argument is not read as the
value, so `laurus search --spell-correction "body:ownrship"` takes
`body:ownrship` as the query. In JSON, the object gains the gateway's
`"spell_correction"`:

```bash
laurus --format json search "body:ownrship body:ruls" --spell-correction
```

```json
{
  "results": [],
  "spell_correction": {
    "collations": [
      {
        "corrections": [
          {
            "end_offset": 13,
            "start_offset": 5,
            "token": "ownrship",
            "word": "ownership"
          },
          {
            "end_offset": 23,
            "start_offset": 19,
            "token": "ruls",
            "word": "rules"
          }
        ],
        "query": "body:ownership body:rules"
      }
    ],
    "replaced": false,
    "suggestions": [
      {
        "end_offset": 13,
        "field": "body",
        "start_offset": 5,
        "suggestions": [
          {
            "freq": 1,
            "score": 0.875,
            "word": "ownership"
          }
        ],
        "token": "ownrship"
      },
      {
        "end_offset": 23,
        "field": "body",
        "start_offset": 19,
        "suggestions": [
          {
            "freq": 1,
            "score": 0.75,
            "word": "rules"
          }
        ],
        "token": "ruls"
      }
    ]
  }
}
```

With a `language_model`, `readings` (Issue #2019) also suggests each word
the terms of its field that read as it does, for a Japanese word typed
with the wrong kanji for its reading, and the model's `confidence` tries a
collation only when it scores above the query as written times it; see
[Reading Candidates](../laurus/spelling_correction.md#reading-candidates).

A key the object does not take, or a value of the wrong type, is rejected
before the index is opened:

```text
error: invalid value '{"size": 3}' for '--spell-correction[=<JSON>]': unknown key "size" in spell_correction (expected "field", "suggest_below", "replace_below", "num_sug", "suggest_mode", "max_edits", "min_prefix", "max_inspections", "accuracy", "threshold_frequency", "min_query_length", "max_query_length", "max_query_frequency", "comparator", "max_collations", "max_collation_tries", "string_distance", "break_words", "combine_words", "language_model", or "readings")
```

---

## `suggest`

Suggest spelling corrections for each word of a text from the terms of an
indexed Text field, as Elasticsearch's term suggester does (Issue #1945).
The text is analyzed with the field's analyzer, and each token gets its
suggestions from the committed index; see
[Suggestions for a Text](../laurus/spelling_correction.md#suggestions-for-a-text).

```bash
laurus suggest <TEXT> --field <FIELD> [--num-sug <N>] [--suggest-mode <MODE>]
               [--max-edits <N>] [--min-prefix <N>] [--max-inspections <N>]
               [--accuracy <SCORE>] [--threshold-frequency <N>]
               [--min-query-length <N>] [--max-query-length <N>]
               [--max-query-frequency <N>] [--comparator <ORDER>]
               [--string-distance <NAME>]
```

**Arguments:**

| Argument / Flag | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `<TEXT>` | Yes | — | The text to correct |
| `--field <FIELD>` | Yes | — | The indexed Text field whose analyzer analyzes the text and whose terms are suggested. Not `_id` |
| `--num-sug <N>` | No | `5` | The most suggestions per token, 1 or more |
| `--suggest-mode <MODE>` | No | `when_not_in_index` | When a token gets suggestions: `when_not_in_index` (only a token no document holds), `more_popular` (only words more documents hold than hold the token) or `always`, in any ASCII case |
| `--max-edits <N>` | No | `2` | The most edits between a suggestion and the token, 1 or 2 |
| `--min-prefix <N>` | No | `1` | How many leading code points a suggestion shares with the token |
| `--max-inspections <N>` | No | `5` | How many candidates are kept for each suggestion asked for, 1 or more |
| `--accuracy <SCORE>` | No | `0.5` | The least score of a suggestion, by `--string-distance` (`1 - edits / length` by default) |
| `--threshold-frequency <N>` | No | `0` | How many documents a suggestion must be in: from 1 up, a whole number it must be in more than; below 1, a fraction of the documents |
| `--min-query-length <N>` | No | `4` | The shortest token, in code points, that gets suggestions |
| `--max-query-length <N>` | No | (no limit) | The longest token, in code points, that gets suggestions, at least `--min-query-length` |
| `--max-query-frequency <N>` | No | `0.01` | The most documents that can hold a token that gets suggestions: from 1 up, a whole number; below 1, a fraction of the documents |
| `--comparator <ORDER>` | No | `noisy_channel` | The order of the suggestions: `noisy_channel` (by a noisy-channel score of the document frequency and the edits), `score` (by score, then document frequency; Lucene's default) or `frequency` (by document frequency, then score) |
| `--string-distance <NAME>` | No | `internal` | The string distance that scores the candidates (Issue #1994): `internal` (`1 - edits / length`, the length being the shorter in code points), `damerau_levenshtein` (the same values), `levenshtein` (`1 - edits / length`, the length being the longer in UTF-16 code units, a swap two edits), `jaro_winkler` or `ngram`, as Elasticsearch's `string_distance`, in any ASCII case ([String Distances](../laurus/spelling_correction.md#string-distances)) |

The settings are those of `SuggestRequest`, described under
[The Request](../laurus/spelling_correction.md#the-request). Over the four chunks
of the grouping example above:

```bash
laurus suggest "Rust ownrship ruls" --field body
```

```text
╭──────────┬───────┬─────┬───────────┬────────┬──────╮
│ Token    │ Start │ End │ Word      │ Score  │ Freq │
├──────────┼───────┼─────┼───────────┼────────┼──────┤
│ rust     │ 0     │ 4   │ -         │        │      │
│ ownrship │ 5     │ 13  │ ownership │ 0.8750 │ 1    │
│ ruls     │ 14    │ 18  │ rules     │ 0.7500 │ 1    │
│          │       │     │ rust      │ 0.5000 │ 3    │
╰──────────┴───────┴─────┴───────────┴────────┴──────╯
```

Each token is listed with its byte offsets in the text, and each of its
suggestions on a row of its own, best first. "rust" is in the index, so in
the default mode it gets none (`-`). In JSON, the object is the one the HTTP
gateway's [`POST /v1/suggest`](../laurus-server/http_gateway.md#spelling-suggestions)
returns, and a token without suggestions has an empty list:

```bash
laurus --format json suggest "Rust ownrship ruls" --field body
```

```json
{
  "tokens": [
    {
      "end_offset": 4,
      "field": "body",
      "start_offset": 0,
      "suggestions": [],
      "token": "rust"
    },
    {
      "end_offset": 13,
      "field": "body",
      "start_offset": 5,
      "suggestions": [
        {
          "freq": 1,
          "score": 0.875,
          "word": "ownership"
        }
      ],
      "token": "ownrship"
    },
    {
      "end_offset": 18,
      "field": "body",
      "start_offset": 14,
      "suggestions": [
        {
          "freq": 1,
          "score": 0.75,
          "word": "rules"
        },
        {
          "freq": 3,
          "score": 0.5,
          "word": "rust"
        }
      ],
      "token": "ruls"
    }
  ]
}
```

A field that is not an indexed Text field, and a setting out of range, are
rejected with the engine's error. A mode, comparator or string distance name
that is not one of those above is rejected before the index is opened:

```text
error: invalid value 'missing' for '--suggest-mode <MODE>': unknown suggest mode "missing", expected one of: when_not_in_index, more_popular, always
```

---

## `suggest-phrase`

Suggest corrections of a whole text from an indexed Text field analyzed
with shingles, as Elasticsearch's phrase suggester does (Issue #2004). Each
word's candidates come from the field's terms, and each combination of them
is scored by how likely each word was written for its candidate and how
likely the candidates follow each other in the field, so that of two
candidates the one that fits the next word wins; see
[Phrase Suggestions](../laurus/spelling_correction.md#phrase-suggestions).

```bash
laurus suggest-phrase <TEXT> --field <FIELD> [--size <N>] [--gram-size <N>]
                      [--real-word-error-likelihood <SCORE>] [--confidence <FACTOR>]
                      [--max-errors <N>] [--separator <TEXT>] [--token-limit <N>]
                      [--smoothing <JSON>] [--pre-tag <TAG> --post-tag <TAG>]
                      [--num-sug <N>] [--suggest-mode <MODE>] [--max-edits <N>]
                      [--min-prefix <N>] [--max-inspections <N>] [--accuracy <SCORE>]
                      [--threshold-frequency <N>] [--min-query-length <N>]
                      [--max-query-length <N>] [--max-query-frequency <N>]
                      [--comparator <ORDER>] [--string-distance <NAME>]
                      [--readings]
```

**Arguments:**

| Argument / Flag | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `<TEXT>` | Yes | — | The text to correct |
| `--field <FIELD>` | Yes | — | The indexed Text field whose terms give the candidates and the n-gram frequencies, analyzed with a shingle filter that emits unigrams; the text is analyzed with its analyzer |
| `--size <N>` | No | `5` | The most suggestions returned, 1 to 100 |
| `--gram-size <N>` | No | the field's shingle filter's `max_shingle_size`, else `1` | The largest n-gram scored, 1 or more |
| `--real-word-error-likelihood <SCORE>` | No | `0.95` | The channel score of a word kept as written, above 0 |
| `--confidence <FACTOR>` | No | `1.0` | A suggestion must score above the text as written times this, 0 or more; `0` returns the best suggestions whatever they score |
| `--max-errors <N>` | No | `0.5` | The most words a suggestion changes, above 0: from 1, a number; below 1, a share of the words, at least 1 |
| `--separator <TEXT>` | No | a space | What joins an n-gram's words in the field's terms: the shingle filter's `token_separator` |
| `--token-limit <N>` | No | `10` | A text of this many words or more gets no suggestion, 1 to 1000 |
| `--smoothing <JSON>` | No | stupid backoff, `0.4` | How an n-gram the field holds rarely or never gets a probability: the HTTP gateway's `smoothing` object, one of `{"stupid_backoff": {"discount": 0.4}}`, `{"laplace": {"alpha": 0.5}}` and `{"linear_interpolation": {"trigram_lambda": 0.6, "bigram_lambda": 0.3, "unigram_lambda": 0.1}}` |
| `--pre-tag <TAG>`, `--post-tag <TAG>` | No | (none) | The tags around each run of changed words in a suggestion's highlighted text, both or neither |
| `--num-sug <N>` | No | `5` | The most candidates per word, 1 or more |
| `--suggest-mode <MODE>` | No | `when_not_in_index` | When a word gets candidates, as in [`suggest`](#suggest). A word the field holds gets none in `when_not_in_index`, so a real-word error needs `always` |
| `--comparator <ORDER>` | No | `score` | The order of a word's candidates before the most promising are kept: `score` (as Elasticsearch's phrase suggester), `noisy_channel` or `frequency` |
| `--max-edits <N>`, `--min-prefix <N>`, `--max-inspections <N>`, `--accuracy <SCORE>`, `--threshold-frequency <N>`, `--min-query-length <N>`, `--max-query-length <N>`, `--max-query-frequency <N>`, `--string-distance <NAME>` | No | as in [`suggest`](#suggest) | The candidates' checker |
| `--readings` | No | (off) | Also offer each word the terms of the field that read as it does, for a Japanese word typed with the wrong kanji for its reading; the field must record readings (Issue #2019; [Reading Candidates](../laurus/spelling_correction.md#reading-candidates)) |

The settings are those of `PhraseSuggestRequest`, described under
[The Phrase Request](../laurus/spelling_correction.md#the-phrase-request).
The field must be analyzed with a
[`shingle`](schema_format.md#token-filters) filter that emits unigrams;
index the text a second time in that field. With Elasticsearch's example,
"noble warriors" and "nobel prize", and the "ball game" and "bell tower"
of the [language model example](#spell-correction):

```toml
default_fields = ["title"]

[analyzers.words]
tokenizer = { type = "regex" }
token_filters = [{ type = "lowercase" }]

[analyzers.shingles]
tokenizer = { type = "regex" }
token_filters = [
    { type = "lowercase" },
    { type = "shingle", min_shingle_size = 2, max_shingle_size = 3 },
]

[fields.title.Text]
analyzer = "words"

[fields.title_shingles.Text]
analyzer = "shingles"
stored = false
```

```bash
cat > docs.jsonl <<'JSONL'
{"id": "1", "fields": {"title": "noble warriors", "title_shingles": "noble warriors"}}
{"id": "2", "fields": {"title": "nobel prize", "title_shingles": "nobel prize"}}
{"id": "3", "fields": {"title": "ball game", "title_shingles": "ball game"}}
{"id": "4", "fields": {"title": "bell tower", "title_shingles": "bell tower"}}
{"id": "5", "fields": {"title": "bell tower", "title_shingles": "bell tower"}}
{"id": "6", "fields": {"title": "bell tower", "title_shingles": "bell tower"}}
JSONL
laurus create index --schema schema.toml
laurus put docs --file docs.jsonl
```

"noble prize" is a real-word error: "noble" is a word the field holds, so
it gets candidates only with `--suggest-mode always`. `--pre-tag` and
`--post-tag` mark the words changed:

```bash
laurus suggest-phrase "noble prize" --field title_shingles --suggest-mode always --pre-tag '<em>' --post-tag '</em>'
```

```text
╭─────────────┬───────────┬──────────────────────╮
│ Text        │ Score     │ Highlighted          │
├─────────────┼───────────┼──────────────────────┤
│ nobel prize │ 2.7382e-1 │ <em>nobel</em> prize │
╰─────────────┴───────────┴──────────────────────╯
```

Each suggestion is a row, best first; the `Highlighted` column is shown
only with the tags. In the default mode, the same text gets
`No suggestions.`, since both its words are in the field. In JSON, the
object is the one the HTTP gateway's
[`POST /v1/suggest_phrase`](../laurus-server/http_gateway.md#phrase-suggestions)
returns:

```bash
laurus --format json suggest-phrase "noble prize" --field title_shingles --suggest-mode always --pre-tag '<em>' --post-tag '</em>'
```

```json
{
  "suggestions": [
    {
      "highlighted": "<em>nobel</em> prize",
      "score": 0.2738218307495117,
      "text": "nobel prize"
    }
  ]
}
```

A field that is not an indexed Text field, and a setting out of range, are
rejected with the engine's error. A malformed `--smoothing`, a mode,
comparator or string distance name that is not one of those above, and a
`--pre-tag` without `--post-tag` or the reverse are rejected before the
index is opened:

```text
error: invalid value '{}' for '--smoothing <JSON>': smoothing must have exactly one of "stupid_backoff", "laplace" and "linear_interpolation"
```

---

## `repl`

Start an interactive REPL session. See [REPL](repl.md) for details.

```bash
laurus repl [OPTIONS]
```

**Options:**

| Flag | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--max-cache-memory <BYTES>` | `LAURUS_MAX_CACHE_MEMORY` | `536870912` | Memory that the posting lists and the statistics of the terms searched may take for the whole index (`0` for no cache) |
| `--max-filter-cache-memory <BYTES>` | `LAURUS_MAX_FILTER_CACHE_MEMORY` | `134217728` | Memory that the documents filters match may take for the whole index (`0` for no cache) |

`serve` takes the same two options. The other commands open the index anew every
time, so nothing that they cache is used again, and they have no such options.

---

## `serve`

Start the gRPC server (and optionally the HTTP Gateway).

```bash
laurus serve [OPTIONS]
```

For startup options, configuration, and usage examples, see the [laurus-server documentation](../laurus-server.md):

- [Getting Started](../laurus-server/getting_started.md) — startup options and gRPC connection examples
- [Configuration](../laurus-server/configuration.md) — TOML config file, environment variables, and priority rules
- [Hands-on Tutorial](../laurus-server/tutorial.md) — step-by-step walkthrough

---

## `mcp`

Start the [Model Context Protocol](https://modelcontextprotocol.io/) (MCP) server on stdio. The MCP server lets AI assistants such as Claude Code or Claude Desktop drive a running laurus-server through a standard set of tools (`create_index`, `add_document`, `search`, etc.).

```bash
laurus mcp [--endpoint <URL>]
```

**Arguments:**

| Flag | Environment Variable | Required | Description |
| :--- | :--- | :--- | :--- |
| `--endpoint <URL>` | `LAURUS_ENDPOINT` | No | gRPC endpoint of a running laurus-server (e.g. `http://localhost:50051`). If omitted, the server starts without a connection; clients can call the `connect` MCP tool later to attach. |

**Examples:**

```bash
# Start the MCP server pre-connected to a local laurus-server
laurus mcp --endpoint http://localhost:50051

# Start the MCP server without a connection; clients call `connect` first
laurus mcp
```

For the full list of MCP tools exposed by this server and how to wire it into Claude Code or Claude Desktop, see the [laurus-mcp documentation](../laurus-mcp.md).
