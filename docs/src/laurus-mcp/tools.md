# MCP Tools Reference

The laurus MCP server exposes the following tools.

An argument a tool does not take, such as a misspelled `"dryrun"` for `dry_run`, is a tool error that names it, such as ``failed to deserialize parameters: unknown field `dryrun` ...``, and the tool does nothing (Issue #1707). A tool that takes no arguments rejects any. The JSON inside `fusion`, `field_boosts`, `highlight`, `rescore` and `group_by` is read the way the HTTP gateway reads a request body, so a key that `fusion` (with its `rrf` and `weighted_sum`), `highlight`, `rescore` (with its `late_interaction`) or `group_by` does not take is a tool error that names it, such as ``Invalid highlight JSON: unknown key "tags" in highlight (expected "fields", ...)``, and the tool does nothing (Issue #1706). A key set to `null` is the same as one left out, so it is not reported. The keys of `field_boosts` are field names.

## connect

Connect to a running laurus-server gRPC endpoint. Call this before using other
tools if the server was started without the `--endpoint` flag, or to switch to
a different laurus-server at runtime.

### Parameters

| Name | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `endpoint` | string | Yes | gRPC endpoint URL (e.g. `http://localhost:50051`) |

### Example

```text
Tool: connect
endpoint: "http://localhost:50051"
```

Result: `Connected to laurus-server at http://localhost:50051.`

---

## create_index

Create a new search index with the provided schema.

### Parameters

| Name | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `schema_json` | string | Yes | Schema definition as a JSON string |

### Schema JSON format

FieldOption uses serde's externally-tagged representation where the variant name is the key:

```json
{
  "dynamic_field_policy": "Dynamic",
  "fields": {
    "title":     { "Text":    { "indexed": true, "stored": true } },
    "body":      { "Text":    {} },
    "score":     { "Float":   {} },
    "count":     { "Integer": {} },
    "active":    { "Boolean": {} },
    "created":   { "DateTime": {} },
    "embedding": { "Hnsw":    { "dimension": 384 } }
  }
}
```

The optional `dynamic_field_policy` key controls how fields that appear in
ingested documents but are absent from the schema are handled. Accepted
values: `"Strict"`, `"Dynamic"` (default), `"Ignore"`. **Warning**: under
`"Dynamic"`, integer fields silently truncate incoming float values
(`3.14` → `3`); use `"Strict"` to reject such mismatches. See
[Schema & Fields](../concepts/schema_and_fields.md#dynamic-schema) for the
full behaviour matrix.

The JSON is read by the types `schema.toml` is read by, so a key that a
table does not declare, such as a misspelled `"indexd"`, is an error that
names the key, as in ``Failed to parse schema JSON: unknown field `indexd` ...``,
and no index is created (Issue #1700). The same holds for the
`field_option_json` of `add_field` and `update_field`.

### Example

```text
Tool: create_index
schema_json: {"fields": {"title": {"Text": {}}, "body": {"Text": {}}}}
```

Result: `Index created successfully at /path/to/index.`

A schema with a `Geo3d` field for 3D ECEF positions:

```json
{
  "fields": {
    "title":    { "Text":  { "indexed": true, "stored": true } },
    "position": { "Geo3d": { "indexed": true, "stored": true } }
  }
}
```

See [3D Geographic Search (ECEF)](../concepts/geo3d.md) for the coordinate system; `Geo3d` is queryable via the `geo3d_distance` / `geo3d_bbox` / `geo3d_nearest` / `geo3d_polyline` / `geo3d_polygon` DSL forms (see the **search** tool below).

---

## add_field

Add a new field to the index.

### Parameters

| Name | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `name` | string | Yes | The field name |
| `field_option_json` | string | Yes | Field configuration as JSON |

### Example

```json
{
  "name": "category",
  "field_option_json": "{\"Text\": {\"indexed\": true, \"stored\": true}}"
}
```

Result: `{"fields":["title","category","embedding"],"message":"Field 'category' added successfully."}`

`fields` lists the field names of the schema after the change, in no
particular order.

---

## delete_field

Remove a field from the index schema. A lexical field's data is discarded from every segment, which takes time
in proportion to the index. A vector field's files stay until a field with
the same name is added again. Per-field analyzers and embedders are
unregistered. A field added again with the same name starts empty (see
[Removing a Field](../concepts/schema_and_fields.md#removing-a-field)).

### Parameters

| Name | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `name` | string | Yes | The name of the field to remove |

### Example

```json
{
  "name": "category"
}
```

Result: `{"fields":["embedding","title"],"message":"Field 'category' deleted successfully."}`

---

## update_field

Change an existing field's type or options. The change is classified as
`metadata_only` (no existing data is affected; always applied), `reindex`
(the field is rebuilt from the data already in the index) or `destructive`
(the field's existing data is discarded); see
[Changing a Field](../concepts/schema_and_fields.md#changing-a-field) for the
rules. A `reindex` or `destructive` change is rejected unless `reindex` is
`true`.

### Parameters

| Name | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `name` | string | Yes | The field to change; it must already exist |
| `field_option_json` | string | Yes | The field's new configuration as JSON, in the same format as `add_field` |
| `reindex` | boolean | No | Apply a `reindex` or `destructive` change (default: `false`) |
| `dry_run` | boolean | No | Classify the change without applying anything (default: `false`) |

`field_option_json` replaces the field's whole option: a key left out gets
its default value, not the field's current one. For an `Hnsw`, `Flat` or
`MultiVector` field this includes `dimension`, which defaults to `128`.

### Example

For an `embedding` field created as `{"Hnsw": {"dimension": 384}}`:

```json
{
  "name": "embedding",
  "field_option_json": "{\"Hnsw\": {\"dimension\": 384, \"m\": 32}}",
  "dry_run": true
}
```

Result: `{"classification":"reindex","fields":["title","embedding"],"message":"Dry run: change to field 'embedding' classified."}`

The same call without `dry_run` is a tool error, because the change needs
`reindex`:

```text
Failed to update field: code: 'Client specified an invalid argument', message: "Invalid argument: updating field 'embedding' requires rebuilding or discarding existing data (classified as Reindex); enable `reindex` to proceed"
```

With `"reindex": true` in place of `"dry_run": true`, the change is applied:

Result: `{"classification":"reindex","fields":["title","embedding"],"message":"Field 'embedding' updated successfully."}`

The result lists the field names, not the schema; call `get_schema` to see
the field's new option.

---

## get_stats

Get statistics for the current search index, including document count and vector field information.

### Parameters

None.

### Result

```json
{
  "document_count": 42,
  "vector_fields": {
    "embedding": {
      "vector_count": 42,
      "dimension": 384
    }
  }
}
```

`vector_fields` is a map keyed by field name; each entry reports the number of indexed vectors and the field's configured dimension.

---

## get_schema

Get the current index schema, including all field definitions and their configurations.

### Parameters

None.

### Result

```json
{
  "fields": {
    "title": { "Text": { "indexed": true, "stored": true } },
    "body": { "Text": {} },
    "embedding": { "Hnsw": { "dimension": 384 } }
  },
  "default_fields": ["title", "body"]
}
```

---

## put_document

Put (upsert) a document into the index. If a document with the same ID already exists, all its chunks are deleted before the new document is indexed. Call `commit` after adding documents.

### Parameters

| Name | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `id` | string | Yes | External document identifier |
| `fields` | object | Yes | Document fields as a JSON object |

### Example

```text
Tool: put_document
id: "doc-1"
fields: {"title": "Hello World", "body": "This is a test document."}
```

Result: `Document 'doc-1' put (upserted). Call commit to persist changes.`

**Example with a Geo3d value:**

```text
Tool: put_document
id: "drone-1"
fields: {"title": "Drone over Tokyo", "position": {"x": -3955182.0, "y": 3350553.0, "z": 3700276.0}}
```

The MCP server accepts a 3D ECEF point as a JSON object with `x`, `y`, `z` keys (meters) — the same shape the HTTP gateway and laurus-cli accept (see [JSON Field Value Inference](../laurus-server/http_gateway.md#json-field-value-inference)).

---

## add_document

Add a document as a new chunk to the index. Unlike `put_document`, this appends without deleting existing documents with the same ID. Useful for splitting large documents into chunks. Call `commit` after adding documents.

### Parameters

| Name | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `id` | string | Yes | External document identifier |
| `fields` | object | Yes | Document fields as a JSON object |

### Example

```text
Tool: add_document
id: "doc-1"
fields: {"title": "Hello World - Part 2", "body": "This is a continuation."}
```

Result: `Document 'doc-1' added as chunk. Call commit to persist changes.`

---

## put_documents

Put (upsert) many documents in one call. Entries are applied sequentially, in input order, with one WAL fsync for the whole batch — much faster than calling `put_document` per document. Duplicate IDs within one batch dedup (the last occurrence wins). Call `commit` afterwards.

### Parameters

| Name | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `documents` | array | Yes | Array of `{"id": "...", "fields": {...}}` entries; each entry's `fields` has the same shape as `put_document`'s |

### Example

```text
Tool: put_documents
documents: [
  {"id": "doc-1", "fields": {"title": "Hello"}},
  {"id": "doc-2", "fields": {"title": "World"}}
]
```

Result: `2 documents put (upserted). Call commit to persist changes.`

A failure aborts at the offending entry without rolling back the already-applied prefix, so retrying the batch (or its suffix) is idempotent.

---

## add_documents

Add many documents as new chunks in one call. Unlike `put_documents`, existing documents are never deleted, so repeating an ID adds multiple chunks of the same logical document. One WAL fsync covers the whole batch. Call `commit` afterwards.

### Parameters

Same as `put_documents`.

### Example

```text
Tool: add_documents
documents: [
  {"id": "doc-1", "fields": {"title": "Part 1"}},
  {"id": "doc-1", "fields": {"title": "Part 2"}}
]
```

Result: `2 documents added as chunks. Call commit to persist changes.`

---

## get_documents

Retrieve all stored documents (including chunks) by external ID.

### Parameters

| Name | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `id` | string | Yes | External document identifier |

### Result

```json
{
  "id": "doc-1",
  "documents": [
    { "fields": { "title": "Hello World", "body": "This is a test document." } }
  ]
}
```

---

## delete_documents

Delete all documents and chunks sharing the given external ID from the index. Call `commit` after deletion.

### Parameters

| Name | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `id` | string | Yes | External document identifier |

Result: `Documents 'doc-1' deleted. Call commit to persist changes.`

---

## commit

Commit pending changes to disk. Must be called after `put_document`, `add_document`, or `delete_documents` to make changes searchable and durable.

### Parameters

None.

Result: `Changes committed successfully.`

---

## search

Search documents using the laurus unified query DSL. Supports lexical search, vector search, and hybrid search in a single query string.

### Parameters

| Name | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `query` | string | Yes | Search query in laurus unified query DSL |
| `limit` | integer | No | Maximum results (default: 10). `offset + limit` must not exceed the server's `max_result_window` (default 10,000) |
| `offset` | integer | No | Results to skip for pagination (default: 0) |
| `fusion` | string | No | Fusion algorithm as JSON (for hybrid search; see [Value types](#value-types)) |
| `field_boosts` | string | No | Per-field boost factors as JSON (see [Value types](#value-types)) |
| `highlight` | string | No | Highlighted fragments per field, as JSON (see [Highlight example](#highlight-example) and [Value types](#value-types)) |
| `rescore` | string | No | Late-interaction rescore of the top results, as JSON (see [Rescore example](#rescore-example)) |
| `group_by` | string | No | Group the results by a field's value, as JSON; `limit` and `offset` then count groups (see [Group by example](#group-by-example)) |
| `track_total_hits` | integer or boolean | No | Count the matching documents and return the count as `total_hits`: an integer `n` counts exactly up to `n` matches, `true` every match, and `false` (the default) none. A value, not a JSON string (see [Total hits example](#total-hits-example)) |
| `spell_correction` | object | No | Correct the spelling of the query when the search finds few documents, and return what was found as `spell_correction`. An object, not a JSON string; `{}` for the defaults (see [Spell correction example](#spell-correction-example)) |
| `sort_by` | object | No | Sort the results of a lexical query by a field, or by the distance from a `center`, instead of by score. An object, not a JSON string (see [Sort by example](#sort-by-example)) |
| `distance` | object | No | Return with each result its `distance` in meters from a `center`, for any kind of query, without ordering the results by it. An object, not a JSON string (see [Sort by example](#sort-by-example)) |
| `allow_partial_results` | boolean | No | Return what the search collected when the server's time limit cuts it, instead of an error (Issue #1980): the result then has `"partial": true` and a `partial_reason` naming the limit and the stage, and its `total_hits`, if asked, is a lower bound when the cut stopped the count. Such a search stops at 90% of the server's `search_timeout_ms`; the call still fails at the full limit when its work is not done by then, such as while an embedding is awaited. A stage whose partial work would give wrong hits, such as a filter or a term expansion, gives none. Defaults to `false` |

### Query DSL examples

#### Lexical search

| Query | Description |
| :--- | :--- |
| `hello` | Term search across default fields |
| `title:hello` | Field-scoped term search |
| `title:hello AND body:world` | Boolean AND |
| `"exact phrase"` | Phrase search |
| `roam~2` | Fuzzy search (edit distance 2) |
| `count:[1 TO 10]` | Range search |
| `title:helo~1` | Fuzzy field search |

#### 3D geographic search

| Query | Description |
| :--- | :--- |
| `position:geo3d_distance(x, y, z, distance_m)` | Sphere with center `(x, y, z)` and maximum distance in meters |
| `position:geo3d_bbox(min_x, min_y, min_z, max_x, max_y, max_z)` | 3D axis-aligned bounding box |
| `position:geo3d_nearest(x, y, z, k)` | The `k` documents nearest to `(x, y, z)`, of those that match the other clauses of the query |
| `position:geo3d_polyline((x, y, z, ...), distance_m)` | Within `distance_m` meters of the straight segments through the vertices `(x, y, z)`, in order |
| `position:geo3d_polygon((x, y, z, ...), (x, y, z, ...), ...)` | Direction from the Earth's center inside the polygon, whatever the height: the exterior's vertices `(x, y, z)` first, then each hole's |

`position` is the field name; substitute the actual `Geo3d`-typed field declared in your schema. See [Query DSL → 3D Geographic Queries](../concepts/query_dsl.md#3d-geographic-queries-geo3d_) for the full DSL syntax.

#### Vector search

| Query | Description |
| :--- | :--- |
| `content:"cute kitten"` | Vector search on a field (field must be a vector field in schema) |
| `content:python` | Vector search with unquoted text |
| `content:"cute kitten"^0.8` | Vector search with weight/boost |
| `a:"cats" b:"dogs"^0.5` | Multiple vector queries |

A weight (`^`) too large for a 32-bit float is an error, returned before
any clause is embedded (Issue #1552).

#### Hybrid search

| Query | Description |
| :--- | :--- |
| `title:hello content:"cute kitten"` | Lexical + vector (OR/union — results from either) |
| `title:hello +content:"cute kitten"` | Lexical + vector (AND/intersection — only results in both) |
| `+title:hello +content:"cute kitten"` | Both required (AND); `+` on lexical field = required clause |
| `title:hello AND body:world content:"cats"^0.8` | Boolean lexical + weighted vector |

### Fusion algorithm examples

```json
{"rrf": {"k": 60.0}}
```

```json
{"weighted_sum": {"lexical_weight": 0.7, "vector_weight": 0.3}}
```

`k` must be at least `0`, and each weight between `0` and `1` with at least
one greater than `0`. The server rejects any other value, and the tool
returns its error (Issue #1540).

### Field boosts example

```json
{"title": 2.0, "body": 1.0}
```

Each boost must be at least `0` (`-0` is rejected). The server rejects any
other boost, and the tool returns its error (Issue #1540).

### Highlight example

`highlight` requests highlighted fragments per field (Issue #1134),
following this tool's lexical query — a vector-only query produces no
highlights, and only `stored: true` text fields can be highlighted. The
shorthand form is just a field list:

```json
["body"]
```

The full object form adds `HighlightConfig` knobs — `max_fragments`,
`fragment_size`, `tag`, `css_class`, `require_field_match`,
`max_analyzed_chars`, `return_entire_field_if_no_highlight`:

```json
{"fields": ["body"], "max_fragments": 2, "tag": "em"}
```

### Value types

`fusion`, `field_boosts` and `highlight` take the same JSON as in the HTTP
gateway's [search](../laurus-server/http_gateway.md#search) (Issue #1523):

- `fusion` takes exactly one of `rrf` (`{"k": 60}`) and `weighted_sum`
  (`{"lexical_weight": 0.5, "vector_weight": 0.5}`), each an object whose
  numbers default to the values shown.
- Each boost of `field_boosts` is a number.
- In `highlight`, the field names are strings, `max_fragments` and
  `fragment_size` integers between `0` and `4294967295`,
  `max_analyzed_chars` an integer between `0` and `18446744073709551615`,
  `require_field_match` and `return_entire_field_if_no_highlight` `true` or
  `false`, and `tag` and `css_class` strings.

`null` is the same as omitting a key. To leave out a whole parameter, omit
it: the string `null` is a tool error, while the HTTP gateway reads a `null`
`fusion`, `field_boosts` or `highlight` as omitted. A value of another type,
or an integer out of its range, is a tool error naming the key, and nothing
is searched.
For example, the `highlight` `{"fields": ["body"], "max_fragments": "1"}`
returns:

```text
Invalid highlight JSON: highlight: max_fragments must be an integer between 0 and 4294967295
```

A laurus-mcp older than this fix read such a value as omitted, so
`{"rrf": {"k": "1"}}` used `k` 60 and `{"title": "2"}` boosted nothing. It
also dropped a field name that was not a string, wrapped a `max_fragments` or
`fragment_size` above `4294967295` (`4294967297` became `1`), and used `rrf`
when both algorithms were set.

Unlike the HTTP gateway, a `highlight` must name at least one field: `[]`,
`{}` and `{"fields": []}` are a tool error, not a request for no
highlighting.

### Rescore example

`rescore` reorders the top `window_size` results (default 100) with
late interaction over a `MultiVector` field (Issue #1351). A rescored
result's `score` is its late-interaction (MaxSim) score. The query is text,
embedded by the field's token-level embedder (a `candle_colbert` one):

```json
{"late_interaction": {"field": "body_colbert", "text": "how do lifetimes work"}}
```

or the query's token vectors:

```json
{"window_size": 50, "late_interaction": {"field": "body_colbert", "vectors": [[0.1, 0.2], [0.3, 0.4]]}}
```

A malformed `rescore` is a tool error. `search_batch` has no `rescore`
parameter. See [Late-Interaction Rescore](../concepts/search/vector_search.md#late-interaction-rescore).

### Group by example

`group_by` groups the results by a field's value (Issue #1297): each result
is a group's best hit, its `inner_hits` hold the group's next best hits, and
its `group_key` the shared value. Chunks added under one id share `_id`, so
grouping by it returns each document once, with up to `group_size - 1` more
of its chunks (`group_size` defaults to 1, at most 100):

```json
{"field": "_id", "group_size": 2}
```

With three chunks added as `manual` and one as `faq`, the query `body:rust`
returns:

```json
{"results":[{"fields":{"body":"Rust ownership rules for Rust programs"},"group_key":"manual","id":"manual","inner_hits":[{"fields":{"body":"Borrowing in Rust"},"group_key":"manual","id":"manual","score":0.012359549291431904}],"score":0.012571428902447224},{"fields":{"body":"Why Rust has no garbage collector"},"group_key":"faq","id":"faq","score":0.010891089215874672}]}
```

The field may also be a single-valued, stored `Text`, `Integer`, `Float`,
`Boolean` or `DateTime` field. A malformed `group_by` is a tool error. See
[Result Grouping](../concepts/search/result_grouping.md).

### Total hits example

`track_total_hits` counts the matching documents beyond the page
(Issue #1472), with the values of the HTTP gateway's
[`track_total_hits`](../laurus-server/http_gateway.md#search-with-a-total-hit-count):
an integer `n` counts exactly up to `n` matches, `true` every match, and
`false`, as without it, none. Unlike `fusion` or `group_by`, it is a JSON
value, not a string. The result then gains `"total_hits"`, whose
`"relation"` is `"eq"` for an exact count and `"gte"` for a lower bound.
With the four chunks of the [group by example](#group-by-example), three of
which contain "rust", `{"query": "body:rust", "limit": 1, "track_total_hits": 2}`
returns:

```json
{"results":[{"fields":{"body":"Rust ownership rules for Rust programs"},"id":"manual","score":0.012571428902447224}],"total_hits":{"relation":"gte","value":2}}
```

With `true`, the total is `{"relation":"eq","value":3}`. Counting has a cost,
so ask for no more than you need; what the total counts for a vector, hybrid
or grouped search is described in
[Total hits](../laurus/engine.md#total-hits). A value other than an integer
or a boolean, such as `"1000"`, is a tool error:

```text
track_total_hits must be true, false or an integer between 0 and 18446744073709551615
```

### Spell correction example

`spell_correction` corrects the spelling of the query when the search finds
few documents (Issue #1960), with the keys and defaults of the HTTP
gateway's
[`spell_correction`](../laurus-server/http_gateway.md#search-with-spell-correction):
when the search's total is below `suggest_below` (10 by default), each word
of the query gets suggestions from the terms of its field, and the query
with its words replaced by them (a collation) is searched to see that it
finds documents: by default once, with the best suggestion of each word, and
with `max_collation_tries` and `max_collations`, the next combinations, best
first (Issue #1991). Below `replace_below` (0 by default, never), the results
are the first collation's. `break_words` also splits a word into two terms
("icecream" into `"ice cream"`, a phrase in the collation) and `combine_words`
joins two adjacent words into one ("ice cream" into "icecream"); both are
false by default (Issue #1998). `language_model`, an object with a `field`
of shingles, tries the collations in the order of an n-gram language
model's score over that field instead of Solr's rank, so that of two
suggestions for a word the one the next word fits comes first; its other
keys are the [`suggest_phrase`](#suggest_phrase) tool's `smoothing`,
`real_word_error_likelihood`, `gram_size` and `separator`, `max_errors`
(every word by default) (Issue #2004), and `confidence`, which tries a
collation only when it scores above the query as written times it (no
bound by default, 1 with `readings`). `readings`, with a
`language_model`, also suggests each word the terms of its field that read
as it does, for a Japanese word typed with the wrong kanji for its reading,
on a field that records readings (false by default, Issue #2019; see
[Reading Candidates](../laurus/spelling_correction.md#reading-candidates)).
The other keys are the
[`suggest`](#suggest) tool's settings, but for `num_sug`, whose default
is 1. Like `track_total_hits`, it is a JSON value, an object, not a string; `{}`
corrects with the defaults. Over the chunks of the
[group by example](#group-by-example),
`{"query": "body:ownrship body:ruls", "spell_correction": {}}` returns:

```json
{"results":[],"spell_correction":{"collations":[{"corrections":[{"end_offset":13,"start_offset":5,"token":"ownrship","word":"ownership"},{"end_offset":23,"start_offset":19,"token":"ruls","word":"rules"}],"query":"body:ownership body:rules"}],"replaced":false,"suggestions":[{"end_offset":13,"field":"body","start_offset":5,"suggestions":[{"freq":1,"score":0.875,"word":"ownership"}],"token":"ownrship"},{"end_offset":23,"field":"body","start_offset":19,"suggestions":[{"freq":1,"score":0.75,"word":"rules"}],"token":"ruls"}]}}
```

`suggestions` has one entry per word checked, in the order of the query,
with its `field` and its byte offsets in the query, in the shape of the
`suggest` tool's tokens. `collations` holds the collations that found
documents, best first, `[]` when none did, each with its `query`, its
`total_hits` when `track_total_hits` asked for a total, and the
`corrections` of its words. `replaced` tells whether the results are the
first collation's; with `{"replace_below": 1}`, they are.

With `{"num_sug": 2, "max_collation_tries": 4, "max_collations": 3}`, the
combinations of the words' suggestions are tried best first, and each that
finds documents is returned (Issue #1991):

```json
{"results":[],"spell_correction":{"collations":[{"corrections":[{"end_offset":13,"start_offset":5,"token":"ownrship","word":"ownership"},{"end_offset":23,"start_offset":19,"token":"ruls","word":"rules"}],"query":"body:ownership body:rules"},{"corrections":[{"end_offset":13,"start_offset":5,"token":"ownrship","word":"ownership"},{"end_offset":23,"start_offset":19,"token":"ruls","word":"rust"}],"query":"body:ownership body:rust"}],"replaced":false,"suggestions":[{"end_offset":13,"field":"body","start_offset":5,"suggestions":[{"freq":1,"score":0.875,"word":"ownership"}],"token":"ownrship"},{"end_offset":23,"field":"body","start_offset":19,"suggestions":[{"freq":1,"score":0.75,"word":"rules"},{"freq":3,"score":0.5,"word":"rust"}],"token":"ruls"}]}}
```

Over the index of the HTTP gateway's
[phrase suggestions example](../laurus-server/http_gateway.md#phrase-suggestions),
where "bxll" gets "bell", in three documents, before "ball", in one,
`{"query": "bxll game", "spell_correction": {"num_sug": 2, "max_collations": 2, "max_collation_tries": 2, "language_model": {"field": "title_shingles"}}}`
returns "ball game" first, which `title_shingles` holds, and "bell game"
after it (Issue #2004):

```json
{"results":[{"fields":{"title":"ball game"},"id":"3","score":1.2992830276489258}],"spell_correction":{"collations":[{"corrections":[{"end_offset":4,"start_offset":0,"token":"bxll","word":"ball"}],"query":"ball game"},{"corrections":[{"end_offset":4,"start_offset":0,"token":"bxll","word":"bell"}],"query":"bell game"}],"replaced":false,"suggestions":[{"end_offset":4,"field":"title","start_offset":0,"suggestions":[{"freq":3,"score":0.75,"word":"bell"},{"freq":1,"score":0.75,"word":"ball"}],"token":"bxll"},{"end_offset":9,"field":"title","start_offset":5,"suggestions":[],"token":"game"}]}}
```

A value that is not an object, such as the string `"{}"`, is a tool error:

```text
spell_correction must be an object
```

### Sort by example

`sort_by` sorts the results of a lexical query instead of ranking them by
score (Issue #2143), with the keys of the HTTP gateway's
[`lexical_params.sort_by`](../laurus-server/http_gateway.md#search-sorted-by-a-field).
Like `track_total_hits`, it is a JSON value, an object, not a string. By the
value of `_id` or a stored field, the newest first:

```json
{"field": "opened", "order": "desc"}
```

A document without a value of the field comes last, in both orders.

With a `center`, it sorts by the distance of a `Geo` or `Geo3d` field's
points from it, nearest first unless `order` is `desc`. `center` is `lat` and
`lon` in degrees for a `Geo` field, or `x`, `y` and `z` in meters for a
`Geo3d` one:

```json
{"field": "location", "center": {"lat": 35.6812, "lon": 139.7671}}
```

Each result then has its `"distance"`, in meters. A document with several
points is as far as its closest one, and one without a point comes last in
both orders and has no `"distance"`. With four cafes, the query
`category:cafe` returns:

```json
{"results":[{"distance":209.49688969506573,"fields":{"category":"cafe","location":{"lat":35.682,"lon":139.765},"opened":2015},"id":"marunouchi","score":0.009999999776482582},{"distance":1073.2472049841074,"fields":{"category":"cafe","location":{"lat":35.6717,"lon":139.765},"opened":2023},"id":"ginza","score":0.009999999776482582},{"distance":3774.7006110803723,"fields":{"category":"cafe","location":{"lat":35.7141,"lon":139.7774},"opened":2019},"id":"ueno","score":0.009999999776482582},{"fields":{"category":"cafe","opened":2021},"id":"online","score":0.009999999776482582}]}
```

`distance` takes the same `field` and `center` and returns the distances
without sorting by them, for a vector or a hybrid query too. With both, the
results have the distance that `distance` asks for. `sort_by` does not work
with a vector or a hybrid query, whose results are ordered by score: it is a
tool error there, and so is one of a field that is unknown, not stored or of
vectors, or of a `Geo` or `Geo3d` field without a `center`:

```text
Search failed: code: 'Client specified an invalid argument', message: "Invalid argument: sort_by: field 'location' holds points, which have no order of their own; give a center to sort by their distance from it"
```

See [Sorting by Distance](../concepts/search/lexical_search.md#sorting-by-distance)
for the rules, and for when `geo_nearest` is the better choice.

### Result

Each result gains a `"distance"` when `distance` or a `sort_by` with a
`center` was given and the document has a point, and a `"highlights"` object
when `highlight` was requested and at least one field actually highlighted,
and the object gains
`"total_hits"` when `track_total_hits` asked for it,
`"spell_correction"` when `spell_correction` asked for one, and
`"partial": true` with `"partial_reason"` when the server's time limit cut
a search that allowed partial results:

```json
{
  "results": [
    {
      "id": "doc-1",
      "score": 3.14,
      "fields": { "title": "Hello World", "body": "..." },
      "highlights": { "body": ["<em>Hello</em> World"] }
    },
    {
      "id": "doc-2",
      "score": 1.57,
      "fields": { "title": "Hello Again", "body": "..." }
    }
  ]
}
```

---

## search_batch

Execute multiple independent searches in a single round trip. All queries
run in parallel on the server; the same `limit`, `offset`, `highlight`,
`group_by`, `track_total_hits`, `spell_correction`, `sort_by`, `distance` and
`allow_partial_results` apply to every query.
Useful for agents
issuing several sub-queries per turn.

### Parameters

| Name | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `queries` | array of string | Yes | Query strings, each in the laurus unified query DSL (same syntax as `search`) |
| `limit` | integer | No | Maximum results per query (default: 10). `offset + limit` must not exceed the server's `max_result_window` (default 10,000) |
| `offset` | integer | No | Results to skip per query for pagination (default: 0) |
| `highlight` | string | No | Highlighted fragments per field, as JSON — same format and [value types](#value-types) as `search`'s `highlight`, applied identically to every query |
| `group_by` | string | No | Group each query's results by a field's value, as JSON — same format as `search`'s `group_by`, applied identically to every query |
| `track_total_hits` | integer or boolean | No | Count each query's matching documents — same values as `search`'s `track_total_hits`, applied identically to every query |
| `spell_correction` | object | No | Correct the spelling of each query — same object as `search`'s `spell_correction`, applied identically to every query; each entry of `batch` then has its own `"spell_correction"` |
| `sort_by` | object | No | Sort each query's results — same object as `search`'s `sort_by`, applied identically to every query, so one vector or hybrid query fails the batch |
| `distance` | object | No | Return the distance of each query's results from a point — same object as `search`'s `distance`, applied identically to every query |
| `allow_partial_results` | boolean | No | Let each query return partial results — same value as `search`'s `allow_partial_results`, applied identically to every query; each entry of `batch` then has its own `"partial"` mark |

### Result

The `batch` array preserves input order: `batch[i]` is the result set for
`queries[i]`. With `track_total_hits`, each entry has its own
`"total_hits"`; for `["body:rust", "body:garbage"]` over the chunks of the
[group by example](#group-by-example), with `"limit": 1` and
`"track_total_hits": true`:

```json
{"batch":[{"results":[{"fields":{"body":"Rust ownership rules for Rust programs"},"id":"manual","score":0.012571428902447224}],"total_hits":{"relation":"eq","value":3}},{"results":[{"fields":{"body":"Why Rust has no garbage collector"},"id":"faq","score":0.9227996468544006}],"total_hits":{"relation":"eq","value":1}}]}
```

Without it:

```json
{
  "batch": [
    {
      "results": [
        { "id": "doc-1", "score": 3.14, "fields": { "title": "Hello World" } }
      ]
    },
    {
      "results": [
        { "id": "doc-2", "score": 2.71, "fields": { "title": "Vector Search" } }
      ]
    }
  ]
}
```

A query the server rejects fails the whole batch, and the tool error names
it by its position in `queries`, as the server's
[`SearchBatch`](../laurus-server/grpc_api.md#searchbatch) does
(Issue #1553). For `["body:rust", "nosuch:rust"]`:

```text
Batch search failed: code: 'Client specified an invalid argument', message: "queries[1]: Invalid argument: query references unknown field(s) [\"nosuch\"]; declare them in the schema or check for typos"
```

---

## suggest

Suggest spelling corrections for each word of a text from the terms of an
indexed Text field, as Elasticsearch's term suggester does (Issue #1945).
The text is analyzed with the field's analyzer, and each token gets its
suggestions from the committed index; see
[Suggestions for a Text](../laurus/spelling_correction.md#suggestions-for-a-text).
Useful to correct a query's words before searching it, or to offer "did you
mean" when a search finds little.

### Parameters

The parameters are the keys of the HTTP gateway's
[`POST /v1/suggest`](../laurus-server/http_gateway.md#spelling-suggestions)
body, read by the same parser, and plain values rather than JSON strings.
One left out keeps its default; see
[The Request](../laurus/spelling_correction.md#the-request). As for every
tool, the arguments are first read into the tool's parameters, so an
argument the tool does not take is a tool error even when it is `null`,
where the gateway ignores it, and so is a value of the wrong type.

| Name | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `field` | string | Yes | The indexed Text field whose analyzer analyzes `text` and whose terms are suggested. Not `_id` |
| `text` | string | Yes | The text to correct |
| `num_sug` | integer | No | The most suggestions per token, 1 or more (default: 5) |
| `suggest_mode` | string | No | When a token gets suggestions: `when_not_in_index` (the default; only a token no document holds), `more_popular` (only words more documents hold than hold the token) or `always` |
| `max_edits` | integer | No | The most edits between a suggestion and the token, 1 or 2 (default: 2) |
| `min_prefix` | integer | No | How many leading code points a suggestion shares with the token (default: 1) |
| `max_inspections` | integer | No | How many candidates are kept for each suggestion asked for, 1 or more (default: 5) |
| `accuracy` | number | No | The least score of a suggestion, by `string_distance` (`1 - edits / length` by default) (default: 0.5) |
| `threshold_frequency` | number | No | How many documents a suggestion must be in: from 1 up, a whole number it must be in more than; below 1, a fraction of the documents (default: 0) |
| `min_query_length` | integer | No | The shortest token, in code points, that gets suggestions (default: 4) |
| `max_query_length` | integer | No | The longest token, in code points, that gets suggestions, at least `min_query_length` (no limit by default) |
| `max_query_frequency` | number | No | The most documents that can hold a token that gets suggestions: from 1 up, a whole number; below 1, a fraction of the documents (default: 0.01) |
| `comparator` | string | No | The order of the suggestions: `noisy_channel` (the default; by a noisy-channel score of the document frequency and the edits), `score` (by score, then document frequency; Lucene's default) or `frequency` (by document frequency, then score) |
| `string_distance` | string | No | The string distance that scores the candidates (Issue #1994): `internal` (the default; `1 - edits / length`, the length being the shorter in code points), `damerau_levenshtein` (the same values), `levenshtein` (`1 - edits / length`, the length being the longer in UTF-16 code units, a swap two edits), `jaro_winkler` or `ngram`, as Elasticsearch's `string_distance` ([String Distances](../laurus/spelling_correction.md#string-distances)) |

### Result

The JSON the HTTP gateway returns: one entry per token, with its field, its
byte offsets in the text and its suggestions, best first. For
`{"field": "body", "text": "Rust ownrship ruls"}` over the chunks of the
[group by example](#group-by-example):

```json
{"tokens":[{"end_offset":4,"field":"body","start_offset":0,"suggestions":[],"token":"rust"},{"end_offset":13,"field":"body","start_offset":5,"suggestions":[{"freq":1,"score":0.875,"word":"ownership"}],"token":"ownrship"},{"end_offset":18,"field":"body","start_offset":14,"suggestions":[{"freq":1,"score":0.75,"word":"rules"},{"freq":3,"score":0.5,"word":"rust"}],"token":"ruls"}]}
```

"rust" is in the index, so in the default mode it gets none. A mode,
comparator or string distance name the parser does not know is a tool
error naming the parameter, before the server is asked:

```text
suggest_mode: unknown suggest mode "missing", expected one of: when_not_in_index, more_popular, always
```

A field that is not an indexed Text field, and a value the engine rejects,
are the server's error:

```text
Suggest failed: code: 'Client specified an invalid argument', message: "Invalid argument: suggest: field '_id' holds the document ids; suggestions come from the words of a Text field"
```

---

## suggest_phrase

Suggest corrections of a whole text from an indexed Text field analyzed
with shingles, as Elasticsearch's phrase suggester does (Issue #2004). Each
word's candidates come from the field's terms, and each combination of them
is scored by how likely each word was written for its candidate and how
likely the candidates follow each other in the field, so that of two
candidates the one that fits the next word wins; see
[Phrase Suggestions](../laurus/spelling_correction.md#phrase-suggestions).
Useful to correct a misspelling that is itself a word ("noble prize" for
"nobel prize"), which the `suggest` tool, checking each word alone, cannot
tell from a correct word.

### Parameters

The parameters are the keys of the HTTP gateway's
[`POST /v1/suggest_phrase`](../laurus-server/http_gateway.md#phrase-suggestions)
body, read by the same parser, and plain values rather than JSON strings;
`smoothing` is an object. One left out keeps its default; see
[The Phrase Request](../laurus/spelling_correction.md#the-phrase-request).
As for every tool, the arguments are first read into the tool's
parameters, so an argument the tool does not take is a tool error even when
it is `null`, where the gateway ignores it, and so is a value of the wrong
type.

| Name | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `field` | string | Yes | The indexed Text field whose terms give the candidates and the n-gram frequencies, analyzed with a shingle filter that emits unigrams; `text` is analyzed with its analyzer |
| `text` | string | Yes | The text to correct |
| `size` | integer | No | The most suggestions returned, 1 to 100 (default: 5) |
| `gram_size` | integer | No | The largest n-gram scored, 1 or more (default: the field's shingle filter's `max_shingle_size`, or 1 without one) |
| `real_word_error_likelihood` | number | No | The channel score of a word kept as written, above 0 (default: 0.95) |
| `confidence` | number | No | A suggestion must score above the text as written times this, 0 or more; `0` returns the best suggestions whatever they score (default: 1.0) |
| `max_errors` | number | No | The most words a suggestion changes, above 0: from 1, a number; below 1, a share of the words, at least 1 (default: 0.5) |
| `separator` | string | No | What joins an n-gram's words in the field's terms: the shingle filter's `token_separator` (default: a space) |
| `token_limit` | integer | No | A text of this many words or more gets no suggestion, 1 to 1000 (default: 10) |
| `smoothing` | object | No | How an n-gram the field holds rarely or never gets a probability: one of `{"stupid_backoff": {"discount": 0.4}}` (the default), `{"laplace": {"alpha": 0.5}}` and `{"linear_interpolation": {"trigram_lambda": 0.6, "bigram_lambda": 0.3, "unigram_lambda": 0.1}}`, the lambdas summing to 1 |
| `pre_tag`, `post_tag` | string | No | The tags around each run of changed words in a suggestion's `highlighted`, both or neither (no `highlighted` by default) |
| `num_sug` | integer | No | The most candidates per word, 1 or more (default: 5) |
| `suggest_mode` | string | No | When a word gets candidates: `when_not_in_index` (the default), `more_popular` or `always`, as the `suggest` tool's. A word the field holds gets none in `when_not_in_index`, so a real-word error needs `always` |
| `comparator` | string | No | The order of a word's candidates before the most promising are kept: `score` (the default, as Elasticsearch's phrase suggester), `noisy_channel` or `frequency` |
| `max_edits`, `min_prefix`, `max_inspections`, `accuracy`, `threshold_frequency`, `min_query_length`, `max_query_length`, `max_query_frequency`, `string_distance` | | No | The candidates' checker, with the types and defaults of the [`suggest`](#suggest) tool's |
| `readings` | boolean | No | Also offer each word the terms of the field that read as it does, for a Japanese word typed with the wrong kanji for its reading; the field must record readings (Issue #2019; [Reading Candidates](../laurus/spelling_correction.md#reading-candidates)) (default: false) |

### Result

The JSON the HTTP gateway returns: the suggestions, best first, each with
its `text` (the analyzed words, joined by spaces), its `score`, and its
`highlighted` text when `pre_tag` and `post_tag` are set. Over the index of
the HTTP gateway's
[phrase suggestions example](../laurus-server/http_gateway.md#phrase-suggestions),
`{"field": "title_shingles", "text": "noble prize", "suggest_mode": "always", "pre_tag": "<em>", "post_tag": "</em>"}`
returns:

```json
{"suggestions":[{"highlighted":"<em>nobel</em> prize","score":0.2738218307495117,"text":"nobel prize"}]}
```

A malformed `smoothing`, and a mode, comparator or string distance name the
parser does not know, are a tool error naming the parameter, before the
server is asked:

```text
smoothing must have exactly one of "stupid_backoff", "laplace" and "linear_interpolation"
```

A field that is not an indexed Text field, a `pre_tag` without a
`post_tag`, and a value the engine rejects are the server's error:

```text
Phrase suggest failed: code: 'Client specified an invalid argument', message: "Invalid argument: suggest_phrase: field '_id' holds the document ids; suggestions come from the words of a Text field"
```

---

## Typical Workflow

```text
1. connect          → connect to a running laurus-server
2. create_index     → define the schema (if index does not exist)
3. add_field        → dynamically add fields (optional)
   delete_field     → remove fields (optional)
4. put_document     → upsert documents (repeat as needed)
   add_document     → append document chunks (optional)
5. commit           → persist changes to disk
6. search           → query the index
7. get_documents    → retrieve documents by ID
8. delete_documents → remove documents
9. commit           → persist changes
```
