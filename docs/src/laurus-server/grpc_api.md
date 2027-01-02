# gRPC API Reference

All services are defined under the `laurus.v1` protobuf package.

## Services Overview

| Service | RPCs | Description |
| :--- | :--- | :--- |
| `HealthService` | `Check` | Health checking |
| `IndexService` | `CreateIndex`, `GetIndex`, `GetSchema`, `AddField`, `DeleteField`, `UpdateField` | Index lifecycle and schema |
| `DocumentService` | `PutDocument`, `AddDocument`, `PutDocuments`, `AddDocuments`, `GetDocuments`, `DeleteDocuments`, `Commit`, `FlushWal` | Document CRUD, bulk ingestion, commit, and WAL flush |
| `SearchService` | `Search`, `SearchStream`, `SearchBatch`, `Suggest`, `SuggestPhrase` | Unary, streaming and batch search, spelling suggestions, and phrase suggestions |

---

## HealthService

### `Check`

Returns the current serving status of the server.

```protobuf
rpc Check(HealthCheckRequest) returns (HealthCheckResponse);
```

**Response fields:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `status` | `ServingStatus` | `SERVING_STATUS_SERVING` when the server is ready |

---

## IndexService

### `CreateIndex`

Create a new index with the given schema. Fails with `ALREADY_EXISTS` if an index is already open, if the data directory already holds an index (one another process created, for example), or if another process is creating or opening an index there at the same moment (Issue #1665), and with `FAILED_PRECONDITION` if the data directory has a `store/` but no `schema.toml` (Issue #1560): the `store/` may hold the documents of an earlier index, so nothing is written or removed. Restore `schema.toml` and restart the server to open that index, or remove `store/` to create a new one. A server older than this check opened such a `store/` as the new index's storage and served its documents.

A schema the engine cannot use fails with `INVALID_ARGUMENT`, as from `AddField`, and creates nothing: an analyzer that is not defined or has a wrong setting (such as a malformed regular expression), or an embedder that is not declared or does not fit its field. A Lindera dictionary that cannot be loaded fails with `INTERNAL`. A server older than Issue #1730 answered `INTERNAL` to all of these.

```protobuf
rpc CreateIndex(CreateIndexRequest) returns (CreateIndexResponse);
```

**Request fields:**

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `schema` | `Schema` | Yes | Index schema definition |

**Schema structure:**

```protobuf
message Schema {
  map<string, FieldOption> fields = 1;
  repeated string default_fields = 2;
  map<string, AnalyzerDefinition> analyzers = 3;
  map<string, EmbedderConfig> embedders = 4;
  DynamicFieldPolicy dynamic_field_policy = 5;
}

enum DynamicFieldPolicy {
  DYNAMIC_FIELD_POLICY_UNSPECIFIED = 0;
  DYNAMIC_FIELD_POLICY_STRICT = 1;
  DYNAMIC_FIELD_POLICY_DYNAMIC = 2;
  DYNAMIC_FIELD_POLICY_IGNORE = 3;
}
```

- **`fields`** — Field definitions keyed by field name.
- **`default_fields`** — Field names used as default search targets when a query does not specify a field.
- **`analyzers`** — Custom analyzer pipelines keyed by name. Referenced by `TextOption.analyzer`.
- **`embedders`** — Embedder configurations keyed by name. Referenced by vector field options (`HnswOption.embedder`, etc.).
- **`dynamic_field_policy`** — How the engine treats fields that appear in an ingested document but are **absent** from `fields`. `UNSPECIFIED` is interpreted as `DYNAMIC` for forward compatibility. `CreateIndex` rejects a value the server does not know as `INVALID_ARGUMENT` instead of treating it as `DYNAMIC` (Issue #1473). See [Schema & Fields](../concepts/schema_and_fields.md#dynamic-schema) for the full behaviour matrix and the warning about silent truncation under `DYNAMIC`.

**AnalyzerDefinition:**

```protobuf
message AnalyzerDefinition {
  repeated ComponentConfig char_filters = 1;
  ComponentConfig tokenizer = 2;
  repeated ComponentConfig token_filters = 3;
}
```

**ComponentConfig** (used for char filters, tokenizer, and token filters):

| Field | Type | Description |
| :--- | :--- | :--- |
| `config` | `google.protobuf.Struct` | The component in the shape `schema.toml` uses: its `type` and its parameters, such as `{"type": "stop", "words": ["new,york", "the"]}` or `{"type": "ngram", "min_gram": 2, "max_gram": 3}`. See [Schema Format → Analyzers](../laurus-cli/schema_format.md#analyzers) for the keys of each type |
| `type`, `params` | `string`, `map<string, string>` | Deprecated; must be empty (see below) |

`config` is read by the rules `schema.toml` is read by: a missing required key, an unknown `type`, a key the component does not take (also on one that takes no parameters, such as `"words"` on a `lowercase` filter; Issue #1700), or a value of the wrong type (the string `"2"` for `min_gram`, `"False"` for a boolean) is rejected with `INVALID_ARGUMENT`, and the message names the analyzer and the component, such as ``Analyzer 'a': token_filters[0]: unknown field `words`, there are no fields``. A stop word, a mapping key and every other string are stored as sent. Two things differ from `schema.toml`, since `config` is a protobuf `Struct`: numbers are doubles, so a whole number such as `2.0` also fills an integer parameter, and a top-level `null` is the same as omitting the key, so a key the component does not take is not reported when its value is `null`: it sets nothing. `GetSchema` returns each component in the same shape, with the defaults filled in and an unset optional parameter left out.

Before Issue #1478, a component was `type` and `params`, a map of strings: a stop filter's `words` was one comma-separated string, so a word with a comma could not be sent and each word was trimmed, and a missing `form`, `replacement` or Lindera `mode` was filled in. A server since then rejects a component that sets `type` or `params` with `INVALID_ARGUMENT`, and a client since then (such as `laurus-mcp`) rejects one in a `GetSchema` response; a server from before then rejects a component with an empty `type` as an unknown type. So a server and a client on either side of that change fail instead of building a component with defaults.

**EmbedderConfig:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `config` | `google.protobuf.Struct` | The embedder in the shape `schema.toml` uses: its `type` and its parameters, such as `{"type": "precomputed"}` or `{"type": "candle_colbert", "model": "colbert-ir/colbertv2.0", "query_maxlen": 32}`. See [Schema Format → Embedders](../laurus-cli/schema_format.md#embedders) for the keys of each type |
| `type`, `params` | `string`, `map<string, string>` | Deprecated; must be empty (see below) |

`config` is read by the rules `schema.toml` is read by, as a component's is (Issue #1702): a missing required key, an unknown `type`, a key the type does not take (such as `"model"` on a `precomputed` embedder) or a value of the wrong type (the string `"32"` for `query_maxlen`) is rejected with `INVALID_ARGUMENT`, and the message names the embedder, such as ``Embedder 'e': unknown field `model`, there are no fields``. A whole number such as `32.0` also fills `query_maxlen` or `doc_maxlen`, and a top-level `null` is the same as omitting the key. `GetSchema` returns each embedder in the same shape, with an unset optional parameter left out.

Before Issue #1702, an embedder was `type` and `params`, a map of strings read key by key: `query_maxlen` and `doc_maxlen` were decimal strings, and a parameter the type does not take was dropped. A server since then rejects an embedder that sets `type` or `params` with `INVALID_ARGUMENT`, and a client since then (such as `laurus-mcp`) rejects one in a `GetSchema` response; a server from before then rejects an embedder with an empty `type` as an unknown type. So a server and a client on either side of that change fail instead of creating a different embedder.

Each `FieldOption` is a `oneof` with one of the following field types:

| Lexical Fields | Vector Fields |
| :--- | :--- |
| `TextOption` (`indexed`, `stored`, `multi_valued`, `position_increment_gap`, `term_vectors`, `doc_values`, `analyzer`, `highlight_offsets`, `readings`) | `HnswOption` (`dimension`, `distance`, `m`, `ef_construction`, `base_weight`, `quantizer`, `embedder`, `default_ef_search`, `rerank_storage`, `pq_codebook_path`) |
| `IntegerOption` (`indexed`, `stored`, `multi_valued`, `doc_values`) | `FlatOption` (`dimension`, `distance`, `base_weight`, `quantizer`, `embedder`, `rerank_storage`) |
| `FloatOption` (`indexed`, `stored`, `multi_valued`, `doc_values`) | `IvfOption` (`dimension`, `distance`, `n_clusters`, `n_probe`, `base_weight`, `quantizer`, `embedder`, `rerank_storage`) |
| `BooleanOption` (`indexed`, `stored`, `multi_valued`, `doc_values`) | `MultiVectorOption` (`dimension`, `distance`, `embedder`, `storage`) |
| `DateTimeOption` (`indexed`, `stored`, `multi_valued`, `doc_values`) | |
| `GeoOption` (`indexed`, `stored`, `multi_valued`, `doc_values`) | |
| `Geo3dOption` (`indexed`, `stored`, `multi_valued`, `doc_values`) | |
| `BytesOption` (`stored`, `multi_valued`) | |

The `embedder` field in vector options specifies the name of an embedder defined in `Schema.embedders`. When set, the server automatically generates vectors from document text fields at index time. Leave empty to supply pre-computed vectors directly.

**Indexed and stored:** `indexed` and `stored` are `optional bool` on every lexical option above (`BytesOption` has only `stored`; Issue #1709). A client that leaves one out gets the engine's default (`true`), as an omitted key in `schema.toml` does, distinguishable from an explicit `false`. `UpdateField` replaces the whole option, so one left out there is `true` as well, not the field's current value. They were plain `bool`s before this change, so a server older than it reads one left out as `false` and creates a field that is neither searchable nor returned; set both when talking to an older server. A client generated from that older proto puts nothing on the wire for an explicit `false`, so this server reads it as unset and indexes or stores the field after all; to turn either off, regenerate such a client from the current proto. MCP (`laurus-mcp`) older than the server is such a client.

**Doc values:** `doc_values` (Issue #1047) is `optional bool` on every lexical option above except `BytesOption`, following the same tri-state contract as `term_vectors`: a client that omits it gets the engine's default (`true`), distinguishable from an explicit `false`. It controls whether the field's value is also copied into DocValues, the column-oriented store sorting and faceting/aggregation read from — a DocValues column is written only when `stored` and `doc_values` are both `true`. `BytesOption` carries no such field: a `Bytes` value is never written to DocValues regardless. Turning `doc_values` off for a field that is never sorted or faceted on shrinks its segment footprint; the field remains fully searchable and retrievable either way.

**Stored tokens for highlighting:** `highlight_offsets` (`TextOption` field `8`, Issue #1879) is an `optional bool` with the same tri-state contract as `term_vectors`: a client that omits it gets the engine's default (`false`). It stores the field's tokens, so that a search highlights the field without analyzing each hit's text again, and takes effect only on an indexed and stored field. See [Stored tokens for highlighting](../concepts/schema_and_fields.md#stored-tokens-for-highlighting). `UpdateField` replaces the whole option, so one that leaves `highlight_offsets` out turns it off, and as turning it off only stops reading the tokens, that applies without `reindex`; turning it on again rebuilds the field. A server older than this change ignores the field and builds the text field without stored tokens.

**Readings:** `readings` (`TextOption` field `9`, Issue #2019) is an `optional bool` with the same tri-state contract as `term_vectors`: a client that omits it gets the engine's default (`false`). It records how the field's terms are read, so that spell correction can suggest the terms that read as a typed word does, and takes effect only on an indexed field whose analyzer gives readings, such as the Japanese preset with `reading` (`JapaneseAnalyzerSpec` field `4`: the dictionary field the readings come from, `reading` for IPADIC or `phonological_surface_form` for UniDic; empty for none). See [Reading counts](../concepts/schema_and_fields.md#reading-counts). `UpdateField` replaces the whole option, so one that leaves `readings` out turns it off, and as turning it off only stops reading the counts, that applies without `reindex`; turning it on rebuilds the field. A server older than this change ignores both fields.

**Multi-valued geo, datetime, boolean, text and bytes:** `multi_valued` on `GeoOption` / `Geo3dOption` (Issue #1174), on `DateTimeOption` (Issue #1184) and on `BooleanOption` (Issue #1180) is proto field number `4` — `3` is already taken by `doc_values` there, unlike `IntegerOption` / `FloatOption`; on `TextOption` (Issue #1175) it is field number `6`, because Text already used `3`–`5` for `term_vectors`, `analyzer` and `doc_values`; on `BytesOption` (Issue #1176) it is field number `2` — `1` is already taken by `stored`, and `BytesOption` has neither an `indexed` nor a `doc_values` field. When `true`, a geo field accepts `GeoArrayValue` / `Geo3dArrayValue` (see the `Value` table below) and distance / bounding-box queries (plus `geo3d_nearest`) match a document if **any** of its points satisfies the predicate, scoring it by its closest point. A datetime field accepts `DatetimeArrayValue` (`repeated int64` Unix microseconds UTC, the same encoding as `datetime_value`) and range queries match a document if **any** of its instants is in range, with constant scoring; a document is reported once even when several instants match. A boolean field accepts `BoolArrayValue` (`repeated bool`) and a term query matches a document if **any** element equals the queried value; each element is indexed as its own `true` / `false` term posting — there are no BKD points for booleans — so repeated elements raise the term frequency (and hence the BM25 score), not the hit count. A text field accepts `TextArrayValue` (`repeated string`) and a term query matches a document if **any** element contains the term; `position_increment_gap` (field `7`, `optional uint32`) is the number of positions inserted between consecutive elements, which keeps a phrase query from spanning two elements unless its slop reaches the gap. It is `optional` for the same reason `term_vectors` / `doc_values` are: an omitted value means the engine default (`100`), not `0`. A bytes field accepts `BytesArrayValue` (`repeated bytes`); since a `Bytes` value is never lexically indexed, this has no "any match" query semantics at all — it only governs the stored/wire shape and ingestion arity — and, like the scalar `bytes_value`, the per-element MIME type carried by `DataValue::BytesArray` is not represented on the wire.

**Multi-vector fields:** `MultiVectorOption` (`FieldOption` field `12`, Issue #1177) declares a field that holds each document's token vectors (for example ColBERT-style per-token embeddings) for late-interaction rescoring. It has no ANN index and is not a vector-search target: a `query_vectors` entry naming it is rejected. `distance` must be `COSINE` (vectors are L2-normalized when written) or `DOT_PRODUCT`. Values are `VectorArrayValue`s (see the `Value` table below), and the field is not stored, so documents returned by the server never include it. `embedder` (field `3`, Issue #1349) names a token-level embedder (`"candle_colbert"`) from `Schema.embedders`; when set, a document may give the field a `text_value`, which is embedded into token vectors. A MultiVector field accepts only a `"candle_colbert"` or `"precomputed"` embedder, and other vector fields do not accept `"candle_colbert"`.

**Multi-vector storage:** the optional `storage` field (field `4`, enum `MultiVectorStorage`, Issue #1346) picks the on-disk element kind of the token vectors: `UNSPECIFIED` = same as `F32`, `F32` (default, 4 bytes/element, exact), `F16` (2 bytes/element, ~2⁻¹¹ relative error per element), `INT8` (~1 byte/element plus a small per-vector scale overhead — `dimension + 2` bytes/row total — using a per-vector scale `max(abs(vector)) / 127`, not trained per-segment or over the corpus), or `BINARY` (1 bit/element — `ceil(dimension / 8)` bytes/row — against a center the field learns once; requires `distance` `COSINE`). At 300 tokens × 128 dimensions (~150 KB/document in `F32`), `F16` is ~75 KB/document, `INT8` ~38 KB/document and `BINARY` ~4.7 KB/document. Unset keeps `F32`. `CreateIndex`, `AddField` and `UpdateField` reject a value the server does not know as `INVALID_ARGUMENT` instead of storing the field as `F32` (Issue #1473). A server older than this check stores such a field as `F32` without an error, so check the returned schema when talking to an older server.

**Multi-vector token pooling:** the optional `pool_factor` field (field `5`, `uint32`, Issue #1346) makes each document keep about `1 / pool_factor` of its token vectors: the first one, then the means of Ward clusters of the others. Unset means `1`, no pooling; `0` is rejected. Turning pooling on for an existing field is a reindex; changing or turning off a factor in use is destructive. See [Token pooling](../concepts/indexing/vector_indexing.md#token-pooling).

**Distance metrics:** `COSINE` (the zero value, so the default when `distance` is unset), `EUCLIDEAN`, `MANHATTAN`, `DOT_PRODUCT`, `ANGULAR`. `CreateIndex`, `AddField` and `UpdateField` reject a value the server does not know as `INVALID_ARGUMENT` instead of building the field with `COSINE` (Issue #1473); a server older than this check uses `COSINE` without an error.

**Quantization methods:** `SCALAR_8BIT` (default), `PRODUCT_QUANTIZATION` (Issue #481 Stage 3; supported by the HNSW index only — `CreateIndex`, `AddField` and `UpdateField` reject it on a Flat / IVF field as `INVALID_ARGUMENT`, Issue #1457), `FLOAT16` (Issue #623; IEEE 754 half precision, 2 bytes per dimension, nothing to train; supported by HNSW, Flat and IVF — see [Float16](../concepts/indexing/vector_indexing.md#float16-issue-623)), `PRODUCT_QUANTIZATION_FASTSCAN` (Issue #695; experimental, HNSW only, and only on a server built with the `pq-fastscan` feature). `CreateIndex`, `AddField` and `UpdateField` reject a value the server does not know, and `PRODUCT_QUANTIZATION_FASTSCAN` on a server built without `pq-fastscan`, as `INVALID_ARGUMENT` instead of storing the field as `SCALAR_8BIT` (Issue #1459). A server that predates `FLOAT16` predates this check as well and stores such a field as `SCALAR_8BIT` without an error, so check the returned schema when talking to an older server.

`NONE` (no quantization) was removed in Issue #481 Stage 1. The proto enum value `0` (`QUANTIZATION_METHOD_NONE`) is what a client that leaves `method` unset sends, so it is kept: the server stores the field as `SCALAR_8BIT`, the default.

**Rerank storage:** the optional `rerank_storage` field (enum `RerankStorageKind`: `UNSPECIFIED` = no sidecar, `F32`) enables the Stage-2 rerank sidecar (Issue #481 / #793). When set to `F32` on an HNSW field, commit writes an extra full-precision `.hnsw.f32` sidecar so searches that set `rerank_factor` rescore int8 candidates against the original vectors. Omitting the field (or `UNSPECIFIED`) keeps Stage-1 int8-only ranking; `CreateIndex`, `AddField` and `UpdateField` reject a value the server does not know as `INVALID_ARGUMENT` instead of writing no sidecar (Issue #1473). Since #932 the sidecar is emitted and consumed by all three vector index types (HNSW / Flat / IVF), including a field-less query when the segment holds only one field (Issue #1388).

**Shared PQ codebook:** the optional `pq_codebook_path` field on `HnswOption` (Issue #631) names a storage-relative shared PQ codebook file, trained once via the `laurus train pq-codebook` CLI command. Segments are then encoded against the pre-trained codebook instead of re-training k-means on every commit and merge. Only meaningful with a `PRODUCT_QUANTIZATION` quantizer; when set but not yet trained, commits fail with an error naming the training command (no silent fallback to per-segment training). Unset keeps per-segment training.

**Base weight:** `base_weight` on `HnswOption`/`FlatOption`/`IvfOption` is `optional float` (Issue #1084): a client that omits it gets the engine's default (`1.0`), distinguishable from an explicit `0.0`. It sets the field's relative scoring priority when a query targets it alongside other vector fields — see [Vector Search → Weights](../concepts/search/vector_search.md#weights) for what it does and does not affect.

**Graph and cluster parameters:** `m` and `ef_construction` on `HnswOption` and `n_clusters` and `n_probe` on `IvfOption` are `optional uint32` (Issue #1479): a client that omits one gets the engine's default (`m` `16`, `ef_construction` `200`, `n_clusters` `100`, `n_probe` `1`), the same as a TOML schema. `CreateIndex`, `AddField` and `UpdateField` reject an `m` below `2`, an `ef_construction`, `n_clusters` or `n_probe` of `0`, and a `dimension` of `0` on any vector option as `INVALID_ARGUMENT`. `dimension` has no default over gRPC: it is a plain `uint32`, so an omitted one is `0` and rejected. `UpdateField` replaces the whole option, so a key omitted there also gets the default, not the field's current value. A server older than this change reads an omitted value as `0`, with which every document write fails (`m`) or every search returns no hits (`n_probe`), so set these explicitly when talking to an older server. An index such a server created still opens, with a warning in the server log; repair the field with `UpdateField` (a new `m`, `ef_construction` or `n_clusters` needs `reindex`, and a new `n_probe` takes effect at once, without restarting `laurus serve`). If the index does not open because a document write failed on it, that write is still in its write-ahead log: set a valid `m` in the index's `schema.toml` and start the server again, and the write is applied.

**Default `ef_search`:** `default_ef_search` on `HnswOption` (field `8`, `optional uint32`, Issue #644) is the size of the candidate list a search of the field uses when the request does not set `VectorParams.ef_search`. Unset leaves the choice to the engine; see [Schema and Fields → `default_ef_search`](../concepts/schema_and_fields.md#default_ef_search-the-search-time-recall-knob). `GetSchema` returns it when it is set. The HTTP gateway takes it as a JSON integer between `0` and `4294967295`, rejects anything else with 400, and shows it in its schema responses when it is set; a gateway older than Issue #1490 read a malformed value as unset and left the key out of those responses (see [HTTP Gateway](http_gateway.md)).

**Product quantization `subvector_count`:** with `PRODUCT_QUANTIZATION` or `PRODUCT_QUANTIZATION_FASTSCAN`, `CreateIndex`, `AddField` and `UpdateField` reject a `subvector_count` of `0` (what a client that leaves it unset sends), one that does not divide `dimension`, and one where `subvector_count` or `dimension / subvector_count` is above `65535`, as `INVALID_ARGUMENT` (Issue #1491). A server older than this check accepts such a field and fails a later commit as `INTERNAL`: a count that does not divide `dimension` at the first commit that holds a vector of the field, and `0` once a segment of the field reaches 256 vectors (16 for FastScan); every later commit then fails as well. An index such a server created still opens, with a warning in the server log, and every document write to it fails, without being applied, until the field is repaired with `UpdateField` and a valid `subvector_count` (with `reindex`, which rebuilds the field from its segments). Until it is repaired, a compaction of the field (which deleting many of its documents triggers) fails on every commit: the commit still succeeds and logs the failure as a warning that names the field (Issue #1500), and the deleted vectors stay in the field, hidden from searches. If the index does not open because a commit failed on it, set a valid `subvector_count` in the index's `schema.toml` and start the server again.

**Product quantization distance:** `PRODUCT_QUANTIZATION` and `PRODUCT_QUANTIZATION_FASTSCAN` support only `Euclidean` and `Cosine` (Issue #1458). `CreateIndex`, `AddField` and `UpdateField` reject other distances as `INVALID_ARGUMENT`. An existing index with an unsupported distance still opens with a warning; repair it with `UpdateField`, a non-PQ quantizer and the same distance to reindex and preserve its vectors. Changing the distance discards them.

**QuantizationConfig structure:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `method` | `QuantizationMethod` | Quantization method (`QUANTIZATION_METHOD_SCALAR_8BIT`, `QUANTIZATION_METHOD_PRODUCT_QUANTIZATION`, `QUANTIZATION_METHOD_PRODUCT_QUANTIZATION_FASTSCAN` = `3` or `QUANTIZATION_METHOD_FLOAT16` = `4`). `0` (`NONE`, an unset `method`) means `SCALAR_8BIT`; any other value is rejected as `INVALID_ARGUMENT`. |
| `subvector_count` | `uint32` | Number of subvectors (only used when `method` is `PRODUCT_QUANTIZATION` or `PRODUCT_QUANTIZATION_FASTSCAN`; must be at least `1` and evenly divide `dimension`, or the field is rejected as `INVALID_ARGUMENT`; ignored for `SCALAR_8BIT` and `FLOAT16`) |

**Example:**

```json
{
  "schema": {
    "fields": {
      "title": {"text": {"indexed": true, "stored": true, "term_vectors": true}},
      "embedding": {"hnsw": {"dimension": 384, "distance": "DISTANCE_METRIC_COSINE", "m": 16, "ef_construction": 200}}
    },
    "default_fields": ["title"]
  }
}
```

### `GetIndex`

Get index statistics.

```protobuf
rpc GetIndex(GetIndexRequest) returns (GetIndexResponse);
```

**Response fields:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `document_count` | `uint64` | Total number of documents in the index |
| `vector_fields` | `map<string, VectorFieldStats>` | Per-field vector statistics |

Each `VectorFieldStats` contains `vector_count` and `dimension`.

### `AddField`

Add a new field to the running index at runtime.

```protobuf
rpc AddField(AddFieldRequest) returns (AddFieldResponse);
```

**Request fields:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `name` | `string` | The field name |
| `field_option` | `FieldOption` | The field configuration |

**Response fields:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `schema` | `Schema` | The updated schema after the field has been added |

**HTTP gateway:** `POST /v1/schema/fields`

### `DeleteField`

Remove a field from the running index schema.

```protobuf
rpc DeleteField(DeleteFieldRequest) returns (DeleteFieldResponse);
```

**Request fields:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `name` | `string` | The field name to remove |

**Response fields:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `schema` | `Schema` | The updated schema after removal |

A lexical field's data is discarded from every segment, which takes time
in proportion to the index. A vector field's files stay until a field with
the same name is added again. Per-field analyzers and embedders are
unregistered. A field added again with the same name starts empty (see
[Removing a Field](../concepts/schema_and_fields.md#removing-a-field)).

**HTTP gateway:** `DELETE /v1/schema/fields/{name}`

### `UpdateField`

Change an existing field's type or options on the running index.

```protobuf
rpc UpdateField(UpdateFieldRequest) returns (UpdateFieldResponse);
```

**Request fields:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `name` | `string` | The field to change; it must already exist |
| `field_option` | `FieldOption` | The field's new configuration. It replaces the whole option: a value left unset is not taken from the field's current option (see **Graph and cluster parameters** under [`CreateIndex`](#createindex) for what an unset value becomes) |
| `reindex` | `bool` | Must be `true` to apply a `REINDEX` or `DESTRUCTIVE` change; ignored for a `METADATA_ONLY` change |
| `dry_run` | `bool` | When `true`, classify the change and return the classification without applying anything |

**Response fields:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `classification` | `FieldChangeKind` | How the change was classified |
| `schema` | `Schema` | The schema after the change; unchanged when `dry_run` is `true` |

`FieldChangeKind` is one of:

| Value | Meaning |
| :--- | :--- |
| `FIELD_CHANGE_KIND_METADATA_ONLY` | No existing data is affected, and the change is always applied (e.g. an HNSW field's `default_ef_search`) |
| `FIELD_CHANGE_KIND_REINDEX` | The field is rebuilt from the data already in the index (e.g. an HNSW field's `m` or `ef_construction`, or a vector field's index kind among HNSW, Flat and IVF), or recreated empty when no live document holds data of it (e.g. a vector field's `dimension` while no live document holds a vector of it) |
| `FIELD_CHANGE_KIND_DESTRUCTIVE` | The field's existing data is discarded (e.g. a vector field's `dimension`, `distance` or `embedder`, or its index kind to or from MultiVector, while a live document holds a vector of it), and the field is added to `Schema.pending_reindex` |

See [Changing a Field](../concepts/schema_and_fields.md#changing-a-field) for the full rules. A `REINDEX` or `DESTRUCTIVE` change sent without `reindex` is rejected as `INVALID_ARGUMENT`, and nothing is applied.

**HTTP gateway:** `PATCH /v1/schema/fields/{name}`

### `GetSchema`

Retrieve the current index schema.

```protobuf
rpc GetSchema(GetSchemaRequest) returns (GetSchemaResponse);
```

**Response fields:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `schema` | `Schema` | The index schema |

With no index open, `GetSchema` answers `FAILED_PRECONDITION` with `No index is open`, as the other calls that need an index do, also when another process has written a `schema.toml` into the data directory since the server started (Issue #1724). A server older than this fix answered `INTERNAL`, naming the OS error of the missing `schema.toml` twice.

---

## DocumentService

### `PutDocument`

Insert or replace a document by ID. If a document with the same ID already exists, it is replaced.

```protobuf
rpc PutDocument(PutDocumentRequest) returns (PutDocumentResponse);
```

**Request fields:**

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `id` | `string` | Yes | External document ID. An empty one is rejected with `INVALID_ARGUMENT` |
| `document` | `Document` | Yes | Document content |

**Document structure:**

```protobuf
message Document {
  map<string, Value> fields = 1;
}
```

Each `Value` is a `oneof` with these types:

| Type | Proto Field | Description |
| :--- | :--- | :--- |
| Null | `null_value` | Null value |
| Boolean | `bool_value` | Boolean value |
| Integer | `int64_value` | 64-bit signed integer |
| Float | `float64_value` | 64-bit floating point |
| Text | `text_value` | UTF-8 string |
| Bytes | `bytes_value` | Raw bytes |
| Vector | `vector_value` | `VectorValue` (list of floats) |
| DateTime | `datetime_value` | Unix microseconds (UTC) |
| Geo | `geo_value` | `GeoPoint` (latitude, longitude) |
| Int64Array | `int64_array_value` | `Int64ArrayValue` (multi-valued integers; requires `IntegerOption.multi_valued = true`) |
| Float64Array | `float64_array_value` | `Float64ArrayValue` (multi-valued floats; requires `FloatOption.multi_valued = true`) |
| Geo3d | `geo3d_value` | `Geo3dPoint` (x, y, z meters; ECEF Cartesian) |
| GeoArray | `geo_array_value` | `GeoArrayValue` (`repeated GeoPoint`; multi-valued 2D points; requires `GeoOption.multi_valued = true`) |
| Geo3dArray | `geo3d_array_value` | `Geo3dArrayValue` (`repeated Geo3dPoint`; multi-valued 3D points; requires `Geo3dOption.multi_valued = true`) |
| DateTimeArray | `datetime_array_value` | `DatetimeArrayValue` (`repeated int64` Unix microseconds; multi-valued instants; requires `DateTimeOption.multi_valued = true`) |
| BoolArray | `bool_array_value` | `BoolArrayValue` (`repeated bool`; multi-valued booleans; requires `BooleanOption.multi_valued = true`) |
| TextArray | `text_array_value` | `TextArrayValue` (`repeated string`; multi-valued text; requires `TextOption.multi_valued = true`) |
| BytesArray | `bytes_array_value` | `BytesArrayValue` (`repeated bytes`; multi-valued bytes, MIME not carried on the wire; requires `BytesOption.multi_valued = true`) |
| VectorArray | `vector_array_value` | `VectorArrayValue` (`uint32 dimension`, `repeated float values`; token vectors packed row-major, `values.len() / dimension` vectors; requires a `MultiVectorOption` field) |

**Geo3dPoint:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `x` | `double` | X coordinate in meters (ECEF: equatorial plane, +X toward 0° longitude) |
| `y` | `double` | Y coordinate in meters (ECEF: equatorial plane, +Y toward 90°E) |
| `z` | `double` | Z coordinate in meters (ECEF: +Z toward the North Pole) |

See [3D Geographic Search (ECEF)](../concepts/geo3d.md) for the full coordinate system description and the `wgs84_to_ecef` / `ecef_to_wgs84` conversion utilities.

### `AddDocument`

Add a document. Unlike `PutDocument`, this does not replace existing documents with the same ID — multiple documents can share an ID (chunking pattern).

```protobuf
rpc AddDocument(AddDocumentRequest) returns (AddDocumentResponse);
```

Request fields are the same as `PutDocument`.

### `PutDocuments`

Batched upsert. Entries are applied sequentially, in input order, with one WAL fsync for the whole batch — much faster than one `PutDocument` call per document. Duplicate IDs within one batch dedup exactly like the same puts issued one by one (the last occurrence wins).

```protobuf
rpc PutDocuments(PutDocumentsRequest) returns (PutDocumentsResponse);

message DocumentEntry {
  string id = 1;
  Document document = 2;
}

message PutDocumentsRequest {
  repeated DocumentEntry documents = 1;
}

message PutDocumentsResponse {
  uint32 applied = 1; // equals the request size on success
}
```

The call fails fast at the first entry that cannot be applied. Already-applied entries are **not** rolled back — they are durable at the next commit — and the error status message carries the failing position, its ID, and the applied count, so retrying the batch (or its suffix) is idempotent. A batch that fails on a caller mistake (e.g. a schema violation or an empty ID) returns `INVALID_ARGUMENT`; storage failures return `INTERNAL`.

### `AddDocuments`

Batched chunk append. Like `PutDocuments` but never deletes existing documents, so a batch may legitimately repeat an ID to add multiple chunks of the same logical document.

```protobuf
rpc AddDocuments(AddDocumentsRequest) returns (AddDocumentsResponse);
```

Request/response fields mirror `PutDocuments`.

### `GetDocuments`

Retrieve all documents matching the given external ID.

```protobuf
rpc GetDocuments(GetDocumentsRequest) returns (GetDocumentsResponse);
```

**Request fields:**

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `id` | `string` | Yes | External document ID. An empty one is rejected with `INVALID_ARGUMENT` |

**Response fields:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `documents` | `repeated Document` | Matching documents |

### `DeleteDocuments`

Delete all documents matching the given external ID. An empty ID is rejected with `INVALID_ARGUMENT`.

```protobuf
rpc DeleteDocuments(DeleteDocumentsRequest) returns (DeleteDocumentsResponse);
```

### `Commit`

Commit pending changes (additions and deletions) to the index. Changes are not visible to search until committed.

```protobuf
rpc Commit(CommitRequest) returns (CommitResponse);
```

### `FlushWal`

Force buffered WAL records durable without a full commit. Both messages are empty. This is a near no-op under the default per-record sync policy (every write is already fsync'd); under the group-commit policy it flushes the current partial batch on demand, bounding the crash-loss window. Unlike `Commit`, it does not materialize segments, so buffered changes remain invisible to search until a subsequent `Commit`.

```protobuf
rpc FlushWal(FlushWalRequest) returns (FlushWalResponse);

message FlushWalRequest {}

message FlushWalResponse {}
```

The WAL durability policy is configured server-side via the `[index.wal]` config section. See [Configuration → `[index.wal]` Section](configuration.md#indexwal-section) and [Persistence & WAL → WAL Durability Policy](../laurus/persistence.md#wal-durability-policy).

**HTTP gateway:** `POST /v1/flush_wal`

---

## SearchService

### `Search`

Execute a search query and return results as a single response.

```protobuf
rpc Search(SearchRequest) returns (SearchResponse);
```

**Response fields:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `results` | `repeated SearchResult` | Search results ordered by relevance |
| `total_hits` | `TotalHits` | The number of matching documents, set only when the request's `track_total_hits` asked for it (Issue #1472) |
| `spell_correction` | `SpellCorrectionResult` | What the spell correction found, set only when the request's `spell_correction` asked for one (Issue #1960; see [SpellCorrectionResult](#spellcorrectionresult)) |
| `partial` | `bool` | Whether the search's time limit cut it, when the request set `allow_partial_results`: the results are then what it collected (Issue #1980; see [Partial Results](#partial-results)) |
| `partial_reason` | `optional string` | When `partial`, the limit and the stage it cut |

Field `2` was a `uint64 total_hits` that held the number of returned results
rather than the number of matches its description promised; it was removed
(Issue #1455) and its number stays reserved. Field `3` holds the count.

### `SearchStream`

Execute a search query and stream results back one at a time.

```protobuf
rpc SearchStream(SearchRequest) returns (stream SearchResult);
```

With `group_by`, each message is one group: its best hit, with the group's
next best hits in `inner_hits`.

The stream has no message for a total, so a request whose `track_total_hits`
asks for one (`up_to`, or `exact: true`) is rejected with `INVALID_ARGUMENT`
before the search runs (Issue #1472). Use `Search` for a total. Nor has it
a message for a spell correction, so a request with `spell_correction` is
rejected the same way (Issue #1960). Nor can it mark a partial result, so a
request with `allow_partial_results` is rejected the same way (Issue #1980).

### `SearchBatch`

Execute several independent searches in one call (Issue #714). The server
runs them in parallel and returns one `SearchResponse` per query, in the
order of `queries`.

```protobuf
rpc SearchBatch(SearchBatchRequest) returns (SearchBatchResponse);

message SearchBatchRequest {
  repeated SearchRequest queries = 1;
}

message SearchBatchResponse {
  repeated SearchResponse results = 1;
}
```

**Request fields:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `queries` | `repeated SearchRequest` | The searches to run, each with the [fields](#searchrequest-fields) of a `Search` request |

**Response fields:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `results` | `repeated SearchResponse` | One response per query, in the order of `queries` |

Each response has the `total_hits` its own query's `track_total_hits` asked
for, and none for a query that asked for none (Issue #1472).

An empty `queries` returns an empty `results`. Every query is read before
any runs, and one the server rejects while reading it, such as a query
whose `offset + limit` exceeds `max_result_window`, fails the call with a
message that starts with its position (`queries[1]: ...`). An error from the
engine while the queries run, such as an unknown field in the query or a
`group_by` out of range, fails the whole call the same way, with the
engine's message after the position and the status code of that error
(Issue #1553):
`queries[1]: Invalid argument: query references unknown field(s) ["nosuch"]; ...`.
When several queries fail, the message names the
first to fail, which is not necessarily the lowest position. Either way, no
results are returned.

With the four chunks of the [grouping example](#example-grouping), a batch
of two searches returns each one's hits. The server has no reflection, so
`grpcurl` is given the proto files; it prints the proto3 JSON names, such as
`textValue` for `text_value`:

```bash
grpcurl -plaintext -import-path laurus-server/proto -proto laurus/v1/search.proto \
  -d '{"queries": [{"query": "body:ownership"}, {"query": "body:garbage", "limit": 1}]}' \
  localhost:50051 laurus.v1.SearchService/SearchBatch
```

```json
{
  "results": [
    {
      "results": [
        {
          "id": "manual",
          "score": 0.7456221,
          "document": {
            "fields": {
              "body": {
                "textValue": "Rust ownership rules for Rust programs"
              }
            }
          }
        }
      ]
    },
    {
      "results": [
        {
          "id": "faq",
          "score": 0.92279965,
          "document": {
            "fields": {
              "body": {
                "textValue": "Why Rust has no garbage collector"
              }
            }
          }
        }
      ]
    }
  ]
}
```

A second query with `"offset": 10000, "limit": 1` fails the batch:

```text
ERROR:
  Code: InvalidArgument
  Message: queries[1]: offset + limit (10001) exceeds the max result window (10000); page with a smaller offset, or raise server.max_result_window (--max-result-window)
```

### `Suggest`

Suggest spelling corrections for each word of a text from the terms of an
indexed Text field, as Elasticsearch's term suggester does (Issue #1945).
The text is analyzed with the field's analyzer, and every token is checked
on one snapshot of the committed index; see
[Suggestions for a Text](../laurus/spelling_correction.md#suggestions-for-a-text).

```protobuf
rpc Suggest(SuggestRequest) returns (SuggestResponse);
```

**Request fields:**

The settings have the names of `SuggestRequest` in the `laurus` crate, and
an unset one keeps its default; see
[The Request](../laurus/spelling_correction.md#the-request).

| Field | Type | Description |
| :--- | :--- | :--- |
| `field` | `string` | The indexed Text field whose analyzer analyzes `text` and whose terms are suggested. Not `_id` |
| `text` | `string` | The text to correct. An empty text gets no tokens |
| `num_sug` | `optional uint32` | The most suggestions per token, 1 or more. Unset means 5 |
| `suggest_mode` | `SuggestMode` | When a token gets suggestions: `SUGGEST_MODE_WHEN_NOT_IN_INDEX` (only a token no document holds), `SUGGEST_MODE_MORE_POPULAR` (only words more documents hold than hold the token) or `SUGGEST_MODE_ALWAYS`. `SUGGEST_MODE_UNSPECIFIED` means `SUGGEST_MODE_WHEN_NOT_IN_INDEX` |
| `max_edits` | `optional uint32` | The most edits between a suggestion and the token, 1 or 2. Unset means 2 |
| `min_prefix` | `optional uint32` | How many leading code points a suggestion shares with the token. Unset means 1 |
| `max_inspections` | `optional uint32` | How many candidates are kept for each suggestion asked for, 1 or more. Unset means 5 |
| `accuracy` | `optional float` | The least score of a suggestion; must be finite. Unset means 0.5 |
| `threshold_frequency` | `optional float` | How many documents a suggestion must be in: from 1 up, a whole number it must be in more than; below 1, a fraction of the documents. Must be finite. Unset means 0 |
| `min_query_length` | `optional uint32` | The shortest token, in code points, that gets suggestions. Unset means 4 |
| `max_query_length` | `optional uint32` | The longest token, in code points, that gets suggestions, at least `min_query_length`. Unset sets no limit |
| `max_query_frequency` | `optional float` | The most documents that can hold a token that gets suggestions: from 1 up, a whole number; below 1, a fraction of the documents. Must be finite. Unset means 0.01 |
| `comparator` | `SuggestWordComparator` | The order of the suggestions: `SUGGEST_WORD_COMPARATOR_NOISY_CHANNEL` (by a noisy-channel score of the document frequency and the edits), `SUGGEST_WORD_COMPARATOR_SCORE` (by score, then document frequency; Lucene's default) or `SUGGEST_WORD_COMPARATOR_FREQUENCY` (by document frequency, then score). `SUGGEST_WORD_COMPARATOR_UNSPECIFIED` means `SUGGEST_WORD_COMPARATOR_NOISY_CHANNEL` |
| `string_distance` | `StringDistance` | The string distance that scores the candidates (Issue #1994): `STRING_DISTANCE_INTERNAL` (`1 - edits / length`, the length being the shorter in code points, an adjacent swap one edit), `STRING_DISTANCE_DAMERAU_LEVENSHTEIN` (the same values), `STRING_DISTANCE_LEVENSHTEIN` (`1 - edits / length`, the length being the longer in UTF-16 code units, a swap two edits), `STRING_DISTANCE_JARO_WINKLER` or `STRING_DISTANCE_NGRAM`, as Elasticsearch's term suggester's `string_distance` ([String Distances](../laurus/spelling_correction.md#string-distances)). `STRING_DISTANCE_UNSPECIFIED` means `STRING_DISTANCE_INTERNAL` |

**Response fields:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `tokens` | `repeated TokenSuggestions` | One per token, in the order the analyzer gives them: a token without suggestions too, tokens the analyzer stacks at one position, and tokens a stop filter marks stopped but keeps |

`TokenSuggestions`:

| Field | Type | Description |
| :--- | :--- | :--- |
| `token` | `string` | The token, as analyzed |
| `start_offset`, `end_offset` | `uint64` | The token's byte offsets in the text, in UTF-8, as the analyzer gives them. Past a char filter that changes the text's length, they need not fall on a character boundary |
| `suggestions` | `repeated Suggestion` | The suggestions, best first; empty if the token has none. A token is never its own suggestion in a `SuggestResponse` |
| `field` | `string` | The field whose terms the token was checked against: the request's `field` here, a word's own in a [`SpellCorrectionResult`](#spellcorrectionresult) (Issue #1960) |

`Suggestion`:

| Field | Type | Description |
| :--- | :--- | :--- |
| `word` | `string` | The suggested word, a term of the field |
| `score` | `float` | The word's score by the request's `string_distance`: by default `1 - edits / length`, the length being the shorter of the token and the word in code points |
| `freq` | `uint64` | How many documents hold the word, deleted ones included until a merge removes them |

A field the schema does not have, `_id`, a field that is not an indexed
Text field, a setting the engine rejects, and a `suggest_mode`,
`comparator` or `string_distance` number the server does not know are
rejected with `INVALID_ARGUMENT`. Without an index, the call fails with
`FAILED_PRECONDITION`, as a search does. The work grows with the number of
tokens, since each token walks the field's terms. The call runs on a
blocking thread, so that a long text does not occupy one of the server's
async workers. Like a search, it holds the server's read lock on the
engine until it ends, so a `CreateIndex` waits for it, and so do the
calls that come after that `CreateIndex`. The server sets no limit on the
text beyond the size of the message. The HTTP gateway's
[`POST /v1/suggest`](http_gateway.md#spelling-suggestions) takes the same
fields as JSON, with the mode, comparator and string distance by name, and
shows a response.

### `SuggestPhrase`

Suggest corrections of a whole text from an indexed Text field analyzed
with shingles, as Elasticsearch's phrase suggester does (Issue #2004). Each
word's candidates come from the field's terms, and each combination of them
is scored by how likely each word was written for its candidate and how
likely the candidates follow each other in the field, so that of two
candidates the one that fits the next word wins. The text is analyzed with
the field's analyzer, and every word is checked on one snapshot of the
committed index; see
[Phrase Suggestions](../laurus/spelling_correction.md#phrase-suggestions).

```protobuf
rpc SuggestPhrase(SuggestPhraseRequest) returns (SuggestPhraseResponse);
```

**Request fields:**

The settings have the names and defaults of `PhraseSuggestRequest` in the
`laurus` crate, as Elasticsearch's phrase suggester takes them, and an unset
one keeps its default; see
[The Phrase Request](../laurus/spelling_correction.md#the-phrase-request).

| Field | Type | Description |
| :--- | :--- | :--- |
| `field` | `string` | The indexed Text field whose terms give the candidates and the n-gram frequencies, analyzed with a shingle filter that emits unigrams; `text` is analyzed with its analyzer. Not `_id` |
| `text` | `string` | The text to correct. A text of no words gets no suggestion |
| `size` | `optional uint32` | The most suggestions returned, 1 to 100. Unset means 5 |
| `gram_size` | `optional uint32` | The largest n-gram scored, 1 or more. Unset means the field's shingle filter's `max_shingle_size`, or 1 without one |
| `real_word_error_likelihood` | `optional float` | The channel score of a word kept as written, above 0. Unset means 0.95 |
| `confidence` | `optional float` | A suggestion must score above the text as written times this, 0 or more. Unset means 1.0; 0 returns the best suggestions whatever they score |
| `max_errors` | `optional float` | The most words a suggestion changes, above 0: from 1, a number; below 1, a share of the words, rounded, at least 1. Unset means 0.5 |
| `separator` | `optional string` | What joins an n-gram's words in the field's terms: the shingle filter's `token_separator`, not empty. Unset means a space |
| `token_limit` | `optional uint32` | A text of this many words or more gets no suggestion, 1 to 1,000. Unset means 10 |
| `smoothing` | `Smoothing` | How an n-gram the field holds rarely or never gets a probability (see below). Unset means stupid backoff with a discount of 0.4 |
| `pre_tag`, `post_tag` | `optional string` | The tags around each run of changed words of a suggestion's `highlighted`, both or neither. Unset means no `highlighted` |
| `num_sug` | `optional uint32` | The most candidates per word, 1 or more (the `size` of Elasticsearch's direct generator). Unset means 5 |
| `suggest_mode` | `SuggestMode` | When a word gets candidates, as in the [`Suggest`](#suggest) request. `SUGGEST_MODE_UNSPECIFIED` means `SUGGEST_MODE_WHEN_NOT_IN_INDEX`, in which a word the field holds gets none, so a real-word error ("noble" for "nobel") needs `SUGGEST_MODE_ALWAYS` |
| `max_edits` … `max_query_frequency` | | The candidates' checker, with the types and defaults of the [`Suggest`](#suggest) request (fields 15 to 22) |
| `comparator` | `SuggestWordComparator` | The order of a word's candidates before the most promising are kept. `SUGGEST_WORD_COMPARATOR_UNSPECIFIED` means `SUGGEST_WORD_COMPARATOR_SCORE`, as in Elasticsearch's phrase suggester; in a `Suggest` request it means `SUGGEST_WORD_COMPARATOR_NOISY_CHANNEL` |
| `string_distance` | `StringDistance` | The string distance that scores the candidates, as in the [`Suggest`](#suggest) request |
| `readings` | `bool` | Whether each word also gets the terms of the field that read as it does, for a Japanese word typed with the wrong kanji for its reading; the field must record readings (field 25, Issue #2019; [Reading Candidates](../laurus/spelling_correction.md#reading-candidates)). False by default |

`Smoothing` has one of these set, as Elasticsearch's phrase suggester's
`smoothing`; with none, it is stupid backoff with a discount of 0.4:

| Field | Type | Description |
| :--- | :--- | :--- |
| `stupid_backoff` | `StupidBackoff` | An n-gram the field lacks scores `discount` times the next lower order. `discount` is an `optional double` above 0; unset means 0.4 |
| `laplace` | `Laplace` | `alpha` is added to every frequency. `alpha` is an `optional double` above 0; unset means 0.5 |
| `linear_interpolation` | `LinearInterpolation` | The trigram, bigram and unigram probabilities weighted by `trigram_lambda`, `bigram_lambda` and `unigram_lambda` (`double`), which must sum to 1 |

**Response fields:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `suggestions` | `repeated PhraseSuggestion` | The suggestions, best first, and of one score the earlier text first; empty if none scores above the text as written times `confidence` |

`PhraseSuggestion`:

| Field | Type | Description |
| :--- | :--- | :--- |
| `text` | `string` | The analyzed words of the correction, joined by spaces |
| `score` | `float` | The correction's score, `exp(Σ log10(channel × P))` over its words ([How a Phrase Is Scored](../laurus/spelling_correction.md#how-a-phrase-is-scored)) |
| `highlighted` | `optional string` | The text with each run of changed words between the request's `pre_tag` and `post_tag`; unset when they are |

A field the schema does not have, `_id`, a field that is not an indexed
Text field, a setting the engine rejects (such as a `size` outside 1 to 100,
or a smoothing whose lambdas do not sum to 1), a `pre_tag` without a
`post_tag` or the reverse, and a `suggest_mode`, `comparator` or
`string_distance` number the server does not know are rejected with
`INVALID_ARGUMENT`. So are a text of more words than
[`max_suggest_tokens`](configuration.md#indexquery_limits-section), and a
search over the combinations past 10,000,000 steps, which asks for a lower
`max_errors` or `token_limit`. Without an index, the call fails with
`FAILED_PRECONDITION`, as a search does. The call runs on a blocking thread
under the server's time limit, and holds the server's read lock on the
engine until it ends, as `Suggest` does. The HTTP gateway's
[`POST /v1/suggest_phrase`](http_gateway.md#phrase-suggestions) takes the
same fields as JSON, with the names of the mode, comparator and string
distance and `smoothing` as an object, and shows a response.

### SearchRequest Fields

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `query` | `string` | No | Unified query in [Query DSL](../concepts/query_dsl.md): lexical clauses and vector clauses. An unknown field is rejected with `INVALID_ARGUMENT`. `lexical_params` and `field_boosts` apply to its lexical part |
| `query_vectors` | `repeated QueryVector` | No | Pre-embedded query vectors. Sent with `query`, they are added to its vector part; a `query` with only lexical clauses becomes a hybrid search (Issue #1366) |
| `limit` | `uint32` | No | Maximum number of results (`0` means the engine default, 10). `offset + limit` must not exceed the server's [`max_result_window`](configuration.md) (default 10,000), or the search is rejected with `INVALID_ARGUMENT` (Issue #1367) |
| `offset` | `uint32` | No | Number of results to skip; counts toward `max_result_window` with `limit` |
| `fusion` | `FusionAlgorithm` | No | Fusion algorithm for hybrid search. Unset uses RRF with `k` 60. An out-of-range parameter (see [FusionAlgorithm](#fusionalgorithm)) is rejected with `INVALID_ARGUMENT`, even when the request has no hybrid part (Issue #1540) |
| `lexical_params` | `LexicalParams` | No | Lexical search parameters |
| `vector_params` | `VectorParams` | No | Vector search parameters |
| `field_boosts` | `map<string, float>` | No | Per-field score boosting for the lexical part. A key must name a lexical field of the schema (or `_id`); an unknown or vector field is rejected with `INVALID_ARGUMENT` (Issue #1374). A lexical field the query does not use is accepted and has no effect. Each boost multiplies the field's scores and must be finite and at least `0` (`-0` is rejected); `0` keeps a match with a lexical score of `0`. Any other boost is rejected with `INVALID_ARGUMENT`. Both the field and the boost are checked on a request without a `query` too (Issue #1540) |
| `highlight` | `HighlightParams` | No | Request highlighted fragments per field (Issue #1134) |
| `rescore` | `RescoreParams` | No | Rescore the top first-stage results with late interaction (Issue #1351) |
| `group_by` | `GroupByParams` | No | Group the results by a field's value; `limit` and `offset` then count groups (Issue #1297) |
| `track_total_hits` | `TrackTotalHits` | No | Count the matching documents and return the count in `SearchResponse.total_hits` (Issue #1472). Unset counts nothing (see [TrackTotalHits](#tracktotalhits)) |
| `spell_correction` | `SpellCorrectionParams` | No | Correct the spelling of `query` when the search finds few documents, and return what was found in `SearchResponse.spell_correction` (Issue #1960). Unset corrects nothing (see [SpellCorrectionParams](#spellcorrectionparams)) |
| `allow_partial_results` | `bool` | No | Return what the search collected, marked `partial` in `SearchResponse`, when its time limit cuts it, instead of failing with `DEADLINE_EXCEEDED` (Issue #1980). `false` by default. Rejected by `SearchStream` (see [Partial Results](#partial-results)) |
| `distance` | `DistanceFrom` | No | Return each result's distance from a point in `SearchResult.distance`, for any kind of search, without ordering the results by it (Issue #2143; see [DistanceFrom](#distancefrom)) |

At least one of `query` or `query_vectors` must be provided.

### 3D Geographic Queries

3D ECEF geographic queries are expressed in the lexical DSL string passed via `SearchRequest.query`. There is no dedicated message type — the same DSL forms used by the core library work over gRPC. Five forms are available (see [Query DSL → 3D Geographic Queries](../concepts/query_dsl.md#3d-geographic-queries-geo3d_) for full syntax):

- `position:geo3d_distance(x, y, z, distance_m)` — sphere centered at `(x, y, z)` with maximum distance in meters
- `position:geo3d_bbox(min_x, min_y, min_z, max_x, max_y, max_z)` — 3D axis-aligned bounding box
- `position:geo3d_nearest(x, y, z, k)` — the `k` documents nearest to `(x, y, z)`, of those that match the other clauses of the query
- `position:geo3d_polyline((x, y, z, ...), distance_m)` — within `distance_m` meters of the straight segments through the vertices `(x, y, z)`, in order
- `position:geo3d_polygon((x, y, z, ...), (x, y, z, ...), ...)` — direction from the Earth's center inside the polygon, whatever the height: the exterior's vertices `(x, y, z)` first, then each hole's

`position` is the field name; substitute the actual `Geo3d`-typed field declared in your schema. All numeric arguments are signed `double` values; `k` is an unsigned integer.

### QueryVector

| Field | Type | Description |
| :--- | :--- | :--- |
| `vector` | `repeated float` | Query vector. A `NaN` or infinite component is rejected with `INVALID_ARGUMENT`, whatever the data (Issue #1573), and so is a vector whose dimension differs from a field it is searched in (Issue #1575; see `fields`) |
| `weight` | `float` | Weight for this vector (default: 1.0; `0` and `-0` also mean 1.0, since proto3 cannot tell them from unset). Any other negative weight, or a non-finite one, is rejected with `INVALID_ARGUMENT` (Issue #1552) |
| `fields` | `repeated string` | Target vector fields. Empty means `VectorParams.fields` if set, otherwise every vector field whose dimension matches. A field named here or picked by `VectorParams.fields` must have the vector's dimension, or the search is rejected with `INVALID_ARGUMENT`, whatever the data (Issue #1575) |

### FusionAlgorithm

A `oneof` with two options:

- **RRF** (Reciprocal Rank Fusion): each result list adds `1 / (k + rank)`, `rank` starting at 1. `k` (`optional double`) must be finite and at least `0`. An unset `k` means `60`, as over the HTTP gateway and MCP and as for an unset `fusion`; an explicit `0` is kept (Issue #1551).
- **WeightedSum**: the min-max normalized lexical and vector scores, multiplied by `lexical_weight` and `vector_weight` (both `optional float`) and added. Each weight must be in `[0, 1]`, and at least one greater than `0`. An unset weight means `0.5`, as over the HTTP gateway and MCP, so an empty `WeightedSum` weighs both sides `0.5`; an explicit `0` is kept (Issue #1551).

Before Issue #1551 the three fields were plain proto3 scalars, so an unset `k` fused with `k` `0` and an empty `WeightedSum` was rejected. A client built from that proto cannot send an explicit `0` (proto3 omits it), so its `0` now means `60` or `0.5`; a client built from the current proto sends an explicit `0` that is kept.

Any other value is rejected with `INVALID_ARGUMENT` (Issue #1540); weights used to be clamped to `[0, 1]`.

### LexicalParams

| Field | Type | Description |
| :--- | :--- | :--- |
| `min_score` | `float` | Minimum lexical score. `0` (unset) means no threshold; lexical scores are never negative, so a negative value is the same. A non-finite value is rejected with `INVALID_ARGUMENT`, also on a request without a `query` (Issue #1540) |
| `timeout_ms` | `optional uint64` | Time limit of the lexical search in milliseconds; past it the search fails with `DEADLINE_EXCEEDED`, or, with `allow_partial_results`, returns what it collected (see [Partial Results](#partial-results)). It also bounds the walk over a field's terms that expands a multi-term query. Unset or `0` means none |
| `parallel` | `bool` | Enable parallel search |
| `sort_by` | `SortSpec` | Sort by a field or by distance instead of score |

### SortSpec

| Field | Type | Description |
| :--- | :--- | :--- |
| `field` | `string` | Field name to sort by: `_id`, or a stored field. Empty string, without a `center`, means sort by relevance score. A field that is unknown, not stored, or of vectors is rejected with `INVALID_ARGUMENT`; an older server returned the results in the order in which they were written (Issue #2143) |
| `order` | `SortOrder` | `SORT_ORDER_ASC` (ascending, the nearest first with a `center`) or `SORT_ORDER_DESC` (descending). Any other value is rejected with `INVALID_ARGUMENT`, even with an empty `field`; an older server sorted ascending (Issue #1476) |
| `center` | `optional DistanceCenter` | Sort by the distance of a `Geo` or `Geo3d` field's points from this one, and return it in `SearchResult.distance` (Issue #2143). Required for such a field, as points have no order of their own. See [Sorting by Distance](../concepts/search/lexical_search.md#sorting-by-distance) for the rules |

The results of a search with a vector part, in `query` or `query_vectors`,
are ordered by score, so any `sort_by` but one by score is rejected with
`INVALID_ARGUMENT` there (Issue #2143). An older server ignored it and
returned them by score.

### DistanceFrom

What the distance of each result is measured from (Issue #2143). It orders
nothing: a `sort_by` with a `center` does, and returns the distance it sorts
by when the request has no `distance`.

| Field | Type | Description |
| :--- | :--- | :--- |
| `field` | `string` | A stored `Geo` or `Geo3d` field. A document with several points counts with its closest one |
| `center` | `DistanceCenter` | The point the distances are from. Required |

**DistanceCenter**, a `oneof point`:

| Field | Type | Description |
| :--- | :--- | :--- |
| `geo` | `GeoPoint` | For a `Geo` field: `latitude` and `longitude` in degrees. The distance is along the ground |
| `geo3d` | `Geo3dPoint` | For a `Geo3d` field: `x`, `y` and `z` in meters. The distance is in a straight line |

A field that is not a stored field of points, a center of the other kind, one
without a `point`, and one out of range or not finite are rejected with
`INVALID_ARGUMENT`, in a `sort_by` too.

### VectorParams

`vector_params` applies to the request's vector part: `query_vectors` and
the vector clauses of `query` (Issues #1342, #1366). A request with neither
`query_vectors` nor `query` is rejected with `INVALID_ARGUMENT`. The server
cannot tell whether `query` has vector clauses without parsing it; on a
request whose only possible vector part is a `query` without vector
clauses, `vector_params` has no effect. Every other value either takes
effect or is rejected with `INVALID_ARGUMENT`.

| Field | Type | Description |
| :--- | :--- | :--- |
| `fields` | `repeated string` | Vector fields (exact names) to search with query vectors that name no field. A query vector's own `fields` take precedence, and every DSL vector clause names its field, so `fields` is rejected when no searched `query_vectors` entry names no field. An unknown name is rejected, and so is a field whose dimension differs from a query vector's it is picked for (Issue #1575). Empty means every vector field whose dimension matches. |
| `score_mode` | `VectorScoreMode` | `WEIGHTED_SUM`, `MAX_SIM`, or `LATE_INTERACTION`. Any other value is rejected. |
| `overfetch` | `float` | Each per-field index query fetches `ceil(limit * overfetch)` candidates before scores are combined. `0` (unset) means the default, `2.0`; a value in `(0, 1]` turns overfetch off. Negative or non-finite values are rejected. |
| `min_score` | `float` | Minimum per-field similarity, compared before query and field weights are applied. `0` (unset) means no threshold; similarity is never negative, so a negative value is the same. Its range depends on the metric of the field: see [Vector Scoring](../laurus/scoring.md#vector-scoring). A non-finite value is rejected. |
| `rerank_factor` | `optional uint32` | Stage 2 rerank widening factor (Issue #481). When set on a field whose schema enabled `rerank_storage`, the server widens the int8/PQ candidate fetch to `top_k * rerank_factor` and rescores the candidates against the original full-precision vectors before returning the top `top_k`. Honored on all three vector index types since #932 (HNSW, Flat, IVF), including a field-less query when the segment holds only one field (Issue #1388); fields without `rerank_storage = "F32"` silently fall back to int8 ranking — there is no f32 information to recover. A value of `0` or omitting the field disables rerank. |
| `ef_search` | `optional uint32` | Per-query override for the HNSW `ef_search` candidate-list size (Issue #644). Also gates the PQ → SQ → f32 three-stage rerank chain (Issue #673): on a PQ field with `rerank_storage` enabled, setting `ef_search` wider than `top_k * rerank_factor` activates an extra int8 stage that rescores the graph's full candidate set — derived from the same `rerank_storage` sidecar, no extra configuration needed — before the exact stage's narrower budget is carved out of it. `0` is rejected. Ignored on non-HNSW fields. |

### HighlightParams

Requests highlighted fragments for specific fields (Issue #1134). Highlighting
uses `SearchRequest.query` (or the lexical clause of a DSL query), the same
query that drives lexical scoring — `filter_query` never contributes
highlighted terms, and a vector-only request (no lexical query) produces no
highlights. Only `stored: true` text fields can be highlighted; other names
are silently skipped. See [Highlighting](../laurus/highlighting.md) for full
semantics.

| Field | Type | Description |
| :--- | :--- | :--- |
| `fields` | `repeated string` | Stored text fields to highlight. Required — a request with this unset or empty is rejected with `INVALID_ARGUMENT` |
| `max_fragments` | `optional uint32` | Maximum fragments per field (default: 5). `0` is rejected |
| `fragment_size` | `optional uint32` | Target fragment length in characters (default: 150). `0` is rejected |
| `tag` | `optional string` | HTML tag to wrap matches (default: `"mark"`). An empty string is treated as unset |
| `css_class` | `optional string` | CSS class added to the tag. An empty string is treated as unset |
| `require_field_match` | `optional bool` | Only use query terms that target the highlighted field (default: `true`) |
| `max_analyzed_chars` | `optional uint64` | Maximum characters of a field's text to analyze (default: 1,000,000) |
| `return_entire_field_if_no_highlight` | `optional bool` | Return the full field value as one fragment when nothing matched (default: `false`) |

### Highlights

| Field | Type | Description |
| :--- | :--- | :--- |
| `fragments` | `repeated string` | Highlighted fragments for one field, best fragment first |

### RescoreParams

Reorders the top `window_size` first-stage results (lexical, vector or
hybrid) with ColBERT-style late interaction over a `MultiVector` field
(Issue #1351). See
[Late-Interaction Rescore](../concepts/search/vector_search.md#late-interaction-rescore)
for the scoring and ordering rules.

| Field | Type | Description |
| :--- | :--- | :--- |
| `window_size` | `optional uint32` | How many top first-stage results to rescore, 1 to 10,000. Unset means 100 |
| `late_interaction` | `LateInteractionRescore` | The rescorer (a `oneof`; required) |

**LateInteractionRescore:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `field` | `string` | A `MultiVector` field |
| `vectors` | `VectorArrayValue` | The query's token vectors, packed row-major like a document value (1 to 1,024 vectors of the field's dimension). One of `vectors` and `text` is required |
| `text` | `string` | Query text, embedded by the field's token-level embedder (a `candle_colbert` one) |

The engine validates the values: an out-of-range window, a field that is not
a `MultiVector` field, the wrong number or dimension of vectors, text for a
field without a token-level embedder, or a rescore combined with
`lexical_params.sort_by` is rejected with `INVALID_ARGUMENT`, as is a
`RescoreParams` without `late_interaction` or a query.

### GroupByParams

Folds the ranked results (after fusion and rescore) that share a field's
value into groups, ordered by each group's best result (Issue #1297). See
[Result Grouping](../concepts/search/result_grouping.md) for the rules.

| Field | Type | Description |
| :--- | :--- | :--- |
| `field` | `string` | `_id`, or a single-valued, stored `Text`, `Integer`, `Float`, `Boolean` or `DateTime` field with `doc_values`. A result with no value forms a group of its own |
| `group_size` | `optional uint32` | Results kept per group, the returned one included, 1 to 100. Unset means 1 |

The engine validates the values: a field that cannot group, a `group_size`
outside 1 to 100, or an `offset + limit` above 10,000 is rejected with
`INVALID_ARGUMENT`.

### TrackTotalHits

How far a search counts its matches (Issue #1472). One of the fields of
`oneof mode` is set. An unset `track_total_hits`, `exact: false` and a
message without `mode` count nothing, which costs nothing.

| Field | Type | Description |
| :--- | :--- | :--- |
| `up_to` | `uint64` | Count exactly up to this many matches. From it on, the total is a lower bound: `value` is `up_to` and `relation` is `TOTAL_HITS_RELATION_AT_LEAST`. `0` is rejected with `INVALID_ARGUMENT` |
| `exact` | `bool` | `true` counts every match, exactly; `false` counts nothing |

Counting has a cost: until the count reaches the threshold, the search
cannot skip the documents that block-max pruning would skip, so a higher
threshold, or `exact`, is slower for a query with many matches. What the
total counts for each kind of search (exactly or as a lower bound for a
lexical search, as a lower bound for a vector or hybrid search, documents
rather than groups with `group_by`) is described in
[Total hits](../laurus/engine.md#total-hits).

### SpellCorrectionParams

How a search corrects the spelling of its query (Issue #1960), the `laurus`
crate's `SpellCorrection`; see
[Spell Correction in a Search](../laurus/spelling_correction.md#spell-correction-in-a-search).
The search counts its matches as far as the thresholds need, whatever
`track_total_hits` asks. When its total is below `suggest_below`, each word
of `query` gets suggestions from the terms of its field, and `query` with its
words replaced by them (a collation) is searched to see that it finds
documents: the best suggestion of each word first, then the next
combinations, best first, up to `max_collation_tries` tries and
`max_collations` collations found (Issue #1991; see
[Which Collations Are Tried](../laurus/spelling_correction.md#which-collations-are-tried)).
An unset field keeps the `laurus` default.

| Field | Type | Description |
| :--- | :--- | :--- |
| `field` | `optional string` | The indexed Text field a word with no field is checked in. Unset means the schema's first default field |
| `suggest_below` | `optional uint64` | The words get suggestions when the search's total is below this. A hybrid search's total counts its vector hits too. Unset means 10 |
| `replace_below` | `optional uint64` | When the search's total is below this and a collation finds documents, the response's `results` and `total_hits` are those of the first collation found. Unset means 0: they are never replaced |
| `num_sug` | `optional uint32` | The most suggestions per word, 1 or more. Unset means 1 |
| `suggest_mode` … `comparator` | | The spell checker's settings, with the types, numbers and defaults of the [`Suggest`](#suggest) request (fields 5 to 14) |
| `max_collations` | `optional uint32` | The most collations returned, each one that found documents, 1 or more. Unset means 1 |
| `max_collation_tries` | `optional uint32` | How many combinations of the suggestions are taken, best first, to find the collations, 1 or more; each that changes `query` is searched. More combinations need more than one suggestion for a word (`num_sug`). Unset means 1 |
| `string_distance` | `StringDistance` | As in the [`Suggest`](#suggest) request (field 17, Issue #1994) |
| `break_words` | `bool` | Whether a word is also split into two terms of its field ("icecream" into "ice cream", a phrase in the collation), as Solr's `WordBreakSolrSpellChecker` does (field 18, Issue #1998; [Word Breaks](../laurus/spelling_correction.md#word-breaks)). False by default |
| `combine_words` | `bool` | Whether two adjacent words are also joined into one term of their field ("ice cream" into "icecream") (field 19, Issue #1998). False by default |
| `language_model` | `CollationLanguageModel` | Orders the collations to try by the score of an n-gram language model over a field of shingles instead of Solr's rank, so that of two suggestions for a word the one the next word fits is tried first (field 20, Issue #2004; [Ordering by a Language Model](../laurus/spelling_correction.md#ordering-by-a-language-model)). Unset keeps Solr's order |
| `readings` | `bool` | With `language_model`, whether each word also gets the terms of its field that read as it does, for a Japanese word typed with the wrong kanji for its reading; the field must record readings (field 21, Issue #2019; [Reading Candidates](../laurus/spelling_correction.md#reading-candidates)). False by default |

`CollationLanguageModel`, the `laurus` crate's type of that name; an unset
field keeps its default:

| Field | Type | Description |
| :--- | :--- | :--- |
| `field` | `string` | The indexed Text field of shingles whose n-grams are counted, analyzed with a shingle filter that emits unigrams, from the tokenizer and filters of the query's fields |
| `smoothing` | `Smoothing` | As in the [`SuggestPhrase`](#suggestphrase) request. Unset means stupid backoff with a discount of 0.4 |
| `real_word_error_likelihood` | `optional float` | The channel score of a word kept as written, above 0. Unset means 0.95 |
| `max_errors` | `optional float` | The most words a collation changes: from 1, a number; below 1, a share of the query's words, at least 1. Unset means every word |
| `gram_size` | `optional uint32` | The largest n-gram scored, 1 or more. Unset means the field's shingle filter's `max_shingle_size`, or 1 without one |
| `separator` | `optional string` | What joins an n-gram's words in the field's terms: the shingle filter's `token_separator`, not empty. Unset means a space |
| `confidence` | `optional float` | A collation is tried only when it scores above the query as written times this, 0 or more, as `SuggestPhrase`'s `confidence` (field 7, Issue #2019). Unset means no bound, or 1 with `readings` |

The engine validates the values: a `field` that is not an indexed Text
field, a setting it rejects, a `language_model` whose `field` is not an
indexed Text field or whose setting it rejects, and a `suggest_mode`,
`comparator` or `string_distance` number the server does not know are
rejected with `INVALID_ARGUMENT`, before anything is
searched, among them a `max_collations` or `max_collation_tries` of 0. So are
a `query` with more words to check than
[`max_suggest_tokens`](configuration.md#indexquery_limits-section), and a
`max_collation_tries` above
[`max_collation_tries`](configuration.md#indexquery_limits-section) of the
server (100 by default).

### SpellCorrectionResult

What a search's spell correction found (Issue #1960), in
`SearchResponse.spell_correction`.

| Field | Type | Description |
| :--- | :--- | :--- |
| `suggestions` | `repeated TokenSuggestions` | The suggestions for each word of the query that was checked, in the order of the query, each with its `field` and its byte offsets in `query`. Empty when the search found enough documents not to ask. In `SUGGEST_MODE_ALWAYS`, a word the index holds is its own first suggestion, as in Solr |
| `replaced` | `bool` | Whether the response's `results` and `total_hits` are those of the first collation |
| `collations` | `repeated Collation` | The collations that found documents, best first, at most `max_collations` (Issue #1991). Empty when the search found enough documents not to ask, or no collation tried found any |

Fields 2 and 3, the one collation and its total before Issue #1991, are
reserved.

### Collation

A collation that found documents (Issue #1991).

| Field | Type | Description |
| :--- | :--- | :--- |
| `query` | `string` | The query with some of its words replaced by their suggestions |
| `total_hits` | `optional TotalHits` | Its total, counted as `track_total_hits` asked; unset when it asked for none. For a hybrid query that unites its parts, the total of its words alone, which it was tried with |
| `corrections` | `repeated Correction` | The words it replaced, in the order of the query: each its `token` as analyzed, its byte offsets in the query (`start_offset`, `end_offset`, `uint64`) and the `word` put in its place |

### TotalHits

| Field | Type | Description |
| :--- | :--- | :--- |
| `value` | `uint64` | The number of matching documents, or a lower bound of it |
| `relation` | `TotalHitsRelation` | `TOTAL_HITS_RELATION_EXACT`: `value` is the number of matching documents. `TOTAL_HITS_RELATION_AT_LEAST`: at least `value` documents match |

### SearchResult

| Field | Type | Description |
| :--- | :--- | :--- |
| `id` | `string` | External document ID |
| `score` | `float` | Relevance score; for a rescored result, its late-interaction (MaxSim) score |
| `document` | `Document` | Document content |
| `highlights` | `map<string, Highlights>` | Highlighted fragments per field named in `SearchRequest.highlight.fields`. A field with no highlight is absent from this map |
| `group_key` | `Value` | With `group_by`: the value this result's group shares. Unset for an ungrouped search and for a result without a value |
| `inner_hits` | `repeated SearchResult` | With `group_by`: the group's next best results, in ranking order. Each carries the same `group_key` and has no `inner_hits` of its own |
| `distance` | `optional double` | The distance in meters of the document's closest point from the center of the request's `distance`, or else of its `sort_by` (Issue #2143). Unset when the request has neither, and for a document without a point |

### Example

```json
{
  "query": "body:rust",
  "query_vectors": [
    {"vector": [0.1, 0.2, 0.3], "weight": 1.0}
  ],
  "limit": 10,
  "fusion": {
    "rrf": {"k": 60}
  },
  "field_boosts": {
    "title": 2.0
  }
}
```

### Example: Sorting by Distance

The cafes nearest to Tokyo Station first, each with its distance:

```json
{
  "query": "category:cafe",
  "limit": 10,
  "lexical_params": {
    "sort_by": {
      "field": "location",
      "center": {"geo": {"latitude": 35.6812, "longitude": 139.7671}}
    }
  }
}
```

### Example: Highlighting

```json
{
  "query": "body:rust",
  "limit": 10,
  "highlight": {"fields": ["body"], "max_fragments": 2, "tag": "em"}
}
```

A matching hit's `SearchResult` then carries:

```json
{
  "id": "doc1",
  "score": 1.2,
  "document": {"fields": {"body": {"text_value": "Rust is great"}}},
  "highlights": {"body": {"fragments": ["<em>Rust</em> is great"]}}
}
```

### Example: Rescore

A hybrid first stage whose top 100 results are rescored by a ColBERT
embedder on `body_colbert`:

```json
{
  "query": "body:lifetimes body_vec:\"how do lifetimes work\"",
  "limit": 10,
  "rescore": {
    "window_size": 100,
    "late_interaction": {"field": "body_colbert", "text": "how do lifetimes work"}
  }
}
```

With pre-computed query token vectors instead of text:

```json
{
  "late_interaction": {
    "field": "body_colbert",
    "vectors": {"dimension": 2, "values": [1.0, 0.0, 0.0, 1.0]}
  }
}
```

### Example: Grouping

Documents added as chunks with `AddDocuments` share their `_id`; grouping by
it returns each document once, with up to one more of its chunks:

```json
{
  "query": "body:rust",
  "limit": 10,
  "group_by": {"field": "_id", "group_size": 2}
}
```

Each `SearchResult` is then a group's best chunk:

```json
{
  "id": "manual",
  "score": 0.012571429,
  "document": {"fields": {"body": {"text_value": "Rust ownership rules for Rust programs"}}},
  "group_key": {"text_value": "manual"},
  "inner_hits": [
    {
      "id": "manual",
      "score": 0.012359549,
      "document": {"fields": {"body": {"text_value": "Borrowing in Rust"}}},
      "group_key": {"text_value": "manual"}
    }
  ]
}
```

---

## Time Limit and Cancellation

`Search`, `SearchStream`, `SearchBatch`, `Suggest` and `SuggestPhrase` each
run under the server's time limit, `server.search_timeout_ms` (30 seconds by default; `0`
for none; see [Configuration](configuration.md)), counted from when the
server starts the call, waiting for the index included (Issue #1965). A
call past it stops its work, frees the index, and fails with
`DEADLINE_EXCEEDED`:

```text
Deadline exceeded: the request ran past the server's time limit of 30000 ms; raise server.search_timeout_ms (--search-timeout-ms, LAURUS_SEARCH_TIMEOUT_MS), or set it to 0 for none
```

A `SearchBatch` runs all its queries under one limit. A call also stops
when its client cancels it or goes away, and when the client's own deadline
(`grpc-timeout`) passes first: tonic then ends the call with `CANCELLED`
(`Timeout expired`), which a gRPC client that counts its deadline itself
does not see, as it has already ended the call with its own error. A
lexical `timeout_ms` past its limit fails the search with
`DEADLINE_EXCEEDED` too, naming `timeout_ms`.

### Partial Results

A search whose request sets `allow_partial_results` returns the hits it
collected when its time limit cuts it, instead of failing (Issue #1980).
`SearchResponse.partial` is then `true`, `partial_reason` names the limit
and the stage it cut, such as
`the request ran past 90% of the server's time limit of 30000 ms while scanning postings`,
and `total_hits`, if the request asked for it, is a lower bound
(`TOTAL_HITS_RELATION_AT_LEAST`) when the cut stopped the count; a cut
while highlighting leaves it exact.

- **The limit.** Such a search stops at 90% of
  `server.search_timeout_ms`, which leaves the call the rest to read the
  page's documents and answer. The call itself still ends with
  `DEADLINE_EXCEEDED` at the full limit when its work is not done by then:
  when it waits for the index, or for an embedding, which is not stopped
  while it is awaited, past the full limit, or when reading the page
  takes the rest of the time. A lexical `timeout_ms` cuts it
  too. A search that does not allow partial results runs to the full
  limit, as before.
- **What it returns.** The results are correct over the part searched:
  each one matches, in the order of what was searched. A stage whose
  partial work would give wrong results gives none instead, such as a
  filter, a term expansion (wildcard, prefix, regexp, fuzzy), a parallel
  Boolean query, or vector scores summed over several query vectors or
  fields; the engine's
  [Partial results](../laurus/engine.md#partial-results) lists each
  stage.
- **What it does not do.** A call that is cancelled, or whose client goes
  away, is never partial. A `Suggest` or `SuggestPhrase` call fails at its
  limit.
- **Each query of a `SearchBatch`** reads its own `allow_partial_results`
  and has its own mark. A query that does not allow partial results and
  is cut fails the whole batch, as before.
- **`SearchStream`** rejects `allow_partial_results` with
  `INVALID_ARGUMENT`, as its messages have no place for the mark.

## Error Handling

gRPC errors are returned as standard `Status` codes:

| Laurus Error | gRPC Status | When |
| :--- | :--- | :--- |
| Schema / Query / Field / Invalid argument / JSON | `INVALID_ARGUMENT` | Malformed request or schema, a schema the engine cannot use (such as an analyzer that is not defined), unknown field in a query, a search whose `offset + limit` exceeds `max_result_window`, a search or suggest past a limit of [`[index.query_limits]`](configuration.md#indexquery_limits-section) or a fuzzy term of more than 2 edits |
| No index open | `FAILED_PRECONDITION` | RPC called before `CreateIndex` |
| Writes stopped | `FAILED_PRECONDITION` | A write, commit or field change after an earlier write failed at or after its write-ahead-log append; restart the server to replay the log, which applies that write whole if its record reached the log in full, and otherwise not at all (see [Failed Writes](../laurus/persistence.md#failed-writes)). A write whose call is cancelled, whose deadline expires or whose client disconnects does not stop writes: each of its documents is either applied in full or not written at all |
| Leftover store | `FAILED_PRECONDITION` | `CreateIndex` over a data directory that has a `store/` but no `schema.toml` |
| Index already exists | `ALREADY_EXISTS` | `CreateIndex` called twice, over an index another process created, or while another process creates or opens an index in the data directory |
| Deadline exceeded | `DEADLINE_EXCEEDED` | A search or suggest past `server.search_timeout_ms` or a lexical `timeout_ms` (see [Time Limit and Cancellation](#time-limit-and-cancellation)), unless a search that allows [partial results](#partial-results) is cut before the call's limit |
| Operation cancelled | `CANCELLED` | A search or suggest whose client cancelled it or went away |
| Not implemented | `UNIMPLEMENTED` | Feature not yet supported |
| Internal errors | `INTERNAL` | I/O, storage, or unexpected errors, a Lindera dictionary that cannot be loaded |
