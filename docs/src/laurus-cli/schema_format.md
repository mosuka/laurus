# Schema Format Reference

The schema file defines the structure of your index — what fields exist, their types, and how they are indexed. Laurus uses TOML format for schema files.

## Overview

A schema consists of five top-level elements:

```toml
# Policy for fields not declared below. Optional — defaults to "dynamic".
dynamic_field_policy = "dynamic"

# Fields to search by default when a query does not specify a field.
default_fields = ["title", "body"]

# Custom analyzer definitions, referenced by name from Text fields. Optional.
[analyzers.<analyzer_name>]
# ... tokenizer, char_filters, token_filters

# Embedder definitions, referenced by name from vector fields. Optional.
[embedders.<embedder_name>]
# ... type and type-specific options

# Field definitions. Each field has a name and a typed configuration.
[fields.<field_name>.<FieldType>]
# ... type-specific options
```

- **`dynamic_field_policy`** — How the engine treats fields present in an ingested document but **absent** from this schema. Accepted values: `"strict"`, `"dynamic"`, `"ignore"`. Defaults to `"dynamic"`. See [Dynamic Schema](../concepts/schema_and_fields.md#dynamic-schema) for the full semantics and the warning about silent truncation under `"dynamic"`.
- **`default_fields`** — A list of field names used as default search targets by the [Query DSL](../concepts/query_dsl.md). Only lexical fields (Text, Integer, Float, etc.) can be default fields. This key is optional and defaults to an empty list.
- **`analyzers`** — A map of names to custom text-analysis pipelines. A Text field uses one by naming it in its `analyzer` option. Optional. See [Analyzers](#analyzers).
- **`embedders`** — A map of names to embedding models. A vector field uses one by naming it in its `embedder` option. Optional. See [Embedders](#embedders).
- **`fields`** — A map of field names to their typed configuration. Each field must specify exactly one field type.

### Unknown keys

Every table takes only the keys this page lists for it: the top level, a field option, an analyzer definition and each of its components, a builtin analyzer table, an embedder and a quantizer. A key that is not listed, such as a misspelled `indexd`, or `words` on a `lowercase` filter, which takes no parameters, is an error that names the key, rather than a setting that silently keeps its default (Issue #1700). `create index` then creates nothing:

```toml
# schema.toml
[fields.title.Text]
indexd = false
```

```text
$ laurus --index-dir index create index --schema schema.toml
Error: Failed to parse schema TOML

Caused by:
    Schema error: invalid schema TOML: TOML parse error at line 2, column 1
      |
    2 | indexd = false
      | ^^^^^^
    unknown field `indexd`, expected one of `indexed`, `stored`, `multi_valued`, `position_increment_gap`, `term_vectors`, `doc_values`, `highlight_offsets`, `readings`, `analyzer`
```

The same rule applies to the `schema.toml` of an existing index. laurus writes only keys it knows there, so an unknown key in it was added by hand or by a newer laurus; such an index does not open, and the error names the file and the key. Here `index/schema.toml` was edited to hold the same `indexd`:

```text
$ laurus --index-dir index get stats
Error: Failed to read schema file

Caused by:
    Schema error: index/schema.toml: invalid schema TOML: TOML parse error at line 2, column 1
      |
    2 | indexd = false
      | ^^^^^^
    unknown field `indexd`, expected one of `indexed`, `stored`, `multi_valued`, `position_increment_gap`, `term_vectors`, `doc_values`, `highlight_offsets`, `readings`, `analyzer`
```

Remove the key, or open the index with the laurus version that wrote it. A new optional key is written to `schema.toml` only when it is set to something other than its default, so only an index that uses a newer setting stops opening on an older version.

## Field Naming

- Field names are strings (e.g., `title`, `body_vec`, `created_at`), with the rules below.
- **Field names starting with `_` are reserved** for the engine. The only allow-listed name is `_id` (managed automatically). Declaring any other `_`-prefixed field is rejected when the index is created, with `Field name '_score' is reserved: names starting with '_' are reserved for system fields (allowed: '_id')`; `create index` creates nothing. An index created before this check keeps opening, and the field stays unusable — a document that sets it is still rejected at ingestion, exactly as it is today.
- **Field names cannot contain `:`** (Issue #2007). The index keys a term as `<field>:<term>`, so fields such as `a` and `a:b` would mix up their terms in merges and field rebuilds; neither query syntax can name such a field either. Declaring one is rejected when the index is created, with `Field name 'a:b' is invalid: ':' separates a field from its terms in the index, so a field name cannot contain it`; `create index` creates nothing. `add field` rejects the name the same way, and so does ingestion for a document that carries such a key, under every `dynamic_field_policy` (`Ignore` included). Unlike a reserved name, an index created before this check no longer opens, with the same message followed by `; an index holding such a field mixes its terms with another field's in merges and field rebuilds, so rebuild it from the source data with the field renamed (renaming the field in schema.toml does not repair the data already written)`. Opening checks both the schema and the field names the index's segments record, so renaming the field in `schema.toml` does not open the index again (for an index written before the segments recorded their fields, it opens but the mixed-up data stays): ingest the documents again into a new index.
- Field names must be unique within a schema.

## Field Types

Fields fall into two categories: **Lexical** (for keyword/full-text search) and **Vector** (for similarity search). A single field cannot be both.

### Lexical Fields

#### Text

Full-text searchable field. Text is processed by the analysis pipeline (tokenization, normalization, stemming, etc.).

```toml
[fields.title.Text]
indexed = true               # Whether to index this field for search
stored = true                # Whether to store the original value for retrieval
multi_valued = false         # Whether to accept arrays of strings (Issue #1175)
position_increment_gap = 100 # Positions skipped between the elements of a multi-valued field
term_vectors = true          # Whether to store term positions (for phrase and span queries)
doc_values = true            # Whether to also copy the value into DocValues (for sorting/faceting)
analyzer = "standard"        # Analyzer for indexing and querying this field
```

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `indexed` | `bool` | `true` | Enables searching this field |
| `stored` | `bool` | `true` | Stores the original value so it can be returned in results |
| `multi_valued` | `bool` | `false` | Accept arrays of strings; a term query matches if **any** element contains the term (Lucene-style "any match"); a phrase query never spans two elements unless its slop reaches `position_increment_gap` |
| `position_increment_gap` | `integer` | `100` | Positions skipped between the elements of a multi-valued field (Lucene `positionIncrementGap`); `0` numbers the elements as if concatenated. Ignored unless `multi_valued = true` |
| `term_vectors` | `bool` | `true` | Stores term positions, read by phrase and span queries; highlighting does not use them |
| `doc_values` | `bool` | `true` | Copies the value into DocValues, the column-oriented store [sorting](../laurus/faceting.md) and faceting/aggregation read from. Takes effect only when `stored` is also `true` — see [Common option: `doc_values`](#common-option-doc_values) below |
| `highlight_offsets` | `bool` | `false` | Stores the field's tokens, so a search highlights the field without analyzing each hit's text again. Takes effect only when `indexed` and `stored` are both `true` — see [Stored tokens for highlighting](../concepts/schema_and_fields.md#stored-tokens-for-highlighting) |
| `readings` | `bool` | `false` | Counts how the field's terms are read, as its analyzer gives their readings (a Lindera tokenizer with `reading` set), for spell correction to suggest the terms that read as a word does. Takes effect only when `indexed` is `true` — see [Reading counts](../concepts/schema_and_fields.md#reading-counts) |
| `analyzer` | `string` or table | *(omit)* | Analyzer used both when indexing and when parsing queries against this field. A string names a built-in analyzer (`"standard"`, `"english"`, `"keyword"`, `"simple"`, `"noop"`) or an entry in [`[analyzers.*]`](#analyzers). A table selects a parameterized built-in preset; today only `{ language = "japanese", mode = "normal", dict = "<path>" }`, which also takes `user_dict` and `reading` as the `"lindera"` tokenizer does (see [Text Analysis](../concepts/analysis.md#configuring-per-field-analyzers-from-a-schema)). When omitted, `"standard"` is used |

The interactive generator (`laurus create schema`, see [Generating a Schema](#generating-a-schema)) asks whether a Text field is multi-valued and, when it is, for its position increment gap.

#### Integer

64-bit signed integer field. Supports range queries and exact match.

```toml
[fields.year.Integer]
indexed = true
stored = true
multi_valued = false
doc_values = true
```

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `indexed` | `bool` | `true` | Enables exact-match queries and indexes the values in a BKD tree for range queries; without it, a range query scans the stored documents |
| `stored` | `bool` | `true` | Stores the original value |
| `multi_valued` | `bool` | `false` | Accept arrays of integers; range queries match if **any** value satisfies the predicate (Lucene-style "any match" with constant scoring) |
| `doc_values` | `bool` | `true` | See [Common option: `doc_values`](#common-option-doc_values) below |

#### Float

64-bit floating point field. Supports range queries.

```toml
[fields.rating.Float]
indexed = true
stored = true
multi_valued = false
doc_values = true
```

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `indexed` | `bool` | `true` | Indexes the values in a BKD tree for range queries; without it, a range query scans the stored documents |
| `stored` | `bool` | `true` | Stores the original value |
| `multi_valued` | `bool` | `false` | Accept arrays of floats; range queries match if **any** value satisfies the predicate (Lucene-style "any match" with constant scoring) |
| `doc_values` | `bool` | `true` | See [Common option: `doc_values`](#common-option-doc_values) below |

#### Boolean

Boolean field (`true` / `false`).

```toml
[fields.published.Boolean]
indexed = true
stored = true
multi_valued = false
doc_values = true
```

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `indexed` | `bool` | `true` | Enables filtering by boolean value |
| `stored` | `bool` | `true` | Stores the original value |
| `multi_valued` | `bool` | `false` | Accept arrays of booleans; a term query (`flags:true`) matches if **any** element equals the queried value (Lucene-style "any match"); repeated elements raise the term frequency, not the hit count |
| `doc_values` | `bool` | `true` | See [Common option: `doc_values`](#common-option-doc_values) below |

#### DateTime

UTC timestamp field. Supports range queries.

```toml
[fields.created_at.DateTime]
indexed = true
stored = true
multi_valued = false
doc_values = true
```

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `indexed` | `bool` | `true` | Indexes the instants in a BKD tree for range queries; without it, a range query scans the stored documents |
| `stored` | `bool` | `true` | Stores the original value |
| `multi_valued` | `bool` | `false` | Accept arrays of instants; range queries match if **any** instant satisfies the predicate (Lucene-style "any match") |
| `doc_values` | `bool` | `true` | See [Common option: `doc_values`](#common-option-doc_values) below |

#### Geo

Geographic point field (latitude/longitude). Supports the `geo_distance` (radius), `geo_bbox` (bounding box), `geo_nearest` (k-NN), `geo_polygon` and `geo_polyline` queries.

```toml
[fields.location.Geo]
indexed = true
stored = true
multi_valued = false
doc_values = true
```

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `indexed` | `bool` | `true` | Enables geo queries (`geo_distance`, `geo_bbox`, `geo_nearest`, `geo_polygon`, `geo_polyline`) |
| `stored` | `bool` | `true` | Stores the original value |
| `multi_valued` | `bool` | `false` | Accept arrays of points; distance / bounding-box queries match if **any** point satisfies the predicate (Lucene-style "any match"), scoring the document by its closest point |
| `doc_values` | `bool` | `true` | See [Common option: `doc_values`](#common-option-doc_values) below |

#### Geo3d

3D Earth-Centered Earth-Fixed (ECEF) Cartesian point field (x / y / z in meters). Supports the `geo3d_distance` (sphere), `geo3d_bbox` (3D AABB), `geo3d_nearest` (k-NN), `geo3d_polyline` (within a distance of a polyline), and `geo3d_polygon` (direction from the Earth's centre inside a polygon) queries. See [3D Geographic Search (ECEF)](../concepts/geo3d.md) for the coordinate system and the `wgs84_to_ecef` / `ecef_to_wgs84` conversion utilities.

```toml
[fields.position.Geo3d]
indexed = true
stored = true
multi_valued = false
doc_values = true
```

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `indexed` | `bool` | `true` | Enables 3D geo queries (`geo3d_distance`, `geo3d_bbox`, `geo3d_nearest`, `geo3d_polyline`, `geo3d_polygon`) |
| `stored` | `bool` | `true` | Stores the original `(x, y, z)` value |
| `multi_valued` | `bool` | `false` | Accept arrays of points; `geo3d_distance` / `geo3d_bbox` / `geo3d_nearest` / `geo3d_polyline` / `geo3d_polygon` queries match if **any** point satisfies the predicate (Lucene-style "any match"), scoring the document by its closest point where the score depends on a distance |
| `doc_values` | `bool` | `true` | See [Common option: `doc_values`](#common-option-doc_values) below |

#### Bytes

Raw binary data field. Not indexed — stored only.

```toml
[fields.thumbnail.Bytes]
stored = true
multi_valued = false
```

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `stored` | `bool` | `true` | Stores the binary data |
| `multi_valued` | `bool` | `false` | Accept arrays of byte strings; a `Bytes` field is never indexed, so unlike every other `multi_valued` option this has no "any match" query semantics — it only governs the stored shape and ingestion arity |

`BytesOption` has no `doc_values` setting: a `Bytes` value is never written to
DocValues regardless, since neither sorting nor faceting can do anything with
it.

#### Common option: `doc_values`

Every lexical field option above except `BytesOption` carries a `doc_values`
option, controlling whether the value is also copied into DocValues — the
column-oriented store [sorting](../laurus/faceting.md) and faceting/aggregation
read from. The effective rule: a DocValues column is written only when
`stored` and `doc_values` are both `true`. Setting `doc_values: false` with
`stored: false` is silently ignored (not an error). Turning `doc_values` off
for a field that is never sorted or faceted on shrinks its segment footprint,
since the value is then written once (to the stored document) instead of
twice; the field remains fully searchable and retrievable either way — sorting
and faceting on it simply fall back to the stored document.

#### Editing an existing lexical field

A change that [`laurus update field`](commands.md#update-field) applies by rewriting a lexical field's segments cannot be made by editing `schema.toml`: the segments written before the edit would keep the old option, and searches would read them differently from those written after it. Such changes are those `laurus update field` classifies as `Reindex` or `Destructive`, for example a `Text` field's `analyzer`, `term_vectors` turned on, the field's type, `indexed` turned on, or turned off on an `Integer`, `Float`, `DateTime` or `Geo` field, `doc_values` turned on, and `multi_valued` turned off. The index's `segments.json` records the option each lexical field was written with, and an index whose `schema.toml` gives a field an option that differs by such a change fails to open (Issue #1873).

For example, with `indexed = false` set on an `Integer` field `v` that holds documents, opening the index fails with:

```text
Invalid argument: lexical field 'v': its segments were written with Integer(IntegerOption { indexed: true, stored: true, multi_valued: false, doc_values: true }), and the schema gives Integer(IntegerOption { indexed: false, stored: true, multi_valued: false, doc_values: true }), a change that rewrites them (classified as Reindex); open the index with the field as it was written, then apply the change to the open index with update_field and `reindex` enabled
```

To open the index, set the field back to the option the message says it was written with. Then change it on the open index with [`laurus update field`](commands.md#update-field) and `--reindex`, which rewrites the segments.

When `laurus update field` was interrupted after it rewrote the segments, by a crash or a failed save of `schema.toml`, the option the message names is the one the command was changing the field to. Set the field to it, and keep the field's entry under `pending_reindex` if there is one: the command saves `schema.toml` with that entry before it discards any document's data, and the entry is how the index reports that the change may have discarded some (Issue #1875).

A change that rewrites nothing still opens: `stored`, `doc_values` or `term_vectors` turned off, and every other change `laurus update field` classifies as `MetadataOnly`. It applies to the documents written afterwards, and the index records it once it writes under it.

Exceptions:

- An index that holds no segment yet takes any option.
- An index whose segments hold no data of the field fails all the same: nothing cheap tells that apart.
- An index written before this check records nothing until its next commit, whichever fields the commit touches, and an edit made before then is not detected. A build older than the record drops it when it rewrites `segments.json`.
- A change of a named analyzer's definition under `[analyzers]` is not detected: the field's option still names the same analyzer.
- A field removed from `schema.toml` keeps its data in the segments. Once the index has been written without the field, it has no record of it, and adding the field back under another option is not checked.

### Vector Fields

Vector fields are indexed for approximate nearest neighbor (ANN) search. They require a `dimension` (the length of each vector) and a `distance` metric.

#### Hnsw

Hierarchical Navigable Small World graph index. Best for most use cases — offers a good balance of speed and recall.

```toml
[fields.body_vec.Hnsw]
dimension = 384
distance = "Cosine"
m = 16
ef_construction = 200
base_weight = 1.0
```

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `dimension` | `integer` | `128` | Vector dimensionality (must match your embedding model). At least 1 |
| `distance` | `string` | `"Cosine"` | Distance metric (see [Distance Metrics](#distance-metrics)) |
| `m` | `integer` | `16` | Max bi-directional connections per node. Higher = better recall, more memory. At least 2 |
| `ef_construction` | `integer` | `200` | Search width during index construction. Higher = better quality, slower build. At least 1 |
| `base_weight` | `float` | `1.0` | Relative priority vs. other vector fields searched together; no effect on lexical-vs-vector fusion balance (see [Vector Search → Weights](../concepts/search/vector_search.md#weights)) |
| `quantizer` | `object` | `"Scalar8Bit"` | Quantization method: `"Scalar8Bit"`, `"Float16"`, or a `ProductQuantization` table (see [Quantization](#quantization)). Mandatory; default keeps the int8 format introduced in Issue #481 Stage 1. |
| `rerank_storage` | `string` | *(omit)* | Optional Stage 2 rerank sidecar (see [Rerank Storage](#rerank-storage)). `"F32"` enables a per-field f32 sidecar so search can rescore int8 candidates against the original vectors. Omit to keep Stage 1 int8-only behavior. |
| `pq_codebook_path` | `string` | *(omit)* | Storage-relative file name of a shared PQ codebook (Issue #631); only meaningful with a `ProductQuantization` quantizer. Train it with `laurus train pq-codebook`; commits then encode against it instead of re-training k-means per segment. When set but not yet trained, commits fail loudly (no silent fallback). Omit to train per segment. |
| `embedder` | `string` | *(omit)* | Name of an entry in [`[embedders.*]`](#embedders). Text (or image) values given for this field are then embedded with that model, both when indexing and when searching. Omit to supply precomputed vectors only |

**Tuning guidelines:**

- `m`: 12–48 is typical. Use higher values for higher-dimensional vectors.
- `ef_construction`: 100–500. Higher values produce a better graph but increase build time.
- `dimension`: Must exactly match the output dimension of your embedding model (e.g., 384 for `all-MiniLM-L6-v2`, 768 for `BERT-base`, 1536 for `text-embedding-3-small`).

#### Flat

Brute-force linear scan index. Provides exact results with no approximation. Best for small datasets (< 10,000 vectors).

```toml
[fields.embedding.Flat]
dimension = 384
distance = "Cosine"
base_weight = 1.0
```

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `dimension` | `integer` | `128` | Vector dimensionality. At least 1 |
| `distance` | `string` | `"Cosine"` | Distance metric (see [Distance Metrics](#distance-metrics)) |
| `base_weight` | `float` | `1.0` | Relative priority vs. other vector fields searched together; no effect on lexical-vs-vector fusion balance (see [Vector Search → Weights](../concepts/search/vector_search.md#weights)) |
| `quantizer` | `object` | `"Scalar8Bit"` | Quantization method: `"Scalar8Bit"` or `"Float16"` (see [Quantization](#quantization)). Mandatory; default keeps the int8 format introduced in Issue #481 Stage 1. |
| `rerank_storage` | `string` | *(omit)* | Optional Stage 2 rerank sidecar (see [Rerank Storage](#rerank-storage)); supported by all three vector index types since #932. `"F32"` enables the per-field f32 sidecar so search can rescore int8 candidates against the original vectors. |
| `embedder` | `string` | *(omit)* | Name of an entry in [`[embedders.*]`](#embedders); see [Hnsw](#hnsw) |

#### Ivf

Inverted File Index. Clusters vectors and searches only a subset of clusters. Suitable for very large datasets.

```toml
[fields.embedding.Ivf]
dimension = 384
distance = "Cosine"
n_clusters = 100
n_probe = 1
base_weight = 1.0
```

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `dimension` | `integer` | *(required)* | Vector dimensionality. At least 1 |
| `distance` | `string` | `"Cosine"` | Distance metric (see [Distance Metrics](#distance-metrics)) |
| `n_clusters` | `integer` | `100` | Number of clusters. More clusters = finer partitioning. At least 1 |
| `n_probe` | `integer` | `1` | Least number of clusters to search at query time. Higher = better recall, slower. At least 1 |
| `base_weight` | `float` | `1.0` | Relative priority vs. other vector fields searched together; no effect on lexical-vs-vector fusion balance (see [Vector Search → Weights](../concepts/search/vector_search.md#weights)) |
| `quantizer` | `object` | `"Scalar8Bit"` | Quantization method: `"Scalar8Bit"` or `"Float16"` (see [Quantization](#quantization)). Mandatory; default keeps the int8 format introduced in Issue #481 Stage 1. |
| `rerank_storage` | `string` | *(omit)* | Optional Stage 2 rerank sidecar (see [Rerank Storage](#rerank-storage)); supported by all three vector index types since #932. `"F32"` enables the per-field f32 sidecar so search can rescore int8 candidates against the original vectors. |
| `embedder` | `string` | *(omit)* | Name of an entry in [`[embedders.*]`](#embedders); see [Hnsw](#hnsw) |

> **Note:** Unlike Hnsw and Flat, the `dimension` field in Ivf is **required** and has no default value.
>
> **Note:** Creating an index, `laurus add field` and [`laurus update field`](commands.md#update-field) reject a value below the minimum in the tables above for Hnsw, Flat and Ivf (Issue #1479): with `m` below 2 every document write failed, and with `n_probe` 0 every search returned no hits. An index created with such a value before the check still opens, with a warning in the log; fix the field with `laurus update field`.

**Tuning guidelines:**

- `n_clusters`: A common heuristic is `sqrt(N)` where N is the total number of vectors.
- `n_probe`: Start with 1 and increase until recall is acceptable. Typical range is 1–20.

#### MultiVector

Every token vector of a document (for example ColBERT-style per-token embeddings), kept for late-interaction rescoring. It has no ANN index and is not a vector-search target; see [Multi-Vector Fields](../concepts/schema_and_fields.md#multi-vector-fields).

```toml
[fields.body_colbert.MultiVector]
dimension = 128
distance = "Cosine"
storage = "Int8"  # optional; omit for F32 (exact, default)
pool_factor = 2   # optional; omit (or 1) to keep every token vector
```

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `dimension` | `integer` | `128` | Dimensionality of every token vector |
| `distance` | `string` | `"Cosine"` | Token similarity: `"Cosine"` (vectors are L2-normalized when written) or `"DotProduct"`. Other metrics are rejected, and `"Binary"` storage requires `"Cosine"` |
| `storage` | `string` | `"F32"` | On-disk element kind of the token vectors: `"F32"` (exact, 4 bytes/element), `"F16"` (2 bytes/element, ~2⁻¹¹ relative error/element), `"Int8"` (~1 byte/element plus a small per-vector scale, `dimension + 2` bytes/row total), or `"Binary"` (1 bit/element, `ceil(dimension / 8)` bytes/row, against a center the field learns once it holds 2,048 token vectors; segments written before that are `F16`). See [MultiVector Storage](../concepts/indexing/vector_indexing.md#multivector-storage). Changing it on an existing field requires a reindex |
| `pool_factor` | `integer` | `1` | Token pooling: each document keeps about `1 / pool_factor` of its token vectors (the first one, then cluster means). `1` keeps them all; `0` is rejected. Turning it on for an existing field requires a reindex; changing or turning off a factor in use discards the field's data. See [Token pooling](../concepts/indexing/vector_indexing.md#token-pooling) |
| `embedder` | `string` | -- | Name of a token-level embedder (`type = "candle_colbert"`) declared under `[embedders]`. When set, documents may give the field text, which is embedded into token vectors (see [Embedders](#embedders)) |

A document's value is an array of equal-length numeric arrays, between 1 and 8,192 of them, or text when the field has an embedder. The field is not stored in the document store.

#### Editing an existing vector field

A vector field's files can only be read under the `dimension` and `distance` they were written with, and those of a `MultiVector` field by no other index kind, so these cannot be changed by editing `schema.toml`. The field's `segments.json` records them, and an index whose `schema.toml` gives the field another one fails to open (Issue #1547).

For example, with `dimension = 4` changed to `dimension = 8` for an `Hnsw` field `embedding` that holds a document:

```text
$ laurus search "title:hello"
Error: Invalid argument: vector field 'embedding': its files were written with kind Hnsw, dimension 4 and distance Cosine, so it cannot be opened with dimension 8
```

To open the index, set the field back to the values the message names. Then change them on the open index: [`laurus update field`](commands.md#update-field) with `--reindex` changes the `dimension`, the `distance`, or the kind to or from `MultiVector`, and discards the field's vectors. The field is left empty, so its documents need to be put again.

The kinds `Hnsw`, `Flat` and `Ivf` read each other's files, so a change between them keeps the field's vectors (Issue #1579). [`laurus update field`](commands.md#update-field) with `--reindex` rebuilds the field as the new kind at once. When `schema.toml` is edited instead, the index opens, and the segments already written keep their kind until a merge or a rebuild of the field rewrites them. Until then a search scans them exactly, which is slower than the index of the new kind when they are large, and laurus logs a warning when it opens the field.

Every other option of a vector field may still change in `schema.toml` while the index is closed: `quantizer`, `m`, `ef_construction`, `n_clusters`, `n_probe`, `rerank_storage`, `pq_codebook_path`, `base_weight` and `embedder`, and a `MultiVector` field's `storage` and `pool_factor`. Segments already written keep what they were written with until a reindex or a merge rewrites them. When the index is next opened, laurus syncs the edited `schema.toml` and the index directory before it writes anything under the new schema, so the edit survives a crash even if the editor did not sync it (Issue #1668; see [Durability of the index directory](../laurus/persistence.md#durability-of-the-index-directory) for Windows).

Exceptions:

- A field that holds no vector yet takes any kind, `dimension` and `distance`.
- An index written before this check records nothing until the next commit that changes the index, whichever fields the change touches. Until then, opening it fails only on what its segment files show, another `dimension` or a change of kind to or from `MultiVector`, and a change of `distance` is not detected. An open that cannot read a segment file's header does not record anything, so the next open checks the files again (Issue #1921).
- An index that an earlier build opened under a changed `dimension`, and that then took documents, holds segments of both, so no option opens it. Remove the field from `schema.toml`, open the index, and add the field again with `laurus add field`, which starts it empty.

## Distance Metrics

The `distance` option for vector fields accepts the following values:

| Value | Description | Use When |
| :--- | :--- | :--- |
| `"Cosine"` | Cosine distance (1 - cosine similarity). Default. | Normalized text/image embeddings |
| `"Euclidean"` | L2 (Euclidean) distance | Spatial data, non-normalized vectors |
| `"Manhattan"` | L1 (Manhattan) distance | Sparse feature vectors |
| `"DotProduct"` | Dot product (higher = more similar) | Embeddings trained for the dot product, normalized or not |
| `"Angular"` | Angular distance | Similar to cosine, but based on angle |

For most embedding models (BERT, Sentence Transformers, OpenAI, etc.), `"Cosine"` is the correct choice.

## Quantization

By default, vector fields are stored on disk as **8-bit
scalar-quantized integers** (Issue #481 Stage 1). Quantization is
mandatory; the previous "no quantization" mode no longer exists. The
`quantizer` option defaults to `Scalar8Bit` and can be omitted from
TOML.

### Scalar 8-bit (default)

Per-segment global affine quantization to `u8`. Compresses each `f32`
component to a single byte (~4x memory reduction) with negligible
recall loss in practice.

```toml
[fields.embedding.Hnsw]
dimension = 384
distance = "Cosine"
# quantizer = "Scalar8Bit"  # implicit default; can be omitted
```

### Product Quantization (HNSW-only)

Issue #481 Stage 3. Stores each vector as `subvector_count` one-byte
centroid indexes against a codebook of 256 centroids per sub-vector
(~16-64x compression). Supported by the HNSW index only: a Flat or IVF
field with it is rejected when the index is created or the field is
added or updated, and an index whose `schema.toml` already holds one
fails to open (Issue #1457). Such a field was stored as `Scalar8Bit`, so
setting its quantizer to `Scalar8Bit` reopens the index unchanged.
Usually paired with
[Rerank Storage](#rerank-storage) to recover recall.

```toml
[fields.embedding.Hnsw]
dimension = 384
distance = "Cosine"
# Optional (Issue #631): train the codebook once with
# `laurus train pq-codebook` and share it across segments instead of
# re-training k-means on every commit and merge.
pq_codebook_path = "embedding.pqcb"

[fields.embedding.Hnsw.quantizer.ProductQuantization]
subvector_count = 48
```

| Option | Type | Description |
| :--- | :--- | :--- |
| `subvector_count` | `integer` | Number of subvectors. Must be at least 1 and evenly divide `dimension`. |

Product Quantization and PQ FastScan support only the `Euclidean` and
`Cosine` distance metrics (Issue #1458); creating or updating a field with
another distance is rejected. An existing index with such a field still
opens with a warning. To repair it without losing vectors, use a non-PQ
quantizer with the same distance; changing the distance discards the field's
vectors.

Creating an index, `laurus add field` and [`laurus update field`](commands.md#update-field) reject a
`subvector_count` of 0 or one that does not divide `dimension`
(Issue #1491); before that check, such a field was accepted and a later
commit failed. An index created with one still opens, with a warning in the log,
and every document write to it fails until the field is repaired with
`laurus update field` and a valid `subvector_count` (with `--reindex`).
If the index does not open because a commit failed on it, set a valid
`subvector_count` in its `schema.toml` while it is closed.

By default the codebook is trained per segment (segments with fewer
than 256 vectors fall back to `Scalar8Bit`). With `pq_codebook_path`
set, segments encode against the shared pre-trained codebook instead:
commits get dramatically faster, and even tiny per-commit segments
stay on PQ — but a commit before the codebook has been trained fails
with an error naming the `laurus train pq-codebook` command to run
(never a silent fallback to per-segment training). See the
[`train` command](commands.md#train) for the training workflow.

### Float16

Issue #623. Stores each component as an IEEE 754 half-precision value:
2 bytes per dimension, half of f32 and twice `Scalar8Bit`. There is
nothing to train. Supported by the HNSW, Flat and IVF indexes, with
every distance metric.

```toml
[fields.embedding.Flat]
dimension = 384
distance = "Cosine"
quantizer = "Float16"
```

Changing `quantizer` on an existing field requires a reindex. A
`Scalar8Bit` field without `rerank_storage = "F32"` is rebuilt from its
int8 values, so re-ingest the documents to get full precision. laurus
builds that predate Float16 cannot open an index that contains Float16
segments. See
[Float16](../concepts/indexing/vector_indexing.md#float16-issue-623)
for the encoding, the loading modes and the measurements.

> **Breaking change (Issue #481 Stage 1):** schemas that explicitly
> set `quantizer` to a "none" value are no longer valid. Existing
> vector indexes built with a pre-Stage-1 laurus build cannot be
> read; rebuild from source data after upgrading.

## Rerank Storage

Optional Stage 2 sidecar (Issue #481) that keeps the original
full-precision vectors alongside the int8 segment so the searcher
can do a wide candidate fetch over int8 (cheap) and then rescore
the top `top_k * rerank_factor` candidates against the exact f32
values (accurate). Supported by all three vector index types —
HNSW, Flat, and IVF (#932) — including a field-less query when the
segment holds only one field (#1388).

The sidecar is configured per field with `rerank_storage`:

```toml
[fields.embedding.Hnsw]
dimension = 384
distance = "Cosine"
rerank_storage = "F32"  # opt-in; omit for Stage 1 int8-only behavior
```

| Value | On-disk overhead | Description |
| :--- | :--- | :--- |
| `"F32"` | +4 bytes/dim per vector | IEEE-754 single-precision sidecar (Lucene 99 / FAISS convention). |

When omitted, no sidecar is written and the field stays on the
Stage 1 int8-only search path. Queries that pass `rerank_factor`
against a field without `rerank_storage` silently fall back to
Stage 1 ranking — the searcher cannot recover f32 information that
was discarded at index time.

## Analyzers

An `[analyzers.<name>]` table defines a custom text-analysis pipeline. A Text field uses it by naming it in its `analyzer` option. Define one when no built-in analyzer fits — for example, to add stemming, or to analyze Japanese text without the stop filter of the `japanese` preset. See [Text Analysis](../concepts/analysis.md) for how the pipeline works.

```toml
[analyzers.<name>]
char_filters = [{ type = "...", ... }, ...]   # optional
tokenizer = { type = "...", ... }             # required
token_filters = [{ type = "...", ... }, ...]  # optional
```

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `tokenizer` | table | *(required)* | Splits the text into tokens. Exactly one |
| `char_filters` | array of tables | `[]` | Applied to the raw text before tokenization, in array order |
| `token_filters` | array of tables | `[]` | Applied to the token stream after tokenization, in array order |

Each component is a table whose `type` key selects the component; its other keys configure it. Inline tables (`{ type = "lowercase" }`) are the usual TOML spelling. The same shape is used in JSON schemas (`{"type": "lowercase"}`) and by every binding's `addAnalyzer` / `add_analyzer`.

### Tokenizers

| `type` | Required keys | Optional keys | Description |
| :--- | :--- | :--- | :--- |
| `"whitespace"` | -- | -- | Splits on whitespace |
| `"unicode_word"` | -- | -- | Splits on Unicode word boundaries |
| `"regex"` | -- | `pattern` (default `\w+`), `gaps` (default `false`) | Emits each match of `pattern` as a token. With `gaps = true`, `pattern` matches the separators between tokens instead |
| `"ngram"` | `min_gram`, `max_gram` | -- | Emits every n-gram from `min_gram` to `max_gram` characters long |
| `"lindera"` | `mode`, `dict` | `user_dict`, `reading` | Morphological analysis with [Lindera](https://github.com/lindera/lindera). `mode` is `"normal"` or `"decompose"`. `dict` is the path to a Lindera dictionary directory and `user_dict` the path to a user dictionary; laurus does not embed a dictionary, so `dict` must exist on disk. `reading` names the dictionary field each token's reading is taken from (`"reading"` for IPADIC, `"phonological_surface_form"` for UniDic), for a field that sets `readings`; a name the dictionary lacks is an error when the analyzer is built |
| `"whole"` | -- | -- | Emits the whole input as a single token |

### Char filters

| `type` | Required keys | Optional keys | Description |
| :--- | :--- | :--- | :--- |
| `"unicode_normalization"` | `form` (`"nfc"` / `"nfd"` / `"nfkc"` / `"nfkd"`) | -- | Applies Unicode normalization |
| `"pattern_replace"` | `pattern`, `replacement` | -- | Replaces each match of the regular expression `pattern` with `replacement` |
| `"mapping"` | `mapping` (a table of string replacements) | -- | Replaces each key of `mapping` with its value |
| `"japanese_iteration_mark"` | -- | `kanji` (default `true`), `kana` (default `true`) | Expands Japanese iteration marks (踊り字) |

### Token filters

| `type` | Required keys | Optional keys | Description |
| :--- | :--- | :--- | :--- |
| `"lowercase"` | -- | -- | Lowercases each token |
| `"stop"` | -- | `words` (default: English stop words), `remove_stopped` (default `true`) | Removes stop words. With `remove_stopped = false` it keeps them, marked as stopped, for a later `shingle` filter to fill; a marked word that no later filter drops is indexed, and `remove_empty` drops it. A removed stop word leaves no gap, so a `shingle` filter after the default `stop` joins the words around it, where Lucene's and Elasticsearch's fill the gap (Issue #2004) |
| `"stem"` | -- | `stem_type` (`"porter"` (default) / `"simple"` / `"identity"`) | Reduces each token to its stem |
| `"boost"` | `boost` | -- | Multiplies each token's boost by `boost`, which must be finite and at least 0. A query on the field multiplies each term's boost by its tokens' boost, so the filter weights the field's query terms; indexing does not use a token's boost (Issue #1701, see [Query DSL → Boost](../concepts/query_dsl.md#boost)) |
| `"shingle"` | -- | `min_shingle_size` (default `2`), `max_shingle_size` (default `2`, at most 3 more than `min_shingle_size`), `output_unigrams` (default `true`), `output_unigrams_if_no_shingles` (default `false`), `token_separator` (default `" "`), `filler_token` (default `"_"`) | Joins adjacent tokens into word n-grams, as Lucene's `ShingleFilter`: "ice cream sundae" with sizes 2 to 3 gives "ice", "ice cream", "ice cream sundae", "cream", "cream sundae" and "sundae". A position gap, and a stop word marked by `stop` with `remove_stopped = false`, become `filler_token`. Unlike Lucene's, a stacked token (a synonym) is not joined into shingles. A field analyzed so holds how often words follow each other, for a language model; it is not meant to be searched, and its positions are not those of the text, so a phrase query on it does not match as on the text (Issue #2004) |
| `"limit"` | `limit` | -- | Keeps at most `limit` tokens |
| `"strip"` | -- | -- | Trims leading and trailing whitespace from each token |
| `"remove_empty"` | -- | -- | Removes empty tokens |
| `"flatten_graph"` | -- | -- | Flattens a token graph into a linear stream. Indexing already does this; because the analyzer also parses queries, adding it makes quoted multi-word synonyms inexact at query time |

### Referencing an analyzer

A Text field names an analyzer in its `analyzer` option:

```toml
[fields.body.Text]
analyzer = "english_stemmed"
```

The name is resolved in this order:

1. An analyzer registered at runtime through a binding (for example the WASM binding's `addAnalyzer`)
2. A built-in analyzer: `standard`, `keyword`, `english`, `simple`, or `noop`
3. An entry in `[analyzers.*]`

Because built-ins are checked first, the names `standard`, `keyword`, `english`, `simple` and `noop` are reserved: an `[analyzers.*]` entry under one of them could never be used, so it is rejected. `japanese` is not reserved, because its built-in needs a dictionary and is selected with a table, so `[analyzers.japanese]` is used as defined.

Errors surface at three points:

- An unknown `type`, a missing required key or a key the component does not take (see [Unknown keys](#unknown-keys)) is rejected when the schema is parsed; `create index` creates nothing.
- An entry named after a built-in is rejected when the index is created, with `Analyzer name 'standard' is reserved for a built-in analyzer; choose another name`; `create index` creates nothing. Every binding's `addAnalyzer` / `add_analyzer` (WASM: `addAnalyzerDefinition`) raises the same error. An index created before this check keeps opening and the entry stays unused; opening it emits a warning through the `log` crate, which `laurus-server` prints in its log. So is a `boost` token filter whose `boost` is not finite or is negative, with `Analyzer 'a': token_filters[0]: boost must be finite and at least 0, got NaN` (Issue #1701); the bindings' `addAnalyzer` does not check it, the index creation does. An index created before this check opens with that filter left out, with a warning, so it keeps the results it had: before Issue #1701 the filter changed no score.
- An invalid value (a malformed regular expression, `ngram` sizes out of order, an unknown `mode`, `form` or `stem_type`, a missing Lindera dictionary) or an `analyzer` name that resolves to nothing is rejected when the index is built, with an error such as `Failed to resolve analyzer for field 'body': ...`; `create index` creates nothing — `schema.toml` and `store/` are rolled back to whatever state (if any) existed before the call. All but the dictionary are invalid arguments (Issue #1730): `laurus-server` answers `INVALID_ARGUMENT` (400 over HTTP), and the bindings raise `ValueError` (Python, PHP), `ArgumentError` (Ruby) or an error with the code `InvalidArg` (Node.js). A dictionary that cannot be loaded is `INTERNAL` (500), and `RuntimeError` (Python, Ruby), `Exception` (PHP) or the code `GenericFailure` (Node.js).

### Example: English text with stemming

```toml
default_fields = ["title", "body"]

[analyzers.english_stemmed]
char_filters = [{ type = "unicode_normalization", form = "nfkc" }]
tokenizer = { type = "unicode_word" }
token_filters = [
    { type = "lowercase" },
    { type = "stop" },
    { type = "stem", stem_type = "porter" },
]

[fields.title.Text]
analyzer = "english_stemmed"

[fields.body.Text]
analyzer = "english_stemmed"

[fields.tag.Text]
analyzer = "keyword"
```

A document whose `body` is `"Ｄｏｇｓ are RUNNING in the park."` then matches `body:dog` (NFKC normalization, lowercasing, and stemming) and `body:run`, while `body:the` matches nothing (stop words are removed). The `tag` field keeps the built-in `keyword` analyzer, so it matches only its exact value.

### Example: Japanese text with Lindera

This definition, taken from `examples/aozora/schema.toml`, differs from the `{ language = "japanese" }` preset in that it has no stop filter, so particles such as の and は stay in the index:

```toml
[analyzers.ja_ipadic]
tokenizer = { type = "lindera", mode = "normal", dict = "/var/lib/lindera/ipadic" }
char_filters = [
    { type = "unicode_normalization", form = "nfkc" },
    { type = "japanese_iteration_mark", kanji = true, kana = true },
]
token_filters = [{ type = "lowercase" }]

[fields.title.Text]
analyzer = "ja_ipadic"
```

`dict` must point to an unpacked Lindera dictionary (typically IPADIC). If it does not exist, `create index` fails with `Failed to load dictionary: ... Dictionary path does not exist`.

## Embedders

An `[embedders.<name>]` table declares an embedding model. A vector field (Hnsw, Flat, Ivf, or MultiVector) uses it by naming it in its `embedder` option. Text (or, for CLIP, image) values given for that field are then converted to vectors with the model, both when documents are indexed and when a query targets the field. Several fields can share one embedder. See [Embeddings](../concepts/embedding.md) for how each model works and how to choose one.

```toml
[embedders.<name>]
type = "..."   # required
model = "..."  # required for every type except "precomputed"
```

| `type` | Required keys | Feature flag | Description |
| :--- | :--- | :--- | :--- |
| `"precomputed"` | -- | *(always available)* | Performs no embedding; documents supply the vectors directly |
| `"candle_bert"` | `model` | `embeddings-candle` | Local text embedding with a BERT-family model from Hugging Face Hub, such as `"sentence-transformers/all-MiniLM-L6-v2"` |
| `"candle_clip"` | `model` | `embeddings-multimodal` | Local text and image embedding with a CLIP model from Hugging Face Hub, such as `"openai/clip-vit-base-patch32"` |
| `"openai"` | `model` | `embeddings-openai` | Text embedding through the OpenAI API, such as `"text-embedding-3-small"`. The API key is read from the `OPENAI_API_KEY` environment variable when the engine starts and is never stored in the schema |
| `"candle_colbert"` | `model` | `embeddings-candle` | Local token-level embedding with a BERT-based ColBERT checkpoint, such as `"colbert-ir/colbertv2.0"` or `"answerdotai/answerai-colbert-small-v1"`. Only a MultiVector field can use it |

`"candle_colbert"` also takes these optional keys:

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `revision` | `string` | default branch | Branch, tag or commit of the model repository. Pin a commit: documents not yet committed are embedded again from the write-ahead log on recovery, and a changed model would produce different vectors |
| `query_maxlen` | `integer` | from the checkpoint (`32`) | Number of tokens every query is padded or truncated to |
| `doc_maxlen` | `integer` | from the checkpoint (`180` for colbertv2.0, `300` for answerai-colbert-small-v1) | Maximum number of tokens of a document |

Hugging Face models are downloaded on first use. `candle_bert` and `candle_clip` cache them under `$HF_HOME` (default `~/.cache/huggingface`); `candle_colbert` uses the Hugging Face default cache, `$HF_HOME/hub` (default `~/.cache/huggingface/hub`), which Python tools share. The vector field's `dimension` must equal the model's output dimension; for `candle_colbert` this is checked when the engine starts.

An embedder must fit the field that names it: a MultiVector field accepts only `"candle_colbert"` or `"precomputed"`, and an Hnsw, Flat or Ivf field does not accept `"candle_colbert"`. Any other combination is rejected by `create index`, `add field` and [`update field`](commands.md#update-field).

> **Note:** The prebuilt release binaries are built with `--features embeddings-all`. A `laurus` binary installed with `cargo install laurus-cli` or built from source enables none of the embedding features unless you pass them (for example `cargo install laurus-cli --features embeddings-candle`), so only `"precomputed"` works. See [Installation](installation.md) and [Feature Flags](../development/feature_flags.md). A schema that names a type whose feature is missing still parses, but `create index` fails:
>
> ```text
> Error: Not implemented: candle_bert embedder requires the 'embeddings-candle' feature to be enabled
> ```

A vector field's `embedder` must name an `[embedders.*]` entry. An undeclared name is rejected by `create index`, `add field`, and [`update field`](commands.md#update-field), and an existing index whose `schema.toml` holds one fails to open:

```text
Error: Invalid argument: Unknown embedder 'missing' for field 'vec': not defined in schema.embedders
```

To open such an index, edit its `schema.toml`. Declaring the name with `type = "precomputed"` keeps the field working as it did, with documents supplying its vectors. Deleting the field's `embedder` line does the same. The open that follows syncs the edited file before it writes to the index (Issue #1668).

### Example: one embedder shared by two fields

```toml
[embedders.text_embedder]
type = "candle_bert"
model = "sentence-transformers/all-MiniLM-L6-v2"

[fields.title_vec.Hnsw]
dimension = 384
distance = "Cosine"
embedder = "text_embedder"

[fields.body_vec.Hnsw]
dimension = 384
distance = "Cosine"
embedder = "text_embedder"
```

### Example: ColBERT token vectors for late-interaction rescoring

```toml
[embedders.colbert]
type = "candle_colbert"
model = "answerdotai/answerai-colbert-small-v1"
revision = "934fa8bb4ce2284f4c2baa232d81aca4d076fa5e"

[fields.body.Text]
indexed = true
stored = true

[fields.body_colbert.MultiVector]
dimension = 96
distance = "Cosine"
embedder = "colbert"
```

Documents then give `body_colbert` the same text as `body`, and a
[late-interaction rescore](../concepts/search/vector_search.md#late-interaction-rescore)
can take its query as text.

## Complete Examples

### Full-text search only

A simple blog post index with lexical search:

```toml
default_fields = ["title", "body"]

[fields.title.Text]
indexed = true
stored = true
term_vectors = true

[fields.body.Text]
indexed = true
stored = true
term_vectors = true

[fields.category.Text]
indexed = true
stored = true
term_vectors = false

[fields.published_at.DateTime]
indexed = true
stored = true
```

### Vector search only

A vector-only index for semantic similarity:

```toml
[fields.embedding.Hnsw]
dimension = 768
distance = "Cosine"
m = 16
ef_construction = 200
```

### Hybrid search (lexical + vector)

Combine lexical and vector search for best-of-both-worlds retrieval:

```toml
default_fields = ["title", "body"]

[fields.title.Text]
indexed = true
stored = true
term_vectors = true

[fields.body.Text]
indexed = true
stored = true
term_vectors = true

[fields.category.Text]
indexed = true
stored = true
term_vectors = false

[fields.body_vec.Hnsw]
dimension = 384
distance = "Cosine"
m = 16
ef_construction = 200
```

> **Tip:** A single field cannot be both lexical and vector. Use separate fields (e.g., `body` for text, `body_vec` for embedding) and map them both to the same source content.

### E-commerce product index

A more complex schema with mixed field types:

```toml
default_fields = ["name", "description"]

[fields.name.Text]
indexed = true
stored = true
term_vectors = true

[fields.description.Text]
indexed = true
stored = true
term_vectors = true

[fields.price.Float]
indexed = true
stored = true

[fields.in_stock.Boolean]
indexed = true
stored = true

[fields.created_at.DateTime]
indexed = true
stored = true

[fields.location.Geo]
indexed = true
stored = true

[fields.description_vec.Hnsw]
dimension = 384
distance = "Cosine"
```

### Custom analysis and automatic embedding

A hybrid index whose Text fields use a custom analyzer and whose vector field embeds its text with a local model. It needs a `laurus` binary with the `embeddings-candle` feature (see [Embedders](#embedders)):

```toml
default_fields = ["title", "body"]

[analyzers.english_stemmed]
tokenizer = { type = "unicode_word" }
token_filters = [
    { type = "lowercase" },
    { type = "stop" },
    { type = "stem" },
]

[embedders.text_embedder]
type = "candle_bert"
model = "sentence-transformers/all-MiniLM-L6-v2"

[fields.title.Text]
analyzer = "english_stemmed"

[fields.body.Text]
analyzer = "english_stemmed"

[fields.body_vec.Hnsw]
dimension = 384
distance = "Cosine"
embedder = "text_embedder"
```

## Generating a Schema

You can generate a schema TOML file interactively using the CLI:

```bash
laurus create schema
laurus create schema --output my_schema.toml
```

See [`create schema`](commands.md#create-schema) for details.

## Using a Schema

Once you have a schema file, create an index from it:

```bash
laurus create index --schema schema.toml
```

Or load it programmatically in Rust:

```rust
use laurus::Schema;

let toml_str = std::fs::read_to_string("schema.toml")?;
let schema: Schema = toml::from_str(&toml_str)?;
```
