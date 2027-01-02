# Schema & Fields

The `Schema` defines the structure of your documents — what fields exist and how each field is indexed. It is the single source of truth for the Engine.

> For the TOML file format used by the CLI, see [Schema Format Reference](../laurus-cli/schema_format.md).

## Schema

A `Schema` is a collection of named fields. Each field is either a **lexical field** (for keyword search) or a **vector field** (for similarity search).

```rust
use laurus::Schema;
use laurus::lexical::TextOption;
use laurus::lexical::core::field::IntegerOption;
use laurus::vector::HnswOption;

let schema = Schema::builder()
    .add_text_field("title", TextOption::default())
    .add_text_field("body", TextOption::default())
    .add_integer_field("year", IntegerOption::default())
    .add_hnsw_field("embedding", HnswOption::default())
    .add_default_field("body")
    .build();
```

### Default Fields

`add_default_field()` specifies which field(s) are searched when a query does not explicitly name a field. This is used by the [Query DSL](../concepts/query_dsl.md) parser.

## Field Types

```mermaid
graph TB
    FO["FieldOption"]

    FO --> T["Text"]
    FO --> I["Integer"]
    FO --> FL["Float"]
    FO --> B["Boolean"]
    FO --> DT["DateTime"]
    FO --> G["Geo"]
    FO --> G3["Geo3d"]
    FO --> BY["Bytes"]

    FO --> FLAT["Flat"]
    FO --> HNSW["HNSW"]
    FO --> IVF["IVF"]
```

### Lexical Fields

Lexical fields are indexed using an inverted index and support keyword-based queries.

| Type | Rust Type | SchemaBuilder Method | Description |
| :--- | :--- | :--- | :--- |
| **Text** | `TextOption` | `add_text_field()` | Full-text searchable; tokenized by the analyzer |
| **Integer** | `IntegerOption` | `add_integer_field()` | 64-bit signed integer; supports range queries |
| **Float** | `FloatOption` | `add_float_field()` | 64-bit floating point; supports range queries |
| **Boolean** | `BooleanOption` | `add_boolean_field()` | `true` / `false` |
| **DateTime** | `DateTimeOption` | `add_datetime_field()` | UTC timestamp; supports range queries |
| **Geo** | `GeoOption` | `add_geo_field()` | Latitude/longitude pair; supports radius, bounding box, nearest, polygon and polyline queries |
| **Geo3d** | `Geo3dOption` | `add_geo3d_field()` | 3D ECEF Cartesian point (`x`, `y`, `z` in metres); supports 3D distance, bounding box, and k-NN queries. See [3D Geographic Search](geo3d.md). |
| **Bytes** | `BytesOption` | `add_bytes_field()` | Raw binary data |

#### Text Field Options

`TextOption` controls how text is indexed:

```rust
use laurus::lexical::TextOption;

// Default: indexed + stored + term vectors + doc values (all true)
let opt = TextOption::default();

// Customize
let opt = TextOption::default()
    .indexed(true)
    .stored(true)
    .multi_valued(false)
    .position_increment_gap(100)
    .term_vectors(true)
    .doc_values(true);
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `indexed` | `true` | Whether the field is searchable |
| `stored` | `true` | Whether the original value is stored for retrieval |
| `multi_valued` | `false` | Whether the field accepts arrays of strings (Issue #1175); a term query matches if **any** element contains the term. See [Multi-valued fields](#multi-valued-fields) |
| `position_increment_gap` | `100` | Positions skipped between the elements of a multi-valued field (Lucene `positionIncrementGap`), so that a phrase query never spans two elements unless its slop reaches the gap; `0` numbers the elements as if concatenated. Ignored unless `multi_valued` is `true` |
| `term_vectors` | `true` | Whether term positions are stored. Phrase queries of two or more terms and span queries need them; with `false`, a search that runs them on this field is rejected with a query error. Term queries, including a quoted value that analyzes to one token, do not need them, and neither does highlighting |
| `doc_values` | `true` | Whether the value is also copied into DocValues, the column-oriented store [sorting](../laurus/faceting.md) and faceting/aggregation read from |
| `highlight_offsets` | `false` | Whether the field's tokens are stored for highlighting, so a search highlights it without analyzing each hit's text again. See [Stored tokens for highlighting](#stored-tokens-for-highlighting) |
| `readings` | `false` | Whether the field counts how its terms are read, for spell correction to suggest the terms that read as a word does. See [Reading counts](#reading-counts) |

`doc_values` is not unique to `TextOption` — every lexical field option except
`BytesOption` carries it (`IntegerOption`, `FloatOption`, `BooleanOption`,
`DateTimeOption`, `GeoOption`, `Geo3dOption`). `BytesOption` has no such
setting: a `Bytes` value is never written to DocValues regardless, since
neither sorting nor faceting can do anything with it. The effective rule is:
a DocValues column is written only when `stored` and `doc_values` are both
`true` (and the value's type isn't `Bytes`); setting `doc_values: false` on a
field that is never sorted or faceted on shrinks its segment footprint by
skipping the second copy.

#### Stored tokens for highlighting

[Highlighting](../laurus/highlighting.md) finds a query's terms in each
returned hit's stored text. By default it runs the field's analyzer over that
text again, for every hit and every highlighted field, and on long fields that
analysis takes most of a search's time.

With `highlight_offsets: true` (Issue #596), the writer also stores the tokens
the analyzer produced: each token's term, its position increment and length, and
its byte offsets in the stored text. A search then highlights the field from
those tokens, and the highlights are the same. The stored tokens list each
distinct term once, so a query without a phrase is tested against each term
once rather than each token. Every token is built only for a phrase, which
needs their positions (Issue #1880).

- The option takes effect only on a field that is `indexed` and `stored`.
- The tokens take segment space in proportion to the field's text, so the
  option is off by default.
- Turning it on rebuilds the field from its stored values (a reindex); turning
  it off stops reading the tokens, and the next merge drops them.
- A hit is analyzed again when its segment has no stored tokens (it was written
  before the option was on), when it was deleted or replaced after the search
  ranked it, or when its text is longer than `max_analyzed_chars`.
- The option is set in a schema file, with `TextOption::highlight_offsets`,
  as `highlight_offsets` of a text option in the gRPC API, the HTTP gateway
  and MCP, by the CLI's `create schema` wizard (which asks for it on an
  indexed and stored field), and as the last parameter of each binding's
  `add_text_field` (Issue #1879).

#### Reading counts

A word typed with the wrong kanji for its reading (機会学習 for 機械学習) is no
closer to the intended word by edit distance than any other word. With
`readings: true` (Issue #2019), the writer counts, for each term of the field,
how many of its tokens were read each way, and keeps the counts in a segment
part of their own (`.rdg`). A reader then gives the terms that read as a word
does (`LexicalIndexReader::terms_read_as`).

- The readings come from the analyzer: a token's `reading` attribute, which a
  Lindera tokenizer gives when its `reading` setting names the dictionary field
  to read (`reading` for IPADIC, `phonological_surface_form` for UniDic), in the
  built-in `japanese` preset or a custom analyzer. A field whose analyzer gives
  no readings counts nothing.
- A term goes under a reading only when at least 10% of its tokens were read so,
  and only while some document holds it.
- A merge adds up the counts of its segments, those of deleted documents
  included, as it has no tokens to read again; rebuilding the field counts its
  stored values again.
- The option takes effect only on an `indexed` field and is off by default.
  Turning it on rebuilds the field from its stored values (a reindex); turning
  it off stops reading the counts, and the next merge drops them.
- The option is set in a schema file, with `TextOption::readings`, as a text
  option's `readings` in the gRPC API, the HTTP gateway and MCP, in the
  `laurus create index` wizard, or with the bindings' `add_text_field`
  (`addTextField`). The `japanese` preset takes `reading` the same ways, and
  WASM's `JapaneseAnalyzer.fromBytes` takes it as its last argument.

### Vector Fields

Vector fields are indexed using vector indexes for approximate nearest neighbor (ANN) search.

| Type | Rust Type | SchemaBuilder Method | Description |
| :--- | :--- | :--- | :--- |
| **Flat** | `FlatOption` | `add_flat_field()` | Brute-force linear scan; exact results |
| **HNSW** | `HnswOption` | `add_hnsw_field()` | Hierarchical Navigable Small World graph; fast approximate |
| **IVF** | `IvfOption` | `add_ivf_field()` | Inverted File Index; cluster-based approximate |

#### HNSW Field Options (most common)

```rust
use laurus::vector::HnswOption;
use laurus::vector::core::distance::DistanceMetric;

use laurus::vector::core::quantization::QuantizationMethod;

let opt = HnswOption {
    dimension: 384,                                  // vector dimensions
    distance: DistanceMetric::Cosine,                // distance metric
    m: 16,                                           // max connections per layer
    ef_construction: 200,                            // construction search width
    default_ef_search: Some(100),                    // schema-level ef_search default (issue #644)
    base_weight: 1.0,                                // relative priority vs. other vector fields (issue #1084)
    quantizer: QuantizationMethod::Scalar8Bit,       // mandatory; default Scalar8Bit
    embedder: None,                                  // optional named embedder
};
```

#### `default_ef_search`: the search-time recall knob

`ef_search` controls the dynamic candidate list size during query time
(distinct from `ef_construction`, which only affects index *build*). Higher
values explore more graph neighbours and yield higher recall at the cost of
latency.

- **Schema-level default**: set `HnswOption.default_ef_search = Some(ef)` to
  set the per-field default. When `None`, a search of the field uses
  `ef_construction.max(50) * 2`, which is `400` with the default
  `ef_construction` of `200`. The engine stores an HNSW field in segments,
  each with its own graph, and searches every segment with this wider list
  to keep the recall of the whole field stable. A smaller value, such as
  the `Some(100)` above, narrows the search.
- **Per-query override**: search requests honour
  [`SearchRequestBuilder::vector_ef_search`](../laurus.md). The per-query
  value takes precedence over the schema default.
- **Auto-lifting**: regardless of which source provides `ef_search`, the
  searcher lifts the effective value to at least `top_k` (and
  `top_k * rerank_factor` when both are set) so the candidate heap is never
  undersized for the requested `top_k`.
- Tracked under Issue [#644](https://github.com/mosuka/laurus/issues/644).

See [Vector Indexing](indexing/vector_indexing.md) for detailed parameter guidance.

### Multi-Vector Fields

A `MultiVector` field holds **all the token vectors of a document**, for
example the per-token embeddings of a ColBERT-style late-interaction model
(typically 100–300 vectors of 128 dimensions per passage). It has no ANN
index: it is never a vector-search target, and its vectors are read only to
rescore candidates that another query (lexical, vector, or hybrid) already
found.

| Type | Rust Type | SchemaBuilder Method | Description |
| :--- | :--- | :--- | :--- |
| **MultiVector** | `MultiVectorOption` | `add_multi_vector_field()` | Per-document token vectors for late-interaction rescoring; not searchable |

```rust
use laurus::{MultiVectorOption, Schema};
use laurus::vector::core::distance::DistanceMetric;

let schema = Schema::builder()
    .add_multi_vector_field(
        "body_colbert",
        MultiVectorOption::new(128).distance(DistanceMetric::Cosine), // Cosine (default) or DotProduct
    )
    .build();
```

- **Options**: `dimension` (every token vector's length), `distance`,
  `storage`, `pool_factor` and `embedder`. Only `Cosine` (vectors are L2-normalized when
  written, so the similarity is their dot product; a zero vector is kept
  as-is) and `DotProduct` are accepted for `distance`; other metrics are
  rejected when the index is created. `storage` picks the on-disk element
  kind of the token vectors — `F32` (default, exact), `F16`, `Int8`, or
  `Binary` (1 bit per element; requires `Cosine`) — trading some precision
  for a smaller index; see [MultiVector
  Storage](indexing/vector_indexing.md#multivector-storage) for the size
  and quality figures. `pool_factor` (default 1, no pooling) keeps about
  `1 / pool_factor` of each document's token vectors by averaging similar
  ones at index time; see [Token
  pooling](indexing/vector_indexing.md#token-pooling). `embedder` names a
  token-level embedder, such as a
  [`candle_colbert`](../laurus-cli/schema_format.md#embedders) one
  (`MultiVectorOption::new(96).embedder("colbert")`).
- **Values**: a `DataValue::VectorArray(Vec<Vec<f32>>)` holding at least one
  and at most 8,192 vectors, each of the field's dimension and with finite
  values. In JSON it is an array of equal-length numeric arrays
  (`[[0.1, 0.2, ...], [0.3, 0.4, ...]]`). When a token-level embedder
  serves the field (named in `embedder`, or registered through
  `EngineBuilder::embedder`), a text value works too: it is embedded into
  token vectors when the document is indexed (Issue #1349), and a document
  is rejected if the field has no such embedder.
- **Not stored**: the token vectors are kept only in the vector index (about
  150 KB per document for 300 × 128 `f32`), so `get_documents` and search
  results never include the field.
- **Not queryable**: a field-less vector query and a prefix field selector
  skip it, naming it in a vector query is an error, and so is naming it in a
  DSL query.
- **Schema changes**: changing its dimension, distance or embedder, or
  changing it to or from another vector field type, is a destructive
  change while a live document holds token vectors of it, and a Reindex
  change otherwise; the field is recreated empty either way
  ([#1902](https://github.com/mosuka/laurus/issues/1902)). Changing
  `storage` is a **Reindex** change instead — the
  stored values are decoded and re-encoded, so
  `Engine::update_field(.., UpdateFieldOptions { reindex: true, .. })`
  rebuilds the field's existing segments under the new on-disk kind
  (precision a lossy kind already dropped does not come back). Turning
  pooling on (`pool_factor` from 1 to more) is a Reindex change too: the
  stored token vectors are pooled. Changing or turning off a `pool_factor`
  already in use is destructive on the same terms, because pooled token
  vectors cannot be restored. An option the field's index would reject, such as `Binary`
  with `DotProduct` or a `pool_factor` of 0, is rejected before any data
  is touched.

## Document

A `Document` is a collection of named field values. Use `DocumentBuilder` to construct documents:

```rust
use laurus::Document;

let doc = Document::builder()
    .add_text("title", "Introduction to Rust")
    .add_text("body", "Rust is a systems programming language.")
    .add_integer("year", 2024)
    .add_float("rating", 4.8)
    .add_boolean("published", true)
    .build();
```

### Indexing Documents

The `Engine` provides two methods for adding documents, each with different semantics:

| Method | Behavior | Use Case |
| :--- | :--- | :--- |
| `put_document(id, doc)` | **Upsert** — if a document with the same ID exists, it is replaced | Standard document indexing |
| `add_document(id, doc)` | **Append** — adds the document as a new chunk; multiple chunks can share the same ID | Chunked/split documents (e.g., long articles split into paragraphs) |

```rust
// Upsert: replaces any existing document with id "doc1"
engine.put_document("doc1", doc).await?;

// Append: adds another chunk under the same id "doc1"
engine.add_document("doc1", chunk2).await?;

// Always commit after indexing
engine.commit().await?;
```

### Retrieving Documents

Use `get_documents` to retrieve all documents (including chunks) by external ID:

```rust
let docs = engine.get_documents("doc1").await?;
for doc in &docs {
    if let Some(title) = doc.get("title") {
        println!("Title: {:?}", title);
    }
}
```

### Deleting Documents

Delete all documents and chunks sharing an external ID:

```rust
engine.delete_documents("doc1").await?;
engine.commit().await?;
```

### Document Lifecycle

```mermaid
graph LR
    A["Build Document"] --> B["put/add_document()"]
    B --> C["WAL"]
    C --> D["commit()"]
    D --> E["Searchable"]
    E --> F["get_documents()"]
    E --> G["delete_documents()"]
```

> **Important:** Documents are not searchable until `commit()` is called.

### DocumentBuilder Methods

| Method | Value Type | Description |
| :--- | :--- | :--- |
| `add_text(name, value)` | `String` | Add a text field |
| `add_integer(name, value)` | `i64` | Add an integer field |
| `add_float(name, value)` | `f64` | Add a float field |
| `add_boolean(name, value)` | `bool` | Add a boolean field |
| `add_datetime(name, value)` | `DateTime<Utc>` | Add a datetime field |
| `add_vector(name, value)` | `Vec<f32>` | Add a pre-computed vector field |
| `add_geo(name, lat, lon)` | `(f64, f64)` | Add a 2D geographic point (WGS84) |
| `add_geo_ecef(name, x, y, z)` | `(f64, f64, f64)` | Add a 3D ECEF Cartesian point (metres) |
| `add_bytes(name, data)` | `Vec<u8>` | Add binary data |
| `add_bytes_array(name, values)` | `Vec<(Vec<u8>, Option<String>)>` | Add a multi-valued binary field, each element carrying its own optional MIME type |
| `add_vector_array(name, vectors)` | `Vec<Vec<f32>>` | Add the token vectors of a `MultiVector` field |
| `add_field(name, value)` | `DataValue` | Add any value type |

## DataValue

`DataValue` is the unified value enum that represents any field value in Laurus:

```rust
pub enum DataValue {
    Null,
    Bool(bool),
    Int64(i64),
    Float64(f64),
    Text(String),
    Bytes(Vec<u8>, Option<String>),  // (data, optional MIME type)
    Vector(Vec<f32>),
    DateTime(DateTime<Utc>),
    Geo(GeoPoint),                   // 2D WGS84 point (latitude, longitude)
    GeoEcef(GeoEcefPoint),           // 3D ECEF Cartesian point (x, y, z) in metres
    Int64Array(Vec<i64>),            // multi-valued integer field
    Float64Array(Vec<f64>),          // multi-valued float field
    GeoArray(Vec<GeoPoint>),         // multi-valued 2D geo field
    GeoEcefArray(Vec<GeoEcefPoint>), // multi-valued 3D ECEF field
    DateTimeArray(Vec<DateTime<Utc>>), // multi-valued datetime field
    BoolArray(Vec<bool>),            // multi-valued boolean field
    TextArray(Vec<String>),          // multi-valued text field
    BytesArray(Vec<(Vec<u8>, Option<String>)>), // multi-valued bytes field, per-element MIME
    VectorArray(Vec<Vec<f32>>),      // token vectors of a MultiVector field
}
```

`DataValue` implements `From<T>` for common types, so you can use `.into()` conversions:

```rust
use laurus::DataValue;

let v: DataValue = "hello".into();       // Text
let v: DataValue = 42i64.into();         // Int64
let v: DataValue = 3.14f64.into();       // Float64
let v: DataValue = true.into();          // Bool
let v: DataValue = vec![0.1f32, 0.2].into(); // Vector
```

## Reserved Fields

Any field name starting with an underscore (`_`) is **reserved for the
engine**. Declaring such a field is rejected when the index is created, and
documents that carry user-supplied `_`-prefixed keys are rejected at ingest
time — so the field can never hold a value either way. The language
bindings check even earlier: their field-adding methods (`add_*_field` /
`add*Field`) reject such a name as soon as it is passed. See [Field
Naming](../laurus-cli/schema_format.md#field-naming) for the exact error and
how an index created before this check is handled.

The only `_`-prefixed name that is accepted is the allow-listed `_id`
system field described below.

A field name cannot contain `:` either. The lexical index keys a term as
`<field>:<term>`, so fields such as `a` and `a:b` would mix up their terms
in merges and field rebuilds. The same checks refuse such a name: when the
index is created, when a field is added, at ingest time (whatever the
dynamic field policy) and in the bindings' field-adding methods. Unlike a
`_`-prefixed name, an index created before this check no longer opens and
has to be rebuilt from the source data with the field renamed: renaming
the field in `schema.toml` does not repair the data already written (see
[Field Naming](../laurus-cli/schema_format.md#field-naming)).

### `_id` — external document identifier

Stores the external document ID supplied to `put_document` / `add_document`,
which must not be empty.
It is injected automatically and indexed with `KeywordAnalyzer` (exact match).
You do not need to add it to your schema.

## Dynamic Schema

Laurus can accept documents even when some of their fields have not been
declared in the schema. The behaviour is controlled by the
`DynamicFieldPolicy` attached to the schema:

| Policy | Behaviour on an undeclared field |
| :--- | :--- |
| `Strict` | Reject the document with a descriptive error. |
| `Dynamic` (default) | Infer the field's type from the value and add it to the schema. |
| `Ignore` | Silently drop the field and continue indexing the rest. |

Under every policy, a document with a field whose name is not allowed (a
`_`-prefixed name other than `_id`, or one holding `:`; see [Reserved
Fields](#reserved-fields)) is rejected.

Set the policy on the builder:

```rust
use laurus::{DynamicFieldPolicy, Schema};

let schema = Schema::builder()
    .dynamic_field_policy(DynamicFieldPolicy::Dynamic)
    .build();
```

The policy and the coercion described below apply to the schema as it stands
when the document is indexed. A put waits for an `add_field`, `delete_field`
or `update_field` call in progress, and checks and coerces the document
against the fields that call leaves
([#1498](https://github.com/mosuka/laurus/issues/1498)):

- Under `Dynamic`, a put first adds its undeclared fields, then coerces their
  values as it does a declared field's. When another put or an `add_field`
  call adds the same field first with another type, the value is coerced to
  that type, and the put fails if it cannot be. The put also fails, before it
  writes the document, when a [schema-persist hook](#adding-a-field) cannot
  save the schema with a new field
  ([#2065](https://github.com/mosuka/laurus/issues/2065)).
- When a `delete_field` call removes one of the document's fields while the
  put waits, the put handles the field as undeclared: `Strict` rejects the
  document, `Dynamic` adds the field again, and `Ignore` drops the value.

### Type inference rules (Dynamic policy)

| Incoming value | Inferred field type |
| :--- | :--- |
| `string` | `Text` (BM25 via the inverted index) |
| `integer` | `Integer` (BKD tree) |
| `float` | `Float` (BKD tree) |
| `bool` | `Boolean` |
| array of integers (e.g. `[1, 2, 3]`) | `Integer` with `multi_valued = true` |
| array of floats / mixed numeric (e.g. `[1.5, 2.0, 3]`) | `Float` with `multi_valued = true` |
| object with a latitude key (`lat` or `latitude`) and a longitude key (`lon`, `lng`, or `longitude`), values in range | `Geo` |
| object with all three numeric keys `x`, `y`, `z` (finite values, ECEF meters) | `Geo3d` |
| array of geo objects (e.g. `[{"lat": 35.6, "lon": 139.7}, ...]`) | `Geo` with `multi_valued = true` |
| array of `x`/`y`/`z` objects | `Geo3d` with `multi_valued = true` |
| array of strings that are all RFC 3339 (e.g. `["2024-01-01T00:00:00Z", "2024-06-15T21:00:00+09:00"]`) | `DateTime` with `multi_valued = true` |
| any other array of strings (e.g. `["rust", "search"]`) | `Text` with `multi_valued = true` |
| array of booleans (e.g. `[true, false]`) | `Boolean` with `multi_valued = true` |
| object with a `data` key (base64-encoded string) and an optional `mime` string key | `Bytes` value |
| array of equal-length, non-empty numeric arrays (e.g. `[[0.1, 0.2], [0.3, 0.4]]`) | `VectorArray` value (token vectors) |

Vector fields (`Hnsw`, `Flat`, `Ivf`, `MultiVector`) are **never** inferred:
they must be declared in the schema explicitly, since dimension, distance
metric, and embedder configuration cannot be recovered from a value alone.
An undeclared field carrying token vectors is rejected. `Bytes`
values can be *parsed* from the `{data, mime}` object shape above, but an
**undeclared** field carrying a `Bytes` value is still rejected rather than
auto-registered — bytes fields must always be declared explicitly, same as
vector fields. Mixing markers from more than one shape (2D `lat`/`lon`, 3D
`x`/`y`/`z`, or bytes `data`) in a single object is rejected as ambiguous;
use exactly one shape per object.

### Multi-valued fields

Integer and Float fields can be declared with `multi_valued = true` to
hold multiple values per document. A range query matches a document if
**any** of its values satisfies the predicate (Lucene-style "any match"
semantics with constant scoring — there is no per-match BM25 weighting).

Geo and Geo3d fields accept `multi_valued = true` as well. Every point of
a multi-valued geo field becomes its own entry in the field's BKD tree
(2 dimensions for `Geo`, 3 for `Geo3d`), so distance, bounding-box and
nearest queries match a document if **any** of its points satisfies the
predicate. A document is reported once,
scored by its closest matching point (for the 2D bounding-box query, the
point closest to the box centre). Under the `Dynamic` policy an array
that mixes 2D and 3D objects, or numbers and objects, is rejected; each
element gets the same range validation as a single point.

DateTime fields accept `multi_valued = true` as well (Issue #1184). Every
instant of a multi-valued datetime field becomes its own 1-dimensional
entry in the field's BKD tree, so `DateTimeRangeQuery`, a
`NumericRangeQuery` on the field, and DSL date ranges such as
`seen_at:[2024-06-01 TO 2024-12-31]` match a document if **any** of its
instants is in range (Lucene-style "any match" with constant scoring —
there is no per-match BM25 weighting). A document is reported once even
when several of its instants match, and sub-second instants are honored
(the bounds are encoded as fractional seconds). Under the `Dynamic`
policy an array whose elements are all RFC 3339 strings infers a
multi-valued `DateTime`; only RFC 3339 is recognised here (not the naive
or date-only forms the query DSL accepts), and an array of strings where
any element is not RFC 3339 infers a multi-valued `Text` instead
(Issue #1175) — it is not an error. Note the asymmetry: a *single*
RFC 3339 string still infers `Text` (unchanged, so existing text fields
keep their behaviour), while an *array* of RFC 3339 strings infers a
multi-valued `DateTime` — declare the field in the schema if you want a
single-valued `DateTime`.

Boolean fields accept `multi_valued = true` as well (Issue #1180), but the
mechanism differs from every other multi-valued type: a Boolean field has
no BKD points. Every element of a multi-valued boolean field is indexed as
its own `"true"` / `"false"` **term posting**, so `TermQuery` and DSL term
queries such as `flags:true` match a document if **any** element equals
the queried value (Lucene-style "any match"). A document is reported once
for a given term even when several of its elements equal it (postings are
aggregated per document and term), and Boolean fields remain not
range-queryable. Because these are ordinary term postings, repeated
elements affect BM25 scoring the way they do in Lucene: `[true, true]`
yields one posting with term frequency 2 and field length 2, so it scores
higher than `[true]` for `flags:true`, while `[true, false]` scores
slightly lower than `[true]` because of length normalization. There is no
dedupe and no constant scoring for term queries (constant-scored term
queries are tracked in Issue #580). Under the `Dynamic` policy a JSON
array whose elements are all booleans (e.g. `[true, false]`) infers a
multi-valued `Boolean`; a mixed array such as `[true, 1]` is rejected with
the existing error that array fields must contain only numeric values.
Note the asymmetry with scalars: a *single* `"true"` string coerces to a
`Bool` on a declared Boolean field, and a string array such as
`["true", "false"]` sent to a *declared* multi-valued Boolean field is
parsed element-wise under the same rule; on an *undeclared* field,
however, that array infers a multi-valued `Text` (Issue #1175), not a
`Boolean` — use JSON booleans for arrays you want inferred as booleans.
Turning `multi_valued` on for an existing Boolean field is a
metadata-only change; turning it off rebuilds the field, and is
**Destructive** when the rebuild discards the data of a document without a
stored value of it, as it does for every document holding the field when
the field is `stored: false` — a rebuild re-derives a lexical field of
any type from its stored values only
([#1685](https://github.com/mosuka/laurus/issues/1685),
[#1889](https://github.com/mosuka/laurus/issues/1889); see
[Changing a field](#changing-a-field)).

Text fields accept `multi_valued = true` as well (Issue #1175), together
with a second option, `position_increment_gap` (default `100`, matching
Lucene and Elasticsearch). Every element of a multi-valued text field is
analyzed on its own by the field's analyzer, and the tokens of all
elements are appended to **one ascending position sequence**: the first
token of element `n + 1` is placed `position_increment_gap` positions
after the last token of element `n`. The gap is charged per element, even
for an element that analyzes to no tokens. Everything else follows from
that numbering:

- A `TermQuery` (or a DSL term such as `tags:rust`) matches a document if
  **any** element contains the term (Lucene-style "any match").
- A `PhraseQuery` cannot span two elements unless its slop is at least
  `position_increment_gap` — the threshold is exactly `slop == gap`. With
  the default gap, `["hello world", "foo bar"]` does **not** match the
  phrase `"world foo"` at slop 0 through 99 and **does** match at slop
  100. Span queries (`SpanNearQuery`) inherit the same protection.
- A gap of `0` numbers the elements as if they had been concatenated, so
  phrases then match across element boundaries. The gap is never a
  "restart at 0".
- Repeated terms across elements raise the term frequency (and hence the
  BM25 score) but not the hit count, like the other multi-valued types.
  The field length is the number of positions, not the number of tokens —
  a synonym stacked on another token (`position_increment = 0`) shares its
  position and is not counted again — so the gap itself does not inflate
  BM25 length normalization.
- Positions must be stored for phrase queries of two or more terms to
  work at all (`term_vectors: true`, the default); without them the search
  is rejected with a query error, for multi-valued and single-valued
  fields alike. A quoted value that analyzes to one token, such as
  `tags:"lang/rust"` on a `keyword` field, is a term match and does not
  need positions.

A multi-valued text field is highlighted element by element — only the
elements that match contribute fragments, and a fragment never straddles
two elements; see [Highlighting](../laurus/highlighting.md). Under the
`Dynamic` policy a JSON array whose elements are all strings infers a
multi-valued `DateTime` when every element parses as RFC 3339 and a
multi-valued `Text` otherwise (e.g. `["rust", "search"]`); a *single*
string still infers `Text`, never a datetime. Turning `multi_valued` on
for an existing Text field is a metadata-only change; turning it off
rebuilds the field, and is **Destructive** when the rebuild discards the
data of a document without a stored value of it, as it does for every
document holding the field when it is `stored: false` — like every
lexical type, a rebuild has only the stored values to rebuild from.
Changing `position_increment_gap` rebuilds the field when it stores
positions (`term_vectors: true`), and is `Destructive` on the same terms,
because the existing postings were numbered under the old gap; when
`term_vectors` is `false` the gap is unobservable and the change is
metadata-only.

Bytes fields accept `multi_valued = true` as well (Issue #1176), but the
mechanism differs from every other multi-valued type, Boolean included:
`BytesOption` has no `indexed` flag at all — a `Bytes` value is **never
lexically indexed**, so there are no BKD points and no term postings, and
`multi_valued` has no "any match" query semantics to speak of. It only
governs the stored shape and the ingestion arity. `DataValue::BytesArray`
is `Vec<(Vec<u8>, Option<String>)>`: unlike the bare `Vec<T>` every other
`*Array` variant uses, each element mirrors the scalar
`Bytes(Vec<u8>, Option<String>)` shape exactly, carrying its own MIME
type. A `Bytes` value — scalar or array — can never be inferred for an
**undeclared** field under the `Dynamic` policy (see
[Type inference rules](#type-inference-rules-dynamic-policy) above); a
multi-valued bytes field must always be declared explicitly. Once
declared, a single `Bytes` value or a base64 `Text` string is auto-wrapped
into a one-element array (a `Text` element is decoded as base64, the same
rule the scalar field uses), and an empty numeric array (`[]`) is accepted
as an empty byte-value list. Turning `multi_valued` on for an existing
Bytes field is a metadata-only change; turning it off requires a reindex,
which rebuilds the stored values. A Bytes field holds nothing but its
stored values, so a document without one has nothing to lose, and the
change is a `Reindex` whether the field is stored or not
([#1889](https://github.com/mosuka/laurus/issues/1889)).

Faceting expands every multi-valued type element by element (Issue #1187):
each integer, float, boolean, datetime or text element becomes its own facet
value (a text element containing `/` becomes a hierarchical path), counted
once per document even when an element repeats; geo and bytes arrays are not
facetable and contribute nothing. See
[Faceting](../laurus/faceting.md#multi-valued-fields) for the element formats.

Single values sent to a multi-valued field are auto-wrapped into a
one-element array; arrays sent to a single-valued field are rejected
rather than silently truncating (the error tells you to declare the field
with `multi_valued = true`). An empty array sent to a multi-valued geo,
datetime, boolean or text field is accepted and simply has no points,
instants or terms, so it matches no spatial, range, term or phrase query;
an empty array on a multi-valued bytes field is accepted the same way and
is simply stored as an empty list — a `Bytes` field is never queried, so
there is no query for it to not match.

Segments that contain multi-valued geo, datetime, boolean, text or bytes
values use new stored-field type tags and cannot be read by builds that
predate these features; there is no format version bump, so an older
reader fails loudly instead of misreading the data. Stored multi-valued
datetimes are kept at microsecond precision (one `i64` Unix microsecond
per instant, so sub-microsecond digits are truncated), whereas a
single-valued `DateTime` keeps its full precision. Stored multi-valued
booleans are written one byte per element (not bit-packed). Stored
multi-valued text values are written as an element count followed by each
string with its length prefix — the same body as a single-valued text
value. Stored multi-valued bytes values are written as an element count
followed by, for each element, the same (MIME, then data) length-prefixed
layout the scalar `Bytes` value uses (an empty MIME string means `None`).

### Type conflicts

When a value arrives for a field that is **already declared**, Laurus attempts
to coerce the value to the declared type. A field the `Dynamic` policy adds
for the document is coerced the same way, to the type it has when the
document is indexed. The coercion rules are:

| Declared type | Incoming value | Result |
| :--- | :--- | :--- |
| `Integer` | `Int64` | stored as-is |
| `Integer` | `Float64(3.14)` | **truncated to `3`** (information loss — see warning below) |
| `Integer` | `Text("42")` | parsed as `42` |
| `Integer` | `Text("abc")` | error |
| `Integer` | `NaN` or infinite `Float64` | error (not truncated) |
| `Float` | `Int64` | widened to `f64` |
| `Float` | `Text("3.14")` | parsed |
| `Float` | `NaN` or infinite `Float64`, or a `Text` that parses to one (`"nan"`, `"inf"`, `"1e400"`) | error |
| `Geo` / `Geo3d` | a point with a `NaN` or infinite coordinate | error |
| `Boolean` | `Int64(0)` / `Int64(1)` | `false` / `true` |
| `Boolean` | `Text("true"/"false")` | parsed (case-insensitive) |
| `Text` | any scalar | stringified |
| `Bytes` | `Text(s)` | decoded as base64 (error if `s` is not valid base64) |
| `Geo` / `Geo3d` | anything other than matching variant | error |
| `Geo` / `Geo3d` (single-valued) | `GeoArray` / `GeoEcefArray` | error (declare `multi_valued = true`) |
| `Geo` / `Geo3d` with `multi_valued = true` | `GeoArray` / `GeoEcefArray` | stored as-is |
| `Geo` / `Geo3d` with `multi_valued = true` | matching single point | wrapped into a one-element array |
| `Geo` / `Geo3d` with `multi_valued = true` | empty numeric array (`[]`) | empty point list |
| `DateTime` (single-valued) | `DateTimeArray` | error (declare `multi_valued = true`) |
| `DateTime` with `multi_valued = true` | `DateTimeArray` | stored as-is |
| `DateTime` with `multi_valued = true` | single `DateTime` or RFC 3339 `Text` | wrapped into a one-element array |
| `DateTime` with `multi_valued = true` | empty numeric array (`[]`) | empty instant list |
| `DateTime` with `multi_valued = true` | anything else | error |
| `Boolean` (single-valued) | `BoolArray` | error (declare `multi_valued = true`) |
| `Boolean` with `multi_valued = true` | `BoolArray` | stored as-is |
| `Boolean` with `multi_valued = true` | single `Bool`, `Int64(0)` / `Int64(1)` or `Text("true"/"false")` | wrapped into a one-element array (same scalar rule as above) |
| `Boolean` with `multi_valued = true` | `Int64Array` | widened element-wise under the same `0` / `1` rule (`[0, 1]` → `[false, true]`; `[0, 2]` is an error: only 0 and 1 are accepted) |
| `Boolean` with `multi_valued = true` | empty numeric array (`[]`) | empty boolean list (matches no term query) |
| `Boolean` with `multi_valued = true` | anything else | error |
| `Integer` / `Float` with `multi_valued = true` | `BoolArray` | widened element-wise to `0` / `1` (a single-valued `Integer` / `Float` rejects it, asking for `multi_valued = true`) |
| `Text` (single-valued) | `TextArray` | error (declare `multi_valued = true`) |
| `Text` with `multi_valued = true` | `TextArray` | stored as-is |
| `Text` with `multi_valued = true` | single `Text`, `Int64`, `Float64`, `Bool` or `DateTime` | stringified and wrapped into a one-element array (same scalar rule as above) |
| `Text` with `multi_valued = true` | `Int64Array` / `Float64Array` / `BoolArray` / `DateTimeArray` | stringified element-wise (datetimes as RFC 3339) |
| `Text` with `multi_valued = true` | `Null` or empty numeric array (`[]`) | empty string list (matches no term or phrase query) |
| `Text` with `multi_valued = true` | anything else (geo arrays, vectors, bytes) | error |
| `Integer` / `Float` / `Boolean` / `DateTime` with `multi_valued = true` | `TextArray` | parsed element-wise under the same rule as a scalar `Text` (`["1", "2"]` → `[1, 2]`; a bad element is an error naming it). A single-valued `Integer` / `Float` / `Boolean` / `DateTime` rejects it, asking for `multi_valued = true` |
| `Bytes` (single-valued) | `BytesArray` | error (declare `multi_valued = true`) |
| `Bytes` with `multi_valued = true` | `BytesArray` | stored as-is |
| `Bytes` with `multi_valued = true` | single `Bytes` or base64 `Text` | wrapped into a one-element array (same scalar rule as above) |
| `Bytes` with `multi_valued = true` | `TextArray` | each element decoded as base64 (same scalar rule as above, applied element-wise; MIME is always `None`) |
| `Bytes` with `multi_valued = true` | empty numeric array (`[]`) | empty byte-value list |
| `Bytes` with `multi_valued = true` | anything else | error |
| vector (`Hnsw`/`Flat`/`Ivf`) | `Text` or `Bytes` | passed through unchanged for the field's embedder |
| vector (`Hnsw`/`Flat`/`Ivf`) | numeric array | cast element-wise to `f32` |
| vector (`Hnsw`/`Flat`/`Ivf`) | `VectorArray` | error (token vectors need a `MultiVector` field) |
| `MultiVector` | `VectorArray` with 1–8,192 vectors of the field's dimension, all finite | stored as-is |
| `MultiVector` | anything else (a single vector, a flat numeric array, text) | error |

A number must be finite: a `NaN` or infinite value, or an element of a
multi-valued field that is one, is rejected with `InvalidArgument` before the
document reaches the WAL. The document store could not read such a value
back, and a `NaN` cannot be indexed. An undeclared field under the `Dynamic`
policy is checked the same way before it is added to the schema. Vector
fields reject a `NaN` or infinite component in the vector store.

Coercion errors interact with the policy:

- `Strict`: error is returned immediately.
- `Dynamic`: error is returned — the coercion layer already applied every
  conversion that is considered safe.
- `Ignore`: the offending field is dropped; the rest of the document is
  indexed.

A `LexicalStore` used without the `Engine` applies the same rules to the
fields its schema declares, and returns the error for a value they reject
([#1874](https://github.com/mosuka/laurus/issues/1874)). It ignores a field
its schema does not declare, other than a reserved one such as `_id`. A
`LexicalStore` without a schema indexes every field by its value's own type.

> **⚠️ Warning: silent information loss is possible.**
>
> Several coercions throw away information without reporting an error:
>
> - An `Integer` field **truncates** incoming `Float` values (`3.14` → `3`,
>   `-3.9` → `-3`). Ingest does not fail, except for a `NaN` or infinite
>   value, which is rejected rather than truncated.
> - A `Float` field may lose precision for very large integers that do not
>   fit in an `f64` mantissa.
> - A `Text` field accepts any scalar by stringifying it, losing the
>   original type.
> - `Ignore` drops incompatible fields quietly.
>
> If the correctness of your data matters more than the convenience of
> schema-less ingestion, use `DynamicFieldPolicy::Strict` (or declare every
> field up-front). The `Dynamic` policy prioritises keeping the document
> ingestable over preserving every bit of incoming data.

### Query DSL and undeclared fields

Once the schema is settled, the query parser validates that every
`field:value` clause references a declared field. Typos such as
`titl:hello` (for `title:hello`) produce a clear parse error instead of
returning silently-empty results.

## Dynamic Field Management

Fields can be added to, removed from, or changed on a running engine at
runtime.

### Adding a Field

Use `Engine::add_field()` to add a new field to the schema.

#### Adding a Lexical Field

```rust,ignore
let updated_schema = engine.add_field(
    "category",
    FieldOption::Text(TextOption::default()),
).await?;
```

#### Adding a Vector Field

```rust,ignore
let updated_schema = engine.add_field(
    "embedding",
    FieldOption::Flat(FlatOption::default().dimension(384)),
).await?;
```

Existing documents are unaffected—they simply have no value for the new
field.

Before `add_field`, or a put that adds a field under `Dynamic`, adds the field,
it commits the documents written since the last `commit()` to the store of the
field. When that commit fails, for example on an I/O error, the call returns
its error and adds nothing: send it again once the cause is fixed, without
reopening the index ([#2071](https://github.com/mosuka/laurus/issues/2071)).

If a schema-persist hook was configured via
`Engine::builder().persist_schema_with(hook)`, `add_field`/`delete_field`/
`update_field`, and a put that adds a field under `Dynamic`, call it
themselves before returning, persisting the schema on the caller's behalf
(both `laurus-cli` and `laurus-server` configure this hook to replace
`schema.toml` atomically and durably; see
[Durability of the index directory](../laurus/persistence.md#durability-of-the-index-directory)).
Otherwise, as before, the returned
`Schema` should be persisted (e.g., to `schema.toml`) by the caller.

When the hook cannot save a changed field, the call returns its error, but the
change stays in effect in memory. Opened under the schema saved before, the
index would lose the field for documents written after the change, or not open
at all. So each put, `add_field` and `commit()` of the same engine calls the
hook again first. It goes on once the schema is saved, and otherwise returns
the hook's error without writing anything
([#2070](https://github.com/mosuka/laurus/issues/2070)). Deletes, searches and
the commits of the `CommitPolicy` go on meanwhile. So do `delete_field` and
`update_field`, which save the schema after their change: a field that the
hook does not accept can be deleted. Only an `update_field` that may discard
the field's data has to save the schema before it, too. An `add_field` sent again saves the
schema, and then reports that the field exists; a `delete_field`, that it does
not.

An `update_field` that may discard a field's data calls the hook once more,
before it discards anything, with the field recorded in `pending_reindex`
(see [Changing a Field](#changing-a-field)).

### Removing a Field

Use `Engine::delete_field()` to remove a field from the schema.

```rust,ignore
let updated_schema = engine.delete_field("category").await?;
```

When a field is deleted:

- The field definition is removed from the schema.
- A lexical field's data is discarded: every segment is rewritten without
  the field's postings, points, norms, doc values and stored values
  ([#1546](https://github.com/mosuka/laurus/issues/1546)). Like a lexical
  `Reindex`, this takes time in proportion to the index, and puts wait for
  it. A field deleted by an earlier version keeps its data in the segments.
- A vector field's files stay in storage until a field with the same name
  is added again (see below).
- If the field was listed in `default_fields`, it is automatically removed.
- If the field was listed in `pending_reindex`, it is removed from it too, so
  `GetSchema` no longer reports the field as having lost its data. A
  `schema.toml` written before
  [#1548](https://github.com/mosuka/laurus/issues/1548) can still name a
  deleted field there. The engine drops such a name when it opens the index,
  so the schema it persists after the next `add_field`, `delete_field` or
  `update_field` no longer has it. `GetSchema` and `laurus get schema` read
  `schema.toml`, so they show the name until then.
- Any per-field analyzer or embedder registered for the field is
  unregistered.
- A put that waits for the call and has a value for the field handles it as
  undeclared, as a put after the call would: `Strict` rejects the document,
  `Dynamic` adds the field again, and `Ignore` drops the value
  ([#1498](https://github.com/mosuka/laurus/issues/1498)).

Adding a field with the same name later does not bring its data back, and
the field starts empty. A lexical field's data was discarded when it was
deleted, also for a field from the schema the engine was opened with, which
can be added again in the same process (Issue #1546). For a vector field,
`Engine::add_field()` discards the files the deleted field left
(Issue #1535). Deletes stop reaching a field once it is removed, so its old
data would return deleted documents, and it may have been written under another
type, analyzer, dimension or index kind. Documents put before the deletion
still return their old value for the field from the document store, but no
search finds them by it; put them again to index them. Adding a vector field
commits first, as `Engine::commit()` does.

### Changing a Field

Use `Engine::update_field()` to change an existing field's type/options on
a running engine.

```rust,ignore
let outcome = engine.update_field(
    "title",
    FieldOption::Text(TextOption::default().analyzer("english")),
    UpdateFieldOptions { reindex: true, ..Default::default() },
).await?;
```

The requested change is classified into one of three kinds, reported as
`outcome.classification`:

- **`MetadataOnly`** — no existing data is affected; always applied (e.g.
  an HNSW field's `default_ef_search`).
- **`Reindex`** — can be rebuilt from the field's already-stored values
  (e.g. a text field's `analyzer` or — while `term_vectors` is on — its
  `position_increment_gap`, `indexed: false → true`, `indexed: true → false`
  on an `Integer`, `Float`, `DateTime` or `Geo` field, a stored field's type,
  such as `Text` to `Integer`, an HNSW field's `m`/`ef_construction`, or a
  vector field's index kind among `Hnsw`, `Flat` and `Ivf`), keeps the
  data a document without a stored value already has (e.g. turning
  `doc_values` on for a `stored: false` field), or finds no data to discard
  (e.g. a vector field's `dimension` when no live document holds a vector
  of it).
- **`Destructive`** — cannot be rebuilt from existing data; applying it
  discards the field's data (e.g. a vector field's `dimension`/`embedder`/
  `distance` or its index kind to or from `MultiVector` while a live
  document holds a vector of it, or, on a `stored: false` field holding
  data, a type change or turning `multi_valued` off when the new option
  indexes the field).
  A lexical field is rebuilt from its stored values only, so a rebuild of
  a `stored: false` lexical field discards the data of the documents
  holding it ([#1685](https://github.com/mosuka/laurus/issues/1685)),
  unless the change indexes the field as before, such as turning
  `doc_values` on. A lexical rebuild is `Destructive` when it discards the
  data of a live document, and a `Reindex` otherwise, whether the field is
  stored or not, with one exception for turning `indexed` on
  ([#1889](https://github.com/mosuka/laurus/issues/1889); see below).
  A change that empties a vector field, and a change between a lexical
  and a vector type, are classified the same way: `Destructive` when a
  live document holds the field's data, and a `Reindex` otherwise
  ([#1902](https://github.com/mosuka/laurus/issues/1902); see below).

A change between a lexical and a vector type, such as `Text` to `Flat`,
starts the field empty as its new type
([#1876](https://github.com/mosuka/laurus/issues/1876)). It is
`Destructive` when a live document holds the field's data in its old type:
a vector, or terms, points or a stored value of the lexical field.
Otherwise it is a `Reindex`
([#1902](https://github.com/mosuka/laurus/issues/1902)), with one
exception. A lexical field that is neither indexed nor stored, or a `Bytes`
field that is not stored, kept nothing of the values documents were
written with, so nothing tells those documents from the others, and none
of them gets a vector: changing such a field to a vector type is
`Destructive`, as turning `indexed` on for it is. As there, a field whose
`stored` was turned on later is not caught: the change is a `Reindex` when
no document holds a stored value, though the documents written before
kept nothing either. Nothing of the field's old type is kept, as when the
field is deleted:

- The lexical side is rewritten in every segment, which takes time in
  proportion to the index. A field that leaves it loses its data there, and
  one that joins it starts without any data an earlier version left under
  its name.
- A vector field's files are deleted.
- A field that becomes a vector field leaves `default_fields`, since a
  lexical query cannot match it. An index opened with a vector field in
  `default_fields`, as a schema saved after such a change by an earlier
  version can have, drops it from the list with a warning.

The change first commits, as `Engine::commit()` does.

A change that empties a vector field, or a change between a lexical and a
vector type, finds out whether a live document holds the field's data from
the store the field leaves or is recreated in: the vector segments, or the
lexical segments' norms and stored documents. An applied call reads them
after its commit. A dry run, and a call refused for want of `reindex`, read
the documents written since the last commit too, as the applied call would
commit them first. The read stops at the first document holding the data.
When the read fails, the change stays `Destructive`, and
a warning is logged.

`Reindex` and `Destructive` changes are rejected unless you explicitly
pass `UpdateFieldOptions { reindex: true, .. }` — an opt-in gate against
accidentally triggering an expensive rebuild or a data-losing change.

Editing `schema.toml` while the index is closed does not get around it for a
lexical field: the index records the option each lexical field was written
with, and opening it under an option that differs by a `Reindex` or
`Destructive` change fails
([#1873](https://github.com/mosuka/laurus/issues/1873)). See
[Editing an existing lexical field](../laurus-cli/schema_format.md#editing-an-existing-lexical-field).

`update_field` waits for the puts already being written, which finish under
the field's old option. A put that waits for `update_field` is coerced to the
new option, and a value that cannot be is handled as
[Type conflicts](#type-conflicts) describes
([#1498](https://github.com/mosuka/laurus/issues/1498)).

A lexical `Reindex` converts each document's stored value of the field to
the new option, with the rules a put follows (see
[Type conflicts](#type-conflicts)), and indexes the converted value
([#1683](https://github.com/mosuka/laurus/issues/1683)). A document put
before a change of the field's type is then found, sorted and faceted as
one put after it: after `Text` to `Integer`, a stored `"42"` becomes the
integer `42`, which a range query finds. When the field becomes
single-valued (`multi_valued` turned off), a one-element array, which is
how a `multi_valued` field stores even one value, becomes its element, and
an empty array becomes no value.

A stored value the new option cannot take, such as `"abc"` for `Integer`,
an integer for `Geo`, or an array of two or more values for a field that
becomes single-valued, makes `update_field` fail with `InvalidArgument`
under every `DynamicFieldPolicy`. The error names the document's `_id` and
the value, and nothing changes: the schema and the index stay as they
were. Fix or delete those documents and call `update_field` again. A dry
run does not check the values. The document store keeps the values
documents were put with, so `get_documents` and the documents a search
returns show them unconverted.

A `MetadataOnly` change takes effect in the open index at once, without
reopening it or restarting `laurus serve`
([#1494](https://github.com/mosuka/laurus/issues/1494)). A vector field's
new `default_ef_search`, `n_probe` or `base_weight` applies to the next
search. A lexical field's new option (e.g. `stored`, or `indexed` or
`doc_values` turned off) applies to the documents written after the
change; the documents written before it keep the option they were
written with.

A document therefore has no stored value of a field that is
`stored: false`, nor of one whose `stored` was turned on after it was
written, and a rebuild of the field has none to re-derive it from
([#1872](https://github.com/mosuka/laurus/issues/1872)):

- **Kept:** when the new option indexes the field as the old one did,
  such a document keeps its terms, points and norms. That is a change of
  `doc_values` or `highlight_offsets`, or turning `indexed` or
  `multi_valued` on, or `term_vectors` off. Doc values and stored tokens
  for highlighting are built from stored values only, so such a document
  had none to keep.
- **Discarded:** any other rebuild discards its data of the field: a
  change of `analyzer` or of type, `term_vectors` turned on, a
  `position_increment_gap` change while positions are stored, or
  `multi_valued` turned off.

`update_field` classifies a lexical rebuild by what it does
([#1889](https://github.com/mosuka/laurus/issues/1889)): `Destructive`,
with the field recorded in `pending_reindex`, when it discards the data of
a live document, and a `Reindex` otherwise. So a change of a `stored: false`
field is a `Reindex` when it keeps every document's data, or when no
document holds the field. A change to an option that does not index the
field, such as a type change to `Bytes`, drops every document's terms and
points, as turning `indexed` off does, and is a `Reindex` too: a document
put under the new option would hold none either. One change is `Destructive` without discarding
anything: turning `indexed` on for a `stored: false` field. A document
written while the field was neither indexed nor stored kept nothing of its
value, and nothing in the index tells it from a document without the
field, so the change is recorded until every document written before it is
deleted or put again. On a field whose `stored` was turned on later,
turning `indexed` on is a `Reindex`, and the documents written while the
field was neither indexed nor stored stay unfound all the same.

A dry run reports the same. To find out, it reads the index's stored
documents, and the documents written since the last commit, for a change
of the second kind; it stops at the first document it would discard. To
keep those documents, put them again with their values before the change.

Turning `indexed` off on an `Integer`, `Float`, `DateTime` or `Geo` field
rebuilds it, and is a `Reindex` whether the field is stored or not
([#1868](https://github.com/mosuka/laurus/issues/1868)). A range or geo
query on these fields scans the stored documents of a segment that has no
BKD tree for the field. Applied to the documents written afterwards only,
the change would leave segments with the tree and segments without it, and
a search with a filter, or any search after a merge, would miss the
documents of the latter. The rebuild removes the field's tree and terms
from every segment: a stored field's range and geo queries then scan every
document, and a field that is not stored matches no query, as when it is
created with `indexed: false`. Turning a `Geo3d` field's `indexed` off
rebuilds it too ([#1951](https://github.com/mosuka/laurus/issues/1951)).
Its queries match only through the tree, but in a Boolean query they may
check the documents of a more selective clause from the field's DocValues,
and a merge of segments with and without the tree would write a column
holding values whose points no tree holds.

A `Reindex` keeps the deletes and updates made since the last `commit()`:
a deleted document does not come back in search after the rebuild
([#1527](https://github.com/mosuka/laurus/issues/1527)).

A `Reindex` succeeds once it has published the rebuilt segments. A step of
the rebuild that fails after that is logged as a warning that names the
field, and the field uses the rebuilt segments
([#1436](https://github.com/mosuka/laurus/issues/1436),
[#1538](https://github.com/mosuka/laurus/issues/1538)). That includes the
storage sync that makes the published manifest durable: when it fails, the
replaced segments' files are kept until the index is next opened, in case
a crash brings back the previous manifest
([#1542](https://github.com/mosuka/laurus/issues/1542)). The open deletes
them once a sync of the storage succeeds
([#1812](https://github.com/mosuka/laurus/issues/1812)).

Searches keep running while a vector field is rebuilt. Until the rebuilt
segments replace the field's segments, a search reads the field as it was
before the `Reindex`: the replaced segments' files are deleted, and the
deletion marks of the documents the rebuild dropped are forgotten, only
after that ([#1543](https://github.com/mosuka/laurus/issues/1543)).

Applying a `Destructive` change records the field's name in the schema's
`pending_reindex` set. This is a visibility mechanism against the known
Solr failure mode where the schema and the index silently drift apart —
check it via `GetSchema` / `laurus get schema` to find fields whose data
no longer matches the schema, and re-ingest their documents as needed.

A field stays there while a document written before the change is live
([#1890](https://github.com/mosuka/laurus/issues/1890)). A later `Reindex`
does not remove it: a rebuild re-derives the field from stored values and
raw vectors, which a document that lost its data does not have. The field
leaves once every document written before the change has been deleted, or
put again, and committed, or when the field is deleted. The engine checks
after each `commit` it is asked for (also those `CommitPolicy::EveryDocs`
makes), after each `update_field` that rebuilds a field, and when it is
built; `CommitPolicy::Interval`'s background commits do not check, so the
field leaves at the next of those instead.

The field is recorded, and the schema saved through the schema-persist hook,
before the change discards anything
([#1875](https://github.com/mosuka/laurus/issues/1875)): a change of a vector
field, or between a lexical and a vector option, that is `Destructive` because
a live document holds the field's data
([#1902](https://github.com/mosuka/laurus/issues/1902)), and a lexical rebuild
whose new option indexes the field, and not as the old one did. A crash or a failed save during the change then leaves a saved schema
that reports the field. That schema still gives the field its old option.
When the index does not open under it, as after a lexical change that rewrote
the segments ([#1873](https://github.com/mosuka/laurus/issues/1873)), give the
field its new option and keep its `pending_reindex` entry. If that first save
fails, the change fails with nothing changed. A change that turns out to
discard nothing, such as a lexical rebuild whose documents all have a stored
value, puts the field's entry back as it was, and so does a step that fails
with the data as it was. The field can be left recorded although it lost
nothing: after a crash during the change, a vector rebuild that fails once
the field's data may be gone, or a call dropped before it ends. It leaves as
any other field does.

A vector field's registered embedder follows its new `embedder` option
(Issue #1354): naming one registers it, and removing the name unregisters
the previous one, so the field falls back to the default embedder (text
sent to it is rejected when that default is `PrecomputedEmbedder`). A
change to a field that names no embedder, before or after, leaves an
embedder registered directly through `EngineBuilder::embedder` in place.

Pass `UpdateFieldOptions { dry_run: true, .. }` to see how a change would
be classified without applying anything.

A vector field's segment manifest records the `dimension` and `distance` its
files are written with, and the index kind of each segment. The index opens
only under a schema that gives the field the same `dimension` and `distance`
([#1547](https://github.com/mosuka/laurus/issues/1547)) and a kind that reads
its segments: `Hnsw`, `Flat` and `Ivf` read each other's, and `MultiVector`
only its own ([#1579](https://github.com/mosuka/laurus/issues/1579)). Change
them with `update_field` rather than in the schema the index is opened with:

- A change between `Hnsw`, `Flat` and `Ivf` is a `Reindex`. The field is
  rebuilt as the new kind from the vectors its segments hold, as any vector
  `Reindex` is: those of its `rerank_storage` when it has one, and otherwise
  those decoded from its `quantizer`.
- A change of `dimension` or `distance`, or of the kind to or from
  `MultiVector`, recreates the field empty under the new option. It is
  `Destructive` while a live document holds a vector of the field, and a
  `Reindex` otherwise
  ([#1902](https://github.com/mosuka/laurus/issues/1902)).

A segment keeps the kind it was written as, as it keeps its quantizer, until a
merge or a rebuild of the field rewrites it. Segments of another kind than the
schema's are left by a crash between the rebuild and saving the schema, or by
a kind changed in the schema the index is opened with. A search scans them
exactly, which is slower than the index the schema names when they are large,
and laurus logs a warning when it opens such a field. See
[Editing an existing vector field](../laurus-cli/schema_format.md#editing-an-existing-vector-field)
for what may still change in `schema.toml`.

## Schema Design Tips

1. **Separate lexical and vector fields** — a field is either lexical or vector, never both. For hybrid search, create separate fields (e.g., `body` for text, `body_vec` for vector).

2. **Use `KeywordAnalyzer` for exact-match fields** — category, status, and tag fields should use `KeywordAnalyzer` via `PerFieldAnalyzer` to avoid tokenization.

3. **Choose the right vector index** — use HNSW for most cases, Flat for small datasets, IVF for very large datasets. See [Vector Indexing](indexing/vector_indexing.md).

4. **Set default fields** — if you use the Query DSL, set default fields so users can write `hello` instead of `body:hello`.

5. **Use the schema generator** — run `laurus create schema` to interactively build a schema TOML file instead of writing it by hand. See [CLI Commands](../laurus-cli/commands.md#create-schema).
