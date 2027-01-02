# Vector Search

Vector search finds documents by semantic similarity. Instead of matching keywords, it compares the meaning of the query against document embeddings in vector space.

## Basic Usage

### Builder API

```rust
use laurus::SearchRequestBuilder;
use laurus::vector::search::searcher::VectorSearchQuery;
use laurus::vector::store::request::QueryPayload;
use laurus::data::DataValue;

let request = SearchRequestBuilder::new()
    .vector_query(
        VectorSearchQuery::Payloads(vec![
            QueryPayload {
                field: "embedding".to_string(),
                payload: DataValue::Text("systems programming language".to_string()),
                weight: 1.0,
            },
        ])
    )
    .limit(10)
    .build();

let results = engine.search(request).await?.results;
```

The `QueryPayload` stores raw data (text, bytes, etc.) that will be embedded at search time using the configured embedder.

### Query DSL

```rust
use laurus::vector::VectorQueryParser;

let parser = VectorQueryParser::new(embedder.clone())
    .with_default_field("embedding");

let request = parser.parse(r#"embedding:"systems programming""#).await?;
```

## VectorSearchQuery

The vector search query is specified as a `VectorSearchQuery` enum:

| Variant | Description |
| :--- | :--- |
| `Payloads(Vec<QueryPayload>)` | Raw payloads (text, bytes, etc.) to be embedded at search time |
| `Vectors(Vec<QueryVector>)` | Pre-embedded query vectors ready for nearest-neighbor search |

### QueryPayload

| Field | Type | Description |
| :--- | :--- | :--- |
| `field` | `String` | Target vector field name |
| `payload` | `DataValue` | The payload to embed (e.g., `DataValue::Text(...)`) |
| `weight` | `f32` | Score weight (default: 1.0); finite and at least `0` (see [Weights](#weights)) |

### QueryVector

| Field | Type | Description |
| :--- | :--- | :--- |
| `vector` | `Vector` | Pre-computed dense vector embedding; every component finite, and the dimension of every field it is searched in |
| `weight` | `f32` | Score weight (default: 1.0); finite and at least `0` (see [Weights](#weights)) |
| `fields` | `Option<Vec<String>>` | Optional field restriction (see [Field routing](#field-routing)) |

Every component of a query vector must be finite, as for a document's
vector. A `NaN` or infinite component makes the search fail with
`InvalidArgument` (HTTP 400, gRPC `INVALID_ARGUMENT`), whatever the data,
also when a filter matches nothing (Issue #1573). Such a query used to
search and, depending on the distance metric, return no results, every
document at a score of `0`, or inflated scores. A vector the embedder
returns for a `QueryPayload` or a DSL clause is checked the same way as
soon as it is embedded. Over HTTP, a number too large for a 32-bit float
becomes infinite, so it is rejected too.

A query vector must also have the dimension of every field it is searched
in: a field it names, or a field the request's `fields` pick for it (see
[Field routing](#field-routing)). Otherwise the search fails with
`InvalidArgument` (HTTP 400, gRPC `INVALID_ARGUMENT`), whatever the data,
also when the field holds no vectors or a filter matches nothing
(Issue #1575). Such a query used to fail with an internal error (HTTP 500),
panic, or crash the process, depending on the field's quantizer; it was
answered without an error only when nothing was compared with it, for
example while the field it named held no vectors. The vector the embedder
returns for a DSL clause is checked once the DSL is parsed, also when a
filter matches nothing. The vector it returns for a `QueryPayload` is
checked once the payload is embedded: with a DSL query, when the DSL is
parsed; otherwise after the filter, so a filter that matches nothing
skips it. A query vector that names no field, with no `fields` in the
request, is searched only in the fields of its own dimension and is not
checked.

### Examples

```rust
use laurus::vector::search::searcher::VectorSearchQuery;
use laurus::vector::store::request::{QueryPayload, QueryVector};
use laurus::vector::core::vector::Vector;
use laurus::data::DataValue;

// Text query (will be embedded at search time)
let query = VectorSearchQuery::Payloads(vec![
    QueryPayload {
        field: "text_vec".to_string(),
        payload: DataValue::Text("machine learning".to_string()),
        weight: 1.0,
    },
]);

// Pre-computed vector
let query = VectorSearchQuery::Vectors(vec![
    QueryVector {
        vector: Vector::from(vec![0.1, 0.2, 0.3]),
        weight: 1.0,
        fields: Some(vec!["embedding".to_string()]),
    },
]);
```

## Multi-Field Vector Search

You can search across multiple vector fields in a single request:

```rust
use laurus::vector::search::searcher::VectorSearchQuery;
use laurus::vector::store::request::QueryPayload;
use laurus::data::DataValue;

let query = VectorSearchQuery::Payloads(vec![
    QueryPayload {
        field: "text_vec".to_string(),
        payload: DataValue::Text("cute kitten".to_string()),
        weight: 1.0,
    },
    QueryPayload {
        field: "image_vec".to_string(),
        payload: DataValue::Text("fluffy cat".to_string()),
        weight: 1.0,
    },
]);
```

Each clause produces a vector that is searched against its respective field. Results are combined using the configured score mode.

### Score Modes

| Mode | Description |
| :--- | :--- |
| `WeightedSum` (default) | Sum of (similarity * weight) across all clauses |
| `MaxSim` | Maximum similarity score across clauses |
| `LateInteraction` | Currently the same as `WeightedSum`, because a vector field holds one vector per document. For token-level (ColBERT-style) late interaction, use a [late-interaction rescore](#late-interaction-rescore) |

### Parallel Multi-Vector Execution

When a request carries multiple query vectors (e.g., several fields, or
several query embeddings combined by a score mode), Laurus dispatches the
per-query similarity searches in parallel via [rayon][rayon-crate].

Behaviour:

- The parallelisation lives in
  `VectorIndexSearcher::search_batch`'s default implementation. On native
  builds (default `native` feature), once `queries.len()` reaches the
  searcher's `parallel_threshold` (default `4`, overridable per searcher),
  the per-query HNSW / Flat / IVF searches run on rayon's global thread
  pool. Below that threshold the serial loop wins because rayon's dispatch
  overhead (~1-2 µs) would otherwise dominate a single 50-200 µs query.
- On `wasm32` targets the serial path is always used because rayon is
  unavailable.
- Aggregation (the score-mode merge) and the final sort run serially after
  the per-query phase. Score ties are broken by distance, then by ascending
  `doc_id`, so the results are deterministic regardless of rayon's
  work-stealing schedule.

The external API surface (`VectorStore::search`, gRPC `Search`, REST
`POST /v1/search`, all language bindings) is unchanged; parallel execution
is purely an internal optimisation enabled by upgrading laurus. Speedups
scale with the host's available cores — on a 4-core / 8-thread laptop CPU
the parallel path reaches roughly 2× throughput at `B = 64` query vectors,
limited by physical core count and HyperThreading sharing.

[rayon-crate]: https://docs.rs/rayon

### Parallel Brute-Force Scan

Flat and IVF indexes rank candidates with an exhaustive distance scan rather
than a graph walk. When one query's candidate count reaches an internal
threshold (`2048`), that scan is dispatched across [rayon][rayon-crate]'s
global thread pool; below it the serial loop wins because rayon's per-job
dispatch (~1-2 µs) would dominate a small scan.

This is orthogonal to the per-query parallelism above: a batch parallelises
across queries, and each large query further parallelises its own scan on the
same pool, with work-stealing bounding total parallelism to the pool size (no
OS-thread oversubscription). The distance kernel has no side effects, so
results are collected in arbitrary order and then sorted, keeping output
deterministic. On `wasm32` (no rayon) the scan is always serial.

Speedup scales with the host's physical cores and is largest for big Flat
indexes or a wide IVF `n_probe`; scans below the threshold are unaffected.

### IVF Cluster Selection

Before the distance scan, an IVF query first chooses *which* clusters to scan:
it scores the query against every centroid and keeps the `n_probe` nearest.
Clusters without vectors are left out, and do not count towards `n_probe`.
Because the probed clusters are then merged and re-ranked by similarity, the
centroids' relative order does not matter, so the nearest `n_probe` are taken
with an `O(K)` partial selection (`select_nth_unstable_by`) over the `K`
centroids rather than a full `O(K log K)` sort. The saving grows with the
cluster count `K`; at `K = 2048` it cut the per-query coarse step by roughly
18% (Issue #668). The centroid scan itself stays serial — each centroid is a
single distance computation, so dispatching it to rayon costs more than it
saves at realistic cluster counts (`K ≈ √N`).

`n_probe` is the least number of clusters to scan. Where they hold fewer
documents than the search asks for, it goes on to the next nearest clusters
until it has enough (Issue #2092). A small segment, whose clusters may hold one
vector each, gives a full page of hits that way.
[Filter-Aware IVF Search](#filter-aware-ivf-search) describes how a filter and
deletions count.

### Weights

Use the `^` boost syntax in DSL or `weight` in `QueryVector` to adjust how much each field contributes:

```text
text_vec:"cute kitten"^1.0 image_vec:"fluffy cat"^0.5
```

This means text similarity counts twice as much as image similarity.

A weight must be finite and at least `0` (`-0.0` is rejected); any other
weight makes the search fail with `InvalidArgument` (HTTP 400, gRPC
`INVALID_ARGUMENT`), whatever the data, also when a filter matches nothing
(Issue #1552). A weight of `0` gives the vector's hits a score of `0`; in a
hybrid search they still take part in fusion: RRF ranks them, and
`WeightedSum` normalizes a list whose scores are all equal to `1.0`. A
negative weight cannot push results away from a vector: each query
vector's candidates are its nearest neighbors, so it would only reverse
their order. In the DSL, a `^` too large for a 32-bit float is rejected
before any clause is embedded. Over gRPC and HTTP a weight of `0` or `-0`
means unset, so it searches with `1.0`; proto3 cannot tell them apart, and
the HTTP gateway turns a negative number too small for a 32-bit float into
`-0`. There is no upper bound: a score that a very large weight takes past
the largest 32-bit float, about 3.4e38, stays at that value.

The vector `min_score` is compared with the similarity before any weight
is applied. [Distance Metrics](#distance-metrics) lists the similarity of
each metric. It is never negative, so a negative `min_score` is the same as
`0`; a `min_score` that is not finite is rejected with `InvalidArgument`.

A vector field's schema-level `base_weight` (Issue #1084) works the same
way but is a per-field default rather than a per-query override: it is
multiplied into the query weight above, so `base_weight` and `^`/`weight`
compose. Because both only affect the vector side's own scoring, neither
can rebalance a hybrid search's lexical-vs-vector split —
`FusionAlgorithm::RRF` is rank-only and ignores the underlying score
entirely, and `FusionAlgorithm::WeightedSum` min-max normalizes each side
before applying `lexical_weight`/`vector_weight`, which cancels out a
uniform per-field scalar. What both weighting mechanisms DO affect is the
relative priority *among* vector fields when a query targets two or more
at once.

This per-field summing only happens when the query names its target
fields. A field-less query cannot apply `base_weight` (it has no single
field to look it up against — Issue #1084), so when it reaches a document
through more than one same-dimension field it takes that document's
best-scoring field instead of summing across them (Issue #1343; see [Field
Routing](#field-routing) below).

### Field Routing

In a multi-field schema, each vector field has its own HNSW graph. By
default a query searches every vector field; restricting it to named
fields skips the others' graph work entirely.

Two routing inputs are honored, in priority order:

1. **Per-query** — `QueryVector.fields`. The DSL parser sets this from the
   field a clause names, so `image_vec:"fluffy cat"` only searches
   `image_vec`.
2. **Request-level** — `VectorSearchParams.fields`, a list of selectors:
   - `Exact("image_vec")` — match a field by exact name.
   - `Prefix("image_")` — match every field whose name starts with the
     prefix (resolved against the index's field names).

When neither is set, every field of the query vector's dimension is searched
(the default). A query routed to a field never returns documents that lack a
vector in that field.

A field a query vector is routed to by either input must have the query
vector's dimension, or the search fails with `InvalidArgument`, whatever
the data (Issue #1575). A `Prefix` therefore must not pick fields of
another dimension than the query vectors it routes.

A document that holds vectors in two or more of the searched fields still
comes back only once: the field-less fanout collapses to that document's
best-scoring field (Issue #1343), so `limit`/`top_k` counts documents, not
`(document, field)` pairs. This is unlike an explicit multi-field query
(`fields: [Exact("a"), Exact("b")]`), which sums the fields' scores — see
[Weights](#weights) above.

You can apply lexical filters to narrow the vector search results:

```rust
use laurus::SearchRequestBuilder;
use laurus::lexical::TermQuery;
use laurus::vector::search::searcher::VectorSearchQuery;
use laurus::vector::store::request::QueryPayload;
use laurus::data::DataValue;

// Vector search with a category filter
let request = SearchRequestBuilder::new()
    .vector_query(
        VectorSearchQuery::Payloads(vec![
            QueryPayload {
                field: "embedding".to_string(),
                payload: DataValue::Text("machine learning".to_string()),
                weight: 1.0,
            },
        ])
    )
    .filter_query(Box::new(TermQuery::new("category", "tutorial")))
    .limit(10)
    .build();

let results = engine.search(request).await?.results;
```

The filter query runs first on the lexical index to identify allowed document IDs, then the vector search is restricted to those IDs.

#### Filters and Segments

A vector index holds its documents in segments, and a filter rarely leaves the
same share of each. A filter on a date or on newly added documents, for example,
may leave most segments with nothing. So each segment decides for itself how to
apply the filter, from the number of allowed documents between its lowest and its
highest document ID (Issue #2123):

- A segment with none of them is not searched.
- Otherwise, an HNSW or an IVF segment compares that number, not the size of the
  whole allow-set, with what its graph or its clusters would cost, and scores the
  allowed documents directly where there are few of them. The sections below
  describe when.

#### Filter-Aware HNSW Traversal

For HNSW fields the allowed-ID set is pushed into the graph search itself, not
just applied afterwards. During traversal the frontier still expands through
*every* neighbour — including non-matching ones — so the search can cross
non-matching regions of the graph, but only matching documents enter the
result set.

This matters for selective filters. A plain post-filter inspects the fixed
`ef_search` window of nearest neighbours and keeps whichever happen to match;
when matches are rare they can fall entirely outside that window, so the query
returns far fewer hits than exist — sometimes none, even though matching
documents are reachable. Filter-aware traversal keeps searching until it holds
`ef_search` matches and no nearer node is left to visit. A filtered search
therefore finds its nearest matches about as reliably as a search without a
filter does with the same `ef_search`.

The unfiltered path is unchanged: with no filter the traversal behaves exactly
as before. Flat and IVF fields honour the allow-set *inline* — a candidate
whose document ID is not in the set is skipped before the distance kernel runs,
so a selective filter avoids the wasted distance computations a post-filter
would incur. A Flat scan is exhaustive either way, so its recall is unchanged;
where the filter allows at most half of a segment, the scan goes through the
allowed documents alone instead of asking the filter about each one.
[Filter-Aware IVF Search](#filter-aware-ivf-search) describes the IVF one. The
store's post-filter still runs afterwards as a redundant safety net.

A segment skips the graph walk entirely, and scores its allowed documents
directly, where that costs no more than the walk (Issue #2123). The direct scan is
**exact**, so a selective filter returns the true nearest matches rather than an
approximation. What the two cost is estimated from the number of documents in the
segment, `N`, and the number of allowed ones, `A`:

- The direct scan reads `A` vectors.
- The walk visits about `2 × ef_search × N / A × (A / ef_search)^(1/4)` nodes until
  it has found the nearest `ef_search` matches, and never more than `N`. At each one
  it reads the vector, and then spends about as long on the links of the graph and
  the list of candidates as reading another 384 bytes takes.
- The walk can turn out longer than that, and the direct scan then comes on top (see
  below). So its nodes count twice where at most a quarter of the documents is
  allowed, once where at least three quarters are, and `2.5 - 2 × A / N` times in
  between.

A segment with at most `ef_search` allowed documents is therefore always scored
directly, and many others are, too. For vectors of 128 dimensions that are stored in
8 bits each, in a segment of 100,000 documents, the limit is about 41,000 allowed
documents with an `ef_search` of 400, and about 19,000 with one of 50. Segments with
more allowed documents use the filter-aware traversal above.

A walk can take much longer than expected, for example where the allowed documents
are far from the query. So it has a limit: as many nodes as cost the same as the
direct scan, and at least `16 × ef_search`. A walk that reaches the limit does not
return what it has found so far. The search goes on to score the allowed documents
that the walk has not visited, and its result is exact (Issue #2138). In a large
segment, this takes at most about twice as long as the direct scan alone. With product
quantization it can take three times as long or more, since the estimate counts the
vectors as if they were not compressed.

In a large segment, a filter that allows a middling share of the documents thus
takes longer than no filter at all. With one segment of 1,000,000 vectors of 128
dimensions and an `ef_search` of 400, searches for the top 10 took 0.6 ms without a
filter, 1 to 3 ms with a random 10% to 50% of the documents, and 5 ms with a 20%
that are similar to each other. The time grows with the number of allowed documents
in the segment. To shorten it, lower `ef_search`, or set a
[time limit](../../laurus/engine.md#time-limit-and-cancellation).

#### Deletion-Aware HNSW Traversal

Logically deleted documents stay in the HNSW graph until compaction (see
[Deletions & Compaction](../../laurus/deletions.md)), so the walk must skip them
the same way it skips filtered-out documents. The graph traversal applies a
single admission rule: a node enters the result set only if it matches the
filter (when one is present) **and** is not deleted, while the frontier still
expands through deleted nodes to preserve connectivity.

This is what keeps recall correct as deletions accumulate. If deleted nodes were
allowed into the result heap, they would consume the fixed `ef_search` slots and
push out live neighbours — in the worst case an `ef_search` window made entirely
of deleted documents would return nothing. Skipping them during the walk means
the same slots fill with live results instead, so a 10-hit page stays full even
after the nearest documents are deleted. The exact scan of the allowed documents
above and the Flat/IVF inline paths apply the same deletion check.

Once an index has deletions, the estimate and the limit above hold for a search
without a filter as well (Issue #2138). `A` is then the number of live documents in the
segment, and with a filter it is never more than that. So a segment of which nearly all
documents are deleted, as after all of them were added again, is not walked. A walk
without a filter reaches the limit only where the neighbourhood of the query is almost
entirely deleted.

Where the document IDs of a segment have gaps, `A` is estimated from a sample of its
documents. A merge leaves gaps where it drops deleted documents, and so do documents
without the vector field.

The fast path is preserved: when a search has neither a filter nor any
deletions, the traversal runs the original loop unchanged, paying nothing for
the per-neighbour admission bookkeeping.

#### Filter-Aware IVF Search

An IVF search counts only the documents that it may return: those that match the
filter and are not deleted. While the clusters it has scanned in a segment hold
fewer of them than it asks for, it goes on to the next nearest cluster
(Issue #2092).

The fewer documents the filter allows, the more clusters that takes. In two cases
the search therefore scores the allowed documents of the segment directly, without
the clusters, which is **exact** as well:

- The filter allows no more documents in the segment than the number of candidates
  the search asks for, nor than the segment has vectors.
- Beyond the `n_probe` nearest clusters, the search has gone through four times as
  many vectors as the filter allows documents in the segment, or as many as it
  allows in the whole index, if that is fewer.

So the cost of going on depends on the number of allowed documents in the segment,
not on the size of the segment, even when all of them are far from the query.

#### Allow-Set Representation

The allow-set is a Roaring bitmap, which also counts the documents in a range of
IDs without going through them one by one. The lexical side already produced the
matching document set as such a bitmap (see the lexical
[Filter Result Cache](lexical_search.md#filter-result-cache)); it is handed to the
vector side **as-is**, so the set is materialised once for the whole query instead
of being rebuilt for each side.

### Filter with Numeric Range

```rust
use laurus::lexical::NumericRangeQuery;
use laurus::lexical::core::field::NumericType;

let request = SearchRequestBuilder::new()
    .vector_query(
        VectorSearchQuery::Payloads(vec![
            QueryPayload {
                field: "embedding".to_string(),
                payload: DataValue::Text("type systems".to_string()),
                weight: 1.0,
            },
        ])
    )
    .filter_query(Box::new(NumericRangeQuery::new(
        "year", NumericType::Integer,
        Some(2020.0), Some(2024.0), true, true
    )))
    .limit(10)
    .build();
```

## Late-Interaction Rescore

A late-interaction rescore (Issue #1345) reorders the top candidates of any
search — lexical, vector or hybrid — with ColBERT-style late interaction.
Each document keeps one vector per token in a
[multi-vector field](../schema_and_fields.md#multi-vector-fields), the query
is likewise a set of token vectors, and a document scores the sum, over the
query vectors, of each one's best match among the document's vectors
(MaxSim):

```text
score(q, d) = Σ_i max_j (q_i · d_j)
```

Matching token by token keeps the details that a single document embedding
averages away, while the first stage keeps the search fast: only the top
candidates are rescored, so the multi-vector field needs no ANN index.

```text
query ─→ first stage: lexical / vector / hybrid (as usual)
              │ top window_size candidates (default 100)
              ▼
         rescore: MaxSim against the multi-vector field
              ▼
         offset / limit → documents
```

When the multi-vector field has a token-level embedder (a
[`candle_colbert`](../../laurus-cli/schema_format.md#embedders) one, see
[CandleColbertEmbedder](../embedding.md#candlecolbertembedder)), documents
can be indexed as text and the query given as text:

```rust
use laurus::{RescoreOptions, SearchRequestBuilder};

let request = SearchRequestBuilder::new()
    .query_dsl("body:lifetimes body_vec:\"how do lifetimes work\"")
    .rescore(
        RescoreOptions::late_interaction_text("body_colbert", "how do lifetimes work")
            .window_size(100),
    )
    .limit(10)
    .build();
let results = engine.search(request).await?.results;
```

Without one, pass the query's token vectors, computed with the same model
that produced the documents' token vectors:

```rust
use laurus::RescoreOptions;
use laurus::vector::Vector;

let query_tokens: Vec<Vector> = colbert_query_vectors("how do lifetimes work");
let rescore = RescoreOptions::late_interaction("body_colbert", query_tokens);
```

Besides the Rust API, the rescore stage is available over
[gRPC](../../laurus-server/grpc_api.md#rescoreparams) and the
[HTTP gateway](../../laurus-server/http_gateway.md), in the
[MCP `search` tool](../../laurus-mcp/tools.md#rescore-example) and in
[`laurus search`](../../laurus-cli/commands.md#search), and in the
[Python](../../laurus-python/api_reference.md#lateinteractionrescore),
[Ruby](../../laurus-ruby/api_reference.md#lateinteractionrescore),
[PHP](../../laurus-php/api_reference.md#lateinteractionrescore),
[Node.js](../../laurus-nodejs/api_reference.md#late-interaction-rescore) and
[WASM](../../laurus-wasm/api_reference.md#late-interaction-rescore) bindings.

### Options

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `window_size` | `usize` | `100` | How many top first-stage candidates to rescore, `1..=10,000` |
| `rescorer` | `Rescorer` | — | `Rescorer::LateInteraction { field, query }`: the multi-vector field and the query, either token vectors (`LateInteractionQuery::Vectors`) or text (`LateInteractionQuery::Text`) |

A text query is embedded by the field's token-level embedder, as a query,
before the first stage runs; with
[`EngineBuilder::embedding_cache_capacity`](../../laurus/engine.md#query-embedding-cache)
set, a repeated query (for example the next page) is served from the cache.

The query must hold between 1 and 1,024 vectors, each of the field's
dimension and with finite values. The request fails with
`LaurusError::InvalidArgument` before any search runs when the options are
invalid, when the field is not a multi-vector field, when a text query is
blank or the field has no token-level embedder, or when the request also
sorts by a field or by a distance (a `sort_by` other than `SortField::Score`):
such a sort does not rank by score, so there is nothing to rescore.

### Ordering and Scores

1. The window — the top `window_size` first-stage candidates — is sorted by
   MaxSim, highest first. Equal scores are ordered by internal document ID,
   so the order is deterministic.
2. Window candidates without token vectors in the field follow, in their
   first-stage order.
3. Candidates beyond the window follow last, unchanged.

A rescored hit's `score` is its MaxSim; the other hits keep their
first-stage score. The two kinds of score are not comparable, which is why
the groups are ordered by position rather than by score.

The first stage fetches `max(window_size, offset + limit)` candidates, so
every page is cut from the same rescored ranking: pages fetched one by one
concatenate to the ranking a single large page returns, even when a page
reaches past the window. A larger window lets the rescore promote documents
the first stage ranked lower, at a cost linear in the window; it cannot
recover a document the first stage did not retrieve at all.

### Similarity

The similarity of a query vector and a document vector is their dot
product. In a field with `DistanceMetric::Cosine` (the default), document
vectors are L2-normalized when written and query vectors when searched, so
each pair contributes its cosine similarity and a score is at most the
number of query vectors (up to rounding in a compressed kind). With
`DistanceMetric::DotProduct` the vectors are used as given.

The field's stored vectors may also be compressed: its
[`storage` option](../indexing/vector_indexing.md#multivector-storage) can
encode them as `F16`, `Int8` or `Binary` instead of the exact `F32`
default, trading some score precision for a smaller index — `F16` carries
~2⁻¹¹ relative error per element, `Int8`'s error is bounded by its
per-vector scale (`max(abs(vector)) / 127`), and `Binary` keeps one bit
per element against a center the field learns, at a measurable cost in
nDCG@10. The query vectors are never compressed.

### Cost

Rescoring takes `window_size × query vectors × document vectors` dot
products, so a field's
[`pool_factor`](../indexing/vector_indexing.md#token-pooling) cuts it by
about that factor. On native builds the candidates are scored in parallel on
[rayon][rayon-crate]'s global thread pool; on `wasm32` they are scored one
by one. As a guide, 100 candidates of 300 vectors with 128 dimensions and a
32-vector query (about 123 million multiply-adds) took about 1.4 ms per
search on an Apple M4, and about 5.5 ms on one thread.

Vectors of 64, 96 or 128 dimensions, the widths of common ColBERT-style
models, are scored by a copy of the MaxSim loop made for that width. Other
dimensions score four document vectors per pass over a query vector, which
costs more per pair than the fixed-width copies but 31 to 36% less than
scoring one document vector at a time: on one thread of an Apple M4, a pair
retired about 54, 73 and 100 instructions at 64, 96 and 128 dimensions, and
about 114 at 100 dimensions. The scores are the same through every loop.

A `Binary` field is scored straight from its bits. For each query vector,
the search first builds one 256-entry table per byte of a row, holding the
byte's contribution to the dot product for each of its bit patterns. A
query vector and a document vector then cost `ceil(dimension / 8)` table
lookups instead of a decode and `dimension` multiply-adds. The tables take
`ceil(dimension / 8)` KiB per query vector (384 KiB for 32 vectors of 96
dimensions) and are built once per search. A query that would need more
than 4 MiB of tables decodes its `Binary` candidates instead. On the
SciFact and NFCorpus token vectors of `answerai-colbert-small-v1` (96
dimensions, Apple M4), a pair retires about 50 instructions, against about
74 for `F32` and about 224 when the rows are decoded first.

## Distance Metrics

The distance metric is configured per field in the schema (see [Vector Indexing](../indexing/vector_indexing.md)):

| Metric | Distance `d` (lower = more similar) | Similarity score (higher = more similar) |
| :--- | :--- | :--- |
| **Cosine** | 1 - cosine similarity | the cosine similarity, `0` if negative |
| **Euclidean** | L2 distance | `1 / (1 + d)` |
| **Manhattan** | L1 distance | `1 / (1 + d)` |
| **DotProduct** | Negative inner product | the inner product, `0` if negative; no upper bound |
| **Angular** | Angular distance | `1 - d / pi` |

Results with equal scores are ordered by distance, nearest first. See [Vector Scoring](../../laurus/scoring.md#vector-scoring).

## Code Example: Complete Vector Search

```rust
use std::sync::Arc;
use laurus::{Document, Engine, Schema, SearchRequestBuilder, PerFieldEmbedder};
use laurus::lexical::TextOption;
use laurus::vector::HnswOption;
use laurus::vector::search::searcher::VectorSearchQuery;
use laurus::vector::store::request::QueryPayload;
use laurus::data::DataValue;
use laurus::storage::memory::MemoryStorage;

#[tokio::main]
async fn main() -> laurus::Result<()> {
    let storage = Arc::new(MemoryStorage::new(Default::default()));

    let schema = Schema::builder()
        .add_text_field("title", TextOption::default())
        .add_hnsw_field("text_vec", HnswOption {
            dimension: 384,
            ..Default::default()
        })
        .build();

    // Set up per-field embedder
    let embedder = Arc::new(my_embedder);
    let pfe = PerFieldEmbedder::new(embedder.clone());
    pfe.add_embedder("text_vec", embedder.clone());

    let engine = Engine::builder(storage, schema)
        .embedder(Arc::new(pfe))
        .build()
        .await?;

    // Index documents (text in vector field is auto-embedded)
    engine.add_document("doc-1", Document::builder()
        .add_text("title", "Rust Programming")
        .add_text("text_vec", "Rust is a systems programming language.")
        .build()
    ).await?;
    engine.commit().await?;

    // Search by semantic similarity
    let results = engine.search(
        SearchRequestBuilder::new()
            .vector_query(
                VectorSearchQuery::Payloads(vec![
                    QueryPayload {
                        field: "text_vec".to_string(),
                        payload: DataValue::Text("systems language".to_string()),
                        weight: 1.0,
                    },
                ])
            )
            .limit(5)
            .build()
    ).await?.results;

    for r in &results {
        println!("{}: score={:.4}", r.id, r.score);
    }

    Ok(())
}
```

## Next Steps

- Combine with keyword search: [Hybrid Search](hybrid_search.md)
- Return each chunked document once: [Result Grouping](result_grouping.md)
- DSL syntax for vector queries: [Query DSL](../query_dsl.md)
