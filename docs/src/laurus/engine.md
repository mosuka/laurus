# Engine

The `Engine` is the central type in Laurus. It coordinates the lexical index, vector index, and document log behind a single async API.

## Engine Struct

```rust
pub struct Engine {
    schema: Schema,
    lexical: LexicalStore,
    vector: VectorStore,
    log: Arc<DocumentLog>,
}
```

| Field | Type | Description |
| :--- | :--- | :--- |
| `schema` | `Schema` | Field definitions and routing rules |
| `lexical` | `LexicalStore` | Inverted index for keyword search |
| `vector` | `VectorStore` | Vector index for similarity search |
| `log` | `Arc<DocumentLog>` | Write-ahead log for crash recovery and document storage |

## EngineBuilder

Use `EngineBuilder` to configure and create an Engine:

```rust
use std::sync::Arc;
use laurus::{Engine, Schema};
use laurus::lexical::TextOption;
use laurus::storage::memory::MemoryStorage;

let storage = Arc::new(MemoryStorage::new(Default::default()));
let schema = Schema::builder()
    .add_text_field("title", TextOption::default())
    .add_text_field("body", TextOption::default())
    .add_default_field("body")
    .build();

let engine = Engine::builder(storage, schema)
    .analyzer(my_analyzer)            // optional: custom text analyzer
    .embedder(my_embedder)            // optional: vector embedder
    .embedding_cache_capacity(1024)   // optional: cache query embeddings
    .build()
    .await?;
```

### Builder Methods

| Method | Parameter | Default | Description |
| :--- | :--- | :--- | :--- |
| `analyzer()` | `Arc<dyn Analyzer>` | `StandardAnalyzer` | Text analysis pipeline for lexical fields |
| `embedder()` | `Arc<dyn Embedder>` | None | Embedding model for vector fields |
| `embedding_cache_capacity()` | `usize` | None (disabled) | Enable an LRU cache of up to N query embeddings |
| `wal_sync_policy()` | `WalSyncPolicy` | `PerRecord` | WAL fsync durability (per-record vs group commit) |
| `commit_policy()` | `CommitPolicy` | `Manual` | Auto-commit cadence — e.g. `EveryDocs(n)` commits every `n` documents |
| `query_limits()` | `QueryLimits` | 1024 clauses, 30 levels, 1000 tokens, 100 collation tries | Limits on the shape of one search or suggest request (see [Query limits](#query-limits)) |
| `query_cache_limits()` | `QueryCacheLimits` | 512 MiB for terms, 128 MiB for filters | Memory budgets of the caches that searches share (see [Query cache limits](#query-cache-limits)) |
| `build()` | -- | -- | Create the Engine (async) |

### Query embedding cache

`embedding_cache_capacity(n)` enables an LRU cache for **query-time**
embeddings (document-ingestion embedding is unaffected). When a vector or
hybrid search embeds a query payload, the result is cached keyed by
`(field, embedder name, payload hash)` and reused on subsequent identical
queries — both the DSL path (e.g. `content:"cute kitten"`) and the
pre-embedded `Payloads` path share the same cache.

This avoids repeated model inference for local embedders, or network round
trips for remote ones, on repeated-query workloads (autocomplete, dashboard
refreshes, A/B evaluation). It is disabled by default; pick a capacity that
bounds memory to your working set of distinct queries.

Within a single query, all of its payloads are embedded in one
`Embedder::embed_batch` call (cache misses only, grouped per field for
`PerFieldEmbedder`), so a batch-capable embedder pays one round trip for a
multi-vector query instead of one per payload (Issue #671).

The token vectors of a late-interaction rescore's text query are cached
too, in a separate LRU of the same capacity, keyed by field, the field's
own embedder, role and query text, so their larger entries never evict
single-vector ones (Issue #1349). Adding, deleting or rebuilding a vector
field empties both, since the embedder behind a field name may have
changed.

### Query limits

`query_limits(limits)` sets `QueryLimits`, the limits on the shape of one
search or suggest request (Issue #1965). `Engine::search` and
`Engine::suggest` check them before any work starts, and refuse a request past
one with `LaurusError::InvalidArgument` naming it, such as
`the query has 1500 clauses, more than max_clause_count (1024)`. The defaults
follow Lucene and Elasticsearch, so the server, the CLI and the bindings are
bounded without being configured; the server sets them from
[`[index.query_limits]`](../laurus-server/configuration.md#indexquery_limits-section).

| Field | Default | Bounds |
| :--- | :--- | :--- |
| `max_clause_count` | 1024 | The clauses of a search together: the leaf clauses of its lexical query and its filter, counted as built (a word expanded over two default fields counts twice, a fuzzy, wildcard or prefix term once, and a span query each of its terms), and each vector clause or query vector. A DSL's vector clauses are counted before they are embedded |
| `max_nested_depth` | 30 | How deep the compound queries of the query, or of the filter, nest, as built: a Boolean query, a `ConstantScoreQuery` (`^=`), an `AdvancedQuery` with filters, and a span query over others are each a level. A query string's groups are counted before it is parsed, a `(` in a phrase or a range bound aside, with 2 more for a geo shape's own parentheses, and never more than `QueryLimits::MAX_NESTED_DEPTH_CEILING` (256), how deep the parser can safely recurse |
| `max_suggest_tokens` | 1000 | The tokens a suggest request's text analyzes to, and the words a search's spell correction checks; a suggest's analysis stops one token past the limit |
| `max_collation_tries` | 100 | The collations a search's spell correction may ask to try (`SpellCorrection::max_collation_tries`), each of which can be a search of its own. Solr and Elasticsearch set no such limit |

Every field is a `NonZeroUsize`:

```rust
use std::num::NonZeroUsize;
use laurus::{Engine, QueryLimits};

let engine = Engine::builder(storage, schema)
    .query_limits(QueryLimits {
        max_clause_count: NonZeroUsize::new(4096).unwrap(),
        ..QueryLimits::default()
    })
    .build()
    .await?;
```

A fuzzy term also takes at most 2 edits: `term~3`, or `FuzzyQuery::max_edits(3)`,
is refused, as in Lucene, Elasticsearch and Solr.

### Query cache limits

Searches keep what they read and compute, so that later searches need not do
it again. `query_cache_limits(limits)` sets `QueryCacheLimits`, how much memory
that may take (Issue #2105):

| Field | Default | Bounds |
| :--- | :--- | :--- |
| `max_cache_memory` | 512 MiB (536870912) | The posting lists and the statistics of the terms searched: the [posting cache](../concepts/search/lexical_search.md#posting-cache) and the [term-info cache](../concepts/search/lexical_search.md#term-info-cache) |
| `max_filter_cache_memory` | 128 MiB (134217728) | The documents that filters match: the [filter cache](../concepts/search/lexical_search.md#filter-result-cache) |

Both are in bytes, and each covers the whole index, however many segments it
has. No memory is reserved up front: a cache grows as searches fill it, and
drops what has not been used for the longest time once it is full. `0` turns
the caches off; searches find the same documents, but read and compute
everything each time.

```rust
use laurus::{Engine, QueryCacheLimits};

let engine = Engine::builder(storage, schema)
    .query_cache_limits(QueryCacheLimits {
        max_cache_memory: 1024 * 1024 * 1024,
        ..QueryCacheLimits::default()
    })
    .build()
    .await?;
```

The limits belong to the engine, not to the index: they stay in effect while
the engine is open, also after commits and schema changes, and are not saved.
`engine.query_cache_limits()` returns them. The server takes them from
[`[index.query_cache]`](../laurus-server/configuration.md#indexquery_cache-section),
and `laurus serve` and [`laurus repl`](../laurus-cli/commands.md#repl) from their
options.

### Build Lifecycle

When `build()` is called, the following steps occur:

```mermaid
sequenceDiagram
    participant User
    participant EngineBuilder
    participant Engine

    User->>EngineBuilder: .build().await
    EngineBuilder->>EngineBuilder: split_schema()
    Note over EngineBuilder: Separate fields into<br/>LexicalIndexConfig<br/>+ VectorIndexConfig
    EngineBuilder->>Engine: Create PrefixedStorage (lexical/, vector/, documents/)
    EngineBuilder->>Engine: Create LexicalStore
    EngineBuilder->>Engine: Create VectorStore
    EngineBuilder->>Engine: Create DocumentLog
    EngineBuilder->>Engine: Recover from WAL
    EngineBuilder-->>User: Engine ready
```

1. **Split schema** -- Lexical fields (Text, Integer, Float, etc.) go to `LexicalIndexConfig`, vector fields (HNSW, Flat, IVF) go to `VectorIndexConfig`
2. **Create prefixed storage** -- Each component gets an isolated namespace (`lexical/`, `vector/`, `documents/`)
3. **Initialize stores** -- `LexicalStore` and `VectorStore` are created with their respective configs
4. **Recover from WAL** -- Any uncommitted operations from a previous session are replayed

## Schema Splitting

The Schema contains both lexical and vector fields. At build time, `split_schema()` separates them:

```mermaid
graph LR
    S["Schema<br/>title: Text<br/>body: Text<br/>page: Integer<br/>content_vec: HNSW"]

    S --> LC["LexicalIndexConfig<br/>title: TextOption<br/>body: TextOption<br/>page: IntegerOption<br/>_id: KeywordAnalyzer"]

    S --> VC["VectorIndexConfig<br/>content_vec: HnswOption<br/>(dim=384, m=16, ef=200)"]
```

The reserved `_id` field is always added to the lexical config with `KeywordAnalyzer` for exact match lookups.

A put passes the `LexicalStore` a document's lexical fields and `_id` only, also when the schema has no lexical field, and the `VectorStore` its vector fields (Issue #1634). The `LexicalStore` indexes and stores every field it gets while it declares none, so before this, with no lexical field in the schema (a vector-only schema, or one whose last lexical field `delete_field` removed), it kept a copy of each single-vector value among its stored field values. An index written then keeps those copies. Nothing reads them, since search results take their documents from the document log, and a copy goes away once its document is replaced or deleted and the segment that holds the copy is merged.

## Per-Field Dispatch

### PerFieldAnalyzer

When a `PerFieldAnalyzer` is provided, text analysis is dispatched to field-specific analyzers:

```mermaid
graph LR
    PFA["PerFieldAnalyzer"]
    PFA -->|"title"| KA["KeywordAnalyzer"]
    PFA -->|"body"| SA["StandardAnalyzer"]
    PFA -->|"description"| JA["JapaneseAnalyzer"]
    PFA -->|"_id"| KA2["KeywordAnalyzer<br/>(always)"]
    PFA -->|other fields| DEF["Default Analyzer"]
```

### PerFieldEmbedder

Similarly, `PerFieldEmbedder` routes embedding to field-specific embedders:

```mermaid
graph LR
    PFE["PerFieldEmbedder"]
    PFE -->|"text_vec"| BERT["CandleBertEmbedder<br/>(384 dim)"]
    PFE -->|"image_vec"| CLIP["CandleClipEmbedder<br/>(512 dim)"]
    PFE -->|other fields| DEF["Default Embedder"]
```

## Engine Methods

### Document Operations

| Method | Description |
| :--- | :--- |
| `put_document(id, doc)` | Upsert -- replaces any existing document with the same ID |
| `add_document(id, doc)` | Append -- adds as a new chunk (multiple chunks can share an ID) |
| `put_documents(docs)` | Batched upsert -- applies `(id, doc)` pairs in order with one WAL fsync per batch. The documents are analyzed ahead, in parallel, on the calling thread and up to half of [rayon](https://docs.rs/rayon)'s global pool |
| `add_documents(docs)` | Batched append -- like `put_documents` but never deletes existing chunks |
| `get_documents(id)` | Retrieve all documents/chunks by external ID |
| `delete_documents(id)` | Delete all documents/chunks by external ID |
| `commit()` | Flush pending changes to storage (makes documents searchable) |
| `recover()` | Replay WAL to restore uncommitted state after crash |
| `add_field(name, field_option)` | Dynamically add a new field to the schema at runtime |
| `delete_field(name)` | Remove a field from the schema at runtime |
| `schema()` | Return the current `Schema` |

### Search

| Method | Description |
| :--- | :--- |
| `search(request)` | Execute a unified search (lexical, vector, or hybrid) |
| `search_with(request, &interrupt)` | `search` that stops at a time limit or a cancellation flag (see [Time limit and cancellation](#time-limit-and-cancellation)) |
| `search_batch(requests)` / `search_batch_with(requests, &interrupt)` | Run several searches, one after another once their embeddings are done; the `_with` form stops them all at one interrupt |
| `suggest(request)` / `suggest_with(request, &interrupt)` | Spelling suggestions from a field's terms; the `_with` form stops at an interrupt |

The `search()` method accepts a `SearchRequest` which can contain a lexical query, a vector query, or both. When both are present, results are merged using the specified `FusionAlgorithm`.

```rust
use laurus::{SearchRequestBuilder, FusionAlgorithm};
use laurus::lexical::TermQuery;
use laurus::lexical::search::searcher::LexicalSearchQuery;

// Lexical-only search
let request = SearchRequestBuilder::new()
    .lexical_query(
        LexicalSearchQuery::Obj(Box::new(TermQuery::new("body", "rust")))
    )
    .limit(10)
    .build();

// Hybrid search with RRF fusion
let request = SearchRequestBuilder::new()
    .lexical_query(lexical_query)
    .vector_query(vector_query)
    .fusion_algorithm(FusionAlgorithm::RRF { k: 60.0 })
    .limit(10)
    .build();

let results = engine.search(request).await?.results;
```

### Time limit and cancellation

`search_with`, `search_batch_with` and `suggest_with` take an `Interrupt`
beside the request (Issue #1965): a time limit, a `CancelFlag`, both, or
neither (`Interrupt::never()`, which `search`, `search_batch` and `suggest`
pass). Once the limit is reached or the flag raised, the work stops at its
next check and fails with `LaurusError::DeadlineExceeded`, naming the limit,
or `LaurusError::OperationCancelled`. The flag is checked first.

The work checks it at its start, after each embedding it awaits, while it
reads a filter's documents, walks a field's terms (a wildcard, prefix,
regexp or fuzzy expansion, or a spelling suggestion) or scans postings or
vectors (every few thousand documents or terms, every few hundred vectors), at each round of a
grouped search, at each candidate a rescore scores, before it reads the
page's documents, at each hit it highlights and at each token of a suggest.
An embedding is not stopped while it is awaited; to stop it, drop the
future. On `wasm32`, where no time passes on the clock the engine reads,
only a zero time limit is ever reached.

```rust
use std::time::Duration;
use laurus::{CancelFlag, Interrupt};

let flag = CancelFlag::new();
let interrupt = Interrupt::after(Duration::from_secs(5), "the caller's limit of 5 s")
    .cancelled_by(&flag);
let results = engine.search_with(request, &interrupt).await?.results;
// From elsewhere, to stop it: flag.raise();
```

`laurus serve` runs every search and suggest call this way, under
`server.search_timeout_ms` (see
[Server Configuration](../laurus-server/configuration.md)).

#### Partial results

A search whose request sets `allow_partial_results` returns, when its time
limit is reached, the hits it collected instead of failing (Issue #1980).
The response is marked: `partial` is `true`, and `partial_reason` names the
limit and the stage that was cut, such as `the request ran past the lexical
timeout_ms of 50 ms while scanning postings`. Where hits were cut,
`total_hits` is `AtLeast` what was counted. A raised flag still fails the
search with `OperationCancelled`.

Each stage returns a correct answer over the part it searched, or nothing:

| Stage cut | What the response holds |
| :--- | :--- |
| The start, an embedding, a filter | No hits; `total_hits`, if asked for, is `AtLeast(0)` |
| A term expansion (wildcard, prefix, regexp, fuzzy), a parallel Boolean query, several query vectors, or one over several fields, whose scores are summed | No hits from that side, as part of its work would give wrong hits or scores; a hybrid search keeps the other side's |
| The lexical scan, the vector search | The hits collected from what was reached |
| A grouped search | The groups of the last round that finished, or, when the first round was cut, those of its hits |
| A rescore | The first stage's order and scores, not rescored |
| Highlighting | The hits after the cut have no highlights; `total_hits` is unchanged |
| A spell correction | The search's hits, uncorrected when the search or its suggestions are cut, with the collations found before the cut: the one whose try was cut among them only if it found a document. No try starts after the cut |

The page's documents are read past the limit, as the page is bounded by
`offset + limit`. In `search_batch_with`, each search reads its own
`allow_partial_results` and is marked on its own; a search that does not
allow partial results and is cut still fails the batch.

### Warmup

`engine.warmup()` (Issue #677) primes the vector searcher so the **first**
vector / hybrid query does not pay one-time setup costs. Call it once after
building the engine, before serving traffic:

```rust,ignore
let engine = builder.build()?;
engine.warmup()?;   // optional: move first-query latency to startup
```

It eagerly builds and caches the vector searcher — loading the reader (file →
memory for `InMemory`; for `Mmap`, the lookup tables, while the vector rows are
read in place from the mapped file) — and, for HNSW, Flat and IVF fields in
`Mmap` mode, pre-faults what every segment reads in place into the OS page
cache:

- the rows (`Scalar8Bit`, the default, and `Float16`; the PQ codes of HNSW are
  loaded into memory);
- the f32 rerank sidecar of a field with `rerank_storage`.

The sidecar is touched before the rows. When the page cache cannot hold both,
the pages it reclaims first, the least recently used, are then the sidecar's,
which a query reads only for its rerank candidates, rather than the rows,
which every query reads. The HNSW graph and the IVF centroids are always loaded
eagerly, so only the vector data needs warming. `warmup()` is safe to call
multiple times and is a no-op for lexical-only workloads.

## SearchRequest

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `query` | `SearchQuery` | `Dsl("")` | Search query specification (Dsl, Lexical, Vector, or Hybrid) |
| `limit` | `usize` | 10 | Maximum results to return |
| `offset` | `usize` | 0 | Pagination offset |
| `fusion_algorithm` | `Option<FusionAlgorithm>` | RRF (k=60) | How to merge lexical + vector results |
| `filter_query` | `Option<Box<dyn Query>>` | None | Filter applied to both search types |
| `lexical_options` | `LexicalSearchOptions` | Default | Parameters controlling lexical search behavior |
| `vector_options` | `VectorSearchOptions` | Default | Parameters controlling vector search behavior |
| `rescore` | `Option<RescoreOptions>` | None | Second stage that reorders the top first-stage candidates ([Late-Interaction Rescore](../concepts/search/vector_search.md#late-interaction-rescore)) |
| `group_by` | `Option<GroupBy>` | None | Group the ranked hits by a field's value; when set, `limit` and `offset` count groups ([Result Grouping](../concepts/search/result_grouping.md)) |
| `distance` | `Option<DistanceFrom>` | None | Return each hit's distance, in meters, from a point, in any kind of search. `None` returns that of a `sort_by` by distance ([Sorting by Distance](../concepts/search/lexical_search.md#sorting-by-distance)) |
| `track_total_hits` | `TrackTotalHits` | `Disabled` | How many matches to count for `SearchResponse::total_hits`: `Disabled` (none), `UpTo(n)` or `Exact` (see [Total hits](#total-hits)) |
| `allow_partial_results` | `bool` | `false` | Return the hits collected when the time limit is reached, marked `partial`, instead of failing (see [Partial results](#partial-results)) |

### Total hits

`Engine::search` returns a `SearchResponse`, which holds the page of `results` and, when the request asks for one, `total_hits`: a `TotalHits` with a `value` and a `relation`, `Exact` or `AtLeast` (Issue #1472). As in Lucene and Elasticsearch, counting has a cost: until the count reaches the threshold, a search cannot skip the documents that block-max pruning would skip. So nothing is counted by default.

| `track_total_hits` | `total_hits` |
| :--- | :--- |
| `Disabled` (default) | `None` |
| `UpTo(n)` | `Exact(count)` below `n`, `AtLeast(n)` from `n` on. `n` must be at least 1; `UpTo(0)` is rejected with `InvalidArgument` |
| `Exact` | `Exact(count)`, which visits every match |

What the total counts depends on the search:

| Search | `total_hits` |
| :--- | :--- |
| Lexical | The documents that match the query (and the filter) at or above the lexical `min_score`, by the rule above |
| Vector | `AtLeast` the number of hits the search ranked: an approximate search has no set of matches to count |
| Hybrid, `Union` | `AtLeast` the larger of the lexical total's value and the number of fused candidates |
| Hybrid, `Intersection` | `AtLeast` the number of fused candidates; the lexical count is only an upper bound there |
| With `group_by` | The documents of the search the groups are formed from, not the groups. A grouped search with `limit` 0 still counts |
| A filter that matches nothing | `Exact(0)` |
| A [partial](#partial-results) response whose hits were cut | `AtLeast` what was counted, `AtLeast(0)` when no hit was collected |

```rust
use laurus::{SearchRequestBuilder, TotalHitsRelation, TrackTotalHits};

let response = engine
    .search(
        SearchRequestBuilder::new()
            .query_dsl("body:rust")
            .limit(10)
            .track_total_hits(TrackTotalHits::UpTo(10_000))
            .build(),
    )
    .await?;
if let Some(total) = response.total_hits {
    let prefix = if total.relation == TotalHitsRelation::AtLeast { "at least " } else { "" };
    println!("{prefix}{} matches, showing {}", total.value, response.results.len());
}
```

`Engine::search_batch` returns one `SearchResponse` per request.

### LexicalSearchOptions

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `field_boosts` | `HashMap<String, f32>` | Empty | Per-field score multipliers, each finite and at least `0` (`-0.0` is rejected); `0` keeps a match with a lexical score of `0` (a `CombinedFields` multi-field query still rejects `0`) |
| `min_score` | `f32` | 0.0 | Minimum score threshold; must be finite. A search rejects a negative boost, so lexical scores are never negative and a negative threshold is the same as `0.0` |
| `timeout_ms` | `Option<u64>` | None | Time limit of the lexical search in milliseconds; past it the search fails with `DeadlineExceeded`, or, when it allows partial results, returns what it collected (see [Partial results](#partial-results)). It also bounds the walk over a field's terms that expands a multi-term query |
| `parallel` | `bool` | false | Run segment search in parallel |
| `sort_by` | `SortField` | `Score` | Sort order for lexical results: by `Score`, by a `Field`'s value or by `Distance` ([Sorting by Distance](../concepts/search/lexical_search.md#sorting-by-distance)). A field that is unknown, not stored, or of points or vectors fails with `InvalidArgument`. So does any but `Score` in a search with a vector part, which is ordered by score |
| `highlight` | `Option<HighlightOptions>` | None | Fields and configuration for search-result highlighting; `None` leaves every hit's `SearchResult::highlights` empty. Set via `SearchRequestBuilder::highlight` / `.highlight_config`, see [Highlighting](./highlighting.md). Ignored by vector-only requests. |

## FusionAlgorithm

| Variant | Description |
| :--- | :--- |
| `RRF { k: f64 }` | Reciprocal Rank Fusion -- rank-based combining. Score = sum(1 / (k + rank)), `rank` starting at 1. Handles incomparable score magnitudes. `k` must be finite and at least 0. |
| `WeightedSum { lexical_weight, vector_weight }` | Weighted combination with min-max score normalization. Each weight must be in [0.0, 1.0], and at least one greater than 0. |

`Engine::search` rejects a boost, a lexical `min_score` or a fusion parameter outside these ranges with `InvalidArgument`, even when the request does not use it (Issue #1540). The weights used to be clamped into [0.0, 1.0]. It also rejects a query whose own boost, or a sub-query's, is not finite or is negative, with the request's field boosts multiplied in, whatever the data, also when a filter matches nothing (Issue #1550; see [Boost](../concepts/query_dsl.md#boost)). Likewise, it rejects a query vector, payload or DSL vector clause (`^`) whose weight is not finite or is negative, and a vector `min_score` that is not finite, whatever the data and before the query's vectors are embedded (Issue #1552; see [Weights](../concepts/search/vector_search.md#weights)). It also rejects a query vector with a `NaN` or infinite component, whatever the data, and a vector the embedder returns with one for a payload or a DSL vector clause, as soon as it is embedded (Issue #1573; see [QueryVector](../concepts/search/vector_search.md#queryvector)). And it rejects a query vector whose dimension differs from a field it is searched in: one the request gives, or the embedding of a DSL vector clause, whatever the data, and the embedding of a payload once it is embedded (Issue #1575; see [Field Routing](../concepts/search/vector_search.md#field-routing)). It also rejects a `MultiFieldQuery` whose `tie_breaker` is outside [0, 1], or `NaN`, whatever the data, and a DSL phrase slop or fuzziness too large for a 32-bit unsigned integer (Issue #1570; see [Phrase Query](../concepts/query_dsl.md#phrase-query) and [Scoring](scoring.md)).

See also: [Architecture](../architecture.md) for the high-level data flow diagrams.
