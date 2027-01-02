# Hybrid Search

Hybrid search combines **lexical search** (keyword matching) with **vector search** (semantic similarity) to deliver results that are both precise and semantically relevant. This is Laurus's most powerful search mode.

## Why Hybrid Search?

| Search Type | Strengths | Weaknesses |
| :--- | :--- | :--- |
| **Lexical only** | Exact keyword matching, handles rare terms well | Misses synonyms and paraphrases |
| **Vector only** | Understands meaning, handles synonyms | May miss exact keywords, less precise |
| **Hybrid** | Best of both worlds | Slightly more complex to configure |

## How It Works

```mermaid
sequenceDiagram
    participant User
    participant Engine
    participant Lexical as LexicalStore
    participant Vector as VectorStore
    participant Fusion

    User->>Engine: SearchRequest\n(lexical + vector)

    par Execute in parallel
        Engine->>Lexical: BM25 keyword search
        Lexical-->>Engine: Ranked hits (by relevance)
    and
        Engine->>Vector: ANN similarity search
        Vector-->>Engine: Ranked hits (by distance)
    end

    Engine->>Fusion: Merge two result sets
    Note over Fusion: RRF or WeightedSum
    Fusion-->>Engine: Unified ranked list
    Engine-->>User: Vec of SearchResult
```

The lexical and vector searches are independent, so the engine runs them
concurrently rather than one after the other. Any query embedding is computed
first (the vector search depends on it), then both searches execute in parallel.
As a result the hybrid latency is bounded by the *slower* of the two searches
(`max(lexical, vector)`) instead of their sum, which matters most when both
sides do substantial work. Fusion is order-independent, so concurrent execution
returns exactly the same ranked list as a sequential run.

## Basic Usage

### Builder API

```rust
use laurus::{SearchRequestBuilder, FusionAlgorithm};
use laurus::lexical::TermQuery;
use laurus::lexical::search::searcher::LexicalSearchQuery;
use laurus::vector::search::searcher::VectorSearchQuery;
use laurus::vector::store::request::QueryPayload;
use laurus::data::DataValue;

let request = SearchRequestBuilder::new()
    // Lexical component
    .lexical_query(
        LexicalSearchQuery::Obj(
            Box::new(TermQuery::new("body", "rust"))
        )
    )
    // Vector component
    .vector_query(
        VectorSearchQuery::Payloads(vec![
            QueryPayload {
                field: "text_vec".to_string(),
                payload: DataValue::Text("systems programming".to_string()),
                weight: 1.0,
            },
        ])
    )
    // Fusion algorithm
    .fusion_algorithm(FusionAlgorithm::RRF { k: 60.0 })
    .limit(10)
    .build();

let results = engine.search(request).await?.results;
```

### Query DSL

Mix lexical and vector clauses in a single query string:

```rust
// The engine builds the parser for its schema.
let unified = engine.unified_query_parser()?;

// Lexical + vector in one query
let request = unified.parse(r#"body:rust text_vec:"systems programming""#).await?;
let results = engine.search(request).await?.results;
```

The parser uses the schema to identify vector clauses by field type. Fields defined as vector fields (e.g., HNSW) are parsed as vector queries; everything else is parsed as lexical.

## Fusion Algorithms

When both lexical and vector results exist, they must be merged into a single ranked list. Laurus supports two fusion algorithms:

### RRF (Reciprocal Rank Fusion)

The default algorithm. Combines results based on their rank positions rather than raw scores.

```text
score(doc) = sum( 1 / (k + rank_i) )
```

Where `rank_i` is the position of the document in each result list, starting at 1, and `k` is a smoothing parameter (default 60). `k` must be finite and at least 0; the search rejects any other value with `InvalidArgument` (Issue #1540).

```rust
use laurus::FusionAlgorithm;

let fusion = FusionAlgorithm::RRF { k: 60.0 };
```

**Advantages:**

- Robust to different score distributions between lexical and vector results
- No need to tune weights
- Works well out of the box

### WeightedSum

Linearly combines normalized lexical and vector scores:

```text
score(doc) = lexical_weight * lexical_score + vector_weight * vector_score
```

```rust
use laurus::FusionAlgorithm;

let fusion = FusionAlgorithm::WeightedSum {
    lexical_weight: 0.3,
    vector_weight: 0.7,
};
```

Each score is min-max normalized within its own result list first. Each weight must be in `[0.0, 1.0]`, and at least one greater than 0; the search rejects any other weights with `InvalidArgument` instead of clamping them (Issue #1540).

**When to use:**

- When you want explicit control over the balance between lexical and vector relevance
- When you know one signal is more important than the other

## SearchRequest Fields

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `query` | `SearchQuery` | `Dsl("")` | Search query (Dsl, Lexical, Vector, or Hybrid) |
| `limit` | `usize` | 10 | Maximum number of results to return |
| `offset` | `usize` | 0 | Number of results to skip (for pagination) |
| `fusion_algorithm` | `Option<FusionAlgorithm>` | `None` (uses `RRF { k: 60.0 }` when both results exist) | How to merge lexical and vector results |
| `filter_query` | `Option<Box<dyn Query>>` | None | Pre-filter using a lexical query (restricts both lexical and vector results) |
| `lexical_options` | `LexicalSearchOptions` | Default | Parameters controlling lexical search behavior (field boosts, min score, timeout, etc.). Hybrid results are ordered by score, so a `sort_by` other than `Score` fails with `InvalidArgument` |
| `vector_options` | `VectorSearchOptions` | Default | Parameters controlling vector search behavior (score mode, min score) |
| `rescore` | `Option<RescoreOptions>` | None | Reorder the top fused candidates with late interaction (see [Rescoring the Fused Results](#rescoring-the-fused-results)) |
| `distance` | `Option<DistanceFrom>` | None | Return each result's distance from a point ([Sorting by Distance](lexical_search.md#sorting-by-distance)) |

## SearchResult

Each result contains:

| Field | Type | Description |
| :--- | :--- | :--- |
| `id` | `String` | External document ID |
| `score` | `f32` | Fused relevance score, or the late-interaction score of a rescored hit |
| `distance` | `Option<f64>` | Distance in meters, if requested via `distance` |
| `document` | `Option<Document>` | Full document content (if loaded) |
| `highlights` | `HashMap<String, Vec<String>>` | Highlighted fragments, if requested via `lexical_options.highlight` |

Highlighting in hybrid search is driven by the request's lexical query, so a hit that came only from the vector side has an empty `highlights` map. See [Highlighting](../../laurus/highlighting.md).

## Filtered Hybrid Search

Apply a filter to restrict both lexical and vector results:

```rust
let request = SearchRequestBuilder::new()
    .lexical_query(
        LexicalSearchQuery::Obj(Box::new(TermQuery::new("body", "rust")))
    )
    .vector_query(
        VectorSearchQuery::Payloads(vec![
            QueryPayload {
                field: "text_vec".to_string(),
                payload: DataValue::Text("systems programming".to_string()),
                weight: 1.0,
            },
        ])
    )
    // Only search within "tutorial" category
    .filter_query(Box::new(TermQuery::new("category", "tutorial")))
    .fusion_algorithm(FusionAlgorithm::RRF { k: 60.0 })
    .limit(10)
    .build();
```

### How Filtering Works

1. The filter query runs on the lexical index to produce a set of allowed document IDs
2. For lexical search: the filter is combined with the user query as a boolean AND
3. For vector search: the allowed IDs are passed to restrict the ANN search

## Pagination

Use `offset` and `limit` for pagination:

```rust
// Page 1: results 0-9
let page1 = SearchRequestBuilder::new()
    .lexical_query(/* ... */)
    .vector_query(/* ... */)
    .offset(0)
    .limit(10)
    .build();

// Page 2: results 10-19
let page2 = SearchRequestBuilder::new()
    .lexical_query(/* ... */)
    .vector_query(/* ... */)
    .offset(10)
    .limit(10)
    .build();
```

## Rescoring the Fused Results

Hybrid search makes a good first stage for a late-interaction rescore: fusion
gathers candidates that match either the keywords or the meaning, and the
rescore then reorders the top `window_size` of them by token-level MaxSim
against a multi-vector field:

```rust
use laurus::RescoreOptions;

let request = SearchRequestBuilder::new()
    .lexical_query(/* ... */)
    .vector_query(/* ... */)
    .fusion_algorithm(FusionAlgorithm::RRF { k: 60.0 })
    .rescore(RescoreOptions::late_interaction("body_colbert", query_tokens))
    .limit(10)
    .build();
```

The rescore runs after fusion and before `offset` / `limit`, so pagination
works the same with or without it. See
[Late-Interaction Rescore](vector_search.md#late-interaction-rescore) for the
options, the ordering rules and the cost.

## Complete Example

```rust
use std::sync::Arc;
use laurus::{
    Document, Engine, Schema, SearchRequestBuilder,
    FusionAlgorithm, PerFieldEmbedder,
};
use laurus::lexical::{TextOption, TermQuery};
use laurus::lexical::core::field::IntegerOption;
use laurus::lexical::search::searcher::LexicalSearchQuery;
use laurus::vector::HnswOption;
use laurus::vector::search::searcher::VectorSearchQuery;
use laurus::vector::store::request::QueryPayload;
use laurus::data::DataValue;
use laurus::storage::memory::MemoryStorage;

#[tokio::main]
async fn main() -> laurus::Result<()> {
    let storage = Arc::new(MemoryStorage::new(Default::default()));

    // Schema with both lexical and vector fields
    let schema = Schema::builder()
        .add_text_field("title", TextOption::default())
        .add_text_field("body", TextOption::default())
        .add_text_field("category", TextOption::default())
        .add_integer_field("year", IntegerOption::default())
        .add_hnsw_field("body_vec", HnswOption {
            dimension: 384,
            ..Default::default()
        })
        .build();

    // Configure analyzer and embedder (see Text Analysis and Embeddings docs)
    // let analyzer = Arc::new(StandardAnalyzer::new()?);
    // let embedder = Arc::new(CandleBertEmbedder::new("sentence-transformers/all-MiniLM-L6-v2")?);
    let engine = Engine::builder(storage, schema)
        // .analyzer(analyzer)
        // .embedder(embedder)
        .build()
        .await?;

    // Index documents with both text and vector fields
    engine.add_document("doc-1", Document::builder()
        .add_text("title", "Rust Programming Guide")
        .add_text("body", "Rust is a systems programming language.")
        .add_text("category", "programming")
        .add_integer("year", 2024)
        .add_text("body_vec", "Rust is a systems programming language.")
        .build()
    ).await?;
    engine.commit().await?;

    // Hybrid search: keyword "rust" + semantic "systems language"
    let results = engine.search(
        SearchRequestBuilder::new()
            .lexical_query(
                LexicalSearchQuery::Obj(Box::new(TermQuery::new("body", "rust")))
            )
            .vector_query(
                VectorSearchQuery::Payloads(vec![
                    QueryPayload {
                        field: "body_vec".to_string(),
                        payload: DataValue::Text("systems language".to_string()),
                        weight: 1.0,
                    },
                ])
            )
            .fusion_algorithm(FusionAlgorithm::RRF { k: 60.0 })
            .limit(10)
            .build()
    ).await?.results;

    for r in &results {
        println!("{}: score={:.4}", r.id, r.score);
    }

    Ok(())
}
```

## Next Steps

- Full query syntax reference: [Query DSL](../query_dsl.md)
- Return each chunked document once: [Result Grouping](result_grouping.md)
- Understand ID resolution: [ID Management](../../laurus/id_management.md)
- Data durability: [Persistence & WAL](../../laurus/persistence.md)
