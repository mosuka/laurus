# Scoring & Ranking

Laurus uses BM25 for lexical search, distance-based similarity for vector search, and a configurable fusion algorithm to combine the two for hybrid search. This page describes each scoring path and how to influence it from the public API.

## Lexical Scoring

### BM25 (Default)

BM25 is the lexical scoring function. It balances term frequency with document length normalization:

```text
score = IDF * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (doc_len / avg_doc_len)))
```

Where:

- **tf** — term frequency in the document.
- **IDF** — inverse document frequency (rarity of the term across all documents).
- **k1** — term-frequency saturation parameter. Laurus uses **1.2**.
- **b** — document-length normalization factor. Laurus uses **0.75**.
- **doc_len / avg_doc_len** — ratio of document length to average document length. `doc_len` counts field **positions**, not tokens: a synonym the analyzer stacks on another token (`position_increment = 0`) shares its position and does not add to the length, matching Lucene's `discountOverlaps`.

The `(k1, b)` parameters are fixed at the implementation defaults today. The values match Lucene / Elasticsearch defaults, so BM25 scores from Laurus are directly comparable to those engines for tuning intuition.

A quoted or bare value whose analyzer stacks several alternatives at one position (synonyms) is scored as one blended term rather than as a sum of independent term scores, so a document is not rewarded for holding every alternative — see [Searching with synonyms](../concepts/analysis.md#searching-with-synonyms). Each alternative weighs its occurrences by its token boost relative to the largest at the position, as in Lucene's `SynonymQuery` (Issue #1704, [Synonym Expansion](../concepts/analysis.md#synonym-expansion)).

A wildcard, prefix or regexp query is not scored with BM25: every match receives the query's boost. A fuzzy query scores its closest terms, and a closer term higher. See [Matches and scores of wildcard, prefix and regexp queries](../concepts/search/lexical_search.md#matches-and-scores-of-wildcard-prefix-and-regexp-queries) and [FuzzyQuery](../concepts/search/lexical_search.md#fuzzyquery).

A `BooleanQuery` without a `Must` or `Should` clause (filters or negations alone) scores every match 0, whatever its boost (Issue #1744; see [BooleanQuery](../concepts/search/lexical_search.md#booleanquery)).

A `ConstantScoreQuery`, or a DSL clause followed by `^=` (`title:rust^=2`), scores every match of the query it wraps its boost, instead of the query's own score (Issue #580). A field boost does not change it. `+clause^=0` requires a clause without adding to the score, as a `Filter` clause does. See [ConstantScoreQuery](../concepts/search/lexical_search.md#constantscorequery) and [Constant Score](../concepts/query_dsl.md#constant-score).

### Field Boosts

Per-field score multipliers are configured on the search request, not in a separate scoring struct:

```rust
use laurus::SearchRequestBuilder;

let request = SearchRequestBuilder::new()
    .query_dsl("rust programming")
    .add_field_boost("title", 2.0) // title matches score 2x
    .add_field_boost("body", 1.0)  // body matches score 1x (the default)
    .limit(10)
    .build();
```

The boost is multiplied into the BM25 score contribution of matches in that field. A boost of `1.0` is a no-op; boosts apply only to fields named in the query (or in the schema's default-search fields). The exception is a `CombinedFields` [multi-field query](#multi-field-queries), where a boost is a BM25F weight inside the score instead.

A boost must be finite and at least `0` (`-0.0` is rejected, as in Lucene); `Engine::search` rejects any other boost with `InvalidArgument` (Issue #1540). The same holds for the boost of a query itself, set with the DSL `^` or `with_boost`, which a search checks whatever the data, also when a filter matches nothing (Issue #1550; see [Boost](../concepts/query_dsl.md#boost)). A negative boost used to make the score negative, so the hit disappeared. A boost of `0` keeps the match with a lexical score of `0`, except in a `CombinedFields` multi-field query, which still rejects a boost of `0`. In a hybrid search such a hit still takes part in [fusion](#hybrid-search-fusion): RRF ranks it, and `WeightedSum` normalizes a list whose scores are all equal to `1.0`.

Over gRPC and HTTP, the same setting is exposed as `SearchRequest.field_boosts` (`map<string, float>`). See [gRPC API → SearchRequest](../laurus-server/grpc_api.md#searchrequest-fields).

### Multi-field Queries

`MultiFieldQuery` searches one term, unanalyzed like a `TermQuery`, across several fields, each with its own boost. Its `MultiFieldQueryType` decides how the fields combine:

| Type | Matches | Score |
| :--- | :--- | :--- |
| `BestFields` (default) | Any field | The best field's BM25 score plus `tie_breaker` × the other matching fields' scores (Elasticsearch `best_fields`) |
| `MostFields` | Every field | The sum of the fields' BM25 scores (Elasticsearch `most_fields`) |
| `CombinedFields` | Any field | BM25F: the fields are scored as one concatenated field (Elasticsearch `combined_fields`, Lucene `CombinedFieldQuery`) |

`tie_breaker` (default 0) must be between 0 and 1: 0 keeps only the best field's score, and 1 sums every matching field's. A search rejects a query whose `tie_breaker` is outside that range, or `NaN`, with `InvalidArgument`, whatever its type (Issue #1570).

`BestFields` and `MostFields` score each field with that field's own statistics. A term that is rare in one field gets a high IDF there, so the same text scores differently depending on which field it lands in. `CombinedFields` blends the statistics and scores each document once, with BM25 over:

```text
tf          = Σ w_f · tf_f                     (the document's term frequency in each field)
doc_len     = Σ w_f · len_f                    (every field, whether the term occurs in it or not)
avg_doc_len = Σ w_f · avg_len_f · doc_count_f / max(doc_count_f)
df          = max(df_f)                        (for the IDF)
```

Here `w_f` is the field's boost. It acts as a weight inside BM25F: `2.0` counts the field as if its text were indexed twice, rather than multiplying the field's score. Every boost must be finite and greater than `0.0`; any other value makes the search return `InvalidArgument`. Boosts below `1.0` are accepted, although Lucene and Elasticsearch reject them.

As with `TermQuery`, the document frequency covers the whole index, while on a multi-segment index the average length is each segment's own. A query holding a `GeoNearestQuery` or a `Geo3dNearestQuery` is searched over the whole index, so it uses the whole index's average length.

```rust
use laurus::lexical::query::advanced_query::{MultiFieldQuery, MultiFieldQueryType};

let query = MultiFieldQuery::new("smith".to_string())
    .add_field("first_name".to_string(), 1.0)
    .add_field("last_name".to_string(), 1.0)
    .query_type(MultiFieldQueryType::CombinedFields);
```

## Vector Scoring

Vector search ranks results by distance-based similarity. The distance metric is configured per field on the vector index (HNSW / Flat / IVF):

| Metric | Distance `d` | Score | Score range | Best for |
| :--- | :--- | :--- | :--- | :--- |
| `Cosine` | 1 − cosine similarity (default) | the cosine similarity, `0` if negative | 0 to 1 | Normalised text embeddings |
| `Euclidean` | L2 distance | `1 / (1 + d)` | 0 to 1 | Spatial / pre-normalised data |
| `Manhattan` | L1 distance | `1 / (1 + d)` | 0 to 1 | Sparse feature vectors |
| `DotProduct` | Negated dot product | the dot product, `0` if negative | 0 and above | Embeddings trained for the inner product, normalised or not |
| `Angular` | Angular distance in radians | `1 − d / π` | 0 to 1 | Directional similarity |

Distances are converted to similarity scores so that "higher is better" holds across both lexical and vector results, which is what the fusion algorithms below assume. The vector `min_score` is compared with this score: `0.5` keeps the documents within a distance of 1 on a `Euclidean` field, and those with a dot product of at least 0.5 on a `DotProduct` field.

Different distances can have the same score: all negative cosines and dot products score `0`. Results with equal scores are ordered by distance, nearest first, and then by document id, so the nearest documents come back whatever the scale of the vectors (Issue #2081). With several query vectors, this is the distance to the nearest of them.

Scores of different metrics are on different scales, and so are their distances. A search over fields with different metrics needs weights that make up for it, and among documents with equal scores, those of different metrics are in a fixed order that does not say which is nearer. A query vector that names no field compares the scores of all its fields without their `base_weight`, so a `DotProduct` field with large products goes before the others: name the fields to weight them.

## Hybrid Search Fusion

When a search request contains both lexical and vector clauses, the two result lists need to be merged. Laurus exposes two fusion algorithms via [`FusionAlgorithm`](api_reference.md#fusionalgorithm).

### RRF (Reciprocal Rank Fusion)

RRF avoids score normalisation entirely by combining **ranks** instead of raw scores:

```text
rrf_score(doc) = Σ 1 / (k + rank_i(doc))
```

The sum runs over each result list the document appears in, with `rank_i` starting at 1. The `k` parameter (default **60.0**) smooths the distribution — higher `k` flattens the contribution of top-ranked results. `k` must be finite and at least `0`, so that every term is in `(0, 1]`; `Engine::search` rejects any other `k` with `InvalidArgument` (Issue #1540).

```rust
use laurus::{FusionAlgorithm, SearchRequestBuilder};

let request = SearchRequestBuilder::new()
    .query_dsl("title:rust text_vec:\"systems programming\"")
    .fusion_algorithm(FusionAlgorithm::RRF { k: 60.0 })
    .build();
```

### WeightedSum

`WeightedSum` first min-max normalises each list of scores independently, then takes a weighted linear combination:

```text
norm(score)  = (score - min) / (max - min)
final(doc)   = lexical_weight * norm(lexical_score(doc))
             + vector_weight  * norm(vector_score(doc))
```

```rust
use laurus::{FusionAlgorithm, SearchRequestBuilder};

let request = SearchRequestBuilder::new()
    .query_dsl("title:rust text_vec:\"systems programming\"")
    .fusion_algorithm(FusionAlgorithm::WeightedSum {
        lexical_weight: 0.6,
        vector_weight: 0.4,
    })
    .build();
```

A list whose scores are all equal normalizes to `1.0`. Documents with equal final scores are ordered by their rank in the vector results, those without one last, and then by document id. The weighted scores are added as they are, not divided by the sum of the weights. Each weight must be in `[0.0, 1.0]`, and at least one greater than `0`; `Engine::search` rejects any other weights with `InvalidArgument` (Issue #1540). They used to be clamped into `[0.0, 1.0]`. Only the ratio of the weights changes the ranking, so the range can express every ratio. Use RRF when you do not have a calibrated reason to pick specific weights — it is parameter-light and robust to scale differences between lists.

## See Also

- [API Reference → `FusionAlgorithm`](api_reference.md#fusionalgorithm) — variant signatures
- [Hybrid Search](../concepts/search/hybrid_search.md) — when to pick which fusion algorithm
- [Vector Search](../concepts/search/vector_search.md) — distance metric trade-offs
