# API Reference

This page provides a quick reference of the most important types and methods in Laurus. For full details, generate the Rustdoc:

```bash
cargo doc --open
```

## Engine

The central coordinator for all indexing and search operations.

| Method | Description |
| :--- | :--- |
| `Engine::builder(storage, schema)` | Create an `EngineBuilder` |
| `engine.put_document(id, doc).await?` | Upsert a document (replace if ID exists) |
| `engine.add_document(id, doc).await?` | Add a document as a chunk (multiple chunks can share an ID) |
| `engine.put_documents(docs).await?` | Batched upsert of `(id, doc)` pairs — one WAL fsync per batch (see [Batch Ingestion](persistence.md#batch-ingestion)) |
| `engine.add_documents(docs).await?` | Batched chunk append of `(id, doc)` pairs — same durability and error semantics as `put_documents` |
| `engine.delete_documents(id).await?` | Delete all documents/chunks by external ID |
| `engine.get_documents(id).await?` | Get all documents/chunks by external ID |
| `engine.search(request).await?` | Execute a search request |
| `engine.suggest(request)?` | Suggest spelling corrections for each word of a text from a Text field's terms (see [Spelling Correction](spelling_correction.md#suggestions-for-a-text)) |
| `engine.suggest_phrase(request)?` | Suggest corrections of a whole text, scored by a language model over a field of shingles (see [Phrase Suggestions](spelling_correction.md#phrase-suggestions)) |
| `engine.commit().await?` | Flush all pending changes to storage |
| `engine.flush_wal()?` | Force the WAL durable without a full commit (see [WAL Durability Policy](persistence.md#wal-durability-policy)) |
| `engine.add_field(name, field_option).await?` | Dynamically add a new field to the schema at runtime |
| `engine.delete_field(name).await?` | Remove a field from the schema at runtime |
| `engine.schema()` | Return the current `Schema` |
| `engine.stats()?` | Get index statistics |
| `engine.query_cache_limits()` | Return the `QueryCacheLimits` the engine was built with |
| `engine.write_stop_reason()` | Why the engine stopped accepting writes after a write failed, or panicked, past its WAL append, or `None` (see [Failed Writes](persistence.md#failed-writes)) |

> **`put_document` vs `add_document`:** `put_document` performs an upsert — if a document with the same external ID already exists, it is deleted and replaced. `add_document` always appends, allowing multiple document chunks to share the same external ID. See [Schema & Fields — Indexing Documents](../concepts/schema_and_fields.md#indexing-documents) for details.
>
> **Batch forms:** `put_documents` / `add_documents` apply their `(id, doc)` pairs sequentially in input order (duplicate IDs within one `put_documents` batch dedup exactly like sequential puts — the last occurrence wins) and fail fast with `LaurusError::BatchIngest { failed_index, failed_id, applied, .. }` on the first document that cannot be applied. There is no batch rollback: applied documents stay in the WAL and NRT buffers, so retrying the batch (or its suffix) is idempotent. See [Batch Ingestion](persistence.md#batch-ingestion) for the durability details.

### EngineBuilder

| Method | Description |
| :--- | :--- |
| `EngineBuilder::new(storage, schema)` | Create a builder with storage and schema |
| `.analyzer(Arc<dyn Analyzer>)` | Set the text analyzer (default: `StandardAnalyzer`) |
| `.embedder(Arc<dyn Embedder>)` | Set the vector embedder (optional) |
| `.wal_sync_policy(policy)` | Set the WAL durability policy (default: `WalSyncPolicy::PerRecord`; see [WAL Durability Policy](persistence.md#wal-durability-policy)) |
| `.query_cache_limits(limits)` | Set how much memory the caches that searches share may take (default: `QueryCacheLimits::default()`, 512 MiB for terms and 128 MiB for filters; see [Query cache limits](engine.md#query-cache-limits)) |
| `.build().await?` | Build the `Engine` |

## Schema

Defines document structure.

| Method | Description |
| :--- | :--- |
| `Schema::builder()` | Create a `SchemaBuilder` |

### SchemaBuilder

| Method | Description |
| :--- | :--- |
| `.add_text_field(name, TextOption)` | Add a full-text field (set `TextOption::multi_valued = true` for arrays of strings; `TextOption::position_increment_gap`, default `100`, is the number of positions skipped between elements so that phrase queries do not span them) |
| `.add_integer_field(name, IntegerOption)` | Add an integer field (set `IntegerOption::multi_valued = true` for arrays) |
| `.add_float_field(name, FloatOption)` | Add a float field (set `FloatOption::multi_valued = true` for arrays) |
| `.add_boolean_field(name, BooleanOption)` | Add a boolean field (set `BooleanOption::multi_valued = true` for arrays of booleans) |
| `.add_datetime_field(name, DateTimeOption)` | Add a datetime field (set `DateTimeOption::multi_valued = true` for arrays of instants) |
| `.add_geo_field(name, GeoOption)` | Add a 2D geographic (lat/lon) field (set `GeoOption::multi_valued = true` for arrays of points) |
| `.add_geo3d_field(name, Geo3dOption)` | Add a 3D ECEF Cartesian point field (x, y, z in metres; set `Geo3dOption::multi_valued = true` for arrays of points) |
| `.add_bytes_field(name, BytesOption)` | Add a binary field (set `BytesOption::multi_valued = true` for arrays of byte strings; `Bytes` is never indexed, so this only governs the stored shape and ingestion arity) |
| `.add_hnsw_field(name, HnswOption)` | Add an HNSW vector field |
| `.add_flat_field(name, FlatOption)` | Add a Flat vector field |
| `.add_ivf_field(name, IvfOption)` | Add an IVF vector field |
| `.add_multi_vector_field(name, MultiVectorOption)` | Add a multi-vector field: per-document token vectors for late-interaction rescoring, not searchable; `.storage(MultiVectorStorage)` picks the on-disk element kind (`F32` default and exact, `F16` 2x smaller, `Int8` ~4x smaller and lossy, `Binary` 32x smaller, lossier, `Cosine` only), and `.pool_factor(u32)` keeps about `1 / pool_factor` of each document's token vectors (default 1, all) |
| `.add_default_field(name)` | Set a default search field |
| `.add_analyzer(name, AnalyzerDefinition)` | Register a custom analyzer pipeline. A name reserved for a built-in analyzer (`standard`, `keyword`, `english`, `simple`, `noop`) makes `.build()` panic and `.try_build()` return an error; a `Schema` built another way (e.g. `Schema::from_toml`) is checked with `Schema::validate_for_create` |
| `.add_embedder(name, EmbedderDefinition)` | Register an embedder definition |
| `.dynamic_field_policy(DynamicFieldPolicy)` | Set the policy for undeclared fields (`Strict` / `Dynamic` / `Ignore`) |
| `.build()` | Build the `Schema` |

A field name starting with `_` (other than `_id`), or holding `:`, is accepted by every `add_*_field` method above; it is rejected only when the schema is checked by `Schema::validate_for_create` — `.build()`/`.try_build()` here, or index creation for a schema built another way (e.g. `Schema::from_toml`). `EngineBuilder::build` also refuses a name holding `:`, in the schema or recorded by the index's segments. See [Field Naming](../laurus-cli/schema_format.md#field-naming).

## Document

A collection of named field values.

| Method | Description |
| :--- | :--- |
| `Document::builder()` | Create a `DocumentBuilder` |
| `doc.get(name)` | Get a field value by name |
| `doc.has_field(name)` | Check if a field exists |
| `doc.field_names()` | Get all field names |

### DocumentBuilder

| Method | Description |
| :--- | :--- |
| `.add_field(name, DataValue)` | Add an arbitrary `DataValue` |
| `.add_text(name, value)` | Add a text field |
| `.add_integer(name, value)` | Add a single integer field |
| `.add_float(name, value)` | Add a single float field |
| `.add_boolean(name, value)` | Add a boolean field |
| `.add_datetime(name, value)` | Add a datetime field |
| `.add_vector(name, vec)` | Add a pre-computed vector |
| `.add_geo(name, lat, lon)` | Add a 2D geographic point |
| `.add_geo_ecef(name, x, y, z)` | Add a 3D ECEF Cartesian point (metres) |
| `.add_int64_array(name, values)` | Add a multi-valued integer field |
| `.add_float64_array(name, values)` | Add a multi-valued float field |
| `.add_geo_array(name, points)` | Add a multi-valued 2D geographic field (`Vec<GeoPoint>`) |
| `.add_geo_ecef_array(name, points)` | Add a multi-valued 3D ECEF field (`Vec<GeoEcefPoint>`) |
| `.add_datetime_array(name, values)` | Add a multi-valued datetime field (`Vec<DateTime<Utc>>`) |
| `.add_bool_array(name, values)` | Add a multi-valued boolean field (`Vec<bool>`) |
| `.add_text_array(name, values)` | Add a multi-valued text field (`Vec<String>`) |
| `.add_bytes(name, data)` | Add binary data |
| `.add_bytes_array(name, values)` | Add a multi-valued binary field (`Vec<(Vec<u8>, Option<String>)>`; each element carries its own optional MIME type) |
| `.add_vector_array(name, vectors)` | Add the token vectors of a multi-vector field (`Vec<Vec<f32>>`) |
| `.build()` | Build the `Document` |

## Search

### SearchRequestBuilder

| Method | Description |
| :--- | :--- |
| `SearchRequestBuilder::new()` | Create a new builder |
| `.query_dsl(dsl)` | Set a unified DSL string (parsed at search time). A `.vector_query(..)` set with it is added to the DSL's vector part; a `.lexical_query(..)` is ignored |
| `.lexical_query(query)` | Set the lexical search query (`LexicalSearchQuery`) |
| `.vector_query(query)` | Set the vector search query (`VectorSearchQuery`) |
| `.filter_query(query)` | Set a pre-filter query |
| `.fusion_algorithm(algo)` | Set the fusion algorithm (default: RRF). Its parameters are kept as given; the search fails with `InvalidArgument` if one is out of range (see [FusionAlgorithm](#fusionalgorithm)) |
| `.limit(n)` | Maximum results (default: 10) |
| `.offset(n)` | Skip N results (default: 0) |
| `.add_field_boost(field, boost)` | Add a field-level boost for lexical search. The search fails with `InvalidArgument` if `field` is not a lexical field of the schema (or `_id`), or if `boost` is not finite or is below `0` (`-0.0` included) |
| `.lexical_min_score(f32)` | Set minimum score threshold for lexical search. The search fails with `InvalidArgument` if it is not finite |
| `.lexical_timeout_ms(u64)` | Set lexical search timeout in milliseconds |
| `.lexical_parallel(bool)` | Enable parallel lexical search |
| `.sort_by(SortField)` | Set sort order for lexical search results: `SortField::Score` (default), `SortField::Field { name, order }` or `SortField::Distance { field, center, order }` ([Sorting by Distance](../concepts/search/lexical_search.md#sorting-by-distance)). The search fails with `InvalidArgument` for a field that is unknown, not stored, or of points or vectors, and for any but `Score` when it has a vector part |
| `.distance(field, center)` | Return each hit's distance, in meters, of a `Geo` field from a `GeoPoint`, or of a `Geo3d` field from a `GeoEcefPoint`, in any kind of search |
| `.highlight(fields)` | Request highlights on these stored text fields ([Highlighting](./highlighting.md)) |
| `.highlight_config(HighlightConfig)` | Set the tag/fragment/`require_field_match` settings used for highlighting |
| `.vector_score_mode(VectorScoreMode)` | Set score combination mode for vector search |
| `.vector_min_score(f32)` | Set minimum similarity threshold for vector search. The search fails with `InvalidArgument` if it is not finite |
| `.vector_rerank_factor(usize)` | Set the Stage 2 rerank widening factor for vector search |
| `.vector_ef_search(usize)` | Override the HNSW `ef_search` candidate-list size for this search |
| `.vector_fields(Vec<FieldSelector>)` | Restrict query vectors that name no field to these fields (a query vector's own fields take precedence) |
| `.vector_overfetch(f32)` | Set the overfetch factor for per-field vector candidates (default `2.0`; `<= 1.0` disables it) |
| `.rescore(RescoreOptions)` | Reorder the top first-stage candidates with late interaction ([Late-Interaction Rescore](../concepts/search/vector_search.md#late-interaction-rescore)) |
| `.group_by(GroupBy)` | Group the ranked hits by a field's value; `limit` and `offset` then count groups ([Result Grouping](../concepts/search/result_grouping.md)) |
| `.spell_correction(SpellCorrection)` | Correct the spelling of the query string when the search finds few documents ([SpellCorrection](#spellcorrection)) |
| `.allow_partial_results(bool)` | Return the hits collected when the search's time limit cuts it, marked by `SearchResponse::partial` and `partial_reason`, instead of failing with `DeadlineExceeded` (default `false`; see [Partial results](engine.md#partial-results)) |
| `.build()` | Build the `SearchRequest` |

### LexicalSearchQuery

| Variant | Description |
| :--- | :--- |
| `LexicalSearchQuery::Dsl(String)` | Query specified as a DSL string (parsed at search time) |
| `LexicalSearchQuery::Obj(Box<dyn Query>)` | Query specified as a pre-built Query object |

Through `Engine::search`, either may read only the schema's lexical fields and `_id`; any other field, such as a typo or a vector field, fails the search with `InvalidArgument` ([#1635](https://github.com/mosuka/laurus/issues/1635)). A bare term in a `Dsl` string expands to the schema's `default_fields`. A `filter_query` is checked the same way.

### VectorSearchQuery

| Variant | Description |
| :--- | :--- |
| `VectorSearchQuery::Payloads(Vec<QueryPayload>)` | Raw payloads (text, bytes, etc.) to be embedded at search time |
| `VectorSearchQuery::Vectors(Vec<QueryVector>)` | Pre-embedded query vectors ready for nearest-neighbor search |

The `weight` of each `QueryPayload` and `QueryVector` must be finite and at least `0` (`-0.0` is rejected); the search fails with `InvalidArgument` otherwise (Issue #1552; see [Weights](../concepts/search/vector_search.md#weights)). Every component of a `QueryVector`'s `vector` must be finite, and so must every component of the vector the embedder returns for a `QueryPayload`, which is checked as soon as it is embedded; the search fails with `InvalidArgument` otherwise (Issue #1573; see [QueryVector](../concepts/search/vector_search.md#queryvector)). A `QueryVector`'s `vector`, and the vector the embedder returns for a `QueryPayload`, must also have the dimension of every field it is searched in (its `fields`, the payload's field, or the fields `VectorSearchParams::fields` pick for it); the search fails with `InvalidArgument` otherwise (Issue #1575; see [Field Routing](../concepts/search/vector_search.md#field-routing)).

### SearchResult

| Field | Type | Description |
| :--- | :--- | :--- |
| `id` | `String` | External document ID |
| `score` | `f32` | Relevance score (the late-interaction score for a rescored hit) |
| `distance` | `Option<f64>` | With `.distance()` or a sort by distance: the distance, in meters, of the document's closest point; `None` otherwise, or when the document has no point |
| `document` | `Option<Document>` | Document content (if loaded) |
| `highlights` | `HashMap<String, Vec<String>>` | Highlighted fragments per field requested via `.highlight()`; empty when not requested or nothing matched ([Highlighting](./highlighting.md)) |
| `group_key` | `Option<DataValue>` | With `.group_by()`: the value this result's group shares; `None` for an ungrouped search or a hit without a value ([Result Grouping](../concepts/search/result_grouping.md)) |
| `inner_hits` | `Vec<SearchResult>` | With `.group_by()`: the group's next best hits, in ranking order; empty for an ungrouped search |

### FusionAlgorithm

| Variant | Description |
| :--- | :--- |
| `RRF { k: f64 }` | Reciprocal Rank Fusion (default k=60.0). `k` must be finite and at least `0` |
| `WeightedSum { lexical_weight, vector_weight }` | Linear combination of min-max normalized scores. Each weight must be in `0.0..=1.0`, and at least one greater than `0` |

`Engine::search` rejects any other value with `InvalidArgument`, even when the request has no hybrid part (Issue #1540). The weights used to be clamped into `0.0..=1.0`.

### RescoreOptions

| Item | Description |
| :--- | :--- |
| `RescoreOptions::late_interaction(field, query_vectors)` | Rescore by late interaction (MaxSim) against a multi-vector field, with the query's token vectors (`Vec<Vector>`) |
| `RescoreOptions::late_interaction_text(field, text)` | Same, with query text that the field's token-level embedder embeds |
| `.window_size(n)` | How many top first-stage candidates to rescore (default `100`, at most `RescoreOptions::MAX_WINDOW_SIZE` = `10,000`) |
| `Rescorer::LateInteraction { field, query }` | The rescorer the constructors build; `query` is `LateInteractionQuery::Vectors(Vec<Vector>)` or `LateInteractionQuery::Text(String)`. Both enums are `#[non_exhaustive]` |

### GroupBy

| Item | Description |
| :--- | :--- |
| `GroupBy::new(field)` | Group by `field`: `_id`, or a single-valued, stored `Text`, `Integer`, `Float`, `Boolean` or `DateTime` field with `doc_values` ([Result Grouping](../concepts/search/result_grouping.md#grouping-fields)) |
| `.group_size(n)` | Hits kept per group, the returned result included (default `1`, at most `GroupBy::MAX_GROUP_SIZE` = `100`) |
| `GroupBy::MAX_CANDIDATES` | `10,000`: the largest candidate pool a grouped search ranks, and the largest `offset + limit` it accepts |

### SuggestRequest

The request of `engine.suggest` ([Suggestions for a Text](spelling_correction.md#suggestions-for-a-text)).

| Item | Description |
| :--- | :--- |
| `SuggestRequest::new(field, text)` | Suggest corrections for each token of `text`, analyzed with `field`'s analyzer, from `field`'s terms |
| `.num_sug(n)` | The most suggestions per token (default `5`, at least `1`) |
| `.suggest_mode(mode)` | When a token gets suggestions: `SuggestMode::WhenNotInIndex` (default), `MorePopular` or `Always` |
| `.max_edits(n)`, `.min_prefix(n)`, `.max_inspections(n)`, `.accuracy(f)`, `.threshold_frequency(f)`, `.min_query_length(n)`, `.max_query_length(n)`, `.max_query_frequency(f)`, `.comparator(c)`, `.string_distance(d)` | `DirectSpellChecker`'s settings, with its defaults ([Settings](spelling_correction.md#settings)) |
| `SuggestResponse::tokens` | One `TermSuggestions` per token: `token`, `start_offset` and `end_offset` (UTF-8 bytes in the text) and `words` (`SuggestWord`s, best first) |

### PhraseSuggestRequest

The request of `engine.suggest_phrase` ([Phrase Suggestions](spelling_correction.md#phrase-suggestions)).

| Item | Description |
| :--- | :--- |
| `PhraseSuggestRequest::new(field, text)` | Suggest corrections of the whole `text`, analyzed with `field`'s analyzer, from `field`'s terms, a field analyzed with shingles |
| `.size(n)` | The most suggestions (default `5`, `1` to `PhraseSuggestRequest::MAX_SIZE` = `100`) |
| `.gram_size(n)` | The largest n-gram scored (default: the field's shingle filter's `max_shingle_size`, else `1`) |
| `.real_word_error_likelihood(f)`, `.confidence(f)`, `.max_errors(f)` | The channel score of a kept word (default `0.95`), the share of the text's score a suggestion must exceed (default `1.0`), and the most words changed, a number from 1 or a share below (default `0.5`) |
| `.separator(s)`, `.token_limit(n)` | What joins an n-gram's words (default `" "`), and the word count from which a text gets no suggestion (default `10`, 1 to 1000) |
| `.smoothing(s)` | `Smoothing::StupidBackoff { discount }` (default, `0.4`), `Laplace { alpha }` or `LinearInterpolation { trigram_lambda, bigram_lambda, unigram_lambda }` |
| `.highlight(pre, post)` | Wrap each run of changed words in `highlighted` |
| `.readings(b)` | Also offer each word the terms of the field that read as it does, for a field that records readings ([Reading Candidates](spelling_correction.md#reading-candidates); default `false`) |
| `.num_sug(n)`, `.suggest_mode(mode)`, `.max_edits(n)`, `.min_prefix(n)`, `.max_inspections(n)`, `.accuracy(f)`, `.threshold_frequency(f)`, `.min_query_length(n)`, `.max_query_length(n)`, `.max_query_frequency(f)`, `.comparator(c)`, `.string_distance(d)` | The candidates' checker, as in `SuggestRequest`, but for `comparator`, whose default is `Score` |
| `PhraseSuggestResponse::suggestions` | The `PhraseSuggestion`s, best first: `text`, `highlighted` and `score` |

### SpellCorrection

The option of a search that corrects the spelling of its query when it finds few documents ([Spell Correction in a Search](spelling_correction.md#spell-correction-in-a-search)).

| Item | Description |
| :--- | :--- |
| `SpellCorrection::new()` | Suggestions below 10 documents, no results replaced, one collation tried, one suggestion per word, the checker's defaults |
| `.field(name)` | Where a word with no field is checked (default: the schema's first default field) |
| `.suggest_below(n)` | Ask for suggestions when the search's total is below `n` (default `10`) |
| `.replace_below(n)` | Return the first collation's results when the search's total is below `n` and a collation finds documents (default `0`, never) |
| `.max_collations(n)` | The most collations returned, each one that found documents (default `1`) |
| `.max_collation_tries(n)` | How many combinations of the suggestions are taken, best first, to find them (default `1`, at most the engine's `QueryLimits::max_collation_tries`) |
| `.break_words(b)`, `.combine_words(b)` | Also split a word into two terms, and join two adjacent words into one ([Word Breaks](spelling_correction.md#word-breaks); default `false` each) |
| `.language_model(CollationLanguageModel::new(field))` | Order the collations to try by an n-gram model over `field`, a field of shingles ([Ordering by a Language Model](spelling_correction.md#ordering-by-a-language-model); default: Solr's order). `CollationLanguageModel` has `.smoothing(s)`, `.real_word_error_likelihood(p)`, `.max_errors(m)` (default: every word), `.gram_size(n)`, `.separator(s)` and `.confidence(c)` (default: no bound, `1` with `readings`) |
| `.readings(b)` | Also suggest each word the terms of the field that read as it does; needs a language model and a field that records readings ([Reading Candidates](spelling_correction.md#reading-candidates); default `false`) |
| `.num_sug(n)`, `.suggest_mode(mode)`, `.max_edits(n)`, `.min_prefix(n)`, `.max_inspections(n)`, `.accuracy(f)`, `.threshold_frequency(f)`, `.min_query_length(n)`, `.max_query_length(n)`, `.max_query_frequency(f)`, `.comparator(c)`, `.string_distance(d)` | As in `SuggestRequest`, but for `num_sug`, whose default is `1` |
| `SearchResponse::spell_correction` | A `SpellCorrectionResult` when the request asked for a correction: `suggestions` (`TermSuggestions` per word, with byte offsets in the query string), `collations` (a `Collation` for each collation found, best first: its `query`, `total_hits` and `corrections`, each a `Correction` of a word) and `replaced` |

## Query Types (Lexical)

| Query | Description | Example |
| :--- | :--- | :--- |
| `TermQuery::new(field, term)` | Exact term match | `TermQuery::new("body", "rust")` |
| `PhraseQuery::new(field, terms)` | Exact phrase | `PhraseQuery::new("body", vec!["machine".into(), "learning".into()])` |
| `BooleanQueryBuilder::new()` | Boolean combination | `.must(q1).should(q2).must_not(q3).build()` |
| `ConstantScoreQuery::new(query)` | The matches of `query`, each scoring the boost (1.0 by default); DSL `clause^=score` | `ConstantScoreQuery::new(q).with_boost(2.0)` |
| `FuzzyQuery::new(field, term)` | Fuzzy match (default max_edits=2, scores the 50 closest terms) | `FuzzyQuery::new("body", "programing").max_edits(1)` |
| `WildcardQuery::new(field, pattern)` | Wildcard | `WildcardQuery::new("file", "*.pdf")` |
| `NumericRangeQuery::new(...)` | Numeric range | See [Lexical Search](../concepts/search.md) |
| `DateTimeRangeQuery::between(field, start, end)` | DateTime range (`new(...)` takes `Option<DateTime<Utc>>` bounds; `from_literals(...)?` takes DSL literals) | See [Lexical Search](../concepts/search.md) |
| `GeoDistanceQuery::within_radius(...)` | 2D geo radius | See [Lexical Search](../concepts/search.md) |
| `GeoBoundingBoxQuery::within_bounding_box(...)` | 2D geo bounding box | See [Lexical Search](../concepts/search.md) |
| `GeoPolygonQuery::within_polygon(...)` | 2D geo polygon with holes | See [Lexical Search](../concepts/search.md) |
| `GeoPolylineQuery::within_distance(...)` | 2D geo within a distance of a polyline | See [Lexical Search](../concepts/search.md) |
| `Geo3dDistanceQuery::new(field, center, distance_m)` | 3D ECEF sphere | See [3D Geographic Search](../concepts/geo3d.md) |
| `Geo3dBoundingBoxQuery::new(field, min, max)?` | 3D ECEF axis-aligned box (an error if `min` is above `max` on an axis) | See [3D Geographic Search](../concepts/geo3d.md) |
| `GeoNearestQuery::new(field, center, k)` | 2D geo k-NN | See [GeoNearestQuery](../concepts/search/lexical_search.md#geonearestquery) |
| `Geo3dNearestQuery::new(field, center, k)` | 3D ECEF k-NN | See [3D Geographic Search](../concepts/geo3d.md) |
| `Geo3dPolylineQuery::new(...)` | 3D ECEF within a distance of a polyline | See [3D Geographic Search](../concepts/geo3d.md) |
| `Geo3dPolygonQuery::new(field, polygon)` | 3D ECEF points whose direction from the Earth's centre is inside a polygon with holes (`Geo3dPolygon::new(exterior, holes)?`) | See [3D Geographic Search](../concepts/geo3d.md) |
| `SpanNearQuery::new(...)` | Proximity | See [Lexical Search](../concepts/search.md) |
| `PrefixQuery::new(field, prefix)` | Prefix match | `PrefixQuery::new("body", "pro")` |
| `RegexpQuery::new(field, pattern)?` | Regex match | `RegexpQuery::new("body", "^pro.*ing$")?` |

## Query Parsers

| Parser | Description |
| :--- | :--- |
| `LexicalQueryParser::new(analyzer)` | Parse lexical DSL queries |
| `VectorQueryParser::new(embedder)` | Parse vector DSL queries |
| `UnifiedQueryParser::new(lexical, vector, vector_fields)` | Parse hybrid DSL queries that mix lexical and vector clauses; `vector_fields` is the set of the schema's vector field names |
| `engine.unified_query_parser()?` | A `UnifiedQueryParser` for the engine's schema: its vector fields, its multi-vector fields, and all its field names, so that an unknown field is an error |

## Analyzers

| Type | Description |
| :--- | :--- |
| `StandardAnalyzer` | RegexTokenizer + lowercase + stop words |
| `SimpleAnalyzer` | Tokenization only (no filtering) |
| `EnglishAnalyzer` | RegexTokenizer + lowercase + English stop words |
| `JapaneseAnalyzer` | Japanese morphological analysis |
| `KeywordAnalyzer` | No tokenization (exact match) |
| `PipelineAnalyzer` | Custom tokenizer + filter chain |
| `PerFieldAnalyzer` | Per-field analyzer dispatch |

## Embedders

| Type | Feature Flag | Description |
| :--- | :--- | :--- |
| `CandleBertEmbedder` | `embeddings-candle` | Local BERT model |
| `OpenAIEmbedder` | `embeddings-openai` | OpenAI API |
| `CandleClipEmbedder` | `embeddings-multimodal` | Local CLIP model |
| `CandleColbertEmbedder` | `embeddings-candle` | Local ColBERT model producing token vectors for multi-vector fields (`with_options(model, CandleColbertOptions)` pins a revision and lengths) |
| `PrecomputedEmbedder` | *(default)* | Pre-computed vectors |
| `PerFieldEmbedder` | *(default)* | Per-field embedder dispatch |

A token-level embedder also implements `TokenEmbedder` (`embed_tokens(inputs, EmbedRole)`, `token_dimension()`) and returns it from `Embedder::as_token_embedder()`; see [Token-Level Embedders](../concepts/embedding.md#token-level-embedders).

## Storage

| Type | Description |
| :--- | :--- |
| `MemoryStorage` | In-memory (non-durable) |
| `FileStorage` | File-system based (supports `use_mmap` for memory-mapped I/O) |
| `StorageFactory::create(config)` | Create from config |

## DataValue

| Variant | Rust Type |
| :--- | :--- |
| `DataValue::Null` | — |
| `DataValue::Bool(bool)` | `bool` |
| `DataValue::Int64(i64)` | `i64` |
| `DataValue::Float64(f64)` | `f64` |
| `DataValue::Text(String)` | `String` |
| `DataValue::Bytes(Vec<u8>, Option<String>)` | `(data, mime_type)` |
| `DataValue::Vector(Vec<f32>)` | Pre-computed vector |
| `DataValue::DateTime(DateTime<Utc>)` | `chrono::DateTime<Utc>` |
| `DataValue::Geo(GeoPoint)` | `(latitude, longitude)` (WGS84) |
| `DataValue::GeoEcef(GeoEcefPoint)` | `(x, y, z)` ECEF Cartesian (metres) |
| `DataValue::Int64Array(Vec<i64>)` | Multi-valued integers (requires `multi_valued` field option) |
| `DataValue::Float64Array(Vec<f64>)` | Multi-valued floats (requires `multi_valued` field option) |
| `DataValue::GeoArray(Vec<GeoPoint>)` | Multi-valued 2D geographic points (requires `multi_valued` field option) |
| `DataValue::GeoEcefArray(Vec<GeoEcefPoint>)` | Multi-valued 3D ECEF points (requires `multi_valued` field option) |
| `DataValue::DateTimeArray(Vec<DateTime<Utc>>)` | Multi-valued instants (requires `multi_valued` field option) |
| `DataValue::BoolArray(Vec<bool>)` | Multi-valued booleans (requires `multi_valued` field option) |
| `DataValue::TextArray(Vec<String>)` | Multi-valued strings (requires `multi_valued` field option) |
| `DataValue::BytesArray(Vec<(Vec<u8>, Option<String>)>)` | Multi-valued binary content, each element carrying its own optional MIME type (requires `multi_valued` field option; never indexed) |
| `DataValue::VectorArray(Vec<Vec<f32>>)` | Token vectors of a multi-vector field (1 to 8,192 vectors of the field's dimension; not stored in the document store) |
