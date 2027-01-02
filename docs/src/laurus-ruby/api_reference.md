# API Reference

## Keyword arguments

A keyword argument shown below with a `nil` default (such as `highlight: nil` or `quantizer: nil`) also takes an explicit `nil`, which is the same as leaving it out (Issue #1616). One shown with another default is not: a number or string one (such as `limit: 10` or `distance: "cosine"`) raises `TypeError` for `nil`, and a boolean one (such as `stored: true`) takes `nil` as `false`, as Ruby does.

## Index

The primary entry point. Wraps the Laurus search engine.

```ruby
Laurus::Index.new(path: nil, schema: nil, wal_sync_policy: nil, commit_policy: nil, query_cache_limits: nil)
```

### Constructor

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `path:` | `String \| nil` | `nil` | Directory path for persistent storage. `nil` creates an in-memory index. When given, the directory follows the `<path>/schema.toml` + `<path>/store/` layout `laurus-cli create index`/`--index-dir` uses, so an index built here can also be opened by the CLI (and vice versa). See below. |
| `schema:` | `Schema \| nil` | `nil` | Schema definition. Only meaningful when *creating* a new file-backed index (or an in-memory one); must be omitted when reopening an existing file-backed index -- the persisted schema is loaded instead. An empty schema is used when omitted for a new index. |
| `wal_sync_policy:` | `WalSyncPolicy \| nil` | `nil` | Write-ahead log (WAL) durability policy. `nil` keeps the default per-record fsync. See [WAL sync policy & durability](#wal-sync-policy--durability). |
| `commit_policy:` | `CommitPolicy \| nil` | `nil` | Auto-commit policy. `nil` keeps the default manual mode (the caller drives every `commit`). See [Commit policy & auto-commit](#commit-policy--auto-commit). |
| `query_cache_limits:` | `QueryCacheLimits \| nil` | `nil` | Limits of the memory that the query caches take. `nil` keeps the defaults. See [Query cache limits](#query-cache-limits). |

**Creating vs. reopening a file-backed index** (`path:` given): if `<path>/schema.toml` does not yet exist, this call **creates** a new index and persists `schema:` (or an empty schema, if omitted) to it. If `<path>/schema.toml` already exists, this call **reopens** the index -- `schema:` must be omitted, or an `ArgumentError` is raised (it would be ambiguous which schema should win). An `ArgumentError` is also raised if `path:` contains an index in the layout used before this convention was introduced (segment files directly under `path:`, no `schema.toml`), and if `path:` has a `store/` but no `schema.toml` (Issue #1560): the `store/` may hold the documents of an earlier index, so nothing is written or removed. Restore `schema.toml` to open that index, or remove `store/` to create a new one. A version older than this check opened such a `store/` as the new index's storage and served its documents. If another call (in this process or another) is creating or opening an index at `path:` at the same moment, a `RuntimeError` is raised at once instead of waiting; try again once it has finished (Issue #1665).

### Methods

| Method | Description |
| :--- | :--- |
| `put_document(id, doc)` | Upsert a document. Replaces all existing versions with the same ID. |
| `add_document(id, doc)` | Append a document chunk without removing existing versions. |
| `put_documents(docs)` | Batched upsert. `docs` is an `Array` of `[id, hash]` pairs, applied in order with one WAL fsync per batch (duplicate ids dedup, last wins). Fails fast at the first bad entry; the applied prefix is not rolled back. A document the engine rejects raises the exception `put_document` raises for it (`ArgumentError` for a caller's mistake such as a reserved field name), with a message naming its position and id: `batch ingest failed at doc 1 (id 'b') after 1 documents were applied: ...` (Issue #1627). A pair that is not an `[id, hash]` pair of a String and a Hash raises `TypeError` (`ArgumentError` for an Array that does not hold two elements), and a document whose content cannot be converted raises what `put_document` raises for it, each with the position in front of the message: `documents[1]: ...` (Issue #1630). |
| `add_documents(docs)` | Batched chunk append. Like `put_documents`, errors included, but repeated ids accumulate as separate versions. |
| `get_documents(id) -> Array<Hash>` | Return all stored versions for the given ID. |
| `delete_documents(id)` | Delete all versions for the given ID. |
| `commit` | Flush buffered writes and make all pending changes searchable. |
| `flush_wal` | Force a durable WAL barrier on demand. Synchronously fsyncs any unsynced WAL records and returns `nil`. Useful when running under a group-commit policy (see below). |
| `search(query, limit: 10, offset: 0, highlight: nil, rescore: nil, group_by: nil, track_total_hits: nil, spell_correction: nil, sort_by: nil, distance: nil) -> SearchResponse` | Execute a search query and return a [`SearchResponse`](#searchresponse) with the page of results in `results`. `track_total_hits:` asks for the total hit count (Issue #1472); see [Total hits](#total-hits). `spell_correction:` corrects the spelling of the query string when the search finds few documents (Issue #1960); see [Spell correction](#spell-correction). `rescore:` takes a `LateInteractionRescore` that reorders the top results (Issue #1351); any other value raises `TypeError`. See [LateInteractionRescore](#lateinteractionrescore). `group_by:` takes a `GroupBy` that groups the results by a field's value (Issue #1297); `limit:` and `offset:` then count groups. Any other value raises `TypeError`. See [GroupBy](#groupby). `sort_by:` takes a [`SortBy`](#sortby) that orders the results by a field's value or by distance, and `distance:` a [`DistanceFrom`](#distancefrom) that returns each result's distance from a point (Issue #2143); any other value raises `TypeError`. |
| `search_batch(queries, limit: 10, offset: 0, highlight: nil, group_by: nil, track_total_hits: nil, spell_correction: nil, sort_by: nil, distance: nil) -> Array<SearchResponse>` | Execute multiple independent searches in one call. Each query is dispatched in parallel on the underlying tokio runtime. `responses[i]` is the [`SearchResponse`](#searchresponse) of `queries[i]`, with its own `total_hits` and `spell_correction`. Empty input returns `[]`. `highlight:`, `group_by:`, `track_total_hits:`, `spell_correction:`, `sort_by:` and `distance:` apply identically to every query in the batch, except that a `SearchRequest` element uses its own. There is no `rescore:` keyword; a `SearchRequest` element is rescored by its own `rescore:`. A query that cannot be converted or that the engine rejects raises the exception `search` raises for it, with the query's position in front of the message: `queries[1]: ...` (Issue #1627). |
| `stats -> Hash` | Return index statistics (`"document_count"`, `"vector_fields"`). |
| `suggest(field, text, num_sug: nil, suggest_mode: nil, ...) -> Hash` | Suggest spelling corrections for each word of a text from the terms of an indexed Text field (Issue #1945). See [Spelling suggestions](#spelling-suggestions). |
| `suggest_phrase(field, text, size: nil, smoothing: nil, ...) -> Hash` | Suggest corrections of a whole text from a field of shingles, as Elasticsearch's phrase suggester does (Issue #2004). See [Phrase suggestions](#phrase-suggestions). |

### `search` query argument

The `query` parameter accepts any of the following:

- A **DSL string** (e.g. `"title:hello"`, `"embedding:\"memory safety\""`)
- A **lexical query object** (`TermQuery`, `PhraseQuery`, `BooleanQuery`, ...)
- A **vector query object** (`VectorQuery`, `VectorTextQuery`)
- A **`SearchRequest`** for full control

When `query` is a `SearchRequest`, its own `limit:`, `offset:`, `highlight:`, `rescore:`, `group_by:`, `track_total_hits:`, `spell_correction:`, `sort_by:` and `distance:` are used and the keyword arguments of `search` are ignored.

The same value kinds are accepted as the elements of `search_batch`'s `queries` Array — DSL strings, query objects, and `SearchRequest` instances may be mixed within a single batch.

### Total hits

`search`, `search_batch` and `SearchRequest.new` take `track_total_hits:` (Issue #1472), which asks for the number of matching documents in the response's `total_hits`, as the HTTP gateway's `"track_total_hits"` does:

| Value | Counts |
| :--- | :--- |
| `nil` or `false` (the default) | Nothing: `total_hits` is `nil`. |
| An Integer from 1 up | Exactly while fewer match. Once the count reaches it, `total_hits` is that number with the relation `"gte"`. |
| `true` | Every match. |

Counting has a cost: until the count reaches the threshold, a search cannot skip the documents block-max pruning would skip. What a total counts for vector, hybrid and grouped searches is the engine's; see [Total hits](../laurus/engine.md#total-hits). `0` raises `ArgumentError` from the engine (`track_total_hits must count at least 1 match, got UpTo(0)`), a negative Integer or one above `u64::MAX` raises `ArgumentError`, and a value of another class raises `TypeError` (`track_total_hits must be true, false or an Integer from 0 to 18446744073709551615, got "1000"`): a truthy value such as `"1000"` or `:all` is not read as `true`.

Over five documents that match `body:rust`:

```ruby
response = index.search("body:rust", limit: 2, track_total_hits: 3)
response.results.length # => 2
response.total_hits     # => TotalHits(value=3, relation='gte')

response = index.search("body:rust", limit: 2, track_total_hits: true)
response.total_hits     # => TotalHits(value=5, relation='eq')

index.search("body:rust", limit: 2).total_hits # => nil
```

### Highlighting

`search`/`search_batch`'s `highlight:` keyword (Issue #1134) requests highlighted fragments per field on each hit's `SearchResult#highlights`. It accepts:

- An **Array of field names**: `highlight: ["body"]`
- A **Hash** with a required `fields` key (String or Symbol) plus any of the optional `HighlightConfig` knobs — `max_fragments`, `fragment_size`, `tag`, `css_class`, `require_field_match`, `max_analyzed_chars`, `return_entire_field_if_no_highlight` (String or Symbol keys both work) — e.g. `highlight: {fields: ["body"], tag: "em", max_fragments: 2}`

```ruby
results = index.search("body:rust", highlight: ["body"]).results
results[0].highlights # => {"body" => ["<mark>Rust</mark> is a systems programming language."]}
```

Highlighting follows the query passed to `search`/`search_batch` (or `SearchRequest`'s `query`/`lexical_query` — see below), and only `stored: true` text fields can be highlighted; a field that is absent, not stored, or not text is silently skipped. Omitting `highlight:` leaves every result's `highlights` empty. The same `highlight:` keyword is also accepted by `SearchRequest.new`.

### Spelling suggestions

`suggest(field, text, ...)` suggests spelling corrections for each word of a text from the terms of an indexed Text field, as Elasticsearch's term suggester does (Issue #1945). The text is analyzed with the field's analyzer, and every token is checked on one snapshot of the committed index; see [Suggestions for a Text](../laurus/spelling_correction.md#suggestions-for-a-text). Over the four chunks of the [HTTP gateway's grouping example](../laurus-server/http_gateway.md#search-with-grouping):

```ruby
index.suggest("body", "Rust ownrship ruls")
# => {"tokens" => [{"field" => "body", "token" => "rust", "start_offset" => 0, "end_offset" => 4, "suggestions" => []}, {"field" => "body", "token" => "ownrship", "start_offset" => 5, "end_offset" => 13, "suggestions" => [{"word" => "ownership", "score" => 0.875, "freq" => 1}]}, {"field" => "body", "token" => "ruls", "start_offset" => 14, "end_offset" => 18, "suggestions" => [{"word" => "rules", "score" => 0.75, "freq" => 1}, {"word" => "rust", "score" => 0.5, "freq" => 3}]}]}
```

The result has one entry per token, in the order the analyzer gives them: the field (Issue #1960), the token as analyzed, its byte offsets in the text (in UTF-8) and its suggestions, best first, each with its word, score and document frequency. The keys are Strings, as `stats`' are. A token without suggestions has an empty Array: "rust" is in the index, so in the default mode it gets none. A token is never its own suggestion.

The keywords are the settings of `SuggestRequest`, described under [The Request](../laurus/spelling_correction.md#the-request); one left out, or `nil`, keeps its default:

| Keyword | Default | Description |
| :--- | :--- | :--- |
| `num_sug:` | `5` | The most suggestions per token, 1 or more |
| `suggest_mode:` | `"when_not_in_index"` | When a token gets suggestions: `"when_not_in_index"` (only a token no document holds), `"more_popular"` (only words more documents hold than hold the token) or `"always"`, in any ASCII case |
| `max_edits:` | `2` | The most edits between a suggestion and the token, 1 or 2 |
| `min_prefix:` | `1` | How many leading code points a suggestion shares with the token |
| `max_inspections:` | `5` | How many candidates are kept for each suggestion asked for, 1 or more |
| `accuracy:` | `0.5` | The least score of a suggestion, by the string distance (`1 - edits / length` by default) |
| `threshold_frequency:` | `0` | How many documents a suggestion must be in: from 1 up, a whole number it must be in more than; below 1, a fraction of the documents |
| `min_query_length:` | `4` | The shortest token, in code points, that gets suggestions |
| `max_query_length:` | no limit | The longest token, in code points, that gets suggestions, at least `min_query_length:` |
| `max_query_frequency:` | `0.01` | The most documents that can hold a token that gets suggestions: from 1 up, a whole number; below 1, a fraction of the documents |
| `comparator:` | `"noisy_channel"` | The order of the suggestions: `"noisy_channel"` (by a noisy-channel score of the document frequency and the edits), `"score"` (by score, then document frequency; Lucene's default) or `"frequency"` (by document frequency, then score) |
| `string_distance:` | `"internal"` | The string distance that scores the candidates (Issue #1994): `"internal"` (`1 - edits / length`, the length being the shorter in code points), `"damerau_levenshtein"` (the same values), `"levenshtein"` (`1 - edits / length`, the length being the longer in UTF-16 code units, a swap two edits), `"jaro_winkler"` or `"ngram"`, as Elasticsearch's `string_distance`, in any ASCII case |

A field that is not an indexed Text field, a setting out of range, a mode, comparator or string distance name laurus does not read, and a keyword the method does not take raise `ArgumentError`:

```ruby
index.suggest("body", "ruls", suggest_mode: "missing")
# ArgumentError: Invalid argument: unknown suggest mode "missing", expected one of: when_not_in_index, more_popular, always
index.suggest("body", "ruls", size: 3)
# ArgumentError: unknown keyword: :size
```

A count that is negative or past 4294967295 raises `ArgumentError`, as the server reads the counts as 32-bit, and a value of the wrong type raises `TypeError`, a count that is not an Integer (`num_sug: 2.9`) included.

### Phrase suggestions

`suggest_phrase(field, text, ...)` suggests corrections of a whole text, as Elasticsearch's phrase suggester does (Issue #2004). Each word's candidates come from the terms of an indexed Text field, and each combination of them is scored by how likely each word was written for its candidate and how likely the candidates follow each other in the field, so that of two candidates the one that fits the next word wins; see [Phrase Suggestions](../laurus/spelling_correction.md#phrase-suggestions). The field must be analyzed with a `shingle` filter that emits unigrams, so that its terms hold the words and their runs of 2 to 3 words; index the text a second time in that field. With the HTTP gateway's [phrase suggestion example](../laurus-server/http_gateway.md#phrase-suggestions):

```ruby
schema = Laurus::Schema.new
schema.add_analyzer("words", { type: "regex" }, token_filters: [{ type: "lowercase" }])
schema.add_analyzer(
  "shingles",
  { type: "regex" },
  token_filters: [{ type: "lowercase" }, { type: "shingle", min_shingle_size: 2, max_shingle_size: 3 }]
)
schema.add_text_field("title", analyzer: "words")
schema.add_text_field("title_shingles", analyzer: "shingles", stored: false)
schema.set_default_fields(["title"])
index = Laurus::Index.new(schema: schema)
titles = ["noble warriors", "nobel prize", "ball game", "bell tower", "bell tower", "bell tower"]
titles.each.with_index(1) do |title, i|
  index.put_document(i.to_s, { "title" => title, "title_shingles" => title })
end
index.commit

index.suggest_phrase("title_shingles", "noble prize", suggest_mode: "always", pre_tag: "<em>", post_tag: "</em>")
# => {"suggestions" => [{"text" => "nobel prize", "score" => 0.2738218307495117, "highlighted" => "<em>nobel</em> prize"}]}
index.suggest_phrase("title_shingles", "noble prize", suggest_mode: "always", confidence: 0)
# => {"suggestions" => [{"text" => "nobel prize", "score" => 0.2738218307495117, "highlighted" => nil}, {"text" => "noble prize", "score" => 0.06113471835851669, "highlighted" => nil}]}
```

"noble prize" is a real-word error: "noble" is a word the field holds, so it gets candidates only with `suggest_mode: "always"`. The result is a Hash `{"suggestions" => [...]}`, best first, each with its `"text"` (the analyzed words, joined by spaces), its `"score"`, and its `"highlighted"` text, with each run of changed words between `pre_tag:` and `post_tag:` (`nil` without them). Only those that score above the text as written times `confidence:` (1.0 by default) are returned; with a `confidence:` of 0, the text as written follows. In the default mode a word the field lacks gets candidates: `"nobl prize"` gets "nobel prize", then "noble prize".

The keywords are the settings of `PhraseSuggestRequest`, described under [The Phrase Request](../laurus/spelling_correction.md#the-phrase-request); one left out, or `nil`, keeps its default:

| Keyword | Default | Description |
| :--- | :--- | :--- |
| `size:` | `5` | The most suggestions returned, 1 to 100 |
| `gram_size:` | the field's shingle filter's `max_shingle_size`, else `1` | The largest n-gram scored, 1 or more |
| `real_word_error_likelihood:` | `0.95` | The channel score of a word kept as written, above 0 |
| `confidence:` | `1.0` | A suggestion must score above the text as written times this, 0 or more; `0` returns the best suggestions whatever they score |
| `max_errors:` | `0.5` | The most words a suggestion changes, above 0: from 1, a number; below 1, a share of the words, at least 1 |
| `separator:` | `" "` | What joins an n-gram's words in the field's terms: the shingle filter's `token_separator`, not empty |
| `token_limit:` | `10` | A text of this many words or more gets no suggestion, 1 to 1000 |
| `smoothing:` | stupid backoff, `0.4` | How an n-gram the field holds rarely or never gets a probability: a Hash with exactly one of the keys `stupid_backoff` (`{ discount: 0.4 }`), `laplace` (`{ alpha: 0.5 }`) and `linear_interpolation` (`{ trigram_lambda: 0.6, bigram_lambda: 0.3, unigram_lambda: 0.1 }`), as Symbols or Strings. A `discount` or `alpha` left out keeps the value shown; the three lambdas are required and must sum to 1 |
| `pre_tag:`, `post_tag:` | none | The tags around each run of changed words in a suggestion's `"highlighted"`, both or neither |
| `num_sug:` | `5` | The most candidates per word, 1 or more |
| `suggest_mode:` | `"when_not_in_index"` | When a word gets candidates, as for `suggest`. A word the field holds gets none in `"when_not_in_index"`, so a real-word error needs `"always"` |
| `comparator:` | `"score"` | The order of a word's candidates before the most promising are kept: `"score"`, `"noisy_channel"` or `"frequency"` |
| `max_edits:`, `min_prefix:`, `max_inspections:`, `accuracy:`, `threshold_frequency:`, `min_query_length:`, `max_query_length:`, `max_query_frequency:`, `string_distance:` | as for `suggest` | The candidates' checker, with the same types |
| `readings:` | `false` | Also offer each word the terms of the field that read as it does, for a Japanese word typed with the wrong kanji for its reading; the field must record readings (Issue #2019; [Reading Candidates](../laurus/spelling_correction.md#reading-candidates)) |

A field that is not an indexed Text field, a setting out of range (a count that is negative or past 4294967295 included), a mode, comparator or string distance name laurus does not read, a `pre_tag:` without a `post_tag:` or the reverse, a malformed `smoothing:` (naming the key) and a keyword the method does not take raise `ArgumentError`; a value of the wrong type raises `TypeError`, naming the keyword or the key (`smoothing[:laplace][:alpha]`):

```ruby
index.suggest_phrase("title_shingles", "nobl prize", smoothing: { laplace: {}, stupid_backoff: {} })
# ArgumentError: smoothing must have exactly one of :stupid_backoff, :laplace and :linear_interpolation
index.suggest_phrase("title_shingles", "nobl prize", smoothing: { laplace: { beta: 1 } })
# ArgumentError: smoothing[:laplace]: unknown key: :beta
index.suggest_phrase("title_shingles", "nobl prize", size: 0)
# ArgumentError: Invalid argument: suggest_phrase: size must be 1 to 100, got 0
```

### Spell correction

`search`, `search_batch` and `SearchRequest.new` take `spell_correction:` (Issue #1960), which corrects the spelling of the query string when the search finds few documents, as Solr's spell-check component with collation does: each word gets suggestions, their combinations make up collations, best first, and the collations are searched. See [Spell Correction in a Search](../laurus/spelling_correction.md#spell-correction-in-a-search). It is a Hash with any of the keys of the HTTP gateway's `"spell_correction"`, as Symbols or Strings; one left out, or `nil`, keeps its default, and `{}` corrects with the defaults:

| Key | Default | Description |
| :--- | :--- | :--- |
| `field` | the schema's first default field | Where a word of the query with no field is checked: an indexed Text field |
| `suggest_below` | `10` | The words get suggestions when the search's total is below this; `0` never asks |
| `replace_below` | `0` | When the search's total is below this and a collation finds documents, the response's results and total are those of the first collation found |
| `max_collations` | `1` | The most collations returned, each one that found documents, 1 or more |
| `max_collation_tries` | `1` | How many combinations of the suggestions are taken, best first, to find the collations, 1 or more and at most the engine's limit (100 by default); each that changes the query string is searched. More combinations need `num_sug` above 1 |
| `break_words` | `false` | Whether a word is also split into two terms of its field ("icecream" into "ice cream", a phrase in the collation), as Solr's `WordBreakSolrSpellChecker` does (Issue #1998; [Word Breaks](../laurus/spelling_correction.md#word-breaks)) |
| `combine_words` | `false` | Whether two adjacent words are also joined into one term of their field ("ice cream" into "icecream") (Issue #1998) |
| `language_model` | none: Solr's order | Order the collations to try by an n-gram language model over a field of shingles (Issue #2004; [Ordering by a Language Model](../laurus/spelling_correction.md#ordering-by-a-language-model)): a Hash with `field`, required, the indexed Text field of shingles whose n-grams are counted, and `smoothing` (as for [`suggest_phrase`](#phrase-suggestions)), `real_word_error_likelihood` (`0.95`), `max_errors` (a number from 1, a share of the query's words below; every word by default), `gram_size` (the field's shingle filter's `max_shingle_size`, 1 without one), `separator` (`" "`) and `confidence` (Issue #2019: a collation is tried only when it scores above the query as written times it; no bound by default, 1 with `readings`), as Symbols or Strings, each left out or `nil` for its default |
| `readings` | `false` | With a `language_model`, also suggest each word the terms of its field that read as it does, for a Japanese word typed with the wrong kanji for its reading; the field must record readings (Issue #2019; [Reading Candidates](../laurus/spelling_correction.md#reading-candidates)) |
| `num_sug` | `1` | The most suggestions per word, 1 or more. In `"always"` mode a word the index holds is its own first suggestion, before these |
| `suggest_mode`, `max_edits`, `min_prefix`, `max_inspections`, `accuracy`, `threshold_frequency`, `min_query_length`, `max_query_length`, `max_query_frequency`, `comparator`, `string_distance` | as for `suggest` | The settings of [`suggest`](#spelling-suggestions), with the same types |

The query must be a DSL string; a query object raises `ArgumentError` from the engine. Over the four chunks of the suggestions' example:

```ruby
response = index.search(
  "body:ownrship body:ruls",
  spell_correction: { replace_below: 1 },
  track_total_hits: true
)
correction = response.spell_correction
correction.collations
# => [{"query" => "body:ownership body:rules", "total_hits" => TotalHits(value=1, relation='eq'), "corrections" => [{"token" => "ownrship", "start_offset" => 5, "end_offset" => 13, "word" => "ownership"}, {"token" => "ruls", "start_offset" => 19, "end_offset" => 23, "word" => "rules"}]}]
correction.replaced             # => true
response.results.map(&:id)      # => ["manual"]
correction.suggestions[1]
# => {"field" => "body", "token" => "ruls", "start_offset" => 19, "end_offset" => 23, "suggestions" => [{"word" => "rules", "score" => 0.75, "freq" => 1}]}
correction                      # => SpellCorrectionResult(suggestions=2, collations=1, replaced=true)
```

The query finds no document, so each word gets suggestions, with its byte offsets in the query string. The collation finds one, and `replace_below` 1 makes its results the response's. Each collation is a Hash with String keys: the corrected `"query"`, its `"total_hits"`, counted as `track_total_hits:` asks (`nil` when it asks for none), and the `"corrections"` that make it up. `response.spell_correction` is a [`SpellCorrectionResult`](#spellcorrectionresult), and `nil` when the search did not ask. `search_batch` corrects each query string; a `SearchRequest` element uses its own.

With `num_sug` 2, "ruls" gets "rules" and "rust", and both combinations find documents (Issue #1991):

```ruby
several = index.search(
  "body:ownrship body:ruls",
  spell_correction: { num_sug: 2, max_collation_tries: 4, max_collations: 3 }
)
several.spell_correction.collations.map { |c| c["query"] }
# => ["body:ownership body:rules", "body:ownership body:rust"]
```

`language_model` tries the collations in the order of an n-gram language model over a field of shingles, instead of Solr's (Issue #2004). Over the index of [Phrase suggestions](#phrase-suggestions), "bxll" gets "bell", in three documents, before "ball", in one, so Solr's order tries "bell game" first; the field of shingles holds "ball game", so the model tries it first:

```ruby
correction = { num_sug: 2, max_collations: 2, max_collation_tries: 2 }
index.search("bxll game", spell_correction: correction).spell_correction.collations.map { |c| c["query"] }
# => ["bell game", "ball game"]
modeled = index.search("bxll game", spell_correction: correction.merge(language_model: { field: "title_shingles" }))
modeled.spell_correction.collations.map { |c| c["query"] }
# => ["ball game", "bell game"]
```

A value that is not a Hash raises `TypeError` and a key it does not take `ArgumentError`. A value of the wrong type raises `TypeError` and an Integer out of range `ArgumentError`, its message naming the key as `spell_correction[:num_sug]`, or as `spell_correction[:language_model][:field]` within the language model, whose `field` left out raises `ArgumentError`. The counts are read as `suggest` reads them, and `suggest_below` and `replace_below` take an Integer from 0 to `u64::MAX`. The engine's checks raise `ArgumentError`:

```ruby
index.search("body:ownrship", spell_correction: { size: 3 })
# ArgumentError: spell_correction: unknown key: :size
index.search("body:ownrship", spell_correction: { num_sug: 0 })
# ArgumentError: Invalid argument: spell_correction: num_sug must be 1 or more, got 0
```

### WAL sync policy & durability

The write-ahead log (WAL) protects committed data against crashes. By
default the WAL is fully durable: every record is `fsync`ed before the write
returns. You can trade some durability for higher write throughput by opting
into **group commit**, which batches `fsync` calls.

#### WalSyncPolicy

`Laurus::WalSyncPolicy` is an immutable value object describing how the WAL
is flushed. Pass it to `Index.new(wal_sync_policy:)`.

```ruby
# Default: every write is durable before it returns.
Laurus::WalSyncPolicy.per_record

# Group commit: batch fsyncs to amortise their cost.
Laurus::WalSyncPolicy.group(
  max_records: nil,      # flush after this many records (default 1024)
  max_bytes: nil,        # flush after this many bytes (default 1 MiB)
  max_interval_ms: nil,  # also flush periodically after this many ms
)
```

| Constructor | Description |
| :--- | :--- |
| `WalSyncPolicy.per_record` | Default. Every record is `fsync`ed before the write returns — fully durable per write. |
| `WalSyncPolicy.group(max_records:, max_bytes:, max_interval_ms:)` | Batch `fsync`s. With no arguments uses the defaults (`max_records: 1024`, `max_bytes: 1 MiB`, no timer). The WAL is flushed when **either** `max_records` **or** `max_bytes` accumulate, and on every `commit`. Pass `max_interval_ms:` to also flush on a periodic timer; `0` runs no timer but syncs every append. |

Group commit is analogous to SQLite's `synchronous = NORMAL`: a crash can lose
at most the last unsynced batch of records, but the index never corrupts.
Records are always made durable at `commit`, so a successful `commit` is a
durability barrier regardless of policy.

#### Forcing a flush

Call `flush_wal` to force a durable barrier between commits — for example
before signalling that a batch has been safely persisted. It synchronously
`fsync`s any unsynced records and returns `nil`. Under the default
per-record policy it is effectively a no-op.

```ruby
# Opt into group commit, then force durability on demand.
policy = Laurus::WalSyncPolicy.group(max_records: 4096, max_bytes: 4 * 1024 * 1024)
index = Laurus::Index.new(path: "./myindex", wal_sync_policy: policy)

index.put_document("doc1", { "title" => "Hello" })
index.flush_wal  # records persisted even though the group batch is not full
```

### Commit policy & auto-commit

By default the caller drives every commit: buffered writes only become
searchable once you call `commit` explicitly. You can hand that responsibility
to the engine with an **auto-commit policy**, which commits automatically after
a fixed number of applied documents or on a periodic timer.

#### CommitPolicy

`Laurus::CommitPolicy` is an immutable value object describing when the engine
materialises buffered writes into the stores. Pass it to
`Index.new(commit_policy:)`.

```ruby
# Default: manual — the caller drives every commit.
Laurus::CommitPolicy.manual

# Auto-commit: commit after every N applied documents.
Laurus::CommitPolicy.every_docs(1000)

# Auto-commit: commit at least every N milliseconds (native only).
Laurus::CommitPolicy.interval_ms(5000)
```

| Constructor | Description |
| :--- | :--- |
| `CommitPolicy.manual` | Default. No auto-commit — the caller drives every `commit`. |
| `CommitPolicy.every_docs(n)` | Auto-commit after every `n` applied documents. Counted across both singular and batch ingest, including every `n` documents **within** a single batch. |
| `CommitPolicy.interval_ms(ms)` | Auto-commit at least every `ms` milliseconds via a background timer, so a trailing partial batch is committed even while ingestion is idle. The time-based counterpart of `every_docs`. Default: none. `0` disables auto-commit. **Native only** — under WebAssembly (`wasm32`) there are no background threads, so the engine treats it as a no-op (the value still constructs, but no timed commit happens). |

`every_docs(0)` is valid and disables auto-commit, making it equivalent to
`manual`.

Commit policy is orthogonal to [WalSyncPolicy](#wal-sync-policy--durability):
`WalSyncPolicy` governs WAL `fsync` durability, whereas `CommitPolicy` governs
when the stores materialise buffered writes. Set them independently.

```ruby
# Auto-commit after every 1000 applied documents.
policy = Laurus::CommitPolicy.every_docs(1000)
index = Laurus::Index.new(path: "./myindex", commit_policy: policy)
```

### Query cache limits

Searches keep what they read and compute, so that later searches need not do it
again. `query_cache_limits:` limits the memory that this takes, in bytes. Each limit
covers the whole index, however many segments it has (Issue #2105).

#### QueryCacheLimits

`Laurus::QueryCacheLimits` is an immutable value object holding both limits. Pass it
to `Index.new(query_cache_limits:)`.

```ruby
Laurus::QueryCacheLimits.new(max_cache_memory: nil, max_filter_cache_memory: nil)
```

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `max_cache_memory:` | `nil` (512 MiB) | Memory that the posting lists and the statistics of the terms searched may take. See [Posting Cache](../concepts/search/lexical_search.md#posting-cache) for when to raise it. |
| `max_filter_cache_memory:` | `nil` (128 MiB) | Memory that the documents filters match may take. See [Filter Result Cache](../concepts/search/lexical_search.md#filter-result-cache) for how many filters fit. |

A limit left out keeps its default. `0` turns the caches off: searches find the
same documents, but read and compute everything each time. No memory is reserved
up front. The limits are not stored in the index, so pass them each time you
open it.

A negative number raises `RangeError`, and a value that is not an `Integer`, such
as `0.5`, raises `TypeError`. Both limits can be read back with methods
of the same names.

```ruby
# Up to 1 GiB of posting lists and term statistics.
limits = Laurus::QueryCacheLimits.new(max_cache_memory: 1024 * 1024 * 1024)
index = Laurus::Index.new(path: "./myindex", query_cache_limits: limits)

puts limits
# QueryCacheLimits(max_cache_memory=1073741824, max_filter_cache_memory=134217728)
```

---

## Schema

Defines the fields and index types for an `Index`.

```ruby
Laurus::Schema.new
```

### Field methods

| Method | Description |
| :--- | :--- |
| `add_text_field(name, stored: true, indexed: true, term_vectors: true, doc_values: true, analyzer: nil, multi_valued: false, position_increment_gap: 100, highlight_offsets: false, readings: false)` | Full-text field (inverted index, BM25). `term_vectors:` controls whether term positions are stored, read by phrase and span queries. `doc_values:` controls whether the value is also copied into DocValues, the column-oriented store sort/facet/aggregation read from (Issue #1047); takes effect only when `stored: true`. Pass `multi_valued: true` to accept an Array of Strings (Issue #1175): a term query matches if any element contains the term, a phrase query never spans two elements unless its slop reaches `position_increment_gap:` (default 100; `0` numbers the elements as if concatenated), and values are read back as an Array of Strings. `analyzer:` is the name of a parameter-less built-in (`"standard"`, `"english"`, `"keyword"`, `"simple"`, `"noop"`) or a custom name registered via `add_analyzer`. The Japanese preset requires a Lindera dictionary path, so register it as a custom analyzer with a `lindera` tokenizer and reference it by name. Pass `highlight_offsets: true` to store the field's tokens for highlighting (Issue #1879): a search then highlights the field without analyzing each hit's text again. It takes effect only when the field is indexed and stored. Pass `readings: true` to record how the field's terms are read (Issue #2019), so that spell correction can suggest the terms that read as a typed word does; the analyzer has to give readings (a `lindera` tokenizer with `reading`), and it takes effect only when the field is indexed. |
| `add_integer_field(name, stored: true, indexed: true, multi_valued: false, doc_values: true)` | 64-bit integer field. Pass `multi_valued: true` to accept arrays of integers (range queries match if any value satisfies the predicate). See `doc_values:` above. |
| `add_float_field(name, stored: true, indexed: true, multi_valued: false, doc_values: true)` | 64-bit float field. Pass `multi_valued: true` to accept arrays of floats (range queries match if any value satisfies the predicate). See `doc_values:` above. |
| `add_boolean_field(name, stored: true, indexed: true, multi_valued: false, doc_values: true)` | Boolean field. Pass `multi_valued: true` to accept an Array of `true` / `false` values (a term query such as `flags:true` matches if any element equals the value; values are read back as an Array of `true` / `false`). See `doc_values:` above. |
| `add_bytes_field(name, stored: true, multi_valued: false)` | Raw bytes field. No `doc_values:` option: a `Bytes` value is never written to DocValues regardless. Pass `multi_valued: true` to accept an Array of base64 Strings (Issue #1176), decoded element-wise the same way a single base64 String is; `Bytes` is never indexed, so unlike every other `multi_valued:` option this has no query-matching semantics — it only governs the stored shape and ingestion arity. Values are read back as an Array of (binary) Strings, mirroring the scalar field. |
| `add_geo_field(name, stored: true, indexed: true, multi_valued: false, doc_values: true)` | Geographic coordinate field (lat/lon). Pass `multi_valued: true` to accept an Array of `{ "lat" => .., "lon" => .. }` Hashes (distance / bounding-box queries match if any point satisfies the predicate). See `doc_values:` above. |
| `add_geo3d_field(name, stored: true, indexed: true, multi_valued: false, doc_values: true)` | 3D ECEF Cartesian point field (x, y, z in metres). Pass `multi_valued: true` to accept an Array of `{ "x" => .., "y" => .., "z" => .. }` Hashes (distance / bounding-box / nearest queries match if any point satisfies the predicate). See [Geo3d concepts](../concepts/geo3d.md) and `doc_values:` above. |
| `add_datetime_field(name, stored: true, indexed: true, multi_valued: false, doc_values: true)` | UTC datetime field. Pass `multi_valued: true` to accept an Array of `Time` / `DateTime` / RFC 3339 `String` values (range queries match if any instant satisfies the predicate; values are read back as an Array of RFC 3339 Strings in UTC). See `doc_values:` above. |
| `add_hnsw_field(name, dimension, distance: "cosine", m: 16, ef_construction: 200, quantizer: nil, subvector_count: nil, rerank_storage: nil, embedder: nil, pq_codebook_path: nil, base_weight: 1.0)` | HNSW approximate nearest-neighbor vector field. `base_weight` sets this field's relative scoring priority when searched alongside other vector fields (Issue #1084); see [Vector Search → Weights](../concepts/search/vector_search.md#weights). |
| `add_flat_field(name, dimension, distance: "cosine", embedder: nil, quantizer: nil, base_weight: 1.0)` | Flat (brute-force) vector field. |
| `add_ivf_field(name, dimension, distance: "cosine", n_clusters: 100, n_probe: 1, embedder: nil, quantizer: nil, base_weight: 1.0)` | IVF approximate nearest-neighbor vector field. |
| `add_multi_vector_field(name, dimension, distance: "cosine", storage: "f32", embedder: nil, pool_factor: 1)` | Multi-vector field holding a variable number of token vectors per document, for example ColBERT per-token embeddings (Issue #1351). Its value is an Array of numeric Arrays, one per token, each of `dimension` elements. It has no ANN index and is read only by the [late-interaction rescore](../concepts/search/vector_search.md#late-interaction-rescore) (see [LateInteractionRescore](#lateinteractionrescore)); its token vectors are not stored, so `get_documents` and search results never include the field. `distance:` must be `"cosine"` or `"dot_product"` and `dimension` greater than 0, both checked when the field is added (`ArgumentError`). `storage:` sets the on-disk element kind of the token vectors — `"f32"` (default, exact), `"f16"` (2x smaller), `"int8"` (~4x smaller, lossy quantization), or `"binary"` (32x smaller, 1 bit per element; requires `"cosine"`) — also checked when the field is added (`ArgumentError`). `pool_factor:` keeps about `1 / pool_factor` of each document's token vectors by averaging similar ones at index time (`1`, the default, keeps them all; `0` raises `ArgumentError`); see [Token pooling](../concepts/indexing/vector_indexing.md#token-pooling). `embedder:` names a token-level embedder (a `"candle_colbert"` one, see [Embedder types](#embedder-types)), which embeds text values and rescore query text. See [Multi-Vector Fields](../concepts/schema_and_fields.md#multi-vector-fields). |

**Vector quantization & rerank storage** (HNSW fields; `quantizer` also on Flat and IVF fields):

- `quantizer` — `"scalar_8bit"` (default, 4× compression), `"float16"` (IEEE 754 half precision, 2× compression, nothing to train; Issue #623) or `"product_quantization"` for higher compression. Product quantization requires `subvector_count` (must divide `dimension`). `add_flat_field` and `add_ivf_field` accept `"scalar_8bit"` and `"float16"`; `"product_quantization"` is HNSW-only and raises `ArgumentError` there.
- `rerank_storage` — set to `"f32"` to write a full-precision `*.hnsw.f32` sidecar enabling exact Stage-2 rerank; omit to keep the int8-only segment.
- `pq_codebook_path` — storage-relative file name of a shared PQ codebook (Issue #631), trained once via the `laurus train pq-codebook` CLI command. Only meaningful with `quantizer: "product_quantization"`; commits then encode against the pre-trained codebook instead of re-training k-means per segment. Omit to keep per-segment training.

Every `add_*_field` method above raises `ArgumentError` when `name` starts with `_` (other than `_id`) or holds `:`, and adds nothing. A schema loaded with `from_toml` / `from_toml_file` keeps accepting such a field, so a persisted schema still loads; creating a new `Index` from it raises `ArgumentError`. Opening an existing index whose schema, or whose segments, hold a field name with `:` raises `ArgumentError` as well. See [Field Naming](../laurus-cli/schema_format.md#field-naming).

A key the schema format does not declare raises `ArgumentError` naming the key, instead of a setting that silently keeps its default (Issue #1700): in an `add_analyzer` component (also one that takes no parameters, such as `{ type: "lowercase", words: ["the"] }`), in an `add_embedder` `config`, and in the TOML of `from_toml` / `from_toml_file`, as in ``invalid tokenizer: unknown field `gap` ...``. Every `add_*_field` method also raises `ArgumentError` for a keyword it does not take, such as `add_hnsw_field("v", 4, dimesion: 8)` (`unknown keyword: :dimesion`).

### Other methods

| Method | Description |
| :--- | :--- |
| `add_embedder(name, config)` | Register a named embedder definition. `config` is a Hash with a `"type"` key, with either String or Symbol keys (see below). A missing or unknown type, or a missing required key, raises `ArgumentError` (`invalid embedder config: ...`). |
| `add_analyzer(name, tokenizer, char_filters: nil, token_filters: nil)` | Register a custom analyzer definition. `tokenizer` is required; `char_filters:`/`token_filters:` are optional Arrays of Hashes. Each Hash uses the same `{type: "..."}` shape as the schema TOML/JSON format (see below), with either String or Symbol keys. A name reserved for a built-in analyzer (`standard`, `keyword`, `english`, `simple`, `noop`) raises `ArgumentError`, and so does creating a new `Index` from a schema that defines one (e.g. loaded with `from_toml`). Semantic validity (e.g. a malformed regex) is checked when the schema is used to build an `Index`, not here. |
| `analyzer_names -> Array<String>` | Return the names of custom analyzers registered via `add_analyzer` or loaded from TOML. |
| `Laurus::Schema.from_toml(toml_str) -> Schema` *(class method)* | Parse a schema from a TOML string, in the same format `laurus-cli create index --schema` accepts. |
| `Laurus::Schema.from_toml_file(path) -> Schema` *(class method)* | Load a schema from a TOML file. |
| `to_toml -> String` | Serialize this schema to a TOML string in the same format `laurus-cli` accepts. |
| `to_toml_file(path)` | Write this schema to a TOML file. |
| `set_default_fields(fields)` | Set the default fields used when no field is specified in a query. `fields` is an Array of Strings. |
| `set_dynamic_field_policy(policy)` | Set how undeclared fields are handled. `policy` is `"strict"`, `"dynamic"` (default), or `"ignore"`. See notes below. |
| `dynamic_field_policy -> String` | Return the current policy as a lowercase string. |
| `field_names -> Array<String>` | Return the list of field names defined in this schema. |

#### Dynamic field policy

Controls what happens when a document is ingested with field names that are
not declared in the schema:

- `"strict"` — Reject the document.
- `"dynamic"` (default) — Infer a type for each undeclared field and add it
  to the schema. **Warning**: integer fields silently truncate incoming
  float values (`3.14` → `3`). Use `"strict"` if you need to reject such
  type mismatches.
- `"ignore"` — Silently drop the undeclared fields.

See [Schema & Fields](../concepts/schema_and_fields.md#dynamic-schema) for
the full behaviour matrix.

### Embedder types

See [Schema Format Reference → Embedders](../laurus-cli/schema_format.md#embedders) for the canonical description of each type.

| `"type"` | Required keys | Feature flag |
| :--- | :--- | :--- |
| `"precomputed"` | -- | (always available) |
| `"candle_bert"` | `"model"` | `embeddings-candle` |
| `"candle_clip"` | `"model"` | `embeddings-multimodal` |
| `"openai"` | `"model"` | `embeddings-openai` |
| `"candle_colbert"` | `"model"` | `embeddings-candle` |

`"candle_colbert"` also takes the optional keys `"revision"`, `"query_maxlen"` and `"doc_maxlen"`. It produces token vectors, so only a multi-vector field (`add_multi_vector_field`) can use it. Keys may be Strings or Symbols:

```ruby
schema = Laurus::Schema.new
schema.add_embedder(
  "colbert",
  { type: "candle_colbert", model: "colbert-ir/colbertv2.0", query_maxlen: 32 },
)
schema.add_multi_vector_field("body_colbert", 128, embedder: "colbert")
```

### Analyzer components

Used by `add_analyzer(name, tokenizer, char_filters: nil, token_filters: nil)`
and by the `[analyzers.<name>]` TOML section. `tokenizer` is a single Hash;
`char_filters:`/`token_filters:` are Arrays of Hashes, applied in Array order.

See [Schema Format Reference → Analyzers](../laurus-cli/schema_format.md#analyzers) for the canonical description of each component.

**Tokenizers** (`tokenizer`, exactly one):

| `type` | Required keys | Optional keys |
| :--- | :--- | :--- |
| `"whitespace"` | -- | -- |
| `"unicode_word"` | -- | -- |
| `"regex"` | -- | `pattern` (default `\w+`), `gaps` (default `false`) |
| `"ngram"` | `min_gram`, `max_gram` | -- |
| `"lindera"` | `mode`, `dict` | `user_dict`, `reading` |
| `"whole"` | -- | -- |

**Char filters** (`char_filters`, applied to raw text before tokenization):

| `type` | Required keys | Optional keys |
| :--- | :--- | :--- |
| `"unicode_normalization"` | `form` (`"nfc"`/`"nfd"`/`"nfkc"`/`"nfkd"`) | -- |
| `"pattern_replace"` | `pattern`, `replacement` | -- |
| `"mapping"` | `mapping` (Hash of string replacements) | -- |
| `"japanese_iteration_mark"` | -- | `kanji` (default `true`), `kana` (default `true`) |

**Token filters** (`token_filters`, applied to the token stream after tokenization):

| `type` | Required keys | Optional keys |
| :--- | :--- | :--- |
| `"lowercase"` | -- | -- |
| `"stop"` | -- | `words` (default: English stop words), `remove_stopped` (default `true`; `false` marks stop words for a later `"shingle"`, Issue #2004) |
| `"stem"` | -- | `stem_type` (`"porter"`/`"simple"`/`"identity"`) |
| `"boost"` | `boost` | -- |
| `"limit"` | `limit` | -- |
| `"strip"` | -- | -- |
| `"remove_empty"` | -- | -- |
| `"flatten_graph"` | -- | -- |
| `"shingle"` | -- | `min_shingle_size`, `max_shingle_size`, `output_unigrams`, `output_unigrams_if_no_shingles`, `token_separator`, `filler_token` (Issue #2004; see the [schema format](../laurus-cli/schema_format.md#token-filters)) |

```ruby
schema = Laurus::Schema.new
schema.add_analyzer(
  "ja_ipadic",
  { type: "lindera", mode: "normal", dict: "/var/lib/lindera/ipadic" },
  char_filters: [
    { type: "unicode_normalization", form: "nfkc" },
    { type: "japanese_iteration_mark" },
  ],
  token_filters: [{ type: "lowercase" }],
)
schema.add_text_field("title", analyzer: "ja_ipadic")
```

### Distance metrics

| Value | Description |
| :--- | :--- |
| `"cosine"` | Cosine similarity (default) |
| `"euclidean"` | Euclidean distance |
| `"dot_product"` | Dot product |
| `"manhattan"` | Manhattan distance |
| `"angular"` | Angular distance |

---

## Query classes

### TermQuery

```ruby
Laurus::TermQuery.new(field, term)
```

Matches documents containing the exact term in the given field.

### PhraseQuery

```ruby
Laurus::PhraseQuery.new(field, terms)
```

Matches documents containing the terms in order. `terms` is an Array of Strings.

### FuzzyQuery

```ruby
Laurus::FuzzyQuery.new(field, term, max_edits: 2)
```

Approximate match allowing up to `max_edits` edit-distance errors.

### WildcardQuery

```ruby
Laurus::WildcardQuery.new(field, pattern)
```

Pattern match. `*` matches any sequence of characters, `?` matches any single character, line breaks included. A backslash takes the next character literally, so `'te\*'` matches `te*`.

### NumericRangeQuery

```ruby
Laurus::NumericRangeQuery.new(field, min: nil, max: nil)
```

Matches numeric values in the range `[min, max]`. Pass `nil` for an open bound. The type (integer or float) is inferred from the Ruby type of `min`/`max`. A bound compares as a number, so `max: Float::INFINITY` finds what `max: nil` finds; a `Float::NAN` bound would match nothing, so the search raises `ArgumentError`.

### DateTimeRangeQuery

```ruby
Laurus::DateTimeRangeQuery.new(field, min: nil, max: nil)
```

Matches `DateTime` values in the range `[min, max]` (both bounds inclusive). Pass `nil` (or omit the keyword) for an open bound. A bound is a `String` literal in any form the query DSL accepts — RFC 3339 (`"2024-01-01T09:00:00+09:00"`, normalized to UTC), naive `"YYYY-MM-DDTHH:MM:SS[.fff]"` (UTC), or `"YYYY-MM-DD"` (midnight UTC) — or any object responding to `iso8601` (`Time`, `DateTime`). A malformed bound raises `ArgumentError` at construction. Usable wherever a query object is accepted (`Index#search`, `BooleanQuery`, `SearchRequest`).

### GeoDistanceQuery

```ruby
Laurus::GeoDistanceQuery.within_radius(field, lat, lon, distance_m)
```

Geo-distance (radius) search. Returns documents whose `(lat, lon)` coordinate
is within `distance_m` metres of the given point.

### GeoBoundingBoxQuery

```ruby
Laurus::GeoBoundingBoxQuery.within_bounding_box(
  field, min_lat, min_lon, max_lat, max_lon,
)
```

Geo bounding-box search. Returns documents whose `(lat, lon)` coordinate lies
inside the axis-aligned `[min_lat, max_lat] × [min_lon, max_lon]` rectangle.

With `min_lon > max_lon` the box crosses the antimeridian (±180°): it runs east
from `min_lon` through ±180° to `max_lon`, as in GeoJSON (RFC 7946). An edge on
exactly ±180° also matches points stored with the other sign.

### GeoNearestQuery

```ruby
Laurus::GeoNearestQuery.k_nearest(
  field, lat, lon, k,
  max_radius_m: nil,
)
```

k-nearest-neighbour search over a `Geo` field, as `geo_nearest` in the
[query DSL](../concepts/query_dsl.md) (Issue #2142): the `k` documents closest
to `(lat, lon)`, of those that match the other clauses of the Boolean query it
is in ([which ones count](../concepts/search/lexical_search.md#geonearestquery)).
No document farther than `max_radius_m:` metres matches. A hit `d` metres away
scores `1 / (1 + d / 1000)`.

Raises `ArgumentError` when the query is built if the latitude or longitude is
out of range.

```ruby
# The 10 cafes nearest to Tokyo Station, none farther than 5 km
q = Laurus::BooleanQuery.new
q.must(Laurus::TermQuery.new("category", "cafe"))
q.must(Laurus::GeoNearestQuery.k_nearest("location", 35.6812, 139.7671, 10, max_radius_m: 5_000.0))
results = index.search(q, limit: 10).results
```

### GeoPolygonQuery

```ruby
Laurus::GeoPolygonQuery.within_polygon(field, exterior, holes: nil)
```

Polygon search over a `Geo` field, as `geo_polygon` in the
[query DSL](../concepts/query_dsl.md). Returns documents with a point inside
the exterior ring and outside every hole: a point on the exterior is inside, a
point on the edge of a hole is outside. Every hit scores 1.0.

A vertex is a Hash with the string keys `"lat"` and `"lon"`, as a point in a
document is written; `holes:` is an Array of rings. A ring is closed if its
last vertex is not its first. An edge takes the shorter way between its two
vertices (their longitudes differ by 180° or less), so a polygon may cross the
antimeridian.

Raises `ArgumentError` when the query is built if a ring has fewer than 3
distinct vertices, a latitude or longitude is out of range, an edge spans
exactly 180° of longitude, a ring goes around a pole, or a vertex has no
`"lat"` or `"lon"`; `TypeError` if a vertex is not a Hash or a coordinate is
not a number.

```ruby
q = Laurus::GeoPolygonQuery.within_polygon(
  "location",
  [
    { "lat" => 35.0, "lon" => 139.0 }, { "lat" => 35.0, "lon" => 140.0 },
    { "lat" => 36.0, "lon" => 140.0 }, { "lat" => 36.0, "lon" => 139.0 },
  ],
  holes: [[
    { "lat" => 35.4, "lon" => 139.4 }, { "lat" => 35.4, "lon" => 139.6 },
    { "lat" => 35.6, "lon" => 139.6 }, { "lat" => 35.6, "lon" => 139.4 },
  ]],
)
results = index.search(q, limit: 10).results
```

### GeoPolylineQuery

```ruby
Laurus::GeoPolylineQuery.within_distance(field, vertices, distance_m)
```

Distance-to-polyline search over a `Geo` field, as `geo_polyline` in the
[query DSL](../concepts/query_dsl.md). Returns documents with a point within
`distance_m` metres of the polyline, along the surface (radius 6,371,000 m, as
`GeoDistanceQuery`). Each edge is the shorter great-circle arc between its two
vertices; one vertex is a point. A hit scores `1 - d / distance_m` by its
closest point.

Vertices are given as for `GeoPolygonQuery`. Raises `ArgumentError` when the
query is built if there is no vertex, a latitude or longitude is out of range,
an edge joins two antipodal points (or points within about 640 m of them; add
a vertex between them), or a vertex has no `"lat"` or `"lon"`; `TypeError` if a
vertex is not a Hash or a coordinate is not a number.

### Geo3dDistanceQuery

```ruby
Laurus::Geo3dDistanceQuery.within_sphere(field, x, y, z, distance_m)
```

Sphere search over a 3D ECEF point field. Returns documents whose `(x, y, z)`
coordinate is within `distance_m` metres of the centre. See
[Geo3d concepts](../concepts/geo3d.md) for ECEF theory.

### Geo3dBoundingBoxQuery

```ruby
Laurus::Geo3dBoundingBoxQuery.within_box(
  field,
  min_x, min_y, min_z,
  max_x, max_y, max_z,
)
```

Axis-aligned 3D bounding-box search.

### Geo3dNearestQuery

```ruby
Laurus::Geo3dNearestQuery.k_nearest(
  field, x, y, z, k,
  max_radius_m: nil,
)
```

k-nearest-neighbour search over a 3D ECEF point field: the `k` documents
closest to `(x, y, z)`, of those that match the other clauses of the Boolean
query it is in ([which ones count](../concepts/search/lexical_search.md#geonearestquery)).
No document farther than `max_radius_m:` metres matches.

### Geo3dPolylineQuery

```ruby
Laurus::Geo3dPolylineQuery.within_distance(field, vertices, distance_m)
```

Distance-to-polyline search over a 3D ECEF point field, as `geo3d_polyline` in
the [query DSL](../concepts/query_dsl.md). Returns documents whose point is
within `distance_m` metres of the polyline. Each edge is the straight segment
between its two vertices, a chord below the surface (see
[Geo3d concepts](../concepts/geo3d.md)); one vertex is a point. A hit scores
`1 - d / distance_m` by its closest point.

A vertex is a Hash with the string keys `"x"`, `"y"` and `"z"` in metres, as a
point in a document is written. Raises `ArgumentError` when the query is built
if there is no vertex, a coordinate is not finite, or a vertex has no `"x"`,
`"y"` or `"z"`; `TypeError` if a vertex is not a Hash or a coordinate is not a
number.

### Geo3dPolygonQuery

```ruby
Laurus::Geo3dPolygonQuery.within_polygon(field, exterior, holes: nil)
```

Polygon search over a 3D ECEF point field, as `geo3d_polygon` in the
[query DSL](../concepts/query_dsl.md). Returns documents whose point's direction
from the Earth's centre is inside the exterior ring and outside every hole,
whatever its height: a point on the exterior is inside, a point on the edge of a
hole is outside. Each edge is the plane through the centre and its two vertices,
so a polygon may cross the antimeridian or hold a pole (see
[Geo3d concepts](../concepts/geo3d.md)). Every hit scores 1.0.

A vertex is a Hash with the string keys `"x"`, `"y"` and `"z"` in metres, as a
point in a document is written; `holes:` is an Array of rings, and `nil` means
no holes. A ring is closed if its last vertex is not its first, and the polygon
has to lie within a hemisphere. Raises `ArgumentError` when the query is built
if a coordinate is not finite, a vertex is the centre, a ring has fewer than 3
distinct directions, the polygon is not within a hemisphere, or a vertex has no
`"x"`, `"y"` or `"z"`; `TypeError` if a vertex is not a Hash or a coordinate is
not a number.

### BooleanQuery

```ruby
bq = Laurus::BooleanQuery.new
bq.must(query)
bq.should(query)
bq.must_not(query)
```

Compound boolean query. `must` clauses all have to match; `must_not` clauses must not match. `should` clauses contribute to scoring; at least one of them must match if there are no `must` clauses.

### SpanQuery

```ruby
# Single term
Laurus::SpanQuery.term(field, term)

# Near: terms within slop positions
Laurus::SpanQuery.near(field, terms, slop: 0, ordered: true)

# Near with nested SpanQuery clauses
Laurus::SpanQuery.near_spans(field, clauses, slop: 0, ordered: true)

# Containing: big span contains little span
Laurus::SpanQuery.containing(field, big, little)

# Within: include span within exclude span at max distance
Laurus::SpanQuery.within(field, include_span, exclude_span, distance)
```

Positional / proximity span queries. `near` takes an Array of term Strings, while `near_spans` takes an Array of `SpanQuery` objects for nested expressions.

### VectorQuery

```ruby
Laurus::VectorQuery.new(field, vector)
```

Approximate nearest-neighbor search using a pre-computed embedding vector. `vector` is an Array of Floats, each finite and within the range of a 32-bit float; the search raises `ArgumentError` otherwise (Issue #1573). Its length must be the field's dimension, or the search raises `ArgumentError` as well, whatever the index holds (Issue #1575).

### VectorTextQuery

```ruby
Laurus::VectorTextQuery.new(field, text)
```

Converts `text` to an embedding at query time and runs vector search. Requires an embedder configured on the index.

---

## SearchRequest

Full-featured search request for advanced control.

```ruby
Laurus::SearchRequest.new(
  query: nil,
  lexical_query: nil,
  vector_query: nil,
  filter_query: nil,
  fusion: nil,
  limit: 10,
  offset: 0,
  highlight: nil,
  rescore: nil,
  group_by: nil,
  track_total_hits: nil,
  spell_correction: nil,
  sort_by: nil,
  distance: nil,
)
```

| Parameter | Description |
| :--- | :--- |
| `query:` | A DSL string or single query object. A DSL string can be combined with `vector_query:`: both are searched, and `vector_query:` is added to the DSL's vector part (fused by `fusion:`, `RRF(k: 60)` by default). Any other combination with `lexical_query:` / `vector_query:` raises `ArgumentError` (Issue #1372): write the lexical clauses in the DSL, or pass a query object as `lexical_query:` / `vector_query:` instead. A query object is checked as `lexical_query:` is. |
| `lexical_query:` | Lexical component for explicit hybrid search. Its fields must be lexical fields of the schema or `_id`; any other field, such as a typo or a vector field, raises `ArgumentError` (Issue #1635). |
| `vector_query:` | Vector component for explicit hybrid search. |
| `filter_query:` | Lexical filter applied after scoring. Its fields must be lexical fields of the schema or `_id`; any other field, such as a typo or a vector field, raises `ArgumentError` (Issue #1635). |
| `fusion:` | Fusion algorithm (`RRF` or `WeightedSum`). Defaults to `RRF(k: 60)` when both components are set. Anything else raises `TypeError` (`fusion must be a Laurus::RRF or a Laurus::WeightedSum`, Issue #1555). |
| `limit:` | Maximum number of results (default 10). |
| `offset:` | Pagination offset (default 0). |
| `highlight:` | Same Array-or-Hash shape as `Index#search`'s `highlight:` (Issue #1134). See [Highlighting](#highlighting). |
| `rescore:` | A `LateInteractionRescore` that reorders the top results of the request — lexical, vector, or hybrid (Issue #1351); any other value raises `TypeError`. See [LateInteractionRescore](#lateinteractionrescore). |
| `group_by:` | A `GroupBy` that groups the results of the request (Issue #1297); any other value raises `TypeError`. See [GroupBy](#groupby). |
| `track_total_hits:` | How many matches to count for the response's `total_hits` (Issue #1472), read as `Index#search`'s; see [Total hits](#total-hits). Another value raises `TypeError` or `ArgumentError` when the request is constructed. |
| `spell_correction:` | Corrects the spelling of `query:`, a DSL string, read as `Index#search`'s (Issue #1960); see [Spell correction](#spell-correction). A Hash it cannot read raises when the request is constructed. |
| `sort_by:` | A `SortBy` that orders the results of the request (Issue #2143); any other value raises `TypeError`. See [SortBy](#sortby). |
| `distance:` | A `DistanceFrom` that returns each result's distance from a point (Issue #2143); any other value raises `TypeError`. See [DistanceFrom](#distancefrom). |

---

## LateInteractionRescore

Late-interaction (ColBERT MaxSim) rescore of the top search results (Issue #1351). Pass it as `rescore:` to `Index#search` or `SearchRequest.new`.

```ruby
Laurus::LateInteractionRescore.new(field, query, window_size: nil)
```

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `field` | `String` | -- | A multi-vector field (`add_multi_vector_field`). |
| `query` | `String \| Array<Array<Numeric>>` | -- | Query text, embedded by the field's token-level embedder (a `"candle_colbert"` one), or the query's token vectors, computed with the same model as the documents' token vectors. Integer elements are accepted. |
| `window_size:` | `Integer \| nil` | `nil` (100) | How many top first-stage results to rescore, at most 10,000. `nil` keeps the default of 100. |

| Method | Description |
| :--- | :--- |
| `window_size -> Integer` | Return how many top results are rescored. |
| `inspect -> String` | Return a summary such as `LateInteractionRescore(field="tokens", window_size=100)`. |

The top `window_size` first-stage results are reordered by their MaxSim against the field, and a rescored result's `score` is its MaxSim. Results beyond the window keep their first-stage order and score, after the rescored ones. See [Vector Search → Late-Interaction Rescore](../concepts/search/vector_search.md#late-interaction-rescore) for the ordering rules and the similarity.

**Errors**: the constructor raises `TypeError` when `query` is neither a String nor an Array of numeric Arrays. The other values are checked by the engine when searching, which raises `ArgumentError` with a message containing `rescore: ...` when the field is unknown or not a multi-vector field, a text query is blank or the field has no token-level embedder, the query does not hold between 1 and 1,024 token vectors of the field's dimension, or `window_size` is not between 1 and 10,000.

```ruby
schema = Laurus::Schema.new
schema.add_text_field("title")
schema.add_multi_vector_field("tokens", 2, distance: "dot_product")

index = Laurus::Index.new(schema: schema)
index.put_document("a", { "title" => "rust", "tokens" => [[0.1, 0.0]] })
index.put_document("b", { "title" => "rust language", "tokens" => [[0.9, 0.2]] })
index.commit

rescore = Laurus::LateInteractionRescore.new("tokens", [[1.0, 0.0], [0.0, 1.0]], window_size: 50)
results = index.search("title:rust", rescore: rescore).results
results.map(&:id) # => ["b", "a"] -- "b" has MaxSim 1.1, "a" 0.1

# With a "candle_colbert" embedder on the field, the query can be text.
rescore = Laurus::LateInteractionRescore.new("body_colbert", "how do lifetimes work")
```

---

## GroupBy

Groups the search results by a field's value (Issue #1297), so that the chunks of one document do not fill the page. Pass it as `group_by:` to `Index#search`, `Index#search_batch` or `SearchRequest.new`.

```ruby
Laurus::GroupBy.new(field, group_size: 1)
```

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `field` | `String` | -- | `_id` (chunks added with `add_document` share their document's `_id`), or a single-valued, stored text, integer, float, boolean or datetime field with `doc_values` enabled (the defaults). |
| `group_size:` | `Integer` | `1` | How many hits each group keeps, the returned result included, `1..=100`. |

| Method | Description |
| :--- | :--- |
| `field -> String` | Return the grouping field. |
| `group_size -> Integer` | Return how many hits each group keeps. |
| `inspect -> String` | Return a summary such as `GroupBy(field="_id", group_size=2)`. |

Each returned `SearchResult` is then the best hit of a group: its `group_key` is the value the group shares and its `inner_hits` hold up to `group_size - 1` further hits of the group, in ranking order. `limit:` and `offset:` count groups. Grouping runs on the final ranking, after fusion and rescore, for lexical, vector and hybrid searches alike. See [Result Grouping](../concepts/search/result_grouping.md) for the ordering, the candidate pool and why a group can hold fewer than `group_size` hits.

**Errors**: the constructor raises `RangeError` for a negative `group_size:`. The other values are checked by the engine when searching, before any search runs, which raises `ArgumentError` with a message containing `group_by: ...` when the field is unknown, of another type, multi-valued, not stored or without `doc_values`, when `group_size` is not between 1 and 100, or when `offset + limit` exceeds 10,000.

```ruby
schema = Laurus::Schema.new
schema.add_text_field("body")

index = Laurus::Index.new(schema: schema)
index.add_document("manual", { "body" => "Lifetimes tie a reference to its owner." })
index.add_document("manual", { "body" => "Elided lifetimes follow three rules." })
index.add_document("faq", { "body" => "Why do lifetimes appear in signatures?" })
index.commit

results = index.search("body:lifetimes", group_by: Laurus::GroupBy.new("_id", group_size: 2)).results
results.map { |r| [r.group_key, r.inner_hits.map { |hit| hit.document["body"] }] }
# => [["faq", []], ["manual", ["Elided lifetimes follow three rules."]]]
```

---

## SortBy

Orders the search results by the value of a field, or by the distance of its points from a center, instead of by score (Issue #2143). Pass it as `sort_by:` to `Index#search`, `Index#search_batch` or `SearchRequest.new`.

```ruby
Laurus::SortBy.new(field, order: "asc", center: nil)
```

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `field` | `String` | -- | Without a `center:`, `_id` or a stored field that holds neither points nor vectors. With one, a stored Geo or Geo3d field. |
| `order:` | `String` | `"asc"` | `"asc"` (the nearest first with a `center:`) or `"desc"`, in any case. |
| `center:` | `Hash` | `nil` | The point to sort by the distance from, as a document has it, with String keys: `"lat"` and `"lon"` for a Geo field, `"x"`, `"y"` and `"z"` for a Geo3d one. |

| Method | Description |
| :--- | :--- |
| `field -> String` | Return the field to sort by. |
| `order -> String` | Return `"asc"` or `"desc"`. |
| `center -> Hash\|nil` | Return the point the distances are from. |
| `inspect -> String` | Return a summary such as `SortBy(field='year', order='asc', center=nil)`. |

A document without a value of the field comes last, in both orders.

With a `center:`, each `SearchResult` has its `distance` in meters. A document with several points counts with the closest, and one without a point comes last in both orders, without a distance. A search with a vector query is ordered by score and cannot be sorted. See [Sorting by Distance](../concepts/search/lexical_search.md#sorting-by-distance) for how the distance is measured, and for when a [`GeoNearestQuery`](#geonearestquery) is the better choice.

**Errors**: the constructor raises `ArgumentError` for another `order:` and for a `center:` that lacks a key or is out of range, and `TypeError` for a `center:` that is not a Hash or has a coordinate that is not a number. The field is checked by the engine when searching, before any search runs, which raises `ArgumentError` with a message containing `sort_by: ...` when it is unknown or not stored, holds points but no `center:` is given, or holds something else than the `center:` is for, and when the search has a vector query.

```ruby
schema = Laurus::Schema.new
schema.add_text_field("category")
schema.add_integer_field("opened")
schema.add_geo_field("location")

index = Laurus::Index.new(schema: schema)
index.put_document("ginza", { "category" => "cafe", "opened" => 2023, "location" => { "lat" => 35.6717, "lon" => 139.765 } })
index.put_document("ueno", { "category" => "cafe", "opened" => 2019, "location" => { "lat" => 35.7141, "lon" => 139.7774 } })
index.put_document("online", { "category" => "cafe", "opened" => 2021 })
index.put_document("marunouchi", { "category" => "cafe", "opened" => 2015, "location" => { "lat" => 35.682, "lon" => 139.765 } })
index.commit

# The nearest to Tokyo Station first.
tokyo_station = { "lat" => 35.6812, "lon" => 139.7671 }
nearest = Laurus::SortBy.new("location", center: tokyo_station)
index.search("category:cafe", sort_by: nearest).results.map { |r| [r.id, r.distance] }
# => [["marunouchi", 209.49688969506573], ["ginza", 1073.2472049841074], ["ueno", 3774.7006110803723], ["online", nil]]

# The newest first.
newest = Laurus::SortBy.new("opened", order: "desc")
index.search("category:cafe", sort_by: newest).results.map(&:id)
# => ["ginza", "online", "ueno", "marunouchi"]
```

---

## DistanceFrom

Returns with each search result the distance of a field's points from a center, in meters, as `SearchResult#distance` (Issue #2143). It does not order the results, and works with any search, one with a vector query included. Pass it as `distance:` to `Index#search`, `Index#search_batch` or `SearchRequest.new`.

```ruby
Laurus::DistanceFrom.new(field, center)
```

`field` is a stored Geo or Geo3d field, and `center` a point as [`SortBy`](#sortby) takes it, with the same errors. `field`, `center` and `inspect` return them as `SortBy`'s do. A `SortBy` with a `center:` returns its distances without a `DistanceFrom`; with both, the results have the distance that `DistanceFrom` asks for.

```ruby
# The index of the SortBy example: its results stay in the order of their scores.
from_station = Laurus::DistanceFrom.new("location", tokyo_station)
index.search("category:cafe", limit: 2, distance: from_station).results.map { |r| [r.id, r.distance] }
# => [["ginza", 1073.2472049841074], ["ueno", 3774.7006110803723]]
```

---

## SearchResponse

Returned by `Index#search`, and for each query by `Index#search_batch` (Issue #1472).

```ruby
response.results          # => Array          -- The page of results (SearchResult)
response.total_hits       # => TotalHits|nil  -- With track_total_hits:, the total hit count
response.spell_correction # => SpellCorrectionResult|nil -- With spell_correction:, what it found
```

`inspect` gives `SearchResponse(results=2, total_hits=TotalHits(value=3, relation='gte'))`.

### SpellCorrectionResult

What a search's spell correction found (Issue #1960), in `SearchResponse#spell_correction` when the search asked for a correction.

```ruby
correction.suggestions          # => Array          -- Each word checked, as a token of suggest, in query order
correction.collations           # => Array          -- The collations that found documents, best first, at most max_collations
correction.replaced             # => true|false     -- Whether the response's results and total are those of the first collation
```

Each collation is a Hash with String keys, `{"query" => String, "total_hits" => TotalHits|nil, "corrections" => [{"token", "start_offset", "end_offset", "word"}]}`: the query string with the corrections made, its total, counted as `track_total_hits:` asks and `nil` when it asks for none, and each word replaced, with its byte offsets in the query string and the suggestion that replaced it (Issue #1991). `suggestions` is empty when the search found enough documents not to ask, and `collations` when it did not ask or no collation tried found any. `inspect` gives `SpellCorrectionResult(suggestions=2, collations=1, replaced=true)`. See [Spell correction](#spell-correction) and [Results](../laurus/spelling_correction.md#results).

### TotalHits

```ruby
total.value    # => Integer -- The number of matching documents counted
total.relation # => String  -- "eq" when value is exact, "gte" when it is a lower bound
```

The relation is written as the HTTP gateway, MCP and the CLI write it. See [Total hits](#total-hits).

---

## SearchResult

One result of a search, an element of `SearchResponse#results`.

```ruby
result.id         # => String   -- External document identifier
result.score      # => Float    -- Relevance score
result.document   # => Hash|nil -- Retrieved field values, or nil if deleted
result.highlights # => Hash     -- Highlighted fragments per requested field
result.group_key  # => Object   -- With group_by:, the group's value
result.inner_hits # => Array    -- With group_by:, the group's next best hits
result.distance   # => Float|nil -- With distance:, or a sort_by: with a center, in meters
```

`highlights` maps each field named in `highlight:` to its highlighted fragments (best first); a field that did not highlight is absent from the Hash, and `highlights` is `{}` when `highlight:` was not requested. See [Highlighting](#highlighting).

With `group_by:`, `group_key` is the value the result's group shares (a String, Integer, Float, `true`/`false`, or a datetime as an RFC 3339 String; `nil` for a hit without a value) and `inner_hits` is an Array of the group's next best `SearchResult`s in ranking order, each with the same `group_key` and no inner hits of its own. An ungrouped search returns `nil` and `[]`. See [GroupBy](#groupby).

With `distance:`, or a `sort_by:` with a `center:`, `distance` is how far the closest point of the document is from the center, in meters, in the inner hits of a group too. It is `nil` for a document without a point, and when neither was given. See [DistanceFrom](#distancefrom) and [SortBy](#sortby).

---

## Fusion algorithms

### RRF

```ruby
Laurus::RRF.new(k: 60.0)
```

Reciprocal Rank Fusion. Merges lexical and vector result lists by rank position. `k` is a smoothing constant; higher values reduce the influence of top-ranked results. `k` must be finite and at least 0; the search raises `ArgumentError` otherwise (Issue #1540).

### WeightedSum

```ruby
Laurus::WeightedSum.new(lexical_weight: 0.5, vector_weight: 0.5)
```

Normalises both score lists independently, then combines them as `lexical_weight * lexical_score + vector_weight * vector_score`. Each weight must be in `[0.0, 1.0]`, and at least one greater than 0; the search raises `ArgumentError` otherwise instead of clamping them (Issue #1540).

---

## Text analysis

### SynonymDictionary

```ruby
dict = Laurus::SynonymDictionary.new
dict.add_synonym_group(["fast", "quick", "rapid"])
```

A dictionary of synonym groups. All terms in a group are treated as synonyms of each other.

### WhitespaceTokenizer

```ruby
tokenizer = Laurus::WhitespaceTokenizer.new
tokens = tokenizer.tokenize("hello world")
```

Splits text on whitespace boundaries and returns an Array of `Token` objects.

### SynonymGraphFilter

```ruby
filter = Laurus::SynonymGraphFilter.new(dictionary, keep_original: true, boost: 1.0)
expanded = filter.apply(tokens)
```

Token filter that expands tokens with their synonyms from a `SynonymDictionary`. `boost:` is the weight of each synonym, on its first word's token; the other words of a multi-word synonym keep `1`. The default `1.0` leaves the synonyms unweighted.

### Token

```ruby
token.text                # => String  -- The token text
token.position            # => Integer -- Position in the token stream
token.start_offset        # => Integer -- UTF-8 byte start offset in the original text
token.end_offset          # => Integer -- UTF-8 byte end offset in the original text
token.boost               # => Float   -- Score boost factor (1.0 = no adjustment)
token.stopped             # => Boolean -- Whether removed by a stop filter
token.position_increment  # => Integer -- Difference from the previous token's position
token.position_length     # => Integer -- Number of positions spanned
token.token_type          # => String or nil -- Token type, e.g. "alphanum"
```

The offsets count bytes, not characters; for non-ASCII text slice the bytes: `text.byteslice(token.start_offset...token.end_offset)`.

`token_type` is one of `"alphanum"`, `"num"`, `"cjk"`, `"katakana"`, `"hiragana"`, `"hangul"`, `"punctuation"`, `"whitespace"`, `"synonym"`, `"email"`, `"url"` and `"other"`, or `nil`. `SynonymGraphFilter#apply` keeps each token's offsets and type, and gives each synonym it inserts the type `"synonym"` and the offsets of the words it replaces.

---

## Field value types

Ruby values are automatically converted to Laurus `DataValue` types:

| Ruby type | Laurus type | Notes |
| :--- | :--- | :--- |
| `nil` | `Null` | |
| `true` / `false` | `Bool` | |
| `Integer` | `Int64` | |
| `Float` | `Float64` | |
| `String` | `Text` | |
| `Array` of `Integer` | `Int64Array` | Multi-valued integer field; vector fields cast the array to `f32`. An empty `Array` is an empty `Int64Array` |
| `Array` of numerics | `Float64Array` | Multi-valued float field (integers widened); vector fields cast the array to `f32` |
| `Array` of numeric `Array`s | `VectorArray` | Token vectors of a multi-vector field (`add_multi_vector_field`), one `Array` per token, each of the field's dimension (Issue #1351). `Integer` elements are accepted; any other element, such as `true` or a `String`, raises `TypeError`. Not returned by `get_documents` or search results |
| `Hash` with `"lat"`, `"lon"` | `Geo` | Two `Float` values |
| `Hash` with `"x"`, `"y"`, `"z"` | `GeoEcef` | Three `Float` values, meters (3D ECEF Cartesian) |
| `Array` of `Hash` with `"lat"`, `"lon"` | `GeoArray` | Requires `multi_valued: true` on the field |
| `Array` of `Hash` with `"x"`, `"y"`, `"z"` | `GeoEcefArray` | Requires `multi_valued: true` on the field |
| `Time` / `String` responding to `iso8601` | `DateTime` | Converted via `iso8601` |
| `Array` containing `Time` (or other objects responding to `iso8601`) | `DateTimeArray` | Each element parsed as RFC 3339 (objects responding to `iso8601` are converted first); a non-datetime element raises `ArgumentError`. Requires `multi_valued: true` on the field |
| `Array` of `String` | `DateTimeArray` or `TextArray` | A `DateTimeArray` when every element parses as RFC 3339, a `TextArray` otherwise (Issue #1175; read back as an Array of Strings). Requires `multi_valued: true` on the field. On a declared multi-valued `Bytes` field, the same Array of base64 Strings is instead decoded element-wise (Issue #1176) |
| `Array` of `true` / `false` | `BoolArray` | All elements must be `true` or `false`; a mixed Array such as `[true, 1]` raises `TypeError`. Requires `multi_valued: true` on the field |
