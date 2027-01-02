# API Reference

## Index

The primary entry point. Wraps the Laurus search engine.

```python
class Index:
    def __init__(
        self,
        path: str | None = None,
        schema: Schema | None = None,
        wal_sync_policy: WalSyncPolicy | None = None,
        commit_policy: CommitPolicy | None = None,
        query_cache_limits: QueryCacheLimits | None = None,
    ) -> None: ...
```

### Constructor

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `path` | `str \| None` | `None` | Directory path for persistent storage. `None` creates an in-memory index. When given, the directory follows the `<path>/schema.toml` + `<path>/store/` layout `laurus-cli create index`/`--index-dir` uses, so an index built here can also be opened by the CLI (and vice versa). See below. |
| `schema` | `Schema \| None` | `None` | Schema definition. Only meaningful when *creating* a new file-backed index (or an in-memory one); must be omitted (`None`) when reopening an existing file-backed index — the persisted schema is loaded instead. An empty schema is used when omitted for a new index. |
| `wal_sync_policy` | `WalSyncPolicy \| None` | `None` | WAL durability policy. `None` keeps the default per-record `fsync`. See [WAL sync policy / durability](#wal-sync-policy--durability). |
| `commit_policy` | `CommitPolicy \| None` | `None` | Auto-commit policy. `None` keeps the default manual commit (no auto-commit). See [Commit policy / auto-commit](#commit-policy--auto-commit). |
| `query_cache_limits` | `QueryCacheLimits \| None` | `None` | Limits of the memory that the query caches take. `None` keeps the defaults. See [Query cache limits](#query-cache-limits). |

**Creating vs. reopening a file-backed index** (`path` given): if `<path>/schema.toml` does not yet exist, this call **creates** a new index and persists `schema` (or an empty schema, if omitted) to it. If `<path>/schema.toml` already exists, this call **reopens** the index — `schema` must be omitted, or a `ValueError` is raised (it would be ambiguous which schema should win). A `ValueError` is also raised if `path` contains an index in the layout used before this convention was introduced (segment files directly under `path`, no `schema.toml`), and if `path` has a `store/` but no `schema.toml` (Issue #1560): the `store/` may hold the documents of an earlier index, so nothing is written or removed. Restore `schema.toml` to open that index, or remove `store/` to create a new one. A version older than this check opened such a `store/` as the new index's storage and served its documents. If another call (in this process or another) is creating or opening an index at `path` at the same moment, a `RuntimeError` is raised at once instead of waiting; try again once it has finished (Issue #1665).

### Methods

| Method | Description |
| :--- | :--- |
| `put_document(id, doc)` | Upsert a document. Replaces all existing versions with the same ID. |
| `add_document(id, doc)` | Append a document chunk without removing existing versions. |
| `put_documents(docs)` | Batched upsert. `docs` is an iterable of `(id, dict)` pairs, applied in order with one WAL fsync per batch (duplicate ids dedup, last wins). Fails fast at the first bad entry; the applied prefix is not rolled back. A document the engine rejects raises the exception `put_document` raises for it (`ValueError` for a caller's mistake such as a reserved field name), with a message naming its position and id: `batch ingest failed at doc 1 (id 'b') after 1 documents were applied: ...` (Issue #1627). A pair that is not a `(str, dict)` tuple raises `TypeError` (`ValueError` for a tuple that does not hold two elements), and a document whose content cannot be converted raises what `put_document` raises for it, each with the position in front of the message: `documents[1]: ...` (Issue #1630). |
| `add_documents(docs)` | Batched chunk append. Like `put_documents`, errors included, but repeated ids accumulate as separate versions. |
| `get_documents(id) -> list[dict]` | Return all stored versions for the given ID. |
| `delete_documents(id)` | Delete all versions for the given ID. |
| `commit()` | Flush buffered writes and make all pending changes searchable. |
| `flush_wal()` | Force a durable WAL barrier. See [WAL sync policy / durability](#wal-sync-policy--durability). |
| `search(query, *, limit=10, offset=0, highlight=None, rescore=None, group_by=None, track_total_hits=None, spell_correction=None, sort_by=None, distance=None) -> SearchResponse` | Execute a search query and return a [`SearchResponse`](#searchresponse) with the page of results in `results`. `track_total_hits` asks for the total hit count (Issue #1472); see [Total hits](#total-hits). `rescore` takes a [`LateInteractionRescore`](#lateinteractionrescore) that reorders the top results by late interaction over a multi-vector field (Issue #1351). `group_by` takes a [`GroupBy`](#groupby) that groups the results by a field's value (Issue #1297); `limit` and `offset` then count groups. `spell_correction` corrects the spelling of the query string when the search finds few documents (Issue #1960); see [Spell correction](#spell-correction). `sort_by` takes a [`SortBy`](#sortby) that orders the results by a field's value or by distance, and `distance` a [`DistanceFrom`](#distancefrom) that returns each result's distance from a point (Issue #2143). When `query` is a `SearchRequest`, the request's own `rescore`, `group_by`, `track_total_hits`, `spell_correction`, `sort_by` and `distance` are used and these keywords are ignored. |
| `search_batch(queries, *, limit=10, offset=0, highlight=None, group_by=None, track_total_hits=None, spell_correction=None, sort_by=None, distance=None) -> list[SearchResponse]` | Execute multiple independent searches in one call. Each query is dispatched in parallel on the underlying tokio runtime. `responses[i]` is the [`SearchResponse`](#searchresponse) of `queries[i]`, with its own `total_hits` and `spell_correction`. Empty input returns `[]`. `highlight`, `group_by`, `track_total_hits`, `spell_correction`, `sort_by` and `distance` apply identically to every query in the batch, except that a `SearchRequest` element uses its own. There is no `rescore` keyword; pass a `SearchRequest` with `rescore=` for each query that needs one. A query that cannot be converted or that the engine rejects raises the exception `search` raises for it, with the query's position in front of the message: `queries[1]: ...` (Issue #1627). |
| `stats() -> dict` | Return index statistics (`document_count`, `vector_fields`). |
| `suggest(field, text, *, num_sug=None, suggest_mode=None, ...) -> dict` | Suggest spelling corrections for each word of a text from the terms of an indexed Text field (Issue #1945). See [Spelling suggestions](#spelling-suggestions). |
| `suggest_phrase(field, text, *, size=None, smoothing=None, ...) -> dict` | Suggest corrections of a whole text from a field of shingles, as Elasticsearch's phrase suggester does (Issue #2004). See [Phrase suggestions](#phrase-suggestions). |

### `search` query argument

The `query` parameter accepts any of the following:

- A **DSL string** (e.g. `"title:hello"`, `"embedding:\"memory safety\""`)
- A **lexical query object** (`TermQuery`, `PhraseQuery`, `BooleanQuery`, …)
- A **vector query object** (`VectorQuery`, `VectorTextQuery`)
- A **`SearchRequest`** for full control

The same value kinds are accepted as the elements of `search_batch`'s `queries` list — DSL strings, query objects, and `SearchRequest` instances may be mixed within a single batch.

### Total hits

`search`, `search_batch` and `SearchRequest` take `track_total_hits` (Issue #1472), which asks for the number of matching documents in the response's `total_hits`, as the HTTP gateway's `"track_total_hits"` does:

| Value | Counts |
| :--- | :--- |
| `None` or `False` (the default) | Nothing: `total_hits` is `None`. |
| An `int` from 1 up | Exactly while fewer match. Once the count reaches it, `total_hits` is that number with the relation `"gte"`. |
| `True` | Every match. |

Counting has a cost: until the count reaches the threshold, a search cannot skip the documents block-max pruning would skip. What a total counts for vector, hybrid and grouped searches is the engine's; see [Total hits](../laurus/engine.md#total-hits). `0` raises `ValueError` from the engine (`track_total_hits must count at least 1 match, got UpTo(0)`), a negative `int` or one above `u64::MAX` raises `ValueError`, and a value of another type (`"1000"`, `1.5`) raises `TypeError` (`track_total_hits must be True, False or an integer from 0 to 18446744073709551615, got '1000'`). `True` is read as every match, not as the `int` 1.

Over five documents that match `body:rust`:

```python
response = index.search("body:rust", limit=2, track_total_hits=3)
print(len(response.results))  # 2
print(response.total_hits)    # TotalHits(value=3, relation='gte')

response = index.search("body:rust", limit=2, track_total_hits=True)
print(response.total_hits)    # TotalHits(value=5, relation='eq')

print(index.search("body:rust", limit=2).total_hits)  # None
```

### Highlighting

`search`/`search_batch`'s `highlight` parameter (Issue #1134) requests highlighted fragments per field on each hit's `SearchResult.highlights`. It accepts:

- A **list of field names**: `highlight=["body"]`
- A **dict** with a required `"fields"` key plus any of the optional `HighlightConfig` knobs: `max_fragments`, `fragment_size`, `tag`, `css_class`, `require_field_match`, `max_analyzed_chars`, `return_entire_field_if_no_highlight` — e.g. `highlight={"fields": ["body"], "tag": "em", "max_fragments": 2}`

```python
results = index.search("body:rust", highlight=["body"]).results
print(results[0].highlights)  # {"body": ["<mark>Rust</mark> is a systems programming language."]}
```

Highlighting follows the query passed to `search`/`search_batch` (or `SearchRequest.query`/`lexical_query` — see below), and only `stored: true` text fields can be highlighted; a field that is absent, not stored, or not text is silently skipped. Omitting `highlight` leaves every result's `highlights` empty. The same `highlight=` keyword is also accepted by `SearchRequest`.

### Spelling suggestions

`suggest(field, text, ...)` suggests spelling corrections for each word of a text from the terms of an indexed Text field, as Elasticsearch's term suggester does (Issue #1945). The text is analyzed with the field's analyzer, and every token is checked on one snapshot of the committed index; see [Suggestions for a Text](../laurus/spelling_correction.md#suggestions-for-a-text). Over the four chunks of the [HTTP gateway's grouping example](../laurus-server/http_gateway.md#search-with-grouping):

```python
index.suggest("body", "Rust ownrship ruls")
# {'tokens': [{'field': 'body', 'token': 'rust', 'start_offset': 0, 'end_offset': 4, 'suggestions': []}, {'field': 'body', 'token': 'ownrship', 'start_offset': 5, 'end_offset': 13, 'suggestions': [{'word': 'ownership', 'score': 0.875, 'freq': 1}]}, {'field': 'body', 'token': 'ruls', 'start_offset': 14, 'end_offset': 18, 'suggestions': [{'word': 'rules', 'score': 0.75, 'freq': 1}, {'word': 'rust', 'score': 0.5, 'freq': 3}]}]}
```

The result has one entry per token, in the order the analyzer gives them: the field (Issue #1960), the token as analyzed, its byte offsets in the text (in UTF-8) and its suggestions, best first, each with its word, score and document frequency. A token without suggestions has an empty list: "rust" is in the index, so in the default mode it gets none. A token is never its own suggestion.

The keyword arguments are the settings of `SuggestRequest`, described under [The Request](../laurus/spelling_correction.md#the-request); one left out, or `None`, keeps its default:

| Keyword | Default | Description |
| :--- | :--- | :--- |
| `num_sug` | `5` | The most suggestions per token, 1 or more |
| `suggest_mode` | `"when_not_in_index"` | When a token gets suggestions: `"when_not_in_index"` (only a token no document holds), `"more_popular"` (only words more documents hold than hold the token) or `"always"`, in any ASCII case |
| `max_edits` | `2` | The most edits between a suggestion and the token, 1 or 2 |
| `min_prefix` | `1` | How many leading code points a suggestion shares with the token |
| `max_inspections` | `5` | How many candidates are kept for each suggestion asked for, 1 or more |
| `accuracy` | `0.5` | The least score of a suggestion, by the string distance (`1 - edits / length` by default) |
| `threshold_frequency` | `0` | How many documents a suggestion must be in: from 1 up, a whole number it must be in more than; below 1, a fraction of the documents |
| `min_query_length` | `4` | The shortest token, in code points, that gets suggestions |
| `max_query_length` | no limit | The longest token, in code points, that gets suggestions, at least `min_query_length` |
| `max_query_frequency` | `0.01` | The most documents that can hold a token that gets suggestions: from 1 up, a whole number; below 1, a fraction of the documents |
| `comparator` | `"noisy_channel"` | The order of the suggestions: `"noisy_channel"` (by a noisy-channel score of the document frequency and the edits), `"score"` (by score, then document frequency; Lucene's default) or `"frequency"` (by document frequency, then score) |
| `string_distance` | `"internal"` | The string distance that scores the candidates (Issue #1994): `"internal"` (`1 - edits / length`, the length being the shorter in code points), `"damerau_levenshtein"` (the same values), `"levenshtein"` (`1 - edits / length`, the length being the longer in UTF-16 code units, a swap two edits), `"jaro_winkler"` or `"ngram"`, as Elasticsearch's `string_distance`, in any ASCII case |

A field that is not an indexed Text field, a setting out of range, and a mode, comparator or string distance name laurus does not read raise `ValueError`:

```python
index.suggest("body", "ruls", suggest_mode="missing")
# ValueError: Invalid argument: unknown suggest mode "missing", expected one of: when_not_in_index, more_popular, always
```

A count that is negative or past 4294967295 raises `OverflowError`, as the server reads the counts as 32-bit; a count that is not an `int`, and a keyword the method does not take, raise `TypeError`.

### Phrase suggestions

`suggest_phrase(field, text, ...)` suggests corrections of a whole text, as Elasticsearch's phrase suggester does (Issue #2004). Each word's candidates come from the terms of an indexed Text field, and each combination of them is scored by how likely each word was written for its candidate and how likely the candidates follow each other in the field, so that of two candidates the one that fits the next word wins; see [Phrase Suggestions](../laurus/spelling_correction.md#phrase-suggestions). The field must be analyzed with a `shingle` filter that emits unigrams, so that its terms hold the words and their runs of 2 to 3 words; index the text a second time in that field. With the HTTP gateway's [phrase suggestion example](../laurus-server/http_gateway.md#phrase-suggestions):

```python
schema = laurus.Schema()
schema.add_analyzer("words", {"type": "regex"}, token_filters=[{"type": "lowercase"}])
schema.add_analyzer(
    "shingles",
    {"type": "regex"},
    token_filters=[
        {"type": "lowercase"},
        {"type": "shingle", "min_shingle_size": 2, "max_shingle_size": 3},
    ],
)
schema.add_text_field("title", analyzer="words")
schema.add_text_field("title_shingles", analyzer="shingles", stored=False)
schema.set_default_fields(["title"])
index = laurus.Index(schema=schema)
titles = ["noble warriors", "nobel prize", "ball game", "bell tower", "bell tower", "bell tower"]
for i, title in enumerate(titles, start=1):
    index.put_document(str(i), {"title": title, "title_shingles": title})
index.commit()

index.suggest_phrase(
    "title_shingles", "noble prize", suggest_mode="always", pre_tag="<em>", post_tag="</em>"
)
# {'suggestions': [{'text': 'nobel prize', 'score': 0.2738218307495117, 'highlighted': '<em>nobel</em> prize'}]}
index.suggest_phrase("title_shingles", "noble prize", suggest_mode="always", confidence=0)
# {'suggestions': [{'text': 'nobel prize', 'score': 0.2738218307495117, 'highlighted': None}, {'text': 'noble prize', 'score': 0.06113471835851669, 'highlighted': None}]}
```

"noble prize" is a real-word error: "noble" is a word the field holds, so it gets candidates only with `suggest_mode="always"`. The result has the suggestions, best first, each with its text (the analyzed words, joined by spaces), its score, and its `highlighted` text, with each run of changed words between `pre_tag` and `post_tag` (`None` without them). Only those that score above the text as written times `confidence` (1.0 by default) are returned; with a `confidence` of 0, the text as written follows. In the default mode a word the field lacks gets candidates: `index.suggest_phrase("title_shingles", "nobl prize")` gives "nobel prize", then "noble prize".

The keyword arguments are the settings of `PhraseSuggestRequest`, described under [The Phrase Request](../laurus/spelling_correction.md#the-phrase-request); one left out, or `None`, keeps its default:

| Keyword | Default | Description |
| :--- | :--- | :--- |
| `size` | `5` | The most suggestions returned, 1 to 100 |
| `gram_size` | the field's shingle filter's `max_shingle_size`, else `1` | The largest n-gram scored, 1 or more |
| `real_word_error_likelihood` | `0.95` | The channel score of a word kept as written, above 0 |
| `confidence` | `1.0` | A suggestion must score above the text as written times this, 0 or more; `0` returns the best suggestions whatever they score |
| `max_errors` | `0.5` | The most words a suggestion changes, above 0: from 1, a number; below 1, a share of the words, at least 1 |
| `separator` | `" "` | What joins an n-gram's words in the field's terms: the shingle filter's `token_separator`, not empty |
| `token_limit` | `10` | A text of this many words or more gets no suggestion, 1 to 1000 |
| `smoothing` | stupid backoff, `0.4` | How an n-gram the field holds rarely or never gets a probability: a dict with exactly one of the keys `"stupid_backoff"` (`{"discount": 0.4}`), `"laplace"` (`{"alpha": 0.5}`) and `"linear_interpolation"` (`{"trigram_lambda": 0.6, "bigram_lambda": 0.3, "unigram_lambda": 0.1}`). A `discount` or `alpha` left out keeps the value shown; the three lambdas are required and must sum to 1 |
| `pre_tag`, `post_tag` | none | The tags around each run of changed words in a suggestion's `highlighted`, both or neither |
| `num_sug` | `5` | The most candidates per word, 1 or more |
| `suggest_mode` | `"when_not_in_index"` | When a word gets candidates, as for `suggest`. A word the field holds gets none in `"when_not_in_index"`, so a real-word error needs `"always"` |
| `comparator` | `"score"` | The order of a word's candidates before the most promising are kept: `"score"`, `"noisy_channel"` or `"frequency"` |
| `max_edits`, `min_prefix`, `max_inspections`, `accuracy`, `threshold_frequency`, `min_query_length`, `max_query_length`, `max_query_frequency`, `string_distance` | as for `suggest` | The candidates' checker, with the same types |
| `readings` | `False` | Also offer each word the terms of the field that read as it does, for a Japanese word typed with the wrong kanji for its reading; the field must record readings (Issue #2019; [Reading Candidates](../laurus/spelling_correction.md#reading-candidates)) |

A field that is not an indexed Text field, a setting out of range, a mode, comparator or string distance name laurus does not read, a `pre_tag` without a `post_tag` or the reverse, and a malformed `smoothing` raise `ValueError`, the last naming the key; a `smoothing` or a model's value that is not a dict, or a number of the wrong type, raises `TypeError`. Counts are read as `suggest` reads them:

```python
index.suggest_phrase("title_shingles", "nobl prize", smoothing={"laplace": {}, "stupid_backoff": {}})
# ValueError: smoothing must have exactly one of 'stupid_backoff', 'laplace' and 'linear_interpolation'
index.suggest_phrase("title_shingles", "nobl prize", smoothing={"laplace": {"beta": 1}})
# ValueError: smoothing['laplace']: unknown key 'beta', expected one of alpha
index.suggest_phrase("title_shingles", "nobl prize", size=0)
# ValueError: Invalid argument: suggest_phrase: size must be 1 to 100, got 0
```

### Spell correction

`search`, `search_batch` and `SearchRequest` take `spell_correction` (Issue #1960), which corrects the spelling of the query string when the search finds few documents, as Solr's spell-check component with collation does: each word gets suggestions, their combinations make up collations, best first, and the collations are searched. See [Spell Correction in a Search](../laurus/spelling_correction.md#spell-correction-in-a-search). It is a dict with any of the keys of the HTTP gateway's `"spell_correction"`; one left out, or `None`, keeps its default, and `{}` corrects with the defaults:

| Key | Default | Description |
| :--- | :--- | :--- |
| `field` | the schema's first default field | Where a word of the query with no field is checked: an indexed Text field |
| `suggest_below` | `10` | The words get suggestions when the search's total is below this; `0` never asks |
| `replace_below` | `0` | When the search's total is below this and a collation finds documents, the response's results and total are those of the first collation found |
| `max_collations` | `1` | The most collations returned, each one that found documents, 1 or more |
| `max_collation_tries` | `1` | How many combinations of the suggestions are taken, best first, to find the collations, 1 or more and at most the engine's limit (100 by default); each that changes the query string is searched. More combinations need `num_sug` above 1 |
| `break_words` | `False` | Whether a word is also split into two terms of its field ("icecream" into "ice cream", a phrase in the collation), as Solr's `WordBreakSolrSpellChecker` does (Issue #1998; [Word Breaks](../laurus/spelling_correction.md#word-breaks)) |
| `combine_words` | `False` | Whether two adjacent words are also joined into one term of their field ("ice cream" into "icecream") (Issue #1998) |
| `language_model` | none: Solr's order | Order the collations to try by an n-gram language model over a field of shingles (Issue #2004; [Ordering by a Language Model](../laurus/spelling_correction.md#ordering-by-a-language-model)): a dict with `field`, required, the indexed Text field of shingles whose n-grams are counted, and `smoothing` (as for [`suggest_phrase`](#phrase-suggestions)), `real_word_error_likelihood` (`0.95`), `max_errors` (a number from 1, a share of the query's words below; every word by default), `gram_size` (the field's shingle filter's `max_shingle_size`, 1 without one), `separator` (`" "`) and `confidence` (Issue #2019: a collation is tried only when it scores above the query as written times it; no bound by default, 1 with `readings`), each left out or `None` for its default |
| `readings` | `False` | With a `language_model`, also suggest each word the terms of its field that read as it does, for a Japanese word typed with the wrong kanji for its reading; the field must record readings (Issue #2019; [Reading Candidates](../laurus/spelling_correction.md#reading-candidates)) |
| `num_sug` | `1` | The most suggestions per word, 1 or more. In `"always"` mode a word the index holds is its own first suggestion, before these |
| `suggest_mode`, `max_edits`, `min_prefix`, `max_inspections`, `accuracy`, `threshold_frequency`, `min_query_length`, `max_query_length`, `max_query_frequency`, `comparator`, `string_distance` | as for `suggest` | The settings of [`suggest`](#spelling-suggestions), with the same types |

The query must be a DSL string; a query object raises `ValueError` from the engine. Over the four chunks of the suggestions' example:

```python
response = index.search(
    "body:ownrship body:ruls",
    spell_correction={"replace_below": 1},
    track_total_hits=True,
)
correction = response.spell_correction
print(correction.collations)
# [{'query': 'body:ownership body:rules', 'total_hits': TotalHits(value=1, relation='eq'), 'corrections': [{'token': 'ownrship', 'start_offset': 5, 'end_offset': 13, 'word': 'ownership'}, {'token': 'ruls', 'start_offset': 19, 'end_offset': 23, 'word': 'rules'}]}]
print(correction.replaced)              # True
print([r.id for r in response.results]) # ['manual']
print(correction.suggestions[1])
# {'field': 'body', 'token': 'ruls', 'start_offset': 19, 'end_offset': 23, 'suggestions': [{'word': 'rules', 'score': 0.75, 'freq': 1}]}
print(correction)                       # SpellCorrectionResult(suggestions=2, collations=1, replaced=True)
```

The query finds no document, so each word gets suggestions, with its byte offsets in the query string. The collation finds one, and `replace_below` 1 makes its results the response's. Each collation is a dict with the corrected `query`, its `total_hits`, counted as `track_total_hits` asks (`None` when it asks for none), and the `corrections` that make it up. `response.spell_correction` is a [`SpellCorrectionResult`](#spellcorrectionresult), and `None` when the search did not ask. `search_batch` corrects each query string; a `SearchRequest` element uses its own.

With `num_sug` 2, "ruls" gets "rules" and "rust", and both combinations find documents (Issue #1991):

```python
several = index.search(
    "body:ownrship body:ruls",
    spell_correction={"num_sug": 2, "max_collation_tries": 4, "max_collations": 3},
)
print([c["query"] for c in several.spell_correction.collations])
# ['body:ownership body:rules', 'body:ownership body:rust']
```

`language_model` tries the collations in the order of an n-gram language model over a field of shingles, instead of Solr's (Issue #2004). Over the index of [Phrase suggestions](#phrase-suggestions), "bxll" gets "bell", in three documents, before "ball", in one, so Solr's order tries "bell game" first; the field of shingles holds "ball game", so the model tries it first:

```python
correction = {"num_sug": 2, "max_collations": 2, "max_collation_tries": 2}
plain = index.search("bxll game", spell_correction=correction)
print([c["query"] for c in plain.spell_correction.collations])
# ['bell game', 'ball game']
modeled = index.search(
    "bxll game",
    spell_correction={**correction, "language_model": {"field": "title_shingles"}},
)
print([c["query"] for c in modeled.spell_correction.collations])
# ['ball game', 'bell game']
```

A value that is not a dict raises `TypeError` and a key it does not take `ValueError`. A value of the wrong type raises `TypeError` (`OverflowError` for an `int` out of range), its message naming the key as `spell_correction['num_sug']`, or as `spell_correction['language_model']['field']` within the language model, whose `field` left out raises `ValueError`. The counts are read as `suggest` reads them, and `suggest_below` and `replace_below` take an `int` from 0 to `u64::MAX`. The engine's checks raise `ValueError`:

```python
index.search("body:ownrship", spell_correction={"size": 3})
# ValueError: spell_correction: unknown key 'size', expected one of field, suggest_below, replace_below, num_sug, suggest_mode, max_edits, min_prefix, max_inspections, accuracy, threshold_frequency, min_query_length, max_query_length, max_query_frequency, comparator, max_collations, max_collation_tries, string_distance, break_words, combine_words, language_model, readings
index.search("body:ownrship", spell_correction={"num_sug": 0})
# ValueError: Invalid argument: spell_correction: num_sug must be 1 or more, got 0
```

### WAL sync policy / durability

For a persistent index, every write is appended to a write-ahead log (WAL).
By default **every** write waits for an `fsync` of its record, so it is fully
durable as soon as the call returns. The constructor accepts an optional
`wal_sync_policy` to trade some durability for higher write throughput, and
`flush_wal()` forces a durable barrier on demand.

```python
class WalSyncPolicy:
    @staticmethod
    def per_record() -> WalSyncPolicy: ...
    @staticmethod
    def group(
        max_records: int | None = None,
        max_bytes: int | None = None,
        max_interval_ms: int | None = None,
    ) -> WalSyncPolicy: ...
```

| Constructor | Description |
| :--- | :--- |
| `WalSyncPolicy.per_record()` | Default. Every write is `fsync`ed before it returns; writes that wait at the same time share one `fsync`. |
| `WalSyncPolicy.group(...)` | Group commit. Batches `fsync` across writes. |

`group()` parameters (all keyword-friendly, `None` keeps the default):

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `max_records` | `1024` | Flush once this many records have accumulated. |
| `max_bytes` | `1048576` (1 MiB) | Flush once this many unsynced bytes have accumulated. |
| `max_interval_ms` | `None` | Optional periodic flush timer (milliseconds). `None` disables the timer. `0` runs no timer but syncs every append. |

With group commit the WAL is flushed when **either** `max_records` or
`max_bytes` is reached, and always at `commit()`. A crash can lose up to the
last unsynced batch — the same trade-off as SQLite's `synchronous = NORMAL`.
Call `flush_wal()` to force everything written so far to disk without a full
`commit()`.

| Method | Description |
| :--- | :--- |
| `flush_wal()` | Force a durable WAL barrier now. Synchronous; returns `None`. |

```python
import laurus

# Opt into group commit with a 1-second periodic flush timer.
policy = laurus.WalSyncPolicy.group(max_records=4096, max_interval_ms=1000)
index = laurus.Index(path="./myindex", wal_sync_policy=policy)

for i in range(10_000):
    index.put_document(f"doc{i}", {"title": f"Document {i}"})

# Force a durable barrier without committing yet.
index.flush_wal()

index.commit()  # also flushes the WAL
```

Omit `wal_sync_policy` (or pass `WalSyncPolicy.per_record()`) to keep the
default, fully durable behaviour.

### Commit policy / auto-commit

A commit materializes buffered writes into the stores and makes all pending
changes searchable. By default an `Index` never auto-commits, so the caller
drives every `commit()` explicitly. The constructor accepts an optional
`commit_policy` to instead let the engine auto-commit after a fixed number of
applied documents, or at least once every fixed time interval.

```python
class CommitPolicy:
    @staticmethod
    def manual() -> CommitPolicy: ...
    @staticmethod
    def every_docs(n: int) -> CommitPolicy: ...
    @staticmethod
    def interval_ms(ms: int) -> CommitPolicy: ...
```

| Constructor | Description |
| :--- | :--- |
| `CommitPolicy.manual()` | Default. No auto-commit; the caller drives every `commit()`. |
| `CommitPolicy.every_docs(n)` | Auto-commit after every `n` applied documents. |
| `CommitPolicy.interval_ms(ms)` | Auto-commit at least every `ms` milliseconds via a background timer (default: none). `0` disables auto-commit. Native-only; a no-op on wasm. |

`every_docs(n)` counts applied documents across both singular (`put_document`,
`add_document`) and batch (`put_documents`, `add_documents`) ingest, and
auto-commits after every `n` documents — including *within* a single batch.
`every_docs(0)` is valid and disables auto-commit, making it equivalent to
`manual()`.

`interval_ms(ms)` is the time-based counterpart of `every_docs(n)`: a
background timer commits at least every `ms` milliseconds, so a trailing
partial batch is committed even while ingestion is idle. This factory is
**native-only** — on wasm there are no background threads, so the engine treats
it as a **no-op**: the value still constructs, but no timed commit happens under
WebAssembly.

`commit_policy` is orthogonal to `wal_sync_policy`: `wal_sync_policy` governs
WAL `fsync` durability, whereas `commit_policy` governs when the stores
materialize pending changes into searchable state. Setting one does not affect
the other.

```python
import laurus

# Auto-commit after every 100 applied documents.
index = laurus.Index(
    path="./myindex",
    commit_policy=laurus.CommitPolicy.every_docs(100),
)

for i in range(1_000):
    index.put_document(f"doc{i}", {"title": f"Document {i}"})
# The engine has already committed 10 times (once per 100 documents).
```

Omit `commit_policy` (or pass `CommitPolicy.manual()`) to keep the default,
manual-commit behaviour.

### Query cache limits

Searches keep what they read and compute, so that later searches need not do it
again. `query_cache_limits` limits the memory that this takes, in bytes. Each limit
covers the whole index, however many segments it has (Issue #2105).

```python
class QueryCacheLimits:
    def __init__(
        self,
        max_cache_memory: int | None = None,
        max_filter_cache_memory: int | None = None,
    ) -> None: ...
```

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `max_cache_memory` | `None` (512 MiB) | Memory that the posting lists and the statistics of the terms searched may take. See [Posting Cache](../concepts/search/lexical_search.md#posting-cache) for when to raise it. |
| `max_filter_cache_memory` | `None` (128 MiB) | Memory that the documents filters match may take. See [Filter Result Cache](../concepts/search/lexical_search.md#filter-result-cache) for how many filters fit. |

A limit left out keeps its default. `0` turns the caches off: searches find the
same documents, but read and compute everything each time. No memory is reserved
up front. The limits are not stored in the index, so pass them each time you
open it. `reload()` keeps them.

A negative number raises `OverflowError`. Both limits can be read back as
attributes of the same names.

```python
import laurus

# Up to 1 GiB of posting lists and term statistics.
limits = laurus.QueryCacheLimits(max_cache_memory=1024 * 1024 * 1024)
index = laurus.Index(path="./myindex", query_cache_limits=limits)

print(limits)
# QueryCacheLimits(max_cache_memory=1073741824, max_filter_cache_memory=134217728)
```

---

## Schema

Defines the fields and index types for an `Index`.

```python
class Schema:
    def __init__(self) -> None: ...
```

### Field methods

| Method | Description |
| :--- | :--- |
| `add_text_field(name, *, stored=True, indexed=True, term_vectors=True, doc_values=True, multi_valued=False, position_increment_gap=100, analyzer=None, highlight_offsets=False, readings=False)` | Full-text field (inverted index, BM25). `term_vectors` controls whether term positions are stored, read by phrase and span queries. `doc_values` controls whether the value is also copied into DocValues, the column-oriented store sort/facet/aggregation read from (Issue #1047); takes effect only when `stored=True`. Set `multi_valued=True` to accept a `list[str]` (Issue #1175): a term query matches if any element contains the term, a phrase query never spans two elements unless its slop reaches `position_increment_gap` (default 100; `0` numbers the elements as if concatenated), and values are read back as a `list[str]`. `analyzer` accepts a built-in name (`"standard"`, `"english"`, `"keyword"`, `"simple"`, `"noop"`, or any custom name registered via `add_analyzer`) or a dict configuring a parameterised preset such as `{"language": "japanese", "mode": "normal", "dict": "/var/lib/lindera/ipadic"}`. The bare string `"japanese"` is rejected because the preset requires a Lindera dictionary path. Set `highlight_offsets=True` to store the field's tokens for highlighting (Issue #1879): a search then highlights the field without analyzing each hit's text again. It takes effect only when the field is indexed and stored. Set `readings=True` to record how the field's terms are read (Issue #2019), so that spell correction can suggest the terms that read as a typed word does; the analyzer has to give readings (the Japanese preset dict, or a `lindera` tokenizer, with `"reading"`), and it takes effect only when the field is indexed. |
| `add_integer_field(name, *, stored=True, indexed=True, multi_valued=False, doc_values=True)` | 64-bit integer field. Set `multi_valued=True` to accept arrays of integers (range queries match if any value satisfies the predicate). See `doc_values` above. |
| `add_float_field(name, *, stored=True, indexed=True, multi_valued=False, doc_values=True)` | 64-bit float field. Set `multi_valued=True` to accept arrays of floats (range queries match if any value satisfies the predicate). See `doc_values` above. |
| `add_boolean_field(name, *, stored=True, indexed=True, multi_valued=False, doc_values=True)` | Boolean field. Set `multi_valued=True` to accept a `list[bool]` (a term query such as `flags:true` matches if any element equals the value; values are read back as a `list[bool]`). See `doc_values` above. |
| `add_bytes_field(name, *, stored=True, multi_valued=False)` | Raw bytes field. No `doc_values` option: a `Bytes` value is never written to DocValues regardless. Set `multi_valued=True` to accept a `list[bytes]` (Issue #1176); `Bytes` is never indexed, so unlike every other `multi_valued` option this has no query-matching semantics — it only governs the stored shape and ingestion arity. Values are read back as a `list[bytes]` (MIME is not preserved). |
| `add_geo_field(name, *, stored=True, indexed=True, multi_valued=False, doc_values=True)` | Geographic coordinate field (lat/lon). A value is a dict `{"lat": ..., "lon": ...}`. Set `multi_valued=True` to accept a list of them (distance / bounding-box queries match if any point satisfies the predicate; values are read back as a list of dicts). See `doc_values` above. |
| `add_geo3d_field(name, *, stored=True, indexed=True, multi_valued=False, doc_values=True)` | 3D ECEF Cartesian point field (x, y, z in metres). A value is a dict `{"x": ..., "y": ..., "z": ...}`. Set `multi_valued=True` to accept a list of them (distance / bounding-box / nearest queries match if any point satisfies the predicate; values are read back as a list of dicts). See [Geo3d concepts](../concepts/geo3d.md) and `doc_values` above. |
| `add_datetime_field(name, *, stored=True, indexed=True, multi_valued=False, doc_values=True)` | UTC datetime field. Set `multi_valued=True` to accept a list of `datetime.datetime` / `str` values (range queries match if any instant satisfies the predicate; values are read back as a `list[str]` of RFC 3339 strings in UTC). See `doc_values` above. |
| `add_hnsw_field(name, dimension, *, distance="cosine", m=16, ef_construction=200, quantizer=None, subvector_count=None, rerank_storage=None, embedder=None, pq_codebook_path=None, base_weight=1.0)` | HNSW approximate nearest-neighbor vector field. `base_weight` sets this field's relative scoring priority when searched alongside other vector fields (Issue #1084); see [Vector Search → Weights](../concepts/search/vector_search.md#weights). |
| `add_flat_field(name, dimension, *, distance="cosine", quantizer=None, embedder=None, base_weight=1.0)` | Flat (brute-force) vector field. |
| `add_ivf_field(name, dimension, *, distance="cosine", n_clusters=100, n_probe=1, quantizer=None, embedder=None, base_weight=1.0)` | IVF approximate nearest-neighbor vector field. |
| `add_multi_vector_field(name, dimension, *, distance="cosine", storage="f32", embedder=None, pool_factor=1)` | Multi-vector field holding a variable number of token vectors per document (e.g. ColBERT embeddings), read only by the [late-interaction rescore](#lateinteractionrescore) (Issue #1351). It has no ANN index and is not a vector-search target. `distance` must be `"cosine"` (default; vectors are L2-normalized when written) or `"dot_product"`, and `dimension` must be greater than 0; both are checked here and raise `ValueError`. `storage` sets the on-disk element kind of the token vectors — `"f32"` (default; exact), `"f16"` (2x smaller), `"int8"` (~4x smaller, lossy quantization), or `"binary"` (32x smaller, 1 bit per element; requires `"cosine"`); an unrecognized value, or `"binary"` with `"dot_product"`, also raises `ValueError`. `pool_factor` keeps about `1 / pool_factor` of each document's token vectors by averaging similar ones at index time (`1`, the default, keeps them all; `0` raises `ValueError`); see [Token pooling](../concepts/indexing/vector_indexing.md#token-pooling). `embedder` names a token-level embedder (`"candle_colbert"`, see [Embedder types](#embedder-types)) that embeds text values and the text query of a rescore. A document gives the field a list of float lists (see [Field value types](#field-value-types)) or, with `embedder`, text. The token vectors live only in the vector store: `get_documents` and search results do not return them. See [Multi-Vector Fields](../concepts/schema_and_fields.md#multi-vector-fields). |

**Vector quantization & rerank storage** (HNSW fields; `quantizer` also on Flat and IVF fields):

- `quantizer` — `"scalar_8bit"` (default, 4× compression), `"float16"` (IEEE 754 half precision, 2× compression, nothing to train; Issue #623) or `"product_quantization"` for higher compression. Product quantization requires `subvector_count` (must divide `dimension`). `add_flat_field` and `add_ivf_field` accept `"scalar_8bit"` and `"float16"`; `"product_quantization"` is HNSW-only and raises `ValueError` there.
- `rerank_storage` — set to `"f32"` to write a full-precision `*.hnsw.f32` sidecar enabling exact Stage-2 rerank; omit to keep the int8-only segment.
- `pq_codebook_path` — storage-relative file name of a shared PQ codebook (Issue #631), trained once via the `laurus train pq-codebook` CLI command. Only meaningful with `quantizer="product_quantization"`; commits then encode against the pre-trained codebook instead of re-training k-means per segment. Omit to keep per-segment training.

Every `add_*_field` method above raises `ValueError` when `name` starts with `_` (other than `_id`) or holds `:`, and adds nothing. A schema loaded with `from_toml` / `from_toml_file` keeps accepting such a field, so a persisted schema still loads; creating a new `Index` from it raises `ValueError`. Opening an existing index whose schema, or whose segments, hold a field name with `:` raises `ValueError` as well. See [Field Naming](../laurus-cli/schema_format.md#field-naming).

### Other methods

| Method | Description |
| :--- | :--- |
| `add_embedder(name, config)` | Register a named embedder definition. `config` is a dict with a `"type"` key (see below), read with the same rules as the schema TOML's `[embedders]` table. A `config` that is not a dict, or has a missing or unknown `"type"` or a missing required key, raises `ValueError` (`invalid embedder config: ...`). |
| `add_analyzer(name, tokenizer, *, char_filters=None, token_filters=None)` | Register a custom analyzer definition. `tokenizer` is required; `char_filters`/`token_filters` are optional lists of dicts. Each dict uses the same `{"type": "..."}` shape as the schema TOML/JSON format (see below). A name reserved for a built-in analyzer (`standard`, `keyword`, `english`, `simple`, `noop`) raises `ValueError`, and so does creating a new `Index` from a schema that defines one (e.g. loaded with `from_toml`). Semantic validity (e.g. a malformed regex) is checked when the schema is used to build an `Index`, not here. |
| `analyzer_names()` | Return the names of custom analyzers registered via `add_analyzer` or loaded from TOML. |
| `Schema.from_toml(toml_str)` *(static)* | Parse a schema from a TOML string, in the same format `laurus-cli create index --schema` accepts. |
| `Schema.from_toml_file(path)` *(static)* | Load a schema from a TOML file (`path` accepts `str` or `os.PathLike`). |
| `to_toml()` | Serialize this schema to a TOML string in the same format `laurus-cli` accepts. |
| `to_toml_file(path)` | Write this schema to a TOML file. |
| `set_default_fields(fields)` | Set default search fields (list of strings). |
| `set_dynamic_field_policy(policy)` | Set how undeclared fields are handled. `policy` is `"strict"`, `"dynamic"` (default), or `"ignore"`. See notes below. |
| `dynamic_field_policy()` | Return the current policy as a lowercase string. |
| `field_names()` | Return all field names. |

A key the schema format does not declare raises `ValueError` naming the key, instead of a setting that silently keeps its default (Issue #1700): in an `add_analyzer` component (also one that takes no parameters, such as `{"type": "lowercase", "words": ["the"]}`), in an `add_embedder` `config`, in the `analyzer` dict of `add_text_field`, and in the TOML of `from_toml` / `from_toml_file`, as in ``invalid tokenizer: unknown field `gap` ...``. The `analyzer` dict is read the way the schema TOML reads it, so a value of the wrong type in it, such as a numeric `mode`, raises `ValueError` as well (it raised `TypeError` before).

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

`"candle_colbert"` is a token-level embedder: it produces one vector per token and serves only a multi-vector field (`add_multi_vector_field`). It also takes the optional keys `"revision"` (branch, tag, or commit of the model repository), `"query_maxlen"`, and `"doc_maxlen"`; see [Schema Format Reference → Embedders](../laurus-cli/schema_format.md#embedders) for their defaults.

```python
schema = laurus.Schema()
schema.add_text_field("body")
schema.add_embedder("colbert", {"type": "candle_colbert", "model": "colbert-ir/colbertv2.0"})
schema.add_multi_vector_field("body_colbert", dimension=128, embedder="colbert")
```

### Analyzer components

Used by `add_analyzer(name, tokenizer, *, char_filters=None, token_filters=None)`
and by the `[analyzers.<name>]` TOML section. `tokenizer` is a single dict;
`char_filters`/`token_filters` are lists of dicts, applied in list order.

See [Schema Format Reference → Analyzers](../laurus-cli/schema_format.md#analyzers) for the canonical description of each component.

**Tokenizers** (`tokenizer`, exactly one):

| `"type"` | Required keys | Optional keys |
| :--- | :--- | :--- |
| `"whitespace"` | -- | -- |
| `"unicode_word"` | -- | -- |
| `"regex"` | -- | `"pattern"` (default `\w+`), `"gaps"` (default `false`) |
| `"ngram"` | `"min_gram"`, `"max_gram"` | -- |
| `"lindera"` | `"mode"`, `"dict"` | `"user_dict"`, `"reading"` |
| `"whole"` | -- | -- |

**Char filters** (`char_filters`, applied to raw text before tokenization):

| `"type"` | Required keys | Optional keys |
| :--- | :--- | :--- |
| `"unicode_normalization"` | `"form"` (`"nfc"`/`"nfd"`/`"nfkc"`/`"nfkd"`) | -- |
| `"pattern_replace"` | `"pattern"`, `"replacement"` | -- |
| `"mapping"` | `"mapping"` (dict of string replacements) | -- |
| `"japanese_iteration_mark"` | -- | `"kanji"` (default `true`), `"kana"` (default `true`) |

**Token filters** (`token_filters`, applied to the token stream after tokenization):

| `"type"` | Required keys | Optional keys |
| :--- | :--- | :--- |
| `"lowercase"` | -- | -- |
| `"stop"` | -- | `"words"` (default: English stop words), `"remove_stopped"` (default `true`; `false` marks stop words for a later `"shingle"`, Issue #2004) |
| `"stem"` | -- | `"stem_type"` (`"porter"`/`"simple"`/`"identity"`) |
| `"boost"` | `"boost"` | -- |
| `"limit"` | `"limit"` | -- |
| `"strip"` | -- | -- |
| `"remove_empty"` | -- | -- |
| `"flatten_graph"` | -- | -- |
| `"shingle"` | -- | `"min_shingle_size"`, `"max_shingle_size"`, `"output_unigrams"`, `"output_unigrams_if_no_shingles"`, `"token_separator"`, `"filler_token"` (Issue #2004; see the [schema format](../laurus-cli/schema_format.md#token-filters)) |

```python
schema = laurus.Schema()
schema.add_analyzer(
    "ja_ipadic",
    {"type": "lindera", "mode": "normal", "dict": "/var/lib/lindera/ipadic"},
    char_filters=[
        {"type": "unicode_normalization", "form": "nfkc"},
        {"type": "japanese_iteration_mark"},
    ],
    token_filters=[{"type": "lowercase"}],
)
schema.add_text_field("title", analyzer="ja_ipadic")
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

```python
TermQuery(field: str, term: str)
```

Matches documents containing the exact term in the given field.

### PhraseQuery

```python
PhraseQuery(field: str, terms: list[str])
```

Matches documents containing the terms in order.

### FuzzyQuery

```python
FuzzyQuery(field: str, term: str, *, max_edits: int = 2)
```

Approximate match allowing up to `max_edits` edit-distance errors. `max_edits` is keyword-only.

### WildcardQuery

```python
WildcardQuery(field: str, pattern: str)
```

Pattern match. `*` matches any sequence of characters, `?` matches any single character, line breaks included. A backslash takes the next character literally, so `r"te\*"` matches `te*`.

### NumericRangeQuery

```python
NumericRangeQuery(field: str, *, min: int | float | None = None, max: int | float | None = None)
```

Matches numeric values in the range `[min, max]`. Pass `None` (or omit) for
an open bound. `min` and `max` are keyword-only. The numeric type (integer or
float) is inferred from the Python type of `min`/`max`. A bound compares as a
number, so `max=float("inf")` finds what `max=None` finds; a
`float("nan")` bound would match nothing, so the search raises `ValueError`.
A bound that cannot be read as a number of the range's type, such as a
`str` next to a number or an `int` too large for a signed 64-bit integer,
raises `ValueError` when the query is built.

### DateTimeRangeQuery

```python
DateTimeRangeQuery(
    field: str, *,
    min: str | datetime.datetime | datetime.date | None = None,
    max: str | datetime.datetime | datetime.date | None = None,
)
```

Matches `DateTime` values in the range `[min, max]` (both bounds inclusive).
Pass `None` (or omit) for an open bound; `min` and `max` are keyword-only. A
bound is a `str` literal in any form the query DSL accepts — RFC 3339
(`"2024-01-01T09:00:00+09:00"`, normalized to UTC), naive
`"YYYY-MM-DDTHH:MM:SS[.fff]"` (UTC), or `"YYYY-MM-DD"` (midnight UTC) — or a
`datetime.datetime` / `datetime.date`, converted via `isoformat()` (a naive
`datetime` is UTC). A malformed bound raises `ValueError` at construction.
Usable anywhere a query object is accepted (`Index.search`, `BooleanQuery`,
`SearchRequest`), e.g.
`index.search(laurus.DateTimeRangeQuery("created_at", min="2024-01-01", max="2024-12-31"))`.

### GeoDistanceQuery

```python
GeoDistanceQuery.within_radius(
    field: str, lat: float, lon: float, distance_m: float,
)
```

Geo-distance (radius) search. Returns documents whose `(lat, lon)` coordinate
is within `distance_m` metres of the given point.

### GeoBoundingBoxQuery

```python
GeoBoundingBoxQuery.within_bounding_box(
    field: str,
    min_lat: float, min_lon: float,
    max_lat: float, max_lon: float,
)
```

Geo bounding-box search. Returns documents whose `(lat, lon)` coordinate lies
inside the axis-aligned `[min_lat, max_lat] × [min_lon, max_lon]` rectangle.

With `min_lon > max_lon` the box crosses the antimeridian (±180°): it runs east
from `min_lon` through ±180° to `max_lon`, as in GeoJSON (RFC 7946). An edge on
exactly ±180° also matches points stored with the other sign.

### GeoNearestQuery

```python
GeoNearestQuery.k_nearest(
    field: str, lat: float, lon: float, k: int,
    *,
    max_radius_m: float | None = None,
)
```

k-nearest-neighbour search over a `Geo` field, as `geo_nearest` in the
[query DSL](../concepts/query_dsl.md) (Issue #2142): the `k` documents closest
to `(lat, lon)`, of those that match the other clauses of the Boolean query it
is in ([which ones count](../concepts/search/lexical_search.md#geonearestquery)).
No document farther than `max_radius_m` metres matches. A hit `d` metres away
scores `1 / (1 + d / 1000)`.

Raises `ValueError` when the query is built if the latitude or longitude is out
of range.

```python
# The 10 cafes nearest to Tokyo Station, none farther than 5 km
q = laurus.BooleanQuery()
q.must(laurus.TermQuery("category", "cafe"))
q.must(laurus.GeoNearestQuery.k_nearest(
    "location", 35.6812, 139.7671, 10, max_radius_m=5_000.0,
))
results = index.search(q, limit=10).results
```

### GeoPolygonQuery

```python
GeoPolygonQuery.within_polygon(
    field: str,
    exterior: list[dict],
    holes: list[list[dict]] | None = None,
)
```

Polygon search over a `Geo` field, as `geo_polygon` in the
[query DSL](../concepts/query_dsl.md). Returns documents with a point inside
the exterior ring and outside every hole: a point on the exterior is inside, a
point on the edge of a hole is outside. Every hit scores 1.0.

A vertex is a dict with the keys `"lat"` and `"lon"`, as every binding takes a
keyed vertex; a `(lat, lon)` tuple is not a vertex. A ring is closed if its last
vertex is not its first. An edge takes the shorter way between its two vertices
(their longitudes differ by 180° or less), so a polygon may cross the
antimeridian.

Raises `ValueError` when the query is built if a vertex is not a point, a ring
has fewer than 3 distinct vertices, a latitude or longitude is out of range, an
edge spans exactly 180° of longitude, or a ring goes around a pole.

```python
q = laurus.GeoPolygonQuery.within_polygon(
    "location",
    [{"lat": 35.0, "lon": 139.0}, {"lat": 35.0, "lon": 140.0},
     {"lat": 36.0, "lon": 140.0}, {"lat": 36.0, "lon": 139.0}],
    holes=[[{"lat": 35.4, "lon": 139.4}, {"lat": 35.4, "lon": 139.6},
            {"lat": 35.6, "lon": 139.6}, {"lat": 35.6, "lon": 139.4}]],
)
results = index.search(q, limit=10).results
```

### GeoPolylineQuery

```python
GeoPolylineQuery.within_distance(
    field: str, vertices: list[dict], distance_m: float,
)
```

Distance-to-polyline search over a `Geo` field, as `geo_polyline` in the
[query DSL](../concepts/query_dsl.md). Returns documents with a point within
`distance_m` metres of the polyline, along the surface (radius 6,371,000 m, as
`GeoDistanceQuery`). Each edge is the shorter great-circle arc between its two
vertices; one vertex is a point. A hit scores `1 - d / distance_m` by its
closest point.

Vertices are given as for `GeoPolygonQuery`. Raises `ValueError` when the query
is built if a vertex is not a point, there is no vertex, a latitude or
longitude is out of range, or an edge joins two antipodal points (or points
within about 640 m of them); add a vertex between them.

```python
q = laurus.GeoPolylineQuery.within_distance(
    "location",
    [{"lat": 35.68, "lon": 139.76}, {"lat": 35.71, "lon": 139.81}],
    1000.0,
)
```

### Geo3dDistanceQuery

```python
Geo3dDistanceQuery.within_sphere(
    field: str, x: float, y: float, z: float, distance_m: float,
)
```

Sphere search over a 3D ECEF point field. Returns documents whose `(x, y, z)`
coordinate is within `distance_m` metres of the centre. See
[Geo3d concepts](../concepts/geo3d.md) for ECEF theory.

### Geo3dBoundingBoxQuery

```python
Geo3dBoundingBoxQuery.within_box(
    field: str,
    min_x: float, min_y: float, min_z: float,
    max_x: float, max_y: float, max_z: float,
)
```

Axis-aligned 3D bounding-box search. Returns documents whose ECEF point lies
inside `[min_x, max_x] × [min_y, max_y] × [min_z, max_z]`.

### Geo3dNearestQuery

```python
Geo3dNearestQuery.k_nearest(
    field: str,
    x: float, y: float, z: float,
    k: int,
    *,
    max_radius_m: float | None = None,
)
```

k-nearest-neighbour search over a 3D ECEF point field: the `k` documents
closest to `(x, y, z)`, of those that match the other clauses of the Boolean
query it is in ([which ones count](../concepts/search/lexical_search.md#geonearestquery)).
No document farther than `max_radius_m` metres matches.

### Geo3dPolylineQuery

```python
Geo3dPolylineQuery.within_distance(
    field: str, vertices: list[dict], distance_m: float,
)
```

Distance-to-polyline search over a 3D ECEF point field, as `geo3d_polyline` in
the [query DSL](../concepts/query_dsl.md). Returns documents whose point is
within `distance_m` metres of the polyline. Each edge is the straight segment
between its two vertices, a chord below the surface (see
[Geo3d concepts](../concepts/geo3d.md)); one vertex is a point. A hit scores
`1 - d / distance_m` by its closest point.

A vertex is a dict with the keys `"x"`, `"y"` and `"z"` in metres; an
`(x, y, z)` tuple is not a vertex. Raises
`ValueError` when the query is built if a vertex is not a point, there is no
vertex, or a coordinate is not finite.

```python
q = laurus.Geo3dPolylineQuery.within_distance(
    "position",
    [{"x": -3955182.0, "y": 3350553.0, "z": 3700276.0},
     {"x": -3961178.0, "y": 3346187.0, "z": 3702490.0}],
    500.0,
)
```

### Geo3dPolygonQuery

```python
Geo3dPolygonQuery.within_polygon(
    field: str,
    exterior: list[dict],
    holes: list[list[dict]] | None = None,
)
```

Polygon search over a 3D ECEF point field, as `geo3d_polygon` in the
[query DSL](../concepts/query_dsl.md). Returns documents whose point's direction
from the Earth's centre is inside the exterior ring and outside every hole,
whatever its height: a point on the exterior is inside, a point on the edge of a
hole is outside. Each edge is the plane through the centre and its two vertices,
so a polygon may cross the antimeridian or hold a pole (see
[Geo3d concepts](../concepts/geo3d.md)). Every hit scores 1.0.

A vertex is a dict with the keys `"x"`, `"y"` and `"z"` in metres; an
`(x, y, z)` tuple is not a vertex. A ring is closed if its last vertex is not
its first, and the polygon has to lie within a hemisphere. Raises `ValueError`
when the query is built if a vertex is not a point, a coordinate is not finite,
a vertex is the centre, a ring has fewer than 3 distinct directions, or the
polygon is not within a hemisphere.

```python
q = laurus.Geo3dPolygonQuery.within_polygon(
    "position",
    [{"x": -3947453.0, "y": 3431469.0, "z": 3637867.0},
     {"x": -4006739.0, "y": 3362054.0, "z": 3637867.0},
     {"x": -3957385.0, "y": 3320640.0, "z": 3728192.0},
     {"x": -3898829.0, "y": 3389200.0, "z": 3728192.0}],
)
results = index.search(q, limit=10).results
```

### BooleanQuery

```python
bq = BooleanQuery()
bq.must(query)
bq.should(query)
bq.must_not(query)
```

Compound boolean query. Construct with no arguments and add clauses one at a
time via the `must` / `should` / `must_not` methods. Each method accepts any
query object (including a nested `BooleanQuery`).

`must` clauses all have to match; `must_not` clauses must not match.
`should` clauses contribute to scoring; at least one of them must match if
there are no `must` clauses.

### SpanQuery

```python
# Single term
SpanQuery.term(field: str, term: str)

# Near: terms appearing within `slop` positions of each other
SpanQuery.near(field: str, terms: list[str], *, slop: int = 0, ordered: bool = True)

# Near with nested SpanQuery clauses
SpanQuery.near_spans(field: str, clauses: list[SpanQuery], *, slop: int = 0, ordered: bool = True)

# Containing: big span contains little span
SpanQuery.containing(field: str, big: SpanQuery, little: SpanQuery)

# Within: include span within exclude span at max distance
SpanQuery.within(field: str, include: SpanQuery, exclude: SpanQuery, distance: int)
```

Positional / proximity span queries. Construct via the static factory
methods. `near` takes a list of term strings, while `near_spans` takes a
list of `SpanQuery` objects for nested expressions. `slop` and `ordered`
are keyword-only.

### VectorQuery

```python
VectorQuery(field: str, vector: list[float])
```

Approximate nearest-neighbor search using a pre-computed embedding vector. Every component of `vector` must be finite and within the range of a 32-bit float; the search raises `ValueError` otherwise (Issue #1573). Its length must be the field's dimension, or the search raises `ValueError` as well, whatever the index holds (Issue #1575).

### VectorTextQuery

```python
VectorTextQuery(field: str, text: str)
```

Converts `text` to an embedding at query time and runs vector search. Requires an embedder configured on the index.

---

## SearchRequest

Full-featured search request for advanced control.

```python
class SearchRequest:
    def __init__(
        self,
        *,
        query=None,
        lexical_query=None,
        vector_query=None,
        filter_query=None,
        fusion=None,
        limit: int = 10,
        offset: int = 0,
        highlight=None,
        rescore: LateInteractionRescore | None = None,
        group_by: GroupBy | None = None,
        track_total_hits: int | bool | None = None,
        spell_correction: dict | None = None,
        sort_by: SortBy | None = None,
        distance: DistanceFrom | None = None,
    ) -> None: ...
```

| Parameter | Description |
| :--- | :--- |
| `query` | A DSL string or single query object. A DSL string can be combined with `vector_query`: both are searched, and `vector_query` is added to the DSL's vector part (fused by `fusion`, `RRF(k=60)` by default). Any other combination with `lexical_query` / `vector_query` raises `ValueError` (Issue #1372): write the lexical clauses in the DSL, or pass a query object as `lexical_query` / `vector_query` instead. A query object is checked as `lexical_query` is. |
| `lexical_query` | Lexical component for explicit hybrid search. Its fields must be lexical fields of the schema or `_id`; any other field, such as a typo or a vector field, raises `ValueError` (Issue #1635). |
| `vector_query` | Vector component for explicit hybrid search. |
| `filter_query` | Lexical filter applied after scoring. Its fields must be lexical fields of the schema or `_id`; any other field, such as a typo or a vector field, raises `ValueError` (Issue #1635). |
| `fusion` | Fusion algorithm (`RRF` or `WeightedSum`). Defaults to `RRF(k=60)` when both components are set. Anything else raises `TypeError` (`fusion must be a laurus.RRF or a laurus.WeightedSum`, Issue #1555). |
| `limit` | Maximum number of results (default 10). |
| `offset` | Pagination offset (default 0). |
| `highlight` | Same list-or-dict shape as `Index.search`'s `highlight` parameter (Issue #1134). See [Highlighting](#highlighting). |
| `rescore` | A [`LateInteractionRescore`](#lateinteractionrescore) applied to the top results of this request, whichever query shape is set (Issue #1351). It takes the place of `Index.search`'s `rescore` keyword, which is ignored when a `SearchRequest` is passed. |
| `group_by` | A [`GroupBy`](#groupby) grouping the results of this request (Issue #1297). It takes the place of the `group_by` keyword of `Index.search` and `Index.search_batch`, which is ignored when a `SearchRequest` is passed. |
| `track_total_hits` | How many matches to count for the response's `total_hits` (Issue #1472), read as `Index.search`'s; see [Total hits](#total-hits). It takes the place of the `track_total_hits` keyword of `Index.search` and `Index.search_batch`, which is ignored when a `SearchRequest` is passed. A value of another type raises `TypeError` or `ValueError` when the request is constructed. |
| `spell_correction` | Corrects the spelling of `query`, a DSL string, read as `Index.search`'s (Issue #1960); see [Spell correction](#spell-correction). It takes the place of the `spell_correction` keyword of `Index.search` and `Index.search_batch`, which is ignored when a `SearchRequest` is passed. A dict it cannot read raises when the request is constructed. |
| `sort_by` | A [`SortBy`](#sortby) that orders the results of this request (Issue #2143). It takes the place of the `sort_by` keyword of `Index.search` and `Index.search_batch`, which is ignored when a `SearchRequest` is passed. |
| `distance` | A [`DistanceFrom`](#distancefrom) that returns each result's distance from a point (Issue #2143). It takes the place of the `distance` keyword of `Index.search` and `Index.search_batch`, which is ignored when a `SearchRequest` is passed. |

---

## LateInteractionRescore

Late-interaction (ColBERT MaxSim) rescore of the top search results (Issue #1351). Pass it as `rescore=` to `Index.search` or `SearchRequest`.

```python
class LateInteractionRescore:
    def __init__(
        self,
        field: str,
        query: str | list[list[float]],
        *,
        window_size: int | None = None,
    ) -> None: ...

    @property
    def window_size(self) -> int: ...
```

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `field` | `str` | -- | A multi-vector field (see `add_multi_vector_field`). |
| `query` | `str \| list[list[float]]` | -- | The query text, embedded by the field's token-level embedder (a `"candle_colbert"` one), or the query's token vectors, computed with the same model as the documents' token vectors. Integers are accepted as vector elements. |
| `window_size` | `int \| None` | `None` (100) | How many top first-stage results to rescore, `1..=10,000`. Keyword-only. |

The `window_size` property returns the window the rescore uses (`100` when omitted).

The top `window_size` first-stage results — lexical, vector, or hybrid — are reordered by their MaxSim against the field, highest first, and a rescored result's `score` is its MaxSim. Window results without token vectors in the field follow in their first-stage order, and results beyond the window follow last, keeping their first-stage order and score. `offset` and `limit` are cut from this rescored ranking. See [Vector Search → Late-Interaction Rescore](../concepts/search/vector_search.md#late-interaction-rescore) for the ordering, similarity, and cost details.

**Errors**:

- `TypeError` at construction when `query` is neither a `str` nor a list of lists, or a token vector holds a `bool` or `str`.
- `ValueError` (`Invalid argument: rescore: ...`) from `Index.search` for every other invalid value, checked before the search runs: `field` is not a multi-vector field, the query does not hold 1 to 1,024 vectors of the field's dimension with finite values, `window_size` is outside `1..=10,000`, or a text query is blank or the field has no token-level embedder.

```python
import laurus

schema = laurus.Schema()
schema.add_text_field("title")
schema.add_multi_vector_field("tokens", dimension=2, distance="dot_product")

index = laurus.Index(schema=schema)
index.put_document("a", {"title": "rust", "tokens": [[0.1, 0.0]]})
index.put_document("b", {"title": "rust language", "tokens": [[0.9, 0.2]]})
index.commit()

rescore = laurus.LateInteractionRescore("tokens", [[1.0, 0.0], [0.0, 1.0]], window_size=50)
results = index.search("title:rust", rescore=rescore).results  # "b" (MaxSim 1.1) before "a" (0.1)

# The same rescore inside a SearchRequest (also usable in search_batch)
request = laurus.SearchRequest(query="title:rust", rescore=rescore, limit=5)
results = index.search(request).results
```

With a `"candle_colbert"` embedder on the field, documents can give the field text and the query can be text too: `laurus.LateInteractionRescore("body_colbert", "how do lifetimes work")`.

---

## GroupBy

Groups the search results by a field's value (Issue #1297), so that the chunks of one document do not fill the page. Pass it as `group_by=` to `Index.search`, `Index.search_batch` or `SearchRequest`.

```python
class GroupBy:
    def __init__(self, field: str, *, group_size: int = 1) -> None: ...

    @property
    def field(self) -> str: ...
    @property
    def group_size(self) -> int: ...
```

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `field` | `str` | -- | `_id` (chunks added with `add_document` share their document's `_id`), or a single-valued, stored text, integer, float, boolean or datetime field with `doc_values` enabled (the defaults). |
| `group_size` | `int` | `1` | How many hits each group keeps, the returned result included, `1..=100`. Keyword-only. |

Each returned `SearchResult` is then the best hit of a group: its `group_key` is the value the group shares and its `inner_hits` hold up to `group_size - 1` further hits of the group, in ranking order. `limit` and `offset` count groups. Grouping runs on the final ranking, after fusion and rescore, for lexical, vector and hybrid searches alike. See [Result Grouping](../concepts/search/result_grouping.md) for the ordering, the candidate pool and why a group can hold fewer than `group_size` hits.

**Errors**:

- `TypeError` from `Index.search`, `Index.search_batch` and `SearchRequest` when `group_by` is not a `GroupBy`, and `OverflowError` at construction for a negative `group_size`.
- `ValueError` (`Invalid argument: group_by: ...`) from `Index.search` and `Index.search_batch`, checked before the search runs: `field` is unknown, of another type, multi-valued, not stored or without `doc_values`, `group_size` is outside `1..=100`, or `offset + limit` exceeds 10,000.

```python
import laurus

schema = laurus.Schema()
schema.add_text_field("body")

index = laurus.Index(schema=schema)
index.add_document("manual", {"body": "Lifetimes tie a reference to its owner."})
index.add_document("manual", {"body": "Elided lifetimes follow three rules."})
index.add_document("faq", {"body": "Why do lifetimes appear in signatures?"})
index.commit()

for result in index.search("body:lifetimes", group_by=laurus.GroupBy("_id", group_size=2)).results:
    print(result.group_key, [hit.document["body"] for hit in result.inner_hits])
# faq []
# manual ['Elided lifetimes follow three rules.']
```

---

## SortBy

Orders the search results by the value of a field, or by the distance of its points from a center, instead of by score (Issue #2143). Pass it as `sort_by=` to `Index.search`, `Index.search_batch` or `SearchRequest`.

```python
class SortBy:
    def __init__(self, field: str, *, order: str = "asc", center: dict | None = None) -> None: ...

    @property
    def field(self) -> str: ...
    @property
    def order(self) -> str: ...
    @property
    def center(self) -> dict | None: ...
```

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `field` | `str` | -- | Without a `center`, `_id` or a stored field that holds neither points nor vectors. With one, a stored `Geo` or `Geo3d` field. |
| `order` | `str` | `"asc"` | `"asc"` (the nearest first with a `center`) or `"desc"`, in any case. Keyword-only. |
| `center` | `dict \| None` | `None` | The point to sort by the distance from, as a document has it: `{"lat": ..., "lon": ...}` for a `Geo` field, `{"x": ..., "y": ..., "z": ...}` for a `Geo3d` one. Keyword-only. |

A document without a value of the field comes last, in both orders.

With a `center`, each `SearchResult` has its `distance` in meters. A document with several points counts with the closest, and one without a point comes last in both orders, without a distance. A search with a vector query is ordered by score and cannot be sorted. See [Sorting by Distance](../concepts/search/lexical_search.md#sorting-by-distance) for how the distance is measured, and for when a [`GeoNearestQuery`](#geonearestquery) is the better choice.

**Errors**:

- At construction, `ValueError` for another `order` and for a `center` that lacks a key, is out of range or has a coordinate that is not a number, and `TypeError` for a `center` that is not a dict.
- `TypeError` from `Index.search`, `Index.search_batch` and `SearchRequest` when `sort_by` is not a `SortBy`.
- `ValueError` (`Invalid argument: sort_by: ...`) from `Index.search` and `Index.search_batch`, checked before the search runs: `field` is unknown or not stored, holds points but no `center` is given, or holds something else than the `center` is for, or the search has a vector query.

```python
import laurus

schema = laurus.Schema()
schema.add_text_field("category")
schema.add_integer_field("opened")
schema.add_geo_field("location")

index = laurus.Index(schema=schema)
index.put_document("ginza", {"category": "cafe", "opened": 2023, "location": {"lat": 35.6717, "lon": 139.765}})
index.put_document("ueno", {"category": "cafe", "opened": 2019, "location": {"lat": 35.7141, "lon": 139.7774}})
index.put_document("online", {"category": "cafe", "opened": 2021})
index.put_document("marunouchi", {"category": "cafe", "opened": 2015, "location": {"lat": 35.682, "lon": 139.765}})
index.commit()

# The nearest to Tokyo Station first.
tokyo_station = {"lat": 35.6812, "lon": 139.7671}
nearest = laurus.SortBy("location", center=tokyo_station)
for result in index.search("category:cafe", sort_by=nearest).results:
    print(result.id, result.distance)
# marunouchi 209.49688969506573
# ginza 1073.2472049841074
# ueno 3774.7006110803723
# online None

# The newest first.
newest = laurus.SortBy("opened", order="desc")
print([result.id for result in index.search("category:cafe", sort_by=newest).results])
# ['ginza', 'online', 'ueno', 'marunouchi']
```

---

## DistanceFrom

Returns with each search result the distance of a field's points from a center, in meters, as `SearchResult.distance` (Issue #2143). It does not order the results, and works with any search, one with a vector query included. Pass it as `distance=` to `Index.search`, `Index.search_batch` or `SearchRequest`.

```python
class DistanceFrom:
    def __init__(self, field: str, center: dict) -> None: ...

    @property
    def field(self) -> str: ...
    @property
    def center(self) -> dict: ...
```

`field` is a stored `Geo` or `Geo3d` field, and `center` a point as [`SortBy`](#sortby) takes it, with the same errors. A `SortBy` with a `center` returns its distances without a `DistanceFrom`; with both, the results have the distance that `DistanceFrom` asks for.

```python
# The index of the SortBy example: its results stay in the order of their scores.
from_station = laurus.DistanceFrom("location", tokyo_station)
for result in index.search("category:cafe", limit=2, distance=from_station).results:
    print(result.id, result.distance)
# ginza 1073.2472049841074
# ueno 3774.7006110803723
```

---

## SearchResponse

Returned by `Index.search()`, and for each query by `Index.search_batch()` (Issue #1472).

```python
class SearchResponse:
    results: list[SearchResult]    # The page of results
    total_hits: TotalHits | None   # With track_total_hits, the total hit count
    spell_correction: SpellCorrectionResult | None  # With spell_correction, what it found
```

`repr` gives `SearchResponse(results=2, total_hits=TotalHits(value=3, relation='gte'))`.

### SpellCorrectionResult

What a search's spell correction found (Issue #1960), in `SearchResponse.spell_correction` when the search asked for a correction.

```python
class SpellCorrectionResult:
    suggestions: list[dict]  # Each word checked, as a token of suggest(), in query order
    collations: list[dict]   # The collations that found documents, best first, at most max_collations
    replaced: bool           # Whether the response's results and total are those of the first collation
```

Each collation is a dict `{"query": str, "total_hits": TotalHits | None, "corrections": [{"token", "start_offset", "end_offset", "word"}]}`: the query string with the corrections made, its total, counted as `track_total_hits` asks and `None` when it asks for none, and each word replaced, with its byte offsets in the query string and the suggestion that replaced it (Issue #1991). `suggestions` is empty when the search found enough documents not to ask, and `collations` when it did not ask or no collation tried found any. `repr` gives `SpellCorrectionResult(suggestions=2, collations=1, replaced=True)`. See [Spell correction](#spell-correction) and [Results](../laurus/spelling_correction.md#results).

### TotalHits

```python
class TotalHits:
    value: int     # The number of matching documents counted
    relation: str  # "eq" when value is exact, "gte" when it is a lower bound
```

The relation is written as the HTTP gateway, MCP and the CLI write it. See [Total hits](#total-hits).

---

## SearchResult

One result of a search, an element of `SearchResponse.results`.

```python
class SearchResult:
    id: str          # External document identifier
    score: float     # Relevance score
    document: dict | None  # Retrieved field values, or None if not stored
    highlights: dict[str, list[str]]  # Highlighted fragments per requested field
    group_key: str | int | float | bool | None  # With group_by, the group's value
    inner_hits: list[SearchResult]  # With group_by, the group's next best hits
    distance: float | None  # With distance, or a sort_by with a center, in meters
```

`highlights` maps each field named in `highlight` to its highlighted fragments (best first); a field that did not highlight is absent from the dict, and `highlights` is `{}` when `highlight` was not requested. See [Highlighting](#highlighting).

With `rescore`, a rescored result's `score` is its MaxSim, while results outside the rescore window keep their first-stage score. See [LateInteractionRescore](#lateinteractionrescore).

With `group_by`, `group_key` is the value the result's group shares (a datetime value as an RFC 3339 string; `None` for a hit without a value) and `inner_hits` holds the group's next best hits in ranking order, each with the same `group_key` and no inner hits of its own. An ungrouped search leaves `group_key` as `None` and `inner_hits` empty. See [GroupBy](#groupby).

With `distance`, or a `sort_by` with a `center`, `distance` is how far the closest point of the document is from the center, in meters, in the inner hits of a group too. It is `None` for a document without a point, and when neither was given. See [DistanceFrom](#distancefrom) and [SortBy](#sortby).

---

## Fusion algorithms

### RRF

```python
RRF(k: float = 60.0)
```

Reciprocal Rank Fusion. Merges lexical and vector result lists by rank position. `k` is a smoothing constant; higher values reduce the influence of top-ranked results. `k` must be finite and at least 0; the search raises `ValueError` otherwise (Issue #1540).

### WeightedSum

```python
WeightedSum(lexical_weight: float = 0.5, vector_weight: float = 0.5)
```

Normalises both score lists independently, then combines them as `lexical_weight * lexical_score + vector_weight * vector_score`. Each weight must be in `[0.0, 1.0]`, and at least one greater than 0; the search raises `ValueError` otherwise instead of clamping them (Issue #1540).

---

## Text analysis

### SynonymDictionary

```python
class SynonymDictionary:
    def __init__(self) -> None: ...
    def add_synonym_group(self, synonyms: list[str]) -> None: ...
```

### WhitespaceTokenizer

```python
class WhitespaceTokenizer:
    def __init__(self) -> None: ...
    def tokenize(self, text: str) -> list[Token]: ...
```

### SynonymGraphFilter

```python
class SynonymGraphFilter:
    def __init__(
        self,
        dictionary: SynonymDictionary,
        keep_original: bool = True,
        boost: float = 1.0,
    ) -> None: ...
    def apply(self, tokens: list[Token]) -> list[Token]: ...
```

`boost` is the weight of each synonym, on its first word's token; the other words of a multi-word synonym keep `1`. The default `1.0` leaves the synonyms unweighted.

### Token

```python
class Token:
    text: str
    position: int
    start_offset: int
    end_offset: int
    boost: float
    stopped: bool
    position_increment: int
    position_length: int
    token_type: str | None
```

`start_offset` and `end_offset` are UTF-8 byte offsets into the original text. For non-ASCII text they are not `str` indices; slice the encoded text instead: `text.encode()[tok.start_offset:tok.end_offset].decode()`.

`token_type` is one of `"alphanum"`, `"num"`, `"cjk"`, `"katakana"`, `"hiragana"`, `"hangul"`, `"punctuation"`, `"whitespace"`, `"synonym"`, `"email"`, `"url"` and `"other"`, or `None`. `SynonymGraphFilter.apply` keeps each token's offsets and type, and gives each synonym it inserts the type `"synonym"` and the offsets of the words it replaces.

---

## Field value types

Python values are automatically converted to Laurus `DataValue` types:

| Python type | Laurus type | Notes |
| :--- | :--- | :--- |
| `None` | `Null` | |
| `bool` | `Bool` | Checked before `int` |
| `int` | `Int64` | |
| `float` | `Float64` | |
| `str` | `Text` | |
| `bytes` | `Bytes` | |
| `list[bool]` | `BoolArray` | Multi-valued boolean field; checked before the `list[int]` rule because `bool` is a subclass of `int`. Requires `multi_valued=True` on the field |
| `list[bytes]` | `BytesArray` | Multi-valued bytes field (Issue #1176); each element takes the same direct-bytes path as a single `bytes` value, so MIME is always `None`. `Bytes` is never indexed, so this has no query-matching semantics — it only governs the stored shape. Requires `multi_valued=True` on the field |
| `list[int]` | `Int64Array` | Multi-valued integer field (a list of `bool` becomes a `BoolArray` instead, which a multi-valued Float / Integer field widens to 0/1 in the core); vector fields cast the list to `f32`. An empty list is an empty `Int64Array` |
| `list[float \| int]` | `Float64Array` | Multi-valued float field (integers widened); vector fields cast the list to `f32` |
| `list[list[float \| int]]` | `VectorArray` | Token vectors of a multi-vector field (Issue #1351), one inner list per token, e.g. `{"tokens": [[0.1, 0.2], [0.3, 0.4]]}`. Integers are widened; a `bool` or `str` element raises `TypeError`. The vectors' count and dimension are checked against the field when the document is written (`ValueError`, e.g. for ragged lists). Not returned by `get_documents` or search results |
| `{"lat": float, "lon": float}` | `Geo` | A dict with the keys `"lat"` and `"lon"`, as in the other bindings (Issue #1771); other keys are not read. Read back as the same dict |
| `{"x": float, "y": float, "z": float}` | `Geo3d` | A dict with the keys `"x"`, `"y"` and `"z"` (ECEF Cartesian, metres), used when `"lat"` and `"lon"` are not both there. Read back as the same dict |
| `list[{"lat", "lon"}]` | `GeoArray` | List of `Geo` dicts; requires `multi_valued=True` on the field |
| `list[{"x", "y", "z"}]` | `GeoEcefArray` | List of `Geo3d` dicts; requires `multi_valued=True` on the field. A list that mixes `Geo` and `Geo3d` dicts raises `ValueError` |
| `(lat, lon)` or `(x, y, z)` tuple | — | Not a point: raises `ValueError` saying how to write it as a dict, for example `a geo point is a dict: write {"lat": 35.68, "lon": 139.76}, not the tuple (35.68, 139.76) (Issue #1771)` |
| `datetime.datetime` | `DateTime` | Converted via `isoformat()` |
| `list[datetime.datetime \| str]` (containing at least one `datetime`) | `DateTimeArray` | Each element parsed like a single datetime (RFC 3339 / ISO 8601 with offset, or naive `YYYY-MM-DDTHH:MM:SS` as UTC; objects with `isoformat()` are converted first); a non-datetime element raises `ValueError`. Requires `multi_valued=True` on the field |
| `list[str]` | `DateTimeArray` or `TextArray` | A `DateTimeArray` when every element parses as a datetime (same forms as above), a `TextArray` otherwise (Issue #1175; read back as a `list[str]`). Requires `multi_valued=True` on the field |
