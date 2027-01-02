# API Reference

Parameter names are camelCase (`$efConstruction`, `$groupBy`), as in the methods of PHP's own classes, and any of them can be passed as a named argument: `$schema->addHnswField("embedding", 384, efConstruction: 200)`.

## Index

The primary entry point. Wraps the Laurus search engine.

```php
new \Laurus\Index(?string $path = null, ?Schema $schema = null, ?WalSyncPolicy $walSyncPolicy = null, ?CommitPolicy $commitPolicy = null, ?QueryCacheLimits $queryCacheLimits = null)
```

### Constructor

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `$path` | `string\|null` | `null` | Directory path for persistent storage. `null` creates an in-memory index. When given, the directory follows the `<path>/schema.toml` + `<path>/store/` layout `laurus-cli create index`/`--index-dir` uses, so an index built here can also be opened by the CLI (and vice versa). See below. |
| `$schema` | `Schema\|null` | `null` | Schema definition. Only meaningful when *creating* a new file-backed index (or an in-memory one); must be omitted (`null`) when reopening an existing file-backed index -- the persisted schema is loaded instead. An empty schema is used when omitted for a new index. |
| `$walSyncPolicy` | `WalSyncPolicy\|null` | `null` | Write-ahead log (WAL) durability policy. `null` keeps the default per-record fsync. See [WAL sync policy & durability](#wal-sync-policy--durability). |
| `$commitPolicy` | `CommitPolicy\|null` | `null` | Auto-commit policy. `null` keeps the default manual policy (the caller drives every `commit()`). See [Commit policy & auto-commit](#commit-policy--auto-commit). |
| `$queryCacheLimits` | `QueryCacheLimits\|null` | `null` | Limits of the memory that the query caches take. `null` keeps the defaults. See [Query cache limits](#query-cache-limits). |

**Creating vs. reopening a file-backed index** (`$path` given): if `<path>/schema.toml` does not yet exist, this call **creates** a new index and persists `$schema` (or an empty schema, if omitted) to it. If `<path>/schema.toml` already exists, this call **reopens** the index -- `$schema` must be omitted, or a `ValueError` is thrown (it would be ambiguous which schema should win). A `ValueError` is also thrown if `$path` contains an index in the layout used before this convention was introduced (segment files directly under `$path`, no `schema.toml`), and if `$path` has a `store/` but no `schema.toml` (Issue #1560): the `store/` may hold the documents of an earlier index, so nothing is written or removed. Restore `schema.toml` to open that index, or remove `store/` to create a new one. A version older than this check opened such a `store/` as the new index's storage and served its documents. If another call (in this process or another) is creating or opening an index at `$path` at the same moment, an `Exception` is thrown at once instead of waiting; try again once it has finished (Issue #1665).

### Methods

| Method | Description |
| :--- | :--- |
| `putDocument(string $id, array $doc): void` | Upsert a document. Replaces all existing versions with the same ID. A value or key of the wrong type (an object, an integer key) throws `\TypeError`, and a wrong value (a geo point out of range, an array mixing 2D and 3D geo points) `\ValueError` (Issue #1630). |
| `addDocument(string $id, array $doc): void` | Append a document chunk without removing existing versions. |
| `putDocuments(array $docs): void` | Batched upsert. `$docs` is an array of `[$id, $doc]` pairs, applied in order with one WAL fsync per batch (duplicate ids dedup, last wins). Fails fast at the first bad entry; the applied prefix is not rolled back. A document the engine rejects throws the exception `putDocument` throws for it (`\ValueError` for a caller's mistake such as a reserved field name), with a message naming its position and id: `batch ingest failed at doc 1 (id 'b') after 1 documents were applied: ...` (Issue #1627). A pair that is not an `[$id, $doc]` pair of a string and an array throws `\TypeError` (`\ValueError` for an array that does not hold two elements), and a document whose content cannot be converted throws what `putDocument` throws for it, each with the position among the elements in front of the message: `documents[1]: ...` (Issue #1630). |
| `addDocuments(array $docs): void` | Batched chunk append. Like `putDocuments`, errors included, but repeated ids accumulate as separate versions. |
| `getDocuments(string $id): array` | Return all stored versions for the given ID. |
| `deleteDocuments(string $id): void` | Delete all versions for the given ID. |
| `commit(): void` | Flush buffered writes and make all pending changes searchable. |
| `flushWal(): void` | Force a durable WAL barrier on demand. Synchronously fsyncs any unsynced WAL records. Useful when running under a group-commit policy (see below). |
| `search(mixed $query, int $limit = 10, int $offset = 0, ?array $highlight = null, ?LateInteractionRescore $rescore = null, ?GroupBy $groupBy = null, int\|bool\|null $trackTotalHits = null, ?array $spellCorrection = null, ?SortBy $sortBy = null, ?DistanceFrom $distance = null): SearchResponse` | Execute a search query. Returns a [`SearchResponse`](#searchresponse) whose `getResults()` is the page of `SearchResult`. `$trackTotalHits` asks for the total hit count (Issue #1472); see [Total hits](#total-hits). `$spellCorrection` corrects the spelling of the query string when the search finds few documents (Issue #1960); see [Spell correction](#spell-correction). `$rescore` reorders the top results by late-interaction MaxSim against a multi-vector field (Issue #1351); see [LateInteractionRescore](#lateinteractionrescore). Any other object as `$rescore` throws `\TypeError`. `$groupBy` groups the results by a field's value (Issue #1297), and `$limit`/`$offset` then count groups; see [GroupBy](#groupby). `$sortBy` orders the results by a field's value or by distance, and `$distance` returns each result's distance from a point (Issue #2143); see [SortBy](#sortby) and [DistanceFrom](#distancefrom). When `$query` is a `SearchRequest`, the request's own `$limit`/`$offset`/`$highlight`/`$rescore`/`$groupBy`/`$trackTotalHits`/`$spellCorrection`/`$sortBy`/`$distance` are used and the other arguments are ignored, though they are still checked. A negative `$limit` or `$offset` throws `\ValueError` (Issue #1609). |
| `searchBatch(array $queries, int $limit = 10, int $offset = 0, ?array $highlight = null, ?GroupBy $groupBy = null, int\|bool\|null $trackTotalHits = null, ?array $spellCorrection = null, ?SortBy $sortBy = null, ?DistanceFrom $distance = null): array` | Execute multiple independent searches in one call. Each query is dispatched in parallel on the underlying tokio runtime. Returns an array of [`SearchResponse`](#searchresponse): `responses[i]` is the response of `queries[i]`, with its own `getTotalHits()` and `getSpellCorrection()`. Empty input returns `[]`. `$highlight`, `$groupBy`, `$trackTotalHits`, `$spellCorrection`, `$sortBy` and `$distance` apply identically to every query in the batch, except that a `SearchRequest` element uses its own. There is no `$rescore` parameter; a `SearchRequest` element is rescored by its own `$rescore`. A negative `$limit` or `$offset` throws `\ValueError`, even when `$queries` is empty (Issue #1609). A query that cannot be converted or that the engine rejects throws the exception `search` throws for it, of the same class and code, with the query's position among the elements (whatever the array's keys) in front of the message: `queries[1]: ...` (Issue #1627). |
| `stats(): array` | Return index statistics (`"documentCount"`, `"vectorFields"`). |
| `suggest(string $field, string $text, ?int $numSug = null, ?string $suggestMode = null, ...): array` | Suggest spelling corrections for each word of a text from the terms of an indexed Text field (Issue #1945). See [Spelling suggestions](#spelling-suggestions). |
| `suggestPhrase(string $field, string $text, ?int $size = null, ..., mixed $smoothing = null, ...): array` | Suggest corrections of a whole text from a field of shingles, as Elasticsearch's phrase suggester does (Issue #2004). See [Phrase suggestions](#phrase-suggestions). |

### `search` query argument

The `$query` parameter accepts any of the following:

- A **DSL string** (e.g. `"title:hello"`, `"embedding:\"memory safety\""`)
- A **lexical query object** (`TermQuery`, `PhraseQuery`, `BooleanQuery`, ...)
- A **vector query object** (`VectorQuery`, `VectorTextQuery`)
- A **`SearchRequest`** for full control

The same value kinds are accepted as the elements of `searchBatch`'s `$queries` array — DSL strings, query objects, and `SearchRequest` instances may be mixed within a single batch.

### Total hits

`search`, `searchBatch` and `new \Laurus\SearchRequest(...)` take `$trackTotalHits` (Issue #1472), which asks for the number of matching documents in the response's `getTotalHits()`, as the HTTP gateway's `"track_total_hits"` does:

| Value | Counts |
| :--- | :--- |
| `null` or `false` (the default) | Nothing: `getTotalHits()` is `null`. |
| An int from 1 up | Exactly while fewer match. Once the count reaches it, the total is that number with the relation `"gte"`. |
| `true` | Every match. |

Counting has a cost: until the count reaches the threshold, a search cannot skip the documents block-max pruning would skip. What a total counts for vector, hybrid and grouped searches is the engine's; see [Total hits](../laurus/engine.md#total-hits). `0` throws `\ValueError` from the engine (`track_total_hits must count at least 1 match, got UpTo(0)`), a negative int throws `\ValueError` (`Index::search: trackTotalHits must be at least 0, got -1`), and a value of another type throws `\TypeError` (`Index::search: trackTotalHits must be true, false, null or an int from 0 up, got a value of type String`). The value is read without PHP's type juggling: `"1000"` and `1.5` are not ints. Name the argument (`trackTotalHits: 3`) to leave out the ones before it.

Over five documents that match `body:rust`:

```php
$response = $index->search("body:rust", 2, trackTotalHits: 3);
echo count($response->getResults()), "\n"; // 2
echo $response->getTotalHits(), "\n";      // TotalHits(value=3, relation='gte')

$response = $index->search("body:rust", 2, trackTotalHits: true);
echo $response->getTotalHits(), "\n";      // TotalHits(value=5, relation='eq')

var_dump($index->search("body:rust", 2)->getTotalHits()); // NULL
```

### Highlighting

`search`/`searchBatch`'s `$highlight` parameter (Issue #1134) requests highlighted fragments per field on each hit's `SearchResult::getHighlights()`. It accepts:

- A **list of field names**: `["body"]`
- An **associative array** with a required `"fields"` key plus any of the optional `HighlightConfig` knobs — `max_fragments`, `fragment_size`, `tag`, `css_class`, `require_field_match`, `max_analyzed_chars`, `return_entire_field_if_no_highlight` — e.g. `["fields" => ["body"], "tag" => "em", "max_fragments" => 2]`

A negative `max_fragments`, `fragment_size` or `max_analyzed_chars` throws `\ValueError` (Issue #1609).

```php
$results = $index->search("body:rust", 10, 0, ["body"])->getResults();
$results[0]->getHighlights(); // ["body" => ["<mark>Rust</mark> is a systems programming language."]]
```

Highlighting follows the query passed to `search`/`searchBatch` (or `SearchRequest`'s `$query`/`$lexicalQuery` — see below), and only `stored: true` text fields can be highlighted; a field that is absent, not stored, or not text is silently skipped. Omitting `$highlight` leaves every result's highlights empty. The same `highlight` argument is also accepted by `SearchRequest`'s constructor.

### Spelling suggestions

`suggest($field, $text, ...)` suggests spelling corrections for each word of a text from the terms of an indexed Text field, as Elasticsearch's term suggester does (Issue #1945). The text is analyzed with the field's analyzer, and every token is checked on one snapshot of the committed index; see [Suggestions for a Text](../laurus/spelling_correction.md#suggestions-for-a-text). Over the four chunks of the [HTTP gateway's grouping example](../laurus-server/http_gateway.md#search-with-grouping):

```php
echo json_encode($index->suggest("body", "Rust ownrship ruls"));
// {"tokens":[{"field":"body","token":"rust","startOffset":0,"endOffset":4,"suggestions":[]},{"field":"body","token":"ownrship","startOffset":5,"endOffset":13,"suggestions":[{"word":"ownership","score":0.875,"freq":1}]},{"field":"body","token":"ruls","startOffset":14,"endOffset":18,"suggestions":[{"word":"rules","score":0.75,"freq":1},{"word":"rust","score":0.5,"freq":3}]}]}
```

The result is an associative array with one entry per token, in the order the analyzer gives them: the field (Issue #1960), the token as analyzed, its byte offsets in the text (in UTF-8) and its suggestions, best first, each with its word, score and document frequency. The keys are camelCase, as `stats()`' are. A token without suggestions has an empty array: "rust" is in the index, so in the default mode it gets none. A token is never its own suggestion.

The other arguments are the settings of `SuggestRequest` in camelCase, described under [The Request](../laurus/spelling_correction.md#the-request); pass them by name. One left out, or `null`, keeps its default:

| Argument | Default | Description |
| :--- | :--- | :--- |
| `$numSug` | `5` | The most suggestions per token, 1 or more |
| `$suggestMode` | `'when_not_in_index'` | When a token gets suggestions: `'when_not_in_index'` (only a token no document holds), `'more_popular'` (only words more documents hold than hold the token) or `'always'`, in any ASCII case |
| `$maxEdits` | `2` | The most edits between a suggestion and the token, 1 or 2 |
| `$minPrefix` | `1` | How many leading code points a suggestion shares with the token |
| `$maxInspections` | `5` | How many candidates are kept for each suggestion asked for, 1 or more |
| `$accuracy` | `0.5` | The least score of a suggestion, by the string distance (`1 - edits / length` by default) |
| `$thresholdFrequency` | `0` | How many documents a suggestion must be in: from 1 up, a whole number it must be in more than; below 1, a fraction of the documents |
| `$minQueryLength` | `4` | The shortest token, in code points, that gets suggestions |
| `$maxQueryLength` | no limit | The longest token, in code points, that gets suggestions, at least `$minQueryLength` |
| `$maxQueryFrequency` | `0.01` | The most documents that can hold a token that gets suggestions: from 1 up, a whole number; below 1, a fraction of the documents |
| `$comparator` | `'noisy_channel'` | The order of the suggestions: `'noisy_channel'` (by a noisy-channel score of the document frequency and the edits), `'score'` (by score, then document frequency; Lucene's default) or `'frequency'` (by document frequency, then score) |
| `$stringDistance` | `'internal'` | The string distance that scores the candidates (Issue #1994): `'internal'` (`1 - edits / length`, the length being the shorter in code points), `'damerau_levenshtein'` (the same values), `'levenshtein'` (`1 - edits / length`, the length being the longer in UTF-16 code units, a swap two edits), `'jaro_winkler'` or `'ngram'`, as Elasticsearch's `string_distance`, in any ASCII case |

A field that is not an indexed Text field, a setting out of range (a negative count included), and a mode, comparator or string distance name laurus does not read throw `\ValueError`:

```php
$index->suggest("body", "ruls", suggestMode: "missing");
// ValueError: Invalid argument: unknown suggest mode "missing", expected one of: when_not_in_index, more_popular, always
```

A name the method does not take is PHP's own `\Error` (`Unknown named parameter $size`).

### Phrase suggestions

`suggestPhrase($field, $text, ...)` suggests corrections of a whole text, as Elasticsearch's phrase suggester does (Issue #2004). Each word's candidates come from the terms of an indexed Text field, and each combination of them is scored by how likely each word was written for its candidate and how likely the candidates follow each other in the field, so that of two candidates the one that fits the next word wins; see [Phrase Suggestions](../laurus/spelling_correction.md#phrase-suggestions). The field must be analyzed with a `shingle` filter that emits unigrams, so that its terms hold the words and their runs of 2 to 3 words; index the text a second time in that field. With the HTTP gateway's [phrase suggestion example](../laurus-server/http_gateway.md#phrase-suggestions):

```php
$schema = new Laurus\Schema();
$schema->addAnalyzer("words", ["type" => "regex"], tokenFilters: [["type" => "lowercase"]]);
$schema->addAnalyzer(
    "shingles",
    ["type" => "regex"],
    tokenFilters: [["type" => "lowercase"], ["type" => "shingle", "min_shingle_size" => 2, "max_shingle_size" => 3]],
);
$schema->addTextField("title", analyzer: "words");
$schema->addTextField("title_shingles", stored: false, analyzer: "shingles");
$schema->setDefaultFields(["title"]);
$index = new Laurus\Index(null, $schema);
$titles = ["noble warriors", "nobel prize", "ball game", "bell tower", "bell tower", "bell tower"];
foreach ($titles as $i => $title) {
    $index->putDocument((string) ($i + 1), ["title" => $title, "title_shingles" => $title]);
}
$index->commit();

echo json_encode($index->suggestPhrase("title_shingles", "noble prize", suggestMode: "always", preTag: "<em>", postTag: "</em>"));
// {"suggestions":[{"text":"nobel prize","score":0.2738218307495117,"highlighted":"<em>nobel<\/em> prize"}]}
echo json_encode($index->suggestPhrase("title_shingles", "noble prize", suggestMode: "always", confidence: 0.0));
// {"suggestions":[{"text":"nobel prize","score":0.2738218307495117,"highlighted":null},{"text":"noble prize","score":0.06113471835851669,"highlighted":null}]}
```

"noble prize" is a real-word error: "noble" is a word the field holds, so it gets candidates only with `suggestMode: 'always'`. The result is an associative array `['suggestions' => [...]]`, best first, each with its `'text'` (the analyzed words, joined by spaces), its `'score'`, and its `'highlighted'` text, with each run of changed words between `$preTag` and `$postTag` (`null` without them). Only those that score above the text as written times `$confidence` (1.0 by default) are returned; with a `$confidence` of 0, the text as written follows. In the default mode a word the field lacks gets candidates: `"nobl prize"` gets "nobel prize", then "noble prize".

The other arguments are the settings of `PhraseSuggestRequest` in camelCase, described under [The Phrase Request](../laurus/spelling_correction.md#the-phrase-request); one left out, or `null`, keeps its default:

| Argument | Default | Description |
| :--- | :--- | :--- |
| `$size` | `5` | The most suggestions returned, 1 to 100 |
| `$gramSize` | the field's shingle filter's `max_shingle_size`, else `1` | The largest n-gram scored, 1 or more |
| `$realWordErrorLikelihood` | `0.95` | The channel score of a word kept as written, above 0 |
| `$confidence` | `1.0` | A suggestion must score above the text as written times this, 0 or more; `0` returns the best suggestions whatever they score |
| `$maxErrors` | `0.5` | The most words a suggestion changes, above 0: from 1, a number; below 1, a share of the words, at least 1 |
| `$separator` | `' '` | What joins an n-gram's words in the field's terms: the shingle filter's `token_separator`, not empty |
| `$tokenLimit` | `10` | A text of this many words or more gets no suggestion, 1 to 1000 |
| `$smoothing` | stupid backoff, `0.4` | How an n-gram the field holds rarely or never gets a probability: an associative array with exactly one of the keys `'stupid_backoff'` (`['discount' => 0.4]`), `'laplace'` (`['alpha' => 0.5]`) and `'linear_interpolation'` (`['trigram_lambda' => 0.6, 'bigram_lambda' => 0.3, 'unigram_lambda' => 0.1]`), in snake_case as the HTTP gateway's. A `discount` or `alpha` left out keeps the value shown; the three lambdas are required and must sum to 1 |
| `$preTag`, `$postTag` | none | The tags around each run of changed words in a suggestion's `'highlighted'`, both or neither |
| `$numSug` | `5` | The most candidates per word, 1 or more |
| `$suggestMode` | `'when_not_in_index'` | When a word gets candidates, as for `suggest`. A word the field holds gets none in `'when_not_in_index'`, so a real-word error needs `'always'` |
| `$comparator` | `'score'` | The order of a word's candidates before the most promising are kept: `'score'`, `'noisy_channel'` or `'frequency'` |
| `$maxEdits`, `$minPrefix`, `$maxInspections`, `$accuracy`, `$thresholdFrequency`, `$minQueryLength`, `$maxQueryLength`, `$maxQueryFrequency`, `$stringDistance` | as for `suggest` | The candidates' checker, with the same types |
| `$readings` | `false` | Also offer each word the terms of the field that read as it does, for a Japanese word typed with the wrong kanji for its reading; the field must record readings (Issue #2019; [Reading Candidates](../laurus/spelling_correction.md#reading-candidates)) |

A field that is not an indexed Text field, a setting out of range (a negative count included), a mode, comparator or string distance name laurus does not read, a `$preTag` without a `$postTag` or the reverse, and a malformed `$smoothing` key throw `\ValueError`, naming the key; a `$smoothing` or a model's value that is not an array, or a number of the wrong type, throws `\TypeError`. The values are read as they are, without PHP's type juggling:

```php
$index->suggestPhrase("title_shingles", "nobl prize", smoothing: ["laplace" => [], "stupid_backoff" => []]);
// ValueError: Index::suggestPhrase: smoothing must have exactly one of 'stupid_backoff', 'laplace' and 'linear_interpolation'
$index->suggestPhrase("title_shingles", "nobl prize", smoothing: ["laplace" => ["beta" => 1]]);
// ValueError: Index::suggestPhrase: unknown key 'beta' in smoothing['laplace'], expected one of alpha
$index->suggestPhrase("title_shingles", "nobl prize", smoothing: ["laplace" => 0.5]);
// TypeError: Index::suggestPhrase: smoothing['laplace'] must be an array, got a value of type Double
$index->suggestPhrase("title_shingles", "nobl prize", size: 0);
// ValueError: Invalid argument: suggest_phrase: size must be 1 to 100, got 0
```

### Spell correction

`search`, `searchBatch` and `SearchRequest` take `$spellCorrection` (Issue #1960), which corrects the spelling of the query string when the search finds few documents, as Solr's spell-check component with collation does: each word gets suggestions, their combinations make up collations, best first, and the collations are searched. See [Spell Correction in a Search](../laurus/spelling_correction.md#spell-correction-in-a-search). It is an associative array with any of the keys of the HTTP gateway's `"spell_correction"`, in snake_case as `$highlight`'s keys are; one left out, or `null`, keeps its default, and `[]` corrects with the defaults:

| Key | Default | Description |
| :--- | :--- | :--- |
| `field` | the schema's first default field | Where a word of the query with no field is checked: an indexed Text field |
| `suggest_below` | `10` | The words get suggestions when the search's total is below this; `0` never asks |
| `replace_below` | `0` | When the search's total is below this and a collation finds documents, the response's results and total are those of the first collation found |
| `max_collations` | `1` | The most collations returned, each one that found documents, 1 or more |
| `max_collation_tries` | `1` | How many combinations of the suggestions are taken, best first, to find the collations, 1 or more and at most the engine's limit (100 by default); each that changes the query string is searched. More combinations need `num_sug` above 1 |
| `break_words` | `false` | Whether a word is also split into two terms of its field ("icecream" into "ice cream", a phrase in the collation), as Solr's `WordBreakSolrSpellChecker` does (Issue #1998; [Word Breaks](../laurus/spelling_correction.md#word-breaks)) |
| `combine_words` | `false` | Whether two adjacent words are also joined into one term of their field ("ice cream" into "icecream") (Issue #1998) |
| `language_model` | none: Solr's order | Order the collations to try by an n-gram language model over a field of shingles (Issue #2004; [Ordering by a Language Model](../laurus/spelling_correction.md#ordering-by-a-language-model)): an associative array with `field`, required, the indexed Text field of shingles whose n-grams are counted, and `smoothing` (as `$smoothing` of [`suggestPhrase`](#phrase-suggestions)), `real_word_error_likelihood` (`0.95`), `max_errors` (a number from 1, a share of the query's words below; every word by default), `gram_size` (the field's shingle filter's `max_shingle_size`, 1 without one), `separator` (`' '`) and `confidence` (Issue #2019: a collation is tried only when it scores above the query as written times it; no bound by default, 1 with `readings`), each left out or `null` for its default |
| `readings` | `false` | With a `language_model`, also suggest each word the terms of its field that read as it does, for a Japanese word typed with the wrong kanji for its reading; the field must record readings (Issue #2019; [Reading Candidates](../laurus/spelling_correction.md#reading-candidates)) |
| `num_sug` | `1` | The most suggestions per word, 1 or more. In `'always'` mode a word the index holds is its own first suggestion, before these |
| `suggest_mode`, `max_edits`, `min_prefix`, `max_inspections`, `accuracy`, `threshold_frequency`, `min_query_length`, `max_query_length`, `max_query_frequency`, `comparator`, `string_distance` | as for `suggest` | The settings of [`suggest`](#spelling-suggestions) (`$suggestMode`, `$maxEdits`, ...), with the same types |

The query must be a DSL string; a query object throws `\ValueError` from the engine. Over the four chunks of the suggestions' example:

```php
$response = $index->search(
    "body:ownrship body:ruls",
    trackTotalHits: true,
    spellCorrection: ["replace_below" => 1],
);
$correction = $response->getSpellCorrection();
$collation = $correction->getCollations()[0];
echo $collation["query"];                   // body:ownership body:rules
echo $collation["totalHits"];               // TotalHits(value=1, relation='eq')
echo json_encode($collation["corrections"]);
// [{"token":"ownrship","startOffset":5,"endOffset":13,"word":"ownership"},{"token":"ruls","startOffset":19,"endOffset":23,"word":"rules"}]
var_export($correction->isReplaced());      // true
echo json_encode(array_map(fn ($r) => $r->getId(), $response->getResults())); // ["manual"]
echo json_encode($correction->getSuggestions()[1]);
// {"field":"body","token":"ruls","startOffset":19,"endOffset":23,"suggestions":[{"word":"rules","score":0.75,"freq":1}]}
echo $correction;                           // SpellCorrectionResult(suggestions=2, collations=1, replaced=true)
```

The query finds no document, so each word gets suggestions, with its byte offsets in the query string. The collation finds one, and `replace_below` 1 makes its results the response's. Each collation is an associative array with the corrected `'query'`, its `'totalHits'`, counted as `$trackTotalHits` asks (`null` when it asks for none), and the `'corrections'` that make it up. `getSpellCorrection()` returns a [`SpellCorrectionResult`](#spellcorrectionresult), and `null` when the search did not ask. `searchBatch` corrects each query string; a `SearchRequest` element uses its own.

With `num_sug` 2, "ruls" gets "rules" and "rust", and both combinations find documents (Issue #1991):

```php
$several = $index->search(
    "body:ownrship body:ruls",
    spellCorrection: ["num_sug" => 2, "max_collation_tries" => 4, "max_collations" => 3],
);
echo json_encode(array_column($several->getSpellCorrection()->getCollations(), "query"));
// ["body:ownership body:rules","body:ownership body:rust"]
```

`language_model` tries the collations in the order of an n-gram language model over a field of shingles, instead of Solr's (Issue #2004). Over the index of [Phrase suggestions](#phrase-suggestions), "bxll" gets "bell", in three documents, before "ball", in one, so Solr's order tries "bell game" first; the field of shingles holds "ball game", so the model tries it first:

```php
$correction = ["num_sug" => 2, "max_collations" => 2, "max_collation_tries" => 2];
$queries = fn ($response) => array_column($response->getSpellCorrection()->getCollations(), "query");
echo json_encode($queries($index->search("bxll game", spellCorrection: $correction)));
// ["bell game","ball game"]
echo json_encode($queries($index->search(
    "bxll game",
    spellCorrection: $correction + ["language_model" => ["field" => "title_shingles"]],
)));
// ["ball game","bell game"]
```

The values are read as they are, without PHP's type juggling, as `$trackTotalHits` is. A value that is not an array throws `\TypeError` and a key it does not take `\ValueError`. A value of the wrong type throws `\TypeError` and an int out of range `\ValueError`, its message naming the key as `spellCorrection['num_sug']`, or as `spellCorrection['language_model']['field']` within the language model, whose `field` left out throws `\ValueError`. The counts are read as `suggest` reads them, and `suggest_below` and `replace_below` take an int from 0 up. The engine's checks throw `\ValueError`:

```php
$index->search("body:ownrship", spellCorrection: ["size" => 3]);
// ValueError: Index::search: unknown key 'size' in spellCorrection, expected one of field, suggest_below, replace_below, num_sug, suggest_mode, max_edits, min_prefix, max_inspections, accuracy, threshold_frequency, min_query_length, max_query_length, max_query_frequency, comparator, max_collations, max_collation_tries, string_distance, break_words, combine_words, language_model, readings
$index->search("body:ownrship", spellCorrection: ["num_sug" => 0]);
// ValueError: Invalid argument: spell_correction: num_sug must be 1 or more, got 0
```

### WAL sync policy & durability

The write-ahead log (WAL) protects committed data against crashes. By
default the WAL is fully durable: every record is `fsync`ed before the write
returns. You can trade some durability for higher write throughput by opting
into **group commit**, which batches `fsync` calls.

#### WalSyncPolicy

`Laurus\WalSyncPolicy` is an immutable value object describing how the WAL is
flushed. Pass it to the `Index` constructor's `$walSyncPolicy` argument.

```php
// Default: every write is durable before it returns.
\Laurus\WalSyncPolicy::perRecord(): WalSyncPolicy

// Group commit: batch fsyncs to amortise their cost.
\Laurus\WalSyncPolicy::group(
    ?int $maxRecords = null,      // flush after this many records (default 1024)
    ?int $maxBytes = null,        // flush after this many bytes (default 1 MiB)
    ?int $maxIntervalMs = null,  // also flush periodically after this many ms
): WalSyncPolicy
```

| Constructor | Description |
| :--- | :--- |
| `WalSyncPolicy::perRecord()` | Default. Every record is `fsync`ed before the write returns — fully durable per write. |
| `WalSyncPolicy::group($maxRecords = null, $maxBytes = null, $maxIntervalMs = null)` | Batch `fsync`s. With all arguments `null` uses the defaults (`maxRecords = 1024`, `maxBytes = 1 MiB`, no timer). The WAL is flushed when **either** `$maxRecords` **or** `$maxBytes` accumulate, and on every `commit()`. Pass `$maxIntervalMs` to also flush on a periodic timer; `0` runs no timer but syncs every append. A negative argument throws `\ValueError` (Issue #1609). |

Group commit is analogous to SQLite's `synchronous = NORMAL`: a crash can lose
at most the last unsynced batch of records, but the index never corrupts.
Records are always made durable at `commit()`, so a successful `commit()` is a
durability barrier regardless of policy.

#### Forcing a flush

Call `flushWal()` to force a durable barrier between commits — for example
before signalling that a batch has been safely persisted. It synchronously
`fsync`s any unsynced records. Under the default per-record policy it is
effectively a no-op.

```php
// Opt into group commit, then force durability on demand.
$policy = \Laurus\WalSyncPolicy::group(4096, 4 * 1024 * 1024);
$index = new \Laurus\Index("./myindex", null, $policy);

$index->putDocument("doc1", ["title" => "Hello"]);
$index->flushWal(); // records persisted even though the group batch is not full
```

### Commit policy & auto-commit

A commit materialises buffered writes into the lexical and vector stores and
makes pending changes searchable. By default Laurus never commits on your
behalf — the caller drives every `commit()`. You can instead let the engine
**auto-commit** after a fixed number of applied documents, or at least once
per fixed time interval.

#### CommitPolicy

`Laurus\CommitPolicy` is an immutable value object describing when the engine
commits. Pass it to the `Index` constructor's `$commitPolicy` argument.

```php
// Default: no auto-commit — the caller drives every commit().
\Laurus\CommitPolicy::manual(): CommitPolicy

// Auto-commit after every N applied documents.
\Laurus\CommitPolicy::everyDocs(
    int $n,   // commit after this many applied documents
): CommitPolicy

// Auto-commit at least every N milliseconds (native only; no-op on wasm).
\Laurus\CommitPolicy::intervalMs(
    int $ms,   // commit at least this often, in milliseconds
): CommitPolicy
```

| Constructor | Description |
| :--- | :--- |
| `CommitPolicy::manual()` | Default. The engine never commits on its own; the caller drives every `commit()`. |
| `CommitPolicy::everyDocs($n)` | Auto-commit after every `$n` applied documents. Counting spans both singular and batch ingest, and triggers every `$n` documents **within** a batch. |
| `CommitPolicy::intervalMs($ms)` | Auto-commit at least every `$ms` milliseconds via a background timer, so a trailing partial batch is committed even while ingestion is idle. The time-based counterpart of `everyDocs`. Default: none. `0` (or a negative value) disables auto-commit. **Native only** — a no-op on wasm (WebAssembly has no background threads); the value still constructs, but no timed commit happens. |

`CommitPolicy::everyDocs(0)` is valid and disables auto-commit — it is
equivalent to `CommitPolicy::manual()`.

The commit policy is **orthogonal** to the WAL sync policy: `WalSyncPolicy`
governs when the WAL is `fsync`ed for durability, whereas `CommitPolicy`
governs when the stores materialise and pending changes become searchable. The
two are configured independently.

```php
// Auto-commit every 1000 applied documents; keep the default WAL policy.
$index = new \Laurus\Index(null, $schema, null, \Laurus\CommitPolicy::everyDocs(1000));

foreach ($docs as $id => $doc) {
    $index->putDocument($id, $doc); // engine commits automatically every 1000 docs
}
```

### Query cache limits

Searches keep what they read and compute, so that later searches need not do it
again. `$queryCacheLimits` limits the memory that this takes, in bytes. Each limit
covers the whole index, however many segments it has (Issue #2105).

#### QueryCacheLimits

`Laurus\QueryCacheLimits` is an immutable value object holding both limits. Pass it
to the `Index` constructor's `$queryCacheLimits` argument.

```php
new \Laurus\QueryCacheLimits(?int $maxCacheMemory = null, ?int $maxFilterCacheMemory = null)
```

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `$maxCacheMemory` | `null` (512 MiB) | Memory that the posting lists and the statistics of the terms searched may take. See [Posting Cache](../concepts/search/lexical_search.md#posting-cache) for when to raise it. |
| `$maxFilterCacheMemory` | `null` (128 MiB) | Memory that the documents filters match may take. See [Filter Result Cache](../concepts/search/lexical_search.md#filter-result-cache) for how many filters fit. |

A limit left out keeps its default. `0` turns the caches off: searches find the
same documents, but read and compute everything each time. No memory is reserved
up front. The limits are not stored in the index, so pass them each time you
open it.

A negative number throws `\ValueError`. `getMaxCacheMemory()` and
`getMaxFilterCacheMemory()` read the limits back.

```php
// Up to 1 GiB of posting lists and term statistics.
$limits = new \Laurus\QueryCacheLimits(1024 * 1024 * 1024);
$index = new \Laurus\Index("./myindex", null, null, null, $limits);

echo $limits;
// QueryCacheLimits(maxCacheMemory=1073741824, maxFilterCacheMemory=134217728)
```

---

## Schema

Defines the fields and index types for an `Index`.

```php
new \Laurus\Schema()
```

### Field methods

| Method | Description |
| :--- | :--- |
| `addTextField(string $name, bool $stored = true, bool $indexed = true, bool $termVectors = true, bool $docValues = true, ?string $analyzer = null, bool $multiValued = false, int $positionIncrementGap = 100, bool $highlightOffsets = false, bool $readings = false): void` | Full-text field (inverted index, BM25). `$docValues` controls whether the value is also copied into DocValues, the column-oriented store sort/facet/aggregation read from (Issue #1047); takes effect only when `$stored` is also `true`. Pass `$multiValued = true` to accept a sequential array of strings (Issue #1175): a term query matches if any element contains the term, a phrase query never spans two elements unless its slop reaches `$positionIncrementGap` (default 100; `0` numbers the elements as if concatenated), and values are read back as an array of strings. `$analyzer` accepts a parameter-less built-in name (`"standard"`, `"english"`, `"keyword"`, `"simple"`, `"noop"`) or any custom name registered via `addAnalyzer` (e.g. a Japanese/Lindera analyzer). Pass `$highlightOffsets = true` to store the field's tokens for highlighting (Issue #1879): a search then highlights the field without analyzing each hit's text again. It takes effect only when the field is indexed and stored. Pass `$readings = true`, the last argument, to record how the field's terms are read (Issue #2019), so that spell correction can suggest the terms that read as a typed word does; the analyzer has to give readings (a `lindera` tokenizer with `reading`), and it takes effect only when the field is indexed. |
| `addIntegerField(string $name, bool $stored = true, bool $indexed = true, bool $multiValued = false, bool $docValues = true): void` | 64-bit integer field. Pass `$multiValued = true` to accept arrays of integers (range queries match if any value satisfies the predicate). See `$docValues` above. |
| `addFloatField(string $name, bool $stored = true, bool $indexed = true, bool $multiValued = false, bool $docValues = true): void` | 64-bit float field. Pass `$multiValued = true` to accept arrays of floats (range queries match if any value satisfies the predicate). See `$docValues` above. |
| `addBooleanField(string $name, bool $stored = true, bool $indexed = true, bool $multiValued = false, bool $docValues = true): void` | Boolean field. Pass `$multiValued = true` to accept a sequential array of `bool` (a term query such as `flags:true` matches if any element equals the value; values are read back as an array of `bool`). See `$docValues` above. |
| `addBytesField(string $name, bool $stored = true, bool $multiValued = false): void` | Raw bytes field. No `$docValues` option: a `Bytes` value is never written to DocValues regardless. Pass `$multiValued = true` to accept a sequential array of base64 strings (Issue #1176), decoded element-wise the same way a single base64 string is; `Bytes` is never indexed, so unlike every other `$multiValued` option this has no query-matching semantics — it only governs the stored shape and ingestion arity. Values are read back as an array of binary strings, mirroring the scalar field. |
| `addGeoField(string $name, bool $stored = true, bool $indexed = true, bool $multiValued = false, bool $docValues = true): void` | Geographic coordinate field (lat/lon). Pass `$multiValued = true` to accept an array of `["lat" => .., "lon" => ..]` arrays (distance / bounding-box queries match if any point satisfies the predicate). See `$docValues` above. |
| `addGeo3dField(string $name, bool $stored = true, bool $indexed = true, bool $multiValued = false, bool $docValues = true): void` | 3D ECEF Cartesian point field (x, y, z in metres). Pass `$multiValued = true` to accept an array of `["x" => .., "y" => .., "z" => ..]` arrays (distance / bounding-box / nearest queries match if any point satisfies the predicate). See [Geo3d concepts](../concepts/geo3d.md) and `$docValues` above. |
| `addDatetimeField(string $name, bool $stored = true, bool $indexed = true, bool $multiValued = false, bool $docValues = true): void` | UTC datetime field. Pass `$multiValued = true` to accept a sequential array of RFC 3339 strings (range queries match if any instant satisfies the predicate; values are read back as an array of RFC 3339 strings normalized to UTC). See `$docValues` above. |
| `addHnswField(string $name, int $dimension, ?string $distance = null, int $m = 16, int $efConstruction = 200, ?int $defaultEfSearch = null, ?string $embedder = null, ?string $quantizer = null, ?int $subvectorCount = null, ?string $rerankStorage = null, ?string $pqCodebookPath = null, float $baseWeight = 1.0): void` | HNSW approximate nearest-neighbor vector field. `$baseWeight` sets this field's relative scoring priority when searched alongside other vector fields (Issue #1084); see [Vector Search → Weights](../concepts/search/vector_search.md#weights). A negative integer argument throws `\ValueError` (Issue #1493). |
| `addFlatField(string $name, int $dimension, ?string $distance = null, ?string $embedder = null, float $baseWeight = 1.0, ?string $quantizer = null): void` | Flat (brute-force) vector field. A negative `$dimension` throws `\ValueError` (Issue #1493). |
| `addIvfField(string $name, int $dimension, ?string $distance = null, int $nClusters = 100, int $nProbe = 1, ?string $embedder = null, float $baseWeight = 1.0, ?string $quantizer = null): void` | IVF approximate nearest-neighbor vector field. A negative integer argument throws `\ValueError` (Issue #1493). |
| `addMultiVectorField(string $name, int $dimension, ?string $distance = null, ?string $embedder = null, ?string $storage = null, ?int $poolFactor = null): void` | Multi-vector field holding a variable number of token vectors per document, read by the [late-interaction rescore](#lateinteractionrescore) (Issue #1351); see [Multi-Vector Fields](../concepts/schema_and_fields.md#multi-vector-fields). `$dimension` is each token vector's length and must be positive; `$distance` is `"cosine"` (default) or `"dot_product"`. Both are checked when the field is added (`\ValueError`). `$storage` sets the on-disk element kind of the token vectors (Issue #1346): `"f32"` (default, exact), `"f16"` (2x smaller), `"int8"` (~4x smaller), or `"binary"` (32x smaller, 1 bit per element; requires `"cosine"`); also checked when the field is added (`\ValueError`). `$poolFactor` keeps about `1 / $poolFactor` of each document's token vectors by averaging similar ones at index time (default `1`, all; a value below 1 throws `\ValueError`); see [Token pooling](../concepts/indexing/vector_indexing.md#token-pooling). `$embedder` names a token-level embedder (a `"candle_colbert"` one) that embeds the field's text values and the rescore's query text. The field is not a vector-search target, and its token vectors are not stored: `getDocuments` and search results omit it. |

**Vector quantization & rerank storage** (HNSW fields; `quantizer` also on Flat and IVF fields):

- `quantizer` — `"scalar_8bit"` (default, 4× compression), `"float16"` (IEEE 754 half precision, 2× compression, nothing to train; Issue #623) or `"product_quantization"` for higher compression. Product quantization requires `subvectorCount` (must divide `dimension`). `addFlatField` and `addIvfField` take `$quantizer` as their last argument and accept `"scalar_8bit"` and `"float16"`; `"product_quantization"` is HNSW-only and throws `\Exception` there.
- `rerankStorage` — set to `"f32"` to write a full-precision `*.hnsw.f32` sidecar enabling exact Stage-2 rerank; omit to keep the int8-only segment.
- `pqCodebookPath` — storage-relative file name of a shared PQ codebook (Issue #631), trained once via the `laurus train pq-codebook` CLI command. Only meaningful with `$quantizer = "product_quantization"`; commits then encode against the pre-trained codebook instead of re-training k-means per segment. Omit to keep per-segment training.

Every `add*Field` method above throws `\ValueError` when `name` starts with `_` (other than `_id`) or holds `:`, and adds nothing. A schema loaded with `fromToml` / `fromTomlFile` keeps accepting such a field, so a persisted schema still loads; creating a new `Index` from it throws `\ValueError`. Opening an existing index whose schema, or whose segments, hold a field name with `:` throws `\ValueError` as well. See [Field Naming](../laurus-cli/schema_format.md#field-naming).

A key the schema format does not declare throws an exception naming the key, instead of a setting that silently keeps its default (Issue #1700): in an `addAnalyzer` component (also one that takes no parameters, such as `["type" => "lowercase", "words" => ["the"]]`), in an `addEmbedder` `$config`, and in the TOML of `fromToml` / `fromTomlFile` (a `ValueError` there), as in ``invalid tokenizer: unknown field `gap` ...``.

### Other methods

| Method | Description |
| :--- | :--- |
| `addEmbedder(string $name, array $config): void` | Register a named embedder definition. `$config` is an associative array with a `"type"` key (see below), decoded with the same rules as the schema TOML format. A missing or unknown type, or a missing required key, throws `\Exception` (`invalid embedder config: ...`). |
| `addAnalyzer(string $name, array $tokenizer, ?array $charFilters = null, ?array $tokenFilters = null): void` | Register a custom analyzer definition. `$tokenizer` is required; `$charFilters`/`$tokenFilters` are optional arrays of associative arrays. Each uses the same `{"type": "...", ...}` shape as the schema TOML/JSON format (see below). A name reserved for a built-in analyzer (`standard`, `keyword`, `english`, `simple`, `noop`) throws `\ValueError`, and so does creating a new `Index` from a schema that defines one (e.g. loaded with `fromToml`). Semantic validity (e.g. a malformed regex) is checked when the schema is used to build an `Index`, not here. |
| `analyzerNames(): array` | Return the names of custom analyzers registered via `addAnalyzer` or loaded from TOML. |
| `Schema::fromToml(string $tomlStr): Schema` | Parse a schema from a TOML string, in the same format `laurus-cli create index --schema` accepts. Throws `ValueError` if the TOML is not a valid schema. |
| `Schema::fromTomlFile(string $path): Schema` | Load a schema from a TOML file. Throws `Exception` (message prefixed with the path) if the file cannot be read, or `ValueError` if its content is not a valid schema. |
| `toToml(): string` | Serialize this schema to a TOML string in the same format `laurus-cli` accepts. Tables come out in sorted key order, so compare round-tripped schemas by content, not raw text. |
| `toTomlFile(string $path): void` | Write this schema to a TOML file, overwriting any existing file. Throws `Exception` (message prefixed with the path) if the file cannot be written. |
| `setDefaultFields(array $fields): void` | Set the default fields used when no field is specified in a query. `$fields` is an array of strings. |
| `setDynamicFieldPolicy(string $policy): void` | Set how undeclared fields are handled. `$policy` is `"strict"`, `"dynamic"` (default), or `"ignore"`. See notes below. |
| `dynamicFieldPolicy(): string` | Return the current policy as a lowercase string. |
| `fieldNames(): array` | Return the list of field names defined in this schema. |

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

| `"type"` | Required keys | Optional keys | Feature flag |
| :--- | :--- | :--- | :--- |
| `"precomputed"` | -- | -- | (always available) |
| `"candle_bert"` | `"model"` | -- | `embeddings-candle` |
| `"candle_clip"` | `"model"` | -- | `embeddings-multimodal` |
| `"openai"` | `"model"` | -- | `embeddings-openai` |
| `"candle_colbert"` | `"model"` | `"revision"`, `"query_maxlen"`, `"doc_maxlen"` | `embeddings-candle` |

`"candle_colbert"` produces one vector per token, so it serves only a multi-vector field (`addMultiVectorField`):

```php
$schema->addEmbedder("colbert", ["type" => "candle_colbert", "model" => "colbert-ir/colbertv2.0"]);
$schema->addMultiVectorField("body_colbert", 128, null, "colbert");
```

### Analyzer components

Used by `addAnalyzer(string $name, array $tokenizer, ?array $charFilters = null, ?array $tokenFilters = null)`
and by the `[analyzers.<name>]` TOML section. `$tokenizer` is a single
associative array; `$charFilters`/`$tokenFilters` are arrays of associative
arrays, applied in array order.

See [Schema Format Reference → Analyzers](../laurus-cli/schema_format.md#analyzers) for the canonical description of each component.

**Tokenizers** (`$tokenizer`, exactly one):

| `"type"` | Required keys | Optional keys |
| :--- | :--- | :--- |
| `"whitespace"` | -- | -- |
| `"unicode_word"` | -- | -- |
| `"regex"` | -- | `"pattern"` (default `\w+`), `"gaps"` (default `false`) |
| `"ngram"` | `"min_gram"`, `"max_gram"` | -- |
| `"lindera"` | `"mode"`, `"dict"` | `"user_dict"`, `"reading"` |
| `"whole"` | -- | -- |

**Char filters** (`$charFilters`, applied to raw text before tokenization):

| `"type"` | Required keys | Optional keys |
| :--- | :--- | :--- |
| `"unicode_normalization"` | `"form"` (`"nfc"`/`"nfd"`/`"nfkc"`/`"nfkd"`) | -- |
| `"pattern_replace"` | `"pattern"`, `"replacement"` | -- |
| `"mapping"` | `"mapping"` (associative array of string replacements) | -- |
| `"japanese_iteration_mark"` | -- | `"kanji"` (default `true`), `"kana"` (default `true`) |

**Token filters** (`$tokenFilters`, applied to the token stream after tokenization):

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

```php
$schema = new Laurus\Schema();
$schema->addAnalyzer(
    "ja_ipadic",
    ["type" => "lindera", "mode" => "normal", "dict" => "/var/lib/lindera/ipadic"],
    [
        ["type" => "unicode_normalization", "form" => "nfkc"],
        ["type" => "japanese_iteration_mark"],
    ],
    [["type" => "lowercase"]],
);
$schema->addTextField("title", analyzer: "ja_ipadic");
```

### Distance metrics

| Value | Description |
| :--- | :--- |
| `"cosine"` | Cosine similarity (default) |
| `"euclidean"` | Euclidean distance |
| `"dot_product"` | Dot product |
| `"manhattan"` | Manhattan distance |
| `"angular"` | Angular distance |

The vector field methods take `$distance = null`, which is `"cosine"`. `addMultiVectorField` accepts only `"cosine"` and `"dot_product"`.

---

## Query classes

### TermQuery

```php
new \Laurus\TermQuery(string $field, string $term)
```

Matches documents containing the exact term in the given field.

### PhraseQuery

```php
new \Laurus\PhraseQuery(string $field, array $terms)
```

Matches documents containing the terms in order. `$terms` is an array of strings.

### FuzzyQuery

```php
new \Laurus\FuzzyQuery(string $field, string $term, int $maxEdits = 2)
```

Approximate match allowing up to `$maxEdits` edit-distance errors. `$maxEdits` must be between 0 and 4294967295; the constructor throws `\ValueError` otherwise (Issue #1590).

### WildcardQuery

```php
new \Laurus\WildcardQuery(string $field, string $pattern)
```

Pattern match. `*` matches any sequence of characters, `?` matches any single character, line breaks included. A backslash takes the next character literally, so `'te\*'` matches `te*`.

### NumericRangeQuery

```php
new \Laurus\NumericRangeQuery(string $field, mixed $min, mixed $max, ?string $numericType = null)
```

Matches numeric values in the range `[$min, $max]`. Pass `null` for an open bound. Set `$numericType` to `"integer"` or `"float"`; `null`, the default, is `"integer"`. Either type takes an `int` or a `float` as a bound, and an integer range truncates a `float`. A bound compares as a number, so `INF` as `$max` finds what `null` finds; a `NAN` bound would match nothing, so the search throws `ValueError`. A bound of any other type, such as a string, an array or a `bool`, throws `TypeError` when the query is constructed.

### DateTimeRangeQuery

```php
new \Laurus\DateTimeRangeQuery(string $field, ?string $min = null, ?string $max = null)
```

Matches `DateTime` values in the range `[$min, $max]` (both bounds inclusive). Pass `null`, or leave the bound out, for an open bound; both bounds had to be given before Issue #1613. Bounds are string literals in any form the query DSL accepts: RFC 3339 (`"2024-01-01T09:00:00+09:00"`, normalized to UTC), naive `"YYYY-MM-DDTHH:MM:SS[.fff]"` (UTC), or `"YYYY-MM-DD"` (midnight UTC); pass `$dt->format(DATE_RFC3339)` for a `DateTimeInterface`. Because ext-php-rs constructors cannot fail, a malformed bound is reported as a `\Throwable` when the query is used (`Index::search`, `BooleanQuery`, `SearchRequest`).

### GeoDistanceQuery

```php
\Laurus\GeoDistanceQuery::withinRadius(
    string $field, float $lat, float $lon, float $distanceM,
): GeoDistanceQuery
```

Geo-distance (radius) search. Returns documents whose `(lat, lon)` coordinate
is within `$distanceM` metres of the given point.

### GeoBoundingBoxQuery

```php
\Laurus\GeoBoundingBoxQuery::withinBoundingBox(
    string $field,
    float $minLat, float $minLon,
    float $maxLat, float $maxLon,
): GeoBoundingBoxQuery
```

Geo bounding-box search. Returns documents whose `(lat, lon)` coordinate lies
inside the axis-aligned `[$minLat, $maxLat] × [$minLon, $maxLon]` rectangle.

With `$minLon > $maxLon` the box crosses the antimeridian (±180°): it runs east
from `$minLon` through ±180° to `$maxLon`, as in GeoJSON (RFC 7946). An edge on
exactly ±180° also matches points stored with the other sign.

### GeoNearestQuery

```php
\Laurus\GeoNearestQuery::kNearest(
    string $field, float $lat, float $lon,
    int $k,
    ?float $maxRadiusM = null,
): GeoNearestQuery
```

k-nearest-neighbour search over a `Geo` field, as `geo_nearest` in the
[query DSL](../concepts/query_dsl.md) (Issue #2142): the `$k` documents closest
to `($lat, $lon)`, of those that match the other clauses of the Boolean query it
is in ([which ones count](../concepts/search/lexical_search.md#geonearestquery)).
No document farther than `$maxRadiusM` metres matches. A hit `d` metres away
scores `1 / (1 + d / 1000)`.

Throws `\ValueError` when the query is built if the latitude or longitude is out
of range, or `$k` is not between 0 and 4294967295.

```php
// The 10 cafes nearest to Tokyo Station, none farther than 5 km
$q = new \Laurus\BooleanQuery();
$q->must(new \Laurus\TermQuery("category", "cafe"));
$q->must(\Laurus\GeoNearestQuery::kNearest("location", 35.6812, 139.7671, 10, 5000.0));
$results = $index->search($q, 10)->getResults();
```

### GeoPolygonQuery

```php
\Laurus\GeoPolygonQuery::withinPolygon(
    string $field,
    array $exterior,
    ?array $holes = null,
): GeoPolygonQuery
```

Polygon search over a `Geo` field, as `geo_polygon` in the
[query DSL](../concepts/query_dsl.md). Returns documents with a point inside
the exterior ring and outside every hole: a point on the exterior is inside, a
point on the edge of a hole is outside. Every hit scores 1.0.

A vertex is an array with the keys `'lat'` and `'lon'` (floats), as a point in a
document is written; `$holes` is an array of rings. A ring is closed if its
last vertex is not its first. An edge takes the shorter way between its two
vertices (their longitudes differ by 180° or less), so a polygon may cross the
antimeridian.

Throws `\ValueError` when the query is built if a ring has fewer than 3
distinct vertices, a latitude or longitude is out of range, an edge spans
exactly 180° of longitude, a ring goes around a pole, or a vertex has no
`'lat'` or `'lon'`; `\TypeError` if a vertex is not an array or a coordinate is
not a float.

```php
$q = \Laurus\GeoPolygonQuery::withinPolygon(
    "location",
    [
        ['lat' => 35.0, 'lon' => 139.0], ['lat' => 35.0, 'lon' => 140.0],
        ['lat' => 36.0, 'lon' => 140.0], ['lat' => 36.0, 'lon' => 139.0],
    ],
    [[
        ['lat' => 35.4, 'lon' => 139.4], ['lat' => 35.4, 'lon' => 139.6],
        ['lat' => 35.6, 'lon' => 139.6], ['lat' => 35.6, 'lon' => 139.4],
    ]],
);
$results = $index->search($q, 10)->getResults();
```

### GeoPolylineQuery

```php
\Laurus\GeoPolylineQuery::withinDistance(
    string $field,
    array $vertices,
    float $distanceM,
): GeoPolylineQuery
```

Distance-to-polyline search over a `Geo` field, as `geo_polyline` in the
[query DSL](../concepts/query_dsl.md). Returns documents with a point within
`$distanceM` metres of the polyline, along the surface (radius 6,371,000 m, as
`GeoDistanceQuery`). Each edge is the shorter great-circle arc between its two
vertices; one vertex is a point. A hit scores `1 - d / $distanceM` by its
closest point.

Vertices are given as for `GeoPolygonQuery`. Throws `\ValueError` when the
query is built if there is no vertex, a latitude or longitude is out of range,
an edge joins two antipodal points (or points within about 640 m of them; add
a vertex between them), or a vertex has no `'lat'` or `'lon'`; `\TypeError` if
a vertex is not an array or a coordinate is not a float.

### Geo3dDistanceQuery

```php
\Laurus\Geo3dDistanceQuery::withinSphere(
    string $field,
    float $x, float $y, float $z,
    float $distanceM,
): Geo3dDistanceQuery
```

Sphere search over a 3D ECEF point field. Returns documents whose `(x, y, z)`
coordinate is within `$distanceM` metres of the centre. See
[Geo3d concepts](../concepts/geo3d.md) for ECEF theory.

### Geo3dBoundingBoxQuery

```php
\Laurus\Geo3dBoundingBoxQuery::withinBox(
    string $field,
    float $minX, float $minY, float $minZ,
    float $maxX, float $maxY, float $maxZ,
): Geo3dBoundingBoxQuery
```

Axis-aligned 3D bounding-box search.

### Geo3dNearestQuery

```php
\Laurus\Geo3dNearestQuery::kNearest(
    string $field,
    float $x, float $y, float $z,
    int $k,
    ?float $maxRadiusM = null,
): Geo3dNearestQuery
```

k-nearest-neighbour search over a 3D ECEF point field: the `k` documents
closest to `(x, y, z)`, of those that match the other clauses of the Boolean
query it is in ([which ones count](../concepts/search/lexical_search.md#geonearestquery)).
No document farther than `$maxRadiusM` metres matches. `$k` must be between 0 and 4294967295; `kNearest` throws
`\ValueError` otherwise (Issue #1590).

### Geo3dPolylineQuery

```php
\Laurus\Geo3dPolylineQuery::withinDistance(
    string $field,
    array $vertices,
    float $distanceM,
): Geo3dPolylineQuery
```

Distance-to-polyline search over a 3D ECEF point field, as `geo3d_polyline` in
the [query DSL](../concepts/query_dsl.md). Returns documents whose point is
within `$distanceM` metres of the polyline. Each edge is the straight segment
between its two vertices, a chord below the surface (see
[Geo3d concepts](../concepts/geo3d.md)); one vertex is a point. A hit scores
`1 - d / $distanceM` by its closest point.

A vertex is an array with the keys `'x'`, `'y'` and `'z'` (floats, metres), as a
point in a document is written. Throws `\ValueError` when the query is built if
there is no vertex, a coordinate is not finite, or a vertex has no `'x'`, `'y'`
or `'z'`; `\TypeError` if a vertex is not an array or a coordinate is not a
float.

### Geo3dPolygonQuery

```php
\Laurus\Geo3dPolygonQuery::withinPolygon(
    string $field,
    array $exterior,
    ?array $holes = null,
): Geo3dPolygonQuery
```

Polygon search over a 3D ECEF point field, as `geo3d_polygon` in the
[query DSL](../concepts/query_dsl.md). Returns documents whose point's direction
from the Earth's centre is inside the exterior ring and outside every hole,
whatever its height: a point on the exterior is inside, a point on the edge of a
hole is outside. Each edge is the plane through the centre and its two vertices,
so a polygon may cross the antimeridian or hold a pole (see
[Geo3d concepts](../concepts/geo3d.md)). Every hit scores 1.0.

A vertex is an array with the keys `'x'`, `'y'` and `'z'` (floats, metres), as a
point in a document is written; `$holes` is an array of rings, and `null` means
no holes. A ring is closed if its last vertex is not its first, and the polygon
has to lie within a hemisphere. Throws `\ValueError` when the query is built if
a coordinate is not finite, a vertex is the centre, a ring has fewer than 3
distinct directions, the polygon is not within a hemisphere, or a vertex has no
`'x'`, `'y'` or `'z'`; `\TypeError` if a vertex or a hole is not an array or a
coordinate is not a float.

### BooleanQuery

```php
$bq = new \Laurus\BooleanQuery();
$bq->must($query);
$bq->should($query);
$bq->mustNot($query);
```

Compound boolean query. `must` clauses all have to match; `mustNot` clauses must not match. `should` clauses contribute to scoring; at least one of them must match if there are no `must` clauses.

### SpanQuery

```php
// Single term
\Laurus\SpanQuery::term(string $field, string $term): SpanQuery

// Near: terms within slop positions
\Laurus\SpanQuery::near(string $field, array $terms, int $slop = 0, bool $ordered = true): SpanQuery

// NearSpans: nested SpanQuery clauses within slop positions
\Laurus\SpanQuery::nearSpans(string $field, array $clauses, int $slop = 0, bool $ordered = true): SpanQuery

// Containing: big span contains little span
\Laurus\SpanQuery::containing(string $field, SpanQuery $big, SpanQuery $little): SpanQuery

// Within: include span within exclude span at max distance
\Laurus\SpanQuery::within(string $field, SpanQuery $include, SpanQuery $exclude, int $distance): SpanQuery
```

Positional / proximity span queries. `near` takes an array of term strings,
while `nearSpans` takes an array of `SpanQuery` objects for nested expressions
(each clause's field is re-rooted to the outer `$field`). `$slop` and
`$distance` must be between 0 and 4294967295; the method throws `\ValueError`
otherwise (Issue #1590).

### VectorQuery

```php
new \Laurus\VectorQuery(string $field, array $vector)
```

Approximate nearest-neighbor search using a pre-computed embedding vector. `$vector` is an array of floats, each finite and within the range of a 32-bit float; the search throws `\ValueError` otherwise (Issue #1573). Its length must be the field's dimension, or the search throws `\ValueError` as well, whatever the index holds (Issue #1575).

### VectorTextQuery

```php
new \Laurus\VectorTextQuery(string $field, string $text)
```

Converts `$text` to an embedding at query time and runs vector search. Requires an embedder configured on the index.

---

## SearchRequest

Full-featured search request for advanced control. Every argument is optional, so a request names only the ones it sets (`new \Laurus\SearchRequest(query: "title:rust", limit: 5)`). Before Issue #1613, the first five had to be given, if only as `null`.

```php
new \Laurus\SearchRequest(
    mixed $query = null,
    mixed $lexicalQuery = null,
    mixed $vectorQuery = null,
    mixed $filterQuery = null,
    mixed $fusion = null,
    int $limit = 10,
    int $offset = 0,
    ?array $highlight = null,
    ?LateInteractionRescore $rescore = null,
    ?GroupBy $groupBy = null,
    int|bool|null $trackTotalHits = null,
    ?array $spellCorrection = null,
    ?SortBy $sortBy = null,
    ?DistanceFrom $distance = null,
)
```

| Parameter | Description |
| :--- | :--- |
| `$query` | A DSL string or single query object. A DSL string can be combined with `$vectorQuery`: both are searched, and `$vectorQuery` is added to the DSL's vector part (fused by `$fusion`, `RRF(k: 60)` by default). Any other combination with `$lexicalQuery` / `$vectorQuery` throws `\ValueError` (Issue #1372): write the lexical clauses in the DSL, or pass a query object as `$lexicalQuery` / `$vectorQuery` instead. A query object is checked as `$lexicalQuery` is. |
| `$lexicalQuery` | Lexical component for explicit hybrid search. Its fields must be lexical fields of the schema or `_id`; any other field, such as a typo or a vector field, throws `\ValueError` (Issue #1635). |
| `$vectorQuery` | Vector component for explicit hybrid search. |
| `$filterQuery` | Lexical filter applied after scoring. Its fields must be lexical fields of the schema or `_id`; any other field, such as a typo or a vector field, throws `\ValueError` (Issue #1635). |
| `$fusion` | Fusion algorithm (`RRF` or `WeightedSum`). Defaults to `RRF(k: 60)` when both components are set. Anything else throws `\TypeError` (`fusion must be a Laurus\RRF or a Laurus\WeightedSum`, Issue #1555). |
| `$limit` | Maximum number of results (default 10). A negative value throws `\ValueError` (Issue #1609). |
| `$offset` | Pagination offset (default 0). A negative value throws `\ValueError` (Issue #1609). |
| `$highlight` | Same list-or-associative-array shape as `Index->search()`'s `$highlight` (Issue #1134). See [Highlighting](#highlighting). Only `$limit`/`$offset` have PHP-level defaults today, so a call that names `$highlight` must still pass every earlier parameter positionally or by name. |
| `$rescore` | A `LateInteractionRescore` that reorders the top results (Issue #1351); any other object throws `\TypeError`. See [LateInteractionRescore](#lateinteractionrescore). As with `$highlight`, pass every earlier parameter too. |
| `$groupBy` | A `GroupBy` that groups the results (Issue #1297); any other value throws `\TypeError`. See [GroupBy](#groupby). As with `$highlight`, pass every earlier parameter too. |
| `$trackTotalHits` | How many matches to count for the response's `getTotalHits()` (Issue #1472), read as `Index->search()`'s; see [Total hits](#total-hits). Another value throws `\TypeError` or `\ValueError` when the request is constructed. |
| `$spellCorrection` | Corrects the spelling of `$query`, a DSL string, read as `Index->search()`'s (Issue #1960); see [Spell correction](#spell-correction). An array it cannot read throws when the request is constructed. |
| `$sortBy` | A `SortBy` that orders the results (Issue #2143); any other value throws `\TypeError`. See [SortBy](#sortby). |
| `$distance` | A `DistanceFrom` that returns each result's distance from a point (Issue #2143); any other value throws `\TypeError`. See [DistanceFrom](#distancefrom). |

When a `SearchRequest` is passed to `Index->search()`, its own `$limit`, `$offset`, `$highlight`, `$rescore`, `$groupBy`, `$trackTotalHits`, `$spellCorrection`, `$sortBy` and `$distance` are used; `search`'s other arguments are ignored.

---

## LateInteractionRescore

Late-interaction (ColBERT MaxSim) rescore of the top search results (Issue #1351). Pass it as `Index->search()`'s 5th argument or as `SearchRequest`'s `$rescore`. See [Vector Search → Late-Interaction Rescore](../concepts/search/vector_search.md#late-interaction-rescore) for how it works.

```php
new \Laurus\LateInteractionRescore(string $field, string|array $query, ?int $windowSize = null)
```

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `$field` | `string` | -- | A multi-vector field (`addMultiVectorField`). |
| `$query` | `string\|array` | -- | Query text, embedded by the field's token-level embedder (a `"candle_colbert"` one), or the query's token vectors as a list of numeric lists, e.g. `[[1.0, 0.0], [0.0, 1.0]]` (integers are widened). |
| `$windowSize` | `int\|null` | `null` (100) | How many top first-stage results to rescore, at most 10,000. |

### Methods

| Method | Description |
| :--- | :--- |
| `getWindowSize(): int` | Return how many top results are rescored (`100` unless `$windowSize` was given). |
| `__toString(): string` | Return a representation such as `LateInteractionRescore(field="tokens", window_size=100)`. |

### Ordering and scores

The top `$windowSize` first-stage results -- lexical, vector, or hybrid -- are reordered by their MaxSim against the field, and a rescored result's `getScore()` is its MaxSim. Results beyond the window keep their first-stage order and score, after the rescored ones (window results without token vectors in the field come between the two, in first-stage order). The two kinds of score are not comparable.

### Errors

- The constructor throws `\TypeError` (`query must be a string or a list of numeric lists`) when `$query` is neither, and `\TypeError` (`token vector N must hold only numbers`, Issue #1630) when a token vector holds a non-number such as a `bool` or `string`.
- `Index->search()` and `SearchRequest` throw `\TypeError` (`rescore must be a Laurus\LateInteractionRescore`) for any other `$rescore` object.
- Everything else is checked by the engine when searching, before any search runs, and throws `\ValueError` with a message containing `rescore: ...`: the field is unknown or not a multi-vector field, the query does not hold between 1 and 1,024 finite vectors of the field's dimension, a text query is blank or the field has no token-level embedder, or `$windowSize` is outside `1..=10,000`.

### Example

```php
$schema = new Laurus\Schema();
$schema->addTextField("title");
$schema->addMultiVectorField("tokens", 2, "dot_product");

$index = new Laurus\Index(null, $schema);
$index->putDocument("a", ["title" => "rust", "tokens" => [[0.1, 0.0]]]);
$index->putDocument("b", ["title" => "rust language", "tokens" => [[0.9, 0.2]]]);
$index->commit();

$rescore = new Laurus\LateInteractionRescore("tokens", [[1.0, 0.0], [0.0, 1.0]], 50);
$results = $index->search("title:rust", 10, 0, null, $rescore)->getResults();
$results[0]->getId();    // "b"
$results[0]->getScore(); // ≈ 1.1 = 0.9 + 0.2 (MaxSim)

// The same rescore through a SearchRequest (9th argument)
$results = $index->search(new Laurus\SearchRequest("title:rust", null, null, null, null, 10, 0, null, $rescore))->getResults();

// A text query needs a token-level embedder on the field (see "Embedder types")
$rescore = new Laurus\LateInteractionRescore("body_colbert", "how do lifetimes work");
```

---

## GroupBy

Groups the search results by a field's value (Issue #1297), so that the chunks of one document do not fill the page. Pass it as the `$groupBy` argument of `Index->search()` or `Index->searchBatch()`, or as `SearchRequest`'s `$groupBy`.

```php
new \Laurus\GroupBy(string $field, ?int $groupSize = null)
```

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `$field` | `string` | -- | `_id` (chunks added with `addDocument` share their document's `_id`), or a single-valued, stored text, integer, float, boolean or datetime field with `docValues` enabled (the defaults). |
| `$groupSize` | `int\|null` | `null` (1) | How many hits each group keeps, the returned result included, `1..=100`. |

### Methods

| Method | Description |
| :--- | :--- |
| `getField(): string` | Return the grouping field. |
| `getGroupSize(): int` | Return how many hits each group keeps (`1` unless `$groupSize` was given). |
| `__toString(): string` | Return a representation such as `GroupBy(field="_id", group_size=2)`. |

### Results and errors

Each returned `SearchResult` is then the best hit of a group: its `getGroupKey()` is the value the group shares and its `getInnerHits()` hold up to `$groupSize - 1` further hits of the group, in ranking order. `$limit` and `$offset` count groups. Grouping runs on the final ranking, after fusion and rescore, for lexical, vector and hybrid searches alike. See [Result Grouping](../concepts/search/result_grouping.md) for the ordering, the candidate pool and why a group can hold fewer than `$groupSize` hits.

- `Index->search()`, `Index->searchBatch()` and `SearchRequest` throw `\TypeError` (`groupBy must be a Laurus\GroupBy`) for any other `$groupBy` value.
- Everything else is checked by the engine when searching, before any search runs, and throws `\ValueError` with a message containing `group_by: ...`: the field is unknown, of another type, multi-valued, not stored or without `docValues`, `$groupSize` is outside `1..=100` (a negative size is reported as 0), or `$offset + $limit` exceeds 10,000.

### Example

```php
$schema = new Laurus\Schema();
$schema->addTextField("body");

$index = new Laurus\Index(null, $schema);
$index->addDocument("manual", ["body" => "Lifetimes tie a reference to its owner."]);
$index->addDocument("manual", ["body" => "Elided lifetimes follow three rules."]);
$index->addDocument("faq", ["body" => "Why do lifetimes appear in signatures?"]);
$index->commit();

$results = $index->search("body:lifetimes", groupBy: new Laurus\GroupBy("_id", groupSize: 2))->getResults();
$results[0]->getGroupKey();                            // "faq"
$results[1]->getGroupKey();                            // "manual"
$results[1]->getInnerHits()[0]->getDocument()["body"]; // "Elided lifetimes follow three rules."

// The same grouping through a SearchRequest (10th argument)
$request = new Laurus\SearchRequest("body:lifetimes", null, null, null, null, 10, 0, null, null, new Laurus\GroupBy("_id", groupSize: 2));
$results = $index->search($request)->getResults();
```

---

## SortBy

Orders the search results by the value of a field, or by the distance of its points from a center, instead of by score (Issue #2143). Pass it as the `$sortBy` argument of `Index->search()` or `Index->searchBatch()`, or as `SearchRequest`'s `$sortBy`.

```php
new \Laurus\SortBy(string $field, ?string $order = null, mixed $center = null)
```

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `$field` | `string` | -- | Without a `$center`, `_id` or a stored field that holds neither points nor vectors. With one, a stored Geo or Geo3d field. |
| `$order` | `string\|null` | `null` (`"asc"`) | `"asc"` (the nearest first with a `$center`) or `"desc"`, in any case. |
| `$center` | `array\|null` | `null` | The point to sort by the distance from, as a document has it: an array with the keys `'lat'` and `'lon'` for a Geo field, or `'x'`, `'y'` and `'z'` for a Geo3d one. |

### Methods

| Method | Description |
| :--- | :--- |
| `getField(): string` | Return the field to sort by. |
| `getOrder(): string` | Return `"asc"` or `"desc"`. |
| `getCenter(): ?array` | Return the point the distances are from. |
| `__toString(): string` | Return a representation such as `SortBy(field='year', order='asc', center=null)`. |

### Results and errors

A document without a value of the field comes last, in both orders.

With a `$center`, `getDistance()` of each `SearchResult` returns its distance in meters. A document with several points counts with the closest, and one without a point comes last in both orders, without a distance. A search with a vector query is ordered by score and cannot be sorted. See [Sorting by Distance](../concepts/search/lexical_search.md#sorting-by-distance) for how the distance is measured, and for when a [`GeoNearestQuery`](#geonearestquery) is the better choice.

- The constructor throws `\ValueError` for another `$order` and for a `$center` out of range, and `\TypeError` for a `$center` that is not an array with those keys or has a coordinate that is not a number.
- `Index->search()`, `Index->searchBatch()` and `SearchRequest` throw `\TypeError` (`sortBy must be a Laurus\SortBy`) for any other `$sortBy` value.
- The field is checked by the engine when searching, before any search runs, which throws `\ValueError` with a message containing `sort_by: ...` when it is unknown or not stored, holds points but no `$center` is given, or holds something else than the `$center` is for, and when the search has a vector query.

### Example

```php
$schema = new Laurus\Schema();
$schema->addTextField("category");
$schema->addIntegerField("opened");
$schema->addGeoField("location");

$index = new Laurus\Index(null, $schema);
$index->putDocument("ginza", ["category" => "cafe", "opened" => 2023, "location" => ["lat" => 35.6717, "lon" => 139.765]]);
$index->putDocument("ueno", ["category" => "cafe", "opened" => 2019, "location" => ["lat" => 35.7141, "lon" => 139.7774]]);
$index->putDocument("online", ["category" => "cafe", "opened" => 2021]);
$index->putDocument("marunouchi", ["category" => "cafe", "opened" => 2015, "location" => ["lat" => 35.682, "lon" => 139.765]]);
$index->commit();

// The nearest to Tokyo Station first.
$tokyoStation = ["lat" => 35.6812, "lon" => 139.7671];
$nearest = new Laurus\SortBy("location", center: $tokyoStation);
foreach ($index->search("category:cafe", sortBy: $nearest)->getResults() as $result) {
    echo $result->getId(), " ", json_encode($result->getDistance()), "\n";
}
// marunouchi 209.49688969506573
// ginza 1073.2472049841074
// ueno 3774.7006110803723
// online null

// The newest first.
$newest = new Laurus\SortBy("opened", order: "desc");
foreach ($index->search("category:cafe", sortBy: $newest)->getResults() as $result) {
    echo $result->getId(), "\n";
}
// ginza
// online
// ueno
// marunouchi
```

---

## DistanceFrom

Returns with each search result the distance of a field's points from a center, in meters, from `SearchResult->getDistance()` (Issue #2143). It does not order the results, and works with any search, one with a vector query included. Pass it as the `$distance` argument of `Index->search()` or `Index->searchBatch()`, or as `SearchRequest`'s `$distance`.

```php
new \Laurus\DistanceFrom(string $field, mixed $center)
```

`$field` is a stored Geo or Geo3d field, and `$center` a point as [`SortBy`](#sortby) takes it, with the same errors. `getField()`, `getCenter()` and `__toString()` return them as `SortBy`'s do. A `SortBy` with a `$center` returns its distances without a `DistanceFrom`; with both, the results have the distance that `DistanceFrom` asks for.

```php
// The index of the SortBy example: its results stay in the order of their scores.
$fromStation = new Laurus\DistanceFrom("location", $tokyoStation);
foreach ($index->search("category:cafe", limit: 2, distance: $fromStation)->getResults() as $result) {
    echo $result->getId(), " ", json_encode($result->getDistance()), "\n";
}
// ginza 1073.2472049841074
// ueno 3774.7006110803723
```

---

## SearchResponse

Returned by `Index->search()`, and for each query by `Index->searchBatch()` (Issue #1472).

| Method | Description |
| :--- | :--- |
| `getResults(): array` | The page of results, an array of `SearchResult`. |
| `getTotalHits(): ?TotalHits` | With `$trackTotalHits`, the total hit count; `null` otherwise. |
| `getSpellCorrection(): ?SpellCorrectionResult` | With `$spellCorrection`, what the spell correction found (Issue #1960); `null` otherwise. |

Cast to a string, it gives `SearchResponse(results=2, total_hits=TotalHits(value=3, relation='gte'))`.

### SpellCorrectionResult

What a search's spell correction found (Issue #1960), from `SearchResponse::getSpellCorrection()` when the search asked for a correction.

| Method | Description |
| :--- | :--- |
| `getSuggestions(): array` | Each word checked, in the order of the query, as a token of `suggest()`. Empty when the search found enough documents not to ask. |
| `getCollations(): array` | The collations that found documents, best first, at most `max_collations` (Issue #1991). Each is an associative array `['query' => string, 'totalHits' => ?TotalHits, 'corrections' => array]`: the query string with the corrections made, its total, counted as `$trackTotalHits` asks and `null` when it asks for none, and each word replaced, as `['token', 'startOffset', 'endOffset', 'word']`, with its byte offsets in the query string and the suggestion that replaced it. Empty when the search did not ask, or no collation tried found any. |
| `isReplaced(): bool` | Whether the response's results and total are those of the first collation. |

Cast to a string, it gives `SpellCorrectionResult(suggestions=2, collations=1, replaced=true)`. See [Spell correction](#spell-correction) and [Results](../laurus/spelling_correction.md#results).

### TotalHits

| Method | Description |
| :--- | :--- |
| `getValue(): int` | The number of matching documents counted. |
| `getRelation(): string` | `"eq"` when the value is exact, `"gte"` when it is a lower bound. |

The relation is written as the HTTP gateway, MCP and the CLI write it. See [Total hits](#total-hits).

---

## SearchResult

One result of a search, an element of `SearchResponse->getResults()`.

```php
$result->getId()          // string   -- External document identifier
$result->getScore()       // float    -- Relevance score
$result->getDocument()    // array|null -- Retrieved field values, or null if not stored
$result->getHighlights()  // array    -- Highlighted fragments per requested field
$result->getGroupKey()    // mixed    -- With $groupBy, the group's value
$result->getInnerHits()   // array    -- With $groupBy, the group's next best hits
$result->getDistance()    // float|null -- With $distance, or a $sortBy with a center, in meters
```

`getHighlights()` maps each field named in `$highlight` to its highlighted fragments (best first); a field that did not highlight is absent from the array, and it returns `[]` when `$highlight` was not requested. See [Highlighting](#highlighting).

With `$groupBy`, `getGroupKey()` returns the value the result's group shares (a `string`, `int`, `float` or `bool`, or a datetime as an RFC 3339 `string`; `null` for a hit without a value) and `getInnerHits()` returns the group's next best `SearchResult`s in ranking order, each with the same group key and no inner hits of its own. An ungrouped search returns `null` and `[]`. See [GroupBy](#groupby).

With `$distance`, or a `$sortBy` with a `$center`, `getDistance()` returns how far the closest point of the document is from the center, in meters, in the inner hits of a group too. It returns `null` for a document without a point, and when neither was given. See [DistanceFrom](#distancefrom) and [SortBy](#sortby).

---

## Fusion algorithms

### RRF

```php
new \Laurus\RRF(float $k = 60.0)
```

Reciprocal Rank Fusion. Merges lexical and vector result lists by rank position. `$k` is a smoothing constant; higher values reduce the influence of top-ranked results. `$k` must be finite and at least 0; the search throws `\ValueError` otherwise (Issue #1540).

### WeightedSum

```php
new \Laurus\WeightedSum(float $lexicalWeight = 0.5, float $vectorWeight = 0.5)
```

Normalises both score lists independently, then combines them as `$lexicalWeight * lexical_score + $vectorWeight * vector_score`. Each weight must be in `[0.0, 1.0]`, and at least one greater than 0; the search throws `\ValueError` otherwise instead of clamping them (Issue #1540).

---

## Text analysis

### SynonymDictionary

```php
$dict = new \Laurus\SynonymDictionary();
$dict->addSynonymGroup(["fast", "quick", "rapid"]);
```

A dictionary of synonym groups. All terms in a group are treated as synonyms of each other.

### WhitespaceTokenizer

```php
$tokenizer = new \Laurus\WhitespaceTokenizer();
$tokens = $tokenizer->tokenize("hello world");
```

Splits text on whitespace boundaries and returns an array of `Token` objects.

### SynonymGraphFilter

```php
new \Laurus\SynonymGraphFilter(SynonymDictionary $dictionary, bool $keepOriginal = true, float $boost = 1.0)
```

| Parameter | Description |
| :--- | :--- |
| `$dictionary` | Source synonym groups. |
| `$keepOriginal` | When `true` (default), keep the original token alongside the synonyms. |
| `$boost` | The weight of each synonym, on its first word's token; the other words of a multi-word synonym keep `1` (default `1.0`, no weighting). |

```php
$filter = new \Laurus\SynonymGraphFilter($dictionary, true, 1.0);
$expanded = $filter->apply($tokens);
```

Token filter that expands tokens with their synonyms from a `SynonymDictionary`.

### Token

```php
$token->getText()               // string  -- The token text
$token->getPosition()           // int     -- Position in the token stream
$token->getStartOffset()        // int     -- UTF-8 byte start offset in the original text
$token->getEndOffset()          // int     -- UTF-8 byte end offset in the original text
$token->getBoost()              // float   -- Score boost factor (1.0 = no adjustment)
$token->isStopped()             // bool    -- Whether removed by a stop filter
$token->getPositionIncrement()  // int     -- Difference from the previous token's position
$token->getPositionLength()     // int     -- Number of positions spanned
$token->getTokenType()          // ?string -- Token type, e.g. "alphanum"
```

The offsets count bytes, as PHP strings do, so `substr($text, $start, $end - $start)` gives the token's text.

`getTokenType()` returns one of `"alphanum"`, `"num"`, `"cjk"`, `"katakana"`, `"hiragana"`, `"hangul"`, `"punctuation"`, `"whitespace"`, `"synonym"`, `"email"`, `"url"` and `"other"`, or `null`. `SynonymGraphFilter::apply()` keeps each token's offsets and type, and gives each synonym it inserts the type `"synonym"` and the offsets of the words it replaces.

---

## Field value types

PHP values are automatically converted to Laurus `DataValue` types:

| PHP type | Laurus type | Notes |
| :--- | :--- | :--- |
| `null` | `Null` | |
| `true` / `false` | `Bool` | |
| `int` | `Int64` | |
| `float` | `Float64` | |
| `string` | `Text` | |
| `array` of `int` (sequential) | `Int64Array` | Multi-valued integer field; vector fields cast the array to `f32`. An empty `array` is an empty `Int64Array` |
| `array` of numerics (sequential) | `Float64Array` | Multi-valued float field (integers widened); vector fields cast the array to `f32` |
| `array` with `"lat"`, `"lon"` | `Geo` | Two `float` values |
| `array` with `"x"`, `"y"`, `"z"` | `GeoEcef` | Three `float` values, meters (3D ECEF Cartesian) |
| `array` of `["lat" => .., "lon" => ..]` arrays | `GeoArray` | Sequential array; requires `$multiValued = true` on the field |
| `array` of `["x" => .., "y" => .., "z" => ..]` arrays | `GeoEcefArray` | Sequential array; requires `$multiValued = true` on the field |
| `array` of numeric lists (sequential, e.g. `[[0.1, 0.2], [0.3, 0.4]]`) | `VectorArray` | Token vectors of a multi-vector field (Issue #1351). The inner arrays are lists, not keyed geo points, so the two never collide. Integers are widened; a `bool` or `string` element throws `\TypeError` ("token vector N must hold only numbers"). The vector count and dimension are checked against the field (`\ValueError`). Not stored: `getDocuments` and search results omit the field |
| `string` (ISO 8601) | `DateTime` | Parsed from ISO 8601 format |
| `array` of ISO 8601 strings (sequential) | `DateTimeArray` | Chosen only when every element parses as ISO 8601. Requires `$multiValued = true` on the field |
| `array` of `string` (sequential, not all ISO 8601) | `TextArray` | Multi-valued text field (Issue #1175); read back as an array of strings. Requires `$multiValued = true` on the field. On a declared multi-valued `Bytes` field, the same array of base64 strings is instead decoded element-wise (Issue #1176) |
| `array` of `bool` (sequential) | `BoolArray` | All elements must be `bool`; a mixed array such as `[true, 1]` is an error ("numeric array elements must be numeric"). Requires `$multiValued = true` on the field |
