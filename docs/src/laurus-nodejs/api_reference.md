# API Reference

## Integer arguments

An integer argument or option field — a count, size, position or distance such as `limit`, `offset`, `dimension`, `m`, `maxEdits`, `slop`, `groupSize` or a token's `position` — takes an integer from 0 to 4294967295. Anything else (a negative number, a fraction, `NaN`, `Infinity` or a number above 4294967295) throws an `InvalidArg` error naming the method and the argument, or a method that returns a promise rejects with one (Issue #1612):

```text
Schema.addHnswField: m must be an integer from 0 to 4294967295, got -1
Index.search: highlight.fragmentSize must be an integer from 0 to 4294967295, got 1.5
```

Such a value used to become another number without an error: `-1` became 4294967295, `1.5` became 1 and 4294967296 became 0. An integer in the range behaves as before, and the checks of the engine (such as a `dimension` greater than 0) still apply. `WalSyncPolicy.group`'s `maxIntervalMs` is a number of milliseconds instead; see [WAL sync policy / durability](#wal-sync-policy--durability). The limits of `QueryCacheLimits` are numbers of bytes, up to `Number.MAX_SAFE_INTEGER`; see [Query cache limits](#query-cache-limits).

## Object arguments

A document, an options object (`highlight`, `rescore`, `groupBy`, `spellCorrection`, `sortBy`, `distance`, `SearchRequest`'s options, and the options of `suggest` and `suggestPhrase`), an `addAnalyzer` component and an `addEmbedder` config are read with their own enumerable keys only, at every depth: the keys `JSON.stringify` writes (Issue #2014). A key the object only inherits, from its prototype or a getter of its class, is neither read nor refused, as the HTTP gateway never receives it. The values are converted as before: a `Date`, for one, is not turned into a string as `JSON.stringify` turns it.

```javascript
// The prototype's `extra` is not refused, and the prototype's `numSug` is not read.
await index.suggest("body", "serch", Object.assign(Object.create({ extra: 1, numSug: 3 }), { maxEdits: 1 }));
// A key a library adds to Object.prototype is not refused either, and not stored in a document.
```

So a document keeps only its own keys as fields, and an options object refuses only an unknown key of its own. Before, a key the object inherited was refused by `suggest`, `suggestPhrase`, `spellCorrection`, `addAnalyzer` and `addEmbedder`, stored as a field of a document, and read when the options object declared it. The vertices of the geo queries and the tokens `SynonymGraphFilter.apply` takes are read by their declared keys, inherited ones included, as before.

## Index

The primary entry point. Wraps the Laurus search engine.

```typescript
class Index {
  static create(
    path?: string | null,
    schema?: Schema,
    walSyncPolicy?: WalSyncPolicy,
    commitPolicy?: CommitPolicy,
    queryCacheLimits?: QueryCacheLimits,
  ): Promise<Index>;
}
```

### Factory method

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `path` | `string \| null` | `null` | Directory for persistent storage. `null` creates an in-memory index. When given, the directory follows the `<path>/schema.toml` + `<path>/store/` layout `laurus-cli create index`/`--index-dir` uses, so an index built here can also be opened by the CLI (and vice versa). See below. |
| `schema` | `Schema` | empty | Schema definition. Only meaningful when *creating* a new file-backed index (or an in-memory one); must be omitted when reopening an existing file-backed index -- the persisted schema is loaded instead. An empty schema is used when omitted for a new index. |
| `walSyncPolicy` | `WalSyncPolicy` | per-record | WAL durability policy. Omit to keep the default per-record `fsync`. See [WAL sync policy / durability](#wal-sync-policy--durability). |
| `commitPolicy` | `CommitPolicy` | manual | Auto-commit policy. Omit to keep the default manual policy (the caller drives every `commit()`). See [Commit policy / auto-commit](#commit-policy--auto-commit). |
| `queryCacheLimits` | `QueryCacheLimits` | 512 MiB and 128 MiB | Limits of the memory that the query caches take. Omit to keep the defaults. See [Query cache limits](#query-cache-limits). |

**Creating vs. reopening a file-backed index** (`path` given): if `<path>/schema.toml` does not yet exist, this call **creates** a new index and persists `schema` (or an empty schema, if omitted) to it. If `<path>/schema.toml` already exists, this call **reopens** the index -- `schema` must be omitted, or the call throws (it would be ambiguous which schema should win). It also throws if `path` contains an index in the layout used before this convention was introduced (segment files directly under `path`, no `schema.toml`), and if `path` has a `store/` but no `schema.toml` (Issue #1560): the `store/` may hold the documents of an earlier index, so nothing is written or removed. Restore `schema.toml` to open that index, or remove `store/` to create a new one. A version older than this check opened such a `store/` as the new index's storage and served its documents. If another call (in this process or another) is creating or opening an index at `path` at the same moment, the call throws at once instead of waiting; try again once it has finished (Issue #1665).

### Methods

| Method | Description |
| :--- | :--- |
| `putDocument(id, doc)` | Upsert a document. Replaces all existing versions. A `doc` that is not an object, or a value that cannot be converted, rejects with `InvalidArg` (Issue #1630). |
| `addDocument(id, doc)` | Append a document chunk without removing existing versions. |
| `putDocuments(docs)` | Batched upsert. `docs` is an `Array<[id, doc]>` applied in order with one WAL fsync per batch (duplicate ids dedup, last wins). Fails fast at the first bad entry; the applied prefix is not rolled back. A document the engine rejects rejects with the code `putDocument` gives it (`InvalidArg` for a caller's mistake such as a reserved field name), with a message naming its position and id: `batch ingest failed at doc 1 (id 'b') after 1 documents were applied: ...` (Issue #1627). Each element must be an `[id, doc]` pair of a string and an object: a malformed pair, and a document whose content cannot be converted, reject with `InvalidArg` and the position in front of the message: `documents[1]: ...` (Issue #1630). |
| `addDocuments(docs)` | Batched chunk append. Like `putDocuments`, errors included, but repeated ids accumulate as separate versions. |
| `getDocuments(id)` | Return all stored versions for the given ID. |
| `deleteDocuments(id)` | Delete all versions for the given ID. |
| `commit()` | Flush writes and make pending changes searchable. |
| `flushWal()` | Force a durable WAL barrier. See [WAL sync policy / durability](#wal-sync-policy--durability). |
| `search(query, limit?, offset?, highlight?, rescore?, groupBy?, trackTotalHits?, spellCorrection?, sortBy?, distance?)` | Search with a DSL string. `trackTotalHits` asks for the total hit count; see [Total hits](#total-hits). `spellCorrection` corrects the spelling of the query when the search finds few documents; see [Spell correction](#spell-correction). `rescore` reorders the top results by late interaction; see [Late-interaction rescore](#late-interaction-rescore). `groupBy` groups the results by a field's value; see [Result grouping](#result-grouping). `sortBy` orders the results by a field's value or by distance, and `distance` returns each result's distance from a point; see [Sorting and distances](#sorting-and-distances). |
| `searchTerm(field, term, limit?, offset?, highlight?)` | Search with an exact term match. |
| `searchVector(field, vector, limit?, offset?)` | Search with a pre-computed vector, whose components must be finite (see [VectorQuery](#vectorquery)). |
| `searchVectorText(field, text, limit?, offset?)` | Search with text (auto-embedded). |
| `searchWithRequest(request)` | Search with a `SearchRequest`, whose `trackTotalHits` asks for the total hit count. |
| `searchBatch(queries, limit?, offset?, highlight?, groupBy?, trackTotalHits?, spellCorrection?, sortBy?, distance?)` | Execute multiple DSL string queries in parallel. Returns `Promise<SearchResponse[]>`: `responses[i]` is the response of `queries[i]`, with its own `totalHits` and `spellCorrection`. Empty input returns `[]`. `highlight`, `groupBy`, `trackTotalHits`, `spellCorrection`, `sortBy` and `distance` apply identically to every query. For an element that is not a string, the promise rejects with code `StringExpected` and a message naming its position (`queries[1]: expected a DSL string, got a number`); for a query the engine rejects, with the error `search` gives that query, its message starting with the query's position (`queries[1]: ...`) (Issue #1627). |
| `stats()` | Return index statistics (`documentCount`, `vectorFields`). |
| `suggest(field, text, options?)` | Suggest spelling corrections for each word of a text from the terms of an indexed Text field (Issue #1945). See [Spelling suggestions](#spelling-suggestions). |
| `suggestPhrase(field, text, options?)` | Suggest corrections of a whole text from a field of shingles, as Elasticsearch's phrase suggester does (Issue #2004). See [Phrase suggestions](#phrase-suggestions). |

All document methods, search methods and `suggest` are async
and return Promises. `stats()` is synchronous. Every search method resolves
to a [`SearchResponse`](#searchresponse), whose `results` holds the page of
results (Issue #1472); only `search`, `searchWithRequest` and `searchBatch`
can ask for its `totalHits`.

`stats()` returns an object shaped like:

```typescript
interface IndexStats {
  documentCount: number;
  vectorFields: Record<string, { count: number; dimension: number }>;
}
```

### Spelling suggestions

`suggest(field, text, options?)` suggests spelling corrections for each word of a text from the terms of an indexed Text field, as Elasticsearch's term suggester does (Issue #1945). The text is analyzed with the field's analyzer, and every token is checked on one snapshot of the committed index; see [Suggestions for a Text](../laurus/spelling_correction.md#suggestions-for-a-text). Over the four chunks of the [HTTP gateway's grouping example](../laurus-server/http_gateway.md#search-with-grouping):

```javascript
console.log(JSON.stringify(await index.suggest("body", "Rust ownrship ruls")));
// {"tokens":[{"field":"body","token":"rust","startOffset":0,"endOffset":4,"suggestions":[]},{"field":"body","token":"ownrship","startOffset":5,"endOffset":13,"suggestions":[{"word":"ownership","score":0.875,"freq":1}]},{"field":"body","token":"ruls","startOffset":14,"endOffset":18,"suggestions":[{"word":"rules","score":0.75,"freq":1},{"word":"rust","score":0.5,"freq":3}]}]}
```

The promise resolves to `{ tokens }`, with one entry per token, in the order the analyzer gives them: the field (Issue #1960), the token as analyzed, its byte offsets in the text (in UTF-8) and its suggestions, best first, each with its word, score and document frequency. A token without suggestions has an empty list: "rust" is in the index, so in the default mode it gets none. A token is never its own suggestion.

`options` (`SuggestOptions`) holds the settings of `SuggestRequest` in camelCase, described under [The Request](../laurus/spelling_correction.md#the-request). An option left out, `undefined` or `null` keeps its default, and an option the method does not take is not reported when it is `undefined` or `null`, as for the HTTP gateway:

| Option | Default | Description |
| :--- | :--- | :--- |
| `numSug` | `5` | The most suggestions per token, 1 or more |
| `suggestMode` | `"when_not_in_index"` | When a token gets suggestions: `"when_not_in_index"` (only a token no document holds), `"more_popular"` (only words more documents hold than hold the token) or `"always"`, in any ASCII case |
| `maxEdits` | `2` | The most edits between a suggestion and the token, 1 or 2 |
| `minPrefix` | `1` | How many leading code points a suggestion shares with the token |
| `maxInspections` | `5` | How many candidates are kept for each suggestion asked for, 1 or more |
| `accuracy` | `0.5` | The least score of a suggestion, by the string distance (`1 - edits / length` by default) |
| `thresholdFrequency` | `0` | How many documents a suggestion must be in: from 1 up, a whole number it must be in more than; below 1, a fraction of the documents |
| `minQueryLength` | `4` | The shortest token, in code points, that gets suggestions |
| `maxQueryLength` | no limit | The longest token, in code points, that gets suggestions, at least `minQueryLength` |
| `maxQueryFrequency` | `0.01` | The most documents that can hold a token that gets suggestions: from 1 up, a whole number; below 1, a fraction of the documents |
| `comparator` | `"noisy_channel"` | The order of the suggestions: `"noisy_channel"` (by a noisy-channel score of the document frequency and the edits), `"score"` (by score, then document frequency; Lucene's default) or `"frequency"` (by document frequency, then score) |
| `stringDistance` | `"internal"` | The string distance that scores the candidates (Issue #1994): `"internal"` (`1 - edits / length`, the length being the shorter in code points), `"damerau_levenshtein"` (the same values), `"levenshtein"` (`1 - edits / length`, the length being the longer in UTF-16 code units, a swap two edits), `"jaro_winkler"` or `"ngram"`, as Elasticsearch's `string_distance`, in any ASCII case |

The promise rejects for an option the method does not take, a value of the wrong type, a count that is not an integer from 0 to 4294967295, a mode, comparator or string distance name laurus does not read, a field that is not an indexed Text field, and a setting out of range:

```text
Error: Invalid argument: unknown suggest mode "missing", expected one of: when_not_in_index, more_popular, always
Error: Index.suggest: unknown field `size`, expected one of `numSug`, `suggestMode`, `maxEdits`, `minPrefix`, `maxInspections`, `accuracy`, `thresholdFrequency`, `minQueryLength`, `maxQueryLength`, `maxQueryFrequency`, `comparator`, `stringDistance`
```

A `NaN` or infinite number in `options` is refused by napi-rs itself, with `Failed to convert js number to serde_json::Number`, thrown when the method is called rather than through the promise, as for `search`'s `trackTotalHits`.

### Phrase suggestions

`suggestPhrase(field, text, options?)` suggests corrections of a whole text, as Elasticsearch's phrase suggester does (Issue #2004). Each word's candidates come from the terms of an indexed Text field, and each combination of them is scored by how likely each word was written for its candidate and how likely the candidates follow each other in the field, so that of two candidates the one that fits the next word wins; see [Phrase Suggestions](../laurus/spelling_correction.md#phrase-suggestions). The field must be analyzed with a `shingle` filter that emits unigrams, so that its terms hold the words and their runs of 2 to 3 words; index the text a second time in that field. With the HTTP gateway's [phrase suggestion example](../laurus-server/http_gateway.md#phrase-suggestions):

```javascript
const schema = new Schema();
schema.addAnalyzer("words", { type: "regex" }, undefined, [{ type: "lowercase" }]);
schema.addAnalyzer("shingles", { type: "regex" }, undefined, [
  { type: "lowercase" },
  { type: "shingle", min_shingle_size: 2, max_shingle_size: 3 },
]);
schema.addTextField("title", true, true, true, true, "words");
schema.addTextField("title_shingles", false, true, true, true, "shingles");
schema.setDefaultFields(["title"]);
const index = await Index.create(null, schema);
const titles = ["noble warriors", "nobel prize", "ball game", "bell tower", "bell tower", "bell tower"];
for (const [i, title] of titles.entries()) {
  await index.putDocument(String(i + 1), { title, title_shingles: title });
}
await index.commit();

console.log(JSON.stringify(await index.suggestPhrase("title_shingles", "noble prize", {
  suggestMode: "always",
  preTag: "<em>",
  postTag: "</em>",
})));
// {"suggestions":[{"text":"nobel prize","score":0.2738218307495117,"highlighted":"<em>nobel</em> prize"}]}
console.log(JSON.stringify(await index.suggestPhrase("title_shingles", "noble prize", {
  suggestMode: "always",
  confidence: 0,
})));
// {"suggestions":[{"text":"nobel prize","score":0.2738218307495117},{"text":"noble prize","score":0.06113471835851669}]}
```

"noble prize" is a real-word error: "noble" is a word the field holds, so it gets candidates only with `suggestMode: "always"`. The promise resolves to `{ suggestions }`, best first, each with its `text` (the analyzed words, joined by spaces), its `score`, and, when `preTag` and `postTag` ask for it, its `highlighted` text, with each run of changed words between the tags. Only those that score above the text as written times `confidence` (1.0 by default) are returned; with a `confidence` of 0, the text as written follows. In the default mode a word the field lacks gets candidates: `"nobl prize"` gets "nobel prize", then "noble prize".

`options` (`PhraseSuggestOptions`) holds the settings of `PhraseSuggestRequest` in camelCase, described under [The Phrase Request](../laurus/spelling_correction.md#the-phrase-request). An option left out, `undefined` or `null` keeps its default, and an option the method does not take is not reported when it is `undefined` or `null`, as for `suggest`:

| Option | Default | Description |
| :--- | :--- | :--- |
| `size` | `5` | The most suggestions returned, 1 to 100 |
| `gramSize` | the field's shingle filter's `max_shingle_size`, else `1` | The largest n-gram scored, 1 or more |
| `realWordErrorLikelihood` | `0.95` | The channel score of a word kept as written, above 0 |
| `confidence` | `1.0` | A suggestion must score above the text as written times this, 0 or more; `0` returns the best suggestions whatever they score |
| `maxErrors` | `0.5` | The most words a suggestion changes, above 0: from 1, a number; below 1, a share of the words, at least 1 |
| `separator` | `" "` | What joins an n-gram's words in the field's terms: the shingle filter's `token_separator`, not empty |
| `tokenLimit` | `10` | A text of this many words or more gets no suggestion, 1 to 1000 |
| `smoothing` | stupid backoff, `0.4` | How an n-gram the field holds rarely or never gets a probability: an object with exactly one of the keys `stupidBackoff` (`{ discount: 0.4 }`), `laplace` (`{ alpha: 0.5 }`) and `linearInterpolation` (`{ trigramLambda: 0.6, bigramLambda: 0.3, unigramLambda: 0.1 }`). A `discount` or `alpha` left out keeps the value shown; the three lambdas are required and must sum to 1 |
| `preTag`, `postTag` | none | The tags around each run of changed words in a suggestion's `highlighted`, both or neither |
| `numSug` | `5` | The most candidates per word, 1 or more |
| `suggestMode` | `"when_not_in_index"` | When a word gets candidates, as for `suggest`. A word the field holds gets none in `"when_not_in_index"`, so a real-word error needs `"always"` |
| `comparator` | `"score"` | The order of a word's candidates before the most promising are kept: `"score"`, `"noisy_channel"` or `"frequency"` |
| `maxEdits`, `minPrefix`, `maxInspections`, `accuracy`, `thresholdFrequency`, `minQueryLength`, `maxQueryLength`, `maxQueryFrequency`, `stringDistance` | as for `suggest` | The candidates' checker, with the same types |
| `readings` | `false` | Also offer each word the terms of the field that read as it does, for a Japanese word typed with the wrong kanji for its reading; the field must record readings (Issue #2019; [Reading Candidates](../laurus/spelling_correction.md#reading-candidates)) |

The promise rejects as for `suggest`, and also for a `preTag` without a `postTag` or the reverse, and for a malformed `smoothing`, naming the key; a `smoothing` or a model's value that is not an object rejects with code `ObjectExpected`:

```text
Error: Index.suggestPhrase: smoothing must have exactly one of `stupidBackoff`, `laplace` and `linearInterpolation`
Error: Index.suggestPhrase: unknown field `beta` in smoothing.laplace, expected `alpha`
Error: Invalid argument: suggest_phrase: size must be 1 to 100, got 0
```

### Spell correction

`search`, `searchBatch` and `SearchRequest` take `spellCorrection` (Issue #1960), which corrects the spelling of the query when the search finds few documents, as Solr's spell-check component with collation does: each word gets suggestions, their combinations make up collations, best first, and the collations are searched. See [Spell Correction in a Search](../laurus/spelling_correction.md#spell-correction-in-a-search). It is an object (`SpellCorrectionOptions`) with any of the keys of the HTTP gateway's `"spell_correction"` in camelCase; one left out, `undefined` or `null` keeps its default, and `{}` corrects with the defaults:

| Option | Default | Description |
| :--- | :--- | :--- |
| `field` | the schema's first default field | Where a word of the query with no field is checked: an indexed Text field |
| `suggestBelow` | `10` | The words get suggestions when the search's total is below this; `0` never asks |
| `replaceBelow` | `0` | When the search's total is below this and a collation finds documents, the response's results and total are those of the first collation found |
| `maxCollations` | `1` | The most collations returned, each one that found documents, 1 or more |
| `maxCollationTries` | `1` | How many combinations of the suggestions are taken, best first, to find the collations, 1 or more and at most the engine's limit (100 by default); each that changes the query string is searched. More combinations need `numSug` above 1 |
| `breakWords` | `false` | Whether a word is also split into two terms of its field ("icecream" into "ice cream", a phrase in the collation), as Solr's `WordBreakSolrSpellChecker` does (Issue #1998; [Word Breaks](../laurus/spelling_correction.md#word-breaks)) |
| `combineWords` | `false` | Whether two adjacent words are also joined into one term of their field ("ice cream" into "icecream") (Issue #1998) |
| `languageModel` | none: Solr's order | Order the collations to try by an n-gram language model over a field of shingles (Issue #2004; [Ordering by a Language Model](../laurus/spelling_correction.md#ordering-by-a-language-model)): an object (`LanguageModelOptions`) with `field`, required, the indexed Text field of shingles whose n-grams are counted, and `smoothing` (as for [`suggestPhrase`](#phrase-suggestions)), `realWordErrorLikelihood` (`0.95`), `maxErrors` (a number from 1, a share of the query's words below; every word by default), `gramSize` (the field's shingle filter's `max_shingle_size`, 1 without one), `separator` (`" "`) and `confidence` (Issue #2019: a collation is tried only when it scores above the query as written times it; no bound by default, 1 with `readings`), each left out, `undefined` or `null` for its default |
| `readings` | `false` | With a `languageModel`, also suggest each word the terms of its field that read as it does, for a Japanese word typed with the wrong kanji for its reading; the field must record readings (Issue #2019; [Reading Candidates](../laurus/spelling_correction.md#reading-candidates)) |
| `numSug` | `1` | The most suggestions per word, 1 or more. In `"always"` mode a word the index holds is its own first suggestion, before these |
| `suggestMode`, `maxEdits`, `minPrefix`, `maxInspections`, `accuracy`, `thresholdFrequency`, `minQueryLength`, `maxQueryLength`, `maxQueryFrequency`, `comparator`, `stringDistance` | as for `suggest` | The options of [`suggest`](#spelling-suggestions), with the same types |

It is the 8th argument of `search`, after `trackTotalHits`, the 7th of `searchBatch`, and the `spellCorrection` option of `SearchRequest`. Over the four chunks of the suggestions' example:

```javascript
const request = new SearchRequest({
  queryDsl: "body:ownrship body:ruls",
  trackTotalHits: true,
  spellCorrection: { replaceBelow: 1 },
});
const response = await index.searchWithRequest(request);
console.log(JSON.stringify(response.spellCorrection));
// {"suggestions":[{"field":"body","token":"ownrship","startOffset":5,"endOffset":13,"suggestions":[{"word":"ownership","score":0.875,"freq":1}]},{"field":"body","token":"ruls","startOffset":19,"endOffset":23,"suggestions":[{"word":"rules","score":0.75,"freq":1}]}],"collations":[{"query":"body:ownership body:rules","corrections":[{"token":"ownrship","startOffset":5,"endOffset":13,"word":"ownership"},{"token":"ruls","startOffset":19,"endOffset":23,"word":"rules"}],"totalHits":{"value":1,"relation":"eq"}}],"replaced":true}
console.log(JSON.stringify(response.results.map((r) => r.id))); // ["manual"]
```

The query finds no document, so each word gets suggestions, with its byte offsets in the query string. The collation finds one, and `replaceBelow` 1 makes its results the response's. Each collation has the corrected `query`, its `totalHits`, counted as `trackTotalHits` asks (absent when it asks for none), and the `corrections` that make it up. The response's `spellCorrection` is described under [SearchResponse](#searchresponse); it is absent when the search did not ask. `searchBatch` corrects each query.

With `numSug` 2, "ruls" gets "rules" and "rust", and both combinations find documents (Issue #1991):

```javascript
const several = await index.search(
  "body:ownrship body:ruls",
  undefined,
  undefined,
  undefined,
  undefined,
  undefined,
  undefined,
  { numSug: 2, maxCollationTries: 4, maxCollations: 3 },
);
console.log(JSON.stringify(several.spellCorrection.collations.map((c) => c.query)));
// ["body:ownership body:rules","body:ownership body:rust"]
```

`languageModel` tries the collations in the order of an n-gram language model over a field of shingles, instead of Solr's (Issue #2004). Over the index of [Phrase suggestions](#phrase-suggestions), "bxll" gets "bell", in three documents, before "ball", in one, so Solr's order tries "bell game" first; the field of shingles holds "ball game", so the model tries it first:

```javascript
const correction = { numSug: 2, maxCollations: 2, maxCollationTries: 2 };
const queries = (response) => response.spellCorrection.collations.map((c) => c.query);
const search = (query, spellCorrection) =>
  index.search(query, undefined, undefined, undefined, undefined, undefined, undefined, spellCorrection);
console.log(JSON.stringify(queries(await search("bxll game", correction))));
// ["bell game","ball game"]
console.log(JSON.stringify(queries(await search("bxll game", {
  ...correction,
  languageModel: { field: "title_shingles" },
}))));
// ["ball game","bell game"]
```

The counts, `maxCollations`, `maxCollationTries`, `suggestBelow` and `replaceBelow` are integers from 0 to 4294967295, as every integer argument is. The object is read as `suggest`'s options are: a value that is not an object rejects with code `ObjectExpected`; a key it does not take, a value of the wrong type and a count out of range reject with code `InvalidArg`, the error naming `spellCorrection` (`spellCorrection.numSug` for a count, `spellCorrection.languageModel` for a key of the language model); and a key it does not take is not reported when it is `undefined` or `null`, as for the HTTP gateway. A mode, comparator or string distance name laurus does not read, and a value the engine refuses, reject with the engine's error, as for `suggest`:

```text
Error: Index.search: spellCorrection: unknown field `size`, expected one of `field`, `suggestBelow`, `replaceBelow`, `maxCollations`, `maxCollationTries`, `breakWords`, `combineWords`, `languageModel`, `readings`, `numSug`, `suggestMode`, `maxEdits`, `minPrefix`, `maxInspections`, `accuracy`, `thresholdFrequency`, `minQueryLength`, `maxQueryLength`, `maxQueryFrequency`, `comparator`, `stringDistance`
Error: Invalid argument: spell_correction: num_sug must be 1 or more, got 0
```

The query of `search` is a DSL string, which the correction reads; `SearchRequest` must have a `queryDsl` (the engine refuses a correction of a query object).

### WAL sync policy / durability

For a persistent index, every write is appended to a write-ahead log (WAL).
By default **every** write waits for an `fsync` of its record, so it is fully
durable as soon as its Promise resolves. `Index.create` accepts an optional
`walSyncPolicy` to trade some durability for higher write throughput, and
`flushWal()` forces a durable barrier on demand.

```typescript
class WalSyncPolicy {
  static perRecord(): WalSyncPolicy;
  static group(
    maxRecords?: number,
    maxBytes?: number,
    maxIntervalMs?: number,
  ): WalSyncPolicy;
}
```

| Constructor | Description |
| :--- | :--- |
| `WalSyncPolicy.perRecord()` | Default. Every write is `fsync`ed before it returns; writes that wait at the same time share one `fsync`. |
| `WalSyncPolicy.group(...)` | Group commit. Batches `fsync` across writes. |

`group(...)` parameters (omit any argument to keep its default):

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `maxRecords` | `1024` | Flush once this many records have accumulated. |
| `maxBytes` | `1048576` (1 MiB) | Flush once this many unsynced bytes have accumulated. |
| `maxIntervalMs` | none | Optional periodic flush timer (milliseconds). Omit to disable the timer. `0` (or any value below `1`) runs no timer but syncs every append. |

With group commit the WAL is flushed when **either** `maxRecords` or
`maxBytes` is reached, and always at `commit()`. A crash can lose up to the
last unsynced batch — the same trade-off as SQLite's `synchronous = NORMAL`.
Call `flushWal()` to force everything written so far to disk without a full
`commit()`.

| Method | Description |
| :--- | :--- |
| `flushWal()` | Force a durable WAL barrier now. Returns `Promise<void>`. |

```javascript
import { Index, WalSyncPolicy } from "laurus-nodejs";

// Opt into group commit with a 1-second periodic flush timer.
const policy = WalSyncPolicy.group(4096, undefined, 1000);
const index = await Index.create("./myindex", schema, policy);

for (let i = 0; i < 10000; i++) {
  await index.putDocument(`doc${i}`, { title: `Document ${i}` });
}

// Force a durable barrier without committing yet.
await index.flushWal();

await index.commit(); // also flushes the WAL
```

Omit `walSyncPolicy` (or pass `WalSyncPolicy.perRecord()`) to keep the
default, fully durable behaviour.

### Commit policy / auto-commit

By default the caller drives every `commit()`, so pending changes become
searchable only when you call it explicitly. `Index.create` accepts an
optional `commitPolicy` to let the engine auto-commit on an ingestion-driven
cadence instead, so writes are materialized without an explicit `commit()`.

```typescript
class CommitPolicy {
  static manual(): CommitPolicy;
  static everyDocs(n: number): CommitPolicy;
  static intervalMs(ms: number): CommitPolicy;
}
```

| Constructor | Description |
| :--- | :--- |
| `CommitPolicy.manual()` | Default. No auto-commit; the caller drives every `commit()`. |
| `CommitPolicy.everyDocs(n)` | Auto-commit after every `n` applied documents. |
| `CommitPolicy.intervalMs(ms)` | Auto-commit at least every `ms` milliseconds via a background timer (default: none). `0` disables auto-commit. **Native-only**; a no-op on wasm (no background threads). |

With `everyDocs(n)` the engine commits after every `n` applied documents,
counted across both singular and batch ingest — including every `n`
documents **within** a single batch. Passing `everyDocs(0)` is valid and
disables auto-commit, which is equivalent to `CommitPolicy.manual()`.

`intervalMs(ms)` is the time-based counterpart of `everyDocs(n)`: a background
timer auto-commits at least every `ms` milliseconds, so a trailing partial
batch is materialized even while ingestion is idle. It is **native-only** — on
wasm there are no background threads, so the engine treats `intervalMs` as a
no-op (the factory still constructs the value, but no timed commit happens
under WebAssembly).

`commitPolicy` is orthogonal to `walSyncPolicy`: `walSyncPolicy` governs WAL
`fsync` durability, while `commitPolicy` governs **when** the stores
materialize pending changes into a searchable commit. You can combine them
freely.

```javascript
import { Index, CommitPolicy } from "laurus-nodejs";

// Auto-commit after every 1000 applied documents.
const index = await Index.create(
  null,
  schema,
  undefined,
  CommitPolicy.everyDocs(1000),
);

for (let i = 0; i < 10000; i++) {
  await index.putDocument(`doc${i}`, { title: `Document ${i}` });
}
// The engine has already committed ten times; no explicit commit() needed.
```

Omit `commitPolicy` (or pass `CommitPolicy.manual()`) to keep the default,
caller-driven commit behaviour.

### Query cache limits

Searches keep what they read and compute, so that later searches need not do it
again. `queryCacheLimits` limits the memory that this takes, in bytes. Each limit
covers the whole index, however many segments it has (Issue #2105).

```typescript
class QueryCacheLimits {
  constructor(maxCacheMemory?: number, maxFilterCacheMemory?: number);
  get maxCacheMemory(): number;
  get maxFilterCacheMemory(): number;
}
```

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `maxCacheMemory` | 512 MiB | Memory that the posting lists and the statistics of the terms searched may take. See [Posting Cache](../concepts/search/lexical_search.md#posting-cache) for when to raise it. |
| `maxFilterCacheMemory` | 128 MiB | Memory that the documents filters match may take. See [Filter Result Cache](../concepts/search/lexical_search.md#filter-result-cache) for how many filters fit. |

A limit left out keeps its default. `0` turns the caches off: searches find the
same documents, but read and compute everything each time. No memory is reserved
up front. The limits are not stored in the index, so pass them each time you
open it.

A limit is an integer from 0 to `Number.MAX_SAFE_INTEGER`. Anything else throws
an `InvalidArg` error:

```text
QueryCacheLimits: maxCacheMemory must be an integer from 0 to 9007199254740991, got -1
```

```javascript
import { Index, QueryCacheLimits } from "laurus-nodejs";

// Up to 1 GiB of posting lists and term statistics.
const limits = new QueryCacheLimits(1024 * 1024 * 1024);
const index = await Index.create("./myindex", undefined, undefined, undefined, limits);

console.log(limits.maxCacheMemory, limits.maxFilterCacheMemory);
// 1073741824 134217728
```

---

## Schema

Defines the fields and index types for an `Index`.

```typescript
class Schema {
  constructor();
}
```

### Field methods

| Method | Description |
| :--- | :--- |
| `addTextField(name, stored?, indexed?, termVectors?, docValues?, analyzer?, multiValued?, positionIncrementGap?, highlightOffsets?, readings?)` | Full-text field (inverted index, BM25). `docValues` controls whether the value is also copied into DocValues, the column-oriented store sort/facet/aggregation read from (Issue #1047, default `true`); takes effect only when `stored` is also `true`. Pass `multiValued: true` to accept an array of strings (Issue #1175): a term query matches if any element contains the term, a phrase query never spans two elements unless its slop reaches `positionIncrementGap` (default 100; `0` numbers the elements as if concatenated), and values are read back as an array of strings. `analyzer` is the name of a parameter-less built-in (`"standard"`, `"english"`, `"keyword"`, `"simple"`, `"noop"`) or any custom name registered via `addAnalyzer`. For the parameterised Japanese preset (which requires a Lindera dictionary path), register a custom analyzer with a `lindera` tokenizer and reference it by name. Pass `true` as `highlightOffsets` to store the field's tokens for highlighting (Issue #1879): a search then highlights the field without analyzing each hit's text again. It takes effect only when the field is indexed and stored. Pass `true` as `readings`, the last argument, to record how the field's terms are read (Issue #2019), so that spell correction can suggest the terms that read as a typed word does; the analyzer has to give readings (a `lindera` tokenizer with `reading`), and it takes effect only when the field is indexed. |
| `addIntegerField(name, stored?, indexed?, multiValued?, docValues?)` | 64-bit integer field. Pass `multiValued: true` to accept arrays of integers (range queries match if any value satisfies the predicate). See `docValues` above. |
| `addFloatField(name, stored?, indexed?, multiValued?, docValues?)` | 64-bit float field. Pass `multiValued: true` to accept arrays of floats (range queries match if any value satisfies the predicate). See `docValues` above. |
| `addBooleanField(name, stored?, indexed?, multiValued?, docValues?)` | Boolean field. Pass `multiValued: true` to accept an array of booleans (a term query such as `flags:true` matches if any element equals the value; values are read back as an array of booleans). See `docValues` above. |
| `addBytesField(name, stored?, multiValued?)` | Raw bytes field. No `docValues` option: a `Bytes` value is never written to DocValues regardless. Pass `multiValued: true` to accept an array of base64 strings (Issue #1176), decoded element-wise by the schema-aware coercion the same way a single base64 string is; `Bytes` is never indexed, so unlike every other `multiValued` option this has no query-matching semantics — it only governs the stored shape and ingestion arity. Values are read back as an array of byte-integer arrays with MIME dropped, the same input/output asymmetry the scalar field already has. |
| `addGeoField(name, stored?, indexed?, multiValued?, docValues?)` | Geographic coordinate field. Pass `multiValued: true` to accept an array of `{ lat, lon }` objects (distance / bounding-box queries match if any point satisfies the predicate). See `docValues` above. |
| `addGeo3dField(name, stored?, indexed?, multiValued?, docValues?)` | 3D ECEF Cartesian point field (x, y, z in metres). Pass `multiValued: true` to accept an array of `{ x, y, z }` objects (distance / bounding-box / nearest queries match if any point satisfies the predicate). See [Geo3d concepts](../concepts/geo3d.md) and `docValues` above. |
| `addDatetimeField(name, stored?, indexed?, multiValued?, docValues?)` | UTC datetime field. Pass `multiValued: true` to accept an array of RFC 3339 strings (range queries match if any instant satisfies the predicate; values are read back as an array of RFC 3339 strings normalized to UTC). See `docValues` above. |
| `addHnswField(name, dimension, distance?, m?, efConstruction?, defaultEfSearch?, embedder?, quantizer?, subvectorCount?, rerankStorage?, pqCodebookPath?, baseWeight?)` | HNSW vector field. `baseWeight` sets this field's relative scoring priority when searched alongside other vector fields (Issue #1084); see [Vector Search → Weights](../concepts/search/vector_search.md#weights). |
| `addFlatField(name, dimension, distance?, embedder?, baseWeight?, quantizer?)` | Flat (brute-force) vector field. |
| `addIvfField(name, dimension, distance?, nClusters?, nProbe?, embedder?, baseWeight?, quantizer?)` | IVF vector field. |
| `addMultiVectorField(name, dimension, distance?, embedder?, storage?, poolFactor?)` | Multi-vector field holding a variable number of token vectors per document, for the [late-interaction rescore](#late-interaction-rescore) (Issue #1351); see [Multi-Vector Fields](../concepts/schema_and_fields.md#multi-vector-fields). `dimension` is the dimension of each token vector and must be greater than 0; `distance` is `"cosine"` (default) or `"dot_product"`. Both are checked when the field is added, which throws with code `InvalidArg`. `storage` sets the on-disk element kind of the token vectors (Issue #1346): `"f32"` (default, exact), `"f16"` (2x smaller), `"int8"` (~4x smaller), or `"binary"` (32x smaller, 1 bit per element; requires `"cosine"`); an unrecognized value, or `"binary"` with `"dot_product"`, also throws. `poolFactor` keeps about `1 / poolFactor` of each document's token vectors by averaging similar ones at index time (default `1`, all; `0` throws `InvalidArg`); see [Token pooling](../concepts/indexing/vector_indexing.md#token-pooling). `embedder` names a token-level (`"candle_colbert"`) embedder, which embeds text values and rescore query text. The field is not searchable on its own, and its token vectors are not stored, so `getDocuments` and search results do not return them. |
| `addEmbedder(name, config)` | Register a named embedder. See [Embedders](#embedders). |
| `addAnalyzer(name, tokenizer, charFilters?, tokenFilters?)` | Register a custom analyzer definition. `tokenizer` is required; `charFilters`/`tokenFilters` are optional arrays of objects. Each object uses the same `{ type: "...", ... }` shape as the schema TOML/JSON format (see below) — keys stay snake_case, matching that wire format. A name reserved for a built-in analyzer (`standard`, `keyword`, `english`, `simple`, `noop`) throws, and so does `Index.create` with a new index's schema that defines one (e.g. loaded with `fromToml`). Semantic validity (e.g. a malformed regex) is checked when the schema is used to build an `Index`, not here. |
| `analyzerNames()` | Return the names of custom analyzers registered via `addAnalyzer` or loaded from TOML. |
| `Schema.fromToml(tomlStr)` *(static)* | Parse a schema from a TOML string, in the same format `laurus-cli create index --schema` accepts. |
| `Schema.fromTomlFile(path)` *(static)* | Load a schema from a TOML file. |
| `toToml()` | Serialize this schema to a TOML string in the same format `laurus-cli` accepts. |
| `toTomlFile(path)` | Write this schema to a TOML file. |
| `setDefaultFields(fields)` | Set default search fields. |
| `setDynamicFieldPolicy(policy)` | Set how undeclared fields are handled. `policy` is `"strict"`, `"dynamic"` (default), or `"ignore"`. See notes below. |
| `dynamicFieldPolicy()` | Return the current policy as a lowercase string. |
| `fieldNames()` | Return all field names. |
| `toString()` | Return a string representation of the schema (`"Schema(fields=[...])"`). |

**Vector quantization & rerank storage** (HNSW fields; `quantizer` also on Flat and IVF fields):

- `quantizer` — `"scalar_8bit"` (default, 4× compression), `"float16"` (IEEE 754 half precision, 2× compression, nothing to train; Issue #623) or `"product_quantization"` for higher compression. Product quantization requires `subvectorCount` (must divide `dimension`). `addFlatField` and `addIvfField` take `quantizer` as their last argument and accept `"scalar_8bit"` and `"float16"`; `"product_quantization"` is HNSW-only and throws there.
- `rerankStorage` — set to `"f32"` to write a full-precision `*.hnsw.f32` sidecar enabling exact Stage-2 rerank; omit to keep the int8-only segment.
- `pqCodebookPath` — storage-relative file name of a shared PQ codebook (Issue #631), trained once via the `laurus train pq-codebook` CLI command. Only meaningful with `quantizer: "product_quantization"`; commits then encode against the pre-trained codebook instead of re-training k-means per segment. Omit to keep per-segment training.

Every `add*Field` method above throws when `name` starts with `_` (other than `_id`) or holds `:`, and adds nothing. A schema loaded with `fromToml` / `fromTomlFile` keeps accepting such a field, so a persisted schema still loads; creating a new `Index` from it throws. Opening an existing index whose schema, or whose segments, hold a field name with `:` throws as well. See [Field Naming](../laurus-cli/schema_format.md#field-naming).

A key the schema format does not declare throws an error naming the key, instead of a setting that silently keeps its default (Issue #1700): in an `addAnalyzer` component (also one that takes no parameters, such as `{ type: "lowercase", words: ["the"] }`), in an `addEmbedder` `config`, and in the TOML of `fromToml` / `fromTomlFile`, as in ``invalid tokenizer: unknown field `gap` ...``. So does opening an index whose `schema.toml` holds such a key (edited by hand, or written by a newer laurus); the message names the file and the key.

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

### Analyzer components

Used by `addAnalyzer(name, tokenizer, charFilters?, tokenFilters?)` and by
the `[analyzers.<name>]` TOML section. `tokenizer` is a single object;
`charFilters`/`tokenFilters` are arrays of objects, applied in array order.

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

**Char filters** (`charFilters`, applied to raw text before tokenization):

| `type` | Required keys | Optional keys |
| :--- | :--- | :--- |
| `"unicode_normalization"` | `form` (`"nfc"`/`"nfd"`/`"nfkc"`/`"nfkd"`) | -- |
| `"pattern_replace"` | `pattern`, `replacement` | -- |
| `"mapping"` | `mapping` (object of string replacements) | -- |
| `"japanese_iteration_mark"` | -- | `kanji` (default `true`), `kana` (default `true`) |

**Token filters** (`tokenFilters`, applied to the token stream after tokenization):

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

```javascript
const schema = new Schema();
schema.addAnalyzer(
  "ja_ipadic",
  { type: "lindera", mode: "normal", dict: "/var/lib/lindera/ipadic" },
  [
    { type: "unicode_normalization", form: "nfkc" },
    { type: "japanese_iteration_mark" },
  ],
  [{ type: "lowercase" }],
);
schema.addTextField("title", true, true, true, true, "ja_ipadic");
```

### Embedders

Used by `addEmbedder(name, config)` and by the `[embedders.<name>]` TOML
section. `config` is an object whose `type` key selects the backend; like the
analyzer components, its keys stay snake_case, matching the schema TOML/JSON
format.

See [Schema Format Reference → Embedders](../laurus-cli/schema_format.md#embedders) for the canonical description of each type.

| `type` | Required keys | Optional keys | Feature flag |
| :--- | :--- | :--- | :--- |
| `"precomputed"` | -- | -- | *(always available)* |
| `"candle_bert"` | `model` | -- | `embeddings-candle` |
| `"candle_clip"` | `model` | -- | `embeddings-multimodal` |
| `"openai"` | `model` | -- | `embeddings-openai` |
| `"candle_colbert"` | `model` | `revision`, `query_maxlen`, `doc_maxlen` | `embeddings-candle` |

`"candle_colbert"` runs a BERT-based ColBERT checkpoint (such as
`"colbert-ir/colbertv2.0"`) and produces one vector per token, so only a
multi-vector field (`addMultiVectorField`) can use it; a multi-vector field in
turn accepts only `"candle_colbert"` or `"precomputed"`, and any other
combination makes `Index.create` throw. `revision` pins a branch, tag or
commit of the model repository (pin a commit, so that re-embedding reproduces
the same vectors); `query_maxlen` and `doc_maxlen` override the checkpoint's
query and document token lengths.

`addEmbedder` throws `embedder config must be an object` when `config` is not
an object, and `invalid embedder config: ...` when `type` is missing or
unknown or a required key is missing. A type whose feature flag the binding
was not built with still registers, but `Index.create` throws.

```javascript
const schema = new Schema();
schema.addEmbedder("colbert", {
  type: "candle_colbert",
  model: "answerdotai/answerai-colbert-small-v1",
  revision: "934fa8bb4ce2284f4c2baa232d81aca4d076fa5e",
});
schema.addTextField("body");
schema.addMultiVectorField("body_colbert", 96, "cosine", "colbert");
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

```typescript
new TermQuery(field: string, term: string)
```

Matches documents containing the exact term in the given field.

### PhraseQuery

```typescript
new PhraseQuery(field: string, terms: string[])
```

Matches documents containing the terms in order.

### FuzzyQuery

```typescript
new FuzzyQuery(field: string, term: string, maxEdits?: number)
```

Approximate match allowing up to `maxEdits` edit-distance
errors (default 2).

### WildcardQuery

```typescript
new WildcardQuery(field: string, pattern: string)
```

Pattern match. `*` matches any sequence, `?` matches one
character, line breaks included. A backslash takes the next character
literally, so `"te\\*"` matches `te*`.

### NumericRangeQuery

```typescript
new NumericRangeQuery(
  field: string,
  min?: number | null,
  max?: number | null,
  numericType?: "integer" | "float",
)
```

Matches numeric values in `[min, max]`. Pass `null` (or omit) for an
open bound. `numericType` selects the underlying range type
(`"integer"` (default) or `"float"`); other values throw. An integer range
truncates a fractional bound. A bound compares as a number, so `Infinity` as
`max` finds what `null` finds; a `NaN` bound would match nothing, so the
search throws.

### DateTimeRangeQuery

```typescript
new DateTimeRangeQuery(
  field: string,
  min?: string | null,
  max?: string | null,
)
```

Matches `DateTime` values in `[min, max]` (both bounds inclusive). Pass
`null` (or omit) for an open bound. Bounds are string literals in any form
the query DSL accepts: RFC 3339 (`"2024-01-01T09:00:00+09:00"`, normalized
to UTC), naive `"YYYY-MM-DDTHH:MM:SS[.fff]"` (UTC), or `"YYYY-MM-DD"`
(midnight UTC); pass `date.toISOString()` for a `Date`. A malformed bound
throws an `Error` at construction. Attach it with
`BooleanQuery.mustDateTimeRange` / `shouldDateTimeRange` /
`mustNotDateTimeRange` and `SearchRequest.setLexicalDateTimeRange` /
`setFilterDateTimeRange`.

### GeoDistanceQuery

```typescript
GeoDistanceQuery.withinRadius(
  field: string, lat: number, lon: number, distanceM: number,
): GeoDistanceQuery
```

Geographic distance (radius) search.

### GeoBoundingBoxQuery

```typescript
GeoBoundingBoxQuery.withinBoundingBox(
  field: string,
  minLat: number, minLon: number,
  maxLat: number, maxLon: number,
): GeoBoundingBoxQuery
```

Geographic bounding-box search.

With `minLon > maxLon` the box crosses the antimeridian (±180°): it runs east
from `minLon` through ±180° to `maxLon`, as in GeoJSON (RFC 7946). An edge on
exactly ±180° also matches points stored with the other sign.

### GeoNearestQuery

```typescript
GeoNearestQuery.kNearest(
  field: string, lat: number, lon: number,
  k: number,
  maxRadiusM?: number,
): GeoNearestQuery
```

k-nearest-neighbour search over a `Geo` field, as `geo_nearest` in the
[query DSL](../concepts/query_dsl.md) (Issue #2142): the `k` documents closest
to `(lat, lon)`, of those that match the other clauses of the Boolean query it
is in ([which ones count](../concepts/search/lexical_search.md#geonearestquery)).
No document farther than `maxRadiusM` metres matches. A hit `d` metres away
scores `1 / (1 + d / 1000)`.

Throws when the query is built if the latitude or longitude is out of range, or
`k` is not an integer from 0 to 4294967295.

```javascript
// The 10 cafes nearest to Tokyo Station, none farther than 5 km
const bq = new BooleanQuery();
bq.mustTerm(new TermQuery("category", "cafe"));
bq.mustGeoNearest(
  GeoNearestQuery.kNearest("location", 35.6812, 139.7671, 10, 5_000.0),
);
const req = new SearchRequest({ limit: 10 });
req.setLexicalBoolean(bq);
const { results } = await index.searchWithRequest(req);
```

### GeoPolygonQuery

```typescript
GeoPolygonQuery.withinPolygon(
  field: string,
  exterior: { lat: number; lon: number }[],
  holes?: { lat: number; lon: number }[][],
): GeoPolygonQuery
```

Polygon search over a `Geo` field, as `geo_polygon` in the
[query DSL](../concepts/query_dsl.md). Returns documents with a point inside
the exterior ring and outside every hole: a point on the exterior is inside, a
point on the edge of a hole is outside. Every hit scores 1.0.

A vertex is a `{ lat, lon }` object, as a point in a document is written. A ring
is closed if its last vertex is not its first. An edge takes the shorter way
between its two vertices (their longitudes differ by 180° or less), so a polygon
may cross the antimeridian.

Throws when the query is built if a vertex is not a `{ lat, lon }` object, a
ring has fewer than 3 distinct vertices, a latitude or longitude is out of
range, an edge spans exactly 180° of longitude, or a ring goes around a pole.

```javascript
const q = GeoPolygonQuery.withinPolygon(
  "location",
  [
    { lat: 35.0, lon: 139.0 }, { lat: 35.0, lon: 140.0 },
    { lat: 36.0, lon: 140.0 }, { lat: 36.0, lon: 139.0 },
  ],
  [[
    { lat: 35.4, lon: 139.4 }, { lat: 35.4, lon: 139.6 },
    { lat: 35.6, lon: 139.6 }, { lat: 35.6, lon: 139.4 },
  ]],
);
const req = new SearchRequest({ limit: 10 });
req.setLexicalGeoPolygon(q);
const { results } = await index.searchWithRequest(req);
```

### GeoPolylineQuery

```typescript
GeoPolylineQuery.withinDistance(
  field: string,
  vertices: { lat: number; lon: number }[],
  distanceM: number,
): GeoPolylineQuery
```

Distance-to-polyline search over a `Geo` field, as `geo_polyline` in the
[query DSL](../concepts/query_dsl.md). Returns documents with a point within
`distanceM` metres of the polyline, along the surface (radius 6,371,000 m, as
`GeoDistanceQuery`). Each edge is the shorter great-circle arc between its two
vertices; one vertex is a point. A hit scores `1 - d / distanceM` by its
closest point.

Throws when the query is built if a vertex is not a `{ lat, lon }` object, there
is no vertex, a latitude or longitude is out of range, or an edge joins two
antipodal points (or points within about 640 m of them); add a vertex between
them.

### Geo3dDistanceQuery

```typescript
Geo3dDistanceQuery.withinSphere(
  field: string,
  x: number, y: number, z: number,
  distanceM: number,
): Geo3dDistanceQuery
```

Sphere search over a 3D ECEF point field. Returns documents whose `(x, y, z)`
coordinate is within `distanceM` metres of the centre. See
[Geo3d concepts](../concepts/geo3d.md) for ECEF theory.

### Geo3dBoundingBoxQuery

```typescript
Geo3dBoundingBoxQuery.withinBox(
  field: string,
  minX: number, minY: number, minZ: number,
  maxX: number, maxY: number, maxZ: number,
): Geo3dBoundingBoxQuery
```

Axis-aligned 3D bounding-box search.

### Geo3dNearestQuery

```typescript
Geo3dNearestQuery.kNearest(
  field: string,
  x: number, y: number, z: number,
  k: number,
  maxRadiusM?: number,
): Geo3dNearestQuery
```

k-nearest-neighbour search over a 3D ECEF point field: the `k` documents
closest to `(x, y, z)`, of those that match the other clauses of the Boolean
query it is in ([which ones count](../concepts/search/lexical_search.md#geonearestquery)).
No document farther than `maxRadiusM` metres matches.

### Geo3dPolylineQuery

```typescript
Geo3dPolylineQuery.withinDistance(
  field: string,
  vertices: { x: number; y: number; z: number }[],
  distanceM: number,
): Geo3dPolylineQuery
```

Distance-to-polyline search over a 3D ECEF point field, as `geo3d_polyline` in
the [query DSL](../concepts/query_dsl.md). Returns documents whose point is
within `distanceM` metres of the polyline. Each edge is the straight segment
between its two vertices, a chord below the surface (see
[Geo3d concepts](../concepts/geo3d.md)); one vertex is a point. A hit scores
`1 - d / distanceM` by its closest point.

A vertex is an `{ x, y, z }` object in metres, as a point in a document is
written. Throws when the query is built if a vertex is not an `{ x, y, z }`
object, there is no vertex, or a coordinate is not finite.

### Geo3dPolygonQuery

```typescript
Geo3dPolygonQuery.withinPolygon(
  field: string,
  exterior: { x: number; y: number; z: number }[],
  holes?: { x: number; y: number; z: number }[][],
): Geo3dPolygonQuery
```

Polygon search over a 3D ECEF point field, as `geo3d_polygon` in the
[query DSL](../concepts/query_dsl.md). Returns documents whose point's direction
from the Earth's centre is inside the exterior ring and outside every hole,
whatever its height: a point on the exterior is inside, a point on the edge of a
hole is outside. Each edge is the plane through the centre and its two vertices,
so a polygon may cross the antimeridian or hold a pole (see
[Geo3d concepts](../concepts/geo3d.md)). Every hit scores 1.0.

A vertex is an `{ x, y, z }` object in metres, as a point in a document is
written; leaving `holes` out, or passing `null` or `undefined`, means no
holes. A ring is closed if its last vertex is not its first, and the polygon
has to lie within a hemisphere. Throws when the query is built if a vertex is
not an `{ x, y, z }` object, a coordinate is not finite, a vertex is the
centre, a ring has fewer than 3 distinct directions, or the polygon is not
within a hemisphere.

### BooleanQuery

```typescript
class BooleanQuery {
  constructor();
  // For each query type X in
  //   { Term, Phrase, Fuzzy, Wildcard, NumericRange, DateTimeRange,
  //     GeoDistance, GeoBoundingBox, GeoNearest, GeoPolygon, GeoPolyline,
  //     Geo3dDistance, Geo3dBoundingBox, Geo3dNearest, Geo3dPolyline,
  //     Geo3dPolygon, Boolean, Span }:
  mustX(query: X): void;
  shouldX(query: X): void;
  mustNotX(query: X): void;
}
```

Compound boolean query with MUST / SHOULD / MUST_NOT clauses. Each clause
takes an instance of a specific query class — for example,
`mustTerm(new TermQuery("body", "rust"))` or
`shouldGeo3dNearest(Geo3dNearestQuery.kNearest(...))`.

The Node.js binding exposes 54 per-type methods (18 query types × 3
polarities) instead of a single polymorphic `must(query)` because of a
limitation in `napi-derive`'s validation of `Either<&T, ...>` arguments
for classes with `js_name` overrides.

`must` clauses all have to match; `mustNot` clauses must not match.
`should` clauses contribute to scoring; at least one of them must match if
there are no `must` clauses.

```javascript
const bq = new BooleanQuery();
bq.mustTerm(new TermQuery("body", "programming"));
bq.mustNotTerm(new TermQuery("title", "python"));
bq.shouldFuzzy(new FuzzyQuery("body", "data", 1));
```

### SpanQuery

```typescript
SpanQuery.term(field: string, term: string): SpanQuery
SpanQuery.near(
  field: string, terms: string[],
  slop?: number, ordered?: boolean,
): SpanQuery
SpanQuery.nearSpans(
  field: string, clauses: SpanQuery[],
  slop?: number, ordered?: boolean,
): SpanQuery
SpanQuery.containing(
  field: string, big: SpanQuery, little: SpanQuery,
): SpanQuery
SpanQuery.within(
  field: string,
  include: SpanQuery, exclude: SpanQuery, distance: number,
): SpanQuery
```

Positional/proximity span queries.

### VectorQuery

```typescript
new VectorQuery(field: string, vector: number[])
```

Nearest-neighbor search using a pre-computed embedding vector. Every component of `vector` must be finite and within the range of a 32-bit float; the search throws an `InvalidArg` error otherwise (Issue #1573). Its length must be the field's dimension, or the search throws an `InvalidArg` error as well, whatever the index holds (Issue #1575).

### VectorTextQuery

```typescript
new VectorTextQuery(field: string, text: string)
```

Converts `text` to an embedding at query time. Requires an
embedder configured on the index.

---

## SearchRequest

Full-featured search request for advanced control.

```typescript
interface SearchRequestOptions {
  queryDsl?: string | null;
  limit?: number | null;   // default 10
  offset?: number | null;  // default 0
  highlight?: HighlightOptions | null;
  rescore?: RescoreOptions | null;
  groupBy?: GroupByOptions | null;
  trackTotalHits?: number | boolean | null; // see Total hits
  spellCorrection?: SpellCorrectionOptions | null; // see Spell correction
  sortBy?: SortByOptions | null;         // see Sorting and distances
  distance?: DistanceFromOptions | null; // see Sorting and distances
}

class SearchRequest {
  constructor(options?: SearchRequestOptions);
}
```

Construct with primitive options first; attach polymorphic clauses with
the per-type setters below. As with `BooleanQuery`, the binding exposes
per-type setters because of `napi-derive`'s limitation on `Either<&T, ...>`
arguments. `highlight`, `rescore`, `groupBy`, `trackTotalHits`,
`spellCorrection`, `sortBy` and `distance` are plain data (not class-instance
unions), so they live directly on `SearchRequestOptions` rather than behind a
setter. The constructor checks `trackTotalHits` as it checks `limit`, and the
last three as `search` does (Issues #1960 and #2143).

The constructor throws with code `InvalidArg` for a key that the options,
`highlight`, `rescore`, `groupBy`, `sortBy` or `distance` does not take, naming
the key (Issue #1969), for example
``SearchRequest: unknown field `limt`, expected one of `queryDsl`, `limit`, `offset`, `highlight`, `rescore`, `groupBy`, `trackTotalHits`, `spellCorrection`, `sortBy`, `distance` ``.
Before, such a key was dropped without an error.

A key set to `undefined` or `null`, taken or not, is the same as one left
out, as for the HTTP gateway (Issue #1971): `new SearchRequest({ limit: null,
highlight: null })` is `new SearchRequest({})`. Options, a `highlight`, a
`rescore` or a `groupBy` that is not an object, such as a number or an array,
throws with code `ObjectExpected`, for example
`SearchRequest: options must be an object, got a number`. Before, a declared
key set to `null` was refused as a value of the wrong type (all but
`trackTotalHits`), and a number, a boolean or a function passed as the
options was taken as empty options.

### DSL and fusion setters

| Method | Description |
| :--- | :--- |
| `setQueryDsl(dsl: string)` | Set a DSL string query (same as the `queryDsl` option). It can be combined with a vector setter: both are searched, and the vector query is added to the DSL's vector part (fused by the fusion setter, `RRF(60)` by default). Combining it with a `setLexicalX` setter makes `searchWithRequest` throw (Issue #1372): write the lexical clauses in the DSL, or use `setLexicalX` without a DSL. |
| `setRrfFusion(rrf: RRF)` | Use RRF fusion. |
| `setWeightedSumFusion(ws: WeightedSum)` | Use weighted-sum fusion. |

### Vector setters

| Method | Description |
| :--- | :--- |
| `setVectorQuery(query: VectorQuery)` | Set a pre-computed vector query. |
| `setVectorTextQuery(query: VectorTextQuery)` | Set a text-based vector query (auto-embedded by the configured embedder). |

### Lexical setters (per type)

For each query type `X` in `{ Term, Phrase, Fuzzy, Wildcard, NumericRange,
DateTimeRange, GeoDistance, GeoBoundingBox, GeoNearest, GeoPolygon,
GeoPolyline, Geo3dDistance, Geo3dBoundingBox, Geo3dNearest, Geo3dPolyline,
Geo3dPolygon, Boolean, Span }`, the request exposes:

| Method | Description |
| :--- | :--- |
| `setLexicalX(query: X)` | Set the lexical component for an explicit hybrid request. |
| `setFilterX(query: X)` | Set the post-scoring filter component. |

That is, 36 per-type setters in total (18 lexical + 18 filter), in addition
to the DSL, vector, and fusion setters above — for example
`setLexicalNumericRange(q)` / `setFilterNumericRange(q)` and
`setLexicalDateTimeRange(q)` / `setFilterDateTimeRange(q)`.

```javascript
const req = new SearchRequest({ limit: 5 });
req.setLexicalTerm(new TermQuery("title", "rust"));
req.setVectorQuery(new VectorQuery("embedding", [0.1, 0.2, 0.3, 0.4]));
req.setRrfFusion(new RRF(60.0));
const { results } = await index.searchWithRequest(req);
```

### Highlighting

`search`, `searchTerm`, `searchBatch` and `SearchRequestOptions` accept an optional `highlight` object (Issue #1134):

```typescript
interface HighlightOptions {
  fields: string[];
  fragmentSize?: number | null;    // default 150
  maxFragments?: number | null;    // default 5
  tag?: string | null;             // default "mark"
  cssClass?: string | null;
  requireFieldMatch?: boolean | null; // default true
}
```

Only `fields` is required. Highlighting follows the query passed to the same call, and only `stored: true` text fields can be highlighted — a field that isn't stored, isn't a text field, or had no match is simply absent from the result's `highlights` object.

A key the object does not take rejects with code `InvalidArg` and a message naming it (Issue #1969), for example ``Index.search: unknown field `tagg` in highlight, expected one of `fields`, `fragmentSize`, `maxFragments`, `tag`, `cssClass`, `requireFieldMatch` ``. A key set to `undefined` or `null`, taken or not, is the same as one left out (Issue #1971), and a value that is not an object rejects with code `ObjectExpected`, for example `Index.search: highlight must be an object, got a string`. Only the object's own keys are read; see [Object arguments](#object-arguments). `rescore` and `groupBy` read their keys the same way.

```javascript
const { results } = await index.search("body:rust", 10, 0, { fields: ["body"], tag: "em" });
// results[0].highlights => { body: ["<em>Rust</em> is a systems programming language."] }
```

### Late-interaction rescore

`search` (its trailing `rescore` argument) and `SearchRequestOptions` accept
an optional `rescore` object (Issue #1351). It reorders the top results of the
first stage — lexical, vector or hybrid — by ColBERT-style late interaction
(MaxSim) against a
[multi-vector field](../concepts/schema_and_fields.md#multi-vector-fields).
See [Vector Search → Late-Interaction Rescore](../concepts/search/vector_search.md#late-interaction-rescore)
for how it works.

```typescript
// Exported from index.d.ts as JsRescoreOptions.
interface RescoreOptions {
  field: string;          // a multi-vector field
  vectors?: number[][] | null;   // the query's token vectors
  text?: string | null;          // query text, embedded by the field's embedder
  windowSize?: number | null;    // default 100, at most 10,000
}
```

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `field` | `string` | -- | The multi-vector field to score against. |
| `vectors` | `number[][]` | -- | The query's token vectors: 1 to 1,024 of them, each of the field's dimension, with finite values. Compute them with the model that produced the documents' token vectors. |
| `text` | `string` | -- | Query text, embedded as a query by the field's token-level (`"candle_colbert"`) embedder. Must not be blank. |
| `windowSize` | `number` | `100` | How many top first-stage results to rescore, `1` to `10,000`. |

Set exactly one of `vectors` and `text`; otherwise the search rejects with
code `InvalidArg` and the message
`rescore needs exactly one of vectors or text`. The engine checks the other
values when the search runs, and rejects with code `InvalidArg` and a message
containing `rescore: ...` when `field` is unknown or not a multi-vector field,
a `text` query is blank or the field has no token-level embedder, the query
holds too few or too many vectors or one of the wrong dimension, or
`windowSize` is out of range. A key the object does not take rejects with code
`InvalidArg` before the search runs (Issue #1969), for example
``Index.search: unknown field `windowsize` in rescore, expected one of `field`, `vectors`, `text`, `windowSize` ``.

Ordering and scores:

- The top `windowSize` first-stage results are sorted by MaxSim, highest
  first, and a rescored result's `score` is its MaxSim.
- Window results without token vectors in the field follow in their
  first-stage order, then the results beyond the window, unchanged. Both keep
  their first-stage score, which is not comparable with a MaxSim.

`searchTerm`, `searchVector`, `searchVectorText` and `searchBatch` take no
`rescore` argument; build a `SearchRequest` instead, which rescores any first
stage, including a hybrid one.

```javascript
// A DSL search, rescored with the query's token vectors.
const { results } = await index.search("title:rust", 10, 0, undefined, {
  field: "tokens",
  vectors: [[1, 0], [0, 1]],
});

// A hybrid search, rescored with query text (the field needs a
// "candle_colbert" embedder).
const req = new SearchRequest({
  limit: 10,
  rescore: { field: "body_colbert", text: "how do lifetimes work", windowSize: 50 },
});
req.setLexicalTerm(new TermQuery("body", "lifetimes"));
req.setVectorQuery(new VectorQuery("body_vec", queryEmbedding));
req.setRrfFusion(new RRF(60.0));
const reranked = (await index.searchWithRequest(req)).results;
```

### Result grouping

`search` and `searchBatch` (their trailing `groupBy` argument) and
`SearchRequestOptions` accept an optional `groupBy` object (Issue #1297). It
groups the results by a field's value, so that the chunks of one document do
not fill the page. Grouping runs on the final ranking, after fusion and
rescore, for lexical, vector and hybrid searches alike. See
[Result Grouping](../concepts/search/result_grouping.md) for the ordering, the
candidate pool and why a group can hold fewer than `groupSize` hits.

```typescript
// Exported from index.d.ts as JsGroupByOptions.
interface GroupByOptions {
  field: string;       // "_id", or a single-valued stored field
  groupSize?: number | null;  // default 1, at most 100
}
```

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `field` | `string` | -- | `_id` (chunks added with `addDocument` share their document's `_id`), or a single-valued, stored Text, Integer, Float, Boolean or DateTime field with `docValues` enabled (the defaults). |
| `groupSize` | `number` | `1` | How many hits each group keeps, the returned result included, `1` to `100`. |

Each returned result is then the best hit of a group: its `groupKey` is the
value the group shares and its `innerHits` hold up to `groupSize - 1` further
hits of the group, in ranking order (see [SearchResult](#searchresult)).
`limit` and `offset` count groups.

An object without `field` rejects with code `InvalidArg` and the message
``Missing field `field` ``. The engine checks the values when the search runs,
and rejects with code `InvalidArg` and a message containing `group_by: ...`
when `field` is unknown, of another type, multi-valued, not stored or without
`docValues`, when `groupSize` is out of range, or when `offset + limit`
exceeds 10,000. A key the object does not take rejects with code `InvalidArg`
before the search runs (Issue #1969), for example
``Index.search: unknown field `groupsize` in groupBy, expected `field` or `groupSize` ``.

`searchTerm`, `searchVector` and `searchVectorText` take no `groupBy`
argument; build a `SearchRequest` instead.

```javascript
const schema = new Schema();
schema.addTextField("body");
const index = await Index.create(null, schema);
await index.addDocument("manual", { body: "Lifetimes tie a reference to its owner." });
await index.addDocument("manual", { body: "Elided lifetimes follow three rules." });
await index.addDocument("faq", { body: "Why do lifetimes appear in signatures?" });
await index.commit();

const { results } = await index.search("body:lifetimes", 10, 0, undefined, undefined, {
  field: "_id",
  groupSize: 2,
});
for (const r of results) {
  console.log(r.groupKey, r.innerHits.map((hit) => hit.document.body));
}
// faq []
// manual [ 'Elided lifetimes follow three rules.' ]

// The same grouping through a SearchRequest.
const req = new SearchRequest({ limit: 10, groupBy: { field: "_id", groupSize: 2 } });
req.setLexicalTerm(new TermQuery("body", "lifetimes"));
const grouped = (await index.searchWithRequest(req)).results;
```

### Sorting and distances

`search` and `searchBatch` (their trailing `sortBy` and `distance` arguments) and
`SearchRequestOptions` take two optional objects (Issue #2143). `sortBy` orders
the results by the value of a field, or by the distance of its points from a
center, instead of by score. `distance` returns each result's distance from a
center without ordering the results by it.

```typescript
// Exported from index.d.ts as JsSortByOptions.
interface SortByOptions {
  field: string;
  order?: "asc" | "desc" | null;  // default "asc"
  center?: DistanceCenter | null;
}

// Exported from index.d.ts as JsDistanceFromOptions.
interface DistanceFromOptions {
  field: string;
  center: DistanceCenter;
}

// Exported from index.d.ts as JsDistanceCenter.
interface DistanceCenter {
  lat: number;  // For a Geo field, in degrees
  lon: number;
  // Or, for a Geo3d field, in meters from the center of the Earth:
  // x: number; y: number; z: number;
}
```

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `sortBy.field` | `string` | -- | Without a `center`, `_id` or a stored field that holds neither points nor vectors. With one, a stored Geo or Geo3d field. |
| `sortBy.order` | `string` | `"asc"` | `"asc"` (the nearest first with a `center`) or `"desc"`. |
| `sortBy.center` | `DistanceCenter` | -- | The point to sort by the distance from, as a document has it. |
| `distance.field` | `string` | -- | A stored Geo or Geo3d field. |
| `distance.center` | `DistanceCenter` | -- | The point to return the distance from. |

`sortBy` puts a document without a value of the field last, in both orders.

With a `sortBy.center`, or with `distance`, each result has its `distance` in meters. A document with several points counts with the closest. One without a point has no distance, and a sort puts it last in both orders. With both, the results have the distance that `distance` asks for. See [Sorting by Distance](../concepts/search/lexical_search.md#sorting-by-distance) for how the distance is measured, and for when a [`GeoNearestQuery`](#geonearestquery) is the better choice.

A search with a vector query is ordered by score and cannot be sorted, but takes a `distance`.

Everything they cannot use rejects with code `InvalidArg`: a key an object
does not take, another `order`, and a `center` that is not
`{ lat, lon }` or `{ x, y, z }` (`Index.search: sortBy.center must be
{ lat, lon } for a Geo field or { x, y, z } for a Geo3d field`). The engine
checks the rest before the search runs, and its message contains `sort_by: ...`
or `distance: ...`: a field that is unknown or not stored, that holds points
when no `center` is given, or that holds something else than the `center` is
for, a `center` out of range, and a `sortBy` beside a vector query.

`searchTerm`, `searchVector` and `searchVectorText` take neither; build a
`SearchRequest` instead.

```javascript
const schema = new Schema();
schema.addTextField("category");
schema.addIntegerField("opened");
schema.addGeoField("location");
const index = await Index.create(null, schema);
await index.putDocument("ginza", { category: "cafe", opened: 2023, location: { lat: 35.6717, lon: 139.765 } });
await index.putDocument("ueno", { category: "cafe", opened: 2019, location: { lat: 35.7141, lon: 139.7774 } });
await index.putDocument("online", { category: "cafe", opened: 2021 });
await index.putDocument("marunouchi", { category: "cafe", opened: 2015, location: { lat: 35.682, lon: 139.765 } });
await index.commit();

// The nearest to Tokyo Station first.
const center = { lat: 35.6812, lon: 139.7671 };
const nearest = { field: "location", center };
let response = await index.search("category:cafe", 10, 0, null, null, null, null, null, nearest);
for (const { id, distance } of response.results) console.log(id, distance);
// marunouchi 209.49688969506573
// ginza 1073.2472049841074
// ueno 3774.7006110803723
// online undefined

// The newest first.
const newest = { field: "opened", order: "desc" };
response = await index.search("category:cafe", 10, 0, null, null, null, null, null, newest);
console.log(response.results.map((r) => r.id));
// [ 'ginza', 'online', 'ueno', 'marunouchi' ]

// In the order of the scores, with the distances.
response = await index.search("category:cafe", 2, 0, null, null, null, null, null, null, nearest);
console.log(response.results.map((r) => [r.id, r.distance]));
// [ [ 'ginza', 1073.2472049841074 ], [ 'ueno', 3774.7006110803723 ] ]

// The same through a SearchRequest.
const request = new SearchRequest({ queryDsl: "category:cafe", sortBy: nearest });
console.log((await index.searchWithRequest(request)).results[0].id);
// marunouchi
```

### Total hits

`search`'s `trackTotalHits`, `searchBatch`'s and `SearchRequestOptions.trackTotalHits` (Issue #1472) ask for the number of matching documents in the response's `totalHits`, as the HTTP gateway's `"track_total_hits"` does:

| Value | Counts |
| :--- | :--- |
| `false`, `null` or `undefined` (the default) | Nothing: the response has no `totalHits`. |
| An integer from 1 to 4294967295 | Exactly while fewer match. Once the count reaches it, `totalHits.value` is that number with the relation `"gte"`. |
| `true` | Every match. |

Counting has a cost: until the count reaches the threshold, a search cannot skip the documents block-max pruning would skip. What a total counts for vector, hybrid and grouped searches is the engine's; see [Total hits](../laurus/engine.md#total-hits). `0` rejects with the engine's error (`track_total_hits must count at least 1 match, got UpTo(0)`), and any other value with an `InvalidArg` error naming the parameter (`Index.search: trackTotalHits must be true, false or an integer from 0 to 4294967295, got "1000"`), as for the [integer arguments](#integer-arguments). `NaN` and the infinities, which napi-rs cannot convert, throw `Failed to convert js number to serde_json::Number` as the call is made.

Over five documents that match `body:rust`:

```javascript
let response = await index.search("body:rust", 2, 0, null, null, null, 3);
console.log(response.results.length); // 2
console.log(response.totalHits);      // { value: 3, relation: 'gte' }

response = await index.search("body:rust", 2, 0, null, null, null, true);
console.log(response.totalHits);      // { value: 5, relation: 'eq' }

console.log((await index.search("body:rust", 2)).totalHits); // undefined
```

---

## SearchResponse

What every search method resolves to, and each element of `searchBatch`'s array (Issue #1472). The TypeScript declarations name it `JsSearchResponse`, and `TotalHits` `JsTotalHits`, as they name `SearchResult` `JsSearchResult`.

```typescript
interface SearchResponse {
  results: SearchResult[]; // The page of results
  totalHits?: TotalHits;   // With trackTotalHits, the total hit count
  spellCorrection?: SpellCorrectionResult; // With spellCorrection, what it found
}

interface TotalHits {
  value: number;              // The number of matching documents counted
  relation: "eq" | "gte";     // "eq" when value is exact, "gte" when it is a lower bound
}

interface SpellCorrectionResult {
  suggestions: TokenSuggestions[]; // Each word checked, as a token of suggest, in query order
  collations: Collation[];         // The collations that found documents, best first, at most maxCollations
  replaced: boolean;               // Whether the results and total are those of the first collation
}

interface Collation {
  query: string;                   // The query with the corrections made
  totalHits?: TotalHits;           // Counted as trackTotalHits asks; absent when it asks for none
  corrections: Correction[];       // The words replaced, in query order
}

interface Correction {
  token: string;                   // The word as analyzed
  startOffset: number;             // Its byte offsets in the query string
  endOffset: number;
  word: string;                    // The suggestion that replaced it
}
```

`totalHits` is absent unless asked for, as `groupKey` is for an ungrouped search. The relation is written as the HTTP gateway, MCP and the CLI write it. See [Total hits](#total-hits).

`spellCorrection` is absent unless asked for (Issue #1960); the TypeScript declarations name its type `JsSpellCorrectionResult`, a token `JsTokenSuggestions`, a collation `JsCollation` and a correction `JsCorrection` (Issue #1991). `suggestions` is empty when the search found enough documents not to ask, and `collations` when it did not ask or no collation tried found any. See [Spell correction](#spell-correction) and [Results](../laurus/spelling_correction.md#results).

---

## SearchResult

One result of a search, an element of `SearchResponse.results`.

```typescript
interface SearchResult {
  id: string;        // External document identifier
  score: number;     // Relevance score
  document: object | null; // Retrieved fields, or null if not stored
  highlights: Record<string, string[]>; // Highlighted fragments per requested field
  groupKey?: any;    // With groupBy, the group's value
  innerHits: SearchResult[]; // With groupBy, the group's next best hits
  distance?: number; // With distance, or a sortBy with a center, in meters
}
```

`highlights` maps each field named in `highlight.fields` to its highlighted fragments (best first); a field that did not highlight is absent from the object, and `highlights` is `{}` when `highlight` was not requested. See [Highlighting](#highlighting).

With `groupBy`, `groupKey` is the value the result's group shares (a DateTime value as an RFC 3339 string; absent for a hit without a value) and `innerHits` holds the group's next best hits in ranking order, each with the same `groupKey` and no inner hits of its own. An ungrouped search leaves `groupKey` absent and `innerHits` empty. See [Result grouping](#result-grouping).

With `distance`, or a `sortBy` with a `center`, `distance` is how far the closest point of the document is from the center, in meters, in the inner hits of a group too. It is absent for a document without a point, and when neither was given. See [Sorting and distances](#sorting-and-distances).

---

## Fusion algorithms

### RRF

```typescript
new RRF(k?: number)  // default 60.0
```

Reciprocal Rank Fusion. Merges lexical and vector result lists
by rank position. `k` must be finite and at least 0; the search
throws an `InvalidArg` error otherwise (Issue #1540).

### WeightedSum

```typescript
new WeightedSum(
  lexicalWeight?: number,  // default 0.5
  vectorWeight?: number,   // default 0.5
)
```

Normalises both score lists independently, then combines them.
Each weight must be in `[0, 1]`, and at least one greater than 0;
the search throws an `InvalidArg` error otherwise instead of
clamping them (Issue #1540).

---

## Text analysis

### SynonymDictionary

```typescript
class SynonymDictionary {
  constructor();
  addSynonymGroup(terms: string[]): void;
}
```

### WhitespaceTokenizer

```typescript
class WhitespaceTokenizer {
  constructor();
  tokenize(text: string): Token[];
}
```

### SynonymGraphFilter

```typescript
class SynonymGraphFilter {
  constructor(
    dictionary: SynonymDictionary,
    keepOriginal?: boolean,  // default true
    boost?: number,          // default 1.0
  );
  apply(tokens: Token[]): Token[];
}
```

`boost` is the weight of each synonym, on its first word's token; the other words of a multi-word synonym keep `1`. The default `1.0` leaves the synonyms unweighted.

### Token

```typescript
interface Token {
  text: string;
  position: number;
  startOffset: number;
  endOffset: number;
  boost: number;
  stopped: boolean;
  positionIncrement: number;
  positionLength: number;
  tokenType?: string;
}
```

`startOffset` and `endOffset` are UTF-8 byte offsets into the original text. For non-ASCII text they are not JavaScript string (UTF-16) indices; slice the encoded text instead: `new TextDecoder().decode(new TextEncoder().encode(text).slice(tok.startOffset, tok.endOffset))`.

`tokenType` is one of `"alphanum"`, `"num"`, `"cjk"`, `"katakana"`, `"hiragana"`, `"hangul"`, `"punctuation"`, `"whitespace"`, `"synonym"`, `"email"`, `"url"` and `"other"`. `SynonymGraphFilter.apply` keeps each token's offsets and type, and gives each synonym it inserts the type `"synonym"` and the offsets of the words it replaces. It throws on any other `tokenType`.

The positions and offsets of a token passed to `apply` are [integer arguments](#integer-arguments), and the error names the token, such as `SynonymGraphFilter.apply: tokens[1].position must be an integer from 0 to 4294967295, got -1`.

A token built by hand may leave `tokenType` out. A multi-word synonym then matches only if the words' offsets touch, so set `tokenType: "alphanum"` on words separated by spaces.

---

## Field value types

JavaScript values are automatically converted to Laurus
`DataValue` types. An object's own keys are read, not those it inherits; see
[Object arguments](#object-arguments).

| JavaScript type | Laurus type | Notes |
| :--- | :--- | :--- |
| `null` | `Null` | |
| `boolean` | `Bool` | |
| `number` (integer) | `Int64` | |
| `number` (float) | `Float64` | |
| `string` | `Text` | ISO 8601 strings become `DateTime` |
| `number[]` (all integers) | `Int64Array` | Multi-valued integer field; vector fields cast the array to `f32`. An empty array is an empty `Int64Array` |
| `number[]` | `Float64Array` | Multi-valued float field (integers widened); vector fields cast the array to `f32` |
| `{ lat, lon }` | `Geo` | Two `number` values |
| `{ x, y, z }` | `GeoEcef` | Three `number` values, meters (3D ECEF Cartesian) |
| `{ lat, lon }[]` | `GeoArray` | Array of `{ lat, lon }` objects; requires `multiValued: true` on the field |
| `{ x, y, z }[]` | `GeoEcefArray` | Array of `{ x, y, z }` objects; requires `multiValued: true` on the field |
| `number[][]` | `VectorArray` | Token vectors of a multi-vector field (`addMultiVectorField`): 1 to 8,192 arrays of the field's dimension. All inner arrays must have the same length, otherwise ingestion rejects with `token vectors must share one dimension`. A field with a token-level embedder also accepts a `string`, which is embedded into token vectors. Not stored, so absent from `getDocuments` and search results |
| `string[]` (all RFC 3339) | `DateTimeArray` | Array of RFC 3339 datetime strings (same `infer_from_json` rules as the HTTP gateway); requires `multiValued: true` on the field |
| `string[]` (not all RFC 3339) | `TextArray` | Array of strings (Issue #1175); requires `multiValued: true` on the field. Read back as `string[]`. On a declared multi-valued `Bytes` field, the same array of base64 strings is instead decoded element-wise into `BytesArray` by the schema-aware coercion (Issue #1176) |
| `boolean[]` | `BoolArray` | Array of booleans (same `infer_from_json` rules as the HTTP gateway); requires `multiValued: true` on the field. A mixed array such as `[true, 1]` is rejected |
