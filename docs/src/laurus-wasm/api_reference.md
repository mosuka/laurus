# API Reference

## Integer arguments

An integer argument or option field — a count, size, position or distance such as `limit`, `offset`, `k`, `dimension`, `m`, `groupSize` or a token's `position` — takes an integer from 0 to 4294967295. Anything else (a negative number, a fraction, `NaN`, `Infinity` or a number above 4294967295) throws an error naming the method and the argument, or a method that returns a promise rejects with one (Issue #1612). Like the other errors of laurus-wasm, it is a string:

```text
Schema.addHnswField: m must be an integer from 0 to 4294967295, got -1
Index.search: highlight.fragmentSize must be an integer from 0 to 4294967295, got 1.5
```

An argument used to become another number without an error: `-1` became 4294967295, `1.5` became 1 and 4294967296 became 0. The fields of the `highlight`, `rescore` and `groupBy` objects and of the tokens passed to `SynonymGraphFilter.apply` were rejected already, with a message that did not name the field. An integer in the range behaves as before, and the checks of the engine (such as a `dimension` greater than 0) still apply. `WalSyncPolicy.group`'s `maxIntervalMs` is a number of milliseconds instead; see [WAL sync policy / durability](#wal-sync-policy--durability).

## Object arguments

A document, an options object (`highlight`, `rescore`, `groupBy`, `fusion`, `spellCorrection`, `sortBy`, `distance`, and the options of `suggest` and `suggestPhrase`), an analyzer definition and an `addEmbedder` config are read with their own enumerable keys only, at every depth: the keys `Object.entries` lists, as the Node.js binding reads them (Issues #2014, #2016). A key the object only inherits, from its prototype or a getter of its class, is neither read nor refused, as the HTTP gateway never receives it. The values are read as before, so `NaN` still reaches its check and an iterable such as a `Set` is still taken where a list is:

```javascript
// The prototype's `extra` is not refused, and the prototype's `numSug` is not read.
await index.suggest("body", "serch", Object.assign(Object.create({ extra: 1, numSug: 3 }), { maxEdits: 1 }));
```

Before, an options object and an `addEmbedder` config read a key they declare from the prototype too, a config without a prototype was refused (`Embedder config must be an object`), and a function holding the config's keys was taken as one; it is now refused. The vertices of the geo queries and the tokens `SynonymGraphFilter.apply` takes are read by their declared keys, inherited ones included, as before.

## Module Functions

### `version()`

Return the laurus-wasm build version string (e.g. `"0.12.1"`).
Applications persisting laurus state in OPFS can stamp it with this
value to detect state written by a different build whose on-disk
format may have changed (the demo samples do exactly this).

## Index

The main entry point for creating and querying search indexes.

### Static Methods

`Index.create` and `Index.open` copy the objects passed to them. You can pass the
same `Schema`, policy or limits to several calls, also after one that failed, and
changing an object after the call does not change the index. An argument that is
not of its class, or that was freed with `free()`, rejects the promise with an
error such as
`Index.create: schema must be a Schema that has not been freed`. Before, an object
could be passed only once: one passed again counted as omitted, without an error
(Issue #2115).

#### `Index.create(schema?, walSyncPolicy?, commitPolicy?, queryCacheLimits?)`

Create a new in-memory (ephemeral) index.

- **Parameters:**
  - `schema` (Schema, optional) -- Schema definition. An empty schema is
    used when omitted.
  - `walSyncPolicy` (WalSyncPolicy, optional) -- WAL durability policy. Omit
    to keep the default per-record sync. See
    [WAL sync policy / durability](#wal-sync-policy--durability).
  - `commitPolicy` (CommitPolicy, optional) -- Auto-commit policy. Omit to keep
    the default (manual; caller-driven commits). See
    [Commit policy / auto-commit](#commit-policy--auto-commit).
  - `queryCacheLimits` (QueryCacheLimits, optional) -- Limits of the memory that
    the query caches take. Omit to keep the defaults. See
    [Query cache limits](#query-cache-limits).
- **Returns:** `Promise<Index>`

#### `Index.open(name, schema?, walSyncPolicy?, commitPolicy?, queryCacheLimits?)`

Open or create a persistent index backed by OPFS.

- **Parameters:**
  - `name` (string) -- Index name (OPFS subdirectory).
  - `schema` (Schema, optional) -- Schema definition, plus any embedder
    callbacks / runtime analyzers this session needs. **Required** the
    first time an index is created, or when opening one persisted before
    schema tracking was added (see below); **optional** afterwards, since
    the field-schema part is persisted alongside the index data and
    reloaded automatically. If `schema` is still passed once a schema is
    already persisted, its field definitions are ignored in favor of the
    persisted ones -- only its embedder callbacks / runtime analyzers are
    used, since those can never be persisted and must be re-supplied every
    time a session needs them.
  - `walSyncPolicy` (WalSyncPolicy, optional) -- WAL durability policy. Omit
    to keep the default per-record sync. See
    [WAL sync policy / durability](#wal-sync-policy--durability).
  - `commitPolicy` (CommitPolicy, optional) -- Auto-commit policy. Omit to keep
    the default (manual; caller-driven commits). See
    [Commit policy / auto-commit](#commit-policy--auto-commit).
  - `queryCacheLimits` (QueryCacheLimits, optional) -- Limits of the memory that
    the query caches take. Omit to keep the defaults. See
    [Query cache limits](#query-cache-limits).
- **Returns:** `Promise<Index>`
- **Throws:** if this OPFS index already has data persisted from before
  schema tracking was added, and `schema` was not supplied to complete
  the one-time migration (the schema is then persisted for future opens).

### Instance Methods

#### `putDocument(id, document)`

Replace a document (upsert).

- **Parameters:**
  - `id` (string) -- Document identifier.
  - `document` (object) -- Key-value pairs matching schema fields.
- **Returns:** `Promise<void>`

#### `addDocument(id, document)`

Append a document version (multi-version RAG pattern).

- **Parameters / Returns:** Same as `putDocument`.

#### `putDocuments(docs)`

Batched upsert. Applies the pairs in order with one WAL fsync for the whole batch; duplicate ids within one batch dedup (last occurrence wins). Fails fast at the first bad entry, and the applied prefix is not rolled back (retrying is idempotent).

- **Parameters:**
  - `docs` (`Array<[string, object]>`) -- An array of `[id, document]` pairs.
- **Returns:** `Promise<void>`

#### `addDocuments(docs)`

Batched chunk append. Like `putDocuments` but repeated ids accumulate as separate versions.

- **Parameters / Returns:** Same as `putDocuments`.

#### `getDocuments(id)`

Retrieve all versions of a document.

- **Parameters:**
  - `id` (string)
- **Returns:** `Promise<object[]>`

#### `deleteDocuments(id)`

Delete all versions of a document.

- **Parameters:**
  - `id` (string)
- **Returns:** `Promise<void>`

#### `commit()`

Flush writes and make changes searchable. If opened with
`Index.open()`, data is also persisted to OPFS.

- **Returns:** `Promise<void>`

#### `flushWal()`

Force a durable WAL barrier on the in-memory engine WAL. See
[WAL sync policy / durability](#wal-sync-policy--durability) for the wasm
caveats — notably, this does **not** persist to OPFS; call `commit()` for
durable persistence.

- **Returns:** `Promise<void>`

#### `search(query, limit?, offset?, highlight?, rescore?, groupBy?, fusion?, trackTotalHits?, spellCorrection?, sortBy?, distance?)`

Search using a DSL string query.

- **Parameters:**
  - `query` (string) -- Query DSL (e.g. `"title:hello"`).
  - `limit` (number, default 10)
  - `offset` (number, default 0)
  - `highlight` (`HighlightOptions`, optional) -- Request highlighted fragments per field (Issue #1134). See [Highlighting](#highlighting) below. Pass `undefined` to skip it when you only need `rescore`, `groupBy` or `fusion`.
  - `rescore` (`RescoreOptions`, optional) -- Reorder the top results by late interaction against a multi-vector field (Issue #1351). See [Late-interaction rescore](#late-interaction-rescore) below.
  - `groupBy` (`GroupByOptions`, optional) -- Group the results by a field's value (Issue #1297). See [Result grouping](#result-grouping) below.
  - `fusion` (`FusionOptions`, optional) -- Choose how a hybrid query merges its lexical and vector results: RRF or WeightedSum (Issue #1554). See [Hybrid fusion](#hybrid-fusion) below.
  - `trackTotalHits` (number or boolean, optional) -- Ask for the total hit count in the response's `totalHits` (Issue #1472). See [Total hits](#total-hits) below.
  - `spellCorrection` (object, optional) -- Correct the spelling of the query when the search finds few documents, in the response's `spellCorrection` (Issue #1960). See [Spell correction](#spell-correction) below.
  - `sortBy` (`SortByOptions`, optional) -- Order the results by a field's value, or by the distance from a point (Issue #2143). See [Sorting and distances](#sorting-and-distances) below.
  - `distance` (`DistanceFromOptions`, optional) -- Return each result's distance from a point (Issue #2143). See [Sorting and distances](#sorting-and-distances) below.
- **Returns:** `Promise<SearchResponse>`

#### `searchTerm(field, term, limit?, offset?, highlight?)`

Search for an exact term.

- **Parameters:**
  - `field` (string) -- Field name.
  - `term` (string) -- Exact term.
  - `limit`, `offset` (number, optional)
  - `highlight` (`HighlightOptions`, optional) -- Same as `search`'s `highlight` argument.
- **Returns:** `Promise<SearchResponse>`, without `totalHits`

#### `searchDateTimeRange(field, min?, max?, limit?, offset?, highlight?)`

Search a `DateTime` field for values within an inclusive range (Issue #1179). Query classes are not exposed to JS, so this is the object-free counterpart of a DSL range such as `created_at:[2024-01-01 TO 2024-12-31]`, which `search()` also accepts.

- **Parameters:**
  - `field` (string) -- DateTime field name.
  - `min`, `max` (string, optional) -- Inclusive bounds; omit (or pass `null`/`undefined`) to leave a side open. Any DSL datetime literal: RFC 3339 (`"2024-01-01T09:00:00+09:00"`, normalized to UTC), naive `"YYYY-MM-DDTHH:MM:SS[.fff]"` (UTC), or `"YYYY-MM-DD"` (midnight UTC). Pass `date.toISOString()` for a `Date`.
  - `limit`, `offset` (number, optional)
  - `highlight` (`HighlightOptions`, optional) -- Same as `search`'s `highlight` argument.
- **Returns:** `Promise<SearchResponse>`, without `totalHits`
- **Throws:** rejects with an error when a bound is not a recognized datetime literal.

#### Highlighting

`search`, `searchTerm` and `searchDateTimeRange` accept an optional `highlight` argument — a plain object shaped like:

```typescript
interface HighlightOptions {
  fields: string[];
  fragmentSize?: number;
  maxFragments?: number;
  tag?: string;
  cssClass?: string;
  requireFieldMatch?: boolean;
}
```

Only `fields` is required; everything else falls back to the engine's default `HighlightConfig` (tag `"mark"`, up to 5 fragments of ~150 characters, `requireFieldMatch: true`). Highlighting follows the query passed to `search`/`searchTerm`, and only `stored: true` text fields can be highlighted — a field that isn't stored, isn't a text field, or had no match is simply absent from the result's `highlights` object. Omitting `highlight` (or passing `undefined`) leaves every result's `highlights` empty.

A key the object does not take throws an error naming it (Issue #1969), for example ``Index.search: unknown field `tagg` in highlight, expected one of `fields`, `fragmentSize`, `maxFragments`, `tag`, `cssClass`, `requireFieldMatch` ``. Before, such a key was ignored. An unknown key set to `null` or `undefined` is left out. Only the object's own keys are read; see [Object arguments](#object-arguments). `rescore`, `groupBy` and `fusion` refuse an unknown key the same way.

```js
const { results } = await index.search("body:rust", 10, 0, {
  fields: ["body"],
  tag: "em",
});
// results[0].highlights => { body: ["<em>Rust</em> is a systems programming language"] }
```

#### `searchVector(field, vector, limit?, offset?, rescore?, groupBy?, distance?)`

Search by vector similarity.

- **Parameters:**
  - `field` (string) -- Vector field name.
  - `vector` (number[]) -- Query embedding. Every component must be finite and within the range of a 32-bit float; otherwise the promise rejects with the error message (Issue #1573). Its length must be the field's dimension, or the promise rejects as well, whatever the index holds (Issue #1575).
  - `limit`, `offset` (number, optional)
  - `rescore` (`RescoreOptions`, optional) -- Same as `search`'s `rescore` argument.
  - `groupBy` (`GroupByOptions`, optional) -- Same as `search`'s `groupBy` argument.
  - `distance` (`DistanceFromOptions`, optional) -- Same as `search`'s `distance` argument.
- **Returns:** `Promise<SearchResponse>`, without `totalHits`

#### `searchVectorText(field, text, limit?, offset?, rescore?, groupBy?, distance?)`

Search by text (embedded by the registered embedder).

- **Parameters:**
  - `field` (string) -- Vector field name.
  - `text` (string) -- Text to embed.
  - `limit`, `offset` (number, optional)
  - `rescore` (`RescoreOptions`, optional) -- Same as `search`'s `rescore` argument.
  - `groupBy` (`GroupByOptions`, optional) -- Same as `search`'s `groupBy` argument.
  - `distance` (`DistanceFromOptions`, optional) -- Same as `search`'s `distance` argument.
- **Returns:** `Promise<SearchResponse>`, without `totalHits`

#### Late-interaction rescore

`search`, `searchVector` and `searchVectorText` accept an optional trailing `rescore` argument (Issue #1351). It reorders the top first-stage results — lexical, vector or hybrid — by ColBERT-style late interaction (MaxSim) against the token vectors of a [multi-vector field](#addmultivectorfieldname-dimension-distance-embedder-storage-poolfactor). The other search methods have no `rescore` argument. The argument is a plain object shaped like:

```typescript
interface RescoreOptions {
  field: string;
  vectors?: number[][];
  text?: string;
  windowSize?: number;
}
```

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `field` | string | -- | The multi-vector field to score against. |
| `vectors` | `number[][]` | -- | The query's token vectors, computed with the model that produced the documents' token vectors. |
| `text` | string | -- | The query text, embedded with role `"query"` by the field's `"token_callback"` embedder. |
| `windowSize` | number | `100` | How many top first-stage results to rescore, `1`–`10,000`. |

Set exactly one of `vectors` and `text`; otherwise the call throws `Invalid rescore options: set exactly one of vectors or text`. A value of the wrong type (for example a non-numeric element in `vectors`) also throws `Invalid rescore options: ...`, and a key the object does not take throws an error naming it, such as ``Index.search: unknown field `windowsize` in rescore, expected one of `field`, `vectors`, `text`, `windowSize` `` (Issue #1969). The engine checks the other values when the search runs and throws an error containing `rescore: ...` for a bad one — for example `text` on a field without a token-level embedder, a field that is not a multi-vector field, a `windowSize` out of range, or query vectors of the wrong dimension.

The top `windowSize` results are sorted by MaxSim, and a rescored result's `score` is its MaxSim. Results beyond the window (and results in it that have no token vectors in the field) keep their first-stage order and score, after the rescored ones. See [Vector Search → Late-Interaction Rescore](../concepts/search/vector_search.md#late-interaction-rescore) for the scoring, ordering and pagination details.

```js
// Rescore the top lexical hits with precomputed query token vectors.
const { results } = await index.search("title:rust", 10, 0, undefined, {
  field: "tokens",
  vectors: [[1, 0], [0, 1]],
});

// Or let the field's token_callback embedder embed the query text.
const { results: reranked } = await index.searchVectorText("embedding", "how do lifetimes work", 10, 0, {
  field: "body_colbert",
  text: "how do lifetimes work",
  windowSize: 50,
});
```

#### Result grouping

`search`, `searchVector` and `searchVectorText` accept an optional trailing `groupBy` argument (Issue #1297). It groups the results by a field's value, so that the chunks of one document do not fill the page. Grouping runs on the final ranking, after fusion and rescore, for lexical, vector and hybrid searches alike. The other search methods have no `groupBy` argument. The argument is a plain object shaped like:

```typescript
interface GroupByOptions {
  field: string;
  groupSize?: number;
}
```

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `field` | string | -- | `_id` (chunks added with `addDocument` share their document's `_id`), or a single-valued, stored Text, Integer, Float, Boolean or DateTime field with `docValues` enabled (the defaults). |
| `groupSize` | number | `1` | How many hits each group keeps, the returned result included, `1`–`100`. |

Each returned result is then the best hit of a group: its `groupKey` is the value the group shares and its `innerHits` hold up to `groupSize - 1` further hits of the group, in ranking order (see [SearchResult](#searchresult)). `limit` and `offset` count groups. See [Result Grouping](../concepts/search/result_grouping.md) for the ordering, the candidate pool and why a group can hold fewer than `groupSize` hits.

An object without `field`, or with a value of the wrong type, throws `Invalid groupBy options: ...`, and a key the object does not take throws an error naming it, such as ``Index.search: unknown field `groupsize` in groupBy, expected `field` or `groupSize` `` (Issue #1969). The engine checks the values when the search runs and throws an error containing `group_by: ...` when `field` is unknown, of another type, multi-valued, not stored or without `docValues`, when `groupSize` is out of range, or when `offset + limit` exceeds 10,000.

```js
// Chunks added under one id are grouped by that id.
await index.addDocument("manual", { body: "Lifetimes tie a reference to its owner." });
await index.addDocument("manual", { body: "Elided lifetimes follow three rules." });
await index.addDocument("faq", { body: "Why do lifetimes appear in signatures?" });
await index.commit();

const { results } = await index.search("body:lifetimes", 10, 0, undefined, undefined, {
  field: "_id",
  groupSize: 2,
});
results.map((r) => [r.groupKey, r.innerHits.map((hit) => hit.document.body)]);
// => [["faq", []], ["manual", ["Elided lifetimes follow three rules."]]]
```

#### Sorting and distances

`search` takes two optional trailing arguments (Issue #2143). `sortBy` orders the results by the value of a field, or by the distance of its points from a center, instead of by score. `distance` returns each result's distance from a center without ordering the results by it; `searchVector` and `searchVectorText` take it too. The other search methods take neither.

```typescript
interface SortByOptions {
  field: string;
  order?: "asc" | "desc";  // default "asc"
  center?: DistanceCenter;
}

interface DistanceFromOptions {
  field: string;
  center: DistanceCenter;
}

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

With a `sortBy.center`, or with `distance`, each result has its `distance` in meters. A document with several points counts with the closest. One without a point has no distance, and a sort puts it last in both orders. With both, the results have the distance that `distance` asks for. See [Sorting by Distance](../concepts/search/lexical_search.md#sorting-by-distance) for how the distance is measured, and for when [`searchGeoNearest`](#searchgeonearestfield-lat-lon-k-limit-offset-maxradiusm) is the better choice.

A search with a vector query is ordered by score and cannot be sorted, but takes a `distance`.

An object without `field` (or, for `distance`, without `center`), or with a value of the wrong type, throws `Invalid sortBy options: ...` or `Invalid distance options: ...`. A key an object does not take, another `order`, and a `center` that is not `{ lat, lon }` or `{ x, y, z }` throw an error naming them, such as `Index.search: sortBy.center must be { lat, lon } for a Geo field or { x, y, z } for a Geo3d field`. The engine checks the rest before the search runs, and throws an error containing `sort_by: ...` or `distance: ...` for a field that is unknown or not stored, that holds points when no `center` is given, or that holds something else than the `center` is for, for a `center` out of range, and for a `sortBy` beside a vector query.

```javascript
const schema = new Schema();
schema.addTextField("category");
schema.addIntegerField("opened");
schema.addGeoField("location");
const index = await Index.create(schema);
await index.putDocument("ginza", { category: "cafe", opened: 2023, location: { lat: 35.6717, lon: 139.765 } });
await index.putDocument("ueno", { category: "cafe", opened: 2019, location: { lat: 35.7141, lon: 139.7774 } });
await index.putDocument("online", { category: "cafe", opened: 2021 });
await index.putDocument("marunouchi", { category: "cafe", opened: 2015, location: { lat: 35.682, lon: 139.765 } });
await index.commit();

// The nearest to Tokyo Station first.
const center = { lat: 35.6812, lon: 139.7671 };
const nearest = { field: "location", center };
let response = await index.search("category:cafe", 10, 0, null, null, null, null, null, null, nearest);
for (const { id, distance } of response.results) console.log(id, distance);
// marunouchi 209.49688969506568
// ginza 1073.2472049841074
// ueno 3774.7006110803723
// online null

// The newest first.
const newest = { field: "opened", order: "desc" };
response = await index.search("category:cafe", 10, 0, null, null, null, null, null, null, newest);
console.log(response.results.map((r) => r.id));
// [ 'ginza', 'online', 'ueno', 'marunouchi' ]

// In the order of the scores, with the distances.
response = await index.search("category:cafe", 2, 0, null, null, null, null, null, null, null, nearest);
console.log(response.results.map((r) => [r.id, r.distance]));
// [ [ 'ginza', 1073.2472049841074 ], [ 'ueno', 3774.7006110803723 ] ]
```

#### Hybrid fusion

`search` accepts an optional trailing `fusion` argument (Issue #1554). It chooses how a query with both lexical and vector clauses, such as `title:rust embedding:"systems programming"`, merges the two result lists. Without it, such a query fuses with RRF and `k = 60`. The other search methods cannot be hybrid and have no `fusion` argument. The argument is a plain object with exactly one of two keys:

```typescript
type FusionOptions =
  | { rrf: { k?: number } }
  | { weightedSum: { lexicalWeight?: number; vectorWeight?: number } };
```

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `rrf.k` | number | `60` | The smoothing constant of Reciprocal Rank Fusion, finite and at least `0`. |
| `weightedSum.lexicalWeight` | number | `0.5` | The weight of the min-max normalized lexical score, `0`–`1`. |
| `weightedSum.vectorWeight` | number | `0.5` | The weight of the min-max normalized vector score, `0`–`1`. At least one of the two weights must be greater than `0`. |

`null` is the same as an omitted key, so `{ rrf: {} }` is the default fusion. See [Hybrid Search → Fusion Algorithms](../concepts/search/hybrid_search.md#fusion-algorithms) for how each algorithm scores.

Unless exactly one of `rrf` and `weightedSum` is set, the call throws `Invalid fusion options: set exactly one of rrf or weightedSum`. A value of the wrong type (for example a string `k`) also throws `Invalid fusion options: ...`, and a key that `fusion`, `rrf` or `weightedSum` does not take throws an error naming it and where it is, such as ``Index.search: unknown field `window` in fusion.rrf, expected `k` `` (Issue #1969). The engine checks the values when the search runs, even for a query that is not hybrid, and throws an error containing `fusion: ...` for a value out of range, for example `fusion: rrf: k must be finite and at least 0, got -1`.

```js
// Weigh the vector similarity more than the keyword match.
const { results } = await index.search(
  'title:rust embedding:"systems programming"',
  10,
  0,
  undefined,
  undefined,
  undefined,
  { weightedSum: { lexicalWeight: 0.3, vectorWeight: 0.7 } },
);
```

#### Total hits

`search`'s `trackTotalHits` (Issue #1472) asks for the number of matching documents in the response's `totalHits`, as the HTTP gateway's `"track_total_hits"` does. Only `search` takes it; the other search methods return a response without `totalHits`.

| Value | Counts |
| :--- | :--- |
| `false`, `null` or `undefined` (the default) | Nothing: the response has no `totalHits`. |
| An integer from 1 to 4294967295 | Exactly while fewer match. Once the count reaches it, `totalHits.value` is that number with the relation `"gte"`. |
| `true` | Every match. |

Counting has a cost: until the count reaches the threshold, a search cannot skip the documents block-max pruning would skip. What a total counts for vector, hybrid and grouped searches is the engine's; see [Total hits](../laurus/engine.md#total-hits). `0` rejects with the engine's error (`track_total_hits must count at least 1 match, got UpTo(0)`), and any other value with an error naming the parameter (`Index.search: trackTotalHits must be true, false or an integer from 0 to 4294967295, got "1000"`), as for the [integer arguments](#integer-arguments).

Over five documents that match `body:rust`:

```javascript
let response = await index.search("body:rust", 2, 0, null, null, null, null, 3);
console.log(response.results.length); // 2
console.log(response.totalHits);      // { relation: 'gte', value: 3 }

response = await index.search("body:rust", 2, 0, null, null, null, null, true);
console.log(response.totalHits);      // { relation: 'eq', value: 5 }

console.log((await index.search("body:rust", 2)).totalHits); // undefined
```

#### Spell correction

`search`'s `spellCorrection` (Issue #1960) corrects the spelling of the query when the search finds few documents, as Solr's spell-check component with collation does: each word gets suggestions, their combinations make up collations, best first, and the collations are searched. See [Spell Correction in a Search](../laurus/spelling_correction.md#spell-correction-in-a-search). Only `search` takes it. It is an object with any of the keys of the HTTP gateway's `"spell_correction"` in camelCase; one left out, `undefined` or `null` keeps its default, and `{}` corrects with the defaults:

| Option | Default | Description |
| :--- | :--- | :--- |
| `field` | the schema's first default field | Where a word of the query with no field is checked: an indexed Text field |
| `suggestBelow` | `10` | The words get suggestions when the search's total is below this; `0` never asks |
| `replaceBelow` | `0` | When the search's total is below this and a collation finds documents, the response's results and total are those of the first collation found |
| `maxCollations` | `1` | The most collations returned, each one that found documents, 1 or more |
| `maxCollationTries` | `1` | How many combinations of the suggestions are taken, best first, to find the collations, 1 or more and at most the engine's limit (100 by default); each that changes the query string is searched. More combinations need `numSug` above 1 |
| `breakWords` | `false` | Whether a word is also split into two terms of its field ("icecream" into "ice cream", a phrase in the collation), as Solr's `WordBreakSolrSpellChecker` does (Issue #1998; [Word Breaks](../laurus/spelling_correction.md#word-breaks)) |
| `combineWords` | `false` | Whether two adjacent words are also joined into one term of their field ("ice cream" into "icecream") (Issue #1998) |
| `languageModel` | none: Solr's order | Order the collations to try by an n-gram language model over a field of shingles (Issue #2004; [Ordering by a Language Model](../laurus/spelling_correction.md#ordering-by-a-language-model)): an object with `field`, required, the indexed Text field of shingles whose n-grams are counted, and `smoothing` (as for [`suggestPhrase`](#suggestphrasefield-text-options)), `realWordErrorLikelihood` (`0.95`), `maxErrors` (a number from 1, a share of the query's words below; every word by default), `gramSize` (the field's shingle filter's `max_shingle_size`, 1 without one), `separator` (`" "`) and `confidence` (Issue #2019: a collation is tried only when it scores above the query as written times it; no bound by default, 1 with `readings`), each left out, `undefined` or `null` for its default |
| `readings` | `false` | With a `languageModel`, also suggest each word the terms of its field that read as it does, for a Japanese word typed with the wrong kanji for its reading; the field must record readings (Issue #2019; [Reading Candidates](../laurus/spelling_correction.md#reading-candidates)) |
| `numSug` | `1` | The most suggestions per word, 1 or more. In `"always"` mode a word the index holds is its own first suggestion, before these |
| `suggestMode`, `maxEdits`, `minPrefix`, `maxInspections`, `accuracy`, `thresholdFrequency`, `minQueryLength`, `maxQueryLength`, `maxQueryFrequency`, `comparator`, `stringDistance` | as for `suggest` | The options of [`suggest`](#suggestfield-text-options), with the same types |

Over the four chunks of the suggestions' example:

```javascript
const response = await index.search(
  "body:ownrship body:ruls",
  undefined, undefined, undefined, undefined, undefined, undefined,
  true,
  { replaceBelow: 1 },
);
console.log(JSON.stringify(response.spellCorrection));
// {"collations":[{"corrections":[{"endOffset":13,"startOffset":5,"token":"ownrship","word":"ownership"},{"endOffset":23,"startOffset":19,"token":"ruls","word":"rules"}],"query":"body:ownership body:rules","totalHits":{"relation":"eq","value":1}}],"replaced":true,"suggestions":[{"endOffset":13,"field":"body","startOffset":5,"suggestions":[{"freq":1,"score":0.875,"word":"ownership"}],"token":"ownrship"},{"endOffset":23,"field":"body","startOffset":19,"suggestions":[{"freq":1,"score":0.75,"word":"rules"}],"token":"ruls"}]}
console.log(JSON.stringify(response.results.map((r) => r.id))); // ["manual"]
```

The query finds no document, so each word gets suggestions, as tokens of `suggest` with their byte offsets in the query string. The collation finds one, and `replaceBelow` 1 makes its results the response's. The response's `spellCorrection` is `{ suggestions, collations, replaced }`, and absent when the search did not ask. `collations` holds the collations that found documents, best first, at most `maxCollations`, each `{ query, totalHits, corrections: [{ token, startOffset, endOffset, word }] }`: the query with the corrections made, its total, counted as `trackTotalHits` asks and absent when it asks for none, and each word replaced, with its byte offsets in the query string and the suggestion that replaced it (Issue #1991). It is empty when the search did not ask, or no collation tried found any. `replaced` tells whether the response's results and total are those of the first collation. See [Results](../laurus/spelling_correction.md#results).

With `numSug` 2, "ruls" gets "rules" and "rust", and both combinations find documents (Issue #1991):

```javascript
const several = await index.search(
  "body:ownrship body:ruls",
  undefined, undefined, undefined, undefined, undefined, undefined, undefined,
  { numSug: 2, maxCollationTries: 4, maxCollations: 3 },
);
console.log(JSON.stringify(several.spellCorrection.collations.map((c) => c.query)));
// ["body:ownership body:rules","body:ownership body:rust"]
```

`languageModel` tries the collations in the order of an n-gram language model over a field of shingles, instead of Solr's (Issue #2004). Over the index of [`suggestPhrase`](#suggestphrasefield-text-options), "bxll" gets "bell", in three documents, before "ball", in one, so Solr's order tries "bell game" first; the field of shingles holds "ball game", so the model tries it first:

```javascript
const correction = { numSug: 2, maxCollations: 2, maxCollationTries: 2 };
const queries = (response) => response.spellCorrection.collations.map((c) => c.query);
const search = (query, spellCorrection) =>
  index.search(query, undefined, undefined, undefined, undefined, undefined, undefined, undefined, spellCorrection);
console.log(JSON.stringify(queries(await search("bxll game", correction))));
// ["bell game","ball game"]
console.log(JSON.stringify(queries(await search("bxll game", {
  ...correction,
  languageModel: { field: "title_shingles" },
}))));
// ["ball game","bell game"]
```

The counts, `maxCollations`, `maxCollationTries`, `suggestBelow` and `replaceBelow` are integers from 0 to 4294967295, as for the [integer arguments](#integer-arguments). The object is read as `suggest`'s options are: `search` rejects a value that is not an object, a key it does not take, a value of the wrong type and a count out of range with an error naming `spellCorrection` (`spellCorrection.numSug` for a count, `spellCorrection.languageModel` for a key of the language model), and a key it does not take is not reported when it is `undefined` or `null`. A mode, comparator or string distance name laurus does not read, and a value the engine refuses (`NaN` and the infinities included), reject with the engine's error, as for `suggest`:

```text
Error: Index.search: unknown field `size` in spellCorrection, expected one of `field`, `suggestBelow`, `replaceBelow`, `maxCollations`, `maxCollationTries`, `breakWords`, `combineWords`, `languageModel`, `readings`, `numSug`, `suggestMode`, `maxEdits`, `minPrefix`, `maxInspections`, `accuracy`, `thresholdFrequency`, `minQueryLength`, `maxQueryLength`, `maxQueryFrequency`, `comparator`, `stringDistance`
Error: Invalid argument: spell_correction: num_sug must be 1 or more, got 0
```

#### `searchGeoNearest(field, lat, lon, k, limit?, offset?, maxRadiusM?)`

k-nearest-neighbour search over a `Geo` field, as `geo_nearest` in the
[query DSL](../concepts/query_dsl.md) (Issue #2142). Returns the `k` documents
closest to `(lat, lon)`, none farther than `maxRadiusM` metres. A hit `d` metres
away scores `1 / (1 + d / 1000)`. Rejects if the latitude or longitude is out of
range.

- **Parameters:**
  - `field` (string) -- Geo field name.
  - `lat`, `lon` (number) -- Centre latitude and longitude.
  - `k` (number) -- Number of nearest neighbours to return.
  - `limit`, `offset` (number, optional)
  - `maxRadiusM` (number, optional) -- Largest distance of a hit, in metres.
- **Returns:** `Promise<SearchResponse>`, without `totalHits`

For the nearest of the documents that match other clauses, put `geo_nearest`
beside them in the query of `search`
([which ones count](../concepts/search/lexical_search.md#geonearestquery)):

```javascript
// The 10 places nearest to Tokyo Station
await index.searchGeoNearest("location", 35.6812, 139.7671, 10);
// The 10 cafes nearest to it
await index.search("+category:cafe +location:geo_nearest(35.6812, 139.7671, 10)", 10);
```

#### `searchGeoPolygon(field, exterior, holes?, limit?, offset?)`

Polygon search over a `Geo` field, as `geo_polygon` in the
[query DSL](../concepts/query_dsl.md). Returns documents with a point inside
the exterior ring and outside every hole: a point on the exterior is inside, a
point on the edge of a hole is outside. Every hit scores 1.0.

A vertex is a `{ lat, lon }` object, as a point in a document is written. A ring
is closed if its last vertex is not its first. An edge takes the shorter way
between its two vertices (their longitudes differ by 180° or less), so a polygon
may cross the antimeridian. Rejects if a vertex is not a `{ lat, lon }` object, a
ring has fewer than 3 distinct vertices, a latitude or longitude is out of
range, an edge spans exactly 180° of longitude, or a ring goes around a pole.

- **Parameters:**
  - `field` (string) -- Geo field name.
  - `exterior` (`{ lat, lon }[]`) -- The exterior ring.
  - `holes` (`{ lat, lon }[][]`, optional) -- Rings like `exterior`; `null` or
    `undefined` for none.
  - `limit`, `offset` (number, optional)
- **Returns:** `Promise<SearchResponse>`, without `totalHits`

```javascript
const exterior = [
  { lat: 35.0, lon: 139.0 }, { lat: 35.0, lon: 140.0 },
  { lat: 36.0, lon: 140.0 }, { lat: 36.0, lon: 139.0 },
];
const hole = [
  { lat: 35.4, lon: 139.4 }, { lat: 35.4, lon: 139.6 },
  { lat: 35.6, lon: 139.6 }, { lat: 35.6, lon: 139.4 },
];
const { results } = await index.searchGeoPolygon("location", exterior, [hole], 10);
```

#### `searchGeoPolyline(field, vertices, distanceM, limit?, offset?)`

Distance-to-polyline search over a `Geo` field, as `geo_polyline` in the
[query DSL](../concepts/query_dsl.md). Returns documents with a point within
`distanceM` metres of the polyline, along the surface (radius 6,371,000 m, as
`geo_distance`). Each edge is the shorter great-circle arc between its two
vertices; one vertex is a point. A hit scores `1 - d / distanceM` by its
closest point. Rejects if a vertex is not a `{ lat, lon }` object, there is no
vertex, a latitude or longitude is out of range, or an edge joins two antipodal
points (or points within about 640 m of them); add a vertex between them.

- **Parameters:**
  - `field` (string) -- Geo field name.
  - `vertices` (`{ lat, lon }[]`) -- The polyline.
  - `distanceM` (number) -- Maximum distance from the polyline (metres).
  - `limit`, `offset` (number, optional)
- **Returns:** `Promise<SearchResponse>`, without `totalHits`

#### `searchGeo3dDistance(field, x, y, z, distanceM, limit?, offset?)`

Sphere search over a 3D ECEF point field. Returns documents whose `(x, y, z)`
coordinate is within `distanceM` metres of the centre. See
[Geo3d concepts](../concepts/geo3d.md) for ECEF theory.

- **Parameters:**
  - `field` (string) -- Geo3d field name.
  - `x`, `y`, `z` (number) -- Centre ECEF coordinate (metres).
  - `distanceM` (number) -- Maximum distance from the centre (metres).
  - `limit`, `offset` (number, optional)
- **Returns:** `Promise<SearchResponse>`, without `totalHits`

#### `searchGeo3dBoundingBox(field, minX, minY, minZ, maxX, maxY, maxZ, limit?, offset?)`

Axis-aligned 3D bounding-box search over a 3D ECEF point field.

- **Parameters:**
  - `field` (string) -- Geo3d field name.
  - `minX`, `minY`, `minZ`, `maxX`, `maxY`, `maxZ` (number) -- Box bounds (metres).
  - `limit`, `offset` (number, optional)
- **Returns:** `Promise<SearchResponse>`, without `totalHits`

#### `searchGeo3dNearest(field, x, y, z, k, limit?, offset?, maxRadiusM?)`

k-nearest-neighbour search over a 3D ECEF point field. Returns the `k`
documents closest to `(x, y, z)`, none farther than `maxRadiusM` metres.

- **Parameters:**
  - `field` (string) -- Geo3d field name.
  - `x`, `y`, `z` (number) -- Centre ECEF coordinate (metres).
  - `k` (number) -- Number of nearest neighbours to return.
  - `limit`, `offset` (number, optional)
  - `maxRadiusM` (number, optional) -- Largest distance of a hit, in metres.
- **Returns:** `Promise<SearchResponse>`, without `totalHits`

#### `searchGeo3dPolyline(field, vertices, distanceM, limit?, offset?)`

Distance-to-polyline search over a 3D ECEF point field, as `geo3d_polyline` in
the [query DSL](../concepts/query_dsl.md). Returns documents whose point is
within `distanceM` metres of the polyline. Each edge is the straight segment
between its two vertices, a chord below the surface (see
[Geo3d concepts](../concepts/geo3d.md)); one vertex is a point. A hit scores
`1 - d / distanceM` by its closest point. Rejects if a vertex is not an
`{ x, y, z }` object, there is no vertex, or a coordinate is not finite.

- **Parameters:**
  - `field` (string) -- Geo3d field name.
  - `vertices` (`{ x, y, z }[]`) -- The polyline, in ECEF metres.
  - `distanceM` (number) -- Maximum distance from the polyline (metres).
  - `limit`, `offset` (number, optional)
- **Returns:** `Promise<SearchResponse>`, without `totalHits`

#### `searchGeo3dPolygon(field, exterior, holes?, limit?, offset?)`

Polygon search over a 3D ECEF point field, as `geo3d_polygon` in the
[query DSL](../concepts/query_dsl.md). Returns documents whose point's direction
from the Earth's centre is inside the exterior ring and outside every hole,
whatever its height: a point on the exterior is inside, a point on the edge of a
hole is outside. Each edge is the plane through the centre and its two vertices,
so a polygon may cross the antimeridian or hold a pole (see
[Geo3d concepts](../concepts/geo3d.md)). Every hit scores 1.0.

A vertex is an `{ x, y, z }` object in metres, as a point in a document is
written. A ring is closed if its last vertex is not its first, and the polygon
has to lie within a hemisphere. Rejects if a vertex is not an `{ x, y, z }`
object, a coordinate is not finite, a vertex is the centre, a ring has fewer
than 3 distinct directions, or the polygon is not within a hemisphere.

- **Parameters:**
  - `field` (string) -- Geo3d field name.
  - `exterior` (`{ x, y, z }[]`) -- The exterior ring, in ECEF metres.
  - `holes` (`{ x, y, z }[][]`, optional) -- Rings like `exterior`; `null` or
    `undefined` for none.
  - `limit`, `offset` (number, optional)
- **Returns:** `Promise<SearchResponse>`, without `totalHits`

#### `stats()`

Return index statistics.

- **Returns:** `{ documentCount: number, vectorFields: { [name]: { count, dimension } } }`

#### `suggest(field, text, options?)`

Suggest spelling corrections for each word of a text from the terms of an
indexed Text field, as Elasticsearch's term suggester does (Issue #1945). The
text is analyzed with the field's analyzer, and every token is checked on one
snapshot of the committed index; see
[Suggestions for a Text](../laurus/spelling_correction.md#suggestions-for-a-text).
Over the four chunks of the
[HTTP gateway's grouping example](../laurus-server/http_gateway.md#search-with-grouping):

```javascript
console.log(JSON.stringify(await index.suggest("body", "Rust ownrship ruls")));
// {"tokens":[{"endOffset":4,"field":"body","startOffset":0,"suggestions":[],"token":"rust"},{"endOffset":13,"field":"body","startOffset":5,"suggestions":[{"freq":1,"score":0.875,"word":"ownership"}],"token":"ownrship"},{"endOffset":18,"field":"body","startOffset":14,"suggestions":[{"freq":1,"score":0.75,"word":"rules"},{"freq":3,"score":0.5,"word":"rust"}],"token":"ruls"}]}
```

- **Parameters:**
  - `field` (string) -- The indexed Text field whose analyzer analyzes `text`
    and whose terms are suggested. Not `_id`.
  - `text` (string) -- The text to correct.
  - `options` (object, optional) -- The settings of `SuggestRequest` in
    camelCase, described under
    [The Request](../laurus/spelling_correction.md#the-request); one left
    out, `undefined` or `null` keeps its default:
    - `numSug` (default 5) -- The most suggestions per token, 1 or more.
    - `suggestMode` (default `"when_not_in_index"`) -- When a token gets
      suggestions: `"when_not_in_index"` (only a token no document holds),
      `"more_popular"` (only words more documents hold than hold the token)
      or `"always"`, in any ASCII case.
    - `maxEdits` (default 2) -- The most edits between a suggestion and the
      token, 1 or 2.
    - `minPrefix` (default 1) -- How many leading code points a suggestion
      shares with the token.
    - `maxInspections` (default 5) -- How many candidates are kept for each
      suggestion asked for, 1 or more.
    - `accuracy` (default 0.5) -- The least score of a suggestion, by the
      string distance (`1 - edits / length` by default).
    - `thresholdFrequency` (default 0) -- How many documents a suggestion
      must be in: from 1 up, a whole number it must be in more than; below
      1, a fraction of the documents.
    - `minQueryLength` (default 4) -- The shortest token, in code points,
      that gets suggestions.
    - `maxQueryLength` (no limit by default) -- The longest token, in code
      points, that gets suggestions, at least `minQueryLength`.
    - `maxQueryFrequency` (default 0.01) -- The most documents that can hold
      a token that gets suggestions: from 1 up, a whole number; below 1, a
      fraction of the documents.
    - `comparator` (default `"noisy_channel"`) -- The order of the
      suggestions: `"noisy_channel"` (by a noisy-channel score of the
      document frequency and the edits), `"score"` (by score, then document
      frequency; Lucene's default) or `"frequency"` (by document frequency,
      then score).
    - `stringDistance` (default `"internal"`) -- The string distance that
      scores the candidates (Issue #1994): `"internal"`, `"damerau_levenshtein"`
      (the same values), `"levenshtein"`, `"jaro_winkler"` or `"ngram"`, as
      Elasticsearch's `string_distance`
      ([String Distances](../laurus/spelling_correction.md#string-distances)).
- **Returns:** `Promise<{ tokens }>`: one entry per token, in the order the
  analyzer gives them, with `field` (Issue #1960), `token`, its byte offsets
  in the text
  (`startOffset`, `endOffset`, in UTF-8) and its `suggestions`, best first,
  each with `word`, `score` and `freq`. A token without suggestions has an
  empty list: "rust" is in the index, so in the default mode it gets none.
  A token is never its own suggestion.
- **Rejects** for an option the method does not take, a value of the wrong
  type, a count that is not an integer from 0 to 4294967295, a mode,
  comparator or string distance name laurus does not read, a field that is not an indexed Text
  field, and a setting out of range (`NaN` and the infinities included),
  e.g. ``Index.suggest: unknown field `size`, expected one of `numSug`, ...``.
  An option set to `undefined` or `null`, known or not, is left out.

#### `suggestPhrase(field, text, options?)`

Suggest corrections of a whole text, as Elasticsearch's phrase suggester does
(Issue #2004). Each word's candidates come from the terms of an indexed Text
field, and each combination of them is scored by how likely each word was
written for its candidate and how likely the candidates follow each other in
the field, so that of two candidates the one that fits the next word wins; see
[Phrase Suggestions](../laurus/spelling_correction.md#phrase-suggestions). The
field must be analyzed with a `shingle` filter that emits unigrams, so that its
terms hold the words and their runs of 2 to 3 words; index the text a second
time in that field. With the HTTP gateway's
[phrase suggestion example](../laurus-server/http_gateway.md#phrase-suggestions):

```javascript
const schema = new Schema();
schema.addAnalyzerDefinition("words", {
  tokenizer: { type: "regex" },
  tokenFilters: [{ type: "lowercase" }],
});
schema.addAnalyzerDefinition("shingles", {
  tokenizer: { type: "regex" },
  tokenFilters: [{ type: "lowercase" }, { type: "shingle", min_shingle_size: 2, max_shingle_size: 3 }],
});
schema.addTextField("title", undefined, undefined, undefined, undefined, "words");
schema.addTextField("title_shingles", false, undefined, undefined, undefined, "shingles");
schema.setDefaultFields(["title"]);
const index = await Index.create(schema);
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
// {"suggestions":[{"highlighted":"<em>nobel</em> prize","score":0.2738218307495117,"text":"nobel prize"}]}
console.log(JSON.stringify(await index.suggestPhrase("title_shingles", "noble prize", {
  suggestMode: "always",
  confidence: 0,
})));
// {"suggestions":[{"score":0.2738218307495117,"text":"nobel prize"},{"score":0.06113471835851669,"text":"noble prize"}]}
```

"noble prize" is a real-word error: "noble" is a word the field holds, so it
gets candidates only with `suggestMode: "always"`. Only the suggestions that
score above the text as written times `confidence` (1.0 by default) are
returned; with a `confidence` of 0, the text as written follows. In the
default mode a word the field lacks gets candidates: `"nobl prize"` gets
"nobel prize", then "noble prize".

- **Parameters:**
  - `field` (string) -- The indexed Text field whose terms give the candidates
    and the n-gram frequencies; `text` is analyzed with its analyzer. Not
    `_id`.
  - `text` (string) -- The text to correct.
  - `options` (object, optional) -- The settings of `PhraseSuggestRequest` in
    camelCase, described under
    [The Phrase Request](../laurus/spelling_correction.md#the-phrase-request);
    one left out, `undefined` or `null` keeps its default:
    - `size` (default 5) -- The most suggestions returned, 1 to 100.
    - `gramSize` (default: the field's shingle filter's `max_shingle_size`,
      else 1) -- The largest n-gram scored, 1 or more.
    - `realWordErrorLikelihood` (default 0.95) -- The channel score of a word
      kept as written, above 0.
    - `confidence` (default 1.0) -- A suggestion must score above the text as
      written times this, 0 or more; 0 returns the best suggestions whatever
      they score.
    - `maxErrors` (default 0.5) -- The most words a suggestion changes, above
      0: from 1, a number; below 1, a share of the words, at least 1.
    - `separator` (default `" "`) -- What joins an n-gram's words in the
      field's terms: the shingle filter's `token_separator`, not empty.
    - `tokenLimit` (default 10) -- A text of this many words or more gets no
      suggestion, 1 to 1000.
    - `smoothing` (default stupid backoff, 0.4) -- How an n-gram the field
      holds rarely or never gets a probability: an object with exactly one of
      the keys `stupidBackoff` (`{ discount: 0.4 }`), `laplace`
      (`{ alpha: 0.5 }`) and `linearInterpolation`
      (`{ trigramLambda: 0.6, bigramLambda: 0.3, unigramLambda: 0.1 }`). A
      `discount` or `alpha` left out keeps the value shown; the three lambdas
      are required and must sum to 1.
    - `preTag`, `postTag` (none by default) -- The tags around each run of
      changed words in a suggestion's `highlighted`, both or neither.
    - `numSug` (default 5) -- The most candidates per word, 1 or more.
    - `suggestMode` (default `"when_not_in_index"`) -- When a word gets
      candidates, as for `suggest`. A word the field holds gets none in
      `"when_not_in_index"`, so a real-word error needs `"always"`.
    - `comparator` (default `"score"`) -- The order of a word's candidates
      before the most promising are kept: `"score"`, `"noisy_channel"` or
      `"frequency"`.
    - `maxEdits`, `minPrefix`, `maxInspections`, `accuracy`,
      `thresholdFrequency`, `minQueryLength`, `maxQueryLength`,
      `maxQueryFrequency`, `stringDistance` -- The candidates' checker, as for
      `suggest`.
    - `readings` (default false) -- Also offer each word the terms of the
      field that read as it does, for a Japanese word typed with the wrong
      kanji for its reading; the field must record readings (Issue #2019;
      [Reading Candidates](../laurus/spelling_correction.md#reading-candidates)).
- **Returns:** `Promise<{ suggestions }>`: the suggestions, best first, each
  with `text` (the analyzed words, joined by spaces), `score` and, when
  `preTag` and `postTag` ask for it, `highlighted`.
- **Rejects** as `suggest` does, and also for a `preTag` without a `postTag`
  or the reverse, and for a malformed `smoothing`, naming the key:

```text
Error: Index.suggestPhrase: smoothing must have exactly one of `stupidBackoff`, `laplace` and `linearInterpolation`
Error: Index.suggestPhrase: unknown field `beta` in smoothing.laplace, expected `alpha`
Error: Invalid argument: suggest_phrase: size must be 1 to 100, got 0
```

## WAL sync policy / durability

Each write is appended to the engine's in-memory write-ahead log (WAL).
`Index.create` and `Index.open` accept an optional `walSyncPolicy` that
controls how often that WAL is flushed. The default (omit the argument) is
per-record sync.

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
| `WalSyncPolicy.perRecord()` | Default. Flush after every WAL record. |
| `WalSyncPolicy.group(...)` | Group commit. Batch the flush across writes. |

`group(...)` parameters (omit any argument to keep its default):

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `maxRecords` | `1024` | Flush once this many records have accumulated. |
| `maxBytes` | `1048576` (1 MiB) | Flush once this many unsynced bytes have accumulated. |
| `maxIntervalMs` | none | Periodic flush timer (milliseconds). A non-zero value is a **no-op on wasm** (see caveats); `0` (or any value below `1`) syncs every append. |

With group commit the engine WAL is flushed when **either** `maxRecords` or
`maxBytes` is reached, and always at `commit()`. A crash can lose up to the
last unsynced batch — the same trade-off as SQLite's `synchronous = NORMAL`.

### `flushWal()` (durable barrier)

`flushWal()` forces a flush of the in-memory engine WAL on demand.

- **Returns:** `Promise<void>`

### WASM caveats

WebAssembly has no background threads or direct filesystem, so two behaviours
differ from the native bindings:

- **A non-zero `maxIntervalMs` is a no-op.** The periodic flush timer requires
  a background thread, which is unavailable on wasm. Group commit still flushes
  on the `maxRecords` / `maxBytes` thresholds and at `commit()`. A zero
  `maxIntervalMs` needs no timer, so it applies on wasm too and syncs every
  append.
- **`flushWal()` flushes the in-memory engine WAL only.** OPFS persistence
  still happens at `commit()`. For durable persistence on wasm, call
  `commit()`.

```javascript
import { Index, Schema, WalSyncPolicy } from "./pkg/laurus_wasm.js";

const schema = new Schema();
schema.addTextField("title");

// Opt into group commit. maxIntervalMs is accepted but ignored on wasm.
const policy = WalSyncPolicy.group(4096, undefined, 1000);
const index = await Index.open("my-index", schema, policy);

for (let i = 0; i < 10000; i++) {
  await index.putDocument(`doc${i}`, { title: `Document ${i}` });
}

await index.flushWal(); // flushes the engine WAL (not OPFS)
await index.commit();   // makes changes searchable AND persists to OPFS
```

## Commit policy / auto-commit

A commit materializes buffered writes into the searchable stores.
`Index.create` and `Index.open` accept an optional `commitPolicy` that controls
whether the engine commits on your behalf. The default (omit the argument) is
manual: you drive every `commit()` yourself.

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
| `CommitPolicy.intervalMs(ms)` | Auto-commit at least every `ms` milliseconds via a background timer (default: none). **Native only — no-op on wasm.** |

With `everyDocs(n)` the engine commits once every `n` applied documents. The
counter spans both singular and batch ingest, and it also fires **within** a
batch — a `putDocuments` call larger than `n` triggers one or more commits mid
batch. `everyDocs(0)` is valid and disables auto-commit, which is equivalent to
`CommitPolicy.manual()`.

`intervalMs(ms)` is the time-based counterpart of `everyDocs`: a background
timer commits at least every `ms` milliseconds, so a trailing partial batch is
committed even while ingestion is idle. It is **native only** — see the WASM
note below.

`commitPolicy` is **orthogonal** to `walSyncPolicy`: `walSyncPolicy` governs how
often the WAL is fsynced for durability, while `commitPolicy` governs when the
stores materialize buffered writes into searchable state. They are configured
independently.

### WASM note

Unlike `walSyncPolicy`'s `maxIntervalMs` background timer (a no-op on wasm),
`everyDocs` needs **no** background thread — the document counter is checked
inline during ingestion — so auto-commit works fully under WebAssembly.

`intervalMs`, by contrast, relies on a background timer just like
`walSyncPolicy`'s `maxIntervalMs`, and wasm has no background threads. The
factory still constructs a value so portable policy code keeps compiling, but
the timer never runs under WebAssembly and **`intervalMs` has no effect on
wasm** — no timed commit ever fires. Use `everyDocs` for auto-commit on wasm.

```javascript
import { Index, Schema, CommitPolicy } from "./pkg/laurus_wasm.js";

const schema = new Schema();
schema.addTextField("title");

// Auto-commit after every 1000 applied documents.
const index = await Index.open(
  "my-index",
  schema,
  undefined,
  CommitPolicy.everyDocs(1000),
);

for (let i = 0; i < 10000; i++) {
  await index.putDocument(`doc${i}`, { title: `Document ${i}` });
}
// The engine has auto-committed 10 times; no explicit commit() required.
```

## Query cache limits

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

Lower the limits if the page has little memory to spare: WebAssembly can address
4 GiB in all, and does not give memory back to the browser once it has grown.

```javascript
import { Index, Schema, QueryCacheLimits } from "./pkg/laurus_wasm.js";

const schema = new Schema();
schema.addTextField("title");

// Up to 64 MiB of posting lists and term statistics, and 16 MiB of filter results.
const limits = new QueryCacheLimits(64 * 1024 * 1024, 16 * 1024 * 1024);
console.log(limits.maxCacheMemory, limits.maxFilterCacheMemory);
// 67108864 16777216

const index = await Index.open("my-index", schema, undefined, undefined, limits);
```

## Schema

Builder for defining index fields and embedders.

### Constructor

#### `new Schema()`

Create an empty schema.

### Methods

#### `addTextField(name, stored?, indexed?, termVectors?, docValues?, analyzer?, multiValued?, positionIncrementGap?, highlightOffsets?, readings?)`

Add a full-text field. `docValues` controls whether the value is also
copied into DocValues, the column-oriented store sort/facet/aggregation
read from (Issue #1047, default `true`); takes effect only when `stored`
is also `true`. `analyzer` is the name of a parameter-less built-in
(`"standard"`, `"english"`, `"keyword"`, `"simple"`, `"noop"`) or the
name of a runtime analyzer registered via `addAnalyzer()`. Pass
`multiValued: true` to accept arrays of strings (Issue #1175); a term
query then matches if any element contains the term, and a phrase query
never spans two elements unless its slop reaches `positionIncrementGap`
(default `100`; `0` numbers the elements as if concatenated). Values are
read back as an array of strings. Pass `true` as `highlightOffsets` to
store the field's tokens for highlighting (Issue #1879): a search then
highlights the field without analyzing each hit's text again. It takes
effect only when the field is indexed and stored. Pass `true` as
`readings`, the last argument, to record how the field's terms are read
(Issue #2019), so that spell correction can suggest the terms that read
as a typed word does; the analyzer has to give readings (a
`JapaneseAnalyzer` built with a `reading` field), and it takes effect
only when the field is indexed.

For Japanese morphological analysis, build a `JapaneseAnalyzer` from
raw IPADIC bytes and register it with `addAnalyzer()` first; see
[`JapaneseAnalyzer.fromBytes`](#japaneseanalyzerfrombytesmetadata-dicttrie--mode-reading)
and [`addAnalyzer`](#addanalyzername-analyzer) below.

#### `addIntegerField(name, stored?, indexed?, multiValued?, docValues?)`

Add a 64-bit integer field. Pass `multiValued: true` to accept arrays of
integers; range queries then match if any value satisfies the predicate
(Lucene-style "any match" with constant scoring). See `docValues` above.

#### `addFloatField(name, stored?, indexed?, multiValued?, docValues?)`

Add a 64-bit float field. Pass `multiValued: true` to accept arrays of
floats; range queries then match if any value satisfies the predicate
(Lucene-style "any match" with constant scoring). See `docValues` above.

#### `addBooleanField(name, stored?, indexed?, multiValued?, docValues?)`

Add a boolean field. Pass `multiValued: true` to accept arrays of booleans;
a term query such as `flags:true` then matches if any element equals the
queried value (Lucene-style "any match" — each element is its own term
posting, so repeated elements raise the term frequency, not the hit count).
Values are read back as an array of booleans. See `docValues` above.

#### `addDatetimeField(name, stored?, indexed?, multiValued?, docValues?)`

Add a date/time field. Pass `multiValued: true` to accept arrays of RFC 3339
strings; range queries (`searchDateTimeRange` and DSL date ranges) then match
if any instant satisfies the predicate (Lucene-style "any match" with constant
scoring). Values are read back as an array of RFC 3339 strings normalized to
UTC. See `docValues` above.

#### `addGeoField(name, stored?, indexed?, multiValued?, docValues?)`

Add a geographic coordinate field. Pass `multiValued: true` to accept arrays
of `{ lat, lon }` objects; distance and bounding-box queries then match if
any point satisfies the predicate (Lucene-style "any match"), scoring the
document by its closest point. See `docValues` above.

#### `addGeo3dField(name, stored?, indexed?, multiValued?, docValues?)`

Add a 3D ECEF Cartesian point field. Values are submitted as a `{ x, y, z }`
object with metres units. Pass `multiValued: true` to accept arrays of
`{ x, y, z }` objects; the 3D queries then match if any point satisfies the
predicate (Lucene-style "any match"), scoring the document by its closest
point. See [Geo3d concepts](../concepts/geo3d.md) for ECEF theory, and
`docValues` above.

The WASM binding does not expose `GeoNearestQuery` / `GeoPolygonQuery` /
`GeoPolylineQuery` / `Geo3dDistanceQuery` / `Geo3dBoundingBoxQuery` /
`Geo3dNearestQuery` / `Geo3dPolylineQuery` / `Geo3dPolygonQuery` as JS classes
(wasm-bindgen cannot expose `dyn Query` trait objects). Instead, use the
`Index.searchGeoNearest` / `Index.searchGeoPolygon` / `Index.searchGeoPolyline` /
`Index.searchGeo3dDistance` / `Index.searchGeo3dBoundingBox` /
`Index.searchGeo3dNearest` / `Index.searchGeo3dPolyline` /
`Index.searchGeo3dPolygon` methods documented above, or the query DSL to combine
them with other clauses.

#### `addBytesField(name, stored?, multiValued?)`

Add a binary data field. No `docValues` option: a `Bytes` value is never
written to DocValues regardless. Pass `multiValued: true` to accept an array
of base64 strings (Issue #1176), decoded element-wise by the schema-aware
coercion the same way a single base64 string is; `Bytes` is never indexed,
so unlike every other `multiValued` option this has no query-matching
semantics — it only governs the stored shape and ingestion arity. Values
are read back as an array of byte-integer arrays with MIME dropped, the
same input/output asymmetry the scalar field already has.

#### `addHnswField(name, dimension, distance?, m?, efConstruction?, defaultEfSearch?, embedder?, quantizer?, subvectorCount?, rerankStorage?, pqCodebookPath?, baseWeight?)`

Add an HNSW vector index field.

- `distance`: `"cosine"` (default), `"euclidean"`, `"dot_product"`,
  `"manhattan"`, `"angular"`
- `m`: Branching factor (default 16)
- `efConstruction`: Build-time expansion (default 200)
- `defaultEfSearch`: Schema-level default for the query-time `ef_search`
  candidate-list size; when omitted, a search uses twice the larger of
  `efConstruction` and 50, which is 400 with the default `efConstruction`
  of 200 (see
  [Schema and Fields](../concepts/schema_and_fields.md#default_ef_search-the-search-time-recall-knob))
- `quantizer`: `"scalar_8bit"` (default), `"float16"` or
  `"product_quantization"` (requires `subvectorCount`)
- `subvectorCount`: number of PQ sub-vectors; must divide `dimension`
- `rerankStorage`: omit (default) or `"f32"` to store a full-precision
  rerank sidecar
- `pqCodebookPath`: omit (default) or the storage-relative file name of
  a shared PQ codebook (Issue #631) to reuse across segments instead of
  per-segment training
- `baseWeight`: this field's relative scoring priority when searched
  alongside other vector fields (default `1.0`, Issue #1084); see
  [Vector Search → Weights](../concepts/search/vector_search.md#weights)

#### `addFlatField(name, dimension, distance?, embedder?, baseWeight?, quantizer?)`

Add a brute-force vector index field.

- `quantizer`: `"scalar_8bit"` (default) or `"float16"`;
  `"product_quantization"` is HNSW-only and throws

#### `addIvfField(name, dimension, distance?, nClusters?, nProbe?, embedder?, baseWeight?, quantizer?)`

Add an IVF vector index field.

- `nClusters`: Number of partitioning clusters (default 100)
- `nProbe`: Least number of clusters to probe at query time (default 1)
- `quantizer`: `"scalar_8bit"` (default) or `"float16"`;
  `"product_quantization"` is HNSW-only and throws

**Vector quantization & rerank storage** (HNSW fields; `quantizer` also on Flat and IVF fields):

- `quantizer` — `"scalar_8bit"` (default, 4× compression), `"float16"` (IEEE 754 half precision, 2× compression, nothing to train; Issue #623) or `"product_quantization"` for higher compression. Product quantization requires `subvectorCount` (must divide `dimension`) and is HNSW-only.
- `rerankStorage` — set to `"f32"` to write a full-precision `*.hnsw.f32` sidecar enabling exact Stage-2 rerank; omit to keep the int8-only segment.
- `pqCodebookPath` — storage-relative file name of a shared PQ codebook (Issue #631), trained once via the `laurus train pq-codebook` CLI command. Only meaningful with `quantizer: "product_quantization"`; commits then encode against the pre-trained codebook instead of re-training k-means per segment. Omit to keep per-segment training.

#### `addMultiVectorField(name, dimension, distance?, embedder?, storage?, poolFactor?)`

Add a multi-vector field (Issue #1351): a variable number of token vectors per document, such as the per-token embeddings of a ColBERT-style model. It has no ANN index and is never a search target; only the [late-interaction rescore](#late-interaction-rescore) reads it. See [Schema & Fields → Multi-Vector Fields](../concepts/schema_and_fields.md#multi-vector-fields).

- `dimension`: length of every token vector; must be greater than 0
- `distance`: `"cosine"` (default; vectors are L2-normalized when written) or `"dot_product"`
- `embedder`: optional name of a `"token_callback"` embedder registered via [`addEmbedder`](#addembeddername-config), which embeds text values and rescore query text
- `storage`: on-disk element kind of the token vectors (Issue #1346) — `"f32"` (default, exact), `"f16"` (2x smaller), `"int8"` (~4x smaller), or `"binary"` (32x smaller, 1 bit per element; requires `"cosine"`)
- `poolFactor`: token pooling (Issue #1346) — each document keeps about `1 / poolFactor` of its token vectors by averaging similar ones at index time (default `1`, all; `0` throws)

The options are validated when the field is added: a `dimension` of 0, any other `distance`, or an unrecognized `storage` throws.

A value is a nested number array with one array per token (`tokens: [[0.1, 0.2], [0.3, 0.4]]`), holding 1 to 8,192 vectors of the field's dimension. With a `"token_callback"` embedder on the field, a string value works too: the callback embeds it with role `"document"` when the document is indexed. The token vectors are not stored, so `getDocuments` and search results never include the field.

```javascript
schema.addMultiVectorField("tokens", 2, "dot_product");
// ...
await index.putDocument("doc1", { title: "Rust", tokens: [[0.9, 0.2], [0.1, 0.8]] });
```

Every `add*Field` method above throws when `name` starts with `_` (other than `_id`) or holds `:`, and adds nothing. A schema loaded with `fromToml` keeps accepting such a field, so a persisted schema still loads; creating a new `Index` from it throws. Opening an existing index whose schema, or whose segments, hold a field name with `:` throws as well. See [Field Naming](../laurus-cli/schema_format.md#field-naming).

#### `addAnalyzer(name, analyzer)`

Register a pre-built analyzer instance under `name`. Resolved before the
parameter-less built-in names and before `schema.analyzers` definitions
when text fields reference an analyzer by name.

Currently only `JapaneseAnalyzer` instances built via
[`JapaneseAnalyzer.fromBytes`](#japaneseanalyzerfrombytesmetadata-dicttrie--mode-reading)
are accepted here. The runtime registry is the only practical way to use
the Japanese analyzer in browser WASM, where the
`{ "language": "japanese", "dict": ... }` preset cannot resolve a
filesystem path.

```javascript
import { JapaneseAnalyzer, Schema } from "laurus-wasm";
import { downloadDictionary, loadDictionaryFiles } from "laurus-wasm/opfs";

await downloadDictionary("./dict/lindera-ipadic.zip", "ipadic");
const f = await loadDictionaryFiles("ipadic");
const ja = JapaneseAnalyzer.fromBytes(
  f.metadata, f.dictTrie, f.dictValsIdx, f.dictVals,
  f.dictWordsIdx, f.dictWords, f.matrixMtx, f.charDef, f.unk, "normal",
);

const schema = new Schema();
schema.addAnalyzer("ja-ipadic", ja);
schema.addTextField("body", undefined, undefined, undefined, undefined, "ja-ipadic");
```

#### `addEmbedder(name, config)`

Register a named embedder. WASM supports three `type` values:

- `"precomputed"` — No embedding is performed; vectors are passed directly via
  `putDocument()` / `searchVector()`.
- `"callback"` — Provide a JavaScript callback `embed: (text) => Promise<number[]>`
  that the engine will invoke during ingestion and `searchVectorText()`. This
  enables in-engine auto-embedding using Transformers.js or any other in-browser
  embedding library.
- `"token_callback"` — Provide a JavaScript callback
  `embed: (text, role) => number[][] | Promise<number[][]>` and a `dimension`
  (positive integer) for a
  [multi-vector field](#addmultivectorfieldname-dimension-distance-embedder-storage-poolfactor)
  (Issue #1351). `role` is `"query"` or `"document"`, because late-interaction
  models encode the two differently. The callback returns one
  `dimension`-long vector per token, either directly or as a Promise. The
  engine calls it with role `"document"` for a text value of the field and with
  role `"query"` for a rescore's `text`. `dimension` is checked against the
  multi-vector field when the index is created or opened: on a mismatch
  `Index.create` / `Index.open` throws
  (`... produces N-dimensional token vectors`). A non-numeric element in the
  returned arrays is an error, not a silent 0.

Both callback types are recorded as `"precomputed"` in the schema TOML
(`toToml()` and the schema persisted by `Index.open`), because a function cannot
be serialized. Register the callbacks again in the schema passed to
`Index.open` whenever a session needs them.

`"token_callback"` takes the place of the native `candle_colbert` embedder,
which WASM does not have (see
[Embedding Strategies](../laurus-wasm.md#embedding-strategies)).

A key the `type` does not take, such as `model` on `"precomputed"` or
`dimension` on `"callback"`, throws an error naming it (Issue #1700), as an
embedder definition does in the other bindings.

```javascript
// Precomputed embedder
schema.addEmbedder("precomputed-embedder", { type: "precomputed" });

// Callback embedder (e.g. backed by Transformers.js)
schema.addEmbedder("callback-embedder", {
  type: "callback",
  embed: async (text) => {
    const output = await pipeline(text, { pooling: "mean", normalize: true });
    return Array.from(output.data);
  },
});

// Token callback embedder for a multi-vector field (e.g. a browser ColBERT model)
schema.addEmbedder("colbert", {
  type: "token_callback",
  embed: async (text, role) => myColbert.encode(text, role), // number[][]
  dimension: 128,
});
schema.addMultiVectorField("body_colbert", 128, "cosine", "colbert");
```

#### `addAnalyzerDefinition(name, definition)`

Register a custom analyzer definition, composed of a required tokenizer
plus optional char/token filter chains. This is a distinct concept from
[`addAnalyzer`](#addanalyzername-analyzer) above: that method registers a
pre-built runtime analyzer object (currently only `JapaneseAnalyzer`),
while this one declares an analyzer from serializable JSON-shaped
components — the same format `laurus-cli create index --schema` and the
other language bindings use.

`definition.tokenizer` is required; `definition.charFilters` and
`definition.tokenFilters` are optional arrays. Each component uses the
same `{ type: "...", ... }` shape as the schema TOML/JSON format (see
below) — keys inside a component stay snake_case, matching that wire
format. Only the two outer wrapper keys (`charFilters`/`tokenFilters`)
follow this binding's own camelCase convention.

A key of `definition` other than these three, and a key a component does
not take (also on one that takes no parameters, such as `words` on
`{ type: "lowercase" }`), throws an error naming it (Issue #1700). A
property set to `undefined` is the same as leaving it out.

A name reserved for a built-in analyzer (`standard`, `keyword`, `english`,
`simple`, `noop`) throws, and so does `Index.create` or a first
`Index.open` with a schema that defines one (e.g. loaded with `fromToml`).
`addAnalyzer` is not affected: a runtime analyzer is resolved before the
built-ins, so registering one under a built-in name does take effect.

```javascript
const schema = new Schema();
schema.addAnalyzerDefinition("ngram3", {
  tokenizer: { type: "ngram", min_gram: 3, max_gram: 3 },
});
schema.addTextField("title", undefined, undefined, undefined, undefined, "ngram3");
```

#### `analyzerNames()`

Returns the names of custom analyzers registered via
`addAnalyzerDefinition` or loaded from TOML.

#### `Schema.fromToml(tomlStr)` *(static)*

Parse a schema from a TOML string, in the same format
`laurus-cli create index --schema` accepts. No file-path variant is
provided: the browser WASM target has no filesystem. A key the format does
not declare throws an error naming it (Issue #1700).

#### `toToml()`

Serialize this schema to a TOML string in the same format `laurus-cli`
accepts.

#### `setDefaultFields(fields)`

Set the default search fields.

#### `setDynamicFieldPolicy(policy)`

Set how the engine treats fields that appear in ingested documents but are
absent from the schema. `policy` is one of `"strict"`, `"dynamic"`
(default), or `"ignore"` (case-insensitive). Throws on an invalid value.

- `"strict"` — Reject the document.
- `"dynamic"` — Infer a type for each undeclared field and add it to the
  schema. **Warning**: integer fields silently truncate incoming float
  values (`3.14` → `3`).
- `"ignore"` — Silently drop the undeclared fields.

See [Schema & Fields](../concepts/schema_and_fields.md#dynamic-schema) for
the full behaviour matrix.

#### `dynamicFieldPolicy()`

Returns the current policy as a lowercase string.

#### `fieldNames()`

Returns an array of defined field names.

#### `toString()`

Returns a string representation of the schema (`"Schema(fields=[...])"`).

### Analyzer components

Used by `addAnalyzerDefinition(name, definition)` and by the
`[analyzers.<name>]` TOML section. `definition.tokenizer` is a single
object; `definition.charFilters`/`definition.tokenFilters` are arrays of
objects, applied in array order.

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

Note that the `"lindera"` tokenizer here is a distinct path from the
Japanese analyzer built via `JapaneseAnalyzer.fromBytes` (above): a
`lindera` tokenizer definition sets `dict` to a *filesystem path*, which
cannot resolve in a browser. It is only useful when `laurus-wasm` runs in
a non-browser WASM host with a real filesystem; browser callers should
continue to use `JapaneseAnalyzer.fromBytes` + `addAnalyzer`.

## SearchResponse

What every search method resolves to (Issue #1472).

```typescript
interface SearchResponse {
  results: SearchResult[]; // The page of results
  totalHits?: {            // With search's trackTotalHits, the total hit count
    value: number;           // The number of matching documents counted
    relation: "eq" | "gte";  // "eq" when value is exact, "gte" when it is a lower bound
  };
}
```

`totalHits` is absent unless asked for, as the HTTP gateway leaves out `"total_hits"`. The relation is written as the HTTP gateway, MCP and the CLI write it. See [Total hits](#total-hits).

## SearchResult

One result of a search, an element of `SearchResponse.results`.

```typescript
interface SearchResult {
  id: string;
  score: number;
  document: object | null;
  highlights: Record<string, string[]>;
  groupKey: string | number | boolean | null;
  innerHits: SearchResult[];
  distance: number | null;
}
```

`highlights` maps each field named in the request's `highlight.fields` to its highlighted fragments (best first); a field that did not highlight is absent from the object, and `highlights` is `{}` when `highlight` was not requested. See [Highlighting](#highlighting).

With `groupBy`, `groupKey` is the value the result's group shares (a DateTime value as an RFC 3339 string; `null` for a hit without a value) and `innerHits` holds the group's next best hits in ranking order, each with the same `groupKey` and no inner hits of its own. An ungrouped search returns `groupKey: null` and an empty `innerHits`. See [Result grouping](#result-grouping).

With `distance`, or a `sortBy` with a `center`, `distance` is how far the closest point of the document is from the center, in meters, in the inner hits of a group too. It is `null` for a document without a point, and when neither was given. See [Sorting and distances](#sorting-and-distances).

## Analysis

### JapaneseAnalyzer

Japanese morphological analyzer constructed from raw Lindera dictionary
bytes. Browser WASM has no real filesystem, so the standard
`{ "language": "japanese", "dict": "/path/to/ipadic" }` preset cannot
be used. Instead, fetch a Lindera dictionary archive (typically
`lindera-ipadic-X.Y.Z.zip`), store it in OPFS via the
[OPFS helpers](#opfs-helpers), and pass the nine component byte
arrays to `JapaneseAnalyzer.fromBytes`. The archive has to be of the
Lindera version laurus is built with (7.1.0): one of another dictionary
format, such as an archive of Lindera 6.x, is refused with a message
telling to rebuild or download a matching dictionary (Issue #1795).

#### `JapaneseAnalyzer.fromBytes(metadata, dictTrie, ..., mode?, reading?)`

Static factory that builds an analyzer from raw IPADIC bytes.

Arguments (all `Uint8Array` except `mode` and `reading`):

| Argument | Source file |
| ---- | ---- |
| `metadata` | `metadata.json` |
| `dictTrie` | `dict.trie` (prefix trie) |
| `dictValsIdx` | `dict.valsidx` |
| `dictVals` | `dict.vals` |
| `dictWordsIdx` | `dict.wordsidx` |
| `dictWords` | `dict.words` |
| `matrixMtx` | `matrix.mtx` |
| `charDef` | `char_def.bin` |
| `unk` | `unk.bin` |
| `mode` | `"normal"` (default) or `"decompose"` |
| `reading` | The dictionary field each token's reading comes from (Issue #2019): `"reading"` for IPADIC, `"phonological_surface_form"` for UniDic. Omitted, the tokens get no readings. Needed for a field with `readings` |

Throws if any component fails to deserialize, the mode string is
invalid, or the dictionary has no field named `reading`.

```javascript
import { JapaneseAnalyzer } from "laurus-wasm";
import { loadDictionaryFiles } from "laurus-wasm/opfs";

const f = await loadDictionaryFiles("ipadic");
const ja = JapaneseAnalyzer.fromBytes(
  f.metadata, f.dictTrie, f.dictValsIdx, f.dictVals,
  f.dictWordsIdx, f.dictWords, f.matrixMtx, f.charDef, f.unk,
  "normal",
);
```

The pipeline is `NFKC normalization → Japanese iteration mark
normalization → Lindera morphological tokenization → lowercase →
Japanese stop word filter` — identical to the `japanese` preset on the
native side.

### OPFS Helpers

The `laurus-wasm/opfs` subpath bundles helpers for downloading,
storing, and loading Lindera dictionaries from the browser's Origin
Private File System. Used together with `JapaneseAnalyzer.fromBytes`.

```javascript
import {
  downloadDictionary,
  getDictionaryVersion,
  loadDictionaryFiles,
  hasDictionary,
  listDictionaries,
  removeDictionary,
} from "laurus-wasm/opfs";
```

| Function | Description |
| ---- | ---- |
| `downloadDictionary(url, name, options?)` | Fetch a `.zip`, decompress with the Web `DecompressionStream` API, and store the nine Lindera files under `laurus/dictionaries/<name>/` in OPFS. `options.onProgress({ phase, loaded?, total? })` reports progress. `options.version` stores a version stamp next to the files (see below). |
| `getDictionaryVersion(name)` | Return the version stamp stored by `downloadDictionary`, or `null` if the dictionary or its stamp does not exist. |
| `loadDictionaryFiles(name)` | Read the nine files back as a `{ metadata, dictTrie, dictValsIdx, dictVals, dictWordsIdx, dictWords, matrixMtx, charDef, unk }` object suitable for `JapaneseAnalyzer.fromBytes`. |
| `hasDictionary(name)` | `true` if the dictionary directory exists in OPFS. |
| `listDictionaries()` | Return an array of stored dictionary names. |
| `removeDictionary(name)` | Delete the dictionary directory. |

The binary dictionary format is tied to the Lindera (and daachorse)
version compiled into the WASM binary, so a dictionary cached in OPFS
becomes unreadable after your app updates its Lindera version
(deserialization fails with an `InvalidAutomatonError`). Pass the
Lindera version your zip was built for as `options.version` when
downloading, then compare `getDictionaryVersion(name)` against the
version your current build expects on startup and re-download on
mismatch. A `null` stamp should be treated as a mismatch.

Browser CORS prevents fetching directly from GitHub Releases, so host
the zip on the same origin as your app (the Laurus demo bundles
`./dict/lindera-ipadic.zip` alongside the WASM at deploy time).

### WhitespaceTokenizer

```javascript
const tokenizer = new WhitespaceTokenizer();
const tokens = tokenizer.tokenize("hello world");
// [{ text: "hello", position: 0, ... }, { text: "world", position: 1, ... }]
// Each token: { text, position, startOffset, endOffset, boost, stopped,
//               positionIncrement, positionLength, tokenType }
```

`startOffset` and `endOffset` are UTF-8 byte offsets into the original text. For non-ASCII text they are not JavaScript string (UTF-16) indices; slice the encoded text instead: `new TextDecoder().decode(new TextEncoder().encode(text).slice(tok.startOffset, tok.endOffset))`.

`tokenType` is one of `"alphanum"`, `"num"`, `"cjk"`, `"katakana"`, `"hiragana"`, `"hangul"`, `"punctuation"`, `"whitespace"`, `"synonym"`, `"email"`, `"url"` and `"other"`.

### SynonymDictionary

```javascript
const dict = new SynonymDictionary();
dict.addSynonymGroup(["ml", "machine learning"]);
```

### SynonymGraphFilter

```javascript
new SynonymGraphFilter(dictionary, keepOriginal = true, boost = 1.0)
```

- `dictionary` (`SynonymDictionary`) — Source synonym groups.
- `keepOriginal` (boolean, default `true`) — Keep the original token alongside
  the inserted synonyms.
- `boost` (number, default `1.0`, no weighting) — The weight of each synonym,
  on its first word's token; the other words of a multi-word synonym keep `1`.

```javascript
const filter = new SynonymGraphFilter(dict, true, 0.8);
const expanded = filter.apply(tokens);
```

`apply` keeps each token's offsets and type, and gives each synonym it inserts the type `"synonym"` and the offsets of the words it replaces. It throws on an unknown `tokenType`. A token built by hand may leave `tokenType` out; a multi-word synonym then matches only if the words' offsets touch, so set `tokenType: "alphanum"` on words separated by spaces.

The positions and offsets of a token passed to `apply` are [integer arguments](#integer-arguments), and the error names the token, such as `SynonymGraphFilter.apply: tokens[1].position must be an integer from 0 to 4294967295, got -1`.
