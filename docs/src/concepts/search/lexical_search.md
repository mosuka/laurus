# Lexical Search

Lexical search finds documents by matching keywords against an inverted index. Laurus provides a rich set of query types that cover exact matching, phrase matching, fuzzy matching, and more.

## Basic Usage

```rust
use laurus::SearchRequestBuilder;
use laurus::lexical::TermQuery;
use laurus::lexical::search::searcher::LexicalSearchQuery;

let request = SearchRequestBuilder::new()
    .lexical_query(
        LexicalSearchQuery::Obj(
            Box::new(TermQuery::new("body", "rust"))
        )
    )
    .limit(10)
    .build();

let results = engine.search(request).await?.results;
```

## Query Types

### TermQuery

Matches documents containing an exact term in a specific field.

```rust
use laurus::lexical::TermQuery;

// Find documents where "body" contains the term "rust"
let query = TermQuery::new("body", "rust");
```

> **Note:** Terms are matched after analysis. If the field uses `StandardAnalyzer`, both the indexed text and the query term are lowercased, so `TermQuery::new("body", "rust")` will match "Rust" in the original text.

### PhraseQuery

Matches documents containing an exact sequence of terms.

```rust
use laurus::lexical::query::phrase::PhraseQuery;

// Find documents containing the exact phrase "machine learning"
let query = PhraseQuery::new("body", vec!["machine".to_string(), "learning".to_string()]);

// Or use the convenience method from a phrase string:
let query = PhraseQuery::from_phrase("body", "machine learning");
```

Phrase queries require term positions to be stored (the default for `TextOption`). On a multi-valued text field (`multi_valued = true`) the elements share one position sequence separated by the field's `position_increment_gap` (default 100), so a phrase never spans two elements unless its slop reaches that gap — see [Schema and Fields](../schema_and_fields.md#multi-valued-fields).

A phrase query first finds the documents that hold a term (or one of its alternatives, such as a stacked synonym) at every one of its positions, led by the position whose terms have the fewest postings, and compares positions only in those documents (Issue #579). Inside a Boolean query it reads the positions only of the documents where every clause agrees, but for the exceptions under [Two-phase matching](#two-phase-matching).

### BooleanQuery

Combines multiple queries with boolean logic.

```rust
use laurus::lexical::query::boolean::{BooleanQuery, BooleanQueryBuilder, Occur};

let query = BooleanQueryBuilder::new()
    .must(Box::new(TermQuery::new("body", "rust")))       // AND
    .must(Box::new(TermQuery::new("body", "programming"))) // AND
    .must_not(Box::new(TermQuery::new("body", "python")))  // NOT
    .build();
```

| Occur | Meaning | DSL Equivalent |
| :--- | :--- | :--- |
| `Must` | Document MUST match | `+term` or `AND` |
| `Should` | Document SHOULD match (boosts score) | `term` or `OR` |
| `MustNot` | Document MUST NOT match | `-term` or `NOT term` |
| `Filter` | MUST match, but does not affect score | `+term^=0` (see [ConstantScoreQuery](#constantscorequery)) |

`minimum_should_match` (`BooleanQuery::with_minimum_should_match`, `BooleanQueryBuilder::minimum_should_match`) is the number of `Should` clauses a document must match, as Lucene's `minimumNumberShouldMatch` (Issue #2035). A value above the number of `Should` clauses matches nothing, a value of 1 with no `Should` clause too, and a value equal to it requires every `Should` clause. The default, 0, makes the `Should` clauses optional next to a `Must` or `Filter` clause, and requires one of them without one, as 1 does. The value decides which documents match, not how they score: a match scores as it does under a value of 0. The query DSL does not set it.

A `BooleanQuery` without a `Must` or `Should` clause — filters alone, negations alone, or both — gives every match the score 0, whatever its boost, as Lucene and Elasticsearch score filters and Elasticsearch a negation alone. Inside another query it adds nothing, and with a `min_score` above 0 it finds nothing. Until Issue #1744 it scored each match as a term that one document has once, except for filters alone in a parallel search, which scored 0.

`Engine::search` refuses a query of more than 1024 leaf clauses, with its filter's, or of Boolean queries nested more than 30 levels deep, before anything is searched, as Lucene's `IndexSearcher.maxClauseCount` and Elasticsearch's `indices.query.bool.max_nested_depth` do (Issue #1965). Both are the defaults of the engine's [`QueryLimits`](../../laurus/engine.md#query-limits).

#### Two-phase matching

A clause whose matches cost more to confirm than to find, such as a phrase, is matched in two phases inside a Boolean query, as Lucene's `TwoPhaseIterator` does (Issue #579):

- **The approximation** is the cheap part: for a phrase, the documents that hold a term of each of its positions.
- **The check** is the costly part: the phrase's positions in one of those documents.

A conjunction (the `Must` and `Filter` clauses, and the `Should` clauses under `minimum_should_match`, which it counts), an exclusion (the `MustNot` clauses) and the Boolean's scorer move such a clause by its approximation. They check it only on a document where every clause's approximation agrees, and a conjunction checks its two-phase clauses cheapest first. A phrase `AND` a term thus reads the positions of the documents that hold the term and all of the phrase's terms, and of no others, but for these exceptions:

- A `parallel` search of a Boolean query searches each clause on its own, so a phrase there reads all its candidates.
- A cacheable `Filter` clause that is not in the [filter result cache](#filter-result-cache) yet is read in full.
- A Boolean query that counts its `Should` clauses (a `minimum_should_match` of 1 or more next to a `Must` or `Filter` clause, or of 2 or more without one) and does not run on block-max MaxScore, below, scores with a matcher of its own for each clause, so the positions of a document that matches are read twice: once to find it and once to score it. Any other Boolean query, nested ones included, scores a document from the matchers that found it, and reads them once (Issue #2121), as Lucene's `ConjunctionScorer` and `DisjunctionSumScorer` do.

- A conjunction leads with a clause that is not two-phase, when it has one.
- A disjunction, a conjunction or an exclusion nested in a Boolean query is two-phase when one of its clauses is.
- A graph phrase (a quoted value through a multi-word synonym) is two-phase too (Issue #1936). Its approximation is the documents that hold, for every boundary between two neighboring nodes of its graph, a term of an arc spanning it, among the arcs on a path whose terms are all in the index; on such a document, a walk over the arcs that looks only at which terms it holds keeps out a document where no path has all its terms, and only then are positions read, each term's once.
- A span query is two-phase too (Issue #1936). A span needs a span of every clause of a near query and of both sides of a containing or a within query, so its approximation is the documents that hold every term of the span query; only on such a document are positions read, each term's once, to make the spans. A span query implemented outside laurus (a `SpanQuery` that gives no `span_plan`), or one holding such a query, still finds all its matches when its matcher is made.
- Geo queries find all their matches when their matcher is made, so they are not two-phase, but for a `GeoDistanceQuery`, `GeoBoundingBoxQuery`, `GeoPolygonQuery`, `GeoPolylineQuery` or one of their `Geo3d` counterparts (`Geo3dDistanceQuery`, `Geo3dBoundingBoxQuery`, `Geo3dPolygonQuery`, `Geo3dPolylineQuery`) that is a `Must`, `Should` or uncached `Filter` clause of a Boolean query with a `Must` or `Filter` clause, or a `MustNot` clause, or such a query in a `ConstantScoreQuery` (Issue #1951). When another clause leads with few enough documents against the points its walk of the BKD tree would match (for a `MustNot` clause, the clauses it excludes from), it checks that clause's documents one at a time from DocValues instead, and is two-phase then; see [GeoDistanceQuery / GeoBoundingBoxQuery](#geodistancequery--geoboundingboxquery).

A top-k search, not `parallel`, of a Boolean query of two or more `Should` clauses alone, with any `minimum_should_match`, each a term, a synonym, a phrase, a graph phrase, or a `WildcardQuery`, `PrefixQuery`, `RegexpQuery` or `FuzzyQuery` under `RewriteMethod::ConstantScore` (the default of the first three), runs on block-max MaxScore instead of the Boolean's scorer (Issue #2024, Issue #2042), as Lucene runs such a query on its `MaxScoreBulkScorer`, or, with a `minimum_should_match` above 1, on its `WANDScorer`. It walks the documents in windows that end at a block boundary of a clause, and in each window ranks the clauses by their score bound there against the number of documents they hold. Once the top k is full, the first clauses in that order whose bounds add up to no more than the k-th score are non-essential: a document only they hold cannot reach the top k, so it is skipped, and they are read only on the documents the other clauses hold, one clause at a time, until the bounds of those left cannot lift the document into the top k. Until the top k is full, and while every match is counted for an exact total, every clause is read. Each document is scored as the Boolean's scorer scores it, adding its clauses' scores in their order and multiplying the sum by the query's boost, so the hits and their scores are those of a search that scores every match, to the bit. A phrase clause moves from match to match, checking positions as it goes. A phrase's bound is BM25's, `boost × (the sum of its positions' IDFs) × (k1 + 1)`, the same in every block (Issue #1936). A graph phrase's is the same, with the largest sum of IDFs along a path, and its boost times the largest product of the boosts along a path. A clause under `RewriteMethod::ConstantScore` scores every match its boost, which is its bound in every window (Issue #2042); its documents, those of every matching term, are gathered before the search walks them. The search ends once the bounds of all the clauses, added up as a score is, are no more than the k-th score, so one whose clauses each score a constant ends once the top k hold documents that match them all (Issue #2131).

With a `minimum_should_match` m above 1 (Issue #2036), a document must match m of the `Should` clauses, so any m − 1 clauses may be non-essential too, whatever their bounds: a document that only they hold cannot match enough, as Lucene's `WANDScorer` keeps clauses in its tail. Until the top k is full, and while every match is counted for an exact total, the m − 1 clauses that hold the most documents are non-essential, and only the documents of the others are candidates. Each candidate counts the clauses it matches: it is dropped once the non-essential clauses still to read cannot bring it to m, and collected only if it matches m clauses. A clause counts whatever its score, even 0. In a segment where fewer than m clauses match anything, no document matches. The hits and their scores are again those of the Boolean's scorer, to the bit, and a `minimum_should_match` of 0 or 1 runs as the query does without one.

A top-k search, not `parallel`, of a Boolean query of one `Must` clause with one or more `Should` clauses, with no `minimum_should_match`, each of a kind above, runs on block-max MaxScore too (Issue #2034), as Lucene runs such a query on its `ReqOptSumScorer`. The `Must` clause leads: only its documents are candidates, with or without a full top k. The `Should` clauses are non-essential once the top k is full, as above, and the best of them are required while a candidate without them cannot reach the top k. A window starts no earlier than the document the `Must` clause is on, and is skipped when the bounds of all the clauses there cannot lift a document into the top k. The hits and their scores are again those of the Boolean's scorer, to the bit.

Each of these queries runs on block-max MaxScore with `MustNot` clauses too, of any kind, and so does a single term with them, as in `rust -java` (Issue #2127). The `MustNot` clauses take no part in the windows. They are checked last, on a document that would otherwise be collected, so a document that is skipped, or that scores too low for the top k, is not checked. A document that one of them matches is not collected, so it does not raise the k-th score. Once more than half of the documents checked were excluded, as by a clause that matches most of the index, they are checked before the non-essential clauses are read, which are then read on the documents left only. Lucene's `ReqExclBulkScorer` reads the excluded documents of each window into a bit set instead. The hits, their scores and an exact total are again those of the Boolean's scorer.

A disjunction beside one `Filter` clause, as in `+(rust go) #filter`, runs on block-max MaxScore too, once the filter's documents are in the [filter result cache](#filter-result-cache) (Issue #2131). `Engine::search` makes this shape of a disjunction with a filter query. The disjunction is two or more `Should` clauses alone, each of a kind above, of which a document must match one. It may have `MustNot` clauses, and so may the Boolean query around it. Without the filter, as in `+(rust go) -java`, the nested query runs as `rust go -java` does, with any `minimum_should_match`. Written as one Boolean query, `Should` clauses beside a filter need a `minimum_should_match` of 1, since they are optional without one.

Each segment searches in one of two ways, by the number of its documents that the filter leaves:

- **In windows**, as above, when the filter leaves many. A window starts no earlier than the next document of the filter, and a document that would be collected is checked against the filter as against a `MustNot` clause: last, or first once more than half of those checked were left out.
- **By the filter's documents**, when it leaves few. The search goes from one document of the filter to the next and scores the clauses there, until the clauses' bounds over the documents left cannot lift one into the top k.

Of a segment's `n` documents, few are at most `n / 2`, and at most `8 × √(n × max(k, t / 8))`, where `k` is the number of hits asked for and `t` the number of matches that `track_total_hits` counts. For the top 10 of a segment of 1,000,000 documents, with no matches to count, that is 25,298. The windows read about `n × k / left` documents to find the top k among those left, so the two ways are even where the square of the documents left is a multiple of `n × k`. While every match is counted for an exact total, no window is skipped, and only the half counts.

A disjunction with a phrase or a graph phrase runs in windows where the filter leaves more than half of the documents, both of the index and of the segment, and on the Boolean's own matcher elsewhere. That matcher checks a phrase's positions only in the documents that the filter leaves, where the windows check them in the others too.

The first search with a filter runs on the Boolean's own matcher, which puts the filter's documents in the cache. So does every search with a filter that is not cached.

These run on the Boolean's own matcher and scorer:

- a query of two or more `Must` clauses, with or without `Should` clauses
- a `Must` clause with `Should` clauses under a `minimum_should_match`
- a query with a `Filter` clause that is not in the filter result cache, or with more than one `Filter` clause
- a `Must` clause, a `minimum_should_match` above 1, or `Should` clauses that need not match, beside a `Filter` clause
- a phrase or a graph phrase beside a `Filter` clause that leaves at most half of the documents, of the index or of the segment
- a Boolean query with a boost whose only `Must` clause is a Boolean query with another boost
- a single clause that is not a term, such as a phrase or a prefix, with `MustNot` clauses

The matcher finds each document that the clauses match together, and only then scores the clauses there. Once the top k is full, the search skips the blocks whose clauses' bounds add up to no more than the k-th score.

### ConstantScoreQuery

Matches what the query it wraps matches, and scores each match its boost, `1.0` by default, whatever the relevance, as Lucene's `ConstantScoreQuery` and Elasticsearch's `constant_score` do (Issue #580). In the DSL, `^=` after a clause wraps it: `title:rust^=2` (see [Constant Score](../query_dsl.md#constant-score)).

```rust
use laurus::lexical::query::ConstantScoreQuery;

// Every document with "rust" in its body scores 2, however often it says it
let query = ConstantScoreQuery::new(Box::new(TermQuery::new("body", "rust"))).with_boost(2.0);
```

- **Against a `Filter` clause:** both match without scoring the query they hold, but a `ConstantScoreQuery` scores its boost, where a `Filter` clause adds 0. A `Must` clause of a `ConstantScoreQuery` of boost 0 is searched as a `Filter` clause of the query it wraps, since both are required and add nothing to the score; that is `+clause^=0` in the DSL.
- **The wrapped query is not rewritten,** as a `Filter` clause's is not: a `FuzzyQuery` inside matches every term within its distance, not only the closest terms a scored one keeps (see [FuzzyQuery](#fuzzyquery)).
- **Boosts:** a boost set on the wrapped query has no effect on the score. A field boost passes to the wrapped query, so it leaves the constant as it is. Both boosts must be finite and at least `0`.
- **Highlighting** marks the terms of the wrapped query.
- **The filter cache:** in a `Filter` clause, a `ConstantScoreQuery` is read from the [filter cache](#filter-result-cache) under the key of the query it wraps. Elsewhere it is matched by the query it wraps, without the cache: a search for the top hits can stop early, where the cache would first gather every match of the index.

### FuzzyQuery

Matches terms within a specified edit distance (Levenshtein distance).

```rust
use laurus::lexical::query::fuzzy::FuzzyQuery;

// Find documents matching "programing" within edit distance 2
// This will match "programming", "programing", etc.
let query = FuzzyQuery::new("body", "programing");  // default max_edits = 2
```

The closest terms are scored, 50 by default, as in Lucene. A term counts as close by `1 - distance / length of the shorter term`, in characters and at least `0`: `1` for the exact term, which is never dropped. Among equally close terms the most frequent come first. That value is also the factor of the term's score, and every term is scored with the document frequency of the most frequent of them, so how rare a term is plays no part in its score.

The terms within the distance are found with a Levenshtein automaton built from the query term on first use and kept with the query, as Lucene's `FuzzyTermsEnum` finds them: up to 2 edits, it checks a term of the field that has the fixed prefix by reading its characters once, without a dynamic program per term. Once the automaton rejects every term that starts with some prefix of a term, the terms after it with that prefix are passed over without being rebuilt or checked, as Lucene's `IntersectTermsEnum` leaves a subtree of its terms dictionary: within a block of the dictionary, such a term is told by its front-coded length alone, and a block's first term, coded whole, by its first bytes. More than 2 edits is refused with `InvalidArgument`, as Lucene refuses it (Issue #1965). For a query term of more than 128 characters after the fixed prefix, whose automaton would take longer to build than the terms take to check, a dynamic program checks each term. Either way, the terms and their distances are the same.

`max_expansions` sets the number of terms, at least 1, and `with_rewrite_method` the scoring; they are one setting, of which the later call wins:

| `RewriteMethod` | Score | Hits of a search for the query |
| :--- | :--- | :--- |
| `TopTermsBlended { max_expansions }` (default, with 50) | BM25 of the closest terms, with the factor, as if each were as frequent as the most frequent of them | The documents that have one of these terms |
| `TopTermsScoring { max_expansions }` | BM25 of the closest terms, with the factor | The documents that have one of these terms |
| `ConstantScore` | The boost | Every match |
| `BooleanQuery` | BM25 of every matching term, with the factor | Every match; see the cost [below](#matches-and-scores-of-wildcard-prefix-and-regexp-queries) |

A filter and a `MustNot` clause use the matches without their scores, so they cover every matching term with each method.

Until Issue #1740 every matching term was scored, whatever `max_expansions` and `with_rewrite_method` said, without a factor.

### WildcardQuery

Matches terms using wildcard patterns.

```rust
use laurus::lexical::query::wildcard::WildcardQuery;

// '?' matches exactly one character, '*' matches zero or more
let query = WildcardQuery::new("filename", "*.pdf")?;
let query = WildcardQuery::new("body", "pro*")?;
let query = WildcardQuery::new("body", "col?r")?;  // matches "color", not "colour"
let query = WildcardQuery::new("body", r"why\?")?;  // matches "why?"
```

A pattern reads as in Lucene's `WildcardQuery`. `*` and `?` match any characters, line breaks included. A backslash takes the next character literally, whatever it is (`\*`, `\?` and `\\` match `*`, `?` and `\`, and `\d` matches `d`), and at the end of a pattern is a backslash itself. Every other character matches itself, `.` and `+` too, so no pattern is an error, short of one too long for the regexp engine (100,000 `?`, for example). Until Issue #1745 the backslash went to the regexp with the next character: `te\dt` matched `te1t`, and `a\pb` was an error.

### PrefixQuery

Matches documents containing terms that start with a specific prefix.

```rust
use laurus::lexical::query::prefix::PrefixQuery;

// Find documents where "body" contains terms starting with "pro"
// This matches "programming", "program", "production", etc.
let query = PrefixQuery::new("body", "pro");
```

### RegexpQuery

Matches documents containing terms that match a regular expression pattern.

```rust
use laurus::lexical::query::regexp::RegexpQuery;

// Find documents where "body" contains terms matching the regex
let query = RegexpQuery::new("body", "^pro.*ing$")?;

// Match version-like patterns
let query = RegexpQuery::new("version", r"^v\d+\.\d+")?;
```

> **Note:** `RegexpQuery::new()` returns `Result` because the regex pattern is validated at construction time. Invalid patterns will produce an error.

#### Matches and scores of wildcard, prefix and regexp queries

A `WildcardQuery`, `PrefixQuery` or `RegexpQuery` matches every document that has a matching term, however many terms match. Until Issue #1740 it found only the documents of 50 of the terms, the least frequent ones, and as a `MustNot` clause excluded only those.

They are **constant-scored**, as in Lucene: every match receives the query's boost (`1.0` by default), since how frequent a term is says little about how well it fits a pattern. `with_rewrite_method` selects another scoring:

| `RewriteMethod` | Score | Hits of a search for the query |
| :--- | :--- | :--- |
| `ConstantScore` (default) | The boost | Every match |
| `TopTermsScoring { max_expansions }` | BM25 of the `max_expansions` most frequent matching terms | The documents that have one of these terms |
| `TopTermsBlended { max_expansions }` | The same, as if each were as frequent as the most frequent of them | The documents that have one of these terms |
| `BooleanQuery` | BM25 of every matching term | Every match; the cost grows faster than the number of terms, to minutes for 10,000 terms in a large segment |

A filter and a `MustNot` clause use the matches without their scores, so they cover every matching term with each method.

The cost of a search grows with the number of terms that match and of the documents that have them. A wildcard that starts with `?` or `*`, and a regexp with no literal text after a leading `^`, are compared with every term of the field.

With the default `ConstantScore`, the documents of every matching term are gathered before the search collects a hit. Once they reach 1/128 of a segment's document IDs, as in Lucene's `DocIdSetBuilder`, the segment holds them in a plain bitset over its ID range, one bit per ID, and the search walks its bits, without sorting or copying them (Issue #2041). A top-k search that counts no exact total keeps the posting lists of up to 16 matching terms with more than 512 documents in a segment, those with the most, unread, as Lucene's blended rewrite does, and walks them beside the documents of the other terms: it reads them only until its k-th score reaches the query's constant score. A search whose k-th score stays below it, such as an OR of the query and a rare term, would walk them far: once the lists' moves have cost about what gathering them would have, it gathers what remains of them, which keeps such a search within a small multiple of the cost of gathering them before it. A search that counts an exact total gathers every term's documents, as walking them in one set costs less (Issue #2045).

### NumericRangeQuery

Matches documents with numeric field values within a range.

```rust
use laurus::lexical::NumericRangeQuery;
use laurus::lexical::core::field::NumericType;

// Find documents where "price" is between 10.0 and 100.0 (inclusive)
let query = NumericRangeQuery::new(
    "price",
    NumericType::Float,
    Some(10.0),   // min
    Some(100.0),  // max
    true,         // include min
    true,         // include max
);

// Open-ended range: price >= 50
let query = NumericRangeQuery::new(
    "price",
    NumericType::Float,
    Some(50.0),
    None,     // no upper bound
    true,
    false,
);
```

Numeric range queries are **constant-scored**: every matching document
receives the same score (the query's boost, `1.0` by default, finite and
at least `0`), following Lucene's `PointRangeQuery` semantics. Matching
uses the field's BKD tree
when the segment has one; segments without a BKD tree for the field
(for example, segments none of whose documents carry the field, or a
field configured `indexed = false, stored = true`) fall back to scanning
only the stored documents actually present in that segment. The scan
compares the values as numbers, as the BKD tree does: negative values and
bounds match, `-0.0` equals `0.0`, and a `NaN` value matches no range.

A bound compares as an `f64` too: `f64::NEG_INFINITY` as the lower bound or
`f64::INFINITY` as the upper bound finds what `None` finds. A `NaN` bound
would match nothing, so a search with one, as the query, a filter or a
clause of another query, fails with `InvalidArgument`. For
`NumericType::Integer` a bound is truncated to an `i64`, an infinity to
`i64::MIN` or `i64::MAX`.

### DateTimeRangeQuery

Matches documents whose `DateTime` field value falls within a range.

```rust
use chrono::{TimeZone, Utc};
use laurus::lexical::DateTimeRangeQuery;

// Find documents where "created_at" is within 2024 (both bounds inclusive)
let query = DateTimeRangeQuery::between(
    "created_at",
    Utc.with_ymd_and_hms(2024, 1, 1, 0, 0, 0).unwrap(),
    Utc.with_ymd_and_hms(2024, 12, 31, 23, 59, 59).unwrap(),
);

// Open-ended range: created_at > 2024-06-15T12:00:00Z (exclusive)
let query = DateTimeRangeQuery::after(
    "created_at",
    Utc.with_ymd_and_hms(2024, 6, 15, 12, 0, 0).unwrap(),
);

// From textual bounds, using the same literal grammar as the query DSL
let query = DateTimeRangeQuery::from_literals(
    "created_at",
    Some("2024-01-01"),            // min (date only = midnight UTC)
    Some("2024-12-31T23:59:59Z"),  // max
    true,                          // include min
    true,                          // include max
)?;
```

`new(field, lower, upper, lower_inclusive, upper_inclusive)` takes
`Option<DateTime<Utc>>` bounds; `on_or_after`, `before` and `on_or_before`
complete the one-sided helpers, and `.with_boost()` sets the constant score
(finite and at least `0`).
The query is evaluated against the field's one-dimensional BKD point
(seconds with a microsecond fraction, so sub-second bounds compare exactly)
with the same constant scoring and stored-document fallback as
`NumericRangeQuery`. `from_literals` accepts RFC 3339, naive
`YYYY-MM-DDTHH:MM:SS[.fff]` (UTC) and `YYYY-MM-DD` (midnight UTC) — the
query the DSL builds for `created_at:[2024-01-01 TO 2024-12-31]` (see
[Query DSL](../query_dsl.md#range-query)). A `NumericRangeQuery` over a
`DateTime` field with epoch-second bounds keeps working.

### GeoDistanceQuery / GeoBoundingBoxQuery

Match documents by 2D geographic location (WGS84 latitude / longitude).

```rust
use laurus::lexical::query::geo::{GeoBoundingBoxQuery, GeoDistanceQuery};

// Find documents within 10 km (= 10 000 m) of Tokyo Station (35.6812, 139.7671)
let query = GeoDistanceQuery::within_radius("location", 35.6812, 139.7671, 10_000.0)?; // distance in metres

// Find documents within a bounding box (min_lat, min_lon, max_lat, max_lon)
let query = GeoBoundingBoxQuery::within_bounding_box(
    "location",
    35.0, 139.0,  // min (lat, lon)
    36.0, 140.0,  // max (lat, lon)
)?;
```

Both queries score by distance (closer documents rank higher: linear decay
from the circle's centre, or from the box's centre). Matching uses the
field's BKD tree when the segment has one, reading the coordinates
directly from the tree — so an index-only field
(`indexed = true, stored = false`) works without stored documents.
Segments without a BKD tree for the field (for example, segments none of
whose documents carry the field, or a field configured
`indexed = false, stored = true`) fall back to scanning only the stored
documents actually present in that segment.

In a Boolean query with a `Must` or `Filter` clause, a clause of
`GeoDistanceQuery`, `GeoBoundingBoxQuery`, `GeoPolygonQuery`,
`GeoPolylineQuery` or one of their `Geo3d` counterparts compares the
documents of its lead, the cheapest of the
other required clauses, with an estimate of the points its walk of the BKD
tree would match: those of the cells the walk takes whole and half of those
of the leaves it crosses, read from the tree's internal nodes without its
leaves (Issue #1951). A geo clause that checks from DocValues leads no other
clause, so geo clauses decide in the order of their estimates. When the
lead has fewer documents than
the estimate times the shape's documents per point, the geo clause does not
walk the tree: it checks only the lead's documents, reading each one's
points from the field's DocValues and testing them as its walk does, as
Lucene's `IndexOrDocValuesQuery` does. The documents per point are 1 for a
circle, a `Geo` box, a sphere and a `Geo3d` polyline, whose walks score
every point by its distance, 1/4 for a polygon and a `Geo3d` box, whose
walks take the cells inside them whole without testing their points, and 2
for a `Geo` polyline, whose walk takes no cell whole and tests every point
of the leaves it crosses at a higher cost than the others. Otherwise,
and when no other required clause leads it, it walks the tree. Either way
it matches the same documents with the same scores. The check needs the field's DocValues, which
a `Geo` or `Geo3d` field writes when it is stored and has `doc_values`
(both the default), holding the same points as the tree in every segment; a segment
whose column lacks some, as after the field's `stored` was changed and
segments were merged, keeps the walk. The first query that takes the check
reads, as its matcher is made, the whole column of every segment with a
tree of the field, which the segment then keeps as a compact column of the
points' coordinates and a doc-id index, without the `doc_id -> value` map
that sorting reads (Issue #1954): 16 bytes per 2-D point and 24 per 3-D
point, plus 4 bytes per id from the first to the last document holding the
field, or a hash index of 20 to 40 bytes per such document when they hold
fewer than an eighth of those ids (19 MiB for a segment of 1,000,000 2-D
points with consecutive ids, against 114 MiB for the map). A `MustNot`
geo clause is led by the clauses it excludes from, as it is asked only about
their documents: the rarest of the required clauses (or the `Should`
clauses under `minimum_should_match`, if rarer), the `Should` clauses
when there is no required clause, or every live
document when there is no clause either. A geo query in a
`ConstantScoreQuery` checks as the query it wraps, and its matches score the
`ConstantScoreQuery`'s boost either way. A cacheable `Filter` clause, which
the [filter result cache](#filter-result-cache) serves (a walk fills it on
first use), and the clauses of a `parallel` search keep the walk.

`GeoDistanceQuery` is exact on the sphere: the circle is bounded by the
lat/lon extent of its spherical cap before the haversine test, so a circle
that crosses the antimeridian (±180° longitude), contains a pole, or is
large at high latitude still matches every document within the radius.
`GeoBoundingBoxQuery` is a rectangle of latitudes and longitudes, edges
included. With `min_lon > max_lon` the box crosses the antimeridian (±180°
longitude), as in GeoJSON (RFC 7946): `within_bounding_box("location", -20.0,
175.0, -15.0, -175.0)` covers 175° east to 175° west. An edge on exactly ±180°
also matches points stored with the other sign, which is the same meridian,
and a box with zero width or height matches the points on its line or point.
`min_lat > max_lat` is an error.

### GeoPolygonQuery

Match documents with a point of a `Geo` field inside a polygon, which may
have holes (Issue #1596).

```rust
use laurus::lexical::query::geo::{GeoPolygon, GeoPolygonQuery};

// A square with a square hole: the exterior ring first, then the holes,
// each a list of (lat, lon), closed or not
let query = GeoPolygonQuery::within_polygon(
    "location",
    &[(35.0, 139.0), (35.0, 140.0), (36.0, 140.0), (36.0, 139.0)],
    &[&[(35.4, 139.4), (35.4, 139.6), (35.6, 139.6), (35.6, 139.4)]],
)?;

// Or from a GeoPolygon of GeoPoints
let polygon = GeoPolygon::new(exterior, holes)?;
let query = GeoPolygonQuery::new("location", polygon).with_boost(2.0);
```

Every hit scores the boost (`1.0` unless set), as Lucene's polygon query
does, and a multi-valued field matches when any of its points is inside.
Its edges are straight lines in latitude and longitude. A point on an edge
or vertex of the exterior matches, and one on an edge or vertex of a hole
does not, as in Lucene.

An edge takes the shorter way between its two vertices: the way whose
longitudes differ by 180 degrees or less. An edge from 170 to -170 degrees
is 20 degrees wide and crosses the antimeridian, so a polygon over the
Pacific needs no splitting, and a point on ±180° matches whichever sign it
is stored with. An edge wider than 180 degrees needs a vertex in between.
`GeoPolygon::new` rejects a ring with fewer than 3 distinct points, a
coordinate out of range, an edge across exactly 180 degrees of longitude,
which could go either way, and a ring around a pole. Self-intersection is
not checked, as in Lucene.

Through the BKD tree, a cell inside the polygon is taken whole, without
testing its points one by one; only the points of the cells an edge passes
through are tested. Segments without a BKD tree for the field scan the
stored documents, as the other geo queries do.
In a Boolean query, the polygon may check the documents of a more selective
clause from DocValues instead; see
[GeoDistanceQuery / GeoBoundingBoxQuery](#geodistancequery--geoboundingboxquery).

### GeoPolylineQuery

Match documents with a point of a `Geo` field within a distance of a
polyline, its vertices joined in order: along a road, a railway, a river or
a route (Issue #1596).

```rust
use laurus::lexical::query::geo::{GeoPolyline, GeoPolylineQuery};

// Within 2 km of a route from Tokyo through Nagoya to Osaka, (lat, lon)
let query = GeoPolylineQuery::within_distance(
    "location",
    &[(35.68, 139.76), (35.17, 136.91), (34.69, 135.50)],
    2_000.0,
)?;

// Or from a GeoPolyline of GeoPoints
let polyline = GeoPolyline::new(vertices)?;
let query = GeoPolylineQuery::new("location", polyline, 2_000.0).with_boost(2.0);
```

The distance is on the surface, as `GeoDistanceQuery`'s: each edge is the
shorter great-circle arc between its vertices, and a point is measured to
the arc's closest point, or to the nearer end past it, so the ends and
corners are round. A polygon's edges are straight lines in latitude and
longitude; a polyline's follow great circles, so the arc from `(10, 0)` to
`(10, 170)` rises to about 63.7 degrees north midway. The score is
`1 - d / distance_m` by the closest point of a document, as
`GeoDistanceQuery`'s, and a single vertex finds what `GeoDistanceQuery`
finds, with the same scores. `GeoPolyline::new` takes one vertex or more,
repeated vertices included (an edge of length 0 is its point), and rejects
a coordinate out of range and an edge between antipodal points, or points
within about 640 m of them, which no single shortest arc joins. An edge
across the antimeridian needs nothing special.

Through the BKD tree, a cell is pruned when it is apart from every edge's
bounds: the edge's latitudes, including the arc's highest between its
vertices, and its longitudes the shorter way, widened by the distance; the
points of the other cells are measured one by one, as the score needs each
one's distance. The edges are kept in a tree of caps of the sphere and
bands about great circles, so a cell and a point reach only the edges near
them, long, nearly parallel edges included, with the results of checking
every edge (Issues #1783 and #1793). Segments without a BKD tree for the
field scan the stored documents. In a Boolean query, the polyline may check
the documents of a more selective clause from DocValues instead; see
[GeoDistanceQuery / GeoBoundingBoxQuery](#geodistancequery--geoboundingboxquery).

### GeoNearestQuery

Match the `k` documents of a `Geo` field nearest to a point (Issue #2142),
without a radius to guess: the 10 cafes nearest to here.

```rust
use laurus::lexical::TermQuery;
use laurus::lexical::query::boolean::BooleanQueryBuilder;
use laurus::lexical::query::geo::{GeoNearestQuery, GeoPoint};

let tokyo_station = GeoPoint::try_new(35.6812, 139.7671)?;

// The 10 documents nearest to Tokyo Station, none farther than 5 km
let nearest = GeoNearestQuery::new("location", tokyo_station, 10)
    .with_max_radius(5_000.0);

// The 10 nearest cafes, none farther than 5 km
let query = BooleanQueryBuilder::new()
    .filter(Box::new(TermQuery::new("category", "cafe")))
    .must(Box::new(nearest))
    .build();
```

Beside other clauses, the `k` are picked among the documents that match
them. The query above finds 10 cafes when there are 10 within 5 km, however
many other places are nearer, and not the cafes among the 10 nearest places:

| Beside the nearest query | It picks among |
| :--- | :--- |
| a `Must` or a `Filter` clause | the documents that match the clause |
| a `MustNot` clause | the documents that do not match it |
| a `Should` clause | all documents: an optional clause adds its score to those it matches |
| `Should` clauses of which a match needs some, as `minimum_should_match` of them or, in a Boolean query without a `Must` or `Filter` clause, one | the documents that match as many, where the nearest query is not one of the `Should` clauses. Where it is, one fewer |
| another nearest query | all documents: each picks its own `k`, so two in `Must` clauses match the documents that both pick |
| the request's [`filter_query`](../../laurus/engine.md) | the documents that match it |

The clauses of every Boolean query around the nearest query count, in
whichever clause of them it is. As a `MustNot` clause beside a `Must` one,
it leaves out the `k` nearest of the documents that match the `Must` clause.
A nearest query in the `filter_query` picks among all documents: what a
`filter_query` lets through does not depend on the query.

The distance is the one on the sphere that `GeoDistanceQuery` measures. A
document with several points is as far as its nearest point, and of two
documents equally far, the one indexed first is the nearer. A document `d`
metres away scores `1 / (1 + d / 1000)`, times the query's boost: 1 at the
point, 0.5 at 1 km, 0.1 at 9 km. The score of a document does not depend on
`k` or on the other documents. Scores are 32-bit numbers, so two documents
whose distances are almost the same, within about a millimetre at 5 km or a
metre at 10,000 km, may score the same, and are then in the order of their
ids; which `k` are picked is decided by the distances.

The search reads the field's BKD tree from the cells nearest to the point
outwards and stops when no cell left can hold a nearer document, so its time
grows with `k`, and not with the number of documents around the point.
Beside other clauses, it looks at the nearest documents in rounds, each of 8
times as many as the one before, until `k` match the clauses. Once the
documents that match the clauses are few against the next round, and the
field has DocValues, it measures the distances of those documents instead.
The first such search reads the field's whole DocValues column, as
[the check of a geo clause](#geodistancequery--geoboundingboxquery) does.
The slowest search is one whose clauses match a large share of the documents
but none near the point, such as the restaurants nearest to Tokyo Station
that are not in Tokyo: its time grows with the number of documents.

A search with a nearest query picks the documents over the whole index, and
then searches the whole index rather than segment by segment. The time
limit and the cancellation of a request stop the picking too, and a search
that [allows partial results](../../laurus/engine.md#partial-results) keeps the
nearest documents found by then, except in a `MustNot` clause.

A field with `indexed = false, stored = true` has no BKD tree: the points of
every document that matches the clauses are then read from the stored
documents.

### Geo3dDistanceQuery / Geo3dBoundingBoxQuery / Geo3dNearestQuery

Three queries target 3D `Geo3d` fields backed by ECEF Cartesian coordinates
(metres). Use them when altitude matters or when a 2D `Geo` field would
introduce pole singularities. See [3D Geographic Search](../geo3d.md) for
the coordinate system, WGS84 conversion helpers, and worked examples.

```rust
use laurus::GeoEcefPoint;
use laurus::lexical::query::geo3d::{
    Geo3dDistanceQuery, Geo3dBoundingBoxQuery, Geo3dNearestQuery,
};

let centre = GeoEcefPoint::new(-3_955_182.0, 3_350_553.0, 3_700_276.0);

// Sphere: docs within 5 km of `centre`
let q = Geo3dDistanceQuery::new("position", centre, 5_000.0);

// Axis-aligned 3D bounding box (constructor validates min ≤ max per axis)
let min = GeoEcefPoint::new(-4_000_000.0, 3_300_000.0, 3_650_000.0);
let max = GeoEcefPoint::new(-3_900_000.0, 3_400_000.0, 3_750_000.0);
let q = Geo3dBoundingBoxQuery::new("position", min, max)?;

// k-NN: the 10 nearest documents, none farther than 1,000 km
let q = Geo3dNearestQuery::new("position", centre, 10)
    .with_max_radius(1_000_000.0);
```

| Query | Score |
| :--- | :--- |
| `Geo3dDistanceQuery` | `1 - distance / radius`, clamped to `[0, 1]`. |
| `Geo3dBoundingBoxQuery` | Constant `1.0` for every match. |
| `Geo3dNearestQuery` | `1 / (1 + distance / 1000)`: `1.0` at the centre, `0.5` at 1 km. |

Geo3d queries require the field to be indexed (`indexed = true`, the
default): they need the field's BKD tree and return no hits from segments
that lack one — there is no stored-document fallback for 3D queries. In a
Boolean query, a `Geo3dDistanceQuery` or a `Geo3dBoundingBoxQuery` may
check the documents of a more selective clause from DocValues instead, in
the segments with a tree; see
[GeoDistanceQuery / GeoBoundingBoxQuery](#geodistancequery--geoboundingboxquery).

Beside other clauses, a `Geo3dNearestQuery` picks its `k` among the
documents that match them, by the same rules and in the same way as
[GeoNearestQuery](#geonearestquery) (Issue #2142).

### Geo3dPolylineQuery

Match documents with a point of a `Geo3d` field within a distance of the
straight segments through a polyline's vertices, in order: a flight path, a
tunnel or a cable (Issue #1596).

```rust
use laurus::lexical::query::geo3d::{Geo3dPolyline, Geo3dPolylineQuery};
use laurus::util::ecef::wgs84_to_ecef;

// Within 500 m of a flight path at 1,000 m
let path = Geo3dPolyline::new(vec![
    wgs84_to_ecef(35.0, 139.0, 1_000.0),
    wgs84_to_ecef(35.4, 139.6, 1_000.0),
])?;
let query = Geo3dPolylineQuery::new("position", path, 500.0);
```

The distance is Euclidean in ECEF and the score `1 - distance / radius`,
clamped to `[0, 1]`, by the closest point of a document, as
`Geo3dDistanceQuery`'s; a single vertex finds what `Geo3dDistanceQuery`
finds, with the same scores. An edge is a chord: between two points on the
surface it runs below it, by about `L² / 8R` midway for an edge of length
`L` (196 m for 100 km, about 20 km for 1,000 km), so a path that should
follow the surface over long distances needs more vertices, or a `Geo` field
and `GeoPolylineQuery`. `Geo3dPolyline::new` takes one vertex or more,
repeated vertices included, and rejects a NaN or infinite coordinate. Like
the other 3D queries it reads the field's BKD tree only; a cell is pruned
when no segment meets it widened by the distance on every side. The
segments are kept in a tree of boxes, so a cell and a point reach only the
segments near them, with the results of checking every segment
(Issue #1783). In a Boolean query, the polyline may check the documents of
a more selective clause from DocValues instead; see
[GeoDistanceQuery / GeoBoundingBoxQuery](#geodistancequery--geoboundingboxquery).

### Geo3dPolygonQuery

Match documents with a point of a `Geo3d` field whose direction from the
Earth's centre is inside a polygon on the surface, with holes, whatever its
height (Issue #1761).

```rust
use laurus::lexical::query::geo3d::{Geo3dPolygon, Geo3dPolygonQuery};
use laurus::util::ecef::wgs84_to_ecef;

let ring = |points: &[(f64, f64)]| {
    points
        .iter()
        .map(|&(lat, lon)| wgs84_to_ecef(lat, lon, 0.0))
        .collect::<Vec<_>>()
};
// A square with a square hole; a ring may be closed or not
let polygon = Geo3dPolygon::new(
    ring(&[(35.0, 139.0), (35.0, 140.0), (36.0, 140.0), (36.0, 139.0)]),
    vec![ring(&[(35.4, 139.4), (35.4, 139.6), (35.6, 139.6), (35.6, 139.4)])],
)?;
let query = Geo3dPolygonQuery::new("position", polygon);
```

The vertices are ECEF points, of which only the direction from the centre
counts, and an edge lies on the plane through the centre and its two
vertices, as Lucene's spatial3d reads a polygon. The edges are therefore not
those of a `GeoPolygon` with the same latitudes and longitudes, which are
straight in latitude and longitude: midway along an edge of 100 km on the
35th parallel, 137 m apart. A point high above the surface sees its boundary
moved from the vertical, as its direction from the centre and its normal
part: at latitude 45°, by 34 m at a height of 10 km and 1.26 km at 400 km.
A point on an exterior edge or vertex matches and one on a hole's does not,
and every hit scores the boost, as `GeoPolygonQuery`'s. The polygon has to
lie within a hemisphere; one around a pole or across the antimeridian needs
nothing special. Like the other 3D queries it reads the field's BKD tree
only. A cell's corners are projected from the centre onto a plane where
every edge is straight, and a cell inside the polygon is taken whole. In a
Boolean query, the polygon may check the documents of a more selective
clause from DocValues instead; see
[GeoDistanceQuery / GeoBoundingBoxQuery](#geodistancequery--geoboundingboxquery).
See [3D Geographic Search](../geo3d.md) for the details.

### SpanQuery

Matches terms based on their proximity within a document. Use `SpanTermQuery` and `SpanNearQuery` to build proximity queries:

```rust
use laurus::lexical::query::span::{SpanQuery, SpanQueryWrapper, SpanTermQuery, SpanNearQuery};

// Find documents where "quick" appears near "fox" (within 3 positions)
let near = SpanNearQuery::new(
    "body",
    vec![
        Box::new(SpanTermQuery::new("body", "quick")) as Box<dyn SpanQuery>,
        Box::new(SpanTermQuery::new("body", "fox")) as Box<dyn SpanQuery>,
    ],
    3,    // slop (max distance between terms)
    true, // in_order (terms must appear in order)
);

// The query to search: a SpanQueryWrapper, which carries the boost
let query = SpanQueryWrapper::new(Box::new(near)).boost(2.0);
```

A span query is searched through a `SpanQueryWrapper`, and its boost goes there: it multiplies the score. The span queries inside (`SpanTermQuery`, `SpanNearQuery`, `SpanContainingQuery`, `SpanWithinQuery`) have no boost of their own, as in Lucene, since they only supply positions. They had a `boost` setter that changed nothing until Issue #1569 removed it.

A document scores its number of spans times the boost. The scorer does not count the spans up front, so it reports no upper bound of the scores, as Lucene's span scorer reports none (but 0 for a boost of 0): where a span query is scored, a top-k search cannot skip a document because its score bound is below the k-th best score (Issue #1936).

## Scoring

Lexical search results are scored using **BM25**. The score reflects how relevant a document is to the query:

- Higher term frequency in the document increases the score
- Rarer terms across the index increase the score
- Shorter documents are boosted relative to longer ones

Wildcard, prefix, regexp and range queries are constant-scored instead: every match receives the query's boost. So does every match of a [`ConstantScoreQuery`](#constantscorequery), whatever the query it wraps.

### Phrase Scores

A phrase query scores with BM25 too, as Lucene and Tantivy score one ([#579](https://github.com/mosuka/laurus/issues/579)):

- Its IDF is the sum of its positions' IDFs. A position with alternative terms (synonyms stacked on a word) counts as one term of their largest document frequency, as a synonym query blends its terms.
- Its term frequency is the document's phrase frequency. A match within the slop weighs `1 / (1 + slack)`, where the slack is how far its last term is past where an exact match would end; an exact match weighs 1.
- Its length is the document's own field length, as for a term.

The IDF is found once against the whole index before a search runs, so it does not depend on the segment a document is in. It does not depend on the documents the phrase matches either, so a phrase finds no match up front: it checks its candidates' positions as the search moves through them, and reads none of the candidates the search skips. Inside a Boolean query it checks only the documents where every clause agrees, but for the exceptions under [Two-phase matching](#two-phase-matching).

A quoted value through a multi-word synonym (a graph phrase) scores the same way, with the largest sum of IDFs along one of its paths; a path through a term the index lacks is left out, as it can match nothing. Its sloppy matches each count 1, as several of its paths can complete at one place with different slacks.

Hits with the same score are returned in ascending order of their internal document ids, the order in which the documents were written, so the pages of a search do not overlap while the index does not change (Issue #1740).

### Field Boosts

You can boost specific fields to influence relevance using the `SearchRequestBuilder`:

```rust
use laurus::SearchRequestBuilder;
use laurus::lexical::TermQuery;
use laurus::lexical::search::searcher::LexicalSearchQuery;

let request = SearchRequestBuilder::new()
    .lexical_query(LexicalSearchQuery::Obj(Box::new(TermQuery::new("body", "rust"))))
    .add_field_boost("title", 2.0)  // title matches count double
    .add_field_boost("body", 1.0)
    .build();
```

## Lexical Search Options

Lexical search behavior is controlled via `LexicalSearchOptions` on the `SearchRequest`, or by using builder methods on `SearchRequestBuilder`:

| Option | Default | Description |
| :--- | :--- | :--- |
| `field_boosts` | empty | Per-field score multipliers, each finite and at least `0` (`-0.0` is rejected); `0` keeps a match with a score of `0` (a `CombinedFields` multi-field query still rejects `0`) |
| `min_score` | 0.0 | Minimum score threshold; must be finite. A search rejects a negative boost, so scores are never negative and a negative threshold is the same as `0.0` |
| `timeout_ms` | None | Search time budget in milliseconds (see note below) |
| `parallel` | false | Enable parallel search across segments |
| `sort_by` | `Score` | Sort by relevance score, by the value of `_id` or a stored field (`asc` / `desc`), or [by distance](#sorting-by-distance). The search fails with `InvalidArgument` for a field that is unknown, not stored, or of points or vectors, and for any but `Score` when it has a vector part |
| `highlight` | None | Fields (and configuration) to highlight in each hit's `SearchResult::highlights`; see [Highlighting](../../laurus/highlighting.md) |

A sort by a field's value puts the documents without one last, ascending and
descending (Issue #2154). Documents with equal values are in the order of
their internal ids, in which they were written. Earlier versions put the
documents without a value first when descending.

Field-sorted searches (`sort_by: Field { .. }`, and `Distance { .. }`)
always scan every candidate document — there is no early termination for
field sorts, unlike the block-max-driven early termination available for
score sorts. This
guarantees the returned hits are the true top-K by field value rather than
an early-terminated approximation, and it means a total, when one is asked
for with `track_total_hits`, is exact below its threshold however many
segments the index has. A score-sorted search counts exactly up to the
threshold too, by not pruning until it is reached (see
[Total hits](../../laurus/engine.md#total-hits)).

On an index of several segments, a score-sorted search runs the segments
in parallel (one after the other on WebAssembly), and they share the
largest k-th best score any of them has reached: each segment skips the
documents that cannot reach it
([#1866](https://github.com/mosuka/laurus/issues/1866)). A document that
ties that score is not skipped, so the top-K is the one the search returns
without sharing it. A query whose matches cannot be decided segment by
segment, such as one holding a `GeoNearestQuery` or a `Geo3dNearestQuery`,
is searched over the whole index instead
([#1869](https://github.com/mosuka/laurus/issues/1869)).

The thread that calls such a search, a field-sorted one
([#2051](https://github.com/mosuka/laurus/issues/2051)) included, searches
segments itself, and threads of [rayon](https://docs.rs/rayon)'s global pool
help it ([#2043](https://github.com/mosuka/laurus/issues/2043)). Searches that run at
the same time share the pool: each asks for at most the pool's threads, less
one, divided by the number of these searches running. So a search on its own
uses as many threads as the pool has, its own included, and with more
searches than threads each runs on its own thread alone.
`RAYON_NUM_THREADS` sets the size of the pool; at `1`, a search uses only
the thread that calls it.

When `timeout_ms` is set, the time budget is enforced **cooperatively during**
the search: the scan loops (including each segment of a multi-segment fanout)
check the deadline periodically and abort as soon as the budget is used up,
returning a timeout error rather than running the query to completion first. The
check is batched (every few thousand scanned documents), so an unset
`timeout_ms` and the common in-budget case pay no measurable overhead.
The walk over a field's terms that expands a wildcard, prefix, regexp or fuzzy
term checks it too, every few thousand terms. The error is
`LaurusError::DeadlineExceeded` (`DEADLINE_EXCEEDED` over gRPC, 504 over HTTP),
naming `timeout_ms`; it was an `Index` error before
([#1965](https://github.com/mosuka/laurus/issues/1965)). The engine's
`search_with` stops the whole search, not only its lexical part, at a time
limit or a cancellation flag (see [Engine](../../laurus/engine.md)). A
request that sets `allow_partial_results` gets, at `timeout_ms`, the hits
the scan collected, marked `partial`, rather than the error
([#1980](https://github.com/mosuka/laurus/issues/1980); see
[Partial results](../../laurus/engine.md#partial-results)).

### Builder Methods

`SearchRequestBuilder` provides convenience methods for lexical options:

```rust
use laurus::SearchRequestBuilder;
use laurus::lexical::TermQuery;
use laurus::lexical::search::searcher::{LexicalSearchQuery, SortField, SortOrder};

let request = SearchRequestBuilder::new()
    .lexical_query(LexicalSearchQuery::Obj(Box::new(TermQuery::new("body", "rust"))))
    .lexical_min_score(0.5)
    .lexical_timeout_ms(5000)
    .lexical_parallel(true)
    .sort_by(SortField::Field { name: "date".to_string(), order: SortOrder::Desc })
    .add_field_boost("title", 2.0)
    .add_field_boost("body", 1.0)
    .limit(20)
    .build();
```

`.highlight(fields)` and `.highlight_config(config)` request highlighted fragments per hit — see [Highlighting](../../laurus/highlighting.md).

### Sorting by Distance

`SortField::Distance` sorts the matches of a lexical search by the distance of
a `Geo` or `Geo3d` field's points from a center (Issue #2143), and each hit
carries its distance, in meters, in `SearchResult::distance`: every cafe,
nearest first, with how far it is.

```rust
use laurus::{GeoPoint, SearchRequestBuilder, SortField, SortOrder};

let tokyo_station = GeoPoint::new(35.6812, 139.7671);
let request = SearchRequestBuilder::new()
    .query_dsl("category:cafe")
    .sort_by(SortField::Distance {
        field: "location".to_string(),
        center: tokyo_station.into(),
        order: SortOrder::Asc, // nearest first
    })
    .build();
for hit in engine.search(request).await?.results {
    if let Some(meters) = hit.distance {
        println!("{}: {meters:.0} m", hit.id);
    }
}
```

- The distance of a `Geo` field is the one of `GeoDistanceQuery`, along the
  ground of a sphere, and its center is a `GeoPoint`. That of a `Geo3d` field
  is the straight line from a `GeoEcefPoint`.
- A document with several points is as far as its closest point, in both
  orders.
- A document without a point comes last, in both orders, and has no distance.
- Equally far documents are in the order of their internal ids, in which they
  were written.

To get the distances without sorting by them, ask for them with
`.distance("location", tokyo_station)`. Any kind of search takes it, a vector
or a hybrid one included, and ranks as it does without. With both, the hits
carry the distance that `.distance` asks for.

The search fails with `InvalidArgument`, before it runs, when the field is not
a `stored` field of points, or when the center is of the other kind, outside
the latitudes and longitudes, or not finite. So does a sort by the *value* of a
`Geo` or `Geo3d` field (`SortField::Field`), as points have no order of their
own. It used to sort a `Geo` field by latitude.

| To get | Use |
| :--- | :--- |
| the nearest `k` matches | [GeoNearestQuery](#geonearestquery), which reads only what is near the center |
| every match in the order of its distance, page after page, or the farthest first | `SortField::Distance`, which measures every match |
| the matches within a radius | `GeoDistanceQuery`, with a sort by distance for their order |

The points are read from the field's DocValues, whole by the first such search.
For a field with `doc_values: false`, each match's stored document is read
instead, which takes longer.

Besides the Rust API, the sort and the distance are available over
[gRPC](../../laurus-server/grpc_api.md#sortspec) and the
[HTTP gateway](../../laurus-server/http_gateway.md#search-sorted-by-distance), in the
[MCP `search` and `search_batch` tools](../../laurus-mcp/tools.md#sort-by-example),
in [`laurus search --sort-by`](../../laurus-cli/commands.md#search), and in the
[Python](../../laurus-python/api_reference.md#sortby),
[Node.js](../../laurus-nodejs/api_reference.md#sorting-and-distances),
[Ruby](../../laurus-ruby/api_reference.md#sortby),
[PHP](../../laurus-php/api_reference.md#sortby) and
[WASM](../../laurus-wasm/api_reference.md#sorting-and-distances) bindings.

## Using the Query DSL

Instead of building queries programmatically, you can use the text-based Query DSL:

```rust
use laurus::lexical::LexicalQueryParser;
use laurus::analysis::analyzer::standard::StandardAnalyzer;
use std::sync::Arc;

let analyzer = Arc::new(StandardAnalyzer::default());
let parser = LexicalQueryParser::new(analyzer).with_default_field("body");

// Simple term
let query = parser.parse("rust")?;

// Boolean
let query = parser.parse("rust AND programming")?;

// Phrase
let query = parser.parse("\"machine learning\"")?;

// Field-specific
let query = parser.parse("title:rust AND body:programming")?;

// Fuzzy
let query = parser.parse("programing~2")?;

// Range
let query = parser.parse("year:[2020 TO 2024]")?;

// DateTime range (date-only bounds are midnight UTC)
let query = parser.parse("created_at:[2024-01-01 TO 2024-12-31]")?;
```

See [Query DSL](../query_dsl.md) for the complete syntax reference.

## Filter Result Cache

Filter clauses — tenancy, category, status flags, and similar — are frequently
reused across many requests. Re-evaluating them from scratch every time re-walks
the same posting lists. Laurus memoises the **set of document ids** a filter
matches so a repeated filter becomes a single lookup instead of a full posting
walk.

- **Snapshot-scoped, self-invalidating.** The cache lives on the reader, which
  is rebuilt on every `commit()` / `optimize()` / `refresh()`. Each reader is a
  point-in-time snapshot, so the cache needs no manual invalidation: after the
  index changes, the next search starts from a fresh, empty cache and always
  reflects committed data.
- **Score-independent.** A filter selects documents without affecting relevance,
  so the cached value is a plain doc-id set (a Roaring bitmap). It is used for
  the `filter_query` of a [hybrid / filtered search](hybrid_search.md) and feeds
  both the lexical and vector sides.
- **Reused inside boolean queries.** An `Occur::Filter` clause within a
  `BooleanQuery` (e.g. `must(user_query).filter(tenant_filter)`) also draws its
  matched set from the cache instead of re-walking postings — including the
  per-segment fan-out path on multi-segment indexes, where each segment takes
  from the cached set only the documents it holds. Until Issue #1743 each
  segment took the whole set: a `BooleanQuery` of filters without a `Must`
  clause returned a document once per segment, and its `MustNot` clauses
  excluded only the segment's own documents.
- **Read in place.** A search reads the cached set where it is and holds only
  its position in it, so what a cached filter costs follows the documents the
  search looks at, not the number of documents the filter matches. How many of
  them each segment holds is counted once and kept with the set, within the same
  budget. Until Issue #2128 each search copied the documents of the set first.
- **Looked up once per search.** A search over several segments looks a filter's
  set up in the cache once and shares it among its segments. Only segments that
  begin at once may each look it up. This holds for up to four filters in a
  search; each segment looks up the sets of any others. All searches share the
  cache's lock, so until Issue #2131, when each segment looked the set up,
  concurrent searches over many small segments waited for one another.
- **Computed once on a miss.** On the first run of a fanned-out search, the
  segments miss the cache at once. The first of them computes the set over
  the whole index and caches it; the others match the filter on their own
  documents without waiting for the set. Until
  Issue #1884 every segment that missed computed the whole set, so a first
  search on 8 threads computed it up to 8 times.
- **Safe by construction.** Only queries with a canonical key are cached. Term,
  phrase, prefix, wildcard, regexp, fuzzy, range, geo, and geo3d queries are
  cacheable, as are boolean queries composed entirely of cacheable clauses with
  at least one positive (Must / Should / Filter) clause. Boolean queries with no
  positive clause, span queries, and multi-field queries are evaluated fresh
  (never cached), so results are always correct. A `ConstantScoreQuery` shares
  the key of the query it wraps, as both match the same documents.

- **Bounded by memory.** The sets and their keys take up to
  `max_filter_cache_memory` bytes of heap per snapshot, 128 MiB by default. When
  a new set needs room, the sets that have not been used for the longest time are
  dropped. A set larger than the whole budget is not cached, and the others are
  not dropped to make room for it: only its key is kept, and each segment matches
  that filter on its own documents, as it does without the cache. Until Issue
  #2101 the cache was bounded by a number of entries, whatever the size of their
  sets.

The size of a set depends on the number of documents in the index and on how many
of them the filter matches: about 2 bytes for each match, and at most about 1 bit
for each document. The default budget holds about this many filters, if their
matches are spread over the index:

| Documents in the index | Filters that match 1% | Filters that match 6% or more |
| --- | --- | --- |
| 1,000,000 | 6,300 | 1,000 |
| 10,000,000 | 650 | 106 |
| 100,000,000 | 65 | 10 |

If the filters that your searches repeat do not fit together, they are evaluated
again and again. A filter that is different on every search, such as "newer than one
hour ago" with the current time in it, never hits the cache and takes room from the
others; round its bounds, for example to the minute, so that searches share it.

The cache is enabled by default. You can raise the budget or disable the cache;
without the cache, a filter clause is matched against each segment's postings on
every search. An `Engine` takes the budget from
[`query_cache_limits`](../../laurus/engine.md#query-cache-limits):

```rust
use laurus::{Engine, QueryCacheLimits};

let engine = Engine::builder(storage, schema)
    .query_cache_limits(QueryCacheLimits {
        max_filter_cache_memory: 512 * 1024 * 1024, // bytes; 0 disables the cache
        ..QueryCacheLimits::default()
    })
    .build()
    .await?;
```

When you use a `LexicalStore` directly, it is in the index config:

```rust
use laurus::lexical::store::config::LexicalIndexConfig;

let config = LexicalIndexConfig::builder()
    .max_filter_cache_memory(512 * 1024 * 1024) // bytes per snapshot; 0 disables the cache
    .build();
```

The server takes the budget from
[`[index.query_cache]`](../../laurus-server/configuration.md#indexquery_cache-section), and
`laurus serve` and [`laurus repl`](../../laurus-cli/commands.md#repl) from
`--max-filter-cache-memory`. The language bindings take it in a `QueryCacheLimits` when they
open an index; see the API reference of each.

## Parsed Query Cache

Searching with a DSL string (`SearchRequest::from_dsl`, or a `LexicalSearchQuery::Dsl`)
parses the string with the pest grammar and re-tokenises its terms with the analyzer on
every call. Autocomplete and popular-query workloads repeat the same strings, so Laurus
memoises `dsl string → parsed query`: a repeated DSL string is parsed once and then reused
(a cheap clone of the parsed query tree).

Like the filter cache, it is **snapshot-scoped**: the cache lives on the searcher, which is
rebuilt on every `commit()` / `optimize()` / `refresh()`. The analyzer and default fields are
fixed for that searcher, so the DSL string alone is the key; a schema/analyzer change yields a
fresh, empty cache. Enabled by default; tune or disable via the index config:

```rust
use laurus::lexical::store::config::LexicalIndexConfig;

let config = LexicalIndexConfig::builder()
    .parsed_query_cache_capacity(2048) // entries per snapshot; 0 disables the cache
    .build();
```

## Posting Cache

Evaluating a term starts with opening its posting list in each segment: the term is looked up in the
segment's dictionary, and the list's directory is checked against it (see
[Reading a Posting List Block by Block](../indexing/lexical_indexing.md#reading-a-posting-list-block-by-block)).
A segment that is not memory-mapped has the list read from storage first, and on cloud/remote storage
that read dominates. Each segment reader keeps a cache of opened posting lists, so that a repeated
`(field, term)` lookup within a snapshot does none of this again.

The cache does not keep the blocks that searches decode. Each search decodes the blocks it reaches
into a buffer of its own, with the segment's deletions applied. A decoded block takes 1 KB or more, and
decoding it again costs less than keeping it: until Issue #2116 the cache kept the decoded blocks, and
an OR over one segment of 8.8 million documents took longer with the cache than without it.

A segment reader's deletions are fixed for its life, so a cached list is always consistent with
them. A commit that leaves a segment unchanged keeps its reader, and the cache with it; a segment
whose deletions changed gets a new reader with an empty cache (see
[Reading After a Commit](../indexing/lexical_indexing.md#reading-after-a-commit)). The cache is **byte-budget
bounded**: least-recently-used lists are evicted once the budget is exceeded, and a single list larger
than the whole budget is not kept.

Only searches use the cache. Getting, replacing and deleting documents by id read the posting
lists of the ids past it: an id is seldom looked up twice, and a large batch would push out the
lists that searches reuse.

The cache is enabled by default. `max_cache_memory` (512 MiB by default) bounds what the posting
caches of all the segments and the reader's [term-info cache](#term-info-cache) take together,
however many segments the index has. The posting caches get 7/8 of it: half of that is split evenly
among the segments, and half by the documents they hold. A commit or a merge that changes the
segments changes the parts, and the caches of the segments that stay keep the lists that fit in
their new part.

Until Issue #2105, each cache had a budget of 128 MiB of its own: those of an index of 100 segments
could take 12.6 GiB, and those of an index of one segment 256 MiB. So an index of one or two segments
can take more memory than before by default. Lower the budget if that is too much.

A list of a memory-mapped segment takes about 310 bytes in the cache, however many documents it has,
so the default holds about 1,500,000 of them. A list of a segment that is not memory-mapped takes its
encoded bytes too, which can be many megabytes for a common term. A term that occurs in several
segments has a list in each. If the terms your searches repeat do not fit, lists are evicted before
they are used again and each search opens them anew: raise the budget then, or merge the segments with
`optimize()`. An `Engine` takes the
budget from [`query_cache_limits`](../../laurus/engine.md#query-cache-limits):

```rust
use laurus::{Engine, QueryCacheLimits};

let engine = Engine::builder(storage, schema)
    .query_cache_limits(QueryCacheLimits {
        max_cache_memory: 1024 * 1024 * 1024, // bytes, for the whole index
        ..QueryCacheLimits::default()
    })
    .build()
    .await?;
```

When you use a `LexicalStore` directly, control the cache via the index config:

```rust
use laurus::lexical::store::config::LexicalIndexConfig;

let config = LexicalIndexConfig::builder()
    .enable_posting_cache(false) // disable the posting caches only
    .build();

let config = LexicalIndexConfig::builder()
    .max_cache_memory(1024 * 1024 * 1024) // or change the budget (bytes, for the whole index)
    .build();
```

The caches can be over the budget for a while: while a search still runs on an older snapshot after a
commit, the caches of the segments that only this snapshot has stay.

## Term-Info Cache

Scoring a term takes its statistics over the whole index: how many documents contain it, how often
it occurs, and the upper bounds of its scores that let a search skip documents. Gathering them
means looking the term up in the term dictionary of every segment. A reader keeps the statistics
of the terms that searches looked up, so a repeated `(field, term)` lookup within a snapshot takes
one look into this cache. The reader built after a commit starts with an empty one.

The cache gets 1/8 of `max_cache_memory`, the budget it shares with the
[posting caches](#posting-cache), or all of it when those are disabled. It evicts the least recently
used terms once the heap it takes exceeds its part (Issue #2095). A short term takes about 280 bytes,
so the default holds about 240,000 of them. A longer term takes the bytes it is longer by, and a term that only one segment
holds takes 16 bytes more for every 128 documents beyond the first 512 that contain it. If the
terms your searches repeat do not fit, each search looks them up in the dictionaries again: raise
the budget then. `max_cache_memory(0)` turns off this cache and the posting caches;
`enable_posting_cache(false)` leaves this one on.

## Next Steps

- Semantic similarity search: [Vector Search](vector_search.md)
- Combine lexical + vector: [Hybrid Search](hybrid_search.md)
- Return each chunked document once: [Result Grouping](result_grouping.md)
- Full DSL syntax reference: [Query DSL](../query_dsl.md)
