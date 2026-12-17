# Spelling Correction

Laurus suggests spelling corrections from the terms the index holds. `DirectSpellChecker` suggests corrections for one word; `Engine::suggest` suggests corrections for each word of a text, as Elasticsearch's term suggester does; a search corrects the words of its query and searches the correction when its request asks for it (`SearchRequest::spell_correction`).

## Suggestions from the Index

`DirectSpellChecker` suggests corrections for a word from the terms of a field of the index, as Apache Lucene's `DirectSpellChecker` does. It keeps no dictionary of its own, so there is nothing to rebuild: a document's words are suggested once it is committed, and a deleted document's words still count until a merge removes them, as in Lucene. Its settings, their defaults, the score of a candidate and the order of the suggestions are those of Lucene 10.6.0, except as listed under [Differences from Lucene](#differences-from-lucene). Elasticsearch's term suggester and Solr's `DirectSolrSpellChecker` are built on Lucene's, with the same defaults for the settings they expose.

```rust
use std::sync::Arc;

use laurus::Document;
use laurus::lexical::store::LexicalStore;
use laurus::lexical::store::config::LexicalIndexConfig;
use laurus::spelling::{DirectSpellChecker, SuggestMode};
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};

let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
let store = LexicalStore::new(storage, LexicalIndexConfig::default())?;
for (id, title) in [(1, "search engine"), (2, "search index")] {
    store.upsert_document(id, Document::builder().add_text("title", title).build())?;
}
store.commit()?;

let checker = DirectSpellChecker::default();
let suggestions =
    store.suggest_similar(&checker, "title", "serch", 5, SuggestMode::WhenNotInIndex)?;
assert_eq!(suggestions[0].string, "search");
assert_eq!(suggestions[0].freq, 2);
```

`LexicalStore::suggest_similar` reads the snapshot that searches see, so a document's words are suggested once it is committed. `DirectSpellChecker::suggest_similar` takes any `LexicalIndexReader` instead. The word is compared with the field's terms as they are indexed: pass a word analyzed the way the field is. The checker lowercases it by default.

### Suggest Modes

| Mode | Suggests | Lucene | Elasticsearch `suggest_mode` |
| :--- | :--- | :--- | :--- |
| `WhenNotInIndex` (default) | Only for a word that no document of the field holds | `SUGGEST_WHEN_NOT_IN_INDEX` | `missing` |
| `MorePopular` | Only words that more documents hold than hold the word | `SUGGEST_MORE_POPULAR` | `popular` |
| `Always` | Whether or not documents hold the word | `SUGGEST_ALWAYS` | `always` |

A misspelling can itself be a term of the index, when a document holds the same typo. `WhenNotInIndex` leaves such a word alone; `MorePopular` suggests a more frequent word close to it.

### Settings

| Method | Default | Lucene | Elasticsearch | Description |
| :--- | :--- | :--- | :--- | :--- |
| `with_max_edits` | `2` | `maxEdits` | `max_edits` | The most edits between a suggestion and the word: 1 or 2 |
| `with_min_prefix` | `1` | `minPrefix` | `prefix_length` | How many leading code points a suggestion shares with the word |
| `with_max_inspections` | `5` | `maxInspections` | `max_inspections` | How many candidates are kept for each suggestion asked for |
| `with_accuracy` | `0.5` | `accuracy` | `accuracy` | The least score of a suggestion |
| `with_threshold_frequency` | `0` | `thresholdFrequency` | `min_doc_freq` | From 1 up, a whole number of documents a suggestion must be in more than; below 1, a fraction of the documents, rounded down, that it must be in at least |
| `with_min_query_length` | `4` | `minQueryLength` | `min_word_length` | The shortest word, in code points, that gets suggestions |
| `with_max_query_length` | unbounded | `maxQueryLength` | — | The longest word, in code points, that gets suggestions |
| `with_max_query_frequency` | `0.01` | `maxQueryFrequency` | `max_term_freq` | The most documents that can hold a word that gets suggestions: from 1 up, a whole number of documents; below 1, a fraction of them, rounded up |
| `with_lower_case_terms` | `true` | `lowerCaseTerms` | always `false` | Whether the word is lowercased first |
| `with_comparator` | `NoisyChannel` | `comparator` | `sort` | The order of the suggestions. Lucene's default, and Elasticsearch's, is `Score` |
| `with_string_distance` | `Internal` | `distance` (`setDistance`) | `string_distance` | The distance that scores the candidates: `Internal`, `DamerauLevenshtein`, `Levenshtein`, `JaroWinkler` or `NGram` (see [String Distances](#string-distances)) |

### How Suggestions Are Chosen

1. A word outside the length limits gets no suggestions, nor does a word that more documents hold than `max_query_frequency` allows, nor, in `WhenNotInIndex`, a word that any document holds.
2. The candidates are the field's terms within 1 edit of the word that share its first `min_prefix` code points. If fewer than `num_sug × max_inspections` of them are kept, the terms within `max_edits` edits that share its first `max(min_prefix, max_edits − 1)` code points are added. An edit inserts, deletes or substitutes one code point, or swaps two adjacent ones.
3. A candidate's score is `string_distance`'s: by default, `1 − edits ÷ length`, where the length is the shorter of the two words in code points. A candidate is dropped if it is the word itself, if its score is below `accuracy`, if its document frequency falls short of `threshold_frequency`, or, in `MorePopular`, if it is not above the word's own. Of the rest, the `num_sug × max_inspections` with the highest scores are kept.
4. The kept candidates are ordered and cut to `num_sug`. `NoisyChannel`, the default, orders by `ln(freq + 1) + edits × ln 0.003`, highest first: the document frequency as how likely the word is, and a probability of 0.003 per edit as how likely its misspelling is (see [How the Orderings Compare](#how-the-orderings-compare)). A word one edit closer comes first unless the other's document frequency plus one is more than 1 ÷ 0.003 (about 333) times its own: against a closer word one document holds, the other needs 666. `Score` orders by score, then document frequency, both highest first; `Frequency` orders by document frequency, then score. `NoisyChannel` orders the words it ties on as `Score` does. Words that tie on score and frequency are in the order of their UTF-16 code units, as Java compares strings.

A document frequency is summed across segments and counts deleted documents until a merge removes them, as Lucene's `docFreq` does.

### String Distances

`with_string_distance` chooses the distance that scores the candidates (Issue #1994), among those of Lucene's `StringDistance` that Elasticsearch's `string_distance` selects, by the same names. The candidates are the same, the terms within `max_edits`; the distance gives each its score, which `accuracy` is compared with, the kept candidates are chosen by, and `Score` orders by. `NoisyChannel` still orders by the edits, so with it a distance changes which candidates are kept and the order of the words it ties on.

| Distance | Elasticsearch | Lucene | Score |
| :--- | :--- | :--- | :--- |
| `Internal` (default) | `internal` | `DirectSpellChecker.INTERNAL_LEVENSHTEIN` | `1 − edits ÷ min(length)`, in code points, a swap of two adjacent ones one edit |
| `DamerauLevenshtein` | `damerau_levenshtein` | `LuceneLevenshteinDistance` | The same values as `Internal`, which the checker scores it by; Lucene's differs only against an empty term |
| `Levenshtein` | `levenshtein` | `LevenshteinDistance` | `1 − edits ÷ max(length)`, in UTF-16 code units, a swap two edits |
| `JaroWinkler` | `jaro_winkler` | `JaroWinklerDistance` | Jaro-Winkler, in UTF-16 code units: the matching units and their order, raised by the common prefix from a similarity of 0.7 |
| `NGram` | `ngram` | `NGramDistance` | Kondrak's positional bigram distance, in UTF-16 code units |

Each is computed as Lucene computes it, in `f32`, so the scores are Elasticsearch's. `Levenshtein`, `JaroWinkler` and `NGram` count UTF-16 code units, as Java strings do: a character outside the Basic Multilingual Plane, such as an emoji, counts as two, and two such characters that share their first unit differ in one unit of two. Jaro-Winkler's threshold of 0.7 and the n-gram's n of 2 are fixed, as in Elasticsearch. The `StringDistance` docs give each definition in full.

### Differences from Lucene

- Lucene intersects a Levenshtein automaton with the terms dictionary, seeking to the next string the automaton can accept. Laurus walks the terms that share the fixed prefix, checks each with a Levenshtein automaton, and passes over the terms under a prefix the automaton rejects by their front-coded lengths, without seeking; a word of more than 128 characters after the fixed prefix is checked with a dynamic program instead. The candidates are the same.
- Lucene's `FuzzyTermsEnum` stops enumerating terms at an edit distance once the kept candidates all score higher than such a term could. That only saves work, since the check on the lowest kept score drops such a term anyway, and Laurus leaves it out. That the suggestions are the same is reasoned from Lucene's source, not checked by running Lucene.
- Lucene enumerates the terms within 1 edit first, and those within `max_edits` only if that keeps too few. For a word no document holds, the second enumeration usually runs, so Laurus enumerates once, within `max_edits`, when both enumerations fix the same prefix (when `min_prefix` is at least `max_edits − 1`, as by default) and the word is shorter than 2^24 bytes. A term within 1 edit scores higher than any term further away, or, for a word of 2 code points, as high and first in term order, so the candidates are the same.
- The default order is `NoisyChannel`, which Lucene does not have; Lucene's default is `Score`. It was chosen by the comparison below (Issue #1944).
- Of Lucene's `StringDistance` measures, Laurus has those that Elasticsearch's `string_distance` selects (see [String Distances](#string-distances)). With one other than the internal one, Lucene skips a candidate whose internal score is at most the lowest score of that distance among those it keeps. Every distance but `DamerauLevenshtein` can score a candidate higher than the internal score does (`Levenshtein` an insertion or a deletion, as it divides by the longer length), so Lucene can then lose a candidate that scores higher than one it keeps, depending on the order of the terms and on `max_inspections`: for "abcdefgh" over "abcdefgg" and "abcdefhg", with one candidate kept, Jaro-Winkler, and "abcdefgg" first, Lucene keeps "abcdefgg" (0.975) over "abcdefhg" (0.983), as reasoned from Lucene's source, not checked by running Lucene. Laurus compares the distance's scores, so it keeps the candidates that score highest whatever the order. It also enumerates the terms twice, as Lucene does, for a distance other than `Internal` and `DamerauLevenshtein`, as the single enumeration above relies on the internal scores (Issue #1994).
- Of the comparators, Lucene takes any; Laurus offers its two built-in ones and `NoisyChannel`.
- A `num_sug` or `max_inspections` of 0 gives no suggestions, where Lucene fails with an exception.

### How the Orderings Compare

`laurus/examples/spelling_ranking_eval.rs` (Issue #1944) measures how often an ordering puts a correction first, on two sets of misspellings, Wikipedia's list of common misspellings and the Webis Query Spelling Corpus 2017 (`./scripts/fetch-spelling-eval.sh`), against an index of the first million MS MARCO passages (`./scripts/fetch-msmarco.sh`). Every ordering orders the same candidates, up to 25 from the checker with the default settings. Besides `Score` and `Frequency`, it measures the single-word score of Elasticsearch's phrase suggester, the score times `(freq + 1) / (docs + 1)`, and a noisy-channel score, `ln((freq + 1) / (docs + 1)) + edits × ln p`.

The share of pairs whose correction is ranked first, on the evaluation half (2,081 Wikipedia and 1,802 Webis pairs), over the pairs whose correction the index holds, with `p` 0.003:

| Set | Mode | `Score` | `Frequency` | Elasticsearch's score | Noisy channel |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Wikipedia | `WhenNotInIndex` | 56.6% | 40.4% | 41.9% | 59.1% |
| Wikipedia | `MorePopular` | 82.6% | 60.5% | 62.6% | 85.6% |
| Webis | `WhenNotInIndex` | 22.8% | 14.7% | 15.4% | 24.0% |
| Webis | `MorePopular` | 45.8% | 29.4% | 31.2% | 48.0% |

The noisy-channel score ranks a correction first more often than `Score` in all four, by 1.2 to 3.1 points, with 95% bootstrap intervals above zero, and is the default order, `NoisyChannel`. As a caller gets five suggestions in that order, from a queue of 25 candidates, where the comparison reordered the best 25 of a queue of 125, it ranks the correction first for 59.2%, 85.7%, 24.0% and 48.1% of the pairs, within 0.1 point of the table. Weighting by frequency, as `Frequency` and Elasticsearch's single-word score do, ranks it first less often. In `WhenNotInIndex`, a correction is among the candidates for only 32% of the Webis pairs: MS MARCO holds 64% of their misspellings, and that mode suggests nothing for a word the index holds.

### How the Distances Compare

With `--distance`, the same tool scores the candidates by another [string distance](#string-distances) and compares a caller's five suggestions with those of the internal distance on the same pairs (Issue #1994). The share of pairs whose correction comes first, on the evaluation half, over the pairs whose correction the index holds, and the difference from `Internal` in points with its 95% bootstrap interval:

| Set | Mode | Order | `Internal` | `Levenshtein` | `JaroWinkler` | `NGram` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Wikipedia | `WhenNotInIndex` | `Score` | 56.6% | −3.1 [−4.4, −1.8] | −15.1 [−17.0, −13.2] | −11.6 [−13.0, −9.9] |
| Wikipedia | `MorePopular` | `Score` | 82.6% | −4.4 [−6.0, −2.8] | −21.3 [−23.5, −19.1] | −17.0 [−18.9, −15.3] |
| Webis | `WhenNotInIndex` | `Score` | 22.9% | −1.0 [−2.4, +0.3] | −6.7 [−8.3, −5.2] | −8.5 [−9.8, −7.1] |
| Webis | `MorePopular` | `Score` | 45.9% | +0.0 [−1.9, +1.7] | −7.9 [−10.3, −5.9] | −14.0 [−16.0, −12.1] |
| Wikipedia | `WhenNotInIndex` | `NoisyChannel` | 59.2% | −0.2 [−0.4, −0.0] | +0.0 [−0.1, +0.1] | −0.2 [−0.5, −0.0] |
| Wikipedia | `MorePopular` | `NoisyChannel` | 85.7% | −0.2 [−0.4, −0.0] | +0.0 [−0.1, +0.1] | −0.2 [−0.5, −0.0] |
| Webis | `WhenNotInIndex` | `NoisyChannel` | 24.0% | −0.1 [−0.3, +0.2] | −0.2 [−0.5, +0.1] | −0.1 [−0.3, +0.1] |
| Webis | `MorePopular` | `NoisyChannel` | 48.1% | +0.0 [−0.2, +0.3] | −0.1 [−0.4, +0.2] | −0.2 [−0.5, +0.1] |

`DamerauLevenshtein` gives the same suggestions as `Internal` in every row. Ordered by `Score`, Jaro-Winkler and the n-gram, which score the characters two words share (and Jaro-Winkler their common prefix) rather than the edits between them, put the correction first less often than the internal distance, by 7 to 21 points; `Levenshtein` does by 3 to 4 points on Wikipedia, and on Webis by no difference its intervals can tell from zero. Ordered by `NoisyChannel`, which orders by the edits and the document frequency, a distance only changes which candidates are kept and the order of the ties, and none moves by more than 0.2 points. The default stays `Internal`.

## Suggestions for a Text

`Engine::suggest` suggests corrections for each word of a text from the terms of a Text field, as Elasticsearch's term suggester does. The text is analyzed with the field's analyzer, and each token gets the suggestions `DirectSpellChecker` gives for it. All tokens are checked on one snapshot of the index, the one searches see. The server offers it as the gRPC [`Suggest`](../laurus-server/grpc_api.md#suggest) call and the HTTP gateway's [`POST /v1/suggest`](../laurus-server/http_gateway.md#spelling-suggestions), the CLI as [`laurus suggest`](../laurus-cli/commands.md#suggest), MCP as the [`suggest`](../laurus-mcp/tools.md#suggest) tool, and the [Python](../laurus-python/api_reference.md#spelling-suggestions), [Node.js](../laurus-nodejs/api_reference.md#spelling-suggestions), [Ruby](../laurus-ruby/api_reference.md#spelling-suggestions), [PHP](../laurus-php/api_reference.md#spelling-suggestions) and [WASM](../laurus-wasm/api_reference.md#suggestfield-text-options) bindings as their index's `suggest`, each with the settings below.

```rust
use laurus::storage::memory::MemoryStorageConfig;
use laurus::{
    Document, Engine, FieldOption, Schema, StorageConfig, StorageFactory, SuggestRequest,
    TextOption,
};

let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
let schema = Schema::builder()
    .add_field("title", FieldOption::Text(TextOption::default()))
    .build();
let engine = Engine::new(storage, schema).await?;
for (id, title) in [("1", "search engine"), ("2", "search index")] {
    let doc = Document::builder().add_text("title", title).build();
    engine.put_document(id, doc).await?;
}
engine.commit().await?;

let response = engine.suggest(SuggestRequest::new("title", "serch engne"))?;
let serch = &response.tokens[0];
assert_eq!(
    (serch.token.as_str(), serch.start_offset, serch.end_offset),
    ("serch", 0, 5)
);
assert_eq!(serch.words[0].string, "search");
assert_eq!(response.tokens[1].words[0].string, "engine");
```

### The Request

`SuggestRequest::new(field, text)` takes the field and the text; the other settings have setters of the same names.

| `SuggestRequest` field | Default | Elasticsearch | Description |
| :--- | :--- | :--- | :--- |
| `field` | — | `field` | The Text field whose terms are suggested, and whose analyzer analyzes the text |
| `text` | — | `text` | The text to correct |
| `num_sug` | `5` | `size` | The most suggestions per token, 1 or more |
| `suggest_mode` | `WhenNotInIndex` | `suggest_mode` | When a token gets suggestions (see [Suggest Modes](#suggest-modes)) |
| `max_edits`, `min_prefix`, `max_inspections`, `accuracy`, `threshold_frequency`, `min_query_length`, `max_query_length`, `max_query_frequency`, `comparator`, `string_distance` | as `DirectSpellChecker` | see [Settings](#settings) | The checker's settings, with its names and defaults |

`max_query_length` is an `Option`: `None`, the default, sets no limit, and `.max_query_length(n)` sets one. The checker's setters check the settings; besides, `num_sug` and `max_inspections` must be 1 or more, and `accuracy`, `threshold_frequency` and `max_query_frequency` must be finite. The tokens are not lowercased again, since the field's analyzer has analyzed them, as in Elasticsearch.

### The Response

`SuggestResponse::tokens` holds one `TermSuggestions` per token, in the order the analyzer gives them:

| `TermSuggestions` field | Description |
| :--- | :--- |
| `field` | The field |
| `token` | The token, as analyzed |
| `start_offset`, `end_offset` | The token's byte offsets in the text, in UTF-8, as the analyzer gives them. Past a char filter that changes the text's length, they need not fall on a character boundary |
| `words` | The suggestions, best first: each its word (`string`), score and document frequency (`freq`); none if the token has none |

Every token the analyzer gives is listed, one with no suggestions too, as in Elasticsearch. So are tokens the analyzer stacks at one position, and tokens a stop filter marks stopped but keeps (`StopFilter::remove_stopped(false)`), since the index keeps them as terms. A token is never its own suggestion. An empty text, or one the analyzer gives no tokens for, gives none.

### Errors

`Engine::suggest` returns `InvalidArgument` for:

- a field the schema does not have;
- `_id`, whose terms are the document ids;
- a field that is not a Text field, whose terms are not analyzed words (numbers, dates, points, bytes), or which has none (a vector field);
- a Text field with `indexed: false`, which has no terms;
- a `num_sug` or `max_inspections` of 0, or a setting the checker refuses or that is not finite.

## Phrase Suggestions

`Engine::suggest_phrase` suggests corrections of a whole text, as Elasticsearch's phrase suggester does (Issue #2004). Each word's candidates come from a field's terms, as for [`Engine::suggest`](#suggestions-for-a-text), and every combination of them is scored by how likely each word was written for its candidate and how likely the candidates follow each other in the field. So of two candidates the same distance away, the one that fits the next word wins: "atomc bomb" gets "atomic bomb", where the word alone would get the more frequent "atoms". The server offers it as the gRPC [`SuggestPhrase`](../laurus-server/grpc_api.md#suggestphrase) call and the HTTP gateway's [`POST /v1/suggest_phrase`](../laurus-server/http_gateway.md#phrase-suggestions), the CLI as [`laurus suggest-phrase`](../laurus-cli/commands.md#suggest-phrase), MCP as the [`suggest_phrase`](../laurus-mcp/tools.md#suggest_phrase) tool, and the [Python](../laurus-python/api_reference.md#phrase-suggestions), [Node.js](../laurus-nodejs/api_reference.md#phrase-suggestions), [Ruby](../laurus-ruby/api_reference.md#phrase-suggestions), [PHP](../laurus-php/api_reference.md#phrase-suggestions) and [WASM](../laurus-wasm/api_reference.md#suggestphrasefield-text-options) bindings as their index's `suggest_phrase` (`suggestPhrase` in Node.js, PHP and WASM), each with the settings of [The Phrase Request](#the-phrase-request).

The field must be analyzed with a [`shingle`](../laurus-cli/schema_format.md#token-filters) filter that emits unigrams, so that its terms hold the words and their runs of 2 to 3 words with their frequencies. laurus has no `copy_to`: index the text a second time in that field.

```toml
[analyzers.shingles]
tokenizer = { type = "regex" }
token_filters = [
    { type = "lowercase" },
    { type = "shingle", min_shingle_size = 2, max_shingle_size = 3 },
]

[fields.title.Text]

[fields.title_shingles.Text]
analyzer = "shingles"
```

```rust
use laurus::{PhraseSuggestRequest, SuggestMode};

let request = PhraseSuggestRequest::new("title_shingles", "noble prize")
    .suggest_mode(SuggestMode::Always)
    .highlight("<em>", "</em>");
let response = engine.suggest_phrase(request)?;
assert_eq!(response.suggestions[0].text, "nobel prize");
assert_eq!(
    response.suggestions[0].highlighted.as_deref(),
    Some("<em>nobel</em> prize")
);
```

### How a Phrase Is Scored

The text is analyzed with the field's analyzer; its shingles, and tokens stacked on another, are left out, so that each word is one position. A word's candidates are the word itself and the suggestions `DirectSpellChecker` gives for it, but for those holding the `separator`, the field's shingles; of the suggestions, the most promising `max(size, 5)` are kept, by the similarity times the candidate's share of the field, as Elasticsearch keeps them. A choice of one candidate per position scores `exp(Σ log10(channel × P))`:

- **Channel:** a kept word scores `real_word_error_likelihood`; a candidate, its similarity to the word (the checker's `string_distance`).
- **Language model:** `P` is the probability of the candidate after the chosen words before it, from the field's total term frequencies: a unigram at the first position or with a gram size of 1, a bigram at the second or with a gram size of 2, a trigram otherwise. A unigram's probability is `(1 + f(w)) / (V + N)`, `V` the field's total term occurrences and `N` its distinct terms, which laurus stores per segment (Issue #2004). With several segments, `N` is the number of documents, as Elasticsearch takes it, since distinct terms do not add up over segments; so the same correction scores differently before and after a merge.
- **Smoothing:** stupid backoff (default, discount 0.4): a bigram the field holds scores its frequency over that of its first word, a trigram over that of its last two words, as Elasticsearch takes them, and an n-gram it lacks 0.4 times the next lower order; Laplace (alpha 0.5): alpha is added to every frequency, a trigram's again over its last two words; linear interpolation: the three orders weighted by lambdas that sum to 1.

Every choice that changes at most `max_errors` words is scored, and those that score above `confidence` times the text as written are returned, best first. The search stops with an error past 10,000,000 steps, asking for a lower `max_errors` or `token_limit`, as Elasticsearch does.

### The Phrase Request

| `PhraseSuggestRequest` field | Default | Elasticsearch | Description |
| :--- | :--- | :--- | :--- |
| `field` | — | `field` | The Text field of shingles, whose terms give the candidates and the n-grams |
| `text` | — | `text` | The text to correct |
| `size` | `5` | `size` | The most suggestions, 1 to 100 |
| `gram_size` | the field's shingle filter's `max_shingle_size`, else `1` | `gram_size` | The largest n-gram scored. laurus reads it from the schema's analyzer of the field |
| `real_word_error_likelihood` | `0.95` | `real_word_error_likelihood` | The channel score of a kept word, above 0 |
| `confidence` | `1.0` | `confidence` | A suggestion must score above the text as written times this; `0` returns the best whatever they score |
| `max_errors` | `0.5` | `max_errors` | The most words changed: a number from 1, a share of the words below, at least 1. Elasticsearch's docs say 1.0; its code says 0.5 |
| `separator` | `" "` | `separator` | What joins an n-gram's words in the field's terms: set it to the shingle filter's `token_separator`, which laurus does not read from the schema |
| `token_limit` | `10` | `token_limit` | A text of this many words or more gets no suggestion, 1 to 1000 |
| `smoothing` | stupid backoff, 0.4 | `smoothing` | `Smoothing::StupidBackoff { discount }`, `Laplace { alpha }` or `LinearInterpolation { trigram_lambda, bigram_lambda, unigram_lambda }` |
| `highlight` | none | `highlight` | `.highlight(pre_tag, post_tag)` wraps each run of changed words |
| `num_sug` | `5` | the direct generator's `size` | The most candidates per word |
| `suggest_mode` | `WhenNotInIndex` | `suggest_mode` (`missing`) | When a word gets candidates. A word the field holds gets none in `WhenNotInIndex`, so a real-word error ("noble" for "nobel") needs `Always` |
| `comparator` | `Score` | `sort` (`score`) | The order of a word's candidates before the most promising are kept |
| `readings` | `false` | — | Also offer each word the terms of the field that read as it does ([Reading Candidates](#reading-candidates)); the field must record readings |
| `max_edits`, `min_prefix`, `max_inspections`, `accuracy`, `threshold_frequency`, `min_query_length`, `max_query_length`, `max_query_frequency`, `string_distance` | as `DirectSpellChecker` | the direct generator's settings | See [Settings](#settings); `min_query_length` is Elasticsearch's `min_word_length`, `threshold_frequency` its `min_doc_freq`, `max_query_frequency` its `max_term_freq` |

### The Phrase Response

`PhraseSuggestResponse::suggestions` holds the suggestions, best first, and of one score the earlier text first. Each `PhraseSuggestion` has `text` (the analyzed words, joined by spaces), `highlighted` (when the request asked for it) and `score`. A text of no words, of `token_limit` words or more, or of a field with no terms gets none.

`Engine::suggest_phrase` returns `InvalidArgument` for the fields `Engine::suggest` refuses ([Errors](#errors)), for a `size` outside 1 to 100, a `num_sug` or `gram_size` of 0, a `token_limit` outside 1 to 1000, a `real_word_error_likelihood` or `max_errors` that is not finite and above 0, a `confidence` that is not finite and at least 0, an empty `separator`, a refused smoothing or checker setting, `readings` on a field that records no readings, more words than the engine's `max_suggest_tokens`, and a search past 10,000,000 steps.

### Differences from Elasticsearch

- One candidate generator, on the suggest field itself; no `direct_generator` list, `pre_filter` or `post_filter`. A synonym the analyzer stacks is left out, where Elasticsearch adds it as a candidate.
- A term holding the `separator`, a shingle, is no candidate for a word, which is one position; Elasticsearch's generator draws from every term of its field, shingles among them.
- No `collate`: [Spell Correction in a Search](#spell-correction-in-a-search) searches its corrections already.
- `readings`, the terms that read as a word does ([Reading Candidates](#reading-candidates)), is laurus's own; Elasticsearch has no such generator.
- In `MorePopular`, the candidates are those of [Suggest Modes](#suggest-modes), more documents holding them than the word, without Elasticsearch's further threshold that grows with the word's document frequency.
- Linear interpolation looks the trigram up in the text's order; Elasticsearch joins it in reverse order, which a field of shingles rarely holds.
- No shards: the statistics are the index's, and there is no merge of shards' suggestions.

### How Often the Correction Is Found

`spelling_ranking_eval --phrase` reads the Webis queries of two words or more whose correction has as many words, each replaced or kept (4,983 queries after the analyzer), over the first million MS MARCO passages in one field analyzed with shingles of 2 to 3 words. It compares how often the first suggestion is a correction against the first collation a search's spell correction tries (each word's best suggestion), taken from the same passages in a field of the standard analyzer, with 95% intervals:

| Queries | First collation | `suggest_phrase`, `WhenNotInIndex` | `suggest_phrase`, `Always` |
| :--- | ---: | ---: | ---: |
| All (4,983) | 16.3% [15.3, 17.4] | 17.2% [16.1, 18.2] | 30.6% [29.3, 31.8] |
| Correctable (4,584) | 17.7% [16.6, 18.8] | 18.6% [17.5, 19.7] | 33.1% [31.8, 34.4] |

A query is correctable when the field of shingles holds every word of one of its corrections. In `Always`, the phrase suggester finds the correction 14.3 points more often than the first collation (95% interval [12.9, 15.7]): many of these errors are real words, which the next word tells apart. In `WhenNotInIndex` it finds it 0.9 points more often [0.3, 1.5]. A call took 20 µs (median) in `WhenNotInIndex` and 30 ms in `Always` (90th percentile 56 ms, at most 129 ms), in one thread on evo-x2 (AMD Ryzen AI Max+ 395), over two runs whose medians and 90th percentiles agreed within 1 ms, with a load average of 2.2 to 4.7 and no other build running. Over 20,000 passages instead, the phrase suggester did worse than the first collation (21.5% in `WhenNotInIndex` and 14.1% in `Always`, against 25.3%): its n-grams are too sparse there.

The field of shingles is large: over a million passages, the index with it was 5.7 times as large (4.2 GB against 0.7 GB) and took 10.6 times as long to build (Phase 0 of Issue #2004). A field of 2-word shingles, or a sample of the documents, costs less.

## Spell Correction in a Search

A search corrects the spelling of its query when its request asks for it with `SearchRequest::spell_correction` and the search finds few documents. It follows Solr's spell-check component with collation:

1. The query is searched as written. To decide, it counts its matches exactly as far as the correction's thresholds need, whatever `track_total_hits` asks; the response still reports the total that `track_total_hits` asks for.
2. If its total is below `suggest_below` (by default, 10), each word of the query string is analyzed as the query parser analyzes it, and `DirectSpellChecker` suggests corrections for each token from the terms of its field, all from one snapshot of the index.
3. The tokens' suggestions replace the tokens in the query string, giving collations: first the best suggestion of each token, then the other combinations of the suggestions, best first (see [Which Collations Are Tried](#which-collations-are-tried)).
4. The collations are searched in that order, up to `max_collation_tries` of them, until `max_collations` of them find documents. One that finds none is dropped. If the query as written found fewer than `replace_below` documents (by default 0, so never), the response's results and total are those of the first collation found. Otherwise they are the query's own, as in Solr and Elasticsearch, and the collations are "did you mean" suggestions.

With the defaults, `max_collations` 1 and `max_collation_tries` 1, the best suggestion of each token gives the one collation, which is searched once.

```rust
use laurus::storage::memory::MemoryStorageConfig;
use laurus::{
    Document, Engine, FieldOption, Schema, SearchRequestBuilder, SpellCorrection,
    StorageConfig, StorageFactory, TextOption,
};

let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
let schema = Schema::builder()
    .add_field("title", FieldOption::Text(TextOption::default()))
    .add_default_field("title")
    .build();
let engine = Engine::new(storage, schema).await?;
for (id, title) in [("1", "search engine"), ("2", "search index")] {
    let doc = Document::builder().add_text("title", title).build();
    engine.put_document(id, doc).await?;
}
engine.commit().await?;

let request = SearchRequestBuilder::new()
    .query_dsl("serch engne")
    .spell_correction(SpellCorrection::new().replace_below(1))
    .build();
let response = engine.search(request).await?;
let correction = response.spell_correction.unwrap();
assert_eq!(correction.collations[0].query, "search engine");
assert!(correction.replaced);
assert_eq!(response.results.len(), 2);
```

The query must be a query string: a [Query DSL](../concepts/query_dsl.md) string (`SearchQuery::Dsl`, or `DslWithVectors` with its vectors), or a lexical `LexicalSearchQuery::Dsl`, alone or in a hybrid query. Its words are read with the lexical grammar from the query string itself, so that their byte offsets are the string's. The correction checks the plain terms and phrases of the query, each in its field, and a term with no field in `field`, or else the schema's first default field. It does not check a term under `-` or `NOT`, a fuzzy, wildcard, range or geo value, a term or phrase with an escape, or a word on a field that is not an indexed Text field, such as a vector clause. A suggestion that the grammar would read differently in place of the word, such as one with a `:` in a plain term, is never put in its place; the word's next suggestion is. The collation of a hybrid query keeps its vectors.

The suggestions and the tries stop at the search's time limit or cancellation (see `Engine::search_with`), and the search then fails with `DeadlineExceeded` or `OperationCancelled`. A search that allows partial results keeps what it found instead, and starts no try after the cut (see [Partial results](engine.md#partial-results)). A collation that the parser cannot read, or whose search fails otherwise, is dropped and logged, and uses up its try.

### Which Collations Are Tried

A collation takes one suggestion for each token, from those that can be put in its place, in the order of `comparator`. In `Always`, a word the index holds is its own first suggestion, which keeps it. A combination's rank is the sum of the places of its suggestions among those, 0 for the best, as in Solr: the best suggestion of each token ranks 0, and one token's second suggestion with the others' best ranks 1. Of two combinations of one rank, the one whose earlier tokens keep their better suggestions comes first. The combinations are taken best first, without enumerating the others, so no limit on how many are considered is needed.

Every combination taken uses up one of the `max_collation_tries` tries. One that leaves the query string as it is (in `Always`, the one of the tokens' own words) or spells a string taken before (two adjacent tokens with no space between them can spell one string two ways) is not searched. Each other is searched for a single hit, counting its matches as `track_total_hits` asks but at least one, so that a collation that finds documents is kept whatever page the request asks for. While the results may still be replaced, a collation is searched with the request's settings instead, so that the first one found gives the results. The tries stop once `max_collations` collations have found documents.

The collation of a hybrid query that unites its two parts (`HybridMode::Union`, the default) is tried on its words alone, its lexical part, since its vector part finds documents whatever the words: a collation whose words find no document is dropped, and its total is that of its words. Its try embeds nothing. The first collation found is searched once more as the hybrid query when it may replace the results, embedding its vector clauses again, and replaces them only if that search finds documents too, which it does unless it is cut. A hybrid query that intersects its parts (`HybridMode::Intersection`, as a `+` before a vector clause of the query string makes it) finds only documents that its words find too, so its collations are tried as the hybrid query, each embedding its vector clauses.

More combinations need more than one suggestion for a token: with `num_sug` 1 outside `Always`, there is only one. Each try is a search, so the engine bounds the tries a request may ask for with `QueryLimits::max_collation_tries` (100 by default; see [Query limits](engine.md#query-limits)).

The server takes the option as `spell_correction` of the gRPC
[`Search`](../laurus-server/grpc_api.md#spellcorrectionparams) and
`SearchBatch` calls and of the HTTP gateway's
[`POST /v1/search`](../laurus-server/http_gateway.md#search-with-spell-correction)
and `/v1/search/batch`, but not of a streamed search, which has no place
for what the correction found; MCP as the `spell_correction` of the
[`search`](../laurus-mcp/tools.md#spell-correction-example) and
`search_batch` tools; the CLI as
[`laurus search --spell-correction`](../laurus-cli/commands.md#spell-correction);
and the [Python](../laurus-python/api_reference.md#spell-correction),
[Node.js](../laurus-nodejs/api_reference.md#spell-correction),
[Ruby](../laurus-ruby/api_reference.md#spell-correction),
[PHP](../laurus-php/api_reference.md#spell-correction) and
[WASM](../laurus-wasm/api_reference.md#spell-correction) bindings as an
option of their search, with the keys in camelCase in Node.js and WASM.
Each takes the settings below, with their names and defaults,
`language_model` among them
([Ordering by a Language Model](#ordering-by-a-language-model)).

### Word Breaks

`break_words` and `combine_words` (Issue #1998) also correct a word written as two or two written as one, as Solr's `WordBreakSolrSpellChecker` does with `breakWords` and `combineWords` beside the usual checker. Both are off by default. gRPC, the HTTP gateway, MCP, the CLI and the Python, Ruby and PHP bindings take them by these names, and the Node.js and WASM bindings as `breakWords` and `combineWords`.

- **Breaks:** a token is split where both parts are terms of its field, "icecream" into "ice cream", and the split is put among the token's suggestions one by one after each of the checker's, as Solr interleaves two dictionaries, up to `num_sug`. Its frequency is the larger of the parts', and its score the checker's `string_distance` between the token and the parts with a space between them.
- **Joins:** two adjacent tokens are joined where the joined word is a term of their field, "ice cream" into "icecream". Each join is an entry of its own in `suggestions`, after the tokens': its token is the two with a space between them, its offsets span them, and its one suggestion is the joined word. At most `num_sug` joins are reported for the whole query, as Solr's `spellcheck.count` bounds them.
- **Which words are joined:** two tokens of one term or one phrase with no letter or digit between them (`ice-cream`, `"ice cream"`), or two plain terms written with the same field name and `+`, with only whitespace between them and no boost after the second (`ice cream`, `title:ice title:cream`, `+ice +cream`). Not two words with an operator, a parenthesis, a quote or a boost between them (`ice AND cream`, `(ice) cream`, `ice^2 cream`), with a boost after the second (`ice cream^2`), written with different prefixes (`ice title:cream`, `+ice cream`), or with a stop word the analyzer dropped between them (`"choco the late"`).
- **The settings are Lucene's defaults, fixed:** a word is split into two parts and two words are joined (Lucene's `maxChanges` 1); each part is at least one code point long and a joined word at most 20; each part and joined word must be in at least one document; at most 1,000 split points of a word are examined; splits are ordered by the larger part frequency, then by the shorter left part. The `suggest_mode` applies as in Lucene: in `WhenNotInIndex` a word the field holds is not split and two words are joined only if the field lacks one of them; in `MorePopular` each part, or the joined word, must be in at least as many documents as the word, or as the more frequent of the two.

In a collation, a split put in a plain term is written as a phrase, keeping the clause's field, `+` and boost: `title:icecream` becomes `title:"ice cream"`, and `icecream^2` becomes `"ice cream"^2`; in a phrase, the space is put in. A split of a token that is not the whole of its term (one of the two of `x-icecream`) is not put in. A join replaces both of its tokens: `title:ice title:cream` becomes `title:icecream`. The `Correction` of a split names the token and the parts (`icecream` to `ice cream`), and that of a join the two tokens and the joined word (`ice cream` to `icecream`), as Solr's `misspellingsAndCorrections` reports them.

The ranking is Solr's. A collation never uses a join together with a suggestion for one of its tokens. For each set of joins that do not overlap, the other tokens' combinations are ranked as above, a join counting 0, and the combinations of all the sets are taken by rank, then by set: the empty set first, then by the positions of their joins, a set before its extensions. So of one rank the collation with no join comes first, as in Solr. When no token can change (none has a suggestion, or in `Always` each keeps its own word), the empty set gives no combination, so that a join does not wait behind the query left as it is. The tries bound the sets too: with `max_collation_tries` 1, only the best combination of all is tried.

`laurus::spelling::WordBreakSpellChecker` makes the splits and joins of words from a reader's terms, for a caller that corrects words itself.

**How often the correction is found.** `spelling_ranking_eval --word-breaks` measures `WordBreakSpellChecker` on the pairs of the two sets of [How the Orderings Compare](#how-the-orderings-compare) that only a split or a join corrects, changing nothing but the spaces, over the first million MS MARCO passages, with `num_sug` 5. Thirty Webis corrections into three or more words are left out; of the Wikipedia list's 28 splits, 10 are left after the analyzer (a part such as "a" in "alot" is a stop word).

| Set | Kind | Pairs | Correctable | Misspelling in the index | `WhenNotInIndex` top-1 | `Always` top-1 | `Always` top-5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wikipedia | split | 10 | 10 | 4 | 60.0% [30.0, 90.0] | 100% | 100% |
| Webis | split | 286 | 281 | 156 | 43.4% [37.7, 49.1] | 94.3% [91.5, 96.8] | 100% |
| Webis | join | 664 | 534 | 651 | 0.7% [0.2, 1.5] | 100% | 100% |

A pair is correctable when the index holds its parts, or its joined word; the shares are of those pairs, with 95% intervals. In `WhenNotInIndex`, a word the index holds is not split, and two words the index both holds are not joined, which is so for 651 of the 664 joins: words written apart by mistake are mostly words in their own right ("pick up" for "pickup"). So with the default mode a join is rarely suggested. In `Always`, a join is found whenever the index holds the joined word, its only candidate.

### Ordering by a Language Model

`language_model` (Issue #2004) orders the collations to try by the score of an n-gram language model over a field of shingles, as [Phrase Suggestions](#phrase-suggestions) scores a text, instead of Solr's rank: of two suggestions for a word, the one the next word fits is tried first. `None`, the default, keeps Solr's order. gRPC, the HTTP gateway, MCP, the CLI and the Python, Ruby and PHP bindings take it as the spell correction's `language_model`, and the Node.js and WASM bindings as its `languageModel`, an object with the fields of the table below (in camelCase in Node.js and WASM).

```rust
use laurus::{CollationLanguageModel, SearchRequestBuilder, SpellCorrection};

// The index holds "ball game" once and "bell tower" three times, in `body`,
// the default field, and in `body_shingles`, a field of shingles. "bell" is
// more frequent, so the checker suggests it first for "bxll".
let correction = SpellCorrection::new()
    .num_sug(2)
    .max_collations(2)
    .max_collation_tries(2)
    .language_model(CollationLanguageModel::new("body_shingles"));
let request = SearchRequestBuilder::new()
    .query_dsl("bxll game")
    .spell_correction(correction)
    .build();
let response = engine.search(request).await?;
let collations = response.spell_correction.unwrap().collations;
assert_eq!(collations[0].query, "ball game");
assert_eq!(collations[1].query, "bell game");
```

- **The phrase:** the query's tokens, in the order of the query string and whatever their fields, are one phrase; a token stacked on another (a synonym) is left out. A token's choices are the suggestions that can be put in its place and the token as written, always; a token with no suggestion is kept. A split is two words of the phrase, and a join one word in place of its two tokens.
- **The score:** each position scores its channel, the suggestion's `score` (its string similarity to the token, the checker's `string_distance`) or `real_word_error_likelihood` for the token as written, times the probability of its words after the words before them, from the total frequencies of the n-grams in the model's `field`, as [How a Phrase Is Scored](#how-a-phrase-is-scored) describes. A combination scores `exp(Σ log10(channel × P))`.
- **Which combinations:** every combination that changes at most `max_errors` words, by default any number, and at least one. The query as written is not ranked and uses up no try, since the correction runs because it found few documents; with the model's `confidence`, a combination is kept only when it scores above the query as written times it ([Reading Candidates](#reading-candidates)). A join counts as one change. The combinations are taken by score, best first; of one score, by Solr's rank, the token as written counting as its last suggestion (its first in `Always`, for a word the index holds), then by set of joins, then by their choices, so that the order is the same on every run. Each uses up one of the `max_collation_tries` tries, and one that spells a string taken before is not searched, as above.
- **The bound:** once `max_collation_tries` combinations are kept, a branch that cannot beat the weakest of them, even with the best channel score at each word left, is not followed. That loses nothing, as no n-gram of a field of shingles that emits unigrams is more probable than 1. At most 10,000,000 positions (`laurus::spelling::phrase::MAX_STEPS`) are scored; past it, the best of those scored are tried and a warning is logged, rather than the search failing, as a collation that cannot be searched is dropped and logged. Without `max_errors`, a query of many words, each with several suggestions, can reach it; `max_errors` bounds the combinations.
- **The field:** `field` must be an indexed Text field analyzed with a shingle filter that emits unigrams, from the same tokenizer and filters as the query's fields, so that its words are theirs. A field with no terms leaves Solr's order. `gram_size` defaults to the shingle filter's `max_shingle_size`, and `separator` must match its `token_separator`.

| `CollationLanguageModel` field | Default | Elasticsearch's phrase suggester | Description |
| :--- | :--- | :--- | :--- |
| `field` | — | `field` | The Text field of shingles whose n-grams are counted |
| `smoothing` | stupid backoff, 0.4 | `smoothing` | As in [The Phrase Request](#the-phrase-request) |
| `real_word_error_likelihood` | `0.95` | `real_word_error_likelihood` | The channel score of a token kept as written, above 0 |
| `max_errors` | `None`: every word | `max_errors` (`0.5`) | The most words a collation changes: a number from 1, a share of the words below, at least 1. With Elasticsearch's 0.5, a query of two misspelled words could change only one |
| `gram_size` | the field's shingle filter's `max_shingle_size`, else `1` | `gram_size` | The largest n-gram scored, at least 1 |
| `separator` | `" "` | `separator` | What joins an n-gram's words in the field's terms: the shingle filter's `token_separator`, which laurus does not read from the schema |
| `confidence` | `None`: no bound; `1` with `readings` | `confidence` (`1.0`) | A collation is tried only when it scores above the query as written times this, as in [The Phrase Request](#the-phrase-request); `0` tries the best whatever they score |

**How often the correction is found.** `spelling_ranking_eval --phrase` also measures the first collation tried with a language model, on the queries and passages of [How Often the Correction Is Found](#how-often-the-correction-is-found): each word's five best suggestions from the field of the standard analyzer and the word as written, ordered by a trigram model over the field of shingles with the defaults. It approximates the engine's order, as it leaves out no suggestion for the grammar. The share of queries whose first collation is a correction, with 95% intervals:

| Queries | Solr's order | Language model, `WhenNotInIndex` | Language model, `Always` |
| :--- | ---: | ---: | ---: |
| All (4,983) | 16.3% [15.3, 17.4] | 16.4% [15.3, 17.3] | 26.9% [25.7, 28.2] |
| Correctable (4,584) | 17.7% [16.6, 18.8] | 17.7% [16.6, 18.7] | 29.1% [27.8, 30.4] |

In `Always`, the language model's first collation is a correction 10.6 points more often than Solr's (95% interval [9.2, 11.9]), and 3.7 points less often than the first suggestion of `suggest_phrase`, whose suggestions come from the field of shingles. In `WhenNotInIndex`, where a word the index holds gets no suggestion, it is as often (+0.0 points [−0.6, +0.7]). Taking the suggestions and ordering them took 0.9 ms (median) in `Always` (90th percentile 1.6 ms, at most 128 ms) and 24 µs in `WhenNotInIndex` (90th percentile 0.29 ms, at most 1.1 ms), in one thread on evo-x2, over two runs, with a load average of 2.2 to 3.9 and no other build running. Over 20,000 passages instead, it did worse than Solr's order (20.5% in `WhenNotInIndex` and 12.5% in `Always`, against 25.3%), as the phrase suggester does: the n-grams of a small field are too sparse to order by.

### Reading Candidates

A Japanese word typed with the wrong kanji for its reading (機会学習 for 機械学習) is a real word, and no closer to the intended one by edit distance than to any other word, so neither suggester finds the correction on its own. With `readings` (Issue #2019), each word also gets the terms of its field that read as it does, from the field's [reading counts](../concepts/schema_and_fields.md#reading-counts):

- **The field** records readings (`readings: true`) with an analyzer that gives them: a Lindera tokenizer with `reading` set (`reading` for IPADIC, `phonological_surface_form` for UniDic). A field of shingles that emits unigrams keeps them on its unigrams, so the language model's field can be the one that records them.
- **The word's reading** is the one the analyzer gives its token in the text or query; a word with none gets no reading candidates. A term goes under a reading when at least 10% of its tokens were read so.
- **The candidates** are offered for a word the field holds too, whatever `suggest_mode` says, and all of them, not cut to `size` or `num_sug`. Each has the channel score of a word kept as written, `real_word_error_likelihood`, so the language model alone decides between the word and the terms that read as it does.
- **Keeping a correct word.** Most such typos are words the field holds, so the word as written must compete: `suggest_phrase` returns only what scores above it times `confidence` (1 by default), and a search's correction with `readings` tries a collation only when it scores above the query as written times the model's `confidence`, 1 unless set. The sums are base-10 logs and the cutoff adds `ln(confidence)`, as in Elasticsearch, so `confidence` c asks for a probability ratio of about c to the power 2.3: 4.9 at 2, 40.7 at 5, 200 at 10.
- **The search's suggestions** still run only when the search finds fewer than `suggest_below` documents; a query with a typo of a real word often finds many, so raise `suggest_below` for it.

gRPC, the HTTP gateway, MCP, the CLI and the Python, Ruby and PHP bindings take `readings`, in a search's spell correction and in a phrase suggest request (`--readings` in the CLI's `suggest-phrase`), and the language model's `confidence` by these names, and the Node.js and WASM bindings likewise in camelCase.

**How often the correction is found.** `reading_correction_eval` (`./scripts/fetch-japanese-reading-eval.sh`) measures it on Japanese Wikipedia and the typo pairs of the Japanese Wikipedia Typo Dataset whose wrong and intended words differ by one token: each pair is the phrase of the typed word and the tokens around it, corrected by `PhraseCorrector` with the default checker and a bigram model, with and without `readings`. Top-1 is the share of pairs whose best correction of the typed word is the intended one, false corrections the share where the intended word, in the correct phrase, is changed:

| `confidence` | Edit distance alone: top-1 | `readings`: top-1 | `readings`: false corrections |
| ---: | ---: | ---: | ---: |
| 1 | 0.0% | 76.3% [75.0, 77.6] | 20.4% [19.2, 21.7] |
| 2 | 0.0% | 64.6% [63.1, 66.0] | 8.8% [7.9, 9.7] |
| 5 | 0.0% | 44.8% [43.3, 46.3] | 1.8% [1.4, 2.2] |
| 10 | 0.0% | 29.7% [28.3, 31.1] | 0.6% [0.4, 0.9] |

The pairs are the 4,168 of JWTD v1's `kanji-conversion` and v2's `kanji-conversion_a` (the same reading) whose intended word the field holds, over the 1,389,467 articles of Hugging Face's `wikimedia/wikipedia` `20231101.ja`, read by IPADIC (`reading`), with 95% intervals. Edit distance alone corrects 1 pair and changes no correct word: with the default `WhenNotInIndex`, a typed word the field holds gets no candidate. With `readings` at the default `confidence` 1, the intended word is the best correction in three pairs out of four, and the correct word is changed in one out of five; a higher `confidence` gives up some of the corrections for fewer false ones. On the 126 pairs of v2's `kanji-conversion_b`, whose typed word reads close to, but not as, the intended one, `readings` corrects none, and changes the correct word in 4.8% at `confidence` 1 and in none from 5.

### Configuration

| `SpellCorrection` field | Default | Solr | Description |
| :--- | :--- | :--- | :--- |
| `field` | `None` | the spell checker's `field` | Where a word with no field is checked: an indexed Text field. `None` takes the schema's first default field |
| `suggest_below` | `10` | `spellcheck.maxResultsForSuggest` | The words get suggestions when the search's total is below this. The total of a hybrid search counts its vector hits too, so a hybrid search whose vector part finds enough documents gets none. Solr asks when the query finds at most `maxResultsForSuggest` documents, and always when it is unset |
| `replace_below` | `0` | — | When the search's total is below this and a collation finds documents, the response's results and total are those of the first collation found |
| `max_collations` | `1` | `spellcheck.maxCollations` | The most collations returned, each one that found documents, at least 1 |
| `max_collation_tries` | `1` | `spellcheck.maxCollationTries` | How many combinations of the suggestions are taken, best first, at least 1 and at most the engine's `QueryLimits::max_collation_tries`; each that changes the query string is searched (see [Which Collations Are Tried](#which-collations-are-tried)) |
| `num_sug` | `1` | `spellcheck.count` | The most suggestions reported per word, at least 1; the collations take them in order. In `Always`, a word the index holds comes first, before these |
| `suggest_mode` | `WhenNotInIndex` | `spellcheck.onlyMorePopular`, `spellcheck.alternativeTermCount` | When a word gets suggestions. In `Always`, a word that the index holds is its own first suggestion, as in Solr, so that a correctly spelled word is kept |
| `break_words` | `false` | `WordBreakSolrSpellChecker`'s `breakWords` | Also suggest splitting a word into two terms of its field ([Word Breaks](#word-breaks)) |
| `combine_words` | `false` | `WordBreakSolrSpellChecker`'s `combineWords` | Also suggest joining two adjacent words into one term of their field ([Word Breaks](#word-breaks)) |
| `language_model` | `None` | — | A `CollationLanguageModel` that orders the collations to try by an n-gram model over a field of shingles ([Ordering by a Language Model](#ordering-by-a-language-model)) |
| `readings` | `false` | — | Also suggest each word of the field the terms that read as it does ([Reading Candidates](#reading-candidates)); needs a `language_model` and a `field` that records readings |
| `max_edits`, `min_prefix`, `max_inspections`, `accuracy`, `threshold_frequency`, `min_query_length`, `max_query_length`, `max_query_frequency`, `comparator`, `string_distance` | `DirectSpellChecker`'s | the spell checker's settings | The checker's [settings](#settings), checked as those of [the request](#the-request) of `Engine::suggest`; lowercasing is turned off, since the tokens are already analyzed |

The search fails with `InvalidArgument`, before anything is searched, for:

- a query that is not a query string: a query object (`LexicalSearchQuery::Obj`) or a vector query;
- a `field` that is not an indexed Text field, as under [Errors](#errors);
- a `max_collations`, `max_collation_tries`, `num_sug` or `max_inspections` of 0, or a setting the checker refuses or that is not finite;
- a `max_collation_tries` above the engine's `QueryLimits::max_collation_tries` (100 by default);
- a `language_model` whose `field` is not an indexed Text field, or whose `real_word_error_likelihood` or `max_errors` is not finite and above 0, `confidence` is not finite and at least 0, `gram_size` is 0, `separator` is empty, or smoothing is refused;
- `readings` without a `language_model`, or with a `field` (or, without one, a first default field) that records no readings.

It also fails with `InvalidArgument` if the query has more words to check than `QueryLimits::max_suggest_tokens` (1,000 by default).

### Results

`SearchResponse::spell_correction` is a `SpellCorrectionResult` when the request asked for a correction, and `None` otherwise.

| `SpellCorrectionResult` field | Description |
| :--- | :--- |
| `suggestions` | For each word checked, in the order of the query: its field, the token as analyzed, its byte offsets in the query string, and its suggestions; then, with `combine_words`, each join of two words ([Word Breaks](#word-breaks)). Empty when the search found enough documents not to ask |
| `collations` | The collations that found documents, best first, at most `max_collations`. Empty when the search found enough documents not to ask, or no collation tried found any |
| `replaced` | Whether the response's results and total are those of the first collation |

| `Collation` field | Description |
| :--- | :--- |
| `query` | The query string with some of its words replaced by their suggestions |
| `total_hits` | Its total, counted as `track_total_hits` asks; `None` when it asks for none. For a union hybrid query, the total of its words alone, which it was tried with |
| `corrections` | The words it replaced, in the order of the query string: each a `Correction` with the token as analyzed (`token`), its byte offsets in the query string (`start_offset`, `end_offset`) and the suggestion put in its place (`word`). The words it kept are not listed |

### Differences from Solr

- Laurus finds the words of a query with the query parser's own grammar, where Solr's `SpellingQueryConverter` uses a regular expression. A term under `-` or `NOT` is not checked, since correcting a word the query excludes cannot find more documents.
- Every collation reported was searched and found documents: `max_collation_tries` is at least 1, where Solr's default, `spellcheck.maxCollationTries` 0, reports collations without searching them. Its default, 1, keeps a correction to one search, or two when a union hybrid collation replaces the results.
- Solr ranks the combinations by the same sum, over all of a token's suggestions, but enumerates them in another order, up to `spellcheck.maxCollationEvaluations` (10,000), and keeps the best it reached; past that limit it never reaches a combination that changes an earlier word, whatever its rank. Laurus takes them best first, with no such limit, and bounds the tries instead (`QueryLimits::max_collation_tries`).
- A collation reports its corrections and its total always, as Solr does with `spellcheck.collateExtendedResults`.
- With `replace_below`, Laurus returns the collation's results. Solr only reports collations.
- With `language_model`, Laurus orders the collations by an n-gram model, as Elasticsearch's phrase suggester scores its suggestions; Solr has no such ordering.
- Word breaks ([Word Breaks](#word-breaks)): Laurus writes a split in a plain term as a phrase, where Solr writes the parts as clauses, each with the token's `+` or `-`, joined by `AND` in parentheses in a query with an explicit operator: Laurus's grammar has no group after a field, and its clauses are optional by default, so the parts as clauses would lose the field or find documents with either word. Laurus joins no words across an operator, where Solr joins `zxcv AND qwtp` into `zxcvqwtp`. Lucene's settings are fixed at their defaults, where Solr takes each (its guide gives `breakWords` and `combineWords` a default of true; its code, false). Of one rank, Solr orders the collations with joins as its greedy split of overlapping corrections meets them; Laurus by the positions of their joins, which agrees with Solr on the cases worked by hand.

## Next Steps

- [Lexical Search](../concepts/search/lexical_search.md) -- full-text search with query types
- [Query DSL](../concepts/query_dsl.md) -- human-readable query syntax
