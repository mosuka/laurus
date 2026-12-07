# Spelling Correction

Laurus has two spelling correctors. `DirectSpellChecker` suggests corrections from the terms the index holds. `SpellingCorrector` corrects query words against a dictionary of its own and provides "Did you mean?" functionality.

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
| `with_comparator` | `Score` | `comparator` | `sort` | The order of the suggestions |

### How Suggestions Are Chosen

1. A word outside the length limits gets no suggestions, nor does a word that more documents hold than `max_query_frequency` allows, nor, in `WhenNotInIndex`, a word that any document holds.
2. The candidates are the field's terms within 1 edit of the word that share its first `min_prefix` code points. If fewer than `num_sug × max_inspections` of them are kept, the terms within `max_edits` edits that share its first `max(min_prefix, max_edits − 1)` code points are added. An edit inserts, deletes or substitutes one code point, or swaps two adjacent ones.
3. A candidate's score is `1 − edits ÷ length`, where the length is the shorter of the two words in code points. A candidate is dropped if it is the word itself, if its score is below `accuracy`, if its document frequency falls short of `threshold_frequency`, or, in `MorePopular`, if it is not above the word's own. Of the rest, the `num_sug × max_inspections` closest are kept.
4. The kept candidates are ordered and cut to `num_sug`. `Score` orders by score, then document frequency, both highest first; `Frequency` orders by document frequency, then score. Words that tie on both are in the order of their UTF-16 code units, as Java compares strings.

A document frequency is summed across segments and counts deleted documents until a merge removes them, as Lucene's `docFreq` does.

### Differences from Lucene

- Lucene intersects a Levenshtein automaton with the terms dictionary. Laurus walks the terms that share the fixed prefix and computes each one's edit distance. The candidates are the same.
- Lucene's `FuzzyTermsEnum` stops enumerating terms at an edit distance once the kept candidates all score higher than such a term could. That only saves work, since the check on the lowest kept score drops such a term anyway, and Laurus leaves it out. That the suggestions are the same is reasoned from Lucene's source, not checked by running Lucene.
- Only Lucene's internal edit distance is ported. Lucene's other `StringDistance` measures, which Elasticsearch's `string_distance` selects, are not. Of the comparators, Lucene takes any; Laurus offers its two built-in ones.
- A `num_sug` or `max_inspections` of 0 gives no suggestions, where Lucene fails with an exception.

## SpellingCorrector

The spelling corrector uses edit distance (Levenshtein distance) combined with word frequency data to suggest corrections. It supports:

- **Word-level suggestions** — correct individual misspelled words
- **Auto-correction** — automatically apply high-confidence corrections
- **"Did you mean?"** — suggest alternative queries to the user
- **Query learning** — improve suggestions by learning from user queries
- **Custom dictionaries** — use your own word lists

## Basic Usage

### SpellingCorrector

```rust
use laurus::spelling::corrector::SpellingCorrector;

// Create a corrector with the built-in English dictionary
let mut corrector = SpellingCorrector::new();

// Correct a query
let result = corrector.correct("programing langauge");

// Check if suggestions are available
if result.has_suggestions() {
    for (word, suggestions) in &result.word_suggestions {
        println!("'{}' -> {:?}", word, suggestions);
    }
}

// Get the best corrected query
if let Some(corrected) = result.query() {
    println!("Corrected: {}", corrected);
}
```

### "Did You Mean?"

The `DidYouMean` wrapper provides a higher-level interface for search UIs:

```rust
use laurus::spelling::corrector::{SpellingCorrector, DidYouMean};

let corrector = SpellingCorrector::new();
let mut did_you_mean = DidYouMean::new(corrector);

if let Some(suggestion) = did_you_mean.suggest("programing") {
    println!("Did you mean: {}?", suggestion);
}
```

## Configuration

Use `CorrectorConfig` to customize behavior:

```rust
use laurus::spelling::corrector::{CorrectorConfig, SpellingCorrector};

let config = CorrectorConfig {
    max_distance: 2,              // Maximum edit distance (default: 2)
    max_suggestions: 5,           // Max suggestions per word (default: 5)
    min_frequency: 1,             // Minimum word frequency threshold (default: 1)
    auto_correct: false,          // Enable auto-correction (default: false)
    auto_correct_threshold: 0.8,  // Confidence threshold for auto-correction (default: 0.8)
    use_index_terms: true,        // Use indexed terms as dictionary (default: true)
    learn_from_queries: true,     // Learn from user queries (default: true)
};
```

### Configuration Options

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `max_distance` | `usize` | `2` | Maximum Levenshtein edit distance for candidate suggestions |
| `max_suggestions` | `usize` | `5` | Maximum number of suggestions returned per word |
| `min_frequency` | `u32` | `1` | Minimum frequency a word must have in the dictionary to be suggested |
| `auto_correct` | `bool` | `false` | When true, automatically apply corrections above the threshold |
| `auto_correct_threshold` | `f64` | `0.8` | Confidence score (0.0–1.0) required for auto-correction |
| `use_index_terms` | `bool` | `true` | Use terms from the search index as dictionary words |
| `learn_from_queries` | `bool` | `true` | Learn new words from user search queries |

## CorrectionResult

The `correct()` method returns a `CorrectionResult` with detailed information:

| Field | Type | Description |
| :--- | :--- | :--- |
| `original` | `String` | The original query string |
| `corrected` | `Option<String>` | The corrected query (if auto-correction was applied) |
| `word_suggestions` | `HashMap<String, Vec<Suggestion>>` | Suggestions grouped by misspelled word |
| `confidence` | `f64` | Overall confidence score (0.0–1.0) |
| `auto_corrected` | `bool` | Whether auto-correction was applied |

### Helper Methods

| Method | Returns | Description |
| :--- | :--- | :--- |
| `has_suggestions()` | `bool` | True if any word has suggestions |
| `best_suggestion()` | `Option<&Suggestion>` | The single highest-scoring suggestion |
| `query()` | `Option<String>` | The corrected query string, if corrections were made |
| `should_show_did_you_mean()` | `bool` | Whether to display a "Did you mean?" prompt |

## Custom Dictionaries

You can provide your own dictionary instead of using the built-in English one:

```rust
use laurus::spelling::corrector::SpellingCorrector;
use laurus::spelling::dictionary::SpellingDictionary;

// Build a custom dictionary
let mut dictionary = SpellingDictionary::new();
dictionary.add_word("elasticsearch", 100);
dictionary.add_word("lucene", 80);
dictionary.add_word("laurus", 90);

let corrector = SpellingCorrector::with_dictionary(dictionary);
```

## Learning from Index Terms

When `use_index_terms` is enabled, the corrector can learn from terms in your search index:

```rust
let mut corrector = SpellingCorrector::new();

// Feed index terms to the corrector
let index_terms = vec!["rust", "programming", "search", "engine"];
corrector.learn_from_terms(&index_terms);
```

This improves suggestion quality by incorporating domain-specific vocabulary.

## Statistics

Monitor the corrector's state with `stats()`:

```rust
let stats = corrector.stats();
println!("Dictionary words: {}", stats.dictionary_words);
println!("Total frequency: {}", stats.dictionary_total_frequency);
println!("Learned queries: {}", stats.queries_learned);
```

## Next Steps

- [Lexical Search](../concepts/search/lexical_search.md) -- full-text search with query types
- [Query DSL](../concepts/query_dsl.md) -- human-readable query syntax
