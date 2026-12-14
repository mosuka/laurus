//! Criterion benchmarks for spelling correction (Issue #598, #1960, #2004).
//!
//! Measures [`DirectSpellChecker::suggest_similar`] through
//! [`LexicalStore::suggest_similar`], which draws the suggestions from the
//! index's own terms, and an [`Engine`] search with a [`SpellCorrection`]
//! that corrects a misspelled query and searches the correction.
//!
//! # Scope
//!
//! - One index of 5,000 documents of 12 words each, drawn from a
//!   deterministic vocabulary of 20,000 made-up words (field `body`, one
//!   segment), built once before timing: a [`LexicalStore`] for the
//!   suggestions, and an [`Engine`] with the same documents for the search.
//! - `suggest_missing_words`: suggestions for 5 misspellings that no document
//!   holds, made by swapping two letters of indexed words
//!   (`Throughput::Elements`).
//! - `search_with_correction`: a two-word misspelled query that finds
//!   nothing, corrected and searched again, its results replaced by the
//!   collation's.
//! - `search_with_language_model`: the same search, its collations ordered
//!   by a language model (Issue #2004) over a second field of the same
//!   texts with shingles of 2 to 3 words, from 5 suggestions per word, in
//!   an engine of its own.
//!
//! # Run
//!
//! ```sh
//! cargo bench --bench spell_correction_bench
//! ```
//!
//! Filter by case:
//!
//! ```sh
//! cargo bench --bench spell_correction_bench -- suggest_missing_words
//! ```
//!
//! Compile-only smoke check:
//!
//! ```sh
//! cargo bench --bench spell_correction_bench --no-run
//! ```
//!
//! See `benches/common.rs` for the suite-wide hygiene rules.

mod common;

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use laurus::lexical::store::LexicalStore;
use laurus::lexical::store::config::LexicalIndexConfig;
use laurus::spelling::{DirectSpellChecker, SuggestMode};
use laurus::{
    CollationLanguageModel, Document, Engine, FieldOption, Schema, SearchRequest,
    SearchRequestBuilder, SpellCorrection, TextOption,
};
use tokio::runtime::Runtime;

const DOCS: usize = 5_000;
const WORDS_PER_DOC: usize = 12;
const VOCABULARY: usize = 20_000;

/// A made-up word of 3 to 5 consonant-vowel syllables, from the LCG state.
fn word(state: &mut u64) -> String {
    const CONSONANTS: &[u8] = b"bcdfghklmnprstvz";
    const VOWELS: &[u8] = b"aeiou";
    let syllables = 3 + (common::lcg_next(state) as usize) % 3;
    let mut word = String::new();
    for _ in 0..syllables {
        let c = CONSONANTS[(common::lcg_next(state) as usize) % CONSONANTS.len()];
        let v = VOWELS[(common::lcg_next(state) as usize) % VOWELS.len()];
        word.push(c as char);
        word.push(v as char);
    }
    word
}

/// The texts of the documents, drawn from the vocabulary.
fn texts() -> Vec<String> {
    let mut state = common::DEFAULT_SEED;
    let mut vocabulary: Vec<String> = (0..VOCABULARY).map(|_| word(&mut state)).collect();
    vocabulary.sort();
    vocabulary.dedup();
    (0..DOCS)
        .map(|_| {
            let words: Vec<&str> = (0..WORDS_PER_DOC)
                .map(|_| {
                    // `lcg_next` is in [0, 1000): scaled before the cast, so
                    // that every word of the vocabulary can be drawn.
                    let at =
                        (common::lcg_next(&mut state) / 1000.0 * vocabulary.len() as f64) as usize;
                    vocabulary[at.min(vocabulary.len() - 1)].as_str()
                })
                .collect();
            words.join(" ")
        })
        .collect()
}

/// The store over `texts`.
fn store(texts: &[String]) -> LexicalStore {
    let store = LexicalStore::new(common::select_storage(), LexicalIndexConfig::default())
        .expect("create the store");
    for (id, text) in (0..).zip(texts) {
        let doc = Document::builder().add_text("body", text.as_str()).build();
        store.upsert_document(id, doc).expect("add a document");
    }
    store.commit().expect("commit");
    store
}

/// An engine over `texts`, `body` its default field.
fn engine(rt: &Runtime, texts: &[String]) -> Engine {
    let schema = Schema::builder()
        .add_field("body", FieldOption::Text(TextOption::default()))
        .add_default_field("body")
        .build();
    rt.block_on(async {
        let engine = Engine::new(common::select_storage(), schema).await?;
        for (id, text) in texts.iter().enumerate() {
            let doc = Document::builder().add_text("body", text.as_str()).build();
            engine.put_document(&format!("doc{id}"), doc).await?;
        }
        engine.commit().await?;
        Ok::<_, laurus::LaurusError>(engine)
    })
    .expect("build the engine")
}

/// An engine over `texts` in `body`, its default field, and in `body_lm`,
/// analyzed with shingles of 2 to 3 words for a language model (Issue
/// #2004).
fn engine_with_shingles(rt: &Runtime, texts: &[String]) -> Engine {
    let schema = Schema::from_toml(
        r#"
default_fields = ["body"]

[analyzers.shingles]
tokenizer = { type = "regex" }
token_filters = [
    { type = "lowercase" },
    { type = "shingle", min_shingle_size = 2, max_shingle_size = 3 },
]

[fields.body.Text]

[fields.body_lm.Text]
analyzer = "shingles"
"#,
    )
    .expect("the schema");
    rt.block_on(async {
        let engine = Engine::new(common::select_storage(), schema).await?;
        for (id, text) in texts.iter().enumerate() {
            let doc = Document::builder()
                .add_text("body", text.as_str())
                .add_text("body_lm", text.as_str())
                .build();
            engine.put_document(&format!("doc{id}"), doc).await?;
        }
        engine.commit().await?;
        Ok::<_, laurus::LaurusError>(engine)
    })
    .expect("build the engine")
}

/// `word` with its third and fourth letters swapped.
fn misspell(word: &str) -> String {
    let mut chars: Vec<char> = word.chars().collect();
    chars.swap(2, 3);
    chars.into_iter().collect()
}

fn bench_spell_correction(c: &mut Criterion) {
    let texts = texts();
    let store = store(&texts);
    let used: Vec<&str> = texts
        .iter()
        .take(5)
        .map(|text| text.split(' ').next().expect("a word"))
        .collect();
    let checker = DirectSpellChecker::default();
    let misspellings: Vec<String> = used.iter().map(|w| misspell(w)).collect();

    // One-time sanity check: each misspelling is absent from the index and
    // gets a suggestion.
    for (misspelled, meant) in misspellings.iter().zip(&used) {
        let suggestions = store
            .suggest_similar(&checker, "body", misspelled, 1, SuggestMode::WhenNotInIndex)
            .expect("suggest");
        assert!(
            !suggestions.is_empty(),
            "no suggestion for {misspelled:?} (meant {meant:?})"
        );
    }

    let mut group = c.benchmark_group("spell_correction");
    group.sample_size(common::SAMPLE_SIZE_FAST);
    group.throughput(Throughput::Elements(misspellings.len() as u64));
    group.bench_function("suggest_missing_words", |b| {
        b.iter(|| {
            for misspelled in &misspellings {
                let suggestions = store
                    .suggest_similar(
                        &checker,
                        "body",
                        black_box(misspelled),
                        1,
                        SuggestMode::WhenNotInIndex,
                    )
                    .expect("suggest");
                black_box(suggestions);
            }
        });
    });
    group.finish();

    let rt = Runtime::new().expect("a runtime");
    let engine = engine(&rt, &texts);
    let query = format!("{} {}", misspellings[0], misspellings[1]);
    let request = |query: &str| -> SearchRequest {
        SearchRequestBuilder::new()
            .query_dsl(query)
            .spell_correction(SpellCorrection::new().replace_below(1))
            .build()
    };
    let response = rt.block_on(engine.search(request(&query))).expect("search");
    assert!(
        response
            .spell_correction
            .as_ref()
            .is_some_and(|correction| correction.replaced),
        "the misspelled query {query:?} was not corrected"
    );

    let mut group = c.benchmark_group("spell_correction");
    group.sample_size(common::SAMPLE_SIZE_FAST);
    group.bench_function("search_with_correction", |b| {
        b.iter(|| {
            let response = rt
                .block_on(engine.search(request(black_box(&query))))
                .expect("search");
            black_box(response);
        });
    });
    group.finish();

    // Issue #2004: the same search, its collations ordered by a language
    // model over the texts' n-grams.
    let modeled = engine_with_shingles(&rt, &texts);
    let modeled_request = |query: &str| -> SearchRequest {
        SearchRequestBuilder::new()
            .query_dsl(query)
            .spell_correction(
                SpellCorrection::new()
                    .replace_below(1)
                    .num_sug(5)
                    .language_model(CollationLanguageModel::new("body_lm")),
            )
            .build()
    };
    let response = rt
        .block_on(modeled.search(modeled_request(&query)))
        .expect("search");
    assert!(
        response
            .spell_correction
            .as_ref()
            .is_some_and(|correction| correction.replaced),
        "the misspelled query {query:?} was not corrected with the language model"
    );

    let mut group = c.benchmark_group("spell_correction");
    group.sample_size(common::SAMPLE_SIZE_FAST);
    group.bench_function("search_with_language_model", |b| {
        b.iter(|| {
            let response = rt
                .block_on(modeled.search(modeled_request(black_box(&query))))
                .expect("search");
            black_box(response);
        });
    });
    group.finish();
}

criterion_group!(benches, bench_spell_correction);
criterion_main!(benches);
