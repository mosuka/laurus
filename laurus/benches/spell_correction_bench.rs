//! Criterion benchmarks for spelling correction (Issue #598).
//!
//! Measures [`DirectSpellChecker::suggest_similar`] through
//! [`LexicalStore::suggest_similar`], which draws the suggestions from the
//! index's own terms, and a [`SpellCorrectedSearchEngine`] search that
//! corrects a misspelled query and searches the correction.
//!
//! # Scope
//!
//! - One index of 5,000 documents of 12 words each, drawn from a
//!   deterministic vocabulary of 20,000 made-up words (field `body`, one
//!   segment), built once before timing.
//! - `suggest_missing_words`: suggestions for 5 misspellings that no document
//!   holds, made by swapping two letters of indexed words
//!   (`Throughput::Elements`).
//! - `search_with_correction`: a two-word misspelled query that finds
//!   nothing, corrected and searched again.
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
use laurus::Document;
use laurus::lexical::search::features::spell_correct::SpellCorrectedSearchEngine;
use laurus::lexical::store::LexicalStore;
use laurus::lexical::store::config::LexicalIndexConfig;
use laurus::spelling::{DirectSpellChecker, SuggestMode};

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

/// The vocabulary, the index over it, and the indexed words the
/// misspellings are made from.
fn fixture() -> (LexicalStore, Vec<String>) {
    let mut state = common::DEFAULT_SEED;
    let mut vocabulary: Vec<String> = (0..VOCABULARY).map(|_| word(&mut state)).collect();
    vocabulary.sort();
    vocabulary.dedup();

    let store = LexicalStore::new(common::select_storage(), LexicalIndexConfig::default())
        .expect("create the store");
    let mut used = Vec::new();
    for id in 0..DOCS as u64 {
        let words: Vec<&str> = (0..WORDS_PER_DOC)
            .map(|_| {
                // `lcg_next` is in [0, 1000): scaled before the cast, so that
                // every word of the vocabulary can be drawn.
                let at = (common::lcg_next(&mut state) / 1000.0 * vocabulary.len() as f64) as usize;
                vocabulary[at.min(vocabulary.len() - 1)].as_str()
            })
            .collect();
        if used.len() < 5 {
            used.push(words[0].to_string());
        }
        let doc = Document::builder()
            .add_text("body", words.join(" "))
            .build();
        store.upsert_document(id, doc).expect("add a document");
    }
    store.commit().expect("commit");
    (store, used)
}

/// `word` with its third and fourth letters swapped.
fn misspell(word: &str) -> String {
    let mut chars: Vec<char> = word.chars().collect();
    chars.swap(2, 3);
    chars.into_iter().collect()
}

fn bench_spell_correction(c: &mut Criterion) {
    let (store, used) = fixture();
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

    let engine = SpellCorrectedSearchEngine::new(store);
    let query = format!("{} {}", misspellings[0], misspellings[1]);
    let results = engine
        .search_with_correction(&query, "body")
        .expect("search");
    assert!(
        results.used_correction,
        "the misspelled query {query:?} was not corrected"
    );

    let mut group = c.benchmark_group("spell_correction");
    group.sample_size(common::SAMPLE_SIZE_FAST);
    group.bench_function("search_with_correction", |b| {
        b.iter(|| {
            let results = engine
                .search_with_correction(black_box(&query), "body")
                .expect("search");
            black_box(results);
        });
    });
    group.finish();
}

criterion_group!(benches, bench_spell_correction);
criterion_main!(benches);
