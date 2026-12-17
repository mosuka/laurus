//! Reading candidates in spell correction (Issue #2019): a word typed with
//! the wrong kanji for its reading (機会学習 for 機械学習) is corrected by the
//! language model from the terms that read as it does, which edit distance
//! does not find, and a correct word (機会を得る) is kept, through
//! `suggest_phrase` and through a search's spell correction.

use tempfile::TempDir;

use super::phrase_suggest::PhraseSuggestRequest;
use super::spell_correction::{CollationLanguageModel, SpellCorrection};
use super::{Engine, schema};
use crate::data::Document;
use crate::engine::search::SearchRequestBuilder;
use crate::error::LaurusError;
use crate::storage::file::FileStorageConfig;
use crate::storage::{StorageConfig, StorageFactory};

const DOCS: &[&str] = &[
    "機械学習の本を読んだ。",
    "機械学習は統計の一分野だ。",
    "機械学習で画像を分類する。",
    "新しい機会を得る。",
    "またとない機会を得た。",
];

/// `ja` gives readings and records them, with shingles for the language
/// model; `plain` has the same analyzer but records no readings.
fn schema() -> schema::Schema {
    serde_json::from_str(
        r#"{
            "default_fields": ["ja"],
            "analyzers": {
                "ja_shingles": {
                    "tokenizer": { "type": "lindera", "mode": "normal", "dict": "embedded://ipadic", "reading": "reading" },
                    "token_filters": [{ "type": "lowercase" }, { "type": "shingle" }]
                }
            },
            "fields": {
                "ja": { "Text": { "readings": true, "analyzer": "ja_shingles" } },
                "plain": { "Text": { "analyzer": "ja_shingles" } }
            }
        }"#,
    )
    .expect("a valid schema")
}

async fn engine(dir: &TempDir) -> Engine {
    let storage =
        StorageFactory::create(StorageConfig::File(FileStorageConfig::new(dir.path()))).unwrap();
    let engine = Engine::new(storage, schema()).await.unwrap();
    for (i, text) in DOCS.iter().enumerate() {
        let document = Document::builder()
            .add_field("ja", *text)
            .add_field("plain", *text)
            .build();
        engine
            .put_document(&format!("d{i}"), document)
            .await
            .unwrap();
    }
    engine.commit().await.unwrap();
    engine
}

fn suggestions(engine: &Engine, field: &str, text: &str, readings: bool) -> Vec<String> {
    let mut request = PhraseSuggestRequest::new(field, text);
    request.readings = readings;
    engine
        .suggest_phrase(request)
        .unwrap()
        .suggestions
        .into_iter()
        .map(|suggestion| suggestion.text)
        .collect()
}

/// `suggest_phrase` with `readings` corrects the word by its reading and
/// keeps a correct one; without it, edit distance finds nothing.
#[tokio::test]
async fn suggest_phrase_corrects_a_word_by_its_reading() {
    let dir = TempDir::new().unwrap();
    let engine = engine(&dir).await;
    assert_eq!(
        suggestions(&engine, "ja", "機会学習", true)
            .first()
            .map(String::as_str),
        Some("機械 学習")
    );
    assert!(suggestions(&engine, "ja", "機会学習", false).is_empty());
    assert!(
        suggestions(&engine, "ja", "機会を得る", true).is_empty(),
        "a correct phrase is kept"
    );
}

/// `readings` on a field that records none is refused.
#[tokio::test]
async fn suggest_phrase_refuses_readings_on_a_field_without_them() {
    let dir = TempDir::new().unwrap();
    let engine = engine(&dir).await;
    let mut request = PhraseSuggestRequest::new("plain", "機会学習");
    request.readings = true;
    let result = engine.suggest_phrase(request).map(|_| ());
    assert!(
        matches!(&result, Err(LaurusError::InvalidArgument(m)) if m.contains("records no readings")),
        "{result:?}"
    );
}

/// The collations a search's spell correction tries for `query`, with
/// readings and the language model of `ja`.
async fn collations(engine: &Engine, query: &str, model: CollationLanguageModel) -> Vec<String> {
    let request = SearchRequestBuilder::new()
        .query_dsl(query)
        .spell_correction(
            SpellCorrection::new()
                .suggest_below(u64::MAX)
                .readings(true)
                .language_model(model),
        )
        .build();
    engine
        .search(request)
        .await
        .unwrap()
        .spell_correction
        .map(|correction| correction.collations.into_iter().map(|c| c.query).collect())
        .unwrap_or_default()
}

/// A search's spell correction with `readings` corrects the word by its
/// reading; a correct query is kept unless `confidence` lets any collation
/// through.
#[tokio::test]
async fn a_search_corrects_a_word_by_its_reading() {
    let dir = TempDir::new().unwrap();
    let engine = engine(&dir).await;
    let model = || CollationLanguageModel::new("ja");
    assert_eq!(
        collations(&engine, "機会学習", model()).await,
        vec!["機械学習".to_string()]
    );
    assert!(
        collations(&engine, "機会を得る", model()).await.is_empty(),
        "kept by the default confidence"
    );
    assert!(
        !collations(&engine, "機会を得る", model().confidence(0.0))
            .await
            .is_empty(),
        "confidence 0 tries the best collation whatever it scores"
    );
}

/// `readings` needs a language model, and a field that records readings.
#[tokio::test]
async fn a_search_refuses_readings_without_a_language_model_or_readings() {
    let dir = TempDir::new().unwrap();
    let engine = engine(&dir).await;
    for (correction, expected) in [
        (
            SpellCorrection::new().readings(true),
            "readings needs a language_model",
        ),
        (
            SpellCorrection::new()
                .field("plain")
                .readings(true)
                .language_model(CollationLanguageModel::new("ja")),
            "records no readings",
        ),
        (
            SpellCorrection::new()
                .readings(true)
                .language_model(CollationLanguageModel::new("ja").confidence(-1.0)),
            "language_model.confidence must be finite and 0 or more",
        ),
    ] {
        let request = SearchRequestBuilder::new()
            .query_dsl("機会学習")
            .spell_correction(correction)
            .build();
        let result = engine.search(request).await.map(|_| ());
        assert!(
            matches!(&result, Err(LaurusError::InvalidArgument(m)) if m.contains(expected)),
            "{expected}: {result:?}"
        );
    }
}
