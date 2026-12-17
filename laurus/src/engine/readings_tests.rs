//! A field's reading counts (Issue #2019) through the engine: a Japanese
//! field whose analyzer gives readings, by the built-in preset or by a
//! custom analyzer's Lindera tokenizer, and turning `readings` on and off.

use tempfile::TempDir;

use super::{Engine, UpdateFieldOptions, schema};
use crate::data::Document;
use crate::error::LaurusError;
use crate::lexical::core::field::TextOption;
use crate::storage::file::FileStorageConfig;
use crate::storage::{StorageConfig, StorageFactory};

const DOCS: &[&str] = &[
    "機械学習の本を読んだ。",
    "機械の部品を交換する。",
    "またとない機会を得た。",
    "橋を渡って箸を買った。",
];

/// The analyzer of `ja` (the built-in preset) and of `ja_custom` (a custom
/// analyzer with a Lindera tokenizer), both reading IPADIC's `reading`.
const JAPANESE: &str = r#"{ "language": "japanese", "mode": "normal", "dict": "embedded://ipadic", "reading": "reading" }"#;

fn schema_with(readings: bool) -> schema::Schema {
    serde_json::from_str(&format!(
        r#"{{
            "default_fields": ["ja"],
            "analyzers": {{
                "ja_reading": {{
                    "tokenizer": {{ "type": "lindera", "mode": "normal", "dict": "embedded://ipadic", "reading": "reading" }},
                    "token_filters": [{{ "type": "lowercase" }}]
                }}
            }},
            "fields": {{
                "ja": {{ "Text": {{ "readings": {readings}, "analyzer": {JAPANESE} }} }},
                "ja_custom": {{ "Text": {{ "readings": {readings}, "analyzer": "ja_reading" }} }}
            }}
        }}"#
    ))
    .expect("a valid schema")
}

/// An engine over `dir` with `DOCS`, committed in two segments.
async fn engine_with(dir: &TempDir, readings: bool) -> Engine {
    let storage =
        StorageFactory::create(StorageConfig::File(FileStorageConfig::new(dir.path()))).unwrap();
    let engine = Engine::new(storage, schema_with(readings)).await.unwrap();
    for (i, text) in DOCS.iter().enumerate() {
        let document = Document::builder()
            .add_field("ja", *text)
            .add_field("ja_custom", *text)
            .build();
        engine
            .put_document(&format!("d{i}"), document)
            .await
            .unwrap();
        if i == 1 {
            engine.commit().await.unwrap();
        }
    }
    engine.commit().await.unwrap();
    engine
}

/// The terms of `field` read as `reading`, with their document frequencies.
fn read_as(engine: &Engine, field: &str, reading: &str) -> Vec<(String, u64)> {
    engine
        .lexical
        .reader_for_tests()
        .unwrap()
        .terms_read_as(field, reading)
        .unwrap()
        .into_iter()
        .map(|t| (t.term, t.doc_freq))
        .collect()
}

fn owned(terms: &[(&str, u64)]) -> Vec<(String, u64)> {
    terms.iter().map(|(t, n)| (t.to_string(), *n)).collect()
}

/// Both ways of configuring the analyzer record the readings of the terms,
/// over the segments; a field without `readings` records none.
#[tokio::test]
async fn a_japanese_field_records_the_readings_of_its_terms() {
    let dir = TempDir::new().unwrap();
    let engine = engine_with(&dir, true).await;
    for field in ["ja", "ja_custom"] {
        assert_eq!(
            read_as(&engine, field, "キカイ"),
            owned(&[("機械", 2), ("機会", 1)]),
            "{field}"
        );
        assert_eq!(
            read_as(&engine, field, "ハシ"),
            owned(&[("橋", 1), ("箸", 1)]),
            "{field}"
        );
    }

    let without = TempDir::new().unwrap();
    let engine = engine_with(&without, false).await;
    assert!(read_as(&engine, "ja", "キカイ").is_empty());
}

/// Turning `readings` on counts the stored values; turning it off stops
/// nothing at once, and the next merge drops the counts.
#[tokio::test]
async fn turning_readings_on_counts_the_stored_values_and_off_drops_them() {
    let dir = TempDir::new().unwrap();
    let engine = engine_with(&dir, false).await;
    let ja = |readings: bool| {
        let analyzer: schema::analyzer::AnalyzerSpec = serde_json::from_str(JAPANESE).unwrap();
        schema::FieldOption::Text(TextOption::default().readings(readings).analyzer(analyzer))
    };
    assert!(read_as(&engine, "ja", "キカイ").is_empty());

    engine
        .update_field(
            "ja",
            ja(true),
            UpdateFieldOptions {
                reindex: true,
                ..UpdateFieldOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        read_as(&engine, "ja", "キカイ"),
        owned(&[("機械", 2), ("機会", 1)]),
        "counted from the stored values"
    );
    assert!(read_as(&engine, "ja_custom", "キカイ").is_empty());

    engine
        .update_field("ja", ja(false), UpdateFieldOptions::default())
        .await
        .unwrap();
    assert_eq!(
        read_as(&engine, "ja", "キカイ"),
        owned(&[("機械", 2), ("機会", 1)]),
        "kept until a merge"
    );
    // A second segment, so that the merge rewrites the first.
    engine
        .put_document("d9", Document::builder().add_field("ja", "其の他").build())
        .await
        .unwrap();
    engine.commit().await.unwrap();
    engine.lexical.optimize().unwrap();
    assert!(
        read_as(&engine, "ja", "キカイ").is_empty(),
        "the merge dropped them"
    );
}

/// Rebuilding a field that records readings, under an analyzer that reads
/// it another way, replaces its counts rather than adding to them: IPADIC's
/// `pronunciation` reads 学習 as ガクシュー where `reading` has ガクシュウ.
#[tokio::test]
async fn a_rebuild_replaces_the_counts_of_its_field() {
    let dir = TempDir::new().unwrap();
    let engine = engine_with(&dir, true).await;
    assert_eq!(read_as(&engine, "ja", "ガクシュウ"), owned(&[("学習", 1)]));

    let analyzer: schema::analyzer::AnalyzerSpec = serde_json::from_str(
        r#"{ "language": "japanese", "mode": "normal", "dict": "embedded://ipadic", "reading": "pronunciation" }"#,
    )
    .unwrap();
    engine
        .update_field(
            "ja",
            schema::FieldOption::Text(TextOption::default().readings(true).analyzer(analyzer)),
            UpdateFieldOptions {
                reindex: true,
                ..UpdateFieldOptions::default()
            },
        )
        .await
        .unwrap();
    assert!(read_as(&engine, "ja", "ガクシュウ").is_empty());
    assert_eq!(read_as(&engine, "ja", "ガクシュー"), owned(&[("学習", 1)]));
    // The other field keeps its counts.
    assert_eq!(
        read_as(&engine, "ja_custom", "ガクシュウ"),
        owned(&[("学習", 1)])
    );
}

/// A reading field the dictionary does not have stops the engine from
/// opening, naming the field.
#[tokio::test]
async fn a_reading_field_the_dictionary_lacks_is_refused() {
    let dir = TempDir::new().unwrap();
    let storage =
        StorageFactory::create(StorageConfig::File(FileStorageConfig::new(dir.path()))).unwrap();
    let schema: schema::Schema = serde_json::from_str(
        r#"{
            "fields": {
                "ja": { "Text": { "readings": true, "analyzer": { "language": "japanese", "dict": "embedded://ipadic", "reading": "yomi" } } }
            }
        }"#,
    )
    .unwrap();
    let result = Engine::new(storage, schema).await.map(|_| ());
    assert!(
        matches!(
            &result,
            Err(LaurusError::InvalidArgument(m)) if m.contains("the dictionary has no field 'yomi'")
        ),
        "{result:?}"
    );
}
