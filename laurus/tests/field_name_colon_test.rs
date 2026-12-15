//! Issue #2007: a field name holding `:`.
//!
//! A lexical term key is `"<field>:<term>"`, and the segment layer finds a
//! key's field by its first `:` or a field's terms by the prefix
//! `"<field>:"`. Fields `a` and `a:b` would mix up their terms in merges,
//! field rebuilds, the BM25 score bound and term walks, so a field name
//! cannot hold `:`: every entry point refuses one, and an index whose
//! persisted schema holds one (written before the check) fails to open.

use std::path::Path;
use std::sync::Arc;

use laurus::lexical::{LexicalIndexConfig, LexicalStore};
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use laurus::storage::prefixed::PrefixedStorage;
use laurus::storage::{Storage, StorageConfig, StorageFactory};
use laurus::{
    Document, DynamicFieldPolicy, Engine, FieldOption, Result, Schema, TextOption, index_dir,
};
use tempfile::TempDir;

/// The reason `validate_field_name` gives for a name holding `:`.
fn colon_error(name: &str) -> String {
    format!(
        "Field name '{name}' is invalid: ':' separates a field from its terms in the index, so a \
         field name cannot contain it"
    )
}

fn text() -> FieldOption {
    FieldOption::Text(TextOption::default())
}

fn memory_engine_builder(schema: Schema) -> laurus::EngineBuilder {
    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))
        .expect("memory storage");
    Engine::builder(storage, schema)
}

#[test]
fn schema_builder_refuses_a_field_name_holding_a_colon() {
    let mut wrong = Vec::new();
    for name in ["a:b", ":a", "a:"] {
        match Schema::builder()
            .add_field("body", text())
            .add_field(name, text())
            .try_build()
        {
            Ok(_) => wrong.push(format!("{name}: accepted")),
            Err(err) if err.to_string().contains(&colon_error(name)) => {}
            Err(err) => wrong.push(format!("{name}: {err}")),
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn creating_an_index_directory_refuses_such_a_schema_and_writes_nothing() {
    let dir = TempDir::new().unwrap();
    let index = dir.path().join("idx");
    let schema = Schema::from_toml(
        r#"
[fields.body.Text]
[fields."a:b".Text]
"#,
    )
    .unwrap();

    let err = index_dir::open_or_create(&index, Some(schema)).expect_err("the create must fail");
    assert!(
        err.to_string().contains(&colon_error("a:b")),
        "unexpected error: {err}"
    );
    assert!(!index.exists(), "a refused create must write nothing");
}

#[tokio::test]
async fn add_field_refuses_a_name_holding_a_colon() -> Result<()> {
    let schema = Schema::builder().add_field("body", text()).build();
    let engine = memory_engine_builder(schema).build().await?;

    let err = engine.add_field("a:b", text()).await.unwrap_err();
    assert!(
        err.to_string().contains(&colon_error("a:b")),
        "unexpected error: {err}"
    );
    assert!(!engine.schema().fields.contains_key("a:b"));
    Ok(())
}

#[tokio::test]
async fn ingestion_refuses_a_field_holding_a_colon_under_every_policy() -> Result<()> {
    let mut wrong = Vec::new();
    for policy in [
        DynamicFieldPolicy::Strict,
        DynamicFieldPolicy::Dynamic,
        DynamicFieldPolicy::Ignore,
    ] {
        let schema = Schema::builder()
            .add_field("body", text())
            .dynamic_field_policy(policy)
            .build();
        let engine = memory_engine_builder(schema).build().await?;
        let result = engine
            .put_document(
                "doc1",
                Document::builder()
                    .add_text("body", "hello")
                    .add_text("a:b", "world")
                    .build(),
            )
            .await;
        match result {
            Ok(_) => wrong.push(format!("{policy:?}: accepted")),
            Err(err) if err.to_string().contains(&colon_error("a:b")) => {}
            Err(err) => wrong.push(format!("{policy:?}: {err}")),
        }
        if engine.schema().fields.contains_key("a:b") {
            wrong.push(format!("{policy:?}: the field was added"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    Ok(())
}

/// Check the error of opening an index whose schema holds `a:b`.
fn assert_open_error(err: &dyn std::fmt::Display) {
    let message = err.to_string();
    assert!(
        message.contains("'a:b'") && message.contains("rebuild"),
        "unexpected error: {message}"
    );
}

/// A file-backed index created with field `a`, whose `schema.toml` then
/// gains a field `a:b`, as an index created before the check could hold.
async fn index_with_a_persisted_colon_field(dir: &Path) -> Result<()> {
    let schema = Schema::builder().add_field("a", text()).build();
    let (schema, storage, claim) = index_dir::open_or_create(dir, Some(schema))
        .map_err(|err| laurus::LaurusError::other(err.to_string()))?;
    let engine = Engine::builder(storage, schema).build().await?;
    drop(claim);
    engine
        .put_document("doc1", Document::builder().add_text("a", "hello").build())
        .await?;
    engine.commit().await?;
    drop(engine);

    let persisted = Schema::from_toml(
        r#"
[fields.a.Text]
[fields."a:b".Text]
"#,
    )?;
    std::fs::write(
        dir.join(index_dir::SCHEMA_FILE),
        persisted.to_toml().expect("the schema serializes"),
    )
    .expect("schema.toml is written");
    Ok(())
}

#[tokio::test]
async fn an_existing_index_whose_schema_holds_a_colon_fails_to_open() -> Result<()> {
    let dir = TempDir::new().unwrap();
    index_with_a_persisted_colon_field(dir.path()).await?;

    // As every front end opens an index: `index_dir`, then `Engine::builder`.
    let (schema, storage, _claim) = index_dir::open_or_create(dir.path(), None)
        .map_err(|err| laurus::LaurusError::other(err.to_string()))?;
    assert!(schema.fields.contains_key("a:b"));
    let err = Engine::builder(storage, schema)
        .build()
        .await
        .err()
        .expect("opening must fail");
    assert_open_error(&err);
    Ok(())
}

/// An index whose segments record a field `a:b` fails to open even after the
/// field is renamed in the schema: its data stays in the segments, where
/// merges keep mixing it with `a`'s. The segments are written through the
/// lexical store, which does not check names, as an index written before the
/// check holds them.
#[tokio::test]
async fn an_index_whose_segments_record_a_colon_field_fails_to_open() -> Result<()> {
    let root: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    {
        let config = LexicalIndexConfig::builder()
            .add_field(
                "a",
                laurus::lexical::FieldOption::Text(TextOption::default()),
            )
            .add_field(
                "a:b",
                laurus::lexical::FieldOption::Text(TextOption::default()),
            )
            .build();
        let store = LexicalStore::new(
            Arc::new(PrefixedStorage::new("lexical", root.clone())),
            config,
        )?;
        store.upsert_document(
            1,
            Document::builder()
                .add_text("a", "x")
                .add_text("a:b", "y")
                .build(),
        )?;
        store.commit()?;
    }

    // `a:b` renamed to `a_b` in the schema.
    let schema = Schema::builder()
        .add_field("a", text())
        .add_field("a_b", text())
        .build();
    let err = Engine::builder(root, schema)
        .build()
        .await
        .err()
        .expect("opening must fail");
    assert_open_error(&err);
    Ok(())
}

#[tokio::test]
async fn building_an_engine_over_such_a_schema_fails() -> Result<()> {
    // `Engine::builder` does not run `Schema::validate_for_create`; the
    // engine checks the field names itself.
    let schema = Schema::from_toml(
        r#"
[fields.a.Text]
[fields."a:b".Text]
"#,
    )?;
    let err = memory_engine_builder(schema)
        .build()
        .await
        .err()
        .expect("building must fail");
    assert_open_error(&err);
    Ok(())
}
