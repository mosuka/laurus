//! Issue #1873: an index records the option each lexical field's data was
//! written with, and an open whose schema gives a field another option, by
//! a change that rewrites the segments, fails.
//!
//! Nothing recorded a lexical field's option, so an index was opened with
//! whatever the schema said, for example after `schema.toml` was edited
//! while the index was closed. The segments written before and after the
//! open were then indexed differently: a range over an `Integer` whose
//! `indexed` changed found other documents as a filter than as the query,
//! and a query on a `Text` field whose analyzer changed found one group
//! only.

use std::sync::Arc;

use tempfile::TempDir;

use laurus::storage::file::FileStorageConfig;
use laurus::storage::manifest::{load_checksummed_json, save_checksummed_json};
use laurus::storage::prefixed::PrefixedStorage;
use laurus::storage::{Storage, StorageConfig, StorageFactory};
use laurus::vector::FlatOption;
use laurus::{
    DistanceMetric, Document, Engine, FieldOption, FloatOption, IntegerOption, LexicalSearchQuery,
    Schema, SearchRequestBuilder, TextOption, UpdateFieldOptions,
};

const REINDEX: UpdateFieldOptions = UpdateFieldOptions {
    reindex: true,
    dry_run: false,
};

const MANIFEST: &str = "segments.json";

fn storage(dir: &TempDir) -> Arc<dyn Storage> {
    StorageFactory::create(StorageConfig::File(FileStorageConfig::new(dir.path()))).unwrap()
}

/// `v` as `option`, and the text field `body`.
fn schema(option: FieldOption) -> Schema {
    Schema::builder()
        .add_field("v", option)
        .add_field("body", FieldOption::Text(TextOption::default()))
        .build()
}

async fn open(dir: &TempDir, schema: Schema) -> Result<Engine, String> {
    Engine::new(storage(dir), schema)
        .await
        .map_err(|e| e.to_string())
}

fn integer() -> FieldOption {
    FieldOption::Integer(IntegerOption::default())
}

fn text() -> FieldOption {
    FieldOption::Text(TextOption::default())
}

fn flat() -> FieldOption {
    FieldOption::Flat(FlatOption {
        dimension: 4,
        distance: DistanceMetric::Euclidean,
        ..FlatOption::default()
    })
}

/// Document `i` with a value of `v` that `option` takes, and `body`
/// "common".
fn doc(option: &FieldOption, i: u32) -> Document {
    let builder = Document::builder().add_text("body", "common");
    match option {
        FieldOption::Text(_) => builder.add_text("v", (i * 100).to_string()),
        FieldOption::Float(_) => builder.add_float("v", f64::from(i) * 100.0),
        _ => builder.add_integer("v", i64::from(i) * 100),
    }
    .build()
}

async fn put(engine: &Engine, option: &FieldOption, ids: impl IntoIterator<Item = u32>) {
    for i in ids {
        engine
            .put_document(&format!("d{i}"), doc(option, i))
            .await
            .unwrap();
    }
    engine.commit().await.unwrap();
}

/// An index under `dir` with `v` as `option` and d1–d4 committed.
async fn written(dir: &TempDir, option: FieldOption) {
    let engine = open(dir, schema(option.clone())).await.unwrap();
    put(&engine, &option, 1..=4).await;
}

/// How many documents `body:common` finds.
async fn common(engine: &Engine) -> usize {
    engine
        .search(
            SearchRequestBuilder::new()
                .lexical_query(LexicalSearchQuery::from("body:common"))
                .limit(100)
                .build(),
        )
        .await
        .unwrap()
        .results
        .len()
}

/// The bytes of the lexical index's `segments.json` under `dir`.
fn manifest_bytes(dir: &TempDir) -> Vec<u8> {
    std::fs::read(dir.path().join("lexical").join(MANIFEST)).unwrap()
}

/// The lexical index's storage under `dir`.
fn lexical_storage(dir: &TempDir) -> PrefixedStorage {
    PrefixedStorage::new("lexical".to_string(), storage(dir))
}

/// Rewrite the lexical manifest under `dir` with its field records
/// replaced by `fields`, or removed when it is `None`.
fn rewrite_records(dir: &TempDir, fields: impl FnOnce(&mut serde_json::Value)) {
    let storage = lexical_storage(dir);
    let (mut manifest, _) = load_checksummed_json::<serde_json::Value>(&storage, MANIFEST, None)
        .unwrap()
        .unwrap();
    fields(&mut manifest);
    save_checksummed_json(&storage, MANIFEST, None, &manifest).unwrap();
}

/// Whether `result` is the open's refusal of a change of `v`.
fn refused(result: &Result<Engine, String>) -> bool {
    matches!(
        result,
        Err(e) if e.contains("lexical field 'v'") && e.contains("classified as")
    )
}

/// Each change that `update_field` applies by rewriting the segments fails
/// the open, which writes nothing; the index opens under the option its
/// segments were written with, with its documents, and `update_field` then
/// applies the change, after which the new option opens.
#[tokio::test(flavor = "multi_thread")]
async fn a_change_that_rewrites_the_segments_fails_the_open() {
    let cases: Vec<(&str, FieldOption, FieldOption)> = vec![
        (
            "indexed turned off",
            integer(),
            FieldOption::Integer(IntegerOption::default().indexed(false)),
        ),
        (
            "indexed turned on",
            FieldOption::Integer(IntegerOption::default().indexed(false)),
            integer(),
        ),
        (
            "another analyzer",
            text(),
            FieldOption::Text(TextOption::default().analyzer("keyword")),
        ),
        (
            "term_vectors turned on",
            FieldOption::Text(TextOption::default().term_vectors(false)),
            FieldOption::Text(TextOption::default().term_vectors(true)),
        ),
        ("Text to Integer", text(), integer()),
        (
            "Integer to Float",
            integer(),
            FieldOption::Float(FloatOption::default()),
        ),
        (
            "doc_values turned on",
            FieldOption::Integer(IntegerOption::default().doc_values(false)),
            integer(),
        ),
        (
            "multi_valued turned off",
            FieldOption::Integer(IntegerOption {
                multi_valued: true,
                ..IntegerOption::default()
            }),
            integer(),
        ),
    ];
    let mut failures = Vec::new();
    for (what, before, after) in cases {
        let dir = TempDir::new().unwrap();
        written(&dir, before.clone()).await;
        let manifest = manifest_bytes(&dir);

        let result = open(&dir, schema(after.clone())).await;
        if !refused(&result) {
            failures.push(format!(
                "{what}: the open returned {:?}",
                result.map(|_| ())
            ));
            continue;
        }
        if manifest_bytes(&dir) != manifest {
            failures.push(format!("{what}: the refused open wrote the manifest"));
        }

        let engine = match open(&dir, schema(before.clone())).await {
            Ok(engine) => engine,
            Err(e) => {
                failures.push(format!("{what}: the original option does not open: {e}"));
                continue;
            }
        };
        if common(&engine).await != 4 {
            failures.push(format!("{what}: the documents are not all found"));
        }
        if let Err(e) = engine.update_field("v", after.clone(), REINDEX).await {
            failures.push(format!("{what}: update_field failed: {e}"));
            continue;
        }
        drop(engine);
        match open(&dir, schema(after)).await {
            Ok(engine) if common(&engine).await == 4 => {}
            Ok(_) => failures.push(format!("{what}: the documents are not all found after")),
            Err(e) => failures.push(format!("{what}: the changed option does not open: {e}")),
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A metadata-only difference opens. Until something is written, the index
/// still opens under the old option; once a commit has written under the
/// new one, the index's record is the new option, and the old one opens
/// only if going back is metadata-only too.
#[tokio::test(flavor = "multi_thread")]
async fn a_metadata_only_difference_opens_and_a_commit_records_it() {
    let cases: Vec<(&str, FieldOption, FieldOption, bool)> = vec![
        (
            "stored turned off",
            integer(),
            FieldOption::Integer(IntegerOption::default().stored(false)),
            true,
        ),
        (
            "doc_values turned off",
            integer(),
            FieldOption::Integer(IntegerOption::default().doc_values(false)),
            false,
        ),
        (
            "term_vectors turned off",
            text(),
            FieldOption::Text(TextOption::default().term_vectors(false)),
            false,
        ),
    ];
    let mut failures = Vec::new();
    for (what, before, after, back_opens) in cases {
        let dir = TempDir::new().unwrap();
        written(&dir, before.clone()).await;

        match open(&dir, schema(after.clone())).await {
            Ok(engine) => drop(engine),
            Err(e) => {
                failures.push(format!("{what}: the open failed: {e}"));
                continue;
            }
        }
        // Nothing was written under the new option.
        match open(&dir, schema(before.clone())).await {
            Ok(engine) => drop(engine),
            Err(e) => failures.push(format!("{what}: before a commit, the old option: {e}")),
        }

        let engine = open(&dir, schema(after.clone())).await.unwrap();
        put(&engine, &after, [5]).await;
        drop(engine);
        let result = open(&dir, schema(before)).await;
        let wrong = result.is_ok() != back_opens || (!back_opens && !refused(&result));
        let summary = result.as_ref().map(|_| ()).map_err(String::clone);
        drop(result);
        if wrong {
            failures.push(format!(
                "{what}: after a commit, the old option returned {summary:?}"
            ));
        }
        if let Err(e) = open(&dir, schema(after)).await {
            failures.push(format!("{what}: after a commit, the new option: {e}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// An index that holds no segment takes any option: no data was written
/// under the old one.
#[tokio::test(flavor = "multi_thread")]
async fn an_index_without_segments_opens_under_any_option() {
    let dir = TempDir::new().unwrap();
    drop(open(&dir, schema(integer())).await.unwrap());
    let engine = open(&dir, schema(text())).await.unwrap();
    put(&engine, &text(), [1]).await;
    drop(engine);
    assert!(refused(&open(&dir, schema(integer())).await));
}

/// A field added to the schema while the index was closed has no record to
/// compare, and a recorded field the schema no longer has is not checked.
#[tokio::test(flavor = "multi_thread")]
async fn a_field_added_or_removed_while_closed_opens() {
    let dir = TempDir::new().unwrap();
    written(&dir, integer()).await;
    let added = Schema::builder()
        .add_field("v", integer())
        .add_field("body", text())
        .add_field("w", text())
        .build();
    drop(open(&dir, added).await.unwrap());
    let removed = Schema::builder().add_field("body", text()).build();
    drop(open(&dir, removed).await.unwrap());
    assert!(refused(&open(&dir, schema(text())).await));
}

/// A rewrite of `update_field` publishes the field's new record with the
/// rewritten segments, before anything else is written: the new option
/// opens, and the old one, as after a crash or a failed schema hook before
/// the schema was saved, fails to open instead of mixing the two.
#[tokio::test(flavor = "multi_thread")]
async fn a_rebuild_records_the_new_option_with_the_rewritten_segments() {
    let keyword = FieldOption::Text(TextOption::default().analyzer("keyword"));
    let dir = TempDir::new().unwrap();
    written(&dir, text()).await;
    let engine = open(&dir, schema(text())).await.unwrap();
    engine
        .update_field("v", keyword.clone(), REINDEX)
        .await
        .unwrap();
    drop(engine);

    assert!(refused(&open(&dir, schema(text())).await));
    let engine = open(&dir, schema(keyword)).await.unwrap();
    assert_eq!(common(&engine).await, 4);
}

/// An `update_field` of an index without segments publishes nothing, and
/// records the new option for the next save: the commit that writes the
/// first segments records it, and the new option opens.
#[tokio::test(flavor = "multi_thread")]
async fn a_change_of_an_index_without_segments_is_recorded_by_its_first_commit() {
    let keyword = FieldOption::Text(TextOption::default().analyzer("keyword"));
    let dir = TempDir::new().unwrap();
    let engine = open(&dir, schema(text())).await.unwrap();
    engine
        .update_field("v", keyword.clone(), REINDEX)
        .await
        .unwrap();
    put(&engine, &keyword, 1..=2).await;
    drop(engine);

    let engine = open(&dir, schema(keyword)).await.unwrap();
    assert_eq!(common(&engine).await, 2);
    drop(engine);
    assert!(refused(&open(&dir, schema(text())).await));
}

/// A change from a lexical to a vector option removes the field from the
/// record with its data, and one from a vector to a lexical option records
/// the new lexical field, in the manifest that publishes the rewrite.
#[tokio::test(flavor = "multi_thread")]
async fn a_change_between_lexical_and_vector_updates_the_record() {
    let dir = TempDir::new().unwrap();
    written(&dir, integer()).await;
    let engine = open(&dir, schema(integer())).await.unwrap();
    engine.update_field("v", flat(), REINDEX).await.unwrap();
    drop(engine);
    // The lexical data is gone, so any lexical option opens.
    drop(open(&dir, schema(text())).await.unwrap());

    let dir = TempDir::new().unwrap();
    written(&dir, integer()).await;
    let engine = open(&dir, schema(integer())).await.unwrap();
    engine.update_field("v", flat(), REINDEX).await.unwrap();
    engine.update_field("v", text(), REINDEX).await.unwrap();
    drop(engine);
    assert!(refused(&open(&dir, schema(integer())).await));
    drop(open(&dir, schema(text())).await.unwrap());
}

/// A manifest without records, as an earlier build wrote it, has nothing to
/// compare, and opens under another option. The next save records the
/// options, and the open after it is checked.
#[tokio::test(flavor = "multi_thread")]
async fn a_manifest_without_records_is_checked_after_the_next_save() {
    let not_indexed = FieldOption::Integer(IntegerOption::default().indexed(false));
    let dir = TempDir::new().unwrap();
    written(&dir, integer()).await;
    rewrite_records(&dir, |manifest| {
        manifest.as_object_mut().unwrap().remove("fields");
    });

    let engine = open(&dir, schema(not_indexed.clone())).await.unwrap();
    put(&engine, &not_indexed, [5]).await;
    drop(engine);
    assert!(refused(&open(&dir, schema(integer())).await));
}

/// A record this build cannot read leaves that field unchecked, and the
/// other fields checked.
#[tokio::test(flavor = "multi_thread")]
async fn a_record_that_cannot_be_read_leaves_that_field_unchecked() {
    let two = |v: FieldOption, w: FieldOption| {
        Schema::builder()
            .add_field("v", v)
            .add_field("w", w)
            .add_field("body", text())
            .build()
    };
    let dir = TempDir::new().unwrap();
    let engine = open(&dir, two(integer(), integer())).await.unwrap();
    put(&engine, &integer(), 1..=2).await;
    drop(engine);
    rewrite_records(&dir, |manifest| {
        manifest["fields"]["v"] = serde_json::json!({ "Vector2": { "dimension": 4 } });
    });

    drop(open(&dir, two(text(), integer())).await.unwrap());
    let result = open(&dir, two(integer(), text())).await;
    assert!(
        matches!(&result, Err(e) if e.contains("lexical field 'w'")),
        "{:?}",
        result.map(|_| ())
    );
}
