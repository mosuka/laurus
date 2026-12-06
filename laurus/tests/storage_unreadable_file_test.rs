//! Issue #1907: an index file whose existence cannot be checked is an
//! error, not a missing file.
//!
//! `FileStorage::file_exists` answers with `Path::exists`, which is `false`
//! when a file's metadata cannot be read. The engine took such a file as
//! missing: a lexical `metadata.json` made the open recreate the index
//! empty (and the next open delete its segments), a `.delmap` read as no
//! deletions (and the next delete's bitmap replaced it), and a compound
//! segment and the WAL read as empty. Each test here replaces one file with
//! a symlink to itself, so that its `stat` fails with `ELOOP`, and checks
//! that the engine reports an error, changes nothing, and finds everything
//! once the file is put back.

#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use laurus::storage::file::FileStorageConfig;
use laurus::storage::{Storage, StorageConfig, StorageFactory};
use laurus::vector::Vector;
use laurus::{
    Document, Engine, FieldOption, FlatOption, LexicalSearchQuery, QueryVector, Schema,
    SearchRequestBuilder, TextOption, VectorSearchQuery,
};
use tempfile::TempDir;

fn storage(dir: &Path) -> Arc<dyn Storage> {
    StorageFactory::create(StorageConfig::File(FileStorageConfig::new(dir))).unwrap()
}

fn text_schema() -> Schema {
    Schema::builder()
        .add_text_field("body", TextOption::default())
        .build()
}

fn vector_schema() -> Schema {
    Schema::builder()
        .add_text_field("body", TextOption::default())
        .add_field(
            "v",
            FieldOption::Flat(FlatOption {
                dimension: 4,
                ..FlatOption::default()
            }),
        )
        .build()
}

/// The words of document `i`: `alpha` and one of its own.
fn words(i: usize) -> String {
    format!("alpha w{i}")
}

/// An index under `dir` with `d0`-`d2` of `text_schema` committed.
async fn text_index(dir: &Path) {
    let engine = Engine::new(storage(dir), text_schema()).await.unwrap();
    for i in 0..3 {
        let doc = Document::builder().add_text("body", words(i)).build();
        engine.put_document(&format!("d{i}"), doc).await.unwrap();
    }
    engine.commit().await.unwrap();
}

/// `file` under `dir`, replaced with a symlink to itself until the returned
/// guard puts the original bytes back.
struct Unreadable {
    path: PathBuf,
    bytes: Vec<u8>,
}

impl Unreadable {
    fn new(dir: &Path, file: &str) -> Self {
        let path = dir.join(file);
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink(path.file_name().unwrap(), &path).unwrap();
        Self { path, bytes }
    }

    /// Whether the file is still the symlink, rather than replaced.
    fn still_a_symlink(&self) -> bool {
        std::fs::symlink_metadata(&self.path).is_ok_and(|m| m.file_type().is_symlink())
    }

    fn put_back(self) {
        std::fs::remove_file(&self.path).unwrap();
        std::fs::write(&self.path, &self.bytes).unwrap();
    }
}

/// The ids a lexical search for `alpha` finds, or the error.
async fn lexical_hits(engine: &Engine) -> Result<Vec<String>, String> {
    let request = SearchRequestBuilder::new()
        .lexical_query(LexicalSearchQuery::from("body:alpha"))
        .limit(100)
        .build();
    let mut ids: Vec<String> = engine
        .search(request)
        .await
        .map_err(|e| e.to_string())?
        .results
        .into_iter()
        .map(|hit| hit.id)
        .collect();
    ids.sort();
    Ok(ids)
}

/// The ids a vector search on `v` finds, or the error.
async fn vector_hits(engine: &Engine) -> Result<Vec<String>, String> {
    let request = SearchRequestBuilder::new()
        .vector_query(VectorSearchQuery::Vectors(vec![QueryVector {
            vector: Vector::new(vec![1.0, 0.0, 0.0, 0.0]),
            weight: 1.0,
            fields: Some(vec!["v".to_string()]),
        }]))
        .limit(100)
        .build();
    let mut ids: Vec<String> = engine
        .search(request)
        .await
        .map_err(|e| e.to_string())?
        .results
        .into_iter()
        .map(|hit| hit.id)
        .collect();
    ids.sort();
    Ok(ids)
}

fn ids(names: &[&str]) -> Vec<String> {
    names.iter().map(|s| s.to_string()).collect()
}

/// Assert that `error` is the storage's error for `file`, which names the
/// file it could not check, so that another failure does not pass for it.
fn assert_names(error: &str, file: &str) {
    assert!(
        error.contains(file),
        "the error does not name {file}: {error}"
    );
}

/// T1: a lexical `metadata.json` that cannot be checked fails the open,
/// which writes nothing: the open used to create the index again, empty,
/// and the next open deleted its segments.
#[tokio::test]
async fn an_unreadable_lexical_metadata_fails_the_open_and_writes_nothing() {
    let dir = TempDir::new().unwrap();
    text_index(dir.path()).await;
    let manifest = std::fs::read(dir.path().join("lexical/segments.json")).unwrap();
    let container = std::fs::read(dir.path().join("lexical/segment_000000.cfs")).unwrap();
    let metadata = Unreadable::new(dir.path(), "lexical/metadata.json");

    for _ in 0..2 {
        match Engine::new(storage(dir.path()), text_schema()).await {
            Ok(_) => panic!("the open did not fail"),
            Err(e) => assert_names(&e.to_string(), "lexical/metadata.json"),
        }
    }

    assert!(metadata.still_a_symlink());
    assert_eq!(
        std::fs::read(dir.path().join("lexical/segments.json")).unwrap(),
        manifest
    );
    assert_eq!(
        std::fs::read(dir.path().join("lexical/segment_000000.cfs")).unwrap(),
        container
    );
    metadata.put_back();
    let engine = Engine::new(storage(dir.path()), text_schema())
        .await
        .unwrap();
    assert_eq!(lexical_hits(&engine).await, Ok(ids(&["d0", "d1", "d2"])));
}

/// T2: a compound segment whose container cannot be checked fails the
/// read, where it used to read as a segment without documents.
#[tokio::test]
async fn an_unreadable_segment_container_fails_the_read() {
    let dir = TempDir::new().unwrap();
    text_index(dir.path()).await;
    let container = Unreadable::new(dir.path(), "lexical/segment_000000.cfs");

    match Engine::new(storage(dir.path()), text_schema()).await {
        Err(e) => assert_names(&e.to_string(), "segment_000000.cfs"),
        Ok(engine) => {
            let hits = lexical_hits(&engine).await;
            assert_names(&hits.expect_err("the search found"), "segment_000000.cfs");
            let docs = engine.get_documents("d0").await.map_err(|e| e.to_string());
            assert_names(
                &docs.expect_err("get_documents found"),
                "segment_000000.cfs",
            );
        }
    }

    container.put_back();
    let engine = Engine::new(storage(dir.path()), text_schema())
        .await
        .unwrap();
    assert_eq!(lexical_hits(&engine).await, Ok(ids(&["d0", "d1", "d2"])));
}

/// T3: a lexical `.delmap` that cannot be checked fails the open or the
/// search, where the deleted document used to be found again, and a delete
/// made meanwhile does not replace it, which lost the earlier deletion for
/// good.
#[tokio::test]
async fn an_unreadable_lexical_delmap_fails_and_is_not_replaced() {
    let dir = TempDir::new().unwrap();
    text_index(dir.path()).await;
    {
        let engine = Engine::new(storage(dir.path()), text_schema())
            .await
            .unwrap();
        engine.delete_documents("d1").await.unwrap();
        engine.commit().await.unwrap();
    }
    let delmap = Unreadable::new(dir.path(), "lexical/segment_000000.delmap");

    match Engine::new(storage(dir.path()), text_schema()).await {
        Err(e) => assert_names(&e.to_string(), "segment_000000.delmap"),
        Ok(engine) => {
            let hits = lexical_hits(&engine).await;
            assert_names(
                &hits.expect_err("the search found"),
                "segment_000000.delmap",
            );
            // A delete committed meanwhile, if the engine takes one.
            if engine.delete_documents("d2").await.is_ok() {
                let _ = engine.commit().await;
            }
        }
    }

    assert!(delmap.still_a_symlink(), "the .delmap was replaced");
    delmap.put_back();
    let engine = Engine::new(storage(dir.path()), text_schema())
        .await
        .unwrap();
    let hits = lexical_hits(&engine).await.unwrap();
    assert!(!hits.contains(&"d1".to_string()), "d1 came back: {hits:?}");
    assert!(engine.get_documents("d1").await.unwrap().is_empty());
}

/// T4: as T3, for a vector field's `.delmap`.
#[tokio::test]
async fn an_unreadable_vector_delmap_fails_and_is_not_replaced() {
    let dir = TempDir::new().unwrap();
    {
        let engine = Engine::new(storage(dir.path()), vector_schema())
            .await
            .unwrap();
        for i in 0..10 {
            let doc = Document::builder()
                .add_text("body", words(i))
                .add_vector("v", vec![1.0, i as f32, 0.0, 0.0])
                .build();
            engine.put_document(&format!("d{i}"), doc).await.unwrap();
        }
        engine.commit().await.unwrap();
        // Two of ten, below the auto-compaction threshold, so that the
        // marks stay in the `.delmap`.
        engine.delete_documents("d1").await.unwrap();
        engine.delete_documents("d2").await.unwrap();
        engine.commit().await.unwrap();
    }
    let delmap = Unreadable::new(dir.path(), "vector/v/index.delmap");

    match Engine::new(storage(dir.path()), vector_schema()).await {
        Err(e) => assert_names(&e.to_string(), "vector/v/index.delmap"),
        Ok(engine) => {
            let hits = vector_hits(&engine).await;
            assert_names(
                &hits.expect_err("the vector search found"),
                "vector/v/index.delmap",
            );
            if engine.delete_documents("d3").await.is_ok() {
                let _ = engine.commit().await;
            }
        }
    }

    assert!(delmap.still_a_symlink(), "the .delmap was replaced");
    delmap.put_back();
    let engine = Engine::new(storage(dir.path()), vector_schema())
        .await
        .unwrap();
    let hits = vector_hits(&engine).await.unwrap();
    for gone in ["d1", "d2"] {
        assert!(
            !hits.contains(&gone.to_string()),
            "{gone} came back: {hits:?}"
        );
    }
}

/// T5: a WAL that cannot be checked fails the open, where its records used
/// to be skipped: documents put and not committed were never replayed.
#[tokio::test]
async fn an_unreadable_wal_fails_the_open() {
    let dir = TempDir::new().unwrap();
    {
        let engine = Engine::new(storage(dir.path()), text_schema())
            .await
            .unwrap();
        for i in 0..3 {
            let doc = Document::builder().add_text("body", words(i)).build();
            engine.put_document(&format!("d{i}"), doc).await.unwrap();
        }
    }
    let wal = Unreadable::new(dir.path(), "engine.wal");

    match Engine::new(storage(dir.path()), text_schema()).await {
        Ok(_) => panic!("the open did not fail"),
        Err(e) => assert_names(&e.to_string(), "engine.wal"),
    }

    wal.put_back();
    let engine = Engine::new(storage(dir.path()), text_schema())
        .await
        .unwrap();
    for i in 0..3 {
        let id = format!("d{i}");
        assert_eq!(engine.get_documents(&id).await.unwrap().len(), 1, "{id}");
    }
}
