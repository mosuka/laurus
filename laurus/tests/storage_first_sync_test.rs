//! Issue #1920: a foreign directory that cannot be listed inside a
//! `FileStorage` root does not stop the index's writes.
//!
//! The first sync of a `FileStorage` walks every directory under its root,
//! for what an earlier process left unsynced. A directory there that the
//! process could not open, such as the `lost+found` of a mount point used
//! as the root, failed that sync, and every later one: a new index could
//! not be created, and an existing one took no write. The walk now leaves
//! out such a directory when the storage changed nothing in it; a
//! directory of the index that cannot be synced still fails.

#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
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

fn schema() -> Schema {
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

fn document(i: usize) -> Document {
    Document::builder()
        .add_text("body", format!("alpha w{i}"))
        .add_vector("v", vec![1.0, i as f32, 0.0, 0.0])
        .build()
}

/// Put `ids` and commit them.
async fn put_and_commit(engine: &Engine, ids: std::ops::Range<usize>) {
    for i in ids {
        engine
            .put_document(&format!("d{i}"), document(i))
            .await
            .unwrap();
    }
    engine.commit().await.unwrap();
}

/// Assert that the index under `dir` holds `d0` up to `d{count - 1}` in
/// every store.
async fn assert_holds(dir: &Path, count: usize) {
    let engine = Engine::new(storage(dir), schema()).await.unwrap();
    let lexical = SearchRequestBuilder::new()
        .lexical_query(LexicalSearchQuery::from("body:alpha"))
        .limit(100)
        .build();
    assert_eq!(engine.search(lexical).await.unwrap().results.len(), count);
    let vector = SearchRequestBuilder::new()
        .vector_query(VectorSearchQuery::Vectors(vec![QueryVector {
            vector: Vector::new(vec![1.0, 0.0, 0.0, 0.0]),
            weight: 1.0,
            fields: Some(vec!["v".to_string()]),
        }]))
        .limit(100)
        .build();
    assert_eq!(engine.search(vector).await.unwrap().results.len(), count);
    for i in 0..count {
        let id = format!("d{i}");
        assert_eq!(engine.get_documents(&id).await.unwrap().len(), 1, "{id}");
    }
}

/// A directory set to `mode` until dropped, which puts mode `0700` back,
/// also when an assertion fails, so that the temporary directory can be
/// removed.
struct Mode(PathBuf);

impl Mode {
    fn set(path: PathBuf, mode: u32) -> Self {
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
        Self(path)
    }
}

impl Drop for Mode {
    fn drop(&mut self) {
        let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
    }
}

/// A foreign directory of mode `000` named `lost+found` in `dir`, or `None`
/// where the permission does not apply, as for root.
fn lost_and_found(dir: &Path) -> Option<Mode> {
    let path = dir.join("lost+found");
    std::fs::create_dir(&path).unwrap();
    let mode = Mode::set(path.clone(), 0o000);
    if std::fs::read_dir(&path).is_ok() {
        eprintln!("permissions do not apply to this process; skipping");
        return None;
    }
    Some(mode)
}

/// I1: a new index whose root holds a `lost+found` it cannot open is
/// created, takes writes and commits, and reopens with everything. It
/// used to fail at its creation, as the lexical store syncs before it
/// writes its metadata.
#[tokio::test]
async fn a_new_index_beside_a_foreign_directory_takes_writes() {
    let dir = TempDir::new().unwrap();
    let Some(_foreign) = lost_and_found(dir.path()) else {
        return;
    };

    let engine = Engine::new(storage(dir.path()), schema()).await.unwrap();
    put_and_commit(&engine, 0..2).await;
    put_and_commit(&engine, 2..3).await;
    drop(engine);

    assert_holds(dir.path(), 3).await;
}

/// I2: an existing index whose root came to hold such a directory reopens,
/// takes writes and commits. Its first write used to fail.
#[tokio::test]
async fn an_existing_index_beside_a_foreign_directory_takes_writes() {
    let dir = TempDir::new().unwrap();
    let engine = Engine::new(storage(dir.path()), schema()).await.unwrap();
    put_and_commit(&engine, 0..2).await;
    drop(engine);
    let Some(_foreign) = lost_and_found(dir.path()) else {
        return;
    };

    let engine = Engine::new(storage(dir.path()), schema()).await.unwrap();
    put_and_commit(&engine, 2..3).await;
    drop(engine);

    assert_holds(dir.path(), 3).await;
}

/// I3: what the first sync leaves out does not reach the syncs after it:
/// `lexical/` made searchable but not listable after the first commit fails
/// the next commit, naming it, as the commit changed it and the sync of a
/// changed directory stays strict. The first sync's walk is not involved;
/// the unit tests of `FileStorage` hold that it does not leave out a
/// directory the storage changed.
#[tokio::test]
async fn a_directory_of_the_index_that_cannot_be_synced_fails_the_commit() {
    let dir = TempDir::new().unwrap();
    let engine = Engine::new(storage(dir.path()), schema()).await.unwrap();
    put_and_commit(&engine, 0..1).await;
    let lexical = dir.path().join("lexical");
    let mode = Mode::set(lexical.clone(), 0o300);
    if std::fs::read_dir(&lexical).is_ok() {
        eprintln!("permissions do not apply to this process; skipping");
        return;
    }

    engine.put_document("d1", document(1)).await.unwrap();
    let err = engine.commit().await.unwrap_err().to_string();
    assert!(
        err.contains(&lexical.display().to_string()),
        "the error does not name {}: {err}",
        lexical.display()
    );
    drop(mode);
}
