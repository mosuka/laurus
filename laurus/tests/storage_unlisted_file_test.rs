//! Issue #1914: a file that a listing or a manifest read cannot check is
//! an error, not a file that is not there.
//!
//! `FileStorage`'s listing left out a directory it could not list and a
//! symbolic link it could not follow, and `load_checksummed` read a file it
//! could not open as absent. A document store whose manifest and segment
//! could not be read then opened empty, and a commit wrote a new manifest
//! over the old one, after which the next open deleted the segment; a
//! lexical index or a vector field read as empty; and the commit generation
//! started again from 0. Each test here makes files or a directory
//! unreadable, checks that the engine reports an error naming them and
//! changes nothing, and finds everything once they are readable again.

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

/// An index under `dir` with `d0`-`d2` committed.
async fn filled(dir: &Path) {
    let engine = Engine::new(storage(dir), schema()).await.unwrap();
    for i in 0..3 {
        let doc = Document::builder()
            .add_text("body", format!("alpha w{i}"))
            .add_vector("v", vec![1.0, i as f32, 0.0, 0.0])
            .build();
        engine.put_document(&format!("d{i}"), doc).await.unwrap();
    }
    engine.commit().await.unwrap();
}

/// Files replaced with symlinks to themselves until put back.
struct Unreadable {
    files: Vec<(PathBuf, Vec<u8>)>,
}

impl Unreadable {
    fn new(dir: &Path, names: &[&str]) -> Self {
        let files = names
            .iter()
            .map(|name| {
                let path = dir.join(name);
                let bytes = std::fs::read(&path).unwrap();
                std::fs::remove_file(&path).unwrap();
                std::os::unix::fs::symlink(path.file_name().unwrap(), &path).unwrap();
                (path, bytes)
            })
            .collect();
        Self { files }
    }

    /// Whether every file is still the symlink, rather than written over.
    fn untouched(&self) -> bool {
        self.files.iter().all(|(path, _)| {
            std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink())
        })
    }

    fn put_back(self) {
        for (path, bytes) in self.files {
            std::fs::remove_file(&path).unwrap();
            std::fs::write(&path, bytes).unwrap();
        }
    }
}

/// A directory set to mode `0300` (searchable, not listable) until dropped,
/// which puts mode `0700` back, also when an assertion fails, so that the
/// temporary directory can be removed.
struct Unlistable(PathBuf);

impl Unlistable {
    fn new(path: PathBuf) -> Self {
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o300)).unwrap();
        Self(path)
    }
}

impl Drop for Unlistable {
    fn drop(&mut self) {
        let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
    }
}

/// Assert that `error` names `what`, so that another failure does not pass
/// for this one.
fn assert_names(error: &str, what: &str) {
    assert!(
        error.contains(what),
        "the error does not name {what}: {error}"
    );
}

async fn lexical_hits(engine: &Engine) -> Result<usize, String> {
    let request = SearchRequestBuilder::new()
        .lexical_query(LexicalSearchQuery::from("body:alpha"))
        .limit(100)
        .build();
    engine
        .search(request)
        .await
        .map(|r| r.results.len())
        .map_err(|e| e.to_string())
}

async fn vector_hits(engine: &Engine) -> Result<usize, String> {
    let request = SearchRequestBuilder::new()
        .vector_query(VectorSearchQuery::Vectors(vec![QueryVector {
            vector: Vector::new(vec![1.0, 0.0, 0.0, 0.0]),
            weight: 1.0,
            fields: Some(vec!["v".to_string()]),
        }]))
        .limit(100)
        .build();
    engine
        .search(request)
        .await
        .map(|r| r.results.len())
        .map_err(|e| e.to_string())
}

/// Assert that the index under `dir` holds `d0`-`d2` in every store.
async fn assert_complete(dir: &Path) {
    let engine = Engine::new(storage(dir), schema()).await.unwrap();
    assert_eq!(lexical_hits(&engine).await, Ok(3));
    assert_eq!(vector_hits(&engine).await, Ok(3));
    for i in 0..3 {
        let id = format!("d{i}");
        assert_eq!(engine.get_documents(&id).await.unwrap().len(), 1, "{id}");
    }
}

/// Open the index under `dir`, which must fail, or else `read` must fail,
/// with an error naming `what`; then try a put and a commit if it opened.
async fn assert_fails_naming(dir: &Path, what: &str) {
    match Engine::new(storage(dir), schema()).await {
        Err(e) => assert_names(&e.to_string(), what),
        Ok(engine) => {
            let lexical = lexical_hits(&engine).await;
            let vector = vector_hits(&engine).await;
            let docs = engine.get_documents("d0").await.map_err(|e| e.to_string());
            let failed = [lexical.err(), vector.err(), docs.err()];
            let error = failed
                .iter()
                .flatten()
                .find(|e| e.contains(what))
                .unwrap_or_else(|| panic!("no read failed naming {what}: {failed:?}"));
            assert_names(error, what);
            let doc = Document::builder().add_text("body", "alpha").build();
            if engine.put_document("n0", doc).await.is_ok() {
                let _ = engine.commit().await;
            }
        }
    }
}

/// U1: the document store's manifest and segment, both unreadable. The
/// store used to open empty, and a commit wrote a new manifest over the
/// old one, after which the next open deleted the segment.
#[tokio::test]
async fn an_unreadable_document_manifest_and_segment_fail_and_are_kept() {
    let dir = TempDir::new().unwrap();
    filled(dir.path()).await;
    let files = Unreadable::new(
        dir.path(),
        &[
            "documents/segments.json",
            "documents/doc_segment_000000.docs",
        ],
    );

    assert_fails_naming(dir.path(), "documents/").await;

    assert!(files.untouched(), "a file was written over");
    files.put_back();
    assert_complete(dir.path()).await;
}

/// U2: the lexical manifest and segment, both unreadable; the index used to
/// open empty.
#[tokio::test]
async fn an_unreadable_lexical_manifest_and_segment_fail_and_are_kept() {
    let dir = TempDir::new().unwrap();
    filled(dir.path()).await;
    let files = Unreadable::new(
        dir.path(),
        &["lexical/segments.json", "lexical/segment_000000.cfs"],
    );

    assert_fails_naming(dir.path(), "lexical/").await;

    assert!(files.untouched(), "a file was written over");
    files.put_back();
    assert_complete(dir.path()).await;
}

/// U3 and U4: a store's directory that can be searched but not listed
/// (mode `0300`), so that its files open by name and a listing of it is
/// empty; the store used to open empty.
#[tokio::test]
async fn an_unlistable_store_directory_fails() {
    for sub in ["documents", "vector/v"] {
        let dir = TempDir::new().unwrap();
        filled(dir.path()).await;
        let path = dir.path().join(sub);
        let unlistable = Unlistable::new(path.clone());
        // Root passes the permission check, so the case cannot be made.
        if std::fs::read_dir(&path).is_ok() {
            continue;
        }

        assert_fails_naming(dir.path(), sub).await;

        drop(unlistable);
        assert_complete(dir.path()).await;
    }
}

/// U5: `commit_generation.json` unreadable. The generation used to read as
/// 0, and the next commit wrote 1 over the file.
#[tokio::test]
async fn an_unreadable_commit_generation_fails_the_open() {
    let dir = TempDir::new().unwrap();
    filled(dir.path()).await;
    let before = Engine::new(storage(dir.path()), schema())
        .await
        .unwrap()
        .stats()
        .unwrap()
        .commit_generation;
    assert!(before > 0, "the generation was never saved");
    let file = Unreadable::new(dir.path(), &["commit_generation.json"]);

    match Engine::new(storage(dir.path()), schema()).await {
        Ok(engine) => panic!(
            "the open did not fail: generation {:?}",
            engine.stats().map(|s| s.commit_generation)
        ),
        Err(e) => assert_names(&e.to_string(), "commit_generation.json"),
    }

    assert!(file.untouched(), "the file was written over");
    file.put_back();
    let engine = Engine::new(storage(dir.path()), schema()).await.unwrap();
    assert_eq!(engine.stats().unwrap().commit_generation, before);
}

/// U6: what cannot be a file the engine wrote is still skipped: a dangling
/// symlink and a name that is not UTF-8 in `documents/`, and a readable
/// foreign file there, fail neither the open nor a commit.
#[tokio::test]
async fn a_dangling_link_and_a_foreign_file_are_still_skipped() {
    let dir = TempDir::new().unwrap();
    filled(dir.path()).await;
    let documents = dir.path().join("documents");
    std::os::unix::fs::symlink("nowhere.docs", documents.join("dangling.docs")).unwrap();
    // APFS refuses a name that is not UTF-8.
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::ffi::OsStrExt;
        std::fs::write(
            documents.join(std::ffi::OsStr::from_bytes(b"\xff.docs")),
            b"x",
        )
        .unwrap();
    }
    std::fs::write(documents.join(".DS_Store"), b"x").unwrap();

    let engine = Engine::new(storage(dir.path()), schema()).await.unwrap();
    let doc = Document::builder().add_text("body", "beta").build();
    engine.put_document("n0", doc).await.unwrap();
    engine.commit().await.unwrap();
    drop(engine);
    assert_complete(dir.path()).await;
}

/// U7: an unreadable entry beside the stores whose name starts with a
/// store's, as a backup `documents.bak/`, is outside every store's
/// namespace, so it fails neither the open nor the reads; and a symlink
/// to itself there fails no commit either.
///
/// A directory there that cannot be opened still fails the first commit,
/// at `FileStorage`'s first sync, which opens every directory under its
/// root (Issue #1920); so it is made readable again before the commit.
#[tokio::test]
async fn an_unreadable_sibling_of_a_store_is_not_listed() {
    let dir = TempDir::new().unwrap();
    filled(dir.path()).await;
    let backup = dir.path().join("documents.bak");
    std::fs::create_dir(&backup).unwrap();
    std::fs::write(backup.join("doc_segment_000000.docs"), b"x").unwrap();
    let backup = Unlistable::new(backup);
    for name in ["lexical-loop", "vector.old"] {
        std::os::unix::fs::symlink(name, dir.path().join(name)).unwrap();
    }

    assert_complete(dir.path()).await;

    drop(backup);
    let engine = Engine::new(storage(dir.path()), schema()).await.unwrap();
    let doc = Document::builder().add_text("body", "beta").build();
    engine.put_document("n0", doc).await.unwrap();
    engine.commit().await.unwrap();
    drop(engine);
    assert_complete(dir.path()).await;
}
