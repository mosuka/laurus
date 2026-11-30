//! Issue #1799: listing one store's files does not read the other stores'
//! files.
//!
//! An engine keeps its lexical, vector and document stores each under a
//! `PrefixedStorage` over one `FileStorage` at the index root, and its WAL
//! in the root itself. A store's listing used to read every file of the
//! index, and the document store adds a file on every commit, so a lexical
//! merge and every open read more and more of them. Now a listing reads only
//! the directories that can hold the files it lists.

use std::path::Path;
use std::sync::Arc;

use laurus::lexical::TextOption;
use laurus::storage::file::{FileStorage, FileStorageConfig, ListTrace};
use laurus::vector::FlatOption;
use laurus::{DataValue, DistanceMetric, Document, Engine, FieldOption, Schema, Storage};

fn schema() -> Schema {
    Schema::builder()
        .add_field("title", FieldOption::Text(TextOption::default()))
        .add_field(
            "embedding",
            FieldOption::Flat(FlatOption {
                dimension: 4,
                distance: DistanceMetric::Euclidean,
                ..FlatOption::default()
            }),
        )
        .build()
}

fn document(i: usize) -> Document {
    Document::builder()
        .add_field("title", DataValue::Text(format!("title {i}")))
        .add_field(
            "embedding",
            DataValue::Vector(vec![i as f32, 0.5, 0.25, 0.125]),
        )
        .build()
}

fn file_storage(root: &Path) -> Arc<dyn Storage> {
    Arc::new(FileStorage::new(root, FileStorageConfig::new(root)).unwrap())
}

/// Opening an engine reads the root (for the WAL), the lexical and vector
/// stores' directories, and the document store's own directory once, for
/// the files its manifest does not name (Issue #1798), and no directory
/// under it.
#[tokio::test]
async fn opening_an_engine_reads_the_document_store_s_directory_once() {
    // Declared before the engine, so that the engine is dropped first.
    let dir = tempfile::TempDir::new().unwrap();
    let root = dir.path();
    let engine = Engine::new(file_storage(root), schema()).await.unwrap();
    for i in 0..5 {
        engine
            .put_document(&format!("doc{i}"), document(i))
            .await
            .unwrap();
        engine.commit().await.unwrap();
    }
    drop(engine);
    let documents = root.join("documents");
    assert!(
        std::fs::read_dir(&documents).unwrap().count() > 1,
        "precondition: the document store has files"
    );

    let trace = ListTrace::start();
    let engine = Engine::new(file_storage(root), schema()).await.unwrap();
    let dirs = trace.dirs();
    drop(trace);
    drop(engine);

    for read in [
        root.to_path_buf(),
        root.join("lexical"),
        root.join("vector"),
    ] {
        assert!(dirs.contains(&read), "{read:?} was not read: {dirs:?}");
    }
    let read_documents: Vec<_> = dirs.iter().filter(|d| d.starts_with(&documents)).collect();
    assert_eq!(
        read_documents,
        [&documents],
        "read the document store's {read_documents:?}"
    );
}
