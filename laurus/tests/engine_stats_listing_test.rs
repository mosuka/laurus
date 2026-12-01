//! Issue #1824: `Engine::stats` reads the lexical store's document counts
//! without listing its directory. The lexical stats' segment count and size
//! list it, and the engine's stats report neither.

use std::path::Path;
use std::sync::Arc;

use laurus::lexical::TextOption;
use laurus::storage::Storage;
use laurus::storage::file::{FileStorage, FileStorageConfig, ListTrace};
use laurus::{Document, Engine, FieldOption, Schema};
use tempfile::TempDir;

fn schema() -> Schema {
    Schema::builder()
        .add_field("title", FieldOption::Text(TextOption::default()))
        .build()
}

fn storage(root: &Path) -> Arc<dyn Storage> {
    Arc::new(FileStorage::new(root, FileStorageConfig::new(root)).unwrap())
}

#[tokio::test]
async fn engine_stats_list_no_directory_of_the_lexical_store() {
    let dir = TempDir::new().unwrap();
    let root = dir.path();
    let engine = Engine::new(storage(root), schema()).await.unwrap();
    for (id, title) in [("a", "Rust"), ("b", "Go")] {
        engine
            .put_document(id, Document::builder().add_text("title", title).build())
            .await
            .unwrap();
        engine.commit().await.unwrap();
    }

    let trace = ListTrace::start();
    let stats = engine.stats().unwrap();
    let stats_dirs = trace.dirs();
    drop(trace);
    assert_eq!(stats.document_count, 2);

    // The trace sees the lexical directory when something lists it on this
    // thread: an open sweeps it.
    drop(engine);
    let trace = ListTrace::start();
    let reopened = Engine::new(storage(root), schema()).await.unwrap();
    let open_dirs = trace.dirs();
    drop(trace);
    drop(reopened);

    let lexical = root.join("lexical");
    assert!(
        open_dirs.contains(&lexical),
        "the open listed the lexical directory: {open_dirs:?}"
    );
    assert!(
        !stats_dirs.contains(&lexical),
        "Engine::stats listed the lexical directory: {stats_dirs:?}"
    );
}
