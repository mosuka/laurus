//! Issue #1812: opening a store deletes the files its manifest does not name
//! only after a sync of the storage succeeds.
//!
//! When the storage sync after a manifest's rename fails, the new manifest
//! is published, and each store keeps the files of the segments it replaced,
//! in case a crash brings back the previous manifest, which names them
//! (Issue #1542). The lexical, vector and document stores delete such files
//! when they open. They used to delete them without syncing the storage
//! first: a power loss before the next directory sync could then bring back
//! the previous manifest without the files it names.
//!
//! These tests open an engine over a storage that records each `sync` and
//! each deletion in order, with a file that no manifest names planted in each
//! store's directory.

use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use laurus::lexical::TextOption;
use laurus::storage::memory::MemoryStorage;
use laurus::storage::{FileMetadata, LoadingMode, Storage, StorageInput, StorageOutput};
use laurus::vector::{FlatOption, QueryVector, Vector, VectorSearchQuery};
use laurus::{
    Document, Engine, FieldOption, LaurusError, LexicalSearchQuery, Result, Schema,
    SearchRequestBuilder,
};

/// The vector field of the tests' engine.
const FIELD: &str = "vec";

/// A file in each store's directory that no manifest names, by store: the
/// segment numbers are far above any the tests' commits reach.
const PLANTED: [(&str, &str); 3] = [
    ("lexical", "lexical/segment_999999.dict"),
    ("vector", "vector/vec/segment_999999.flat"),
    ("document", "documents/doc_segment_999999.docs"),
];

/// A [`MemoryStorage`] that records the calls to `sync` and `delete_file`
/// in order, and fails `sync` while armed. It takes no lock, so a test can
/// reopen the index over it after forgetting the engine: forgetting runs no
/// drop-time commit.
#[derive(Debug)]
struct RecordingStorage {
    inner: Arc<dyn Storage>,
    fail_sync: AtomicBool,
    calls: Mutex<Vec<String>>,
}

impl RecordingStorage {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(MemoryStorage::new(Default::default())),
            fail_sync: AtomicBool::new(false),
            calls: Mutex::new(Vec::new()),
        })
    }

    /// The calls recorded so far: `sync ok`, `sync failed` and
    /// `delete <name>`.
    fn calls(&self) -> Vec<String> {
        self.calls.lock().unwrap().clone()
    }

    fn clear(&self) {
        self.calls.lock().unwrap().clear();
    }

    fn record(&self, call: String) {
        self.calls.lock().unwrap().push(call);
    }
}

impl Storage for RecordingStorage {
    fn loading_mode(&self) -> LoadingMode {
        self.inner.loading_mode()
    }
    fn open_input(&self, name: &str) -> Result<Box<dyn StorageInput>> {
        self.inner.open_input(name)
    }
    fn create_output(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
        self.inner.create_output(name)
    }
    fn create_output_append(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
        self.inner.create_output_append(name)
    }
    fn file_exists(&self, name: &str) -> bool {
        self.inner.file_exists(name)
    }
    fn delete_file(&self, name: &str) -> Result<()> {
        self.record(format!("delete {name}"));
        self.inner.delete_file(name)
    }
    fn list_files(&self) -> Result<Vec<String>> {
        self.inner.list_files()
    }
    fn list_files_with_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        self.inner.list_files_with_prefix(prefix)
    }
    fn file_size(&self, name: &str) -> Result<u64> {
        self.inner.file_size(name)
    }
    fn metadata(&self, name: &str) -> Result<FileMetadata> {
        self.inner.metadata(name)
    }
    fn rename_file(&self, old_name: &str, new_name: &str) -> Result<()> {
        self.inner.rename_file(old_name, new_name)
    }
    fn create_temp_output(&self, prefix: &str) -> Result<(String, Box<dyn StorageOutput>)> {
        self.inner.create_temp_output(prefix)
    }
    fn sync(&self) -> Result<()> {
        if self.fail_sync.load(Ordering::SeqCst) {
            self.record("sync failed".to_string());
            return Err(LaurusError::storage("injected sync failure"));
        }
        self.record("sync ok".to_string());
        self.inner.sync()
    }
    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

/// An engine over `storage` with a text field, `title`, and a 2-dimensional
/// flat vector field, [`FIELD`].
async fn engine(storage: &Arc<RecordingStorage>) -> Engine {
    let schema = Schema::builder()
        .add_field("title", FieldOption::Text(TextOption::default()))
        .add_field(FIELD, FieldOption::Flat(FlatOption::default().dimension(2)))
        .build();
    let storage: Arc<dyn Storage> = storage.clone();
    Engine::new(storage, schema).await.unwrap()
}

/// A storage holding an index with one committed document, `d1`, and, when
/// `plant` is set, the [`PLANTED`] files. The engine that wrote it is
/// forgotten, and the calls it made are cleared.
async fn prepared(plant: bool) -> Arc<RecordingStorage> {
    let storage = RecordingStorage::new();
    let engine = engine(&storage).await;
    let doc = Document::builder()
        .add_text("title", "alpha")
        .add_vector(FIELD, vec![1.0, 0.0])
        .build();
    engine.put_document("d1", doc).await.unwrap();
    engine.commit().await.unwrap();
    std::mem::forget(engine);
    if plant {
        for (_, name) in PLANTED {
            let mut output = storage.create_output(name).unwrap();
            output.write_all(b"not named by any manifest").unwrap();
            output.close().unwrap();
            assert!(storage.file_exists(name), "{name} must be planted");
        }
    }
    storage.clear();
    storage
}

/// Whether `engine` finds `d1` by its title and by its vector.
async fn finds_d1(engine: &Engine) -> bool {
    let lexical = SearchRequestBuilder::new()
        .lexical_query(LexicalSearchQuery::Dsl("title:alpha".to_string()))
        .limit(10)
        .build();
    let vector = SearchRequestBuilder::new()
        .vector_query(VectorSearchQuery::Vectors(vec![QueryVector {
            vector: Vector::new(vec![1.0, 0.0]),
            weight: 1.0,
            fields: Some(vec![FIELD.to_string()]),
        }]))
        .limit(10)
        .build();
    let mut found = true;
    for request in [lexical, vector] {
        let hits = engine.search(request).await.unwrap().results;
        found &= hits.iter().any(|hit| hit.id == "d1");
    }
    found
}

/// The open, with `sync` failing, keeps every planted file, and the index
/// still opens and serves `d1`: deleting a file a previous manifest may
/// name, before that manifest's replacement is durable, could lose it.
#[tokio::test(flavor = "multi_thread")]
async fn an_open_whose_sync_fails_deletes_nothing() {
    let storage = prepared(true).await;
    storage.fail_sync.store(true, Ordering::SeqCst);
    let engine = engine(&storage).await;
    storage.fail_sync.store(false, Ordering::SeqCst);

    let calls = storage.calls();
    let mut problems = Vec::new();
    for (store, name) in PLANTED {
        if !storage.file_exists(name) {
            problems.push(format!(
                "{store}: {name} was deleted although the sync failed: {calls:?}"
            ));
        }
    }
    let failed_syncs = calls.iter().filter(|call| *call == "sync failed").count();
    if failed_syncs < PLANTED.len() {
        problems.push(format!(
            "each of the {} stores must try a sync before deleting, but {failed_syncs} did: \
             {calls:?}",
            PLANTED.len()
        ));
    }
    if !finds_d1(&engine).await {
        problems.push("d1 is not found after the open".to_string());
    }
    assert!(problems.is_empty(), "{problems:#?}");
}

/// The open, with `sync` working, deletes every planted file, each after a
/// sync that succeeded. The sync need not be the store's own: the engine
/// opens the lexical store first, and the first sync of a storage makes
/// durable every directory it can list, the stores' own included. That each
/// store syncs before it deletes is held
/// by [`an_open_whose_sync_fails_deletes_nothing`].
#[tokio::test(flavor = "multi_thread")]
async fn an_open_deletes_unnamed_files_after_a_sync() {
    let storage = prepared(true).await;
    let engine = engine(&storage).await;

    let calls = storage.calls();
    let mut problems = Vec::new();
    for (store, name) in PLANTED {
        if storage.file_exists(name) {
            problems.push(format!("{store}: {name} was not deleted: {calls:?}"));
            continue;
        }
        let deleted = calls
            .iter()
            .position(|call| *call == format!("delete {name}"));
        let synced = calls.iter().position(|call| call == "sync ok");
        match (deleted, synced) {
            (Some(deleted), Some(synced)) if synced < deleted => {}
            _ => problems.push(format!(
                "{store}: {name} was deleted before any sync succeeded: {calls:?}"
            )),
        }
    }
    if !finds_d1(&engine).await {
        problems.push("d1 is not found after the open".to_string());
    }
    assert!(problems.is_empty(), "{problems:#?}");
}

/// An open with nothing to delete does not sync, so it costs what it did
/// before Issue #1812.
#[tokio::test(flavor = "multi_thread")]
async fn an_open_with_nothing_to_delete_does_not_sync() {
    let storage = prepared(false).await;
    let engine = engine(&storage).await;

    let calls = storage.calls();
    assert!(
        !calls.iter().any(|call| call.starts_with("sync")),
        "an open with nothing to delete must not sync: {calls:?}"
    );
    assert!(finds_d1(&engine).await, "d1 must be found after the open");
}

/// The ids a search of [`FIELD`] by `vector` finds, sorted.
async fn vector_ids(engine: &Engine, vector: [f32; 2]) -> Vec<String> {
    let request = SearchRequestBuilder::new()
        .vector_query(VectorSearchQuery::Vectors(vec![QueryVector {
            vector: Vector::new(vector.to_vec()),
            weight: 1.0,
            fields: Some(vec![FIELD.to_string()]),
        }]))
        .limit(10)
        .build();
    let mut ids: Vec<String> = engine
        .search(request)
        .await
        .unwrap()
        .results
        .into_iter()
        .map(|hit| hit.id)
        .collect();
    ids.sort();
    ids
}

/// A vector segment file that an open keeps, because its sync failed, is
/// never taken as a new segment's. A new segment's writer loads a file it
/// finds under its id, so a full merge that took the kept file's id would
/// write the kept vectors back, and then forget the deletion marks it
/// merged away: deleted documents would come back.
///
/// The kept file stands for a merge's output that a crash left unpublished:
/// a copy of the field's segment, under the id the field's next segment
/// takes.
#[tokio::test(flavor = "multi_thread")]
async fn a_vector_segment_file_an_open_keeps_is_not_taken_by_a_new_segment() {
    let storage = RecordingStorage::new();
    let engine = engine(&storage).await;
    let vectors = [
        ("d1", [1.0, 0.0]),
        ("d2", [0.0, 1.0]),
        ("d3", [-1.0, 0.0]),
        ("d4", [0.0, -1.0]),
    ];
    for (id, vector) in vectors {
        let doc = Document::builder()
            .add_text("title", id)
            .add_vector(FIELD, vector.to_vec())
            .build();
        engine.put_document(id, doc).await.unwrap();
    }
    engine.commit().await.unwrap();
    std::mem::forget(engine);

    let segment = "vector/vec/segment_000000.flat";
    let kept = "vector/vec/segment_000001.flat";
    assert!(
        storage.file_exists(segment),
        "the field's segment is {segment}"
    );
    assert!(
        !storage.file_exists(kept),
        "{kept} must be the next segment's name"
    );
    let mut bytes = Vec::new();
    storage
        .open_input(segment)
        .unwrap()
        .read_to_end(&mut bytes)
        .unwrap();
    let mut output = storage.create_output(kept).unwrap();
    output.write_all(&bytes).unwrap();
    output.close().unwrap();

    storage.fail_sync.store(true, Ordering::SeqCst);
    let engine = self::engine(&storage).await;
    storage.fail_sync.store(false, Ordering::SeqCst);
    assert!(
        storage.file_exists(kept),
        "the open must keep {kept}, as its sync failed"
    );

    // Deleting half the documents crosses the auto-compaction threshold, so
    // the commit runs a full merge into a new segment.
    engine.delete_documents("d1").await.unwrap();
    engine.delete_documents("d2").await.unwrap();
    engine.commit().await.unwrap();
    assert!(
        !storage.file_exists(segment),
        "the commit must have merged {segment} away: {:?}",
        storage.list_files().unwrap()
    );

    assert_eq!(
        vector_ids(&engine, [1.0, 0.0]).await,
        ["d3", "d4"],
        "the deleted d1 and d2 must not come back from the kept file"
    );
}
