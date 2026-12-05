//! Issue #1875: `update_field` records a field in `pending_reindex`, and
//! saves the schema, before it discards the field's data.
//!
//! It recorded the field only once the stores had discarded the data, and
//! saved the schema after that. A crash in between, or a schema-persist hook
//! that failed, left the data discarded and the saved schema without the
//! record. The index then opened under the saved schema with the field empty
//! and nothing reporting it, or, after a lexical change the index refuses to
//! open back under (Issue #1873), under the changed option with nothing
//! reporting it either.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use tempfile::TempDir;

use laurus::lexical::{NumericRangeQuery, TermQuery};
use laurus::storage::file::FileStorageConfig;
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use laurus::storage::{
    FileMetadata, LoadingMode, Storage, StorageConfig, StorageFactory, StorageInput, StorageOutput,
};
use laurus::vector::Vector;
use laurus::{
    DistanceMetric, Document, Engine, FieldChangeKind, FieldOption, FlatOption, IntegerOption,
    LaurusError, LexicalSearchQuery, QuantizationMethod, QueryVector, Result, Schema,
    SchemaPersistHook, SearchRequestBuilder, TextOption, UpdateFieldOptions, VectorSearchQuery,
};

const REINDEX: UpdateFieldOptions = UpdateFieldOptions {
    reindex: true,
    dry_run: false,
};

const DIM: usize = 4;

// --- options and documents ---

fn unstored() -> TextOption {
    TextOption::default().stored(false)
}

fn integer() -> FieldOption {
    FieldOption::Integer(IntegerOption::default().stored(true))
}

fn flat(distance: DistanceMetric) -> FieldOption {
    FieldOption::Flat(FlatOption {
        dimension: DIM,
        distance,
        quantizer: QuantizationMethod::Float16,
        ..FlatOption::default()
    })
}

/// `v` as `option`, and the text field `body`.
fn schema(option: FieldOption) -> Schema {
    Schema::builder()
        .add_field("v", option)
        .add_field("body", FieldOption::Text(TextOption::default()))
        .build()
}

/// `schema` with `v` as `option`.
fn with_v(schema: &Schema, option: FieldOption) -> Schema {
    let mut schema = schema.clone();
    schema.fields.insert("v".to_string(), option);
    schema
}

/// The value document `i` has in `v` under `option`.
fn doc(option: &FieldOption, i: u32) -> Document {
    let builder = Document::builder().add_text("body", "common");
    match option {
        FieldOption::Integer(_) => builder.add_integer("v", i64::from(i) * 100),
        FieldOption::Text(_) => builder.add_text("v", "alpha"),
        FieldOption::Flat(_) => builder.add_vector("v", vec![i as f32, 1.0, 0.0, 0.0]),
        other => panic!("no document for {other:?}"),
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
}

/// A change of `v` that discards its data.
struct Case {
    what: &'static str,
    from: FieldOption,
    to: FieldOption,
    /// Whether the index opens back under `from` once the change has
    /// rewritten the field: a lexical change back that rewrites the
    /// segments is refused (Issue #1873).
    opens_under_from: bool,
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            what: "lexical, another analyzer of a field not stored",
            from: FieldOption::Text(unstored()),
            to: FieldOption::Text(unstored().analyzer("keyword")),
            opens_under_from: false,
        },
        Case {
            what: "lexical, term_vectors turned on for a field not stored",
            from: FieldOption::Text(unstored().term_vectors(false)),
            to: FieldOption::Text(unstored().term_vectors(true)),
            opens_under_from: true,
        },
        Case {
            what: "vector, another distance",
            from: flat(DistanceMetric::Euclidean),
            to: flat(DistanceMetric::Cosine),
            opens_under_from: true,
        },
        Case {
            what: "lexical to vector",
            from: integer(),
            to: flat(DistanceMetric::Euclidean),
            opens_under_from: true,
        },
        Case {
            what: "vector to lexical",
            from: flat(DistanceMetric::Euclidean),
            to: integer(),
            opens_under_from: true,
        },
    ]
}

// --- the schema-persist hook ---

/// What a schema-persist hook saved, and when it fails.
struct Saves {
    /// The index directory, copied as a crash would leave it, into `crash`,
    /// when a save fails.
    index: Option<PathBuf>,
    crash: Option<PathBuf>,
    calls: AtomicUsize,
    /// Fail the first call from now on.
    fail_first: AtomicBool,
    /// Fail a call whose schema gives `v` this option.
    fail_with: Mutex<Option<FieldOption>>,
    saved: Mutex<Vec<Schema>>,
}

impl Saves {
    fn new(index: Option<&Path>, crash: Option<&Path>) -> Arc<Self> {
        Arc::new(Self {
            index: index.map(Path::to_path_buf),
            crash: crash.map(Path::to_path_buf),
            calls: AtomicUsize::new(0),
            fail_first: AtomicBool::new(false),
            fail_with: Mutex::new(None),
            saved: Mutex::new(Vec::new()),
        })
    }

    fn hook(self: &Arc<Self>) -> SchemaPersistHook {
        let saves = Arc::clone(self);
        Arc::new(move |schema: &Schema| {
            saves.calls.fetch_add(1, Ordering::SeqCst);
            let changed = saves
                .fail_with
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|option| format!("{:?}", schema.fields["v"]) == format!("{option:?}"));
            if saves.fail_first.swap(false, Ordering::SeqCst) || changed {
                if let (Some(index), Some(crash)) = (&saves.index, &saves.crash) {
                    copy_dir(index, crash);
                }
                return Err(LaurusError::storage("injected failure: save the schema"));
            }
            saves.saved.lock().unwrap().push(schema.clone());
            Ok(())
        })
    }

    /// Count the calls from now on, and forget what was saved before.
    fn reset(&self) {
        self.calls.store(0, Ordering::SeqCst);
        self.saved.lock().unwrap().clear();
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn saved(&self) -> Vec<Schema> {
        self.saved.lock().unwrap().clone()
    }
}

/// Copy `from` into `to`, without the engine's lock, which a crash leaves
/// and the user removes before the next open.
fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        if entry.file_name() == "engine.lock" {
            continue;
        }
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), &target).unwrap();
        }
    }
}

fn file_storage(dir: &Path) -> Arc<dyn Storage> {
    StorageFactory::create(StorageConfig::File(FileStorageConfig::new(dir))).unwrap()
}

/// An engine over `dir` with `v` as `option`, saving through `saves`, and
/// `d1`–`d4` committed.
async fn filled(dir: &Path, option: &FieldOption, saves: &Arc<Saves>) -> Engine {
    let engine = Engine::builder(file_storage(dir), schema(option.clone()))
        .persist_schema_with(saves.hook())
        .build()
        .await
        .unwrap();
    put(&engine, option, 1..=4).await;
    engine.commit().await.unwrap();
    engine
}

/// An engine over a copy of `dir`, opened under `schema`, with the copy.
async fn open_copy(dir: &Path, schema: Schema) -> std::result::Result<(TempDir, Engine), String> {
    let copy = TempDir::new().unwrap();
    copy_dir(dir, copy.path());
    let engine = Engine::new(file_storage(copy.path()), schema)
        .await
        .map_err(|e| e.to_string())?;
    Ok((copy, engine))
}

// --- searches ---

async fn ids(
    engine: &Engine,
    request: SearchRequestBuilder,
) -> std::result::Result<Vec<String>, String> {
    engine
        .search(request.limit(100).build())
        .await
        .map(|response| {
            let mut ids: Vec<String> = response.results.into_iter().map(|hit| hit.id).collect();
            ids.sort();
            ids
        })
        .map_err(|e| e.to_string())
}

/// The ids `v` finds under `option`: a range, the term `alpha`, or the
/// nearest vectors.
async fn found(engine: &Engine, option: &FieldOption) -> std::result::Result<Vec<String>, String> {
    let request = SearchRequestBuilder::new();
    let request = match option {
        FieldOption::Integer(_) => request.lexical_query(LexicalSearchQuery::Obj(Box::new(
            NumericRangeQuery::i64_range("v", Some(0), Some(10_000)),
        ))),
        FieldOption::Text(_) => request.lexical_query(LexicalSearchQuery::Obj(Box::new(
            TermQuery::new("v", "alpha"),
        ))),
        _ => request.vector_query(VectorSearchQuery::Vectors(vec![QueryVector {
            vector: Vector::new(vec![2.0, 1.0, 0.0, 0.0]),
            weight: 1.0,
            fields: Some(vec!["v".to_string()]),
        }])),
    };
    ids(engine, request).await
}

/// The ids `body:common` finds: every document.
async fn all(engine: &Engine) -> std::result::Result<Vec<String>, String> {
    ids(
        engine,
        SearchRequestBuilder::new().lexical_query(LexicalSearchQuery::from("body:common")),
    )
    .await
}

/// `d<i>` for each of `range`, sorted as [`ids`] sorts.
fn named(range: std::ops::RangeInclusive<u32>) -> Vec<String> {
    let mut ids: Vec<String> = range.map(|i| format!("d{i}")).collect();
    ids.sort();
    ids
}

/// Push to `failures` what `engine`, which should report `v` as having
/// lost its data, gets wrong: `pending_reindex` without `v`, `v` finding a
/// document under `option`, or a document missing.
async fn check_reported(
    failures: &mut Vec<String>,
    what: &str,
    engine: &Engine,
    option: &FieldOption,
) {
    let pending = engine.schema().pending_reindex;
    if !pending.contains("v") {
        failures.push(format!("{what}: pending_reindex is {pending:?}"));
    }
    let in_v = found(engine, option).await;
    if in_v != Ok(Vec::new()) {
        failures.push(format!("{what}: v finds {in_v:?}"));
    }
    let every = all(engine).await;
    if every != Ok(named(1..=4)) {
        failures.push(format!("{what}: body:common finds {every:?}"));
    }
}

// --- a crash or a failed save after the data is discarded ---

/// A crash where the schema with the change would be saved, and a failure
/// to save it, leave the schema saved before the data was discarded, which
/// records `v`. The index opens under it, or, where the change back would
/// rewrite the lexical segments, under it with the new option, and reports
/// `v` either way.
#[tokio::test(flavor = "multi_thread")]
async fn a_crash_before_the_changed_schema_is_saved_leaves_the_field_recorded() {
    let mut failures = Vec::new();
    for case in cases() {
        let what = case.what;
        let dir = TempDir::new().unwrap();
        let crash = TempDir::new().unwrap();
        let crashed = crash.path().join("index");
        let saves = Saves::new(Some(dir.path()), Some(&crashed));
        let engine = filled(dir.path(), &case.from, &saves).await;
        saves.reset();
        *saves.fail_with.lock().unwrap() = Some(case.to.clone());
        if engine
            .update_field("v", case.to.clone(), REINDEX)
            .await
            .is_ok()
        {
            failures.push(format!("{what}: the failed save was not returned"));
            continue;
        }
        drop(engine);

        // What `schema.toml` holds: the last schema saved, or the one the
        // index was created with.
        let saved = saves
            .saved()
            .pop()
            .unwrap_or_else(|| schema(case.from.clone()));
        if !saved.pending_reindex.contains("v") {
            failures.push(format!(
                "{what}: the saved schema does not record v: {:?}",
                saved.pending_reindex
            ));
        }
        if format!("{:?}", saved.fields["v"]) != format!("{:?}", case.from) {
            failures.push(format!(
                "{what}: the saved schema has {:?}",
                saved.fields["v"]
            ));
        }

        for (state, path) in [
            ("crash", crashed.clone()),
            ("failed save", dir.path().into()),
        ] {
            let what = format!("{what}, {state}");
            match open_copy(&path, saved.clone()).await {
                Ok((_copy, engine)) if case.opens_under_from => {
                    check_reported(
                        &mut failures,
                        &format!("{what}, saved"),
                        &engine,
                        &case.from,
                    )
                    .await;
                }
                Ok(_) => failures.push(format!("{what}: opened under the saved schema")),
                Err(e) if case.opens_under_from => {
                    failures.push(format!("{what}: the saved schema does not open: {e}"));
                }
                Err(_) => {}
            }
            match open_copy(&path, with_v(&saved, case.to.clone())).await {
                Ok((_copy, engine)) => {
                    check_reported(
                        &mut failures,
                        &format!("{what}, changed"),
                        &engine,
                        &case.to,
                    )
                    .await;
                }
                Err(e) => failures.push(format!("{what}: the changed schema does not open: {e}")),
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

// --- a failed save before the data is discarded ---

/// A failure to save the schema that records `v`, before the data is
/// discarded, fails the change with nothing changed: the schema, the data,
/// and the index reopened under the schema it had.
#[tokio::test(flavor = "multi_thread")]
async fn a_failed_save_before_the_data_is_discarded_changes_nothing() {
    let mut failures = Vec::new();
    for case in cases() {
        let what = case.what;
        let dir = TempDir::new().unwrap();
        let saves = Saves::new(None, None);
        let engine = filled(dir.path(), &case.from, &saves).await;
        saves.reset();
        saves.fail_first.store(true, Ordering::SeqCst);
        if engine
            .update_field("v", case.to.clone(), REINDEX)
            .await
            .is_ok()
        {
            failures.push(format!("{what}: the failed save was not returned"));
            continue;
        }
        if saves.calls() != 1 {
            failures.push(format!(
                "{what}: the hook was called {} times",
                saves.calls()
            ));
        }
        let schema_now = engine.schema();
        if format!("{:?}", schema_now.fields["v"]) != format!("{:?}", case.from) {
            failures.push(format!(
                "{what}: the schema has {:?}",
                schema_now.fields["v"]
            ));
        }
        if !schema_now.pending_reindex.is_empty() {
            failures.push(format!(
                "{what}: pending_reindex is {:?}",
                schema_now.pending_reindex
            ));
        }
        let in_v = found(&engine, &case.from).await;
        if in_v != Ok(named(1..=4)) {
            failures.push(format!("{what}: v finds {in_v:?}"));
        }
        drop(engine);

        match open_copy(dir.path(), schema(case.from.clone())).await {
            Ok((_copy, engine)) => {
                let in_v = found(&engine, &case.from).await;
                if in_v != Ok(named(1..=4)) {
                    failures.push(format!("{what}, reopened: v finds {in_v:?}"));
                }
            }
            Err(e) => failures.push(format!("{what}: the index does not reopen: {e}")),
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

// --- a lexical rebuild that discards nothing ---

/// A lexical rebuild that can discard data records `v` and saves the
/// schema first, and once it has discarded nothing, a `Reindex`, saves the
/// change without `v`.
#[tokio::test(flavor = "multi_thread")]
async fn a_lexical_rebuild_that_discards_nothing_leaves_no_record() {
    let from = FieldOption::Text(TextOption::default());
    let to = FieldOption::Text(TextOption::default().analyzer("keyword"));
    let dir = TempDir::new().unwrap();
    let saves = Saves::new(None, None);
    let engine = filled(dir.path(), &from, &saves).await;
    saves.reset();

    let outcome = engine.update_field("v", to.clone(), REINDEX).await.unwrap();

    assert_eq!(outcome.classification, FieldChangeKind::Reindex);
    assert!(!outcome.schema.pending_reindex.contains("v"));
    assert!(!engine.schema().pending_reindex.contains("v"));
    let saved = saves.saved();
    assert_eq!(saved.len(), 2, "{saved:#?}");
    assert!(saved[0].pending_reindex.contains("v"), "{:?}", saved[0]);
    assert_eq!(
        format!("{:?}", saved[0].fields["v"]),
        format!("{from:?}"),
        "the first save has the old option"
    );
    assert!(!saved[1].pending_reindex.contains("v"), "{:?}", saved[1]);
    assert!(saved[1].pending_reindex_below.is_empty(), "{:?}", saved[1]);
    assert_eq!(found(&engine, &to).await, Ok(named(1..=4)));
}

/// A field recorded by an earlier change keeps the id it had after a
/// lexical rebuild that recorded it again first and discarded nothing: the
/// documents written since lost nothing.
#[tokio::test(flavor = "multi_thread")]
async fn a_lexical_rebuild_that_discards_nothing_keeps_an_earlier_record_as_it_was() {
    let from = FieldOption::Text(unstored());
    let dir = TempDir::new().unwrap();
    let saves = Saves::new(None, None);
    let engine = filled(dir.path(), &from, &saves).await;

    let lost = engine
        .update_field(
            "v",
            FieldOption::Text(unstored().analyzer("keyword")),
            REINDEX,
        )
        .await
        .unwrap();
    assert_eq!(lost.classification, FieldChangeKind::Destructive);
    let below = lost.schema.pending_reindex_below["v"];
    let stored = FieldOption::Text(TextOption::default().analyzer("keyword"));
    let outcome = engine
        .update_field("v", stored.clone(), REINDEX)
        .await
        .unwrap();
    assert_eq!(outcome.classification, FieldChangeKind::MetadataOnly);
    put(&engine, &stored, 5..=5).await;
    engine.commit().await.unwrap();
    saves.reset();

    let to = FieldOption::Text(TextOption::default().analyzer("simple"));
    let outcome = engine.update_field("v", to.clone(), REINDEX).await.unwrap();

    assert_eq!(outcome.classification, FieldChangeKind::Reindex);
    assert_eq!(saves.calls(), 2, "the field was not recorded first");
    assert_eq!(engine.schema().pending_reindex_below.get("v"), Some(&below));
    let saved = saves.saved().pop().unwrap();
    assert!(saved.pending_reindex.contains("v"), "{saved:?}");
    assert_eq!(saved.pending_reindex_below.get("v"), Some(&below));
    assert_eq!(found(&engine, &to).await, Ok(named(5..=5)));
}

// --- a failed lexical rebuild ---

/// Memory storage that, while armed, fails to create a file of a lexical
/// segment a rewrite writes.
#[derive(Debug)]
struct FailingStorage {
    inner: MemoryStorage,
    armed: AtomicBool,
    injected: AtomicUsize,
}

impl FailingStorage {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: MemoryStorage::new(MemoryStorageConfig::default()),
            armed: AtomicBool::new(false),
            injected: AtomicUsize::new(0),
        })
    }

    fn fails(&self, name: &str) -> bool {
        let rewritten = name.starts_with("lexical/") && name.contains("merged_");
        if rewritten && self.armed.load(Ordering::SeqCst) {
            self.injected.fetch_add(1, Ordering::SeqCst);
            return true;
        }
        false
    }
}

impl Storage for FailingStorage {
    fn loading_mode(&self) -> LoadingMode {
        self.inner.loading_mode()
    }
    fn open_input(&self, name: &str) -> Result<Box<dyn StorageInput>> {
        self.inner.open_input(name)
    }
    fn create_output(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
        if self.fails(name) {
            return Err(LaurusError::storage(format!(
                "injected failure: create {name}"
            )));
        }
        self.inner.create_output(name)
    }
    fn create_output_append(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
        self.inner.create_output_append(name)
    }
    fn file_exists(&self, name: &str) -> bool {
        self.inner.file_exists(name)
    }
    fn delete_file(&self, name: &str) -> Result<()> {
        self.inner.delete_file(name)
    }
    fn list_files(&self) -> Result<Vec<String>> {
        self.inner.list_files()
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
        if self.fails(prefix) {
            return Err(LaurusError::storage(format!(
                "injected failure: create a temporary {prefix}"
            )));
        }
        self.inner.create_temp_output(prefix)
    }
    fn sync(&self) -> Result<()> {
        self.inner.sync()
    }
    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

/// A lexical rebuild that fails publishes nothing, so `v` is out of
/// `pending_reindex` again, in memory and in the schema saved after it,
/// and its documents are as they were.
#[tokio::test(flavor = "multi_thread")]
async fn a_failed_lexical_rebuild_puts_the_entry_back() {
    let from = FieldOption::Text(unstored());
    let storage = FailingStorage::new();
    let saves = Saves::new(None, None);
    let engine = Engine::builder(storage.clone() as Arc<dyn Storage>, schema(from.clone()))
        .persist_schema_with(saves.hook())
        .build()
        .await
        .unwrap();
    put(&engine, &from, 1..=4).await;
    engine.commit().await.unwrap();
    saves.reset();

    storage.armed.store(true, Ordering::SeqCst);
    let failed = engine
        .update_field(
            "v",
            FieldOption::Text(unstored().analyzer("keyword")),
            REINDEX,
        )
        .await;
    storage.armed.store(false, Ordering::SeqCst);

    assert!(failed.is_err(), "{:?}", failed.map(|o| o.classification));
    assert!(storage.injected.load(Ordering::SeqCst) > 0);
    let schema_now = engine.schema();
    assert_eq!(format!("{:?}", schema_now.fields["v"]), format!("{from:?}"));
    assert!(schema_now.pending_reindex.is_empty(), "{schema_now:?}");
    let saved = saves.saved();
    assert_eq!(saved.len(), 2, "{saved:#?}");
    assert!(saved[0].pending_reindex.contains("v"), "{:?}", saved[0]);
    assert!(saved[1].pending_reindex.is_empty(), "{:?}", saved[1]);
    assert_eq!(found(&engine, &from).await, Ok(named(1..=4)));
}
