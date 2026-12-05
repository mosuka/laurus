//! Issue #1876: `update_field` changes a field between a lexical and a
//! vector option, and leaves nothing of the old kind behind.
//!
//! The change acted on the new option's store only. A field changed from
//! lexical to vector kept its registration, its analyzer and its data in
//! every lexical segment: adding a lexical field of the same name failed in
//! the same process, found the old documents after a reopen, and the name
//! stayed in `default_fields`, which failed every lexical query with a bare
//! term. A field changed from vector to lexical stayed registered in the
//! vector store with its files: a vector search still found the old
//! documents, and adding a vector field of the same name failed.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use tempfile::TempDir;

use laurus::lexical::{NumericRangeQuery, Query, TermQuery};
use laurus::storage::file::FileStorageConfig;
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use laurus::storage::{
    FileMetadata, LoadingMode, Storage, StorageConfig, StorageFactory, StorageInput, StorageOutput,
};
use laurus::vector::Vector;
use laurus::{
    DistanceMetric, Document, Engine, FieldChangeKind, FieldOption, FlatOption, IntegerOption,
    LaurusError, LexicalSearchQuery, MultiVectorOption, QuantizationMethod, QueryVector, Result,
    Schema, SearchRequestBuilder, TextOption, UpdateFieldOptions, VectorSearchQuery,
};

const REINDEX: UpdateFieldOptions = UpdateFieldOptions {
    reindex: true,
    dry_run: false,
};

const DIM: usize = 4;

// --- options and documents ---

fn integer() -> FieldOption {
    FieldOption::Integer(IntegerOption::default().stored(true))
}

fn text() -> FieldOption {
    FieldOption::Text(TextOption::default())
}

fn flat() -> FieldOption {
    FieldOption::Flat(FlatOption {
        dimension: DIM,
        distance: DistanceMetric::Euclidean,
        quantizer: QuantizationMethod::Float16,
        ..FlatOption::default()
    })
}

fn multi_vector() -> FieldOption {
    FieldOption::MultiVector(MultiVectorOption::new(DIM))
}

/// `v` as `option`, and the text field `body`.
fn schema(option: FieldOption) -> Schema {
    Schema::builder()
        .add_field("v", option)
        .add_field("body", text())
        .build()
}

fn file_storage(dir: &TempDir) -> Arc<dyn Storage> {
    StorageFactory::create(StorageConfig::File(FileStorageConfig::new(dir.path()))).unwrap()
}

async fn open(dir: &TempDir, schema: Schema) -> Engine {
    Engine::new(file_storage(dir), schema).await.unwrap()
}

/// The value document `i` has in `v` under `option`.
fn doc(option: &FieldOption, i: u32) -> Document {
    let builder = Document::builder().add_text("body", "common");
    match option {
        FieldOption::Integer(_) => builder.add_integer("v", i64::from(i) * 100),
        FieldOption::Text(_) => builder.add_text("v", "alpha"),
        FieldOption::Flat(_) => builder.add_vector("v", vec![i as f32, 1.0, 0.0, 0.0]),
        FieldOption::MultiVector(_) => builder.add_vector_array(
            "v",
            vec![vec![i as f32, 1.0, 0.0, 0.0], vec![0.0, 1.0, i as f32, 0.0]],
        ),
        other => panic!("no document for {other:?}"),
    }
    .build()
}

/// Put `d<i>` for each of `ids` with a value of `v` under `option`.
async fn put(engine: &Engine, option: &FieldOption, ids: impl IntoIterator<Item = u32>) {
    for i in ids {
        engine
            .put_document(&format!("d{i}"), doc(option, i))
            .await
            .unwrap();
    }
}

/// An engine over `dir` with `v` as `option`, and `d1`–`d4` committed.
async fn filled(dir: &TempDir, option: FieldOption) -> Engine {
    let engine = open(dir, schema(option.clone())).await;
    put(&engine, &option, 1..=4).await;
    engine.commit().await.unwrap();
    engine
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

fn v_range() -> Box<dyn Query> {
    Box::new(NumericRangeQuery::i64_range("v", Some(0), Some(10_000)))
}

/// The ids a range over `v` finds as the query.
async fn range(engine: &Engine) -> std::result::Result<Vec<String>, String> {
    ids(
        engine,
        SearchRequestBuilder::new().lexical_query(LexicalSearchQuery::Obj(v_range())),
    )
    .await
}

/// The ids a range over `v` finds as a filter of `body:common`.
async fn filtered(engine: &Engine) -> std::result::Result<Vec<String>, String> {
    ids(
        engine,
        SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::Obj(Box::new(TermQuery::new(
                "body", "common",
            ))))
            .filter_query(v_range()),
    )
    .await
}

/// The ids the term `alpha` of `v` finds.
async fn alpha(engine: &Engine) -> std::result::Result<Vec<String>, String> {
    ids(
        engine,
        SearchRequestBuilder::new().lexical_query(LexicalSearchQuery::Obj(Box::new(
            TermQuery::new("v", "alpha"),
        ))),
    )
    .await
}

async fn dsl(engine: &Engine, query: &str) -> std::result::Result<Vec<String>, String> {
    ids(
        engine,
        SearchRequestBuilder::new().lexical_query(LexicalSearchQuery::from(query)),
    )
    .await
}

/// The ids a vector search finds, on the fields `fields` names.
async fn nearest(
    engine: &Engine,
    fields: Option<Vec<String>>,
) -> std::result::Result<Vec<String>, String> {
    ids(
        engine,
        SearchRequestBuilder::new().vector_query(VectorSearchQuery::Vectors(vec![QueryVector {
            vector: Vector::new(vec![2.0, 1.0, 0.0, 0.0]),
            weight: 1.0,
            fields,
        }])),
    )
    .await
}

async fn nearest_in_v(engine: &Engine) -> std::result::Result<Vec<String>, String> {
    nearest(engine, Some(vec!["v".to_string()])).await
}

/// `d<i>` for each of `range`, sorted as [`ids`] sorts.
fn named(range: std::ops::RangeInclusive<u32>) -> Vec<String> {
    let mut ids: Vec<String> = range.map(|i| format!("d{i}")).collect();
    ids.sort();
    ids
}

fn none() -> std::result::Result<Vec<String>, String> {
    Ok(Vec::new())
}

/// The files of the vector field `v` under `dir`.
fn vector_files(dir: &TempDir) -> Vec<String> {
    let mut files: Vec<String> = std::fs::read_dir(dir.path().join("vector").join("v"))
        .map(|entries| {
            entries
                .flatten()
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    files
}

/// Whether `result` failed because the vector store has no field `v`.
fn unknown_vector_field(result: &std::result::Result<Vec<String>, String>) -> bool {
    matches!(result, Err(e) if e.contains("unknown vector field 'v'"))
}

/// Change `v` to `option`, which must be `Destructive` and recorded.
async fn change(engine: &Engine, option: FieldOption) -> Schema {
    let outcome = engine.update_field("v", option, REINDEX).await.unwrap();
    assert_eq!(outcome.classification, FieldChangeKind::Destructive);
    assert!(outcome.schema.pending_reindex.contains("v"));
    outcome.schema
}

/// Change `v`, whose option of the old kind holds no live document's data,
/// to `option`: a `Reindex`, since it discards nothing (Issue #1902).
async fn change_holding_nothing(engine: &Engine, option: FieldOption) -> Schema {
    let outcome = engine.update_field("v", option, REINDEX).await.unwrap();
    assert_eq!(outcome.classification, FieldChangeKind::Reindex);
    outcome.schema
}

// --- lexical to vector ---

/// The lexical data goes with the change: a lexical field of the same name
/// is added in the same process and starts empty.
#[tokio::test(flavor = "multi_thread")]
async fn a_lexical_field_changed_to_a_vector_field_can_be_added_again_empty() {
    let dir = TempDir::new().unwrap();
    let engine = filled(&dir, integer()).await;
    assert_eq!(range(&engine).await, Ok(named(1..=4)));

    change(&engine, flat()).await;
    assert_eq!(nearest_in_v(&engine).await, none());

    engine.delete_field("v").await.unwrap();
    engine.add_field("v", integer()).await.unwrap();
    assert_eq!(range(&engine).await, none());
    assert_eq!(filtered(&engine).await, none());
    put(&engine, &integer(), [9]).await;
    engine.commit().await.unwrap();
    assert_eq!(range(&engine).await, Ok(named(9..=9)));
}

/// So does a field added again after a reopen, which used to find the old
/// documents in the segments.
#[tokio::test(flavor = "multi_thread")]
async fn a_lexical_field_changed_to_a_vector_field_leaves_no_data_across_a_reopen() {
    let dir = TempDir::new().unwrap();
    let engine = filled(&dir, integer()).await;
    let saved = change(&engine, flat()).await;
    drop(engine);

    let engine = open(&dir, saved).await;
    assert_eq!(nearest_in_v(&engine).await, none());
    engine.delete_field("v").await.unwrap();
    engine.add_field("v", integer()).await.unwrap();
    assert_eq!(range(&engine).await, none());
    assert_eq!(filtered(&engine).await, none());
    put(&engine, &integer(), [9]).await;
    engine.commit().await.unwrap();
    assert_eq!(range(&engine).await, Ok(named(9..=9)));
    assert_eq!(filtered(&engine).await, Ok(named(9..=9)));
}

/// A change to a vector option and back to a lexical one finds nothing of
/// the documents written before, for a BKD-backed and a text field, with or
/// without a reopen in between.
#[tokio::test(flavor = "multi_thread")]
async fn a_change_to_a_vector_field_and_back_finds_nothing_of_the_old_data() {
    let mut failures = Vec::new();
    for lexical in [integer(), text()] {
        for reopen in [false, true] {
            let what = format!("{lexical:?}, reopen: {reopen}");
            let dir = TempDir::new().unwrap();
            let engine = filled(&dir, lexical.clone()).await;
            let saved = change(&engine, flat()).await;
            let engine = if reopen {
                drop(engine);
                open(&dir, saved).await
            } else {
                engine
            };
            // The vector field the first change created holds nothing.
            change_holding_nothing(&engine, lexical.clone()).await;
            let found = match lexical {
                FieldOption::Integer(_) => range(&engine).await,
                _ => alpha(&engine).await,
            };
            if found != none() {
                failures.push(format!("{what}: {found:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A field named in `default_fields` leaves them when it becomes a vector
/// field: a lexical query with a bare term reads every default field, and
/// fails on one that is not lexical.
#[tokio::test(flavor = "multi_thread")]
async fn a_default_field_changed_to_a_vector_field_leaves_default_fields() {
    let dir = TempDir::new().unwrap();
    let schema = Schema::builder()
        .add_field("v", text())
        .add_field("body", text())
        .add_default_field("v")
        .add_default_field("body")
        .build();
    let engine = open(&dir, schema).await;
    put(&engine, &text(), 1..=4).await;
    engine.commit().await.unwrap();
    assert_eq!(dsl(&engine, "alpha").await, Ok(named(1..=4)));

    let saved = change(&engine, flat()).await;
    assert_eq!(saved.default_fields, vec!["body".to_string()]);
    assert_eq!(engine.schema().default_fields, vec!["body".to_string()]);
    assert_eq!(dsl(&engine, "common").await, Ok(named(1..=4)));
    assert_eq!(dsl(&engine, "alpha").await, none());
    drop(engine);

    let engine = open(&dir, saved).await;
    assert_eq!(dsl(&engine, "common").await, Ok(named(1..=4)));
}

// --- vector to lexical ---

/// The vector field goes with the change, with its files: a vector search
/// of it fails as one of a field the store does not have, one on every
/// field finds nothing, and a vector field of the same name is added
/// again, empty, in the same process and after a reopen.
#[tokio::test(flavor = "multi_thread")]
async fn a_vector_field_changed_to_a_lexical_field_leaves_no_vector_field() {
    for reopen in [false, true] {
        let dir = TempDir::new().unwrap();
        let engine = filled(&dir, flat()).await;
        assert_eq!(nearest_in_v(&engine).await, Ok(named(1..=4)));
        assert_eq!(nearest(&engine, None).await, Ok(named(1..=4)));
        assert!(!vector_files(&dir).is_empty());

        let saved = change(&engine, integer()).await;
        let engine = if reopen {
            drop(engine);
            open(&dir, saved).await
        } else {
            engine
        };
        let what = format!("reopen: {reopen}");
        let in_v = nearest_in_v(&engine).await;
        assert!(unknown_vector_field(&in_v), "{what}: {in_v:?}");
        let anywhere = nearest(&engine, None).await;
        assert!(
            !matches!(&anywhere, Ok(found) if !found.is_empty()),
            "{what}: {anywhere:?}"
        );
        assert_eq!(vector_files(&dir), Vec::<String>::new(), "{what}");
        assert_eq!(range(&engine).await, none(), "{what}");

        engine.delete_field("v").await.unwrap();
        engine.add_field("v", flat()).await.unwrap();
        assert_eq!(nearest_in_v(&engine).await, none(), "{what}");
    }
}

/// A change to a lexical option and back to a vector one finds nothing of
/// the documents written before.
#[tokio::test(flavor = "multi_thread")]
async fn a_change_to_a_lexical_field_and_back_finds_nothing_of_the_old_vectors() {
    let dir = TempDir::new().unwrap();
    let engine = filled(&dir, flat()).await;
    change(&engine, integer()).await;
    // The lexical field the first change created holds nothing.
    change_holding_nothing(&engine, flat()).await;
    assert_eq!(nearest_in_v(&engine).await, none());
    put(&engine, &flat(), [9]).await;
    engine.commit().await.unwrap();
    assert_eq!(nearest_in_v(&engine).await, Ok(named(9..=9)));
}

/// An earlier version left the lexical data of a field changed to a vector
/// option in the segments. A change of the field back to a lexical option
/// discards it instead of rebuilding the field from its stored values.
#[tokio::test(flavor = "multi_thread")]
async fn a_change_to_a_lexical_field_discards_data_an_earlier_version_left() {
    let dir = TempDir::new().unwrap();
    drop(filled(&dir, integer()).await);
    // As a schema saved by that version after the change.
    let engine = open(&dir, schema(flat())).await;

    // The vector field holds no vector, and the lexical data the earlier
    // version left is not the field's under this schema, so discarding it
    // is not taken as a loss (Issue #1902).
    change_holding_nothing(&engine, integer()).await;
    assert_eq!(range(&engine).await, none());
    assert_eq!(filtered(&engine).await, none());
}

// --- both ways ---

/// A put not committed before the change, in either direction, is kept
/// with its other fields across a reopen without a commit, and its value of
/// the old kind reaches neither side.
#[tokio::test(flavor = "multi_thread")]
async fn a_put_not_committed_before_the_change_is_kept_across_a_reopen() {
    for (from, to) in [(integer(), flat()), (flat(), integer())] {
        let what = format!("{from:?} -> {to:?}");
        let dir = TempDir::new().unwrap();
        let engine = filled(&dir, from.clone()).await;
        put(&engine, &from, [5]).await;
        let saved = change(&engine, to.clone()).await;
        drop(engine);

        let engine = open(&dir, saved).await;
        assert_eq!(
            dsl(&engine, "body:common").await,
            Ok(named(1..=5)),
            "{what}"
        );
        let found = match to {
            FieldOption::Flat(_) => nearest_in_v(&engine).await,
            _ => range(&engine).await,
        };
        assert_eq!(found, none(), "{what}");
    }
}

/// A schema hook that fails to save the changed schema leaves saved the
/// schema with the old option that the change saved before it discarded the
/// data, with the field in `pending_reindex` (Issue #1875). Reopened under
/// it, the field holds nothing and is reported: the change committed before
/// it discarded the data, so recovery does not replay a put made before the
/// change into the field emptied under the old schema, which would bring
/// back that document only.
#[tokio::test(flavor = "multi_thread")]
async fn a_failed_schema_hook_leaves_no_put_to_replay_into_the_emptied_field() {
    for (from, to) in [(integer(), flat()), (flat(), integer())] {
        let what = format!("{from:?} -> {to:?}");
        let dir = TempDir::new().unwrap();
        let saved = Arc::new(Mutex::new(None::<Schema>));
        let hook = {
            let saved = Arc::clone(&saved);
            let to = format!("{to:?}");
            move |schema: &Schema| {
                if format!("{:?}", schema.fields["v"]) == to {
                    return Err(LaurusError::storage("injected failure: save the schema"));
                }
                *saved.lock().unwrap() = Some(schema.clone());
                Ok(())
            }
        };
        let engine = Engine::builder(file_storage(&dir), schema(from.clone()))
            .persist_schema_with(Arc::new(hook))
            .build()
            .await
            .unwrap();
        put(&engine, &from, 1..=4).await;
        engine.commit().await.unwrap();
        put(&engine, &from, [5]).await;
        assert!(
            engine.update_field("v", to.clone(), REINDEX).await.is_err(),
            "{what}: the hook's failure was not returned"
        );
        drop(engine);

        let saved = saved.lock().unwrap().clone().unwrap();
        assert!(saved.pending_reindex.contains("v"), "{what}: {saved:?}");
        let engine = open(&dir, saved).await;
        assert!(engine.schema().pending_reindex.contains("v"), "{what}");
        assert_eq!(
            dsl(&engine, "body:common").await,
            Ok(named(1..=5)),
            "{what}"
        );
        let found = match from {
            FieldOption::Flat(_) => nearest_in_v(&engine).await,
            _ => range(&engine).await,
        };
        assert_eq!(found, none(), "{what}");
    }
}

/// `MultiVector` and a lexical option, both ways, as above.
#[tokio::test(flavor = "multi_thread")]
async fn a_multi_vector_field_and_a_lexical_field_change_into_each_other() {
    let dir = TempDir::new().unwrap();
    let engine = filled(&dir, text()).await;
    change(&engine, multi_vector()).await;
    engine.delete_field("v").await.unwrap();
    engine.add_field("v", text()).await.unwrap();
    assert_eq!(alpha(&engine).await, none());

    let dir = TempDir::new().unwrap();
    let engine = filled(&dir, multi_vector()).await;
    assert!(!vector_files(&dir).is_empty());
    change(&engine, text()).await;
    assert_eq!(vector_files(&dir), Vec::<String>::new());
    assert_eq!(alpha(&engine).await, none());
    engine.delete_field("v").await.unwrap();
    engine.add_field("v", multi_vector()).await.unwrap();
}

// --- failure ---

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

/// When discarding the lexical data fails, the change fails and leaves the
/// field as it was: lexical, with its documents, and not in the vector
/// store. The field, recorded in `pending_reindex` before anything was
/// discarded, is out of it again, and so in the schema saved last (Issue
/// #1875). Tried again, the change succeeds.
#[tokio::test(flavor = "multi_thread")]
async fn a_failed_discard_of_the_lexical_data_leaves_the_field_as_it_was() {
    let storage = FailingStorage::new();
    let saved = Arc::new(Mutex::new(Vec::<Schema>::new()));
    let hook = {
        let saved = Arc::clone(&saved);
        move |schema: &Schema| {
            saved.lock().unwrap().push(schema.clone());
            Ok(())
        }
    };
    let engine = Engine::builder(storage.clone() as Arc<dyn Storage>, schema(integer()))
        .persist_schema_with(Arc::new(hook))
        .build()
        .await
        .unwrap();
    put(&engine, &integer(), 1..=4).await;
    engine.commit().await.unwrap();
    saved.lock().unwrap().clear();

    storage.armed.store(true, Ordering::SeqCst);
    let failed = engine.update_field("v", flat(), REINDEX).await;
    storage.armed.store(false, Ordering::SeqCst);
    assert!(failed.is_err(), "{:?}", failed.map(|o| o.classification));
    assert!(storage.injected.load(Ordering::SeqCst) > 0);

    let schema = engine.schema();
    assert!(
        matches!(schema.fields["v"], FieldOption::Integer(_)),
        "{:?}",
        schema.fields["v"]
    );
    assert!(!schema.pending_reindex.contains("v"));
    let saves = saved.lock().unwrap().clone();
    assert_eq!(saves.len(), 2, "{saves:#?}");
    assert!(saves[0].pending_reindex.contains("v"), "{:?}", saves[0]);
    assert!(!saves[1].pending_reindex.contains("v"), "{:?}", saves[1]);
    assert_eq!(range(&engine).await, Ok(named(1..=4)));
    let in_v = nearest_in_v(&engine).await;
    assert!(unknown_vector_field(&in_v), "{in_v:?}");

    change(&engine, flat()).await;
    assert_eq!(nearest_in_v(&engine).await, none());
    put(&engine, &flat(), [9]).await;
    engine.commit().await.unwrap();
    assert_eq!(nearest_in_v(&engine).await, Ok(named(9..=9)));
}

// --- opening ---

/// An index opened with a vector field in `default_fields`, as a schema an
/// earlier version saved after such a change has, drops it from them, so a
/// lexical query with a bare term works. A name the schema does not have
/// stays, as a `Dynamic` put may add it.
#[tokio::test(flavor = "multi_thread")]
async fn an_index_opened_with_a_vector_field_in_default_fields_drops_it() {
    let dir = TempDir::new().unwrap();
    let schema = Schema::builder()
        .add_field("v", flat())
        .add_field("body", text())
        .add_default_field("v")
        .add_default_field("body")
        .build();
    let engine = open(&dir, schema).await;
    assert_eq!(engine.schema().default_fields, vec!["body".to_string()]);
    put(&engine, &flat(), 1..=2).await;
    engine.commit().await.unwrap();
    assert_eq!(dsl(&engine, "common").await, Ok(named(1..=2)));

    let dir = TempDir::new().unwrap();
    let schema = Schema::builder()
        .add_field("v", flat())
        .add_field("body", text())
        .add_default_field("body")
        .add_default_field("later")
        .build();
    let engine = open(&dir, schema).await;
    assert_eq!(
        engine.schema().default_fields,
        vec!["body".to_string(), "later".to_string()]
    );
}
