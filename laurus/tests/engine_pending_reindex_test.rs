//! Issue #1890: a field stays in `pending_reindex` while a document that
//! may have lost its data is live.
//!
//! A destructive change discards a field's data from the documents written
//! before it, and records the field in `pending_reindex`. `update_field`
//! removed it again after any later lossless rebuild, though a rebuild
//! re-derives the field from stored values and raw vectors, which those
//! documents do not have, so their data stayed lost. Now the change records
//! the next internal document id with the field, and the field leaves once
//! no live document is below it: each was deleted or put again, which gives
//! it a new id.
//!
//! The engines here save the schema through a hook, and the tests check
//! what it saved as well as the schema in memory.

use std::sync::{Arc, Mutex};

use laurus::lexical::{NumericRangeQuery, Query};
use laurus::storage::Storage;
use laurus::storage::StorageConfig;
use laurus::storage::StorageFactory;
use laurus::storage::file::FileStorageConfig;
use laurus::{
    Document, Engine, FieldChangeKind, FieldOption, FloatOption, HnswOption, IntegerOption,
    LexicalSearchQuery, Schema, SearchRequestBuilder, TextOption, UpdateFieldOptions,
};
use tempfile::TempDir;

const REINDEX: UpdateFieldOptions = UpdateFieldOptions {
    reindex: true,
    dry_run: false,
};

/// The two kinds of field the bug was found in.
#[derive(Debug, Clone, Copy)]
enum Kind {
    Lexical,
    Vector,
}

impl Kind {
    /// The option `v` starts with.
    fn start(self) -> FieldOption {
        match self {
            Kind::Lexical => FieldOption::Integer(IntegerOption::default().stored(false)),
            Kind::Vector => hnsw(2, 16),
        }
    }

    /// A change of `v` that discards its data.
    fn destructive(self) -> FieldOption {
        match self {
            Kind::Lexical => FieldOption::Float(FloatOption::default().stored(false)),
            Kind::Vector => hnsw(3, 16),
        }
    }

    /// A change after which `v` takes stored values again, so that the next
    /// rebuild loses nothing (metadata only for the lexical field; the
    /// vector field keeps the option of [`Self::destructive`]).
    fn restored(self) -> Option<FieldOption> {
        match self {
            Kind::Lexical => Some(FieldOption::Float(FloatOption::default().stored(true))),
            Kind::Vector => None,
        }
    }

    /// A change that rebuilds `v` and loses nothing.
    fn lossless(self) -> FieldOption {
        match self {
            Kind::Lexical => FieldOption::Float(FloatOption::default().stored(true).indexed(false)),
            Kind::Vector => hnsw(3, 8),
        }
    }

    /// A change of `v` after [`Self::destructive`] that discards its data
    /// again.
    fn destructive_again(self) -> FieldOption {
        match self {
            Kind::Lexical => FieldOption::Integer(IntegerOption::default().stored(false)),
            Kind::Vector => hnsw(4, 16),
        }
    }

    /// Document `i` under the option `v` starts with.
    fn old_doc(self, i: u32) -> Document {
        let builder = Document::builder().add_text("body", "common");
        match self {
            Kind::Lexical => builder.add_integer("v", i64::from(i) * 100),
            Kind::Vector => builder.add_vector("v", vec![i as f32, 1.0]),
        }
        .build()
    }

    /// Document `i` under the option after the destructive change.
    fn new_doc(self, i: u32) -> Document {
        let builder = Document::builder().add_text("body", "common");
        match self {
            Kind::Lexical => builder.add_float("v", f64::from(i) * 1.5),
            Kind::Vector => builder.add_vector("v", vec![i as f32, 1.0, 0.0]),
        }
        .build()
    }

    /// Document `i` under [`Self::destructive_again`].
    fn third_doc(self, i: u32) -> Document {
        let builder = Document::builder().add_text("body", "common");
        match self {
            Kind::Lexical => builder.add_integer("v", i64::from(i) * 7),
            Kind::Vector => builder.add_vector("v", vec![i as f32, 1.0, 0.0, 0.0]),
        }
        .build()
    }
}

fn hnsw(dimension: usize, m: usize) -> FieldOption {
    FieldOption::Hnsw(HnswOption {
        dimension,
        m,
        ..HnswOption::default()
    })
}

fn file_storage(dir: &TempDir) -> Arc<dyn Storage> {
    StorageFactory::create(StorageConfig::File(FileStorageConfig::new(dir.path()))).unwrap()
}

/// The last schema an engine saved through its hook.
#[derive(Clone, Default)]
struct Saved(Arc<Mutex<Option<Schema>>>);

impl Saved {
    fn last(&self) -> Schema {
        self.0.lock().unwrap().clone().expect("no schema was saved")
    }

    fn pending(&self) -> Vec<String> {
        self.last().pending_reindex.into_iter().collect()
    }
}

/// Open the index in `dir` with `schema`, saving the schema into `saved`.
async fn open(dir: &TempDir, schema: Schema, saved: &Saved) -> Engine {
    let slot = Arc::clone(&saved.0);
    let hook = move |schema: &Schema| {
        *slot.lock().unwrap() = Some(schema.clone());
        Ok(())
    };
    Engine::builder(file_storage(dir), schema)
        .persist_schema_with(Arc::new(hook))
        .build()
        .await
        .unwrap()
}

fn schema(kind: Kind) -> Schema {
    Schema::builder()
        .add_field("v", kind.start())
        .add_field("body", FieldOption::Text(TextOption::default()))
        .build()
}

async fn put(
    engine: &Engine,
    prefix: &str,
    ids: std::ops::RangeInclusive<u32>,
    doc: impl Fn(u32) -> Document,
) {
    for i in ids {
        engine
            .put_document(&format!("{prefix}{i}"), doc(i))
            .await
            .unwrap();
    }
    engine.commit().await.unwrap();
}

async fn change(engine: &Engine, option: FieldOption, expected: FieldChangeKind) {
    let outcome = engine.update_field("v", option, REINDEX).await.unwrap();
    assert_eq!(outcome.classification, expected);
}

fn pending(engine: &Engine) -> Vec<String> {
    engine.schema().pending_reindex.into_iter().collect()
}

const NONE: Vec<String> = Vec::new();

/// The investigation's sequence, through the lossless rebuild: `a1`-`a4`
/// are written under the old option and lose `v`'s data to the destructive
/// change; `b1`-`b4` are written after it.
async fn lost_then_rebuilt(dir: &TempDir, kind: Kind) -> (Engine, Saved) {
    let saved = Saved::default();
    let engine = open(dir, schema(kind), &saved).await;
    put(&engine, "a", 1..=4, |i| kind.old_doc(i)).await;
    change(&engine, kind.destructive(), FieldChangeKind::Destructive).await;
    assert_eq!(pending(&engine), ["v"], "{kind:?}: the destructive change");
    if let Some(restored) = kind.restored() {
        change(&engine, restored, FieldChangeKind::MetadataOnly).await;
    }
    put(&engine, "b", 1..=4, |i| kind.new_doc(i)).await;
    change(&engine, kind.lossless(), FieldChangeKind::Reindex).await;
    (engine, saved)
}

/// T1, T2: a lossless rebuild keeps the field recorded while `a1`-`a4`,
/// which lost its data, are live. For the lexical field, the data of
/// `a1`-`a4` is still gone: a range finds `b1`-`b4` only.
#[tokio::test(flavor = "multi_thread")]
async fn a_lossless_rebuild_keeps_the_field_while_a_document_that_lost_its_data_is_live() {
    for kind in [Kind::Lexical, Kind::Vector] {
        let dir = TempDir::new().unwrap();
        let (engine, saved) = lost_then_rebuilt(&dir, kind).await;
        assert_eq!(pending(&engine), ["v"], "{kind:?}: the lossless rebuild");
        assert_eq!(saved.pending(), ["v"], "{kind:?}: saved");
        if let Kind::Lexical = kind {
            let query: Box<dyn Query> =
                Box::new(NumericRangeQuery::f64_range("v", Some(0.0), Some(10_000.0)));
            let found = engine
                .search(
                    SearchRequestBuilder::new()
                        .lexical_query(LexicalSearchQuery::Obj(query))
                        .limit(100)
                        .build(),
                )
                .await
                .unwrap()
                .results
                .len();
            assert_eq!(found, 4, "only b1-b4 have the field's data");
        }
    }
}

/// T3: the field leaves once every document that may have lost its data is
/// put again, or deleted, and committed; not while one of them is live. The
/// schema without it is saved.
#[tokio::test(flavor = "multi_thread")]
async fn the_field_leaves_once_every_document_from_before_the_loss_is_gone() {
    for kind in [Kind::Lexical, Kind::Vector] {
        // Put again.
        let dir = TempDir::new().unwrap();
        let (engine, saved) = lost_then_rebuilt(&dir, kind).await;
        put(&engine, "a", 1..=3, |i| kind.new_doc(i)).await;
        assert_eq!(pending(&engine), ["v"], "{kind:?}: a4 is the old one");
        put(&engine, "a", 4..=4, |i| kind.new_doc(i)).await;
        assert_eq!(pending(&engine), NONE, "{kind:?}: all put again");
        assert!(engine.schema().pending_reindex_below.is_empty(), "{kind:?}");
        assert_eq!(saved.pending(), NONE, "{kind:?}: saved");
        assert!(saved.last().pending_reindex_below.is_empty(), "{kind:?}");

        // Deleted.
        let dir = TempDir::new().unwrap();
        let (engine, saved) = lost_then_rebuilt(&dir, kind).await;
        for i in 1..=4 {
            engine.delete_documents(&format!("a{i}")).await.unwrap();
        }
        assert_eq!(pending(&engine), ["v"], "{kind:?}: not committed");
        engine.commit().await.unwrap();
        assert_eq!(pending(&engine), NONE, "{kind:?}: deleted and committed");
        assert_eq!(saved.pending(), NONE, "{kind:?}: saved");
    }
}

/// T4: the saved record and its id survive a reopen, and the field leaves
/// there only once the documents from before the loss are gone.
#[tokio::test(flavor = "multi_thread")]
async fn the_record_survives_a_reopen() {
    for kind in [Kind::Lexical, Kind::Vector] {
        let dir = TempDir::new().unwrap();
        let (engine, saved) = lost_then_rebuilt(&dir, kind).await;
        let below = engine.schema().pending_reindex_below.get("v").copied();
        assert!(below.is_some(), "{kind:?}: the change recorded an id");
        drop(engine);

        let on_disk = saved.last();
        assert_eq!(on_disk.pending_reindex_below.get("v").copied(), below);
        let saved = Saved::default();
        let engine = open(&dir, on_disk, &saved).await;
        assert_eq!(pending(&engine), ["v"], "{kind:?}: reopened");
        assert_eq!(
            engine.schema().pending_reindex_below.get("v").copied(),
            below
        );
        put(&engine, "a", 1..=4, |i| kind.new_doc(i)).await;
        assert_eq!(pending(&engine), NONE, "{kind:?}: put again");
        assert_eq!(saved.pending(), NONE, "{kind:?}: saved");
    }
}

/// T5: a schema written before #1890 lists the field without an id. Opening
/// gives it the next internal id, above every document there, and saves it:
/// the field stays while one of `a1`-`a4` and `b1`-`b4` is live, and leaves
/// once all of them are put again.
#[tokio::test(flavor = "multi_thread")]
async fn a_field_recorded_without_an_id_gets_one_on_open() {
    for kind in [Kind::Lexical, Kind::Vector] {
        let dir = TempDir::new().unwrap();
        let (engine, saved) = lost_then_rebuilt(&dir, kind).await;
        let mut old = saved.last();
        old.pending_reindex_below.clear();
        drop(engine);

        let saved = Saved::default();
        let engine = open(&dir, old, &saved).await;
        let below = engine.schema().pending_reindex_below.get("v").copied();
        assert!(below.is_some(), "{kind:?}");
        assert_eq!(
            saved.last().pending_reindex_below.get("v").copied(),
            below,
            "{kind:?}: opening saved the id"
        );
        assert_eq!(pending(&engine), ["v"], "{kind:?}: a1-a4 are live");
        put(&engine, "a", 1..=4, |i| kind.new_doc(i)).await;
        put(&engine, "b", 1..=3, |i| kind.new_doc(i)).await;
        assert_eq!(pending(&engine), ["v"], "{kind:?}: b4 is below the id");
        put(&engine, "b", 4..=4, |i| kind.new_doc(i)).await;
        assert_eq!(pending(&engine), NONE, "{kind:?}: all put again");
        assert_eq!(saved.pending(), NONE, "{kind:?}: saved");
    }
}

/// A field recorded twice keeps the later id: `b1`-`b4`, written after the
/// first destructive change, lose the field's data to the second, so the
/// field stays after `a1`-`a4` are put again, and leaves once `b1`-`b4`
/// are.
#[tokio::test(flavor = "multi_thread")]
async fn a_field_recorded_twice_keeps_the_later_id() {
    for kind in [Kind::Lexical, Kind::Vector] {
        let dir = TempDir::new().unwrap();
        let saved = Saved::default();
        let engine = open(&dir, schema(kind), &saved).await;
        put(&engine, "a", 1..=4, |i| kind.old_doc(i)).await;
        change(&engine, kind.destructive(), FieldChangeKind::Destructive).await;
        put(&engine, "b", 1..=4, |i| kind.new_doc(i)).await;
        let first = engine.schema().pending_reindex_below.get("v").copied();
        change(
            &engine,
            kind.destructive_again(),
            FieldChangeKind::Destructive,
        )
        .await;
        let second = engine.schema().pending_reindex_below.get("v").copied();
        assert!(second > first, "{kind:?}: {first:?} then {second:?}");

        put(&engine, "a", 1..=4, |i| kind.third_doc(i)).await;
        assert_eq!(pending(&engine), ["v"], "{kind:?}: b1-b4 lost it too");
        put(&engine, "b", 1..=4, |i| kind.third_doc(i)).await;
        assert_eq!(pending(&engine), NONE, "{kind:?}: all put again");
    }
}

/// A change between a lexical and a vector option records the field with
/// an id as well, so it leaves once the documents from before are put
/// again.
#[tokio::test(flavor = "multi_thread")]
async fn a_change_of_kind_records_an_id() {
    for (from, to) in [(Kind::Lexical, Kind::Vector), (Kind::Vector, Kind::Lexical)] {
        let dir = TempDir::new().unwrap();
        let saved = Saved::default();
        let engine = open(&dir, schema(from), &saved).await;
        put(&engine, "a", 1..=4, |i| from.old_doc(i)).await;
        change(&engine, to.start(), FieldChangeKind::Destructive).await;
        assert!(
            engine.schema().pending_reindex_below.contains_key("v"),
            "{from:?} -> {to:?}"
        );
        put(&engine, "a", 1..=3, |i| to.old_doc(i)).await;
        assert_eq!(pending(&engine), ["v"], "{from:?} -> {to:?}: a4");
        put(&engine, "a", 4..=4, |i| to.old_doc(i)).await;
        assert_eq!(pending(&engine), NONE, "{from:?} -> {to:?}: put again");
        assert_eq!(saved.pending(), NONE, "{from:?} -> {to:?}: saved");
    }
}

/// Deleting a recorded field removes its id with its name, in memory and
/// in the saved schema.
#[tokio::test(flavor = "multi_thread")]
async fn deleting_the_field_removes_its_id() {
    for kind in [Kind::Lexical, Kind::Vector] {
        let dir = TempDir::new().unwrap();
        let (engine, saved) = lost_then_rebuilt(&dir, kind).await;
        engine.delete_field("v").await.unwrap();
        let schema = engine.schema();
        assert_eq!(pending(&engine), NONE, "{kind:?}");
        assert!(schema.pending_reindex_below.is_empty(), "{kind:?}");
        assert!(saved.last().pending_reindex_below.is_empty(), "{kind:?}");
    }
}
