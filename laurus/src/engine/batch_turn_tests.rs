//! Batches take turns with the documents they analyzed ahead (Issue #2060):
//! a turn is for several documents, only other batches wait for it, and it is
//! given back before anything that keeps only some of them waiting. However it
//! ends, the next batch gets one.

use std::cell::RefCell;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Waker};
use std::time::Duration;

use super::schema::{DynamicFieldPolicy, FieldOption, Schema};
use super::{BatchTurns, CommitPolicy, Engine, test_hooks};
use crate::data::{DataValue, Document};
use crate::embedding::embedder::{EmbedInput, EmbedInputType, Embedder};
use crate::error::{LaurusError, Result};
use crate::lexical::core::field::{IntegerOption, TextOption};
use crate::store::log::crash_storage::{CrashStorage, doc, memory, run, runtime, wait_until};
use crate::vector::core::field::{FlatOption, MultiVectorOption};
use crate::vector::core::vector::Vector;

type Batch = Vec<(String, Document)>;

/// What a thread does in each of its rounds.
type Work = Box<dyn Fn(&Engine, &tokio::runtime::Runtime, usize) + Send>;

/// A text, a number, a vector and an array of token vectors.
fn schema() -> Schema {
    Schema::builder()
        .add_text_field("title", TextOption::default())
        .add_integer_field("n", IntegerOption::default())
        .add_flat_field("vec", FlatOption::default().dimension(2))
        .add_multi_vector_field("tokens", MultiVectorOption::new(2))
        .build()
}

/// `count` ids that start with `name`.
fn ids(name: &str, count: usize) -> Vec<String> {
    (0..count).map(|i| format!("{name}{i}")).collect()
}

fn batch(ids: &[String]) -> Batch {
    ids.iter().map(|id| (id.clone(), doc("common"))).collect()
}

/// An id whose lock none of `ids` takes. Ids share 64 locks, and which ones
/// share one changes from run to run: only a few leave one free for sure.
fn id_apart_from(engine: &Engine, ids: &[String]) -> String {
    assert!(ids.len() < 64);
    (0..)
        .map(|i| format!("apart{i}"))
        .find(|id| {
            let lock = engine.id_lock(id);
            ids.iter()
                .all(|other| !std::ptr::eq(engine.id_lock(other), lock))
        })
        .unwrap()
}

/// Run `action` in the middle of the `document`th document from now on that a
/// put of this thread applies.
fn during(document: usize, action: impl FnOnce() + 'static) {
    test_hooks::set_after_previous_deleted(move || {
        if document > 1 {
            during(document - 1, action);
        } else {
            action();
        }
    });
}

/// A call that another one started, and that waits.
type Pending<T> = Rc<RefCell<Option<Pin<Box<dyn Future<Output = T>>>>>>;

/// Start `call` in the middle of the `document`th document from now on, which
/// it has to wait for.
fn start_during<T: 'static>(
    document: usize,
    call: impl Future<Output = T> + 'static,
) -> Pending<T> {
    let waiting = Pending::default();
    let slot = Rc::clone(&waiting);
    during(document, move || {
        let mut call: Pin<Box<dyn Future<Output = T>>> = Box::pin(call);
        let mut context = Context::from_waker(Waker::noop());
        assert!(call.as_mut().poll(&mut context).is_pending());
        *slot.borrow_mut() = Some(call);
    });
    waiting
}

/// Stop the puts of this thread once `documents` more are applied: the vector
/// writer goes to what this returns, as it would go to a commit that asked for
/// it during the last of them, until that is dropped.
fn stop_after(engine: &'static Engine, documents: usize) -> impl Drop {
    struct Stop<T>(Pending<T>);
    impl<T> Drop for Stop<T> {
        fn drop(&mut self) {
            let stopped = self.0.take().is_some();
            assert!(stopped || std::thread::panicking(), "nothing was stopped");
        }
    }
    let writer = async { engine.vector.lock_writer_for_tests().await };
    Stop(start_during(documents, writer))
}

/// Poll `put` once; it must not end.
async fn poll_once(put: &mut Pin<Box<impl Future<Output = Result<()>>>>) {
    assert!(futures::poll!(put.as_mut()).is_pending());
}

/// Put `docs`, without the runtime making the call wait where it need not.
fn put(engine: &Engine, docs: Batch) -> Pin<Box<impl Future<Output = Result<()>>>> {
    Box::pin(tokio::task::unconstrained(engine.put_documents(docs)))
}

/// Whether no batch, of any size, is in its turn.
fn turn_is_free(engine: &Engine) -> bool {
    engine
        .batch_turns
        .iter()
        .all(|turn| turn.try_lock().is_ok())
}

/// The internal ids of the documents of `ids`, which are in the order they
/// were applied in.
fn applied(engine: &Engine, ids: &[String]) -> Vec<u64> {
    ids.iter()
        .flat_map(|id| engine.lexical.find_doc_ids_by_term("_id", id).unwrap())
        .collect()
}

/// An engine that outlives the test, for [`stop_after`].
async fn engine() -> &'static Engine {
    Box::leak(Box::new(with_embedder().await))
}

/// How many documents `first` and `second` applied in a row, in the order
/// they were applied in.
fn runs(first: &[u64], second: &[u64]) -> Vec<(&'static str, usize)> {
    let mut all: Vec<_> = first.iter().map(|id| (id, "a")).collect();
    all.extend(second.iter().map(|id| (id, "b")));
    all.sort();
    let mut runs = Vec::new();
    for (_, batch) in all {
        match runs.last_mut() {
            Some((last, documents)) if *last == batch => *documents += 1,
            _ => runs.push((batch, 1)),
        }
    }
    runs
}

/// Two batches of about the same size alternate by windows.
#[test]
fn batches_alternate_by_windows() {
    for (first, second, expected) in [
        (300, 129, vec![("a", 256), ("b", 129), ("a", 44)]),
        (33, 128, vec![("a", 33), ("b", 128)]),
        (20, 32, vec![("a", 20), ("b", 32)]),
    ] {
        run(async {
            let engine = engine().await;
            let (first, second) = (ids("a", first), ids("b", second));
            let stop = stop_after(engine, 10);
            let (mut a, mut b) = (put(engine, batch(&first)), put(engine, batch(&second)));
            poll_once(&mut a).await;
            assert_eq!(applied(engine, &first).len(), 10);
            poll_once(&mut b).await;
            drop(stop);
            let (a, b) = futures::join!(a, b);
            a.unwrap();
            b.unwrap();
            let (first, second) = (applied(engine, &first), applied(engine, &second));
            assert!(first.is_sorted() && second.is_sorted());
            assert_eq!(runs(&first, &second), expected);
            assert!(turn_is_free(engine));
        });
    }
}

/// A batch waits for no turn of the batches of another size.
#[test]
fn batches_of_different_sizes_do_not_wait_for_each_other() {
    run(async {
        let engine = engine().await;
        let docs = [32, 128, 129];
        assert_eq!(docs[..2], BatchTurns::SIZES);
        for (size, docs) in docs.into_iter().enumerate() {
            let mut others = Vec::new();
            for (other, turn) in engine.batch_turns.iter().enumerate() {
                if other != size {
                    others.push(turn.lock().await);
                }
            }
            let batch = batch(&ids(&format!("size{size}-"), docs));
            engine.put_documents(batch).await.unwrap();
        }
    });
}

/// A turn that lasts too long ends before its window does, for the other
/// batches and for the other tasks of the thread.
#[test]
fn a_long_turn_ends_within_a_window() {
    run(async {
        let engine = engine().await;
        let (first, second) = (ids("a", 20), ids("b", 20));
        test_hooks::set_longest_turn(Duration::ZERO);
        let mut a = put(engine, batch(&first));
        poll_once(&mut a).await;
        assert_eq!(applied(engine, &first).len(), 1);
        assert!(turn_is_free(engine));
        let (a, b) = futures::join!(a, engine.put_documents(batch(&second)));
        a.unwrap();
        b.unwrap();
        let (first, second) = (applied(engine, &first), applied(engine, &second));
        let runs = runs(&first, &second);
        assert!(runs.len() > 20, "{runs:?}");
    });
}

/// During a turn, single writes, commits, schema changes and small batches go
/// on, and another batch waits.
#[test]
fn only_batches_wait_for_a_turn() {
    run(async {
        let engine = engine().await;
        let turn = engine.batch_turns[0].lock().await;
        let mut waiting = put(engine, batch(&ids("b", 20)));
        poll_once(&mut waiting).await;
        engine.put_document("put", doc("x")).await.unwrap();
        engine.add_document("add", doc("x")).await.unwrap();
        engine.put_document("deleted", doc("x")).await.unwrap();
        engine.delete_documents("deleted").await.unwrap();
        engine.put_documents(batch(&ids("small", 5))).await.unwrap();
        engine.commit().await.unwrap();
        let text = FieldOption::Text(TextOption::default());
        engine.add_field("later", text).await.unwrap();
        engine.delete_field("later").await.unwrap();
        let single = ["put", "add", "deleted"].map(str::to_string);
        assert_eq!(applied(engine, &single).len(), 2);
        assert_eq!(applied(engine, &ids("small", 5)).len(), 5);
        poll_once(&mut waiting).await;
        assert!(applied(engine, &ids("b", 20)).is_empty());
        drop(turn);
        waiting.await.unwrap();
        assert_eq!(applied(engine, &ids("b", 20)).len(), 20);
    });
}

/// A document that has to wait for its id's lock, which a put may hold while
/// it embeds, ends the turn: a batch without that lock goes on. The documents
/// after it are applied in turns again.
#[test]
fn a_batch_waits_for_an_id_without_the_turn() {
    run(async {
        let engine = engine().await;
        let (mut first, second) = (ids("a", 20), ids("b", 20));
        let locked = id_apart_from(engine, &[&first[..], &second].concat());
        first[10] = locked.clone();
        let mut embeds = doc("common");
        let waits = DataValue::Text("wait".into());
        embeds.fields.insert("vec".into(), waits);
        let mut embedding = Box::pin(engine.put_document(&locked, embeds));
        poll_once(&mut embedding).await;

        let mut a = put(engine, batch(&first));
        poll_once(&mut a).await;
        assert_eq!(applied(engine, &first).len(), 10);
        put(engine, batch(&second)).await.unwrap();
        assert_eq!(applied(engine, &second).len(), 20);

        drop(embedding);
        let stop = stop_after(engine, 5);
        poll_once(&mut a).await;
        assert_eq!(applied(engine, &first).len(), 15);
        assert!(!turn_is_free(engine));
        drop(stop);
        a.await.unwrap();
    });
}

/// Once the fields change in the middle of a window, the rest of it is
/// analyzed again, and perhaps embedded, which takes no turn. The next window
/// does.
#[test]
fn a_schema_change_ends_the_turns_of_a_window() {
    run(async {
        let engine = engine().await;
        let text = FieldOption::Text(TextOption::default());
        engine.add_field("later", text).await.unwrap();
        let mut first = ids("a", 276);
        let locked = id_apart_from(engine, &first[..10]);
        first[10] = locked.clone();
        let mut docs = batch(&first);
        for (_, doc) in &mut docs[..256] {
            doc.fields
                .insert("later".into(), DataValue::Text("x".into()));
        }
        let held = engine.id_lock(&locked).lock().await;
        let mut a = put(engine, docs);
        poll_once(&mut a).await;
        engine.delete_field("later").await.unwrap();
        let vector = FieldOption::Flat(FlatOption::default().dimension(2));
        engine.add_field("later", vector).await.unwrap();
        drop(held);
        let stop = stop_after(engine, 5);
        poll_once(&mut a).await;
        assert_eq!(applied(engine, &first).len(), 15);
        assert!(turn_is_free(engine), "in the window of the change");
        drop(stop);
        let stop = stop_after(engine, 246);
        // Between the windows, the batch lets others run.
        for _ in 0..3 {
            if applied(engine, &first).len() < 261 {
                poll_once(&mut a).await;
            }
        }
        assert_eq!(applied(engine, &first).len(), 261);
        assert!(!turn_is_free(engine), "in the next window");
        drop(stop);
        a.await.unwrap();
    });
}

/// A field deleted during a turn is added again by the next document that has
/// it, which waits for all other writes, without the turn.
#[test]
fn a_batch_adds_a_field_without_the_turn() {
    run(async {
        let mut schema = schema();
        schema.dynamic_field_policy = DynamicFieldPolicy::Dynamic;
        let engine = Engine::new(memory(), schema).await.unwrap();
        let engine: &'static Engine = Box::leak(Box::new(engine));
        let text = FieldOption::Text(TextOption::default());
        engine.add_field("extra", text).await.unwrap();
        let first = ids("a", 20);
        let mut docs = batch(&first);
        for (_, doc) in &mut docs {
            doc.fields
                .insert("extra".into(), DataValue::Text("x".into()));
        }
        let deletes = start_during(10, async { engine.delete_field("extra").await });
        let mut a = put(engine, docs);
        poll_once(&mut a).await;
        assert_eq!(applied(engine, &first).len(), 10);
        assert!(!turn_is_free(engine));

        let deletes = deletes.take().unwrap();
        deletes.await.unwrap();
        // To add the field, the next document has to wait for this.
        let fields = engine.schema_change_lock.read().await;
        poll_once(&mut a).await;
        assert!(turn_is_free(engine));
        drop(fields);
        a.await.unwrap();
        assert_eq!(applied(engine, &first).len(), 20);
        assert!(engine.schema().fields.contains_key("extra"));
    });
}

/// A batch that the runtime has wait, so that others get to run, does not
/// hold the turn meanwhile: one that is no longer polled keeps no other
/// waiting.
#[test]
fn a_batch_that_lets_others_run_does_not_hold_the_turn() {
    run(async {
        let engine = engine().await;
        let (first, second) = (ids("a", 600), ids("b", 20));
        let mut a = std::pin::pin!(engine.put_documents(batch(&first)));
        let mut polls = 0;
        while futures::poll!(a.as_mut()).is_pending() {
            polls += 1;
            assert!(turn_is_free(engine), "after {polls} polls");
            tokio::task::yield_now().await;
            if polls == 1 {
                let before = applied(engine, &first).len();
                assert!(before > 0 && before < 600, "{before}");
                engine.put_documents(batch(&second)).await.unwrap();
            }
        }
        assert!(polls >= 3, "once after each window at least: {polls}");
        assert_eq!(applied(engine, &first).len(), 600);
    });
}

/// A batch lets the other tasks of its thread run before its last sync, also
/// when it failed at a document: one after another, short batches would
/// otherwise keep the thread, and the next batch with the turn.
#[test]
fn a_batch_yields_before_its_sync() {
    for fails in [false, true] {
        run(async {
            let engine = engine().await;
            let first = ids("a", 20);
            let mut docs = batch(&first);
            if fails {
                let vector = DataValue::Vector(vec![1.0; 3]);
                docs[10].1.fields.insert("vec".into(), vector);
            }
            let mut a = put(engine, docs);
            poll_once(&mut a).await;
            assert_eq!(applied(engine, &first).len(), if fails { 10 } else { 20 });
            assert!(turn_is_free(engine), "fails: {fails}");
            assert_eq!(a.await.is_err(), fails);
        });
    }
}

/// A batch waits for its last sync without the turn, also when it failed at a
/// document.
#[test]
fn a_batch_waits_for_its_sync_without_the_turn() {
    for fails in [false, true] {
        let storage = CrashStorage::new();
        let engine = &run(Engine::new(storage.clone(), schema())).unwrap();
        let mut docs = batch(&ids("a", 20));
        if fails {
            // Of the wrong dimension, which its analysis does not see.
            let vector = DataValue::Vector(vec![1.0; 3]);
            docs[10].1.fields.insert("vec".into(), vector);
        }
        let syncs = storage.begun();
        std::thread::scope(|s| {
            let _held = storage.hold();
            let failing = s.spawn(|| run(engine.put_documents(docs)));
            wait_until("the batch's sync begins", || storage.begun() == syncs + 1);
            assert!(turn_is_free(engine), "fails: {fails}");
            let others = ids("b", 20);
            let other = s.spawn({
                let docs = batch(&others);
                || run(engine.put_documents(docs))
            });
            wait_until("the other batch is applied", || {
                applied(engine, &others).len() == 20
            });
            storage.allow_all();
            other.join().unwrap().unwrap();
            match failing.join().unwrap() {
                Err(LaurusError::BatchIngest { failed_index, .. }) if fails => {
                    assert_eq!(failed_index, 10);
                }
                result => assert!(result.is_ok() && !fails, "{result:?}"),
            }
        });
    }
}

/// Dropping a batch in the middle of its turn ends the turn: the documents
/// applied before stay, and the next batch goes on.
#[test]
fn a_cancelled_batch_gives_the_turn_back() {
    run(async {
        let engine = engine().await;
        let (first, second) = (ids("a", 20), ids("b", 20));
        let stop = stop_after(engine, 10);
        let (mut a, mut b) = (put(engine, batch(&first)), put(engine, batch(&second)));
        poll_once(&mut a).await;
        poll_once(&mut b).await;
        assert!(!turn_is_free(engine));
        drop(a);
        drop(stop);
        b.await.unwrap();
        assert_eq!(applied(engine, &first).len(), 10);
        assert_eq!(applied(engine, &second).len(), 20);
    });
}

/// A panic in the middle of a turn ends it: the next batch does not wait, and
/// gets the stop of the writes that the panic caused.
#[test]
fn a_batch_that_panics_gives_the_turn_back() {
    let engine = run(Engine::new(memory(), schema())).unwrap();
    during(6, || panic!("in the middle of a document"));
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run(engine.put_documents(batch(&ids("a", 20))))
    }));
    assert!(panicked.is_err());
    assert!(turn_is_free(&engine));
    assert_eq!(applied(&engine, &ids("a", 20)).len(), 5);
    let next = run(engine.put_documents(batch(&ids("b", 20))));
    let Err(LaurusError::BatchIngest { source, .. }) = next else {
        panic!("{next:?}");
    };
    assert!(
        matches!(*source, LaurusError::WritesStopped { .. }),
        "{source:?}"
    );
}

/// An automatic commit inside a window runs without the turn, once the other
/// tasks of the thread could run, and the documents after it are applied in
/// another one.
#[test]
fn an_automatic_commit_runs_between_two_turns() {
    run(async {
        let engine = Engine::builder(memory(), schema())
            .commit_policy(CommitPolicy::EveryDocs(10))
            .build()
            .await
            .unwrap();
        let engine: &'static Engine = Box::leak(Box::new(engine));
        let first = ids("a", 20);
        let free = Arc::new(AtomicBool::new(false));
        test_hooks::set_after_vector_commit({
            let free = free.clone();
            move || free.store(turn_is_free(engine), Ordering::Release)
        });
        let stop = stop_after(engine, 15);
        let mut a = put(engine, batch(&first));
        poll_once(&mut a).await;
        assert_eq!(applied(engine, &first).len(), 10);
        assert!(turn_is_free(engine), "before the commit");
        assert!(!free.load(Ordering::Acquire), "the commit has not begun");
        poll_once(&mut a).await;
        assert!(free.load(Ordering::Acquire), "during the commit");
        assert!(!turn_is_free(engine), "after the commit");
        drop(stop);
        a.await.unwrap();
        assert_eq!(applied(engine, &first).len(), 20);
        assert!(turn_is_free(engine));
    });
}

/// A batch does not commit when another call did before it came to it.
#[test]
fn a_batch_does_not_repeat_the_commit_of_another_call() {
    run(async {
        let engine = Engine::builder(memory(), schema())
            .commit_policy(CommitPolicy::EveryDocs(10))
            .build()
            .await
            .unwrap();
        let first = ids("a", 15);
        let mut a = put(&engine, batch(&first));
        poll_once(&mut a).await;
        assert_eq!(applied(&engine, &first).len(), 10);
        engine.commit().await.unwrap();
        // A second commit would have this document to write.
        engine.put_document("b", doc("common")).await.unwrap();
        let committed = Arc::new(AtomicBool::new(false));
        test_hooks::set_after_vector_commit({
            let committed = committed.clone();
            move || committed.store(true, Ordering::Release)
        });
        a.await.unwrap();
        assert!(!committed.load(Ordering::Acquire));
        assert_eq!(applied(&engine, &first).len(), 15);
    });
}

/// An embedder that never ends for "wait", and else gives a vector at once.
#[derive(Debug)]
struct Waiting;

#[async_trait::async_trait]
impl Embedder for Waiting {
    async fn embed(&self, input: &EmbedInput<'_>) -> Result<Vector> {
        if matches!(input, EmbedInput::Text("wait")) {
            std::future::pending::<()>().await;
        }
        Ok(Vector::new(vec![1.0, 0.5]))
    }

    fn supported_input_types(&self) -> Vec<EmbedInputType> {
        vec![EmbedInputType::Text, EmbedInputType::Image]
    }

    fn name(&self) -> &str {
        "waiting"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

async fn with_embedder() -> Engine {
    Engine::builder(memory(), schema())
        .embedder(Arc::new(Waiting))
        .build()
        .await
        .unwrap()
}

/// A window takes a turn unless it was not analyzed ahead, or a document of
/// it is to be embedded, analyzed again or perhaps pooled during the turn.
/// The document that decides is the one before the last.
#[test]
fn a_window_that_would_take_long_takes_no_turn() {
    let field = |name: &'static str, value: DataValue| Some((name, value));
    let vector = || DataValue::Vector(vec![1.0, 0.5]);
    let text = |text: &str| DataValue::Text(text.into());
    for (case, count, value, expected) in [
        ("text", 20, None, true),
        ("a vector", 20, field("vec", vector()), true),
        ("a number", 20, field("n", text("7")), true),
        ("few documents", 5, None, false),
        ("text to embed", 20, field("vec", text("x")), false),
        (
            "bytes to embed",
            20,
            field(
                "vec",
                DataValue::Bytes(vec![1, 2], Some("image/png".into())),
            ),
            false,
        ),
        (
            "token vectors",
            20,
            field("tokens", DataValue::VectorArray(vec![vec![1.0, 0.5]; 3])),
            false,
        ),
        (
            "a failed analysis",
            20,
            field("n", text("no number")),
            false,
        ),
    ] {
        run(async {
            let engine = engine().await;
            let first = ids("a", count);
            let mut docs = batch(&first);
            if let Some((name, value)) = value {
                docs[count - 2].1.fields.insert(name.into(), value);
            }
            let _stop = stop_after(engine, 2);
            let mut a = put(engine, docs);
            poll_once(&mut a).await;
            assert_eq!(applied(engine, &first).len(), 2, "{case}");
            assert_eq!(!turn_is_free(engine), expected, "{case}");
        });
    }
}

/// A batch whose embedder does not answer keeps no other batch waiting.
#[test]
fn a_batch_that_embeds_keeps_no_other_waiting() {
    run(async {
        let engine = with_embedder().await;
        let (first, second) = (ids("a", 20), ids("b", 20));
        // The document that waits holds its id's lock meanwhile.
        let mut docs = batch(&first);
        docs[10].0 = id_apart_from(&engine, &[&first[..], &second].concat());
        let waits = DataValue::Text("wait".into());
        docs[10].1.fields.insert("vec".into(), waits);
        let mut a = put(&engine, docs);
        poll_once(&mut a).await;
        engine.put_documents(batch(&second)).await.unwrap();
        assert_eq!(applied(&engine, &first).len(), 10);
        assert_eq!(applied(&engine, &second).len(), 20);
    });
}

/// Batches, single writes, commits, automatic commits and schema changes all
/// at once come to an end, with every document as its last write left it.
#[test]
fn every_kind_of_write_at_once_comes_to_an_end() {
    const ROUNDS: usize = 25;
    let mut schema = schema();
    schema.dynamic_field_policy = DynamicFieldPolicy::Dynamic;
    let engine = Engine::builder(memory(), schema).commit_policy(CommitPolicy::EveryDocs(70));
    let engine = Arc::new(run(engine.build()).unwrap());
    let (sender, receiver) = std::sync::mpsc::channel();
    let spawn = |work: Work| {
        let (engine, sender) = (engine.clone(), sender.clone());
        std::thread::spawn(move || {
            let runtime = runtime();
            for round in 0..ROUNDS {
                work(&engine, &runtime, round);
            }
            sender.send(()).unwrap();
        });
    };
    for caller in 0..4 {
        // Replaced in every round, half of them within the batch as well.
        spawn(Box::new(move |engine, runtime, _| {
            let ids = ids(&format!("batch{caller}-"), 40);
            let mut docs = batch(&[&ids[..], &ids[..20]].concat());
            // A field that another thread deletes, in the middle of a window.
            for (_, doc) in &mut docs[30..35] {
                doc.fields
                    .insert("extra".into(), DataValue::Text("e".into()));
            }
            while let Err(error) = runtime.block_on(engine.put_documents(docs.clone())) {
                // The field was deleted between the put's failure to add it a
                // second time and its look at whether it is there (Issue
                // #2065).
                let error = error.to_string();
                assert!(error.contains("already exists in the schema"), "{error}");
            }
        }));
    }
    spawn(Box::new(|engine, runtime, round| {
        for id in ids("single", 20) {
            runtime
                .block_on(engine.put_document(&id, doc("single")))
                .unwrap();
            if round % 2 == 0 {
                runtime.block_on(engine.delete_documents(&id)).unwrap();
            }
        }
    }));
    spawn(Box::new(|engine, runtime, _| {
        runtime.block_on(engine.commit()).unwrap();
    }));
    spawn(Box::new(|engine, runtime, _| {
        // Gone already, if no batch has added it since.
        let _ = runtime.block_on(engine.delete_field("extra"));
        std::thread::sleep(Duration::from_millis(1));
    }));
    for _ in 0..7 {
        receiver
            .recv_timeout(Duration::from_secs(60))
            .expect("a thread panicked, or waits for ever");
    }
    for caller in 0..4 {
        for id in ids(&format!("batch{caller}-"), 40) {
            assert_eq!(applied(&engine, &[id]).len(), 1);
        }
    }
    // The last round is an even one.
    assert!(applied(&engine, &ids("single", 20)).is_empty());
}
