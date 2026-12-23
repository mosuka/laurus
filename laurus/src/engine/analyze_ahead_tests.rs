//! The documents of a batch are analyzed ahead of their turn, in parallel and
//! without the lexical writer's lock (Issue #2053): the index, the errors and
//! the durability are those of single puts, and the analyses are used.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::schema::{DynamicFieldPolicy, FieldOption};
use super::search::{SearchRequestBuilder, TrackTotalHits};
use super::{CommitPolicy, Engine, UpdateFieldOptions, test_hooks};
use crate::analysis::analyzer::analyzer::Analyzer;
use crate::analysis::analyzer::standard::StandardAnalyzer;
use crate::data::{DataValue, Document};
use crate::engine::schema::Schema;
use crate::error::{LaurusError, Result};
use crate::lexical::core::field::{IntegerOption, TextOption};
use crate::lexical::search::searcher::{LexicalSearchQuery, SortField, SortOrder};
use crate::storage::Storage;
use crate::storage::memory::MemoryStorage;

type Batch = Vec<(String, Document)>;

fn memory() -> Arc<dyn Storage> {
    Arc::new(MemoryStorage::new(Default::default()))
}

/// Documents indexed on this thread, so far, with an analysis made ahead.
fn ahead() -> usize {
    test_hooks::analyzed_ahead()
}

/// Everything a reader can see of `engine` through `queries`: the hits in
/// order with the bits of their scores and their stored fields, and the exact
/// totals.
async fn seen(engine: &Engine, queries: &[&str]) -> Vec<String> {
    let mut seen = Vec::new();
    for query in queries {
        let request = SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from(*query))
            .limit(5_000)
            .track_total_hits(TrackTotalHits::Exact)
            .build();
        let found = engine.search(request).await.unwrap();
        seen.push(format!("{query}: {:?}", found.total_hits));
        for hit in found.results {
            let mut fields: Vec<_> = hit.document.unwrap().fields.into_iter().collect();
            fields.sort_by(|a, b| a.0.cmp(&b.0));
            seen.push(format!("{} {} {fields:?}", hit.id, hit.score.to_bits()));
        }
    }
    seen
}

fn many() -> IntegerOption {
    IntegerOption {
        multi_valued: true,
        ..Default::default()
    }
}

/// One field of every kind a batch may hold, single- and multi-valued.
fn every_kind() -> Schema {
    let texts = TextOption {
        multi_valued: true,
        ..Default::default()
    };
    Schema::builder()
        .add_text_field("body", TextOption::default())
        .add_text_field("tags", texts)
        .add_integer_field("n", IntegerOption::default())
        .add_integer_field("ns", many())
        .add_float_field("f", crate::lexical::core::field::FloatOption::default())
        .add_boolean_field("b", crate::lexical::core::field::BooleanOption::default())
        .add_datetime_field("t", crate::lexical::core::field::DateTimeOption::default())
        .add_geo_field("g", crate::lexical::core::field::GeoOption::default())
        .add_geo3d_field("p", crate::lexical::core::field::Geo3dOption::default())
        .add_bytes_field("raw", crate::lexical::core::field::BytesOption::default())
        .build()
}

const EVERY_KIND_QUERIES: [&str; 11] = [
    "body:common",
    "body:w3",
    "body:\"common w3\"",
    "tags:even",
    "n:[10 TO 90]",
    "ns:[5 TO 7]",
    "f:[1.0 TO 20.0]",
    "b:true",
    "t:[2026-01-05T00:00:00Z TO 2026-01-20T00:00:00Z]",
    "g:geo_distance(35.1, 139.0, 5000)",
    "p:geo3d_distance(1000, 0, 0, 200)",
];

/// The ids of the documents sorted by each field a sort can take, which reads
/// the columns the lexical index keeps of the converted values.
async fn sorted(engine: &Engine) -> Vec<String> {
    let mut sorted = Vec::new();
    for field in ["n", "f", "t", "b"] {
        let request = SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("body:common"))
            .sort_by(SortField::Field {
                name: field.into(),
                order: SortOrder::Desc,
            })
            .limit(5_000)
            .build();
        let hits = engine.search(request).await.unwrap().results;
        let ids: Vec<String> = hits.into_iter().map(|hit| hit.id).collect();
        sorted.push(format!("{field}: {}", ids.join(" ")));
    }
    sorted
}

/// Document `i`: every other one holds values the engine converts to the
/// types of their fields.
fn of_every_kind(i: usize) -> Document {
    let time = chrono::DateTime::from_timestamp(1_767_225_600 + i as i64 * 3_600, 0).unwrap();
    let doc = Document::builder()
        .add_text("body", format!("common w{} {}", i % 7, "x ".repeat(i % 5)))
        .add_geo("g", 35.0 + i as f64 * 0.001, 139.0)
        .add_geo_ecef("p", i as f64 * 5.0, 0.0, 0.0)
        .add_bytes("raw", vec![i as u8; 3]);
    let tag = if i.is_multiple_of(2) { "even" } else { "odd" };
    let doc = if i.is_multiple_of(2) {
        doc.add_integer("n", i as i64)
            .add_field("ns", DataValue::Int64Array(vec![i as i64 % 9, 40]))
            .add_field("tags", DataValue::TextArray(vec![tag.into(), "all".into()]))
            .add_float("f", i as f64 / 10.0)
            .add_boolean("b", i.is_multiple_of(4))
            .add_datetime("t", time)
    } else {
        doc.add_text("n", i.to_string())
            .add_integer("ns", i as i64 % 9)
            .add_text("tags", tag)
            .add_integer("f", i as i64 / 10)
            .add_text("b", if i % 4 == 1 { "true" } else { "false" })
            .add_text("t", time.to_rfc3339())
    };
    doc.build()
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

/// A batch leaves the index that single puts leave, whatever the number of
/// threads: ids, scores, stored values and totals, for every kind of field
/// and for values that need converting. Every document is indexed with the
/// analysis made ahead.
#[test]
fn a_batch_leaves_the_index_of_single_puts() {
    const DOCS: usize = 600;
    let documents = || (0..DOCS).map(|i| (format!("d{i}"), of_every_kind(i)));
    let single = runtime().block_on(async {
        let engine = Engine::new(memory(), every_kind()).await.unwrap();
        for (id, doc) in documents() {
            engine.put_document(&id, doc).await.unwrap();
        }
        engine.commit().await.unwrap();
        (
            seen(&engine, &EVERY_KIND_QUERIES).await,
            sorted(&engine).await,
        )
    });
    assert!(single.1[0].starts_with("n: d599 d598 "), "{}", single.1[0]);
    for query in EVERY_KIND_QUERIES {
        let prefix = format!("{query}: ");
        let at = single.0.iter().position(|line| line.starts_with(&prefix));
        let hit = single.0.get(at.unwrap() + 1);
        assert!(
            hit.is_some_and(|line| line.starts_with('d')),
            "{query} matches nothing"
        );
    }

    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let before = ahead();
            let batched = runtime().block_on(async {
                let engine = Engine::new(memory(), every_kind()).await.unwrap();
                engine.put_documents(documents().collect()).await.unwrap();
                engine.commit().await.unwrap();
                (
                    seen(&engine, &EVERY_KIND_QUERIES).await,
                    sorted(&engine).await,
                )
            });
            assert_eq!(batched, single, "{threads} threads");
            assert_eq!(ahead() - before, DOCS, "{threads} threads");
        });
    }
}

/// Repeated ids, chunks and an automatic commit inside a window give what
/// they give one document at a time.
#[tokio::test]
async fn repeated_ids_chunks_and_commits_within_a_window() {
    let schema = || {
        Schema::builder()
            .add_text_field("body", TextOption::default())
            .build()
    };
    // Most ids twice, 40 documents apart, in one window of 200.
    let documents = || {
        (0..200).map(|i| {
            let id = format!("d{}", i % 40 + i / 80 * 40);
            let doc = Document::builder().add_text("body", format!("common v{i}"));
            (id, doc.build())
        })
    };
    for as_chunks in [false, true] {
        for policy in [CommitPolicy::Manual, CommitPolicy::EveryDocs(30)] {
            let engine = async || {
                Engine::builder(memory(), schema())
                    .commit_policy(policy)
                    .build()
                    .await
                    .unwrap()
            };
            let (one, batch) = (engine().await, engine().await);
            for (id, doc) in documents() {
                if as_chunks {
                    one.add_document(&id, doc).await.unwrap();
                } else {
                    one.put_document(&id, doc).await.unwrap();
                }
            }
            let before = ahead();
            let docs: Batch = documents().collect();
            if as_chunks {
                batch.add_documents(docs).await.unwrap();
            } else {
                batch.put_documents(docs).await.unwrap();
            }
            assert_eq!(ahead() - before, 200);
            one.commit().await.unwrap();
            batch.commit().await.unwrap();
            let queries = ["body:common", "body:v0", "body:v170"];
            let expected = seen(&one, &queries).await;
            assert_eq!(expected[0].contains("200"), as_chunks, "{}", expected[0]);
            assert_eq!(seen(&batch, &queries).await, expected, "chunks {as_chunks}");
        }
    }
}

/// An analyzer that fails on "boom", panics on "crash", and waits on "gate"
/// until it is opened, reporting that it does.
#[derive(Debug)]
struct Fussy {
    inner: StandardAnalyzer,
    waiting: Arc<AtomicBool>,
    open: Arc<AtomicBool>,
}

impl Analyzer for Fussy {
    fn analyze(&self, text: &str) -> Result<crate::analysis::token::TokenStream> {
        if text.contains("boom") {
            return Err(LaurusError::analysis(format!("cannot analyze '{text}'")));
        }
        assert!(!text.contains("crash"), "the analyzer panics");
        if text.contains("gate") {
            self.waiting.store(true, Ordering::Release);
            wait_until("the gate's opening", || self.open.load(Ordering::Acquire));
        }
        self.inner.analyze(text)
    }

    fn name(&self) -> &str {
        "fussy"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn wait_until(what: &str, done: impl Fn() -> bool) {
    let started = Instant::now();
    while !done() {
        assert!(started.elapsed() < Duration::from_secs(30), "no {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

async fn fussy(
    storage: Arc<dyn Storage>,
    waiting: &Arc<AtomicBool>,
    open: &Arc<AtomicBool>,
) -> Engine {
    let schema = Schema::builder()
        .add_text_field("body", TextOption::default())
        .add_integer_field("n", IntegerOption::default())
        .build();
    Engine::builder(storage, schema)
        .analyzer(Arc::new(Fussy {
            inner: StandardAnalyzer::new().unwrap(),
            waiting: waiting.clone(),
            open: open.clone(),
        }))
        .build()
        .await
        .unwrap()
}

/// A document that cannot be indexed, in the middle of a window, fails the
/// batch at its own turn with the error a single put gets: the documents
/// before it are applied and durable, and none after it is.
#[tokio::test]
async fn a_failing_document_fails_at_its_turn() {
    let unused = Arc::new(AtomicBool::new(false));
    let bad_text = || Document::builder().add_text("body", "common boom").build();
    let bad_number = || {
        Document::builder()
            .add_text("body", "common")
            .add_text("n", "seven")
            .build()
    };
    for (label, bad) in [("text", bad_text()), ("number", bad_number())] {
        let storage = memory();
        let engine = fussy(storage.clone(), &unused, &unused).await;
        let single = engine.put_document("x", bad.clone()).await.unwrap_err();

        let mut docs: Batch = (0..50)
            .map(|i| {
                let doc = Document::builder().add_text("body", format!("common w{i}"));
                (format!("d{i}"), doc.build())
            })
            .collect();
        docs[20].1 = bad.clone();
        // A later one fails too, and must not be the one reported.
        docs[30].1 = bad;
        let before = ahead();
        let error = engine.put_documents(docs).await.unwrap_err();
        let LaurusError::BatchIngest {
            failed_index,
            failed_id,
            applied,
            source,
        } = &error
        else {
            panic!("{label}: {error}");
        };
        assert_eq!((*failed_index, *applied), (20, 20), "{label}");
        assert_eq!(failed_id, "d20", "{label}");
        assert_eq!(source.to_string(), single.to_string(), "{label}");
        assert_eq!(ahead() - before, 20, "{label}");

        // Not committed: the next open finds the documents in the WAL.
        drop(engine);
        let engine = fussy(storage, &unused, &unused).await;
        engine.commit().await.unwrap();
        let found = seen(&engine, &["body:common"]).await;
        assert_eq!(found.len(), 1 + 20, "{label}: {found:?}");
    }
}

/// An analyzer that panics in the middle of a window does so at the
/// document's turn: the documents before it are applied.
#[test]
fn an_analyzer_panics_at_the_documents_turn() {
    let unused = Arc::new(AtomicBool::new(false));
    let engine = runtime().block_on(fussy(memory(), &unused, &unused));
    let docs: Batch = (0..50)
        .map(|i| {
            let text = if i == 20 { "common crash" } else { "common" };
            let doc = Document::builder().add_text("body", text).build();
            (format!("d{i}"), doc)
        })
        .collect();
    let before = ahead();
    let put = std::panic::AssertUnwindSafe(|| runtime().block_on(engine.put_documents(docs)));
    assert!(std::panic::catch_unwind(put).is_err());
    assert_eq!(ahead() - before, 20);
    let found = runtime().block_on(async {
        engine.commit().await.unwrap();
        seen(&engine, &["body:common"]).await
    });
    assert_eq!(found.len(), 1 + 20, "{found:?}");
}

/// Each policy treats the values it drops, or refuses, in a batch as in
/// single puts: undeclared fields, values that cannot be converted, nulls,
/// and an `_id` among the fields.
#[tokio::test]
async fn a_batch_follows_the_dynamic_field_policy() {
    let documents = || {
        (0..40).map(|i| {
            let doc = Document::builder().add_text("body", format!("common w{}", i % 3));
            let doc = match i % 5 {
                0 => doc.add_text("n", "seven"),
                1 => doc.add_field("n", DataValue::Null),
                2 => doc.add_text("n", format!("{i}")),
                3 => doc.add_text("_id", "stolen").add_integer("n", i),
                _ => doc.add_text("extra", "undeclared"),
            };
            (format!("d{i}"), doc.build())
        })
    };
    for policy in [
        DynamicFieldPolicy::Strict,
        DynamicFieldPolicy::Dynamic,
        DynamicFieldPolicy::Ignore,
    ] {
        let engine = async || {
            let schema = Schema::builder()
                .add_text_field("body", TextOption::default())
                .add_integer_field("n", IntegerOption::default())
                .dynamic_field_policy(policy);
            Engine::new(memory(), schema.build()).await.unwrap()
        };
        let (one, batch) = (engine().await, engine().await);
        // A batch stops at its first failure: put the rest again, as the
        // caller of single puts goes on.
        let mut errors = (Vec::new(), Vec::new());
        for (id, doc) in documents() {
            if let Err(error) = one.put_document(&id, doc).await {
                errors.0.push((id, error.to_string()));
            }
        }
        let before = ahead();
        let mut left: Batch = documents().collect();
        while let Err(error) = batch.put_documents(left.clone()).await {
            let LaurusError::BatchIngest {
                failed_index,
                failed_id,
                source,
                ..
            } = error
            else {
                panic!("{error}");
            };
            errors.1.push((failed_id, source.to_string()));
            left.drain(..=failed_index);
        }
        assert_eq!(errors.1, errors.0, "{policy:?}");
        assert!(ahead() > before, "{policy:?}");
        let fails = policy != DynamicFieldPolicy::Ignore;
        assert_eq!(!errors.0.is_empty(), fails, "{policy:?}");
        one.commit().await.unwrap();
        batch.commit().await.unwrap();
        let queries = ["body:common", "n:[0 TO 100]", "_id:d3"];
        let expected = seen(&one, &queries).await;
        assert!(expected.iter().any(|line| line.starts_with("d3 ")));
        assert_eq!(seen(&batch, &queries).await, expected, "{policy:?}");
    }
}

/// Lets the thread that puts a batch analyze at once, and holds any other
/// until `open`.
#[derive(Debug, Default)]
struct HoldsHelpers {
    putting: OnceLock<ThreadId>,
    analyzed: AtomicUsize,
    held: AtomicUsize,
    open: AtomicBool,
}

#[derive(Debug)]
struct HoldingAnalyzer(StandardAnalyzer, Arc<HoldsHelpers>);

impl Analyzer for HoldingAnalyzer {
    fn analyze(&self, text: &str) -> Result<crate::analysis::token::TokenStream> {
        let state = &self.1;
        if text.contains("held") {
            if state.putting.get() == Some(&std::thread::current().id()) {
                // Leave the helper the time to claim a document.
                std::thread::sleep(Duration::from_millis(2));
                state.analyzed.fetch_add(1, Ordering::AcqRel);
            } else {
                state.held.fetch_add(1, Ordering::AcqRel);
                wait_until("the helper's release", || {
                    state.open.load(Ordering::Acquire)
                });
            }
        }
        self.0.analyze(text)
    }

    fn name(&self) -> &str {
        "holding"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A batch put from one of rayon's threads, inside a runtime, waits for its
/// helper without running another task of the pool, which could not enter a
/// runtime of its own there. The pool's only other free thread is the helper,
/// held in a document, so that a second put waits for the first to end. (The
/// pool is larger, as the batch's share of it depends on the other tests'
/// searches.)
#[test]
fn a_batch_put_from_a_worker_runs_no_other_task() {
    const DOCS: usize = 32;
    let state = Arc::new(HoldsHelpers::default());
    let engine = Arc::new(runtime().block_on(async {
        let schema = Schema::builder().add_text_field("body", TextOption::default());
        Engine::builder(memory(), schema.build())
            .analyzer(Arc::new(HoldingAnalyzer(
                StandardAnalyzer::new().unwrap(),
                state.clone(),
            )))
            .build()
            .await
            .unwrap()
    }));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();
    let busy = Arc::new(AtomicUsize::new(0));
    for _ in 0..6 {
        let (state, busy) = (state.clone(), busy.clone());
        pool.spawn(move || {
            busy.fetch_add(1, Ordering::AcqRel);
            // No panic, which would end the process.
            let started = Instant::now();
            while !state.open.load(Ordering::Acquire) && started.elapsed().as_secs() < 90 {
                std::thread::sleep(Duration::from_millis(1));
            }
        });
    }
    wait_until("busy pool", || busy.load(Ordering::Acquire) == 6);
    let (sender, receiver) = std::sync::mpsc::channel();
    let spawn = |docs: Batch, first: bool| {
        let (engine, state, sender) = (engine.clone(), state.clone(), sender.clone());
        pool.spawn(move || {
            if first {
                state.putting.set(std::thread::current().id()).unwrap();
            }
            let put = std::panic::AssertUnwindSafe(|| {
                runtime().block_on(engine.put_documents(docs)).unwrap();
            });
            let _ = sender.send(std::panic::catch_unwind(put).is_ok());
        });
    };
    let doc = |text: &str| Document::builder().add_text("body", text).build();
    spawn(
        (0..DOCS)
            .map(|i| (format!("d{i}"), doc("common held")))
            .collect(),
        true,
    );
    wait_until("the helper's claim", || {
        state.held.load(Ordering::Acquire) == 1
    });
    wait_until("the end of the others", || {
        state.analyzed.load(Ordering::Acquire) == DOCS - 1
    });
    // The first put waits for its helper now, or is about to.
    spawn(vec![("other".into(), doc("common"))], false);
    std::thread::sleep(Duration::from_millis(100));
    state.open.store(true, Ordering::Release);
    for _ in 0..2 {
        let put = receiver.recv_timeout(Duration::from_secs(30)).unwrap();
        assert!(put, "a put panicked");
    }
    let found = runtime().block_on(async {
        engine.commit().await.unwrap();
        seen(&engine, &["body:common"]).await
    });
    assert_eq!(found.len(), 1 + DOCS + 1);
}

/// A put that analyzes holds no lock another put or a search needs.
#[test]
fn searches_and_puts_go_on_while_a_document_is_analyzed() {
    for batched in [false, true] {
        let (waiting, open) = (
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        );
        let engine = Arc::new(runtime().block_on(async {
            let engine = fussy(memory(), &waiting, &open).await;
            let doc = Document::builder().add_text("body", "common").build();
            engine.put_document("old", doc).await.unwrap();
            engine.commit().await.unwrap();
            engine
        }));
        let slow = {
            let engine = engine.clone();
            std::thread::spawn(move || {
                let doc = |text: &str| Document::builder().add_text("body", text).build();
                runtime().block_on(async {
                    if batched {
                        let mut docs: Batch =
                            (0..10).map(|i| (format!("s{i}"), doc("common"))).collect();
                        docs[4].1 = doc("common gate");
                        engine.put_documents(docs).await.unwrap();
                    } else {
                        engine.put_document("s4", doc("common gate")).await.unwrap();
                    }
                });
            })
        };
        wait_until("analysis", || waiting.load(Ordering::Acquire));
        // A commit writes to the schema, and the searches behind it wait.
        assert!(engine.schema.try_write().is_some(), "batched {batched}");

        // An id whose lock the slow put does not hold.
        let id = (0..)
            .map(|i| format!("other{i}"))
            .find(|id| !std::ptr::eq(engine.id_lock(id), engine.id_lock("s4")))
            .unwrap();
        let (sender, receiver) = std::sync::mpsc::channel();
        let quick = {
            let engine = engine.clone();
            std::thread::spawn(move || {
                runtime().block_on(async {
                    let doc = Document::builder().add_text("body", "common").build();
                    engine.put_document(&id, doc).await.unwrap();
                    let found = seen(&engine, &["body:common"]).await;
                    let _ = sender.send(found.len());
                });
            })
        };
        let found = receiver.recv_timeout(Duration::from_secs(10));
        let still_waiting = !open.swap(true, Ordering::AcqRel);
        slow.join().unwrap();
        quick.join().unwrap();
        assert!(still_waiting);
        assert_eq!(found.expect("a put waited for the analysis"), 1 + 1);
    }
}

/// The fields change between the analysis of a window and the turn of its
/// later documents: those are indexed under the new fields. The batch is
/// stopped before document 10 by its id's lock.
#[tokio::test]
async fn a_schema_change_within_a_window_reaches_its_later_documents() {
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Change {
        Update,
        Add,
        Delete,
    }
    for change in [Change::Update, Change::Add, Change::Delete] {
        let schema = Schema::builder()
            .add_text_field("body", TextOption::default())
            .add_integer_field("code", IntegerOption::default())
            .dynamic_field_policy(DynamicFieldPolicy::Ignore);
        let engine = Engine::new(memory(), schema.build()).await.unwrap();
        let ids: Vec<String> = (0..20).map(|i| format!("d{i}")).collect();
        // An id whose lock no other document of the batch takes.
        let stop = (0..)
            .map(|i| format!("stop{i}"))
            .find(|stop| {
                ids.iter()
                    .all(|id| !std::ptr::eq(engine.id_lock(id), engine.id_lock(stop)))
            })
            .unwrap();
        let docs: Batch = ids
            .iter()
            .enumerate()
            .map(|(i, id)| {
                let doc = Document::builder()
                    .add_text("body", "common")
                    .add_text("code", "007")
                    .add_text("later", "word")
                    .build();
                (if i == 10 { stop.clone() } else { id.clone() }, doc)
            })
            .collect();
        let before = ahead();
        let held = engine.id_lock(&stop).lock().await;
        let mut put = Box::pin(tokio::task::unconstrained(engine.put_documents(docs)));
        assert!(
            futures::poll!(put.as_mut()).is_pending(),
            "the batch waits for document 10's id"
        );
        assert_eq!(ahead() - before, 10);
        let text = || FieldOption::Text(TextOption::default());
        match change {
            Change::Update => {
                let reindex = UpdateFieldOptions {
                    reindex: true,
                    ..Default::default()
                };
                engine.update_field("code", text(), reindex).await.unwrap();
            }
            Change::Add => drop(engine.add_field("later", text()).await.unwrap()),
            Change::Delete => drop(engine.delete_field("code").await.unwrap()),
        }
        drop(held);
        put.await.unwrap();
        assert_eq!(ahead() - before, 10, "{change:?}: analyses made before it");
        engine.commit().await.unwrap();

        let holding = |field: &str, term: &str| {
            engine
                .lexical
                .find_doc_ids_by_term(field, term)
                .unwrap()
                .len()
        };
        let counts = (
            holding("code", "7"),
            holding("code", "007"),
            holding("later", "word"),
        );
        let expected = match change {
            // The first ten were rebuilt from their stored numbers.
            Change::Update => (10, 10, 0),
            Change::Add => (20, 0, 10),
            Change::Delete => (0, 0, 0),
        };
        assert_eq!(counts, expected, "{change:?}");
        assert_eq!(holding("body", "common"), 20, "{change:?}");
    }
}

/// Under `DynamicFieldPolicy::Dynamic`, a document in the middle of a window
/// adds a field: the index is that of single puts, and only the document
/// that adds it is analyzed at its turn.
#[tokio::test]
async fn a_document_that_adds_a_field_ends_the_window() {
    let schema = || {
        Schema::builder()
            .add_text_field("body", TextOption::default())
            .dynamic_field_policy(DynamicFieldPolicy::Dynamic)
            .build()
    };
    let documents = || {
        (0..60).map(|i| {
            let doc = Document::builder().add_text("body", format!("common w{}", i % 5));
            let doc = if i >= 20 {
                doc.add_text("extra", format!("late e{}", i % 3))
            } else {
                doc
            };
            let doc = if i == 40 {
                doc.add_integer("num", 7)
            } else {
                doc
            };
            (format!("d{i}"), doc.build())
        })
    };
    let one = Engine::new(memory(), schema()).await.unwrap();
    for (id, doc) in documents() {
        one.put_document(&id, doc).await.unwrap();
    }
    let batch = Engine::new(memory(), schema()).await.unwrap();
    let before = ahead();
    batch.put_documents(documents().collect()).await.unwrap();
    assert_eq!(ahead() - before, 60 - 2, "documents 20 and 40 add a field");
    one.commit().await.unwrap();
    batch.commit().await.unwrap();
    let queries = [
        "body:common",
        "body:w3",
        "extra:late",
        "extra:e1",
        "num:[1 TO 9]",
    ];
    let expected = seen(&one, &queries).await;
    assert!(expected.iter().any(|line| line.starts_with("d40 ")));
    assert_eq!(seen(&batch, &queries).await, expected);
}

/// A batch of a few short documents is not handed to other threads, and a
/// window is bounded by its documents and by their weight: here 256 KiB of
/// text each, or as much in numbers.
#[tokio::test]
async fn small_batches_are_analyzed_at_their_turn_and_long_texts_ahead() {
    let schema = Schema::builder().add_text_field("body", TextOption::default());
    let engine = Engine::new(memory(), schema.build()).await.unwrap();
    let docs = |n: usize, text: &str| -> Batch {
        (0..n)
            .map(|i| {
                (
                    format!("d{i}"),
                    Document::builder().add_text("body", text).build(),
                )
            })
            .collect()
    };
    let long = "common ".repeat(1_500);
    // Arrays weigh by their elements, and bytes by their length.
    assert_eq!(
        super::analysis_weight(&DataValue::Int64Array(vec![1; 100])),
        1_600
    );
    assert_eq!(
        super::analysis_weight(&DataValue::Bytes(vec![0; 100], None)),
        100
    );
    for (docs, expected) in [
        (docs(1, "common"), 0),
        (docs(7, "common"), 0),
        (docs(8, "common"), 8),
        (docs(1, &long), 0),
        (docs(2, &long), 2),
        // The last window of 256 + 3 is too small.
        (docs(259, "common"), 256),
    ] {
        let (n, before) = (docs.len(), ahead());
        engine.put_documents(docs).await.unwrap();
        assert_eq!(ahead() - before, expected, "{n} documents");
    }

    test_hooks::take_windows();
    engine.put_documents(docs(600, "common")).await.unwrap();
    assert_eq!(test_hooks::take_windows(), [256, 256, 88]);
    let heavy = "common words ".repeat((1 << 18) / 13 + 1);
    engine.put_documents(docs(10, &heavy)).await.unwrap();
    assert_eq!(test_hooks::take_windows(), [4, 4, 2]);
    let schema = Schema::builder().add_integer_field("ns", many());
    let engine = Engine::new(memory(), schema.build()).await.unwrap();
    let numbers = DataValue::Int64Array(vec![7; (1 << 18) / 16]);
    let docs = (0..10).map(|i| {
        let doc = Document::builder().add_field("ns", numbers.clone());
        (format!("d{i}"), doc.build())
    });
    engine.put_documents(docs.collect()).await.unwrap();
    assert_eq!(test_hooks::take_windows(), [4, 4, 2]);
}
