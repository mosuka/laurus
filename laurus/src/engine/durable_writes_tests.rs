//! The engine's writes are applied before their WAL records are durable, and
//! acknowledged after (Issue #2062): they do not keep each other waiting, and
//! a crash at any moment keeps every write that was acknowledged, also during
//! a commit (Issue #2063).

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::Engine;
use super::schema::Schema;
use super::search::{SearchRequestBuilder, VectorSearchQuery};
use super::test_hooks;
use crate::data::{DataValue, Document};
use crate::lexical::core::field::TextOption;
use crate::storage::Storage;
use crate::store::log::WalSyncPolicy;
use crate::store::log::crash_storage::{CrashStorage, doc, run, runtime, wait_until};
use crate::vector::core::field::FlatOption;
use crate::vector::core::vector::Vector;
use crate::vector::store::request::QueryVector;

/// A text field, `title`, and a vector field, `vec`.
fn schema() -> Schema {
    Schema::builder()
        .add_text_field("title", TextOption::default())
        .add_flat_field("vec", FlatOption::default().dimension(2))
        .build()
}

fn open(storage: Arc<dyn Storage>) -> Engine {
    run(Engine::new(storage, schema())).unwrap()
}

/// A document of [`schema`].
fn with_vector(title: &str) -> Document {
    let mut doc = doc(title);
    let vector = DataValue::Vector(vec![1.0, 0.5]);
    doc.fields.insert("vec".into(), vector);
    doc
}

/// The ids a vector search finds, once each version is committed, sorted.
fn ids_with_a_vector(engine: &Engine) -> Vec<String> {
    run(engine.commit()).unwrap();
    let request = SearchRequestBuilder::new()
        .vector_query(VectorSearchQuery::Vectors(vec![QueryVector {
            vector: Vector::new(vec![1.0, 0.5]),
            weight: 1.0,
            fields: None,
        }]))
        .limit(1_000)
        .build();
    let found = run(engine.search(request)).unwrap().results;
    let mut ids: Vec<String> = found.into_iter().map(|hit| hit.id).collect();
    ids.sort();
    ids
}

/// The titles of the live versions of `id`.
fn titles(engine: &Engine, id: &str) -> Vec<String> {
    let found = run(engine.get_documents(id)).unwrap();
    found
        .iter()
        .map(|doc| match &doc.fields["title"] {
            DataValue::Text(title) => title.clone(),
            other => panic!("{other:?}"),
        })
        .collect()
}

/// `count` ids whose lock is not that of `id`: ids share 64 locks, and which
/// ones share one changes from run to run.
fn ids_apart_from(engine: &Engine, id: &str, count: usize) -> Vec<String> {
    (0..)
        .map(|i| format!("b{i}"))
        .filter(|other| !std::ptr::eq(engine.id_lock(other), engine.id_lock(id)))
        .take(count)
        .collect()
}

/// While one put waits for its sync, other writes are applied, and wait for
/// the next sync only: the engine holds none of its locks while it waits.
/// With a vector field, a delete is applied only after its sync, as a commit
/// may persist its marks without a lock that would keep it from doing so.
/// Without one it holds the vector writer, and is applied before.
#[test]
fn the_engine_applies_other_writes_while_a_put_waits_for_its_sync() {
    let text_only = Schema::builder()
        .add_text_field("title", TextOption::default())
        .build();
    for (schema, deleted_before) in [(schema(), false), (text_only, true)] {
        let storage = CrashStorage::new();
        let engine = &run(Engine::new(storage.clone(), schema)).unwrap();
        run(engine.put_document("old", doc("old"))).unwrap();
        let ids = ids_apart_from(engine, "old", 21);
        let (a, batch) = (&ids[0], &ids[1..]);
        let (syncs, records) = (storage.begun(), engine.log.last_seq());
        std::thread::scope(|s| {
            let _held = storage.hold();
            s.spawn(|| run(engine.put_document(a, doc("a"))));
            wait_until("the put's sync begins", || storage.begun() == syncs + 1);
            let others = [
                s.spawn(|| run(engine.put_document(a, doc("a2")))),
                s.spawn(|| run(engine.delete_documents("old"))),
                s.spawn(|| {
                    let batch = batch.iter().map(|id| (id.clone(), doc("b"))).collect();
                    run(engine.put_documents(batch))
                }),
            ];
            wait_until("the others are appended", || {
                engine.log.last_seq() == records + 23
            });
            wait_until("the puts are applied", || {
                titles(engine, a) == ["a2"] && batch.iter().all(|id| titles(engine, id) == ["b"])
            });
            if deleted_before {
                wait_until("the delete is applied", || titles(engine, "old").is_empty());
            } else {
                assert_eq!(titles(engine, "old"), ["old"]);
            }
            assert!(others.iter().all(|other| !other.is_finished()));
            storage.allow_all();
            for other in others {
                other.join().unwrap().unwrap();
            }
        });
        assert_eq!(storage.begun(), syncs + 2, "the others share one sync");
        assert!(titles(engine, "old").is_empty());
    }
}

/// A delete next to a vector commit, which may persist its marks right away,
/// is in the index a crash leaves in full or not at all, under either policy.
#[test]
fn a_delete_during_a_vector_commit_is_kept_in_full_or_not_at_all() {
    for policy in [
        WalSyncPolicy::PerRecord,
        WalSyncPolicy::group_with_defaults(),
    ] {
        let storage = CrashStorage::new();
        let builder = Engine::builder(storage.clone(), schema()).wal_sync_policy(policy);
        let engine = &run(builder.build()).unwrap();
        for id in ["a", "b"] {
            run(engine.put_document(id, with_vector(id))).unwrap();
        }
        run(engine.commit()).unwrap();
        run(engine.put_document("c", with_vector("c"))).unwrap();
        std::thread::scope(|s| {
            let commit = engine.vector.commit_through(0, || {
                engine.log.flush_wal()?;
                let delete = s.spawn(|| run(engine.delete_documents("a")).unwrap());
                // It waits for the commit, or is applied by now.
                let started = Instant::now();
                while !delete.is_finished() && started.elapsed() < Duration::from_millis(200) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Ok(())
            });
            run(commit).unwrap();
            let reopened = open(storage.crash());
            let found = titles(&reopened, "a").len();
            let vectors = ids_with_a_vector(&reopened);
            assert_eq!(
                vectors.iter().filter(|id| *id == "a").count(),
                found,
                "{policy:?}: {vectors:?}"
            );
        });
        assert!(titles(engine, "a").is_empty());
    }
}

/// A process that ends before it synced the WAL leaves records that the next
/// one reads from the file, and that a crash still loses. The next one makes
/// them durable before it applies and commits them.
#[test]
fn a_crash_during_a_recovery_loses_neither_version() {
    let storage = CrashStorage::new();
    let engine = open(storage.clone());
    run(engine.put_document("a", with_vector("old"))).unwrap();
    run(engine.commit()).unwrap();
    storage.fail_syncs(true);
    assert!(run(engine.put_document("a", with_vector("new"))).is_err());
    storage.fail_syncs(false);
    std::mem::forget(engine);

    let crashed = Arc::new(Mutex::new(None));
    let (left, at) = (Arc::clone(&crashed), storage.clone());
    test_hooks::set_after_lexical_commit(move || *left.lock() = Some(at.crash()));
    let reopened = open(storage.clone());
    assert_eq!(
        titles(&reopened, "a"),
        ["new"],
        "precondition: the file has it"
    );
    run(reopened.commit()).unwrap();

    let reopened = open(crashed.lock().take().unwrap());
    assert_eq!(titles(&reopened, "a"), ["new"]);
    assert_eq!(ids_with_a_vector(&reopened), ["a"]);
}

/// A put whose sync fails reports it, and stops writes and commits until the
/// index is reopened, which finds every write acknowledged before. A sync in
/// place, of an output that cannot sync apart, fails the same way.
#[test]
fn a_failed_sync_stops_the_engines_writes() {
    for in_place in [false, true] {
        a_failed_sync_stops_writes(in_place);
    }
}

fn a_failed_sync_stops_writes(in_place: bool) {
    let storage = CrashStorage::new();
    if in_place {
        storage.sync_in_place();
    }
    let engine = open(storage.clone());
    run(engine.put_document("a", doc("a"))).unwrap();
    storage.fail_syncs(true);
    let error = run(engine.put_document("b", doc("b"))).unwrap_err();
    assert!(
        error.to_string().contains("injected sync failure"),
        "{error}"
    );
    storage.fail_syncs(false);

    let reason = engine.write_stop_reason().expect("writes must stop");
    assert!(reason.contains("injected sync failure"), "{reason}");
    assert!(run(engine.put_document("c", doc("c"))).is_err());
    assert!(run(engine.delete_documents("a")).is_err());
    assert!(run(engine.put_documents(vec![("c".into(), doc("c"))])).is_err());
    assert!(run(engine.commit()).is_err());
    drop(engine);

    let reopened = open(storage.crash());
    assert_eq!(titles(&reopened, "a"), ["a"]);
    assert!(titles(&reopened, "b").is_empty() && titles(&reopened, "c").is_empty());
}

/// A write that waits for another one's sync does not block its thread: the
/// other tasks of the runtime go on. Cancelled there, it stays applied, and
/// the next sync makes it durable.
#[test]
fn a_write_that_waits_for_a_sync_lets_other_tasks_run() {
    let storage = CrashStorage::new();
    let engine = &open(storage.clone());
    let before = storage.begun();
    let released = &AtomicBool::new(false);
    std::thread::scope(|s| {
        let _held = storage.hold();
        s.spawn(|| run(engine.put_document("held", doc("a"))).unwrap());
        wait_until("the put's sync begins", || storage.begun() == before + 1);
        // Ends the test if the thread below is blocked.
        s.spawn(|| {
            let started = Instant::now();
            while !released.load(Ordering::SeqCst) && started.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_millis(1));
            }
            storage.allow_all();
        });
        let wait = Duration::from_millis(20);
        run(async {
            for write in [
                tokio::time::timeout(wait, engine.put_document("b", doc("b"))).await,
                tokio::time::timeout(wait, engine.put_documents(vec![("c".into(), doc("c"))]))
                    .await,
            ] {
                assert!(write.is_err(), "the write must wait, and not block");
            }
        });
        released.store(true, Ordering::SeqCst);
    });
    assert_eq!(titles(engine, "b"), ["b"]);
    run(engine.put_document("later", doc("a"))).unwrap();
    let reopened = open(storage.crash());
    assert_eq!(titles(&reopened, "b"), ["b"]);
    assert_eq!(titles(&reopened, "c"), ["c"]);
}

/// A batch whose sync fails reports it, and the next write and the next
/// commit fail: the batch's records may be gone from the WAL.
#[test]
fn a_batch_whose_sync_fails_leaves_the_wal_closed() {
    let storage = CrashStorage::new();
    let engine = open(storage.clone());
    storage.fail_syncs(true);
    let batch = vec![("a".to_string(), doc("a")), ("b".to_string(), doc("b"))];
    assert!(run(engine.put_documents(batch)).is_err());
    storage.fail_syncs(false);
    let reason = engine.write_stop_reason().expect("writes must stop");
    assert!(reason.contains("injected sync failure"), "{reason}");
    assert!(run(engine.commit()).is_err());
    assert!(run(engine.put_document("c", doc("c"))).is_err());
}

/// A commit may persist the deletion of a put's previous version and not yet
/// its new one, which is applied apart. The put's record is durable by then,
/// also if it was appended after the commit had flushed the WAL: a crash
/// would lose both versions otherwise.
#[test]
fn a_commit_during_a_replacement_loses_neither_version() {
    let storage = CrashStorage::new();
    let engine = &open(storage.clone());
    run(engine.put_document("a", with_vector("old"))).unwrap();
    run(engine.commit()).unwrap();
    run(engine.put_document("b", with_vector("b"))).unwrap();

    let flushed = Arc::new(AtomicBool::new(false));
    let deleted = Arc::new(AtomicBool::new(false));
    std::thread::scope(|s| {
        s.spawn(|| {
            let (flushed, deleted) = (Arc::clone(&flushed), Arc::clone(&deleted));
            test_hooks::set_after_wal_flush(move || {
                flushed.store(true, Ordering::SeqCst);
                wait_until("the old version is deleted", || {
                    deleted.load(Ordering::SeqCst)
                });
            });
            run(engine.commit()).unwrap();
        });
        wait_until("the commit flushed the WAL", || {
            flushed.load(Ordering::SeqCst)
        });
        storage.crash_after_replacing("lexical/segments.json");
        let (storage, deleted) = (storage.clone(), deleted.clone());
        test_hooks::set_after_previous_deleted(move || {
            deleted.store(true, Ordering::SeqCst);
            wait_until("the commit published the deletion", || {
                storage.left().is_some()
            });
        });
        // A batch, whose records are durable only once it ends.
        let batch = vec![("a".to_string(), with_vector("new"))];
        run(engine.put_documents(batch)).unwrap();
    });
    let reopened = open(storage.left().unwrap());
    assert_eq!(titles(&reopened, "a"), ["new"]);
    assert_eq!(ids_with_a_vector(&reopened), ["a", "b"]);
}

/// The same for a put between a commit's lexical and its vector part, which
/// persists the put's vector and the deletion of the previous one, while the
/// committed lexical index holds only the previous version.
#[test]
fn a_put_between_the_commits_of_the_stores_loses_no_vector() {
    let storage = CrashStorage::new();
    let engine = Arc::new(open(storage.clone()));
    run(engine.put_document("a", with_vector("old"))).unwrap();
    run(engine.commit()).unwrap();
    run(engine.put_document("b", with_vector("b"))).unwrap();

    let crashed = Arc::new(Mutex::new(None));
    let put = Arc::clone(&engine);
    test_hooks::set_after_lexical_commit(move || {
        // Applied, and not durable yet.
        let put = put.index_internal("a", with_vector("new"), false, None, None);
        futures::executor::block_on(put).unwrap();
    });
    let (left, at) = (Arc::clone(&crashed), storage.clone());
    test_hooks::set_after_vector_commit(move || *left.lock() = Some(at.crash()));
    run(engine.commit()).unwrap();

    let reopened = open(crashed.lock().take().unwrap());
    assert_eq!(titles(&reopened, "a"), ["new"]);
    assert_eq!(ids_with_a_vector(&reopened), ["a", "b"]);
}

/// Operation `n` on an id: every third one deletes it, the others put a
/// version that names `n`.
fn deletes(n: usize) -> bool {
    n % 3 == 2
}

/// Puts, deletes, batches and commits from several threads, and crashes
/// between them: whatever a crash leaves holds every write that had returned
/// `Ok` before it, or a later one of the same id, and one version of an id at
/// most, with its vector.
#[test]
fn a_crash_keeps_every_acknowledged_write() {
    const SINGLE: usize = 4;
    const BATCHES: usize = 2;
    const IDS: usize = 3;
    let storage = CrashStorage::new();
    let engine = &open(storage.clone());
    // The last operation on each id that began, and that was acknowledged.
    let (issued, acknowledged) = (
        &Mutex::new(HashMap::<String, usize>::new()),
        &Mutex::new(HashMap::<String, usize>::new()),
    );
    let stop = &AtomicBool::new(false);
    std::thread::scope(|s| {
        for thread in 0..SINGLE {
            s.spawn(move || {
                let rt = runtime();
                for n in 0.. {
                    for id in (0..IDS).map(|i| format!("s{thread}-{i}")) {
                        if stop.load(Ordering::SeqCst) {
                            return;
                        }
                        issued.lock().insert(id.clone(), n);
                        if deletes(n) {
                            rt.block_on(engine.delete_documents(&id)).unwrap();
                        } else {
                            rt.block_on(engine.put_document(&id, with_vector(&n.to_string())))
                                .unwrap();
                        }
                        acknowledged.lock().insert(id, n);
                    }
                }
            });
        }
        for thread in 0..BATCHES {
            s.spawn(move || {
                let rt = runtime();
                for n in (0..).filter(|&n| !deletes(n)) {
                    if stop.load(Ordering::SeqCst) {
                        return;
                    }
                    let ids: Vec<String> = (0..20).map(|i| format!("b{thread}-{i}")).collect();
                    issued.lock().extend(ids.iter().map(|id| (id.clone(), n)));
                    let batch = ids
                        .iter()
                        .map(|id| (id.clone(), with_vector(&n.to_string())));
                    rt.block_on(engine.put_documents(batch.collect())).unwrap();
                    acknowledged
                        .lock()
                        .extend(ids.into_iter().map(|id| (id, n)));
                }
            });
        }
        s.spawn(move || {
            while !stop.load(Ordering::SeqCst) {
                run(engine.commit()).unwrap();
                std::thread::sleep(Duration::from_millis(2));
            }
        });
        // Stops the others also when a check fails.
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        let _stop = Stop(stop);
        for crash in 0..30 {
            std::thread::sleep(Duration::from_millis(3));
            let acknowledged = acknowledged.lock().clone();
            let left = storage.crash();
            let issued = issued.lock().clone();
            let reopened = open(left);
            let with_a_vector = ids_with_a_vector(&reopened);
            for (id, n) in acknowledged {
                let vectors = with_a_vector.iter().filter(|&found| *found == id).count();
                let titles = titles(&reopened, &id);
                let last = issued[&id];
                match &titles[..] {
                    // A batch deletes nothing.
                    [] => assert!(
                        id.starts_with('s') && (n..=last).any(deletes),
                        "crash {crash}: {id} is gone after operation {n} of {last}"
                    ),
                    [title] => {
                        let found: usize = title.parse().unwrap();
                        assert!(
                            (n..=last).contains(&found) && !(deletes(n) && found == n),
                            "crash {crash}: {id} is at {found}, acknowledged {n} of {last}"
                        );
                    }
                    more => panic!("crash {crash}: {id} has {more:?}"),
                }
                assert_eq!(vectors, titles.len(), "crash {crash}: {id}'s vectors");
            }
        }
    });
}
