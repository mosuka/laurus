//! A sync of the WAL runs without the lock appends take, one sync serves
//! every write that waits for it, and no write is acknowledged before a sync
//! that covers it has succeeded (Issue #2062).

use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::Duration;

use super::crash_storage::{CrashStorage, WAL, doc, memory, run, wait_until};
use super::{DocumentLog, WalSyncPolicy};
use crate::error::Result;
use crate::storage::Storage;

fn log_on(storage: &Arc<CrashStorage>) -> DocumentLog {
    let wal: Arc<dyn Storage> = storage.clone();
    DocumentLog::new(wal, WAL, memory()).unwrap()
}

/// How many records a crash now leaves in the WAL.
fn survivors(storage: &CrashStorage) -> usize {
    let log = DocumentLog::new(storage.crash(), WAL, memory()).unwrap();
    log.read_all().unwrap().len()
}

/// Records appended since the last sync began.
fn waiting(log: &DocumentLog) -> usize {
    log.wal_writer
        .lock()
        .as_ref()
        .map_or(0, |state| state.unsynced_records)
}

/// While a sync runs, others append, and a record appended meanwhile is not
/// taken for durable when that sync ends: its write waits for the next one.
#[test]
fn others_append_during_a_sync_and_wait_for_the_next() {
    let storage = CrashStorage::new();
    let log = &log_on(&storage);
    std::thread::scope(|s| {
        let _held = storage.hold();
        let first = s.spawn(|| log.append("a", &doc("a")).unwrap());
        wait_until("the first sync begins", || storage.begun() == 1);

        // On a thread of its own, as it would wait for the sync if that held
        // the lock appends take.
        let second = s.spawn(|| log.append("b", &doc("b")).unwrap());
        wait_until("`b` is appended", || waiting(log) == 1);
        assert_eq!(survivors(&storage), 0, "nothing is synced yet");

        storage.allow(1);
        first.join().unwrap();
        assert_eq!(survivors(&storage), 1, "the first sync covers only `a`");
        wait_until("the second sync begins", || storage.begun() == 2);
        assert!(!second.is_finished(), "`b` is not durable yet");

        storage.allow_all();
        second.join().unwrap();
        assert_eq!(survivors(&storage), 2);
        assert_eq!(storage.begun(), 2);
    });
}

/// One sync serves every write that waited for the one before it.
#[test]
fn writes_that_wait_share_one_sync() {
    let storage = CrashStorage::new();
    let log = &log_on(&storage);
    std::thread::scope(|s| {
        let _held = storage.hold();
        s.spawn(|| log.append("first", &doc("a")).unwrap());
        wait_until("the first sync begins", || storage.begun() == 1);
        for i in 0..8 {
            s.spawn(move || {
                if i % 2 == 0 {
                    log.append(&format!("w{i}"), &doc("a")).unwrap();
                } else {
                    log.append_delete(&[i], &format!("w{i}")).unwrap();
                }
            });
        }
        wait_until("all are appended", || waiting(log) == 8);
        storage.allow(1);
        wait_until("the second sync begins", || storage.begun() == 2);
        // Those the second sync covers do not sync this one, for which no
        // write waits.
        log.record_put("last", &doc("a"), &[]).unwrap();
        storage.allow_all();
    });
    assert_eq!(storage.begun(), 2);
    assert_eq!(survivors(&storage), 9);
    log.flush_wal().unwrap();
    assert_eq!((storage.begun(), survivors(&storage)), (3, 10));
    log.flush_wal().unwrap();
    assert_eq!(storage.begun(), 3, "nothing is left to sync");
}

fn refused(result: Result<()>) {
    let error = result.unwrap_err().to_string();
    assert!(error.contains("injected sync failure"), "{error}");
}

/// A sync that fails fails every write it was to cover. Nothing is taken for
/// durable, or appended, after it, although a sync would succeed again: the
/// file may have lost what the failed one was to write. The log can be opened
/// again, with what was durable.
#[test]
fn a_failed_sync_fails_all_it_covers_and_every_later_write() {
    let storage = CrashStorage::new();
    let log = &log_on(&storage);
    log.append("durable", &doc("a")).unwrap();
    let durable = log.last_seq();
    std::thread::scope(|s| {
        let _held = storage.hold();
        let first = s.spawn(|| log.append("first", &doc("a")).map(|_| ()));
        wait_until("a sync begins", || storage.begun() == 2);
        let others: Vec<_> = (0..4)
            .map(|i| s.spawn(move || log.append(&format!("w{i}"), &doc("a")).map(|_| ())))
            .collect();
        wait_until("all are appended", || waiting(log) == 4);
        // The first one succeeds, and the one for the other four fails.
        storage.allow(1);
        first.join().unwrap().unwrap();
        wait_until("the next sync begins", || storage.begun() == 3);
        storage.fail_syncs(true);
        storage.allow_all();
        for other in others {
            refused(other.join().unwrap());
        }
    });
    storage.fail_syncs(false);

    refused(log.append("later", &doc("a")).map(|_| ()));
    refused(log.append_delete(&[1], "durable").map(|_| ()));
    refused(log.flush_wal());
    refused(log.truncate_retaining_after(durable));
    log.ensure_durable(durable).unwrap();
    assert_eq!(storage.begun(), 3, "no sync runs after the failed one");
    assert_eq!(survivors(&storage), 2);

    let reopened = DocumentLog::new(storage.crash(), WAL, memory()).unwrap();
    assert_eq!(reopened.read_all().unwrap().len(), 2);
    reopened.append("later", &doc("a")).unwrap();
}

/// A sync in place that fails closes the log as well, and so does one that
/// panics. Under a policy that defers the syncs, the append itself is
/// refused, whose caller would take the write for done.
#[test]
fn every_way_a_sync_fails_closes_the_log() {
    let group = WalSyncPolicy::group_with_defaults();
    for policy in [WalSyncPolicy::PerRecord, group] {
        for case in ["apart", "in place", "a panic"] {
            let storage = CrashStorage::new();
            if case == "in place" {
                storage.sync_in_place();
            }
            let wal: Arc<dyn Storage> = storage.clone();
            let log = DocumentLog::with_sync_policy(wal, WAL, memory(), policy).unwrap();
            log.record_put("a", &doc("a"), &[]).unwrap();
            storage.fail_syncs(true);
            storage.panic_in_syncs(case == "a panic");
            let flush = std::panic::catch_unwind(AssertUnwindSafe(|| log.flush_wal()));
            assert_eq!(flush.is_err(), case == "a panic", "{case}");
            assert!(!matches!(flush, Ok(Ok(()))), "{case}");
            storage.fail_syncs(false);
            storage.panic_in_syncs(false);

            assert!(log.flush_wal().is_err(), "{policy:?}, {case}");
            assert!(
                log.record_put("b", &doc("b"), &[]).is_err(),
                "{policy:?}, {case}"
            );
            assert_eq!(survivors(&storage), 0);
        }
    }
}

/// A truncation waits for the sync that is running, which has a handle on the
/// file, and keeps the records appended meanwhile. Others append while it
/// waits, and their writes find their records durable after it.
#[test]
fn a_truncation_waits_for_the_running_sync() {
    let storage = CrashStorage::new();
    let log = &log_on(&storage);
    log.append("covered", &doc("a")).unwrap();
    let covered = log.last_seq();
    std::thread::scope(|s| {
        let _held = storage.hold();
        let first = s.spawn(|| log.append("first", &doc("a")).unwrap());
        wait_until("a sync begins", || storage.begun() == 2);
        let truncation = s.spawn(|| log.truncate_retaining_after(covered).unwrap());
        // Long enough for a truncation that does not wait.
        std::thread::sleep(Duration::from_millis(50));
        assert!(!truncation.is_finished(), "the sync has not finished");
        let (_, second) = log.record_put("second", &doc("a"), &[]).unwrap();

        storage.allow_all();
        first.join().unwrap();
        truncation.join().unwrap();
        log.ensure_durable(second).unwrap();
        assert_eq!(survivors(&storage), 2, "`first` and `second` are kept");
    });
    log.append("third", &doc("a")).unwrap();
    assert_eq!(survivors(&storage), 3);
}

/// `WalSyncPolicy::Group`: a write returns before its record is durable, and
/// the one that reaches a threshold after a sync that covers it and all
/// before it. The thresholds count from the last sync on.
#[test]
fn a_group_syncs_at_its_thresholds() {
    let storage = CrashStorage::new();
    let wal: Arc<dyn Storage> = storage.clone();
    let policy = WalSyncPolicy::Group {
        max_records: 3,
        max_bytes: usize::MAX,
        max_interval: None,
    };
    let log = DocumentLog::with_sync_policy(wal, WAL, memory(), policy).unwrap();
    let durable: Vec<usize> = (0..7)
        .map(|i| {
            log.append(&format!("d{i}"), &doc("a")).unwrap();
            survivors(&storage)
        })
        .collect();
    assert_eq!(durable, [0, 0, 3, 3, 3, 6, 6]);
    log.flush_wal().unwrap();
    assert_eq!(survivors(&storage), 7);
}

/// Writes that wait while a truncation holds the syncs back go on once it has
/// finished.
#[test]
fn a_write_that_waits_for_a_truncation_goes_on_after_it() {
    let storage = CrashStorage::new();
    let log = &log_on(&storage);
    let (_, seq) = log.record_put("a", &doc("a"), &[]).unwrap();
    std::thread::scope(|s| {
        let syncs = log.lock_syncs();
        let waiting = s.spawn(move || {
            run(async {
                tokio::time::timeout(Duration::from_secs(10), log.wait_durable(seq)).await
            })
        });
        std::thread::sleep(Duration::from_millis(20));
        assert!(!waiting.is_finished());
        drop(syncs);
        waiting.join().unwrap().expect("must be woken").unwrap();
    });
    assert_eq!(survivors(&storage), 1);
}
