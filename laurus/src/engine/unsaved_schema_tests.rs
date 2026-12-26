//! A schema change that the schema-persist hook could not save is saved before
//! the next put, commit or schema change (Issue #2070): whatever was
//! acknowledged is found by its fields under the schema that was saved.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use parking_lot::Mutex;

use super::schema::{DynamicFieldPolicy, FieldChangeKind, FieldOption, Schema};
use super::{CommitPolicy, Engine, UpdateFieldOptions};
use crate::data::Document;
use crate::error::{LaurusError, Result};
use crate::lexical::core::field::{FloatOption, IntegerOption, TextOption};
use crate::storage::Storage;
use crate::store::log::crash_storage::{CrashStorage, doc, run, wait_until};
use crate::vector::core::field::FlatOption;

/// Which schemas cannot be saved.
type Refused = fn(&Schema) -> bool;

/// Where a schema-persist hook saves the schema, unless it is refused.
#[derive(Default)]
struct Saves {
    refused: Mutex<Option<Refused>>,
    last: Mutex<Option<Schema>>,
    calls: Mutex<usize>,
}

impl Saves {
    fn refuse(&self, refused: Refused) {
        *self.refused.lock() = Some(refused);
    }

    fn accept(&self) {
        *self.refused.lock() = None;
    }

    fn calls(&self) -> usize {
        *self.calls.lock()
    }

    fn last(&self) -> Schema {
        self.last.lock().clone().expect("no schema was saved")
    }

    fn save(&self, schema: &Schema) -> Result<()> {
        *self.calls.lock() += 1;
        if self.refused.lock().is_some_and(|refused| refused(schema)) {
            return Err(LaurusError::storage("disk full"));
        }
        *self.last.lock() = Some(schema.clone());
        Ok(())
    }
}

fn integer() -> FieldOption {
    FieldOption::Integer(IntegerOption::default())
}

/// `title`, a text, and `n`, an integer. Puts add other fields.
fn schema() -> Schema {
    Schema::builder()
        .add_text_field("title", TextOption::default())
        .add_field("n", integer())
        .dynamic_field_policy(DynamicFieldPolicy::Dynamic)
        .build()
}

async fn open(storage: Arc<dyn Storage>, schema: Schema, saves: &Arc<Saves>) -> Result<Engine> {
    let saves = Arc::clone(saves);
    Engine::builder(storage, schema)
        .persist_schema_with(Arc::new(move |schema| saves.save(schema)))
        .build()
        .await
}

/// An engine with a committed document, `first`, whose schema was not saved
/// yet since it was built.
async fn engine(storage: &Arc<CrashStorage>, saves: &Arc<Saves>) -> Engine {
    let engine = open(storage.clone(), schema(), saves).await.unwrap();
    let first = Document::builder()
        .add_text("title", "first")
        .add_integer("n", 1)
        .build();
    engine.put_document("first", first).await.unwrap();
    engine.commit().await.unwrap();
    engine
}

fn with_x(value: i64) -> Document {
    Document::builder().add_integer("x", value).build()
}

/// How many documents match `dsl`.
async fn hits(engine: &Engine, dsl: &str) -> usize {
    let request = crate::SearchRequestBuilder::new().query_dsl(dsl).build();
    engine.search(request).await.unwrap().results.len()
}

fn assert_refused<T>(result: Result<T>, what: &str) {
    match result {
        Err(LaurusError::Storage(message)) if message == "disk full" => {}
        Err(error) => panic!("{what}: {error:?}"),
        Ok(_) => panic!("{what} went on with the schema unsaved"),
    }
}

/// The next put saves the schema that could not be saved. Its document, which
/// uses the new field, is found by it under the saved schema: after a commit,
/// and after a crash before one. The put used to succeed with the schema
/// unsaved, and the field was gone.
#[test]
fn a_put_after_a_failed_save_is_found_by_its_field_when_opened_again() {
    for commit in [false, true] {
        run(async {
            let (storage, saves) = (CrashStorage::new(), Arc::<Saves>::default());
            let engine = engine(&storage, &saves).await;
            saves.refuse(|_| true);
            assert_refused(engine.put_document("a", with_x(7)).await, "put");
            saves.accept();
            engine.put_document("b", with_x(7)).await.unwrap();
            if commit {
                engine.commit().await.unwrap();
            }
            let left = storage.crash();

            let engine = open(left, saves.last(), &saves).await.unwrap();
            assert_eq!(hits(&engine, "x:[7 TO 7]").await, 1, "commit: {commit}");
            assert!(engine.get_documents("a").await.unwrap().is_empty());
        });
    }
}

/// While the schema cannot be saved, no put, batch, commit or `add_field`
/// goes on, whether it uses the field or not, and none writes anything.
/// Deletes and searches do.
#[test]
fn no_document_is_accepted_while_the_schema_cannot_be_saved() {
    run(async {
        let (storage, saves) = (CrashStorage::new(), Arc::<Saves>::default());
        let engine = engine(&storage, &saves).await;
        saves.refuse(|_| true);
        assert_refused(engine.add_field("x", integer()).await, "add_field");
        let seq = engine.log.last_seq();

        assert_refused(engine.put_document("a", with_x(7)).await, "put with x");
        assert_refused(engine.put_document("a", doc("a")).await, "put without x");
        assert_refused(engine.add_document("a", doc("a")).await, "add");
        let batch = vec![("a".to_string(), doc("a")), ("b".to_string(), doc("b"))];
        match engine.put_documents(batch).await {
            Err(LaurusError::BatchIngest {
                failed_index: 0,
                applied: 0,
                source,
                ..
            }) => assert_refused::<()>(Err(*source), "batch"),
            result => panic!("{result:?}"),
        }
        // What `add_field` says once more, not that the field exists.
        assert_refused(engine.add_field("x", integer()).await, "add_field again");
        assert_refused(engine.add_field("y", integer()).await, "add_field y");
        assert_refused(engine.commit().await, "commit");
        assert_eq!(engine.log.last_seq(), seq);
        let fields = engine.schema().fields;
        assert!(fields.contains_key("x") && !fields.contains_key("y"));
        assert!(engine.write_stop_reason().is_none());

        let calls = saves.calls();
        assert_eq!(hits(&engine, "title:first").await, 1);
        engine.delete_documents("first").await.unwrap();
        assert_eq!(saves.calls(), calls);
        assert_refused(engine.commit().await, "commit of the delete");

        saves.accept();
        engine.commit().await.unwrap();
        assert_eq!(hits(&engine, "title:first").await, 0);
    });
}

/// A commit saves the schema too, also with nothing to commit, and only once.
#[test]
fn a_commit_alone_saves_the_schema() {
    run(async {
        let (storage, saves) = (CrashStorage::new(), Arc::<Saves>::default());
        let engine = engine(&storage, &saves).await;
        saves.refuse(|_| true);
        assert_refused(engine.add_field("x", integer()).await, "add_field");
        saves.accept();
        let calls = saves.calls();
        for _ in 0..2 {
            engine.commit().await.unwrap();
            assert!(saves.last().fields.contains_key("x"));
        }
        engine.put_document("a", with_x(7)).await.unwrap();
        assert_eq!(saves.calls(), calls + 1);
    });
}

/// A schema change that is sent again saves the schema. An `add_field` or a
/// `delete_field` then finds the field there, or gone.
#[test]
fn a_schema_change_sent_again_saves_the_schema() {
    run(async {
        let (storage, saves) = (CrashStorage::new(), Arc::<Saves>::default());
        let engine = engine(&storage, &saves).await;
        saves.refuse(|_| true);
        assert_refused(engine.add_field("x", integer()).await, "add_field");
        saves.accept();
        let error = engine.add_field("x", integer()).await.unwrap_err();
        assert!(error.to_string().contains("already exists"), "{error}");
        assert!(saves.last().fields.contains_key("x"));

        saves.refuse(|_| true);
        assert_refused(engine.delete_field("x").await, "delete_field");
        assert_refused(engine.delete_field("x").await, "delete_field again");
        saves.accept();
        let error = engine.delete_field("x").await.unwrap_err();
        assert!(error.to_string().contains("does not exist"), "{error}");
        assert!(!saves.last().fields.contains_key("x"));

        let not_stored = || FieldOption::Integer(IntegerOption::default().stored(false));
        let as_is = UpdateFieldOptions::default();
        saves.refuse(|_| true);
        for _ in 0..2 {
            let updated = engine.update_field("n", not_stored(), as_is).await;
            assert_refused(updated, "update_field");
        }
        saves.accept();
        engine.update_field("n", not_stored(), as_is).await.unwrap();
        let saved = saves.last();
        assert!(matches!(&saved.fields["n"], FieldOption::Integer(n) if !n.stored));
    });
}

/// A field that the hook does not accept can be deleted, and writes go on.
#[test]
fn a_field_the_hook_does_not_accept_can_be_deleted() {
    run(async {
        let (storage, saves) = (CrashStorage::new(), Arc::<Saves>::default());
        let engine = engine(&storage, &saves).await;
        saves.refuse(|schema| schema.fields.contains_key("x"));
        assert_refused(engine.put_document("a", with_x(7)).await, "put");
        assert_refused(engine.commit().await, "commit");
        engine.delete_field("x").await.unwrap();
        engine.put_document("a", doc("next")).await.unwrap();
        engine.commit().await.unwrap();
    });
}

/// A schema change that gets the lock before a put refuses the put if it
/// cannot be saved, also one that waited for the lock already.
#[test]
fn a_put_that_waited_for_the_change_is_refused() {
    run(async {
        let (storage, saves) = (CrashStorage::new(), Arc::<Saves>::default());
        let engine = engine(&storage, &saves).await;
        saves.refuse(|_| true);
        let held = engine.schema_change_lock.read().await;
        let mut change = Box::pin(engine.add_field("x", integer()));
        assert!(futures::poll!(change.as_mut()).is_pending());
        let mut put = Box::pin(engine.put_document("a", doc("next")));
        assert!(futures::poll!(put.as_mut()).is_pending());
        drop(held);
        assert_refused(change.await, "add_field");
        assert_refused(put.await, "put");
    });
}

/// A hook that panics has not saved the schema either.
#[test]
fn a_put_after_a_panic_of_the_hook_saves_the_schema() {
    use futures::FutureExt;
    run(async {
        let (storage, saves) = (CrashStorage::new(), Arc::<Saves>::default());
        let engine = engine(&storage, &saves).await;
        saves.refuse(|_| panic!("the hook"));
        let add = std::panic::AssertUnwindSafe(engine.add_field("x", integer()));
        assert!(add.catch_unwind().await.is_err());
        saves.refuse(|_| true);
        assert_refused(engine.put_document("a", with_x(7)).await, "put");
        saves.accept();
        engine.put_document("a", with_x(7)).await.unwrap();
        assert!(saves.last().fields.contains_key("x"));
    });
}

/// The engine's own commits go on, and do not call the hook: a put that was
/// applied does not fail as a schema change after it could not be saved.
#[test]
fn the_commits_of_the_commit_policy_go_on() {
    for policy in [
        CommitPolicy::EveryDocs(2),
        CommitPolicy::Interval(Duration::from_millis(5)),
    ] {
        run(async {
            let saves = Arc::<Saves>::default();
            let hook = {
                let saves = Arc::clone(&saves);
                move |schema: &Schema| saves.save(schema)
            };
            let engine = Engine::builder(CrashStorage::new(), schema())
                .persist_schema_with(Arc::new(hook))
                .commit_policy(policy)
                .build()
                .await
                .unwrap();
            engine.put_document("first", doc("first")).await.unwrap();
            saves.refuse(|_| true);
            assert_refused(engine.add_field("x", integer()).await, "add_field");
            let calls = saves.calls();
            engine.delete_documents("first").await.unwrap();
            if policy == CommitPolicy::EveryDocs(2) {
                // As the put does that reached the threshold, if the change
                // got in once it had released its locks.
                engine.docs_since_commit.store(2, Ordering::Release);
                engine.maybe_auto_commit().await.unwrap();
            }
            wait_until("the delete is committed", || {
                engine.stats().unwrap().document_count == 0
                    && engine.docs_since_commit.load(Ordering::Acquire) == 0
            });
            assert_eq!(saves.calls(), calls);
        });
    }
}

/// Once writes stopped, that is what a commit and a put report, and the hook
/// is not called.
#[test]
fn stopped_writes_are_reported_first() {
    run(async {
        let (storage, saves) = (CrashStorage::new(), Arc::<Saves>::default());
        let engine = engine(&storage, &saves).await;
        saves.refuse(|_| true);
        assert_refused(engine.add_field("x", integer()).await, "add_field");
        engine.write_stop.record(LaurusError::storage("a write"));
        let calls = saves.calls();
        for result in [
            engine.commit().await,
            engine.put_document("a", doc("next")).await,
        ] {
            assert!(
                matches!(result, Err(LaurusError::WritesStopped(_))),
                "{result:?}"
            );
        }
        assert_eq!(saves.calls(), calls);
    });
}

/// Every kind of schema change is saved by the put after it, which is refused
/// until then. The index opens under the saved schema, with all documents.
#[test]
fn every_schema_change_is_saved_by_the_next_put() {
    let not_stored = || FieldOption::Integer(IntegerOption::default().stored(false));
    let float = || FieldOption::Float(FloatOption::default());
    let vector = || FieldOption::Flat(FlatOption::default().dimension(2));
    let changes: [(&str, Option<FieldOption>, Refused); 4] = [
        ("delete_field", None, |schema| {
            !schema.fields.contains_key("n")
        }),
        (
            "metadata",
            Some(not_stored()),
            |schema| matches!(&schema.fields["n"], FieldOption::Integer(option) if !option.stored),
        ),
        ("a rebuild", Some(float()), |schema| {
            matches!(schema.fields["n"], FieldOption::Float(_))
        }),
        // Refused once changed, not when it is recorded in advance.
        ("a vector field", Some(vector()), |schema| {
            schema.fields["n"].is_vector()
        }),
    ];
    for (what, option, refused) in changes {
        run(async {
            let (storage, saves) = (CrashStorage::new(), Arc::<Saves>::default());
            let engine = engine(&storage, &saves).await;
            saves.refuse(refused);
            let rebuild = UpdateFieldOptions {
                reindex: true,
                dry_run: false,
            };
            match option {
                None => assert_refused(engine.delete_field("n").await, what),
                Some(option) => {
                    assert_refused(engine.update_field("n", option, rebuild).await, what)
                }
            }
            assert_refused(engine.put_document("a", doc("next")).await, what);
            saves.accept();
            engine.put_document("a", doc("next")).await.unwrap();
            let saved = saves.last();
            assert_eq!(format!("{saved:?}"), format!("{:?}", engine.schema()));
            assert!(refused(&saved), "{what}: {saved:?}");
            let left = storage.crash();

            let engine = open(left, saved, &saves).await.unwrap();
            assert_eq!(hits(&engine, "title:first").await, 1, "{what}");
            assert_eq!(hits(&engine, "title:next").await, 1, "{what}");
        });
    }
}

/// Of two puts that wait to add the same field, the first fails as the schema
/// cannot be saved, and the second saves it. The second used to succeed with
/// the schema unsaved.
#[test]
fn a_put_behind_the_one_whose_save_failed_saves_the_schema() {
    run(async {
        let (storage, saves) = (CrashStorage::new(), Arc::<Saves>::default());
        let engine = engine(&storage, &saves).await;
        saves.refuse(|_| true);
        let held = engine.schema_change_lock.read().await;
        let mut first = Box::pin(engine.put_document("a", with_x(7)));
        assert!(futures::poll!(first.as_mut()).is_pending());
        let mut second = Box::pin(engine.put_document("b", with_x(7)));
        assert!(futures::poll!(second.as_mut()).is_pending());
        drop(held);
        assert_refused(first.await, "the first put");
        saves.accept();
        assert!(saves.last.lock().is_none());
        second.await.unwrap();
        assert!(saves.last().fields.contains_key("x"));
    });
}

/// A field that leaves `pending_reindex` does not have to be saved: under the
/// schema saved before, it is only checked again. So a failure refuses no
/// write.
#[test]
fn a_failed_save_of_pending_reindex_refuses_no_write() {
    run(async {
        let (storage, saves) = (CrashStorage::new(), Arc::<Saves>::default());
        let engine = engine(&storage, &saves).await;
        let rebuild = UpdateFieldOptions {
            reindex: true,
            dry_run: false,
        };
        let vector = FieldOption::Flat(FlatOption::default().dimension(2));
        let updated = engine.update_field("n", vector, rebuild).await.unwrap();
        assert_eq!(updated.classification, FieldChangeKind::Destructive);
        assert!(saves.last().pending_reindex.contains("n"));
        engine.delete_documents("first").await.unwrap();

        saves.refuse(|_| true);
        let calls = saves.calls();
        engine.commit().await.unwrap();
        assert!(engine.schema().pending_reindex.is_empty());
        assert_eq!(saves.calls(), calls + 1, "the save failed");
        engine.put_document("a", doc("next")).await.unwrap();
        engine.commit().await.unwrap();
        assert_eq!(saves.calls(), calls + 1);
        assert_eq!(hits(&engine, "title:next").await, 1);
    });
}
