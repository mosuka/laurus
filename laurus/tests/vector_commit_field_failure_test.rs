//! Issue #1807: a commit that fails for one vector field does not make the
//! later commits fail.
//!
//! The multi-field vector writer commits every field, even after one
//! failed, so that one field's failure does not undo another field's
//! commit, and the store keeps a writer whose commit failed, as its
//! buffered changes may be the only copy. The field that committed had
//! sealed its segment, and a sealed writer refuses any later change. The
//! engine's next put reached it, and every later commit failed with
//! "already sealed" until the index was reopened.

use std::sync::{Arc, Mutex};

use laurus::lexical::TextOption;
use laurus::storage::memory::MemoryStorage;
use laurus::storage::{FileMetadata, LoadingMode, Storage, StorageInput, StorageOutput};
use laurus::vector::Vector;
use laurus::{
    Document, Engine, FieldOption, FlatOption, LaurusError, QueryVector, Result, Schema,
    SearchRequestBuilder, VectorSearchQuery,
};

/// The vector fields, in the order the multi-field writer commits them.
const FIELDS: [&str; 2] = ["a", "b"];

/// The dimension of the vector fields.
const DIM: usize = 4;

/// The vectors of the documents: `d0` is put with [`D0`] and never
/// replaced, `d1` is put with [`D1_OLD`] and then replaced by [`D1_NEW`],
/// and `d2` is put with [`D2`] after the failed commit. Each document has
/// the same vector in both fields, and the four vectors are orthogonal, so
/// a search by one of them matches only a document that holds it.
const D0: [f32; DIM] = [0.0, 0.0, 0.0, 1.0];
const D1_OLD: [f32; DIM] = [1.0, 0.0, 0.0, 0.0];
const D1_NEW: [f32; DIM] = [0.0, 1.0, 0.0, 0.0];
const D2: [f32; DIM] = [0.0, 0.0, 1.0, 0.0];

/// A [`MemoryStorage`] that, while armed with a field's name, fails the
/// creation of that field's segment files, or, armed for the registration,
/// of that field's manifest once the field has a segment file, and records
/// the names it failed. It takes no lock, so a test can reopen the index
/// over it after forgetting the engine: forgetting runs no drop-time commit.
#[derive(Debug)]
struct FieldFaultStorage {
    inner: Arc<dyn Storage>,
    failing_field: Mutex<Option<String>>,
    failing_registration: Mutex<Option<String>>,
    failed: Mutex<Vec<String>>,
}

impl FieldFaultStorage {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(MemoryStorage::new(Default::default())),
            failing_field: Mutex::new(None),
            failing_registration: Mutex::new(None),
            failed: Mutex::new(Vec::new()),
        })
    }

    /// Fail the creation of `field`'s segment files until disarmed.
    fn arm(&self, field: &str) {
        *self.failing_field.lock().unwrap() = Some(field.to_string());
    }

    /// Fail the saves of `field`'s manifest that follow a segment file of
    /// the field, the saves that register a segment, until disarmed.
    fn arm_registration(&self, field: &str) {
        *self.failing_registration.lock().unwrap() = Some(field.to_string());
    }

    fn disarm(&self) {
        *self.failing_field.lock().unwrap() = None;
        *self.failing_registration.lock().unwrap() = None;
    }

    /// Whether `field` has a segment file other than a staging one.
    fn has_segment_file(&self, field: &str) -> bool {
        let prefix = format!("vector/{field}/segment_");
        self.inner
            .list_files()
            .unwrap()
            .iter()
            .any(|name| name.starts_with(&prefix) && !name.ends_with(".tmp"))
    }

    /// The names whose creation failed so far.
    fn failed(&self) -> Vec<String> {
        self.failed.lock().unwrap().clone()
    }

    /// Fail the creation of `name` if it is a segment file of the field the
    /// storage is armed with, or a save of the manifest of the field armed
    /// for the registration once that field has a segment file.
    fn check(&self, name: &str) -> Result<()> {
        let failing = self.failing_field.lock().unwrap().clone();
        let registering = self.failing_registration.lock().unwrap().clone();
        let fails = failing.is_some_and(|field| {
            name.starts_with(&format!("vector/{field}/")) && name.contains("segment_")
        }) || registering.is_some_and(|field| {
            name == format!("vector/{field}/segments.json.tmp") && self.has_segment_file(&field)
        });
        if fails {
            self.failed.lock().unwrap().push(name.to_string());
            return Err(LaurusError::storage(format!("injected failure on {name}")));
        }
        Ok(())
    }
}

impl Storage for FieldFaultStorage {
    fn loading_mode(&self) -> LoadingMode {
        self.inner.loading_mode()
    }
    fn open_input(&self, name: &str) -> Result<Box<dyn StorageInput>> {
        self.inner.open_input(name)
    }
    fn create_output(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
        self.check(name)?;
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
        self.check(prefix)?;
        self.inner.create_temp_output(prefix)
    }
    fn sync(&self) -> Result<()> {
        self.inner.sync()
    }
    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

/// A schema with a text field, `title`, and a flat vector field of [`DIM`]
/// dimensions per name in [`FIELDS`].
fn schema() -> Schema {
    let mut schema = Schema::builder().add_field("title", FieldOption::Text(TextOption::default()));
    for field in FIELDS {
        schema = schema.add_field(
            field,
            FieldOption::Flat(FlatOption::default().dimension(DIM)),
        );
    }
    schema.build()
}

/// An engine over `storage` with [`schema`].
async fn engine(storage: &Arc<FieldFaultStorage>) -> Engine {
    let storage: Arc<dyn Storage> = storage.clone();
    Engine::new(storage, schema()).await.unwrap()
}

/// A document with `vector` in every field of [`FIELDS`].
fn doc(title: &str, vector: [f32; DIM]) -> Document {
    let mut doc = Document::builder().add_text("title", title);
    for field in FIELDS {
        doc = doc.add_vector(field, vector.to_vec());
    }
    doc.build()
}

/// The ids and scores a search of `field` by `vector` finds.
async fn hits(engine: &Engine, field: &str, vector: [f32; DIM]) -> Vec<(String, f32)> {
    let request = SearchRequestBuilder::new()
        .vector_query(VectorSearchQuery::Vectors(vec![QueryVector {
            vector: Vector::new(vector.to_vec()),
            weight: 1.0,
            fields: Some(vec![field.to_string()]),
        }]))
        .limit(10)
        .build();
    engine
        .search(request)
        .await
        .unwrap()
        .results
        .into_iter()
        .map(|hit| (hit.id, hit.score))
        .collect()
}

/// What is wrong in `engine`'s vector fields, given the documents it should
/// hold (each id with its latest vector) and the vectors that were replaced
/// (each id with one of its old vectors), in `context`.
///
/// In each field, the hits of every search are exactly the expected ids,
/// each once; a search by a document's latest vector finds it first; and a
/// search by an old vector finds its document with a lower score than its
/// latest vector does, so the old copy is not searchable.
async fn problems(
    engine: &Engine,
    latest: &[(&str, [f32; DIM])],
    replaced: &[(&str, [f32; DIM])],
    context: &str,
) -> Vec<String> {
    let mut expected: Vec<&str> = latest.iter().map(|(id, _)| *id).collect();
    expected.sort();
    let mut problems = Vec::new();
    for field in FIELDS {
        let mut exact_scores = Vec::new();
        for &(id, vector) in latest {
            let found = hits(engine, field, vector).await;
            let mut ids: Vec<&str> = found.iter().map(|(id, _)| id.as_str()).collect();
            ids.sort();
            if ids != expected {
                problems.push(format!(
                    "{context}: field {field}, search by {id}'s vector found {ids:?}, \
                     expected each of {expected:?} once"
                ));
            }
            match found.first() {
                Some((top, score)) if top == id => exact_scores.push((id, *score)),
                _ => problems.push(format!(
                    "{context}: field {field}, search by {id}'s vector did not find it first: {found:?}"
                )),
            }
        }
        for &(id, old) in replaced {
            let Some(&(_, exact)) = exact_scores.iter().find(|(latest_id, _)| *latest_id == id)
            else {
                continue;
            };
            let found = hits(engine, field, old).await;
            if let Some((_, score)) = found.iter().find(|(hit, _)| hit == id)
                && *score >= exact
            {
                problems.push(format!(
                    "{context}: field {field}, {id}'s old vector still matches it \
                     ({score} against {exact} for its latest): {found:?}"
                ));
            }
        }
    }
    problems
}

/// The commit fails for one field while the other commits; a put of a new
/// document and a replacement follow, and once the failure is gone, the
/// next commit succeeds and both fields hold the latest version of every
/// document, also after reopening. It used to fail with "already sealed"
/// at the field that had committed, and so did every later commit. `d0`,
/// put before the failed commit and never replaced, must reach the field
/// that failed through the retry: the next commit's checkpoint covers it,
/// so reopening would not replay it.
#[tokio::test(flavor = "multi_thread")]
async fn a_commit_failing_for_one_field_does_not_fail_the_next() {
    // Each order's problems, asserted once after both orders ran.
    let mut found = Vec::new();
    for failing in FIELDS {
        let committing = FIELDS.iter().find(|field| **field != failing).unwrap();
        let storage = FieldFaultStorage::new();
        let engine = engine(&storage).await;
        engine.put_document("d0", doc("zero", D0)).await.unwrap();
        engine.put_document("d1", doc("one", D1_OLD)).await.unwrap();

        storage.arm(failing);
        let err = engine
            .commit()
            .await
            .expect_err("the commit must fail for the failing field");
        storage.disarm();
        let failed = storage.failed();
        assert!(
            !failed.is_empty()
                && failed
                    .iter()
                    .all(|name| name.starts_with(&format!("vector/{failing}/"))),
            "the failure must hit field {failing}'s files only: {failed:?} ({err})"
        );
        let mut committed: Vec<String> = hits(&engine, committing, D1_OLD)
            .await
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        committed.sort();
        assert_eq!(
            committed,
            ["d0", "d1"],
            "field {committing} must have committed d0 and d1 despite field {failing}'s failure"
        );
        let uncommitted = hits(&engine, failing, D0).await;
        assert!(
            uncommitted.is_empty(),
            "field {failing} must not have committed anything: {uncommitted:?}"
        );

        engine.put_document("d2", doc("two", D2)).await.unwrap();
        engine.put_document("d1", doc("one", D1_NEW)).await.unwrap();
        if let Err(e) = engine.commit().await {
            found.push(format!(
                "failing {failing}: the commit after the failure failed: {e}"
            ));
            continue;
        }

        let latest = [("d0", D0), ("d1", D1_NEW), ("d2", D2)];
        let replaced = [("d1", D1_OLD)];
        found.extend(problems(&engine, &latest, &replaced, &format!("failing {failing}")).await);

        std::mem::forget(engine);
        let reopened = self::engine(&storage).await;
        found.extend(
            problems(
                &reopened,
                &latest,
                &replaced,
                &format!("failing {failing}, reopened"),
            )
            .await,
        );
    }
    assert!(found.is_empty(), "{found:#?}");
}

/// Reopening right after a commit that failed for one field keeps every
/// document in both fields. The field that committed registered its
/// segment and published its WAL checkpoint (Issue #1810), but the replay
/// starts at the failed field's lower checkpoint and puts the documents
/// into both fields again, and the newer copy wins. The commits after the
/// reopen succeed.
#[tokio::test(flavor = "multi_thread")]
async fn reopening_after_a_commit_failing_for_one_field_keeps_every_document() {
    // Each order's problems, asserted once after both orders ran.
    let mut found = Vec::new();
    for failing in FIELDS {
        let storage = FieldFaultStorage::new();
        let engine = engine(&storage).await;
        engine.put_document("d0", doc("zero", D0)).await.unwrap();
        engine.put_document("d1", doc("one", D1_OLD)).await.unwrap();
        storage.arm(failing);
        engine
            .commit()
            .await
            .expect_err("the commit must fail for the failing field");
        storage.disarm();
        assert!(!storage.failed().is_empty(), "the failure must fire");

        std::mem::forget(engine);
        let reopened = self::engine(&storage).await;
        found.extend(
            problems(
                &reopened,
                &[("d0", D0), ("d1", D1_OLD)],
                &[],
                &format!("failing {failing}, reopened"),
            )
            .await,
        );

        reopened.put_document("d2", doc("two", D2)).await.unwrap();
        reopened
            .put_document("d1", doc("one", D1_NEW))
            .await
            .unwrap();
        if let Err(e) = reopened.commit().await {
            found.push(format!(
                "failing {failing}: the commit after reopening failed: {e}"
            ));
            continue;
        }
        let latest = [("d0", D0), ("d1", D1_NEW), ("d2", D2)];
        let replaced = [("d1", D1_OLD)];
        found.extend(
            problems(
                &reopened,
                &latest,
                &replaced,
                &format!("failing {failing}, reopened and committed"),
            )
            .await,
        );

        std::mem::forget(reopened);
        let again = self::engine(&storage).await;
        found.extend(
            problems(
                &again,
                &latest,
                &replaced,
                &format!("failing {failing}, reopened twice"),
            )
            .await,
        );
    }
    assert!(found.is_empty(), "{found:#?}");
}

/// The WAL checkpoint that `field`'s manifest on `storage` carries, or 0
/// when the field has no manifest.
fn published_checkpoint(storage: &FieldFaultStorage, field: &str) -> u64 {
    let name = format!("vector/{field}/segments.json");
    if !storage.file_exists(&name) {
        return 0;
    }
    let mut bytes = Vec::new();
    std::io::Read::read_to_end(&mut storage.open_input(&name).unwrap(), &mut bytes).unwrap();
    let text = String::from_utf8_lossy(&bytes);
    let key = "\"last_wal_seq\":";
    let start = text.find(key).expect("the manifest records a checkpoint") + key.len();
    text[start..]
        .trim_start()
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .unwrap()
}

/// Issue #1810: each vector field publishes its WAL checkpoint in the save
/// that registers the segment its commit sealed. When the commit fails for
/// one field, the field that committed has published the checkpoint and
/// the field that failed has not, so the replay, which starts at the lowest
/// field checkpoint, still reaches the failed field. The next commit
/// publishes the same checkpoint for both.
#[tokio::test(flavor = "multi_thread")]
async fn a_commit_failing_for_one_field_publishes_the_checkpoint_of_the_field_that_committed_only()
{
    // Each order's problems, asserted once after both orders ran.
    let mut found = Vec::new();
    for failing in FIELDS {
        let committing = FIELDS.iter().find(|field| **field != failing).unwrap();
        let storage = FieldFaultStorage::new();
        let engine = engine(&storage).await;
        engine.put_document("d0", doc("zero", D0)).await.unwrap();
        engine.put_document("d1", doc("one", D1_OLD)).await.unwrap();

        storage.arm(failing);
        let failed = engine.commit().await;
        storage.disarm();
        if failed.is_ok() || storage.failed().is_empty() {
            found.push(format!(
                "failing {failing}: the commit must fail for field {failing}: {failed:?}"
            ));
            continue;
        }
        let after_failure = (
            published_checkpoint(&storage, committing),
            published_checkpoint(&storage, failing),
        );
        if after_failure.0 == 0 || after_failure.1 != 0 {
            found.push(format!(
                "failing {failing}: after the failed commit, fields ({committing}, {failing}) \
                 published {after_failure:?}; field {committing} must have published its \
                 checkpoint, and field {failing} none"
            ));
        }

        engine.put_document("d2", doc("two", D2)).await.unwrap();
        if let Err(e) = engine.commit().await {
            found.push(format!("failing {failing}: the next commit failed: {e}"));
            continue;
        }
        let after_next = (
            published_checkpoint(&storage, committing),
            published_checkpoint(&storage, failing),
        );
        if after_next.0 != after_next.1 || after_next.0 <= after_failure.0 {
            found.push(format!(
                "failing {failing}: after the next commit, fields ({committing}, {failing}) \
                 published {after_next:?}; both must hold the same checkpoint, above {}",
                after_failure.0
            ));
        }
    }
    assert!(found.is_empty(), "{found:#?}");
}

/// Issue #1816: a crash in a field's first commit, after the field's segment
/// file is written and before the save that registers it, leaves a field
/// that opens again, and the WAL replay puts the documents back into it. The
/// field saved a manifest before its first segment file, so the open sweeps
/// the unregistered file rather than refuse the field as one whose manifest
/// was lost.
#[tokio::test(flavor = "multi_thread")]
async fn a_crash_before_a_fields_first_segment_is_registered_reopens_with_every_document() {
    // Each field's problems, asserted once after both fields ran.
    let mut found = Vec::new();
    for failing in FIELDS {
        let storage = FieldFaultStorage::new();
        let engine = engine(&storage).await;
        engine.put_document("d0", doc("zero", D0)).await.unwrap();
        engine.put_document("d1", doc("one", D1_OLD)).await.unwrap();

        storage.arm_registration(failing);
        let failed = engine.commit().await;
        storage.disarm();
        let registration = format!("vector/{failing}/segments.json.tmp");
        if failed.is_ok() || !storage.failed().contains(&registration) {
            found.push(format!(
                "failing {failing}: the commit must fail on the registration: {failed:?}, {:?}",
                storage.failed()
            ));
            continue;
        }
        if !storage.has_segment_file(failing) {
            found.push(format!(
                "failing {failing}: the failed commit must leave the segment file"
            ));
            continue;
        }

        // The crash: the engine is gone without a drop-time commit.
        std::mem::forget(engine);
        let reopened_storage: Arc<dyn Storage> = storage.clone();
        match Engine::new(reopened_storage, schema()).await {
            Ok(reopened) => found.extend(
                problems(
                    &reopened,
                    &[("d0", D0), ("d1", D1_OLD)],
                    &[],
                    &format!("failing {failing}, reopened"),
                )
                .await,
            ),
            Err(e) => found.push(format!("failing {failing}: the reopen failed: {e}")),
        }
    }
    assert!(found.is_empty(), "{found:#?}");
}
