//! Full buffers are written as segments, up to two at a time, while the writer
//! goes on (Issues #2057 and #2067): their documents are found, deleted and
//! replaced meanwhile, a write that fails loses none of them, and no write
//! outlives its writer.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::error::{LaurusError, Result};
use crate::lexical::core::analyzed::AnalyzedDocument;
use crate::lexical::core::document::Document;
use crate::lexical::core::field::{FieldOption, TextOption};
use crate::lexical::index::LexicalIndex;
use crate::lexical::index::config::InvertedIndexConfig;
use crate::lexical::index::inverted::InvertedIndex;
use crate::lexical::index::inverted::segment_manifest;
use crate::lexical::index::inverted::writer::{InvertedIndexWriter, InvertedIndexWriterConfig};
use crate::lexical::writer::LexicalIndexWriter;
use crate::storage::memory::MemoryStorage;
use crate::storage::{FileMetadata, LoadingMode, Storage, StorageInput, StorageOutput};

/// What the storage does when a segment is created.
#[derive(Debug, Clone, Copy)]
enum Act {
    /// Wait for [`Scripted::release`].
    Hold,
    Fail,
    Panic,
}

/// A storage in memory that follows a script, one act for each segment
/// created. Without an act left, it creates the segment.
#[derive(Debug, Default)]
struct Scripted {
    inner: MemoryStorage,
    script: Mutex<VecDeque<Act>>,
    /// Whether segments are written as loose files, whose creation the script
    /// then acts on part way.
    loose: bool,
    held: AtomicUsize,
    released: AtomicBool,
}

impl Scripted {
    fn new(script: &[Act]) -> Arc<Self> {
        Arc::new(Scripted {
            script: Mutex::new(script.iter().copied().collect()),
            ..Default::default()
        })
    }

    fn wait_for_a_write(&self) {
        self.wait_for_writes(1);
    }

    /// Wait until this many writes are held.
    fn wait_for_writes(&self, writes: usize) {
        wait_until("writes", || self.held.load(Ordering::SeqCst) == writes);
    }

    fn release(&self) {
        self.released.store(true, Ordering::SeqCst);
    }

    /// [`Self::release`] in a while, from another thread. An operation that
    /// waits for the write returns only after that.
    fn release_later(self: &Arc<Self>) {
        let storage = self.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            storage.release();
        });
    }

    fn is_released(&self) -> bool {
        self.released.load(Ordering::SeqCst)
    }

    /// The files of segments, in order.
    fn segment_files(&self) -> Vec<String> {
        let mut files = self.inner.list_files().unwrap();
        files.retain(|name| name.starts_with("segment_"));
        files.sort();
        files
    }
}

impl Storage for Scripted {
    fn loading_mode(&self) -> LoadingMode {
        self.inner.loading_mode()
    }
    fn open_input(&self, name: &str) -> Result<Box<dyn StorageInput>> {
        self.inner.open_input(name)
    }
    fn create_output(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
        let act_on = if self.loose { ".ids" } else { ".cfs" };
        if name.starts_with("segment_") && name.ends_with(act_on) {
            let act = self.script.lock().pop_front();
            match act {
                Some(Act::Hold) => {
                    self.held.fetch_add(1, Ordering::SeqCst);
                    wait_until("a release", || self.is_released());
                }
                Some(Act::Fail) => return Err(LaurusError::storage("injected failure")),
                Some(Act::Panic) => panic!("injected panic"),
                None => {}
            }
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
        self.inner.create_temp_output(prefix)
    }
    fn sync(&self) -> Result<()> {
        self.inner.sync()
    }
    fn close(&mut self) -> Result<()> {
        self.inner.close()
    }
}

fn wait_until(what: &str, done: impl Fn() -> bool) {
    let started = Instant::now();
    while !done() {
        assert!(started.elapsed().as_secs() < 30, "no {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// An index on `storage` whose writer flushes after every second document.
fn index_on(storage: &Arc<Scripted>) -> InvertedIndex {
    let config = InvertedIndexConfig {
        max_buffered_docs: 2,
        ..Default::default()
    };
    InvertedIndex::create(storage.clone(), config).unwrap()
}

/// A document of the word `word` and one that all have.
fn doc(word: &str) -> Document {
    Document::builder()
        .add_text("body", format!("{word} common"))
        .build()
}

fn ids(writer: &dyn LexicalIndexWriter, word: &str) -> Vec<u64> {
    let found = writer.find_doc_ids_by_term("body", word).unwrap();
    let mut ids = found.unwrap_or_default();
    ids.sort_unstable();
    ids
}

/// The live documents of the committed index that hold `word`.
fn committed(index: &InvertedIndex, word: &str) -> Vec<u64> {
    let reader = index.reader().unwrap();
    let mut ids = Vec::new();
    if let Some(mut postings) = reader.postings("body", word).unwrap() {
        while postings.next().unwrap() {
            ids.push(postings.doc_id());
        }
    }
    ids.sort_unstable();
    ids
}

/// Puts go on while a segment is written. Its documents are found, deleted
/// and replaced as before, while the segment is written, once it is, and
/// after the commit.
#[test]
fn the_documents_of_a_segment_being_written_are_there() {
    let storage = Scripted::new(&[Act::Hold]);
    let index = index_on(&storage);
    let mut writer = index.writer().unwrap();
    writer.upsert_document(1, doc("one")).unwrap();
    writer.upsert_document(2, doc("two")).unwrap();
    storage.wait_for_a_write();
    assert_eq!(ids(&*writer, "common"), [1, 2]);

    // What the engine does to replace the second document.
    writer.upsert_document(3, doc("three")).unwrap();
    writer.delete_document(2).unwrap();
    assert!(ids(&*writer, "two").is_empty());
    writer.delete_document(1).unwrap();
    assert_eq!(ids(&*writer, "common"), [3]);
    assert_eq!(writer.pending_docs(), 3, "as for a flushed segment");
    assert!(storage.segment_files().is_empty(), "still being written");

    storage.release();
    wait_until("segment", || !storage.segment_files().is_empty());
    assert_eq!(ids(&*writer, "common"), [3]);
    writer.upsert_document(4, doc("two")).unwrap();
    assert_eq!(ids(&*writer, "two"), [4]);
    writer.commit().unwrap();
    assert_eq!(committed(&index, "common"), [3, 4]);
    assert_eq!(committed(&index, "two"), [4]);
    let stats = index.stats().unwrap();
    assert_eq!((stats.doc_count, stats.deleted_count), (4, 2));
}

/// Puts go on while two segments are written, whose documents are found,
/// deleted and replaced like those of one.
#[test]
fn the_documents_of_two_segments_being_written_are_there() {
    let storage = Scripted::new(&[Act::Hold, Act::Hold]);
    let index = index_on(&storage);
    let mut writer = index.writer().unwrap();
    for (id, word) in (1..).zip(["one", "two", "three", "four", "five"]) {
        writer.upsert_document(id, doc(word)).unwrap();
    }
    storage.wait_for_writes(2);
    assert_eq!(ids(&*writer, "common"), [1, 2, 3, 4, 5]);
    assert_eq!(writer.pending_docs(), 5);
    writer.delete_document(1).unwrap();
    writer.delete_document(4).unwrap();
    assert_eq!(ids(&*writer, "common"), [2, 3, 5]);
    assert!(ids(&*writer, "one").is_empty());
    assert_eq!(ids(&*writer, "three"), [3]);
    assert!(ids(&*writer, "four").is_empty());
    assert!(storage.segment_files().is_empty(), "still being written");

    storage.release();
    writer.commit().unwrap();
    assert_eq!(committed(&index, "common"), [2, 3, 5]);
    let stats = index.stats().unwrap();
    assert_eq!((stats.doc_count, stats.deleted_count), (5, 2));
}

/// A commit publishes the segments being written once they are written. A
/// flush waits for a write only while two are going on.
#[test]
fn a_commit_and_the_third_flush_wait_for_a_write() {
    for (docs, by_commit) in [(3, true), (5, true), (5, false)] {
        let context = format!("docs: {docs}, by_commit: {by_commit}");
        let storage = Scripted::new(&[Act::Hold, Act::Hold]);
        let index = index_on(&storage);
        let mut writer = index.writer().unwrap();
        for id in 1..=docs {
            writer.upsert_document(id, doc("x")).unwrap();
        }
        storage.wait_for_writes(docs as usize / 2);
        assert!(!storage.is_released(), "{context}");
        storage.release_later();
        if by_commit {
            writer.commit().unwrap();
        } else {
            writer.upsert_document(6, doc("x")).unwrap();
        }
        assert!(storage.is_released(), "{context}");
        writer.commit().unwrap();
        let expected: Vec<u64> = (1..=if by_commit { docs } else { 6 }).collect();
        assert_eq!(committed(&index, "common"), expected, "{context}");
    }
}

/// The segments are published in the order of their documents, also where a
/// later one is written before an earlier one.
#[test]
fn segments_written_out_of_order_are_published_in_order() {
    let storage = Scripted::new(&[Act::Hold]);
    let index = index_on(&storage);
    let mut writer = index.writer().unwrap();
    for id in 1..=2 {
        writer.upsert_document(id, doc("x")).unwrap();
    }
    storage.wait_for_a_write();
    for id in 3..=5 {
        writer.upsert_document(id, doc("x")).unwrap();
    }
    wait_until("later segment", || storage.segment_files().len() == 1);
    assert_eq!(ids(&*writer, "common"), [1, 2, 3, 4, 5]);
    storage.release();
    writer.commit().unwrap();
    let manifest = segment_manifest::load(&*storage).unwrap().unwrap();
    let firsts: Vec<u64> = manifest.segments.iter().map(|s| s.min_doc_id).collect();
    assert_eq!(firsts, [1, 3, 5]);
    assert_eq!(committed(&index, "common"), [1, 2, 3, 4, 5]);
}

/// A write that fails once, or panics, is made again, and nobody notices,
/// even where it left some of the segment's files.
#[test]
fn a_write_that_fails_once_is_made_again() {
    for (act, loose) in [
        (Act::Fail, false),
        (Act::Panic, false),
        (Act::Fail, true),
        (Act::Panic, true),
    ] {
        let storage = Arc::new(Scripted {
            script: Mutex::new([act].into()),
            loose,
            ..Default::default()
        });
        let config = InvertedIndexConfig {
            max_buffered_docs: 2,
            use_compound: !loose,
            ..Default::default()
        };
        let index = InvertedIndex::create(storage.clone(), config).unwrap();
        let mut writer = index.writer().unwrap();
        for id in 1..=5 {
            writer.upsert_document(id, doc("x")).unwrap();
        }
        writer.commit().unwrap();
        assert!(storage.script.lock().is_empty(), "{act:?}");
        assert_eq!(committed(&index, "common"), [1, 2, 3, 4, 5], "{act:?}");
        if !loose {
            assert_eq!(storage.segment_files().len(), 3);
        }
    }
}

/// While writes keep failing, the flush and the commit that wait for one
/// return the error and publish nothing. The documents stay, are found, and
/// can be deleted, until a write succeeds.
#[test]
fn a_write_that_keeps_failing_loses_no_document() {
    let storage = Scripted::new(&[Act::Fail; 5]);
    let index = index_on(&storage);
    let mut writer = index.writer().unwrap();
    for id in 1..=5 {
        writer.upsert_document(id, doc("x")).unwrap();
    }
    wait_until("two failures", || storage.script.lock().len() == 3);
    // The sixth document fills the third buffer, and is in it.
    let mut failed = vec![writer.upsert_document(6, doc("x"))];
    failed.push(writer.flush_if_full());
    failed.push(writer.commit());
    for result in failed {
        let error = result.unwrap_err().to_string();
        assert!(error.contains("injected failure"), "{error}");
    }
    assert_eq!(ids(&*writer, "common"), [1, 2, 3, 4, 5, 6]);
    assert_eq!(writer.pending_docs(), 6);
    assert!(committed(&index, "common").is_empty());
    writer.delete_document(2).unwrap();
    writer.commit().unwrap();
    assert_eq!(committed(&index, "common"), [1, 3, 4, 5, 6]);
}

/// Where one of two writes keeps failing, a commit publishes neither, and
/// the documents of both stay until it succeeds.
#[test]
fn one_of_two_writes_that_fails_holds_back_the_commit() {
    for older_fails in [true, false] {
        let storage = Scripted::new(&[]);
        let index = index_on(&storage);
        let mut writer = index.writer().unwrap();
        for (first, fails) in [(1, older_fails), (3, !older_fails)] {
            let files = storage.segment_files().len();
            if fails {
                storage.script.lock().push_back(Act::Fail);
            }
            for id in first..first + 2 {
                writer.upsert_document(id, doc("x")).unwrap();
            }
            wait_until("end of the write", || {
                storage.script.lock().is_empty() && (fails || storage.segment_files().len() > files)
            });
        }
        writer.upsert_document(5, doc("x")).unwrap();
        writer.delete_document(1).unwrap();
        writer.delete_document(4).unwrap();

        storage.script.lock().push_back(Act::Fail);
        let error = writer.commit().unwrap_err().to_string();
        assert!(error.contains("injected failure"), "{error}");
        assert_eq!(ids(&*writer, "common"), [2, 3, 5]);
        assert_eq!(writer.pending_docs(), 5);
        assert!(committed(&index, "common").is_empty());

        writer.commit().unwrap();
        assert_eq!(committed(&index, "common"), [2, 3, 5]);
        let manifest = segment_manifest::load(&*storage).unwrap().unwrap();
        let firsts: Vec<u64> = manifest.segments.iter().map(|s| s.min_doc_id).collect();
        assert_eq!(firsts, [1, 3, 5], "older_fails: {older_fails}");
    }
}

/// A rollback discards the segments being written with the rest: their
/// files, their deletions and their place in the index.
#[test]
fn a_rollback_discards_the_segments_being_written() {
    let storage = Scripted::new(&[Act::Hold, Act::Hold]);
    let index = index_on(&storage);
    let mut writer = index.writer().unwrap();
    for id in 1..=5 {
        writer.upsert_document(id, doc("x")).unwrap();
    }
    storage.wait_for_writes(2);
    writer.delete_document(1).unwrap();
    writer.delete_document(3).unwrap();
    storage.release_later();
    writer.rollback().unwrap();
    assert!(storage.is_released());
    assert!(storage.segment_files().is_empty());
    assert_eq!(writer.pending_docs(), 0);
    assert!(ids(&*writer, "common").is_empty());

    for id in [1, 3] {
        writer.upsert_document(id, doc("x")).unwrap();
    }
    writer.commit().unwrap();
    assert_eq!(committed(&index, "common"), [1, 3]);
    let stats = index.stats().unwrap();
    assert_eq!((stats.doc_count, stats.deleted_count), (2, 0));
}

/// Nothing writes to the storage once its writer is abandoned or dropped:
/// an index opened again there is changed by its own writer only.
#[test]
fn no_write_outlives_its_writer() {
    for abandon in [true, false] {
        let storage = Scripted::new(&[Act::Hold, Act::Hold]);
        let index = index_on(&storage);
        let mut writer = index.writer().unwrap();
        for id in 1..=4 {
            writer.upsert_document(id, doc("x")).unwrap();
        }
        storage.wait_for_writes(2);
        storage.release_later();
        if abandon {
            writer.abandon();
            assert!(storage.is_released(), "abandoned before the writes ended");
            assert_eq!(storage.segment_files().len(), 2, "the writes ended");
            assert_eq!(writer.pending_docs(), 0);
        }
        drop(writer);
        assert!(storage.is_released(), "dropped before the writes ended");
        assert_eq!(storage.segment_files().len(), 2, "the writes ended");
        let expected: &[u64] = if abandon { &[] } else { &[1, 2, 3, 4] };
        assert_eq!(committed(&index, "common"), expected);
    }
}

/// Nor where the drop fails to commit the older of two segments: it waits
/// for the other one all the same.
#[test]
fn no_write_outlives_a_writer_whose_drop_fails_to_commit() {
    let storage = Scripted::new(&[Act::Fail]);
    let index = index_on(&storage);
    let mut writer = index.writer().unwrap();
    for id in 1..=2 {
        writer.upsert_document(id, doc("x")).unwrap();
    }
    wait_until("failure", || storage.script.lock().is_empty());
    storage.script.lock().push_back(Act::Hold);
    for id in 3..=4 {
        writer.upsert_document(id, doc("x")).unwrap();
    }
    storage.wait_for_a_write();
    storage.script.lock().push_back(Act::Fail);
    storage.release_later();
    drop(writer);
    assert!(storage.is_released(), "dropped before the write ended");
    assert_eq!(storage.segment_files().len(), 1, "the write ended");
    assert!(committed(&index, "common").is_empty());
}

/// Documents that cannot form a segment fail the flush while they are still
/// in the buffer, so that removing the one at fault helps.
#[test]
fn documents_that_cannot_form_a_segment_are_not_handed_over() {
    let points = |point: &[f64]| {
        let mut doc = AnalyzedDocument::new();
        doc.point_values
            .insert("x".to_string(), vec![point.to_vec()]);
        doc
    };
    let storage = Scripted::new(&[]);
    let index = index_on(&storage);
    let mut writer = index.writer().unwrap();
    writer.upsert_analyzed_document(1, points(&[1.0])).unwrap();
    let error = writer
        .upsert_analyzed_document(2, points(&[1.0, 2.0]))
        .unwrap_err()
        .to_string();
    assert!(error.contains("1 and 2 dimensions"), "{error}");
    writer.delete_document(2).unwrap();

    let large = u64::from(u32::MAX) + 1;
    let error = writer.upsert_document(large, doc("x")).unwrap_err();
    assert!(error.to_string().contains("exceeds u32::MAX"), "{error}");
    writer.delete_document(large).unwrap();
    writer.commit().unwrap();
    assert_eq!(index.stats().unwrap().doc_count, 1);

    // Without a term, a document has no posting whose id could be too large.
    let mut writer = index.writer().unwrap();
    for id in 0..5 {
        writer
            .upsert_analyzed_document(large + id, points(&[1.0]))
            .unwrap();
    }
    assert_eq!(writer.pending_docs(), 5);
    writer.commit().unwrap();
    assert_eq!(index.stats().unwrap().doc_count, 6);
}

fn writer_on(storage: &Arc<Scripted>) -> InvertedIndexWriter {
    let unstored = FieldOption::Text(TextOption::default().stored(false));
    let config = InvertedIndexWriterConfig {
        max_buffered_docs: 2,
        fields: [("body".to_string(), unstored)].into(),
        ..Default::default()
    };
    InvertedIndexWriter::new(storage.clone(), config).unwrap()
}

/// The buffer goes as soon as its segment is written, not when the writer
/// next looks. One whose write failed stays.
#[test]
fn a_written_buffer_is_dropped_by_its_thread() {
    let storage = Scripted::new(&[Act::Hold]);
    let mut writer = writer_on(&storage);
    for id in 1..=2 {
        writer.upsert_document(id, doc("x")).unwrap();
    }
    storage.wait_for_a_write();
    let buffer = Arc::downgrade(&writer.writing()[0].buffer().unwrap());
    assert_eq!(writer.buffered_memory_usage(), 0, "of the next buffer only");
    storage.release();
    wait_until("free buffer", || buffer.upgrade().is_none());
    assert!(writer.writing()[0].buffer().is_none());
    assert_eq!(ids(&writer, "common"), [1, 2], "from the segment");
}

/// The checks before a field rebuild see the documents of a segment being
/// written, and of one just written, without those deleted.
#[test]
fn the_checks_before_a_rebuild_see_the_segment_being_written() {
    let rebuilt = FieldOption::Text(TextOption::default().stored(false).analyzer("simple"));
    let storage = Scripted::new(&[Act::Hold]);
    let mut writer = writer_on(&storage);
    let check = |writer: &InvertedIndexWriter| {
        (
            writer
                .rebuild_would_discard_uncommitted("body", &rebuilt)
                .unwrap(),
            writer.field_holds_live_data_uncommitted("body").unwrap(),
        )
    };
    for id in 1..=2 {
        writer.upsert_document(id, doc("x")).unwrap();
    }
    storage.wait_for_a_write();
    writer.delete_document(1).unwrap();
    assert_eq!(check(&writer), (true, true), "being written");
    storage.release();
    wait_until("write", || writer.writing()[0].buffer().is_none());
    assert_eq!(check(&writer), (true, true), "written");
    writer.delete_document(2).unwrap();
    assert_eq!(check(&writer), (false, false), "written, all deleted");

    let storage = Scripted::new(&[Act::Hold]);
    let mut writer = writer_on(&storage);
    for id in 1..=2 {
        writer.upsert_document(id, doc("x")).unwrap();
    }
    storage.wait_for_a_write();
    for id in 1..=2 {
        writer.delete_document(id).unwrap();
    }
    assert_eq!(check(&writer), (false, false), "being written, all deleted");
    for id in 3..=4 {
        writer.upsert_document(id, doc("x")).unwrap();
    }
    assert_eq!(check(&writer), (true, true), "in the later of two");
    storage.release();
}
