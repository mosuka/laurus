//! Looking documents up in the segments a writer has flushed and not
//! committed yet (Issue #2059).

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use crate::Document;
use crate::lexical::index::config::InvertedIndexConfig;
use crate::lexical::index::inverted::flushed_segments::{FlushedSegments, TermLookup, test_hooks};
use crate::lexical::index::inverted::reader::SegmentReader;
use crate::lexical::index::inverted::segment::SegmentInfo;
use crate::lexical::index::inverted::writer::{InvertedIndexWriter, InvertedIndexWriterConfig};
use crate::lexical::index::inverted::{InvertedIndex, LexicalIndex};
use crate::lexical::writer::LexicalIndexWriter;
use crate::storage::Storage;
use crate::storage::manifest::test_support::FailOn;
use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

fn memory() -> Arc<dyn Storage> {
    Arc::new(MemoryStorage::new(MemoryStorageConfig::default()))
}

fn doc(id: &str) -> Document {
    Document::builder()
        .add_text("_id", id)
        .add_text("body", "common")
        .build()
}

/// Write the documents `ids`, with doc ids from `first`, as the loose segment
/// `name` of `storage`.
fn write_segment(storage: &Arc<dyn Storage>, name: &str, first: u64, ids: &[&str]) {
    let config = InvertedIndexWriterConfig {
        use_compound: false,
        ..Default::default()
    };
    let mut writer = InvertedIndexWriter::new(storage.clone(), config).unwrap();
    for (doc_id, id) in (first..).zip(ids) {
        writer.upsert_document(doc_id, doc(id)).unwrap();
    }
    writer.flush_buffered_to_segment(name).unwrap();
}

/// A reader over the segment `name`, of `count` documents from `first`, that
/// has loaded nothing yet.
fn open(storage: &Arc<dyn Storage>, name: &str, first: u64, count: u64) -> SegmentReader {
    let info = SegmentInfo {
        segment_id: name.to_string(),
        doc_count: count,
        min_doc_id: first,
        max_doc_id: first + count - 1,
        generation: 0,
        has_deletions: false,
        deleted_count: Some(0),
        shard_id: 0,
    };
    SegmentReader::open(info, storage.clone()).unwrap()
}

/// What `segments` has for a term, how many of them were asked, and how many
/// looked into.
fn found(segments: &FlushedSegments, field: &str, term: &str) -> (Found, (usize, usize)) {
    test_hooks::take_counts();
    let found = segments
        .doc_ids_by_term(&TermLookup::new(field, term))
        .unwrap()
        .into_iter()
        .map(|(segment_id, doc_id)| (segment_id.to_string(), doc_id))
        .collect();
    (found, test_hooks::take_counts())
}

/// Segment ids and doc ids.
type Found = Vec<(String, u64)>;

fn at(segment_id: &str, doc_id: u64) -> (String, u64) {
    (segment_id.to_string(), doc_id)
}

/// An id that no segment holds is looked up in none, one that some hold only
/// in those, and a term of another field in all. That includes segments
/// flushed after the first lookup.
#[test]
fn an_id_is_looked_up_only_where_it_may_be() {
    let storage = memory();
    let mut segments = FlushedSegments::default();
    assert_eq!(
        found(&segments, "_id", "id0"),
        (vec![], (0, 0)),
        "no segment"
    );

    write_segment(&storage, "s0", 0, &["id0", "id1"]);
    write_segment(&storage, "s1", 2, &["id2", "id3"]);
    segments.push(open(&storage, "s0", 0, 2));
    segments.push(open(&storage, "s1", 2, 2));
    assert_eq!(found(&segments, "_id", "id0"), (vec![at("s0", 0)], (2, 1)));
    assert_eq!(found(&segments, "_id", "id3"), (vec![at("s1", 3)], (2, 1)));
    assert_eq!(found(&segments, "_id", "id4"), (vec![], (0, 0)));

    write_segment(&storage, "s2", 4, &["id4", "id0"]);
    segments.push(open(&storage, "s2", 4, 2));
    assert_eq!(found(&segments, "_id", "id4"), (vec![at("s2", 4)], (3, 1)));
    assert_eq!(
        found(&segments, "_id", "id0"),
        (vec![at("s0", 0), at("s2", 5)], (3, 2))
    );
    assert_eq!(found(&segments, "_id", "common"), (vec![], (0, 0)));

    let (common, lookups) = found(&segments, "body", "common");
    assert_eq!(common.len(), 6);
    assert_eq!(lookups, (3, 3));
    assert_eq!(found(&segments, "body", "id0"), (vec![], (3, 3)));

    segments.clear();
    assert_eq!(found(&segments, "_id", "id0"), (vec![], (0, 0)), "cleared");
    segments.push(open(&storage, "s1", 2, 2));
    assert_eq!(found(&segments, "_id", "id2"), (vec![at("s1", 2)], (1, 1)));
    assert_eq!(found(&segments, "_id", "id0"), (vec![], (0, 0)));
}

/// A segment without a term dictionary may hold any id: it is looked into,
/// which reads its stored documents (Issue #1196), whatever the filter over
/// the others says.
#[test]
fn a_segment_without_a_dictionary_is_always_looked_into() {
    let storage = memory();
    write_segment(&storage, "s0", 0, &["id0", "id1"]);
    write_segment(&storage, "s1", 2, &["id2", "id3"]);
    write_segment(&storage, "s2", 4, &["id4", "id5"]);
    for part in ["s1.dict", "s1.post"] {
        storage.delete_file(part).unwrap();
    }
    let mut segments = FlushedSegments::default();
    for (name, first) in [("s0", 0), ("s1", 2), ("s2", 4)] {
        segments.push(open(&storage, name, first, 2));
    }
    assert_eq!(found(&segments, "_id", "id2"), (vec![at("s1", 2)], (1, 1)));
    assert_eq!(found(&segments, "_id", "id6"), (vec![], (1, 1)));
    assert_eq!(found(&segments, "_id", "id5"), (vec![at("s2", 5)], (3, 2)));
}

/// A dictionary that cannot be read fails the lookup, and the next one reads
/// it again.
#[test]
fn a_lookup_fails_when_a_dictionary_cannot_be_read() {
    let failing = Arc::new(FailOn::open(memory(), "s1.dict"));
    failing.armed.store(false, Ordering::SeqCst);
    let storage: Arc<dyn Storage> = failing.clone();
    write_segment(&storage, "s0", 0, &["id0", "id1"]);
    write_segment(&storage, "s1", 2, &["id2", "id3"]);
    let mut segments = FlushedSegments::default();
    segments.push(open(&storage, "s0", 0, 2));
    segments.push(open(&storage, "s1", 2, 2));

    failing.armed.store(true, Ordering::SeqCst);
    for id in ["id0", "id2", "id4"] {
        let error = segments
            .doc_ids_by_term(&TermLookup::new("_id", id))
            .unwrap_err();
        assert!(error.to_string().contains("s1.dict"), "{id}: {error}");
    }
    failing.armed.store(false, Ordering::SeqCst);
    assert_eq!(found(&segments, "_id", "id0"), (vec![at("s0", 0)], (2, 1)));
    assert_eq!(found(&segments, "_id", "id2"), (vec![at("s1", 2)], (2, 1)));
    assert_eq!(found(&segments, "_id", "id4"), (vec![], (0, 0)));
}

/// The thread that writes a segment loads its dictionary and builds its
/// filter, so that a put does not wait for it: a lookup reads neither.
#[test]
fn the_thread_that_writes_a_segment_makes_its_filter() {
    let failing = Arc::new(FailOn::open(memory(), ".dict"));
    failing.armed.store(false, Ordering::SeqCst);
    let config = InvertedIndexWriterConfig {
        use_compound: false,
        max_buffered_docs: 2,
        ..Default::default()
    };
    let mut writer = InvertedIndexWriter::new(failing.clone(), config).unwrap();
    for (doc_id, id) in (0..).zip(["id0", "id1"]) {
        writer.upsert_document(doc_id, doc(id)).unwrap();
    }
    let started = Instant::now();
    while writer.writing().unwrap().buffer().is_some() {
        assert!(started.elapsed().as_secs() < 30, "the segment is written");
        std::thread::sleep(Duration::from_millis(1));
    }
    failing.armed.store(true, Ordering::SeqCst);
    assert_eq!(ids(&writer, "id1"), [1], "just written");
    test_hooks::take_counts();
    for i in 2..12 {
        assert!(ids(&writer, &format!("id{i}")).is_empty());
    }
    let (asked, looked_into) = test_hooks::take_counts();
    assert_eq!(asked, 10);
    assert!(looked_into <= 1, "{looked_into} of 10 pass its filter");
    writer.finish_write().unwrap();
    assert_eq!(ids(&writer, "id1"), [1], "flushed");
    assert_eq!(failing.failures.load(Ordering::SeqCst), 0);
}

/// A segment whose filter cannot be made yet is written all the same: the
/// next lookup makes it.
#[test]
fn a_segment_is_written_without_its_filter() {
    let failing = Arc::new(FailOn::open(memory(), ".dict"));
    let config = InvertedIndexWriterConfig {
        use_compound: false,
        max_buffered_docs: 2,
        ..Default::default()
    };
    let mut writer = InvertedIndexWriter::new(failing.clone(), config).unwrap();
    for (doc_id, id) in (0..).zip(["id0", "id1"]) {
        writer.upsert_document(doc_id, doc(id)).unwrap();
    }
    writer.finish_write().unwrap();
    assert_eq!(failing.failures.load(Ordering::SeqCst), 1);
    assert!(writer.find_doc_ids_by_term("_id", "id1").is_err());
    failing.armed.store(false, Ordering::SeqCst);
    assert_eq!(ids(&writer, "id1"), [1]);
}

fn ids(writer: &dyn LexicalIndexWriter, id: &str) -> Vec<u64> {
    let found = writer.find_doc_ids_by_term("_id", id).unwrap();
    found.unwrap_or_default()
}

/// Through a writer, whose segments are written in the background: every id
/// is found while its segment is written and after, an unknown one is looked
/// up in no segment, a replaced version is not found any more, and a commit
/// or a rollback leaves nothing behind.
#[test]
fn a_writer_finds_the_ids_of_its_flushed_segments() {
    let config = InvertedIndexConfig {
        max_buffered_docs: 10,
        ..Default::default()
    };
    let index = InvertedIndex::create(memory(), config).unwrap();
    let mut writer = index.writer().unwrap();
    let put = |writer: &mut dyn LexicalIndexWriter, doc_id: u64, id: &str| {
        writer.upsert_document(doc_id, doc(id)).unwrap();
    };
    for i in 0..205 {
        test_hooks::take_counts();
        assert!(ids(writer.as_ref(), &format!("d{i}")).is_empty(), "d{i}");
        // One in a hundred unknown ids or so may be looked up in vain, which
        // the filters' own tests bound.
        assert!(test_hooks::take_counts().1 <= 1, "d{i}");
        put(writer.as_mut(), i, &format!("d{i}"));
        for known in [0, i / 2, i] {
            assert_eq!(ids(writer.as_ref(), &format!("d{known}")), [known]);
        }
    }

    // Replace a document of the first segment, twice.
    for (previous, doc_id) in [(3, 205), (205, 206)] {
        assert_eq!(ids(writer.as_ref(), "d3"), [previous]);
        writer.delete_document(previous).unwrap();
        put(writer.as_mut(), doc_id, "d3");
    }
    assert_eq!(ids(writer.as_ref(), "d3"), [206]);

    writer.commit().unwrap();
    assert!(
        ids(writer.as_ref(), "d0").is_empty(),
        "the reader has it now"
    );
    for i in 300..325 {
        put(writer.as_mut(), i, &format!("d{i}"));
    }
    assert_eq!(ids(writer.as_ref(), "d300"), [300]);
    assert_eq!(ids(writer.as_ref(), "d324"), [324]);
    writer.rollback().unwrap();
    assert!(ids(writer.as_ref(), "d300").is_empty(), "rolled back");
    for i in 400..425 {
        put(writer.as_mut(), i, &format!("d{}", i - 100));
    }
    assert_eq!(ids(writer.as_ref(), "d300"), [400]);
    assert_eq!(ids(writer.as_ref(), "d324"), [424]);
}
