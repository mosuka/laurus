//! Issue #2084: the heap that posting lists hold after they are read.
//!
//! Looking a document up by its id, to delete, replace or get it, reads a
//! posting list once and keeps nothing of it. A search keeps the lists it
//! read opened in the segment's posting cache, which stays within its budget.
//! Where a segment is not memory-mapped, that takes their encoded bytes in
//! (Issue #2116).
//!
//! The counter is a process-wide `#[global_allocator]`, so the tests of
//! this binary run one at a time.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use laurus::lexical::TextOption;
use laurus::lexical::index::LexicalIndex;
use laurus::lexical::index::config::InvertedIndexConfig;
use laurus::lexical::index::inverted::InvertedIndex;
use laurus::lexical::index::inverted::reader::{InvertedIndexReader, SegmentReader};
use laurus::lexical::reader::LexicalIndexReader;
use laurus::storage::Storage;
use laurus::storage::file::{FileStorage, FileStorageConfig};
use laurus::{Document, Engine, Schema, WalSyncPolicy};

/// Counts the bytes allocated and not yet freed.
struct LiveBytes;

static LIVE: AtomicI64 = AtomicI64::new(0);

// SAFETY: forwards every call to the system allocator unchanged.
unsafe impl GlobalAlloc for LiveBytes {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as i64, Ordering::Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as i64, Ordering::Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LIVE.fetch_add(new_size as i64 - layout.size() as i64, Ordering::Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as i64, Ordering::Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: LiveBytes = LiveBytes;

fn live() -> i64 {
    LIVE.load(Ordering::SeqCst)
}

/// Runs this binary's tests one at a time, since they read one counter.
fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

fn storage(dir: &tempfile::TempDir) -> Arc<dyn Storage> {
    Arc::new(FileStorage::new(dir.path(), FileStorageConfig::new(dir.path())).unwrap())
}

/// The one segment of `index`, read through `storage` with a posting cache of
/// `budget` bytes.
fn only_segment(index: &InvertedIndex, storage: Arc<dyn Storage>, budget: i64) -> SegmentReader {
    let reader = index.reader().unwrap();
    let reader: &InvertedIndexReader = reader.as_any().downcast_ref().unwrap();
    assert_eq!(reader.segment_readers().len(), 1);
    let segment = reader.segment_readers()[0].read().unwrap();
    SegmentReader::open(segment.segment_info().clone(), storage)
        .unwrap()
        .with_posting_cache_bytes(budget as usize)
}

fn document(i: usize) -> Document {
    Document::builder()
        .add_text("body", format!("word{i} common"))
        .build()
}

/// Reading, replacing and deleting documents by id leaves no posting list on
/// the heap.
#[test]
fn looking_documents_up_by_id_keeps_no_posting_list() {
    let _serial = serial();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(look_documents_up_by_id());
}

async fn look_documents_up_by_id() {
    /// Documents for each of the operations.
    const EACH: usize = 2_000;
    /// Room for what the operations hold themselves: the ids to delete, and
    /// the buffers of the writer, which grow by doubling.
    const PER_LOOKUP: i64 = 200;

    let dir = tempfile::TempDir::new().unwrap();
    let schema = Schema::builder()
        .add_text_field("body", TextOption::default())
        .build();
    // The WAL is synced at the commits only: this is not about durability.
    let engine = Engine::builder(storage(&dir), schema)
        .wal_sync_policy(WalSyncPolicy::Group {
            max_records: usize::MAX,
            max_bytes: usize::MAX,
            max_interval: None,
        })
        .build()
        .await
        .unwrap();
    let batch = (0..4 * EACH).map(|i| (format!("d{i}"), document(i)));
    engine.put_documents(batch.collect()).await.unwrap();
    engine.commit().await.unwrap();
    // Opens the segments' parts, which stay open, and fills the document
    // store's cache, which holds a fixed number of documents.
    for i in 3 * EACH..4 * EACH {
        assert_eq!(
            engine.get_documents(&format!("d{i}")).await.unwrap().len(),
            1
        );
    }

    let before = live();
    for i in 0..EACH {
        let found = engine.get_documents(&format!("d{i}")).await.unwrap();
        assert_eq!(found.len(), 1, "d{i}");
    }
    let got = (live() - before) / EACH as i64;

    // The same number of new documents and of replaced ones: the difference
    // is what looking the old versions up holds.
    let before = live();
    for i in 4 * EACH..5 * EACH {
        let id = format!("d{i}");
        engine.put_document(&id, document(i)).await.unwrap();
    }
    let added = (live() - before) / EACH as i64;
    engine.commit().await.unwrap();
    assert_eq!(engine.get_documents("d0").await.unwrap().len(), 1);
    let before = live();
    for i in EACH..2 * EACH {
        let id = format!("d{i}");
        engine.put_document(&id, document(i)).await.unwrap();
    }
    let replaced = (live() - before) / EACH as i64;
    engine.commit().await.unwrap();
    assert_eq!(engine.get_documents("d0").await.unwrap().len(), 1);

    let before = live();
    for i in 2 * EACH..3 * EACH {
        engine.delete_documents(&format!("d{i}")).await.unwrap();
    }
    let deleted = (live() - before) / EACH as i64;

    let held = format!(
        "bytes held per document: got {got}, added {added}, replaced {replaced}, \
         deleted {deleted}"
    );
    assert!(got <= PER_LOOKUP, "{held}");
    assert!(replaced <= added + PER_LOOKUP, "{held}");
    assert!(deleted <= PER_LOOKUP, "{held}");
    engine.commit().await.unwrap();
    assert_eq!(engine.stats().unwrap().document_count, 4 * EACH as u64);
}

/// A posting cache filled with terms that are each looked up once holds as
/// much as its budget, and no more.
#[test]
fn a_cache_of_lists_read_once_stays_within_its_budget() {
    let _serial = serial();
    const TERMS: usize = 6_000;
    const BUDGET: i64 = 1_000_000;

    let dir = tempfile::TempDir::new().unwrap();
    let storage = storage(&dir);
    let index = InvertedIndex::create(storage.clone(), InvertedIndexConfig::default()).unwrap();
    let mut writer = index.writer().unwrap();
    for i in 0..TERMS {
        writer.add_document(document(i)).unwrap();
    }
    writer.commit().unwrap();
    let segment = only_segment(&index, storage, BUDGET);
    let read = |term: &str| {
        let mut postings = segment.postings("body", term).unwrap().expect(term);
        let mut read = 0;
        while postings.next().unwrap() {
            assert_eq!(postings.positions().unwrap().len(), 1);
            read += 1;
        }
        read
    };
    // Opens the segment's parts, which stay open.
    assert_eq!(read("word0"), 1);
    segment.clear_posting_cache();

    let before = live();
    let mut most = 0;
    for i in 0..TERMS {
        assert_eq!(read(&format!("word{i}")), 1);
        most = most.max(live() - before);
    }
    let held = live() - before;
    assert!(
        most <= BUDGET,
        "{most} bytes held with a budget of {BUDGET}"
    );
    assert!(
        held >= BUDGET * 8 / 10,
        "only {held} bytes held with a budget of {BUDGET}: the cache accounts too much"
    );

    // The latest are still there, and the long list joins them within the
    // budget.
    let hits = segment.posting_cache_stats().hits;
    assert_eq!(read(&format!("word{}", TERMS - 1)), 1);
    assert_eq!(segment.posting_cache_stats().hits, hits + 1);
    assert_eq!(read("common"), TERMS);
    assert_eq!(read("common"), TERMS);
    assert_eq!(segment.posting_cache_stats().hits, hits + 2);
    let held = live() - before;
    assert!(
        held <= BUDGET,
        "{held} bytes held with a budget of {BUDGET}"
    );
}

/// The lists of a segment that is not memory-mapped are read into the heap.
/// The cache counts them there, and holds no more than its budget (Issue
/// #2116): it used to count only what it made of them.
#[test]
fn a_cache_of_lists_read_into_the_heap_stays_within_its_budget() {
    let _serial = serial();
    const DOCS: usize = 4_000;
    const WORDS: usize = 400;
    const BUDGET: i64 = 200_000;

    let dir = tempfile::TempDir::new().unwrap();
    let index = InvertedIndex::create(storage(&dir), InvertedIndexConfig::default()).unwrap();
    let mut writer = index.writer().unwrap();
    // Each word is in a tenth of the documents, three times in each.
    for doc in 0..DOCS {
        let words: Vec<String> = (doc % 10..WORDS)
            .step_by(10)
            .map(|word| format!("word{word} word{word} word{word}"))
            .collect();
        let document = Document::builder().add_text("body", words.join(" "));
        writer.add_document(document.build()).unwrap();
    }
    writer.commit().unwrap();
    let mut by_read = FileStorageConfig::new(dir.path());
    by_read.use_mmap = false;
    let by_read = Arc::new(FileStorage::new(dir.path(), by_read).unwrap());
    let segment = only_segment(&index, by_read, BUDGET);
    let read = |word: usize| {
        let word = format!("word{word}");
        let mut postings = segment.postings("body", &word).unwrap().expect(&word);
        let mut read = 0;
        while postings.next().unwrap() {
            assert_eq!(postings.positions().unwrap().len(), 3);
            read += 1;
        }
        assert_eq!(read, DOCS / 10, "{word}");
    };
    // Opens the segment's parts, which stay open.
    read(0);
    segment.clear_posting_cache();

    let before = live();
    let mut most = 0;
    for word in 0..WORDS {
        read(word);
        most = most.max(live() - before);
    }
    let held = live() - before;
    println!("{held} bytes held, {most} at most");
    assert!(
        most <= BUDGET,
        "{most} bytes held with a budget of {BUDGET}"
    );
    assert!(
        held >= BUDGET * 8 / 10,
        "only {held} bytes held with a budget of {BUDGET}: the cache accounts too much"
    );
    let hits = segment.posting_cache_stats().hits;
    read(WORDS - 1);
    assert_eq!(segment.posting_cache_stats().hits, hits + 1);
}

/// The caches of all the segments and of the term statistics hold no more
/// than `max_cache_memory` together, and use it, however many segments there
/// are (Issue #2105). Before, each of them could hold as much.
#[test]
fn the_caches_of_all_segments_stay_within_one_budget() {
    let _serial = serial();
    const BUDGET: i64 = 1_000_000;

    let dir = tempfile::TempDir::new().unwrap();
    let config = InvertedIndexConfig {
        max_cache_memory: BUDGET as usize,
        ..InvertedIndexConfig::default()
    };
    let index = InvertedIndex::create(storage(&dir), config).unwrap();
    let mut writer = index.writer().unwrap();
    let mut documents = 0;
    let mut commit = |docs: usize| {
        for _ in 0..docs {
            writer.add_document(document(documents)).unwrap();
            documents += 1;
        }
        writer.commit().unwrap();
    };
    // Uneven segments, whose words together take several times the budget.
    for docs in [4_000, 1_000, 1_000, 500, 500] {
        commit(docs);
    }

    let read = |reader: &InvertedIndexReader, i: usize| {
        let word = format!("word{i}");
        let info = reader.term_info("body", &word).unwrap();
        assert_eq!(info.expect("indexed").doc_freq, 1, "{word}");
        let mut found = 0;
        for segment in reader.segment_readers() {
            let segment = segment.read().unwrap();
            if let Some(mut postings) = segment.postings("body", &word).unwrap() {
                while postings.next().unwrap() {
                    assert_eq!(postings.positions().unwrap().len(), 1);
                    found += 1;
                }
            }
        }
        assert_eq!(found, 1, "{word}");
    };
    let usage = |reader: &InvertedIndexReader| {
        let postings: usize = reader
            .segment_readers()
            .iter()
            .map(|segment| segment.read().unwrap().posting_cache_stats().memory_usage)
            .sum();
        reader.cache_stats().memory_usage + postings
    };

    // The last reader is over one more segment, and gets the caches that the
    // first one filled.
    for (docs, segments) in [(7_000, 5), (8_000, 6)] {
        let reader = index.reader().unwrap();
        let reader: &InvertedIndexReader = reader.as_any().downcast_ref().unwrap();
        assert_eq!(reader.segment_readers().len(), segments);
        // Opens the parts of every segment, which stay open.
        let filled = usage(reader) as i64;
        let first_of_each = [0, 4_000, 5_000, 6_000, 6_500, 7_000];
        for &i in &first_of_each[..segments] {
            read(reader, i);
        }
        let before = live() - usage(reader) as i64;
        let mut most = filled;
        for i in 0..docs {
            read(reader, i);
            most = most.max(live() - before);
        }
        let held = live() - before;
        println!("{segments} segments: {held} bytes held, {most} at most");
        assert!(
            most <= BUDGET,
            "{most} bytes held over {segments} segments with a budget of {BUDGET}"
        );
        assert!(
            held >= BUDGET * 7 / 10,
            "only {held} bytes held over {segments} segments with a budget of {BUDGET}"
        );
        assert!(usage(reader) as i64 <= BUDGET);
        if segments == 5 {
            commit(1_000);
        }
    }
}
