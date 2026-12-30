//! Issue #2095: the heap that a reader's cache of term statistics holds.
//!
//! The cache stays within its budget, whatever the length of the
//! terms and of their posting lists, and reports what it holds. Before, it was
//! bounded by a number of entries, each taken to be 64 bytes, and held about
//! three times its budget of short terms, and any amount of terms with long
//! posting lists.
//!
//! The counting `#[global_allocator]` counts each thread by itself, so the
//! tests of this binary, and the harness that runs them, do not disturb one
//! another. Nothing here leaves the thread of its test.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use laurus::Document;
use laurus::lexical::index::LexicalIndex;
use laurus::lexical::index::config::InvertedIndexConfig;
use laurus::lexical::index::inverted::InvertedIndex;
use laurus::lexical::index::inverted::reader::{CacheManager, InvertedIndexReader};
use laurus::lexical::index::structures::dictionary::{BlockMax, TermInfo};
use laurus::lexical::reader::LexicalIndexReader;
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};

/// Counts the bytes each thread has allocated and not freed, and the most
/// there were.
struct LiveBytes;

thread_local! {
    // Neither needs memory or a destructor, so the allocator can use them at
    // any time in the life of a thread.
    static LIVE: Cell<i64> = const { Cell::new(0) };
    static PEAK: Cell<i64> = const { Cell::new(0) };
}

/// Count `bytes` more.
fn grow(bytes: usize) {
    LIVE.set(LIVE.get() + bytes as i64);
    PEAK.set(PEAK.get().max(LIVE.get()));
}

/// Count `bytes` less.
fn shrink(bytes: usize) {
    LIVE.set(LIVE.get() - bytes as i64);
}

// SAFETY: forwards every call to the system allocator unchanged.
unsafe impl GlobalAlloc for LiveBytes {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        grow(layout.size());
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        grow(layout.size());
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        grow(new_size);
        shrink(layout.size());
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        shrink(layout.size());
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: LiveBytes = LiveBytes;

/// What the smallest hash table takes beyond what the account has for the few
/// entries in it.
const SMALLEST_TABLE: i64 = 64;

/// The statistics of a term with `blocks` blocks of postings.
fn info(blocks: usize) -> TermInfo {
    let mut info = TermInfo::new(0, 0, 1, 1);
    info.block_max = (0..blocks as u64)
        .map(|last_doc_id| BlockMax {
            last_doc_id,
            max_factor: 1.0,
        })
        .collect();
    info
}

/// The heap that filling a new cache of `budget` bytes with `entries` adds:
/// what is held after them, and the most that was held in between. Checks that
/// the cache reports what it holds.
fn fill(
    what: &str,
    budget: usize,
    entries: impl Iterator<Item = (String, TermInfo)>,
) -> (i64, i64) {
    let cache = CacheManager::new(budget);
    let before = LIVE.get();
    PEAK.set(before);
    for (key, info) in entries {
        cache.cache_term_info(key, info);
    }
    let held = LIVE.get() - before;
    let peak = PEAK.get() - before;

    let usage = cache.stats().memory_usage as i64;
    assert!(usage <= budget as i64, "{what}: {usage} bytes reported");
    assert!(
        held <= usage + SMALLEST_TABLE,
        "{what}: {held} bytes held, {usage} reported"
    );
    assert!(
        held * 10 >= usage * 7,
        "{what}: only {held} bytes held, {usage} reported"
    );
    (held, peak)
}

/// More terms than fit, of each kind, leave the cache within its budget, and
/// close to it.
#[test]
fn the_cache_stays_within_its_budget() {
    const BUDGET: usize = 2_000_000;
    let short = || (0..40_000).map(|i| (format!("body:w{i}"), info(1)));
    let long = (0..20_000).map(|i| (format!("body:{i:0>200}"), info(1)));
    let many_blocks = || (0..500).map(|i| (format!("body:many{i}"), info(1_000)));

    let mut missed = Vec::new();
    let mut check = |what: &str, (held, peak): (i64, i64)| {
        println!("{what}: {held} bytes held, {peak} at most");
        // The budget holds each time. In between, the index can be in two
        // tables, the one it leaves and the one it moves to.
        if held > BUDGET as i64 || held < BUDGET as i64 * 7 / 10 || peak > BUDGET as i64 * 11 / 10 {
            missed.push(format!("{what}: {held} bytes held, {peak} at most"));
        }
    };
    check("short terms", fill("short terms", BUDGET, short()));
    check("long terms", fill("long terms", BUDGET, long));
    check(
        "terms of many blocks",
        fill("terms of many blocks", BUDGET, many_blocks()),
    );
    // The index is made for many short terms then, and few terms are left.
    check(
        "terms of many blocks after short ones",
        fill(
            "terms of many blocks after short ones",
            BUDGET,
            short().chain(many_blocks()),
        ),
    );
    assert!(missed.is_empty(), "budget {BUDGET}: {missed:#?}");
}

/// What the cache reports is right for any number of entries, also while they
/// all fit.
#[test]
fn the_cache_reports_what_it_holds() {
    for terms in [1, 2, 3, 4, 7, 8, 14, 15, 100, 1_000, 3_584, 3_585, 7_000] {
        for blocks in [0, 1, 9] {
            fill(
                &format!("{terms} terms of {blocks} blocks"),
                1 << 30,
                (0..terms).map(|i| (format!("body:w{i}"), info(blocks))),
            );
        }
    }
}

/// The same through a reader, whose index sets the budget: looking up more
/// terms than fit leaves its heap within the budget, and a term looked up
/// again is served from the cache. A reader without a budget answers the same.
#[test]
fn a_reader_keeps_its_term_statistics_within_the_budget() {
    const TERMS: usize = 6_000;
    const BUDGET: usize = 300_000;
    let index_of = |max_cache_memory: usize| {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            max_cache_memory,
            // The posting caches would get most of the budget (Issue #2105).
            enable_posting_cache: false,
            ..InvertedIndexConfig::default()
        };
        let index = InvertedIndex::create(storage, config).unwrap();
        let mut writer = index.writer().unwrap();
        for i in 0..TERMS {
            let doc = Document::builder()
                .add_text("body", format!("w{i} common"))
                .build();
            writer.add_document(doc).unwrap();
            // Two segments: `common` is in both, any other term in one.
            if i == TERMS / 2 {
                writer.commit().unwrap();
            }
        }
        writer.commit().unwrap();
        index
    };
    let (index, uncached) = (index_of(BUDGET), index_of(0));
    let (reader, uncached) = (index.reader().unwrap(), uncached.reader().unwrap());
    let stats = |reader: &Arc<dyn LexicalIndexReader>| {
        reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap()
            .cache_stats()
    };
    let doc_freq = |reader: &Arc<dyn LexicalIndexReader>, term: &str| {
        reader
            .term_info("body", term)
            .unwrap()
            .map(|info| info.doc_freq)
    };

    // Opens the dictionaries of both segments, which stay open.
    assert_eq!(doc_freq(&reader, "common"), Some(TERMS as u64));
    let before = LIVE.get();
    for i in 0..TERMS {
        assert_eq!(doc_freq(&reader, &format!("w{i}")), Some(1), "w{i}");
    }
    let held = LIVE.get() - before;
    let filled = stats(&reader);
    println!("{held} bytes held, {} reported", filled.memory_usage);
    assert!(held <= BUDGET as i64, "{held} bytes in {BUDGET}");
    assert!(filled.memory_usage <= BUDGET);
    assert!(filled.memory_usage > BUDGET * 9 / 10, "the budget is used");

    let last = format!("w{}", TERMS - 1);
    assert_eq!(doc_freq(&reader, &last), Some(1));
    assert_eq!(
        stats(&reader).hits,
        filled.hits + 1,
        "the last term is held"
    );
    assert_eq!(doc_freq(&reader, "w0"), Some(1));
    assert_eq!(stats(&reader).misses, filled.misses + 1, "the first is not");

    for term in ["w0", "w0", "common", "common", "absent"] {
        assert_eq!(doc_freq(&uncached, term), doc_freq(&reader, term), "{term}");
    }
    let without = stats(&uncached);
    assert_eq!((without.hits, without.memory_usage), (0, 0));
}
