//! Issue #2101: the heap that a reader's cache of filter results holds.
//!
//! The cache stays within `max_filter_cache_memory`, whatever the number of
//! documents that the filters match, and reports what it holds. Before, it was
//! bounded by a number of entries, each of which can take a bit for every
//! document of the index.
//!
//! The counting `#[global_allocator]` counts each thread by itself, so the
//! tests of this binary, and the harness that runs them, do not disturb one
//! another. Nothing here leaves the thread of its test.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;

use laurus::Document;
use laurus::lexical::core::field::{FieldOption, IntegerOption};
use laurus::lexical::index::LexicalIndex;
use laurus::lexical::index::config::InvertedIndexConfig;
use laurus::lexical::index::inverted::InvertedIndex;
use laurus::lexical::index::inverted::query_cache::QueryFilterCache;
use laurus::lexical::index::inverted::reader::InvertedIndexReader;
use laurus::lexical::query::range::NumericRangeQuery;
use laurus::lexical::reader::LexicalIndexReader;
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use roaring::RoaringTreemap;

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

/// The set of the ids that `ids` gives in order, built as the set of a filter
/// is, one id at a time, which leaves slack in it.
fn set_of(ids: impl Iterator<Item = u64>) -> RoaringTreemap {
    let mut set = RoaringTreemap::new();
    for id in ids {
        set.insert(id);
    }
    set
}

/// The ids below `docs` of which `per_mille` in 1,000 are kept, spread without
/// a pattern.
fn spread(docs: u64, per_mille: u64) -> RoaringTreemap {
    let kept = |id: &u64| (id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) % 1_000 < per_mille;
    set_of((0..docs).filter(kept))
}

/// The heap that putting `set` in a new cache of `budget` bytes, for `keys`
/// different keys of `key_len` bytes, adds to the caller's: what is held at
/// the end, and the most that was held after a put. Checks that the cache
/// gives each set back, and that it reports no less than it holds.
fn fill(
    what: &str,
    budget: usize,
    keys: usize,
    key_len: usize,
    set: impl Fn() -> RoaringTreemap,
) -> (i64, i64) {
    let expected = set();
    let cache = QueryFilterCache::new(budget);
    let before = LIVE.get();
    let mut most = 0;
    for i in 0..keys {
        let key = format!("{i:0>key_len$}");
        drop(cache.put(&key, set()));
        assert_eq!(cache.get(&key).as_deref(), Some(&expected), "{what}: {i}");
        drop(key);
        most = most.max(LIVE.get() - before);
    }
    let held = LIVE.get() - before;

    let usage = cache.stats().memory_usage as i64;
    assert!(usage <= budget as i64, "{what}: {usage} bytes reported");
    assert!(
        held <= usage + SMALLEST_TABLE,
        "{what}: {held} bytes held, {usage} reported"
    );
    (held, most)
}

/// The shapes of the sets that filters give: what they are, how many documents
/// there are, and the set.
fn shapes() -> Vec<(&'static str, RoaringTreemap)> {
    vec![
        ("half of the documents", spread(200_000, 500)),
        ("one document in 100", spread(200_000, 10)),
        // Just over and just under the number of ids from which a container
        // is a bit set.
        ("4,097 in a container", set_of((0..4_097).map(|id| id * 8))),
        ("4,096 in a container", set_of((0..4_096).map(|id| id * 8))),
        ("three documents", set_of([7, 70_000, 199_999].into_iter())),
        ("a range of the documents", set_of(30_000..150_000)),
        ("no document", RoaringTreemap::new()),
    ]
}

/// More sets than fit, of each shape, leave the cache within its budget after
/// every put, and close to it.
#[test]
fn the_cache_stays_within_its_budget() {
    const BUDGET: usize = 1_000_000;
    let mut missed = Vec::new();
    for (what, set) in shapes() {
        for key_len in [24, 2_000] {
            let what = format!("{what}, a key of {key_len} bytes");
            // Twice as many as could fit if a set took what its ids do.
            let each = set.serialized_size() + key_len + 100;
            let keys = 2 * BUDGET / each;
            // Built anew for each key: a clone would have no slack.
            let (held, most) = fill(&what, BUDGET, keys, key_len, || set_of(set.iter()));
            println!("{what}: {held} bytes held, {most} at most");
            if most > BUDGET as i64 || held < BUDGET as i64 * 7 / 10 {
                missed.push(format!("{what}: {held} bytes held, {most} at most"));
            }
        }
    }
    assert!(missed.is_empty(), "budget {BUDGET}: {missed:#?}");
}

/// What the cache reports is not less than it holds for any number of entries,
/// also while they all fit, and for ids past 32 bits.
#[test]
fn the_cache_reports_what_it_holds() {
    let far = |n: u64| set_of((0..n).map(|i| i << 32));
    let several = [1, 2, 11, 12, 40].map(|n| ("ids past 32 bits", far(n)));
    for (what, set) in shapes().into_iter().chain(several) {
        for keys in [1, 2, 3, 4, 7, 8, 14, 15, 29, 57] {
            let what = format!("{keys} sets: {what}");
            fill(&what, 1 << 30, keys, 24, || set_of(set.iter()));
        }
    }
    // A set can be handed over with its ranges compressed, and stays so.
    let ranges = || {
        let mut set = set_of((0..60_000).filter(|id| id % 200 < 100));
        assert!(set.optimize(), "the ranges are compressed");
        set
    };
    fill("compressed ranges", 1 << 30, 57, 24, ranges);
}

/// A set that does not fit in the budget leaves its key and what the account
/// has for an entry, however many documents it has.
#[test]
fn a_set_that_does_not_fit_leaves_only_its_key() {
    const BUDGET: usize = 20_000;
    let set = spread(200_000, 500);
    let cache = QueryFilterCache::new(BUDGET);
    let before = LIVE.get();
    for i in 0..10 {
        let key = format!("filter {i}");
        assert_eq!(*cache.put(&key, set.clone()), set);
        assert!(cache.get(&key).is_none(), "{key}");
    }
    let held = LIVE.get() - before;
    let usage = cache.stats().memory_usage as i64;
    assert!(
        held <= usage + SMALLEST_TABLE,
        "{held} held, {usage} reported"
    );
    assert!(held < 10 * 200, "{held} bytes held for ten keys");
}

/// The same through a reader, whose index sets the budget: a filter that
/// differs on every search, as "newer than an hour ago" does, leaves the heap
/// of the reader within the budget, and a filter that is repeated is served
/// from the cache. A reader without the cache gives the same documents.
#[test]
fn a_reader_keeps_its_filter_results_within_the_budget() {
    const DOCS: i64 = 12_000;
    const FILTERS: i64 = 600;
    const BUDGET: usize = 500_000;
    let index_of = |max_filter_cache_memory: usize| {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let option = FieldOption::Integer(IntegerOption::default());
        let config = InvertedIndexConfig {
            fields: HashMap::from([("n".to_string(), option)]),
            max_filter_cache_memory,
            ..InvertedIndexConfig::default()
        };
        let index = InvertedIndex::create(storage, config).unwrap();
        let mut writer = index.writer().unwrap();
        for n in 0..DOCS {
            let doc = Document::builder().add_integer("n", n).build();
            writer.add_document(doc).unwrap();
            if n == DOCS / 2 {
                writer.commit().unwrap();
            }
        }
        writer.commit().unwrap();
        index
    };
    let (index, uncached) = (index_of(BUDGET), index_of(0));
    let (reader, uncached) = (index.reader().unwrap(), uncached.reader().unwrap());
    let inverted = |reader| -> &InvertedIndexReader {
        let reader: &Arc<dyn LexicalIndexReader> = reader;
        reader.as_any().downcast_ref().unwrap()
    };
    let (reader, uncached) = (inverted(&reader), inverted(&uncached));
    let newer_than = |n: i64| NumericRangeQuery::i64_range("n", Some(n), None);

    // Opens what the two segments keep open for the field.
    reader.matching_doc_ids(&newer_than(DOCS / 2 - 1)).unwrap();
    let before = LIVE.get();
    for n in 0..FILTERS {
        let found = reader.matching_doc_ids(&newer_than(n)).unwrap();
        assert_eq!(found.len(), (DOCS - n) as u64, "newer than {n}");
    }
    let held = LIVE.get() - before;
    let filled = reader.query_cache_stats();
    println!("{held} bytes held, {filled:?}");
    assert!(held <= BUDGET as i64, "{held} bytes in {BUDGET}");
    assert!(filled.memory_usage <= BUDGET);
    assert!(filled.memory_usage > BUDGET * 9 / 10, "the budget is used");

    let last = reader.matching_doc_ids(&newer_than(FILTERS - 1)).unwrap();
    assert_eq!(
        reader.query_cache_stats().hits,
        filled.hits + 1,
        "the last filter is held"
    );
    let again = reader.matching_doc_ids(&newer_than(0)).unwrap();
    assert_eq!(
        reader.query_cache_stats().misses,
        filled.misses + 1,
        "the first is not"
    );
    for (n, found) in [(FILTERS - 1, last), (0, again)] {
        assert_eq!(uncached.matching_doc_ids(&newer_than(n)).unwrap(), found);
    }
    let without = uncached.query_cache_stats();
    assert_eq!((without.hits, without.memory_usage), (0, 0));
}
