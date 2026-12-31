//! Issue #2101: the heap that a reader's cache of filter results holds, and
//! Issue #2128: the heap that a search takes to read it.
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
use laurus::lexical::core::field::{FieldOption, IntegerOption, TextOption};
use laurus::lexical::index::LexicalIndex;
use laurus::lexical::index::config::InvertedIndexConfig;
use laurus::lexical::index::inverted::InvertedIndex;
use laurus::lexical::index::inverted::query_cache::QueryFilterCache;
use laurus::lexical::index::inverted::reader::InvertedIndexReader;
use laurus::lexical::index::inverted::searcher::InvertedIndexSearcher;
use laurus::lexical::query::Query;
use laurus::lexical::query::boolean::BooleanQuery;
use laurus::lexical::query::collector::{Collector, TopDocsCollector};
use laurus::lexical::query::range::NumericRangeQuery;
use laurus::lexical::query::term::TermQuery;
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

/// An index of `docs` documents in `segments` segments, whose filter cache has
/// `max_filter_cache_memory` bytes. The field `n` of a document is its number,
/// and one in 500 has the word "rare".
fn index_of(docs: i64, segments: i64, max_filter_cache_memory: usize) -> InvertedIndex {
    let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    let fields = HashMap::from([
        ("n".into(), FieldOption::Integer(IntegerOption::default())),
        ("body".into(), FieldOption::Text(TextOption::default())),
    ]);
    let config = InvertedIndexConfig {
        fields,
        max_filter_cache_memory,
        // Only the commits make segments.
        max_buffered_docs: usize::MAX,
        ..InvertedIndexConfig::default()
    };
    let index = InvertedIndex::create(storage, config).unwrap();
    let mut writer = index.writer().unwrap();
    for n in 0..docs {
        let mut doc = Document::builder().add_integer("n", n);
        if n % 500 == 499 {
            doc = doc.add_text("body", "rare");
        }
        writer.add_document(doc.build()).unwrap();
        if (n + 1) % (docs / segments) == 0 {
            writer.commit().unwrap();
        }
    }
    writer.commit().unwrap();
    index
}

/// `reader` as what it is.
fn inverted(reader: &Arc<dyn LexicalIndexReader>) -> &InvertedIndexReader {
    reader.as_any().downcast_ref().unwrap()
}

/// The documents whose number is at least `n`.
fn newer_than(n: i64) -> NumericRangeQuery {
    NumericRangeQuery::i64_range("n", Some(n), None)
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
    let (index, uncached) = (index_of(DOCS, 2, BUDGET), index_of(DOCS, 2, 0));
    let (reader, uncached) = (index.reader().unwrap(), uncached.reader().unwrap());
    let (reader, uncached) = (inverted(&reader), inverted(&uncached));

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

/// Issue #2128: a search takes no more heap for a cached filter that matches
/// 100 times as many documents, whether the filter is alone or beside a word,
/// over one segment and over several. Copying the set took 8 bytes for each
/// document that the filter matches.
#[test]
fn a_search_takes_no_heap_for_the_documents_a_cached_filter_matches() {
    const DOCS: i64 = 12_000;
    const FEW: i64 = 100;
    // One thread searches every segment, so that it counts what they take.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        for segments in [1, 4] {
            let reader = index_of(DOCS, segments, 1 << 20).reader().unwrap();
            assert_eq!(inverted(&reader).segment_readers().len(), segments as usize);
            let searcher = InvertedIndexSearcher::from_arc(Arc::clone(&reader));
            for beside in [None, Some("rare")] {
                // The most heap that a search takes, and its hits.
                let search = |matched: i64| -> (i64, Vec<u64>) {
                    let filter = newer_than(DOCS - matched);
                    // Puts the set in the cache.
                    let set = inverted(&reader).matching_doc_ids(&filter).unwrap();
                    assert_eq!(set.len(), matched as u64);
                    let mut query = BooleanQuery::new();
                    query.add_filter(Box::new(filter));
                    if let Some(word) = beside {
                        query.add_must(Box::new(TermQuery::new("body", word)));
                    }
                    let mut last = (0, Vec::new());
                    // The first search opens what the reader keeps open.
                    for _ in 0..2 {
                        let query: Box<dyn Query> = Box::new(query.clone());
                        let before = LIVE.get();
                        PEAK.set(before);
                        let collector = TopDocsCollector::new(10);
                        let found = searcher.search_with_collector(query, collector).unwrap();
                        let taken = PEAK.get() - before;
                        let hits = found.results().iter().map(|hit| hit.doc_id).collect();
                        last = (taken, hits);
                    }
                    last
                };
                let what = format!("{segments} segments, beside {beside:?}");
                let hits = inverted(&reader).query_cache_stats().hits;
                let (few, few_hits) = search(FEW);
                let (many, many_hits) = search(100 * FEW);
                println!("{what}: {few} bytes for {FEW} documents, {many} for 100 times");
                assert!(!few_hits.is_empty(), "{what}");
                assert_eq!(many_hits.len(), 10, "{what}");
                assert!(
                    inverted(&reader).query_cache_stats().hits >= hits + 4,
                    "{what}: the searches read the cache"
                );
                assert!(
                    many <= few + 1_000,
                    "{what}: {few} bytes for {FEW} documents, {many} for 100 times"
                );
            }
        }
    });
}
