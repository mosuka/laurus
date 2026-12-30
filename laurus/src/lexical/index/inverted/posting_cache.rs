//! Posting-list cache (Issue
//! [#612](https://github.com/mosuka/laurus/issues/612)).
//!
//! Without it, every `SegmentReader::postings` opens its posting list again
//! and decodes the blocks it reaches again, on every query. [`PostingCache`]
//! keeps each list opened, as a shared [`BlockPostingList`], per
//! `(field, term)`, so that a repeated lookup reuses the blocks an earlier
//! one decoded (Issue #589): a list's blocks are decoded as searches reach
//! them, once for every search over the cached list.
//!
//! # Lifetime and key
//!
//! The cache lives on a [`SegmentReader`](crate::lexical::index::inverted::reader::SegmentReader),
//! whose deletions are fixed for its life (a commit that changes them builds
//! a new segment reader, Issue #1423), so caching lists that apply them is
//! sound. The key is `"field\u{1}term"` (the segment is implicit — the cache
//! is per-segment).
//!
//! # Eviction
//!
//! Posting lists range from a few bytes to many megabytes, so the cache is
//! bounded by a byte budget, not an entry count: on insert it evicts the
//! least-recently-used entries until back under budget. A budget of `0`
//! disables the cache.
//!
//! The caches of an index's segments share one budget (Issue #2105): each
//! gets a part of it, which changes with the segments of the index.
//!
//! A cached list grows as searches decode more of its blocks. The iterator
//! that decoded them tells the cache when it is dropped (Issue #2084), which
//! then accounts what the list has grown by and evicts in the same way. So a
//! list that is looked up once is accounted in full too, and the cache is
//! within its budget whenever no search is running; a running search can take
//! it over by what it decodes. A list larger than the whole budget is not
//! kept: it is evicted alone, and the other lists stay.
//!
//! What a search reads once and does not come back to does not belong here:
//! looking a document up by its id reads its list past the cache.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use parking_lot::Mutex;

use crate::lexical::index::inverted::block_postings::BlockPostingList;
use crate::lexical::index::inverted::byte_lru::ByteLru;

/// The lists a cache holds, by key.
type Lists = ByteLru<Arc<str>, Arc<BlockPostingList>>;

/// The heap bytes that caching `list` for `key` takes now: the bytes and the
/// reference counts of both.
fn heap_bytes(key: &str, list: &BlockPostingList) -> usize {
    let counts = 2 * std::mem::size_of::<usize>();
    counts + key.len() + counts + list.heap_bytes()
}

/// Where a cached list is kept: what its iterators account their decoding
/// with. It does not keep the cache alive, which holds the list.
#[derive(Debug)]
pub(crate) struct CacheSlot {
    cache: Weak<Mutex<Lists>>,
    key: Arc<str>,
}

impl CacheSlot {
    /// Account `list`, the slot's list, at the bytes it holds now, and evict
    /// what no longer fits. Does nothing when the cache is gone or no longer
    /// holds the list: it was evicted, or replaced by a search that opened it
    /// at the same time.
    pub(crate) fn account(&self, list: &Arc<BlockPostingList>) {
        if let Some(cache) = self.cache.upgrade() {
            let mut lists = cache.lock();
            // Under the lock, so that of two threads the later one sees all
            // that both have decoded.
            let evicted = lists.reaccount(&*self.key, heap_bytes(&self.key, list), |held| {
                Arc::ptr_eq(held, list)
            });
            // Freed after it (Issue #2105).
            drop(lists);
            drop(evicted);
        }
    }
}

/// A byte-budget LRU cache of opened posting lists, scoped to one
/// [`SegmentReader`](crate::lexical::index::inverted::reader::SegmentReader).
///
/// A [`Mutex`] guards the lists because a lookup updates their recency, and
/// the accounting changes as lists come and grow.
#[derive(Debug)]
pub struct PostingCache {
    /// `None` when disabled (budget 0).
    inner: Option<Arc<Mutex<Lists>>>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl PostingCache {
    /// Create a cache with the given byte budget. `0` disables it (every
    /// [`get`](Self::get) misses and [`put`](Self::put) is a no-op).
    ///
    /// # Arguments
    ///
    /// * `max_bytes` - Soft heap budget for cached posting lists.
    pub fn new(max_bytes: usize) -> Self {
        let inner = (max_bytes > 0).then(|| Arc::new(Mutex::new(ByteLru::new(max_bytes))));
        PostingCache {
            inner,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Change the byte budget to `max_bytes`, evicting the least recently
    /// used entries until the rest fits. With `0`, an enabled cache holds
    /// nothing until it gets a budget again; one created disabled stays so.
    pub(crate) fn resize(&self, max_bytes: usize) {
        if let Some(inner) = self.inner.as_ref() {
            // Freed at the end of the block, without the lock.
            let _evicted = inner.lock().set_max_bytes(max_bytes);
        }
    }

    /// Returns `true` if caching is enabled (created with a budget).
    pub fn is_enabled(&self) -> bool {
        self.inner.is_some()
    }

    /// Look up the list cached for `key`, bumping its recency on a hit.
    /// Records a hit or miss in the statistics.
    ///
    /// # Arguments
    ///
    /// * `key` - The `"field\u{1}term"` cache key.
    pub fn get(&self, key: &str) -> Option<Arc<BlockPostingList>> {
        let hit = self
            .inner
            .as_ref()
            .and_then(|inner| inner.lock().get(key).cloned());
        if hit.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    /// Insert a list for `key`, evicting least-recently-used entries until
    /// back under the byte budget. A no-op when the cache is disabled or when
    /// this single entry exceeds the whole budget. From here on, the list's
    /// iterators tell the cache what they decode.
    ///
    /// # Arguments
    ///
    /// * `key` - The `"field\u{1}term"` cache key.
    /// * `list` - The shared list to keep.
    pub fn put(&self, key: String, list: Arc<BlockPostingList>) {
        let Some(inner) = self.inner.as_ref() else {
            return;
        };
        let bytes = heap_bytes(&key, &list);
        let mut guard = inner.lock();
        // A list that is not kept gets no slot.
        if !guard.fits(bytes) {
            return;
        }
        let key: Arc<str> = key.into();
        // Before another thread can get the list and decode a block of it.
        list.set_cache_slot(CacheSlot {
            cache: Arc::downgrade(inner),
            key: Arc::clone(&key),
        });
        let evicted = guard.put(key, list, bytes);
        // Freed without the lock: a long list has thousands of blocks, and
        // other searches would wait (Issue #2105).
        drop(guard);
        drop(evicted);
    }

    /// Drop every cached list, keeping the statistics.
    pub fn clear(&self) {
        if let Some(inner) = self.inner.as_ref() {
            inner.lock().clear();
        }
    }

    /// Number of cached entries (0 when disabled). For tests / observability.
    pub fn len(&self) -> usize {
        self.inner.as_ref().map_or(0, |inner| inner.lock().len())
    }

    /// Returns `true` if the cache holds no entries (or is disabled).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The heap bytes the cache is accounted at: without what the iterators
    /// still over its lists have decoded.
    pub fn bytes(&self) -> usize {
        self.inner.as_ref().map_or(0, |inner| inner.lock().bytes())
    }

    /// Snapshot of the cache hit / miss counters, the heap the cache takes and
    /// its budget.
    pub fn stats(&self) -> PostingCacheStats {
        let (memory_usage, memory_limit) = self.inner.as_ref().map_or((0, 0), |inner| {
            let lists = inner.lock();
            (lists.bytes(), lists.max_bytes())
        });
        PostingCacheStats {
            memory_usage,
            memory_limit,
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
        }
    }
}

/// Hit / miss counters for a [`PostingCache`], the heap it takes and its
/// budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostingCacheStats {
    /// Number of lookups served from the cache.
    pub hits: u64,
    /// Number of lookups that had to open the list from storage.
    pub misses: u64,
    /// The heap bytes the cache is accounted at, as [`PostingCache::bytes`]
    /// gives them. At most the budget.
    pub memory_usage: usize,
    /// The budget, in heap bytes: this segment's part of what the index's
    /// caches may take (Issue #2105).
    pub memory_limit: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexical::index::inverted::core::posting::{Posting, PostingList};
    use crate::lexical::index::inverted::core::posting_blocks::{EncodeScratch, PostingBlocks};
    use crate::lexical::reader::PostingIterator;
    use bytes::Bytes;

    /// A shared list of `n` postings, nothing decoded yet.
    fn list(n: u64) -> Arc<BlockPostingList> {
        let mut postings = PostingList::new("body:t".to_string());
        for i in 0..n {
            postings.add_posting(Posting::with_positions(i * 3 + 1, vec![0, 2]));
        }
        let mut out = Vec::new();
        postings
            .encode_v5(&mut out, &mut EncodeScratch::default())
            .unwrap();
        let blocks = PostingBlocks::open(Bytes::from(out), u64::MAX).unwrap();
        Arc::new(BlockPostingList::new(blocks, true))
    }

    /// The bytes that `list` cached for `key` is accounted at now.
    fn entry_bytes(key: &str, list: &BlockPostingList) -> usize {
        Lists::OVERHEAD + heap_bytes(key, list)
    }

    /// Walk the whole list, decoding every block and its positions.
    fn decode_all(list: &Arc<BlockPostingList>) {
        let mut iter = list.iter();
        while iter.next().unwrap() {
            iter.positions().unwrap();
        }
    }

    #[test]
    fn put_then_get_returns_the_same_list() {
        let cache = PostingCache::new(1 << 20);
        let cached = list(4);
        cache.put("body\u{1}t".to_string(), Arc::clone(&cached));
        let got = cache.get("body\u{1}t").expect("present");
        assert!(Arc::ptr_eq(&got, &cached));
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().misses, 0);
    }

    #[test]
    fn miss_increments_miss_counter() {
        let cache = PostingCache::new(1 << 20);
        assert!(cache.get("absent").is_none());
        assert_eq!(cache.stats().misses, 1);
    }

    #[test]
    fn capacity_zero_disables_cache() {
        let cache = PostingCache::new(0);
        assert!(!cache.is_enabled());
        cache.put("k".to_string(), list(4));
        assert!(cache.get("k").is_none());
        assert!(cache.is_empty());
    }

    #[test]
    fn byte_budget_evicts_least_recently_used() {
        // Budget fits about 2 lists; a 3rd insert evicts the LRU victim.
        let one = entry_bytes("a", &list(64));
        let cache = PostingCache::new(one * 2 + one / 2);

        cache.put("a".to_string(), list(64));
        cache.put("b".to_string(), list(64));
        // Touch "a" so "b" is the LRU victim.
        assert!(cache.get("a").is_some());
        cache.put("c".to_string(), list(64));

        assert!(cache.get("a").is_some(), "recently used 'a' survives");
        assert!(cache.get("c").is_some(), "just-inserted 'c' survives");
        assert!(cache.get("b").is_none(), "LRU 'b' must be evicted");
    }

    #[test]
    fn oversized_entry_is_not_cached() {
        let big = list(1024);
        let cache = PostingCache::new(big.heap_bytes() / 2);
        cache.put("big".to_string(), big);
        assert!(
            cache.get("big").is_none(),
            "entry larger than budget is skipped"
        );
        assert!(cache.is_empty());
    }

    /// The bytes a cached list of `n` postings takes once wholly decoded.
    fn decoded_bytes(key: &str, n: u64) -> usize {
        let list = list(n);
        decode_all(&list);
        entry_bytes(key, &list)
    }

    /// A list is accounted in full once the iterator that decoded it is
    /// gone, without another lookup of it (Issue #2084).
    #[test]
    fn a_list_read_once_is_accounted_in_full() {
        let cache = PostingCache::new(1 << 20);
        let once = list(1000);
        cache.put("once".to_string(), Arc::clone(&once));
        let undecoded = entry_bytes("once", &once);
        assert_eq!(cache.bytes(), undecoded);

        let mut iter = once.iter();
        while iter.next().unwrap() {
            iter.positions().unwrap();
        }
        assert_eq!(cache.bytes(), undecoded, "the iterator is still there");
        drop(iter);
        assert_eq!(cache.bytes(), entry_bytes("once", &once));
        assert_eq!(cache.bytes(), decoded_bytes("once", 1000));
        assert!(cache.bytes() > undecoded);

        // Reading it again decodes nothing, and accounts nothing twice.
        decode_all(&cache.get("once").expect("present"));
        assert_eq!(cache.bytes(), decoded_bytes("once", 1000));
    }

    /// What two iterators over one list decode is accounted once, whichever
    /// of them goes first.
    #[test]
    fn iterators_over_one_list_account_it_once() {
        for first_goes_first in [true, false] {
            let cache = PostingCache::new(1 << 20);
            let shared = list(1000);
            cache.put("shared".to_string(), Arc::clone(&shared));
            let (mut first, mut second) = (shared.iter(), shared.iter());
            // Block 0 by the first, and block 5 by the second.
            assert!(first.next().unwrap());
            assert!(second.skip_to(5 * 128 * 3 + 1).unwrap());
            if first_goes_first {
                drop(first);
                drop(second);
            } else {
                drop(second);
                drop(first);
            }
            assert_eq!(cache.bytes(), entry_bytes("shared", &shared));
            assert_eq!(cache.len(), 1);
        }
    }

    /// Lists that are each read once fill the cache up to its budget and no
    /// further: the least recently used go first.
    #[test]
    fn lists_read_once_stay_within_the_budget() {
        let one = decoded_bytes("term00", 1);
        let budget = one * 10 + one / 2;
        let cache = PostingCache::new(budget);
        for i in 0..100 {
            let key = format!("term{i:02}");
            let list = list(1);
            cache.put(key, Arc::clone(&list));
            decode_all(&list);
            assert!(cache.bytes() <= budget, "after {} lists", i + 1);
        }
        assert_eq!(cache.len(), 10);
        // The index was made for one more: a list put, but not decoded yet,
        // fits beside the 10.
        let index_of_one = Lists::OVERHEAD - Lists::NODE_BYTES;
        assert_eq!(cache.bytes(), one * 10 + index_of_one);
        for i in 0..100 {
            assert_eq!(
                cache.get(&format!("term{i:02}")).is_some(),
                i >= 90,
                "term{i:02}"
            );
        }
    }

    /// A list that outgrows the whole budget is evicted alone, though it is
    /// the most recently used.
    #[test]
    fn a_list_that_outgrows_the_budget_goes_alone() {
        let grown = list(1000);
        let small = decoded_bytes("small", 4);
        let cache = PostingCache::new(small + entry_bytes("grown", &grown));
        assert!(decoded_bytes("grown", 1000) > small + entry_bytes("grown", &grown));
        let kept = list(4);
        cache.put("small".to_string(), Arc::clone(&kept));
        decode_all(&kept);
        cache.put("grown".to_string(), Arc::clone(&grown));
        assert_eq!(cache.len(), 2);

        decode_all(&grown);
        assert!(cache.get("grown").is_none(), "the outgrown list is evicted");
        assert!(cache.get("small").is_some(), "the other list stays");
        assert_eq!(cache.bytes(), small);
    }

    /// An iterator over a list that the cache no longer holds, because it was
    /// evicted, replaced or cleared away, changes no account.
    #[test]
    fn a_list_the_cache_no_longer_holds_is_not_accounted() {
        // Replaced by another list of the same key.
        let cache = PostingCache::new(1 << 20);
        let (old, new) = (list(1000), list(4));
        cache.put("k".to_string(), Arc::clone(&old));
        cache.put("k".to_string(), Arc::clone(&new));
        let accounted = cache.bytes();
        assert_eq!(accounted, entry_bytes("k", &new));
        decode_all(&old);
        assert_eq!(cache.bytes(), accounted, "after reading the replaced list");
        assert!(Arc::ptr_eq(&cache.get("k").expect("present"), &new));

        // Cleared away.
        cache.clear();
        decode_all(&new);
        assert_eq!(cache.bytes(), 0, "after reading the cleared list");
        assert!(cache.is_empty());

        // Evicted while an iterator is on it.
        let evicted = list(1000);
        let cache = PostingCache::new(entry_bytes("a", &evicted) + 1);
        cache.put("a".to_string(), Arc::clone(&evicted));
        let mut iter = evicted.iter();
        assert!(iter.next().unwrap());
        cache.put("b".to_string(), list(4));
        assert_eq!(cache.len(), 1);
        let accounted = cache.bytes();
        while iter.next().unwrap() {}
        drop(iter);
        assert_eq!(cache.bytes(), accounted, "after reading the evicted list");
        assert!(cache.get("b").is_some());
    }

    /// A list does not keep its cache alive, and can be read after it.
    #[test]
    fn a_list_outlives_its_cache() {
        let cache = PostingCache::new(1 << 20);
        let kept = list(300);
        cache.put("k".to_string(), Arc::clone(&kept));
        let state = Arc::downgrade(cache.inner.as_ref().expect("enabled"));
        let mut iter = kept.iter();
        assert!(iter.next().unwrap());
        drop(cache);
        assert!(state.upgrade().is_none(), "nothing keeps the cache");
        let mut read = 1;
        while iter.next().unwrap() {
            read += 1;
        }
        assert_eq!(read, 300);
    }

    /// Threads that open and read the same lists, evicting each other's,
    /// leave the account at what the lists still held take.
    #[test]
    fn the_account_is_right_after_threads_have_read() {
        const KEYS: u64 = 24;
        let budget = decoded_bytes("k00", 300) * 9;
        let cache = PostingCache::new(budget);
        std::thread::scope(|scope| {
            for t in 0..4u64 {
                let cache = &cache;
                scope.spawn(move || {
                    for round in 0..400u64 {
                        let k = (round * (2 * t + 1) + t) % KEYS;
                        let key = format!("k{k:02}");
                        let read = cache.get(&key).unwrap_or_else(|| {
                            let opened = list(1 + k * 25);
                            cache.put(key, Arc::clone(&opened));
                            opened
                        });
                        let mut iter = read.iter();
                        // Part of the list in some rounds, so that lists grow
                        // while other threads read them.
                        let postings = if round.is_multiple_of(3) { 1 } else { u64::MAX };
                        for _ in 0..postings {
                            if !iter.next().unwrap() {
                                break;
                            }
                        }
                    }
                });
            }
        });
        assert!(cache.stats().hits > 0 && cache.stats().misses > 0);
        assert!(!cache.is_empty());
        let guard = cache.inner.as_ref().expect("enabled").lock();
        let held = guard.recount(|key, list| heap_bytes(key, list));
        assert_eq!(guard.bytes(), held);
        assert!(held <= budget, "{held} bytes in a budget of {budget}");
    }

    /// A cache whose budget changes keeps the most recently used lists that
    /// fit. Without a budget it holds nothing, but takes lists again once it
    /// gets one; a cache created without one stays off (Issue #2105).
    #[test]
    fn a_resized_cache_keeps_what_fits() {
        let one = entry_bytes("a", &list(64));
        let cache = PostingCache::new(one * 4);
        for key in ["a", "b", "c", "d"] {
            cache.put(key.to_string(), list(64));
        }
        assert!(cache.get("a").is_some());
        cache.resize(one * 2);
        let stats = cache.stats();
        assert_eq!((stats.memory_usage, stats.memory_limit), (one * 2, one * 2));
        for (key, kept) in [("a", true), ("b", false), ("c", false), ("d", true)] {
            assert_eq!(cache.get(key).is_some(), kept, "{key}");
        }

        cache.resize(0);
        assert!(cache.is_enabled() && cache.is_empty());
        cache.put("a".to_string(), list(64));
        assert!(cache.is_empty());
        cache.resize(one);
        cache.put("a".to_string(), list(64));
        assert!(cache.get("a").is_some());

        let off = PostingCache::new(0);
        off.resize(one);
        off.put("a".to_string(), list(64));
        assert!(!off.is_enabled() && off.is_empty());
        assert_eq!(off.stats().memory_limit, 0);
    }

    #[test]
    fn clear_drops_every_list() {
        let cache = PostingCache::new(1 << 20);
        cache.put("a".to_string(), list(4));
        cache.put("b".to_string(), list(4));
        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.bytes(), 0);
        assert!(cache.get("a").is_none());
    }
}
