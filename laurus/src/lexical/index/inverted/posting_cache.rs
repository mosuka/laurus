//! Posting-list cache (Issue
//! [#612](https://github.com/mosuka/laurus/issues/612)).
//!
//! Without it, every `SegmentReader::postings` opens its posting list again,
//! on every query: it looks the term up in the dictionary, checks the list's
//! directory and what the dictionary says of the list, and reads the list
//! first where the segment is not memory-mapped. [`PostingCache`] keeps each
//! list opened, as a [`BlockPostingList`], per `(field, term)`.
//!
//! It does not keep the blocks that searches decode. It did until Issue
//! #2116: a decoded block takes 1 KB or more to hold what the segment has in
//! a few hundred bytes, and decoding one takes less time than keeping it, so
//! over one large segment the cache made searches slower.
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
//! The cache is bounded by a byte budget, not an entry count: on insert it
//! evicts the least-recently-used entries until back under budget. A list
//! read in place takes a few hundred bytes however long it is, but one of a
//! segment that is not memory-mapped has its encoded bytes on the heap, which
//! can be many megabytes. A list larger than the whole budget is not kept. A
//! budget of `0` disables the cache.
//!
//! The caches of an index's segments share one budget (Issue #2105): each
//! gets a part of it, which changes with the segments of the index.
//!
//! What a search reads once and does not come back to does not belong here:
//! looking a document up by its id reads its list past the cache.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;

use crate::lexical::index::inverted::block_postings::BlockPostingList;
use crate::lexical::index::inverted::byte_lru::ByteLru;

/// The lists a cache holds, by key.
type Lists = ByteLru<Box<str>, Arc<BlockPostingList>>;

/// The heap bytes that caching `list` for `key` takes: those of both, and the
/// list's reference counts.
fn heap_bytes(key: &str, list: &BlockPostingList) -> usize {
    key.len() + 2 * std::mem::size_of::<usize>() + list.heap_bytes()
}

/// A byte-budget LRU cache of opened posting lists, scoped to one
/// [`SegmentReader`](crate::lexical::index::inverted::reader::SegmentReader).
///
/// A [`Mutex`] guards the lists because a lookup updates their recency.
#[derive(Debug)]
pub struct PostingCache {
    /// `None` when disabled (budget 0).
    inner: Option<Mutex<Lists>>,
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
        let inner = (max_bytes > 0).then(|| Mutex::new(ByteLru::new(max_bytes)));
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
    /// this single entry exceeds the whole budget.
    ///
    /// # Arguments
    ///
    /// * `key` - The `"field\u{1}term"` cache key.
    /// * `list` - The list to keep.
    pub fn put(&self, key: String, list: Arc<BlockPostingList>) {
        let Some(inner) = self.inner.as_ref() else {
            return;
        };
        let bytes = heap_bytes(&key, &list);
        let evicted = inner.lock().put(key.into(), list, bytes);
        // Freed here, without the lock.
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

    /// The heap bytes the cache is accounted at.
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

    /// A list of `n` postings.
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
        Arc::new(BlockPostingList::new(blocks))
    }

    /// The bytes that `list` cached for `key` is accounted at.
    fn entry_bytes(key: &str, list: &BlockPostingList) -> usize {
        Lists::OVERHEAD + heap_bytes(key, list)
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
        let cache = PostingCache::new(entry_bytes("big", &big) - 1);
        cache.put("big".to_string(), big);
        assert!(
            cache.get("big").is_none(),
            "entry larger than budget is skipped"
        );
        assert!(cache.is_empty());
    }

    /// Reading a cached list changes neither what it is accounted at nor what
    /// it takes: the blocks an iterator decodes are its own (Issue #2116).
    #[test]
    fn reading_a_list_accounts_nothing() {
        let cache = PostingCache::new(1 << 20);
        cache.put("k".to_string(), list(1000));
        let accounted = cache.bytes();
        let cached = cache.get("k").expect("present");
        assert_eq!(accounted, entry_bytes("k", &cached));
        let mut iter = cached.iter();
        while iter.next().unwrap() {
            iter.positions().unwrap();
        }
        assert_eq!(cache.bytes(), accounted);
        assert_eq!(cache.bytes(), entry_bytes("k", &cached));
    }

    /// A list that left the cache while a search reads it is read to its end.
    #[test]
    fn a_list_outlives_its_place_in_the_cache() {
        let cache = PostingCache::new(1 << 20);
        let mut iters = Vec::new();
        for key in ["replaced", "evicted", "cleared"] {
            cache.put(key.to_string(), list(300));
            let mut iter = cache.get(key).expect("present").iter();
            assert!(iter.next().unwrap());
            iters.push(iter);
        }
        cache.put("replaced".to_string(), list(4));
        cache.resize(2 * entry_bytes("replaced", &list(4)));
        assert!(cache.get("evicted").is_none());
        cache.clear();
        drop(cache);
        for mut iter in iters {
            let mut read = 1;
            while iter.next().unwrap() {
                read += 1;
            }
            assert_eq!(read, 300);
        }
    }

    /// Threads that open and read the same lists, evicting each other's, read
    /// every posting, and leave the account at what the lists still held take.
    #[test]
    fn the_account_is_right_after_threads_have_read() {
        const KEYS: u64 = 24;
        let budget = entry_bytes("k00", &list(300)) * 9;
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
                        for i in 0..1 + k * 25 {
                            assert!(iter.next().unwrap());
                            assert_eq!(iter.doc_id(), i * 3 + 1);
                        }
                        assert!(!iter.next().unwrap());
                    }
                });
            }
        });
        assert!(cache.stats().hits > 0 && cache.stats().misses > 0);
        assert_eq!(cache.len(), 9);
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
