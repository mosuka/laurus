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

use lru::LruCache;
use parking_lot::Mutex;

use crate::lexical::index::inverted::block_postings::BlockPostingList;

/// A cached list, with the bytes it was last accounted at.
#[derive(Debug)]
struct Entry {
    list: Arc<BlockPostingList>,
    accounted: usize,
}

/// What an entry takes besides its list and the bytes of its key: the
/// reference counts of the two [`Arc`]s, its node in the LRU, with two links,
/// and its place in the LRU's index, two pointers and a control byte. The
/// index is a hash table, which grows when 7/8 of it is taken, by entries and
/// by the marks that removed entries leave. It doubles then if the entries
/// alone are more than half of that, so it can be as little as 7/32 full.
const ENTRY_OVERHEAD: usize = {
    let word = std::mem::size_of::<usize>();
    let counts = 2 * 2 * word;
    let node = std::mem::size_of::<(Arc<str>, Entry)>() + 2 * word;
    let index = (2 * word + 1) * 32 / 7;
    counts + node + index
};

/// The heap bytes that caching `list` for `key` takes now.
fn entry_bytes(key: &str, list: &BlockPostingList) -> usize {
    ENTRY_OVERHEAD + key.len() + list.heap_bytes()
}

/// Where a cached list is kept: what its iterators account their decoding
/// with. It does not keep the cache alive, which holds the list.
#[derive(Debug)]
pub(crate) struct CacheSlot {
    cache: Weak<Mutex<PostingCacheInner>>,
    key: Arc<str>,
}

impl CacheSlot {
    /// Account `list`, the slot's list, at the bytes it holds now. Does
    /// nothing when the cache is gone or no longer holds the list.
    pub(crate) fn account(&self, list: &Arc<BlockPostingList>) {
        if let Some(cache) = self.cache.upgrade() {
            cache.lock().account(&self.key, list);
        }
    }
}

/// Mutable cache state guarded by the [`PostingCache`] mutex.
#[derive(Debug)]
struct PostingCacheInner {
    /// Unbounded LRU; eviction is driven by `cur_bytes` against `max_bytes`.
    lru: LruCache<Arc<str>, Entry>,
    /// Sum of `accounted` over the cached entries.
    cur_bytes: usize,
    /// Soft byte budget. Eviction runs until `cur_bytes <= max_bytes`.
    max_bytes: usize,
}

impl PostingCacheInner {
    /// Evict least-recently-used entries until back under budget.
    fn evict(&mut self) {
        while self.cur_bytes > self.max_bytes {
            match self.lru.pop_lru() {
                Some((_, evicted)) => {
                    self.cur_bytes = self.cur_bytes.saturating_sub(evicted.accounted);
                }
                None => break,
            }
        }
    }

    /// Account the entry of `key` at the bytes it takes now, and evict what
    /// no longer fits: that entry alone when it takes more than the whole
    /// budget. Does nothing when the entry holds another list than `list`,
    /// which was evicted, or replaced by a search that opened it at the same
    /// time.
    fn account(&mut self, key: &str, list: &Arc<BlockPostingList>) {
        let Some(entry) = self.lru.peek_mut(key) else {
            return;
        };
        if !Arc::ptr_eq(&entry.list, list) {
            return;
        }
        let now = entry_bytes(key, list);
        let before = std::mem::replace(&mut entry.accounted, now);
        self.cur_bytes = self.cur_bytes.saturating_sub(before);
        if now > self.max_bytes {
            self.lru.pop(key);
            return;
        }
        self.cur_bytes += now;
        self.evict();
    }
}

/// A byte-budget LRU cache of opened posting lists, scoped to one
/// [`SegmentReader`](crate::lexical::index::inverted::reader::SegmentReader).
///
/// A [`Mutex`] guards the state because [`LruCache::get`] takes `&mut self` to
/// update recency and the byte accounting mutates as lists come and grow.
#[derive(Debug)]
pub struct PostingCache {
    /// `None` when disabled (budget 0).
    inner: Option<Arc<Mutex<PostingCacheInner>>>,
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
        let inner = (max_bytes > 0).then(|| {
            Arc::new(Mutex::new(PostingCacheInner {
                lru: LruCache::unbounded(),
                cur_bytes: 0,
                max_bytes,
            }))
        });
        PostingCache {
            inner,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Returns `true` if caching is enabled (budget was non-zero).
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
        let hit = self.inner.as_ref().and_then(|inner| {
            let mut guard = inner.lock();
            guard.lru.get(key).map(|entry| Arc::clone(&entry.list))
        });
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
        let size = entry_bytes(&key, &list);
        let mut guard = inner.lock();
        // A single list bigger than the whole budget is not cached — caching it
        // would evict everything else and still not fit.
        if size > guard.max_bytes {
            return;
        }
        let key: Arc<str> = key.into();
        // Before another thread can get the list and decode a block of it.
        list.set_cache_slot(CacheSlot {
            cache: Arc::downgrade(inner),
            key: Arc::clone(&key),
        });
        let entry = Entry {
            list,
            accounted: size,
        };
        if let Some(old) = guard.lru.put(key, entry) {
            guard.cur_bytes = guard.cur_bytes.saturating_sub(old.accounted);
        }
        guard.cur_bytes += size;
        // The just-inserted entry is the MRU, and `size <= max_bytes`, so it
        // is never the one evicted.
        guard.evict();
    }

    /// Drop every cached list, keeping the statistics.
    pub fn clear(&self) {
        if let Some(inner) = self.inner.as_ref() {
            let mut guard = inner.lock();
            guard.lru.clear();
            guard.cur_bytes = 0;
        }
    }

    /// Number of cached entries (0 when disabled). For tests / observability.
    pub fn len(&self) -> usize {
        self.inner
            .as_ref()
            .map_or(0, |inner| inner.lock().lru.len())
    }

    /// Returns `true` if the cache holds no entries (or is disabled).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The heap bytes the cached entries take, as last accounted: without
    /// what the iterators still over them have decoded.
    pub fn bytes(&self) -> usize {
        self.inner
            .as_ref()
            .map_or(0, |inner| inner.lock().cur_bytes)
    }

    /// Snapshot of the cache hit / miss counters.
    pub fn stats(&self) -> PostingCacheStats {
        PostingCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
        }
    }
}

/// Hit / miss counters for a [`PostingCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostingCacheStats {
    /// Number of lookups served from the cache.
    pub hits: u64,
    /// Number of lookups that had to open the list from storage.
    pub misses: u64,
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
        assert_eq!(cache.bytes(), one * 10);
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
        let held: usize = guard
            .lru
            .iter()
            .map(|(key, entry)| entry_bytes(key, &entry.list))
            .sum();
        assert_eq!(guard.cur_bytes, held);
        assert!(held <= budget, "{held} bytes in a budget of {budget}");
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
