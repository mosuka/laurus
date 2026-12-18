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
//! least-recently-used entries until back under budget. A cached list grows
//! as searches decode more of its blocks, so a hit accounts what it has
//! grown by and evicts in the same way; a list that has outgrown the whole
//! budget is evicted then. An entry larger than the whole budget is not
//! cached. A budget of `0` disables the cache.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use lru::LruCache;
use parking_lot::Mutex;

use crate::lexical::index::inverted::block_postings::BlockPostingList;

/// A cached list, with the bytes it was last accounted at.
#[derive(Debug)]
struct Entry {
    list: Arc<BlockPostingList>,
    accounted: usize,
}

/// Mutable cache state guarded by the [`PostingCache`] mutex.
#[derive(Debug)]
struct PostingCacheInner {
    /// Unbounded LRU; eviction is driven by `cur_bytes` against `max_bytes`.
    lru: LruCache<String, Entry>,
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
}

/// A byte-budget LRU cache of opened posting lists, scoped to one
/// [`SegmentReader`](crate::lexical::index::inverted::reader::SegmentReader).
///
/// A [`Mutex`] guards the state because [`LruCache::get`] takes `&mut self` to
/// update recency and the byte accounting mutates on every insert and hit.
#[derive(Debug)]
pub struct PostingCache {
    /// `None` when disabled (budget 0).
    inner: Option<Mutex<PostingCacheInner>>,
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
            Mutex::new(PostingCacheInner {
                lru: LruCache::unbounded(),
                cur_bytes: 0,
                max_bytes,
            })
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

    /// Look up the list cached for `key`, bumping its recency on a hit and
    /// accounting what it has grown by since it was last accounted. Records
    /// a hit or miss in the statistics.
    ///
    /// # Arguments
    ///
    /// * `key` - The `"field\u{1}term"` cache key.
    pub fn get(&self, key: &str) -> Option<Arc<BlockPostingList>> {
        let hit = self.inner.as_ref().and_then(|inner| {
            let mut guard = inner.lock();
            let entry = guard.lru.get_mut(key)?;
            let list = Arc::clone(&entry.list);
            let now = list.heap_bytes();
            let grown = now.saturating_sub(entry.accounted);
            entry.accounted = now;
            if grown > 0 {
                guard.cur_bytes += grown;
                // The caller holds the list, so evicting it is harmless.
                guard.evict();
            }
            Some(list)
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
    /// this single entry exceeds the whole budget.
    ///
    /// # Arguments
    ///
    /// * `key` - The `"field\u{1}term"` cache key.
    /// * `list` - The shared list to keep.
    pub fn put(&self, key: String, list: Arc<BlockPostingList>) {
        let Some(inner) = self.inner.as_ref() else {
            return;
        };
        let size = list.heap_bytes();
        let mut guard = inner.lock();
        // A single list bigger than the whole budget is not cached — caching it
        // would evict everything else and still not fit.
        if size > guard.max_bytes {
            return;
        }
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

    /// The bytes the cached entries were last accounted at.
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
        let one = list(64).heap_bytes();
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

    /// A hit accounts the blocks decoded since the list was last accounted,
    /// and evicts what no longer fits, the growing list included.
    #[test]
    fn a_hit_accounts_what_the_list_has_grown_by() {
        let small = list(4);
        let grown = list(1000);
        let empty_size = grown.heap_bytes();
        // Room for the undecoded list and the small one, not for the
        // decoded list.
        let cache = PostingCache::new(empty_size + small.heap_bytes() + 64);
        cache.put("small".to_string(), small);
        cache.put("grown".to_string(), Arc::clone(&grown));
        assert_eq!(cache.bytes(), empty_size + list(4).heap_bytes());

        decode_all(&grown);
        assert!(grown.heap_bytes() > empty_size);
        // The hit sees the growth: the LRU entry goes first, then the
        // grown list, which no longer fits on its own.
        assert!(cache.get("grown").is_some(), "the caller still gets it");
        assert!(cache.get("small").is_none(), "LRU 'small' is evicted");
        assert!(cache.get("grown").is_none(), "the outgrown list is evicted");
        assert_eq!(cache.bytes(), 0);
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
