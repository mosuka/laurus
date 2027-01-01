//! Snapshot-scoped query / filter result cache (Issue
//! [#578](https://github.com/mosuka/laurus/issues/578)).
//!
//! Filter clauses (tenancy, category, status flags, …) are frequently reused
//! across many search requests, yet each request re-decodes every posting list
//! to re-evaluate them. [`QueryFilterCache`] memoises the **set of document
//! ids** a query matches so a repeated filter becomes a single map probe plus
//! an [`Arc`] clone instead of a full posting walk.
//!
//! # Lifetime and invalidation
//!
//! The cache lives on
//! [`InvertedIndexReader`](crate::lexical::index::inverted::reader::InvertedIndexReader),
//! which is rebuilt on every `commit()` / `optimize()` / `refresh()` (the
//! cached searcher in [`LexicalStore`](crate::lexical::store::LexicalStore) is
//! dropped). Each reader is therefore a point-in-time snapshot and its cache
//! requires **no explicit invalidation** — when the index changes, a fresh
//! reader starts with an empty cache. This mirrors Lucene's per-reader cache
//! model.
//!
//! # What is safe to cache
//!
//! Entries are keyed by [`Query::cache_key`](crate::lexical::query::Query::cache_key),
//! which returns `Some(key)` only for queries whose matched set is canonically
//! identified by the key (and `None` otherwise, bypassing the cache). The
//! cached set is **score-independent**, so it is sound for filters and counts.
//!
//! # Budget
//!
//! A set takes up to a bit for each document of the index, so a number of
//! entries does not bound the cache: it is bounded by the heap bytes of its
//! keys and sets instead (Issue
//! [#2101](https://github.com/mosuka/laurus/issues/2101)). A set is copied
//! before it is cached, which leaves out the slack it was built with.
//!
//! A set larger than the whole budget is not cached, and evicts nothing. Its
//! key stays, marked, so that the searches after it do not compute the set over
//! the whole index only to drop it: each segment matches the filter on its own
//! documents instead, as it does when the cache is disabled. The mark is an
//! entry like the others, of the size of its key. A key that does not fit in
//! the budget by itself is treated as marked.
//!
//! # Concurrent misses
//!
//! The segments of a fanned-out search ask for a filter's set in parallel,
//! and on a fresh snapshot they all miss at once (Issue
//! [#1884](https://github.com/mosuka/laurus/issues/1884)).
//! The cache lets the first of them claim the key and compute the set over
//! the whole index (`lookup_or_claim`); the others, which find the key
//! claimed, match the filter on their own segment without waiting for the
//! set. No caller waits for another, so a claim never blocks a rayon worker
//! on a set that the same worker might be asked to compute.
//!
//! A filter nested in another filter's query has a key of its own. A segment
//! that matches the outer filter itself may claim the nested one; the caller
//! computing the outer set then finds the nested key claimed and matches the
//! nested filter over the whole index without the cache.
//!
//! # One lookup per search
//!
//! Every lookup takes the cache's lock, which all searches share. The segments
//! of a fanned-out search each need the filter's set, so each search keeps the
//! sets it found in a `SearchFilters` of its own, which takes no lock to
//! read, and asks the cache for a set once (Issue
//! [#2131](https://github.com/mosuka/laurus/issues/2131)).

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use roaring::RoaringTreemap;

use crate::engine::interrupt::{Interrupt, Site};
use crate::error::Result;
use crate::lexical::index::inverted::byte_lru::ByteLru;
use crate::lexical::query::matcher::Matcher;

/// Drain a fully-constructed matcher into a [`RoaringTreemap`] of document ids.
///
/// Shared by the reader's cache-backed
/// [`matching_doc_ids`](crate::lexical::index::inverted::reader::InvertedIndexReader::matching_doc_ids)
/// and the searcher's uncached fallback so the matcher-iteration protocol lives
/// in one place. Mirrors the searcher's scoring loop: the matcher is
/// pre-positioned at its first match, so `doc_id` is read before each `next`,
/// and `u64::MAX` marks exhaustion. Deleted documents are already filtered at
/// the posting-iterator level, so they never appear here.
///
/// # Arguments
///
/// * `matcher` - A matcher positioned at its first match (as returned by
///   [`Query::matcher`](crate::lexical::query::Query::matcher)).
///
/// # Returns
///
/// The set of document ids the matcher yields.
///
/// # Errors
///
/// Returns the matcher's error, or the thread's current interrupt's, which
/// is checked at the first document and every
/// [`CHECK_INTERVAL`](crate::engine::interrupt::CHECK_INTERVAL) after it
/// (Issue #1965). A set that stops early is not cached.
pub(crate) fn drain_matcher(mut matcher: Box<dyn Matcher>) -> Result<RoaringTreemap> {
    let mut bitmap = RoaringTreemap::new();
    let mut read: u64 = 0;
    while !matcher.is_exhausted() {
        Interrupt::check_current_every(Site::Filter, read)?;
        read = read.wrapping_add(1);
        let doc_id = matcher.doc_id();
        if doc_id == u64::MAX {
            break;
        }
        bitmap.insert(doc_id);
        if !matcher.next()? {
            break;
        }
    }
    Ok(bitmap)
}

/// The documents a filter matches in one reader snapshot, and how many of them
/// each segment holds live (Issue #2128).
///
/// Neither the set nor the segments of a snapshot change, so each count is
/// taken once, by the first search that needs it, and kept with the set.
#[derive(Debug)]
pub(crate) struct CachedFilter {
    /// The documents of the whole index.
    docs: Arc<RoaringTreemap>,
    /// The count of each segment, by its position in the reader, or
    /// [`Self::NOT_COUNTED`].
    counts: Box<[AtomicU64]>,
}

impl CachedFilter {
    /// The count of a segment whose documents were not counted yet. No segment
    /// holds as many: a doc id is less than it.
    const NOT_COUNTED: u64 = u64::MAX;

    /// The filter that matches `docs` in an index of `segments` segments, none
    /// of which was counted.
    pub(crate) fn new(docs: Arc<RoaringTreemap>, segments: usize) -> Self {
        let counts = (0..segments).map(|_| AtomicU64::new(Self::NOT_COUNTED));
        CachedFilter {
            docs,
            counts: counts.collect(),
        }
    }

    /// The documents of the whole index.
    pub(crate) fn docs(&self) -> &Arc<RoaringTreemap> {
        &self.docs
    }

    /// How many of the documents the segment at `position` holds live, which
    /// `count` counts when no caller did before.
    ///
    /// Callers that find no count at the same time each count, and find the
    /// same: none waits for another. Returns `None` when `count` does, after
    /// which the next caller counts.
    pub(crate) fn count_in(
        &self,
        position: usize,
        count: impl FnOnce() -> Option<u64>,
    ) -> Option<u64> {
        let kept = &self.counts[position];
        let known = kept.load(Ordering::Relaxed);
        if known != Self::NOT_COUNTED {
            return Some(known);
        }
        let counted = count()?;
        kept.store(counted, Ordering::Relaxed);
        Some(counted)
    }

    /// The heap bytes that the filter of a copy of `docs` takes, shared, in an
    /// index of `segments` segments.
    fn shared_bytes(docs: &RoaringTreemap, segments: usize) -> usize {
        let counts = 2 * std::mem::size_of::<usize>();
        counts
            + std::mem::size_of::<Self>()
            + segments * std::mem::size_of::<AtomicU64>()
            + shared_copy_bytes(docs)
    }
}

/// An LRU cache mapping a query's canonical cache key to the set of document
/// ids it matches within one reader snapshot, bounded by the heap bytes it
/// takes (Issue #2101).
///
/// A [`Mutex`] (not an `RwLock`) guards the map because a lookup updates the
/// recency of the entry; critical sections are a single map probe plus an
/// [`Arc`] clone, and dropping the sets that a new one evicts. The same lock
/// guards the keys whose sets are being computed (Issue #1884). When the
/// configured budget is zero the cache is disabled and every operation is a
/// no-op.
#[derive(Debug)]
pub struct QueryFilterCache {
    /// The map and the claimed keys, or `None` when caching is disabled
    /// (budget 0).
    inner: Option<Mutex<CacheState>>,
    /// The number of segments of the snapshot, whose counts are kept with each
    /// set (Issue #2128).
    segments: usize,
    /// Number of lookups that returned a cached set.
    hits: AtomicU64,
    /// Number of lookups that missed (including lookups while disabled).
    misses: AtomicU64,
}

impl QueryFilterCache {
    /// Create a cache that takes up to `max_bytes` of heap.
    ///
    /// A budget of `0` disables the cache: [`get`](Self::get) always misses
    /// and [`put`](Self::put) holds nothing, so callers always compute fresh.
    ///
    /// The map starts empty and grows with the entries it holds; none of the
    /// budget is reserved up front (Issue #1431), so building a reader costs
    /// the same for any budget.
    ///
    /// # Arguments
    ///
    /// * `max_bytes` - The budget, in heap bytes, of the keys and their doc-id
    ///   sets. The least recently used entries are evicted to stay within it.
    pub fn new(max_bytes: usize) -> Self {
        let inner = (max_bytes > 0).then(|| {
            Mutex::new(CacheState {
                sets: ByteLru::new(max_bytes),
                claimed: HashSet::new(),
            })
        });
        QueryFilterCache {
            inner,
            segments: 0,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// The cache for a snapshot of `segments` segments: it keeps with each set
    /// how many of its documents each of them holds (Issue #2128).
    pub(crate) fn with_segments(mut self, segments: usize) -> Self {
        self.segments = segments;
        self
    }

    /// Returns `true` if caching is enabled (budget was non-zero).
    pub fn is_enabled(&self) -> bool {
        self.inner.is_some()
    }

    /// Look up the doc-id set cached for `key`, bumping its recency on a hit.
    ///
    /// Records a hit or miss in the cache statistics. Returns `None` when the
    /// key is absent, its set does not fit in the budget, or the cache is
    /// disabled; the cloned [`Arc`] on a hit is a refcount bump, not a copy of
    /// the bitmap.
    ///
    /// # Arguments
    ///
    /// * `key` - The query's canonical cache key.
    ///
    /// # Returns
    ///
    /// `Some(set)` on a hit, `None` on a miss.
    pub fn get(&self, key: &str) -> Option<Arc<RoaringTreemap>> {
        let hit = self
            .inner
            .as_ref()
            .and_then(|inner| inner.lock().sets.get(key).cloned().flatten())
            .map(|filter| Arc::clone(filter.docs()));
        if hit.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    /// The filter of the cached set of `key`, for a caller that does without
    /// it when it is not cached (Issue #2131), and then most often goes on to
    /// [`Self::lookup_or_claim`]: a hit is counted, a miss is not.
    pub(crate) fn find(&self, key: &str) -> Option<Arc<CachedFilter>> {
        let inner = self.inner.as_ref()?;
        let filter = inner.lock().sets.get(key).cloned().flatten()?;
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(filter)
    }

    /// Cache the doc-id set of `key`, evicting the least recently used entries
    /// until the cache is back within its budget. A set larger than the whole
    /// budget is not cached (Issue #2101); nothing is when the cache is
    /// disabled.
    ///
    /// # Arguments
    ///
    /// * `key` - The query's canonical cache key.
    /// * `set` - The set of matching document ids for this snapshot.
    ///
    /// # Returns
    ///
    /// The set, shared with the cache if it was cached.
    pub fn put(&self, key: &str, set: RoaringTreemap) -> Arc<RoaringTreemap> {
        match &self.inner {
            Some(state) => Arc::clone(hold(state, key, set, self.segments).docs()),
            None => Arc::new(set),
        }
    }

    /// Look `key` up, or claim it for the caller to compute when no other
    /// caller has claimed it (Issue #1884).
    ///
    /// In one lock, this returns the cached set, or claims the key, or finds
    /// it claimed. The caller that claims it computes the set and puts it
    /// through the claim; the claim releases the key when it is dropped,
    /// whether or not a set was put, so a failed computation leaves the key
    /// to the next caller. A caller that finds the key claimed does not wait
    /// for the set: it computes what it needs without the cache. So does a
    /// caller whose key has a set that does not fit in the budget, or does not
    /// fit by itself (Issue #2101): it is not given a claim, and computes
    /// nothing for the cache.
    /// Records a hit or a miss as [`get`](Self::get) does: all but a cached
    /// set are misses.
    ///
    /// # Arguments
    ///
    /// * `key` - The query's canonical cache key.
    ///
    /// # Returns
    ///
    /// [`Lookup::Hit`] with the cached set, [`Lookup::Claimed`] with the
    /// caller's claim, or [`Lookup::Unavailable`] when another caller holds
    /// the claim, the set does not fit, or the cache is disabled, so no set
    /// will be put for this caller.
    pub(crate) fn lookup_or_claim(&self, key: &str) -> Lookup<'_> {
        let Some(inner) = self.inner.as_ref() else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return Lookup::Unavailable;
        };
        let mut state = inner.lock();
        let held = state.sets.get(key).cloned();
        if let Some(Some(filter)) = held {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Lookup::Hit(filter);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        // A key that does not fit could not be marked either: every search
        // would compute the set only to drop it.
        let too_large = held.is_some() || !state.sets.fits(key.len());
        if !too_large && state.claimed.insert(key.to_string()) {
            Lookup::Claimed(FillClaim {
                state: inner,
                key: key.to_string(),
                segments: self.segments,
            })
        } else {
            Lookup::Unavailable
        }
    }

    /// Number of entries currently held (0 when disabled): the cached sets,
    /// and the keys whose sets do not fit in the budget.
    pub fn len(&self) -> usize {
        self.inner
            .as_ref()
            .map_or(0, |inner| inner.lock().sets.len())
    }

    /// Returns `true` if the cache holds no entries (or is disabled).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Snapshot of the cache hit / miss counters and of the heap it takes.
    pub fn stats(&self) -> QueryFilterCacheStats {
        QueryFilterCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            memory_usage: self
                .inner
                .as_ref()
                .map_or(0, |inner| inner.lock().sets.bytes()),
        }
    }
}

/// The heap bytes that a copy of `set` takes, shared. A copy has no slack, so
/// the number of containers, which each hold the ids that share their upper
/// 48 bits, and what is in them tell it.
fn shared_copy_bytes(set: &RoaringTreemap) -> usize {
    /// What a bitmap of up to 2^32 ids takes besides its containers: a node of
    /// the map that holds the bitmaps. A node has room for several.
    const BITMAP: usize = 320;
    /// What a container takes besides its ids.
    const CONTAINER: usize = 40;
    /// The ids of a container that holds more than 4,096: a bit for each of
    /// the 65,536 it can hold.
    const BIT_SET: usize = 8192;

    let bitmaps: usize = set
        .bitmaps()
        .map(|(_, bitmap)| {
            let held = bitmap.statistics();
            BITMAP
                + held.n_containers as usize * CONTAINER
                + held.n_bitset_containers as usize * BIT_SET
                + held.n_values_array_containers as usize * std::mem::size_of::<u16>()
                + held.n_bytes_run_containers as usize
        })
        .sum();
    let counts = 2 * std::mem::size_of::<usize>();
    counts + std::mem::size_of::<RoaringTreemap>() + bitmaps
}

/// Hold `set` for `key` in the cache behind `state`, or, when it does not fit
/// in the budget, only that it does not.
///
/// # Returns
///
/// The filter of the set in an index of `segments` segments, shared with the
/// cache if the cache holds it.
fn hold(
    state: &Mutex<CacheState>,
    key: &str,
    set: RoaringTreemap,
    segments: usize,
) -> Arc<CachedFilter> {
    let bytes = key.len() + CachedFilter::shared_bytes(&set, segments);
    let fits = state.lock().sets.fits(bytes);
    // Copied outside the lock: the set of a large index takes megabytes.
    let set = Arc::new(if fits { set.clone() } else { set });
    let filter = Arc::new(CachedFilter::new(set, segments));
    let (held, bytes) = if fits {
        (Some(Arc::clone(&filter)), bytes)
    } else {
        (None, key.len())
    };
    // Freed when this returns, without the lock.
    let _evicted = state.lock().sets.put(key.into(), held, bytes);
    filter
}

/// The cached sets that one search found, by the keys of their queries, for
/// its segments to share (Issue #2131).
///
/// Every segment of a fanned-out search needs a filter's set, and a lookup in
/// the [`QueryFilterCache`] takes the lock that all searches share: over many
/// small segments, the searches waited for it longer than they searched.
///
/// A segment that needs a set which no other has found yet asks the cache, so
/// that segments that begin at once each do. A set that the cache does not
/// give, as while another caller computes it, is not kept: the next segment
/// asks again.
#[derive(Debug, Default)]
pub(crate) struct SearchFilters {
    /// The sets found, in the first slots. More than a query is expected to
    /// have filters; the set of one that finds no slot is looked up in the
    /// cache by each segment.
    found: [OnceLock<(String, Arc<CachedFilter>)>; 4],
    /// Whether a set that only a cached one would do for was not cached, or
    /// held too few documents ([`OnMiss::LeaveFew`]): the segments after the
    /// one that asked for it do not ask again.
    missed: AtomicBool,
}

/// What a caller that needs a filter's set does when it is not cached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OnMiss {
    /// Compute the set and cache it, unless another caller does.
    Compute,
    /// Do without the set (Issue #2131).
    Leave,
    /// Do without the set, also when it is cached but holds at most half of
    /// the index's documents (Issue #2131).
    LeaveFew,
}

impl SearchFilters {
    /// The set found for `key`, if any.
    pub(crate) fn get(&self, key: &str) -> Option<&Arc<CachedFilter>> {
        let mut found = self.found.iter().map_while(OnceLock::get);
        found.find_map(|(kept, filter)| (kept == key).then_some(filter))
    }

    /// Whether [`Self::miss`] was told of a set.
    pub(crate) fn missed(&self) -> bool {
        self.missed.load(Ordering::Relaxed)
    }

    /// Tell the other segments that a set was not cached, or held too few
    /// documents.
    pub(crate) fn miss(&self) {
        self.missed.store(true, Ordering::Relaxed);
    }

    /// Keep `filter`, the set of `key`, unless it is kept already or no slot
    /// is left.
    pub(crate) fn keep(&self, key: String, filter: Arc<CachedFilter>) {
        let mut entry = (key, filter);
        for slot in &self.found {
            match slot.set(entry) {
                Ok(()) => return,
                Err(refused) => entry = refused,
            }
            // Segments that began at once found the same set: only one of them
            // may take a slot, or none is left for the other filters.
            if slot.get().is_some_and(|(kept, _)| *kept == entry.0) {
                return;
            }
        }
    }
}

/// What a [`QueryFilterCache`] guards: the cached sets, and the keys whose
/// sets a caller has claimed to compute.
#[derive(Debug)]
struct CacheState {
    /// The cached sets by key; `None` for a key whose set does not fit in the
    /// budget.
    sets: ByteLru<Box<str>, Option<Arc<CachedFilter>>>,
    /// The keys claimed through [`QueryFilterCache::lookup_or_claim`] and not
    /// yet released.
    claimed: HashSet<String>,
}

/// What [`QueryFilterCache::lookup_or_claim`] found for a key.
pub(crate) enum Lookup<'a> {
    /// The filter of the cached set.
    Hit(Arc<CachedFilter>),
    /// No set, and the key was free: the caller computes the set and puts it
    /// through the claim.
    Claimed(FillClaim<'a>),
    /// No set, and none will be put for this caller: another caller holds
    /// the key's claim, the set does not fit in the budget, or the cache is
    /// disabled.
    Unavailable,
}

/// A caller's claim to compute a key's set, from
/// [`QueryFilterCache::lookup_or_claim`]. Dropping it releases the key, after
/// [`Self::put`] or without it.
pub(crate) struct FillClaim<'a> {
    /// The state of the cache that holds the claim.
    state: &'a Mutex<CacheState>,
    /// The claimed key.
    key: String,
    /// The number of segments that the filter has a count of.
    segments: usize,
}

impl FillClaim<'_> {
    /// Cache `set` as the key's set, as [`QueryFilterCache::put`] does, then
    /// release the key.
    ///
    /// The set, or that it does not fit, is in the map before the key is
    /// released, so a caller that looks the key up in between finds it there
    /// instead of claiming the key again.
    ///
    /// # Arguments
    ///
    /// * `set` - The set of matching document ids for this snapshot.
    ///
    /// # Returns
    ///
    /// The set's filter, shared with the cache if it was cached.
    pub(crate) fn put(self, set: RoaringTreemap) -> Arc<CachedFilter> {
        hold(self.state, &self.key, set, self.segments)
    }
}

impl Drop for FillClaim<'_> {
    fn drop(&mut self) {
        self.state.lock().claimed.remove(&self.key);
    }
}

/// Hit / miss counters for a [`QueryFilterCache`], and the heap it takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueryFilterCacheStats {
    /// Number of lookups served from the cache.
    pub hits: u64,
    /// Number of lookups that found no cached set: the caller computed the
    /// result, or matched without the cache while another caller computed
    /// the set, or because the set does not fit in the budget.
    pub misses: u64,
    /// The heap bytes the entries are accounted at (Issue #2101): what they
    /// take, or somewhat more, since the cache's index is counted at the
    /// emptiest it gets. At most the budget.
    pub memory_usage: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A budget that holds every set of the tests that do not fill the cache.
    const BUDGET: usize = 1 << 20;

    fn set(ids: &[u64]) -> RoaringTreemap {
        ids.iter().copied().collect()
    }

    /// What an entry for `key` is accounted at whose filter takes `bytes`.
    fn entry(key: &str, bytes: usize) -> usize {
        ByteLru::<Box<str>, Option<Arc<CachedFilter>>>::OVERHEAD + key.len() + bytes
    }

    #[test]
    fn put_then_get_returns_same_set() {
        let cache = QueryFilterCache::new(BUDGET);
        let put = cache.put("k", set(&[1, 2, 3]));

        let got = cache.get("k").expect("entry should be present");
        assert_eq!(got.iter().collect::<Vec<_>>(), vec![1, 2, 3]);
        assert!(Arc::ptr_eq(&put, &got), "put gives the set the cache holds");
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().misses, 0);
    }

    #[test]
    fn miss_increments_miss_counter() {
        let cache = QueryFilterCache::new(BUDGET);
        assert!(cache.get("absent").is_none());
        assert_eq!(cache.stats().misses, 1);
        assert_eq!(cache.stats().hits, 0);
    }

    #[test]
    fn budget_zero_disables_cache() {
        let cache = QueryFilterCache::new(0);
        assert!(!cache.is_enabled());
        assert_eq!(*cache.put("k", set(&[1])), set(&[1]));
        // Disabled cache never retains anything.
        assert!(cache.get("k").is_none());
        assert!(cache.is_empty());
        assert_eq!(cache.stats().memory_usage, 0);
    }

    #[test]
    fn lru_evicts_least_recently_used() {
        let cache =
            QueryFilterCache::new(2 * entry("a", CachedFilter::shared_bytes(&set(&[1]), 0)));
        cache.put("a", set(&[1]));
        cache.put("b", set(&[2]));
        // Touch "a" so "b" becomes the LRU victim.
        assert!(cache.get("a").is_some());
        cache.put("c", set(&[3]));

        assert!(cache.get("a").is_some(), "a was recently used");
        assert!(cache.get("c").is_some(), "c was just inserted");
        assert!(cache.get("b").is_none(), "b should have been evicted");
        assert_eq!(cache.len(), 2);
    }

    /// The budget bounds what the sets take, not their number (Issue #2101):
    /// a set of many documents evicts as many small ones as it needs the room
    /// of, and no more.
    #[test]
    fn a_large_set_evicts_the_small_ones_it_needs_the_room_of() {
        let small = set(&[1]);
        let large = set(&(0..2_000).collect::<Vec<_>>());
        let keys: Vec<String> = (0..60).map(|i| format!("small {i:02}")).collect();
        let each = entry(&keys[0], CachedFilter::shared_bytes(&small, 0));
        let cache = QueryFilterCache::new(60 * each);
        for key in &keys {
            cache.put(key, small.clone());
        }
        assert_eq!(cache.len(), 60);
        assert_eq!(cache.stats().memory_usage, 60 * each, "the budget is full");

        cache.put("large one", large.clone());
        // The room of an entry in the index is not free yet: the index is
        // shrunk when half of the entries are gone.
        let gone = 60 + 1 - cache.len();
        let needed = CachedFilter::shared_bytes(&large, 0).div_ceil(each);
        assert!(
            (needed..=needed + 3).contains(&gone),
            "{gone} gone, {needed} needed"
        );
        assert_eq!(cache.get("large one").as_deref(), Some(&large));
        for (i, key) in keys.iter().enumerate() {
            assert_eq!(cache.get(key).is_some(), i >= gone, "{key}, {gone} gone");
        }
        assert!(cache.stats().memory_usage <= 60 * each);
    }

    /// A set put again for its key takes the place of the one before, in the
    /// account too.
    #[test]
    fn a_set_put_again_is_accounted_once() {
        let cache = QueryFilterCache::new(BUDGET);
        cache.put("k", set(&(0..1_000).collect::<Vec<_>>()));
        let one = cache.stats().memory_usage;
        cache.put("k", set(&(0..1_000).collect::<Vec<_>>()));
        assert_eq!((cache.len(), cache.stats().memory_usage), (1, one));
        cache.put("k", set(&[1]));
        assert_eq!(
            cache.stats().memory_usage,
            entry("k", CachedFilter::shared_bytes(&set(&[1]), 0))
        );
    }

    /// Issue #2128: the documents of a cached set that a segment holds are
    /// counted once, whoever asks, and each segment's by itself. That there is
    /// no count is not kept.
    #[test]
    fn the_documents_of_a_segment_are_counted_once() {
        let cache = QueryFilterCache::new(BUDGET).with_segments(3);
        let Lookup::Claimed(claim) = cache.lookup_or_claim("k") else {
            panic!("a missing key is claimed");
        };
        let filter = claim.put(set(&[1, 2, 3]));
        assert_eq!(filter.count_in(1, || None), None);
        assert_eq!(filter.count_in(1, || Some(2)), Some(2));
        assert_eq!(filter.count_in(2, || Some(0)), Some(0));

        let Lookup::Hit(again) = cache.lookup_or_claim("k") else {
            panic!("the set is cached");
        };
        for (position, count) in [(1, 2), (2, 0)] {
            let kept = again.count_in(position, || panic!("segment {position} was counted"));
            assert_eq!(kept, Some(count), "segment {position}");
        }
        assert_eq!(again.count_in(0, || Some(1)), Some(1));
    }

    /// The counts of a snapshot's segments are accounted with each set (Issue
    /// #2128).
    #[test]
    fn the_counts_are_accounted() {
        let usage = |segments: usize| {
            let cache = QueryFilterCache::new(BUDGET).with_segments(segments);
            cache.put("k", set(&[1]));
            cache.stats().memory_usage
        };
        assert_eq!(usage(1_000) - usage(0), 8_000);
    }

    /// Issue #2101: a set larger than the whole budget is given back but not
    /// cached, and the others stay. Only its key is held, so that no caller
    /// is asked to compute the set for the cache again.
    #[test]
    fn a_set_larger_than_the_budget_leaves_the_others() {
        let small = set(&[1]);
        let large = set(&(0..2_000).collect::<Vec<_>>());
        let small_entry = entry("a", CachedFilter::shared_bytes(&small, 0));
        let large_entry = entry("large", CachedFilter::shared_bytes(&large, 0));
        assert!(2 * small_entry + entry("large", 0) < large_entry);

        for (budget, fits) in [(large_entry - 1, false), (large_entry, true)] {
            let cache = QueryFilterCache::new(budget);
            cache.put("a", small.clone());
            cache.put("b", small.clone());
            assert_eq!(*cache.put("large", large.clone()), large, "budget {budget}");
            assert_eq!(cache.get("large").is_some(), fits, "budget {budget}");
            if fits {
                assert_eq!(cache.len(), 1, "it takes the whole budget");
                continue;
            }
            assert_eq!(found(&cache.lookup_or_claim("large")), "unavailable");
            assert_eq!(cache.get("a").as_deref(), Some(&small));
            assert_eq!(cache.get("b").as_deref(), Some(&small));
            assert_eq!(cache.len(), 3);
            assert_eq!(
                cache.stats().memory_usage,
                2 * small_entry + entry("large", 0)
            );
        }
    }

    /// Issue #2101: a claim whose set does not fit gives the set back and
    /// releases the key, which is not claimed again.
    #[test]
    fn a_claim_whose_set_does_not_fit_is_not_claimed_again() {
        let large = set(&(0..2_000).collect::<Vec<_>>());
        let cache = QueryFilterCache::new(1_000);

        let Lookup::Claimed(claim) = cache.lookup_or_claim("k") else {
            panic!("a missing key is claimed");
        };
        assert_eq!(**claim.put(large.clone()).docs(), large);

        assert_eq!(found(&cache.lookup_or_claim("k")), "unavailable");
        assert_eq!(found(&cache.lookup_or_claim("k")), "unavailable");
        assert_eq!((cache.stats().hits, cache.stats().misses), (0, 3));
        let state = cache.inner.as_ref().unwrap().lock();
        assert!(state.claimed.is_empty(), "the claim is released");
    }

    /// Issue #2101: in a full cache, a set that does not fit takes the room of
    /// its key, not of its documents.
    #[test]
    fn a_set_larger_than_the_budget_costs_a_full_cache_one_entry() {
        let small = set(&[1]);
        let each = entry("small 0", CachedFilter::shared_bytes(&small, 0));
        let cache = QueryFilterCache::new(6 * each);
        for i in 0..6 {
            cache.put(&format!("small {i}"), small.clone());
        }
        assert_eq!(cache.stats().memory_usage, 6 * each, "the budget is full");

        cache.put("large", set(&(0..2_000).collect::<Vec<_>>()));
        assert_eq!(found(&cache.lookup_or_claim("large")), "unavailable");
        for i in 0..6 {
            assert_eq!(cache.get(&format!("small {i}")).is_some(), i > 0, "{i}");
        }
    }

    /// Issue #2101: a key that does not fit in the budget by itself, which
    /// could not be marked either, is not claimed.
    #[test]
    fn a_key_that_does_not_fit_is_not_claimed() {
        let longest = "k".repeat(100);
        let cache = QueryFilterCache::new(entry(&longest, 0));
        assert_eq!(found(&cache.lookup_or_claim(&longest)), "claimed");
        let longer = "k".repeat(101);
        assert_eq!(found(&cache.lookup_or_claim(&longer)), "unavailable");
        assert_eq!(*cache.put(&longer, set(&[1])), set(&[1]));
        assert_eq!((cache.len(), cache.stats().misses), (0, 2));
    }

    /// None of the budget is reserved up front (Issue #1431): a `usize::MAX`
    /// budget, whose table could never be allocated, still caches.
    #[test]
    fn budget_is_not_reserved_up_front() {
        let cache = QueryFilterCache::new(usize::MAX);
        cache.put("k", set(&[1, 2]));

        let got = cache.get("k").expect("entry should be present");
        assert_eq!(got.iter().collect::<Vec<_>>(), vec![1, 2]);
        assert_eq!(cache.len(), 1);
    }

    /// What `lookup_or_claim` found, without the claim or the set.
    fn found(lookup: &Lookup<'_>) -> &'static str {
        match lookup {
            Lookup::Hit(_) => "hit",
            Lookup::Claimed(_) => "claimed",
            Lookup::Unavailable => "unavailable",
        }
    }

    /// Issue #1884: a missing key is claimed by its first caller only. While
    /// the claim is held, the set is unavailable to the others, and another key is
    /// free; once the claim puts its set, the key is a hit.
    #[test]
    fn a_missing_key_is_claimed_once_until_its_set_is_put() {
        let cache = QueryFilterCache::new(BUDGET);

        let claim = cache.lookup_or_claim("k");
        assert_eq!(found(&claim), "claimed");
        assert_eq!(found(&cache.lookup_or_claim("k")), "unavailable");
        assert_eq!(found(&cache.lookup_or_claim("other")), "claimed");
        let Lookup::Claimed(claim) = claim else {
            unreachable!()
        };
        claim.put(set(&[1, 2]));

        match cache.lookup_or_claim("k") {
            Lookup::Hit(got) => assert_eq!(got.docs().iter().collect::<Vec<_>>(), vec![1, 2]),
            other => panic!("expected a hit, found {}", found(&other)),
        }
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(
            cache.stats().misses,
            3,
            "a claim and a claimed key are misses"
        );
    }

    /// Issue #1884: a claim dropped without a set, as when computing the set
    /// failed, releases the key, so the next caller claims it again.
    #[test]
    fn a_claim_dropped_without_a_set_releases_the_key() {
        let cache = QueryFilterCache::new(BUDGET);

        let claim = cache.lookup_or_claim("k");
        assert_eq!(found(&claim), "claimed");
        drop(claim);

        assert_eq!(found(&cache.lookup_or_claim("k")), "claimed");
        assert!(cache.is_empty());
    }

    /// Issue #2131: a set that is not cached is not claimed by a caller that
    /// does without it, nor counted as a miss: neither one that no search
    /// asked for, nor one that is too large for the cache, nor any of a
    /// disabled cache. A cached one is found, and counted.
    #[test]
    fn finding_a_set_claims_and_misses_nothing() {
        let cache = QueryFilterCache::new(1 << 10);
        assert!(cache.find("k").is_none());
        assert_eq!(found(&cache.lookup_or_claim("k")), "claimed");
        match cache.lookup_or_claim("k") {
            Lookup::Claimed(claim) => drop(claim.put(set(&[1, 2]))),
            other => panic!("{}", found(&other)),
        }
        match cache.lookup_or_claim("large") {
            Lookup::Claimed(claim) => {
                drop(claim.put((0..4_000).map(|id| id * 3).collect()));
            }
            other => panic!("{}", found(&other)),
        }
        let before = cache.stats();
        let kept = cache.find("k").expect("a cached set");
        assert_eq!(kept.docs().iter().collect::<Vec<_>>(), [1, 2]);
        assert!(cache.find("large").is_none(), "a set that did not fit");
        assert!(QueryFilterCache::new(0).find("k").is_none());
        let after = cache.stats();
        assert_eq!((after.hits, after.misses), (before.hits + 1, before.misses));
    }

    /// Issue #2131: a search keeps the set of each key once, however many
    /// segments found it, so that every filter has a slot, and finds each set
    /// by its own key. A set that finds no slot is not kept.
    #[test]
    fn a_search_keeps_the_set_of_each_key_once() {
        let filter = |id: u64| Arc::new(CachedFilter::new(Arc::new(set(&[id])), 1));
        let search = SearchFilters::default();
        assert!(search.get("0").is_none());
        let slots = search.found.len() as u64;
        for id in 0..=slots {
            for _ in 0..2 * slots {
                search.keep(id.to_string(), filter(id));
            }
        }
        for id in 0..slots {
            let kept = search.get(&id.to_string());
            let docs = kept.map(|filter| filter.docs().iter().collect::<Vec<_>>());
            assert_eq!(docs, Some(vec![id]), "filter {id}");
        }
        assert!(search.get(&slots.to_string()).is_none(), "no slot was left");
    }

    /// Issue #1884: a disabled cache claims nothing, so its callers compute
    /// without it.
    #[test]
    fn a_disabled_cache_claims_nothing() {
        let cache = QueryFilterCache::new(0);

        assert_eq!(found(&cache.lookup_or_claim("k")), "unavailable");
        assert_eq!(found(&cache.lookup_or_claim("k")), "unavailable");
        assert_eq!(cache.stats().misses, 2);
    }
}
