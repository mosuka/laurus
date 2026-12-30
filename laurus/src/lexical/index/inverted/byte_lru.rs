//! An LRU map bounded by the heap bytes of its entries.
//!
//! The caches of a query reader are built on it: the posting lists of each
//! segment (Issue [#2084](https://github.com/mosuka/laurus/issues/2084)), the
//! statistics of the terms searches looked up (Issue
//! [#2095](https://github.com/mosuka/laurus/issues/2095)) and the document sets
//! of filters (Issue [#2101](https://github.com/mosuka/laurus/issues/2101)).
//! Their entries range from a few bytes to megabytes, so a number of entries
//! does not bound them.

use std::borrow::Borrow;
use std::hash::Hash;
use std::num::NonZeroUsize;

use lru::LruCache;

/// A value, with the bytes its entry is accounted at, without its place in
/// the index.
#[derive(Debug)]
struct Entry<V> {
    value: V,
    bytes: usize,
}

/// A map that evicts its least recently used entries to stay within a budget
/// of heap bytes.
///
/// The caller says what a key and its value take on the heap; the map adds
/// what it takes for the entry itself. After every call, what the entries are
/// accounted at is within the budget. The heap can go over it while the index
/// is moved to a table of another size, by the smaller of the two tables.
///
/// The calls that evict give the caller the values that left the map. A cache
/// drops them once it has let go of its lock: freeing a posting list of
/// thousands of blocks takes long, and other searches would wait for it.
/// Without that wait, searches of 8.8 million documents in 16 threads took
/// 16% to 40% less time (Issue #2105).
#[derive(Debug)]
pub(crate) struct ByteLru<K: Hash + Eq, V> {
    /// Unbounded: the bytes bound it.
    lru: LruCache<K, Entry<V>>,
    /// The sum of the entries' `bytes`.
    entry_bytes: usize,
    /// The most entries held since the index was last shrunk. The size of the
    /// index follows it: evicting an entry does not make the index smaller.
    most_entries: usize,
    max_bytes: usize,
}

impl<K: Hash + Eq, V> ByteLru<K, V> {
    /// What the map takes for an entry besides the index: its node, with two
    /// links.
    pub(crate) const NODE_BYTES: usize =
        std::mem::size_of::<(K, Entry<V>)>() + 2 * std::mem::size_of::<usize>();

    /// What the index takes for an entry, at most: two pointers and a control
    /// byte in each bucket. The index is a hash table, which grows when 7/8 of
    /// it is taken, by entries and by the marks that removed entries leave. It
    /// doubles then if the entries alone are more than half of that, so it can
    /// be as little as 7/32 full.
    const INDEX_BYTES: usize = ((2 * std::mem::size_of::<usize>() + 1) * 32).div_ceil(7);

    /// What an entry is accounted at besides the heap bytes the caller states.
    pub(crate) const OVERHEAD: usize = Self::NODE_BYTES + Self::INDEX_BYTES;

    /// Create an empty map. None of the budget is reserved.
    ///
    /// # Arguments
    ///
    /// * `max_bytes` - The budget. With `0` the map never holds an entry.
    pub(crate) fn new(max_bytes: usize) -> Self {
        ByteLru {
            lru: LruCache::unbounded(),
            entry_bytes: 0,
            most_entries: 0,
            max_bytes,
        }
    }

    /// Look up the value of `key`, which becomes the most recently used.
    pub(crate) fn get<Q>(&mut self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.lru.get(key).map(|entry| &entry.value)
    }

    /// Whether an entry whose key and value take `heap_bytes` fits in the
    /// budget when it is the only one.
    pub(crate) fn fits(&self, heap_bytes: usize) -> bool {
        heap_bytes
            .checked_add(Self::OVERHEAD)
            .is_some_and(|bytes| bytes <= self.max_bytes)
    }

    /// Hold `value` for `key`, in place of the value it had, and evict what no
    /// longer fits. Does nothing when the entry does not
    /// [fit](Self::fits), since it would evict all the others in vain.
    ///
    /// # Arguments
    ///
    /// * `heap_bytes` - The heap bytes that the key and the value take.
    ///
    /// # Returns
    ///
    /// The value that `key` had, and the evicted ones.
    #[must_use = "the values that left are to be dropped after the lock"]
    pub(crate) fn put(&mut self, key: K, value: V, heap_bytes: usize) -> Vec<V> {
        let mut left = Vec::new();
        if !self.fits(heap_bytes) {
            return left;
        }
        let bytes = Self::NODE_BYTES + heap_bytes;
        if let Some(old) = self.lru.put(key, Entry { value, bytes }) {
            self.entry_bytes -= old.bytes;
            left.push(old.value);
        }
        self.entry_bytes += bytes;
        // The entry just put is the last to go, and it fits alone.
        self.evict(&mut left);
        left
    }

    /// Account the entry of `key` anew, after its value has grown or shrunk,
    /// and evict what no longer fits: that entry alone when it does not fit
    /// even as the only one. Its recency stays.
    ///
    /// # Arguments
    ///
    /// * `heap_bytes` - The heap bytes that the key and the value take now.
    /// * `is_same` - Whether the value held for `key` is the one the bytes are
    ///   of. If not, nothing changes.
    ///
    /// # Returns
    ///
    /// The evicted values.
    #[must_use = "the values that left are to be dropped after the lock"]
    pub(crate) fn reaccount<Q>(
        &mut self,
        key: &Q,
        heap_bytes: usize,
        is_same: impl FnOnce(&V) -> bool,
    ) -> Vec<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let mut left = Vec::new();
        let fits = self.fits(heap_bytes);
        let Some(entry) = self.lru.peek_mut(key) else {
            return left;
        };
        if !is_same(&entry.value) {
            return left;
        }
        if fits {
            let bytes = Self::NODE_BYTES + heap_bytes;
            self.entry_bytes -= std::mem::replace(&mut entry.bytes, bytes);
            self.entry_bytes += bytes;
        } else if let Some(entry) = self.lru.pop(key) {
            left.push(self.removed(entry));
        }
        self.evict(&mut left);
        left
    }

    /// Evict the least recently used entries until the rest is within the
    /// budget, and add their values to `left`.
    fn evict(&mut self, left: &mut Vec<V>) {
        while self.bytes() > self.max_bytes {
            let Some((_, entry)) = self.lru.pop_lru() else {
                break;
            };
            left.push(self.removed(entry));
        }
        self.most_entries = self.most_entries.max(self.lru.len());
    }

    /// Take `entry`, which has left the map, off the account, and shrink the
    /// index when half of the entries it was made for are gone. Returns the
    /// value.
    fn removed(&mut self, entry: Entry<V>) -> V {
        self.entry_bytes -= entry.bytes;
        let held = self.lru.len();
        if held <= self.most_entries / 2 {
            // `resize` shrinks the index too. Back to unbounded after it.
            self.lru
                .resize(NonZeroUsize::new(held).unwrap_or(NonZeroUsize::MIN));
            self.lru.resize(NonZeroUsize::MAX);
            self.most_entries = held;
        }
        entry.value
    }

    /// Change the budget to `max_bytes`, and evict what no longer fits: the
    /// least recently used first, until the rest does. Returns the evicted
    /// values.
    #[must_use = "the values that left are to be dropped after the lock"]
    pub(crate) fn set_max_bytes(&mut self, max_bytes: usize) -> Vec<V> {
        self.max_bytes = max_bytes;
        let mut left = Vec::new();
        self.evict(&mut left);
        left
    }

    /// The budget, in heap bytes.
    pub(crate) fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Drop every entry.
    pub(crate) fn clear(&mut self) {
        *self = Self::new(self.max_bytes);
    }

    /// The number of entries.
    pub(crate) fn len(&self) -> usize {
        self.lru.len()
    }

    /// The heap bytes the map is accounted at: at most the budget, and no less
    /// than what the entries and the index take.
    pub(crate) fn bytes(&self) -> usize {
        self.entry_bytes + self.most_entries.max(self.lru.len()) * Self::INDEX_BYTES
    }

    /// What [`Self::bytes`] has to be when each entry takes what `heap_bytes`
    /// says.
    #[cfg(test)]
    pub(crate) fn recount(&self, heap_bytes: impl Fn(&K, &V) -> usize) -> usize {
        let entries: usize = self
            .lru
            .iter()
            .map(|(key, entry)| Self::NODE_BYTES + heap_bytes(key, &entry.value))
            .sum();
        entries + self.most_entries * Self::INDEX_BYTES
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A map from a number to the heap bytes its entry is put at.
    type Map = ByteLru<u32, usize>;

    /// What an entry is accounted at that is put at `heap_bytes`.
    fn entry(heap_bytes: usize) -> usize {
        Map::OVERHEAD + heap_bytes
    }

    /// Put `key` at `heap_bytes`.
    fn put(map: &mut Map, key: u32, heap_bytes: usize) {
        let _ = map.put(key, heap_bytes, heap_bytes);
    }

    /// Account `key`, whose value has grown or shrunk, at `heap_bytes`.
    fn resize(map: &mut Map, key: u32, heap_bytes: usize) {
        if let Some(entry) = map.lru.peek_mut(&key) {
            entry.value = heap_bytes;
        }
        let _ = map.reaccount(&key, heap_bytes, |_| true);
    }

    /// The keys held, from the most recently used on.
    fn keys(map: &Map) -> Vec<u32> {
        map.lru.iter().map(|(key, _)| *key).collect()
    }

    #[test]
    fn the_least_recently_used_go_first() {
        let mut map = Map::new(3 * entry(100));
        for key in 0..3 {
            put(&mut map, key, 100);
        }
        assert_eq!(map.get(&0), Some(&100));
        put(&mut map, 3, 100);
        assert_eq!(keys(&map), [3, 0, 2]);
        assert_eq!(map.get(&1), None);

        // Two have to go for one that takes a byte more than each of them.
        put(&mut map, 4, 101);
        assert_eq!(keys(&map), [4, 3]);
    }

    /// Entries that take the budget to the byte all stay; with one byte less,
    /// one goes.
    #[test]
    fn a_budget_can_be_used_up() {
        for (short, held) in [(0, 3), (1, 2)] {
            let mut map = Map::new(3 * entry(100) - short);
            for key in 0..3 {
                put(&mut map, key, 100);
            }
            assert_eq!(map.len(), held, "{short} bytes short");
            assert_eq!(map.bytes(), held * entry(100));
        }
    }

    #[test]
    fn an_entry_larger_than_the_budget_changes_nothing() {
        let mut map = Map::new(entry(100));
        assert!(map.fits(100) && !map.fits(101) && !map.fits(usize::MAX));
        put(&mut map, 0, 100);
        put(&mut map, 1, 101);
        // Not in place of the entry of the same key either.
        put(&mut map, 0, 101);
        assert_eq!(map.get(&0), Some(&100));
        assert_eq!((map.len(), map.bytes()), (1, entry(100)));
    }

    #[test]
    fn an_entry_put_again_is_accounted_once() {
        let mut map = Map::new(2 * entry(100));
        put(&mut map, 0, 100);
        put(&mut map, 1, 60);
        for heap_bytes in [100, 40, 100] {
            put(&mut map, 1, heap_bytes);
            assert_eq!(keys(&map), [1, 0], "at {heap_bytes}");
            assert_eq!(map.get(&1), Some(&heap_bytes));
            assert_eq!(map.bytes(), entry(100) + entry(heap_bytes));
        }
    }

    #[test]
    fn an_entry_accounted_anew_evicts_the_others() {
        let mut map = Map::new(3 * entry(100));
        for key in 0..3 {
            put(&mut map, key, 100);
        }
        resize(&mut map, 1, 40);
        assert_eq!(map.bytes(), 2 * entry(100) + entry(40));
        resize(&mut map, 1, 101);
        assert_eq!(keys(&map), [2, 1], "in the order they were used");
        assert_eq!(map.recount(|_, bytes| *bytes), map.bytes());

        // It is the first to go itself when it was used the longest ago.
        resize(&mut map, 1, 101 + 100);
        assert_eq!(keys(&map), [2, 1]);
        resize(&mut map, 1, 101 + entry(100));
        assert_eq!(keys(&map), [2]);
        assert_eq!(map.bytes(), entry(100));
    }

    /// An entry that outgrows the whole budget goes, and no other does.
    #[test]
    fn an_entry_that_outgrows_the_budget_goes_alone() {
        let budget = 3 * entry(100);
        let mut map = Map::new(budget);
        for key in 0..3 {
            put(&mut map, key, 100);
        }
        resize(&mut map, 2, budget);
        assert_eq!(keys(&map), [1, 0]);
        assert_eq!(map.bytes(), map.recount(|_, bytes| *bytes));
    }

    #[test]
    fn an_entry_of_another_value_is_not_accounted_anew() {
        let mut map = Map::new(1000);
        put(&mut map, 0, 100);
        let evicted = map.reaccount(&0, 200, |held| {
            assert_eq!(*held, 100);
            false
        });
        assert!(evicted.is_empty());
        let evicted = map.reaccount(&1, 200, |_| unreachable!("nothing is held for 1"));
        assert!(evicted.is_empty());
        assert_eq!((map.len(), map.bytes()), (1, entry(100)));
    }

    /// The index does not get smaller as entries go. It counts in full until
    /// half of them are gone, and is shrunk then.
    #[test]
    fn the_index_counts_for_the_most_entries_until_it_is_shrunk() {
        let budget = 100 * entry(0);
        let mut map = Map::new(budget);
        for key in 0..100 {
            put(&mut map, key, 0);
        }
        assert_eq!((map.len(), map.bytes()), (100, budget));
        let mut key = 100;
        while map.len() > 60 {
            put(&mut map, key, entry(0));
            key += 1;
        }
        assert_eq!(map.most_entries, 100);
        let index = 100 * Map::INDEX_BYTES;
        assert_eq!(map.bytes(), index + map.entry_bytes);

        put(&mut map, key, budget / 2);
        assert!(map.len() < 50);
        assert!(map.most_entries < 100, "{}", map.most_entries);
        assert_eq!(map.bytes(), map.recount(|_, bytes| *bytes));

        // One entry that takes the whole budget has the index to itself.
        put(&mut map, key + 1, budget - Map::OVERHEAD);
        assert_eq!(keys(&map), [key + 1]);
        assert_eq!((map.most_entries, map.bytes()), (1, budget));
    }

    #[test]
    fn a_map_without_a_budget_holds_nothing() {
        let mut map = Map::new(0);
        put(&mut map, 0, 0);
        assert_eq!((map.len(), map.bytes()), (0, 0));
        assert_eq!(map.get(&0), None);
    }

    /// The largest budget overflows nothing.
    #[test]
    fn a_map_with_an_unlimited_budget_holds_all() {
        let mut map = Map::new(usize::MAX);
        for key in 0..1000 {
            put(&mut map, key, 1 << 20);
        }
        assert_eq!((map.len(), map.bytes()), (1000, 1000 * entry(1 << 20)));
    }

    /// A smaller budget evicts the least recently used until the rest fits,
    /// and a larger one makes room without evicting.
    #[test]
    fn a_budget_can_be_changed() {
        let mut map = Map::new(4 * entry(100));
        for key in 0..4 {
            put(&mut map, key, 100);
        }
        map.get(&0);
        assert!(map.set_max_bytes(4 * entry(100)).is_empty());
        assert_eq!(keys(&map), [0, 3, 2, 1]);

        assert_eq!(map.set_max_bytes(2 * entry(100)).len(), 2);
        assert_eq!(map.max_bytes(), 2 * entry(100));
        assert_eq!(keys(&map), [0, 3]);
        assert_eq!(map.bytes(), 2 * entry(100));
        put(&mut map, 4, 100);
        assert_eq!(keys(&map), [4, 0]);

        assert!(map.set_max_bytes(3 * entry(100)).is_empty());
        put(&mut map, 5, 100);
        assert_eq!(keys(&map), [5, 4, 0]);

        assert_eq!(map.set_max_bytes(0).len(), 3);
        assert_eq!((map.len(), map.bytes()), (0, 0));
        assert!(map.set_max_bytes(entry(100)).is_empty());
        put(&mut map, 6, 100);
        assert_eq!(keys(&map), [6]);
    }

    /// Every value that leaves the map is handed to the caller, so that a
    /// cache can free it without its lock (Issue #2105).
    #[test]
    fn the_values_that_leave_are_handed_back() {
        let mut map = Map::new(2 * entry(100));
        assert!(map.put(1, 10, 100).is_empty());
        assert!(map.put(2, 20, 100).is_empty());
        assert_eq!(map.put(1, 11, 100), [10]);
        assert_eq!(map.put(3, 30, 100), [20]);
        // The value it had, then the evicted one.
        assert_eq!(map.put(1, 12, 200), [11, 30]);

        let mut map = Map::new(3 * entry(100));
        for key in 1..=3 {
            assert!(map.put(key, 10 * key as usize, 100).is_empty());
        }
        assert!(map.reaccount(&3, 100, |_| true).is_empty());
        assert_eq!(map.reaccount(&3, 150, |_| true), [10]);
        // It does not fit even alone.
        assert_eq!(map.reaccount(&3, 10 * entry(100), |_| true), [30]);
        assert_eq!(map.set_max_bytes(0), [20]);
    }

    #[test]
    fn a_cleared_map_can_be_filled_again() {
        let mut map = Map::new(2 * entry(100));
        put(&mut map, 0, 100);
        put(&mut map, 1, 100);
        map.clear();
        assert_eq!((map.len(), map.bytes()), (0, 0));
        for key in 2..5 {
            put(&mut map, key, 100);
        }
        assert_eq!(keys(&map), [4, 3]);
    }

    /// Whatever is done, the account is right and within the budget, and the
    /// index is not made for many more entries than there are.
    #[test]
    fn the_account_is_right_after_any_calls() {
        let mut state = 2095_u64;
        let mut next = |below: usize| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize % below
        };
        for most in [entry(0), 2_000, 30_000] {
            let mut budget = most;
            let mut map = Map::new(budget);
            for call in 0..20_000 {
                // Mostly small entries, and at times ones that push most out.
                let heap_bytes = match next(20) {
                    0 => next(budget + 1),
                    _ => next(60),
                };
                let key = next(400) as u32;
                if next(100) == 0 {
                    budget = most - next(most / 2);
                    let _ = map.set_max_bytes(budget);
                }
                match next(10) {
                    0..6 => put(&mut map, key, heap_bytes),
                    6..8 => resize(&mut map, key, heap_bytes),
                    _ => {
                        map.get(&key);
                    }
                }
                let at = format!("budget {budget}, call {call}");
                assert_eq!(map.bytes(), map.recount(|_, bytes| *bytes), "{at}");
                assert!(map.bytes() <= budget, "{at}");
                assert!(map.len() <= map.most_entries, "{at}");
                assert!(
                    map.len() == map.most_entries || map.len() > map.most_entries / 2,
                    "{at}"
                );
            }
            // Half of the smallest budget has no room for an entry.
            assert!(map.len() > 0 || most == entry(0), "budget {budget}");
        }
    }
}
