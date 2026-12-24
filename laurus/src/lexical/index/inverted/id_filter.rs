//! Bloom filters over the committed `_id` keys of an index: one over all of
//! them (Issue #1420), and one per segment over its own (Issue #550). A writer
//! has another over those it has flushed and not committed yet
//! ([`GrowingIdFilter`], Issue #2059).
//!
//! Every put resolves its `_id` against the committed segments to find the
//! versions it replaces. For an id no segment holds, probing each segment's
//! term dictionary still costs one lookup per segment, so the put grows with
//! the segment count. [`CommittedIdFilter`] answers that case
//! once for the whole index: a key the filter has never seen is in no
//! segment, and only a "maybe" falls through to the per-segment lookup.
//!
//! The filter is owned by the [`InvertedIndex`](super::InvertedIndex) and
//! shared by every reader it builds. It never misses a key of a segment it
//! covers (a Bloom filter has no false negatives), and a reader makes sure
//! the filter covers all of its segments before trusting an "absent".
//!
//! A "maybe" is resolved segment by segment, and each segment has a
//! [`SegmentIdFilter`] over its own `_id` keys (Issue #550): an upsert of
//! an existing id probes each segment's filter, and looks the key up only
//! in the dictionaries of the segments whose filter may hold it, instead of
//! in every segment's dictionary.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use ahash::{AHashSet, RandomState};
use parking_lot::Mutex;

use crate::error::Result;
use crate::lexical::index::inverted::segment::{SegmentInfo, SegmentKey};
use crate::lexical::index::structures::dictionary::BlockTermDictionary;

/// The field whose keys the filter holds: the engine's document id.
pub(crate) const ID_FIELD: &str = crate::engine::schema::RESERVED_ID_FIELD;

/// Prefix of every dictionary key of [`ID_FIELD`] (`"field:term"` keys).
const ID_KEY_PREFIX: &str = "_id:";

/// The first key past every [`ID_KEY_PREFIX`] key: `;` follows `:` in byte
/// order, and dictionary keys are sorted by bytes.
const ID_KEY_END: &str = "_id;";

/// Bits per key a filter is built with, for the keys it is built from.
const BITS_PER_KEY: u64 = 16;

/// Bits each key sets, all within one block.
const BITS_SET_PER_KEY: u32 = 7;

/// Fill (share of bits set) a filter may reach before it is rebuilt.
///
/// At 0.5 with seven bits per key a plain Bloom filter answers "maybe" for
/// about 0.8% of absent keys; the blocked layout adds a little. The tests pin
/// the measured rate.
const MAX_FILL: f64 = 0.5;

/// Smallest number of keys a filter is sized for.
const MIN_KEYS: u64 = 1024;

/// Bits in a block: one 64-byte cache line.
const BLOCK_BITS: u64 = 512;

/// One cache line of filter bits.
type Block = [u64; 8];

/// Result of [`CommittedIdFilter::check`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IdCheck {
    /// No covered segment holds the key.
    Absent,
    /// Some segment may hold the key; look it up exactly.
    Maybe,
    /// Some segment of the reader has no term dictionary, so the filter
    /// cannot cover it.
    Unavailable,
}

/// A Bloom filter whose keys each set [`BITS_SET_PER_KEY`] bits inside one
/// [`BLOCK_BITS`]-bit block, so a probe touches one cache line.
struct BlockedBloom {
    blocks: Vec<Block>,
    /// Bits currently set.
    ones: u64,
    /// Keys inserted since the filter was built, repeats included.
    inserted: u64,
    /// Keys the filter takes before its fill passes [`MAX_FILL`].
    max_keys: u64,
}

impl BlockedBloom {
    /// A filter sized for `keys` keys at [`BITS_PER_KEY`].
    fn with_capacity(keys: u64) -> Self {
        let keys = keys.max(MIN_KEYS);
        let block_count = (keys * BITS_PER_KEY).div_ceil(BLOCK_BITS);
        let bits = block_count * BLOCK_BITS;
        // Expected fill after n keys is 1 - exp(-k n / bits); solve for n.
        let max_keys =
            (bits as f64 * (1.0 / (1.0 - MAX_FILL)).ln() / f64::from(BITS_SET_PER_KEY)) as u64;
        Self {
            blocks: vec![[0; 8]; block_count as usize],
            ones: 0,
            inserted: 0,
            max_keys,
        }
    }

    /// The block a hash selects, and the masks of the bits it sets there.
    fn locate(&self, hash: u64) -> (usize, [(usize, u64); BITS_SET_PER_KEY as usize]) {
        let block = ((u128::from(hash) * self.blocks.len() as u128) >> 64) as usize;
        // The block takes the high bits of `hash`; mix it again so the bit
        // positions do not depend on the block.
        let positions = splitmix64(hash);
        let mut bits = [(0, 0); BITS_SET_PER_KEY as usize];
        for (i, bit) in bits.iter_mut().enumerate() {
            let position = (positions >> (9 * i)) & (BLOCK_BITS - 1);
            *bit = ((position / 64) as usize, 1u64 << (position % 64));
        }
        (block, bits)
    }

    fn insert(&mut self, hash: u64) {
        let (block, bits) = self.locate(hash);
        let block = &mut self.blocks[block];
        for (word, mask) in bits {
            if block[word] & mask == 0 {
                block[word] |= mask;
                self.ones += 1;
            }
        }
        self.inserted += 1;
    }

    fn may_contain(&self, hash: u64) -> bool {
        let (block, bits) = self.locate(hash);
        let block = &self.blocks[block];
        bits.iter().all(|&(word, mask)| block[word] & mask != 0)
    }

    /// Whether `more` keys still fit before the fill passes [`MAX_FILL`].
    /// Counts repeats, so it errs toward rebuilding early.
    fn fits(&self, more: u64) -> bool {
        self.inserted + more <= self.max_keys
    }

    #[cfg(test)]
    fn bytes(&self) -> usize {
        self.blocks.len() * std::mem::size_of::<Block>()
    }
}

/// The splitmix64 finalizer: a bijective mix of all 64 bits.
fn splitmix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Call `f` with each key of [`ID_FIELD`] in a segment's dictionary, in
/// ascending order, walking them with a cursor (Issue #550).
///
/// # Errors
///
/// Returns what the cursor returns, which a dictionary never does: its
/// blocks are well formed, built or checked when loaded. A filter must not be
/// left missing a key, so the error is returned rather than the walk cut
/// short.
fn for_each_id_key(dictionary: &BlockTermDictionary, mut f: impl FnMut(&str)) -> Result<()> {
    let mut cursor = dictionary.seek(ID_KEY_PREFIX)?;
    while let Some(key) = cursor.key() {
        if key >= ID_KEY_END {
            break;
        }
        f(key);
        cursor.advance()?;
    }
    Ok(())
}

/// How many keys of [`ID_FIELD`] a segment's dictionary holds: the
/// difference of the ordinals a cursor finds at both ends of their range.
///
/// # Errors
///
/// As [`for_each_id_key`].
fn id_key_count(dictionary: &BlockTermDictionary) -> Result<u64> {
    Ok(dictionary.seek(ID_KEY_END)?.ordinal() - dictionary.seek(ID_KEY_PREFIX)?.ordinal())
}

/// The hash of a full `_id` dictionary key, `"_id:<id>"`, that every filter
/// inserts and probes with: the index-wide [`CommittedIdFilter`], a writer's
/// [`GrowingIdFilter`] and each segment's [`SegmentIdFilter`]. Seeded randomly
/// once per process, so one hash of a key serves all of them.
///
/// Hash the full key in one call: hashing the prefix and the id separately
/// gives a different value, which a filter would never have seen.
pub(crate) fn id_key_hash(key: &str) -> u64 {
    static HASHER: OnceLock<RandomState> = OnceLock::new();
    HASHER.get_or_init(RandomState::new).hash_one(key)
}

/// A Bloom filter over the `_id` keys of one segment (Issue #550).
///
/// Built from the segment's term dictionary on the first `_id` lookup that
/// reaches the segment, or by the thread that writes the segment in the
/// background (Issue #2059), and kept with the segment's core. A segment's keys
/// never change, so the filter is never grown or rebuilt, and it never
/// misses a key of its segment.
pub(crate) struct SegmentIdFilter {
    /// `None` when the segment holds no `_id` key.
    bloom: Option<BlockedBloom>,
}

/// Mixed into a key's hash before a [`SegmentIdFilter`] uses it. All kinds
/// of filter place a key by the same function of its hash, so without it a
/// segment's filter would set the same bits as the index-wide one: with a
/// single segment the two are identical, and an absent id the index-wide
/// filter mistakes for a held one would pass the segment's filter too.
const SEGMENT_HASH_SALT: u64 = 0x9e37_79b9_7f4a_7c15;

/// A key's hash as a [`SegmentIdFilter`] inserts and probes it.
fn segment_hash(key_hash: u64) -> u64 {
    splitmix64(key_hash ^ SEGMENT_HASH_SALT)
}

impl SegmentIdFilter {
    /// The filter of the segment whose term dictionary is `dictionary`.
    ///
    /// # Errors
    ///
    /// As [`for_each_id_key`]: no filter is built then.
    pub(crate) fn from_dictionary(dictionary: &BlockTermDictionary) -> Result<Self> {
        let count = id_key_count(dictionary)?;
        if count == 0 {
            return Ok(Self { bloom: None });
        }
        let mut bloom = BlockedBloom::with_capacity(count);
        for_each_id_key(dictionary, |key| {
            bloom.insert(segment_hash(id_key_hash(key)))
        })?;
        Ok(Self { bloom: Some(bloom) })
    }

    /// Whether the segment may hold the key whose [`id_key_hash`] is
    /// `key_hash`. `false` means it does not.
    pub(crate) fn may_contain(&self, key_hash: u64) -> bool {
        self.bloom
            .as_ref()
            .is_some_and(|bloom| bloom.may_contain(segment_hash(key_hash)))
    }
}

/// A Bloom filter over the `_id` keys of segments that only grow in number,
/// those a writer flushed since its last commit (Issue #2059).
///
/// It is never rebuilt, unlike a [`CommittedIdFilter`], which merges leave
/// with keys of segments that are gone: a rebuild would hold up the put that
/// asks. When it is full it goes on in another filter, for twice as many
/// keys, and an id is looked up in all of them. Their number grows with the
/// logarithm of that of the keys.
#[derive(Default)]
pub(crate) struct GrowingIdFilter {
    blooms: Vec<BlockedBloom>,
}

impl GrowingIdFilter {
    /// Take the `_id` keys of a segment whose term dictionary is `dictionary`.
    ///
    /// # Errors
    ///
    /// As [`for_each_id_key`]: the filter holds some of the keys then, and
    /// may be given them again.
    pub(crate) fn add_keys_of(&mut self, dictionary: &BlockTermDictionary) -> Result<()> {
        let count = id_key_count(dictionary)?;
        let bloom = match self.blooms.last_mut() {
            Some(last) if last.fits(count) => last,
            last => {
                let keys = last.map_or(0, |last| 2 * last.max_keys);
                self.blooms
                    .push(BlockedBloom::with_capacity(keys.max(count)));
                self.blooms.last_mut().expect("one was just added")
            }
        };
        for_each_id_key(dictionary, |key| bloom.insert(id_key_hash(key)))
    }

    /// Whether a segment may hold the key whose [`id_key_hash`] is
    /// `key_hash`. `false` means that none does.
    pub(crate) fn may_contain(&self, key_hash: u64) -> bool {
        self.blooms.iter().any(|bloom| bloom.may_contain(key_hash))
    }
}

impl std::fmt::Debug for GrowingIdFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrowingIdFilter").finish_non_exhaustive()
    }
}

impl std::fmt::Debug for SegmentIdFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SegmentIdFilter").finish_non_exhaustive()
    }
}

struct FilterState {
    bloom: BlockedBloom,
    /// The segments whose keys `bloom` holds.
    covered: AHashSet<SegmentKey>,
    /// Bumped on every rebuild; a reader that covered an older generation
    /// covers its segments again. Starts at 1, so 0 means "never covered".
    generation: u64,
}

/// A Bloom filter over the `_id` keys of every committed segment an index's
/// readers have seen (Issue #1420).
///
/// In memory only: built on the first `_id` lookup after the index is
/// opened, grown at the lookup after a commit by the new segments' keys, and
/// rebuilt from the current segments when it fills up. A rebuild also drops
/// the keys of segments merged away since the last one.
pub(crate) struct CommittedIdFilter {
    state: Mutex<FilterState>,
}

impl std::fmt::Debug for CommittedIdFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommittedIdFilter").finish_non_exhaustive()
    }
}

impl Default for CommittedIdFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl CommittedIdFilter {
    /// An empty filter that covers no segment yet.
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new(FilterState {
                bloom: BlockedBloom::with_capacity(0),
                covered: AHashSet::new(),
                generation: 1,
            }),
        }
    }

    /// Whether any of a reader's segments may hold the key whose
    /// [`id_key_hash`] is `key_hash`, covering the segments the filter has
    /// not seen first.
    ///
    /// # Arguments
    ///
    /// * `covered_generation` - The filter generation the reader last
    ///   covered its segments at (0 if never); updated here.
    /// * `segments` - The reader's segments, in order.
    /// * `dictionary` - The term dictionary of the segment at an index into
    ///   `segments`, loaded on demand; `None` if it has none.
    /// * `key_hash` - The [`id_key_hash`] of the full dictionary key,
    ///   `"_id:<id>"`.
    ///
    /// # Returns
    ///
    /// [`IdCheck::Absent`] only if no segment in `segments` holds the key.
    ///
    /// # Errors
    ///
    /// Returns what `dictionary` returns; nothing is marked covered then.
    pub(crate) fn check(
        &self,
        covered_generation: &AtomicU64,
        segments: &[SegmentInfo],
        dictionary: impl Fn(usize) -> Result<Option<Arc<BlockTermDictionary>>>,
        key_hash: u64,
    ) -> Result<IdCheck> {
        let mut state = self.state.lock();
        if covered_generation.load(Ordering::Acquire) != state.generation {
            if !self.cover(&mut state, segments, &dictionary)? {
                return Ok(IdCheck::Unavailable);
            }
            covered_generation.store(state.generation, Ordering::Release);
        }
        Ok(if state.bloom.may_contain(key_hash) {
            IdCheck::Maybe
        } else {
            IdCheck::Absent
        })
    }

    /// Insert the keys of `segments` the filter does not cover yet, or
    /// rebuild it from all of `segments` when they would overfill it.
    ///
    /// Returns `false`, leaving the filter as it was, when a segment has no
    /// term dictionary.
    fn cover(
        &self,
        state: &mut FilterState,
        segments: &[SegmentInfo],
        dictionary: &impl Fn(usize) -> Result<Option<Arc<BlockTermDictionary>>>,
    ) -> Result<bool> {
        let mut new = Vec::new();
        for (index, info) in segments.iter().enumerate() {
            let key = SegmentKey::of(info);
            if state.covered.contains(&key) {
                continue;
            }
            let Some(segment_dictionary) = dictionary(index)? else {
                return Ok(false);
            };
            new.push((key, segment_dictionary));
        }
        let mut more = 0u64;
        for (_, segment_dictionary) in &new {
            more += id_key_count(segment_dictionary)?;
        }
        if !state.bloom.fits(more) {
            return self.rebuild(state, segments, dictionary);
        }
        for (key, segment_dictionary) in new {
            // On an error the segment is left uncovered: the keys inserted
            // so far only set bits the filter may hold anyway.
            for_each_id_key(&segment_dictionary, |id_key| {
                state.bloom.insert(id_key_hash(id_key))
            })?;
            state.covered.insert(key);
        }
        Ok(true)
    }

    /// Replace the filter with one built from exactly `segments`, sized for
    /// their keys, and bump the generation. The old filter stays in place if
    /// a dictionary is missing or fails to load.
    fn rebuild(
        &self,
        state: &mut FilterState,
        segments: &[SegmentInfo],
        dictionary: &impl Fn(usize) -> Result<Option<Arc<BlockTermDictionary>>>,
    ) -> Result<bool> {
        let mut dictionaries = Vec::with_capacity(segments.len());
        for index in 0..segments.len() {
            let Some(segment_dictionary) = dictionary(index)? else {
                return Ok(false);
            };
            dictionaries.push(segment_dictionary);
        }
        let mut total = 0u64;
        for segment_dictionary in &dictionaries {
            total += id_key_count(segment_dictionary)?;
        }
        let mut bloom = BlockedBloom::with_capacity(total);
        for segment_dictionary in &dictionaries {
            for_each_id_key(segment_dictionary, |id_key| {
                bloom.insert(id_key_hash(id_key))
            })?;
        }
        state.bloom = bloom;
        state.covered = segments.iter().map(SegmentKey::of).collect();
        state.generation += 1;
        Ok(true)
    }

    /// The filter's size and state, for tests and measurements.
    #[cfg(test)]
    pub(crate) fn stats(&self) -> IdFilterStats {
        let state = self.state.lock();
        IdFilterStats {
            generation: state.generation,
            covered_segments: state.covered.len(),
            inserted: state.bloom.inserted,
            bytes: state.bloom.bytes(),
        }
    }
}

/// A snapshot of a [`CommittedIdFilter`]'s state.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IdFilterStats {
    /// Rebuild count plus one.
    pub generation: u64,
    /// Segments whose keys the filter holds.
    pub covered_segments: usize,
    /// Keys inserted since the last rebuild, repeats included.
    pub inserted: u64,
    /// Size of the filter's bits.
    pub bytes: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn id_key_bounds_bracket_exactly_the_id_field() {
        assert!(ID_KEY_PREFIX.starts_with(ID_FIELD));
        assert_eq!(ID_KEY_PREFIX, format!("{ID_FIELD}:"));
        // Every `_id:` key sorts in [prefix, end); nothing else does.
        let id_keys = ID_KEY_PREFIX..ID_KEY_END;
        for key in ["_id:", "_id:a", "_id:\u{10FFFF}", "_id:~~~"] {
            assert!(id_keys.contains(&key), "{key}");
        }
        for key in ["_ic:z", "_id", "_id;", "_ida:x", "body:_id:x"] {
            assert!(!id_keys.contains(&key), "{key}");
        }
    }

    #[test]
    fn blocked_bloom_never_misses_an_inserted_key() {
        let mut bloom = BlockedBloom::with_capacity(100_000);
        for i in 0..100_000 {
            bloom.insert(id_key_hash(&format!("_id:doc-{i}")));
        }
        for i in 0..100_000 {
            assert!(bloom.may_contain(id_key_hash(&format!("_id:doc-{i}"))));
        }
    }

    /// The false-positive rate at the fill a filter is rebuilt at, its worst
    /// state, stays under 2%.
    #[test]
    fn blocked_bloom_false_positive_rate_at_max_fill() {
        let mut bloom = BlockedBloom::with_capacity(100_000);
        let mut i = 0u64;
        while bloom.fits(1) {
            bloom.insert(id_key_hash(&format!("_id:doc-{i}")));
            i += 1;
        }
        let fill = bloom.ones as f64 / (bloom.blocks.len() as f64 * BLOCK_BITS as f64);
        assert!((0.45..=0.55).contains(&fill), "fill {fill}");

        let probes = 100_000;
        let false_positives = (0..probes)
            .filter(|j| bloom.may_contain(id_key_hash(&format!("_id:absent-{j}"))))
            .count();
        let rate = false_positives as f64 / f64::from(probes);
        assert!(rate < 0.02, "false-positive rate {rate} after {i} keys");
    }

    #[test]
    fn blocked_bloom_is_sized_by_bits_per_key() {
        let bloom = BlockedBloom::with_capacity(100_000);
        assert_eq!(
            bloom.bytes(),
            (100_000 * BITS_PER_KEY / 8).next_multiple_of(64) as usize
        );
        assert_eq!(
            BlockedBloom::with_capacity(0).bytes(),
            (MIN_KEYS * BITS_PER_KEY / 8) as usize
        );
    }

    /// A dictionary of `ids` `_id` keys and as many `body` keys.
    fn dictionary_with_ids(ids: u64) -> BlockTermDictionary {
        use crate::lexical::index::structures::dictionary::{TermDictionaryBuilder, TermInfo};

        let mut builder = TermDictionaryBuilder::new();
        for i in 0..ids {
            builder.add_term(format!("_id:doc-{i}"), TermInfo::new(i * 16, 8, 1, 1));
            builder.add_term(format!("body:word-{i}"), TermInfo::new(i * 16, 8, 1, 1));
        }
        builder.build().unwrap()
    }

    /// Issue #550: a segment's filter answers "maybe" for every `_id` key of
    /// its segment, and "no" for nearly every other key.
    #[test]
    fn segment_id_filter_never_misses_a_key_of_its_segment() {
        let filter = SegmentIdFilter::from_dictionary(&dictionary_with_ids(5_000)).unwrap();
        for i in 0..5_000 {
            let key = format!("_id:doc-{i}");
            assert!(filter.may_contain(id_key_hash(&key)), "{key}");
        }
        // Neither another id nor another field's key is among its keys.
        let probes = 20_000;
        let false_positives = (0..probes)
            .filter(|j| {
                filter.may_contain(id_key_hash(&format!("_id:absent-{j}")))
                    || filter.may_contain(id_key_hash(&format!("body:word-{j}")))
            })
            .count();
        let rate = false_positives as f64 / f64::from(probes);
        assert!(rate < 0.02, "false-positive rate {rate}");
    }

    /// Issue #550: a segment's filter places a key independently of the
    /// index-wide filter, so the absent keys one mistakes for held ones are
    /// not the ones the other does. Placed alike, a single segment's filter
    /// would equal the index-wide one built from the same keys.
    #[test]
    fn segment_id_filter_errs_independently_of_the_index_wide_filter() {
        let segment = SegmentIdFilter::from_dictionary(&dictionary_with_ids(5_000)).unwrap();
        let mut index_wide = BlockedBloom::with_capacity(5_000);
        for i in 0..5_000 {
            index_wide.insert(id_key_hash(&format!("_id:doc-{i}")));
        }
        let (mut index_wide_false, mut both_false) = (0, 0);
        for j in 0..200_000 {
            let key_hash = id_key_hash(&format!("_id:absent-{j}"));
            if index_wide.may_contain(key_hash) {
                index_wide_false += 1;
                if segment.may_contain(key_hash) {
                    both_false += 1;
                }
            }
        }
        // About 0.1% of absent keys pass a filter, so about 200 pass the
        // index-wide one, and about 0.2 of those the segment's as well.
        assert!(index_wide_false >= 20, "{index_wide_false}");
        assert!(
            both_false <= 5,
            "{both_false} of the {index_wide_false} the index-wide filter passed"
        );
    }

    /// A term dictionary with the `_id` keys `ids`, and another field's.
    fn dictionary_of(ids: std::ops::Range<u64>) -> BlockTermDictionary {
        use crate::lexical::index::structures::dictionary::{TermDictionaryBuilder, TermInfo};

        let mut builder = TermDictionaryBuilder::new();
        for i in ids {
            builder.add_term(format!("_id:doc-{i}"), TermInfo::new(i * 16, 8, 1, 1));
            builder.add_term(format!("body:word-{i}"), TermInfo::new(i * 16, 8, 1, 1));
        }
        builder.build().unwrap()
    }

    /// Issue #2059: a filter that grows by segments of any size misses none
    /// of their keys, keeps answering "no" for nearly every other, and needs
    /// few filters for it.
    #[test]
    fn a_growing_filter_never_misses_a_key() {
        let mut filter = GrowingIdFilter::default();
        assert!(!filter.may_contain(id_key_hash("_id:doc-0")), "empty");
        let mut held = 0;
        for size in [10, 0, 1_500, 3, 9_000, 200].into_iter().chain([1_000; 60]) {
            filter
                .add_keys_of(&dictionary_of(held..held + size))
                .unwrap();
            held += size;
        }
        assert!((3..=6).contains(&filter.blooms.len()), "{:?}", held);
        for bloom in &filter.blooms {
            assert!(bloom.inserted <= bloom.max_keys);
        }
        let missed = (0..held)
            .filter(|i| !filter.may_contain(id_key_hash(&format!("_id:doc-{i}"))))
            .count();
        assert_eq!(missed, 0);

        let probes = 20_000;
        let false_positives = (0..probes)
            .filter(|j| {
                let field = if j % 2 == 0 {
                    "_id:absent"
                } else {
                    "body:word"
                };
                filter.may_contain(id_key_hash(&format!("{field}-{j}")))
            })
            .count();
        // About 0.8% for each of the three filters that are full, and hardly
        // any for the last.
        let rate = false_positives as f64 / f64::from(probes);
        assert!(rate < 0.05, "false-positive rate {rate}");
    }

    /// Issue #550: a cursor walks and counts exactly the `_id` keys, from
    /// `_id:` up to `_id;`, across blocks and next to keys that sort just
    /// outside them.
    #[test]
    fn the_id_keys_are_exactly_the_keys_of_the_id_field() {
        use crate::lexical::index::structures::dictionary::{TermDictionaryBuilder, TermInfo};

        let mut builder = TermDictionaryBuilder::new();
        for key in [
            "_i", "_id", "_id9", "_id;", "_id;x", "_idx", "a:b", "body:c",
        ] {
            builder.add_term(key.to_string(), TermInfo::new(0, 8, 1, 1));
        }
        let mut ids: Vec<String> = (0..1_000).map(|i| format!("_id:{i:04}")).collect();
        ids.push("_id:".to_string());
        for id in &ids {
            builder.add_term(id.clone(), TermInfo::new(0, 8, 1, 1));
        }
        ids.sort();
        let dictionary = builder.build().unwrap();
        assert!(dictionary.block_count() > 7, "{}", dictionary.block_count());

        let mut walked = Vec::new();
        for_each_id_key(&dictionary, |key| walked.push(key.to_string())).unwrap();
        assert_eq!(walked, ids);
        assert_eq!(id_key_count(&dictionary).unwrap(), ids.len() as u64);
    }

    /// Issue #550: a segment whose dictionary holds other fields' keys but
    /// no `_id` key holds none.
    #[test]
    fn segment_id_filter_of_a_segment_without_ids_holds_nothing() {
        use crate::lexical::index::structures::dictionary::{TermDictionaryBuilder, TermInfo};

        let mut builder = TermDictionaryBuilder::new();
        for i in 0..100 {
            builder.add_term(format!("body:word-{i}"), TermInfo::new(i * 16, 8, 1, 1));
        }
        let filter = SegmentIdFilter::from_dictionary(&builder.build().unwrap()).unwrap();
        assert!(filter.bloom.is_none());
        assert!(!filter.may_contain(id_key_hash("_id:doc-0")));
        assert!(!filter.may_contain(id_key_hash("body:word-0")));
    }
}
