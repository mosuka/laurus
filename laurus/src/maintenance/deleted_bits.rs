//! A bit for each deleted document, read without a lock (Issue #2137).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use roaring::RoaringTreemap;

/// `log2` of the ids that a chunk covers.
const CHUNK_SHIFT: u32 = 16;

/// The words of a chunk, 8 KiB.
const CHUNK_WORDS: usize = (1 << CHUNK_SHIFT) / u64::BITS as usize;

/// The most chunks, which take 64 MiB and cover 2^29 ids.
///
/// An [`Engine`](crate::Engine) numbers its documents from 1 on. But a caller
/// of a [`VectorStore`](crate::vector::store::VectorStore) chooses the ids,
/// and each of them can need a chunk of its own, also if it is only put: a put
/// marks the id as deleted, then takes the mark off.
const MAX_CHUNKS: usize = 1 << 13;

/// The buckets of [`DeletedBits`]. With 20 of them, an id of almost up to
/// 2^36 can have a bit. The last bucket is an array of 8 MiB, made only for
/// an id that belongs there.
const BUCKETS: usize = 20;

/// The bits of 65,536 neighboring ids.
type Chunk = [AtomicU64; CHUNK_WORDS];

/// The chunks of a bucket, each made when the first of its ids is deleted.
type Bucket = Box<[OnceLock<Box<Chunk>>]>;

/// The deleted documents as one bit for each id, next to the set of a
/// [`DeletionBitmap`](super::deletion::DeletionBitmap).
///
/// A vector search checks up to hundreds of thousands of documents, and
/// searches run at the same time. So [`Self::get`] neither waits nor writes
/// to memory that other searches read. Changes are made in place, so they
/// cost the same however many documents are deleted.
///
/// Bucket `b` holds the `2^b` chunks from chunk number `2^b - 1` on. A bucket
/// or a chunk never moves once it is there, so a growing index never makes a
/// reader wait either.
///
/// Only one thread at a time may change the bits, which the write lock of the
/// set ensures.
///
/// The alignment keeps the buckets off the cache lines of the fields that
/// each change of the bitmap writes.
#[derive(Debug)]
#[repr(align(128))]
pub(super) struct DeletedBits {
    buckets: [OnceLock<Bucket>; BUCKETS],
    /// How many chunks there are.
    chunks: AtomicUsize,
    /// Whether a document was deleted that has no bit, because its id is too
    /// great or there are [`MAX_CHUNKS`].
    partial: AtomicBool,
}

/// Where the bit of an id is.
struct Place {
    bucket: usize,
    /// The place of the chunk in the bucket.
    chunk: usize,
    /// The place of the word in the chunk.
    word: usize,
    mask: u64,
}

impl Place {
    /// Where the bit of `id` is. There is no such bucket if the id is too
    /// great to have a bit.
    #[inline]
    fn of(id: u64) -> Self {
        let number = (id >> CHUNK_SHIFT) + 1;
        let bucket = number.ilog2();
        Place {
            bucket: bucket as usize,
            chunk: (number ^ (1 << bucket)) as usize,
            word: (id / u64::from(u64::BITS)) as usize % CHUNK_WORDS,
            mask: 1 << (id % u64::from(u64::BITS)),
        }
    }
}

impl DeletedBits {
    /// Bits by which no document is deleted.
    pub(super) fn new() -> Self {
        DeletedBits {
            buckets: [const { OnceLock::new() }; BUCKETS],
            chunks: AtomicUsize::new(0),
            partial: AtomicBool::new(false),
        }
    }

    /// Whether the document is deleted, or `None` if only the set tells.
    ///
    /// Sees every [`Self::set`] that happened before the call.
    #[inline]
    pub(super) fn get(&self, id: u64) -> Option<bool> {
        let place = Place::of(id);
        match self.chunk(&place) {
            Some(words) => Some(words[place.word].load(Ordering::Relaxed) & place.mask != 0),
            None if self.partial.load(Ordering::Relaxed) => None,
            None => Some(false),
        }
    }

    /// Mark the document as deleted, or take the mark off.
    pub(super) fn set(&self, id: u64, deleted: bool) {
        let place = Place::of(id);
        if deleted {
            if let Some(words) = self.chunk_or_new(&place) {
                words[place.word].fetch_or(place.mask, Ordering::Relaxed);
            }
        } else if let Some(words) = self.chunk(&place) {
            words[place.word].fetch_and(!place.mask, Ordering::Relaxed);
        }
    }

    /// The chunk at `place`, if it was made.
    #[inline]
    fn chunk(&self, place: &Place) -> Option<&Chunk> {
        let chunks = self.buckets.get(place.bucket)?.get()?;
        chunks[place.chunk].get().map(|words| &**words)
    }

    /// The chunk at `place`, made if it was not, or `None` if it cannot be.
    fn chunk_or_new(&self, place: &Place) -> Option<&Chunk> {
        if let Some(words) = self.chunk(place) {
            return Some(words);
        }
        let bucket = self.buckets.get(place.bucket);
        let Some(bucket) = bucket.filter(|_| self.chunks.load(Ordering::Relaxed) < MAX_CHUNKS)
        else {
            self.partial.store(true, Ordering::Relaxed);
            return None;
        };
        self.chunks.fetch_add(1, Ordering::Relaxed);
        let chunks = bucket.get_or_init(|| {
            let places = 1_usize << place.bucket;
            (0..places).map(|_| OnceLock::new()).collect()
        });
        let no_bits = || Box::new([const { AtomicU64::new(0) }; CHUNK_WORDS]);
        Some(chunks[place.chunk].get_or_init(no_bits))
    }

    /// The bytes that the buckets and the chunks take, without `self`.
    pub(super) fn heap_bytes(&self) -> usize {
        let buckets = self.buckets.iter().filter_map(OnceLock::get);
        buckets.map(|chunks| size_of_val(&**chunks)).sum::<usize>()
            + self.chunks.load(Ordering::Relaxed) * size_of::<Chunk>()
    }
}

impl From<&RoaringTreemap> for DeletedBits {
    /// The bits of the ids in `docs`.
    fn from(docs: &RoaringTreemap) -> Self {
        let bits = Self::new();
        // The ids ascend, so those of a chunk follow each other.
        let mut ids = docs.iter().peekable();
        while let Some(&first) = ids.peek() {
            // Without a chunk for these ids, there is none for greater ones.
            let Some(words) = bits.chunk_or_new(&Place::of(first)) else {
                break;
            };
            while let Some(id) = ids.next_if(|id| id >> CHUNK_SHIFT == first >> CHUNK_SHIFT) {
                // Nobody else has the bits yet, so this is enough, and
                // cheaper than `fetch_or`.
                let place = Place::of(id);
                let word = words[place.word].load(Ordering::Relaxed);
                words[place.word].store(word | place.mask, Ordering::Relaxed);
            }
        }
        bits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first id that is too great to have a bit.
    const END: u64 = ((1 << BUCKETS) - 1) << CHUNK_SHIFT;

    /// The size of a place for a chunk.
    const PLACE: usize = size_of::<OnceLock<Box<Chunk>>>();

    /// The ids at the edges of a word, a chunk, a bucket and the bits.
    fn edges() -> Vec<u64> {
        let words = [0, 1, 62, 63, 64, 65];
        let chunks = (1..=8).map(|chunk| chunk << CHUNK_SHIFT);
        let buckets = (4..BUCKETS).map(|bucket| ((1 << bucket) - 1) << CHUNK_SHIFT);
        let edges = chunks.chain(buckets);
        words
            .into_iter()
            .chain(edges.flat_map(|id| [id - 1, id, id + 1]))
            .chain([END - 1])
            .collect()
    }

    /// Issue #2137: after any changes, the bits say about each id what the
    /// set says, also where chunks and buckets meet. They leave only ids to
    /// the set that have no chunk, and only after such a one was deleted.
    #[test]
    fn the_bits_follow_the_set() {
        let edges = edges();
        let great = [END, END + 1, 1 << 36, 1 << 40, u64::MAX - 1];
        let bits = DeletedBits::new();
        let mut docs = RoaringTreemap::new();
        let mut state = 2137_u64;
        for step in 0..30_000 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            // At the edges, in the first three chunks and, in the last third
            // of the steps, beyond the bits.
            let random = state >> 33;
            let id = match step % 3 {
                0 => edges[random as usize % edges.len()],
                1 if step > 20_000 => great[random as usize % great.len()],
                _ => random % (3 << CHUNK_SHIFT),
            };
            let deleted = state >> 32 & 1 == 1;
            if deleted {
                docs.insert(id);
            } else {
                docs.remove(id);
            }
            bits.set(id, deleted);
            let said = bits.get(id);
            assert_eq!(said.unwrap_or(deleted), deleted, "step {step}, id {id}");
            assert!(said.is_some() || id >= END, "step {step}, id {id}");
            if step == 20_000 {
                assert!(great.iter().all(|&id| bits.get(id) == Some(false)));
            }
        }

        let made_at_once = DeletedBits::from(&docs);
        let near = 0..(4 << CHUNK_SHIFT);
        for id in near.chain(edges).chain(great) {
            for bits in [&bits, &made_at_once] {
                let expected = docs.contains(id);
                assert_eq!(bits.get(id).unwrap_or(expected), expected, "id {id}");
                assert!(bits.get(id).is_some() || id >= 3 << CHUNK_SHIFT, "id {id}");
            }
        }
    }

    /// Issue #2137: a chunk is made for the first deletion among its ids
    /// only, and taking a mark off makes none.
    #[test]
    fn only_deletions_take_memory() {
        let bits = DeletedBits::new();
        bits.set(7, false);
        bits.set(END, true);
        assert_eq!(bits.heap_bytes(), 0);
        for id in [7, 65_535] {
            bits.set(id, true);
            assert_eq!(bits.heap_bytes(), 8_192 + PLACE);
        }
        bits.set(7, false);
        assert_eq!(bits.heap_bytes(), 8_192 + PLACE);
    }

    /// Issue #2137: ids that are spread so far that each needs a chunk of its
    /// own take at most 64 MiB, whether they stay deleted or not. The set
    /// answers for those that are left without a bit.
    #[test]
    fn spread_ids_take_no_more_than_the_limit() {
        let id = |nth: u64| nth << CHUNK_SHIFT | 5;
        let past_limit = MAX_CHUNKS as u64 + 100;
        let bits = DeletedBits::new();
        for nth in 0..past_limit {
            bits.set(id(nth), true);
            if nth % 2 == 0 {
                bits.set(id(nth), false);
            }
        }
        let docs = RoaringTreemap::from_iter((0..past_limit).map(id));
        let made_at_once = DeletedBits::from(&docs);
        let arrays = past_limit.next_power_of_two() as usize * PLACE;
        for bits in [&bits, &made_at_once] {
            assert!(bits.heap_bytes() <= (64 << 20) + arrays);
            assert_eq!(bits.get(id(MAX_CHUNKS as u64 - 1)), Some(true));
            assert_eq!(bits.get(id(MAX_CHUNKS as u64 - 1) + 1), Some(false));
            assert_eq!(bits.get(id(MAX_CHUNKS as u64)), None);
            assert_eq!(bits.get(id(1 << 19)), None);
        }
        assert_eq!(bits.get(id(0)), Some(false));
        assert_eq!(made_at_once.get(id(0)), Some(true));
    }
}
