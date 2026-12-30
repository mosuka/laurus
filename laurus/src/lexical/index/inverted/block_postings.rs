//! A posting list in format v5, decoded block by block as a reader reaches
//! the blocks (Issue #589).
//!
//! [`BlockPostingList`] holds a list's encoded bytes and decodes a block the
//! first time a reader needs it. [`BlockPostingIterator`] walks it: `next`
//! steps through the current block and decodes the next one only at its
//! end, and `skip_to` gallops over the directory's last doc ids to the block
//! that can hold its target, so the blocks it passes are never decoded. A
//! posting's positions are read when they are asked for, past those of the
//! postings before it in its block, which are not decoded (Issue #2116).
//!
//! A list opened for the posting cache is *shared*: it keeps each decoded
//! block in a slot, so that every iterator over it (the matcher's and the
//! scorer's of one search, and the searches on other threads) decodes a
//! block once. An iterator that has decoded blocks into a cached list tells
//! the cache when it is dropped, so that the cache accounts what the list has
//! grown by (Issue #2084). A list opened without the cache, as a merge reads
//! one, keeps no slots: its iterator decodes each block into one buffer it
//! reuses.
//!
//! The deletions of the reader the list belongs to are applied to a block
//! when it is decoded, so no iterator yields a deleted document. They are
//! fixed for the reader's life, which makes a decoded block valid for as
//! long as the list.

use std::cell::Cell;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, OnceLock};

use crate::error::{LaurusError, Result};
use crate::lexical::index::inverted::core::posting_blocks::{
    BLOCK_LEN, PositionsCursor, PostingBlocks,
};
use crate::lexical::index::inverted::deleted_docs::DeletedDocs;
use crate::lexical::index::inverted::posting_cache::CacheSlot;
use crate::lexical::index::inverted::reader::first_at_or_after;
use crate::lexical::reader::{PostingIterator, fill_postings_one_at_a_time};

/// One block, decoded, with the list's deletions applied.
///
/// The doc ids and frequencies are held in place, so that a block is one
/// allocation, which an iterator reads where it is.
#[derive(Debug)]
pub struct DecodedBlock {
    /// How many live postings the block holds.
    len: usize,
    /// The live postings' doc ids, ascending, in the first `len` entries.
    ids: [u32; BLOCK_LEN],
    /// The live postings' frequencies, in the first `len` entries.
    freqs: [u32; BLOCK_LEN],
    /// Room for what the block's deletions dropped, once a block decoded
    /// here had any: see [`Self::dropped`].
    dropped: Option<Box<Dropped>>,
}

/// What a block's deletions dropped: what the positions of the live postings
/// are found with.
#[derive(Debug)]
struct Dropped {
    /// How many postings the block holds, deleted ones included, or 0 when
    /// its deletions dropped none.
    len: usize,
    /// Each live posting's index in the block, in the first entries.
    orig: [u8; BLOCK_LEN],
    /// Every posting's frequency, deleted ones included, in the first `len`
    /// entries.
    all_freqs: [u32; BLOCK_LEN],
}

impl DecodedBlock {
    /// A block holding no posting.
    fn empty() -> Self {
        DecodedBlock {
            len: 0,
            ids: [0; BLOCK_LEN],
            freqs: [0; BLOCK_LEN],
            dropped: None,
        }
    }

    /// What the block's deletions dropped, or `None` when they dropped
    /// nothing or the list has no positions to find.
    fn dropped(&self) -> Option<&Dropped> {
        self.dropped.as_deref().filter(|dropped| dropped.len > 0)
    }

    /// Heap bytes held.
    fn heap_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self
                .dropped
                .as_ref()
                .map_or(0, |_| std::mem::size_of::<Dropped>())
    }
}

/// A posting list in format v5 whose blocks are decoded as readers reach
/// them (see the [module docs](crate::lexical::index::inverted::block_postings)).
#[derive(Debug)]
pub struct BlockPostingList {
    blocks: PostingBlocks,
    /// The deletions of the reader the list belongs to.
    deleted: Option<Arc<DeletedDocs>>,
    /// One slot per block when the list is shared, holding the block once
    /// decoded; `None` when it is not.
    slots: Option<Box<[OnceLock<Box<DecodedBlock>>]>>,
    /// Heap bytes the slots have come to hold.
    decoded_bytes: AtomicUsize,
    /// What corruption errors name, such as `"segment seg_1: body:fox"`;
    /// empty to name nothing.
    context: String,
    /// Where the posting cache keeps the list, once it does.
    cache_slot: OnceLock<CacheSlot>,
}

impl BlockPostingList {
    /// A list over `blocks`, without deletions.
    ///
    /// # Arguments
    ///
    /// * `blocks` - The opened list.
    /// * `shared` - Whether to keep each decoded block for every iterator
    ///   over the list, as the posting cache does, rather than have each
    ///   iterator decode into its own buffer.
    pub fn new(blocks: PostingBlocks, shared: bool) -> Self {
        Self::with_deletions(blocks, None, shared, String::new())
    }

    /// A list over `blocks`, with the deletions of the reader it belongs to.
    ///
    /// # Arguments
    ///
    /// * `blocks` - The opened list.
    /// * `deleted` - The reader's deletions, fixed for its life.
    /// * `shared` - As for [`Self::new`].
    /// * `context` - What corruption errors name, such as the segment and
    ///   the `field:term`.
    pub(crate) fn with_deletions(
        blocks: PostingBlocks,
        deleted: Option<Arc<DeletedDocs>>,
        shared: bool,
        context: String,
    ) -> Self {
        let slots = shared.then(|| (0..blocks.block_count()).map(|_| OnceLock::new()).collect());
        BlockPostingList {
            blocks,
            deleted,
            slots,
            decoded_bytes: AtomicUsize::new(0),
            context,
            cache_slot: OnceLock::new(),
        }
    }

    /// Have the iterators over the list tell the cache at `slot` what they
    /// decode. A list has one cache: a second slot is ignored.
    pub(crate) fn set_cache_slot(&self, slot: CacheSlot) {
        let _ = self.cache_slot.set(slot);
    }

    /// The opened list.
    pub fn blocks(&self) -> &PostingBlocks {
        &self.blocks
    }

    /// Heap bytes held: the list itself, its slots, and the blocks decoded
    /// into them so far. The encoded bytes are not counted: they are the
    /// segment's, read in place.
    pub fn heap_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.context.capacity()
            + self.slots.as_ref().map_or(0, |slots| {
                slots.len() * std::mem::size_of::<OnceLock<Box<DecodedBlock>>>()
            })
            + self.decoded_bytes.load(Ordering::Relaxed)
    }

    /// An iterator over the list's live postings.
    pub fn iter(self: &Arc<Self>) -> BlockPostingIterator {
        BlockPostingIterator {
            list: Arc::clone(self),
            cur: NonNull::from(&*EMPTY),
            b: 0,
            next_b: 0,
            pos: 0,
            started: false,
            positions: Cell::new(None),
            own: None,
            decoded_before: self.decoded_bytes.load(Ordering::Relaxed),
        }
    }

    /// `error`, naming the list when it is a corruption error.
    fn name(&self, error: LaurusError) -> LaurusError {
        match error {
            LaurusError::Index(msg) if !self.context.is_empty() => {
                LaurusError::Index(format!("{}: {msg}", self.context))
            }
            other => other,
        }
    }

    /// Decode block `b` into `into`, replacing what it held, and drop the
    /// postings of deleted documents.
    fn decode(&self, b: usize, into: &mut DecodedBlock) -> Result<()> {
        into.len = 0;
        if let Some(dropped) = &mut into.dropped {
            dropped.len = 0;
        }
        let len = self
            .blocks
            .decode_block(b, &mut into.ids, &mut into.freqs)
            .map_err(|e| self.name(e))?;
        let deleted = self.deleted.as_deref().filter(|deleted| {
            deleted.may_hold_any(u64::from(into.ids[0])..=u64::from(into.ids[len - 1]))
        });
        let Some(deleted) = deleted else {
            into.len = len;
            return Ok(());
        };
        // Only a list with positions has a use for what is dropped.
        let mut dropped = self.blocks.has_positions().then(|| {
            into.dropped.get_or_insert_with(|| {
                Box::new(Dropped {
                    len: 0,
                    orig: [0; BLOCK_LEN],
                    all_freqs: [0; BLOCK_LEN],
                })
            })
        });
        if let Some(dropped) = &mut dropped {
            dropped.all_freqs = into.freqs;
        }
        // Keep the live postings at the front, in order. Every posting is
        // written, and only a live one moves the end past it: whether a
        // posting is deleted is not predictable, so a branch on it costs more
        // than the write (Issue #2116).
        let mut orig = [0u8; BLOCK_LEN];
        let mut live = 0;
        for i in 0..len {
            let id = into.ids[i];
            into.ids[live] = id;
            into.freqs[live] = into.freqs[i];
            // `i` is below `BLOCK_LEN`, 128.
            orig[live] = i as u8;
            live += usize::from(!deleted.contains(u64::from(id)));
        }
        into.len = live;
        if let Some(dropped) = dropped
            && live < len
        {
            dropped.len = len;
            dropped.orig = orig;
        }
        Ok(())
    }

    /// Block `b` from its slot, decoding it into the slot the first time.
    /// Two threads may decode the same block at once; the first to finish
    /// fills the slot, and the other's copy is dropped. An error leaves the
    /// slot empty.
    fn shared_block<'a>(
        &self,
        slots: &'a [OnceLock<Box<DecodedBlock>>],
        b: usize,
    ) -> Result<&'a DecodedBlock> {
        if let Some(block) = slots[b].get() {
            return Ok(block);
        }
        let mut block = Box::new(DecodedBlock::empty());
        self.decode(b, &mut block)?;
        if block.dropped().is_none() {
            // The block is kept, but not decoded into again.
            block.dropped = None;
        }
        let bytes = block.heap_bytes();
        if slots[b].set(block).is_ok() {
            self.decoded_bytes.fetch_add(bytes, Ordering::Relaxed);
        }
        Ok(slots[b]
            .get()
            .expect("set just above, by this thread or another"))
    }
}

/// The block an iterator holds before its first move and after its last.
static EMPTY: LazyLock<DecodedBlock> = LazyLock::new(DecodedBlock::empty);

/// An iterator over a [`BlockPostingList`]'s live postings (see the
/// [module docs](crate::lexical::index::inverted::block_postings)).
///
/// It reads the current block where it was decoded, in its slot or in the
/// iterator's own buffer, through a pointer: moving to another block costs
/// neither a copy of the block nor a reference count's atomic updates.
///
/// `cost` is the list's posting count before deletions: an exact count
/// would decode every block.
#[derive(Debug)]
pub struct BlockPostingIterator {
    list: Arc<BlockPostingList>,
    /// The current block: `EMPTY` before the first move and after the last,
    /// a block in one of `list`'s slots, or `own`'s block.
    ///
    /// It is valid for as long as the iterator: `EMPTY` is static; a slot,
    /// once filled, keeps its boxed block in place for the life of the list,
    /// which `list` keeps alive; and `own`'s box, once made, stays in place
    /// for the life of the iterator, its contents rewritten only by
    /// [`Self::load`], which then points here again.
    cur: NonNull<DecodedBlock>,
    /// The current block's index.
    b: usize,
    /// The block to decode when the current one runs out.
    next_b: usize,
    /// The current posting's index in the current block.
    pos: usize,
    /// Whether `next` or `skip_to` has been called.
    started: bool,
    /// Where the positions read last in the current block end, or `None`
    /// when none were read in it.
    positions: Cell<Option<PositionsCursor>>,
    /// The buffer the iterator of an unshared list decodes into, reused
    /// from block to block.
    own: Option<Box<DecodedBlock>>,
    /// The list's `decoded_bytes` when the iterator was made.
    decoded_before: usize,
}

/// Tells the list's cache when the list has grown since the iterator was
/// made, by its own decoding or another iterator's (Issue #2084). Every block
/// is decoded by some iterator, which sees at least that block, so once the
/// last iterator is gone the cache has accounted the whole list.
impl Drop for BlockPostingIterator {
    fn drop(&mut self) {
        if let Some(slot) = self.list.cache_slot.get()
            && self.list.decoded_bytes.load(Ordering::Relaxed) > self.decoded_before
        {
            slot.account(&self.list);
        }
    }
}

// SAFETY: `cur` points into `EMPTY`, into a slot of the `BlockPostingList`
// the iterator holds, or into the iterator's own box, all of which are
// `Send + Sync`, and the iterator reads through it only by `&self` or
// `&mut self`, as it would read a field it owned.
unsafe impl Send for BlockPostingIterator {}

impl BlockPostingIterator {
    /// The current block.
    #[inline]
    fn cur(&self) -> &DecodedBlock {
        // SAFETY: valid for as long as the iterator; see `cur`.
        unsafe { self.cur.as_ref() }
    }

    /// The current block's live doc ids.
    #[inline]
    fn ids(&self) -> &[u32] {
        let cur = self.cur();
        &cur.ids[..cur.len]
    }

    /// Make block `b` the current one, at its first posting.
    fn load(&mut self, b: usize) -> Result<()> {
        let list = &self.list;
        let block = match &list.slots {
            Some(slots) => list.shared_block(slots, b).map(NonNull::from),
            None => {
                let own = self
                    .own
                    .get_or_insert_with(|| Box::new(DecodedBlock::empty()));
                list.decode(b, own).map(|()| NonNull::from(&**own))
            }
        };
        match block {
            Ok(block) => {
                self.cur = block;
                self.b = b;
                self.next_b = b + 1;
                self.pos = 0;
                self.positions.set(None);
                Ok(())
            }
            Err(e) => {
                self.exhaust();
                Err(e)
            }
        }
    }

    /// Move past every posting.
    fn exhaust(&mut self) {
        self.cur = NonNull::from(&*EMPTY);
        self.pos = 0;
        self.next_b = self.list.blocks.block_count();
    }

    /// Move to the first live posting of the next block that has one.
    #[cold]
    #[inline(never)]
    fn advance_block(&mut self) -> Result<bool> {
        while self.next_b < self.list.blocks.block_count() {
            self.load(self.next_b)?;
            if self.cur().len > 0 {
                return Ok(true);
            }
        }
        self.exhaust();
        Ok(false)
    }

    /// [`PostingIterator::skip_to`] past the current block: gallop over the
    /// directory to the first block that can hold `target`, and search it.
    #[cold]
    #[inline(never)]
    fn skip_blocks(&mut self, target: u32) -> Result<bool> {
        let b = self
            .list
            .blocks
            .first_block_at_or_after(self.next_b, target);
        if b >= self.list.blocks.block_count() {
            self.exhaust();
            return Ok(false);
        }
        self.load(b)?;
        match self.ids().last() {
            Some(&last) if target <= last => {
                self.pos = first_at_or_after(self.ids(), 0, target);
                Ok(true)
            }
            // The postings at or after `target` in this block were all
            // deleted, so the next live posting is the first of a later
            // block, past this one's last doc id.
            _ => self.advance_block(),
        }
    }
}

impl PostingIterator for BlockPostingIterator {
    fn doc_id(&self) -> u64 {
        let cur = self.cur();
        if self.pos < cur.len {
            u64::from(cur.ids[self.pos])
        } else {
            u64::MAX
        }
    }

    fn term_freq(&self) -> u64 {
        let cur = self.cur();
        if self.pos < cur.len {
            u64::from(cur.freqs[self.pos])
        } else {
            0
        }
    }

    fn positions(&self) -> Result<Vec<u64>> {
        let mut out = Vec::new();
        self.positions_into(&mut out)?;
        Ok(out)
    }

    fn positions_into(&self, out: &mut Vec<u64>) -> Result<()> {
        let block = self.cur();
        if self.pos >= block.len || !self.list.blocks.has_positions() {
            return Ok(());
        }
        let (freqs, i) = match block.dropped() {
            Some(dropped) => (
                &dropped.all_freqs[..dropped.len],
                usize::from(dropped.orig[self.pos]),
            ),
            None => (&block.freqs[..block.len], self.pos),
        };
        let blocks = &self.list.blocks;
        let mut cursor = match self.positions.get() {
            Some(cursor) => cursor,
            None => blocks
                .start_positions(self.b, freqs)
                .map_err(|e| self.list.name(e))?,
        };
        blocks
            .read_positions(freqs, i, &mut cursor, out)
            .map_err(|e| self.list.name(e))?;
        self.positions.set(Some(cursor));
        Ok(())
    }

    fn next(&mut self) -> Result<bool> {
        if !self.started {
            self.started = true;
            return self.advance_block();
        }
        self.pos += 1;
        if self.pos < self.cur().len {
            return Ok(true);
        }
        self.advance_block()
    }

    /// Advance to the first live posting at or after the cursor whose doc
    /// id is at least `target`, staying put when the current one already
    /// is. Inside the current block it gallops over the decoded doc ids;
    /// past it, over the directory, so the blocks between are not decoded.
    fn skip_to(&mut self, target: u64) -> Result<bool> {
        self.started = true;
        let Ok(target) = u32::try_from(target) else {
            // Doc ids fit u32, so no posting is at or after it.
            self.exhaust();
            return Ok(false);
        };
        if let Some(&last) = self.ids().last()
            && target <= last
        {
            self.pos = first_at_or_after(self.ids(), self.pos, target);
            return Ok(true);
        }
        self.skip_blocks(target)
    }

    fn cost(&self) -> u64 {
        self.list.blocks.len() as u64
    }

    /// Copies the postings at once from the decoded blocks, crossing into
    /// later blocks as it goes (Issue #588), up to the first doc id at or
    /// past `upto` (Issue #2024), which it finds by galloping over the
    /// block's doc ids. Before the first `next()` it reads one posting at a
    /// time, as the trait's default does.
    fn fill_until(
        &mut self,
        upto: u64,
        docs: &mut [u64],
        tfs: &mut [f32],
    ) -> Result<(usize, bool)> {
        if !self.started {
            return fill_postings_one_at_a_time(self, upto, docs, tfs);
        }
        let capacity = docs.len().min(tfs.len());
        let mut n = 0;
        loop {
            let cur = self.cur();
            let len = cur.len;
            if self.pos >= len {
                return Ok((n, false));
            }
            let room = (len - self.pos).min(capacity - n);
            if room == 0 {
                return Ok((n, true));
            }
            let ids = &cur.ids[self.pos..self.pos + room];
            // Doc ids are `u32`, so a limit past them takes the whole room.
            let take = match u32::try_from(upto) {
                Ok(upto) if upto <= ids[room - 1] => first_at_or_after(ids, 0, upto),
                _ => room,
            };
            let freqs = &cur.freqs[self.pos..self.pos + take];
            for ((doc, tf), (&id, &freq)) in docs[n..n + take]
                .iter_mut()
                .zip(&mut tfs[n..n + take])
                .zip(ids[..take].iter().zip(freqs))
            {
                *doc = u64::from(id);
                *tf = freq as f32;
            }
            n += take;
            self.pos += take;
            if self.pos == len && !self.advance_block()? {
                return Ok((n, false));
            }
            if take < room || n == capacity {
                return Ok((n, true));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexical::index::inverted::core::posting::{
        DecodedPostingList, Posting, PostingList,
    };
    use crate::lexical::index::inverted::core::posting_blocks::EncodeScratch;
    use crate::lexical::index::inverted::reader::InvertedIndexPostingIterator;
    use bytes::Bytes;
    use roaring::RoaringTreemap;

    /// A deterministic xorshift generator.
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    /// A list of `n` postings with random gaps and frequencies; every third
    /// posting has no positions when `positions` is set.
    fn random_list(n: usize, positions: bool, rng: &mut Rng) -> PostingList {
        let mut list = PostingList::new("body:t".to_string());
        let mut doc = rng.below(3);
        for i in 0..n {
            doc += 1 + if rng.below(8) == 0 {
                rng.below(2000)
            } else {
                rng.below(4)
            };
            let freq = 1 + rng.below(4) as u32;
            let posting = if positions && i % 3 != 2 {
                let mut at = rng.below(5) as u32;
                Posting::with_positions(
                    doc,
                    (0..freq)
                        .map(|_| {
                            at += rng.below(9) as u32;
                            at
                        })
                        .collect(),
                )
            } else {
                Posting::with_frequency(doc, freq)
            };
            list.add_posting(posting);
        }
        list
    }

    fn encode(list: &PostingList) -> PostingBlocks {
        let mut out = Vec::new();
        list.encode_v5(&mut out, &mut EncodeScratch::default())
            .unwrap();
        PostingBlocks::open(Bytes::from(out), u64::MAX).unwrap()
    }

    /// Random deletions: about `percent`% of the list's documents, and
    /// sometimes every document of one block.
    fn random_deletions(list: &PostingList, percent: u64, rng: &mut Rng) -> RoaringTreemap {
        let mut ids = RoaringTreemap::new();
        for posting in &list.postings {
            if rng.below(100) < percent {
                ids.insert(posting.doc_id);
            }
        }
        if list.postings.len() > 2 * BLOCK_LEN && rng.below(2) == 0 {
            for posting in &list.postings[BLOCK_LEN..2 * BLOCK_LEN] {
                ids.insert(posting.doc_id);
            }
        }
        ids
    }

    fn deleted_docs(list: &PostingList, ids: RoaringTreemap) -> Arc<DeletedDocs> {
        let first = list.postings.first().map_or(0, |p| p.doc_id);
        let last = list.postings.last().map_or(0, |p| p.doc_id);
        Arc::new(DeletedDocs::new(
            ids,
            first,
            last,
            list.postings.len() as u64,
        ))
    }

    /// [`deleted_docs`] of a segment whose range is too wide for its
    /// documents to have a bitset.
    fn deleted_docs_without_bits(list: &PostingList, ids: RoaringTreemap) -> Arc<DeletedDocs> {
        let last = list.postings.last().map_or(0, |p| p.doc_id);
        let deleted = DeletedDocs::new(ids, 0, last, 1);
        assert!(!deleted.has_bits());
        Arc::new(deleted)
    }

    /// The flat iterator over `list` without the documents in `deleted`:
    /// the oracle.
    fn oracle(list: &PostingList, deleted: &RoaringTreemap) -> InvertedIndexPostingIterator {
        let mut live = list.clone();
        live.postings.retain(|p| !deleted.contains(p.doc_id));
        InvertedIndexPostingIterator::from_decoded_soa(DecodedPostingList::from_posting_list(&live))
    }

    /// Apply one random move to both iterators and assert they agree. The
    /// first move is `next` or `skip_to`: before it, `doc_id` is undefined,
    /// and so is `fill_block`, which starts from it.
    fn random_move(
        rng: &mut Rng,
        ours: &mut dyn PostingIterator,
        theirs: &mut dyn PostingIterator,
        max_doc: u64,
        first: bool,
        label: &str,
    ) -> bool {
        let (a, b) = match rng.below(if first { 8 } else { 10 }) {
            0..=3 => (ours.next().unwrap(), theirs.next().unwrap()),
            4..=7 => {
                let current = if first {
                    0
                } else {
                    theirs.doc_id().min(max_doc)
                };
                let target = match rng.below(6) {
                    0 => current,
                    // Behind the cursor, which must not move back.
                    5 => current.saturating_sub(rng.below(300)),
                    1 => current + 1 + rng.below(4),
                    2 => current + rng.below(600),
                    3 => current + rng.below(max_doc + 2),
                    _ => u64::from(u32::MAX) + 1 + rng.below(4),
                };
                (
                    ours.skip_to(target).unwrap(),
                    theirs.skip_to(target).unwrap(),
                )
            }
            _ => {
                let size = 1 + rng.below(300) as usize;
                let (mut d1, mut t1) = (vec![0u64; size], vec![0f32; size]);
                let (mut d2, mut t2) = (vec![0u64; size], vec![0f32; size]);
                // Without a limit, or up to one near the cursor, inside a
                // block or past it, or past every doc id (Issue #2024).
                let current = if first {
                    0
                } else {
                    theirs.doc_id().min(max_doc)
                };
                let upto = match rng.below(6) {
                    0 | 1 => u64::MAX,
                    2 => current + rng.below(4),
                    3 => current + rng.below(600),
                    4 => current + rng.below(max_doc + 2),
                    _ => u64::from(u32::MAX) + rng.below(4),
                };
                let ra = ours.fill_until(upto, &mut d1, &mut t1).unwrap();
                let rb = theirs.fill_until(upto, &mut d2, &mut t2).unwrap();
                assert_eq!(ra, rb, "{label}: fill_until({upto}) result");
                assert_eq!(d1[..ra.0], d2[..rb.0], "{label}: fill_until docs");
                assert_eq!(t1[..ra.0], t2[..rb.0], "{label}: fill_until freqs");
                (ra.1, rb.1)
            }
        };
        assert_eq!(a, b, "{label}: move result");
        if !a {
            return false;
        }
        assert_eq!(ours.doc_id(), theirs.doc_id(), "{label}: doc id");
        assert_eq!(ours.term_freq(), theirs.term_freq(), "{label}: freq");
        if rng.below(2) == 0 {
            // The positions read next are further on in the block.
            return true;
        }
        assert_eq!(
            ours.positions().unwrap(),
            theirs.positions().unwrap(),
            "{label}: positions"
        );
        let mut into = vec![7];
        ours.positions_into(&mut into).unwrap();
        let mut expected = vec![7];
        theirs.positions_into(&mut expected).unwrap();
        assert_eq!(into, expected, "{label}: positions_into");
        true
    }

    /// Random sequences of `next`, `skip_to` and `fill_until` (with no limit,
    /// `fill_block`) move the block iterator exactly as they move the flat
    /// iterator over the same live postings, shared or not, with and without
    /// deletions.
    #[test]
    fn moves_as_the_flat_iterator_does() {
        let mut rng = Rng(589);
        for round in 0..240 {
            let n = match round % 6 {
                0 => rng.below(4) as usize,
                1 => 127 + rng.below(4) as usize,
                2 => 255 + rng.below(4) as usize,
                _ => rng.below(5000) as usize,
            };
            let positions = round % 2 == 0;
            let list = random_list(n, positions, &mut rng);
            let deleted = if round % 3 == 0 {
                RoaringTreemap::new()
            } else {
                random_deletions(&list, [5, 40, 95][round % 3], &mut rng)
            };
            let shared = round % 4 < 2;
            let block_list = Arc::new(BlockPostingList::with_deletions(
                encode(&list),
                (!deleted.is_empty()).then(|| deleted_docs(&list, deleted.clone())),
                shared,
                String::new(),
            ));
            let max_doc = list.postings.last().map_or(0, |p| p.doc_id);
            let label = format!("round {round} n={n} shared={shared}");
            let mut ours = block_list.iter();
            let mut theirs = oracle(&list, &deleted);
            assert_eq!(ours.cost(), n as u64, "{label}");
            for step in 0..400 {
                if !random_move(&mut rng, &mut ours, &mut theirs, max_doc, step == 0, &label) {
                    break;
                }
            }
            // A second iterator over the same list, as the scorer's is,
            // walks it from the start again.
            let mut second = block_list.iter();
            let mut theirs = oracle(&list, &deleted);
            let mut first = true;
            while random_move(&mut rng, &mut second, &mut theirs, max_doc, first, &label) {
                first = false;
            }
        }
    }

    /// Walking a whole list yields exactly its live postings, in order, with
    /// their positions, after deletions anywhere: on a block's edges, every
    /// posting of a block, and all of them.
    #[test]
    fn yields_every_live_posting_and_no_deleted_one() {
        let mut rng = Rng(7);
        let list = random_list(700, true, &mut rng);
        let ids: Vec<u64> = list.postings.iter().map(|p| p.doc_id).collect();
        let cases: Vec<(&str, Vec<u64>)> = vec![
            (
                "block edges",
                vec![ids[0], ids[127], ids[128], ids[255], ids[256], ids[699]],
            ),
            ("block 1", ids[128..256].to_vec()),
            ("blocks 0 and 2", [&ids[..128], &ids[256..384]].concat()),
            ("all", ids.clone()),
        ];
        for (label, deleted) in cases {
            let deleted: RoaringTreemap = deleted.into_iter().collect();
            for (shared, bits) in [(false, true), (true, true), (false, false), (true, false)] {
                let deleted_docs = if bits {
                    deleted_docs(&list, deleted.clone())
                } else {
                    deleted_docs_without_bits(&list, deleted.clone())
                };
                let block_list = Arc::new(BlockPostingList::with_deletions(
                    encode(&list),
                    Some(deleted_docs),
                    shared,
                    String::new(),
                ));
                let mut iter = block_list.iter();
                let mut seen = Vec::new();
                while iter.next().unwrap() {
                    seen.push((iter.doc_id(), iter.positions().unwrap()));
                }
                let expected: Vec<(u64, Vec<u64>)> = list
                    .postings
                    .iter()
                    .filter(|p| !deleted.contains(p.doc_id))
                    .map(|p| {
                        let positions = p.positions.as_deref().unwrap_or(&[]);
                        (p.doc_id, positions.iter().map(|&v| u64::from(v)).collect())
                    })
                    .collect();
                assert_eq!(seen, expected, "{label}, shared={shared}, bits={bits}");
                assert_eq!(iter.doc_id(), u64::MAX, "{label}");
            }
        }
    }

    /// Iterators over a shared list decode each block once between them,
    /// and only the blocks they reach; the list's memory grows by what they
    /// decode.
    #[test]
    fn a_shared_list_decodes_each_block_once_and_only_those_reached() {
        let mut rng = Rng(3);
        let list = random_list(1000, true, &mut rng);
        let block_list = Arc::new(BlockPostingList::new(encode(&list), true));
        let decoded = |list: &BlockPostingList| {
            list.slots
                .as_ref()
                .unwrap()
                .iter()
                .filter(|slot| slot.get().is_some())
                .count()
        };
        let before = block_list.heap_bytes();
        let mut first = block_list.iter();
        // Into block 5, past blocks 0 to 4.
        let target = list.postings[5 * BLOCK_LEN + 3].doc_id;
        assert!(first.skip_to(target).unwrap());
        assert_eq!(first.doc_id(), target);
        assert_eq!(decoded(&block_list), 1, "only block 5 is decoded");
        let after_one = block_list.heap_bytes();
        assert!(after_one > before);
        first.positions().unwrap();
        assert_eq!(block_list.heap_bytes(), after_one, "positions are not kept");

        let mut second = block_list.iter();
        assert!(second.skip_to(target).unwrap());
        assert_eq!(second.ids(), first.ids(), "the same block");
        assert_eq!(decoded(&block_list), 1);

        // Threads walking the whole list share every block.
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let list = Arc::clone(&block_list);
                scope.spawn(move || {
                    let mut iter = list.iter();
                    let mut count = 0;
                    while iter.next().unwrap() {
                        count += 1;
                    }
                    assert_eq!(count, 1000);
                });
            }
        });
        assert_eq!(decoded(&block_list), block_list.blocks().block_count());
    }

    /// An unshared list's iterator reuses one buffer, and keeps no slots.
    #[test]
    fn an_unshared_iterator_reuses_its_buffer() {
        let mut rng = Rng(4);
        let list = random_list(600, false, &mut rng);
        let block_list = Arc::new(BlockPostingList::new(encode(&list), false));
        assert!(block_list.slots.is_none());
        let mut iter = block_list.iter();
        assert!(iter.next().unwrap());
        let buffer = iter.own.as_deref().map(std::ptr::from_ref);
        assert!(buffer.is_some());
        while iter.next().unwrap() {
            assert_eq!(
                iter.own.as_deref().map(std::ptr::from_ref),
                buffer,
                "block {}",
                iter.b
            );
        }
    }

    /// A corrupt block fails the move into it, naming the list, and the
    /// blocks before it are served.
    #[test]
    fn a_corrupt_block_fails_the_move_into_it() {
        let mut rng = Rng(5);
        let list = random_list(400, false, &mut rng);
        let mut out = Vec::new();
        list.encode_v5(&mut out, &mut EncodeScratch::default())
            .unwrap();
        let blocks = PostingBlocks::open(Bytes::from(out.clone()), u64::MAX).unwrap();
        // Block 1's first byte, its doc-id bit width, made 33. The directory
        // follows the header (term, total frequency, count, flags): the
        // blocks' last doc ids, then their doc/freq ends, whose first is
        // where block 1 starts in the doc/freq area after the directory.
        let read = crate::util::varint::read_varint;
        let mut at = 0;
        at += read(&out, &mut at, "t").unwrap() as usize;
        read(&out, &mut at, "t").unwrap();
        read(&out, &mut at, "t").unwrap();
        let dir = at + 1;
        let count = blocks.block_count();
        assert_eq!(count, 4);
        let ends = dir + 4 * count;
        let block_1 = u32::from_le_bytes(out[ends..ends + 4].try_into().unwrap()) as usize;
        let df_start = dir + 8 * count;
        out[df_start + block_1] = 33;
        for shared in [false, true] {
            let corrupt = PostingBlocks::open(Bytes::from(out.clone()), u64::MAX).unwrap();
            let block_list = Arc::new(BlockPostingList::with_deletions(
                corrupt,
                None,
                shared,
                "segment seg_9: body:t".to_string(),
            ));
            let mut iter = block_list.iter();
            for _ in 0..BLOCK_LEN {
                assert!(iter.next().unwrap());
            }
            match iter.next() {
                Err(LaurusError::Index(msg)) => {
                    assert!(msg.starts_with("segment seg_9: body:t: "), "{msg}");
                    assert!(msg.contains("33 bits"), "{msg}");
                }
                other => panic!("shared={shared}: {other:?}"),
            }
            let mut skipper = block_list.iter();
            let target = list.postings[BLOCK_LEN + 1].doc_id;
            assert!(skipper.skip_to(target).is_err(), "shared={shared}");
            // Block 2 is past the corrupt one and decodes.
            let mut past = block_list.iter();
            assert!(past.skip_to(list.postings[2 * BLOCK_LEN].doc_id).unwrap());
        }
    }

    /// Reading the positions of one posting finds that those of its block do
    /// not add up, and names the list.
    #[test]
    fn positions_that_do_not_add_up_fail_any_read_of_them() {
        let mut list = PostingList::new("body:t".to_string());
        for doc in 0..100 {
            list.add_posting(Posting::with_positions(doc, vec![1, 5]));
        }
        let mut out = Vec::new();
        list.encode_v5(&mut out, &mut EncodeScratch::default())
            .unwrap();
        // The last position of the list goes on past its end.
        *out.last_mut().unwrap() |= 0x80;
        for shared in [false, true] {
            let blocks = PostingBlocks::open(Bytes::from(out.clone()), u64::MAX).unwrap();
            let block_list = Arc::new(BlockPostingList::with_deletions(
                blocks,
                None,
                shared,
                "segment seg_9: body:t".to_string(),
            ));
            let mut iter = block_list.iter();
            assert!(iter.skip_to(3).unwrap());
            match iter.positions() {
                Err(LaurusError::Index(msg)) => {
                    assert!(msg.starts_with("segment seg_9: body:t: "), "{msg}");
                    assert!(msg.contains("make 200 positions"), "{msg}");
                }
                other => panic!("shared={shared}: {other:?}"),
            }
        }
    }

    /// `skip_to` and `next` on an empty list, and targets past `u32::MAX`.
    #[test]
    fn edges() {
        let empty = Arc::new(BlockPostingList::new(
            encode(&PostingList::new("body:none".to_string())),
            true,
        ));
        let mut iter = empty.iter();
        assert!(!iter.next().unwrap());
        assert!(!iter.skip_to(0).unwrap());
        assert_eq!(iter.doc_id(), u64::MAX);
        assert_eq!(iter.cost(), 0);
        let mut docs = [0u64; 4];
        let mut tfs = [0f32; 4];
        assert_eq!(iter.fill_block(&mut docs, &mut tfs).unwrap(), (0, false));

        let mut rng = Rng(6);
        let list = random_list(300, false, &mut rng);
        let block_list = Arc::new(BlockPostingList::new(encode(&list), true));
        let mut iter = block_list.iter();
        assert!(!iter.skip_to(u64::from(u32::MAX) + 1).unwrap());
        assert!(!iter.next().unwrap(), "an exhausted iterator stays so");
        assert!(!iter.skip_to(0).unwrap());
    }
}
