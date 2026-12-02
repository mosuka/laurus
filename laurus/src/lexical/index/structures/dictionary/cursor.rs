//! A cursor over the keys of a [`BlockTermDictionary`](super::BlockTermDictionary),
//! in ascending order (Issue #550).
//!
//! The cursor walks the BlockSection in place: it rebuilds each key from its
//! front coding into one buffer, and decodes a key's entry only when asked.
//! A seek finds the block through the block index, as an exact lookup does,
//! and decodes that block's keys up to the first one at or above the target.
//!
//! Multi-term expansion, merge, the `_id` filters and the term enumerator
//! walk the keys this way, so that none of them needs a key or an entry kept
//! in memory for every term.

use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;

use crate::error::Result;
use crate::lexical::index::structures::dictionary::TermInfo;

use super::block_index::{BlockIndex, Place, block_terms, malformed, read_length};
use super::block_reader::BlockReader;

/// A position among the keys of a dictionary, in ascending order, made by
/// [`BlockTermDictionary::seek`](super::BlockTermDictionary::seek) (Issue
/// #550).
///
/// It shares the dictionary's BlockSection and block index, so it does not
/// borrow the dictionary. A BlockSection read in place from a mapped file
/// stays mapped, with the segment's lease, while a cursor over it lives.
/// Past the last key, [`Self::key`] is `None`.
pub(crate) struct TermCursor {
    /// The dictionary's BlockSection.
    blocks: Bytes,
    /// The dictionary's block index.
    index: Arc<BlockIndex>,
    /// The number of blocks in the dictionary.
    block_count: usize,
    /// The number of terms in the dictionary.
    term_count: u64,
    /// The block the current key is in; `block_count` past the last key.
    block: usize,
    /// Where that block starts within `blocks`.
    start: usize,
    /// How many terms that block holds.
    block_term_count: usize,
    /// Where that block's front-coded terms end within `blocks`.
    front_coded_end: usize,
    /// Where the next key's front coding starts within `blocks`.
    next: usize,
    /// The current key's position within its block.
    inner: usize,
    /// The current key, in its first `key_len` bytes. It is kept at least
    /// [`COPY`] bytes longer than the key, so that a suffix of up to `COPY`
    /// bytes is copied in as a whole `COPY` bytes, the bytes past the key
    /// left unread.
    key: Vec<u8>,
    /// The length of the current key.
    key_len: usize,
}

/// The bytes [`TermCursor::advance`] copies at once, which covers nearly
/// every suffix of a front-coded key.
const COPY: usize = 16;

/// A term's frequencies, decoded without the rest of its entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TermFrequencies {
    /// How many documents hold the term.
    pub(crate) doc_frequency: u64,
    /// How many times the term occurs in all documents.
    pub(crate) total_frequency: u64,
}

impl TermCursor {
    /// A cursor at the first key of `blocks` at or above `target`.
    ///
    /// # Errors
    ///
    /// [`crate::error::LaurusError::Index`] when a block it reads is
    /// malformed, which a dictionary's blocks never are: building one
    /// encodes them, and loading one decodes and checks each.
    pub(super) fn seek(
        blocks: Bytes,
        index: Arc<BlockIndex>,
        term_count: u64,
        target: &[u8],
    ) -> Result<Self> {
        let place = index.place(&blocks, target)?;
        let mut cursor = Self {
            blocks,
            block_count: index.len(),
            index,
            term_count,
            block: 0,
            start: 0,
            block_term_count: 0,
            front_coded_end: 0,
            next: 0,
            inner: 0,
            key: Vec::new(),
            key_len: 0,
        };
        match place {
            Place::Before(block) => cursor.enter(block)?,
            Place::In(block) => {
                cursor.enter(block)?;
                // Every key of the blocks after `block` is above `target`,
                // so this stops within `block` or at the next block's first.
                while cursor.key().is_some_and(|key| key.as_bytes() < target) {
                    cursor.advance()?;
                }
            }
        }
        Ok(cursor)
    }

    /// The current key, `None` past the last one.
    #[inline]
    pub(crate) fn key(&self) -> Option<&str> {
        if self.block == self.block_count {
            return None;
        }
        let key = &self.key[..self.key_len];
        debug_assert!(std::str::from_utf8(key).is_ok(), "{key:?}");
        // SAFETY: every key of a dictionary is valid UTF-8. The builder
        // takes its keys as `String`s, and loading a dictionary decodes each
        // block's keys as this cursor does, rejecting one that is not valid
        // UTF-8 (Issue #1235). The BlockSection never changes afterwards: a
        // heap copy is the dictionary's own, and one read in place is a
        // mapped `.dict` (Issue #550), a published segment file, which the
        // index never writes again and, as for every file `FileStorage`
        // maps, nothing else may write while it is mapped. The first
        // `key_len` bytes of `key` hold a whole key whenever this is
        // reached.
        Some(unsafe { std::str::from_utf8_unchecked(key) })
    }

    /// The ordinal of the current key; the dictionary's term count past the
    /// last one.
    pub(crate) fn ordinal(&self) -> u64 {
        if self.block == self.block_count {
            return self.term_count;
        }
        self.index.first_ordinal(self.block) + self.inner as u64
    }

    /// Move to the next key. Past the last key it stays there.
    ///
    /// Inlined into the walks over keys, which call it once per key: the
    /// next key within the block, whose two lengths take a byte each and
    /// whose suffix takes at most [`COPY`] bytes, as nearly every key's do,
    /// is rebuilt here with one copy of `COPY` bytes, and everything else is
    /// left to [`Self::advance_slow`].
    ///
    /// # Errors
    ///
    /// [`crate::error::LaurusError::Index`] when the next key's front coding
    /// is malformed, which a dictionary's cursor never meets (see
    /// [`Self::seek`]). The cursor is then past the last key.
    #[inline]
    pub(crate) fn advance(&mut self) -> Result<()> {
        if self.block == self.block_count {
            return Ok(());
        }
        self.inner += 1;
        let next = self.next;
        if self.inner < self.block_term_count
            && let Some(&[shared, suffix_len]) = self.blocks.get(next..next + 2)
            && shared < 0x80
            && suffix_len < 0x80
        {
            let (shared, suffix_len) = (usize::from(shared), usize::from(suffix_len));
            let start = next + 2;
            // The writer shares at most the whole previous key; loading
            // checks the same, so this cursor rebuilds the keys loading
            // checked.
            if shared <= self.key_len
                && start + suffix_len <= self.front_coded_end
                && suffix_len <= COPY
                && let Some(source) = self.blocks.get(start..start + COPY)
                && let Some(target) = self.key.get_mut(shared..shared + COPY)
            {
                target.copy_from_slice(source);
                self.key_len = shared + suffix_len;
                self.next = start + suffix_len;
                return Ok(());
            }
        }
        self.advance_slow()
    }

    /// The rest of [`Self::advance`], once `inner` has moved on: the next
    /// block, a length of two bytes or more, a suffix longer than [`COPY`]
    /// bytes, a key buffer too short for the copy, or malformed bytes, after
    /// which the cursor is past the last key.
    #[inline(never)]
    fn advance_slow(&mut self) -> Result<()> {
        #[cfg(test)]
        test_hooks::record_slow_advance();
        let result = self.step();
        if result.is_err() {
            self.finish();
        }
        result
    }

    /// The body of [`Self::advance_slow`].
    fn step(&mut self) -> Result<()> {
        if self.inner == self.block_term_count {
            return self.enter(self.block + 1);
        }
        let blocks = &self.blocks[..self.front_coded_end];
        let shared = read_length(blocks, &mut self.next)?;
        let suffix_len = read_length(blocks, &mut self.next)?;
        if shared > self.key_len || suffix_len > blocks.len().saturating_sub(self.next) {
            return Err(malformed());
        }
        self.set_key(shared, self.next..self.next + suffix_len);
        self.next += suffix_len;
        Ok(())
    }

    /// Make the key its first `shared` bytes followed by the bytes `suffix`
    /// of the BlockSection, keeping the buffer [`COPY`] bytes longer than the
    /// key.
    fn set_key(&mut self, shared: usize, suffix: Range<usize>) {
        let len = shared + suffix.len();
        if self.key.len() < len + COPY {
            self.key.resize(len + COPY, 0);
        }
        self.key[shared..len].copy_from_slice(&self.blocks[suffix]);
        self.key_len = len;
    }

    /// Move past the last key.
    fn finish(&mut self) {
        self.block = self.block_count;
        self.inner = 0;
        self.key_len = 0;
    }

    /// The current key's entry.
    ///
    /// # Errors
    ///
    /// [`crate::error::LaurusError::Index`] past the last key, or when the
    /// entry breaks the checks loading runs on every entry (Issue #1224,
    /// #1235), which a dictionary's entries never do: loading checks them,
    /// and the builder refuses entries that break them.
    pub(crate) fn term_info(&self) -> Result<TermInfo> {
        self.block_reader()?.term_info(self.inner)
    }

    /// The current key's frequencies, without the block-max entries of its
    /// entry, which [`Self::term_info`] decodes too.
    ///
    /// # Errors
    ///
    /// As [`Self::term_info`].
    pub(crate) fn frequencies(&self) -> Result<TermFrequencies> {
        let fixed = self.block_reader()?.fixed_term_info(self.inner)?;
        Ok(TermFrequencies {
            doc_frequency: fixed.doc_frequency,
            total_frequency: fixed.total_frequency,
        })
    }

    /// The reader of the current key's block.
    fn block_reader(&self) -> Result<BlockReader<'_>> {
        if self.block == self.block_count {
            return Err(malformed());
        }
        let (reader, _) = BlockReader::read(&self.blocks, self.start)?;
        if usize::from(reader.block_term_count) != self.block_term_count {
            return Err(malformed());
        }
        Ok(reader)
    }

    /// Move to the first key of block `block`, or past the last key when
    /// `block` is the block count. On an error the cursor is past the last
    /// key.
    fn enter(&mut self, block: usize) -> Result<()> {
        self.finish();
        if block == self.block_count {
            return Ok(());
        }
        let start = self.index.start(block);
        let (block_term_count, front_coded) = block_terms(&self.blocks, start)?;
        let mut next = front_coded.start;
        let blocks = &self.blocks[..front_coded.end];
        let len = read_length(blocks, &mut next)?;
        if block_term_count == 0 || len > blocks.len().saturating_sub(next) {
            return Err(malformed());
        }
        self.set_key(0, next..next + len);
        self.block = block;
        self.start = start;
        self.block_term_count = block_term_count;
        self.front_coded_end = front_coded.end;
        self.next = next + len;
        Ok(())
    }
}

/// Counts the advances that take the slow path on this thread, for tests
/// (Issue #550).
#[cfg(test)]
pub(super) mod test_hooks {
    use std::cell::Cell;

    thread_local! {
        static SLOW_ADVANCES: Cell<usize> = const { Cell::new(0) };
    }

    pub(super) fn record_slow_advance() {
        SLOW_ADVANCES.with(|advances| advances.set(advances.get() + 1));
    }

    /// The advances that took the slow path on this thread since the last
    /// call.
    pub(in super::super) fn take_slow_advances() -> usize {
        SLOW_ADVANCES.with(|advances| advances.replace(0))
    }
}
