//! A writer's buffered postings, held in one arena (Issue #2055).
//!
//! The buffer has two jobs: to append postings as documents arrive, and to
//! read each term's postings once, at the flush. It therefore allocates
//! nothing per term or per posting. A `Vec` of positions in each posting, as
//! it used to have, made the allocator a quarter of an ingesting thread's
//! time.
//!
//! # Layout
//!
//! A term's postings are a stream of `u32` words, each posting being
//!
//! ```text
//! [entry number << 1 | has positions] [frequency] [position × frequency]
//! ```
//!
//! with the positions only when it has them. The stream lies in linked
//! slices of the arena: the first of [`FIRST_SLICE`] words, each next one
//! twice as long, up to [`MAX_SLICE`]. A slice's last word links to the next
//! one. Lucene's `ByteBlockPool` holds postings in such slices too.
//!
//! The arena is a list of chunks of [`CHUNK_WORDS`] words, so that growing it
//! moves nothing. An address counts words across the chunks. Every slice
//! starts at a multiple of [`FIRST_SLICE`], and a link counts in those, which
//! takes 32-bit links to 64 GiB of postings ([`MAX_WORDS`]).
//!
//! # Entries, not documents
//!
//! A posting is tagged with its buffered entry's sequence number rather than
//! its doc id, as the buffered points are
//! ([`PointColumns`](super::point_columns::PointColumns), Issue #1165).
//! Removing or replacing a buffered document does not touch the arena: its
//! entry loses its doc id in the writer's table, and the readers skip the
//! postings of entries without one.
//!
//! An id that is put over and over adds a posting to its `_id` term each
//! time, and each put reads them all to find the version to replace. So a
//! term drops the postings of removed entries, in place, whenever its stream
//! is twice as long as the last time, which costs each word a constant time.

use hashbrown::HashTable;

use crate::error::{LaurusError, Result};
use crate::lexical::index::inverted::core::posting::{Posting, PostingList};
use crate::lexical::index::inverted::core::posting_blocks::{PostingColumns, doc_id_too_large};
use crate::lexical::index::inverted::inverted_document::{DocumentTerms, hash_key};

/// Words per chunk of the arena: 128 KiB.
const CHUNK_WORDS: usize = 1 << 15;

/// Words of a term's first slice: a posting with one position, and the link.
const FIRST_SLICE: usize = 4;

/// The most words of a slice.
const MAX_SLICE: usize = 1 << 10;

/// Bytes that the keys take at first.
const MIN_KEYS: usize = 1 << 10;

/// The words that links can reach.
const MAX_WORDS: u64 = (1 << 32) * FIRST_SLICE as u64;

/// The fewest words a term takes before it drops the postings of removed
/// entries: 64 postings with one position.
const MIN_COMPACTION: usize = 3 * 64;

/// One more than the highest entry number a posting can carry.
pub(crate) const MAX_ENTRIES: u32 = 1 << 31;

/// One term's key and the end of its stream.
#[derive(Debug)]
struct Term {
    hash: u64,
    key_start: usize,
    /// Where the stream starts.
    head: usize,
    /// Where the next word goes, or `link` when the slice is full.
    at: usize,
    /// The last word of the current slice, for the link to the next.
    link: usize,
    key_len: u32,
    /// Words of the current slice.
    slice: u32,
    /// The words to take before the next compaction.
    until_compaction: u32,
}

/// The buffered postings of every term. See the [module docs](self).
#[derive(Debug)]
pub(crate) struct PostingBuffer {
    /// Each at its full capacity but the first, which grows up to it.
    chunks: Vec<Vec<u32>>,
    /// The terms' keys, `<field>:<term>`, one after the other.
    keys: Vec<u8>,
    terms: Vec<Term>,
    /// The numbers of the terms, by the hash of their key.
    table: HashTable<u32>,
    /// The stream being compacted, reused from one to the next unless it is
    /// larger than a chunk.
    words: Vec<u32>,
    /// Postings held, those of removed entries included.
    postings: u64,
    /// Words of the terms' slices.
    slice_words: usize,
    /// [`MAX_WORDS`], which tests lower.
    max_words: u64,
}

impl Default for PostingBuffer {
    fn default() -> Self {
        PostingBuffer {
            chunks: Vec::new(),
            keys: Vec::new(),
            terms: Vec::new(),
            table: HashTable::new(),
            words: Vec::new(),
            postings: 0,
            slice_words: 0,
            max_words: MAX_WORDS,
        }
    }
}

impl PostingBuffer {
    /// Add the postings of a document's terms, one each.
    ///
    /// # Arguments
    ///
    /// * `terms` - The terms.
    /// * `entry` - The document's entry number, below [`MAX_ENTRIES`] and
    ///   higher than those added before.
    /// * `docs` - As for [`Self::gather`]. `entry` itself may have no doc id
    ///   yet.
    ///
    /// # Errors
    ///
    /// Returns an error when the arena is full, at 64 GiB. The postings added
    /// before the one that does not fit stay, for [`Self::gather`] to skip:
    /// the writer does not buffer an entry that failed.
    pub(crate) fn add_document(
        &mut self,
        terms: &DocumentTerms,
        entry: u32,
        docs: &[Option<u64>],
    ) -> Result<()> {
        debug_assert!(entry < MAX_ENTRIES);
        for term in terms.iter() {
            let positions = term.positions.unwrap_or_default();
            // Nothing fails once this holds: a posting shorter than half a
            // chunk takes one new chunk at most, and each further one holds
            // more than another half.
            let chunks = 2 + (2 + positions.len()) / (CHUNK_WORDS / 2);
            if (self.chunks.len() + chunks) as u64 * CHUNK_WORDS as u64 > self.max_words {
                return Err(LaurusError::index(
                    "Writer buffered as many postings as it can address since its last flush; \
                     flush before adding more"
                        .to_string(),
                ));
            }
            let number = self.term_number(term.hash, term.key);
            if self.terms[number].until_compaction == 0 {
                self.compact(number, entry, docs);
            }
            let state = &mut self.terms[number];
            let words = u32::try_from(2 + positions.len()).unwrap_or(u32::MAX);
            state.until_compaction = state.until_compaction.saturating_sub(words);
            let first = entry << 1 | u32::from(term.positions.is_some());
            for &word in [first, term.frequency].iter().chain(positions) {
                push(&mut self.chunks, &mut self.slice_words, state, word);
            }
            self.postings += 1;
        }
        Ok(())
    }

    /// The number of the term `key`, whose [`hash_key`] is `hash`: a new one
    /// if it has none.
    fn term_number(&mut self, hash: u64, key: &[u8]) -> usize {
        if let Some(number) = self.find(hash, key) {
            return number;
        }
        let key_start = self.keys.len();
        let keys_len = key_start + key.len();
        if keys_len > self.keys.capacity() {
            // Rather than what `Vec` would take, which depends on the order
            // of the keys: see `heap_bytes`.
            let capacity = keys_len.next_power_of_two().max(MIN_KEYS);
            self.keys.reserve_exact(capacity - key_start);
        }
        self.keys.extend_from_slice(key);
        let head = allocate(&mut self.chunks, FIRST_SLICE);
        self.slice_words += FIRST_SLICE;
        let number = self.terms.len();
        self.terms.push(Term {
            hash,
            key_start,
            head,
            at: head,
            link: head + FIRST_SLICE - 1,
            key_len: key.len() as u32,
            slice: FIRST_SLICE as u32,
            until_compaction: MIN_COMPACTION as u32,
        });
        let terms = &self.terms;
        self.table
            .insert_unique(hash, number as u32, |&n| terms[n as usize].hash);
        number
    }

    /// Drop a term's postings of removed entries, moving the others up in the
    /// slices the term has. `entry`, the one being buffered, stays.
    fn compact(&mut self, number: usize, entry: u32, docs: &[Option<u64>]) {
        let mut words = std::mem::take(&mut self.words);
        words.clear();
        self.read(&self.terms[number], &mut words);
        let is_live =
            |p: &BufferedPosting<'_>| p.entry == entry || docs[p.entry as usize].is_some();
        let (mut held, mut live, mut live_words) = (0, 0, 0);
        for posting in Postings(&words) {
            held += 1;
            if is_live(&posting) {
                live += 1;
                live_words += posting.words.len();
            }
        }
        let term = &mut self.terms[number];
        if live < held {
            term.at = term.head;
            term.link = term.head + FIRST_SLICE - 1;
            term.slice = FIRST_SLICE as u32;
            for posting in Postings(&words).filter(is_live) {
                for &word in posting.words {
                    push(&mut self.chunks, &mut self.slice_words, term, word);
                }
            }
            self.postings -= held - live;
        }
        term.until_compaction = live_words.clamp(MIN_COMPACTION, u32::MAX as usize) as u32;
        if words.capacity() <= CHUNK_WORDS {
            self.words = words;
        }
    }

    fn find(&self, hash: u64, key: &[u8]) -> Option<usize> {
        let is_term = |&number: &u32| {
            let term = &self.terms[number as usize];
            term.hash == hash && self.key_bytes(term) == key
        };
        self.table.find(hash, is_term).map(|&n| n as usize)
    }

    fn key_bytes(&self, term: &Term) -> &[u8] {
        &self.keys[term.key_start..][..term.key_len as usize]
    }

    /// The key, `<field>:<term>`, of the term numbered `number`.
    fn key(&self, number: u32) -> &str {
        std::str::from_utf8(self.key_bytes(&self.terms[number as usize]))
            .expect("a key joins two strings")
    }

    /// The doc ids of the documents holding the term `field:term`, in
    /// ascending order.
    ///
    /// # Arguments
    ///
    /// * `field` - The field of the term.
    /// * `term` - The term's text.
    /// * `docs` - As for [`Self::gather`].
    pub(crate) fn doc_ids(&self, field: &str, term: &str, docs: &[Option<u64>]) -> Vec<u64> {
        let key = [field.as_bytes(), b":", term.as_bytes()].concat();
        let Some(number) = self.find(hash_key(&key), &key) else {
            return Vec::new();
        };
        let mut words = Vec::new();
        self.read(&self.terms[number], &mut words);
        let postings = Postings(&words);
        let mut doc_ids: Vec<u64> = postings.filter_map(|p| docs[p.entry as usize]).collect();
        doc_ids.sort_unstable();
        doc_ids.dedup();
        doc_ids
    }

    /// Distinct terms, those of removed entries only among them.
    pub(crate) fn term_count(&self) -> usize {
        self.terms.len()
    }

    /// Postings, those of removed entries included as long as they are held.
    pub(crate) fn posting_count(&self) -> u64 {
        self.postings
    }

    /// Heap bytes the buffer holds. O(1); feeds the writer's flush budget.
    ///
    /// The arena counts by its slices, not by its chunks, whose number
    /// depends on the order in which the terms of a document come, which a
    /// hash map decides: the same documents would not always make the same
    /// segments. That leaves out the free end of the last chunk, and that of
    /// the others, shorter than a slice.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.slice_words * std::mem::size_of::<u32>()
            + self.keys.capacity()
            + self.terms.capacity() * std::mem::size_of::<Term>()
            + self.table.allocation_size()
    }

    /// The terms in the order of their keys, as a term dictionary holds them.
    pub(crate) fn sorted_terms(&self) -> Vec<BufferedTerm<'_>> {
        let mut terms: Vec<_> = (0..self.terms.len() as u32)
            .map(|number| BufferedTerm {
                number,
                key: self.key(number),
            })
            .collect();
        terms.sort_unstable_by_key(|term| term.key);
        terms
    }

    /// Gather a term's postings into `columns`, by ascending doc id, leaving
    /// out those of removed entries.
    ///
    /// # Arguments
    ///
    /// * `term` - One of [`Self::sorted_terms`].
    /// * `docs` - Each entry's doc id, by its number, or `None` for one that
    ///   the writer does not hold any more.
    /// * `words` - A buffer reused across calls.
    /// * `columns` - Where the postings go; what it held is dropped.
    ///
    /// # Returns
    ///
    /// The number of postings left out.
    ///
    /// # Errors
    ///
    /// Returns an error when the term is in a document whose id exceeds
    /// `u32::MAX`, or twice under one doc id, once with positions and once
    /// without: a segment holds neither.
    pub(crate) fn gather(
        &self,
        term: &BufferedTerm<'_>,
        docs: &[Option<u64>],
        words: &mut Vec<u32>,
        columns: &mut PostingColumns,
    ) -> Result<u64> {
        words.clear();
        self.read(&self.terms[term.number as usize], words);
        columns.clear();
        let mut left_out = 0;
        let mut previous = None;
        for posting in Postings(words) {
            let Some(doc_id) = docs[posting.entry as usize] else {
                left_out += 1;
                continue;
            };
            if previous.is_some_and(|previous| previous >= doc_id) {
                return gather_unordered(term.key, words, docs, columns);
            }
            previous = Some(doc_id);
            let doc_id = checked_doc_id(term.key, doc_id)?;
            columns.push(doc_id, posting.frequency, posting.positions);
        }
        Ok(left_out)
    }

    /// Append a term's whole stream to `out`.
    fn read(&self, term: &Term, out: &mut Vec<u32>) {
        let (mut start, mut slice) = (term.head, FIRST_SLICE);
        loop {
            let link = start + slice - 1;
            let last = link == term.link;
            let end = if last { term.at } else { link };
            let (chunk, offset) = split(start);
            out.extend_from_slice(&self.chunks[chunk][offset..][..end - start]);
            if last {
                return;
            }
            let (chunk, offset) = split(link);
            start = self.chunks[chunk][offset] as usize * FIRST_SLICE;
            slice = next_slice(slice);
        }
    }

    /// Lower the arena's limit to `max_words`.
    #[cfg(test)]
    pub(crate) fn limit_words(&mut self, max_words: u64) {
        self.max_words = max_words;
    }
}

/// A term of a [`PostingBuffer`].
#[derive(Debug)]
pub(crate) struct BufferedTerm<'a> {
    number: u32,
    /// `<field>:<term>`.
    pub(crate) key: &'a str,
}

/// One posting of a term's stream.
struct BufferedPosting<'a> {
    /// The whole posting.
    words: &'a [u32],
    entry: u32,
    frequency: u32,
    positions: Option<&'a [u32]>,
}

/// The postings of a term's stream.
struct Postings<'a>(&'a [u32]);

impl<'a> Iterator for Postings<'a> {
    type Item = BufferedPosting<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let &[first, frequency, ..] = self.0 else {
            return None;
        };
        let has_positions = first & 1 == 1;
        let count = if has_positions { frequency as usize } else { 0 };
        let (words, rest) = self.0.split_at(2 + count);
        self.0 = rest;
        Some(BufferedPosting {
            words,
            entry: first >> 1,
            frequency,
            positions: has_positions.then_some(&words[2..]),
        })
    }
}

/// [`PostingBuffer::gather`] for a term whose doc ids do not ascend: callers
/// that put at the same time may buffer their documents in another order than
/// their ids were assigned.
fn gather_unordered(
    key: &str,
    words: &[u32],
    docs: &[Option<u64>],
    columns: &mut PostingColumns,
) -> Result<u64> {
    let mut left_out = 0;
    let mut postings = Vec::new();
    for posting in Postings(words) {
        match docs[posting.entry as usize] {
            Some(doc_id) => postings.push((checked_doc_id(key, doc_id)?, posting)),
            None => left_out += 1,
        }
    }
    postings.sort_unstable_by_key(|&(doc_id, _)| doc_id);
    columns.clear();
    if postings.windows(2).all(|pair| pair[0].0 < pair[1].0) {
        for (doc_id, posting) in &postings {
            columns.push(*doc_id, posting.frequency, posting.positions);
        }
        return Ok(left_out);
    }
    // One doc id buffered twice, which only a caller of the public
    // `upsert_analyzed_document` can do: its postings make one.
    let mut list = PostingList::new(key.to_string());
    for (doc_id, posting) in postings {
        list.add_posting(Posting {
            positions: posting.positions.map(<[u32]>::to_vec),
            ..Posting::with_frequency(u64::from(doc_id), posting.frequency)
        });
    }
    columns.copy_from_list(&list)?;
    Ok(left_out)
}

/// A doc id as a segment holds it.
fn checked_doc_id(key: &str, doc_id: u64) -> Result<u32> {
    u32::try_from(doc_id).map_err(|_| doc_id_too_large(key, doc_id))
}

/// The chunk of an address, and its place there.
fn split(address: usize) -> (usize, usize) {
    (address / CHUNK_WORDS, address % CHUNK_WORDS)
}

fn word(chunks: &mut [Vec<u32>], address: usize) -> &mut u32 {
    let (chunk, offset) = split(address);
    &mut chunks[chunk][offset]
}

fn next_slice(slice: usize) -> usize {
    (slice * 2).min(MAX_SLICE)
}

/// Take a slice of `len` words, all in one chunk, and return its address.
fn allocate(chunks: &mut Vec<Vec<u32>>, len: usize) -> usize {
    if chunks.last().is_none_or(|c| c.len() + len > CHUNK_WORDS) {
        // The first chunk grows, so that a small buffer stays small.
        let capacity = if chunks.is_empty() { 0 } else { CHUNK_WORDS };
        chunks.push(Vec::with_capacity(capacity));
    }
    let number = chunks.len() - 1;
    let chunk = &mut chunks[number];
    let at = chunk.len();
    if chunk.capacity() < at + len {
        let capacity = (chunk.capacity() * 2).clamp(at + len, CHUNK_WORDS);
        chunk.reserve_exact(capacity - at);
    }
    chunk.resize(at + len, 0);
    number * CHUNK_WORDS + at
}

/// Append a word to a term's stream. A slice it adds is counted in
/// `slice_words`. One the term has from before a compaction is used again.
fn push(chunks: &mut Vec<Vec<u32>>, slice_words: &mut usize, term: &mut Term, value: u32) {
    if term.at == term.link {
        let slice = next_slice(term.slice as usize);
        // 0 for no link yet: the arena's first slice is a term's first.
        let mut next = *word(chunks, term.link);
        if next == 0 {
            // Below 2^32, as `add_document` keeps to `MAX_WORDS`.
            next = (allocate(chunks, slice) / FIRST_SLICE) as u32;
            *word(chunks, term.link) = next;
            *slice_words += slice;
        }
        term.at = next as usize * FIRST_SLICE;
        term.link = term.at + slice - 1;
        term.slice = slice as u32;
    }
    *word(chunks, term.at) = value;
    term.at += 1;
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::lexical::core::analyzed::AnalyzedTerm;
    use crate::lexical::index::inverted::core::posting_blocks::EncodeScratch;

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

    /// One occurrence of a term: its field, its text, its position if the
    /// field stores them, and its own frequency.
    type Occurrence = (&'static str, String, Option<u32>, u32);

    /// What the writer held before the buffer: a [`PostingList`] per key, to
    /// which each live entry adds one posting per term.
    fn posting_lists(
        entries: &[Vec<Occurrence>],
        docs: &[Option<u64>],
    ) -> BTreeMap<String, PostingList> {
        let mut lists = BTreeMap::new();
        for (occurrences, doc_id) in entries.iter().zip(docs) {
            let Some(doc_id) = *doc_id else { continue };
            let mut terms: BTreeMap<String, Vec<&Occurrence>> = BTreeMap::new();
            for occurrence in occurrences {
                let key = format!("{}:{}", occurrence.0, occurrence.1);
                terms.entry(key).or_default().push(occurrence);
            }
            for (key, occurrences) in terms {
                let positions: Option<Vec<u32>> = occurrences.iter().map(|o| o.2).collect();
                let posting = match (positions, occurrences.as_slice()) {
                    (Some(positions), _) => Posting::with_positions(doc_id, positions),
                    (None, [only]) => Posting::with_frequency(doc_id, only.3),
                    (None, several) => Posting::with_frequency(doc_id, several.len() as u32),
                };
                lists
                    .entry(key.clone())
                    .or_insert_with(|| PostingList::new(key))
                    .add_posting(posting);
            }
        }
        lists
    }

    /// Every term with a live posting, and its encoded list.
    fn encoded(buffer: &PostingBuffer, docs: &[Option<u64>]) -> Vec<(String, Vec<u8>)> {
        let (mut words, mut columns) = (Vec::new(), PostingColumns::default());
        let mut scratch = EncodeScratch::default();
        let mut lists = Vec::new();
        for term in buffer.sorted_terms() {
            let left_out = buffer
                .gather(&term, docs, &mut words, &mut columns)
                .unwrap();
            let removed = Postings(&words).filter(|p| docs[p.entry as usize].is_none());
            assert_eq!(left_out, removed.count() as u64, "{}", term.key);
            if !columns.doc_ids().is_empty() {
                let mut out = Vec::new();
                columns.encode_v5(term.key, &mut out, &mut scratch);
                lists.push((term.key.to_string(), out));
            }
        }
        lists
    }

    fn expected(entries: &[Vec<Occurrence>], docs: &[Option<u64>]) -> Vec<(String, Vec<u8>)> {
        let mut scratch = EncodeScratch::default();
        let encode = |(key, list): (String, PostingList)| {
            let mut out = Vec::new();
            list.encode_v5(&mut out, &mut scratch).unwrap();
            (key, out)
        };
        posting_lists(entries, docs)
            .into_iter()
            .map(encode)
            .collect()
    }

    /// The terms of a document with these occurrences.
    fn terms(occurrences: &[Occurrence]) -> DocumentTerms {
        // By field, and by whether it stores positions, in the order in which
        // they come.
        let mut fields: Vec<(&str, Vec<AnalyzedTerm>, bool)> = Vec::new();
        for (field, term, position, frequency) in occurrences {
            let stores = position.is_some();
            let position = position.unwrap_or_default();
            let term = AnalyzedTerm::new(term.clone(), position, *frequency, (0, 0));
            match fields.iter_mut().find(|f| (f.0, f.2) == (*field, stores)) {
                Some((_, terms, _)) => terms.push(term),
                None => fields.push((field, vec![term], stores)),
            }
        }
        DocumentTerms::new(
            fields
                .iter()
                .map(|(f, terms, stores)| (*f, &terms[..], *stores)),
        )
    }

    /// Buffer an entry with one occurrence of one term.
    fn add_one(
        buffer: &mut PostingBuffer,
        (field, term): (&'static str, &str),
        entry: u32,
        position: Option<u32>,
        docs: &[Option<u64>],
    ) -> Result<()> {
        let terms = terms(&[(field, term.to_string(), position, 1)]);
        buffer.add_document(&terms, entry, docs)
    }

    /// Buffer an entry as the writer does, which gives it a doc id last.
    fn add_entry(
        buffer: &mut PostingBuffer,
        occurrences: &[Occurrence],
        doc_id: u64,
        docs: &mut Vec<Option<u64>>,
    ) -> Result<()> {
        let entry = docs.len();
        docs.push(None);
        buffer.add_document(&terms(occurrences), entry as u32, docs)?;
        docs[entry] = Some(doc_id);
        Ok(())
    }

    /// The document of an entry: a few very frequent words and many rare
    /// ones in `body`, words without positions in `tags`, with one replayed
    /// with a frequency of its own, and `mixed`, whose documents store
    /// positions or not.
    fn document(rng: &mut Rng, doc_id: u64) -> Vec<Occurrence> {
        let mut occurrences = Vec::new();
        for position in 0..5 + rng.below(20) as u32 {
            let term = match rng.below(3) {
                0 => format!("common{}", rng.below(2)),
                _ => format!("rare{}", rng.below(4_000)),
            };
            occurrences.push(("body", term, Some(position), 1));
        }
        for _ in 0..rng.below(4) {
            occurrences.push(("tags", format!("tag{}", rng.below(5)), None, 1));
        }
        occurrences.push(("tags", "replayed".to_string(), None, 1 + doc_id as u32 % 9));
        occurrences.push(("_id", format!("id{}", rng.below(9)), Some(0), 1));
        for position in 0..rng.below(3) as u32 {
            let position = (!doc_id.is_multiple_of(3)).then_some(position);
            occurrences.push(("mixed", "word".to_string(), position, 1));
        }
        occurrences
    }

    /// Issue #2055: whatever the entries, their order and removals, the
    /// buffer gives each term the list that `PostingList::add_posting` builds
    /// from the documents left, byte for byte.
    #[test]
    fn a_buffer_encodes_what_posting_lists_do() {
        for (seed, shuffled, repeated, removed) in [
            (1, false, false, false),
            (2, false, false, true),
            (3, true, false, false),
            (4, true, false, true),
            (5, true, true, true),
        ] {
            let mut rng = Rng(seed * 0x9E37_79B9);
            let mut buffer = PostingBuffer::default();
            let (mut entries, mut docs) = (Vec::new(), Vec::new());
            for entry in 0..3_000u32 {
                let mut doc_id = u64::from(entry) * 2;
                if shuffled && rng.below(10) == 0 {
                    // One that nothing else has.
                    doc_id = u64::from(entry.saturating_sub(40)) * 2 + 1;
                }
                if repeated && rng.below(10) == 0 {
                    // In both documents `mixed` has positions, or not.
                    doc_id = doc_id.saturating_sub(6 * rng.below(20));
                }
                let occurrences = document(&mut rng, doc_id);
                add_entry(&mut buffer, &occurrences, doc_id, &mut docs).unwrap();
                entries.push(occurrences);
                if removed && rng.below(4) != 0 {
                    // An early entry, a recent one or this one.
                    let among = [entry + 1, 5][rng.below(2) as usize].min(entry + 1);
                    docs[(entry - rng.below(u64::from(among)) as u32) as usize] = None;
                }
            }
            assert!(buffer.chunks.len() > 2, "the streams cross chunks");
            let expected = expected(&entries, &docs);
            assert_eq!(encoded(&buffer, &docs), expected, "seed {seed}");
            let added: u64 = entries.iter().map(|o| distinct_terms(o)).sum();
            if removed {
                assert!(expected.len() < buffer.term_count(), "a term is gone");
                assert!(buffer.posting_count() < added, "some were compacted");
            } else {
                assert_eq!(buffer.posting_count(), added);
                assert_eq!(expected.len(), buffer.term_count());
            }
        }
    }

    fn distinct_terms(occurrences: &[Occurrence]) -> u64 {
        let keys: std::collections::BTreeSet<_> =
            occurrences.iter().map(|o| (o.0, o.1.as_str())).collect();
        keys.len() as u64
    }

    /// An id put over and over keeps a number of postings, and of slices,
    /// that follows the documents left, not the puts. One with as many
    /// documents as puts keeps them all.
    #[test]
    fn a_term_drops_the_postings_of_replaced_documents() {
        let mut buffer = PostingBuffer::default();
        let mut docs: Vec<Option<u64>> = Vec::new();
        for put in 0..10_000u64 {
            if let Some(previous) = docs.last_mut() {
                *previous = None;
            }
            let once = [("_id", "same".to_string(), Some(0), 1)];
            add_entry(&mut buffer, &once, put, &mut docs).unwrap();
            assert!(buffer.posting_count() <= MIN_COMPACTION as u64 / 3 + 1);
            assert_eq!(buffer.doc_ids("_id", "same", &docs), [put]);
        }
        assert!(buffer.slice_words < 1_000, "{}", buffer.slice_words);

        for put in 10_000..20_000u64 {
            let once = [("_id", "chunks".to_string(), Some(0), 1)];
            add_entry(&mut buffer, &once, put, &mut docs).unwrap();
        }
        let chunks: Vec<u64> = (10_000..20_000).collect();
        assert_eq!(buffer.doc_ids("_id", "chunks", &docs), chunks);
    }

    /// A compaction reads the whole stream, so the next one waits for as many
    /// words, not postings: a short document replaced over and over does not
    /// pay for a long one each time.
    #[test]
    fn a_long_posting_puts_the_next_compaction_off() {
        let mut buffer = PostingBuffer::default();
        let mut docs = Vec::new();
        let long: Vec<Occurrence> = (0..30_000)
            .map(|position| ("body", "word".to_string(), Some(position), 1))
            .collect();
        add_entry(&mut buffer, &long, 0, &mut docs).unwrap();
        let mut compactions = 0;
        for put in 1..20_000u64 {
            if put > 1 {
                *docs.last_mut().unwrap() = None;
            }
            let before = buffer.posting_count();
            add_entry(&mut buffer, &long[..1], put, &mut docs).unwrap();
            compactions += u32::from(buffer.posting_count() < before);
            assert_eq!(buffer.doc_ids("body", "word", &docs), [0, put]);
        }
        assert_eq!(compactions, 1, "after 30,000 words, 3 a put");
        assert!(buffer.words.capacity() <= CHUNK_WORDS);
    }

    /// The entry being added has no doc id yet, and is no removed one: one
    /// key that two fields of it make, with positions and without, keeps both
    /// postings through a compaction between them.
    #[test]
    fn a_compaction_keeps_the_entry_being_added() {
        let mut buffer = PostingBuffer::default();
        let mut docs = vec![None; 63];
        for entry in 0..63 {
            add_one(&mut buffer, ("a", "b:c"), entry, Some(0), &docs).unwrap();
        }
        docs.push(None);
        let last = [
            ("a", "b:c".to_string(), Some(5), 1),
            ("a:b", "c".to_string(), None, 1),
        ];
        buffer.add_document(&terms(&last), 63, &docs).unwrap();
        assert_eq!(buffer.posting_count(), 2, "the others are gone");
        let mut words = Vec::new();
        buffer.read(&buffer.terms[0], &mut words);
        assert_eq!(words, [63 << 1 | 1, 1, 5, 63 << 1, 1]);
    }

    /// A stream that ends anywhere in a slice reads back whole, up to a few
    /// of the longest slices, whatever the length of its postings: a posting
    /// starts and ends anywhere too.
    #[test]
    fn a_stream_of_any_length_reads_back() {
        for most in [1, 7, 3_000] {
            let mut buffer = PostingBuffer::default();
            let mut words = Vec::new();
            let mut expected = Vec::new();
            for entry in 0..1_500 {
                if expected.len() > 5 * MAX_SLICE {
                    break;
                }
                let positions: Vec<u32> = (0..1 + entry * 11 % most).collect();
                // A neighbour, so that the slices are not next to each other.
                let occurrences: Vec<Occurrence> = positions
                    .iter()
                    .flat_map(|&p| ["t", "u"].map(|t| ("body", t.to_string(), Some(p), 1)))
                    .collect();
                buffer
                    .add_document(&terms(&occurrences), entry, &[Some(1); 1_500])
                    .unwrap();
                expected.extend([entry << 1 | 1, positions.len() as u32]);
                expected.extend(positions);
                for term in &buffer.terms {
                    words.clear();
                    buffer.read(term, &mut words);
                    assert_eq!(words, expected, "at most {most}, entry {entry}");
                }
            }
            assert!(expected.len() > 4 * MAX_SLICE);
            assert_eq!(buffer.term_count(), 2);
        }
    }

    #[test]
    fn doc_ids_come_in_order_without_those_removed() {
        let mut buffer = PostingBuffer::default();
        for entry in [0, 1, 3, 4] {
            add_one(&mut buffer, ("_id", "x"), entry, None, &[]).unwrap();
        }
        let last = [
            ("_id", "x".to_string(), None, 1),
            ("_id", "y".to_string(), Some(4), 1),
        ];
        buffer.add_document(&terms(&last), 5, &[]).unwrap();
        let docs = [Some(9), Some(4), None, Some(6), None, Some(4)];
        assert_eq!(buffer.doc_ids("_id", "x", &docs), [4, 6, 9]);
        assert_eq!(buffer.doc_ids("_id", "y", &docs), [4]);
        for (field, term) in [("_id", "z"), ("_i", "dx"), ("id", "x"), ("", "_id:x")] {
            assert!(
                buffer.doc_ids(field, term, &docs).is_empty(),
                "{field}:{term}"
            );
        }
    }

    /// Two ways to divide one key are one term, as they are in the term
    /// dictionary.
    #[test]
    fn a_key_is_one_term_however_it_divides() {
        let mut buffer = PostingBuffer::default();
        add_one(&mut buffer, ("a", "b:c"), 0, None, &[]).unwrap();
        add_one(&mut buffer, ("a:b", "c"), 1, None, &[]).unwrap();
        assert_eq!(buffer.term_count(), 1);
        assert_eq!(buffer.doc_ids("a", "b:c", &[Some(3), Some(5)]), [3, 5]);
    }

    /// The estimate is close to what the buffer holds, and a small buffer is
    /// far from the size of a chunk.
    #[test]
    fn heap_bytes_cover_the_postings() {
        let mut buffer = PostingBuffer::default();
        assert_eq!(buffer.heap_bytes(), 0);
        add_one(&mut buffer, ("body", "word"), 0, Some(0), &[]).unwrap();
        assert!(buffer.heap_bytes() < 3_000, "{}", buffer.heap_bytes());
        assert!(buffer.chunks[0].capacity() < 100);

        let docs = vec![Some(1); 20_000];
        let mut before = buffer.heap_bytes();
        for entry in 1..20_000u32 {
            let occurrences =
                ["word".to_string(), format!("rare{entry}")].map(|term| ("body", term, Some(0), 1));
            buffer
                .add_document(&terms(&occurrences), entry, &docs)
                .unwrap();
            let now = buffer.heap_bytes();
            assert!(now >= before);
            before = now;
        }
        let words: usize = buffer.chunks.iter().map(Vec::capacity).sum();
        assert!(words >= 2 * 20_000 * 3);
        let terms = buffer.terms.capacity() * std::mem::size_of::<Term>();
        let table = buffer.table.allocation_size();
        let held = words * 4 + buffer.keys.capacity() + terms + table;
        // The free end of the last chunk, and up to a slice of each other.
        let free = 4 * (CHUNK_WORDS + words / CHUNK_WORDS * MAX_SLICE);
        assert!(
            (held - free..=held).contains(&before),
            "{before} for {held}"
        );
    }

    /// The estimate, and so the flushes, do not depend on the order of a
    /// document's terms.
    #[test]
    fn heap_bytes_do_not_depend_on_the_order_of_the_terms() {
        let fill = |reversed: bool| {
            let mut rng = Rng(11);
            let mut buffer = PostingBuffer::default();
            let (mut estimates, mut docs) = (Vec::new(), Vec::new());
            for entry in 0..3_000u64 {
                let mut occurrences = document(&mut rng, entry);
                if reversed {
                    occurrences.reverse();
                }
                add_entry(&mut buffer, &occurrences, entry, &mut docs).unwrap();
                estimates.push(buffer.heap_bytes());
            }
            (
                buffer.chunks.iter().map(Vec::len).collect::<Vec<_>>(),
                estimates,
            )
        };
        let (forward, backward) = (fill(false), fill(true));
        assert_ne!(forward.0, backward.0, "the chunks do depend on it");
        assert_eq!(forward.1, backward.1);
    }

    /// A full arena refuses the posting, whole, and keeps the others: the
    /// entry it belongs to is not buffered, and the flush skips it.
    #[test]
    fn a_full_buffer_refuses_and_keeps_what_it_has() {
        let mut rng = Rng(7);
        let mut buffer = PostingBuffer::default();
        buffer.limit_words(6 * CHUNK_WORDS as u64);
        let (mut entries, mut docs) = (Vec::new(), Vec::new());
        for entry in 0..20_000 {
            let occurrences = document(&mut rng, entry);
            match add_entry(&mut buffer, &occurrences, entry, &mut docs) {
                Ok(()) => {}
                Err(LaurusError::Index(message)) => {
                    assert!(message.contains("flush before adding more"), "{message}");
                }
                Err(other) => panic!("{other:?}"),
            }
            entries.push(occurrences);
            if docs.iter().filter(|doc| doc.is_none()).count() == 3 {
                break;
            }
        }
        let refused = docs.iter().position(Option::is_none);
        assert!(refused.is_some_and(|entry| entry > 1_000), "{refused:?}");
        assert_eq!(encoded(&buffer, &docs), expected(&entries, &docs));
    }

    /// The arena never grows past its limit, whatever the length of the
    /// posting that reaches it, and one that fits is not refused long before.
    #[test]
    fn a_posting_of_any_length_keeps_to_the_limit() {
        const CHUNKS: usize = 12;
        for positions in [1, 2, 500, 1_021, 5_000, 16_382, 40_000, 100_000] {
            let mut buffer = PostingBuffer::default();
            buffer.limit_words((CHUNKS * CHUNK_WORDS) as u64);
            let word: Vec<Occurrence> = (0..positions)
                .map(|position| ("body", "word".to_string(), Some(position), 1))
                .collect();
            let long = terms(&word);
            let docs = vec![Some(1); 200_000];
            let mut entry = 0;
            while buffer.add_document(&long, entry, &docs).is_ok() {
                assert!(buffer.chunks.len() <= CHUNKS, "{positions}");
                entry += 1;
            }
            let words = (2 + positions as usize) * entry as usize;
            assert_eq!(buffer.posting_count(), u64::from(entry));
            assert!(
                words + 3 * (2 + positions as usize) > (CHUNKS - 3) * CHUNK_WORDS,
                "{positions}: refused after {words} words"
            );
        }
    }

    #[test]
    fn postings_a_segment_cannot_hold_are_refused() {
        let gather = |docs: &[Option<u64>], positions: [Option<u32>; 2]| {
            let mut buffer = PostingBuffer::default();
            for (entry, position) in positions.into_iter().enumerate() {
                add_one(&mut buffer, ("body", "t"), entry as u32, position, docs).unwrap();
            }
            let terms = buffer.sorted_terms();
            let mut columns = PostingColumns::default();
            let gathered = buffer.gather(&terms[0], docs, &mut Vec::new(), &mut columns);
            gathered.map_err(|e| e.to_string())
        };
        let large = u64::from(u32::MAX) + 1;
        for docs in [[Some(1), Some(large)], [Some(large), Some(1)]] {
            let message = gather(&docs, [None, None]).unwrap_err();
            assert!(message.contains("exceeds u32::MAX"), "{message}");
        }
        assert_eq!(gather(&[Some(1), None], [None, None]), Ok(1));
        let message = gather(&[Some(1), Some(1)], [None, Some(0)]).unwrap_err();
        assert!(
            message.contains("1 positions but a frequency of 2"),
            "{message}"
        );
    }
}
