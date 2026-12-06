//! The tokens of the text fields that opt into `highlight_offsets`, per
//! document: the `.hlo` segment part (Issue #596).
//!
//! Highlighting needs, for one hit and one field, the tokens the field's
//! analyzer produced: each token's text, its byte offsets in the stored
//! text, and the position increment and position length that number its
//! position. Without this part the highlighter runs the analyzer over the
//! stored text of every hit again; with it, the engine reads one record per
//! hit and field and hands its distinct terms and tokens to the highlighter,
//! which then finds the same spans. The highlighter tests each distinct term
//! once, and builds every token only for a phrase (Issue #1880).
//!
//! # Layout
//!
//! ```text
//! magic "HLOF" | version u8 | flags u8 | doc_count varint
//! | min_doc_id u64 LE | max_doc_id u64 LE
//! | delta varint x (doc_count - 1)       only when flag bit 0 (contiguous) is unset
//! | num_fields varint
//! | per field: name (varint length + UTF-8) | records_len varint
//! |            offsets: u64 LE x (doc_count + 1) | records: records_len bytes
//! | CRC-32 u32 LE | "LCRC"                StructWriter's footer
//! ```
//!
//! The doc ids are the segment's, sorted, in the slot map the `.norms` part
//! uses. A slot's record is `records[offsets[slot]..offsets[slot + 1]]`; an
//! empty range means the document has no tokens stored for the field. The
//! fixed-width offsets give a document's record in one lookup, so a reader
//! over a mapped file reads only the records of the hits it highlights.
//!
//! # Record
//!
//! ```text
//! element_count varint
//! per element: term_count varint | term x term_count (varint length + UTF-8)
//!              | token_count varint
//!              | per token: term index varint | start delta zigzag varint
//!                           | end - start zigzag varint
//!                           | position increment varint | position length varint
//! ```
//!
//! A single value has one element; a multi-valued field has one per value,
//! and each element's offsets count from the start of that value's text,
//! as the writer analyzes each value on its own. A token's start is coded
//! as its difference from the previous token's start within the element.

use std::collections::BTreeMap;

use ahash::AHashMap;
use byteorder::{ByteOrder, LittleEndian};

use crate::analysis::token::Token;
use crate::error::{LaurusError, Result};
use crate::lexical::core::analyzed::BufferedDocument;
use crate::lexical::index::structures::norms::{SlotMap, is_contiguous};
use crate::storage::structured::{FOOTER_LEN, FOOTER_MAGIC, StructWriter};
use crate::storage::{LoadingMode, Storage, StorageInput, StorageOutput};
use crate::util::varint::{read_varint, write_varint};

/// The part's suffix: `{segment_id}.hlo`.
pub(crate) const HIGHLIGHT_OFFSETS_SUFFIX: &str = "hlo";

const MAGIC: &[u8; 4] = b"HLOF";
const VERSION: u8 = 1;
const FLAG_SLOT_MAP_CONTIGUOUS: u8 = 0b0000_0001;
/// The container name the varint reader reports in its errors.
const CONTAINER: &str = "highlight offsets";

fn zigzag(value: i64) -> u64 {
    ((value << 1) ^ (value >> 63)) as u64
}

fn unzigzag(value: u64) -> i64 {
    ((value >> 1) as i64) ^ -((value & 1) as i64)
}

fn corrupted(what: &str) -> LaurusError {
    LaurusError::index(format!(
        "Corrupted .{HIGHLIGHT_OFFSETS_SUFFIX} part: {what} — rebuild the segment"
    ))
}

/// Encode one document's tokens for one field as a record.
///
/// # Arguments
///
/// * `elements` - The tokens of each element of the field's value, in the
///   order the analyzer produced them: one list for a single value, one per
///   value for a multi-valued field.
///
/// # Returns
///
/// The record's bytes, which [`decode_record`] turns back into the same
/// texts, offsets, position increments and position lengths.
#[cfg(test)]
pub(crate) fn encode_record(elements: &[Vec<Token>]) -> Vec<u8> {
    let mut encoder = RecordEncoder::new(elements.len());
    for tokens in elements {
        encoder.push_element(tokens);
    }
    encoder.finish()
}

/// Encodes a record one element at a time, so a writer can encode each
/// element's tokens before it hands them on.
pub(crate) struct RecordEncoder {
    buf: Vec<u8>,
}

impl RecordEncoder {
    /// Start a record of `element_count` elements: 1 for a single value,
    /// the number of values for a multi-valued field.
    pub(crate) fn new(element_count: usize) -> Self {
        let mut buf = Vec::new();
        write_varint(&mut buf, element_count as u64);
        RecordEncoder { buf }
    }

    /// Append the next element's tokens, in the order the analyzer
    /// produced them.
    pub(crate) fn push_element(&mut self, tokens: &[Token]) {
        let buf = &mut self.buf;
        let mut terms: Vec<&str> = Vec::new();
        let mut term_index: AHashMap<&str, u64> = AHashMap::new();
        let ids: Vec<u64> = tokens
            .iter()
            .map(|token| {
                *term_index.entry(token.text.as_str()).or_insert_with(|| {
                    terms.push(token.text.as_str());
                    (terms.len() - 1) as u64
                })
            })
            .collect();

        write_varint(buf, terms.len() as u64);
        for term in &terms {
            write_varint(buf, term.len() as u64);
            buf.extend_from_slice(term.as_bytes());
        }
        write_varint(buf, tokens.len() as u64);
        let mut previous_start = 0i64;
        for (token, id) in tokens.iter().zip(ids) {
            let start = token.start_offset as i64;
            let end = token.end_offset as i64;
            write_varint(buf, id);
            write_varint(buf, zigzag(start - previous_start));
            write_varint(buf, zigzag(end - start));
            write_varint(buf, token.position_increment as u64);
            write_varint(buf, token.position_length as u64);
            previous_start = start;
        }
    }

    /// The record's bytes.
    pub(crate) fn finish(self) -> Vec<u8> {
        self.buf
    }
}

/// One element's tokens as a `.hlo` record stores them (Issues #596 and
/// #1880): the element's distinct terms, each listed once, and its tokens in
/// the order the analyzer produced them, each naming its term by index.
///
/// What a term query highlights in a token depends on the token's text
/// alone, so the highlighter tests each distinct term once instead of each
/// token, and builds [`Token`]s ([`Self::to_tokens`]) only when it needs
/// every token's position: for a phrase. Values of this type come from a
/// searcher's
/// [`highlight_tokens_batch`](crate::lexical::search::searcher::LexicalSearcher::highlight_tokens_batch),
/// which checks each record as it reads it, or from
/// [`Self::from_tokens`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredTokens {
    /// The distinct terms, one after another.
    terms: String,
    /// Where each term ends in `terms`; a term starts where the previous
    /// one ends.
    term_ends: Vec<usize>,
    /// The tokens, in the order the analyzer produced them. Each names one
    /// of the terms.
    tokens: Vec<StoredToken>,
}

/// One token of [`StoredTokens`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct StoredToken {
    /// The token's text: an index of [`StoredTokens::term`].
    pub term: usize,
    /// The token's first byte in the element's stored text.
    pub start_offset: usize,
    /// The byte after the token's last in the element's stored text.
    pub end_offset: usize,
    /// The positions from the previous token to this one: 0 for a token
    /// stacked on the previous one, more than 1 past a removed token.
    pub position_increment: usize,
    /// The positions the token spans: more than 1 for a multi-word
    /// synonym.
    pub position_length: usize,
}

impl StoredTokens {
    /// One element's stored tokens from `tokens`, in the order the analyzer
    /// produced them: the same as a `.hlo` record of them reads back as.
    /// Each distinct text becomes one term, in the order it first appears.
    ///
    /// For a [`LexicalSearcher`](crate::lexical::search::searcher::LexicalSearcher)
    /// that keeps tokens some other way and answers
    /// [`highlight_tokens_batch`](crate::lexical::search::searcher::LexicalSearcher::highlight_tokens_batch)
    /// with them.
    pub fn from_tokens(tokens: &[Token]) -> Self {
        let mut stored = StoredTokens {
            terms: String::new(),
            term_ends: Vec::new(),
            tokens: Vec::with_capacity(tokens.len()),
        };
        let mut index: AHashMap<&str, usize> = AHashMap::new();
        for token in tokens {
            let term = *index.entry(token.text.as_str()).or_insert_with(|| {
                stored.terms.push_str(&token.text);
                stored.term_ends.push(stored.terms.len());
                stored.term_ends.len() - 1
            });
            stored.tokens.push(StoredToken {
                term,
                start_offset: token.start_offset,
                end_offset: token.end_offset,
                position_increment: token.position_increment,
                position_length: token.position_length,
            });
        }
        stored
    }

    /// The number of terms listed for the element: its distinct terms, as
    /// the writer and [`Self::from_tokens`] list them.
    pub fn term_count(&self) -> usize {
        self.term_ends.len()
    }

    /// The distinct term at `index`, or `None` when `index` is not below
    /// [`Self::term_count`].
    pub fn term(&self, index: usize) -> Option<&str> {
        let end = *self.term_ends.get(index)?;
        let start = match index {
            0 => 0,
            _ => self.term_ends[index - 1],
        };
        Some(&self.terms[start..end])
    }

    /// The tokens, in the order the analyzer produced them.
    pub fn tokens(&self) -> &[StoredToken] {
        &self.tokens
    }

    /// Build the element's [`Token`]s: each with its text, byte offsets,
    /// position increment and position length, and its index in the element
    /// as its `position` (the highlighter numbers positions from the
    /// increments and does not read it).
    pub fn to_tokens(&self) -> Vec<Token> {
        #[cfg(test)]
        test_hooks::record_tokens_built();
        self.tokens
            .iter()
            .enumerate()
            .map(|(position, token)| {
                let term = self
                    .term(token.term)
                    .expect("a stored token names one of its element's terms");
                Token::with_offsets(term, position, token.start_offset, token.end_offset)
                    .with_position_increment(token.position_increment)
                    .with_position_length(token.position_length)
            })
            .collect()
    }
}

/// Counts what a test asks about the stored tokens (Issue #1880).
#[cfg(test)]
pub(crate) mod test_hooks {
    use std::cell::Cell;

    thread_local! {
        static TOKENS_BUILT: Cell<usize> = const { Cell::new(0) };
    }

    /// Count one element's tokens built by `StoredTokens::to_tokens`.
    pub(super) fn record_tokens_built() {
        TOKENS_BUILT.with(|count| count.set(count.get() + 1));
    }

    /// Elements whose tokens were built on this thread so far.
    pub(crate) fn tokens_built() -> usize {
        TOKENS_BUILT.with(Cell::get)
    }
}

/// Decode a record written by [`encode_record`].
///
/// Each element comes back with its distinct terms, and each token with its
/// term's index, byte offsets, position increment and position length.
///
/// # Errors
///
/// Returns an error when the record ends early, has bytes left over, names
/// a term it does not hold, holds a term that is not UTF-8, or codes an
/// offset outside `0..=usize::MAX`.
pub(crate) fn decode_record(bytes: &[u8]) -> Result<Vec<StoredTokens>> {
    let mut cursor = 0usize;
    let element_count = read_varint(bytes, &mut cursor, CONTAINER)? as usize;
    // Every element takes at least two bytes, so a count beyond the bytes
    // left is corrupt; bounding the capacity by them keeps a corrupt count
    // from reserving memory.
    let mut elements = Vec::with_capacity(element_count.min(bytes.len()));
    for _ in 0..element_count {
        let term_count = read_varint(bytes, &mut cursor, CONTAINER)? as usize;
        if term_count > bytes.len() - cursor {
            return Err(corrupted("a term count beyond the record"));
        }
        let mut terms = String::new();
        let mut term_ends = Vec::with_capacity(term_count);
        for _ in 0..term_count {
            let len = read_varint(bytes, &mut cursor, CONTAINER)? as usize;
            let end = cursor
                .checked_add(len)
                .filter(|&end| end <= bytes.len())
                .ok_or_else(|| corrupted("a term beyond the record"))?;
            let term = std::str::from_utf8(&bytes[cursor..end])
                .map_err(|_| corrupted("a term that is not UTF-8"))?;
            terms.push_str(term);
            term_ends.push(terms.len());
            cursor = end;
        }

        let token_count = read_varint(bytes, &mut cursor, CONTAINER)? as usize;
        if token_count > bytes.len() - cursor {
            return Err(corrupted("a token count beyond the record"));
        }
        let mut tokens = Vec::with_capacity(token_count);
        let mut start = 0i64;
        for _ in 0..token_count {
            // Compared before the cast, so no id wraps onto a held term
            // where `usize` is narrower than 64 bits.
            let term = read_varint(bytes, &mut cursor, CONTAINER)?;
            if term >= term_count as u64 {
                return Err(corrupted("a token naming a term the record does not hold"));
            }
            start = start
                .checked_add(unzigzag(read_varint(bytes, &mut cursor, CONTAINER)?))
                .ok_or_else(|| corrupted("a start offset out of range"))?;
            let end = start
                .checked_add(unzigzag(read_varint(bytes, &mut cursor, CONTAINER)?))
                .ok_or_else(|| corrupted("an end offset out of range"))?;
            let (Ok(start_offset), Ok(end_offset)) = (usize::try_from(start), usize::try_from(end))
            else {
                return Err(corrupted("a negative offset"));
            };
            let position_increment = read_varint(bytes, &mut cursor, CONTAINER)? as usize;
            let position_length = read_varint(bytes, &mut cursor, CONTAINER)? as usize;
            tokens.push(StoredToken {
                term: term as usize,
                start_offset,
                end_offset,
                position_increment,
                position_length,
            });
        }
        elements.push(StoredTokens {
            terms,
            term_ends,
            tokens,
        });
    }
    if cursor != bytes.len() {
        return Err(corrupted("bytes after the record"));
    }
    Ok(elements)
}

/// Builds a segment's `.hlo` part from its buffered documents.
pub(crate) struct HighlightOffsetsBuilder<'a> {
    /// The segment's doc ids, sorted and deduplicated: the `.norms` ids.
    doc_ids: &'a [u64],
    /// Field name to doc id to record. A doc id buffered twice keeps its
    /// later record, as the `.norms` part keeps its later length.
    fields: BTreeMap<&'a str, AHashMap<u64, &'a [u8]>>,
}

impl<'a> HighlightOffsetsBuilder<'a> {
    /// Collect the records of `docs`.
    ///
    /// # Arguments
    ///
    /// * `doc_ids` - The segment's doc ids, sorted and deduplicated.
    /// * `docs` - The buffered documents.
    ///
    /// # Returns
    ///
    /// `None` when no document has a record, so the segment gets no part.
    pub(crate) fn from_buffered(
        doc_ids: &'a [u64],
        docs: &'a [(u64, BufferedDocument)],
    ) -> Option<Self> {
        let mut fields: BTreeMap<&str, AHashMap<u64, &[u8]>> = BTreeMap::new();
        for (doc_id, doc) in docs {
            for (field, record) in &doc.highlight_tokens {
                fields
                    .entry(field.as_str())
                    .or_default()
                    .insert(*doc_id, record.as_slice());
            }
        }
        (!fields.is_empty()).then_some(HighlightOffsetsBuilder { doc_ids, fields })
    }

    /// Write the part's header, slot map and fields; the caller closes
    /// `writer`, which adds the footer.
    ///
    /// # Errors
    ///
    /// Returns an error if writing fails.
    pub(crate) fn write_to<W: StorageOutput>(&self, writer: &mut StructWriter<W>) -> Result<()> {
        writer.write_raw(MAGIC)?;
        writer.write_u8(VERSION)?;
        let contiguous = is_contiguous(self.doc_ids);
        writer.write_u8(if contiguous {
            FLAG_SLOT_MAP_CONTIGUOUS
        } else {
            0
        })?;
        writer.write_varint(self.doc_ids.len() as u64)?;
        writer.write_u64(self.doc_ids.first().copied().unwrap_or(0))?;
        writer.write_u64(self.doc_ids.last().copied().unwrap_or(0))?;
        if !contiguous {
            for pair in self.doc_ids.windows(2) {
                writer.write_varint(pair[1] - pair[0] - 1)?;
            }
        }

        writer.write_varint(self.fields.len() as u64)?;
        for (name, records) in &self.fields {
            let record_of = |doc_id: &u64| records.get(doc_id).copied().unwrap_or(&[]);
            let records_len: u64 = self
                .doc_ids
                .iter()
                .map(|doc_id| record_of(doc_id).len() as u64)
                .sum();
            writer.write_string(name)?;
            writer.write_varint(records_len)?;
            let mut offset = 0u64;
            for doc_id in self.doc_ids {
                writer.write_u64(offset)?;
                offset += record_of(doc_id).len() as u64;
            }
            writer.write_u64(offset)?;
            for doc_id in self.doc_ids {
                writer.write_raw(record_of(doc_id))?;
            }
        }
        Ok(())
    }
}

/// The part's bytes: copied to the heap under `Eager` loading, or read in
/// place from the mapped file under `Lazy`.
enum PartBytes {
    Heap(Box<[u8]>),
    Mapped(Box<dyn StorageInput>),
}

impl std::fmt::Debug for PartBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PartBytes::Heap(bytes) => write!(f, "Heap({} bytes)", bytes.len()),
            PartBytes::Mapped(_) => f.write_str("Mapped"),
        }
    }
}

impl PartBytes {
    fn bytes(&self) -> &[u8] {
        match self {
            PartBytes::Heap(bytes) => bytes,
            // `load` keeps an input only after `as_slice` returned the
            // whole part, and an input's slice does not change.
            PartBytes::Mapped(input) => input.as_slice().unwrap_or(&[]),
        }
    }
}

/// One field's offsets table and records, as byte ranges of the part.
#[derive(Debug)]
struct FieldSection {
    /// Where the `doc_count + 1` offsets start.
    offsets: usize,
    /// Where the records start; `parse` checked that the offsets stay
    /// within them.
    records: usize,
}

/// Reader for a segment's `.hlo` part (Issue #596).
#[derive(Debug)]
pub(crate) struct HighlightOffsetsReader {
    bytes: PartBytes,
    slot_map: SlotMap,
    fields: AHashMap<String, FieldSection>,
}

impl HighlightOffsetsReader {
    /// Load `{segment_id}.hlo` from `storage`, checking its footer and
    /// header.
    ///
    /// Under `Lazy` loading the part is read in place from its mapped file,
    /// when the input can lend it as one slice; otherwise it is copied.
    ///
    /// # Returns
    ///
    /// `None` when the segment has no part: it was written without any
    /// field opting into `highlight_offsets`, or before the option existed.
    ///
    /// # Errors
    ///
    /// Returns an error when the storage cannot tell whether the part exists
    /// (Issue #1907), and when the part's checksum, magic, version, flags,
    /// slot map or field directory is wrong.
    pub(crate) fn load(storage: &dyn Storage, segment_id: &str) -> Result<Option<Self>> {
        let name = format!("{segment_id}.{HIGHLIGHT_OFFSETS_SUFFIX}");
        if !storage.try_file_exists(&name)? {
            return Ok(None);
        }
        let mut input = storage.open_input(&name)?;
        let bytes = if storage.loading_mode() == LoadingMode::Lazy && input.as_slice().is_some() {
            PartBytes::Mapped(input)
        } else {
            let mut buf = Vec::new();
            std::io::Read::read_to_end(&mut input, &mut buf)?;
            PartBytes::Heap(buf.into_boxed_slice())
        };
        let (slot_map, fields) = parse(bytes.bytes())?;
        Ok(Some(HighlightOffsetsReader {
            bytes,
            slot_map,
            fields,
        }))
    }

    /// The record of `doc_id`'s `field`.
    ///
    /// # Returns
    ///
    /// `None` when the part has no section for `field`, the segment does
    /// not hold `doc_id`, or the document has no tokens stored for the
    /// field.
    pub(crate) fn record(&self, field: &str, doc_id: u64) -> Option<&[u8]> {
        let section = self.fields.get(field)?;
        let slot = self.slot_map.slot_of(doc_id)?;
        let bytes = self.bytes.bytes();
        let at = section.offsets + slot * 8;
        let start = LittleEndian::read_u64(&bytes[at..at + 8]) as usize;
        let end = LittleEndian::read_u64(&bytes[at + 8..at + 16]) as usize;
        (start < end).then(|| &bytes[section.records + start..section.records + end])
    }

    /// The names of the fields the part has records for.
    pub(crate) fn field_names(&self) -> impl Iterator<Item = &str> {
        self.fields.keys().map(String::as_str)
    }

    /// Whether the part is read in place from its mapped file.
    #[cfg(test)]
    pub(crate) fn is_mapped(&self) -> bool {
        matches!(self.bytes, PartBytes::Mapped(_))
    }
}

/// Check `bytes`' footer, then read its slot map and field directory.
fn parse(bytes: &[u8]) -> Result<(SlotMap, AHashMap<String, FieldSection>)> {
    let footer = FOOTER_LEN as usize;
    if bytes.len() < MAGIC.len() + 2 + footer {
        return Err(corrupted("a part shorter than its header and footer"));
    }
    let payload = &bytes[..bytes.len() - footer];
    let stored_crc = LittleEndian::read_u32(&bytes[payload.len()..]);
    let magic = LittleEndian::read_u32(&bytes[payload.len() + 4..]);
    if magic != FOOTER_MAGIC || crc32fast::hash(payload) != stored_crc {
        return Err(corrupted("a checksum mismatch"));
    }
    if &payload[..4] != MAGIC {
        return Err(corrupted("a foreign magic"));
    }
    if payload[4] != VERSION {
        return Err(corrupted(&format!("unknown version {}", payload[4])));
    }
    let flags = payload[5];
    if flags & !FLAG_SLOT_MAP_CONTIGUOUS != 0 {
        return Err(corrupted(&format!("unknown flags {flags:#04x}")));
    }

    let mut cursor = 6usize;
    let doc_count = read_varint(payload, &mut cursor, CONTAINER)?;
    let read_u64 = |cursor: &mut usize| -> Result<u64> {
        let end = *cursor + 8;
        if end > payload.len() {
            return Err(corrupted("a header beyond the part"));
        }
        let value = LittleEndian::read_u64(&payload[*cursor..end]);
        *cursor = end;
        Ok(value)
    };
    let min_doc_id = read_u64(&mut cursor)?;
    let max_doc_id = read_u64(&mut cursor)?;
    let slot_map = if flags & FLAG_SLOT_MAP_CONTIGUOUS != 0 {
        if doc_count > 0 && max_doc_id.checked_sub(min_doc_id) != Some(doc_count - 1) {
            return Err(corrupted(
                "a contiguous slot map whose range is not its count",
            ));
        }
        let count =
            u32::try_from(doc_count).map_err(|_| corrupted("a document count beyond u32"))?;
        SlotMap::Contiguous { min_doc_id, count }
    } else {
        if doc_count as usize > payload.len() {
            return Err(corrupted("a document count beyond the part"));
        }
        let mut ids = Vec::with_capacity(doc_count as usize);
        if doc_count > 0 {
            ids.push(min_doc_id);
            for _ in 1..doc_count {
                let delta = read_varint(payload, &mut cursor, CONTAINER)?;
                let next = ids[ids.len() - 1]
                    .checked_add(delta)
                    .and_then(|id| id.checked_add(1))
                    .ok_or_else(|| corrupted("a doc id past u64"))?;
                ids.push(next);
            }
            if ids[ids.len() - 1] != max_doc_id {
                return Err(corrupted("a slot map that does not end at its max doc id"));
            }
        }
        SlotMap::Sparse(ids)
    };

    let num_fields = read_varint(payload, &mut cursor, CONTAINER)?;
    let table_len = (doc_count as usize)
        .checked_add(1)
        .and_then(|slots| slots.checked_mul(8))
        .ok_or_else(|| corrupted("an offsets table beyond usize"))?;
    let mut fields = AHashMap::new();
    for _ in 0..num_fields {
        let name_len = read_varint(payload, &mut cursor, CONTAINER)? as usize;
        let name_end = cursor
            .checked_add(name_len)
            .filter(|&end| end <= payload.len())
            .ok_or_else(|| corrupted("a field name beyond the part"))?;
        let name = std::str::from_utf8(&payload[cursor..name_end])
            .map_err(|_| corrupted("a field name that is not UTF-8"))?
            .to_string();
        cursor = name_end;
        let records_len = read_varint(payload, &mut cursor, CONTAINER)? as usize;
        let offsets = cursor;
        let records = offsets
            .checked_add(table_len)
            .filter(|&records| records <= payload.len())
            .ok_or_else(|| corrupted("an offsets table beyond the part"))?;
        let end = records
            .checked_add(records_len)
            .filter(|&end| end <= payload.len())
            .ok_or_else(|| corrupted("records beyond the part"))?;
        // The offsets must rise from 0 to the records' length, so that
        // `record` can slice without checking them again.
        let mut previous = 0u64;
        for slot in 0..=doc_count as usize {
            let at = offsets + slot * 8;
            let offset = LittleEndian::read_u64(&payload[at..at + 8]);
            if offset < previous || (slot == 0 && offset != 0) {
                return Err(corrupted("offsets that do not rise from 0"));
            }
            previous = offset;
        }
        if previous != records_len as u64 {
            return Err(corrupted("offsets that do not end at the records' length"));
        }
        fields.insert(name, FieldSection { offsets, records });
        cursor = end;
    }
    if cursor != payload.len() {
        return Err(corrupted("bytes after the last field"));
    }
    Ok((slot_map, fields))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::file::{FileStorage, FileStorageConfig};
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

    fn token(text: &str, start: usize, end: usize, increment: usize, length: usize) -> Token {
        Token::with_offsets(text, 0, start, end)
            .with_position_increment(increment)
            .with_position_length(length)
    }

    /// The fields the highlighter reads, which a record must keep.
    fn kept(tokens: &[Token]) -> Vec<(String, usize, usize, usize, usize)> {
        tokens
            .iter()
            .map(|t| {
                (
                    t.text.clone(),
                    t.start_offset,
                    t.end_offset,
                    t.position_increment,
                    t.position_length,
                )
            })
            .collect()
    }

    /// Each element's tokens come back with their texts, byte offsets,
    /// position increments and position lengths: a synonym stacked on its
    /// word (increment 0, spanning two positions), the gap a dropped stop
    /// word leaves (increment 2), a token starting before the previous one,
    /// multi-byte offsets, an element with no tokens, and a repeated term.
    #[test]
    fn a_record_keeps_what_highlighting_reads() {
        let elements = vec![
            vec![
                token("big", 2, 5, 1, 1),
                token("large", 2, 5, 0, 2),
                token("dog", 6, 9, 2, 1),
                token("a", 0, 1, 1, 1),
                token("dog", 20, 23, 1, 1),
            ],
            vec![],
            vec![token("猫", 9, 12, 1, 1), token("である", 12, 21, 1, 1)],
        ];
        let decoded = decode_record(&encode_record(&elements)).unwrap();
        assert_eq!(decoded.len(), 3);
        for (decoded, original) in decoded.iter().zip(&elements) {
            let tokens = decoded.to_tokens();
            assert_eq!(kept(&tokens), kept(original));
            let positions: Vec<usize> = tokens.iter().map(|t| t.position).collect();
            assert_eq!(positions, (0..original.len()).collect::<Vec<_>>());
        }
    }

    /// A record lists each element's distinct terms once, in the order
    /// they first appear, and each token names its own text among them
    /// (Issue #1880): what lets highlighting test a term once for all its
    /// tokens.
    #[test]
    fn each_distinct_term_is_listed_once_and_named_by_its_tokens() {
        let elements = vec![
            vec![
                token("dog", 0, 3, 1, 1),
                token("big", 4, 7, 1, 1),
                token("dog", 8, 11, 1, 1),
                token("Dog", 12, 15, 1, 1),
                token("big", 16, 19, 1, 1),
            ],
            vec![],
        ];
        let decoded = decode_record(&encode_record(&elements)).unwrap();
        let terms = |stored: &StoredTokens| -> Vec<String> {
            (0..stored.term_count())
                .map(|index| stored.term(index).unwrap().to_string())
                .collect()
        };
        assert_eq!(terms(&decoded[0]), ["dog", "big", "Dog"]);
        assert_eq!(decoded[0].term(3), None, "no fourth term");
        let named: Vec<&str> = decoded[0]
            .tokens()
            .iter()
            .map(|t| decoded[0].term(t.term).unwrap())
            .collect();
        assert_eq!(named, ["dog", "big", "dog", "Dog", "big"]);
        let offsets: Vec<(usize, usize)> = decoded[0]
            .tokens()
            .iter()
            .map(|t| (t.start_offset, t.end_offset))
            .collect();
        assert_eq!(offsets, [(0, 3), (4, 7), (8, 11), (12, 15), (16, 19)]);
        assert_eq!(decoded[1].term_count(), 0);
        assert!(decoded[1].tokens().is_empty());
        assert!(decoded[1].to_tokens().is_empty());
        // Built straight from the tokens, they are the same.
        for (decoded, original) in decoded.iter().zip(&elements) {
            assert_eq!(&StoredTokens::from_tokens(original), decoded);
        }
    }

    /// A truncated record, one with bytes left over, and one naming a term
    /// it does not hold are refused rather than read wrong.
    #[test]
    fn a_malformed_record_is_refused() {
        let record = encode_record(&[vec![token("rust", 0, 4, 1, 1)]]);
        assert!(decode_record(&record[..record.len() - 1]).is_err());
        let mut longer = record.clone();
        longer.push(0);
        assert!(decode_record(&longer).is_err());
        // element count 1, one term "a", one token naming term 1.
        let bad_index = [1, 1, 1, b'a', 1, 1, 0, 2, 1, 1];
        assert!(decode_record(&bad_index).is_err());
    }

    /// Write a part over `doc_ids` (sorted) with `records`, `(doc id,
    /// field, tokens)`, to `storage` as segment `seg`.
    fn write_part(storage: &dyn Storage, doc_ids: &[u64], records: &[(u64, &str, Vec<Token>)]) {
        let docs: Vec<(u64, BufferedDocument)> = doc_ids
            .iter()
            .map(|&doc_id| {
                let mut doc = BufferedDocument::default();
                for (id, field, tokens) in records {
                    if *id == doc_id {
                        doc.highlight_tokens.insert(
                            field.to_string(),
                            encode_record(std::slice::from_ref(tokens)),
                        );
                    }
                }
                (doc_id, doc)
            })
            .collect();
        let builder = HighlightOffsetsBuilder::from_buffered(doc_ids, &docs).unwrap();
        let mut writer = StructWriter::new(storage.create_output("seg.hlo").unwrap());
        builder.write_to(&mut writer).unwrap();
        writer.close().unwrap();
    }

    fn records() -> Vec<(u64, &'static str, Vec<Token>)> {
        vec![
            (10, "body", vec![token("rust", 0, 4, 1, 1)]),
            (
                11,
                "body",
                vec![token("fast", 0, 4, 1, 1), token("code", 5, 9, 1, 1)],
            ),
            (11, "title", vec![token("intro", 0, 5, 1, 1)]),
            (13, "body", vec![token("tail", 3, 7, 1, 1)]),
        ]
    }

    /// Each document's record is found by its doc id, over a contiguous and
    /// a sparse slot map; a document without tokens for a field, a doc id
    /// the segment does not hold, and an unknown field have none.
    #[test]
    fn a_part_reads_each_documents_record() {
        for doc_ids in [vec![10, 11, 12, 13], vec![10, 11, 13, 1_000]] {
            let storage = MemoryStorage::new(MemoryStorageConfig::default());
            write_part(&storage, &doc_ids, &records());
            let part = HighlightOffsetsReader::load(&storage, "seg")
                .unwrap()
                .expect("a part");
            for (doc_id, field, tokens) in records() {
                let record = part.record(field, doc_id).expect("a record");
                assert_eq!(
                    kept(&decode_record(record).unwrap()[0].to_tokens()),
                    kept(&tokens),
                    "doc {doc_id} {field}, ids {doc_ids:?}"
                );
            }
            assert!(part.record("title", 10).is_none(), "no title tokens");
            assert!(part.record("body", 12).is_none(), "no body tokens");
            assert!(part.record("body", 14).is_none(), "an id it does not hold");
            assert!(part.record("other", 11).is_none(), "an unknown field");
            let mut fields: Vec<&str> = part.field_names().collect();
            fields.sort_unstable();
            assert_eq!(fields, ["body", "title"]);
        }
    }

    /// Under `Lazy` loading the part is read in place from its mapped
    /// file, and copied otherwise; both read the same records.
    #[test]
    fn a_lazy_part_is_read_in_place() {
        let dir = tempfile::TempDir::new().unwrap();
        for use_mmap in [true, false] {
            let mut config = FileStorageConfig::new(dir.path());
            config.use_mmap = use_mmap;
            let storage = FileStorage::new(dir.path(), config).unwrap();
            if use_mmap {
                write_part(&storage, &[10, 11, 12, 13], &records());
            }
            let part = HighlightOffsetsReader::load(&storage, "seg")
                .unwrap()
                .expect("a part");
            assert_eq!(part.is_mapped(), use_mmap);
            let record = decode_record(part.record("body", 11).unwrap()).unwrap();
            assert_eq!(kept(&record[0].to_tokens()), kept(&records()[1].2));
        }
    }

    /// A changed byte anywhere fails the checksum, and a segment with no
    /// part reads as `None`.
    #[test]
    fn a_corrupt_part_is_refused_and_a_missing_one_is_none() {
        let storage = MemoryStorage::new(MemoryStorageConfig::default());
        assert!(
            HighlightOffsetsReader::load(&storage, "seg")
                .unwrap()
                .is_none()
        );
        write_part(&storage, &[10, 11, 12, 13], &records());
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut storage.open_input("seg.hlo").unwrap(), &mut bytes)
            .unwrap();
        for at in [0, 5, bytes.len() / 2, bytes.len() - 9] {
            let mut corrupt = bytes.clone();
            corrupt[at] ^= 0x40;
            let mut output = storage.create_output("bad.hlo").unwrap();
            std::io::Write::write_all(&mut output, &corrupt).unwrap();
            output.close().unwrap();
            assert!(
                HighlightOffsetsReader::load(&storage, "bad").is_err(),
                "byte {at} changed"
            );
        }
    }

    /// No buffered document has a record, so the segment gets no part.
    #[test]
    fn no_record_writes_no_part() {
        let docs = vec![(10, BufferedDocument::default())];
        assert!(HighlightOffsetsBuilder::from_buffered(&[10], &docs).is_none());
    }
}
