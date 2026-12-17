//! A segment's reading counts (Issue #2019): for each field that records
//! readings ([`TextOption::readings`]), how many times each of its terms
//! was read each way, as the analyzer gave the readings
//! ([`READING_ATTRIBUTE`]).
//!
//! Spell correction looks a word's reading up here to find the terms that
//! read as it does, which edit distance cannot find: a word typed with the
//! wrong kanji for its reading is no closer to the intended one by edit
//! distance than any other word.
//!
//! # Format (`{segment_id}.rdg`)
//!
//! ```text
//! magic "RDGF" | version u8 = 1 | field_count varint
//! per field, in name order:
//!   name (varint length + UTF-8) | entry_count varint
//!   per entry, ordered by reading, then term:
//!     reading (varint length + UTF-8) | term (varint length + UTF-8)
//!     | count varint (1 or more)
//! CRC-32 footer (StructWriter)
//! ```
//!
//! A merge adds up the counts of its source segments, so a deleted
//! document's readings stay counted; the counts are the field's readings
//! as they were indexed, not as they are now.
//!
//! [`TextOption::readings`]: crate::lexical::core::field::TextOption::readings
//! [`READING_ATTRIBUTE`]: crate::analysis::token::READING_ATTRIBUTE

use std::collections::BTreeMap;

use ahash::AHashMap;
use byteorder::{ByteOrder, LittleEndian};

use crate::analysis::token::Token;
use crate::error::{LaurusError, Result};
use crate::lexical::core::analyzed::TermReading;
use crate::storage::structured::{FOOTER_LEN, FOOTER_MAGIC, StructWriter};
use crate::storage::{Storage, StorageOutput};
use crate::util::varint::read_varint;

/// The part's suffix: `{segment_id}.rdg`.
pub(crate) const READINGS_SUFFIX: &str = "rdg";

const MAGIC: &[u8; 4] = b"RDGF";
const VERSION: u8 = 1;
/// The container name the varint reader reports in its errors.
const CONTAINER: &str = "readings";

fn corrupted(what: &str) -> LaurusError {
    LaurusError::index(format!(
        "Corrupted .{READINGS_SUFFIX} part: {what} — rebuild the segment"
    ))
}

/// The readings of a field value's tokens: how many times each term was
/// read each way, for the tokens that carry a reading, in the order the
/// pairs first occur.
pub(crate) fn term_readings(tokens: &[Token]) -> Vec<TermReading> {
    let mut at: AHashMap<(&str, &str), usize> = AHashMap::new();
    let mut readings: Vec<TermReading> = Vec::new();
    for token in tokens {
        let Some(reading) = token.reading() else {
            continue;
        };
        match at.get(&(token.text.as_str(), reading)) {
            Some(&index) => readings[index].count += 1,
            None => {
                at.insert((token.text.as_str(), reading), readings.len());
                readings.push(TermReading {
                    term: token.text.clone(),
                    reading: reading.to_string(),
                    count: 1,
                });
            }
        }
    }
    readings
}

/// The reading counts a writer adds up for the segment it writes: per
/// field, per reading and term, the number of tokens read that way.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct ReadingCounts {
    fields: BTreeMap<String, AHashMap<(String, String), u64>>,
}

impl ReadingCounts {
    /// Whether no field has a count.
    pub(crate) fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Add `count` readings of `term` as `reading` in `field`.
    pub(crate) fn add(&mut self, field: &str, reading: &str, term: &str, count: u64) {
        if count == 0 {
            return;
        }
        let counts = match self.fields.get_mut(field) {
            Some(counts) => counts,
            None => self.fields.entry(field.to_string()).or_default(),
        };
        *counts
            .entry((reading.to_string(), term.to_string()))
            .or_insert(0) += count;
    }

    /// Add a document's readings of `field`.
    pub(crate) fn add_document(&mut self, field: &str, readings: &[TermReading]) {
        for reading in readings {
            self.add(field, &reading.reading, &reading.term, reading.count);
        }
    }

    /// Add the counts of a segment's part, for each field `keep` accepts:
    /// a merge's sum of its source segments.
    pub(crate) fn add_part(&mut self, part: &ReadingsReader, keep: impl Fn(&str) -> bool) {
        for (field, readings) in &part.fields {
            if !keep(field) {
                continue;
            }
            for (reading, terms) in &readings.by_reading {
                for (term, count) in terms {
                    self.add(field, reading, term, *count);
                }
            }
        }
    }

    /// Write the part's payload (the caller closes the writer, which adds
    /// the footer).
    ///
    /// # Errors
    ///
    /// Returns an error if writing fails.
    pub(crate) fn write_to<W: StorageOutput>(&self, writer: &mut StructWriter<W>) -> Result<()> {
        writer.write_raw(MAGIC)?;
        writer.write_u8(VERSION)?;
        writer.write_varint(self.fields.len() as u64)?;
        for (name, counts) in &self.fields {
            let mut entries: Vec<(&(String, String), &u64)> = counts.iter().collect();
            entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
            writer.write_string(name)?;
            writer.write_varint(entries.len() as u64)?;
            for ((reading, term), count) in entries {
                writer.write_string(reading)?;
                writer.write_string(term)?;
                writer.write_varint(*count)?;
            }
        }
        Ok(())
    }
}

/// One field's counts, by reading and by term.
#[derive(Debug, Default)]
struct FieldReadings {
    /// Reading to the terms read so, with their counts, in term order.
    by_reading: AHashMap<String, Vec<(String, u64)>>,
    /// Term to the number of its tokens read any way.
    totals: AHashMap<String, u64>,
}

/// Reader for a segment's `.rdg` part (Issue #2019), held in memory.
#[derive(Debug, Default)]
pub(crate) struct ReadingsReader {
    fields: AHashMap<String, FieldReadings>,
}

impl ReadingsReader {
    /// Load `{segment_id}.rdg` from `storage`, checking its footer and
    /// header.
    ///
    /// # Returns
    ///
    /// `None` when the segment has no part: no field of it records
    /// readings.
    ///
    /// # Errors
    ///
    /// Returns an error when the storage cannot tell whether the part
    /// exists, and when the part's checksum, magic, version or entries are
    /// wrong.
    pub(crate) fn load(storage: &dyn Storage, segment_id: &str) -> Result<Option<Self>> {
        let name = format!("{segment_id}.{READINGS_SUFFIX}");
        if !storage.try_file_exists(&name)? {
            return Ok(None);
        }
        let mut input = storage.open_input(&name)?;
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut input, &mut bytes)?;
        parse(&bytes).map(Some)
    }

    /// The terms of `field` read as `reading`, with the number of their
    /// tokens read so, in term order; empty when there are none.
    pub(crate) fn terms(&self, field: &str, reading: &str) -> &[(String, u64)] {
        self.fields
            .get(field)
            .and_then(|readings| readings.by_reading.get(reading))
            .map_or(&[], Vec::as_slice)
    }

    /// The number of tokens of `term` in `field` read any way.
    pub(crate) fn total(&self, field: &str, term: &str) -> u64 {
        self.fields
            .get(field)
            .and_then(|readings| readings.totals.get(term))
            .copied()
            .unwrap_or(0)
    }

    /// The fields the part has counts for.
    #[cfg(test)]
    pub(crate) fn field_names(&self) -> impl Iterator<Item = &str> {
        self.fields.keys().map(String::as_str)
    }
}

/// Read a varint-length-prefixed UTF-8 string at `cursor`.
fn read_string(payload: &[u8], cursor: &mut usize) -> Result<String> {
    let len = read_varint(payload, cursor, CONTAINER)?;
    let end = usize::try_from(len)
        .ok()
        .and_then(|len| cursor.checked_add(len))
        .filter(|&end| end <= payload.len())
        .ok_or_else(|| corrupted("a string beyond the part"))?;
    let text = std::str::from_utf8(&payload[*cursor..end])
        .map_err(|_| corrupted("a string that is not UTF-8"))?
        .to_string();
    *cursor = end;
    Ok(text)
}

fn parse(bytes: &[u8]) -> Result<ReadingsReader> {
    let footer = FOOTER_LEN as usize;
    if bytes.len() < MAGIC.len() + 1 + footer {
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
    let mut cursor = 5usize;
    let field_count = read_varint(payload, &mut cursor, CONTAINER)?;
    let mut fields: AHashMap<String, FieldReadings> = AHashMap::new();
    for _ in 0..field_count {
        let name = read_string(payload, &mut cursor)?;
        let entry_count = read_varint(payload, &mut cursor, CONTAINER)?;
        let mut readings = FieldReadings::default();
        for _ in 0..entry_count {
            let reading = read_string(payload, &mut cursor)?;
            let term = read_string(payload, &mut cursor)?;
            let count = read_varint(payload, &mut cursor, CONTAINER)?;
            if count == 0 {
                return Err(corrupted("a count of 0"));
            }
            *readings.totals.entry(term.clone()).or_insert(0) += count;
            readings
                .by_reading
                .entry(reading)
                .or_default()
                .push((term, count));
        }
        if fields.insert(name, readings).is_some() {
            return Err(corrupted("a field listed twice"));
        }
    }
    if cursor != payload.len() {
        return Err(corrupted("bytes after the last field"));
    }
    Ok(ReadingsReader { fields })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
    use std::sync::Arc;

    fn storage() -> Arc<dyn Storage> {
        Arc::new(MemoryStorage::new(MemoryStorageConfig::default()))
    }

    fn write(storage: &dyn Storage, segment: &str, counts: &ReadingCounts) {
        let output = storage
            .create_output(&format!("{segment}.{READINGS_SUFFIX}"))
            .unwrap();
        let mut writer = StructWriter::new(output);
        counts.write_to(&mut writer).unwrap();
        writer.close().unwrap();
    }

    fn token(text: &str, reading: Option<&str>) -> Token {
        let token = Token::new(text, 0);
        match reading {
            Some(reading) => token.with_reading(reading),
            None => token,
        }
    }

    #[test]
    fn term_readings_counts_each_term_and_reading() {
        let tokens = [
            token("機械", Some("キカイ")),
            token("機会", Some("キカイ")),
            token("機械", Some("キカイ")),
            token("学習", Some("ガクシュウ")),
            token("学習", None),
        ];
        let readings = term_readings(&tokens);
        let as_tuples: Vec<(&str, &str, u64)> = readings
            .iter()
            .map(|r| (r.term.as_str(), r.reading.as_str(), r.count))
            .collect();
        assert_eq!(
            as_tuples,
            vec![
                ("機械", "キカイ", 2),
                ("機会", "キカイ", 1),
                ("学習", "ガクシュウ", 1),
            ]
        );
    }

    #[test]
    fn counts_round_trip_through_the_part() {
        let storage = storage();
        let mut counts = ReadingCounts::default();
        counts.add("body", "キカイ", "機械", 3);
        counts.add("body", "キカイ", "機会", 1);
        counts.add("body", "キカイ", "機械", 2);
        counts.add("body", "ハシ", "橋", 4);
        counts.add("title", "キカイ", "機械", 1);
        write(storage.as_ref(), "seg", &counts);

        let part = ReadingsReader::load(storage.as_ref(), "seg")
            .unwrap()
            .unwrap();
        assert_eq!(
            part.terms("body", "キカイ"),
            &[("機会".to_string(), 1), ("機械".to_string(), 5)]
        );
        assert_eq!(part.terms("title", "キカイ"), &[("機械".to_string(), 1)]);
        assert!(part.terms("body", "ガクシュウ").is_empty());
        assert!(part.terms("other", "キカイ").is_empty());
        assert_eq!(part.total("body", "機械"), 5);
        assert_eq!(part.total("body", "学習"), 0);
        let mut names: Vec<&str> = part.field_names().collect();
        names.sort_unstable();
        assert_eq!(names, vec!["body", "title"]);
    }

    #[test]
    fn a_merge_adds_up_the_parts_of_the_fields_it_keeps() {
        let storage = storage();
        let mut first = ReadingCounts::default();
        first.add("body", "キカイ", "機械", 2);
        first.add("title", "キカイ", "機械", 1);
        write(storage.as_ref(), "a", &first);
        let mut second = ReadingCounts::default();
        second.add("body", "キカイ", "機械", 3);
        second.add("body", "キカイ", "機会", 1);
        write(storage.as_ref(), "b", &second);

        let mut merged = ReadingCounts::default();
        for segment in ["a", "b"] {
            let part = ReadingsReader::load(storage.as_ref(), segment)
                .unwrap()
                .unwrap();
            merged.add_part(&part, |field| field != "title");
        }
        let mut expected = ReadingCounts::default();
        expected.add("body", "キカイ", "機械", 5);
        expected.add("body", "キカイ", "機会", 1);
        assert_eq!(merged, expected);
    }

    #[test]
    fn a_segment_without_the_part_has_none() {
        let storage = storage();
        assert!(
            ReadingsReader::load(storage.as_ref(), "seg")
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn a_damaged_part_is_refused() {
        let storage = storage();
        let mut counts = ReadingCounts::default();
        counts.add("body", "キカイ", "機械", 1);
        write(storage.as_ref(), "seg", &counts);
        let name = format!("seg.{READINGS_SUFFIX}");
        let mut input = storage.open_input(&name).unwrap();
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut input, &mut bytes).unwrap();
        drop(input);

        let mut flipped = bytes.clone();
        flipped[8] ^= 0x01;
        let err = parse(&flipped).unwrap_err().to_string();
        assert!(err.contains("checksum"), "{err}");

        // A payload of another version, with its checksum made to match.
        let mut other = bytes.clone();
        other[4] = 2;
        let payload_len = other.len() - FOOTER_LEN as usize;
        let crc = crc32fast::hash(&other[..payload_len]);
        LittleEndian::write_u32(&mut other[payload_len..], crc);
        let err = parse(&other).unwrap_err().to_string();
        assert!(err.contains("unknown version 2"), "{err}");
    }
}
