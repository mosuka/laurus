//! A field's reading counts (Issue #2019) through the index: written at
//! each flush, added up by a merge, and read back by
//! [`LexicalIndexReader::terms_read_as`] with its share threshold and
//! document frequencies.
//!
//! The analyzer here reads `term/READING` words, so a test sets each
//! token's reading as it needs, which a dictionary would not let it.

use std::collections::HashMap;
use std::sync::Arc;

use crate::Document;
use crate::analysis::analyzer::analyzer::Analyzer;
use crate::analysis::token::{Token, TokenStream};
use crate::error::Result;
use crate::lexical::core::field::{FieldOption, TextOption};
use crate::lexical::index::LexicalIndex;
use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
use crate::lexical::reader::{MIN_READING_SHARE, ReadTerm};
use crate::storage::Storage;
use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

/// Splits on whitespace; a word `term/READING` is the token `term` read
/// as `READING`, any other word a token with no reading.
#[derive(Debug)]
struct SlashReadings;

impl Analyzer for SlashReadings {
    fn analyze(&self, text: &str) -> Result<TokenStream> {
        let tokens: Vec<Token> = text
            .split_whitespace()
            .enumerate()
            .map(|(position, word)| match word.split_once('/') {
                Some((term, reading)) => Token::new(term, position).with_reading(reading),
                None => Token::new(word, position),
            })
            .collect();
        Ok(Box::new(tokens.into_iter()))
    }

    fn name(&self) -> &'static str {
        "slash_readings"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// An index whose `body` records readings and whose `plain` does not.
fn index() -> InvertedIndex {
    let mut fields = HashMap::new();
    fields.insert(
        "body".to_string(),
        FieldOption::Text(TextOption::default().readings(true)),
    );
    fields.insert(
        "plain".to_string(),
        FieldOption::Text(TextOption::default()),
    );
    let config = InvertedIndexConfig {
        fields,
        analyzer: Arc::new(SlashReadings),
        ..Default::default()
    };
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    InvertedIndex::create(storage, config).unwrap()
}

/// Commit `docs` as one segment, `(doc_id, body)` each, with the same text
/// in `plain`.
fn commit(index: &InvertedIndex, docs: &[(u64, &str)]) {
    let mut writer = index.writer().unwrap();
    for (doc_id, body) in docs {
        writer
            .upsert_document(
                *doc_id,
                Document::builder()
                    .add_text("body", *body)
                    .add_text("plain", *body)
                    .build(),
            )
            .unwrap();
    }
    writer.commit().unwrap();
}

fn read_as(index: &InvertedIndex, field: &str, reading: &str) -> Vec<ReadTerm> {
    index
        .reader()
        .unwrap()
        .terms_read_as(field, reading)
        .unwrap()
}

fn terms(read: &[ReadTerm]) -> Vec<(&str, u64)> {
    read.iter().map(|t| (t.term.as_str(), t.doc_freq)).collect()
}

/// The terms of a reading come from every segment, most documents first,
/// each with its share of its own tokens; a field that records no readings
/// and a reading no token had give none.
#[test]
fn the_terms_of_a_reading_come_from_every_segment() {
    let index = index();
    commit(
        &index,
        &[
            (1, "機械/キカイ 学習/ガクシュウ"),
            (2, "機械/キカイ 工学/コウガク"),
        ],
    );
    commit(
        &index,
        &[(3, "機会/キカイ がある"), (4, "機械/キカイ 機会/キカイ")],
    );

    let read = read_as(&index, "body", "キカイ");
    assert_eq!(terms(&read), vec![("機械", 3), ("機会", 2)]);
    assert!(read.iter().all(|t| t.share == 1.0), "{read:?}");
    assert!(read_as(&index, "plain", "キカイ").is_empty());
    assert!(read_as(&index, "body", "ハシ").is_empty());
}

/// A term goes under a reading only when at least `MIN_READING_SHARE` of
/// its tokens were read so, counted over the segments together.
#[test]
fn a_rare_reading_of_a_term_is_left_out() {
    let index = index();
    // 日本: ニホン 19 times, ニッポン once, the second in its own segment.
    let nihon: Vec<String> = (1..=19).map(|_| "日本/ニホン".to_string()).collect();
    commit(&index, &[(1, &nihon.join(" "))]);
    commit(&index, &[(2, "日本/ニッポン 二本/ニホン")]);

    let share = 1.0 / 20.0;
    assert!(share < MIN_READING_SHARE);
    assert!(read_as(&index, "body", "ニッポン").is_empty());
    let read = read_as(&index, "body", "ニホン");
    assert_eq!(terms(&read), vec![("日本", 2), ("二本", 1)]);
    assert_eq!(read[0].share, 19.0 / 20.0);
    assert_eq!(read[1].share, 1.0);
}

/// A merge adds up its segments' counts, those of deleted documents
/// included; a term no document holds any more is left out.
#[test]
fn a_merge_adds_up_the_counts_and_drops_a_term_no_document_holds() {
    let index = index();
    commit(&index, &[(1, "橋/ハシ 箸/ハシ"), (2, "橋/ハシ")]);
    commit(&index, &[(3, "端/ハシ 橋/ハシ")]);
    let before = read_as(&index, "body", "ハシ");
    assert_eq!(terms(&before), vec![("橋", 3), ("端", 1), ("箸", 1)]);

    index.optimize().unwrap();
    assert_eq!(read_as(&index, "body", "ハシ"), before);

    // Deleting the only document with 箸: until a merge the term is still
    // in the field, deleted documents counting; after it, it is not.
    let mut writer = index.writer().unwrap();
    writer.delete_document(1).unwrap();
    writer.commit().unwrap();
    assert_eq!(
        terms(&read_as(&index, "body", "ハシ")),
        vec![("橋", 3), ("端", 1), ("箸", 1)]
    );
    // A second segment, so that the merge rewrites the first.
    commit(&index, &[(4, "その他")]);
    index.optimize().unwrap();
    assert_eq!(
        terms(&read_as(&index, "body", "ハシ")),
        vec![("橋", 2), ("端", 1)]
    );
}

/// A document parsed ahead of the writer carries the readings an added one
/// would, for the fields that record them, and the writer counts them.
#[test]
fn a_parsed_document_carries_its_readings() {
    use crate::lexical::core::analyzed::TermReading;
    use crate::lexical::core::parser::DocumentParser;

    let mut fields = HashMap::new();
    fields.insert(
        "body".to_string(),
        FieldOption::Text(TextOption::default().readings(true)),
    );
    fields.insert(
        "plain".to_string(),
        FieldOption::Text(TextOption::default()),
    );
    let parsed = DocumentParser::new(Arc::new(SlashReadings))
        .with_fields(fields)
        .parse(
            Document::builder()
                .add_text("body", "橋/ハシ 箸/ハシ 橋/ハシ")
                .add_text("plain", "橋/ハシ")
                .build(),
        )
        .unwrap();
    let reading = |term: &str, count: u64| TermReading {
        term: term.to_string(),
        reading: "ハシ".to_string(),
        count,
    };
    assert_eq!(
        parsed.term_readings.get("body"),
        Some(&vec![reading("橋", 2), reading("箸", 1)])
    );
    assert!(!parsed.term_readings.contains_key("plain"));

    let index = index();
    let mut writer = index.writer().unwrap();
    writer.upsert_analyzed_document(1, parsed).unwrap();
    writer.commit().unwrap();
    assert_eq!(
        terms(&read_as(&index, "body", "ハシ")),
        vec![("橋", 1), ("箸", 1)]
    );
}
