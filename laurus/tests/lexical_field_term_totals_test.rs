//! Each field's term totals, stored in each segment and summed by the
//! reader (Issue #2004): `FieldStats::total_terms` is the field's term
//! occurrences, stacked ones included, and `unique_terms` its distinct
//! terms, per segment.

use std::sync::Arc;

use laurus::Document;
use laurus::analysis::analyzer::analyzer::Analyzer;
use laurus::analysis::analyzer::per_field::PerFieldAnalyzer;
use laurus::analysis::analyzer::pipeline::PipelineAnalyzer;
use laurus::analysis::token_filter::shingle::ShingleFilter;
use laurus::analysis::tokenizer::whitespace::WhitespaceTokenizer;
use laurus::lexical::InvertedIndexConfig;
use laurus::lexical::index::LexicalIndex;
use laurus::lexical::index::inverted::InvertedIndex;
use laurus::lexical::index::inverted::core::terms::TermDictionaryAccess;
use laurus::lexical::index::inverted::reader::InvertedIndexReader;
use laurus::storage::Storage;
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};

fn index() -> InvertedIndex {
    let words: Arc<dyn Analyzer> =
        Arc::new(PipelineAnalyzer::new(Arc::new(WhitespaceTokenizer::new())));
    let shingles: Arc<dyn Analyzer> = Arc::new(
        PipelineAnalyzer::new(Arc::new(WhitespaceTokenizer::new()))
            .add_filter(Arc::new(ShingleFilter::new(2, 2).unwrap())),
    );
    let analyzer = PerFieldAnalyzer::new(words);
    analyzer.add_analyzer("shingles", shingles);
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    let config = InvertedIndexConfig {
        analyzer: Arc::new(analyzer),
        ..Default::default()
    };
    InvertedIndex::create(storage, config).unwrap()
}

fn add(index: &InvertedIndex, texts: &[&str]) {
    let mut writer = index.writer().unwrap();
    for text in texts {
        let doc = Document::builder()
            .add_text("body", *text)
            .add_text("shingles", *text)
            .build();
        writer.add_document(doc).unwrap();
    }
    writer.commit().unwrap();
}

/// `(unique_terms, total_terms)` of `field`, as `field_stats` reports them.
fn totals(index: &InvertedIndex, field: &str) -> (u64, u64) {
    let stats = index.reader().unwrap().field_stats(field).unwrap().unwrap();
    (stats.unique_terms, stats.total_terms)
}

/// `(distinct terms, total term frequency)` of `field`, counted by walking
/// its terms over every segment.
fn walked(index: &InvertedIndex, field: &str) -> (u64, u64) {
    let reader = index.reader().unwrap();
    let inverted = reader
        .as_any()
        .downcast_ref::<InvertedIndexReader>()
        .unwrap();
    let terms = inverted.terms(field).unwrap().unwrap();
    (terms.size().unwrap(), terms.sum_total_term_freq().unwrap())
}

#[test]
fn term_totals_are_stored_and_summed() {
    let index = index();
    add(&index, &["a b a", "b c"]);
    // One segment: the totals are the walked ones. "a b a" and "b c" hold
    // a (2), b (2), c (1); with shingles, also "a b", "b a", "b c".
    assert_eq!(totals(&index, "body"), (3, 5));
    assert_eq!(totals(&index, "body"), walked(&index, "body"));
    assert_eq!(totals(&index, "shingles"), (6, 8));
    assert_eq!(totals(&index, "shingles"), walked(&index, "shingles"));
    // The lengths count positions, not the stacked shingles.
    let stats = index
        .reader()
        .unwrap()
        .field_stats("shingles")
        .unwrap()
        .unwrap();
    assert_eq!(stats.avg_length * stats.doc_count as f64, 5.0);

    // A second segment: the occurrences add up; a term both segments hold
    // ("c") counts once in each segment's distinct terms.
    add(&index, &["c d"]);
    assert_eq!(totals(&index, "body"), (3 + 2, 5 + 2));
    assert_eq!(walked(&index, "body"), (4, 7));

    // A merge writes one segment, whose distinct terms are exact again.
    index.optimize().unwrap();
    assert_eq!(totals(&index, "body"), (4, 7));
    assert_eq!(totals(&index, "body"), walked(&index, "body"));
}

/// A document deleted before its segment is written is not counted; one
/// deleted after counts until a merge rewrites the segment without it.
#[test]
fn deleted_documents_count_until_a_merge() {
    let index = index();
    let mut writer = index.writer().unwrap();
    let kept = writer
        .add_document(Document::builder().add_text("body", "a b").build())
        .unwrap();
    let dropped = writer
        .add_document(Document::builder().add_text("body", "c c d").build())
        .unwrap();
    writer.delete_document(dropped).unwrap();
    writer.commit().unwrap();
    assert_eq!(totals(&index, "body"), (2, 2));

    let mut writer = index.writer().unwrap();
    writer
        .add_document(Document::builder().add_text("body", "e f f").build())
        .unwrap();
    writer.commit().unwrap();
    let mut writer = index.writer().unwrap();
    writer.delete_document(kept).unwrap();
    writer.commit().unwrap();
    // "a b" is deleted, but its segment still counts it.
    assert_eq!(totals(&index, "body"), (2 + 2, 2 + 3));
    index.optimize().unwrap();
    assert_eq!(totals(&index, "body"), (2, 3));
}

/// The engine refuses a field name holding `:` (Issue #2007), but the
/// inverted index under it does not check names: the totals of `a:b`'s
/// terms stay `a:b`'s, not `a`'s.
#[test]
fn a_field_name_with_a_colon_keeps_its_totals() {
    let index = index();
    let mut writer = index.writer().unwrap();
    writer
        .add_document(
            Document::builder()
                .add_text("a", "x")
                .add_text("a:b", "y z z")
                .build(),
        )
        .unwrap();
    writer.commit().unwrap();
    assert_eq!(totals(&index, "a"), (1, 1));
    assert_eq!(totals(&index, "a:b"), (2, 3));
}
