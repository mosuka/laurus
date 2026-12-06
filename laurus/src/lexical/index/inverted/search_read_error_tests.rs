//! Searches whose read of a segment part fails (Issue #1906).
//!
//! Since Issue #1905, a segment reader returns an error for a part that
//! exists but cannot be opened. These tests check that a search returns that
//! error too, rather than a result that reads the part as no document or no
//! value. The segments are written loose (`use_compound: false`), each part a
//! file of its own, so that a [`FailOn`] storage fails one part alone.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::Document;
use crate::error::Result;
use crate::lexical::index::config::InvertedIndexConfig;
use crate::lexical::index::inverted::reader::{InvertedIndexReader, InvertedIndexReaderConfig};
use crate::lexical::query::LexicalSearchResults;
use crate::lexical::query::Query;
use crate::lexical::query::range::NumericRangeQuery;
use crate::lexical::query::term::TermQuery;
use crate::lexical::reader::LexicalIndexReader;
use crate::lexical::search::features::facet::{FacetCollector, FacetConfig};
use crate::lexical::search::searcher::LexicalSearchRequest;
use crate::lexical::store::LexicalStore;
use crate::lexical::store::config::LexicalIndexConfig;
use crate::storage::Storage;
use crate::storage::manifest::test_support::FailOn;
use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

/// A store on a storage that, while armed, fails to open every file whose
/// name contains its target.
struct Failing {
    failing: Arc<FailOn>,
    storage: Arc<dyn Storage>,
    store: LexicalStore,
}

impl Failing {
    /// Commits each of `segments` as one segment of a store without a schema,
    /// writing DocValues when `doc_values` is set, then opens the store again
    /// on the same storage, so that its reader has loaded no part yet. The
    /// failure is not armed.
    fn new(target: &'static str, doc_values: bool, segments: Vec<Vec<Document>>) -> Self {
        let inner: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let failing = Arc::new(FailOn::open(inner, target));
        failing.armed.store(false, Ordering::SeqCst);
        let storage: Arc<dyn Storage> = failing.clone();
        let config = || {
            LexicalIndexConfig::Inverted(InvertedIndexConfig {
                use_compound: false,
                store_doc_values: doc_values,
                ..Default::default()
            })
        };
        let writing = LexicalStore::new(storage.clone(), config()).unwrap();
        let mut doc_id = 0;
        for documents in segments {
            for document in documents {
                writing.upsert_document(doc_id, document).unwrap();
                doc_id += 1;
            }
            writing.commit().unwrap();
        }
        drop(writing);
        let store = LexicalStore::new(storage.clone(), config()).unwrap();
        Failing {
            failing,
            storage,
            store,
        }
    }

    /// Runs `f` with the failure armed, and returns what it returns and
    /// whether a failure was injected.
    fn armed<T>(&self, f: impl FnOnce() -> T) -> (T, bool) {
        let before = self.failing.failures.load(Ordering::SeqCst);
        self.failing.armed.store(true, Ordering::SeqCst);
        let out = f();
        self.failing.armed.store(false, Ordering::SeqCst);
        (out, self.failing.failures.load(Ordering::SeqCst) > before)
    }

    /// A reader of the store's segments that opens each of them anew, so
    /// that none of their parts is loaded, whatever the store loaded.
    fn fresh_reader(&self) -> InvertedIndexReader {
        let store_reader = self.store.reader_for_tests().unwrap();
        let infos = store_reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap()
            .segment_readers()
            .iter()
            .map(|segment| segment.read().unwrap().segment_info().clone())
            .collect();
        InvertedIndexReader::new(
            infos,
            self.storage.clone(),
            InvertedIndexReaderConfig::default(),
        )
        .unwrap()
    }

    /// A search that reads every segment's dictionary, postings and lengths,
    /// but no stored document and no DocValues, and builds the store's
    /// searcher.
    fn warm(&self) {
        let found = self.store.search(term_search()).unwrap();
        assert!(!found.hits.is_empty());
    }
}

/// Whether `result` is the error a [`FailOn`] injects.
fn is_injected<T>(result: &Result<T>) -> bool {
    matches!(result, Err(e) if e.to_string().contains("injected failure opening"))
}

/// What a search returned, for an assertion message.
fn outcome(result: &Result<LexicalSearchResults>) -> String {
    match result {
        Ok(results) => format!(
            "Ok: {} hits, {} with a document",
            results.hits.len(),
            results
                .hits
                .iter()
                .filter(|hit| hit.document.is_some())
                .count()
        ),
        Err(e) => format!("Err: {e}"),
    }
}

/// `count` documents from the `first`th: `body` holds "word"; `n` and `m`
/// hold the same integer, falling as the id rises; `cat` is "a" or "b"; and
/// `num_text` holds a number as text.
fn documents(first: i64, count: i64) -> Vec<Document> {
    (first..first + count)
        .map(|i| {
            Document::builder()
                .add_text("body", "word")
                .add_integer("n", 100 - i)
                .add_integer("m", 100 - i)
                .add_text("cat", if i % 2 == 0 { "a" } else { "b" })
                .add_text("num_text", (10 + i).to_string())
                .build()
        })
        .collect()
}

/// The two layouts a field sort runs on: one segment, sorted on the whole
/// reader, and two, sorted on each segment through the per-segment fanout.
fn layouts() -> [(&'static str, Vec<Vec<Document>>); 2] {
    [
        ("one segment", vec![documents(0, 12)]),
        ("two segments", vec![documents(0, 6), documents(6, 6)]),
    ]
}

/// A search for every document that loads none of them.
fn term_search() -> LexicalSearchRequest {
    LexicalSearchRequest::new(Box::new(TermQuery::new("body", "word")))
        .limit(20)
        .load_documents(false)
}

/// A search for every document, sorted by `field`.
fn sorted_by(field: &str) -> LexicalSearchRequest {
    term_search().sort_by_field_asc(field)
}

/// A search that loads its hits' documents in parallel, as one with a
/// timeout, `parallel` and more than 10 hits does, returns the error of a
/// stored document it cannot read, as the sequential load does, rather than
/// a hit without its document.
#[test]
fn a_search_returns_the_error_of_a_stored_document_it_loads() {
    let fixture = Failing::new(".docs", true, vec![documents(0, 12)]);
    fixture.warm();
    let mut wrong = Vec::new();
    for (path, request) in [
        (
            "parallel",
            term_search()
                .load_documents(true)
                .parallel(true)
                .timeout_ms(60_000),
        ),
        ("sequential", term_search().load_documents(true)),
    ] {
        let (result, injected) = fixture.armed(|| fixture.store.search(request));
        if !injected || !is_injected(&result) {
            wrong.push(format!("{path}: injected {injected}, {}", outcome(&result)));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A field-sorted search returns the error of a stored document it reads a
/// sort value from, rather than ranking the document as one without a value.
/// The field has no DocValues, so every value is read from the stored
/// documents.
#[test]
fn a_field_sort_returns_the_error_of_a_stored_document() {
    let mut wrong = Vec::new();
    for (layout, segments) in layouts() {
        let fixture = Failing::new(".docs", false, segments);
        fixture.warm();
        let (result, injected) = fixture.armed(|| fixture.store.search(sorted_by("n")));
        if !injected || !is_injected(&result) {
            wrong.push(format!(
                "{layout}: injected {injected}, {}",
                outcome(&result)
            ));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A field-sorted search returns the error of DocValues it cannot read,
/// rather than reading them as a field without DocValues and taking the
/// values from the stored documents: whether `.dv` fails to load, or, once it
/// has loaded, the sort field's column fails to be read.
#[test]
fn a_field_sort_returns_the_error_of_doc_values() {
    let mut wrong = Vec::new();
    for (layout, segments) in layouts() {
        for column_only in [false, true] {
            let fixture = Failing::new(".dv", true, segments.clone());
            fixture.warm();
            if column_only {
                // Loads each segment's `.dv` and its column of `m`.
                fixture.store.search(sorted_by("m")).unwrap();
            }
            let (result, injected) = fixture.armed(|| fixture.store.search(sorted_by("n")));
            if !injected || !is_injected(&result) {
                wrong.push(format!(
                    "{layout}, column only {column_only}: injected {injected}, {}",
                    outcome(&result)
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A facet collector returns the error of DocValues it cannot read, rather
/// than reading them as a field without DocValues and taking the value from
/// the stored document: whether `.dv` fails to load, or, once it has loaded,
/// the facet field's column fails to be read.
#[test]
fn a_facet_collector_returns_the_error_of_doc_values() {
    let mut wrong = Vec::new();
    for column_only in [false, true] {
        let fixture = Failing::new(".dv", true, vec![documents(0, 4)]);
        let reader = fixture.fresh_reader();
        if column_only {
            // Loads `.dv` and its column of `m`.
            FacetCollector::new(FacetConfig::default(), vec!["m".to_string()])
                .collect_doc(0, &reader)
                .unwrap();
        }
        let mut collector = FacetCollector::new(FacetConfig::default(), vec!["cat".to_string()]);
        let (result, injected) = fixture.armed(|| collector.collect_doc(0, &reader));
        if !injected || !is_injected(&result) {
            wrong.push(format!(
                "column only {column_only}: injected {injected}, {result:?}"
            ));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Two committed segments whose first one's `.dv` fails to open once armed,
/// with the field `only_first` in the first segment's documents only, and a
/// reader that opens them anew.
fn first_segment_failing_on_doc_values() -> (Failing, InvertedIndexReader) {
    let first = (0..2)
        .map(|i| {
            Document::builder()
                .add_text("body", "word")
                .add_integer("n", 100 - i)
                .add_integer("only_first", 1)
                .build()
        })
        .collect();
    let fixture = Failing::new("segment_000000.dv", true, vec![first, documents(2, 2)]);
    let reader = fixture.fresh_reader();
    let segments: Vec<(String, u64, u64)> = reader
        .segment_readers()
        .iter()
        .map(|segment| {
            let info = segment.read().unwrap().segment_info().clone();
            (info.segment_id, info.min_doc_id, info.max_doc_id)
        })
        .collect();
    assert_eq!(
        segments,
        [
            ("segment_000000".to_string(), 0, 1),
            ("segment_000001".to_string(), 2, 3)
        ]
    );
    (fixture, reader)
}

/// A document's DocValues are read only from the segments whose ids cover
/// the document: one in a segment whose `.dv` cannot be read fails with its
/// error, and one in another segment is read as before.
#[test]
fn a_doc_value_is_read_from_the_segments_that_cover_the_document() {
    let (fixture, reader) = first_segment_failing_on_doc_values();
    let mut wrong = Vec::new();
    let (first, injected) = fixture.armed(|| reader.get_doc_value("n", 0));
    if !injected || !is_injected(&first) {
        wrong.push(format!("document 0: injected {injected}, {first:?}"));
    }
    let (second, _) = fixture.armed(|| reader.get_doc_value("n", 2));
    if !matches!(second, Ok(Some(_))) {
        wrong.push(format!("document 2: {second:?}"));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Whether some segment has a field's DocValues column is `true` when a
/// segment that can be read has it, whichever segment cannot be read, and
/// otherwise the error of a segment that cannot be read, which may have it.
#[test]
fn has_doc_values_answers_what_the_readable_segments_tell() {
    let (fixture, reader) = first_segment_failing_on_doc_values();
    let mut wrong = Vec::new();
    let (both, injected) = fixture.armed(|| reader.has_doc_values("n"));
    if !injected || !matches!(both, Ok(true)) {
        wrong.push(format!("n: injected {injected}, {both:?}"));
    }
    let (only_first, injected) = fixture.armed(|| reader.has_doc_values("only_first"));
    if !injected || !is_injected(&only_first) {
        wrong.push(format!("only_first: injected {injected}, {only_first:?}"));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A field's lengths, for a scorer or for one document, return the error of
/// a `.norms` that cannot be read, rather than lengths that leave the segment
/// out. A scorer reads `field_stats` first, which reports it too; here the
/// lengths are asked first.
#[test]
fn field_lengths_return_the_error_of_norms() {
    let fixture = Failing::new(".norms", true, vec![documents(0, 2)]);
    let reader = fixture.fresh_reader();
    let mut wrong = Vec::new();
    let (lengths, injected) = fixture.armed(|| reader.field_lengths("body").map(|l| l.is_some()));
    if !injected || !is_injected(&lengths) {
        wrong.push(format!("field_lengths: injected {injected}, {lengths:?}"));
    }
    let (length, injected) = fixture.armed(|| reader.field_length(0, "body"));
    if !injected || !is_injected(&length) {
        wrong.push(format!("field_length: injected {injected}, {length:?}"));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A search that scores with a field's lengths returns the error of a
/// `.norms` that cannot be read (Issue #1905 already did, through
/// `field_stats`).
#[test]
fn a_scored_search_returns_the_error_of_norms() {
    let fixture = Failing::new(".norms", true, vec![documents(0, 2)]);
    let (result, injected) = fixture.armed(|| fixture.store.search(term_search()));
    assert!(injected && is_injected(&result), "{}", outcome(&result));
}

/// A `.dict` that fails to load makes the dictionaries not authoritative
/// only while it fails: the answer is not kept, so the fast paths that trust
/// the dictionaries come back once it loads.
#[test]
fn a_dictionary_that_failed_to_load_is_asked_again() {
    let fixture = Failing::new(".dict", true, vec![documents(0, 2)]);
    let reader = fixture.fresh_reader();
    let (failed, injected) = fixture.armed(|| reader.term_info_is_authoritative());
    assert!(
        injected && !failed,
        "injected {injected}, authoritative {failed}"
    );
    assert!(reader.term_info_is_authoritative());
}

/// A numeric range on a field that holds numbers as text, which has no BKD
/// tree, scans the stored documents; it returns the error of a `.docs` that
/// cannot be read (Issue #1905 already did, through the scan's list of
/// document ids).
#[test]
fn a_range_scan_returns_the_error_of_stored_documents() {
    let fixture = Failing::new(".docs", true, vec![documents(0, 4)]);
    fixture.warm();
    let query: Box<dyn Query> =
        Box::new(NumericRangeQuery::i64_range("num_text", Some(10), Some(12)));
    let (result, injected) = fixture.armed(|| {
        fixture
            .store
            .search(LexicalSearchRequest::new(query).load_documents(false))
    });
    assert!(injected && is_injected(&result), "{}", outcome(&result));
}
