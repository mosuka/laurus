//! Issue #1872: through `LexicalStore`, `rebuild_field` keeps the data of a
//! document without a stored value when the new option indexes the field as
//! the old one did, and returns the number of documents whose data it
//! discards otherwise.
//!
//! The documents written while a field is not stored have no stored value
//! of it, also after `stored` is turned on. A rebuild re-derived the field
//! from stored values only, so it dropped their terms and points.

use std::sync::Arc;

use laurus::analysis::analyzer::standard::StandardAnalyzer;
use laurus::lexical::core::field::{FieldOption, IntegerOption, TextOption};
use laurus::lexical::query::{BooleanQueryBuilder, NumericRangeQuery, Query, TermQuery};
use laurus::lexical::{LexicalIndexConfig, LexicalSearchRequest, LexicalStore};
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use laurus::{DataValue, Document};

/// A store with `v` as `option` and the text field `body`.
fn store(option: FieldOption, filter_cache: usize) -> LexicalStore {
    let config = LexicalIndexConfig::builder()
        .add_field("v", option)
        .add_field("body", FieldOption::Text(TextOption::default()))
        .query_filter_cache_capacity(filter_cache)
        .build();
    LexicalStore::new(
        Arc::new(MemoryStorage::new(MemoryStorageConfig::default())),
        config,
    )
    .unwrap()
}

/// Upsert `ids` with `v` as `value(i)` and `body` "common", and commit.
fn put(store: &LexicalStore, ids: std::ops::RangeInclusive<u64>, value: impl Fn(u64) -> DataValue) {
    for i in ids {
        let doc = Document::builder()
            .add_field("v", value(i))
            .add_text("body", "common")
            .build();
        store.upsert_document(i, doc).unwrap();
    }
    store.commit().unwrap();
}

fn range() -> Box<dyn Query> {
    Box::new(NumericRangeQuery::i64_range("v", Some(0), Some(10_000)))
}

fn filtered() -> Box<dyn Query> {
    Box::new(
        BooleanQueryBuilder::new()
            .must(Box::new(TermQuery::new("body", "common")))
            .filter(range())
            .build(),
    )
}

fn hits(store: &LexicalStore, request: LexicalSearchRequest) -> usize {
    store.search(request.limit(100)).unwrap().hits.len()
}

/// How many documents each path finds with the range over `v`, by the
/// path's name.
fn found_by_path(store: &LexicalStore) -> Vec<(&'static str, usize)> {
    vec![
        ("top-k", hits(store, LexicalSearchRequest::new(range()))),
        (
            "count with min_score",
            store
                .count(LexicalSearchRequest::new(range()).min_score(1e-6))
                .unwrap() as usize,
        ),
        ("filter", hits(store, LexicalSearchRequest::new(filtered()))),
        (
            "count with a filter",
            store.count(LexicalSearchRequest::new(filtered())).unwrap() as usize,
        ),
    ]
}

fn analyzer() -> Option<Arc<dyn laurus::analysis::analyzer::analyzer::Analyzer>> {
    Some(Arc::new(StandardAnalyzer::default()))
}

/// Turning `doc_values` on keeps the points of the documents written while
/// `v` was not stored: the rebuild discards none, and every path finds all
/// eight documents, before and after a merge, with the filter cache on and
/// off.
#[test]
fn a_rebuild_that_indexes_the_field_alike_keeps_the_documents_without_a_stored_value() {
    let integer = |stored: bool, doc_values: bool| {
        FieldOption::Integer(
            IntegerOption::default()
                .stored(stored)
                .doc_values(doc_values),
        )
    };
    let value = |i: u64| DataValue::Int64(i as i64 * 100);
    for filter_cache in [1024, 0] {
        let store = store(integer(false, false), filter_cache);
        put(&store, 1..=4, value);
        store
            .update_field_option("v", integer(true, false))
            .unwrap();
        put(&store, 5..=8, value);

        let discarded = store
            .rebuild_field("v", integer(true, true), analyzer())
            .unwrap();
        assert_eq!(discarded, 0, "cache {filter_cache}");
        for (path, found) in found_by_path(&store) {
            assert_eq!(found, 8, "cache {filter_cache}, {path}");
        }

        store.optimize().unwrap();
        for (path, found) in found_by_path(&store) {
            assert_eq!(found, 8, "cache {filter_cache}, merged, {path}");
        }
    }
}

/// Turning `multi_valued` off cannot keep the points of a document without
/// a stored value: the rebuild discards them, returns how many documents it
/// discarded, and only the others are found.
#[test]
fn a_rebuild_that_indexes_the_field_differently_counts_the_documents_it_discards() {
    let multi = |stored: bool| {
        FieldOption::Integer(IntegerOption {
            multi_valued: true,
            stored,
            ..Default::default()
        })
    };
    let value = |i: u64| DataValue::Int64Array(vec![i as i64 * 100]);
    let store = store(multi(false), 1024);
    put(&store, 1..=4, value);
    store.update_field_option("v", multi(true)).unwrap();
    put(&store, 5..=8, value);

    let discarded = store
        .rebuild_field(
            "v",
            FieldOption::Integer(IntegerOption::default()),
            analyzer(),
        )
        .unwrap();
    assert_eq!(discarded, 4);
    for (path, found) in found_by_path(&store) {
        assert_eq!(found, 4, "{path}");
    }
}

/// A document without a stored value whose postings have no positions is
/// not kept for a field whose positions the rebuild stores: the writer
/// would give it made-up positions. Here `term_vectors` was turned on
/// without a rebuild, which `Engine::update_field` does not allow, and
/// turning `doc_values` on then discards the documents, and counts them.
#[test]
fn a_rebuild_keeps_no_postings_without_positions_for_a_field_that_stores_them() {
    let text = |stored: bool, term_vectors: bool, doc_values: bool| {
        FieldOption::Text(
            TextOption::default()
                .stored(stored)
                .term_vectors(term_vectors)
                .doc_values(doc_values),
        )
    };
    let store = store(text(false, false, false), 1024);
    put(&store, 1..=4, |_| DataValue::Text("alpha beta".into()));
    store
        .update_field_option("v", text(true, true, false))
        .unwrap();

    let discarded = store
        .rebuild_field("v", text(true, true, true), analyzer())
        .unwrap();
    assert_eq!(discarded, 4);
    let found = hits(
        &store,
        LexicalSearchRequest::new(Box::new(TermQuery::new("v", "alpha"))),
    );
    assert_eq!(found, 0);
}
