//! Issue #1874: a field a `LexicalStore`'s schema declares finds the same
//! documents whatever the search path, how the documents fall into segments,
//! and merges.
//!
//! The writer indexed a value by its own type, so the text of a number in an
//! Integer field gave terms and no BKD point, and a segment without the
//! field's tree read the text as a number when it scanned its stored values.
//! A range then found the texts in some segments and paths and not in
//! others, and lost them on a merge. Now the writer converts a declared
//! field's value to its type, by the rules `Engine` converts with, and
//! refuses one it cannot convert.

use std::sync::Arc;

use laurus::lexical::core::field::{FieldOption, IntegerOption, TextOption};
use laurus::lexical::query::{BooleanQueryBuilder, NumericRangeQuery, Query, TermQuery};
use laurus::lexical::{LexicalIndexConfig, LexicalSearchRequest, LexicalStore};
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use laurus::{DataValue, Document, TrackTotalHits};

/// A store with `v` as an Integer and `body` as a text.
fn store(filter_cache: usize) -> LexicalStore {
    let config = LexicalIndexConfig::builder()
        .max_filter_cache_memory(filter_cache)
        .add_field("v", FieldOption::Integer(IntegerOption::default()))
        .add_field("body", FieldOption::Text(TextOption::default()))
        .build();
    LexicalStore::new(
        Arc::new(MemoryStorage::new(MemoryStorageConfig::default())),
        config,
    )
    .unwrap()
}

fn doc(v: DataValue) -> Document {
    Document::builder()
        .add_field("v", v)
        .add_text("body", "word")
        .build()
}

/// A range over the values of all 8 documents.
fn range() -> Box<dyn Query> {
    Box::new(NumericRangeQuery::i64_range("v", Some(0), Some(1_000)))
}

/// Documents 1-4 hold the numbers 100-400, 5-8 the texts "500"-"800". With
/// `split`, each half is a segment of its own; otherwise one segment holds
/// both.
fn fill(store: &LexicalStore, split: bool) {
    for i in 1..=4u64 {
        store
            .upsert_document(i, doc(DataValue::Int64(i as i64 * 100)))
            .unwrap();
    }
    if split {
        store.commit().unwrap();
    }
    for i in 5..=8u64 {
        store
            .upsert_document(i, doc(DataValue::Text(format!("{}", i * 100))))
            .unwrap();
    }
    store.commit().unwrap();
}

/// How many documents the range finds through each path: per segment (the
/// top k, an exact total, a count, a `Filter` clause) and over the whole
/// reader (a count with `min_score`, and a cached `Filter` clause).
fn found(store: &LexicalStore) -> Vec<(&'static str, u64)> {
    let search = |query: Box<dyn Query>| {
        store
            .search(LexicalSearchRequest::new(query).limit(100))
            .unwrap()
            .hits
            .len() as u64
    };
    let exact = store
        .search(
            LexicalSearchRequest::new(range())
                .limit(1)
                .track_total_hits(TrackTotalHits::Exact),
        )
        .unwrap()
        .total_hits
        .map_or(0, |total| total.value);
    vec![
        ("top k", search(range())),
        ("exact total", exact),
        (
            "count",
            store.count(LexicalSearchRequest::new(range())).unwrap(),
        ),
        (
            "count with min_score",
            store
                .count(LexicalSearchRequest::new(range()).min_score(0.5))
                .unwrap(),
        ),
        (
            "Filter clause",
            search(Box::new(
                BooleanQueryBuilder::new()
                    .filter(range())
                    .must(Box::new(TermQuery::new("body", "word")))
                    .build(),
            )),
        ),
    ]
}

/// The texts become numbers: every path finds all 8, in either layout, with
/// and without the filter cache, before and after a merge.
#[test]
fn a_range_finds_the_same_documents_on_every_path_before_and_after_a_merge() {
    let mut wrong = Vec::new();
    let mut checked = 0;
    for split in [true, false] {
        for filter_cache in [0, 1 << 20] {
            let store = store(filter_cache);
            fill(&store, split);
            let before = found(&store);
            store.optimize().unwrap();
            let after = found(&store);
            for (when, paths) in [("before the merge", before), ("after the merge", after)] {
                for (path, n) in paths {
                    checked += 1;
                    if n != 8 {
                        wrong.push(format!(
                            "split {split}, filter cache {filter_cache}, {path} {when}: {n} of 8"
                        ));
                    }
                }
            }
        }
    }
    assert_eq!(checked, 2 * 2 * 2 * 5);
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The documents a search for `body:word` finds, with their stored `v`.
fn stored_values(store: &LexicalStore) -> Vec<(u64, Option<DataValue>)> {
    let mut hits: Vec<(u64, Option<DataValue>)> = store
        .search(
            LexicalSearchRequest::new(Box::new(TermQuery::new("body", "word")))
                .limit(100)
                .load_documents(true),
        )
        .unwrap()
        .hits
        .into_iter()
        .map(|hit| {
            let v = hit.document.and_then(|doc| doc.get_field("v").cloned());
            (hit.doc_id, v)
        })
        .collect();
    hits.sort_by_key(|(id, _)| *id);
    hits
}

/// The text of a number is stored as the number it is
/// indexed as.
#[test]
fn the_text_of_a_number_is_stored_as_a_number() {
    let store = store(0);
    store
        .upsert_document(1, doc(DataValue::Text("500".to_string())))
        .unwrap();
    store.commit().unwrap();
    assert_eq!(
        stored_values(&store),
        vec![(1, Some(DataValue::Int64(500)))]
    );
}

/// A value the field's type cannot take is refused with an
/// error naming the field, and the document is not indexed.
#[test]
fn a_value_the_field_cannot_take_is_refused() {
    let store = store(0);
    store
        .upsert_document(1, doc(DataValue::Int64(100)))
        .unwrap();
    let err = store
        .upsert_document(2, doc(DataValue::Text("abc".to_string())))
        .unwrap_err();
    assert!(err.to_string().contains("'v'"), "{err}");
    store.commit().unwrap();
    assert_eq!(
        stored_values(&store),
        vec![(1, Some(DataValue::Int64(100)))],
        "only document 1 is indexed"
    );
}
