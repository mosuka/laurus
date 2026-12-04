//! Issue #1868: through `LexicalStore`, without `Engine`, a change of
//! `indexed` on an Integer, Float, DateTime or Geo field cannot leave some
//! segments with the field's BKD tree and the others without it.
//!
//! These fields' queries scan the stored documents of a segment without the
//! tree. `update_field_option` applied such a change to the segments written
//! afterwards only, and `rebuild_field` re-derived the field's points
//! whenever it was given an analyzer, whatever the option's `indexed`. Either
//! left segments with the tree and segments without: the searches that read
//! the whole index (a `count` with a threshold, a cached filter) then missed
//! the documents of the second group, and a merge kept only the trees'
//! points, so that every search missed them.

use std::sync::Arc;

use laurus::analysis::analyzer::standard::StandardAnalyzer;
use laurus::lexical::core::field::{
    DateTimeOption, FieldOption, FloatOption, Geo3dOption, GeoOption, IntegerOption, TextOption,
};
use laurus::lexical::query::{BooleanQueryBuilder, NumericRangeQuery, Query, TermQuery};
use laurus::lexical::{LexicalIndexConfig, LexicalSearchRequest, LexicalStore};
use laurus::storage::Storage;
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use laurus::{DataValue, Document, GeoPoint, LaurusError};

/// A store with `v` as `option` and the text field `body`, its segments'
/// parts written as files of their own, so that the listing shows which
/// segments hold a tree for `v`.
fn store(option: FieldOption, filter_cache: usize) -> (LexicalStore, Arc<dyn Storage>) {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    let mut config = LexicalIndexConfig::builder()
        .add_field("v", option)
        .add_field("body", FieldOption::Text(TextOption::default()))
        .query_filter_cache_capacity(filter_cache)
        .build();
    let LexicalIndexConfig::Inverted(inverted) = &mut config;
    inverted.use_compound = false;
    (LexicalStore::new(storage.clone(), config).unwrap(), storage)
}

/// The segments with a tree for `v`.
fn trees(storage: &Arc<dyn Storage>) -> Vec<String> {
    let mut files: Vec<String> = storage
        .list_files()
        .unwrap()
        .into_iter()
        .filter(|name| name.ends_with(".v.bkd"))
        .collect();
    files.sort();
    files
}

fn integer(indexed: bool) -> FieldOption {
    FieldOption::Integer(IntegerOption::default().indexed(indexed))
}

/// The four options whose queries scan a segment without a tree.
fn scanned(indexed: bool) -> [FieldOption; 4] {
    [
        integer(indexed),
        FieldOption::Float(FloatOption::default().indexed(indexed)),
        FieldOption::DateTime(DateTimeOption::default().indexed(indexed)),
        FieldOption::Geo(GeoOption::default().indexed(indexed)),
    ]
}

/// A value of `option`'s type, for the options of [`scanned`].
fn value_of(option: &FieldOption) -> DataValue {
    match option {
        FieldOption::Integer(_) => DataValue::Int64(100),
        FieldOption::Float(_) => DataValue::Float64(100.0),
        FieldOption::DateTime(_) => {
            DataValue::DateTime(chrono::DateTime::from_timestamp(100, 0).unwrap())
        }
        FieldOption::Geo(_) => DataValue::Geo(GeoPoint {
            lat: 10.0,
            lon: 20.0,
        }),
        other => panic!("no value for {other:?}"),
    }
}

/// Document `i`, with `v` holding `i * 100` and `body` "common".
fn doc(i: u64) -> Document {
    Document::builder()
        .add_field("v", DataValue::Int64(i as i64 * 100))
        .add_text("body", "common")
        .build()
}

fn put(store: &LexicalStore, ids: std::ops::RangeInclusive<u64>) {
    for i in ids {
        store.upsert_document(i, doc(i)).unwrap();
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

/// How many of the 8 documents each path finds, by the path's name.
fn found_by_path(store: &LexicalStore) -> Vec<(&'static str, usize)> {
    vec![
        ("top-k", hits(store, LexicalSearchRequest::new(range()))),
        (
            "sorted by v",
            hits(
                store,
                LexicalSearchRequest::new(range()).sort_by_field_asc("v"),
            ),
        ),
        (
            "count",
            store.count(LexicalSearchRequest::new(range())).unwrap() as usize,
        ),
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

/// `update_field_option` refuses to change `indexed` on the four options,
/// in either direction, and the option stays: the next segment holds a tree
/// exactly when the field was indexed. Text and Geo3d change as before.
#[test]
fn update_field_option_refuses_a_change_of_indexed_on_a_scanned_field() {
    for from in [true, false] {
        for (old, new) in scanned(from).into_iter().zip(scanned(!from)) {
            let (store, storage) = store(old.clone(), 1024);
            let err = store.update_field_option("v", new).unwrap_err();
            assert!(
                matches!(&err, LaurusError::InvalidArgument(m) if m.contains("rebuild_field")),
                "{old:?}: {err}"
            );
            // A value of the field's type, which the store takes since it
            // converts what it is given (Issue #1874): the segment holds a
            // tree exactly when the field is still indexed.
            let doc = Document::builder()
                .add_field("v", value_of(&old))
                .add_text("body", "common")
                .build();
            store.upsert_document(1, doc).unwrap();
            store.commit().unwrap();
            assert_eq!(!trees(&storage).is_empty(), from, "{old:?}");
        }
    }

    for (old, new) in [
        (
            FieldOption::Text(TextOption::default()),
            FieldOption::Text(TextOption::default().indexed(false)),
        ),
        (
            FieldOption::Geo3d(Geo3dOption::default()),
            FieldOption::Geo3d(Geo3dOption::default().indexed(false)),
        ),
    ] {
        let (store, _) = store(old.clone(), 1024);
        store
            .update_field_option("v", new)
            .unwrap_or_else(|e| panic!("{old:?}: {e}"));
    }
}

/// `rebuild_field` to `indexed: false`, even with an analyzer, leaves no
/// segment with a tree, and every path finds the documents written before
/// and after it, before and after a merge, with the filter cache on and off.
#[test]
fn rebuild_field_to_not_indexed_leaves_no_tree_and_every_path_finds_every_document() {
    for filter_cache in [1024, 0] {
        let (store, storage) = store(integer(true), filter_cache);
        put(&store, 1..=4);
        assert_eq!(trees(&storage).len(), 1, "the first segment has a tree");

        store
            .rebuild_field(
                "v",
                integer(false),
                Some(Arc::new(StandardAnalyzer::default())),
            )
            .unwrap();
        put(&store, 5..=8);
        assert_eq!(
            trees(&storage),
            Vec::<String>::new(),
            "cache {filter_cache}"
        );
        for (path, found) in found_by_path(&store) {
            assert_eq!(found, 8, "cache {filter_cache}, {path}");
        }

        store.optimize().unwrap();
        assert_eq!(
            trees(&storage),
            Vec::<String>::new(),
            "cache {filter_cache}, merged"
        );
        for (path, found) in found_by_path(&store) {
            assert_eq!(found, 8, "cache {filter_cache}, merged, {path}");
        }
    }
}
