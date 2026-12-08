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
//!
//! A change of `indexed` on a Geo3d field is refused too (Issue #1951): its
//! queries check documents from DocValues beside the tree, and a merge of
//! segments with and without the tree would write a column holding values
//! whose points no tree holds.

use std::sync::Arc;

use laurus::analysis::analyzer::standard::StandardAnalyzer;
use laurus::lexical::core::field::{
    DateTimeOption, FieldOption, FloatOption, Geo3dOption, GeoOption, IntegerOption, TextOption,
};
use laurus::lexical::query::geo3d::Geo3dDistanceQuery;
use laurus::lexical::query::{BooleanQueryBuilder, NumericRangeQuery, Query, TermQuery};
use laurus::lexical::{LexicalIndexConfig, LexicalSearchRequest, LexicalStore};
use laurus::storage::Storage;
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use laurus::{DataValue, Document, GeoEcefPoint, GeoPoint, LaurusError};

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

/// A Geo3d field, whose queries check documents from DocValues beside the
/// tree (Issue #1951), so that a change of its `indexed` is refused too.
fn geo3d(indexed: bool) -> FieldOption {
    FieldOption::Geo3d(Geo3dOption::default().indexed(indexed))
}

/// A value of `option`'s type, for the options of [`scanned`] and
/// [`geo3d`].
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
        FieldOption::Geo3d(_) => DataValue::GeoEcef(GeoEcefPoint::new(1.0, 2.0, 3.0)),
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

/// `update_field_option` refuses to change `indexed` on the four options
/// and on Geo3d (Issue #1951), in either direction, and the option stays:
/// the next segment holds a tree exactly when the field was indexed. Text
/// changes as before.
#[test]
fn update_field_option_refuses_a_change_of_indexed_on_a_scanned_field() {
    for from in [true, false] {
        let olds = scanned(from).into_iter().chain([geo3d(from)]);
        let news = scanned(!from).into_iter().chain([geo3d(!from)]);
        for (old, new) in olds.zip(news) {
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

    let (store, _) = store(FieldOption::Text(TextOption::default()), 1024);
    store
        .update_field_option("v", FieldOption::Text(TextOption::default().indexed(false)))
        .unwrap_or_else(|e| panic!("Text: {e}"));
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

/// Issue #1951: `rebuild_field` of a Geo3d field to `indexed: false` leaves
/// no segment with a tree, before and after a merge with the segments
/// written afterwards, so that no merged segment keeps a tree beside a
/// column of values whose points the tree does not hold. Its queries, which
/// match only through a tree, then match nothing, alone or after a term.
#[test]
fn rebuild_field_of_geo3d_to_not_indexed_leaves_no_tree() {
    let put_points = |store: &LexicalStore, ids: std::ops::RangeInclusive<u64>| {
        for i in ids {
            let doc = Document::builder()
                .add_field(
                    "v",
                    DataValue::GeoEcef(GeoEcefPoint::new(i as f64, 0.0, 0.0)),
                )
                .add_text("body", "common")
                .build();
            store.upsert_document(i, doc).unwrap();
        }
        store.commit().unwrap();
    };
    let (store, storage) = store(geo3d(true), 1024);
    put_points(&store, 1..=4);
    assert_eq!(trees(&storage).len(), 1, "the first segment has a tree");

    store.rebuild_field("v", geo3d(false), None).unwrap();
    put_points(&store, 5..=8);
    assert_eq!(trees(&storage), Vec::<String>::new());
    store.optimize().unwrap();
    assert_eq!(trees(&storage), Vec::<String>::new(), "merged");

    let sphere = || -> Box<dyn Query> {
        Box::new(Geo3dDistanceQuery::new(
            "v",
            GeoEcefPoint::new(4.0, 0.0, 0.0),
            100.0,
        ))
    };
    let after_a_term = BooleanQueryBuilder::new()
        .must(Box::new(TermQuery::new("body", "common")))
        .must(sphere())
        .build();
    let queries: [(&str, Box<dyn Query>); 2] = [
        ("alone", sphere()),
        ("after a term", Box::new(after_a_term)),
    ];
    for (name, query) in queries {
        let found = store.count(LexicalSearchRequest::new(query)).unwrap();
        assert_eq!(found, 0, "{name}");
    }
}
