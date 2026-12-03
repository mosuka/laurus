//! Issue #1868: turning `indexed` off on an Integer, Float, DateTime or Geo
//! field rebuilds the field, so that no segment keeps the field's BKD tree
//! while the segments written afterwards have none.
//!
//! A range or geo query on these fields scans the stored documents of a
//! segment without the tree. Applied as metadata only, the change left the
//! segments written before it with the tree and those written after it
//! without one, and a search with a filter, which matches the filter on the
//! whole index, missed the documents of the second group.

use std::sync::Arc;

use chrono::{TimeZone, Utc};
use laurus::lexical::{
    DateTimeRangeQuery, GeoBoundingBoxQuery, NumericRangeQuery, Query, TermQuery,
};
use laurus::storage::memory::MemoryStorage;
use laurus::{
    DateTimeOption, Document, Engine, FieldChangeKind, FieldOption, FloatOption, GeoOption,
    IntegerOption, LaurusError, LexicalSearchQuery, Schema, SearchRequestBuilder, TextOption,
    UpdateFieldOptions,
};

const REINDEX: UpdateFieldOptions = UpdateFieldOptions {
    reindex: true,
    dry_run: false,
};

const DRY_RUN: UpdateFieldOptions = UpdateFieldOptions {
    reindex: false,
    dry_run: true,
};

/// The field kinds whose queries scan a segment without the field's tree.
#[derive(Debug, Clone, Copy)]
enum Kind {
    Integer,
    Float,
    DateTime,
    Geo,
}

const KINDS: [Kind; 4] = [Kind::Integer, Kind::Float, Kind::DateTime, Kind::Geo];

impl Kind {
    /// The option of the field `v`, stored as `stored` says.
    fn option(self, indexed: bool, stored: bool) -> FieldOption {
        match self {
            Kind::Integer => {
                FieldOption::Integer(IntegerOption::default().indexed(indexed).stored(stored))
            }
            Kind::Float => {
                FieldOption::Float(FloatOption::default().indexed(indexed).stored(stored))
            }
            Kind::DateTime => {
                FieldOption::DateTime(DateTimeOption::default().indexed(indexed).stored(stored))
            }
            Kind::Geo => FieldOption::Geo(GeoOption::default().indexed(indexed).stored(stored)),
        }
    }

    /// Document `i`: its value of `v`, which [`Self::query`] finds, and
    /// `body` "common".
    fn doc(self, i: u32) -> Document {
        let builder = Document::builder().add_text("body", "common");
        match self {
            Kind::Integer => builder.add_integer("v", i64::from(i) * 100),
            Kind::Float => builder.add_float("v", f64::from(i) * 1.5),
            Kind::DateTime => builder.add_datetime(
                "v",
                Utc.with_ymd_and_hms(2000 + i as i32, 1, 1, 0, 0, 0)
                    .unwrap(),
            ),
            Kind::Geo => builder.add_geo("v", 10.0 + f64::from(i) * 0.1, 20.0 + f64::from(i) * 0.1),
        }
        .build()
    }

    /// A range or box over the value of every document.
    fn query(self) -> Box<dyn Query> {
        match self {
            Kind::Integer => Box::new(NumericRangeQuery::i64_range("v", Some(0), Some(10_000))),
            Kind::Float => Box::new(NumericRangeQuery::f64_range("v", Some(0.0), Some(100.0))),
            Kind::DateTime => Box::new(DateTimeRangeQuery::new(
                "v",
                Some(Utc.with_ymd_and_hms(1990, 1, 1, 0, 0, 0).unwrap()),
                Some(Utc.with_ymd_and_hms(2030, 1, 1, 0, 0, 0).unwrap()),
                true,
                true,
            )),
            Kind::Geo => Box::new(
                GeoBoundingBoxQuery::within_bounding_box("v", 0.0, 0.0, 50.0, 50.0).unwrap(),
            ),
        }
    }
}

/// An engine with `v` of `kind`, indexed, stored as `stored` says, and the
/// text field `body`.
async fn engine(kind: Kind, stored: bool) -> Engine {
    let schema = Schema::builder()
        .add_field("v", kind.option(true, stored))
        .add_text_field("body", TextOption::default())
        .build();
    Engine::new(Arc::new(MemoryStorage::new(Default::default())), schema)
        .await
        .unwrap()
}

/// Put documents `ids` and commit them.
async fn put(engine: &Engine, kind: Kind, ids: std::ops::RangeInclusive<u32>) {
    for i in ids {
        engine
            .put_document(&format!("d{i}"), kind.doc(i))
            .await
            .unwrap();
    }
    engine.commit().await.unwrap();
}

/// The ids `request` finds, sorted.
async fn ids(engine: &Engine, request: SearchRequestBuilder) -> Vec<String> {
    let mut ids: Vec<String> = engine
        .search(request.limit(100).build())
        .await
        .unwrap()
        .results
        .into_iter()
        .map(|result| result.id)
        .collect();
    ids.sort();
    ids
}

/// `d1` .. `d8`, sorted as [`ids`] sorts.
fn all_eight() -> Vec<String> {
    let mut ids: Vec<String> = (1..=8).map(|i| format!("d{i}")).collect();
    ids.sort();
    ids
}

/// Without `reindex`, the change is refused and changes nothing; a dry run
/// reports it as `Reindex`. On a field that is not stored too, since
/// dropping the tree needs no stored value.
#[tokio::test]
async fn turning_indexed_off_needs_reindex() {
    for kind in KINDS {
        for stored in [true, false] {
            let engine = engine(kind, stored).await;
            put(&engine, kind, 1..=4).await;
            let before = engine.schema();

            let err = engine
                .update_field(
                    "v",
                    kind.option(false, stored),
                    UpdateFieldOptions::default(),
                )
                .await
                .unwrap_err();
            assert!(
                matches!(&err, LaurusError::InvalidArgument(m) if m.contains("classified as Reindex")),
                "{kind:?}, stored {stored}: {err}"
            );
            // `FieldOption` has no `PartialEq`: compare what it prints.
            assert_eq!(
                format!("{:?}", engine.schema().fields.get("v")),
                format!("{:?}", before.fields.get("v")),
                "{kind:?}, stored {stored}"
            );

            let outcome = engine
                .update_field("v", kind.option(false, stored), DRY_RUN)
                .await
                .unwrap();
            assert_eq!(
                outcome.classification,
                FieldChangeKind::Reindex,
                "{kind:?}, stored {stored}"
            );
        }
    }
}

/// After turning `indexed` off, a search finds the documents written before
/// the change and after it alike, with the range as the query and as a
/// filter.
#[tokio::test]
async fn documents_before_and_after_turning_indexed_off_are_found_alike() {
    for kind in KINDS {
        let engine = engine(kind, true).await;
        put(&engine, kind, 1..=4).await;
        let outcome = engine
            .update_field("v", kind.option(false, true), REINDEX)
            .await
            .unwrap();
        assert_eq!(outcome.classification, FieldChangeKind::Reindex, "{kind:?}");
        assert!(
            !outcome.schema.pending_reindex.contains("v"),
            "{kind:?}: the rebuild leaves the data as the schema describes it"
        );
        put(&engine, kind, 5..=8).await;

        let as_query = ids(
            &engine,
            SearchRequestBuilder::new().lexical_query(LexicalSearchQuery::Obj(kind.query())),
        )
        .await;
        assert_eq!(as_query, all_eight(), "{kind:?}: the range as the query");

        let as_filter = ids(
            &engine,
            SearchRequestBuilder::new()
                .lexical_query(LexicalSearchQuery::Obj(Box::new(TermQuery::new(
                    "body", "common",
                ))))
                .filter_query(kind.query()),
        )
        .await;
        assert_eq!(as_filter, all_eight(), "{kind:?}: the range as a filter");
    }
}

/// On a field that is not stored, nothing is left to find after the
/// change: the rebuild drops the tree of the documents written before it,
/// and those written after it have no value, so no search finds any.
#[tokio::test]
async fn turning_indexed_off_on_a_field_not_stored_leaves_nothing_to_find() {
    for kind in KINDS {
        let engine = engine(kind, false).await;
        put(&engine, kind, 1..=4).await;
        let outcome = engine
            .update_field("v", kind.option(false, false), REINDEX)
            .await
            .unwrap();
        assert_eq!(outcome.classification, FieldChangeKind::Reindex, "{kind:?}");
        assert!(!outcome.schema.pending_reindex.contains("v"), "{kind:?}");
        put(&engine, kind, 5..=8).await;

        let found = ids(
            &engine,
            SearchRequestBuilder::new().lexical_query(LexicalSearchQuery::Obj(kind.query())),
        )
        .await;
        assert!(found.is_empty(), "{kind:?}: {found:?}");
    }
}
