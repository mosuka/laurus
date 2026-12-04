//! Issue #1872: a lexical rebuild keeps the data of a document without a
//! stored value when the new option indexes the field as the old one did,
//! and is reported as `Destructive` when it discards that data.
//!
//! Turning `stored` on is metadata only, so the documents written before
//! have no stored value of the field. A rebuild re-derived the field from
//! stored values only, so it dropped their terms and points without a word,
//! as a `Reindex` that recorded nothing in `pending_reindex`.

use std::sync::Arc;

use chrono::{TimeZone, Utc};
use laurus::lexical::{
    DateTimeRangeQuery, Geo3dBoundingBoxQuery, GeoBoundingBoxQuery, NumericRangeQuery, Query,
    TermQuery,
};
use laurus::storage::memory::MemoryStorage;
use laurus::{
    BooleanOption, DateTimeOption, Document, Engine, FieldChangeKind, FieldOption, FloatOption,
    Geo3dOption, GeoEcefPoint, GeoOption, IntegerOption, LaurusError, LexicalSearchQuery, Schema,
    SearchRequestBuilder, TextOption, UpdateFieldOptions,
};

const REINDEX: UpdateFieldOptions = UpdateFieldOptions {
    reindex: true,
    dry_run: false,
};

const DRY_RUN: UpdateFieldOptions = UpdateFieldOptions {
    reindex: false,
    dry_run: true,
};

/// The field kinds a change of `doc_values` rebuilds.
#[derive(Debug, Clone, Copy)]
enum Kind {
    Integer,
    Float,
    DateTime,
    Geo,
    Geo3d,
    Boolean,
    Text,
}

const KINDS: [Kind; 7] = [
    Kind::Integer,
    Kind::Float,
    Kind::DateTime,
    Kind::Geo,
    Kind::Geo3d,
    Kind::Boolean,
    Kind::Text,
];

impl Kind {
    /// The option of `v`, stored and with doc values as the flags say.
    fn option(self, stored: bool, doc_values: bool) -> FieldOption {
        match self {
            Kind::Integer => FieldOption::Integer(
                IntegerOption::default()
                    .stored(stored)
                    .doc_values(doc_values),
            ),
            Kind::Float => {
                FieldOption::Float(FloatOption::default().stored(stored).doc_values(doc_values))
            }
            Kind::DateTime => FieldOption::DateTime(
                DateTimeOption::default()
                    .stored(stored)
                    .doc_values(doc_values),
            ),
            Kind::Geo => {
                FieldOption::Geo(GeoOption::default().stored(stored).doc_values(doc_values))
            }
            Kind::Geo3d => {
                FieldOption::Geo3d(Geo3dOption::default().stored(stored).doc_values(doc_values))
            }
            Kind::Boolean => FieldOption::Boolean(
                BooleanOption::default()
                    .stored(stored)
                    .doc_values(doc_values),
            ),
            Kind::Text => {
                FieldOption::Text(TextOption::default().stored(stored).doc_values(doc_values))
            }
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
            Kind::Geo3d => {
                let c = f64::from(i) * 10.0;
                builder.add_geo_ecef("v", c, c, c)
            }
            Kind::Boolean => builder.add_boolean("v", true),
            Kind::Text => builder.add_text("v", "alpha beta"),
        }
        .build()
    }

    /// A query that finds the value of every document.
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
            Kind::Geo3d => Box::new(
                Geo3dBoundingBoxQuery::new(
                    "v",
                    GeoEcefPoint::new(0.0, 0.0, 0.0),
                    GeoEcefPoint::new(1000.0, 1000.0, 1000.0),
                )
                .unwrap(),
            ),
            Kind::Boolean => Box::new(TermQuery::new("v", "true")),
            Kind::Text => Box::new(TermQuery::new("v", "alpha")),
        }
    }
}

/// An engine with `v` as `option` and the text field `body`.
async fn engine(option: FieldOption) -> Engine {
    let schema = Schema::builder()
        .add_field("v", option)
        .add_text_field("body", TextOption::default())
        .build();
    Engine::new(Arc::new(MemoryStorage::new(Default::default())), schema)
        .await
        .unwrap()
}

/// Put `docs` as `d<i>` and commit them.
async fn put(engine: &Engine, docs: impl IntoIterator<Item = (u32, Document)>) {
    for (i, doc) in docs {
        engine.put_document(&format!("d{i}"), doc).await.unwrap();
    }
    engine.commit().await.unwrap();
}

/// An engine with `v` as `unstored`, `d1`–`d4` written, `v` changed to
/// `stored` (metadata only), and `d5`–`d8` written: the first four have
/// no stored value of `v`.
async fn written_before_and_after_stored(
    unstored: FieldOption,
    stored: FieldOption,
    doc: impl Fn(u32) -> Document,
) -> Engine {
    let engine = engine(unstored).await;
    put(&engine, (1..=4).map(|i| (i, doc(i)))).await;
    let outcome = engine.update_field("v", stored, REINDEX).await.unwrap();
    assert_eq!(outcome.classification, FieldChangeKind::MetadataOnly);
    put(&engine, (5..=8).map(|i| (i, doc(i)))).await;
    engine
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

/// The ids `query` finds as the query, sorted.
async fn found(engine: &Engine, query: Box<dyn Query>) -> Vec<String> {
    ids(
        engine,
        SearchRequestBuilder::new().lexical_query(LexicalSearchQuery::Obj(query)),
    )
    .await
}

/// The ids `query` finds as a filter of `body:common`, sorted.
async fn filtered(engine: &Engine, query: Box<dyn Query>) -> Vec<String> {
    ids(
        engine,
        SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::Obj(Box::new(TermQuery::new(
                "body", "common",
            ))))
            .filter_query(query),
    )
    .await
}

/// `d<i>` for each of `range`, sorted as [`ids`] sorts.
fn named(range: std::ops::RangeInclusive<u32>) -> Vec<String> {
    let mut ids: Vec<String> = range.map(|i| format!("d{i}")).collect();
    ids.sort();
    ids
}

/// The classification of a dry run of changing `v` to `new`, and of
/// applying it, and whether the schema then records `v` in
/// `pending_reindex`.
async fn classify_and_apply(
    engine: &Engine,
    new: FieldOption,
) -> (FieldChangeKind, FieldChangeKind, bool) {
    let dry = engine
        .update_field("v", new.clone(), DRY_RUN)
        .await
        .unwrap()
        .classification;
    let outcome = engine.update_field("v", new, REINDEX).await.unwrap();
    (
        dry,
        outcome.classification,
        outcome.schema.pending_reindex.contains("v"),
    )
}

/// Turning `doc_values` on keeps the terms and points of the documents
/// written while `v` was not stored, of every kind: the change stays a
/// `Reindex`, records nothing, and every document is found as before,
/// through the query and through a filter.
#[tokio::test]
async fn a_change_that_keeps_the_data_keeps_the_documents_without_a_stored_value() {
    let mut wrong = Vec::new();
    for kind in KINDS {
        let engine = written_before_and_after_stored(
            kind.option(false, false),
            kind.option(true, false),
            |i| kind.doc(i),
        )
        .await;
        let (dry, applied, pending) = classify_and_apply(&engine, kind.option(true, true)).await;
        if (dry, applied, pending) != (FieldChangeKind::Reindex, FieldChangeKind::Reindex, false) {
            wrong.push(format!(
                "{kind:?}: dry {dry:?}, applied {applied:?}, pending {pending}"
            ));
        }
        let as_query = found(&engine, kind.query()).await;
        if as_query != named(1..=8) {
            wrong.push(format!("{kind:?}: the query finds {as_query:?}"));
        }
        let as_filter = filtered(&engine, kind.query()).await;
        if as_filter != named(1..=8) {
            wrong.push(format!("{kind:?}: the filter finds {as_filter:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A change that indexes `v` differently cannot keep the data of a document
/// without a stored value: a dry run and the applied change are
/// `Destructive`, the schema records `v` in `pending_reindex`, and only the
/// documents written after `stored` was turned on are found.
#[tokio::test]
async fn a_change_that_cannot_keep_the_data_is_destructive() {
    let text = |opt: TextOption| FieldOption::Text(opt);
    let multi_text = || TextOption::default().multi_valued(true);
    let multi_integer = |stored: bool| {
        FieldOption::Integer(IntegerOption {
            multi_valued: true,
            stored,
            ..Default::default()
        })
    };
    let alpha = || -> Box<dyn Query> { Box::new(TermQuery::new("v", "alpha")) };
    let range =
        || -> Box<dyn Query> { Box::new(NumericRangeQuery::i64_range("v", Some(0), Some(10_000))) };
    let alpha_doc = |_: u32| Document::builder().add_text("v", "alpha beta").build();
    let alpha_array = |_: u32| {
        Document::builder()
            .add_text_array("v", vec!["alpha beta".to_string()])
            .build()
    };
    let integer_array = |i: u32| {
        Document::builder()
            .add_int64_array("v", vec![i64::from(i) * 100])
            .build()
    };
    let number_text = |i: u32| {
        Document::builder()
            .add_text("v", (i * 100).to_string())
            .build()
    };

    /// A label, the option before and after `stored` is turned on, the
    /// change, the documents' value and a query that finds it.
    type Case = (
        &'static str,
        FieldOption,
        FieldOption,
        FieldOption,
        fn(u32) -> Document,
        Box<dyn Query>,
    );
    let cases: Vec<Case> = vec![
        (
            "analyzer",
            text(TextOption::default().stored(false)),
            text(TextOption::default()),
            text(TextOption::default().analyzer("simple")),
            alpha_doc,
            alpha(),
        ),
        (
            "term_vectors on",
            text(TextOption::default().stored(false).term_vectors(false)),
            text(TextOption::default().term_vectors(false)),
            text(TextOption::default()),
            alpha_doc,
            alpha(),
        ),
        (
            "position_increment_gap",
            text(multi_text().stored(false)),
            text(multi_text()),
            text(multi_text().position_increment_gap(10)),
            alpha_array,
            alpha(),
        ),
        (
            "multi_valued off",
            multi_integer(false),
            multi_integer(true),
            FieldOption::Integer(IntegerOption::default()),
            integer_array,
            range(),
        ),
        (
            "Text to Integer",
            text(TextOption::default().stored(false)),
            text(TextOption::default()),
            FieldOption::Integer(IntegerOption::default()),
            number_text,
            range(),
        ),
    ];

    let mut wrong = Vec::new();
    for (label, unstored, stored, new, doc, query) in cases {
        let engine = written_before_and_after_stored(unstored, stored, doc).await;
        let (dry, applied, pending) = classify_and_apply(&engine, new).await;
        if (dry, applied, pending)
            != (
                FieldChangeKind::Destructive,
                FieldChangeKind::Destructive,
                true,
            )
        {
            wrong.push(format!(
                "{label}: dry {dry:?}, applied {applied:?}, pending {pending}"
            ));
        }
        let after = found(&engine, query).await;
        if after != named(5..=8) {
            wrong.push(format!("{label}: finds {after:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// With no live document lacking a stored value, the same change stays a
/// `Reindex`: on a field stored from the start, and once the documents
/// written while it was not stored are deleted and the deletion committed.
#[tokio::test]
async fn with_no_document_without_a_stored_value_the_change_stays_a_reindex() {
    let no_positions =
        |stored: bool| FieldOption::Text(TextOption::default().stored(stored).term_vectors(false));
    let doc = |_: u32| Document::builder().add_text("v", "alpha beta").build();
    let alpha = || -> Box<dyn Query> { Box::new(TermQuery::new("v", "alpha")) };
    let mut wrong = Vec::new();

    let stored_from_the_start = engine(no_positions(true)).await;
    put(&stored_from_the_start, (1..=8).map(|i| (i, doc(i)))).await;
    let outcome = classify_and_apply(
        &stored_from_the_start,
        FieldOption::Text(TextOption::default()),
    )
    .await;
    if outcome != (FieldChangeKind::Reindex, FieldChangeKind::Reindex, false) {
        wrong.push(format!("stored from the start: {outcome:?}"));
    }
    let after = found(&stored_from_the_start, alpha()).await;
    if after != named(1..=8) {
        wrong.push(format!("stored from the start: finds {after:?}"));
    }

    let deleted =
        written_before_and_after_stored(no_positions(false), no_positions(true), doc).await;
    for i in 1..=4 {
        deleted.delete_documents(&format!("d{i}")).await.unwrap();
    }
    deleted.commit().await.unwrap();
    let outcome = classify_and_apply(&deleted, FieldOption::Text(TextOption::default())).await;
    if outcome != (FieldChangeKind::Reindex, FieldChangeKind::Reindex, false) {
        wrong.push(format!("deleted and committed: {outcome:?}"));
    }
    let after = found(&deleted, alpha()).await;
    if after != named(5..=8) {
        wrong.push(format!("deleted and committed: finds {after:?}"));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A dry run skips the documents deleted or replaced since the last
/// commit, as the rebuild does once it commits them: with every document
/// without a stored value put again with one, or deleted, and no commit,
/// both report a `Reindex`.
#[tokio::test]
async fn a_dry_run_skips_the_deletes_and_updates_made_since_the_last_commit() {
    let no_positions =
        |stored: bool| FieldOption::Text(TextOption::default().stored(stored).term_vectors(false));
    let doc = |_: u32| Document::builder().add_text("v", "alpha beta").build();
    let alpha = || -> Box<dyn Query> { Box::new(TermQuery::new("v", "alpha")) };
    let mut wrong = Vec::new();

    let replaced =
        written_before_and_after_stored(no_positions(false), no_positions(true), doc).await;
    for i in 1..=4 {
        replaced
            .put_document(&format!("d{i}"), doc(i))
            .await
            .unwrap();
    }
    let outcome = classify_and_apply(&replaced, FieldOption::Text(TextOption::default())).await;
    if outcome != (FieldChangeKind::Reindex, FieldChangeKind::Reindex, false) {
        wrong.push(format!("put again: {outcome:?}"));
    }
    let after = found(&replaced, alpha()).await;
    if after != named(1..=8) {
        wrong.push(format!("put again: finds {after:?}"));
    }

    let deleted =
        written_before_and_after_stored(no_positions(false), no_positions(true), doc).await;
    for i in 1..=4 {
        deleted.delete_documents(&format!("d{i}")).await.unwrap();
    }
    let outcome = classify_and_apply(&deleted, FieldOption::Text(TextOption::default())).await;
    if outcome != (FieldChangeKind::Reindex, FieldChangeKind::Reindex, false) {
        wrong.push(format!("deleted: {outcome:?}"));
    }
    let after = found(&deleted, alpha()).await;
    if after != named(5..=8) {
        wrong.push(format!("deleted: finds {after:?}"));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Refused for want of `reindex`, a change says what it would do: a change
/// that would discard the data is refused as `Destructive`, one that keeps
/// it as `Reindex`.
#[tokio::test]
async fn refused_without_reindex_a_change_says_what_it_would_do() {
    let engine = written_before_and_after_stored(
        FieldOption::Text(TextOption::default().stored(false).term_vectors(false)),
        FieldOption::Text(TextOption::default().term_vectors(false)),
        |_| Document::builder().add_text("v", "alpha beta").build(),
    )
    .await;
    for (new, kind) in [
        (TextOption::default(), "Destructive"),
        (
            TextOption::default()
                .term_vectors(false)
                .highlight_offsets(true),
            "Reindex",
        ),
    ] {
        let err = engine
            .update_field("v", FieldOption::Text(new), UpdateFieldOptions::default())
            .await
            .unwrap_err();
        assert!(
            matches!(&err, LaurusError::InvalidArgument(m)
                if m.contains(&format!("classified as {kind}"))),
            "{kind}: {err}"
        );
    }
}

/// A kept document keeps its positions, frequencies and length: on a
/// multi-valued text field that stores positions, a phrase within one
/// element matches it and one across two elements does not, and a term's
/// scores are the same after the rebuild as before.
#[tokio::test]
async fn a_kept_document_keeps_its_positions_frequencies_and_length() {
    let multi = |stored: bool, doc_values: bool| {
        FieldOption::Text(
            TextOption::default()
                .multi_valued(true)
                .stored(stored)
                .doc_values(doc_values),
        )
    };
    let docs = [
        vec!["alpha beta", "gamma delta"],
        vec!["alpha alpha beta"],
        vec!["beta gamma", "alpha"],
        vec!["delta alpha delta delta"],
    ];
    let doc = |i: u32| {
        let values = docs[(i as usize - 1) % docs.len()]
            .iter()
            .map(|v| v.to_string())
            .collect();
        Document::builder()
            .add_text_array("v", values)
            .add_text("body", "common")
            .build()
    };
    let engine =
        written_before_and_after_stored(multi(false, false), multi(true, false), doc).await;

    let before = dsl_scores(&engine, "v:alpha").await;
    let (dry, applied, pending) = classify_and_apply(&engine, multi(true, true)).await;
    assert_eq!(
        (dry, applied, pending),
        (FieldChangeKind::Reindex, FieldChangeKind::Reindex, false)
    );
    let after = dsl_scores(&engine, "v:alpha").await;
    assert_eq!(after.len(), 8, "{after:?}");
    assert_eq!(after, before, "the scores of v:alpha");

    // "alpha beta" is within one element of `d1`, `d2`, `d5` and `d6`, and
    // "beta gamma" of `d3` and `d7`. "beta" ends an element of `d1` and
    // `d5` and "gamma" starts the next, as "gamma" and "alpha" do in `d3`
    // and `d7`.
    let mut within = named(1..=2);
    within.extend(named(5..=6));
    assert_eq!(dsl_ids(&engine, "v:\"alpha beta\"").await, within);
    assert_eq!(
        dsl_ids(&engine, "v:\"beta gamma\"").await,
        vec!["d3".to_string(), "d7".to_string()]
    );
    assert_eq!(
        dsl_ids(&engine, "v:\"gamma alpha\"").await,
        Vec::<String>::new(),
        "a phrase across two elements"
    );
}

/// The ids and scores `dsl` finds, sorted by id.
async fn dsl_scores(engine: &Engine, dsl: &str) -> Vec<(String, f32)> {
    let mut scores: Vec<(String, f32)> = engine
        .search(
            SearchRequestBuilder::new()
                .lexical_query(LexicalSearchQuery::from(dsl))
                .limit(100)
                .build(),
        )
        .await
        .unwrap()
        .results
        .into_iter()
        .map(|result| (result.id, result.score))
        .collect();
    scores.sort_by(|a, b| a.0.cmp(&b.0));
    scores
}

/// The ids `dsl` finds, sorted.
async fn dsl_ids(engine: &Engine, dsl: &str) -> Vec<String> {
    ids(
        engine,
        SearchRequestBuilder::new().lexical_query(LexicalSearchQuery::from(dsl)),
    )
    .await
}

/// On a field never stored, turning `doc_values` on keeps every document's
/// terms and points. `classify_change` still reports it as `Destructive`
/// from the options alone, which this pins: that over-report is left for a
/// later change of #1685's rule.
#[tokio::test]
async fn a_field_never_stored_keeps_its_data_and_stays_destructive() {
    let engine = engine(Kind::Integer.option(false, false)).await;
    put(&engine, (1..=4).map(|i| (i, Kind::Integer.doc(i)))).await;
    let outcome = classify_and_apply(&engine, Kind::Integer.option(false, true)).await;
    assert_eq!(
        outcome,
        (
            FieldChangeKind::Destructive,
            FieldChangeKind::Destructive,
            true
        )
    );
    assert_eq!(found(&engine, Kind::Integer.query()).await, named(1..=4));
}

/// Turning `highlight_offsets` on keeps the documents without a stored
/// value: a highlighted search returns them, without highlights, and
/// highlights the documents with one.
#[tokio::test]
async fn turning_highlight_offsets_on_keeps_the_documents_without_a_stored_value() {
    let engine = written_before_and_after_stored(
        Kind::Text.option(false, true),
        Kind::Text.option(true, true),
        |i| Kind::Text.doc(i),
    )
    .await;
    let outcome = classify_and_apply(
        &engine,
        FieldOption::Text(TextOption::default().highlight_offsets(true)),
    )
    .await;
    assert_eq!(
        outcome,
        (FieldChangeKind::Reindex, FieldChangeKind::Reindex, false)
    );

    let results = engine
        .search(
            SearchRequestBuilder::new()
                .lexical_query(LexicalSearchQuery::from("v:alpha"))
                .highlight(vec!["v".to_string()])
                .limit(100)
                .build(),
        )
        .await
        .unwrap()
        .results;
    let mut highlighted: Vec<(String, bool)> = results
        .into_iter()
        .map(|result| (result.id, result.highlights.contains_key("v")))
        .collect();
    highlighted.sort();
    let expected: Vec<(String, bool)> = named(1..=8)
        .into_iter()
        .map(|id| {
            let stored = id.as_str() >= "d5";
            (id, stored)
        })
        .collect();
    assert_eq!(highlighted, expected);
}
