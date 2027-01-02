//! Issue #2142: the `k` documents nearest to a center, beside other clauses,
//! are `k` of the documents that match them, in every way a search is asked
//! for: by the DSL, with a `filter_query`, and beside a vector search.
//!
//! Document `i` lies about `100 * i` meters north of the center, in a `Geo`
//! field and in a `Geo3d` field. Every 2nd is `half`, every 10th `tenth` and
//! every 100th `scarce`.

use std::collections::BTreeSet;
use std::sync::Arc;

use laurus::lexical::query::{GeoNearestQuery, GeoPoint, Query};
use laurus::lexical::{TermQuery, TextOption};
use laurus::storage::Storage;
use laurus::storage::memory::MemoryStorage;
use laurus::util::ecef::wgs84_to_ecef;
use laurus::vector::{FlatOption, QueryVector, Vector};
use laurus::{
    DataValue, Document, Engine, Geo3dOption, GeoOption, IntegerOption, LexicalSearchQuery, Schema,
    SearchRequest, SearchRequestBuilder, SortField, SortOrder, TrackTotalHits, VectorSearchQuery,
};

const CENTER: (f64, f64) = (35.68, 139.76);
const DOCS: u64 = 1_000;

/// The engine of the documents, over four segments, the last of them of the
/// documents written again.
async fn engine() -> Engine {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
    let schema = Schema::builder()
        .add_text_field("tag", TextOption::default())
        .add_geo_field("loc", GeoOption::default())
        .add_geo3d_field("pos", Geo3dOption::default())
        .add_integer_field("n", IntegerOption::default())
        .add_flat_field(
            "vec",
            FlatOption {
                dimension: 2,
                ..Default::default()
            },
        )
        .build();
    let engine = Engine::new(storage, schema).await.unwrap();
    let document = |i: u64| {
        let lat = CENTER.0 + i as f64 * 0.0009;
        let ecef = wgs84_to_ecef(lat, CENTER.1, 0.0);
        let tags = [(2, "half"), (10, "tenth"), (100, "scarce")]
            .into_iter()
            .filter(|(every, _)| i.is_multiple_of(*every))
            .map(|(_, tag)| tag);
        let tags: Vec<&str> = std::iter::once("common").chain(tags).collect();
        // The vectors turn away from the query's as `i` falls: the documents
        // nearest to the center are the last of the vector search.
        let angle = (DOCS - i) as f32 / DOCS as f32;
        Document::builder()
            .add_text("tag", tags.join(" "))
            .add_field("loc", DataValue::Geo(GeoPoint::new(lat, CENTER.1)))
            .add_field("pos", DataValue::GeoEcef(ecef))
            .add_integer("n", (DOCS - i) as i64)
            .add_field("vec", DataValue::Vector(vec![angle.cos(), angle.sin()]))
            .build()
    };
    for segment in 0..3 {
        for i in (segment..DOCS).step_by(3) {
            engine
                .put_document(&i.to_string(), document(i))
                .await
                .unwrap();
        }
        engine.commit().await.unwrap();
    }
    for i in [0, 10, 11] {
        engine
            .put_document(&i.to_string(), document(i))
            .await
            .unwrap();
    }
    engine.commit().await.unwrap();
    engine
}

/// The ids of a search's hits, in their order, and its total.
async fn search(engine: &Engine, request: SearchRequest) -> (Vec<u64>, Option<u64>) {
    let response = engine.search(request).await.unwrap();
    let ids = response.results.iter().map(|hit| hit.id.parse().unwrap());
    (ids.collect(), response.total_hits.map(|total| total.value))
}

fn near(k: usize) -> Box<dyn Query> {
    let center = GeoPoint::new(CENTER.0, CENTER.1);
    Box::new(GeoNearestQuery::new("loc", center, k))
}

/// The DSL's `+`, `-` and filter forms give `k` documents that match the
/// other clauses, in the order of the distance, whatever the field.
#[tokio::test(flavor = "multi_thread")]
async fn the_dsl_gives_k_of_the_documents_the_other_clauses_leave() {
    let engine = engine().await;
    let ecef = wgs84_to_ecef(CENTER.0, CENTER.1, 0.0);
    let fields = [
        format!("loc:geo_nearest({}, {}, 3)", CENTER.0, CENTER.1),
        format!("pos:geo3d_nearest({}, {}, {}, 3)", ecef.x, ecef.y, ecef.z),
    ];
    let mut wrong = Vec::new();
    for nearest in &fields {
        // Each query, its hits, and whether they are in the order of the
        // distance.
        let cases: [(String, &[u64], bool); 11] = [
            (nearest.clone(), &[0, 1, 2], true),
            (format!("+tag:tenth^=0 +{nearest}"), &[0, 10, 20], true),
            (format!("tag:tenth^=0 AND {nearest}"), &[0, 10, 20], true),
            (
                format!("+tag:half^=0 -tag:tenth +{nearest}"),
                &[2, 4, 6],
                true,
            ),
            (format!("-tag:half +{nearest}"), &[1, 3, 5], true),
            (
                format!("+(+tag:scarce^=0 +{nearest})"),
                &[0, 100, 200],
                true,
            ),
            (format!("+tag:tenth^=0 +({nearest})"), &[0, 10, 20], true),
            // An optional clause narrows nothing.
            (format!("tag:tenth^=0 +{nearest}"), &[0, 1, 2], true),
            // The one clause a match needs narrows what is excluded.
            (
                format!("tag:scarce^=1 -{nearest}"),
                &[300, 400, 500, 600, 700, 800, 900],
                false,
            ),
            (
                format!("+(tag:tenth^=0 OR tag:scarce^=0) +{nearest}"),
                &[0, 10, 20],
                true,
            ),
            (
                format!("tag:scarce^=0 {nearest}"),
                &[0, 1, 2, 100, 200, 300, 400, 500, 600, 700, 800, 900],
                false,
            ),
        ];
        for (dsl, expected, in_order) in &cases {
            let request = SearchRequestBuilder::new()
                .query_dsl(dsl)
                .limit(20)
                .track_total_hits(TrackTotalHits::Exact)
                .build();
            let mut found = search(&engine, request).await;
            if !in_order {
                found.0.sort_unstable();
            }
            if found != (expected.to_vec(), Some(expected.len() as u64)) {
                wrong.push(format!("{dsl}: {found:?}, expected {expected:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A page smaller than `k` and an order by a field are of the same `k`.
#[tokio::test(flavor = "multi_thread")]
async fn a_page_and_a_field_order_are_of_the_same_k() {
    let engine = engine().await;
    let dsl = format!("+tag:tenth +loc:geo_nearest({}, {}, 5)", CENTER.0, CENTER.1);
    let by = |order| {
        SearchRequestBuilder::new()
            .query_dsl(&dsl)
            .limit(3)
            .track_total_hits(TrackTotalHits::Exact)
            .sort_by(order)
            .build()
    };
    let by_n = |order| SortField::Field {
        name: "n".to_string(),
        order,
    };
    assert_eq!(
        search(&engine, by(by_n(SortOrder::Asc))).await,
        (vec![40, 30, 20], Some(5))
    );
    assert_eq!(
        search(&engine, by(by_n(SortOrder::Desc))).await,
        (vec![0, 10, 20], Some(5))
    );
}

/// The nearest documents of a query are of those its `filter_query` leaves,
/// and the nearest of a `filter_query` are of all: what it leaves does not
/// depend on the query, nor on whether a vector search is beside it.
#[tokio::test(flavor = "multi_thread")]
async fn a_filter_query_narrows_the_query_and_not_the_other_way() {
    let engine = engine().await;
    let tag = |tag: &str| Box::new(TermQuery::new("tag", tag)) as Box<dyn Query>;
    let lexical = |query: Box<dyn Query>| LexicalSearchQuery::Obj(query);
    let all = |ids: &[u64]| ids.iter().copied().collect::<BTreeSet<u64>>();
    let vector = || {
        VectorSearchQuery::Vectors(vec![QueryVector {
            vector: Vector::new(vec![1.0, 0.0]),
            weight: 1.0,
            fields: Some(vec!["vec".to_string()]),
        }])
    };

    let request = SearchRequestBuilder::new()
        .lexical_query(lexical(near(3)))
        .filter_query(tag("tenth"))
        .limit(20);
    assert_eq!(search(&engine, request.build()).await.0, [0, 10, 20]);

    let request = SearchRequestBuilder::new()
        .lexical_query(lexical(tag("tenth")))
        .filter_query(near(25))
        .limit(20);
    let found = search(&engine, request.build()).await.0;
    assert_eq!(
        found.into_iter().collect::<BTreeSet<_>>(),
        all(&[0, 10, 20])
    );

    let request = SearchRequestBuilder::new()
        .lexical_query(lexical(near(3)))
        .filter_query(near(2))
        .limit(20);
    assert_eq!(search(&engine, request.build()).await.0, [0, 1]);

    let request = SearchRequestBuilder::new()
        .vector_query(vector())
        .filter_query(near(4))
        .limit(20);
    let found = search(&engine, request.build()).await.0;
    assert_eq!(
        found.into_iter().collect::<BTreeSet<_>>(),
        all(&[0, 1, 2, 3])
    );

    let request = SearchRequestBuilder::new()
        .vector_query(vector())
        .lexical_query(lexical(tag("half")))
        .filter_query(near(4))
        .limit(20);
    let found = search(&engine, request.build()).await.0;
    assert_eq!(
        found.into_iter().collect::<BTreeSet<_>>(),
        all(&[0, 1, 2, 3])
    );

    // The query's own nearest are of what the filter leaves, for the fusion
    // too.
    let request = SearchRequestBuilder::new()
        .vector_query(vector())
        .lexical_query(lexical(near(2)))
        .filter_query(tag("scarce"))
        .limit(2);
    let found = search(&engine, request.build()).await.0;
    assert!(
        found.iter().all(|id| [0, 100, 800, 900].contains(id)),
        "{found:?}"
    );
}
