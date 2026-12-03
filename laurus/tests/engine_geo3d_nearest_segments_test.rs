//! Issue #1869: on an index of several segments, `geo3d_nearest` returns the
//! index's `k` nearest points, scored against the farthest of them, as on one
//! segment. Each segment used to keep and score its own `k`, so a search
//! returned up to `k` hits per segment, the nearest of each segment scoring
//! 1.0.
//!
//! Document `i` lies `100 * i` meters from the center along the x axis, so
//! that no two are equally far, with a number `n` that orders them
//! otherwise.

use std::sync::Arc;

use laurus::storage::Storage;
use laurus::storage::memory::MemoryStorage;
use laurus::{
    DataValue, Document, Engine, Geo3dOption, GeoEcefPoint, IntegerOption, Schema,
    SearchRequestBuilder, SortField, SortOrder, TrackTotalHits,
};

const CENTER: [f64; 3] = [-3_955_182.0, 3_350_553.0, 3_700_276.0];
const DOCS: u64 = 18;

fn document(i: u64, meters: f64) -> Document {
    Document::builder()
        .add_field(
            "pos",
            DataValue::GeoEcef(GeoEcefPoint::new(CENTER[0] + meters, CENTER[1], CENTER[2])),
        )
        .add_field("n", DataValue::Int64(((i * 7) % DOCS) as i64))
        .build()
}

/// An engine of the documents. Spread, document `i` goes to segment `i % 3`;
/// document 1 is then deleted and document 7 written again, 50 meters from
/// the center, in a fourth segment, so that the five nearest live points are
/// documents 0, 7, 2, 3 and 4, spread over all four segments. Not spread, the
/// same live documents are committed once.
async fn engine(spread: bool) -> Engine {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
    let schema = Schema::builder()
        .add_geo3d_field("pos", Geo3dOption::default())
        .add_integer_field("n", IntegerOption::default())
        .build();
    let engine = Engine::new(storage.clone(), schema).await.unwrap();
    let first = |i: u64| document(i, 100.0 * i as f64);
    if spread {
        for segment in 0..3 {
            for i in (segment..DOCS).step_by(3) {
                engine.put_document(&i.to_string(), first(i)).await.unwrap();
            }
            engine.commit().await.unwrap();
        }
        engine.delete_documents("1").await.unwrap();
        engine.put_document("7", document(7, 50.0)).await.unwrap();
        engine.commit().await.unwrap();
    } else {
        for i in (0..DOCS).filter(|&i| i != 1) {
            let doc = if i == 7 { document(7, 50.0) } else { first(i) };
            engine.put_document(&i.to_string(), doc).await.unwrap();
        }
        engine.commit().await.unwrap();
    }
    assert_eq!(
        lexical_segments(&storage),
        if spread { 4 } else { 1 },
        "the lexical segments, spread {spread}"
    );
    engine
}

/// The number of segments of the lexical index.
fn lexical_segments(storage: &Arc<dyn Storage>) -> usize {
    let files = storage.list_files().unwrap();
    files
        .iter()
        .filter(|f| f.starts_with("lexical/") && f.ends_with(".cfs"))
        .count()
}

/// A search's hits as `(id, score)`, and its total.
async fn search(engine: &Engine, order: Option<SortOrder>) -> (Vec<(String, f32)>, Option<u64>) {
    let dsl = format!(
        "pos:geo3d_nearest({}, {}, {}, 5)",
        CENTER[0], CENTER[1], CENTER[2]
    );
    let mut request = SearchRequestBuilder::new()
        .query_dsl(dsl)
        .limit(20)
        .track_total_hits(TrackTotalHits::Exact);
    if let Some(order) = order {
        request = request.sort_by(SortField::Field {
            name: "n".to_string(),
            order,
        });
    }
    let response = engine.search(request.build()).await.unwrap();
    let hits = response
        .results
        .into_iter()
        .map(|hit| (hit.id, hit.score))
        .collect();
    (hits, response.total_hits.map(|total| total.value))
}

#[tokio::test(flavor = "multi_thread")]
async fn geo3d_nearest_finds_the_index_k_nearest_over_several_segments() {
    let spread = engine(true).await;
    let once = engine(false).await;
    let mut wrong = Vec::new();
    for order in [None, Some(SortOrder::Asc), Some(SortOrder::Desc)] {
        let got = search(&spread, order).await;
        let want = search(&once, order).await;
        if order.is_none() {
            let ids: Vec<&str> = want.0.iter().map(|(id, _)| id.as_str()).collect();
            if ids != ["0", "7", "2", "3", "4"] {
                wrong.push(format!("committed once: {ids:?}, expected 0, 7, 2, 3, 4"));
            }
        }
        if got != want {
            wrong.push(format!(
                "sorted by {order:?}: {got:?} over four segments, {want:?} committed once"
            ));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
