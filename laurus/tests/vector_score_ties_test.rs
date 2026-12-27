//! Issue #2081: the nearest documents come back whatever the scale of the
//! vectors.
//!
//! The store used to rank by score alone, and the scores of far documents,
//! large or negative products and negative cosines were all equal, so the
//! document ids decided which documents came back. Here the nearest
//! documents have the highest ids, so an order by id finds the wrong ones.

use std::sync::Arc;

use laurus::lexical::TextOption;
use laurus::lexical::query::term::TermQuery;
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use laurus::vector::store::request::VectorScoreMode;
use laurus::vector::{FlatOption, HnswOption, IvfOption, QueryVector, Vector, VectorSearchQuery};
use laurus::{
    DistanceMetric, Document, Engine, FusionAlgorithm, LexicalSearchQuery, QuantizationMethod,
    Schema, SearchRequestBuilder,
};

const DOCS: usize = 20;

type Point = [f32; 2];

/// Documents on a line; the queries are just past the last one.
fn line(i: usize) -> Point {
    [i as f32, 0.0]
}

/// Documents whose product with the queries is negative, the last one's the
/// least so. The second number keeps the queries within the values of the
/// documents, which int8 clamps them to (Issue #2085).
fn against(i: usize) -> Point {
    [i as f32 - 20.0, 1.0]
}

/// Documents at 91 to 167 degrees from the queries, the last one the nearest.
fn turned(i: usize) -> Point {
    let angle = (91.0 + 4.0 * (DOCS - 1 - i) as f32).to_radians();
    [angle.cos(), angle.sin()]
}

struct Case {
    name: &'static str,
    metric: DistanceMetric,
    point: fn(usize) -> Point,
    queries: [Point; 2],
    scale: f32,
}

fn cases() -> Vec<Case> {
    use DistanceMetric::*;
    let past = [[19.6, 0.0], [19.8, 0.0]];
    let unit = [[1.0, 0.0], [1.0, 0.001]];
    let case = |name, metric, point: fn(usize) -> Point, queries, scale| Case {
        name,
        metric,
        point,
        queries,
        scale,
    };
    let mut cases = Vec::new();
    for metric in [Euclidean, Manhattan, DotProduct] {
        for scale in [1.0, 200.0, 1e-9] {
            cases.push(case("line", metric, line, past, scale));
        }
    }
    cases.push(case("against", DotProduct, against, unit, 1.0));
    cases.push(case("against", DotProduct, against, unit, 200.0));
    cases.push(case("turned", Cosine, turned, unit, 1.0));
    cases.push(case("turned", Angular, turned, unit, 1.0));
    cases
}

fn schema(kind: &str, metric: DistanceMetric) -> Schema {
    let schema = Schema::builder().add_text_field("t", TextOption::default());
    match kind {
        "flat" => schema.add_flat_field("v", FlatOption::new(2).distance(metric)),
        "hnsw" => schema.add_hnsw_field("v", HnswOption::new(2).distance(metric)),
        _ => {
            let mut option = IvfOption::new(2).distance(metric);
            (option.n_clusters, option.n_probe) = (2, 2);
            schema.add_ivf_field("v", option)
        }
    }
    .build()
}

async fn engine(schema: Schema) -> Engine {
    let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    Engine::builder(storage, schema).build().await.unwrap()
}

fn vectors(queries: &[Point], scale: f32) -> VectorSearchQuery {
    VectorSearchQuery::Vectors(
        queries
            .iter()
            .map(|q| QueryVector {
                vector: Vector::new(q.iter().map(|x| x * scale).collect()),
                weight: 1.0,
                fields: Some(vec!["v".into()]),
            })
            .collect(),
    )
}

async fn hits(engine: &Engine, builder: SearchRequestBuilder) -> Vec<(String, f32)> {
    let results = engine.search(builder.build()).await.unwrap().results;
    results.into_iter().map(|hit| (hit.id, hit.score)).collect()
}

fn ids(hits: &[(String, f32)]) -> Vec<&str> {
    hits.iter().map(|(id, _)| id.as_str()).collect()
}

/// Every metric, scale and index kind, with one query vector, several, and
/// in a hybrid search, over two segments.
#[tokio::test(flavor = "multi_thread")]
async fn the_nearest_documents_come_back_at_every_scale() {
    let mut failures = Vec::new();
    let mut searches = 0;
    for case in cases() {
        for kind in ["flat", "hnsw", "ivf"] {
            let engine = engine(schema(kind, case.metric)).await;
            // The even documents, then the odd ones: both segments hold some
            // of the nearest.
            for start in [0, 1] {
                for i in (start..DOCS).step_by(2) {
                    let point = (case.point)(i).map(|x| x * case.scale);
                    let doc = Document::builder()
                        .add_text("t", if i == DOCS - 1 { "last" } else { "other" })
                        .add_vector("v", point.to_vec())
                        .build();
                    engine.put_document(&format!("d{i}"), doc).await.unwrap();
                }
                engine.commit().await.unwrap();
            }

            let one = || {
                SearchRequestBuilder::new()
                    .vector_query(vectors(&case.queries[..1], case.scale))
                    .limit(3)
            };
            let two = || {
                SearchRequestBuilder::new()
                    .vector_query(vectors(&case.queries, case.scale))
                    .limit(3)
            };
            let last = || LexicalSearchQuery::Obj(Box::new(TermQuery::new("t", "last")));
            let modes = [
                ("one", one()),
                ("sum", two()),
                ("max", two().vector_score_mode(VectorScoreMode::MaxSim)),
                ("rrf", one().lexical_query(last())),
                (
                    "weighted",
                    one()
                        .lexical_query(last())
                        .fusion_algorithm(FusionAlgorithm::WeightedSum {
                            lexical_weight: 0.5,
                            vector_weight: 0.5,
                        }),
                ),
            ];
            for (mode, builder) in modes {
                searches += 1;
                let hits = hits(&engine, builder).await;
                if ids(&hits) != ["d19", "d18", "d17"] {
                    failures.push(format!(
                        "{:?} {} x{} {kind} {mode}: {hits:?}",
                        case.metric, case.name, case.scale
                    ));
                }
            }
        }
    }
    assert_eq!(searches, 13 * 3 * 5);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A document that only one query vector found does not go before one that
/// both found and that is nearer. Every score is 0 here, and each query
/// finds its two nearest documents: `a` and `c`, then `b` and `a`. A sum of
/// the distances found would rank `c`, `b`, `a`.
#[tokio::test(flavor = "multi_thread")]
async fn a_document_missing_from_a_list_is_not_favoured() {
    let option = FlatOption::new(2)
        .distance(DistanceMetric::DotProduct)
        .quantizer(QuantizationMethod::Float16);
    let engine = engine(Schema::builder().add_flat_field("v", option).build()).await;
    for (id, point) in [
        ("c", [-1.25, -9.0]),
        ("b", [-5.0, -1.5]),
        ("a", [-1.0, -2.0]),
    ] {
        let doc = Document::builder().add_vector("v", point.to_vec()).build();
        engine.put_document(id, doc).await.unwrap();
    }
    engine.commit().await.unwrap();

    for mode in [VectorScoreMode::WeightedSum, VectorScoreMode::MaxSim] {
        let builder = SearchRequestBuilder::new()
            .vector_query(vectors(&[[1.0, 0.0], [0.0, 1.0]], 1.0))
            .vector_score_mode(mode)
            .vector_overfetch(1.0)
            .limit(2);
        let hits = hits(&engine, builder).await;
        assert_eq!(ids(&hits), ["a", "c"], "{mode:?}: {hits:?}");
        assert!(hits.iter().all(|(_, score)| *score == 0.0), "{hits:?}");
    }
}

/// A Flat field "v" with exact enough values, and `docs` in it.
async fn dot_product_engine(base_weight: f32, docs: &[(&str, Point)]) -> Engine {
    let mut option = FlatOption::new(2)
        .distance(DistanceMetric::DotProduct)
        .quantizer(QuantizationMethod::Float16);
    option.base_weight = base_weight;
    let schema = Schema::builder()
        .add_text_field("t", TextOption::default())
        .add_flat_field("v", option);
    let engine = engine(schema.build()).await;
    for (id, point) in docs {
        let doc = Document::builder()
            .add_text("t", "word")
            .add_vector("v", point.to_vec())
            .build();
        engine.put_document(id, doc).await.unwrap();
    }
    engine.commit().await.unwrap();
    engine
}

fn weighted_vectors(queries: &[(Point, f32)]) -> VectorSearchQuery {
    VectorSearchQuery::Vectors(
        queries
            .iter()
            .map(|(point, weight)| QueryVector {
                vector: Vector::new(point.to_vec()),
                weight: *weight,
                fields: Some(vec!["v".into()]),
            })
            .collect(),
    )
}

/// A query vector of weight 0 does not order the documents that tie, unless
/// all of them have it. Every product is negative, so every score is 0.
#[tokio::test(flavor = "multi_thread")]
async fn a_weightless_query_vector_does_not_order_ties() {
    // Distances 5, 2 and 1 to the first query, 0.5, 9 and 50 to the second.
    let docs = [
        ("c", [-5.0, -0.5]),
        ("b", [-2.0, -9.0]),
        ("a", [-1.0, -50.0]),
    ];
    let engine = dot_product_engine(1.0, &docs).await;
    for (weights, expected) in [
        ([1.0, 0.0], ["a", "b", "c"]),
        ([0.0, 1.0], ["c", "b", "a"]),
        ([0.0, 0.0], ["c", "a", "b"]),
    ] {
        let queries = [([1.0, 0.0], weights[0]), ([0.0, 1.0], weights[1])];
        let builder = SearchRequestBuilder::new()
            .vector_query(weighted_vectors(&queries))
            .limit(3);
        let hits = hits(&engine, builder).await;
        assert_eq!(ids(&hits), expected, "weights {weights:?}: {hits:?}");
    }
}

/// Weights and sums that overflow leave the scores finite and the nearest
/// document first, in a hybrid search as well, where an infinite score used
/// to become `NaN`.
#[tokio::test(flavor = "multi_thread")]
async fn overflowing_scores_stay_finite() {
    let docs = [
        ("zero", [0.0, 1.0]),
        ("near", [2.0, 0.0]),
        ("nearest", [3.0, 0.0]),
    ];
    // The base weight overflows the weight itself.
    for base_weight in [1.0, 2.0] {
        let engine = dot_product_engine(base_weight, &docs).await;
        for count in [1, 2] {
            let queries = vec![([1.0, 0.0], f32::MAX); count];
            let vector = || {
                SearchRequestBuilder::new()
                    .vector_query(weighted_vectors(&queries))
                    .limit(3)
            };
            let alone = hits(&engine, vector()).await;
            let max = f32::MAX;
            let expected = [("nearest", max), ("near", max), ("zero", 0.0)];
            assert_eq!(alone, expected.map(|(id, score)| (id.to_string(), score)));

            let word = LexicalSearchQuery::Obj(Box::new(TermQuery::new("t", "word")));
            let weights = FusionAlgorithm::WeightedSum {
                lexical_weight: 0.5,
                vector_weight: 0.5,
            };
            let hybrid = vector().lexical_query(word).fusion_algorithm(weights);
            let hybrid = hits(&engine, hybrid).await;
            let expected = [("nearest", 1.0), ("near", 1.0), ("zero", 0.5)];
            assert_eq!(hybrid, expected.map(|(id, score)| (id.to_string(), score)));
        }
    }
}

/// `min_score` is a lower bound of the score: `1 / (1 + distance)` for
/// Euclidean, the product itself for DotProduct, also above 1.
#[tokio::test(flavor = "multi_thread")]
async fn min_score_bounds_the_score() {
    for (metric, min_score, expected) in [
        // At distances 4, 3, 2 and 1 from the query.
        (DistanceMetric::Euclidean, 0.5, vec![("d4", 0.5)]),
        (
            DistanceMetric::Euclidean,
            0.25,
            vec![("d4", 0.5), ("d3", 1.0 / 3.0), ("d2", 0.25)],
        ),
        (
            DistanceMetric::DotProduct,
            15.0,
            vec![("d4", 20.0), ("d3", 15.0)],
        ),
    ] {
        let option = FlatOption::new(2)
            .distance(metric)
            .quantizer(QuantizationMethod::Float16);
        let engine = engine(Schema::builder().add_flat_field("v", option).build()).await;
        for i in 1..=4 {
            let doc = Document::builder()
                .add_vector("v", line(i).to_vec())
                .build();
            engine.put_document(&format!("d{i}"), doc).await.unwrap();
        }
        engine.commit().await.unwrap();

        let builder = SearchRequestBuilder::new()
            .vector_query(vectors(&[[5.0, 0.0]], 1.0))
            .vector_min_score(min_score)
            .limit(4);
        let hits = hits(&engine, builder).await;
        let expected: Vec<(String, f32)> = expected
            .into_iter()
            .map(|(id, score)| (id.to_string(), score))
            .collect();
        assert_eq!(hits, expected, "{metric:?} from {min_score}");
    }
}
