//! Issue #2085: an int8 field finds the nearest documents whatever the range
//! and the length of the query.
//!
//! The query used to be put on the grid of each segment, from the smallest
//! value of its documents to the largest. What was outside was lost, and so
//! was the shape of a query much smaller than the documents. The segments
//! then returned other candidates than the nearest documents, which no
//! rescore afterwards can put right.

use std::collections::BTreeSet;
use std::sync::Arc;

use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use laurus::vector::{FlatOption, HnswOption, IvfOption, QueryVector, Vector, VectorSearchQuery};
use laurus::{DistanceMetric, Document, Engine, Schema, SearchRequestBuilder};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const DIM: usize = 16;
const DOCS: usize = 600;
const QUERIES: usize = 40;
const TOP_K: usize = 10;

const KINDS: [&str; 3] = ["flat", "hnsw", "ivf"];
const METRICS: [DistanceMetric; 5] = [
    DistanceMetric::Cosine,
    DistanceMetric::Angular,
    DistanceMetric::DotProduct,
    DistanceMetric::Euclidean,
    DistanceMetric::Manhattan,
];

/// The values of the queries; those of the documents are 0 to 1.
const RANGES: [(&str, f32, f32); 6] = [
    ("as the documents", 0.0, 1.0),
    ("on both sides", -3.0, 4.0),
    ("below", -1.0, 0.0),
    ("above", 5.0, 6.0),
    ("long", 0.0, 100.0),
    ("short", 0.0, 0.01),
];

fn uniform(rng: &mut StdRng, count: usize, low: f32, high: f32) -> Vec<Vec<f32>> {
    (0..count)
        .map(|_| (0..DIM).map(|_| rng.random_range(low..high)).collect())
        .collect()
}

fn field(kind: &str, metric: DistanceMetric) -> String {
    format!("{kind}_{metric:?}")
}

/// Every index kind and metric over the same documents, in `segments`
/// segments. HNSW and IVF search all of a segment, so that only the int8
/// distances decide what they return.
async fn engine(documents: &[Vec<f32>], segments: usize) -> Engine {
    let mut schema = Schema::builder();
    for metric in METRICS {
        let mut hnsw = HnswOption::new(DIM).distance(metric);
        hnsw.default_ef_search = Some(DOCS);
        let ivf = IvfOption::new(DIM)
            .distance(metric)
            .n_clusters(4)
            .n_probe(4);
        schema = schema
            .add_flat_field(field("flat", metric), FlatOption::new(DIM).distance(metric))
            .add_hnsw_field(field("hnsw", metric), hnsw)
            .add_ivf_field(field("ivf", metric), ivf);
    }
    let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    let engine = Engine::builder(storage, schema.build())
        .build()
        .await
        .unwrap();
    for (chunk, documents) in documents.chunks(DOCS / segments).enumerate() {
        for (i, vector) in documents.iter().enumerate() {
            let mut document = Document::builder();
            for metric in METRICS {
                for kind in KINDS {
                    document = document.add_vector(field(kind, metric), vector.clone());
                }
            }
            let id = (chunk * DOCS / segments + i).to_string();
            engine.put_document(&id, document.build()).await.unwrap();
        }
        engine.commit().await.unwrap();
    }
    engine
}

async fn search(engine: &Engine, field: String, vector: Vec<f32>) -> Vec<(String, f32)> {
    let query = VectorSearchQuery::Vectors(vec![QueryVector {
        vector: Vector::new(vector),
        weight: 1.0,
        fields: Some(vec![field]),
    }]);
    let request = SearchRequestBuilder::new().vector_query(query).limit(TOP_K);
    let results = engine.search(request.build()).await.unwrap().results;
    results.into_iter().map(|hit| (hit.id, hit.score)).collect()
}

fn nearest(documents: &[Vec<f32>], metric: DistanceMetric, query: &[f32]) -> BTreeSet<String> {
    let mut distances: Vec<(f32, usize)> = documents
        .iter()
        .enumerate()
        .map(|(i, vector)| (metric.distance(query, vector).unwrap(), i))
        .collect();
    distances.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let ids = distances.iter().take(TOP_K).map(|(_, i)| i.to_string());
    ids.collect()
}

async fn recall_holds_for_every_range(segments: usize) {
    let mut rng = StdRng::seed_from_u64(2085);
    let documents = uniform(&mut rng, DOCS, 0.0, 1.0);
    let engine = engine(&documents, segments).await;
    let mut failures = Vec::new();
    for (name, low, high) in RANGES {
        let queries = uniform(&mut rng, QUERIES, low, high);
        for metric in METRICS {
            for kind in KINDS {
                let mut found = 0;
                for query in &queries {
                    let truth = nearest(&documents, metric, query);
                    let hits = search(&engine, field(kind, metric), query.clone()).await;
                    found += hits.iter().filter(|(id, _)| truth.contains(id)).count();
                }
                let recall = found as f64 / (QUERIES * TOP_K) as f64;
                println!("{segments} segments, {kind} {metric:?}, queries {name}: {recall:.4}");
                // Rounding the documents costs a hit in a hundred.
                let mut floor = 0.96;
                if metric == DistanceMetric::Manhattan {
                    // To a query below every document, or above it, the
                    // order is that of the sums of the documents' numbers,
                    // the same for each query: so is a near tie that the
                    // rounding turns round.
                    floor -= 0.08;
                }
                if kind == "hnsw" {
                    // The graph is another one at each run, and need not
                    // lead to every document.
                    floor -= 0.06;
                }
                if recall < floor {
                    failures.push(format!("{kind} {metric:?}, queries {name}: {recall}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[tokio::test(flavor = "multi_thread")]
async fn the_nearest_documents_of_one_segment_are_found_for_every_range() {
    recall_holds_for_every_range(1).await;
}

/// Small segments have the narrowest range, one of their own each.
#[tokio::test(flavor = "multi_thread")]
async fn the_nearest_documents_of_small_segments_are_found_for_every_range() {
    recall_holds_for_every_range(20).await;
}

/// A number far larger than the others takes nearly the whole grid of a query.
/// Where the documents all hold the same value, it does not tell them apart,
/// and the others decide.
#[tokio::test(flavor = "multi_thread")]
async fn one_large_number_of_a_query_does_not_hide_the_others() {
    let mut rng = StdRng::seed_from_u64(2085);
    let mut documents = uniform(&mut rng, DOCS, 0.0, 1.0);
    documents.iter_mut().for_each(|vector| vector[0] = 0.0);
    let mut queries = uniform(&mut rng, QUERIES, 0.0, 1.0);
    queries.iter_mut().for_each(|vector| vector[0] = 1000.0);
    let engine = engine(&documents, 1).await;
    // Nor is it to hide those of a Euclidean query that are outside the range,
    // too. At 1000, f32 hardly tells its distances apart.
    let mut far = uniform(&mut rng, QUERIES, -3.0, 4.0);
    far.iter_mut().for_each(|vector| vector[0] = 500.0);
    let short = queries
        .iter()
        .map(|query| query.iter().map(|x| x / 32768.0));
    let short: Vec<Vec<f32>> = short.map(Iterator::collect).collect();
    use DistanceMetric::*;
    for (name, metrics, queries) in [
        (
            "long",
            vec![Cosine, Angular, DotProduct, Manhattan],
            queries,
        ),
        ("short", vec![Cosine, Angular, DotProduct], short),
        ("far", vec![Euclidean], far),
    ] {
        for metric in metrics {
            let mut found = 0;
            for query in &queries {
                let truth = nearest(&documents, metric, query);
                let hits = search(&engine, field("flat", metric), query.clone()).await;
                found += hits.iter().filter(|(id, _)| truth.contains(id)).count();
            }
            let recall = found as f64 / (QUERIES * TOP_K) as f64;
            println!("one large number, {name}, {metric:?}: {recall:.4}");
            assert!(recall >= 0.96, "{name}, {metric:?}: {recall}");
        }
    }
}

/// The length of a query says nothing about its direction, so it changes
/// neither the hits nor their scores under Cosine and Angular, nor the hits
/// under DotProduct. The lengths are powers of two, which round nothing.
#[tokio::test(flavor = "multi_thread")]
async fn the_length_of_a_query_does_not_change_its_hits() {
    let mut rng = StdRng::seed_from_u64(2085);
    let documents = uniform(&mut rng, DOCS, 0.0, 1.0);
    let engine = engine(&documents, 1).await;
    for query in uniform(&mut rng, 10, -1.0, 1.0) {
        for metric in [
            DistanceMetric::Cosine,
            DistanceMetric::Angular,
            DistanceMetric::DotProduct,
        ] {
            for kind in KINDS {
                let hits = search(&engine, field(kind, metric), query.clone()).await;
                assert_eq!(hits.len(), TOP_K);
                for length in [1.0 / 128.0, 128.0] {
                    let vector = query.iter().map(|x| x * length).collect();
                    let mut other = search(&engine, field(kind, metric), vector).await;
                    if metric == DistanceMetric::DotProduct {
                        other.iter_mut().for_each(|(_, score)| *score /= length);
                    }
                    assert_eq!(other, hits, "{kind} {metric:?}, {length} times as long");
                }
            }
        }
    }
}
