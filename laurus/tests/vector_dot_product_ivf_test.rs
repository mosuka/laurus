//! Issue #2090: an IVF field with DotProduct finds the best documents when the
//! documents are of very different lengths, and only a few of its clusters are
//! probed.
//!
//! By the inner product, a long centroid is near to nearly every document. A
//! few clusters took most of the documents, whatever their direction, and the
//! average of such a cluster says little about the documents in it. So a
//! search probed the wrong ones.
//!
//! What is compared is what an IVF field and a Flat field of the same
//! documents return, both int8, so that only the clusters make a difference.

use std::collections::BTreeSet;
use std::sync::Arc;

use laurus::storage::Storage;
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use laurus::vector::{FlatOption, IvfOption, QueryVector, Vector, VectorSearchQuery};
use laurus::{DistanceMetric, Document, Engine, Schema, SearchRequestBuilder};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const DIM: usize = 128;
const TOPICS: usize = 40;
const DOCS: usize = 2_400;
const QUERIES: usize = 80;
const TOP_K: usize = 10;

/// The field probes a tenth of its clusters.
const CLUSTERS: usize = 50;
const PROBES: usize = 5;

/// The least share of the best documents that IVF has to return. The least of
/// 11 runs was 0.9700. With clusters made by the inner product, it is below
/// 0.8 in both tests.
const FLOOR: f64 = 0.93;

type Rows = Vec<Vec<f32>>;

/// Documents about some topics, and queries about the same ones.
///
/// A topic is a direction. The documents are as a recommender makes them: most
/// are short, and a few of each topic up to a hundred times as long.
fn corpus() -> (Rows, Rows) {
    let mut rng = StdRng::seed_from_u64(2090);
    let mut around = |center: &[f32], spread: f32| -> Vec<f32> {
        let near = |x: &f32| x + spread * rng.random_range(-1.0_f32..1.0);
        center.iter().map(near).collect()
    };
    let topics: Rows = (0..TOPICS).map(|_| around(&[0.0; DIM], 1.0)).collect();
    let mut about = |count: usize| -> Rows {
        let topics = topics.iter().cycle().take(count);
        topics.map(|topic| around(topic, 0.4)).collect()
    };
    let (mut documents, queries) = (about(DOCS), about(QUERIES));
    for document in &mut documents {
        let scale = 100.0_f32.powf(rng.random_range(0.0_f32..1.0).powi(3));
        document.iter_mut().for_each(|x| *x *= scale);
    }
    (documents, queries)
}

/// The documents in an IVF and a Flat field, in `commits` commits.
async fn engine(storage: Arc<dyn Storage>, documents: &[Vec<f32>], commits: usize) -> Engine {
    let metric = DistanceMetric::DotProduct;
    let ivf = IvfOption::new(DIM)
        .distance(metric)
        .n_clusters(CLUSTERS)
        .n_probe(PROBES);
    let schema = Schema::builder()
        .add_ivf_field("ivf", ivf)
        .add_flat_field("flat", FlatOption::new(DIM).distance(metric));
    let engine = Engine::builder(storage, schema.build())
        .build()
        .await
        .unwrap();
    for (i, vector) in documents.iter().enumerate() {
        let document = Document::builder()
            .add_vector("ivf", vector.clone())
            .add_vector("flat", vector.clone());
        engine
            .put_document(&i.to_string(), document.build())
            .await
            .unwrap();
        if (i + 1).is_multiple_of(documents.len().div_ceil(commits)) {
            engine.commit().await.unwrap();
        }
    }
    engine.commit().await.unwrap();
    engine
}

async fn search(engine: &Engine, field: &str, vector: &[f32]) -> BTreeSet<String> {
    let query = VectorSearchQuery::Vectors(vec![QueryVector {
        vector: Vector::new(vector.to_vec()),
        weight: 1.0,
        fields: Some(vec![field.to_string()]),
    }]);
    let request = SearchRequestBuilder::new().vector_query(query).limit(TOP_K);
    let results = engine.search(request.build()).await.unwrap().results;
    results.into_iter().map(|hit| hit.id).collect()
}

/// The share of what Flat returns that IVF returns as well.
async fn share_found(engine: &Engine, queries: &[Vec<f32>]) -> f64 {
    let mut found = 0;
    for query in queries {
        let truth = search(engine, "flat", query).await;
        assert_eq!(truth.len(), TOP_K);
        found += search(engine, "ivf", query)
            .await
            .intersection(&truth)
            .count();
    }
    found as f64 / (queries.len() * TOP_K) as f64
}

#[tokio::test(flavor = "multi_thread")]
async fn a_tenth_of_the_clusters_holds_the_best_documents() {
    let (documents, queries) = corpus();
    let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    let engine = engine(storage, &documents, 1).await;
    let share = share_found(&engine, &queries).await;
    println!("one commit: {share:.4}");
    assert!(share >= FLOOR, "{share:.4}");
}

/// A merge makes the clusters anew, out of vectors read back from int8.
#[tokio::test(flavor = "multi_thread")]
async fn a_tenth_of_the_clusters_holds_the_best_documents_after_merges() {
    let (documents, queries) = corpus();
    let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    let engine = engine(storage.clone(), &documents, 12).await;
    let files = storage.list_files().unwrap();
    let segments = files.iter().filter(|file| file.ends_with(".ivf")).count();
    assert!((1..12).contains(&segments), "no merge: {segments} segments");
    let share = share_found(&engine, &queries).await;
    println!("merged into {segments}: {share:.4}");
    assert!(share >= FLOOR, "{share:.4}");
}

/// With the default options, a small commit has as many clusters as documents,
/// and a search probes one of them. Where documents are equal, or have the
/// same direction, some of the clusters are empty, and a search that probed one
/// of these returned nothing.
#[tokio::test(flavor = "multi_thread")]
async fn a_small_commit_returns_documents_for_every_query() {
    let mut rng = StdRng::seed_from_u64(2090);
    let mut failures = Vec::new();
    for metric in [
        DistanceMetric::DotProduct,
        DistanceMetric::Cosine,
        DistanceMetric::Euclidean,
    ] {
        for (kind, lengths) in [("equal", [1.0, 1.0, 1.0]), ("parallel", [1.0, 3.0, 9.0])] {
            let mut nothing = 0;
            for _ in 0..20 {
                let directions: Rows = (0..10)
                    .map(|_| (0..DIM).map(|_| rng.random_range(-1.0..1.0)).collect())
                    .collect();
                let ivf = IvfOption::new(DIM).distance(metric);
                let schema = Schema::builder().add_ivf_field("ivf", ivf).build();
                let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
                let engine = Engine::builder(storage, schema).build().await.unwrap();
                for i in 0..30 {
                    let vector = directions[i % 10].iter().map(|x| x * lengths[i / 10]);
                    let document =
                        Document::builder().add_vector("ivf", vector.collect::<Vec<_>>());
                    engine
                        .put_document(&i.to_string(), document.build())
                        .await
                        .unwrap();
                }
                engine.commit().await.unwrap();
                for query in &directions {
                    nothing += usize::from(search(&engine, "ivf", query).await.is_empty());
                }
            }
            if nothing > 0 {
                failures.push(format!(
                    "{metric:?}, {kind}: {nothing} of 200 without a hit"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
