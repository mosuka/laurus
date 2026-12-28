//! Issue #2092: a search of an IVF field returns as many hits as it asks for,
//! where there are as many documents that it may return.
//!
//! The search used to end after the `n_probe` nearest clusters, however few
//! documents they held. With the default options, a segment of 100 documents
//! or fewer has about one in each cluster, so one hit was all it gave. In
//! larger segments, a filter or deletions left as few.

use std::collections::BTreeSet;
use std::sync::Arc;

use laurus::lexical::{TermQuery, TextOption};
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use laurus::vector::{IvfOption, QueryVector, Vector, VectorSearchQuery};
use laurus::{DistanceMetric, Document, Engine, Schema, SearchRequestBuilder};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const DIM: usize = 16;
const LIMIT: usize = 10;
const METRICS: [DistanceMetric; 3] = [
    DistanceMetric::Cosine,
    DistanceMetric::Euclidean,
    DistanceMetric::DotProduct,
];

fn random_vectors(count: usize) -> Vec<Vec<f32>> {
    let mut rng = StdRng::seed_from_u64(2092);
    let mut vector = || (0..DIM).map(|_| rng.random_range(-1.0_f32..1.0)).collect();
    (0..count).map(|_| vector()).collect()
}

/// The indexes of `documents`, nearest to `query` first.
fn by_distance(metric: DistanceMetric, documents: &[Vec<f32>], query: &[f32]) -> Vec<usize> {
    let distance = |i: &usize| metric.distance(query, &documents[*i]).unwrap();
    let mut indexes: Vec<usize> = (0..documents.len()).collect();
    indexes.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
    indexes
}

fn ids<'a>(indexes: impl IntoIterator<Item = &'a usize>) -> BTreeSet<String> {
    indexes.into_iter().map(usize::to_string).collect()
}

/// The documents in an IVF field with the default options, in `commits`
/// commits. Those whose index is in `tagged` have the tag `yes`.
async fn engine(
    metric: DistanceMetric,
    documents: &[Vec<f32>],
    commits: usize,
    tagged: &[usize],
) -> Engine {
    let option = IvfOption::new(DIM).distance(metric);
    assert_eq!(
        (option.n_clusters, option.n_probe),
        (100, 1),
        "precondition"
    );
    let schema = Schema::builder()
        .add_ivf_field("v", option)
        .add_text_field("tag", TextOption::default())
        .build();
    let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    let engine = Engine::builder(storage, schema).build().await.unwrap();
    for (i, vector) in documents.iter().enumerate() {
        let tag = if tagged.contains(&i) { "yes" } else { "no" };
        let document = Document::builder()
            .add_vector("v", vector.clone())
            .add_text("tag", tag);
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

/// The documents that a search returns, with a filter on the tag `yes` if
/// `tagged`.
async fn search(engine: &Engine, query: &[f32], tagged: bool) -> BTreeSet<String> {
    let query = VectorSearchQuery::Vectors(vec![QueryVector {
        vector: Vector::new(query.to_vec()),
        weight: 1.0,
        fields: Some(vec!["v".to_string()]),
    }]);
    let mut request = SearchRequestBuilder::new().vector_query(query).limit(LIMIT);
    if tagged {
        request = request.filter_query(Box::new(TermQuery::new("tag", "yes")));
    }
    let results = engine.search(request.build()).await.unwrap().results;
    let count = results.len();
    let hits: BTreeSet<String> = results.into_iter().map(|hit| hit.id).collect();
    assert_eq!(hits.len(), count, "a document is returned once");
    hits
}

#[tokio::test]
async fn a_small_segment_gives_as_many_hits_as_asked_for() {
    let queries = random_vectors(1_020).split_off(1_000);
    let mut short = Vec::new();
    for metric in METRICS {
        for count in [30, 100, 300, 1_000] {
            let engine = engine(metric, &random_vectors(count), 1, &[]).await;
            for query in &queries {
                let hits = search(&engine, query, false).await.len();
                if hits != LIMIT {
                    short.push((metric, count, hits));
                }
            }
        }
    }
    assert_eq!(short, [], "(metric, documents, hits)");
}

#[tokio::test]
async fn a_segment_with_fewer_documents_than_asked_for_gives_them_all() {
    let query = &random_vectors(101)[100];
    for metric in METRICS {
        let engine = engine(metric, &random_vectors(7), 1, &[2, 5, 6]).await;
        assert_eq!(
            search(&engine, query, false).await,
            ids(&[0, 1, 2, 3, 4, 5, 6])
        );
        assert_eq!(search(&engine, query, true).await, ids(&[2, 5, 6]));
    }
}

#[tokio::test]
async fn several_segments_give_as_many_hits_as_asked_for() {
    let queries = random_vectors(320).split_off(300);
    for metric in METRICS {
        let engine = engine(metric, &random_vectors(300), 6, &[]).await;
        for query in &queries {
            assert_eq!(
                search(&engine, query, false).await.len(),
                LIMIT,
                "{metric:?}"
            );
        }
    }
}

/// The documents nearest to the query are deleted, but not so many that the
/// commit rewrites the segment without them.
#[tokio::test]
async fn deleted_documents_do_not_take_the_place_of_hits() {
    let documents = random_vectors(301);
    let (query, documents) = documents.split_last().unwrap();
    for metric in METRICS {
        let engine = engine(metric, documents, 1, &[]).await;
        let nearest = by_distance(metric, documents, query);
        let (deleted, others) = nearest.split_at(60);
        for i in deleted {
            engine.delete_documents(&i.to_string()).await.unwrap();
        }
        engine.commit().await.unwrap();

        let hits = search(&engine, query, false).await;
        assert_eq!(hits.len(), LIMIT, "{metric:?}");
        assert!(hits.is_subset(&ids(others)), "{metric:?}: {hits:?}");
    }
}

/// Whether the filter allows documents all over the segment, or only those
/// far from the query.
#[tokio::test]
async fn documents_that_the_filter_excludes_do_not_take_the_place_of_hits() {
    let documents = random_vectors(1_001);
    let (query, documents) = documents.split_last().unwrap();
    for metric in METRICS {
        let nearest = by_distance(metric, documents, query);
        let every = |n: usize| nearest.iter().copied().step_by(n).collect::<Vec<_>>();
        for (name, allowed) in [
            ("one in 10", every(10)),
            ("one in 100", every(100)),
            ("the farthest 500", nearest[500..].to_vec()),
            ("the farthest 60", nearest[940..].to_vec()),
        ] {
            let engine = engine(metric, documents, 1, &allowed).await;
            let hits = search(&engine, query, true).await;
            assert_eq!(hits.len(), LIMIT, "{metric:?}, {name}");
            assert!(
                hits.is_subset(&ids(&allowed)),
                "{metric:?}, {name}: {hits:?}"
            );
        }
    }
}
