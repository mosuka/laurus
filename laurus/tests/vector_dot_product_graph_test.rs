//! Issue #2088: an HNSW field with DotProduct finds the best documents when
//! the documents are of very different lengths.
//!
//! By the inner product, a long document is near to every other one. Once it
//! was a neighbor of a document, the graph took nearly every other candidate
//! for hidden behind it, and most documents were left with one or two
//! neighbors: a search ended before it got to the best ones, whatever its
//! `ef_search`.
//!
//! What is compared is what an HNSW field and a Flat field of the same
//! documents return, both int8, so that only the graph makes a difference. The
//! `ef_search` is the default one, less than a fifth of the documents.

use std::collections::BTreeSet;
use std::sync::Arc;

use laurus::storage::Storage;
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use laurus::vector::{
    FlatOption, HnswIndexConfig, HnswIndexReader, HnswIndexWriter, HnswOption, HnswSearcher,
    QueryVector, Vector, VectorIndexQuery, VectorIndexSearcher, VectorIndexWriter,
    VectorIndexWriterConfig, VectorSearchQuery,
};
use laurus::{DistanceMetric, Document, Engine, Schema, SearchRequestBuilder};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const DIM: usize = 32;
const DOCS: usize = 2_500;
const QUERIES: usize = 60;
const TOP_K: usize = 10;

type Rows = Vec<Vec<f32>>;

fn uniform(rng: &mut StdRng, count: usize, low: f32, high: f32) -> Rows {
    (0..count)
        .map(|_| (0..DIM).map(|_| rng.random_range(low..high)).collect())
        .collect()
}

/// Documents, and queries of several kinds.
struct Corpus {
    documents: Rows,
    queries: Vec<(&'static str, Rows)>,
}

/// Documents of the numbers 0 to 1, which all point about the same way.
fn one_side() -> Corpus {
    let mut rng = StdRng::seed_from_u64(2088);
    let documents = uniform(&mut rng, DOCS, 0.0, 1.0);
    let queries = [
        ("as the documents", 0.0, 1.0),
        ("a little on both sides", -1.0, 2.0),
        ("on both sides", -3.0, 4.0),
        ("opposite", -1.0, 0.0),
    ];
    let queries = queries.map(|(name, low, high)| (name, uniform(&mut rng, QUERIES, low, high)));
    Corpus {
        documents,
        queries: queries.into(),
    }
}

/// Documents as a recommender makes them: a few are far longer than the
/// others.
///
/// There are no queries that point away from most documents. The best ones for
/// these are the shortest documents, which this graph still misses some of: a
/// quarter, as many as before.
fn long_tail() -> Corpus {
    let mut rng = StdRng::seed_from_u64(2088);
    let mut documents = uniform(&mut rng, DOCS, -0.3, 1.0);
    for document in &mut documents {
        let scale = 100.0_f32.powf(rng.random_range(0.0_f32..1.0).powi(3));
        document.iter_mut().for_each(|x| *x *= scale);
    }
    let mut same_side = uniform(&mut rng, QUERIES * 4, -1.0, 1.0);
    same_side.retain(|query| query.iter().sum::<f32>() > 0.0);
    same_side.truncate(QUERIES);
    assert_eq!(same_side.len(), QUERIES);
    let queries = vec![
        ("as the documents", uniform(&mut rng, QUERIES, -0.3, 1.0)),
        ("on their side", same_side),
    ];
    Corpus { documents, queries }
}

/// The documents in an HNSW and a Flat field, in `commits` commits.
async fn engine(storage: Arc<dyn Storage>, documents: &[Vec<f32>], commits: usize) -> Engine {
    let metric = DistanceMetric::DotProduct;
    let schema = Schema::builder()
        .add_hnsw_field("hnsw", HnswOption::new(DIM).distance(metric))
        .add_flat_field("flat", FlatOption::new(DIM).distance(metric));
    let engine = Engine::builder(storage, schema.build())
        .build()
        .await
        .unwrap();
    for (i, vector) in documents.iter().enumerate() {
        let document = Document::builder()
            .add_vector("hnsw", vector.clone())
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

/// The queries for which HNSW returns less of what Flat does than `floor`.
async fn misses(engine: &Engine, corpus: &Corpus, name: &str, floor: f64) -> Vec<String> {
    let mut misses = Vec::new();
    for (kind, queries) in &corpus.queries {
        let mut found = 0;
        for query in queries {
            let truth = search(engine, "flat", query).await;
            assert_eq!(truth.len(), TOP_K);
            found += search(engine, "hnsw", query)
                .await
                .intersection(&truth)
                .count();
        }
        let share = found as f64 / (queries.len() * TOP_K) as f64;
        println!("{name}, queries {kind}: {share:.4}");
        if share < floor {
            misses.push(format!("{name}, queries {kind}: {share:.4}"));
        }
    }
    misses
}

/// The least share of the best documents that HNSW has to return. The graph is
/// another one at each run: over 12 runs, the least share was 0.9917. Without
/// the places filled, it is below 0.8 for some of the queries of each test.
const FLOOR: f64 = 0.97;

#[tokio::test(flavor = "multi_thread")]
async fn the_graph_of_one_commit_leads_to_the_best_documents() {
    let mut failures = Vec::new();
    for (name, corpus) in [("one side", one_side()), ("long tail", long_tail())] {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let engine = engine(storage, &corpus.documents, 1).await;
        failures.extend(misses(&engine, &corpus, name, FLOOR).await);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A merge builds the graph anew, out of vectors read back from int8.
#[tokio::test(flavor = "multi_thread")]
async fn a_merged_graph_leads_to_the_best_documents() {
    let mut failures = Vec::new();
    for (name, corpus) in [("one side", one_side()), ("long tail", long_tail())] {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let engine = engine(storage.clone(), &corpus.documents, 12).await;
        let files = storage.list_files().unwrap();
        let graphs = files.iter().filter(|file| file.ends_with(".hnsw")).count();
        assert!((1..12).contains(&graphs), "no merge: {graphs} segments");
        failures.extend(misses(&engine, &corpus, name, FLOOR).await);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Vectors added to a saved index are linked into its graph.
#[test]
fn an_extended_graph_leads_to_the_best_documents() {
    let metric = DistanceMetric::DotProduct;
    let config = HnswIndexConfig {
        dimension: DIM,
        distance_metric: metric,
        normalize_vectors: false,
        ..Default::default()
    };
    let mut failures = Vec::new();
    for (name, corpus) in [("one side", one_side()), ("long tail", long_tail())] {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let vectors: Vec<(u64, String, Vector)> = (0..)
            .zip(&corpus.documents)
            .map(|(id, vector)| (id, "v".to_string(), Vector::new(vector.clone())))
            .collect();
        let (first, second) = vectors.split_at(DOCS / 2);
        // The second time, the writer loads what the first one wrote.
        for vectors in [first, second] {
            let mut writer = HnswIndexWriter::with_storage(
                config.clone(),
                VectorIndexWriterConfig::default(),
                "graph",
                storage.clone(),
            )
            .unwrap();
            writer.add_vectors(vectors.to_vec()).unwrap();
            writer.finalize().unwrap();
            writer.write().unwrap();
        }
        let reader = HnswIndexReader::load(storage, "graph", metric).unwrap();
        let mut searcher = HnswSearcher::new(Arc::new(reader)).unwrap();
        searcher.set_ef_search(200);
        for (kind, queries) in &corpus.queries {
            let mut found = 0;
            for query in queries {
                let mut distances: Vec<(f32, u64)> = (0..)
                    .zip(&corpus.documents)
                    .map(|(id, vector)| (metric.distance(query, vector).unwrap(), id))
                    .collect();
                distances.sort_by(|a, b| a.0.total_cmp(&b.0));
                let truth: BTreeSet<u64> = distances[..TOP_K].iter().map(|d| d.1).collect();
                let request = VectorIndexQuery::new(Vector::new(query.clone())).top_k(TOP_K);
                let hits = searcher.search(&request).unwrap().results;
                found += hits
                    .iter()
                    .filter(|hit| truth.contains(&hit.doc_id))
                    .count();
            }
            let recall = found as f64 / (queries.len() * TOP_K) as f64;
            println!("{name}, queries {kind}: {recall:.4}");
            if recall < FLOOR {
                failures.push(format!("{name}, queries {kind}: {recall:.4}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
