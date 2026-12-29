//! Regression test for #1238 — a parallel HNSW build must match a serial build.
//!
//! The parallel phase of `build_hnsw_graph` used to hand each rayon thread a
//! contiguous range of the sorted doc ids, so each thread grew its own
//! insertion front. On a corpus whose doc id order follows position in vector
//! space, the layer-0 graph then split into large components at the fronts'
//! boundaries (the #868 connectivity repair kept every node reachable, but
//! through a single edge per component), and which boundaries split depended
//! on thread interleaving. On this test's corpus, 4-thread builds scored a
//! mean self-recall@10 of 0.978 (minimum 0.899) against a serial 0.998, and
//! 39 of 40 builds scored below 0.99. Workers now claim the new nodes in input
//! order, 16 at a time, and 4-thread builds score 0.997 or more. Issue #1241's
//! diversity heuristic for `select_neighbors`/`prune_neighbors` (replacing
//! plain nearest-first selection) kept this corpus at the same level: 20
//! local 4-thread builds ranged 0.9980-0.9988 (serial 0.9988). Since Issue
//! #2102 inserts the nodes of the upper layers first, 20 local builds each on
//! 1 and on 4 threads scored 1.0000.
//!
//! The gate is **self-recall@10**: query each node with its own vector and
//! check it appears in its own top-10.

use std::sync::Arc;

use laurus::storage::file::{FileStorage, FileStorageConfig};
use laurus::vector::index::hnsw::searcher::HnswSearcher;
use laurus::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};
use laurus::vector::{
    DistanceMetric, HnswIndexConfig, HnswIndexReader, HnswIndexWriter, Vector, VectorIndexWriter,
    VectorIndexWriterConfig,
};
use tempfile::tempdir;

/// Number of nodes in the corpus.
const N: u64 = 5000;

/// Worker threads for the parallel builds. Fixed rather than taken from the
/// machine, so the test exercises real concurrency on every runner.
const THREADS: usize = 4;

/// Independent parallel builds; every one must pass.
const TRIALS: usize = 3;

/// Lowest acceptable self-recall@10 for a single parallel build. The
/// batch-order fix's (#1238) minimum over 20 local 4-thread builds was
/// 0.9974; with the #1241 diversity heuristic on top, 20 local 4-thread
/// builds ranged 0.9980-0.9988. The old contiguous-range split scored below
/// this threshold in 39 of 40 builds.
const MIN_SELF_RECALL: f32 = 0.99;

/// A smooth curve parameterized by doc id, so doc id order follows position
/// in vector space (the same corpus as `hnsw_coldstart_recall_test`).
fn doc_vec(i: u64) -> Vector {
    let mut v = vec![0.0f32; 16];
    let t = i as f32 * 0.001;
    v[0] = t.cos();
    v[1] = t.sin();
    v[2] = (t * 2.0).cos();
    v[3] = (t * 3.0).sin();
    Vector::new(v)
}

fn config() -> HnswIndexConfig {
    HnswIndexConfig {
        dimension: 16,
        m: 16,
        ef_construction: 100,
        normalize_vectors: false,
        distance_metric: DistanceMetric::Cosine,
        ..Default::default()
    }
}

/// Run `f` on a dedicated rayon pool with `threads` threads.
fn on_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("failed to build a rayon pool")
        .install(f)
}

/// Build of the whole corpus with `parallel_build` on. For a `base` above 0,
/// its first `base` vectors are built alone, and the others are appended to
/// that graph. The doc ids begin at `first_id`.
fn build(path: &std::path::Path, name: &str, first_id: u64, base: u64) {
    let storage = Arc::new(FileStorage::new(path, FileStorageConfig::new(path)).unwrap());
    for part in [0..base, base..N] {
        if part.is_empty() {
            continue;
        }
        let writer_config = VectorIndexWriterConfig {
            parallel_build: true,
            ..Default::default()
        };
        let mut w =
            HnswIndexWriter::with_storage(config(), writer_config, name, storage.clone()).unwrap();
        let v: Vec<_> = part
            .map(|i| (first_id + i, "v".to_string(), doc_vec(i)))
            .collect();
        w.add_vectors(v).unwrap();
        w.finalize().unwrap();
        w.write().unwrap();
    }
}

/// Fraction of the vectors that appear in their own top-10.
fn self_recall_at_10(path: &std::path::Path, name: &str, first_id: u64) -> f32 {
    let storage = Arc::new(FileStorage::new(path, FileStorageConfig::new(path)).unwrap());
    let reader = HnswIndexReader::load(storage, name, DistanceMetric::Cosine).unwrap();
    let mut searcher = HnswSearcher::new(Arc::new(reader)).unwrap();
    searcher.set_ef_search(200);
    let mut hits = 0u64;
    for id in 0..N {
        let req = VectorIndexQuery::new(doc_vec(id))
            .top_k(10)
            .field_name("v".to_string());
        if searcher
            .search(&req)
            .unwrap()
            .results
            .iter()
            .any(|r| r.doc_id == first_id + id)
        {
            hits += 1;
        }
    }
    hits as f32 / N as f32
}

/// #1238: every 4-thread build of a corpus inserted in spatial order must
/// reach serial-build quality.
///
/// Each build is an independent draw from the thread-interleaving
/// distribution, so the test asserts on every trial rather than the best
/// one: the old per-thread ranges scored below the threshold in 39 of 40
/// builds, so any trial catches that regression.
#[test]
fn parallel_build_recall_matches_serial_build() {
    let serial_dir = tempdir().unwrap();
    on_pool(1, || build(serial_dir.path(), "serial", 0, 0));
    let serial = self_recall_at_10(serial_dir.path(), "serial", 0);
    assert!(
        serial >= MIN_SELF_RECALL,
        "serial build self-recall@10 should be high, got {serial:.4}"
    );

    for trial in 0..TRIALS {
        let dir = tempdir().unwrap();
        on_pool(THREADS, || build(dir.path(), "parallel", 0, 0));
        let parallel = self_recall_at_10(dir.path(), "parallel", 0);
        assert!(
            parallel >= MIN_SELF_RECALL,
            "trial {trial}: {THREADS}-thread build self-recall@10 ({parallel:.4}) must be at \
             least {MIN_SELF_RECALL} (serial build: {serial:.4}) (#1238)",
        );
    }
}

/// The layer of a node depends on its doc id, so the same corpus under other
/// ids is a build with other layers.
const LAYOUTS: u64 = 8;

/// The layouts whose build has a self-recall@10 below [`MIN_SELF_RECALL`].
/// Each build runs on 1 thread, so it gives the same graph every time.
fn low_layouts(base: u64) -> Vec<String> {
    let recalls: Vec<f32> = std::thread::scope(|scope| {
        let builds: Vec<_> = (0..LAYOUTS)
            .map(|layout| {
                scope.spawn(move || {
                    let dir = tempdir().unwrap();
                    let first_id = layout * N;
                    on_pool(1, || build(dir.path(), "layout", first_id, base));
                    self_recall_at_10(dir.path(), "layout", first_id)
                })
            })
            .collect();
        builds.into_iter().map(|b| b.join().unwrap()).collect()
    });
    recalls
        .iter()
        .enumerate()
        .filter(|(_, recall)| **recall < MIN_SELF_RECALL)
        .map(|(layout, recall)| format!("layout {layout}: {recall:.4}"))
        .collect()
}

/// #2102: a graph over vectors in spatial order finds all of them, whichever
/// nodes are on the upper layers.
#[test]
fn every_layout_of_the_layers_reaches_the_whole_curve() {
    let low = low_layouts(0);
    assert!(low.is_empty(), "{low:?}");
}

/// The same for nodes that are appended to a graph.
#[test]
fn every_layout_of_the_layers_reaches_the_whole_curve_after_an_append() {
    let low = low_layouts(1000);
    assert!(low.is_empty(), "{low:?}");
}
