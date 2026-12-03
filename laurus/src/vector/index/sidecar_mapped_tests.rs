//! The f32 rerank sidecar of a `Lazy` segment, read in place from its
//! mapped file (Issue #1853).
//!
//! Each test writes segments with `rerank_storage: Some(F32)` to disk and
//! opens them with mmap (`Lazy`, the sidecar's rows read in place) and with
//! buffered I/O (`Eager`, the sidecar copied to the heap). The rerank stage
//! must score the same bytes either way, so every reranked result must
//! match bit for bit. A searcher's warmup must fault the mapped sidecar in
//! (Issue #663).

use std::sync::Arc;

use tempfile::TempDir;

use crate::error::Result;
use crate::vector::core::distance::DistanceMetric;
use crate::vector::core::rerank::RerankStorageKind;
use crate::vector::core::vector::Vector;
use crate::vector::index::VectorIndex;
use crate::vector::index::config::{FlatIndexConfig, HnswIndexConfig, IvfIndexConfig};
use crate::vector::index::flat::FlatIndex;
use crate::vector::index::flat::reader::FlatVectorIndexReader;
use crate::vector::index::hnsw::HnswIndex;
use crate::vector::index::hnsw::reader::HnswIndexReader;
use crate::vector::index::ivf::IvfIndex;
use crate::vector::index::ivf::reader::IvfIndexReader;
use crate::vector::index::rerank_storage::RerankStoragePool;
use crate::vector::index::sq8_mapped_tests::{
    COUNT, FIELD, METRICS, assert_same_results, corpus, pool_of, queries, storages,
};
use crate::vector::reader::VectorIndexReader;
use crate::vector::search::searcher::{
    SCORE_BASIS_F32_RERANK, SCORE_BASIS_METADATA_KEY, VectorIndexQuery, VectorIndexSearcher,
};

const DIM: usize = 64;

/// The rerank sidecar pool of a reader of any of the three index types.
fn rerank_of(reader: &Arc<dyn VectorIndexReader>) -> Arc<RerankStoragePool> {
    let any = reader.as_any();
    let pool = if let Some(r) = any.downcast_ref::<HnswIndexReader>() {
        r.rerank_storage()
    } else if let Some(r) = any.downcast_ref::<FlatVectorIndexReader>() {
        r.rerank_storage()
    } else {
        any.downcast_ref::<IvfIndexReader>()
            .unwrap()
            .rerank_storage()
    };
    pool.expect("the segment has a rerank sidecar").clone()
}

/// The bits of `doc_id`'s sidecar row in `pool`.
fn row_bits(pool: &RerankStoragePool, doc_id: u64) -> Vec<u32> {
    let row = pool.get_f32_slice(doc_id, FIELD).expect("a sidecar row");
    row.iter().map(|v| v.to_bits()).collect()
}

/// The `Lazy` reader maps its sidecar and the `Eager` one copies it; both
/// hold the same rows, bit for bit. (The rows are the vectors as the
/// segment stores them, normalized where the metric does; that they are
/// the exact f32 values is checked by the merge test below.)
fn check_sidecars(lazy: &Arc<dyn VectorIndexReader>, eager: &Arc<dyn VectorIndexReader>) {
    let (lazy_pool, eager_pool) = (rerank_of(lazy), rerank_of(eager));
    assert!(lazy_pool.is_mapped(), "Lazy reads the sidecar in place");
    assert!(!eager_pool.is_mapped(), "Eager copies the sidecar");
    // One run of rows: only the run table is on the heap.
    assert_eq!(lazy_pool.heap_size(), 4 + 8 + 8);
    assert_eq!(eager_pool.heap_size(), COUNT as usize * DIM * 4);
    for doc_id in 0..COUNT {
        assert_eq!(
            row_bits(&lazy_pool, doc_id),
            row_bits(&eager_pool, doc_id),
            "doc {doc_id}"
        );
    }
}

/// Run every query with the rerank stage against both searchers, with and
/// without vectors, and check that the stage ran.
fn compare_reranked_searches(
    lazy: &dyn VectorIndexSearcher,
    eager: &dyn VectorIndexSearcher,
    what: &str,
) {
    for (q, query) in queries(DIM).into_iter().enumerate() {
        for include_vectors in [false, true] {
            let request = VectorIndexQuery::new(Vector::new(query.clone()))
                .top_k(10)
                .field_name(FIELD.to_string())
                .rerank_factor(3)
                .include_vectors(include_vectors);
            let l = lazy.search(&request).unwrap();
            let e = eager.search(&request).unwrap();
            let what = format!("{what} query {q} vectors {include_vectors}");
            for (mode, results) in [("Lazy", &l), ("Eager", &e)] {
                assert_eq!(
                    results
                        .query_metadata
                        .get(SCORE_BASIS_METADATA_KEY)
                        .map(String::as_str),
                    Some(SCORE_BASIS_F32_RERANK),
                    "{what}: {mode} reranked on the sidecar"
                );
            }
            assert_same_results(&l, &e, &what);
        }
    }
}

#[test]
fn a_lazy_sidecar_reranks_exactly_like_an_eager_one() -> Result<()> {
    for metric in METRICS {
        let what = |kind: &str| format!("{kind} {metric:?}");

        let dir = TempDir::new()?;
        let (lazy, eager) = storages(&dir);
        let config = FlatIndexConfig {
            dimension: DIM,
            distance_metric: metric,
            rerank_storage: Some(RerankStorageKind::F32),
            ..Default::default()
        };
        let index = FlatIndex::create(lazy, "sidecar_flat", config.clone())?;
        let mut writer = index.writer()?;
        writer.build(corpus(DIM))?;
        writer.finalize()?;
        writer.write()?;
        let eager_index = FlatIndex::open(eager, "sidecar_flat", config)?;
        check_sidecars(&index.reader()?, &eager_index.reader()?);
        compare_reranked_searches(
            index.searcher()?.as_ref(),
            eager_index.searcher()?.as_ref(),
            &what("flat"),
        );

        let dir = TempDir::new()?;
        let (lazy, eager) = storages(&dir);
        let config = IvfIndexConfig {
            dimension: DIM,
            distance_metric: metric,
            n_clusters: 6,
            n_probe: 3,
            rerank_storage: Some(RerankStorageKind::F32),
            ..Default::default()
        };
        let index = IvfIndex::create(lazy, "sidecar_ivf", config.clone())?;
        let mut writer = index.writer()?;
        writer.build(corpus(DIM))?;
        writer.finalize()?;
        writer.write()?;
        let eager_index = IvfIndex::open(eager, "sidecar_ivf", config)?;
        check_sidecars(&index.reader()?, &eager_index.reader()?);
        compare_reranked_searches(
            index.searcher()?.as_ref(),
            eager_index.searcher()?.as_ref(),
            &what("ivf"),
        );

        let dir = TempDir::new()?;
        let (lazy, eager) = storages(&dir);
        let config = HnswIndexConfig {
            dimension: DIM,
            distance_metric: metric,
            rerank_storage: Some(RerankStorageKind::F32),
            ..Default::default()
        };
        let index = HnswIndex::create(lazy, "sidecar_hnsw", config.clone())?;
        let mut writer = index.writer()?;
        writer.build(corpus(DIM))?;
        writer.finalize()?;
        writer.write()?;
        let eager_index = HnswIndex::open(eager, "sidecar_hnsw", config)?;
        let (lazy_reader, eager_reader) = (index.reader()?, eager_index.reader()?);
        check_sidecars(&lazy_reader, &eager_reader);
        // The HNSW reader counts the sidecar's heap with its rows' (#1853).
        for (mode, reader) in [("Lazy", &lazy_reader), ("Eager", &eager_reader)] {
            assert_eq!(
                reader.stats().memory_usage,
                pool_of(reader).heap_size() + rerank_of(reader).heap_size(),
                "{mode}: memory usage counts the rows and the sidecar"
            );
        }
        compare_reranked_searches(
            index.searcher()?.as_ref(),
            eager_index.searcher()?.as_ref(),
            &what("hnsw"),
        );
    }
    Ok(())
}

/// A reader keeps its sidecar's file mapped, so it keeps reading the rows
/// after a merge or a purge deletes the file (Issue #1488's lifetime
/// contract, now covering the sidecar). On Windows this relies on NTFS
/// letting a mapped file be deleted.
#[test]
fn a_lazy_reader_keeps_reading_its_sidecar_after_the_file_is_deleted() -> Result<()> {
    let dir = TempDir::new()?;
    let (lazy, _) = storages(&dir);
    let config = HnswIndexConfig {
        dimension: DIM,
        distance_metric: DistanceMetric::Cosine,
        rerank_storage: Some(RerankStorageKind::F32),
        ..Default::default()
    };
    let index = HnswIndex::create(lazy.clone(), "deleted", config)?;
    let mut writer = index.writer()?;
    writer.build(corpus(DIM))?;
    writer.finalize()?;
    writer.write()?;
    let reader = index.reader()?;
    let pool = rerank_of(&reader);
    assert!(pool.is_mapped());
    let before: Vec<Vec<u32>> = (0..COUNT).map(|doc_id| row_bits(&pool, doc_id)).collect();

    lazy.delete_file("deleted.hnsw.f32")?;
    assert!(!lazy.file_exists("deleted.hnsw.f32"));
    for doc_id in 0..COUNT {
        assert_eq!(
            row_bits(&pool, doc_id),
            before[doc_id as usize],
            "doc {doc_id}"
        );
    }
    Ok(())
}

/// A merge of `Lazy` segments reads the f32 rows from their mapped
/// sidecars, so the merged sidecar holds the exact values rather than the
/// `Scalar8Bit` rows decoded (Issues #795 and #1348).
#[test]
fn a_merge_of_lazy_segments_keeps_their_sidecars_exact() -> Result<()> {
    use crate::maintenance::deletion::DeletionBitmap;
    use crate::vector::index::flat::segment::merge_engine::MergeEngine;
    use crate::vector::index::flat::writer::FlatIndexWriter;
    use crate::vector::index::segment::manager::ManagedSegmentInfo;
    use crate::vector::writer::{VectorIndexWriter, VectorIndexWriterConfig};

    let dir = TempDir::new()?;
    let (lazy, eager) = storages(&dir);
    let config = FlatIndexConfig {
        dimension: 2,
        distance_metric: DistanceMetric::Euclidean,
        normalize_vectors: false,
        rerank_storage: Some(RerankStorageKind::F32),
        ..Default::default()
    };
    // Values that `Scalar8Bit` cannot hold exactly over [1, 50].
    let sources = [
        ("segment_0", vec![(1u64, 1.3f32), (2, 17.7)]),
        ("segment_1", vec![(3, 33.1), (4, 49.9)]),
    ];
    let mut segments = Vec::new();
    for (id, docs) in &sources {
        let mut writer = FlatIndexWriter::with_storage(
            config.clone(),
            VectorIndexWriterConfig::default(),
            *id,
            lazy.clone(),
        )?;
        let vectors = docs
            .iter()
            .map(|&(doc, x)| (doc, "v".to_string(), Vector::new(vec![x, 1.0])))
            .collect();
        writer.add_vectors(vectors)?;
        writer.finalize()?;
        writer.write()?;
        segments.push(ManagedSegmentInfo::new(
            id.to_string(),
            docs.len() as u64,
            0,
            1,
        ));
        let source = FlatVectorIndexReader::load(lazy.clone(), id, config.distance_metric)?;
        assert!(source.rerank_storage().unwrap().is_mapped(), "{id}");
    }

    let mut engine = MergeEngine::new(
        lazy.clone(),
        config.clone(),
        VectorIndexWriterConfig::default(),
    );
    engine.set_deletion_bitmap(Arc::new(DeletionBitmap::new(
        "index".to_string(),
        0,
        u64::MAX - 1,
    )));
    engine.merge_segments(segments, "segment_2".to_string())?;

    for storage in [lazy, eager] {
        let merged =
            FlatVectorIndexReader::load(storage.clone(), "segment_2", config.distance_metric)?;
        let pool = merged.rerank_storage().unwrap();
        for (_, docs) in &sources {
            for &(doc, x) in docs {
                assert_eq!(
                    pool.get_f32_slice(doc, "v"),
                    Some([x, 1.0].as_slice()),
                    "doc {doc}, mapped {}",
                    pool.is_mapped()
                );
            }
        }
    }
    Ok(())
}

/// Build one segment of `kind` (`"flat"`, `"ivf"` or `"hnsw"`) with an f32
/// sidecar in `dir`, and open a searcher on it with mmap (`Lazy`) and one
/// with buffered I/O (`Eager`).
fn lazy_and_eager_searchers(
    kind: &str,
    dir: &TempDir,
) -> Result<[Box<dyn VectorIndexSearcher>; 2]> {
    let (lazy, eager) = storages(dir);
    let rerank_storage = Some(RerankStorageKind::F32);
    let searchers = match kind {
        "flat" => {
            let config = FlatIndexConfig {
                dimension: DIM,
                rerank_storage,
                ..Default::default()
            };
            let index = FlatIndex::create(lazy, "warmup_flat", config.clone())?;
            let mut writer = index.writer()?;
            writer.build(corpus(DIM))?;
            writer.finalize()?;
            writer.write()?;
            let eager_index = FlatIndex::open(eager, "warmup_flat", config)?;
            [index.searcher()?, eager_index.searcher()?]
        }
        "ivf" => {
            let config = IvfIndexConfig {
                dimension: DIM,
                n_clusters: 6,
                n_probe: 3,
                rerank_storage,
                ..Default::default()
            };
            let index = IvfIndex::create(lazy, "warmup_ivf", config.clone())?;
            let mut writer = index.writer()?;
            writer.build(corpus(DIM))?;
            writer.finalize()?;
            writer.write()?;
            let eager_index = IvfIndex::open(eager, "warmup_ivf", config)?;
            [index.searcher()?, eager_index.searcher()?]
        }
        _ => {
            let config = HnswIndexConfig {
                dimension: DIM,
                rerank_storage,
                ..Default::default()
            };
            let index = HnswIndex::create(lazy, "warmup_hnsw", config.clone())?;
            let mut writer = index.writer()?;
            writer.build(corpus(DIM))?;
            writer.finalize()?;
            writer.write()?;
            let eager_index = HnswIndex::open(eager, "warmup_hnsw", config)?;
            [index.searcher()?, eager_index.searcher()?]
        }
    };
    Ok(searchers)
}

/// A searcher's warmup faults a `Lazy` segment's mapped sidecar in, and
/// before its rows, so that the rows every hop reads are the most recently
/// touched; an `Eager` segment has nothing mapped to touch (Issue #663).
#[test]
fn a_lazy_warmup_touches_the_sidecar_before_the_rows() -> Result<()> {
    use crate::vector::index::storage::warmup_calls::{self, Touched};

    for kind in ["flat", "ivf", "hnsw"] {
        // Declared before the searchers, so the mapped files are dropped first.
        let dir = TempDir::new()?;
        let [mut lazy, mut eager] = lazy_and_eager_searchers(kind, &dir)?;

        let before = warmup_calls::on_this_thread();
        lazy.warmup()?;
        assert_eq!(
            warmup_calls::since(before),
            [Touched::Sidecar, Touched::Rows],
            "{kind}: Lazy warms the sidecar, then the rows"
        );

        let before = warmup_calls::on_this_thread();
        eager.warmup()?;
        assert_eq!(
            warmup_calls::since(before),
            Vec::<Touched>::new(),
            "{kind}: Eager has nothing mapped"
        );
    }
    Ok(())
}
