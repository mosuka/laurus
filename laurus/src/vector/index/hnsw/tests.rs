use crate::error::Result;
use crate::storage::StorageConfig;
use crate::storage::StorageFactory;
use crate::storage::memory::MemoryStorageConfig;
use crate::vector::core::distance::DistanceMetric;
use crate::vector::core::rerank::RerankStorageKind;
use crate::vector::core::vector::Vector;
use crate::vector::index::VectorIndex;
use crate::vector::index::config::HnswIndexConfig;
use crate::vector::index::hnsw::HnswIndex;
use crate::vector::index::hnsw::reader::HnswIndexReader;
use crate::vector::index::hnsw::writer::HnswIndexWriter;
use crate::vector::index::rerank_sidecar::read_sidecar;
use crate::vector::writer::{VectorIndexWriter, VectorIndexWriterConfig};
use std::sync::Arc;

#[test]
fn test_hnsw_integration() -> Result<()> {
    let storage_config = StorageConfig::Memory(MemoryStorageConfig::default());
    let storage = StorageFactory::create(storage_config)?;

    // HNSW Config
    let config = HnswIndexConfig {
        dimension: 3,
        m: 16,
        ef_construction: 100,
        distance_metric: DistanceMetric::Cosine,
        ..Default::default()
    };

    let index = HnswIndex::create(storage.clone(), "default_index", config.clone())?;
    let mut writer = index.writer()?;

    // Add vectors
    let vectors = vec![
        (1, "test".to_string(), Vector::new(vec![1.0, 0.0, 0.0])), // A
        (2, "test".to_string(), Vector::new(vec![0.0, 1.0, 0.0])), // B
        (3, "test".to_string(), Vector::new(vec![0.0, 0.0, 1.0])), // C
        (4, "test".to_string(), Vector::new(vec![0.707, 0.707, 0.0])), // Between A and B
    ];

    writer.build(vectors.clone())?;
    writer.finalize()?;
    // Note: commit is handled by VectorIndexWriter trait default which calls write("default_index")
    // Since we are using HnswIndexWriter directly via trait object or concrete?
    // index.writer() returns Box<dyn VectorIndexWriter>.
    writer.commit()?;

    // Read back
    let reader = index.reader()?;

    // Check graph loading
    use crate::vector::index::hnsw::reader::HnswIndexReader;
    let hnsw_reader = reader
        .as_any()
        .downcast_ref::<HnswIndexReader>()
        .expect("Should be HnswIndexReader");
    assert!(hnsw_reader.graph.is_some());

    // Search using Graph
    use crate::vector::index::hnsw::searcher::HnswSearcher;
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};

    let searcher = HnswSearcher::new(reader.clone())?;

    // Query close to A (1,0,0)
    let query = Vector::new(vec![0.9, 0.1, 0.0]);
    let request = VectorIndexQuery::new(query)
        .top_k(1)
        .field_name("test".to_string());

    let results = searcher.search(&request)?;

    assert_eq!(results.results.len(), 1);
    assert_eq!(results.results[0].doc_id, 1);

    // Stage 2 (Issue #481): rerank_factor against a Stage 1 segment
    // (no sidecar) must silently degrade to Stage 1 ranking — there
    // is no f32 information to recover, so returning an error would
    // be a worse experience than just returning the int8 ranking.
    let rerank_request = VectorIndexQuery::new(Vector::new(vec![0.9, 0.1, 0.0]))
        .top_k(1)
        .field_name("test".to_string())
        .rerank_factor(2);
    let degraded = searcher.search(&rerank_request)?;
    assert_eq!(degraded.results.len(), 1);
    assert_eq!(degraded.results[0].doc_id, 1);

    Ok(())
}

/// Issue #656: speculative two-hop prefetch lookahead must never change
/// search results — it only issues hardware prefetch hints (no
/// dereference, no mutation of `candidates`/`found`/`visited`). This test
/// uses a corpus large enough (300 points) that `ef_search`'s default of
/// 50 forces many heap pops in `search_graph`, giving `candidates.peek()`
/// real, varied data across many iterations, unlike `test_hnsw_integration`'s
/// 4-point corpus. `HnswIndexConfig::default()` (`Scalar8Bit` +
/// `InMemory`) is exactly the configuration that makes `prefetch_enabled`
/// true and exercises the new lookahead code in both the pristine branch
/// (plain query) and the bookkeeping branch (filtered query) below.
#[test]
fn two_hop_prefetch_lookahead_does_not_change_search_results() -> Result<()> {
    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let config = HnswIndexConfig {
        dimension: 3,
        m: 16,
        ef_construction: 100,
        distance_metric: DistanceMetric::Cosine,
        ..Default::default()
    };
    assert_eq!(
        config.quantization_method,
        crate::QuantizationMethod::Scalar8Bit,
        "this test relies on the default (Scalar8Bit + InMemory) exercising \
         prefetch_enabled = true"
    );

    let index = HnswIndex::create(storage.clone(), "default_index", config.clone())?;
    let mut writer = index.writer()?;

    // 300 points spread widely apart, plus one point placed very close to
    // the query -- far enough from every other point that the true nearest
    // neighbor is unambiguous regardless of the (randomized) graph build,
    // matching `test_hnsw_integration`'s own exact-match precedent above.
    let mut vectors = Vec::with_capacity(301);
    for i in 0..300u64 {
        let angle = i as f32;
        vectors.push((
            i,
            "test".to_string(),
            Vector::new(vec![angle.cos() * 100.0, angle.sin() * 100.0, i as f32]),
        ));
    }
    vectors.push((300, "test".to_string(), Vector::new(vec![0.9, 0.1, 0.0])));

    writer.build(vectors)?;
    writer.finalize()?;
    writer.commit()?;

    let reader = index.reader()?;
    use crate::vector::index::hnsw::searcher::HnswSearcher;
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};
    let searcher = HnswSearcher::new(reader.clone())?;

    let query = Vector::new(vec![0.9, 0.1, 0.0]);

    // Pristine branch (no filter): the planted near point must be found.
    let request = VectorIndexQuery::new(query.clone())
        .top_k(1)
        .field_name("test".to_string());
    let results = searcher.search(&request)?;
    assert_eq!(results.results.len(), 1);
    assert_eq!(results.results[0].doc_id, 300);

    // Bookkeeping branch (filter present): restrict the allow-set to a
    // sparse handful of ids, including the planted near point, so the
    // frontier must cross rejected candidates to reach it (#645
    // connectivity guarantee) -- this exercises `search_graph`'s other
    // branch with the same lookahead code active.
    use crate::vector::search::filter_set::FilterSet;
    use std::sync::Arc;
    let allow = FilterSet::from_doc_ids(&[5, 50, 150, 250, 300]);
    let filtered_request = VectorIndexQuery::new(query)
        .top_k(1)
        .field_name("test".to_string())
        .filter(Arc::new(allow));
    let filtered_results = searcher.search(&filtered_request)?;
    assert_eq!(filtered_results.results.len(), 1);
    assert_eq!(filtered_results.results[0].doc_id, 300);

    Ok(())
}

/// Issue #2123: the allowed documents are scored without the graph where
/// those in the range of the segment are no more than `ef_search`, however
/// many the filter allows in the other segments.
#[test]
fn counts_the_allowed_documents_in_the_range_of_the_segment() -> Result<()> {
    use crate::vector::index::hnsw::searcher::HnswSearcher;
    use crate::vector::search::filter_set::FilterSet;
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};

    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let config = HnswIndexConfig {
        dimension: 2,
        distance_metric: DistanceMetric::Euclidean,
        normalize_vectors: false,
        ..Default::default()
    };
    let index = HnswIndex::create(storage, "segment", config)?;
    let mut writer = index.writer()?;
    let place = |doc_id: u64| Vector::new(vec![doc_id as f32, 0.0]);
    let vectors = (1_000..1_300).map(|doc_id| (doc_id, "f".to_string(), place(doc_id)));
    writer.build(vectors.collect())?;
    writer.finalize()?;
    writer.commit()?;
    let searcher = HnswSearcher::new(index.reader()?)?;

    let in_segment = [1_005, 1_100, 1_299];
    let mut allowed: Vec<u64> = (0..1_000).chain(1_300..2_000).collect();
    for (allow_here, hits) in [(&in_segment[..], vec![1_299, 1_100, 1_005]), (&[], vec![])] {
        allowed.truncate(1_700);
        allowed.extend(allow_here);
        let mut request = VectorIndexQuery::new(place(1_299))
            .top_k(10)
            .field_name("f".to_string())
            .filter(Arc::new(FilterSet::from_doc_ids(&allowed)));
        request.params.ef_search = Some(10);
        let results = searcher.search(&request)?;
        let found: Vec<u64> = results.results.iter().map(|hit| hit.doc_id).collect();
        assert_eq!(found, hits);
        assert_eq!(results.candidates_examined, allow_here.len());
    }
    Ok(())
}

/// Issue #2123: where the allowed documents are scored without the graph, the
/// hits are the nearest of them, by the distances that each has when it alone
/// is allowed: whatever the vectors are stored as, whether or not the ids of
/// the segment have gaps, without the deleted documents, and with the least
/// doc ids first where the distances are the same.
#[test]
fn scoring_the_allowed_documents_finds_the_nearest_of_them() -> Result<()> {
    use crate::QuantizationMethod::{Float16, ProductQuantization, Scalar8Bit};
    use crate::maintenance::deletion::DeletionBitmap;
    use crate::vector::index::hnsw::searcher::HnswSearcher;
    use crate::vector::search::filter_set::FilterSet;
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};

    const NODES: u64 = 600;
    // Few places for many documents, so that many are at the same distance.
    let place = |nth: u64| {
        let digits = nth.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
        Vector::new((0..4).map(|d| ((digits >> (4 * d)) % 6) as f32).collect())
    };
    let query = Vector::new(vec![2.0, 3.0, 1.0, 4.0]);
    let exact = DistanceMetric::Euclidean;

    let pq = ProductQuantization { subvector_count: 2 };
    for (stored_as, rerank) in [
        (Scalar8Bit, None),
        (Scalar8Bit, Some(3)),
        (Float16, None),
        (pq, None),
    ] {
        for (id_step, deletes) in [(1, false), (1, true), (3, false), (3, true)] {
            let case = format!("{stored_as:?}, rerank {rerank:?}, {id_step}, {deletes}");
            let id = |nth: u64| 5_000 + nth * id_step;
            let storage =
                StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
            let config = HnswIndexConfig {
                dimension: 4,
                distance_metric: exact,
                normalize_vectors: false,
                quantization_method: stored_as,
                rerank_storage: rerank.map(|_| RerankStorageKind::F32),
                ..Default::default()
            };
            let mut writer = HnswIndexWriter::with_storage(
                config,
                VectorIndexWriterConfig::default(),
                "segment",
                Arc::clone(&storage),
            )?;
            let vectors = (0..NODES).map(|nth| (id(nth), "f".to_string(), place(nth)));
            writer.build(vectors.collect())?;
            writer.finalize()?;
            writer.write()?;
            let mut reader = HnswIndexReader::load(storage, "segment", exact)?;
            let deleted = |nth: u64| deletes && nth.is_multiple_of(7);
            if deletes {
                let bitmap = DeletionBitmap::new("segment".to_string(), id(0), id(NODES - 1));
                for nth in (0..NODES).filter(|&nth| deleted(nth)) {
                    bitmap.delete_document(id(nth))?;
                }
                reader.set_deletion_bitmap(Arc::new(bitmap));
            }
            let searcher = HnswSearcher::new(Arc::new(reader))?;
            let search = |allowed: &[u64], top_k: usize, rerank: Option<usize>| {
                let mut request = VectorIndexQuery::new(query.clone())
                    .top_k(top_k)
                    .field_name("f".to_string())
                    .filter(Arc::new(FilterSet::from_doc_ids(allowed)));
                request.params.ef_search = Some(top_k);
                request.params.rerank_factor = rerank;
                searcher.search(&request)
            };

            let taken = |nth: &u64| nth % 5 < 2;
            let mut expected: Vec<(f32, u64, f32)> = Vec::new();
            for nth in (0..NODES).filter(taken) {
                let alone = search(&[id(nth)], 1, None)?.results;
                assert_eq!(alone.len(), usize::from(!deleted(nth)), "{case}");
                for hit in alone {
                    let truth = exact.distance(&query.data, &place(nth).data)?;
                    assert!((hit.distance - truth).abs() < 0.1, "{case}: {nth}");
                    expected.push((hit.distance, hit.doc_id, truth));
                }
            }
            expected.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            if let Some(factor) = rerank {
                expected.truncate(10 * factor);
                expected.sort_by(|a, b| a.2.total_cmp(&b.2).then(a.1.cmp(&b.1)));
            }
            expected.truncate(10);
            let ties = expected.windows(2).filter(|w| w[0].0 == w[1].0);
            assert!(ties.count() > 2, "{case}: {expected:?}");

            // Also those that the segment does not hold: in its gaps, before
            // its first id and after its last one.
            let mut allowed: Vec<u64> = (0..NODES).filter(taken).map(id).collect();
            let here = allowed.len() + if id_step > 1 { 40 } else { 0 };
            if id_step > 1 {
                allowed.extend((0..40).map(|nth| id(nth * 9) + 1));
            }
            allowed.extend((0..2_000).chain(90_000..92_000));
            let results = search(&allowed, 10, rerank)?;
            let found: Vec<u64> = results.results.iter().map(|hit| hit.doc_id).collect();
            let nearest: Vec<u64> = expected.iter().map(|&(_, doc_id, _)| doc_id).collect();
            assert_eq!(found, nearest, "{case}");
            // Without the graph, which counts the nodes it visited.
            assert_eq!(results.candidates_examined, here, "{case}");
        }
    }
    Ok(())
}

/// Issue #2123: where the filter allows most documents, the graph is walked,
/// and the hits are still allowed and not deleted.
#[test]
fn a_filter_of_most_documents_walks_the_graph() -> Result<()> {
    use crate::maintenance::deletion::DeletionBitmap;
    use crate::vector::index::hnsw::searcher::HnswSearcher;
    use crate::vector::search::filter_set::FilterSet;
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};

    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let config = HnswIndexConfig {
        // Rows that are long enough for the walk to cost less.
        dimension: 32,
        distance_metric: DistanceMetric::Euclidean,
        normalize_vectors: false,
        quantization_method: crate::QuantizationMethod::Float16,
        ..Default::default()
    };
    let mut writer = HnswIndexWriter::with_storage(
        config,
        VectorIndexWriterConfig::default(),
        "segment",
        Arc::clone(&storage),
    )?;
    let place = |doc_id: u64| {
        let mut vector = vec![0.0; 32];
        (vector[0], vector[1]) = ((doc_id % 64) as f32, (doc_id / 64) as f32);
        Vector::new(vector)
    };
    let vectors = (0..4_096).map(|doc_id| (doc_id, "f".to_string(), place(doc_id)));
    writer.build(vectors.collect())?;
    writer.finalize()?;
    writer.write()?;
    let mut reader = HnswIndexReader::load(storage, "segment", DistanceMetric::Euclidean)?;
    let bitmap = DeletionBitmap::new("segment".to_string(), 0, 4_095);
    let deleted = |doc_id: u64| doc_id % 4 == 1;
    for doc_id in (0..4_096).filter(|&doc_id| deleted(doc_id)) {
        bitmap.delete_document(doc_id)?;
    }
    reader.set_deletion_bitmap(Arc::new(bitmap));
    let searcher = HnswSearcher::new(Arc::new(reader))?;

    let allowed: Vec<u64> = (0..4_096).filter(|doc_id| doc_id % 8 != 2).collect();
    let mut request = VectorIndexQuery::new(place(2_080))
        .top_k(10)
        .field_name("f".to_string())
        .filter(Arc::new(FilterSet::from_doc_ids(&allowed)));
    request.params.ef_search = Some(10);
    let results = searcher.search(&request)?;
    assert_eq!(results.results.len(), 10);
    for hit in &results.results {
        assert!(!deleted(hit.doc_id) && hit.doc_id % 8 != 2, "{hit:?}");
    }
    assert!(results.candidates_examined < 1_000, "{results:?}");
    Ok(())
}

/// Issue #2123: scoring the allowed documents without the graph stops at the
/// time limit, and a search that allows partial results keeps what it scored.
#[test]
fn scoring_the_allowed_documents_stops_at_the_time_limit() -> Result<()> {
    use std::time::Duration;

    use crate::engine::interrupt::{CancelFlag, Interrupt, Site, test_hooks};
    use crate::vector::index::hnsw::searcher::HnswSearcher;
    use crate::vector::search::filter_set::FilterSet;
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};

    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let config = HnswIndexConfig {
        dimension: 2,
        distance_metric: DistanceMetric::Euclidean,
        normalize_vectors: false,
        // Tells 600 places apart, which 8 bits do not.
        quantization_method: crate::QuantizationMethod::Float16,
        ..Default::default()
    };
    let index = HnswIndex::create(storage, "segment", config)?;
    let mut writer = index.writer()?;
    let place = |doc_id: u64| Vector::new(vec![doc_id as f32, 0.0]);
    let vectors = (0..600).map(|doc_id| (doc_id, "f".to_string(), place(doc_id)));
    writer.build(vectors.collect())?;
    writer.finalize()?;
    writer.commit()?;
    let searcher = HnswSearcher::new(index.reader()?)?;

    // The nearest documents have the greatest ids, and are scored last.
    let allowed: Vec<u64> = (0..600).collect();
    let mut request = VectorIndexQuery::new(place(1_000))
        .top_k(1)
        .field_name("f".to_string())
        .filter(Arc::new(FilterSet::from_doc_ids(&allowed)));
    request.params.ef_search = Some(600);
    // The checks are at the first document, and after 256 and 512.
    for (nth, scored) in [(1, 0), (2, 256), (3, 512), (4, 600)] {
        for partial in [true, false] {
            let flag = CancelFlag::new();
            let _armed = test_hooks::expire(&flag, Site::VectorScan, nth);
            let mut interrupt =
                Interrupt::after(Duration::from_secs(3600), "a limit").cancelled_by(&flag);
            if partial {
                interrupt = interrupt.for_partial_results();
            }
            let results = {
                let _entered = interrupt.enter();
                searcher.search(&request)
            };
            if scored < 600 && !partial {
                let err = results.unwrap_err();
                assert!(
                    matches!(err, crate::LaurusError::DeadlineExceeded(_)),
                    "{err}"
                );
                continue;
            }
            let results = results?;
            let found: Vec<u64> = results.results.iter().map(|hit| hit.doc_id).collect();
            let nearest: Vec<u64> = (0..scored as u64).last().into_iter().collect();
            assert_eq!(found, nearest, "check {nth}");
            assert_eq!(results.candidates_examined, scored, "check {nth}");
            let cut = interrupt.cut().and_then(|cut| cut.site);
            let expected = (scored < 600).then_some(Site::VectorScan);
            assert_eq!(cut, expected, "check {nth}");
        }
    }
    Ok(())
}

/// Issue #2123: where many allowed documents are scored, the nearest are kept
/// and the others dropped along the way, the least doc ids first where the
/// distances are the same.
#[test]
fn scoring_many_allowed_documents_keeps_the_nearest() -> Result<()> {
    use crate::vector::index::hnsw::searcher::HnswSearcher;
    use crate::vector::search::filter_set::FilterSet;
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};

    const NODES: u64 = 12_000;
    let config = HnswIndexConfig {
        dimension: 2,
        distance_metric: DistanceMetric::Euclidean,
        normalize_vectors: false,
        quantization_method: crate::QuantizationMethod::Float16,
        m: 4,
        ef_construction: 8,
        ..Default::default()
    };
    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let mut writer = HnswIndexWriter::with_storage(
        config,
        VectorIndexWriterConfig::default(),
        "segment",
        Arc::clone(&storage),
    )?;
    // Four documents at each place. Those with the greatest ids are at 0.
    let place = |doc_id: u64| ((NODES - 1 - doc_id) / 4) as f32;
    let vectors = (0..NODES).map(|id| (id, "f".to_string(), Vector::new(vec![place(id), 0.0])));
    writer.build(vectors.collect())?;
    writer.finalize()?;
    writer.write()?;
    let reader = HnswIndexReader::load(storage, "segment", DistanceMetric::Euclidean)?;
    let searcher = HnswSearcher::new(Arc::new(reader))?;

    let allowed: Vec<u64> = (0..NODES).filter(|doc_id| doc_id % 4 != 1).collect();
    // The nearest are scored last, first, and partly after the 4,096th, when
    // the others are dropped.
    for at in [0.0, place(0), place(5_300)] {
        let mut expected = allowed.clone();
        expected.sort_by(|&a, &b| {
            let distance = |doc_id| (place(doc_id) - at).abs();
            distance(a).total_cmp(&distance(b)).then(a.cmp(&b))
        });
        for ef in [10, 700] {
            let mut request = VectorIndexQuery::new(Vector::new(vec![at, 0.0]))
                .top_k(ef)
                .field_name("f".to_string())
                .filter(Arc::new(FilterSet::from_doc_ids(&allowed)));
            request.params.ef_search = Some(ef);
            let results = searcher.search(&request)?;
            let found: Vec<u64> = results.results.iter().map(|hit| hit.doc_id).collect();
            assert_eq!(found, expected[..ef], "at {at}, {ef}");
            assert_eq!(results.candidates_examined, allowed.len());
        }
    }
    Ok(())
}

/// The nodes of [`on_a_line`].
const ON_A_LINE: u64 = 2_048;

/// A searcher of [`ON_A_LINE`] documents on a line, whose ids are `id_step`
/// apart, in their order or, if `reversed`, with the greatest id at 0. Those at
/// the places of `deleted` are deleted. Returns the place of each id as well.
fn on_a_line(
    id_step: u64,
    reversed: bool,
    deleted: std::ops::Range<u64>,
) -> Result<(
    crate::vector::index::hnsw::searcher::HnswSearcher,
    impl Fn(u64) -> u64,
)> {
    use crate::maintenance::deletion::DeletionBitmap;
    use crate::vector::index::hnsw::searcher::HnswSearcher;

    let config = HnswIndexConfig {
        dimension: 32,
        distance_metric: DistanceMetric::Euclidean,
        normalize_vectors: false,
        // Tells the places apart, which 8 bits do not.
        quantization_method: crate::QuantizationMethod::Float16,
        ..Default::default()
    };
    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let mut writer = HnswIndexWriter::with_storage(
        config,
        VectorIndexWriterConfig::default(),
        "segment",
        Arc::clone(&storage),
    )?;
    let place = move |doc_id: u64| {
        let nth = doc_id / id_step;
        if reversed { ON_A_LINE - 1 - nth } else { nth }
    };
    let doc_ids = (0..ON_A_LINE).map(|nth| nth * id_step);
    let vectors = doc_ids
        .clone()
        .map(|doc_id| (doc_id, "f".to_string(), line_at(place(doc_id))));
    writer.build(vectors.collect())?;
    writer.finalize()?;
    writer.write()?;
    let mut reader = HnswIndexReader::load(storage, "segment", DistanceMetric::Euclidean)?;
    if !deleted.is_empty() {
        let bitmap = DeletionBitmap::new("segment".to_string(), 0, ON_A_LINE * id_step - 1);
        for doc_id in doc_ids.filter(|&doc_id| deleted.contains(&place(doc_id))) {
            bitmap.delete_document(doc_id)?;
        }
        reader.set_deletion_bitmap(Arc::new(bitmap));
    }
    Ok((HnswSearcher::new(Arc::new(reader))?, place))
}

/// The vector at a place of [`on_a_line`].
fn line_at(place: u64) -> Vector {
    let mut vector = vec![0.0; 32];
    vector[0] = place as f32;
    Vector::new(vector)
}

/// Issue #2138: where the nearest 600 documents are filtered out, deleted or
/// both, a walk reaches its limit among them. The hits are the nearest of the
/// others, and no document is counted twice.
#[test]
fn a_walk_that_reaches_its_limit_returns_the_nearest_documents() -> Result<()> {
    use crate::vector::search::filter_set::FilterSet;
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};

    const LEFT_OUT: u64 = 600;
    for (filtered, deleted) in [(LEFT_OUT, 0), (0, LEFT_OUT), (200, LEFT_OUT)] {
        // The nearest documents are scored first, or last.
        for reversed in [false, true] {
            let case = format!("{filtered} filtered, {deleted} deleted, reversed: {reversed}");
            let (searcher, place) = on_a_line(1, reversed, 0..deleted)?;
            let mut request = VectorIndexQuery::new(line_at(0))
                .top_k(10)
                .field_name("f".to_string());
            // All allowed documents, and the others that the walk visited.
            let mut least = ON_A_LINE;
            if filtered > 0 {
                let ids: Vec<u64> = (0..ON_A_LINE).filter(|&id| place(id) >= filtered).collect();
                least = ids.len() as u64 + 1;
                request = request.filter(Arc::new(FilterSet::from_doc_ids(&ids)));
            }
            request.params.ef_search = Some(10);
            let results = searcher.search(&request)?;
            let found: Vec<u64> = results
                .results
                .iter()
                .map(|hit| place(hit.doc_id))
                .collect();
            let nearest: Vec<u64> = (LEFT_OUT..LEFT_OUT + 10).collect();
            assert_eq!(found, nearest, "{case}");
            let examined = results.candidates_examined as u64;
            assert!(
                (least..=ON_A_LINE).contains(&examined),
                "{case}: {examined}"
            );
        }
    }
    Ok(())
}

/// Issue #2138: a segment of which most documents are deleted is not walked,
/// however many the filter allows, and one without a live document is skipped.
#[test]
fn a_mostly_deleted_segment_is_not_walked() -> Result<()> {
    use crate::vector::search::filter_set::FilterSet;
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};

    let filter = Arc::new(FilterSet::from_doc_ids(
        &(200..ON_A_LINE).collect::<Vec<_>>(),
    ));
    for (deleted, scored) in [(1_600, ON_A_LINE), (ON_A_LINE, 0)] {
        let (searcher, _) = on_a_line(1, false, 0..deleted)?;
        let mut request = VectorIndexQuery::new(line_at(0))
            .top_k(10)
            .field_name("f".to_string());
        request.params.ef_search = Some(10);
        let filtered = request.clone().filter(Arc::clone(&filter));
        for (request, scored) in [(request, scored), (filtered, scored.saturating_sub(200))] {
            let results = searcher.search(&request)?;
            let found: Vec<u64> = results.results.iter().map(|hit| hit.doc_id).collect();
            let nearest: Vec<u64> = (deleted..ON_A_LINE).take(10).collect();
            assert_eq!(found, nearest, "{deleted} deleted");
            // A walk also visits documents that the filter leaves out.
            assert_eq!(
                results.candidates_examined as u64, scored,
                "{deleted} deleted"
            );
        }
    }
    Ok(())
}

/// Issue #2138: a segment whose ids have gaps, as after a merge that left
/// documents out, is not walked either where nearly all documents are deleted.
/// The deletions among its ids do not tell that, but a sample does.
#[test]
fn a_mostly_deleted_segment_with_gaps_is_not_walked() -> Result<()> {
    use crate::engine::interrupt::{CancelFlag, Interrupt, Site, test_hooks};
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};

    for (deleted, walks) in [(0, true), (512, true), (2_040, false), (ON_A_LINE, false)] {
        let (searcher, place) = on_a_line(2, false, 0..deleted)?;
        let mut request = VectorIndexQuery::new(line_at(0))
            .top_k(10)
            .field_name("f".to_string());
        request.params.ef_search = Some(10);
        let flag = CancelFlag::new();
        let armed = test_hooks::arm(&flag, Some(Site::Hnsw));
        let interrupt = Interrupt::never().cancelled_by(&flag);
        let results = {
            let _entered = interrupt.enter();
            searcher.search(&request)
        };
        assert_eq!(armed.stops() == [Site::Hnsw], walks, "{deleted} deleted");
        if !walks {
            let found = results?.results;
            let found: Vec<u64> = found.iter().map(|hit| place(hit.doc_id)).collect();
            let nearest: Vec<u64> = (deleted..ON_A_LINE).take(10).collect();
            assert_eq!(found, nearest, "{deleted} deleted");
        }
    }
    Ok(())
}

/// Issue #2138: where a filter allows more ids in the range of a segment than
/// the segment holds, as in a field that few documents have, the search goes
/// through the documents of the segment, and not through those of the filter.
#[test]
fn a_filter_of_documents_elsewhere_costs_nothing() -> Result<()> {
    use crate::vector::search::filter_set::FilterSet;
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};

    const ID_STEP: u64 = 20;
    let (searcher, place) = on_a_line(ID_STEP, false, 0..100)?;
    // All ids but those of the nearest 300 documents and of every 3rd one.
    let allows =
        |id: u64| !id.is_multiple_of(ID_STEP) || (place(id) >= 300 && !place(id).is_multiple_of(3));
    let ids: Vec<u64> = (0..ON_A_LINE * ID_STEP).filter(|&id| allows(id)).collect();
    let nearest: Vec<u64> = (300..).filter(|place| place % 3 != 0).take(10).collect();
    let filter = Arc::new(FilterSet::from_doc_ids(&ids));
    // Scored directly, and after a walk that reaches its limit.
    for ef_search in [800, 10] {
        let mut request = VectorIndexQuery::new(line_at(0))
            .top_k(10)
            .field_name("f".to_string())
            .filter(Arc::clone(&filter));
        request.params.ef_search = Some(ef_search);
        let results = searcher.search(&request)?;
        let found: Vec<u64> = results
            .results
            .iter()
            .map(|hit| place(hit.doc_id))
            .collect();
        assert_eq!(found, nearest, "{ef_search}");
        assert!(
            results.candidates_examined as u64 <= ON_A_LINE,
            "{ef_search}: {}",
            results.candidates_examined
        );
    }
    Ok(())
}

/// Issue #2138: in a field that few documents have, a filter allows many more
/// ids in the range of a segment than the segment holds. Where it allows few of
/// those that the segment holds, they are scored directly.
#[test]
fn a_filter_of_few_documents_with_the_field_is_not_walked() -> Result<()> {
    use crate::engine::interrupt::{CancelFlag, Interrupt, Site, test_hooks};
    use crate::vector::search::filter_set::FilterSet;
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};

    const ID_STEP: u64 = 10;
    for (one_in, deleted, walks) in [(1, 0, true), (20, 0, false), (1, 2_040, false)] {
        let (searcher, place) = on_a_line(ID_STEP, false, 0..deleted)?;
        // Of the documents with the field, and of 10% of the others.
        let allows = |id: u64| match id % ID_STEP {
            0 => place(id).is_multiple_of(one_in),
            other => other == 1,
        };
        let ids: Vec<u64> = (0..ON_A_LINE * ID_STEP).filter(|&id| allows(id)).collect();
        assert!(ids.len() as u64 >= ON_A_LINE);
        let mut request = VectorIndexQuery::new(line_at(0))
            .top_k(5)
            .field_name("f".to_string())
            .filter(Arc::new(FilterSet::from_doc_ids(&ids)));
        request.params.ef_search = Some(10);
        let case = format!("one in {one_in}, {deleted} deleted");
        let flag = CancelFlag::new();
        let armed = test_hooks::arm(&flag, Some(Site::Hnsw));
        let interrupt = Interrupt::never().cancelled_by(&flag);
        let results = {
            let _entered = interrupt.enter();
            searcher.search(&request)
        };
        assert_eq!(armed.stops() == [Site::Hnsw], walks, "{case}");
        if !walks {
            let found = results?.results;
            let found: Vec<u64> = found.iter().map(|hit| place(hit.doc_id)).collect();
            let places = (deleted..ON_A_LINE).filter(|place| place.is_multiple_of(one_in));
            assert_eq!(found, places.take(5).collect::<Vec<_>>(), "{case}");
        }
    }
    Ok(())
}

/// Issue #2138: a walk that the time limit stops does not go on to score the
/// documents that it left, and where the limit is reached while those are
/// scored, a search that allows partial results keeps what the walk found. A
/// cancellation stops both.
#[test]
fn the_time_limit_stops_a_walk_and_the_scoring_after_it() -> Result<()> {
    use std::time::Duration;

    use crate::engine::interrupt::{CancelFlag, Interrupt, Site, test_hooks};
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};

    // Only the nearest 5 documents are left near the query.
    let (searcher, place) = on_a_line(1, false, 5..600)?;
    let mut request = VectorIndexQuery::new(line_at(0))
        .top_k(10)
        .field_name("f".to_string());
    request.params.ef_search = Some(10);
    // What a walk visits, at most, when it may visit 1,453 * 64 / 448 nodes,
    // and takes the 32 neighbours of the last one.
    let walked = 207 + 32;
    for (site, nth, most) in [
        (Site::Hnsw, 1, 1),
        (Site::VectorScan, 1, walked),
        (Site::VectorScan, 2, walked + 256),
    ] {
        for partial in [true, false] {
            let case = format!("{site:?} {nth}, partial: {partial}");
            let flag = CancelFlag::new();
            // Nothing else stops the search.
            let _armed = test_hooks::expire_only(&flag, site, nth);
            let mut interrupt =
                Interrupt::after(Duration::from_secs(3600), "a limit").cancelled_by(&flag);
            if partial {
                interrupt = interrupt.for_partial_results();
            }
            let results = {
                let _entered = interrupt.enter();
                searcher.search(&request)
            };
            if !partial {
                let err = results.unwrap_err();
                assert!(
                    matches!(err, crate::LaurusError::DeadlineExceeded(_)),
                    "{case}: {err}"
                );
                continue;
            }
            let results = results?;
            assert_eq!(
                interrupt.cut().and_then(|cut| cut.site),
                Some(site),
                "{case}"
            );
            assert!(results.candidates_examined <= most, "{case}: {results:?}");
            let found = results.results.iter().map(|hit| place(hit.doc_id));
            let (near, far): (Vec<u64>, Vec<u64>) = found.partition(|&place| place < 5);
            assert!(far.iter().all(|&place| place >= 600), "{case}: {far:?}");
            if site == Site::VectorScan {
                assert_eq!(near, [0, 1, 2, 3, 4], "{case}");
            }
        }
    }

    // A cancellation is an error in both, partial results allowed or not.
    for site in [Site::Hnsw, Site::VectorScan] {
        let flag = CancelFlag::new();
        let armed = test_hooks::arm(&flag, Some(site));
        let interrupt = Interrupt::never().cancelled_by(&flag).for_partial_results();
        let _entered = interrupt.enter();
        let err = searcher.search(&request).unwrap_err();
        assert!(
            matches!(err, crate::LaurusError::OperationCancelled(_)),
            "{site:?}: {err}"
        );
        assert_eq!(armed.stops(), [site]);
    }
    Ok(())
}

#[test]
fn writer_omits_sidecar_when_rerank_storage_is_none() -> Result<()> {
    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let config = HnswIndexConfig {
        dimension: 3,
        m: 4,
        ef_construction: 16,
        distance_metric: DistanceMetric::Cosine,
        rerank_storage: None,
        ..Default::default()
    };
    let mut writer = HnswIndexWriter::with_storage(
        config,
        VectorIndexWriterConfig::default(),
        "stage1_only",
        Arc::clone(&storage),
    )?;
    writer.add_vectors(vec![
        (1, "f".to_string(), Vector::new(vec![1.0, 0.0, 0.0])),
        (2, "f".to_string(), Vector::new(vec![0.0, 1.0, 0.0])),
    ])?;
    writer.finalize()?;
    writer.write()?;

    assert!(
        storage.file_exists("stage1_only.hnsw"),
        "main LVS1 segment must exist"
    );
    assert!(
        !storage.file_exists("stage1_only.hnsw.f32"),
        "no sidecar should be written when rerank_storage is None"
    );
    Ok(())
}

#[test]
fn writer_emits_sidecar_with_matching_header_when_rerank_storage_is_f32() -> Result<()> {
    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let dim = 3;
    let config = HnswIndexConfig {
        dimension: dim,
        m: 4,
        ef_construction: 16,
        distance_metric: DistanceMetric::Cosine,
        normalize_vectors: false,
        rerank_storage: Some(RerankStorageKind::F32),
        ..Default::default()
    };
    let mut writer = HnswIndexWriter::with_storage(
        config,
        VectorIndexWriterConfig::default(),
        "stage2_f32",
        Arc::clone(&storage),
    )?;

    let originals = vec![
        (1u64, "f".to_string(), Vector::new(vec![0.1, 0.2, 0.3])),
        (2u64, "f".to_string(), Vector::new(vec![-1.0, 0.5, 0.25])),
        (3u64, "f".to_string(), Vector::new(vec![0.7, -0.7, 0.0])),
    ];
    writer.add_vectors(originals.clone())?;
    writer.finalize()?;
    writer.write()?;

    assert!(
        storage.file_exists("stage2_f32.hnsw.f32"),
        "sidecar must be written when rerank_storage is Some(F32)"
    );
    let mut sidecar_in = storage.open_input("stage2_f32.hnsw.f32")?;
    let sidecar_size = sidecar_in.size()?;
    let (header, payload) = read_sidecar(&mut sidecar_in, sidecar_size)?;
    assert_eq!(header.dim as usize, dim);
    assert_eq!(header.vector_count as usize, originals.len());
    assert_eq!(header.storage_kind, RerankStorageKind::F32);
    assert_eq!(payload.len(), originals.len() * dim * 4);

    // Sidecar order matches the LVS1 sort-by-doc_id order, so the
    // first record must be doc_id 1 with values [0.1, 0.2, 0.3].
    let first_x = f32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
    let first_y = f32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
    let first_z = f32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]]);
    assert!((first_x - 0.1).abs() < f32::EPSILON);
    assert!((first_y - 0.2).abs() < f32::EPSILON);
    assert!((first_z - 0.3).abs() < f32::EPSILON);
    Ok(())
}

#[test]
fn reader_loads_rerank_storage_when_sidecar_present() -> Result<()> {
    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let dim = 3;
    let config = HnswIndexConfig {
        dimension: dim,
        m: 4,
        ef_construction: 16,
        distance_metric: DistanceMetric::Cosine,
        normalize_vectors: false,
        rerank_storage: Some(RerankStorageKind::F32),
        ..Default::default()
    };
    let originals = vec![
        (1u64, "f".to_string(), Vector::new(vec![0.1, 0.2, 0.3])),
        (2u64, "f".to_string(), Vector::new(vec![-1.0, 0.5, 0.25])),
    ];
    let mut writer = HnswIndexWriter::with_storage(
        config,
        VectorIndexWriterConfig::default(),
        "stage2_reader",
        Arc::clone(&storage),
    )?;
    writer.add_vectors(originals.clone())?;
    writer.finalize()?;
    writer.write()?;

    let reader = HnswIndexReader::load(
        Arc::clone(&storage),
        "stage2_reader",
        DistanceMetric::Cosine,
    )?;
    let pool = reader
        .rerank_storage()
        .expect("rerank_storage must be Some when sidecar exists in Eager mode");
    assert_eq!(pool.dim, dim);
    assert_eq!(pool.vector_count, originals.len());
    assert_eq!(pool.kind, RerankStorageKind::F32);
    let v0 = pool
        .get_f32_slice(1, "f")
        .expect("doc 1 must be present in rerank pool");
    assert_eq!(v0, &[0.1, 0.2, 0.3]);
    let v1 = pool
        .get_f32_slice(2, "f")
        .expect("doc 2 must be present in rerank pool");
    assert_eq!(v1, &[-1.0, 0.5, 0.25]);
    Ok(())
}

#[test]
fn reader_rerank_storage_is_none_for_stage1_segment() -> Result<()> {
    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let dim = 3;
    let config = HnswIndexConfig {
        dimension: dim,
        m: 4,
        ef_construction: 16,
        distance_metric: DistanceMetric::Cosine,
        normalize_vectors: false,
        rerank_storage: None,
        ..Default::default()
    };
    let mut writer = HnswIndexWriter::with_storage(
        config,
        VectorIndexWriterConfig::default(),
        "stage1_reader",
        Arc::clone(&storage),
    )?;
    writer.add_vectors(vec![
        (1u64, "f".to_string(), Vector::new(vec![1.0, 0.0, 0.0])),
        (2u64, "f".to_string(), Vector::new(vec![0.0, 1.0, 0.0])),
    ])?;
    writer.finalize()?;
    writer.write()?;

    let reader = HnswIndexReader::load(
        Arc::clone(&storage),
        "stage1_reader",
        DistanceMetric::Cosine,
    )?;
    assert!(
        reader.rerank_storage().is_none(),
        "Stage 1 segment (no sidecar) must yield rerank_storage = None"
    );
    Ok(())
}

#[test]
fn searcher_returns_exact_f32_distance_when_rerank_storage_is_loaded() -> Result<()> {
    use crate::vector::index::hnsw::searcher::HnswSearcher;
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};

    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let dim = 4;
    let config = HnswIndexConfig {
        dimension: dim,
        m: 4,
        ef_construction: 32,
        distance_metric: DistanceMetric::Euclidean,
        normalize_vectors: false,
        rerank_storage: Some(RerankStorageKind::F32),
        ..Default::default()
    };
    let originals = vec![
        (
            1u64,
            "f".to_string(),
            Vector::new(vec![0.123_456, 0.234_567, 0.345_678, 0.456_789]),
        ),
        (
            2u64,
            "f".to_string(),
            Vector::new(vec![0.987_654, 0.876_543, 0.765_432, 0.654_321]),
        ),
        (
            3u64,
            "f".to_string(),
            Vector::new(vec![-0.111_111, -0.222_222, -0.333_333, -0.444_444]),
        ),
    ];

    let index = HnswIndex::create(Arc::clone(&storage), "rerank_search", config)?;
    let mut writer = index.writer()?;
    writer.build(originals.clone())?;
    writer.finalize()?;
    writer.commit()?;

    let reader = index.reader()?;
    let mut searcher = HnswSearcher::new(reader)?;
    searcher.set_ef_search(50);

    // Query equal to doc 1's vector -> exact f32 distance must be 0.
    let request = VectorIndexQuery::new(Vector::new(vec![
        0.123_456, 0.234_567, 0.345_678, 0.456_789,
    ]))
    .top_k(1)
    .field_name("f".to_string())
    .rerank_factor(3);
    let results = searcher.search(&request)?;

    assert_eq!(results.results.len(), 1);
    assert_eq!(results.results[0].doc_id, 1, "doc 1 must be top match");
    // Stage 1 (int8) returns a small but non-zero approximation for
    // the self-distance because of quantization noise. Stage 2 with
    // rerank rescores against the original f32 vectors and must
    // recover the exact zero.
    assert_eq!(
        results.results[0].distance, 0.0,
        "rerank must restore the exact f32 self-distance, got {}",
        results.results[0].distance
    );
    Ok(())
}

#[test]
fn searcher_silently_falls_back_to_stage1_when_rerank_storage_absent() -> Result<()> {
    use crate::vector::index::hnsw::searcher::HnswSearcher;
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};

    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let dim = 3;
    let config = HnswIndexConfig {
        dimension: dim,
        m: 4,
        ef_construction: 16,
        distance_metric: DistanceMetric::Cosine,
        rerank_storage: None,
        ..Default::default()
    };
    let index = HnswIndex::create(Arc::clone(&storage), "stage1_with_rerank_request", config)?;
    let mut writer = index.writer()?;
    writer.build(vec![
        (1u64, "f".to_string(), Vector::new(vec![1.0, 0.0, 0.0])),
        (2u64, "f".to_string(), Vector::new(vec![0.0, 1.0, 0.0])),
    ])?;
    writer.finalize()?;
    writer.commit()?;

    let reader = index.reader()?;
    let searcher = HnswSearcher::new(reader)?;

    // Stage 1 segment + rerank_factor request must succeed (no
    // NotImplemented) and return the int8 ranking.
    let request = VectorIndexQuery::new(Vector::new(vec![1.0, 0.0, 0.0]))
        .top_k(1)
        .field_name("f".to_string())
        .rerank_factor(5);
    let results = searcher.search(&request)?;
    assert_eq!(results.results.len(), 1);
    assert_eq!(results.results[0].doc_id, 1);
    Ok(())
}

#[test]
fn writer_load_round_trips_byte_exact_via_sidecar() -> Result<()> {
    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let dim = 4;
    let config = HnswIndexConfig {
        dimension: dim,
        m: 4,
        ef_construction: 16,
        distance_metric: DistanceMetric::Cosine,
        normalize_vectors: false,
        rerank_storage: Some(RerankStorageKind::F32),
        ..Default::default()
    };
    let originals = vec![
        (
            10u64,
            "f".to_string(),
            Vector::new(vec![0.123_456, -0.987_654, 1.111_222, 0.000_001]),
        ),
        (
            20u64,
            "f".to_string(),
            Vector::new(vec![-1.5, 0.5, 0.25, -0.75]),
        ),
    ];

    {
        let mut writer = HnswIndexWriter::with_storage(
            config.clone(),
            VectorIndexWriterConfig::default(),
            "stage2_round_trip",
            Arc::clone(&storage),
        )?;
        writer.add_vectors(originals.clone())?;
        writer.finalize()?;
        writer.write()?;
    }

    let loaded = HnswIndexWriter::load(
        config,
        VectorIndexWriterConfig::default(),
        Arc::clone(&storage),
        "stage2_round_trip",
    )?;
    let loaded_vectors = loaded.vectors();
    assert_eq!(loaded_vectors.len(), originals.len());

    for (orig, got) in originals.iter().zip(loaded_vectors.iter()) {
        assert_eq!(orig.0, got.0, "doc_id");
        assert_eq!(orig.1, got.1, "field name");
        assert_eq!(
            orig.2.data, got.2.data,
            "f32 payload must round-trip byte-exact via the LRS1 sidecar"
        );
    }
    Ok(())
}

/// A corrupted sidecar must fail `HnswIndexWriter::load` (Issue #788).
///
/// This is the anti-laundering guarantee: if the writer-reload path
/// accepted a corrupted sidecar, the broken f32 values would enter the
/// writer's in-memory state and be re-emitted with a fresh, valid CRC
/// on the next commit — silently converting detectable corruption into
/// undetectable corruption.
#[test]
fn writer_load_rejects_corrupted_sidecar() -> Result<()> {
    use std::io::{Read, Write};

    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let config = HnswIndexConfig {
        dimension: 4,
        m: 4,
        ef_construction: 16,
        distance_metric: DistanceMetric::Cosine,
        normalize_vectors: false,
        rerank_storage: Some(RerankStorageKind::F32),
        ..Default::default()
    };
    {
        let mut writer = HnswIndexWriter::with_storage(
            config.clone(),
            VectorIndexWriterConfig::default(),
            "stage2_corrupt",
            Arc::clone(&storage),
        )?;
        writer.add_vectors(vec![
            (1u64, "f".to_string(), Vector::new(vec![1.0, 0.0, 0.0, 0.0])),
            (2u64, "f".to_string(), Vector::new(vec![0.0, 1.0, 0.0, 0.0])),
        ])?;
        writer.finalize()?;
        writer.write()?;
    }

    // Flip one byte in the middle of the sidecar payload.
    let sidecar_name = "stage2_corrupt.hnsw.f32";
    let mut bytes = Vec::new();
    storage
        .open_input(sidecar_name)?
        .read_to_end(&mut bytes)
        .map_err(crate::error::LaurusError::from)?;
    let payload_mid = crate::vector::index::rerank_sidecar::HEADER_SIZE
        + (bytes.len()
            - crate::vector::index::rerank_sidecar::HEADER_SIZE
            - crate::vector::index::rerank_sidecar::FOOTER_SIZE)
            / 2;
    bytes[payload_mid] ^= 0xff;
    let mut out = storage.create_output(sidecar_name)?;
    out.write_all(&bytes)
        .map_err(crate::error::LaurusError::from)?;
    out.close()?;

    let result = HnswIndexWriter::load(
        config,
        VectorIndexWriterConfig::default(),
        Arc::clone(&storage),
        "stage2_corrupt",
    );
    // Pin the failure to the CRC check: the load path also has
    // dim/count-mismatch (InvalidOperation) and Io exits right after
    // read_sidecar, and those must not satisfy this test.
    match result {
        Err(crate::error::LaurusError::Index(msg)) => {
            assert!(
                msg.contains("checksum mismatch"),
                "expected a checksum mismatch, got: {msg}"
            );
        }
        Err(other) => panic!(
            "a corrupted .hnsw.f32 must fail the writer reload path \
             with a checksum error, got {other:?}"
        ),
        Ok(_) => panic!(
            "a corrupted .hnsw.f32 must be rejected by the writer \
             reload path, got Ok"
        ),
    }
    Ok(())
}

#[test]
fn test_hnsw_pq_search_returns_corpus_neighbour() -> Result<()> {
    use crate::vector::core::quantization::QuantizationMethod;
    use crate::vector::index::hnsw::searcher::HnswSearcher;
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};

    let storage_config = StorageConfig::Memory(MemoryStorageConfig::default());
    let storage = StorageFactory::create(storage_config)?;

    // Two well-separated clusters in 4-D Euclidean space. M=2 → sub_dim=2.
    let config = HnswIndexConfig {
        dimension: 4,
        m: 8,
        ef_construction: 50,
        distance_metric: DistanceMetric::Euclidean,
        quantization_method: QuantizationMethod::ProductQuantization { subvector_count: 2 },
        ..Default::default()
    };

    let index = HnswIndex::create(storage.clone(), "pq_round_trip", config.clone())?;
    let mut writer = index.writer()?;

    // Two widely-separated clusters with 128 points each — 256 total,
    // meeting the PQ min-train threshold (#880: segments with fewer vectors
    // than the 256 k-means centroids are written as Scalar8Bit, so a
    // smaller corpus would silently stop exercising the PQ path this test
    // exists for). The large cluster separation keeps the quantiser stable
    // across platforms (issue #730: platform-dependent f32 reduction order
    // in k-means could otherwise flip a near/far quantisation code).
    //
    // Near cluster (doc_ids 1..=128) sits around (10, 10, 20, 20); far
    // cluster (doc_ids 129..=256) sits around (-100, -100, -200, -200).
    const POINTS_PER_CLUSTER: usize = 128;
    let offset = |i: usize| -> [f32; 4] {
        [
            ((i % 8) as f32) * 0.04 - 0.14,
            ((i / 8 % 8) as f32) * 0.04 - 0.14,
            ((i / 64 % 8) as f32) * 0.04 - 0.14,
            ((i % 16) as f32) * 0.04 - 0.32,
        ]
    };
    let near_base = [10.0_f32, 10.0, 20.0, 20.0];
    let far_base = [-100.0_f32, -100.0, -200.0, -200.0];

    let mut vectors = Vec::with_capacity(2 * POINTS_PER_CLUSTER);
    for i in 0..POINTS_PER_CLUSTER {
        let off = offset(i);
        let v: Vec<f32> = near_base.iter().zip(&off).map(|(b, o)| b + o).collect();
        vectors.push(((i + 1) as u64, "embedding".to_string(), Vector::new(v)));
    }
    for i in 0..POINTS_PER_CLUSTER {
        let off = offset(i);
        let v: Vec<f32> = far_base.iter().zip(&off).map(|(b, o)| b + o).collect();
        vectors.push((
            (i + 1 + POINTS_PER_CLUSTER) as u64,
            "embedding".to_string(),
            Vector::new(v),
        ));
    }

    writer.build(vectors.clone())?;
    writer.finalize()?;
    writer.commit()?;

    let reader = index.reader()?;
    let searcher = HnswSearcher::new(reader)?;

    // Query at the near cluster centre — every top-3 result must come from
    // the near cluster (doc_ids 1..=128), never the far cluster. The exact
    // ordering within the near cluster is not asserted because PQ is
    // approximate; only cluster membership is guaranteed by the large
    // separation.
    let query = Vector::new(vec![10.0, 10.0, 20.0, 20.0]);
    let request = VectorIndexQuery::new(query)
        .top_k(3)
        .field_name("embedding".to_string());
    let results = searcher.search(&request)?;
    assert_eq!(results.results.len(), 3, "expected top-3 results");
    let ids: std::collections::HashSet<u64> = results.results.iter().map(|r| r.doc_id).collect();
    for id in &ids {
        assert!(
            (1..=POINTS_PER_CLUSTER as u64).contains(id),
            "top-3 must all be near-cluster doc_ids (1..=128); got {ids:?}",
        );
    }
    Ok(())
}

/// Issue #631: a segment below `PQ_MIN_TRAIN_VECTORS` (256) normally
/// degrades to Scalar8Bit (nothing to train k-means on) -- but when a
/// shared codebook is configured there is nothing to train either way,
/// so the degradation rationale no longer applies and the segment
/// should stay Product Quantization, encoding directly against the
/// shared codebook.
#[test]
fn shared_pq_codebook_keeps_small_segment_on_pq() -> Result<()> {
    use crate::vector::core::quantization::QuantizationMethod;
    use crate::vector::index::pq_codebook::train_and_write_pq_codebook;
    use crate::vector::index::storage::VectorStorage;

    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;

    // Train the shared codebook on a representative sample well above the
    // min-train threshold, entirely separate from the tiny corpus the
    // segment itself will hold.
    let mut state: u64 = 0xABCD_EF01_2345_6789;
    let training_sample: Vec<Vector> = (0..300)
        .map(|_| {
            let data: Vec<f32> = (0..4)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
                })
                .collect();
            Vector::new(data)
        })
        .collect();
    train_and_write_pq_codebook(
        storage.as_ref(),
        "shared.pqcb",
        4,
        2,
        256,
        false,
        &training_sample,
    )?;

    let mut config = HnswIndexConfig {
        dimension: 4,
        m: 8,
        ef_construction: 50,
        distance_metric: DistanceMetric::Euclidean,
        quantization_method: QuantizationMethod::ProductQuantization { subvector_count: 2 },
        pq_codebook_path: Some("shared.pqcb".to_string()),
        ..Default::default()
    };
    config.resolve_pq_codebook(storage.as_ref())?;
    assert!(
        config.pq_codebook.is_some(),
        "the shared codebook must resolve from the file just written"
    );

    let index = HnswIndex::create(storage.clone(), "small_segment", config)?;
    let mut writer = index.writer()?;
    // Only 10 vectors -- far below PQ_MIN_TRAIN_VECTORS (256).
    let vectors: Vec<_> = (0..10u64)
        .map(|i| {
            (
                i + 1,
                "embedding".to_string(),
                Vector::new(vec![i as f32, i as f32, i as f32 * 2.0, i as f32 * 2.0]),
            )
        })
        .collect();
    writer.build(vectors)?;
    writer.finalize()?;
    writer.commit()?;

    let reader = index.reader()?;
    let hnsw_reader = reader
        .as_any()
        .downcast_ref::<HnswIndexReader>()
        .expect("HnswIndex::reader() always returns an HnswIndexReader");
    assert!(
        matches!(hnsw_reader.vectors(), VectorStorage::OwnedPq(_)),
        "a 10-vector segment with a shared codebook configured must stay \
         Product Quantization, not degrade to Scalar8Bit"
    );
    Ok(())
}

/// Issue #631: a `pq_codebook_path` naming a file that has not been
/// trained yet must not block opening the index (the schema may be
/// created before `laurus train pq-codebook` runs) -- but `write()`
/// must fail loudly, with the exact command to fix it, rather than
/// silently falling back to per-segment training (which would defeat
/// the point of configuring a shared codebook at all).
#[test]
fn missing_shared_pq_codebook_is_lenient_at_open_but_errors_at_write() -> Result<()> {
    use crate::vector::core::quantization::QuantizationMethod;

    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let mut config = HnswIndexConfig {
        dimension: 4,
        m: 8,
        ef_construction: 50,
        distance_metric: DistanceMetric::Euclidean,
        quantization_method: QuantizationMethod::ProductQuantization { subvector_count: 2 },
        pq_codebook_path: Some("not-yet-trained.pqcb".to_string()),
        ..Default::default()
    };
    // Lenient at open: no file exists yet, but resolution must not error.
    config.resolve_pq_codebook(storage.as_ref())?;
    assert!(config.pq_codebook.is_none());

    let index = HnswIndex::create(storage.clone(), "no_codebook_yet", config)?;
    let mut writer = index.writer()?;
    let vectors: Vec<_> = (0..300u64)
        .map(|i| {
            (
                i + 1,
                "embedding".to_string(),
                Vector::new(vec![i as f32, i as f32, i as f32 * 2.0, i as f32 * 2.0]),
            )
        })
        .collect();
    writer.build(vectors)?;
    writer.finalize()?;

    // A path is configured but never resolved to an actual codebook --
    // `write()` must fail loudly (naming the configured path and the fix)
    // rather than silently falling back to training a fresh codebook,
    // which would defeat the point of configuring a shared codebook.
    let err = writer.write().expect_err(
        "write() must reject a configured-but-unresolved pq_codebook_path instead of \
         silently training a fresh codebook",
    );
    let message = err.to_string();
    assert!(
        message.contains("not-yet-trained.pqcb"),
        "error must name the configured path, got: {message}"
    );
    Ok(())
}

/// Issue #920 (FastScan mirror of `shared_pq_codebook_keeps_small_segment_on_pq`):
/// a segment below `PQ_FASTSCAN_MIN_TRAIN_VECTORS` (16) normally
/// degrades to Scalar8Bit, but with a shared k=16 codebook configured
/// nothing is trained, so the segment must stay FastScan and encode
/// against the shared codebook.
#[cfg(feature = "pq-fastscan")]
#[test]
fn shared_pq_codebook_keeps_small_segment_on_fastscan() -> Result<()> {
    use crate::vector::core::quantization::QuantizationMethod;
    use crate::vector::index::pq_codebook::train_and_write_pq_codebook;
    use crate::vector::index::storage::VectorStorage;

    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;

    let mut state: u64 = 0xABCD_EF01_2345_6789;
    let training_sample: Vec<Vector> = (0..300)
        .map(|_| {
            let data: Vec<f32> = (0..4)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
                })
                .collect();
            Vector::new(data)
        })
        .collect();
    train_and_write_pq_codebook(
        storage.as_ref(),
        "shared-fs.pqcb",
        4,
        2,
        16,
        false,
        &training_sample,
    )?;

    let mut config = HnswIndexConfig {
        dimension: 4,
        m: 8,
        ef_construction: 50,
        distance_metric: DistanceMetric::Euclidean,
        quantization_method: QuantizationMethod::ProductQuantizationFastScan { subvector_count: 2 },
        pq_codebook_path: Some("shared-fs.pqcb".to_string()),
        ..Default::default()
    };
    config.resolve_pq_codebook(storage.as_ref())?;
    assert!(
        config.pq_codebook.is_some(),
        "the shared k=16 codebook must resolve from the file just written"
    );

    let index = HnswIndex::create(storage.clone(), "small_fs_segment", config)?;
    let mut writer = index.writer()?;
    // Only 10 vectors -- below PQ_FASTSCAN_MIN_TRAIN_VECTORS (16).
    let vectors: Vec<_> = (0..10u64)
        .map(|i| {
            (
                i + 1,
                "embedding".to_string(),
                Vector::new(vec![i as f32, i as f32, i as f32 * 2.0, i as f32 * 2.0]),
            )
        })
        .collect();
    writer.build(vectors)?;
    writer.finalize()?;
    writer.commit()?;

    let reader = index.reader()?;
    let hnsw_reader = reader
        .as_any()
        .downcast_ref::<HnswIndexReader>()
        .expect("HnswIndex::reader() always returns an HnswIndexReader");
    assert!(
        matches!(hnsw_reader.vectors(), VectorStorage::OwnedPqFastScan(_)),
        "a 10-vector segment with a shared k=16 codebook configured must stay \
         FastScan, not degrade to Scalar8Bit"
    );
    Ok(())
}

/// Issue #920 (FastScan mirror of
/// `missing_shared_pq_codebook_is_lenient_at_open_but_errors_at_write`):
/// a configured-but-untrained `pq_codebook_path` on a FastScan field
/// must fail loudly at write — before this fix it was silently ignored
/// and every segment retrained k-means.
#[cfg(feature = "pq-fastscan")]
#[test]
fn missing_shared_pq_codebook_errors_at_write_for_fastscan() -> Result<()> {
    use crate::vector::core::quantization::QuantizationMethod;

    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let mut config = HnswIndexConfig {
        dimension: 4,
        m: 8,
        ef_construction: 50,
        distance_metric: DistanceMetric::Euclidean,
        quantization_method: QuantizationMethod::ProductQuantizationFastScan { subvector_count: 2 },
        pq_codebook_path: Some("not-yet-trained-fs.pqcb".to_string()),
        ..Default::default()
    };
    config.resolve_pq_codebook(storage.as_ref())?;
    assert!(config.pq_codebook.is_none());

    let index = HnswIndex::create(storage.clone(), "no_fs_codebook_yet", config)?;
    let mut writer = index.writer()?;
    let vectors: Vec<_> = (0..300u64)
        .map(|i| {
            (
                i + 1,
                "embedding".to_string(),
                Vector::new(vec![i as f32, i as f32, i as f32 * 2.0, i as f32 * 2.0]),
            )
        })
        .collect();
    writer.build(vectors)?;
    writer.finalize()?;

    let err = writer.write().expect_err(
        "write() must reject a configured-but-unresolved pq_codebook_path on a \
         FastScan field instead of silently training a fresh codebook",
    );
    let message = err.to_string();
    assert!(
        message.contains("not-yet-trained-fs.pqcb"),
        "error must name the configured path, got: {message}"
    );
    Ok(())
}

/// Issue #920: a k=256 (standard PQ) codebook configured on a FastScan
/// field must be rejected loudly at write with the k mismatch named.
#[cfg(feature = "pq-fastscan")]
#[test]
fn k256_codebook_on_fastscan_field_errors_at_write() -> Result<()> {
    use crate::vector::core::quantization::QuantizationMethod;
    use crate::vector::index::pq_codebook::train_and_write_pq_codebook;

    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;

    let mut state: u64 = 0xABCD_EF01_2345_6789;
    let training_sample: Vec<Vector> = (0..300)
        .map(|_| {
            let data: Vec<f32> = (0..4)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
                })
                .collect();
            Vector::new(data)
        })
        .collect();
    // Standard-PQ (k=256) codebook...
    train_and_write_pq_codebook(
        storage.as_ref(),
        "wrong-k.pqcb",
        4,
        2,
        256,
        false,
        &training_sample,
    )?;

    // ...configured on a FastScan (k=16) field.
    let mut config = HnswIndexConfig {
        dimension: 4,
        m: 8,
        ef_construction: 50,
        distance_metric: DistanceMetric::Euclidean,
        quantization_method: QuantizationMethod::ProductQuantizationFastScan { subvector_count: 2 },
        pq_codebook_path: Some("wrong-k.pqcb".to_string()),
        ..Default::default()
    };
    config.resolve_pq_codebook(storage.as_ref())?;

    let index = HnswIndex::create(storage.clone(), "wrong_k_fs", config)?;
    let mut writer = index.writer()?;
    let vectors: Vec<_> = (0..300u64)
        .map(|i| {
            (
                i + 1,
                "embedding".to_string(),
                Vector::new(vec![i as f32, i as f32, i as f32 * 2.0, i as f32 * 2.0]),
            )
        })
        .collect();
    writer.build(vectors)?;
    writer.finalize()?;

    let err = writer
        .write()
        .expect_err("a k=256 codebook must not encode a FastScan field");
    let message = err.to_string();
    assert!(
        message.contains("k = 256") && message.contains("k = 16"),
        "error must name both the stored and required k, got: {message}"
    );
    Ok(())
}

/// Regression / parity test for Issue #644: HNSW `ef_search` must honour
/// the per-query override and the schema-level default, instead of being
/// permanently capped at the historical `50` constant.
#[test]
fn hnsw_searcher_honours_per_query_and_schema_ef_search() -> Result<()> {
    use crate::vector::index::hnsw::searcher::HnswSearcher;
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};

    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let config = HnswIndexConfig {
        dimension: 3,
        m: 16,
        ef_construction: 64,
        // Schema-level default lifts the searcher's fallback well above
        // the legacy hardcoded `50`.
        default_ef_search: Some(300),
        distance_metric: DistanceMetric::Cosine,
        ..Default::default()
    };

    let index = HnswIndex::create(storage.clone(), "ef_test", config)?;
    let mut writer = index.writer()?;
    let vectors = (0..32u64)
        .map(|i| {
            let mut v = vec![0.0_f32; 3];
            v[(i as usize) % 3] = 1.0 + (i as f32) * 0.01;
            (i, "vec".to_string(), Vector::new(v))
        })
        .collect::<Vec<_>>();
    writer.build(vectors)?;
    writer.finalize()?;
    writer.commit()?;

    // The searcher built via `HnswIndex::searcher()` must pick up the
    // schema-level `default_ef_search` (Issue #644).
    let searcher = index.searcher()?;
    let request = VectorIndexQuery::new(Vector::new(vec![1.0, 0.0, 0.0]))
        .top_k(5)
        .field_name("vec".to_string());
    let results = searcher.search(&request)?;
    assert!(
        !results.results.is_empty(),
        "expected non-empty results from schema-default search path"
    );

    // Construct a direct HnswSearcher and exercise the per-query override.
    let reader = index.reader()?;
    let direct = HnswSearcher::new(reader.clone())?;
    let override_request = VectorIndexQuery::new(Vector::new(vec![1.0, 0.0, 0.0]))
        .top_k(5)
        .field_name("vec".to_string())
        .ef_search(400);
    let with_override = direct.search(&override_request)?;
    assert!(
        !with_override.results.is_empty(),
        "expected non-empty results from per-query override search path"
    );

    Ok(())
}

/// A [`StorageInput`] that counts every byte read from its inner stream, used to
/// measure the I/O an Eager `.hnsw` load performs (Issue #789).
#[derive(Debug)]
struct CountingInput {
    inner: Box<dyn crate::storage::StorageInput>,
    counter: Arc<std::sync::atomic::AtomicU64>,
}

impl std::io::Read for CountingInput {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.counter
            .fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(n)
    }
}

impl std::io::Seek for CountingInput {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(pos)
    }
}

impl crate::storage::StorageInput for CountingInput {
    fn size(&self) -> Result<u64> {
        self.inner.size()
    }

    fn clone_input(&self) -> Result<Box<dyn crate::storage::StorageInput>> {
        Ok(Box::new(CountingInput {
            inner: self.inner.clone_input()?,
            counter: Arc::clone(&self.counter),
        }))
    }

    fn close(&mut self) -> Result<()> {
        self.inner.close()
    }

    // Force every read through `read` (and thus the counter); the HNSW reader
    // never takes the zero-copy `as_slice` path, so this matches production.
    fn as_slice(&self) -> Option<&[u8]> {
        None
    }
}

/// A [`Storage`] that wraps another and counts the bytes read from files whose
/// name ends in `.hnsw`, so a test can assert how many passes a load makes over
/// the segment (Issue #789). All other operations delegate unchanged.
#[derive(Debug)]
struct CountingStorage {
    inner: Arc<dyn crate::storage::Storage>,
    hnsw_bytes_read: Arc<std::sync::atomic::AtomicU64>,
}

impl crate::storage::Storage for CountingStorage {
    fn open_input(&self, name: &str) -> Result<Box<dyn crate::storage::StorageInput>> {
        let input = self.inner.open_input(name)?;
        if name.ends_with(".hnsw") {
            Ok(Box::new(CountingInput {
                inner: input,
                counter: Arc::clone(&self.hnsw_bytes_read),
            }))
        } else {
            Ok(input)
        }
    }

    fn create_output(&self, name: &str) -> Result<Box<dyn crate::storage::StorageOutput>> {
        self.inner.create_output(name)
    }

    fn create_output_append(&self, name: &str) -> Result<Box<dyn crate::storage::StorageOutput>> {
        self.inner.create_output_append(name)
    }

    fn file_exists(&self, name: &str) -> bool {
        self.inner.file_exists(name)
    }

    fn delete_file(&self, name: &str) -> Result<()> {
        self.inner.delete_file(name)
    }

    fn list_files(&self) -> Result<Vec<String>> {
        self.inner.list_files()
    }

    fn file_size(&self, name: &str) -> Result<u64> {
        self.inner.file_size(name)
    }

    fn metadata(&self, name: &str) -> Result<crate::storage::FileMetadata> {
        self.inner.metadata(name)
    }

    fn rename_file(&self, old_name: &str, new_name: &str) -> Result<()> {
        self.inner.rename_file(old_name, new_name)
    }

    fn create_temp_output(
        &self,
        prefix: &str,
    ) -> Result<(String, Box<dyn crate::storage::StorageOutput>)> {
        self.inner.create_temp_output(prefix)
    }

    fn sync(&self) -> Result<()> {
        self.inner.sync()
    }

    fn close(&mut self) -> Result<()> {
        // The inner storage is shared behind an `Arc`; nothing to close here.
        Ok(())
    }
}

/// Eager load must read the `.hnsw` segment exactly once (Issue #789).
///
/// The integrity CRC is folded into the single structural pass, so the only
/// `.hnsw` reads are the 8-byte footer probe plus one sequential pass over the
/// content — `file_size` bytes total. Before #789, verification ran as a
/// separate full pass, so a footer-carrying segment was read ~twice
/// (`2 * content_len + 8`). Asserting the exact single-pass byte count is a
/// deterministic regression guard against the double-read returning.
#[test]
fn eager_load_reads_hnsw_segment_exactly_once() -> Result<()> {
    let inner = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let config = HnswIndexConfig {
        dimension: 4,
        m: 8,
        ef_construction: 32,
        distance_metric: DistanceMetric::Cosine,
        normalize_vectors: false,
        ..Default::default()
    };
    // A handful of vectors makes the segment comfortably larger than the
    // 8-byte footer, so a single pass and a double pass differ unambiguously.
    let vectors: Vec<(u64, String, Vector)> = (0..32)
        .map(|i| {
            let f = i as f32;
            (
                i,
                "f".to_string(),
                Vector::new(vec![f, f + 1.0, f + 2.0, f + 3.0]),
            )
        })
        .collect();
    let mut writer = HnswIndexWriter::with_storage(
        config,
        VectorIndexWriterConfig::default(),
        "count_seg",
        Arc::clone(&inner),
    )?;
    writer.add_vectors(vectors)?;
    writer.finalize()?;
    writer.write()?;

    let file_size = inner.file_size("count_seg.hnsw")?;
    assert!(
        file_size > crate::vector::index::hnsw::HNSW_FOOTER_LEN,
        "segment must carry a footer for this measurement"
    );

    let hnsw_bytes_read = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let counting: Arc<dyn crate::storage::Storage> = Arc::new(CountingStorage {
        inner: Arc::clone(&inner),
        hnsw_bytes_read: Arc::clone(&hnsw_bytes_read),
    });
    // Default loading_mode() is Eager, which is the folded path under test.
    assert!(matches!(
        counting.loading_mode(),
        crate::storage::LoadingMode::Eager
    ));

    let _reader = HnswIndexReader::load(counting, "count_seg", DistanceMetric::Cosine)?;

    let read = hnsw_bytes_read.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(
        read, file_size,
        "Eager load must read the segment exactly once (footer probe + one \
         folded pass = file_size); a double-read would be ~2x content_len"
    );
    Ok(())
}

/// A corrupted pq-fastscan Eager segment must be rejected by the folded CRC
/// (Issue #789).
///
/// The default-quantizer corruption tests only cover Scalar8Bit. The
/// `OwnedPqFastScan` branch of [`HnswIndexReader::load`] also reads purely
/// sequentially (`read_pq_fastscan_record` is `Read`-bound, never seeks), so
/// `is_sequential()` stays true and the CRC is folded into the single Eager
/// pass on this branch too. This test locks in that a byte flip on a
/// non-Scalar8Bit segment is still detected.
#[cfg(feature = "pq-fastscan")]
#[test]
fn eager_load_rejects_corrupted_pq_fastscan_segment() -> Result<()> {
    use crate::vector::core::quantization::QuantizationMethod;
    use std::io::{Read, Write};

    let dim = 8usize;
    let sub = 4usize;
    let n = 64u64;
    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let config = HnswIndexConfig {
        dimension: dim,
        m: 16,
        ef_construction: 100,
        distance_metric: DistanceMetric::Euclidean,
        quantization_method: QuantizationMethod::ProductQuantizationFastScan {
            subvector_count: sub,
        },
        ..Default::default()
    };
    // Deterministic, broadly-spread vectors so the K=16 codebook trainer
    // converges to non-degenerate centroids (mirrors pq_fastscan_search_test).
    let vectors: Vec<(u64, String, Vector)> = (0..n)
        .map(|i| {
            let s = i as usize;
            let v: Vec<f32> = (0..dim)
                .map(|d| ((s * 31 + d * 17) % 257) as f32 - 128.0)
                .collect();
            (i, "f".to_string(), Vector::new(v))
        })
        .collect();
    let mut writer = HnswIndexWriter::with_storage(
        config,
        VectorIndexWriterConfig::default(),
        "pqfs_seg",
        Arc::clone(&storage),
    )?;
    writer.add_vectors(vectors)?;
    writer.finalize()?;
    writer.write()?;

    // Sanity: the clean segment loads.
    HnswIndexReader::load(Arc::clone(&storage), "pqfs_seg", DistanceMetric::Euclidean)?;

    // Flip a byte deep in the content (well before the 8-byte footer); the
    // folded CRC must reject the segment on the next load.
    let mut bytes = {
        let mut input = storage.open_input("pqfs_seg.hnsw")?;
        let mut buf = Vec::new();
        input
            .read_to_end(&mut buf)
            .expect("read pq-fastscan segment");
        buf
    };
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xff;
    {
        let mut out = storage.create_output("pqfs_seg.hnsw")?;
        out.write_all(&bytes).expect("rewrite corrupted segment");
        out.close()?;
    }

    let result = HnswIndexReader::load(Arc::clone(&storage), "pqfs_seg", DistanceMetric::Euclidean);
    assert!(
        result.is_err(),
        "a corrupted pq-fastscan .hnsw must be rejected on Eager load, got Ok"
    );
    Ok(())
}

/// Issue #841: HNSW **level assignment** must be deterministic — the
/// level RNG is seeded with a fixed constant ([`LEVEL_RNG_SEED`] in the
/// writer), so building the same vector set twice yields the same entry
/// point, max level, and per-node layer counts.
///
/// Neighbor lists are deliberately NOT compared: graph insertion runs in
/// parallel (`BuildGraph` + rayon), so neighbor selection still
/// depends on thread interleaving. That residual nondeterminism is
/// documented on #841; this test pins exactly the invariant the seeded
/// RNG guarantees.
#[test]
fn graph_build_levels_are_deterministic_across_writers() -> Result<()> {
    /// Loaded level shape: `(entry_point, max_level, per-node layer counts)`.
    type LevelShape = (Option<u64>, usize, Vec<(u64, usize)>);

    /// Build one segment from a fixed 64-vector set and return its
    /// loaded [`LevelShape`].
    fn build(name: &str) -> Result<LevelShape> {
        let storage =
            StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
        let config = HnswIndexConfig {
            dimension: 4,
            m: 4,
            ef_construction: 16,
            distance_metric: DistanceMetric::Cosine,
            ..Default::default()
        };
        let mut writer = HnswIndexWriter::with_storage(
            config,
            VectorIndexWriterConfig::default(),
            name,
            Arc::clone(&storage),
        )?;
        // Deterministic non-trivial vectors; 64 nodes give the level
        // RNG room to produce multiple layers.
        let vectors: Vec<(u64, String, Vector)> = (0..64u64)
            .map(|i| {
                let t = i as f32;
                (
                    i,
                    "f".to_string(),
                    Vector::new(vec![
                        (t * 0.37).sin(),
                        (t * 0.73).cos(),
                        (t * 0.11).sin(),
                        (t * 0.53).cos(),
                    ]),
                )
            })
            .collect();
        writer.add_vectors(vectors)?;
        writer.finalize()?;
        writer.write()?;

        let reader = HnswIndexReader::load(storage, name, DistanceMetric::Cosine)?;
        let graph = reader.graph.as_ref().expect("segment must carry a graph");
        // `iter_nodes` yields nodes in ordinal (= ascending doc id) order,
        // so the collected shape is deterministic by construction. The
        // entry point is compared as a doc id (stable across builds),
        // not as an ordinal.
        let levels = graph
            .iter_nodes()
            .map(|(id, layers)| (id, layers.len()))
            .collect();
        Ok((
            graph.entry_point().map(|ord| graph.doc_id(ord)),
            graph.max_level(),
            levels,
        ))
    }

    let a = build("determinism_a")?;
    let b = build("determinism_b")?;
    assert_eq!(a.0, b.0, "entry point must be identical across builds");
    assert_eq!(a.1, b.1, "max level must be identical across builds");
    assert_eq!(
        a.2, b.2,
        "every node's layer count must be identical across builds"
    );
    Ok(())
}

/// Issue #1367: extreme `ef_search`, `top_k` or `rerank_factor` must not size
/// the layer-0 heaps from the request. `ef_search * 2` overflowed (a panic)
/// at `usize::MAX`, and a merely huge value asked for an allocation the
/// process could not make. Each node enters the heaps at most once, so
/// bounding them by the node count leaves the results unchanged.
#[test]
fn test_hnsw_extreme_search_size_matches_an_ordinary_search() -> Result<()> {
    use crate::vector::index::hnsw::searcher::HnswSearcher;
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};

    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let config = HnswIndexConfig {
        dimension: 3,
        m: 16,
        ef_construction: 100,
        distance_metric: DistanceMetric::Cosine,
        ..Default::default()
    };
    let index = HnswIndex::create(storage, "default_index", config)?;
    let mut writer = index.writer()?;
    let vectors = (0..30u64)
        .map(|i| {
            let angle = i as f32 * 0.2;
            (
                i + 1,
                "test".to_string(),
                Vector::new(vec![angle.cos(), angle.sin(), i as f32 * 0.01]),
            )
        })
        .collect();
    writer.build(vectors)?;
    writer.finalize()?;
    writer.commit()?;

    let searcher = HnswSearcher::new(index.reader()?)?;
    let query =
        VectorIndexQuery::new(Vector::new(vec![1.0, 0.1, 0.0])).field_name("test".to_string());
    let top5 = |request: &VectorIndexQuery| -> Result<Vec<u64>> {
        Ok(searcher
            .search(request)?
            .results
            .iter()
            .take(5)
            .map(|r| r.doc_id)
            .collect())
    };

    let expected = top5(&query.clone().top_k(5))?;
    assert_eq!(expected.len(), 5);
    for (case, request) in [
        (
            "ef_search = usize::MAX",
            query.clone().top_k(5).ef_search(usize::MAX),
        ),
        ("top_k = usize::MAX", query.clone().top_k(usize::MAX)),
        (
            "rerank_factor = usize::MAX",
            query.clone().top_k(5).rerank_factor(usize::MAX),
        ),
    ] {
        assert_eq!(top5(&request)?, expected, "{case}");
    }
    Ok(())
}
