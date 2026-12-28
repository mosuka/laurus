//! Issue #1479: HNSW, IVF and Flat fields reject parameters their index
//! cannot work with.
//!
//! The gRPC server and the HTTP gateway used to persist an omitted HNSW
//! `m` / `ef_construction` or IVF `n_clusters` / `n_probe` as 0. With `m`
//! 0 every document write failed; with `n_probe` 0 every search returned
//! no hits. Defining such a field now fails, while an index whose
//! persisted schema already holds one still opens, so the field can be
//! repaired with `update_field`.
//!
//! Issue #1491 adds an HNSW product quantizer's `subvector_count` of 0 or
//! one that does not divide the dimension, which used to fail a commit
//! long after the field was defined.

use std::sync::Arc;

use tempfile::TempDir;

use laurus::storage::Storage;
use laurus::storage::file::FileStorageConfig;
use laurus::storage::{StorageConfig, StorageFactory};
use laurus::vector::Vector;
use laurus::vector::core::distance::DistanceMetric;
use laurus::{
    Document, Engine, FieldChangeKind, FieldOption, FlatOption, HnswOption, IvfOption, LaurusError,
    QuantizationMethod, QueryVector, Schema, SearchRequestBuilder, UpdateFieldOptions,
    VectorSearchQuery,
};

const DIM: usize = 8;

const REINDEX: UpdateFieldOptions = UpdateFieldOptions {
    reindex: true,
    dry_run: false,
};

fn ivf() -> IvfOption {
    IvfOption::new(DIM).n_clusters(2).n_probe(2)
}

/// An HNSW field with a product quantizer of `subvector_count` sub-vectors.
fn hnsw_pq(subvector_count: usize) -> FieldOption {
    hnsw_pq_with_distance(subvector_count, DistanceMetric::Cosine)
}

fn hnsw_pq_with_distance(subvector_count: usize, distance: DistanceMetric) -> FieldOption {
    FieldOption::Hnsw(
        HnswOption::new(DIM)
            .distance(distance)
            .quantizer(QuantizationMethod::ProductQuantization { subvector_count }),
    )
}

#[cfg(feature = "pq-fastscan")]
fn hnsw_pq_fastscan(distance: DistanceMetric) -> FieldOption {
    FieldOption::Hnsw(
        HnswOption::new(DIM)
            .distance(distance)
            .quantizer(QuantizationMethod::ProductQuantizationFastScan { subvector_count: 2 }),
    )
}

/// A schema with `option` as field `vec`, built without
/// `Schema::validate_for_create` (which `SchemaBuilder::build` runs).
fn schema_with(option: FieldOption) -> Schema {
    let mut schema = Schema::new();
    schema.fields.insert("vec".to_string(), option);
    schema
}

fn create_storage(dir: &TempDir) -> Arc<dyn Storage> {
    let config = StorageConfig::File(FileStorageConfig::new(dir.path()));
    StorageFactory::create(config).unwrap()
}

fn open_storage(dir: &TempDir) -> Arc<dyn Storage> {
    let config = StorageConfig::File(FileStorageConfig::new(dir.path()));
    StorageFactory::open(config).unwrap()
}

fn vector(seed: usize) -> Vec<f32> {
    (0..DIM)
        .map(|i| ((seed * 7 + i) % 11) as f32 + 1.0)
        .collect()
}

async fn put_four(engine: &Engine) {
    for i in 0..4 {
        let doc = Document::builder().add_field("vec", vector(i)).build();
        engine.put_document(&format!("d{i}"), doc).await.unwrap();
    }
    engine.commit().await.unwrap();
}

async fn search_ids(engine: &Engine) -> Vec<String> {
    let request = SearchRequestBuilder::new()
        .vector_query(VectorSearchQuery::Vectors(vec![QueryVector {
            vector: Vector::new(vector(1)),
            weight: 1.0,
            fields: Some(vec!["vec".into()]),
        }]))
        .limit(10)
        .build();
    engine
        .search(request)
        .await
        .unwrap()
        .results
        .into_iter()
        .map(|hit| hit.id)
        .collect()
}

fn assert_rejects(err: &LaurusError, field: &str, reason: &str) {
    let expected = format!("field '{field}': {reason}");
    assert!(
        matches!(err, LaurusError::InvalidArgument(m) if m == &expected),
        "expected InvalidArgument({expected:?}), got {err:?}"
    );
}

/// Index creation, `add_field` and `update_field` all reject each value
/// before the schema or the data change.
#[tokio::test(flavor = "multi_thread")]
async fn defining_a_field_with_unusable_parameters_fails() {
    let mut cases: Vec<(FieldOption, FieldOption, &str)> = vec![
        (
            FieldOption::Hnsw(HnswOption::new(DIM).m(1)),
            FieldOption::Hnsw(HnswOption::new(DIM)),
            "HNSW m must be at least 2, got 1",
        ),
        (
            FieldOption::Hnsw(HnswOption::new(DIM).m(0)),
            FieldOption::Hnsw(HnswOption::new(DIM)),
            "HNSW m must be at least 2, got 0",
        ),
        (
            FieldOption::Hnsw(HnswOption::new(DIM).ef_construction(0)),
            FieldOption::Hnsw(HnswOption::new(DIM)),
            "HNSW ef_construction must be at least 1",
        ),
        (
            FieldOption::Hnsw(HnswOption::new(0)),
            FieldOption::Hnsw(HnswOption::new(DIM)),
            "HNSW dimension must be greater than 0",
        ),
        (
            hnsw_pq(0),
            hnsw_pq(2),
            "HNSW product quantization subvector_count must be at least 1",
        ),
        (
            hnsw_pq(3),
            hnsw_pq(4),
            "HNSW product quantization subvector_count 3 must divide dimension 8 (got 8 % 3 = 2)",
        ),
        (
            FieldOption::Ivf(ivf().n_clusters(0)),
            FieldOption::Ivf(ivf()),
            "IVF n_clusters must be at least 1",
        ),
        (
            FieldOption::Ivf(ivf().n_probe(0)),
            FieldOption::Ivf(ivf()),
            "IVF n_probe must be at least 1",
        ),
        (
            FieldOption::Ivf(ivf().dimension(0)),
            FieldOption::Ivf(ivf()),
            "IVF dimension must be greater than 0",
        ),
        (
            FieldOption::Flat(FlatOption::new(0)),
            FieldOption::Flat(FlatOption::new(DIM)),
            "Flat dimension must be greater than 0",
        ),
    ];
    for metric in [
        DistanceMetric::DotProduct,
        DistanceMetric::Manhattan,
        DistanceMetric::Angular,
    ] {
        let reason = match metric {
            DistanceMetric::DotProduct => {
                "HNSW product quantization supports only distance Euclidean or Cosine, got DotProduct"
            }
            DistanceMetric::Manhattan => {
                "HNSW product quantization supports only distance Euclidean or Cosine, got Manhattan"
            }
            DistanceMetric::Angular => {
                "HNSW product quantization supports only distance Euclidean or Cosine, got Angular"
            }
            _ => unreachable!("test metrics have explicit error messages"),
        };
        cases.push((hnsw_pq_with_distance(2, metric), hnsw_pq(2), reason));
        #[cfg(feature = "pq-fastscan")]
        cases.push((hnsw_pq_fastscan(metric), hnsw_pq(2), reason));
    }
    for (rejected, valid, reason) in cases {
        assert_rejects(
            &schema_with(rejected.clone())
                .validate_for_create()
                .unwrap_err(),
            "vec",
            reason,
        );

        let dir = TempDir::new().unwrap();
        let engine = Engine::new(create_storage(&dir), schema_with(valid))
            .await
            .unwrap();
        put_four(&engine).await;
        let before = search_ids(&engine).await;
        assert_eq!(before.len(), 4, "{reason}");
        let schema_before = format!("{:?}", engine.schema().fields["vec"]);

        let err = engine
            .add_field("vec2", rejected.clone())
            .await
            .unwrap_err();
        assert_rejects(&err, "vec2", reason);
        assert!(!engine.schema().fields.contains_key("vec2"), "{reason}");

        let err = engine
            .update_field("vec", rejected, REINDEX)
            .await
            .unwrap_err();
        assert_rejects(&err, "vec", reason);
        assert_eq!(
            format!("{:?}", engine.schema().fields["vec"]),
            schema_before,
            "{reason}"
        );
        assert_eq!(search_ids(&engine).await, before, "{reason}");
    }
}

/// An index created with HNSW `m` 0 (what gRPC and HTTP persisted for an
/// omitted `m`) opens, and `update_field` rebuilds the field with a valid
/// `m`, after which it takes documents and reopens.
#[tokio::test(flavor = "multi_thread")]
async fn index_persisted_with_hnsw_m_0_opens_and_update_field_repairs_it() {
    let dir = TempDir::new().unwrap();
    let broken = FieldOption::Hnsw(HnswOption::new(DIM).m(0));
    let engine = Engine::new(create_storage(&dir), schema_with(broken.clone()))
        .await
        .unwrap();
    engine.commit().await.unwrap();
    drop(engine);

    // The schema.toml such an index holds still parses and opens.
    let persisted = Schema::from_toml(&schema_with(broken).to_toml().unwrap()).unwrap();
    let engine = Engine::new(open_storage(&dir), persisted).await.unwrap();

    let outcome = engine
        .update_field("vec", FieldOption::Hnsw(HnswOption::new(DIM)), REINDEX)
        .await
        .unwrap();
    assert_eq!(outcome.classification, FieldChangeKind::Reindex);
    put_four(&engine).await;
    assert_eq!(search_ids(&engine).await.len(), 4);
    let repaired = engine.schema();
    drop(engine);

    let reopened = Engine::new(open_storage(&dir), repaired).await.unwrap();
    assert_eq!(search_ids(&reopened).await.len(), 4);
}

/// Issue #1491: an index whose persisted schema gives an HNSW product
/// quantizer an unusable `subvector_count` opens and still finds its
/// documents. A put fails when it creates the vector writer, before its
/// WAL append: the previous version stays and the index reopens, where a
/// leftover WAL record would fail the replay. `update_field` with a valid
/// count then rebuilds the field, which takes documents and reopens.
///
/// An older build wrote a field persisted with 0 below 256 vectors per
/// segment as Scalar8Bit, which is what a valid count writes here too.
#[tokio::test(flavor = "multi_thread")]
async fn index_persisted_with_an_unusable_subvector_count_opens_and_update_field_repairs_it() {
    let cases = [
        (0, "subvector_count must be at least 1"),
        (
            3,
            "subvector_count 3 must divide dimension 8 (got 8 % 3 = 2)",
        ),
    ];
    for (subvector_count, reason) in cases {
        let dir = TempDir::new().unwrap();
        let engine = Engine::new(create_storage(&dir), schema_with(hnsw_pq(2)))
            .await
            .unwrap();
        put_four(&engine).await;
        drop(engine);

        let persisted =
            Schema::from_toml(&schema_with(hnsw_pq(subvector_count)).to_toml().unwrap()).unwrap();
        let engine = Engine::new(open_storage(&dir), persisted.clone())
            .await
            .unwrap();
        assert_eq!(search_ids(&engine).await.len(), 4, "{reason}");

        for id in ["d0", "d9"] {
            let doc = Document::builder().add_field("vec", vector(9)).build();
            let err = engine.put_document(id, doc).await.unwrap_err();
            let expected = format!("HNSW product quantization {reason}");
            assert!(
                matches!(&err, LaurusError::InvalidOperation(m) if m == &expected),
                "expected InvalidOperation({expected:?}), got {err:?}"
            );
        }
        engine.commit().await.unwrap();
        let mut found = search_ids(&engine).await;
        found.sort();
        assert_eq!(found, ["d0", "d1", "d2", "d3"], "{reason}");
        drop(engine);

        let engine = Engine::new(open_storage(&dir), persisted).await.unwrap();
        let outcome = engine
            .update_field("vec", hnsw_pq(2), REINDEX)
            .await
            .unwrap();
        assert_eq!(outcome.classification, FieldChangeKind::Reindex, "{reason}");
        let doc = Document::builder().add_field("vec", vector(9)).build();
        engine.put_document("d9", doc).await.unwrap();
        engine.commit().await.unwrap();
        assert_eq!(search_ids(&engine).await.len(), 5, "{reason}");
        let repaired = engine.schema();
        drop(engine);

        let reopened = Engine::new(open_storage(&dir), repaired).await.unwrap();
        assert_eq!(search_ids(&reopened).await.len(), 5, "{reason}");
    }
}

/// Issue #1458: an index whose persisted HNSW PQ field uses an unsupported
/// metric still opens with a warning and can be repaired with `update_field`.
#[tokio::test(flavor = "multi_thread")]
async fn index_persisted_with_an_unsupported_pq_metric_opens_and_can_be_repaired() {
    let dir = TempDir::new().unwrap();
    let persisted = Schema::from_toml(
        &schema_with(hnsw_pq_with_distance(2, DistanceMetric::DotProduct))
            .to_toml()
            .unwrap(),
    )
    .unwrap();
    let engine = Engine::new(create_storage(&dir), persisted.clone())
        .await
        .unwrap();
    put_four(&engine).await;
    drop(engine);

    let engine = Engine::new(open_storage(&dir), persisted).await.unwrap();
    let outcome = engine
        .update_field("vec", hnsw_pq(2), REINDEX)
        .await
        .unwrap();
    assert_eq!(outcome.classification, FieldChangeKind::Destructive);

    let doc = Document::builder().add_field("vec", vector(9)).build();
    engine.put_document("d9", doc).await.unwrap();
    engine.commit().await.unwrap();
    // Distance changes are destructive: the four vectors written under the
    // unsupported metric are purged before the repaired field is recreated.
    assert_eq!(search_ids(&engine).await, ["d9"]);
    assert!(engine.schema().pending_reindex.contains("vec"));
    let repaired = engine.schema();
    drop(engine);

    let reopened = Engine::new(open_storage(&dir), repaired).await.unwrap();
    assert_eq!(search_ids(&reopened).await, ["d9"]);
}

/// Issue #1458: replacing a persisted PQ field's unsupported metric with a
/// non-PQ quantizer at the same distance reindexes and preserves its vectors.
#[tokio::test(flavor = "multi_thread")]
async fn index_persisted_with_an_unsupported_pq_metric_reindexes_vectors_when_repaired() {
    let dir = TempDir::new().unwrap();
    let persisted = Schema::from_toml(
        &schema_with(hnsw_pq_with_distance(2, DistanceMetric::DotProduct))
            .to_toml()
            .unwrap(),
    )
    .unwrap();
    let engine = Engine::new(create_storage(&dir), persisted.clone())
        .await
        .unwrap();
    put_four(&engine).await;
    drop(engine);

    let engine = Engine::new(open_storage(&dir), persisted).await.unwrap();
    let repaired = FieldOption::Hnsw(HnswOption::new(DIM).distance(DistanceMetric::DotProduct));
    let outcome = engine.update_field("vec", repaired, REINDEX).await.unwrap();
    assert_eq!(outcome.classification, FieldChangeKind::Reindex);
    let mut found = search_ids(&engine).await;
    found.sort();
    assert_eq!(found, ["d0", "d1", "d2", "d3"]);
    engine.commit().await.unwrap();
    let repaired = engine.schema();
    drop(engine);

    let reopened = Engine::new(open_storage(&dir), repaired).await.unwrap();
    let mut found = search_ids(&reopened).await;
    found.sort();
    assert_eq!(found, ["d0", "d1", "d2", "d3"]);
}

/// Issue #1491: writes to such a field that an older build accepted but
/// never committed (its commit failed) are still in the WAL. Opening with
/// the unusable count fails on them rather than discarding them, and
/// opening with a valid count in the schema applies them.
#[tokio::test(flavor = "multi_thread")]
async fn pending_writes_survive_until_the_subvector_count_is_fixed() {
    let dir = TempDir::new().unwrap();
    let engine = Engine::new(create_storage(&dir), schema_with(hnsw_pq(2)))
        .await
        .unwrap();
    for i in 0..4 {
        let doc = Document::builder().add_field("vec", vector(i)).build();
        engine.put_document(&format!("d{i}"), doc).await.unwrap();
    }
    // No commit: the four writes exist only in the WAL.
    drop(engine);

    let broken = Schema::from_toml(&schema_with(hnsw_pq(0)).to_toml().unwrap()).unwrap();
    match Engine::new(open_storage(&dir), broken).await {
        Ok(_) => panic!("the index opened, so the pending writes were not replayed"),
        Err(err) => {
            let expected = "HNSW product quantization subvector_count must be at least 1";
            assert!(
                matches!(&err, LaurusError::InvalidOperation(m) if m == expected),
                "expected InvalidOperation({expected:?}), got {err:?}"
            );
        }
    }

    let engine = Engine::new(open_storage(&dir), schema_with(hnsw_pq(2)))
        .await
        .unwrap();
    assert_eq!(search_ids(&engine).await.len(), 4);
}

/// An index created with IVF `n_probe` 0 opens, and a search still finds
/// documents, those of the nearest cluster (Issue #2092). A metadata-only
/// `update_field` of `n_probe` applies at once, without a reopen (Issue
/// #1494), and after one.
#[tokio::test(flavor = "multi_thread")]
async fn index_persisted_with_ivf_n_probe_0_opens_and_update_field_repairs_it() {
    // Twenty documents around 0, and five around 4. The nearest one to the
    // query is `edge`, in the cluster with the farther centroid.
    let at = |x: f32| {
        let mut vector = vec![0.0; DIM];
        vector[0] = x;
        vector
    };
    let mut docs: Vec<(String, f32)> = (0..20)
        .map(|i| (format!("near{i}"), i as f32 * 0.02 - 0.19))
        .collect();
    docs.push(("edge".to_string(), 2.6));
    docs.extend((0..4).map(|i| (format!("far{i}"), 4.4 + i as f32 * 0.1)));
    let nearest = async |engine: &Engine| {
        let request = SearchRequestBuilder::new()
            .vector_query(VectorSearchQuery::Vectors(vec![QueryVector {
                vector: Vector::new(at(2.0)),
                weight: 1.0,
                fields: Some(vec!["vec".into()]),
            }]))
            .limit(1)
            .build();
        let results = engine.search(request).await.unwrap().results;
        results[0].id.clone()
    };

    let dir = TempDir::new().unwrap();
    let option = |n_probe| {
        let option = ivf().distance(DistanceMetric::Euclidean);
        FieldOption::Ivf(option.n_probe(n_probe))
    };
    let broken = option(0);
    let engine = Engine::new(create_storage(&dir), schema_with(broken.clone()))
        .await
        .unwrap();
    for (id, x) in &docs {
        let doc = Document::builder().add_field("vec", at(*x)).build();
        engine.put_document(id, doc).await.unwrap();
    }
    engine.commit().await.unwrap();
    assert_eq!(nearest(&engine).await, "near19");
    drop(engine);

    let persisted = Schema::from_toml(&schema_with(broken).to_toml().unwrap()).unwrap();
    let engine = Engine::new(open_storage(&dir), persisted).await.unwrap();
    // This search caches a searcher built with `n_probe` 0, which the
    // update must not leave in place.
    assert_eq!(nearest(&engine).await, "near19");
    let outcome = engine
        .update_field("vec", option(2), REINDEX)
        .await
        .unwrap();
    assert_eq!(outcome.classification, FieldChangeKind::MetadataOnly);
    assert_eq!(
        nearest(&engine).await,
        "edge",
        "the open engine must probe with the new n_probe (Issue #1494)"
    );
    let repaired = engine.schema();
    drop(engine);

    let reopened = Engine::new(open_storage(&dir), repaired).await.unwrap();
    assert_eq!(nearest(&reopened).await, "edge");
}
