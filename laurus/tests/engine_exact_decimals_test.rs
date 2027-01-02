//! Issue #2156: a decimal comes back from an `Engine` as it was added, bit
//! for bit, before and after the index is opened again.
//!
//! The document store keeps its documents as JSON. Unless its
//! `float_roundtrip` feature is on, `serde_json` reads some numbers of 16 or
//! 17 digits as another one close to them, so a search returned another value
//! than the one that was added and indexed.

use std::sync::Arc;

use laurus::storage::file::{FileStorage, FileStorageConfig};
use laurus::{
    DataValue, Document, Engine, FloatOption, Geo3dOption, GeoEcefPoint, GeoOption, GeoPoint,
    Schema, SearchRequestBuilder,
};

/// A pseudo-random `u64` from `x` (the finalizer of SplitMix64).
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// The `i`th pseudo-random number in `-limit..limit`, of all 53 bits.
fn within(limit: f64, i: u64) -> f64 {
    let unit = (mix(i + 1) >> 11) as f64 / (1u64 << 53) as f64;
    (unit * 2.0 - 1.0) * limit
}

/// Numbers of every size, the largest and smallest ones and both zeros among
/// them.
fn numbers() -> Vec<f64> {
    let mut numbers = vec![
        0.0,
        -0.0,
        0.1,
        12.968354728526421,
        f64::MAX,
        f64::MIN,
        f64::MAX.next_down(),
        f64::MIN_POSITIVE,
        f64::MIN_POSITIVE.next_down(),
        f64::from_bits(1),
        f64::EPSILON,
    ];
    numbers.extend((0..1_000).map(|i| within(1_000.0, i)));
    numbers.extend(
        (0..1_000)
            .map(|i| f64::from_bits(mix(i + 1)))
            .filter(|number| number.is_finite()),
    );
    numbers
}

/// Document `i` of the test: `number` alone and in an array, and a point of
/// each kind with coordinates of all digits.
fn document(i: u64, number: f64) -> Document {
    Document::builder()
        .add_float("price", number)
        .add_field("prices", DataValue::Float64Array(vec![number, -number]))
        .add_field(
            "place",
            DataValue::Geo(GeoPoint::new(within(90.0, 3 * i), within(180.0, 3 * i + 1))),
        )
        .add_field(
            "position",
            DataValue::GeoEcef(GeoEcefPoint::new(
                within(6.4e6, 3 * i),
                within(6.4e6, 3 * i + 1),
                within(6.4e6, 3 * i + 2),
            )),
        )
        .build()
}

/// The bits of every `f64` in `document`, by field, so that `-0.0` differs
/// from `0.0`.
fn bits(document: &Document) -> Vec<(String, Vec<u64>)> {
    let mut fields: Vec<_> = document
        .fields
        .iter()
        .filter_map(|(name, value)| {
            let numbers = match value {
                DataValue::Float64(number) => vec![*number],
                DataValue::Float64Array(numbers) => numbers.clone(),
                DataValue::Geo(point) => vec![point.lat, point.lon],
                DataValue::GeoEcef(point) => vec![point.x, point.y, point.z],
                _ => return None,
            };
            Some((
                name.clone(),
                numbers.iter().map(|number| number.to_bits()).collect(),
            ))
        })
        .collect();
    fields.sort();
    fields
}

async fn open(dir: &std::path::Path) -> Engine {
    let schema = Schema::builder()
        .add_float_field("price", FloatOption::default())
        .add_float_field(
            "prices",
            FloatOption {
                multi_valued: true,
                ..Default::default()
            },
        )
        .add_geo_field("place", GeoOption::default())
        .add_geo3d_field("position", Geo3dOption::default())
        .build();
    let storage = FileStorage::new(dir, FileStorageConfig::new(dir)).unwrap();
    Engine::new(Arc::new(storage), schema).await.unwrap()
}

#[tokio::test]
async fn decimals_come_back_bit_for_bit() {
    let dir = tempfile::TempDir::new().unwrap();
    let documents: Vec<Document> = numbers()
        .into_iter()
        .enumerate()
        .map(|(i, number)| document(i as u64, number))
        .collect();

    let engine = open(dir.path()).await;
    engine
        .put_documents(
            documents
                .iter()
                .enumerate()
                .map(|(i, document)| (i.to_string(), document.clone()))
                .collect(),
        )
        .await
        .unwrap();
    engine.commit().await.unwrap();

    let check = async |engine: &Engine, when: &str| {
        let mut changed = Vec::new();
        for (i, document) in documents.iter().enumerate() {
            let read = engine.get_documents(&i.to_string()).await.unwrap();
            assert_eq!(read.len(), 1, "{when}: document {i}");
            assert_eq!(bits(document).len(), 4, "every field holds a number");
            if bits(&read[0]) != bits(document) {
                changed.push((document.fields["price"].clone(), read[0].fields.clone()));
            }
        }
        assert!(
            changed.is_empty(),
            "{when}: {} of {} documents changed, such as {:?}",
            changed.len(),
            documents.len(),
            changed[0]
        );
    };
    check(&engine, "after the commit").await;
    drop(engine);
    check(&open(dir.path()).await, "opened again").await;
}

/// The number a hit returns is the one that was indexed: a range from it to
/// itself finds the document.
#[tokio::test]
async fn a_returned_decimal_finds_its_document() {
    let dir = tempfile::TempDir::new().unwrap();
    let engine = open(dir.path()).await;
    let numbers: Vec<f64> = (0..200).map(|i| within(1_000.0, i)).collect();
    for (i, number) in numbers.iter().enumerate() {
        let document = Document::builder().add_float("price", *number).build();
        engine.put_document(&i.to_string(), document).await.unwrap();
    }
    engine.commit().await.unwrap();

    let mut lost = Vec::new();
    for i in 0..numbers.len() {
        let id = i.to_string();
        let read = engine.get_documents(&id).await.unwrap();
        let DataValue::Float64(price) = read[0].fields["price"] else {
            panic!("document {i}: {:?}", read[0]);
        };
        let request = SearchRequestBuilder::new()
            .query_dsl(format!("price:[{price} TO {price}]"))
            .build();
        let hits = engine.search(request).await.unwrap().results;
        if hits.iter().map(|hit| hit.id.as_str()).collect::<Vec<_>>() != [id.as_str()] {
            lost.push(price);
        }
    }
    assert!(
        lost.is_empty(),
        "not found by {} numbers: {lost:?}",
        lost.len()
    );
}
