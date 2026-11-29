//! Issue #1790: a `GeoDistanceQuery` whose distance reaches the antipode of
//! its center finds a document there.
//!
//! At some antipodal pairs, the haversine of `GeoPoint::distance_to`
//! rounded its `a` above 1 and the distance came out NaN, which the query's
//! `distance <= distance_m` rejects. A distance of πR or more already makes
//! the query's bounds the whole sphere, so the document was a candidate and
//! only the NaN dropped it, through the BKD and through the stored-document
//! fallback of a field without one alike.

use std::sync::Arc;

use laurus::Document;
use laurus::lexical::core::field::{FieldOption, GeoOption};
use laurus::lexical::query::GeoPoint;
use laurus::lexical::query::geo::GeoDistanceQuery;
use laurus::lexical::{LexicalIndexConfig, LexicalSearchRequest, LexicalStore};
use laurus::storage::Storage;
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};

/// A pair whose haversine `a` rounded to 1.0000000000000002 (the example of
/// Issue #1790).
const CENTER: (f64, f64) = (2.249282180240556, -19.31200344528014);
const ANTIPODE: (f64, f64) = (-2.2492821802405554, 160.68799655471986);

/// Half the circumference of the sphere `GeoPoint::distance_to` uses.
const PI_R: f64 = std::f64::consts::PI * 6_371_000.0;

/// A store whose Geo field holds the antipode (document 1) and a point near
/// the center (document 2), with a BKD when `indexed`, and only stored
/// values otherwise.
fn store(indexed: bool) -> LexicalStore {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    let config = LexicalIndexConfig::builder()
        .add_field(
            "location",
            FieldOption::Geo(GeoOption {
                indexed,
                stored: true,
                multi_valued: false,
                doc_values: true,
            }),
        )
        .build();
    let store = LexicalStore::new(storage, config).unwrap();
    for (id, (lat, lon)) in [(1, ANTIPODE), (2, (2.0, -19.0))] {
        let doc = Document::builder()
            .add_field(
                "location",
                laurus::DataValue::Geo(GeoPoint::try_new(lat, lon).unwrap()),
            )
            .build();
        store.upsert_document(id, doc).unwrap();
    }
    store.commit().unwrap();
    store
}

/// The ids within `distance_m` of `CENTER`.
fn hits(store: &LexicalStore, distance_m: f64) -> Vec<u64> {
    let query =
        GeoDistanceQuery::within_radius("location", CENTER.0, CENTER.1, distance_m).unwrap();
    let mut ids: Vec<u64> = store
        .search(LexicalSearchRequest::new(Box::new(query)))
        .unwrap()
        .hits
        .iter()
        .map(|hit| hit.doc_id)
        .collect();
    ids.sort_unstable();
    ids
}

/// A distance of πR finds the antipode, and one a little below does not.
fn check_the_antipode(indexed: bool) {
    let store = store(indexed);
    assert_eq!(hits(&store, PI_R), vec![1, 2]);
    assert_eq!(hits(&store, PI_R - 1_000.0), vec![2]);
}

#[test]
fn a_distance_reaching_the_antipode_finds_it_through_the_bkd() {
    check_the_antipode(true);
}

#[test]
fn a_distance_reaching_the_antipode_finds_it_without_a_bkd() {
    check_the_antipode(false);
}
