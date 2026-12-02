//! Issue #1761: `Geo3dPolygonQuery` matches the points of a `Geo3d` field
//! whose direction from the center is inside a polygon with holes, at any
//! height: exactly what a linear scan finds, through the BKD with and
//! without stored values, in one segment and in two.
//!
//! The reference here is written for these tests and shares nothing with
//! the query's code. At a point's direction it sums the signed angles the
//! edges' arcs turn through, and takes an odd number of turns for inside a
//! ring. The sum cannot tell a direction from its opposite, so it keeps
//! only the directions on the side of the plane at right angles to the
//! direction the test built the polygon about. A point within about 1 mm of
//! an edge is left out of the comparison, since the two ways may round it
//! to either side, and fewer than 1% of the points may be. The boundary is
//! checked separately, with points placed on it.

use std::f64::consts::TAU;
use std::sync::Arc;

use laurus::lexical::core::field::{FieldOption, Geo3dOption, TextOption};
use laurus::lexical::query::Query;
use laurus::lexical::query::geo3d::{Geo3dPolygon, Geo3dPolygonQuery};
use laurus::lexical::{LexicalIndexConfig, LexicalSearchRequest, LexicalStore};
use laurus::storage::Storage;
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use laurus::util::ecef::wgs84_to_ecef;
use laurus::{DataValue, Document, GeoEcefPoint};

/// The Earth's mean radius, in metres.
const EARTH_RADIUS_M: f64 = 6_371_000.0;

/// How near an edge's arc a direction may be and still be compared, in
/// radians: about 1 mm on the surface.
const AMBIGUOUS_RAD: f64 = 1e-3 / EARTH_RADIUS_M;

/// The heights of the random points, in metres.
const HEIGHTS: [f64; 4] = [0.0, 120.0, 10_000.0, 400_000.0];

/// How a store keeps its `Geo3d` field, indexed, and how many commits it
/// makes.
#[derive(Clone, Copy, Debug)]
struct Mode {
    stored: bool,
    segments: usize,
}

/// With and without stored values, in one segment and in two.
fn modes() -> Vec<Mode> {
    let mut modes = Vec::new();
    for stored in [true, false] {
        for segments in [1, 2] {
            modes.push(Mode { stored, segments });
        }
    }
    modes
}

fn geo3d_doc(points: &[GeoEcefPoint]) -> Document {
    match points {
        [point] => Document::builder()
            .add_field("position", DataValue::GeoEcef(*point))
            .build(),
        _ => Document::builder()
            .add_geo_ecef_array("position", points.to_vec())
            .build(),
    }
}

/// An empty store whose `Geo3d` field `position` is indexed and stored as
/// given, with a text field `body` too.
fn empty_store(indexed: bool, stored: bool, multi_valued: bool) -> LexicalStore {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    let config = LexicalIndexConfig::builder()
        .add_field(
            "position",
            FieldOption::Geo3d(Geo3dOption {
                indexed,
                stored,
                multi_valued,
                doc_values: true,
            }),
        )
        .add_field("body", FieldOption::Text(TextOption::default()))
        .build();
    LexicalStore::new(storage, config).unwrap()
}

/// A store holding `docs`, committed in `mode.segments` commits.
fn store_with(mode: Mode, multi_valued: bool, docs: &[(u64, Vec<GeoEcefPoint>)]) -> LexicalStore {
    let store = empty_store(true, mode.stored, multi_valued);
    let per_segment = docs.len().div_ceil(mode.segments);
    for chunk in docs.chunks(per_segment) {
        for (id, points) in chunk {
            store.upsert_document(*id, geo3d_doc(points)).unwrap();
        }
        store.commit().unwrap();
    }
    store
}

/// The ids and scores a query finds, sorted by id.
fn hits(store: &LexicalStore, query: Box<dyn Query>) -> Vec<(u64, f32)> {
    let mut hits: Vec<(u64, f32)> = store
        .search(LexicalSearchRequest::new(query).limit(100_000))
        .unwrap()
        .hits
        .iter()
        .map(|hit| (hit.doc_id, hit.score))
        .collect();
    hits.sort_by_key(|(id, _)| *id);
    hits
}

fn ids(store: &LexicalStore, query: Box<dyn Query>) -> Vec<u64> {
    hits(store, query).into_iter().map(|(id, _)| id).collect()
}

/// Deterministic pseudo-random numbers (xorshift64*), so that a failure
/// reproduces.
struct Rng(u64);

impl Rng {
    fn next_f64(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn between(&mut self, min: f64, max: f64) -> f64 {
        min + (max - min) * self.next_f64()
    }
}

type Vec3 = [f64; 3];

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(a: Vec3) -> Vec3 {
    let length = dot(a, a).sqrt();
    [a[0] / length, a[1] / length, a[2] / length]
}

/// The direction of an ECEF point from the center.
fn direction(point: &GeoEcefPoint) -> Vec3 {
    unit([point.x, point.y, point.z])
}

/// The angle between two directions, in radians.
fn angle(a: Vec3, b: Vec3) -> f64 {
    cross(a, b)
        .iter()
        .map(|c| c * c)
        .sum::<f64>()
        .sqrt()
        .atan2(dot(a, b))
}

/// The angle from the direction `p` to the shorter arc from `a` to `b`.
fn angle_to_arc(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let normal = unit(cross(a, b));
    let foot = [
        p[0] - dot(p, normal) * normal[0],
        p[1] - dot(p, normal) * normal[1],
        p[2] - dot(p, normal) * normal[2],
    ];
    // The foot on the great circle is on the arc when it is after `a` and
    // before `b`, turning about `normal`.
    if dot(cross(a, foot), normal) >= 0.0 && dot(cross(foot, b), normal) >= 0.0 {
        dot(p, normal).abs().asin()
    } else {
        angle(p, a).min(angle(p, b))
    }
}

/// The number of turns the closed ring of directions `ring` makes about the
/// direction `p`, rounded: the sum of the signed angles its edges turn
/// through, seen from `p`.
fn turns(p: Vec3, ring: &[Vec3]) -> i64 {
    let mut sum = 0.0;
    for edge in ring.windows(2) {
        let (a, b) = (edge[0], edge[1]);
        sum += dot(p, cross(a, b)).atan2(dot(a, b) - dot(p, a) * dot(p, b));
    }
    (sum / TAU).round() as i64
}

/// A polygon as the reference reads it: its rings of directions, each
/// closed, the exterior first, and the direction it was built about.
struct Reference {
    rings: Vec<Vec<Vec3>>,
    center: Vec3,
}

impl Reference {
    fn of(exterior: &[GeoEcefPoint], holes: &[Vec<GeoEcefPoint>], center: Vec3) -> Self {
        let close = |ring: &[GeoEcefPoint]| -> Vec<Vec3> {
            let mut directions: Vec<Vec3> = ring.iter().map(direction).collect();
            directions.push(directions[0]);
            directions
        };
        Reference {
            rings: std::iter::once(exterior)
                .chain(holes.iter().map(Vec::as_slice))
                .map(close)
                .collect(),
            center,
        }
    }

    /// Whether the direction of `point` is inside: `None` when it is within
    /// [`AMBIGUOUS_RAD`] of an edge.
    fn inside(&self, point: &GeoEcefPoint) -> Option<bool> {
        let p = direction(point);
        if dot(p, self.center) <= 0.0 {
            return Some(false);
        }
        for ring in &self.rings {
            for edge in ring.windows(2) {
                if angle_to_arc(p, edge[0], edge[1]) < AMBIGUOUS_RAD {
                    return None;
                }
            }
        }
        let in_ring = |ring: &Vec<Vec3>| turns(p, ring) % 2 != 0;
        Some(in_ring(&self.rings[0]) && !self.rings[1..].iter().any(in_ring))
    }
}

/// The surface points of `(lat, lon)` vertices.
fn surface(vertices: &[(f64, f64)]) -> Vec<GeoEcefPoint> {
    vertices
        .iter()
        .map(|&(lat, lon)| wgs84_to_ecef(lat, lon, 0.0))
        .collect()
}

/// A star of `points` points about `(lat, lon)`, alternately `outer` and
/// `inner` degrees of latitude and longitude from it.
fn star(lat: f64, lon: f64, outer: f64, inner: f64, points: usize) -> Vec<(f64, f64)> {
    (0..2 * points)
        .map(|i| {
            let turn = std::f64::consts::PI * i as f64 / points as f64;
            let radius = if i % 2 == 0 { outer } else { inner };
            (lat + radius * turn.sin(), lon + radius * turn.cos())
        })
        .collect()
}

/// `n` documents with one random point each, in the given ranges of
/// latitude and longitude (which may pass 180), at the heights of
/// [`HEIGHTS`] in turn; ids from 1.
fn random_docs(
    seed: u64,
    n: u64,
    lats: (f64, f64),
    lons: (f64, f64),
) -> Vec<(u64, Vec<GeoEcefPoint>)> {
    let mut rng = Rng(seed);
    (1..=n)
        .map(|id| {
            let lat = rng.between(lats.0, lats.1);
            let mut lon = rng.between(lons.0, lons.1);
            if lon > 180.0 {
                lon -= 360.0;
            }
            let height = HEIGHTS[id as usize % HEIGHTS.len()];
            (id, vec![wgs84_to_ecef(lat, lon, height)])
        })
        .collect()
}

/// In every mode, the documents the query finds against the reference's:
/// the mistakes, and how many documents were left out as ambiguous.
fn mistakes(
    exterior: &[GeoEcefPoint],
    holes: &[Vec<GeoEcefPoint>],
    center: Vec3,
    docs: &[(u64, Vec<GeoEcefPoint>)],
) -> (Vec<String>, usize) {
    let reference = Reference::of(exterior, holes, center);
    let mut expected = Vec::new();
    let mut ambiguous = Vec::new();
    for (id, points) in docs {
        match reference.inside(&points[0]) {
            Some(true) => expected.push(*id),
            Some(false) => {}
            None => ambiguous.push(*id),
        }
    }
    let mut wrong = Vec::new();
    if expected.is_empty() || expected.len() == docs.len() - ambiguous.len() {
        wrong.push(format!(
            "the points should fall on both sides: {} of {} inside",
            expected.len(),
            docs.len()
        ));
    }
    let polygon = Geo3dPolygon::new(exterior.to_vec(), holes.to_vec()).unwrap();
    for mode in modes() {
        let store = store_with(mode, false, docs);
        let found: Vec<u64> = ids(
            &store,
            Box::new(Geo3dPolygonQuery::new("position", polygon.clone())),
        )
        .into_iter()
        .filter(|id| !ambiguous.contains(id))
        .collect();
        if found != expected {
            let missing: Vec<u64> = expected
                .iter()
                .filter(|id| !found.contains(id))
                .copied()
                .collect();
            let extra: Vec<u64> = found
                .iter()
                .filter(|id| !expected.contains(id))
                .copied()
                .collect();
            wrong.push(format!(
                "{mode:?}: missing {missing:?}, extra {extra:?} (of {} expected)",
                expected.len()
            ));
        }
    }
    (wrong, ambiguous.len())
}

/// Assert that `mistakes` found none, and that fewer than 1% of the
/// documents were ambiguous.
fn assert_matches(
    exterior: &[GeoEcefPoint],
    holes: &[Vec<GeoEcefPoint>],
    center: (f64, f64),
    docs: &[(u64, Vec<GeoEcefPoint>)],
) {
    let center = direction(&wgs84_to_ecef(center.0, center.1, 0.0));
    let (wrong, ambiguous) = mistakes(exterior, holes, center, docs);
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert!(
        ambiguous * 100 < docs.len(),
        "{ambiguous} of {} documents were ambiguous",
        docs.len()
    );
}

#[test]
fn a_polygon_with_a_hole_matches_a_linear_scan() {
    let exterior = surface(&[(35.0, 139.0), (35.0, 140.0), (36.0, 140.0), (36.0, 139.0)]);
    let hole = surface(&[(35.4, 139.4), (35.4, 139.6), (35.6, 139.6), (35.6, 139.4)]);
    let docs = random_docs(1, 2_000, (34.8, 36.2), (138.8, 140.2));
    assert_matches(&exterior, &[hole], (35.5, 139.5), &docs);
}

#[test]
fn a_polygon_across_the_antimeridian_matches_a_linear_scan() {
    let exterior = surface(&[(10.0, 170.0), (10.0, -170.0), (20.0, -170.0), (20.0, 170.0)]);
    let hole = surface(&[(14.0, 178.0), (14.0, -178.0), (16.0, -178.0), (16.0, 178.0)]);
    let docs = random_docs(2, 2_000, (8.0, 22.0), (165.0, 195.0));
    assert_matches(&exterior, &[hole], (15.0, 180.0), &docs);
}

#[test]
fn a_polygon_around_a_pole_matches_a_linear_scan() {
    // A ring at 75 degrees north around the pole, with a hole around it
    // too, at 85.
    let ring = |lat: f64, vertices: usize| -> Vec<(f64, f64)> {
        (0..vertices)
            .map(|i| (lat, -180.0 + 360.0 * i as f64 / vertices as f64))
            .collect()
    };
    let exterior = surface(&ring(75.0, 12));
    let hole = surface(&ring(85.0, 7));
    let docs = random_docs(3, 2_000, (65.0, 90.0), (-180.0, 180.0));
    assert_matches(&exterior, &[hole], (90.0, 0.0), &docs);
}

#[test]
fn polygons_of_many_and_few_vertices_match_a_linear_scan() {
    let docs = random_docs(4, 2_000, (-20.0, 20.0), (0.0, 40.0));
    // 1,000 vertices, searched through the edge tree, and 7 and 3, scanned
    // edge by edge.
    let many = surface(&star(0.0, 20.0, 15.0, 6.0, 500));
    let seven = surface(&[
        (-12.0, 8.0),
        (-14.0, 22.0),
        (-4.0, 32.0),
        (8.0, 30.0),
        (2.0, 20.0),
        (12.0, 14.0),
        (4.0, 6.0),
    ]);
    let three = surface(&[(-15.0, 5.0), (-10.0, 35.0), (15.0, 20.0)]);
    for exterior in [many, seven, three] {
        assert_matches(&exterior, &[], (0.0, 20.0), &docs);
    }
}

/// A point on an edge or vertex of the exterior matches, and one on an edge
/// or vertex of a hole does not, whatever its height: the chord between two
/// vertices is in the plane of their edge.
#[test]
fn the_boundary_belongs_to_the_exterior_not_to_a_hole() {
    let exterior = surface(&[(35.0, 139.0), (35.0, 140.0), (36.0, 140.0), (36.0, 139.0)]);
    let hole = surface(&[(35.4, 139.4), (35.4, 139.6), (35.6, 139.6), (35.6, 139.4)]);
    let polygon = Geo3dPolygon::new(exterior.clone(), vec![hole.clone()]).unwrap();
    let midway = |a: &GeoEcefPoint, b: &GeoEcefPoint, factor: f64| {
        GeoEcefPoint::new(
            factor * (a.x + b.x) / 2.0,
            factor * (a.y + b.y) / 2.0,
            factor * (a.z + b.z) / 2.0,
        )
    };
    let mut docs = Vec::new();
    let mut expected = Vec::new();
    let mut id = 0;
    for factor in [1.0, 1.1] {
        for i in 0..4 {
            for (ring, inside) in [(&exterior, true), (&hole, false)] {
                let (a, b) = (&ring[i], &ring[(i + 1) % 4]);
                for point in [
                    midway(a, b, factor),
                    GeoEcefPoint::new(factor * a.x, factor * a.y, factor * a.z),
                ] {
                    id += 1;
                    docs.push((id, vec![point]));
                    if inside {
                        expected.push(id);
                    }
                }
            }
        }
    }
    for mode in modes() {
        let store = store_with(mode, false, &docs);
        let found = ids(
            &store,
            Box::new(Geo3dPolygonQuery::new("position", polygon.clone())),
        );
        assert_eq!(found, expected, "{mode:?}");
    }
}

#[test]
fn a_multi_valued_document_matches_when_any_point_is_inside() {
    let polygon = Geo3dPolygon::new(
        surface(&[(35.0, 139.0), (35.0, 140.0), (36.0, 140.0), (36.0, 139.0)]),
        vec![],
    )
    .unwrap();
    let inside = wgs84_to_ecef(35.5, 139.5, 1_000.0);
    let outside = wgs84_to_ecef(30.0, 130.0, 0.0);
    let docs = vec![
        (1, vec![outside, inside]),
        (2, vec![outside, outside]),
        (3, vec![inside, inside]),
    ];
    for mode in modes() {
        let store = store_with(mode, true, &docs);
        let found = ids(
            &store,
            Box::new(Geo3dPolygonQuery::new("position", polygon.clone())),
        );
        assert_eq!(found, vec![1, 3], "{mode:?}");
    }
}

#[test]
fn a_replaced_document_matches_by_its_new_point() {
    let polygon = Geo3dPolygon::new(
        surface(&[(35.0, 139.0), (35.0, 140.0), (36.0, 140.0), (36.0, 139.0)]),
        vec![],
    )
    .unwrap();
    for stored in [true, false] {
        let store = empty_store(true, stored, false);
        store
            .upsert_document(1, geo3d_doc(&[wgs84_to_ecef(35.5, 139.5, 0.0)]))
            .unwrap();
        store
            .upsert_document(2, geo3d_doc(&[wgs84_to_ecef(30.0, 130.0, 0.0)]))
            .unwrap();
        store.commit().unwrap();
        store
            .upsert_document(1, geo3d_doc(&[wgs84_to_ecef(30.0, 130.0, 0.0)]))
            .unwrap();
        store
            .upsert_document(2, geo3d_doc(&[wgs84_to_ecef(35.5, 139.5, 0.0)]))
            .unwrap();
        store.commit().unwrap();
        let found = ids(
            &store,
            Box::new(Geo3dPolygonQuery::new("position", polygon.clone())),
        );
        assert_eq!(found, vec![2], "stored: {stored}");
    }
}

#[test]
fn every_hit_scores_the_boost() {
    let polygon = Geo3dPolygon::new(
        surface(&[(35.0, 139.0), (35.0, 140.0), (36.0, 140.0), (36.0, 139.0)]),
        vec![],
    )
    .unwrap();
    let docs = random_docs(5, 200, (34.5, 36.5), (138.5, 140.5));
    let store = store_with(
        Mode {
            stored: true,
            segments: 2,
        },
        false,
        &docs,
    );
    for boost in [1.0_f32, 2.5] {
        let found = hits(
            &store,
            Box::new(Geo3dPolygonQuery::new("position", polygon.clone()).with_boost(boost)),
        );
        assert!(!found.is_empty());
        for (id, score) in found {
            assert!(
                (score - boost).abs() <= 1e-6,
                "doc {id}: {score}, boost {boost}"
            );
        }
    }
}

/// Only the BKD is read, as by the other `Geo3d` queries: a field that is
/// stored but not indexed matches nothing.
#[test]
fn a_field_that_is_not_indexed_matches_nothing() {
    let polygon = Geo3dPolygon::new(
        surface(&[(35.0, 139.0), (35.0, 140.0), (36.0, 140.0), (36.0, 139.0)]),
        vec![],
    )
    .unwrap();
    let store = empty_store(false, true, false);
    store
        .upsert_document(1, geo3d_doc(&[wgs84_to_ecef(35.5, 139.5, 0.0)]))
        .unwrap();
    store.commit().unwrap();
    let found = ids(
        &store,
        Box::new(Geo3dPolygonQuery::new("position", polygon)),
    );
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn construction_errors_name_the_reason() {
    let p = wgs84_to_ecef(35.0, 139.0, 0.0);
    let q = wgs84_to_ecef(36.0, 140.0, 0.0);
    let cases: [(&str, Vec<GeoEcefPoint>, &str); 3] = [
        (
            "wider than a hemisphere",
            surface(&[(0.0, -100.0), (0.0, 100.0), (10.0, 0.0)]),
            "not within a hemisphere",
        ),
        ("two vertices", vec![p, q], "at least 3 distinct directions"),
        (
            "the center",
            vec![p, GeoEcefPoint::new(0.0, 0.0, 0.0), q],
            "the center",
        ),
    ];
    for (name, exterior, reason) in cases {
        let error = Geo3dPolygon::new(exterior, vec![]).unwrap_err().to_string();
        assert!(error.contains(reason), "{name}: {error}");
    }
}
