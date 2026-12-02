//! Issue #1761: a polygon in the DSL, `field:geo3d_polygon((x, y, z, ...),
//! (x, y, z, ...))`: the first ring is the exterior and the others are
//! holes, each a list of ECEF vertices, of which only the direction from the
//! center counts. A point matches by its direction, at any height; one on an
//! exterior edge matches and one on a hole's edge does not; a polygon across
//! the antimeridian needs nothing special; and every hit scores the boost.
//!
//! Every case is searched through both DSL routes of `Engine::search`:
//! `query_dsl`, which the unified parser reads, and a lexical DSL query. The
//! coordinates are written with `{:?}`, which reads back as the same `f64`.

use std::sync::Arc;

use laurus::lexical::core::field::Geo3dOption;
use laurus::lexical::search::searcher::LexicalSearchQuery;
use laurus::storage::Storage;
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use laurus::util::ecef::wgs84_to_ecef;
use laurus::{
    Document, Engine, FieldOption, GeoEcefPoint, Schema, SearchRequestBuilder, TextOption,
};

/// The exterior: a square on the surface from (35, 139) to (36, 140).
fn exterior() -> Vec<GeoEcefPoint> {
    [(35.0, 139.0), (35.0, 140.0), (36.0, 140.0), (36.0, 139.0)]
        .iter()
        .map(|&(lat, lon)| wgs84_to_ecef(lat, lon, 0.0))
        .collect()
}

/// The hole: a square from (35.4, 139.4) to (35.6, 139.6).
fn hole() -> Vec<GeoEcefPoint> {
    [(35.4, 139.4), (35.4, 139.6), (35.6, 139.6), (35.6, 139.4)]
        .iter()
        .map(|&(lat, lon)| wgs84_to_ecef(lat, lon, 0.0))
        .collect()
}

/// The midpoint of the chord from `a` to `b`: on their edge's plane.
fn midway(a: GeoEcefPoint, b: GeoEcefPoint) -> GeoEcefPoint {
    GeoEcefPoint::new((a.x + b.x) / 2.0, (a.y + b.y) / 2.0, (a.z + b.z) / 2.0)
}

/// The documents: an id and a point of `pos`. Every point not meant to be
/// on the boundary is more than 1 km from it.
fn docs() -> Vec<(&'static str, GeoEcefPoint)> {
    let (exterior, hole) = (exterior(), hole());
    let inside = wgs84_to_ecef(35.2, 139.2, 0.0);
    vec![
        ("inside", inside),
        ("inside_high", wgs84_to_ecef(35.2, 139.2, 10_000.0)),
        (
            "far_side",
            GeoEcefPoint::new(-inside.x, -inside.y, -inside.z),
        ),
        ("in_hole", wgs84_to_ecef(35.5, 139.5, 0.0)),
        ("outside", wgs84_to_ecef(37.0, 139.5, 0.0)),
        ("on_edge", midway(exterior[0], exterior[1])),
        ("on_vertex", exterior[2]),
        ("on_hole_edge", midway(hole[1], hole[2])),
        ("east", wgs84_to_ecef(-15.0, 175.0, 0.0)),
        ("west", wgs84_to_ecef(-15.0, -175.0, 0.0)),
        ("zero", wgs84_to_ecef(-15.0, 0.0, 0.0)),
    ]
}

/// A ring of the DSL: `(x, y, z, ...)`.
fn ring(points: &[GeoEcefPoint]) -> String {
    let numbers: Vec<String> = points
        .iter()
        .flat_map(|p| {
            [
                format!("{:?}", p.x),
                format!("{:?}", p.y),
                format!("{:?}", p.z),
            ]
        })
        .collect();
    format!("({})", numbers.join(", "))
}

/// The polygon of `rings` on `pos`.
fn polygon(rings: &[Vec<GeoEcefPoint>]) -> String {
    let rings: Vec<String> = rings.iter().map(|r| ring(r)).collect();
    format!("pos:geo3d_polygon({})", rings.join(", "))
}

async fn engine() -> Engine {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    let schema = Schema::builder()
        .add_field("title", FieldOption::Text(TextOption::default()))
        .add_field("pos", FieldOption::Geo3d(Geo3dOption::default()))
        .build();
    let engine = Engine::new(storage, schema).await.unwrap();
    for (id, point) in docs() {
        let doc = Document::builder()
            .add_text("title", id)
            .add_geo_ecef("pos", point.x, point.y, point.z)
            .build();
        engine.put_document(id, doc).await.unwrap();
    }
    engine.commit().await.unwrap();
    engine
}

/// The ids and scores `dsl` finds through each DSL route, sorted by id, or
/// the error.
async fn search(
    engine: &Engine,
    dsl: &str,
) -> Vec<(&'static str, Result<Vec<(String, f32)>, String>)> {
    let routes = [
        ("query_dsl", SearchRequestBuilder::new().query_dsl(dsl)),
        (
            "lexical DSL",
            SearchRequestBuilder::new().lexical_query(LexicalSearchQuery::from(dsl)),
        ),
    ];
    let mut out = Vec::new();
    for (route, builder) in routes {
        let result = engine
            .search(builder.limit(100).build())
            .await
            .map(|response| {
                let mut hits: Vec<(String, f32)> = response
                    .results
                    .into_iter()
                    .map(|hit| (hit.id, hit.score))
                    .collect();
                hits.sort_by(|a, b| a.0.cmp(&b.0));
                hits
            })
            .map_err(|e| e.to_string());
        out.push((route, result));
    }
    out
}

/// The cases that do not find exactly `expected`, each scoring `score`,
/// through one of the two routes.
async fn wrong_cases(engine: &Engine, cases: &[(String, Vec<&str>, f32)]) -> Vec<String> {
    let mut wrong = Vec::new();
    for (dsl, expected, score) in cases {
        for (route, result) in search(engine, dsl).await {
            match result {
                Ok(hits) => {
                    let ids: Vec<&str> = hits.iter().map(|(id, _)| id.as_str()).collect();
                    let scores_ok = hits.iter().all(|(_, s)| (s - score).abs() < 1e-6);
                    if ids != *expected || !scores_ok {
                        wrong.push(format!(
                            "'{dsl}' through {route}: found {hits:?}, expected {expected:?} scoring {score}"
                        ));
                    }
                }
                Err(e) => wrong.push(format!("'{dsl}' through {route}: {e}")),
            }
        }
    }
    wrong
}

/// Issue #1761: a polygon with a hole matches the points whose direction is
/// inside it, at any height, and on its exterior's edges and vertices; not
/// those in the hole or on its edges, nor the far side. A closed ring reads
/// as the same ring unclosed, and a vertex as any point in its direction.
#[tokio::test(flavor = "multi_thread")]
async fn a_polygon_with_a_hole_in_the_dsl() {
    let engine = engine().await;
    let (exterior, hole) = (exterior(), hole());
    let close = |ring: &[GeoEcefPoint]| {
        let mut ring = ring.to_vec();
        ring.push(ring[0]);
        ring
    };
    let higher: Vec<GeoEcefPoint> = exterior
        .iter()
        .map(|p| GeoEcefPoint::new(2.0 * p.x, 2.0 * p.y, 2.0 * p.z))
        .collect();
    let expected = vec!["inside", "inside_high", "on_edge", "on_vertex"];
    let wrong = wrong_cases(
        &engine,
        &[
            (
                polygon(&[exterior.clone(), hole.clone()]),
                expected.clone(),
                1.0,
            ),
            (
                polygon(&[close(&exterior), close(&hole)]),
                expected.clone(),
                1.0,
            ),
            (polygon(&[higher, hole.clone()]), expected, 1.0),
            (
                polygon(std::slice::from_ref(&exterior)),
                vec![
                    "in_hole",
                    "inside",
                    "inside_high",
                    "on_edge",
                    "on_hole_edge",
                    "on_vertex",
                ],
                1.0,
            ),
        ],
    )
    .await;
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Issue #1761: a rectangle over the Pacific, from 170 degrees east to 170
/// degrees west, needs nothing special.
#[tokio::test(flavor = "multi_thread")]
async fn a_polygon_across_the_antimeridian_in_the_dsl() {
    let engine = engine().await;
    let pacific: Vec<GeoEcefPoint> = [
        (-20.0, 170.0),
        (-20.0, -170.0),
        (-10.0, -170.0),
        (-10.0, 170.0),
    ]
    .iter()
    .map(|&(lat, lon)| wgs84_to_ecef(lat, lon, 0.0))
    .collect();
    let wrong = wrong_cases(&engine, &[(polygon(&[pacific]), vec!["east", "west"], 1.0)]).await;
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Issue #1761: every hit scores the boost, which a group's `^` sets.
#[tokio::test(flavor = "multi_thread")]
async fn a_polygon_scores_its_boost() {
    let engine = engine().await;
    let boosted = format!("({})^2.5", polygon(&[exterior(), hole()]));
    let wrong = wrong_cases(
        &engine,
        &[(
            boosted,
            vec!["inside", "inside_high", "on_edge", "on_vertex"],
            2.5,
        )],
    )
    .await;
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Issue #1761: a count of numbers that is not a multiple of 3, a ring of
/// fewer than 3 directions, a polygon wider than a hemisphere and a polygon
/// with no field fail to parse, each saying why.
#[tokio::test(flavor = "multi_thread")]
async fn an_invalid_polygon_in_the_dsl_is_rejected() {
    let engine = engine().await;
    let exterior = exterior();
    let wide: Vec<GeoEcefPoint> = [(0.0, -100.0), (0.0, 100.0), (10.0, 0.0)]
        .iter()
        .map(|&(lat, lon)| wgs84_to_ecef(lat, lon, 0.0))
        .collect();
    let two = ring(&exterior[..2]);
    let mut wrong = Vec::new();
    for (dsl, reason) in [
        (
            "pos:geo3d_polygon((1, 2, 3, 4, 5, 6, 7))".to_string(),
            "x, y and z for each vertex",
        ),
        (
            format!("pos:geo3d_polygon({two})"),
            "at least 3 distinct directions",
        ),
        (polygon(&[wide]), "not within a hemisphere"),
        (
            polygon(std::slice::from_ref(&exterior)).replacen("pos:", "", 1),
            "explicit field prefix",
        ),
    ] {
        for (route, result) in search(&engine, &dsl).await {
            match result {
                Ok(hits) => wrong.push(format!("'{dsl}' through {route}: found {hits:?}")),
                Err(e) if e.contains(reason) => {}
                Err(e) => wrong.push(format!("'{dsl}' through {route}: {e}, expected {reason:?}")),
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Issue #1761: the polygon of the docs' examples (`concepts/query_dsl.md`
/// and `concepts/geo3d.md`), whose corners are those of the square from
/// (35, 139) to (36, 140) rounded to the metre, parses and matches the
/// points well inside it, at any height, and none well outside. The points
/// on the square's boundary are left out: the rounding moves the corners by
/// up to half a metre.
#[tokio::test(flavor = "multi_thread")]
async fn the_docs_example_matches() {
    let engine = engine().await;
    let example = "pos:geo3d_polygon((-3947453, 3431469, 3637867, -4006739, 3362054, 3637867, \
                   -3957385, 3320640, 3728192, -3898829, 3389200, 3728192))";
    let boundary = ["on_edge", "on_vertex"];
    let mut wrong = Vec::new();
    for (route, result) in search(&engine, example).await {
        match result {
            Ok(hits) => {
                let ids: Vec<&str> = hits
                    .iter()
                    .map(|(id, _)| id.as_str())
                    .filter(|id| !boundary.contains(id))
                    .collect();
                let expected = vec!["in_hole", "inside", "inside_high", "on_hole_edge"];
                if ids != expected {
                    wrong.push(format!("through {route}: {ids:?}, expected {expected:?}"));
                }
            }
            Err(e) => wrong.push(format!("through {route}: {e}")),
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
