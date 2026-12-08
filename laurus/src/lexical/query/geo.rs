//! Geographical search functionality for location-based queries.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

// Canonical GeoPoint definition lives in `crate::data` alongside DataValue.
// We re-export it here so that `use laurus::lexical::query::GeoPoint` keeps
// working for downstream callers.
pub use crate::data::GeoPoint;

use crate::error::Result;
use crate::lexical::index::structures::aabb::AABB;
use crate::lexical::index::structures::visitor::{CellRelation, IntersectVisitor};
use crate::lexical::query::Query;
use crate::lexical::query::geo_doc_values::{
    PointCheck, doc_values_matcher_scorer, doc_values_pay,
};
use crate::lexical::query::matcher::{Matcher, PreComputedMatcher};
use crate::lexical::query::planar_polygon::{PlanarPolygon, PlanarTolerance, ring_bounds};
use crate::lexical::query::polyline_tree::{PolylineTree, Volume};
use crate::lexical::query::scorer::{ConstantScorer, Scorer};
use crate::lexical::reader::{LexicalIndexReader, scan_doc_ids};

/// A 2D geographical bounding box, expressed as the south-west `min` corner
/// and the north-east `max` corner of a rectangle of latitudes and
/// longitudes.
///
/// The latitudes are the closed interval `[min.lat, max.lat]`; the
/// constructor returns `LaurusError::other` when `min.lat > max.lat`.
///
/// The longitudes run eastward from `min.lon` to `max.lon`. When
/// `min.lon > max.lon` the box crosses the antimeridian (±180°) and covers
/// `[min.lon, 180]` and `[-180, max.lon]`, the convention of GeoJSON
/// ([RFC 7946 section 5.2](https://datatracker.ietf.org/doc/html/rfc7946#section-5.2)),
/// so a map viewport over the Pacific is one box (Issue #1595). An edge on
/// exactly ±180° covers that meridian whichever sign a point is stored
/// with, as a circle in [`GeoDistanceQuery`] does.
///
/// The previous `top_left` / `bottom_right` representation was removed in
/// #297.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoBoundingBox {
    /// South-west corner: minimum latitude and the western edge's longitude.
    pub min: GeoPoint,
    /// North-east corner: maximum latitude and the eastern edge's longitude.
    pub max: GeoPoint,
}

/// The longitudes of a [`GeoBoundingBox`], as one or two disjoint closed
/// ranges, each within `[-180, 180]`. Returned by
/// [`GeoBoundingBox::lon_ranges`].
#[derive(Debug, Clone, Copy, PartialEq)]
struct LonRanges {
    /// The `len` ranges, as `(min_lon, max_lon)`.
    ranges: [(f64, f64); 2],
    len: usize,
}

impl LonRanges {
    fn one(range: (f64, f64)) -> Self {
        LonRanges {
            ranges: [range, range],
            len: 1,
        }
    }

    fn two(first: (f64, f64), second: (f64, f64)) -> Self {
        LonRanges {
            ranges: [first, second],
            len: 2,
        }
    }

    /// The ranges, the one that starts at the box's western edge first.
    fn iter(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        self.ranges[..self.len].iter().copied()
    }
}

impl GeoBoundingBox {
    /// Create a new bounding box from its south-west and north-east corners.
    ///
    /// Errors if `min.lat > max.lat`. `min.lon > max.lon` is a box that
    /// crosses the antimeridian; see [`GeoBoundingBox`].
    pub fn new(min: GeoPoint, max: GeoPoint) -> Result<Self> {
        if min.lat > max.lat {
            return Err(crate::error::LaurusError::other(format!(
                "min latitude {} must be <= max latitude {}",
                min.lat, max.lat
            )));
        }
        Ok(GeoBoundingBox { min, max })
    }

    /// The box's longitudes as closed ranges: `[min.lon, max.lon]`, or
    /// `[min.lon, 180]` and `[-180, max.lon]` when the box crosses the
    /// antimeridian. An edge on ±180° also covers the other sign of the
    /// same meridian (a point can be stored with either), unless the box
    /// is the whole circle `[-180, 180]`.
    fn lon_ranges(&self) -> LonRanges {
        let (min, max) = (self.min.lon, self.max.lon);
        if min > max {
            // Holds both signs of ±180 already.
            LonRanges::two((min, 180.0), (-180.0, max))
        } else if max >= 180.0 && min > -180.0 {
            LonRanges::two((min, max), (-180.0, -180.0))
        } else if min <= -180.0 && max < 180.0 {
            LonRanges::two((min, max), (180.0, 180.0))
        } else {
            LonRanges::one((min, max))
        }
    }

    /// Whether `point` lies inside the box, edges included.
    pub fn contains(&self, point: &GeoPoint) -> bool {
        self.lon_ranges().iter().any(|(min_lon, max_lon)| {
            point.within_bounds(self.min.lat, self.max.lat, min_lon, max_lon)
        })
    }

    /// Center of the bounding box, clamped to the valid lat/lon ranges as
    /// a defensive measure (a malformed box could in theory carry
    /// out-of-range corners). For a box that crosses the antimeridian the
    /// longitude is half the width east of the south-west corner, past
    /// ±180° if need be, so the center is inside the box.
    pub fn center(&self) -> GeoPoint {
        let center_lat = ((self.min.lat + self.max.lat) / 2.0).clamp(-90.0, 90.0);
        let mut center_lon = if self.min.lon > self.max.lon {
            self.min.lon + self.dimensions().0 / 2.0
        } else {
            (self.min.lon + self.max.lon) / 2.0
        };
        if center_lon > 180.0 {
            center_lon -= 360.0;
        }
        // Clamped to valid ranges, so the infallible constructor is fine.
        GeoPoint::new(center_lat, center_lon.clamp(-180.0, 180.0))
    }

    /// Width (lon span) and height (lat span) in degrees. The width of a
    /// box that crosses the antimeridian is the arc from its western edge
    /// eastward to its eastern edge.
    pub fn dimensions(&self) -> (f64, f64) {
        let mut width = self.max.lon - self.min.lon;
        if width < 0.0 {
            width += 360.0;
        }
        let height = self.max.lat - self.min.lat;
        (width, height)
    }

    /// Greatest great-circle distance from the box's center to any of its
    /// four corners, in meters.
    pub fn max_distance_from_center(&self) -> f64 {
        let center = self.center();
        let sw = self.min;
        let ne = self.max;
        // The bounding box invariant guarantees that swapping corners
        // produces in-range GeoPoints, so the infallible constructor is
        // appropriate here.
        let nw = GeoPoint::new(self.max.lat, self.min.lon);
        let se = GeoPoint::new(self.min.lat, self.max.lon);
        [&sw, &se, &nw, &ne]
            .iter()
            .map(|corner| center.distance_to(corner))
            .fold(0.0, f64::max)
    }
}

/// [`IntersectVisitor`] collecting `(doc_id, GeoPoint)` pairs for every
/// indexed point inside a closed 2D `[lat, lon]` box, reading the
/// coordinates straight from the BKD leaves (#1000).
///
/// `compare` never returns [`CellRelation::Inside`]: the `Inside` path
/// reports doc ids via `visit_inside` **without** coordinates, which the
/// geo queries need for exact haversine filtering and distance-based
/// scoring. Returning `Crosses` for a fully-contained cell only costs
/// pruning efficiency, never correctness (same pattern as geo3d's
/// `NearestVisitor` and the merge engine's `CollectPointsVisitor`).
#[derive(Debug)]
struct GeoBoxPointsVisitor {
    /// Closed lower bounds: `[min_lat, min_lon]`.
    min: [f64; 2],
    /// Closed upper bounds: `[max_lat, max_lon]`.
    max: [f64; 2],
    /// Collected in-box points, in BKD traversal order.
    hits: Vec<(u64, GeoPoint)>,
}

impl GeoBoxPointsVisitor {
    /// Create a visitor for the closed box `[min, max]` (both bounds
    /// inclusive, matching the previous `range_search(.., true, true)`).
    fn new(min_lat: f64, min_lon: f64, max_lat: f64, max_lon: f64) -> Self {
        GeoBoxPointsVisitor {
            min: [min_lat, min_lon],
            max: [max_lat, max_lon],
            hits: Vec::new(),
        }
    }

    /// Consume the visitor and return the collected `(doc_id, point)`
    /// pairs, sorted by doc id. Deliberately **not** deduplicated: a
    /// multi-valued field (#1174) legitimately contributes several points
    /// per document, and the distance query pre-filters by a rectangle
    /// around the circle, so keeping only the first BKD-traversal point
    /// could drop a document whose first point lies in a rectangle corner
    /// while a later one lies inside the circle. `find_matches` dedups
    /// after evaluating every point, keeping the closest.
    fn into_candidates(mut self) -> Vec<(u64, GeoPoint)> {
        self.hits.sort_by_key(|(doc_id, _)| *doc_id);
        self.hits
    }
}

impl IntersectVisitor for GeoBoxPointsVisitor {
    fn compare(&self, cell: &AABB) -> CellRelation {
        debug_assert_eq!(cell.num_dims(), 2, "GeoBoxPointsVisitor expects a 2D BKD");
        let cell_min = cell.min();
        let cell_max = cell.max();
        let disjoint =
            (0..2).any(|dim| cell_max[dim] < self.min[dim] || cell_min[dim] > self.max[dim]);
        if disjoint {
            CellRelation::Outside
        } else {
            // Always Crosses, even for contained cells: the geo queries
            // need the per-point coordinates the Inside path withholds.
            CellRelation::Crosses
        }
    }

    fn visit_inside(&mut self, _doc_id: u64) {
        // Unreachable in practice — `compare` never returns Inside —
        // but if a future BKD impl chooses to call this we ignore the
        // hit (we have no coordinates to record).
    }

    fn visit(&mut self, doc_id: u64, point: &[f64]) {
        let inside = (0..2).all(|dim| point[dim] >= self.min[dim] && point[dim] <= self.max[dim]);
        if inside {
            self.hits.push((doc_id, GeoPoint::new(point[0], point[1])));
        }
    }
}

/// A geographical distance query that finds documents within a certain distance of a point.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeoDistanceQuery {
    /// Field containing geographical coordinates
    field: String,
    /// Center point for the search
    center: GeoPoint,
    /// Maximum distance in meters
    distance_m: f64,
    /// Boost factor for the query
    boost: f32,
}

impl GeoDistanceQuery {
    /// Create a new geo distance query.
    pub fn new<F: Into<String>>(field: F, center: GeoPoint, distance_m: f64) -> Self {
        GeoDistanceQuery {
            field: field.into(),
            center,
            distance_m,
            boost: 1.0,
        }
    }

    /// Create a geo distance query from raw lat/lon coordinates.
    ///
    /// Validates the latitude / longitude bounds via [`GeoPoint::try_new`]
    /// (`-90 <= lat <= 90`, `-180 <= lon <= 180`) and returns
    /// `LaurusError::other` for out-of-range values.
    ///
    /// # Arguments
    ///
    /// * `field` - The field containing geographical coordinates.
    /// * `lat` - Center latitude in degrees (`-90` to `90`).
    /// * `lon` - Center longitude in degrees (`-180` to `180`).
    /// * `distance_m` - Maximum distance from the centre in meters.
    ///
    /// # Example
    ///
    /// ```rust
    /// use laurus::lexical::query::GeoDistanceQuery;
    ///
    /// let query =
    ///     GeoDistanceQuery::within_radius("location", 40.7128, -74.0060, 10_000.0).unwrap();
    /// ```
    pub fn within_radius<F: Into<String>>(
        field: F,
        lat: f64,
        lon: f64,
        distance_m: f64,
    ) -> Result<Self> {
        let center = GeoPoint::try_new(lat, lon)?;
        Ok(GeoDistanceQuery::new(field, center, distance_m))
    }

    /// Set the boost factor.
    pub fn with_boost(mut self, boost: f32) -> Self {
        self.boost = boost;
        self
    }

    /// Get the field name.
    pub fn field(&self) -> &str {
        &self.field
    }

    /// Get the center point.
    pub fn center(&self) -> GeoPoint {
        self.center
    }

    /// Get the search distance in meters.
    pub fn distance_m(&self) -> f64 {
        self.distance_m
    }

    /// Find matching documents and their distances using spatial indexing.
    pub fn find_matches(&self, reader: &dyn LexicalIndexReader) -> Result<Vec<GeoMatch>> {
        let mut matches = Vec::new();

        // The lat/lon rectangle(s) enclosing the circle, for BKD pruning.
        let bounds = self.cap_bounds();

        // Get candidates from the index. Every point is evaluated — a
        // document may appear several times (multi-valued field, #1174;
        // multi-segment reader) and is deduplicated *after* the radius
        // test below so a far-away point never shadows a matching one.
        let candidates = self.get_spatial_candidates(reader, &bounds)?;

        for (doc_id, point) in candidates {
            let distance = self.center.distance_to(&point);
            if distance <= self.distance_m {
                matches.push(GeoMatch {
                    doc_id,
                    point,
                    distance_m: distance,
                    relevance_score: distance_score(distance, self.distance_m),
                });
            }
        }

        Ok(closest_per_document(matches))
    }

    /// The lat/lon rectangle(s) enclosing the spherical cap of radius
    /// `distance_m` around `center`, used to prune the BKD before the exact
    /// haversine test in [`find_matches`](Self::find_matches).
    ///
    /// The cap is bounded exactly, on the same sphere as
    /// [`GeoPoint::distance_to`] (#1593):
    ///
    /// * latitude spans `center.lat ± δ` where `δ = distance_m / R` in degrees;
    /// * if that span reaches a pole the cap wraps around it and every
    ///   longitude is in range;
    /// * otherwise the cap's widest longitude extent is
    ///   `Δλ = asin(sin δ / cos φ)` (not at the centre's latitude but nearer the
    ///   pole, so `δ / cos φ` would be too narrow), and `center.lon ± Δλ` is
    ///   split in two when it crosses the antimeridian.
    ///
    /// The previous `111 km/°` box clamped longitude to `[-180, 180]`, so a
    /// circle crossing the antimeridian, containing a pole, or large at high
    /// latitude lost the matches outside the box before the exact test ran.
    fn cap_bounds(&self) -> CapBounds {
        if self.distance_m.is_nan() || self.distance_m <= 0.0 {
            // Zero, negative or NaN radius: only the centre itself can match.
            return CapBounds {
                min_lat: self.center.lat,
                max_lat: self.center.lat,
                lon_ranges: vec![(self.center.lon, self.center.lon)],
            };
        }

        let delta_rad = self.distance_m / EARTH_RADIUS_M;
        if delta_rad >= std::f64::consts::PI {
            return CapBounds::whole_sphere();
        }
        let delta_deg = delta_rad.to_degrees();

        let min_lat = self.center.lat - delta_deg;
        let max_lat = self.center.lat + delta_deg;
        if min_lat <= -90.0 || max_lat >= 90.0 {
            // The cap contains a pole: every meridian passes through it.
            return CapBounds {
                min_lat: min_lat.max(-90.0),
                max_lat: max_lat.min(90.0),
                lon_ranges: vec![(-180.0, 180.0)],
            };
        }

        // cos φ > 0 here because |center.lat| < 90 - δ. The ratio is < 1 for
        // the same reason, but clamp it so rounding never yields NaN.
        let ratio = (delta_rad.sin() / self.center.lat.to_radians().cos()).min(1.0);
        let lon_delta = ratio.asin().to_degrees();
        if lon_delta >= 180.0 {
            return CapBounds {
                min_lat,
                max_lat,
                lon_ranges: vec![(-180.0, 180.0)],
            };
        }

        CapBounds::with_lon_span(
            min_lat,
            max_lat,
            self.center.lon - lon_delta,
            self.center.lon + lon_delta,
        )
    }

    /// Get spatial candidates from the index within the cap bounds.
    fn get_spatial_candidates(
        &self,
        reader: &dyn LexicalIndexReader,
        bounds: &CapBounds,
    ) -> Result<Vec<(u64, GeoPoint)>> {
        let mut candidates = Vec::new();

        // Try to use BKD tree for efficient candidate retrieval. The
        // coordinates come straight from the BKD leaves via the visitor
        // — no stored-document probes, so `indexed = true, stored =
        // false` geo fields work too (#1000). One traversal per longitude
        // range: two when the cap crosses the antimeridian.
        if let Some(bkd_tree) = reader.get_bkd_tree(&self.field)? {
            for &(min_lon, max_lon) in &bounds.lon_ranges {
                let mut visitor =
                    GeoBoxPointsVisitor::new(bounds.min_lat, min_lon, bounds.max_lat, max_lon);
                bkd_tree.intersect(&mut visitor)?;
                candidates.extend(visitor.into_candidates());
            }
            candidates.sort_by_key(|(doc_id, _)| *doc_id);
            return Ok(candidates);
        }

        // Fallback: scan the stored documents present in this reader
        // (segment-bounded under the fanout; correct for sparse id
        // spaces — #996).
        for doc_id in scan_doc_ids(reader)? {
            // Get the document
            if let Some(doc) = reader.document(doc_id)? {
                // Get the geo field value
                if let Some(field_value) = doc.get_field(&self.field) {
                    // A multi-valued field (#1174) contributes every point;
                    // `find_matches` keeps the closest one per document.
                    for geo_point in stored_geo_points(field_value) {
                        // First check bounding box for efficiency, then exact distance
                        if bounds.contains(&geo_point) {
                            let distance = self.center.distance_to(&geo_point);
                            // Double-check with exact distance calculation
                            if distance <= self.distance_m {
                                candidates.push((doc_id, geo_point));
                            }
                        }
                    }
                }
            }
        }

        Ok(candidates)
    }
}

/// The relation of the closed box from `min` to `max` (`[lat, lon]`) to the
/// cell from `cell_min` to `cell_max`, for an estimate of the points a walk
/// visits (Issue #1951).
fn relate_box(cell_min: &[f64], cell_max: &[f64], min: [f64; 2], max: [f64; 2]) -> CellRelation {
    if (0..2).any(|dim| cell_max[dim] < min[dim] || cell_min[dim] > max[dim]) {
        CellRelation::Outside
    } else if (0..2).all(|dim| cell_min[dim] >= min[dim] && cell_max[dim] <= max[dim]) {
        CellRelation::Inside
    } else {
        CellRelation::Crosses
    }
}

/// `reader`'s tree of `field`, for an estimate of the points a walk of it
/// visits (Issue #1951), or `None` when the field has no DocValues, which a
/// check needs, or no tree.
fn estimate_tree(
    reader: &dyn LexicalIndexReader,
    field: &str,
) -> Result<Option<std::sync::Arc<dyn crate::lexical::index::structures::bkd_tree::BKDTree>>> {
    if !reader.has_doc_values(field)? {
        return Ok(None);
    }
    reader.get_bkd_tree(field)
}

/// About how many points the walks of the boxes of latitudes `min_lat` to
/// `max_lat` across each of `lon_ranges` match on `reader`'s tree of
/// `field`, one walk per range as the distance and bounding box queries
/// make them (Issue #1951), or `None` as [`estimate_tree`] gives no tree,
/// or the tree cannot tell.
fn lat_lon_boxes_estimate(
    reader: &dyn LexicalIndexReader,
    field: &str,
    min_lat: f64,
    max_lat: f64,
    lon_ranges: impl IntoIterator<Item = (f64, f64)>,
) -> Result<Option<u64>> {
    let Some(tree) = estimate_tree(reader, field)? else {
        return Ok(None);
    };
    let mut estimate = 0_u64;
    for (min_lon, max_lon) in lon_ranges {
        let (min, max) = ([min_lat, min_lon], [max_lat, max_lon]);
        let Some(points) = lat_lon_estimate(tree.as_ref(), &|cell_min, cell_max| {
            relate_box(cell_min, cell_max, min, max)
        })?
        else {
            return Ok(None);
        };
        estimate = estimate.saturating_add(points);
    }
    Ok(Some(estimate))
}

/// About how many points one walk of `reader`'s tree of `field` matches,
/// relating cells as `relate` does (Issue #1951), or `None` as
/// [`estimate_tree`] gives no tree, or the tree cannot tell.
fn related_estimate(
    reader: &dyn LexicalIndexReader,
    field: &str,
    relate: &dyn Fn(&[f64], &[f64]) -> CellRelation,
) -> Result<Option<u64>> {
    match estimate_tree(reader, field)? {
        Some(tree) => lat_lon_estimate(tree.as_ref(), relate),
        None => Ok(None),
    }
}

/// About how many points `tree` holds in the cells `relate` takes in
/// (Issue #1951), or `None` when the tree cannot tell or a cell has other
/// than the two dimensions of latitude and longitude, as the tree of a
/// numeric field given a geo query does: such a query walks the tree, as
/// it did before.
fn lat_lon_estimate(
    tree: &dyn crate::lexical::index::structures::bkd_tree::BKDTree,
    relate: &dyn Fn(&[f64], &[f64]) -> CellRelation,
) -> Result<Option<u64>> {
    let other_dimensions = std::cell::Cell::new(false);
    let estimate = tree.estimate_point_count(&|min, max| {
        if min.len() == 2 && max.len() == 2 {
            relate(min, max)
        } else {
            other_dimensions.set(true);
            CellRelation::Outside
        }
    })?;
    Ok(estimate.filter(|_| !other_dimensions.get()))
}

/// The matcher and scorer of a geo query on `field` that check the
/// documents they are asked about with the [`PointCheck`] `check` makes
/// (Issue #1951): when checking a lead of `lead_cost` from DocValues pays
/// against the index's `index_estimate` at the check's
/// [`PointCheck::CANDIDATES_PER_INDEX_POINT`], and `reader`'s columns of `field`
/// hold the same points as its trees. `max_score` bounds the check's
/// scores, before `boost`. `None` otherwise: the query walks its tree.
fn checked_from_doc_values<C: PointCheck>(
    reader: &dyn LexicalIndexReader,
    field: &str,
    lead_cost: u64,
    index_estimate: u64,
    boost: f32,
    max_score: f32,
    check: impl FnOnce() -> C,
) -> Result<Option<crate::lexical::query::MatcherScorer>> {
    if !doc_values_pay(lead_cost, index_estimate, C::CANDIDATES_PER_INDEX_POINT) {
        return Ok(None);
    }
    let Some(values) = reader.point_doc_values(field)? else {
        return Ok(None);
    };
    if !values.hold_the_trees_geo_points() {
        return Ok(None);
    }
    Ok(Some(doc_values_matcher_scorer(
        values,
        check(),
        boost,
        max_score,
    )))
}

/// The smaller of `best` and `rank` by `total_cmp`, `best` on a tie: the
/// rank a walk keeps for a document, which sorts its matches by doc id
/// and rank and keeps the first.
fn closer(best: Option<f64>, rank: f64) -> Option<f64> {
    Some(match best {
        Some(best) if best.total_cmp(&rank).is_le() => best,
        _ => rank,
    })
}

/// The test of a [`GeoDistanceQuery`] on a document's points, for its check
/// from DocValues (Issue #1951): that of [`GeoDistanceQuery::find_matches`],
/// in the bounds of the cap and within the radius, ranked by distance.
#[derive(Debug)]
struct DistanceCheck {
    center: GeoPoint,
    distance_m: f64,
    bounds: CapBounds,
}

impl PointCheck for DistanceCheck {
    /// One per point: the walk took 126 to 144 ns per estimated point and
    /// the check about 210 ns per document of a lead of 333,000, for which
    /// the check paid below 0.67 (one segment) and 0.93 (ten) documents per
    /// point, and below 2.0 and 2.3 for a lead of 20,000, whose lookups
    /// stay in the cache.
    const CANDIDATES_PER_INDEX_POINT: (u64, u64) = (1, 1);

    fn best_rank(&self, value: &crate::data::DataValue) -> Option<f64> {
        let mut best: Option<f64> = None;
        for point in stored_geo_points(value) {
            if !self.bounds.contains(&point) {
                continue;
            }
            let distance = self.center.distance_to(&point);
            if distance <= self.distance_m {
                best = closer(best, distance);
            }
        }
        best
    }

    fn score(&self, rank: f64) -> f32 {
        distance_score(rank, self.distance_m)
    }
}

/// The test of a [`GeoBoundingBoxQuery`] on a document's points, for its
/// check from DocValues (Issue #1951): that of
/// [`GeoBoundingBoxQuery::find_matches`], inside the box, ranked by the
/// distance to its center.
#[derive(Debug)]
struct BoxCheck {
    bounding_box: GeoBoundingBox,
    center: GeoPoint,
    /// The box's largest distance from its center, which scores a match.
    max_distance: f64,
}

impl BoxCheck {
    fn new(bounding_box: &GeoBoundingBox) -> Self {
        BoxCheck {
            bounding_box: bounding_box.clone(),
            center: bounding_box.center(),
            max_distance: bounding_box.max_distance_from_center(),
        }
    }
}

impl PointCheck for BoxCheck {
    /// One per point, as a circle's: the walk scores every point inside by
    /// its distance from the center, taking 132 to 169 ns per estimated
    /// point, and the check paid below 0.72 and 1.1 documents per point
    /// for a lead of 333,000 (one and ten segments).
    const CANDIDATES_PER_INDEX_POINT: (u64, u64) = (1, 1);

    fn best_rank(&self, value: &crate::data::DataValue) -> Option<f64> {
        let mut best: Option<f64> = None;
        for point in stored_geo_points(value) {
            if self.bounding_box.contains(&point) {
                best = closer(best, self.center.distance_to(&point));
            }
        }
        best
    }

    fn score(&self, rank: f64) -> f32 {
        box_score(rank, self.max_distance)
    }
}

/// The score of a match at `distance` metres from the center of a box
/// whose corners lie at most `max_distance` metres from it: `1` at the
/// center, falling linearly to `0` at the farthest corner. Every point of a
/// box with zero size is its center, even when rounding makes the distance
/// nonzero (±180° stored with the other sign).
fn box_score(distance: f64, max_distance: f64) -> f32 {
    if distance == 0.0 || max_distance == 0.0 {
        1.0
    } else {
        ((max_distance - distance) / max_distance).max(0.0) as f32
    }
}

/// The test of a [`GeoPolygonQuery`] on a document's points, for its check
/// from DocValues (Issue #1951): that of [`GeoPolygonQuery::find_doc_ids`],
/// a point inside the polygon. Every match ranks and scores alike.
#[derive(Debug)]
struct PolygonCheck {
    polygon: std::sync::Arc<GeoPolygon>,
}

impl PointCheck for PolygonCheck {
    /// A quarter per point: the walk takes the cells inside the polygon
    /// whole, neither testing nor scoring their points, so it took 37 to 50
    /// ns per estimated point, about a third of a circle's, and the check
    /// paid below about 0.2 and 0.3 documents per point for a lead of
    /// 333,000 (one and ten segments), as a circle's paid below 0.67 and
    /// 0.93 for its one per point.
    const CANDIDATES_PER_INDEX_POINT: (u64, u64) = (1, 4);

    fn best_rank(&self, value: &crate::data::DataValue) -> Option<f64> {
        stored_geo_points(value)
            .any(|point| self.polygon.contains_lat_lon(point.lat, point.lon))
            .then_some(0.0)
    }

    fn score(&self, _rank: f64) -> f32 {
        1.0
    }
}

/// The test of a [`GeoPolylineQuery`] on a document's points, for its check
/// from DocValues (Issue #1951): that of [`GeoPolylineQuery::find_matches`],
/// within the distance of the polyline, ranked by that distance; nothing
/// for a negative or NaN distance.
#[derive(Debug)]
struct PolylineCheck {
    polyline: std::sync::Arc<GeoPolyline>,
    /// The bounds of each edge for the distance.
    bounds: std::sync::Arc<[CapBounds]>,
    distance_m: f64,
}

impl PointCheck for PolylineCheck {
    /// Two per point: the walk takes no cell whole and measures every point
    /// of the leaves it crosses, about twice the half of each that the
    /// estimate counts. It took 313 to 501 ns per estimated point for 3
    /// edges and 1.3 to 1.5 µs for 40, and the check paid below 1.2 to 2.0
    /// documents per point for 3 edges and 4.3 to 4.8 for 40, for a lead of
    /// 333,000.
    const CANDIDATES_PER_INDEX_POINT: (u64, u64) = (2, 1);

    /// A negative or NaN distance holds nothing, as the walk, which it
    /// skips: `nearest_within` finds no point within it.
    fn best_rank(&self, value: &crate::data::DataValue) -> Option<f64> {
        let mut best: Option<f64> = None;
        for point in stored_geo_points(value) {
            if let Some(distance) =
                self.polyline
                    .nearest_within(&point, &self.bounds, self.distance_m)
            {
                best = closer(best, distance);
            }
        }
        best
    }

    fn score(&self, rank: f64) -> f32 {
        distance_score(rank, self.distance_m)
    }
}

/// The score of a match at `distance` metres of a query reaching `radius`
/// metres: `1` at distance 0, falling linearly to `0` at the radius.
fn distance_score(distance: f64, radius: f64) -> f32 {
    if distance == 0.0 {
        1.0
    } else {
        (1.0 - (distance / radius)).max(0.0) as f32
    }
}

/// `matches` with the closest one per document only, closest first.
/// Multi-segment readers and multi-valued fields can produce several
/// matches per document.
fn closest_per_document(mut matches: Vec<GeoMatch>) -> Vec<GeoMatch> {
    matches.sort_by(|a, b| {
        a.doc_id
            .cmp(&b.doc_id)
            .then_with(|| a.distance_m.total_cmp(&b.distance_m))
    });
    matches.dedup_by_key(|m| m.doc_id);
    // Sort by distance (closest first), then by relevance score
    matches.sort_by(|a, b| {
        a.distance_m
            .total_cmp(&b.distance_m)
            .then_with(|| b.relevance_score.total_cmp(&a.relevance_score))
    });
    matches
}

/// Lat/lon bounds of a spherical cap: one latitude span and one or two
/// closed longitude ranges (two when the cap crosses the antimeridian).
/// Built by [`GeoDistanceQuery::cap_bounds`], and for each edge of a
/// [`GeoPolyline`].
#[derive(Debug, Clone, PartialEq)]
struct CapBounds {
    min_lat: f64,
    max_lat: f64,
    /// Closed `(min_lon, max_lon)` ranges, each within `[-180, 180]`.
    lon_ranges: Vec<(f64, f64)>,
}

impl CapBounds {
    fn whole_sphere() -> Self {
        CapBounds {
            min_lat: -90.0,
            max_lat: 90.0,
            lon_ranges: vec![(-180.0, 180.0)],
        }
    }

    /// The bounds of the latitudes `[min_lat, max_lat]` and of the
    /// longitudes eastward from `min_lon` to `max_lon`, which may go past
    /// ±180 on one side and are split there; a span of 360 degrees or more
    /// is every longitude.
    fn with_lon_span(min_lat: f64, max_lat: f64, min_lon: f64, max_lon: f64) -> Self {
        // `<=` / `>=`: a range ending exactly on the antimeridian also
        // covers the point stored with the other sign (-180 == 180).
        let lon_ranges = if max_lon - min_lon >= 360.0 {
            vec![(-180.0, 180.0)]
        } else if min_lon <= -180.0 {
            vec![(-180.0, max_lon), (min_lon + 360.0, 180.0)]
        } else if max_lon >= 180.0 {
            vec![(min_lon, 180.0), (-180.0, max_lon - 360.0)]
        } else {
            vec![(min_lon, max_lon)]
        };
        CapBounds {
            min_lat,
            max_lat,
            lon_ranges,
        }
    }

    /// Whether the bounds meet the closed cell from `min` to `max`
    /// (`[lat, lon]`, longitudes within `[-180, 180]`).
    fn meets(&self, min: &[f64], max: &[f64]) -> bool {
        max[0] >= self.min_lat
            && min[0] <= self.max_lat
            && self
                .lon_ranges
                .iter()
                .any(|&(min_lon, max_lon)| max[1] >= min_lon && min[1] <= max_lon)
    }

    /// Whether `point` lies inside the bounds (closed on every edge).
    fn contains(&self, point: &GeoPoint) -> bool {
        point.lat >= self.min_lat
            && point.lat <= self.max_lat
            && self
                .lon_ranges
                .iter()
                .any(|&(min_lon, max_lon)| point.lon >= min_lon && point.lon <= max_lon)
    }
}

/// The 2-D points held by a stored geo field value: one for
/// [`DataValue::Geo`](crate::data::DataValue::Geo), each element of a
/// [`DataValue::GeoArray`](crate::data::DataValue::GeoArray) (#1174), and
/// none for any other variant. Shared by the stored-fields fallbacks of the
/// distance and bounding-box queries.
fn stored_geo_points(value: &crate::data::DataValue) -> impl Iterator<Item = GeoPoint> + '_ {
    use crate::data::DataValue;

    let points: &[GeoPoint] = match value {
        DataValue::Geo(p) => std::slice::from_ref(p),
        DataValue::GeoArray(arr) => arr,
        _ => &[],
    };
    points.iter().copied()
}

#[cfg(test)]
impl GeoDistanceQuery {
    /// Calculate relevance score based on distance (closer = higher score).
    fn calculate_distance_score(&self, distance_m: f64) -> f32 {
        if distance_m > self.distance_m {
            return 0.0;
        }

        // Linear decay: score = 1.0 at center, 0.0 at max distance
        let normalized_distance = distance_m / self.distance_m;
        (1.0 - normalized_distance) as f32
    }

    /// Calculate enhanced relevance score with multiple factors.
    fn calculate_distance_score_enhanced(&self, distance_m: f64, point: &GeoPoint) -> f32 {
        if distance_m > self.distance_m {
            return 0.0;
        }

        // Base distance score (exponential decay for better distance weighting)
        let normalized_distance = distance_m / self.distance_m;
        let base_score = (-2.0 * normalized_distance).exp() as f32;

        // Precision bonus for exact location matches (within 100 m)
        let precision_bonus = if distance_m < 100.0 { 0.1 } else { 0.0 };

        // Geographic relevance bonus (e.g., prefer points in certain regions)
        let geo_bonus = self.calculate_geographic_relevance(point);

        // Population density estimation (simulated)
        let density_bonus = self.estimate_population_density(point) * 0.05;

        (base_score + precision_bonus + geo_bonus + density_bonus).min(1.0)
    }

    /// Calculate geographic relevance based on point characteristics.
    fn calculate_geographic_relevance(&self, point: &GeoPoint) -> f32 {
        // Bonus for points in certain latitudinal zones (e.g., temperate zones)
        let lat_abs = point.lat.abs();
        let temperate_bonus = if lat_abs > 23.5 && lat_abs < 66.5 {
            0.05
        } else {
            0.0
        };

        // Bonus for points near major meridians or equator
        let meridian_bonus = if point.lon.abs() % 15.0 < 1.0 {
            0.02
        } else {
            0.0
        };
        let equator_bonus = if point.lat.abs() < 5.0 { 0.03 } else { 0.0 };

        temperate_bonus + meridian_bonus + equator_bonus
    }

    /// Estimate population density bonus (simplified simulation).
    fn estimate_population_density(&self, point: &GeoPoint) -> f32 {
        // Simplified heuristic: higher density near major coordinates
        let lat_density = (1.0 - (point.lat.abs() / 90.0)) as f32;
        let lon_density = (1.0 - (point.lon.abs() / 180.0)) as f32;

        // Coastal bonus (simplified: points near 0° longitude or specific latitudes)
        let coastal_bonus = if point.lon.abs() < 10.0 || (point.lat.abs() - 40.0).abs() < 5.0 {
            0.2
        } else {
            0.0
        };

        ((lat_density + lon_density) / 2.0 + coastal_bonus).min(1.0)
    }
}

impl Query for GeoDistanceQuery {
    fn field(&self) -> Option<&str> {
        Some(&self.field)
    }

    fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
        let matches = self.find_matches(reader)?;
        Ok(Box::new(GeoMatcher::new(matches)))
    }

    fn scorer(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
        let matches = self.find_matches(reader)?;
        Ok(Box::new(GeoScorer::new(matches, self.boost)))
    }

    fn matcher_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
    ) -> Result<(Box<dyn Matcher>, Box<dyn Scorer>)> {
        // Run the candidate scan once and share it (#996): the scorer's
        // per-doc distance scores derive from the same matches the
        // matcher iterates, so ranking is identical to building them
        // independently.
        let matches = self.find_matches(reader)?;
        Ok((
            Box::new(GeoMatcher::new(matches.clone())),
            Box::new(GeoScorer::new(matches, self.boost)),
        ))
    }

    /// The points in the bounds of the cap, which the walks of
    /// [`find_matches`](Self::find_matches) visit (Issue #1951).
    fn index_cost_estimate(&self, reader: &dyn LexicalIndexReader) -> Result<Option<u64>> {
        let bounds = self.cap_bounds();
        lat_lon_boxes_estimate(
            reader,
            &self.field,
            bounds.min_lat,
            bounds.max_lat,
            bounds.lon_ranges.iter().copied(),
        )
    }

    /// A check of each document's points from DocValues, with the test and
    /// the score of [`find_matches`](Self::find_matches) (Issue #1951),
    /// when every segment's column holds the points of its tree. Its scores
    /// are at most 1, at the center, before the boost.
    fn doc_values_matcher_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
        lead_cost: u64,
        index_estimate: u64,
    ) -> Result<Option<crate::lexical::query::MatcherScorer>> {
        checked_from_doc_values(
            reader,
            &self.field,
            lead_cost,
            index_estimate,
            self.boost,
            1.0,
            || DistanceCheck {
                center: self.center,
                distance_m: self.distance_m,
                bounds: self.cap_bounds(),
            },
        )
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    fn clone_box(&self) -> Box<dyn Query> {
        Box::new(self.clone())
    }

    fn description(&self) -> String {
        format!(
            "GeoDistanceQuery(field: {}, center: {:?}, distance: {}m)",
            self.field, self.center, self.distance_m
        )
    }

    fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
        Ok(self.distance_m <= 0.0)
    }

    fn cost(&self, reader: &dyn LexicalIndexReader) -> Result<u64> {
        // Geo queries can be expensive depending on the spatial index
        let doc_count = reader.doc_count() as u32;
        Ok(doc_count as u64 * 2) // Moderate cost
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn cache_key(&self) -> Option<String> {
        // Field + center + radius determine the matched set; boost is
        // score-only and excluded. `{:?}` renders the f64 coordinates
        // deterministically.
        Some(format!(
            "geodist|{:?}|{:?}|{:?}",
            self.field, self.center, self.distance_m
        ))
    }
}

/// A geographical bounding box query.
///
/// This query matches documents with coordinates within a rectangular bounding box
/// defined by its south-west and north-east corners, edges included. A box with
/// `min.lon > max.lon` crosses the antimeridian, and an edge on ±180° also covers
/// points stored with the other sign; see [`GeoBoundingBox`].
///
/// # Scoring Behavior
///
/// Documents within the bounding box are scored based on their distance from the
/// bounding box center. Documents closer to the center receive higher scores.
/// This allows for relevance ranking even when all results are within the box.
///
/// - Score range: 0.0 to 1.0
/// - Documents at the center: score ≈ 1.0
/// - Documents at the edges: score decreases based on distance from center
///
/// If you need all documents within the box to have equal scores, consider using
/// a constant score wrapper or filtering approach instead.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeoBoundingBoxQuery {
    /// Field containing geographical coordinates
    field: String,
    /// Bounding box for the search
    bounding_box: GeoBoundingBox,
    /// Boost factor for the query
    boost: f32,
}

impl GeoBoundingBoxQuery {
    /// Create a new geo bounding box query.
    pub fn new<F: Into<String>>(field: F, bounding_box: GeoBoundingBox) -> Self {
        GeoBoundingBoxQuery {
            field: field.into(),
            bounding_box,
            boost: 1.0,
        }
    }

    /// Create a geo bounding box query from raw lat/lon corner coordinates.
    ///
    /// Validates that each corner falls within the latitude / longitude
    /// bounds (via [`GeoPoint::try_new`]) and that `min_lat <= max_lat`
    /// (via [`GeoBoundingBox::new`]). `min_lon > max_lon` is a box that
    /// crosses the antimeridian.
    ///
    /// # Arguments
    ///
    /// * `field` - The field containing geographical coordinates.
    /// * `min_lat` - Minimum (south) latitude.
    /// * `min_lon` - Western edge: the longitude the box starts at.
    /// * `max_lat` - Maximum (north) latitude.
    /// * `max_lon` - Eastern edge: the longitude the box ends at, going east
    ///   from `min_lon`.
    ///
    /// # Example
    ///
    /// ```rust
    /// use laurus::lexical::query::GeoBoundingBoxQuery;
    ///
    /// let query = GeoBoundingBoxQuery::within_bounding_box(
    ///     "location", 40.0, -75.0, 41.0, -74.0,
    /// ).unwrap();
    ///
    /// // Over the Pacific, from 175 degrees east to 175 degrees west.
    /// let across = GeoBoundingBoxQuery::within_bounding_box(
    ///     "location", -20.0, 175.0, -15.0, -175.0,
    /// ).unwrap();
    /// ```
    pub fn within_bounding_box<F: Into<String>>(
        field: F,
        min_lat: f64,
        min_lon: f64,
        max_lat: f64,
        max_lon: f64,
    ) -> Result<Self> {
        let min = GeoPoint::try_new(min_lat, min_lon)?;
        let max = GeoPoint::try_new(max_lat, max_lon)?;
        let bbox = GeoBoundingBox::new(min, max)?;
        Ok(GeoBoundingBoxQuery::new(field, bbox))
    }

    /// Set the boost factor.
    pub fn with_boost(mut self, boost: f32) -> Self {
        self.boost = boost;
        self
    }

    /// Get the field name.
    pub fn field(&self) -> &str {
        &self.field
    }

    /// Get the bounding box.
    pub fn bounding_box(&self) -> &GeoBoundingBox {
        &self.bounding_box
    }

    /// Find matching documents within the bounding box.
    pub fn find_matches(&self, reader: &dyn LexicalIndexReader) -> Result<Vec<GeoMatch>> {
        let mut matches = Vec::new();

        // Get candidates from the spatial index. Every point is evaluated
        // and documents are deduplicated afterwards (see the distance
        // query for why).
        let candidates = self.get_candidates_in_bounds(reader)?;

        let center = self.bounding_box.center();
        let max_distance = self.bounding_box.max_distance_from_center();
        for (doc_id, point) in candidates {
            if self.bounding_box.contains(&point) {
                let distance = center.distance_to(&point);
                matches.push(GeoMatch {
                    doc_id,
                    point,
                    distance_m: distance,
                    relevance_score: box_score(distance, max_distance),
                });
            }
        }

        // Multi-segment readers and multi-valued fields can produce
        // duplicates; keep the point closest to the box center per
        // document (the same distance the score is derived from).
        matches.sort_by(|a, b| {
            a.doc_id
                .cmp(&b.doc_id)
                .then_with(|| a.distance_m.total_cmp(&b.distance_m))
        });
        matches.dedup_by_key(|m| m.doc_id);

        // Sort by relevance score (highest first), then by distance to center
        matches.sort_by(|a, b| {
            b.relevance_score
                .total_cmp(&a.relevance_score)
                .then_with(|| a.distance_m.total_cmp(&b.distance_m))
        });

        Ok(matches)
    }

    /// Get candidate points that might be within the bounding box.
    fn get_candidates_in_bounds(
        &self,
        reader: &dyn LexicalIndexReader,
    ) -> Result<Vec<(u64, GeoPoint)>> {
        let mut candidates = Vec::new();

        // Try to use BKD tree for efficient candidate retrieval. The
        // coordinates come straight from the BKD leaves via the visitor
        // — no stored-document probes, so `indexed = true, stored =
        // false` geo fields work too (#1000). One traversal per longitude
        // range: two when the box crosses the antimeridian or has an edge
        // on it (#1595).
        if let Some(bkd_tree) = reader.get_bkd_tree(&self.field)? {
            let (min_lat, max_lat) = (self.bounding_box.min.lat, self.bounding_box.max.lat);
            for (min_lon, max_lon) in self.bounding_box.lon_ranges().iter() {
                let mut visitor = GeoBoxPointsVisitor::new(min_lat, min_lon, max_lat, max_lon);
                bkd_tree.intersect(&mut visitor)?;
                candidates.extend(visitor.into_candidates());
            }
            candidates.sort_by_key(|(doc_id, _)| *doc_id);
            return Ok(candidates);
        }

        // Fallback: scan the stored documents present in this reader
        // (segment-bounded under the fanout; correct for sparse id
        // spaces — #996).
        for doc_id in scan_doc_ids(reader)? {
            // Get the document
            if let Some(doc) = reader.document(doc_id)? {
                // Get the geo field value
                if let Some(field_value) = doc.get_field(&self.field) {
                    // A multi-valued field (#1174) contributes every point;
                    // `find_matches` keeps the closest one per document.
                    for geo_point in stored_geo_points(field_value) {
                        // Check if the point is within the bounding box
                        if self.bounding_box.contains(&geo_point) {
                            candidates.push((doc_id, geo_point));
                        }
                    }
                }
            }
        }

        Ok(candidates)
    }
}

#[cfg(test)]
impl GeoBoundingBoxQuery {
    /// Generate candidates within and around the bounding box.
    fn generate_bounding_box_candidates(&self) -> Vec<(u64, GeoPoint)> {
        let mut candidates = Vec::new();
        let (width, height) = self.bounding_box.dimensions();

        // Generate grid points within the bounding box
        let grid_size = 20;
        for i in 0..grid_size {
            for j in 0..grid_size {
                let lat_ratio = i as f64 / (grid_size - 1) as f64;
                let lon_ratio = j as f64 / (grid_size - 1) as f64;

                let lat = self.bounding_box.min.lat + lat_ratio * height;
                // Past +180 a box that crosses the antimeridian continues
                // from -180.
                let mut lon = self.bounding_box.min.lon + lon_ratio * width;
                if lon > 180.0 {
                    lon -= 360.0;
                }

                if let Ok(point) = GeoPoint::try_new(lat, lon) {
                    let doc_id = (i * grid_size + j + 2000) as u64;
                    candidates.push((doc_id, point));
                }
            }
        }

        // Add some points outside the box for testing boundary conditions
        let expansion_factor = 0.1;
        let expanded_width = width * (1.0 + expansion_factor);
        let expanded_height = height * (1.0 + expansion_factor);

        for i in 0..10 {
            let angle = (i as f64 / 10.0) * 2.0 * std::f64::consts::PI;
            let lat_offset = angle.sin() * expanded_height / 2.0;
            let lon_offset = angle.cos() * expanded_width / 2.0;

            let center = self.bounding_box.center();
            if let Ok(point) = GeoPoint::try_new(center.lat + lat_offset, center.lon + lon_offset) {
                let doc_id = (i + 3000) as u64;
                candidates.push((doc_id, point));
            }
        }

        candidates
    }

    /// Calculate relevance score for points within the bounding box.
    fn calculate_bounding_box_score(&self, point: &GeoPoint) -> f32 {
        let center = self.bounding_box.center();
        let (width, height) = self.bounding_box.dimensions();

        // Distance from center as a fraction of the bounding box diagonal
        let distance_to_center = center.distance_to(point);
        let diagonal_m = ((width * 111_000.0).powi(2) + (height * 111_000.0).powi(2)).sqrt();
        let normalized_distance = distance_to_center / diagonal_m;

        // Base score: higher for points closer to center
        let base_score = (1.0 - normalized_distance.min(1.0)) as f32;

        // Bonus for points near edges or corners (depending on use case)
        let edge_bonus = self.calculate_edge_proximity_bonus(point);

        // Corner bonus for strategic locations
        let corner_bonus = self.calculate_corner_bonus(point);

        (base_score + edge_bonus + corner_bonus).min(1.0)
    }

    /// Calculate bonus for points near edges of the bounding box.
    fn calculate_edge_proximity_bonus(&self, point: &GeoPoint) -> f32 {
        let (width, height) = self.bounding_box.dimensions();
        let edge_threshold = 0.1; // 10% of dimension

        let lat_distance_from_edge =
            (point.lat - self.bounding_box.min.lat).min(self.bounding_box.max.lat - point.lat);
        let lon_distance_from_edge =
            (point.lon - self.bounding_box.min.lon).min(self.bounding_box.max.lon - point.lon);

        let lat_edge_proximity = if lat_distance_from_edge < height * edge_threshold {
            0.05
        } else {
            0.0
        };
        let lon_edge_proximity = if lon_distance_from_edge < width * edge_threshold {
            0.05
        } else {
            0.0
        };

        lat_edge_proximity + lon_edge_proximity
    }

    /// Calculate bonus for points near corners of the bounding box.
    fn calculate_corner_bonus(&self, point: &GeoPoint) -> f32 {
        let bbox = &self.bounding_box;
        let corners = [
            bbox.min,                                  // SW
            GeoPoint::new(bbox.max.lat, bbox.min.lon), // NW
            bbox.max,                                  // NE
            GeoPoint::new(bbox.min.lat, bbox.max.lon), // SE
        ];

        let corner_threshold_m = 1_000.0; // Within 1 km (= 1 000 m) of corner
        let mut min_corner_distance = f64::INFINITY;

        for corner in &corners {
            let distance = point.distance_to(corner);
            min_corner_distance = min_corner_distance.min(distance);
        }

        if min_corner_distance < corner_threshold_m {
            0.1 // Corner bonus
        } else {
            0.0
        }
    }
}

impl Query for GeoBoundingBoxQuery {
    fn field(&self) -> Option<&str> {
        Some(&self.field)
    }

    fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
        let matches = self.find_matches(reader)?;
        Ok(Box::new(GeoMatcher::new(matches)))
    }

    fn scorer(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
        let matches = self.find_matches(reader)?;
        Ok(Box::new(GeoScorer::new(matches, self.boost)))
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    fn matcher_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
    ) -> Result<(Box<dyn Matcher>, Box<dyn Scorer>)> {
        // Run the candidate scan once and share it (#996): the scorer's
        // per-doc center-distance scores derive from the same matches
        // the matcher iterates, so ranking is identical to building
        // them independently.
        let matches = self.find_matches(reader)?;
        Ok((
            Box::new(GeoMatcher::new(matches.clone())),
            Box::new(GeoScorer::new(matches, self.boost)),
        ))
    }

    /// The points in the box, which the walks of
    /// [`find_matches`](Self::find_matches) visit, one per longitude range
    /// (Issue #1951).
    fn index_cost_estimate(&self, reader: &dyn LexicalIndexReader) -> Result<Option<u64>> {
        lat_lon_boxes_estimate(
            reader,
            &self.field,
            self.bounding_box.min.lat,
            self.bounding_box.max.lat,
            self.bounding_box.lon_ranges().iter(),
        )
    }

    /// A check of each document's points from DocValues, with the test and
    /// the score of [`find_matches`](Self::find_matches) (Issue #1951),
    /// when every segment's column holds the points of its tree. Its scores
    /// are at most 1, at the center, before the boost.
    fn doc_values_matcher_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
        lead_cost: u64,
        index_estimate: u64,
    ) -> Result<Option<crate::lexical::query::MatcherScorer>> {
        checked_from_doc_values(
            reader,
            &self.field,
            lead_cost,
            index_estimate,
            self.boost,
            1.0,
            || BoxCheck::new(&self.bounding_box),
        )
    }

    fn clone_box(&self) -> Box<dyn Query> {
        Box::new(self.clone())
    }

    fn description(&self) -> String {
        format!(
            "GeoBoundingBoxQuery(field: {}, bounds: {:?})",
            self.field, self.bounding_box
        )
    }

    fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
        // A box the constructor accepts is never empty: one with zero width
        // or height matches the points on it, as `GeoBoundingBox::contains`
        // says (#1595). The search skips a query that is empty.
        Ok(false)
    }

    fn cost(&self, reader: &dyn LexicalIndexReader) -> Result<u64> {
        let doc_count = reader.doc_count() as u32;
        Ok(doc_count as u64)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn cache_key(&self) -> Option<String> {
        // Field + bounding box determine the matched set; boost is score-only
        // and excluded.
        Some(format!("geobbox|{:?}|{:?}", self.field, self.bounding_box))
    }
}

/// How near an edge a point is on it, in degrees (about 0.1 mm).
const ON_EDGE_DEGREES: f64 = 1e-9;

/// The tolerance of a [`GeoPolygon`]'s plane of latitudes and longitudes:
/// [`ON_EDGE_DEGREES`].
#[derive(Debug, Clone, Copy, PartialEq)]
struct Degrees;

impl PlanarTolerance for Degrees {
    const ON_EDGE: f64 = ON_EDGE_DEGREES;
}

/// A polygon on the surface: an exterior ring of latitudes and longitudes,
/// with holes, for [`GeoPolygonQuery`] (Issue #1596).
///
/// Its edges are straight lines in latitude and longitude, as Lucene's
/// `Polygon`. It reads as Lucene's does on its boundary: a point on an edge
/// or vertex of the exterior is inside, and a point on an edge or vertex of
/// a hole is not, so a hole's boundary belongs to the hole.
///
/// An edge takes the shorter way between its two vertices: the way whose
/// longitudes differ by 180 degrees or less. An edge from 170 to -170 is
/// 20 degrees wide and crosses the antimeridian, so a polygon over the
/// Pacific needs no splitting; an edge wider than 180 degrees is written
/// with a vertex in between. A ring around a pole, whose edges add up to a
/// whole turn of longitude, and an edge across exactly 180 degrees, which
/// could go either way, are rejected.
///
/// A ring is closed if its last point is not its first. Self-intersection is
/// not checked, as in Lucene; a polygon that crosses itself matches by the
/// crossing number.
///
/// The edges of each ring are indexed by latitude when the polygon is
/// built, as Lucene's `EdgeTree` (Issue #1762). A point or a cell of the BKD
/// is tested only against the edges whose latitudes reach it, and not at all
/// against a ring whose bounding box it is outside of, so the cost of a test
/// grows with the edges across its latitudes rather than with all of them.
/// A ring of fewer than 8 edges is scanned edge by edge, which costs less
/// there. The matches are exactly those of testing every edge.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoPolygon {
    /// The exterior ring as given, closed.
    exterior: Vec<GeoPoint>,
    /// The holes as given, closed.
    holes: Vec<Vec<GeoPoint>>,
    /// Every ring as `[lat, lon]` in unwrapped longitudes, the exterior
    /// first, from [`unwrapped_rings`]: its edges indexed by latitude, and
    /// the exterior's bounding box.
    planar: PlanarPolygon<Degrees>,
}

impl GeoPolygon {
    /// Create a polygon from its exterior ring and holes.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError)
    /// if a ring has fewer than 3 distinct points, a coordinate is not a
    /// latitude in `[-90, 90]` or a longitude in `[-180, 180]`, an edge
    /// spans exactly 180 degrees of longitude, or a ring goes around a pole.
    pub fn new(exterior: Vec<GeoPoint>, holes: Vec<Vec<GeoPoint>>) -> Result<Self> {
        let exterior = close_ring(exterior, "the exterior")?;
        let holes = holes
            .into_iter()
            .enumerate()
            .map(|(i, hole)| close_ring(hole, &format!("hole {i}")))
            .collect::<Result<Vec<_>>>()?;
        let planar = PlanarPolygon::new(&unwrapped_rings(&exterior, &holes)?);
        Ok(GeoPolygon {
            exterior,
            holes,
            planar,
        })
    }

    /// The exterior ring, closed.
    pub fn exterior(&self) -> &[GeoPoint] {
        &self.exterior
    }

    /// The holes, each closed.
    pub fn holes(&self) -> &[Vec<GeoPoint>] {
        &self.holes
    }

    /// Whether `point` is inside the polygon: inside or on the exterior,
    /// and neither inside nor on a hole.
    pub fn contains(&self, point: &GeoPoint) -> bool {
        self.contains_lat_lon(point.lat, point.lon)
    }

    /// [`contains`](Self::contains) for a latitude and a longitude in
    /// `[-180, 180]`, which is tried at every shift of 360 degrees that
    /// reaches the polygon's unwrapped longitudes.
    fn contains_lat_lon(&self, lat: f64, lon: f64) -> bool {
        let (min, max) = (self.planar.min(), self.planar.max());
        if lat < min[0] - ON_EDGE_DEGREES || lat > max[0] + ON_EDGE_DEGREES {
            return false;
        }
        // The exterior's bounding box is checked here, so the planar
        // polygon scans it without.
        [-360.0, 0.0, 360.0].iter().any(|shift| {
            let lon = lon + shift;
            lon >= min[1] - ON_EDGE_DEGREES
                && lon <= max[1] + ON_EDGE_DEGREES
                && self.planar.contains_unchecked(lat, lon)
        })
    }

    /// How a cell of the BKD, the box from `min` to `max` (`[lat, lon]`,
    /// longitudes within `[-180, 180]`), relates to the polygon: `Inside`
    /// when every point of it is inside, `Outside` when none is, and
    /// `Crosses` when an edge of a ring comes within [`ON_EDGE_DEGREES`] of
    /// it. Tried at every shift of 360 degrees: one shift with the cell
    /// inside is enough.
    fn relate(&self, min: &[f64], max: &[f64]) -> CellRelation {
        let mut crosses = false;
        for shift in [-360.0, 0.0, 360.0] {
            // The cell's corners are the BKD's own points: no slack.
            let cell = [min[0], min[1] + shift, max[0], max[1] + shift];
            match self.planar.relate(cell, 0.0) {
                CellRelation::Inside => return CellRelation::Inside,
                CellRelation::Crosses => crosses = true,
                CellRelation::Outside => {}
            }
        }
        if crosses {
            CellRelation::Crosses
        } else {
            CellRelation::Outside
        }
    }
}

/// Check the points of `ring` and close it: its last point is its first.
fn close_ring(mut ring: Vec<GeoPoint>, name: &str) -> Result<Vec<GeoPoint>> {
    for point in &ring {
        if !(-90.0..=90.0).contains(&point.lat) {
            return Err(crate::error::LaurusError::invalid_argument(format!(
                "{name} of the polygon has the latitude {}, which is not within [-90, 90]",
                point.lat
            )));
        }
        if !(-180.0..=180.0).contains(&point.lon) {
            return Err(crate::error::LaurusError::invalid_argument(format!(
                "{name} of the polygon has the longitude {}, which is not within [-180, 180]",
                point.lon
            )));
        }
    }
    if ring.first() != ring.last() {
        ring.push(ring[0]);
    }
    let mut distinct: Vec<GeoPoint> = Vec::new();
    for point in &ring[..ring.len().saturating_sub(1)] {
        if !distinct.contains(point) {
            distinct.push(*point);
        }
    }
    if distinct.len() < 3 {
        return Err(crate::error::LaurusError::invalid_argument(format!(
            "{name} of the polygon needs at least 3 distinct points, and has {}",
            distinct.len()
        )));
    }
    Ok(ring)
}

/// Every ring of a polygon (closed) as `[lat, lon]`, the exterior first,
/// with the longitudes unwrapped: each edge's longitudes differ by at most
/// 180 degrees, and may go past ±180. The exterior starts within
/// `[-180, 180)`, and each hole lies with it.
fn unwrapped_rings(exterior: &[GeoPoint], holes: &[Vec<GeoPoint>]) -> Result<Vec<Vec<[f64; 2]>>> {
    let mut outer = unwrap_ring(exterior, "the exterior")?;
    let (mut min, mut max) = ring_bounds(&outer);
    // Start the exterior within [-180, 180).
    let shift = 360.0 * ((min[1] + 180.0) / 360.0).floor();
    shift_ring(&mut outer, -shift);
    min[1] -= shift;
    max[1] -= shift;

    let mut rings = vec![outer];
    let center = (min[1] + max[1]) / 2.0;
    for (i, hole) in holes.iter().enumerate() {
        let mut ring = unwrap_ring(hole, &format!("hole {i}"))?;
        let (hole_min, hole_max) = ring_bounds(&ring);
        // Lay the hole where the exterior is: the shift by 360 degrees
        // that brings its center nearest the exterior's.
        let shift = 360.0 * (((hole_min[1] + hole_max[1]) / 2.0 - center) / 360.0).round();
        shift_ring(&mut ring, -shift);
        rings.push(ring);
    }
    Ok(rings)
}

/// `ring` (closed) as `[lat, lon]` with its longitudes unwrapped, so that
/// each edge takes the shorter way.
fn unwrap_ring(ring: &[GeoPoint], name: &str) -> Result<Vec<[f64; 2]>> {
    let mut out = Vec::with_capacity(ring.len());
    let mut lon = ring[0].lon;
    out.push([ring[0].lat, lon]);
    for edge in ring.windows(2) {
        let mut delta = edge[1].lon - edge[0].lon;
        if delta > 180.0 {
            delta -= 360.0;
        } else if delta < -180.0 {
            delta += 360.0;
        }
        if delta.abs() == 180.0 {
            return Err(crate::error::LaurusError::invalid_argument(format!(
                "an edge of {name} of the polygon spans exactly 180 degrees of longitude, \
                 which could go either way; add a point between its ends"
            )));
        }
        lon += delta;
        out.push([edge[1].lat, lon]);
    }
    if (lon - out[0][1]).abs() > ON_EDGE_DEGREES {
        return Err(crate::error::LaurusError::invalid_argument(format!(
            "{name} of the polygon goes around a pole, which a polygon cannot hold"
        )));
    }
    // The closing point exactly on the first.
    let first = out[0];
    if let Some(last) = out.last_mut() {
        *last = first;
    }
    Ok(out)
}

fn shift_ring(ring: &mut [[f64; 2]], lon: f64) {
    for point in ring {
        point[1] += lon;
    }
}

/// [`IntersectVisitor`] collecting the doc ids of the points inside a
/// [`GeoPolygon`]. The polygon's score is constant, so a cell inside it is
/// taken whole through `visit_inside`, without its coordinates.
#[derive(Debug)]
struct GeoPolygonVisitor<'a> {
    polygon: &'a GeoPolygon,
    hits: Vec<u64>,
    /// How many points were tested one by one, for the pruning test.
    #[cfg(test)]
    visited: usize,
}

impl<'a> GeoPolygonVisitor<'a> {
    fn new(polygon: &'a GeoPolygon) -> Self {
        GeoPolygonVisitor {
            polygon,
            hits: Vec::new(),
            #[cfg(test)]
            visited: 0,
        }
    }
}

impl IntersectVisitor for GeoPolygonVisitor<'_> {
    fn compare(&self, cell: &AABB) -> CellRelation {
        debug_assert_eq!(cell.num_dims(), 2, "GeoPolygonVisitor expects a 2D BKD");
        self.polygon.relate(cell.min(), cell.max())
    }

    fn visit_inside(&mut self, doc_id: u64) {
        self.hits.push(doc_id);
    }

    fn visit(&mut self, doc_id: u64, point: &[f64]) {
        #[cfg(test)]
        {
            self.visited += 1;
        }
        if self.polygon.contains_lat_lon(point[0], point[1]) {
            self.hits.push(doc_id);
        }
    }
}

/// A query for the documents with a point of a `Geo` field inside a
/// [`GeoPolygon`] (Issue #1596).
///
/// Every hit scores the boost (`1.0` unless set), as Lucene's polygon query
/// does: a polygon has no natural center to score by. A multi-valued field
/// matches when any of its points is inside.
///
/// # Example
///
/// ```rust
/// use laurus::lexical::query::GeoPolygonQuery;
///
/// // A square with a square hole, latitude first.
/// let query = GeoPolygonQuery::within_polygon(
///     "location",
///     &[(35.0, 139.0), (35.0, 140.0), (36.0, 140.0), (36.0, 139.0)],
///     &[&[(35.4, 139.4), (35.4, 139.6), (35.6, 139.6), (35.6, 139.4)]],
/// )
/// .unwrap();
/// ```
#[derive(Debug, Clone)]
pub struct GeoPolygonQuery {
    /// Field containing geographical coordinates.
    field: String,
    /// The polygon, shared with the checks from DocValues (Issue #1951).
    polygon: std::sync::Arc<GeoPolygon>,
    /// Boost factor for the query.
    boost: f32,
}

impl GeoPolygonQuery {
    /// Create a polygon query.
    pub fn new<F: Into<String>>(field: F, polygon: GeoPolygon) -> Self {
        GeoPolygonQuery {
            field: field.into(),
            polygon: std::sync::Arc::new(polygon),
            boost: 1.0,
        }
    }

    /// Create a polygon query from `(lat, lon)` pairs: the exterior ring and
    /// the holes, each closed or not.
    ///
    /// # Errors
    ///
    /// Returns what [`GeoPolygon::new`] returns.
    pub fn within_polygon<F: Into<String>>(
        field: F,
        exterior: &[(f64, f64)],
        holes: &[&[(f64, f64)]],
    ) -> Result<Self> {
        let ring = |points: &[(f64, f64)]| -> Vec<GeoPoint> {
            points
                .iter()
                .map(|&(lat, lon)| GeoPoint { lat, lon })
                .collect()
        };
        let polygon = GeoPolygon::new(
            ring(exterior),
            holes.iter().map(|hole| ring(hole)).collect(),
        )?;
        Ok(GeoPolygonQuery::new(field, polygon))
    }

    /// Set the boost factor.
    pub fn with_boost(mut self, boost: f32) -> Self {
        self.boost = boost;
        self
    }

    /// Get the field name.
    pub fn field(&self) -> &str {
        &self.field
    }

    /// Get the polygon.
    pub fn polygon(&self) -> &GeoPolygon {
        &self.polygon
    }

    /// The ids of the documents with a point inside the polygon, sorted and
    /// once each.
    pub fn find_doc_ids(&self, reader: &dyn LexicalIndexReader) -> Result<Vec<u64>> {
        let mut doc_ids = Vec::new();
        if let Some(bkd_tree) = reader.get_bkd_tree(&self.field)? {
            // One traversal, whichever side of the antimeridian a cell is
            // on: `GeoPolygon::relate` tries every shift of 360 degrees.
            let mut visitor = GeoPolygonVisitor::new(&self.polygon);
            bkd_tree.intersect(&mut visitor)?;
            doc_ids = visitor.hits;
        } else {
            // Without a BKD, the stored values of the documents present in
            // this reader.
            for doc_id in scan_doc_ids(reader)? {
                if let Some(doc) = reader.document(doc_id)?
                    && let Some(value) = doc.get_field(&self.field)
                    && stored_geo_points(value).any(|point| self.polygon.contains(&point))
                {
                    doc_ids.push(doc_id);
                }
            }
        }
        doc_ids.sort_unstable();
        doc_ids.dedup();
        Ok(doc_ids)
    }
}

impl Query for GeoPolygonQuery {
    fn field(&self) -> Option<&str> {
        Some(&self.field)
    }

    fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
        Ok(Box::new(PreComputedMatcher::new(
            self.find_doc_ids(reader)?,
        )))
    }

    fn scorer(&self, _reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
        Ok(Box::new(ConstantScorer::with_boost(1.0, self.boost)))
    }

    /// The points in the cells inside the polygon and about half of those
    /// of the cells it crosses, as [`GeoPolygon`]'s relation of a cell
    /// tells its walk (Issue #1951).
    fn index_cost_estimate(&self, reader: &dyn LexicalIndexReader) -> Result<Option<u64>> {
        related_estimate(reader, &self.field, &|min, max| {
            self.polygon.relate(min, max)
        })
    }

    /// A check of each document's points from DocValues, with the test of
    /// [`find_doc_ids`](Self::find_doc_ids) (Issue #1951), when every
    /// segment's column holds the points of its tree. A match scores 1
    /// before the boost, as the query's scorer.
    fn doc_values_matcher_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
        lead_cost: u64,
        index_estimate: u64,
    ) -> Result<Option<crate::lexical::query::MatcherScorer>> {
        checked_from_doc_values(
            reader,
            &self.field,
            lead_cost,
            index_estimate,
            self.boost,
            1.0,
            || PolygonCheck {
                polygon: std::sync::Arc::clone(&self.polygon),
            },
        )
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    fn clone_box(&self) -> Box<dyn Query> {
        Box::new(self.clone())
    }

    fn description(&self) -> String {
        format!(
            "GeoPolygonQuery(field: {}, exterior: {:?}, holes: {:?})",
            self.field, self.polygon.exterior, self.polygon.holes
        )
    }

    fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
        // A polygon the constructor accepts has a boundary, which it
        // matches, so it is never empty.
        Ok(false)
    }

    fn cost(&self, reader: &dyn LexicalIndexReader) -> Result<u64> {
        Ok(reader.doc_count())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn cache_key(&self) -> Option<String> {
        // Field and rings determine the matched set; the boost is
        // score-only and excluded.
        Some(format!(
            "geopolygon|{:?}|{:?}|{:?}",
            self.field, self.polygon.exterior, self.polygon.holes
        ))
    }
}

/// The radius of the sphere [`GeoPoint::distance_to`] measures on, in
/// metres: the mean radius of the Earth.
const EARTH_RADIUS_M: f64 = 6_371_000.0;

/// At or below this `|a × b|`, with `a · b > 0`, the two ends of an edge
/// are one point (about 6 µm apart on the surface).
const SAME_POINT_SINE: f64 = 1e-12;

/// Below this `|a × b|`, with `a · b < 0`, the ends of an edge are within
/// about 640 m of antipodal: no single shortest arc joins antipodal points,
/// and the plane through ends this near them is too ill-conditioned.
const NEAR_ANTIPODAL_SINE: f64 = 1e-4;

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

fn norm(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}

/// The unit vector of `point` on the sphere.
fn unit_vector(point: &GeoPoint) -> Vec3 {
    let (lat, lon) = (point.lat.to_radians(), point.lon.to_radians());
    [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()]
}

/// The great circle of an edge of a [`GeoPolyline`] whose ends are apart.
#[derive(Debug, Clone, PartialEq)]
struct EdgeArc {
    /// The unit normal of the plane of the arc, the direction of `a × b`.
    normal: Vec3,
    /// `normal × a`: a point is past the start of the arc when it is on the
    /// non-negative side of this.
    after_start: Vec3,
    /// `b × normal`: a point is before the end of the arc when it is on the
    /// non-negative side of this.
    before_end: Vec3,
}

/// An edge of a [`GeoPolyline`]: the shorter great-circle arc from `start`
/// to `end`, or a point when they are one.
#[derive(Debug, Clone, PartialEq)]
struct PolylineEdge {
    start: GeoPoint,
    end: GeoPoint,
    /// `None` for an edge of length 0.
    arc: Option<EdgeArc>,
}

impl PolylineEdge {
    /// The edge from `start` to `end`, the `index`-th of its polyline.
    fn new(index: usize, start: GeoPoint, end: GeoPoint) -> Result<Self> {
        let (a, b) = (unit_vector(&start), unit_vector(&end));
        // `(b + a) × (b − a)` is `2 (a × b)`, and keeps a rounding error near
        // the machine epsilon for a short edge (`b − a` is exact) and for
        // one near antipodal (`b + a` is exact), where `a × b` loses it:
        // the idea of S2's `RobustCrossProd`.
        let doubled = cross(
            [b[0] + a[0], b[1] + a[1], b[2] + a[2]],
            [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
        );
        let length = norm(doubled);
        let (sine, cosine) = (length / 2.0, dot(a, b));
        let arc = if cosine > 0.0 && sine <= SAME_POINT_SINE {
            None
        } else if cosine < 0.0 && sine < NEAR_ANTIPODAL_SINE {
            return Err(crate::error::LaurusError::invalid_argument(format!(
                "edge {index} of the polyline, from ({}, {}) to ({}, {}), joins antipodal \
                 points or points within about 640 m of them, which no single shortest arc \
                 joins; add a vertex between them",
                start.lat, start.lon, end.lat, end.lon
            )));
        } else {
            let normal = [
                doubled[0] / length,
                doubled[1] / length,
                doubled[2] / length,
            ];
            Some(EdgeArc {
                normal,
                after_start: cross(normal, a),
                before_end: cross(b, normal),
            })
        };
        Ok(PolylineEdge { start, end, arc })
    }

    /// The distance in metres from `point`, whose unit vector is `p`, to
    /// the edge: to the arc's closest point when the foot of the
    /// perpendicular is on the arc, and to the nearer end in any case.
    fn distance_to(&self, point: &GeoPoint, p: Vec3) -> f64 {
        let ends = self
            .start
            .distance_to(point)
            .min(self.end.distance_to(point));
        match &self.arc {
            Some(arc) if dot(p, arc.after_start) >= 0.0 && dot(p, arc.before_end) >= 0.0 => {
                // The angle between `p` and the plane of the arc.
                let across = dot(p, arc.normal).abs();
                let along = norm(cross(p, arc.normal));
                ends.min(across.atan2(along) * EARTH_RADIUS_M)
            }
            _ => ends,
        }
    }

    /// Conservative lat/lon bounds of the points within `delta` radians of
    /// the edge on the sphere, padded by [`ON_EDGE_DEGREES`].
    fn bounds(&self, delta: f64) -> CapBounds {
        if delta >= std::f64::consts::PI {
            return CapBounds::whole_sphere();
        }
        let delta_deg = delta.to_degrees();
        let mut south = self.start.lat.min(self.end.lat);
        let mut north = self.start.lat.max(self.end.lat);
        if let Some(arc) = &self.arc {
            // The great circle reaches `acos(|n_z|)` at its northernmost
            // point, the north pole projected on its plane, `z − n_z n`.
            // That point is on the arc when it is on the non-negative side
            // of both `n × a` and `b × n`, and its dot product with them is
            // their `z` component; the southernmost point is its opposite.
            let top = arc.normal[2].abs().min(1.0).acos().to_degrees();
            if arc.after_start[2] >= 0.0 && arc.before_end[2] >= 0.0 {
                north = north.max(top);
            }
            if arc.after_start[2] <= 0.0 && arc.before_end[2] <= 0.0 {
                south = south.min(-top);
            }
        }
        let min_lat = (south - delta_deg - ON_EDGE_DEGREES).max(-90.0);
        let max_lat = (north + delta_deg + ON_EDGE_DEGREES).min(90.0);
        let mut d_lon = self.end.lon - self.start.lon;
        if d_lon > 180.0 {
            d_lon -= 360.0;
        } else if d_lon < -180.0 {
            d_lon += 360.0;
        }
        let highest = south.abs().max(north.abs());
        if highest + delta_deg >= 90.0 - ON_EDGE_DEGREES || d_lon.abs() >= 180.0 - ON_EDGE_DEGREES {
            // The bounds reach a pole, or the edge goes over one: every
            // meridian passes near it.
            return CapBounds {
                min_lat,
                max_lat,
                lon_ranges: vec![(-180.0, 180.0)],
            };
        }
        // Along an arc that does not pass a pole the longitude changes
        // monotonically, the shorter way. A cap of radius δ at latitude φ
        // spans `asin(sin δ / cos φ)` either way, which grows with |φ|.
        let widen = (delta.sin() / highest.to_radians().cos())
            .min(1.0)
            .asin()
            .to_degrees()
            + ON_EDGE_DEGREES;
        let (west, east) = if d_lon >= 0.0 {
            (self.start.lon, self.start.lon + d_lon)
        } else {
            (self.start.lon + d_lon, self.start.lon)
        };
        CapBounds::with_lon_span(min_lat, max_lat, west - widen, east + widen)
    }
}

/// The slack of a [`GeoPolyline`]'s tree, in metres (Issue #1783): a node's
/// lower bound is this much smaller, and a cell is ruled out only this much
/// farther than the distance. It covers the rounding of
/// [`GeoPoint::distance_to`] against the chords the tree measures by: near,
/// where a chord is the angle but for the rounding, the haversine is within
/// about 1e-7 m; near antipodal points it comes out up to about 0.23 m
/// short, where a chord is far shorter than the angle anyway. And that of
/// the caps and of the bands (Issue #1793), about 1e-15 radians: beside an
/// edge along a band's great circle, `|p · normal|` can come out a few ulps
/// past the angle the edge's distance measures.
const POLYLINE_SLACK_M: f64 = 1.0;

/// The most edges a [`GeoPolyline`] scans one by one rather than through
/// its tree (Issue #1783). The scan of every edge's bounds is cheap, and
/// over 100,000 points within 50 km of east-west routes the tree took 1.0%
/// more time than the scan for 15 edges, about 0.6% more for 31, and the
/// same for 63.
const SCANNED_EDGES: usize = 32;

/// The angle in radians between the unit vectors `a` and `b`, accurate at
/// every angle.
fn angle(a: Vec3, b: Vec3) -> f64 {
    norm(cross(a, b)).atan2(dot(a, b))
}

/// The chord between the unit vectors `a` and `b`, `2 sin(θ / 2)` for the
/// angle `θ` between them: at most `θ`, and within `θ³ / 24` of it, so a
/// lower bound of the angle that costs a square root rather than an arc
/// tangent (Issue #1783).
fn chord(a: Vec3, b: Vec3) -> f64 {
    norm([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
}

/// A cap of the unit sphere, the points within `radius` radians of
/// `center`: holding an edge of a [`GeoPolyline`], or the edges below a node
/// of its tree, as in PostGIS's tree of a geography's edges (Issue #1783),
/// beside a band about a great circle in a [`PolylineVolume`] (Issue
/// #1793). A radius of π is the whole sphere.
#[derive(Debug, Clone, PartialEq)]
struct SphereCap {
    center: Vec3,
    radius: f64,
}

impl SphereCap {
    /// The cap of `edge`: centered on the normalized sum of its ends' unit
    /// vectors, the middle of its arc, out to the farther end, as PostGIS's
    /// `circ_node_leaf_new`. No point of a minor arc is farther from its
    /// middle than its ends are.
    fn of_edge(edge: &PolylineEdge) -> Self {
        let (a, b) = (unit_vector(&edge.start), unit_vector(&edge.end));
        let sum = [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
        let length = norm(sum);
        if length == 0.0 {
            // Antipodal ends, which `PolylineEdge::new` rejects.
            return SphereCap {
                center: a,
                radius: std::f64::consts::PI,
            };
        }
        let center = [sum[0] / length, sum[1] / length, sum[2] / length];
        SphereCap {
            center,
            radius: angle(center, a).max(angle(center, b)),
        }
    }

    /// The cap of the cell from `min` to `max` (`[lat, lon]`), or `None`
    /// when there is none to rule nodes out by. As S2's
    /// `S2LatLngRect::GetCapBound`, it is centered on the unit vector of the
    /// cell's middle latitude and longitude, out to the farthest of its four
    /// corners, which holds a cell of at most 180 degrees of longitude (its
    /// farthest point is a corner). The two corners on a parallel are as far
    /// east and west of the center's meridian, and so as far from the
    /// center, so one of each is measured. A wider cell, one reaching beyond
    /// the latitudes or the longitudes, or one with a bound that is not
    /// finite has none.
    fn of_cell(min: &[f64], max: &[f64]) -> Option<Self> {
        let (south, west, north, east) = (min[0], min[1], max[0], max[1]);
        let latitudes = (-90.0..=90.0).contains(&south) && (south..=90.0).contains(&north);
        let longitudes = (-180.0..=180.0).contains(&west)
            && (west..=180.0).contains(&east)
            && east - west <= 180.0;
        if !(latitudes && longitudes) {
            return None;
        }
        let center = unit_vector(&GeoPoint {
            lat: (south + north) / 2.0,
            lon: (west + east) / 2.0,
        });
        let radius = [south, north]
            .iter()
            .map(|&lat| angle(center, unit_vector(&GeoPoint { lat, lon: west })))
            .fold(0.0, f64::max);
        Some(SphereCap { center, radius })
    }

    /// A lower bound in metres of what `PolylineEdge::distance_to` measures
    /// from the point whose unit vector is `p` to an edge in the cap: the
    /// distance to the cap, by the chord to its center, less
    /// [`POLYLINE_SLACK_M`], and 0 for a NaN.
    fn lower_bound_m(&self, p: Vec3) -> f64 {
        let gap = (chord(p, self.center) - self.radius) * EARTH_RADIUS_M - POLYLINE_SLACK_M;
        if gap > 0.0 { gap } else { 0.0 }
    }

    /// Whether every point of the cap is more than `reach` radians from
    /// every point of `other`, by the chord between their centers.
    fn apart_from(&self, other: &SphereCap, reach: f64) -> bool {
        chord(self.center, other.center) - self.radius - other.radius > reach
    }
}

impl Volume for SphereCap {
    /// The smallest cap holding both, as PostGIS's `circ_node_internal_new`:
    /// one when it holds the other, otherwise of the diameter `d + r1 + r2`,
    /// centered between them on the great circle through their centers.
    /// The radius is measured again from the center found, so that the cap
    /// holds both whatever the rounding of the center, and is at most π
    /// (the whole sphere).
    fn union(&self, other: &Self) -> Self {
        let d = angle(self.center, other.center);
        if d + other.radius <= self.radius {
            return self.clone();
        }
        if d + self.radius <= other.radius {
            return other.clone();
        }
        let radius = (d + self.radius + other.radius) / 2.0;
        // The direction from `self`'s center toward `other`'s: `other`'s
        // center less its part along `self`'s.
        let along = dot(self.center, other.center);
        let toward = [
            other.center[0] - along * self.center[0],
            other.center[1] - along * self.center[1],
            other.center[2] - along * self.center[2],
        ];
        let length = norm(toward);
        let center = if length > 0.0 {
            let turn = radius - self.radius;
            let (cosine, sine) = (turn.cos(), turn.sin() / length);
            let v = [
                self.center[0] * cosine + toward[0] * sine,
                self.center[1] * cosine + toward[1] * sine,
                self.center[2] * cosine + toward[2] * sine,
            ];
            let n = norm(v);
            [v[0] / n, v[1] / n, v[2] / n]
        } else {
            self.center
        };
        SphereCap {
            center,
            radius: (angle(center, self.center) + self.radius)
                .max(angle(center, other.center) + other.radius)
                .min(std::f64::consts::PI),
        }
    }
}

/// A band of the unit sphere about a great circle: the points `q` with
/// `|q · normal| ≤ sine`, within `asin(sine)` radians of the great circle
/// whose plane is perpendicular to `normal` (Issue #1793). A cap is as wide
/// every way, so it holds a long, thin group of nearly parallel edges (all
/// great-circle arcs) far more loosely than a band about their great
/// circles does. A `sine` of 1 or more is the whole sphere, whatever the
/// normal.
#[derive(Debug, Clone, PartialEq)]
struct GreatCircleBand {
    normal: Vec3,
    sine: f64,
}

impl GreatCircleBand {
    /// The band that says nothing: the whole sphere.
    const WHOLE: GreatCircleBand = GreatCircleBand {
        normal: [0.0, 0.0, 1.0],
        sine: 1.0,
    };
}

/// The volume of an edge of a [`GeoPolyline`], or of the edges below a node
/// of its tree: a cap and a band, both holding every point of the edges
/// (Issue #1793). The cap bounds how far the edges reach along their great
/// circles, the band how far across them.
#[derive(Debug, Clone, PartialEq)]
struct PolylineVolume {
    cap: SphereCap,
    band: GreatCircleBand,
}

impl PolylineVolume {
    /// The volume of `edge`: its cap, and the band of width 0 about its
    /// great circle. An edge of length 0 (ends within about 6 µm, see
    /// `SAME_POINT_SINE`) has no great circle: its cap, of a radius of
    /// that order at most, and the band of the whole sphere.
    fn of_edge(edge: &PolylineEdge) -> Self {
        PolylineVolume {
            cap: SphereCap::of_edge(edge),
            band: match &edge.arc {
                Some(arc) => GreatCircleBand {
                    normal: arc.normal,
                    sine: 0.0,
                },
                None => GreatCircleBand::WHOLE,
            },
        }
    }

    /// An upper bound of `|q · n|` over the points `q` of the volume, for a
    /// unit `n`, at most 1. By the cap, `|q · n| ≤ |c · n| + ‖q − c‖`, and
    /// `‖q − c‖` is a chord of at most the radius `r`. By the band of
    /// normal `m`, `q · n = (n · m)(q · m) + q · n⊥` with `n⊥ = n − (n · m) m`,
    /// and `|q · n⊥| = |n⊥| |q · u|` for `u = n⊥ / |n⊥|`, at most
    /// `|n⊥| (|c · u| + r)` by the cap again.
    fn reach_along(&self, n: Vec3) -> f64 {
        let SphereCap { center, radius } = self.cap;
        let by_cap = dot(center, n).abs() + radius;
        let by_band = if self.band.sine < 1.0 {
            let m = self.band.normal;
            let along = dot(n, m);
            let across = [
                n[0] - along * m[0],
                n[1] - along * m[1],
                n[2] - along * m[2],
            ];
            let length = norm(across);
            let rest = if length > 0.0 {
                let u = [across[0] / length, across[1] / length, across[2] / length];
                length * (dot(center, u).abs() + radius).min(1.0)
            } else {
                0.0
            };
            along.abs() * self.band.sine + rest
        } else {
            f64::INFINITY
        };
        by_cap.min(by_band).min(1.0)
    }

    /// The volume holding every one of `volumes`, which is not empty: the
    /// fold of their caps' unions, and a band about the mean of the great
    /// circles of their bands that say something, each normal turned to
    /// agree with the first (the edges of a zigzag, up and down, have
    /// opposite normals), as wide as [`reach_along`](Self::reach_along)
    /// puts the farthest of them.
    fn join(volumes: &[&PolylineVolume]) -> Self {
        let cap = volumes[1..]
            .iter()
            .fold(volumes[0].cap.clone(), |cap, volume| cap.union(&volume.cap));
        let mut first: Option<Vec3> = None;
        let mut sum = [0.0; 3];
        for volume in volumes.iter().filter(|volume| volume.band.sine < 1.0) {
            let m = volume.band.normal;
            let sign = match first {
                None => {
                    first = Some(m);
                    1.0
                }
                Some(f) if dot(f, m) < 0.0 => -1.0,
                Some(_) => 1.0,
            };
            for (s, c) in sum.iter_mut().zip(m) {
                *s += sign * c;
            }
        }
        let length = norm(sum);
        let band = if first.is_some() && length > 0.0 {
            let normal = [sum[0] / length, sum[1] / length, sum[2] / length];
            let sine = volumes
                .iter()
                .map(|volume| volume.reach_along(normal))
                .fold(0.0, f64::max);
            GreatCircleBand { normal, sine }
        } else {
            GreatCircleBand::WHOLE
        };
        PolylineVolume { cap, band }
    }

    /// A lower bound in metres of what `PolylineEdge::distance_to` measures
    /// from the point whose unit vector is `p` to an edge in the volume: the
    /// larger of the cap's ([`SphereCap::lower_bound_m`]) and the distance
    /// to the band, less [`POLYLINE_SLACK_M`], and 0 for a NaN. The distance
    /// from a point `x` to the band's great circle is `asin |x · m|`, which
    /// changes no faster than `x` moves, and `asin x − asin y ≥ x − y` for
    /// `0 ≤ y ≤ x ≤ 1`, so the distance to the band is at least
    /// `|p · m| − sine`.
    fn lower_bound_m(&self, p: Vec3) -> f64 {
        let gap =
            (dot(p, self.band.normal).abs() - self.band.sine) * EARTH_RADIUS_M - POLYLINE_SLACK_M;
        // `f64::max` takes the cap's bound over a NaN gap.
        self.cap.lower_bound_m(p).max(gap)
    }

    /// Whether every point of the cell's cap `cell` is more than `reach`
    /// radians from every point of the volume: by the caps, or by the band,
    /// as every point `q` of the cell has `|q · m| ≥ |c · m| − r` for the
    /// cell's center `c` and radius `r`.
    fn apart_from_cell(&self, cell: &SphereCap, reach: f64) -> bool {
        cell.apart_from(&self.cap, reach)
            || dot(cell.center, self.band.normal).abs() - cell.radius - self.band.sine > reach
    }
}

impl Volume for PolylineVolume {
    fn union(&self, other: &Self) -> Self {
        PolylineVolume::join(&[self, other])
    }

    fn union_all(volumes: &[Self]) -> Self {
        PolylineVolume::join(&volumes.iter().collect::<Vec<_>>())
    }
}

/// A polyline on the surface: vertices of latitudes and longitudes joined in
/// order, for [`GeoPolylineQuery`] (Issue #1596).
///
/// Each edge is the shorter great-circle arc between its vertices, so the
/// distance from a point to the polyline is on the surface, as
/// [`GeoPoint::distance_to`]'s: to the closest point of an arc, or to an end
/// past it, so the ends and corners are round. A polygon's edges, unlike
/// these, are straight lines in latitude and longitude (see
/// [`GeoPolygon`]): the arc between two points at 10°N, 170 degrees of
/// longitude apart, rises to about 63.7°N midway.
///
/// A single vertex is a point, and repeated vertices are fine: an edge of
/// length 0 is its point. An edge between antipodal points, or points
/// within about 640 m of them, is rejected, since no single shortest arc
/// joins them; an edge across the antimeridian needs nothing special.
///
/// The edges are kept in a tree of caps of the sphere when the polyline is
/// built (Issue #1783), as PostGIS keeps a geography's, and each node also
/// holds a band about a great circle (Issue #1793), so that a long, thin
/// group of nearly parallel edges, which its cap holds loosely, is held
/// tightly too: a cell of the BKD tests only the edges of the nodes near
/// it, and a point measures its distance by branch and bound, nearest
/// nodes first, so that a polyline of many vertices measures few of them.
/// A polyline of up to 32 edges is scanned edge by edge, as before. The
/// results are exactly those of measuring every edge.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoPolyline {
    /// The vertices as given.
    vertices: Vec<GeoPoint>,
    /// The edges in order; a single vertex is one edge of length 0.
    edges: Vec<PolylineEdge>,
    /// The edges' volumes (a cap and a band each), in a tree. Shared, so
    /// that cloning a query does not copy it.
    tree: std::sync::Arc<PolylineTree<PolylineVolume>>,
}

impl GeoPolyline {
    /// Create a polyline through `vertices`, in order.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError)
    /// if there is no vertex, a coordinate is not a latitude in `[-90, 90]`
    /// or a longitude in `[-180, 180]`, or an edge joins antipodal points
    /// or points within about 640 m of them.
    pub fn new(vertices: Vec<GeoPoint>) -> Result<Self> {
        if vertices.is_empty() {
            return Err(crate::error::LaurusError::invalid_argument(
                "a polyline needs at least one vertex".to_string(),
            ));
        }
        for (i, vertex) in vertices.iter().enumerate() {
            if !(-90.0..=90.0).contains(&vertex.lat) {
                return Err(crate::error::LaurusError::invalid_argument(format!(
                    "vertex {i} of the polyline has the latitude {}, which is not within [-90, 90]",
                    vertex.lat
                )));
            }
            if !(-180.0..=180.0).contains(&vertex.lon) {
                return Err(crate::error::LaurusError::invalid_argument(format!(
                    "vertex {i} of the polyline has the longitude {}, which is not within \
                     [-180, 180]",
                    vertex.lon
                )));
            }
        }
        let edges = if let [vertex] = vertices.as_slice() {
            vec![PolylineEdge::new(0, *vertex, *vertex)?]
        } else {
            vertices
                .windows(2)
                .enumerate()
                .map(|(i, edge)| PolylineEdge::new(i, edge[0], edge[1]))
                .collect::<Result<Vec<_>>>()?
        };
        let volumes: Vec<PolylineVolume> = edges.iter().map(PolylineVolume::of_edge).collect();
        Ok(GeoPolyline {
            vertices,
            edges,
            tree: std::sync::Arc::new(PolylineTree::new(&volumes)),
        })
    }

    /// The vertices, in order.
    pub fn vertices(&self) -> &[GeoPoint] {
        &self.vertices
    }

    /// The distance in metres from `point` to the polyline, on the sphere
    /// of [`GeoPoint::distance_to`]. For a single vertex it is exactly
    /// `vertex.distance_to(point)`.
    pub fn distance_to(&self, point: &GeoPoint) -> f64 {
        let p = unit_vector(point);
        // A point beyond the latitudes or the longitudes (or NaN) is
        // scanned too: far enough out, its haversine no longer agrees with
        // its unit vector, which the tree's bounds measure.
        let in_range = (-90.0..=90.0).contains(&point.lat) && (-180.0..=180.0).contains(&point.lon);
        if self.edges.len() <= SCANNED_EDGES || !in_range {
            return self
                .edges
                .iter()
                .map(|edge| edge.distance_to(point, p))
                .fold(f64::INFINITY, f64::min);
        }
        // A NaN distance is never taken, as `f64::min` skips it above.
        self.tree
            .nearest(
                |volume| volume.lower_bound_m(p),
                |index| self.edges[index].distance_to(point, p),
                f64::INFINITY,
            )
            .unwrap_or(f64::INFINITY)
    }

    /// For each edge, the bounds of the points within `distance_m` of it.
    fn edge_bounds(&self, distance_m: f64) -> Vec<CapBounds> {
        let delta = distance_m / EARTH_RADIUS_M;
        self.edges.iter().map(|edge| edge.bounds(delta)).collect()
    }

    /// The distance from `point` to the edges whose `bounds` hold it, or
    /// `None` when none does: such a point is farther from every edge than
    /// the distance the bounds were made for.
    fn distance_within(&self, point: &GeoPoint, bounds: &[CapBounds]) -> Option<f64> {
        let p = unit_vector(point);
        self.edges
            .iter()
            .zip(bounds)
            .filter(|(_, bounds)| bounds.contains(point))
            .map(|(edge, _)| edge.distance_to(point, p))
            .reduce(f64::min)
    }

    /// The distance from `point` to the polyline when it is at most
    /// `distance_m`, `None` otherwise, `bounds` being those of
    /// [`edge_bounds`](Self::edge_bounds) for `distance_m`: exactly what
    /// [`distance_within`](Self::distance_within) measures when that is at
    /// most `distance_m`. Through the tree for a polyline of more than
    /// [`SCANNED_EDGES`] edges, by branch and bound, measuring only the edges
    /// whose bounds hold the point, as there.
    fn nearest_within(
        &self,
        point: &GeoPoint,
        bounds: &[CapBounds],
        distance_m: f64,
    ) -> Option<f64> {
        if self.edges.len() <= SCANNED_EDGES {
            return self
                .distance_within(point, bounds)
                .filter(|distance| *distance <= distance_m);
        }
        let p = unit_vector(point);
        self.tree.nearest(
            |volume| volume.lower_bound_m(p),
            |index| {
                if bounds[index].contains(point) {
                    self.edges[index].distance_to(point, p)
                } else {
                    // Never taken, as such an edge is not measured there.
                    f64::NAN
                }
            },
            distance_m,
        )
    }

    /// Whether the bounds of an edge meet the cell from `min` to `max`, as
    /// a scan of every edge's `bounds` (those of
    /// [`edge_bounds`](Self::edge_bounds) for `distance_m`) answers, but
    /// that the edges below a node whose cap or band is farther from the
    /// cell's cap than `distance_m` and [`POLYLINE_SLACK_M`] are not looked
    /// at: no point of the cell is within the distance of them. Scanned for
    /// a polyline of up to [`SCANNED_EDGES`] edges.
    fn meets_cell(&self, min: &[f64], max: &[f64], bounds: &[CapBounds], distance_m: f64) -> bool {
        if self.edges.len() <= SCANNED_EDGES {
            return bounds.iter().any(|bounds| bounds.meets(min, max));
        }
        let reach = (distance_m + POLYLINE_SLACK_M) / EARTH_RADIUS_M;
        let cell = std::cell::OnceCell::new();
        self.tree.any(
            |volume| {
                cell.get_or_init(|| SphereCap::of_cell(min, max))
                    .as_ref()
                    .is_some_and(|cell| volume.apart_from_cell(cell, reach))
            },
            |index| bounds[index].meets(min, max),
        )
    }
}

/// [`IntersectVisitor`] collecting the points within a distance of a
/// [`GeoPolyline`], with their distances. The score needs every point's
/// distance, so `compare` never returns [`CellRelation::Inside`], as
/// [`GeoBoxPointsVisitor`] does not.
#[derive(Debug)]
struct GeoPolylineVisitor<'a> {
    polyline: &'a GeoPolyline,
    /// The bounds of each edge, from [`GeoPolyline::edge_bounds`].
    bounds: &'a [CapBounds],
    /// The latitudes every bound lies within.
    min_lat: f64,
    max_lat: f64,
    distance_m: f64,
    /// `(doc_id, point, distance)` of every point within the distance.
    hits: Vec<(u64, GeoPoint, f64)>,
    /// How many points were tested one by one, for the pruning test.
    #[cfg(test)]
    visited: usize,
}

impl<'a> GeoPolylineVisitor<'a> {
    fn new(polyline: &'a GeoPolyline, bounds: &'a [CapBounds], distance_m: f64) -> Self {
        GeoPolylineVisitor {
            polyline,
            bounds,
            min_lat: bounds
                .iter()
                .map(|b| b.min_lat)
                .fold(f64::INFINITY, f64::min),
            max_lat: bounds
                .iter()
                .map(|b| b.max_lat)
                .fold(f64::NEG_INFINITY, f64::max),
            distance_m,
            hits: Vec::new(),
            #[cfg(test)]
            visited: 0,
        }
    }
}

impl GeoPolylineVisitor<'_> {
    /// How the cell from `min` to `max` relates to the polyline: `Outside`
    /// past the bounds' latitudes or when no edge's bounds meet it, and
    /// `Crosses` otherwise, never `Inside`, as the score needs each point's
    /// distance. Shared with [`GeoPolylineQuery`]'s estimate (Issue #1951).
    fn relate(&self, min: &[f64], max: &[f64]) -> CellRelation {
        if max[0] < self.min_lat || min[0] > self.max_lat {
            return CellRelation::Outside;
        }
        if self
            .polyline
            .meets_cell(min, max, self.bounds, self.distance_m)
        {
            CellRelation::Crosses
        } else {
            CellRelation::Outside
        }
    }
}

impl IntersectVisitor for GeoPolylineVisitor<'_> {
    fn compare(&self, cell: &AABB) -> CellRelation {
        debug_assert_eq!(cell.num_dims(), 2, "GeoPolylineVisitor expects a 2D BKD");
        self.relate(cell.min(), cell.max())
    }

    fn visit_inside(&mut self, _doc_id: u64) {
        // Unreachable: `compare` never returns Inside, and a doc id alone
        // has no distance to score by.
    }

    fn visit(&mut self, doc_id: u64, point: &[f64]) {
        #[cfg(test)]
        {
            self.visited += 1;
        }
        let point = GeoPoint::new(point[0], point[1]);
        if let Some(distance) = self
            .polyline
            .nearest_within(&point, self.bounds, self.distance_m)
        {
            self.hits.push((doc_id, point, distance));
        }
    }
}

/// A query for the documents with a point of a `Geo` field within a
/// distance of a [`GeoPolyline`] (Issue #1596): along a road, a railway, a
/// river or a route.
///
/// The distance is measured on the surface, as [`GeoDistanceQuery`]'s, and
/// the score is the same: `1 - d / distance_m`, `d` being the distance of
/// the document's closest point to the polyline. A single vertex finds the
/// documents, and gives the scores, that [`GeoDistanceQuery`] does. The
/// polyline's edges are kept in a tree (see [`GeoPolyline`]), so that a
/// polyline of many vertices costs few of them for a cell or a point.
///
/// # Example
///
/// ```rust
/// use laurus::lexical::query::GeoPolylineQuery;
///
/// // Within 2 km of a route from Tokyo through Nagoya to Osaka, latitude
/// // first.
/// let query = GeoPolylineQuery::within_distance(
///     "location",
///     &[(35.68, 139.76), (35.17, 136.91), (34.69, 135.50)],
///     2_000.0,
/// )
/// .unwrap();
/// ```
#[derive(Debug, Clone)]
pub struct GeoPolylineQuery {
    /// Field containing geographical coordinates.
    field: String,
    /// The polyline, shared with the checks from DocValues (Issue #1951).
    polyline: std::sync::Arc<GeoPolyline>,
    /// The maximum distance from the polyline, in metres.
    distance_m: f64,
    /// The bounds of each edge for the distance, from
    /// [`GeoPolyline::edge_bounds`]: computed when the query is built, and
    /// shared by all the readers it is run on (Issue #1783).
    bounds: std::sync::Arc<[CapBounds]>,
    /// Boost factor for the query.
    boost: f32,
}

impl GeoPolylineQuery {
    /// Create a query for the points within `distance_m` metres of
    /// `polyline`.
    pub fn new<F: Into<String>>(field: F, polyline: GeoPolyline, distance_m: f64) -> Self {
        GeoPolylineQuery {
            field: field.into(),
            bounds: polyline.edge_bounds(distance_m).into(),
            polyline: std::sync::Arc::new(polyline),
            distance_m,
            boost: 1.0,
        }
    }

    /// Create a query from `(lat, lon)` vertices, in order, and a distance
    /// in metres.
    ///
    /// # Errors
    ///
    /// Returns what [`GeoPolyline::new`] returns.
    pub fn within_distance<F: Into<String>>(
        field: F,
        vertices: &[(f64, f64)],
        distance_m: f64,
    ) -> Result<Self> {
        let polyline = GeoPolyline::new(
            vertices
                .iter()
                .map(|&(lat, lon)| GeoPoint { lat, lon })
                .collect(),
        )?;
        Ok(GeoPolylineQuery::new(field, polyline, distance_m))
    }

    /// Set the boost factor.
    pub fn with_boost(mut self, boost: f32) -> Self {
        self.boost = boost;
        self
    }

    /// Get the field name.
    pub fn field(&self) -> &str {
        &self.field
    }

    /// Get the polyline.
    pub fn polyline(&self) -> &GeoPolyline {
        &self.polyline
    }

    /// Get the maximum distance from the polyline, in metres.
    pub fn distance_m(&self) -> f64 {
        self.distance_m
    }

    /// The documents with a point within the distance, each once with its
    /// closest point, closest first.
    pub fn find_matches(&self, reader: &dyn LexicalIndexReader) -> Result<Vec<GeoMatch>> {
        let mut found: Vec<(u64, GeoPoint, f64)> = Vec::new();
        // A negative or NaN distance holds nothing, as for
        // `GeoDistanceQuery`.
        if self.distance_m >= 0.0 {
            let bounds = &self.bounds;
            if let Some(bkd_tree) = reader.get_bkd_tree(&self.field)? {
                let mut visitor = GeoPolylineVisitor::new(&self.polyline, bounds, self.distance_m);
                bkd_tree.intersect(&mut visitor)?;
                found = visitor.hits;
            } else {
                // Without a BKD, the stored values of the documents present
                // in this reader; a multi-valued field gives every point.
                for doc_id in scan_doc_ids(reader)? {
                    if let Some(doc) = reader.document(doc_id)?
                        && let Some(value) = doc.get_field(&self.field)
                    {
                        for point in stored_geo_points(value) {
                            if let Some(distance) =
                                self.polyline
                                    .nearest_within(&point, bounds, self.distance_m)
                            {
                                found.push((doc_id, point, distance));
                            }
                        }
                    }
                }
            }
        }
        let matches = found
            .into_iter()
            .map(|(doc_id, point, distance)| GeoMatch {
                doc_id,
                point,
                distance_m: distance,
                relevance_score: distance_score(distance, self.distance_m),
            })
            .collect();
        Ok(closest_per_document(matches))
    }
}

impl Query for GeoPolylineQuery {
    fn field(&self) -> Option<&str> {
        Some(&self.field)
    }

    fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
        Ok(Box::new(GeoMatcher::new(self.find_matches(reader)?)))
    }

    fn scorer(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
        Ok(Box::new(GeoScorer::new(
            self.find_matches(reader)?,
            self.boost,
        )))
    }

    fn matcher_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
    ) -> Result<(Box<dyn Matcher>, Box<dyn Scorer>)> {
        // One traversal for both, as `GeoDistanceQuery` does (#996).
        let matches = self.find_matches(reader)?;
        Ok((
            Box::new(GeoMatcher::new(matches.clone())),
            Box::new(GeoScorer::new(matches, self.boost)),
        ))
    }

    /// About half the points of the leaves whose cells the edges' bounds
    /// meet, as the walk of [`find_matches`](Self::find_matches) relates a
    /// cell to the polyline; none for a negative or NaN distance, which
    /// walks nothing (Issue #1951).
    fn index_cost_estimate(&self, reader: &dyn LexicalIndexReader) -> Result<Option<u64>> {
        let walks = self.distance_m >= 0.0;
        let visitor = GeoPolylineVisitor::new(&self.polyline, &self.bounds, self.distance_m);
        related_estimate(reader, &self.field, &|min, max| {
            if walks {
                visitor.relate(min, max)
            } else {
                CellRelation::Outside
            }
        })
    }

    /// A check of each document's points from DocValues, with the test and
    /// the score of [`find_matches`](Self::find_matches) (Issue #1951),
    /// when every segment's column holds the points of its tree. Its scores
    /// are at most 1, on the polyline, before the boost.
    fn doc_values_matcher_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
        lead_cost: u64,
        index_estimate: u64,
    ) -> Result<Option<crate::lexical::query::MatcherScorer>> {
        checked_from_doc_values(
            reader,
            &self.field,
            lead_cost,
            index_estimate,
            self.boost,
            1.0,
            || PolylineCheck {
                polyline: std::sync::Arc::clone(&self.polyline),
                bounds: std::sync::Arc::clone(&self.bounds),
                distance_m: self.distance_m,
            },
        )
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    fn clone_box(&self) -> Box<dyn Query> {
        Box::new(self.clone())
    }

    fn description(&self) -> String {
        format!(
            "GeoPolylineQuery(field: {}, vertices: {:?}, distance: {}m)",
            self.field, self.polyline.vertices, self.distance_m
        )
    }

    fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
        Ok(self.distance_m <= 0.0)
    }

    fn cost(&self, reader: &dyn LexicalIndexReader) -> Result<u64> {
        // The same shape as `GeoDistanceQuery::cost`.
        Ok(reader.doc_count().saturating_mul(2))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn cache_key(&self) -> Option<String> {
        // Field, vertices and distance determine the matched set; the boost
        // is score-only and excluded.
        Some(format!(
            "geopolyline|{:?}|{:?}|{:?}",
            self.field, self.polyline.vertices, self.distance_m
        ))
    }
}

/// A match found by geographical search.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeoMatch {
    /// Document ID
    pub doc_id: u64,
    /// Geographical point of the document
    pub point: GeoPoint,
    /// Distance from query center in meters
    pub distance_m: f64,
    /// Relevance score based on distance
    pub relevance_score: f32,
}

/// Matcher for geographical queries.
#[derive(Debug)]
pub struct GeoMatcher {
    /// Matching documents in order of relevance (distance-sorted)
    matches: Vec<GeoMatch>,
    /// Current iteration position
    current_index: usize,
}

impl GeoMatcher {
    /// Create a new geo matcher.
    ///
    /// Sorts matches into ascending document-id order: `Matcher` iteration
    /// order is a trait contract — boolean conjunction / disjunction drivers
    /// interleave `skip_to` calls and assume monotonically increasing doc
    /// ids. Distance-based ranking is the scorer's concern ([`GeoScorer`]
    /// looks scores up by doc id), so standalone geo ranking is unaffected.
    pub fn new(mut matches: Vec<GeoMatch>) -> Self {
        matches.sort_by_key(|m| m.doc_id);

        GeoMatcher {
            matches,
            current_index: 0,
        }
    }
}

impl Matcher for GeoMatcher {
    fn doc_id(&self) -> u64 {
        if self.current_index >= self.matches.len() {
            u64::MAX
        } else {
            self.matches[self.current_index].doc_id
        }
    }

    fn next(&mut self) -> Result<bool> {
        self.current_index += 1;
        if self.current_index < self.matches.len() {
            Ok(true)
        } else {
            self.current_index = self.matches.len();
            Ok(false)
        }
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        // Forward scan for the first doc id >= target; valid because
        // `GeoMatcher::new` sorts matches by ascending doc id.
        while self.current_index < self.matches.len() {
            let doc_id = self.matches[self.current_index].doc_id;
            if doc_id >= target {
                return Ok(true);
            }
            self.current_index += 1;
        }
        Ok(false)
    }

    fn cost(&self) -> u64 {
        self.matches.len() as u64
    }

    fn is_exhausted(&self) -> bool {
        self.current_index >= self.matches.len()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
thread_local! {
    /// How many scores [`ScoresByDoc::new`] has folded on this thread, for
    /// the tests that a search folds each match once (Issue #1802).
    static SCORES_FOLDED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many scores [`ScoresByDoc::new`] has folded on this thread.
#[cfg(test)]
pub(crate) fn scores_folded() -> usize {
    SCORES_FOLDED.with(std::cell::Cell::get)
}

/// The scores of a geo scorer by document, and the largest of them, the
/// bound it gives for [`Scorer::max_score`] (Issue #1802). The search loop
/// asks for that bound at each document once the collector has a score floor
/// (Issue #1855), so it is found once, here, rather
/// than at each call, which made a search of `n` hits fold about `n²`
/// scores. The scores are not exposed, so that nothing folds them again.
#[derive(Debug)]
pub(crate) struct ScoresByDoc {
    scores: HashMap<u64, f32>,
    largest: f32,
}

impl ScoresByDoc {
    /// The scores of `pairs` of a document and its score (of a document
    /// given twice, the later one), and the largest of them, or 0 when
    /// none is above 0 (a NaN score is skipped).
    pub(crate) fn new(pairs: impl IntoIterator<Item = (u64, f32)>) -> Self {
        let scores: HashMap<u64, f32> = pairs.into_iter().collect();
        #[cfg(test)]
        SCORES_FOLDED.with(|count| count.set(count.get() + scores.len()));
        let largest = scores.values().fold(0.0_f32, |max, &score| max.max(score));
        ScoresByDoc { scores, largest }
    }

    /// The score of `doc_id`, if it is one of the documents.
    pub(crate) fn get(&self, doc_id: u64) -> Option<f32> {
        self.scores.get(&doc_id).copied()
    }

    /// The largest score, found by [`new`](Self::new).
    pub(crate) fn largest(&self) -> f32 {
        self.largest
    }
}

/// Scorer for geographical queries.
#[derive(Debug)]
pub struct GeoScorer {
    /// Document scores based on geographical relevance, and the largest.
    doc_scores: ScoresByDoc,
    /// Query boost factor
    boost: f32,
}

impl GeoScorer {
    /// Create a new geo scorer.
    pub fn new(matches: Vec<GeoMatch>, boost: f32) -> Self {
        GeoScorer {
            doc_scores: ScoresByDoc::new(
                matches
                    .into_iter()
                    .map(|geo_match| (geo_match.doc_id, geo_match.relevance_score)),
            ),
            boost,
        }
    }
}

impl Scorer for GeoScorer {
    fn score(&self, doc_id: u64, _term_freq: f32, _field_length: Option<f32>) -> Result<f32> {
        Ok(self.doc_scores.get(doc_id).unwrap_or(0.0) * self.boost)
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    fn max_score(&self) -> f32 {
        self.doc_scores.largest() * self.boost
    }

    fn name(&self) -> &'static str {
        "GeoScorer"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexical::query::planar_polygon::{
        TREE_MIN_EDGES, on_segment, ray_crosses, segment_meets_box,
    };

    /// Build a `GeoMatch` whose distance deliberately disagrees with its
    /// doc-id order, to exercise the matcher's re-sort.
    fn geo_match(doc_id: u64, distance_m: f64) -> GeoMatch {
        GeoMatch {
            doc_id,
            point: GeoPoint::new(0.0, 0.0),
            distance_m,
            relevance_score: 1.0,
        }
    }

    /// `Matcher` iteration must be in ascending doc-id order even when the
    /// input list is distance-ordered (regression for hits dropped from
    /// boolean conjunctions, GitHub issue #982).
    #[test]
    fn test_geo_matcher_iterates_in_doc_id_order() {
        // Distance order: 7, 1, 4 — doc-id order must win.
        let mut matcher = GeoMatcher::new(vec![
            geo_match(7, 10.0),
            geo_match(1, 20.0),
            geo_match(4, 30.0),
        ]);

        let mut seen = vec![matcher.doc_id()];
        while matcher.next().unwrap() {
            seen.push(matcher.doc_id());
        }
        assert_eq!(seen, vec![1, 4, 7]);
    }

    /// `skip_to` must find every doc id >= target, exactly as a zig-zag
    /// conjunction driver expects (regression for GitHub issue #982).
    #[test]
    fn test_geo_matcher_skip_to_honors_doc_id_order() {
        let mut matcher = GeoMatcher::new(vec![
            geo_match(7, 10.0),
            geo_match(1, 20.0),
            geo_match(4, 30.0),
        ]);

        assert!(matcher.skip_to(2).unwrap());
        assert_eq!(matcher.doc_id(), 4);
        assert!(matcher.skip_to(4).unwrap());
        assert_eq!(matcher.doc_id(), 4);
        assert!(matcher.skip_to(5).unwrap());
        assert_eq!(matcher.doc_id(), 7);
        assert!(!matcher.skip_to(8).unwrap());
        assert!(matcher.is_exhausted());
    }

    #[test]
    fn test_geo_point_creation() {
        let point = GeoPoint::try_new(40.7128, -74.0060).unwrap(); // New York City
        assert_eq!(point.lat, 40.7128);
        assert_eq!(point.lon, -74.0060);

        // Test invalid coordinates
        assert!(GeoPoint::try_new(91.0, 0.0).is_err()); // Invalid latitude
        assert!(GeoPoint::try_new(0.0, 181.0).is_err()); // Invalid longitude
    }

    #[test]
    fn test_geo_distance_calculation() {
        let nyc = GeoPoint::try_new(40.7128, -74.0060).unwrap();
        let la = GeoPoint::try_new(34.0522, -118.2437).unwrap();

        let distance = nyc.distance_to(&la);
        // Distance between NYC and LA is approximately 3 944 km (3 944 000 m)
        assert!((distance - 3_944_000.0).abs() < 100_000.0); // Allow ~100 km tolerance
    }

    #[test]
    fn test_geo_bearing() {
        let nyc = GeoPoint::try_new(40.7128, -74.0060).unwrap();
        let la = GeoPoint::try_new(34.0522, -118.2437).unwrap();

        let bearing = nyc.bearing_to(&la);
        // Bearing from NYC to LA should be roughly west (around 270 degrees)
        assert!(bearing > 200.0 && bearing < 300.0);
    }

    #[test]
    fn test_geo_bounding_box() {
        let min = GeoPoint::try_new(40.0, -75.0).unwrap();
        let max = GeoPoint::try_new(41.0, -74.0).unwrap();
        let bbox = GeoBoundingBox::new(min, max).unwrap();

        let inside_point = GeoPoint::try_new(40.5, -74.5).unwrap();
        let outside_point = GeoPoint::try_new(42.0, -73.0).unwrap();

        assert!(bbox.contains(&inside_point));
        assert!(!bbox.contains(&outside_point));

        let center = bbox.center();
        assert_eq!(center.lat, 40.5);
        assert_eq!(center.lon, -74.5);
    }

    /// #1595: the longitudes of a box as closed ranges: its own, two for a
    /// box that crosses the antimeridian, and the other sign of ±180° for an
    /// edge that lies on it (not for the whole circle).
    #[test]
    fn test_geo_bounding_box_lon_ranges() {
        let ranges = |min_lon: f64, max_lon: f64| {
            GeoBoundingBox::new(GeoPoint::new(0.0, min_lon), GeoPoint::new(1.0, max_lon))
                .unwrap()
                .lon_ranges()
                .iter()
                .collect::<Vec<_>>()
        };
        assert_eq!(ranges(-75.0, -74.0), [(-75.0, -74.0)]);
        assert_eq!(ranges(175.0, -175.0), [(175.0, 180.0), (-180.0, -175.0)]);
        assert_eq!(ranges(175.0, 180.0), [(175.0, 180.0), (-180.0, -180.0)]);
        assert_eq!(ranges(-180.0, -175.0), [(-180.0, -175.0), (180.0, 180.0)]);
        assert_eq!(ranges(-180.0, 180.0), [(-180.0, 180.0)]);
        // Zero width on the antimeridian, and the arc that starts and ends
        // on it.
        assert_eq!(ranges(180.0, 180.0), [(180.0, 180.0), (-180.0, -180.0)]);
        assert_eq!(ranges(-180.0, -180.0), [(-180.0, -180.0), (180.0, 180.0)]);
        assert_eq!(ranges(180.0, -180.0), [(180.0, 180.0), (-180.0, -180.0)]);
    }

    /// A box scores `1` at its center and for every point of a box of size
    /// zero, whose distance from the center may round to more than 0 (±180°
    /// stored with the other sign), falling linearly to `0` at its corners'
    /// distance and staying there past it.
    #[test]
    fn box_score_is_one_at_the_center_and_for_a_box_of_size_zero() {
        assert_eq!(box_score(0.0, 0.0), 1.0);
        assert_eq!(box_score(1e-9, 0.0), 1.0);
        assert_eq!(box_score(0.0, 100.0), 1.0);
        assert_eq!(box_score(25.0, 100.0), 0.75);
        assert_eq!(box_score(100.0, 100.0), 0.0);
        assert_eq!(box_score(150.0, 100.0), 0.0);
    }

    /// #1595: the center of a box that crosses the antimeridian is the
    /// midpoint of its arc, inside the box, and its width is the arc.
    #[test]
    fn test_geo_bounding_box_center_and_dimensions_across_the_antimeridian() {
        for (min_lon, max_lon, width) in [
            (175.0, -175.0, 10.0),
            (170.0, -100.0, 90.0),
            (100.0, -100.0, 160.0),
            (0.5, -0.5, 359.0),
            (180.0, -175.0, 5.0),
            (175.0, -180.0, 5.0),
            // Boxes that do not cross it keep their values.
            (-75.0, -74.0, 1.0),
            (139.0, 139.0, 0.0),
        ] {
            let bbox =
                GeoBoundingBox::new(GeoPoint::new(-20.0, min_lon), GeoPoint::new(-15.0, max_lon))
                    .unwrap();
            let (got_width, height) = bbox.dimensions();
            assert!(
                (got_width - width).abs() < 1e-9,
                "width of [{min_lon}, {max_lon}]: {got_width}"
            );
            assert_eq!(height, 5.0);

            let center = bbox.center();
            assert!(
                bbox.contains(&center),
                "center {center:?} of [{min_lon}, {max_lon}] must be inside it"
            );
            // Half the arc east of the western edge.
            let east_of_min = (center.lon - min_lon).rem_euclid(360.0);
            assert!(
                (east_of_min - width / 2.0).abs() < 1e-9,
                "center {center:?} of [{min_lon}, {max_lon}]"
            );
            let max_distance = bbox.max_distance_from_center();
            assert!(max_distance > 0.0 && max_distance <= std::f64::consts::PI * 6_371_000.0);
        }
    }

    /// #1595: no box the constructor accepts is empty, not even one with
    /// zero width, which the search used to skip.
    #[test]
    fn test_geo_bounding_box_query_is_never_empty() {
        let reader = BkdBackedReader::new(Vec::new());
        for (min_lat, min_lon, max_lat, max_lon) in [
            (40.0, -75.0, 41.0, -74.0),
            (-20.0, 175.0, -15.0, -175.0),
            (30.0, 139.0, 40.0, 139.0),
            (35.0, 130.0, 35.0, 150.0),
            (35.0, 139.0, 35.0, 139.0),
        ] {
            let query = GeoBoundingBoxQuery::within_bounding_box(
                "location", min_lat, min_lon, max_lat, max_lon,
            )
            .unwrap();
            assert!(!query.is_empty(&reader).unwrap());
        }
    }

    #[test]
    fn test_geo_distance_query() {
        let center = GeoPoint::try_new(40.7128, -74.0060).unwrap();
        let query = GeoDistanceQuery::new("location", center, 10_000.0).with_boost(1.5);

        assert_eq!(query.field(), "location");
        assert_eq!(query.center(), center);
        assert_eq!(query.distance_m(), 10_000.0);
        assert_eq!(query.boost(), 1.5);
    }

    #[test]
    fn test_geo_distance_scoring() {
        let center = GeoPoint::try_new(0.0, 0.0).unwrap();
        let query = GeoDistanceQuery::new("location", center, 10_000.0);

        // Test scoring at different distances (meters)
        assert_eq!(query.calculate_distance_score(0.0), 1.0); // At center
        assert_eq!(query.calculate_distance_score(5_000.0), 0.5); // Half distance
        assert_eq!(query.calculate_distance_score(10_000.0), 0.0); // At max distance
        assert_eq!(query.calculate_distance_score(15_000.0), 0.0); // Beyond max distance
    }

    #[test]
    fn test_geo_bounding_box_query() {
        let min = GeoPoint::try_new(40.0, -75.0).unwrap();
        let max = GeoPoint::try_new(41.0, -74.0).unwrap();
        let bbox = GeoBoundingBox::new(min, max).unwrap();
        let query = GeoBoundingBoxQuery::new("location", bbox);

        assert_eq!(query.field(), "location");
        assert_eq!(query.bounding_box().min, min);
        assert_eq!(query.bounding_box().max, max);
    }

    #[test]
    fn test_geo_distance_query_within_radius_factory() {
        let query =
            GeoDistanceQuery::within_radius("location", 40.7128, -74.0060, 10_000.0).unwrap();

        assert_eq!(query.field(), "location");
        assert_eq!(query.center().lat, 40.7128);
        assert_eq!(query.center().lon, -74.0060);
        assert_eq!(query.distance_m(), 10_000.0);
    }

    #[test]
    fn test_geo_distance_query_within_radius_invalid_lat() {
        // Latitude outside [-90, 90] is rejected by GeoPoint::try_new.
        let err = GeoDistanceQuery::within_radius("location", 95.0, 0.0, 10_000.0).unwrap_err();
        assert!(format!("{err}").to_lowercase().contains("lat"));
    }

    #[test]
    fn test_geo_bounding_box_query_within_bounding_box_factory() {
        let query =
            GeoBoundingBoxQuery::within_bounding_box("location", 40.0, -75.0, 41.0, -74.0).unwrap();

        assert_eq!(query.field(), "location");
        assert_eq!(query.bounding_box().min.lat, 40.0);
        assert_eq!(query.bounding_box().min.lon, -75.0);
        assert_eq!(query.bounding_box().max.lat, 41.0);
        assert_eq!(query.bounding_box().max.lon, -74.0);
    }

    #[test]
    fn test_geo_bounding_box_query_within_bounding_box_inverted() {
        // min > max is rejected by GeoBoundingBox::new.
        let err = GeoBoundingBoxQuery::within_bounding_box("location", 50.0, 0.0, 40.0, 10.0)
            .unwrap_err();
        // Error mentions either bounding-box or min/max.
        let msg = format!("{err}").to_lowercase();
        assert!(msg.contains("bounding") || msg.contains("min") || msg.contains("max"));
    }

    #[test]
    fn test_geo_matcher() {
        let matches = vec![
            GeoMatch {
                doc_id: 3,
                point: GeoPoint::try_new(0.0, 0.0).unwrap(),
                distance_m: 1_000.0,
                relevance_score: 0.9,
            },
            GeoMatch {
                doc_id: 1,
                point: GeoPoint::try_new(0.0, 0.0).unwrap(),
                distance_m: 2_000.0,
                relevance_score: 0.8,
            },
        ];

        let mut matcher = GeoMatcher::new(matches);

        // Iterates in ascending doc-id order (the `Matcher` contract used
        // by boolean drivers) — distance ranking is the scorer's job.
        assert_eq!(matcher.doc_id(), 1);

        assert!(matcher.next().unwrap()); // Move to next
        assert_eq!(matcher.doc_id(), 3);

        assert!(!matcher.next().unwrap()); // No more documents
    }

    #[test]
    fn test_geo_scorer() {
        let matches = vec![GeoMatch {
            doc_id: 1,
            point: GeoPoint::try_new(0.0, 0.0).unwrap(),
            distance_m: 1_000.0,
            relevance_score: 0.9,
        }];

        let scorer = GeoScorer::new(matches, 2.0);

        assert_eq!(scorer.score(1, 1.0, None).unwrap(), 0.9 * 2.0);
        assert_eq!(scorer.score(999, 1.0, None).unwrap(), 0.0); // Non-existent document
        assert_eq!(scorer.max_score(), 0.9 * 2.0);
        assert_eq!(scorer.name(), "GeoScorer");
    }

    #[test]
    fn test_enhanced_distance_scoring() {
        let center = GeoPoint::try_new(40.7128, -74.0060).unwrap(); // NYC
        let query = GeoDistanceQuery::new("location", center, 10_000.0);

        // Test point very close to centre (50 m away)
        let close_point = GeoPoint::try_new(40.7130, -74.0062).unwrap();
        let close_score = query.calculate_distance_score_enhanced(50.0, &close_point);

        // Test point at moderate distance (1 km)
        let mid_point = GeoPoint::try_new(40.7200, -74.0100).unwrap();
        let mid_score = query.calculate_distance_score_enhanced(1_000.0, &mid_point);

        // Test point at almost max distance (9 km)
        let far_point = GeoPoint::try_new(40.8000, -74.1000).unwrap();
        let far_score = query.calculate_distance_score_enhanced(9_000.0, &far_point);

        // Scores should decrease with distance, and close points should get precision bonus
        assert!(close_score > mid_score);
        assert!(mid_score > far_score);
        assert!(close_score > 0.9); // Should get precision bonus
    }

    #[test]
    fn test_bounding_box_enhanced_functionality() {
        let min = GeoPoint::try_new(40.0, -75.0).unwrap();
        let max = GeoPoint::try_new(41.0, -74.0).unwrap();
        let bbox = GeoBoundingBox::new(min, max).unwrap();
        let query = GeoBoundingBoxQuery::new("location", bbox);

        // Test that generated candidates include points within bounds
        let candidates = query.generate_bounding_box_candidates();
        assert!(!candidates.is_empty());

        // Test that some candidates are within the bounding box
        let within_count = candidates
            .iter()
            .filter(|(_, point)| query.bounding_box().contains(point))
            .count();
        assert!(within_count > 0);

        // Test scoring for points within bounding box
        let center_point = query.bounding_box().center();
        let center_score = query.calculate_bounding_box_score(&center_point);

        let corner_point = query.bounding_box().min;
        let corner_score = query.calculate_bounding_box_score(&corner_point);

        // Center should generally score higher than corners
        assert!(center_score >= corner_score);
    }

    #[test]
    fn test_spatial_bounding_box_creation() {
        let center = GeoPoint::try_new(40.7128, -74.0060).unwrap(); // NYC
        let query = GeoDistanceQuery::new("location", center, 5_000.0); // 5 km radius

        let bounds = query.cap_bounds();

        // Check that the bounds contain the center
        assert!(bounds.contains(&center));

        // Check that the bounds are roughly the right size
        assert_eq!(bounds.lon_ranges.len(), 1, "no antimeridian crossing");
        let (min_lon, max_lon) = bounds.lon_ranges[0];
        let width = max_lon - min_lon;
        let height = bounds.max_lat - bounds.min_lat;
        assert!(width > 0.0 && width < 1.0); // Should be less than 1 degree
        assert!(height > 0.0 && height < 1.0);

        // The center should be approximately in the middle of the bounds
        // (within ~1 km).
        let bounds_center = GeoPoint::new(
            (bounds.min_lat + bounds.max_lat) / 2.0,
            (min_lon + max_lon) / 2.0,
        );
        let center_distance = center.distance_to(&bounds_center);
        assert!(center_distance < 1_000.0);
    }

    #[test]
    fn test_geographic_relevance_calculation() {
        let center = GeoPoint::try_new(40.7128, -74.0060).unwrap();
        let query = GeoDistanceQuery::new("location", center, 10_000.0);

        // Test temperate zone bonus
        let temperate_point = GeoPoint::try_new(45.0, 0.0).unwrap(); // Temperate zone
        let tropical_point = GeoPoint::try_new(10.0, 0.0).unwrap(); // Tropical zone

        let temperate_bonus = query.calculate_geographic_relevance(&temperate_point);
        let tropical_bonus = query.calculate_geographic_relevance(&tropical_point);

        assert!(temperate_bonus > tropical_bonus);

        // Test equator bonus
        let equator_point = GeoPoint::try_new(2.0, 0.0).unwrap(); // Near equator
        let non_equator_point = GeoPoint::try_new(45.0, 0.0).unwrap();

        let equator_geo_bonus = query.calculate_geographic_relevance(&equator_point);
        let non_equator_geo_bonus = query.calculate_geographic_relevance(&non_equator_point);

        // Both should have some bonus, but for different reasons
        assert!(equator_geo_bonus > 0.0);
        assert!(non_equator_geo_bonus > 0.0);
    }

    /// Reader with a configurable stored-doc id set that counts
    /// `document()` probes. `max_doc()` deliberately disagrees with the
    /// id set to model sparse id spaces (post-merge segments, per-segment
    /// fanout views reporting the global `max_doc`) — see #996 / #994.
    /// Every present doc carries a `location` geo point near Tokyo.
    #[derive(Debug)]
    struct GeoCountingReader {
        ids: Vec<u64>,
        max_doc: u64,
        document_calls: std::sync::atomic::AtomicU64,
    }

    impl GeoCountingReader {
        fn new(ids: Vec<u64>, max_doc: u64) -> Self {
            GeoCountingReader {
                ids,
                max_doc,
                document_calls: std::sync::atomic::AtomicU64::new(0),
            }
        }

        fn calls(&self) -> u64 {
            self.document_calls
                .load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    impl LexicalIndexReader for GeoCountingReader {
        fn doc_count(&self) -> u64 {
            self.max_doc
        }
        fn max_doc(&self) -> u64 {
            self.max_doc
        }
        fn is_deleted(&self, _doc_id: u64) -> bool {
            false
        }
        fn document(
            &self,
            doc_id: u64,
        ) -> crate::error::Result<Option<crate::lexical::core::document::Document>> {
            self.document_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if self.ids.contains(&doc_id) {
                let doc = crate::data::Document::builder()
                    .add_field(
                        "location",
                        crate::data::DataValue::Geo(GeoPoint::new(35.68, 139.76)),
                    )
                    .build();
                Ok(Some(doc))
            } else {
                Ok(None)
            }
        }
        fn doc_ids(&self) -> crate::error::Result<Vec<u64>> {
            Ok(self.ids.clone())
        }
        fn term_info(
            &self,
            _field: &str,
            _term: &str,
        ) -> crate::error::Result<Option<crate::lexical::reader::ReaderTermInfo>> {
            Ok(None)
        }
        fn postings(
            &self,
            _field: &str,
            _term: &str,
        ) -> crate::error::Result<Option<Box<dyn crate::lexical::reader::PostingIterator>>>
        {
            Ok(None)
        }
        fn field_stats(
            &self,
            _field: &str,
        ) -> crate::error::Result<Option<crate::lexical::reader::FieldStats>> {
            Ok(None)
        }
        fn close(&mut self) -> crate::error::Result<()> {
            Ok(())
        }
        fn is_closed(&self) -> bool {
            false
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    fn drain_matcher(mut matcher: Box<dyn Matcher>) -> Vec<u64> {
        let mut found = Vec::new();
        while !matcher.is_exhausted() {
            let doc_id = matcher.doc_id();
            if doc_id == u64::MAX {
                break;
            }
            found.push(doc_id);
            if !matcher.next().unwrap() {
                break;
            }
        }
        found
    }

    /// #996 regression: the BKD-less bounding-box fallback must probe
    /// only the doc ids actually present — not the dense `0..max_doc()`
    /// range, which both over-scans (fanout-global `max_doc`) and
    /// under-scans (ids above `max_doc` in sparse post-merge segments).
    #[test]
    fn bbox_fallback_scans_only_present_doc_ids() {
        let reader = GeoCountingReader::new(vec![5, 1500], 10);
        let query =
            GeoBoundingBoxQuery::within_bounding_box("location", 34.0, 138.0, 37.0, 141.0).unwrap();

        let found = drain_matcher(query.matcher(&reader).unwrap());

        assert_eq!(
            found,
            vec![5, 1500],
            "id above max_doc() must not be missed"
        );
        assert_eq!(
            reader.calls(),
            2,
            "fallback must probe only the present ids"
        );
    }

    /// #1000: a cell wholly inside the box would be classified `Inside`
    /// by a plain range visitor — `GeoBoxPointsVisitor` must say
    /// `Crosses` so the BKD streams the points and the coordinates stay
    /// available (2D twin of `nearest_visitor_never_returns_inside`).
    #[test]
    fn geo_box_points_visitor_never_returns_inside() {
        let visitor = GeoBoxPointsVisitor::new(0.0, 0.0, 10.0, 10.0);

        let contained = AABB::new(vec![4.0, 4.0], vec![6.0, 6.0]).unwrap();
        assert_eq!(visitor.compare(&contained), CellRelation::Crosses);

        let overlapping = AABB::new(vec![-5.0, -5.0], vec![5.0, 5.0]).unwrap();
        assert_eq!(visitor.compare(&overlapping), CellRelation::Crosses);

        let disjoint = AABB::new(vec![20.0, 20.0], vec![30.0, 30.0]).unwrap();
        assert_eq!(visitor.compare(&disjoint), CellRelation::Outside);
    }

    /// #1000: `visit` records only in-box points, with closed bounds on
    /// both ends (matching the previous `range_search(.., true, true)`),
    /// and `into_candidates` sorts by doc id. Since #1174 it keeps every
    /// point of a document (multi-valued fields); the per-document dedup
    /// happens in `find_matches`, after the radius / box test, keeping the
    /// closest point.
    #[test]
    fn geo_box_points_visitor_filters_and_orders() {
        let mut visitor = GeoBoxPointsVisitor::new(0.0, 0.0, 10.0, 10.0);

        visitor.visit(7, &[5.0, 5.0]); // inside
        visitor.visit(3, &[0.0, 10.0]); // on the boundary — inclusive
        visitor.visit(9, &[10.5, 5.0]); // outside (lat)
        visitor.visit(1, &[5.0, -0.1]); // outside (lon)
        visitor.visit(7, &[6.0, 6.0]); // second point of doc 7 — kept
        visitor.visit_inside(2); // must be ignored (no coordinates)

        let candidates = visitor.into_candidates();
        let ids: Vec<u64> = candidates.iter().map(|(doc_id, _)| *doc_id).collect();
        assert_eq!(
            ids,
            vec![3, 7, 7],
            "sorted, boundary-inclusive, every point kept"
        );
    }

    /// #1174: the distance query must not lose a document whose first
    /// traversed point lies inside the enclosing rectangle but outside the
    /// circle while a later point lies inside the circle — and it reports
    /// each document once, by its closest point.
    #[test]
    fn distance_query_keeps_the_closest_point_per_document() {
        let center = GeoPoint::new(0.0, 0.0);
        let query = GeoDistanceQuery::new("location", center, 150_000.0);
        let bounds = query.cap_bounds();
        // A rectangle corner: inside the bounds, outside the circle.
        let corner = [bounds.max_lat - 1e-6, bounds.lon_ranges[0].1 - 1e-6];
        assert!(center.distance_to(&GeoPoint::new(corner[0], corner[1])) > 150_000.0);

        let reader = BkdBackedReader::new(vec![
            (1, corner),
            (1, [0.5, 0.0]), // ≈ 55 km — the closest point of doc 1
            (1, [1.0, 0.0]), // ≈ 111 km
            (2, corner),     // doc 2 has no in-circle point
            (3, [1.0, 0.0]), // single point, ≈ 111 km
        ]);

        let matches = query.find_matches(&reader).unwrap();
        let ids: Vec<u64> = matches.iter().map(|m| m.doc_id).collect();
        assert_eq!(ids, vec![1, 3], "closest first, doc 1 once, doc 2 absent");
        assert!(
            (matches[0].distance_m - center.distance_to(&GeoPoint::new(0.5, 0.0))).abs() < 1e-6,
            "doc 1 is reported by its closest point"
        );
    }

    /// In-memory `BKDTree` that streams its fixed points through
    /// `visit()` (always-`Crosses` semantics — a legal tree behavior).
    #[derive(Debug)]
    struct FakeBkdTree {
        points: Vec<(u64, [f64; 2])>,
    }

    impl crate::lexical::index::structures::bkd_tree::BKDTree for FakeBkdTree {
        fn intersect(
            &self,
            visitor: &mut dyn crate::lexical::index::structures::visitor::IntersectVisitor,
        ) -> Result<()> {
            for (doc_id, point) in &self.points {
                visitor.visit(*doc_id, point);
            }
            Ok(())
        }
    }

    /// Reader whose geo field is backed by a [`FakeBkdTree`] and whose
    /// stored documents are absent (`document()` returns `None`, as for
    /// an `indexed = true, stored = false` field) while counting probes.
    #[derive(Debug)]
    struct BkdBackedReader {
        points: Vec<(u64, [f64; 2])>,
        document_calls: std::sync::atomic::AtomicU64,
    }

    impl BkdBackedReader {
        fn new(points: Vec<(u64, [f64; 2])>) -> Self {
            BkdBackedReader {
                points,
                document_calls: std::sync::atomic::AtomicU64::new(0),
            }
        }

        fn calls(&self) -> u64 {
            self.document_calls
                .load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    impl LexicalIndexReader for BkdBackedReader {
        fn doc_count(&self) -> u64 {
            self.points.len() as u64
        }
        fn max_doc(&self) -> u64 {
            self.points.iter().map(|(id, _)| id + 1).max().unwrap_or(0)
        }
        fn is_deleted(&self, _doc_id: u64) -> bool {
            false
        }
        fn document(
            &self,
            _doc_id: u64,
        ) -> crate::error::Result<Option<crate::lexical::core::document::Document>> {
            self.document_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(None)
        }
        fn get_bkd_tree(
            &self,
            _field: &str,
        ) -> crate::error::Result<
            Option<std::sync::Arc<dyn crate::lexical::index::structures::bkd_tree::BKDTree>>,
        > {
            Ok(Some(std::sync::Arc::new(FakeBkdTree {
                points: self.points.clone(),
            })))
        }
        fn term_info(
            &self,
            _field: &str,
            _term: &str,
        ) -> crate::error::Result<Option<crate::lexical::reader::ReaderTermInfo>> {
            Ok(None)
        }
        fn postings(
            &self,
            _field: &str,
            _term: &str,
        ) -> crate::error::Result<Option<Box<dyn crate::lexical::reader::PostingIterator>>>
        {
            Ok(None)
        }
        fn field_stats(
            &self,
            _field: &str,
        ) -> crate::error::Result<Option<crate::lexical::reader::FieldStats>> {
            Ok(None)
        }
        fn close(&mut self) -> crate::error::Result<()> {
            Ok(())
        }
        fn is_closed(&self) -> bool {
            false
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// #1000 regression: the BKD path must take coordinates from the
    /// tree itself and never probe stored documents (which do not exist
    /// for an `indexed = true, stored = false` field).
    #[test]
    fn bkd_path_uses_tree_coordinates_without_stored_doc_probes() {
        let reader = BkdBackedReader::new(vec![
            (5, [35.68, 139.76]), // Tokyo
            (7, [34.69, 135.50]), // Osaka
            (9, [50.0, 10.0]),    // outside the Japan box
        ]);

        let bbox =
            GeoBoundingBoxQuery::within_bounding_box("location", 30.0, 128.0, 46.0, 146.0).unwrap();
        assert_eq!(drain_matcher(bbox.matcher(&reader).unwrap()), vec![5, 7]);

        let distance =
            GeoDistanceQuery::within_radius("location", 35.68, 139.76, 50_000.0).unwrap();
        assert_eq!(drain_matcher(distance.matcher(&reader).unwrap()), vec![5]);

        assert_eq!(
            reader.calls(),
            0,
            "the BKD path must not probe stored documents"
        );
    }

    /// #996 regression: `matcher_scorer()` must run the candidate scan
    /// once, shared between the matcher and the scorer — not once each.
    #[test]
    fn matcher_scorer_shares_one_candidate_pass() {
        let reader = GeoCountingReader::new(vec![5, 1500], 10);
        let query =
            GeoBoundingBoxQuery::within_bounding_box("location", 34.0, 138.0, 37.0, 141.0).unwrap();

        let (matcher, scorer) = query.matcher_scorer(&reader).unwrap();

        assert_eq!(
            reader.calls(),
            2,
            "one probe per present id — the candidate pass must run exactly once"
        );
        assert_eq!(drain_matcher(matcher), vec![5, 1500]);
        // The shared result must still feed distance-based scores.
        assert!(scorer.score(5, 1.0, None).unwrap() > 0.0);
    }

    /// #996 regression: same gate for the distance-query fallback.
    #[test]
    fn distance_fallback_scans_only_present_doc_ids() {
        let reader = GeoCountingReader::new(vec![5, 1500], 10);
        let query = GeoDistanceQuery::within_radius("location", 35.68, 139.76, 50_000.0).unwrap();

        let found = drain_matcher(query.matcher(&reader).unwrap());

        assert_eq!(
            found,
            vec![5, 1500],
            "id above max_doc() must not be missed"
        );
        assert_eq!(
            reader.calls(),
            2,
            "fallback must probe only the present ids"
        );
    }

    /// Reader whose geo field is a real [`BKDReader`] written over
    /// `points`, so `compare` pruning runs (the [`FakeBkdTree`] above
    /// visits every point and never prunes).
    #[derive(Debug)]
    struct RealBkdReader {
        tree: std::sync::Arc<dyn crate::lexical::index::structures::bkd_tree::BKDTree>,
        max_doc: u64,
    }

    impl RealBkdReader {
        fn new(points: &[(u64, [f64; 2])]) -> Self {
            use crate::lexical::index::structures::bkd_tree::{BKDReader, BKDWriter};
            use crate::storage::Storage;
            use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

            let storage = std::sync::Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let flat: Vec<f64> = points.iter().flat_map(|(_, p)| p.iter().copied()).collect();
            let doc_ids: Vec<u64> = points.iter().map(|(id, _)| *id).collect();
            {
                let output = storage.create_output("geo.bkd").unwrap();
                // Small blocks so that a few hundred points span many
                // leaves and the index-node pruning is exercised.
                let mut writer = BKDWriter::new(output, 2).with_block_size(16);
                writer.write(&flat, &doc_ids).unwrap();
                writer.finish().unwrap();
            }
            let reader = BKDReader::open(storage, "geo.bkd").unwrap();
            RealBkdReader {
                tree: std::sync::Arc::new(reader),
                max_doc: doc_ids.iter().max().map_or(0, |m| m + 1),
            }
        }
    }

    impl LexicalIndexReader for RealBkdReader {
        fn doc_count(&self) -> u64 {
            self.max_doc
        }
        fn max_doc(&self) -> u64 {
            self.max_doc
        }
        fn is_deleted(&self, _doc_id: u64) -> bool {
            false
        }
        fn document(
            &self,
            _doc_id: u64,
        ) -> crate::error::Result<Option<crate::lexical::core::document::Document>> {
            Ok(None)
        }
        fn get_bkd_tree(
            &self,
            _field: &str,
        ) -> crate::error::Result<
            Option<std::sync::Arc<dyn crate::lexical::index::structures::bkd_tree::BKDTree>>,
        > {
            Ok(Some(self.tree.clone()))
        }
        fn term_info(
            &self,
            _field: &str,
            _term: &str,
        ) -> crate::error::Result<Option<crate::lexical::reader::ReaderTermInfo>> {
            Ok(None)
        }
        fn postings(
            &self,
            _field: &str,
            _term: &str,
        ) -> crate::error::Result<Option<Box<dyn crate::lexical::reader::PostingIterator>>>
        {
            Ok(None)
        }
        fn field_stats(
            &self,
            _field: &str,
        ) -> crate::error::Result<Option<crate::lexical::reader::FieldStats>> {
            Ok(None)
        }
        fn close(&mut self) -> crate::error::Result<()> {
            Ok(())
        }
        fn is_closed(&self) -> bool {
            false
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// Doc ids within `distance_m` of `center` by a linear haversine scan:
    /// the reference every pruned search below is compared against.
    fn brute_force_within(
        center: GeoPoint,
        distance_m: f64,
        points: &[(u64, [f64; 2])],
    ) -> Vec<u64> {
        let mut ids: Vec<u64> = points
            .iter()
            .filter(|(_, p)| center.distance_to(&GeoPoint::new(p[0], p[1])) <= distance_m)
            .map(|(id, _)| *id)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    fn matched_ids(query: &GeoDistanceQuery, reader: &dyn LexicalIndexReader) -> Vec<u64> {
        let mut ids: Vec<u64> = query
            .find_matches(reader)
            .unwrap()
            .iter()
            .map(|m| m.doc_id)
            .collect();
        ids.sort_unstable();
        ids
    }

    /// #1593: a circle crossing the antimeridian matches the points on
    /// both sides of it.
    #[test]
    fn distance_query_crosses_the_antimeridian() {
        let points = vec![
            (1, [0.0, 179.8]),  // ≈ 11 km east of the centre
            (2, [0.0, -179.9]), // ≈ 22 km, on the far side of ±180
            (3, [0.0, -179.0]), // ≈ 122 km, outside
            (4, [0.0, 179.0]),  // ≈ 100 km, outside
            (5, [0.1, -180.0]), // ≈ 15 km, stored with the -180 sign
        ];
        let center = GeoPoint::new(0.0, 179.9);
        let query = GeoDistanceQuery::new("location", center, 50_000.0);
        assert_eq!(brute_force_within(center, 50_000.0, &points), vec![1, 2, 5]);

        let bounds = query.cap_bounds();
        assert_eq!(
            bounds.lon_ranges.len(),
            2,
            "split at the antimeridian: {bounds:?}"
        );

        assert_eq!(
            matched_ids(&query, &RealBkdReader::new(&points)),
            vec![1, 2, 5]
        );
        assert_eq!(
            matched_ids(&query, &BkdBackedReader::new(points)),
            vec![1, 2, 5]
        );
    }

    /// #1593: a circle containing a pole covers every longitude.
    #[test]
    fn distance_query_wraps_around_the_pole() {
        let points = vec![
            (1, [89.9, 160.0]),  // ≈ 2 km
            (2, [89.9, -170.0]), // ≈ 4 km, "behind" the pole in longitude
            (3, [89.9, -10.0]),  // ≈ 22 km, through the pole
            (4, [89.0, 170.0]),  // ≈ 100 km, outside
            (5, [-89.9, 170.0]), // the other pole, outside
        ];
        let center = GeoPoint::new(89.9, 170.0);
        let query = GeoDistanceQuery::new("location", center, 50_000.0);
        assert_eq!(brute_force_within(center, 50_000.0, &points), vec![1, 2, 3]);

        let bounds = query.cap_bounds();
        assert_eq!(bounds.lon_ranges, vec![(-180.0, 180.0)], "{bounds:?}");
        assert_eq!(bounds.max_lat, 90.0);

        assert_eq!(
            matched_ids(&query, &RealBkdReader::new(&points)),
            vec![1, 2, 3]
        );
        assert_eq!(
            matched_ids(&query, &BkdBackedReader::new(points)),
            vec![1, 2, 3]
        );
    }

    /// #1593: at high latitude the circle's widest longitude extent lies
    /// nearer the pole than the centre, so a box of `δ / cos(center.lat)`
    /// degrees cuts off the circle's flanks.
    #[test]
    fn distance_query_keeps_the_flanks_of_a_high_latitude_circle() {
        let points = vec![
            (1, [80.0, 20.0]),    // ≈ 384 km, inside the old box
            (2, [81.059, 26.5]),  // ≈ 494 km, inside the circle, outside the old box
            (3, [81.059, -26.5]), // mirror of 2
            (4, [80.0, 30.0]),    // ≈ 572 km, outside
        ];
        let center = GeoPoint::new(80.0, 0.0);
        let query = GeoDistanceQuery::new("location", center, 500_000.0);
        assert_eq!(
            brute_force_within(center, 500_000.0, &points),
            vec![1, 2, 3]
        );

        assert_eq!(
            matched_ids(&query, &RealBkdReader::new(&points)),
            vec![1, 2, 3]
        );
        assert_eq!(
            matched_ids(&query, &BkdBackedReader::new(points)),
            vec![1, 2, 3]
        );
    }

    /// #1593: the pruned search returns exactly the linear-scan set for
    /// random centres (including near the poles and the antimeridian) and
    /// radii up to 1 000 km, against a real BKD tree.
    #[test]
    fn distance_query_matches_brute_force_everywhere() {
        // Deterministic LCG so a failure reproduces.
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };

        // Points everywhere, denser near the poles and the antimeridian
        // where the old box failed.
        let mut points: Vec<(u64, [f64; 2])> = Vec::new();
        for i in 0..1_500u64 {
            let (lat, lon) = match i % 3 {
                0 => (next() * 180.0 - 90.0, next() * 360.0 - 180.0),
                1 => (
                    (next() * 10.0 + 80.0) * if next() < 0.5 { 1.0 } else { -1.0 },
                    next() * 360.0 - 180.0,
                ),
                _ => (
                    next() * 180.0 - 90.0,
                    (next() * 20.0 + 170.0) * if next() < 0.5 { 1.0 } else { -1.0 },
                ),
            };
            points.push((i, [lat, lon.clamp(-180.0, 180.0)]));
        }
        let reader = RealBkdReader::new(&points);

        let mut nonempty = 0;
        for _ in 0..300 {
            let (lat, lon) = match (next() * 3.0) as u32 {
                0 => (next() * 180.0 - 90.0, next() * 360.0 - 180.0),
                1 => (
                    (next() * 10.0 + 80.0) * if next() < 0.5 { 1.0 } else { -1.0 },
                    next() * 360.0 - 180.0,
                ),
                _ => (
                    next() * 180.0 - 90.0,
                    (next() * 10.0 + 170.0) * if next() < 0.5 { 1.0 } else { -1.0 },
                ),
            };
            let center = GeoPoint::new(lat, lon.clamp(-180.0, 180.0));
            let distance_m = next() * 1_000_000.0;
            let query = GeoDistanceQuery::new("location", center, distance_m);
            let expected = brute_force_within(center, distance_m, &points);
            nonempty += usize::from(!expected.is_empty());
            assert_eq!(
                matched_ids(&query, &reader),
                expected,
                "center=({lat}, {lon}) radius={distance_m}"
            );
        }
        assert!(
            nonempty > 100,
            "the random queries should mostly hit something"
        );
    }

    /// A radius covering the whole sphere or more is bounded by the whole
    /// sphere, not by an inverted box.
    #[test]
    fn cap_bounds_degenerate_radii() {
        let center = GeoPoint::new(10.0, 20.0);
        let whole = GeoDistanceQuery::new("location", center, 25_000_000.0).cap_bounds();
        assert_eq!(whole, CapBounds::whole_sphere());

        let zero = GeoDistanceQuery::new("location", center, 0.0).cap_bounds();
        assert!(zero.contains(&center));
        assert!(!zero.contains(&GeoPoint::new(10.0, 20.001)));
    }

    fn square_with_a_hole() -> GeoPolygon {
        let ring = |points: &[(f64, f64)]| -> Vec<GeoPoint> {
            points
                .iter()
                .map(|&(lat, lon)| GeoPoint::new(lat, lon))
                .collect()
        };
        GeoPolygon::new(
            ring(&[(10.0, 10.0), (10.0, 30.0), (30.0, 30.0), (30.0, 10.0)]),
            vec![ring(&[
                (15.0, 15.0),
                (15.0, 25.0),
                (25.0, 25.0),
                (25.0, 15.0),
            ])],
        )
        .unwrap()
    }

    fn across_the_antimeridian() -> GeoPolygon {
        GeoPolygonQuery::within_polygon(
            "location",
            &[
                (-20.0, 170.0),
                (-20.0, -170.0),
                (-10.0, -170.0),
                (-10.0, 170.0),
            ],
            &[],
        )
        .unwrap()
        .polygon()
        .clone()
    }

    /// Deterministic pseudo-random numbers in `[0, 1)` (xorshift64*).
    fn uniform(state: &mut u64) -> f64 {
        *state ^= *state >> 12;
        *state ^= *state << 25;
        *state ^= *state >> 27;
        (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Issue #1596: a point on an exterior edge or vertex is inside, one on
    /// a hole's edge or vertex is not, and a polygon across the antimeridian
    /// holds both signs of ±180.
    #[test]
    fn a_polygon_contains_its_exterior_boundary_and_not_its_holes() {
        let polygon = square_with_a_hole();
        let mut wrong = Vec::new();
        for (lat, lon, expected) in [
            (10.0, 20.0, true),  // an exterior edge
            (30.0, 30.0, true),  // an exterior vertex
            (12.0, 12.0, true),  // inside
            (15.0, 20.0, false), // a hole's edge
            (25.0, 25.0, false), // a hole's vertex
            (20.0, 20.0, false), // in the hole
            (9.0, 20.0, false),  // outside
            (20.0, 30.0 + 1e-6, false),
        ] {
            if polygon.contains(&GeoPoint::new(lat, lon)) != expected {
                wrong.push(format!("({lat}, {lon}) should be {expected}"));
            }
        }
        let polygon = across_the_antimeridian();
        for (lat, lon, expected) in [
            (-15.0, 175.0, true),
            (-15.0, -175.0, true),
            (-15.0, 180.0, true),
            (-15.0, -180.0, true),
            (-15.0, 0.0, false),
            (-15.0, 165.0, false),
        ] {
            if polygon.contains(&GeoPoint::new(lat, lon)) != expected {
                wrong.push(format!("across: ({lat}, {lon}) should be {expected}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1596: `relate` never says `Inside` of a cell with a point
    /// outside, nor `Outside` of one with a point inside, on random cells.
    #[test]
    fn a_polygon_relates_cells_without_mistakes() {
        let mut state = 7_u64;
        let mut wrong = Vec::new();
        let mut seen = [0_usize; 3];
        for polygon in [square_with_a_hole(), across_the_antimeridian()] {
            for _ in 0..2_000 {
                let lat = -40.0 + 80.0 * uniform(&mut state);
                let lon = -180.0 + 360.0 * uniform(&mut state);
                let height = 15.0 * uniform(&mut state);
                let width = 15.0 * uniform(&mut state);
                let min = [lat, lon];
                let max = [lat + height, (lon + width).min(180.0)];
                let relation = polygon.relate(&min, &max);
                seen[relation as usize] += 1;
                if relation == CellRelation::Crosses {
                    continue;
                }
                // A grid of points of the cell, its corners and edges too.
                for i in 0..=8 {
                    for j in 0..=8 {
                        let p_lat = min[0] + (max[0] - min[0]) * f64::from(i) / 8.0;
                        let p_lon = min[1] + (max[1] - min[1]) * f64::from(j) / 8.0;
                        let inside = polygon.contains_lat_lon(p_lat, p_lon);
                        if inside != (relation == CellRelation::Inside) {
                            wrong.push(format!(
                                "{relation:?} cell {min:?}..{max:?} has ({p_lat}, {p_lon}) \
                                 inside: {inside}"
                            ));
                        }
                    }
                }
            }
        }
        assert!(
            seen.iter().all(|count| *count > 0),
            "every relation should come up: {seen:?}"
        );
        assert!(
            wrong.is_empty(),
            "{} mistakes: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// Issue #1596: through a BKD of many points, a polygon tests far fewer
    /// points one by one than the BKD holds, taking the cells inside it
    /// whole, and finds what a linear scan finds.
    #[test]
    fn a_polygon_prunes_the_bkd() {
        use crate::lexical::index::structures::bkd_tree::{BKDReader, BKDTree, BKDWriter};
        use crate::storage::Storage;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let n = 20_000_u64;
        let mut state = 11_u64;
        let points: Vec<[f64; 2]> = (0..n)
            .map(|_| {
                [
                    -60.0 + 120.0 * uniform(&mut state),
                    -180.0 + 360.0 * uniform(&mut state),
                ]
            })
            .collect();
        let storage = std::sync::Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        {
            let output = storage.create_output("geo.bkd").unwrap();
            let mut writer = BKDWriter::new(output, 2).with_block_size(64);
            let flat: Vec<f64> = points.iter().flatten().copied().collect();
            let doc_ids: Vec<u64> = (0..n).collect();
            writer.write(&flat, &doc_ids).unwrap();
            writer.finish().unwrap();
        }
        let tree = BKDReader::open(storage, "geo.bkd").unwrap();

        // A large one, whose hits are mostly in cells inside it. It is 300
        // degrees wide, so its long edges have a vertex in the middle: an
        // edge takes the shorter way, and from -150 to 150 that is the 60
        // degrees across the antimeridian.
        let large = GeoPolygonQuery::within_polygon(
            "location",
            &[
                (-50.0, -150.0),
                (-50.0, 0.0),
                (-50.0, 150.0),
                (50.0, 150.0),
                (50.0, 0.0),
                (50.0, -150.0),
            ],
            &[&[(-10.0, -10.0), (-10.0, 10.0), (10.0, 10.0), (10.0, -10.0)]],
        )
        .unwrap()
        .polygon()
        .clone();

        let mut wrong = Vec::new();
        for (name, polygon, is_large) in [
            ("square with a hole", square_with_a_hole(), false),
            ("across the antimeridian", across_the_antimeridian(), false),
            ("large with a hole", large, true),
        ] {
            let mut visitor = GeoPolygonVisitor::new(&polygon);
            tree.intersect(&mut visitor).unwrap();
            let visited = visitor.visited;
            let mut found = visitor.hits;
            found.sort_unstable();
            let expected: Vec<u64> = (0..n)
                .filter(|&id| {
                    let [lat, lon] = points[id as usize];
                    polygon.contains_lat_lon(lat, lon)
                })
                .collect();
            if found != expected {
                wrong.push(format!(
                    "{name}: found {} ids, expected {}",
                    found.len(),
                    expected.len()
                ));
            }
            // Only the points of the cells across an edge are tested one
            // by one: a tenth of the points at most for the small polygons,
            // and fewer than half of the hits for the large one, whose
            // other hits come from cells taken whole.
            let pruned = if is_large {
                visited * 2 < found.len()
            } else {
                visited * 10 < n as usize
            };
            if !pruned {
                wrong.push(format!(
                    "{name}: tested {visited} of {n} points one by one, for {} hits",
                    found.len()
                ));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// The linear scan the edge trees replaced (Issue #1762): every edge of
    /// every ring, over the rings [`unwrapped_rings`] gives, the same rings
    /// `GeoPolygon::new` builds its trees from, so an edge a tree loses is a
    /// mismatch too.
    struct LinearPolygon {
        rings: Vec<Vec<[f64; 2]>>,
        min: [f64; 2],
        max: [f64; 2],
    }

    impl LinearPolygon {
        fn of(polygon: &GeoPolygon) -> Self {
            let rings = unwrapped_rings(polygon.exterior(), polygon.holes()).unwrap();
            let (min, max) = ring_bounds(&rings[0]);
            LinearPolygon { rings, min, max }
        }

        fn ring_contains(ring: &[[f64; 2]], lat: f64, lon: f64) -> bool {
            let mut inside = false;
            for edge in ring.windows(2) {
                if on_segment::<Degrees>(edge[0], edge[1], lat, lon) {
                    return true;
                }
                if ray_crosses(edge[0], edge[1], lat, lon) {
                    inside = !inside;
                }
            }
            inside
        }

        fn contains_unwrapped(&self, lat: f64, lon: f64) -> bool {
            Self::ring_contains(&self.rings[0], lat, lon)
                && !self.rings[1..]
                    .iter()
                    .any(|hole| Self::ring_contains(hole, lat, lon))
        }

        fn contains_lat_lon(&self, lat: f64, lon: f64) -> bool {
            if lat < self.min[0] - ON_EDGE_DEGREES || lat > self.max[0] + ON_EDGE_DEGREES {
                return false;
            }
            [-360.0, 0.0, 360.0].iter().any(|shift| {
                let lon = lon + shift;
                lon >= self.min[1] - ON_EDGE_DEGREES
                    && lon <= self.max[1] + ON_EDGE_DEGREES
                    && self.contains_unwrapped(lat, lon)
            })
        }

        fn relate(&self, min: &[f64], max: &[f64]) -> CellRelation {
            let mut crosses = false;
            for shift in [-360.0, 0.0, 360.0] {
                let cell = [min[0], min[1] + shift, max[0], max[1] + shift];
                match self.relate_unwrapped(cell) {
                    CellRelation::Inside => return CellRelation::Inside,
                    CellRelation::Crosses => crosses = true,
                    CellRelation::Outside => {}
                }
            }
            if crosses {
                CellRelation::Crosses
            } else {
                CellRelation::Outside
            }
        }

        fn relate_unwrapped(&self, cell: [f64; 4]) -> CellRelation {
            let near = [
                cell[0] - ON_EDGE_DEGREES,
                cell[1] - ON_EDGE_DEGREES,
                cell[2] + ON_EDGE_DEGREES,
                cell[3] + ON_EDGE_DEGREES,
            ];
            if near[2] < self.min[0]
                || near[0] > self.max[0]
                || near[3] < self.min[1]
                || near[1] > self.max[1]
            {
                return CellRelation::Outside;
            }
            let meets = self
                .rings
                .iter()
                .flat_map(|ring| ring.windows(2))
                .any(|edge| segment_meets_box(edge[0], edge[1], near));
            if meets {
                return CellRelation::Crosses;
            }
            if self.contains_unwrapped(cell[0], cell[1]) {
                CellRelation::Inside
            } else {
                CellRelation::Outside
            }
        }
    }

    /// A longitude brought within `[-180, 180]`.
    fn wrap_lon(lon: f64) -> f64 {
        if lon > 180.0 {
            lon - 360.0
        } else if lon < -180.0 {
            lon + 360.0
        } else {
            lon
        }
    }

    /// `vertices` vertices around `(lat, lon)`, at a distance in degrees
    /// drawn from `[r_min, r_max]` for each (a regular polygon when they are
    /// equal), with the longitudes within `[-180, 180]`.
    fn star(
        (lat, lon): (f64, f64),
        vertices: usize,
        (r_min, r_max): (f64, f64),
        state: &mut u64,
    ) -> Vec<GeoPoint> {
        (0..vertices)
            .map(|i| {
                let angle = std::f64::consts::TAU * i as f64 / vertices as f64;
                let r = r_min + (r_max - r_min) * uniform(state);
                GeoPoint::new(lat + r * angle.sin(), wrap_lon(lon + r * angle.cos()))
            })
            .collect()
    }

    /// A comb of `teeth` teeth between latitudes 1 and 10 on a base from
    /// latitude 0 to 1, `2 * teeth` degrees wide (less than 180, so that the
    /// base is not taken the other way round): the vertical sides of the
    /// teeth all reach the same latitudes, the worst case of a tree by
    /// latitude.
    fn comb(teeth: usize) -> Vec<GeoPoint> {
        let width = 2.0 * teeth as f64;
        let mut ring = vec![
            GeoPoint::new(0.0, 0.0),
            GeoPoint::new(0.0, width),
            GeoPoint::new(1.0, width),
        ];
        for k in (0..teeth).rev() {
            let left = 2.0 * k as f64;
            ring.extend([
                GeoPoint::new(1.0, left + 1.0),
                GeoPoint::new(10.0, left + 1.0),
                GeoPoint::new(10.0, left),
                GeoPoint::new(1.0, left),
            ]);
        }
        ring
    }

    /// Issue #1762: through its edge trees, a polygon finds exactly what the
    /// linear scan finds, for points and for cells, on polygons of many
    /// vertices: concave with holes, a comb whose edges all reach the same
    /// latitudes, and one across the antimeridian.
    #[test]
    fn a_polygon_matches_the_linear_scan() {
        let mut state = 17_u64;
        let star_with_holes = GeoPolygon::new(
            star((20.0, 40.0), 1_000, (5.0, 10.0), &mut state),
            vec![
                star((20.0, 37.0), 200, (1.5, 1.5), &mut state),
                star((20.0, 43.0), 200, (1.0, 1.5), &mut state),
            ],
        )
        .unwrap();
        let across =
            GeoPolygon::new(star((-30.0, 178.0), 500, (4.0, 6.0), &mut state), vec![]).unwrap();
        let polygons = [
            ("square with a hole", square_with_a_hole()),
            ("across the antimeridian", across_the_antimeridian()),
            ("star with holes", star_with_holes),
            ("comb", GeoPolygon::new(comb(80), vec![]).unwrap()),
            ("many vertices across the antimeridian", across),
        ];
        let mut wrong = Vec::new();
        for (name, polygon) in &polygons {
            let linear = LinearPolygon::of(polygon);
            let (min, max) = (linear.min, linear.max);
            let (height, width) = (max[0] - min[0], max[1] - min[1]);

            // Random points around the polygon, and every vertex and the
            // middle of every edge, on the boundary.
            let mut points: Vec<(f64, f64)> = (0..20_000)
                .map(|_| {
                    let lat =
                        (min[0] - 1.0 + (height + 2.0) * uniform(&mut state)).clamp(-90.0, 90.0);
                    let lon = min[1] - 1.0 + (width + 2.0) * uniform(&mut state);
                    (lat, wrap_lon(lon))
                })
                .collect();
            for ring in &linear.rings {
                for edge in ring.windows(2) {
                    points.push((edge[0][0], wrap_lon(edge[0][1])));
                    points.push((
                        (edge[0][0] + edge[1][0]) / 2.0,
                        wrap_lon((edge[0][1] + edge[1][1]) / 2.0),
                    ));
                }
            }
            let mut inside = 0;
            for &(lat, lon) in &points {
                let expected = linear.contains_lat_lon(lat, lon);
                inside += usize::from(expected);
                if polygon.contains_lat_lon(lat, lon) != expected {
                    wrong.push(format!(
                        "{name}: ({lat}, {lon}) should be inside: {expected}"
                    ));
                }
            }
            if inside == 0 || inside == points.len() {
                wrong.push(format!(
                    "{name}: {inside} of {} points inside",
                    points.len()
                ));
            }

            // Random cells, large and small, within [-180, 180].
            let mut seen = [0_usize; 3];
            for i in 0..5_000 {
                let scale = if i % 2 == 0 { 0.3 } else { 0.01 };
                let lat = (min[0] - 1.0 + (height + 2.0) * uniform(&mut state)).clamp(-90.0, 90.0);
                let lon = wrap_lon(min[1] - 1.0 + (width + 2.0) * uniform(&mut state));
                let cell_min = [lat, lon];
                let cell_max = [
                    (lat + scale * height * uniform(&mut state)).min(90.0),
                    (lon + scale * width * uniform(&mut state)).min(180.0),
                ];
                let expected = linear.relate(&cell_min, &cell_max);
                seen[expected as usize] += 1;
                let found = polygon.relate(&cell_min, &cell_max);
                if found != expected {
                    wrong.push(format!(
                        "{name}: cell {cell_min:?}..{cell_max:?} is {found:?}, should be {expected:?}"
                    ));
                }
            }
            if seen.contains(&0) {
                wrong.push(format!("{name}: every relation should come up: {seen:?}"));
            }
        }
        assert!(
            wrong.is_empty(),
            "{} mismatches: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// A square from `lo` to `hi` in latitude and in longitude, as
    /// [`square_with_a_hole`]'s rings run, each side split into `parts`
    /// edges, so that a ring of it is searched through its tree.
    fn split_square(lo: f64, hi: f64, parts: usize) -> Vec<GeoPoint> {
        let corners = [(lo, lo), (lo, hi), (hi, hi), (hi, lo)];
        let mut ring = Vec::new();
        for i in 0..4 {
            let (a, b) = (corners[i], corners[(i + 1) % 4]);
            for k in 0..parts {
                let t = k as f64 / parts as f64;
                ring.push(GeoPoint::new(a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t));
            }
        }
        ring
    }

    /// Issue #1762: a point within the tolerance of an edge but beyond the
    /// edge's latitudes, or beyond its ring's bounding box, is on the edge,
    /// as for the linear scan: inside on the exterior, and outside on a
    /// hole, whose boundary belongs to the hole. That holds up to exactly
    /// the tolerance: a point on the line of a vertical edge, the tolerance
    /// above or below its end (computed as `on_segment` computes the
    /// bound), is at distance 0 from the line without rounding. The rings
    /// are [`square_with_a_hole`]'s with their sides split, so that they are
    /// searched through their trees.
    #[test]
    fn a_point_within_the_tolerance_beyond_an_edge_is_on_it() {
        let polygon = GeoPolygon::new(
            split_square(10.0, 30.0, 4),
            vec![split_square(15.0, 25.0, 4)],
        )
        .unwrap();
        assert!(
            polygon
                .planar
                .rings()
                .iter()
                .all(|ring| ring.edges.len() >= TREE_MIN_EDGES),
            "every ring should be searched through its tree"
        );
        let linear = LinearPolygon::of(&polygon);
        let half = ON_EDGE_DEGREES / 2.0;
        let mut wrong = Vec::new();
        for (lat, lon, expected, place) in [
            (
                30.0 + ON_EDGE_DEGREES,
                10.0,
                true,
                "the tolerance above the exterior's north-west corner",
            ),
            (
                10.0 - ON_EDGE_DEGREES,
                10.0,
                true,
                "the tolerance below the exterior's south-west corner",
            ),
            (
                25.0 + ON_EDGE_DEGREES,
                15.0,
                false,
                "the tolerance above the hole's north-west corner",
            ),
            (
                15.0 - ON_EDGE_DEGREES,
                15.0,
                false,
                "the tolerance below the hole's south-west corner",
            ),
            (30.0 + half, 20.0, true, "above the exterior's top edge"),
            (10.0 - half, 20.0, true, "below the exterior's bottom edge"),
            (20.0, 30.0 + half, true, "east of the exterior's east edge"),
            (20.0, 10.0 - half, true, "west of the exterior's west edge"),
            (25.0 + half, 20.0, false, "above the hole's top edge"),
            (15.0 - half, 20.0, false, "below the hole's bottom edge"),
            (20.0, 25.0 + half, false, "east of the hole's east edge"),
            (20.0, 15.0 - half, false, "west of the hole's west edge"),
        ] {
            let found = polygon.contains_lat_lon(lat, lon);
            let reference = linear.contains_lat_lon(lat, lon);
            if found != expected || reference != expected {
                wrong.push(format!(
                    "{place}: ({lat}, {lon}) is inside: {found}, for the linear scan: {reference}"
                ));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// The smallest `c` with `c - ON_EDGE_DEGREES >= target`: the lowest
    /// latitude (or longitude) of a cell whose box, widened by the
    /// tolerance, starts at `target` or just past it.
    fn widened_from(target: f64) -> f64 {
        let mut c = target + ON_EDGE_DEGREES;
        while c - ON_EDGE_DEGREES > target {
            c = c.next_down();
        }
        while c - ON_EDGE_DEGREES < target {
            c = c.next_up();
        }
        c
    }

    /// The largest `c` with `c + ON_EDGE_DEGREES <= target`: the highest
    /// latitude of a cell whose widened box ends at `target` or just before.
    fn widened_to(target: f64) -> f64 {
        let mut c = target - ON_EDGE_DEGREES;
        while c + ON_EDGE_DEGREES < target {
            c = c.next_up();
        }
        while c + ON_EDGE_DEGREES > target {
            c = c.next_down();
        }
        c
    }

    fn points(points: &[(f64, f64)]) -> Vec<GeoPoint> {
        points
            .iter()
            .map(|&(lat, lon)| GeoPoint::new(lat, lon))
            .collect()
    }

    /// Issue #1762: cells whose box, widened by the tolerance, lies one ulp
    /// beyond an end of an edge relate as the linear scan does. The
    /// clipping of `segment_meets_box` takes such an edge for meeting the
    /// box by rounding (the values were found by search to round so), so a
    /// tree must not skip it: above a peak, below a valley, above the apex
    /// of a hole (the box then outside the hole's bounding box), and east of
    /// a hole. Each ring with that edge has extra vertices on a straight
    /// side, so that it is searched through its tree.
    #[test]
    fn cells_one_ulp_beside_an_edge_relate_as_the_linear_scan() {
        let (low, apex, valley) = (-89.9551, 89.01, -0.148_000_000_000_000_02);
        let mut cases = Vec::new();

        // Above the first of two peaks; the second is higher, so that the
        // box is within the polygon's bounding box and the edges are tested.
        let polygon = GeoPolygon::new(
            points(&[
                (low, 0.0),
                (apex, 1.0),
                (0.0, 2.0),
                (89.5, 3.0),
                (low, 4.0),
                (low, 3.0),
                (low, 2.0),
                (low, 1.0),
            ]),
            vec![],
        )
        .unwrap();
        let lat = widened_from(apex.next_up());
        let edge = [[low, 0.0], [apex, 1.0]];
        cases.push((
            "above a peak",
            polygon,
            0,
            [lat, 0.5],
            [lat + 0.5, 1.5],
            edge,
        ));

        // Below the first of two valleys, by the edge falling into it; the
        // second is lower, as for the peak.
        let polygon = GeoPolygon::new(
            points(&[
                (apex, 0.0),
                (valley, 1.0),
                (50.0, 2.0),
                (valley - 1.0, 3.0),
                (apex, 4.0),
                (apex, 3.0),
                (apex, 2.0),
                (apex, 1.0),
            ]),
            vec![],
        )
        .unwrap();
        let lat = widened_to(valley.next_down());
        let edge = [[apex, 0.0], [valley, 1.0]];
        cases.push((
            "below a valley",
            polygon,
            0,
            [lat - 0.5, 0.5],
            [lat, 1.5],
            edge,
        ));

        // Above the apex of a hole in a polygon from pole to pole.
        let polygon = GeoPolygon::new(
            points(&[(-90.0, -10.0), (-90.0, 10.0), (90.0, 10.0), (90.0, -10.0)]),
            vec![points(&[
                (low, 0.0),
                (apex, 1.0),
                (low, 2.0),
                (low, 1.75),
                (low, 1.5),
                (low, 1.25),
                (low, 1.0),
                (low, 0.5),
            ])],
        )
        .unwrap();
        let lat = widened_from(apex.next_up());
        let edge = [[low, 0.0], [apex, 1.0]];
        cases.push((
            "above a hole",
            polygon,
            1,
            [lat, 0.5],
            [lat + 0.5, 1.5],
            edge,
        ));

        // East of a hole, past its eastern vertex as unwrapped (10.3 comes
        // out a little above 10.3).
        let polygon = GeoPolygon::new(
            points(&[
                (-10.0, -160.0),
                (-10.0, 0.0),
                (-10.0, 40.0),
                (10.0, 40.0),
                (10.0, 0.0),
                (10.0, -160.0),
            ]),
            vec![points(&[
                (0.0, -150.0),
                (1.0, 10.3),
                (2.0, -150.0),
                (1.75, -150.0),
                (1.5, -150.0),
                (1.25, -150.0),
                (1.0, -150.0),
                (0.5, -150.0),
            ])],
        )
        .unwrap();
        let east = unwrapped_rings(polygon.exterior(), polygon.holes()).unwrap()[1][1];
        let lon = widened_from(east[1].next_up());
        let edge = [[0.0, -150.0], east];
        cases.push((
            "east of a hole",
            polygon,
            1,
            [-1.0, lon],
            [3.0, lon + 1.0],
            edge,
        ));

        let mut wrong = Vec::new();
        for (name, polygon, ring, min, max, [a, b]) in &cases {
            let near = [
                min[0] - ON_EDGE_DEGREES,
                min[1] - ON_EDGE_DEGREES,
                max[0] + ON_EDGE_DEGREES,
                max[1] + ON_EDGE_DEGREES,
            ];
            // The premise: the ring is searched through its tree, the edge
            // is outside the widened box, and the clipping says it meets it.
            let searched = polygon.planar.rings()[*ring].edges.len() >= TREE_MIN_EDGES;
            let outside = a[0].max(b[0]) < near[0]
                || a[0].min(b[0]) > near[2]
                || a[1].max(b[1]) < near[1]
                || a[1].min(b[1]) > near[3];
            if !searched || !outside || !segment_meets_box(*a, *b, near) {
                wrong.push(format!(
                    "{name}: the premise does not hold (searched: {searched}, outside: {outside})"
                ));
                continue;
            }
            let expected = LinearPolygon::of(polygon).relate(min, max);
            let found = polygon.relate(min, max);
            if expected != CellRelation::Crosses || found != expected {
                wrong.push(format!(
                    "{name}: {found:?}, for the linear scan {expected:?}"
                ));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// A [`GeoPolygonVisitor`] that counts the cells it compares, the points
    /// it tests, and the edges its polygon's trees test for each.
    struct EdgeCounting<'a> {
        inner: GeoPolygonVisitor<'a>,
        cells: std::cell::Cell<usize>,
        cell_edges: std::cell::Cell<usize>,
        points: usize,
        point_edges: usize,
    }

    fn edges_tested() -> usize {
        crate::lexical::query::planar_polygon::edges_tested()
    }

    impl IntersectVisitor for EdgeCounting<'_> {
        fn compare(&self, cell: &AABB) -> CellRelation {
            let before = edges_tested();
            let relation = self.inner.compare(cell);
            self.cells.set(self.cells.get() + 1);
            self.cell_edges
                .set(self.cell_edges.get() + edges_tested() - before);
            relation
        }

        fn visit_inside(&mut self, doc_id: u64) {
            self.inner.visit_inside(doc_id);
        }

        fn visit(&mut self, doc_id: u64, point: &[f64]) {
            let before = edges_tested();
            self.inner.visit(doc_id, point);
            self.points += 1;
            self.point_edges += edges_tested() - before;
        }
    }

    /// Issue #1762: through a BKD, a polygon of 10,000 vertices tests a
    /// small part of its edges for each cell and each point, where the
    /// linear scan tested every edge, once or twice.
    #[test]
    fn the_edge_tree_visits_few_edges() {
        use crate::lexical::index::structures::bkd_tree::{BKDReader, BKDTree, BKDWriter};
        use crate::storage::Storage;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let n = 20_000_u64;
        let mut state = 23_u64;
        let flat: Vec<f64> = (0..n)
            .flat_map(|_| {
                [
                    -60.0 + 120.0 * uniform(&mut state),
                    -180.0 + 360.0 * uniform(&mut state),
                ]
            })
            .collect();
        let storage = std::sync::Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        {
            let output = storage.create_output("geo.bkd").unwrap();
            let mut writer = BKDWriter::new(output, 2).with_block_size(64);
            let doc_ids: Vec<u64> = (0..n).collect();
            writer.write(&flat, &doc_ids).unwrap();
            writer.finish().unwrap();
        }
        let tree = BKDReader::open(storage, "geo.bkd").unwrap();

        let vertices = 10_000;
        let polygon =
            GeoPolygon::new(star((0.0, 0.0), vertices, (40.0, 40.0), &mut state), vec![]).unwrap();
        let mut visitor = EdgeCounting {
            inner: GeoPolygonVisitor::new(&polygon),
            cells: std::cell::Cell::new(0),
            cell_edges: std::cell::Cell::new(0),
            points: 0,
            point_edges: 0,
        };
        tree.intersect(&mut visitor).unwrap();
        let (cells, cell_edges) = (visitor.cells.get(), visitor.cell_edges.get());
        let (points, point_edges) = (visitor.points, visitor.point_edges);
        assert!(cells > 0 && points > 0, "{cells} cells, {points} points");
        let per_cell = cell_edges as f64 / cells as f64;
        let per_point = point_edges as f64 / points as f64;
        eprintln!(
            "{cells} cells, {per_cell:.1} edges each; {points} points, {per_point:.1} edges each"
        );
        // A hundredth of the edges for a point (about 5 edges when this was
        // written). A cell near the root of the BKD spans many latitudes and
        // tests the edges across them when none meets it (about 4% of the
        // edges on average), so a tenth; the linear scan tested every edge,
        // and twice when none met the cell.
        assert!(
            per_point < vertices as f64 / 100.0 && per_cell < vertices as f64 / 10.0,
            "{cells} cells, {per_cell:.1} edges each; {points} points, {per_point:.1} edges each, \
             of {vertices}"
        );
    }

    fn polyline(vertices: &[(f64, f64)]) -> GeoPolyline {
        GeoPolyline::new(
            vertices
                .iter()
                .map(|&(lat, lon)| GeoPoint::new(lat, lon))
                .collect(),
        )
        .unwrap()
    }

    /// The point `distance` radians from `from` in the direction `bearing`
    /// (radians clockwise from north), on the unit sphere.
    fn destination(from: &GeoPoint, bearing: f64, distance: f64) -> GeoPoint {
        let (lat, lon) = (from.lat.to_radians(), from.lon.to_radians());
        let lat2 = (lat.sin() * distance.cos() + lat.cos() * distance.sin() * bearing.cos())
            .clamp(-1.0, 1.0)
            .asin();
        let lon2 = lon
            + (bearing.sin() * distance.sin() * lat.cos())
                .atan2(distance.cos() - lat.sin() * lat2.sin());
        let mut lon2 = lon2.to_degrees();
        while lon2 > 180.0 {
            lon2 -= 360.0;
        }
        while lon2 < -180.0 {
            lon2 += 360.0;
        }
        GeoPoint::new(lat2.to_degrees().clamp(-90.0, 90.0), lon2)
    }

    /// The point a fraction `t` of the way along the arc from `a` to `b`.
    fn along(a: &GeoPoint, b: &GeoPoint, t: f64) -> GeoPoint {
        let (va, vb) = (unit_vector(a), unit_vector(b));
        let angle = norm(cross(va, vb)).atan2(dot(va, vb));
        if angle < 1e-15 {
            return *a;
        }
        let (wa, wb) = (
            ((1.0 - t) * angle).sin() / angle.sin(),
            (t * angle).sin() / angle.sin(),
        );
        let v = [
            wa * va[0] + wb * vb[0],
            wa * va[1] + wb * vb[1],
            wa * va[2] + wb * vb[2],
        ];
        GeoPoint::new(
            v[2].atan2(v[0].hypot(v[1])).to_degrees(),
            v[1].atan2(v[0]).to_degrees(),
        )
    }

    /// Issue #1596: distances with an exact answer: over the inside of an
    /// equatorial edge, beside a meridian, past an end, to a single vertex,
    /// to an edge of length 0, and beside an edge 1 cm long.
    #[test]
    fn a_polyline_measures_exact_distances() {
        let radius = EARTH_RADIUS_M;
        let mut wrong = Vec::new();
        let mut check = |name: &str, found: f64, expected: f64, tolerance: f64| {
            if (found - expected).abs() > tolerance {
                wrong.push(format!("{name}: {found}, expected {expected}"));
            }
        };
        let equator = polyline(&[(0.0, 10.0), (0.0, 40.0)]);
        check(
            "over an equatorial edge",
            equator.distance_to(&GeoPoint::new(1.5, 25.0)),
            1.5_f64.to_radians() * radius,
            1e-6,
        );
        check(
            "past its end",
            equator.distance_to(&GeoPoint::new(0.0, 45.0)),
            GeoPoint::new(0.0, 40.0).distance_to(&GeoPoint::new(0.0, 45.0)),
            1e-6,
        );
        let meridian = polyline(&[(10.0, 20.0), (50.0, 20.0)]);
        check(
            "beside a meridian",
            meridian.distance_to(&GeoPoint::new(30.0, 21.0)),
            (30.0_f64.to_radians().cos() * 1.0_f64.to_radians().sin()).asin() * radius,
            1e-6,
        );
        let vertex = GeoPoint::new(35.5, 139.5);
        let point = GeoPoint::new(35.7, 139.9);
        check(
            "a single vertex, exactly",
            polyline(&[(35.5, 139.5)]).distance_to(&point),
            vertex.distance_to(&point),
            0.0,
        );
        check(
            "an edge of length 0 on the antimeridian",
            polyline(&[(0.0, 180.0), (0.0, -180.0)]).distance_to(&GeoPoint::new(0.0, 170.0)),
            10.0_f64.to_radians() * radius,
            1e-6,
        );
        // About 111 m north of the middle of an edge 9 mm long: as far as
        // from its ends, within a millimetre.
        let short = polyline(&[(35.0, 139.0), (35.0, 139.000_000_1)]);
        let beside = GeoPoint::new(35.001, 139.000_000_05);
        check(
            "beside an edge 9 mm long",
            short.distance_to(&beside),
            GeoPoint::new(35.0, 139.0).distance_to(&beside),
            1e-3,
        );
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1596: an edge's bounds hold the arc's highest latitude between
    /// its vertices, every longitude for an edge over or at a pole, and both
    /// sides of the antimeridian for an edge across it.
    #[test]
    fn an_edge_s_bounds_hold_its_arc() {
        let delta = 1_000.0 / EARTH_RADIUS_M;
        let bounds = |vertices: &[(f64, f64)]| polyline(vertices).edge_bounds(1_000.0)[0].clone();
        let mut wrong = Vec::new();

        let high = bounds(&[(10.0, 0.0), (10.0, 170.0)]);
        if high.max_lat < 63.69 || !high.contains(&GeoPoint::new(63.69, 85.0)) {
            wrong.push(format!("an arc rising to 63.7°N: {high:?}"));
        }
        let south = bounds(&[(-10.0, 0.0), (-10.0, 170.0)]);
        if south.min_lat > -63.69 || !south.contains(&GeoPoint::new(-63.69, 85.0)) {
            wrong.push(format!("an arc sinking to 63.7°S: {south:?}"));
        }
        for vertices in [
            [(70.0, 30.0), (70.0, -150.0)],
            [(-70.0, 30.0), (-70.0, -150.0)],
            [(90.0, 123.0), (70.0, -40.0)],
            [(-90.0, 0.0), (-89.9999, 10.0)],
        ] {
            let b = bounds(&vertices);
            if b.lon_ranges != [(-180.0, 180.0)] {
                wrong.push(format!("{vertices:?} over or at a pole: {b:?}"));
            }
        }
        let across = bounds(&[(-15.0, 179.5), (-15.0, -179.5)]);
        for lon in [179.6, 180.0, -180.0, -179.6] {
            if !across.contains(&GeoPoint::new(-15.0, lon)) {
                wrong.push(format!("across the antimeridian, at {lon}: {across:?}"));
            }
        }
        if across.contains(&GeoPoint::new(-15.0, 0.0)) {
            wrong.push(format!("across the antimeridian, holding 0: {across:?}"));
        }
        let equator = bounds(&[(0.0, 10.0), (0.0, 40.0)]);
        let half = delta.to_degrees();
        if equator.max_lat > half + 1e-6 || equator.min_lat < -half - 1e-6 {
            wrong.push(format!("an equatorial edge: {equator:?}"));
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1596: every point within the distance of an edge lies inside
    /// the edge's bounds, so no cell holding one is pruned, and is measured
    /// within the distance: points walked from a random point of the arc in
    /// a random direction, by the distance or less, over awkward edges and
    /// random ones.
    #[test]
    fn no_point_within_the_distance_is_outside_its_bounds() {
        let mut state = 21_u64;
        let mut edges: Vec<[(f64, f64); 2]> = vec![
            [(10.0, 0.0), (10.0, 170.0)],
            [(70.0, 30.0), (70.0, -150.0)],
            [(-70.0, 30.0), (-70.0, -150.0)],
            [(90.0, 123.0), (70.0, -40.0)],
            [(-90.0, 0.0), (-60.0, 77.0)],
            [(0.0, 10.0), (0.0, 40.0)],
            [(10.0, 20.0), (50.0, 20.0)],
            [(-15.0, 179.5), (-15.0, -179.5)],
            [(0.0, 180.0), (0.0, -180.0)],
            [(35.0, 139.0), (35.0, 139.000_000_1)],
            [(0.0, 0.0), (0.0, 179.99)],
            [(20.0, 60.0), (20.0, 60.0)],
        ];
        while edges.len() < 300 {
            let a = (
                -90.0 + 180.0 * uniform(&mut state),
                -180.0 + 360.0 * uniform(&mut state),
            );
            let b = (
                -90.0 + 180.0 * uniform(&mut state),
                -180.0 + 360.0 * uniform(&mut state),
            );
            let (va, vb) = (
                unit_vector(&GeoPoint::new(a.0, a.1)),
                unit_vector(&GeoPoint::new(b.0, b.1)),
            );
            if dot(va, vb) > -0.999 {
                edges.push([a, b]);
            }
        }
        let mut wrong = Vec::new();
        for (i, edge) in edges.iter().enumerate() {
            let line = polyline(edge);
            let (a, b) = (line.vertices[0], line.vertices[1]);
            for distance_m in [0.0, 50.0, 30_000.0, 800_000.0, 5_000_000.0] {
                let bounds = line.edge_bounds(distance_m);
                for _ in 0..40 {
                    let on_arc = along(&a, &b, uniform(&mut state));
                    let walk = if uniform(&mut state) < 0.2 {
                        distance_m
                    } else {
                        distance_m * uniform(&mut state)
                    };
                    let bearing = std::f64::consts::TAU * uniform(&mut state);
                    let point = destination(&on_arc, bearing, walk / EARTH_RADIUS_M);
                    let measured = line.distance_within(&point, &bounds);
                    match measured {
                        None => wrong.push(format!(
                            "edge {i} {edge:?} within {distance_m} m: {point:?}, {walk} m from \
                             {on_arc:?}, outside {:?}",
                            bounds[0]
                        )),
                        Some(d) if d > walk + 1e-3 => wrong.push(format!(
                            "edge {i} {edge:?}: {point:?} measured {d} m, walked {walk} m"
                        )),
                        Some(_) => {}
                    }
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "{} mistakes: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(20)]
        );
    }

    /// Issue #1596: through a real BKD, a polyline finds exactly the points
    /// within the distance, testing far fewer points one by one than there
    /// are.
    #[test]
    fn a_polyline_prunes_the_bkd() {
        use crate::lexical::index::structures::bkd_tree::{BKDReader, BKDTree, BKDWriter};
        use crate::storage::Storage;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let n = 20_000_u64;
        let mut state = 12_u64;
        let points: Vec<[f64; 2]> = (0..n)
            .map(|_| {
                [
                    -60.0 + 120.0 * uniform(&mut state),
                    -180.0 + 360.0 * uniform(&mut state),
                ]
            })
            .collect();
        let storage = std::sync::Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        {
            let output = storage.create_output("geo.bkd").unwrap();
            let mut writer = BKDWriter::new(output, 2).with_block_size(64);
            let flat: Vec<f64> = points.iter().flatten().copied().collect();
            let doc_ids: Vec<u64> = (0..n).collect();
            writer.write(&flat, &doc_ids).unwrap();
            writer.finish().unwrap();
        }
        let tree = BKDReader::open(storage, "geo.bkd").unwrap();

        let mut wrong = Vec::new();
        for (name, line, distance_m) in [
            (
                "zigzag",
                polyline(&[
                    (-20.0, -40.0),
                    (-10.0, -30.0),
                    (-15.0, -20.0),
                    (-5.0, -10.0),
                ]),
                100_000.0,
            ),
            (
                "across the antimeridian",
                polyline(&[(-30.0, 165.0), (-10.0, 179.0), (0.0, -170.0)]),
                100_000.0,
            ),
        ] {
            let bounds = line.edge_bounds(distance_m);
            let mut visitor = GeoPolylineVisitor::new(&line, &bounds, distance_m);
            tree.intersect(&mut visitor).unwrap();
            let visited = visitor.visited;
            let mut found: Vec<u64> = visitor.hits.iter().map(|(id, _, _)| *id).collect();
            found.sort_unstable();
            let expected: Vec<u64> = (0..n)
                .filter(|&id| {
                    let [lat, lon] = points[id as usize];
                    line.distance_to(&GeoPoint::new(lat, lon)) <= distance_m
                })
                .collect();
            if found != expected || expected.is_empty() {
                wrong.push(format!(
                    "{name}: found {} ids, expected {}",
                    found.len(),
                    expected.len()
                ));
            }
            if visited * 10 >= n as usize {
                wrong.push(format!(
                    "{name}: tested {visited} of {n} points one by one, for {} hits",
                    found.len()
                ));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// The scan the tree replaced (Issue #1783): the distance to every edge.
    fn full_scan_distance(line: &GeoPolyline, point: &GeoPoint) -> f64 {
        let p = unit_vector(point);
        line.edges
            .iter()
            .map(|edge| edge.distance_to(point, p))
            .fold(f64::INFINITY, f64::min)
    }

    /// What a point measured before the tree (Issue #1783): the distance
    /// over the edges whose bounds hold it, when within the distance.
    fn scan_within(
        line: &GeoPolyline,
        point: &GeoPoint,
        bounds: &[CapBounds],
        distance_m: f64,
    ) -> Option<f64> {
        line.distance_within(point, bounds)
            .filter(|distance| *distance <= distance_m)
    }

    /// Whether a cell met the polyline before the tree (Issue #1783): the
    /// bounds of an edge meet it.
    fn scan_meets_cell(bounds: &[CapBounds], min: &[f64], max: &[f64]) -> bool {
        bounds.iter().any(|bounds| bounds.meets(min, max))
    }

    /// `x` and `y` are the same distance, NaN included.
    fn same_distance(x: f64, y: f64) -> bool {
        x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())
    }

    /// `vertices` points of latitude and longitude along `place(t, i)`, `t`
    /// running from 0 to 1, the longitudes past ±180 wrapped.
    fn geo_path(vertices: usize, place: impl Fn(f64, usize) -> (f64, f64)) -> Vec<(f64, f64)> {
        (0..vertices)
            .map(|i| {
                let t = i as f64 / (vertices - 1).max(1) as f64;
                let (lat, mut lon) = place(t, i);
                while lon > 180.0 {
                    lon -= 360.0;
                }
                while lon < -180.0 {
                    lon += 360.0;
                }
                (lat, lon)
            })
            .collect()
    }

    /// The antipode of `point`.
    fn antipode(point: &GeoPoint) -> GeoPoint {
        let lon = if point.lon > 0.0 {
            point.lon - 180.0
        } else {
            point.lon + 180.0
        };
        GeoPoint::new(-point.lat, lon)
    }

    /// The polylines of the tests of Issue #1783: of many vertices (so that
    /// they use the tree), with awkward edges, and two of few vertices
    /// (scanned as before the tree).
    fn tree_test_lines(state: &mut u64) -> Vec<(&'static str, Vec<(f64, f64)>)> {
        let mut walk = Vec::new();
        let (mut lat, mut lon) = (35.0_f64, 135.0_f64);
        for _ in 0..1_500 {
            walk.push((lat, lon));
            lat = (lat + 0.05 * (2.0 * uniform(state) - 1.0)).clamp(-89.0, 89.0);
            lon += 0.05 * (2.0 * uniform(state) - 1.0);
        }
        let mut long_edges = vec![(0.0, 0.0)];
        while long_edges.len() < 40 {
            let last = long_edges[long_edges.len() - 1];
            let next = (
                -80.0 + 160.0 * uniform(state),
                -180.0 + 360.0 * uniform(state),
            );
            let (a, b) = (
                unit_vector(&GeoPoint::new(last.0, last.1)),
                unit_vector(&GeoPoint::new(next.0, next.1)),
            );
            if dot(a, b) > -0.999 {
                long_edges.push(next);
            }
        }
        vec![
            (
                "a zigzag",
                geo_path(1_000, |t, i| {
                    (if i % 2 == 0 { 33.0 } else { 42.0 }, 133.0 + 9.0 * t)
                }),
            ),
            (
                "an east-west route",
                geo_path(1_000, |t, _| {
                    (37.5 + 0.3 * (40.0 * t).sin(), 131.0 + 13.0 * t)
                }),
            ),
            ("a random walk", geo_path(walk.len(), |_, i| walk[i])),
            (
                "near the pole, across the antimeridian",
                geo_path(500, |t, _| (85.0 + 2.0 * (9.0 * t).sin(), 160.0 + 40.0 * t)),
            ),
            (
                "from one hemisphere to the other",
                geo_path(60, |_, i| {
                    (if i % 2 == 0 { 75.0 } else { -75.0 }, 47.0 * i as f64)
                }),
            ),
            ("long edges", long_edges),
            (
                "repeated vertices",
                [
                    (20.0, 60.0),
                    (20.0, 60.0),
                    (25.0, 70.0),
                    (25.0, 70.0),
                    (25.0, 70.0),
                    (30.0, 65.0),
                    (30.0, 65.0),
                    (20.0, 60.0),
                    (20.0, 60.0),
                    (21.0, 61.0),
                    (21.0, 61.0),
                    (22.0, 62.0),
                ]
                .repeat(4),
            ),
            (
                "four vertices",
                vec![(32.0, 131.0), (40.0, 134.0), (33.0, 138.0), (43.0, 141.0)],
            ),
            ("a single vertex", vec![(35.5, 139.5)]),
        ]
    }

    /// Nine points of the cell from `min` to `max`: its corners, the middles
    /// of its sides, and its middle.
    fn cell_samples(min: &[f64], max: &[f64]) -> Vec<GeoPoint> {
        let mut samples = Vec::new();
        for lat in [min[0], (min[0] + max[0]) / 2.0, max[0]] {
            for lon in [min[1], (min[1] + max[1]) / 2.0, max[1]] {
                samples.push(GeoPoint { lat, lon });
            }
        }
        samples
    }

    /// Issue #1783: through the tree of circles, a polyline measures what
    /// it measured before the tree: the same distance over every edge, and
    /// the same distance (or none) within the query's distance as the filter
    /// by the edges' bounds; a cell meets it only where the bounds met it,
    /// and a cell the circles rule out that the bounds kept holds no point
    /// within the distance. On 9 polylines, 600 points each, at, near or up
    /// to 5,000 km from a vertex or near its antipode, at distances from 0 to
    /// infinite, and cells of 0 to 60 degrees around them.
    #[test]
    fn a_geo_polyline_matches_the_full_scan() {
        let mut state = 31_u64;
        let lines = tree_test_lines(&mut state);
        let distances = [
            0.0,
            1.0,
            1_000.0,
            50_000.0,
            300_000.0,
            5_000_000.0,
            std::f64::consts::PI * EARTH_RADIUS_M,
            f64::INFINITY,
        ];
        let mut wrong = Vec::new();
        let mut ruled_out = 0;
        for (name, vertices) in &lines {
            let line = polyline(vertices);
            let all_bounds: Vec<Vec<CapBounds>> = distances
                .iter()
                .map(|&distance_m| line.edge_bounds(distance_m))
                .collect();
            for i in 0..600 {
                let vertex = line.vertices[(uniform(&mut state) * line.vertices.len() as f64)
                    as usize
                    % line.vertices.len()];
                let walk = [0.0, 1.0, 1_000.0, 50_000.0, 500_000.0, 5_000_000.0][i % 6];
                let mut point = destination(
                    &vertex,
                    std::f64::consts::TAU * uniform(&mut state),
                    walk * uniform(&mut state) / EARTH_RADIUS_M,
                );
                if i % 7 == 0 {
                    point = antipode(&point);
                }
                let full = full_scan_distance(&line, &point);
                let found = line.distance_to(&point);
                if !same_distance(found, full) {
                    wrong.push(format!(
                        "{name}: {point:?} at {found}, the full scan {full}"
                    ));
                }
                let k = (i / 6) % distances.len();
                let (distance_m, bounds) = (distances[k], &all_bounds[k]);
                let within = scan_within(&line, &point, bounds, distance_m);
                let found = line.nearest_within(&point, bounds, distance_m);
                if found.map(f64::to_bits) != within.map(f64::to_bits) {
                    wrong.push(format!(
                        "{name}: {point:?} within {distance_m} m: {found:?}, the scan {within:?}"
                    ));
                }
                // A cell around the point, which it holds.
                let size = [0.0, 1e-4, 0.1, 5.0, 60.0][(i / 48) % 5];
                let min = [
                    point.lat - size * uniform(&mut state),
                    point.lon - size * uniform(&mut state),
                ];
                let max = [min[0] + size, min[1] + size];
                let expected = scan_meets_cell(bounds, &min, &max);
                let found = line.meets_cell(&min, &max, bounds, distance_m);
                if found && !expected {
                    wrong.push(format!(
                        "{name}: the cell {min:?} to {max:?} within {distance_m} m meets, the \
                         bounds do not"
                    ));
                }
                if within.is_some() && !found {
                    wrong.push(format!(
                        "{name}: the cell {min:?} to {max:?} within {distance_m} m is ruled \
                         out, but it holds {point:?} at {within:?} m"
                    ));
                }
                if expected && !found {
                    ruled_out += 1;
                    for sample in cell_samples(&min, &max) {
                        if let Some(d) = scan_within(&line, &sample, bounds, distance_m) {
                            wrong.push(format!(
                                "{name}: the cell {min:?} to {max:?} within {distance_m} m is \
                                 ruled out, but {sample:?} is {d} m away"
                            ));
                        }
                    }
                }
            }
        }
        // The premise: the circles rule out cells the bounds kept.
        if ruled_out == 0 {
            wrong.push("no cell was ruled out that the bounds kept".to_string());
        }
        assert!(
            wrong.is_empty(),
            "{} mistakes: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// Issue #1783: the cap of a cell holds the cell when it spans at most
    /// 180 degrees of longitude, reaching a pole or not, by no more than the
    /// rounding; and a cell wider than that, reaching outside the latitudes
    /// or longitudes, inverted, or with a bound that is not finite has no
    /// cap. Sampled along every side, along the parallels and meridians
    /// through it, and at random inside.
    #[test]
    fn a_cell_s_cap_holds_the_cell() {
        let mut state = 37_u64;
        let mut wrong = Vec::new();
        for i in 0..5_000 {
            let lat0 = -90.0 + 180.0 * uniform(&mut state);
            let lat1 = match i % 5 {
                0 => 90.0,
                1 => lat0,
                _ => lat0 + (90.0 - lat0) * uniform(&mut state),
            };
            let lon0 = -180.0 + 360.0 * uniform(&mut state);
            let widest = (180.0 - lon0).min(180.0);
            let span = if i % 7 == 0 {
                widest
            } else {
                widest * uniform(&mut state)
            };
            let (min, max) = ([lat0, lon0], [lat1, lon0 + span]);
            let Some(cap) = SphereCap::of_cell(&min, &max) else {
                wrong.push(format!("the cell {min:?} to {max:?} has no cap"));
                continue;
            };
            let mut points = Vec::new();
            for k in 0..=40 {
                let s = f64::from(k) / 40.0;
                let (lat, lon) = (lat0 + (lat1 - lat0) * s, lon0 + span * s);
                points.extend([(lat0, lon), (lat1, lon), (lat, lon0), (lat, max[1])]);
                if lat0 <= 0.0 && 0.0 <= lat1 {
                    points.push((0.0, lon));
                }
                points.push((
                    lat0 + (lat1 - lat0) * uniform(&mut state),
                    lon0 + span * uniform(&mut state),
                ));
            }
            for (lat, lon) in points {
                let excess = angle(cap.center, unit_vector(&GeoPoint { lat, lon })) - cap.radius;
                if excess > 1e-12 {
                    wrong.push(format!(
                        "the cell {min:?} to {max:?}: ({lat}, {lon}) is {excess} radians beyond \
                         its cap"
                    ));
                }
            }
        }
        for (name, min, max) in [
            ("wider than 180 degrees", [0.0, -100.0], [10.0, 80.5]),
            ("past the north pole", [80.0, 0.0], [90.5, 10.0]),
            ("past the south pole", [-90.5, 0.0], [-80.0, 10.0]),
            ("past 180 degrees east", [0.0, 170.0], [10.0, 180.5]),
            ("past 180 degrees west", [0.0, -180.5], [10.0, -170.0]),
            ("inverted", [10.0, 0.0], [0.0, 10.0]),
            ("an infinite bound", [0.0, f64::NEG_INFINITY], [10.0, 10.0]),
            ("a NaN bound", [f64::NAN, 0.0], [10.0, 10.0]),
        ] {
            if let Some(cap) = SphereCap::of_cell(&min, &max) {
                wrong.push(format!("{name}: {min:?} to {max:?} has the cap {cap:?}"));
            }
        }
        if SphereCap::of_cell(&[-10.0, -90.0], &[10.0, 90.0]).is_none() {
            wrong.push("a cell of exactly 180 degrees of longitude has no cap".to_string());
        }
        assert!(
            wrong.is_empty(),
            "{} mistakes: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// A random unit vector.
    fn random_unit(state: &mut u64) -> Vec3 {
        let z = 2.0 * uniform(state) - 1.0;
        let phi = std::f64::consts::TAU * uniform(state);
        let r = (1.0 - z * z).max(0.0).sqrt();
        [r * phi.cos(), r * phi.sin(), z]
    }

    /// Issue #1783: a parent's cap holds both of its children's caps, and
    /// is no larger than the smallest cap holding them (but for the
    /// rounding): caps at random, one inside the other, with the same
    /// center, with nearly opposite centers, and whose union is the whole
    /// sphere.
    #[test]
    fn a_parent_cap_holds_its_children() {
        let mut state = 41_u64;
        let mut wrong = Vec::new();
        for i in 0..20_000 {
            let c1 = random_unit(&mut state);
            let r1 = [0.0, 1e-9, 0.01, 0.5, 1.5, 3.0][i % 6] * uniform(&mut state);
            let c2 = match i % 5 {
                0 => c1,
                1 => {
                    // Nearly opposite.
                    let near = random_unit(&mut state);
                    let v = [
                        -c1[0] + 1e-7 * near[0],
                        -c1[1] + 1e-7 * near[1],
                        -c1[2] + 1e-7 * near[2],
                    ];
                    let n = norm(v);
                    [v[0] / n, v[1] / n, v[2] / n]
                }
                2 => {
                    // Nearby.
                    let near = random_unit(&mut state);
                    let v = [
                        c1[0] + 0.01 * near[0],
                        c1[1] + 0.01 * near[1],
                        c1[2] + 0.01 * near[2],
                    ];
                    let n = norm(v);
                    [v[0] / n, v[1] / n, v[2] / n]
                }
                _ => random_unit(&mut state),
            };
            let r2 = [0.0, 1e-9, 0.01, 0.5, 1.5, 3.0][(i / 6) % 6] * uniform(&mut state);
            let (a, b) = (
                SphereCap {
                    center: c1,
                    radius: r1,
                },
                SphereCap {
                    center: c2,
                    radius: r2,
                },
            );
            let parent = a.union(&b);
            for child in [&a, &b] {
                let reach = angle(parent.center, child.center) + child.radius;
                if parent.radius < std::f64::consts::PI && reach > parent.radius + 1e-12 {
                    wrong.push(format!(
                        "{a:?} and {b:?}: the parent {parent:?} misses {child:?} by {}",
                        reach - parent.radius
                    ));
                }
            }
            let d = angle(c1, c2);
            let smallest = if d + r2 <= r1 {
                r1
            } else if d + r1 <= r2 {
                r2
            } else {
                ((d + r1 + r2) / 2.0).min(std::f64::consts::PI)
            };
            // Nearly opposite centers (1e-7 from opposite here) set the
            // direction between them, and so the parent's center, to about
            // 1e-9 radians; a larger cap only prunes less.
            if parent.radius > smallest + 1e-6 {
                wrong.push(format!(
                    "{a:?} and {b:?}: the parent {parent:?} is larger than {smallest}"
                ));
            }
        }
        assert!(
            wrong.is_empty(),
            "{} mistakes: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// Issue #1783: the lower bound of a node never exceeds what
    /// `PolylineEdge::distance_to` measures to an edge under it: random
    /// edges (of length 0, short, long, over a pole), points on and beside
    /// them, at random, and at or near the antipodes of their ends, where
    /// the haversine of `GeoPoint::distance_to` rounds up to about 0.23 m
    /// short; for each edge's cap, and for parents of 8 edges.
    #[test]
    fn the_lower_bound_never_exceeds_an_edge_distance() {
        let mut state = 43_u64;
        let mut wrong = Vec::new();
        let mut short_ends = 0;
        let mut edges: Vec<PolylineEdge> = Vec::new();
        while edges.len() < 4_000 {
            let a = GeoPoint::new(
                -90.0 + 180.0 * uniform(&mut state),
                -180.0 + 360.0 * uniform(&mut state),
            );
            let length = [0.0, 1e-6, 1e-3, 0.1, 1.0, 3.0][edges.len() % 6] * uniform(&mut state);
            let b = destination(&a, std::f64::consts::TAU * uniform(&mut state), length);
            if let Ok(edge) = PolylineEdge::new(0, a, b) {
                edges.push(edge);
            }
        }
        let caps: Vec<SphereCap> = edges.iter().map(SphereCap::of_edge).collect();
        for (i, (edge, cap)) in edges.iter().zip(&caps).enumerate() {
            // The parent of this edge and the 7 after it.
            let group = (i / 8) * 8;
            let parent = caps[group..(group + 8).min(caps.len())]
                .iter()
                .skip(1)
                .fold(caps[group].clone(), |parent, cap| parent.union(cap));
            for k in 0..20 {
                let on_arc = along(&edge.start, &edge.end, uniform(&mut state));
                let point = match k % 5 {
                    0 => on_arc,
                    1 => destination(
                        &on_arc,
                        std::f64::consts::TAU * uniform(&mut state),
                        0.01 * uniform(&mut state),
                    ),
                    2 => GeoPoint::new(
                        -90.0 + 180.0 * uniform(&mut state),
                        -180.0 + 360.0 * uniform(&mut state),
                    ),
                    3 => antipode(&edge.start),
                    _ => {
                        let away = antipode(&edge.end);
                        let lat = if uniform(&mut state) < 0.5 {
                            away.lat.next_up()
                        } else {
                            away.lat.next_down()
                        };
                        GeoPoint::new(lat.clamp(-90.0, 90.0), away.lon)
                    }
                };
                let p = unit_vector(&point);
                let distance = edge.distance_to(&point, p);
                for (which, node) in [("its cap", cap), ("its parent", &parent)] {
                    let bound = node.lower_bound_m(p);
                    if bound > distance {
                        wrong.push(format!(
                            "{:?} to {:?}, {point:?}: the bound of {which} {bound} > {distance}",
                            edge.start, edge.end
                        ));
                    }
                }
                let accurate = angle(p, unit_vector(&edge.start)) * EARTH_RADIUS_M;
                if accurate - edge.start.distance_to(&point) > 0.01 {
                    short_ends += 1;
                }
            }
        }
        // The premise: the haversine does come out short.
        if short_ends < 100 {
            wrong.push(format!(
                "only {short_ends} distances to an end came out more than 1 cm short"
            ));
        }
        assert!(
            wrong.is_empty(),
            "{} mistakes: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// Issue #1783: a cell of size 0 at a point exactly at the query's
    /// distance, as `GeoPoint::distance_to` measures it, is not ruled out:
    /// the slack covers the rounding of the chord against the haversine.
    /// Near the polyline the two agree to rounding, so without the slack the
    /// chord can come out past the distance: points 1 mm to 30 cm from a
    /// vertex repeated 40 times (so that the polyline uses the tree, and its
    /// caps are points). And near the antipode of a polyline of 40 vertices
    /// within about 5 mm of each other, where the haversine comes out up to
    /// about 0.23 m short, at and a few ulps off it.
    #[test]
    fn a_cell_at_the_rounding_of_its_distance_is_kept() {
        let mut state = 59_u64;
        let mut wrong = Vec::new();
        let (mut chord_past, mut rounded) = (0, 0);
        for _ in 0..2_000 {
            let a = GeoPoint::new(
                -80.0 + 160.0 * uniform(&mut state),
                -179.0 + 358.0 * uniform(&mut state),
            );
            let repeated = polyline(&vec![(a.lat, a.lon); 40]);
            for _ in 0..5 {
                let walk = 1e-3 + 0.3 * uniform(&mut state);
                let point = destination(
                    &a,
                    std::f64::consts::TAU * uniform(&mut state),
                    walk / EARTH_RADIUS_M,
                );
                let distance_m = full_scan_distance(&repeated, &point);
                if chord(unit_vector(&point), unit_vector(&a)) * EARTH_RADIUS_M > distance_m {
                    chord_past += 1;
                }
                let bounds = repeated.edge_bounds(distance_m);
                let cell = [point.lat, point.lon];
                if scan_within(&repeated, &point, &bounds, distance_m).is_some()
                    && !repeated.meets_cell(&cell, &cell, &bounds, distance_m)
                {
                    wrong.push(format!(
                        "{a:?} repeated: the cell at {point:?} within {distance_m} m is ruled out"
                    ));
                }
            }
            let vertices: Vec<(f64, f64)> = (0..40)
                .map(|k| (a.lat, a.lon + 1e-9 * f64::from(k)))
                .collect();
            let line = polyline(&vertices);
            let away = antipode(&a);
            for nudge in 0..3 {
                let mut lat = away.lat;
                for _ in 0..nudge {
                    lat = lat.next_up();
                }
                let point = GeoPoint::new(lat.clamp(-90.0, 90.0), away.lon);
                let distance_m = full_scan_distance(&line, &point);
                let accurate = angle(unit_vector(&point), unit_vector(&a)) * EARTH_RADIUS_M;
                if accurate - distance_m > 0.05 {
                    rounded += 1;
                }
                let bounds = line.edge_bounds(distance_m);
                let cell = [point.lat, point.lon];
                if scan_within(&line, &point, &bounds, distance_m).is_some()
                    && !line.meets_cell(&cell, &cell, &bounds, distance_m)
                {
                    wrong.push(format!(
                        "{a:?}: the cell at {point:?} within {distance_m} m is ruled out, \
                         {accurate} m accurately"
                    ));
                }
            }
        }
        // The premises: the chord does come out past the haversine near the
        // polyline, and the haversine does come out short near its antipode.
        if chord_past < 50 {
            wrong.push(format!(
                "only {chord_past} chords came out past the distance"
            ));
        }
        if rounded < 50 {
            wrong.push(format!(
                "only {rounded} points came out more than 5 cm short"
            ));
        }
        assert!(
            wrong.is_empty(),
            "{} mistakes: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// Issue #1783: points no `Geo` field checks (`GeoPoint`'s fields are
    /// public): beyond the latitudes or the longitudes, so far beyond that
    /// their haversine disagrees with their unit vector, infinite, or NaN,
    /// measure as before the tree, without a panic: the same distance over
    /// every edge, and within a distance none where the bounds held none.
    #[test]
    fn unchecked_points_measure_as_before_the_tree() {
        let mut state = 47_u64;
        let lines = tree_test_lines(&mut state);
        let points = [
            GeoPoint {
                lat: 100.0,
                lon: 20.0,
            },
            GeoPoint {
                lat: -95.0,
                lon: 140.0,
            },
            GeoPoint {
                lat: 35.0,
                lon: 200.0,
            },
            GeoPoint {
                lat: 35.0,
                lon: -190.0,
            },
            GeoPoint {
                lat: f64::INFINITY,
                lon: 0.0,
            },
            GeoPoint {
                lat: 0.0,
                lon: f64::NEG_INFINITY,
            },
            GeoPoint {
                lat: f64::NAN,
                lon: 0.0,
            },
            GeoPoint::new(90.0, 0.0),
            GeoPoint::new(-90.0, 0.0),
            GeoPoint {
                lat: 37.5,
                lon: 1e16,
            },
            GeoPoint {
                lat: 1e16,
                lon: 135.0,
            },
            GeoPoint {
                lat: 37.5,
                lon: -1e12,
            },
        ];
        let mut wrong = Vec::new();
        // The review's counterexample: so far out, the haversine of a point
        // disagrees with its unit vector by more than the slack, and the
        // tree would rule out the edge the haversine puts nearest.
        let route = polyline(&geo_path(100, |t, _| {
            (37.5 + 0.3 * (40.0 * t).sin(), 131.0 + 13.0 * t)
        }));
        let far = GeoPoint {
            lat: 37.5,
            lon: 1.0000000000004176e16,
        };
        let p = unit_vector(&far);
        let disagreement = route
            .vertices
            .iter()
            .map(|v| (angle(p, unit_vector(v)) * EARTH_RADIUS_M - v.distance_to(&far)).abs())
            .fold(0.0, f64::max);
        if disagreement <= POLYLINE_SLACK_M {
            wrong.push(format!(
                "the haversine of {far:?} disagrees with its unit vector by only {disagreement} m"
            ));
        }
        let (full, found) = (full_scan_distance(&route, &far), route.distance_to(&far));
        if !same_distance(found, full) {
            wrong.push(format!("the route, {far:?}: {found}, the full scan {full}"));
        }
        for (name, vertices) in &lines {
            let line = polyline(vertices);
            for distance_m in [
                0.0,
                50_000.0,
                std::f64::consts::PI * EARTH_RADIUS_M,
                f64::INFINITY,
            ] {
                let bounds = line.edge_bounds(distance_m);
                for point in &points {
                    let full = full_scan_distance(&line, point);
                    match std::panic::catch_unwind(|| line.distance_to(point)) {
                        Ok(found) if same_distance(found, full) => {}
                        other => wrong.push(format!(
                            "{name}, {point:?}: {other:?}, the full scan {full}"
                        )),
                    }
                    let expected = scan_within(&line, point, &bounds, distance_m);
                    match std::panic::catch_unwind(|| {
                        line.nearest_within(point, &bounds, distance_m)
                    }) {
                        Ok(found) if found.map(f64::to_bits) == expected.map(f64::to_bits) => {}
                        other => wrong.push(format!(
                            "{name}, {point:?} within {distance_m} m: {other:?}, the scan \
                             {expected:?}"
                        )),
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// A [`GeoPolylineVisitor`] that counts the cells it compares, the
    /// points it tests, and the edges its polyline's tree tests for each.
    struct PolylineEdgeCounting<'a> {
        inner: GeoPolylineVisitor<'a>,
        cells: std::cell::Cell<usize>,
        cell_edges: std::cell::Cell<usize>,
        points: usize,
        point_edges: usize,
    }

    impl IntersectVisitor for PolylineEdgeCounting<'_> {
        fn compare(&self, cell: &AABB) -> CellRelation {
            let before = crate::lexical::query::polyline_tree::edges_tested();
            let relation = self.inner.compare(cell);
            self.cells.set(self.cells.get() + 1);
            self.cell_edges.set(
                self.cell_edges.get() + crate::lexical::query::polyline_tree::edges_tested()
                    - before,
            );
            relation
        }

        fn visit_inside(&mut self, doc_id: u64) {
            self.inner.visit_inside(doc_id);
        }

        fn visit(&mut self, doc_id: u64, point: &[f64]) {
            let before = crate::lexical::query::polyline_tree::edges_tested();
            self.inner.visit(doc_id, point);
            self.points += 1;
            self.point_edges += crate::lexical::query::polyline_tree::edges_tested() - before;
        }
    }

    /// Issue #1783: through a BKD, an east-west route of 10,000 vertices
    /// finds the points the full scan puts within the distance, testing a
    /// small part of its edges for each cell and each point, where the
    /// bounds of every edge were checked for each.
    #[test]
    fn the_geo_tree_tests_few_edges() {
        use crate::lexical::index::structures::bkd_tree::{BKDReader, BKDTree, BKDWriter};
        use crate::storage::Storage;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let n = 20_000_u64;
        let mut state = 53_u64;
        let points: Vec<[f64; 2]> = (0..n)
            .map(|_| {
                [
                    30.0 + 15.0 * uniform(&mut state),
                    130.0 + 15.0 * uniform(&mut state),
                ]
            })
            .collect();
        let storage = std::sync::Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        {
            let output = storage.create_output("geo.bkd").unwrap();
            let mut writer = BKDWriter::new(output, 2).with_block_size(64);
            let flat: Vec<f64> = points.iter().flatten().copied().collect();
            let doc_ids: Vec<u64> = (0..n).collect();
            writer.write(&flat, &doc_ids).unwrap();
            writer.finish().unwrap();
        }
        let tree = BKDReader::open(storage, "geo.bkd").unwrap();

        let edges = 9_999;
        let line = polyline(&geo_path(edges + 1, |t, _| {
            (37.5 + 0.3 * (40.0 * t).sin(), 131.0 + 13.0 * t)
        }));
        let distance_m = 50_000.0;
        let bounds = line.edge_bounds(distance_m);
        let mut visitor = PolylineEdgeCounting {
            inner: GeoPolylineVisitor::new(&line, &bounds, distance_m),
            cells: std::cell::Cell::new(0),
            cell_edges: std::cell::Cell::new(0),
            points: 0,
            point_edges: 0,
        };
        tree.intersect(&mut visitor).unwrap();
        let (cells, cell_edges) = (visitor.cells.get(), visitor.cell_edges.get());
        let (tested, point_edges) = (visitor.points, visitor.point_edges);
        let mut found: Vec<u64> = visitor.inner.hits.iter().map(|(id, _, _)| *id).collect();
        found.sort_unstable();
        let expected: Vec<u64> = (0..n)
            .filter(|&id| {
                let [lat, lon] = points[id as usize];
                scan_within(&line, &GeoPoint::new(lat, lon), &bounds, distance_m).is_some()
            })
            .collect();
        assert!(
            found == expected && !expected.is_empty(),
            "found {} ids, the scan {}",
            found.len(),
            expected.len()
        );
        assert!(
            cells > 0 && tested > 0 && cell_edges > 0 && point_edges > 0,
            "{cells} cells, {cell_edges} edges; {tested} points, {point_edges} edges"
        );
        let per_cell = cell_edges as f64 / cells as f64;
        let per_point = point_edges as f64 / tested as f64;
        eprintln!(
            "{cells} cells, {per_cell:.1} edges each; {tested} points, {per_point:.1} edges each"
        );
        // A hundredth of the edges for a point (about 36 edges when this was
        // written). A cell's cap reaches past its corners, so the edges of
        // the caps near a large cell are tested when none meets it (about
        // 1% of the edges on average), so a twentieth; the scan checked the
        // bounds of every edge for a point, and of every edge up to the
        // first that met a cell.
        assert!(
            per_point < edges as f64 / 100.0 && per_cell < edges as f64 / 20.0,
            "{cells} cells, {per_cell:.1} edges each; {tested} points, {per_point:.1} edges each, \
             of {edges}"
        );
    }

    /// Issue #1802: a `GeoScorer`'s `max_score` is its largest score times
    /// its boost, after `set_boost` too; of a document given twice, the
    /// last score counts, as in `score`; and without matches it is 0.
    #[test]
    fn a_geo_scorer_keeps_its_largest_score() {
        let at = |doc_id: u64, relevance_score: f32| GeoMatch {
            doc_id,
            point: GeoPoint::try_new(0.0, 0.0).unwrap(),
            distance_m: 0.0,
            relevance_score,
        };
        let mut scorer = GeoScorer::new(vec![at(1, 0.9), at(1, 0.2), at(2, 0.5), at(3, 0.3)], 2.0);
        assert_eq!(scorer.score(1, 1.0, None).unwrap(), 0.2 * 2.0);
        assert_eq!(scorer.max_score(), 0.5 * 2.0);
        scorer.set_boost(3.0);
        assert_eq!(scorer.max_score(), 0.5 * 3.0);
        assert_eq!(GeoScorer::new(Vec::new(), 2.0).max_score(), 0.0);
    }

    /// A `LexicalStore` of one segment of `n` points in latitudes 37 to 38
    /// and longitudes 137 to 138, in its `Geo` field `location`, for the
    /// tests of Issue #1802.
    fn many_hits_store(n: u64) -> crate::lexical::LexicalStore {
        use crate::data::{DataValue, Document};
        use crate::lexical::core::field::{FieldOption, GeoOption};
        use crate::lexical::{LexicalIndexConfig, LexicalStore};
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage: std::sync::Arc<dyn crate::storage::Storage> =
            std::sync::Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = LexicalIndexConfig::builder()
            .add_field("location", FieldOption::Geo(GeoOption::default()))
            .build();
        let store = LexicalStore::new(storage, config).unwrap();
        let mut state = 89_u64;
        for id in 0..n {
            let point = GeoPoint::new(37.0 + uniform(&mut state), 137.0 + uniform(&mut state));
            let doc = Document::builder()
                .add_field("location", DataValue::Geo(point))
                .build();
            store.upsert_document(id, doc).unwrap();
        }
        store.commit().unwrap();
        store
    }

    /// Count `query` over `store`, then search its top 10, and push to
    /// `wrong` when the count folded any score in [`ScoresByDoc::new`] (a
    /// count scores nothing, Issue #1856), or the search folded more than
    /// `limit` (by default the count) or none (no geo scorer was built on
    /// this thread), or the count is under 500, or the search found fewer
    /// than 10. Returns the count.
    fn check_scores_folded(
        name: &str,
        store: &crate::lexical::LexicalStore,
        query: &dyn Query,
        limit: Option<u64>,
        wrong: &mut Vec<String>,
    ) -> u64 {
        use crate::lexical::LexicalSearchRequest;

        let before = scores_folded();
        let hits = store
            .count(LexicalSearchRequest::new(query.clone_box()))
            .unwrap();
        let counted = (scores_folded() - before) as u64;
        let limit = limit.unwrap_or(hits);
        if hits < 500 {
            wrong.push(format!("{name}: only {hits} hits"));
        }
        if counted != 0 {
            wrong.push(format!(
                "{name}: a count of {hits} hits folded {counted} scores, where it scores none"
            ));
        }
        let before = scores_folded();
        let results = store
            .search(LexicalSearchRequest::new(query.clone_box()).limit(10))
            .unwrap();
        let searched = (scores_folded() - before) as u64;
        if searched == 0 || searched > limit {
            wrong.push(format!(
                "{name}: a search of the top 10 of {hits} hits folded {searched} scores, of at \
                 most {limit}"
            ));
        }
        if results.hits.len() != 10 {
            wrong.push(format!("{name}: the search found {}", results.hits.len()));
        }
        hits
    }

    /// Issue #1802: through one segment of 3,000 points, a top-10 search of
    /// each query scored by `GeoScorer`, and of a `BooleanQuery` of two of
    /// them as Must clauses, folds each match's score once, as its scorer is
    /// built, where `max_score` folded every match at each document: about
    /// 1.125 times the square of the hits. A count of them folds none, as it
    /// scores nothing (Issue #1856).
    #[test]
    fn a_search_folds_each_geo_score_once() {
        let store = many_hits_store(3_000);
        let mut wrong = Vec::new();
        let distance = GeoDistanceQuery::within_radius("location", 37.5, 137.5, 50_000.0).unwrap();
        let bbox =
            GeoBoundingBoxQuery::within_bounding_box("location", 37.2, 137.2, 37.8, 137.8).unwrap();
        let route = GeoPolylineQuery::within_distance(
            "location",
            &[(37.1, 137.1), (37.5, 137.9), (37.9, 137.2)],
            20_000.0,
        )
        .unwrap();
        let near = check_scores_folded("GeoDistanceQuery", &store, &distance, None, &mut wrong);
        let inside = check_scores_folded("GeoBoundingBoxQuery", &store, &bbox, None, &mut wrong);
        check_scores_folded("GeoPolylineQuery", &store, &route, None, &mut wrong);
        let mut both = crate::lexical::query::BooleanQuery::new();
        both.add_must(distance.clone_box());
        both.add_must(bbox.clone_box());
        check_scores_folded(
            "a BooleanQuery of both",
            &store,
            &both,
            Some(near + inside),
            &mut wrong,
        );
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// The edges of the tests of the bands (Issue #1793), in groups of 8,
    /// `count` groups, in fours: two groups of random edges (of length 0,
    /// short, long, over a pole), then two of 16 nearly parallel legs, up
    /// and down in turn, 8 in each, of a random place, direction and length
    /// (up to 2.5 radians, about 143 degrees), 1e-7 to 1e-4 radians (about
    /// 0.6 to 640 m) apart, every third pair across the antimeridian. So
    /// that the parents of [`band_test_volumes`] join two random leaves, or
    /// two leaves of the same legs.
    fn band_test_groups(state: &mut u64, count: usize) -> Vec<Vec<PolylineEdge>> {
        let mut groups: Vec<Vec<PolylineEdge>> = Vec::new();
        while groups.len() < count {
            if groups.len() % 4 < 2 {
                let mut edges = Vec::new();
                while edges.len() < 8 {
                    let a = GeoPoint::new(
                        -90.0 + 180.0 * uniform(state),
                        -180.0 + 360.0 * uniform(state),
                    );
                    let length = [0.0, 1e-6, 1e-3, 0.1, 1.0, 3.0][edges.len() % 6] * uniform(state);
                    let b = destination(&a, std::f64::consts::TAU * uniform(state), length);
                    if let Ok(edge) = PolylineEdge::new(0, a, b) {
                        edges.push(edge);
                    }
                }
                groups.push(edges);
            } else {
                let pair = groups.len() / 4;
                let lon = if pair.is_multiple_of(3) {
                    179.99 + 0.01 * uniform(state)
                } else {
                    -180.0 + 360.0 * uniform(state)
                };
                let a = GeoPoint::new(-90.0 + 180.0 * uniform(state), lon);
                let bearing = std::f64::consts::TAU * uniform(state);
                let length = [1e-3, 0.05, 0.3, 1.0, 2.5][pair % 5];
                let width = [1e-7, 1e-6, 1e-5, 1e-4][(pair / 5) % 4];
                let mut edges = Vec::new();
                for k in 0..16 {
                    let start =
                        destination(&a, bearing + std::f64::consts::FRAC_PI_2, k as f64 * width);
                    let end = destination(&start, bearing, length);
                    let (from, to) = if k % 2 == 0 {
                        (start, end)
                    } else {
                        (end, start)
                    };
                    edges.push(PolylineEdge::new(0, from, to).unwrap());
                }
                let second = edges.split_off(8);
                groups.push(edges);
                groups.push(second);
            }
        }
        groups.truncate(count);
        groups
    }

    /// The volumes of the tests of the bands: for each group of
    /// [`band_test_groups`], its leaf, and the parent of its pair of leaves.
    fn band_test_volumes(
        groups: &[Vec<PolylineEdge>],
    ) -> (Vec<PolylineVolume>, Vec<PolylineVolume>) {
        let leaves: Vec<PolylineVolume> = groups
            .iter()
            .map(|edges| {
                let volumes: Vec<PolylineVolume> =
                    edges.iter().map(PolylineVolume::of_edge).collect();
                PolylineVolume::union_all(&volumes)
            })
            .collect();
        let parents = (0..leaves.len())
            .map(|g| {
                let pair = g & !1;
                match leaves.get(pair + 1) {
                    Some(right) => leaves[pair].union(right),
                    None => leaves[pair].clone(),
                }
            })
            .collect();
        (leaves, parents)
    }

    /// Issue #1793: a band holds every point of the edges below it: an
    /// edge's own, its leaf's and its parent's, over the groups of
    /// [`band_test_groups`], sampled at 17 points along every arc. The
    /// premise: many leaves of nearly parallel legs, and many parents of two
    /// such leaves, have narrow bands.
    #[test]
    fn a_band_holds_its_children() {
        let mut state = 67_u64;
        let groups = band_test_groups(&mut state, 600);
        let (leaves, parents) = band_test_volumes(&groups);
        let mut wrong = Vec::new();
        let narrow = leaves.iter().filter(|leaf| leaf.band.sine < 1e-3).count();
        let narrow_parents = parents
            .iter()
            .step_by(2)
            .filter(|parent| parent.band.sine < 1e-3)
            .count();
        eprintln!("{narrow} narrow leaves, {narrow_parents} narrow parents");
        for (g, edges) in groups.iter().enumerate() {
            for edge in edges {
                let own = PolylineVolume::of_edge(edge);
                for k in 0..=16 {
                    let q = unit_vector(&along(&edge.start, &edge.end, f64::from(k) / 16.0));
                    for (which, volume) in
                        [("own", &own), ("leaf", &leaves[g]), ("parent", &parents[g])]
                    {
                        let reach = dot(q, volume.band.normal).abs();
                        if reach > volume.band.sine + 1e-12 {
                            wrong.push(format!(
                                "group {g}, {:?} to {:?}: its {which} band of sine {} misses a point at \
                                 {reach}",
                                edge.start, edge.end, volume.band.sine
                            ));
                        }
                    }
                }
            }
        }
        if narrow < 100 {
            wrong.push(format!(
                "only {narrow} leaves have a band of sine under 1e-3"
            ));
        }
        if narrow_parents < 50 {
            wrong.push(format!(
                "only {narrow_parents} parents have a band of sine under 1e-3"
            ));
        }
        assert!(
            wrong.is_empty(),
            "{} mistakes: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// Issue #1793: the lower bound of an edge's own volume, its leaf's and
    /// its parent's never exceeds what `PolylineEdge::distance_to` measures
    /// to the edge, over the groups of [`band_test_groups`]: points on and
    /// beside the arcs (up to 1e-16 to 0.02 radians, under a nanometre to
    /// about 127 km), at random, and at or near the antipodes of the ends.
    /// The premise: the band raises the bound above the cap's for many of
    /// them, for each of the three volumes.
    #[test]
    fn the_band_lower_bound_never_exceeds_an_edge_distance() {
        let mut state = 71_u64;
        let groups = band_test_groups(&mut state, 600);
        let (leaves, parents) = band_test_volumes(&groups);
        let mut wrong = Vec::new();
        let mut raised = [0_usize; 3];
        for (g, edges) in groups.iter().enumerate() {
            for edge in edges {
                let own = PolylineVolume::of_edge(edge);
                for k in 0..15 {
                    let on_arc = along(&edge.start, &edge.end, uniform(&mut state));
                    let point = match k % 5 {
                        0 => on_arc,
                        1 | 2 => destination(
                            &on_arc,
                            std::f64::consts::TAU * uniform(&mut state),
                            [1e-16, 1e-12, 1e-9, 1e-6, 1e-3, 2e-2]
                                [(uniform(&mut state) * 6.0) as usize % 6]
                                * uniform(&mut state),
                        ),
                        3 => GeoPoint::new(
                            -90.0 + 180.0 * uniform(&mut state),
                            -180.0 + 360.0 * uniform(&mut state),
                        ),
                        _ => {
                            let away = antipode(if k % 2 == 0 { &edge.start } else { &edge.end });
                            let lat = if uniform(&mut state) < 0.5 {
                                away.lat.next_up()
                            } else {
                                away.lat
                            };
                            GeoPoint::new(lat.clamp(-90.0, 90.0), away.lon)
                        }
                    };
                    let p = unit_vector(&point);
                    let distance = edge.distance_to(&point, p);
                    for (kind, (which, volume)) in
                        [("own", &own), ("leaf", &leaves[g]), ("parent", &parents[g])]
                            .into_iter()
                            .enumerate()
                    {
                        let bound = volume.lower_bound_m(p);
                        if bound > distance {
                            wrong.push(format!(
                                "group {g}, {:?} to {:?}, {point:?}: the bound of its {which} volume \
                                 {bound} > {distance}",
                                edge.start, edge.end
                            ));
                        }
                        if bound > volume.cap.lower_bound_m(p) {
                            raised[kind] += 1;
                        }
                    }
                }
            }
        }
        eprintln!("the band raised the bounds of {raised:?} (own, leaf, parent)");
        for (which, count) in ["own", "leaf", "parent"].iter().zip(raised) {
            // 11,309, 6,792 and 5,482 when this was written.
            if count < 1_500 {
                wrong.push(format!(
                    "the band raised only {count} bounds of the {which} volumes above the cap's"
                ));
            }
        }
        assert!(
            wrong.is_empty(),
            "{} mistakes: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// The polylines of the tests of long, thin groups of edges (Issue
    /// #1793): zigzags whose legs are about 1,000 km long and a few hundred
    /// metres to a kilometre apart, north-south (as the bench's), diagonal,
    /// and east-west (legs along the parallels, stacked in latitude), of
    /// `vertices` vertices, within latitudes 30 to 45 and longitudes 130 to
    /// 145.
    fn long_thin_zigzags(vertices: usize) -> Vec<(&'static str, Vec<(f64, f64)>)> {
        let half = std::f64::consts::FRAC_1_SQRT_2;
        vec![
            (
                "a north-south zigzag",
                geo_path(vertices, |t, i| {
                    (if i % 2 == 0 { 33.0 } else { 42.0 }, 133.0 + 9.0 * t)
                }),
            ),
            (
                "a diagonal zigzag",
                geo_path(vertices, |t, i| {
                    let (along, side) = ((t - 0.5) * 9.0, if i % 2 == 0 { -4.5 } else { 4.5 });
                    (37.5 + (along + side) * half, 137.5 + (along - side) * half)
                }),
            ),
            (
                "an east-west zigzag",
                geo_path(vertices, |t, i| {
                    (33.0 + 9.0 * t, if i % 2 == 0 { 133.0 } else { 142.0 })
                }),
            ),
        ]
    }

    /// Issue #1793: through a BKD of 20,000 points, the long, thin zigzags
    /// of [`long_thin_zigzags`] (of 10,000 vertices north-south, as the
    /// bench's, and 2,000 the other ways) find the points the full scan puts
    /// within 50 km, testing few edges for each point and each cell, where
    /// the caps alone tested thousands of the north-south zigzag's. When
    /// this was written a point tested 38.3, 13.0 and 15.0 edges, and 46.2,
    /// 19.6 and 22.1 with leaves joined by a fold of unions, which weighs
    /// the last edges' normals the most; the limits for a point lie between.
    /// A cell tested 255, 16.4 and 30.5 edges, and the limits are about 2.5
    /// times that.
    #[test]
    fn the_geo_tree_tests_few_edges_of_long_thin_zigzags() {
        use crate::lexical::index::structures::bkd_tree::{BKDReader, BKDTree, BKDWriter};
        use crate::storage::Storage;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let n = 20_000_u64;
        let mut state = 73_u64;
        let points: Vec<[f64; 2]> = (0..n)
            .map(|_| {
                [
                    30.0 + 15.0 * uniform(&mut state),
                    130.0 + 15.0 * uniform(&mut state),
                ]
            })
            .collect();
        let storage = std::sync::Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        {
            let output = storage.create_output("geo.bkd").unwrap();
            let mut writer = BKDWriter::new(output, 2).with_block_size(64);
            let flat: Vec<f64> = points.iter().flatten().copied().collect();
            let doc_ids: Vec<u64> = (0..n).collect();
            writer.write(&flat, &doc_ids).unwrap();
            writer.finish().unwrap();
        }
        let tree = BKDReader::open(storage, "geo.bkd").unwrap();

        let distance_m = 50_000.0;
        let mut wrong = Vec::new();
        let north_south = long_thin_zigzags(10_000).remove(0);
        let others = long_thin_zigzags(2_000).into_iter().skip(1);
        // The most edges for a point and for a cell, in the order of
        // `long_thin_zigzags`.
        let limits = [(42.0, 650.0), (16.0, 45.0), (18.5, 80.0)];
        let lines = std::iter::once(north_south).chain(others);
        for ((name, vertices), (point_limit, cell_limit)) in lines.zip(limits) {
            let line = polyline(&vertices);
            let bounds = line.edge_bounds(distance_m);
            let mut visitor = PolylineEdgeCounting {
                inner: GeoPolylineVisitor::new(&line, &bounds, distance_m),
                cells: std::cell::Cell::new(0),
                cell_edges: std::cell::Cell::new(0),
                points: 0,
                point_edges: 0,
            };
            tree.intersect(&mut visitor).unwrap();
            let (cells, cell_edges) = (visitor.cells.get(), visitor.cell_edges.get());
            let (tested, point_edges) = (visitor.points, visitor.point_edges);
            let mut found: Vec<u64> = visitor.inner.hits.iter().map(|(id, _, _)| *id).collect();
            found.sort_unstable();
            let expected: Vec<u64> = (0..n)
                .filter(|&id| {
                    let [lat, lon] = points[id as usize];
                    scan_within(&line, &GeoPoint::new(lat, lon), &bounds, distance_m).is_some()
                })
                .collect();
            if found != expected || expected.is_empty() {
                wrong.push(format!(
                    "{name}: found {} ids, the scan {}",
                    found.len(),
                    expected.len()
                ));
            }
            let per_cell = cell_edges as f64 / cells.max(1) as f64;
            let per_point = point_edges as f64 / tested.max(1) as f64;
            eprintln!(
                "{name}: {cells} cells, {per_cell:.1} edges each; {tested} points, {per_point:.1} \
                 edges each, of {}",
                line.edges.len()
            );
            if tested == 0 || per_point >= point_limit || per_cell >= cell_limit {
                wrong.push(format!(
                    "{name}: {cells} cells, {per_cell:.1} edges each; {tested} points, \
                     {per_point:.1} edges each, of {}",
                    line.edges.len()
                ));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Whether the polyline meets the cell from `min` to `max` within
    /// `distance_m` as before the tree, for
    /// [`long_thin_zigzags_match_the_full_scan`]: only where the bounds met
    /// it, always where it holds `point` within the distance, and where the
    /// tree rules out a cell the bounds kept, with none of its samples
    /// within the distance. Returns whether the tree ruled out such a cell.
    #[allow(clippy::too_many_arguments)]
    fn check_thin_cell(
        name: &str,
        line: &GeoPolyline,
        bounds: &[CapBounds],
        distance_m: f64,
        point: &GeoPoint,
        min: [f64; 2],
        max: [f64; 2],
        wrong: &mut Vec<String>,
    ) -> bool {
        let within = scan_within(line, point, bounds, distance_m);
        let expected = scan_meets_cell(bounds, &min, &max);
        let found = line.meets_cell(&min, &max, bounds, distance_m);
        if found && !expected {
            wrong.push(format!(
                "{name}: the cell {min:?} to {max:?} within {distance_m} m meets, the bounds do \
                 not"
            ));
        }
        if within.is_some() && !found {
            wrong.push(format!(
                "{name}: the cell {min:?} to {max:?} within {distance_m} m is ruled out, but it \
                 holds {point:?} at {within:?} m"
            ));
        }
        if expected && !found {
            for sample in cell_samples(&min, &max) {
                if let Some(d) = scan_within(line, &sample, bounds, distance_m) {
                    wrong.push(format!(
                        "{name}: the cell {min:?} to {max:?} within {distance_m} m is ruled out, \
                         but {sample:?} is {d} m away"
                    ));
                }
            }
        }
        expected && !found
    }

    /// Issue #1793: long, thin zigzags measure what they measured before
    /// the tree, as in `a_geo_polyline_matches_the_full_scan`: those of
    /// [`long_thin_zigzags`], one across the antimeridian (between latitudes
    /// 33 and 42, where the bounds widen past the distance in longitude, as
    /// they hardly do near the equator) and one whose legs pass the North
    /// Pole, of 1,000 vertices; 400 points each, near a
    /// vertex or beside a leg (up to 5,000 km), or near their antipodes, at
    /// distances from 0 to infinite, and cells of 0 to 60 degrees around
    /// them. And 200 cells each, of size 0 and of 0.01 degrees, beside the
    /// first and the last leg, 50 to 65 km out, within 50 km: past the
    /// distance, but inside the bounds where they widen most, so that each
    /// polyline has cells its tree rules out (the premise).
    #[test]
    fn long_thin_zigzags_match_the_full_scan() {
        let mut state = 79_u64;
        let mut lines = long_thin_zigzags(1_000);
        lines.push((
            "a zigzag across the antimeridian",
            geo_path(1_000, |t, i| {
                (if i % 2 == 0 { 33.0 } else { 42.0 }, 175.0 + 10.0 * t)
            }),
        ));
        lines.push((
            "a zigzag over the North Pole",
            geo_path(1_000, |t, i| {
                (80.0, 10.0 * t + if i % 2 == 0 { 0.0 } else { 180.0 })
            }),
        ));
        let distances = [
            0.0,
            1.0,
            1_000.0,
            50_000.0,
            300_000.0,
            5_000_000.0,
            std::f64::consts::PI * EARTH_RADIUS_M,
            f64::INFINITY,
        ];
        let mut wrong = Vec::new();
        for (name, vertices) in &lines {
            let line = polyline(vertices);
            let all_bounds: Vec<Vec<CapBounds>> = distances
                .iter()
                .map(|&distance_m| line.edge_bounds(distance_m))
                .collect();
            let mut ruled_out = 0;
            for i in 0..400 {
                let walk = [0.0, 1.0, 100.0, 1_000.0, 50_000.0, 500_000.0, 5_000_000.0][i % 7];
                let edge = &line.edges
                    [(uniform(&mut state) * line.edges.len() as f64) as usize % line.edges.len()];
                let from = if i % 2 == 0 {
                    edge.start
                } else {
                    along(&edge.start, &edge.end, uniform(&mut state))
                };
                let mut point = destination(
                    &from,
                    std::f64::consts::TAU * uniform(&mut state),
                    walk * uniform(&mut state) / EARTH_RADIUS_M,
                );
                if i % 9 == 0 {
                    point = antipode(&point);
                }
                let full = full_scan_distance(&line, &point);
                let found = line.distance_to(&point);
                if !same_distance(found, full) {
                    wrong.push(format!(
                        "{name}: {point:?} at {found}, the full scan {full}"
                    ));
                }
                let k = (i / 7) % distances.len();
                let (distance_m, bounds) = (distances[k], &all_bounds[k]);
                let within = scan_within(&line, &point, bounds, distance_m);
                let found = line.nearest_within(&point, bounds, distance_m);
                if found.map(f64::to_bits) != within.map(f64::to_bits) {
                    wrong.push(format!(
                        "{name}: {point:?} within {distance_m} m: {found:?}, the scan {within:?}"
                    ));
                }
                let size = [0.0, 1e-4, 0.1, 5.0, 60.0][(i / 56) % 5];
                let min = [
                    point.lat - size * uniform(&mut state),
                    point.lon - size * uniform(&mut state),
                ];
                let max = [min[0] + size, min[1] + size];
                if check_thin_cell(
                    name, &line, bounds, distance_m, &point, min, max, &mut wrong,
                ) {
                    ruled_out += 1;
                }
            }
            // Cells beside the end legs, just past 50 km.
            let (distance_m, bounds) = (distances[3], &all_bounds[3]);
            for i in 0..200 {
                let edge = if i % 2 == 0 {
                    &line.edges[0]
                } else {
                    &line.edges[line.edges.len() - 1]
                };
                let point = destination(
                    &along(&edge.start, &edge.end, 0.1 + 0.8 * uniform(&mut state)),
                    std::f64::consts::TAU * uniform(&mut state),
                    distance_m * (1.0 + 0.3 * uniform(&mut state)) / EARTH_RADIUS_M,
                );
                let size = [0.0, 0.01][(i / 2) % 2];
                let min = [point.lat, point.lon];
                let max = [min[0] + size, min[1] + size];
                if check_thin_cell(
                    name, &line, bounds, distance_m, &point, min, max, &mut wrong,
                ) {
                    ruled_out += 1;
                }
            }
            eprintln!("{name}: {ruled_out} cells ruled out that the bounds kept");
            // The premise: the tree rules out cells the bounds kept.
            if ruled_out == 0 {
                wrong.push(format!(
                    "{name}: no cell was ruled out that the bounds kept"
                ));
            }
        }
        assert!(
            wrong.is_empty(),
            "{} mistakes: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// Issue #1793: a cell of size 0 at a point exactly at the query's
    /// distance, as `PolylineEdge::distance_to` measures it, walked 1 mm to
    /// 30 cm from inside the arc of a long edge, roughly across it (the
    /// bearing being the line's at its first vertex), is not ruled out:
    /// the slack covers
    /// the rounding of the band's normal and width against the arc's angle,
    /// for 40 vertices along one great circle (so that the polyline uses the
    /// tree, and its leaves' bands are of the width of the rounding). The
    /// premise is counted: points where the band without the slack would
    /// put the cell past the distance.
    #[test]
    fn a_cell_beside_a_long_edge_at_its_distance_is_kept() {
        let mut state = 83_u64;
        let mut wrong = Vec::new();
        let mut band_past = 0;
        for _ in 0..500 {
            let a = GeoPoint::new(
                -80.0 + 160.0 * uniform(&mut state),
                -180.0 + 360.0 * uniform(&mut state),
            );
            let bearing = std::f64::consts::TAU * uniform(&mut state);
            let step = [1e-3, 1e-2, 5e-2][(uniform(&mut state) * 3.0) as usize % 3];
            let vertices: Vec<(f64, f64)> = (0..40)
                .map(|k| {
                    let v = destination(&a, bearing, step * f64::from(k));
                    (v.lat, v.lon)
                })
                .collect();
            let line = polyline(&vertices);
            let volumes: Vec<PolylineVolume> =
                line.edges.iter().map(PolylineVolume::of_edge).collect();
            for _ in 0..4 {
                let index = 1 + (uniform(&mut state) * 37.0) as usize;
                let edge = &line.edges[index];
                let on_arc = along(&edge.start, &edge.end, 0.2 + 0.6 * uniform(&mut state));
                let walk = 1e-3 + 0.3 * uniform(&mut state);
                let point = destination(
                    &on_arc,
                    bearing
                        + std::f64::consts::FRAC_PI_2
                            * if uniform(&mut state) < 0.5 { 1.0 } else { -1.0 },
                    walk / EARTH_RADIUS_M,
                );
                let distance_m = full_scan_distance(&line, &point);
                let leaf_edges = crate::lexical::query::polyline_tree::LEAF_EDGES;
                let leaf = (index / leaf_edges) * leaf_edges;
                let band = PolylineVolume::union_all(
                    &volumes[leaf..(leaf + leaf_edges).min(volumes.len())],
                )
                .band;
                let p = unit_vector(&point);
                if dot(p, band.normal).abs() - band.sine > distance_m / EARTH_RADIUS_M {
                    band_past += 1;
                }
                let bounds = line.edge_bounds(distance_m);
                let cell = [point.lat, point.lon];
                if scan_within(&line, &point, &bounds, distance_m).is_some()
                    && !line.meets_cell(&cell, &cell, &bounds, distance_m)
                {
                    wrong.push(format!(
                        "{a:?} toward {bearing}: the cell at {point:?} within {distance_m} m is \
                         ruled out"
                    ));
                }
                if line
                    .nearest_within(&point, &bounds, distance_m)
                    .map(f64::to_bits)
                    != scan_within(&line, &point, &bounds, distance_m).map(f64::to_bits)
                {
                    wrong.push(format!(
                        "{a:?} toward {bearing}: {point:?} within {distance_m} m is not found"
                    ));
                }
            }
        }
        // The premise: without the slack, the band does put cells past the
        // distance (27 of the 2,000 when this was written).
        if band_past < 10 {
            wrong.push(format!(
                "the band without the slack put only {band_past} cells past the distance"
            ));
        }
        assert!(
            wrong.is_empty(),
            "{} mistakes: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }
}

/// Issue #1951: a distance clause that checks a conjunction's lead from
/// DocValues finds the documents of its walk of the tree, with the same
/// scores, and it walks no tree when a selective clause leads.
#[cfg(test)]
mod doc_values_tests {
    use std::sync::Arc;

    use super::*;
    use crate::data::{DataValue, Document};
    use crate::lexical::core::field::{FieldOption, GeoOption, TextOption};
    use crate::lexical::index::inverted::per_segment_view::{PerSegmentReaderView, SegmentViews};
    use crate::lexical::index::inverted::reader::InvertedIndexReader;
    use crate::lexical::index::structures::bkd_tree::test_hooks::{estimates, walks};
    use crate::lexical::query::BooleanQuery;
    use crate::lexical::query::boolean::{BooleanClause, Occur};
    use crate::lexical::query::geo_doc_values::test_hooks::{documents_checked, matchers_made};
    use crate::lexical::query::graph_phrase::test_support::Lcg;
    use crate::lexical::query::graph_phrase::tests::two_phase_moves_disagree;
    use crate::lexical::query::term::TermQuery;
    use crate::lexical::reader::PointDocValues;
    use crate::lexical::{LexicalIndexConfig, LexicalSearchRequest, LexicalStore};
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

    /// What a batch of [`new_store`] does to a document.
    enum Op {
        /// Put `id` with the words of the text and, if any, a location.
        Put(u64, String, Option<DataValue>),
        /// Delete `id`.
        Delete(u64),
    }

    /// A store of `location`, a `Geo` field of `option`, and `body`, a text
    /// field, with each batch committed as a segment of its own.
    fn new_store(option: GeoOption, batches: Vec<Vec<Op>>) -> LexicalStore {
        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = LexicalIndexConfig::builder()
            .add_field("location", FieldOption::Geo(option))
            .add_field("body", FieldOption::Text(TextOption::default()))
            .build();
        let store = LexicalStore::new(storage, config).unwrap();
        for batch in batches {
            for op in batch {
                match op {
                    Op::Put(id, body, location) => {
                        let mut doc = Document::builder().add_text("body", body);
                        if let Some(location) = location {
                            doc = doc.add_field("location", location);
                        }
                        store.upsert_document(id, doc.build()).unwrap();
                    }
                    Op::Delete(id) => store.delete_document_by_internal_id(id).unwrap(),
                }
            }
            store.commit().unwrap();
        }
        store
    }

    /// A `Geo` field that holds several points per document (Issue #1174).
    fn multi_valued() -> GeoOption {
        GeoOption {
            multi_valued: true,
            ..GeoOption::default()
        }
    }

    /// The store's reader, and a view of each of its segments.
    fn readers(store: &LexicalStore) -> (Arc<dyn LexicalIndexReader>, Vec<PerSegmentReaderView>) {
        let reader = store.reader_for_tests().unwrap();
        let views = SegmentViews::new(&reader);
        let segments = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap()
            .segment_readers()
            .iter()
            .map(|segment| views.view(segment))
            .collect();
        (reader, segments)
    }

    /// A random number in `[0, 1)`.
    fn uniform(rng: &mut Lcg) -> f64 {
        rng.below(1 << 30) as f64 / (1_u64 << 30) as f64
    }

    /// `lon` within `[-180, 180]`, for a longitude of up to a turn past it.
    fn wrapped(lon: f64) -> f64 {
        if lon > 180.0 {
            lon - 360.0
        } else if lon < -180.0 {
            lon + 360.0
        } else {
            lon
        }
    }

    /// The centers of the random queries of
    /// [`doc_values_find_the_distance_matches_and_score_bits_of_the_index`]:
    /// in the middle of the points, near the north pole and on it, near the
    /// antimeridian and on it, and near the south pole on it. A cap of
    /// radius 0 on the pole or on the antimeridian holds points at distance
    /// 0 that its bounds, and so the walk, leave out: the pole at another
    /// longitude, and the antimeridian at the other sign.
    const CENTERS: [(f64, f64); 6] = [
        (37.5, 137.5),
        (89.95, 10.0),
        (90.0, 10.0),
        (0.0, 179.95),
        (0.0, 180.0),
        (-89.95, -179.99),
    ];

    /// A random point: mostly in latitudes 37 to 38 and longitudes 137 to
    /// 138, some near a pole or the antimeridian, some on the north pole or
    /// on the antimeridian at -180, and some exactly on one of [`CENTERS`].
    fn random_point(rng: &mut Lcg) -> GeoPoint {
        match rng.below(12) {
            10 => GeoPoint::new(90.0, -180.0 + 360.0 * uniform(rng)),
            11 => GeoPoint::new(0.0, -180.0),
            0 => GeoPoint::new(89.9 + 0.1 * uniform(rng), -180.0 + 360.0 * uniform(rng)),
            1 => GeoPoint::new(-90.0 + 0.1 * uniform(rng), -180.0 + 360.0 * uniform(rng)),
            2 => {
                let lon = if rng.below(2) == 0 {
                    179.9 + 0.1 * uniform(rng)
                } else {
                    -180.0 + 0.1 * uniform(rng)
                };
                GeoPoint::new(-1.0 + 2.0 * uniform(rng), lon)
            }
            3 => {
                let (lat, lon) = CENTERS[rng.below(CENTERS.len() as u64) as usize];
                GeoPoint::new(lat, lon)
            }
            _ => GeoPoint::new(37.0 + uniform(rng), 137.0 + uniform(rng)),
        }
    }

    /// A random location: none, one point, or two or three.
    fn random_location(rng: &mut Lcg) -> Option<DataValue> {
        match rng.below(6) {
            0 => None,
            1 => {
                let count = 2 + rng.below(2);
                Some(DataValue::GeoArray(
                    (0..count).map(|_| random_point(rng)).collect(),
                ))
            }
            _ => Some(DataValue::Geo(random_point(rng))),
        }
    }

    /// The words of a random text: "every", and "rare" in about 1 in 40,
    /// "mid" in 1 in 6 and "common" in 1 in 2.
    fn random_body(rng: &mut Lcg) -> String {
        let mut words = vec!["every"];
        for (word, one_in) in [("rare", 40), ("mid", 6), ("common", 2)] {
            if rng.below(one_in) == 0 {
                words.push(word);
            }
        }
        words.join(" ")
    }

    /// `segments` batches of `per_segment` new ids each, with random texts
    /// and locations; from the second on, each also puts three earlier ids
    /// again, with new texts and locations, and deletes two.
    fn random_batches(rng: &mut Lcg, segments: u64, per_segment: u64) -> Vec<Vec<Op>> {
        (0..segments)
            .map(|segment| {
                let mut batch: Vec<Op> = (segment * per_segment..(segment + 1) * per_segment)
                    .map(|id| Op::Put(id, random_body(rng), random_location(rng)))
                    .collect();
                if segment > 0 {
                    for _ in 0..3 {
                        let id = rng.below(segment * per_segment);
                        batch.push(Op::Put(id, random_body(rng), random_location(rng)));
                    }
                    for _ in 0..2 {
                        batch.push(Op::Delete(rng.below(segment * per_segment)));
                    }
                }
                batch
            })
            .collect()
    }

    /// Issue #1951: on random points (several per document, near the poles
    /// and the antimeridian, some equal) in six segments with deletions and
    /// ids put again, the check from DocValues of a distance query, of
    /// radii 0, negative, NaN, small to the whole sphere, and of random
    /// boosts, finds what its walk of the tree finds, on the whole reader
    /// and on each segment's view: its two-phase moves land on the walk's
    /// matches, and asked about every id in turn, it matches exactly them,
    /// with the bits of the walk's scores.
    #[test]
    fn doc_values_find_the_distance_matches_and_score_bits_of_the_index() {
        const RADII: [f64; 9] = [
            0.0,
            -1.0,
            f64::NAN,
            1.0,
            20_000.0,
            80_000.0,
            600_000.0,
            3_000_000.0,
            21_000_000.0,
        ];
        let mut rng = Lcg(1951);
        let store = new_store(multi_valued(), random_batches(&mut rng, 6, 40));
        let (reader, views) = readers(&store);
        assert_eq!(views.len(), 6, "the premise: a segment per batch");
        let mut wrong = Vec::new();
        let (mut matched, mut scored) = (0, 0);
        for (c, &(lat, lon)) in CENTERS.iter().enumerate() {
            for (r, &radius) in RADII.iter().enumerate() {
                let boost = [1.0, 0.5, 2.5][(c + r) % 3];
                let query = GeoDistanceQuery::new("location", GeoPoint::new(lat, lon), radius)
                    .with_boost(boost);
                for (name, target) in targets(reader.as_ref(), &views) {
                    let label = format!("{name}, center {c}, radius {radius}");
                    let (found, checked) =
                        check_against_walk(&label, &query, target, 260, &mut rng, &mut wrong);
                    matched += found;
                    scored += checked;
                }
            }
        }
        assert!(
            matched > 1_000 && scored > 1_000,
            "the premise: {matched} matches, {scored} scored"
        );
        assert!(
            wrong.is_empty(),
            "{} wrong: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// The whole reader and each segment's view, by name.
    fn targets<'a>(
        reader: &'a dyn LexicalIndexReader,
        views: &'a [PerSegmentReaderView],
    ) -> Vec<(String, &'a dyn LexicalIndexReader)> {
        let mut targets: Vec<(String, &dyn LexicalIndexReader)> =
            vec![("the reader".to_string(), reader)];
        for (i, view) in views.iter().enumerate() {
            targets.push((format!("segment {i}"), view));
        }
        targets
    }

    /// The matches of `query`'s walk of the tree on `target`, in doc id
    /// order, each with the frequency 1 and its score at a boost of 1: the
    /// frequency and the weight its check from DocValues reports.
    fn walk_reference(query: &dyn Query, target: &dyn LexicalIndexReader) -> Vec<(u64, u32, f32)> {
        let mut unboosted = query.clone_box();
        unboosted.set_boost(1.0);
        let (mut walk, scorer) = unboosted.matcher_scorer(target).unwrap();
        let mut reference = Vec::new();
        while !walk.is_exhausted() && walk.doc_id() != u64::MAX {
            let doc = walk.doc_id();
            let score = scorer.score(doc, walk.weighted_term_freq(), None).unwrap();
            reference.push((doc, 1, score));
            if !walk.next().unwrap() {
                break;
            }
        }
        reference
    }

    /// Issue #1951: push to `wrong`, under `label`, what `query`'s check
    /// from DocValues on `target` gets wrong against its walk of the tree:
    /// random two-phase moves land on the walk's matches, with their scores
    /// at a boost of 1 as their weights; and asked about every id below
    /// `ids` in turn, the check matches exactly them, with the bits of the
    /// walk's scores at `query`'s boost. Returns the walk's matches and the
    /// ids scored.
    fn check_against_walk(
        label: &str,
        query: &dyn Query,
        target: &dyn LexicalIndexReader,
        ids: u64,
        rng: &mut Lcg,
        wrong: &mut Vec<String>,
    ) -> (usize, usize) {
        let reference = walk_reference(query, target);
        let (_, walk_scorer) = query.matcher_scorer(target).unwrap();
        let check = || {
            query
                .doc_values_matcher_scorer(target, 0, u64::MAX)
                .unwrap()
                .expect("the field has DocValues")
        };
        for _ in 0..3 {
            let (mut matcher, _) = check();
            if let Err(fault) =
                two_phase_moves_disagree(matcher.as_mut(), &reference, Some(&|_: u64| true), rng)
            {
                wrong.push(format!("{label}: {fault}"));
            }
        }

        let mut scored = 0;
        let (mut matcher, scorer) = check();
        for id in 0..ids {
            let doc = matcher.approximate_advance(id).unwrap();
            if doc != id {
                // Before the first id or past the last its segments can hold.
                if reference.iter().any(|found| found.0 >= id && found.0 < doc) {
                    wrong.push(format!("{label}: advanced from {id} to {doc}"));
                }
                if doc == u64::MAX {
                    break;
                }
                continue;
            }
            let found = matcher.matches().unwrap();
            let want = reference.iter().any(|found| found.0 == id);
            if found != want {
                wrong.push(format!("{label}: {id} matches {found}, want {want}"));
            } else if found {
                scored += 1;
                let got = scorer
                    .score(id, matcher.weighted_term_freq(), None)
                    .unwrap();
                let want = walk_scorer.score(id, 1.0, None).unwrap();
                if got.to_bits() != want.to_bits() {
                    wrong.push(format!("{label}: {id} scores {got}, want {want}"));
                }
            }
        }
        (reference.len(), scored)
    }

    /// A random box: in the points' area, across the antimeridian near the
    /// equator, with an edge on 180 or on -180, of size 0 on one of
    /// [`CENTERS`] or on the antimeridian, or the whole sphere.
    fn random_box(rng: &mut Lcg) -> GeoBoundingBoxQuery {
        let (min_lat, min_lon, max_lat, max_lon) = match rng.below(7) {
            0 => {
                let lat = -1.0 + uniform(rng);
                (
                    lat,
                    179.0 + uniform(rng),
                    lat + uniform(rng),
                    -180.0 + uniform(rng),
                )
            }
            1 => (-1.0, 179.0 + uniform(rng), 1.0, 180.0),
            2 => (-1.0, -180.0, 1.0, -180.0 + uniform(rng)),
            3 => {
                let (lat, lon) = CENTERS[rng.below(CENTERS.len() as u64) as usize];
                (lat, lon, lat, lon)
            }
            4 => (0.0, -180.0, 0.0, -180.0),
            5 => (-90.0, -180.0, 90.0, 180.0),
            _ => {
                let (lat, lon) = (37.0 + uniform(rng), 137.0 + uniform(rng));
                (lat, lon, lat + 0.5 * uniform(rng), lon + 0.5 * uniform(rng))
            }
        };
        GeoBoundingBoxQuery::within_bounding_box("location", min_lat, min_lon, max_lat, max_lon)
            .unwrap()
    }

    /// The makers of random boxes ([`random_box`]), polygons with holes and
    /// polylines of a few edges or more than [`SCANNED_EDGES`], a third of
    /// them across the antimeridian and the rest in the points' area, within
    /// distances of 0, negative, NaN and up to 80 km, by name.
    fn random_shapes() -> [(&'static str, MakeShape); 3] {
        [
            ("box", |rng| Box::new(random_box(rng))),
            ("polygon", |rng| {
                let (lat, lon) = if rng.below(3) == 0 {
                    (0.0, 179.9 + 0.2 * uniform(rng))
                } else {
                    (37.0 + uniform(rng), 137.0 + uniform(rng))
                };
                let radius = 0.05 + 0.8 * uniform(rng);
                Box::new(regular_polygon(rng, lat, lon, radius))
            }),
            ("polyline", |rng| {
                let (lat, lon) = if rng.below(3) == 0 {
                    (0.0, 179.9 + 0.2 * uniform(rng))
                } else {
                    (37.0 + uniform(rng), 137.0 + uniform(rng))
                };
                let distance =
                    [0.0, -1.0, f64::NAN, 1.0, 2_000.0, 20_000.0, 80_000.0][rng.below(7) as usize];
                Box::new(random_walk_polyline(rng, lat, lon, distance))
            }),
        ]
    }

    /// Issue #1951: on the random points of
    /// [`doc_values_find_the_distance_matches_and_score_bits_of_the_index`],
    /// the check from DocValues of random boxes, polygons and polylines, of
    /// random boosts, finds what its walk of the tree finds, on the whole
    /// reader and on each segment's view, with the bits of the walk's
    /// scores. The boxes cross the antimeridian, have an edge on ±180 or a
    /// size of 0; the polygons have holes, some across the antimeridian;
    /// the polylines have a few edges or more than [`SCANNED_EDGES`], some
    /// across the antimeridian, within distances of 0, negative, NaN and up
    /// to 80 km.
    #[test]
    fn doc_values_find_the_matches_and_score_bits_of_the_walk_of_each_shape() {
        let mut rng = Lcg(19_512);
        let store = new_store(multi_valued(), random_batches(&mut rng, 6, 40));
        let (reader, views) = readers(&store);
        assert_eq!(views.len(), 6, "the premise: a segment per batch");
        let mut wrong = Vec::new();
        let mut seen: Vec<(&str, usize, usize)> = Vec::new();
        for (name, make) in random_shapes() {
            let (mut matched, mut scored) = (0, 0);
            for case in 0..40 {
                let mut query = make(&mut rng);
                query.set_boost([1.0, 0.5, 2.5][case % 3]);
                for (target_name, target) in targets(reader.as_ref(), &views) {
                    let label = format!("{name} case {case}, {target_name}");
                    let (found, checked) = check_against_walk(
                        &label,
                        query.as_ref(),
                        target,
                        260,
                        &mut rng,
                        &mut wrong,
                    );
                    matched += found;
                    scored += checked;
                }
            }
            seen.push((name, matched, scored));
        }
        assert!(
            seen.iter()
                .all(|&(_, matched, scored)| matched > 300 && scored > 300),
            "the premise: matches and ids scored of each shape: {seen:?}"
        );
        assert!(
            wrong.is_empty(),
            "{} wrong: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// Issue #1951: as
    /// [`doc_values_find_the_matches_and_score_bits_of_the_walk_of_each_shape`],
    /// on two segments of 2,000 documents, whose trees have several leaves,
    /// so that the walk prunes the leaves apart from a shape and takes the
    /// cells inside a polygon whole, without testing their points, while
    /// the check tests every point. Its polygons are larger, of radii 0.3
    /// to 1.8 degrees over the points' area, to hold whole cells.
    #[test]
    fn doc_values_find_what_a_walk_finds_over_the_leaves_it_prunes_and_takes_whole() {
        let mut rng = Lcg(19_514);
        let store = new_store(multi_valued(), random_batches(&mut rng, 2, 2_000));
        let (reader, views) = readers(&store);
        assert_eq!(views.len(), 2, "the premise: a segment per batch");
        let tree = reader.get_bkd_tree("location").unwrap().unwrap();
        let walk = |relate: &dyn Fn(&[f64], &[f64]) -> CellRelation| -> (u64, u64) {
            let mut visitor = RelationCounting {
                relate,
                inside: 0,
                crossed: 0,
            };
            tree.intersect(&mut visitor).unwrap();
            (visitor.inside, visitor.crossed)
        };
        let (_, total) = walk(&|_, _| CellRelation::Crosses);
        let mut wrong = Vec::new();
        let mut seen: Vec<(&str, usize, usize)> = Vec::new();
        let (mut pruned, mut taken_whole) = (0, 0);
        let [boxes, _, polylines] = random_shapes();
        let polygons: (&str, MakeShape) = ("polygon", |rng| {
            let (lat, lon) = (37.0 + uniform(rng), 137.0 + uniform(rng));
            let radius = 0.3 + 1.5 * uniform(rng);
            Box::new(regular_polygon(rng, lat, lon, radius))
        });
        for (name, make) in [boxes, polygons, polylines] {
            let (mut matched, mut scored) = (0, 0);
            for case in 0..30 {
                let mut query = make(&mut rng);
                query.set_boost([1.0, 0.5, 2.5][case % 3]);
                if let Some(polygon) = query.as_any().downcast_ref::<GeoPolygonQuery>() {
                    let (inside, crossed) = walk(&|min, max| polygon.polygon.relate(min, max));
                    taken_whole += inside;
                    pruned += total - inside - crossed;
                }
                for (target_name, target) in targets(reader.as_ref(), &views) {
                    let label = format!("{name} case {case}, {target_name}");
                    let (found, checked) = check_against_walk(
                        &label,
                        query.as_ref(),
                        target,
                        4_010,
                        &mut rng,
                        &mut wrong,
                    );
                    matched += found;
                    scored += checked;
                }
            }
            seen.push((name, matched, scored));
        }
        assert!(
            seen.iter()
                .all(|&(_, matched, scored)| matched > 300 && scored > 300)
                && pruned > 0
                && taken_whole > 0,
            "the premise: matches and ids scored of each shape: {seen:?}; of the \
             polygons' walks over {total} points, {pruned} pruned, {taken_whole} \
             taken whole"
        );
        assert!(
            wrong.is_empty(),
            "{} wrong: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// A geo query that keeps its walk of the tree (Issue #1951): it
    /// forwards every method but `index_cost_estimate` and
    /// `doc_values_matcher_scorer`, whose defaults leave it on its index.
    #[derive(Debug)]
    struct IndexOnly(Box<dyn Query>);

    impl Clone for IndexOnly {
        fn clone(&self) -> Self {
            IndexOnly(self.0.clone_box())
        }
    }

    impl Query for IndexOnly {
        fn field(&self) -> Option<&str> {
            self.0.field()
        }

        fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
            self.0.matcher(reader)
        }

        fn scorer(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
            self.0.scorer(reader)
        }

        fn matcher_scorer(
            &self,
            reader: &dyn LexicalIndexReader,
        ) -> Result<(Box<dyn Matcher>, Box<dyn Scorer>)> {
            self.0.matcher_scorer(reader)
        }

        fn boost(&self) -> f32 {
            self.0.boost()
        }

        fn set_boost(&mut self, boost: f32) {
            self.0.set_boost(boost);
        }

        fn clone_box(&self) -> Box<dyn Query> {
            Box::new(self.clone())
        }

        fn description(&self) -> String {
            self.0.description()
        }

        fn is_empty(&self, reader: &dyn LexicalIndexReader) -> Result<bool> {
            self.0.is_empty(reader)
        }

        fn cost(&self, reader: &dyn LexicalIndexReader) -> Result<u64> {
            self.0.cost(reader)
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn cache_key(&self) -> Option<String> {
            self.0.cache_key()
        }
    }

    /// A maker of random geo queries.
    type MakeShape = fn(&mut Lcg) -> Box<dyn Query>;

    /// The makers of random geo queries of each shape in the points' area,
    /// latitudes 37 to 38 and longitudes 137 to 138, by name (Issue #1951):
    /// circles of 5 to 200 km, boxes, pentagons to octagons, and polylines
    /// of a few edges or of more than [`SCANNED_EDGES`] within 2 to 80 km.
    fn area_shapes() -> Vec<(&'static str, MakeShape)> {
        fn at(rng: &mut Lcg) -> (f64, f64) {
            (37.0 + uniform(rng), 137.0 + uniform(rng))
        }
        vec![
            ("distance", |rng| {
                let (lat, lon) = at(rng);
                let radius = [5_000.0, 30_000.0, 80_000.0, 200_000.0][rng.below(4) as usize];
                Box::new(GeoDistanceQuery::new(
                    "location",
                    GeoPoint::new(lat, lon),
                    radius,
                ))
            }),
            ("box", |rng| {
                let (lat, lon) = at(rng);
                let (height, width) = (0.6 * uniform(rng), 0.6 * uniform(rng));
                Box::new(
                    GeoBoundingBoxQuery::within_bounding_box(
                        "location",
                        lat - height,
                        lon - width,
                        lat + height,
                        lon + width,
                    )
                    .unwrap(),
                )
            }),
            ("polygon", |rng| {
                let (lat, lon) = at(rng);
                let radius = 0.05 + 0.5 * uniform(rng);
                Box::new(regular_polygon(rng, lat, lon, radius))
            }),
            ("polyline", |rng| {
                let (lat, lon) = at(rng);
                let distance = [2_000.0, 10_000.0, 30_000.0, 80_000.0][rng.below(4) as usize];
                Box::new(random_walk_polyline(rng, lat, lon, distance))
            }),
        ]
    }

    /// A polygon query of 3 to 8 vertices on a circle of `radius` degrees
    /// around (`lat`, `lon`), with longitudes past ±180 wrapped, and half
    /// the time a hole of a third of the radius.
    fn regular_polygon(rng: &mut Lcg, lat: f64, lon: f64, radius: f64) -> GeoPolygonQuery {
        let ring = |rng: &mut Lcg, radius: f64| -> Vec<(f64, f64)> {
            let sides = 3 + rng.below(6);
            let turn = uniform(rng);
            (0..sides)
                .map(|i| {
                    let angle = std::f64::consts::TAU * (i as f64 + turn) / sides as f64;
                    let mut vertex_lon = lon + radius * angle.cos();
                    if vertex_lon > 180.0 {
                        vertex_lon -= 360.0;
                    } else if vertex_lon < -180.0 {
                        vertex_lon += 360.0;
                    }
                    (lat + radius * angle.sin(), vertex_lon)
                })
                .collect()
        };
        let exterior = ring(rng, radius);
        let hole = ring(rng, radius / 3.0);
        let holes: Vec<&[(f64, f64)]> = if rng.below(2) == 0 {
            vec![hole.as_slice()]
        } else {
            vec![]
        };
        GeoPolygonQuery::within_polygon("location", &exterior, &holes).unwrap()
    }

    /// A polyline query from (`lat`, `lon`) through 1 to 4 edges or more
    /// than [`SCANNED_EDGES`], each a random step of up to 0.05 degrees,
    /// with longitudes past ±180 wrapped, within `distance_m` metres.
    fn random_walk_polyline(
        rng: &mut Lcg,
        lat: f64,
        lon: f64,
        distance_m: f64,
    ) -> GeoPolylineQuery {
        let edges = if rng.below(2) == 0 {
            1 + rng.below(4)
        } else {
            SCANNED_EDGES as u64 + 1 + rng.below(20)
        };
        let lon = if lon > 180.0 { lon - 360.0 } else { lon };
        let (mut vertex_lat, mut vertex_lon) = (lat, lon);
        let mut vertices = vec![(lat, lon)];
        for _ in 0..edges {
            vertex_lat = (vertex_lat + 0.1 * uniform(rng) - 0.05).clamp(-89.0, 89.0);
            vertex_lon += 0.1 * uniform(rng) - 0.05;
            if vertex_lon > 180.0 {
                vertex_lon -= 360.0;
            } else if vertex_lon < -180.0 {
                vertex_lon += 360.0;
            }
            vertices.push((vertex_lat, vertex_lon));
        }
        GeoPolylineQuery::within_distance("location", &vertices, distance_m).unwrap()
    }

    /// A random boolean query of one to four clauses, each a term of `body`
    /// or a geo query `shape` makes, and each `Must`, `Should`, `Filter` or
    /// `MustNot`, a quarter of them with a `minimum_should_match` of 1; and
    /// the same with each geo query in [`IndexOnly`]. Whether a geo clause
    /// is in it is the third.
    fn random_boolean(rng: &mut Lcg, shape: MakeShape) -> (BooleanQuery, BooleanQuery, bool) {
        let msm = if rng.below(4) == 0 { 1 } else { 0 };
        let mut query = BooleanQuery::new().with_minimum_should_match(msm);
        let mut oracle = BooleanQuery::new().with_minimum_should_match(msm);
        let mut geo = false;
        for _ in 0..1 + rng.below(4) {
            let occur = [
                Occur::Must,
                Occur::Must,
                Occur::Should,
                Occur::Filter,
                Occur::MustNot,
            ][rng.below(5) as usize];
            let boost = [1.0, 0.5, 2.0][rng.below(3) as usize];
            let (clause, same): (Box<dyn Query>, Box<dyn Query>) = if rng.below(2) == 0 {
                let word = ["rare", "mid", "common", "every"][rng.below(4) as usize];
                let term = TermQuery::new("body", word).with_boost(boost);
                (Box::new(term.clone()), Box::new(term))
            } else {
                geo = true;
                let mut clause = shape(rng);
                clause.set_boost(boost);
                let same = Box::new(IndexOnly(clause.clone_box()));
                (clause, same)
            };
            query.add_clause(BooleanClause::new(clause, occur));
            oracle.add_clause(BooleanClause::new(same, occur));
        }
        (query, oracle, geo)
    }

    /// The documents and the bits of the scores of the top `limit` of `query`.
    fn top_hits(store: &LexicalStore, query: &dyn Query, limit: usize) -> Vec<(u64, u32)> {
        store
            .search(LexicalSearchRequest::new(query.clone_box()).limit(limit))
            .unwrap()
            .hits
            .iter()
            .map(|hit| (hit.doc_id, hit.score.to_bits()))
            .collect()
    }

    /// How many documents `query` matches.
    fn count(store: &LexicalStore, query: &dyn Query) -> u64 {
        store
            .count(LexicalSearchRequest::new(query.clone_box()))
            .unwrap()
    }

    /// Issue #1951: random boolean queries of terms and geo clauses of each
    /// shape over five segments with deletions and ids put again give the
    /// documents, the bits of the scores and the counts of the same queries
    /// whose geo clauses keep their walks, through the searcher's fanout
    /// over the segments. For each shape, made on the whole reader, some of
    /// them check a geo clause from DocValues, and some keep every walk;
    /// made on the segments' views, as the fanout makes them, some check
    /// from DocValues too.
    #[test]
    fn conjunctions_with_a_geo_clause_score_as_before_over_segments() {
        let mut rng = Lcg(19_510);
        let store = new_store(multi_valued(), random_batches(&mut rng, 5, 120));
        let (reader, views) = readers(&store);
        assert_eq!(views.len(), 5, "the premise: a segment per batch");
        let mut wrong = Vec::new();
        for (name, shape) in area_shapes() {
            let (mut checked, mut walked, mut checked_on_views) = (0, 0, 0);
            for case in 0..80 {
                let (query, oracle, geo) = random_boolean(&mut rng, shape);
                let made = matchers_made();
                query.matcher(reader.as_ref()).unwrap();
                query.scorer(reader.as_ref()).unwrap();
                if matchers_made() > made {
                    checked += 1;
                } else if geo {
                    walked += 1;
                }
                let made = matchers_made();
                for view in &views {
                    query.matcher(view).unwrap();
                    query.scorer(view).unwrap();
                }
                if matchers_made() > made {
                    checked_on_views += 1;
                }
                let label = format!("{name} case {case}: {}", query.description());
                if top_hits(&store, &query, 1_000) != top_hits(&store, &oracle, 1_000) {
                    wrong.push(format!("{label}: the hits differ"));
                }
                let (got, want) = (count(&store, &query), count(&store, &oracle));
                if got != want {
                    wrong.push(format!("{label}: counts {got}, want {want}"));
                }
            }
            if checked < 5 || walked < 5 || checked_on_views < 5 {
                wrong.push(format!(
                    "the premise, {name}: {checked} queries checked from DocValues, {walked} \
                     walked, {checked_on_views} checked on the views"
                ));
            }
        }
        assert!(
            wrong.is_empty(),
            "{} wrong: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// One segment of 3,000 documents: `body` has "rare" in every 300th (10
    /// of them), "common" in every other (1,500), and "every" in all;
    /// `location`, a `Geo` field of `option`, a random point in latitudes 37
    /// to 38 and longitudes 137 to 138.
    fn lead_store(option: GeoOption) -> LexicalStore {
        let mut rng = Lcg(3_000);
        let batch = (0..3_000)
            .map(|id| {
                let mut body = vec!["every"];
                if id % 300 == 0 {
                    body.push("rare");
                }
                if id % 2 == 0 {
                    body.push("common");
                }
                let point = GeoPoint::new(37.0 + uniform(&mut rng), 137.0 + uniform(&mut rng));
                Op::Put(id, body.join(" "), Some(DataValue::Geo(point)))
            })
            .collect();
        new_store(option, vec![batch])
    }

    /// `word` of `body` and `shape` as `Must` clauses, `shape` in
    /// [`IndexOnly`] for `index_only`.
    fn term_and(word: &str, shape: &dyn Query, index_only: bool) -> BooleanQuery {
        let mut query = BooleanQuery::new();
        query.add_must(Box::new(TermQuery::new("body", word)));
        if index_only {
            query.add_must(Box::new(IndexOnly(shape.clone_box())));
        } else {
            query.add_must(shape.clone_box());
        }
        query
    }

    /// `word` of `body` and a distance of `radius` around (37.5, 137.5) as
    /// `Must` clauses, the distance in [`IndexOnly`] for `index_only`.
    fn term_and_distance(word: &str, radius: f64, index_only: bool) -> BooleanQuery {
        let distance = GeoDistanceQuery::new("location", GeoPoint::new(37.5, 137.5), radius);
        term_and(word, &distance, index_only)
    }

    /// A geo query of each shape that holds about four fifths of
    /// [`lead_store`]'s points, by name.
    fn large_shapes() -> Vec<(&'static str, Box<dyn Query>)> {
        vec![
            (
                "distance",
                Box::new(GeoDistanceQuery::new(
                    "location",
                    GeoPoint::new(37.5, 137.5),
                    50_000.0,
                )),
            ),
            (
                "box",
                Box::new(
                    GeoBoundingBoxQuery::within_bounding_box(
                        "location", 37.05, 137.05, 37.95, 137.95,
                    )
                    .unwrap(),
                ),
            ),
            (
                "polygon",
                Box::new(
                    GeoPolygonQuery::within_polygon(
                        "location",
                        &[
                            (37.05, 137.05),
                            (37.05, 137.95),
                            (37.95, 137.95),
                            (37.95, 137.05),
                        ],
                        &[],
                    )
                    .unwrap(),
                ),
            ),
            (
                "polyline",
                Box::new(
                    GeoPolylineQuery::within_distance(
                        "location",
                        &[(37.0, 137.5), (37.5, 137.6), (38.0, 137.5)],
                        35_000.0,
                    )
                    .unwrap(),
                ),
            ),
        ]
    }

    /// A geo query of each shape that holds a few of [`lead_store`]'s points
    /// at most, by name.
    fn small_shapes() -> Vec<(&'static str, Box<dyn Query>)> {
        vec![
            (
                "distance",
                Box::new(GeoDistanceQuery::new(
                    "location",
                    GeoPoint::new(37.5, 137.5),
                    2_000.0,
                )),
            ),
            (
                "box",
                Box::new(
                    GeoBoundingBoxQuery::within_bounding_box(
                        "location", 37.5, 137.5, 37.52, 137.52,
                    )
                    .unwrap(),
                ),
            ),
            (
                "polygon",
                Box::new(
                    GeoPolygonQuery::within_polygon(
                        "location",
                        &[(37.5, 137.5), (37.5, 137.52), (37.52, 137.51)],
                        &[],
                    )
                    .unwrap(),
                ),
            ),
            (
                "polyline",
                Box::new(
                    GeoPolylineQuery::within_distance(
                        "location",
                        &[(37.5, 137.5), (37.51, 137.51)],
                        200.0,
                    )
                    .unwrap(),
                ),
            ),
        ]
    }

    /// What this thread did while `f` ran: the walks of BKD trees, their
    /// estimates, the DocValues matchers made and the documents they
    /// checked; and `f`'s result.
    fn counted<T>(f: impl FnOnce() -> T) -> (T, [usize; 4]) {
        let before = [walks(), estimates(), matchers_made(), documents_checked()];
        let result = f();
        let after = [walks(), estimates(), matchers_made(), documents_checked()];
        (result, std::array::from_fn(|i| after[i] - before[i]))
    }

    /// Issue #1951: a geo query of each shape on a numeric field, whose
    /// tree has one dimension, gives no estimate, rather than relating
    /// cells of one dimension as cells of two and indexing past them, so
    /// that a conjunction makes it as it did before. Its walk expects two
    /// dimensions and is not run here. The field's 600 values fill two
    /// leaves apart, so that the root's cell spans the shapes'.
    #[test]
    fn a_geo_query_on_a_numeric_field_gives_no_estimate() {
        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = LexicalIndexConfig::builder()
            .add_field(
                "location",
                FieldOption::Float(crate::lexical::core::field::FloatOption::default()),
            )
            .add_field("body", FieldOption::Text(TextOption::default()))
            .build();
        let store = LexicalStore::new(storage, config).unwrap();
        for id in 0..600_u64 {
            let value = if id < 300 {
                id as f64 / 10.0
            } else {
                50.0 + (id - 300) as f64 / 6.0
            };
            let doc = Document::builder()
                .add_text("body", "every")
                .add_field("location", DataValue::Float64(value))
                .build();
            store.upsert_document(id, doc).unwrap();
        }
        store.commit().unwrap();
        let (reader, _) = readers(&store);
        let shapes: Vec<(&str, Box<dyn Query>)> = vec![
            (
                "distance",
                Box::new(GeoDistanceQuery::new(
                    "location",
                    GeoPoint::new(40.0, 5.0),
                    100_000.0,
                )),
            ),
            (
                "box",
                Box::new(
                    GeoBoundingBoxQuery::within_bounding_box("location", 35.0, 0.0, 45.0, 10.0)
                        .unwrap(),
                ),
            ),
            (
                "polygon",
                Box::new(
                    GeoPolygonQuery::within_polygon(
                        "location",
                        &[(35.0, 0.0), (35.0, 10.0), (45.0, 5.0)],
                        &[],
                    )
                    .unwrap(),
                ),
            ),
            (
                "polyline",
                Box::new(
                    GeoPolylineQuery::within_distance(
                        "location",
                        &[(35.0, 0.0), (45.0, 10.0)],
                        10_000.0,
                    )
                    .unwrap(),
                ),
            ),
        ];
        let tree = reader.get_bkd_tree("location").unwrap().unwrap();
        let dimensions = std::cell::Cell::new(0);
        let points = tree
            .estimate_point_count(&|min, _max| {
                dimensions.set(min.len());
                CellRelation::Crosses
            })
            .unwrap();
        assert!(
            points.is_some() && dimensions.get() == 1,
            "the premise: an estimate of {points:?} over cells of {} dimensions",
            dimensions.get()
        );
        for (name, shape) in shapes {
            assert_eq!(
                shape.index_cost_estimate(reader.as_ref()).unwrap(),
                None,
                "{name}: an estimate"
            );
        }
    }

    /// Issue #1951: a geo clause of each shape checks from DocValues when
    /// its lead has fewer documents than the estimate times its documents
    /// per point, one for a circle and a box, a quarter for a polygon and
    /// two for a polyline, and keeps its tree from there.
    #[test]
    fn each_shape_checks_from_doc_values_below_its_documents_per_point() {
        let store = lead_store(GeoOption::default());
        let (reader, _) = readers(&store);
        let mut names = Vec::new();
        for (name, shape) in large_shapes() {
            // The lead that stops paying against an estimate of 12,000.
            let threshold = match name {
                "polygon" => 3_000,
                "polyline" => 24_000,
                _ => 12_000,
            };
            for (lead, checks) in [(threshold - 1, true), (threshold, false)] {
                let got = shape
                    .doc_values_matcher_scorer(reader.as_ref(), lead, 12_000)
                    .unwrap()
                    .is_some();
                assert_eq!(
                    got, checks,
                    "{name}: a lead of {lead}, an estimate of 12,000"
                );
            }
            names.push(name);
        }
        assert_eq!(names, ["distance", "box", "polygon", "polyline"]);
    }

    /// Issue #1951: a conjunction of two equal polylines, each of which
    /// pays against the other's estimate at two documents per point, walks
    /// one of them and checks the other's documents from DocValues, rather
    /// than checking from both every id the segments span; counted or
    /// searched, with the results of their walks.
    #[test]
    fn of_two_geo_clauses_one_walks_and_leads_the_other() {
        let store = lead_store(GeoOption::default());
        let (_, polyline) = large_shapes()
            .into_iter()
            .find(|(name, _)| *name == "polyline")
            .unwrap();
        let both = |index_only: bool| {
            let mut query = BooleanQuery::new();
            for _ in 0..2 {
                let clause: Box<dyn Query> = if index_only {
                    Box::new(IndexOnly(polyline.clone_box()))
                } else {
                    polyline.clone_box()
                };
                query.add_must(clause);
            }
            query
        };
        let (query, oracle) = (both(false), both(true));
        let (got, [walked, _, made, checked]) = counted(|| count(&store, &query));
        let want = count(&store, &oracle);
        assert!(want > 100, "the premise: {want} matches");
        assert_eq!((walked, made), (1, 1), "walks and DocValues matchers made");
        assert!(
            (want as usize..=2 * want as usize).contains(&checked),
            "{checked} documents checked for {want} matches"
        );
        assert_eq!(got, want, "counts");
        assert_eq!(
            top_hits(&store, &query, 10),
            top_hits(&store, &oracle, 10),
            "top hits"
        );
    }

    /// Issue #1951: a rare term (10 documents) leading a geo clause of each
    /// shape that holds about 2,400 points walks no tree, counted or
    /// searched for its top 10: the geo clause checks the term's documents
    /// from DocValues, and the results are those of its walk. The walk
    /// counts once and searches twice, where the Boolean scorer makes the
    /// clause again.
    #[test]
    fn a_rare_lead_does_not_walk_the_tree() {
        let store = lead_store(GeoOption::default());
        for (name, shape) in large_shapes() {
            let query = term_and("rare", shape.as_ref(), false);
            let oracle = term_and("rare", shape.as_ref(), true);

            let (got, [walked, estimated, made, checked]) = counted(|| count(&store, &query));
            assert_eq!(walked, 0, "{name}: walks of a count");
            assert!(
                estimated >= 1 && made >= 1,
                "{name}: {estimated} estimates, {made} made"
            );
            assert!(
                (1..=10).contains(&checked),
                "{name}: {checked} documents checked"
            );
            let (want, [walked, ..]) = counted(|| count(&store, &oracle));
            assert_eq!(
                walked, 1,
                "{name}: the premise: the walks of the oracle's count"
            );
            assert!(want > 0 && got == want, "{name}: counts {got}, want {want}");

            let (got, [walked, _, made, checked]) = counted(|| top_hits(&store, &query, 10));
            assert_eq!(walked, 0, "{name}: walks of a search");
            assert!(made >= 2, "{name}: {made} made");
            assert!(
                (1..=20).contains(&checked),
                "{name}: {checked} documents checked"
            );
            let (want, [walked, ..]) = counted(|| top_hits(&store, &oracle, 10));
            assert_eq!(
                walked, 2,
                "{name}: the premise: the walks of the oracle's search"
            );
            assert_eq!(got, want, "{name}");
        }
    }

    /// Issue #1951: a geo clause of each shape that holds a few points,
    /// which leads a common term (1,500 documents), keeps its walk of the
    /// tree.
    #[test]
    fn a_geo_clause_that_leads_keeps_the_tree() {
        let store = lead_store(GeoOption::default());
        for (name, shape) in small_shapes() {
            let query = term_and("common", shape.as_ref(), false);
            let oracle = term_and("common", shape.as_ref(), true);
            let (got, [walked, estimated, made, _]) = counted(|| count(&store, &query));
            assert_eq!(
                (walked, made),
                (1, 0),
                "{name}: walks and DocValues matchers made"
            );
            assert!(estimated >= 1, "{name}: {estimated} estimates");
            assert_eq!(got, count(&store, &oracle), "{name}");
            let (got, [walked, _, made, _]) = counted(|| top_hits(&store, &query, 10));
            assert_eq!(
                (walked, made),
                (2, 0),
                "{name}: walks and DocValues matchers made"
            );
            assert_eq!(got, top_hits(&store, &oracle, 10), "{name}");
        }
    }

    /// Issue #1951: a geo query of each shape alone, or as a `Should` clause
    /// with no clause that every match must match, walks its tree and
    /// estimates nothing.
    #[test]
    fn a_lone_geo_query_keeps_the_tree() {
        let store = lead_store(GeoOption::default());
        for (name, shape) in large_shapes() {
            let (hits, [walked, estimated, made, _]) = counted(|| count(&store, shape.as_ref()));
            assert!(hits > 1_000, "{name}: {hits} hits");
            assert_eq!(
                (walked, estimated, made),
                (1, 0, 0),
                "{name}: walks, estimates, made"
            );

            let mut either = BooleanQuery::new();
            either.add_should(Box::new(TermQuery::new("body", "rare")));
            either.add_should(shape.clone_box());
            let (_, [walked, estimated, made, _]) = counted(|| top_hits(&store, &either, 10));
            assert!(walked >= 1, "{name}: {walked} walks");
            assert_eq!(
                (estimated, made),
                (0, 0),
                "{name}: estimates and DocValues matchers made"
            );
        }
    }

    /// Issue #1951: a geo clause of each shape on a field without DocValues,
    /// or not stored (DocValues are written from the stored values), keeps
    /// its walk of the tree under a rare lead, and finds what it finds with
    /// them.
    #[test]
    fn a_field_without_doc_values_keeps_the_tree() {
        let with = lead_store(GeoOption::default());
        let without = [
            (
                "doc_values(false)",
                lead_store(GeoOption::default().doc_values(false)),
            ),
            (
                "stored(false)",
                lead_store(GeoOption::default().stored(false)),
            ),
        ];
        for (name, shape) in large_shapes() {
            let query = term_and("rare", shape.as_ref(), false);
            let want = count(&with, &query);
            for (what, store) in &without {
                let (got, [walked, estimated, made, _]) = counted(|| count(store, &query));
                assert_eq!(
                    (walked, estimated, made),
                    (1, 0, 0),
                    "{name}, {what}: walks, estimates, DocValues matchers made"
                );
                assert_eq!(got, want, "{name}, {what}");
            }
        }
    }

    /// Issue #1951: `point_doc_values` holds the segments whose tree
    /// indexes the field, each with its own deletions: an id put again in a
    /// later segment has the later value only, a deleted id none, an id of
    /// a segment without the field none. Without DocValues, or without
    /// stored values, a reader gives none, nor does a segment's view.
    #[test]
    fn point_doc_values_hold_the_segments_with_a_tree() {
        let at = |lat: f64| Some(DataValue::Geo(GeoPoint::new(lat, 137.0)));
        let put = |id: u64, location: Option<DataValue>| Op::Put(id, "every".to_string(), location);
        let batches = || {
            vec![
                (0..5).map(|id| put(id, at(id as f64))).collect(),
                (5..10).map(|id| put(id, None)).collect(),
                (10..15).map(|id| put(id, at(id as f64))).collect(),
                vec![Op::Delete(2), put(12, at(50.0))],
            ]
        };
        let store = new_store(GeoOption::default(), batches());
        let (reader, views) = readers(&store);
        assert_eq!(views.len(), 4, "the premise: a segment per batch");
        let values = reader.point_doc_values("location").unwrap().unwrap();
        let lats = |values: &PointDocValues, id: u64| {
            let mut lats = Vec::new();
            values.for_each_live_value(id, |value| match value {
                DataValue::Geo(point) => lats.push(point.lat),
                other => panic!("{other:?}"),
            });
            lats
        };
        for (id, want) in [
            (0, vec![0.0]),
            (2, vec![]),
            (4, vec![4.0]),
            (7, vec![]),
            (12, vec![50.0]),
            (14, vec![14.0]),
            (99, vec![]),
        ] {
            assert_eq!(lats(&values, id), want, "id {id}");
        }
        assert_eq!(values.id_span(), Some((0, 14)));
        let spans: Vec<Option<(u64, u64)>> = views
            .iter()
            .map(|view| {
                view.point_doc_values("location")
                    .unwrap()
                    .unwrap()
                    .id_span()
            })
            .collect();
        assert_eq!(
            spans,
            vec![Some((0, 4)), None, Some((10, 14)), Some((12, 12))]
        );
        assert_eq!(
            lats(&views[2].point_doc_values("location").unwrap().unwrap(), 12),
            vec![] as Vec<f64>
        );
        assert!(
            reader
                .point_doc_values("body")
                .unwrap()
                .unwrap()
                .id_span()
                .is_none()
        );

        for option in [
            GeoOption::default().doc_values(false),
            GeoOption::default().stored(false),
        ] {
            let store = new_store(option, batches());
            let (reader, views) = readers(&store);
            assert!(reader.point_doc_values("location").unwrap().is_none());
            assert!(views[0].point_doc_values("location").unwrap().is_none());
        }
    }

    /// Issue #1951: the trees of a reader estimate the sum of their
    /// segments' points in a box, the points of deleted documents
    /// included, and so does each segment's view for its own.
    #[test]
    fn the_trees_of_a_reader_estimate_the_sum_of_their_segments() {
        let at = |lat: f64| Some(DataValue::Geo(GeoPoint::new(lat, 137.0)));
        let batches = vec![
            (0..40)
                .map(|id| Op::Put(id, "every".to_string(), at(id as f64)))
                .collect(),
            (40..70)
                .map(|id| Op::Put(id, "every".to_string(), at(id as f64)))
                .collect(),
            vec![Op::Delete(3), Op::Delete(45)],
        ];
        let store = new_store(GeoOption::default(), batches);
        let (reader, views) = readers(&store);
        let everything = |cell_min: &[f64], cell_max: &[f64]| {
            relate_box(cell_min, cell_max, [-90.0, -180.0], [90.0, 180.0])
        };
        let estimate = |reader: &dyn LexicalIndexReader| {
            reader
                .get_bkd_tree("location")
                .unwrap()
                .unwrap()
                .estimate_point_count(&everything)
                .unwrap()
        };
        assert_eq!(estimate(reader.as_ref()), Some(70));
        let per_segment: Vec<Option<u64>> = views[..2].iter().map(|view| estimate(view)).collect();
        assert_eq!(per_segment, vec![Some(40), Some(30)]);
    }

    /// Issue #1951: rounding can put a point one step of `f64` past the
    /// bounds of a cap while its haversine distance is within the radius
    /// (about 1 in 100 random caps has one on a latitude edge). The walk
    /// visits only the points in the bounds, so it leaves such a point out,
    /// and so does the check from DocValues.
    #[test]
    fn a_point_just_past_the_caps_bounds_matches_neither_way() {
        let center = GeoPoint::new(1.6995650638612858, -141.37016659746877);
        let radius = 161907.0649147622;
        let past = GeoPoint::new(0.2434998475739649, -141.37016659746877);
        let query = GeoDistanceQuery::new("location", center, radius);
        assert!(
            center.distance_to(&past) <= radius && !query.cap_bounds().contains(&past),
            "the premise: within the radius, past the bounds"
        );
        let batch = [(0, past), (1, center)]
            .into_iter()
            .map(|(id, point)| Op::Put(id, "every".to_string(), Some(DataValue::Geo(point))))
            .collect();
        let store = new_store(GeoOption::default(), vec![batch]);
        let (reader, _) = readers(&store);
        let found: Vec<u64> = query
            .find_matches(reader.as_ref())
            .unwrap()
            .iter()
            .map(|found| found.doc_id)
            .collect();
        assert_eq!(found, vec![1], "the walk");
        let (mut matcher, _) = query
            .doc_values_matcher_scorer(reader.as_ref(), 0, u64::MAX)
            .unwrap()
            .unwrap();
        let checked: Vec<bool> = (0..2)
            .map(|id| {
                assert_eq!(matcher.approximate_advance(id).unwrap(), id);
                matcher.matches().unwrap()
            })
            .collect();
        assert_eq!(checked, vec![false, true], "the check from DocValues");
    }

    /// Issue #1951: a merge copies a segment's points from its tree and
    /// writes its column from the stored values. Documents put while
    /// `location` was not stored keep their points but have no values once
    /// merged with documents put after `stored` was turned on, so the merged
    /// segment's column holds fewer points than its tree. A rare term AND a
    /// distance query then keeps the walk and finds every document, where
    /// a check from the column would miss the first ones.
    #[test]
    fn a_merged_segment_whose_column_lacks_points_keeps_the_tree() {
        let put = |ids: std::ops::Range<u64>| -> Vec<Op> {
            ids.map(|id| {
                let body = if id % 10 == 0 { "every rare" } else { "every" };
                let point = GeoPoint::new(37.5 + (id % 7) as f64 * 0.001, 137.5);
                Op::Put(id, body.to_string(), Some(DataValue::Geo(point)))
            })
            .collect()
        };
        let store = new_store(GeoOption::default().stored(false), vec![put(0..100)]);
        store
            .update_field_option("location", FieldOption::Geo(GeoOption::default()))
            .unwrap();
        for op in put(100..200) {
            if let Op::Put(id, body, Some(location)) = op {
                let doc = Document::builder()
                    .add_text("body", body)
                    .add_field("location", location);
                store.upsert_document(id, doc.build()).unwrap();
            }
        }
        store.commit().unwrap();
        store.optimize().unwrap();
        let (reader, views) = readers(&store);
        assert_eq!(views.len(), 1, "the premise: one merged segment");
        let values = reader.point_doc_values("location").unwrap().unwrap();
        assert!(
            !values.hold_the_trees_geo_points(),
            "the premise: the column lacks the first documents' points"
        );

        let query = term_and_distance("rare", 50_000.0, false);
        let oracle = term_and_distance("rare", 50_000.0, true);
        let (got, [walked, estimated, made, _]) = counted(|| count(&store, &query));
        assert!(estimated >= 1, "{estimated} estimates");
        assert_eq!((walked, made), (1, 0), "walks and DocValues matchers made");
        assert_eq!(got, 20);
        assert_eq!(got, count(&store, &oracle));
    }

    /// Issue #1951: the scorer of a Boolean query whose `Must` term matches
    /// nothing scores no document, so its distance clause neither walks its
    /// tree nor loads its column, though the term's cost of 0 is below any
    /// estimate. The matcher stops at the term.
    #[test]
    fn a_conjunction_with_a_must_clause_matching_nothing_neither_walks_nor_checks() {
        let store = lead_store(GeoOption::default());
        let query = term_and_distance("absent", 50_000.0, false);
        let (hits, [walked, _, made, _]) = counted(|| top_hits(&store, &query, 10));
        assert!(hits.is_empty());
        assert_eq!((walked, made), (0, 0), "walks and DocValues matchers made");
    }

    /// A walk that relates cells as `relate` does, and counts the points of
    /// the cells it takes in whole and those of the leaves it crosses.
    struct RelationCounting<'a> {
        relate: &'a dyn Fn(&[f64], &[f64]) -> CellRelation,
        inside: u64,
        crossed: u64,
    }

    impl IntersectVisitor for RelationCounting<'_> {
        fn compare(&self, cell: &AABB) -> CellRelation {
            (self.relate)(cell.min(), cell.max())
        }

        fn visit_inside(&mut self, _doc_id: u64) {
            self.inside += 1;
        }

        fn visit(&mut self, _doc_id: u64, _point: &[f64]) {
            self.crossed += 1;
        }
    }

    /// Issue #1951: on 20,000 random points across the antimeridian in one
    /// segment (about 40 leaves), the estimate of random boxes, polygons,
    /// polylines and circles, many across it too, counts
    /// every point of the cells a walk with the shape's relation takes in
    /// whole, and at least half and at most all of those of the leaves it
    /// crosses: a box's and a circle's over each of their longitude ranges,
    /// a polygon's as
    /// [`GeoPolygon::relate`] tells, a polyline's as its visitor's
    /// `relate`, which never takes a cell in whole. A polyline within a
    /// negative or NaN distance, which walks nothing, estimates nothing.
    #[test]
    fn each_shapes_estimate_lies_between_the_points_its_walk_takes_and_crosses() {
        let mut rng = Lcg(19_513);
        let batch = (0..20_000)
            .map(|id| {
                let lat = 30.0 + 15.0 * uniform(&mut rng);
                let point = GeoPoint::new(lat, wrapped(172.5 + 15.0 * uniform(&mut rng)));
                Op::Put(id, "every".to_string(), Some(DataValue::Geo(point)))
            })
            .collect();
        let store = new_store(GeoOption::default(), vec![batch]);
        let (reader, _) = readers(&store);
        let tree = reader.get_bkd_tree("location").unwrap().unwrap();
        let walk = |relate: &dyn Fn(&[f64], &[f64]) -> CellRelation| -> (u64, u64) {
            let mut visitor = RelationCounting {
                relate,
                inside: 0,
                crossed: 0,
            };
            tree.intersect(&mut visitor).unwrap();
            (visitor.inside, visitor.crossed)
        };
        let mut wrong = Vec::new();
        let mut seen = [(0_u64, 0_u64); 4];
        let (mut across, mut caps_across) = (0, 0);
        let mut check = |shape: usize, query: &dyn Query, inside: u64, crossed: u64| {
            let estimate = query
                .index_cost_estimate(reader.as_ref())
                .unwrap()
                .expect("an estimate");
            seen[shape].0 += inside;
            seen[shape].1 += crossed;
            if estimate < inside || estimate > inside + crossed || 2 * (estimate - inside) < crossed
            {
                wrong.push(format!(
                    "{}: estimate {estimate}, {inside} inside, {crossed} crossed",
                    query.description()
                ));
            }
        };
        for _ in 0..30 {
            let (lat, lon) = (
                31.0 + 6.0 * uniform(&mut rng),
                173.5 + 6.0 * uniform(&mut rng),
            );

            let (height, width) = (2.0 + 6.0 * uniform(&mut rng), 2.0 + 6.0 * uniform(&mut rng));
            let query = GeoBoundingBoxQuery::within_bounding_box(
                "location",
                lat,
                lon,
                lat + height,
                wrapped(lon + width),
            )
            .unwrap();
            across += usize::from(query.bounding_box().lon_ranges().len == 2);
            let (mut inside, mut crossed) = (0, 0);
            let bounding_box = query.bounding_box();
            for (min_lon, max_lon) in bounding_box.lon_ranges().iter() {
                let (min, max) = (
                    [bounding_box.min.lat, min_lon],
                    [bounding_box.max.lat, max_lon],
                );
                let (i, c) = walk(&|cell_min, cell_max| relate_box(cell_min, cell_max, min, max));
                inside += i;
                crossed += c;
            }
            check(0, &query, inside, crossed);

            let radius = 1.5 + 4.0 * uniform(&mut rng);
            let query = regular_polygon(&mut rng, lat, lon, radius);
            let (inside, crossed) = walk(&|min, max| query.polygon.relate(min, max));
            check(1, &query, inside, crossed);

            let distance = [5_000.0, 50_000.0][rng.below(2) as usize];
            let query = random_walk_polyline(&mut rng, lat, lon, distance);
            let visitor = GeoPolylineVisitor::new(&query.polyline, &query.bounds, query.distance_m);
            let (inside, crossed) = walk(&|min, max| visitor.relate(min, max));
            check(2, &query, inside, crossed);

            let radius = 100_000.0 + 400_000.0 * uniform(&mut rng);
            let query = GeoDistanceQuery::new("location", GeoPoint::new(lat, lon), radius);
            let bounds = query.cap_bounds();
            caps_across += usize::from(bounds.lon_ranges.len() == 2);
            let (mut inside, mut crossed) = (0, 0);
            for &(min_lon, max_lon) in &bounds.lon_ranges {
                let (min, max) = ([bounds.min_lat, min_lon], [bounds.max_lat, max_lon]);
                let (i, c) = walk(&|cell_min, cell_max| relate_box(cell_min, cell_max, min, max));
                inside += i;
                crossed += c;
            }
            check(3, &query, inside, crossed);
        }
        for distance in [-1.0, f64::NAN] {
            let query = random_walk_polyline(&mut rng, 37.0, 177.0, distance);
            let estimate = query.index_cost_estimate(reader.as_ref()).unwrap();
            if estimate != Some(0) {
                wrong.push(format!("{}: estimate {estimate:?}", query.description()));
            }
        }
        assert!(
            seen[0].0 > 0
                && seen[1].0 > 0
                && seen[3].0 > 0
                && seen.iter().all(|&(_, crossed)| crossed > 0)
                && across >= 5
                && caps_across >= 5,
            "the premise: points inside and crossed of the box, polygon, polyline and \
             circle: {seen:?}; {across} boxes and {caps_across} circles across the antimeridian"
        );
        assert!(
            wrong.is_empty(),
            "{} wrong: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }
}
