//! 3D geographical search functionality (ECEF Cartesian queries).
//!
//! This module is the 3D counterpart of [`super::geo`]: where the 2D module
//! reasons about WGS84 latitude / longitude pairs and uses Haversine
//! distance, the 3D module reasons about Earth-Centered Earth-Fixed (ECEF)
//! Cartesian points and uses straight-line Euclidean distance. ECEF is
//! the right primitive for true 3D queries (drone proximity, satellite
//! tracking, indoor 3D positioning) where altitude is a first-class
//! dimension and pole-wrap or date-line concerns disappear.
//!
//! # Implemented queries
//!
//! - [`Geo3dDistanceQuery`] — sphere-radius search: every doc whose stored
//!   ECEF point lies within `distance_m` meters of the query center.
//! - [`Geo3dBoundingBoxQuery`] — 3D axis-aligned box search: every doc
//!   whose stored ECEF point falls inside the closed `[min, max]` box.
//! - [`Geo3dNearestQuery`] — k-nearest-neighbour search: the `k` docs
//!   whose stored ECEF points lie closest to the query center, returned
//!   in distance-ascending order. Built on an expanding-radius loop on
//!   top of the same BKD `intersect` primitive.
//! - [`Geo3dPolylineQuery`] — every doc whose stored point lies within
//!   `distance_m` meters of the straight segments of a [`Geo3dPolyline`]
//!   (Issue #1596).
//! - [`Geo3dPolygonQuery`] — every doc whose stored point's direction from
//!   the center is inside a [`Geo3dPolygon`] on the surface, whatever its
//!   height (Issue #1761).
//!
//! # How sphere queries reach the BKD
//!
//! [`Geo3dDistanceQuery::find_matches`] grabs the per-field
//! [`BKDTree`](crate::lexical::index::structures::bkd_tree::BKDTree) from
//! the reader and runs `tree.intersect(&mut SphereVisitor)`. The visitor's
//! [`compare`](IntersectVisitor::compare) implementation classifies each
//! cell as Inside / Outside / Crosses by comparing the cell's nearest /
//! farthest squared distance to the sphere's center against `radius²`,
//! enabling the BKD reader to skip whole subtrees that cannot intersect
//! the sphere.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::data::GeoEcefPoint;
use crate::error::Result;
use crate::lexical::index::structures::aabb::AABB;
use crate::lexical::index::structures::visitor::{CellRelation, IntersectVisitor, value_in_range};
use crate::lexical::query::geo::ScoresByDoc;
use crate::lexical::query::geo_doc_values::{
    PointCheck, checked_from_doc_values, closer, related_estimate,
};
use crate::lexical::query::matcher::{Matcher, PreComputedMatcher};
use crate::lexical::query::planar_polygon::{PlanarPolygon, PlanarTolerance};
use crate::lexical::query::polyline_tree::{PolylineTree, Volume};
use crate::lexical::query::scorer::{ConstantScorer, Scorer};
use crate::lexical::query::{ClauseMatcher, MatcherScorer, Query, made_together};
use crate::lexical::reader::LexicalIndexReader;

/// A 3D distance (sphere) query against an ECEF-typed field.
///
/// Matches every document whose stored [`GeoEcefPoint`] lies within
/// `distance_m` meters of `center`. Distance is straight-line Euclidean in
/// ECEF space; a `distance_m` of 1000 means "within 1 km of `center`",
/// regardless of latitude or altitude.
///
/// Scoring follows the same shape as the 2D
/// [`GeoDistanceQuery`](super::geo::GeoDistanceQuery): score is
/// `1.0 - distance / radius`, clamped to `[0, 1]`, computed from every
/// matched point's real coordinates, so the result order and the scores
/// do not depend on how the BKD tree happens to be split (#1594).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Geo3dDistanceQuery {
    /// Field containing 3D ECEF coordinates.
    field: String,
    /// Center point of the search sphere.
    center: GeoEcefPoint,
    /// Maximum distance from `center` in meters (sphere radius).
    distance_m: f64,
    /// Boost factor applied to the final score.
    boost: f32,
}

impl Geo3dDistanceQuery {
    /// Construct a new query.
    ///
    /// `distance_m` is interpreted as straight-line distance in ECEF meters
    /// and represents the maximum distance from `center` (i.e. the search
    /// sphere's radius). Negative or zero values produce a query that matches
    /// no documents (see [`Geo3dDistanceQuery::is_empty`]).
    pub fn new<F: Into<String>>(field: F, center: GeoEcefPoint, distance_m: f64) -> Self {
        Self {
            field: field.into(),
            center,
            distance_m,
            boost: 1.0,
        }
    }

    /// Set the boost factor applied to every match's score.
    pub fn with_boost(mut self, boost: f32) -> Self {
        self.boost = boost;
        self
    }

    /// Field name this query targets.
    pub fn field(&self) -> &str {
        &self.field
    }

    /// Search center.
    pub fn center(&self) -> GeoEcefPoint {
        self.center
    }

    /// Maximum distance from `center` in meters (sphere radius).
    pub fn distance_m(&self) -> f64 {
        self.distance_m
    }

    /// Run the query against `reader` and return the matches sorted by
    /// distance ascending (closest first).
    pub fn find_matches(&self, reader: &dyn LexicalIndexReader) -> Result<Vec<Geo3dMatch>> {
        let Some(bkd) = reader.get_bkd_tree(&self.field)? else {
            return Ok(Vec::new());
        };

        let mut visitor = SphereVisitor::new(self.center, self.distance_m);
        bkd.intersect(&mut visitor)?;
        Ok(scored_matches(visitor.hits, self.distance_m))
    }
}

/// The matches of `hits` within `radius`: each scored `1 - distance /
/// radius`, clamped to `[0, 1]` (`0` for a radius of 0 or less), the
/// closest one per document only, sorted by distance ascending. Shared by
/// [`Geo3dDistanceQuery`] and [`Geo3dPolylineQuery`].
fn scored_matches(hits: Vec<SphereHit>, radius: f64) -> Vec<Geo3dMatch> {
    let mut matches: Vec<Geo3dMatch> = hits
        .into_iter()
        .map(|hit| {
            let distance = hit.distance_sq.sqrt();
            Geo3dMatch {
                doc_id: hit.doc_id,
                distance_m: distance,
                score: sphere_score(distance, radius),
            }
        })
        .collect();

    // Multi-segment readers and multi-valued fields can produce duplicates;
    // keep the closest.
    matches.sort_by(|a, b| {
        a.doc_id
            .cmp(&b.doc_id)
            .then_with(|| a.distance_m.total_cmp(&b.distance_m))
    });
    matches.dedup_by_key(|m| m.doc_id);
    // Final order: distance ascending.
    matches.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    matches
}

/// The score of a match at `distance` metres of a query reaching `radius`
/// metres, before the boost: `1 - distance / radius`, clamped to `[0, 1]`,
/// and `0` for a radius of 0 or less or NaN, as a 2-D
/// [`GeoDistanceQuery`](super::geo::GeoDistanceQuery)'s. Shared by the walks
/// of [`Geo3dDistanceQuery`] and [`Geo3dPolylineQuery`] and their checks
/// from DocValues (Issue #1951), so that both give the same bits. A NaN
/// radius scored NaN before, which the walk's bound of the scores, the
/// largest that is not NaN, did not cover, while the check's bound of 1
/// does.
fn sphere_score(distance: f64, radius: f64) -> f32 {
    if radius.is_nan() || radius <= 0.0 {
        0.0
    } else {
        (1.0 - distance / radius).clamp(0.0, 1.0) as f32
    }
}

/// A document matched by a [`Geo3dDistanceQuery`], with its distance to
/// the query center and a `[0, 1]` relevance score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Geo3dMatch {
    /// Document id.
    pub doc_id: u64,
    /// Straight-line distance to the query center in meters.
    pub distance_m: f64,
    /// Final relevance score in `[0, 1]`, before the query's boost is
    /// applied by the [`Scorer`].
    pub score: f32,
}

/// `IntersectVisitor` that collects every doc whose stored point lies
/// within a sphere of radius `distance_m` centered at `center`, with its
/// squared distance to the center.
///
/// `compare` prunes cells with [`AABB::min_distance_sq_to_point`] in
/// squared-distance space (no `sqrt`) and never returns
/// [`CellRelation::Inside`]: the `Inside` path reports doc ids via
/// `visit_inside` **without** coordinates, and the query scores and
/// ranks by distance. Before #1594 a cell whose farthest corner lay
/// within the sphere was reported `Inside` and every point under it got
/// distance `0.0` and score `1.0`, ranking it above closer points and
/// making a document's score depend on the segment's BKD layout.
/// Returning `Crosses` for a contained cell costs decoding its points,
/// never correctness (same pattern as the 2D `GeoBoxPointsVisitor` and
/// [`NearestVisitor`]).
struct SphereVisitor {
    center: [f64; 3],
    radius_sq: f64,
    hits: Vec<SphereHit>,
}

#[derive(Debug, Clone, Copy)]
struct SphereHit {
    doc_id: u64,
    /// Squared distance from `center` to the doc's stored point.
    distance_sq: f64,
}

impl SphereVisitor {
    fn new(center: GeoEcefPoint, radius: f64) -> Self {
        Self {
            center: [center.x, center.y, center.z],
            radius_sq: floored_radius(radius).1,
            hits: Vec::new(),
        }
    }
}

/// A query's distance as its walk takes it, floored at 0 (a negative or a
/// NaN distance is 0), and its square: the walks of [`Geo3dDistanceQuery`]
/// and [`Geo3dPolylineQuery`] and their checks from DocValues and
/// estimates (Issue #1951) take the same.
fn floored_radius(radius: f64) -> (f64, f64) {
    let floored = radius.max(0.0);
    (floored, floored * floored)
}

impl IntersectVisitor for SphereVisitor {
    fn compare(&self, cell: &AABB) -> CellRelation {
        debug_assert_eq!(cell.num_dims(), 3, "SphereVisitor expects a 3D BKD");
        let min_d_sq = cell.min_distance_sq_to_point(&self.center);
        if min_d_sq > self.radius_sq {
            return CellRelation::Outside;
        }
        // Always Crosses, even for a cell entirely within the sphere:
        // the query needs the per-point distance the Inside path
        // withholds (see the type-level note).
        CellRelation::Crosses
    }

    fn visit_inside(&mut self, _doc_id: u64) {
        // Unreachable in practice — `compare` never returns Inside — but
        // if a future BKD impl chooses to call this we ignore the hit (we
        // have no coordinates to score it with).
    }

    fn visit(&mut self, doc_id: u64, point: &[f64]) {
        debug_assert_eq!(point.len(), 3, "SphereVisitor expects a 3D BKD");
        let dx = point[0] - self.center[0];
        let dy = point[1] - self.center[1];
        let dz = point[2] - self.center[2];
        let d_sq = dx * dx + dy * dy + dz * dz;
        if d_sq <= self.radius_sq {
            self.hits.push(SphereHit {
                doc_id,
                distance_sq: d_sq,
            });
        }
    }
}

/// Matcher for [`Geo3dDistanceQuery`]. Iterates over the matches in
/// distance-ascending order (mirrors [`super::geo::GeoMatcher`]).
#[derive(Debug)]
pub struct Geo3dMatcher {
    matches: Vec<Geo3dMatch>,
    cursor: usize,
}

impl Geo3dMatcher {
    /// Wrap a match list, re-sorting it into ascending document-id order.
    ///
    /// [`Geo3dDistanceQuery::find_matches`] produces distance-ascending
    /// lists for ranking, but `Matcher` iteration order is a trait
    /// contract — boolean conjunction / disjunction drivers interleave
    /// `skip_to` calls and assume monotonically increasing doc ids.
    /// Distance ranking stays with [`Geo3dScorer`], which looks scores up
    /// by doc id.
    pub fn new(mut matches: Vec<Geo3dMatch>) -> Self {
        matches.sort_by_key(|m| m.doc_id);
        Self { matches, cursor: 0 }
    }
}

impl Matcher for Geo3dMatcher {
    fn doc_id(&self) -> u64 {
        if self.cursor >= self.matches.len() {
            u64::MAX
        } else {
            self.matches[self.cursor].doc_id
        }
    }

    fn next(&mut self) -> Result<bool> {
        self.cursor += 1;
        if self.cursor < self.matches.len() {
            Ok(true)
        } else {
            self.cursor = self.matches.len();
            Ok(false)
        }
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        // Forward scan for the first doc id >= target; valid because
        // `Geo3dMatcher::new` sorts matches by ascending doc id.
        while self.cursor < self.matches.len() {
            if self.matches[self.cursor].doc_id >= target {
                return Ok(true);
            }
            self.cursor += 1;
        }
        Ok(false)
    }

    fn cost(&self) -> u64 {
        self.matches.len() as u64
    }

    fn is_exhausted(&self) -> bool {
        self.cursor >= self.matches.len()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Scorer for [`Geo3dDistanceQuery`]. Looks up the precomputed score
/// per doc id and applies the query's boost.
#[derive(Debug)]
pub struct Geo3dScorer {
    /// The scores by document, and the largest, found once when the scorer
    /// is built (Issue #1802): the search loop asks for
    /// [`Scorer::max_score`] at each document once the collector has a
    /// score floor (Issue #1855).
    doc_scores: ScoresByDoc,
    boost: f32,
}

impl Geo3dScorer {
    /// Build a scorer from the matches returned by
    /// [`Geo3dDistanceQuery::find_matches`].
    pub fn new(matches: Vec<Geo3dMatch>, boost: f32) -> Self {
        Self {
            doc_scores: ScoresByDoc::new(matches.into_iter().map(|m| (m.doc_id, m.score))),
            boost,
        }
    }
}

impl Scorer for Geo3dScorer {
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
        "Geo3dScorer"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Query for Geo3dDistanceQuery {
    fn field(&self) -> Option<&str> {
        Some(&self.field)
    }

    fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
        Ok(Box::new(Geo3dMatcher::new(self.find_matches(reader)?)))
    }

    fn scorer(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
        Ok(Box::new(Geo3dScorer::new(
            self.find_matches(reader)?,
            self.boost,
        )))
    }

    fn matcher_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
    ) -> Result<(Box<dyn Matcher>, Box<dyn Scorer>)> {
        // Run the BKD sphere traversal once and share it (#996);
        // ranking is identical to building matcher and scorer
        // independently.
        let matches = self.find_matches(reader)?;
        Ok((
            Box::new(Geo3dMatcher::new(matches.clone())),
            Box::new(Geo3dScorer::new(matches, self.boost)),
        ))
    }

    /// Both from one candidate scan, as [`matcher_scorer`](Query::matcher_scorer)
    /// makes them.
    fn clause_matcher(
        &self,
        reader: &dyn LexicalIndexReader,
        _two_phase: bool,
    ) -> Result<ClauseMatcher> {
        made_together(self, reader)
    }

    /// The points within the sphere, those of the cells inside it whole,
    /// which the walk of [`find_matches`](Self::find_matches) measures one
    /// by one (Issue #1951).
    fn index_cost_estimate(&self, reader: &dyn LexicalIndexReader) -> Result<Option<u64>> {
        let center = [self.center.x, self.center.y, self.center.z];
        let (_, radius_sq) = floored_radius(self.distance_m);
        related_estimate(reader, &self.field, ECEF_DIMENSIONS, &|min, max| {
            sphere_relation(min, max, &center, radius_sq)
        })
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
    ) -> Result<Option<MatcherScorer>> {
        checked_from_doc_values(
            reader,
            &self.field,
            lead_cost,
            index_estimate,
            self.boost,
            1.0,
            || SphereCheck {
                center: self.center,
                radius_sq: floored_radius(self.distance_m).1,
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
            "Geo3dDistanceQuery(field: {}, center: {:?}, distance: {}m)",
            self.field, self.center, self.distance_m
        )
    }

    fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
        Ok(self.distance_m <= 0.0)
    }

    fn cost(&self, reader: &dyn LexicalIndexReader) -> Result<u64> {
        // Same shape as 2D GeoDistanceQuery::cost — moderate.
        let doc_count = reader.doc_count();
        Ok(doc_count.saturating_mul(2))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn cache_key(&self) -> Option<String> {
        // Field + center + radius determine the matched set; boost is
        // score-only and excluded.
        Some(format!(
            "geo3ddist|{:?}|{:?}|{:?}",
            self.field, self.center, self.distance_m
        ))
    }
}

/// How much farther than the query's distance a cell may be and still be
/// visited, in metres: rounding in ECEF coordinates of millions of metres is
/// about a nanometre, so no point at the distance is pruned.
const CELL_SLACK_M: f64 = 1e-6;

/// The part of the slack of a [`Geo3dPolyline`]'s tree that grows with the
/// largest coordinate involved (Issue #1783): the clipping and the distance
/// to a segment round by a few ulps of their coordinates (an ulp is about
/// 2.2e-16 of them), so beyond about 1e9 metres [`CELL_SLACK_M`] alone is
/// too small; 1e-14 is some 45 ulps.
const RELATIVE_SLACK: f64 = 1e-14;

/// A polyline of ECEF points joined in order by straight segments, for
/// [`Geo3dPolylineQuery`] (Issue #1596).
///
/// The distance from a point to the polyline is the Euclidean distance to
/// its closest segment, as [`Geo3dDistanceQuery`]'s to its center. A segment
/// is a chord: between two points on the surface it runs below it, by about
/// `L² / 8R` midway for a segment of length `L` (196 m for 100 km, about
/// 20 km for 1,000 km). A single vertex is a point, and repeated vertices
/// are fine: a segment of length 0 is its point.
///
/// The segments are kept in a tree of boxes when the polyline is built
/// (Issue #1783): a cell of the BKD tests only the segments of the boxes
/// near it, and a point measures its distance by branch and bound, nearest
/// boxes first, so that a polyline of many vertices measures few of them.
/// The results are exactly those of measuring every segment.
#[derive(Debug, Clone, PartialEq)]
pub struct Geo3dPolyline {
    /// The vertices as given.
    vertices: Vec<GeoEcefPoint>,
    /// The segments' boxes, in a tree; a single vertex is one segment of
    /// length 0. Shared, so that cloning a query does not copy it.
    tree: Arc<PolylineTree<SegmentBox>>,
    /// The largest absolute coordinate of a vertex, for the slack of the
    /// tree ([`RELATIVE_SLACK`]).
    scale: f64,
}

/// The box of the ends of a segment of a [`Geo3dPolyline`], or of the
/// segments below a node of its tree.
#[derive(Debug, Clone, PartialEq)]
struct SegmentBox {
    low: [f64; 3],
    high: [f64; 3],
}

impl SegmentBox {
    fn of(a: &GeoEcefPoint, b: &GeoEcefPoint) -> Self {
        SegmentBox {
            low: [a.x.min(b.x), a.y.min(b.y), a.z.min(b.z)],
            high: [a.x.max(b.x), a.y.max(b.y), a.z.max(b.z)],
        }
    }

    /// Whether the box is apart from the box from `low` to `high` by more
    /// than `slack` on an axis: then the clipping of [`segment_meets_box`]
    /// rejects every segment in it (closer than that, by rounding, it may
    /// not).
    fn far_from_box(&self, low: &[f64; 3], high: &[f64; 3], slack: f64) -> bool {
        (0..3).any(|dim| self.low[dim] > high[dim] + slack || self.high[dim] < low[dim] - slack)
    }

    /// A lower bound of the squared distance from `point` to a segment in
    /// the box: the distance to the box, less `slack` for the rounding of
    /// [`segment_distance_sq`], squared.
    fn lower_bound_sq(&self, point: &[f64], slack: f64) -> f64 {
        let mut sum = 0.0;
        for dim in 0..3 {
            let gap = (self.low[dim] - point[dim])
                .max(point[dim] - self.high[dim])
                .max(0.0);
            sum += gap * gap;
        }
        let gap = sum.sqrt() - slack;
        if gap > 0.0 { gap * gap } else { 0.0 }
    }
}

impl Volume for SegmentBox {
    fn union(&self, other: &Self) -> Self {
        SegmentBox {
            low: [
                self.low[0].min(other.low[0]),
                self.low[1].min(other.low[1]),
                self.low[2].min(other.low[2]),
            ],
            high: [
                self.high[0].max(other.high[0]),
                self.high[1].max(other.high[1]),
                self.high[2].max(other.high[2]),
            ],
        }
    }
}

impl Geo3dPolyline {
    /// Create a polyline through `vertices`, in order.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError)
    /// if there is no vertex, or a coordinate is NaN or infinite.
    pub fn new(vertices: Vec<GeoEcefPoint>) -> Result<Self> {
        if vertices.is_empty() {
            return Err(crate::error::LaurusError::invalid_argument(
                "a polyline needs at least one vertex".to_string(),
            ));
        }
        for (i, vertex) in vertices.iter().enumerate() {
            if !(vertex.x.is_finite() && vertex.y.is_finite() && vertex.z.is_finite()) {
                return Err(crate::error::LaurusError::invalid_argument(format!(
                    "vertex {i} of the polyline has a coordinate that is not finite: \
                     ({}, {}, {})",
                    vertex.x, vertex.y, vertex.z
                )));
            }
        }
        let boxes: Vec<SegmentBox> = if let [vertex] = vertices.as_slice() {
            vec![SegmentBox::of(vertex, vertex)]
        } else {
            vertices
                .windows(2)
                .map(|edge| SegmentBox::of(&edge[0], &edge[1]))
                .collect()
        };
        let scale = vertices
            .iter()
            .flat_map(|vertex| [vertex.x.abs(), vertex.y.abs(), vertex.z.abs()])
            .fold(0.0, f64::max);
        Ok(Geo3dPolyline {
            vertices,
            tree: Arc::new(PolylineTree::new(&boxes)),
            scale,
        })
    }

    /// The slack of the tree for a cell or a point whose coordinates are
    /// `coordinates`: [`CELL_SLACK_M`], and [`RELATIVE_SLACK`] of the
    /// largest coordinate of them and of the vertices (infinite for an
    /// infinite coordinate, so that nothing is ruled out).
    fn slack(&self, coordinates: &[f64]) -> f64 {
        let largest = coordinates
            .iter()
            .map(|c| c.abs())
            .fold(self.scale, f64::max);
        CELL_SLACK_M + RELATIVE_SLACK * largest
    }

    /// The vertices, in order.
    pub fn vertices(&self) -> &[GeoEcefPoint] {
        &self.vertices
    }

    /// The `index`-th segment: from vertex `index` to the next, or the
    /// single vertex twice.
    fn segment(&self, index: usize) -> (&GeoEcefPoint, &GeoEcefPoint) {
        match self.vertices.as_slice() {
            [vertex] => (vertex, vertex),
            vertices => (&vertices[index], &vertices[index + 1]),
        }
    }

    /// The Euclidean distance in metres from `point` to the polyline. For a
    /// single vertex it is the distance [`Geo3dDistanceQuery`] measures.
    pub fn distance_to(&self, point: &GeoEcefPoint) -> f64 {
        self.distance_sq_to(&[point.x, point.y, point.z]).sqrt()
    }

    /// The squared distance from `point` to the polyline: the smallest
    /// over every segment, a NaN distance (from a NaN or an infinite
    /// coordinate) skipped as `f64::min` skips it, and infinite when every
    /// distance is NaN. A single vertex measures with [`point_distance_sq`],
    /// as [`Geo3dDistanceQuery`] does.
    fn distance_sq_to(&self, point: &[f64]) -> f64 {
        if let [vertex] = self.vertices.as_slice() {
            return point_distance_sq(point, vertex);
        }
        self.segments_within(point, f64::INFINITY)
            .unwrap_or(f64::INFINITY)
    }

    /// The squared distance from `point` to the polyline when it is at most
    /// `radius_sq`, `None` otherwise; then it is exactly
    /// [`distance_sq_to`](Self::distance_sq_to).
    fn distance_sq_within(&self, point: &[f64], radius_sq: f64) -> Option<f64> {
        if let [vertex] = self.vertices.as_slice() {
            let distance_sq = point_distance_sq(point, vertex);
            return (distance_sq <= radius_sq).then_some(distance_sq);
        }
        self.segments_within(point, radius_sq)
    }

    /// The smallest squared distance from `point` to a segment, when it is
    /// at most `radius_sq`, through the tree; a NaN distance counts as
    /// infinite.
    fn segments_within(&self, point: &[f64], radius_sq: f64) -> Option<f64> {
        let slack = self.slack(point);
        self.tree.nearest(
            |volume| volume.lower_bound_sq(point, slack),
            |index| {
                let (a, b) = self.segment(index);
                let distance_sq = segment_distance_sq(point, a, b);
                if distance_sq.is_nan() {
                    f64::INFINITY
                } else {
                    distance_sq
                }
            },
            radius_sq,
        )
    }

    /// Whether a segment comes within `distance_m` of `cell`, by clipping
    /// it to the cell widened by `distance_m` (and [`CELL_SLACK_M`]) on
    /// every side. The widened box holds every point within the distance of
    /// the cell, so this never misses one; it only gives up pruning near
    /// the cell's corners, where the box reaches farther than the distance.
    /// The segments of a node of the tree whose box is away from the
    /// widened cell are not clipped.
    fn meets_cell(&self, cell: &AABB, distance_m: f64) -> bool {
        self.meets_box(cell.min(), cell.max(), distance_m)
    }

    /// [`meets_cell`](Self::meets_cell) for the cell from `min` to `max`, of
    /// three dimensions, as a walk and an estimate of the points it visits
    /// (Issue #1951) relate cells.
    fn meets_box(&self, min: &[f64], max: &[f64], distance_m: f64) -> bool {
        let reach = distance_m + CELL_SLACK_M;
        let low = [min[0] - reach, min[1] - reach, min[2] - reach];
        let high = [max[0] + reach, max[1] + reach, max[2] + reach];
        let slack = self.slack(&[low[0], low[1], low[2], high[0], high[1], high[2]]);
        self.tree.any(
            |volume| volume.far_from_box(&low, &high, slack),
            |index| {
                let (a, b) = self.segment(index);
                segment_meets_box(a, b, &low, &high)
            },
        )
    }
}

/// The squared distance from `point` to `vertex`, summed in the order of
/// `SphereVisitor::visit`, so that a single vertex measures exactly what
/// [`Geo3dDistanceQuery`] does.
fn point_distance_sq(point: &[f64], vertex: &GeoEcefPoint) -> f64 {
    let dx = point[0] - vertex.x;
    let dy = point[1] - vertex.y;
    let dz = point[2] - vertex.z;
    dx * dx + dy * dy + dz * dz
}

/// The squared distance from `point` to the segment from `a` to `b`.
fn segment_distance_sq(point: &[f64], a: &GeoEcefPoint, b: &GeoEcefPoint) -> f64 {
    let ab = [b.x - a.x, b.y - a.y, b.z - a.z];
    let length_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    if length_sq == 0.0 {
        return point_distance_sq(point, a);
    }
    let ap = [point[0] - a.x, point[1] - a.y, point[2] - a.z];
    let t = ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / length_sq).clamp(0.0, 1.0);
    let closest = GeoEcefPoint::new(a.x + t * ab[0], a.y + t * ab[1], a.z + t * ab[2]);
    point_distance_sq(point, &closest)
}

/// Whether the segment from `a` to `b` meets the closed box from `low` to
/// `high`, by clipping it to the box (Liang-Barsky); a segment of length 0
/// meets it when its point is inside.
fn segment_meets_box(a: &GeoEcefPoint, b: &GeoEcefPoint, low: &[f64; 3], high: &[f64; 3]) -> bool {
    let (start, end) = ([a.x, a.y, a.z], [b.x, b.y, b.z]);
    let (mut enter, mut leave) = (0.0_f64, 1.0_f64);
    for dim in 0..3 {
        let d = end[dim] - start[dim];
        for (p, q) in [(-d, start[dim] - low[dim]), (d, high[dim] - start[dim])] {
            if p == 0.0 {
                if q < 0.0 {
                    return false;
                }
            } else {
                let t = q / p;
                if p < 0.0 {
                    if t > leave {
                        return false;
                    }
                    enter = enter.max(t);
                } else {
                    if t < enter {
                        return false;
                    }
                    leave = leave.min(t);
                }
            }
        }
    }
    true
}

/// [`IntersectVisitor`] collecting the points within a distance of a
/// [`Geo3dPolyline`], with their squared distances. The score needs every
/// point's distance, so `compare` never returns [`CellRelation::Inside`],
/// as [`SphereVisitor`] does not.
struct Geo3dPolylineVisitor<'a> {
    polyline: &'a Geo3dPolyline,
    distance_m: f64,
    radius_sq: f64,
    hits: Vec<SphereHit>,
    /// How many points were tested one by one, for the pruning test.
    #[cfg(test)]
    visited: usize,
}

impl<'a> Geo3dPolylineVisitor<'a> {
    /// A visitor for the points within `radius` of `polyline`; a negative
    /// radius is 0, as in [`SphereVisitor`].
    fn new(polyline: &'a Geo3dPolyline, radius: f64) -> Self {
        let (distance_m, radius_sq) = floored_radius(radius);
        Geo3dPolylineVisitor {
            polyline,
            distance_m,
            radius_sq,
            hits: Vec::new(),
            #[cfg(test)]
            visited: 0,
        }
    }
}

impl IntersectVisitor for Geo3dPolylineVisitor<'_> {
    fn compare(&self, cell: &AABB) -> CellRelation {
        debug_assert_eq!(cell.num_dims(), 3, "Geo3dPolylineVisitor expects a 3D BKD");
        if self.polyline.meets_cell(cell, self.distance_m) {
            // Never Inside: the score needs each point's distance.
            CellRelation::Crosses
        } else {
            CellRelation::Outside
        }
    }

    fn visit_inside(&mut self, _doc_id: u64) {
        // Unreachable: `compare` never returns Inside, and a doc id alone
        // has no distance to score by.
    }

    fn visit(&mut self, doc_id: u64, point: &[f64]) {
        debug_assert_eq!(point.len(), 3, "Geo3dPolylineVisitor expects a 3D BKD");
        #[cfg(test)]
        {
            self.visited += 1;
        }
        if let Some(distance_sq) = self.polyline.distance_sq_within(point, self.radius_sq) {
            self.hits.push(SphereHit {
                doc_id,
                distance_sq,
            });
        }
    }
}

/// A query for the documents with a point of a `Geo3d` field within a
/// distance of a [`Geo3dPolyline`] (Issue #1596): a flight path, a tunnel,
/// a cable.
///
/// The distance is Euclidean in ECEF, as [`Geo3dDistanceQuery`]'s, and the
/// score is the same: `1 - d / distance_m`, clamped to `[0, 1]`, `d` being
/// the distance of the document's closest point to the polyline. A single
/// vertex finds the documents, and gives the scores, that
/// [`Geo3dDistanceQuery`] does. Like the other 3D queries, it reads the
/// field's BKD only, so a field indexed with `indexed: false` matches
/// nothing. The polyline's tree of segments (see [`Geo3dPolyline`]) keeps
/// the cost of a point or a cell growing with the segments near it, not
/// with all of them.
///
/// # Example
///
/// ```rust
/// use laurus::lexical::query::{Geo3dPolyline, Geo3dPolylineQuery};
/// use laurus::util::ecef::wgs84_to_ecef;
///
/// // Within 500 m of a flight path at 1,000 m.
/// let path = Geo3dPolyline::new(vec![
///     wgs84_to_ecef(35.0, 139.0, 1_000.0),
///     wgs84_to_ecef(35.4, 139.6, 1_000.0),
/// ])
/// .unwrap();
/// let query = Geo3dPolylineQuery::new("position", path, 500.0);
/// ```
#[derive(Debug, Clone)]
pub struct Geo3dPolylineQuery {
    /// Field containing 3D ECEF coordinates.
    field: String,
    /// The polyline, shared with its check from DocValues (Issue #1951).
    polyline: Arc<Geo3dPolyline>,
    /// The maximum distance from the polyline, in metres.
    distance_m: f64,
    /// Boost factor applied to the final score.
    boost: f32,
}

impl Geo3dPolylineQuery {
    /// Create a query for the points within `distance_m` metres of
    /// `polyline`. A distance of 0 or less is reported empty by
    /// [`is_empty`](Query::is_empty), as for [`Geo3dDistanceQuery`].
    pub fn new<F: Into<String>>(field: F, polyline: Geo3dPolyline, distance_m: f64) -> Self {
        Geo3dPolylineQuery {
            field: field.into(),
            polyline: Arc::new(polyline),
            distance_m,
            boost: 1.0,
        }
    }

    /// Set the boost factor applied to every match's score.
    pub fn with_boost(mut self, boost: f32) -> Self {
        self.boost = boost;
        self
    }

    /// Field name this query targets.
    pub fn field(&self) -> &str {
        &self.field
    }

    /// The polyline.
    pub fn polyline(&self) -> &Geo3dPolyline {
        &self.polyline
    }

    /// The maximum distance from the polyline, in metres.
    pub fn distance_m(&self) -> f64 {
        self.distance_m
    }

    /// Run the query against `reader` and return the matches, each document
    /// once with its closest point, sorted by distance ascending.
    pub fn find_matches(&self, reader: &dyn LexicalIndexReader) -> Result<Vec<Geo3dMatch>> {
        let Some(bkd) = reader.get_bkd_tree(&self.field)? else {
            return Ok(Vec::new());
        };

        let mut visitor = Geo3dPolylineVisitor::new(&self.polyline, self.distance_m);
        bkd.intersect(&mut visitor)?;
        Ok(scored_matches(visitor.hits, self.distance_m))
    }
}

impl Query for Geo3dPolylineQuery {
    fn field(&self) -> Option<&str> {
        Some(&self.field)
    }

    fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
        Ok(Box::new(Geo3dMatcher::new(self.find_matches(reader)?)))
    }

    fn scorer(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
        Ok(Box::new(Geo3dScorer::new(
            self.find_matches(reader)?,
            self.boost,
        )))
    }

    fn matcher_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
    ) -> Result<(Box<dyn Matcher>, Box<dyn Scorer>)> {
        // One traversal for both, as `Geo3dDistanceQuery` does (#996).
        let matches = self.find_matches(reader)?;
        Ok((
            Box::new(Geo3dMatcher::new(matches.clone())),
            Box::new(Geo3dScorer::new(matches, self.boost)),
        ))
    }

    /// Both from one candidate scan, as [`matcher_scorer`](Query::matcher_scorer)
    /// makes them.
    fn clause_matcher(
        &self,
        reader: &dyn LexicalIndexReader,
        _two_phase: bool,
    ) -> Result<ClauseMatcher> {
        made_together(self, reader)
    }

    /// The points of the leaves whose cells a segment of the polyline comes
    /// within the distance of, which the walk of
    /// [`find_matches`](Self::find_matches) measures one by one (Issue
    /// #1951): it takes no cell whole.
    fn index_cost_estimate(&self, reader: &dyn LexicalIndexReader) -> Result<Option<u64>> {
        let (distance_m, _) = floored_radius(self.distance_m);
        related_estimate(reader, &self.field, ECEF_DIMENSIONS, &|min, max| {
            if self.polyline.meets_box(min, max, distance_m) {
                CellRelation::Crosses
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
    ) -> Result<Option<MatcherScorer>> {
        checked_from_doc_values(
            reader,
            &self.field,
            lead_cost,
            index_estimate,
            self.boost,
            1.0,
            || Polyline3dCheck {
                polyline: Arc::clone(&self.polyline),
                radius_sq: floored_radius(self.distance_m).1,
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
            "Geo3dPolylineQuery(field: {}, vertices: {:?}, distance: {}m)",
            self.field, self.polyline.vertices, self.distance_m
        )
    }

    fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
        Ok(self.distance_m <= 0.0)
    }

    fn cost(&self, reader: &dyn LexicalIndexReader) -> Result<u64> {
        // The same shape as `Geo3dDistanceQuery::cost`.
        Ok(reader.doc_count().saturating_mul(2))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn cache_key(&self) -> Option<String> {
        // Field, vertices and distance determine the matched set; the boost
        // is score-only and excluded.
        Some(format!(
            "geo3dpolyline|{:?}|{:?}|{:?}",
            self.field, self.polyline.vertices, self.distance_m
        ))
    }
}

/// How near an edge a point is on it, in the units of a [`Geo3dPolygon`]'s
/// tangent plane: 0.1 mm on a sphere of the Earth's mean radius, as the
/// `Geo` polygon's tolerance. A unit of the plane is a radian at the center
/// direction and less away from it, so that on the surface the tolerance is
/// about 0.1 mm near the center direction and less farther out.
const ON_EDGE_TANGENT: f64 = 1e-4 / 6_371_000.0;

/// The tolerance of a [`Geo3dPolygon`]'s tangent plane: [`ON_EDGE_TANGENT`].
#[derive(Debug, Clone, Copy, PartialEq)]
struct Gnomonic;

impl PlanarTolerance for Gnomonic {
    const ON_EDGE: f64 = ON_EDGE_TANGENT;
}

/// The least cosine of a [`Geo3dPolygon`]'s vertex from its center
/// direction: about 89.994 degrees, some 640 m on the surface short of a
/// right angle, as the `Geo` polyline's `NEAR_ANTIPODAL_SINE`. A vertex
/// nearer the plane through the center at right angles to the center
/// direction would project too far out to keep the tolerance's meaning.
const MIN_FRONT: f64 = 1e-4;

/// The center direction of a [`Geo3dPolygon`] and the axes of the plane
/// tangent at it: unit vectors at right angles.
#[derive(Debug, Clone, Copy, PartialEq)]
struct TangentFrame {
    c: [f64; 3],
    e1: [f64; 3],
    e2: [f64; 3],
}

impl TangentFrame {
    /// The frame of the unit vector `c`.
    fn new(c: [f64; 3]) -> Self {
        // The axis least aligned with `c`, so that their cross product is
        // far from zero.
        let axis = if c[0].abs() <= c[1].abs() && c[0].abs() <= c[2].abs() {
            [1.0, 0.0, 0.0]
        } else if c[1].abs() <= c[2].abs() {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        let e1 = normalized(cross3(c, axis));
        let e2 = cross3(c, e1);
        TangentFrame { c, e1, e2 }
    }

    /// How far `p` is along the center direction: `c · p`.
    #[inline]
    fn depth(&self, p: [f64; 3]) -> f64 {
        dot3(self.c, p)
    }

    /// The point of the tangent plane the ray from the center through `p`
    /// meets, for `p` at the depth `w > 0`: `(e1 · p, e2 · p) / w`.
    #[inline]
    fn project(&self, p: [f64; 3], w: f64) -> [f64; 2] {
        [dot3(self.e1, p) / w, dot3(self.e2, p) / w]
    }
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// `a` scaled to length 1, through its largest component, so that a huge or
/// tiny vector neither overflows nor underflows; `a` is not zero.
fn normalized(a: [f64; 3]) -> [f64; 3] {
    let largest = a[0].abs().max(a[1].abs()).max(a[2].abs());
    let scaled = [a[0] / largest, a[1] / largest, a[2] / largest];
    let length = dot3(scaled, scaled).sqrt();
    [scaled[0] / length, scaled[1] / length, scaled[2] / length]
}

/// A polygon on the surface, for [`Geo3dPolygonQuery`] (Issue #1761), read
/// by direction from the center as Lucene's spatial3d reads one: an ECEF
/// point is inside when the ray from the center through it passes inside
/// the polygon, whatever its height.
///
/// The vertices are ECEF points, of which only the direction from the
/// center counts: a vertex and the points above and below it are the same
/// vertex, and `wgs84_to_ecef(lat, lon, 0.0)` gives one on the surface. An
/// edge is the shorter arc on the plane through the center and its two
/// vertices, the plane a [`Geo3dPolyline`]'s segment between them lies in.
///
/// Two readings differ from it:
///
/// - **A `GeoPolygon` with the same latitudes and longitudes** has edges
///   straight in latitude and longitude, while these are not: an edge of 100
///   km along the 35th parallel runs 137 m north of it midway, one of 1,000
///   km 13.7 km.
/// - **The vertical:** a point's direction from the center and its normal
///   to the ellipsoid part, so the higher a point, the farther from the
///   vertical its boundary: at latitude 45 degrees, by 0.4 m at 120 m, 34 m
///   at 10 km and 1.26 km at 400 km.
///
/// A point on an edge or vertex of the exterior is inside, and one on an
/// edge or vertex of a hole is not, within about 0.1 mm on the surface near
/// the center direction and less away from it.
///
/// The polygon has to lie within a hemisphere: every vertex, of the holes
/// too, less than about 89.994 degrees from the center direction, the
/// normalized sum of the exterior's vertices' directions. One whose
/// vertices are all within 44.99 degrees of some direction always is. A
/// polygon around a pole needs nothing special, unlike a `GeoPolygon`, nor
/// does one across the antimeridian: there are no longitudes. The rings'
/// orientation does not matter, and self-intersection is not checked: a
/// polygon that crosses itself matches by the crossing number.
///
/// Every ring is projected from the center onto the plane tangent at the
/// center direction (the gnomonic projection), where an edge's plane is a
/// straight line, and a point is tested there as a `GeoPolygon` tests one
/// in latitude and longitude.
#[derive(Debug, Clone, PartialEq)]
pub struct Geo3dPolygon {
    /// The exterior ring as given, closed.
    exterior: Vec<GeoEcefPoint>,
    /// The holes as given, closed.
    holes: Vec<Vec<GeoEcefPoint>>,
    /// The center direction and the tangent plane's axes.
    frame: TangentFrame,
    /// Every ring projected, the exterior first.
    planar: PlanarPolygon<Gnomonic>,
    /// The cosine of the angle from the center direction beyond which no
    /// point is inside, nor within the tolerance of an exterior edge.
    cos_limit: f64,
    /// The largest absolute coordinate of a projected vertex, for the slack
    /// of a cell's projection.
    vertex_scale: f64,
}

impl Geo3dPolygon {
    /// Create a polygon from its exterior ring and holes, of ECEF points;
    /// each ring closed or not.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError)
    /// if a coordinate is NaN or infinite, a vertex is the center, the
    /// polygon is not within a hemisphere, or a ring has fewer than 3
    /// distinct directions.
    pub fn new(exterior: Vec<GeoEcefPoint>, holes: Vec<Vec<GeoEcefPoint>>) -> Result<Self> {
        let exterior = close_ecef_ring(exterior, "the exterior")?;
        let holes = holes
            .into_iter()
            .enumerate()
            .map(|(i, hole)| close_ecef_ring(hole, &format!("hole {i}")))
            .collect::<Result<Vec<_>>>()?;

        // The center direction: the sum of the exterior's directions,
        // without its closing point.
        let mut sum = [0.0; 3];
        for vertex in &exterior[..exterior.len() - 1] {
            let direction = normalized([vertex.x, vertex.y, vertex.z]);
            for (total, part) in sum.iter_mut().zip(direction) {
                *total += part;
            }
        }
        if !sum.iter().any(|part| *part != 0.0) || !sum.iter().all(|part| part.is_finite()) {
            return Err(not_within_a_hemisphere());
        }
        let frame = TangentFrame::new(normalized(sum));

        let names = std::iter::once("the exterior".to_string())
            .chain((0..holes.len()).map(|i| format!("hole {i}")));
        let mut rings: Vec<Vec<[f64; 2]>> = Vec::with_capacity(1 + holes.len());
        for (name, ring) in names.zip(std::iter::once(&exterior).chain(&holes)) {
            let mut projected = Vec::with_capacity(ring.len());
            for vertex in ring {
                let p = [vertex.x, vertex.y, vertex.z];
                let w = frame.depth(p);
                let image = frame.project(p, w);
                if !(dot3(frame.c, normalized(p)) > MIN_FRONT
                    && w > 0.0
                    && image[0].is_finite()
                    && image[1].is_finite())
                {
                    return Err(not_within_a_hemisphere());
                }
                projected.push(image);
            }
            let distinct = distinct_directions(&projected[..projected.len() - 1]);
            if distinct < 3 {
                return Err(crate::error::LaurusError::invalid_argument(format!(
                    "{name} of the polygon needs at least 3 distinct directions from the \
                     center, and has {distinct}"
                )));
            }
            rings.push(projected);
        }

        // The cone that holds the exterior and its tolerance band: an
        // exterior edge's band reaches past its farthest vertex, by twice
        // the tolerance at most (the corner of the box `on_segment` checks
        // first), so the vertices' largest angle would not do. The factor
        // and the term above it cover the rounding of a point's projection.
        let radius = rings[0]
            .iter()
            .map(|p| p[0].hypot(p[1]))
            .fold(0.0, f64::max);
        let tan_limit = (radius + 2.0 * ON_EDGE_TANGENT) * (1.0 + 1e-9) + 1e-12;
        let cos_limit = 1.0 / (1.0 + tan_limit * tan_limit).sqrt();
        let vertex_scale = rings
            .iter()
            .flatten()
            .map(|p| p[0].abs().max(p[1].abs()))
            .fold(0.0, f64::max);

        Ok(Geo3dPolygon {
            exterior,
            holes,
            frame,
            planar: PlanarPolygon::new(&rings),
            cos_limit,
            vertex_scale,
        })
    }

    /// The exterior ring, closed.
    pub fn exterior(&self) -> &[GeoEcefPoint] {
        &self.exterior
    }

    /// The holes, each closed.
    pub fn holes(&self) -> &[Vec<GeoEcefPoint>] {
        &self.holes
    }

    /// Whether `point` is inside the polygon: whether the ray from the
    /// center through it passes inside or on the exterior, and neither
    /// inside nor on a hole. The center and a point on the far side of the
    /// plane at right angles to the center direction are not.
    pub fn contains(&self, point: &GeoEcefPoint) -> bool {
        self.contains_xyz([point.x, point.y, point.z])
    }

    /// [`contains`](Self::contains) for the coordinates of a BKD point.
    ///
    /// Always inlined, as [`relate`](Self::relate) is: the walk's visitor
    /// calls both for every point and cell, and once the check from
    /// DocValues and the estimate (Issue #1951) called them too, the
    /// compiler stopped inlining them there, and the walk of a small
    /// polygon took about half as long again.
    #[inline(always)]
    fn contains_xyz(&self, p: [f64; 3]) -> bool {
        let w = self.frame.depth(p);
        // A NaN depth projects nowhere either.
        if w.is_nan() || w <= 0.0 {
            return false;
        }
        let [u, v] = self.frame.project(p, w);
        self.planar.contains(u, v)
    }

    /// How a cell of the BKD, the box from `min` to `max`, relates to the
    /// polygon: `Inside` only when every point of it is inside by
    /// [`contains`](Self::contains), `Outside` only when none is, and
    /// `Crosses` otherwise. Always inlined, as
    /// [`contains_xyz`](Self::contains_xyz) is.
    #[inline(always)]
    fn relate(&self, min: &[f64], max: &[f64]) -> CellRelation {
        let c = self.frame.c;
        // The largest `|x| + |y| + |z|` of a corner, the scale of the
        // rounding below.
        let l1: f64 = (0..3).map(|i| min[i].abs().max(max[i].abs())).sum();

        // Outside the cone that holds the polygon: every point is farther
        // from the center direction than any point inside. The largest
        // `c · p` of the box is at a corner; summed axis by axis in the
        // order of `depth`, it is that corner's `depth` exactly, rounding
        // and all. The least distance from the center is scaled before
        // squaring, so that huge coordinates do not overflow.
        let max_w: f64 = (0..3).map(|i| (c[i] * min[i]).max(c[i] * max[i])).sum();
        let gaps: [f64; 3] = std::array::from_fn(|i| {
            if min[i] > 0.0 {
                min[i]
            } else if max[i] < 0.0 {
                -max[i]
            } else {
                0.0
            }
        });
        let largest = gaps[0].max(gaps[1]).max(gaps[2]);
        let least_distance = if largest > 0.0 {
            largest
                * gaps
                    .iter()
                    .map(|gap| (gap / largest).powi(2))
                    .sum::<f64>()
                    .sqrt()
        } else {
            0.0
        };
        if max_w + 1e-14 * l1 < self.cos_limit * least_distance {
            return CellRelation::Outside;
        }

        // A box that reaches the plane at right angles to the center
        // direction, or holds the center, has points that project nowhere
        // or far out: they are tested one by one. So is a box with a NaN.
        let corners: [[f64; 3]; 8] = std::array::from_fn(|i| {
            [
                if i & 1 == 0 { min[0] } else { max[0] },
                if i & 2 == 0 { min[1] } else { max[1] },
                if i & 4 == 0 { min[2] } else { max[2] },
            ]
        });
        let depths = corners.map(|corner| self.frame.depth(corner));
        let min_w = depths.iter().copied().fold(f64::INFINITY, f64::min);
        if min_w.is_nan() || min_w <= 1e-15 * l1 {
            return CellRelation::Crosses;
        }

        // In front of that plane, the projection from the center takes a
        // segment to a segment, so the box's image is within the convex hull
        // of its corners' images, and within their bounding box. A point's
        // own projection rounds apart from it by up to the slack, which the
        // planar polygon widens the box by, besides the tolerance.
        let mut low = [f64::INFINITY; 2];
        let mut high = [f64::NEG_INFINITY; 2];
        let mut corner_scale = 0.0_f64;
        for (corner, w) in corners.iter().zip(depths) {
            let image = self.frame.project(*corner, w);
            if !(image[0].is_finite() && image[1].is_finite()) {
                return CellRelation::Crosses;
            }
            for dim in 0..2 {
                low[dim] = low[dim].min(image[dim]);
                high[dim] = high[dim].max(image[dim]);
            }
            corner_scale = corner_scale.max(image[0].abs()).max(image[1].abs());
        }
        let slack = 4e-15 * (1.0 + corner_scale + self.vertex_scale) * l1 / min_w;
        self.planar
            .relate([low[0], low[1], high[0], high[1]], slack)
    }
}

/// The error of a polygon not within a hemisphere.
fn not_within_a_hemisphere() -> crate::error::LaurusError {
    crate::error::LaurusError::invalid_argument(
        "the polygon is not within a hemisphere: every vertex has to be less than about \
         89.994 degrees from the direction of the sum of the exterior's vertices"
            .to_string(),
    )
}

/// Check the vertices of `ring` and close it: its last point is its first.
fn close_ecef_ring(mut ring: Vec<GeoEcefPoint>, name: &str) -> Result<Vec<GeoEcefPoint>> {
    if ring.is_empty() {
        return Err(crate::error::LaurusError::invalid_argument(format!(
            "{name} of the polygon needs at least 3 distinct directions from the center, \
             and has 0"
        )));
    }
    for (i, vertex) in ring.iter().enumerate() {
        if !(vertex.x.is_finite() && vertex.y.is_finite() && vertex.z.is_finite()) {
            return Err(crate::error::LaurusError::invalid_argument(format!(
                "vertex {i} of {name} of the polygon has a coordinate that is not finite: \
                 ({}, {}, {})",
                vertex.x, vertex.y, vertex.z
            )));
        }
        if vertex.x == 0.0 && vertex.y == 0.0 && vertex.z == 0.0 {
            return Err(crate::error::LaurusError::invalid_argument(format!(
                "vertex {i} of {name} of the polygon is the center, which has no direction"
            )));
        }
    }
    if ring.first() != ring.last() {
        ring.push(ring[0]);
    }
    Ok(ring)
}

/// How many of `images` are more than the tolerance apart, up to 3.
fn distinct_directions(images: &[[f64; 2]]) -> usize {
    let mut found: Vec<[f64; 2]> = Vec::with_capacity(3);
    for image in images {
        if found
            .iter()
            .all(|seen| (image[0] - seen[0]).hypot(image[1] - seen[1]) > ON_EDGE_TANGENT)
        {
            found.push(*image);
            if found.len() == 3 {
                break;
            }
        }
    }
    found.len()
}

/// [`IntersectVisitor`] collecting the doc ids of the points inside a
/// [`Geo3dPolygon`]. The polygon's score is constant, so a cell inside it
/// is taken whole through `visit_inside`, without its coordinates.
#[derive(Debug)]
struct Geo3dPolygonVisitor<'a> {
    polygon: &'a Geo3dPolygon,
    hits: Vec<u64>,
    /// How many points were tested one by one, for the pruning test.
    #[cfg(test)]
    visited: usize,
    /// How many cells were taken whole, for the pruning test.
    #[cfg(test)]
    inside: usize,
}

impl<'a> Geo3dPolygonVisitor<'a> {
    fn new(polygon: &'a Geo3dPolygon) -> Self {
        Geo3dPolygonVisitor {
            polygon,
            hits: Vec::new(),
            #[cfg(test)]
            visited: 0,
            #[cfg(test)]
            inside: 0,
        }
    }
}

impl IntersectVisitor for Geo3dPolygonVisitor<'_> {
    fn compare(&self, cell: &AABB) -> CellRelation {
        debug_assert_eq!(cell.num_dims(), 3, "Geo3dPolygonVisitor expects a 3D BKD");
        self.polygon.relate(cell.min(), cell.max())
    }

    fn visit_inside(&mut self, doc_id: u64) {
        #[cfg(test)]
        {
            self.inside += 1;
        }
        self.hits.push(doc_id);
    }

    fn visit(&mut self, doc_id: u64, point: &[f64]) {
        #[cfg(test)]
        {
            self.visited += 1;
        }
        if self.polygon.contains_xyz([point[0], point[1], point[2]]) {
            self.hits.push(doc_id);
        }
    }
}

/// A query for the documents with a point of a `Geo3d` field inside a
/// [`Geo3dPolygon`] (Issue #1761): a point whose direction from the center
/// is inside the polygon, whatever its height.
///
/// Every hit scores the boost (`1.0` unless set), as Lucene's polygon query
/// and [`GeoPolygonQuery`](super::geo::GeoPolygonQuery) do: a polygon has no
/// natural center to score by. A multi-valued field matches when any of its
/// points is inside. Only the field's BKD is read, as by the other `Geo3d`
/// queries: a field that is not indexed matches nothing.
///
/// # Example
///
/// ```rust
/// use laurus::lexical::query::geo3d::{Geo3dPolygon, Geo3dPolygonQuery};
/// use laurus::util::ecef::wgs84_to_ecef;
///
/// // A square on the surface around Tokyo Bay, with a square hole.
/// let ring = |points: &[(f64, f64)]| {
///     points
///         .iter()
///         .map(|&(lat, lon)| wgs84_to_ecef(lat, lon, 0.0))
///         .collect::<Vec<_>>()
/// };
/// let polygon = Geo3dPolygon::new(
///     ring(&[(35.0, 139.0), (35.0, 140.0), (36.0, 140.0), (36.0, 139.0)]),
///     vec![ring(&[(35.4, 139.4), (35.4, 139.6), (35.6, 139.6), (35.6, 139.4)])],
/// )
/// .unwrap();
/// let query = Geo3dPolygonQuery::new("position", polygon);
/// ```
#[derive(Debug, Clone)]
pub struct Geo3dPolygonQuery {
    /// Field containing 3D ECEF coordinates.
    field: String,
    /// The polygon, shared with its check from DocValues (Issue #1951).
    polygon: Arc<Geo3dPolygon>,
    /// Boost factor applied to every match's score.
    boost: f32,
}

impl Geo3dPolygonQuery {
    /// Create a polygon query.
    pub fn new<F: Into<String>>(field: F, polygon: Geo3dPolygon) -> Self {
        Geo3dPolygonQuery {
            field: field.into(),
            polygon: Arc::new(polygon),
            boost: 1.0,
        }
    }

    /// Set the boost factor applied to every match's score.
    pub fn with_boost(mut self, boost: f32) -> Self {
        self.boost = boost;
        self
    }

    /// Field name this query targets.
    pub fn field(&self) -> &str {
        &self.field
    }

    /// The polygon.
    pub fn polygon(&self) -> &Geo3dPolygon {
        &self.polygon
    }

    /// The ids of the documents with a point inside the polygon, sorted and
    /// once each.
    pub fn find_doc_ids(&self, reader: &dyn LexicalIndexReader) -> Result<Vec<u64>> {
        let Some(bkd) = reader.get_bkd_tree(&self.field)? else {
            return Ok(Vec::new());
        };
        let mut visitor = Geo3dPolygonVisitor::new(&self.polygon);
        bkd.intersect(&mut visitor)?;
        let mut doc_ids = visitor.hits;
        doc_ids.sort_unstable();
        doc_ids.dedup();
        Ok(doc_ids)
    }
}

impl Query for Geo3dPolygonQuery {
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

    /// The points of the cells the walk of
    /// [`find_doc_ids`](Self::find_doc_ids) takes whole, inside the
    /// polygon, and of the leaves it crosses (Issue #1951).
    fn index_cost_estimate(&self, reader: &dyn LexicalIndexReader) -> Result<Option<u64>> {
        related_estimate(reader, &self.field, ECEF_DIMENSIONS, &|min, max| {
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
    ) -> Result<Option<MatcherScorer>> {
        checked_from_doc_values(
            reader,
            &self.field,
            lead_cost,
            index_estimate,
            self.boost,
            1.0,
            || Polygon3dCheck {
                polygon: Arc::clone(&self.polygon),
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
            "Geo3dPolygonQuery(field: {}, exterior: {:?}, holes: {:?})",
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
            "geo3dpolygon|{:?}|{:?}|{:?}",
            self.field, self.polygon.exterior, self.polygon.holes
        ))
    }
}

/// A 3D bounding-box query against an ECEF-typed field.
///
/// Matches every document whose stored [`GeoEcefPoint`] falls inside the
/// closed axis-aligned box `[min, max]` (inclusive on every axis). The
/// constructor enforces `min.x <= max.x` (and likewise for `y` / `z`); a
/// degenerate box where `min == max` on one or more axes is allowed and
/// matches points that lie exactly on that face / edge / corner.
///
/// Implemented as a thin wrapper over [`BKDTree::range_search`] with the
/// 3D bounds — no custom visitor is needed because the BKD's existing
/// axis-aligned range path already does the right thing for AABBs. As a
/// result every match comes back with `distance_m = 0.0` and `score =
/// 1.0` (the BKD only surfaces doc ids, not the points themselves, so
/// per-doc distance scoring would require an extra read pass; users who
/// want distance-based ranking should use [`Geo3dDistanceQuery`]).
///
/// [`BKDTree::range_search`]: crate::lexical::index::structures::bkd_tree::BKDTree::range_search
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Geo3dBoundingBoxQuery {
    /// Field containing 3D ECEF coordinates.
    field: String,
    /// South-west-bottom corner of the box (per-axis minimum).
    min: GeoEcefPoint,
    /// North-east-top corner of the box (per-axis maximum).
    max: GeoEcefPoint,
    /// Boost factor applied to the constant per-doc score.
    boost: f32,
}

impl Geo3dBoundingBoxQuery {
    /// Construct a new bounding-box query.
    ///
    /// # Errors
    /// Returns `LaurusError::other` when `min` exceeds `max` on any axis.
    /// A degenerate box where they are equal on one or more axes is
    /// accepted (it matches points lying exactly on that face / edge /
    /// corner).
    pub fn new<F: Into<String>>(field: F, min: GeoEcefPoint, max: GeoEcefPoint) -> Result<Self> {
        if min.x > max.x {
            return Err(crate::error::LaurusError::other(format!(
                "Geo3dBoundingBoxQuery: min.x ({}) must be <= max.x ({})",
                min.x, max.x
            )));
        }
        if min.y > max.y {
            return Err(crate::error::LaurusError::other(format!(
                "Geo3dBoundingBoxQuery: min.y ({}) must be <= max.y ({})",
                min.y, max.y
            )));
        }
        if min.z > max.z {
            return Err(crate::error::LaurusError::other(format!(
                "Geo3dBoundingBoxQuery: min.z ({}) must be <= max.z ({})",
                min.z, max.z
            )));
        }
        Ok(Self {
            field: field.into(),
            min,
            max,
            boost: 1.0,
        })
    }

    /// Set the boost factor applied to every match's score.
    pub fn with_boost(mut self, boost: f32) -> Self {
        self.boost = boost;
        self
    }

    /// Field name this query targets.
    pub fn field(&self) -> &str {
        &self.field
    }

    /// SW-bottom corner (per-axis minimum).
    pub fn min(&self) -> GeoEcefPoint {
        self.min
    }

    /// NE-top corner (per-axis maximum).
    pub fn max(&self) -> GeoEcefPoint {
        self.max
    }

    /// The corners' coordinates, the box's per-axis minimum and maximum, as
    /// its range search and its check from DocValues (Issue #1951) take
    /// them.
    fn corners(&self) -> ([f64; 3], [f64; 3]) {
        (
            [self.min.x, self.min.y, self.min.z],
            [self.max.x, self.max.y, self.max.z],
        )
    }

    /// Run the query against `reader` and return the matches in
    /// doc-id-ascending order. Every match has `distance_m = 0.0` and
    /// `score = 1.0` — see the type docs for the rationale.
    pub fn find_matches(&self, reader: &dyn LexicalIndexReader) -> Result<Vec<Geo3dMatch>> {
        let Some(bkd) = reader.get_bkd_tree(&self.field)? else {
            return Ok(Vec::new());
        };
        let (low, high) = self.corners();
        let mins = low.map(Some);
        let maxs = high.map(Some);
        // Closed bounds on both ends: a point sitting exactly on a face
        // of the box is a hit (consistent with the constructor's
        // tolerance for degenerate boxes).
        let doc_ids = bkd.range_search(&mins, &maxs, true, true)?;
        Ok(doc_ids
            .into_iter()
            .map(|doc_id| Geo3dMatch {
                doc_id,
                distance_m: 0.0,
                score: 1.0,
            })
            .collect())
    }
}

impl Query for Geo3dBoundingBoxQuery {
    fn field(&self) -> Option<&str> {
        Some(&self.field)
    }

    fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
        Ok(Box::new(Geo3dMatcher::new(self.find_matches(reader)?)))
    }

    fn scorer(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
        Ok(Box::new(Geo3dScorer::new(
            self.find_matches(reader)?,
            self.boost,
        )))
    }

    fn matcher_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
    ) -> Result<(Box<dyn Matcher>, Box<dyn Scorer>)> {
        // Run the BKD range search once and share it (#996); ranking is
        // identical to building matcher and scorer independently.
        let matches = self.find_matches(reader)?;
        Ok((
            Box::new(Geo3dMatcher::new(matches.clone())),
            Box::new(Geo3dScorer::new(matches, self.boost)),
        ))
    }

    /// Both from one candidate scan, as [`matcher_scorer`](Query::matcher_scorer)
    /// makes them.
    fn clause_matcher(
        &self,
        reader: &dyn LexicalIndexReader,
        _two_phase: bool,
    ) -> Result<ClauseMatcher> {
        made_together(self, reader)
    }

    /// The points of the cells the range search of
    /// [`find_matches`](Self::find_matches) takes whole, inside the box,
    /// and of the leaves it crosses (Issue #1951).
    fn index_cost_estimate(&self, reader: &dyn LexicalIndexReader) -> Result<Option<u64>> {
        let (low, high) = self.corners();
        related_estimate(reader, &self.field, ECEF_DIMENSIONS, &|min, max| {
            closed_box_relation(min, max, &low, &high)
        })
    }

    /// A check of each document's points from DocValues, with the test of
    /// [`find_matches`](Self::find_matches) (Issue #1951), when every
    /// segment's column holds the points of its tree. A match scores 1
    /// before the boost, as the query's scorer.
    fn doc_values_matcher_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
        lead_cost: u64,
        index_estimate: u64,
    ) -> Result<Option<MatcherScorer>> {
        checked_from_doc_values(
            reader,
            &self.field,
            lead_cost,
            index_estimate,
            self.boost,
            1.0,
            || {
                let (low, high) = self.corners();
                Box3dCheck { low, high }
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
            "Geo3dBoundingBoxQuery(field: {}, min: {:?}, max: {:?})",
            self.field, self.min, self.max
        )
    }

    fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
        // The constructor guarantees min <= max on every axis, so the box
        // is always non-empty in the geometric sense (it contains at
        // least one point). Whether any document falls inside is a
        // runtime question; we leave that to the matcher.
        Ok(false)
    }

    fn cost(&self, reader: &dyn LexicalIndexReader) -> Result<u64> {
        let doc_count = reader.doc_count();
        Ok(doc_count.saturating_mul(2))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn cache_key(&self) -> Option<String> {
        // Field + min/max corners determine the matched set; boost is
        // score-only and excluded.
        Some(format!(
            "geo3dbbox|{:?}|{:?}|{:?}",
            self.field, self.min, self.max
        ))
    }
}

/// k-nearest-neighbour query against an ECEF-typed field.
///
/// Returns the `k` documents whose stored [`GeoEcefPoint`] lies closest
/// to `center`, sorted distance-ascending. Implemented as a sphere
/// query whose radius doubles until at least `k` candidates have been
/// collected (or the index is exhausted, or `max_radius_m` is reached).
///
/// Unlike [`Geo3dDistanceQuery`], the visitor here never lets the BKD
/// short-circuit a subtree as Inside: k-NN ordering needs the *exact*
/// per-point distance, and the Inside path skips reading the
/// coordinates. The trade-off is slightly less aggressive pruning in
/// exchange for stable ordering.
///
/// # Configuration
///
/// - `initial_radius_m`: first radius the loop probes. Default `1000.0`
///   (1 km). Picking this close to the expected nearest-neighbour
///   distance avoids wasted work.
/// - `max_radius_m`: ceiling for the doubling loop. Default `1e10`
///   meters (well beyond Earth radius), large enough that the loop
///   terminates because either `k` candidates are found or the index
///   has been visited in full.
///
/// # Termination
///
/// The loop exits as soon as one of these holds:
/// 1. The number of distinct candidates collected reaches `k`.
/// 2. Doubling the radius produced no additional hits — the index is
///    exhausted.
/// 3. The next radius would exceed `max_radius_m`.
///
/// In every case the result is truncated to the top-`k` by distance,
/// so a smaller-than-`k` result simply means the index does not contain
/// `k` indexed points within `max_radius_m`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Geo3dNearestQuery {
    field: String,
    center: GeoEcefPoint,
    k: usize,
    initial_radius_m: f64,
    max_radius_m: f64,
    boost: f32,
}

impl Geo3dNearestQuery {
    /// Initial sphere radius used for the first probe (meters).
    pub const DEFAULT_INITIAL_RADIUS_M: f64 = 1_000.0;
    /// Upper bound for the expanding radius loop (meters). 10⁷ km is
    /// well beyond any real ECEF distance.
    pub const DEFAULT_MAX_RADIUS_M: f64 = 1.0e10;

    /// Construct a new k-NN query with the default radius schedule.
    pub fn new<F: Into<String>>(field: F, center: GeoEcefPoint, k: usize) -> Self {
        Self {
            field: field.into(),
            center,
            k,
            initial_radius_m: Self::DEFAULT_INITIAL_RADIUS_M,
            max_radius_m: Self::DEFAULT_MAX_RADIUS_M,
            boost: 1.0,
        }
    }

    /// Override the initial probe radius.
    pub fn with_initial_radius(mut self, radius_m: f64) -> Self {
        self.initial_radius_m = radius_m.max(0.0);
        self
    }

    /// Override the doubling-loop ceiling.
    pub fn with_max_radius(mut self, radius_m: f64) -> Self {
        self.max_radius_m = radius_m.max(0.0);
        self
    }

    /// Set the boost factor applied to every match's score.
    pub fn with_boost(mut self, boost: f32) -> Self {
        self.boost = boost;
        self
    }

    /// Field name this query targets.
    pub fn field(&self) -> &str {
        &self.field
    }

    /// Search center.
    pub fn center(&self) -> GeoEcefPoint {
        self.center
    }

    /// Number of neighbours requested.
    pub fn k(&self) -> usize {
        self.k
    }

    /// Initial probe radius (meters).
    pub fn initial_radius_m(&self) -> f64 {
        self.initial_radius_m
    }

    /// Doubling-loop ceiling (meters).
    pub fn max_radius_m(&self) -> f64 {
        self.max_radius_m
    }

    /// Run the query and return the top-`k` matches in distance-ascending
    /// order. Score is normalized so that the closest hit gets `1.0` and
    /// the farthest hit in the returned set gets `0.0`.
    pub fn find_matches(&self, reader: &dyn LexicalIndexReader) -> Result<Vec<Geo3dMatch>> {
        if self.k == 0 {
            return Ok(Vec::new());
        }
        let Some(bkd) = reader.get_bkd_tree(&self.field)? else {
            return Ok(Vec::new());
        };

        // Expanding-radius loop. Start at `initial_radius_m`, double the
        // radius until we collect at least k distinct hits or the radius
        // ceiling is reached. We deliberately do NOT short-circuit on
        // "no growth this iteration": a doubling can fail to add any
        // hits and still reveal new ones a few doublings later (e.g.
        // points clustered far away beyond an empty annulus). Bounding
        // the loop only by `max_radius_m` is safe because doubling from
        // `initial_radius_m` (default 1 km) to `max_radius_m` (default
        // 10⁷ km) takes about 23 iterations — and once we hit k we
        // exit immediately, which is the usual case in practice.
        let mut radius = self.initial_radius_m.max(0.0);
        let visitor: NearestVisitor;

        loop {
            let mut current = NearestVisitor::new(self.center, radius);
            bkd.intersect(&mut current)?;

            // Deduplicate by doc_id (multi-segment readers can produce
            // duplicates) to get an accurate "unique candidates" count.
            let mut deduped = current.hits.clone();
            deduped.sort_by(|a, b| {
                a.doc_id
                    .cmp(&b.doc_id)
                    .then_with(|| a.distance_sq.total_cmp(&b.distance_sq))
            });
            deduped.dedup_by_key(|h| h.doc_id);
            let unique_count = deduped.len();

            // Termination #1: collected enough.
            if unique_count >= self.k {
                current.hits = deduped;
                visitor = current;
                break;
            }

            // Termination #2: hit the radius ceiling — return whatever
            // we found (fewer than k means the index does not contain
            // k points within `max_radius_m`).
            if radius >= self.max_radius_m {
                current.hits = deduped;
                visitor = current;
                break;
            }

            // Double the radius (capped at the ceiling). A starting
            // radius of zero gets bumped to a small positive value so
            // doubling can make progress.
            let next = if radius == 0.0 {
                self.max_radius_m.min(1.0)
            } else {
                (radius * 2.0).min(self.max_radius_m)
            };
            if next == radius {
                current.hits = deduped;
                visitor = current;
                break;
            }
            radius = next;
        }

        // Final sort by distance ascending and truncation to top-k.
        let mut hits = visitor.hits;
        hits.sort_by(|a, b| a.distance_sq.total_cmp(&b.distance_sq));
        hits.truncate(self.k);

        // Normalize scores against the farthest distance in the returned
        // set: closest gets 1.0, farthest gets 0.0. Single-hit results
        // and all-coincident results normalize to 1.0.
        let max_distance = hits.last().map(|h| h.distance_sq.sqrt()).unwrap_or(0.0);

        Ok(hits
            .into_iter()
            .map(|h| {
                let distance = h.distance_sq.sqrt();
                let score = if max_distance == 0.0 {
                    1.0
                } else {
                    (1.0 - distance / max_distance).clamp(0.0, 1.0) as f32
                };
                Geo3dMatch {
                    doc_id: h.doc_id,
                    distance_m: distance,
                    score,
                }
            })
            .collect())
    }
}

/// `IntersectVisitor` for k-NN. Always returns `Outside` or `Crosses`
/// from `compare` — never `Inside` — so every candidate goes through
/// `visit` with its exact coordinates and the visitor can record an
/// exact distance for k-NN ordering.
struct NearestVisitor {
    center: [f64; 3],
    radius_sq: f64,
    hits: Vec<NearestHit>,
}

#[derive(Debug, Clone, Copy)]
struct NearestHit {
    doc_id: u64,
    distance_sq: f64,
}

impl NearestVisitor {
    fn new(center: GeoEcefPoint, radius_m: f64) -> Self {
        let r = radius_m.max(0.0);
        Self {
            center: [center.x, center.y, center.z],
            radius_sq: r * r,
            hits: Vec::new(),
        }
    }
}

impl IntersectVisitor for NearestVisitor {
    fn compare(&self, cell: &AABB) -> CellRelation {
        debug_assert_eq!(cell.num_dims(), 3, "NearestVisitor expects a 3D BKD");
        let min_d_sq = cell.min_distance_sq_to_point(&self.center);
        if min_d_sq > self.radius_sq {
            CellRelation::Outside
        } else {
            // Always Crosses: k-NN needs the exact per-point distance,
            // which the Inside path withholds.
            CellRelation::Crosses
        }
    }

    fn visit_inside(&mut self, _doc_id: u64) {
        // Unreachable in practice — `compare` never returns Inside —
        // but if a future BKD impl chooses to call this we ignore the
        // hit (we have no exact distance to record for k-NN ordering).
    }

    fn visit(&mut self, doc_id: u64, point: &[f64]) {
        debug_assert_eq!(point.len(), 3, "NearestVisitor expects a 3D BKD");
        let dx = point[0] - self.center[0];
        let dy = point[1] - self.center[1];
        let dz = point[2] - self.center[2];
        let d_sq = dx * dx + dy * dy + dz * dz;
        if d_sq <= self.radius_sq {
            self.hits.push(NearestHit {
                doc_id,
                distance_sq: d_sq,
            });
        }
    }
}

impl Query for Geo3dNearestQuery {
    fn field(&self) -> Option<&str> {
        Some(&self.field)
    }

    /// `false`: the `k` nearest are picked among the reader's documents, so
    /// each segment of an index would pick its own `k` (Issues #1856
    /// and #1869).
    fn matches_by_segment(&self) -> bool {
        false
    }

    fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
        Ok(Box::new(Geo3dMatcher::new(self.find_matches(reader)?)))
    }

    fn scorer(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
        Ok(Box::new(Geo3dScorer::new(
            self.find_matches(reader)?,
            self.boost,
        )))
    }

    fn matcher_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
    ) -> Result<(Box<dyn Matcher>, Box<dyn Scorer>)> {
        // Run the expanding-radius k-NN search (up to ~23 BKD passes)
        // once and share it (#996); ranking is identical to building
        // matcher and scorer independently.
        let matches = self.find_matches(reader)?;
        Ok((
            Box::new(Geo3dMatcher::new(matches.clone())),
            Box::new(Geo3dScorer::new(matches, self.boost)),
        ))
    }

    /// Both from one candidate scan, as [`matcher_scorer`](Query::matcher_scorer)
    /// makes them.
    fn clause_matcher(
        &self,
        reader: &dyn LexicalIndexReader,
        _two_phase: bool,
    ) -> Result<ClauseMatcher> {
        made_together(self, reader)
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
            "Geo3dNearestQuery(field: {}, center: {:?}, k: {}, initial_radius: {}m, max_radius: {}m)",
            self.field, self.center, self.k, self.initial_radius_m, self.max_radius_m
        )
    }

    fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
        Ok(self.k == 0)
    }

    fn cost(&self, reader: &dyn LexicalIndexReader) -> Result<u64> {
        // The expanding-radius loop visits the index roughly once per
        // doubling iteration in the worst case; bound at doc_count * 4
        // to give the planner a moderate-cost signal.
        let doc_count = reader.doc_count();
        Ok(doc_count.saturating_mul(4))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn cache_key(&self) -> Option<String> {
        // Field + center + k + the radius schedule fully determine which k
        // documents are returned within a snapshot; boost is score-only and
        // excluded.
        Some(format!(
            "geo3dnear|{:?}|{:?}|{}|{:?}|{:?}",
            self.field, self.center, self.k, self.initial_radius_m, self.max_radius_m
        ))
    }
}

/// The dimensions of a `Geo3d` field's points, ECEF coordinates, which its
/// tree's cells have and its queries' checks test (Issue #1951).
const ECEF_DIMENSIONS: usize = 3;

/// The 3D points of a document in a segment's geo column (Issue #1954),
/// as its tree holds them: x, y and z, in this order, per point, as the
/// column holds the `GeoEcefPoint`s of the document's value.
fn ecef_points(points: &[f64]) -> impl Iterator<Item = [f64; 3]> + '_ {
    points.as_chunks::<ECEF_DIMENSIONS>().0.iter().copied()
}

/// How the cell from `min` to `max` relates to the sphere of `radius_sq`
/// around `center`, for an estimate of the points the walk of a
/// [`Geo3dDistanceQuery`] measures (Issue #1951): outside as the walk prunes
/// it, by the squared distance of its nearest point, summed as
/// [`AABB::min_distance_sq_to_point`] sums it; inside when its farthest
/// point is within the radius; crossed otherwise.
fn sphere_relation(min: &[f64], max: &[f64], center: &[f64; 3], radius_sq: f64) -> CellRelation {
    let (mut nearest_sq, mut farthest_sq) = (0.0, 0.0);
    for (dim, &p) in center.iter().enumerate() {
        let (lo, hi) = (min[dim], max[dim]);
        let near = if p < lo {
            lo - p
        } else if p > hi {
            p - hi
        } else {
            0.0
        };
        nearest_sq += near * near;
        let far = (p - lo).abs().max((p - hi).abs());
        farthest_sq += far * far;
    }
    if nearest_sq > radius_sq {
        CellRelation::Outside
    } else if farthest_sq <= radius_sq {
        CellRelation::Inside
    } else {
        CellRelation::Crosses
    }
}

/// How the cell from `min` to `max` relates to the closed box from `low` to
/// `high`, as the range search of a [`Geo3dBoundingBoxQuery`] relates it,
/// for an estimate of the points it visits (Issue #1951).
fn closed_box_relation(min: &[f64], max: &[f64], low: &[f64; 3], high: &[f64; 3]) -> CellRelation {
    if (0..3).any(|dim| max[dim] < low[dim] || min[dim] > high[dim]) {
        CellRelation::Outside
    } else if (0..3).all(|dim| min[dim] >= low[dim] && max[dim] <= high[dim]) {
        CellRelation::Inside
    } else {
        CellRelation::Crosses
    }
}

/// The test of a [`Geo3dDistanceQuery`] on a document's points, for its
/// check from DocValues (Issue #1951): that of
/// [`Geo3dDistanceQuery::find_matches`], within the floored radius, ranked
/// by the distance to the center.
#[derive(Debug)]
struct SphereCheck {
    center: GeoEcefPoint,
    /// The square of the distance floored at 0, as the walk takes it.
    radius_sq: f64,
    /// The distance as given, which scores a match.
    distance_m: f64,
}

impl PointCheck for SphereCheck {
    /// One per point, as a 2-D circle's: the walk takes no cell whole and
    /// measures every point of the cells it does not prune. It took 101 to
    /// 115 ns per estimated point and the check 88 to 136 ns per document
    /// of a lead of 333,000 of 1,000,000, for which the check paid below
    /// 0.93 (one segment) and 1.6 (ten) documents per point, and below 2.4
    /// and 1.5 for a lead of 20,000.
    const CANDIDATES_PER_INDEX_POINT: (u64, u64) = (1, 1);

    const DIMENSIONS: usize = ECEF_DIMENSIONS;

    fn best_rank(&self, points: &[f64]) -> Option<f64> {
        let mut best: Option<f64> = None;
        for point in ecef_points(points) {
            let distance_sq = point_distance_sq(&point, &self.center);
            if distance_sq <= self.radius_sq {
                best = closer(best, distance_sq.sqrt());
            }
        }
        best
    }

    fn score(&self, rank: f64) -> f32 {
        sphere_score(rank, self.distance_m)
    }
}

/// The test of a [`Geo3dBoundingBoxQuery`] on a document's points, for its
/// check from DocValues (Issue #1951): that of its range search, every
/// coordinate within the box, both ends included. Every match ranks and
/// scores alike.
#[derive(Debug)]
struct Box3dCheck {
    low: [f64; 3],
    high: [f64; 3],
}

impl PointCheck for Box3dCheck {
    /// A quarter per point, as a 2-D polygon's: the range search takes the
    /// cells inside the box whole, neither testing nor scoring their
    /// points, and took 25 to 36 ns per estimated point. For a lead of
    /// 333,000 of 1,000,000 the check did not pay even at 0.58 documents per
    /// point, the fewest measured (3.1 and 2.0 times the walk, one and ten
    /// segments); for a lead of 20,000 it paid below 0.31 and 0.85.
    const CANDIDATES_PER_INDEX_POINT: (u64, u64) = (1, 4);

    const DIMENSIONS: usize = ECEF_DIMENSIONS;

    fn best_rank(&self, points: &[f64]) -> Option<f64> {
        ecef_points(points)
            .any(|point| {
                (0..3).all(|dim| {
                    value_in_range(point[dim], self.low[dim], self.high[dim], true, true)
                })
            })
            .then_some(0.0)
    }

    fn score(&self, _rank: f64) -> f32 {
        1.0
    }
}

/// The test of a [`Geo3dPolygonQuery`] on a document's points, for its check
/// from DocValues (Issue #1951): that of
/// [`Geo3dPolygonQuery::find_doc_ids`], a point whose direction is inside the
/// polygon. Every match ranks and scores alike.
#[derive(Debug)]
struct Polygon3dCheck {
    polygon: Arc<Geo3dPolygon>,
}

impl PointCheck for Polygon3dCheck {
    /// A quarter per point, as a 2-D polygon's: the walk takes the cells
    /// inside the polygon whole, neither testing nor scoring their points,
    /// and took 32 to 56 ns per estimated point. For a lead of 333,000 of
    /// 1,000,000 the check did not pay even at 0.58 documents per point,
    /// the fewest measured (2.9 and 1.6 times the walk, one and ten
    /// segments); for a lead of 20,000 it paid below 0.60 and 1.06.
    const CANDIDATES_PER_INDEX_POINT: (u64, u64) = (1, 4);

    const DIMENSIONS: usize = ECEF_DIMENSIONS;

    fn best_rank(&self, points: &[f64]) -> Option<f64> {
        ecef_points(points)
            .any(|point| self.polygon.contains_xyz(point))
            .then_some(0.0)
    }

    fn score(&self, _rank: f64) -> f32 {
        1.0
    }
}

/// The test of a [`Geo3dPolylineQuery`] on a document's points, for its
/// check from DocValues (Issue #1951): that of
/// [`Geo3dPolylineQuery::find_matches`], within the floored distance of the
/// polyline, ranked by that distance.
#[derive(Debug)]
struct Polyline3dCheck {
    polyline: Arc<Geo3dPolyline>,
    /// The square of the distance floored at 0, as the walk takes it.
    radius_sq: f64,
    /// The distance as given, which scores a match.
    distance_m: f64,
}

impl PointCheck for Polyline3dCheck {
    /// One per point, unlike a 2-D polyline's two: the walk takes no cell
    /// whole and measures every point of the leaves it crosses, but each
    /// costs less than a 2-D polyline's: 115 to 238 ns per estimated point
    /// for 3 and 40 edges. The check paid below 0.78 to 0.92 (one segment)
    /// and 1.4 to 1.8 (ten) documents per point for a lead of 333,000 of
    /// 1,000,000.
    const CANDIDATES_PER_INDEX_POINT: (u64, u64) = (1, 1);

    const DIMENSIONS: usize = ECEF_DIMENSIONS;

    fn best_rank(&self, points: &[f64]) -> Option<f64> {
        let mut best: Option<f64> = None;
        for point in ecef_points(points) {
            if let Some(distance_sq) = self.polyline.distance_sq_within(&point, self.radius_sq) {
                best = closer(best, distance_sq.sqrt());
            }
        }
        best
    }

    fn score(&self, rank: f64) -> f32 {
        sphere_score(rank, self.distance_m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell(min: [f64; 3], max: [f64; 3]) -> AABB {
        AABB::new(min.to_vec(), max.to_vec()).unwrap()
    }

    /// Build a `Geo3dMatch` whose distance deliberately disagrees with its
    /// doc-id order, to exercise the matcher's re-sort.
    fn geo3d_match(doc_id: u64, distance_m: f64) -> Geo3dMatch {
        Geo3dMatch {
            doc_id,
            distance_m,
            score: 1.0,
        }
    }

    /// `Matcher` iteration must be in ascending doc-id order even when the
    /// input list is distance-ordered (regression for hits dropped from
    /// boolean conjunctions, GitHub issue #982).
    #[test]
    fn geo3d_matcher_iterates_in_doc_id_order() {
        let mut matcher = Geo3dMatcher::new(vec![
            geo3d_match(7, 10.0),
            geo3d_match(1, 20.0),
            geo3d_match(4, 30.0),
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
    fn geo3d_matcher_skip_to_honors_doc_id_order() {
        let mut matcher = Geo3dMatcher::new(vec![
            geo3d_match(7, 10.0),
            geo3d_match(1, 20.0),
            geo3d_match(4, 30.0),
        ]);

        assert!(matcher.skip_to(2).unwrap());
        assert_eq!(matcher.doc_id(), 4);
        assert!(matcher.skip_to(5).unwrap());
        assert_eq!(matcher.doc_id(), 7);
        assert!(!matcher.skip_to(8).unwrap());
        assert!(matcher.is_exhausted());
    }

    fn visitor(cx: f64, cy: f64, cz: f64, radius: f64) -> SphereVisitor {
        SphereVisitor::new(GeoEcefPoint::new(cx, cy, cz), radius)
    }

    #[test]
    fn sphere_visitor_compare_outside() {
        // Sphere radius 5 around origin; cell sits 100 units away on x.
        let v = visitor(0.0, 0.0, 0.0, 5.0);
        let c = cell([100.0, 0.0, 0.0], [110.0, 10.0, 10.0]);
        assert_eq!(v.compare(&c), CellRelation::Outside);
    }

    /// #1594: a cell entirely within the sphere is reported `Crosses`,
    /// never `Inside`, so its points are decoded and scored by distance.
    #[test]
    fn sphere_visitor_compare_contained_cell_crosses() {
        // Sphere radius 100 around origin; cell tightly centered fits
        // entirely inside (corner distance √(3) * 1 < 100).
        let v = visitor(0.0, 0.0, 0.0, 100.0);
        let c = cell([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
        assert_eq!(v.compare(&c), CellRelation::Crosses);
    }

    #[test]
    fn sphere_visitor_compare_crosses_at_boundary() {
        // Sphere radius 5; cell straddles the boundary.
        let v = visitor(0.0, 0.0, 0.0, 5.0);
        let c = cell([0.0, 0.0, 0.0], [10.0, 0.0, 0.0]);
        assert_eq!(v.compare(&c), CellRelation::Crosses);
    }

    #[test]
    fn sphere_visitor_visit_filters_by_radius() {
        let mut v = visitor(0.0, 0.0, 0.0, 5.0);
        // Inside the sphere
        v.visit(1, &[1.0, 2.0, 2.0]); // sqrt(9) = 3
        // On the boundary (5² + 0 + 0 = 25 == radius²)
        v.visit(2, &[5.0, 0.0, 0.0]);
        // Outside the sphere
        v.visit(3, &[10.0, 0.0, 0.0]);
        assert_eq!(v.hits.len(), 2);
        assert_eq!(v.hits[0].doc_id, 1);
        assert_eq!(v.hits[1].doc_id, 2);
    }

    /// #1594: a coordinate-less `visit_inside` call records nothing, so
    /// no hit can ever carry a fabricated distance of `0.0`.
    #[test]
    fn sphere_visitor_visit_inside_records_nothing() {
        let mut v = visitor(0.0, 0.0, 0.0, 100.0);
        v.visit_inside(42);
        assert!(v.hits.is_empty());
    }

    #[test]
    fn sphere_visitor_negative_radius_matches_nothing() {
        let mut v = visitor(0.0, 0.0, 0.0, -1.0);
        // radius is clamped to 0, so radius² = 0; only a hit at the
        // exact center qualifies.
        v.visit(1, &[0.0, 0.0, 0.0]);
        v.visit(2, &[1.0, 0.0, 0.0]);
        assert_eq!(v.hits.len(), 1);
        assert_eq!(v.hits[0].doc_id, 1);
    }

    #[test]
    fn geo3d_distance_query_basics() {
        let q = Geo3dDistanceQuery::new("position", GeoEcefPoint::new(1.0, 2.0, 3.0), 500.0)
            .with_boost(2.0);
        assert_eq!(q.field(), "position");
        assert_eq!(q.center(), GeoEcefPoint::new(1.0, 2.0, 3.0));
        assert_eq!(q.distance_m(), 500.0);
        assert_eq!(q.boost(), 2.0);
        let cloned = q.clone_box();
        assert!(cloned.description().contains("Geo3dDistanceQuery"));
    }

    #[test]
    fn geo3d_bbox_query_basics() {
        let q = Geo3dBoundingBoxQuery::new(
            "position",
            GeoEcefPoint::new(0.0, 0.0, 0.0),
            GeoEcefPoint::new(10.0, 20.0, 30.0),
        )
        .unwrap()
        .with_boost(3.0);
        assert_eq!(q.field(), "position");
        assert_eq!(q.min(), GeoEcefPoint::new(0.0, 0.0, 0.0));
        assert_eq!(q.max(), GeoEcefPoint::new(10.0, 20.0, 30.0));
        assert_eq!(q.boost(), 3.0);
        let cloned = q.clone_box();
        assert!(cloned.description().contains("Geo3dBoundingBoxQuery"));
    }

    #[test]
    fn geo3d_bbox_query_accepts_degenerate_box() {
        // Zero-volume box (single point); valid per the type docs.
        let q = Geo3dBoundingBoxQuery::new(
            "position",
            GeoEcefPoint::new(5.0, 5.0, 5.0),
            GeoEcefPoint::new(5.0, 5.0, 5.0),
        );
        assert!(q.is_ok(), "degenerate (zero-volume) box must be accepted");
    }

    #[test]
    fn geo3d_bbox_query_accepts_zero_volume_axis() {
        // Zero on a single axis (a face) — also valid.
        let q = Geo3dBoundingBoxQuery::new(
            "position",
            GeoEcefPoint::new(0.0, 0.0, 5.0),
            GeoEcefPoint::new(10.0, 10.0, 5.0),
        );
        assert!(
            q.is_ok(),
            "box with zero extent on one axis must be accepted"
        );
    }

    #[test]
    fn geo3d_nearest_query_basics() {
        let q = Geo3dNearestQuery::new("position", GeoEcefPoint::new(1.0, 2.0, 3.0), 5)
            .with_initial_radius(100.0)
            .with_max_radius(1_000_000.0)
            .with_boost(2.5);
        assert_eq!(q.field(), "position");
        assert_eq!(q.center(), GeoEcefPoint::new(1.0, 2.0, 3.0));
        assert_eq!(q.k(), 5);
        assert_eq!(q.initial_radius_m(), 100.0);
        assert_eq!(q.max_radius_m(), 1_000_000.0);
        assert_eq!(q.boost(), 2.5);
        let cloned = q.clone_box();
        assert!(cloned.description().contains("Geo3dNearestQuery"));
    }

    #[test]
    fn nearest_visitor_compare_outside_when_cell_too_far() {
        let v = NearestVisitor::new(GeoEcefPoint::new(0.0, 0.0, 0.0), 5.0);
        let c = cell([100.0, 100.0, 100.0], [110.0, 110.0, 110.0]);
        assert_eq!(v.compare(&c), CellRelation::Outside);
    }

    #[test]
    fn nearest_visitor_never_returns_inside() {
        // Tight cell wholly inside a huge sphere — `SphereVisitor`
        // would say Inside; `NearestVisitor` must say Crosses so the
        // BKD streams the points and we can compute exact distances.
        let v = NearestVisitor::new(GeoEcefPoint::new(0.0, 0.0, 0.0), 10_000.0);
        let c = cell([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
        assert_eq!(v.compare(&c), CellRelation::Crosses);
    }

    #[test]
    fn nearest_visitor_visit_records_exact_distance() {
        let mut v = NearestVisitor::new(GeoEcefPoint::new(0.0, 0.0, 0.0), 100.0);
        v.visit(1, &[3.0, 4.0, 0.0]); // dist 5
        v.visit(2, &[0.0, 0.0, 6.0]); // dist 6
        v.visit(3, &[200.0, 0.0, 0.0]); // outside
        assert_eq!(v.hits.len(), 2);
        assert_eq!(v.hits[0].doc_id, 1);
        assert_eq!(v.hits[0].distance_sq, 25.0);
        assert_eq!(v.hits[1].doc_id, 2);
        assert_eq!(v.hits[1].distance_sq, 36.0);
    }

    #[test]
    fn geo3d_bbox_query_rejects_inverted_box() {
        // min.x > max.x → reject.
        let err = Geo3dBoundingBoxQuery::new(
            "position",
            GeoEcefPoint::new(10.0, 0.0, 0.0),
            GeoEcefPoint::new(5.0, 10.0, 10.0),
        )
        .unwrap_err();
        assert!(format!("{err:?}").contains("min.x"));

        // min.y > max.y → reject.
        let err_y = Geo3dBoundingBoxQuery::new(
            "position",
            GeoEcefPoint::new(0.0, 10.0, 0.0),
            GeoEcefPoint::new(10.0, 5.0, 10.0),
        )
        .unwrap_err();
        assert!(format!("{err_y:?}").contains("min.y"));

        // min.z > max.z → reject.
        let err_z = Geo3dBoundingBoxQuery::new(
            "position",
            GeoEcefPoint::new(0.0, 0.0, 10.0),
            GeoEcefPoint::new(10.0, 10.0, 5.0),
        )
        .unwrap_err();
        assert!(format!("{err_z:?}").contains("min.z"));
    }

    /// Reader counting `get_bkd_tree` lookups. `find_matches` calls it
    /// exactly once per invocation, so the counter observes how many
    /// times the candidate search ran (#996).
    #[derive(Debug)]
    struct BkdCountingReader {
        get_bkd_tree_calls: std::sync::atomic::AtomicU64,
    }

    impl BkdCountingReader {
        fn new() -> Self {
            BkdCountingReader {
                get_bkd_tree_calls: std::sync::atomic::AtomicU64::new(0),
            }
        }

        fn calls(&self) -> u64 {
            self.get_bkd_tree_calls
                .load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    impl crate::lexical::reader::LexicalIndexReader for BkdCountingReader {
        fn doc_count(&self) -> u64 {
            1
        }
        fn max_doc(&self) -> u64 {
            1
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
            self.get_bkd_tree_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(None)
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

    /// #996 regression: `matcher_scorer()` must run `find_matches` once
    /// (one `get_bkd_tree` lookup), not once for the matcher and once
    /// for the scorer.
    #[test]
    fn matcher_scorer_shares_one_bkd_traversal() {
        let reader = BkdCountingReader::new();
        let query = Geo3dDistanceQuery::new("position", GeoEcefPoint::new(0.0, 0.0, 0.0), 1000.0);

        let (_matcher, _scorer) = query.matcher_scorer(&reader).unwrap();

        assert_eq!(
            reader.calls(),
            1,
            "find_matches must run exactly once for the matcher/scorer pair"
        );
    }

    /// Reader whose 3D field is a real [`BKDReader`] written over
    /// `points` with small blocks, so that whole leaves and index nodes
    /// fall inside a query sphere and `compare` pruning runs.
    #[derive(Debug)]
    struct RealBkdReader {
        tree: std::sync::Arc<dyn crate::lexical::index::structures::bkd_tree::BKDTree>,
        max_doc: u64,
    }

    impl RealBkdReader {
        fn new(points: &[(u64, [f64; 3])]) -> Self {
            use crate::lexical::index::structures::bkd_tree::{BKDReader, BKDWriter};
            use crate::storage::Storage;
            use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

            let storage = std::sync::Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let flat: Vec<f64> = points.iter().flat_map(|(_, p)| p.iter().copied()).collect();
            let doc_ids: Vec<u64> = points.iter().map(|(id, _)| *id).collect();
            {
                let output = storage.create_output("geo3d.bkd").unwrap();
                let mut writer = BKDWriter::new(output, 3).with_block_size(16);
                writer.write(&flat, &doc_ids).unwrap();
                writer.finish().unwrap();
            }
            let reader = BKDReader::open(storage, "geo3d.bkd").unwrap();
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

    /// #1594: with a sphere large enough to contain whole BKD cells, every
    /// hit is still scored `1 - d / r` from its real coordinates, the
    /// reported distance is real, and the order is by true distance —
    /// exactly the set a linear scan finds.
    #[test]
    fn geo3d_distance_query_scores_points_of_contained_cells_by_real_distance() {
        // Deterministic LCG so a failure reproduces.
        let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };
        // 4 000 points uniform in a 200 km cube around the centre; with
        // 16-point leaves, a 120 km sphere contains many whole cells.
        let center = GeoEcefPoint::new(-3_955_182.0, 3_350_553.0, 3_700_276.0);
        let points: Vec<(u64, [f64; 3])> = (0..4_000u64)
            .map(|i| {
                (
                    i,
                    [
                        center.x + (next() - 0.5) * 200_000.0,
                        center.y + (next() - 0.5) * 200_000.0,
                        center.z + (next() - 0.5) * 200_000.0,
                    ],
                )
            })
            .collect();
        let true_distance = |doc_id: u64| -> f64 {
            let p = points[doc_id as usize].1;
            ((p[0] - center.x).powi(2) + (p[1] - center.y).powi(2) + (p[2] - center.z).powi(2))
                .sqrt()
        };
        let radius = 120_000.0;
        let reader = RealBkdReader::new(&points);

        // Sanity: the sphere really does contain whole cells.
        let mut probe = SphereVisitor::new(center, radius);
        let contained = cell(
            [center.x - 1.0, center.y - 1.0, center.z - 1.0],
            [center.x + 1.0, center.y + 1.0, center.z + 1.0],
        );
        assert_eq!(probe.compare(&contained), CellRelation::Crosses);
        probe.visit_inside(0);
        assert!(probe.hits.is_empty());

        let matches = Geo3dDistanceQuery::new("position", center, radius)
            .find_matches(&reader)
            .unwrap();

        let mut expected: Vec<u64> = (0..points.len() as u64)
            .filter(|&id| true_distance(id) <= radius)
            .collect();
        expected.sort_unstable();
        let mut got: Vec<u64> = matches.iter().map(|m| m.doc_id).collect();
        got.sort_unstable();
        assert_eq!(got, expected, "same set as the linear scan");
        assert!(
            expected.len() > 1_000,
            "the sphere should be well populated"
        );

        for m in &matches {
            let d = true_distance(m.doc_id);
            assert!(
                (m.distance_m - d).abs() < 1e-6,
                "doc {}: reported distance {} vs real {d}",
                m.doc_id,
                m.distance_m
            );
            let expected_score = (1.0 - d / radius) as f32;
            assert!(
                (m.score - expected_score).abs() < 1e-6,
                "doc {}: score {} vs expected {expected_score} (d = {d})",
                m.doc_id,
                m.score
            );
        }
        assert!(
            matches
                .windows(2)
                .all(|w| w[0].distance_m <= w[1].distance_m),
            "results are ordered by true distance"
        );
        let nearest = (0..points.len() as u64)
            .min_by(|&a, &b| true_distance(a).total_cmp(&true_distance(b)))
            .unwrap();
        assert_eq!(
            matches[0].doc_id, nearest,
            "the true nearest point is first"
        );
    }

    /// Deterministic pseudo-random numbers in `[0, 1)` (xorshift64*).
    fn uniform(state: &mut u64) -> f64 {
        *state ^= *state >> 12;
        *state ^= *state << 25;
        *state ^= *state >> 27;
        (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn ecef(x: f64, y: f64, z: f64) -> GeoEcefPoint {
        GeoEcefPoint::new(x, y, z)
    }

    /// Issue #1596: distances to segments: beside one, past an end, to a
    /// segment of length 0, and to a single vertex exactly as
    /// `SphereVisitor` measures.
    #[test]
    fn a_geo3d_polyline_measures_distances() {
        let line = Geo3dPolyline::new(vec![
            ecef(0.0, 0.0, 0.0),
            ecef(10.0, 0.0, 0.0),
            ecef(10.0, 0.0, 0.0),
            ecef(10.0, 10.0, 0.0),
        ])
        .unwrap();
        let mut wrong = Vec::new();
        for (point, expected) in [
            (ecef(5.0, 3.0, 4.0), 5.0),
            (ecef(-3.0, 0.0, 4.0), 5.0),
            (ecef(13.0, 14.0, 0.0), 5.0),
            (ecef(10.0, 5.0, 0.0), 0.0),
            (ecef(7.0, 4.0, 0.0), 3.0),
        ] {
            let found = line.distance_to(&point);
            if (found - expected).abs() > 1e-12 {
                wrong.push(format!("{point:?}: {found}, expected {expected}"));
            }
        }
        let center = ecef(-3_955_182.0, 3_350_553.0, 3_700_276.0);
        let point = ecef(-3_955_100.5, 3_350_600.25, 3_700_200.125);
        let single = Geo3dPolyline::new(vec![center]).unwrap();
        let mut sphere = SphereVisitor::new(center, 1_000.0);
        sphere.visit(1, &[point.x, point.y, point.z]);
        let expected = sphere.hits[0].distance_sq;
        if single.distance_sq_to(&[point.x, point.y, point.z]) != expected {
            wrong.push("a single vertex measures otherwise than SphereVisitor".to_string());
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1596: no cell holding a point within the distance of a
    /// segment is pruned: points at the distance or less from a random point
    /// of a random segment, in random directions, in cells of random sizes
    /// around them.
    #[test]
    fn no_cell_near_a_segment_is_pruned() {
        let mut state = 31_u64;
        let random_point = |state: &mut u64, scale: f64| {
            ecef(
                scale * (2.0 * uniform(state) - 1.0),
                scale * (2.0 * uniform(state) - 1.0),
                scale * (2.0 * uniform(state) - 1.0),
            )
        };
        let mut wrong = Vec::new();
        for i in 0..2_000 {
            let a = random_point(&mut state, 6_400_000.0);
            let b = if i % 10 == 0 {
                a
            } else {
                let step = random_point(&mut state, 50_000.0);
                ecef(a.x + step.x, a.y + step.y, a.z + step.z)
            };
            let line = Geo3dPolyline::new(vec![a, b]).unwrap();
            let distance_m = [0.0, 1.0, 500.0, 20_000.0][i % 4];
            let t = uniform(&mut state);
            let on_segment = [
                a.x + t * (b.x - a.x),
                a.y + t * (b.y - a.y),
                a.z + t * (b.z - a.z),
            ];
            let direction = random_point(&mut state, 1.0);
            let length = (direction.x.powi(2) + direction.y.powi(2) + direction.z.powi(2)).sqrt();
            let walk = if i % 3 == 0 {
                distance_m
            } else {
                distance_m * uniform(&mut state)
            };
            let point = [
                on_segment[0] + walk * direction.x / length,
                on_segment[1] + walk * direction.y / length,
                on_segment[2] + walk * direction.z / length,
            ];
            let size = [0.0, 1.0, 1_000.0, 100_000.0][(i / 4) % 4];
            let offset = [
                size * uniform(&mut state),
                size * uniform(&mut state),
                size * uniform(&mut state),
            ];
            let low = [
                point[0] - offset[0],
                point[1] - offset[1],
                point[2] - offset[2],
            ];
            let high = [low[0] + size, low[1] + size, low[2] + size];
            if !line.meets_cell(&cell(low, high), distance_m) {
                wrong.push(format!(
                    "{a:?} to {b:?} within {distance_m} m: the cell {low:?} to {high:?} \
                     holding {point:?} pruned"
                ));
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
    fn a_geo3d_polyline_prunes_the_bkd() {
        use crate::lexical::index::structures::bkd_tree::{BKDReader, BKDTree, BKDWriter};
        use crate::storage::Storage;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
        use crate::util::ecef::wgs84_to_ecef;

        let n = 20_000_u64;
        let mut state = 32_u64;
        let points: Vec<GeoEcefPoint> = (0..n)
            .map(|_| {
                wgs84_to_ecef(
                    -60.0 + 120.0 * uniform(&mut state),
                    -180.0 + 360.0 * uniform(&mut state),
                    3_000.0 * uniform(&mut state),
                )
            })
            .collect();
        let storage = std::sync::Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        {
            let output = storage.create_output("geo3d.bkd").unwrap();
            let mut writer = BKDWriter::new(output, 3).with_block_size(64);
            let flat: Vec<f64> = points.iter().flat_map(|p| [p.x, p.y, p.z]).collect();
            let doc_ids: Vec<u64> = (0..n).collect();
            writer.write(&flat, &doc_ids).unwrap();
            writer.finish().unwrap();
        }
        let tree = BKDReader::open(storage, "geo3d.bkd").unwrap();

        let line = Geo3dPolyline::new(
            [
                (-20.0, -40.0),
                (-10.0, -30.0),
                (-15.0, -20.0),
                (-5.0, -10.0),
            ]
            .iter()
            .map(|&(lat, lon)| wgs84_to_ecef(lat, lon, 1_000.0))
            .collect(),
        )
        .unwrap();
        let distance_m = 100_000.0;
        let mut visitor = Geo3dPolylineVisitor::new(&line, distance_m);
        tree.intersect(&mut visitor).unwrap();
        let visited = visitor.visited;
        let mut found: Vec<u64> = visitor.hits.iter().map(|hit| hit.doc_id).collect();
        found.sort_unstable();
        let expected: Vec<u64> = (0..n)
            .filter(|&id| line.distance_to(&points[id as usize]) <= distance_m)
            .collect();
        assert!(
            !expected.is_empty(),
            "the test needs points within the distance"
        );
        assert_eq!(found, expected);
        assert!(
            visited * 10 < n as usize,
            "tested {visited} of {n} points one by one, for {} hits",
            found.len()
        );
    }

    /// The full scan the tree replaced (Issue #1783): the distance to every
    /// segment.
    fn full_scan_distance_sq(line: &Geo3dPolyline, point: &[f64]) -> f64 {
        if let [vertex] = line.vertices.as_slice() {
            return point_distance_sq(point, vertex);
        }
        line.vertices
            .windows(2)
            .map(|edge| segment_distance_sq(point, &edge[0], &edge[1]))
            .fold(f64::INFINITY, f64::min)
    }

    /// The full scan the tree replaced (Issue #1783): every segment clipped
    /// to the widened cell.
    fn full_scan_meets_cell(line: &Geo3dPolyline, cell: &AABB, distance_m: f64) -> bool {
        let reach = distance_m + CELL_SLACK_M;
        let (min, max) = (cell.min(), cell.max());
        let low = [min[0] - reach, min[1] - reach, min[2] - reach];
        let high = [max[0] + reach, max[1] + reach, max[2] + reach];
        if let [vertex] = line.vertices.as_slice() {
            return segment_meets_box(vertex, vertex, &low, &high);
        }
        line.vertices
            .windows(2)
            .any(|edge| segment_meets_box(&edge[0], &edge[1], &low, &high))
    }

    /// `vertices` points along a path of latitudes and longitudes, at the
    /// heights `height(t)`, `t` running from 0 to 1.
    fn path(
        vertices: usize,
        place: impl Fn(f64) -> (f64, f64),
        height: impl Fn(f64) -> f64,
    ) -> Vec<GeoEcefPoint> {
        use crate::util::ecef::wgs84_to_ecef;
        (0..vertices)
            .map(|i| {
                let t = i as f64 / (vertices - 1).max(1) as f64;
                let (lat, lon) = place(t);
                wgs84_to_ecef(lat, lon, height(t))
            })
            .collect()
    }

    /// Issue #1783: through the tree of boxes, a polyline measures exactly
    /// what the full scan measures, for points (the same squared distance
    /// for a hit, none otherwise, and the same unlimited distance) and for
    /// cells: a single vertex, repeated vertices, a zigzag, an east-west
    /// route, a random walk with heights, and a route near the pole across
    /// the antimeridian.
    #[test]
    fn a_geo3d_polyline_matches_the_full_scan() {
        use crate::util::ecef::wgs84_to_ecef;
        let mut state = 41_u64;
        let mut walk = Vec::new();
        let (mut lat, mut lon) = (35.0, 135.0);
        for _ in 0..3_000 {
            walk.push(wgs84_to_ecef(lat, lon, 3_000.0 * uniform(&mut state)));
            lat += 0.05 * (2.0 * uniform(&mut state) - 1.0);
            lon += 0.05 * (2.0 * uniform(&mut state) - 1.0);
        }
        let p = wgs84_to_ecef(35.0, 139.0, 0.0);
        let q = wgs84_to_ecef(35.5, 139.5, 100.0);
        let r = wgs84_to_ecef(36.0, 139.0, 0.0);
        let lines = [
            ("a single vertex", vec![p]),
            ("repeated vertices", vec![p, p, q, q, q, r]),
            (
                "a zigzag",
                path(
                    1_000,
                    |t| {
                        (
                            if ((t * 999.0).round() as u64).is_multiple_of(2) {
                                33.0
                            } else {
                                42.0
                            },
                            133.0 + 9.0 * t,
                        )
                    },
                    |_| 0.0,
                ),
            ),
            (
                "an east-west route",
                path(
                    2_000,
                    |t| (37.5 + 0.3 * (40.0 * t).sin(), 131.0 + 13.0 * t),
                    |_| 0.0,
                ),
            ),
            ("a random walk", walk),
            (
                "near the pole, across the antimeridian",
                path(
                    1_000,
                    |t| (85.0 + 2.0 * (9.0 * t).sin(), 160.0 + 40.0 * t),
                    |t| 10_000.0 * t,
                ),
            ),
        ];
        let mut wrong = Vec::new();
        for (name, vertices) in &lines {
            let line = Geo3dPolyline::new(vertices.clone()).unwrap();
            for i in 0..3_000 {
                // A point near a random vertex: at it, past it, or at a
                // random offset of up to 200 km.
                let vertex = vertices
                    [(uniform(&mut state) * vertices.len() as f64) as usize % vertices.len()];
                let scale = [0.0, 1.0, 1_000.0, 50_000.0, 200_000.0][i % 5];
                let point = [
                    vertex.x + scale * (2.0 * uniform(&mut state) - 1.0),
                    vertex.y + scale * (2.0 * uniform(&mut state) - 1.0),
                    vertex.z + scale * (2.0 * uniform(&mut state) - 1.0),
                ];
                let full = full_scan_distance_sq(&line, &point);
                if line.distance_sq_to(&point) != full {
                    wrong.push(format!(
                        "{name}: {point:?} at {}, the full scan {full}",
                        line.distance_sq_to(&point)
                    ));
                }
                let distance_m = [0.0, 1.0, 1_000.0, 50_000.0, 300_000.0][(i / 5) % 5];
                let radius_sq = distance_m * distance_m;
                let expected = (full <= radius_sq).then_some(full);
                let found = line.distance_sq_within(&point, radius_sq);
                if found != expected {
                    wrong.push(format!(
                        "{name}: {point:?} within {distance_m} m: {found:?}, the full scan {expected:?}"
                    ));
                }
                // A cell around the point.
                let size = [0.0, 1.0, 1_000.0, 100_000.0, 1_000_000.0][(i / 25) % 5];
                let low = [
                    point[0] - size * uniform(&mut state),
                    point[1] - size * uniform(&mut state),
                    point[2] - size * uniform(&mut state),
                ];
                let high = [low[0] + size, low[1] + size, low[2] + size];
                let cell = cell(low, high);
                let expected = full_scan_meets_cell(&line, &cell, distance_m);
                if line.meets_cell(&cell, distance_m) != expected {
                    wrong.push(format!(
                        "{name}: the cell {low:?} to {high:?} within {distance_m} m should meet: {expected}"
                    ));
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "{} mistakes: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// The smallest `c` with `c - reach >= target`: the lowest coordinate of
    /// a cell whose box, widened by `reach`, starts at `target` or just past
    /// it.
    fn widened_from(target: f64, reach: f64) -> f64 {
        let mut c = target + reach;
        while c - reach > target {
            c = c.next_down();
        }
        while c - reach < target {
            c = c.next_up();
        }
        c
    }

    /// The largest `c` with `c + reach <= target`: the highest coordinate of
    /// a cell whose box, widened by `reach`, ends at `target` or just before.
    fn widened_to(target: f64, reach: f64) -> f64 {
        let mut c = target - reach;
        while c + reach < target {
            c = c.next_up();
        }
        while c + reach > target {
            c = c.next_down();
        }
        c
    }

    /// `x` moved `steps` ulps up (or down, for a negative count).
    fn ulps(mut x: f64, steps: i32) -> f64 {
        for _ in 0..steps.abs() {
            x = if steps > 0 {
                x.next_up()
            } else {
                x.next_down()
            };
        }
        x
    }

    /// Issue #1783: cells whose box, widened by the distance, starts 1 to
    /// 64 ulps past a segment's upper end on x, or ends as far before its
    /// lower end, meet the polyline as for the full scan. Long segments
    /// across 0, whose ends' differences round, make the clipping of
    /// `segment_meets_box` take some of them for meeting the cell, so the
    /// tree must keep a node that near; at the Earth's scale and at 1e10 and
    /// 1e12 metres, where an absolute slack is too small. The clipping
    /// rounds at a segment's second vertex, so each segment is also taken
    /// the other way round, for the rounding to come up on both sides.
    #[test]
    fn cells_just_past_a_segment_meet_as_the_full_scan() {
        let mut state = 53_u64;
        let mut segments: Vec<(f64, GeoEcefPoint, GeoEcefPoint)> = Vec::new();
        for scale in [1.0, 1e4, 1e6] {
            let (a, b) = (
                ecef(-5_000_000.0 * scale, 100.0, 100.0),
                ecef(1_000_000.0 * scale, 200.0, 200.0),
            );
            segments.push((scale, a, b));
            segments.push((scale, b, a));
            for _ in 0..40 {
                let a = ecef(
                    -6_000_000.0 * scale * uniform(&mut state),
                    6_000_000.0 * (2.0 * uniform(&mut state) - 1.0),
                    6_000_000.0 * (2.0 * uniform(&mut state) - 1.0),
                );
                let b = ecef(
                    2_000_000.0 * scale * uniform(&mut state),
                    a.y + 50_000.0 * (2.0 * uniform(&mut state) - 1.0),
                    a.z + 50_000.0 * (2.0 * uniform(&mut state) - 1.0),
                );
                segments.push((scale, a, b));
                segments.push((scale, b, a));
            }
        }
        let mut wrong = Vec::new();
        let mut rounding = std::collections::HashMap::new();
        for &(scale, a, b) in &segments {
            let line = Geo3dPolyline::new(vec![a, b]).unwrap();
            let (y_low, y_high) = (a.y.min(b.y) - 1_000.0, a.y.max(b.y) + 1_000.0);
            let (z_low, z_high) = (a.z.min(b.z) - 1_000.0, a.z.max(b.z) + 1_000.0);
            for distance_m in [0.0, 500.0] {
                let reach = distance_m + CELL_SLACK_M;
                for steps in [1, 2, 4, 8, 16, 32, 64] {
                    // Past the upper end, and before the lower end.
                    let above = widened_from(ulps(a.x.max(b.x), steps), reach);
                    let below = widened_to(ulps(a.x.min(b.x), -steps), reach);
                    for (side, x_low, x_high) in [
                        ("above", above, above + 1_000.0),
                        ("below", below - 1_000.0, below),
                    ] {
                        let cell = cell([x_low, y_low, z_low], [x_high, y_high, z_high]);
                        let expected = full_scan_meets_cell(&line, &cell, distance_m);
                        if expected {
                            *rounding.entry((scale.to_bits(), side)).or_insert(0) += 1;
                        }
                        if line.meets_cell(&cell, distance_m) != expected {
                            wrong.push(format!(
                                "{a:?} to {b:?}, {steps} ulps {side} within {distance_m} m: \
                                 should meet: {expected}"
                            ));
                        }
                    }
                }
            }
        }
        // The premise: at every scale and on both sides, the clipping takes
        // some of the cells past an end for meeting it.
        for scale in [1.0_f64, 1e4, 1e6] {
            for side in ["above", "below"] {
                if rounding.get(&(scale.to_bits(), side)).copied().unwrap_or(0) == 0 {
                    wrong.push(format!(
                        "at the scale {scale}, no cell {side} meets by rounding"
                    ));
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "{} mistakes: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// Issue #1783: points with a NaN or an infinite coordinate (a `Geo3d`
    /// field keeps an infinite coordinate, Issue #1604), and a polyline whose
    /// segment overflows, measure as the full scan does, without a panic:
    /// the full scan's `f64::min` skips a NaN distance.
    #[test]
    fn non_finite_points_measure_as_the_full_scan() {
        let same = |x: f64, y: f64| x == y || (x.is_nan() && y.is_nan());
        let lines = [
            vec![ecef(0.0, 0.0, 0.0)],
            vec![ecef(0.0, 0.0, 0.0), ecef(1.0, 0.0, 0.0)],
            vec![ecef(1.0, 0.0, 0.0), ecef(1.0, 10.0, 0.0)],
            vec![ecef(-1e308, 0.0, 0.0), ecef(1e308, 0.0, 0.0)],
            (0..20)
                .map(|i| ecef(f64::from(i) * 1_000.0, 0.0, 0.0))
                .collect(),
        ];
        let points = [
            [f64::NAN, 0.0, 0.0],
            [f64::INFINITY, 0.0, 0.0],
            [f64::NEG_INFINITY, 0.0, 0.0],
            [f64::INFINITY, f64::NEG_INFINITY, 0.0],
            [0.0, 0.0, 0.0],
            [1e308, 1e308, 1e308],
        ];
        let mut wrong = Vec::new();
        for vertices in &lines {
            let line = Geo3dPolyline::new(vertices.clone()).unwrap();
            for point in &points {
                let full = full_scan_distance_sq(&line, point);
                let found = std::panic::catch_unwind(|| line.distance_sq_to(point));
                match found {
                    Ok(found) if same(found, full) => {}
                    other => wrong.push(format!(
                        "{} vertices, {point:?}: {other:?}, the full scan {full}",
                        vertices.len()
                    )),
                }
                for radius_sq in [0.0, 1e12, f64::INFINITY] {
                    let expected = (full <= radius_sq).then_some(full);
                    let found =
                        std::panic::catch_unwind(|| line.distance_sq_within(point, radius_sq));
                    match found {
                        Ok(found) if found == expected => {}
                        other => wrong.push(format!(
                            "{} vertices, {point:?} within {radius_sq}: {other:?}, the full \
                             scan {expected:?}",
                            vertices.len()
                        )),
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1783: the lower bound the tree's branch and bound skips a box
    /// by never exceeds the squared distance `segment_distance_sq` measures
    /// to a segment in it, for points past an end (where the closest point
    /// is the end, reached as `a + 1 * (b - a)`, and the distance to the box
    /// differs from it by rounding), beside the segment, and on it.
    #[test]
    fn the_lower_bound_never_exceeds_a_segment_distance() {
        let mut state = 47_u64;
        let mut wrong = Vec::new();
        let mut moved_ends = 0;
        for i in 0..300_000 {
            // Long segments across 0 (cases 3 and 4, the second at 1e10 and
            // 1e12 metres), whose `a + 1 * (b - a)` rounds away from `b`, and
            // short ones at the Earth's scale.
            let (a, b) = if i % 5 >= 3 {
                let scale = if i % 5 == 3 {
                    1.0
                } else if i % 2 == 0 {
                    1e4
                } else {
                    1e6
                };
                let a = [
                    -6_000_000.0 * scale * uniform(&mut state),
                    6_000_000.0 * (2.0 * uniform(&mut state) - 1.0),
                    6_000_000.0 * (2.0 * uniform(&mut state) - 1.0),
                ];
                let b = [
                    2_000_000.0 * scale * uniform(&mut state),
                    6_000_000.0 * (2.0 * uniform(&mut state) - 1.0),
                    6_000_000.0 * (2.0 * uniform(&mut state) - 1.0),
                ];
                (a, b)
            } else {
                let a = [
                    6_400_000.0 * (2.0 * uniform(&mut state) - 1.0),
                    6_400_000.0 * (2.0 * uniform(&mut state) - 1.0),
                    6_400_000.0 * (2.0 * uniform(&mut state) - 1.0),
                ];
                let b = [
                    a[0] + 50_000.0 * (2.0 * uniform(&mut state) - 1.0),
                    a[1] + 50_000.0 * (2.0 * uniform(&mut state) - 1.0),
                    a[2] + 50_000.0 * (2.0 * uniform(&mut state) - 1.0),
                ];
                (a, b)
            };
            if (0..3).any(|dim| a[dim] + (b[dim] - a[dim]) != b[dim]) {
                moved_ends += 1;
            }
            let point = match i % 5 {
                // Past b, away from the box on every axis: 2 km, or 1 to
                // 11 km for the long segments.
                0 | 3 | 4 => {
                    let reach = if i % 5 == 0 { 2_000.0 } else { 10_000.0 };
                    let base = if i % 5 == 0 { 0.0 } else { 1_000.0 };
                    [
                        b[0] + (base + reach * uniform(&mut state)).copysign(b[0] - a[0]),
                        b[1] + (base + reach * uniform(&mut state)).copysign(b[1] - a[1]),
                        b[2] + (base + reach * uniform(&mut state)).copysign(b[2] - a[2]),
                    ]
                }
                // Anywhere near the segment.
                1 => [
                    a[0] + 100_000.0 * (2.0 * uniform(&mut state) - 1.0),
                    a[1] + 100_000.0 * (2.0 * uniform(&mut state) - 1.0),
                    a[2] + 100_000.0 * (2.0 * uniform(&mut state) - 1.0),
                ],
                // On the segment.
                _ => {
                    let t = uniform(&mut state);
                    [
                        a[0] + t * (b[0] - a[0]),
                        a[1] + t * (b[1] - a[1]),
                        a[2] + t * (b[2] - a[2]),
                    ]
                }
            };
            let (a, b) = (ecef(a[0], a[1], a[2]), ecef(b[0], b[1], b[2]));
            let line = Geo3dPolyline::new(vec![a, b]).unwrap();
            let bound = SegmentBox::of(&a, &b).lower_bound_sq(&point, line.slack(&point));
            let distance = segment_distance_sq(&point, &a, &b);
            if bound > distance {
                wrong.push(format!(
                    "{a:?} to {b:?}, {point:?}: bound {bound} > distance {distance}"
                ));
            }
        }
        // The premise: the rounding of the end does come up.
        assert!(moved_ends > 1_000, "{moved_ends} ends moved by rounding");
        assert!(
            wrong.is_empty(),
            "{} mistakes: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(5)]
        );
    }

    /// A [`Geo3dPolylineVisitor`] that counts the cells it compares, the
    /// points it tests, and the segments its polyline's tree tests for each.
    struct SegmentCounting<'a> {
        inner: Geo3dPolylineVisitor<'a>,
        cells: std::cell::Cell<usize>,
        cell_segments: std::cell::Cell<usize>,
        points: usize,
        point_segments: usize,
    }

    impl IntersectVisitor for SegmentCounting<'_> {
        fn compare(&self, cell: &AABB) -> CellRelation {
            let before = crate::lexical::query::polyline_tree::edges_tested();
            let relation = self.inner.compare(cell);
            self.cells.set(self.cells.get() + 1);
            self.cell_segments.set(
                self.cell_segments.get() + crate::lexical::query::polyline_tree::edges_tested()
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
            self.point_segments += crate::lexical::query::polyline_tree::edges_tested() - before;
        }
    }

    /// Issue #1783: through a BKD, an east-west route of 10,000 vertices
    /// tests a small part of its segments for each cell and each point,
    /// where the full scan measured every segment for a point and clipped
    /// every segment for a cell that none met.
    #[test]
    fn the_geo3d_tree_tests_few_segments() {
        use crate::lexical::index::structures::bkd_tree::{BKDReader, BKDTree, BKDWriter};
        use crate::storage::Storage;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
        use crate::util::ecef::wgs84_to_ecef;

        let n = 20_000_u64;
        let mut state = 43_u64;
        let flat: Vec<f64> = (0..n)
            .flat_map(|_| {
                let p = wgs84_to_ecef(
                    30.0 + 15.0 * uniform(&mut state),
                    130.0 + 15.0 * uniform(&mut state),
                    0.0,
                );
                [p.x, p.y, p.z]
            })
            .collect();
        let storage = std::sync::Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        {
            let output = storage.create_output("geo3d.bkd").unwrap();
            let mut writer = BKDWriter::new(output, 3).with_block_size(64);
            let doc_ids: Vec<u64> = (0..n).collect();
            writer.write(&flat, &doc_ids).unwrap();
            writer.finish().unwrap();
        }
        let tree = BKDReader::open(storage, "geo3d.bkd").unwrap();

        let segments = 9_999;
        let line = Geo3dPolyline::new(path(
            segments + 1,
            |t| (37.5 + 0.3 * (40.0 * t).sin(), 131.0 + 13.0 * t),
            |_| 0.0,
        ))
        .unwrap();
        let mut visitor = SegmentCounting {
            inner: Geo3dPolylineVisitor::new(&line, 50_000.0),
            cells: std::cell::Cell::new(0),
            cell_segments: std::cell::Cell::new(0),
            points: 0,
            point_segments: 0,
        };
        tree.intersect(&mut visitor).unwrap();
        let (cells, cell_segments) = (visitor.cells.get(), visitor.cell_segments.get());
        let (points, point_segments) = (visitor.points, visitor.point_segments);
        assert!(
            cells > 0
                && points > 0
                && cell_segments > 0
                && point_segments > 0
                && !visitor.inner.hits.is_empty(),
            "{cells} cells, {cell_segments} segments; {points} points, {point_segments} segments"
        );
        let per_cell = cell_segments as f64 / cells as f64;
        let per_point = point_segments as f64 / points as f64;
        eprintln!(
            "{cells} cells, {per_cell:.1} segments each; {points} points, {per_point:.1} segments each"
        );
        assert!(
            per_point < segments as f64 / 100.0 && per_cell < segments as f64 / 100.0,
            "{cells} cells, {per_cell:.1} segments each; {points} points, {per_point:.1} segments \
             each, of {segments}"
        );
    }

    /// Issue #1802: a `Geo3dScorer`'s `max_score` is its largest score
    /// times its boost, after `set_boost` too; of a document given twice,
    /// the last score counts, as in `score`; and without matches it is 0.
    #[test]
    fn a_geo3d_scorer_keeps_its_largest_score() {
        let at = |doc_id: u64, score: f32| Geo3dMatch {
            doc_id,
            distance_m: 0.0,
            score,
        };
        let mut scorer =
            Geo3dScorer::new(vec![at(1, 0.9), at(1, 0.2), at(2, 0.5), at(3, 0.3)], 2.0);
        assert_eq!(scorer.score(1, 1.0, None).unwrap(), 0.2 * 2.0);
        assert_eq!(scorer.max_score(), 0.5 * 2.0);
        scorer.set_boost(3.0);
        assert_eq!(scorer.max_score(), 0.5 * 3.0);
        assert_eq!(Geo3dScorer::new(Vec::new(), 2.0).max_score(), 0.0);
    }

    /// Issue #1802: through one segment of 3,000 points in latitudes 37 to
    /// 38 and longitudes 137 to 138, a top-10 search of each query scored by
    /// `Geo3dScorer` folds each match's score once, as the scorer is built,
    /// where `max_score` folded every match at each document. A count of
    /// each folds none, as it scores nothing (Issue #1856).
    #[test]
    fn a_geo3d_search_folds_each_score_once() {
        use crate::data::{DataValue, Document};
        use crate::lexical::core::field::{FieldOption, Geo3dOption};
        use crate::lexical::query::geo::scores_folded;
        use crate::lexical::{LexicalIndexConfig, LexicalSearchRequest, LexicalStore};
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
        use crate::util::ecef::wgs84_to_ecef;

        let storage: std::sync::Arc<dyn crate::storage::Storage> =
            std::sync::Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = LexicalIndexConfig::builder()
            .add_field("position", FieldOption::Geo3d(Geo3dOption::default()))
            .build();
        let store = LexicalStore::new(storage, config).unwrap();
        let mut state = 97_u64;
        let mut uniform = || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
        };
        for id in 0..3_000_u64 {
            let (lat, lon) = (37.0 + uniform(), 137.0 + uniform());
            let doc = Document::builder()
                .add_field("position", DataValue::GeoEcef(wgs84_to_ecef(lat, lon, 0.0)))
                .build();
            store.upsert_document(id, doc).unwrap();
        }
        store.commit().unwrap();

        let corners: Vec<GeoEcefPoint> =
            [(37.2, 137.2), (37.2, 137.8), (37.8, 137.2), (37.8, 137.8)]
                .iter()
                .map(|&(lat, lon)| wgs84_to_ecef(lat, lon, 0.0))
                .collect();
        let fold = |pick: fn(f64, f64) -> f64, axis: fn(&GeoEcefPoint) -> f64| {
            corners.iter().map(axis).reduce(pick).unwrap()
        };
        let (min, max) = (
            GeoEcefPoint::new(
                fold(f64::min, |p| p.x) - 1_000.0,
                fold(f64::min, |p| p.y) - 1_000.0,
                fold(f64::min, |p| p.z) - 1_000.0,
            ),
            GeoEcefPoint::new(
                fold(f64::max, |p| p.x) + 1_000.0,
                fold(f64::max, |p| p.y) + 1_000.0,
                fold(f64::max, |p| p.z) + 1_000.0,
            ),
        );
        let center = wgs84_to_ecef(37.5, 137.5, 0.0);
        let route = Geo3dPolyline::new(
            [(37.1, 137.1), (37.5, 137.9), (37.9, 137.2)]
                .iter()
                .map(|&(lat, lon)| wgs84_to_ecef(lat, lon, 0.0))
                .collect(),
        )
        .unwrap();
        let queries: Vec<(&str, Box<dyn Query>)> = vec![
            (
                "Geo3dDistanceQuery",
                Box::new(Geo3dDistanceQuery::new("position", center, 50_000.0)),
            ),
            (
                "Geo3dPolylineQuery",
                Box::new(Geo3dPolylineQuery::new("position", route, 20_000.0)),
            ),
            (
                "Geo3dBoundingBoxQuery",
                Box::new(Geo3dBoundingBoxQuery::new("position", min, max).unwrap()),
            ),
            (
                "Geo3dNearestQuery",
                Box::new(Geo3dNearestQuery::new("position", center, 1_000)),
            ),
        ];
        let mut wrong = Vec::new();
        for (name, query) in queries {
            let before = scores_folded();
            let hits = store
                .count(LexicalSearchRequest::new(query.clone_box()))
                .unwrap();
            let counted = (scores_folded() - before) as u64;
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
            if searched == 0 || searched > hits {
                wrong.push(format!(
                    "{name}: a search of the top 10 of {hits} hits folded {searched} scores"
                ));
            }
            if results.hits.len() != 10 {
                wrong.push(format!("{name}: the search found {}", results.hits.len()));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// The ECEF points on the surface of `vertices`, `(lat, lon)`, for the
    /// tests of `Geo3dPolygon` (Issue #1761).
    fn surface_ring(vertices: &[(f64, f64)]) -> Vec<GeoEcefPoint> {
        vertices
            .iter()
            .map(|&(lat, lon)| crate::util::ecef::wgs84_to_ecef(lat, lon, 0.0))
            .collect()
    }

    fn scaled(point: &GeoEcefPoint, factor: f64) -> GeoEcefPoint {
        ecef(point.x * factor, point.y * factor, point.z * factor)
    }

    fn midpoint(a: &GeoEcefPoint, b: &GeoEcefPoint) -> GeoEcefPoint {
        ecef((a.x + b.x) / 2.0, (a.y + b.y) / 2.0, (a.z + b.z) / 2.0)
    }

    /// The square of 35 to 36 degrees north and 139 to 140 east, with or
    /// without the hole of 35.4 to 35.6 and 139.4 to 139.6.
    fn tokyo_square(with_hole: bool) -> Geo3dPolygon {
        let holes = if with_hole {
            vec![surface_ring(&[
                (35.4, 139.4),
                (35.4, 139.6),
                (35.6, 139.6),
                (35.6, 139.4),
            ])]
        } else {
            vec![]
        };
        Geo3dPolygon::new(
            surface_ring(&[(35.0, 139.0), (35.0, 140.0), (36.0, 140.0), (36.0, 139.0)]),
            holes,
        )
        .unwrap()
    }

    /// A star of `points` points about `(lat, lon)`, alternately `outer`
    /// and `inner` degrees from it: a concave ring of `2 * points` edges.
    fn star(lat: f64, lon: f64, outer: f64, inner: f64, points: usize) -> Vec<(f64, f64)> {
        (0..2 * points)
            .map(|i| {
                let angle = std::f64::consts::PI * i as f64 / points as f64;
                let radius = if i % 2 == 0 { outer } else { inner };
                (lat + radius * angle.sin(), lon + radius * angle.cos())
            })
            .collect()
    }

    /// Issue #1761: what a `Geo3dPolygon` cannot read is rejected, with the
    /// reason.
    #[test]
    fn a_geo3d_polygon_rejects_what_it_cannot_read() {
        let p = crate::util::ecef::wgs84_to_ecef(35.0, 139.0, 0.0);
        let q = crate::util::ecef::wgs84_to_ecef(36.0, 140.0, 0.0);
        let r = crate::util::ecef::wgs84_to_ecef(35.0, 140.0, 0.0);
        let tokyo = surface_ring(&[(35.0, 139.0), (35.0, 140.0), (36.0, 140.0), (36.0, 139.0)]);
        type Case = (
            &'static str,
            Vec<GeoEcefPoint>,
            Vec<Vec<GeoEcefPoint>>,
            &'static str,
        );
        let cases: Vec<Case> = vec![
            (
                "wider than a hemisphere",
                surface_ring(&[(0.0, -100.0), (0.0, 100.0), (10.0, 0.0)]),
                vec![],
                "not within a hemisphere",
            ),
            (
                "around the equator",
                surface_ring(&[(0.0, 0.0), (0.0, 120.0), (0.0, 240.0)]),
                vec![],
                "not within a hemisphere",
            ),
            (
                "a hole on the far side",
                tokyo.clone(),
                vec![surface_ring(&[(0.0, -60.0), (1.0, -60.0), (0.0, -61.0)])],
                "not within a hemisphere",
            ),
            (
                "the center",
                vec![p, ecef(0.0, 0.0, 0.0), q],
                vec![],
                "the center",
            ),
            (
                "a NaN",
                vec![p, ecef(f64::NAN, 0.0, 0.0), q],
                vec![],
                "not finite",
            ),
            (
                "an infinite coordinate",
                vec![p, q, ecef(0.0, f64::INFINITY, 0.0)],
                vec![],
                "not finite",
            ),
            (
                "one direction twice",
                vec![p, scaled(&p, 2.0), q],
                vec![],
                "at least 3 distinct directions",
            ),
            (
                "two vertices",
                vec![p, q],
                vec![],
                "at least 3 distinct directions",
            ),
            (
                "no vertex",
                vec![],
                vec![],
                "at least 3 distinct directions",
            ),
            (
                "a hole of two directions",
                vec![p, r, q],
                vec![vec![p, scaled(&q, 3.0), q]],
                "at least 3 distinct directions",
            ),
        ];
        let mut wrong = Vec::new();
        for (name, exterior, holes, reason) in cases {
            match Geo3dPolygon::new(exterior, holes) {
                Ok(_) => wrong.push(format!("{name}: accepted")),
                Err(e) if !e.to_string().contains(reason) => {
                    wrong.push(format!("{name}: {e}, expected {reason:?}"))
                }
                Err(_) => {}
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1761: a point is inside by its direction from the center, at
    /// any height or scale, and on the exterior's vertices and edges; not in
    /// a hole or on its boundary, on the far side, or at the center.
    #[test]
    fn a_geo3d_polygon_reads_directions() {
        use crate::util::ecef::wgs84_to_ecef;

        let polygon = tokyo_square(true);
        let exterior = surface_ring(&[(35.0, 139.0), (35.0, 140.0), (36.0, 140.0), (36.0, 139.0)]);
        let hole = surface_ring(&[(35.4, 139.4), (35.4, 139.6), (35.6, 139.6), (35.6, 139.4)]);
        let mut cases: Vec<(String, GeoEcefPoint, bool)> = Vec::new();
        for height in [0.0, 120.0, 10_000.0, 400_000.0] {
            cases.push((
                format!("inside at {height} m"),
                wgs84_to_ecef(35.2, 139.2, height),
                true,
            ));
            cases.push((
                format!("in the hole at {height} m"),
                wgs84_to_ecef(35.5, 139.5, height),
                false,
            ));
            cases.push((
                format!("south of it at {height} m"),
                wgs84_to_ecef(34.8, 139.5, height),
                false,
            ));
        }
        let inside = wgs84_to_ecef(35.2, 139.2, 0.0);
        for factor in [1e-3, 0.5, 2.0, 1e3] {
            cases.push((
                format!("inside, times {factor}"),
                scaled(&inside, factor),
                true,
            ));
        }
        cases.push(("the far side".to_string(), scaled(&inside, -1.0), false));
        cases.push(("the center".to_string(), ecef(0.0, 0.0, 0.0), false));
        for i in 0..4 {
            let (a, b) = (exterior[i], exterior[(i + 1) % 4]);
            cases.push((format!("exterior vertex {i}"), a, true));
            cases.push((
                format!("exterior vertex {i}, times 3"),
                scaled(&a, 3.0),
                true,
            ));
            cases.push((format!("exterior edge {i}, midway"), midpoint(&a, &b), true));
            let (a, b) = (hole[i], hole[(i + 1) % 4]);
            cases.push((format!("hole vertex {i}"), a, false));
            cases.push((format!("hole edge {i}, midway"), midpoint(&a, &b), false));
        }
        let wrong: Vec<String> = cases
            .iter()
            .filter(|(_, point, inside)| polygon.contains(point) != *inside)
            .map(|(name, point, inside)| format!("{name}: {point:?}, expected inside: {inside}"))
            .collect();
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1761: a polygon around a pole and one across the antimeridian
    /// need nothing special: there are no longitudes.
    #[test]
    fn a_geo3d_polygon_around_a_pole_and_across_the_antimeridian() {
        use crate::util::ecef::wgs84_to_ecef;

        let ring: Vec<(f64, f64)> = (0..6).map(|i| (80.0, -180.0 + 60.0 * i as f64)).collect();
        let around_the_pole = Geo3dPolygon::new(surface_ring(&ring), vec![]).unwrap();
        let pacific = Geo3dPolygon::new(
            surface_ring(&[(10.0, 170.0), (10.0, -170.0), (20.0, -170.0), (20.0, 170.0)]),
            vec![],
        )
        .unwrap();
        // An edge of the ring at 80 degrees runs on the plane through the
        // center, up to about 81.3 degrees midway between its vertices.
        let cases = [
            ("the pole", &around_the_pole, 90.0, 0.0, true),
            ("82 N between vertices", &around_the_pole, 82.0, 30.0, true),
            ("85 N", &around_the_pole, 85.0, -150.0, true),
            ("79 N", &around_the_pole, 79.0, 0.0, false),
            ("the south pole", &around_the_pole, -90.0, 0.0, false),
            ("179.9 E", &pacific, 15.0, 179.9, true),
            ("179.9 W", &pacific, 15.0, -179.9, true),
            ("180", &pacific, 15.0, 180.0, true),
            ("175 E", &pacific, 15.0, 175.0, true),
            ("160 E", &pacific, 15.0, 160.0, false),
            ("160 W", &pacific, 15.0, -160.0, false),
            ("0", &pacific, 15.0, 0.0, false),
            ("25 N", &pacific, 25.0, 180.0, false),
        ];
        let wrong: Vec<String> = cases
            .iter()
            .filter(|(_, polygon, lat, lon, inside)| {
                polygon.contains(&wgs84_to_ecef(*lat, *lon, 0.0)) != *inside
            })
            .map(|(name, ..)| name.to_string())
            .collect();
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1761: a cell `relate` calls `Inside` holds no point that
    /// `contains` puts outside, and one it calls `Outside` none inside. The
    /// cells are of every size, about the vertices, the edges' midpoints
    /// and random directions near the polygon, at several distances from
    /// the center; about the center and reaching the far side; thin columns
    /// through the center along the center direction, whose corners all
    /// project near it while the points near the center project far out;
    /// and with huge coordinates.
    #[test]
    fn cells_agree_with_contains() {
        let around_the_pole: Vec<(f64, f64)> =
            (0..12).map(|i| (75.0, -180.0 + 30.0 * i as f64)).collect();
        let polygons = [
            (
                "around the north pole",
                Geo3dPolygon::new(surface_ring(&around_the_pole), vec![]).unwrap(),
            ),
            ("a square with a hole", tokyo_square(true)),
            (
                "a star with a hole",
                Geo3dPolygon::new(
                    surface_ring(&star(10.0, 20.0, 8.0, 3.0, 8)),
                    vec![surface_ring(&star(10.0, 20.0, 1.5, 0.7, 5))],
                )
                .unwrap(),
            ),
            (
                "a wide triangle",
                Geo3dPolygon::new(
                    surface_ring(&[(-20.0, 0.0), (-20.0, 60.0), (40.0, 30.0)]),
                    vec![],
                )
                .unwrap(),
            ),
        ];
        let mut state = 61_u64;
        let mut wrong = Vec::new();
        // How many cells were found inside and outside.
        let mut decided = [0_usize; 2];
        for (name, polygon) in &polygons {
            let mut check = |low: [f64; 3], high: [f64; 3], state: &mut u64| {
                let relation = polygon.relate(&low, &high);
                if relation == CellRelation::Crosses {
                    return;
                }
                let inside = relation == CellRelation::Inside;
                decided[usize::from(inside)] += 1;
                let mut points: Vec<[f64; 3]> = (0..8)
                    .map(|i| {
                        [
                            if i & 1 == 0 { low[0] } else { high[0] },
                            if i & 2 == 0 { low[1] } else { high[1] },
                            if i & 4 == 0 { low[2] } else { high[2] },
                        ]
                    })
                    .collect();
                for _ in 0..24 {
                    points.push(std::array::from_fn(|d| {
                        low[d] + (high[d] - low[d]) * uniform(state)
                    }));
                }
                for point in points {
                    if polygon.contains_xyz(point) != inside {
                        wrong.push(format!(
                            "{name}: {relation:?} for {low:?} to {high:?}, but {point:?} is \
                             otherwise"
                        ));
                    }
                }
            };
            let frame = polygon.frame;
            let vertices: Vec<GeoEcefPoint> = polygon
                .exterior
                .iter()
                .chain(polygon.holes.iter().flatten())
                .copied()
                .collect();
            let extent = polygon.vertex_scale;
            for i in 0..3_000 {
                let anchor: [f64; 3] = match i % 3 {
                    0 => {
                        let v = vertices[(uniform(&mut state) * vertices.len() as f64) as usize
                            % vertices.len()];
                        [v.x, v.y, v.z]
                    }
                    1 => {
                        let n = polygon.exterior.len() - 1;
                        let k = (uniform(&mut state) * n as f64) as usize % n;
                        let m = midpoint(&polygon.exterior[k], &polygon.exterior[k + 1]);
                        [m.x, m.y, m.z]
                    }
                    _ => {
                        let u = extent * 1.5 * (2.0 * uniform(&mut state) - 1.0);
                        let v = extent * 1.5 * (2.0 * uniform(&mut state) - 1.0);
                        std::array::from_fn(|d| {
                            6_371_000.0 * (frame.c[d] + u * frame.e1[d] + v * frame.e2[d])
                        })
                    }
                };
                let factor = [1.0, 0.5, 1.000_000_1, 3.0][(i / 3) % 4];
                let size = [0.0, 1e-6, 1e-3, 1.0, 1e3, 1e5, 1e6][(i / 12) % 7];
                let low: [f64; 3] =
                    std::array::from_fn(|d| anchor[d] * factor - size * uniform(&mut state));
                let high: [f64; 3] = std::array::from_fn(|d| low[d] + size);
                check(low, high, &mut state);
            }
            // About the center, and from the far side to the polygon.
            for size in [1.0, 1e3, 1e6, 7e6, 2e7] {
                check([-size / 2.0; 3], [size / 2.0; 3], &mut state);
                let near: [f64; 3] = std::array::from_fn(|d| 6_371_000.0 * frame.c[d]);
                let far: [f64; 3] = std::array::from_fn(|d| -size * frame.c[d]);
                check(
                    std::array::from_fn(|d| near[d].min(far[d])),
                    std::array::from_fn(|d| near[d].max(far[d])),
                    &mut state,
                );
            }
            // Thin columns through the center along the center direction,
            // where it is nearly an axis.
            for axis in (0..3).filter(|&axis| frame.c[axis].abs() > 0.99) {
                let sign = frame.c[axis].signum();
                for (behind, ahead) in [(1.0, 6.4e6), (1e6, 6.4e6), (6.4e6, 6.4e6)] {
                    for half_width in [1.0, 1e3, 1e5] {
                        let low: [f64; 3] = std::array::from_fn(|d| {
                            if d == axis {
                                (-behind * sign).min(ahead * sign)
                            } else {
                                -half_width
                            }
                        });
                        let high: [f64; 3] = std::array::from_fn(|d| {
                            if d == axis {
                                (-behind * sign).max(ahead * sign)
                            } else {
                                half_width
                            }
                        });
                        check(low, high, &mut state);
                    }
                }
            }
            // Huge coordinates.
            for size in [1e180, 1e185, 1e190] {
                let anchor: [f64; 3] = std::array::from_fn(|d| 1e190 * frame.c[d]);
                check(
                    std::array::from_fn(|d| anchor[d] - size / 2.0),
                    std::array::from_fn(|d| anchor[d] + size / 2.0),
                    &mut state,
                );
            }
        }
        assert!(
            wrong.is_empty(),
            "{} mistakes: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(20)]
        );
        assert!(
            decided[0] > 1_000 && decided[1] > 100,
            "only {} cells outside and {} inside",
            decided[0],
            decided[1]
        );
    }

    /// Issue #1761: the cone that rules cells out reaches past the vertex
    /// farthest from the center direction by an edge's tolerance band. A
    /// leaf holding only a point in the band of an edge into that vertex,
    /// just past it, is not `Outside`, at the surface or twice as far.
    #[test]
    fn a_point_in_an_edges_band_past_the_farthest_vertex_is_not_ruled_out() {
        let polygon = Geo3dPolygon::new(
            surface_ring(&[(-20.0, 0.0), (-20.0, 60.0), (40.0, 30.0)]),
            vec![],
        )
        .unwrap();
        let frame = polygon.frame;
        let images: Vec<[f64; 2]> = polygon
            .exterior
            .iter()
            .map(|v| {
                let p = [v.x, v.y, v.z];
                frame.project(p, frame.depth(p))
            })
            .collect();
        let n = images.len() - 1;
        let radius = |image: &[f64; 2]| image[0].hypot(image[1]);
        let far = (0..n)
            .max_by(|&i, &j| radius(&images[i]).total_cmp(&radius(&images[j])))
            .unwrap();
        let mut wrong = Vec::new();
        for from in [(far + n - 1) % n, (far + 1) % n] {
            let (a, b) = (images[from], images[far]);
            let length = (b[0] - a[0]).hypot(b[1] - a[1]);
            let step = 0.5 * ON_EDGE_TANGENT;
            let image = [
                b[0] + step * (b[0] - a[0]) / length,
                b[1] + step * (b[1] - a[1]) / length,
            ];
            for distance in [6_371_000.0, 12_742_000.0] {
                let point: [f64; 3] = std::array::from_fn(|d| {
                    distance * (frame.c[d] + image[0] * frame.e1[d] + image[1] * frame.e2[d])
                });
                if !polygon.contains_xyz(point) {
                    wrong.push(format!(
                        "from vertex {from}, at {distance} m: the point is not in the band"
                    ));
                    continue;
                }
                if polygon.relate(&point, &point) == CellRelation::Outside {
                    wrong.push(format!(
                        "from vertex {from}, at {distance} m: a leaf of {point:?} is Outside"
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1761: through a real BKD, a polygon finds exactly the points
    /// `contains` takes, testing far fewer points one by one than there are,
    /// and taking whole cells inside it.
    #[test]
    fn a_geo3d_polygon_prunes_the_bkd() {
        use crate::lexical::index::structures::bkd_tree::{BKDReader, BKDTree, BKDWriter};
        use crate::storage::Storage;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
        use crate::util::ecef::wgs84_to_ecef;

        let n = 20_000_u64;
        let mut state = 33_u64;
        let points: Vec<GeoEcefPoint> = (0..n)
            .map(|_| {
                wgs84_to_ecef(
                    -60.0 + 120.0 * uniform(&mut state),
                    -180.0 + 360.0 * uniform(&mut state),
                    3_000.0 * uniform(&mut state),
                )
            })
            .collect();
        let storage = std::sync::Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        {
            let output = storage.create_output("geo3d.bkd").unwrap();
            let mut writer = BKDWriter::new(output, 3).with_block_size(64);
            let flat: Vec<f64> = points.iter().flat_map(|p| [p.x, p.y, p.z]).collect();
            let doc_ids: Vec<u64> = (0..n).collect();
            writer.write(&flat, &doc_ids).unwrap();
            writer.finish().unwrap();
        }
        let tree = BKDReader::open(storage, "geo3d.bkd").unwrap();

        // Wide enough for whole leaves of the tree, about 1,000 km across,
        // to fit between its edges.
        let polygon = Geo3dPolygon::new(
            surface_ring(&star(-15.0, -30.0, 25.0, 18.0, 8)),
            vec![surface_ring(&star(-15.0, -30.0, 5.0, 3.0, 5))],
        )
        .unwrap();
        let mut visitor = Geo3dPolygonVisitor::new(&polygon);
        tree.intersect(&mut visitor).unwrap();
        let (visited, inside) = (visitor.visited, visitor.inside);
        let mut found = visitor.hits;
        found.sort_unstable();
        let expected: Vec<u64> = (0..n)
            .filter(|&id| polygon.contains(&points[id as usize]))
            .collect();
        assert!(!expected.is_empty(), "the test needs points inside");
        assert_eq!(found, expected);
        assert!(
            visited * 10 < n as usize,
            "tested {visited} of {n} points one by one, for {} hits",
            found.len()
        );
        assert!(inside > 0, "no cell was taken whole");
    }
}

/// The tests of the geo3d queries' checks from DocValues and of their
/// estimates (Issue #1951).
#[cfg(test)]
mod doc_values_tests {
    use super::*;
    use crate::data::{DataValue, GeoPoint};
    use crate::lexical::LexicalStore;
    use crate::lexical::core::field::{FieldOption, FloatOption, Geo3dOption, GeoOption};
    use crate::lexical::query::BooleanQuery;
    use crate::lexical::query::geo::{
        GeoBoundingBoxQuery, GeoDistanceQuery, GeoPolygonQuery, GeoPolylineQuery,
    };
    use crate::lexical::query::geo_doc_values::test_hooks::matchers_made;
    use crate::lexical::query::geo_doc_values::test_support::{
        self as support, MakeShape, Op, RelationCounting, check_against_walk, count, counted,
        random_boolean, readers, targets, term_and, top_hits, uniform,
    };
    use crate::lexical::query::graph_phrase::test_support::Lcg;
    use crate::lexical::query::term::TermQuery;
    use crate::util::ecef::wgs84_to_ecef;

    /// A store of `location`, a `Geo3d` field of `option`, and `body`, a
    /// text field, with each batch committed as a segment of its own.
    fn new_store(option: Geo3dOption, batches: Vec<Vec<Op>>) -> LexicalStore {
        support::new_store(FieldOption::Geo3d(option), batches)
    }

    /// A `Geo3d` field that holds several points per document.
    fn multi_valued() -> Geo3dOption {
        Geo3dOption {
            multi_valued: true,
            ..Geo3dOption::default()
        }
    }

    /// A point of the points' area: latitudes 37 to 38, longitudes 137 to
    /// 138, heights 0 to 10 km.
    fn in_area(rng: &mut Lcg) -> GeoEcefPoint {
        wgs84_to_ecef(
            37.0 + uniform(rng),
            137.0 + uniform(rng),
            10_000.0 * uniform(rng),
        )
    }

    /// The centers of the random spheres and of the boxes of size 0: in the
    /// points' area on the surface and 5 km up, near the north pole, and the
    /// Earth's center.
    fn centers() -> [GeoEcefPoint; 4] {
        [
            wgs84_to_ecef(37.5, 137.5, 0.0),
            wgs84_to_ecef(37.5, 137.5, 5_000.0),
            wgs84_to_ecef(89.95, 10.0, 0.0),
            GeoEcefPoint::new(0.0, 0.0, 0.0),
        ]
    }

    /// A random point: mostly in the points' area, some near the north
    /// pole, some exactly on one of [`centers`], some 0.5 m from one of the
    /// first two, within a distance of 1 m that a walk floors at 0, and
    /// some far out in space, 10,000 to 100,000 km above the area. (A
    /// document whose coordinate is not finite is refused when stored.)
    fn random_point(rng: &mut Lcg) -> GeoEcefPoint {
        match rng.below(12) {
            3 => {
                let center = centers()[rng.below(2) as usize];
                GeoEcefPoint::new(center.x + 0.5, center.y, center.z)
            }
            0 => wgs84_to_ecef(
                89.9 + 0.1 * uniform(rng),
                -180.0 + 360.0 * uniform(rng),
                1_000.0 * uniform(rng),
            ),
            1 => centers()[rng.below(4) as usize],
            2 => wgs84_to_ecef(
                37.0 + uniform(rng),
                137.0 + uniform(rng),
                1e7 + 9e7 * uniform(rng),
            ),
            _ => in_area(rng),
        }
    }

    /// A random location: none, one point, or two or three.
    fn random_location(rng: &mut Lcg) -> Option<DataValue> {
        match rng.below(6) {
            0 => None,
            1 => {
                let count = 2 + rng.below(2);
                Some(DataValue::GeoEcefArray(
                    (0..count).map(|_| random_point(rng)).collect(),
                ))
            }
            _ => Some(DataValue::GeoEcef(random_point(rng))),
        }
    }

    /// `segments` batches of [`support::random_batches`] with the locations
    /// of [`random_location`].
    fn random_batches(rng: &mut Lcg, segments: u64, per_segment: u64) -> Vec<Vec<Op>> {
        support::random_batches(rng, segments, per_segment, random_location)
    }

    /// The corners of a box around `center`, of half sides of up to `reach`
    /// metres.
    fn around(rng: &mut Lcg, center: GeoEcefPoint, reach: f64) -> (GeoEcefPoint, GeoEcefPoint) {
        let half = [
            reach * uniform(rng),
            reach * uniform(rng),
            reach * uniform(rng),
        ];
        (
            GeoEcefPoint::new(center.x - half[0], center.y - half[1], center.z - half[2]),
            GeoEcefPoint::new(center.x + half[0], center.y + half[1], center.z + half[2]),
        )
    }

    /// The smallest box that holds the corners of latitudes `min_lat` to
    /// `max_lat` and longitudes `min_lon` to `max_lon` at heights 0 and 10
    /// km.
    fn ecef_box(min_lat: f64, min_lon: f64, max_lat: f64, max_lon: f64) -> Geo3dBoundingBoxQuery {
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for lat in [min_lat, max_lat] {
            for lon in [min_lon, max_lon] {
                for height in [0.0, 10_000.0] {
                    let corner = wgs84_to_ecef(lat, lon, height);
                    for (dim, value) in [corner.x, corner.y, corner.z].into_iter().enumerate() {
                        low[dim] = low[dim].min(value);
                        high[dim] = high[dim].max(value);
                    }
                }
            }
        }
        Geo3dBoundingBoxQuery::new(
            "location",
            GeoEcefPoint::new(low[0], low[1], low[2]),
            GeoEcefPoint::new(high[0], high[1], high[2]),
        )
        .unwrap()
    }

    /// A random box: around a point of the points' area, of size 0 on one
    /// of [`centers`], from a point of the area to infinity, or the whole
    /// space.
    fn random_box(rng: &mut Lcg) -> Geo3dBoundingBoxQuery {
        let (min, max) = match rng.below(6) {
            0 => {
                let center = centers()[rng.below(4) as usize];
                (center, center)
            }
            1 => (
                GeoEcefPoint::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
                GeoEcefPoint::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
            ),
            2 => (
                in_area(rng),
                GeoEcefPoint::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
            ),
            _ => {
                let center = in_area(rng);
                around(rng, center, 50_000.0)
            }
        };
        Geo3dBoundingBoxQuery::new("location", min, max).unwrap()
    }

    /// A polygon query of 3 to 8 vertices on the surface, on a circle of
    /// `radius` degrees around (`lat`, `lon`), and half the time a hole of a
    /// third of the radius.
    fn regular_polygon(rng: &mut Lcg, lat: f64, lon: f64, radius: f64) -> Geo3dPolygonQuery {
        let ring = |rng: &mut Lcg, radius: f64| -> Vec<GeoEcefPoint> {
            let sides = 3 + rng.below(6);
            let turn = uniform(rng);
            (0..sides)
                .map(|i| {
                    let angle = std::f64::consts::TAU * (i as f64 + turn) / sides as f64;
                    wgs84_to_ecef(lat + radius * angle.sin(), lon + radius * angle.cos(), 0.0)
                })
                .collect()
        };
        let exterior = ring(rng, radius);
        let holes = if rng.below(2) == 0 {
            vec![ring(rng, radius / 3.0)]
        } else {
            vec![]
        };
        Geo3dPolygonQuery::new("location", Geo3dPolygon::new(exterior, holes).unwrap())
    }

    /// A polyline query from (`lat`, `lon`, `height`) through 1 to 4 edges
    /// or 20 to 40, each a random step of up to 0.05 degrees and 1 km in
    /// height, within `distance_m` metres.
    fn random_walk_polyline(
        rng: &mut Lcg,
        (lat, lon, height): (f64, f64, f64),
        distance_m: f64,
    ) -> Geo3dPolylineQuery {
        let edges = if rng.below(2) == 0 {
            1 + rng.below(4)
        } else {
            20 + rng.below(21)
        };
        let (mut lat, mut lon, mut height) = (lat, lon, height);
        let mut vertices = vec![wgs84_to_ecef(lat, lon, height)];
        for _ in 0..edges {
            lat += 0.1 * uniform(rng) - 0.05;
            lon += 0.1 * uniform(rng) - 0.05;
            height = (height + 2_000.0 * uniform(rng) - 1_000.0).max(0.0);
            vertices.push(wgs84_to_ecef(lat, lon, height));
        }
        Geo3dPolylineQuery::new(
            "location",
            Geo3dPolyline::new(vertices).unwrap(),
            distance_m,
        )
    }

    /// A latitude, a longitude and a height of the points' area.
    fn area_start(rng: &mut Lcg) -> (f64, f64, f64) {
        (
            37.0 + uniform(rng),
            137.0 + uniform(rng),
            10_000.0 * uniform(rng),
        )
    }

    /// The makers of random boxes ([`random_box`]), polygons with holes,
    /// and polylines of a few edges or many within distances of 0,
    /// negative, NaN and up to 80 km, those of a distance of 0 or less or
    /// NaN starting on the first of [`centers`], by name.
    fn random_shapes() -> [(&'static str, MakeShape); 3] {
        [
            ("box", |rng| Box::new(random_box(rng))),
            ("polygon", |rng| {
                let (lat, lon) = (37.0 + uniform(rng), 137.0 + uniform(rng));
                let radius = 0.05 + 0.8 * uniform(rng);
                Box::new(regular_polygon(rng, lat, lon, radius))
            }),
            ("polyline", |rng| {
                let distance =
                    [0.0, -1.0, f64::NAN, 1.0, 2_000.0, 20_000.0, 80_000.0][rng.below(7) as usize];
                let start = if distance > 0.0 {
                    area_start(rng)
                } else {
                    (37.5, 137.5, 0.0)
                };
                Box::new(random_walk_polyline(rng, start, distance))
            }),
        ]
    }

    /// Issue #1951: on random ECEF points (several per document, near the
    /// north pole, some on the spheres' centers, some far out in space) in
    /// six segments with deletions and ids put again, the
    /// check from DocValues of spheres of radii 0, negative, NaN, and small
    /// to the whole Earth, and of random boxes, polygons and polylines, of
    /// random boosts, finds what its walk of the tree finds, on the whole
    /// reader and on each segment's view: its two-phase moves land on the
    /// walk's matches, and asked about every id in turn, it matches exactly
    /// them, with the bits of the walk's scores. The boxes have a size of
    /// 0, infinite bounds or the whole space; the polygons have holes; the
    /// polylines within a distance of 0 or less or NaN start on a center.
    #[test]
    fn doc_values_find_the_matches_and_score_bits_of_the_walk_of_each_shape() {
        const RADII: [f64; 8] = [
            0.0,
            -1.0,
            f64::NAN,
            1.0,
            1_000.0,
            30_000.0,
            200_000.0,
            13_000_000.0,
        ];
        let mut rng = Lcg(19_515);
        let store = new_store(multi_valued(), random_batches(&mut rng, 6, 40));
        let (reader, views) = readers(&store);
        assert_eq!(views.len(), 6, "the premise: a segment per batch");
        let mut wrong = Vec::new();
        let mut seen: Vec<(&str, usize, usize)> = Vec::new();
        let (mut matched, mut scored) = (0, 0);
        for (c, center) in centers().into_iter().enumerate() {
            for (r, &radius) in RADII.iter().enumerate() {
                let query = Geo3dDistanceQuery::new("location", center, radius)
                    .with_boost([1.0, 0.5, 2.5][(c + r) % 3]);
                for (name, target) in targets(reader.as_ref(), &views) {
                    let label = format!("sphere {c}, radius {radius}, {name}");
                    let (found, checked) =
                        check_against_walk(&label, &query, target, 260, &mut rng, &mut wrong);
                    matched += found;
                    scored += checked;
                }
            }
        }
        seen.push(("sphere", matched, scored));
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

    /// The points a walk that relates the cells of `tree` as `relate` does
    /// takes whole, and those of the leaves it crosses.
    fn relation_counts(
        tree: &dyn crate::lexical::index::structures::bkd_tree::BKDTree,
        relate: &dyn Fn(&[f64], &[f64]) -> CellRelation,
    ) -> (u64, u64) {
        let mut visitor = RelationCounting {
            relate,
            inside: 0,
            crossed: 0,
        };
        tree.intersect(&mut visitor).unwrap();
        (visitor.inside, visitor.crossed)
    }

    /// A relation of a cell, from its least to its greatest corner, to a shape.
    type Relation<'a> = Box<dyn Fn(&[f64], &[f64]) -> CellRelation + 'a>;

    /// The relation of a cell to `query`'s shape that its estimate takes,
    /// for a geo3d query of each shape.
    fn estimate_relation(query: &dyn Query) -> Relation<'_> {
        let any = query.as_any();
        if let Some(sphere) = any.downcast_ref::<Geo3dDistanceQuery>() {
            let center = [sphere.center.x, sphere.center.y, sphere.center.z];
            let (_, radius_sq) = floored_radius(sphere.distance_m);
            Box::new(move |min, max| sphere_relation(min, max, &center, radius_sq))
        } else if let Some(bounding_box) = any.downcast_ref::<Geo3dBoundingBoxQuery>() {
            let (low, high) = bounding_box.corners();
            Box::new(move |min, max| closed_box_relation(min, max, &low, &high))
        } else if let Some(polygon) = any.downcast_ref::<Geo3dPolygonQuery>() {
            Box::new(|min, max| polygon.polygon.relate(min, max))
        } else if let Some(polyline) = any.downcast_ref::<Geo3dPolylineQuery>() {
            let (reach, _) = floored_radius(polyline.distance_m);
            Box::new(move |min, max| {
                if polyline.polyline.meets_box(min, max, reach) {
                    CellRelation::Crosses
                } else {
                    CellRelation::Outside
                }
            })
        } else {
            panic!("not a geo3d query: {}", query.description())
        }
    }

    /// Issue #1951: as
    /// [`doc_values_find_the_matches_and_score_bits_of_the_walk_of_each_shape`],
    /// on two segments of 2,000 documents, whose trees have several leaves,
    /// so that the walks prune the leaves apart from a shape, and take the
    /// cells inside a box or a polygon whole, without testing their points,
    /// while the check tests every point. Its shapes are larger, to hold
    /// whole cells.
    #[test]
    fn doc_values_find_what_a_walk_finds_over_the_leaves_it_prunes_and_takes_whole() {
        let mut rng = Lcg(19_516);
        let store = new_store(multi_valued(), random_batches(&mut rng, 2, 2_000));
        let (reader, views) = readers(&store);
        assert_eq!(views.len(), 2, "the premise: a segment per batch");
        let tree = reader.get_bkd_tree("location").unwrap().unwrap();
        let (_, total) = relation_counts(tree.as_ref(), &|_, _| CellRelation::Crosses);
        let shapes: [(&str, MakeShape); 4] = [
            ("sphere", |rng| {
                let center = in_area(rng);
                let radius = 5_000.0 + 60_000.0 * uniform(rng);
                Box::new(Geo3dDistanceQuery::new("location", center, radius))
            }),
            ("box", |rng| {
                let center = in_area(rng);
                let (min, max) = around(rng, center, 100_000.0);
                Box::new(Geo3dBoundingBoxQuery::new("location", min, max).unwrap())
            }),
            ("polygon", |rng| {
                let (lat, lon) = (37.0 + uniform(rng), 137.0 + uniform(rng));
                let radius = 0.3 + 1.5 * uniform(rng);
                Box::new(regular_polygon(rng, lat, lon, radius))
            }),
            ("polyline", |rng| {
                let start = area_start(rng);
                let distance = 2_000.0 + 28_000.0 * uniform(rng);
                Box::new(random_walk_polyline(rng, start, distance))
            }),
        ];
        let mut wrong = Vec::new();
        let mut seen: Vec<(&str, usize, usize, u64, u64)> = Vec::new();
        for (name, make) in shapes {
            let (mut matched, mut scored, mut pruned, mut taken_whole) = (0, 0, 0, 0);
            for case in 0..30 {
                let mut query = make(&mut rng);
                query.set_boost([1.0, 0.5, 2.5][case % 3]);
                let walk_relation: Option<Relation<'_>> = match name {
                    "box" | "polygon" => Some(estimate_relation(query.as_ref())),
                    _ => None,
                };
                if let Some(relate) = walk_relation {
                    let (inside, crossed) = relation_counts(tree.as_ref(), relate.as_ref());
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
            seen.push((name, matched, scored, pruned, taken_whole));
        }
        assert!(
            seen.iter()
                .all(|&(_, matched, scored, _, _)| matched > 300 && scored > 300)
                && seen
                    .iter()
                    .filter(|seen| seen.0 == "box" || seen.0 == "polygon")
                    .all(|&(_, _, _, pruned, taken_whole)| pruned > 0 && taken_whole > 0),
            "the premise: matches, ids scored, and of the walks of the boxes and the \
             polygons over {total} points, those pruned and taken whole: {seen:?}"
        );
        assert!(
            wrong.is_empty(),
            "{} wrong: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// Issue #1951: on 20,000 random points of the points' area in one
    /// segment (about 40 leaves), the estimate of random spheres, boxes,
    /// polygons and polylines counts every point of the cells a walk with
    /// the shape's relation takes whole, and at least half and at most all
    /// of those of the leaves it crosses: a sphere's by the nearest and the
    /// farthest point of a cell, a box's as its range search relates cells,
    /// a polygon's as [`Geo3dPolygon::relate`] tells, a polyline's as its
    /// visitor relates cells, never taking one whole, within a distance
    /// floored at 0 as its walk takes it.
    #[test]
    fn each_shapes_estimate_lies_between_the_points_its_walk_takes_and_crosses() {
        let mut rng = Lcg(19_517);
        let batch = (0..20_000)
            .map(|id| {
                let point = in_area(&mut rng);
                Op::Put(id, "every".to_string(), Some(DataValue::GeoEcef(point)))
            })
            .collect();
        let store = new_store(Geo3dOption::default(), vec![batch]);
        let (reader, _) = readers(&store);
        let tree = reader.get_bkd_tree("location").unwrap().unwrap();
        let mut wrong = Vec::new();
        let mut seen = [(0_u64, 0_u64); 4];
        for _ in 0..30 {
            let center = in_area(&mut rng);
            let radius = match rng.below(6) {
                0 => [f64::NAN, -1.0][rng.below(2) as usize],
                _ => 10_000.0 + 70_000.0 * uniform(&mut rng),
            };
            let sphere: Box<dyn Query> =
                Box::new(Geo3dDistanceQuery::new("location", center, radius));
            let center = in_area(&mut rng);
            let (min, max) = around(&mut rng, center, 60_000.0);
            let bounding_box: Box<dyn Query> =
                Box::new(Geo3dBoundingBoxQuery::new("location", min, max).unwrap());
            let (lat, lon, height) = area_start(&mut rng);
            let radius = 0.1 + 0.5 * uniform(&mut rng);
            let polygon: Box<dyn Query> = Box::new(regular_polygon(&mut rng, lat, lon, radius));
            let distance = [f64::NAN, -1.0, 2_000.0, 10_000.0, 30_000.0][rng.below(5) as usize];
            let polyline: Box<dyn Query> =
                Box::new(random_walk_polyline(&mut rng, (lat, lon, height), distance));
            for (shape, query) in [sphere, bounding_box, polygon, polyline]
                .into_iter()
                .enumerate()
            {
                let (inside, crossed) =
                    relation_counts(tree.as_ref(), estimate_relation(query.as_ref()).as_ref());
                seen[shape].0 += inside;
                seen[shape].1 += crossed;
                let estimate = query
                    .index_cost_estimate(reader.as_ref())
                    .unwrap()
                    .expect("an estimate");
                if estimate < inside
                    || estimate > inside + crossed
                    || 2 * (estimate - inside) < crossed
                {
                    wrong.push(format!(
                        "{}: estimate {estimate}, {inside} inside, {crossed} crossed",
                        query.description()
                    ));
                }
            }
        }
        assert!(
            seen[0].0 > 0
                && seen[1].0 > 0
                && seen[2].0 > 0
                && seen.iter().all(|&(_, crossed)| crossed > 0),
            "the premise: points inside and crossed of the sphere, box, polygon and \
             polyline: {seen:?}"
        );
        assert!(
            wrong.is_empty(),
            "{} wrong: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// Issue #1951: on random cells around random spheres, of radii 0,
    /// negative and NaN, which the walk floors at 0, and small to large,
    /// the relation a sphere's estimate takes prunes exactly the cells its
    /// walk prunes, by their nearest point, and takes a cell inside exactly
    /// when its farthest corner is within the radius; and on random boxes,
    /// some equal to the cell, some of size 0 on a corner of it, the
    /// relation a box's estimate takes is that of its range search.
    #[test]
    fn the_estimates_relate_cells_as_the_walks_do() {
        use crate::lexical::index::structures::visitor::RangeQueryVisitor;

        let mut rng = Lcg(19_520);
        let mut wrong = Vec::new();
        let (mut spheres, mut boxes) = ([0_usize; 3], [0_usize; 3]);
        let index = |relation: CellRelation| match relation {
            CellRelation::Outside => 0,
            CellRelation::Inside => 1,
            CellRelation::Crosses => 2,
        };
        for case in 0..3_000 {
            let corner = in_area(&mut rng);
            let (low, high) = around(&mut rng, corner, 30_000.0);
            let (min, max) = ([low.x, low.y, low.z], [high.x, high.y, high.z]);
            let cell = AABB::new(min.to_vec(), max.to_vec()).unwrap();

            let center = in_area(&mut rng);
            let radius = [0.0, -1.0, f64::NAN, 5_000.0, 20_000.0, 60_000.0, 100_000.0]
                [rng.below(7) as usize];
            let visitor = SphereVisitor::new(center, radius);
            let farthest_sq = (0..8)
                .map(|i| {
                    let corner = [
                        if i & 1 == 0 { min[0] } else { max[0] },
                        if i & 2 == 0 { min[1] } else { max[1] },
                        if i & 4 == 0 { min[2] } else { max[2] },
                    ];
                    point_distance_sq(&corner, &center)
                })
                .fold(0.0, f64::max);
            let want = if visitor.compare(&cell) == CellRelation::Outside {
                CellRelation::Outside
            } else if farthest_sq <= visitor.radius_sq {
                CellRelation::Inside
            } else {
                CellRelation::Crosses
            };
            let (_, radius_sq) = floored_radius(radius);
            let got = sphere_relation(&min, &max, &visitor.center, radius_sq);
            spheres[index(want)] += 1;
            if got != want {
                wrong.push(format!("sphere case {case}: {got:?}, want {want:?}"));
            }

            let (box_low, box_high) = match rng.below(4) {
                0 => (min, max),
                1 => (min, min),
                _ => {
                    let corner = in_area(&mut rng);
                    let (low, high) = around(&mut rng, corner, 40_000.0);
                    ([low.x, low.y, low.z], [high.x, high.y, high.z])
                }
            };
            let want = RangeQueryVisitor::new(&box_low.map(Some), &box_high.map(Some), true, true)
                .compare(&cell);
            let got = closed_box_relation(&min, &max, &box_low, &box_high);
            boxes[index(want)] += 1;
            if got != want {
                wrong.push(format!("box case {case}: {got:?}, want {want:?}"));
            }
        }
        assert!(
            spheres.iter().chain(&boxes).all(|&seen| seen > 50),
            "the premise: cells outside, inside and crossed of the spheres {spheres:?} \
             and of the boxes {boxes:?}"
        );
        assert!(
            wrong.is_empty(),
            "{} wrong: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// One segment of 600 documents with `location`, a field of `option`
    /// holding `value(id)`.
    fn store_of(option: FieldOption, value: impl Fn(u64) -> DataValue) -> LexicalStore {
        let batch = (0..600)
            .map(|id| Op::Put(id, "every".to_string(), Some(value(id))))
            .collect();
        support::new_store(option, vec![batch])
    }

    /// The dimensions of the cells of the tree of `location` in `store`.
    fn tree_dimensions(store: &LexicalStore) -> usize {
        let (reader, _) = readers(store);
        let tree = reader.get_bkd_tree("location").unwrap().unwrap();
        let dimensions = std::cell::Cell::new(0);
        tree.estimate_point_count(&|min, _max| {
            dimensions.set(min.len());
            CellRelation::Crosses
        })
        .unwrap();
        dimensions.get()
    }

    /// Issue #1951: a geo3d query of each shape on a `Geo` field, whose tree
    /// has two dimensions, or on a numeric field, of one, gives no estimate
    /// and no check from DocValues, rather than relating cells of fewer
    /// dimensions as cells of three and indexing past them; and a 2D geo
    /// query of each shape on a `Geo3d` field gives neither. Their walks
    /// expect their own dimensions and are not run here.
    #[test]
    fn a_geo_query_on_a_field_of_other_dimensions_gives_no_estimate_nor_check() {
        let lat = |id: u64| 37.0 + id as f64 / 600.0;
        let geo = store_of(FieldOption::Geo(GeoOption::default()), |id| {
            DataValue::Geo(GeoPoint::new(lat(id), 137.5))
        });
        let numeric = store_of(FieldOption::Float(FloatOption::default()), |id| {
            DataValue::Float64(id as f64)
        });
        let ecef = store_of(FieldOption::Geo3d(Geo3dOption::default()), |id| {
            DataValue::GeoEcef(wgs84_to_ecef(lat(id), 137.5, 0.0))
        });
        assert_eq!(
            [
                tree_dimensions(&geo),
                tree_dimensions(&numeric),
                tree_dimensions(&ecef)
            ],
            [2, 1, 3],
            "the premise: the dimensions of the trees"
        );
        let lat_lon_shapes: Vec<(&str, Box<dyn Query>)> = vec![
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
                    GeoBoundingBoxQuery::within_bounding_box("location", 37.0, 137.0, 38.0, 138.0)
                        .unwrap(),
                ),
            ),
            (
                "polygon",
                Box::new(
                    GeoPolygonQuery::within_polygon(
                        "location",
                        &[(37.0, 137.0), (37.0, 138.0), (38.0, 137.5)],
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
                        &[(37.0, 137.5), (38.0, 137.5)],
                        10_000.0,
                    )
                    .unwrap(),
                ),
            ),
        ];
        let cases = [
            ("geo3d", large_shapes(), "a Geo field", &geo),
            ("geo3d", large_shapes(), "a numeric field", &numeric),
            ("2D", lat_lon_shapes, "a Geo3d field", &ecef),
        ];
        for (kind, shapes, field, store) in cases {
            let (reader, _) = readers(store);
            for (name, shape) in &shapes {
                assert_eq!(
                    shape.index_cost_estimate(reader.as_ref()).unwrap(),
                    None,
                    "{kind} {name} on {field}: an estimate"
                );
                assert!(
                    shape
                        .doc_values_matcher_scorer(reader.as_ref(), 0, u64::MAX)
                        .unwrap()
                        .is_none(),
                    "{kind} {name} on {field}: a check from DocValues"
                );
            }
        }
    }

    /// Issue #1951: the columns of a `Geo3d` field hold the 3D points of its
    /// trees, one per `GeoEcef` and each element of a `GeoEcefArray`, over
    /// segments with deletions and ids put again, on the whole reader and
    /// each segment's view; they hold none of the 2D points a `Geo` query
    /// checks. Those of a `Geo` field hold its 2D points and none of the 3D
    /// ones; and no other number of dimensions holds.
    #[test]
    fn the_columns_of_a_geo3d_field_hold_the_trees_ecef_points() {
        let mut rng = Lcg(19_518);
        let ecef = new_store(multi_valued(), random_batches(&mut rng, 3, 50));
        let geo = store_of(FieldOption::Geo(GeoOption::default()), |id| {
            DataValue::Geo(GeoPoint::new(37.0 + id as f64 / 600.0, 137.5))
        });
        let mut checked = 0;
        for (field, store, want) in [
            ("Geo3d", &ecef, [false, false, true, false]),
            ("Geo", &geo, [false, true, false, false]),
        ] {
            let (reader, views) = readers(store);
            for (name, target) in targets(reader.as_ref(), &views) {
                let holds: Vec<bool> = (1..=4)
                    .map(|dimensions| {
                        target
                            .point_doc_values("location", dimensions)
                            .unwrap()
                            .is_some_and(|values| values.hold_the_trees_points())
                    })
                    .collect();
                assert_eq!(holds, want, "{field}, {name}");
                checked += 1;
            }
        }
        assert_eq!(checked, 6, "the premise: three segments and one");
    }

    /// Issue #1951: a merge copies a segment's points from its tree and
    /// writes its column from the stored values. Documents put while
    /// `location` was not stored keep their points but have no values once
    /// merged with documents put after `stored` was turned on, so the merged
    /// segment's column holds fewer points than its tree. A rare term AND a
    /// sphere then keeps the walk and finds every document, where a check
    /// from the column would miss the first ones.
    #[test]
    fn a_merged_segment_whose_column_lacks_points_keeps_the_tree() {
        let put = |ids: std::ops::Range<u64>| -> Vec<Op> {
            ids.map(|id| {
                let body = if id.is_multiple_of(10) {
                    "every rare"
                } else {
                    "every"
                };
                let point = wgs84_to_ecef(37.5 + (id % 7) as f64 * 0.001, 137.5, 0.0);
                Op::Put(id, body.to_string(), Some(DataValue::GeoEcef(point)))
            })
            .collect()
        };
        let store = new_store(Geo3dOption::default().stored(false), vec![put(0..100)]);
        store
            .update_field_option("location", FieldOption::Geo3d(Geo3dOption::default()))
            .unwrap();
        for op in put(100..200) {
            if let Op::Put(id, body, Some(location)) = op {
                let doc = crate::data::Document::builder()
                    .add_text("body", body)
                    .add_field("location", location);
                store.upsert_document(id, doc.build()).unwrap();
            }
        }
        store.commit().unwrap();
        store.optimize().unwrap();
        let (reader, views) = readers(&store);
        assert_eq!(views.len(), 1, "the premise: one merged segment");
        let values = reader.point_doc_values("location", 3).unwrap().unwrap();
        assert!(
            !values.hold_the_trees_points(),
            "the premise: the column lacks the first documents' points"
        );

        let sphere = Geo3dDistanceQuery::new("location", wgs84_to_ecef(37.5, 137.5, 0.0), 50_000.0);
        let query = term_and("rare", &sphere, false);
        let oracle = term_and("rare", &sphere, true);
        let (got, [walked, estimated, made, _]) = counted(|| count(&store, &query));
        assert!(estimated >= 1, "{estimated} estimates");
        assert_eq!((walked, made), (1, 0), "walks and DocValues matchers made");
        assert_eq!(got, 20);
        assert_eq!(got, count(&store, &oracle));
    }

    /// One segment of 3,000 documents: `body` has "rare" in every 300th (10
    /// of them), "common" in every other (1,500), and "every" in all;
    /// `location`, a `Geo3d` field of `option`, a random point of the
    /// points' area.
    fn lead_store(option: Geo3dOption) -> LexicalStore {
        let mut rng = Lcg(3_000);
        let batch = (0..3_000_u64)
            .map(|id| {
                let mut body = vec!["every"];
                if id.is_multiple_of(300) {
                    body.push("rare");
                }
                if id.is_multiple_of(2) {
                    body.push("common");
                }
                let point = in_area(&mut rng);
                Op::Put(id, body.join(" "), Some(DataValue::GeoEcef(point)))
            })
            .collect();
        new_store(option, vec![batch])
    }

    /// A geo3d query of each shape that holds most of [`lead_store`]'s
    /// points, by name.
    fn large_shapes() -> Vec<(&'static str, Box<dyn Query>)> {
        let surface = |points: &[(f64, f64)]| -> Vec<GeoEcefPoint> {
            points
                .iter()
                .map(|&(lat, lon)| wgs84_to_ecef(lat, lon, 0.0))
                .collect()
        };
        vec![
            (
                "sphere",
                Box::new(Geo3dDistanceQuery::new(
                    "location",
                    wgs84_to_ecef(37.5, 137.5, 5_000.0),
                    50_000.0,
                )),
            ),
            ("box", Box::new(ecef_box(37.05, 137.05, 37.95, 137.95))),
            (
                "polygon",
                Box::new(Geo3dPolygonQuery::new(
                    "location",
                    Geo3dPolygon::new(
                        surface(&[
                            (37.05, 137.05),
                            (37.05, 137.95),
                            (37.95, 137.95),
                            (37.95, 137.05),
                        ]),
                        vec![],
                    )
                    .unwrap(),
                )),
            ),
            (
                "polyline",
                Box::new(Geo3dPolylineQuery::new(
                    "location",
                    Geo3dPolyline::new(vec![
                        wgs84_to_ecef(37.0, 137.5, 5_000.0),
                        wgs84_to_ecef(37.5, 137.6, 5_000.0),
                        wgs84_to_ecef(38.0, 137.5, 5_000.0),
                    ])
                    .unwrap(),
                    35_000.0,
                )),
            ),
        ]
    }

    /// A geo3d query of each shape that holds a few of [`lead_store`]'s
    /// points at most, by name.
    fn small_shapes() -> Vec<(&'static str, Box<dyn Query>)> {
        vec![
            (
                "sphere",
                Box::new(Geo3dDistanceQuery::new(
                    "location",
                    wgs84_to_ecef(37.5, 137.5, 5_000.0),
                    2_000.0,
                )),
            ),
            ("box", Box::new(ecef_box(37.5, 137.5, 37.52, 137.52))),
            (
                "polygon",
                Box::new(Geo3dPolygonQuery::new(
                    "location",
                    Geo3dPolygon::new(
                        vec![
                            wgs84_to_ecef(37.5, 137.5, 0.0),
                            wgs84_to_ecef(37.5, 137.52, 0.0),
                            wgs84_to_ecef(37.52, 137.51, 0.0),
                        ],
                        vec![],
                    )
                    .unwrap(),
                )),
            ),
            (
                "polyline",
                Box::new(Geo3dPolylineQuery::new(
                    "location",
                    Geo3dPolyline::new(vec![
                        wgs84_to_ecef(37.5, 137.5, 5_000.0),
                        wgs84_to_ecef(37.51, 137.51, 5_000.0),
                    ])
                    .unwrap(),
                    200.0,
                )),
            ),
        ]
    }

    /// Issue #1951: a geo3d clause of each shape checks from DocValues when
    /// its lead has fewer documents than the estimate times its documents
    /// per point, one for a sphere and a polyline and a quarter for a box
    /// and a polygon, and keeps its tree from there.
    #[test]
    fn each_shape_checks_from_doc_values_below_its_documents_per_point() {
        let store = lead_store(Geo3dOption::default());
        let (reader, _) = readers(&store);
        let mut names = Vec::new();
        for (name, shape) in large_shapes() {
            // The lead that stops paying against an estimate of 12,000.
            let threshold = match name {
                "box" | "polygon" => 3_000,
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
        assert_eq!(names, ["sphere", "box", "polygon", "polyline"]);
    }

    /// Issue #1951: a rare term (10 documents) leading a geo3d clause of
    /// each shape that holds most of the points walks no tree, counted or
    /// searched for its top 10: the geo3d clause checks the term's
    /// documents from DocValues, and the results are those of its walk.
    /// Either runs once in a search too, whose scores come from the matcher
    /// that found the documents (Issue #2121).
    #[test]
    fn a_rare_lead_does_not_walk_the_tree() {
        let store = lead_store(Geo3dOption::default());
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
            assert_eq!(made, 1, "{name}: DocValues matchers made");
            assert!(
                (1..=10).contains(&checked),
                "{name}: {checked} documents checked"
            );
            let (want, [walked, ..]) = counted(|| top_hits(&store, &oracle, 10));
            assert_eq!(
                walked, 1,
                "{name}: the premise: the walks of the oracle's search"
            );
            assert_eq!(got, want, "{name}");
        }
    }

    /// Issue #1951: a geo3d clause of each shape excluded by `MustNot` after
    /// a rare term, or wrapped in a `ConstantScoreQuery` beside one, checks
    /// the term's documents from DocValues and walks no tree; see
    /// [`support::check_excluded_and_wrapped_clauses`].
    #[test]
    fn excluded_and_wrapped_geo3d_clauses_check_the_lead_s_documents() {
        let store = lead_store(Geo3dOption::default());
        support::check_excluded_and_wrapped_clauses(&store, large_shapes(), small_shapes());
    }

    /// Issue #1951: a geo3d clause of each shape that holds a few points,
    /// which leads a common term (1,500 documents), keeps its walk of the
    /// tree; so does one alone, or a `Should` clause with no clause that
    /// every match must match, which estimates nothing; and so does one on
    /// a field without DocValues, or not stored, under a rare lead, finding
    /// what it finds with them.
    #[test]
    fn a_geo3d_clause_keeps_the_tree_where_no_check_pays_or_can_be_made() {
        let store = lead_store(Geo3dOption::default());
        for (name, shape) in small_shapes() {
            let query = term_and("common", shape.as_ref(), false);
            let oracle = term_and("common", shape.as_ref(), true);
            let (got, [walked, estimated, made, _]) = counted(|| count(&store, &query));
            assert_eq!(
                (walked, made),
                (1, 0),
                "{name} leading: walks and DocValues matchers made"
            );
            assert!(estimated >= 1, "{name} leading: {estimated} estimates");
            assert_eq!(got, count(&store, &oracle), "{name} leading");
            let (got, [walked, _, made, _]) = counted(|| top_hits(&store, &query, 10));
            assert_eq!(
                (walked, made),
                (1, 0),
                "{name} leading: walks and DocValues matchers made"
            );
            assert_eq!(got, top_hits(&store, &oracle, 10), "{name} leading");
        }

        for (name, shape) in large_shapes() {
            let (hits, [walked, estimated, made, _]) = counted(|| count(&store, shape.as_ref()));
            assert!(hits > 1_000, "{name} alone: {hits} hits");
            assert_eq!(
                (walked, estimated, made),
                (1, 0, 0),
                "{name} alone: walks, estimates, made"
            );
            let mut either = BooleanQuery::new();
            either.add_should(Box::new(TermQuery::new("body", "rare")));
            either.add_should(shape.clone_box());
            let (_, [walked, estimated, made, _]) = counted(|| top_hits(&store, &either, 10));
            assert!(walked >= 1, "{name} as Should: {walked} walks");
            assert_eq!(
                (estimated, made),
                (0, 0),
                "{name} as Should: estimates and DocValues matchers made"
            );
        }

        let without = [
            (
                "doc_values(false)",
                lead_store(Geo3dOption::default().doc_values(false)),
            ),
            (
                "stored(false)",
                lead_store(Geo3dOption::default().stored(false)),
            ),
        ];
        for (name, shape) in large_shapes() {
            let query = term_and("rare", shape.as_ref(), false);
            let want = count(&store, &query);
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

    /// The makers of random geo3d queries of each shape in the points'
    /// area, by name: spheres of 5 to 200 km, boxes of half sides of up to
    /// 60 km, pentagons to octagons, and polylines of a few edges or many
    /// within 2 to 80 km; and a fifth of the spheres and the polylines on
    /// the first of [`centers`] within a distance of 0, negative or NaN, and
    /// a fifth of the boxes of size 0 on one of [`centers`].
    fn area_shapes() -> Vec<(&'static str, MakeShape)> {
        vec![
            ("sphere", |rng| {
                let (center, radius) = if rng.below(5) == 0 {
                    (centers()[0], [0.0, -1.0, f64::NAN][rng.below(3) as usize])
                } else {
                    let center = in_area(rng);
                    let radius = [5_000.0, 30_000.0, 80_000.0, 200_000.0][rng.below(4) as usize];
                    (center, radius)
                };
                Box::new(Geo3dDistanceQuery::new("location", center, radius))
            }),
            ("box", |rng| {
                let (min, max) = if rng.below(5) == 0 {
                    let center = centers()[rng.below(4) as usize];
                    (center, center)
                } else {
                    let center = in_area(rng);
                    around(rng, center, 60_000.0)
                };
                Box::new(Geo3dBoundingBoxQuery::new("location", min, max).unwrap())
            }),
            ("polygon", |rng| {
                let (lat, lon) = (37.0 + uniform(rng), 137.0 + uniform(rng));
                let radius = 0.05 + 0.5 * uniform(rng);
                Box::new(regular_polygon(rng, lat, lon, radius))
            }),
            ("polyline", |rng| {
                let (start, distance) = if rng.below(5) == 0 {
                    (
                        (37.5, 137.5, 0.0),
                        [0.0, -1.0, f64::NAN][rng.below(3) as usize],
                    )
                } else {
                    let start = area_start(rng);
                    let distance = [2_000.0, 10_000.0, 30_000.0, 80_000.0][rng.below(4) as usize];
                    (start, distance)
                };
                Box::new(random_walk_polyline(rng, start, distance))
            }),
        ]
    }

    /// Issue #1951: random boolean queries of terms and geo3d clauses of
    /// each shape over five segments with deletions and ids put again give
    /// the documents, the bits of the scores and the counts of the same
    /// queries whose geo3d clauses keep their walks, through the searcher's
    /// fanout over the segments. For each shape, made on the whole reader,
    /// some of them check a geo3d clause from DocValues, and some keep
    /// every walk; made on the segments' views, as the fanout makes them,
    /// some check from DocValues too.
    #[test]
    fn conjunctions_with_a_geo3d_clause_score_as_before_over_segments() {
        let mut rng = Lcg(19_519);
        let store = new_store(multi_valued(), random_batches(&mut rng, 5, 120));
        let (reader, views) = readers(&store);
        assert_eq!(views.len(), 5, "the premise: a segment per batch");
        let mut wrong = Vec::new();
        let (mut excluded_checked, mut wrapped_checked) = (0, 0);
        for (name, shape) in area_shapes() {
            let (mut checked, mut walked, mut checked_on_views) = (0, 0, 0);
            for case in 0..80 {
                let (query, oracle, geo) = random_boolean(&mut rng, shape);
                let made = matchers_made();
                query.matcher(reader.as_ref()).unwrap();
                query.scorer(reader.as_ref()).unwrap();
                if matchers_made() > made {
                    checked += 1;
                    excluded_checked += usize::from(geo.only_excluded);
                    wrapped_checked += usize::from(geo.only_wrapped);
                } else if geo.any {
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
                for limit in [10, 1_000] {
                    if top_hits(&store, &query, limit) != top_hits(&store, &oracle, limit) {
                        wrong.push(format!("{label}: the top {limit} hits differ"));
                    }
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
        if excluded_checked < 5 || wrapped_checked < 5 {
            wrong.push(format!(
                "the premise: {excluded_checked} queries checked from DocValues with excluded \
                 geo clauses only, {wrapped_checked} with wrapped ones only"
            ));
        }
        assert!(
            wrong.is_empty(),
            "{} wrong: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }

    /// Issue #1951: a geo3d match scores 1 at distance 0, falling linearly
    /// to 0 at the query's distance, and 0 for a distance of 0 or less or
    /// NaN; the walks take a negative or NaN distance as 0.
    #[test]
    fn sphere_score_and_the_floored_radius() {
        assert_eq!(sphere_score(0.0, 10.0), 1.0);
        assert_eq!(sphere_score(5.0, 10.0), 0.5);
        assert_eq!(sphere_score(20.0, 10.0), 0.0);
        assert_eq!(sphere_score(0.0, 0.0), 0.0);
        assert_eq!(sphere_score(0.0, -1.0), 0.0);
        assert_eq!(sphere_score(0.0, f64::NAN).to_bits(), 0.0_f32.to_bits());
        assert_eq!(floored_radius(3.0), (3.0, 9.0));
        assert_eq!(floored_radius(-1.0), (0.0, 0.0));
        assert_eq!(floored_radius(f64::NAN), (0.0, 0.0));
    }
}
