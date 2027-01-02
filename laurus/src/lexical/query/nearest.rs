//! The `k` documents nearest to a center, among those that the clauses beside
//! the query leave (Issue #2142).
//!
//! A nearest query ([`GeoNearestQuery`](super::GeoNearestQuery),
//! [`Geo3dNearestQuery`](super::Geo3dNearestQuery)) does not decide a
//! document's match from that document alone: it picks `k` documents by
//! comparing them. Which documents it may pick among is not its own to know,
//! but that of the queries that hold it: of `+category:cafe +nearest`, the
//! `k` nearest cafes. So a search picks the documents first, once, over the
//! whole index: it asks its query for
//! [`pick_nearest`](super::Query::pick_nearest), a Boolean query adds its
//! other clauses to the [`NearestScope`] of the nearest queries it holds, and
//! each of them is replaced by the documents it picks, with their scores.
//!
//! The documents are looked for in the order of their distance
//! ([`BKDTree::nearest_leaves`]), a number of them at a time, each time
//! keeping those that match the clauses, until `k` do. When few documents
//! match the clauses, their distances are measured instead, from DocValues.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use roaring::RoaringTreemap;

use crate::data::{DataValue, GeoPoint};
use crate::engine::interrupt::{Interrupt, Site};
use crate::error::Result;
use crate::lexical::index::inverted::filter_docs::FilterDocs;
use crate::lexical::index::structures::bkd_tree::{BKDTree, NearestLeaves};
use crate::lexical::query::Query;
use crate::lexical::query::boolean::{BooleanClause, BooleanQuery, Occur};
use crate::lexical::query::geo::{EARTH_RADIUS_M, ScoresByDoc};
use crate::lexical::query::matcher::{Matcher, PreComputedMatcher, most_docs};
use crate::lexical::query::scorer::{ConstantScorer, Scorer};
use crate::lexical::reader::{LexicalIndexReader, PointDocValues, scan_doc_ids};

/// How many documents are looked at first, for each of the `k` asked for.
///
/// Of 4, 8, 16 and 32, 16 took the least time over the 1,000,000 points of
/// Issue #2142, in one segment and in 100, beside clauses that match from
/// 0.01% to all of the documents: a clause that matches a tenth of them has
/// its `k` in the first round, and looking at more at once costs little, as
/// they come from the same leaves.
const LOOKED_AT_PER_K: usize = 16;

/// The fewest documents looked at first, about a quarter of a leaf.
const LOOKED_AT_LEAST: usize = 128;

/// How many times more documents each round looks at than the one before.
const GROWTH: usize = 8;

/// How many documents that match the clauses are measured from DocValues in
/// the time it takes to look at one in the order of distance and to match it:
/// with fewer than that left, all of them are measured.
const MEASURED_PER_LOOKED_AT: u64 = 3;

/// Which documents the nearest queries that a query holds may pick, as
/// [`Query::pick_nearest`] passes it down (Issue #2142): those that match the
/// clauses beside them, in every Boolean query around them.
///
/// The default is every document of the reader.
#[derive(Debug, Clone, Default)]
pub struct NearestScope {
    /// The clauses a document must match to be picked; every document when it
    /// has none.
    clauses: BooleanQuery,
    /// Whether a pick that reaches the time limit of a search that allows
    /// partial results keeps the documents it has found.
    keeps_at_cut: bool,
    /// What the picks of this scope, and of those narrowed from it, found.
    picks: Rc<RefCell<Picks>>,
}

/// What the picks under one search found.
#[derive(Debug, Default)]
struct Picks {
    /// The documents picked.
    docs: Vec<u64>,
    /// Whether a pick stopped at the time limit, with fewer documents than
    /// it would have found.
    cut: bool,
}

impl NearestScope {
    /// The scope of a search, whose picks keep the documents they have found
    /// when a search that allows partial results reaches its time limit
    /// (Issue #1980). The search then looks at no other document
    /// ([`picked_docs`](Self::picked_docs)).
    pub(crate) fn of_search() -> Self {
        NearestScope {
            keeps_at_cut: true,
            ..Self::default()
        }
    }

    /// This scope, of the documents that also match `clauses`, each by its
    /// [`Occur`]: what a compound query passes to the queries it holds.
    ///
    /// A clause that holds a nearest query is not one to pass: two nearest
    /// queries do not narrow each other.
    ///
    /// # Arguments
    ///
    /// * `clauses` - The compound query's clauses that a document must match,
    ///   or must not, to be a match of it. `Should` clauses go in a Boolean
    ///   query of their own that requires some of them.
    pub fn narrowed_by(&self, clauses: impl IntoIterator<Item = BooleanClause>) -> Self {
        let mut narrowed = self.clone();
        for clause in clauses {
            narrowed.clauses.add_clause(clause);
        }
        narrowed
    }

    /// This scope, for a clause whose partial documents would be wrong, such
    /// as a `MustNot` one: a pick that reaches the time limit fails, as in
    /// [`Interrupt::strict`].
    pub(crate) fn strict(&self) -> Self {
        NearestScope {
            keeps_at_cut: false,
            ..self.clone()
        }
    }

    /// Whether a pick stopped at the time limit, with fewer documents than it
    /// would have found.
    pub(crate) fn was_cut(&self) -> bool {
        self.picks.borrow().cut
    }

    /// The documents that the picks found, in no order, each once for every
    /// nearest query that picked it.
    pub(crate) fn picked_docs(&self) -> Vec<u64> {
        self.picks.borrow().docs.clone()
    }

    /// The clauses a document must match, or `None` when it may be any.
    fn clauses(&self) -> Option<&BooleanQuery> {
        (!self.clauses.is_empty()).then_some(&self.clauses)
    }
}

/// How the points of a kind of field are measured from a center.
pub(crate) trait NearestSpace {
    /// The coordinates of a point.
    const DIMENSIONS: usize;

    /// Whether the documents of a reader that has no tree of the field are
    /// measured from their stored values ([`stored_distance`]).
    ///
    /// [`stored_distance`]: Self::stored_distance
    const READS_STORED: bool;

    /// What [`outside`](Self::outside) needs to know of a distance.
    type Reach;

    /// The distance from the center to `point`, in meters.
    fn distance(&self, point: &[f64]) -> f64;

    /// A lower bound of the [`distance`](Self::distance) of every point of the
    /// cell from `min` to `max`.
    fn cell_distance(&self, min: &[f64], max: &[f64]) -> f64;

    /// What tells the points farther than `distance` without measuring them.
    fn reach(&self, distance: f64) -> Self::Reach;

    /// Whether `point` is farther than the distance of `reach`. `false` when
    /// only measuring it can tell.
    fn outside(&self, reach: &Self::Reach, point: &[f64]) -> bool;

    /// The distance of the nearest of a stored value's points, or `None` when
    /// it has none of this kind.
    fn stored_distance(&self, value: &DataValue) -> Option<f64>;
}

/// The distance in `space` of the nearest of `points`, the coordinates of one
/// after those of another, or `None` when there are none.
pub(crate) fn nearest_distance<S: NearestSpace>(space: &S, points: &[f64]) -> Option<f64> {
    points
        .chunks_exact(S::DIMENSIONS)
        .map(|point| space.distance(point))
        .min_by(f64::total_cmp)
}

/// The points of a `Geo` field, latitude and longitude, by their great-circle
/// distance from a center ([`GeoPoint::distance_to`]).
#[derive(Debug)]
pub(crate) struct Sphere {
    /// The point the distances are from.
    pub(crate) center: GeoPoint,
}

/// By how much a distance on the sphere may differ from the exact one, as a
/// share of it. The haversine formula rounds most near the antipode, where
/// its `1 - a` is about 0: an error of `f64::EPSILON` there is one of 1.5e-8
/// radians in the angle, about 0.1 m of 20,000 km.
const SPHERE_SLACK: f64 = 1e-7;

/// The same of a distance near 0, in meters: the coordinates, in degrees, are
/// rounded at about 1e-9 m.
const SPHERE_SLACK_M: f64 = 1e-6;

impl Sphere {
    /// The degrees of longitude from the center to `lon`, the shorter way.
    fn degrees_apart(&self, lon: f64) -> f64 {
        let apart = (lon - self.center.lon).abs();
        apart.min(360.0 - apart)
    }

    /// The distance to the point at `lat` and `lon`. Unlike
    /// [`GeoPoint::new`], it takes the coordinates as they are stored.
    fn to(&self, lat: f64, lon: f64) -> f64 {
        self.center.distance_to(&GeoPoint { lat, lon })
    }
}

impl NearestSpace for Sphere {
    const DIMENSIONS: usize = 2;
    const READS_STORED: bool = true;

    /// The degrees of latitude and of longitude from the center that the
    /// points within the distance are within.
    type Reach = (f64, f64);

    fn distance(&self, point: &[f64]) -> f64 {
        self.to(point[0], point[1])
    }

    /// The distance to the cell's nearest point. A cell that the center's
    /// meridian crosses has it on that meridian, at the latitude nearest to
    /// the center's. Any other has it on the nearer of its two meridians: as
    /// near as it can be to where the great circle from the center meets that
    /// meridian at a right angle, when that is less than a quarter turn away,
    /// and otherwise at one of its ends.
    fn cell_distance(&self, min: &[f64], max: &[f64]) -> f64 {
        let (south, west, north, east) = (min[0], min[1], max[0], max[1]);
        // A field can hold points that `GeoPoint::new` would not take in a
        // debug build, and the geometry below is of those it would.
        if south < -90.0 || north > 90.0 || west < -180.0 || east > 180.0 {
            return 0.0;
        }
        let GeoPoint { lat, lon } = self.center;
        let nearest = if (west..=east).contains(&lon) {
            self.to(lat.max(south).min(north), lon)
        } else {
            let edge = if self.degrees_apart(west) <= self.degrees_apart(east) {
                west
            } else {
                east
            };
            let (sin, cos) = lat.to_radians().sin_cos();
            let along = cos * self.degrees_apart(edge).to_radians().cos();
            if along > 0.0 {
                let foot = sin.atan2(along).to_degrees();
                self.to(foot.max(south).min(north), edge)
            } else {
                self.to(south, edge).min(self.to(north, edge))
            }
        };
        (nearest * (1.0 - SPHERE_SLACK) - SPHERE_SLACK_M).max(0.0)
    }

    /// The circle of radius `δ` around a center at latitude `φ` spans `δ` of
    /// latitude either way, and `asin(sin δ / cos φ)` of longitude unless it
    /// holds a pole.
    fn reach(&self, distance: f64) -> (f64, f64) {
        let angle = (distance * (1.0 + SPHERE_SLACK) + SPHERE_SLACK_M) / EARTH_RADIUS_M;
        let lat = angle.to_degrees();
        if self.center.lat.abs() + lat >= 90.0 {
            return (lat, 360.0);
        }
        let across = angle.sin() / self.center.lat.to_radians().cos();
        let lon = across.min(1.0).asin() * (1.0 + SPHERE_SLACK);
        (lat, lon.to_degrees())
    }

    fn outside(&self, &(lat, lon): &(f64, f64), point: &[f64]) -> bool {
        (point[0] - self.center.lat).abs() > lat || self.degrees_apart(point[1]) > lon
    }

    fn stored_distance(&self, value: &DataValue) -> Option<f64> {
        super::geo::stored_geo_points(value)
            .map(|point| self.center.distance_to(&point))
            .min_by(f64::total_cmp)
    }
}

/// The points of a `Geo3d` field, ECEF coordinates, by their straight-line
/// distance from a center.
#[derive(Debug)]
pub(crate) struct Ecef {
    /// The coordinates the distances are from.
    pub(crate) center: [f64; 3],
}

impl NearestSpace for Ecef {
    const DIMENSIONS: usize = 3;
    const READS_STORED: bool = false;

    /// Measuring a point costs no more than telling that it is far.
    type Reach = ();

    fn distance(&self, point: &[f64]) -> f64 {
        let squares = self.center.iter().zip(point).map(|(center, at)| {
            let apart = at - center;
            apart * apart
        });
        squares.sum::<f64>().sqrt()
    }

    /// The distance to the cell's nearest point, summed as
    /// [`distance`](Self::distance) sums a point's: each step rounds to no
    /// more than it does there, so it needs no slack.
    fn cell_distance(&self, min: &[f64], max: &[f64]) -> f64 {
        let squares = self
            .center
            .iter()
            .zip(min.iter().zip(max))
            .map(|(center, (min, max))| {
                let apart = (min - center).max(center - max).max(0.0);
                apart * apart
            });
        squares.sum::<f64>().sqrt()
    }

    fn reach(&self, _distance: f64) {}

    fn outside(&self, _reach: &(), _point: &[f64]) -> bool {
        false
    }

    fn stored_distance(&self, value: &DataValue) -> Option<f64> {
        let points = match value {
            DataValue::GeoEcef(point) => std::slice::from_ref(point),
            DataValue::GeoEcefArray(points) => points.as_slice(),
            _ => &[],
        };
        points
            .iter()
            .map(|point| self.distance(&[point.x, point.y, point.z]))
            .min_by(f64::total_cmp)
    }
}

/// A document and the distance of its nearest point, or a point of it.
///
/// Ordered by distance, then by document: of two documents at the same
/// distance, the one of the smaller id is the nearer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Near {
    /// The distance from the center, in meters.
    pub(crate) distance: f64,
    /// The document.
    pub(crate) doc_id: u64,
}

impl Ord for Near {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.doc_id.cmp(&other.doc_id))
    }
}

impl PartialOrd for Near {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Near {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Near {}

/// The score of a document at `distance` meters: 1 at the center, a half at a
/// kilometer.
///
/// It depends on nothing but the distance, so that a document's score is the
/// same whatever `k` is and whatever other documents are picked.
pub(crate) fn score(distance: f64) -> f32 {
    (1.0 / (1.0 + distance / 1_000.0)) as f32
}

/// What a nearest query looks for.
pub(crate) struct NearestSearch<'a, S> {
    /// The field whose points are measured.
    pub(crate) field: &'a str,
    /// How they are measured, and from where.
    pub(crate) space: S,
    /// How many documents to pick.
    pub(crate) k: usize,
    /// The largest distance of a document to pick, in meters.
    pub(crate) max_distance: f64,
}

impl<S: NearestSpace> NearestSearch<'_, S> {
    /// The `k` nearest documents of `scope`, nearest first: fewer when fewer
    /// match its clauses and have a point within
    /// [`max_distance`](Self::max_distance), or when the search keeps what it
    /// has at its time limit.
    ///
    /// # Errors
    ///
    /// Returns an error if the field's points cannot be read or a clause
    /// cannot be matched, and the current interrupt's, which is checked as
    /// points are read.
    pub(crate) fn pick(
        &self,
        reader: &dyn LexicalIndexReader,
        scope: &NearestScope,
    ) -> Result<Vec<Near>> {
        let mut found = Vec::new();
        if self.k == 0 {
            return Ok(found);
        }
        let looked = match reader.get_bkd_tree(self.field)? {
            Some(tree) => match scope.clauses() {
                Some(clauses) => self.pick_among(reader, tree.as_ref(), clauses, &mut found),
                None => self.pick_any(tree.as_ref(), &mut found),
            },
            None if S::READS_STORED => self.pick_stored(reader, scope.clauses(), &mut found),
            None => Ok(()),
        };
        let mut picks = scope.picks.borrow_mut();
        if let Err(err) = looked {
            if !scope.keeps_at_cut {
                return Err(err);
            }
            Interrupt::keep_current_at_cut(err)?;
            picks.cut = true;
        }
        found.truncate(self.k);
        picks.docs.extend(found.iter().map(|near| near.doc_id));
        Ok(found)
    }

    /// The nearest of all the documents. `found` holds, after an error, those
    /// known to be the nearest by then.
    fn pick_any(&self, tree: &dyn BKDTree, found: &mut Vec<Near>) -> Result<()> {
        let bound = |min: &[f64], max: &[f64]| self.space.cell_distance(min, max);
        let mut docs = NearestDocs::new(self, tree.nearest_leaves(S::DIMENSIONS, &bound)?, false);
        docs.next(self.k, found)?;
        if found.len() >= self.k || docs.exhausted {
            return Ok(());
        }
        // Several of the nearest points are of one document, so more points
        // are needed, and those passed over were not kept.
        let mut docs = NearestDocs::new(self, tree.nearest_leaves(S::DIMENSIONS, &bound)?, true);
        let mut again = Vec::new();
        let looked = docs.next(self.k, &mut again);
        // Both are the nearest documents from the first on, so the longer
        // holds the other.
        if again.len() > found.len() {
            *found = again;
        }
        looked
    }

    /// The nearest of the documents that match `clauses`. `found` holds, after
    /// an error, those of the rounds before it: they are the nearest.
    fn pick_among(
        &self,
        reader: &dyn LexicalIndexReader,
        tree: &dyn BKDTree,
        clauses: &BooleanQuery,
        found: &mut Vec<Near>,
    ) -> Result<()> {
        let bound = |min: &[f64], max: &[f64]| self.space.cell_distance(min, max);
        let mut docs = NearestDocs::new(self, tree.nearest_leaves(S::DIMENSIONS, &bound)?, true);
        let mut size = self.k.saturating_mul(LOOKED_AT_PER_K).max(LOOKED_AT_LEAST);
        let mut looked_at = 0_u64;
        let mut rest: Option<MatchingDocs> = None;
        loop {
            let mut nearest = Vec::new();
            docs.next(size, &mut nearest)?;
            looked_at = looked_at.saturating_add(nearest.len() as u64);
            found.extend(matching(reader, clauses, nearest)?);
            if found.len() >= self.k || docs.exhausted {
                return Ok(());
            }
            size = size.saturating_mul(GROWTH);

            // Measure every document that matches the clauses instead, when
            // that takes less time than the next round.
            let few = looked_at
                .saturating_add(size as u64)
                .saturating_mul(MEASURED_PER_LOOKED_AT);
            let rest = match &mut rest {
                Some(rest) => rest,
                None => rest.insert(MatchingDocs::new(reader, self.field, S::DIMENSIONS)?),
            };
            if let Some((values, matcher)) = rest.fewer_than(few, reader, clauses)? {
                *found = self.nearest_of(matcher, |doc_id| {
                    let mut nearest: Option<f64> = None;
                    values.for_each_live_points(doc_id, |points| {
                        let found = nearest_distance(&self.space, points);
                        nearest = nearest.into_iter().chain(found).min_by(f64::total_cmp);
                    });
                    Ok(nearest)
                })?;
                return Ok(());
            }
        }
    }

    /// The nearest of the documents that match `clauses`, or of all of them,
    /// from their stored values, in a reader that has no tree of the field.
    fn pick_stored(
        &self,
        reader: &dyn LexicalIndexReader,
        clauses: Option<&BooleanQuery>,
        found: &mut Vec<Near>,
    ) -> Result<()> {
        let matcher = match clauses {
            Some(clauses) => clauses.matcher(reader)?,
            None => Box::new(PreComputedMatcher::new(scan_doc_ids(reader)?.collect())),
        };
        *found = self.nearest_of(matcher, |doc_id| {
            let document = reader.document(doc_id)?;
            let value = document.as_ref().and_then(|doc| doc.get_field(self.field));
            Ok(value.and_then(|value| self.space.stored_distance(value)))
        })?;
        Ok(())
    }

    /// The `k` nearest of the documents of `matcher`, by the distance that
    /// `measure` gives of each.
    fn nearest_of(
        &self,
        mut matcher: Box<dyn Matcher>,
        mut measure: impl FnMut(u64) -> Result<Option<f64>>,
    ) -> Result<Vec<Near>> {
        let mut nearest = BinaryHeap::new();
        let mut measured = 0_u64;
        while !matcher.is_exhausted() {
            let doc_id = matcher.doc_id();
            if doc_id == u64::MAX {
                break;
            }
            Interrupt::check_current_every(Site::Nearest, measured)?;
            measured += 1;
            if let Some(distance) = measure(doc_id)?
                && distance <= self.max_distance
            {
                push_nearest(&mut nearest, self.k, Near { distance, doc_id });
            }
            if !matcher.next()? {
                break;
            }
        }
        #[cfg(test)]
        test_hooks::record_measured(measured);
        Ok(nearest.into_sorted_vec())
    }
}

/// Put `near` among the `size` nearest of `nearest`, or not, and return the
/// one that is then not among them, if any.
fn push_nearest(nearest: &mut BinaryHeap<Near>, size: usize, near: Near) -> Option<Near> {
    if nearest.len() < size {
        nearest.push(near);
        return None;
    }
    match nearest.peek_mut() {
        Some(mut farthest) if near < *farthest => Some(std::mem::replace(&mut farthest, near)),
        _ => Some(near),
    }
}

/// Those of `nearest` that match `clauses`, in their order.
fn matching(
    reader: &dyn LexicalIndexReader,
    clauses: &BooleanQuery,
    nearest: Vec<Near>,
) -> Result<Vec<Near>> {
    if nearest.is_empty() {
        return Ok(nearest);
    }
    let mut query = clauses.clone();
    let doc_ids = nearest.iter().map(|near| near.doc_id).collect();
    query.add_filter(Box::new(DocsQuery::new(doc_ids)));
    let mut matcher = query.matcher(reader)?;
    let mut matched = Vec::new();
    while !matcher.is_exhausted() && matcher.doc_id() != u64::MAX {
        Interrupt::check_current_every(Site::Nearest, matched.len() as u64)?;
        matched.push(matcher.doc_id());
        if !matcher.next()? {
            break;
        }
    }
    Ok(nearest
        .into_iter()
        .filter(|near| matched.binary_search(&near.doc_id).is_ok())
        .collect())
}

/// The documents that match the clauses of a scope, to be measured when they
/// are few.
struct MatchingDocs {
    /// The field's points by document, or `None` when a segment's DocValues do
    /// not hold the points of its tree: the documents are then found in the
    /// order of distance only.
    values: Option<PointDocValues>,
    /// The matcher of the clauses over the whole reader, once it is made.
    matcher: Option<Box<dyn Matcher>>,
}

impl MatchingDocs {
    fn new(reader: &dyn LexicalIndexReader, field: &str, dimensions: usize) -> Result<Self> {
        let values = reader.point_doc_values(field, dimensions)?;
        Ok(MatchingDocs {
            values: values.filter(PointDocValues::hold_the_trees_points),
            matcher: None,
        })
    }

    /// The field's points and the matcher of `clauses`, when it gives at most
    /// `few` documents.
    fn fewer_than(
        &mut self,
        few: u64,
        reader: &dyn LexicalIndexReader,
        clauses: &BooleanQuery,
    ) -> Result<Option<(&PointDocValues, Box<dyn Matcher>)>> {
        let Some(values) = &self.values else {
            return Ok(None);
        };
        let matcher = match self.matcher.take() {
            Some(matcher) => matcher,
            None => {
                // Without a clause that requires anything, the matcher starts
                // from a list of every document.
                let excludes = |clause: &BooleanClause| clause.occur == Occur::MustNot;
                if clauses.clauses().iter().all(excludes) && reader.doc_count() > few {
                    return Ok(None);
                }
                clauses.matcher(reader)?
            }
        };
        if most_docs(matcher.as_ref()) <= few {
            return Ok(Some((values, matcher)));
        }
        self.matcher = Some(matcher);
        Ok(None)
    }
}

/// The documents of a field in the order of their distance, as they are asked
/// for.
struct NearestDocs<'a, S: NearestSpace> {
    space: &'a S,
    max_distance: f64,
    /// The leaves not read yet, nearest first.
    leaves: Box<dyn NearestLeaves + 'a>,
    /// The points read and not given yet.
    passed: PassedPoints,
    /// Whether the points passed over are kept in `passed`, for the documents
    /// asked for next. Without them, documents can be asked for once.
    keeps: bool,
    /// The documents given.
    given: HashSet<u64, ahash::RandomState>,
    /// Whether every document was given.
    exhausted: bool,
    /// The points read since the interrupt was last checked.
    unchecked: u64,
}

/// Points that were read and are farther than those given.
#[derive(Default)]
struct PassedPoints {
    /// The documents of the points that were not measured.
    doc_ids: Vec<u64>,
    /// The coordinates of those points.
    points: Vec<f64>,
    /// The points that were.
    measured: Vec<Near>,
}

impl<'a, S: NearestSpace> NearestDocs<'a, S> {
    fn new(
        search: &'a NearestSearch<'_, S>,
        leaves: Box<dyn NearestLeaves + 'a>,
        keeps: bool,
    ) -> Self {
        NearestDocs {
            space: &search.space,
            max_distance: search.max_distance,
            leaves,
            passed: PassedPoints::default(),
            keeps,
            given: HashSet::default(),
            exhausted: false,
            unchecked: 0,
        }
    }

    /// Put the next `size` documents or a few more in `docs`, which is empty,
    /// nearest first, each by its nearest point. Fewer when no more are left,
    /// which [`exhausted`](Self::exhausted) tells, or when the points passed
    /// over are not kept and several of the nearest are of one document.
    ///
    /// # Errors
    ///
    /// Returns an error if the leaves cannot be read, and the current
    /// interrupt's. `docs` then holds the first of those documents, as many as
    /// were known by then, and no more can be asked for.
    fn next(&mut self, size: usize, docs: &mut Vec<Near>) -> Result<()> {
        let mut points = size;
        loop {
            let mut nearest = Vec::new();
            let read = self.next_points(points, &mut nearest);
            self.exhausted = read.is_ok() && nearest.len() < points;
            docs.extend(
                nearest
                    .into_iter()
                    .filter(|near| self.given.insert(near.doc_id)),
            );
            read?;
            if self.exhausted || docs.len() >= size || !self.keeps {
                return Ok(());
            }
            // Twice as many each time, so that documents of many points take
            // few rounds.
            points = points.saturating_mul(2);
        }
    }

    /// Put the next `size` points in `next`, nearest first, or every point left
    /// when there are fewer. After the interrupt's error, `next` holds those of
    /// them that are known by then: nearer than every point not read yet.
    fn next_points(&mut self, size: usize, next: &mut Vec<Near>) -> Result<()> {
        let mut nearest = NearestPoints {
            space: self.space,
            max_distance: self.max_distance,
            size,
            points: BinaryHeap::new(),
            reach: None,
        };
        let passed = std::mem::take(&mut self.passed);
        for near in passed.measured {
            if let Some(farther) = push_nearest(&mut nearest.points, size, near) {
                self.passed.measured.push(farther);
            }
        }
        let points = passed.points.chunks_exact(S::DIMENSIONS);
        for (i, (&doc_id, point)) in passed.doc_ids.iter().zip(points).enumerate() {
            if i % POINTS_PER_REACH == 0 {
                nearest.update_reach();
            }
            nearest.offer(doc_id, point, Some(&mut self.passed));
        }
        while let Some(bound) = self.leaves.bound()
            && bound <= self.max_distance
            && nearest.farthest().is_none_or(|farthest| bound <= farthest)
        {
            if let Err(err) = Interrupt::check_current_after(Site::Nearest, &mut self.unchecked) {
                nearest.points.retain(|near| near.distance < bound);
                *next = nearest.points.into_sorted_vec();
                return Err(err);
            }
            nearest.update_reach();
            let mut read = 1;
            self.leaves.advance(&mut |doc_id, point| {
                read += 1;
                nearest.offer(doc_id, point, self.keeps.then_some(&mut self.passed));
            })?;
            self.unchecked += read;
        }
        *next = nearest.points.into_sorted_vec();
        Ok(())
    }
}

/// How many points passed over are offered again before the reach of the
/// nearest is brought up to date, as many as a leaf holds.
const POINTS_PER_REACH: usize = 512;

/// The nearest of the points offered so far.
struct NearestPoints<'a, S: NearestSpace> {
    space: &'a S,
    max_distance: f64,
    /// How many points to keep.
    size: usize,
    /// The nearest, the farthest of them on top.
    points: BinaryHeap<Near>,
    /// What tells the points farther than the farthest of them, as it was at
    /// the last [`update_reach`](Self::update_reach).
    reach: Option<S::Reach>,
}

impl<S: NearestSpace> NearestPoints<'_, S> {
    /// The distance of the farthest, once there are as many as are kept: a
    /// point farther than that is not among the nearest.
    fn farthest(&self) -> Option<f64> {
        if self.points.len() < self.size {
            return None;
        }
        self.points.peek().map(|near| near.distance)
    }

    fn update_reach(&mut self) {
        self.reach = self.farthest().map(|farthest| self.space.reach(farthest));
    }

    /// Put `point` of `doc_id` among the nearest, if it is. The one that is
    /// then not among them goes to `passed`, but a point farther than the
    /// largest distance to pick goes nowhere.
    fn offer(&mut self, doc_id: u64, point: &[f64], passed: Option<&mut PassedPoints>) {
        if let Some(reach) = &self.reach
            && self.space.outside(reach, point)
        {
            if let Some(passed) = passed {
                passed.doc_ids.push(doc_id);
                passed.points.extend_from_slice(point);
            }
            return;
        }
        let distance = self.space.distance(point);
        // `NaN`, of a center or a point that is not finite, too.
        if distance > self.max_distance || distance.is_nan() {
            return;
        }
        let farther = push_nearest(&mut self.points, self.size, Near { distance, doc_id });
        if let (Some(passed), Some(farther)) = (passed, farther) {
            passed.measured.push(farther);
        }
    }
}

/// The documents that a nearest query picked, with their scores: what takes
/// its place in a search (Issue #2142).
///
/// It has no [`cache_key`](Query::cache_key): the documents depend on the
/// clauses beside the nearest query, which a filter cache would not know.
#[derive(Debug, Clone)]
pub(crate) struct PickedQuery {
    /// The documents and their scores, before `boost`.
    docs: Arc<[(u64, f32)]>,
    boost: f32,
}

impl PickedQuery {
    /// The documents of `nearest`, scored by their distance.
    pub(crate) fn new(nearest: &[Near], boost: f32) -> Self {
        PickedQuery {
            docs: nearest
                .iter()
                .map(|near| (near.doc_id, score(near.distance)))
                .collect(),
            boost,
        }
    }
}

impl Query for PickedQuery {
    fn matcher(&self, _reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
        let doc_ids = self.docs.iter().map(|&(doc_id, _)| doc_id).collect();
        Ok(Box::new(PreComputedMatcher::new(doc_ids)))
    }

    fn scorer(&self, _reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
        Ok(Box::new(PickedScorer {
            scores: ScoresByDoc::new(self.docs.iter().copied()),
            boost: self.boost,
        }))
    }

    /// `false`: the documents are the index's, not one segment's.
    fn matches_by_segment(&self) -> bool {
        false
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    fn description(&self) -> String {
        format!("PickedQuery({} documents)", self.docs.len())
    }

    fn clone_box(&self) -> Box<dyn Query> {
        Box::new(self.clone())
    }

    fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
        Ok(self.docs.is_empty())
    }

    fn cost(&self, _reader: &dyn LexicalIndexReader) -> Result<u64> {
        Ok(self.docs.len() as u64)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// The scorer of a [`PickedQuery`].
#[derive(Debug)]
struct PickedScorer {
    scores: ScoresByDoc,
    boost: f32,
}

impl Scorer for PickedScorer {
    fn score(&self, doc_id: u64, _term_freq: f32, _field_length: Option<f32>) -> Result<f32> {
        Ok(self.scores.get(doc_id).unwrap_or(0.0) * self.boost)
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    fn max_score(&self) -> f32 {
        self.scores.largest() * self.boost
    }

    fn name(&self) -> &'static str {
        "PickedScorer"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A query of given documents, for a `Filter` clause that leaves only them.
/// Every match scores 1.
///
/// It has no [`cache_key`](Query::cache_key), so that the filter cache does
/// not copy the documents.
#[derive(Debug, Clone)]
pub(crate) struct DocsQuery {
    docs: Docs,
}

#[derive(Debug, Clone)]
enum Docs {
    List(Vec<u64>),
    Set(Arc<RoaringTreemap>),
}

impl DocsQuery {
    /// The documents `doc_ids`, in any order.
    pub(crate) fn new(doc_ids: Vec<u64>) -> Self {
        DocsQuery {
            docs: Docs::List(doc_ids),
        }
    }

    /// The documents of `docs`, shared.
    pub(crate) fn of_set(docs: Arc<RoaringTreemap>) -> Self {
        DocsQuery {
            docs: Docs::Set(docs),
        }
    }

    fn len(&self) -> u64 {
        match &self.docs {
            Docs::List(doc_ids) => doc_ids.len() as u64,
            Docs::Set(docs) => docs.len(),
        }
    }
}

impl Query for DocsQuery {
    fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
        Ok(match &self.docs {
            Docs::List(doc_ids) => Box::new(PreComputedMatcher::new(doc_ids.clone())),
            Docs::Set(docs) => FilterDocs::new(Arc::clone(docs), reader.doc_count()).matcher(),
        })
    }

    fn scorer(&self, _reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
        Ok(Box::new(ConstantScorer::new(1.0)))
    }

    /// `false`: the documents are the index's, not one segment's.
    fn matches_by_segment(&self) -> bool {
        false
    }

    fn boost(&self) -> f32 {
        1.0
    }

    /// Nothing: the query does not score.
    fn set_boost(&mut self, _boost: f32) {}

    fn description(&self) -> String {
        format!("DocsQuery({} documents)", self.len())
    }

    fn clone_box(&self) -> Box<dyn Query> {
        Box::new(self.clone())
    }

    fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
        Ok(self.len() == 0)
    }

    fn cost(&self, _reader: &dyn LexicalIndexReader) -> Result<u64> {
        Ok(self.len())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Counts the work of the picks on this thread, for the tests of how the
/// documents are found.
#[cfg(test)]
pub(crate) mod test_hooks {
    use std::cell::Cell;

    thread_local! {
        static MEASURED: Cell<u64> = const { Cell::new(0) };
    }

    /// Add the documents measured one by one, in no order of distance.
    pub(super) fn record_measured(docs: u64) {
        MEASURED.with(|count| count.set(count.get() + docs));
    }

    /// The documents measured one by one on this thread so far.
    pub(crate) fn measured() -> u64 {
        MEASURED.with(Cell::get)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeSet, HashMap};
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    use super::*;
    use crate::data::{Document, GeoEcefPoint};
    use crate::engine::interrupt::{CancelFlag, test_hooks as interrupts};
    use crate::error::LaurusError;
    use crate::lexical::core::field::{FieldOption, Geo3dOption, GeoOption, TextOption};
    use crate::lexical::index::structures::bkd_tree::test_hooks::near_leaves;
    use crate::lexical::query::constant_score::ConstantScoreQuery;
    use crate::lexical::query::term::TermQuery;
    use crate::lexical::query::{Geo3dNearestQuery, GeoNearestQuery};
    use crate::lexical::search::searcher::LexicalSearchRequest;
    use crate::lexical::store::LexicalStore;
    use crate::lexical::store::config::LexicalIndexConfig;
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
    use crate::util::ecef::wgs84_to_ecef;

    fn uniform(state: &mut u64) -> f64 {
        *state ^= *state >> 12;
        *state ^= *state << 25;
        *state ^= *state >> 27;
        (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn between(state: &mut u64, low: f64, high: f64) -> f64 {
        low + (high - low) * uniform(state)
    }

    fn below(state: &mut u64, end: usize) -> usize {
        (uniform(state) * end as f64) as usize
    }

    /// The centers of the searches, and the places around which the points
    /// crowd: a city, both signs of the antimeridian, a pole, and a point near
    /// the other.
    const PLACES: [(f64, f64); 5] = [
        (35.68, 139.76),
        (-17.5, 180.0),
        (-17.5, -180.0),
        (90.0, 12.0),
        (-89.97, -60.0),
    ];

    /// The words of the documents' `tag` and how many of them have each.
    const TAGS: [(&str, f64); 4] = [
        ("common", 0.9),
        ("half", 0.5),
        ("tenth", 0.1),
        ("scarce", 0.01),
    ];

    /// A document of a [`World`].
    #[derive(Clone, Debug)]
    struct Place {
        points: Vec<GeoPoint>,
        tags: BTreeSet<&'static str>,
    }

    impl Place {
        /// A third of the documents crowd around a place, closer and closer, a
        /// tenth are at a place or a point of a coarse grid, where others are,
        /// and the others are anywhere. One in twenty has no point, and a
        /// quarter several.
        fn random(state: &mut u64) -> Place {
            let point = |state: &mut u64| {
                let (lat, lon) = PLACES[below(state, PLACES.len())];
                let kind = uniform(state);
                let (lat, lon) = if kind < 0.33 {
                    let spread = 10.0_f64.powf(between(state, -5.0, 1.0));
                    (
                        lat + between(state, -spread, spread),
                        lon + between(state, -spread, spread),
                    )
                } else if kind < 0.38 {
                    (lat, lon)
                } else if kind < 0.43 {
                    let on_grid = |degrees: f64| (degrees / 30.0).round() * 30.0;
                    (
                        on_grid(between(state, -90.0, 90.0)),
                        on_grid(between(state, -180.0, 180.0)),
                    )
                } else {
                    (between(state, -90.0, 90.0), between(state, -180.0, 180.0))
                };
                let lon = if lon > 180.0 {
                    lon - 360.0
                } else if lon < -180.0 {
                    lon + 360.0
                } else {
                    lon
                };
                GeoPoint::new(lat.clamp(-90.0, 90.0), lon)
            };
            let points = match uniform(state) {
                few if few < 0.05 => 0,
                one if one < 0.75 => 1,
                _ => 2 + below(state, 4),
            };
            Place {
                points: (0..points).map(|_| point(state)).collect(),
                tags: TAGS
                    .iter()
                    .filter(|(_, share)| uniform(state) < *share)
                    .map(|(tag, _)| *tag)
                    .collect(),
            }
        }

        fn ecef_points(&self) -> Vec<GeoEcefPoint> {
            self.points
                .iter()
                .map(|point| wgs84_to_ecef(point.lat, point.lon, 0.0))
                .collect()
        }

        fn document(&self) -> Document {
            let tags: Vec<&str> = self.tags.iter().copied().collect();
            let mut document = Document::builder().add_text("tag", tags.join(" "));
            if !self.points.is_empty() {
                document = document
                    .add_geo_array("loc", self.points.clone())
                    .add_field("pos", DataValue::GeoEcefArray(self.ecef_points()));
            }
            document.build()
        }
    }

    /// An index and what is in it.
    struct World {
        store: LexicalStore,
        /// The live documents.
        places: HashMap<u64, Place>,
    }

    fn empty_store(doc_values: bool) -> LexicalStore {
        let config = LexicalIndexConfig::builder()
            .add_field("tag", FieldOption::Text(TextOption::default()))
            .add_field(
                "loc",
                FieldOption::Geo(GeoOption {
                    multi_valued: true,
                    doc_values,
                    ..Default::default()
                }),
            )
            .add_field(
                "pos",
                FieldOption::Geo3d(Geo3dOption {
                    multi_valued: true,
                    doc_values,
                    ..Default::default()
                }),
            )
            .build();
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        LexicalStore::new(storage, config).unwrap()
    }

    impl World {
        /// `docs` documents over `segments` segments, every seventh of them
        /// deleted or written again elsewhere when there are several.
        fn random(seed: u64, docs: u64, segments: u64, doc_values: bool) -> World {
            let mut state = seed;
            let store = empty_store(doc_values);
            let mut places = HashMap::new();
            for segment in 0..segments {
                for id in (segment..docs).step_by(segments as usize) {
                    let place = Place::random(&mut state);
                    store.upsert_document(id, place.document()).unwrap();
                    places.insert(id, place);
                }
                store.commit().unwrap();
            }
            if segments > 1 {
                for id in (0..docs).step_by(7) {
                    if id % 2 == 0 {
                        store.delete_document_by_internal_id(id).unwrap();
                        places.remove(&id);
                    } else {
                        let place = Place::random(&mut state);
                        store.upsert_document(id, place.document()).unwrap();
                        places.insert(id, place);
                    }
                }
                store.commit().unwrap();
            }
            World { store, places }
        }

        /// The hits of `query`, each with its score.
        fn hits(&self, query: Box<dyn Query>) -> Vec<(u64, f32)> {
            let request = LexicalSearchRequest::new(query).limit(100_000);
            let results = self.store.search(request.load_documents(false)).unwrap();
            results
                .hits
                .iter()
                .map(|hit| (hit.doc_id, hit.score))
                .collect()
        }

        /// The distance of each document that has a point, by measuring them
        /// all.
        fn distances(&self, near: &NearSpec) -> Vec<Near> {
            let center = PLACES[near.place];
            let center = GeoPoint::new(center.0, center.1);
            let ecef = wgs84_to_ecef(center.lat, center.lon, 0.0);
            let straight = |point: &GeoEcefPoint| {
                let (x, y, z) = (point.x - ecef.x, point.y - ecef.y, point.z - ecef.z);
                (x * x + y * y + z * z).sqrt()
            };
            let mut distances: Vec<Near> = self
                .places
                .iter()
                .filter_map(|(&doc_id, place)| {
                    let distance = if near.flat {
                        let points = place.points.iter();
                        points
                            .map(|point| center.distance_to(point))
                            .min_by(f64::total_cmp)
                    } else {
                        let points = place.ecef_points();
                        points.iter().map(straight).min_by(f64::total_cmp)
                    };
                    distance.map(|distance| Near { distance, doc_id })
                })
                .filter(|found| found.distance <= near.max_radius_m)
                .collect();
            distances.sort();
            distances
        }
    }

    /// A nearest query of the tests.
    #[derive(Clone, Debug)]
    struct NearSpec {
        /// `GeoNearestQuery` on `loc`, or `Geo3dNearestQuery` on `pos`.
        flat: bool,
        place: usize,
        k: usize,
        max_radius_m: f64,
    }

    impl NearSpec {
        fn flat(place: usize, k: usize) -> NearSpec {
            NearSpec {
                flat: true,
                place,
                k,
                max_radius_m: f64::INFINITY,
            }
        }

        fn random(state: &mut u64) -> NearSpec {
            const KS: [usize; 6] = [1, 3, 10, 40, 300, 5_000];
            const RADII: [f64; 4] = [f64::INFINITY, f64::INFINITY, 2_000_000.0, 300.0];
            NearSpec {
                flat: uniform(state) < 0.5,
                place: below(state, PLACES.len()),
                k: KS[below(state, KS.len())],
                max_radius_m: RADII[below(state, RADII.len())],
            }
        }

        fn query(&self) -> Box<dyn Query> {
            let (lat, lon) = PLACES[self.place];
            if self.flat {
                let query = GeoNearestQuery::new("loc", GeoPoint::new(lat, lon), self.k);
                Box::new(query.with_max_radius(self.max_radius_m))
            } else {
                let query = Geo3dNearestQuery::new("pos", wgs84_to_ecef(lat, lon, 0.0), self.k);
                Box::new(query.with_max_radius(self.max_radius_m))
            }
        }
    }

    /// A query of the tests, whose matches are also found by what the queries
    /// are documented to match, one document at a time.
    #[derive(Clone, Debug)]
    enum Spec {
        Tag(&'static str),
        /// A nearest query, and the number that tells it from the others.
        Near(usize, NearSpec),
        Constant(Box<Spec>),
        /// The clauses and the `minimum_should_match`.
        Bool(Vec<(Occur, Spec)>, usize),
    }

    impl Spec {
        fn tag(tag: &'static str) -> Spec {
            Spec::Tag(tag)
        }

        /// A random query that holds at least a nearest one.
        fn random(state: &mut u64) -> Spec {
            loop {
                let spec = Self::random_part(state, 0, &mut 0);
                if spec.holds_near() {
                    return spec;
                }
            }
        }

        fn random_part(state: &mut u64, depth: usize, nears: &mut usize) -> Spec {
            let kind = uniform(state);
            if depth == 0 || (depth < 3 && kind < 0.25) {
                let clauses = (0..1 + below(state, 4))
                    .map(|_| {
                        let occur = match below(state, 7) {
                            0 | 1 => Occur::Must,
                            2 => Occur::Filter,
                            3..=5 => Occur::Should,
                            _ => Occur::MustNot,
                        };
                        (occur, Self::random_part(state, depth + 1, nears))
                    })
                    .collect();
                let minimum = [0, 0, 0, 0, 1, 1, 2][below(state, 7)];
                Spec::Bool(clauses, minimum)
            } else if kind < 0.35 {
                Spec::Constant(Box::new(Self::random_part(state, depth + 1, nears)))
            } else if kind < 0.6 {
                *nears += 1;
                Spec::Near(*nears, NearSpec::random(state))
            } else {
                Spec::Tag(TAGS[below(state, TAGS.len())].0)
            }
        }

        fn holds_near(&self) -> bool {
            match self {
                Spec::Tag(_) => false,
                Spec::Near(..) => true,
                Spec::Constant(inner) => inner.holds_near(),
                Spec::Bool(clauses, _) => clauses.iter().any(|(_, clause)| clause.holds_near()),
            }
        }

        fn query(&self) -> Box<dyn Query> {
            match self {
                Spec::Tag(tag) => Box::new(TermQuery::new("tag", *tag)),
                Spec::Near(_, near) => near.query(),
                Spec::Constant(inner) => Box::new(ConstantScoreQuery::new(inner.query())),
                Spec::Bool(clauses, minimum) => {
                    let mut query = BooleanQuery::new().with_minimum_should_match(*minimum);
                    for (occur, clause) in clauses {
                        query.add_clause(BooleanClause::new(clause.query(), *occur));
                    }
                    Box::new(query)
                }
            }
        }

        /// Whether the document matches, where `picked` tells it of a nearest
        /// query.
        fn matches(&self, place: &Place, picked: &dyn Fn(usize) -> bool) -> bool {
            match self {
                Spec::Tag(tag) => place.tags.contains(tag),
                Spec::Near(number, _) => picked(*number),
                Spec::Constant(inner) => inner.matches(place, picked),
                Spec::Bool(clauses, minimum) => {
                    let of =
                        |occur: Occur| clauses.iter().filter(move |(other, _)| *other == occur);
                    let count = |occur: Occur| {
                        of(occur)
                            .filter(|(_, clause)| clause.matches(place, picked))
                            .count()
                    };
                    let required = of(Occur::Must).count() + of(Occur::Filter).count();
                    let any_should = of(Occur::Should).count() > 0;
                    let minimum = match required {
                        0 if any_should => (*minimum).max(1),
                        _ => *minimum,
                    };
                    !clauses.is_empty()
                        && count(Occur::Must) + count(Occur::Filter) == required
                        && count(Occur::MustNot) == 0
                        && count(Occur::Should) >= minimum
                }
            }
        }

        /// Put the documents that each nearest query picks in `picks`, by its
        /// number: the nearest of those that `allowed` tells may be.
        fn pick(
            &self,
            world: &World,
            allowed: &dyn Fn(&Place) -> bool,
            picks: &mut HashMap<usize, BTreeSet<u64>>,
        ) {
            match self {
                Spec::Tag(_) => {}
                Spec::Near(number, near) => {
                    let nearest = world.distances(near).into_iter();
                    let nearest = nearest.filter(|near| allowed(&world.places[&near.doc_id]));
                    let nearest = nearest.take(near.k).map(|near| near.doc_id);
                    picks.insert(*number, nearest.collect());
                }
                Spec::Constant(inner) => inner.pick(world, allowed, picks),
                Spec::Bool(clauses, _) => {
                    // A document may be picked when it would match this query
                    // if every clause that holds a nearest query were as it
                    // needs to be. None of a `MustNot` clause's own would
                    // match then, so that clause is taken as it would be
                    // without the exclusion.
                    let allowed = |place: &Place| {
                        allowed(place) && {
                            let without = self.with_nears_satisfied();
                            without.matches(place, &|_| unreachable!())
                        }
                    };
                    for (_, clause) in clauses {
                        clause.pick(world, &allowed, picks);
                    }
                }
            }
        }

        /// This Boolean query with each clause that holds a nearest query
        /// replaced by one that every document satisfies.
        fn with_nears_satisfied(&self) -> Spec {
            let Spec::Bool(clauses, minimum) = self else {
                unreachable!("only a Boolean query has clauses");
            };
            let all = || Spec::Bool(vec![(Occur::MustNot, Spec::Tag("no such tag"))], 0);
            let none = || Spec::Tag("no such tag");
            let clauses = clauses.iter().map(|(occur, clause)| {
                let clause = match occur {
                    _ if !clause.holds_near() => clause.clone(),
                    Occur::MustNot => none(),
                    _ => all(),
                };
                (*occur, clause)
            });
            Spec::Bool(clauses.collect(), *minimum)
        }

        /// The documents that match, in ascending order.
        fn expected(&self, world: &World) -> Vec<u64> {
            let mut picks = HashMap::new();
            self.pick(world, &|_| true, &mut picks);
            let mut matches: Vec<u64> = world
                .places
                .iter()
                .filter(|(id, place)| self.matches(place, &|number| picks[&number].contains(id)))
                .map(|(&id, _)| id)
                .collect();
            matches.sort_unstable();
            matches
        }
    }

    /// The worlds of the comparisons with a full scan: one segment, and
    /// several with documents deleted and written again; with the points in
    /// DocValues, and without them.
    fn worlds() -> Vec<(&'static str, World)> {
        vec![
            ("one segment", World::random(0x51, 3_000, 1, true)),
            ("four segments", World::random(0x52, 3_000, 3, true)),
            ("no DocValues", World::random(0x53, 1_500, 2, false)),
        ]
    }

    /// Issue #2142: alone and beside a filter, a nearest query gives the
    /// documents that measuring every one of them gives, in the same order
    /// and with the score of their distance.
    #[test]
    fn the_hits_are_those_of_a_full_scan_in_order() {
        let mut wrong = Vec::new();
        for (name, world) in worlds() {
            let mut state = 0xACE1;
            for round in 0..120 {
                let near = NearSpec::random(&mut state);
                let tag = match round % 5 {
                    0 => None,
                    tag => Some(TAGS[tag - 1].0),
                };
                let query: Box<dyn Query> = match tag {
                    None => near.query(),
                    Some(tag) => {
                        let mut query = BooleanQuery::new();
                        query.add_must(near.query());
                        query.add_filter(Box::new(TermQuery::new("tag", tag)));
                        Box::new(query)
                    }
                };
                let mut expected: Vec<(u64, f32)> = world
                    .distances(&near)
                    .into_iter()
                    .filter(|near| {
                        tag.is_none_or(|tag| world.places[&near.doc_id].tags.contains(tag))
                    })
                    .take(near.k)
                    .map(|near| (near.doc_id, score(near.distance)))
                    .collect();
                // Two distances may be one score, and the hits of a score are
                // in the order of their ids.
                expected.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                if world.hits(query) != expected {
                    wrong.push(format!("{name}: {near:?} beside {tag:?}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #2142: wherever the nearest queries are, each picks among the
    /// documents that the other clauses around it leave.
    #[test]
    fn the_matches_are_the_documented_ones_wherever_the_query_is() {
        let mut wrong = Vec::new();
        let mut matched = 0;
        for (name, world) in worlds() {
            let mut state = 0xBEEF;
            for _ in 0..250 {
                let spec = Spec::random(&mut state);
                let expected = spec.expected(&world);
                matched += usize::from(!expected.is_empty());
                let mut found: Vec<u64> =
                    world.hits(spec.query()).iter().map(|hit| hit.0).collect();
                found.sort_unstable();
                let count = LexicalSearchRequest::new(spec.query());
                let count = world.store.count(count).unwrap();
                let filter = world.store.matching_doc_ids(spec.query()).unwrap();
                let filter: Vec<u64> = filter.iter().collect();
                if found != expected || count != expected.len() as u64 || filter != expected {
                    wrong.push(format!(
                        "{name}: {spec:?}: expected {} documents, found {}, counted {count}, \
                         as a filter {}",
                        expected.len(),
                        found.len(),
                        filter.len()
                    ));
                }
            }
        }
        assert!(matched > 300, "only {matched} queries match anything");
        assert!(
            wrong.is_empty(),
            "{} wrong: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(5)]
        );
    }

    /// The store of the tests of each rule: 1,000 documents going north from
    /// the center, 100 m apart. Every 2nd is `half`, every 10th `tenth`, every
    /// 100th `scarce`, and all are `common`.
    fn line() -> World {
        let store = empty_store(true);
        let mut places = HashMap::new();
        for id in 0..1_000_u64 {
            let (lat, lon) = PLACES[0];
            let mut place = Place {
                points: vec![GeoPoint::new(lat + id as f64 * 0.0009, lon)],
                tags: BTreeSet::from(["common"]),
            };
            for (every, tag) in [(2, "half"), (10, "tenth"), (100, "scarce")] {
                if id.is_multiple_of(every) {
                    place.tags.insert(tag);
                }
            }
            store.upsert_document(id, place.document()).unwrap();
            places.insert(id, place);
        }
        store.commit().unwrap();
        World { store, places }
    }

    /// Issue #2142, its table: which documents the 3 nearest are, beside each
    /// kind of clause, written out.
    #[test]
    fn each_occur_narrows_or_does_not() {
        use Occur::{Filter, Must, MustNot, Should};

        let world = line();
        let near = || Spec::Near(1, NearSpec::flat(0, 3));
        let tag = Spec::tag;
        let nested = |occur, clauses| (occur, Spec::Bool(clauses, 0));
        let cases: Vec<(&str, Spec, Vec<u64>)> = vec![
            (
                "must",
                Spec::Bool(vec![(Must, tag("tenth")), (Must, near())], 0),
                vec![0, 10, 20],
            ),
            (
                "filter",
                Spec::Bool(vec![(Filter, tag("scarce")), (Must, near())], 0),
                vec![0, 100, 200],
            ),
            (
                "must_not",
                Spec::Bool(vec![(MustNot, tag("half")), (Must, near())], 0),
                vec![1, 3, 5],
            ),
            (
                "should does not",
                Spec::Bool(vec![(Should, tag("tenth")), (Must, near())], 0),
                vec![0, 1, 2],
            ),
            (
                "should, one required",
                Spec::Bool(vec![(Should, tag("tenth")), (Must, near())], 1),
                vec![0, 10, 20],
            ),
            (
                "should, two required, the nearest query one of them",
                Spec::Bool(
                    vec![
                        (Should, tag("tenth")),
                        (Should, tag("scarce")),
                        (Should, near()),
                    ],
                    2,
                ),
                vec![0, 10, 20, 100, 200, 300, 400, 500, 600, 700, 800, 900],
            ),
            (
                "the nearest query as a filter",
                Spec::Bool(vec![(Must, tag("tenth")), (Filter, near())], 0),
                vec![0, 10, 20],
            ),
            (
                "the nearest query excluded beside a required clause",
                Spec::Bool(vec![(Must, tag("scarce")), (MustNot, near())], 0),
                vec![300, 400, 500, 600, 700, 800, 900],
            ),
            (
                "the nearest query excluded beside the only should",
                Spec::Bool(vec![(Should, tag("scarce")), (MustNot, near())], 0),
                vec![300, 400, 500, 600, 700, 800, 900],
            ),
            (
                "the clauses of every query around it",
                Spec::Bool(
                    vec![
                        (Filter, tag("half")),
                        nested(Must, vec![(MustNot, tag("tenth")), (Must, near())]),
                    ],
                    0,
                ),
                vec![2, 4, 6],
            ),
            (
                "two nearest queries do not narrow each other",
                Spec::Bool(
                    vec![
                        (Filter, tag("half")),
                        (Must, near()),
                        (Must, Spec::Near(2, NearSpec::flat(0, 5))),
                    ],
                    0,
                ),
                vec![0, 2, 4],
            ),
        ];
        let mut wrong = Vec::new();
        for (name, spec, expected) in cases {
            assert_eq!(spec.expected(&world), expected, "the model: {name}");
            let mut found: Vec<u64> = world.hits(spec.query()).iter().map(|hit| hit.0).collect();
            found.sort_unstable();
            if found != expected {
                wrong.push(format!("{name}: {found:?}, expected {expected:?}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// A query that matches its clauses without a search finds what a search
    /// does.
    #[test]
    fn a_query_matched_directly_narrows_too() {
        let world = line();
        let reader = world.store.reader_for_tests().unwrap();
        let mut query = BooleanQuery::new();
        query.add_must(Box::new(TermQuery::new("tag", "tenth")));
        query.add_must(NearSpec::flat(0, 3).query());
        let drain = |mut matcher: Box<dyn Matcher>| {
            let mut ids = Vec::new();
            while !matcher.is_exhausted() && matcher.doc_id() != u64::MAX {
                ids.push(matcher.doc_id());
                if !matcher.next().unwrap() {
                    break;
                }
            }
            ids
        };
        assert_eq!(drain(query.matcher(reader.as_ref()).unwrap()), [0, 10, 20]);
        let searched = world.hits(Box::new(query.clone()));
        let (mut matcher, mut scorer) = query.matcher_scorer(reader.as_ref()).unwrap();
        let mut scored = Vec::new();
        while !matcher.is_exhausted() && matcher.doc_id() != u64::MAX {
            let doc_id = matcher.doc_id();
            let input = matcher.score_input().unwrap();
            scored.push((doc_id, scorer.score(doc_id, input, None).unwrap()));
            if !matcher.next().unwrap() {
                break;
            }
        }
        assert_eq!(scored, searched);
        scorer = query.scorer(reader.as_ref()).unwrap();
        assert_eq!(scorer.score(20, 1.0, None).unwrap(), searched[2].1);
    }

    /// A filter is kept under a key that tells nothing of the clauses beside
    /// it, so the documents a nearest query picked beside some are not to be
    /// given beside others.
    #[test]
    fn a_filter_cache_does_not_keep_what_was_picked_beside_other_clauses() {
        let world = line();
        let beside = |tag: &'static str| {
            let mut query = BooleanQuery::new();
            query.add_must(Box::new(TermQuery::new("tag", tag)));
            query.add_filter(NearSpec::flat(0, 3).query());
            let hits = world.hits(Box::new(query));
            hits.iter().map(|hit| hit.0).collect::<BTreeSet<u64>>()
        };
        for _ in 0..3 {
            assert_eq!(beside("tenth"), BTreeSet::from([0, 10, 20]));
            assert_eq!(beside("scarce"), BTreeSet::from([0, 100, 200]));
            let alone = world.store.matching_doc_ids(NearSpec::flat(0, 3).query());
            assert_eq!(alone.unwrap().iter().collect::<Vec<_>>(), [0, 1, 2]);
        }
    }

    /// The number of documents and the largest distance bound the matches,
    /// and a field without a point, or of other dimensions, gives none.
    #[test]
    fn k_and_the_largest_distance_bound_the_matches() {
        let world = line();
        let ids = |query: Box<dyn Query>| -> Vec<u64> {
            world.hits(query).iter().map(|hit| hit.0).collect()
        };
        let center = GeoPoint::new(PLACES[0].0, PLACES[0].1);
        let near = |k| GeoNearestQuery::new("loc", center, k);
        assert!(ids(Box::new(near(0))).is_empty());
        assert_eq!(ids(Box::new(near(usize::MAX))).len(), 1_000);
        // 100 m apart, a little more: the 10th is at 900.6 m.
        assert_eq!(ids(Box::new(near(50).with_max_radius(901.0))).len(), 10);
        assert_eq!(ids(Box::new(near(50).with_max_radius(900.0))).len(), 9);
        assert_eq!(ids(Box::new(near(50).with_max_radius(0.0))), [0]);
        assert_eq!(ids(Box::new(near(50).with_max_radius(-5.0))), [0]);
        assert!(ids(Box::new(GeoNearestQuery::new("none", center, 5))).is_empty());
        assert!(ids(Box::new(GeoNearestQuery::new("pos", center, 5))).is_empty());
        let boosted = world.hits(Box::new(near(1).with_boost(3.0)));
        assert_eq!(boosted, [(0, 3.0)]);
    }

    /// The score is that of the distance, which `k` and the other documents
    /// do not change.
    #[test]
    fn the_score_is_of_the_distance_alone() {
        assert_eq!(score(0.0), 1.0);
        assert_eq!(score(1_000.0), 0.5);
        assert_eq!(score(9_000.0), 0.1);
        let world = line();
        let few = world.hits(NearSpec::flat(0, 3).query());
        let many = world.hits(NearSpec::flat(0, 300).query());
        assert_eq!(few[..], many[..3]);
    }

    /// Issue #2142: what a search reads does not grow with the points within
    /// 1 km of the center: of 20,000 there, as few leaves as of 2,000, and no
    /// document is measured one by one.
    #[test]
    fn what_is_read_does_not_grow_with_the_points_around_the_center() {
        let leaves = [2_000_u64, 20_000].map(|docs| {
            let store = empty_store(true);
            let mut state = 0xD0;
            let (lat, lon) = PLACES[0];
            for id in 0..docs {
                let place = Place {
                    points: vec![GeoPoint::new(
                        lat + between(&mut state, -0.005, 0.005),
                        lon + between(&mut state, -0.005, 0.005),
                    )],
                    tags: if id.is_multiple_of(10) {
                        BTreeSet::from(["tenth"])
                    } else {
                        BTreeSet::new()
                    },
                };
                store.upsert_document(id, place.document()).unwrap();
            }
            store.commit().unwrap();
            store.optimize().unwrap();
            [true, false].map(|flat| {
                [None, Some("tenth")].map(|tag| {
                    let near = NearSpec {
                        flat,
                        ..NearSpec::flat(0, 10)
                    };
                    let mut query = BooleanQuery::new();
                    query.add_must(near.query());
                    if let Some(tag) = tag {
                        query.add_filter(Box::new(TermQuery::new("tag", tag)));
                    }
                    let before = (near_leaves(), test_hooks::measured());
                    let request = LexicalSearchRequest::new(Box::new(query)).limit(10);
                    assert_eq!(store.search(request).unwrap().hits.len(), 10);
                    assert_eq!(test_hooks::measured(), before.1, "measured from DocValues");
                    near_leaves() - before.0
                })
            })
        });
        for (few, many) in leaves[0].iter().flatten().zip(leaves[1].iter().flatten()) {
            assert!(*few > 0 && *many <= few + 4, "{leaves:?}");
        }
    }

    /// Issue #2142: the documents of a clause that leaves few of them are
    /// measured one by one, rather than the points read until `k` are found.
    /// Without DocValues they are not, and the hits are the same. Nor do the
    /// clauses beside it that match most of the index change that, required or
    /// excluded.
    #[test]
    fn a_clause_that_leaves_few_documents_has_them_measured() {
        let worlds = [true, false].map(|doc_values| {
            let world = World::random(0x77, 6_000, 1, doc_values);
            (doc_values, world)
        });
        for (k, required, excluded) in [
            (20, &["scarce"][..], &[][..]),
            (5, &["common", "scarce"], &[]),
            (5, &["common", "scarce"], &["half"]),
        ] {
            let what = format!("{k} of +{required:?} -{excluded:?}");
            let hits = worlds.each_ref().map(|(doc_values, world)| {
                let mut query = BooleanQuery::new();
                query.add_must(NearSpec::flat(0, k).query());
                for tag in required {
                    query.add_filter(Box::new(TermQuery::new("tag", *tag)));
                }
                for tag in excluded {
                    query.add_must_not(Box::new(TermQuery::new("tag", *tag)));
                }
                let before = test_hooks::measured();
                let hits = world.hits(Box::new(query));
                let measured = test_hooks::measured() - before;
                let matches = |place: &&Place| {
                    required.iter().all(|tag| place.tags.contains(tag))
                        && !excluded.iter().any(|tag| place.tags.contains(tag))
                };
                let matching = world.places.values().filter(matches).count() as u64;
                assert_eq!(measured, if *doc_values { matching } else { 0 }, "{what}");
                hits
            });
            assert_eq!(hits[0].len(), k, "{what}");
            assert_eq!(hits[0], hits[1], "{what}");
        }
    }

    /// Documents put while the field was not stored have points in the tree
    /// of their merged segment, but not in its DocValues: they are found in
    /// the tree, and not measured.
    #[test]
    fn documents_that_the_doc_values_lack_are_found_in_the_tree() {
        let config = LexicalIndexConfig::builder()
            .add_field("tag", FieldOption::Text(TextOption::default()))
            .add_field("loc", FieldOption::Geo(GeoOption::default().stored(false)))
            .build();
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, config).unwrap();
        let (lat, lon) = PLACES[0];
        let put = |ids: std::ops::Range<u64>, tag: &str| {
            for id in ids {
                let place = Document::builder().add_text("tag", tag).add_geo(
                    "loc",
                    lat - id as f64 * 0.01,
                    lon,
                );
                store.upsert_document(id, place.build()).unwrap();
            }
            store.commit().unwrap();
        };
        // More of the other documents are nearer than the first round looks
        // at, and few documents are scarce.
        put(0..500, "common");
        put(500..520, "scarce");
        store
            .update_field_option("loc", FieldOption::Geo(GeoOption::default()))
            .unwrap();
        put(520..540, "scarce");
        store.optimize().unwrap();
        let mut query = BooleanQuery::new();
        query.add_must(NearSpec::flat(0, 5).query());
        query.add_filter(Box::new(TermQuery::new("tag", "scarce")));
        let before = test_hooks::measured();
        let results = store.search(LexicalSearchRequest::new(Box::new(query)));
        let ids: Vec<u64> = results.unwrap().hits.iter().map(|hit| hit.doc_id).collect();
        assert_eq!(ids, [500, 501, 502, 503, 504]);
        assert_eq!(test_hooks::measured(), before, "documents measured");
    }

    /// Several of the nearest points may be of one document: it is one of the
    /// `k`, by its nearest point, and the others are still found.
    #[test]
    fn a_document_of_many_near_points_is_one_of_the_k() {
        let store = empty_store(true);
        let (lat, lon) = PLACES[0];
        let crowd = (0..2_000).map(|i| GeoPoint::new(lat + f64::from(i) * 1e-6, lon));
        let crowd = Place {
            points: crowd.collect(),
            tags: BTreeSet::from(["common"]),
        };
        store.upsert_document(0, crowd.document()).unwrap();
        for id in 1..50_u64 {
            let place = Place {
                points: vec![GeoPoint::new(lat + id as f64, lon)],
                tags: BTreeSet::from(["common"]),
            };
            store.upsert_document(id, place.document()).unwrap();
        }
        store.commit().unwrap();
        for filter in [false, true] {
            let mut query = BooleanQuery::new();
            query.add_must(NearSpec::flat(0, 5).query());
            if filter {
                query.add_filter(Box::new(TermQuery::new("tag", "common")));
            }
            let results = store.search(LexicalSearchRequest::new(Box::new(query)));
            let ids: Vec<u64> = results.unwrap().hits.iter().map(|hit| hit.doc_id).collect();
            assert_eq!(ids, [0, 1, 2, 3, 4], "filter {filter}");
        }
    }

    /// A random cell: of any size, anywhere, and often with a side on the
    /// edge of the sphere's coordinates.
    fn random_cell(state: &mut u64, low: f64, high: f64) -> (f64, f64) {
        let mut side = || match below(state, 6) {
            0 => low,
            1 => high,
            _ => between(state, low, high),
        };
        let (a, b) = (side(), side());
        let (low, high) = (a.min(b), a.max(b));
        if uniform(state) < 0.3 {
            let size = 10.0_f64.powf(between(state, -9.0, 0.0));
            (low, (low + size).min(high))
        } else {
            (low, high)
        }
    }

    /// The points of a cell to measure: its corners, its edges, the point
    /// nearest to the center by coordinates, and points inside.
    fn points_of_cell(state: &mut u64, sides: &[(f64, f64)], center: &[f64]) -> Vec<Vec<f64>> {
        let mut points: Vec<Vec<f64>> = (0..60)
            .map(|_| {
                let side = |&(low, high): &(f64, f64)| match below(state, 3) {
                    0 => low,
                    1 => high,
                    _ => between(state, low, high).max(low).min(high),
                };
                sides.iter().map(side).collect()
            })
            .collect();
        let nearest = sides.iter().zip(center);
        points.push(
            nearest
                .map(|((low, high), at)| at.max(*low).min(*high))
                .collect(),
        );
        points
    }

    /// The bound of a cell is the nearest it can be told to be without
    /// passing a point of it, all over the sphere.
    #[test]
    fn a_cell_is_no_farther_than_any_of_its_points() {
        let mut state = 0xCE11;
        let mut tight = 0;
        for round in 0..40_000 {
            let (lat, lon) = match round % 3 {
                0 => PLACES[below(&mut state, PLACES.len())],
                _ => (
                    between(&mut state, -90.0, 90.0),
                    between(&mut state, -180.0, 180.0),
                ),
            };
            let space = Sphere {
                center: GeoPoint::new(lat, lon),
            };
            let sides = [
                random_cell(&mut state, -90.0, 90.0),
                random_cell(&mut state, -180.0, 180.0),
            ];
            let bound = space.cell_distance(&[sides[0].0, sides[1].0], &[sides[0].1, sides[1].1]);
            let mut nearest = f64::INFINITY;
            for point in points_of_cell(&mut state, &sides, &[lat, lon]) {
                nearest = nearest.min(space.distance(&point));
            }
            assert!(
                bound <= nearest,
                "{bound} > {nearest}: the cell {sides:?} from {lat}, {lon}"
            );
            tight += usize::from(bound >= nearest * 0.99 - 1.0);
        }
        // A bound of 0 would pass the above: a third of the cells at least
        // have a point measured at about their bound.
        assert!(tight > 13_000, "only {tight} bounds are tight");

        for _ in 0..40_000 {
            let center: [f64; 3] = std::array::from_fn(|_| between(&mut state, -7e6, 7e6));
            let space = Ecef { center };
            let sides: [(f64, f64); 3] =
                std::array::from_fn(|_| random_cell(&mut state, -6.4e6, 6.4e6));
            let bound = space.cell_distance(&sides.map(|side| side.0), &sides.map(|side| side.1));
            let mut nearest = f64::INFINITY;
            for point in points_of_cell(&mut state, &sides, &center) {
                nearest = nearest.min(space.distance(&point));
            }
            // The point nearest by coordinates is the nearest.
            assert_eq!(bound, nearest, "the cell {sides:?} from {center:?}");
        }
    }

    /// The antipode of the center is where a distance rounds most.
    #[test]
    fn a_cell_at_the_antipode_is_no_farther_than_its_points() {
        let mut state = 0xA27;
        for _ in 0..40_000 {
            let (lat, lon) = (
                between(&mut state, -90.0, 90.0),
                between(&mut state, -180.0, 0.0),
            );
            let space = Sphere {
                center: GeoPoint::new(lat, lon),
            };
            let mut near = |at: f64, most: f64| {
                let off = 10.0_f64.powf(between(&mut state, -9.0, 0.0));
                let low = (at - off * uniform(&mut state)).max(-most);
                let high = (at + off * uniform(&mut state)).min(most);
                (low, high)
            };
            let sides = [near(-lat, 90.0), near(lon + 180.0, 180.0)];
            let bound = space.cell_distance(&[sides[0].0, sides[1].0], &[sides[0].1, sides[1].1]);
            for point in points_of_cell(&mut state, &sides, &[-lat, lon + 180.0]) {
                let distance = space.distance(&point);
                assert!(
                    bound <= distance,
                    "{bound} > {distance}: {point:?} of {sides:?} from {lat}, {lon}"
                );
            }
        }
    }

    /// A point passed over without being measured is farther than the
    /// distance it is passed over for, all over the sphere.
    #[test]
    fn a_point_outside_the_reach_is_farther() {
        let mut state = 0x0FF;
        let (mut outside, mut farther) = (0, 0);
        for round in 0..400_000 {
            let (lat, lon) = match round % 3 {
                0 => PLACES[below(&mut state, PLACES.len())],
                _ => (
                    between(&mut state, -90.0, 90.0),
                    between(&mut state, -180.0, 180.0),
                ),
            };
            let space = Sphere {
                center: GeoPoint::new(lat, lon),
            };
            let angle = 10.0_f64.powf(between(&mut state, -7.0, 2.25));
            // A point about as far as the distance, in any direction.
            let bearing = between(&mut state, 0.0, std::f64::consts::TAU);
            let (north, east) = (angle * bearing.cos(), angle * bearing.sin());
            let widened = (east / lat.to_radians().cos().max(1e-9)).clamp(-180.0, 180.0);
            let point = [
                (lat + north).clamp(-90.0, 90.0),
                (lon + widened + 540.0).rem_euclid(360.0) - 180.0,
            ];
            let distance = (angle.to_radians() * EARTH_RADIUS_M) * between(&mut state, 0.9, 1.1);
            let actual = space.distance(&point);
            // At the distance itself, the point is not outside.
            assert!(
                !space.outside(&space.reach(actual), &point),
                "{point:?} from {lat}, {lon} at its own distance"
            );
            farther += usize::from(actual > distance);
            if space.outside(&space.reach(distance), &point) {
                outside += 1;
                assert!(actual > distance, "{point:?} from {lat}, {lon}: {actual} m");
            }
        }
        assert!(
            outside * 4 > farther,
            "only {outside} of {farther} are told"
        );
    }

    /// A field can hold points that are not on the sphere: they are measured
    /// as any other, and no cell that holds one is passed over.
    #[test]
    fn a_cell_past_the_coordinates_of_the_sphere_is_not_passed_over() {
        let space = Sphere {
            center: GeoPoint::new(10.0, 20.0),
        };
        for (min, max) in [
            ([-91.0, 0.0], [-90.5, 1.0]),
            ([80.0, 0.0], [95.0, 1.0]),
            ([0.0, -200.0], [1.0, -190.0]),
            ([0.0, 100.0], [1.0, f64::INFINITY]),
        ] {
            assert_eq!(space.cell_distance(&min, &max), 0.0, "{min:?} to {max:?}");
        }
    }

    /// Issue #2142: a search stops looking when it is cancelled, or when its
    /// time is up; and when it allows partial results, its time limit leaves
    /// it the nearest documents found by then, each the nearest there are.
    #[test]
    fn a_time_limit_keeps_the_nearest_found_only_for_partial_results() {
        use std::time::Duration;

        // So few match that it takes several rounds to find them, and they
        // are not measured, as the field has no DocValues.
        let world = World::random(0x99, 6_000, 1, false);
        let query = || {
            let mut query = BooleanQuery::new();
            query.add_must(NearSpec::flat(0, 20).query());
            query.add_filter(Box::new(TermQuery::new("tag", "scarce")));
            Box::new(query) as Box<dyn Query>
        };
        let all = world.hits(query());
        assert_eq!(all.len(), 20);
        let search = |interrupt: &Interrupt| {
            let _entered = interrupt.enter();
            let request = LexicalSearchRequest::new(query()).limit(1_000);
            world.store.search(request.load_documents(false))
        };
        let limited = |flag: &CancelFlag| {
            Interrupt::after(Duration::from_secs(3_600), "the test's limit").cancelled_by(flag)
        };

        let flag = CancelFlag::new();
        let armed = interrupts::arm(&flag, Some(Site::Nearest));
        let err = search(&Interrupt::never().cancelled_by(&flag)).unwrap_err();
        assert!(matches!(err, LaurusError::OperationCancelled(_)), "{err}");
        assert_eq!(armed.stops(), [Site::Nearest]);
        drop(armed);

        let mut kept = Vec::new();
        for nth in 1..40 {
            let flag = CancelFlag::new();
            let armed = interrupts::expire(&flag, Site::Nearest, nth);
            let result = search(&limited(&flag));
            if armed.stops().is_empty() {
                break;
            }
            let err = result.unwrap_err();
            assert!(matches!(err, LaurusError::DeadlineExceeded(_)), "{err}");
            drop(armed);

            let flag = CancelFlag::new();
            let _armed = interrupts::expire(&flag, Site::Nearest, nth);
            let partial = limited(&flag).for_partial_results();
            let hits = search(&partial).unwrap().hits;
            assert!(partial.cut().is_some(), "check {nth} is not recorded");
            let hits: Vec<(u64, f32)> = hits.iter().map(|hit| (hit.doc_id, hit.score)).collect();
            assert_eq!(hits[..], all[..hits.len()], "check {nth}");
            kept.push(hits.len());
        }
        assert_eq!(kept.first(), Some(&0), "{kept:?}");
        assert!(
            kept.iter().any(|&kept| 0 < kept && kept < all.len()),
            "{kept:?}"
        );
        assert_eq!(kept.last(), Some(&all.len()), "{kept:?}");
    }

    /// Without other clauses, a search that allows partial results keeps the
    /// documents that are known to be the nearest when its time limit is
    /// reached: more of them the later that is, though the points are read
    /// again when some are of one document.
    #[test]
    fn a_time_limit_keeps_the_points_known_to_be_the_nearest() {
        use std::time::Duration;

        const K: usize = 6_000;
        let world = World::random(0x9C, 12_000, 1, true);
        let near = NearSpec::flat(0, K);
        let all: Vec<u64> = world.distances(&near)[..K]
            .iter()
            .map(|near| near.doc_id)
            .collect();
        let mut kept = Vec::new();
        for nth in 1..40 {
            let flag = CancelFlag::new();
            let armed = interrupts::expire(&flag, Site::Nearest, nth);
            let limit = Interrupt::after(Duration::from_secs(3_600), "the test's limit");
            let partial = limit.cancelled_by(&flag).for_partial_results();
            let _entered = partial.enter();
            let hits = world.hits(near.query());
            if armed.stops().is_empty() {
                break;
            }
            let hits: BTreeSet<u64> = hits.into_iter().map(|(doc_id, _)| doc_id).collect();
            let nearest = all[..hits.len()].iter().copied().collect();
            assert_eq!(hits, nearest, "check {nth}");
            kept.push(hits.len());
        }
        assert!(kept.is_sorted(), "{kept:?}");
        assert!(0 < kept[0] && kept[0] < K, "{kept:?}");
        assert_eq!(kept.last(), Some(&K), "{kept:?}");
        let again = kept.windows(2).filter(|pair| pair[0] == pair[1]).count();
        assert!(again > 0, "the points were not read twice: {kept:?}");
    }

    /// Reading the points stops at a time limit too, not only what follows
    /// it: many documents are asked for, and the limit is reached at the
    /// first check.
    #[test]
    fn a_time_limit_stops_the_reading_of_the_points() {
        use std::time::Duration;

        let world = World::random(0x9A, 6_000, 1, true);
        let leaves_read = |interrupt: &Interrupt| {
            let _entered = interrupt.enter();
            let before = near_leaves();
            let request = LexicalSearchRequest::new(NearSpec::flat(0, 6_000).query()).limit(1);
            world.store.search(request).unwrap();
            near_leaves() - before
        };
        let all = leaves_read(&Interrupt::never());
        let flag = CancelFlag::new();
        let _armed = interrupts::expire(&flag, Site::Nearest, 1);
        let limit = Interrupt::after(Duration::from_secs(3_600), "the test's limit");
        let partial = limit.cancelled_by(&flag).for_partial_results();
        let read = leaves_read(&partial);
        assert!(0 < read && read < all, "{read} of {all} leaves");
    }

    /// The documents tagged `common`, which counts those it scores. Its clones
    /// share the count.
    #[derive(Debug, Clone, Default)]
    struct CountedCommon {
        scored: Arc<AtomicUsize>,
    }

    impl Query for CountedCommon {
        fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
            TermQuery::new("tag", "common").matcher(reader)
        }

        fn scorer(&self, _reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
            Ok(Box::new(self.clone()))
        }

        fn boost(&self) -> f32 {
            1.0
        }

        fn set_boost(&mut self, _boost: f32) {}

        fn description(&self) -> String {
            "CountedCommon".to_string()
        }

        fn clone_box(&self) -> Box<dyn Query> {
            Box::new(self.clone())
        }

        fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
            Ok(false)
        }

        fn cost(&self, reader: &dyn LexicalIndexReader) -> Result<u64> {
            Ok(reader.doc_count())
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    impl Scorer for CountedCommon {
        fn score(&self, _doc_id: u64, _term_freq: f32, _field_length: Option<f32>) -> Result<f32> {
            self.scored.fetch_add(1, Relaxed);
            Ok(1.0)
        }

        fn boost(&self) -> f32 {
            1.0
        }

        fn set_boost(&mut self, _boost: f32) {}

        fn max_score(&self) -> f32 {
            1.0
        }

        fn name(&self) -> &'static str {
            "CountedCommon"
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// A search whose time is up when the documents are picked looks at no
    /// others, though another optional clause matches most of the index: in
    /// the order of the scores and of a field, with the clauses run in
    /// parallel too.
    #[test]
    fn a_time_limit_leaves_the_picked_documents_alone_to_look_at() {
        use std::time::Duration;

        let world = World::random(0x9B, 1_000, 1, true);
        let near = NearSpec::flat(0, 20);
        let nearest = world.distances(&near).into_iter().take(20);
        let nearest: BTreeSet<u64> = nearest.map(|near| near.doc_id).collect();
        for (parallel, by_field) in [(false, false), (true, false), (false, true), (true, true)] {
            let what = format!("parallel {parallel}, by a field {by_field}");
            let common = CountedCommon::default();
            let search = || {
                let mut query = BooleanQuery::new();
                query.add_should(near.query());
                query.add_should(Box::new(common.clone()));
                let mut request = LexicalSearchRequest::new(Box::new(query))
                    .limit(1_000)
                    .load_documents(false)
                    .parallel(parallel);
                if by_field {
                    request = request.sort_by_field_asc("tag");
                }
                let hits = world.store.search(request).unwrap().hits;
                let hits: BTreeSet<u64> = hits.into_iter().map(|hit| hit.doc_id).collect();
                (hits, common.scored.swap(0, Relaxed))
            };
            let (hits, scored) = search();
            assert!(hits.len() > 800 && scored > 800, "{what}: {scored} scored");

            let flag = CancelFlag::new();
            let _armed = interrupts::expire(&flag, Site::Nearest, 1);
            let limit = Interrupt::after(Duration::from_secs(3_600), "the test's limit");
            let partial = limit.cancelled_by(&flag).for_partial_results();
            let _entered = partial.enter();
            let (hits, scored) = search();
            assert_eq!(hits, nearest, "{what}");
            assert!(scored <= 20, "{what}: {scored} scored");
            assert!(partial.cut().is_some(), "{what}");
        }
    }

    /// A `MustNot` clause with some of its documents missing would let them
    /// through, so none of them is kept at a time limit.
    #[test]
    fn a_time_limit_keeps_nothing_of_an_excluded_nearest_query() {
        use std::time::Duration;

        let world = line();
        let mut query = BooleanQuery::new();
        query.add_must(Box::new(TermQuery::new("tag", "common")));
        query.add_must_not(NearSpec::flat(0, 300).query());
        let flag = CancelFlag::new();
        let _armed = interrupts::expire(&flag, Site::Nearest, 1);
        let limit = Interrupt::after(Duration::from_secs(3_600), "the test's limit");
        let partial = limit.cancelled_by(&flag).for_partial_results();
        let _entered = partial.enter();
        let result = world
            .store
            .search(LexicalSearchRequest::new(Box::new(query)));
        assert!(
            matches!(result, Err(LaurusError::DeadlineExceeded(_))),
            "{result:?}"
        );
    }
}
