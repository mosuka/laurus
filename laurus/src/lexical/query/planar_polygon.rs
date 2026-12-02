//! A polygon in a plane, with holes, for the polygon queries: the `Geo`
//! polygon's in latitude and longitude (Issue #1596), and the `Geo3d`
//! polygon's in the plane its directions project to (Issue #1761).
//!
//! A point is `[u, v]`: `u` is the coordinate the rings' edges are indexed
//! by (latitude, for the `Geo` polygon), and the crossing number casts its
//! ray toward greater `v` (longitude). A point within the tolerance
//! [`PlanarTolerance::ON_EDGE`] of an edge is on it: inside, on an edge of
//! the exterior, and outside, on an edge of a hole. The two polygons differ
//! only in that tolerance, a type parameter, so that each is compiled with
//! its own constant.

use std::marker::PhantomData;
use std::sync::Arc;

use crate::lexical::index::structures::visitor::CellRelation;

/// The tolerance of a [`PlanarPolygon`]: how near an edge a point is on it,
/// in the plane's units.
pub(crate) trait PlanarTolerance {
    /// How near an edge a point is on it.
    const ON_EDGE: f64;
}

#[cfg(test)]
thread_local! {
    /// How many edges the trees of every polygon have tested on this
    /// thread, for the test that a tree skips most of them.
    static EDGES_TESTED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Count an edge a tree tests, in tests only.
#[inline]
fn note_edge_tested() {
    #[cfg(test)]
    EDGES_TESTED.with(|count| count.set(count.get() + 1));
}

/// How many edges the trees have tested on this thread so far, in tests
/// only.
#[cfg(test)]
pub(crate) fn edges_tested() -> usize {
    EDGES_TESTED.with(std::cell::Cell::get)
}

/// A polygon in a plane: the edges of its rings, the exterior first, each in
/// an [`EdgeTree`], and the exterior's bounding box.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PlanarPolygon<T> {
    /// The trees of the rings, the exterior first. Shared, so that cloning a
    /// query does not copy them.
    rings: Arc<[EdgeTree<T>]>,
    /// The exterior's bounding box, as in its tree; kept here too, since
    /// every point and cell checks it first.
    min: [f64; 2],
    max: [f64; 2],
}

impl<T: PlanarTolerance> PlanarPolygon<T> {
    /// The polygon of `rings`, each closed, the exterior first; there is at
    /// least one.
    pub(crate) fn new(rings: &[Vec<[f64; 2]>]) -> Self {
        let rings: Arc<[EdgeTree<T>]> = rings.iter().map(|ring| EdgeTree::new(ring)).collect();
        let (min, max) = (rings[0].min, rings[0].max);
        PlanarPolygon { rings, min, max }
    }

    /// The low corner of the exterior's bounding box.
    pub(crate) fn min(&self) -> [f64; 2] {
        self.min
    }

    /// The high corner of the exterior's bounding box.
    pub(crate) fn max(&self) -> [f64; 2] {
        self.max
    }

    /// The trees of the rings, the exterior first.
    #[cfg(test)]
    pub(crate) fn rings(&self) -> &[EdgeTree<T>] {
        &self.rings
    }

    /// Whether `(u, v)` is inside the polygon: inside or on the exterior,
    /// and neither inside nor on a hole.
    pub(crate) fn contains(&self, u: f64, v: f64) -> bool {
        !self.rings[0].far_from(u, v) && self.contains_unchecked(u, v)
    }

    /// [`contains`](Self::contains) without the exterior's bounding box,
    /// which the caller checks first, and which for the corner of a cell
    /// would only save time.
    pub(crate) fn contains_unchecked(&self, u: f64, v: f64) -> bool {
        self.rings[0].scan_contains(u, v) && !self.rings[1..].iter().any(|hole| hole.contains(u, v))
    }

    /// How the box `cell`, `[min_u, min_v, max_u, max_v]`, relates to the
    /// polygon: `Inside` when every point of it is inside, `Outside` when
    /// none is, and `Crosses` when an edge of a ring comes within
    /// [`PlanarTolerance::ON_EDGE`] and `slack` of it.
    ///
    /// `slack` is how far a point of the caller's may stray from the box by
    /// rounding, beyond the tolerance; 0 when the points are the box's own.
    pub(crate) fn relate(&self, cell: [f64; 4], slack: f64) -> CellRelation {
        // The box widened by the tolerance of an edge, so that no point
        // closer than that to an edge is left to the corner below.
        let widen = T::ON_EDGE + slack;
        let near = [
            cell[0] - widen,
            cell[1] - widen,
            cell[2] + widen,
            cell[3] + widen,
        ];
        let (min, max) = (self.min, self.max);
        if near[2] < min[0] || near[0] > max[0] || near[3] < min[1] || near[1] > max[1] {
            return CellRelation::Outside;
        }
        // The exterior's box was just checked, so it is scanned without.
        if self.rings[0].scan_meets(near) || self.rings[1..].iter().any(|hole| hole.meets(near)) {
            return CellRelation::Crosses;
        }
        // No edge comes near the box, so every point of it is on the same
        // side of every ring as its corner.
        if self.contains_unchecked(cell[0], cell[1]) {
            CellRelation::Inside
        } else {
            CellRelation::Outside
        }
    }
}

/// The fewest edges for which an [`EdgeTree`] searches its tree: a ring of
/// fewer is scanned edge by edge, in its own order, as the linear scan did.
/// Measured for Issue #1762 on regular polygons, on one core: from 8 to 16
/// edges the tree took 6% to 18% less time per point and 23% to 33% less
/// per cell than the scan, and below 8 the two were within 8% of each
/// other per point, either way, so the scan is kept there.
pub(crate) const TREE_MIN_EDGES: usize = 8;

/// An edge of a ring in an [`EdgeTree`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TreeEdge {
    /// The edge's ends `[u, v]`, in the ring's order.
    a: [f64; 2],
    b: [f64; 2],
    /// The edge's lowest `u`.
    low: f64,
    /// The highest `u` of the edges of the subtree whose node this edge is
    /// (its own highest `u` before the tree is built).
    max: f64,
}

/// The edges of one closed ring, indexed by `u` as Lucene's `EdgeTree`
/// (Issue #1762): sorted by their lowest `u`, then their highest, and read
/// as a balanced binary tree whose node is the middle of a range, each node
/// holding the highest `u` of its subtree. A search skips a subtree when it
/// is above that `u`, and a node with the subtree after it when it is below
/// the node's lowest `u`, since every edge there starts higher.
///
/// The tests on each edge are the linear scan's ([`on_segment`],
/// [`ray_crosses`], [`segment_meets_box`]), and an edge is skipped only
/// where they cannot hold, so the results are exactly those of testing
/// every edge. A ring of fewer than [`TREE_MIN_EDGES`] edges is scanned
/// without the tree.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EdgeTree<T> {
    /// The edges, sorted; see the type's description.
    pub(crate) edges: Vec<TreeEdge>,
    /// The ring's bounding box `[u, v]`.
    min: [f64; 2],
    max: [f64; 2],
    tolerance: PhantomData<T>,
}

impl<T: PlanarTolerance> EdgeTree<T> {
    /// The tree of the edges of `ring` (closed).
    fn new(ring: &[[f64; 2]]) -> Self {
        let mut edges: Vec<TreeEdge> = ring
            .windows(2)
            .map(|edge| {
                let (a, b) = (edge[0], edge[1]);
                TreeEdge {
                    a,
                    b,
                    low: a[0].min(b[0]),
                    max: a[0].max(b[0]),
                }
            })
            .collect();
        // A ring scanned edge by edge keeps its order, as the linear scan.
        if edges.len() >= TREE_MIN_EDGES {
            edges.sort_by(|x, y| x.low.total_cmp(&y.low).then(x.max.total_cmp(&y.max)));
            pull_up_max(&mut edges);
        }
        let (min, max) = ring_bounds(ring);
        EdgeTree {
            edges,
            min,
            max,
            tolerance: PhantomData,
        }
    }

    /// Whether `(u, v)` is outside the ring's bounding box by more than
    /// [`PlanarTolerance::ON_EDGE`]: then it is on no edge, and the ring
    /// flips its crossing number an even number of times (every edge it
    /// reaches in `u`, below it in `v`; none, above it).
    fn far_from(&self, u: f64, v: f64) -> bool {
        u < self.min[0] - T::ON_EDGE
            || u > self.max[0] + T::ON_EDGE
            || v < self.min[1] - T::ON_EDGE
            || v > self.max[1] + T::ON_EDGE
    }

    /// Whether the box `near`, `[min_u, min_v, max_u, max_v]`, is outside
    /// the ring's bounding box by more than [`PlanarTolerance::ON_EDGE`]:
    /// then the clipping of [`segment_meets_box`] rejects every edge (within
    /// that, by rounding, it may not).
    fn box_far_from(&self, near: [f64; 4]) -> bool {
        near[2] < self.min[0] - T::ON_EDGE
            || near[0] > self.max[0] + T::ON_EDGE
            || near[3] < self.min[1] - T::ON_EDGE
            || near[1] > self.max[1] + T::ON_EDGE
    }

    /// Whether `(u, v)` is inside the ring or on it, as the crossing number
    /// over every edge says.
    fn contains(&self, u: f64, v: f64) -> bool {
        !self.far_from(u, v) && self.scan_contains(u, v)
    }

    /// [`contains`](Self::contains) without the bounding box, for the
    /// exterior, whose box the polygon checks first.
    #[inline]
    fn scan_contains(&self, u: f64, v: f64) -> bool {
        if self.edges.len() < TREE_MIN_EDGES {
            let mut inside = false;
            for edge in &self.edges {
                note_edge_tested();
                if on_segment::<T>(edge.a, edge.b, u, v) {
                    return true;
                }
                if ray_crosses(edge.a, edge.b, u, v) {
                    inside = !inside;
                }
            }
            return inside;
        }
        tree_contains::<T>(&self.edges, u, v)
    }

    /// Whether an edge meets the box `near`, `[min_u, min_v, max_u, max_v]`,
    /// as [`segment_meets_box`] says.
    fn meets(&self, near: [f64; 4]) -> bool {
        !self.box_far_from(near) && self.scan_meets(near)
    }

    /// [`meets`](Self::meets) without the bounding box, for the exterior,
    /// whose box the polygon checks first.
    #[inline]
    fn scan_meets(&self, near: [f64; 4]) -> bool {
        if self.edges.len() < TREE_MIN_EDGES {
            return self.edges.iter().any(|edge| {
                note_edge_tested();
                segment_meets_box(edge.a, edge.b, near)
            });
        }
        box_meets::<T>(&self.edges, near)
    }
}

/// Whether `(u, v)` is inside the ring of the tree `edges` or on it,
/// through [`point_meets`]; kept out of line, so that the scan of a small
/// ring stays small where it is inlined.
#[inline(never)]
fn tree_contains<T: PlanarTolerance>(edges: &[TreeEdge], u: f64, v: f64) -> bool {
    let mut inside = false;
    point_meets::<T>(edges, u, v, &mut inside) || inside
}

/// Set each node's `max` of the tree over `edges` to the highest `u` of its
/// subtree, and return the highest of all.
fn pull_up_max(edges: &mut [TreeEdge]) -> f64 {
    if edges.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mid = edges.len() / 2;
    let (left, rest) = edges.split_at_mut(mid);
    let (node, right) = rest.split_first_mut().expect("mid < len");
    node.max = node.max.max(pull_up_max(left)).max(pull_up_max(right));
    node.max
}

/// Over the subtree `edges`: whether `(u, v)` is on an edge, flipping
/// `inside` for each edge [`ray_crosses`]. An edge more than
/// [`PlanarTolerance::ON_EDGE`] above or below `u` is neither, so a subtree
/// whose highest `u` is that far below it is skipped, and so are a node and
/// the subtree after it when the node starts that far above it.
fn point_meets<T: PlanarTolerance>(edges: &[TreeEdge], u: f64, v: f64, inside: &mut bool) -> bool {
    if edges.is_empty() {
        return false;
    }
    let mid = edges.len() / 2;
    let node = &edges[mid];
    if u > node.max + T::ON_EDGE {
        return false;
    }
    if point_meets::<T>(&edges[..mid], u, v, inside) {
        return true;
    }
    if u < node.low - T::ON_EDGE {
        return false;
    }
    note_edge_tested();
    if on_segment::<T>(node.a, node.b, u, v) {
        return true;
    }
    if ray_crosses(node.a, node.b, u, v) {
        *inside = !*inside;
    }
    point_meets::<T>(&edges[mid + 1..], u, v, inside)
}

/// Over the subtree `edges`: whether an edge meets the box `near`. The
/// clipping of [`segment_meets_box`] can take an edge whose end is within an
/// ulp of the box for meeting it, so only an edge more than
/// [`PlanarTolerance::ON_EDGE`] beyond the box in `u` is skipped.
fn box_meets<T: PlanarTolerance>(edges: &[TreeEdge], near: [f64; 4]) -> bool {
    if edges.is_empty() {
        return false;
    }
    let mid = edges.len() / 2;
    let node = &edges[mid];
    if near[0] > node.max + T::ON_EDGE {
        return false;
    }
    if box_meets::<T>(&edges[..mid], near) {
        return true;
    }
    if near[2] < node.low - T::ON_EDGE {
        return false;
    }
    note_edge_tested();
    segment_meets_box(node.a, node.b, near) || box_meets::<T>(&edges[mid + 1..], near)
}

/// The bounding box of `ring`, `[u, v]`.
pub(crate) fn ring_bounds(ring: &[[f64; 2]]) -> ([f64; 2], [f64; 2]) {
    let mut min = [f64::INFINITY; 2];
    let mut max = [f64::NEG_INFINITY; 2];
    for point in ring {
        for dim in 0..2 {
            min[dim] = min[dim].min(point[dim]);
            max[dim] = max[dim].max(point[dim]);
        }
    }
    (min, max)
}

/// Whether the ray from `(u, v)` toward greater `v` crosses the edge from
/// `a` to `b`: one step of the crossing number.
#[inline]
pub(crate) fn ray_crosses(a: [f64; 2], b: [f64; 2], u: f64, v: f64) -> bool {
    (a[0] > u) != (b[0] > u) && v < a[1] + (u - a[0]) * (b[1] - a[1]) / (b[0] - a[0])
}

/// Whether `(u, v)` is within [`PlanarTolerance::ON_EDGE`] of the segment
/// from `a` to `b`.
#[inline]
pub(crate) fn on_segment<T: PlanarTolerance>(a: [f64; 2], b: [f64; 2], u: f64, v: f64) -> bool {
    if u < a[0].min(b[0]) - T::ON_EDGE
        || u > a[0].max(b[0]) + T::ON_EDGE
        || v < a[1].min(b[1]) - T::ON_EDGE
        || v > a[1].max(b[1]) + T::ON_EDGE
    {
        return false;
    }
    let (d_u, d_v) = (b[0] - a[0], b[1] - a[1]);
    let length = d_u.hypot(d_v);
    if length == 0.0 {
        return true;
    }
    let cross = d_v * (u - a[0]) - d_u * (v - a[1]);
    (cross / length).abs() <= T::ON_EDGE
}

/// Whether the segment from `a` to `b` (`[u, v]`) meets the closed box
/// `[min_u, min_v, max_u, max_v]`, by clipping it to the box
/// (Liang-Barsky).
#[inline]
pub(crate) fn segment_meets_box(a: [f64; 2], b: [f64; 2], cell: [f64; 4]) -> bool {
    let (d_u, d_v) = (b[0] - a[0], b[1] - a[1]);
    let (mut enter, mut leave) = (0.0_f64, 1.0_f64);
    for (p, q) in [
        (-d_u, a[0] - cell[0]),
        (d_u, cell[2] - a[0]),
        (-d_v, a[1] - cell[1]),
        (d_v, cell[3] - a[1]),
    ] {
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
    true
}
