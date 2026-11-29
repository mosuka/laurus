//! A tree of the edges of a polyline, for the queries of the points within
//! a distance of a polyline (Issue #1783).
//!
//! The tree is built from the polyline's own order, without sorting, as
//! PostGIS builds its tree of a geography's segments (a leaf for each
//! segment): consecutive edges are grouped into leaves of [`LEAF_EDGES`], as
//! JTS groups consecutive segments into facet sequences, and neighbouring
//! nodes into parents, each node holding a volume that holds every edge
//! below it: a box, or on the sphere a circle and a band about a great
//! circle (Issue #1793), which holds a long, thin group of edges far more
//! tightly than a circle. Consecutive edges share a vertex, so a leaf is a
//! connected piece of the polyline and its volume stays small, and the tree
//! does not depend on the query's distance.
//!
//! The tree only rules edges out. A cell is tested with
//! [`PolylineTree::any`], which skips the nodes the caller's test rules out
//! and runs the caller's exact test on the edges of the leaves left. A point
//! is measured with [`PolylineTree::nearest`], a branch and bound that walks
//! the nearer child first and skips a node whose lower bound exceeds the
//! smallest distance found so far, as JTS's `IndexedFacetDistance` does: the
//! edge closest to the point is never skipped, so the smallest distance is
//! the one over every edge. The caller's volumes and lower bounds have to be
//! conservative, including the rounding, for that to hold.

/// How many consecutive edges a leaf of a [`PolylineTree`] holds: a
/// polyline of up to this many edges is one leaf, scanned as every edge was
/// before the tree.
pub(crate) const LEAF_EDGES: usize = 8;

/// The volume of a node of a [`PolylineTree`].
pub(crate) trait Volume: Clone {
    /// A volume holding both `self` and `other`.
    fn union(&self, other: &Self) -> Self;

    /// A volume holding every one of `volumes`, which is not empty: a leaf's
    /// volume. By default the fold of [`union`](Self::union); a volume that
    /// a fold would weigh by the order of its edges (Issue #1793) joins them
    /// all at once.
    fn union_all(volumes: &[Self]) -> Self {
        volumes[1..]
            .iter()
            .fold(volumes[0].clone(), |volume, other| volume.union(other))
    }
}

#[cfg(test)]
thread_local! {
    /// How many edges the trees have tested on this thread, for the tests
    /// that a tree skips most of them.
    static EDGES_TESTED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Count an edge a tree tests, in tests only.
#[inline]
fn note_edge_tested() {
    #[cfg(test)]
    EDGES_TESTED.with(|count| count.set(count.get() + 1));
}

/// How many edges the trees have tested on this thread.
#[cfg(test)]
pub(crate) fn edges_tested() -> usize {
    EDGES_TESTED.with(std::cell::Cell::get)
}

/// A node of a [`PolylineTree`].
#[derive(Debug, Clone, PartialEq)]
struct Node<V> {
    /// A volume holding every edge below the node.
    volume: V,
    /// The edges below the node, `start..end` in the polyline's order.
    start: usize,
    end: usize,
    /// The children, or `None` for a leaf.
    children: Option<(usize, usize)>,
}

/// A tree of the edges of a polyline; see the module's description.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PolylineTree<V> {
    /// The nodes, every child before its parent and the root last.
    nodes: Vec<Node<V>>,
}

impl<V: Volume> PolylineTree<V> {
    /// The tree over the edges whose volumes are `edges`, in the polyline's
    /// order; `edges` is not empty.
    pub(crate) fn new(edges: &[V]) -> Self {
        assert!(!edges.is_empty(), "a polyline has at least one edge");
        let mut nodes = Vec::new();
        let mut level: Vec<usize> = Vec::new();
        for (i, leaf) in edges.chunks(LEAF_EDGES).enumerate() {
            let volume = V::union_all(leaf);
            let start = i * LEAF_EDGES;
            nodes.push(Node {
                volume,
                start,
                end: start + leaf.len(),
                children: None,
            });
            level.push(nodes.len() - 1);
        }
        while level.len() > 1 {
            let mut parents = Vec::with_capacity(level.len().div_ceil(2));
            for pair in level.chunks(2) {
                if let [left, right] = *pair {
                    nodes.push(Node {
                        volume: nodes[left].volume.union(&nodes[right].volume),
                        start: nodes[left].start,
                        end: nodes[right].end,
                        children: Some((left, right)),
                    });
                    parents.push(nodes.len() - 1);
                } else {
                    // An odd node goes up a level alone.
                    parents.push(pair[0]);
                }
            }
            level = parents;
        }
        PolylineTree { nodes }
    }

    /// Whether `test` holds for an edge (by its index in the polyline's
    /// order) below a node that `rule_out` does not rule out. `rule_out`
    /// must not rule out a volume holding an edge for which `test` holds.
    pub(crate) fn any(
        &self,
        rule_out: impl Fn(&V) -> bool,
        mut test: impl FnMut(usize) -> bool,
    ) -> bool {
        self.any_below(self.nodes.len() - 1, &rule_out, &mut test)
    }

    fn any_below<R: Fn(&V) -> bool, T: FnMut(usize) -> bool>(
        &self,
        node: usize,
        rule_out: &R,
        test: &mut T,
    ) -> bool {
        let node = &self.nodes[node];
        if rule_out(&node.volume) {
            return false;
        }
        match node.children {
            None => (node.start..node.end).any(|edge| {
                note_edge_tested();
                test(edge)
            }),
            Some((left, right)) => {
                self.any_below(left, rule_out, test) || self.any_below(right, rule_out, test)
            }
        }
    }

    /// The smallest `distance(edge)` that is at most `limit`, or `None` when
    /// no edge's is, by branch and bound: the child with the smaller
    /// `lower_bound` is walked first, and a node whose `lower_bound` exceeds
    /// the smallest distance found so far (at first `limit`) is skipped.
    /// `lower_bound` must not exceed `distance` of any edge below a volume,
    /// for every edge closest to the point to be reached. A NaN distance
    /// is never taken, being at most nothing.
    pub(crate) fn nearest(
        &self,
        lower_bound: impl Fn(&V) -> f64,
        mut distance: impl FnMut(usize) -> f64,
        limit: f64,
    ) -> Option<f64> {
        let root = self.nodes.len() - 1;
        let mut best = limit;
        let mut found = false;
        self.nearest_below(
            root,
            lower_bound(&self.nodes[root].volume),
            &lower_bound,
            &mut distance,
            &mut best,
            &mut found,
        );
        found.then_some(best)
    }

    fn nearest_below<L: Fn(&V) -> f64, D: FnMut(usize) -> f64>(
        &self,
        node: usize,
        bound: f64,
        lower_bound: &L,
        distance: &mut D,
        best: &mut f64,
        found: &mut bool,
    ) {
        if bound > *best {
            return;
        }
        let node = &self.nodes[node];
        match node.children {
            None => {
                for edge in node.start..node.end {
                    note_edge_tested();
                    let d = distance(edge);
                    if d <= *best {
                        *best = d;
                        *found = true;
                    }
                }
            }
            Some((left, right)) => {
                let (left_bound, right_bound) = (
                    lower_bound(&self.nodes[left].volume),
                    lower_bound(&self.nodes[right].volume),
                );
                let (first, second) = if left_bound <= right_bound {
                    ((left, left_bound), (right, right_bound))
                } else {
                    ((right, right_bound), (left, left_bound))
                };
                self.nearest_below(first.0, first.1, lower_bound, distance, best, found);
                self.nearest_below(second.0, second.1, lower_bound, distance, best, found);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An interval of a line, as a volume.
    #[derive(Debug, Clone, PartialEq)]
    struct Span(f64, f64);

    impl Volume for Span {
        fn union(&self, other: &Self) -> Self {
            Span(self.0.min(other.0), self.1.max(other.1))
        }
    }

    fn spans(count: usize) -> Vec<Span> {
        (0..count).map(|i| Span(i as f64, i as f64 + 1.0)).collect()
    }

    /// Issue #1783: every edge is below exactly one leaf, in order, and a
    /// parent's volume holds its children's, for counts around the leaf
    /// size and its powers.
    #[test]
    fn a_tree_holds_every_edge_once() {
        let mut wrong = Vec::new();
        for count in [1, 2, 7, 8, 9, 16, 17, 63, 64, 65, 1_000] {
            let tree = PolylineTree::new(&spans(count));
            let mut leaves: Vec<(usize, usize)> = tree
                .nodes
                .iter()
                .filter(|node| node.children.is_none())
                .map(|node| (node.start, node.end))
                .collect();
            leaves.sort_unstable();
            let covered: Vec<usize> = leaves.iter().flat_map(|&(s, e)| s..e).collect();
            if covered != (0..count).collect::<Vec<_>>() {
                wrong.push(format!("{count} edges: the leaves cover {covered:?}"));
            }
            for node in &tree.nodes {
                if let Some((left, right)) = node.children {
                    let (l, r) = (&tree.nodes[left], &tree.nodes[right]);
                    if node.start != l.start
                        || node.end != r.end
                        || l.end != r.start
                        || node.volume.0 > l.volume.0.min(r.volume.0)
                        || node.volume.1 < l.volume.1.max(r.volume.1)
                    {
                        wrong.push(format!(
                            "{count} edges: a parent does not hold its children"
                        ));
                    }
                }
            }
            let root = &tree.nodes[tree.nodes.len() - 1].volume;
            if root != &Span(0.0, count as f64) {
                wrong.push(format!("{count} edges: the root holds {root:?}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1783: `nearest` and `any` find what a scan of every edge
    /// finds, on spans of a line and points along it.
    #[test]
    fn a_tree_finds_what_a_scan_finds() {
        let edges = spans(100);
        let tree = PolylineTree::new(&edges);
        let gap = |span: &Span, x: f64| (span.0 - x).max(x - span.1).max(0.0);
        let mut wrong = Vec::new();
        for i in 0..=400 {
            let x = -20.0 + 0.35 * f64::from(i);
            for limit in [0.0, 0.5, 3.0, f64::INFINITY] {
                let scan = edges
                    .iter()
                    .map(|span| gap(span, x))
                    .filter(|d| *d <= limit)
                    .reduce(f64::min);
                let found = tree.nearest(|span| gap(span, x), |edge| gap(&edges[edge], x), limit);
                if found != scan {
                    wrong.push(format!(
                        "nearest to {x} within {limit}: {found:?}, a scan {scan:?}"
                    ));
                }
                let any_scan = edges.iter().any(|span| gap(span, x) <= limit);
                let any_found = tree.any(
                    |span| gap(span, x) > limit,
                    |edge| gap(&edges[edge], x) <= limit,
                );
                if any_found != any_scan {
                    wrong.push(format!(
                        "any within {limit} of {x}: {any_found}, a scan {any_scan}"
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
}
