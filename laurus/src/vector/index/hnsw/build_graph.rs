//! The graph of an HNSW segment while it is built (Issue #2103).

use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::RwLock;

use crate::error::{LaurusError, Result};

/// The graph of a segment while it is built, by several threads at once.
///
/// A node is the rank of its document among those of the segment, by doc id:
/// the number that the segment file and
/// [`OrdinalHnswGraph`](super::graph::OrdinalHnswGraph) have for it, too. So
/// a neighbor takes 4 bytes, finding a node takes no hash table, and the
/// finished graph is written as it is.
///
/// Each list takes just the heap that its neighbors need, and is moved when
/// it grows. Most lists are far shorter than the longest one allowed: on the
/// lowest layer of 100,000 SIFT vectors they have 20 neighbors of 32 for an
/// `m` of 16, and 27 of 128 for one of 64.
#[derive(Debug)]
pub(super) struct BuildGraph {
    /// Where a search begins.
    pub(super) entry_point: Option<u32>,
    /// The highest layer that has a node.
    max_layer: usize,
    /// Where the lists of each node begin in `lists`, and where those of the
    /// last one end.
    first_list: Vec<u32>,
    /// The neighbors of the nodes: for each node, a list for each of its
    /// layers, from the lowest one up.
    lists: Vec<RwLock<Box<[u32]>>>,
    /// Whether a node has its neighbors on all of its layers, and a search
    /// may go through it ([`Self::is_linked`]).
    linked: Vec<AtomicBool>,
}

impl BuildGraph {
    /// A graph without edges, whose nodes are on `layer_counts` layers each.
    ///
    /// None of them is linked.
    ///
    /// # Errors
    ///
    /// Returns an error if there are more lists than a `u32` can count.
    pub(super) fn new(layer_counts: impl ExactSizeIterator<Item = usize>) -> Result<Self> {
        let nodes = layer_counts.len();
        let mut first_list = Vec::with_capacity(nodes + 1);
        first_list.push(0);
        let (mut lists, mut max_layer) = (0, 0);
        for count in layer_counts {
            lists += count;
            max_layer = max_layer.max(count.saturating_sub(1));
            first_list.push(Self::list_index(lists)?);
        }
        Ok(Self {
            entry_point: None,
            max_layer,
            first_list,
            lists: std::iter::repeat_with(RwLock::default)
                .take(lists)
                .collect(),
            linked: std::iter::repeat_with(AtomicBool::default)
                .take(nodes)
                .collect(),
        })
    }

    /// Add a node that is linked, with its neighbors on each of its layers.
    ///
    /// # Errors
    ///
    /// Returns an error if there are more lists than a `u32` can count.
    pub(super) fn push_node(&mut self, layers: Vec<Vec<u32>>) -> Result<()> {
        self.first_list
            .push(Self::list_index(self.lists.len() + layers.len())?);
        self.max_layer = self.max_layer.max(layers.len().saturating_sub(1));
        let lists = layers.into_iter().map(Vec::into_boxed_slice);
        self.lists.extend(lists.map(RwLock::new));
        self.linked.push(AtomicBool::new(true));
        Ok(())
    }

    fn list_index(index: usize) -> Result<u32> {
        u32::try_from(index).map_err(|_| {
            LaurusError::InvalidOperation(format!(
                "an HNSW graph of {index} neighbor lists is too large for a segment"
            ))
        })
    }

    /// How many nodes there are.
    pub(super) fn node_count(&self) -> usize {
        self.linked.len()
    }

    /// The highest layer that has a node, 0 without any.
    pub(super) fn max_layer(&self) -> usize {
        self.max_layer
    }

    /// How many layers `node` is on.
    pub(super) fn layer_count(&self, node: u32) -> usize {
        let node = node as usize;
        (self.first_list[node + 1] - self.first_list[node]) as usize
    }

    /// The index in `lists` of the neighbors of `node` on `layer`, `None` if
    /// it is not on it.
    #[inline]
    fn index_of(&self, node: u32, layer: usize) -> Option<usize> {
        let node = node as usize;
        let index = self.first_list[node] as usize + layer;
        (index < self.first_list[node + 1] as usize).then_some(index)
    }

    /// Copy the neighbors of `node` on `layer` to `out`, which is cleared
    /// first, and stays empty if the node is not on the layer.
    ///
    /// The buffer is the caller's, as a build does this too often to allocate
    /// one each time (Issue #1137).
    pub(super) fn copy_neighbors_into(&self, node: u32, layer: usize, out: &mut Vec<u32>) {
        out.clear();
        if let Some(index) = self.index_of(node, layer) {
            out.extend_from_slice(&self.lists[index].read());
        }
    }

    /// Replace the neighbors of `node` on `layer`, if it is on it.
    pub(super) fn set_neighbors(&self, node: u32, layer: usize, neighbors: &[u32]) {
        if let Some(index) = self.index_of(node, layer) {
            *self.lists[index].write() = neighbors.into();
        }
    }

    /// Add a neighbor to `node` on `layer`, unless it has it or is not on the
    /// layer, and replace its neighbors by those that `prune` picks out of
    /// them if there are more than `cap` then.
    ///
    /// All of this is done under one write lock (Issue #868). To prune a copy
    /// and to write it back would lose a neighbor that another thread adds
    /// meanwhile. That can be the only edge to a node, which no search would
    /// find then. `prune` must not lock another list, or two threads could
    /// wait for each other.
    ///
    /// # Errors
    ///
    /// Returns the error of `prune`.
    pub(super) fn add_neighbor(
        &self,
        node: u32,
        layer: usize,
        neighbor: u32,
        cap: usize,
        prune: impl FnOnce(&[u32]) -> Result<Vec<u32>>,
    ) -> Result<()> {
        let Some(index) = self.index_of(node, layer) else {
            return Ok(());
        };
        let mut neighbors = self.lists[index].write();
        push_new(&mut neighbors, neighbor);
        if neighbors.len() > cap {
            *neighbors = prune(&neighbors)?.into_boxed_slice();
        }
        Ok(())
    }

    /// Add a neighbor to `node` on `layer` however many it has, unless it has
    /// it or is not on the layer.
    pub(super) fn add_neighbor_beyond_cap(&mut self, node: u32, layer: usize, neighbor: u32) {
        if let Some(index) = self.index_of(node, layer) {
            push_new(self.lists[index].get_mut(), neighbor);
        }
    }

    /// Whether a search of the build may go through `node` (Issue #868).
    ///
    /// A thread that picked a node that another one is still inserting would
    /// link to a dead end. The load pairs with the store of
    /// [`Self::mark_linked`]: a thread that sees the mark sees the neighbors
    /// of the node, too.
    #[inline]
    pub(super) fn is_linked(&self, node: u32) -> bool {
        self.linked[node as usize].load(Ordering::Acquire)
    }

    /// Let searches go through `node`. To be called once its neighbors are
    /// set on all of its layers.
    pub(super) fn mark_linked(&self, node: u32) {
        self.linked[node as usize].store(true, Ordering::Release);
    }
}

/// Add `neighbor` to a list that does not have it, without room for more.
fn push_new(neighbors: &mut Box<[u32]>, neighbor: u32) {
    if !neighbors.contains(&neighbor) {
        let mut longer = std::mem::take(neighbors).into_vec();
        longer.reserve_exact(1);
        longer.push(neighbor);
        *neighbors = longer.into_boxed_slice();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(layer_counts: &[usize]) -> BuildGraph {
        BuildGraph::new(layer_counts.iter().copied()).unwrap()
    }

    fn neighbors(graph: &BuildGraph, node: u32, layer: usize) -> Vec<u32> {
        // What a caller leaves in the buffer must not show up.
        let mut out = vec![u32::MAX; 5];
        graph.copy_neighbors_into(node, layer, &mut out);
        out
    }

    fn no_prune(_: &[u32]) -> Result<Vec<u32>> {
        panic!("pruned a list that is not too long")
    }

    #[test]
    fn each_node_has_a_list_for_each_of_its_layers() {
        let graph = graph(&[1, 3, 0, 2]);
        assert_eq!((graph.node_count(), graph.max_layer()), (4, 2));
        assert_eq!([0, 1, 2, 3].map(|n| graph.layer_count(n)), [1, 3, 0, 2]);

        let all: Vec<(u32, usize)> = vec![(0, 0), (1, 0), (1, 1), (1, 2), (3, 0), (3, 1)];
        for (value, &(node, layer)) in (10..).zip(&all) {
            graph.set_neighbors(node, layer, &[value]);
        }
        for (value, &(node, layer)) in (10..).zip(&all) {
            assert_eq!(neighbors(&graph, node, layer), [value], "{node} {layer}");
        }
    }

    /// The layer above the highest one of a node is not the lowest one of
    /// the next node.
    #[test]
    fn a_layer_that_a_node_is_not_on_has_no_neighbors() {
        let mut graph = graph(&[1, 1]);
        graph.set_neighbors(1, 0, &[0]);
        graph.set_neighbors(0, 1, &[7]);
        graph.add_neighbor(0, 1, 8, 4, no_prune).unwrap();
        graph.add_neighbor_beyond_cap(0, 1, 9);
        assert_eq!(neighbors(&graph, 0, 1), [0; 0]);
        assert_eq!(neighbors(&graph, 1, 0), [0]);
        assert_eq!(neighbors(&graph, 1, 1), [0; 0]);
    }

    #[test]
    fn a_neighbor_is_added_once() {
        let mut graph = graph(&[1]);
        for neighbor in [3, 1, 3, 1] {
            graph.add_neighbor(0, 0, neighbor, 2, no_prune).unwrap();
        }
        assert_eq!(neighbors(&graph, 0, 0), [3, 1]);
        graph.add_neighbor_beyond_cap(0, 0, 3);
        assert_eq!(neighbors(&graph, 0, 0), [3, 1]);
    }

    #[test]
    fn a_list_that_gets_too_long_is_pruned() {
        let mut graph = graph(&[1]);
        graph.set_neighbors(0, 0, &[5, 6]);
        let prune = |all: &[u32]| {
            assert_eq!(all, [5, 6, 7]);
            Ok(vec![7])
        };
        graph.add_neighbor(0, 0, 7, 2, prune).unwrap();
        assert_eq!(neighbors(&graph, 0, 0), [7]);

        let error = graph.add_neighbor(0, 0, 8, 1, |_| Err(LaurusError::internal("no prune")));
        assert!(error.unwrap_err().to_string().contains("no prune"));

        for neighbor in 10..20 {
            graph.add_neighbor_beyond_cap(0, 0, neighbor);
        }
        assert!(neighbors(&graph, 0, 0).ends_with(&[17, 18, 19]));
    }

    /// Nodes of a finished graph are linked, new ones are not.
    #[test]
    fn nodes_can_be_added_with_their_neighbors() {
        let mut graph = graph(&[1]);
        graph.push_node(vec![vec![0], vec![], vec![0]]).unwrap();
        graph.push_node(Vec::new()).unwrap();
        assert_eq!((graph.node_count(), graph.max_layer()), (3, 2));
        assert_eq!([0, 1, 2].map(|n| graph.layer_count(n)), [1, 3, 0]);
        assert_eq!([0, 1, 2].map(|n| graph.is_linked(n)), [false, true, true]);
        assert_eq!(neighbors(&graph, 1, 0), [0]);
        assert_eq!(neighbors(&graph, 1, 1), [0; 0]);
        assert_eq!(neighbors(&graph, 1, 2), [0]);

        graph.mark_linked(0);
        assert!(graph.is_linked(0));
    }

    /// Issue #868: a neighbor that one thread adds is not lost while another
    /// one prunes the same list.
    #[test]
    fn neighbors_added_at_the_same_time_are_all_seen() {
        const THREADS: u32 = 4;
        const EACH: u32 = 500;
        let graph = graph(&[1]);
        let dropped = parking_lot::Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for thread in 0..THREADS {
                let (graph, dropped) = (&graph, &dropped);
                scope.spawn(move || {
                    for i in 0..EACH {
                        let neighbor = thread * EACH + i;
                        let prune = |all: &[u32]| {
                            let (old, new) = all.split_at(all.len() / 2);
                            dropped.lock().extend_from_slice(old);
                            std::thread::yield_now();
                            Ok(new.to_vec())
                        };
                        graph.add_neighbor(0, 0, neighbor, 8, prune).unwrap();
                    }
                });
            }
        });
        let mut seen = dropped.into_inner();
        seen.extend(neighbors(&graph, 0, 0));
        seen.sort_unstable();
        assert_eq!(seen, (0..THREADS * EACH).collect::<Vec<u32>>());
    }
}
