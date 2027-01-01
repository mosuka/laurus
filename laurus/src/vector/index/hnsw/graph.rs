/// Read-only, ordinal-addressed HNSW graph used by the search path
/// (Issue #686).
///
/// Nodes are identified by their **segment-local u32 ordinal** — the rank
/// of the node's doc id in the ascending, deduplicated record doc-id
/// sequence of the segment. Adjacency lists store ordinals, so the search
/// hot loop expands neighbours with plain `Vec` indexing, and the visited
/// bitmap can be sized by [`node_count`](Self::node_count) instead of the
/// global doc-id space.
///
/// This type is built by `HnswIndexReader::load` (from either the v1
/// doc_id-encoded graph block or the v2 ordinal-encoded one) and is never
/// mutated: the write path has a graph of its own, with the same ordinals.
#[derive(Debug, Clone)]
pub struct OrdinalHnswGraph {
    /// Entry point ordinal, `None` for an empty graph.
    entry_point: Option<u32>,
    /// Maximum level currently in the graph.
    max_level: usize,
    /// Ordinal → doc id table, strictly ascending (= the deduplicated
    /// record doc-id sequence of the segment).
    doc_ids: std::sync::Arc<[u64]>,
    /// `nodes[ordinal][level]` → neighbour ordinals.
    nodes: Vec<Vec<Vec<u32>>>,
}

impl OrdinalHnswGraph {
    /// Build a validated ordinal graph from its parts.
    ///
    /// # Arguments
    ///
    /// * `entry_point` - Entry point ordinal, `None` for an empty graph.
    /// * `max_level` - Maximum level in the graph.
    /// * `doc_ids` - Ordinal → doc id table; must be strictly ascending
    ///   and have exactly one entry per graph node.
    /// * `nodes` - Per-ordinal layered neighbour lists (ordinals).
    ///
    /// # Returns
    ///
    /// The graph, or an error if `nodes.len() != doc_ids.len()`, the
    /// entry point is out of range, or any neighbour ordinal is out of
    /// range (corrupt segment).
    pub fn from_parts(
        entry_point: Option<u32>,
        max_level: usize,
        doc_ids: std::sync::Arc<[u64]>,
        nodes: Vec<Vec<Vec<u32>>>,
    ) -> crate::error::Result<Self> {
        let node_count = doc_ids.len();
        if nodes.len() != node_count {
            return Err(crate::error::LaurusError::index(format!(
                "HNSW ordinal graph corrupt: {} nodes for {} unique record doc ids",
                nodes.len(),
                node_count
            )));
        }
        if let Some(entry) = entry_point
            && entry as usize >= node_count
        {
            return Err(crate::error::LaurusError::index(format!(
                "HNSW ordinal graph corrupt: entry ordinal {entry} out of range \
                 (node count {node_count})"
            )));
        }
        for (ord, layers) in nodes.iter().enumerate() {
            for neighbors in layers {
                for &n in neighbors {
                    if n as usize >= node_count {
                        return Err(crate::error::LaurusError::index(format!(
                            "HNSW ordinal graph corrupt: node {ord} has neighbour \
                             ordinal {n} out of range (node count {node_count})"
                        )));
                    }
                }
            }
        }
        Ok(Self {
            entry_point,
            max_level,
            doc_ids,
            nodes,
        })
    }

    /// Entry point ordinal, `None` for an empty graph.
    pub fn entry_point(&self) -> Option<u32> {
        self.entry_point
    }

    /// Maximum level currently in the graph.
    pub fn max_level(&self) -> usize {
        self.max_level
    }

    /// Number of nodes in the graph.
    ///
    /// Also the length of the [`doc_ids`](Self::doc_ids) table and the
    /// exclusive upper bound of every valid ordinal, so the searcher can
    /// size its visited bitmap from this.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Translate an ordinal to its doc id.
    ///
    /// # Arguments
    ///
    /// * `ord` - A valid ordinal (`< node_count`); validated at
    ///   construction, so hot-path callers index without re-checking.
    ///
    /// # Returns
    ///
    /// The doc id at rank `ord`.
    #[inline]
    pub fn doc_id(&self, ord: u32) -> u64 {
        self.doc_ids[ord as usize]
    }

    /// Neighbour ordinals of `ord` at `level`.
    ///
    /// # Arguments
    ///
    /// * `ord` - A valid ordinal (`< node_count`).
    /// * `level` - The layer level.
    ///
    /// # Returns
    ///
    /// The neighbour slice, or `None` if the node has no such level.
    #[inline]
    pub fn neighbors(&self, ord: u32, level: usize) -> Option<&[u32]> {
        self.nodes[ord as usize].get(level).map(Vec::as_slice)
    }

    /// The full ordinal → doc id table (ascending).
    pub fn doc_ids(&self) -> &std::sync::Arc<[u64]> {
        &self.doc_ids
    }

    /// Translate a doc id to its ordinal via binary search.
    ///
    /// Cold paths and tests only — the hot loop never needs this
    /// direction.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - The doc id to look up.
    ///
    /// # Returns
    ///
    /// The ordinal, or `None` if the doc id has no node in this graph.
    pub fn ord_of(&self, doc_id: u64) -> Option<u32> {
        self.doc_ids
            .binary_search(&doc_id)
            .ok()
            .map(|ord| ord as u32)
    }

    /// A cursor that translates ascending doc ids to their ordinals (Issue
    /// #2123).
    pub(crate) fn ordinals(&self) -> OrdinalCursor<'_> {
        let doc_ids = &self.doc_ids[..];
        let ends = doc_ids.first().zip(doc_ids.last());
        let dense = ends.is_none_or(|(first, last)| last - first == doc_ids.len() as u64 - 1);
        OrdinalCursor {
            doc_ids,
            dense,
            at: 0,
        }
    }

    /// Iterate over all nodes as `(doc_id, layers-of-neighbour-ordinals)`
    /// pairs in ordinal (= ascending doc id) order.
    ///
    /// # Returns
    ///
    /// An iterator yielding `(u64, &Vec<Vec<u32>>)` pairs.
    pub fn iter_nodes(&self) -> impl Iterator<Item = (u64, &Vec<Vec<u32>>)> {
        self.doc_ids
            .iter()
            .zip(self.nodes.iter())
            .map(|(&doc_id, layers)| (doc_id, layers))
    }
}

/// Translates ascending doc ids to their ordinals, side by side with the
/// ascending table of the graph (Issue #2123).
///
/// For many doc ids this costs less than looking each of them up: nothing
/// but a subtraction where the ids of the segment have no gaps, and else a
/// search that starts where the last one ended.
pub(crate) struct OrdinalCursor<'a> {
    doc_ids: &'a [u64],
    /// Whether the ids have no gaps, so that they tell their ordinals.
    dense: bool,
    /// The ordinal of the first doc id that is not less than the last one
    /// asked for.
    at: usize,
}

impl OrdinalCursor<'_> {
    /// The ordinal of a doc id.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - The doc id, no less than the one before.
    ///
    /// # Returns
    ///
    /// The ordinal, or `None` if the doc id has no node in the graph.
    #[inline]
    pub(crate) fn seek(&mut self, doc_id: u64) -> Option<u32> {
        if self.dense {
            let ord = doc_id.checked_sub(*self.doc_ids.first()?)?;
            return (ord < self.doc_ids.len() as u64).then_some(ord as u32);
        }
        // Double the step until it passes `doc_id`, and search the last one.
        let ahead = &self.doc_ids[self.at..];
        let mut end = 1;
        while end < ahead.len() && ahead[end] < doc_id {
            end *= 2;
        }
        let start = end / 2;
        let last_step = &ahead[start..ahead.len().min(end + 1)];
        self.at += start + last_step.partition_point(|&id| id < doc_id);
        (self.doc_ids.get(self.at) == Some(&doc_id)).then_some(self.at as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn doc_ids(ids: &[u64]) -> Arc<[u64]> {
        Arc::from(ids.to_vec())
    }

    #[test]
    fn ordinal_graph_from_parts_roundtrips_accessors() {
        // 3 nodes: doc ids 10, 20, 30; node 0 has two levels.
        let nodes = vec![
            vec![vec![1, 2], vec![1]],
            vec![vec![0, 2]],
            vec![vec![0, 1]],
        ];
        let g = OrdinalHnswGraph::from_parts(Some(0), 1, doc_ids(&[10, 20, 30]), nodes).unwrap();

        assert_eq!(g.entry_point(), Some(0));
        assert_eq!(g.max_level(), 1);
        assert_eq!(g.node_count(), 3);
        assert_eq!(g.doc_id(0), 10);
        assert_eq!(g.doc_id(2), 30);
        assert_eq!(g.neighbors(0, 0), Some(&[1u32, 2][..]));
        assert_eq!(g.neighbors(0, 1), Some(&[1u32][..]));
        assert_eq!(g.neighbors(1, 1), None);
        assert_eq!(g.ord_of(20), Some(1));
        assert_eq!(g.ord_of(15), None);

        let collected: Vec<u64> = g.iter_nodes().map(|(id, _)| id).collect();
        assert_eq!(collected, vec![10, 20, 30]);
    }

    #[test]
    fn ordinal_graph_empty_is_valid() {
        let g = OrdinalHnswGraph::from_parts(None, 0, doc_ids(&[]), Vec::new()).unwrap();
        assert_eq!(g.entry_point(), None);
        assert_eq!(g.node_count(), 0);
        assert_eq!(g.ord_of(1), None);
    }

    /// Issue #2123: the cursor finds what a binary search of each doc id
    /// finds, for ids with and without gaps, whatever it skips.
    #[test]
    fn the_cursor_finds_the_ordinals_of_ascending_doc_ids() {
        let tables: [Vec<u64>; 6] = [
            vec![],
            vec![7],
            (40..90).collect(),
            (0..60).map(|i| i * 3 + 5).collect(),
            (0..20).chain(70..75).chain([300, u64::MAX]).collect(),
            vec![0, u64::MAX],
        ];
        for ids in tables {
            let nodes = vec![vec![Vec::new()]; ids.len()];
            let graph = OrdinalHnswGraph::from_parts(None, 0, doc_ids(&ids), nodes).unwrap();
            for step in [1, 2, 7, 31, 100] {
                let mut cursor = graph.ordinals();
                for doc_id in (0..400).step_by(step).chain([u64::MAX, u64::MAX]) {
                    let found = cursor.seek(doc_id);
                    assert_eq!(found, graph.ord_of(doc_id), "{doc_id} in {ids:?}");
                }
            }
        }
    }

    #[test]
    fn ordinal_graph_rejects_node_count_mismatch() {
        let err =
            OrdinalHnswGraph::from_parts(None, 0, doc_ids(&[10, 20]), vec![vec![]]).unwrap_err();
        assert!(err.to_string().contains("unique record doc ids"));
    }

    #[test]
    fn ordinal_graph_rejects_out_of_range_entry_point() {
        let err =
            OrdinalHnswGraph::from_parts(Some(2), 0, doc_ids(&[10, 20]), vec![vec![], vec![]])
                .unwrap_err();
        assert!(err.to_string().contains("entry ordinal"));
    }

    #[test]
    fn ordinal_graph_rejects_out_of_range_neighbor() {
        let err = OrdinalHnswGraph::from_parts(
            None,
            0,
            doc_ids(&[10, 20]),
            vec![vec![vec![7]], vec![vec![0]]],
        )
        .unwrap_err();
        assert!(err.to_string().contains("neighbour ordinal 7"));
    }
}
