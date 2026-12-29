//! HNSW (Hierarchical Navigable Small World) index builder for approximate search.

use std::sync::Arc;

use crate::error::{LaurusError, Result};
use crate::storage::Storage;
use crate::util::alloc_bounds::{checked_capacity, checked_usize};
use crate::vector::core::distance::DistanceMetric;
use crate::vector::core::rerank::RerankStorageKind;
use crate::vector::core::vector::{Vector, l2_norm};
use crate::vector::index::HnswIndexConfig;
use crate::vector::index::field::LegacyVectorFieldWriter;
use crate::vector::index::format::{
    QuantHeader, VERSION_FIELD_DICT, VERSION_ORDINAL_GRAPH, VectorSegmentHeader, build_field_dict,
    record_prefix_size,
};
use crate::vector::index::hnsw::build_graph::BuildGraph;
use crate::vector::index::quantized_io::{
    quantize_into, quantized_record_payload_size, read_dequantized_vector,
    train_quant_params_or_neutral, write_quantized_record,
};
use crate::vector::index::rerank_sidecar::{read_sidecar, write_sidecar_streaming};
use crate::vector::index::row::{Row, check_vector, rows_of};
use crate::vector::writer::{VectorIndexWriter, VectorIndexWriterConfig};
use bit_vec::BitVec;
use rand::{RngExt, SeedableRng};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};

/// Fixed seed for the HNSW level-selection RNG (Issue #841).
///
/// Level selection needs no secret randomness — what matters is the
/// geometric level distribution, not its unpredictability — so the
/// build uses a deterministic generator seeded with this constant.
/// This makes graph topology reproducible for a given insertion order:
/// segment builds, merges, and topology-sensitive tests all become
/// deterministic instead of flaking on unlucky layouts. Precedent:
/// Lucene's `HnswGraphBuilder` builds with `DEFAULT_RAND_SEED = 42`.
const LEVEL_RNG_SEED: u64 = 42;

/// Derive an independent, deterministic RNG seed for `doc_id`'s level
/// assignment (Issue #637).
///
/// Advancing one shared sequential RNG across every node (the pre-#637
/// approach) makes node N's draw depend on how many random numbers every
/// prior node happened to consume, which serializes level assignment onto
/// the main thread before the parallel insertion phase can even start.
/// Seeding a fresh RNG per doc_id from a well-mixed hash of
/// `(LEVEL_RNG_SEED, doc_id)` instead makes each node's level computable
/// independently — and therefore in parallel via `rayon::par_iter` — while
/// staying deterministic for that doc_id regardless of thread scheduling
/// (preserving Issue #841's invariant under a different exact RNG stream;
/// the specific levels a given corpus produces change, but build-to-build
/// reproducibility for the same corpus does not).
///
/// The mixing step is the SplitMix64 finalizer: a plain `SEED ^ doc_id`
/// would leave sequential doc_ids (0, 1, 2, ...) producing seeds that
/// differ only in a few low bits, which does not scramble a PRNG's early
/// output well.
#[inline]
fn level_rng_seed_for(doc_id: u64) -> u64 {
    let mut z = LEVEL_RNG_SEED ^ doc_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The highest layer that a node can have.
const MAX_LAYER: usize = 16;

/// The order in which a build inserts `new_nodes`, given by doc id (Issue
/// #2102): first the nodes of the upper layers, scattered by a hash of their
/// doc id, then the others by doc id.
///
/// # Arguments
///
/// * `new_nodes` - The nodes to insert.
/// * `is_upper` - Whether a node is on a layer above the lowest one.
/// * `doc_id` - The document of a node.
///
/// By doc id alone, a build of vectors that move slowly with the doc id, as
/// the frames of a video do, links each node to the ones right before it. Few
/// edges lead far, and a search can miss a tenth of the vectors and more,
/// however large its `ef_search` is. Here, the scattered nodes, about `1 / m`
/// of all, have spread over the whole data and linked to each other before
/// the others come. Of 60 builds of 5,000 vectors on a curve, 27 found less
/// than 99% of the vectors by themselves when built by doc id, and none did
/// in this order.
///
/// Scattering the other nodes as well finds little more, and it took 1.8 to
/// 1.9 times the CPU time on such data: nodes that are near to each other are
/// cheap to insert one after the other.
fn insertion_order(
    new_nodes: impl Iterator<Item = u32> + Clone,
    is_upper: impl Fn(u32) -> bool,
    doc_id: impl Fn(u32) -> u64,
) -> Vec<u32> {
    let mut order: Vec<u32> = new_nodes.clone().filter(|&node| is_upper(node)).collect();
    order.sort_by_cached_key(|&node| level_rng_seed_for(doc_id(node)));
    order.reserve_exact(new_nodes.clone().count() - order.len());
    order.extend(new_nodes.filter(|&node| !is_upper(node)));
    order
}

/// How much longer than the shortest vector the longest one may be for the
/// vectors to count as equally long (Issue #2088).
///
/// Vectors that were normalized are not exactly equally long any more once a
/// merge has read them back from int8: up to 0.8% apart for 20,000 text
/// embeddings. A graph built by the inner product alone is still sound at 2%,
/// even for clusters of nearly equal vectors.
const EQUAL_LENGTH_TOLERANCE: f32 = 0.02;

/// Number of consecutive new nodes a parallel-build worker claims, and
/// inserts sequentially, at a time (Issue #1238).
///
/// Small on purpose. Larger batches behave more and more like the
/// contiguous per-thread ranges this scheme replaces (self-recall@10 on the
/// `hnsw_coldstart_recall_test` corpus, 4 threads: 0.9987 at 16, 0.9954 at
/// 64, 0.9851 at 256). Claiming one node at a time is worse too (0.9958):
/// the nodes then inserted together are adjacent in input order, and the
/// visibility gate (Issue #868) hides each one from the others, so
/// neighbors on a sorted corpus never link to each other.
#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_INSERT_BATCH: usize = 16;

/// Run `f` on every id in `ids` on the current rayon pool, with each worker
/// claiming the next `batch` ids **in input order** from a shared counter
/// (Issue #1238), the scheme hnswlib's `ParallelFor` and Lucene's
/// `HnswConcurrentMergeBuilder` use.
///
/// `ids.par_iter()` would instead hand each thread a contiguous range, so
/// each thread grows its own insertion front. When input order follows
/// position in vector space (e.g. doc ids assigned in ingest order), a
/// front's region stays linked to the rest of the graph only through the
/// long edges of its first nodes, which pruning removes as neighborhoods
/// fill in. The layer-0 graph then splits into large components at the
/// fronts' boundaries, which ones depending on thread interleaving: on the
/// `hnsw_coldstart_recall_test` corpus, self-recall@10 fell from 0.998
/// (serial) to a mean of 0.978 and a minimum of 0.899. Claiming in input
/// order keeps a single front, as in a serial build.
///
/// On a single-thread pool this runs `f` over `ids` serially, in order, so
/// such builds stay deterministic.
///
/// # Errors
///
/// Returns the first error `f` returns. Once a worker fails, the counter is
/// moved past the end so no worker claims another batch; batches already
/// claimed run to completion.
#[cfg(not(target_arch = "wasm32"))]
fn par_for_each_in_order<F>(ids: &[u32], batch: usize, f: F) -> Result<()>
where
    F: Fn(u32) -> Result<()> + Sync,
{
    let batch = batch.max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    (0..rayon::current_num_threads())
        .into_par_iter()
        .try_for_each(|_| {
            loop {
                let start = next.fetch_add(batch, std::sync::atomic::Ordering::Relaxed);
                if start >= ids.len() {
                    return Ok(());
                }
                let end = (start + batch).min(ids.len());
                for &id in &ids[start..end] {
                    if let Err(e) = f(id) {
                        next.store(ids.len(), std::sync::atomic::Ordering::Relaxed);
                        return Err(e);
                    }
                }
            }
        })
}

/// Minimum vector count for training a PQ codebook (Issue #880).
///
/// PQ k-means fits 256 centroids per sub-quantizer; training on fewer
/// vectors than centroids yields a degenerate codebook. Segments below this
/// threshold are written as Scalar8Bit instead — the LVS1 header is
/// self-describing, so readers dispatch on the stored kind and a later
/// (larger) merged segment picks PQ back up automatically.
const PQ_MIN_TRAIN_VECTORS: usize = 256;

/// Minimum vector count for training a PQ FastScan codebook (Issue #880).
///
/// FastScan trains K=16 centroids per sub-quantizer (4-bit codes), so its
/// degenerate-training floor is 16 — far below the PQ-256 threshold.
#[cfg(feature = "pq-fastscan")]
const PQ_FASTSCAN_MIN_TRAIN_VECTORS: usize = 16;

/// A graph that is built, and the documents of its nodes by doc id.
///
/// The documents tell the nodes apart once others are added between them.
#[derive(Debug)]
struct BuiltGraph {
    doc_ids: Vec<u64>,
    graph: BuildGraph,
}

/// What a build begins with ([`GraphBuilder::start`]).
struct BuildStart {
    /// All the nodes, on their layers. Those of the graph that the build adds
    /// to are linked, the others have no neighbors yet.
    graph: BuildGraph,
    /// The nodes to insert, in the order of it.
    new_nodes: Vec<u32>,
    /// Where a search of the finished graph begins.
    entry_point: Option<u32>,
    /// Where a search of the build begins.
    search_start: Option<u32>,
    /// The new entry point, if there is one instead of that of the graph the
    /// build adds to. It is inserted first, and is the start then.
    promoted: Option<u32>,
}

/// Builder for HNSW vector indexes (approximate search).
#[derive(Debug)]
pub struct HnswIndexWriter {
    index_config: HnswIndexConfig,
    writer_config: VectorIndexWriterConfig,
    storage: Option<Arc<dyn Storage>>,
    path: String,
    vectors: Vec<(u64, String, Vector)>,
    /// Map from doc_id to its index in `vectors`. Every method that changes
    /// `vectors` keeps it in step, so `add_vectors` and `delete_document`
    /// can trust it without a rebuild.
    doc_id_map: HashMap<u64, usize>,
    graph: Option<BuiltGraph>,
    is_finalized: bool,
    total_vectors_to_add: Option<usize>,
    next_vec_id: u64,
}

/// Builds the graph of a segment over its rows, wherever they are kept.
struct GraphBuilder<'a> {
    index_config: &'a HnswIndexConfig,
    /// The vector of each node.
    rows: &'a [Row<'a>],
    /// What [`Self::pick_neighbors`] fills free places by
    /// ([`Self::metric_to_fill_by`]).
    fill_metric: Option<DistanceMetric>,
}

#[derive(Debug, Clone, PartialEq)]
struct Candidate {
    node: u32,
    distance: f32,
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering for min-heap (nearest first) or max-heap depending on usage.
        // For keeping top-K nearest, we usually want max-heap to pop largest distance.
        // But let's define standard ordering: smaller distance = smaller.
        // Wait, for BinaryHeap in Rust, it's a max-heap.
        // If we want smallest distance at top, we need reverse.
        // If we want largest distance at top (to remove worst candidate), we use standard.
        self.distance.total_cmp(&other.distance)
    }
}

/// A node in `search_layer`'s to-visit frontier (min-heap by distance).
///
/// Hoisted out of `search_layer` (Issue #632) so it can be a field type of
/// [`SearchLayerArena`] below.
#[derive(Debug, Clone, PartialEq)]
struct VisitorCandidate {
    node: u32,
    distance: f32,
}
impl Eq for VisitorCandidate {}
impl Ord for VisitorCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap: smaller distance > larger distance
        other.distance.total_cmp(&self.distance)
    }
}
impl PartialOrd for VisitorCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// `search_layer`-only scratch state, reused across calls on the same
/// thread instead of allocating a fresh `HashSet` + two `BinaryHeap`s every
/// call (Issue #632: at M=16/ef_construction=200/10M nodes, `search_layer`
/// runs `O(top_level)` times per inserted node, so those three containers'
/// growth-from-empty allocations add up to hundreds of millions of
/// allocator calls under a parallel build).
///
/// Design notes:
/// - `visited` is a `BitVec` indexed by the node, as the visited bitmap of
///   the read-side `HnswSearcher` (`searcher.rs`) is.
/// - Deliberately NOT the generation-counter `Vec<u32>` this issue
///   originally proposed: that shape is retained per OS thread for the
///   life of the process (rayon's global pool threads never die), so at
///   10M nodes it would hold ~40 MB/thread (hundreds of MB across a
///   thread pool) forever, versus the `HashSet` it replaces which only
///   ever held the handful of actually-visited ids and was freed after
///   each call. A `BitVec` (1 bit/node) plus `touched` — the list of
///   indices set *this call*, used to undo exactly those bits — costs
///   ~1.25 MB/thread at 10M nodes and resets in time proportional to what
///   was actually visited, not the whole node count. It also has no
///   wraparound case to handle, unlike a generation counter.
/// - `reset` runs on entry, not on exit: if a previous call returned early
///   via `?`, the next call still starts from a clean, fully-undone state
///   without needing a cleanup-on-every-exit-path discipline.
/// - Invariant this design depends on: `search_layer` never reenters
///   itself on the same thread (no nested `rayon::join`/`par_iter` inside
///   it). Verified for the current body: `distance` is pure SIMD arithmetic
///   and `BuildGraph::copy_neighbors_into` only takes a `parking_lot` read
///   lock (never yields to a scheduler), so neither can trigger a reentrant
///   call. If `search_layer` ever gains internal
///   parallelism, revisit this — `RefCell::borrow_mut()` below would
///   panic on reentry.
struct SearchLayerArena {
    visited: BitVec,
    touched: Vec<u32>,
    to_visit: BinaryHeap<VisitorCandidate>,
    found: BinaryHeap<Candidate>,
    /// Scratch buffer for `BuildGraph::copy_neighbors_into` (Issue #1137),
    /// reused across calls instead of letting each call allocate its own
    /// `Vec<u32>`. Cleared and refilled by `copy_neighbors_into` itself on
    /// every use, so `reset` doesn't need to touch it.
    neighbor_buf: Vec<u32>,
}

impl SearchLayerArena {
    fn new() -> Self {
        Self {
            visited: BitVec::new(),
            touched: Vec::new(),
            to_visit: BinaryHeap::new(),
            found: BinaryHeap::new(),
            neighbor_buf: Vec::new(),
        }
    }

    /// Prepare the arena for a new `search_layer` call: grow `visited` if
    /// the vector set has grown since last use, undo exactly the bits this
    /// thread's *previous* call set (via `touched`), and clear the heaps.
    fn reset(&mut self, node_capacity: usize) {
        if self.visited.len() < node_capacity {
            let grow_by = node_capacity - self.visited.len();
            self.visited.grow(grow_by, false);
        }
        for node in self.touched.drain(..) {
            self.visited.set(node as usize, false);
        }
        self.to_visit.clear();
        self.found.clear();
    }

    fn is_visited(&self, node: u32) -> bool {
        self.visited.get(node as usize).unwrap_or(false)
    }

    fn mark_visited(&mut self, node: u32) {
        self.visited.set(node as usize, true);
        self.touched.push(node);
    }
}

thread_local! {
    static SEARCH_LAYER_ARENA: RefCell<SearchLayerArena> = RefCell::new(SearchLayerArena::new());
}

impl HnswIndexWriter {
    /// Reject a config the writer cannot build a graph or encode vectors
    /// with: an `m` below 2, or a product quantizer whose `subvector_count`
    /// does not fit the dimension (Issue #1491).
    ///
    /// Every constructor calls this. A field persisted before
    /// `HnswOption::validate` checked these thus fails when its writer is
    /// created, which `Engine::index_internal` does before the WAL append
    /// (Issue #1479), instead of at a later commit, whose failure would
    /// keep every later commit failing.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidOperation`] naming the parameter.
    fn check_config(index_config: &HnswIndexConfig) -> Result<()> {
        Self::check_m(index_config.m)?;
        if let Some(reason) = index_config
            .quantization_method
            .dimension_error(index_config.dimension)
        {
            return Err(LaurusError::InvalidOperation(format!("HNSW {reason}")));
        }
        Ok(())
    }

    /// Reject an `m` that no graph can be built with.
    fn check_m(m: usize) -> Result<()> {
        if m < 2 {
            return Err(LaurusError::InvalidOperation(
                "HNSW parameter m must be >= 2".to_string(),
            ));
        }
        Ok(())
    }

    /// Create a new HNSW index builder.
    ///
    /// # Errors
    ///
    /// Returns an error if `index_config.m` is below 2, or if its product
    /// quantizer's `subvector_count` does not fit the dimension.
    pub fn new(
        index_config: HnswIndexConfig,
        writer_config: VectorIndexWriterConfig,
        path: impl Into<String>,
    ) -> Result<Self> {
        Self::check_config(&index_config)?;

        Ok(Self {
            index_config,
            writer_config,
            storage: None,
            path: path.into(),
            vectors: Vec::new(),
            doc_id_map: HashMap::new(),
            graph: None,
            is_finalized: false,
            total_vectors_to_add: None,
            next_vec_id: 0,
        })
    }

    /// Create a new HNSW index builder with storage.
    ///
    /// If an existing index file is found on disk, its vectors are loaded
    /// into the writer so that the next commit preserves them. This
    /// prevents data loss across multiple commit cycles.
    ///
    /// # Errors
    ///
    /// Returns an error if `index_config.m` is below 2, if its product
    /// quantizer's `subvector_count` does not fit the dimension,
    /// or if loading the existing index file fails.
    pub fn with_storage(
        index_config: HnswIndexConfig,
        writer_config: VectorIndexWriterConfig,
        path: impl Into<String>,
        storage: Arc<dyn Storage>,
    ) -> Result<Self> {
        let path = path.into();
        let file_name = format!("{}.hnsw", path);
        if storage.try_file_exists(&file_name)? {
            return Self::load(index_config, writer_config, storage, &path);
        }

        Self::check_config(&index_config)?;

        Ok(Self {
            index_config,
            writer_config,
            storage: Some(storage),
            path,
            vectors: Vec::new(),
            doc_id_map: HashMap::new(),
            graph: None,
            is_finalized: false,
            total_vectors_to_add: None,
            next_vec_id: 0,
        })
    }

    /// Convert this writer into a doc-centric field writer adapter.
    pub fn into_field_writer(self, field_name: impl Into<String>) -> LegacyVectorFieldWriter<Self> {
        LegacyVectorFieldWriter::new(field_name, self)
    }

    /// Parse a v2 (ordinal-encoded, Issue #686) graph block. The caller has
    /// already consumed the leading `has_graph = 1` byte.
    ///
    /// # Arguments
    ///
    /// * `input` - Stream positioned after the `has_graph` byte.
    /// * `file_size` - Total file size, for allocation bounding (#806).
    /// * `vectors` - The record `(doc_id, field, vector)` triples in
    ///   on-disk (doc_id-ascending) order; the ordinal table is their
    ///   deduplicated id sequence.
    ///
    /// # Errors
    ///
    /// Returns an error on any count/ordinal inconsistency (corrupt segment).
    fn load_graph_block_v2(
        input: &mut dyn crate::storage::StorageInput,
        file_size: u64,
        vectors: &[(u64, String, Vector)],
    ) -> Result<BuiltGraph> {
        fn read_u32(input: &mut dyn crate::storage::StorageInput) -> Result<u32> {
            let mut buf = [0u8; 4];
            input.read_exact(&mut buf)?;
            Ok(u32::from_le_bytes(buf))
        }

        let mut doc_ids: Vec<u64> = Vec::with_capacity(vectors.len());
        for (doc_id, _, _) in vectors {
            match doc_ids.last() {
                Some(&last) if *doc_id == last => {}
                Some(&last) if *doc_id < last => {
                    return Err(LaurusError::index(format!(
                        "HNSW segment corrupt: record doc ids not sorted \
                         ({doc_id} follows {last})"
                    )));
                }
                _ => doc_ids.push(*doc_id),
            }
        }
        let check_node = |ord: u32| -> Result<u32> {
            if (ord as usize) < doc_ids.len() {
                return Ok(ord);
            }
            Err(LaurusError::index(format!(
                "HNSW v2 graph corrupt: ordinal {ord} out of range \
                 (node count {})",
                doc_ids.len()
            )))
        };

        let entry_point = match read_u32(input)? {
            u32::MAX => None,
            ord => Some(check_node(ord)?),
        };
        // The max level, which follows from the layers of the nodes.
        read_u32(input)?;
        let node_count = read_u32(input)? as usize;
        if node_count != doc_ids.len() {
            return Err(LaurusError::index(format!(
                "HNSW v2 graph corrupt: node_count {node_count} does not match \
                 the segment's {} unique record doc ids",
                doc_ids.len()
            )));
        }

        // Allocation bounding (#806); v2 strides are 4 bytes per node
        // minimum (layer_count) and 4 bytes per neighbour ordinal.
        let graph_remaining =
            file_size.saturating_sub(input.stream_position().map_err(LaurusError::Io)?);
        checked_capacity(node_count, 4, graph_remaining, "hnsw node_count")?;

        let mut graph = BuildGraph::new(std::iter::empty())?;
        for _ in 0..node_count {
            let layer_count = read_u32(input)? as usize;
            checked_capacity(layer_count, 4, graph_remaining, "hnsw layer_count")?;
            let mut layers = Vec::with_capacity(layer_count);
            for _ in 0..layer_count {
                let neighbor_count = read_u32(input)? as usize;
                checked_capacity(neighbor_count, 4, graph_remaining, "hnsw neighbor_count")?;
                let mut neighbors = Vec::with_capacity(neighbor_count);
                for _ in 0..neighbor_count {
                    neighbors.push(check_node(read_u32(input)?)?);
                }
                layers.push(neighbors);
            }
            graph.push_node(layers)?;
        }
        graph.entry_point = entry_point;
        Ok(BuiltGraph { doc_ids, graph })
    }

    /// Load an existing HNSW index from storage.
    ///
    /// # Errors
    ///
    /// Returns an error if the index file cannot be read or is malformed,
    /// or if `index_config.m` is below 2 or its product quantizer's
    /// `subvector_count` does not fit the dimension.
    pub fn load(
        index_config: HnswIndexConfig,
        writer_config: VectorIndexWriterConfig,
        storage: Arc<dyn Storage>,
        path: &str,
    ) -> Result<Self> {
        use std::io::{Read, Seek};

        // Open the index file
        let file_name = format!("{}.hnsw", path);
        let mut input = storage.open_input(&file_name)?;

        // Ground truth for bounding allocations sized from unverified header
        // counts below (Issue #806). Unlike the reader, this writer load path
        // runs no checksum footer verification, so every count — including
        // those of footer-carrying segments — reaches its allocation unverified.
        let file_size = input.size()?;

        // Read metadata (vector count stored as u64)
        let mut num_vectors_buf = [0u8; 8];
        input.read_exact(&mut num_vectors_buf)?;
        // Narrowed losslessly; bounded against the file where it sizes
        // something (Issue #1220).
        let num_vectors = checked_usize(u64::from_le_bytes(num_vectors_buf), "hnsw num_vectors")?;

        let mut dimension_buf = [0u8; 4];
        input.read_exact(&mut dimension_buf)?;
        let dimension = u32::from_le_bytes(dimension_buf) as usize;

        let mut m_buf = [0u8; 4];
        input.read_exact(&mut m_buf)?;
        let _m = u32::from_le_bytes(m_buf) as usize;

        let mut ef_construction_buf = [0u8; 4];
        input.read_exact(&mut ef_construction_buf)?;
        let _ef_construction = u32::from_le_bytes(ef_construction_buf) as usize;

        if dimension != index_config.dimension {
            return Err(LaurusError::InvalidOperation(format!(
                "Dimension mismatch: expected {}, found {}",
                index_config.dimension, dimension
            )));
        }

        // Read the Issue #481 Stage 1 / Stage 3 vector segment header
        // (LVS1). Pre-Stage-1 segments are rejected with
        // IncompatibleFormat by the reader. Both Scalar8Bit and
        // ProductQuantization (Stage 3, #481) variants are reconstituted
        // back to f32 for the writer's in-memory state — the on-disk
        // form is rebuilt from scratch in `write()` once add_vector /
        // delete_document calls have replayed.
        // Issue #921: pass the bytes physically left in the file so the
        // header's PQ codebook allocation is bounded before it reserves.
        let header_available =
            file_size.saturating_sub(input.stream_position().map_err(LaurusError::Io)?);
        let header = VectorSegmentHeader::read_from(&mut input, header_available)?;

        // Read quantized vectors and dequantize back to f32 for the
        // in-memory writer state. The dequantized values are a lossy
        // approximation of the originals; if a Stage 2 sidecar is
        // present we'll overwrite them below with the lossless f32
        // payload.
        // Bytes left for the per-vector records section (Issue #806). Each
        // record is at least doc_id (8) + field_name_len (4) + the per-kind
        // fixed payload, so `record_stride` also bounds the per-record payload
        // read decoded below.
        let records_remaining =
            file_size.saturating_sub(input.stream_position().map_err(LaurusError::Io)?);
        let min_payload = match &header.quant {
            QuantHeader::Scalar8Bit(_) => quantized_record_payload_size(dimension) as u64,
            QuantHeader::ProductQuantization { params, .. } => params.m as u64,
            #[cfg(feature = "pq-fastscan")]
            QuantHeader::ProductQuantizationFastScan { .. } => 1,
            QuantHeader::Float16 => {
                crate::vector::index::f16_storage::f16_row_size(dimension) as u64
            }
        };
        let record_stride = record_prefix_size(header.version) + min_payload;
        checked_capacity(
            num_vectors,
            record_stride,
            records_remaining,
            "hnsw num_vectors",
        )?;
        let mut vectors = Vec::with_capacity(num_vectors);
        for _ in 0..num_vectors {
            let mut doc_id_buf = [0u8; 8];
            input.read_exact(&mut doc_id_buf)?;
            let doc_id = u64::from_le_bytes(doc_id_buf);

            // Field reference: dictionary id (v3+) or inline name.
            let field_name =
                header.read_record_field(&mut input, records_remaining, "hnsw field_name_len")?;

            // Decode the per-vector payload according to the segment's
            // quantization kind.
            let values = match &header.quant {
                QuantHeader::Scalar8Bit(params) => {
                    read_dequantized_vector(&mut input, dimension, params)?
                }
                QuantHeader::ProductQuantization { params, codebook } => {
                    crate::vector::index::pq_io::read_dequantized_pq_vector(
                        &mut input, *params, codebook,
                    )?
                }
                #[cfg(feature = "pq-fastscan")]
                QuantHeader::ProductQuantizationFastScan { params, codebook } => {
                    crate::vector::index::pq_fastscan_io::read_dequantized_pq_fastscan_vector(
                        &mut input, *params, codebook,
                    )?
                }
                QuantHeader::Float16 => {
                    crate::vector::index::f16_storage::read_f16_row(&mut input, dimension)?
                }
            };

            vectors.push((doc_id, field_name, Vector::new(values)));
        }

        // Stage 2 (Issue #481): if the LRS1 sidecar exists alongside
        // the main `.hnsw` file, prefer its lossless f32 payload over
        // the dequantized int8 values. This keeps the in-memory writer
        // state byte-exact across load -> add -> write cycles, so a
        // re-emitted sidecar does not slowly bleed precision through
        // repeated dequant -> requantize round-trips.
        let sidecar_name = format!("{}.f32", file_name);
        if storage.try_file_exists(&sidecar_name)? {
            let mut sidecar_in = storage.open_input(&sidecar_name)?;
            let sidecar_size = sidecar_in.size()?;
            let (header, payload) = read_sidecar(&mut sidecar_in, sidecar_size)?;
            if header.dim as usize != dimension {
                return Err(LaurusError::InvalidOperation(format!(
                    "rerank sidecar dim mismatch: LVS1 segment uses {dimension}, sidecar uses {}",
                    header.dim
                )));
            }
            if header.vector_count as usize != vectors.len() {
                return Err(LaurusError::InvalidOperation(format!(
                    "rerank sidecar vector_count mismatch: LVS1 segment has {} vectors, \
                     sidecar has {}",
                    vectors.len(),
                    header.vector_count
                )));
            }
            match header.storage_kind {
                RerankStorageKind::F32 => {
                    let bytes_per_vec = dimension * 4;
                    for (i, (_, _, vec)) in vectors.iter_mut().enumerate() {
                        let start = i * bytes_per_vec;
                        let mut data = Vec::with_capacity(dimension);
                        for j in 0..dimension {
                            let lo = start + j * 4;
                            data.push(f32::from_le_bytes([
                                payload[lo],
                                payload[lo + 1],
                                payload[lo + 2],
                                payload[lo + 3],
                            ]));
                        }
                        *vec = Vector::new(data);
                    }
                }
            }
        }

        // Rebuild doc_id_map
        let mut doc_id_map = HashMap::new();
        for (i, (doc_id, _, _)) in vectors.iter().enumerate() {
            doc_id_map.insert(*doc_id, i);
        }

        // Calculate next_vec_id from loaded vectors
        let max_id = vectors.iter().map(|(id, _, _)| *id).max().unwrap_or(0);
        let next_vec_id = if num_vectors > 0 { max_id + 1 } else { 0 };

        Self::check_config(&index_config)?;

        // Read graph data if present. The writer keeps a doc_id-keyed
        // in-memory graph, so a v2 (ordinal-encoded, Issue #686) block is
        // translated back to doc ids via the record order; a v1 block is
        // read verbatim.
        let mut has_graph_buf = [0u8; 1];
        let graph = if input.read_exact(&mut has_graph_buf).is_ok() {
            if has_graph_buf[0] == 1 {
                // The graph of a version 1 segment has doc ids for its nodes.
                // It is not read: the next build makes a new one.
                if header.version >= VERSION_ORDINAL_GRAPH {
                    Some(Self::load_graph_block_v2(&mut input, file_size, &vectors)?)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        // If we loaded a graph, we are not "finalized" in the sense that we can't append.
        // We want to support append, so we should allow modifications if loaded.
        // Previously, is_finalized=true prevented modifications.
        // For append support, we set is_finalized=false.

        Ok(Self {
            index_config,
            writer_config,
            storage: Some(storage),
            path: path.to_string(),
            vectors,
            is_finalized: false, // Changed to false to allow appending
            total_vectors_to_add: Some(num_vectors),
            next_vec_id,
            doc_id_map,
            graph,
        })
    }

    /// Set HNSW-specific parameters.
    pub fn with_hnsw_params(mut self, m: usize, ef_construction: usize) -> Self {
        self.index_config.m = m;
        self.index_config.ef_construction = ef_construction;
        self
    }

    /// Set the expected total number of vectors (for progress tracking).
    pub fn set_expected_vector_count(&mut self, count: usize) {
        self.total_vectors_to_add = Some(count);
    }

    /// Validate vectors before adding them.
    fn validate_vectors(&self, vectors: &[(u64, String, Vector)]) -> Result<()> {
        vectors.iter().try_for_each(|(doc_id, _, vector)| {
            check_vector(*doc_id, &vector.data, self.index_config.dimension)
        })
    }

    /// Normalize vectors if configured to do so.
    /// Normalize vectors if configured to do so.
    #[allow(unused_variables)]
    fn normalize_vectors_internal(
        index_config: &HnswIndexConfig,
        writer_config: &VectorIndexWriterConfig,
        vectors: &mut Vec<(u64, String, Vector)>,
    ) {
        if !index_config.normalize_vectors {
            return;
        }

        #[cfg(not(target_arch = "wasm32"))]
        if writer_config.parallel_build && vectors.len() > 100 {
            vectors.par_iter_mut().for_each(|(_, _, vector)| {
                vector.normalize();
            });
            return;
        }

        for (_, _, vector) in vectors {
            vector.normalize();
        }
    }

    /// Initialize lookups for fast vector access
    fn rebuild_doc_id_map(&mut self) {
        self.doc_id_map.clear();
        for (idx, (doc_id, _, _)) in self.vectors.iter().enumerate() {
            self.doc_id_map.insert(*doc_id, idx);
        }
    }

    /// Build the HNSW graph structure.
    fn build_hnsw_graph(&mut self) -> Result<()> {
        if self.vectors.is_empty() {
            return Ok(());
        }

        // `with_hnsw_params` takes any `m`.
        Self::check_m(self.index_config.m)?;

        let existing = self.graph.take();
        let rows = unique_rows(rows_of(&self.vectors));
        let graph = GraphBuilder::new(&self.index_config, &rows).build(existing)?;
        let doc_ids = rows.iter().map(|row| row.doc_id).collect();
        self.graph = Some(BuiltGraph { doc_ids, graph });
        Ok(())
    }
}

impl<'a> GraphBuilder<'a> {
    /// A builder of the graph over `rows`.
    ///
    /// # Arguments
    ///
    /// * `index_config` - The config of the field.
    /// * `rows` - The vectors of the segment by doc id, one per document
    ///   ([`unique_rows`]). The node of a document is the index of its row.
    fn new(index_config: &'a HnswIndexConfig, rows: &'a [Row<'a>]) -> Self {
        Self {
            index_config,
            rows,
            fill_metric: Self::metric_to_fill_by(index_config.distance_metric, rows),
        }
    }

    /// The factor `mL` of the HNSW paper (Malkov and Yashunin, 2016), by which
    /// [`Self::select_layer`] stretches the layers.
    fn level_mult(&self) -> f64 {
        1.0 / (self.index_config.m as f64).ln()
    }

    /// Calculate the layer for a new vector.
    ///
    /// # Arguments
    ///
    /// * `rng` - A caller-supplied RNG. Callers seed one independently per
    ///   node via [`level_rng_seed_for`] so level assignment parallelizes
    ///   across nodes (Issue #637) while staying deterministic for a given
    ///   doc_id (Issue #841).
    ///
    /// # Returns
    ///
    /// The layer index, `floor(-ln(u) * mL)` for a uniform `u`, as in the
    /// paper, and at most [`MAX_LAYER`]. A node is on layer `l` or above with
    /// a probability of `exp(-l / mL)`, so each layer has `1 / m` of the nodes
    /// of the one below it (Issue #2102).
    fn select_layer(&self, rng: &mut impl RngExt) -> usize {
        let u: f64 = rng.random_range(0.0..1.0);
        // For a `u` of 0 the product is infinite, and the cast saturates.
        ((-u.ln() * self.level_mult()) as usize).min(MAX_LAYER)
    }

    /// How many layers each node is on, by [`Self::select_layer`], in parallel
    /// when not targeting wasm32 (Issue #637). `rayon` has no thread pool on
    /// `wasm32-unknown-unknown`, so that target falls back to a plain
    /// sequential loop; both paths use the same per-doc-id-seeded scheme
    /// (`level_rng_seed_for`), so the result is identical either way, just
    /// computed with or without threads.
    fn layer_counts(&self) -> Vec<u32> {
        let layer_count = |row: &Row<'_>| {
            let seed = level_rng_seed_for(row.doc_id);
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            self.select_layer(&mut rng) as u32 + 1
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.rows.par_iter().map(layer_count).collect()
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.rows.iter().map(layer_count).collect()
        }
    }

    /// The node of each of `doc_ids`, the documents of an existing graph.
    ///
    /// # Errors
    ///
    /// Returns an error if a document has no row.
    fn nodes_of(&self, doc_ids: &[u64]) -> Result<Vec<u32>> {
        // Both are in the order of the doc ids.
        let mut rows = (0..).zip(self.rows);
        let node_of = |&doc_id: &u64| {
            rows.find(|(_, row)| row.doc_id >= doc_id)
                .filter(|(_, row)| row.doc_id == doc_id)
                .map(|(node, _)| node)
                .ok_or_else(|| {
                    LaurusError::internal(format!(
                        "Doc ID {doc_id} of the HNSW graph has no vector"
                    ))
                })
        };
        doc_ids.iter().map(node_of).collect()
    }

    /// The graph that a build begins with, and the nodes it has to insert.
    ///
    /// # Arguments
    ///
    /// * `existing` - The graph to add the others to, if there is one. Its
    ///   nodes get new numbers, as rows can come between them.
    ///
    /// # Errors
    ///
    /// Returns an error if a document of `existing` has no row, or there are
    /// too many rows for a segment.
    fn start(&self, existing: Option<BuiltGraph>) -> Result<BuildStart> {
        // The file has `u32::MAX` for no node.
        let node_count = u32::try_from(self.rows.len()).unwrap_or(u32::MAX);
        if node_count == u32::MAX {
            return Err(LaurusError::InvalidOperation(format!(
                "HNSW segment has {} unique doc ids — the v2 ordinal graph \
                 format supports at most u32::MAX - 1 nodes per segment",
                self.rows.len()
            )));
        }

        let mut layer_counts = self.layer_counts();
        let mut is_new = BitVec::from_elem(self.rows.len(), true);
        let existing = match existing {
            Some(BuiltGraph { doc_ids, graph }) => Some((graph, self.nodes_of(&doc_ids)?)),
            None => None,
        };
        if let Some((old, nodes)) = &existing {
            for (old_node, &node) in (0..).zip(nodes) {
                layer_counts[node as usize] = old.layer_count(old_node) as u32;
                is_new.set(node as usize, false);
            }
        }
        let new_nodes = insertion_order(
            (0..node_count).filter(|&node| is_new[node as usize]),
            |node| layer_counts[node as usize] > 1,
            |node| self.rows[node as usize].doc_id,
        );
        let graph = BuildGraph::new(layer_counts.iter().map(|&count| count as usize))?;
        let top_node = || (0..node_count).find(|&node| graph.layer_count(node) > graph.max_layer());

        let Some((old, nodes)) = existing else {
            // The seed is a node of the highest layer already.
            let seed = top_node();
            return Ok(BuildStart {
                graph,
                new_nodes,
                entry_point: seed,
                search_start: seed,
                promoted: None,
            });
        };
        let mut neighbors = Vec::new();
        for (old_node, &node) in (0..).zip(&nodes) {
            for layer in 0..old.layer_count(old_node) {
                old.copy_neighbors_into(old_node, layer, &mut neighbors);
                for neighbor in &mut neighbors {
                    *neighbor = nodes[*neighbor as usize];
                }
                graph.set_neighbors(node, layer, &neighbors);
            }
            // The nodes of a finished graph are fully linked and searchable.
            graph.mark_linked(node);
        }
        // If new nodes reach a higher layer than the existing graph, the entry
        // point is promoted to one of them, which is inserted first and used
        // as the build search start (Issue #872) — otherwise searches would
        // start from the low-level old one and couldn't route through the
        // upper layers, funneling every insert through the small base. Its own
        // search starts from the old one, so that it connects to the existing
        // component.
        let old_entry_point = old.entry_point.map(|node| nodes[node as usize]);
        let promoted = (graph.max_layer() > old.max_layer())
            .then(top_node)
            .flatten();
        Ok(BuildStart {
            graph,
            new_nodes,
            entry_point: promoted.or(old_entry_point),
            search_start: old_entry_point.or(promoted),
            promoted,
        })
    }

    /// Build the graph.
    ///
    /// # Arguments
    ///
    /// * `existing` - The graph over a part of the rows, if there is one, to
    ///   insert the others into.
    ///
    /// # Errors
    ///
    /// Returns an error if a row does not have the dimension of the field, a
    /// document of `existing` has no row, or there are too many rows for a
    /// segment.
    fn build(&self, existing: Option<BuiltGraph>) -> Result<BuildGraph> {
        // TODO: replace with tracing::info! when a logging crate is added
        // "Building HNSW graph with {count} vectors (parallel), M={m}, efConstruction={ef}"

        let metric = self.index_config.distance_metric;
        let m = self.index_config.m;
        let m_max = m;
        let m_max_0 = m * 2;
        let ef_construction = self.index_config.ef_construction;

        // Rebuild from scratch instead of appending when the loaded base is
        // too small to serve as a routing hierarchy for the new nodes (Issue
        // #872). A base below `ef_construction` has a near-flat hierarchy (max
        // level ~0-1), so appending many higher-level nodes onto it can only
        // route through that low-level core and fragments the graph. Since
        // `self.rows` already holds the existing + new vectors and such a
        // base is by definition small, discarding it and doing a full build is
        // both correct and cheap — and yields fresh-build quality. A larger
        // base keeps the incremental path, as a rebuild would be wasteful. One
        // that is little larger has few nodes on its upper layers, too, and
        // the new nodes of those layers build them up, as `insertion_order`
        // puts them first (Issue #2102).
        let existing = existing.filter(|built| built.graph.node_count() >= ef_construction);
        let BuildStart {
            mut graph,
            new_nodes,
            entry_point,
            search_start,
            promoted,
        } = self.start(existing)?;
        let max_layer = graph.max_layer();

        // Concurrent insertion (Issues #868 / #621).
        //
        // Every new node is pre-populated into the graph with an empty
        // neighbor list but marked *unlinked*; a node becomes visible to
        // build-time search only after `mark_linked` is called at the end of
        // its own insertion (once its forward edges are set at all levels).
        // This is the fix for #868: without it, a concurrent `search_layer`
        // could select a not-yet-inserted node (empty list, a dead end) as a
        // neighbor, connect far away, get its back-edge pruned, and leave the
        // node unreachable from the entry point — silent recall loss that at
        // scale disconnected ~96% of the index. The visibility gate makes each
        // concurrent insert see only fully-linked nodes, matching serial HNSW
        // quality; a serial bootstrap warms a connected core so the first
        // parallel inserts do not all pile onto the lone seed; workers claim
        // the remaining nodes in the order of `insertion_order`
        // (`par_for_each_in_order`, Issue #1238), so the build grows from a
        // single front as a serial build does; and a connectivity-repair pass
        // (below) is the hard backstop that guarantees full reachability
        // regardless of interleaving.

        // The initial search-start node must be visible before any worker runs
        // so traversals that reach it are not filtered out. For an incremental
        // build it is the (already-linked) old entry point; for a full build
        // it is the seed, which has no edges yet but is a valid, linked start.
        if let Some(start) = search_start {
            graph.mark_linked(start);
        }

        let insert_one = |node: u32, start_node: u32| -> Result<()> {
            // Skip insertion of the search start node itself (the seed / entry
            // point — other nodes link TO it via bidirectional edges).
            if start_node == node {
                return Ok(());
            }
            let vector = self.rows[node as usize].values;
            let Some(level) = graph.layer_count(node).checked_sub(1) else {
                return Ok(());
            };
            let mut curr_obj = start_node;
            let mut dist = self.distance(metric, vector, curr_obj)?;

            // Scratch buffer for `copy_neighbors_into` (Issue #1137), reused
            // across every iteration of the descent loop below instead of
            // allocating a fresh `Vec<u32>` per level. A plain local
            // suffices here (no thread-local needed, unlike `search_layer`'s
            // `SearchLayerArena`): Phase A never calls `search_layer`, so
            // this buffer's lifetime never needs to span or nest with that
            // arena's own borrow.
            let mut neighbor_buf: Vec<u32> = Vec::new();

            // Phase A: Greedy descent from top layer down to level + 1
            for lc in (level + 1..=max_layer).rev() {
                let mut changed = true;
                while changed {
                    changed = false;
                    graph.copy_neighbors_into(curr_obj, lc, &mut neighbor_buf);
                    for &neighbor_id in &neighbor_buf {
                        // Skip nodes still being inserted (Issue #868).
                        if !graph.is_linked(neighbor_id) {
                            continue;
                        }
                        let d = self.distance(metric, vector, neighbor_id)?;
                        if d < dist {
                            dist = d;
                            curr_obj = neighbor_id;
                            changed = true;
                        }
                    }
                }
            }

            // Phase B: Search & connect from the node's highest layer down to 0
            for lc in (0..=level).rev() {
                let candidates =
                    self.search_layer(metric, &graph, curr_obj, vector, ef_construction, lc)?;

                if let Some(min_cand) = candidates
                    .iter()
                    .min_by(|a, b| a.distance.total_cmp(&b.distance))
                {
                    curr_obj = min_cand.node;
                }

                let neighbors = self.pick_neighbors(&candidates, m, |metric| {
                    self.search_layer(metric, &graph, curr_obj, vector, ef_construction, lc)
                })?;

                graph.set_neighbors(node, lc, &neighbors);

                for neighbor_id in neighbors {
                    let current_m_max = if lc == 0 { m_max_0 } else { m_max };
                    graph.add_neighbor(neighbor_id, lc, node, current_m_max, |neighbors| {
                        self.prune_neighbors(neighbor_id, neighbors, current_m_max)
                    })?;
                }
            }

            // Publish this node as fully linked — MUST be the last step, after
            // every `set_neighbors`, so a concurrent reader observing the flag
            // (Acquire) sees all forward edges (Issue #868).
            graph.mark_linked(node);
            Ok(())
        };

        // Serial bootstrap: insert the first `bootstrap_count` new nodes
        // sequentially to warm a connected core before going parallel, so the
        // first parallel inserts fill a full search frontier from mature nodes
        // instead of all piling onto a cold seed and pruning each other off
        // (Issue #868 / #621). The size adapts to the ALREADY-linked core so
        // it covers every case the build type alone would misjudge: a fresh
        // full build has only the lone seed linked and needs a full ef-sized
        // warm-up; an incremental append onto a large base needs none; and an
        // incremental append onto a *small* base (e.g. seed-then-bulk-load)
        // still needs a warm-up despite being "incremental". `existing_linked`
        // is the count of already-linked nodes (loaded core, or ~0 for a fresh
        // build); bootstrap fills the gap up to `ef_construction`.
        //
        // NB: warming the core does not fully fix seed-then-bulk-load — that
        // pattern also suffers from a low-level entry point, handled (as a
        // quality follow-up) in Issue #872; the connectivity repair below is
        // the correctness backstop for it regardless.
        //
        // The `effective_start` is the node every insert searches from. When
        // the append promoted the entry point to a new top-level node (#872),
        // that node is inserted FIRST (searching from the low-level `old_ep`,
        // so it joins the existing component) and then becomes the start —
        // matching the full-build regime where searches descend from the
        // max-level node. Otherwise it stays the loaded/seed entry point.
        if let Some(start) = search_start {
            let effective_start = match promoted {
                Some(node) => {
                    insert_one(node, start)?;
                    node
                }
                None => start,
            };

            const BOOTSTRAP_FLOOR: usize = 32;
            let new_count = new_nodes.len();
            let existing_linked = graph.node_count() - new_count;
            let bootstrap_count = ef_construction
                .max(BOOTSTRAP_FLOOR)
                .saturating_sub(existing_linked)
                .min(new_count);
            let (bootstrap, rest) = new_nodes.split_at(bootstrap_count);
            for &node in bootstrap {
                insert_one(node, effective_start)?;
            }

            // Claim the rest in their order (Issue #1238): a contiguous range
            // per thread splits the layer-0 graph at the ranges' boundaries.
            #[cfg(not(target_arch = "wasm32"))]
            par_for_each_in_order(rest, PARALLEL_INSERT_BATCH, |node| {
                insert_one(node, effective_start)
            })?;
            #[cfg(target_arch = "wasm32")]
            for &node in rest {
                insert_one(node, effective_start)?;
            }
        }
        drop(new_nodes);

        // Connectivity repair (Issue #868). The concurrent build produces a
        // near-serial-quality graph, but interleaving can still leave a few
        // nodes with no in-edge and thus unreachable from the entry point.
        // Guarantee full layer-0 reachability by reconnecting any residual
        // stragglers to their nearest reachable node. For a healthy build this
        // touches ~0 nodes.
        if let Some(entry) = entry_point {
            self.repair_layer0_connectivity(entry, &mut graph)?;
        }
        graph.entry_point = entry_point;
        Ok(graph)
    }

    /// The metric to fill the places of a node by that the index metric
    /// leaves free (Issue #2088), or `None` to leave them free.
    ///
    /// By the inner product, a long vector is near to every other one. Once
    /// it is a neighbor of a node, nearly every other candidate is nearer to
    /// it than to the node, and [`Self::select_neighbors`] drops them all:
    /// for vectors of very different lengths, most nodes end up with one or
    /// two neighbors, and a search cannot get through the graph. The
    /// Euclidean distance picks more, but alone it loses the links to the
    /// long vectors, which are the best answers to most queries.
    ///
    /// Among equally long vectors both metrics give the same order, so a
    /// second search would find what the first one did.
    fn metric_to_fill_by(metric: DistanceMetric, rows: &[Row<'_>]) -> Option<DistanceMetric> {
        if metric != DistanceMetric::DotProduct {
            return None;
        }
        let (mut shortest, mut longest) = (f32::INFINITY, 0.0_f32);
        for row in rows {
            let length = l2_norm(row.values);
            shortest = shortest.min(length);
            longest = longest.max(length);
        }
        (longest > shortest * (1.0 + EQUAL_LENGTH_TOLERANCE)).then_some(DistanceMetric::Euclidean)
    }

    /// The distance by `metric` between a vector and that of a node.
    #[inline]
    fn distance(&self, metric: DistanceMetric, query: &[f32], node: u32) -> Result<f32> {
        metric.distance(query, self.rows[node as usize].values)
    }

    /// Search for the nearest neighbors by `metric` in a specific layer.
    ///
    /// Uses the thread-local [`SearchLayerArena`] (Issue #632) instead of
    /// allocating a fresh visited-set and two heaps on every call.
    fn search_layer(
        &self,
        metric: DistanceMetric,
        graph: &BuildGraph,
        entry_point: u32,
        query: &[f32],
        ef: usize,
        level: usize,
    ) -> Result<Vec<Candidate>> {
        SEARCH_LAYER_ARENA.with(|cell| {
            let mut arena = cell.borrow_mut();
            arena.reset(self.rows.len());

            // We use min-heap for "results" to keep track of nearest found?
            // No, HNSW "v" list (candidates to visit) is min-heap (nearest first).
            // "C" list (found candidates) is max-heap (furthest first) to keep ef smallest.

            let dist = self.distance(metric, query, entry_point)?;

            arena.to_visit.push(VisitorCandidate {
                node: entry_point,
                distance: dist,
            });
            arena.found.push(Candidate {
                node: entry_point,
                distance: dist,
            });
            arena.mark_visited(entry_point);

            while let Some(curr) = arena.to_visit.pop() {
                // If closest candidate to visit is further than the furthest found candidate, and we found enough, stop
                if let Some(furthest_found) = arena.found.peek()
                    && curr.distance > furthest_found.distance
                    && arena.found.len() >= ef
                {
                    break;
                }

                graph.copy_neighbors_into(curr.node, level, &mut arena.neighbor_buf);
                // Indexed rather than `for x in &arena.neighbor_buf`: `arena`
                // is a `RefMut`, so every field access goes through
                // `DerefMut` and Rust's field-disjoint-borrow splitting does
                // not apply — an iterator borrowing `neighbor_buf` would
                // conflict with `arena.mark_visited`/`arena.found.push`
                // below, which need a mutable borrow of the whole struct.
                // Indexing only borrows for the instant of reading a `Copy`
                // `u64`, which ends immediately (NLL), so it coexists fine.
                for i in 0..arena.neighbor_buf.len() {
                    let neighbor_id = arena.neighbor_buf[i];
                    // Skip nodes still being inserted (Issue #868). They are
                    // not marked as visited, so that a node hidden now can
                    // still be discovered later in the same search if it
                    // becomes linked.
                    if arena.is_visited(neighbor_id) || !graph.is_linked(neighbor_id) {
                        continue;
                    }
                    arena.mark_visited(neighbor_id);

                    let neighbor_dist = self.distance(metric, query, neighbor_id)?;
                    let furthest_dist = arena.found.peek().map(|c| c.distance).unwrap_or(f32::MAX);

                    if neighbor_dist < furthest_dist || arena.found.len() < ef {
                        arena.found.push(Candidate {
                            node: neighbor_id,
                            distance: neighbor_dist,
                        });
                        arena.to_visit.push(VisitorCandidate {
                            node: neighbor_id,
                            distance: neighbor_dist,
                        });

                        if arena.found.len() > ef {
                            arena.found.pop();
                        }
                    }
                }
            }

            Ok(arena.found.iter().cloned().collect())
        })
    }

    /// Select up to `cap` neighbors out of `candidates`, using Malkov &
    /// Yashunin's Algorithm 4 (the simplified form hnswlib's
    /// `getNeighborsByHeuristic2` uses: no candidate extension, no kept
    /// pruned connections) instead of plain nearest-first truncation (Issue
    /// #1241).
    ///
    /// Nearest-first selection lets every edge in a filled neighborhood point
    /// to nearby nodes only, so once a region of the graph saturates, no long
    /// edge survives to connect it onward — graph quality then depends
    /// strongly on insertion order (e.g. cluster-ordered inserts: self-recall
    /// @10 as low as 0.92, vs 0.996 with this heuristic). A diverse
    /// candidate — one not "occluded" by an already-picked, closer neighbor —
    /// is kept even if farther from the reference point than a nearer,
    /// occluded one, because it reaches nodes the nearer ones already cover.
    ///
    /// `candidates[i].distance` MUST already be the distance by `metric` to
    /// the same reference point (the callers compute it that way: from the query
    /// vector during insertion, or from the node's own vector during back-edge
    /// pruning) — the reference point's own vector is otherwise
    /// unneeded, since diversity only compares candidates against each other
    /// and against their own precomputed distance.
    ///
    /// Ties in distance are broken by node, that is by doc id, so the result is deterministic
    /// regardless of the candidates' input order (a plain nearest-first sort
    /// left exact ties to resolve arbitrarily, which was harmless when only
    /// the sort order mattered — under this heuristic, selection order
    /// decides which edges exist).
    ///
    /// May return fewer than `cap` nodes: that is the point. When `candidates`
    /// holds `cap` or fewer, every one of them is kept unfiltered (hnswlib's
    /// early return) — during the serial bootstrap the graph is smaller than
    /// `m`, and applying diversity there would starve the core the rest of
    /// the build routes through.
    fn select_neighbors(
        &self,
        metric: DistanceMetric,
        candidates: &[Candidate],
        cap: usize,
    ) -> Result<Vec<u32>> {
        let mut ordered: Vec<&Candidate> = candidates.iter().collect();
        ordered
            .sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance).then(a.node.cmp(&b.node)));

        if ordered.len() <= cap {
            return Ok(ordered.into_iter().map(|c| c.node).collect());
        }

        let mut kept: Vec<u32> = Vec::with_capacity(cap);
        for cand in ordered {
            if kept.len() >= cap {
                break;
            }
            let cand_vec = self.rows[cand.node as usize].values;
            let mut diverse = true;
            for &sel in &kept {
                // Strict `<`: an exact tie between "distance to base" and
                // "distance to an already-kept neighbor" keeps the
                // candidate, matching hnswlib.
                if self.distance(metric, cand_vec, sel)? < cand.distance {
                    diverse = false;
                    break;
                }
            }
            if diverse {
                kept.push(cand.node);
            }
        }
        Ok(kept)
    }

    /// Pick up to `cap` neighbors of a node: out of `candidates` by the index
    /// metric and, where that leaves places free, by the fill metric
    /// (Issue #2088, see [`Self::metric_to_fill_by`]).
    ///
    /// # Arguments
    ///
    /// * `candidates` - Candidates with their distances to the node by the
    ///   index metric.
    /// * `cap` - The most neighbors to return.
    /// * `candidates_by` - Returns candidates with their distances to the
    ///   node by the given metric. Only called when there are places to fill.
    ///
    /// # Returns
    ///
    /// The neighbors: those by the index metric first, then those by the fill
    /// metric, none twice.
    ///
    /// # Errors
    ///
    /// Returns the error of `candidates_by`, or that of a distance.
    fn pick_neighbors(
        &self,
        candidates: &[Candidate],
        cap: usize,
        candidates_by: impl FnOnce(DistanceMetric) -> Result<Vec<Candidate>>,
    ) -> Result<Vec<u32>> {
        let mut picked =
            self.select_neighbors(self.index_config.distance_metric, candidates, cap)?;
        if let Some(metric) = self.fill_metric
            && picked.len() < cap
        {
            for node in self.select_neighbors(metric, &candidates_by(metric)?, cap)? {
                if picked.len() == cap {
                    break;
                }
                if !picked.contains(&node) {
                    picked.push(node);
                }
            }
        }
        Ok(picked)
    }

    /// Pick up to `max_conn` of `neighbors`, the list of `node` that got too
    /// long, as [`Self::pick_neighbors`] does.
    fn prune_neighbors(&self, node: u32, neighbors: &[u32], max_conn: usize) -> Result<Vec<u32>> {
        // Distances from `node` — select_neighbors judges diversity relative
        // to whatever reference point these distances were computed against.
        let vector = self.rows[node as usize].values;
        let candidates_by = |metric| -> Result<Vec<Candidate>> {
            let candidate = |&node: &u32| {
                let distance = self.distance(metric, vector, node)?;
                Ok(Candidate { node, distance })
            };
            neighbors.iter().map(candidate).collect()
        };
        let candidates = candidates_by(self.index_config.distance_metric)?;
        self.pick_neighbors(&candidates, max_conn, candidates_by)
    }

    /// Guarantee that every node is reachable from `entry` over the layer-0
    /// adjacency (Issue #868 / #621).
    ///
    /// The concurrent build is high quality but not guaranteed connected —
    /// interleaving can leave a few nodes with no in-edge. This is the hard
    /// backstop: BFS from `entry`, and for each still-unreachable node (in
    /// ascending doc_id order for reproducibility) add an in-edge from its
    /// nearest reachable node **without pruning**, so the repaired node is
    /// guaranteed to survive; then extend the reachable set through it so one
    /// repair edge fixes an entire disconnected component. For a healthy build
    /// the repair count is ~0.
    ///
    /// # Parameters
    ///
    /// - `entry` - The graph entry point (BFS root).
    /// - `graph` - The graph with all of its nodes inserted, mutated in place
    ///   at level 0.
    ///
    /// # Returns
    ///
    /// The number of repair edges added (a build-quality signal; ~0 expected).
    ///
    /// # Errors
    ///
    /// Returns the error of a distance of the nearest-node scan.
    fn repair_layer0_connectivity(&self, entry: u32, graph: &mut BuildGraph) -> Result<usize> {
        // BFS from `start` over layer-0 adjacency to extend the reachable set.
        fn bfs_from(start: u32, graph: &BuildGraph, reachable: &mut BitVec) {
            let mut queue = VecDeque::new();
            let mut neighbors = Vec::new();
            if !reachable[start as usize] {
                reachable.set(start as usize, true);
                queue.push_back(start);
            }
            while let Some(node) = queue.pop_front() {
                graph.copy_neighbors_into(node, 0, &mut neighbors);
                for &neighbor in &neighbors {
                    if !reachable[neighbor as usize] {
                        reachable.set(neighbor as usize, true);
                        queue.push_back(neighbor);
                    }
                }
            }
        }

        let metric = self.index_config.distance_metric;
        let nodes = 0..graph.node_count() as u32;
        let mut reachable = BitVec::from_elem(nodes.len(), false);
        bfs_from(entry, graph, &mut reachable);

        // Bound the total repair cost. A healthy concurrent build leaves only
        // a handful of components (~13/20000 measured), so scanning the whole
        // reachable set for each is cheap and gives the best-quality
        // reconnection. But a pathological build (e.g. bulk-appending far more
        // nodes than an existing tiny base — the cold-start regime) can
        // fragment into thousands of components; a per-component full scan
        // would then be O(components × |reachable|) ≈ O(N²). So the first
        // `FULL_SCAN_BUDGET` components get the exact nearest-reachable node,
        // and any beyond that attach straight to the entry point (always
        // reachable) — connectivity is still guaranteed, at O(1) each, keeping
        // the whole pass linear. Reaching the budget is itself a signal that
        // the build fragmented; see the seed-then-bulk-load follow-up.
        const FULL_SCAN_BUDGET: usize = 512;
        let mut repairs = 0usize;
        for u in nodes.clone() {
            // May have been pulled in by an earlier repair's cascade.
            if reachable[u as usize] {
                continue;
            }

            // Pick the in-edge source V: the exact nearest reachable node while
            // within the scan budget, else the entry point (bounded fallback).
            let mut v = entry;
            if repairs < FULL_SCAN_BUDGET {
                let vector = self.rows[u as usize].values;
                let mut nearest = f32::INFINITY;
                for candidate in nodes.clone().filter(|&node| reachable[node as usize]) {
                    let distance = self.distance(metric, vector, candidate)?;
                    if distance < nearest {
                        (nearest, v) = (distance, candidate);
                    }
                }
            }

            // Add the in-edge V -> U at level 0 without pruning, so U cannot be
            // dropped again.
            graph.add_neighbor_beyond_cap(v, 0, u);
            repairs += 1;

            // Extend the reachable set through U (fixes its whole component).
            bfs_from(u, graph, &mut reachable);
        }

        Ok(repairs)
    }
}

/// Put `rows` in the order of their doc ids.
///
/// Those of a merge are in it already, and a sort would take the heap of half
/// of them before it finds that out (Issue #2103).
fn sort_rows(rows: &mut [Row<'_>]) {
    if !rows.is_sorted_by_key(|row| row.doc_id) {
        rows.sort_by_key(|row| row.doc_id);
    }
}

/// `rows` in the order of their doc ids, the last one of each document.
fn unique_rows(mut rows: Vec<Row<'_>>) -> Vec<Row<'_>> {
    sort_rows(&mut rows);
    rows.dedup_by(|next, kept| {
        let same = next.doc_id == kept.doc_id;
        if same {
            *kept = *next;
        }
        same
    });
    rows
}

impl HnswIndexWriter {
    /// The PQ codebook to write the segment of `rows` with: the shared one
    /// of the field, or one that is trained on them.
    ///
    /// A segment without vectors gets a codebook of zeros. Its header still
    /// tells a reader the quantizer and its geometry, which is checked like
    /// that of any other segment (Issue #1491).
    ///
    /// # Arguments
    ///
    /// * `config` - The config of the field.
    /// * `rows` - The vectors, in the order of the records.
    /// * `subvector_count` - PQ `m`.
    /// * `k` - Centroids per sub-vector: 256, or 16 for FastScan.
    ///
    /// # Errors
    ///
    /// [`LaurusError::InvalidOperation`] if the field names a shared
    /// codebook that is not trained yet or does not fit the field, or if
    /// `subvector_count` does not divide the dimension.
    fn pq_codebook_of(
        config: &HnswIndexConfig,
        rows: &[Row<'_>],
        subvector_count: usize,
        k: u16,
    ) -> Result<(crate::vector::core::quantization::PqParams, Vec<f32>)> {
        if rows.is_empty() {
            let params = crate::vector::core::quantization::PqParams::from_dim_and_m_k(
                config.dimension,
                subvector_count,
                k,
            )?;
            return Ok((params, vec![0.0; params.codebook_len()]));
        }
        // Issue #631: a configured-but-unresolved shared codebook (the path
        // was set, but no file existed there when the index was opened) must
        // fail loudly here rather than silently falling through to
        // per-segment training -- an invisible regression to the
        // multi-second training cost would defeat the entire point of
        // configuring a shared codebook. This is the ONLY place in the
        // writer that can catch it: `resolve_pq_codebook` (index-open time)
        // is deliberately lenient about a not-yet-trained codebook, since
        // erroring there would make `create`/`open` fail for a schema whose
        // codebook simply hasn't been trained yet.
        if config.pq_codebook_path.is_some() && config.pq_codebook.is_none() {
            return Err(LaurusError::InvalidOperation(format!(
                "HNSW field configures pq_codebook_path = {:?} but no codebook \
                 has been trained there yet; train one first (e.g. `laurus train \
                 pq-codebook`) before committing, or clear pq_codebook_path to use \
                 per-segment training",
                config.pq_codebook_path.as_deref().unwrap_or_default()
            )));
        }
        crate::vector::index::pq_io::segment_pq_codebook(
            rows.iter().map(|row| row.values),
            config.dimension,
            subvector_count,
            k,
            config.pq_codebook.as_deref(),
        )
    }

    /// Check for memory limits.
    fn check_memory_limit(&self) -> Result<()> {
        if let Some(limit) = self.writer_config.memory_limit {
            let current_usage = self.estimated_memory_usage();
            if current_usage > limit {
                return Err(LaurusError::ResourceExhausted(format!(
                    "Memory usage {current_usage} bytes exceeds limit {limit} bytes"
                )));
            }
        }
        Ok(())
    }

    /// Get the stored vectors (for testing/debugging).
    pub fn vectors(&self) -> &[(u64, String, Vector)] {
        &self.vectors
    }

    /// Whether a document is currently buffered in this writer (O(1)).
    ///
    /// Used by the segmented search path's newest-source-wins masking
    /// (Issue #880) to decide whether the active buffer shadows a sealed
    /// segment's copy of the same document.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - The internal document ID to probe.
    ///
    /// # Returns
    ///
    /// `true` when the buffer holds at least one vector for `doc_id`.
    pub fn contains_doc(&self, doc_id: u64) -> bool {
        self.doc_id_map.contains_key(&doc_id)
    }

    /// Get HNSW parameters.
    pub fn hnsw_params(&self) -> (usize, usize) {
        (self.index_config.m, self.index_config.ef_construction)
    }
}

#[async_trait::async_trait]
impl VectorIndexWriter for HnswIndexWriter {
    fn next_vector_id(&self) -> u64 {
        self.next_vec_id
    }

    fn build(&mut self, vectors: Vec<(u64, String, Vector)>) -> Result<()> {
        if self.is_finalized {
            return Err(LaurusError::InvalidOperation(
                "Cannot build on finalized index".to_string(),
            ));
        }

        self.validate_vectors(&vectors)?;

        self.vectors = vectors;
        Self::normalize_vectors_internal(
            &self.index_config,
            &self.writer_config,
            &mut self.vectors,
        );
        self.rebuild_doc_id_map();

        // Update next_vec_id
        if let Some((max_id, _, _)) = self.vectors.iter().max_by_key(|(id, _, _)| id)
            && *max_id >= self.next_vec_id
        {
            self.next_vec_id = *max_id + 1;
        }

        self.total_vectors_to_add = Some(self.vectors.len());

        self.check_memory_limit()?;
        Ok(())
    }

    fn add_vectors(&mut self, mut vectors: Vec<(u64, String, Vector)>) -> Result<()> {
        if self.is_finalized {
            self.is_finalized = false;
        }

        self.validate_vectors(&vectors)?;
        Self::normalize_vectors_internal(&self.index_config, &self.writer_config, &mut vectors);

        // `next_vec_id` is above every buffered id, so the largest id in
        // this call is the only candidate for raising it (#1405).
        let max_id = vectors.iter().map(|(id, _, _)| *id).max();

        // Every method that changes `vectors` keeps `doc_id_map` in step, so
        // it is not rebuilt here: a rebuild per call made each put cost
        // O(buffer) (#1405).
        for (doc_id, field, vector) in vectors {
            if let Some(&idx) = self.doc_id_map.get(&doc_id) {
                // Update existing vector
                self.vectors[idx] = (doc_id, field, vector);
            } else {
                // Add new vector
                let idx = self.vectors.len();
                self.vectors.push((doc_id, field, vector));
                self.doc_id_map.insert(doc_id, idx);
            }
        }

        if let Some(max_id) = max_id
            && max_id >= self.next_vec_id
        {
            self.next_vec_id = max_id + 1;
        }

        self.check_memory_limit()?;
        Ok(())
    }

    fn finalize(&mut self) -> Result<()> {
        if self.is_finalized {
            return Ok(());
        }

        // Build the actual HNSW graph structure
        self.build_hnsw_graph()?;

        self.is_finalized = true;
        Ok(())
    }

    fn progress(&self) -> f32 {
        if let Some(total) = self.total_vectors_to_add {
            if total == 0 {
                if self.is_finalized { 1.0 } else { 0.0 }
            } else {
                let current = self.vectors.len() as u64 as f32;
                let progress = current / total as f32;
                if self.is_finalized {
                    1.0
                } else {
                    progress.min(0.99) // Never report 100% until finalized
                }
            }
        } else if self.is_finalized {
            1.0
        } else {
            0.0
        }
    }

    fn estimated_memory_usage(&self) -> usize {
        let vector_memory = self.vectors.len()
            * (
                8 + // doc_id (tuple element)
            32 + // field_name string overhead (approx)
            self.index_config.dimension * 4
                // f32 values
            );

        vector_memory + self.vectors.len() * Self::graph_memory_per_vector(self.index_config.m)
    }

    fn vectors(&self) -> &[(u64, String, Vector)] {
        &self.vectors
    }

    fn write(&self) -> Result<()> {
        if !self.is_finalized {
            return Err(LaurusError::InvalidOperation(
                "Index must be finalized before writing".to_string(),
            ));
        }

        let storage = self
            .storage
            .as_ref()
            .ok_or_else(|| LaurusError::InvalidOperation("No storage configured".to_string()))?;

        Self::write_segment(
            storage.as_ref(),
            &self.path,
            &self.index_config,
            rows_of(&self.vectors),
            self.graph.as_ref().map(|built| &built.graph),
        )
    }

    fn has_storage(&self) -> bool {
        self.storage.is_some()
    }

    fn has_pending_changes(&self) -> bool {
        // `finalize()` sets the flag and every mutation (add_vectors,
        // delete_document/s, build) clears it, so a finalized writer's
        // in-memory state has already been captured by the finalize+write
        // pair and dropping it loses nothing. Note the load path constructs
        // writers with `is_finalized: false`, so a freshly loaded writer
        // conservatively reports pending changes.
        !self.is_finalized
    }

    fn delete_document(&mut self, doc_id: u64) -> Result<()> {
        if self.is_finalized {
            self.is_finalized = false;
        }

        // Scan the buffer only when the id is buffered: the store deletes
        // before every add, almost always with a fresh id (#1405).
        if self.doc_id_map.contains_key(&doc_id) {
            self.vectors.retain(|(id, _, _)| *id != doc_id);
            self.rebuild_doc_id_map();
            // Invalidate the HNSW graph — it still contains edges
            // referencing the deleted doc_id.  The graph will be rebuilt
            // on the next finalize().
            self.graph = None;
        }
        Ok(())
    }

    fn delete_documents(&mut self, _field: &str, _value: &str) -> Result<usize> {
        if self.is_finalized {
            return Err(LaurusError::InvalidOperation(
                "Cannot delete documents from finalized index".to_string(),
            ));
        }

        // Vectors no longer carry metadata; field-based deletion is not supported.
        // Use delete_document(doc_id) for document-level deletion.
        Ok(0)
    }

    fn rollback(&mut self) -> Result<()> {
        self.vectors.clear();
        self.doc_id_map.clear();
        self.graph = None;
        self.is_finalized = false;
        self.next_vec_id = 0;
        Ok(())
    }

    fn pending_docs(&self) -> u64 {
        if self.is_finalized {
            0
        } else {
            self.vectors.len() as u64
        }
    }

    fn close(&mut self) -> Result<()> {
        self.vectors.clear();
        self.doc_id_map.clear();
        self.graph = None;
        self.is_finalized = true;
        Ok(())
    }

    fn is_closed(&self) -> bool {
        self.is_finalized && self.vectors.is_empty()
    }

    fn build_reader(&self) -> Result<Arc<dyn crate::vector::reader::VectorIndexReader>> {
        use crate::vector::index::hnsw::reader::HnswIndexReader;

        let storage = self.storage.as_ref().ok_or_else(|| {
            LaurusError::InvalidOperation("Cannot build reader: storage not configured".to_string())
        })?;

        let reader = HnswIndexReader::load(
            storage.clone(),
            &self.path,
            self.index_config.distance_metric,
        )?;

        Ok(Arc::new(reader))
    }
}

impl HnswIndexWriter {
    /// The most heap that the build of a graph takes per vector, in bytes: a
    /// list of `2 * m` neighbors on the lowest layer, those of `m` on the
    /// `1 / (m - 1)` layers above it that a node is on by average, and 16 for
    /// the numbers and the mark that [`BuildGraph`] and [`BuildStart`] have of
    /// each node.
    ///
    /// The lists are shorter for most data (Issue #2103): the build for
    /// 1,000,000 SIFT vectors takes about 130 bytes per vector of the 174 for
    /// an `m` of 16.
    pub(crate) fn graph_memory_per_vector(m: usize) -> usize {
        // `with_hnsw_params` takes any `m`, and the build rejects it.
        let m = m.max(2);
        let list = |neighbors| 24 + neighbors * size_of::<u32>();
        list(2 * m) + list(m).div_ceil(m - 1) + 16
    }

    /// Build the graph of a segment and write it, without a writer's buffer
    /// (Issue #2076).
    ///
    /// # Arguments
    ///
    /// * `storage` - Where to write the segment.
    /// * `path` - Its name, without an extension.
    /// * `config` - The config of the field.
    /// * `rows` - Its vectors, normalized if the config says so. The last
    ///   one of a document replaces the others, as in
    ///   [`VectorIndexWriter::add_vectors`].
    ///
    /// # Errors
    ///
    /// Returns an error if the config is not valid, no PQ codebook can be
    /// made for the vectors, or the storage fails.
    pub(crate) fn write_rows(
        storage: &dyn Storage,
        path: &str,
        config: &HnswIndexConfig,
        rows: Vec<Row<'_>>,
    ) -> Result<()> {
        Self::check_config(config)?;
        let rows = unique_rows(rows);
        let graph = if rows.is_empty() {
            None
        } else {
            Some(GraphBuilder::new(config, &rows).build(None)?)
        };
        Self::write_segment(storage, path, config, rows, graph.as_ref())
    }

    /// Write a segment, and its f32 sidecar if the field has one.
    ///
    /// # Arguments
    ///
    /// * `storage` - Where to write it.
    /// * `path` - Its name, without an extension.
    /// * `config` - The config of the field.
    /// * `rows` - Its vectors, in any order.
    /// * `graph` - The graph over the documents of `rows`, `None` when there
    ///   are none.
    ///
    /// # Errors
    ///
    /// Returns an error if `graph` does not have a node per document, no
    /// PQ codebook can be made for them, or the storage fails.
    fn write_segment(
        storage: &dyn Storage,
        path: &str,
        config: &HnswIndexConfig,
        mut rows: Vec<Row<'_>>,
        graph: Option<&BuildGraph>,
    ) -> Result<()> {
        use std::io::Write;

        // Write to a temp file and atomically rename into place (Issue #784)
        // so a crash mid-write leaves the previously committed `.hnsw` intact
        // instead of a truncated, unreadable segment.
        let file_name = format!("{path}.hnsw");
        let tmp_name = format!("{path}.hnsw.tmp");
        // Wrap the output so a CRC-32 accumulates over the segment bytes as
        // they are written; a checksum footer is appended below (Issue #786).
        let mut output =
            crate::storage::checksum::CrcWriter::new(storage.create_output(&tmp_name)?);

        // Write metadata (vector count as u64 to avoid truncation)
        output.write_all(&(rows.len() as u64).to_le_bytes())?;
        output.write_all(&(config.dimension as u32).to_le_bytes())?;
        output.write_all(&(config.m as u32).to_le_bytes())?;
        output.write_all(&(config.ef_construction as u32).to_le_bytes())?;

        // Write vectors using the Issue #481 quantized format. The
        // HNSW-specific 28-byte preamble above (count / dim / m / ef)
        // stays unchanged so the graph parameters are still readable
        // first; the vector payload is quantized to int8 (Stage 1) or
        // PQ codes (Stage 3, #481) according to the field's
        // `quantization_method`, prefixed by `VectorSegmentHeader`
        // (LVS1).

        // Sort by doc_id for deterministic serialization.
        sort_rows(&mut rows);

        // Per-segment field-name dictionary (Issue #633): ids assigned in
        // first-appearance order over the exact emission order below.
        let (field_dict, field_ids) = build_field_dict(rows.iter().map(|row| row.field))?;

        // PQ min-train guard (Issue #880): PQ k-means trains 256 centroids
        // per sub-quantizer (16 for FastScan) — training on fewer vectors
        // than centroids produces a degenerate codebook with meaningless
        // recall (a 1-doc auto-commit segment would "train" k-means on one
        // point). Segments below the threshold are written as Scalar8Bit
        // instead; the LVS1 header is self-describing, so readers dispatch
        // on the stored quant kind regardless of the configured method, and
        // a merged (large) segment picks PQ back up automatically. Empty
        // segments keep the configured method's header for uniform
        // dispatch.
        //
        // This guard does not apply when a shared PQ codebook (Issue #631)
        // is configured: nothing is trained in that case, so the
        // degenerate-codebook rationale above does not hold, and small
        // segment-per-commit flushes can stay PQ instead of degrading to
        // Scalar8Bit. A configured-but-unresolved `pq_codebook_path` (set
        // in the schema, but not trained yet) must ALSO skip the guard —
        // otherwise a small flush would silently degrade to Scalar8Bit
        // here instead of reaching the loud "train one first" error in
        // the PQ arm below, hiding the missing-codebook misconfiguration
        // exactly when it is cheapest to surface (#918's failure policy:
        // no silent fallback).
        let has_shared_pq_codebook =
            config.pq_codebook.is_some() || config.pq_codebook_path.is_some();
        let effective_quantization = {
            use crate::vector::core::quantization::QuantizationMethod as Qm;
            let n = rows.len();
            match config.quantization_method {
                Qm::ProductQuantization { subvector_count }
                    if n > 0 && n < PQ_MIN_TRAIN_VECTORS && !has_shared_pq_codebook =>
                {
                    // The fallback must not skip config validation: an
                    // invalid PQ geometry (a subvector_count of 0 or one not
                    // dividing the dimension, Issue #1491) is rejected here
                    // exactly as the training path would, so acceptance
                    // never depends on corpus size.
                    crate::vector::core::quantization::PqParams::from_dim_and_m(
                        config.dimension,
                        subvector_count,
                    )?;
                    Qm::Scalar8Bit
                }
                #[cfg(feature = "pq-fastscan")]
                Qm::ProductQuantizationFastScan { subvector_count }
                    if n > 0 && n < PQ_FASTSCAN_MIN_TRAIN_VECTORS && !has_shared_pq_codebook =>
                {
                    // Same geometry validation as the PQ arm above; the
                    // shared-codebook exemption also mirrors it (Issue
                    // #920): with a shared codebook nothing is trained, so
                    // small flushes stay FastScan, and a configured-but-
                    // untrained path must reach the loud error in the
                    // FastScan arm below instead of degrading silently.
                    crate::vector::core::quantization::PqParams::from_dim_and_m_k(
                        config.dimension,
                        subvector_count,
                        16,
                    )?;
                    Qm::Scalar8Bit
                }
                method => method,
            }
        };

        match effective_quantization {
            crate::vector::core::quantization::QuantizationMethod::Scalar8Bit => {
                // Empty segments fall back to neutral params (0.0, 1.0)
                // since there is nothing to train on; the LVS1 header
                // is still emitted so readers can dispatch on
                // quant_kind uniformly.
                //
                // Issue #1151: quantizes and writes each record
                // immediately as `rows` is walked, instead of
                // collecting a `Vec<QuantizedRecord>` (one heap
                // allocation per vector) up front just to zip it back
                // with this same iteration order.
                let params = train_quant_params_or_neutral(
                    rows.iter().map(|row| row.values),
                )?;
                VectorSegmentHeader::scalar_8bit(params)
                    .with_version(VERSION_FIELD_DICT)
                    .with_field_dict(field_dict.clone())
                    .write_to(&mut output)?;
                let mut scratch = Vec::with_capacity(config.dimension);
                for row in &rows {
                    output.write_all(&row.doc_id.to_le_bytes())?;
                    output.write_all(&field_ids[row.field].to_le_bytes())?;
                    let meta =
                        quantize_into(&params, config.dimension, row.values, &mut scratch)?;
                    write_quantized_record(&mut output, &scratch, meta)?;
                }
            }
            crate::vector::core::quantization::QuantizationMethod::ProductQuantization {
                subvector_count,
            } => {
                let (params, codebook) =
                    Self::pq_codebook_of(config, &rows, subvector_count, 256)?;
                VectorSegmentHeader::product_quantization(params, codebook.clone())
                    .with_version(VERSION_FIELD_DICT)
                    .with_field_dict(field_dict.clone())
                    .write_to(&mut output)?;
                for row in &rows {
                    output.write_all(&row.doc_id.to_le_bytes())?;
                    output.write_all(&field_ids[row.field].to_le_bytes())?;
                    crate::vector::index::pq_io::write_pq_row(
                        &mut output,
                        params,
                        &codebook,
                        row.values,
                    )?;
                }
            }
            #[cfg(feature = "pq-fastscan")]
            crate::vector::core::quantization::QuantizationMethod::ProductQuantizationFastScan {
                subvector_count,
            } => {
                let (params, codebook) =
                    Self::pq_codebook_of(config, &rows, subvector_count, 16)?;
                VectorSegmentHeader::product_quantization_fastscan(params, codebook.clone())
                    .with_version(VERSION_FIELD_DICT)
                    .with_field_dict(field_dict.clone())
                    .write_to(&mut output)?;
                for row in &rows {
                    output.write_all(&row.doc_id.to_le_bytes())?;
                    output.write_all(&field_ids[row.field].to_le_bytes())?;
                    crate::vector::index::pq_fastscan_io::write_pq_fastscan_row(
                        &mut output,
                        params,
                        &codebook,
                        row.values,
                    )?;
                }
            }
            crate::vector::core::quantization::QuantizationMethod::Float16 => {
                // Issue #623: nothing to train; each record is the
                // binary16 row, streamed as `rows` is walked.
                VectorSegmentHeader::float16()
                    .with_field_dict(field_dict.clone())
                    .write_to(&mut output)?;
                let mut scratch = Vec::with_capacity(
                    crate::vector::index::f16_storage::f16_row_size(config.dimension),
                );
                for row in &rows {
                    output.write_all(&row.doc_id.to_le_bytes())?;
                    output.write_all(&field_ids[row.field].to_le_bytes())?;
                    crate::vector::index::f16_storage::write_f16_row(
                        &mut output,
                        config.dimension,
                        row.values,
                        &mut scratch,
                    )?;
                }
            }
        }

        // Write Graph Data — v2 ordinal encoding (Issue #686). Neighbours
        // and the entry point are stored as segment-local u32 ordinals
        // (the rank of a doc id in the ascending unique record id
        // sequence); the per-node doc id is dropped because node order is
        // the same rank. The reader reconstructs doc ids from the record
        // section, which is written doc_id-sorted above. The nodes of `graph`
        // have these numbers already.
        if let Some(graph) = graph {
            output.write_all(&[1u8])?;

            // Defensive: the graph's node set must be exactly the unique
            // record id set, otherwise the ordinal encoding would be
            // corrupt on disk. This never fires for writer-built graphs
            // (the graph is derived from the same rows).
            let documents = rows.chunk_by(|a, b| a.doc_id == b.doc_id).count();
            if graph.node_count() != documents {
                return Err(LaurusError::InvalidOperation(format!(
                    "HNSW graph has {} nodes but the segment has {documents} unique \
                     record doc ids; refusing to write a corrupt v2 graph block",
                    graph.node_count(),
                )));
            }

            // Entry point as an ordinal; u32::MAX = None.
            output.write_all(&graph.entry_point.unwrap_or(u32::MAX).to_le_bytes())?;
            output.write_all(&(graph.max_layer() as u32).to_le_bytes())?;
            output.write_all(&(documents as u32).to_le_bytes())?;

            // The lists of a node, in one write.
            let mut node_bytes: Vec<u8> = Vec::new();
            let mut neighbors = Vec::new();
            for node in 0..documents as u32 {
                let layer_count = graph.layer_count(node);
                node_bytes.clear();
                node_bytes.extend_from_slice(&(layer_count as u32).to_le_bytes());
                for layer in 0..layer_count {
                    graph.copy_neighbors_into(node, layer, &mut neighbors);
                    node_bytes.extend_from_slice(&(neighbors.len() as u32).to_le_bytes());
                    for neighbor in &neighbors {
                        node_bytes.extend_from_slice(&neighbor.to_le_bytes());
                    }
                }
                output.write_all(&node_bytes)?;
            }
        } else {
            // No graph built
            output.write_all(&[0u8])?;
        }

        // Append the CRC-32 footer (magic + checksum over all preceding bytes)
        // so a corrupted segment is rejected on load (Issue #786).
        let content_crc = output.checksum();
        output.write_all(&crate::vector::index::hnsw::HNSW_FOOTER_MAGIC.to_le_bytes())?;
        output.write_all(&content_crc.to_le_bytes())?;
        // Close with an fsync BEFORE the rename (#882 review): the rename
        // publishes the segment (and, in the segmented layout, a manifest
        // whose WAL checkpoint covers it may follow) — a flush alone leaves
        // the content in the page cache, so a power loss could surface a
        // published-but-hollow segment file.
        let mut inner = output.into_inner();
        inner.close()?;
        storage.rename_file(&tmp_name, &file_name)?;

        // Stage 2 (Issue #481): emit the optional LRS1 rerank sidecar
        // alongside the main int8 segment. The sidecar's payload order
        // matches `rows` (the same doc_id ordering used for
        // the LVS1 records above), which keeps a (sidecar position) ->
        // (LVS1 position) mapping at the identity. Sidecar is written
        // only when explicitly enabled per field; absence keeps Stage 1
        // (int8-only) behavior intact.
        if let Some(rerank_kind) = config.rerank_storage {
            // Same temp-then-rename atomicity for the rerank sidecar (#784).
            let sidecar_name = format!("{}.f32", file_name);
            let sidecar_tmp = format!("{}.f32.tmp", file_name);
            let mut sidecar_out = storage.create_output(&sidecar_tmp)?;
            write_sidecar_streaming(
                &mut sidecar_out,
                rerank_kind,
                config.dimension as u32,
                rows.iter().map(|row| row.values),
            )?;
            // Close with an fsync BEFORE the rename, same as the main
            // segment file above (Issue #1348): a flush alone leaves the
            // content in the page cache, so a power loss could surface a
            // published-but-hollow sidecar.
            sidecar_out.close()?;
            storage.rename_file(&sidecar_tmp, &sidecar_name)?;
        }

        Ok(())
    }
}

/// Unit tests for the `SearchLayerArena` thread-local reuse introduced by
/// Issue #632. `search_layer`/`SearchLayerArena`/`Candidate` are all private
/// to this module, so these tests live here rather than in the sibling
/// `hnsw::tests` module (`hnsw/tests.rs`, declared in `hnsw.rs`), which
/// cannot reach them. Broader HNSW correctness (recall, reachability,
/// incremental-append behaviour) is unaffected by this change and is
/// covered by the existing `hnsw::tests`, `hnsw_reachability_test`,
/// `hnsw_coldstart_recall_test`, and `vector_recall_test` suites — those
/// are the regression net for "search results are byte-for-byte the same
/// as before"; these tests specifically target bugs the arena-reuse
/// refactor itself could introduce.
#[cfg(test)]
mod search_layer_arena_tests {
    use super::*;
    use crate::vector::core::distance::DistanceMetric;
    use crate::vector::index::HnswIndexConfig;

    /// A minimal, storage-less writer with `vectors`/`doc_id_map` populated
    /// directly (bypassing `build`/`add_vectors`, which need a `Storage`). The
    /// tests that search its rows give them doc ids from 1, so the node of a
    /// document is its doc id less 1.
    fn make_writer(vectors: Vec<(u64, String, Vector)>) -> HnswIndexWriter {
        let config = HnswIndexConfig {
            dimension: vectors.first().map(|(_, _, v)| v.data.len()).unwrap_or(2),
            m: 4,
            ef_construction: 8,
            distance_metric: DistanceMetric::Euclidean,
            ..Default::default()
        };
        let mut writer = HnswIndexWriter::new(config, VectorIndexWriterConfig::default(), "test")
            .expect("writer construction must succeed");
        writer.vectors = vectors;
        writer.rebuild_doc_id_map();
        writer
    }

    /// A single-level (level 0) line graph over `count` nodes in order:
    /// `0 - 1 - 2 - ...`.
    fn line_graph(count: u32) -> BuildGraph {
        let mut graph = BuildGraph::new(std::iter::empty()).unwrap();
        for node in 0..count {
            let neighbors = [node.checked_sub(1), Some(node + 1)];
            let neighbors = neighbors.into_iter().flatten().filter(|&n| n < count);
            graph.push_node(vec![neighbors.collect()]).unwrap();
        }
        graph
    }

    /// The layers follow the `m` that `with_hnsw_params` sets, and an `m` of
    /// 1, for which they have no end, is an error as in a constructor.
    #[test]
    fn a_graph_is_built_with_the_m_that_was_set() {
        let vectors = || {
            let vector = |doc: u64| Vector::new(vec![doc as f32, 1.0]);
            (0..2000)
                .map(|doc| (doc, "v".to_string(), vector(doc)))
                .collect()
        };
        let nodes_above_layer_0 = |m: usize| {
            let mut writer = make_writer(vectors()).with_hnsw_params(m, 16);
            writer.finalize().unwrap();
            let graph = writer.graph.unwrap().graph;
            (0..2000)
                .filter(|&node| graph.layer_count(node) > 1)
                .count()
        };
        // 1 / 16 of the 2000 nodes are 125, and 1 / 64 are 31.
        assert!((85..165).contains(&nodes_above_layer_0(16)));
        assert!((10..55).contains(&nodes_above_layer_0(64)));

        let mut writer = make_writer(vectors()).with_hnsw_params(1, 16);
        let error = writer.finalize().unwrap_err().to_string();
        assert!(error.contains("HNSW parameter m must be >= 2"), "{error}");
    }

    /// Issue #2102: each layer has `1 / m` of the nodes of the one below it.
    #[test]
    fn each_layer_has_one_in_m_of_the_nodes_below() {
        let row = |doc_id| Row {
            doc_id,
            field: "v",
            values: &[],
        };
        let rows: Vec<Row<'_>> = (0..200_000).map(row).collect();
        let mut off = Vec::new();
        for m in [2usize, 4, 16, 64] {
            let writer = make_writer(Vec::new()).with_hnsw_params(m, 16);
            let layer_counts = GraphBuilder::new(&writer.index_config, &rows).layer_counts();
            for layer in 1..=2 {
                let nodes = layer_counts.iter().filter(|&&count| count > layer).count() as f64;
                let share = (m as f64).powi(-(layer as i32));
                let expected = rows.len() as f64 * share;
                // 5 standard deviations of a binomial distribution.
                let slack = 5.0 * (expected * (1.0 - share)).sqrt();
                if (nodes - expected).abs() > slack {
                    off.push(format!("m {m}, layer {layer}: {nodes} of {expected:.0}"));
                }
            }
            let most = MAX_LAYER as u32 + 1;
            assert!(layer_counts.iter().all(|count| (1..=most).contains(count)));
        }
        assert!(off.is_empty(), "{off:?}");
    }

    #[test]
    fn search_layer_reuses_arena_without_leaking_visited_state() -> Result<()> {
        let vectors = vec![
            (1, "t".to_string(), Vector::new(vec![0.0, 0.0])),
            (2, "t".to_string(), Vector::new(vec![1.0, 0.0])),
            (3, "t".to_string(), Vector::new(vec![2.0, 0.0])),
            (4, "t".to_string(), Vector::new(vec![3.0, 0.0])),
        ];
        let writer = make_writer(vectors);
        let rows = rows_of(&writer.vectors);
        let builder = GraphBuilder::new(&writer.index_config, &rows);
        let graph = line_graph(4);

        let query_near_1 = Vector::new(vec![0.1, 0.0]);
        let result1 = builder.search_layer(
            DistanceMetric::Euclidean,
            &graph,
            0,
            &query_near_1.data,
            10,
            0,
        )?;
        assert_eq!(
            result1.len(),
            4,
            "first call must discover all 4 connected nodes"
        );

        // Same thread, second call: if the arena's visited bits from the
        // first call were not undone, this call would incorrectly treat
        // every node as already visited and find only the entry point.
        let query_near_4 = Vector::new(vec![2.9, 0.0]);
        let result2 = builder.search_layer(
            DistanceMetric::Euclidean,
            &graph,
            0,
            &query_near_4.data,
            10,
            0,
        )?;
        assert_eq!(
            result2.len(),
            4,
            "second call must not be polluted by the first call's visited state"
        );
        Ok(())
    }

    /// The graph is searched by the metric given, not by that of the index
    /// (Issue #2088).
    #[test]
    fn search_layer_measures_by_the_given_metric() -> Result<()> {
        let vectors = vec![
            (1, "t".to_string(), Vector::new(vec![1.0, 0.0])),
            (2, "t".to_string(), Vector::new(vec![2.0, 0.0])),
            (3, "t".to_string(), Vector::new(vec![9.0, 0.0])),
        ];
        let writer = make_writer(vectors);
        let rows = rows_of(&writer.vectors);
        let builder = GraphBuilder::new(&writer.index_config, &rows);
        let graph = line_graph(3);
        let query = Vector::new(vec![2.0, 0.0]);
        for (metric, expected) in [
            (
                DistanceMetric::Euclidean,
                vec![(1, 0.0), (0, 1.0), (2, 7.0)],
            ),
            (
                DistanceMetric::DotProduct,
                vec![(2, -18.0), (1, -4.0), (0, -2.0)],
            ),
        ] {
            // From the entry point (0), too, whose distance is a call of its
            // own.
            let mut found: Vec<(u32, f32)> = builder
                .search_layer(metric, &graph, 0, &query.data, 10, 0)?
                .iter()
                .map(|c| (c.node, c.distance))
                .collect();
            found.sort_by(|a, b| a.1.total_cmp(&b.1));
            assert_eq!(found, expected, "{metric:?}");
        }
        Ok(())
    }

    #[test]
    fn search_layer_grows_visited_buffer_when_vector_set_grows() -> Result<()> {
        let vectors = vec![
            (1, "t".to_string(), Vector::new(vec![0.0, 0.0])),
            (2, "t".to_string(), Vector::new(vec![1.0, 0.0])),
        ];
        let mut writer = make_writer(vectors);
        let rows = rows_of(&writer.vectors);
        let builder = GraphBuilder::new(&writer.index_config, &rows);
        let small_graph = line_graph(2);
        let query = Vector::new(vec![0.5, 0.0]);
        let result = builder.search_layer(
            DistanceMetric::Euclidean,
            &small_graph,
            0,
            &query.data,
            10,
            0,
        )?;
        assert_eq!(result.len(), 2);

        // Grow the vector set as a real incremental build would, adding a
        // node whose number exceeds the arena's previously-sized
        // BitVec, then search a graph that includes it.
        writer
            .vectors
            .push((3, "t".to_string(), Vector::new(vec![2.0, 0.0])));
        writer.rebuild_doc_id_map();
        let rows = rows_of(&writer.vectors);
        let builder = GraphBuilder::new(&writer.index_config, &rows);
        let bigger_graph = line_graph(3);
        let result2 = builder.search_layer(
            DistanceMetric::Euclidean,
            &bigger_graph,
            0,
            &query.data,
            10,
            0,
        )?;
        assert_eq!(
            result2.len(),
            3,
            "the newly added node must be reachable after growth"
        );
        Ok(())
    }

    /// Issue #868: a search does not go through a node that is still being
    /// inserted, but finds it once it is linked.
    #[test]
    fn search_layer_does_not_see_a_node_that_is_not_linked() -> Result<()> {
        let vectors = [0.0, 1.0, 2.0].map(|x| Vector::new(vec![x, 0.0]));
        let vectors = (1..).zip(vectors).map(|(id, v)| (id, "t".to_string(), v));
        let writer = make_writer(vectors.collect());
        let rows = rows_of(&writer.vectors);
        let builder = GraphBuilder::new(&writer.index_config, &rows);
        let graph = BuildGraph::new([1, 1, 1].into_iter())?;
        graph.set_neighbors(0, 0, &[1]);
        graph.set_neighbors(1, 0, &[0, 2]);
        graph.mark_linked(0);
        graph.mark_linked(2);

        let found = || -> Result<Vec<u32>> {
            let metric = DistanceMetric::Euclidean;
            let found = builder.search_layer(metric, &graph, 0, &[0.0, 0.0], 10, 0)?;
            let mut nodes: Vec<u32> = found.iter().map(|c| c.node).collect();
            nodes.sort_unstable();
            Ok(nodes)
        };
        assert_eq!(found()?, [0]);
        graph.mark_linked(1);
        assert_eq!(found()?, [0, 1, 2]);
        Ok(())
    }

    #[test]
    fn search_layer_arena_is_per_thread() {
        // Each spawned OS thread gets its own fresh `SearchLayerArena` via
        // `thread_local!`; this exercises that a brand-new (empty
        // `BitVec`/`touched`) arena resets and searches correctly, and that
        // two independently driven writers running concurrently on
        // different threads don't panic or interfere with each other.
        let handles: Vec<_> = (0..2)
            .map(|offset: u64| {
                std::thread::spawn(move || -> Result<usize> {
                    let base = offset * 10;
                    let vectors = vec![
                        (base + 1, "t".to_string(), Vector::new(vec![0.0, 0.0])),
                        (base + 2, "t".to_string(), Vector::new(vec![1.0, 0.0])),
                        (base + 3, "t".to_string(), Vector::new(vec![2.0, 0.0])),
                    ];
                    let writer = make_writer(vectors);
                    let rows = rows_of(&writer.vectors);
                    let builder = GraphBuilder::new(&writer.index_config, &rows);
                    let graph = line_graph(3);
                    let query = Vector::new(vec![1.0, 0.0]);
                    let result = builder.search_layer(
                        DistanceMetric::Euclidean,
                        &graph,
                        0,
                        &query.data,
                        10,
                        0,
                    )?;
                    Ok(result.len())
                })
            })
            .collect();
        for handle in handles {
            let len = handle
                .join()
                .expect("spawned thread must not panic")
                .expect("search_layer must succeed");
            assert_eq!(len, 3);
        }
    }
}

/// Unit tests for `select_neighbors`'s diversity heuristic (Issue #1241):
/// which candidates the occlusion check drops, the below-cap early return,
/// tie handling, and `prune_neighbors` delegation.
/// `Candidate`/`select_neighbors`/`prune_neighbors` are private to this
/// module, so these tests live here (see `search_layer_arena_tests` above for
/// the same reasoning). Broader recall behaviour is covered by
/// `hnsw_cluster_order_recall_test`, `hnsw_coldstart_recall_test`, and the
/// other integration suites under `laurus/tests/`.
#[cfg(test)]
mod neighbor_selection_tests {
    use super::*;
    use crate::vector::core::distance::DistanceMetric;
    use crate::vector::index::HnswIndexConfig;

    /// A minimal, storage-less writer with `vectors`/`doc_id_map` populated
    /// directly, mirroring `search_layer_arena_tests::make_writer`. The tests
    /// give the vectors doc ids from 0, so they are the nodes.
    fn make_writer(vectors: Vec<(u64, String, Vector)>) -> HnswIndexWriter {
        let config = HnswIndexConfig {
            dimension: vectors.first().map(|(_, _, v)| v.data.len()).unwrap_or(2),
            m: 4,
            ef_construction: 8,
            distance_metric: DistanceMetric::Euclidean,
            ..Default::default()
        };
        let mut writer = HnswIndexWriter::new(config, VectorIndexWriterConfig::default(), "test")
            .expect("writer construction must succeed");
        writer.vectors = vectors;
        writer.rebuild_doc_id_map();
        writer
    }

    /// Build a `Candidate` for `node` with its distance to `base` computed via
    /// `distance`, so the test's expectations use the exact same arithmetic
    /// as the code under test rather than a hand-typed value that could
    /// drift from it (relevant for the exact-tie test below).
    fn candidate_from(builder: &GraphBuilder<'_>, base: &Vector, node: u32) -> Result<Candidate> {
        let distance = builder.distance(DistanceMetric::Euclidean, &base.data, node)?;
        Ok(Candidate { node, distance })
    }

    #[test]
    fn drops_candidates_occluded_by_a_nearer_one() -> Result<()> {
        // Base (doc 0) at the origin; 2 and 3 sit on the same ray as 1 and
        // are occluded by it (closer to 1 than to the base); 4 is off-axis
        // and not occluded by 1, so it survives despite being farthest.
        let vectors = vec![
            (0, "t".to_string(), Vector::new(vec![0.0, 0.0])),
            (1, "t".to_string(), Vector::new(vec![1.0, 0.0])),
            (2, "t".to_string(), Vector::new(vec![1.2, 0.0])),
            (3, "t".to_string(), Vector::new(vec![1.4, 0.0])),
            (4, "t".to_string(), Vector::new(vec![0.0, 1.5])),
        ];
        let writer = make_writer(vectors);
        let rows = rows_of(&writer.vectors);
        let builder = GraphBuilder::new(&writer.index_config, &rows);
        let base = Vector::new(vec![0.0, 0.0]);
        let candidates = [1, 2, 3, 4]
            .into_iter()
            .map(|node| candidate_from(&builder, &base, node))
            .collect::<Result<Vec<_>>>()?;
        let kept = builder.select_neighbors(DistanceMetric::Euclidean, &candidates, 3)?;
        assert_eq!(
            kept,
            vec![1, 4],
            "2 and 3 must be dropped as occluded by 1, even though the cap is 3"
        );
        Ok(())
    }

    #[test]
    fn keeps_everything_below_the_cap() -> Result<()> {
        let vectors = vec![
            (0, "t".to_string(), Vector::new(vec![0.0, 0.0])),
            (1, "t".to_string(), Vector::new(vec![1.0, 0.0])),
            (2, "t".to_string(), Vector::new(vec![1.2, 0.0])),
        ];
        let writer = make_writer(vectors);
        let rows = rows_of(&writer.vectors);
        let builder = GraphBuilder::new(&writer.index_config, &rows);
        let base = Vector::new(vec![0.0, 0.0]);
        let candidates = [1, 2]
            .into_iter()
            .map(|node| candidate_from(&builder, &base, node))
            .collect::<Result<Vec<_>>>()?;
        let kept = builder.select_neighbors(DistanceMetric::Euclidean, &candidates, 4)?;
        assert_eq!(
            kept,
            vec![1, 2],
            "below-cap candidates must all be kept unfiltered (hnswlib's early return)"
        );
        Ok(())
    }

    #[test]
    fn exact_tie_keeps_the_candidate() -> Result<()> {
        // By construction d(1,2) == d(base,2) bit-for-bit: both reduce to
        // sqrt(0.25^2 + 1.0^2), computed from exactly-representable f32
        // inputs (0.5, 0.25, 1.0), so the two `distance` calls take the same
        // path to the same result. This pins strict `<` (occlude only if
        // strictly closer) against `<=` (which would drop 2).
        let vectors = vec![
            (0, "t".to_string(), Vector::new(vec![0.0, 0.0])),
            (1, "t".to_string(), Vector::new(vec![0.5, 0.0])),
            (2, "t".to_string(), Vector::new(vec![0.25, 1.0])),
            (3, "t".to_string(), Vector::new(vec![0.6, 0.0])),
        ];
        let writer = make_writer(vectors);
        let rows = rows_of(&writer.vectors);
        let builder = GraphBuilder::new(&writer.index_config, &rows);
        let base = Vector::new(vec![0.0, 0.0]);
        let candidates = [1, 2, 3]
            .into_iter()
            .map(|node| candidate_from(&builder, &base, node))
            .collect::<Result<Vec<_>>>()?;
        let kept = builder.select_neighbors(DistanceMetric::Euclidean, &candidates, 2)?;
        assert_eq!(
            kept,
            vec![1, 2],
            "an exact tie must keep the candidate, not occlude it"
        );
        Ok(())
    }

    #[test]
    fn equal_distances_break_by_node() -> Result<()> {
        let vectors = vec![
            (0, "t".to_string(), Vector::new(vec![0.0, 0.0])),
            (1, "t".to_string(), Vector::new(vec![1.0, 0.0])),
            (2, "t".to_string(), Vector::new(vec![0.0, 1.0])),
            (3, "t".to_string(), Vector::new(vec![2.0, 2.0])),
        ];
        let writer = make_writer(vectors);
        let rows = rows_of(&writer.vectors);
        let builder = GraphBuilder::new(&writer.index_config, &rows);
        let base = Vector::new(vec![0.0, 0.0]);
        let candidates = [2, 1, 3]
            .into_iter()
            .map(|node| candidate_from(&builder, &base, node))
            .collect::<Result<Vec<_>>>()?;
        let kept = builder.select_neighbors(DistanceMetric::Euclidean, &candidates, 2)?;
        assert_eq!(
            kept,
            vec![1, 2],
            "a distance tie must break by ascending node, not input order"
        );
        Ok(())
    }

    #[test]
    fn prune_neighbors_uses_the_heuristic() -> Result<()> {
        // Same geometry as `drops_candidates_occluded_by_a_nearer_one`,
        // reached through `prune_neighbors`'s own distance computation
        // instead of pre-built `Candidate`s.
        let vectors = vec![
            (0, "t".to_string(), Vector::new(vec![0.0, 0.0])),
            (1, "t".to_string(), Vector::new(vec![1.0, 0.0])),
            (2, "t".to_string(), Vector::new(vec![1.2, 0.0])),
            (3, "t".to_string(), Vector::new(vec![1.4, 0.0])),
            (4, "t".to_string(), Vector::new(vec![0.0, 1.5])),
        ];
        let writer = make_writer(vectors);
        let rows = rows_of(&writer.vectors);
        let builder = GraphBuilder::new(&writer.index_config, &rows);
        let kept = builder.prune_neighbors(0, &[1, 2, 3, 4], 3)?;
        assert_eq!(
            kept,
            vec![1, 4],
            "pruning an overflowing back-edge list must diversify, same as select_neighbors"
        );
        Ok(())
    }
}

/// Unit tests for the places that the inner product leaves free and the
/// Euclidean distance fills (Issue #2088): which nodes are picked and in what
/// order, and for which vectors places are filled at all. The recall that
/// this gives is covered by `laurus/tests/vector_dot_product_graph_test.rs`.
#[cfg(test)]
mod neighbor_fill_tests {
    use super::*;
    use crate::vector::index::HnswIndexConfig;

    /// The node whose neighbors are picked.
    const NODE: u32 = 0;
    /// Much longer than the others, which are all nearer to it than to the
    /// node by the inner product.
    const LONG: u32 = 1;

    /// A writer over `vectors`, with doc ids from 0, which are the nodes.
    fn make_writer(metric: DistanceMetric, vectors: &[Vec<f32>]) -> HnswIndexWriter {
        let config = HnswIndexConfig {
            dimension: vectors.first().map_or(2, Vec::len),
            distance_metric: metric,
            ..Default::default()
        };
        let mut writer = HnswIndexWriter::new(config, VectorIndexWriterConfig::default(), "test")
            .expect("writer construction must succeed");
        writer.vectors = (0..)
            .zip(vectors)
            .map(|(id, vector)| (id, "t".to_string(), Vector::new(vector.clone())))
            .collect();
        writer.rebuild_doc_id_map();
        writer
    }

    /// [`NODE`], [`LONG`], and short vectors around the node: 4 is the
    /// nearest by the Euclidean distance, then 2 and 3, and 5 is hidden
    /// behind 4.
    fn one_long_vector() -> Vec<Vec<f32>> {
        vec![
            vec![1.0, 0.0],
            vec![10.0, 0.0],
            vec![0.9, 0.5],
            vec![0.9, -0.5],
            vec![1.4, 0.0],
            vec![1.5, 0.0],
        ]
    }

    fn candidates(
        builder: &GraphBuilder<'_>,
        metric: DistanceMetric,
        nodes: &[u32],
    ) -> Result<Vec<Candidate>> {
        let vector = builder.rows[NODE as usize].values;
        nodes
            .iter()
            .map(|&node| {
                let distance = builder.distance(metric, vector, node)?;
                Ok(Candidate { node, distance })
            })
            .collect()
    }

    /// The neighbors of [`NODE`] out of `nodes`, as when it is inserted.
    fn pick(builder: &GraphBuilder<'_>, nodes: &[u32], cap: usize) -> Result<Vec<u32>> {
        let by_index = candidates(builder, builder.index_config.distance_metric, nodes)?;
        builder.pick_neighbors(&by_index, cap, |metric| candidates(builder, metric, nodes))
    }

    #[test]
    fn free_places_are_filled_by_the_euclidean_distance() -> Result<()> {
        let writer = make_writer(DistanceMetric::DotProduct, &one_long_vector());
        let rows = rows_of(&writer.vectors);
        let mut builder = GraphBuilder::new(&writer.index_config, &rows);
        let nodes = [1, 2, 3, 4, 5];
        assert_eq!(pick(&builder, &nodes, 4)?, vec![LONG, 4, 2, 3]);
        assert_eq!(
            pick(&builder, &nodes, 3)?,
            vec![LONG, 4, 2],
            "filling must stop at the cap, and not take the place of the long vector"
        );

        builder.fill_metric = None;
        assert_eq!(
            pick(&builder, &nodes, 4)?,
            vec![LONG],
            "the inner product alone must leave places free here"
        );
        Ok(())
    }

    #[test]
    fn a_neighbor_by_both_metrics_is_picked_once() -> Result<()> {
        // By the inner product, 1 hides all the others. By the Euclidean
        // distance, it is the nearest one, and 4 is hidden behind 2.
        let vectors = [[1.0, 0.0], [2.0, 0.0], [0.5, 1.5], [0.5, -1.5], [0.4, 1.6]];
        let writer = make_writer(DistanceMetric::DotProduct, &vectors.map(Vec::from));
        let rows = rows_of(&writer.vectors);
        let builder = GraphBuilder::new(&writer.index_config, &rows);
        assert_eq!(pick(&builder, &[1, 2, 3, 4], 3)?, vec![1, 2, 3]);
        Ok(())
    }

    #[test]
    fn pruning_fills_free_places_in_the_same_way() -> Result<()> {
        let writer = make_writer(DistanceMetric::DotProduct, &one_long_vector());
        let rows = rows_of(&writer.vectors);
        let builder = GraphBuilder::new(&writer.index_config, &rows);
        let kept = builder.prune_neighbors(NODE, &[5, 4, 3, 2, 1], 4)?;
        assert_eq!(kept, vec![LONG, 4, 2, 3]);
        Ok(())
    }

    #[test]
    fn nothing_is_searched_for_when_no_place_is_free() -> Result<()> {
        let writer = make_writer(DistanceMetric::DotProduct, &one_long_vector());
        let rows = rows_of(&writer.vectors);
        let builder = GraphBuilder::new(&writer.index_config, &rows);
        assert_eq!(builder.fill_metric, Some(DistanceMetric::Euclidean));
        // As many candidates as places are all kept.
        let by_index = candidates(&builder, DistanceMetric::DotProduct, &[1, 2])?;
        let picked = builder.pick_neighbors(&by_index, 2, |_| {
            panic!("a search for places that are not free")
        })?;
        assert_eq!(picked, vec![LONG, 2]);
        Ok(())
    }

    #[test]
    fn an_error_of_the_second_search_is_returned() -> Result<()> {
        let writer = make_writer(DistanceMetric::DotProduct, &one_long_vector());
        let rows = rows_of(&writer.vectors);
        let builder = GraphBuilder::new(&writer.index_config, &rows);
        let by_index = candidates(&builder, DistanceMetric::DotProduct, &[1, 2, 3])?;
        let error = builder
            .pick_neighbors(&by_index, 2, |_| Err(LaurusError::internal("no search")))
            .expect_err("the error must not be dropped");
        assert!(error.to_string().contains("no search"), "{error}");
        Ok(())
    }

    #[test]
    fn only_the_inner_product_of_uneven_lengths_leaves_places_to_fill() {
        let uneven = one_long_vector();
        let equal = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.6, -0.8]];
        for metric in [
            DistanceMetric::Cosine,
            DistanceMetric::Angular,
            DistanceMetric::DotProduct,
            DistanceMetric::Euclidean,
            DistanceMetric::Manhattan,
        ] {
            let expected =
                (metric == DistanceMetric::DotProduct).then_some(DistanceMetric::Euclidean);
            for (vectors, expected) in [(&uneven, expected), (&equal, None)] {
                let writer = make_writer(metric, vectors);
                let rows = rows_of(&writer.vectors);
                let fill_metric = GraphBuilder::new(&writer.index_config, &rows).fill_metric;
                assert_eq!(fill_metric, expected, "{metric:?}");
            }
        }
    }

    #[test]
    fn nearly_equal_lengths_count_as_equal() {
        for (name, lengths, uneven) in [
            ("no vector", vec![], false),
            ("one vector", vec![3.0], false),
            ("all zero", vec![0.0, 0.0], false),
            ("one zero", vec![0.0, 1.0], true),
            // What int8 leaves of normalized vectors.
            ("rounded", vec![0.996, 1.004, 1.0], false),
            ("within the tolerance", vec![100.0, 101.9], false),
            ("beyond the tolerance", vec![100.0, 102.1], true),
            ("beyond it, longest first", vec![102.1, 100.0], true),
        ] {
            let vectors: Vec<Vec<f32>> = lengths.iter().map(|&x| vec![0.0, x]).collect();
            let writer = make_writer(DistanceMetric::DotProduct, &vectors);
            let rows = rows_of(&writer.vectors);
            let builder = GraphBuilder::new(&writer.index_config, &rows);
            assert_eq!(builder.fill_metric.is_some(), uneven, "{name}");
        }
    }
}

#[cfg(test)]
mod insertion_order_tests {
    use super::*;

    /// The order of the first `count` nodes, every tenth of which is on an
    /// upper layer. The doc id of a node is not the node.
    fn order(count: u32) -> Vec<u32> {
        let is_upper = |node| node % 10 == 3;
        insertion_order(0..count, is_upper, |node| 7_000 + 3 * u64::from(node))
    }

    #[test]
    fn nodes_of_the_upper_layers_come_first_and_scattered() {
        let order = order(1000);
        let (upper, others) = order.split_at(100);
        assert!(upper.iter().all(|node| node % 10 == 3), "{upper:?}");
        // In the order of the nodes, a tenth of them has a tenth of the nodes.
        for part in upper.chunks(10) {
            let (min, max) = (part.iter().min().unwrap(), part.iter().max().unwrap());
            assert!(max - min > 300, "not scattered: {part:?}");
        }
        assert!(
            others.is_sorted(),
            "the others are in the order of the nodes"
        );
    }

    #[test]
    fn every_node_comes_once() {
        for count in [0, 1, 4, 1000] {
            let mut order = order(count);
            order.sort_unstable();
            assert_eq!(order, (0..count).collect::<Vec<u32>>());
        }
    }

    /// Builds of the same nodes insert them in the same order (Issue #841).
    #[test]
    fn the_order_is_the_same_every_time() {
        assert_eq!(order(1000), order(1000));
    }

    /// The nodes are scattered by their doc ids, not by their numbers, which
    /// depend on the other documents of the segment.
    #[test]
    fn the_order_goes_by_the_doc_ids() {
        let doc_ids_in_order = |doc_ids: &[u64]| -> Vec<u64> {
            let doc_id = |node: u32| doc_ids[node as usize];
            let order = insertion_order(0..doc_ids.len() as u32, |_| true, doc_id);
            order.into_iter().map(doc_id).collect()
        };
        let all: Vec<u64> = (0..600).collect();
        let even: Vec<u64> = (0..600).step_by(2).collect();
        let mut expected = doc_ids_in_order(&all);
        expected.retain(|doc_id| doc_id.is_multiple_of(2));
        assert_eq!(doc_ids_in_order(&even), expected);
    }
}

/// Issue #2103: the nodes of a graph are the ranks of its documents, so they
/// change when documents are added between them.
#[cfg(test)]
mod start_tests {
    use super::*;

    fn config() -> HnswIndexConfig {
        HnswIndexConfig {
            dimension: 2,
            m: 4,
            ef_construction: 16,
            distance_metric: DistanceMetric::Euclidean,
            ..Default::default()
        }
    }

    /// The vectors of `doc_ids`, on a spiral.
    fn values(doc_ids: &[u64]) -> Vec<[f32; 2]> {
        let point = |&doc_id: &u64| {
            let angle = doc_id as f32 / 10.0;
            [angle * angle.cos(), angle * angle.sin()]
        };
        doc_ids.iter().map(point).collect()
    }

    fn rows<'a>(doc_ids: &[u64], values: &'a [[f32; 2]]) -> Vec<Row<'a>> {
        let row = |(&doc_id, values): (&u64, &'a [f32; 2])| Row {
            doc_id,
            field: "v",
            values,
        };
        doc_ids.iter().zip(values).map(row).collect()
    }

    fn built(doc_ids: &[u64]) -> BuiltGraph {
        let (config, values) = (config(), values(doc_ids));
        let rows = rows(doc_ids, &values);
        BuiltGraph {
            doc_ids: doc_ids.to_vec(),
            graph: GraphBuilder::new(&config, &rows).build(None).unwrap(),
        }
    }

    /// The doc ids of the neighbors of each document, layer by layer.
    fn neighbors(graph: &BuildGraph, doc_ids: &[u64]) -> HashMap<u64, Vec<Vec<u64>>> {
        let of_node = |(node, &doc_id): (u32, &u64)| {
            let mut buffer = Vec::new();
            let layers = (0..graph.layer_count(node)).map(|layer| {
                graph.copy_neighbors_into(node, layer, &mut buffer);
                buffer.iter().map(|&n| doc_ids[n as usize]).collect()
            });
            (doc_id, layers.collect())
        };
        (0..).zip(doc_ids).map(of_node).collect()
    }

    #[test]
    fn nodes_keep_their_neighbors_when_documents_come_between_them() {
        let old_ids: Vec<u64> = (1..=100).map(|i| i * 3).collect();
        let all_ids: Vec<u64> = (0..=310).collect();
        let old = built(&old_ids);
        let old_entry = old_ids[old.graph.entry_point.unwrap() as usize];
        let old_max_layer = old.graph.max_layer();
        let old_neighbors = neighbors(&old.graph, &old_ids);
        assert!(old_max_layer > 0);

        let (config, values) = (config(), values(&all_ids));
        let rows = rows(&all_ids, &values);
        let start = GraphBuilder::new(&config, &rows).start(Some(old)).unwrap();

        // The node of a document is its doc id here.
        let started = neighbors(&start.graph, &all_ids);
        for &doc_id in &all_ids {
            let is_old = old_ids.contains(&doc_id);
            assert_eq!(start.graph.is_linked(doc_id as u32), is_old, "{doc_id}");
            if is_old {
                assert_eq!(started[&doc_id], old_neighbors[&doc_id], "{doc_id}");
            } else {
                assert!(started[&doc_id].iter().all(Vec::is_empty), "{doc_id}");
            }
        }
        let mut new_nodes = start.new_nodes;
        new_nodes.sort_unstable();
        let mut expected: Vec<u32> = (0..=310).collect();
        expected.retain(|&node| !old_ids.contains(&u64::from(node)));
        assert_eq!(new_nodes, expected);

        assert_eq!(start.search_start, Some(old_entry as u32));
        assert_eq!(start.entry_point, start.promoted.or(start.search_start));
        assert_eq!(
            start.promoted.is_some(),
            start.graph.max_layer() > old_max_layer
        );
    }

    /// Issue #872: a new node that is above all of the old ones is the entry
    /// point, and a search of the build begins at the old one until then.
    #[test]
    fn a_new_node_above_the_others_is_promoted() {
        let all_ids: Vec<u64> = (0..2000).collect();
        let (config, values) = (config(), values(&all_ids));
        let rows = rows(&all_ids, &values);
        let builder = GraphBuilder::new(&config, &rows);
        let fresh = builder.start(None).unwrap();
        assert_eq!(fresh.promoted, None);
        assert_eq!(fresh.entry_point, fresh.search_start);
        let top_node = fresh.entry_point.unwrap();
        let top_layers = fresh.graph.max_layer() + 1;
        assert_eq!(fresh.graph.layer_count(top_node), top_layers);

        let below = |&doc_id: &u64| fresh.graph.layer_count(doc_id as u32) < top_layers;
        let old_ids: Vec<u64> = all_ids.iter().copied().filter(below).take(200).collect();
        let old = built(&old_ids);
        let old_entry = old_ids[old.graph.entry_point.unwrap() as usize];
        let start = builder.start(Some(old)).unwrap();
        assert_eq!(start.promoted, Some(top_node));
        assert_eq!(start.entry_point, Some(top_node));
        assert_eq!(start.search_start, Some(old_entry as u32));
    }

    /// A search of the lowest layer reaches every document in the end.
    #[test]
    fn every_document_is_reachable_after_documents_come_between_them() {
        let old_ids: Vec<u64> = (0..100).map(|i| i * 7).collect();
        let all_ids: Vec<u64> = (0..700).collect();
        let (config, values) = (config(), values(&all_ids));
        let rows = rows(&all_ids, &values);
        let builder = GraphBuilder::new(&config, &rows);
        for existing in [None, Some(built(&old_ids))] {
            let graph = builder.build(existing).unwrap();
            let neighbors = neighbors(&graph, &all_ids);
            let mut found = vec![u64::from(graph.entry_point.unwrap())];
            let mut at = 0;
            while at < found.len() {
                for neighbor in &neighbors[&found[at]][0] {
                    if !found.contains(neighbor) {
                        found.push(*neighbor);
                    }
                }
                at += 1;
            }
            found.sort_unstable();
            assert_eq!(found, all_ids);
        }
    }

    #[test]
    fn a_graph_of_documents_without_a_vector_is_an_error() {
        let old_ids: Vec<u64> = (0..50).collect();
        for missing in [0, 20, 49] {
            let doc_ids: Vec<u64> = (0..80).filter(|&doc_id| doc_id != missing).collect();
            let (config, values) = (config(), values(&doc_ids));
            let rows = rows(&doc_ids, &values);
            let result = GraphBuilder::new(&config, &rows).build(Some(built(&old_ids)));
            let error = result.unwrap_err().to_string();
            let expected = format!("Doc ID {missing} of the HNSW graph has no vector");
            assert!(error.contains(&expected), "{error}");
        }
    }

    #[test]
    fn rows_are_put_in_order_and_the_last_one_of_a_document_stays() {
        let values: Vec<[f32; 2]> = (0..5).map(|i| [i as f32, 0.0]).collect();
        for (doc_ids, expected) in [
            (
                [1, 2, 3, 4, 5],
                vec![(1, 0), (2, 1), (3, 2), (4, 3), (5, 4)],
            ),
            ([1, 1, 2, 2, 2], vec![(1, 1), (2, 4)]),
            ([9, 4, 9, 4, 1], vec![(1, 4), (4, 3), (9, 2)]),
        ] {
            let unique = unique_rows(rows(&doc_ids, &values));
            let unique = unique.iter().map(|row| (row.doc_id, row.values[0] as i32));
            assert_eq!(unique.collect::<Vec<_>>(), expected);
        }
        assert!(unique_rows(Vec::new()).is_empty());
    }
}

/// Unit tests for the graph that `load` reads from a segment, to add vectors
/// to it. A segment has a checksum, so these are errors that only a file
/// without one (Issue #786), or a writer with a bug, can cause.
#[cfg(test)]
mod load_graph_tests {
    use super::*;
    use crate::storage::memory::MemoryStorage;

    /// Read `words`, the block after its `has_graph` byte, as the graph of a
    /// segment of `doc_ids`.
    fn load(words: &[u32], doc_ids: &[u64]) -> Result<BuiltGraph> {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let storage = MemoryStorage::new(Default::default());
        let mut output = storage.create_output("graph").unwrap();
        std::io::Write::write_all(&mut output, &bytes).unwrap();
        output.close().unwrap();
        let mut input = storage.open_input("graph").unwrap();
        let vector = |&doc_id: &u64| (doc_id, "v".to_string(), Vector::new(vec![0.0]));
        let vectors: Vec<_> = doc_ids.iter().map(vector).collect();
        HnswIndexWriter::load_graph_block_v2(input.as_mut(), bytes.len() as u64, &vectors)
    }

    #[test]
    fn a_graph_is_read_with_the_nodes_of_the_file() {
        // The entry point, the highest layer, the number of nodes, then each
        // node: its layers, and the length and the neighbors of each list.
        let words = [1, 1, 3, 1, 1, 1, 2, 2, 0, 2, 0, 1, 1, 1];
        // A document can have more than one record.
        let built = load(&words, &[4, 7, 7, 9]).unwrap();
        assert_eq!(built.doc_ids, [4, 7, 9]);
        let graph = built.graph;
        assert_eq!((graph.entry_point, graph.max_layer()), (Some(1), 1));
        let mut neighbors = Vec::new();
        for (node, lists) in [
            (0, vec![vec![1]]),
            (1, vec![vec![0, 2], vec![]]),
            (2, vec![vec![1]]),
        ] {
            assert_eq!(graph.layer_count(node), lists.len(), "{node}");
            assert!(graph.is_linked(node), "{node}");
            for (layer, expected) in lists.iter().enumerate() {
                graph.copy_neighbors_into(node, layer, &mut neighbors);
                assert_eq!(&neighbors, expected, "{node} {layer}");
            }
        }
        let empty = load(&[u32::MAX, 0, 0], &[]).unwrap();
        assert_eq!(
            (empty.graph.entry_point, empty.graph.node_count()),
            (None, 0)
        );
    }

    #[test]
    fn a_corrupt_graph_is_an_error() {
        let doc_ids = [4, 7];
        load(&[0, 0, 2, 1, 1, 1, 1, 1, 0], &doc_ids).unwrap();
        for (name, words, doc_ids, expected) in [
            (
                "entry point",
                vec![2, 0, 2, 1, 0, 1, 0],
                &doc_ids[..],
                "ordinal 2 out of range",
            ),
            (
                "neighbor",
                vec![0, 0, 2, 1, 1, 2, 1, 0],
                &doc_ids,
                "ordinal 2 out of range",
            ),
            (
                "nodes",
                vec![0, 0, 3, 1, 0, 1, 0, 1, 0],
                &doc_ids,
                "node_count 3 does not match",
            ),
            (
                "layers",
                vec![0, 0, 2, u32::MAX, 0],
                &doc_ids,
                "hnsw layer_count",
            ),
            (
                "neighbors",
                vec![0, 0, 2, 1, u32::MAX, 0],
                &doc_ids,
                "hnsw neighbor_count",
            ),
            (
                "records",
                vec![0, 0, 2, 1, 0, 1, 0],
                &[7, 4],
                "record doc ids not sorted",
            ),
        ] {
            let error = load(&words, doc_ids).unwrap_err().to_string();
            assert!(error.contains(expected), "{name}: {error}");
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod par_for_each_in_order_tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    fn pool(threads: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("failed to build a rayon pool")
    }

    /// Run `par_for_each_in_order` on `pool` and return `(thread, id)` for
    /// every call, in call order.
    fn record_calls(pool: &rayon::ThreadPool, ids: &[u32], batch: usize) -> Vec<(usize, u32)> {
        let calls = Mutex::new(Vec::new());
        pool.install(|| {
            par_for_each_in_order(ids, batch, |id| {
                let thread = rayon::current_thread_index().expect("must run on the pool");
                calls.lock().unwrap().push((thread, id));
                Ok(())
            })
        })
        .expect("no call fails");
        calls.into_inner().unwrap()
    }

    #[test]
    fn processes_every_id_exactly_once() {
        let pool = pool(4);
        for n in [0u32, 1, 15, 16, 17, 1000] {
            let ids: Vec<u32> = (0..n).collect();
            let mut seen: Vec<u32> = record_calls(&pool, &ids, 16)
                .into_iter()
                .map(|(_, id)| id)
                .collect();
            seen.sort_unstable();
            assert_eq!(seen, ids, "n = {n}");
        }
    }

    #[test]
    fn single_thread_pool_runs_in_input_order() {
        // Deliberately not sorted: the order must be the input order.
        let ids: Vec<u32> = (0..100).rev().chain(200..250).collect();
        let seen: Vec<u32> = record_calls(&pool(1), &ids, 16)
            .into_iter()
            .map(|(_, id)| id)
            .collect();
        assert_eq!(seen, ids);
    }

    #[test]
    fn each_batch_runs_on_one_thread_in_input_order() {
        let batch = 16;
        let ids: Vec<u32> = (0..1000).collect();
        let calls = record_calls(&pool(4), &ids, batch);
        for chunk in ids.chunks(batch) {
            let in_chunk: Vec<(usize, u32)> = calls
                .iter()
                .copied()
                .filter(|(_, id)| chunk.contains(id))
                .collect();
            let thread = in_chunk[0].0;
            assert!(
                in_chunk.iter().all(|&(t, _)| t == thread),
                "batch starting at {} must run on one thread: {in_chunk:?}",
                chunk[0],
            );
            let order: Vec<u32> = in_chunk.iter().map(|&(_, id)| id).collect();
            assert_eq!(
                order, chunk,
                "batch starting at {} must run in order",
                chunk[0]
            );
        }
    }

    #[test]
    fn error_stops_the_iteration() {
        let ids: Vec<u32> = (0..10_000).collect();
        let fail_at = 20;
        let calls = AtomicUsize::new(0);
        let result = pool(1).install(|| {
            par_for_each_in_order(&ids, 16, |id| {
                calls.fetch_add(1, AtomicOrdering::Relaxed);
                if id == fail_at {
                    Err(LaurusError::internal("injected failure"))
                } else {
                    Ok(())
                }
            })
        });
        assert!(result.is_err(), "the error must propagate");
        assert_eq!(
            calls.load(AtomicOrdering::Relaxed),
            fail_at as usize + 1,
            "no id after the failing one may be processed"
        );
    }

    #[test]
    fn error_propagates_from_a_multi_thread_pool() {
        let ids: Vec<u32> = (0..10_000).collect();
        let result = pool(4).install(|| {
            par_for_each_in_order(&ids, 16, |id| {
                if id == 5_000 {
                    Err(LaurusError::internal("injected failure"))
                } else {
                    Ok(())
                }
            })
        });
        assert!(result.is_err(), "the error must propagate");
    }
}

#[cfg(test)]
mod buffer_tests {
    use super::*;
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
    use crate::vector::core::distance::DistanceMetric;
    use crate::vector::index::HnswIndexConfig;

    fn config() -> HnswIndexConfig {
        HnswIndexConfig {
            dimension: 2,
            m: 4,
            ef_construction: 8,
            normalize_vectors: false,
            distance_metric: DistanceMetric::Euclidean,
            ..Default::default()
        }
    }

    fn writer_with(writer_config: VectorIndexWriterConfig) -> HnswIndexWriter {
        HnswIndexWriter::new(config(), writer_config, "test").unwrap()
    }

    fn writer() -> HnswIndexWriter {
        writer_with(VectorIndexWriterConfig::default())
    }

    fn vector(doc_id: u64, x: f32) -> (u64, String, Vector) {
        (doc_id, "v".to_string(), Vector::new(vec![x, 1.0]))
    }

    /// (doc id, first component) of every buffered vector, in buffer order.
    fn buffered(writer: &HnswIndexWriter) -> Vec<(u64, f32)> {
        writer
            .vectors
            .iter()
            .map(|(id, _, v)| (*id, v.data[0]))
            .collect()
    }

    fn ids(writer: &HnswIndexWriter) -> Vec<u64> {
        writer.vectors.iter().map(|(id, _, _)| *id).collect()
    }

    /// `doc_id_map` must equal the map `rebuild_doc_id_map` would build.
    fn assert_map_in_step(writer: &HnswIndexWriter) {
        let expected: HashMap<u64, usize> = writer
            .vectors
            .iter()
            .enumerate()
            .map(|(idx, (id, _, _))| (*id, idx))
            .collect();
        assert_eq!(writer.doc_id_map, expected);
    }

    /// Deleting a document moves the ones after it; a later overwrite must
    /// land in the moved slot, not the old one.
    #[test]
    fn overwrite_after_deleting_an_earlier_vector_lands_in_its_slot() {
        let mut writer = writer();
        writer
            .add_vectors(vec![vector(1, 1.0), vector(2, 2.0), vector(3, 3.0)])
            .unwrap();
        writer.delete_document(1).unwrap();
        assert_map_in_step(&writer);
        writer.add_vectors(vec![vector(3, 30.0)]).unwrap();
        assert_eq!(buffered(&writer), vec![(2, 2.0), (3, 30.0)]);
        assert_map_in_step(&writer);
    }

    #[test]
    fn a_repeated_id_overwrites_within_and_across_calls() {
        let mut writer = writer();
        writer
            .add_vectors(vec![vector(1, 1.0), vector(2, 2.0), vector(1, 10.0)])
            .unwrap();
        assert_eq!(buffered(&writer), vec![(1, 10.0), (2, 2.0)]);
        writer.add_vectors(vec![vector(2, 20.0)]).unwrap();
        assert_eq!(buffered(&writer), vec![(1, 10.0), (2, 20.0)]);
        assert_map_in_step(&writer);
    }

    #[test]
    fn overwrite_and_delete_after_build() {
        let mut writer = writer();
        writer.build(vec![vector(1, 1.0), vector(2, 2.0)]).unwrap();
        writer.add_vectors(vec![vector(2, 20.0)]).unwrap();
        assert_eq!(buffered(&writer), vec![(1, 1.0), (2, 20.0)]);
        writer.delete_document(1).unwrap();
        assert_eq!(buffered(&writer), vec![(2, 20.0)]);
        assert_map_in_step(&writer);
    }

    #[test]
    fn overwrite_and_delete_after_load() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut writer = HnswIndexWriter::with_storage(
            config(),
            VectorIndexWriterConfig::default(),
            "test",
            storage.clone(),
        )
        .unwrap();
        writer
            .add_vectors(vec![vector(1, 1.0), vector(2, 2.0), vector(3, 3.0)])
            .unwrap();
        writer.finalize().unwrap();
        writer.write().unwrap();

        let mut loaded = HnswIndexWriter::load(
            config(),
            VectorIndexWriterConfig::default(),
            storage,
            "test",
        )
        .unwrap();
        assert_map_in_step(&loaded);
        loaded.add_vectors(vec![vector(2, 20.0)]).unwrap();
        assert_eq!(ids(&loaded), vec![1, 2, 3]);
        assert_map_in_step(&loaded);
        loaded.delete_document(2).unwrap();
        assert_eq!(ids(&loaded), vec![1, 3]);
        assert_map_in_step(&loaded);
    }

    #[test]
    fn next_vector_id_stays_above_every_id_seen() {
        let mut writer = writer();
        writer.add_vectors(vec![vector(5, 5.0)]).unwrap();
        assert_eq!(writer.next_vector_id(), 6);
        writer.add_vectors(vec![vector(1, 1.0)]).unwrap();
        assert_eq!(writer.next_vector_id(), 6);
        writer.delete_document(5).unwrap();
        writer.add_vectors(vec![vector(2, 2.0)]).unwrap();
        assert_eq!(writer.next_vector_id(), 6);
        writer.rollback().unwrap();
        writer.add_vectors(vec![vector(3, 3.0)]).unwrap();
        assert_eq!(writer.next_vector_id(), 4);
    }

    /// The store deletes before every add, almost always with an id the
    /// buffer does not hold: that must neither drop the built graph nor
    /// leave the writer looking finalized.
    #[test]
    fn deleting_an_unbuffered_id_keeps_the_graph() {
        let mut writer = writer();
        writer
            .add_vectors(vec![vector(1, 1.0), vector(2, 2.0), vector(3, 3.0)])
            .unwrap();
        writer.finalize().unwrap();
        assert!(writer.graph.is_some());
        writer.delete_document(99).unwrap();
        assert!(writer.graph.is_some());
        assert!(writer.has_pending_changes());
        assert_eq!(ids(&writer), vec![1, 2, 3]);
    }

    /// `add_vectors` buffers the vectors before it checks the memory limit,
    /// so a vector stays buffered after the error and a delete must still
    /// find it.
    #[test]
    fn delete_removes_a_vector_buffered_before_a_memory_limit_error() {
        let mut writer = writer_with(VectorIndexWriterConfig {
            memory_limit: Some(1),
            ..Default::default()
        });
        assert!(writer.add_vectors(vec![vector(1, 1.0)]).is_err());
        assert!(writer.contains_doc(1));
        writer.delete_document(1).unwrap();
        assert!(writer.vectors.is_empty());
        assert_map_in_step(&writer);
    }
}

/// Issue #1491: the writer refuses a product quantizer whose
/// `subvector_count` does not fit the dimension when it is created, and
/// when it writes a segment of any size, including the ones written as
/// Scalar8Bit below the training threshold and the empty ones.
#[cfg(test)]
mod subvector_count_tests {
    use super::*;
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
    use crate::vector::core::distance::DistanceMetric;
    use crate::vector::core::quantization::QuantizationMethod;
    use crate::vector::index::HnswIndexConfig;

    const DIM: usize = 4;

    fn config(quantization_method: QuantizationMethod) -> HnswIndexConfig {
        HnswIndexConfig {
            dimension: DIM,
            m: 4,
            ef_construction: 8,
            normalize_vectors: false,
            distance_metric: DistanceMetric::Euclidean,
            quantization_method,
            ..Default::default()
        }
    }

    fn storage() -> Arc<dyn Storage> {
        Arc::new(MemoryStorage::new(MemoryStorageConfig::default()))
    }

    /// Product quantizers the writer cannot encode `DIM`-dimensional
    /// vectors with, each with the reason `dimension_error` gives.
    fn unusable() -> Vec<(QuantizationMethod, &'static str)> {
        [
            (
                QuantizationMethod::ProductQuantization { subvector_count: 0 },
                "subvector_count must be at least 1",
            ),
            (
                QuantizationMethod::ProductQuantization { subvector_count: 3 },
                "subvector_count 3 must divide dimension 4 (got 4 % 3 = 1)",
            ),
            #[cfg(feature = "pq-fastscan")]
            (
                QuantizationMethod::ProductQuantizationFastScan { subvector_count: 0 },
                "subvector_count must be at least 1",
            ),
            #[cfg(feature = "pq-fastscan")]
            (
                QuantizationMethod::ProductQuantizationFastScan { subvector_count: 3 },
                "subvector_count 3 must divide dimension 4 (got 4 % 3 = 1)",
            ),
        ]
        .to_vec()
    }

    fn vector(doc_id: u64) -> (u64, String, Vector) {
        (
            doc_id,
            "v".to_string(),
            Vector::new(vec![1.0, 2.0, 3.0, 4.0]),
        )
    }

    /// The error of a constructor that must fail.
    fn construction_error(result: Result<HnswIndexWriter>) -> LaurusError {
        match result {
            Ok(_) => panic!("the writer was created"),
            Err(e) => e,
        }
    }

    #[test]
    fn every_constructor_rejects_an_unusable_subvector_count() {
        // A segment on disk for `load` to read.
        let storage = storage();
        let mut writer = HnswIndexWriter::with_storage(
            config(QuantizationMethod::Scalar8Bit),
            VectorIndexWriterConfig::default(),
            "seg",
            storage.clone(),
        )
        .unwrap();
        writer.add_vectors(vec![vector(1)]).unwrap();
        writer.finalize().unwrap();
        writer.write().unwrap();

        for (method, reason) in unusable() {
            let expected = format!("Invalid operation: HNSW product quantization {reason}");
            let new = HnswIndexWriter::new(config(method), Default::default(), "new");
            assert_eq!(construction_error(new).to_string(), expected, "{method:?}");
            let fresh = HnswIndexWriter::with_storage(
                config(method),
                Default::default(),
                "fresh",
                self::storage(),
            );
            assert_eq!(
                construction_error(fresh).to_string(),
                expected,
                "{method:?}"
            );
            let load =
                HnswIndexWriter::load(config(method), Default::default(), storage.clone(), "seg");
            assert_eq!(construction_error(load).to_string(), expected, "{method:?}");
        }

        for subvector_count in [1, 2, 4] {
            let method = QuantizationMethod::ProductQuantization { subvector_count };
            assert!(HnswIndexWriter::new(config(method), Default::default(), "new").is_ok());
        }
    }

    /// `write` checks the count itself, so a writer whose config changed
    /// after it was created (only possible here) still cannot write a
    /// segment with it: not one below the training threshold, which is
    /// written as Scalar8Bit, and not an empty one.
    #[test]
    fn write_rejects_an_unusable_subvector_count_at_any_segment_size() {
        for (method, reason) in unusable() {
            for vectors in [vec![], vec![vector(1), vector(2)]] {
                let count = vectors.len();
                let mut writer = HnswIndexWriter::with_storage(
                    config(QuantizationMethod::Scalar8Bit),
                    VectorIndexWriterConfig::default(),
                    "seg",
                    storage(),
                )
                .unwrap();
                writer.index_config.quantization_method = method;
                writer.add_vectors(vectors).unwrap();
                writer.finalize().unwrap();
                let Err(err) = writer.write() else {
                    panic!("{method:?} with {count} vectors was written");
                };
                assert_eq!(
                    err.to_string(),
                    format!("Invalid operation: Product quantization {reason}"),
                    "{method:?} with {count} vectors"
                );
            }
        }
    }
}
