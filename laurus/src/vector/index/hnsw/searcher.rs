//! HNSW vector searcher for approximate search.

use std::sync::Arc;

use crate::engine::interrupt::{Interrupt, Site};
use crate::error::Result;
use crate::vector::core::distance::{DistanceMetric, PreparedQuery};
use crate::vector::core::distance_f16::distance_f16_unchecked;
#[cfg(feature = "pq-fastscan")]
use crate::vector::core::distance_pq_fastscan::PqFastScanQuery;
use crate::vector::core::distance_quantized::{
    PqQuery, QuantizedQuery, distance_pq_adc, distance_quantized,
};
use crate::vector::core::vector::Vector;
use crate::vector::index::f16_storage::{F16HeapRows, F16MappedRows, F16Rows, F16VectorPool};
use crate::vector::index::hnsw::graph::OrdinalHnswGraph;
use crate::vector::index::hnsw::reader::HnswIndexReader;
#[cfg(feature = "pq-fastscan")]
use crate::vector::index::pq_fastscan_avx2::distance_pq_fastscan_block;
#[cfg(feature = "pq-fastscan")]
use crate::vector::index::pq_fastscan_storage::{BLOCK_SIZE, PqFastScanPool};
use crate::vector::index::pq_storage::PqVectorPool;
use crate::vector::index::quantized_storage::{
    HeapRecords, MappedRecords, QuantizedVectorPool, Records,
};
use crate::vector::index::storage::touch_mapped_segment;
use crate::vector::reader::VectorIndexReader;
use crate::vector::search::searcher::VectorIndexSearcher;
use crate::vector::search::searcher::{
    VectorIndexQuery, VectorIndexQueryResult, VectorIndexQueryResults,
};
use bit_vec::BitVec;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

/// How many nodes an HNSW walk takes from its frontier between two checks
/// of the thread's current interrupt (Issue #1965).
const HNSW_CHECK_INTERVAL: u64 = 256;

/// How many nodes a walk may visit whatever that costs, as a multiple of
/// `ef_search` (Issues #645 and #2138).
///
/// [`visit_limit`] lets a walk cost as much as scoring the documents
/// directly. In a small segment, and in a search that leaves out nothing but
/// deletions, that is little more than what a walk takes that ends by itself,
/// or less: without this, it would be cut just before its end.
const MIN_VISIT_FACTOR: usize = 16;

/// How many nodes a walk visits until it ends by itself, as a multiple of
/// `ef * nodes / allowed * (allowed / ef)^(1/4)`, where it keeps `ef`
/// candidates (Issue #2138).
///
/// Measured as [`WALK_NODE_BYTES`] is, in segments of 10,000 to 1,000,000 and
/// with filters that allow 1% to 100% of them: 1.3 to 5. Without the root, the
/// multiple would be 2 to 24, since a walk gets longer, the more documents
/// there are to choose each candidate from.
const VISITS_PER_CANDIDATE: f64 = 2.0;

/// What a filtered walk spends on each node besides reading its row, as a
/// number of bytes that scoring rows directly reads in the same time (Issue
/// #2123): the neighbour lists, the marks of the visited nodes and the heaps.
///
/// Measured with [`scores_directly`] over SIFT, GloVe, GIST and NYTimes, in
/// segments of 10,000 to 1,000,000 vectors, quantized to 8 bits, to Float16
/// and by product, with an `ef_search` of 50, 100 and 400.
const WALK_NODE_BYTES: f64 = 384.0;

/// How many rows [`HnswSearcher::score_allowed`] fetches ahead of scoring
/// them.
const SCORE_AHEAD: usize = 16;

/// How many documents [`sampled_count`] looks at (Issue #2138). Enough to tell
/// a twentieth of the documents from a fifth, and few enough to take no time
/// beside a walk.
const SAMPLES: u64 = 64;

/// About how many of the documents of a segment a search may return, from a
/// sample of them (Issue #2138).
///
/// For where they cannot be counted: where the ids have gaps, the filter and
/// the deletions may be about documents that this segment does not hold.
///
/// # Arguments
///
/// * `doc_ids` - The ids of the documents, in ascending order.
/// * `returns` - Whether the search may return a document.
///
/// # Returns
///
/// The estimate: at least 1, since the sample can miss what there is, and at
/// most the number of documents.
fn sampled_count(doc_ids: &[u64], returns: impl Fn(u64) -> bool) -> u64 {
    let docs = doc_ids.len() as u64;
    // One document of each of as many equal parts. Its place in the part
    // varies, since what a search may return can be as regular as the parts.
    let sample = |part: u64| {
        let place = part.wrapping_mul(0x9E37_79B9_7F4A_7C15) % docs;
        doc_ids[((part * docs + place) / SAMPLES) as usize]
    };
    let count = (0..SAMPLES).filter(|&part| returns(sample(part))).count();
    ((count as u64 + 1) * docs).div_ceil(SAMPLES).min(docs)
}

/// Whether scoring the allowed documents of a segment costs no more than
/// walking its graph to find the nearest of them (Issue #2123).
///
/// Scoring reads the row of each allowed document. The walk reads rows too,
/// but of more nodes than it may return: to find the nearest `ef` allowed
/// ones, where one node in `nodes / allowed` is, it visits several times
/// `ef * nodes / allowed` (see [`VISITS_PER_CANDIDATE`]). Scoring is exact, so
/// that wherever this draws the line, the recall is no lower.
///
/// Where the allowed documents are far from the query, the walk turns out to
/// be longer than expected, until [`visit_limit`] ends it, and the search pays
/// for both ways. The more documents are left out, the further away the others
/// can be. So the expected visits count twice where at most a quarter of the
/// documents is allowed, and once where at least three quarters are: there,
/// the walk ends as expected, and with all cores busy, it is scoring that
/// takes longer than it does alone.
///
/// # Arguments
///
/// * `allowed` - About how many documents the search may return.
/// * `nodes` - The nodes of the graph.
/// * `ef` - How many candidates the walk keeps.
/// * `row_bytes` - The size of a stored vector.
fn scores_directly(allowed: u64, nodes: usize, ef: usize, row_bytes: usize) -> bool {
    if allowed <= ef as u64 {
        return true;
    }
    let (allowed, ef, row_bytes) = (allowed as f64, ef as f64, row_bytes as f64);
    let nodes = nodes as f64;
    let visits = VISITS_PER_CANDIDATE * ef * nodes / allowed * (allowed / ef).sqrt().sqrt();
    let risk = (2.5 - 2.0 * allowed / nodes).clamp(1.0, 2.0);
    allowed * row_bytes <= (visits * risk).min(nodes) * (row_bytes + WALK_NODE_BYTES)
}

/// How many nodes a walk may visit before the allowed documents are scored
/// directly instead (Issue #2138).
///
/// As many as cost what scoring does, so that a search takes at most about
/// twice as long as if it had scored them from the start (three times or more
/// with product quantization, whose codes count as `f32` rows here), but no
/// fewer than `ef * MIN_VISIT_FACTOR`, which is more in a small segment. The
/// limit bounds the time of a search and not its recall, which `ef` alone
/// decides: a search that reaches the limit is exact.
///
/// Not clamped to the number of nodes: a walk visits each of them once, so a
/// limit above that is never reached, and the walk ends by itself.
///
/// # Arguments
///
/// * `allowed` - About how many documents the search may return.
/// * `ef` - How many candidates the walk keeps.
/// * `row_bytes` - The size of a stored vector.
fn visit_limit(allowed: u64, ef: usize, row_bytes: usize) -> usize {
    let row_bytes = row_bytes as f64;
    let as_scoring = allowed as f64 * row_bytes / (row_bytes + WALK_NODE_BYTES);
    ef.saturating_mul(MIN_VISIT_FACTOR).max(as_scoring as usize)
}

/// What a walk leaves that reached its [`visit_limit`], for the direct scoring
/// that follows.
struct Walked<'a> {
    /// The nearest of the visited documents that the search may return.
    found: BinaryHeap<ResultCandidate>,
    /// The visited nodes, by ordinal.
    visited: &'a BitVec,
}

/// Per-search state for the quantized hot path (Issue #481 Stage 1 +
/// Stage 3).
///
/// Built once at the start of `search_graph` when the reader exposes a
/// pool: a [`QuantizedVectorPool`] (Stage 1, int8), a [`PqVectorPool`]
/// (Stage 3, PQ codes + codebook) or an [`F16VectorPool`] (#623).
/// Threaded through `calc_dist_ord` so each per-candidate call is a read of
/// the row by its position plus a quantized distance kernel call — no hash
/// probe, no per-call allocation, no `String` clone.
///
/// The int8 and Float16 rows are borrowed from the reader's pool for the
/// search (`'a`), and whether they sit on the heap or in the mapped file
/// is resolved here, once, as separate variants (Issue #1463): a
/// candidate lookup then takes no second branch on the storage kind, and
/// the mapped variants hold the file slice instead of fetching it per
/// candidate.
enum QuantizedSearchCtx<'a> {
    /// Stage 1: int8 rows on the heap (`Eager` loading).
    Scalar8BitHeap {
        /// The query, prepared once per search for the reader's metric via
        /// [`QuantizedQuery::prepare`].
        prepared: QuantizedQuery,
        /// The pool's padded rows and meta arrays.
        rows: HeapRecords<'a>,
    },
    /// Stage 1: int8 rows read in place from the mapped segment (`Lazy`
    /// loading, Issue #1463).
    Scalar8BitMapped {
        /// See [`Self::Scalar8BitHeap`].
        prepared: QuantizedQuery,
        /// The pool's stored records in the mapped file.
        rows: MappedRecords<'a>,
    },
    /// Stage 3: PQ ADC hot path.
    Pq {
        /// Per-query LUT (M × K floats) prepared once per search via
        /// [`PqQuery::prepare`].
        prepared: PqQuery,
        /// The reader's in-memory PQ pool (codes + codebook + index).
        pool: Arc<PqVectorPool>,
        /// Distance metric, cached for the hot loop.
        metric: DistanceMetric,
    },
    /// PQ FastScan hot path (Issue #695 / #702, experimental).
    ///
    /// The kernel computes 32 distances per call via
    /// [`distance_pq_fastscan_block`] (AVX2 / NEON / scalar dispatch),
    /// so `distance()` evaluates one block and returns the in-block
    /// offset. For dense HNSW search this wastes 31/32 of the block
    /// computation, but it keeps the per-doc interface used by the
    /// graph traversal — fully batched block evaluation (one block
    /// per HNSW hop's neighbour list) is a future optimisation.
    #[cfg(feature = "pq-fastscan")]
    PqFastScan {
        /// Per-query state with the FastScan u8 / f32 LUTs prepared
        /// once via [`PqFastScanQuery::prepare`].
        prepared: PqFastScanQuery,
        /// The reader's in-memory FastScan pool (block-transposed
        /// 4-bit codes + K=16 codebook + per-field doc-id index).
        pool: Arc<PqFastScanPool>,
        /// Distance metric, cached for the hot loop.
        metric: DistanceMetric,
    },
    /// Float16 hot path (Issue #623): the f32 query against the stored
    /// binary16 rows on the heap (`Eager` loading), read in place by
    /// [`crate::vector::core::distance_f16::distance_f16_unchecked`].
    Float16Heap {
        /// The query values (shared with the request, not copied), of the
        /// pool's dimension ([`Self::float16`] checks it, Issue #1575).
        query: Arc<Vec<f32>>,
        /// `‖query‖²` for Cosine / Angular, `0.0` otherwise.
        norm_sq: f32,
        /// The pool's rows.
        rows: F16HeapRows<'a>,
        /// Distance metric, cached for the hot loop.
        metric: DistanceMetric,
    },
    /// Float16 rows read in place from the mapped segment (`Lazy`
    /// loading).
    Float16Mapped {
        /// See [`Self::Float16Heap`].
        query: Arc<Vec<f32>>,
        /// See [`Self::Float16Heap`].
        norm_sq: f32,
        /// The pool's rows in the mapped file.
        rows: F16MappedRows<'a>,
        /// See [`Self::Float16Heap`].
        metric: DistanceMetric,
    },
}

impl<'a> QuantizedSearchCtx<'a> {
    /// The int8 context for `pool`, with the storage kind resolved.
    fn scalar_8bit(pool: &'a QuantizedVectorPool, prepared: QuantizedQuery) -> Self {
        match pool.records() {
            Records::Heap(rows) => Self::Scalar8BitHeap { prepared, rows },
            Records::Mapped(rows) => Self::Scalar8BitMapped { prepared, rows },
        }
    }

    /// The Float16 context for `pool`, with the storage kind resolved.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`](crate::error::LaurusError::InvalidArgument)
    /// if `query` does not have the pool's dimension (Issue #1575): the
    /// context's rows are scored without checking the length of each.
    fn float16(
        pool: &'a F16VectorPool,
        query: Arc<Vec<f32>>,
        norm_sq: f32,
        metric: DistanceMetric,
    ) -> Result<Self> {
        pool.check_query(&query)?;
        Ok(match pool.rows() {
            F16Rows::Heap(rows) => Self::Float16Heap {
                query,
                norm_sq,
                rows,
                metric,
            },
            F16Rows::Mapped(rows) => Self::Float16Mapped {
                query,
                norm_sq,
                rows,
                metric,
            },
        })
    }

    /// Compute distance from the prepared query to the candidate at
    /// pool position `pos` (Issue #686 ordinal hot path — no hash
    /// probe; the caller has already translated ordinal → position).
    ///
    /// # Arguments
    ///
    /// * `pos` - The candidate's pool position (`< vector_count`,
    ///   guaranteed by the reader's load-time validation).
    ///
    /// # Returns
    ///
    /// The quantized distance.
    #[inline]
    fn distance_at(&self, pos: u32) -> f32 {
        match self {
            Self::Scalar8BitHeap { prepared, rows, .. } => {
                let (int8, meta) = rows.record_at(pos);
                distance_quantized(prepared, int8, meta)
            }
            Self::Scalar8BitMapped { prepared, rows, .. } => {
                let (int8, meta) = rows.record_at(pos);
                distance_quantized(prepared, int8, meta)
            }
            Self::Pq {
                prepared,
                pool,
                metric,
                ..
            } => {
                let codes = pool.codes_at(pos);
                distance_pq_adc(*metric, prepared, codes)
            }
            #[cfg(feature = "pq-fastscan")]
            Self::PqFastScan {
                prepared,
                pool,
                metric,
                ..
            } => {
                let pos = pos as usize;
                let block_idx = pos / BLOCK_SIZE;
                let in_block = pos % BLOCK_SIZE;
                let stride = pool.block_stride();
                let block_base = block_idx * stride;
                let packed_block = &pool.packed[block_base..block_base + stride];
                let distances = distance_pq_fastscan_block(*metric, prepared, packed_block);
                distances[in_block]
            }
            Self::Float16Heap {
                query,
                norm_sq,
                rows,
                metric,
                ..
            } => {
                let prepared = PreparedQuery {
                    data: query.as_slice(),
                    norm_sq: *norm_sq,
                };
                // SAFETY: `float16` checked that the query has the pool's
                // dimension, and the pool's rows are `2 × dim` bytes.
                unsafe { distance_f16_unchecked(*metric, &prepared, rows.row_at(pos)) }
            }
            Self::Float16Mapped {
                query,
                norm_sq,
                rows,
                metric,
                ..
            } => {
                let prepared = PreparedQuery {
                    data: query.as_slice(),
                    norm_sq: *norm_sq,
                };
                // SAFETY: as for `Float16Heap`.
                unsafe { distance_f16_unchecked(*metric, &prepared, rows.row_at(pos)) }
            }
        }
    }

    /// Compute distance from the prepared query to the candidate at
    /// segment ordinal `ord` (Issue #686).
    ///
    /// # Arguments
    ///
    /// * `ord` - The candidate's segment ordinal (`< node_count`).
    /// * `ord_to_pos` - Ordinal → pool-position table, `None` for the
    ///   identity mapping (single-field segments — the common case).
    ///
    /// # Returns
    ///
    /// The quantized distance, or `f32::MAX` when the table marks the
    /// doc absent from the searched field (#676 semantics).
    #[inline]
    fn distance_ord(&self, ord: u32, ord_to_pos: Option<&[u32]>) -> f32 {
        let pos = match ord_to_pos {
            None => ord,
            Some(table) => {
                let pos = table[ord as usize];
                if pos == u32::MAX {
                    return f32::MAX;
                }
                pos
            }
        };
        self.distance_at(pos)
    }

    /// Base address and record stride for direct-address software
    /// prefetch (Issue #686), when this ctx's pool layout supports it.
    ///
    /// The int8 SQ and Float16 pools benefit: PQ records are 8–32 bytes
    /// (the LUT is the important cache occupant) and FastScan streams
    /// whole blocks sequentially, so both return `None` — matching the
    /// pre-#686 behaviour where their prefetch maps were never built. A
    /// pool whose mapped rows span several runs has no single stride and
    /// also returns `None`.
    ///
    /// # Returns
    ///
    /// `Some((base_address, stride_bytes))` for the SQ and Float16 pools,
    /// else `None`.
    fn prefetch_base_stride(&self) -> Option<(usize, usize)> {
        match self {
            Self::Scalar8BitHeap { rows, .. } => Some(rows.base_stride()),
            Self::Scalar8BitMapped { rows, .. } => rows.base_stride(),
            Self::Float16Heap { rows, .. } => Some(rows.base_stride()),
            Self::Float16Mapped { rows, .. } => rows.base_stride(),
            Self::Pq { .. } => None,
            #[cfg(feature = "pq-fastscan")]
            Self::PqFastScan { .. } => None,
        }
    }
}

/// Fallback `ef_search` of an [`HnswSearcher`] built without a default.
///
/// The monolithic [`crate::vector::index::hnsw::HnswIndex`] uses it when
/// neither the per-query [`VectorIndexQueryParams::ef_search`] nor the
/// schema-level [`crate::vector::core::field::HnswOption::default_ef_search`]
/// is set. The segmented layout, which the engine uses, passes its own
/// default of `ef_construction.max(50) * 2` instead (see
/// [`crate::vector::index::config::HnswIndexConfig::default_ef_search`]).
///
/// Issue [#644](https://github.com/mosuka/laurus/issues/644).
pub(crate) const HNSW_DEFAULT_EF_SEARCH: usize = 50;

/// HNSW vector searcher that performs approximate nearest neighbor search.
///
/// The searcher's `default_ef_search` field holds the schema-level
/// fallback for the `ef_search` parameter. Per-query callers can override
/// it via
/// [`VectorIndexQueryParams::ef_search`](crate::vector::search::searcher::VectorIndexQueryParams::ef_search);
/// the effective value used
/// by the graph traversal is computed by `Self::effective_ef` for each
/// search request.
#[derive(Debug)]
pub struct HnswSearcher {
    index_reader: Arc<dyn VectorIndexReader>,
    default_ef_search: usize,
}

impl HnswSearcher {
    /// Create a new HNSW searcher with the built-in fallback `ef_search`
    /// of `HNSW_DEFAULT_EF_SEARCH`.
    ///
    /// For schemas that opt into a higher schema-level default, use
    /// [`Self::with_default_ef_search`] instead. Per-query overrides are
    /// honoured regardless of how the searcher was constructed.
    pub fn new(index_reader: Arc<dyn VectorIndexReader>) -> Result<Self> {
        Ok(Self {
            index_reader,
            default_ef_search: HNSW_DEFAULT_EF_SEARCH,
        })
    }

    /// Create a new HNSW searcher with an explicit schema-level
    /// `default_ef_search`. Pass `None` to use the built-in fallback
    /// (`HNSW_DEFAULT_EF_SEARCH`).
    ///
    /// Issue [#644](https://github.com/mosuka/laurus/issues/644).
    pub fn with_default_ef_search(
        index_reader: Arc<dyn VectorIndexReader>,
        default_ef_search: Option<usize>,
    ) -> Result<Self> {
        Ok(Self {
            index_reader,
            default_ef_search: default_ef_search.unwrap_or(HNSW_DEFAULT_EF_SEARCH),
        })
    }

    /// Override the schema-level default `ef_search`. Equivalent to
    /// constructing the searcher with [`Self::with_default_ef_search`]
    /// after the fact.
    ///
    /// Per-query
    /// [`VectorIndexQueryParams::ef_search`](crate::vector::search::searcher::VectorIndexQueryParams::ef_search)
    /// overrides this value at search time.
    pub fn set_ef_search(&mut self, ef_search: usize) {
        self.default_ef_search = ef_search;
    }

    /// Compute the `ef_search` used for a specific request.
    ///
    /// Precedence:
    /// 1. Per-query [`VectorIndexQueryParams::ef_search`] (highest)
    /// 2. The searcher's schema-level `default_ef_search`
    /// 3. The built-in fallback [`HNSW_DEFAULT_EF_SEARCH`] (= `50`)
    ///
    /// In all cases the result is lifted to at least
    /// `max(top_k, top_k * rerank_factor.unwrap_or(1))` so the
    /// candidate heap is never undersized for the requested `top_k`
    /// (Issue [#644](https://github.com/mosuka/laurus/issues/644)).
    #[inline]
    fn effective_ef(&self, request: &VectorIndexQuery) -> usize {
        let params = &request.params;
        let user_ef = params.ef_search.unwrap_or(self.default_ef_search);
        let rerank = params.rerank_factor.unwrap_or(1).max(1);
        user_ef
            .max(params.top_k.saturating_mul(rerank))
            .max(params.top_k)
    }
}

impl VectorIndexSearcher for HnswSearcher {
    fn search(&self, request: &VectorIndexQuery) -> Result<VectorIndexQueryResults> {
        use crate::util::time::Timer;

        // Stage 2 (Issue #481): rerank_factor is honored on the HNSW
        // graph path when the reader has a rerank storage pool loaded
        // (`reader.rerank_storage().is_some()`). Otherwise the value
        // is silently ignored: there is no f32 information to recover
        // for Stage 1 segments or for the brute-force fallback below
        // (which already runs against the dequantized f32 vectors).

        let start = Timer::now();

        // correct approach: usage of downcast_ref to check if we can use graph search
        if let Some(reader) = self.index_reader.as_any().downcast_ref::<HnswIndexReader>()
            && let Some(graph) = &reader.graph
        {
            // Issue #1371: a field-less request (`field_name: None`) can
            // still take the graph path when this reader unambiguously
            // belongs to one field (see `HnswIndexReader::sole_field_name`).
            // Falls through to the brute-force path below only when the
            // field cannot be resolved (empty or genuinely multi-field
            // reader -- the legacy, non-multi-field single-index layout).
            let field_name = request
                .field_name
                .as_deref()
                .or_else(|| reader.sole_field_name());
            if let Some(field_name) = field_name {
                // Perform Graph Search
                let mut results = self.search_graph(reader, graph, request, field_name)?;
                results.search_time_ms = start.elapsed().as_secs_f64() * 1000.0;
                return Ok(results);
            }
        }

        // Fallback to Linear Scan (brute-force over all vectors)
        let mut results = VectorIndexQueryResults::new();
        let metric = self.index_reader.distance_metric();
        // Cache the query-side norm once per search (#414): for Cosine /
        // Angular this skips one `||query||²` accumulation per
        // candidate; other metrics fall back to the unprepared path.
        let prepared_query = metric.prepare_query(&request.query.data);

        if let Some(ref field_name) = request.field_name {
            // Field-filtered path: fetch the per-field doc-id slice from the
            // reader's pre-built index (#405 — O(1) Arc clone, avoids the full
            // `Vec<(u64, String)>` clone and the linear retain scan). Every
            // candidate shares the same `field_name`, so it is not stored
            // per-candidate; it is cloned only when emitting the top_k
            // results.
            let ids = self.index_reader.doc_ids_for_field(field_name);
            results.candidates_examined = ids.len();

            let mut candidates: Vec<(u64, f32, f32, Vector)> = Vec::with_capacity(ids.len());
            for (position, &doc_id) in ids.iter().enumerate() {
                // Issue #1965: as in the graph walk.
                if (position as u64).is_multiple_of(HNSW_CHECK_INTERVAL)
                    && let Err(err) = Interrupt::check_current(Site::VectorScan)
                {
                    // Issue #1980: a search that allows partial results
                    // keeps the candidates scanned.
                    Interrupt::keep_current_at_cut(err)?;
                    break;
                }
                if let Ok(Some(vector)) = self.index_reader.get_vector(doc_id, field_name) {
                    // Compute distance once and derive similarity from it.
                    // `similarity()` would otherwise re-run the SIMD distance
                    // kernel a second time on the same pair.
                    let distance = metric.distance_with_prepared(&prepared_query, &vector.data)?;
                    let similarity = metric.distance_to_similarity(distance);
                    candidates.push((doc_id, similarity, distance, vector));
                }
            }

            // Sort ascending by distance with a doc-id tiebreak (#933):
            // different distances can share a similarity, and the order of
            // those ties would make top-k membership arbitrary.
            candidates.sort_by(|a, b| a.2.total_cmp(&b.2).then(a.0.cmp(&b.0)));

            let top_k = request.params.top_k.min(candidates.len());
            for (doc_id, similarity, distance, vector) in candidates.into_iter().take(top_k) {
                if similarity < request.params.min_similarity {
                    break;
                }

                let vector_output = if request.params.include_vectors {
                    Some(vector)
                } else {
                    None
                };

                results
                    .results
                    .push(crate::vector::search::searcher::VectorIndexQueryResult {
                        doc_id,
                        field_name: field_name.clone(),
                        similarity,
                        distance,
                        vector: vector_output,
                    });
            }
        } else {
            // Unfiltered path: docs may belong to different fields, so the
            // field name must travel with each candidate.
            let candidates_list = self.index_reader.vector_ids()?;
            results.candidates_examined = candidates_list.len();

            let mut candidates: Vec<(u64, String, f32, f32, Vector)> =
                Vec::with_capacity(candidates_list.len());
            for (position, (doc_id, field_name)) in candidates_list.iter().enumerate() {
                // Issue #1965: as in the graph walk.
                if (position as u64).is_multiple_of(HNSW_CHECK_INTERVAL)
                    && let Err(err) = Interrupt::check_current(Site::VectorScan)
                {
                    // Issue #1980: a search that allows partial results
                    // keeps the candidates scanned.
                    Interrupt::keep_current_at_cut(err)?;
                    break;
                }
                if let Ok(Some(vector)) = self.index_reader.get_vector(*doc_id, field_name) {
                    let distance = metric.distance_with_prepared(&prepared_query, &vector.data)?;
                    let similarity = metric.distance_to_similarity(distance);
                    candidates.push((*doc_id, field_name.clone(), similarity, distance, vector));
                }
            }

            candidates.sort_by(|a, b| b.2.total_cmp(&a.2));

            let top_k = request.params.top_k.min(candidates.len());
            for (doc_id, field_name, similarity, distance, vector) in
                candidates.into_iter().take(top_k)
            {
                if similarity < request.params.min_similarity {
                    break;
                }

                let vector_output = if request.params.include_vectors {
                    Some(vector)
                } else {
                    None
                };

                results
                    .results
                    .push(crate::vector::search::searcher::VectorIndexQueryResult {
                        doc_id,
                        field_name,
                        similarity,
                        distance,
                        vector: vector_output,
                    });
            }
        }

        results.search_time_ms = start.elapsed().as_secs_f64() * 1000.0;
        Ok(results)
    }

    fn count(&self, request: VectorIndexQuery) -> Result<u64> {
        // Field-filtered counts use the pre-built per-field index (#405);
        // avoids allocating + linear-filtering the full `vector_ids`.
        if let Some(ref field_name) = request.field_name {
            Ok(self.index_reader.doc_ids_for_field(field_name).len() as u64)
        } else {
            // Issue #672: `vector_ids()` materializes a String per record
            // just to be counted; `vector_count()` is the same number (one
            // entry per (doc, field) record) with no allocation.
            Ok(self.index_reader.vector_count() as u64)
        }
    }

    /// Pre-fault the on-disk vector data into the OS page cache (Issue #677).
    ///
    /// Only data read in place from the mapped files (`Lazy` loading: the
    /// `Scalar8Bit` rows since Issue #1463, the `Float16` rows since Issue
    /// #623, the f32 rerank sidecar since Issue #1853) benefits: without
    /// warming, the first queries pay a page fault for every candidate row
    /// they read. Touching one byte per page of every row moves that cost to
    /// startup. Heap pools are already resident after the reader load that
    /// [`VectorStore::warmup`](crate::vector::VectorStore::warmup) forces, so
    /// this is a no-op for them. The HNSW graph is always loaded into memory
    /// eagerly, so only the vector data needs warming. The touch is
    /// `touch_mapped_segment`, shared with the Flat and IVF searchers
    /// (Issues #1485 and #663).
    fn warmup(&mut self) -> Result<()> {
        let Some(reader) = self.index_reader.as_any().downcast_ref::<HnswIndexReader>() else {
            return Ok(());
        };
        // Kept live so the page-touching loop is not optimised away.
        std::hint::black_box(touch_mapped_segment(
            reader.vectors(),
            reader.rerank_storage().map(Arc::as_ref),
        ));
        Ok(())
    }
}

/// Frontier heap entry for graph traversal (Issue #686): carries the
/// segment-local u32 ordinal, packing the entry into 8 bytes (vs 16 for
/// the former `{u64, f32}` shape) — half the heap traffic per push/pop.
#[derive(Debug, Clone, PartialEq)]
struct Candidate {
    ord: u32,
    distance: f32,
}

impl Eq for Candidate {}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap: smaller distance > larger distance for Visitor (nearest first)
        // But for Result (Found), we might want Max-heap (furthest first) to keep ef smallest.
        // HNSW logic typically uses Min-heap for "candidates to visit" and Max-heap for "dynamic list of found nearest"
        // Here we define one Candidate struct. Let's assume standard PartialOrd (smaller < larger).
        // Then BinaryHeap is MaxHeap (largest at top).

        // This impl makes BinaryHeap a MIN-HEAP (smallest distance at top)
        other.distance.total_cmp(&self.distance)
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, PartialEq)]
struct ResultCandidate {
    id: u64,
    distance: f32,
}

impl Eq for ResultCandidate {}
impl Ord for ResultCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap: larger distance at top (to remove worst)
        self.distance.total_cmp(&other.distance)
    }
}
impl PartialOrd for ResultCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl HnswSearcher {
    fn search_graph(
        &self,
        reader: &HnswIndexReader,
        graph: &OrdinalHnswGraph,
        request: &VectorIndexQuery,
        field_name: &str,
    ) -> Result<VectorIndexQueryResults> {
        // Ordinal traversal (Issue #686): the graph is addressed by
        // segment-local u32 ordinals throughout; doc ids materialise only
        // at admission/emission via the `graph.doc_id(ord)` array read.
        let entry_ord = match graph.entry_point() {
            Some(ep) => ep,
            None => return Ok(VectorIndexQueryResults::new()),
        };

        let query = &request.query;
        let ef_search = self.effective_ef(request);

        // Prepare the quantized hot path according to the segment's
        // storage kind:
        // * Stage 1 (`OwnedQuantized`, heap or mapped rows): int8 SIMD via
        //   [`distance_quantized`].
        // * Stage 3 (`OwnedPq`, Issue #481 PQ): ADC LUT via
        //   [`distance_pq_adc`].
        // * `Float16` (Issue #623): [`distance_f16_unchecked`] over the
        //   stored rows, once the query's dimension is checked (Issue #1575).
        // The legacy `Owned` storage falls through to the f32 reference
        // path in `calc_dist`, as does a field that the pool does not hold.
        let metric = reader.distance_metric();
        let quant_ctx: Option<QuantizedSearchCtx> =
            if let Some(pool) = reader.vectors().quantized_pool() {
                pool.field_position_index(field_name).map(|_| {
                    let prepared = QuantizedQuery::prepare(metric, &query.data, &pool.params);
                    QuantizedSearchCtx::scalar_8bit(pool, prepared)
                })
            } else if let Some(pool) = reader.vectors().pq_pool() {
                pool.field_position_index(field_name).map(|_| {
                    let prepared = PqQuery::prepare(&query.data, pool.params, &pool.codebook);
                    QuantizedSearchCtx::Pq {
                        prepared,
                        pool: pool.clone(),
                        metric,
                    }
                })
            } else if let Some(pool) = reader.vectors().f16_pool() {
                pool.field_position_index(field_name)
                    .map(|_| {
                        let norm_sq = metric.prepare_query(&query.data).norm_sq;
                        QuantizedSearchCtx::float16(pool, query.data.clone(), norm_sq, metric)
                    })
                    .transpose()?
            } else {
                #[cfg(feature = "pq-fastscan")]
                {
                    if let Some(pool) = reader.vectors().pq_fastscan_pool() {
                        let field_idx = pool.field_position_index(field_name);
                        let prepared =
                            PqFastScanQuery::prepare(&query.data, pool.params, &pool.codebook)?;
                        field_idx.map(|_| QuantizedSearchCtx::PqFastScan {
                            prepared,
                            pool: pool.clone(),
                            metric,
                        })
                    } else {
                        None
                    }
                }
                #[cfg(not(feature = "pq-fastscan"))]
                {
                    None
                }
            };

        // f32 reference path (no quantized context): cache the query norm once
        // so `calc_dist` uses `distance_with_prepared` (candidate-norm-only
        // kernel) instead of recomputing `‖query‖²` per candidate (#835). The
        // quantized contexts already carry their own prepared query.
        let prepared_query = quant_ctx
            .is_none()
            .then(|| metric.prepare_query(&query.data));

        // Ordinal → pool-position table (Issue #686): `None` means the
        // identity holds (single-field segment — every current writer),
        // so the ordinal doubles as the pool position and the hot loop
        // pays no translation at all.
        let ord_to_pos = reader.field_ord_to_pos(field_name);

        // Prefetch setup. The int8 SQ hot path computes each neighbour's
        // record address directly as `base + pos * stride` (Issue #686 —
        // no doc_id-keyed map probe); the legacy f32 `Owned` storage
        // keeps its doc_id-keyed address map. PQ/FastScan never prefetch
        // (records are tiny / block-streamed respectively).
        let sq_prefetch = quant_ctx
            .as_ref()
            .and_then(QuantizedSearchCtx::prefetch_base_stride);
        let field_prefetch = if quant_ctx.is_none() {
            reader.field_prefetch_index(field_name)
        } else {
            None
        };
        let prefetch_n_bytes = match &sq_prefetch {
            // The padded int8 row of a heap pool (its meta lives in
            // separate SoA arrays), or the record of a mapped / Float16
            // pool, so the stride alone is what the loop streams.
            Some((_, stride)) => *stride,
            None => reader.dimension() * std::mem::size_of::<f32>(),
        };

        // One prefetch hint per unvisited neighbour ordinal. Kept as a
        // plain stack closure so both traversal branches share one body
        // without perturbing their codegen (#645 discipline).
        // Whether any prefetch source exists at all. Hoisted so the
        // no-prefetch storages (PQ / FastScan / multi-run mapped pools)
        // skip the pass-1 loops entirely, exactly like the pre-#686 structure
        // (`if let Some(idx) = field_prefetch` around the loop).
        let prefetch_enabled = sq_prefetch.is_some() || field_prefetch.is_some();
        let prefetch_ord = |ord: u32| {
            if let Some((base, stride)) = sq_prefetch {
                let pos = match ord_to_pos.as_deref() {
                    None => ord,
                    Some(table) => table[ord as usize],
                };
                if pos != u32::MAX {
                    // SAFETY (address computation only): `base` was taken
                    // from the pool's row buffer or mapped file, which the
                    // ctx's Arc keeps alive for this search; `pos` is a
                    // validated pool position, so the address stays
                    // in-bounds. Prefetch is a pure hint and never
                    // dereferences.
                    Self::prefetch_addr(base + pos as usize * stride, prefetch_n_bytes);
                }
            } else if let Some(idx) = field_prefetch {
                Self::prefetch_neighbor(idx, graph.doc_id(ord), prefetch_n_bytes);
            }
        };

        // Issue #656: speculative two-hop lookahead. Peeks the frontier
        // heap's current top -- state as of the end of the *previous*
        // iteration, since this iteration hasn't pushed anything yet -- and
        // prefetches *its* neighbours' vector data, overlapping that fetch
        // with the current iteration's own neighbour processing below.
        //
        // `candidates`/`visited` are taken as explicit parameters rather
        // than captured: both are mutated elsewhere in the same loop
        // (`candidates.push`, `visited.set`), and a closure holding `&`
        // references to them for its whole lifetime would conflict with
        // those later `&mut` accesses -- exactly why `prefetch_ord` above
        // takes `ord` as a parameter instead of capturing "the current
        // neighbour".
        //
        // This can never change search results: it only issues hardware
        // prefetch hints (no dereference, no observable side effect on
        // `candidates`/`found`/`visited`), and the popped candidate's own
        // Pass 1 below still runs unconditionally as the ground-truth
        // prefetch for whatever actually gets processed next iteration. A
        // wrong guess here (the heap's top can change once this iteration's
        // own discoveries are pushed) just touches cache lines that may or
        // may not be used later -- never a correctness concern.
        let prefetch_lookahead = |candidates: &BinaryHeap<Candidate>, visited: &BitVec| {
            if let Some(next) = candidates.peek()
                && let Some(next_neighbors) = graph.neighbors(next.ord, 0)
            {
                for &neighbor_ord in next_neighbors {
                    if !visited.get(neighbor_ord as usize).unwrap_or(false) {
                        prefetch_ord(neighbor_ord);
                    }
                }
            }
        };

        // Cardinality-driven mode (Issue #738): where few documents may be
        // returned, scoring those directly is cheaper than the walk, and
        // exact: the walk's job is to *find* near neighbours among many. The
        // same scoring completes a walk that reaches its limit (Issue #2138).
        let nodes = graph.node_count() as u64;
        let filter = request.filter.as_deref();
        // What the filter allows in the range of this segment: it also allows
        // documents of the others (Issue #2123).
        let doc_id_range = reader.doc_id_range().unwrap_or(0..=u64::MAX);
        let in_filter = filter.map_or(nodes, |filter| filter.count_in(doc_id_range.clone()));
        let score_allowed = |walked: Option<Walked<'_>>| {
            let distance = |ord| {
                self.calc_dist_ord(
                    reader,
                    query,
                    quant_ctx.as_ref(),
                    prepared_query.as_ref(),
                    ord_to_pos.as_deref(),
                    graph,
                    ord,
                    field_name,
                )
            };
            let (ef, fetch) = (ef_search, prefetch_ord);
            match filter {
                Some(filter) if in_filter <= nodes => {
                    let allowed = filter.iter_in(doc_id_range.clone()).map(Some);
                    Self::score_allowed(reader, graph, allowed, walked, ef, fetch, distance)
                }
                // The filter allows more in the range than this segment holds:
                // few documents have this field, or other segments hold them.
                // Those would be passed over one by one.
                _ => {
                    let allows = |id| filter.is_none_or(|filter| filter.contains(id));
                    let allowed = graph.doc_ids().iter().map(|&id| allows(id).then_some(id));
                    Self::score_allowed(reader, graph, allowed, walked, ef, fetch, distance)
                }
            }
        };
        let directly =
            |allowed| scores_directly(allowed, graph.node_count(), ef_search, prefetch_n_bytes);
        // About how many those are (Issue #2138). They are not deleted: where
        // nearly all are, as after every document was put again, the walk
        // would be a long one. And this segment holds them: where few
        // documents have this field, it holds few of what the filter allows.
        let check_deletions = reader.has_deletions();
        let needs_bookkeeping = filter.is_some() || check_deletions;
        let mut allowed = nodes.min(in_filter);
        if needs_bookkeeping {
            // Every id in the range is one of this segment.
            let no_gaps = doc_id_range.end() - doc_id_range.start() < nodes;
            let deleted = match no_gaps {
                true => reader.deleted_in(doc_id_range.clone()),
                false => None,
            };
            if let Some(deleted) = deleted {
                allowed = allowed.min(nodes - deleted);
            } else if !directly(allowed) {
                allowed = allowed.min(sampled_count(graph.doc_ids(), |id| {
                    filter.is_none_or(|filter| filter.contains(id)) && !reader.is_deleted(id)
                }));
            }
        }
        if needs_bookkeeping && directly(allowed) {
            let (found, examined) = match allowed {
                0 => (BinaryHeap::new(), 0),
                _ => score_allowed(None)?,
            };
            return self
                .finalize_graph_results(reader, query, request, field_name, found, examined);
        }

        // 1. Start from entry point at max_level. The entry is assumed
        // to belong to `field_name` (HnswIndex is single-field); a
        // missing field yields `f32::MAX` and the descent degrades
        // gracefully (#676 semantics).
        let mut curr_ord = entry_ord;
        let mut dist = self.calc_dist_ord(
            reader,
            query,
            quant_ctx.as_ref(),
            prepared_query.as_ref(),
            ord_to_pos.as_deref(),
            graph,
            curr_ord,
            field_name,
        )?;

        // 2. Greedy descent
        for lc in (1..=graph.max_level()).rev() {
            let mut changed = true;
            while changed {
                changed = false;
                if let Some(neighbors) = graph.neighbors(curr_ord, lc) {
                    // Pass 1: issue prefetch hints for all neighbors before computing
                    // distances.  For datasets larger than L3 cache this hides the
                    // memory latency of loading the candidate records.
                    if prefetch_enabled {
                        for &neighbor_ord in neighbors {
                            prefetch_ord(neighbor_ord);
                        }
                    }
                    // Pass 2: compute distances (data is being fetched in the background).
                    for &neighbor_ord in neighbors {
                        let d = self.calc_dist_ord(
                            reader,
                            query,
                            quant_ctx.as_ref(),
                            prepared_query.as_ref(),
                            ord_to_pos.as_deref(),
                            graph,
                            neighbor_ord,
                            field_name,
                        )?;
                        if d < dist {
                            dist = d;
                            curr_ord = neighbor_ord;
                            changed = true;
                        }
                    }
                }
            }
        }

        // 3. Search at layer 0 with ef_search
        // Issue #680: pre-size both heaps instead of growing geometrically
        // from empty on every query. `found` never holds more than
        // `ef_search + 1` entries (pushed then immediately popped back down
        // once it overflows, below); `candidates` has no hard cap but stays
        // around `2 * ef_search` in practice.
        //
        // Issue #1367: `ef_search` comes from the request (or a schema
        // default), so cap both estimates at the node count. The `visited`
        // guard below lets each node into each heap at most once, so neither
        // heap can grow past it; without the cap an extreme `ef_search`,
        // `top_k` or `rerank_factor` overflowed `ef_search * 2` or requested
        // an allocation the process could not make.
        let node_count = graph.node_count();
        let mut candidates = BinaryHeap::with_capacity(ef_search.saturating_mul(2).min(node_count)); // Min-heap (nearest first)
        let mut found = BinaryHeap::with_capacity(ef_search.saturating_add(1).min(node_count)); // Max-heap (furthest first)

        // A node enters the result heap only if it satisfies the admission
        // predicate; the frontier (`candidates`) always expands through every
        // node to preserve connectivity. Bookkeeping (the allow-set probe and
        // the per-neighbour deletion check) is needed when a filter is present
        // (Issue #645) OR the reader has deletions (Issue #665). When neither
        // holds, the pristine `else` branch below runs unchanged. `check_deletions`
        // is hoisted so the filter-only path never pays for `is_deleted` calls.
        candidates.push(Candidate {
            ord: curr_ord,
            distance: dist,
        });
        // Seed the result heap with the entry only if it is admissible. The
        // pre-#665 code admitted the entry unconditionally, which let a deleted
        // (or, under #645, filter-rejected) entry leak into results.
        let curr_doc = graph.doc_id(curr_ord);
        let entry_admitted = !needs_bookkeeping
            || (request
                .filter
                .as_deref()
                .is_none_or(|f| f.contains(curr_doc))
                && !(check_deletions && reader.is_deleted(curr_doc)));
        if entry_admitted {
            found.push(ResultCandidate {
                id: curr_doc,
                distance: dist,
            });
        }

        // Visited set as a dense bitmap indexed by segment ordinal
        // (Issue #686): exactly `node_count` bits, independent of the
        // global doc-id space — a long-lived store whose ids have grown
        // far past this segment's node count no longer pays a
        // proportionally inflated allocation + zeroing per query (the
        // #647 premise). `BitVec::get` / `BitVec::set` are a single
        // array index + bit op, materially cheaper than `HashSet<u64>`'s
        // hash + bucket lookup that the audit (#406) flagged for
        // ef_search graph traversals.
        let mut visited = BitVec::from_elem(graph.node_count(), false);
        visited.set(curr_ord as usize, true);

        // Bookkeeping traversal (Issues #645 and #665). The result heap
        // (`found`) admits a node only if it passes the admission predicate —
        // it matches the filter (if any) AND is not logically deleted — while
        // the frontier (`candidates`) still expands through every neighbour so
        // the search can cross rejected regions to reach admissible clusters.
        // A plain post-filter cannot (its slots are already spent), which is
        // why a selective filter or a high deletion ratio could otherwise
        // return far fewer hits than exist (or none). `max_visits` bounds the
        // worst case where admissible nodes are rare: there the walk gives up,
        // and the admissible documents that it has not visited are scored
        // directly (Issue #2138).
        //
        // The two paths are split deliberately: the pristine `else` branch is
        // the pre-#645 loop, with only the interrupt check of Issue #1965
        // added, so this bookkeeping cannot change the codegen (and thus the
        // latency) of the common search that has neither a filter nor
        // deletions — the dominant production case. The
        // bookkeeping branch carries the extra per-neighbour work (`n_visited`,
        // the allow-set probe, the deletion check) that the pristine path must
        // not pay for.
        if needs_bookkeeping {
            let filter = request.filter.as_deref();
            let max_visits = visit_limit(allowed, ef_search, prefetch_n_bytes);
            let mut n_visited = 1usize; // entry point already marked visited
            let mut gave_up = false;

            // Issue #1965: the walk stops at the thread's current interrupt,
            // checked at the first node and every `HNSW_CHECK_INTERVAL`
            // after it.
            let mut taken: u64 = 0;
            while let Some(curr) = candidates.pop() {
                if taken.is_multiple_of(HNSW_CHECK_INTERVAL)
                    && let Err(err) = Interrupt::check_current(Site::Hnsw)
                {
                    // Issue #1980: a search that allows partial results
                    // keeps the nodes the walk found.
                    Interrupt::keep_current_at_cut(err)?;
                    break;
                }
                taken = taken.wrapping_add(1);
                if let Some(furthest) = found.peek()
                    && curr.distance > furthest.distance
                    && found.len() >= ef_search
                {
                    break;
                }
                if n_visited >= max_visits {
                    gave_up = true;
                    break;
                }

                if prefetch_enabled {
                    prefetch_lookahead(&candidates, &visited);
                }

                if let Some(neighbors) = graph.neighbors(curr.ord, 0) {
                    if prefetch_enabled {
                        for &neighbor_ord in neighbors {
                            if !visited.get(neighbor_ord as usize).unwrap_or(false) {
                                prefetch_ord(neighbor_ord);
                            }
                        }
                    }

                    for &neighbor_ord in neighbors {
                        let nbr_idx = neighbor_ord as usize;
                        if visited.get(nbr_idx).unwrap_or(false) {
                            continue;
                        }
                        visited.set(nbr_idx, true);
                        n_visited += 1;

                        let d = self.calc_dist_ord(
                            reader,
                            query,
                            quant_ctx.as_ref(),
                            prepared_query.as_ref(),
                            ord_to_pos.as_deref(),
                            graph,
                            neighbor_ord,
                            field_name,
                        )?;
                        let furthest_dist = found.peek().map(|c| c.distance).unwrap_or(f32::MAX);

                        if d < furthest_dist || found.len() < ef_search {
                            // Frontier expands through every neighbour, even
                            // ones the filter rejects or that are deleted, to
                            // preserve connectivity.
                            candidates.push(Candidate {
                                ord: neighbor_ord,
                                distance: d,
                            });
                            // Result heap keeps only admissible docs: matching
                            // the filter (if any) AND not deleted (Issue #665).
                            // `check_deletions` short-circuits the `is_deleted`
                            // call away on the filter-only path. The doc id
                            // materialises here — once per candidate that
                            // reaches admission, via one array read.
                            let neighbor_doc = graph.doc_id(neighbor_ord);
                            let admitted = filter.is_none_or(|f| f.contains(neighbor_doc))
                                && !(check_deletions && reader.is_deleted(neighbor_doc));
                            if admitted {
                                found.push(ResultCandidate {
                                    id: neighbor_doc,
                                    distance: d,
                                });
                                if found.len() > ef_search {
                                    found.pop();
                                }
                            }
                        }
                    }
                }
            }

            if gave_up {
                let visited = &visited;
                let (found, examined) = score_allowed(Some(Walked { found, visited }))?;
                let examined = n_visited + examined;
                return self
                    .finalize_graph_results(reader, query, request, field_name, found, examined);
            }
        } else {
            // Pristine path (no filter, no deletions) — the pre-#645 loop,
            // so neither filtering (#645) nor deletion-awareness (#665) can
            // perturb its codegen or latency. Its one addition is the check
            // of the thread's current interrupt at the first node and every
            // `HNSW_CHECK_INTERVAL` after it (Issue #1965).
            let mut taken: u64 = 0;
            while let Some(curr) = candidates.pop() {
                if taken.is_multiple_of(HNSW_CHECK_INTERVAL)
                    && let Err(err) = Interrupt::check_current(Site::Hnsw)
                {
                    // Issue #1980: a search that allows partial results
                    // keeps the nodes the walk found.
                    Interrupt::keep_current_at_cut(err)?;
                    break;
                }
                taken = taken.wrapping_add(1);
                if let Some(furthest) = found.peek()
                    && curr.distance > furthest.distance
                    && found.len() >= ef_search
                {
                    break;
                }

                if prefetch_enabled {
                    prefetch_lookahead(&candidates, &visited);
                }

                if let Some(neighbors) = graph.neighbors(curr.ord, 0) {
                    // Pass 1: issue prefetch hints for unvisited neighbors.
                    // O(1) per neighbor (direct address computation, no
                    // allocation, no hash probe on the SQ hot path).
                    if prefetch_enabled {
                        for &neighbor_ord in neighbors {
                            if !visited.get(neighbor_ord as usize).unwrap_or(false) {
                                prefetch_ord(neighbor_ord);
                            }
                        }
                    }

                    // Pass 2: compute distances for unvisited neighbors (data
                    // loading overlaps with the prefetch hints issued above).
                    for &neighbor_ord in neighbors {
                        let nbr_idx = neighbor_ord as usize;
                        if visited.get(nbr_idx).unwrap_or(false) {
                            continue;
                        }
                        visited.set(nbr_idx, true);

                        let d = self.calc_dist_ord(
                            reader,
                            query,
                            quant_ctx.as_ref(),
                            prepared_query.as_ref(),
                            ord_to_pos.as_deref(),
                            graph,
                            neighbor_ord,
                            field_name,
                        )?;
                        let furthest_dist = found.peek().map(|c| c.distance).unwrap_or(f32::MAX);

                        if d < furthest_dist || found.len() < ef_search {
                            candidates.push(Candidate {
                                ord: neighbor_ord,
                                distance: d,
                            });
                            found.push(ResultCandidate {
                                id: graph.doc_id(neighbor_ord),
                                distance: d,
                            });

                            if found.len() > ef_search {
                                found.pop();
                            }
                        }
                    }
                }
            }
        }

        // Issue #1371: `visited.len()` is the `BitVec`'s fixed bit count
        // (the segment's node count), not the number of nodes actually
        // visited -- `count_ones()` is the real popcount. Diagnostics-only
        // (no other logic reads `candidates_examined`), so this cannot
        // change search results, only what the metric reports.
        self.finalize_graph_results(
            reader,
            query,
            request,
            field_name,
            found,
            visited.count_ones() as usize,
        )
    }

    /// Score the allowed documents of a segment without its graph (Issues
    /// #738 and #2123), or those that a walk left when it gave up (#2138).
    ///
    /// A function of its own, never inlined, so that the code of the walk
    /// stays what it is without this (Issue #645).
    ///
    /// # Arguments
    ///
    /// * `allowed` - The documents to score, in ascending order, with `None`
    ///   for each one passed over that is not allowed. Those that the segment
    ///   does not hold and those that are deleted are left out.
    /// * `walked` - What the walk before this left. The nodes that it visited
    ///   are not scored again.
    /// * `ef` - How many of the nearest to keep.
    /// * `prefetch` - Fetches the row of an ordinal.
    /// * `distance` - The distance to an ordinal. That of a document without
    ///   a vector in the searched field is `f32::MAX`, which puts it behind
    ///   the others for [`Self::finalize_graph_results`] to drop (Issue #676).
    ///
    /// # Returns
    ///
    /// The `ef` nearest, of those at the same distance the ones with the
    /// least doc ids (except among those that the walk had found), and how
    /// many documents it went through, without those that the walk visited.
    ///
    /// # Errors
    ///
    /// The one of `distance`, or of the thread's current interrupt.
    #[inline(never)]
    fn score_allowed(
        reader: &HnswIndexReader,
        graph: &OrdinalHnswGraph,
        mut allowed: impl Iterator<Item = Option<u64>>,
        walked: Option<Walked<'_>>,
        ef: usize,
        prefetch: impl Fn(u32),
        distance: impl Fn(u32) -> Result<f32>,
    ) -> Result<(BinaryHeap<ResultCandidate>, usize)> {
        let interval = HNSW_CHECK_INTERVAL as usize;
        let mut ordinals = graph.ordinals();
        let (mut nearest, visited) = match walked {
            Some(walked) => (walked.found.into_vec(), Some(walked.visited)),
            None => (Vec::new(), None),
        };
        // The distance of the furthest of the `ef` nearest, as of the last
        // time that the others were dropped.
        let mut furthest = f32::INFINITY;
        let keep_nearest = |nearest: &mut Vec<ResultCandidate>| {
            if nearest.len() <= ef {
                return f32::INFINITY;
            }
            let (_, last, _) = nearest.select_nth_unstable_by(ef.saturating_sub(1), |a, b| {
                a.distance.total_cmp(&b.distance).then(a.id.cmp(&b.id))
            });
            let furthest = last.distance;
            nearest.truncate(ef);
            furthest
        };
        let mut batch: Vec<(u32, u64)> = Vec::with_capacity(interval);
        let mut examined = 0;
        loop {
            // Stops as the walk and the other scans do.
            if let Err(err) = Interrupt::check_current(Site::VectorScan) {
                // Issue #1980: a search that allows partial results keeps
                // the documents scored.
                Interrupt::keep_current_at_cut(err)?;
                break;
            }
            let mut taken = 0;
            for doc_id in allowed.by_ref().take(interval) {
                taken += 1;
                let Some(doc_id) = doc_id else {
                    continue;
                };
                let ord = ordinals.seek(doc_id);
                if let (Some(ord), Some(visited)) = (ord, visited)
                    && visited.get(ord as usize).unwrap_or(false)
                {
                    continue;
                }
                examined += 1;
                // Nothing downstream looks at the deletions again (Issue
                // #665).
                if let Some(ord) = ord
                    && !reader.is_deleted(doc_id)
                {
                    batch.push((ord, doc_id));
                }
            }
            for rows in batch.chunks(SCORE_AHEAD) {
                for &(ord, _) in rows {
                    prefetch(ord);
                }
                for &(ord, id) in rows {
                    let distance = distance(ord)?;
                    if distance > furthest {
                        continue;
                    }
                    nearest.push(ResultCandidate { id, distance });
                }
            }
            batch.clear();
            // Not the distance of every document: there may be millions. But
            // seldom, since it takes longer than to gather a few thousand.
            if nearest.len() >= ef.saturating_mul(2).max(interval * 16) {
                furthest = keep_nearest(&mut nearest);
            }
            if taken < interval {
                break;
            }
        }
        keep_nearest(&mut nearest);
        Ok((nearest.into(), examined))
    }

    /// Turn the result heap from a graph search (or of
    /// [`Self::score_allowed`]) into ranked results.
    ///
    /// Shared tail of both HNSW search modes: applies the optional Stage 2
    /// rerank (Issue #481), drops field-missing candidates (`f32::MAX`, Issue
    /// #676), filters by `min_similarity`, sorts by similarity, and truncates
    /// to `top_k`. Lives outside the per-neighbour hot loop, so factoring it
    /// out does not affect graph-traversal latency.
    ///
    /// # Arguments
    ///
    /// * `found` - The candidate heap (int8 / quantized distances).
    /// * `candidates_examined` - Number of candidates the caller scored (the
    ///   visited-node count for a graph search, or the documents that
    ///   [`Self::score_allowed`] went through); reported back for diagnostics.
    //
    // `#[inline]` so the graph-search call site folds this back in: extracting
    // the shared tail must not change the codegen (and thus latency) of the
    // unfiltered graph path, which is the dominant production case (Issue #645
    // showed how sensitive that path is to function-shape changes).
    #[inline]
    fn finalize_graph_results(
        &self,
        reader: &HnswIndexReader,
        query: &Vector,
        request: &VectorIndexQuery,
        field_name: &str,
        found: BinaryHeap<ResultCandidate>,
        candidates_examined: usize,
    ) -> Result<VectorIndexQueryResults> {
        // Stage 2 (Issue #481, refactored by #650 PR-1 / #931): when the
        // query asks for rerank (`rerank_factor`) and the reader has the
        // LRS1 sidecar loaded, run the shared `RerankPipeline` — for this
        // searcher normally a single `F32SidecarStage` that widens the
        // int8/ADC candidate set to `top_k * rerank_factor` and rescores
        // against the original f32 vectors. When either prerequisite is
        // missing we silently fall through to Stage 1 ranking — Stage 1
        // segments cannot recover the f32 information that was discarded
        // at index time, so there's nothing better to do.
        //
        // Issue #673 (#650 PR-3): on a PQ/PQ-FastScan segment, the graph
        // traversal already computed `effective_ef` ADC candidates, but
        // only the leading `top_k * rerank_factor` of them feed the exact
        // f32 stage — the rest are discarded unscored. When `ef` exceeds
        // that budget, insert a cheap int8 stage (`SqRerankStage`, derived
        // from the same f32 sidecar `F32SidecarStage` reads — see
        // `RerankStoragePool::int8_view`) ahead of the exact stage to
        // rescore that surplus instead of throwing it away. When `ef`
        // does not exceed the budget the surplus is empty, so the SQ
        // stage would narrow nothing and is skipped to avoid pure
        // overhead.
        use crate::vector::search::rerank::{
            F32SidecarStage, RerankCandidates, RerankPipeline, RerankStage, SqRerankStage,
        };
        let pipeline = match (request.params.rerank_factor, reader.rerank_storage()) {
            (Some(factor), Some(pool)) => {
                let metric = reader.distance_metric();
                let f32_stage: Box<dyn RerankStage> =
                    Box::new(F32SidecarStage::new(Arc::clone(pool), field_name, metric));

                let is_pq_segment = {
                    #[cfg(feature = "pq-fastscan")]
                    {
                        reader.vectors().pq_pool().is_some()
                            || reader.vectors().pq_fastscan_pool().is_some()
                    }
                    #[cfg(not(feature = "pq-fastscan"))]
                    {
                        reader.vectors().pq_pool().is_some()
                    }
                };
                let top_k = request.params.top_k;
                let ef = self.effective_ef(request);
                let sq_view = (is_pq_segment && ef > top_k.saturating_mul(factor))
                    .then(|| pool.int8_view())
                    .flatten();

                match sq_view {
                    Some(int8_pool) => Some(RerankPipeline::new(
                        vec![
                            Box::new(SqRerankStage::new(
                                Arc::clone(int8_pool),
                                field_name,
                                metric,
                            )),
                            f32_stage,
                        ],
                        vec![ef.div_ceil(top_k.max(1)), factor],
                    )),
                    None => Some(RerankPipeline::new(vec![f32_stage], vec![factor])),
                }
            }
            _ => None,
        };

        // Issue #927: when the pipeline's final stage actually applies,
        // the scores are `distance(raw_query, true_f32_vector)` — an
        // exact, cross-segment-comparable basis the multi-segment
        // fan-out must not overwrite with its (approximate) dequantized
        // rescore.
        let mut rerank_applied = false;
        let candidates_for_results: Vec<ResultCandidate> = match pipeline {
            Some(pipeline) => {
                // Ascending int8/ADC order so the pipeline's widening
                // prefix matches the pre-refactor `into_sorted_vec().take(..)`.
                let int8_sorted: Vec<ResultCandidate> = found.into_sorted_vec();
                let mut candidates = RerankCandidates::with_capacity(int8_sorted.len());
                for c in &int8_sorted {
                    candidates.push(c.id, c.distance);
                }
                rerank_applied = pipeline.run(query, &mut candidates, request.params.top_k)?;
                candidates
                    .doc_ids
                    .iter()
                    .zip(&candidates.distances)
                    .map(|(&id, &distance)| ResultCandidate { id, distance })
                    .collect()
            }
            None => found.into_iter().collect(),
        };

        // Convert candidate set to results.
        let field_name_owned = field_name.to_string();
        let mut final_results = Vec::new();
        for c in candidates_for_results {
            // Skip candidates that have no vector in the searched field
            // (Issue #676). The single HNSW graph mixes documents from every
            // field; `calc_dist` returns `f32::MAX` for a doc that lacks a
            // vector in `field_name`. Such docs must not leak into a
            // field-routed query's results — without this guard they would
            // surface whenever the result set is smaller than `top_k`.
            if c.distance == f32::MAX {
                continue;
            }

            // Convert cached distance to similarity without re-reading vectors.
            let similarity = reader.distance_metric().distance_to_similarity(c.distance);

            // Apply min_score filter.
            if similarity < request.params.min_similarity {
                continue;
            }

            // Only load vector data if explicitly requested.
            let vector = if request.params.include_vectors {
                reader.get_vector(c.id, field_name)?
            } else {
                None
            };

            final_results.push(VectorIndexQueryResult {
                doc_id: c.id,
                field_name: field_name_owned.clone(),
                similarity,
                distance: c.distance,
                vector,
            });
        }

        // Sort ascending by distance with a doc-id tiebreak (#933):
        // different distances can share a similarity, and the order of those
        // ties would make top-k membership arbitrary.
        final_results.sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then(a.doc_id.cmp(&b.doc_id))
        });

        // Top K
        let top_k = request.params.top_k.min(final_results.len());
        final_results.truncate(top_k);

        let mut query_metadata = std::collections::HashMap::new();
        if rerank_applied {
            query_metadata.insert(
                crate::vector::search::searcher::SCORE_BASIS_METADATA_KEY.to_string(),
                crate::vector::search::searcher::SCORE_BASIS_F32_RERANK.to_string(),
            );
        }
        Ok(VectorIndexQueryResults {
            results: final_results,
            candidates_examined,
            search_time_ms: 0.0, // Set by caller
            query_metadata,
        })
    }

    /// Distance to the candidate at segment ordinal `ord` (Issue #686).
    ///
    /// The quantized hot path resolves the pool position from the
    /// ordinal (identity or one table read — no hash probe); the f32
    /// fallback translates the ordinal to a doc id with one array read
    /// and delegates to [`Self::calc_dist`].
    ///
    /// # Arguments
    ///
    /// * `ord_to_pos` - Ordinal → pool-position table (`None` = identity).
    /// * `graph` - The ordinal graph, for the f32 fallback translation.
    /// * `ord` - The candidate's segment ordinal.
    ///
    /// # Returns
    ///
    /// The distance, or `f32::MAX` when the doc has no vector in
    /// `field_name` (#676 semantics).
    //
    // `#[inline(always)]`: the walk calls this for every node it visits, and
    // with `score_allowed` as one more caller the compiler no longer inlined
    // it there by itself, which took 5% more instructions (Issue #2123).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn calc_dist_ord(
        &self,
        reader: &HnswIndexReader,
        query: &Vector,
        quant_ctx: Option<&QuantizedSearchCtx<'_>>,
        prepared: Option<&PreparedQuery<'_>>,
        ord_to_pos: Option<&[u32]>,
        graph: &OrdinalHnswGraph,
        ord: u32,
        field_name: &str,
    ) -> Result<f32> {
        if let Some(ctx) = quant_ctx {
            return Ok(ctx.distance_ord(ord, ord_to_pos));
        }
        self.calc_dist(reader, query, prepared, graph.doc_id(ord), field_name)
    }

    /// Distance to the vector of `doc_id`, decoded to f32: for the legacy
    /// `Owned` storage and a field the segment's pool does not hold.
    fn calc_dist(
        &self,
        reader: &HnswIndexReader,
        query: &Vector,
        prepared: Option<&PreparedQuery<'_>>,
        doc_id: u64,
        field_name: &str,
    ) -> Result<f32> {
        if let Some(target) = reader.get_vector(doc_id, field_name)? {
            // f32 reference path. Prefer the prepared query (#835): it caches
            // the query norm once per search so Cosine/Angular skip the
            // per-candidate `‖query‖²` accumulation (`simd_dot_and_norm_b`
            // instead of `simd_dot_and_norms`).
            let metric = reader.distance_metric();
            match prepared {
                Some(prepared) => metric.distance_with_prepared(prepared, &target.data),
                None => metric.distance(&query.data, &target.data),
            }
        } else {
            // Vector not found in this field?
            // Should return max distance or error?
            // Since graph contains doc_id, it should exist.
            // But if mixed fields, it might not exist in *this* field.
            Ok(f32::MAX)
        }
    }

    /// Issue software prefetch hints for the vector identified by `doc_id`.
    ///
    /// Performs an O(1) `u64` lookup in `idx` (no `String` allocation) to
    /// retrieve the base address of the vector's `f32` data, then emits one
    /// prefetch instruction per 64-byte cache line.  This lets the CPU start
    /// fetching the data from RAM before the distance computation begins,
    /// reducing memory-latency stalls on datasets larger than L3 cache.
    ///
    /// # Safety
    ///
    /// The addresses in `idx` were recorded from `Vec<f32>::as_ptr()` at reader
    /// construction time.  The backing `Arc<Vec<f32>>` is kept alive by
    /// `VectorStorage::Owned` inside the same `HnswIndexReader`, so every
    /// pointer is valid for the entire lifetime of the search.
    /// `_mm_prefetch` / `prfm` are pure hints that never dereference the pointer.
    #[inline]
    fn prefetch_neighbor(idx: &HashMap<u64, usize>, doc_id: u64, n_bytes: usize) {
        if let Some(&addr) = idx.get(&doc_id) {
            Self::prefetch_addr(addr, n_bytes);
        }
    }

    /// Issue software prefetch hints for `n_bytes` starting at `addr`
    /// (one hint per 64-byte cache line).
    ///
    /// Shared tail of [`Self::prefetch_neighbor`] (doc_id-keyed f32
    /// map) and the Issue #686 direct-address SQ path, which computes
    /// `addr` as `pool base + pos * stride` without any map probe.
    ///
    /// # Safety
    ///
    /// Callers must pass an address whose backing allocation outlives
    /// the search (both callers derive it from pools kept alive by the
    /// reader / search ctx). `_mm_prefetch` / `prfm` are pure hints
    /// that never dereference the pointer.
    ///
    /// # Arguments
    ///
    /// * `addr` - Base address of the record to prefetch.
    /// * `n_bytes` - Number of bytes the upcoming access will stream.
    ///
    /// No-ops on targets other than x86_64/aarch64 (e.g. wasm32, Issue
    /// #657): there is no software-prefetch intrinsic there, so callers on
    /// those targets would otherwise run this loop's bounds-check/increment
    /// for zero benefit on every neighbor visited during search.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline]
    fn prefetch_addr(addr: usize, n_bytes: usize) {
        let base_ptr = addr as *const i8;
        let mut offset = 0;
        while offset < n_bytes {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: see method doc comment.
            unsafe {
                use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                _mm_prefetch::<_MM_HINT_T0>(base_ptr.add(offset));
            }
            #[cfg(target_arch = "aarch64")]
            // SAFETY: see method doc comment.
            unsafe {
                std::arch::asm!(
                    "prfm pldl1keep, [{p}]",
                    p = in(reg) base_ptr.add(offset),
                    options(nostack, readonly),
                );
            }
            offset += 64;
        }
    }

    /// See the primary definition above (Issue #657).
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    #[inline]
    fn prefetch_addr(_addr: usize, _n_bytes: usize) {}
}

#[cfg(test)]
mod ef_search_tests {
    //! Unit tests for `HnswSearcher::effective_ef` (Issue #644).
    //!
    //! These tests verify the precedence and `max` formula in isolation —
    //! integration tests in `tests.rs` cover the end-to-end flow.

    use super::*;
    use crate::vector::core::distance::DistanceMetric;
    use crate::vector::core::vector::Vector;
    use crate::vector::reader::SimpleVectorReader;
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexQueryParams};

    fn make_searcher(default_ef: Option<usize>) -> HnswSearcher {
        let reader = Arc::new(
            SimpleVectorReader::new(
                vec![(1u64, "f".to_string(), Vector::new(vec![1.0, 0.0]))],
                2,
                DistanceMetric::Cosine,
            )
            .expect("reader"),
        );
        HnswSearcher::with_default_ef_search(reader, default_ef).expect("searcher")
    }

    fn req(top_k: usize, ef: Option<usize>, rerank: Option<usize>) -> VectorIndexQuery {
        VectorIndexQuery {
            query: Vector::new(vec![1.0, 0.0]),
            params: VectorIndexQueryParams {
                top_k,
                ef_search: ef,
                rerank_factor: rerank,
                ..Default::default()
            },
            field_name: Some("f".to_string()),
            filter: None,
        }
    }

    /// Issue #2123: the allowed documents are scored without the graph up to
    /// where reading their rows costs what the walk would.
    #[test]
    fn scores_directly_what_costs_no_more_than_the_walk() {
        for (most, nodes, ef, row_bytes) in [
            (44_019, 110_000, 400, 128),
            (69_947, 1_000_000, 50, 128),
            // The longer the rows, the less the rest of the walk counts.
            (38_391, 1_000_000, 50, 960),
            // Nearly all documents of a small segment are found by a walk.
            (8_721, 11_000, 400, 128),
            // A walk visits each node once, where most of the allowed
            // documents are not in the graph.
            (800, 200, 400, 128),
            // No more than the walk may return, in however small a graph.
            (400, 100, 400, 4_096),
        ] {
            assert!(scores_directly(0, nodes, ef, row_bytes));
            assert!(scores_directly(most, nodes, ef, row_bytes), "{most}");
            assert!(!scores_directly(most + 1, nodes, ef, row_bytes), "{most}");
        }
        assert!(scores_directly(u64::MAX, usize::MAX, usize::MAX, 128));
    }

    /// Issue #2138: a sample tells nearly none of the documents from many,
    /// however regular those are that the search may return.
    #[test]
    fn a_sample_tells_about_how_many_documents_may_be_returned() {
        const DOCS: u64 = 10_000;
        type Returns = fn(u64) -> bool;
        let cases: [(&str, Returns); 9] = [
            ("all", |_| true),
            ("none", |_| false),
            ("one", |nth| nth == 5_000),
            ("the newest 10%", |nth| nth >= 9_000),
            ("the oldest half", |nth| nth < 5_000),
            ("every 2nd", |nth| !nth.is_multiple_of(2)),
            ("3 of 4", |nth| !nth.is_multiple_of(4)),
            // The samples are of parts of 156.25 documents.
            ("the last third of each part", |nth| nth % 625 % 156 >= 100),
            ("9 of 10", |nth| !nth.is_multiple_of(10)),
        ];
        let doc_ids: Vec<u64> = (0..DOCS).map(|nth| 7_000 + nth * 3).collect();
        for (name, returns) in cases {
            let count = (0..DOCS).filter(|&nth| returns(nth)).count() as u64;
            let estimate = sampled_count(&doc_ids, |id| returns((id - 7_000) / 3));
            assert!(
                estimate.abs_diff(count) <= DOCS / 8,
                "{name}: {estimate} for {count}"
            );
        }
        // Never 0, since the sample can miss what there is, nor more than all.
        for docs in 1..=130 {
            for returns in [true, false] {
                let estimate = sampled_count(&doc_ids[..docs], |_| returns);
                let all = docs as u64;
                assert!((1..=all).contains(&estimate), "{docs}: {estimate}");
                assert!(!returns || estimate == all, "{docs}: {estimate}");
            }
        }
    }

    /// Issue #2138: a walk may cost what scoring the allowed documents does,
    /// and may always visit 16 nodes for each candidate that it keeps.
    #[test]
    fn a_walk_may_cost_as_much_as_scoring_the_allowed_documents() {
        for (allowed, ef, row_bytes, limit) in [
            (1_000_000, 400, 128, 250_000),
            (200_000, 50, 128, 50_000),
            (1_000_000, 400, 960, 714_285),
            (25_600, 400, 128, 6_400),
            (1_000, 400, 128, 6_400),
            (u64::MAX, usize::MAX, 128, usize::MAX),
        ] {
            assert_eq!(visit_limit(allowed, ef, row_bytes), limit, "{allowed}");
        }
    }

    #[test]
    fn fallback_default_is_50_when_no_override() {
        let s = make_searcher(None);
        // top_k below the fallback => the fallback (50) wins.
        assert_eq!(s.effective_ef(&req(10, None, None)), 50);
    }

    #[test]
    fn lifts_to_top_k_when_top_k_exceeds_default() {
        let s = make_searcher(None);
        // top_k = 100 > 50 fallback => effective_ef is lifted to top_k.
        assert_eq!(s.effective_ef(&req(100, None, None)), 100);
    }

    #[test]
    fn schema_default_takes_precedence_over_fallback() {
        let s = make_searcher(Some(300));
        // Schema default 300 wins over the 50 fallback.
        assert_eq!(s.effective_ef(&req(10, None, None)), 300);
    }

    #[test]
    fn per_query_override_beats_schema_default_and_fallback() {
        let s = make_searcher(Some(300));
        // Per-query 200 wins over schema default 300 *only when it is >= the
        // top_k floor*. With top_k = 10 the formula returns 200 since 200 > 10.
        assert_eq!(s.effective_ef(&req(10, Some(200), None)), 200);
    }

    #[test]
    fn rerank_factor_lifts_effective_ef() {
        let s = make_searcher(None);
        // top_k * rerank = 10 * 10 = 100 > 50 fallback => 100 wins.
        assert_eq!(s.effective_ef(&req(10, None, Some(10))), 100);
    }

    #[test]
    fn user_ef_still_wins_if_larger_than_top_k_times_rerank() {
        let s = make_searcher(None);
        // top_k * rerank = 100, user ef = 500 => 500 wins.
        assert_eq!(s.effective_ef(&req(10, Some(500), Some(10))), 500);
    }

    #[test]
    fn top_k_zero_is_safe() {
        let s = make_searcher(None);
        // top_k = 0 is degenerate; effective_ef should at least equal the fallback (50).
        assert_eq!(s.effective_ef(&req(0, None, None)), 50);
    }

    #[test]
    fn rerank_zero_is_treated_as_one() {
        let s = make_searcher(None);
        // rerank_factor = Some(0) is treated as 1 (defensive) so we never
        // collapse the candidate widening to zero.
        assert_eq!(s.effective_ef(&req(10, None, Some(0))), 50);
    }
}

#[cfg(test)]
mod nan_ordering_tests {
    //! Issue #667: the HNSW candidate / result heaps order by an `f32`
    //! `distance`. The previous `partial_cmp(...).unwrap_or(Equal)` made a
    //! NaN distance compare equal to everything — a non-total order, which
    //! `BinaryHeap` / `sort_unstable` forbid (silent reorder, or a panic on
    //! recent std). `total_cmp` restores a total order so a NaN is handled
    //! deterministically without losing or misordering the finite entries.

    use super::{Candidate, ResultCandidate};
    use std::collections::BinaryHeap;

    #[test]
    fn candidate_min_heap_handles_nan_without_panic() {
        // `Candidate` is a min-heap by distance (nearest pops first).
        let mut heap = BinaryHeap::new();
        for d in [3.0_f32, 1.0, f32::NAN, 2.0] {
            heap.push(Candidate {
                ord: 0,
                distance: d,
            });
        }
        let popped: Vec<f32> = std::iter::from_fn(|| heap.pop().map(|c| c.distance)).collect();
        assert_eq!(popped.len(), 4, "no candidate is lost");
        let finite: Vec<f32> = popped.iter().copied().filter(|d| !d.is_nan()).collect();
        assert_eq!(
            finite,
            vec![1.0, 2.0, 3.0],
            "finite distances pop nearest-first regardless of the NaN"
        );
        assert_eq!(
            popped.iter().filter(|d| d.is_nan()).count(),
            1,
            "the NaN is retained, not silently dropped"
        );
    }

    #[test]
    fn result_candidate_max_heap_handles_nan_without_panic() {
        // `ResultCandidate` is a max-heap by distance (furthest pops first).
        let mut heap = BinaryHeap::new();
        for d in [3.0_f32, 1.0, f32::NAN, 2.0] {
            heap.push(ResultCandidate { id: 0, distance: d });
        }
        let popped: Vec<f32> = std::iter::from_fn(|| heap.pop().map(|c| c.distance)).collect();
        assert_eq!(popped.len(), 4, "no candidate is lost");
        let finite: Vec<f32> = popped.iter().copied().filter(|d| !d.is_nan()).collect();
        assert_eq!(
            finite,
            vec![3.0, 2.0, 1.0],
            "finite distances pop furthest-first regardless of the NaN"
        );
    }
}
