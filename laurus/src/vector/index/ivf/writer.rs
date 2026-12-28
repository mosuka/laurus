//! IVF (Inverted File) index builder for memory-efficient search.

use std::collections::HashSet;
use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::error::{LaurusError, Result};
use crate::storage::Storage;
use crate::util::alloc_bounds::checked_capacity;
use crate::vector::core::distance::DistanceMetric;
use crate::vector::core::field::{VectorIndexKind, quantizer_support_error};
use crate::vector::core::quantization::QuantizationMethod;
use crate::vector::core::vector::{Vector, l2_norm};
use crate::vector::index::IvfIndexConfig;
use crate::vector::index::f16_storage::{f16_row_size, write_f16_row};
use crate::vector::index::field::LegacyVectorFieldWriter;
use crate::vector::index::format::{
    QuantHeader, VERSION_FIELD_DICT, VectorSegmentHeader, build_field_dict, record_prefix_size,
};
use crate::vector::index::quantized_io::{
    quantize_into, quantized_record_payload_size, read_dequantized_vector,
    train_quant_params_or_neutral, write_quantized_record,
};
use crate::vector::index::rerank_sidecar::write_sidecar_streaming;
use crate::vector::index::row::{Row, check_vector, rows_of};
use crate::vector::writer::{VectorIndexWriter, VectorIndexWriterConfig};
use serde::{Deserialize, Serialize};

/// Fixed seed for the IVF k-means RNG (Issue #847).
///
/// k-means++ initialization and cluster splitting need randomness only
/// for their statistical properties, not unpredictability, so training
/// uses a deterministic generator seeded with this constant — the same
/// rationale as the HNSW level RNG (Issue #841 / #842, following
/// Lucene's `DEFAULT_RAND_SEED = 42`). Same input → same centroids and
/// assignments, bit for bit, on any number of threads (Issue #2076), making
/// builds reproducible and construction benchmarks stable.
const KMEANS_RNG_SEED: u64 = 42;

/// How many vectors [`Clustering::mean_of`] adds up in one sum, before
/// it adds up the sums (Issue #2076).
///
/// The parts are the same on any number of threads, and so is the mean. The
/// sums of a cluster's parts take a thousandth of the memory of its vectors.
/// And no `f32` adds up many more values than this, which would round the
/// last ones off: the mean of a million values of 0.1 would be 0.101.
const MEAN_PART: usize = 1024;

/// CSR (compressed-sparse-row) view over the buffered vectors' cluster
/// assignment (Issue #629). `order` is a permutation of indices into
/// [`IvfIndexWriter::vectors`], grouped by cluster and sorted by `doc_id`
/// within each cluster; `offsets[i]..offsets[i+1]` bounds cluster `i`'s
/// slice of `order`. `offsets` always has length `cluster_count() + 1`
/// (a single `0` when there are zero clusters), mirroring the on-disk CSR
/// convention already used by [`BlockMaxData`](crate::lexical::index::structures::dictionary::block_max_data::BlockMaxData).
///
/// `order`'s indices are valid only while the `vectors` they index are
/// still buffered — [`IvfIndexWriter::close`] clears this alongside
/// `vectors` so a stale, unindexable permutation is never read (see its
/// doc comment).
#[derive(Debug, Default, Clone)]
struct IvfInvertedLists {
    offsets: Vec<usize>,
    order: Vec<u32>,
}

impl IvfInvertedLists {
    /// Group the indices of `assignments`, the cluster of each vector, by
    /// cluster. Each cluster keeps them in ascending order.
    ///
    /// # Arguments
    ///
    /// * `assignments` - The cluster of each vector, below `n_clusters`.
    /// * `n_clusters` - The number of clusters.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidOperation`] if there are more vectors
    /// than a `u32` can index.
    fn group(assignments: &[usize], n_clusters: usize) -> Result<Self> {
        if assignments.len() > u32::MAX as usize {
            return Err(LaurusError::InvalidOperation(format!(
                "Vector count {} exceeds u32::MAX",
                assignments.len()
            )));
        }

        // Counting sort: one O(n) pass to count per-cluster membership, a
        // prefix sum to derive `offsets`, then a second O(n) pass to scatter
        // into `order`.
        let mut counts = vec![0usize; n_clusters];
        for &cluster in assignments {
            counts[cluster] += 1;
        }
        let mut offsets = Vec::with_capacity(n_clusters + 1);
        offsets.push(0usize);
        for &count in &counts {
            offsets.push(offsets.last().expect("just pushed") + count);
        }
        let mut cursor = offsets.clone();
        let mut order = vec![0u32; assignments.len()];
        for (i, &cluster) in assignments.iter().enumerate() {
            order[cursor[cluster]] = i as u32;
            cursor[cluster] += 1;
        }
        Ok(Self { offsets, order })
    }

    fn cluster_count(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// The `(u64, u16)`-index slice for cluster `idx`, or `&[]` if `idx`
    /// is out of range.
    fn cluster(&self, idx: usize) -> &[u32] {
        match (self.offsets.get(idx), self.offsets.get(idx + 1)) {
            (Some(&start), Some(&end)) => &self.order[start..end],
            _ => &[],
        }
    }

    fn clear(&mut self) {
        self.offsets.clear();
        self.order.clear();
    }

    fn shrink_to_fit(&mut self) {
        self.offsets.shrink_to_fit();
        self.order.shrink_to_fit();
    }
}

#[derive(Debug)]
/// Builder for IVF vector indexes (memory-efficient search).
pub struct IvfIndexWriter {
    index_config: IvfIndexConfig,
    writer_config: VectorIndexWriterConfig,
    storage: Option<Arc<dyn Storage>>,
    path: String,
    centroids: Vec<Vector>,              // Cluster centroids
    inverted_lists: IvfInvertedLists,    // Per-cluster CSR view into `vectors`
    vectors: Vec<(u64, String, Vector)>, // All vectors (used during construction)
    /// The doc ids present in `vectors`, so that `delete_document` only
    /// scans the buffer when the id is actually buffered. The store
    /// deletes before every add, almost always with a fresh id (#1405).
    buffered_ids: HashSet<u64>,
    is_finalized: bool,
    total_vectors_to_add: Option<usize>,
    next_vec_id: u64,
    /// The cluster-count ceiling the caller configured (via
    /// [`IvfIndexConfig::n_clusters`], [`Self::with_ivf_params`], or
    /// [`Self::set_expected_vector_count`]) — never mutated by training.
    /// `train_centroids` clamps the *effective* `index_config.n_clusters`
    /// down to `min(configured_n_clusters, vectors.len())` for training and
    /// serialization, but this field is what that clamp is always computed
    /// from, so the effective count recovers (rather than staying
    /// permanently shrunk) once the corpus grows past it again (Issue #889
    /// PR-5).
    configured_n_clusters: usize,
}

impl IvfIndexWriter {
    /// Create a new IVF index builder.
    ///
    /// # Arguments
    ///
    /// * `config` - Vector index configuration
    /// * `n_clusters` - Number of clusters (cells) to create (typical: sqrt(n_vectors))
    /// * `n_probe` - Least number of clusters to search (typical: 1-10, higher = more accurate but slower)
    pub fn new(
        index_config: IvfIndexConfig,
        writer_config: VectorIndexWriterConfig,
        path: impl Into<String>,
    ) -> Result<Self> {
        let configured_n_clusters = index_config.n_clusters;
        Ok(Self {
            index_config,
            writer_config,
            storage: None,
            path: path.into(),

            centroids: Vec::new(),
            inverted_lists: IvfInvertedLists::default(),
            vectors: Vec::new(),
            buffered_ids: HashSet::new(),
            is_finalized: false,
            total_vectors_to_add: None,
            next_vec_id: 0,
            configured_n_clusters,
        })
    }

    /// Create a new IVF index builder with storage.
    /// Create a new IVF index builder with storage.
    ///
    /// If an existing index file is found on disk, its vectors are loaded
    /// into the writer so that the next commit preserves them. This
    /// prevents data loss across multiple commit cycles.
    pub fn with_storage(
        index_config: IvfIndexConfig,
        writer_config: VectorIndexWriterConfig,
        path: impl Into<String>,
        storage: Arc<dyn Storage>,
    ) -> Result<Self> {
        let path = path.into();
        let file_name = format!("{}.ivf", path);
        if storage.try_file_exists(&file_name)? {
            return Self::load(index_config, writer_config, storage, &path);
        }

        let configured_n_clusters = index_config.n_clusters;
        Ok(Self {
            index_config,
            writer_config,
            storage: Some(storage),
            path,
            centroids: Vec::new(),
            inverted_lists: IvfInvertedLists::default(),
            vectors: Vec::new(),
            buffered_ids: HashSet::new(),
            is_finalized: false,
            total_vectors_to_add: None,
            next_vec_id: 0,
            configured_n_clusters,
        })
    }

    /// Convert this writer into a doc-centric field writer adapter.
    pub fn into_field_writer(self, field_name: impl Into<String>) -> LegacyVectorFieldWriter<Self> {
        LegacyVectorFieldWriter::new(field_name, self)
    }

    /// Load an existing IVF index from storage.
    pub fn load(
        index_config: IvfIndexConfig,
        writer_config: VectorIndexWriterConfig,
        storage: Arc<dyn Storage>,
        path: &str,
    ) -> Result<Self> {
        use std::io::{Read, Seek};

        // Open the index file
        let file_name = format!("{}.ivf", path);
        let mut input = storage.open_input(&file_name)?;

        // Ground truth for bounding allocations sized from unverified header
        // counts below (Issue #806). This writer load path runs no checksum
        // verification, so every count is unverified.
        let file_size = input.size()?;

        // Read metadata
        let mut num_vectors_buf = [0u8; 4];
        input.read_exact(&mut num_vectors_buf)?;
        let num_vectors = u32::from_le_bytes(num_vectors_buf) as usize;

        let mut dimension_buf = [0u8; 4];
        input.read_exact(&mut dimension_buf)?;
        let dimension = u32::from_le_bytes(dimension_buf) as usize;

        let mut n_clusters_buf = [0u8; 4];
        input.read_exact(&mut n_clusters_buf)?;
        let n_clusters = u32::from_le_bytes(n_clusters_buf) as usize;

        let mut n_probe_buf = [0u8; 4];
        input.read_exact(&mut n_probe_buf)?;
        let _n_probe = u32::from_le_bytes(n_probe_buf) as usize;

        if dimension != index_config.dimension {
            return Err(LaurusError::InvalidOperation(format!(
                "Dimension mismatch: expected {}, found {}",
                index_config.dimension, dimension
            )));
        }

        // Read centroids. Each centroid serializes as `dimension` f32 values
        // (4 bytes each), so bounding `n_clusters` by that stride also bounds
        // each per-centroid `vec![0.0f32; dimension]` allocation (Issue #806).
        let centroids_remaining =
            file_size.saturating_sub(input.stream_position().map_err(LaurusError::Io)?);
        checked_capacity(
            n_clusters,
            (dimension as u64).saturating_mul(4),
            centroids_remaining,
            "ivf centroids",
        )?;
        let mut centroids = Vec::with_capacity(n_clusters);
        for _ in 0..n_clusters {
            let mut values = vec![0.0f32; dimension];
            for value in &mut values {
                let mut value_buf = [0u8; 4];
                input.read_exact(&mut value_buf)?;
                *value = f32::from_le_bytes(value_buf);
            }
            centroids.push(Vector::new(values));
        }

        // Read the Issue #481 Stage 1 vector segment header (LVS1).
        // Pre-Stage-1 segments are rejected with IncompatibleFormat.
        // Matched by reference so `header` (version + field dictionary,
        // Issue #633) stays alive for the record parse below.
        // Issue #921: pass the bytes physically left in the file so the
        // header's PQ codebook allocation is bounded before it reserves.
        let header_available =
            file_size.saturating_sub(input.stream_position().map_err(LaurusError::Io)?);
        let header = VectorSegmentHeader::read_from(&mut input, header_available)?;
        // `None` = Float16 (Issue #623), which has no params.
        let params = match &header.quant {
            QuantHeader::Scalar8Bit(p) => Some(*p),
            QuantHeader::Float16 => None,
            QuantHeader::ProductQuantization { .. } => {
                return Err(crate::error::LaurusError::NotImplemented(
                    "Product quantization (Issue #481 Stage 3) is HNSW-only; \
                     the IVF writer does not support PQ segments yet"
                        .to_string(),
                ));
            }
            #[cfg(feature = "pq-fastscan")]
            QuantHeader::ProductQuantizationFastScan { .. } => {
                return Err(crate::error::LaurusError::NotImplemented(
                    "PQ FastScan (#695) is HNSW-only; the IVF writer does not \
                     support PQ FastScan segments"
                        .to_string(),
                ));
            }
        };

        // Read inverted lists, dequantizing each record back to f32
        // for the in-memory writer state.
        // Bytes left for the inverted-list section (Issue #806). Each record
        // is at least doc_id (8) + field_name_len (4) + the fixed quantized
        // payload (dim int8 + 8 meta); each cluster serializes at least its
        // list_size (4 bytes).
        let lists_remaining =
            file_size.saturating_sub(input.stream_position().map_err(LaurusError::Io)?);
        let payload_size = match params {
            Some(_) => quantized_record_payload_size(dimension),
            None => crate::vector::index::f16_storage::f16_row_size(dimension),
        };
        let record_stride = record_prefix_size(header.version) + payload_size as u64;
        checked_capacity(n_clusters, 4, lists_remaining, "ivf cluster lists")?;
        // `num_vectors` is a separate header field and is still unverified,
        // so bound it against the same record section before reserving
        // (Issue #806).
        checked_capacity(
            num_vectors,
            record_stride,
            lists_remaining,
            "ivf num_vectors",
        )?;
        // Records are read directly into `vectors` in their on-disk order
        // (cluster-grouped, doc_id-sorted within each cluster), so `order`
        // is simply the identity permutation over that order — no
        // separate per-cluster staging + flatten pass needed.
        let mut vectors = Vec::with_capacity(num_vectors);
        let mut offsets = Vec::with_capacity(n_clusters + 1);
        offsets.push(0usize);
        for _ in 0..n_clusters {
            let mut list_size_buf = [0u8; 4];
            input.read_exact(&mut list_size_buf)?;
            let list_size = u32::from_le_bytes(list_size_buf) as usize;
            checked_capacity(list_size, record_stride, lists_remaining, "ivf list_size")?;

            for _ in 0..list_size {
                let mut doc_id_buf = [0u8; 8];
                input.read_exact(&mut doc_id_buf)?;
                let doc_id = u64::from_le_bytes(doc_id_buf);

                // Field reference: dictionary id (v3+) or inline name.
                let field_name =
                    header.read_record_field(&mut input, lists_remaining, "ivf field_name_len")?;

                // Read the payload and decode it to f32.
                let values = match &params {
                    Some(params) => read_dequantized_vector(&mut input, dimension, params)?,
                    None => crate::vector::index::f16_storage::read_f16_row(&mut input, dimension)?,
                };

                vectors.push((doc_id, field_name, Vector::new(values)));
            }
            offsets.push(vectors.len());
        }
        let order: Vec<u32> = (0..vectors.len() as u32).collect();
        let inverted_lists = IvfInvertedLists { offsets, order };

        // Calculate next_vec_id from loaded vectors
        let max_id = vectors.iter().map(|(id, _, _)| *id).max().unwrap_or(0);
        let next_vec_id = if num_vectors > 0 { max_id + 1 } else { 0 };
        let buffered_ids = vectors.iter().map(|(id, _, _)| *id).collect();

        let configured_n_clusters = index_config.n_clusters;
        Ok(Self {
            index_config,
            writer_config,
            storage: Some(storage),
            path: path.to_string(),

            centroids,
            inverted_lists,
            vectors,
            buffered_ids,
            is_finalized: true,
            total_vectors_to_add: Some(num_vectors),
            next_vec_id,
            configured_n_clusters,
        })
    }

    /// Set IVF-specific parameters.
    pub fn with_ivf_params(mut self, n_clusters: usize, n_probe: usize) -> Self {
        self.index_config.n_clusters = n_clusters;
        self.configured_n_clusters = n_clusters;
        self.index_config.n_probe = n_probe;
        self
    }

    /// Set the expected total number of vectors (for progress tracking).
    ///
    /// Also updates the cluster-count ceiling ([`Self::with_ivf_params`]'s
    /// `n_clusters`, or the configured default) to a size-appropriate
    /// default, since the caller is stating a new expectation about the
    /// eventual corpus size.
    pub fn set_expected_vector_count(&mut self, count: usize) {
        self.total_vectors_to_add = Some(count);
        // Adjust number of clusters based on dataset size
        self.index_config.n_clusters = Self::compute_default_clusters(count);
        self.configured_n_clusters = self.index_config.n_clusters;
    }

    /// Compute default number of clusters based on dataset size.
    fn compute_default_clusters(n_vectors: usize) -> usize {
        // Rule of thumb: sqrt(n_vectors), with reasonable min/max bounds
        let clusters = (n_vectors as f64).sqrt() as usize;
        clusters.clamp(10, 10000)
    }

    /// Validate vectors before adding them.
    fn validate_vectors(&self, vectors: &[(u64, String, Vector)]) -> Result<()> {
        vectors.iter().try_for_each(|(doc_id, _, vector)| {
            check_vector(*doc_id, &vector.data, self.index_config.dimension)
        })
    }

    /// Normalize vectors if configured to do so.
    fn normalize_vectors(&self, vectors: &mut [(u64, String, Vector)]) {
        if !self.index_config.normalize_vectors {
            return;
        }

        #[cfg(not(target_arch = "wasm32"))]
        if self.writer_config.parallel_build && vectors.len() > 100 {
            vectors.par_iter_mut().for_each(|(_, _, vector)| {
                vector.normalize();
            });
            return;
        }

        for (_, _, vector) in vectors {
            vector.normalize();
        }
    }

    /// A clustering, without centroids yet, of `rows`, those of the buffer.
    fn clustering<'a>(&self, rows: &'a [Row<'a>]) -> Clustering<'a> {
        Clustering::new(&self.index_config, self.writer_config.parallel_build, rows)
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

    /// Get IVF parameters.
    pub fn ivf_params(&self) -> (usize, usize) {
        (self.index_config.n_clusters, self.index_config.n_probe)
    }

    /// Get centroids.
    pub fn centroids(&self) -> &[Vector] {
        &self.centroids
    }
}

/// Puts the rows of a segment into clusters with k-means.
struct Clustering<'a> {
    metric: DistanceMetric,
    dimension: usize,
    /// Whether to use all threads for more than 1000 rows.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    parallel_build: bool,
    rows: &'a [Row<'a>],
    centroids: Vec<Vector>,
}

impl<'a> Clustering<'a> {
    /// A clustering of `rows`, without centroids yet, by the metric of the
    /// field that `config` is of.
    fn new(config: &IvfIndexConfig, parallel_build: bool, rows: &'a [Row<'a>]) -> Self {
        Self {
            metric: config.distance_metric,
            dimension: config.dimension,
            parallel_build,
            rows,
            centroids: Vec::new(),
        }
    }

    /// Train centroids using k-means clustering.
    ///
    /// # Arguments
    ///
    /// * `most_clusters` - The cluster count the caller asks for. There are
    ///   never more clusters than rows.
    ///
    /// # Errors
    ///
    /// Returns an error if there are more rows than a `u32` can index.
    fn train_centroids(&mut self, most_clusters: usize) -> Result<()> {
        self.centroids.clear();
        if self.rows.is_empty() {
            // Issue #889 PR-6: a segmented force-merge can legitimately
            // reduce a merge window to zero surviving vectors (every
            // document in it was logically deleted). Represent that as
            // zero clusters rather than erroring — `build_inverted_lists`,
            // `write`, and every reader/searcher already handle
            // `n_clusters == 0` gracefully (their loops just run zero
            // times), so there is nothing downstream left to special-case.
            return Ok(());
        }

        // Initialize centroids with k-means++. Issue #889 PR-5: clamp to the
        // available corpus instead of hard-erroring.
        self.init_centroids_kmeans_plus_plus(most_clusters.min(self.rows.len()).max(1));

        // Run k-means iterations
        let max_iterations = 100;
        let convergence_threshold = 1e-6;

        for _iteration in 0..max_iterations {
            let old_centroids = self.centroids.clone();

            // Assign vectors to clusters
            let assignments = self.assign_vectors_to_clusters();

            // Update centroids
            self.update_centroids(&assignments)?;

            // Check for convergence
            let convergence = self.compute_convergence(&old_centroids);
            if convergence < convergence_threshold {
                break;
            }
        }

        Ok(())
    }

    /// Initialize centroids using k-means++ algorithm.
    fn init_centroids_kmeans_plus_plus(&mut self, n_clusters: usize) {
        use rand::prelude::*;
        // Deterministic training RNG (Issue #847); see KMEANS_RNG_SEED.
        let mut rng = rand::rngs::StdRng::seed_from_u64(KMEANS_RNG_SEED);

        let rows = self.rows;
        let copy = |idx: usize| Vector::new(rows[idx].values.to_vec());

        // Choose first centroid randomly
        let first_idx = rng.random_range(0..self.rows.len());
        self.centroids.push(copy(first_idx));

        // Running minimum distance from each vector to its nearest
        // chosen centroid (Issue #622). The textbook k-means++
        // formulation folds only the NEWEST centroid into the running
        // minimum on each pick — O(n·d) per pick, O(n·k·d) total —
        // replacing the previous full recompute over all chosen
        // centroids per pick, which was O(n·k²·d). `f32::min` over the
        // same distance values is exact, so the per-pick weights (and
        // therefore the RNG sampling sequence and the chosen centroids)
        // are bit-identical to the previous implementation.
        let mut min_dists: Vec<f32> = vec![f32::INFINITY; self.rows.len()];

        // Choose remaining centroids with probability proportional to squared distance
        for _ in 1..n_clusters {
            // Fold the most recently chosen centroid into the running
            // minima (the only centroid the previous minima have not
            // seen yet).
            let newest = self
                .centroids
                .last()
                .expect("k-means++ always has at least the first centroid")
                .clone();
            self.fold_min_dists(&newest, &mut min_dists);

            // Weights are accumulated serially in vector order so the
            // floating-point sums match the previous implementation.
            let mut distances = Vec::with_capacity(self.rows.len());
            let mut total_weight = 0.0;
            for &min_dist in &min_dists {
                let weight = min_dist * min_dist;
                distances.push(weight);
                total_weight += weight;
            }

            if total_weight == 0.0 {
                // Fallback to random selection
                let idx = rng.random_range(0..self.rows.len());
                self.centroids.push(copy(idx));
                continue;
            }

            // Select next centroid based on weighted probability
            let target = rng.random::<f32>() * total_weight;
            let mut cumsum = 0.0;
            let mut selected = false;

            for (i, &weight) in distances.iter().enumerate() {
                cumsum += weight;
                if cumsum >= target {
                    self.centroids.push(copy(i));
                    selected = true;
                    break;
                }
            }

            // Fallback: floating-point precision may prevent cumsum from reaching target
            if !selected {
                self.centroids.push(copy(rows.len() - 1));
            }
        }
    }

    /// Fold `centroid` into the per-vector running minimum distances
    /// used by k-means++ initialization (Issue #622).
    ///
    /// Runs the per-vector scan in parallel under the same gate as
    /// [`Self::assign_vectors_to_clusters`] (`parallel_build` and more
    /// than 1000 rows; always serial on wasm32). Each element update is
    /// independent, so the parallel result is bit-identical to the serial
    /// one.
    ///
    /// # Arguments
    ///
    /// * `centroid` - The newest chosen centroid.
    /// * `min_dists` - Per-vector running minima, updated in place.
    fn fold_min_dists(&self, centroid: &Vector, min_dists: &mut [f32]) {
        // Distance errors contribute `INFINITY`, which leaves the
        // running minimum unchanged — the same effect the previous
        // implementation's `unwrap_or(f32::INFINITY)` had.
        let fold = |(min_dist, row): (&mut f32, &Row<'_>)| {
            let dist = clustering_distance(self.metric, row.values, &centroid.data)
                .unwrap_or(f32::INFINITY);
            *min_dist = min_dist.min(dist);
        };

        #[cfg(not(target_arch = "wasm32"))]
        if self.parallel_build && self.rows.len() as u64 > 1000 {
            min_dists
                .par_iter_mut()
                .zip(self.rows.par_iter())
                .for_each(fold);
            return;
        }

        min_dists.iter_mut().zip(self.rows.iter()).for_each(fold);
    }

    /// Assign each vector to its nearest cluster.
    fn assign_vectors_to_clusters(&self) -> Vec<usize> {
        #[cfg(not(target_arch = "wasm32"))]
        if self.parallel_build && self.rows.len() as u64 > 1000 {
            return self
                .rows
                .par_iter()
                .map(|row| self.find_nearest_centroid(row.values))
                .collect();
        }

        self.rows
            .iter()
            .map(|row| self.find_nearest_centroid(row.values))
            .collect()
    }

    /// Find the index of the nearest centroid for a vector.
    fn find_nearest_centroid(&self, vector: &[f32]) -> usize {
        let mut best_cluster = 0;
        let mut best_distance = f32::INFINITY;

        for (i, centroid) in self.centroids.iter().enumerate() {
            if let Ok(distance) = clustering_distance(self.metric, vector, &centroid.data)
                && distance < best_distance
            {
                best_distance = distance;
                best_cluster = i;
            }
        }

        best_cluster
    }

    /// Move each centroid to the mean of the vectors assigned to it. One
    /// without any stays where it is.
    ///
    /// The vectors are grouped by cluster first, so that a cluster has only
    /// the sums of [`Self::mean_of`], rather than one for each part that all
    /// the vectors are split into. Those took more memory than the vectors
    /// (Issue #2076).
    ///
    /// Runs in parallel under the same gate as
    /// [`Self::assign_vectors_to_clusters`], with the same result.
    ///
    /// # Arguments
    ///
    /// * `assignments` - The cluster of each row.
    ///
    /// # Errors
    ///
    /// Returns an error if there are more vectors than a `u32` can index.
    fn update_centroids(&mut self, assignments: &[usize]) -> Result<()> {
        let members = IvfInvertedLists::group(assignments, self.centroids.len())?;
        let means = self.means_of(&members);
        for (centroid, mean) in self.centroids.iter_mut().zip(means) {
            if let Some(mean) = mean {
                *centroid = mean;
            }
        }
        Ok(())
    }

    /// The mean of each cluster of `members`, `None` for one without
    /// vectors.
    fn means_of(&self, members: &IvfInvertedLists) -> Vec<Option<Vector>> {
        let mean = |cluster| self.mean_of(members.cluster(cluster));

        #[cfg(not(target_arch = "wasm32"))]
        if self.parallel_build && self.rows.len() as u64 > 1000 {
            return (0..members.cluster_count())
                .into_par_iter()
                .map(mean)
                .collect();
        }

        (0..members.cluster_count()).map(mean).collect()
    }

    /// The mean of the rows that `members` index, or `None` when there are
    /// none.
    fn mean_of(&self, members: &[u32]) -> Option<Vector> {
        let mut sums = self.sums_of_parts(members).into_iter();
        let mut mean = sums.next()?;
        for sum in sums {
            add_to(&mut mean, &sum);
        }
        for value in &mut mean {
            *value /= members.len() as f32;
        }
        Some(Vector::new(mean))
    }

    /// The sum of every [`MEAN_PART`] of the rows that `members` index, in
    /// their order.
    fn sums_of_parts(&self, members: &[u32]) -> Vec<Vec<f32>> {
        let sum = |part: &[u32]| {
            let mut sum = vec![0.0_f32; self.dimension];
            for &idx in part {
                add_to(&mut sum, self.rows[idx as usize].values);
            }
            sum
        };

        #[cfg(not(target_arch = "wasm32"))]
        if self.parallel_build && members.len() > MEAN_PART {
            return members.par_chunks(MEAN_PART).map(sum).collect();
        }

        members.chunks(MEAN_PART).map(sum).collect()
    }

    /// Compute convergence metric between old and new centroids.
    fn compute_convergence(&self, old_centroids: &[Vector]) -> f32 {
        if old_centroids.len() != self.centroids.len() {
            return f32::INFINITY;
        }

        let mut total_movement = 0.0;

        for (old, new) in old_centroids.iter().zip(self.centroids.iter()) {
            if let Ok(distance) = clustering_distance(self.metric, &old.data, &new.data) {
                total_movement += distance;
            }
        }

        total_movement / self.centroids.len() as f32
    }

    /// Build inverted lists by assigning vectors to clusters.
    ///
    /// Issue #629: represents the result as a CSR permutation
    /// (`IvfInvertedLists`) instead of `n_clusters` owned
    /// `Vec<(u64, String, Vector)>` copies.
    fn build_inverted_lists(&self) -> Result<IvfInvertedLists> {
        let n_clusters = self.centroids.len();

        // Assignment pass: reuses the already-parallelized
        // `assign_vectors_to_clusters` (previously only used by
        // `train_centroids`'s Lloyd loop) instead of a serial
        // `find_nearest_centroid` loop of its own.
        let assignments = self.assign_vectors_to_clusters();

        // Each cluster gets its rows in their order, before the doc_id sort
        // below.
        let mut lists = IvfInvertedLists::group(&assignments, n_clusters)?;

        // Sort each cluster window by document ID. Must be a *stable*
        // sort: multiple fields of the same doc_id (or exact duplicate
        // records prior to merge-time dedup) can land in the same
        // cluster, and the previous per-list `sort_by_key` (also stable)
        // resolved ties by original insertion order.
        #[cfg(not(target_arch = "wasm32"))]
        if self.parallel_build && self.rows.len() as u64 > 1000 {
            let offsets = &lists.offsets;
            let mut rest = lists.order.as_mut_slice();
            let mut windows: Vec<&mut [u32]> = Vec::with_capacity(n_clusters);
            for i in 0..n_clusters {
                let width = offsets[i + 1] - offsets[i];
                let (window, remainder) = rest.split_at_mut(width);
                windows.push(window);
                rest = remainder;
            }
            windows.par_iter_mut().for_each(|window| {
                window.sort_by_key(|&idx| self.rows[idx as usize].doc_id);
            });
            return Ok(lists);
        }

        for i in 0..n_clusters {
            let (start, end) = (lists.offsets[i], lists.offsets[i + 1]);
            lists.order[start..end].sort_by_key(|&idx| self.rows[idx as usize].doc_id);
        }

        Ok(lists)
    }
}

/// The distance that vectors are put into clusters by.
///
/// That is `metric`, the one of the index, but the cosine distance for
/// [`DistanceMetric::DotProduct`]: vectors with about the same direction
/// belong together, however long they are (Issue #2090). The inner product
/// itself does not work as a distance here. The longest centroids are the
/// nearest to nearly every vector, so that a few clusters take most of the
/// vectors. And it is below zero for vectors that are alike, so that
/// k-means takes the first round for the last one, and k-means++ prefers
/// the vectors next to a centroid it has.
///
/// Vectors without a length have no direction, and belong together: the
/// inner product of each with any query is zero. The cosine distance of
/// two of them is 1, though, as from any other vector, so that k-means++
/// would take one after the other for a centroid, and k-means would never
/// see such a centroid at rest.
///
/// The centroids are the means of the vectors as they are, not of unit
/// vectors, and a search still compares them with the query by the inner
/// product: that of a mean is the average of those of its vectors.
fn clustering_distance(metric: DistanceMetric, a: &[f32], b: &[f32]) -> Result<f32> {
    if metric != DistanceMetric::DotProduct {
        return metric.distance(a, b);
    }
    let distance = DistanceMetric::Cosine.distance(a, b)?;
    // Hardly any other two vectors are at 1, so few lengths are taken.
    if distance == 1.0 && l2_norm(a) == 0.0 && l2_norm(b) == 0.0 {
        return Ok(0.0);
    }
    Ok(distance)
}

/// Add `values` to `sum`, component by component.
fn add_to(sum: &mut [f32], values: &[f32]) {
    for (sum, &value) in sum.iter_mut().zip(values) {
        *sum += value;
    }
}

/// Statistics for a single IVF cluster.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterStats {
    pub cluster_id: usize,
    pub count: usize,
    pub avg_distance: f32,
}

impl IvfIndexWriter {
    /// Get statistics for each cluster in the index.
    pub fn get_cluster_stats(&self) -> Vec<ClusterStats> {
        if !self.is_finalized || self.centroids.is_empty() {
            return Vec::new();
        }

        let mut stats = Vec::with_capacity(self.centroids.len());

        for (i, centroid) in self.centroids.iter().enumerate() {
            let window = self.inverted_lists.cluster(i);
            let count = window.len();
            let total_dist: f32 = window
                .iter()
                .map(|&idx| {
                    let vec = &self.vectors[idx as usize].2;
                    self.index_config
                        .distance_metric
                        .distance(&vec.data, &centroid.data)
                        .unwrap_or(0.0)
                })
                .sum();

            stats.push(ClusterStats {
                cluster_id: i,
                count,
                avg_distance: if count > 0 {
                    total_dist / count as f32
                } else {
                    0.0
                },
            });
        }

        stats
    }

    /// Merge sparse clusters into their nearest neighbors.
    pub fn merge_sparse_clusters(&mut self, threshold: usize) -> Result<usize> {
        if !self.is_finalized || self.centroids.is_empty() {
            return Ok(0);
        }

        let stats = self.get_cluster_stats();
        let sparse_indices: Vec<usize> = stats
            .iter()
            .filter(|s| s.count < threshold)
            .map(|s| s.cluster_id)
            .collect();

        if sparse_indices.is_empty() || sparse_indices.len() == self.centroids.len() {
            return Ok(0);
        }

        let non_sparse_indices: Vec<usize> = stats
            .iter()
            .filter(|s| s.count >= threshold)
            .map(|s| s.cluster_id)
            .collect();

        let metric = self.index_config.distance_metric;
        let merged_count = sparse_indices.len();
        let mut moves = Vec::new();

        for &sparse_idx in &sparse_indices {
            let sparse_centroid = &self.centroids[sparse_idx];
            let mut best_target = non_sparse_indices[0];
            let mut best_dist = f32::INFINITY;

            for &target_idx in &non_sparse_indices {
                if let Ok(dist) = clustering_distance(
                    metric,
                    &sparse_centroid.data,
                    &self.centroids[target_idx].data,
                ) && dist < best_dist
                {
                    best_dist = dist;
                    best_target = target_idx;
                }
            }
            moves.push((sparse_idx, best_target));
        }

        // Rebuild the CSR permutation: walk surviving (non-sparse)
        // clusters in ascending old-index order; each survivor's new
        // window is its own records followed by every sparse cluster
        // absorbed into it (in ascending old sparse-index order, i.e.
        // `moves`' own order) -- reproducing exactly the order the
        // previous `Vec<Vec<_>>::append`-based implementation produced.
        let mut new_offsets = Vec::with_capacity(non_sparse_indices.len() + 1);
        let mut new_order = Vec::with_capacity(self.inverted_lists.order.len());
        new_offsets.push(0);
        for &target_idx in &non_sparse_indices {
            new_order.extend_from_slice(self.inverted_lists.cluster(target_idx));
            for &(sparse_idx, move_target) in &moves {
                if move_target == target_idx {
                    new_order.extend_from_slice(self.inverted_lists.cluster(sparse_idx));
                }
            }
            new_offsets.push(new_order.len());
        }

        let mut new_centroids = Vec::with_capacity(non_sparse_indices.len());
        for &i in &non_sparse_indices {
            new_centroids.push(self.centroids[i].clone());
        }

        self.centroids = new_centroids;
        self.inverted_lists = IvfInvertedLists {
            offsets: new_offsets,
            order: new_order,
        };
        self.index_config.n_clusters = self.centroids.len();

        // Update centroids for the merged clusters (re-average)
        let rows = rows_of(&self.vectors);
        let clustering = self.clustering(&rows);
        for i in 0..self.centroids.len() {
            if let Some(mean) = clustering.mean_of(self.inverted_lists.cluster(i)) {
                self.centroids[i] = mean;
            }
        }

        Ok(merged_count)
    }

    /// Split dense clusters into multiple clusters using K-means (k=2).
    pub fn split_dense_clusters(&mut self, threshold: usize) -> Result<usize> {
        if !self.is_finalized || self.centroids.is_empty() {
            return Ok(0);
        }

        let stats = self.get_cluster_stats();
        let dense_indices: Vec<usize> = stats
            .iter()
            .filter(|s| s.count > threshold)
            .map(|s| s.cluster_id)
            .collect();

        if dense_indices.is_empty() {
            return Ok(0);
        }

        let mut additional_clusters = 0;
        let mut new_centroids = Vec::new();
        let mut new_offsets = Vec::with_capacity(self.centroids.len() + dense_indices.len() + 1);
        let mut new_order = Vec::with_capacity(self.inverted_lists.order.len());
        new_offsets.push(0);

        for i in 0..self.centroids.len() {
            if dense_indices.contains(&i) {
                let window = self.inverted_lists.cluster(i);
                if window.len() < 2 {
                    // Cannot split
                    new_centroids.push(self.centroids[i].clone());
                    new_order.extend_from_slice(window);
                    new_offsets.push(new_order.len());
                    continue;
                }

                // Perform k=2 split
                let (c1, c2, to_second) = self.split_cluster_kmeans_k2(window)?;

                new_centroids.push(c1);
                for (&idx, &second) in window.iter().zip(&to_second) {
                    if !second {
                        new_order.push(idx);
                    }
                }
                new_offsets.push(new_order.len());

                new_centroids.push(c2);
                for (&idx, &second) in window.iter().zip(&to_second) {
                    if second {
                        new_order.push(idx);
                    }
                }
                new_offsets.push(new_order.len());

                additional_clusters += 1;
            } else {
                new_centroids.push(self.centroids[i].clone());
                new_order.extend_from_slice(self.inverted_lists.cluster(i));
                new_offsets.push(new_order.len());
            }
        }

        self.centroids = new_centroids;
        self.inverted_lists = IvfInvertedLists {
            offsets: new_offsets,
            order: new_order,
        };
        self.index_config.n_clusters = self.centroids.len();

        Ok(additional_clusters)
    }

    /// Split a cluster into two using K-means.
    ///
    /// `window` holds indices into `self.vectors` for the cluster being
    /// split. Returns the two new centroids and a same-length,
    /// same-order `Vec<bool>` saying whether each `window` entry belongs
    /// to the second cluster (mirrors `window`'s indexing so the caller
    /// can partition it with a single `zip`).
    fn split_cluster_kmeans_k2(&self, window: &[u32]) -> Result<(Vector, Vector, Vec<bool>)> {
        use rand::prelude::*;
        // Deterministic training RNG (Issue #847); see KMEANS_RNG_SEED.
        let mut rng = rand::rngs::StdRng::seed_from_u64(KMEANS_RNG_SEED);

        // Pick two initial centroids
        let idx1 = rng.random_range(0..window.len());
        let mut idx2 = rng.random_range(0..window.len());
        while idx1 == idx2 && window.len() > 1 {
            idx2 = rng.random_range(0..window.len());
        }

        let mut c1 = self.vectors[window[idx1] as usize].2.clone();
        let mut c2 = self.vectors[window[idx2] as usize].2.clone();

        // Simple 10 iterations of K-means: assign against the current
        // centroids, then recompute centroids from that assignment.
        for _ in 0..10 {
            let assignment = self.assign_to_two(window, &c1, &c2);
            if let Some(mean1) = self.mean_of_partition(window, &assignment, false) {
                c1 = mean1;
            }
            if let Some(mean2) = self.mean_of_partition(window, &assignment, true) {
                c2 = mean2;
            }
        }

        // Final assignment against the fully-updated centroids (mirrors
        // the previous implementation's separate post-loop pass).
        let final_assignment = self.assign_to_two(window, &c1, &c2);
        Ok((c1, c2, final_assignment))
    }

    /// Assign each `window` entry to `c1` (`false`) or `c2` (`true`).
    #[allow(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "intentionally mirrors the previous `if d1 < d2 { first } else { second }`, \
                  which also puts a NaN distance (unreachable in practice: validate_vectors \
                  rejects NaN/infinity input, and distance() errors are already replaced with \
                  f32::INFINITY above) into the second partition"
    )]
    fn assign_to_two(&self, window: &[u32], c1: &Vector, c2: &Vector) -> Vec<bool> {
        let metric = self.index_config.distance_metric;
        window
            .iter()
            .map(|&idx| {
                let vec = &self.vectors[idx as usize].2.data;
                let d1 = clustering_distance(metric, vec, &c1.data).unwrap_or(f32::INFINITY);
                let d2 = clustering_distance(metric, vec, &c2.data).unwrap_or(f32::INFINITY);
                !(d1 < d2)
            })
            .collect()
    }

    /// Mean vector of `window` entries whose `assignment` matches
    /// `to_second`, or `None` if none match (mirrors the previous
    /// "keep the old centroid when a partition is empty" behavior).
    fn mean_of_partition(
        &self,
        window: &[u32],
        assignment: &[bool],
        to_second: bool,
    ) -> Option<Vector> {
        let dim = self.index_config.dimension;
        let mut sum = vec![0.0f32; dim];
        let mut count = 0usize;
        for (&idx, &second) in window.iter().zip(assignment) {
            if second == to_second {
                let vec = &self.vectors[idx as usize].2;
                for (j, &val) in vec.data.iter().enumerate() {
                    sum[j] += val;
                }
                count += 1;
            }
        }
        if count == 0 {
            None
        } else {
            Some(Vector::new(sum.iter().map(|&s| s / count as f32).collect()))
        }
    }
    // optimize method moved to VectorIndexWriter trait implementation
}

#[async_trait::async_trait]
impl VectorIndexWriter for IvfIndexWriter {
    fn next_vector_id(&self) -> u64 {
        self.next_vec_id
    }

    fn build(&mut self, mut vectors: Vec<(u64, String, Vector)>) -> Result<()> {
        if self.is_finalized {
            self.is_finalized = false;
        }

        self.validate_vectors(&vectors)?;
        self.normalize_vectors(&mut vectors);

        // Update next_vec_id
        if let Some(max_id) = vectors.iter().map(|(id, _, _)| *id).max()
            && max_id >= self.next_vec_id
        {
            self.next_vec_id = max_id + 1;
        }

        self.buffered_ids = vectors.iter().map(|(id, _, _)| *id).collect();
        self.vectors = vectors;
        self.total_vectors_to_add = Some(self.vectors.len());

        // Cluster-count clamping now happens uniformly in `train_centroids`
        // (Issue #889 PR-5), regardless of whether vectors arrived via
        // `build` or `add_vectors`.
        self.check_memory_limit()?;
        Ok(())
    }

    fn add_vectors(&mut self, mut vectors: Vec<(u64, String, Vector)>) -> Result<()> {
        if self.is_finalized {
            self.is_finalized = false;
        }

        self.validate_vectors(&vectors)?;
        self.normalize_vectors(&mut vectors);

        // Update next_vec_id
        if let Some(max_id) = vectors.iter().map(|(id, _, _)| *id).max()
            && max_id >= self.next_vec_id
        {
            self.next_vec_id = max_id + 1;
        }

        self.buffered_ids
            .extend(vectors.iter().map(|(id, _, _)| *id));
        self.vectors.extend(vectors);
        self.check_memory_limit()?;
        Ok(())
    }

    fn finalize(&mut self) -> Result<()> {
        if self.is_finalized {
            return Ok(());
        }

        // `train_centroids` handles the empty-vectors case itself (Issue
        // #889 PR-6: zero clusters, not an error) — no separate guard
        // needed here.
        let rows = rows_of(&self.vectors);
        let mut clustering = self.clustering(&rows);
        clustering.train_centroids(self.configured_n_clusters)?;

        // Build inverted lists
        self.inverted_lists = clustering.build_inverted_lists()?;
        self.centroids = clustering.centroids;

        // Issue #889 PR-5: `configured_n_clusters` is the ceiling the caller
        // asked for and is never mutated by training, so the effective
        // count recovers as the corpus grows across successive
        // `add_vectors` calls rather than staying permanently shrunk once a
        // small commit clamps it down.
        self.index_config.n_clusters = self.centroids.len();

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
                8 + // doc_id
            self.index_config.dimension * 4 + // f32 values
            std::mem::size_of::<Vector>()
                // Vector struct overhead
            );

        // Centroid memory
        let centroid_memory = self.centroids.len()
            * (self.index_config.dimension * 4 + std::mem::size_of::<Vector>());

        // Inverted list overhead: the CSR permutation itself (Issue #629).
        let inverted_list_memory = self.inverted_lists.offsets.len() * std::mem::size_of::<usize>()
            + self.inverted_lists.order.len() * std::mem::size_of::<u32>();

        let metadata_memory = self.vectors.len() * 64;

        vector_memory + centroid_memory + inverted_list_memory + metadata_memory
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
            &rows_of(&self.vectors),
            &self.centroids,
            &self.inverted_lists,
        )
    }

    fn has_storage(&self) -> bool {
        self.storage.is_some()
    }

    fn delete_document(&mut self, doc_id: u64) -> Result<()> {
        if self.is_finalized {
            self.is_finalized = false;
        }
        if self.buffered_ids.remove(&doc_id) {
            self.vectors.retain(|(id, _, _)| *id != doc_id);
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
        self.buffered_ids.clear();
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
        self.buffered_ids.clear();
        // `inverted_lists.order` permutes into `self.vectors` (Issue
        // #629); clearing it here keeps `get_cluster_stats` (whose only
        // guard is `is_finalized`, which this method sets to `true`
        // without going through `build_inverted_lists`) from indexing
        // the now-empty `vectors` with a stale permutation.
        self.inverted_lists.clear();
        self.is_finalized = true;
        Ok(())
    }

    fn is_closed(&self) -> bool {
        self.is_finalized && self.vectors.is_empty()
    }

    fn optimize(&mut self) -> Result<()> {
        if !self.is_finalized {
            return Err(LaurusError::InvalidOperation(
                "Index must be finalized before optimization".to_string(),
            ));
        }

        // Rebalance clusters if they're too uneven
        let total_vectors = self.vectors.len();
        let avg_vectors_per_cluster = total_vectors / self.index_config.n_clusters.max(1);
        let sparse_threshold = avg_vectors_per_cluster / 4;
        let dense_threshold = avg_vectors_per_cluster * 4;

        self.merge_sparse_clusters(sparse_threshold.max(2))?;
        self.split_dense_clusters(dense_threshold)?;

        // For now, just compact memory
        self.vectors.shrink_to_fit();
        self.centroids.shrink_to_fit();
        self.inverted_lists.shrink_to_fit();

        Ok(())
    }

    fn build_reader(&self) -> Result<Arc<dyn crate::vector::reader::VectorIndexReader>> {
        use crate::vector::index::ivf::reader::IvfIndexReader;

        let storage = self.storage.as_ref().ok_or_else(|| {
            LaurusError::InvalidOperation("Cannot build reader: storage not configured".to_string())
        })?;

        let reader = IvfIndexReader::load(
            storage.clone(),
            &self.path,
            self.index_config.distance_metric,
        )?;

        Ok(Arc::new(reader))
    }
}

impl IvfIndexWriter {
    /// Cluster the vectors of a segment and write it, without a writer's
    /// buffer (Issue #2076).
    ///
    /// # Arguments
    ///
    /// * `storage` - Where to write the segment.
    /// * `path` - Its name, without an extension.
    /// * `config` - The config of the field. A segment of fewer vectors has
    ///   fewer clusters than its `n_clusters`.
    /// * `parallel_build` - Whether to use all threads for more than 1000
    ///   vectors.
    /// * `rows` - Its vectors, one per document and field, normalized if the
    ///   config says so.
    ///
    /// # Errors
    ///
    /// Returns an error if an IVF index does not support the quantizer of
    /// the field, there are more rows than a `u32` can count, or the storage
    /// fails.
    pub(crate) fn write_rows(
        storage: &dyn Storage,
        path: &str,
        config: &IvfIndexConfig,
        parallel_build: bool,
        rows: Vec<Row<'_>>,
    ) -> Result<()> {
        let mut clustering = Clustering::new(config, parallel_build, &rows);
        clustering.train_centroids(config.n_clusters)?;
        let lists = clustering.build_inverted_lists()?;
        let centroids = clustering.centroids;
        Self::write_segment(storage, path, config, &rows, &centroids, &lists)
    }

    /// Write a segment, and its f32 sidecar if the field has one.
    ///
    /// # Arguments
    ///
    /// * `storage` - Where to write it.
    /// * `path` - Its name, without an extension.
    /// * `config` - The config of the field.
    /// * `rows` - Its vectors.
    /// * `centroids` - The centroids of its clusters.
    /// * `lists` - The rows of each cluster, in the order to write them in.
    ///
    /// # Errors
    ///
    /// Returns an error if an IVF index does not support the quantizer of
    /// the field, there are more rows than a `u32` can count, or the storage
    /// fails.
    fn write_segment(
        storage: &dyn Storage,
        path: &str,
        config: &IvfIndexConfig,
        rows: &[Row<'_>],
        centroids: &[Vector],
        lists: &IvfInvertedLists,
    ) -> Result<()> {
        use std::io::Write;

        // Field definitions reject this (Issue #1457); refuse here as well so
        // a config built directly cannot store int8 under a PQ quantizer.
        if let Some(reason) =
            quantizer_support_error(VectorIndexKind::Ivf, config.quantization_method)
        {
            return Err(LaurusError::InvalidOperation(reason));
        }

        // Write to a temp file and atomically rename into place (Issue #889,
        // matching HNSW's #784 pattern) so a crash mid-write leaves the
        // previously committed `.ivf` intact instead of a truncated,
        // unreadable segment.
        let file_name = format!("{path}.ivf");
        let tmp_name = format!("{path}.ivf.tmp");
        let mut output = storage.create_output(&tmp_name)?;

        // Write metadata
        let vector_count: u32 = rows.len().try_into().map_err(|_| {
            LaurusError::InvalidOperation(format!("Vector count {} exceeds u32::MAX", rows.len()))
        })?;
        output.write_all(&vector_count.to_le_bytes())?;
        output.write_all(&(config.dimension as u32).to_le_bytes())?;
        output.write_all(&(centroids.len() as u32).to_le_bytes())?;
        output.write_all(&(config.n_probe as u32).to_le_bytes())?;

        // Write centroids (kept as f32 - they're cluster centers used
        // for partition assignment at search time, not part of the
        // segment vector data the LVS1 header describes).
        for centroid in centroids {
            for value in centroid.data.iter() {
                output.write_all(&value.to_le_bytes())?;
            }
        }

        debug_assert_eq!(
            centroids.len(),
            lists.cluster_count(),
            "centroid count must match the CSR cluster count"
        );
        // The LVS1 header's `vector_count` (written above from
        // `rows.len()`) and every downstream count derived from
        // `lists.order` (the record count below, and the
        // rerank sidecar's vector count) must agree, or the segment or
        // its sidecar becomes unreadable. Today they agree only via a
        // non-local invariant in `build_inverted_lists` (`order` is
        // always sized to `rows.len()`); this documents and
        // enforces it (Issue #1151).
        debug_assert_eq!(
            lists.order.len(),
            rows.len(),
            "CSR order must cover every row exactly once"
        );

        // Per-segment field-name dictionary (Issue #633): ids assigned in
        // first-appearance order over the cluster-grouped emission order
        // below.
        let (field_dict, field_ids) =
            build_field_dict(lists.order.iter().map(|&idx| rows[idx as usize].field))?;
        let dimension = config.dimension;
        let float16 = config.quantization_method == QuantizationMethod::Float16;

        // Issue #623: Float16 has nothing to train. Otherwise (Issue #481
        // Stage 1, Step 7) train per-segment SQ params on ALL vectors
        // across ALL inverted lists (segment-wide single (offset, scale)
        // pair). PQ never gets here: it was refused above.
        // `lists.order` is already in cluster-grouped
        // emission order (Issue #629).
        let params = if float16 {
            VectorSegmentHeader::float16()
                .with_field_dict(field_dict)
                .write_to(&mut output)?;
            None
        } else {
            let params = train_quant_params_or_neutral(
                lists.order.iter().map(|&idx| rows[idx as usize].values),
            )?;
            VectorSegmentHeader::scalar_8bit(params)
                .with_version(VERSION_FIELD_DICT)
                .with_field_dict(field_dict)
                .write_to(&mut output)?;
            Some(params)
        };

        // Write the inverted lists, encoding each record in place as its
        // cluster window is walked (Issue #1151: no per-record allocation).
        let mut scratch = Vec::with_capacity(f16_row_size(dimension));
        for i in 0..lists.cluster_count() {
            let window = lists.cluster(i);
            output.write_all(&(window.len() as u32).to_le_bytes())?;
            for &idx in window {
                let row = &rows[idx as usize];
                output.write_all(&row.doc_id.to_le_bytes())?;
                output.write_all(&field_ids[row.field].to_le_bytes())?;
                match &params {
                    // Quantized payload (dim int8 + sum_q + norm_q).
                    Some(params) => {
                        let meta = quantize_into(params, dimension, row.values, &mut scratch)?;
                        write_quantized_record(&mut output, &scratch, meta)?;
                    }
                    None => write_f16_row(&mut output, dimension, row.values, &mut scratch)?,
                }
            }
        }

        // Close with an fsync BEFORE the rename (mirrors HNSW's #882 review
        // fix): a flush alone leaves the content in the page cache, so a
        // power loss could surface a published-but-hollow segment file.
        output.close()?;
        storage.rename_file(&tmp_name, &file_name)?;

        // Stage 2 (Issue #481, extended to IVF by #650 PR-2 / #932): emit
        // the optional LRS1 rerank sidecar alongside the main int8 segment.
        // The payload walks `lists.order` again — the same
        // cluster-grouped order the records above were emitted in — so
        // the reader's (sidecar position) -> (record position) mapping is
        // the identity, mirroring HNSW.
        if let Some(rerank_kind) = config.rerank_storage {
            let sidecar_name = format!("{}.f32", file_name);
            let sidecar_tmp = format!("{}.f32.tmp", file_name);
            let mut sidecar_out = storage.create_output(&sidecar_tmp)?;
            write_sidecar_streaming(
                &mut sidecar_out,
                rerank_kind,
                config.dimension as u32,
                lists.order.iter().map(|&idx| rows[idx as usize].values),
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random vector corpus (no thread RNG).
    fn lcg_vectors(count: usize, dim: usize) -> Vec<(u64, String, Vector)> {
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        (0..count)
            .map(|i| {
                let data: Vec<f32> = (0..dim)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
                    })
                    .collect();
                (i as u64, "f".to_string(), Vector::new(data))
            })
            .collect()
    }

    /// Issue #1457: a PQ config is refused instead of being written as
    /// Scalar8Bit, and nothing is left in storage.
    #[test]
    fn write_refuses_product_quantization() {
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = IvfIndexConfig {
            dimension: 4,
            n_clusters: 2,
            n_probe: 2,
            quantization_method: QuantizationMethod::ProductQuantization { subvector_count: 2 },
            ..Default::default()
        };
        let mut writer = IvfIndexWriter::with_storage(
            config,
            VectorIndexWriterConfig::default(),
            "test",
            storage.clone(),
        )
        .unwrap();
        writer.add_vectors(lcg_vectors(8, 4)).unwrap();
        writer.finalize().unwrap();

        let err = writer.write().unwrap_err();
        assert!(
            matches!(&err, LaurusError::InvalidOperation(m)
                if m.starts_with("IVF does not support quantizer ProductQuantization")),
            "unexpected error: {err:?}"
        );
        assert!(!storage.file_exists("test.ivf"));
        assert!(!storage.file_exists("test.ivf.tmp"));
    }

    /// Issues #847, #2076: with the seeded k-means RNG, trainings over the
    /// same input make the same centroids, bit for bit, and the same
    /// clusters, one after the other or on any number of threads.
    #[test]
    fn kmeans_training_is_deterministic_with_seeded_rng() {
        type Clusters = (Vec<Vec<u32>>, Vec<Vec<u64>>);

        fn train(count: usize, n_clusters: usize, parallel_build: bool) -> Clusters {
            let config = IvfIndexConfig {
                dimension: 16,
                n_clusters,
                n_probe: 2,
                ..Default::default()
            };
            let writer_config = VectorIndexWriterConfig {
                parallel_build,
                ..Default::default()
            };
            let mut writer = IvfIndexWriter::new(config, writer_config, "determinism").unwrap();
            writer.add_vectors(lcg_vectors(count, 16)).unwrap();
            writer.finalize().unwrap();
            clusters(&writer)
                .into_iter()
                .map(|(centroid, ids)| (centroid.iter().map(|x| x.to_bits()).collect(), ids))
                .unzip()
        }

        // Above 1000 vectors, the training runs in parallel. With two
        // clusters of them, so do the parts of a cluster.
        for (count, n_clusters) in [(500, 8), (3000, 8), (5000, 2)] {
            let (centroids, ids) = train(count, n_clusters, false);
            assert_eq!(centroids.len(), n_clusters);
            assert!(count != 5000 || ids.iter().all(|ids| ids.len() > MEAN_PART));
            for threads in [1, 2, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let (other_centroids, other_ids) = pool.install(|| train(count, n_clusters, true));
                assert_eq!(
                    centroids, other_centroids,
                    "the centroids of {count} vectors on {threads} threads"
                );
                assert_eq!(
                    ids, other_ids,
                    "the clusters of {count} vectors on {threads} threads"
                );
            }
        }
    }

    /// The mean of a large cluster is as exact as that of a small one: a
    /// single `f32` sum of a million values would be off by one percent.
    #[test]
    fn the_mean_of_many_vectors_is_exact() {
        for parallel_build in [false, true] {
            let config = IvfIndexConfig {
                dimension: 2,
                ..Default::default()
            };
            let writer_config = VectorIndexWriterConfig {
                parallel_build,
                ..Default::default()
            };
            let mut writer = IvfIndexWriter::new(config, writer_config, "mean").unwrap();
            writer.vectors = vec![(0, "f".to_string(), Vector::new(vec![0.1, -0.7]))];
            let rows = rows_of(&writer.vectors);
            let clustering = writer.clustering(&rows);
            let mean = clustering.mean_of(&vec![0; 1_000_000]).unwrap();
            for (mean, value) in mean.data.iter().zip([0.1, -0.7]) {
                assert!((mean / value - 1.0).abs() < 1e-4, "{mean} for {value}");
            }
            assert!(clustering.mean_of(&[]).is_none());
        }
    }

    /// A round of the training moves a centroid to the mean of its vectors,
    /// and leaves one without any where it is.
    #[test]
    fn a_centroid_moves_to_the_mean_of_its_vectors() {
        let config = IvfIndexConfig {
            dimension: 2,
            ..Default::default()
        };
        let mut writer =
            IvfIndexWriter::new(config, VectorIndexWriterConfig::default(), "means").unwrap();
        let at = |x: f32, y: f32| Vector::new(vec![x, y]);
        writer.vectors = [at(1.0, 2.0), at(5.0, 5.0), at(2.0, 6.0)]
            .into_iter()
            .zip(0..)
            .map(|(vector, id)| (id, "f".to_string(), vector))
            .collect();
        let rows = rows_of(&writer.vectors);
        let mut clustering = writer.clustering(&rows);
        clustering.centroids = vec![at(0.0, 0.0), at(9.0, 9.0), at(4.0, 4.0)];
        clustering.update_centroids(&[0, 2, 0]).unwrap();
        let centroids: Vec<&[f32]> = clustering.centroids.iter().map(|c| &c.data[..]).collect();
        assert_eq!(centroids, [[1.5, 4.0], [9.0, 9.0], [5.0, 5.0]]);
    }

    /// A writer of `metric` over `vectors`, with its clusters made.
    fn clustered(
        metric: DistanceMetric,
        n_clusters: usize,
        vectors: Vec<(u64, String, Vector)>,
    ) -> IvfIndexWriter {
        let config = IvfIndexConfig {
            dimension: vectors[0].2.dimension(),
            distance_metric: metric,
            n_clusters,
            normalize_vectors: false,
            ..Default::default()
        };
        let mut writer =
            IvfIndexWriter::new(config, VectorIndexWriterConfig::default(), "clusters").unwrap();
        writer.add_vectors(vectors).unwrap();
        writer.finalize().unwrap();
        writer
    }

    /// The centroids of the clusters, and the ids of the vectors in each.
    fn clusters(writer: &IvfIndexWriter) -> Vec<(Vec<f32>, Vec<u64>)> {
        let ids = |cluster| {
            let window = writer.inverted_lists.cluster(cluster).iter();
            window.map(|&i| writer.vectors[i as usize].0).collect()
        };
        let centroids = writer.centroids.iter().enumerate();
        centroids.map(|(i, c)| (c.data.to_vec(), ids(i))).collect()
    }

    /// Issue #2090: only the inner product is no measure to cluster by.
    #[test]
    fn dot_product_clusters_by_direction_and_the_other_metrics_by_themselves() {
        let (a, b) = (Vector::new(vec![1.0, 2.0]), Vector::new(vec![30.0, 10.0]));
        let zero = Vector::new(vec![0.0, 0.0]);
        for (metric, expected) in [
            (DistanceMetric::Cosine, DistanceMetric::Cosine),
            (DistanceMetric::Euclidean, DistanceMetric::Euclidean),
            (DistanceMetric::Manhattan, DistanceMetric::Manhattan),
            (DistanceMetric::DotProduct, DistanceMetric::Cosine),
            (DistanceMetric::Angular, DistanceMetric::Angular),
        ] {
            for (a, b) in [(&a, &b), (&a, &zero), (&zero, &a)] {
                assert_eq!(
                    clustering_distance(metric, &a.data, &b.data).unwrap(),
                    expected.distance(&a.data, &b.data).unwrap(),
                    "{metric:?}"
                );
            }
            // Two vectors without a length: the same as all others by Cosine
            // and Angular, but alike for the clusters of a DotProduct index.
            let of_two_zeros = match metric {
                DistanceMetric::DotProduct => 0.0,
                metric => metric.distance(&zero.data, &zero.data).unwrap(),
            };
            let distance = clustering_distance(metric, &zero.data, &zero.data).unwrap();
            assert_eq!(distance, of_two_zeros, "{metric:?}");
        }
    }

    /// `count` vectors around each of three axes, all on the same side of the
    /// origin, with lengths up to a hundred times apart. The group of a vector
    /// is its id modulo 3.
    fn three_directions(count: usize) -> Vec<(u64, String, Vector)> {
        let vectors = lcg_vectors(3 * count, 6).into_iter().enumerate();
        vectors
            .map(|(i, (id, field, noise))| {
                let (group, step) = (i % 3, i / 3);
                let length = 100.0_f32.powf(step as f32 / (count - 1) as f32);
                let mut data: Vec<f32> = noise.data.iter().map(|x| 0.3 + 0.1 * x).collect();
                data[group] += 1.0;
                data.iter_mut().for_each(|x| *x *= length);
                (id, field, Vector::new(data))
            })
            .collect()
    }

    /// The ids in the clusters of `writer`, in the order of their first ids.
    fn sorted_ids(writer: &IvfIndexWriter) -> Vec<Vec<u64>> {
        let mut ids: Vec<Vec<u64>> = clusters(writer).into_iter().map(|c| c.1).collect();
        ids.sort();
        ids
    }

    /// Issue #2090: vectors with about the same direction share a cluster,
    /// whether they are short or a hundred times as long. The long ones do
    /// not draw the others to them, and no cluster is left empty.
    #[test]
    fn dot_product_keeps_vectors_of_all_lengths_with_their_direction() {
        let writer = clustered(DistanceMetric::DotProduct, 3, three_directions(20));
        let group = |group: u64| -> Vec<u64> { (0..20).map(|step| 3 * step + group).collect() };
        assert_eq!(sorted_ids(&writer), [group(0), group(1), group(2)]);
    }

    /// Issue #2090: vectors without a length get one cluster, however many
    /// there are. They neither take the place of other clusters, nor pull a
    /// centroid to the origin, nor keep k-means from its end.
    #[test]
    fn dot_product_keeps_vectors_without_a_length_in_one_cluster() {
        let mut vectors = three_directions(20);
        vectors.extend((60..100).map(|id| (id, "f".to_string(), Vector::new(vec![0.0; 6]))));
        let writer = clustered(DistanceMetric::DotProduct, 4, vectors);
        let group = |group: u64| -> Vec<u64> { (0..20).map(|step| 3 * step + group).collect() };
        let without_length = (60..100).collect();
        assert_eq!(
            sorted_ids(&writer),
            [group(0), group(1), group(2), without_length]
        );
        let centroids = writer.centroids.clone();
        assert!(centroids.iter().any(|c| c.data.iter().all(|x| *x == 0.0)));
        // The threshold of k-means.
        let mut clustering = writer.clustering(&[]);
        clustering.centroids = centroids.clone();
        assert!(clustering.compute_convergence(&centroids) < 1e-6);
    }

    /// Issue #2090: the clusters of a `DotProduct` index are those that
    /// `Cosine` makes of the same vectors, in every step that makes them: the
    /// first centroids, the rounds of k-means and their end, and the merges
    /// and the splits of clusters.
    #[test]
    fn dot_product_and_cosine_make_the_same_clusters() {
        let vectors: Vec<(u64, String, Vector)> = lcg_vectors(400, 8)
            .into_iter()
            .map(|(id, field, vector)| {
                let length = 100.0_f32.powf((id * 7 % 400) as f32 / 400.0);
                let data = vector.data.iter().map(|x| (x + 0.3) * length).collect();
                (id, field, Vector::new(data))
            })
            .collect();
        let mut dot = clustered(DistanceMetric::DotProduct, 24, vectors.clone());
        let mut cosine = clustered(DistanceMetric::Cosine, 24, vectors);
        assert_eq!(clusters(&dot), clusters(&cosine), "trained");

        // Thresholds between the sizes of the clusters, so that some of them
        // are merged, and some split.
        let mut sizes: Vec<usize> = clusters(&dot).iter().map(|(_, ids)| ids.len()).collect();
        sizes.sort_unstable();
        for writer in [&mut dot, &mut cosine] {
            assert!(writer.merge_sparse_clusters(sizes[8]).unwrap() > 0);
        }
        assert_eq!(clusters(&dot), clusters(&cosine), "merged");
        for writer in [&mut dot, &mut cosine] {
            assert!(writer.split_dense_clusters(sizes[16]).unwrap() > 0);
        }
        assert_eq!(clusters(&dot), clusters(&cosine), "split");
    }

    /// Issue #889 PR-6: finalizing a writer with zero buffered vectors must
    /// succeed with zero clusters instead of erroring — the segmented
    /// force-merge path can legitimately reduce a merge window to zero
    /// surviving vectors when every document in it was deleted.
    #[test]
    fn finalize_on_empty_vectors_succeeds_with_zero_clusters() {
        let config = IvfIndexConfig {
            dimension: 4,
            n_clusters: 8,
            n_probe: 1,
            ..Default::default()
        };
        let mut writer =
            IvfIndexWriter::new(config, VectorIndexWriterConfig::default(), "empty_merge").unwrap();

        writer.finalize().unwrap();
        assert_eq!(writer.centroids().len(), 0);
        assert_eq!(writer.ivf_params().0, 0, "n_clusters must be reset to 0");
    }

    /// Issue #629: the per-cluster doc_id sort in `build_inverted_lists`
    /// must be *stable* -- multiple records sharing a doc_id (distinct
    /// fields of the same document, all landing in the same cluster)
    /// must keep their original relative order, matching the previous
    /// per-list `sort_by_key` (also stable).
    #[test]
    fn build_inverted_lists_sorts_stably_preserving_insertion_order_on_doc_id_ties() {
        let config = IvfIndexConfig {
            dimension: 1,
            n_clusters: 1,
            n_probe: 1,
            normalize_vectors: false,
            ..Default::default()
        };
        let mut writer =
            IvfIndexWriter::new(config, VectorIndexWriterConfig::default(), "stability").unwrap();

        // A run large enough to force real quicksort-style partitioning
        // (a handful of elements can accidentally stay in order even
        // under an unstable sort, e.g. via insertion-sort fallback for
        // tiny slices). Interleave three duplicate doc_ids so ties are
        // scattered across partitions, not adjacent.
        let mut input = Vec::new();
        let expected_tag_order_within_ties: Vec<u64> = (0..60).map(|i| i % 3).collect();
        for (i, &tag) in expected_tag_order_within_ties.iter().enumerate() {
            // doc_id cycles through {10, 20, 30}; `tag` (0/1/2) also
            // tracks *which occurrence* of that doc_id this is, encoded
            // into the field name so we can recover insertion order.
            let doc_id = 10 * (tag + 1);
            input.push((doc_id, format!("occ{i}"), Vector::new(vec![0.0])));
        }
        writer.add_vectors(input.clone()).unwrap();
        writer.finalize().unwrap();

        let window = writer.inverted_lists.cluster(0);
        let occurrences: Vec<&str> = window
            .iter()
            .map(|&idx| writer.vectors[idx as usize].1.as_str())
            .collect();
        let expected: Vec<&str> = {
            let mut by_doc_id: Vec<(u64, &str)> = input
                .iter()
                .map(|(id, field, _)| (*id, field.as_str()))
                .collect();
            by_doc_id.sort_by_key(|&(id, _)| id); // stable: ties keep insertion order
            by_doc_id.into_iter().map(|(_, field)| field).collect()
        };
        assert_eq!(
            occurrences, expected,
            "records sharing a doc_id must stay in their original insertion order"
        );
    }

    /// Issue #629: with zero clusters, `IvfInvertedLists::offsets` must be
    /// `[0]` (length 1, `cluster_count() == 0`), not empty -- an empty
    /// `offsets` would make `cluster_count()`'s `saturating_sub(1)` also
    /// read `0` by luck, but `cluster(0)` would then read past the end
    /// via `offsets.get(1)` returning `None` for the WRONG reason (no
    /// element at all, rather than "index out of the valid range").
    #[test]
    fn build_inverted_lists_zero_clusters_has_single_offset() {
        let config = IvfIndexConfig {
            dimension: 4,
            n_clusters: 8,
            n_probe: 1,
            ..Default::default()
        };
        let mut writer =
            IvfIndexWriter::new(config, VectorIndexWriterConfig::default(), "zero_clusters")
                .unwrap();

        writer.finalize().unwrap();

        assert_eq!(writer.inverted_lists.offsets, vec![0]);
        assert_eq!(writer.inverted_lists.cluster_count(), 0);
        assert_eq!(writer.inverted_lists.cluster(0), &[] as &[u32]);
    }

    /// Issue #629: `IvfInvertedLists::cluster` must return `&[]` for any
    /// out-of-range index, including exactly `cluster_count()` (the
    /// off-by-one a naive `offsets[idx]` would get wrong) and indices far
    /// beyond it.
    #[test]
    fn cluster_out_of_range_returns_empty_slice() {
        let config = IvfIndexConfig {
            dimension: 2,
            n_clusters: 3,
            n_probe: 1,
            normalize_vectors: false,
            ..Default::default()
        };
        let mut writer =
            IvfIndexWriter::new(config, VectorIndexWriterConfig::default(), "out_of_range")
                .unwrap();
        writer.add_vectors(lcg_vectors(30, 2)).expect("add_vectors");
        writer.finalize().unwrap();

        let cluster_count = writer.inverted_lists.cluster_count();
        assert!(cluster_count > 0);
        assert_eq!(writer.inverted_lists.cluster(cluster_count), &[] as &[u32]);
        assert_eq!(
            writer.inverted_lists.cluster(cluster_count + 1000),
            &[] as &[u32]
        );
    }

    /// Issue #629: `order` is a permutation into `self.vectors`, so
    /// `close()` (which clears `vectors` while forcing `is_finalized =
    /// true`, bypassing `build_inverted_lists`) must also clear the CSR --
    /// otherwise `get_cluster_stats()` would index the now-empty `vectors`
    /// with stale indices and panic. Before Issue #629 this was merely
    /// stale-but-harmless (each cluster owned its own copy); the
    /// permutation representation turns it into a real out-of-bounds risk.
    #[test]
    fn get_cluster_stats_after_close_does_not_panic() {
        let config = IvfIndexConfig {
            dimension: 2,
            n_clusters: 3,
            n_probe: 1,
            normalize_vectors: false,
            ..Default::default()
        };
        let mut writer =
            IvfIndexWriter::new(config, VectorIndexWriterConfig::default(), "close_safety")
                .unwrap();
        writer.add_vectors(lcg_vectors(30, 2)).expect("add_vectors");
        writer.finalize().unwrap();
        assert!(!writer.get_cluster_stats().is_empty());

        writer.close().unwrap();

        // `close()` does not clear `centroids`, so `get_cluster_stats`'s
        // `is_finalized`/`centroids.is_empty()` guard still lets it
        // proceed -- the property under test is that it does not panic
        // indexing the now-empty `vectors`, reporting zero members per
        // cluster instead.
        let stats = writer.get_cluster_stats();
        assert!(!stats.is_empty());
        assert!(
            stats.iter().all(|s| s.count == 0),
            "no vectors remain after close(), so every cluster must report zero members"
        );
    }

    fn buffer_config() -> IvfIndexConfig {
        IvfIndexConfig {
            dimension: 2,
            n_clusters: 2,
            normalize_vectors: false,
            ..Default::default()
        }
    }

    fn buffer_writer() -> IvfIndexWriter {
        IvfIndexWriter::new(buffer_config(), VectorIndexWriterConfig::default(), "test").unwrap()
    }

    fn vector(doc_id: u64, x: f32) -> (u64, String, Vector) {
        (doc_id, "v".to_string(), Vector::new(vec![x, 1.0]))
    }

    /// (doc id, first component) of every buffered vector, in buffer order.
    fn buffered(writer: &IvfIndexWriter) -> Vec<(u64, f32)> {
        writer
            .vectors
            .iter()
            .map(|(id, _, v)| (*id, v.data[0]))
            .collect()
    }

    /// `buffered_ids` must name exactly the doc ids in `vectors`.
    fn assert_ids_in_step(writer: &IvfIndexWriter) {
        let expected: HashSet<u64> = writer.vectors.iter().map(|(id, _, _)| *id).collect();
        assert_eq!(writer.buffered_ids, expected);
    }

    #[test]
    fn delete_removes_a_vector_added_by_add_vectors() {
        let mut writer = buffer_writer();
        writer
            .add_vectors(vec![vector(1, 1.0), vector(2, 2.0), vector(3, 3.0)])
            .unwrap();
        writer.delete_document(2).unwrap();
        assert_eq!(buffered(&writer), vec![(1, 1.0), (3, 3.0)]);
        assert_ids_in_step(&writer);
    }

    #[test]
    fn delete_removes_a_vector_added_by_build() {
        let mut writer = buffer_writer();
        writer.build(vec![vector(1, 1.0), vector(2, 2.0)]).unwrap();
        writer.delete_document(1).unwrap();
        assert_eq!(buffered(&writer), vec![(2, 2.0)]);
        assert_ids_in_step(&writer);
    }

    #[test]
    fn delete_removes_a_vector_loaded_from_storage() {
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut writer = IvfIndexWriter::with_storage(
            buffer_config(),
            VectorIndexWriterConfig::default(),
            "test",
            storage.clone(),
        )
        .unwrap();
        writer
            .add_vectors(vec![vector(1, 1.0), vector(2, 2.0)])
            .unwrap();
        writer.finalize().unwrap();
        writer.write().unwrap();

        let mut loaded = IvfIndexWriter::load(
            buffer_config(),
            VectorIndexWriterConfig::default(),
            storage,
            "test",
        )
        .unwrap();
        assert_ids_in_step(&loaded);
        loaded.delete_document(1).unwrap();
        let ids: Vec<u64> = loaded.vectors.iter().map(|(id, _, _)| *id).collect();
        assert_eq!(ids, vec![2]);
        assert_ids_in_step(&loaded);
    }

    /// A segment with fewer clusters than the config asks for can be loaded
    /// and written again: its header counts the clusters that it has.
    #[test]
    fn a_loaded_segment_can_be_written_again() {
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = IvfIndexConfig {
            n_clusters: 8,
            ..buffer_config()
        };
        let writer_config = VectorIndexWriterConfig::default();
        let new = IvfIndexWriter::with_storage;
        let mut writer = new(
            config.clone(),
            writer_config.clone(),
            "test",
            storage.clone(),
        )
        .unwrap();
        writer
            .add_vectors(vec![vector(1, 1.0), vector(2, 2.0), vector(3, 9.0)])
            .unwrap();
        writer.commit().unwrap();
        let written = clusters(&writer);
        assert_eq!(written.len(), 3);

        for _ in 0..2 {
            let mut loaded = new(
                config.clone(),
                writer_config.clone(),
                "test",
                storage.clone(),
            )
            .unwrap();
            assert_eq!(clusters(&loaded).len(), 3);
            loaded.commit().unwrap();
        }
    }

    /// `add_vectors` buffers the vectors before it checks the memory limit,
    /// so a vector stays buffered after the error and a delete must still
    /// find it.
    #[test]
    fn delete_removes_a_vector_buffered_before_a_memory_limit_error() {
        let writer_config = VectorIndexWriterConfig {
            memory_limit: Some(1),
            ..Default::default()
        };
        let mut writer = IvfIndexWriter::new(buffer_config(), writer_config, "test").unwrap();
        assert!(writer.add_vectors(vec![vector(1, 1.0)]).is_err());
        assert_eq!(buffered(&writer), vec![(1, 1.0)]);
        writer.delete_document(1).unwrap();
        assert!(writer.vectors.is_empty());
        assert_ids_in_step(&writer);
    }

    #[test]
    fn deleting_an_unbuffered_id_unfinalizes_the_writer() {
        let mut writer = buffer_writer();
        writer.add_vectors(vec![vector(1, 1.0)]).unwrap();
        writer.finalize().unwrap();
        writer.delete_document(99).unwrap();
        assert!(!writer.is_finalized);
        assert_eq!(writer.pending_docs(), 1);
    }

    /// The store's upsert (delete, then add) on a buffered document leaves
    /// one copy, the latest, and keeps the other documents in their order,
    /// which k-means++ depends on.
    #[test]
    fn reput_of_a_buffered_vector_keeps_only_the_latest_copy() {
        let mut writer = buffer_writer();
        writer
            .add_vectors(vec![vector(1, 1.0), vector(2, 2.0), vector(3, 3.0)])
            .unwrap();
        writer.delete_document(2).unwrap();
        writer.add_vectors(vec![vector(2, 20.0)]).unwrap();
        assert_eq!(buffered(&writer), vec![(1, 1.0), (3, 3.0), (2, 20.0)]);
        assert_ids_in_step(&writer);
    }

    #[test]
    fn buffered_ids_follow_build_rollback_and_close() {
        let mut writer = buffer_writer();
        writer
            .add_vectors(vec![vector(1, 1.0), vector(2, 2.0)])
            .unwrap();
        writer.build(vec![vector(3, 3.0)]).unwrap();
        assert_ids_in_step(&writer);
        writer.rollback().unwrap();
        assert_ids_in_step(&writer);
        writer.add_vectors(vec![vector(4, 4.0)]).unwrap();
        writer.close().unwrap();
        assert_ids_in_step(&writer);
    }
}
