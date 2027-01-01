//! IVF vector searcher for memory-efficient approximate search.

use std::ops::RangeInclusive;
use std::sync::Arc;

use ahash::AHashSet;

use crate::engine::interrupt::{Interrupt, Site};
use crate::error::{LaurusError, Result};
use crate::vector::core::field::DEFAULT_IVF_N_PROBE;
use crate::vector::core::vector::Vector;
use crate::vector::index::format::resolve_field_id;
use crate::vector::index::ivf::reader::IvfIndexReader;
use crate::vector::reader::VectorIndexReader;
use crate::vector::search::filter_set::FilterSet;
use crate::vector::search::searcher::VectorIndexSearcher;
use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexQueryResults, parallel_scan};

/// IVF (Inverted File) vector searcher that performs approximate search by
/// restricting distance computations to vectors in the nearest clusters.
///
/// It probes the `n_probe` nearest clusters, and goes on to the next nearest
/// ones where those hold fewer vectors to return than the search asks for
/// (Issue #2092).
#[derive(Debug)]
pub struct IvfSearcher {
    index_reader: Arc<dyn VectorIndexReader>,
    /// The least number of clusters to probe during search.
    n_probe: usize,
}

/// How many vectors a filtered search goes through for each document that
/// the filter allows in the segment, before it scores those instead (Issue
/// #2123).
///
/// Going through a vector costs less than scoring one. Over SIFT in 2, 9 and
/// 18 segments, with filters that keep 0.3% to 20%, no search took more than
/// 7% more instructions than with a count over the whole index. With 1 and 2,
/// some took 2.2 and 1.5 times as many: they scored every allowed document
/// where they would soon have found enough. With 8, the searches whose
/// documents are far from the query took up to a quarter more than with 4.
const PASSED_PER_ALLOWED: u64 = 4;

/// A vector of a segment: its document and the id of its field.
type VectorId = (u64, u16);

/// The index of a cluster, and the distance of its centroid to the query.
type RankedCluster = (usize, f32);

/// A scored vector: its document, the id of its field, its similarity and
/// distance, and the vector itself where scoring it decoded it.
type Candidate = (u64, u16, f32, f32, Option<Vector>);

/// What a search may return from a segment.
struct Scope<'a> {
    reader: &'a IvfIndexReader,
    /// The field searched, as an id of the reader's field dictionary, or
    /// `None` for all of them.
    field: Option<u16>,
    filter: Option<&'a FilterSet>,
    /// Whether anything is deleted. Looked at once (Issue #2137), so that
    /// [`Self::returns`] skips the check where nothing is.
    check_deletions: bool,
}

/// The documents that a filter allows in the range of a segment (Issue
/// #2123). It also allows those of the other segments.
struct Allowed<'a> {
    filter: &'a FilterSet,
    doc_id_range: RangeInclusive<u64>,
    /// How many they are, also those that are deleted or have no vector in
    /// the segment.
    count: u64,
}

impl Allowed<'_> {
    /// How many vectors a search goes through to find enough of these
    /// documents, before it scores all of them instead.
    ///
    /// Scoring them gives the exact answer, so waiting longer lowers the
    /// recall. That counts for more where the index has few segments, so it
    /// is at most as many vectors as the filter allows documents in the
    /// whole index: in a single segment, one for each.
    fn worth_passing(&self) -> u64 {
        let here = self.count.saturating_mul(PASSED_PER_ALLOWED);
        here.min(self.filter.len())
    }
}

impl<'a> Scope<'a> {
    /// The documents that the filter allows here, if there is one.
    fn allowed(&self) -> Option<Allowed<'a>> {
        let filter = self.filter?;
        let doc_id_range = self.reader.doc_id_range().unwrap_or(0..=u64::MAX);
        let count = filter.count_in(doc_id_range.clone());
        Some(Allowed {
            filter,
            doc_id_range,
            count,
        })
    }

    /// The vectors of `cluster` in the searched field, also those of
    /// documents that the search may not return.
    fn cluster(&self, cluster: usize) -> impl Iterator<Item = VectorId> + use<'a> {
        let field = self.field;
        self.reader
            .cluster_vectors(cluster)
            .iter()
            .filter(move |&&(_, fid)| field.is_none_or(|field| field == fid))
            .copied()
    }

    /// The documents that are `allowed`, in each searched field, also those
    /// that are deleted or have no vector in this segment.
    fn vectors_of(&self, allowed: &Allowed<'_>) -> impl Iterator<Item = VectorId> {
        let fields = match self.field {
            Some(field) => field..field + 1,
            None => 0..self.reader.field_dict().len() as u16,
        };
        fields.flat_map(|field| {
            let doc_ids = allowed.filter.iter_in(allowed.doc_id_range.clone());
            doc_ids.map(move |doc_id| (doc_id, field))
        })
    }

    /// Whether the filter allows `doc_id` and it is not deleted.
    fn returns(&self, doc_id: u64) -> bool {
        self.filter.is_none_or(|filter| filter.contains(doc_id))
            && !(self.check_deletions && self.reader.is_deleted(doc_id))
    }
}

impl IvfSearcher {
    /// Create a new IVF searcher with the schema's default `n_probe`
    /// ([`DEFAULT_IVF_N_PROBE`], the value an IVF field gets when its schema
    /// omits `n_probe`).
    ///
    /// Most callers should construct the searcher through the index
    /// [`searcher()`](crate::vector::index::VectorIndex::searcher) factory,
    /// which threads the schema-level
    /// [`IvfIndexConfig::n_probe`](crate::vector::index::config::IvfIndexConfig::n_probe)
    /// in via [`Self::with_n_probe`]. It can still be adjusted afterwards
    /// with [`Self::set_n_probe`].
    ///
    /// # Arguments
    ///
    /// * `index_reader` - The underlying vector index reader (must be an
    ///   [`IvfIndexReader`]).
    ///
    /// # Returns
    ///
    /// A new `IvfSearcher` instance.
    pub fn new(index_reader: Arc<dyn VectorIndexReader>) -> Result<Self> {
        Self::with_n_probe(index_reader, DEFAULT_IVF_N_PROBE)
    }

    /// Create a new IVF searcher that probes at least the configured number
    /// of nearest clusters.
    ///
    /// This is the constructor used by the index
    /// [`searcher()`](crate::vector::index::VectorIndex::searcher) factory so
    /// the schema-level
    /// [`IvfIndexConfig::n_probe`](crate::vector::index::config::IvfIndexConfig::n_probe)
    /// is honoured at search time (Issue
    /// [#741](https://github.com/mosuka/laurus/issues/741)). Before this, the
    /// searcher always probed a single cluster regardless of configuration.
    ///
    /// # Arguments
    ///
    /// * `index_reader` - The underlying vector index reader (must be an
    ///   [`IvfIndexReader`]).
    /// * `n_probe` - Least number of nearest clusters to probe during
    ///   search. Higher values improve recall at the cost of query latency.
    ///   The effective count is capped at the number of available clusters,
    ///   and a search probes more of them where these hold fewer vectors to
    ///   return than it asks for.
    ///
    /// # Returns
    ///
    /// A new `IvfSearcher` instance.
    pub fn with_n_probe(index_reader: Arc<dyn VectorIndexReader>, n_probe: usize) -> Result<Self> {
        Ok(Self {
            index_reader,
            n_probe,
        })
    }

    /// Set the least number of clusters to probe during search.
    ///
    /// # Arguments
    ///
    /// * `n_probe` - Least number of nearest clusters to search.
    pub fn set_n_probe(&mut self, n_probe: usize) {
        self.n_probe = n_probe;
    }

    /// Rank the clusters by the distance of their centroids to the query.
    /// Clusters without vectors are left out.
    ///
    /// # Arguments
    ///
    /// * `reader` - The reader of the segment.
    /// * `query` - The query vector.
    /// * `n_probe` - Number of nearest clusters to put first.
    ///
    /// # Returns
    ///
    /// The index of each cluster with its distance: the `n_probe` nearest
    /// ones, then the others, neither in any order among themselves.
    fn rank_clusters(
        reader: &IvfIndexReader,
        query: &Vector,
        n_probe: usize,
    ) -> Vec<RankedCluster> {
        let metric = reader.distance_metric();
        // Distance to every centroid. Kept serial: each item is a single
        // distance computation, so the candidate-scan rayon path (#662)
        // adds more per-job dispatch overhead than it saves here — at
        // K = 2048 parallelising this scan measured ~+9% slower (Issue
        // #668). The centroid count K is ~√N in practice, so the serial
        // scan stays well below where parallelism would pay off.
        let mut clusters: Vec<RankedCluster> = reader
            .centroids()
            .iter()
            .enumerate()
            // A cluster without vectors would only take the place of
            // another one (Issue #2090). k-means leaves some empty where
            // several vectors are equal, or have the same direction.
            .filter(|&(i, _)| !reader.cluster_vectors(i).is_empty())
            .map(|(i, centroid)| {
                let distance = metric
                    .distance(&query.data, &centroid.data)
                    .unwrap_or(f32::MAX);
                (i, distance)
            })
            .collect();

        // Select the `n_probe` nearest centroids. Their relative order is
        // irrelevant — `search()` re-sorts the collected candidates by
        // similarity afterwards — so a full sort (O(K log K)) is wasteful.
        // Partition around the `n_probe`-th smallest distance in O(K) with
        // `select_nth_unstable_by` instead (Issue #668, suggested fix (1)).
        if (1..clusters.len()).contains(&n_probe) {
            clusters.select_nth_unstable_by(n_probe - 1, |a, b| a.1.total_cmp(&b.1));
        }
        clusters
    }

    /// Choose the vectors that a search scores first: those of the
    /// `n_probe` nearest clusters (Issue #741).
    ///
    /// Where the filter allows no more documents here than are wanted, it is
    /// those documents instead: none of them can be left out, as in HNSW
    /// (Issue #738). That is only where it allows no more than the segment
    /// has vectors. Going on through all the clusters costs less than more
    /// documents, most of which are missing from the segment.
    ///
    /// # Arguments
    ///
    /// * `scope` - What the search may return.
    /// * `query` - The query vector.
    /// * `wanted` - How many vectors the search asks for.
    ///
    /// # Returns
    ///
    /// The vectors as `(doc_id, field_id)`, also those that the search may
    /// not return, and the clusters to [go on](Self::go_on) to if they are
    /// too few, with their distances.
    fn probe_clusters(
        &self,
        scope: &Scope<'_>,
        query: &Vector,
        wanted: usize,
    ) -> (Vec<VectorId>, Vec<RankedCluster>) {
        if let Some(allowed) = scope.allowed()
            && allowed.count <= wanted.min(scope.reader.vector_count()) as u64
        {
            return (scope.vectors_of(&allowed).collect(), Vec::new());
        }
        let mut nearest = Self::rank_clusters(scope.reader, query, self.n_probe);
        let others = nearest.split_off(self.n_probe.min(nearest.len()));
        let mut vectors = Vec::new();
        for (cluster, _) in nearest {
            vectors.extend(scope.cluster(cluster));
        }
        (vectors, others)
    }

    /// Go on to the next nearest clusters, where the `n_probe` nearest ones
    /// hold fewer vectors to return than the search asks for (Issue #2092).
    ///
    /// The fewer documents a filter allows, the more vectors this goes
    /// through to find enough of them, all of the segment where they are far
    /// from the query. So it stops once it has gone through several times as
    /// many vectors as the filter allows documents here
    /// ([`Allowed::worth_passing`]), and takes those documents instead,
    /// which costs no more than in proportion to their number, and is exact.
    ///
    /// # Arguments
    ///
    /// * `scope` - What the search may return.
    /// * `clusters` - The clusters not probed yet, with their distances.
    /// * `missing` - How many more vectors the search asks for.
    /// * `scored` - The vectors found so far.
    ///
    /// # Returns
    ///
    /// The vectors to score besides `scored`, as `(doc_id, field_id)`: at
    /// least `missing` that the search may return, if the segment has as
    /// many. A search that allows partial results may get fewer at its time
    /// limit.
    ///
    /// # Errors
    ///
    /// The one of the thread's current interrupt.
    fn go_on(
        scope: &Scope<'_>,
        mut clusters: Vec<RankedCluster>,
        missing: usize,
        scored: impl Iterator<Item = VectorId>,
    ) -> Result<Vec<VectorId>> {
        clusters.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
        let allowed = scope.allowed();
        let mut found = Vec::new();
        let mut passed = 0;
        let mut unchecked = 0;
        for (cluster, _) in clusters {
            if found.len() >= missing {
                break;
            }
            if let Some(allowed) = &allowed
                && passed >= allowed.worth_passing()
            {
                let scored: AHashSet<VectorId> = scored.collect();
                found = scope.vectors_of(allowed).collect();
                found.retain(|vector| !scored.contains(vector));
                break;
            }
            if let Err(err) = Interrupt::check_current_after(Site::VectorScan, &mut unchecked) {
                // A search that allows partial results keeps what the
                // nearest clusters gave (Issue #1980).
                Interrupt::keep_current_at_cut(err)?;
                break;
            }
            found.extend(scope.cluster(cluster).filter(|v| scope.returns(v.0)));
            let vectors = scope.reader.cluster_vectors(cluster).len() as u64;
            passed += vectors;
            unchecked += vectors;
        }
        Ok(found)
    }
}

impl VectorIndexSearcher for IvfSearcher {
    fn search(&self, request: &VectorIndexQuery) -> Result<VectorIndexQueryResults> {
        use crate::util::time::Timer;

        // `request.filter` (Issue #645 allow-set) is honoured inline (Issue
        // #740): candidates whose `doc_id` is not in the set are skipped before
        // the distance kernel, saving the distance computation for a selective
        // filter. The store's post-filter still runs but becomes a no-op for
        // the already-filtered results.

        // Issue #481 Stage 2 rerank (extended to IVF by #650 PR-2 /
        // #932): honored below when the query is routed to one field and
        // the reader has the `.f32` sidecar loaded. Otherwise `rerank_factor`
        // silently falls back to Stage 1 ranking — the same convention as
        // HNSW, where a missing prerequisite (here: a single field to key
        // the sidecar position index) cannot be recovered at query time.
        // Issue #1388: a field-less request can still be routed to one
        // field when the reader unambiguously belongs to it (see
        // `IvfIndexReader::sole_field_name`).

        let start = Timer::now();
        let mut results = VectorIndexQueryResults::new();

        // Downcast once up front: the resolved reader supplies the
        // clusters, the int8 quantized pool below and, for a field-less
        // request, the sole field to route to (Issue #1388).
        let Some(ivf_reader) = self.index_reader.as_any().downcast_ref::<IvfIndexReader>() else {
            return Err(LaurusError::InvalidOperation(
                "IVF searcher requires an IvfIndexReader, but a different reader type was provided"
                    .to_string(),
            ));
        };
        let field_name = request
            .field_name
            .as_deref()
            .or_else(|| ivf_reader.sole_field_name());

        // The dictionary maps the candidates' u16 ids back to names at
        // emission. The requested field is resolved once, so that the
        // per-candidate check is a u16 compare (Issue #633 PR-B).
        let field_dict = ivf_reader.field_dict();
        let field = match field_name {
            Some(name) => match resolve_field_id(&field_dict, name) {
                Some(field) => Some(field),
                // Unknown field ⇒ no candidates.
                None => return Ok(results),
            },
            None => None,
        };
        let scope = Scope {
            reader: ivf_reader,
            field,
            filter: request.filter.as_deref(),
            check_deletions: ivf_reader.has_deletions(),
        };

        // Issue #2092: as many candidates as `HnswSearcher::effective_ef`
        // lifts its heap to (Issue #644).
        let rerank_factor = request.params.rerank_factor.unwrap_or(1).max(1);
        let wanted = request.params.top_k.saturating_mul(rerank_factor);

        let (vector_ids, others) = self.probe_clusters(&scope, &request.query, wanted);

        // Calculate distances for vectors in the probed clusters.
        // Cache the query-side norm once per search (#414); for Cosine /
        // Angular this skips the per-candidate `||query||²` accumulation.
        let metric = self.index_reader.distance_metric();
        let prepared_query = metric.prepare_query(&request.query.data);

        // Issue #481 Stage 1, Step 7: try the int8 hot path when the
        // reader holds an OwnedQuantized pool. Build per-search
        // QuantizedQuery once before the candidate loop.
        // The pools' rows are borrowed once, so the storage kind (heap or
        // mapped, Issue #1463) is resolved before the scan.
        let quant_pool = ivf_reader.vectors().quantized_pool().cloned();
        let quant_ctx = quant_pool.as_ref().map(|pool| {
            let prepared = crate::vector::core::distance_quantized::QuantizedQuery::prepare(
                metric,
                &request.query.data,
                &pool.params,
            );
            (prepared, pool, pool.records())
        });
        // Issue #623: Float16 rows are scored in place against the f32
        // query (`prepared_query` above).
        let f16_pool = ivf_reader.vectors().f16_pool().cloned();
        let f16_ctx = f16_pool.as_ref().map(|pool| (pool, pool.rows()));
        // Issue #1575: checked once here, so the rows are scored below
        // without checking the length of each.
        if let Some((pool, _)) = &f16_ctx {
            pool.check_query(&request.query.data)?;
        }

        // Distance scan over the probed clusters, parallelised across
        // candidates above PARALLEL_SCAN_THRESHOLD (#662). The quantized hot
        // path and the f32 fallback both run inside the per-candidate closure.
        // The pool paths decode a vector only when `include_vectors` asks
        // for it, so a plain search allocates nothing per candidate (Issue
        // #1463).
        let score = |(doc_id, fid): &VectorId| -> Result<Option<Candidate>> {
            let field_name: &str = &field_dict[*fid as usize];
            // Skip non-matching candidates before the distance kernel.
            if !scope.returns(*doc_id) {
                return Ok(None);
            }
            if let Some((prepared, pool, rows)) = &quant_ctx
                && let Some(pos) = pool.position(*doc_id, field_name)
            {
                let (int8, meta) = rows.record_at(pos);
                let distance = crate::vector::core::distance_quantized::distance_quantized(
                    prepared, int8, meta,
                );
                let similarity = metric.distance_to_similarity(distance);
                let vector = request
                    .params
                    .include_vectors
                    .then(|| pool.dequantize_to_vector(*doc_id, field_name))
                    .flatten();
                return Ok(Some((*doc_id, *fid, similarity, distance, vector)));
            }
            if let Some((pool, rows)) = &f16_ctx
                && let Some(pos) = pool.position(*doc_id, field_name)
            {
                let row = rows.row_at(pos);
                // SAFETY: the query has the pool's dimension
                // (`check_query` above), and the pool's rows are
                // `2 × dim` bytes.
                let distance = unsafe {
                    crate::vector::core::distance_f16::distance_f16_unchecked(
                        metric,
                        &prepared_query,
                        row,
                    )
                };
                let similarity = metric.distance_to_similarity(distance);
                let vector = request
                    .params
                    .include_vectors
                    .then(|| pool.decode_to_vector(*doc_id, field_name))
                    .flatten();
                return Ok(Some((*doc_id, *fid, similarity, distance, vector)));
            }
            if let Ok(Some(vector)) = self.index_reader.get_vector(*doc_id, field_name) {
                let distance = metric.distance_with_prepared(&prepared_query, &vector.data)?;
                let similarity = metric.distance_to_similarity(distance);
                return Ok(Some((*doc_id, *fid, similarity, distance, Some(vector))));
            }
            Ok(None)
        };
        let mut candidates = parallel_scan(&vector_ids, score)?;
        if candidates.len() < wanted && !others.is_empty() {
            let missing = wanted - candidates.len();
            let scored = candidates.iter().map(|c| (c.0, c.1));
            let more = Self::go_on(&scope, others, missing, scored)?;
            candidates.extend(parallel_scan(&more, score)?);
        }

        // Sort ascending by distance with a doc-id tiebreak (#933):
        // different distances can share a similarity, and the order of those
        // ties would make top-k membership arbitrary.
        candidates.sort_unstable_by(|a, b| a.3.total_cmp(&b.3).then(a.0.cmp(&b.0)));

        // Stage 2 (Issue #481 / #932): run the shared rerank pipeline over
        // the sorted quantized candidates when the query is routed to one
        // field, whether named explicitly or resolved via
        // `IvfIndexReader::sole_field_name` (Issue #1388) — every
        // candidate then shares one sidecar position index. The survivors
        // carry exact f32 distances — stamped below as the fan-out's
        // `score_basis` (#927).
        let mut rerank_applied = false;
        if let (Some(factor), Some(pool), Some(field_name)) = (
            request.params.rerank_factor,
            ivf_reader.rerank_storage(),
            field_name,
        ) {
            use crate::vector::search::rerank::{
                F32SidecarStage, RerankCandidates, RerankPipeline,
            };
            let pipeline = RerankPipeline::new(
                vec![Box::new(F32SidecarStage::new(
                    std::sync::Arc::clone(pool),
                    field_name,
                    metric,
                ))],
                vec![factor],
            );
            let mut rc = RerankCandidates::with_capacity(candidates.len());
            for (doc_id, _, _, distance, _) in &candidates {
                rc.push(*doc_id, *distance);
            }
            rerank_applied = pipeline.run(&request.query, &mut rc, request.params.top_k)?;
            if rerank_applied {
                // Every candidate shares the routed field; recover its
                // interned id for the rebuild (guaranteed present — the
                // probe already filtered on it).
                let fid = field_dict
                    .iter()
                    .position(|f| &**f == field_name)
                    .map(|i| i as u16)
                    .unwrap_or_default();
                candidates = rc
                    .doc_ids
                    .iter()
                    .zip(&rc.distances)
                    .map(|(&doc_id, &distance)| {
                        (
                            doc_id,
                            fid,
                            metric.distance_to_similarity(distance),
                            distance,
                            None,
                        )
                    })
                    .collect();
            }
        }

        // Take top_k results
        let candidates_len = candidates.len();
        let top_k = request.params.top_k.min(candidates_len);
        for (doc_id, fid, similarity, distance, vector) in candidates.into_iter().take(top_k) {
            // Rehydrate the field name only for emitted hits.
            let field_name = field_dict[fid as usize].to_string();
            // Apply minimum similarity threshold
            if similarity < request.params.min_similarity {
                break;
            }

            let vector_output = if request.params.include_vectors {
                if rerank_applied {
                    // The rescored tuple carries no vector; fetch the real
                    // vector only for the final results.
                    self.index_reader.get_vector(doc_id, &field_name)?
                } else {
                    vector
                }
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

        // Issue #927: exact-f32 scores must be flagged so the multi-segment
        // fan-out keeps them instead of overwriting with its dequantized
        // rescore.
        if rerank_applied {
            results.query_metadata.insert(
                crate::vector::search::searcher::SCORE_BASIS_METADATA_KEY.to_string(),
                crate::vector::search::searcher::SCORE_BASIS_F32_RERANK.to_string(),
            );
        }

        results.search_time_ms = start.elapsed().as_secs_f64() * 1000.0;
        results.candidates_examined = candidates_len;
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

    /// Pre-fault the segment's mapped data into the OS page cache
    /// (Issues #1485 and #663), as `HnswSearcher::warmup` does.
    ///
    /// The `Scalar8Bit` and `Float16` rows and the f32 rerank sidecar of a
    /// `Lazy` (mmap) segment are read in place from the mapped files (Issues
    /// #1463, #623 and #1853), so without warming the first queries pay a
    /// page fault for every page of the probed clusters they read. Touching
    /// one byte per page of every row moves that cost to startup. Heap pools
    /// (`Eager` loading) are already resident, so this is a no-op for them.
    /// The centroids are always on the heap.
    fn warmup(&mut self) -> Result<()> {
        use crate::vector::index::storage::touch_mapped_segment;

        let Some(reader) = self.index_reader.as_any().downcast_ref::<IvfIndexReader>() else {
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

#[cfg(test)]
mod tests {
    //! Unit tests for which vectors a search scores: the partial selection of
    //! the nearest clusters (Issue #668), and going on from there until there
    //! are enough (Issue #2092).

    use std::collections::BTreeSet;
    use std::sync::Arc;
    use std::time::Duration;

    use super::{IvfSearcher, Scope};
    use crate::engine::interrupt::{CancelFlag, Interrupt, Site, test_hooks};
    use crate::error::LaurusError;
    use crate::maintenance::deletion::DeletionBitmap;
    use crate::storage::memory::MemoryStorage;
    use crate::vector::core::distance::DistanceMetric;
    use crate::vector::core::vector::Vector;
    use crate::vector::index::config::IvfIndexConfig;
    use crate::vector::index::ivf::reader::IvfIndexReader;
    use crate::vector::index::ivf::writer::IvfIndexWriter;
    use crate::vector::search::filter_set::FilterSet;
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};
    use crate::vector::writer::{VectorIndexWriter, VectorIndexWriterConfig};

    /// A reader of vectors on a line, each given as its document, its field
    /// and its place, with one cluster for each of the `places`.
    fn line_reader(
        vectors: impl IntoIterator<Item = (u64, &'static str, f32)>,
        places: usize,
    ) -> IvfIndexReader {
        let storage = Arc::new(MemoryStorage::default());
        let config = IvfIndexConfig {
            dimension: 2,
            distance_metric: DistanceMetric::Euclidean,
            n_clusters: places,
            n_probe: 1,
            normalize_vectors: false,
            ..IvfIndexConfig::default()
        };
        let mut writer = IvfIndexWriter::with_storage(
            config,
            VectorIndexWriterConfig::default(),
            "line",
            storage.clone(),
        )
        .unwrap();
        let vectors = vectors
            .into_iter()
            .map(|(doc_id, field, x)| (doc_id, field.to_string(), Vector::new(vec![x, 0.0])));
        writer.build(vectors.collect()).unwrap();
        writer.finalize().unwrap();
        writer.write().unwrap();

        let reader = IvfIndexReader::load(storage, "line", DistanceMetric::Euclidean).unwrap();
        let filled = (0..places).filter(|&i| !reader.cluster_vectors(i).is_empty());
        assert_eq!(
            filled.count(),
            places,
            "k-means should produce one cluster per well-separated place"
        );
        reader
    }

    /// Build 12 well-separated singleton clusters: document `i` is at
    /// `(i + 1) * 1000`. Because each cluster holds exactly one vector, the
    /// documents of the clusters are a direct read-out of which centroids
    /// were selected.
    fn singleton_cluster_reader() -> IvfIndexReader {
        line_reader((0..12).map(|i| (i, "f", (i as f32 + 1.0) * 1000.0)), 12)
    }

    /// The query that has documents 0, 1, 2, ... of
    /// [`singleton_cluster_reader`] in this order, nearest first.
    fn at_document_0() -> VectorIndexQuery {
        VectorIndexQuery::new(Vector::new(vec![1000.0, 0.0]))
    }

    fn filter(doc_ids: impl IntoIterator<Item = u64>) -> Arc<FilterSet> {
        let doc_ids: Vec<u64> = doc_ids.into_iter().collect();
        Arc::new(FilterSet::from_doc_ids(&doc_ids))
    }

    fn delete(reader: &mut IvfIndexReader, doc_ids: &[u64]) {
        let bitmap = DeletionBitmap::new("line".to_string(), 0, 11);
        for &doc_id in doc_ids {
            assert!(bitmap.delete_document(doc_id).unwrap());
        }
        reader.set_deletion_bitmap(Arc::new(bitmap));
    }

    /// Search with an `n_probe`, and return the documents of the hits,
    /// nearest first, and how many vectors were scored for them.
    fn search(
        reader: IvfIndexReader,
        n_probe: usize,
        request: &VectorIndexQuery,
    ) -> (Vec<u64>, usize) {
        let searcher = IvfSearcher::with_n_probe(Arc::new(reader), n_probe).unwrap();
        let results = searcher.search(request).unwrap();
        let hits = results.results.iter().map(|hit| hit.doc_id).collect();
        (hits, results.candidates_examined)
    }

    /// The documents of the clusters ranked as the `n` nearest.
    fn nearest_doc_ids(reader: &IvfIndexReader, query: &Vector, n: usize) -> BTreeSet<u64> {
        IvfSearcher::rank_clusters(reader, query, n)
            .into_iter()
            .take(n)
            .flat_map(|(cluster, _)| reader.cluster_vectors(cluster))
            .map(|&(doc_id, _)| doc_id)
            .collect()
    }

    /// `select_nth_unstable_by` must keep the *nearest* `n_probe` centroids,
    /// not an arbitrary `n_probe` subset. Centroids sit at x = 1000..=12000;
    /// a query at x = 1000 has them in strictly increasing distance order, so
    /// the nearest three are docs {0, 1, 2}.
    #[test]
    fn rank_clusters_puts_the_nearest_first() {
        let reader = singleton_cluster_reader();

        let near = Vector::new(vec![1000.0, 0.0]);
        assert_eq!(
            nearest_doc_ids(&reader, &near, 3),
            BTreeSet::from([0, 1, 2])
        );

        // Querying from the far end selects the far centroids instead.
        let far = Vector::new(vec![12000.0, 0.0]);
        assert_eq!(nearest_doc_ids(&reader, &far, 2), BTreeSet::from([10, 11]));
    }

    /// Every cluster is ranked, also where `n_probe` is zero or at least the
    /// number of centroids (the `select_nth_unstable_by` step is skipped).
    #[test]
    fn rank_clusters_ranks_every_cluster() {
        let reader = singleton_cluster_reader();
        let query = Vector::new(vec![1000.0, 0.0]);
        for n_probe in [0, 1, 11, 12, 20] {
            let ranked = IvfSearcher::rank_clusters(&reader, &query, n_probe);
            let clusters: BTreeSet<usize> = ranked.into_iter().map(|(i, _)| i).collect();
            assert_eq!(clusters, (0..12).collect(), "n_probe {n_probe}");
        }
    }

    /// Issue #2092: a search probes `n_probe` clusters at least, and goes on
    /// to the next nearest ones until it has as many vectors as it asks for.
    #[test]
    fn goes_on_until_there_are_enough_vectors() {
        for (n_probe, top_k, scored) in [
            (1, 1, 1),
            (3, 1, 3),
            (1, 5, 5),
            (3, 5, 5),
            (0, 2, 2),
            (1, 12, 12),
            (1, 20, 12),
            (20, 1, 12),
        ] {
            let request = at_document_0().top_k(top_k);
            let found = search(singleton_cluster_reader(), n_probe, &request);
            let hits = (0..top_k.min(12) as u64).collect();
            assert_eq!(found, (hits, scored), "n_probe {n_probe}, top_k {top_k}");
        }
    }

    /// Issue #2092: a search that reranks asks for as many vectors as it
    /// reranks, as in HNSW.
    #[test]
    fn goes_on_until_there_are_enough_vectors_to_rerank() {
        let mut request = at_document_0().top_k(2);
        request.params.rerank_factor = Some(3);
        let found = search(singleton_cluster_reader(), 1, &request);
        assert_eq!(found, (vec![0, 1], 6));
    }

    /// Issue #2092: deleted documents do not count.
    #[test]
    fn goes_on_past_deleted_documents() {
        let mut reader = singleton_cluster_reader();
        delete(&mut reader, &[0, 1, 3]);
        let found = search(reader, 1, &at_document_0().top_k(3));
        assert_eq!(found, (vec![2, 4, 5], 3));
    }

    /// Issue #2092: vectors of other fields do not count.
    #[test]
    fn goes_on_past_other_fields() {
        let field = |i| if i < 6 { "a" } else { "b" };
        let vectors = (0..12).map(|i| (i, field(i), (i as f32 + 1.0) * 1000.0));
        let request = at_document_0().field_name("b".to_string()).top_k(2);
        let found = search(line_reader(vectors, 12), 1, &request);
        assert_eq!(found, (vec![6, 7], 2));
    }

    /// Issue #2092: documents that the filter excludes do not count. Once
    /// the search has gone through as many vectors as the filter allows
    /// documents, it scores all of those instead, without those it has
    /// scored.
    #[test]
    fn goes_on_past_documents_that_the_filter_excludes() {
        for (allowed, hits, scored) in [
            // Goes through documents 1 to 6 to find two.
            (vec![5, 6, 7, 8, 9, 10, 11], vec![5, 6], 2),
            // Goes through 1 to 3, and scores the three allowed.
            (vec![9, 10, 11], vec![9, 10], 3),
            // The same, after document 0 is found in the nearest cluster.
            (vec![0, 10, 11], vec![0, 10], 3),
            // Not in this segment.
            (vec![100, 101, 102], vec![], 0),
        ] {
            let request = at_document_0().top_k(2).filter(filter(allowed.clone()));
            let found = search(singleton_cluster_reader(), 1, &request);
            assert_eq!(found, (hits, scored), "allowed: {allowed:?}");
        }

        let mut reader = singleton_cluster_reader();
        delete(&mut reader, &[9]);
        let request = at_document_0().top_k(2).filter(filter([9, 10, 11]));
        assert_eq!(search(reader, 1, &request), (vec![10, 11], 2));
    }

    /// Issue #2123: where the filter allows many more documents in other
    /// segments, the search goes through four vectors for each document that
    /// it allows here, and no more than it allows in the whole index.
    #[test]
    fn goes_on_for_longer_where_the_index_has_more_segments() {
        let elsewhere = 1_000..5_000;
        for (here, elsewhere, hits, scored) in [
            // Finds the document of the 16th vector, and not that of the
            // 17th, before it scores the four of them.
            ([16, 17, 28, 29], elsewhere.clone(), 16, 1),
            ([17, 18, 28, 29], elsewhere, 17, 4),
            // Goes through one vector more than the filter allows here.
            ([5, 6, 28, 29], 1_000..1_001, 5, 1),
            ([6, 7, 28, 29], 1_000..1_001, 6, 4),
        ] {
            let places = (0..30).map(|i| (i, "f", (i as f32 + 1.0) * 1000.0));
            let reader = line_reader(places, 30);
            let allowed = filter(here.into_iter().chain(elsewhere));
            let request = at_document_0().top_k(1).filter(allowed);
            let found = search(reader, 1, &request);
            assert_eq!(found, (vec![hits], scored), "allowed here: {here:?}");
        }
    }

    /// Issue #2092: where the filter allows no more documents than are
    /// wanted, a search takes those without ranking the clusters.
    #[test]
    fn takes_the_allowed_documents_where_none_can_be_left_out() {
        let query = at_document_0().query;
        let searcher = IvfSearcher::with_n_probe(Arc::new(singleton_cluster_reader()), 1).unwrap();
        let reader = singleton_cluster_reader();
        let two = filter([9, 11]);
        let scope = Scope {
            reader: &reader,
            field: Some(0),
            filter: Some(&two),
            check_deletions: false,
        };
        let (mut vectors, others) = searcher.probe_clusters(&scope, &query, 2);
        vectors.sort_unstable();
        assert_eq!((vectors, others.len()), (vec![(9, 0), (11, 0)], 0));
        let (vectors, others) = searcher.probe_clusters(&scope, &query, 1);
        assert_eq!((vectors, others.len()), (vec![(0, 0)], 11));

        // Issue #2123: most of the allowed documents are in other segments.
        // Only those in the range of this one count.
        let everywhere = filter(9..5_000);
        let scope = Scope {
            filter: Some(&everywhere),
            ..scope
        };
        let (mut vectors, others) = searcher.probe_clusters(&scope, &query, 3);
        vectors.sort_unstable();
        let allowed = vec![(9, 0), (10, 0), (11, 0)];
        assert_eq!((vectors, others.len()), (allowed, 0));
        let (vectors, others) = searcher.probe_clusters(&scope, &query, 2);
        assert_eq!((vectors, others.len()), (vec![(0, 0)], 11));
        let request = at_document_0().top_k(13).filter(everywhere);
        assert_eq!(search(reader, 1, &request), (vec![9, 10, 11], 3));

        // The range of a segment with gaps holds more of them than the
        // segment has vectors. Going through those costs less.
        let sparse = line_reader([(0, "f", 1000.0), (100, "f", 2000.0)], 2);
        let most = filter(1..=100);
        let scope = Scope {
            reader: &sparse,
            field: Some(0),
            filter: Some(&most),
            check_deletions: false,
        };
        let (vectors, others) = searcher.probe_clusters(&scope, &query, 1_000);
        assert_eq!((vectors, others.len()), (vec![(0, 0)], 1));

        let mut reader = singleton_cluster_reader();
        delete(&mut reader, &[9]);
        let request = at_document_0().top_k(2).filter(two);
        assert_eq!(search(reader, 1, &request), (vec![11], 1));
    }

    /// Issue #2092: the allowed documents are taken in the searched field, or
    /// in all of them where the search names none.
    #[test]
    fn takes_the_allowed_documents_in_each_searched_field() {
        let vectors = [
            (1, "a", 1000.0),
            (1, "b", 2000.0),
            (2, "a", 3000.0),
            (2, "b", 4000.0),
        ];
        for (field, hits) in [
            (None, vec!["a", "b"]),
            (Some("a"), vec!["a"]),
            (Some("b"), vec!["b"]),
        ] {
            let reader = line_reader(vectors, 4);
            let searcher = IvfSearcher::with_n_probe(Arc::new(reader), 1).unwrap();
            let mut request = at_document_0().top_k(4).filter(filter([1]));
            request.field_name = field.map(str::to_string);
            let results = searcher.search(&request).unwrap().results;
            let found: Vec<(u64, &str)> = results
                .iter()
                .map(|hit| (hit.doc_id, hit.field_name.as_str()))
                .collect();
            let hits: Vec<(u64, &str)> = hits.into_iter().map(|field| (1, field)).collect();
            assert_eq!(found, hits, "{field:?}");
        }
    }

    /// Issue #2092: going on stops at the time limit, and a search that
    /// allows partial results keeps what the nearest clusters gave.
    #[test]
    fn going_on_stops_at_the_time_limit() {
        // One document near the query, as many as are gone through between
        // two checks that the filter excludes, and then some that it allows.
        // It allows more documents than that in the range of the segment,
        // most of them not there, so that they are not scored without the
        // clusters.
        let vectors = || {
            let excluded = (1..=2048).map(|i| (i, "f", 2000.0));
            let allowed = (2049..2058).chain([5999]).map(|i| (i, "f", 3000.0));
            [(0, "f", 1000.0)]
                .into_iter()
                .chain(excluded)
                .chain(allowed)
        };
        let searcher = IvfSearcher::with_n_probe(Arc::new(line_reader(vectors(), 3)), 1).unwrap();
        let allowed = filter([0].into_iter().chain(2049..6000));
        let request = at_document_0().top_k(3).filter(allowed);
        // Search with a time limit reached at the `nth` check.
        let limited = |nth: usize, partial: bool| {
            let flag = CancelFlag::new();
            let _armed = test_hooks::expire(&flag, Site::VectorScan, nth);
            let mut interrupt =
                Interrupt::after(Duration::from_secs(3600), "a limit").cancelled_by(&flag);
            if partial {
                interrupt = interrupt.for_partial_results();
            }
            let results = {
                let _entered = interrupt.enter();
                searcher.search(&request)
            };
            let hits = results.map(|results| {
                let hits = results.results.iter();
                hits.map(|hit| hit.doc_id).collect::<Vec<u64>>()
            });
            (hits, interrupt.cut().and_then(|cut| cut.site))
        };

        // The checks are one of the first scan, one on the way, and one of
        // the second scan.
        let (hits, cut) = limited(4, true);
        assert_eq!((hits.unwrap(), cut), (vec![0, 2049, 2050], None));
        for nth in [2, 3] {
            let (hits, cut) = limited(nth, true);
            let expected = (vec![0], Some(Site::VectorScan));
            assert_eq!((hits.unwrap(), cut), expected, "check {nth}");
            let err = limited(nth, false).0.unwrap_err();
            assert!(matches!(err, LaurusError::DeadlineExceeded(_)), "{err}");
        }
    }

    /// Issue #2090: a cluster without vectors does not take the place of one
    /// that has some. Vectors that are equal, or have the same direction, all
    /// go to one cluster. Where k-means started from several of them, the
    /// other clusters are left empty, with centroids as near to the query.
    #[test]
    fn rank_clusters_skips_empty_clusters() {
        let directions = [[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]];
        for metric in [
            DistanceMetric::Cosine,
            DistanceMetric::DotProduct,
            DistanceMetric::Euclidean,
        ] {
            // Three of each direction: equal ones for Euclidean, which knows
            // the lengths apart.
            let length = |copy: usize| match metric {
                DistanceMetric::Euclidean => 1.0,
                _ => [1.0, 4.0, 16.0][copy],
            };
            let vectors: Vec<(u64, String, Vector)> = (0..9)
                .map(|i| {
                    let data = directions[i % 3].map(|x| x * length(i / 3));
                    (i as u64, "f".to_string(), Vector::new(data.to_vec()))
                })
                .collect();
            let storage = Arc::new(MemoryStorage::default());
            let config = IvfIndexConfig {
                dimension: 2,
                distance_metric: metric,
                n_clusters: 9,
                normalize_vectors: false,
                ..IvfIndexConfig::default()
            };
            let mut writer = IvfIndexWriter::with_storage(
                config,
                VectorIndexWriterConfig::default(),
                "empty",
                storage.clone(),
            )
            .unwrap();
            writer.build(vectors).unwrap();
            writer.finalize().unwrap();
            writer.write().unwrap();

            let reader = IvfIndexReader::load(storage, "empty", metric).unwrap();
            let filled = (0..9).filter(|&i| !reader.cluster_vectors(i).is_empty());
            let filled = filled.count();
            assert!(filled < 9, "{metric:?}: no cluster is empty");
            for direction in directions {
                let query = Vector::new(direction.to_vec());
                let probed = nearest_doc_ids(&reader, &query, 1);
                assert!(!probed.is_empty(), "{metric:?}, {direction:?}");
                let all = nearest_doc_ids(&reader, &query, filled);
                assert_eq!(all.len(), 9, "{metric:?}, {direction:?}");
            }
        }
    }
}
